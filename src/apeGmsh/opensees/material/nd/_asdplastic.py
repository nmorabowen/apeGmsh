"""``ASDPlasticMaterial3D`` and its typed helpers (re-exported by ``material.nd``)."""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass

from ..._internal.types import NDMaterial, Primitive
from ...emitter.base import Emitter


# ---------------------------------------------------------------------------
# ASDPlasticMaterial3D — templated YF / PF / EL / IV plasticity (Abell + Petracca)
# ---------------------------------------------------------------------------
#
# The Tcl card is a 4-string-type header followed by three keyed
# blocks.  The parser
# (``SRC/material/nD/ASDPlasticMaterial3D/OPS_AllASDPlasticMaterial3Ds.cpp``)
# reads:
#
#     nDMaterial ASDPlasticMaterial3D $tag
#       $yf $pf $el $iv
#       Begin_Internal_Variables   <name> v1 [v2 v3 ...]   ... End_Internal_Variables
#       Begin_Model_Parameters     <name> value            ... End_Model_Parameters
#       Begin_Integration_Options  <name> value            ... End_Integration_Options
#
# Internal-variable values are per-name N-tuples (size determined by
# the IV type — BackStress is 6, scalar IVs are 1).  Model parameters
# are always scalar.  Integration options carry mixed value types
# (doubles, ints, string enums) keyed by ``param_name``.
#
# Phase SSI-1: the SSI MohrCoulomb soil case lives in :class:`MohrCoulombSoil`
# below.  This generic class is the escape hatch for other YF / PF / EL
# combinations and is also what :class:`MohrCoulombSoil` constructs
# internally.
#
# Valid combinations are produced by
# ``SRC/material/nD/ASDPlasticMaterial3D/gen_ASD_material_definitions_CPP.py``;
# unsupported triples cause an OpenSees runtime error (the factory
# returns ``nullptr``).  apeGmsh does not enforce the COMBINATION
# client-side: any ``(yf, pf, el, iv)`` shape is accepted at registration
# time; the OpenSees binary is the source of truth on which combinations
# exist in this build.
#
# ADR 0105 (fork ADR-94): the fork parser fails loud.  An unknown model-
# parameter name aborts the ``nDMaterial`` command, and every parameter
# of the instantiated combination except ``MassDensity`` / ``InitialP0``
# is REQUIRED (an unset one used to run silently at 0 -- a typo'd
# ``MC_phi`` ran at phi = 0, fork finding B1).  The fork's ``list`` verb
# prints only the four type strings, so the per-combination schema is
# carried HERE, composed from the component headers'
# ``using parameters_t`` tuples as
# ``EL ∪ YF ∪ PF ∪ (one set per IV hardening policy) ∪ {MassDensity,
# InitialP0}``.  :func:`asdp_parameter_schema` resolves it;
# :meth:`ASDPlasticMaterial3D.__post_init__` validates against it when
# every component is in the table and leaves anything else to the fork
# (the escape hatch for combinations the table does not cover, e.g. the
# StiffSoil family).  Pinned against the fork's 46 registered
# combinations by ``tests/opensees/unit/test_asd_plastic_material_3d.py``.

#: Model-parameter names per ASDPlasticMaterial3D component (fork headers
#: ``SRC/material/nD/ASDPlasticMaterial3D/**/*.h``, ``using parameters_t``).
#: Keys are the tokens as they appear in the four-string header and in the
#: IV string's ``Name(Policy)`` policies.  A component absent from this
#: table makes :func:`asdp_parameter_schema` return ``None``.
_ASDP_PARAMS_BY_COMPONENT: dict[str, frozenset[str]] = {
    # -- elasticity ------------------------------------------------------
    "LinearIsotropic3D_EL": frozenset({"YoungsModulus", "PoissonsRatio"}),
    "StiffSoil_EL": frozenset({
        "SS_Eur_ref", "PoissonsRatio", "SS_pref", "SS_m", "MC_phi", "MC_c",
    }),
    # -- yield functions -------------------------------------------------
    "VonMises_YF": frozenset(),          # yield stress is the YieldStress IV
    "DruckerPrager_YF": frozenset({"DP_xi_c", "DP_eta"}),
    "MohrCoulomb_YF": frozenset({"MC_phi", "MC_c", "MC_ds"}),
    "MohrCoulombTensionCutoff_YF": frozenset({
        "MC_phi", "MC_c", "MC_ds", "MC_psi", "TC_min_stress",
    }),
    "HoekBrown_YF": frozenset({"HB_sigci", "HB_mb", "HB_s", "HB_a", "HB_ds"}),
    # -- plastic-flow directions -----------------------------------------
    "VonMises_PF": frozenset(),
    # On a fork build before :data:`ASDP_DILATANT_APEX_MIN_BUILD` (#836),
    # ``DP_etabar > DP_eta * G / K`` (dilatant flow, from about psi ~ 2.3
    # deg) silently apex-projects a wedge of trials that should return to
    # the cone flank -- a zero ``Continuum`` tangent at exactly the Gauss
    # points the mechanism forms around, not a wrong number.
    "DruckerPrager_PF": frozenset({"DP_etabar"}),
    "MohrCoulomb_PF": frozenset({"MC_phi", "MC_c", "MC_ds", "MC_psi"}),
    "MohrCoulombTensionCutoff_PF": frozenset({
        "MC_phi", "MC_c", "MC_ds", "MC_psi", "TC_min_stress",
    }),
    "HoekBrown_PF": frozenset({
        "HB_sigci", "HB_mb_psi", "HB_s", "HB_a", "HB_ds",
    }),
    # -- internal-variable hardening policies (the ``(Policy)`` in the IV
    #    string; one parameter set per policy, whatever IV carries it) -----
    "TensorLinearHardeningFunction": frozenset({
        "TensorLinearHardeningParameter",
    }),
    "ScalarLinearHardeningFunction": frozenset({
        "ScalarLinearHardeningParameter",
    }),
    "ArmstrongFrederickHardeningFunction": frozenset({"AF_ha", "AF_cr"}),
    "NullHardeningTensorFunction": frozenset(),
    "NullHardeningScalarFunction": frozenset(),
}

#: Accepted by every combination and never required (fork parser: ``0`` =
#: no mass, no geostatic seed).
_ASDP_OPTIONAL_PARAMS: frozenset[str] = frozenset({"MassDensity", "InitialP0"})

_ASDP_IV_TOKEN = re.compile(r"^\s*(?P<name>\w+)\((?P<policy>\w+)\)\s*$")


def asdp_parameter_schema(
    yf: str, pf: str, el: str, iv: str,
) -> frozenset[str] | None:
    """Model-parameter names the fork parser accepts for a combination.

    The set is ``EL ∪ YF ∪ PF ∪ (parameters of every hardening policy
    named in ``iv``) ∪ {MassDensity, InitialP0}``; every name except the
    last two is REQUIRED by the ADR-94 parser.  ``iv`` is the
    ``Name(Policy):Name(Policy):...`` string of the Tcl header (the same
    IV name may appear more than once with different policies -- the
    fork registers e.g. ``BackStress(TensorLinearHardeningFunction):
    YieldStress(ScalarLinearHardeningFunction):BackStress(NullHardening
    TensorFunction):``).

    Returns ``None`` when any component -- a type string or an IV policy
    -- is outside :data:`_ASDP_PARAMS_BY_COMPONENT`, or when ``iv`` does
    not parse: apeGmsh then does not validate and the fork does
    (ADR 0105 D1, the escape hatch).
    """
    components = [yf, pf, el]
    for token in iv.split(":"):
        if not token.strip():
            continue
        m = _ASDP_IV_TOKEN.match(token)
        if m is None:
            return None
        components.append(m.group("policy"))
    names: set[str] = set(_ASDP_OPTIONAL_PARAMS)
    for comp in components:
        params = _ASDP_PARAMS_BY_COMPONENT.get(comp)
        if params is None:
            return None
        names |= params
    return frozenset(names)


# The fork parser's token lists after ADR-94 (``OPS_AllASDPlasticMaterial3Ds
# .cpp``; ADR 0105 D3).  An unknown token aborts the command there; here it
# is a ``ValueError`` at construction.
#: The two IMPLICIT integrators.  ``Backward_Euler`` is an Ortiz-Simo
#: cutting-plane map; ``Closest_Point`` (fork ADR-97) is the fully implicit
#: closest-point projection and the only one with an exact consistent
#: tangent (:data:`ASDP_ALGORITHMIC_TANGENT`).
_ASDP_IMPLICIT_INTEGRATION_METHODS: frozenset[str] = frozenset({
    "Backward_Euler", "Closest_Point",
})
#: The four EXPLICIT integrators.  They carry no active yield-drift
#: correction; a fork build at or after :data:`ASDP_CLOSEST_POINT_MIN_BUILD`
#: REFUSES them unless the deck also sets ``experimental_integrator 1``
#: (fork ADR-97 D5).
_ASDP_EXPLICIT_INTEGRATION_METHODS: frozenset[str] = frozenset({
    "Forward_Euler", "Forward_Euler_Subincrement",
    "Modified_Euler_Error_Control", "Runge_Kutta_45_Error_Control",
})
_ASDP_INTEGRATION_METHODS: frozenset[str] = (
    _ASDP_IMPLICIT_INTEGRATION_METHODS | _ASDP_EXPLICIT_INTEGRATION_METHODS
)
#: Selectable before ADR-94, refused by name since — with the fork's reason.
_ASDP_REFUSED_INTEGRATION_METHODS: dict[str, str] = {
    "Backward_Euler_LineSearch": (
        "REFUSED by the fork (ADR-94 M7): it ignores n_max_iterations, its "
        "line search cannot cut the step, and its substepping returns "
        "success for a strain increment the element never asked for "
        "(measured 2/20 steps where plain Backward_Euler does 20/20). Use "
        "Backward_Euler."
    ),
    "Runge_Kutta_45_Error_Control_old": (
        "REFUSED by the fork (ADR-94 M8): its yield-drift check is dead "
        "code and its NaN guard calls exit() on the whole process. Use "
        "Runge_Kutta_45_Error_Control or Backward_Euler."
    ),
}
#: The exact consistent tangent of the ``Closest_Point`` return map, and
#: the only ``tangent_type`` that is REFUSED with any other integrator
#: (fork ADR-97 D2).
ASDP_ALGORITHMIC_TANGENT = "Algorithmic"
_ASDP_TANGENT_TYPES: frozenset[str] = frozenset({
    "Elastic", "Continuum", "Secant", ASDP_ALGORITHMIC_TANGENT,
    "Numerical_Algorithmic_FirstOrder", "Numerical_Algorithmic_SecondOrder",
})
_ASDP_RETURN_TO_YIELD_SURFACE: frozenset[str] = frozenset({
    "Disabled", "One_Step_Return", "Iterative_Return",
})
#: Minimum fork build for the ADR-94 contract (``ops.ladrunoBuild()``).
#: An older parser silently drops ``strict_convergence`` / ``f_relative_tol``.
ASDP_MIN_FORK_BUILD = "bbf657d49"

#: Minimum fork build for ``Closest_Point`` / ``Algorithmic`` and for the
#: ``experimental_integrator`` gate (``ops.ladrunoBuild()``, fork ADR-97).
#: Documented, not enforced -- a bare hash cannot prove ancestry (same as
#: :data:`ASDP_MIN_FORK_BUILD`).  An OLDER parser does not silently ignore
#: the tokens: ``integration_method Closest_Point`` is an unknown value and
#: the ADR-94 parser aborts the ``nDMaterial`` command naming it, so a deck
#: built on a stale backend fails loud rather than running Backward_Euler.
ASDP_CLOSEST_POINT_MIN_BUILD = "7e93e4381"

#: Minimum fork build for the DILATANT-flow Drucker-Prager apex fix
#: (``ops.ladrunoBuild()``, fork PR #836). Documented, not enforced (same as
#: :data:`ASDP_MIN_FORK_BUILD` -- a bare hash cannot prove ancestry). Before
#: it, ``Backward_Euler`` unions the Euclidean apex test with the exact
#: elastic-metric one, and the union is wrong whenever ``DP_etabar >
#: DP_eta * G / K``: every trial in that wedge is apex-projected although
#: its correct return is to the cone flank -- committed with no deviator
#: and, under ``tangent_type Continuum``, a zero tangent at exactly the
#: Gauss points the mechanism forms around. No refusal is issued; the
#: failure is silent and presents as "the element walls while still
#: hardening", not as a wrong number.
ASDP_DILATANT_APEX_MIN_BUILD = "2db3f0889"


class ASDPlasticIntegrationWarning(UserWarning):
    """An ``ASDPlasticMaterial3D`` deck selects an explicit integrator.

    The supported pair is implicit: ``Backward_Euler`` (ADR-94) and
    ``Closest_Point`` (ADR-97).  The four explicit schemes carry no active
    yield-drift correction.  Fail-soft here, but NOT on the fork: a build
    at or after :data:`ASDP_CLOSEST_POINT_MIN_BUILD` refuses them outright
    unless the deck also sets ``experimental_integrator 1`` (ADR-97 D5).
    """


@dataclass(frozen=True, kw_only=True, slots=True)
class ASDPlasticMaterial3D(NDMaterial):
    """Generic templated ASD plasticity material (Abell / Petracca / Camata).

    Tcl signature (verbatim — line breaks for readability only)::

        nDMaterial ASDPlasticMaterial3D $tag \\
            $yf $pf $el $iv \\
            Begin_Internal_Variables  ... End_Internal_Variables \\
            Begin_Model_Parameters    ... End_Model_Parameters   \\
            Begin_Integration_Options ... End_Integration_Options

    The four type strings select the templated implementation; the
    three dict blocks populate it.  ``commitStressIncrementXX/YY/ZZ
    /XY/YZ/XZ`` responses (used by :func:`apeSees.initial_stress`)
    are defined on every ASDPlasticMaterial3D instantiation —
    independent of the YF / PF / EL / IV chosen.

    Parameters
    ----------
    yf
        Yield-function type name, e.g. ``"MohrCoulomb_YF"`` /
        ``"DruckerPrager_YF"`` / ``"VonMises_YF"`` /
        ``"HoekBrown_YF"``.
    pf
        Plastic-flow direction type name (typically matches ``yf``
        for associated flow; e.g. ``"MohrCoulomb_PF"``).
    el
        Elasticity model type name, e.g.
        ``"LinearIsotropic3D_EL"``.
    iv
        Internal-variable composition string, e.g.
        ``"BackStress(NullHardeningTensorFunction):"`` (NOTE the
        trailing colon — required by the parser's name-match).
    internal_variables
        ``{name: scalar | tuple}`` — values keyed by internal-variable
        name.  Tuple length must match the IV's declared size
        (e.g. BackStress is 6-vector; scalar IVs accept a single
        value or a 1-tuple).
    model_parameters
        ``{name: scalar}`` — model-parameter dictionary.  All values
        are stored as floats.  When every component of the combination
        is in :data:`_ASDP_PARAMS_BY_COMPONENT` the names are validated
        against :func:`asdp_parameter_schema` at construction: a name
        outside the schema and a missing required name are both
        ``ValueError`` (the fork's ADR-94 parser would refuse the deck
        at run time; ADR 0105 D1 fails at build time instead).  A
        combination with a component outside the table is accepted
        unchanged and the fork validates.  Prefer the typed
        :func:`MohrCoulombSoil` / :func:`MohrCoulombTensionCutoffSoil` /
        :func:`HoekBrownRock` helpers, which emit exactly their schema.
    integration_options
        ``{name: scalar | str}`` — keyed by parser option name.
        Mixed types: ``f_absolute_tol`` / ``f_relative_tol`` /
        ``stress_absolute_tol`` / ``rk45_dT_min`` are floats;
        ``n_max_iterations`` / ``rk45_niter_max`` are ints;
        ``strict_convergence`` is a bool (emitted ``1`` / ``0``);
        ``integration_method`` / ``tangent_type`` /
        ``return_to_yield_surface`` are string enums validated at
        construction against the fork's token lists after ADR-94 and
        ADR-97 (``Backward_Euler_LineSearch`` and
        ``Runge_Kutta_45_Error_Control_old`` are refused with the
        fork's reason; the four EXPLICIT methods warn
        :class:`ASDPlasticIntegrationWarning` unless the deck also
        passes ``experimental_integrator=1``; ``tangent_type
        "Algorithmic"`` raises unless ``integration_method`` is
        ``"Closest_Point"``, ADR-97 D2).  Whether ``Closest_Point`` is
        available for a given YF/PF/EL/IV combination is left to the
        fork, which refuses naming the exact specialization — see
        :func:`MohrCoulombSoil` for the supported families and the
        build floor.  Empty dict = all fork
        defaults (Backward_Euler / Secant / 1e-6 / 100 / Disabled /
        0.01 / 110 / strict off / relative tol off).  ``strict_convergence``
        and ``f_relative_tol`` need a fork build at or after
        :data:`ASDP_MIN_FORK_BUILD`; an older parser drops them silently.
    """

    yf: str
    pf: str
    el: str
    iv: str
    internal_variables: tuple[tuple[str, tuple[float, ...]], ...] = ()
    model_parameters: tuple[tuple[str, float], ...] = ()
    integration_options: tuple[tuple[str, float | int | str], ...] = ()

    def __post_init__(self) -> None:
        for label, value in (
            ("yf", self.yf), ("pf", self.pf),
            ("el", self.el), ("iv", self.iv),
        ):
            if not value:
                raise ValueError(
                    f"ASDPlasticMaterial3D: {label}= must be non-empty"
                )
        # Internal-variable values must be per-tuple of floats.
        for name, values in self.internal_variables:
            if not name:
                raise ValueError(
                    "ASDPlasticMaterial3D: internal_variables key "
                    "must be non-empty"
                )
            if not values:
                raise ValueError(
                    "ASDPlasticMaterial3D: internal_variables "
                    f"{name!r} must have at least one value"
                )
        self._validate_parameter_schema()
        self._validate_integration_options()

    def _validate_integration_options(self) -> None:
        """The fork's token lists, client-side (ADR 0105 D3, ADR 0107)."""
        # Validation reads a dict; ``_emit`` iterates the SEQUENCE and
        # writes every pair.  A duplicated name makes those two disagree,
        # which silently defeats the cross-field ADR-97 D2 rule below
        # (``tangent_type Algorithmic`` + ``tangent_type Secant`` would
        # validate as Secant and still emit Algorithmic).  A repeated
        # option is meaningless in the deck anyway -- refuse it.
        seen: set[str] = set()
        for name, _ in self.integration_options:
            if name in seen:
                raise ValueError(
                    f"ASDPlasticMaterial3D: integration option {name!r} is "
                    f"given more than once. Every option is emitted, so a "
                    f"repeat is ambiguous in the deck and would bypass the "
                    f"client-side token checks."
                )
            seen.add(name)
        opts = dict(self.integration_options)
        method = opts.get("integration_method")
        if method is not None:
            reason = _ASDP_REFUSED_INTEGRATION_METHODS.get(str(method))
            if reason is not None:
                raise ValueError(
                    f"ASDPlasticMaterial3D: integration_method {method!r} is "
                    f"{reason}"
                )
            if method not in _ASDP_INTEGRATION_METHODS:
                raise ValueError(
                    f"ASDPlasticMaterial3D: unknown integration_method "
                    f"{method!r}; valid: "
                    f"{', '.join(sorted(_ASDP_INTEGRATION_METHODS))}."
                )
            if method in _ASDP_EXPLICIT_INTEGRATION_METHODS:
                # Always warns: being explicit (no active yield-drift
                # correction) is a property of the METHOD, not of whether
                # the fork happens to accept the deck.  Deliberately NOT
                # silenced by the fork's ``experimental_integrator`` opt-in
                # -- that token is unknown to every parser before
                # ASDP_CLOSEST_POINT_MIN_BUILD, where the ADR-94 fail-loud
                # parser REJECTS the whole nDMaterial command over it.  A
                # suppression would have made apeGmsh go quiet exactly
                # when it had talked the user into breaking their deck.
                warnings.warn(
                    f"ASDPlasticMaterial3D: integration_method {method!r} "
                    f"is EXPLICIT and carries no active yield-drift "
                    f"correction; the supported implicit pair is "
                    f"Backward_Euler and Closest_Point. A fork build at or "
                    f"after {ASDP_CLOSEST_POINT_MIN_BUILD} additionally "
                    f"REFUSES it outright unless the deck sets the fork's "
                    f"own 'experimental_integrator 1' token (ADR-97 D5) -- "
                    f"but do NOT add that token unconditionally: an older "
                    f"parser does not know it and rejects the material.",
                    ASDPlasticIntegrationWarning,
                    stacklevel=3,
                )
        # ADR-97 D2 -- a static fact about the deck's own two strings, so
        # it is checked here; family/pairing support is NOT (it depends on
        # compile-time markers in the fork's templated instantiations that
        # Python cannot introspect -- the fork's parser fails loud naming
        # the exact YF/PF/IV, and that text is what a user should see).
        if opts.get("tangent_type") == ASDP_ALGORITHMIC_TANGENT:
            if method != "Closest_Point":
                asked = (
                    "the fork default (Backward_Euler)" if method is None
                    else repr(method)
                )
                others = ", ".join(
                    sorted(_ASDP_TANGENT_TYPES - {ASDP_ALGORITHMIC_TANGENT})
                )
                raise ValueError(
                    f"ASDPlasticMaterial3D: tangent_type "
                    f"{ASDP_ALGORITHMIC_TANGENT!r} is the exact consistent "
                    f"tangent of the 'Closest_Point' return map and is "
                    f"refused with any other integration_method (fork "
                    f"ADR-97 D2); this deck asks for {asked}. Set "
                    f"integration_method='Closest_Point', or pick a "
                    f"tangent_type the chosen integrator defines: {others}."
                )
        for key, valid in (
            ("tangent_type", _ASDP_TANGENT_TYPES),
            ("return_to_yield_surface", _ASDP_RETURN_TO_YIELD_SURFACE),
        ):
            value = opts.get(key)
            if value is not None and value not in valid:
                raise ValueError(
                    f"ASDPlasticMaterial3D: unknown {key} {value!r}; valid: "
                    f"{', '.join(sorted(valid))}."
                )

    def _validate_parameter_schema(self) -> None:
        """ADR 0105 D1 — the fork's fail-loud parameter contract, client-side."""
        schema = asdp_parameter_schema(self.yf, self.pf, self.el, self.iv)
        if schema is None:
            return  # a component outside the table: the fork validates
        combo = f"{self.yf} / {self.pf} / {self.el} / {self.iv}"
        given = [name for name, _ in self.model_parameters]
        foreign = [name for name in given if name not in schema]
        if foreign:
            raise ValueError(
                f"ASDPlasticMaterial3D: model parameter {foreign[0]!r} is "
                f"not a parameter of {combo} (foreign: "
                f"{', '.join(foreign)}). The fork's ADR-94 parser refuses an "
                f"unknown name and aborts the nDMaterial command. Schema for "
                f"this combination: {', '.join(sorted(schema))}."
            )
        missing = sorted(schema - _ASDP_OPTIONAL_PARAMS - set(given))
        if missing:
            raise ValueError(
                f"ASDPlasticMaterial3D: {len(missing)} required model "
                f"parameter(s) missing for {combo}: {', '.join(missing)}. "
                f"Every parameter except MassDensity and InitialP0 is "
                f"required by the fork's ADR-94 parser (an unset one used "
                f"to run silently at 0)."
            )

    def _emit(self, emitter: "Emitter", tag: int) -> None:
        args: list[float | int | str] = [self.yf, self.pf, self.el, self.iv]
        args.append("Begin_Internal_Variables")
        for name, values in self.internal_variables:
            args.append(name)
            args.extend(float(v) for v in values)
        args.append("End_Internal_Variables")
        args.append("Begin_Model_Parameters")
        for name, value in self.model_parameters:
            args.append(name)
            args.append(float(value))
        args.append("End_Model_Parameters")
        args.append("Begin_Integration_Options")
        for opt_name, opt_value in self.integration_options:
            args.append(opt_name)
            # Preserve int / float / str distinction so the Tcl emit
            # renders enums (e.g. ``Backward_Euler``) as tokens, not
            # as the float ``Backward_Euler`` would coerce to NaN.
            if isinstance(opt_value, str):
                args.append(opt_value)
            elif isinstance(opt_value, bool):
                # bool BEFORE int — Python's bool isinstance(int) is True.
                args.append(1 if opt_value else 0)
            elif isinstance(opt_value, int):
                args.append(int(opt_value))
            else:
                args.append(float(opt_value))
        args.append("End_Integration_Options")
        emitter.nDMaterial("ASDPlasticMaterial3D", tag, *args)

    def dependencies(self) -> tuple[Primitive, ...]:
        return ()


# ---------------------------------------------------------------------------
# MohrCoulombSoil — typed convenience helper for the SSI rock / soil case
# ---------------------------------------------------------------------------
#
# Constructs an ASDPlasticMaterial3D with the standard
# MohrCoulomb_YF + MohrCoulomb_PF + LinearIsotropic3D_EL
# + BackStress(NullHardeningTensorFunction): composition and emits
# EXACTLY that combination's schema (ADR 0105 D1).  It used to zero-fill
# a 21-name superset (AF_*, DP_*, DuncanChang_*, ...) the way STKO does;
# the fork's ADR-94 parser refuses the deck at the first foreign name.


def _validate_mc_inputs(who: str, *, c: float, phi: float, psi: float) -> None:
    if c < 0:
        raise ValueError(f"{who}: c must be >= 0, got {c!r}")
    if not (0.0 <= phi < 90.0):
        raise ValueError(
            f"{who}: phi must be in [0, 90) degrees, got {phi!r}"
        )
    if not (0.0 <= psi <= phi):
        raise ValueError(
            f"{who}: psi must be in [0, phi] (associated flow "
            f"is psi=phi; non-associated requires psi<phi). Got "
            f"psi={psi!r}, phi={phi!r}."
        )


def _validate_elastic_inputs(
    who: str, *, E: float, nu: float, rho: float,
) -> None:
    if E <= 0:
        raise ValueError(f"{who}: E must be > 0, got {E!r}")
    if not (0.0 <= nu < 0.5):
        raise ValueError(f"{who}: nu must be in [0, 0.5), got {nu!r}")
    if rho < 0:
        raise ValueError(f"{who}: rho must be >= 0, got {rho!r}")


def _asdp_integration_tail(
    *,
    integration_method: str,
    tangent_type: str,
    f_absolute_tol: float,
    f_relative_tol: float,
    stress_absolute_tol: float,
    n_max_iterations: int,
    strict_convergence: bool,
    return_to_yield_surface: str,
    rk45_dT_min: float,
    rk45_niter_max: int,
) -> tuple[tuple[str, float | int | str], ...]:
    """The ``Begin_Integration_Options`` block every typed helper emits."""
    return (
        ("f_absolute_tol", f_absolute_tol),
        ("f_relative_tol", f_relative_tol),
        ("stress_absolute_tol", stress_absolute_tol),
        ("n_max_iterations", n_max_iterations),
        ("strict_convergence", bool(strict_convergence)),
        ("rk45_dT_min", rk45_dT_min),
        ("rk45_niter_max", rk45_niter_max),
        ("return_to_yield_surface", return_to_yield_surface),
        ("integration_method", integration_method),
        ("tangent_type", tangent_type),
    )


def MohrCoulombSoil(
    *,
    c: float,
    phi: float,
    psi: float,
    E: float,
    nu: float,
    rho: float = 0.0,
    ds: float = 1e-5,
    yield_stress: float = 1e10,
    initial_p0: float = 0.0,
    integration_method: str = "Backward_Euler",
    tangent_type: str = "Continuum",
    f_absolute_tol: float = 1e-6,
    f_relative_tol: float = 0.0,
    stress_absolute_tol: float = 1e-6,
    n_max_iterations: int = 100,
    strict_convergence: bool = True,
    return_to_yield_surface: str = "Disabled",
    rk45_dT_min: float = 0.01,
    rk45_niter_max: int = 100,
) -> ASDPlasticMaterial3D:
    """Build an ASDPlasticMaterial3D wired for Mohr-Coulomb soil / rock.

    Replaces the ~30-line dict-of-parameters call to the generic
    :class:`ASDPlasticMaterial3D` for the SSI Cerro Lindo / rock-mass
    case.  Emits exactly the combination's parameter schema and the
    ADR 0105 defaults (``strict_convergence`` on, ``Continuum``
    tangent); the deck needs a fork build at or after
    :data:`ASDP_MIN_FORK_BUILD` for ``strict_convergence`` /
    ``f_relative_tol`` to take effect (an older parser drops them
    silently) and a refusal-propagating host (``LadrunoBrick`` /
    ``TenNodeTetrahedron``) for ``strict_convergence`` to reach the
    analysis at all — ``stdBrick`` swallows it (fork ADR-94 B2).

    Parameters
    ----------
    c, phi, psi
        Mohr-Coulomb cohesion (stress units), friction angle (degrees),
        dilation angle (degrees).
    E, nu, rho
        Linear-elastic Young's modulus, Poisson's ratio, mass density.
        ``rho`` defaults to ``0.0`` (static analysis).
    ds
        Mohr-Coulomb rounding parameter (small number; default ``1e-5``
        matches STKO).
    yield_stress
        Initial scalar yield stress for the ``YieldStress`` internal
        variable.  Default ``1e10`` (effectively unbounded — pure
        Mohr-Coulomb with no scalar hardening cap).
    initial_p0
        Initial confining pressure offset.  Defaults to ``0.0``.
    integration_method
        One of the two IMPLICIT maps — ``"Backward_Euler"`` (default;
        an Ortiz-Simo cutting plane) or ``"Closest_Point"`` (fork
        ADR-97; the fully implicit closest-point projection, the only
        one with an exact consistent tangent) — or one of the four
        EXPLICIT schemes ``"Forward_Euler"``,
        ``"Forward_Euler_Subincrement"``,
        ``"Modified_Euler_Error_Control"``,
        ``"Runge_Kutta_45_Error_Control"``, which warn
        :class:`ASDPlasticIntegrationWarning` and are REFUSED outright
        by a fork build at or after
        :data:`ASDP_CLOSEST_POINT_MIN_BUILD` without
        ``experimental_integrator=1`` (ADR-97 D5).
        ``"Backward_Euler_LineSearch"`` and
        ``"Runge_Kutta_45_Error_Control_old"`` are refused with the
        fork's reason (ADR-94 M7 / M8).

        ``"Closest_Point"`` needs a fork build at or after
        :data:`ASDP_CLOSEST_POINT_MIN_BUILD`, and is supported only for
        MATCHED YF/PF pairs of five families (VonMises, Drucker-Prager
        including the apex, Mohr-Coulomb, MohrCoulombTensionCutoff,
        Hoek-Brown) — 23 of the fork's 46 registered specializations.
        A mixed pairing, ``StiffSoil`` and ``RoundedMohrCoulomb`` are
        refused BY THE FORK, naming the exact YF/PF/IV and citing
        ADR-97 D3; that support table depends on compile-time markers
        inside the fork's templated instantiations and is deliberately
        NOT duplicated here.  All three of these helpers
        (:func:`MohrCoulombSoil`, :func:`MohrCoulombTensionCutoffSoil`,
        :func:`HoekBrownRock`) build a matched pair, so all three are
        in the supported set.
    tangent_type
        One of ``"Continuum"`` (default — fork ADR-84 §9.4; measured
        5.3x fewer global iterations than ``"Secant"`` with identical
        results at convergence, fork ADR-94 M3), ``"Elastic"``,
        ``"Secant"``, ``"Numerical_Algorithmic_FirstOrder"``,
        ``"Numerical_Algorithmic_SecondOrder"``, or ``"Algorithmic"``
        (fork ADR-97; the exact consistent tangent of the
        ``Closest_Point`` map).  ``"Algorithmic"`` raises
        :class:`ValueError` here unless
        ``integration_method="Closest_Point"`` (ADR-97 D2) — no tangent
        the fork ships for ``Backward_Euler`` is the tangent of that
        map (measured against a central difference of the material's
        own committed response: ``Continuum`` 57 % off, ``Secant``
        80 %, ``Elastic`` 103 %).

        For a new non-associated deck of a supported family, prefer
        ``integration_method="Closest_Point"`` with
        ``tangent_type="Algorithmic"``, ``algorithm KrylovNewton`` and
        an unsymmetric solver (``UmfPack`` or ``Pardiso
        -matrixType 0``) — the configuration the fork's own mesh-scale
        measurement found fastest by wall clock and most robust to
        convergence (24000-DOF strip footing: 12/12 push steps in 78 s
        against 7/12 in 504 s for ``Backward_Euler``).  This is
        guidance, not a default: the defaults here stay the fork's
        shipped ones until the fork itself flips them.
    f_absolute_tol, stress_absolute_tol, n_max_iterations
        Integration solver tolerances + iteration cap.
    f_relative_tol
        ``0.0`` (default) keeps the absolute tolerance alone — the fork's
        own default.  When set, the yield-function tolerance becomes
        ``max(f_absolute_tol, f_relative_tol * strength scale)`` so the
        same problem converges in kPa and in Pa (fork ADR-94 M5 measured
        the kPa deck passing 20/20 and the Pa deck refused on step 1
        with the absolute default).  Rock-scale decks should set it;
        ``1e-8`` is the fork's suggested start for Hoek-Brown at
        50 MPa.
    strict_convergence
        ``True`` (default): a non-converged or inadmissible state is
        REFUSED instead of committed (fork ADR-84 P2a, effective on
        every integrator and failure path since ADR-94).  A deck that
        used to finish with wrong stresses now fails at the step.
    return_to_yield_surface
        ``"Disabled"`` (default — STKO behavior), ``"One_Step_Return"``,
        or ``"Iterative_Return"``.
    rk45_dT_min, rk45_niter_max
        RK45 sub-step controls (only used when ``integration_method``
        is an RK45 variant).

    Returns
    -------
    ASDPlasticMaterial3D
        Frozen generic-class instance ready to register via
        ``ops.nDMaterial.ASDPlasticMaterial3D(...)`` or to pass
        directly to ``ops.register(...)``.
    """
    _validate_mc_inputs("MohrCoulombSoil", c=c, phi=phi, psi=psi)
    _validate_elastic_inputs("MohrCoulombSoil", E=E, nu=nu, rho=rho)

    return ASDPlasticMaterial3D(
        yf="MohrCoulomb_YF",
        pf="MohrCoulomb_PF",
        el="LinearIsotropic3D_EL",
        iv="BackStress(NullHardeningTensorFunction):",
        # Only ``BackStress`` is a valid IV for this YF/PF/IV combination
        # — the MohrCoulomb_YF declares one internal variable
        # (BackStress, size 6).  DP_cohesion / YieldStress are accepted
        # by the parser but silently dropped because
        # ``getInternalVariableSizeByName(name)`` returns 0 for unknown
        # names.  Emit only the recognized IV to keep the deck minimal.
        internal_variables=(
            ("BackStress", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
        ),
        model_parameters=(
            # Exactly the MohrCoulomb_YF / _PF + LinearIsotropic3D_EL
            # schema (ADR 0105 D1); nothing foreign, nothing missing.
            ("YoungsModulus", E),
            ("PoissonsRatio", nu),
            ("MC_phi", phi),
            ("MC_c", c),
            ("MC_ds", ds),
            ("MC_psi", psi),
            ("MassDensity", rho),
            ("InitialP0", initial_p0),
        ),
        integration_options=_asdp_integration_tail(
            integration_method=integration_method,
            tangent_type=tangent_type,
            f_absolute_tol=f_absolute_tol,
            f_relative_tol=f_relative_tol,
            stress_absolute_tol=stress_absolute_tol,
            n_max_iterations=n_max_iterations,
            strict_convergence=strict_convergence,
            return_to_yield_surface=return_to_yield_surface,
            rk45_dT_min=rk45_dT_min,
            rk45_niter_max=rk45_niter_max,
        ),
    )


# ---------------------------------------------------------------------------
# MohrCoulombTensionCutoffSoil / HoekBrownRock — the two other typed helpers
# (ADR 0105 D5).  Same build as MohrCoulombSoil: exact schema, D2 defaults,
# PlaneStrain-wrappable.  DruckerPrager / VonMises stay on the generic class.
# ---------------------------------------------------------------------------


def MohrCoulombTensionCutoffSoil(
    *,
    c: float,
    phi: float,
    psi: float,
    tension_cutoff: float,
    E: float,
    nu: float,
    rho: float = 0.0,
    ds: float = 1e-5,
    initial_p0: float = 0.0,
    integration_method: str = "Backward_Euler",
    tangent_type: str = "Continuum",
    f_absolute_tol: float = 1e-6,
    f_relative_tol: float = 0.0,
    stress_absolute_tol: float = 1e-6,
    n_max_iterations: int = 100,
    strict_convergence: bool = True,
    return_to_yield_surface: str = "Disabled",
    rk45_dT_min: float = 0.01,
    rk45_niter_max: int = 100,
) -> ASDPlasticMaterial3D:
    """Mohr-Coulomb with a Rankine tension cut-off (fork ADR-84 composite).

    ``MohrCoulombTensionCutoff_YF / _PF + LinearIsotropic3D_EL +
    BackStress(NullHardeningTensorFunction):`` — the Cerro Lindo rock-mass
    material.  Emits exactly the combination's schema (``MohrCoulombSoil``'s
    eight names plus ``TC_min_stress``) with the ADR 0105 defaults; the
    same fork-build and host requirements as :func:`MohrCoulombSoil`.

    Parameters
    ----------
    c, phi, psi, E, nu, rho, ds, initial_p0
        As :func:`MohrCoulombSoil`.
    tension_cutoff
        The Rankine limit on the major principal stress, **tension
        positive** (``f_TC = sigma_max - TC_min_stress`` in the fork).
        Must be ``>= 0``; the fork caps the effective cut-off at the
        Mohr-Coulomb apex, ``min(tension_cutoff, c * cot(phi))``.
    integration_method, tangent_type, ..., rk45_niter_max
        As :func:`MohrCoulombSoil`.
    """
    _validate_mc_inputs("MohrCoulombTensionCutoffSoil", c=c, phi=phi, psi=psi)
    _validate_elastic_inputs("MohrCoulombTensionCutoffSoil", E=E, nu=nu, rho=rho)
    if tension_cutoff < 0:
        raise ValueError(
            "MohrCoulombTensionCutoffSoil: tension_cutoff must be >= 0 "
            f"(tension positive), got {tension_cutoff!r}"
        )
    return ASDPlasticMaterial3D(
        yf="MohrCoulombTensionCutoff_YF",
        pf="MohrCoulombTensionCutoff_PF",
        el="LinearIsotropic3D_EL",
        iv="BackStress(NullHardeningTensorFunction):",
        internal_variables=(
            ("BackStress", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
        ),
        model_parameters=(
            ("YoungsModulus", E),
            ("PoissonsRatio", nu),
            ("MC_phi", phi),
            ("MC_c", c),
            ("MC_ds", ds),
            ("MC_psi", psi),
            ("TC_min_stress", tension_cutoff),
            ("MassDensity", rho),
            ("InitialP0", initial_p0),
        ),
        integration_options=_asdp_integration_tail(
            integration_method=integration_method,
            tangent_type=tangent_type,
            f_absolute_tol=f_absolute_tol,
            f_relative_tol=f_relative_tol,
            stress_absolute_tol=stress_absolute_tol,
            n_max_iterations=n_max_iterations,
            strict_convergence=strict_convergence,
            return_to_yield_surface=return_to_yield_surface,
            rk45_dT_min=rk45_dT_min,
            rk45_niter_max=rk45_niter_max,
        ),
    )


def HoekBrownRock(
    *,
    E: float,
    nu: float,
    sigci: float,
    mb: float,
    s: float,
    a: float,
    mb_psi: float | None = None,
    ds: float = 0.0,
    rho: float = 0.0,
    initial_p0: float = 0.0,
    integration_method: str = "Backward_Euler",
    tangent_type: str = "Continuum",
    f_absolute_tol: float = 1e-6,
    f_relative_tol: float = 0.0,
    stress_absolute_tol: float = 1e-6,
    n_max_iterations: int = 100,
    strict_convergence: bool = True,
    return_to_yield_surface: str = "Disabled",
    rk45_dT_min: float = 0.01,
    rk45_niter_max: int = 100,
) -> ASDPlasticMaterial3D:
    """Generalized Hoek-Brown rock mass (``HoekBrown_YF / HoekBrown_PF``).

    ``HoekBrown_YF / HoekBrown_PF + LinearIsotropic3D_EL +
    BackStress(NullHardeningTensorFunction):``, emitting exactly the
    combination's schema with the ADR 0105 defaults.  Takes the rock-mass
    constants ``mb, s, a`` directly: deriving them from ``mi, GSI, D``
    (Hoek & Brown 2018) is the caller's job — the fork's
    ``HoekBrown_Utils.h`` formulas are one-liners and are not duplicated
    here.  In net tension the fork yields at the textbook tensile
    strength ``-s * sigci / mb`` (fork PR #806).

    Parameters
    ----------
    E, nu, rho, initial_p0
        As :func:`MohrCoulombSoil`.
    sigci
        Unconfined compressive strength of the intact rock (stress units,
        ``> 0``).
    mb, s, a
        Rock-mass Hoek-Brown constants (``mb > 0``, ``0 < s <= 1``,
        ``0 < a <= 1``).
    mb_psi
        The ``mb`` of the plastic potential.  ``None`` (default) uses
        ``mb`` — associated flow.
    ds
        Perturbation of the yield function's numerical derivative
        (``HB_ds``); ``0.0`` is the fork's own test value.
    f_relative_tol
        Rock-scale decks should set it — ``1e-8`` is the fork's suggested
        start for Hoek-Brown at 50 MPa (fork ADR-94 M5): the absolute
        tolerance alone is a verdict on the unit system.
    integration_method, tangent_type, ..., rk45_niter_max
        As :func:`MohrCoulombSoil`.
    """
    _validate_elastic_inputs("HoekBrownRock", E=E, nu=nu, rho=rho)
    if sigci <= 0:
        raise ValueError(f"HoekBrownRock: sigci must be > 0, got {sigci!r}")
    if mb <= 0:
        raise ValueError(f"HoekBrownRock: mb must be > 0, got {mb!r}")
    if not (0.0 < s <= 1.0):
        raise ValueError(f"HoekBrownRock: s must be in (0, 1], got {s!r}")
    if not (0.0 < a <= 1.0):
        raise ValueError(f"HoekBrownRock: a must be in (0, 1], got {a!r}")
    if mb_psi is None:
        mb_psi = mb
    elif mb_psi <= 0:
        raise ValueError(f"HoekBrownRock: mb_psi must be > 0, got {mb_psi!r}")
    return ASDPlasticMaterial3D(
        yf="HoekBrown_YF",
        pf="HoekBrown_PF",
        el="LinearIsotropic3D_EL",
        iv="BackStress(NullHardeningTensorFunction):",
        internal_variables=(
            ("BackStress", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
        ),
        model_parameters=(
            ("YoungsModulus", E),
            ("PoissonsRatio", nu),
            ("HB_sigci", sigci),
            ("HB_mb", mb),
            ("HB_s", s),
            ("HB_a", a),
            ("HB_mb_psi", mb_psi),
            ("HB_ds", ds),
            ("MassDensity", rho),
            ("InitialP0", initial_p0),
        ),
        integration_options=_asdp_integration_tail(
            integration_method=integration_method,
            tangent_type=tangent_type,
            f_absolute_tol=f_absolute_tol,
            f_relative_tol=f_relative_tol,
            stress_absolute_tol=stress_absolute_tol,
            n_max_iterations=n_max_iterations,
            strict_convergence=strict_convergence,
            return_to_yield_surface=return_to_yield_surface,
            rk45_dT_min=rk45_dT_min,
            rk45_niter_max=rk45_niter_max,
        ),
    )
