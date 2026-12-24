"""
Typed primitives for OpenSees ``nDMaterial`` commands.

Phase 1B ships the priority-1 set: ``ElasticIsotropic``,
``J2Plasticity``, ``DruckerPrager``. The site-response soil family
(``PressureIndependMultiYield``, ``PressureDependMultiYield(02)``,
``PM4Sand``, ``PM4Silt``) lives in :mod:`.nd_soil` and is re-exported
here. The critical-state sand pair ``ManzariDafalias``
(SANISAND-2004) and ``SAniSandMS`` (SANISAND-MS memory surface) are
exposed here, with their parameter sets
audited against the vanilla C++ parsers.

Per P12, every user-facing parameter is a fully typed keyword on the
matching dataclass and on the namespace method. The OpenSees-vocabulary
varargs only appear inside ``_emit`` where the boundary is internal.

The Tcl signatures these classes emit:

* ``nDMaterial ElasticIsotropic tag E nu rho``
* ``nDMaterial J2Plasticity tag K G sig0 sigInf delta H eta``
* ``nDMaterial DruckerPrager tag K G sigmaY rho rhoBar Kinf Ko delta1
  delta2 H theta <density <atm>>``
"""
from __future__ import annotations

import math
import numbers
import warnings
from dataclasses import dataclass
import re
import sys
from typing import TYPE_CHECKING, Any, ClassVar, Literal

if TYPE_CHECKING:
    # `Self` is 3.11+, but this module must import on the 3.10 that
    # `requires-python` promises. It appears only in the string
    # annotation on `with_law`, and the module runs
    # `from __future__ import annotations`, so it is never needed at run
    # time — guarding it with TYPE_CHECKING costs nothing and adds no
    # runtime dependency. The inner version split keeps a type checker
    # pointed at 3.10 happy too (typeshed ships the typing_extensions
    # stubs, so this resolves without the package being installed).
    if sys.version_info >= (3, 11):
        from typing import Self
    else:
        from typing_extensions import Self

from . import _asdconcrete_laws as _laws
from . import _ladruno_j2 as _lj2
from .._internal.tag_resolution import resolve_tag
from .._internal.types import NDMaterial, Primitive, UniaxialMaterial
# Defined in a leaf module so the emitters can share them; re-exported here
# beside the other build floors. Set the floors in ``_rc_c2_flags``.
from .._rc_c2_flags import (
    LADRUNO_RC_C2_MIN_BUILD,
    LADRUNO_RC_CRACK_GATE_MIN_BUILD,
    LADRUNO_RC_CRACK_SHEAR_MIN_BUILD,
    LADRUNO_RC_DUAL_TANGENT_MIN_BUILD,
    LadrunoRCBuildWarning,
)
from ..emitter.base import Emitter
# The site-response soil family lives in its own module; re-exported here
# so ``material.nd`` stays the one import path for nD materials.
from .nd_soil import (
    PM4Sand,
    PM4Silt,
    PressureDependMultiYield,
    PressureDependMultiYield02,
    PressureIndependMultiYield,
)


__all__ = [
    "ElasticIsotropic",
    "J2Plasticity",
    "J2PlasticityNoYieldWarning",
    "DruckerPrager",
    "ManzariDafalias",
    "SAniSandMS",
    "LadrunoSANISAND",
    "SanisandIntegrationWarning",
    "ASDPlasticMaterial3D",
    "MohrCoulombSoil",
    "MohrCoulombTensionCutoffSoil",
    "HoekBrownRock",
    "PlaneStrain",
    "PlateRebar",
    "PlateFromPlaneStress",
    "PlateFiber",
    "PlaneStressRebar",
    "ASDConcrete3D",
    "ASDRegularizationWarning",
    "ASDImplexAlphaIgnoredWarning",
    "ASDPlasticIntegrationWarning",
    "ASDP_MIN_FORK_BUILD",
    "SANISAND_IMPLEX_FACTOR_MIN_BUILD",
    "SANISAND_SCHEME2_CAP_MIN_BUILD",
    "SANISAND_PRE_FLOOR_MIN_BUILD",
    "LADRUNO_CONCRETE3D_TENSION_LAW_MIN_BUILD",
    "LADRUNO_CONCRETE3D_FLOW_POTENTIAL_MIN_BUILD",
    "LADRUNO_RC_C2_MIN_BUILD",
    "LADRUNO_RC_CRACK_GATE_MIN_BUILD",
    "LADRUNO_RC_CRACK_SHEAR_MIN_BUILD",
    "LADRUNO_RC_DUAL_TANGENT_MIN_BUILD",
    "LadrunoRCBuildWarning",
    "asdp_parameter_schema",
    "LadrunoJ2",
    "LadrunoJ2Finite",
    "LadrunoConcrete3D",
    "LadrunoRCConcrete",
    "LadrunoRCFiniteStrain",
    "LadrunoCohesiveHingeBiaxial",
    "LogStrain",
    "LogStrain2D",
    "InitDefGrad",
    "StagedStrain",
    "PressureIndependMultiYield",
    "PressureDependMultiYield",
    "PressureDependMultiYield02",
    "PM4Sand",
    "PM4Silt",
]


# ---------------------------------------------------------------------------
# ElasticIsotropic — 3-D / 2-D linear elastic continuum material
# ---------------------------------------------------------------------------

@dataclass(frozen=True, kw_only=True, slots=True)
class ElasticIsotropic(NDMaterial):
    """Linear-elastic isotropic continuum material.

    Tcl signature::

        nDMaterial ElasticIsotropic $tag $E $nu <$rho>

    Parameters
    ----------
    E
        Young's modulus. Must be strictly positive.
    nu
        Poisson's ratio. OpenSees enforces ``0 <= nu < 0.5``.
    rho
        Mass density. Defaults to ``0.0`` (statics). Must be ``>= 0``.
    """

    E: float
    nu: float
    rho: float = 0.0

    def __post_init__(self) -> None:
        if self.E <= 0:
            raise ValueError(
                f"ElasticIsotropic: E must be > 0, got {self.E!r}"
            )
        if not (0.0 <= self.nu < 0.5):
            raise ValueError(
                f"ElasticIsotropic: nu must be in [0, 0.5), got {self.nu!r}"
            )
        if self.rho < 0:
            raise ValueError(
                f"ElasticIsotropic: rho must be >= 0, got {self.rho!r}"
            )

    def _emit(self, emitter: Emitter, tag: int) -> None:
        emitter.nDMaterial("ElasticIsotropic", tag, self.E, self.nu, self.rho)

    def dependencies(self) -> tuple[Primitive, ...]:
        return ()


# ---------------------------------------------------------------------------
# J2Plasticity — von Mises plasticity with isotropic + nonlinear hardening
# ---------------------------------------------------------------------------

#: The relative tolerance of ``J2Plasticity::plastic_integrator``
#: (``SRC/material/nD/J2Plasticity.cpp``: ``tolerance = 1.0e-8*sigma_0``).
#: The return map seeds ``resid = 1.0`` and loops
#: ``while (fabs(resid) > tolerance)``, so once ``1.0e-8*sig0 >= 1.0`` the
#: Newton loop never runs, ``gamma`` stays 0 and the material returns the
#: elastic trial stress with no plastic strain (#1321).
_J2_INTEGRATOR_RTOL = 1.0e-8


class J2PlasticityNoYieldWarning(UserWarning):
    """Raised (as a warning) for a ``J2Plasticity`` that can never yield.

    Upstream ``J2Plasticity::plastic_integrator`` (stock OpenSees and the
    Ladruno fork alike) compares an absolute residual seed of ``1.0``
    against the tolerance ``1e-8*sig0``. At ``sig0 >= 1e8`` (any steel in
    Pa) the return map is skipped, so every ``J2Plasticity`` view
    (``J2PlaneStress``, ``J2PlaneStrain``, ``J2ThreeDimensional``,
    ``J2PlateFiber``, ...) stays elastic past yield with no error. The
    trigger is ``sig0`` alone: ``sigInf`` does not enter the tolerance.

    Subclass of :class:`UserWarning` so it can be silenced per-call or
    promoted to an error in CI via
    ``pytest -W error::...J2PlasticityNoYieldWarning``, the warn-as-contract
    idiom (cf. :class:`SanisandIntegrationWarning`). The defect is
    upstream's and the deck is well-formed, so this never blocks emit.
    """


@dataclass(frozen=True, kw_only=True, slots=True)
class J2Plasticity(NDMaterial):
    """von-Mises (J2) plasticity with combined nonlinear hardening.

    Tcl signature::

        nDMaterial J2Plasticity $tag $K $G $sig0 $sigInf $delta $H <$eta>

    Parameters
    ----------
    K
        Bulk modulus. Must be strictly positive.
    G
        Shear modulus. Must be strictly positive.
    sig0
        Initial yield stress (von-Mises radius at zero plastic strain).
        Must be strictly positive.
    sigInf
        Saturation yield stress (asymptote of the exponential hardening
        term). ``sigInf >= sig0`` for monotonic hardening.
    delta
        Exponential decay rate for the saturation term. Must be ``>= 0``.
    H
        Linear isotropic hardening modulus. Must be ``>= 0``.
    eta
        Viscoplastic regularization parameter. Defaults to ``0.0``
        (rate-independent). Must be ``>= 0``.
    """

    K: float
    G: float
    sig0: float
    sigInf: float
    delta: float
    H: float
    eta: float = 0.0

    def __post_init__(self) -> None:
        if self.K <= 0:
            raise ValueError(f"J2Plasticity: K must be > 0, got {self.K!r}")
        if self.G <= 0:
            raise ValueError(f"J2Plasticity: G must be > 0, got {self.G!r}")
        if self.sig0 <= 0:
            raise ValueError(
                f"J2Plasticity: sig0 must be > 0, got {self.sig0!r}"
            )
        if self.delta < 0:
            raise ValueError(
                f"J2Plasticity: delta must be >= 0, got {self.delta!r}"
            )
        if self.H < 0:
            raise ValueError(
                f"J2Plasticity: H must be >= 0, got {self.H!r}"
            )
        if self.eta < 0:
            raise ValueError(
                f"J2Plasticity: eta must be >= 0, got {self.eta!r}"
            )
        # Same arithmetic as the C++ loop guard: it skips the return map
        # iff ``fabs(1.0) > 1e-8*sig0`` is false.
        if _J2_INTEGRATOR_RTOL * self.sig0 >= 1.0:
            warnings.warn(
                f"J2Plasticity: sig0={self.sig0!r} >= 1e8 never yields. "
                "OpenSees' J2Plasticity return map stops on "
                "|resid| > 1e-8*sig0 with resid seeded at 1.0, so at this "
                "magnitude the plastic correction is skipped and the "
                "material stays elastic past yield, silently (every "
                "J2PlaneStress/J2PlaneStrain/J2ThreeDimensional view). "
                "Work in MPa (N, mm) so sig0 < 1e8, or use "
                "ops.nDMaterial.LadrunoJ2 on the Ladruno fork.",
                J2PlasticityNoYieldWarning,
                stacklevel=3,
            )

    def _emit(self, emitter: Emitter, tag: int) -> None:
        emitter.nDMaterial(
            "J2Plasticity",
            tag,
            self.K,
            self.G,
            self.sig0,
            self.sigInf,
            self.delta,
            self.H,
            self.eta,
        )

    def dependencies(self) -> tuple[Primitive, ...]:
        return ()


# ---------------------------------------------------------------------------
# DruckerPrager — pressure-dependent plasticity for soils / concrete
# ---------------------------------------------------------------------------

#: Minimum fork build for the ADR-95 ``DruckerPrager`` return map
#: (``ops.ladrunoBuild()``, fork PR #803 merged as ``61b3efa04``,
#: 2026-09-08). Documented, not enforced — same as
#: :data:`ASDP_MIN_FORK_BUILD`, a bare hash cannot prove ancestry. An older
#: build parses and runs the identical deck; what it gets wrong is the
#: answer (see the class docstring), so there is nothing to refuse at
#: construction.
DP_ADR95_MIN_FORK_BUILD = "61b3efa04"


@dataclass(frozen=True, kw_only=True, slots=True)
class DruckerPrager(NDMaterial):
    """Drucker-Prager elasto-plastic continuum material.

    Tcl signature::

        nDMaterial DruckerPrager $tag $K $G $sigmaY \\
            $rho $rhoBar $Kinf $Ko $delta1 $delta2 $H $theta \\
            <$density <$atm>>

    Parameters
    ----------
    K
        Bulk modulus. Must be strictly positive.
    G
        Shear modulus. Must be strictly positive.
    sigmaY
        Initial cohesive yield strength (von-Mises radius at zero
        plastic strain). Must be strictly positive. On a weightless or
        lightly confined frictional deck it doubles as an APEX
        REGULARISER: a small, explicitly non-physical value (0.2 kPa on
        the fork's deck) puts the tension cutoff at
        ``I1 = sqrt(2/3) * sigmaY / rho`` (~0.8 kPa there), i.e.
        essentially "no tension", which is what lets
        the first tensile Gauss points beside a footing edge return
        instead of stalling the step. Document it as a regulariser, not
        as cohesion.
    rho
        Drucker-Prager friction parameter (yield surface slope).
        Must be ``>= 0``.
    rhoBar
        Plastic-flow direction parameter (associated when
        ``rhoBar == rho``). Must be ``>= 0``.
    Kinf
        Saturation isotropic hardening parameter. Must be ``>= 0``.
    Ko
        Initial isotropic hardening parameter. Must be ``>= 0``.
    delta1
        Exponential rate for the saturation hardening term. Must be ``>= 0``.
    delta2
        Tension-cap exponential evolution parameter. Must be ``>= 0``.
    H
        Linear isotropic hardening modulus. Must be ``>= 0``.
    theta
        Mixed isotropic / kinematic hardening fraction
        (``0`` = purely kinematic, ``1`` = purely isotropic). OpenSees
        accepts ``0 <= theta <= 1``.
    density
        Mass density, the optional thirteenth positional argument. The
        parser's own default is ``0.0``; leaving it at ``0.0`` emits the
        eleven-double line unchanged. Must be ``>= 0``.
    atm
        Atmospheric reference pressure for the pressure-dependent
        stiffness update, the optional fourteenth positional argument.
        ``None`` (the default) omits it, which lets the parser apply its
        own default of ``101.0``. Because the parser reads it
        positionally, giving ``atm`` also emits ``density``. Must be
        ``> 0`` when given.

    Notes
    -----
    Both trailing arguments are optional in ``OPS_DruckerPragerMaterial``
    (``UWmaterials/DruckerPrager.cpp``), which accepts 12, 13 or 14
    arguments. apeGmsh emits the shortest form that carries the requested
    values, so a material that touches neither keyword produces exactly
    the line it produced before they existed.

    **Fork ADR-95 — the tension-cutoff return map (build**
    ``DP_ADR95_MIN_FORK_BUILD`` **and later).** Every build before fork
    PR #803 never assembled the tension-cutoff residual row of the
    two-surface return map, so a Gauss point crossing the cutoff kept an
    unreturned stress and a pathological consistent tangent. Nothing in
    this class changes — same arguments, same emitted line — but the
    ANSWERS do: any path that reached ``I1 >= T`` was not on the yield
    surface at all before the fix, and cone-only paths move by <= 1.3e-5
    relative (the tangent's radial-return term divided by the returned
    norm instead of the trial one). On the fork's Prandtl-Reissner
    strip-footing deck the defect killed every quadratic element on the
    step floor at 30-77 % of the collapse load while the linear b-bar
    hex plateaued correctly — a false collapse that looks like a mesh or
    material problem. Quadratic solids (``LadrunoBrick20``,
    ``BezierTet10``, ``TenNodeTetrahedron``) are usable on collapse decks
    from that build on. Of the three only ``BezierTet10`` carries a b-bar
    knob, and ``BezierTet10(bbar=True)`` is the tightest plateau — it is
    exactly isochoric at zero dilatancy; standard-integration tets
    over-shoot, and ``LadrunoBrick20(formulation="uri")`` loses rank once
    all eight Gauss points yield. Non-associated flow
    (``rhoBar != rho``) makes the tangent unsymmetric — use ``UmfPack``,
    ``Pardiso``, ``Mumps`` or ``FullGeneral``, never ``ProfileSPD`` /
    ``BandSPD``. See ``internal_docs/guide_ladruno_adr95_druckerprager_fix.md``.

    That build also adds two read-only diagnostics, both MATERIAL-level:
    ``material.ladrunoBranch`` (8 floats — branch 0 elastic / 1 cone /
    2 cutoff / 3 corner, the two plastic multipliers, both trial yield
    values, the forced-accept flag, ``I1``, and ``detAmin``) and
    ``material.ladrunoTangent`` (36 floats). Pass ``ladrunoBranch`` to
    ``ops.recorder.Ladruno`` / ``MPCO`` with the ``material.`` prefix; the
    bare token records nothing and is refused. ``ladrunoTangent`` is
    accepted by the recorder but ``Results`` names no columns for it yet
    and drops all 36 with a ``GaussColumnDroppedWarning`` — writing it
    today buys nothing. An empty reply from
    ``ops.eleResponse(e, "material", gp, "ladrunoBranch")`` means a
    pre-``61b3efa04`` engine — the cheapest capability probe there is.
    """

    K: float
    G: float
    sigmaY: float
    rho: float
    rhoBar: float
    Kinf: float
    Ko: float
    delta1: float
    delta2: float
    H: float
    theta: float
    density: float = 0.0
    atm: float | None = None

    def __post_init__(self) -> None:
        if self.K <= 0:
            raise ValueError(f"DruckerPrager: K must be > 0, got {self.K!r}")
        if self.G <= 0:
            raise ValueError(f"DruckerPrager: G must be > 0, got {self.G!r}")
        if self.sigmaY <= 0:
            raise ValueError(
                f"DruckerPrager: sigmaY must be > 0, got {self.sigmaY!r}"
            )
        for name, value in (
            ("rho", self.rho),
            ("rhoBar", self.rhoBar),
            ("Kinf", self.Kinf),
            ("Ko", self.Ko),
            ("delta1", self.delta1),
            ("delta2", self.delta2),
            ("H", self.H),
            ("density", self.density),
        ):
            if value < 0:
                raise ValueError(
                    f"DruckerPrager: {name} must be >= 0, got {value!r}"
                )
        if not (0.0 <= self.theta <= 1.0):
            raise ValueError(
                f"DruckerPrager: theta must be in [0, 1], got {self.theta!r}"
            )
        if self.atm is not None and self.atm <= 0:
            raise ValueError(
                f"DruckerPrager: atm must be > 0, got {self.atm!r}"
            )

    def _emit(self, emitter: Emitter, tag: int) -> None:
        emitter.nDMaterial(
            "DruckerPrager",
            tag,
            self.K,
            self.G,
            self.sigmaY,
            self.rho,
            self.rhoBar,
            self.Kinf,
            self.Ko,
            self.delta1,
            self.delta2,
            self.H,
            self.theta,
            *self._optional_tail(),
        )

    def _optional_tail(self) -> tuple[float, ...]:
        """The trailing ``density`` / ``atm`` pair, shortest form first.

        ``atm`` is positional, so asking for it also emits ``density``.
        """
        if self.atm is not None:
            return (self.density, self.atm)
        if self.density != 0.0:
            return (self.density,)
        return ()

    def dependencies(self) -> tuple[Primitive, ...]:
        return ()


# ---------------------------------------------------------------------------
# SANISAND family — ManzariDafalias (2004) and SAniSandMS (memory surface)
# ---------------------------------------------------------------------------
#
# Two vanilla-OpenSees critical-state sand plasticity models, both registered
# in the openseespy interpreter map (so every emit target works).  They share
# the first fifteen required doubles; ``SAniSandMS`` swaps the
# fabric-dilatancy pair ``(z_max, cz)`` for the memory-surface trio
# ``(zeta, mu0, beta)``.
#
# Both parsers read the five optional integration arguments positionally into
# a fixed array, so a partial tail misaligns them.  apeGmsh therefore emits
# the tail all-or-nothing: either none of the five, or all five.

#: ``ManzariDafalias`` parser defaults for the optional tail
#: ``(IntScheme, TanType, JacoType, TolF, TolR)``.
_MANZARI_TAIL_DEFAULTS: tuple[int, int, int, float, float] = (
    1, 0, 1, 1e-7, 1e-7
)

#: ``SAniSandMS`` parser defaults for the same tail — RungeKutta4 and the
#: continuum elasto-plastic tangent, unlike ManzariDafalias.
#: The three ``-implexFactor`` modes the fork accepts (ADR 92 P2-9).  Only
#: ``fixed`` is gate-passed; ``control`` is measured-REFUTED and
#: ``controlIter`` is TIMs-campaign-only.
_SANISAND_IMPLEX_FACTORS: tuple[str, ...] = ("fixed", "control", "controlIter")

_SANISANDMS_TAIL_DEFAULTS: tuple[int, int, int, float, float] = (
    3, 2, 1, 1e-7, 1e-7
)

#: Integration schemes whose dispatch actually reaches
#: ``ManzariDafalias::ModifiedEuler()`` — the ONE site that reads the
#: ``-honorTolR`` / ``-maxSubsteps`` seam.  Mirrors the fork's own
#: ``LadrunoSANISAND::schemeReachesModifiedEuler`` (read the dispatch, not
#: the names): 0 (MAXENE_MFE) and 1 (ModifiedEuler) route there directly.
#: So does 2 (``INT_LSANISAND_BackwardEuler``) — but only CONDITIONALLY:
#: ``BackwardEuler_CPPM``'s own recursive-halving ladder falls back to
#: ``explicit_integrator`` on non-convergence or ladder exhaustion, and
#: that call hits the base switch's ``default:`` -> ModifiedEuler, the
#: same seam. The predicate answers "can the cap ever bind on this
#: scheme", not "does every step of this scheme route there" —
#: conditional, fallback-only routing still earns membership (fork
#: `LadrunoSANISAND.cpp:1193-1215`, build `049b295fc`). Measured directly:
#: a `-maxSubsteps 100` cap turned a run that completed 40/40 steps
#: uncapped (up to 1282 substeps) into one that refuses at step 18 (#845).
#: 7 is named INT_MAXSTR_MFE and does NOT reach it — its inner switch
#: selects ForwardEuler in BOTH branches.  45 already honours ``mTolR``
#: unconditionally, which is WHY the seam was needed for ModifiedEuler
#: and not for it.
_SCHEMES_REACHING_MODIFIED_EULER: frozenset[int] = frozenset({0, 1, 2})
# The fork's own catch-all is `s > 9 && s != 45` over [0, 255]; apeGmsh
# does not mirror it here because __post_init__ (below) already refuses
# any int_scheme outside (0..9, 45), so no value > 9 (other than 45) can
# ever reach this set's membership test.


def _validate_sanisand_bounds(
    cls_name: str,
    *,
    G0: float,
    nu: float,
    e_init: float,
    Mc: float,
    lambda_c: float,
    e0: float,
    P_atm: float,
    m: float,
    rho: float,
) -> None:
    """Physical bounds shared by the two SANISAND primitives."""
    for name, value in (
        ("G0", G0),
        ("Mc", Mc),
        ("P_atm", P_atm),
        ("e_init", e_init),
        ("e0", e0),
        ("m", m),
        ("lambda_c", lambda_c),
    ):
        if value <= 0:
            raise ValueError(f"{cls_name}: {name} must be > 0, got {value!r}")
    if rho < 0:
        raise ValueError(f"{cls_name}: rho must be >= 0, got {rho!r}")
    if not (0.0 <= nu < 0.5):
        raise ValueError(f"{cls_name}: nu must be in [0, 0.5), got {nu!r}")


@dataclass(frozen=True, kw_only=True, slots=True)
class ManzariDafalias(NDMaterial):
    r"""``nDMaterial ManzariDafalias`` — SANISAND-2004 critical-state sand.

    Tcl signature::

        nDMaterial ManzariDafalias $tag $G0 $nu $e_init $Mc $c $lambda_c \
            $e0 $ksi $P_atm $m $h0 $Ch $nb $A0 $nd $z_max $cz $Rho \
            <$IntScheme $TanType $JacoType $TolF $TolR>

    Eighteen required doubles plus an optional five-argument integration
    tail. The tail is emitted **all-or-nothing** (both parsers read it
    positionally into a fixed array, so a partial tail misaligns): leave
    every optional at its default and only the required block is emitted;
    change any one and all five are emitted.

    Parameters
    ----------
    G0
        Dimensionless elastic shear-modulus constant. Must be > 0.
    nu
        Poisson's ratio. Must be in ``[0, 0.5)``.
    e_init
        Initial void ratio. Must be > 0.
    Mc
        Critical-state stress ratio in triaxial compression. Must be > 0.
    c
        Extension/compression strength ratio ``Me / Mc``.
    lambda_c
        Slope of the critical-state line in ``e``-``(p/P_atm)^ksi`` space.
        Must be > 0.
    e0
        Void ratio at ``p = 0`` on the critical-state line. Must be > 0.
    ksi
        Critical-state-line curvature exponent.
    P_atm
        Atmospheric pressure, in the model's stress units. Must be > 0.
    m
        Opening of the yield-surface cone (bounding-wedge half-angle).
        Must be > 0.
    h0
        Bounding-surface hardening constant.
    Ch
        Void-ratio dependence of the hardening modulus.
    nb
        Bounding-surface parameter (state-parameter exponent).
    A0
        Dilatancy constant.
    nd
        Dilatancy-surface parameter (state-parameter exponent).
    z_max
        Fabric-dilatancy tensor saturation value.
    cz
        Fabric-dilatancy evolution rate.
    rho
        Mass density (Tcl ``$Rho``). Must be ``>= 0``.
    int_scheme
        Integration scheme (``$IntScheme``), default ``1``
        (ModifiedEuler, error-controlled). Accepted values are
        ``0..9`` and ``45`` (RungeKutta45 after Sloan, added by
        J. Abell). Schemes ``3`` (RungeKutta4) and ``5``
        (ForwardEuler) emit a :class:`SanisandIntegrationWarning`:
        their adaptive-substep code is dead and the yield-drift
        correction is commented out, so they integrate without error
        control. A reported triaxial characterisation came out 31-46 %
        too strong on scheme ``3`` before the mismatch was caught;
        prefer ``1`` or ``45``.
    tan_type
        Tangent operator (``$TanType``), default ``0``.
    jaco_type
        Jacobian type used inside the implicit schemes (``$JacoType``),
        default ``1``.
    tol_f
        Yield-function tolerance (``$TolF``), default ``1e-7``.
    tol_r
        Residual tolerance (``$TolR``), default ``1e-7``.
    """

    G0: float
    nu: float
    e_init: float
    Mc: float
    c: float
    lambda_c: float
    e0: float
    ksi: float
    P_atm: float
    m: float
    h0: float
    Ch: float
    nb: float
    A0: float
    nd: float
    z_max: float
    cz: float
    rho: float
    int_scheme: int = 1
    tan_type: int = 0
    jaco_type: int = 1
    tol_f: float = 1e-7
    tol_r: float = 1e-7

    def __post_init__(self) -> None:
        _validate_sanisand_bounds(
            "ManzariDafalias",
            G0=self.G0,
            nu=self.nu,
            e_init=self.e_init,
            Mc=self.Mc,
            lambda_c=self.lambda_c,
            e0=self.e0,
            P_atm=self.P_atm,
            m=self.m,
            rho=self.rho,
        )
        if self.int_scheme not in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 45):
            raise ValueError(
                "ManzariDafalias: int_scheme must be one of "
                f"(0..9, 45), got {self.int_scheme!r}"
            )
        # Schemes 3 (RungeKutta4) and 5 (ForwardEuler) reach the integrator
        # with their adaptive-substep code dead and the yield-drift
        # correction commented out — they run, but with no error control.
        if self.int_scheme in (3, 5):
            warnings.warn(
                f"ManzariDafalias: int_scheme={self.int_scheme} has dead "
                "adaptive-substep code and no yield-drift correction, so it "
                "integrates with no error control (a reported triaxial "
                "characterisation came out 31-46% too strong on scheme 3). "
                "Use int_scheme=1 (ModifiedEuler) or 45 (RungeKutta45, "
                "Sloan) for an error-controlled scheme.",
                SanisandIntegrationWarning,
                stacklevel=2,
            )

    def _emit(self, emitter: Emitter, tag: int) -> None:
        args: list[float | int] = [
            self.G0, self.nu, self.e_init, self.Mc, self.c, self.lambda_c,
            self.e0, self.ksi, self.P_atm, self.m, self.h0, self.Ch, self.nb,
            self.A0, self.nd, self.z_max, self.cz, self.rho,
        ]
        tail = (
            self.int_scheme, self.tan_type, self.jaco_type,
            self.tol_f, self.tol_r,
        )
        if tail != _MANZARI_TAIL_DEFAULTS:
            args += tail
        emitter.nDMaterial("ManzariDafalias", tag, *args)

    def dependencies(self) -> tuple[Primitive, ...]:
        return ()


@dataclass(frozen=True, kw_only=True, slots=True)
class SAniSandMS(NDMaterial):
    r"""``nDMaterial SAniSandMS`` — SANISAND with a memory surface.

    Tcl signature::

        nDMaterial SAniSandMS $tag $G0 $nu $e_init $Mc $c $lambda_c \
            $e0 $ksi $P_atm $m $h0 $Ch $nb $A0 $nd $zeta $mu0 $beta $Rho \
            <$IntScheme $TanType $JacoType $TolF $TolR>

    Nineteen required doubles plus the same optional five-argument
    integration tail as :class:`ManzariDafalias`, emitted
    **all-or-nothing**. Relative to SANISAND-2004 the fabric-dilatancy
    pair ``(z_max, cz)`` is replaced by the memory-surface trio
    ``(zeta, mu0, beta)``.

    Parameters
    ----------
    G0
        Dimensionless elastic shear-modulus constant. Must be > 0.
    nu
        Poisson's ratio. Must be in ``[0, 0.5)``.
    e_init
        Initial void ratio. Must be > 0.
    Mc
        Critical-state stress ratio in triaxial compression. Must be > 0.
    c
        Extension/compression strength ratio ``Me / Mc``.
    lambda_c
        Slope of the critical-state line in ``e``-``(p/P_atm)^ksi`` space.
        Must be > 0.
    e0
        Void ratio at ``p = 0`` on the critical-state line. Must be > 0.
    ksi
        Critical-state-line curvature exponent.
    P_atm
        Atmospheric pressure, in the model's stress units. Must be > 0.
    m
        Opening of the yield-surface cone. Must be > 0.
    h0
        Bounding-surface hardening constant.
    Ch
        Void-ratio dependence of the hardening modulus.
    nb
        Bounding-surface parameter (state-parameter exponent).
    A0
        Dilatancy constant.
    nd
        Dilatancy-surface parameter (state-parameter exponent).
    zeta
        Memory-surface shrinkage parameter.
    mu0
        Memory-surface hardening (ratcheting) constant.
    beta
        Memory-surface dilatancy-coupling parameter.
    rho
        Mass density (Tcl ``$Rho``). Must be ``>= 0``.
    int_scheme
        Integration scheme (``$IntScheme``), default ``3``
        (RungeKutta4). **Only ``1`` and ``3`` are accepted.** In
        ``SAniSandMS.cpp:1240-1254`` the values 0, 4, 6, 7, 8 and 9 hit
        branches that call ``exit(0)`` — which kills the Python process
        with no traceback; value ``2`` (BackwardEuler) prints "Implicit
        integration not available yet" and silently integrates nothing;
        value ``5`` prints "does not work" and falls through to RK4.
        Only ``1`` (ModifiedEuler, with error control) and ``3``
        (RungeKutta4) are real.
    tan_type
        Tangent operator (``$TanType``), default ``2``.
    jaco_type
        Jacobian type (``$JacoType``), default ``1``.
    tol_f
        Yield-function tolerance (``$TolF``), default ``1e-7``. Consumed
        by the parser **only** when all five optionals are passed.
    tol_r
        Residual tolerance (``$TolR``), default ``1e-7``. A non-default
        value raises :exc:`NotImplementedError`: the vanilla parser's
        tail arithmetic is off by one (``SAniSandMS.cpp:134`` computes
        ``numData = numArgs - 19`` although the command carries 19
        doubles *plus* the tag), so ``TolR`` is never consumed. The
        keyword exists so a future ``LadrunoSANISAND`` — which will fix
        the parser — can honour it without an API change.
    """

    G0: float
    nu: float
    e_init: float
    Mc: float
    c: float
    lambda_c: float
    e0: float
    ksi: float
    P_atm: float
    m: float
    h0: float
    Ch: float
    nb: float
    A0: float
    nd: float
    zeta: float
    mu0: float
    beta: float
    rho: float
    int_scheme: int = 3
    tan_type: int = 2
    jaco_type: int = 1
    tol_f: float = 1e-7
    tol_r: float = 1e-7

    def __post_init__(self) -> None:
        _validate_sanisand_bounds(
            "SAniSandMS",
            G0=self.G0,
            nu=self.nu,
            e_init=self.e_init,
            Mc=self.Mc,
            lambda_c=self.lambda_c,
            e0=self.e0,
            P_atm=self.P_atm,
            m=self.m,
            rho=self.rho,
        )
        if self.int_scheme not in (1, 3):
            raise ValueError(
                f"SAniSandMS: int_scheme must be 1 (ModifiedEuler) or 3 "
                f"(RungeKutta4), got {self.int_scheme!r}. In "
                "SAniSandMS.cpp:1240-1254 the values 0, 4, 6, 7, 8 and 9 "
                "call exit(0) and kill the Python process with no "
                "traceback; 2 (BackwardEuler) prints 'Implicit integration "
                "not available yet' and silently integrates nothing; 5 "
                "prints 'does not work' and falls through to RK4."
            )
        if self.tol_r != _SANISANDMS_TAIL_DEFAULTS[4]:
            raise NotImplementedError(
                f"SAniSandMS: tol_r is not honoured by the vanilla parser "
                f"(got {self.tol_r!r}). SAniSandMS.cpp:134 computes "
                "numData = numArgs - 19 although the command carries 19 "
                "doubles plus the tag, so TolR is never consumed (and TolF "
                "only lands when all five optionals are passed). The "
                "keyword is kept so a future LadrunoSANISAND — which will "
                "fix the parser — can honour it without an API change."
            )

    def _emit(self, emitter: Emitter, tag: int) -> None:
        args: list[float | int] = [
            self.G0, self.nu, self.e_init, self.Mc, self.c, self.lambda_c,
            self.e0, self.ksi, self.P_atm, self.m, self.h0, self.Ch, self.nb,
            self.A0, self.nd, self.zeta, self.mu0, self.beta, self.rho,
        ]
        tail = (
            self.int_scheme, self.tan_type, self.jaco_type,
            self.tol_f, self.tol_r,
        )
        if tail != _SANISANDMS_TAIL_DEFAULTS:
            args += tail
        emitter.nDMaterial("SAniSandMS", tag, *args)

    def dependencies(self) -> tuple[Primitive, ...]:
        return ()


@dataclass(frozen=True, kw_only=True, slots=True)
class LadrunoSANISAND(NDMaterial):
    r"""``nDMaterial LadrunoSANISAND`` — SANISAND with settable low-stress constants.

    OpenSees command (Ladruno fork, ``ND_TAG`` **33019** / 33020 3D / 33021 PS)::

        nDMaterial LadrunoSANISAND tag G0 nu e_init Mc c lambda_c e0 ksi \
            P_atm m h0 ch nb A0 nd z_max cz Rho \
            [IntScheme TanType JacoType TolF TolR] \
            [-Presidual pr] [-pRe pre] [-Pmin pmin] [-honorTolR 0|1]             [-maxSubsteps n] [-implex] [-implexControl tol rlim]             [-implexFactor fixed|control|controlIter]             [-flipAlphaIn init|vanilla]

    The fork's thin C++ subclass of the ``ManzariDafalias`` material
    (Ghofrani & Arduino, U. Washington, after Dafalias & Manzari 2004).
    Its only difference from the base is that the two low-stress constants
    ``m_Presidual`` and ``m_Pmin`` — hardcoded upstream, not settable, and
    (for the residual) not on the wire — become optional deck arguments,
    carried across the wire, and echoed at construction.  Defaults ``0.0``
    and ``1.0e-3 * P_atm``, following ``NTUASand02``: a cohesionless sand
    has no cohesion.

    The first 18 positionals and the 5-argument tail are **identical to**
    :class:`ManzariDafalias` (same field names too), so a deck migrates by
    swapping the class — ``LadrunoSANISAND(**dataclasses.asdict(old))``.

    .. note::
       Fork-only. Emission produces a deck line on any build; the material
       is unavailable on stock ``openseespy`` and bites only at
       ``ops.run()``.

    .. warning::
       ``p_residual=0.0`` is the physically correct value and the **less
       numerically forgiving** one. A measured leg that converges at 400
       steps with the vanilla residual needs 1200 with it at zero. Do not
       assume a step count carried over from a :class:`ManzariDafalias`
       deck still works. On a perfectly *proportional* strain path it is
       worse than a convergence failure — the material never yields at all
       and the analysis reports success (confine hydrostatically first;
       see ADR 86 and the stage rules on
       :meth:`~apeGmsh.opensees.apesees.apeSees.stage`).

    Parameters
    ----------
    G0, nu, e_init, Mc, c, lambda_c, e0, ksi, P_atm, m, h0, Ch, nb, A0, \
    nd, z_max, cz, rho
        The 18 required doubles, identical in name, order, meaning and
        validation to :class:`ManzariDafalias` — see that class for the
        full table.
    int_scheme
        Integration scheme (``$IntScheme``), default ``1``
        (ModifiedEuler, error-controlled). Accepted values are ``0..9``
        and ``45`` (RungeKutta45 after Sloan). Schemes ``3``
        (RungeKutta4) and ``5`` (ForwardEuler) emit a
        :class:`SanisandIntegrationWarning` — they integrate with no
        error control, exactly as on :class:`ManzariDafalias`.

        ``2`` (``BackwardEuler_CPPM``) was measured by fork WP-105 (#844):
        **use it where the strain increment is given, do not make it the
        primary integrator of a load- or displacement-controlled BVP
        without a cap on the ladder.** At a material point, against
        scheme 1, it is 3.7-4.3x more accurate and 4.2-7.6x cheaper at
        the campaign increment ``dEz=1e-4`` (7-30x more accurate,
        10-13x cheaper at ``dEz=4.6e-4``); at ``dEz=1e-5`` it is *slower*
        at ``p0=100`` kPa (0.64x) and only 1.2x faster at ``p0=20`` kPa.
        As a load-controlled BVP's primary integrator it
        stalled 8 of 8 free-standing drained-triaxial arms under a
        global Newton (scheme 1: 1 of 8), and on the ADR-95 bearing leg
        it was 475x shallower than scheme 1 for the same wall clock;
        failing steps cost 12-134 s against a 30 ms normal step.

        Two source facts follow from this: (i) ``CPPM`` can never report
        failure — ``ManzariDafalias::integrate()`` discards
        ``BackwardEuler_CPPM``'s return value and the ladder always ends
        ``errFlag=1`` after up to 512 half-increments, so a step that
        could not converge still reports success; (ii) ``tan_type=2``
        under scheme 2 is the algorithmic tangent *except* on a step
        where the CPPM ladder falls back to ``ModifiedEuler``, whose
        chained tangent silently overwrites it — which step that is is
        not reported anywhere.

        Not verified: plane strain, :class:`LadrunoUP` (u-p), cyclic /
        reversal loading, ``implex=True`` combined with ``int_scheme=2``
        (``implex`` was ``False`` in every WP-105 arm), and parallel
        runs. No warning is raised on ``int_scheme=2`` — unlike schemes
        3/5, it is error-controlled and is the better operator in its
        own (material-point) regime, so a warning would be wrong in the
        case the fork's measurement qualified.
    tan_type
        Tangent operator (``$TanType``), default ``2`` — the
        **consistent** (continuum elasto-plastic) tangent, unlike
        :class:`ManzariDafalias`, which keeps vanilla's ``0``.

        ``0`` is the *elastic* tangent: it turns ``algorithm Newton``
        into a modified Newton, which is invisible on a single-element
        calibration deck (no global solve) and expensive on a real BVP
        — the fork measured **800 vs 283 Newton iterations** on a
        drained triaxial (2.83×), and at a tighter tolerance the
        elastic-tangent leg could not finish a push the consistent one
        completed. The converged answer is the same either way; only
        the iteration count and the solver requirement change.

        .. warning::
           The consistent tangent of a non-associated model is genuinely
           **unsymmetric**. Pairing ``tan_type != 0`` with a
           symmetric-storage solver (``ProfileSPD`` / ``SProfileSPD`` /
           ``BandSPD`` / ``SparseSYM`` / ``Pardiso`` or ``Mumps`` in a
           half-storage ``matrix_type``) silently solves a *different*
           system. apeGmsh warns at emit
           (:class:`~apeGmsh.opensees._internal.build.validators.materials.ManzariTangentSolverWarning`);
           use ``UmfPack`` / ``Pardiso`` / ``FullGeneral`` /
           ``BandGeneral`` / ``SparseGeneral`` / ``Mumps``.
    jaco_type
        Jacobian type used inside the implicit schemes (``$JacoType``),
        default ``1``.
    tol_f
        Yield-function tolerance (``$TolF``), default ``1e-7``.
    tol_r
        Residual tolerance (``$TolR``), default ``1e-7``.  Unlike
        :class:`SAniSandMS`, the fork's parser consumes it.
    p_residual
        Residual (apparent-cohesion) pressure ``m_Presidual``, added to
        ``p`` wherever the model divides by it.  Must be ``>= 0``.
        Default ``0.0`` (cohesionless — the physically correct value;
        vanilla hardcodes ``1.0e-2 * P_atm``).
    p_re
        Elastic-only stiffness floor (fork PR #842, ``-pRe``, build
        :data:`SANISAND_PRE_FLOOR_MIN_BUILD`): inside the three
        ``GetElasticModuli`` overloads only, ``pn = p + p_re`` before the
        ``sqrt(max(pn, p_min)/P_atm)`` factor, and nowhere else.  Must be
        ``>= 0``.  Default ``0.0`` = off = byte-identical to a deck built
        before this field existed.

        It is **not** ``p_residual``, which floors STRENGTH (``GetF``,
        ``psi``, ``M^b``, ``M^d``, ``D``) and never reaches the moduli;
        ``p_re`` floors STIFFNESS and never reaches the strength side. It
        is not a cohesion, and it is not ``p_min``, which clamps the
        STRESS rather than the tangent.

        Three claims, kept apart. (1) Capacity-neutrality is a
        **Gauss-point** claim, not a BVP one: at ``p0 = 1.01`` kPa a
        ``p_re = 1`` kPa floor moves ``eta/M^b`` by under ``1e-5`` where
        an equivalent ``p_residual`` moves it +18.1% — the bounding state
        ``eta = M^b`` is unmoved because the moduli never enter that
        identity. (2) It is **path-changing everywhere**: the plastic
        modulus term ``L`` changes by ``lambda*E/(Kp + lambda*E)`` vs
        ``E/(Kp + E)`` with ``lambda = sqrt((p + p_re)/p)`` — ``1.41`` at
        ``p' = 1`` kPa — neutral only in the limit ``b:n -> 0``, i.e. at
        the bounding surface. (3) On the fork's own surcharged strip
        footing (``B = 2`` m, ``--surcharge 7.65`` kPa, ``h0 = 1.0`` m)
        it measured WORSE on every axis at ``p_re = 1`` kPa (``s/B``
        0.0603 → 0.0389 in the same wall time, median substeps 26348 →
        50789, 16/80 subdivisions vs 0/80; both arms wall-terminated so
        neither ``q`` is a capacity) — the live ring there sits at
        ``p_min = 6.25`` kPa, not at the floor, and the floor does not
        know where the ring is. This is **why the default stays 0**: not
        adopted anywhere in apeGmsh, and not a recommendation.

        Where it does help: at ``p0 = 0.5`` kPa the unfloored point ran
        1570 substeps/step and stalled at step 13; ``p_re = 1`` kPa took
        it to 4.8/step, 40/40 — and it is **not monotone**
        (``p_re = 0.1`` kPa failed at step 1).

        Any explicit-dynamics path that sizes ``dt`` from a material
        estimate must budget for the consequence: a floored ``G``
        shortens the critical time step by ``1/sqrt((p + p_re)/p)``, up
        to 41% at ``p' = 1`` kPa.

        Inert in the ``mElastFlag == 0`` (gravity/K0) stage: the
        ``sqrt(pn/P_atm)`` factor is dropped there entirely, so a stage-0
        deck with ``p_re`` set is bit-identical to one without it. The
        only zero-strain observable is the initial elastic operator after
        ``updateMaterialStage ... 1`` + ``revertToStart``, which scales
        every eigenmode by exactly ``sqrt((P_atm + p_re)/P_atm)``.

        Requires a fork build at or after
        :data:`SANISAND_PRE_FLOOR_MIN_BUILD`; an older parser refuses
        ``-pRe`` as an unknown flag at parse time (loud, not silent), so
        this is documented, not enforced. The fork's repeat-refusal for a
        doubled ``-pRe`` has no apeGmsh analogue and needs none — a
        dataclass field cannot be given twice.
    p_min
        Minimum-pressure floor ``m_Pmin``.  Must be ``> 0`` if given;
        ``None`` (default) resolves to ``1.0e-3 * P_atm`` **at emit
        time** — ten times vanilla's ``1.0e-4 * P_atm``, so any A/B
        against :class:`ManzariDafalias` must pin ``-Pmin`` in both legs.
    honor_tol_r
        When ``True`` the deck's ``tol_r`` drives the ModifiedEuler
        substep error tolerance instead of vanilla's hardcoded ``1e-4``.
        Read at exactly one site, inside
        ``ManzariDafalias::ModifiedEuler()`` — with a scheme that does
        not route there this flag has no effect and construction warns.
        If you set it you almost certainly want an explicit ``tol_r``
        too: the parser default is ``1e-7``, a 1000× tightening against
        vanilla's ``1e-4``.
    max_substeps
        Cap on ``ModifiedEuler``'s substep count (``-maxSubsteps N``).
        Default ``0`` = uncapped = vanilla's behaviour, and the flag is
        then not emitted at all, so an unset deck is byte-identical to
        one built before this argument existed.

        Uncapped, ``ModifiedEuler`` substeps toward ``dT_min = 1e-6``
        with no bound, and on reaching the floor it **force-accepts** a
        degraded substep and reports success — the step controller is
        told nothing is wrong. The fork measured one ``analyze(1)``
        taking **34.3 minutes** on a strip footing while the controller
        sat idle (0 of 80 subdivisions used). With a cap the material
        refuses the increment, the element propagates the refusal and
        the integrator cuts the load step: 2.1–2.6× deeper reach for the
        same wall clock, worst step 759 s → 94 s, same answer.

        .. warning::
           **The element must propagate the refusal.** Under an element
           that discards the material's return code, a capped material
           hands back a *partially integrated* stress with a partial
           tangent and the analysis accepts it as converged — worse than
           the force-accept it replaces, which at least integrated the
           whole increment. Only :class:`~apeGmsh.opensees.element.solid.LadrunoBrick`
           propagates on every path today, so apeGmsh **raises** at
           ``build()`` if a capped material reaches any other element.
    implex
        Enables the fork's IMPL-EX (implicit/explicit) integration seam
        (``-implex``). Default ``False`` = off = vanilla's behaviour, and
        the flag is then not emitted, so an unset deck is byte-identical
        to one built before this argument existed. ``implex_control`` and
        ``implex_factor`` both require this to be ``True`` — the fork
        refuses any ``-implex*`` flag without ``-implex`` first.
    implex_control
        ``(err_tol, reduction_limit)`` pair for the IMPL-EX step-size
        control (``-implexControl err_tol reduction_limit``). ``None``
        (default) omits the flag. Required when ``implex_factor`` is
        ``"control"`` or ``"controlIter"``.

        Fork WP F10 measured one self-weight strip-footing deck
        reaching its target with the control OFF where the control ON
        stalled on the harness's growth rule — but that deck's minimum
        confinement sits at only **1.27x** the fork's own measured
        low-confinement corner (``p' >= 5 kPa``, printed on every
        control-off run, below which IMPL-EX is unusable without the
        control). That is **not** a general finding that the control
        is unneeded at low confinement, and apeGmsh must not imply one.
    implex_factor
        Selects the IMPL-EX extrapolation factor scheme
        (``-implexFactor {fixed|control|controlIter}``). ``None``
        (default) **omits** the token entirely, so the deck falls
        through to the fork's own ``fixed`` default and stays
        byte-identical to a deck built before this field existed (same
        rationale as ``max_substeps=0`` above). ``"control"`` is
        MEASURED-REFUTED on the fork's R3 registered arm; ``"controlIter"``
        is TIMs-campaign-only. Neither is a general recommendation —
        pick one only with a specific, sourced reason to.
    flip_alpha_in
        How ``alpha_in`` is set when ``updateMaterialStage`` flips the
        material plastic (``-flipAlphaIn {init|vanilla}``, fork ADR 92
        P2-7c). ``None`` (default) **omits** the token, so the deck
        follows the engine's own default, which **became ``"init"`` in
        fork PR #849** (it was ``"vanilla"`` before). Under ``"vanilla"``
        ``alpha - alpha_in`` sits at round-off after the flip and the
        first plastic step's loading/reversal branch follows the sign of
        a round-off number, so the result depended on the MKL thread
        count (1.511 vs 1.824 kPa on the TIMs strip); ``"init"`` is
        thread-deterministic. Pass ``"vanilla"`` only to reproduce a
        result produced before #849 (the fork then warns once per
        material when it hits the round-off case); pass ``"init"`` to
        pin today's behaviour on an older engine.
    """

    # 18 positionals — same names and order as ManzariDafalias
    G0: float
    nu: float
    e_init: float
    Mc: float
    c: float
    lambda_c: float
    e0: float
    ksi: float
    P_atm: float
    m: float
    h0: float
    Ch: float          # NOTE: capital-C `Ch`, matching ManzariDafalias
    nb: float
    A0: float
    nd: float
    z_max: float
    cz: float
    rho: float

    # the 5-argument tail — same defaults as ManzariDafalias, EXCEPT
    # tan_type: 2 (consistent) rather than vanilla's 0 (elastic).
    int_scheme: int = 1
    tan_type: int = 2
    jaco_type: int = 1
    tol_f: float = 1e-7
    tol_r: float = 1e-7

    # the fork's two constants + the seam flag
    p_residual: float = 0.0
    p_re: float = 0.0               # fork PR #842: elastic-only stiffness floor
    p_min: float | None = None      # None -> resolved to 1.0e-3 * P_atm
    honor_tol_r: bool = False
    max_substeps: int = 0           # 0 = uncapped = vanilla's behaviour

    # the IMPL-EX seam
    implex: bool = False
    implex_control: tuple[float, float] | None = None   # (err_tol, reduction_limit); None = off
    implex_factor: Literal["fixed", "control", "controlIter"] | None = None

    # fork ADR 92 P2-7c / PR #849: None = engine default ("init" since #849)
    flip_alpha_in: Literal["init", "vanilla"] | None = None

    def __post_init__(self) -> None:
        if self.flip_alpha_in is not None and self.flip_alpha_in not in (
            "init", "vanilla",
        ):
            raise ValueError(
                f"LadrunoSANISAND: flip_alpha_in must be 'init', 'vanilla' "
                f"or None, got {self.flip_alpha_in!r}. None omits the flag "
                f"and follows the engine default ('init' since fork #849)."
            )
        _validate_sanisand_bounds(
            "LadrunoSANISAND",
            G0=self.G0,
            nu=self.nu,
            e_init=self.e_init,
            Mc=self.Mc,
            lambda_c=self.lambda_c,
            e0=self.e0,
            P_atm=self.P_atm,
            m=self.m,
            rho=self.rho,
        )
        if self.int_scheme not in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 45):
            raise ValueError(
                "LadrunoSANISAND: int_scheme must be one of "
                f"(0..9, 45), got {self.int_scheme!r}"
            )
        # Same dead-code schemes as the base — the fork subclass shares
        # the integrator (see ManzariDafalias.__post_init__).
        if self.int_scheme in (3, 5):
            warnings.warn(
                f"LadrunoSANISAND: int_scheme={self.int_scheme} has dead "
                "adaptive-substep code and no yield-drift correction, so it "
                "integrates with no error control (a reported triaxial "
                "characterisation came out 31-46% too strong on scheme 3). "
                "Use int_scheme=1 (ModifiedEuler) or 45 (RungeKutta45, "
                "Sloan) for an error-controlled scheme.",
                SanisandIntegrationWarning,
                stacklevel=2,
            )

        # --- new to this class -------------------------------------------
        if self.p_residual < 0:
            raise ValueError(
                f"LadrunoSANISAND: p_residual must be >= 0, got "
                f"{self.p_residual!r}. It is an apparent cohesion "
                f"c = p_r*tan(phi); the fork parser also reserves negatives "
                f"for the -Pmin sentinel."
            )
        if self.p_min is not None and self.p_min <= 0:
            raise ValueError(
                f"LadrunoSANISAND: p_min must be > 0 if given, got "
                f"{self.p_min!r}. Pass None for the default 1.0e-3*P_atm."
            )
        if self.p_re < 0:
            raise ValueError(
                f"LadrunoSANISAND: p_re must be >= 0, got {self.p_re!r}. "
                f"It is a STIFFNESS floor: G, K ~ sqrt(max(p + p_re, p_min)"
                f"/P_atm). It adds NO strength -- use p_residual for that."
            )
        if self.p_re > 0.1 * self.P_atm:
            _factor = ((self.P_atm + self.p_re) / self.P_atm) ** 0.5
            warnings.warn(
                f"LadrunoSANISAND: p_re={self.p_re!r} is above 0.1*P_atm "
                f"({0.1 * self.P_atm!r}). The floor is not local to the "
                f"free-surface ring -- it multiplies G, K by "
                f"sqrt((p + p_re)/p) at every Gauss point ({_factor!r} at "
                f"p = P_atm itself), and it shortens the explicit critical "
                f"dt in the same proportion. Accepted; declare it.",
                SanisandIntegrationWarning,
                stacklevel=2,
            )
        # p_min resolved exactly as _emit resolves it -- kept inline rather
        # than a shared helper, since it is one line in each of two places.
        _p_min_resolved = (
            self.p_min if self.p_min is not None else 1.0e-3 * self.P_atm
        )
        if 0 < self.p_re <= _p_min_resolved:
            warnings.warn(
                f"LadrunoSANISAND: p_re={self.p_re!r} <= p_min="
                f"{_p_min_resolved!r}, so as p -> 0 the p_min stress clamp "
                f"already dominates the floor and the ring gains NO "
                f"stiffness; the floor still perturbs G, K wherever p is "
                f"comparable to p_re. Raise p_re above p_min, or drop it.",
                SanisandIntegrationWarning,
                stacklevel=2,
            )
        if (
            self.honor_tol_r
            and self.int_scheme not in _SCHEMES_REACHING_MODIFIED_EULER
        ):
            warnings.warn(
                f"LadrunoSANISAND: honor_tol_r=True has NO EFFECT with "
                f"int_scheme={self.int_scheme}. The base seam it sets is "
                f"read at exactly one site, inside "
                f"ManzariDafalias::ModifiedEuler(), and this scheme does "
                f"not route there. Use int_scheme=1.",
                SanisandIntegrationWarning,
                stacklevel=2,
            )
        if self.max_substeps < 0:
            raise ValueError(
                f"LadrunoSANISAND: max_substeps must be >= 0, got "
                f"{self.max_substeps!r}. 0 means uncapped (vanilla's "
                f"behaviour); a positive N caps ModifiedEuler's substep "
                f"count and makes the material REFUSE an increment it "
                f"cannot integrate."
            )
        if (
            self.max_substeps
            and self.int_scheme not in _SCHEMES_REACHING_MODIFIED_EULER
        ):
            warnings.warn(
                f"LadrunoSANISAND: max_substeps={self.max_substeps} has NO "
                f"EFFECT with int_scheme={self.int_scheme}. The cap is read "
                f"inside ManzariDafalias::ModifiedEuler(), and this scheme "
                f"does not route there. Use int_scheme=1.",
                SanisandIntegrationWarning,
                stacklevel=2,
            )
        # ADR 92 P2-9.  The fork refuses ANY -implex* flag without the base
        # -implex, so BOTH companions are gated on it -- not just the factor.
        if not self.implex:
            for _name, _value in (("implex_control", self.implex_control),
                                  ("implex_factor", self.implex_factor)):
                if _value is not None:
                    raise ValueError(
                        f"LadrunoSANISAND: {_name}={_value!r} requires implex=True "
                        f"(the fork refuses any -implex* flag without -implex)."
                    )
        # -implexControl takes EXACTLY two values, $tol then $reductionLimit.
        # A short tuple is the dangerous shape, not an obviously broken one:
        # it emits a deck in which the NEXT flag name is consumed as the
        # missing number (`-implexControl 1e-4 -implexFactor` reads
        # "-implexFactor" as reductionLimit), which parses and runs wrong.
        if self.implex_control is not None:
            _ctrl = self.implex_control
            if (not isinstance(_ctrl, tuple) or len(_ctrl) != 2
                    or not all(isinstance(v, (int, float))
                               and not isinstance(v, bool) for v in _ctrl)):
                raise ValueError(
                    f"LadrunoSANISAND: implex_control must be a 2-tuple of numbers "
                    f"(err_tol, reduction_limit), got {self.implex_control!r}. The fork's "
                    f"-implexControl takes exactly two values ($tol $reductionLimit); a "
                    f"wrong-length value emits a deck whose next flag name is read as a "
                    f"number."
                )
        # The Literal annotation is a hint, not a check: without this, a
        # mis-cased token reaches the deck and the fork refuses at parse time
        # -- and "Control" would ALSO slip past the -implexControl
        # requirement below, which is keyed on the value.
        if self.implex_factor is not None:
            if self.implex_factor not in _SANISAND_IMPLEX_FACTORS:
                raise ValueError(
                    f"LadrunoSANISAND: implex_factor={self.implex_factor!r} is not one of "
                    f"{_SANISAND_IMPLEX_FACTORS}; the fork refuses any other token at parse "
                    f"time. (The fork also accepts the lower-case alias 'controliter'; "
                    f"apeGmsh requires the canonical 'controlIter' so that the type "
                    f"annotation and the runtime agree.)"
                )
            # Keyed off "not fixed" rather than a membership tuple, so a mode
            # added later inherits the requirement instead of silently escaping it.
            if self.implex_factor != "fixed" and self.implex_control is None:
                raise ValueError(
                    f"LadrunoSANISAND: implex_factor={self.implex_factor!r} requires implex_control "
                    f"(err_tol, reduction_limit) -- the fork's own message: '-implexFactor control "
                    f"REQUIRES -implexControl' (LadrunoSANISAND.cpp:1983)."
                )

    def _emit(self, emitter: Emitter, tag: int) -> None:
        args: list[float | int | str] = [
            self.G0, self.nu, self.e_init, self.Mc, self.c, self.lambda_c,
            self.e0, self.ksi, self.P_atm, self.m, self.h0, self.Ch, self.nb,
            self.A0, self.nd, self.z_max, self.cz, self.rho,
        ]
        tail = (
            self.int_scheme, self.tan_type, self.jaco_type,
            self.tol_f, self.tol_r,
        )
        # The tail ALWAYS emits, unlike ManzariDafalias's. Omitting it
        # would leave $TanType to the parser, and the two parsers no
        # longer agree: the fork's default moved 0 → 2 (fork PR #792)
        # while vanilla ManzariDafalias stayed at 0. An implicit tail
        # therefore means the same deck integrates differently depending
        # on which material name it carries, and on which fork build runs
        # it. Written out, the tangent is a fact of the deck.
        args += tail
        # Flags LAST, never interleaved — a positional after a flag is a
        # hard parse error in OPS_LadrunoSANISAND, by design.  All three
        # always emit, even at their defaults: the material echoes what it
        # is running, so an explicit deck makes the log self-documenting —
        # and -Pmin's default is 10× ManzariDafalias's.  p_min=None
        # resolves HERE, not via the fork's -1 sentinel: apeGmsh knows
        # P_atm at build time, so -Pmin stays out of the class of
        # arguments whose value you must run the model to learn.
        args += ["-Presidual", self.p_residual]
        # -pRe is the SECOND flag that does not always emit (see -maxSubsteps
        # below): its default 0.0 IS vanilla's behaviour (no stiffness
        # floor), so an unset deck must stay byte-identical to one built
        # before this field existed. Canonical token only -- the fork
        # accepts synonyms (-pre/-Pre/-PRe/-Pelastic/-pelastic) for a memo's
        # sake; apeGmsh does not add a second spelling to keep in sync.
        if self.p_re:
            args += ["-pRe", self.p_re]
        args += [
            "-Pmin",
            self.p_min if self.p_min is not None else 1.0e-3 * self.P_atm,
        ]
        args += ["-honorTolR", 1 if self.honor_tol_r else 0]
        # -maxSubsteps is the ONE flag that does not always emit. The other
        # three echo what the material is running because their defaults
        # differ from vanilla's; this one's default IS vanilla's (uncapped),
        # and a deck that never asks for a cap must stay byte-identical to
        # the one it produced before the flag existed.
        if self.max_substeps:
            args += ["-maxSubsteps", self.max_substeps]
        if self.implex:
            args.append("-implex")
        if self.implex_control is not None:
            args += ["-implexControl", *self.implex_control]
        if self.implex_factor is not None:
            args += ["-implexFactor", self.implex_factor]
        # -flipAlphaIn is an option word, not an -implex* companion; like
        # -maxSubsteps it only emits when asked, so an unset deck follows
        # whichever engine runs it (default "init" since fork #849).
        if self.flip_alpha_in is not None:
            args += ["-flipAlphaIn", self.flip_alpha_in]
        emitter.nDMaterial("LadrunoSANISAND", tag, *args)

    def dependencies(self) -> tuple[Primitive, ...]:
        return ()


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

#: Minimum fork build for ``LadrunoSANISAND``'s ``-implexFactor`` argument
#: (``ops.ladrunoBuild()``, ADR 92 P2-9, fork PR #822). Documented, not
#: enforced (same as :data:`ASDP_MIN_FORK_BUILD` — a bare hash cannot prove
#: ancestry). An older build does NOT silently ignore the token: an
#: unrecognised flag falls through to the parser's positional-optional
#: branch and hard-refuses construction. Note the message it prints for an
#: apeGmsh deck is NOT ``unrecognized option``: because the five-argument
#: tail always emits, that branch trips its ``nPos >= 5`` guard first and
#: reports ``too many positional optional arguments (max 5: IntScheme
#: TanType JacoType TolF TolR), at '-implexFactor'`` -- a confusing report
#: of a real refusal (``LadrunoSANISAND.cpp:655-670``, a branch that
#: predates P2-9 in fork ``4870f802c6``).
SANISAND_IMPLEX_FACTOR_MIN_BUILD = "179da6ffb"

#: Minimum fork build for the fix to the false "``-maxSubsteps`` /
#: ``-honorTolR`` has NO EFFECT with ``IntScheme 2``" warning (fork PR
#: #845). DOCUMENTARY ONLY: the behaviour it gates is not new — the cap
#: always bound on scheme 2, on every build — what changed is only
#: whether the binary *says* so. An older build runs the identical deck
#: and prints one false "NO EFFECT" warning line; the absent warning on
#: a newer build must not be used as a feature probe.
SANISAND_SCHEME2_CAP_MIN_BUILD = "049b295fc"

#: Minimum fork build for ``LadrunoSANISAND``'s ``-pRe`` elastic-only
#: stiffness floor (``ops.ladrunoBuild()``, fork PR #842). Documented, not
#: enforced (same as :data:`ASDP_MIN_FORK_BUILD` — a bare hash cannot prove
#: ancestry). An older parser does not silently ignore the token: ``-pRe``
#: is not in its accepted flag set, so it is refused loudly at parse time.
SANISAND_PRE_FLOOR_MIN_BUILD = "1133279a5"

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

#: Minimum fork build for ``LadrunoConcrete3D``'s ``-tensionLaw``,
#: ``-epsFc`` and ``-gcLegacy`` (fork branch wp/concrete3d-oracle-diagnosis,
#: commit ``1334d1e24``). The same commit made the bilinear CDPM2 tension law
#: and ``Gc``-as-energy the defaults, so a flag-free deck means different
#: things either side of it. Documented, not enforced (same as
#: :data:`ASDP_MIN_FORK_BUILD`); an older parser refuses the tokens loudly
#: (``unknown option``).
LADRUNO_CONCRETE3D_TENSION_LAW_MIN_BUILD = "1334d1e24"

#: Minimum fork build for ``LadrunoConcrete3D``'s ``-flowPotential
#: cdpm2|legacy`` (commit ``916576661`` on wp/concrete3d-flow-potential, the
#: full CDPM2 plastic potential as default). Documented, not enforced; an
#: older parser refuses the token loudly.
LADRUNO_CONCRETE3D_FLOW_POTENTIAL_MIN_BUILD = "916576661"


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


# ---------------------------------------------------------------------------
# PlaneStrain — wraps a 3-D nDMaterial as a 2-D plane-strain material
# ---------------------------------------------------------------------------
#
# OpenSees command::
#
#     nDMaterial PlaneStrain $tag $base3d_tag
#
# Required wrapping for the SSI rock case: ASDPlasticMaterial3D is
# strictly 3D — passing its tag directly to ``element quad ... PlaneStrain
# $matTag`` triggers ``ASDPlasticMaterial3D::getCopy("PlaneStrain") --
# Only 3D is currently supported.``  The PlaneStrain wrapper bridges
# the 2D constitutive interface the quad element expects.


@dataclass(frozen=True, kw_only=True, slots=True)
class PlaneStrain(NDMaterial):
    """``nDMaterial PlaneStrain`` — 2-D plane-strain wrapper around a 3-D material.

    Tcl signature::

        nDMaterial PlaneStrain $tag $base3d_tag

    Parameters
    ----------
    base
        The 3-D :class:`NDMaterial` (e.g. :class:`ASDPlasticMaterial3D`)
        that supplies the 3-D constitutive law.  The wrapper exposes
        a 2-D plane-strain view by constraining ε_zz = 0 and projecting
        the stress to the in-plane components.

    Notes
    -----
    Use this whenever an apeGmsh 2-D element (``FourNodeQuad``,
    ``Tri31``) needs to consume a strictly-3-D material.  For natively
    2-D materials (``ElasticIsotropic``), the quad's ``plane_type=``
    argument selects the 2-D view directly and no wrapping is needed.
    """

    base: NDMaterial

    def _emit(self, emitter: Emitter, tag: int) -> None:
        base_tag = resolve_tag(emitter, self.base)
        emitter.nDMaterial("PlaneStrain", tag, base_tag)

    def dependencies(self) -> tuple[Primitive, ...]:
        return (self.base,)


# ---------------------------------------------------------------------------
# Shell-layer helpers — PlateRebar / PlateFromPlaneStress / PlateFiber /
# PlaneStressRebar
# ---------------------------------------------------------------------------
#
# Stock OpenSees (Yuli Huang & Xinzheng Lu; PlaneStressRebar by fmk), verified
# against the fork source ``SRC/material/nD/{PlateRebar,PlateFromPlaneStress,
# PlateFiber,PlaneStressRebar}Material.cpp``. ``LayeredShellFiberSection`` (and
# the ``LayeredShell`` alias, which the parser routes to the same class) asks
# each layer for ``getCopy("PlateFiber")`` and calls ``exit(-1)`` — killing the
# process — when a layer answers null (``LayeredShellFiberSection.cpp:175``).
# ``PlateRebar`` and ``PlateFromPlaneStress`` answer ``"PlateFiber"`` only;
# ``PlateFiber`` answers every type with a PlateFiber copy of itself;
# ``PlaneStressRebar`` answers ``"PlaneStress"`` / ``"PlaneStress2D"`` only.


def _require_finite(who: str, name: str, value: float) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{who}: {name} must be finite, got {value!r}.")


@dataclass(frozen=True, kw_only=True, slots=True)
class PlateRebar(NDMaterial):
    """``nDMaterial PlateRebar`` — a smeared rebar layer for layered shells.

    Tcl signature (stock OpenSees; ``PlateRebarMaterial`` is an alias)::

        nDMaterial PlateRebar $tag $uniTag $angle

    Turns a uniaxial steel law into a **PlateFiber** material (strain order
    5: ``eps11, eps22, gamma12, gamma23, gamma31``) that carries stress only
    along one direction in the shell plane. The bar strain is the membrane
    strain projected on that direction; the transverse-shear components get
    no stiffness. Use it as a :class:`~apeGmsh.opensees.section.plate.ShellLayer`
    of a :class:`~apeGmsh.opensees.section.plate.LayeredShell` section (the
    C++ ``LayeredShellFiberSection``), with the smeared steel thickness
    ``A_s / spacing`` as the layer thickness.

    **Valid layer.** Its ``getCopy`` answers ``"PlateFiber"`` only, which is
    what ``LayeredShellFiberSection`` asks for. It cannot be used by a
    plane-stress element, and :class:`PlateFromPlaneStress` cannot wrap it.

    Parameters
    ----------
    material
        The uniaxial steel law. Emitted before this material (via
        :meth:`dependencies`); the C++ side takes its own copy.
    angle
        Bar direction in **degrees**, measured from the x axis of the
        section frame the shell hands its layers (``0`` = that x axis,
        ``90`` = its y axis). Any finite value; OpenSees takes
        ``cos``/``sin`` of it, so ``0`` and ``180`` are the same bar.

    Notes
    -----
    **The section x axis depends on the build, for** ``ASDShellQ4`` **without
    a** ``-local`` **axis.** The element rotates its strain into a section
    frame by an angle it computes in ``setDomain``. By default that frame's
    x axis is the mid-side vector from edge 1-4 to edge 2-3.

    * Fork, and upstream from PR #1606 (merged 2025-05-16): the section x
      axis is that mid-side vector.
    * Older upstream, including PyPI openseespy 3.7.1.x: the default
      branch declares a second ``e1`` that hides the outer one. The angle
      becomes ``acos(0) = +90`` deg, so the section x axis is the element's
      local **y** axis, and every ``PlateRebar`` angle lands 90 deg away
      from the fork.

    The explicit ``-local`` branch is correct on both builds, and
    ``ASDShellQ4(local_cs=(x1, x2, x3))`` reaches it (it emits ``-local``;
    it used to emit a ``-localCS`` the element does not parse). Pass
    ``local_cs`` to pin the section x axis on any build; without it, on an
    old upstream build swap the angles (``0`` <-> ``90``) to get the fork's
    layout.
    ``tests/opensees/live/test_plate_rebar_layers_live.py`` records the
    measured swap.
    """

    material: UniaxialMaterial
    angle: float

    def __post_init__(self) -> None:
        if not isinstance(self.material, UniaxialMaterial):
            raise TypeError(
                "PlateRebar: material must be a UniaxialMaterial primitive, "
                f"got {type(self.material).__name__!r}."
            )
        _require_finite("PlateRebar", "angle", self.angle)

    def _emit(self, emitter: Emitter, tag: int) -> None:
        mat_tag = resolve_tag(emitter, self.material)
        emitter.nDMaterial("PlateRebar", tag, mat_tag, self.angle)

    def dependencies(self) -> tuple[Primitive, ...]:
        return (self.material,)


@dataclass(frozen=True, kw_only=True, slots=True)
class PlateFromPlaneStress(NDMaterial):
    """``nDMaterial PlateFromPlaneStress`` — a plane-stress law as a shell layer.

    Tcl signature (stock OpenSees; ``PlateFromPlaneStressMaterial`` is an
    alias)::

        nDMaterial PlateFromPlaneStress $tag $psTag $OutOfPlaneModulus

    Lifts a plane-stress material to a **PlateFiber** material (strain
    order 5). The in-plane components go to the wrapped law; the two
    transverse-shear components get an uncoupled linear modulus ``G_out``.
    This is the usual way to put a plane-stress concrete law into a layered
    RC shell.

    **Valid layer.** Its ``getCopy`` answers ``"PlateFiber"`` only, which is
    what the C++ ``LayeredShellFiberSection`` behind
    :class:`~apeGmsh.opensees.section.plate.LayeredShell` asks for.

    Parameters
    ----------
    material
        The wrapped nD material. OpenSees takes ``getCopy("PlaneStress")``
        of it without checking the result, so it must have a plane-stress
        view: a 2-D/plane-stress material, or any 3-D material (the base
        class condenses a 3-D law to plane stress). :class:`PlateRebar` and
        :class:`PlateFromPlaneStress` itself have no such view, and
        :class:`PlateFiber` answers with an order-5 copy of itself; all
        three are refused. Emitted before this material (via
        :meth:`dependencies`).
    G_out
        Out-of-plane (transverse) shear modulus. Must be finite and ``> 0``.
    """

    material: NDMaterial
    G_out: float

    def __post_init__(self) -> None:
        if not isinstance(self.material, NDMaterial):
            raise TypeError(
                "PlateFromPlaneStress: material must be an NDMaterial "
                f"primitive, got {type(self.material).__name__!r}."
            )
        if isinstance(self.material, (PlateRebar, PlateFromPlaneStress)):
            raise TypeError(
                "PlateFromPlaneStress: material must have a plane-stress "
                f"view; {type(self.material).__name__} answers "
                "getCopy('PlateFiber') only, and OpenSees would dereference "
                "the null copy. Wrap the plane-stress law instead."
            )
        if isinstance(self.material, PlateFiber):
            raise TypeError(
                "PlateFromPlaneStress: material must have a plane-stress "
                "view; PlateFiber answers getCopy('PlaneStress') with a copy "
                "of itself (strain order 5, not 3). Wrap the 3-D or "
                "plane-stress law instead."
            )
        _require_finite("PlateFromPlaneStress", "G_out", self.G_out)
        if self.G_out <= 0:
            raise ValueError(
                f"PlateFromPlaneStress: G_out must be > 0, got {self.G_out!r}."
            )

    def _emit(self, emitter: Emitter, tag: int) -> None:
        mat_tag = resolve_tag(emitter, self.material)
        emitter.nDMaterial("PlateFromPlaneStress", tag, mat_tag, self.G_out)

    def dependencies(self) -> tuple[Primitive, ...]:
        return (self.material,)


@dataclass(frozen=True, kw_only=True, slots=True)
class PlateFiber(NDMaterial):
    """``nDMaterial PlateFiber`` — a 3-D law condensed to a shell layer.

    Tcl signature (stock OpenSees; ``PlateFiberMaterial`` is an alias)::

        nDMaterial PlateFiber $tag $threeDTag

    Wraps a 3-D material as a **PlateFiber** material (strain order 5:
    ``eps11, eps22, gamma12, gamma23, gamma31``). On each trial strain it
    solves for the out-of-plane strain ``eps33`` with a local Newton loop
    until ``sigma33 = 0`` (tolerance 1e-8, at most 20 iterations), so the
    wrapped law sees a full 3-D strain.

    **Usually not needed.** ``LayeredShellFiberSection`` asks every layer
    for ``getCopy("PlateFiber")``, and the ``NDMaterial`` base class answers
    that for any 3-D law by building this same wrapper. A 3-D law with a
    native plate-fiber view (``ElasticIsotropic``, :class:`LadrunoJ2`,
    :class:`LadrunoConcrete3D`, :class:`LadrunoRCConcrete`) uses that view
    instead. Pass the 3-D law to
    :class:`~apeGmsh.opensees.section.plate.ShellLayer` directly unless you
    specifically want the generic ``sigma33 = 0`` condensation in place of
    a native view (for the Ladruno concrete laws that condensation is
    redundant with the kernel's own).

    **Valid layer.** Its ``getCopy`` answers every type with a PlateFiber
    copy of itself.

    Parameters
    ----------
    material
        The wrapped 3-D nD material. OpenSees takes
        ``getCopy("ThreeDimensional")`` of it without checking the result,
        so it must have a 3-D view. apeGmsh refuses the primitives known to
        lack one: :class:`PlateRebar`, :class:`PlateFromPlaneStress` and
        :class:`PlaneStressRebar` (null copy), :class:`LogStrain2D` (null
        copy), and :class:`PlaneStrain` and ``PlateFiber`` itself, which
        answer with a copy of the wrong strain order. Emitted before this
        material (via :meth:`dependencies`).
    """

    material: NDMaterial

    def __post_init__(self) -> None:
        if not isinstance(self.material, NDMaterial):
            raise TypeError(
                "PlateFiber: material must be an NDMaterial primitive, "
                f"got {type(self.material).__name__!r}."
            )
        if isinstance(
            self.material,
            (PlateRebar, PlateFromPlaneStress, PlaneStressRebar, LogStrain2D),
        ):
            raise TypeError(
                "PlateFiber: material must have a 3-D view; "
                f"{type(self.material).__name__} answers "
                "getCopy('ThreeDimensional') with null, and OpenSees would "
                "dereference it. Wrap the 3-D law instead."
            )
        if isinstance(self.material, (PlaneStrain, PlateFiber)):
            raise TypeError(
                "PlateFiber: material must have a 3-D view; "
                f"{type(self.material).__name__} answers "
                "getCopy('ThreeDimensional') with a copy of itself (strain "
                f"order {3 if isinstance(self.material, PlaneStrain) else 5}"
                ", not 6). Wrap the 3-D law instead."
            )

    def _emit(self, emitter: Emitter, tag: int) -> None:
        mat_tag = resolve_tag(emitter, self.material)
        emitter.nDMaterial("PlateFiber", tag, mat_tag)

    def dependencies(self) -> tuple[Primitive, ...]:
        return (self.material,)


@dataclass(frozen=True, kw_only=True, slots=True)
class PlaneStressRebar(NDMaterial):
    """``nDMaterial PlaneStressRebarMaterial`` — smeared rebar for plane stress.

    Tcl signature (stock OpenSees, classic Tcl interpreter)::

        nDMaterial PlaneStressRebarMaterial $tag $uniTag $angle

    The plane-stress sibling of :class:`PlateRebar`: a uniaxial steel law
    acting along one in-plane direction, as a **PlaneStress** material
    (strain order 3: ``eps11, eps22, gamma12``). Use it in plane-stress
    continuum elements (e.g. ``FourNodeQuad`` with ``plane_type=
    "PlaneStress"``).

    **Not a shell layer.** Its ``getCopy`` answers ``"PlaneStress"`` /
    ``"PlaneStress2D"`` only. ``LayeredShellFiberSection`` asks for
    ``"PlateFiber"`` and calls ``exit(-1)`` on the null answer, so
    :class:`~apeGmsh.opensees.section.plate.ShellLayer` refuses it; use
    :class:`PlateRebar` for shell layers.

    .. note::
       **Tcl only.** The keyword is registered in the classic Tcl
       interpreter (``TclModelBuilderNDMaterialCommand.cpp``) but not in
       the Python interpreter's material map
       (``OpenSeesNDMaterialCommands.cpp``), so openseespy — stock or the
       Ladruno fork — answers ``material type PlaneStressRebarMaterial is
       unknown``. Emission works through every emitter; only a Tcl deck
       run by ``OpenSees.exe`` builds it.

    Parameters
    ----------
    material
        The uniaxial steel law. Emitted before this material (via
        :meth:`dependencies`).
    angle
        Bar direction in **degrees** from the element's local x axis. Any
        finite value.
    """

    material: UniaxialMaterial
    angle: float

    def __post_init__(self) -> None:
        if not isinstance(self.material, UniaxialMaterial):
            raise TypeError(
                "PlaneStressRebar: material must be a UniaxialMaterial "
                f"primitive, got {type(self.material).__name__!r}."
            )
        _require_finite("PlaneStressRebar", "angle", self.angle)

    def _emit(self, emitter: Emitter, tag: int) -> None:
        mat_tag = resolve_tag(emitter, self.material)
        emitter.nDMaterial("PlaneStressRebarMaterial", tag, mat_tag, self.angle)

    def dependencies(self) -> tuple[Primitive, ...]:
        return (self.material,)


# ---------------------------------------------------------------------------
# ASDConcrete3D — Petracca plastic-damage, crack-band-regularized concrete
# ---------------------------------------------------------------------------
#
# See ADR 0044 (asdconcrete-regularization-contract). Two facts drive the
# design, both source-verified against OpenSees 7c92197:
#
#   * Regularization is per-ELEMENT (one material clone per Gauss point,
#     Brick.cpp:190-197); a tag shared across a graded mesh self-regularizes
#     correctly per element.
#   * The native ``-fc`` command CANNOT take a user fracture energy (no
#     ``-Gf``/``-Gc`` token; it derives them from ``fc`` via CEB-FIP). To honour
#     a user-supplied ``Gf``/``Gc`` — the physical regularization input — apeGmsh
#     OWNS the backbone (see :mod:`._asdconcrete_laws`) and emits the explicit
#     ``-Te/-Ts/-Td/-Ce/-Cs/-Cd`` points. The solver integrates exactly those
#     points, so there is no parity-drift surface.
#
# ``-autoRegularization`` requires an explicit ``$lch_ref`` value (the bare flag
# is a parser error); the curve and the emitted ``lch_ref`` share one reference
# length so ``area*lch_ref == Gf`` per element.


class ASDRegularizationWarning(UserWarning):
    """Raised (as a warning) when an element exceeds the crack-band ceiling.

    Subclass of :class:`UserWarning` so it can be silenced per-call or
    promoted to an error in CI via
    ``pytest -W error::...ASDRegularizationWarning`` — the warn-as-contract
    idiom (cf. ``ComposeInterfaceSizeWarning``). Over-ceiling elements yield
    an over-brittle, mesh-dependent response (the binary floors the fracture
    energy); the model is still well-formed, so this never blocks emit.
    """


class ASDImplexAlphaIgnoredWarning(UserWarning):
    """Raised (as a warning) when ``implex_alpha`` is set without ``implex``.

    ``-implexAlpha`` only scales the IMPL-EX extrapolation, so with
    ``implex=False`` a non-default ``implex_alpha`` is never emitted and has
    no effect. Subclass of :class:`UserWarning` for the warn-as-contract
    idiom (cf. :class:`ASDRegularizationWarning`).
    """


class SanisandIntegrationWarning(UserWarning):
    """Raised (as a warning) for a SANISAND setting known to bite silently.

    Subclass of :class:`UserWarning` so it can be silenced per-call or
    promoted to an error in CI via
    ``pytest -W error::...SanisandIntegrationWarning`` — the
    warn-as-contract idiom (cf. :class:`ASDRegularizationWarning`). Covers
    the :class:`ManzariDafalias` integration schemes whose adaptive-substep
    and yield-drift-correction code is dead (3, 5) and the ``ssp`` element
    pairing whose stabilization stiffness is built from a wrongly
    referenced initial tangent. The model is still well-formed and the
    defect is upstream's, so this never blocks emit.
    """


@dataclass(frozen=True, kw_only=True, slots=True)
class ASDConcrete3D(NDMaterial):
    """``nDMaterial ASDConcrete3D`` — Petracca plastic-damage concrete.

    Prefer the :meth:`from_fc` constructor (physical inputs ``fc, ft, Gf,
    Gc``); the raw constructor takes pre-built backbones for
    test-calibrated or Mander-confined curves.

    Parameters
    ----------
    E, v, rho
        Young's modulus (``>0``), Poisson's ratio (``[0, 0.5)``), density.
    Te, Ts, Td / Ce, Cs, Cd
        Tension / compression backbone points: total strain, nominal
        stress, damage ``d in [0, 1)``. The three lists in each triple
        must share length (``>= 2``) and start at the origin.
    lch_ref
        Reference band width (``>0``) the backbone's fracture energy is
        calibrated to; emitted to ``-autoRegularization``. The physics is
        invariant to its value (ADR 0044), but it must be supplied — the
        bare flag is a parser error.
    Kc
        Lubliner triaxial shape ratio, ``[2/3, 1]`` (confinement
        sensitivity; default ``2/3``).
    eta, cdf, implex
        Rate-dependent viscosity, tension/compression cross-damage factor,
        IMPL-EX integration flag.
    implex_alpha
        IMPL-EX extrapolation factor (``-implexAlpha``, ``>= 0``, default
        ``1.0``; ``0`` turns the extrapolation off). Emitted only when
        ``implex`` and different from 1; set without ``implex`` it warns
        (:class:`ASDImplexAlphaIgnoredWarning`).
    tangent
        Tangent operator handed to the solver: ``"secant"`` (default — the
        damaged secant stiffness, what the parser builds without a flag) or
        ``"numerical"`` (``-tangent``: a forward-difference tangent, one
        extra return map per strain component per call). The C++ ignores
        ``-tangent`` under IMPL-EX, whose tangent IS the secant
        (``ASDConcrete3DMaterial::setTrialStrain``: ``if (tangent &&
        !implex)``), so ``"numerical"`` with ``implex=True`` is refused.
        A stock OpenSees parser has the same flag.
    auto_regularize
        Emit ``-autoRegularization $lch_ref`` (default ``True``). Disable
        only to deliberately opt out of mesh regularization.
    crack_planes
        ``(nct, ncc, smoothing_angle)`` for ``-crackPlanes $nct $ncc
        $smoothingAngle``: anisotropic damage memory. With it, the
        equivalent strain driving tension (``nct``) and compression
        (``ncc``) damage is stored per crack-plane normal instead of as one
        isotropic scalar, so a crack opened in one direction does not soften
        an orthogonal one. ``nct``/``ncc`` are the number of subdivisions
        per 90 degrees of the hemisphere of sampled normals (``n`` gives
        ``2n(2n-1)+1`` normals; ``0`` keeps that side isotropic, the
        parser default). ``smoothing_angle`` (degrees, parser default
        ``45``) spreads an update to the normals within that angle of the
        current one. Integers ``>= 0`` and a finite angle ``>= 0`` (the
        C++ silently clamps negative counts to 0 and takes ``abs`` of the
        angle, so a sign there is a mistake and is refused). ``None``
        (default) emits no flag.
    ft, Gf
        Provenance from :meth:`from_fc` (tensile strength, tensile fracture
        energy per area) — used by :meth:`l_max` / :meth:`check_element_size`.
        ``None`` for raw-curve construction (then :meth:`l_max` returns
        ``None``).

    Notes
    -----
    3-D only — for a 2-D/shell element wrap in :class:`PlaneStrain`. The
    1-D sibling (fibers) is confinement-blind; bake Mander into its
    backbone yourself (ADR 0044, deferred ``ConfinedConcrete`` helper).
    """

    E: float
    v: float
    Te: tuple[float, ...]
    Ts: tuple[float, ...]
    Td: tuple[float, ...]
    Ce: tuple[float, ...]
    Cs: tuple[float, ...]
    Cd: tuple[float, ...]
    lch_ref: float
    rho: float = 0.0
    Kc: float = 2.0 / 3.0
    eta: float = 0.0
    cdf: float = 0.0
    implex: bool = False
    implex_alpha: float = 1.0
    auto_regularize: bool = True
    ft: float | None = None
    Gf: float | None = None
    tangent: str = "secant"
    crack_planes: tuple[int, int, float] | None = None

    _TANGENTS: ClassVar[frozenset[str]] = frozenset({"secant", "numerical"})

    @classmethod
    def from_stko(
        cls, *,
        E: float,
        v: float,
        fcp: float,
        ft: float | None = None,
        fc0: float | None = None,
        fcr: float | None = None,
        ecp: float | None = None,
        Gt: float | None = None,
        Gc: float | None = None,
        pscale_t: float = 1.0,
        pscale_c: float = 1.0,
        rho: float = 0.0,
        Kc: float = 2.0 / 3.0,
        eta: float = 0.0,
        cdf: float = 0.0,
        implex: bool = False,
        implex_alpha: float = 1.0,
        tangent: str = "secant",
        crack_planes: tuple[int, int, float] | None = None,
    ) -> "ASDConcrete3D":
        """Build from the STKO ``ASDConcrete3D`` preset parameters.

        Same inputs as the STKO dialog (``Concrete (9P)``): elastic ``E, v``;
        tensile strength ``ft``; compressive stress at the end of the linear
        branch ``fc0``, peak ``fcp``, residual ``fcr``; strain at peak
        ``ecp``; tensile / compressive fracture energies per area ``Gt`` /
        ``Gc``; plasticity scale factors ``pscale_t`` / ``pscale_c`` in
        ``[0, 1]``. Omitted values take the ``Concrete (1P)`` defaults:
        ``ft = fcp/10``, ``fc0 = fcp/2``, ``fcr = fcp/10``, ``ecp = 2 fcp/E``,
        ``Gt = 0.073 fcp^0.18``, ``Gc = 250 Gt``, so the 4P and 6P presets
        are the matching subsets of arguments. ``lch_ref`` is derived the way
        STKO does (``min(hmin_t, hmin_c)``).

        Units: the default ``Gt`` formula is the CEB-FIP fit in **N and mm**
        (``fcp`` in MPa, ``Gt`` in N/mm). It gives a wrong ``Gt`` (and so a
        wrong default ``Gc``) in any other unit system; there, pass ``Gt``
        and ``Gc`` explicitly.
        """
        if E <= 0:
            raise ValueError(f"ASDConcrete3D.from_stko: E must be > 0, got {E!r}")
        if fcp <= 0:
            raise ValueError(
                f"ASDConcrete3D.from_stko: fcp must be > 0, got {fcp!r}")
        for label, val in (("ft", ft), ("fc0", fc0), ("fcr", fcr),
                           ("ecp", ecp), ("Gt", Gt), ("Gc", Gc)):
            if val is not None and val <= 0:
                raise ValueError(
                    f"ASDConcrete3D.from_stko: {label} must be > 0 if "
                    f"supplied, got {val!r}"
                )
        for label, val in (("pscale_t", pscale_t), ("pscale_c", pscale_c)):
            if not (0.0 <= val <= 1.0):
                raise ValueError(
                    f"ASDConcrete3D.from_stko: {label} must be in [0, 1], "
                    f"got {val!r}"
                )
        ft_ = ft if ft is not None else 0.1 * fcp
        fc0_ = fc0 if fc0 is not None else 0.5 * fcp
        fcr_ = fcr if fcr is not None else 0.1 * fcp
        ecp_ = ecp if ecp is not None else 2.0 * fcp / E
        Gt_ = Gt if Gt is not None else _laws.ceb_fip_Gf(fcp)
        Gc_ = Gc if Gc is not None else 250.0 * Gt_
        # STKO's own checks (ASDConcrete3D.py:472): fc0 < fcp, fcr <= fcp.
        if not fc0_ < fcp:
            raise ValueError(
                f"ASDConcrete3D.from_stko: fc0 ({fc0_!r}) must be below "
                f"fcp ({fcp!r})."
            )
        if not fcr_ <= fcp:
            raise ValueError(
                f"ASDConcrete3D.from_stko: fcr ({fcr_!r}) must not exceed "
                f"fcp ({fcp!r})."
            )
        if ecp_ <= fcp / E:
            raise ValueError(
                f"ASDConcrete3D.from_stko: ecp ({ecp_!r}) must exceed the "
                f"elastic strain at peak fcp/E ({fcp / E!r})."
            )
        lch = _laws.auto_lch_ref(E, fcp, ft_, Gt_, Gc_, ec=ecp_)
        Te, Ts, Td = _laws.make_tension(E, ft_, Gt_, lch, pscale=pscale_t)
        Ce, Cs, Cd = _laws.make_compression(
            E, fcp, Gc_, lch, fc0=fc0_, fcr=fcr_, ec=ecp_, pscale=pscale_c)
        return cls(
            E=E, v=v,
            Te=tuple(Te), Ts=tuple(Ts), Td=tuple(Td),
            Ce=tuple(Ce), Cs=tuple(Cs), Cd=tuple(Cd),
            lch_ref=lch, rho=rho, Kc=Kc, eta=eta, cdf=cdf, implex=implex,
            implex_alpha=implex_alpha, ft=ft_, Gf=Gt_, tangent=tangent,
            crack_planes=crack_planes,
        )

    @classmethod
    def from_fc(
        cls, *,
        E: float,
        v: float,
        fc: float,
        ft: float | None = None,
        Gf: float | None = None,
        Gc: float | None = None,
        lch_ref: float | None = None,
        rho: float = 0.0,
        Kc: float = 2.0 / 3.0,
        eta: float = 0.0,
        cdf: float = 0.0,
        implex: bool = False,
        tangent: str = "secant",
        crack_planes: tuple[int, int, float] | None = None,
        units: str = "MPa-mm-N",
    ) -> "ASDConcrete3D":
        """Build from physical inputs, generating the backbone in Python.

        ``ft`` defaults to ``0.1*fc``; ``Gf`` (tensile) and ``Gc``
        (compressive) fracture energies per area default to the CEB-FIP
        correlations (``Gf = 0.073 fc^0.18``, ``Gc = 2 Gf (fc/ft)^2``).
        ``lch_ref`` defaults to the native self-derived ``min(hmin_t,
        hmin_c)``; pass a representative element size for better-conditioned
        softening (ADR 0044).
        """
        if E <= 0:
            raise ValueError(f"ASDConcrete3D.from_fc: E must be > 0, got {E!r}")
        if fc <= 0:
            raise ValueError(f"ASDConcrete3D.from_fc: fc must be > 0, got {fc!r}")
        for label, val in (("ft", ft), ("Gf", Gf), ("Gc", Gc),
                           ("lch_ref", lch_ref)):
            if val is not None and val <= 0:
                raise ValueError(
                    f"ASDConcrete3D.from_fc: {label} must be > 0 if supplied, "
                    f"got {val!r}"
                )
        ft_ = ft if ft is not None else _laws.default_ft(fc)
        Gf_ = Gf if Gf is not None else _laws.ceb_fip_Gf(fc, units=units)
        Gc_ = Gc if Gc is not None else _laws.ceb_fip_Gc(fc, ft_, Gf_)
        lch = lch_ref if lch_ref is not None else _laws.auto_lch_ref(
            E, fc, ft_, Gf_, Gc_)
        Te, Ts, Td = _laws.make_tension(E, ft_, Gf_, lch)
        Ce, Cs, Cd = _laws.make_compression(E, fc, Gc_, lch)
        return cls(
            E=E, v=v,
            Te=tuple(Te), Ts=tuple(Ts), Td=tuple(Td),
            Ce=tuple(Ce), Cs=tuple(Cs), Cd=tuple(Cd),
            lch_ref=lch, rho=rho, Kc=Kc, eta=eta, cdf=cdf, implex=implex,
            ft=ft_, Gf=Gf_, tangent=tangent, crack_planes=crack_planes,
        )

    def __post_init__(self) -> None:
        if self.E <= 0:
            raise ValueError(f"ASDConcrete3D: E must be > 0, got {self.E!r}")
        if not (0.0 <= self.v < 0.5):
            raise ValueError(
                f"ASDConcrete3D: v must be in [0, 0.5), got {self.v!r}"
            )
        if self.lch_ref <= 0:
            raise ValueError(
                f"ASDConcrete3D: lch_ref must be > 0, got {self.lch_ref!r}"
            )
        if not (2.0 / 3.0 <= self.Kc <= 1.0):
            raise ValueError(
                f"ASDConcrete3D: Kc must be in [2/3, 1], got {self.Kc!r}"
            )
        for label, val in (("rho", self.rho), ("eta", self.eta),
                           ("cdf", self.cdf)):
            if val < 0:
                raise ValueError(
                    f"ASDConcrete3D: {label} must be >= 0, got {val!r}"
                )
        for side, (e, s, d) in (("tension", (self.Te, self.Ts, self.Td)),
                                ("compression", (self.Ce, self.Cs, self.Cd))):
            if not (len(e) == len(s) == len(d)):
                raise ValueError(
                    f"ASDConcrete3D: {side} backbone lists must share length, "
                    f"got {len(e)}/{len(s)}/{len(d)}"
                )
            if len(e) < 2:
                raise ValueError(
                    f"ASDConcrete3D: {side} backbone needs >= 2 points, "
                    f"got {len(e)}"
                )
        for dmg in (*self.Td, *self.Cd):
            if not (0.0 <= dmg < 1.0):
                raise ValueError(
                    f"ASDConcrete3D: damage must be in [0, 1), got {dmg!r}"
                )
        if self.tangent not in self._TANGENTS:
            raise ValueError(
                f"ASDConcrete3D: tangent must be one of "
                f"{sorted(self._TANGENTS)}, got {self.tangent!r} (the parser "
                f"offers the secant default and a numerical -tangent; there "
                f"is no analytical consistent tangent)."
            )
        if self.tangent == "numerical" and self.implex:
            raise ValueError(
                "ASDConcrete3D: tangent='numerical' has no effect with "
                "implex=True — the C++ uses the IMPL-EX secant and ignores "
                "-tangent. Drop one of them."
            )
        # 0 is valid: the C++ scales the extrapolation by implex_alpha
        # (ASDConcrete3DMaterial.cpp:2334), so 0 turns extrapolation off.
        if self.implex_alpha < 0:
            raise ValueError(
                f"ASDConcrete3D: implex_alpha must be >= 0, got "
                f"{self.implex_alpha!r}"
            )
        if not self.implex and self.implex_alpha != 1.0:
            warnings.warn(
                f"ASDConcrete3D: implex_alpha={self.implex_alpha!r} has no "
                f"effect with implex=False (-implexAlpha only scales the "
                f"IMPL-EX extrapolation) and is not emitted. Set implex=True "
                f"or drop implex_alpha.",
                ASDImplexAlphaIgnoredWarning,
                stacklevel=3,
            )
        if self.crack_planes is not None:
            self._check_crack_planes(self.crack_planes)

    @staticmethod
    def _check_crack_planes(cp: object) -> None:
        # The parser reads ``-crackPlanes`` as OPS_GetInt, OPS_GetInt,
        # OPS_GetDouble (ASDConcrete3DMaterial.cpp, OPS_ASDConcrete3DMaterial).
        if not isinstance(cp, tuple) or len(cp) != 3:
            raise ValueError(
                f"ASDConcrete3D: crack_planes must be a tuple "
                f"(nct, ncc, smoothing_angle), got {cp!r}"
            )
        nct, ncc, angle = cp
        for label, n in (("nct", nct), ("ncc", ncc)):
            if isinstance(n, bool) or not isinstance(n, numbers.Integral) or n < 0:
                raise ValueError(
                    f"ASDConcrete3D: crack_planes {label} must be an int "
                    f">= 0 (subdivisions per 90 degrees; 0 = isotropic), "
                    f"got {n!r}"
                )
        if (isinstance(angle, bool) or not isinstance(angle, numbers.Real)
                or not math.isfinite(angle) or angle < 0):
            raise ValueError(
                f"ASDConcrete3D: crack_planes smoothing_angle must be a "
                f"finite number of degrees >= 0, got {angle!r}"
            )

    def preview_backbone(self) -> dict[str, tuple[float, ...] | float]:
        """The exact backbone that will be emitted (read-only, for plotting)."""
        return {
            "Te": self.Te, "Ts": self.Ts, "Td": self.Td,
            "Ce": self.Ce, "Cs": self.Cs, "Cd": self.Cd,
            "lch_ref": self.lch_ref,
        }

    def l_max(self) -> float | None:
        """Crack-band snapback ceiling ``2*E*Gf/ft^2``, or ``None`` if ``Gf``/``ft`` unknown."""
        if self.ft is None or self.Gf is None:
            return None
        return _laws.l_max(self.E, self.Gf, self.ft)

    def check_element_size(self, lch: float, *, pg: str | None = None) -> bool:
        """Warn (never raise) if ``lch`` exceeds :meth:`l_max`; return ``True`` if OK.

        Intended to be called per-element at bind/emit time once realized
        geometry is available (ADR 0044, Decision 5). Returns ``True`` when
        no ceiling is known or the element is within it.
        """
        lm = self.l_max()
        if lm is not None and lch > lm:
            where = f", PG {pg!r}" if pg is not None else ""
            warnings.warn(
                f"ASDConcrete3D: element size lch={lch:g} exceeds the "
                f"crack-band snapback ceiling l_max=2*E*Gf/ft^2={lm:g} "
                f"(ratio {lch / lm:.2f}{where}). The softening fracture energy "
                f"will be floored and the response is no longer mesh-objective; "
                f"refine the mesh or increase Gf.",
                ASDRegularizationWarning,
                stacklevel=2,
            )
            return False
        return True

    def _emit(self, emitter: Emitter, tag: int) -> None:
        args: list[float | int | str] = [
            self.E, self.v,
            "-Te", *self.Te, "-Ts", *self.Ts, "-Td", *self.Td,
            "-Ce", *self.Ce, "-Cs", *self.Cs, "-Cd", *self.Cd,
            "-rho", self.rho, "-Kc", self.Kc,
        ]
        if self.eta:
            args += ["-eta", self.eta]
        if self.cdf:
            args += ["-cdf", self.cdf]
        if self.implex:
            args.append("-implex")
            if self.implex_alpha != 1.0:
                args += ["-implexAlpha", self.implex_alpha]
        if self.crack_planes is not None:
            nct, ncc, angle = self.crack_planes
            args += ["-crackPlanes", int(nct), int(ncc), float(angle)]
        if self.tangent == "numerical":
            args.append("-tangent")
        if self.auto_regularize:
            args += ["-autoRegularization", self.lch_ref]
        emitter.nDMaterial("ASDConcrete3D", tag, *args)

    def dependencies(self) -> tuple[Primitive, ...]:
        return ()


# ---------------------------------------------------------------------------
# LadrunoJ2 — combined-hardening (Voce + Chaboche) von Mises (Ladruno fork)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True, slots=True)
class LadrunoJ2(NDMaterial):
    r"""``nDMaterial LadrunoJ2`` — combined-hardening von Mises (Ladruno fork).

    OpenSees command (Ladruno fork, ``ND_TAG`` **33011**)::

        nDMaterial LadrunoJ2 tag K G \
            -iso voce sig0 Qinf b Hiso \
            [-kin N C1 g1 C2 g2 ...] \
            [-damage lemaitre r s pD Dc] \
            [-rho rho] [-autoRegularization lch_ref] [-implex]

    The fork's flagship rate-independent von Mises ``nDMaterial`` unifying
    nonlinear **isotropic** (Voce + linear) and nonlinear **kinematic**
    (Chaboche / Armstrong-Frederick) hardening — the OpenSees analogue of
    Abaqus ``*PLASTIC, COMBINED``. One class serves all five dimensional
    views (3D / PlaneStrain / AxiSymm / PlateFiber / PlaneStress).

    .. note::
       Fork-only. Emission produces a deck line on any build; the material
       is unavailable on stock ``openseespy`` and bites only at
       ``ops.run()`` (a "requires the Ladruno fork build" error).

    Parameters
    ----------
    K, G
        Bulk and shear moduli (both must be > 0).
    sig0
        Initial yield stress (Voce ``sigma_0``). Must be > 0.
    Qinf, b, Hiso
        Voce saturation stress, saturation rate (``>= 0``), and linear
        isotropic hardening modulus. All default ``0.0`` (perfectly
        plastic when also no kinematic hardening).
    backstresses
        Chaboche kinematic backstress pairs ``[(C1, gamma1), ...]`` — at
        most 8 (the fork ``MAXBACK``). Each ``C_k > 0``, ``gamma_k >= 0``.
        Empty (default) emits no ``-kin`` (pure isotropic / ``J2Plasticity``
        limit).
    rho
        Mass density (``-rho``; ``>= 0``). Emitted only when nonzero.
    lch_ref
        Characteristic-length reference for mesh-objective damage
        regularization (``-autoRegularization``; must be > 0 if supplied).
        Only meaningful together with ``damage``.
    damage
        Optional Lemaitre ductile-damage parameters ``(r, s, pD, Dc)``
        (``-damage lemaitre``). The fork requires ``r > 0`` and
        ``0 < Dc <= 1``. ``None`` (default) = no damage (byte-identical to
        the undamaged material).
    implex
        Emit ``-implex`` for the IMPL-EX (extrapolated) integration — an
        SPD tangent for explicit / softening robustness.
    """

    K: float
    G: float
    sig0: float
    Qinf: float = 0.0
    b: float = 0.0
    Hiso: float = 0.0
    backstresses: tuple[tuple[float, float], ...] = ()
    rho: float = 0.0
    lch_ref: float | None = None
    damage: tuple[float, float, float, float] | None = None
    implex: bool = False

    def __post_init__(self) -> None:
        if self.K <= 0:
            raise ValueError(f"LadrunoJ2: K must be > 0, got {self.K!r}")
        if self.G <= 0:
            raise ValueError(f"LadrunoJ2: G must be > 0, got {self.G!r}")
        _lj2.validate_iso("LadrunoJ2", self.sig0, self.Qinf, self.b, self.Hiso)
        _lj2.validate_backstresses("LadrunoJ2", self.backstresses)
        if self.rho < 0:
            raise ValueError(f"LadrunoJ2: rho must be >= 0, got {self.rho!r}")
        if self.lch_ref is not None and self.lch_ref <= 0:
            raise ValueError(
                f"LadrunoJ2: lch_ref must be > 0 if supplied, got "
                f"{self.lch_ref!r}"
            )
        if self.damage is not None:
            _lj2.validate_lemaitre("LadrunoJ2", self.damage)

    def _emit(self, emitter: Emitter, tag: int) -> None:
        args: list[float | int | str] = [self.K, self.G]
        args += _lj2.iso_args(self.sig0, self.Qinf, self.b, self.Hiso)
        args += _lj2.kin_args(self.backstresses)
        if self.rho:
            args += ["-rho", self.rho]
        if self.lch_ref is not None:
            args += ["-autoRegularization", self.lch_ref]
        if self.damage is not None:
            args += _lj2.lemaitre_args(self.damage)
        if self.implex:
            args.append("-implex")
        emitter.nDMaterial("LadrunoJ2", tag, *args)

    def dependencies(self) -> tuple[Primitive, ...]:
        return ()


# ---------------------------------------------------------------------------
# LadrunoJ2Finite — finite-strain-native combined J2 (Ladruno fork)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True, slots=True)
class LadrunoJ2Finite(NDMaterial):
    r"""``nDMaterial LadrunoJ2Finite`` — finite-strain-native combined J2.

    OpenSees command (Ladruno fork, ``ND_TAG`` **33012**)::

        nDMaterial LadrunoJ2Finite tag K G \
            -iso voce sig0 Qinf b Hiso \
            [-kin N C1 g1 ...] [-rho rho] [-implex]

    A ``FiniteStrainNDMaterial`` that does combined-hardening J2 at finite
    strain **natively** (co-rotating the backstress each step). Use it when
    you need **combined (kinematic) hardening AND large rotation** — finite
    cyclic / buckling-brace loops. For *isotropic* hardening at finite
    strain the wrapper path ``LogStrain(LadrunoJ2 -kin 0)`` is already exact
    and simpler. 3-D only; the sole consumer is
    ``LadrunoBrick ... -geom finite`` (the F-interface).

    Unlike :class:`LadrunoJ2`, the finite-strain material has **no**
    ``-damage`` and **no** ``-autoRegularization`` flags (the fork parser
    rejects them here).

    .. note::
       Fork-only. Emission works on any build; the material errors at
       ``ops.run()`` on stock ``openseespy``.

    Parameters
    ----------
    K, G
        Bulk and shear moduli (both > 0).
    sig0
        Initial yield stress (> 0).
    Qinf, b, Hiso
        Voce saturation stress, saturation rate (``>= 0``), linear
        isotropic hardening modulus (default ``0.0``).
    backstresses
        Chaboche backstress pairs ``[(C, gamma), ...]`` — at most 8.
    rho
        Mass density (``-rho``; ``>= 0``). Emitted only when nonzero.
    implex
        Emit ``-implex`` (constant SPD elastic tangent for explicit /
        quasi-static use).
    """

    is_finite_strain: ClassVar[bool] = True

    K: float
    G: float
    sig0: float
    Qinf: float = 0.0
    b: float = 0.0
    Hiso: float = 0.0
    backstresses: tuple[tuple[float, float], ...] = ()
    rho: float = 0.0
    implex: bool = False

    def __post_init__(self) -> None:
        if self.K <= 0:
            raise ValueError(f"LadrunoJ2Finite: K must be > 0, got {self.K!r}")
        if self.G <= 0:
            raise ValueError(f"LadrunoJ2Finite: G must be > 0, got {self.G!r}")
        _lj2.validate_iso(
            "LadrunoJ2Finite", self.sig0, self.Qinf, self.b, self.Hiso
        )
        _lj2.validate_backstresses("LadrunoJ2Finite", self.backstresses)
        if self.rho < 0:
            raise ValueError(
                f"LadrunoJ2Finite: rho must be >= 0, got {self.rho!r}"
            )

    def _emit(self, emitter: Emitter, tag: int) -> None:
        args: list[float | int | str] = [self.K, self.G]
        args += _lj2.iso_args(self.sig0, self.Qinf, self.b, self.Hiso)
        args += _lj2.kin_args(self.backstresses)
        if self.rho:
            args += ["-rho", self.rho]
        if self.implex:
            args.append("-implex")
        emitter.nDMaterial("LadrunoJ2Finite", tag, *args)

    def dependencies(self) -> tuple[Primitive, ...]:
        return ()


# ---------------------------------------------------------------------------
# LogStrain — Hencky finite-strain lift wrapper (Ladruno fork)
# ---------------------------------------------------------------------------

#: Inner classes over which the fork's ``LogStrain`` / ``LogStrain2D`` end
#: the OpenSees process. The wrapper's ``nDMaterial`` line asks the
#: inner for ``getType()``; these classes do not implement it, so the fork
#: prints ``<Class>::getType -- subclass responsibility`` and exits
#: (rc 255), taking an in-process session with it. Measured per pair at
#: FORK_PIN 100eb9ae by the live probe in
#: ``tests/opensees/unit/test_finite_wrapper_over_md_refused.py``. Only the
#: **direct** inner aborts: a ``StagedStrain`` between the lift and the
#: inner answers ``getType`` itself and runs, and ``InitDefGrad`` over the
#: inner is refused by the fork with an error (not an exit), so neither is
#: refused here. ``InitDefGrad(LogStrain(<inner>))`` aborts at its inner
#: ``LogStrain`` line, which this table already refuses.
#:
#: Keyed by the apeGmsh class, matched with ``isinstance`` so a subclass is
#: refused too; the value is the fork class that prints the exit message
#: (``LadrunoSANISAND`` derives from ``ManzariDafalias`` in the fork and
#: exits through it). The lift condition is in the docstring of the
#: refusal below.
FINITE_LIFT_ABORTING_INNERS: dict[type[NDMaterial], str] = {
    ManzariDafalias: "ManzariDafalias",
    LadrunoSANISAND: "ManzariDafalias",
    SAniSandMS: "SAniSandMS",
    DruckerPrager: "DruckerPrager",
}


def _refuse_aborting_lift_inner(wrapper: str, inner: NDMaterial) -> None:
    """Raise if ``wrapper`` over ``inner`` would end the fork process.

    TODO #2499: empty :data:`FINITE_LIFT_ABORTING_INNERS` once the fork pin
    implements ``getType`` for these classes. The pinned live probe fails
    first and says so.
    """
    for cls, cpp in FINITE_LIFT_ABORTING_INNERS.items():
        if isinstance(inner, cls):
            name = type(inner).__name__
            raise ValueError(
                f"{wrapper}: inner {name} ends the OpenSees process on the "
                f"Ladruno fork: the {wrapper} line asks it for getType(), "
                f"which it does not implement, and the fork exits with "
                f"'{cpp}::getType -- subclass responsibility' (rc 255). "
                f"Refused until the fork is fixed (#2499). An inner the "
                f"fork runs under {wrapper}: ElasticIsotropic or LadrunoJ2."
            )


@dataclass(frozen=True, kw_only=True, slots=True)
class LogStrain(NDMaterial):
    r"""``nDMaterial LogStrain`` — Hencky finite-strain lift (Ladruno fork).

    OpenSees command (Ladruno fork, ``ND_TAG`` **33010**)::

        nDMaterial LogStrain tag innerTag

    The material-side adaptor that lifts an *unchanged* small-strain 3-D
    ``nDMaterial`` to a genuine finite-strain (large rotation + large
    strain) material by the logarithmic (Hencky) strain-space technique
    (de Souza Neto Box 14.3). The inner return map is reused **verbatim** —
    the wrapper does the spectral pre/post-processing and returns the
    constitutive spatial tangent; the element owns the geometric stiffness.
    The result is a ``FiniteStrainNDMaterial`` (driven by ``setTrialF``),
    consumable by ``LadrunoBrick ... -geom finite``.

    Exact and objective only for the **isotropic** spine: pair it with an
    isotropic inner (e.g. ``LadrunoJ2(-kin 0)`` or ``ElasticIsotropic``;
    not ``DruckerPrager``, see the warning below). For combined (kinematic)
    hardening at finite strain use the native :class:`LadrunoJ2Finite` instead (the backstress doesn't
    co-rotate through the wrapper — dSNPO §14.11).

    .. note::
       Fork-only. The inner must yield a 3-D (order-6) copy — the fork
       parser rejects a non-3-D inner. Emission works on any build; errors
       at ``ops.run()`` on stock ``openseespy``.

    .. warning::
       A ``ManzariDafalias``, ``LadrunoSANISAND``, ``SAniSandMS`` or
       ``DruckerPrager`` inner (or a subclass) is refused at construction:
       over them the fork exits the process at the wrapper's line (#2499, :data:`FINITE_LIFT_ABORTING_INNERS`).

    Parameters
    ----------
    inner
        The wrapped small-strain 3-D :class:`NDMaterial`. Held by reference;
        its tag is resolved at emit time and the bridge emits it **before**
        the wrapper (via :meth:`dependencies`).
    """

    is_finite_strain: ClassVar[bool] = True

    inner: NDMaterial

    def __post_init__(self) -> None:
        if not isinstance(self.inner, NDMaterial):
            raise TypeError(
                "LogStrain: inner must be an NDMaterial primitive, got "
                f"{type(self.inner).__name__!r}."
            )
        _refuse_aborting_lift_inner("LogStrain", self.inner)

    def _emit(self, emitter: Emitter, tag: int) -> None:
        inner_tag = resolve_tag(emitter, self.inner)
        emitter.nDMaterial("LogStrain", tag, inner_tag)

    def dependencies(self) -> tuple[Primitive, ...]:
        return (self.inner,)


# ---------------------------------------------------------------------------
# LogStrain2D — plane Hencky finite-strain lift wrapper (Ladruno fork)
# ---------------------------------------------------------------------------

#: The two plane views a 2-D material can present (OPS_LogStrain2D.cpp).
_PLANE_TYPES_2D: tuple[str, ...] = ("PlaneStrain", "PlaneStress")


@dataclass(frozen=True, kw_only=True, slots=True)
class LogStrain2D(NDMaterial):
    r"""``nDMaterial LogStrain2D`` — plane Hencky finite-strain lift.

    OpenSees command (Ladruno fork, ``ND_TAG`` **33016**)::

        nDMaterial LogStrain2D tag innerTag <-planeStrain|-planeStress>

    The 2-D sibling of :class:`LogStrain`: the same logarithmic (Hencky)
    strain-space lift, presented as a **plane** material. It is the fork's
    only ``FiniteStrainND2DMaterial``, so it is what every
    ``Ladruno*(geom="finite")`` plane element needs — the 3-D
    :class:`LogStrain` is rejected by those elements.

    The inner is still a **3-D (order-6)** small-strain ``nDMaterial``; the
    wrapper condenses it to the plane view. Same isotropy caveat as
    :class:`LogStrain`: exact and objective only for an isotropic inner,
    and the same refusal of the inners over which the fork exits (#2499,
    :data:`FINITE_LIFT_ABORTING_INNERS`).

    .. note::
       Fork-only. Emission works on any build; errors at ``ops.run()`` on
       stock ``openseespy``.

    .. note::
       ``plane_type="PlaneStress"`` is accepted by the material but is not
       reachable from any fork plane element today: ``LadrunoQuad`` /
       ``LadrunoCST`` / ``LadrunoLST`` all refuse ``-geom finite`` outside
       plane strain (the finite plane-stress view omits the thickness
       stretch in the volume weight, ADR 70), and those classes raise at
       construction. It is exposed rather than hidden because the
       restriction lives on the *elements*, not here.

    .. warning::
       Do **not** pre-wrap the inner in :class:`PlaneStrain`. That wrapper
       presents an order-3 plane face, and the fork probes the inner for a
       ``"ThreeDimensional"`` order-6 copy::

           nDMaterial LogStrain2D 3 : inner nDMaterial 2 must be a 3D
           (order-6) material

       It is the natural wrong guess — "it feeds a 2-D element, so wrap it
       for 2-D" — but ``LogStrain2D`` *is* the plane presentation and does
       that job itself. Hand it the 3-D material directly::

           inner = ops.nDMaterial.ElasticIsotropic(E=2e8, nu=0.25)
           mat   = ops.nDMaterial.LogStrain2D(inner=inner)          # right
           mat   = ops.nDMaterial.LogStrain2D(                      # WRONG
               inner=ops.nDMaterial.PlaneStrain(base=inner))

    Parameters
    ----------
    inner
        The wrapped small-strain **3-D (order-6)** :class:`NDMaterial` —
        e.g. :class:`ElasticIsotropic` or :class:`LadrunoJ2` (not
        :class:`DruckerPrager`, see :data:`FINITE_LIFT_ABORTING_INNERS`).
        Held by reference; its tag is resolved at
        emit time and the bridge emits it **before** the wrapper (via
        :meth:`dependencies`). See the warning above about
        :class:`PlaneStrain`.
    plane_type
        ``"PlaneStrain"`` (default, matching the fork) or ``"PlaneStress"``.
    """

    is_finite_strain: ClassVar[bool] = True

    inner: NDMaterial
    plane_type: str = "PlaneStrain"

    def __post_init__(self) -> None:
        if not isinstance(self.inner, NDMaterial):
            raise TypeError(
                "LogStrain2D: inner must be an NDMaterial primitive, got "
                f"{type(self.inner).__name__!r}."
            )
        _refuse_aborting_lift_inner("LogStrain2D", self.inner)
        if self.plane_type not in _PLANE_TYPES_2D:
            raise ValueError(
                f"LogStrain2D: plane_type must be one of {_PLANE_TYPES_2D}, "
                f"got {self.plane_type!r}."
            )

    def _emit(self, emitter: Emitter, tag: int) -> None:
        inner_tag = resolve_tag(emitter, self.inner)
        # The fork defaults to plane strain, so the default flag is elided.
        args: list[int | str] = [inner_tag]
        if self.plane_type != "PlaneStrain":
            args.append("-planeStress")
        emitter.nDMaterial("LogStrain2D", tag, *args)

    def dependencies(self) -> tuple[Primitive, ...]:
        return (self.inner,)


# ---------------------------------------------------------------------------
# InitDefGrad — finite staged stress-free birth wrapper (Ladruno fork)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True, slots=True)
class InitDefGrad(NDMaterial):
    r"""``nDMaterial InitDefGrad`` — finite staged stress-free birth.

    OpenSees command (Ladruno fork, ``ND_TAG`` **33013**)::

        nDMaterial InitDefGrad tag innerTag [-noInitF] \
            [-F0 f11 f12 f13 f21 f22 f23 f31 f32 f33]

    A ``FiniteStrainNDMaterial`` wrapper that makes a continuum element
    **born stress-free at the current deformed geometry** in a staged
    analysis (a new member, a concrete lift, a backfill layer). It captures
    the per-Gauss-point birth deformation gradient ``F0`` on the first
    ``setTrialF`` and feeds the inner the relative gradient
    ``F_rel = F · F0^-1`` (objective by construction). The inner **must**
    itself be a finite-strain material (e.g. :class:`LogStrain` or
    :class:`LadrunoJ2Finite`). Also registered as ``StagedDefGrad``.

    .. note::
       Fork-only. The fork parser rejects a non-``FiniteStrainNDMaterial``
       inner. Emission works on any build; errors at ``ops.run()`` on stock
       ``openseespy``. A supplied singular ``F0`` (``det = 0``) aborts the
       fork at construction.

    Parameters
    ----------
    inner
        The wrapped finite-strain :class:`NDMaterial` (``LogStrain`` /
        ``LadrunoJ2Finite``). Emitted before the wrapper.
    no_init_f
        Emit ``-noInitF`` to opt out of birth capture (the wrapper then
        behaves as the bare inner). Defaults to ``False``.
    F0
        Optional known birth deformation gradient as **9 row-major**
        components ``(F11, F12, F13, F21, F22, F23, F31, F32, F33)``
        (``-F0``). Omit (default) for auto-capture at birth.
    """

    is_finite_strain: ClassVar[bool] = True

    inner: NDMaterial
    no_init_f: bool = False
    F0: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.inner, NDMaterial):
            raise TypeError(
                "InitDefGrad: inner must be an NDMaterial primitive, got "
                f"{type(self.inner).__name__!r}."
            )
        if self.F0 is not None and len(self.F0) != 9:
            raise ValueError(
                "InitDefGrad: F0 must have 9 row-major components "
                f"(F11..F33), got {len(self.F0)}."
            )

    def _emit(self, emitter: Emitter, tag: int) -> None:
        inner_tag = resolve_tag(emitter, self.inner)
        args: list[float | int | str] = [inner_tag]
        if self.no_init_f:
            args.append("-noInitF")
        if self.F0 is not None:
            args += ["-F0", *self.F0]
        emitter.nDMaterial("InitDefGrad", tag, *args)

    def dependencies(self) -> tuple[Primitive, ...]:
        return (self.inner,)


# ---------------------------------------------------------------------------
# StagedStrain — small-strain staged stress-free birth wrapper (Ladruno fork)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True, slots=True)
class StagedStrain(NDMaterial):
    r"""``nDMaterial StagedStrain`` — small-strain staged stress-free birth.

    OpenSees command (Ladruno fork, ``ND_TAG`` **33014**)::

        nDMaterial StagedStrain tag innerTag [-noInit] [-eps0 e1 ... e6]

    The **small-strain** member of the ``Staged*`` family (the additive
    analog of :class:`InitDefGrad`). Captures the birth strain ``eps0`` at
    the first ``setTrialStrain`` and feeds the inner
    ``eps_rel = eps - eps0``, so at birth the element is **genuinely
    virgin** (zero stress *and* zero plastic history). The everyday
    staged-build case in 2-D or 3-D. The inner may be any 3-D-capable
    ``nDMaterial`` (the fork coerces it to a 3-D view).

    .. note::
       Fork-only. ``eps0`` is read **greedily** by the parser (all remaining
       tokens) and must match the inner's 3-D order (6 Voigt components),
       else the fork silently discards it and falls back to auto-capture —
       so apeGmsh requires exactly 6 components. Emission works on any
       build; errors at ``ops.run()`` on stock ``openseespy``.

    Parameters
    ----------
    inner
        The wrapped 3-D-capable :class:`NDMaterial`. Emitted before the
        wrapper.
    no_init
        Emit ``-noInit`` to opt out of birth capture. Defaults to ``False``.
    eps0
        Optional known birth strain as **6 Voigt components**
        ``(eps_xx, eps_yy, eps_zz, gamma_xy, gamma_yz, gamma_zx)``
        (``-eps0``). Omit (default) for auto-capture at birth.
    """

    inner: NDMaterial
    no_init: bool = False
    eps0: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.inner, NDMaterial):
            raise TypeError(
                "StagedStrain: inner must be an NDMaterial primitive, got "
                f"{type(self.inner).__name__!r}."
            )
        if self.eps0 is not None and len(self.eps0) != 6:
            raise ValueError(
                "StagedStrain: eps0 must have 6 Voigt components (matching "
                f"the inner's 3-D order), got {len(self.eps0)}."
            )

    def _emit(self, emitter: Emitter, tag: int) -> None:
        inner_tag = resolve_tag(emitter, self.inner)
        args: list[float | int | str] = [inner_tag]
        if self.no_init:
            args.append("-noInit")
        # -eps0 is greedy on the parser side: it must be the LAST flag.
        if self.eps0 is not None:
            args += ["-eps0", *self.eps0]
        emitter.nDMaterial("StagedStrain", tag, *args)

    def dependencies(self) -> tuple[Primitive, ...]:
        return (self.inner,)


# ---------------------------------------------------------------------------
# LadrunoConcrete3D — CDPM2-grade solid plastic-damage concrete (Ladruno fork)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True, slots=True)
class LadrunoConcrete3D(NDMaterial):
    r"""``nDMaterial LadrunoConcrete3D`` — CDPM2-grade plastic-damage concrete.

    OpenSees command (Ladruno fork, ``ND_TAG`` **33017**)::

        nDMaterial LadrunoConcrete3D tag E nu fc ft Gf Gc \
            [-e e | -kupfer fcc/fc] [-Df Df] [-As As] [-rho rho] \
            [-hardening qh0 Hp] [-ductility Ah Bh Ch Dh] [-lch lch] \
            [-autoRegularization] [-implex] [-eta eta] \
            [-ctTemper none|alphat|proj] [-hoop K [-hoopFy fy]] \
            [-tensionLaw bilinear|exp] [-epsFc epsFc | -gcLegacy] \
            [-flowPotential cdpm2|legacy]

    The fork's flagship solid-concrete material: a CDPM2-grade isotropic
    plastic-damage model with a single Lubliner/Lee-Fenves yield surface,
    separate tension/compression damage, fracture-energy regularization
    (``Gf``/``Gc``), and an optional IMPL-EX integration. 3-D / plane /
    BeamFiber views are served from one class.

    .. warning::
       The consistent tangent is **non-symmetric** (non-associated flow);
       drive it with an unsymmetric solver (``system UmfPack`` or
       ``system FullGeneral``). ``-implex`` gives a symmetric-part-SPD
       secant on single-sign states but an unsymmetric solver is still the
       safe default.

    .. note::
       Fork-only. Emission produces a deck line on any build; the material
       is unavailable on stock ``openseespy`` and bites only at
       ``ops.run()``.

    Parameters
    ----------
    E, nu, rho
        Young's modulus (``> 0``), Poisson's ratio (``[0, 0.5)``), density
        (``>= 0``; ``-rho``, emitted only when nonzero).
    fc, ft
        Uniaxial compressive and tensile strengths as **positive
        magnitudes** (both ``> 0``; the fork requires ``ft < fc``).
    Gf, Gc
        Tensile and compressive fracture energies per unit area (both
        ``> 0``). ``Gc=None`` emits ``GC_OVER_GF * Gf`` (the same ratio
        :meth:`from_fc` uses).
    e, kupfer
        Yield-surface eccentricity. Supply ``e`` directly (``-e``; must be
        in ``(0.5, 1]``) **or** let it derive from the biaxial/uniaxial
        strength ratio ``kupfer`` (``-kupfer``; ``> 1``, default 1.16).
        Supplying both an explicit ``e`` and a non-default ``kupfer`` is a
        construction error.
    Df
        Dilatancy / flow-shape factor (``-Df``; ``> 0``, default 0.85, the
        CDPM2 value and the fork's parser default). Always emitted, so the
        deck runs the value Python reports even if the fork default changes.
    As
        Compression-ductility amplitude (``-As``; ``>= 1``, default 2.0).
    hardening
        Pre-peak hardening ``(qh0, Hp)`` (``-hardening``; default
        ``(0.3, 0.01)``, the CDPM2 values and the fork's parser default).
        Always emitted. apeGmsh defaulted to ``Df = 1.0`` / ``Hp = 0.5``
        before; pass those to reproduce an older run.
    ductility
        Compression post-peak ductility coefficients
        ``(Ah, Bh, Ch, Dh)`` (``-ductility``; default
        ``(0.08, 0.003, 2.0, 1e-6)``).
    lch
        Fixed characteristic length used when ``auto_regularize`` is off
        (``-lch``; ``> 0``, default 1.0).
    auto_regularize
        Emit the bare ``-autoRegularization`` flag so each element scales
        its softening to its own size (default ``False``).
    implex
        Emit ``-implex`` for the IMPL-EX (extrapolated) integration.
    eta
        Duvaut-Lions viscoplastic relaxation time (``-eta``; ``>= 0``,
        TIME units; needs a positive time increment to bite). Default 0.
    ct_temper
        Compression->tension damage-coupling temper, one of ``"none"``
        (literal CDPM2, default), ``"alphat"``, ``"proj"`` (``-ctTemper``).
    hoop_k, hoop_fy
        Passive transverse-hoop confining stiffness ``K`` (``-hoop``;
        ``>= 0``) and its yield ``fy`` (``-hoopFy``; ``> 0``). Active ONLY
        through the ``BeamFiber`` view (e.g. ``NDFiberSection3d``); inert
        for solid 3-D / plane views.
    tension_law
        Post-peak tension softening law: ``"bilinear"`` (CDPM2, Grassl 2013
        Eq. 58) or ``"exp"`` (exponential) — ``-tensionLaw``. ``None``
        (default) emits nothing and takes the BUILD's default, which changed
        with the flag: bilinear from :data:`LADRUNO_CONCRETE3D_TENSION_LAW_MIN_BUILD`
        on. Pin it when a result must not depend on the build.
    eps_fc
        Raw CDPM2 compressive softening strain ``eps_fc`` (``-epsFc``;
        ``> 0``), bypassing ``Gc``. ``None`` (default): ``Gc`` is used —
        as a physical compressive fracture energy on builds at or after
        :data:`LADRUNO_CONCRETE3D_TENSION_LAW_MIN_BUILD`.
    gc_legacy
        Emit ``-gcLegacy``: the pre-energy reading, ``eps_fc = Gc / (fc *
        lch)`` at the current ``lch`` (``Gc`` is then not an energy).
        Exclusive with ``eps_fc`` (the parser keeps whichever comes last).
    flow_potential
        Plastic potential: ``"cdpm2"`` (full CDPM2 potential, Eq. 22-29) or
        ``"legacy"`` (the v1 flow) — ``-flowPotential``. ``None`` emits
        nothing (build default: ``cdpm2`` from
        :data:`LADRUNO_CONCRETE3D_FLOW_POTENTIAL_MIN_BUILD` on).
    ec
        Strain at peak compression. Informational only: it is **not**
        emitted (the fork has no such token); :meth:`from_fc` uses it to set
        the ductility coefficient ``Bh``.

    **Build floors.** The four options above are documented, not enforced
    (a bare hash cannot prove ancestry — the :data:`ASDP_MIN_FORK_BUILD`
    convention). An older build does not ignore them: its parser prints
    ``unknown option '-tensionLaw'`` and refuses the material, so a deck
    that sets them fails loud there rather than running the old law.
    """

    _CT_TEMPER: ClassVar[frozenset[str]] = frozenset({"none", "alphat", "proj"})

    E: float
    nu: float
    fc: float
    ft: float
    Gf: float
    Gc: float | None = None
    e: float | None = None
    kupfer: float = 1.16
    Df: float = 0.85
    As: float = 2.0
    rho: float = 0.0
    hardening: tuple[float, float] = (0.3, 0.01)
    ductility: tuple[float, float, float, float] = (0.08, 0.003, 2.0, 1.0e-6)
    lch: float = 1.0
    auto_regularize: bool = False
    implex: bool = False
    eta: float = 0.0
    ct_temper: str = "none"
    hoop_k: float = 0.0
    hoop_fy: float = 1.0e30
    tension_law: str | None = None
    eps_fc: float | None = None
    gc_legacy: bool = False
    flow_potential: str | None = None
    ec: float | None = None

    _TENSION_LAWS: ClassVar[frozenset[str]] = frozenset({"bilinear", "exp"})
    _FLOW_POTENTIALS: ClassVar[frozenset[str]] = frozenset({"cdpm2", "legacy"})

    def __post_init__(self) -> None:
        if self.ec is not None and self.ec <= 0:
            raise ValueError(f"LadrunoConcrete3D: ec must be > 0, got {self.ec!r}")
        if self.E <= 0:
            raise ValueError(f"LadrunoConcrete3D: E must be > 0, got {self.E!r}")
        if not (0.0 <= self.nu < 0.5):
            raise ValueError(
                f"LadrunoConcrete3D: nu must be in [0, 0.5), got {self.nu!r}"
            )
        if self.fc <= 0 or self.ft <= 0:
            raise ValueError(
                "LadrunoConcrete3D: fc, ft must be > 0 (positive magnitudes), "
                f"got fc={self.fc!r}, ft={self.ft!r}"
            )
        if self.ft >= self.fc:
            raise ValueError(
                f"LadrunoConcrete3D: need ft < fc, got ft={self.ft!r}, "
                f"fc={self.fc!r}"
            )
        if self.Gf <= 0:
            raise ValueError(
                f"LadrunoConcrete3D: Gf must be > 0, got {self.Gf!r}"
            )
        if self.Gc is not None and self.Gc <= 0:
            raise ValueError(
                f"LadrunoConcrete3D: Gc must be > 0 if supplied, got {self.Gc!r}"
            )
        if len(self.hardening) != 2:
            raise ValueError(
                "LadrunoConcrete3D: hardening must be a 2-tuple (qh0, Hp) "
                f"(the fork's -hardening reads two values), got {self.hardening!r}"
            )
        if self.Df <= 0:
            raise ValueError(f"LadrunoConcrete3D: Df must be > 0, got {self.Df!r}")
        if self.As < 1.0:
            raise ValueError(
                f"LadrunoConcrete3D: As must be >= 1, got {self.As!r}"
            )
        if self.e is not None:
            if not (0.5 < self.e <= 1.0):
                raise ValueError(
                    f"LadrunoConcrete3D: e must be in (0.5, 1], got {self.e!r}"
                )
            if self.kupfer != 1.16:
                raise ValueError(
                    "LadrunoConcrete3D: supply either e or a non-default "
                    "kupfer, not both (the fork's -e overrides -kupfer)."
                )
        elif self.kupfer <= 1.0:
            raise ValueError(
                f"LadrunoConcrete3D: kupfer (fcc/fc) must be > 1, got "
                f"{self.kupfer!r}"
            )
        if self.rho < 0:
            raise ValueError(
                f"LadrunoConcrete3D: rho must be >= 0, got {self.rho!r}"
            )
        if self.lch <= 0:
            raise ValueError(
                f"LadrunoConcrete3D: lch must be > 0, got {self.lch!r}"
            )
        if self.eta < 0:
            raise ValueError(
                f"LadrunoConcrete3D: eta must be >= 0, got {self.eta!r}"
            )
        if self.ct_temper not in self._CT_TEMPER:
            raise ValueError(
                "LadrunoConcrete3D: ct_temper must be one of "
                f"{sorted(self._CT_TEMPER)}, got {self.ct_temper!r}"
            )
        if self.hoop_k < 0:
            raise ValueError(
                f"LadrunoConcrete3D: hoop_k must be >= 0, got {self.hoop_k!r}"
            )
        if self.hoop_fy <= 0:
            raise ValueError(
                f"LadrunoConcrete3D: hoop_fy must be > 0, got {self.hoop_fy!r}"
            )
        if self.tension_law is not None and (
            self.tension_law not in self._TENSION_LAWS
        ):
            raise ValueError(
                "LadrunoConcrete3D: tension_law must be one of "
                f"{sorted(self._TENSION_LAWS)} or None, got "
                f"{self.tension_law!r}"
            )
        if self.flow_potential is not None and (
            self.flow_potential not in self._FLOW_POTENTIALS
        ):
            raise ValueError(
                "LadrunoConcrete3D: flow_potential must be one of "
                f"{sorted(self._FLOW_POTENTIALS)} or None, got "
                f"{self.flow_potential!r}"
            )
        if self.eps_fc is not None:
            if not (self.eps_fc > 0):
                raise ValueError(
                    f"LadrunoConcrete3D: eps_fc must be > 0, got "
                    f"{self.eps_fc!r}"
                )
            if self.gc_legacy:
                raise ValueError(
                    "LadrunoConcrete3D: eps_fc and gc_legacy are exclusive "
                    "(-epsFc sets eps_fc directly, -gcLegacy derives it from "
                    "Gc; the parser keeps whichever comes last)."
                )

    def _emit(self, emitter: Emitter, tag: int) -> None:
        args: list[float | int | str] = [
            self.E, self.nu, self.fc, self.ft, self.Gf, self._gc()
        ]
        if self.e is not None:
            args += ["-e", self.e]
        elif self.kupfer != 1.16:
            args += ["-kupfer", self.kupfer]
        # -Df and -hardening are always emitted: the deck must run the
        # values Python reports whatever the fork's constructor default.
        args += ["-Df", self.Df]
        if self.As != 2.0:
            args += ["-As", self.As]
        if self.rho:
            args += ["-rho", self.rho]
        args += ["-hardening", *self.hardening]
        if self.ductility != (0.08, 0.003, 2.0, 1.0e-6):
            args += ["-ductility", *self.ductility]
        if self.lch != 1.0:
            args += ["-lch", self.lch]
        if self.auto_regularize:
            args.append("-autoRegularization")
        if self.implex:
            args.append("-implex")
        if self.eta:
            args += ["-eta", self.eta]
        if self.ct_temper != "none":
            args += ["-ctTemper", self.ct_temper]
        if self.hoop_k:
            args += ["-hoop", self.hoop_k]
            if self.hoop_fy != 1.0e30:
                args += ["-hoopFy", self.hoop_fy]
        if self.tension_law is not None:
            args += ["-tensionLaw", self.tension_law]
        if self.eps_fc is not None:
            args += ["-epsFc", self.eps_fc]
        if self.gc_legacy:
            args.append("-gcLegacy")
        if self.flow_potential is not None:
            args += ["-flowPotential", self.flow_potential]
        emitter.nDMaterial("LadrunoConcrete3D", tag, *args)

    def _gc(self) -> float:
        """The emitted ``Gc``: the supplied value, else ``GC_OVER_GF * Gf``."""
        return self.Gc if self.Gc is not None else _laws.GC_OVER_GF * self.Gf

    def l_max(self) -> tuple[float, float]:
        r"""Crack-band snapback ceilings ``(l_max_t, l_max_c)``.

        .. math::
            l_{\max,t} = k\,\frac{E G_f}{f_t^2}, \qquad
            l_{\max,c} = \frac{2 E G_c}{f_c^2 (1 + H_p)}

        with ``k = 20/21`` for the CDPM2 bilinear law (``tension_law`` of
        ``"bilinear"`` or ``None``, the fork default) and ``k = 1`` for
        ``"exp"`` (:func:`._asdconcrete_laws.tension_snapback_factor`).
        ``Gc`` is the emitted value (``GC_OVER_GF * Gf`` when ``None``).
        The emit-time sweep (``sweep_asdconcrete_element_size``) warns when
        an element, or the fixed ``lch``, exceeds ``min(l_max_t, l_max_c)``.
        """
        gc = self._gc()
        hp = float(self.hardening[1])
        factor = _laws.tension_snapback_factor(self.tension_law)
        l_max_t = factor * self.E * self.Gf / (self.ft * self.ft)
        l_max_c = 2.0 * self.E * gc / ((self.fc * self.fc) * (1.0 + hp))
        return (l_max_t, l_max_c)

    @property
    def epsc0(self) -> float | None:
        """Alias for ec."""
        return self.ec

    def check_element_size(self, h_max: float, *, pg: str | None = None) -> None:
        """Raise ValueError if h_max exceeds min(l_max_t, l_max_c)."""
        if h_max <= 0:
            raise ValueError(f"LadrunoConcrete3D: h_max must be > 0, got {h_max!r}")
        l_max_t, l_max_c = self.l_max()
        l_ceil = min(l_max_t, l_max_c)
        if h_max > l_ceil:
            where = f" (PG {pg!r})" if pg is not None else ""
            raise ValueError(
                f"LadrunoConcrete3D: element size h_max={h_max:g} exceeds "
                f"snap-back ceiling min(l_max_t, l_max_c)={l_ceil:g}{where} "
                f"(l_max_t={l_max_t:g}, l_max_c={l_max_c:g}, ratio={h_max / l_ceil:.3f}). "
                f"Refine the mesh or adjust fracture energy to prevent snap-back."
            )

    @classmethod
    def from_fc(
        cls,
        fc: float,
        *,
        units: str = "MPa-mm-N",
        aggregate: str = "quartzite",
        **kwargs: Any,
    ) -> "LadrunoConcrete3D":
        r"""Build from the mean compressive strength ``fc`` (turnkey calibration).

        ``E``, ``nu``, ``ft``, ``Gf``, ``Gc``, ``ec``, ``Df``, ``hardening``,
        ``As`` and the ductility ``Bh`` come from
        :func:`._asdconcrete_laws.fib_mc2010_concrete_params` (its docstring
        cites each source); any of them can be overridden by keyword.
        ``units`` is an explicit preset (``"MPa-mm-N"``, ``"Pa-m-N"``,
        ``"kPa-m-kN"``, ``"psi-in-lbf"``, ``"ksi-in-kip"``). The CDPM2
        ``Df = 0.85`` / ``Hp = 0.01`` are the constructor's defaults too.
        ``flow_potential`` is left to the build.
        """
        params = _laws.fib_mc2010_concrete_params(
            fc, units=units, aggregate=aggregate
        )
        E = kwargs.pop("E", params.E)
        nu = kwargs.pop("nu", params.nu)
        ft = kwargs.pop("ft", params.ft)
        fc_val = kwargs.pop("fc", params.fc)
        Gf = kwargs.pop("Gf", kwargs.pop("Gt", params.Gf))
        Gc = kwargs.pop("Gc", params.Gc)
        ec = kwargs.pop("ec", kwargs.pop("eps_c1", kwargs.pop("epsc0", params.ec)))
        Df = kwargs.pop("Df", params.Df)
        hardening = kwargs.pop("hardening", params.hardening)
        if "ductility" in kwargs:
            ductility = kwargs.pop("ductility")
        else:
            bh = max(0.001, ec - fc_val / E)
            ductility = (0.08, bh, 2.0, 1.0e-6)
        As = kwargs.pop("As", params.As)
        auto_regularize = kwargs.pop("auto_regularize", True)
        tension_law = kwargs.pop("tension_law", "bilinear")
        ct_temper = kwargs.pop("ct_temper", "proj")
        return cls(
            E=E,
            nu=nu,
            fc=fc_val,
            ft=ft,
            Gf=Gf,
            Gc=Gc,
            Df=Df,
            hardening=hardening,
            ductility=ductility,
            As=As,
            auto_regularize=auto_regularize,
            tension_law=tension_law,
            ct_temper=ct_temper,
            ec=ec,
            **kwargs,
        )

    def dependencies(self) -> tuple[Primitive, ...]:
        return ()


# ---------------------------------------------------------------------------
# LadrunoRCConcrete / LadrunoRCFiniteStrain — RC plastic-damage + MCFT
# ---------------------------------------------------------------------------
#
# The two RC materials share ONE command grammar verified against the fork
# parsers ``OPS_LadrunoRCConcrete`` / ``OPS_LadrunoRCFiniteStrain`` (the
# finite-strain twin is the Hencky view of the same plastic-damage law). The
# grammar is centralized in the ``_LadrunoRC`` base so the two never drift —
# the only differences are the emitted command token (``_type``) and the
# ``is_finite_strain`` flag.
#
# Backbones are the same total-strain / nominal-stress / damage triples the
# fork builds via the ASDConcrete3D HardeningLaw c-tor, so the existing
# :mod:`._asdconcrete_laws` generator drives the :meth:`from_fc` convenience.

_TANGENT_MODES: dict[str, str | None] = {
    "consistent": None,
    "secant": "-secant",
    "numerical": "-numericalTangent",
    "dual": "-dualTangent",
}
_CRACK_GATE: frozenset[str] = frozenset({"strain", "damage"})
_CRACK_SHEAR_LAW: frozenset[str] = frozenset({"legacy", "vc"})
_SHEAR_RETENTION: frozenset[str] = frozenset({"mcft", "const", "dsfm", "rots"})
_TENS_STIFF: frozenset[str] = frozenset({"off", "vc", "cm"})


def _rc_parsed_stress(
    E: float,
    strain: "tuple[float, ...]",
    stress: "tuple[float, ...]",
    damage: "tuple[float, ...]",
) -> list[float]:
    """The stresses the fork keeps from a backbone (``buildBackbone`` there).

    The fork puts the first segment on ``E`` and caps the later ones, so on a
    backbone that does not agree with ``E`` it runs, and checks, other
    stresses than the ones given. This follows ``LadrunoRCKernel.h`` line by
    line, also where the strains repeat or go back.
    """
    def div(a: float, b: float) -> float:   # as in C++: x/0 is inf, 0/0 is nan
        if b != 0.0:
            return a / b
        return math.copysign(math.inf, a) if a != 0.0 else math.nan

    max_points = 32
    x = [abs(v) for v in strain[:max_points]]
    y = [abs(v) for v in stress[:max_points]]
    d = list(damage[:max_points]) or [0.0] * len(x)
    x_max, y_max = max(x), max(y)
    if x[0] == 0.0:
        y[0] = 0.0
    elif y[0] == 0.0:
        y[0] = E * x[0]
    elif len(x) < max_points:
        x, y, d = [0.0, *x], [0.0, *y], [0.0, *d]
    d[0] = 0.0
    y[1] = E * x[1]
    dx = [abs(b - a) for a, b in zip(x, x[1:]) if b != a]
    dy = [abs(b - a) for a, b in zip(y, y[1:]) if b != a]
    x_tol = 1.0e-6 * min([x_max, *dx])
    y_tol = 1.0e-6 * min([y_max, *dy])
    E_1 = y[1] / x[1] if x[1] > 0.0 else E
    for i in range(1, len(x)):
        x_old, y_old, d_old = x[i - 1], y[i - 1], d[i - 1]
        x_i, y_i, d_i = x[i], max(y[i], y_tol), d[i]
        if x_i <= x_old:
            x_i += x_tol
        if div(y_i - y_old, x_i - x_old) > E_1:
            y_i = y_old + (x_i - x_old) * E_1
        plastic_old = (
            x_old - y_old / ((1.0 - d_old) * E_1) if d_old < 1.0 else x_old)
        plastic = x_i - y_i / ((1.0 - d_i) * E_1) if d_i < 1.0 else -1.0
        if plastic < plastic_old:
            d_i = min(max(1.0 - div(y_i / E_1, x_i - plastic_old), 0.0), 1.0)
        d_i = max(d_i, d_old)
        E_d = (1.0 - d_i) * E_1
        if div(y_i - y_old, x_i - x_old) > E_d:
            y_i = E_d * (x_i - plastic_old)
        x[i], y[i], d[i] = x_i, y_i, d_i
    return y


@dataclass(frozen=True, kw_only=True, slots=True)
class _LadrunoRC(NDMaterial):
    r"""Shared base for the Ladruno-fork RC plastic-damage materials.

    Holds the full command grammar (backbones + the MCFT
    aggregate-interlock / tension-stiffening / IMPL-EX option set) common to
    :class:`LadrunoRCConcrete` and :class:`LadrunoRCFiniteStrain`. Concrete
    subclasses set the command token via ``_type`` only. Not exported / not
    instantiated directly.

    Parameters
    ----------
    E, nu, rho
        Young's modulus (``> 0``), Poisson's ratio (``[0, 0.5)``), density
        (``-rho``; ``>= 0``, emitted only when nonzero).
    Ce, Cs, Cd / Te, Ts, Td
        Compression / tension backbone points: total strain, nominal
        stress, damage ``d in [0, 1)``. ``Ce``/``Cs`` (and ``Te``/``Ts``)
        are required, equal length ``>= 2``; the damage lists ``Cd``/``Td``
        are optional (the fork pads them with zeros) — supply empty
        (default) or a list matching the strain/stress length.
    Kc
        Lubliner triaxial shape ratio ``[2/3, 1]`` (``-Kc``; default 2/3).
    beta
        Emit ``-beta`` (Lubliner dilatancy term).
    beta_floor
        Lower bound on the biaxial reduction factor (``-betaFloor``;
        default 0.1).
    lubliner_reduced
        Emit ``-lublinerReduced`` (reduced tension/compression coupling).
    tangent
        Tangent operator: ``"consistent"`` (default), ``"secant"``
        (``-secant``), ``"numerical"`` (``-numericalTangent``) or ``"dual"``
        (``-dualTangent``, the exact derivative of the return map, from fork
        build :data:`LADRUNO_RC_DUAL_TANGENT_MIN_BUILD` on). ``"dual"``
        changes the number of iterations, not the stress at a given strain.
        It is non-symmetric: pair it with an unsymmetric solver.
    interlock, cyclic, xcrack
        Aggregate-interlock shear-retention toggles (``-interlock`` /
        ``-cyclic`` / ``-xcrack``). The fork implies the weaker flags from
        the stronger ones; emitted here verbatim as set.
    agg, crack_strain, crack_spacing, lch, beta_sr_min
        Interlock geometry / state inputs (``-agg`` 16.0, ``-crackStrain``
        0, ``-crackSpacing`` 0, ``-lch`` 0, ``-betaSrMin`` 0.01). Interlock
        needs ``crack_spacing`` or ``lch`` (in the model's length unit):
        with neither, the fork takes a crack spacing of 1.0 unit (not the
        element size), so construction raises ``ValueError``.
        ``shear_retention="rots"`` skips the fixed crack and needs neither.
    shear_retention, shear_ret_factor
        Crack-shear retention curve ``{"mcft" (default), "const", "dsfm",
        "rots"}`` (``-shearRetention``) and the ``const``-mode retention
        factor (``-shearRetFactor``; default 0.4).
    deg_kappa, deg_slip_ref, deg_min
        Slip-driven interlock-wear law (``-degKappa`` 0.5, ``-degSlipRef``
        0.01, ``-degMin`` 0.1; only meaningful under ``xcrack``).
    implex, implex_alpha, implex_control
        IMPL-EX integration: ``-implex`` flag, extrapolation factor
        (``-implexAlpha``; default 1.0), and the adaptive control
        ``(err_tol, time_red_lim)`` (``-implexControl``; ``None`` = off).
    tens_stiff, tens_stiff_c, tens_stiff_alpha
        Tension stiffening ``{"off" (default), "vc" (Bentz),
        "cm" (Collins-Mitchell)}`` (``-tensStiff``) with its coefficient
        (``-tensStiffC``; ``> 0``, only read in ``vc`` mode) and the factor
        on ``ft`` of the ``cm`` law (``-tensStiffAlpha``; default 1.0, only
        read in ``cm`` mode). ``tens_stiff_c=None`` (default)
        emits nothing, so the build's own ``vc`` default applies: 200
        (Vecchio-Collins 1986) from fork build
        :data:`LADRUNO_RC_C2_MIN_BUILD` on, 500 (Collins-Mitchell 1991)
        before it. Pass ``tens_stiff_c`` explicitly to pin the curve.
    beta_c
        MCFT compression-softening coefficient ``beta = 1/(0.8 + C eps1)``
        (``-betaC``; ``> 0``). ``None`` (default) emits nothing, so the
        fork's own ``C = 170`` applies (Vecchio & Collins 1986 use
        ``0.34/|eps'c|``, i.e. ``C=189`` for the PV20 panel). Needs fork
        build :data:`LADRUNO_RC_C2_MIN_BUILD` or later: the live route
        refuses an engine without it, and the Tcl / openseespy emitters warn
        (:class:`LadrunoRCBuildWarning`), because an engine before fork PR
        #923 discards an unknown option without an error.
    cracked_nu
        Poisson's ratio used once the in-plane principal tensile strain
        reaches the cracking strain (``-crackedNu``; ``[0, 0.5)``). ``None``
        (default) emits nothing, so the elastic ``nu`` is kept after
        cracking (pre-C2 behaviour). PV20 finding (measured on a fork
        PR #873 build): keeping the elastic ``nu`` after cracking
        overstates shear strength by 8-10 %; ``cracked_nu=0`` reproduces
        the MCFT hand solution. Same build gate as ``beta_c``. When it acts
        is decided by ``crack_gate``.
    crack_gate
        What counts as cracked (``-crackGate``), for ``cracked_nu`` and for
        the tension stiffening: ``"strain"``, the principal tensile strain
        reaches the cracking strain, or ``"damage"``, tensile damage has
        started. Under ``"strain"`` the Poisson expansion of a compressed
        point also counts. ``None`` (default) emits nothing, and what the
        fork then takes depends on the build: ``"strain"``, except that
        ``LadrunoRCConcrete`` takes ``"damage"`` in a beam fibre and, from
        fork PR #1431 on, whenever ``tens_stiff`` is on. Pass it explicitly
        to pin the material. Needs fork build
        :data:`LADRUNO_RC_CRACK_GATE_MIN_BUILD` or later, gated like
        ``beta_c``.
    crack_shear_law
        Shear that a crack can pass (``-crackShearLaw``, ``LadrunoRCConcrete``
        only). ``"legacy"`` (default) emits nothing: the interlock options
        above, off unless set. ``"vc"`` caps the shear on two fixed crack
        planes with Vecchio & Collins (1986) Eq. 28, which counts the
        compression across the crack. In plane stress it only takes strength
        away. It has no slip memory, so use it for the strength of a wall and
        not for the pinching of its loops, and it is off in a beam fibre. Use
        it with ``tangent="dual"``.

        **The model must be in MPa and mm.** Eq. 28 holds only in those
        units, so ``"vc"`` needs ``crack_spacing`` (10 to 5000 mm; ``lch``
        does not stand in for it) and refuses ``agg`` outside 2 to 80 mm,
        ``E`` outside 5000 to 80000 MPa and a compressive strength outside 5
        to 120 MPa. ``-agg`` is always emitted with it. It implies
        ``-interlock`` and ``crack_gate="damage"``, and it refuses
        ``crack_gate="strain"``, ``implex``, a tension backbone without
        softening and the older interlock options (``cyclic``, ``xcrack``,
        ``deg_*``, ``shear_retention``, ``shear_ret_factor``). Needs fork
        build :data:`LADRUNO_RC_CRACK_SHEAR_MIN_BUILD` or later, gated like
        ``beta_c``.
    auto_regularization
        Crack-band (Bazant-Oh) reference length (``-autoRegularization
        $lch_ref``; ``> 0``). ``None`` (default) = off / baseline-identical.
    fc, ft, Gf, Gc, epsc0
        Provenance from :meth:`from_fc` (strengths, fracture energies, peak
        compressive strain). Not emitted: the backbones carry them.
    """

    _type: ClassVar[str] = ""

    E: float
    nu: float
    Ce: tuple[float, ...]
    Cs: tuple[float, ...]
    Te: tuple[float, ...]
    Ts: tuple[float, ...]
    Cd: tuple[float, ...] = ()
    Td: tuple[float, ...] = ()
    rho: float = 0.0
    Kc: float = 2.0 / 3.0
    beta: bool = False
    beta_floor: float = 0.1
    lubliner_reduced: bool = False
    tangent: str = "consistent"
    interlock: bool = False
    cyclic: bool = False
    xcrack: bool = False
    agg: float = 16.0
    crack_strain: float = 0.0
    crack_spacing: float = 0.0
    lch: float = 0.0
    beta_sr_min: float = 0.01
    shear_retention: str = "mcft"
    shear_ret_factor: float = 0.4
    deg_kappa: float = 0.5
    deg_slip_ref: float = 0.01
    deg_min: float = 0.1
    implex: bool = False
    implex_alpha: float = 1.0
    implex_control: tuple[float, float] | None = None
    tens_stiff: str = "off"
    tens_stiff_c: float | None = None
    tens_stiff_alpha: float = 1.0
    beta_c: float | None = None
    cracked_nu: float | None = None
    crack_gate: str | None = None
    crack_shear_law: str = "legacy"
    auto_regularization: float | None = None
    fc: float | None = None
    ft: float | None = None
    Gf: float | None = None
    Gc: float | None = None
    epsc0: float | None = None

    @classmethod
    def from_fc(
        cls,
        fc: float | None = None,
        *,
        E: float | None = None,
        nu: float | None = None,
        ft: float | None = None,
        Gf: float | None = None,
        Gc: float | None = None,
        lch_ref: float | None = None,
        rho: float = 0.0,
        regularize: bool = True,
        calibration: str = "legacy",
        units: str = "MPa-mm-N",
        aggregate: str = "quartzite",
        **kwargs: Any,
    ) -> "Self":
        """Build from physical inputs, generating the backbones in Python.

        ``calibration="legacy"`` (default) is the historical rule, unchanged:
        ``E`` and ``nu`` are required; ``ft`` defaults to ``0.1*fc``,
        ``Gf``/``Gc`` to the CEB-FIP correlations; ``lch_ref`` to the native
        self-derived band width. It mirrors :meth:`ASDConcrete3D.from_fc`.

        ``calibration="mc2010"`` opts into the turnkey calibration of
        :func:`._asdconcrete_laws.fib_mc2010_concrete_params` (``fc`` is the
        mean strength in the explicit ``units`` preset; ``E``, ``nu``,
        ``ft``, ``Gf``, ``Gc`` and the peak strain ``ec`` are derived, each
        overridable by keyword).

        ``regularize=True`` (default) wires ``-autoRegularization $lch_ref``
        so the crack-band softening is mesh-objective. Extra ``kwargs`` pass
        straight through to the constructor (e.g. ``interlock=True``,
        ``tens_stiff="vc"``).
        """
        if fc is None:
            raise ValueError(f"{cls.__name__}.from_fc: fc must be provided")
        if fc <= 0:
            raise ValueError(
                f"{cls.__name__}.from_fc: fc must be > 0, got {fc!r}"
            )
        for label, val in (("E", E), ("ft", ft), ("Gf", Gf), ("Gc", Gc),
                           ("lch_ref", lch_ref)):
            if val is not None and val <= 0:
                raise ValueError(
                    f"{cls.__name__}.from_fc: {label} must be > 0 if supplied, "
                    f"got {val!r}"
                )
        ec_val: float | None = kwargs.pop("ec", kwargs.pop("epsc0", None))
        if calibration == "legacy":
            if E is None or nu is None:
                raise ValueError(
                    f"{cls.__name__}.from_fc: calibration='legacy' needs E and "
                    "nu; pass calibration='mc2010' to derive them from fc"
                )
            if aggregate != "quartzite":
                raise ValueError(
                    f"{cls.__name__}.from_fc: aggregate applies only to "
                    "calibration='mc2010'"
                )
            E_val, nu_val = E, nu
            ft_val = ft if ft is not None else _laws.default_ft(fc)
            Gf_val = Gf if Gf is not None else _laws.ceb_fip_Gf(fc, units=units)
            Gc_val = Gc if Gc is not None else _laws.ceb_fip_Gc(fc, ft_val, Gf_val)
        elif calibration == "mc2010":
            params = _laws.fib_mc2010_concrete_params(
                fc, units=units, aggregate=aggregate
            )
            E_val = E if E is not None else params.E
            nu_val = nu if nu is not None else params.nu
            ft_val = ft if ft is not None else params.ft
            Gf_val = Gf if Gf is not None else params.Gf
            Gc_val = Gc if Gc is not None else params.Gc
            ec_val = ec_val if ec_val is not None else params.ec
        else:
            raise ValueError(
                f"{cls.__name__}.from_fc: calibration must be 'legacy' or "
                f"'mc2010', got {calibration!r}"
            )

        lch = lch_ref if lch_ref is not None else _laws.auto_lch_ref(
            E_val, fc, ft_val, Gf_val, Gc_val, ec=ec_val
        )
        Te, Ts, Td = _laws.make_tension(E_val, ft_val, Gf_val, lch)
        Ce, Cs, Cd = _laws.make_compression(E_val, fc, Gc_val, lch, ec=ec_val)
        return cls(
            E=E_val, nu=nu_val,
            Ce=tuple(Ce), Cs=tuple(Cs), Cd=tuple(Cd),
            Te=tuple(Te), Ts=tuple(Ts), Td=tuple(Td),
            rho=rho,
            auto_regularization=(lch if regularize else None),
            fc=fc,
            ft=ft_val,
            Gf=Gf_val,
            Gc=Gc_val,
            epsc0=ec_val,
            **kwargs,
        )

    def __post_init__(self) -> None:
        if self.E <= 0:
            raise ValueError(f"{self._type}: E must be > 0, got {self.E!r}")
        if not (0.0 <= self.nu < 0.5):
            raise ValueError(
                f"{self._type}: nu must be in [0, 0.5), got {self.nu!r}"
            )
        for side, e, s, d in (("compression", self.Ce, self.Cs, self.Cd),
                              ("tension", self.Te, self.Ts, self.Td)):
            if len(e) != len(s):
                raise ValueError(
                    f"{self._type}: {side} strain/stress lists must share "
                    f"length, got {len(e)}/{len(s)}"
                )
            if len(e) < 2:
                raise ValueError(
                    f"{self._type}: {side} backbone needs >= 2 points, "
                    f"got {len(e)}"
                )
            if d and len(d) != len(e):
                raise ValueError(
                    f"{self._type}: {side} damage list, when given, must "
                    f"match the backbone length, got {len(d)} vs {len(e)}"
                )
            for dmg in d:
                if not (0.0 <= dmg < 1.0):
                    raise ValueError(
                        f"{self._type}: {side} damage must be in [0, 1), "
                        f"got {dmg!r}"
                    )
        if not (2.0 / 3.0 <= self.Kc <= 1.0):
            raise ValueError(
                f"{self._type}: Kc must be in [2/3, 1], got {self.Kc!r}"
            )
        if self.rho < 0:
            raise ValueError(f"{self._type}: rho must be >= 0, got {self.rho!r}")
        if self.tangent not in _TANGENT_MODES:
            raise ValueError(
                f"{self._type}: tangent must be one of "
                f"{sorted(_TANGENT_MODES)}, got {self.tangent!r}"
            )
        if self.shear_retention not in _SHEAR_RETENTION:
            raise ValueError(
                f"{self._type}: shear_retention must be one of "
                f"{sorted(_SHEAR_RETENTION)}, got {self.shear_retention!r}"
            )
        if self.tens_stiff not in _TENS_STIFF:
            raise ValueError(
                f"{self._type}: tens_stiff must be one of "
                f"{sorted(_TENS_STIFF)}, got {self.tens_stiff!r}"
            )
        if self.crack_shear_law not in _CRACK_SHEAR_LAW:
            raise ValueError(
                f"{self._type}: crack_shear_law must be one of "
                f"{sorted(_CRACK_SHEAR_LAW)}, got {self.crack_shear_law!r}"
            )
        if self.crack_shear_law == "vc":
            self._check_crack_shear_vc()
        # The fork builds the crack width from crack_spacing, else lch, else
        # 1.0 length unit (LadrunoRCKernel.h); "rots" never builds it.
        fixed_crack = (
            self.interlock or self.cyclic or self.xcrack
            or self.shear_retention in ("const", "dsfm")
        ) and self.shear_retention != "rots"
        if fixed_crack and self.crack_spacing <= 0 and self.lch <= 0:
            raise ValueError(
                f"{self._type}: aggregate interlock needs a crack spacing. "
                "Pass crack_spacing (or lch) in the model's length unit; "
                "without it the fork assumes 1.0 length unit."
            )
        if (
            self.tens_stiff == "vc"
            and self.tens_stiff_c is not None
            and self.tens_stiff_c <= 0
        ):
            raise ValueError(
                f"{self._type}: tens_stiff_c must be > 0 in 'vc' mode, got "
                f"{self.tens_stiff_c!r}"
            )
        if self.beta_c is not None and self.beta_c <= 0:
            raise ValueError(
                f"{self._type}: beta_c must be > 0, got {self.beta_c!r}"
            )
        if self.cracked_nu is not None and not (0.0 <= self.cracked_nu < 0.5):
            raise ValueError(
                f"{self._type}: cracked_nu must be in [0, 0.5), got "
                f"{self.cracked_nu!r}"
            )
        if self.crack_gate is not None and self.crack_gate not in _CRACK_GATE:
            raise ValueError(
                f"{self._type}: crack_gate must be one of "
                f"{sorted(_CRACK_GATE)} or None, got {self.crack_gate!r}"
            )
        if self.implex_control is not None and len(self.implex_control) != 2:
            raise ValueError(
                f"{self._type}: implex_control must be (err_tol, "
                f"time_red_lim), got {self.implex_control!r}"
            )
        if self.auto_regularization is not None and self.auto_regularization <= 0:
            raise ValueError(
                f"{self._type}: auto_regularization (lch_ref) must be > 0, "
                f"got {self.auto_regularization!r}"
            )
        if self.epsc0 is not None and self.epsc0 <= 0:
            raise ValueError(f"{self._type}: epsc0 must be > 0, got {self.epsc0!r}")

    def _check_crack_shear_vc(self) -> None:
        """Raise for what the fork's parser refuses with ``-crackShearLaw vc``.

        The ranges catch a model in other units, where the law would be wrong
        without a sign of it.
        """
        legacy = [name for name, is_set in (
            ("cyclic", self.cyclic),
            ("xcrack", self.xcrack),
            ("deg_kappa", self.deg_kappa != 0.5),
            ("deg_slip_ref", self.deg_slip_ref != 0.01),
            ("deg_min", self.deg_min != 0.1),
            ("shear_retention", self.shear_retention != "mcft"),
            ("shear_ret_factor", self.shear_ret_factor != 0.4),
        ) if is_set]
        fc = max(abs(s) for s in self.Cs)
        fc_parsed = max(_rc_parsed_stress(self.E, self.Ce, self.Cs, self.Cd))
        ts = _rc_parsed_stress(self.E, self.Te, self.Ts, self.Td)
        why: str | None = None
        if self._type != "LadrunoRCConcrete":
            why = "is an option of LadrunoRCConcrete only"
        elif legacy:
            why = f"cannot be combined with {', '.join(legacy)}"
        elif self.implex:
            why = "is not available with implex"
        elif self.crack_gate == "strain":
            why = "needs crack_gate='damage' (what None gives with it)"
        elif not (10.0 <= self.crack_spacing <= 5000.0):
            why = (
                "needs crack_spacing, the average crack spacing, in mm, 10 to "
                f"5000 (got {self.crack_spacing!r})"
            )
        elif not (2.0 <= self.agg <= 80.0):
            why = (
                "needs agg, the largest aggregate size, in mm, 2 to 80 (got "
                f"{self.agg!r})"
            )
        elif not (5000.0 <= self.E <= 80000.0):
            why = f"needs E in MPa, 5000 to 80000 (got {self.E!r})"
        elif not (5.0 <= fc <= 120.0 and 5.0 <= fc_parsed <= 120.0):
            why = (
                "needs a compressive strength in MPa, 5 to 120 (the "
                f"compression backbone peaks at {fc!r}, and at {fc_parsed!r} "
                "once its first segment is put on E)"
            )
        elif not ts[-1] < 0.999 * max(ts):
            why = (
                "needs a tension backbone that softens (once its first "
                "segment is put on E)"
            )
        if why is not None:
            raise ValueError(f"{self._type}: crack_shear_law='vc' {why}.")

    @property
    def ec(self) -> float | None:
        """Alias for epsc0."""
        return self.epsc0

    def l_max(self) -> tuple[float, float]:
        r"""Element sizes ``(l_max_t, l_max_c)`` above which regularization floors.

        The backbones are tabulated, so there is no closed-form softening
        law: the ceiling is read off the tables exactly as the fork's
        ``ladruno_rc_kernel::regularize`` sees them
        (:func:`._asdconcrete_laws.rc_regularization_lch_max`). Above it
        the fork clamps the rescaled energy to its snap-back floor and the
        response is no longer mesh-objective. Needs
        ``auto_regularization`` (without it the tables are never rescaled).
        The emit-time sweep (``sweep_asdconcrete_element_size``) warns when
        an element exceeds ``min(l_max_t, l_max_c)``.
        """
        if self.auto_regularization is None:
            raise ValueError(
                f"{self._type}: l_max needs auto_regularization (lch_ref); "
                "without -autoRegularization the backbones are not rescaled "
                "by element size"
            )
        lref = self.auto_regularization
        l_max_t = _laws.rc_regularization_lch_max(
            self.Te, self.Ts, self.Td, self.E, lref)
        l_max_c = _laws.rc_regularization_lch_max(
            self.Ce, self.Cs, self.Cd, self.E, lref)
        return (l_max_t, l_max_c)

    def check_element_size(self, h_max: float, *, pg: str | None = None) -> None:
        """Raise ValueError if h_max exceeds min(l_max_t, l_max_c)."""
        if h_max <= 0:
            raise ValueError(f"{self._type}: h_max must be > 0, got {h_max!r}")
        l_max_t, l_max_c = self.l_max()
        l_ceil = min(l_max_t, l_max_c)
        if h_max > l_ceil:
            where = f" (PG {pg!r})" if pg is not None else ""
            raise ValueError(
                f"{self._type}: element size h_max={h_max:g} exceeds "
                f"snap-back ceiling min(l_max_t, l_max_c)={l_ceil:g}{where} "
                f"(l_max_t={l_max_t:g}, l_max_c={l_max_c:g}, ratio={h_max / l_ceil:.3f})."
            )

    def _emit(self, emitter: Emitter, tag: int) -> None:
        args: list[float | int | str] = [self.E, self.nu]
        args += ["-Ce", *self.Ce, "-Cs", *self.Cs]
        if self.Cd:
            args += ["-Cd", *self.Cd]
        args += ["-Te", *self.Te, "-Ts", *self.Ts]
        if self.Td:
            args += ["-Td", *self.Td]
        if self.Kc != 2.0 / 3.0:
            args += ["-Kc", self.Kc]
        if self.beta:
            args.append("-beta")
        if self.beta_floor != 0.1:
            args += ["-betaFloor", self.beta_floor]
        if self.lubliner_reduced:
            args.append("-lublinerReduced")
        if self.rho:
            args += ["-rho", self.rho]
        tan_flag = _TANGENT_MODES[self.tangent]
        if tan_flag is not None:
            args.append(tan_flag)
        if self.interlock:
            args.append("-interlock")
        if self.cyclic:
            args.append("-cyclic")
        # The fork refuses "vc" without -agg, also at its own default value.
        if self.agg != 16.0 or self.crack_shear_law == "vc":
            args += ["-agg", self.agg]
        if self.crack_strain:
            args += ["-crackStrain", self.crack_strain]
        if self.crack_spacing:
            args += ["-crackSpacing", self.crack_spacing]
        if self.lch:
            args += ["-lch", self.lch]
        if self.beta_sr_min != 0.01:
            args += ["-betaSrMin", self.beta_sr_min]
        if self.xcrack:
            args.append("-xcrack")
        if self.deg_kappa != 0.5:
            args += ["-degKappa", self.deg_kappa]
        if self.deg_slip_ref != 0.01:
            args += ["-degSlipRef", self.deg_slip_ref]
        if self.deg_min != 0.1:
            args += ["-degMin", self.deg_min]
        if self.implex:
            args.append("-implex")
        if self.implex_alpha != 1.0:
            args += ["-implexAlpha", self.implex_alpha]
        if self.implex_control is not None:
            args += ["-implexControl", *self.implex_control]
        if self.shear_retention != "mcft":
            args += ["-shearRetention", self.shear_retention]
        if self.shear_ret_factor != 0.4:
            args += ["-shearRetFactor", self.shear_ret_factor]
        if self.tens_stiff != "off":
            args += ["-tensStiff", self.tens_stiff]
        if self.tens_stiff_c is not None:
            args += ["-tensStiffC", self.tens_stiff_c]
        if self.tens_stiff_alpha != 1.0:
            args += ["-tensStiffAlpha", self.tens_stiff_alpha]
        if self.beta_c is not None:
            args += ["-betaC", self.beta_c]
        if self.cracked_nu is not None:
            args += ["-crackedNu", self.cracked_nu]
        if self.crack_gate is not None:
            args += ["-crackGate", self.crack_gate]
        if self.crack_shear_law != "legacy":
            args += ["-crackShearLaw", self.crack_shear_law]
        if self.auto_regularization is not None:
            args += ["-autoRegularization", self.auto_regularization]
        emitter.nDMaterial(self._type, tag, *args)

    def dependencies(self) -> tuple[Primitive, ...]:
        return ()


@dataclass(frozen=True, kw_only=True, slots=True)
class LadrunoRCConcrete(_LadrunoRC):
    r"""``nDMaterial LadrunoRCConcrete`` — RC plastic-damage + MCFT (Ladruno fork).

    OpenSees command (Ladruno fork, ``ND_TAG`` **LadrunoRCConcrete**)::

        nDMaterial LadrunoRCConcrete tag E nu \
            -Ce {..} -Cs {..} [-Cd {..}] -Te {..} -Ts {..} [-Td {..}] \
            [-Kc Kc] [-beta] [-betaFloor f] [-lublinerReduced] [-rho rho] \
            [-secant | -numericalTangent | -dualTangent] \
            [interlock/MCFT flags...] [-tensStiff vc|cm ...] \
            [-betaC C] [-crackedNu nu] [-crackGate strain|damage] \
            [-crackShearLaw vc] [-autoRegularization lch_ref]

    A small-strain solid-concrete plastic-damage material with MCFT-style
    compression softening and (optionally) aggregate-interlock crack-shear
    retention and tension stiffening — the workhorse for cracked RC walls
    and shells. Prefer the :meth:`from_fc` constructor for the everyday
    physical-input path. See :class:`_LadrunoRC` for the full parameter set.

    .. note::
       Fork-only. Emission works on any build; errors at ``ops.run()`` on
       stock ``openseespy``.
    """

    _type: ClassVar[str] = "LadrunoRCConcrete"


@dataclass(frozen=True, kw_only=True, slots=True)
class LadrunoRCFiniteStrain(_LadrunoRC):
    r"""``nDMaterial LadrunoRCFiniteStrain`` — finite-strain RC plastic-damage.

    OpenSees command (Ladruno fork)::

        nDMaterial LadrunoRCFiniteStrain tag E nu -Ce {..} -Cs {..} ...

    The Hencky (logarithmic) finite-strain view of :class:`LadrunoRCConcrete`
    — identical plastic-damage + MCFT law, evaluated at large rotation /
    large strain. A ``FiniteStrainNDMaterial`` (driven by ``setTrialF``); the
    consumer is ``LadrunoBrick ... -geom finite``. Same command grammar as
    :class:`LadrunoRCConcrete` (see :class:`_LadrunoRC`).

    .. note::
       Fork-only. Emission works on any build; errors at ``ops.run()`` on
       stock ``openseespy``.
    """

    is_finite_strain: ClassVar[bool] = True
    _type: ClassVar[str] = "LadrunoRCFiniteStrain"


# ---------------------------------------------------------------------------
# LadrunoCohesiveHingeBiaxial — coupled Mz-My cohesive hinge surface (fork)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True, slots=True)
class LadrunoCohesiveHingeBiaxial(NDMaterial):
    r"""``nDMaterial LadrunoCohesiveHingeBiaxial`` — coupled biaxial cohesive hinge.

    OpenSees command (Ladruno fork, ``ND_TAG`` **33004**)::

        nDMaterial LadrunoCohesiveHingeBiaxial tag Mcz Gfz Mcy Gfy \
            [-exp | -linear] [-penaltyRatio r] [-bk eta] \
            [-pm P0 [alpha]] [-pmBal P0c P0t Pbal Mbal_ratio] [-implex]

    The coupled strong-axis/weak-axis (Mz–My) cohesive interaction surface
    that drives the biaxial embedded hinge of
    ``LadrunoDispBeamColumn -hingeBiaxial*``. Each axis carries its own
    cohesive moment ``Mc`` and fracture energy ``Gf``; the mixed-mode
    fracture energy follows the Benzeggagh-Kenane law
    ``Gf_mix = Gfz + (Gfy - Gfz)·wy^eta``.

    .. note::
       Fork-only. Emission produces a deck line on any build; the material
       is unavailable on stock ``openseespy`` and bites only at
       ``ops.run()``. Despite being an ``nDMaterial`` it is a hinge-interaction
       law, not a continuum constitutive model — its sole consumer is the
       biaxial ``LadrunoDispBeamColumn`` hinge.

    Parameters
    ----------
    Mcz, Mcy
        Strong-axis (Mz) and weak-axis (My) cohesive moment capacities
        (both > 0).
    Gfz, Gfy
        Strong-/weak-axis fracture energies per hinge (both > 0).
    softening
        Softening envelope shape: ``"exponential"`` (default, ``-exp``) or
        ``"linear"`` (``-linear``).
    penalty_ratio
        Multiplier on the per-axis snapback-floor penalty
        (``-penaltyRatio``; default 1000, must be > 0).
    bk_eta
        Benzeggagh-Kenane mode-mix exponent (``-bk``; default 1.0, must be
        > 0).
    pm
        Optional symmetric parabolic axial-moment interaction ``P0`` or
        ``(P0, alpha)`` (``-pm P0 [alpha]``, ``P0 > 0``). Mutually exclusive
        with ``pm_bal``.
    pm_bal
        Optional asymmetric RC balanced-point axial-moment interaction
        4-tuple ``(P0c, P0t, Pbal, Mbal_ratio)`` (``-pmBal P0c P0t Pbal
        Mbal_ratio``, with ``P0c > 0``, ``P0t > 0``, ``0 < Pbal < P0c``, and
        ``Mbal_ratio >= 1.0``). Mutually exclusive with ``pm``.
    implex
        If ``True``, append ``-implex`` for IMPLEX integration.
    """

    _SOFTENING: ClassVar[frozenset[str]] = frozenset({"exponential", "linear"})

    Mcz: float
    Gfz: float
    Mcy: float
    Gfy: float
    softening: str = "exponential"
    penalty_ratio: float = 1000.0
    bk_eta: float = 1.0
    pm: float | tuple[float, float] | None = None
    pm_bal: tuple[float, float, float, float] | None = None
    implex: bool = False

    def __post_init__(self) -> None:
        for label, val in (("Mcz", self.Mcz), ("Gfz", self.Gfz),
                           ("Mcy", self.Mcy), ("Gfy", self.Gfy)):
            if val <= 0:
                raise ValueError(
                    f"LadrunoCohesiveHingeBiaxial: {label} must be > 0, got "
                    f"{val!r}"
                )
        if self.softening not in self._SOFTENING:
            raise ValueError(
                "LadrunoCohesiveHingeBiaxial: softening must be one of "
                f"{sorted(self._SOFTENING)}, got {self.softening!r}"
            )
        if self.penalty_ratio <= 0:
            raise ValueError(
                "LadrunoCohesiveHingeBiaxial: penalty_ratio must be > 0, got "
                f"{self.penalty_ratio!r}"
            )
        if self.bk_eta <= 0:
            raise ValueError(
                "LadrunoCohesiveHingeBiaxial: bk_eta must be > 0, got "
                f"{self.bk_eta!r}"
            )
        if self.pm is not None:
            if isinstance(self.pm, tuple):
                if len(self.pm) != 2:
                    raise ValueError(
                        "LadrunoCohesiveHingeBiaxial: pm tuple must have length 2 "
                        f"(P0, alpha), got {self.pm!r}"
                    )
                p0, alpha = self.pm
                if isinstance(p0, bool) or not (p0 > 0) or p0 == float("inf"):
                    raise ValueError(
                        "LadrunoCohesiveHingeBiaxial: pm P0 must be finite and > 0, "
                        f"got {p0!r}"
                    )
                if (
                    isinstance(alpha, bool)
                    or not (alpha == alpha)
                    or alpha in (float("inf"), float("-inf"))
                ):
                    raise ValueError(
                        "LadrunoCohesiveHingeBiaxial: pm alpha must be finite, "
                        f"got {alpha!r}"
                    )
            else:
                if (
                    isinstance(self.pm, bool)
                    or not (self.pm > 0)
                    or self.pm == float("inf")
                ):
                    raise ValueError(
                        "LadrunoCohesiveHingeBiaxial: pm P0 must be finite and > 0, "
                        f"got {self.pm!r}"
                    )
        if self.pm_bal is not None:
            if self.pm is not None:
                raise ValueError(
                    "LadrunoCohesiveHingeBiaxial: pm and pm_bal are mutually "
                    "exclusive."
                )
            if not isinstance(self.pm_bal, tuple) or len(self.pm_bal) != 4:
                raise ValueError(
                    "LadrunoCohesiveHingeBiaxial: pm_bal must be a 4-tuple "
                    f"(P0c, P0t, Pbal, Mbal_ratio), got {self.pm_bal!r}"
                )
            for val in self.pm_bal:
                if (
                    isinstance(val, bool)
                    or not isinstance(val, (int, float))
                    or not (val == val)
                    or val in (float("inf"), float("-inf"))
                ):
                    raise ValueError(
                        "LadrunoCohesiveHingeBiaxial: pm_bal values must be "
                        f"finite numbers, got {self.pm_bal!r}"
                    )
            p0c, p0t, pbal, mbal_ratio = self.pm_bal
            if not (p0c > 0):
                raise ValueError(
                    "LadrunoCohesiveHingeBiaxial: pm_bal P0c must be > 0, "
                    f"got {p0c!r}"
                )
            if not (p0t > 0):
                raise ValueError(
                    "LadrunoCohesiveHingeBiaxial: pm_bal P0t must be > 0, "
                    f"got {p0t!r}"
                )
            if not (0.0 < pbal < p0c):
                raise ValueError(
                    "LadrunoCohesiveHingeBiaxial: pm_bal Pbal must satisfy "
                    f"0 < Pbal < P0c, got Pbal={pbal!r}, P0c={p0c!r}"
                )
            if not (mbal_ratio >= 1.0):
                raise ValueError(
                    "LadrunoCohesiveHingeBiaxial: pm_bal Mbal_ratio must be "
                    f">= 1.0, got {mbal_ratio!r}"
                )

    def _emit(self, emitter: Emitter, tag: int) -> None:
        args: list[float | str] = [self.Mcz, self.Gfz, self.Mcy, self.Gfy]
        if self.softening == "linear":
            args.append("-linear")
        if self.penalty_ratio != 1000.0:
            args += ["-penaltyRatio", self.penalty_ratio]
        if self.bk_eta != 1.0:
            args += ["-bk", self.bk_eta]
        if self.pm is not None:
            if isinstance(self.pm, tuple):
                args += ["-pm", float(self.pm[0]), float(self.pm[1])]
            else:
                args += ["-pm", float(self.pm)]
        if self.pm_bal is not None:
            args += [
                "-pmBal",
                float(self.pm_bal[0]),
                float(self.pm_bal[1]),
                float(self.pm_bal[2]),
                float(self.pm_bal[3]),
            ]
        if self.implex:
            args.append("-implex")
        emitter.nDMaterial("LadrunoCohesiveHingeBiaxial", tag, *args)

    def dependencies(self) -> tuple[Primitive, ...]:
        return ()
