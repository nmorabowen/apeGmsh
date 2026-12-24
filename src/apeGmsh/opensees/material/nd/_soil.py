"""``DruckerPrager`` and the SANISAND family (re-exported by ``material.nd``)."""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Literal

from ..._internal.types import NDMaterial, Primitive
from ...emitter.base import Emitter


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
