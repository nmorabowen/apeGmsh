"""
Analysis-chain namespaces — backed by Phase 3C.

Holds the seven analysis-component family namespaces in one module
because Phase 3C ships them as a single slice (one agent owns all
seven; they share patterns and the volume per file is small).

Each namespace mirrors a section of the OpenSees analysis-chain
command surface:

* ``_ConstraintsNS``  — ``ops.constraints.<Type>(...)``
* ``_NumbererNS``     — ``ops.numberer.<Type>()``
* ``_SystemNS``       — ``ops.system.<Type>()``
* ``_TestNS``         — ``ops.test.<Type>(...)``
* ``_AlgorithmNS``    — ``ops.algorithm.<Type>(...)``
* ``_IntegratorNS``   — ``ops.integrator.<Type>(...)``
* ``_AnalysisNS``     — ``ops.analysis.<Type>()``

Each method registers its primitive with the bridge via
``self._bridge._register(Cls(...))``.
"""
from __future__ import annotations

from typing import Literal, Sequence

from ...analysis.algorithm import (
    BFGS,
    Broyden,
    KrylovNewton,
    LineSearchType,
    ModifiedNewton,
    ModifiedNewtonTangent,
    Newton,
    NewtonLineSearch,
    NewtonRaphsonTangent,
    NewtonTangent,
)
from ...analysis.algorithm import Linear as AlgorithmLinear
from ...analysis.analysis import Static, Transient, VariableTransient
from ...analysis.constraint_handler import (
    Auto as ConstraintsAuto,
)
from ...analysis.constraint_handler import (
    Lagrange,
    LadrunoContact,
    LadrunoProjection,
    Penalty,
    Transformation,
)
from ...analysis.constraint_handler import Plain as ConstraintsPlain
from ...analysis.integrator import (
    ArcLength,
    CentralDifference,
    CentralDifferenceLadruno,
    CentralDifferenceSMS,
    DampingMode,
    DisplacementControl,
    ExplicitBathe,
    ExplicitBatheLNVD,
    ExplicitBatheLNVDSMS,
    ExplicitBatheSMS,
    ExplicitDifference,
    HHT,
    LadrunoArcLength,
    LadrunoDynamicRelaxation,
    LadrunoGeneralizedAlpha,
    LadrunoHHT,
    LadrunoIndirectControl,
    LadrunoLoadControl,
    LoadControl,
    Lump,
    MassMode,
    Newmark,
    SMSLump,
)
from ...analysis.numberer import AMD, RCM, LadrunoParallelRCM, ParallelPlain, ParallelRCM
from ...analysis.numberer import Plain as NumbererPlain
from ...analysis.system import (
    BandGeneral,
    BandSPD,
    Diagonal,
    FullGeneral,
    MPIDiagonal,
    Mumps,
    ParallelProfileSPD,
    Pardiso,
    ProfileSPD,
    SparseGeneral,
    SparseSYM,
    SProfileSPD,
    UmfPack,
)
from ...analysis.test import (
    EnergyIncr,
    FixedNumIter,
    LadrunoStabilizedUnbalance,
    NormDispAndUnbalance,
    NormDispIncr,
    NormUnbalance,
    RelativeNormDispIncr,
)
from ...stage._chain import StageChain
from ..types import (
    Analysis,
    ConstraintHandler,
    ConvergenceTest,
    LinearSystem,
    Numberer,
    SolutionAlgorithm,
)
from ._base import _BridgeNamespace


__all__ = [
    "_ConstraintsNS",
    "_NumbererNS",
    "_SystemNS",
    "_TestNS",
    "_AlgorithmNS",
    "_IntegratorNS",
    "_AnalysisNS",
]


# ---------------------------------------------------------------------------
# _ConstraintsNS — ops.constraints.<Type>(...)
# ---------------------------------------------------------------------------

class _ConstraintsNS(_BridgeNamespace):
    """``ops.constraints.<Type>(...)`` — Phase 3C typed methods."""

    def Plain(self) -> ConstraintsPlain:
        """``constraints Plain`` — direct application (homogeneous SPs)."""
        return self._bridge._register(ConstraintsPlain())

    def Penalty(self, *, alpha_sp: float, alpha_mp: float) -> Penalty:
        """``constraints Penalty alphaSP alphaMP`` — penalty method."""
        return self._bridge._register(
            Penalty(alpha_sp=alpha_sp, alpha_mp=alpha_mp)
        )

    def Transformation(self) -> Transformation:
        """``constraints Transformation`` — exact transformation method."""
        return self._bridge._register(Transformation())

    def Lagrange(
        self,
        *,
        alpha_sp: float | None = None,
        alpha_mp: float | None = None,
    ) -> Lagrange:
        """``constraints Lagrange [alphaSP alphaMP]`` — Lagrange multipliers.

        Both alphas are optional; supply both or neither.
        """
        return self._bridge._register(
            Lagrange(alpha_sp=alpha_sp, alpha_mp=alpha_mp)
        )

    def Auto(
        self,
        *,
        verbose: bool = False,
        auto_penalty: bool = True,
        auto_penalty_oom: float = 3.0,
        user_penalty: float = 0.0,
    ) -> ConstraintsAuto:
        """``constraints Auto <-verbose> <-autoPenalty $oom> <-userPenalty $val>``.

        Auto-selecting handler (Petracca, 2024): Transformation for SP,
        PenaltyMP for MP, with the penalty value picked from the local
        stiffness scale by default.
        """
        return self._bridge._register(
            ConstraintsAuto(
                verbose=verbose,
                auto_penalty=auto_penalty,
                auto_penalty_oom=auto_penalty_oom,
                user_penalty=user_penalty,
            )
        )

    def LadrunoProjection(
        self,
        *,
        verbose: bool = False,
        project_ics: bool = False,
        ic_tol: float | None = None,
    ) -> LadrunoProjection:
        """``constraints LadrunoProjection`` — momentum-conserving explicit
        constraint projection (**Ladruno fork**, ADR-30).

        The Δt-neutral, exact enforcement for explicit transient analysis
        with constraints — including ``enforce='equation'`` ties (ADR
        0068). A stock OpenSees build fails loud at this command.
        """
        return self._bridge._register(
            LadrunoProjection(
                verbose=verbose,
                project_ics=project_ics,
                ic_tol=ic_tol,
            )
        )

    def LadrunoContact(self) -> LadrunoContact:
        """``constraints LadrunoContact`` — penalty-contact handler (**Ladruno fork**).

        A Plain-style handler that also activates the fork's penalty contact
        FE adapters. Takes no parameters (contact surfaces/penalty/friction
        are defined separately). A stock OpenSees build fails loud here.
        """
        return self._bridge._register(LadrunoContact())


# ---------------------------------------------------------------------------
# _NumbererNS — ops.numberer.<Type>()
# ---------------------------------------------------------------------------

class _NumbererNS(_BridgeNamespace):
    """``ops.numberer.<Type>()`` — Phase 3C typed methods."""

    def Plain(self) -> NumbererPlain:
        """``numberer Plain`` — number DOFs in node-add order."""
        return self._bridge._register(NumbererPlain())

    def RCM(self) -> RCM:
        """``numberer RCM`` — reverse Cuthill-McKee bandwidth reduction."""
        return self._bridge._register(RCM())

    def AMD(self) -> AMD:
        """``numberer AMD`` — approximate minimum degree reduction."""
        return self._bridge._register(AMD())

    def ParallelPlain(self) -> ParallelPlain:
        """``numberer ParallelPlain`` — parallel plain numbering.

        Only available in OpenSees builds with ``_PARALLEL_INTERPRETERS``
        (e.g. ``OpenSeesMP``). Emit-only against serial ``OpenSees.exe``
        will error at runtime.
        """
        return self._bridge._register(ParallelPlain())

    def ParallelRCM(self) -> ParallelRCM:
        """``numberer ParallelRCM`` — parallel reverse Cuthill-McKee.

        Only available in OpenSees builds with ``_PARALLEL_INTERPRETERS``
        (e.g. ``OpenSeesMP``). Emit-only against serial ``OpenSees.exe``
        will error at runtime.
        """
        return self._bridge._register(ParallelRCM())

    def LadrunoParallelRCM(self) -> LadrunoParallelRCM:
        """``numberer LadrunoParallelRCM`` — parallel RCM, O(V) merge (**Ladruno fork**).

        Fork-only (ADR-74): drop-in replacement for ``ParallelRCM`` whose
        first-step numbering setup stays near-linear at large node counts
        instead of the stock numberer's O(V²) degradation. Emit-only
        against a stock build or a serial ``OpenSees.exe`` will error at
        runtime.
        """
        return self._bridge._register(LadrunoParallelRCM())


# ---------------------------------------------------------------------------
# _SystemNS — ops.system.<Type>()
# ---------------------------------------------------------------------------

class _SystemNS(_BridgeNamespace):
    """``ops.system.<Type>()`` — Phase 3C typed methods."""

    def BandGeneral(self) -> BandGeneral:
        """``system BandGeneral`` — banded general (non-symmetric)."""
        return self._bridge._register(BandGeneral())

    def BandSPD(self) -> BandSPD:
        """``system BandSPD`` — banded symmetric-positive-definite."""
        return self._bridge._register(BandSPD())

    def ProfileSPD(self) -> ProfileSPD:
        """``system ProfileSPD`` — skyline symmetric-positive-definite."""
        return self._bridge._register(ProfileSPD())

    def UmfPack(self) -> UmfPack:
        """``system UmfPack`` — direct sparse LU (UMFPACK)."""
        return self._bridge._register(UmfPack())

    def Pardiso(
        self,
        *,
        matrix_type: str = "unsymmetric",
        krylov: int | None = None,
        stats: bool = False,
    ) -> Pardiso:
        """``system Pardiso <-matrixType n> <-krylov L> <-stats>`` —
        threaded sparse LU (Intel MKL PARDISO).

        The desktop counterpart of :meth:`Mumps` and a drop-in for
        :meth:`UmfPack` (same unsymmetric storage). On solve-bound 3-D
        solid models the win **compounds with size** — 1.61× / 2.15× /
        3.40× UmfPack at 11.5k / 26k / 51k DOF on four threads — and it
        solves models UmfPack cannot: UmfPack ran out of memory at 86,490
        DOF where PARDISO finished in 30.4 s (fork ADR-75 P1c). Thread
        count comes from ``MKL_NUM_THREADS`` / ``OMP_NUM_THREADS`` in the
        environment, set before the process starts — it is not a
        parameter here.

        ``matrix_type="symmetric"`` switches to upper-triangle
        half-storage — **1.96× UmfPack and 42% less peak memory** (fork
        ADR-75 P1d) — but it reads only half of each element matrix, so
        it silently solves the wrong system on an unsymmetric tangent
        (contact, non-associated flow, follower loads, ``LadrunoUP``,
        concrete plastic-damage). Default stays ``"unsymmetric"`` on
        purpose. ``stats=True`` dumps factor nnz and peak memory.

        ``krylov=L`` reuses the previous factorization as a CGS
        preconditioner (stop at ``10**-L``; the fork's recipe recommends
        ``6``) — a further **1.51× at 51k DOF**, but only under full
        Newton on a solve-bound model, and not with
        ``matrix_type="symmetric"``. Keep it off when the deliverable is
        a post-peak path: the inexact solve can pick a different
        equilibrium branch past a limit point (fork ADR-75 P1e).

        Requires a **Ladruno fork build with Intel MKL** (serial targets
        only, fork ADR-75 P1/P1d). Emission works on any build; running
        does not. Use :meth:`Mumps` under ``OpenSeesMP``.
        """
        return self._bridge._register(
            Pardiso(matrix_type=matrix_type, krylov=krylov, stats=stats)
        )

    def Mumps(
        self,
        *,
        icntl14: int | None = None,
        icntl7: int | None = None,
        matrix_type: str = "unsymmetric",
        blr: float | None = None,
        icntl35: int | None = None,
        cntl7: float | None = None,
        comm_split: int | None = None,
        stats: bool = False,
    ) -> Mumps:
        """``system Mumps <options>`` — MUMPS multifrontal sparse solver.

        All optional; with no arguments this emits the bare ``system
        Mumps`` exactly as before.

        ``icntl14`` grows MUMPS's working space by N% over its estimate
        (fork default 20) — the knob to raise on a workspace/OOM failure.
        ``icntl7`` picks the sequential ordering (7 auto, 5 METIS, 4 PORD,
        2 AMF, 0 AMD). ``matrix_type`` mirrors :meth:`Pardiso` —
        ``"unsymmetric"`` (default) / ``"spd"`` / ``"symmetric"``; the
        symmetric modes read only half of each element matrix and are
        wrong on an unsymmetric tangent. ``blr`` turns on Block Low-Rank
        compression (fork ADR-75 P2) — **approximate**, so keep it off on
        byte-identical lanes, and note the fork measured it a win on no
        axis at ~32k DOF (#626); ``icntl35``/``cntl7`` are the raw
        equivalents. ``comm_split`` runs the factor/solve on an MPI
        sub-communicator — **every** rank must pass a colour or the run
        deadlocks. ``stats=True`` dumps per-rank factor memory
        (``INFOG``/``RINFOG``), which is how you check whether any of it
        helped.
        """
        return self._bridge._register(
            Mumps(
                icntl14=icntl14,
                icntl7=icntl7,
                matrix_type=matrix_type,
                blr=blr,
                icntl35=icntl35,
                cntl7=cntl7,
                comm_split=comm_split,
                stats=stats,
            )
        )

    def SparseGeneral(self) -> SparseGeneral:
        """``system SparseGeneral`` — generic sparse general."""
        return self._bridge._register(SparseGeneral())

    def FullGeneral(self) -> FullGeneral:
        """``system FullGeneral`` — dense general (small systems only)."""
        return self._bridge._register(FullGeneral())

    def SProfileSPD(self) -> SProfileSPD:
        """``system SProfileSPD`` — single-precision skyline SPD."""
        return self._bridge._register(SProfileSPD())

    def SparseSYM(self) -> SparseSYM:
        """``system SparseSYM`` — symmetric sparse direct solver."""
        return self._bridge._register(SparseSYM())

    def Diagonal(self) -> Diagonal:
        """``system Diagonal`` — direct diagonal solver.

        The system for explicit time integration (``CentralDifference``
        / Ladruno ``ExplicitBathe`` family) — inverts a lumped diagonal
        mass element-wise. Not valid for static / implicit analysis.
        """
        return self._bridge._register(Diagonal())

    def MPIDiagonal(self) -> MPIDiagonal:
        """``system MPIDiagonal`` — distributed diagonal solver.

        Parallel counterpart of :meth:`Diagonal`. Only available in
        OpenSees builds with ``_PARALLEL_INTERPRETERS`` (e.g.
        ``OpenSeesMP``); a serial build falls back to the plain diagonal.
        """
        return self._bridge._register(MPIDiagonal())

    def ParallelProfileSPD(self) -> ParallelProfileSPD:
        """``system ParallelProfileSPD`` — distributed skyline SPD.

        Only available in OpenSees builds with ``_PARALLEL_INTERPRETERS``
        (e.g. ``OpenSeesMP``). Emit-only against serial ``OpenSees.exe``
        will error at runtime.
        """
        return self._bridge._register(ParallelProfileSPD())


# ---------------------------------------------------------------------------
# _TestNS — ops.test.<Type>(...)
# ---------------------------------------------------------------------------

class _TestNS(_BridgeNamespace):
    """``ops.test.<Type>(...)`` — Phase 3C typed methods."""

    def NormDispIncr(
        self,
        *,
        tol: float,
        max_iter: int,
        print_flag: int = 0,
        norm_type: int = 2,
    ) -> NormDispIncr:
        """``test NormDispIncr tol maxIter [pFlag normType]``."""
        return self._bridge._register(
            NormDispIncr(
                tol=tol,
                max_iter=max_iter,
                print_flag=print_flag,
                norm_type=norm_type,
            )
        )

    def NormUnbalance(
        self,
        *,
        tol: float,
        max_iter: int,
        print_flag: int = 0,
        norm_type: int = 2,
    ) -> NormUnbalance:
        """``test NormUnbalance tol maxIter [pFlag normType]``."""
        return self._bridge._register(
            NormUnbalance(
                tol=tol,
                max_iter=max_iter,
                print_flag=print_flag,
                norm_type=norm_type,
            )
        )

    def EnergyIncr(
        self,
        *,
        tol: float,
        max_iter: int,
        print_flag: int = 0,
        norm_type: int = 2,
    ) -> EnergyIncr:
        """``test EnergyIncr tol maxIter [pFlag normType]``."""
        return self._bridge._register(
            EnergyIncr(
                tol=tol,
                max_iter=max_iter,
                print_flag=print_flag,
                norm_type=norm_type,
            )
        )

    def FixedNumIter(
        self,
        *,
        max_iter: int,
        print_flag: int = 0,
        norm_type: int = 2,
    ) -> FixedNumIter:
        """``test FixedNumIter maxIter [pFlag normType]``."""
        return self._bridge._register(
            FixedNumIter(
                max_iter=max_iter,
                print_flag=print_flag,
                norm_type=norm_type,
            )
        )

    def RelativeNormDispIncr(
        self,
        *,
        tol: float,
        max_iter: int,
        print_flag: int = 0,
        norm_type: int = 2,
    ) -> RelativeNormDispIncr:
        """``test RelativeNormDispIncr tol maxIter [pFlag normType]``."""
        return self._bridge._register(
            RelativeNormDispIncr(
                tol=tol,
                max_iter=max_iter,
                print_flag=print_flag,
                norm_type=norm_type,
            )
        )

    def NormDispAndUnbalance(
        self,
        *,
        tol_disp: float,
        tol_unbalance: float,
        max_iter: int,
        print_flag: int = 0,
        norm_type: int = 2,
    ) -> NormDispAndUnbalance:
        """``test NormDispAndUnbalance tolDisp tolUnbalance maxIter [pFlag normType]``.

        Converges only when both the displacement increment and the
        residual are below their tolerances. ``norm_type`` must stay 2:
        OpenSeesPy ignores it for this test.
        """
        return self._bridge._register(
            NormDispAndUnbalance(
                tol_disp=tol_disp,
                tol_unbalance=tol_unbalance,
                max_iter=max_iter,
                print_flag=print_flag,
                norm_type=norm_type,
            )
        )

    def LadrunoStabilizedUnbalance(
        self,
        *,
        tol: float,
        max_iter: int,
        print_flag: int = 0,
        norm_type: int = 2,
    ) -> LadrunoStabilizedUnbalance:
        """``test LadrunoStabilizedUnbalance tol maxIter [pFlag normType]`` (**Ladruno fork**).

        The fork's residual-unbalance test; norms the true static residual
        under a stabilizing ``LadrunoArcLength -stabilize`` (else falls back
        to ``||B||`` like :meth:`NormUnbalance`). A stock build fails here.
        """
        return self._bridge._register(
            LadrunoStabilizedUnbalance(
                tol=tol,
                max_iter=max_iter,
                print_flag=print_flag,
                norm_type=norm_type,
            )
        )


# ---------------------------------------------------------------------------
# _AlgorithmNS — ops.algorithm.<Type>(...)
# ---------------------------------------------------------------------------

class _AlgorithmNS(_BridgeNamespace):
    """``ops.algorithm.<Type>(...)`` — Phase 3C typed methods."""

    def Linear(
        self,
        *,
        tangent: NewtonTangent = "tangent",
        factor_once: bool = False,
    ) -> AlgorithmLinear:
        """``algorithm Linear [-secant | -initial] [-factorOnce]``.

        One solve per step (no iteration). ``factor_once=True`` re-uses the
        first tangent factorization across the analysis (a large speedup for
        linear-elastic transient runs); it combines freely with ``tangent``.
        """
        return self._bridge._register(
            AlgorithmLinear(tangent=tangent, factor_once=factor_once)
        )

    def Newton(
        self,
        *,
        tangent: NewtonRaphsonTangent = "tangent",
        hall_i_factor: float | None = None,
        hall_c_factor: float | None = None,
    ) -> Newton:
        """``algorithm Newton [-secant | -initial | -intialThenCurrent
        | -hall [iFactor cFactor]]`` — full Newton-Raphson.

        ``tangent="hall"`` enables Hall tangent-blending; the optional
        ``hall_i_factor`` / ``hall_c_factor`` weight the initial vs. current
        tangent (supply both or neither).
        """
        return self._bridge._register(
            Newton(
                tangent=tangent,
                hall_i_factor=hall_i_factor,
                hall_c_factor=hall_c_factor,
            )
        )

    def ModifiedNewton(
        self,
        *,
        tangent: ModifiedNewtonTangent = "tangent",
        factor_once: bool = False,
        hall_i_factor: float | None = None,
        hall_c_factor: float | None = None,
    ) -> ModifiedNewton:
        """``algorithm ModifiedNewton [-secant | -initial | -factorOnce
        | -hall [iFactor cFactor]]``.

        ``factor_once=True`` re-uses the first tangent factorization across
        the analysis. It is mutually exclusive with a non-default
        ``tangent`` (the OpenSees parser reads a single option token).
        ``tangent="hall"`` enables Hall tangent-blending via the optional
        ``hall_i_factor`` / ``hall_c_factor``.
        """
        return self._bridge._register(
            ModifiedNewton(
                tangent=tangent,
                factor_once=factor_once,
                hall_i_factor=hall_i_factor,
                hall_c_factor=hall_c_factor,
            )
        )

    def NewtonLineSearch(
        self,
        *,
        line_search: LineSearchType,
        tol: float | None = None,
        max_iter: int | None = None,
        min_eta: float | None = None,
        max_eta: float | None = None,
    ) -> NewtonLineSearch:
        """``algorithm NewtonLineSearch -type T [-tol t] [-maxIter n]
        [-minEta v] [-maxEta v]``."""
        return self._bridge._register(
            NewtonLineSearch(
                line_search=line_search,
                tol=tol,
                max_iter=max_iter,
                min_eta=min_eta,
                max_eta=max_eta,
            )
        )

    def KrylovNewton(
        self,
        *,
        iterate: Literal["current", "initial", "noTangent"] | None = None,
        increment: Literal["current", "initial", "noTangent"] | None = None,
        max_dim: int | None = None,
    ) -> KrylovNewton:
        """``algorithm KrylovNewton [-iterate t] [-increment t] [-maxDim n]``."""
        return self._bridge._register(
            KrylovNewton(
                iterate=iterate,
                increment=increment,
                max_dim=max_dim,
            )
        )

    def BFGS(self, *, count: int | None = None) -> BFGS:
        """``algorithm BFGS [count]`` — quasi-Newton rank-2 update."""
        return self._bridge._register(BFGS(count=count))

    def Broyden(self, *, count: int | None = None) -> Broyden:
        """``algorithm Broyden [count]`` — quasi-Newton rank-1 update."""
        return self._bridge._register(Broyden(count=count))


# ---------------------------------------------------------------------------
# _IntegratorNS — ops.integrator.<Type>(...)
# ---------------------------------------------------------------------------

class _IntegratorNS(_BridgeNamespace):
    """``ops.integrator.<Type>(...)`` — Phase 3C typed methods."""

    def LoadControl(
        self,
        *,
        dlam: float,
        num_iter: int | None = None,
        min_lam: float | None = None,
        max_lam: float | None = None,
    ) -> LoadControl:
        """``integrator LoadControl dlam [numIter [minLam maxLam]]``."""
        return self._bridge._register(
            LoadControl(
                dlam=dlam,
                num_iter=num_iter,
                min_lam=min_lam,
                max_lam=max_lam,
            )
        )

    def DisplacementControl(
        self,
        *,
        node: int,
        dof: int,
        dU: float,
        num_iter: int | None = None,
        min_dU: float | None = None,
        max_dU: float | None = None,
    ) -> DisplacementControl:
        """``integrator DisplacementControl node dof dU
        [numIter [minDU maxDU]]``."""
        return self._bridge._register(
            DisplacementControl(
                node=node,
                dof=dof,
                dU=dU,
                num_iter=num_iter,
                min_dU=min_dU,
                max_dU=max_dU,
            )
        )

    def ArcLength(self, *, s: float, alpha: float) -> ArcLength:
        """``integrator ArcLength s alpha`` — arc-length method."""
        return self._bridge._register(ArcLength(s=s, alpha=alpha))

    def Newmark(
        self,
        *,
        gamma: float,
        beta: float,
        form: Literal["D", "V", "A"] | None = None,
    ) -> Newmark:
        """``integrator Newmark gamma beta [-form D|V|A]`` — implicit transient.

        ``form`` selects the primary unknown (displacement / velocity /
        acceleration); emit ``-form`` only when set.
        """
        return self._bridge._register(
            Newmark(gamma=gamma, beta=beta, form=form)
        )

    def HHT(
        self,
        *,
        alpha: float,
        gamma: float | None = None,
        beta: float | None = None,
    ) -> HHT:
        """``integrator HHT alpha [gamma beta]`` — HHT alpha-method."""
        return self._bridge._register(
            HHT(alpha=alpha, gamma=gamma, beta=beta)
        )

    def CentralDifference(self) -> CentralDifference:
        """``integrator CentralDifference`` — explicit central difference."""
        return self._bridge._register(CentralDifference())

    def ExplicitDifference(self) -> ExplicitDifference:
        """``integrator ExplicitDifference`` — explicit difference scheme."""
        return self._bridge._register(ExplicitDifference())

    def ExplicitBathe(
        self,
        *,
        p: float = 0.54,
        cfl: bool = False,
        cfl_abort: bool = False,
        tangent: bool = False,
        recompute: int | None = None,
        lump: Lump | None = None,
        verbose: bool = False,
        divergence: float | None = None,
    ) -> ExplicitBathe:
        """``integrator ExplicitBathe p [flags...]`` — **fork-only**.

        Explicit Noh-Bathe two-sub-step scheme (``p`` ∈(0,1), default
        ``0.54``). Emission works on any build; the *Ladruno fork* is
        required only to *run* the deck. See
        :class:`apeGmsh.opensees.analysis.integrator.ExplicitBathe` for
        the option-flag semantics.
        """
        return self._bridge._register(
            ExplicitBathe(
                p=p,
                cfl=cfl,
                cfl_abort=cfl_abort,
                tangent=tangent,
                recompute=recompute,
                lump=lump,
                verbose=verbose,
                divergence=divergence,
            )
        )

    def ExplicitBatheLNVD(
        self,
        *,
        p: float = 0.54,
        alpha: float = 0.8,
        cfl: bool = False,
        cfl_abort: bool = False,
        tangent: bool = False,
        recompute: int | None = None,
        lump: Lump | None = None,
        verbose: bool = False,
        divergence: float | None = None,
    ) -> ExplicitBatheLNVD:
        """``integrator ExplicitBatheLNVD p alpha [flags...]`` — **fork-only**.

        :meth:`ExplicitBathe` plus FLAC local non-viscous damping
        (``alpha`` ∈[0,1), default ``0.80``) for dynamic relaxation /
        quasi-static solving. Fork required only to *run*.
        """
        return self._bridge._register(
            ExplicitBatheLNVD(
                p=p,
                alpha=alpha,
                cfl=cfl,
                cfl_abort=cfl_abort,
                tangent=tangent,
                recompute=recompute,
                lump=lump,
                verbose=verbose,
                divergence=divergence,
            )
        )

    def CentralDifferenceLadruno(
        self,
        *,
        cfl: bool = False,
        cfl_abort: bool = False,
        tangent: bool = False,
        recompute: int | None = None,
        lump: Lump | None = None,
        verbose: bool = False,
        divergence: float | None = None,
    ) -> CentralDifferenceLadruno:
        """``integrator CentralDifferenceLadruno [flags...]`` — **fork-only**.

        The *Ladruno fork*'s robust central-difference integrator
        (correct first-step starter, built-in ``dt_cr``, ``βK`` guard).
        No positional parameter; ``lump`` defaults to Diagonal when
        omitted. Fork required only to *run*.
        """
        return self._bridge._register(
            CentralDifferenceLadruno(
                cfl=cfl,
                cfl_abort=cfl_abort,
                tangent=tangent,
                recompute=recompute,
                lump=lump,
                verbose=verbose,
                divergence=divergence,
            )
        )

    def LadrunoArcLength(
        self,
        *,
        s: float,
        alpha: float,
        jd: int | None = None,
        ell_min: float | None = None,
        ell_max: float | None = None,
        p_exp: float | None = None,
        stabilize: bool = False,
        f_target: float | None = None,
        adapt_stab: bool = False,
        c_visc: float | None = None,
        mass: MassMode | None = None,
        mass_scale: float | None = None,
    ) -> LadrunoArcLength:
        """``integrator LadrunoArcLength s alpha [flags...]`` — **fork-only**.

        Adaptive / viscous-stabilized arc-length (superset of upstream
        ``ArcLength``; flag-free it is bit-identical). Supply the
        ``jd``/``ell_min``/``ell_max`` triple for Ramm adaptive radius, or
        ``stabilize=True`` (+ ``f_target``/``c_visc``/``mass``/
        ``adapt_stab``) for the viscous-regularized limit-point path. Fork
        required only to *run*. See
        :class:`apeGmsh.opensees.analysis.integrator.LadrunoArcLength`.
        """
        return self._bridge._register(
            LadrunoArcLength(
                s=s,
                alpha=alpha,
                jd=jd,
                ell_min=ell_min,
                ell_max=ell_max,
                p_exp=p_exp,
                stabilize=stabilize,
                f_target=f_target,
                adapt_stab=adapt_stab,
                c_visc=c_visc,
                mass=mass,
                mass_scale=mass_scale,
            )
        )

    def LadrunoDynamicRelaxation(
        self,
        *,
        mass: MassMode | None = None,
        mass_scale: float | None = None,
        dt: float | None = None,
        recompute: int | None = None,
        damping: DampingMode | None = None,
        zeta: float | None = None,
        no_auto_refresh: bool = False,
        interp: bool = False,
        divergence: float | None = None,
        verbose: bool = False,
    ) -> LadrunoDynamicRelaxation:
        """``integrator LadrunoDynamicRelaxation [flags...]`` — **fork-only**.

        Matrix-free dynamic relaxation to static equilibrium (no tangent
        factorization). Drive with ``ops.system.Diagonal()`` +
        ``ops.algorithm.Linear()`` + ``ops.analysis.Transient()``. Fork
        required only to *run*. See
        :class:`apeGmsh.opensees.analysis.integrator.LadrunoDynamicRelaxation`.
        """
        return self._bridge._register(
            LadrunoDynamicRelaxation(
                mass=mass,
                mass_scale=mass_scale,
                dt=dt,
                recompute=recompute,
                damping=damping,
                zeta=zeta,
                no_auto_refresh=no_auto_refresh,
                interp=interp,
                divergence=divergence,
                verbose=verbose,
            )
        )

    def LadrunoIndirectControl(
        self,
        *,
        incr: float,
        controls: Sequence[tuple[int, int, float]],
        num_iter: int | None = None,
        dmin: float | None = None,
        dmax: float | None = None,
    ) -> LadrunoIndirectControl:
        """``integrator LadrunoIndirectControl incr -dof ...`` — **fork-only**.

        Weighted multi-DOF indirect displacement control (monotone
        ``c^T U`` through snap-back). ``controls`` is a non-empty sequence
        of ``(node, dof, coef)`` entries (1-based ``dof``). Fork required
        only to *run*. See
        :class:`apeGmsh.opensees.analysis.integrator.LadrunoIndirectControl`.
        """
        return self._bridge._register(
            LadrunoIndirectControl(
                incr=incr,
                controls=tuple(controls),
                num_iter=num_iter,
                dmin=dmin,
                dmax=dmax,
            )
        )

    def LadrunoLoadControl(
        self,
        *,
        dlam: float,
        num_iter: int | None = None,
        min_lam: float | None = None,
        max_lam: float | None = None,
        tangent_predictor: bool = True,
        extrapolate: float | None = None,
    ) -> LadrunoLoadControl:
        """``integrator LadrunoLoadControl dlam ...`` — **fork-only**; ``sp`` protocols.

        ``dlam [numIter minLam maxLam] [-extrapolate frac]
        [-tangentPredictor]``: stock ``LoadControl`` plus the fork's
        ADR-80 predictors for non-homogeneous ``sp`` (prescribed
        displacement) under ``constraints Transformation``. ``tangent_predictor=True`` (the
        default) emits ``-tangentPredictor``: iteration 1 takes the
        prescribed-motion forcing as ``-K·Δu_D`` on the committed state,
        which removes the driven layer's spurious overstrain (gate:
        cutbacks 23 → 0). ``extrapolate`` (``-extrapolate frac``) FAILED
        its gate and is off by default; it does not compose with
        ``tangent_predictor`` (``ValueError`` if both are set).
        ``tangent_predictor=False`` with no ``extrapolate`` is stock
        ``LoadControl``.

        The ``sp`` displacement-protocol idiom — the load factor is the
        protocol's pseudo-time, the ``sp`` value is a unit amplitude::

            ops.constraints.Transformation()
            series = ops.timeSeries.Path(time=t, values=u)   # protocol
            with ops.pattern.Plain(series=series) as p:
                p.sp(node=ctrl, dof=1, value=1.0)
            ops.integrator.LadrunoLoadControl(dlam=dt)

        **Re-issuing the integrator constructs a new object.** The
        tangent predictor is stateless and survives that, but
        ``-extrapolate`` loses its history and goes inert. To resize the
        increment of an adaptive in-process march without re-issuing,
        drive the fork's runtime command on the live module
        (``live = LiveOpsEmitter(...).ops``):
        ``live.ladrunoLoadControl('setDeltaLambda', v)`` (also
        ``'deltaLambda'``, ``'extrapolate'``, ``'armed'``,
        ``'tangentPredictor'``, ``'tangentPredicts'``). It is registered
        for openseespy, not for ``OpenSees.exe``.

        The in-process run needs a fork build carrying the integrator
        (``-tangentPredictor`` landed 2026-09-04); an older build is
        refused rather than silently keeping the previous integrator.
        See :class:`apeGmsh.opensees.analysis.integrator.LadrunoLoadControl`.
        """
        return self._bridge._register(
            LadrunoLoadControl(
                dlam=dlam,
                num_iter=num_iter,
                min_lam=min_lam,
                max_lam=max_lam,
                tangent_predictor=tangent_predictor,
                extrapolate=extrapolate,
            )
        )

    def LadrunoHHT(
        self,
        *,
        alpha: float,
        gamma: float | None = None,
        beta: float | None = None,
    ) -> LadrunoHHT:
        """``integrator LadrunoHHT alpha [gamma beta]`` — **fork-only**.

        DDM-sensitivity Hilber-Hughes-Taylor; primal path matches stock
        :class:`HHT`. Supply both ``gamma`` and ``beta`` or neither. Fork
        required only to *run*. See
        :class:`apeGmsh.opensees.analysis.integrator.LadrunoHHT`.
        """
        return self._bridge._register(
            LadrunoHHT(alpha=alpha, gamma=gamma, beta=beta)
        )

    def LadrunoGeneralizedAlpha(
        self,
        *,
        alpha_m: float,
        alpha_f: float,
        gamma: float | None = None,
        beta: float | None = None,
    ) -> LadrunoGeneralizedAlpha:
        """``integrator LadrunoGeneralizedAlpha alphaM alphaF [gamma beta]`` — **fork-only**.

        DDM-sensitivity Chung-Hulbert generalized-alpha (consistent ``c3*M``
        sensitivity tangent). Supply both ``gamma`` and ``beta`` or neither.
        Fork required only to *run*. See
        :class:`apeGmsh.opensees.analysis.integrator.LadrunoGeneralizedAlpha`.
        """
        return self._bridge._register(
            LadrunoGeneralizedAlpha(
                alpha_m=alpha_m, alpha_f=alpha_f, gamma=gamma, beta=beta)
        )

    def CentralDifferenceSMS(
        self,
        *,
        dt_target: float,
        max_added_mass: float = 0.05,
        lump: SMSLump | None = None,
        verbose: bool = False,
        tangent: bool = False,
        cfl: bool = False,
        consistent: bool = False,
        pcg_tol: float | None = None,
        pcg_max_it: int | None = None,
    ) -> CentralDifferenceSMS:
        """``integrator CentralDifferenceSMS dtTarget [...]`` — **fork-only**.

        Selective-mass-scaling central difference: adds nodal mass so the
        explicit critical step reaches ``dt_target`` (capped at
        ``max_added_mass``). ``consistent=True`` selects the PCG consistent-
        mass variant (``CentralDifferenceSMSConsistent``) and unlocks
        ``pcg_tol`` / ``pcg_max_it``. See
        :class:`apeGmsh.opensees.analysis.integrator.CentralDifferenceSMS`.
        """
        return self._bridge._register(
            CentralDifferenceSMS(
                dt_target=dt_target, max_added_mass=max_added_mass, lump=lump,
                verbose=verbose, tangent=tangent, cfl=cfl,
                consistent=consistent, pcg_tol=pcg_tol, pcg_max_it=pcg_max_it,
            )
        )

    def ExplicitBatheSMS(
        self,
        *,
        dt_target: float,
        p: float = 0.54,
        max_added_mass: float = 0.05,
        lump: SMSLump | None = None,
        verbose: bool = False,
        tangent: bool = False,
        cfl: bool = False,
        consistent: bool = False,
        pcg_tol: float | None = None,
        pcg_max_it: int | None = None,
    ) -> ExplicitBatheSMS:
        """``integrator ExplicitBatheSMS p dtTarget [...]`` — **fork-only**.

        Selective-mass-scaling Noh-Bathe two-sub-step scheme (sub-step ``p``).
        ``consistent=True`` selects ``ExplicitBatheSMSConsistent``. See
        :class:`apeGmsh.opensees.analysis.integrator.ExplicitBatheSMS`.
        """
        return self._bridge._register(
            ExplicitBatheSMS(
                p=p, dt_target=dt_target, max_added_mass=max_added_mass,
                lump=lump, verbose=verbose, tangent=tangent, cfl=cfl,
                consistent=consistent, pcg_tol=pcg_tol, pcg_max_it=pcg_max_it,
            )
        )

    def ExplicitBatheLNVDSMS(
        self,
        *,
        dt_target: float,
        p: float = 0.54,
        alpha: float = 0.8,
        max_added_mass: float = 0.05,
        lump: SMSLump | None = None,
        verbose: bool = False,
        tangent: bool = False,
        cfl: bool = False,
        consistent: bool = False,
        pcg_tol: float | None = None,
        pcg_max_it: int | None = None,
    ) -> ExplicitBatheLNVDSMS:
        """``integrator ExplicitBatheLNVDSMS p alpha dtTarget [...]`` — **fork-only**.

        Selective-mass-scaling Noh-Bathe + FLAC local damping (``alpha``).
        ``consistent=True`` selects ``ExplicitBatheLNVDSMSConsistent``. See
        :class:`apeGmsh.opensees.analysis.integrator.ExplicitBatheLNVDSMS`.
        """
        return self._bridge._register(
            ExplicitBatheLNVDSMS(
                p=p, alpha=alpha, dt_target=dt_target,
                max_added_mass=max_added_mass, lump=lump, verbose=verbose,
                tangent=tangent, cfl=cfl, consistent=consistent,
                pcg_tol=pcg_tol, pcg_max_it=pcg_max_it,
            )
        )


# ---------------------------------------------------------------------------
# _AnalysisNS — ops.analysis.<Type>()
# ---------------------------------------------------------------------------

class _AnalysisNS(_BridgeNamespace):
    """``ops.analysis.<Type>()`` — Phase 3C typed methods."""

    def Static(self) -> Static:
        """``analysis Static`` — static (pseudo-time)."""
        return self._bridge._register(Static())

    def Transient(self) -> Transient:
        """``analysis Transient`` — fixed-step transient."""
        return self._bridge._register(Transient())

    def VariableTransient(self) -> VariableTransient:
        """``analysis VariableTransient`` — adaptive-step transient."""
        return self._bridge._register(VariableTransient())

    def chain(
        self,
        *,
        test: ConvergenceTest | None = None,
        algorithm: SolutionAlgorithm,
        constraints: ConstraintHandler,
        numberer: Numberer,
        system: LinearSystem,
        analysis: Analysis,
    ) -> StageChain:
        """A stage analysis chain shared by several stages.

        Bundles every chain slot but the integrator, so each stage
        states only what differs::

            solver = ops.analysis.chain(
                test=ops.test.NormDispIncr(tol=1e-8, max_iter=50),
                algorithm=ops.algorithm.Newton(),
                constraints=ops.constraints.Plain(),
                numberer=ops.numberer.RCM(),
                system=ops.system.UmfPack(),
                analysis=ops.analysis.Static(),
            )
            with ops.stage(name="gravity") as s:
                s.analysis(solver, integrator=ops.integrator.LoadControl(dlam=0.1))
                s.run(n_increments=10)

        The chain is a frozen value object, not a primitive: it
        registers and emits nothing itself.  Each stage emits the
        chain's primitives, so the deck is byte-identical to the
        keyword form.  ``test`` may be omitted only for a
        non-iterating algorithm (``ops.algorithm.Linear``).
        """
        return StageChain(
            test=test, algorithm=algorithm, constraints=constraints,
            numberer=numberer, system=system, analysis=analysis,
        )
