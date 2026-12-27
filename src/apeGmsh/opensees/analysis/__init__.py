"""
``apeGmsh.opensees.analysis`` — typed primitives for the OpenSees
analysis-chain command families.

Phase 3C ships seven family modules, mirroring the OpenSees source
layout under ``SRC/analysis/``:

* :mod:`.constraint_handler` — ``constraints <Type>`` (Plain, Penalty,
  Transformation, Lagrange)
* :mod:`.numberer`            — ``numberer <Type>`` (Plain, RCM, AMD)
* :mod:`.system`              — ``system <Type>`` (BandGeneral,
  BandSPD, ProfileSPD, SProfileSPD, UmfPack, Mumps, SparseGeneral,
  SparseSYM, FullGeneral, Diagonal; fork-only threaded Pardiso;
  parallel MPIDiagonal, ParallelProfileSPD)
* :mod:`.test`                — ``test <Type>`` (NormDispIncr,
  NormUnbalance, EnergyIncr, FixedNumIter, RelativeNormDispIncr,
  NormDispAndUnbalance; fork-only LadrunoStabilizedUnbalance)
* :mod:`.algorithm`           — ``algorithm <Type>`` (Linear, Newton,
  ModifiedNewton, NewtonLineSearch, KrylovNewton, BFGS, Broyden)
* :mod:`.integrator`          — ``integrator <Type>`` (LoadControl,
  DisplacementControl, ArcLength, Newmark, HHT, CentralDifference,
  ExplicitDifference; fork-only ExplicitBathe, ExplicitBatheLNVD,
  CentralDifferenceLadruno, LadrunoArcLength, LadrunoDynamicRelaxation,
  LadrunoIndirectControl, LadrunoLoadControl)
* :mod:`.analysis`            — ``analysis <Type>`` (Static, Transient,
  VariableTransient)

The ``analyze N [dt]`` driver lives on the bridge as
``apeSees.analyze(steps=, dt=)`` — see ``architecture/api-design.md``.
The ``analysis`` directive only configures which OpenSees Analysis
subclass is instantiated.

Constructing these classes outside a bridge is supported (P11). The
typed methods that auto-register them live on
:mod:`apeGmsh.opensees._internal.ns.analysis` and are exposed via the
seven bridge namespaces (``ops.constraints.X(...)`` etc.).

Two classes named ``Plain`` ship in this package — one for
``constraints``, one for ``numberer``. Re-export them under
unambiguous names (:class:`PlainConstraints`,
:class:`PlainNumberer`) so cross-family code can refer to either
without a per-module import.
"""
from __future__ import annotations

from .algorithm import (
    BFGS,
    Broyden,
    KrylovNewton,
    Linear,
    LineSearchType,
    ModifiedNewton,
    Newton,
    NewtonLineSearch,
    NewtonTangent,
)
from .analysis import Static, Transient, VariableTransient
from .constraint_handler import Lagrange, Penalty, Transformation
from .complex_eigen import ComplexEigenResult
from .eigen import EigenResult
from .footfall_result import FootfallResult
from .gravity_modal import GravityModalResult, GravityState
from .spectrum import DesignSpectrum, SpectrumModalResult
from .spectrum_tolerance import ParityTolerance
from .modal import (
    FrequencyResponseResult,
    ModalHistoryResult,
    ModalPropertiesResult,
    ParallelModalResult,
    RandomResponseResult,
    ResponseSpectrumResult,
    SteadyStateResult,
)
from .constraint_handler import Plain as PlainConstraints
from .integrator import (
    ArcLength,
    CentralDifference,
    CentralDifferenceLadruno,
    CentralDifferenceSMS,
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
    Newmark,
)
from .numberer import AMD, RCM
from .numberer import Plain as PlainNumberer
from .system import (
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
from .test import (
    EnergyIncr,
    FixedNumIter,
    LadrunoStabilizedUnbalance,
    NormDispAndUnbalance,
    NormDispIncr,
    NormUnbalance,
    RelativeNormDispIncr,
)


__all__ = [
    # constraint_handler
    "PlainConstraints",
    "Penalty",
    "Transformation",
    "Lagrange",
    # numberer
    "PlainNumberer",
    "RCM",
    "AMD",
    # system
    "BandGeneral",
    "BandSPD",
    "ProfileSPD",
    "SProfileSPD",
    "UmfPack",
    "Pardiso",
    "Mumps",
    "SparseGeneral",
    "SparseSYM",
    "FullGeneral",
    "Diagonal",
    "MPIDiagonal",
    "ParallelProfileSPD",
    # test
    "NormDispIncr",
    "NormUnbalance",
    "EnergyIncr",
    "FixedNumIter",
    "RelativeNormDispIncr",
    "NormDispAndUnbalance",
    "LadrunoStabilizedUnbalance",
    # algorithm
    "Linear",
    "Newton",
    "ModifiedNewton",
    "NewtonLineSearch",
    "KrylovNewton",
    "BFGS",
    "Broyden",
    "NewtonTangent",
    "LineSearchType",
    # integrator
    "LoadControl",
    "DisplacementControl",
    "ArcLength",
    "Newmark",
    "HHT",
    "CentralDifference",
    "ExplicitDifference",
    "ExplicitBathe",
    "ExplicitBatheLNVD",
    "CentralDifferenceLadruno",
    "LadrunoArcLength",
    "LadrunoDynamicRelaxation",
    "LadrunoIndirectControl",
    "LadrunoLoadControl",
    "LadrunoHHT",
    "LadrunoGeneralizedAlpha",
    "CentralDifferenceSMS",
    "ExplicitBatheSMS",
    "ExplicitBatheLNVDSMS",
    # analysis
    "Static",
    "Transient",
    "VariableTransient",
    # eigen (one-shot, returns values)
    "EigenResult",
    # modalProperties (one-shot, returns values)
    "ModalPropertiesResult",
    # modal-response committing commands (ADR 0075)
    "ModalHistoryResult",
    "ResponseSpectrumResult",
    # frequency-domain sweeps (ADR 0075 tier 2)
    "FrequencyResponseResult",
    "SteadyStateResult",
    "RandomResponseResult",
    # complexEigen (ADR 0075 tier 2 / fork ADR 46)
    "ComplexEigenResult",
    # parallel distributed-FEAST modal harvest (ADR 0077 Tier 1)
    "ParallelModalResult",
    # footfall vibration walking evaluation (ADR 0109)
    "FootfallResult",
    # gravity-preloaded modal analysis on one live domain (ADR 0124)
    "GravityModalResult",
    "GravityState",
    # per-mode response spectrum about the gravity state (ADR 0124 D4)
    "DesignSpectrum",
    "SpectrumModalResult",
    # period-propagated parity tolerance of an RSA comparison
    "ParityTolerance",
]
