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

# ``NDMaterial`` stays reachable here: callers import it beside the materials.
from ..._internal.types import NDMaterial as NDMaterial
# Defined in a leaf module so the emitters can share them; re-exported here
# beside the other build floors. Set the floor in ``_rc_c2_flags``.
from ..._rc_c2_flags import LADRUNO_RC_C2_MIN_BUILD, LadrunoRCBuildWarning
# The site-response soil family lives in its own module; re-exported here
# so ``material.nd`` stays the one import path for nD materials.
from ..nd_soil import (
    PM4Sand,
    PM4Silt,
    PressureDependMultiYield,
    PressureDependMultiYield02,
    PressureIndependMultiYield,
)
from ._asdplastic import (
    ASDP_ALGORITHMIC_TANGENT as ASDP_ALGORITHMIC_TANGENT,
    ASDP_CLOSEST_POINT_MIN_BUILD as ASDP_CLOSEST_POINT_MIN_BUILD,
    ASDP_DILATANT_APEX_MIN_BUILD as ASDP_DILATANT_APEX_MIN_BUILD,
    ASDP_MIN_FORK_BUILD,
    ASDPlasticIntegrationWarning,
    ASDPlasticMaterial3D,
    HoekBrownRock,
    MohrCoulombSoil,
    MohrCoulombTensionCutoffSoil,
    _ASDP_EXPLICIT_INTEGRATION_METHODS as _ASDP_EXPLICIT_INTEGRATION_METHODS,
    _ASDP_IMPLICIT_INTEGRATION_METHODS as _ASDP_IMPLICIT_INTEGRATION_METHODS,
    _ASDP_INTEGRATION_METHODS as _ASDP_INTEGRATION_METHODS,
    _ASDP_IV_TOKEN as _ASDP_IV_TOKEN,
    _ASDP_OPTIONAL_PARAMS as _ASDP_OPTIONAL_PARAMS,
    _ASDP_PARAMS_BY_COMPONENT as _ASDP_PARAMS_BY_COMPONENT,
    _ASDP_REFUSED_INTEGRATION_METHODS as _ASDP_REFUSED_INTEGRATION_METHODS,
    _ASDP_RETURN_TO_YIELD_SURFACE as _ASDP_RETURN_TO_YIELD_SURFACE,
    _ASDP_TANGENT_TYPES as _ASDP_TANGENT_TYPES,
    asdp_parameter_schema,
)
from ._basic import (
    ElasticIsotropic,
    J2Plasticity,
    J2PlasticityNoYieldWarning,
    LadrunoJ2,
    LadrunoJ2Finite,
    _J2_INTEGRATOR_RTOL as _J2_INTEGRATOR_RTOL,
)
from ._concrete import (
    ASDConcrete3D,
    ASDImplexAlphaIgnoredWarning,
    ASDRegularizationWarning,
    LADRUNO_CONCRETE3D_FLOW_POTENTIAL_MIN_BUILD,
    LADRUNO_CONCRETE3D_TENSION_LAW_MIN_BUILD,
    LadrunoConcrete3D,
)
from ._rc import (
    LadrunoCohesiveHingeBiaxial,
    LadrunoRCConcrete,
    LadrunoRCFiniteStrain,
    _LadrunoRC as _LadrunoRC,
    _SHEAR_RETENTION as _SHEAR_RETENTION,
    _TANGENT_MODES as _TANGENT_MODES,
    _TENS_STIFF as _TENS_STIFF,
)
from ._soil import (
    DP_ADR95_MIN_FORK_BUILD as DP_ADR95_MIN_FORK_BUILD,
    DruckerPrager,
    LadrunoSANISAND,
    ManzariDafalias,
    SANISAND_IMPLEX_FACTOR_MIN_BUILD,
    SANISAND_PRE_FLOOR_MIN_BUILD,
    SANISAND_SCHEME2_CAP_MIN_BUILD,
    SAniSandMS,
    SanisandIntegrationWarning,
    _MANZARI_TAIL_DEFAULTS as _MANZARI_TAIL_DEFAULTS,
    _SANISANDMS_TAIL_DEFAULTS as _SANISANDMS_TAIL_DEFAULTS,
    _SANISAND_IMPLEX_FACTORS as _SANISAND_IMPLEX_FACTORS,
    _SCHEMES_REACHING_MODIFIED_EULER as _SCHEMES_REACHING_MODIFIED_EULER,
)
from ._wrappers import (
    FINITE_LIFT_ABORTING_INNERS as FINITE_LIFT_ABORTING_INNERS,
    InitDefGrad,
    LogStrain,
    LogStrain2D,
    PlaneStrain,
    PlaneStressRebar,
    PlateFiber,
    PlateFromPlaneStress,
    PlateRebar,
    StagedStrain,
    _PLANE_TYPES_2D as _PLANE_TYPES_2D,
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
