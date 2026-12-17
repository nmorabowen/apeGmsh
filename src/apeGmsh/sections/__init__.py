"""
sections — parametric structural cross-section factories.
==========================================================

Each function returns a :class:`~apeGmsh.core.Part.Part` with
labeled volumes/surfaces ready for assembly placement.

Solid sections (3D volumes, hex-compatible via internal slicing)::

    from apeGmsh.sections import (
        W_solid, rect_solid, rect_hollow,
        pipe_solid, pipe_hollow,
        angle_solid, channel_solid, tee_solid,
    )

Shell sections (3D mid-surface rectangles for shell elements)::

    from apeGmsh.sections import W_shell

Profile-only (2D cross-section for fiber analysis or sweep)::

    from apeGmsh.sections import W_profile

Section-properties analyzer (ADR 0078)::

    from apeGmsh.sections import SectionMaterial
    from apeGmsh import SectionProperties

Declarative section documents (ADR 0080)::

    from apeGmsh.sections import (
        SectionDocument, moment_curvature, handoff_snippet,
    )
"""

from .solid import (
    W_solid,
    angle_solid,
    channel_solid,
    pipe_hollow,
    pipe_solid,
    rect_hollow,
    rect_solid,
    tee_solid,
)
from .shell import W_shell
from .profile import W_profile
from ._analysis import SectionProperties
from ._document import (
    SECTION_DOC_FLOOR,
    SECTION_DOC_VERSION,
    FiberRecipe,
    SectionDocument,
    SectionDocumentError,
    SectionDocumentNewerWarning,
)
from ._handoff import handoff_snippet
from ._mc import MomentCurvature, MomentCurvatureError, moment_curvature
from ._geometric import GeometricProperties
from ._materials import SectionMaterial
from ._plastic import PlasticProperties
from ._stress import SectionStress
from ._warping import WarpingProperties
from ._errors import (
    CompositeSectionError,
    SectionAccuracyWarning,
    SectionAnalysisError,
    SectionMeshError,
)

__all__ = [
    "W_solid",
    "W_shell",
    "W_profile",
    "rect_solid",
    "rect_hollow",
    "pipe_solid",
    "pipe_hollow",
    "angle_solid",
    "channel_solid",
    "tee_solid",
    "SectionProperties",
    "SectionMaterial",
    "SectionDocument",
    "SectionDocumentError",
    "SectionDocumentNewerWarning",
    "SECTION_DOC_VERSION",
    "SECTION_DOC_FLOOR",
    "FiberRecipe",
    "handoff_snippet",
    "moment_curvature",
    "MomentCurvature",
    "MomentCurvatureError",
    "GeometricProperties",
    "WarpingProperties",
    "PlasticProperties",
    "SectionStress",
    "SectionMeshError",
    "CompositeSectionError",
    "SectionAnalysisError",
    "SectionAccuracyWarning",
]


# V5 (2026-12-16): the Qt section builder left with the Qt stack; the
# section document, the analyzer and the matplotlib figures stay.
def __getattr__(name: str):
    if name == "launch_builder":
        raise AttributeError(
            "apeGmsh.sections.launch_builder was removed (apeGmshViewer is the "
            "only viewer): build the section in code with SectionDocument "
            "(add_* / set_* / build()), and look at it with "
            "SectionProperties.plot_section() or .summary()"
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
