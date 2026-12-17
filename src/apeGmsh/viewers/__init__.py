"""The apeGmshViewer launcher (V5): ``python -m apeGmsh.viewers <file>``.

apeGmshViewer is the only viewer. This package holds the command-line
launcher (:mod:`apeGmsh.viewers.__main__`) and nothing else: no Qt, no
VTK. The Qt model, mesh and results viewers, the preferences dialog and
the theme editor were removed (V5, 2026-12-16); for one release the old
names raise an ``AttributeError`` naming the replacement.
"""
from __future__ import annotations

from typing import Any

_REMOVED = {
    "ModelViewer": "no replacement: apeGmsh is code first (V5)",
    "MeshViewer": "g.mesh.viewer() or fem.viewer() opens the mesh in apeGmshViewer",
    "settings": "no replacement: apeGmshViewer keeps its own preferences",
    "theme_editor": "no replacement: apeGmshViewer keeps its own themes",
}


def __getattr__(name: str) -> Any:
    use = _REMOVED.get(name)
    if use is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    raise AttributeError(
        f"apeGmsh.viewers.{name} was removed (apeGmshViewer is the only viewer): {use}"
    )


__all__: list[str] = []
