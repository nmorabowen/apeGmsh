"""
Mesh — top-level meshing composite attached to an ``apeGmsh`` session
as ``g.mesh``.

``g.mesh`` is a thin composition container.  Every action lives in a
focused sub-composite:

* ``g.mesh.generation``   — generate, set_order, refine, optimize,
                            set_algorithm (+ ``_by_physical``)
* ``g.mesh.sizing``       — global / per-entity element size
                            (``set_global_size``, ``set_size``,
                            ``set_size_callback``, …)
* ``g.mesh.field``        — fluent ``FieldHelper`` around
                            ``gmsh.model.mesh.field`` (Distance,
                            Threshold, Box, etc.)
* ``g.mesh.structured``   — transfinite constraints, recombine,
                            smoothing, compound
* ``g.mesh.editing``      — clear, reverse, relocate, duplicate
                            removal, affine transform, embed,
                            periodic, STL -> discrete pipeline
* ``g.mesh.queries``      — get_nodes, get_elements, get_fem_data,
                            quality_report
* ``g.mesh.partitioning`` — partition / unpartition / renumbering
* ``g.mesh.recipe``       — one-call unstructured / structured meshing
                            (ADR 0059) layered over the verbs above
* ``g.mesh.adapt``        — adaptive-remesh size field from per-element
                            error estimates, applied to a fresh session
                            (ADR 0136 D2)

Plus a flat top-level entry point that opens an interactive window:

* ``g.mesh.viewer(**kw)``
* ``g.mesh.render(path)`` — offscreen undeformed mesh still (ADR 0094 S4)

Example
-------
::

    (g.mesh.sizing
       .set_size_sources(from_points=False)
       .set_global_size(6000))
    g.mesh.generation.generate(3)
    g.mesh.partitioning.renumber_mesh(method="rcm", base=1)
    fem = g.mesh.queries.get_fem_data(dim=3)
"""
from __future__ import annotations

from typing import TYPE_CHECKING

# Re-export algorithm constants for backwards-compatible imports from
# ``apeGmsh.mesh.Mesh`` and from the top-level ``apeGmsh`` package.
from ._mesh_adapt import _Adapt
from ._mesh_algorithms import (
    ALGORITHM_2D,
    ALGORITHM_3D,
    Algorithm2D,
    Algorithm3D,
    MeshAlgorithm2D,
    MeshAlgorithm3D,
    OptimizeMethod,
)
from ._mesh_editing import _Editing
from ._mesh_field import FieldHelper
from ._mesh_generation import _Generation
from ._mesh_partitioning import _Partitioning
from ._mesh_options import _Options
from ._mesh_queries import _Queries
from ._mesh_recipe import _Recipe
from ._mesh_sizing import _Sizing
from ._mesh_structured import _Structured

if TYPE_CHECKING:
    import subprocess
    from pathlib import Path

    from apeGmsh._core import apeGmsh as _ApeGmshSession

from apeGmsh._types import DimTag, TagsLike


__all__ = [
    "Mesh",
    "Algorithm2D",
    "Algorithm3D",
    "ALGORITHM_2D",
    "ALGORITHM_3D",
    "MeshAlgorithm2D",
    "MeshAlgorithm3D",
    "OptimizeMethod",
]


from apeGmsh._logging import _HasLogging


class Mesh(_HasLogging):
    """
    Thin composition container for meshing.  Every action lives in a
    focused sub-composite — see the module docstring for the full map.

    Parameters
    ----------
    parent : _SessionBase
        Owning session — used to read ``_verbose`` and access the
        ``physical`` composite during ``_by_physical`` helpers.
    """

    _log_prefix = "Mesh"

    def __init__(self, parent: "_ApeGmshSession") -> None:
        self._parent = parent

        # Directive log — records every write-only mesh setting that
        # cannot be read back from gmsh (transfinite, setSize, recombine,
        # fields, per-entity algorithm, smoothing).  Used by
        # ``Inspect.print_summary()`` to show what's been applied.
        self._directives: list[dict] = []

        # gmsh has no getter for the background field — tracked here by
        # FieldHelper.set_background so g.mesh.recipe can fold a
        # user-set background into its Min combiner (ADR 0059 §3).
        self._background_field_tag: int | None = None

        # Sub-composites — each keeps a reference to self.
        self.field        = FieldHelper(self)
        self.generation   = _Generation(self)
        self.sizing       = _Sizing(self)
        self.structured   = _Structured(self)
        self.editing      = _Editing(self)
        self.queries      = _Queries(self)
        self.partitioning = _Partitioning(self)
        self.options      = _Options(self)
        self.recipe       = _Recipe(self)
        self.adapt        = _Adapt(self)

    # ------------------------------------------------------------------
    # Internal helpers (used by sub-composites via self._mesh._*)
    # ------------------------------------------------------------------


    def _as_dimtags(self, tags: TagsLike, default_dim: int = 0) -> list[DimTag]:
        """Normalize tag input to [(dim, tag), ...]. See :func:`core._helpers.as_dimtags`."""
        from apeGmsh.core._helpers import as_dimtags
        return as_dimtags(tags, default_dim)

    def _resolve_physical(self, name: str, dim: int) -> list[int]:
        """Look up the entity tags behind a physical group name."""
        return self._parent.physical.entities(name, dim=dim)

    # ------------------------------------------------------------------
    # Interactive viewers (flat — single entry points, no sub-composite)
    # ------------------------------------------------------------------

    def viewer(self) -> "subprocess.Popen[bytes] | None":
        """Open the current mesh in apeGmshViewer and return at once.

        Writes ``get_fem_data().to_h5()`` to a model file in a fresh
        temporary folder (its path is printed) and starts the app on it
        (:func:`apeGmsh.agent_view.open_in_app`). Returns the app's
        process, or ``None`` under ``APEGMSH_SKIP_VIEWER=1``.

        The app is Windows-only today: elsewhere, or when it is not
        installed, this raises ``FileNotFoundError`` saying how to
        install it. To see what ``apeSees`` declares (patterns, stages,
        supports), write the model with ``ops.h5(path)`` and open that
        file with ``python -m apeGmsh.viewers path``.
        """
        from apeGmsh.results._app_stills import open_fem

        return open_fem(self.queries.get_fem_data(), name=self._parent.name)

    def render(
        self,
        path: "str | Path",
        *,
        camera: str = "iso",
        window_size: tuple[int, int] = (1280, 720),
    ) -> "Path | None":
        """Write one undeformed mesh still of the current mesh (ADR 0094 S4).

        Drawn by apeGmshViewer from ``get_fem_data()``, exactly as
        :meth:`FEMData.render`. Returns the written
        :class:`~pathlib.Path`, or ``None`` (and prints the
        ``[skip viewer]`` notice) under ``APEGMSH_SKIP_VIEWER=1``.
        Raises ``FileNotFoundError`` without the app (Windows-only today)
        and ``AgentViewError`` when the app refuses the shot.
        """
        from apeGmsh.results._app_stills import render_fem

        return render_fem(
            self.queries.get_fem_data(), path,
            camera=camera, window_size=window_size,
        )

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return f"Mesh(parent={self._parent.name!r}, directives={len(self._directives)})"
