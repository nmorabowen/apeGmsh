"""HingeMarkerDiagram — one sphere per frame end, coloured by a hinge value.

Shows the per-end results of a lumped-plasticity beam (LadrunoIMKBeam's
``hingeRotation`` / ``hingeMoment`` / ``basicDeformation``, read as the
``hinge_rotation_*`` / ``hinge_moment_*`` / ``chord_rotation_*`` line
stations at ``xi = -1`` (end i) and ``+1`` (end j)), or any other
line-station component, at the member ends: a sphere set a little in
from each end node, coloured by the value through a diverging map and
grown with ``|value|`` so a yielded hinge stands out from an elastic
one.

Render seam (ADR 0042). One sphere :class:`GlyphLayer` through the
backend; no VTK objects. The whole history is read once at attach
(``(T, S)`` with ``S`` two stations per member), so a step update only
indexes it and recolours / resizes the glyphs in place.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

import numpy as np
from numpy import ndarray

from ..scene_ir import ColorSpec, GlyphLayer, LutSpec, PointSet
from ._base import Diagram, DiagramSpec, NoDataError
from ._kinds import register_diagram_kind
from ._scalar_color_support import ScalarColorSupport
from ._styles import HingeMarkerStyle

if TYPE_CHECKING:
    from apeGmsh.results.Results import Results
    from apeGmsh.viewers.data import ViewerData

    from ..scene.fem_scene import FEMSceneData


@register_diagram_kind(
    label="Hinge markers (frame ends)", style_class=HingeMarkerStyle,
    order=34, diverging=True,
)
class HingeMarkerDiagram(ScalarColorSupport, Diagram):
    """Spheres at the frame ends, coloured and sized by a hinge value."""

    kind = "hinge_marker"
    topology = "line_stations"

    def __init__(self, spec: DiagramSpec, results: "Results") -> None:
        if not isinstance(spec.style, HingeMarkerStyle):
            raise TypeError(
                "HingeMarkerDiagram requires a HingeMarkerStyle; "
                f"got {type(spec.style).__name__}."
            )
        super().__init__(spec, results)
        self._layer: Optional[GlyphLayer] = None
        self._handle: Any = None
        self._history: Optional[ndarray] = None       # (T, S)
        self._values: Optional[ndarray] = None        # (S,) current step
        self._element_index: Optional[ndarray] = None
        self._natural: Optional[ndarray] = None       # inset xi per station
        self._coords: Optional[ndarray] = None        # (S, 3)
        self._radius: float = 1.0
        self._vmax_abs: float = 0.0
        self._init_scalar_color_state()

    # ------------------------------------------------------------------
    # Attach / detach / update
    # ------------------------------------------------------------------

    def attach(
        self,
        plotter: Any,
        view: "ViewerData",
        scene: "FEMSceneData | None" = None,
    ) -> None:
        super().attach(plotter, view, scene)
        style: HingeMarkerStyle = self.spec.style    # type: ignore[assignment]
        element_ids = self._resolved_element_ids
        if element_ids is None:
            element_ids = np.asarray(
                [int(x) for g in view.elements
                 if g.element_type.dim == 1 for x in g.ids],
                dtype=np.int64,
            )
        if element_ids.size == 0:
            raise NoDataError("HingeMarkerDiagram: no line elements.")
        results = self._scoped_results()
        if results is None:
            raise NoDataError("HingeMarkerDiagram: no results.")
        try:
            slab = results.elements.line_stations.get(
                ids=tuple(int(e) for e in element_ids),
                component=self.spec.selector.component,
            )
        except Exception as exc:
            raise NoDataError(
                f"HingeMarkerDiagram could not read "
                f"{self.spec.selector.component!r}: {exc}"
            ) from exc
        values = np.asarray(slab.values, dtype=np.float64)
        if values.size == 0:
            raise NoDataError(
                f"HingeMarkerDiagram: no {self.spec.selector.component!r} "
                f"stations on the selected elements."
            )
        self._history = values
        self._element_index = np.asarray(slab.element_index, dtype=np.int64)
        xi = np.asarray(slab.station_natural_coord, dtype=np.float64)
        inset = min(max(float(style.inset), 0.0), 0.45)
        # Pull each end station in from its node; an interior station
        # (a non-hinge component) keeps its own position.
        self._natural = np.clip(xi, -1.0 + 2.0 * inset, 1.0 - 2.0 * inset)

        finite = values[np.isfinite(values)]
        self._vmax_abs = float(np.abs(finite).max()) if finite.size else 0.0
        if style.clim is not None:
            self._initial_clim = (float(style.clim[0]), float(style.clim[1]))
        else:
            m = self._vmax_abs if self._vmax_abs > 0 else 1.0
            self._initial_clim = (-m, m)

        diag = float(getattr(scene, "model_diagonal", 0.0)) or 1.0
        self._radius = 0.003 * diag * max(0.1, float(style.point_size) / 10.0)
        self._coords = self._world(None)
        self._values = values[0].copy()
        self._layer = self._build_layer()
        self._handle = self._backend.add_layer(self._layer)
        self._init_lut()
        self._register_scalar_bar()

    def update_to_step(self, step_index: int) -> None:
        if self._handle is None or self._history is None:
            return
        t = int(step_index)
        if not -self._history.shape[0] <= t < self._history.shape[0]:
            return
        self._values = self._history[t].copy()
        self._layer = self._build_layer()
        self._backend.update_layer(self._handle, self._layer)

    def sync_substrate_points(
        self, deformed_pts: "ndarray | None", scene: "FEMSceneData",
    ) -> None:
        """Move the markers with the deformed members."""
        if self._handle is None or self._values is None:
            return
        try:
            self._coords = self._world(deformed_pts)
        except Exception:
            return
        self._layer = self._build_layer()
        self._backend.update_layer(self._handle, self._layer)

    def set_visible(self, visible: bool) -> None:
        self._visible = visible
        if self._backend is not None and self._handle is not None:
            self._backend.set_layer_visible(self._handle, bool(visible))

    def detach(self) -> None:
        self._unregister_scalar_bar()
        self._teardown_lut()
        if self._backend is not None and self._handle is not None:
            self._backend.remove_layer(self._handle)
        self._layer = None
        self._handle = None
        self._history = None
        self._values = None
        self._element_index = None
        self._natural = None
        self._coords = None
        self._initial_clim = None
        super().detach()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _world(self, node_coords: "ndarray | None") -> ndarray:
        from apeGmsh.results._gauss_world_coords import (
            compute_global_coords_from_arrays,
        )
        assert self._element_index is not None and self._natural is not None
        return np.asarray(compute_global_coords_from_arrays(
            self._element_index, self._natural, self._view,  # type: ignore[arg-type]
            node_coords_override=node_coords,
        ), dtype=np.float64)

    def _scalar_values_for_autofit(self) -> "ndarray | None":
        return self._values

    def _layer_id(self) -> str:
        return f"hinge_{id(self):x}"

    def _color_array_name(self) -> str:
        return self.spec.selector.component or "_hinge_value"

    def _build_layer(self) -> GlyphLayer:
        style: HingeMarkerStyle = self.spec.style    # type: ignore[assignment]
        assert self._coords is not None and self._values is not None
        vals = self._values
        size = np.full(vals.size, 2.0 * self._radius, dtype=np.float64)
        if style.scale_by_value and self._vmax_abs > 0:
            frac = np.nan_to_num(np.abs(vals) / self._vmax_abs)
            size *= 0.35 + 0.65 * np.clip(frac, 0.0, 1.0)
        clim = self._runtime_clim or self._initial_clim or (-1.0, 1.0)
        cmap = self._runtime_cmap or style.cmap
        return GlyphLayer(
            layer_id=self._layer_id(),
            positions=PointSet(self._coords),
            kind="sphere",
            scales=size,
            color_scalar=vals,
            color=ColorSpec(
                mode="by_array",
                array_name=self._color_array_name(),
                lut=LutSpec(
                    name=cmap, vmin=float(clim[0]), vmax=float(clim[1]),
                ),
            ),
            opacity=style.opacity,
        )
