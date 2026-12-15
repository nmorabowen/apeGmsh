"""LayerCrackDiagram — crack segments on the faces of layered shells.

Draws the crack map that :func:`apeGmsh.results._layer_cracks.layer_crack_map`
traces from the per-layer crack vectors (``crack_c{1,2,3}_{x,y,z}``,
``crack_width``) of a layered shell (``material.fiber.crackPattern`` on
ASDConcrete3D layers): one short line per open crack per Gauss point,
across the crack's in-plane normal, lifted off the mid-surface to the
face of its layer so the two faces of a wall read apart.

Render seam (ADR 0042). Emits one line :class:`MeshLayer`
(``CellBlocks({"line": ...})``) per step through the backend, coloured
by array: the crack opening, or the face sign (``+1`` / ``-1``) through
a diverging colormap. The segment count changes as cracks open, so a
step update usually takes the backend's rebuild path rather than the
in-place one. A step with no crack emits one zero-length placeholder
segment, so the layer (and its scalar bar) stay bound.

Deformation: ``sync_substrate_points`` re-traces the map on the
deformed node coordinates, so the cracks ride the displaced shell.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

import numpy as np
from numpy import ndarray

from ..scene_ir import CellBlocks, ColorSpec, LutSpec, MeshLayer, PointSet, ScalarField
from ._base import Diagram, DiagramSpec, NoDataError
from ._kinds import register_diagram_kind
from ._scalar_color_support import ScalarColorSupport
from ._styles import LayerCrackStyle

if TYPE_CHECKING:
    from apeGmsh.results.Results import Results
    from apeGmsh.viewers.data import ViewerData

    from ..scene.fem_scene import FEMSceneData


_FACES = ("both", "plus", "minus")
_COLOR_BY = ("opening", "face")


@register_diagram_kind(
    label="Layer cracks (shells)", style_class=LayerCrackStyle, order=52,
)
class LayerCrackDiagram(ScalarColorSupport, Diagram):
    """Crack segments on the faces of layered shells."""

    kind = "layer_cracks"
    topology = "layers"

    def __init__(self, spec: DiagramSpec, results: "Results") -> None:
        if not isinstance(spec.style, LayerCrackStyle):
            raise TypeError(
                "LayerCrackDiagram requires a LayerCrackStyle; "
                f"got {type(spec.style).__name__}."
            )
        if spec.style.face not in _FACES:
            raise ValueError(
                f"LayerCrackStyle.face must be one of {_FACES}; "
                f"got {spec.style.face!r}."
            )
        if spec.style.color_by not in _COLOR_BY:
            raise ValueError(
                f"LayerCrackStyle.color_by must be one of {_COLOR_BY}; "
                f"got {spec.style.color_by!r}."
            )
        super().__init__(spec, results)
        self._layer: Optional[MeshLayer] = None
        self._handle: Any = None
        self._element_ids_to_read: tuple[int, ...] = ()
        self._step: int = 0
        self._node_coords: Optional[ndarray] = None   # deformed, or None
        self._values: Optional[ndarray] = None        # per segment colour
        self._points: Optional[ndarray] = None        # (2S, 3)
        self._anchor: Optional[ndarray] = None        # placeholder point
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
        style: LayerCrackStyle = self.spec.style    # type: ignore[assignment]
        element_ids = self._resolved_element_ids
        if element_ids is None:
            element_ids = np.asarray(
                [int(x) for g in view.elements
                 if g.element_type.dim == 2 for x in g.ids],
                dtype=np.int64,
            )
        if element_ids.size == 0:
            raise NoDataError("LayerCrackDiagram: no shell elements.")
        self._element_ids_to_read = tuple(int(e) for e in element_ids)
        self._anchor = np.asarray(view.nodes.coords, dtype=np.float64)[0]

        if style.clim is not None:
            self._initial_clim = (float(style.clim[0]), float(style.clim[1]))
        elif style.color_by == "face":
            self._initial_clim = (-1.0, 1.0)
        else:
            # The widest crack of the last step: the scale then holds
            # while the cracks open over the run.
            last = self._trace(-1, None)
            hi = float(last.opening.max()) if last.n_segments else 0.0
            lo = float(style.min_opening)
            self._initial_clim = (lo, hi if hi > lo else lo + 1e-3)

        self._step = 0
        self._retrace()
        self._layer = self._build_layer()
        self._handle = self._backend.add_layer(self._layer)
        self._init_lut()
        self._register_scalar_bar()

    def update_to_step(self, step_index: int) -> None:
        if self._handle is None:
            return
        self._step = int(step_index)
        self._retrace()
        self._layer = self._build_layer()
        self._backend.update_layer(self._handle, self._layer)

    def sync_substrate_points(
        self, deformed_pts: "ndarray | None", scene: "FEMSceneData",
    ) -> None:
        """Re-trace the cracks on the deformed node coordinates."""
        if self._handle is None:
            return
        new = (
            None if deformed_pts is None
            else np.asarray(deformed_pts, dtype=np.float64)
        )
        old = self._node_coords
        if (new is None and old is None) or (
            new is not None and old is not None
            and new.shape == old.shape and np.array_equal(new, old)
        ):
            return
        self._node_coords = None if new is None else new.copy()
        self._retrace()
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
        self._element_ids_to_read = ()
        self._node_coords = None
        self._values = None
        self._points = None
        self._anchor = None
        self._initial_clim = None
        super().detach()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _trace(self, step: int, node_coords: "ndarray | None") -> Any:
        from apeGmsh.results._layer_cracks import layer_crack_map

        style: LayerCrackStyle = self.spec.style    # type: ignore[assignment]
        results = self._scoped_results()
        if results is None:
            raise NoDataError("LayerCrackDiagram: no results.")
        try:
            return layer_crack_map(
                results,
                step=step,
                face=style.face,
                layers=style.layers,
                ids=self._element_ids_to_read,
                min_opening=style.min_opening,
                half_length=style.half_length,
                offset=style.offset,
                node_coords=node_coords,
            )
        except RuntimeError as exc:
            raise NoDataError(f"LayerCrackDiagram: {exc}") from exc

    def _retrace(self) -> None:
        style: LayerCrackStyle = self.spec.style    # type: ignore[assignment]
        try:
            cmap = self._trace(self._step, self._node_coords)
        except NoDataError:
            if self._points is not None:
                return      # keep the last good frame on a bad step
            raise
        if cmap.n_segments:
            self._points = np.asarray(
                cmap.segments, dtype=np.float64,
            ).reshape(-1, 3)
            self._values = np.asarray(
                cmap.opening if style.color_by == "opening" else cmap.face,
                dtype=np.float64,
            )
        else:
            assert self._anchor is not None
            self._points = np.vstack([self._anchor, self._anchor])
            self._values = np.zeros(1, dtype=np.float64)

    def _scalar_values_for_autofit(self) -> "ndarray | None":
        return self._values

    def _layer_id(self) -> str:
        return f"layer_cracks_{id(self):x}"

    def _color_array_name(self) -> str:
        style: LayerCrackStyle = self.spec.style    # type: ignore[assignment]
        return "crack_width" if style.color_by == "opening" else "crack_face"

    def _build_layer(self) -> MeshLayer:
        style: LayerCrackStyle = self.spec.style    # type: ignore[assignment]
        assert self._points is not None and self._values is not None
        n = self._values.size
        conn = np.arange(2 * n, dtype=np.int64).reshape(n, 2)
        clim = self._runtime_clim or self._initial_clim or (0.0, 1.0)
        cmap = self._runtime_cmap or style.cmap
        name = self._color_array_name()
        return MeshLayer(
            layer_id=self._layer_id(),
            points=PointSet(self._points),
            cells=CellBlocks({"line": conn}),
            fields=(ScalarField(name, self._values, "cell"),),
            color=ColorSpec(
                mode="by_array",
                array_name=name,
                lut=LutSpec(
                    name=cmap, vmin=float(clim[0]), vmax=float(clim[1]),
                ),
            ),
            opacity=style.opacity,
            line_width=float(style.line_width),
            pickable=False,
        )
