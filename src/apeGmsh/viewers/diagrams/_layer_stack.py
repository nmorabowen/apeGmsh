"""LayerStackDiagram — shell mid-surface contour + through-thickness panel.

3-D rendering: per shell-cell scalar value, aggregated from the
``LayerSlab`` rows that share ``element_id`` (and the cell's GP).
Six aggregations are supported via ``LayerStackStyle.aggregation``:

* ``"mid_layer"`` — the sub-GP nearest the mid-thickness coordinate
* ``"mean"``      — average over all layers and sub-GPs at the GP
* ``"max_abs"``   — signed value of largest magnitude
* ``"layer"``     — mean over the cell's GPs of layer ``style.layer``
* ``"face_plus"`` / ``"face_minus"`` — the same for each GP's outermost
  layer that carries the component toward ``+e3`` / ``-e3`` (the
  concrete cover of an RC wall, for damage or crack width)

2-D side panel: at the picked ``(element_id, gp_index)``, plot the
component value vs cumulative thickness coordinate (one point per
layer × sub-GP).

Render seam (ADR 0042, R-B Wave 2 #3). The mid-surface contour is
emitted as a substrate-submesh :class:`MeshLayer` carrying a per-cell
:class:`ScalarField` through the backend; the diagram holds no VTK
objects. The submesh is still extracted via the handed scene grid
(``scene.grid.extract_cells`` — a method call, no pyvista import) and
re-expressed as neutral IR via ``cellblocks_from_grid``. The Qt
through-thickness panel went with the legacy ``ResultsViewer`` (X3-d,
#1734); the diagram inherits the base ``make_side_panel`` (``None``).

Performance: aggregation is done in numpy via grouped reduction. At
attach we precompute per-cell row indices into the layer slab and the
sub-GP weights for the chosen aggregation; per-step update is a
dot/argmax over the precomputed groups, then a backend ``update_layer``
whose in-place mesh fast path recolours the bound dataset (topology
unchanged) — actor + dataset identity stable across steps.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

import numpy as np
from numpy import ndarray

from ._base import Diagram, DiagramSpec
from ._kinds import register_diagram_kind
from ._scalar_color_support import ScalarColorSupport
from ._styles import LayerStackStyle
from ..scene_ir import (
    CellBlocks,
    ColorSpec,
    LutSpec,
    MeshLayer,
    PointSet,
    ScalarField,
)

if TYPE_CHECKING:
    from apeGmsh.results.Results import Results
    from apeGmsh.viewers.data import ViewerData
    from ..scene.fem_scene import FEMSceneData


_AGGREGATIONS = (
    "mid_layer", "mean", "max_abs", "layer", "face_plus", "face_minus",
)


@register_diagram_kind(
    label="Layer stack (shells)", style_class=LayerStackStyle, order=50,
    diverging=True,
)
class LayerStackDiagram(ScalarColorSupport, Diagram):
    """Shell mid-surface contour + through-thickness side panel."""

    kind = "layer_stack"
    topology = "layers"

    def __init__(self, spec: DiagramSpec, results: "Results") -> None:
        if not isinstance(spec.style, LayerStackStyle):
            raise TypeError(
                "LayerStackDiagram requires a LayerStackStyle; "
                f"got {type(spec.style).__name__}."
            )
        if spec.style.aggregation not in _AGGREGATIONS:
            raise ValueError(
                f"LayerStackStyle.aggregation must be one of "
                f"{_AGGREGATIONS}; got {spec.style.aggregation!r}."
            )
        if spec.style.aggregation == "layer" and spec.style.layer is None:
            raise ValueError(
                'LayerStackStyle.aggregation="layer" needs a layer index '
                "(LayerStackStyle.layer)."
            )
        super().__init__(spec, results)

        self._layer: Optional[MeshLayer] = None
        self._handle: Any = None
        self._points: Optional[PointSet] = None     # cached submesh points
        self._cells: Optional[CellBlocks] = None     # cached cell blocks
        self._cell_values: Optional[ndarray] = None  # per-cell scalar (grouped)
        self._n_cells: int = 0
        self._element_ids_to_read: tuple[int, ...] = ()

        # Per-layer-row metadata (locked at attach)
        self._slab_eid: Optional[ndarray] = None
        self._slab_gp: Optional[ndarray] = None
        self._slab_layer: Optional[ndarray] = None
        self._slab_sub_gp: Optional[ndarray] = None
        self._slab_thickness: Optional[ndarray] = None

        # Per-cell aggregation map: cell_idx -> indices into layer slab
        self._cell_to_slab_rows: dict[int, ndarray] = {}
        # For mid-layer aggregation, per-cell single row index
        self._cell_to_mid_row: Optional[ndarray] = None
        # For layer / face aggregations: kept slab rows + their cell
        self._sel_rows: Optional[ndarray] = None
        self._sel_cells: Optional[ndarray] = None

        # (eid, gp) -> sorted slab-row indices (for thickness panel)
        self._gp_to_indices: dict[tuple[int, int], ndarray] = {}

        # Submesh-point -> substrate-row map (vtkOriginalPointIds) so
        # sync_substrate_points can follow the deformed substrate.
        self._substrate_rows: Optional[ndarray] = None

        # Scalar-bar + runtime colour state + LUT mirror (mixin).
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
        if scene is None:
            raise RuntimeError(
                "LayerStackDiagram.attach requires a FEMSceneData."
            )
        super().attach(plotter, view, scene)
        style: LayerStackStyle = self.spec.style    # type: ignore[assignment]

        # ── Resolve element IDs (shell elements only) ───────────────
        element_ids = self._resolved_element_ids
        if element_ids is None:
            element_ids = self._collect_shell_element_ids(view)
        if element_ids.size == 0:
            return
        self._element_ids_to_read = tuple(int(e) for e in element_ids)

        # ── Step-0 read to discover layer rows ──────────────────────
        results = self._scoped_results()
        if results is None:
            return
        try:
            slab = results.elements.layers.get(
                ids=self._element_ids_to_read,
                component=self.spec.selector.component,
                time=[0],
            )
        except Exception as exc:
            raise RuntimeError(
                f"LayerStackDiagram could not read layers slab: {exc}"
            )
        if slab.values.size == 0:
            return

        slab_eid = np.asarray(slab.element_index, dtype=np.int64)
        slab_gp = np.asarray(slab.gp_index, dtype=np.int64)
        slab_layer = np.asarray(slab.layer_index, dtype=np.int64)
        slab_sub_gp = np.asarray(slab.sub_gp_index, dtype=np.int64)
        slab_thickness = np.asarray(slab.thickness, dtype=np.float64)

        self._slab_eid = slab_eid
        self._slab_gp = slab_gp
        self._slab_layer = slab_layer
        self._slab_sub_gp = slab_sub_gp
        self._slab_thickness = slab_thickness

        # ── Build (eid, gp) -> indices map for the panel ────────────
        keys = list(zip(slab_eid.tolist(), slab_gp.tolist()))
        gp_map: dict[tuple[int, int], list[int]] = {}
        for idx, key in enumerate(keys):
            gp_map.setdefault(key, []).append(idx)
        self._gp_to_indices = {
            k: np.asarray(v, dtype=np.int64) for k, v in gp_map.items()
        }

        # ── Extract substrate sub-mesh for selected shell elements ──
        present_eids = np.unique(slab_eid)
        cell_indices = self._element_ids_to_substrate_cells(
            scene, present_eids,
        )
        if cell_indices.size == 0:
            return
        # Submesh extraction is via the handed scene grid (transitional;
        # a method call, not a pyvista import) and re-expressed as
        # neutral IR through cellblocks_from_grid below.
        submesh = scene.grid.extract_cells(cell_indices)
        if submesh.n_cells == 0:
            return

        # vtkOriginalCellIds maps submesh cell index -> substrate cell index
        # which we can map back to FEM element_id via scene.cell_to_element_id.
        orig_cell_ids = np.asarray(
            submesh.cell_data["vtkOriginalCellIds"], dtype=np.int64,
        )
        cell_eids = scene.cell_to_element_id[orig_cell_ids]

        # ``CellBlocks`` (and the grid the backend rebuilds from it)
        # groups cells by VTK type, so for a mixed tri+quad shell mesh the
        # rebuilt cell order differs from the extracted submesh order.
        # Reorder the per-cell metadata into that grouped order ONCE so
        # the per-cell ScalarField stays aligned with the CellBlocks.
        # ``cellblocks_from_grid`` iterates ``submesh.cells_dict.items()``;
        # we mirror that iteration here (homogeneous meshes → identity).
        from ..backends.pyvista_qt import cellblocks_from_grid

        celltypes = np.asarray(submesh.celltypes, dtype=np.int64)
        group_to_orig = np.concatenate(
            [np.where(celltypes == t)[0] for t in submesh.cells_dict]
        ).astype(np.int64) if submesh.n_cells else np.empty(0, np.int64)
        cell_eids = cell_eids[group_to_orig]

        self._cells = cellblocks_from_grid(submesh)
        self._points = PointSet(np.asarray(submesh.points))
        self._n_cells = int(submesh.n_cells)
        try:
            self._substrate_rows = np.asarray(
                submesh.point_data["vtkOriginalPointIds"], dtype=np.int64,
            )
        except KeyError:
            self._substrate_rows = None

        # Per-cell aggregation rows from the layer slab (grouped order).
        # One stable sort groups the slab rows by element: a per-cell
        # mask is O(cells x rows), minutes on a 10^4-shell wall model.
        order = np.argsort(slab_eid, kind="stable")
        sorted_eid = slab_eid[order]
        uniq, starts = np.unique(sorted_eid, return_index=True)
        ends = np.append(starts[1:], sorted_eid.size)
        eid_rows = {
            int(e): order[a:b] for e, a, b in zip(uniq, starts, ends)
        }
        cell_to_rows: dict[int, ndarray] = {}
        for cell_idx, eid in enumerate(cell_eids):
            rows = eid_rows.get(int(eid))
            if rows is not None:
                cell_to_rows[cell_idx] = rows
        self._cell_to_slab_rows = cell_to_rows

        # One layer (or the outer crack-carrying layer of a face): the
        # rows it keeps and the cell each one averages into.
        if style.aggregation in ("layer", "face_plus", "face_minus"):
            self._build_selected_rows(style, cell_to_rows)

        # Pre-pick mid-layer row index per cell for "mid_layer"
        # aggregation. Mid layer = the sub-GP closest to the
        # cumulative thickness midpoint.
        if style.aggregation == "mid_layer":
            cell_to_mid = np.full(self._n_cells, -1, dtype=np.int64)
            for cell_idx, rows in cell_to_rows.items():
                t = slab_thickness[rows]
                cum = np.cumsum(t)
                if cum[-1] > 0:
                    target = cum[-1] / 2.0
                    mid_local = int(np.argmin(np.abs(cum - target)))
                else:
                    mid_local = len(rows) // 2
                cell_to_mid[cell_idx] = rows[mid_local]
            self._cell_to_mid_row = cell_to_mid

        # ── Initial scalar array filled from step 0 ─────────────────
        self._cell_values = np.zeros(self._n_cells, dtype=np.float64)
        slab_values_step0 = np.asarray(slab.values[0], dtype=np.float64)
        self._aggregate_into_scalars(slab_values_step0)

        # ── Initial clim ────────────────────────────────────────────
        if style.clim is not None:
            self._initial_clim = (
                float(style.clim[0]), float(style.clim[1]),
            )
        elif str(self.spec.selector.component).startswith("damage_"):
            # A damage index is bounded by definition; a step-0 autofit
            # (an undamaged section) would saturate as it grows.
            self._initial_clim = (0.0, 1.0)
        else:
            finite = self._cell_values[np.isfinite(self._cell_values)]
            if finite.size:
                lo, hi = float(finite.min()), float(finite.max())
                if lo == hi:
                    hi = lo + 1.0
                self._initial_clim = (lo, hi)
            else:
                self._initial_clim = (0.0, 1.0)

        self._layer = self._build_layer(self._cell_values)
        self._handle = self._backend.add_layer(self._layer)

        self._init_lut()
        self._register_scalar_bar()

    def update_to_step(self, step_index: int) -> None:
        if (
            self._layer is None
            or self._handle is None
            or self._cell_values is None
        ):
            return
        results = self._scoped_results()
        if results is None:
            return
        try:
            slab = results.elements.layers.get(
                ids=self._element_ids_to_read,
                component=self.spec.selector.component,
                time=[int(step_index)],
            )
        except Exception:
            return
        if slab.values.size == 0:
            return
        slab_values = np.asarray(slab.values[0], dtype=np.float64)
        if self._slab_eid is None or slab_values.size != self._slab_eid.size:
            return
        self._aggregate_into_scalars(slab_values)
        self._layer = self._build_layer(self._cell_values)
        # Topology unchanged across steps → the backend's in-place mesh
        # fast path recolours the bound dataset without re-adding the actor.
        self._backend.update_layer(self._handle, self._layer)

    def sync_substrate_points(
        self,
        deformed_pts: "ndarray | None",
        scene: "FEMSceneData",
    ) -> None:
        """Re-sample the shell submesh points from the (deformed)
        substrate via the cached ``vtkOriginalPointIds`` rows (the
        submesh is an extracted copy — it doesn't share points with
        ``scene.grid``)."""
        if (
            self._handle is None
            or self._points is None
            or self._cell_values is None
            or self._substrate_rows is None
        ):
            return
        try:
            target = (
                np.asarray(deformed_pts, dtype=np.float64)
                if deformed_pts is not None
                else np.asarray(scene.grid.points, dtype=np.float64)
            )
        except Exception:
            return
        rows = self._substrate_rows
        if rows.size == 0 or int(rows.max()) >= target.shape[0]:
            return
        self._points = PointSet(target[rows])
        self._layer = self._build_layer(self._cell_values)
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
        self._points = None
        self._cells = None
        self._cell_values = None
        self._n_cells = 0
        self._element_ids_to_read = ()
        self._slab_eid = None
        self._slab_gp = None
        self._slab_layer = None
        self._slab_sub_gp = None
        self._slab_thickness = None
        self._cell_to_slab_rows = {}
        self._cell_to_mid_row = None
        self._sel_rows = None
        self._sel_cells = None
        self._gp_to_indices = {}
        self._substrate_rows = None
        self._initial_clim = None
        super().detach()

    # ------------------------------------------------------------------
    # Through-thickness data helpers
    # ------------------------------------------------------------------

    def available_gps(self) -> list[tuple[int, int]]:
        return sorted(self._gp_to_indices.keys())

    def read_thickness_profile(
        self, element_id: int, gp_index: int, step_index: int,
    ) -> Optional[tuple[ndarray, ndarray]]:
        """Return ``(thickness_coord, values)`` sorted bottom -> top."""
        if (
            self._slab_layer is None or self._slab_sub_gp is None
            or self._slab_thickness is None
        ):
            return None
        key = (int(element_id), int(gp_index))
        idxs = self._gp_to_indices.get(key)
        if idxs is None or idxs.size == 0:
            return None

        # Read step values for this slab
        results = self._scoped_results()
        if results is None:
            return None
        try:
            slab = results.elements.layers.get(
                ids=self._element_ids_to_read,
                component=self.spec.selector.component,
                time=[int(step_index)],
            )
        except Exception:
            return None
        if slab.values.size == 0:
            return None

        slab_values = np.asarray(slab.values[0], dtype=np.float64)
        if slab_values.size != self._slab_layer.size:
            return None

        # Sort by (layer_index, sub_gp_index) for a clean bottom->top profile
        layers = self._slab_layer[idxs]
        sub_gps = self._slab_sub_gp[idxs]
        thickness = self._slab_thickness[idxs]
        values = slab_values[idxs]
        order = np.lexsort((sub_gps, layers))

        ordered_thickness = thickness[order]
        ordered_values = values[order]
        # Use cumulative thickness as the through-thickness coordinate,
        # placing each sample at its layer's mid-point.
        midpoints = np.cumsum(ordered_thickness) - 0.5 * ordered_thickness
        return midpoints, ordered_values

    # ------------------------------------------------------------------
    # Runtime style — clim/cmap/LUT from ScalarColorSupport
    # ------------------------------------------------------------------

    def _scalar_values_for_autofit(self) -> "ndarray | None":
        return self._cell_values

    # ------------------------------------------------------------------
    # Internal — aggregation
    # ------------------------------------------------------------------

    def _aggregate_into_scalars(self, slab_values: ndarray) -> None:
        if self._cell_values is None:
            return
        style: LayerStackStyle = self.spec.style    # type: ignore[assignment]
        out = self._cell_values

        if style.aggregation == "mid_layer":
            assert self._cell_to_mid_row is not None
            mid = self._cell_to_mid_row
            valid = mid >= 0
            out[valid] = slab_values[mid[valid]]
            out[~valid] = 0.0
        elif style.aggregation == "mean":
            for cell_idx, rows in self._cell_to_slab_rows.items():
                vals = slab_values[rows]
                out[cell_idx] = float(vals.mean()) if vals.size else 0.0
        elif style.aggregation in ("layer", "face_plus", "face_minus"):
            rows, cells = self._sel_rows, self._sel_cells
            assert rows is not None and cells is not None
            vals = slab_values[rows]
            ok = np.isfinite(vals)
            n = np.bincount(cells[ok], minlength=self._n_cells)
            tot = np.bincount(
                cells[ok], weights=vals[ok], minlength=self._n_cells,
            )
            with np.errstate(invalid="ignore", divide="ignore"):
                out[:] = np.where(n > 0, tot / np.maximum(n, 1), np.nan)
        elif style.aggregation == "max_abs":
            for cell_idx, rows in self._cell_to_slab_rows.items():
                vals = slab_values[rows]
                if vals.size == 0:
                    out[cell_idx] = 0.0
                else:
                    j = int(np.argmax(np.abs(vals)))
                    out[cell_idx] = float(vals[j])

    def _build_selected_rows(
        self, style: LayerStackStyle, cell_to_rows: dict[int, ndarray],
    ) -> None:
        """Rows of one layer, or of each GP's outermost layer toward a face.

        A face is per Gauss point: the highest (``face_plus``) or lowest
        (``face_minus``) layer index the slab carries there. A
        crack-only response such as ``damage_tension`` has no rows for
        the rebar layers, so a face is its outer concrete layer.
        """
        assert self._slab_layer is not None and self._slab_gp is not None
        sel_rows: list[ndarray] = []
        sel_cells: list[ndarray] = []
        for cell_idx, rows in cell_to_rows.items():
            lay = self._slab_layer[rows]
            if style.aggregation == "layer":
                keep = rows[lay == int(style.layer)]     # type: ignore[arg-type]
            else:
                gp = self._slab_gp[rows]
                keep_l: list[ndarray] = []
                for g in np.unique(gp):
                    m = gp == g
                    target = lay[m].max() if style.aggregation == "face_plus" \
                        else lay[m].min()
                    keep_l.append(rows[m & (lay == target)])
                keep = np.concatenate(keep_l) if keep_l else rows[:0]
            sel_rows.append(keep)
            sel_cells.append(np.full(keep.size, cell_idx, dtype=np.int64))
        self._sel_rows = (
            np.concatenate(sel_rows) if sel_rows
            else np.empty(0, dtype=np.int64)
        )
        self._sel_cells = (
            np.concatenate(sel_cells) if sel_cells
            else np.empty(0, dtype=np.int64)
        )

    # ------------------------------------------------------------------
    # Internal — layer build + geometry helpers
    # ------------------------------------------------------------------

    def _layer_id(self) -> str:
        return f"layer_{id(self):x}"

    def _color_array_name(self) -> str:
        return self.spec.selector.component or "_layer_value"

    def _build_layer(self, cell_values: ndarray) -> MeshLayer:
        """Submesh MeshLayer with a per-cell ScalarField; decorative
        (pickable=False) so picks pass through to the substrate."""
        style: LayerStackStyle = self.spec.style    # type: ignore[assignment]
        assert self._points is not None and self._cells is not None
        clim = self._runtime_clim or self._initial_clim or (0.0, 1.0)
        cmap = self._runtime_cmap or style.cmap
        name = self._color_array_name()
        color = ColorSpec(
            mode="by_array",
            array_name=name,
            lut=LutSpec(name=cmap, vmin=float(clim[0]), vmax=float(clim[1])),
        )
        return MeshLayer(
            layer_id=self._layer_id(),
            points=self._points,
            cells=self._cells,
            fields=(ScalarField(name, cell_values, "cell"),),
            color=color,
            opacity=style.opacity,
            show_edges=style.show_edges,
            pickable=False,
        )

    @staticmethod
    def _collect_shell_element_ids(view: "ViewerData") -> ndarray:
        """All 2-D element IDs (shells / plates / membranes)."""
        ids: list[int] = []
        for group in view.elements:
            if group.element_type.dim == 2:
                ids.extend(int(x) for x in group.ids)
        return np.asarray(ids, dtype=np.int64)

    @staticmethod
    def _element_ids_to_substrate_cells(
        scene: "FEMSceneData", element_ids: ndarray,
    ) -> ndarray:
        """Map FEM element IDs to substrate cell indices (drop misses)."""
        out: list[int] = []
        for eid in element_ids:
            cell_idx = scene.element_id_to_cell.get(int(eid))
            if cell_idx is not None:
                out.append(int(cell_idx))
        return np.asarray(out, dtype=np.int64)
