"""ResultsPlot — matplotlib renderer attached to ``Results.plot``.

Mirrors the kind catalog the interactive viewer exposes, but produces
static matplotlib figures suitable for publication / headless CI.

Available methods: ``mesh``, ``contour`` (nodal or gauss, averaged /
discrete), ``deformed``, ``history``, ``vector_glyph``, ``reactions``,
``loads``, ``line_force``, ``fibers``, ``energy``, ``cracks``,
``layer_cracks``, ``node_envelope`` (the last four consume
Ladruno-recorder channels; ``energy``, ``cracks`` and ``layer_cracks``
draw on 2-D axes). Each returns the
matplotlib ``Axes`` for chaining or further customization. Pass your
own ``ax=`` to embed in a larger layout.

Reaction / load moments are not drawn — matplotlib has no curved-
arrow primitive; use ``results.viewer()`` for moment glyphs. The 2-D
per-section σ-ε panel and animated step series are deferred to a
future phase.

3-D limitation
--------------
matplotlib does not support Gouraud shading on ``Poly3DCollection``;
contour faces are coloured by the **mean of their three vertex
scalars** (per-face flat shading). With element edges drawn the
result is visually indistinguishable from smooth shading at the
densities typical of FE meshes.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

import numpy as np
from numpy import ndarray

from .._gauss_extrapolation import (
    extrapolate_gauss_slab_per_element,
    extrapolate_gauss_slab_to_nodes,
)
from .._composites import _require_fem
from ._arrows import auto_arrow_scale, filter_significant, model_diagonal
from ._beams import (
    axes_from_quaternion,
    build_eid_to_endpoints,
    compute_local_axes,
    fill_axis_for,
    station_position,
)
from ._facets import coords_lookup, extract_facets_owned

if TYPE_CHECKING:
    import matplotlib
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers projection)
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
    from ..Results import Results


try:
    import matplotlib  # noqa: F811
    import matplotlib.pyplot as plt  # noqa: F811
    import matplotlib.colors as mcolors  # noqa: F811
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F811
    from mpl_toolkits.mplot3d.art3d import (
        Line3DCollection, Poly3DCollection,
    )    # noqa: F811
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False


def _require_mpl() -> None:
    if not _HAS_MPL:
        raise ImportError(
            "apeGmsh.results.plot requires matplotlib. "
            "Install with: pip install apeGmsh[plot]"
        )


_DISPLACEMENT_COMPS: tuple[str, str, str] = (
    "displacement_x", "displacement_y", "displacement_z",
)
_REACTION_FORCE_COMPS: tuple[str, str, str] = (
    "reaction_force_x", "reaction_force_y", "reaction_force_z",
)
_REACTION_MOMENT_COMPS: tuple[str, str, str] = (
    "reaction_moment_x", "reaction_moment_y", "reaction_moment_z",
)

_DEFAULT_FIGSIZE: tuple[float, float] = (9, 7)
_COLOR_MESH = "#5B8DB8"
_COLOR_GHOST = "#bbbbbb"
_COLOR_REACTION = "#D62728"
_COLOR_LOAD = "#2CA02C"


class ResultsPlot:
    """``results.plot`` — static matplotlib renderer.

    The instance caches the triangulation/lookup tables on first use
    so subsequent calls (e.g. animating a sequence of frames) don't
    repeat the O(E) facet walk.
    """

    def __init__(self, results: "Results") -> None:
        self._r = results
        self._figsize: tuple[float, float] = _DEFAULT_FIGSIZE
        # (tris, segs, lookup, coords, tri_owner, seg_owner) — populated
        # on the first _facets()/_facet_owners() call
        self._facet_cache: Optional[
            tuple[ndarray, ndarray, ndarray, ndarray, ndarray, ndarray]
        ] = None

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------

    def figsize(self, size: tuple[float, float]) -> "ResultsPlot":
        """Set the default figure size for axes this composite creates."""
        self._figsize = (float(size[0]), float(size[1]))
        return self

    # ------------------------------------------------------------------
    # mesh — undeformed wireframe / surface (no scalar)
    # ------------------------------------------------------------------

    def mesh(
        self,
        *,
        ax: Optional["Axes3D"] = None,
        color: str = _COLOR_MESH,
        edge_color: str = "white",
        alpha: float = 0.7,
        linewidth: float = 0.3,
    ) -> "Axes3D":
        """Render the undeformed mesh as a flat-colored surface."""
        _require_mpl()
        ax = self._ensure_ax(ax)
        tris, segs, lookup, coords = self._facets()

        if tris.size:
            verts = coords[lookup[tris]]
            ax.add_collection3d(Poly3DCollection(
                verts, facecolor=color,
                edgecolor=edge_color, linewidth=linewidth, alpha=alpha,
            ))

        if segs.size:
            seg_verts = coords[lookup[segs]]
            ax.add_collection3d(Line3DCollection(
                seg_verts, colors=color,
                linewidths=max(linewidth, 1.0),
            ))

        self._autoscale(ax, coords)
        return ax

    # ------------------------------------------------------------------
    # contour — paint a nodal scalar on the surface
    # ------------------------------------------------------------------

    def contour(
        self,
        component: str,
        *,
        step: int = -1,
        stage: Optional[str] = None,
        topology: str = "nodes",
        averaging: str = "averaged",
        plane: Optional[str] = "auto",
        nu: Optional[float] = None,
        ax: Optional["Axes3D"] = None,
        cmap: str = "viridis",
        clim: Optional[tuple[float, float]] = None,
        edge_color: Optional[str] = "k",
        linewidth: float = 0.1,
        alpha: float = 1.0,
        scalar_bar: bool = True,
        deformed: bool = False,
        scale: float = 1.0,
        wireframe: bool = False,
        wireframe_color: str = "k",
        title: Optional[str] = None,
    ) -> "Axes3D":
        """Paint a scalar on the mesh surface (and 1-D elements).

        Parameters
        ----------
        component
            Canonical component name. ``topology="nodes"``: a nodal
            component (``"displacement_z"``, ``"reaction_force_x"`` …,
            see ``results.nodes.available_components()``).
            ``topology="gauss"``: a Gauss-point component
            (``"stress_xx"``, ``"von_mises_stress"`` …, see
            ``results.elements.gauss.available_components()``).
        step
            Step index. Negative indexing supported; ``-1`` (default)
            is the last step.
        stage
            Stage name / id. Required if the file has multiple stages.
        topology
            ``"nodes"`` (default) reads ``results.nodes.get``;
            ``"gauss"`` reads ``results.elements.gauss.get`` and
            extrapolates to the painted surface — same vocabulary as
            the interactive ``ContourStyle.topology``.
        averaging
            Only honored when ``topology == "gauss"`` (mirrors the
            interactive ``ContourStyle.averaging``). ``"averaged"``
            (default) extrapolates GP values to element corners and
            averages across elements sharing a node — smooth contours.
            ``"discrete"`` paints every facet from its *own* element's
            corner values (no cross-element averaging), so element-
            boundary jumps stay visible — matplotlib's flat per-face
            shading renders this exactly.
        plane, nu
            Only honored when ``topology == "gauss"`` and ``component``
            is a *derived* scalar (von Mises, principals, …) computed
            from a 2-D tensor. ``"auto"`` (default) reads each element's
            plane idealization + ν from the model; ``plane="strain"`` +
            ``nu`` forces σ_zz = ν(σ_xx+σ_yy) globally; ``plane=None``
            leaves the out-of-plane component at zero. Set it when
            auto-detection cannot classify the elements (the read then
            warns) or to override what the model says.
        ax
            Existing 3-D axes to draw into. If ``None``, a new figure
            is created at ``self.figsize``.
        cmap, clim
            Colormap name and color limits. ``clim=None`` autoscales
            to the data range at this step.
        edge_color, linewidth
            Triangle edge styling. Pass ``edge_color=None`` to drop
            edges (smoother but harder to read at moderate density).
        deformed, scale
            If ``True``, warp the mesh by ``scale * displacement``
            before painting.
        wireframe, wireframe_color
            Overlay an undeformed wireframe in light grey when
            ``deformed=True`` (helps the viewer see the warp).
        """
        _require_mpl()
        if topology not in ("nodes", "gauss"):
            raise ValueError(
                f"topology must be 'nodes' or 'gauss' (got {topology!r})."
            )
        if averaging not in ("averaged", "discrete"):
            raise ValueError(
                f"averaging must be 'averaged' or 'discrete' "
                f"(got {averaging!r})."
            )
        ax = self._ensure_ax(ax)

        tris, segs, lookup, coords = self._facets()

        if deformed:
            plot_coords = self._deformed_coords(
                coords=coords, scale=scale, step=step, stage=stage,
            )
        else:
            plot_coords = coords

        if wireframe and deformed and tris.size:
            ghost_verts = coords[lookup[tris]]
            ax.add_collection3d(Poly3DCollection(
                ghost_verts, facecolor=(0.0, 0.0, 0.0, 0.0),
                edgecolor=wireframe_color,
                linewidth=max(linewidth * 0.6, 0.2),
                alpha=0.3,
            ))
        if wireframe and deformed and segs.size:
            ghost_segs = coords[lookup[segs]]
            ax.add_collection3d(Line3DCollection(
                ghost_segs, colors=wireframe_color,
                linewidths=max(linewidth * 0.6, 0.5), alpha=0.3,
            ))

        if topology == "nodes":
            node_values = self._read_node_scalars(
                component, step=step, stage=stage,
            )
            if title is None:
                title = f"{component} @ step {step}"
                if deformed:
                    title += f"  (deformed × {scale:g})"
            return self._paint_node_scalar(
                ax, node_values, plot_coords,
                cmap=cmap, clim=clim, edge_color=edge_color,
                linewidth=linewidth, alpha=alpha, scalar_bar=scalar_bar,
                bar_label=component, title=title,
            )

        # ── gauss topology ──────────────────────────────────────────
        fem = self._r._fem
        slab = self._r.elements.gauss.get(
            component=component, time=step, stage=stage, plane=plane, nu=nu,
        )
        if slab.values.size == 0:
            raise RuntimeError(
                f"contour: no gauss data for component {component!r}. "
                f"Use results.inspect.diagnose({component!r}) to see "
                f"which buckets were checked."
            )
        if title is None:
            title = f"{component} @ step {step} (gauss, {averaging})"
            if deformed:
                title += f"  (deformed × {scale:g})"

        if averaging == "averaged":
            node_ids, nodal_values = extrapolate_gauss_slab_to_nodes(
                slab, fem,
            )
            all_ids = np.asarray(fem.nodes.ids, dtype=np.int64)    # type: ignore[union-attr]
            node_values = self._scatter_node_values(
                all_ids, node_ids,
                np.asarray(nodal_values[0], dtype=np.float64),
            )
            return self._paint_node_scalar(
                ax, node_values, plot_coords,
                cmap=cmap, clim=clim, edge_color=edge_color,
                linewidth=linewidth, alpha=alpha, scalar_bar=scalar_bar,
                bar_label=component, title=title,
            )

        # discrete: every facet painted from its OWN element's corner
        # values — boundary jumps visible (per-face flat shading).
        per_elem = extrapolate_gauss_slab_per_element(slab, fem)
        eid_to_map: dict[int, dict[int, float]] = {
            int(eid): {
                int(nid): float(per_corner[0, c])
                for c, nid in enumerate(corner_nids)
            }
            for eid, corner_nids, per_corner in zip(
                per_elem.element_ids,
                per_elem.corner_node_ids,
                per_elem.values,
            )
        }
        tri_owner, seg_owner = self._facet_owners()
        face_vals = self._own_element_facet_values(tris, tri_owner, eid_to_map)
        seg_vals = self._own_element_facet_values(segs, seg_owner, eid_to_map)
        return self._paint_face_scalar(
            ax, face_vals, seg_vals, plot_coords,
            cmap=cmap, clim=clim, edge_color=edge_color,
            linewidth=linewidth, alpha=alpha, scalar_bar=scalar_bar,
            bar_label=component, title=title,
        )

    # ------------------------------------------------------------------
    # deformed — warp by displacement, optional scalar overlay
    # ------------------------------------------------------------------

    def deformed(
        self,
        *,
        step: int = -1,
        scale: float = 1.0,
        stage: Optional[str] = None,
        ax: Optional["Axes3D"] = None,
        component: Optional[str] = None,
        cmap: str = "viridis",
        clim: Optional[tuple[float, float]] = None,
        deformed_color: str = _COLOR_MESH,
        edge_color: Optional[str] = "k",
        linewidth: float = 0.3,
        ghost: bool = True,
    ) -> "Axes3D":
        """Plot the deformed shape, optionally painted with a scalar.

        ``ghost=True`` (default) overlays the undeformed mesh in light
        grey so the warp is visible. Pass ``component=`` to overlay a
        nodal scalar on the deformed mesh — equivalent to
        ``contour(component, deformed=True, scale=scale)`` plus the
        wireframe ghost.
        """
        _require_mpl()
        ax = self._ensure_ax(ax)

        if component is not None:
            return self.contour(
                component, step=step, stage=stage, ax=ax,
                cmap=cmap, clim=clim, edge_color=edge_color,
                linewidth=linewidth, alpha=1.0, scalar_bar=True,
                deformed=True, scale=scale,
                wireframe=ghost, wireframe_color=_COLOR_GHOST,
            )

        tris, segs, lookup, coords = self._facets()
        deformed_coords = self._deformed_coords(
            coords=coords, scale=scale, step=step, stage=stage,
        )

        if ghost:
            if tris.size:
                ghost_verts = coords[lookup[tris]]
                ax.add_collection3d(Poly3DCollection(
                    ghost_verts, facecolor=(0.0, 0.0, 0.0, 0.0),
                    edgecolor=_COLOR_GHOST,
                    linewidth=max(linewidth * 0.6, 0.2),
                    alpha=0.4,
                ))
            if segs.size:
                ghost_segs = coords[lookup[segs]]
                ax.add_collection3d(Line3DCollection(
                    ghost_segs, colors=_COLOR_GHOST,
                    linewidths=max(linewidth * 0.6, 0.5),
                    alpha=0.4,
                ))

        edge_kwargs: dict[str, Any] = {"linewidth": linewidth}
        edge_kwargs["edgecolor"] = "none" if edge_color is None else edge_color

        if tris.size:
            verts = deformed_coords[lookup[tris]]
            ax.add_collection3d(Poly3DCollection(
                verts, facecolor=deformed_color, alpha=0.85, **edge_kwargs,
            ))
        if segs.size:
            seg_verts = deformed_coords[lookup[segs]]
            ax.add_collection3d(Line3DCollection(
                seg_verts, colors=deformed_color,
                linewidths=max(linewidth * 5, 1.5),
            ))

        ax.set_title(f"deformed × {scale:g} @ step {step}")
        self._autoscale(ax, np.vstack([coords, deformed_coords]))
        return ax

    # ------------------------------------------------------------------
    # history — 2-D node component vs time
    # ------------------------------------------------------------------

    def history(
        self,
        node: int | None = None,
        *,
        component: str,
        point: tuple[float, float, float] | None = None,
        stage: Optional[str] = None,
        ax: Optional[Any] = None,
        label: Optional[str] = None,
        **plot_kwargs,
    ):
        """Plot ``component`` vs ``time`` at a single node (2-D axes).

        Provide either ``node=<id>`` or ``point=<xyz>`` (snaps to
        nearest node). Returns a 2-D ``Axes`` (not 3-D).
        """
        _require_mpl()
        if (node is None) == (point is None):
            raise ValueError(
                "history: provide exactly one of node= or point=."
            )

        if point is not None:
            slab = self._r.nodes.nearest_to(
                point, component=component, stage=stage,
            )
        else:
            slab = self._r.nodes.get(
                ids=[int(node)], component=component, stage=stage,
            )

        values = np.asarray(slab.values)
        if values.size == 0 or values.shape[1] == 0:
            raise RuntimeError(
                f"history: no data for component {component!r} at the "
                f"requested node."
            )
        if values.shape[1] != 1:
            raise RuntimeError(
                f"history: expected 1 node, got {values.shape[1]}."
            )
        series = values[:, 0]
        time = np.asarray(slab.time)

        if ax is None:
            fig, ax = plt.subplots(figsize=self._figsize)

        nid = int(slab.node_ids[0])
        if label is None:
            label = f"{component} @ N{nid}"
        ax.plot(time, series, label=label, **plot_kwargs)
        ax.set_xlabel("time")
        ax.set_ylabel(component)
        ax.legend()
        ax.grid(True, alpha=0.3)
        return ax

    # ------------------------------------------------------------------
    # vector_glyph — generic vector field arrows
    # ------------------------------------------------------------------

    def vector_glyph(
        self,
        prefix: str,
        *,
        step: int = -1,
        stage: Optional[str] = None,
        ax: Optional["Axes3D"] = None,
        color: str = _COLOR_REACTION,
        scale: Optional[float] = None,
        target_frac: float = 0.07,
        zero_tol: float = 1e-3,
        arrow_length_ratio: float = 0.3,
        linewidth: float = 1.0,
        with_mesh: bool = True,
        deformed: bool = False,
        deform_scale: float = 1.0,
        label: Optional[str] = None,
    ) -> "Axes3D":
        """Draw arrows at every node where the ``(x,y,z)`` triple is non-zero.

        Reads ``f"{prefix}_x"`` / ``f"{prefix}_y"`` / ``f"{prefix}_z"``
        as a vector field. Common prefixes:
        ``"displacement"``, ``"velocity"``, ``"reaction_force"``,
        ``"force"``, ``"acceleration"``.

        Parameters
        ----------
        prefix
            Component prefix (without the trailing ``_x``).
        scale
            Multiplier applied to raw vector lengths before drawing. If
            ``None``, auto-scaled so the longest arrow is
            ``target_frac × bbox_diagonal``.
        zero_tol
            Drop nodes whose magnitude is below ``zero_tol × max_mag``.
            Filters interior nodes from reaction-style fields where
            most rows are zero.
        with_mesh
            If ``True`` (default), overlays a faint undeformed mesh so
            the arrows have spatial context. Pass ``False`` to suppress.
        deformed, deform_scale
            Anchor the arrows at the deformed-position nodes.
        """
        _require_mpl()
        ax = self._ensure_ax(ax)

        fem = _require_fem(self._r, "vector_glyph")
        coords = np.asarray(fem.nodes.coords, dtype=np.float64)

        # Read vector triple component-wise. Missing components → zeros.
        vec = np.zeros((coords.shape[0], 3), dtype=np.float64)
        avail = self._r.nodes.available_components(stage=stage)
        comps = [f"{prefix}_x", f"{prefix}_y", f"{prefix}_z"]
        present = [c for c in comps if c in avail]
        if not present:
            raise RuntimeError(
                f"vector_glyph: no components matching {prefix!r} for "
                f"this stage. Available prefixes derive from: {avail!r}"
            )
        for axis, name in enumerate(comps):
            if name not in avail:
                continue
            comp_vals = self._read_node_scalars(name, step=step, stage=stage)
            comp_vals = np.where(np.isfinite(comp_vals), comp_vals, 0.0)
            vec[:, axis] = comp_vals

        # Anchor points: undeformed or deformed substrate.
        if deformed:
            anchors = self._deformed_coords(
                coords=coords, scale=deform_scale, step=step, stage=stage,
            )
        else:
            anchors = coords

        # Filter low-magnitude rows (otherwise mpl renders zero-length
        # quivers as ugly dots at every interior node).
        anchors_f, vec_f = filter_significant(
            anchors, vec, zero_tol=zero_tol,
        )

        if with_mesh:
            self._draw_ghost_mesh(ax, deformed=deformed,
                                  deform_scale=deform_scale,
                                  step=step, stage=stage)

        if vec_f.size == 0:
            ax.set_title(f"{prefix} (no significant vectors @ step {step})")
            self._autoscale(ax, anchors)
            return ax

        diag = model_diagonal(coords)
        if scale is None:
            scale = auto_arrow_scale(vec_f, diag, target_frac=target_frac)

        scaled = vec_f * float(scale)
        ax.quiver(
            anchors_f[:, 0], anchors_f[:, 1], anchors_f[:, 2],
            scaled[:, 0], scaled[:, 1], scaled[:, 2],
            length=1.0, normalize=False, color=color,
            arrow_length_ratio=arrow_length_ratio, linewidth=linewidth,
            label=label,
        )

        ax.set_title(label or f"{prefix} @ step {step}")
        # Autoscale on union of mesh + arrow tips so arrows aren't clipped.
        tips = anchors_f + scaled
        self._autoscale(ax, np.vstack([coords, tips]))
        return ax

    # ------------------------------------------------------------------
    # reactions — force arrows at supports (thin wrapper over vector_glyph)
    # ------------------------------------------------------------------

    def reactions(
        self,
        *,
        step: int = -1,
        stage: Optional[str] = None,
        ax: Optional["Axes3D"] = None,
        color: str = _COLOR_REACTION,
        scale: Optional[float] = None,
        target_frac: float = 0.07,
        zero_tol: float = 1e-3,
        arrow_length_ratio: float = 0.3,
        linewidth: float = 1.5,
        with_mesh: bool = True,
        deformed: bool = False,
        deform_scale: float = 1.0,
    ) -> "Axes3D":
        """Force arrows at constrained nodes.

        Reads the ``reaction_force_x/y/z`` triple. **Reaction moments
        are not drawn** — matplotlib has no curved-arrow primitive
        and a straight arrow would be physically misleading. Use the
        interactive viewer for moment glyphs.
        """
        return self.vector_glyph(
            "reaction_force",
            step=step, stage=stage, ax=ax, color=color, scale=scale,
            target_frac=target_frac, zero_tol=zero_tol,
            arrow_length_ratio=arrow_length_ratio, linewidth=linewidth,
            with_mesh=with_mesh, deformed=deformed,
            deform_scale=deform_scale,
            label=f"reactions @ step {step}",
        )

    # ------------------------------------------------------------------
    # loads — applied nodal force arrows from the broker (static)
    # ------------------------------------------------------------------

    def loads(
        self,
        *,
        pattern: Optional[str] = None,
        ax: Optional["Axes3D"] = None,
        color: str = _COLOR_LOAD,
        scale: Optional[float] = None,
        target_frac: float = 0.07,
        arrow_length_ratio: float = 0.3,
        linewidth: float = 1.5,
        with_mesh: bool = True,
    ) -> "Axes3D":
        """Applied nodal load arrows from ``fem.nodes.loads``.

        Reads broker-resolved nodal load records (no time evolution —
        the broker stores reference magnitudes only). If ``pattern``
        is ``None``, draws every pattern stacked with one color per
        pattern; pass a name to filter.

        Moments are skipped (matplotlib has no curved arrow). Records
        with no ``force_xyz`` are dropped silently.
        """
        _require_mpl()
        ax = self._ensure_ax(ax)

        fem = _require_fem(self._r, "loads")

        loads_composite = getattr(fem.nodes, "loads", None)
        if loads_composite is None or not hasattr(loads_composite, "patterns"):
            raise RuntimeError(
                "loads: bound FEMData has no nodes.loads composite. "
                "Loads are only available on session-side FEMData; "
                "the embedded MPCO snapshot omits them."
            )

        all_patterns = list(loads_composite.patterns())
        if pattern is not None:
            if pattern not in all_patterns:
                raise KeyError(
                    f"Pattern {pattern!r} not found. Available: "
                    f"{all_patterns!r}"
                )
            patterns_to_draw = [pattern]
        else:
            patterns_to_draw = all_patterns

        if with_mesh:
            self._draw_ghost_mesh(
                ax, deformed=False, deform_scale=1.0, step=0, stage=None,
            )

        coords = np.asarray(fem.nodes.coords, dtype=np.float64)
        all_ids = np.asarray(fem.nodes.ids, dtype=np.int64)
        max_id = int(all_ids.max()) if all_ids.size else 0
        id_to_idx = np.full(max_id + 1, -1, dtype=np.int64)
        id_to_idx[all_ids] = np.arange(all_ids.size, dtype=np.int64)

        diag = model_diagonal(coords)

        # Pre-collect everything so auto-scale spans all patterns.
        per_pattern: list[tuple[str, ndarray, ndarray]] = []
        global_vecs: list[ndarray] = []
        for pat in patterns_to_draw:
            recs = list(loads_composite.by_pattern(pat))
            anchors = []
            vecs = []
            for r in recs:
                if r.force_xyz is None:
                    continue
                idx = id_to_idx[int(r.node_id)] if r.node_id <= max_id else -1
                if idx < 0:
                    continue
                anchors.append(coords[idx])
                vecs.append(np.asarray(r.force_xyz, dtype=np.float64))
            if not anchors:
                continue
            anchor_arr = np.vstack(anchors)
            vec_arr = np.vstack(vecs)
            per_pattern.append((pat, anchor_arr, vec_arr))
            global_vecs.append(vec_arr)

        if not per_pattern:
            ax.set_title("loads (no force vectors found)")
            self._autoscale(ax, coords)
            return ax

        if scale is None:
            stacked = np.vstack(global_vecs)
            scale = auto_arrow_scale(stacked, diag, target_frac=target_frac)

        # Color cycle when drawing >1 pattern. Single pattern uses the
        # explicit ``color=`` argument.
        if len(per_pattern) == 1:
            cycle = [color]
        else:
            cycle = [
                f"C{i}" for i in range(len(per_pattern))
            ]

        all_tips: list[ndarray] = []
        for (pat, anchor_arr, vec_arr), c in zip(per_pattern, cycle):
            scaled = vec_arr * float(scale)
            ax.quiver(
                anchor_arr[:, 0], anchor_arr[:, 1], anchor_arr[:, 2],
                scaled[:, 0], scaled[:, 1], scaled[:, 2],
                length=1.0, normalize=False, color=c,
                arrow_length_ratio=arrow_length_ratio, linewidth=linewidth,
                label=pat,
            )
            all_tips.append(anchor_arr + scaled)

        if len(per_pattern) > 1:
            ax.legend(loc="upper right", fontsize=8)
        title_pat = pattern if pattern else "all patterns"
        ax.set_title(f"loads — {title_pat}")
        self._autoscale(ax, np.vstack([coords, *all_tips]))
        return ax

    # ------------------------------------------------------------------
    # line_force — beam internal-force / strain diagrams along length
    # ------------------------------------------------------------------

    def line_force(
        self,
        component: str,
        *,
        step: int = -1,
        stage: Optional[str] = None,
        ax: Optional["Axes3D"] = None,
        ids: Optional[Any] = None,
        pg: Optional[str] = None,
        label: Optional[str] = None,
        scale: Optional[float] = None,
        target_frac: float = 0.10,
        axis: Optional[str] = None,
        color: str = "#2C4A6E",
        fill_alpha: float = 0.45,
        edge_linewidth: float = 1.2,
        with_mesh: bool = True,
    ) -> "Axes3D":
        """Beam internal-force / strain diagram along element length.

        Reads ``results.elements.line_stations`` for the selected
        elements (default: all beams in the file) and renders the
        classic envelope-plus-fill diagram in 3-D, oriented in each
        beam's local frame.

        Parameters
        ----------
        component
            Canonical line-station component:
            ``"axial_force"``, ``"shear_y"``, ``"shear_z"``,
            ``"torsion"``, ``"bending_moment_y"``, ``"bending_moment_z"``,
            or the conjugate strains (``"axial_strain"`` …).
        ids, pg, label
            Beam selection. At most one. Default: all beam elements
            with line-station data.
        scale
            Visual scale; maps the largest absolute station value to
            ``target_frac × bbox_diagonal``. Override for fixed scale
            across multiple figures.
        axis
            Force the fill axis: ``"y"`` / ``"z"`` (local-frame).
            ``None`` (default) chooses automatically per component
            (e.g. ``shear_y`` → local y, ``axial_force`` → local z).
        """
        _require_mpl()
        ax = self._ensure_ax(ax)

        fem = _require_fem(self._r, "line_force")
        coords = np.asarray(fem.nodes.coords, dtype=np.float64)
        all_ids = np.asarray(fem.nodes.ids, dtype=np.int64)
        max_id = int(all_ids.max()) if all_ids.size else 0
        id_to_idx = np.full(max_id + 1, -1, dtype=np.int64)
        id_to_idx[all_ids] = np.arange(all_ids.size, dtype=np.int64)

        composite = self._r.elements.line_stations
        slab = composite.get(
            component=component, time=step, stage=stage,
            ids=ids, pg=pg, label=label,
        )
        if slab.values.size == 0 or slab.element_index.size == 0:
            raise RuntimeError(
                f"line_force: no line-station data for component "
                f"{component!r} (selector empty?)."
            )

        slab_eids = np.asarray(slab.element_index, dtype=np.int64)
        slab_xi = np.asarray(slab.station_natural_coord, dtype=np.float64)
        slab_vals = np.asarray(slab.values[0], dtype=np.float64)
        # Recorder beam frame (true cross-section roll), per row, or None.
        slab_quat = (
            None if slab.local_axes_quaternion is None
            else np.asarray(slab.local_axes_quaternion, dtype=np.float64)
        )

        endpoints = build_eid_to_endpoints(fem)
        axis_name = fill_axis_for(component, axis)

        # Auto-scale across all stations.
        max_abs = float(np.max(np.abs(slab_vals))) if slab_vals.size else 0.0
        if max_abs <= 0.0:
            ax.set_title(f"{component} (all zero @ step {step})")
            if with_mesh:
                self._draw_ghost_mesh(
                    ax, deformed=False, deform_scale=1.0,
                    step=step, stage=stage,
                )
            self._autoscale(ax, coords)
            return ax

        diag = model_diagonal(coords)
        if scale is None:
            scale = target_frac * diag / max_abs

        if with_mesh:
            self._draw_ghost_mesh(
                ax, deformed=False, deform_scale=1.0,
                step=step, stage=stage,
            )

        # Per-beam render: envelope polyline + filled trapezoidal patches.
        unique_eids = np.unique(slab_eids)
        env_segments: list[ndarray] = []
        fill_polys: list[ndarray] = []
        all_tips: list[ndarray] = []

        for eid in unique_eids:
            eid_int = int(eid)
            if eid_int not in endpoints:
                continue
            i_node, j_node = endpoints[eid_int]
            i_idx = id_to_idx[i_node] if i_node <= max_id else -1
            j_idx = id_to_idx[j_node] if j_node <= max_id else -1
            if i_idx < 0 or j_idx < 0:
                continue
            ci, cj = coords[i_idx], coords[j_idx]
            try:
                x_local, y_local, z_local, _L = compute_local_axes(ci, cj)
            except ValueError:
                continue
            # Prefer the recorder's true frame over the geometric guess when
            # the slab carries a finite quaternion for this element (gives
            # the real cross-section roll; the .mpco path could not).
            if slab_quat is not None:
                qrows = np.where(slab_eids == eid_int)[0]
                if qrows.size and np.all(np.isfinite(slab_quat[qrows[0]])):
                    x_local, y_local, z_local = axes_from_quaternion(
                        slab_quat[qrows[0]],
                    )
            fill_dir = y_local if axis_name == "y" else z_local

            sel = np.where(slab_eids == eid_int)[0]
            order = np.argsort(slab_xi[sel], kind="stable")
            sorted_sel = sel[order]
            sorted_xi = slab_xi[sorted_sel]
            sorted_vals = slab_vals[sorted_sel]
            n = sorted_sel.size
            if n == 0:
                continue

            # Base + top points on this beam.
            base = np.array([
                station_position(ci, cj, float(xi)) for xi in sorted_xi
            ])
            top = base + (sorted_vals * float(scale))[:, None] * fill_dir[None, :]
            all_tips.append(top)

            # Envelope: draw connecting segments along the top points,
            # plus closing segments at each end down to the beam axis.
            if n >= 2:
                for k in range(n - 1):
                    env_segments.append(np.array([top[k], top[k + 1]]))
                    fill_polys.append(np.array([
                        base[k], base[k + 1], top[k + 1], top[k],
                    ]))
            # End closure lines (top → axis at the first/last station).
            env_segments.append(np.array([base[0], top[0]]))
            env_segments.append(np.array([base[-1], top[-1]]))

        if env_segments:
            ax.add_collection3d(Line3DCollection(
                env_segments, colors=color, linewidths=edge_linewidth,
            ))
        if fill_polys:
            poly = Poly3DCollection(
                fill_polys, facecolor=color, alpha=fill_alpha,
                edgecolor="none",
            )
            ax.add_collection3d(poly)

        ax.set_title(f"{component} @ step {step} (scale × {scale:g})")
        union = (
            np.vstack([coords, *all_tips]) if all_tips else coords
        )
        self._autoscale(ax, union)
        return ax

    # ------------------------------------------------------------------
    # fibers — 3-D fiber dot cloud at true section positions
    # ------------------------------------------------------------------

    def fibers(
        self,
        component: str = "fiber_stress",
        *,
        step: int = -1,
        stage: Optional[str] = None,
        ids: Optional[Any] = None,
        pg: Optional[str] = None,
        label: Optional[str] = None,
        gp_indices: Optional[Any] = None,
        ax: Optional["Axes3D"] = None,
        cmap: str = "viridis",
        clim: Optional[tuple[float, float]] = None,
        point_size: float = 20.0,
        scalar_bar: bool = True,
        with_mesh: bool = True,
        title: Optional[str] = None,
    ) -> "Axes3D":
        """3-D fiber dot cloud colored by a fiber component.

        The static counterpart of the interactive ``FiberSectionDiagram``:
        each fiber is placed at its true world position — the beam
        integration station ξ (``FiberSlab.station_natural_coord``; rows
        without one fall back to a uniform spread per element, same as
        the viewer) offset by its section coords ``(y, z)`` in the beam
        frame. The frame is recorder-first (``.ladruno``
        ``MODEL/LOCAL_AXES`` true roll) with the geometric default as
        fallback.

        Parameters
        ----------
        component
            Fiber component (``"fiber_stress"`` / ``"fiber_strain"``).
        ids, pg, label
            Beam selection (at most one). Default: all fiber data.
        gp_indices
            Restrict to specific integration stations per element.
        with_mesh
            Draw the faint ghost mesh under the cloud (default).
        """
        _require_mpl()
        ax = self._ensure_ax(ax)
        fem = _require_fem(self._r, "fibers")

        slab = self._r.elements.fibers.get(
            component=component, time=step, stage=stage,
            ids=ids, pg=pg, label=label, gp_indices=gp_indices,
        )
        if slab.values.size == 0:
            raise RuntimeError(
                f"fibers: no fiber data for component {component!r}. "
                f"Use results.inspect.diagnose({component!r}) to see "
                f"which buckets were checked."
            )

        coords = np.asarray(fem.nodes.coords, dtype=np.float64)
        all_ids = np.asarray(fem.nodes.ids, dtype=np.int64)
        max_id = int(all_ids.max()) if all_ids.size else 0
        id_to_idx = np.full(max_id + 1, -1, dtype=np.int64)
        id_to_idx[all_ids] = np.arange(all_ids.size, dtype=np.int64)
        endpoints = build_eid_to_endpoints(fem)

        # Recorder beam frames (true cross-section roll); non-Ladruno
        # readers raise TypeError → geometric fallback for everything.
        try:
            la = self._r.elements.local_axes(stage=stage)
            recorder_yz = {
                int(eid): (la.y_axis[k], la.z_axis[k])
                for k, eid in enumerate(la.element_ids)
            }
        except TypeError:
            recorder_yz = {}

        slab_eid = np.asarray(slab.element_index, dtype=np.int64)
        slab_gp = np.asarray(slab.gp_index, dtype=np.int64)
        slab_y = np.asarray(slab.y, dtype=np.float64)
        slab_z = np.asarray(slab.z, dtype=np.float64)
        vals = np.asarray(slab.values[0], dtype=np.float64)
        n = slab_eid.size
        slab_xi = (
            np.asarray(slab.station_natural_coord, dtype=np.float64)
            if slab.station_natural_coord is not None
            else np.full(n, np.nan, dtype=np.float64)
        )

        # Per-beam frame + endpoint cache.
        frames: dict[int, tuple[ndarray, ndarray, ndarray, ndarray]] = {}
        gp_counts: dict[int, int] = {}
        for eid in np.unique(slab_eid):
            eid_int = int(eid)
            pair = endpoints.get(eid_int)
            if pair is None:
                continue
            i_idx = id_to_idx[pair[0]] if pair[0] <= max_id else -1
            j_idx = id_to_idx[pair[1]] if pair[1] <= max_id else -1
            if i_idx < 0 or j_idx < 0:
                continue
            ci, cj = coords[i_idx], coords[j_idx]
            try:
                _, y_local, z_local, _ = compute_local_axes(ci, cj)
            except ValueError:
                continue
            rec = recorder_yz.get(eid_int)
            if rec is not None:
                y_local, z_local = rec
            frames[eid_int] = (ci, cj, y_local, z_local)
            mask = slab_eid == eid
            gp_counts[eid_int] = int(slab_gp[mask].max() + 1)

        pts = np.zeros((n, 3), dtype=np.float64)
        valid = np.zeros(n, dtype=bool)
        for k in range(n):
            eid_int = int(slab_eid[k])
            frame = frames.get(eid_int)
            if frame is None:
                continue
            ci, cj, y_local, z_local = frame
            xi = float(slab_xi[k])
            if not np.isfinite(xi):
                n_gp = gp_counts.get(eid_int, 1)
                xi = (
                    0.0 if n_gp <= 1
                    else -1.0 + 2.0 * float(slab_gp[k]) / (n_gp - 1)
                )
            base = station_position(ci, cj, xi)
            pts[k] = base + slab_y[k] * y_local + slab_z[k] * z_local
            valid[k] = True

        if not valid.any():
            raise RuntimeError(
                "fibers: no fiber could be placed (parent beams missing "
                "from the bound FEMData?)."
            )
        pts = pts[valid]
        vals = vals[valid]

        if with_mesh:
            self._draw_ghost_mesh(
                ax, deformed=False, deform_scale=1.0,
                step=step, stage=stage,
            )

        vmin, vmax = (clim if clim is not None else (None, None))
        sc = ax.scatter(
            pts[:, 0], pts[:, 1], pts[:, 2],
            c=vals, cmap=cmap, s=point_size, vmin=vmin, vmax=vmax,
            depthshade=False,
        )
        if scalar_bar:
            cbar = ax.figure.colorbar(sc, ax=ax, shrink=0.6, pad=0.05)
            cbar.set_label(component)

        if title is None:
            title = f"{component} fibers @ step {step}"
        ax.set_title(title)
        self._autoscale(ax, np.vstack([coords, pts]))
        return ax

    # ------------------------------------------------------------------
    # energy — Ladruno energy-balance time history (-G energy)
    # ------------------------------------------------------------------

    def energy(
        self,
        *,
        region: Optional[int] = None,
        stage: Optional[str] = None,
        ax: Optional[Any] = None,
        title: Optional[str] = None,
    ) -> Any:
        """Plot the energy-balance time history (Ladruno ``-G energy``).

        One line per closure component (``KE`` / ``IE`` / ``DW`` / ``ULW``
        / ``RES``) on the energy axis, and ``ERR`` — the normalized
        balance error %, the headline solution-quality diagnostic for
        explicit runs — dashed on a twin axis.

        Parameters
        ----------
        region
            ``None`` (default) plots the whole-domain balance; an
            OpenSees region tag plots that region's balance.
        ax
            Existing **2-D** axes to draw into (this is a time-history
            plot, not a mesh render). ``None`` creates a new figure.

        Raises the underlying :meth:`Results.energy` errors —
        ``TypeError`` on non-Ladruno results, ``ValueError`` if energy
        was not recorded / the region is unknown.
        """
        _require_mpl()
        df = self._r.energy(region=region, stage=stage)
        if ax is None:
            _, ax = plt.subplots(figsize=self._figsize)
        t = np.asarray(df.index.to_numpy(), dtype=np.float64)
        handles: list[Any] = []
        for col in df.columns:
            if col == "ERR":
                continue
            (h,) = ax.plot(t, np.asarray(df[col].to_numpy()), label=col)
            handles.append(h)
        ax.set_xlabel("time")
        ax.set_ylabel("energy")
        if "ERR" in df.columns:
            ax_err = ax.twinx()
            (h,) = ax_err.plot(
                t, np.asarray(df["ERR"].to_numpy()),
                label="ERR [%]", color="0.35", linestyle="--",
            )
            handles.append(h)
            ax_err.set_ylabel("ERR [%]")
        ax.legend(handles=handles, loc="best")
        if title is None:
            title = "energy balance" + (
                "" if region is None else f" (region {region})"
            )
        ax.set_title(title)
        return ax

    # ------------------------------------------------------------------
    # cracks — projected smeared-crack map (ASDConcrete3D crackPattern)
    # ------------------------------------------------------------------

    def cracks(
        self,
        *,
        step: int = -1,
        stage: Optional[str] = None,
        plane: str = "xz",
        ids: Optional[Any] = None,
        pg: Optional[str] = None,
        label: Optional[str] = None,
        selection: Optional[str] = None,
        min_opening: float = 0.0,
        half_length: Optional[float] = None,
        linewidths: tuple[float, float] = (0.6, 3.0),
        outline: bool = True,
        ax: Optional[Any] = None,
        cmap: str = "inferno_r",
        clim: Optional[tuple[float, float]] = None,
        scalar_bar: bool = True,
        title: Optional[str] = None,
    ) -> Any:
        """Projected crack map: one segment per open crack per Gauss point.

        Reads the crack vectors ``crack_c{1,2,3}_{x,y,z}`` (recorded as
        ``material.crackPattern`` on an ASDConcrete3D model): at every
        Gauss point, up to three vectors along the crack normals, each
        as long as that crack's opening (cracking strain x the element's
        characteristic length). Each crack is drawn on the ``plane``
        view as a segment through the Gauss point running across its
        projected normal — the trace of the crack plane — with colour
        and line width scaled by the opening.

        Parameters
        ----------
        step, stage
            The instant to draw (``step`` indexes the stage's steps;
            ``-1``, the default, is the last).
        plane
            Two world axes, horizontal first: ``"xz"`` (default, a side
            view of a beam spanning x with z up), ``"yz"``, ``"xy"``…
        ids, pg, label, selection
            Element selection (at most one); default every element that
            recorded crack vectors.
        min_opening
            Cracks narrower than this (in model length units) are not
            drawn — the hairline threshold.
        half_length
            Half a segment's length. ``None`` picks 0.4 x the typical
            projected Gauss-point spacing, so neighbours do not touch.
        linewidths
            ``(thinnest, thickest)`` line width, mapped linearly from 0
            to the largest drawn opening.
        outline
            Draw the projected outline of every selected element faintly
            under the cracks.
        ax
            Existing **2-D** axes. ``None`` creates a new figure.
        cmap, clim, scalar_bar
            Colour by opening; ``clim=None`` spans ``min_opening`` to
            the largest drawn opening.

        Returns the axes. A step with no crack above ``min_opening``
        draws the outline only (the map of an uncracked member is a
        valid answer).
        """
        _require_mpl()
        from matplotlib.collections import LineCollection, PolyCollection

        from ._cracks import (
            CRACK_VECTOR_COMPONENTS,
            convex_hull_2d,
            crack_segments,
            default_half_length,
            parse_plane,
        )

        axes_hv = parse_plane(plane)
        fem = _require_fem(self._r, "cracks")
        gauss = self._r.elements.gauss
        stored = set(gauss.available_components(stage=stage))
        missing = [c for c in CRACK_VECTOR_COMPONENTS if c not in stored]
        if missing:
            raise RuntimeError(
                f"cracks: the crack vectors {missing} are not in this "
                f"result. Record 'material.crackPattern' on the concrete "
                f"elements (ASDConcrete3D) to draw a crack map."
            )
        slabs = [
            gauss.get(
                component=c, time=step, stage=stage,
                ids=ids, pg=pg, label=label, selection=selection,
            )
            for c in CRACK_VECTOR_COMPONENTS
        ]
        # The nine columns come from one bucket, so their Gauss points
        # line up; check rather than assume, since a mis-pairing would
        # draw a wrong map without any error.
        first = slabs[0]
        for s in slabs[1:]:
            if not (np.array_equal(s.element_index, first.element_index)
                    and np.allclose(s.natural_coords, first.natural_coords)):
                raise RuntimeError(
                    f"cracks: {s.component} does not cover the same Gauss "
                    f"points as {first.component}; the crack vectors "
                    f"cannot be paired."
                )
        n_gp = first.element_index.size
        vectors = np.stack(
            [np.asarray(s.values[0], dtype=np.float64) for s in slabs],
            axis=1,
        ).reshape(n_gp, 3, 3)
        points = first.global_coords(fem)
        h, v = axes_hv
        if half_length is None:
            half_length = default_half_length(points[:, [h, v]])
        segments, openings = crack_segments(
            points, vectors, plane=axes_hv,
            min_opening=float(min_opening), half_length=float(half_length),
        )

        if ax is None:
            _, ax = plt.subplots(figsize=self._figsize)

        drawn = [points[:, [h, v]]]
        if outline:
            wanted = set(int(e) for e in np.unique(first.element_index))
            coords = np.asarray(fem.nodes.coords, dtype=np.float64)
            nid_to_row = {
                int(n): k for k, n in enumerate(np.asarray(fem.nodes.ids))
            }
            polys = []
            for group in fem.elements:
                g_ids = np.asarray(group.ids, dtype=np.int64)
                conn = np.asarray(group.connectivity, dtype=np.int64)
                for k, eid in enumerate(g_ids):
                    if int(eid) not in wanted:
                        continue
                    rows = [nid_to_row[int(n)] for n in conn[k]
                            if int(n) in nid_to_row]
                    if len(rows) >= 2:
                        polys.append(convex_hull_2d(coords[rows][:, [h, v]]))
            if polys:
                ax.add_collection(PolyCollection(
                    polys, facecolors="none", edgecolors=_COLOR_GHOST,
                    linewidths=0.4,
                ))
                drawn.extend(polys)

        top = float(openings.max()) if openings.size else 0.0
        if openings.size:
            lo, hi = linewidths
            lines = LineCollection(
                segments, array=openings, cmap=cmap,
                linewidths=lo + (hi - lo) * openings / top,
            )
            lines.set_clim(*(
                clim if clim is not None else (float(min_opening), top)
            ))
            ax.add_collection(lines)
            if scalar_bar:
                ax.figure.colorbar(lines, ax=ax, label="crack opening")
            drawn.append(segments.reshape(-1, 2))

        allpts = np.vstack(drawn)
        lo_xy, hi_xy = allpts.min(axis=0), allpts.max(axis=0)
        pad = 0.03 * float((hi_xy - lo_xy).max() or 1.0)
        ax.set_xlim(lo_xy[0] - pad, hi_xy[0] + pad)
        ax.set_ylim(lo_xy[1] - pad, hi_xy[1] + pad)
        ax.set_aspect("equal")
        names = "xyz"
        ax.set_xlabel(names[h])
        ax.set_ylabel(names[v])
        if title is None:
            t = float(first.time[0]) if first.time.size else float("nan")
            title = (f"cracks @ step {step} (t = {t:g}), {plane} view, "
                     f"{openings.size} drawn")
        ax.set_title(title)
        return ax

    # ------------------------------------------------------------------
    # layer_cracks — crack lines on the faces of layered shells
    # ------------------------------------------------------------------

    def layer_cracks(
        self,
        *,
        step: int = -1,
        stage: Optional[str] = None,
        plane: str = "xz",
        face: str = "both",
        layers: Optional[Any] = None,
        ids: Optional[Any] = None,
        pg: Optional[str] = None,
        label: Optional[str] = None,
        selection: Optional[str] = None,
        min_opening: float = 0.0,
        half_length: Optional[float] = None,
        deform: float = 0.0,
        color_by: str = "face",
        face_colors: tuple[str, str] = ("#a51c30", "#4a6d8c"),
        linewidths: tuple[float, float] = (0.5, 2.5),
        outline: bool = True,
        ax: Optional[Any] = None,
        cmap: str = "inferno_r",
        clim: Optional[tuple[float, float]] = None,
        scalar_bar: bool = True,
        title: Optional[str] = None,
    ) -> Any:
        """Crack map of layered shells, traced on the shell faces.

        Reads the per-layer crack vectors ``crack_c{1,2,3}_{x,y,z}`` of
        the layers composite (recorded as ``material.fiber.crackPattern``
        on layered shells with ASDConcrete3D layers), takes the OUTER
        concrete layer of each face (or ``layers=``), rotates the vectors
        from the shell frame to the global frame and draws each open
        crack as a segment through its Gauss point along the crack trace
        in the shell plane (across the crack normal), projected on
        ``plane``. See :func:`apeGmsh.results._layer_cracks.layer_crack_map`.

        Parameters
        ----------
        step, stage
            The instant (``-1``, the default, is the last step).
        plane
            Two world axes, horizontal first (``"xz"``: an elevation of a
            wall in the x-z plane; ``"xy"``: a slab plan).
        face
            ``"both"`` (default), ``"plus"`` (face toward the shell's
            ``+e3``) or ``"minus"``. Ignored when ``layers`` is given.
        layers
            Layer indices to draw instead of the outer faces.
        ids, pg, label, selection
            Element selection (at most one); default every layered shell
            that recorded crack vectors.
        min_opening
            Hairline threshold, in model length units.
        half_length
            Half a segment's length; ``None`` = 0.4 x the element's
            Gauss-point pitch.
        deform
            Displacement magnification for the drawn geometry (needs
            ``displacement_*`` nodal results); ``0`` draws undeformed.
        color_by
            ``"face"`` (default): one colour per face, ``face_colors =
            (plus, minus)`` -- the paper's crimson / steel; inner layers
            grey. ``"opening"``: colour by crack width through ``cmap``.
        linewidths
            ``(thinnest, thickest)`` line width, linear in the opening.
        outline
            Draw the projected outline of every shell faintly underneath.
        ax
            Existing **2-D** axes; ``None`` creates a figure.
        cmap, clim, scalar_bar
            Used with ``color_by="opening"``.

        Returns the axes. A step with no open crack draws the outline.
        """
        _require_mpl()
        from matplotlib.collections import LineCollection, PolyCollection

        from .._layer_cracks import layer_crack_map
        from ._cracks import convex_hull_2d, parse_plane

        if color_by not in ("face", "opening"):
            raise ValueError(
                f"color_by={color_by!r}: use 'face' or 'opening'.")
        h, v = parse_plane(plane)
        fem = _require_fem(self._r, "layer_cracks")
        coords = np.asarray(fem.nodes.coords, dtype=np.float64)
        if deform:
            nids = np.asarray(fem.nodes.ids, dtype=np.int64)
            disp = np.zeros_like(coords)
            for k, axis in enumerate("xyz"):
                comp = f"displacement_{axis}"
                if comp not in self._r.nodes.available_components(stage=stage):
                    continue
                ns = self._r.nodes.get(component=comp, time=step, stage=stage)
                row = {int(n): i for i, n in enumerate(nids)}
                for n_id, val in zip(np.asarray(ns.node_ids),
                                     np.asarray(ns.values[0])):
                    i = row.get(int(n_id))
                    if i is not None:
                        disp[i, k] = float(val)
            coords = coords + float(deform) * disp
        cmap_ = layer_crack_map(
            self._r, step=step, stage=stage, face=face, layers=layers,
            ids=ids, pg=pg, label=label, selection=selection,
            min_opening=min_opening, half_length=half_length,
            node_coords=coords if deform else None,
        )

        if ax is None:
            _, ax = plt.subplots(figsize=self._figsize)
        drawn: list[ndarray] = []
        if outline:
            nid_to_row = {
                int(n): k for k, n in enumerate(np.asarray(fem.nodes.ids))
            }
            if cmap_.n_segments:
                wanted = set(int(e) for e in np.unique(cmap_.element_id))
            else:
                wanted = set(
                    int(e) for e in np.unique(self._r.elements.layers.get(
                        component="crack_c1_x", time=step, stage=stage,
                        ids=ids, pg=pg, label=label, selection=selection,
                    ).element_index))
            polys = []
            for group in fem.elements:
                g_ids = np.asarray(group.ids, dtype=np.int64)
                conn = np.asarray(group.connectivity, dtype=np.int64)
                for k, eid in enumerate(g_ids):
                    if int(eid) not in wanted:
                        continue
                    rows = [nid_to_row[int(n)] for n in conn[k]
                            if int(n) in nid_to_row]
                    if len(rows) >= 2:
                        polys.append(convex_hull_2d(coords[rows][:, [h, v]]))
            if polys:
                ax.add_collection(PolyCollection(
                    polys, facecolors="#f2f2f2", edgecolors=_COLOR_GHOST,
                    linewidths=0.4,
                ))
                drawn.extend(polys)

        if cmap_.n_segments:
            seg2 = cmap_.segments[:, :, [h, v]]
            op = cmap_.opening
            top = float(op.max()) or 1.0
            lo_w, hi_w = linewidths
            widths = lo_w + (hi_w - lo_w) * op / top
            if color_by == "face":
                plus, minus = face_colors
                colors = np.where(
                    cmap_.face > 0, plus,
                    np.where(cmap_.face < 0, minus, "0.45"),
                )
                lines = LineCollection(
                    seg2, colors=list(colors), linewidths=widths,
                )
                ax.add_collection(lines)
            else:
                lines = LineCollection(
                    seg2, array=op, cmap=cmap, linewidths=widths,
                )
                lines.set_clim(*(clim if clim is not None
                                 else (float(min_opening), top)))
                ax.add_collection(lines)
                if scalar_bar:
                    ax.figure.colorbar(lines, ax=ax, label="crack opening")
            drawn.append(seg2.reshape(-1, 2))

        if drawn:
            allpts = np.vstack(drawn)
            lo_xy, hi_xy = allpts.min(axis=0), allpts.max(axis=0)
            pad = 0.03 * float((hi_xy - lo_xy).max() or 1.0)
            ax.set_xlim(lo_xy[0] - pad, hi_xy[0] + pad)
            ax.set_ylim(lo_xy[1] - pad, hi_xy[1] + pad)
        ax.set_aspect("equal")
        ax.set_xlabel("xyz"[h])
        ax.set_ylabel("xyz"[v])
        if title is None:
            title = (f"layer cracks @ step {step} (t = {cmap_.time:g}), "
                     f"{plane} view, face={face if layers is None else layers}"
                     f", {cmap_.n_segments} drawn")
        ax.set_title(title)
        return ax

    # ------------------------------------------------------------------
    # node_envelope — recorder-side node extremes (Ladruno -envelope)
    # ------------------------------------------------------------------

    def node_envelope(
        self,
        component: str,
        *,
        measure: str = "absmax",
        stage: Optional[str] = None,
        ax: Optional["Axes3D"] = None,
        cmap: str = "viridis",
        clim: Optional[tuple[float, float]] = None,
        edge_color: Optional[str] = "k",
        linewidth: float = 0.1,
        alpha: float = 1.0,
        scalar_bar: bool = True,
        title: Optional[str] = None,
    ) -> "Axes3D":
        """Paint a recorder-side node envelope on the mesh
        (Ladruno ``-envelope``).

        Colors the undeformed mesh by the per-node time-reduced extreme
        of ``component`` — the peak-response picture a long run recorded
        with ``-envelope`` keeps *instead of* a time series (so
        :meth:`contour` has no step to read there).

        Parameters
        ----------
        component
            Canonical nodal component (``"displacement_x"`` …).
        measure
            ``"absmax"`` (default), ``"min"``, or ``"max"`` — the
            envelope column to paint.

        Raises the underlying :meth:`Results.node_envelope` errors —
        ``TypeError`` on non-Ladruno results, ``ValueError`` if the file
        was not recorded with ``-envelope`` / the component is absent.
        """
        _require_mpl()
        if measure not in ("min", "max", "absmax"):
            raise ValueError(
                f"measure must be 'min', 'max' or 'absmax' (got {measure!r})."
            )
        ax = self._ensure_ax(ax)
        df = self._r.node_envelope(component, stage=stage)
        _, _, _, coords = self._facets()

        all_ids = np.asarray(
            self._r._fem.nodes.ids, dtype=np.int64,    # type: ignore[union-attr]
        )
        node_values = self._scatter_node_values(
            all_ids,
            np.asarray(df.index.to_numpy(), dtype=np.int64),
            np.asarray(df[measure].to_numpy(), dtype=np.float64),
        )
        if title is None:
            title = f"{component} envelope ({measure})"
        return self._paint_node_scalar(
            ax, node_values, coords,
            cmap=cmap, clim=clim, edge_color=edge_color,
            linewidth=linewidth, alpha=alpha, scalar_bar=scalar_bar,
            bar_label=f"{component} ({measure})", title=title,
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _paint_node_scalar(
        self,
        ax: "Axes3D",
        node_values: ndarray,
        plot_coords: ndarray,
        *,
        cmap: str,
        clim: Optional[tuple[float, float]],
        edge_color: Optional[str],
        linewidth: float,
        alpha: float,
        scalar_bar: bool,
        bar_label: str,
        title: str,
    ) -> "Axes3D":
        """Paint a per-node scalar on the mesh (surfaces + 1-D lines).

        Shared by :meth:`contour` (nodal + averaged-gauss paths) and
        :meth:`node_envelope`. ``node_values`` is ``(N,)`` parallel to
        ``fem.nodes.ids``; each facet is colored by the mean of its
        vertex values (matplotlib flat shading).
        """
        tris, segs, lookup, _ = self._facets()
        face_vals = (
            node_values[lookup[tris]].mean(axis=1)
            if tris.size else np.zeros(0, dtype=np.float64)
        )
        seg_vals = (
            node_values[lookup[segs]].mean(axis=1)
            if segs.size else np.zeros(0, dtype=np.float64)
        )
        return self._paint_face_scalar(
            ax, face_vals, seg_vals, plot_coords,
            cmap=cmap, clim=clim, edge_color=edge_color,
            linewidth=linewidth, alpha=alpha, scalar_bar=scalar_bar,
            bar_label=bar_label, title=title,
        )

    def _paint_face_scalar(
        self,
        ax: "Axes3D",
        face_vals: ndarray,
        seg_vals: ndarray,
        plot_coords: ndarray,
        *,
        cmap: str,
        clim: Optional[tuple[float, float]],
        edge_color: Optional[str],
        linewidth: float,
        alpha: float,
        scalar_bar: bool,
        bar_label: str,
        title: str,
    ) -> "Axes3D":
        """Paint per-facet scalars (one value per triangle / segment).

        The discrete-gauss contour feeds element-own facet values
        directly; the nodal paths feed vertex means.
        """
        tris, segs, lookup, _ = self._facets()

        if tris.size == 0 and segs.size == 0:
            raise RuntimeError(
                "no renderable elements in mesh."
            )

        edge_kwargs: dict[str, Any] = {"linewidth": linewidth}
        if edge_color is None:
            edge_kwargs["edgecolor"] = "none"
        else:
            edge_kwargs["edgecolor"] = edge_color

        # Auto-clim across both surfaces and lines so a beam-+-shell
        # mesh shares one colour scale.
        if clim is None:
            stacked = np.concatenate([face_vals, seg_vals]) if (
                face_vals.size or seg_vals.size
            ) else np.array([0.0, 1.0])
            finite = stacked[np.isfinite(stacked)]
            if finite.size == 0:
                clim = (0.0, 1.0)
            else:
                lo, hi = float(finite.min()), float(finite.max())
                if lo == hi:
                    hi = lo + 1.0
                clim = (lo, hi)

        norm = mcolors.Normalize(vmin=clim[0], vmax=clim[1])
        mappable: Any = None    # the artist we hand to colorbar

        if tris.size:
            verts = plot_coords[lookup[tris]]
            coll = Poly3DCollection(verts, alpha=alpha, **edge_kwargs)
            coll.set_array(face_vals)
            coll.set_cmap(cmap)
            coll.set_norm(norm)
            ax.add_collection3d(coll)
            mappable = coll

        if segs.size:
            seg_verts = plot_coords[lookup[segs]]
            line_coll = Line3DCollection(
                seg_verts, linewidths=max(linewidth * 5, 1.5),
            )
            line_coll.set_array(seg_vals)
            line_coll.set_cmap(cmap)
            line_coll.set_norm(norm)
            ax.add_collection3d(line_coll)
            if mappable is None:
                mappable = line_coll

        if scalar_bar and mappable is not None:
            cbar = ax.figure.colorbar(mappable, ax=ax, shrink=0.6, pad=0.05)
            cbar.set_label(bar_label)

        ax.set_title(title)
        self._autoscale(ax, plot_coords)
        return ax

    @staticmethod
    def _own_element_facet_values(
        facets: ndarray,
        owners: ndarray,
        eid_to_map: "dict[int, dict[int, float]]",
    ) -> ndarray:
        """Per-facet value from the owning element's corner values.

        ``facets`` is ``(M, k)`` node IDs with ``owners`` ``(M,)``
        element IDs. The facet value is the mean of the owner's corner
        values at the facet's nodes; NaN where the owner carries no
        gauss data (facet stays uncolored at the clim floor).
        """
        out = np.full(facets.shape[0], np.nan, dtype=np.float64)
        for m in range(facets.shape[0]):
            vmap = eid_to_map.get(int(owners[m]))
            if vmap is None:
                continue
            vals = [vmap.get(int(nid)) for nid in facets[m]]
            if any(v is None for v in vals):
                continue
            out[m] = float(np.mean([v for v in vals if v is not None]))
        return out

    def _ensure_ax(self, ax: Optional["Axes3D"]) -> "Axes3D":
        if ax is not None:
            return ax
        fig = plt.figure(figsize=self._figsize)
        ax = fig.add_subplot(111, projection="3d")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        return ax    # type: ignore[return-value]

    def _draw_ghost_mesh(
        self,
        ax: "Axes3D",
        *,
        deformed: bool,
        deform_scale: float,
        step: int,
        stage: Optional[str],
    ) -> None:
        """Faint wireframe-style mesh under arrow / beam diagrams."""
        try:
            tris, segs, lookup, coords = self._facets()
        except RuntimeError:
            return
        plot_coords = (
            self._deformed_coords(
                coords=coords, scale=deform_scale, step=step, stage=stage,
            )
            if deformed else coords
        )
        if tris.size:
            ax.add_collection3d(Poly3DCollection(
                plot_coords[lookup[tris]],
                facecolor=(0.0, 0.0, 0.0, 0.0),
                edgecolor=_COLOR_GHOST,
                linewidth=0.3, alpha=0.4,
            ))
        if segs.size:
            ax.add_collection3d(Line3DCollection(
                plot_coords[lookup[segs]],
                colors=_COLOR_GHOST, linewidths=0.7, alpha=0.5,
            ))

    def _facets(self) -> tuple[ndarray, ndarray, ndarray, ndarray]:
        return self._facets_full()[:4]

    def _facet_owners(self) -> tuple[ndarray, ndarray]:
        """``(tri_owner, seg_owner)`` element IDs parallel to the facets."""
        full = self._facets_full()
        return full[4], full[5]

    def _facets_full(
        self,
    ) -> tuple[ndarray, ndarray, ndarray, ndarray, ndarray, ndarray]:
        if self._facet_cache is None:
            fem = _require_fem(self._r, "results.plot.*")
            tris, segs, tri_owner, seg_owner = extract_facets_owned(fem)
            lookup, coords = coords_lookup(fem)
            self._facet_cache = (
                tris, segs, lookup, coords, tri_owner, seg_owner,
            )
        return self._facet_cache

    def _read_node_scalars(
        self,
        component: str,
        *,
        step: int,
        stage: Optional[str],
    ) -> ndarray:
        """Read a nodal scalar at one step, scattered into a full-mesh array.

        Returns a ``(N,)`` array parallel to ``fem.nodes.ids`` with NaN
        for nodes the slab didn't carry.
        """
        slab = self._r.nodes.get(component=component, time=step, stage=stage)
        fem = self._r._fem
        all_ids = np.asarray(fem.nodes.ids, dtype=np.int64)    # type: ignore[union-attr]
        return self._scatter_node_values(
            all_ids,
            np.asarray(slab.node_ids, dtype=np.int64),
            np.asarray(slab.values[0], dtype=np.float64),
        )

    @staticmethod
    def _scatter_node_values(
        all_ids: ndarray, node_ids: ndarray, values: ndarray,
    ) -> ndarray:
        """Scatter per-node ``values`` into a ``(N,)`` array parallel to
        ``all_ids``, NaN where ``node_ids`` carries no entry."""
        out = np.full(all_ids.size, np.nan, dtype=np.float64)
        if node_ids.size == 0:
            return out
        max_id = int(max(int(all_ids.max()), int(node_ids.max())))
        idx_lookup = np.full(max_id + 1, -1, dtype=np.int64)
        idx_lookup[all_ids] = np.arange(all_ids.size, dtype=np.int64)
        positions = idx_lookup[node_ids]
        valid = positions >= 0
        out[positions[valid]] = values[valid]
        return out

    def _deformed_coords(
        self,
        *,
        coords: ndarray,
        scale: float,
        step: int,
        stage: Optional[str],
    ) -> ndarray:
        """Return ``coords + scale * displacement`` at the given step."""
        avail = self._r.nodes.available_components(stage=stage)
        comps = [c for c in _DISPLACEMENT_COMPS if c in avail]
        if not comps:
            raise RuntimeError(
                "deformed: no displacement_x/y/z components available "
                f"for this stage. Available: {avail!r}"
            )
        warp = np.zeros_like(coords)
        for axis, name in enumerate(_DISPLACEMENT_COMPS):
            if name not in comps:
                continue
            comp_vals = self._read_node_scalars(name, step=step, stage=stage)
            # NaN → 0 so nodes without disp data simply don't move.
            comp_vals = np.where(np.isfinite(comp_vals), comp_vals, 0.0)
            warp[:, axis] = comp_vals
        return coords + float(scale) * warp

    @staticmethod
    def _autoscale(ax: "Axes3D", coords: ndarray) -> None:
        if coords.size == 0:
            return
        mins = coords.min(axis=0)
        maxs = coords.max(axis=0)
        max_span = float(np.max(maxs - mins))
        if max_span == 0:
            max_span = 1.0
        center = (mins + maxs) / 2.0
        half = max_span / 2.0 * 1.05
        ax.set_xlim(float(center[0] - half), float(center[0] + half))
        ax.set_ylim(float(center[1] - half), float(center[1] + half))
        ax.set_zlim(float(center[2] - half), float(center[2] + half))
        try:
            ax.set_box_aspect((1, 1, 1))
        except Exception:
            pass
