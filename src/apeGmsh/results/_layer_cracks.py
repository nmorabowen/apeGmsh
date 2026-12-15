"""Crack maps of layered shells, traced on the shell faces (pure numpy).

A layered shell whose concrete layers are ASDConcrete3D (wrapped in
``PlateFromPlaneStress``) records ``crackPattern`` PER LAYER
(``material.fiber.crackPattern``, read as the layer components
``crack_c{1,2,3}_{x,y,z}``). At every (surface Gauss point, layer) that
is up to three vectors along the crack normals, each as long as that
crack's opening, written in the LAYER's frame, which is the shell's
section frame (the slab's ``local_axes_quaternion``).

The method (the OZIEL / epistemic-uncertainty paper crack figures):

1. read the crack vectors of the OUTER concrete layers -- per (element,
   GP) the lowest layer index that carries the response is the face
   toward ``-e3`` (``"minus"``), the highest the face toward ``+e3``
   (``"plus"``); or any layers chosen by index;
2. rotate each vector from the shell frame to the global frame;
3. a crack's trace on the shell face runs IN the shell plane, across the
   crack normal: ``t = e3 x unit(n - (n . e3) e3)``. A normal along
   ``e3`` (a crack parallel to the face) has no trace and is skipped;
4. draw one segment per open crack through the Gauss point, on its face
   (offset ``+-`` half the section thickness along ``e3``), as long as a
   fraction of the local Gauss-point pitch ``sqrt(A_e / n_gp)``.

The result is world-space 3-D segments, so the same map feeds the
matplotlib projection (:meth:`ResultsPlot.layer_cracks`) and the 3-D
viewer layer (``LayerCrackDiagram``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterable, Optional

import numpy as np
from numpy import ndarray

if TYPE_CHECKING:
    from .Results import Results

#: The nine per-layer crack-vector components, slot-major.
LAYER_CRACK_COMPONENTS: tuple[str, ...] = tuple(
    f"crack_c{k}_{axis}" for k in (1, 2, 3) for axis in ("x", "y", "z")
)

_FACES = ("both", "plus", "minus")


@dataclass(frozen=True)
class LayerCrackMap:
    """World-space crack segments of one instant.

    ``segments`` is ``(S, 2, 3)``; the other arrays are per segment:
    ``opening`` (the crack's width, model length units), ``face`` (``+1``
    on the ``+e3`` face, ``-1`` on the ``-e3`` face, ``0`` for an inner
    layer chosen by index), ``element_id``, ``gp_index``, ``layer`` and
    the shell ``normal`` (``e3``, unit). ``time`` is the instant's time.
    """
    segments: ndarray
    opening: ndarray
    face: ndarray
    element_id: ndarray
    gp_index: ndarray
    layer: ndarray
    normal: ndarray
    time: float

    @property
    def n_segments(self) -> int:
        return int(self.opening.size)


def quaternion_rows(q: ndarray) -> ndarray:
    """``(n, 4)`` scalar-first quaternions -> ``(n, 3, 3)`` whose ROWS are
    the local x, y, z axes in the global frame.

    The quaternion is the rotation global -> local
    (:func:`apeGmsh.results._shell_geometry.rotation_matrix_to_quaternion`
    of the rows-are-local-axes matrix), so its standard rotation matrix
    is that matrix back.
    """
    q = np.asarray(q, dtype=np.float64).reshape(-1, 4)
    n = np.linalg.norm(q, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        q = q / n
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((q.shape[0], 3, 3), dtype=np.float64)
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - z * w)
    R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w)
    R[:, 2, 1] = 2 * (y * z + x * w)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def _gp_natural_coords(n_corners: int, n_gp: int) -> Optional[ndarray]:
    """Natural coordinates (gmsh reference) of a shell's surface GPs, in
    the recorder's GP order, or ``None`` when no shell rule fits."""
    from apeGmsh.opensees._response_catalog import RESPONSE_CATALOG, IntRule

    if n_corners == 4 and n_gp == 4:
        rule = (IntRule.Quad_GL_2, "ASDShellQ4")
    elif n_corners == 3 and n_gp == 3:
        rule = (IntRule.Triangle_GL_2B, "ASDShellT3")
    elif n_corners == 3 and n_gp == 4:
        rule = (IntRule.Triangle_GL_2C, "ShellDKGT")
    else:
        return None
    lay = RESPONSE_CATALOG.get((rule[1], rule[0], "stress"))
    if lay is None:
        return None
    return np.asarray(lay.natural_coords, dtype=np.float64)


def _element_table(fem: Any, eids: ndarray) -> "dict[int, ndarray]":
    """``{element id: node ids}`` for the wanted elements."""
    want = set(int(e) for e in eids)
    out: dict[int, ndarray] = {}
    for group in fem.elements:
        g_ids = np.asarray(group.ids, dtype=np.int64)
        conn = np.asarray(group.connectivity, dtype=np.int64)
        for k, eid in enumerate(g_ids):
            if int(eid) in want:
                out[int(eid)] = conn[k]
    return out


def _polygon_area(p: ndarray) -> float:
    """Area of a planar-ish polygon ``(n, 3)`` by a fan from vertex 0."""
    if p.shape[0] < 3:
        return 0.0
    acc = np.zeros(3)
    for i in range(1, p.shape[0] - 1):
        acc += np.cross(p[i] - p[0], p[i + 1] - p[0])
    return 0.5 * float(np.linalg.norm(acc))


def layer_crack_map(
    results: "Results",
    *,
    step: int = -1,
    stage: Optional[str] = None,
    face: str = "both",
    layers: "Optional[Iterable[int]]" = None,
    ids: Any = None,
    pg: Any = None,
    label: Any = None,
    selection: Any = None,
    min_opening: float = 0.0,
    half_length: Optional[float] = None,
    offset: Optional[float] = None,
    node_coords: Optional[ndarray] = None,
) -> LayerCrackMap:
    """Trace the crack map of a layered shell at one step.

    Parameters
    ----------
    step, stage
        The instant (``step`` indexes the stage's steps; ``-1`` = last).
    face
        ``"both"`` (default), ``"plus"`` (the outermost carrying layer
        toward ``+e3``) or ``"minus"`` (toward ``-e3``). Ignored when
        ``layers`` is given.
    layers
        Layer indices to draw instead of the outer faces (the section's
        layer numbering; layers that record no crack vectors, e.g. rebar,
        have none). An outer layer keeps its face offset; an inner one
        sits on the mid-surface.
    ids, pg, label, selection
        Element selection (at most one), as on ``results.elements``.
    min_opening
        Cracks narrower than this are not drawn.
    half_length
        Half a segment's length, in model units. ``None`` (default) uses
        0.4 x the element's Gauss-point pitch ``sqrt(A_e / n_gp)``, so
        neighbouring segments do not touch.
    offset
        Distance of a face's segments from the mid-surface along ``e3``.
        ``None`` uses half the summed thickness of the layers that record
        cracks at that Gauss point (the section thickness, less the thin
        rebar layers); ``0.0`` keeps both faces on the mid-surface.
    node_coords
        Node coordinates row-aligned with ``fem.nodes.ids`` to place the
        Gauss points on (e.g. the deformed shape); ``None`` = undeformed.

    Returns a :class:`LayerCrackMap` (possibly with no segments).
    Raises ``RuntimeError`` when the result has no per-layer crack
    vectors.
    """
    from ._composites import _require_fem
    from ._gauss_world_coords import compute_global_coords_from_arrays

    if face not in _FACES:
        raise ValueError(f"face={face!r}: use one of {_FACES}.")
    fem = _require_fem(results, "layer_crack_map")
    assert fem is not None
    lay_c = results.elements.layers
    stored = set(lay_c.available_components(stage=stage))
    missing = [c for c in LAYER_CRACK_COMPONENTS if c not in stored]
    if missing:
        raise RuntimeError(
            f"layer cracks: the per-layer crack vectors {missing} are not "
            f"in this result. Record 'material.fiber.crackPattern' on the "
            f"layered shells (ASDConcrete3D layers) to draw a crack map."
        )
    layer_sel = None if layers is None else sorted({int(k) for k in layers})
    slabs = [
        lay_c.get(
            component=c, time=step, stage=stage, ids=ids, pg=pg,
            label=label, selection=selection,
        )
        for c in LAYER_CRACK_COMPONENTS
    ]
    first = slabs[0]
    for s in slabs[1:]:
        if not (np.array_equal(s.element_index, first.element_index)
                and np.array_equal(s.gp_index, first.gp_index)
                and np.array_equal(s.layer_index, first.layer_index)):
            raise RuntimeError(
                f"layer cracks: {s.component} does not cover the same "
                f"(element, GP, layer) rows as {first.component}; the "
                f"crack vectors cannot be paired."
            )
    t = float(first.time[0]) if first.time.size else float("nan")
    eid = np.asarray(first.element_index, dtype=np.int64)
    gp = np.asarray(first.gp_index, dtype=np.int64)
    lyr = np.asarray(first.layer_index, dtype=np.int64)
    n = eid.size
    empty = LayerCrackMap(
        segments=np.zeros((0, 2, 3)), opening=np.zeros(0),
        face=np.zeros(0, dtype=np.int64), element_id=np.zeros(0, np.int64),
        gp_index=np.zeros(0, np.int64), layer=np.zeros(0, np.int64),
        normal=np.zeros((0, 3)), time=t,
    )
    if n == 0:
        return empty
    local = np.stack(
        [np.asarray(s.values[0], dtype=np.float64) for s in slabs], axis=1,
    ).reshape(n, 3, 3)
    thick = np.asarray(first.thickness, dtype=np.float64)

    # Face of every row: lowest / highest carrying layer at its (e, gp).
    key = eid * (int(gp.max()) + 1) + gp
    order = np.argsort(key, kind="stable")
    k_sorted = key[order]
    starts = np.flatnonzero(np.r_[True, k_sorted[1:] != k_sorted[:-1]])
    lo = np.minimum.reduceat(lyr[order], starts)
    hi = np.maximum.reduceat(lyr[order], starts)
    tsum = np.add.reduceat(np.nan_to_num(thick[order]), starts)
    group = np.empty(n, dtype=np.int64)
    group[order] = np.repeat(np.arange(starts.size), np.diff(np.r_[starts, n]))
    # One carrying layer only: it is both faces; drawn as the plus face.
    face_code = np.zeros(n, dtype=np.int64)
    face_code[lyr == lo[group]] = -1
    face_code[lyr == hi[group]] = 1
    if layer_sel is None:
        keep_row = {
            "both": face_code != 0,
            "plus": face_code == 1,
            "minus": face_code == -1,
        }[face]
    else:
        keep_row = np.isin(lyr, layer_sel)
    if not keep_row.any():
        return empty

    # Frames and GP world positions.
    R = quaternion_rows(np.asarray(first.local_axes_quaternion))
    e3 = R[:, 2, :]
    conn = _element_table(fem, np.unique(eid))
    node_ids = np.asarray(list(fem.nodes.ids), dtype=np.int64)
    coords = (np.asarray(node_coords, dtype=np.float64)
              if node_coords is not None
              else np.asarray(fem.nodes.coords, dtype=np.float64))
    row_of = {int(nid): i for i, nid in enumerate(node_ids)}
    n_gp_e: dict[int, int] = {}
    for e, g in zip(eid.tolist(), gp.tolist()):
        n_gp_e[e] = max(n_gp_e.get(e, 0), g + 1)
    natural = np.full((n, 2), np.nan)
    pitch = np.full(n, np.nan)
    centroid = np.full((n, 3), np.nan)
    for e in np.unique(eid).tolist():
        nodes = conn.get(int(e))
        if nodes is None:
            continue
        pts = np.array([coords[row_of[int(x)]] for x in nodes
                        if int(x) in row_of])
        n_corner = 4 if pts.shape[0] in (4, 8, 9) else 3
        corners = pts[:n_corner]
        rows = eid == e
        pitch[rows] = np.sqrt(_polygon_area(corners) / max(n_gp_e[e], 1))
        centroid[rows] = corners.mean(axis=0)
        nat = _gp_natural_coords(n_corner, n_gp_e[e])
        if nat is not None:
            natural[rows] = nat[np.clip(gp[rows], 0, nat.shape[0] - 1)]
    placed = np.all(np.isfinite(natural), axis=1)
    world = centroid.copy()
    if placed.any():
        world[placed] = compute_global_coords_from_arrays(
            eid[placed], natural[placed], fem, node_coords_override=node_coords,
        )
    bad = ~np.all(np.isfinite(world), axis=1)
    world[bad] = centroid[bad]

    if offset is None:
        off = 0.5 * tsum[group]
    else:
        off = np.full(n, float(offset))
    centre = world + (face_code * off)[:, None] * e3

    # Rotate to global, then trace each of the three slots.
    vec = np.einsum("nki,nij->nkj", local, R)            # local @ R
    opening = np.linalg.norm(vec, axis=2)                # (n, 3)
    n_in = vec - np.einsum("nk,ni->nki", np.einsum("nkj,nj->nk", vec, e3), e3)
    proj = np.linalg.norm(n_in, axis=2)
    keep = (
        keep_row[:, None] & (opening > 0.0)
        & (opening >= float(min_opening)) & (proj > 1e-9 * opening)
        & np.isfinite(centre).all(axis=1)[:, None]
    )
    r_idx, k_idx = np.nonzero(keep)
    if r_idx.size == 0:
        return empty
    nrm = n_in[r_idx, k_idx] / proj[r_idx, k_idx][:, None]
    tangent = np.cross(e3[r_idx], nrm)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    h = (np.full(r_idx.size, float(half_length)) if half_length is not None
         else 0.4 * np.nan_to_num(pitch[r_idx], nan=0.0))
    c = centre[r_idx]
    segments = np.stack(
        [c - h[:, None] * tangent, c + h[:, None] * tangent], axis=1,
    )
    return LayerCrackMap(
        segments=segments,
        opening=opening[r_idx, k_idx],
        face=face_code[r_idx],
        element_id=eid[r_idx],
        gp_index=gp[r_idx],
        layer=lyr[r_idx],
        normal=e3[r_idx],
        time=t,
    )
