"""The 2D dual-mesher: ``tri3`` and ``quad4`` cells to rigid blocks (ADR 0146 D2).

It reads a ``FEMData`` and nothing else. It refuses cells it cannot turn into
sound blocks and never repairs them.
"""
from __future__ import annotations

import math
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, NoReturn

import numpy as np

from ._graph import AEMMeshWarning, BlockGraph
from ._pairs import box_pairs, expand_ranges
from ._rebar2d import bar_crossings

if TYPE_CHECKING:
    from apeGmsh.mesh.FEMData import FEMData

_CELL_TYPES = ("tri3", "quad4")

# Lengths below are fractions of the local face length, so no result depends on
# the unit system.
_BOND_TOL = 1e-6   # faces closer than this touch
_BOND_COS = 1.0 - 1e-6  # and are parallel within 0.08 degrees
_GAP_WARN = 1e-2   # unbonded faces closer than this are reported
# The least shape measure of a cell: the smaller of area / diameter**2 and
# shortest edge / diameter. An equilateral triangle has 0.43, a 1:20 brick 0.05.
MIN_SHAPE = 0.01
_REGULAR_DEG = 1.0  # centroid lines within this angle of the normal are regular
# Faces of a block this far apart cross. 45 degrees does not count, and the
# tenth keeps rounding in the mesh coordinates from deciding.
_CROSSED_DEG = 45.1


@dataclass(frozen=True)
class AEMRegion:
    """Cells that become blocks: a label or physical group, and its properties."""

    target: str
    material: str
    """Label of the matrix material, resolved when the model is emitted."""
    density: float
    thickness: float


@dataclass(frozen=True)
class AEMBar:
    """A reinforcing bar, as a polyline of two or more points."""

    points: Sequence[Sequence[float]]
    area: float
    material: str
    name: str = ""


def _refuse(code: str, what: str, cells: Iterable[object]) -> NoReturn:
    names = [str(c) for c in cells]
    more = f" and {len(names) - 10} more" if len(names) > 10 else ""
    raise ValueError(f"AEM.{code}: {what}: {', '.join(names[:10])}{more}")


def _cross(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def _positive(value: float, what: str) -> float:
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"{what} must be finite and > 0, got {value}")
    return float(value)


def _group_ids(fem: FEMData, name: str, *, cells: bool) -> set[int] | None:
    """Ids of the 2D cells, or of the nodes, in a label or physical group."""
    side = fem.elements if cells else fem.nodes
    for groups in (side.labels, side.physical):
        try:
            ids = groups.element_ids(name, dim=2) if cells else groups.node_ids(name)
        except (KeyError, ValueError):
            continue
        return {int(i) for i in ids}
    return None


def _collect_cells(
    fem: FEMData, regions: Sequence[AEMRegion],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cell ids, corner node ids (a triangle repeats its last), is-triangle, regions; by id."""
    region_of: dict[int, int] = {}
    for r, region in enumerate(regions):
        ids = _group_ids(fem, region.target, cells=True)
        if not ids:
            raise ValueError(f"AEM region {region.target!r} names no 2D cells")
        shared = ids & region_of.keys()
        if shared:
            _refuse("SHARED_CELL", "cells in more than one AEM region", sorted(shared))
        region_of.update(dict.fromkeys(ids, r))

    wanted = np.fromiter(region_of, dtype=np.int64, count=len(region_of))
    all_ids, all_nodes, all_tri = [], [], []
    for group in fem.elements:
        if group.dim != 2:
            continue
        mask = np.isin(group.ids, wanted)
        if not mask.any():
            continue
        if group.type_name not in _CELL_TYPES:
            _refuse("CELL_TYPE", f"{group.type_name} cells cannot be blocks, only "
                    f"{' and '.join(_CELL_TYPES)}", group.ids[mask])
        conn = group.connectivity[mask]
        all_ids.append(group.ids[mask])
        all_nodes.append(conn[:, [0, 1, 2, 2]] if conn.shape[1] == 3 else conn)
        all_tri.append(np.full(len(conn), conn.shape[1] == 3))
    cells = np.concatenate(all_ids)
    order = np.argsort(cells)
    cells = cells[order]
    region = np.array([region_of[int(c)] for c in cells], dtype=np.int64)
    return cells, np.concatenate(all_nodes)[order], np.concatenate(all_tri)[order], region


def _check_shape(
    cells: np.ndarray, quads: np.ndarray, triangle: np.ndarray, area: np.ndarray,
) -> None:
    """Refuse cells that are not convex, or too thin."""
    edges = np.roll(quads, -1, axis=1) - quads
    length = np.linalg.norm(edges, axis=2)
    diameter = np.maximum(length.max(axis=1), np.maximum(
        np.linalg.norm(quads[:, 2] - quads[:, 0], axis=1),
        np.linalg.norm(quads[:, 3] - quads[:, 1], axis=1)))
    turn = _cross(edges, np.roll(edges, -1, axis=1))
    concave = turn.min(axis=1) < -1e-9 * diameter**2
    if concave.any():
        _refuse("CONCAVE_CELL", "blocks must be convex, but these cells are concave or "
                "cross themselves", cells[concave])
    length[triangle, 2] = np.inf  # the repeated corner of a triangle
    with np.errstate(divide="ignore", invalid="ignore"):
        shape = np.minimum(area / diameter**2, length.min(axis=1) / diameter)
    thin = ~(shape >= MIN_SHAPE)
    if thin.any():
        _refuse("SLIVER_CELL", f"cells with a shape measure below {MIN_SHAPE} (area / "
                "diameter^2, or shortest edge / diameter)", cells[thin])


def _check_overlap(cells: np.ndarray, quads: np.ndarray) -> None:
    """Refuse cells that share area. Convex shapes overlap iff no edge separates them."""
    lo, hi = quads.min(axis=1), quads.max(axis=1)
    i, j = box_pairs(lo, hi, lo, hi)
    keep = i < j
    i, j = i[keep], j[keep]
    # Boxes that only touch cannot hold overlapping cells; dropping them here
    # leaves almost nothing to test on a regular grid. The smaller cell sets the scale.
    size = np.minimum(*((hi - lo).max(axis=1)[k] for k in (i, j)))
    shared = (np.minimum(hi[i], hi[j]) - np.maximum(lo[i], lo[j])).min(axis=1)
    keep = shared > _BOND_TOL * size
    i, j, size = i[keep], j[keep], size[keep]
    depth = np.full(len(i), np.inf)
    for own, other in ((i, j), (j, i)):
        for m in range(4):
            p = quads[own, m]
            edge = quads[own, (m + 1) % 4] - p
            length = np.linalg.norm(edge, axis=1)
            ok = length > 0
            normal = np.stack([edge[:, 1], -edge[:, 0]], axis=1)[ok] / length[ok, None]
            reach = np.einsum("nvk,nk->nv", quads[other[ok]] - p[ok, None], normal).min(axis=1)
            depth[ok] = np.minimum(depth[ok], -reach)
    bad = depth > _BOND_TOL * size
    if bad.any():
        _refuse("OVERLAP", "cells overlap",
                [f"{a}/{b}" for a, b in zip(cells[i[bad]], cells[j[bad]])])


@dataclass
class _Edges:
    """Block edges, counter-clockwise in their block, so the outward normal is on the right."""

    block: np.ndarray
    nodes: np.ndarray  # (n, 2)
    p: np.ndarray      # (n, 2, 2)

    def __getitem__(self, k: np.ndarray) -> _Edges:
        return _Edges(self.block[k], self.nodes[k], self.p[k])


def _block_edges(nodes: np.ndarray, quads: np.ndarray) -> _Edges:
    ends = np.stack([nodes, np.roll(nodes, -1, axis=1)], axis=2).reshape(-1, 2)
    p = np.stack([quads, np.roll(quads, -1, axis=1)], axis=2).reshape(-1, 2, 2)
    block = np.repeat(np.arange(len(nodes)), 4)
    return _Edges(block, ends, p)[ends[:, 0] != ends[:, 1]]


def _match_edges(edges: _Edges) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Edge pairs ``(i, j)`` on the same two mesh nodes, and the edges left alone."""
    low, high = edges.nodes.min(axis=1), edges.nodes.max(axis=1)
    order = np.lexsort((edges.block, high, low))
    same = (np.diff(low[order]) == 0) & (np.diff(high[order]) == 0)
    first = np.flatnonzero(same)  # cells do not overlap, so no edge has three owners
    alone = np.ones(len(order), dtype=bool)
    alone[first] = alone[first + 1] = False
    return order[first], order[first + 1], np.sort(order[alone])


def _facing_edges(edges: _Edges) -> tuple[np.ndarray, ...]:
    """Overlapping, opposite outline edges.

    Returns ``i, j``, the overlap on ``i``, the gap, the shorter length, and
    whether the two are parallel enough to be one face.
    """
    p, d = edges.p[:, 0], edges.p[:, 1] - edges.p[:, 0]
    length = np.linalg.norm(d, axis=1)
    pad = (_GAP_WARN * length)[:, None]
    lo, hi = edges.p.min(axis=1) - pad, edges.p.max(axis=1) + pad
    i, j = box_pairs(lo, hi, lo, hi)
    keep = edges.block[i] < edges.block[j]
    i, j = i[keep], j[keep]
    t = d / length[:, None]
    cosine = -np.einsum("nk,nk->n", t[i], t[j])
    keep = cosine > 0.99
    i, j, cosine = i[keep], j[keep], cosine[keep]
    along = np.stack([np.einsum("nk,nk->n", edges.p[j, m] - p[i], t[i]) for m in (1, 0)], axis=1)
    s0, s1 = np.maximum(along[:, 0], 0.0), np.minimum(along[:, 1], length[i])
    short = np.minimum(length[i], length[j])
    keep = s1 - s0 > _BOND_TOL * short
    i, j, along, s0, s1, short, cosine = (
        v[keep] for v in (i, j, along, s0, s1, short, cosine))
    # Distance from edge i to edge j at the two ends of the overlap.
    normal = np.stack([t[i, 1], -t[i, 0]], axis=1)
    off = np.stack([np.einsum("nk,nk->n", edges.p[j, m] - p[i], normal) for m in (1, 0)], axis=1)
    slope = (off[:, 1] - off[:, 0]) / (along[:, 1] - along[:, 0])
    ends = np.stack([off[:, 0] + (s - along[:, 0]) * slope for s in (s0, s1)], axis=1)
    overlap = np.stack([p[i] + s[:, None] * t[i] for s in (s0, s1)], axis=1)
    return i, j, overlap, np.abs(ends).max(axis=1), short, cosine >= _BOND_COS


def _free_parts(
    graph: BlockGraph, block: np.ndarray, points: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """What the bonded seams leave free of block edges: ``(edge positions, part ends)``.

    An edge gives no row when it is bonded over its whole length, and more
    than one when the bond is in its middle.
    """
    seam = np.flatnonzero(graph.interface_clipped)
    owner = graph.interface_blocks[seam].ravel()
    order = np.argsort(owner, kind="stable")
    owner, bonded = owner[order], graph.face_points[seam[order // 2]]
    first, last = (np.searchsorted(owner, block, side=s) for s in ("left", "right"))
    edges: list[int] = []
    parts: list[np.ndarray] = []
    for k, (a, b) in enumerate(zip(first, last)):
        p, d = points[k, 0], points[k, 1] - points[k, 0]
        size = float(d @ d)
        away = bonded[a:b] - p
        on = (np.abs(_cross(d, away)) <= 10.0 * _BOND_TOL * size).all(axis=1)
        # A short seam of the next edge is also this close, at a sharp corner.
        seam = bonded[a:b, 1] - bonded[a:b, 0]
        cosine = np.abs(seam @ d) / (np.linalg.norm(seam, axis=1) * math.sqrt(size))
        on &= cosine >= 1.0 - 10.0 * (1.0 - _BOND_COS)
        covered = np.sort(np.clip(away[on] @ d / size, 0.0, 1.0), axis=1)
        if not len(covered):
            edges.append(k)
            parts.append(points[k])
            continue
        done = 0.0
        for s0, s1 in (*sorted(covered.tolist()), (1.0, 1.0)):
            if s0 - done > 10.0 * _BOND_TOL:
                edges.append(k)
                parts.append(p + np.array([[done], [s0]]) * d)
            done = max(done, s1)
    return np.array(edges, dtype=np.int64), np.array(parts).reshape(-1, 2, 2)


def faces_on(
    fem: FEMData, graph: BlockGraph, group: str,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Blocks on ``group``: ``(block positions, face ends)``.

    For a group of cells, its blocks and None. For a group of edges, one row
    per free part of the block edges that lie on it: an edge shared with
    another block has none, and a seam bonded without shared mesh nodes takes
    away the length it covers.
    """
    ids = _group_ids(fem, group, cells=True)
    if ids:
        held = np.flatnonzero(np.isin(graph.block_cells, list(ids)))
        if not len(held):
            raise ValueError(f"{group!r} is a group of cells, and none of them is a block")
        return held, None
    on_group = _group_ids(fem, group, cells=False)
    if on_group is None:
        raise KeyError(f"{group!r} is not a label or physical group")
    count = np.diff(graph.vertex_offsets)
    ends = np.empty((int(count.sum()), 2), dtype=np.int64)
    points = np.empty((len(ends), 2, 2))
    node_ids = np.asarray(fem.nodes.ids, dtype=np.int64)
    by_id = np.argsort(node_ids)
    xyz = np.asarray(fem.nodes.coords, dtype=np.float64)[:, :2]
    for cells in fem.elements:
        row = np.flatnonzero(np.isin(graph.block_cells, np.asarray(cells.ids, dtype=np.int64)))
        if not len(row):
            continue
        order = np.argsort(np.asarray(cells.ids, dtype=np.int64))
        at = order[np.searchsorted(
            np.asarray(cells.ids, dtype=np.int64), graph.block_cells[row], sorter=order)]
        conn = np.asarray(cells.connectivity, dtype=np.int64)[at]
        pair = np.stack([conn, np.roll(conn, -1, axis=1)], axis=2)
        slot = np.asarray(graph.vertex_offsets)[row][:, None] + np.arange(conn.shape[1])
        ends[slot] = pair
        points[slot] = xyz[by_id[np.searchsorted(node_ids, pair, sorter=by_id)]]
    block = np.repeat(np.arange(len(count)), count)
    _, first, times = np.unique(np.sort(ends, axis=1), axis=0, return_index=True,
                                return_counts=True)
    outline = np.sort(first[times == 1])
    outline = outline[np.isin(ends[outline], list(on_group)).all(axis=1)]
    part, free = _free_parts(graph, block[outline], points[outline])
    if not len(part):
        raise ValueError(f"no block has a free face on {group!r}")
    return block[outline[part]], free


def _apply_supports(
    fem: FEMData, supports: Mapping[str, Sequence[int]], cells: np.ndarray,
    outline: _Edges, centroids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    fixity = np.zeros((len(cells), 3), dtype=np.uint8)
    offset = np.zeros(len(cells))
    for name, dofs in supports.items():
        flags = tuple(int(v) for v in dofs)
        if len(flags) != 3 or not set(flags) <= {0, 1}:
            raise ValueError(f"support {name!r} needs three 0/1 flags (ux, uy, rz), got {dofs!r}")
        ids = _group_ids(fem, name, cells=True)
        if ids:
            held = np.flatnonzero(np.isin(cells, list(ids)))
        else:
            nodes = _group_ids(fem, name, cells=False)
            if nodes is None:
                raise KeyError(f"support {name!r} is not a label or physical group")
            on = np.isin(outline.nodes, list(nodes)).all(axis=1)
            held, p = outline.block[on], outline.p[on]
            d = p[:, 1] - p[:, 0]
            away = np.abs(_cross(d, centroids[held] - p[:, 0])) / np.linalg.norm(d, axis=1)
            np.maximum.at(offset, held, away)
        if not len(held):
            raise ValueError(f"AEM.SUPPORT: no block has a face on support {name!r}; a block "
                             "that only touches it with a corner is not held")
        fixity[held] |= np.array(flags, dtype=np.uint8)
    return fixity, offset


def _in_a_grid(pairs: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """Which faces need 2G in their shear springs (ADR 0146, "P5: shear stiffness").

    A rigid block in a sheared grid turns by half the shear angle, so each face
    sees only half of it. In a single row nothing makes the block turn, and G is
    right. A block is in a grid when two of its bonded faces cross, and a face
    when either of its blocks is.
    """
    # At twice the angle, the sign of a normal has no effect.
    c, s = normals.T
    twice = np.stack([c * c - s * s, 2.0 * c * s], axis=1)
    order = np.argsort(pairs.ravel(), kind="stable")
    block, face = pairs.ravel()[order], order // 2
    count = np.bincount(block)
    one, other = expand_ranges((np.cumsum(count) - count)[block], count[block])
    cosine = np.einsum("nk,nk->n", twice[face[one]], twice[face[other]])
    crossed = np.zeros(len(count), dtype=bool)
    crossed[block[one[cosine < math.cos(2.0 * math.radians(_CROSSED_DEG))]]] = True
    return crossed[pairs].any(axis=1)


def _interface_materials(
    regions: Sequence[AEMRegion], joints: Mapping[tuple[str, str], str],
    region_a: np.ndarray, region_b: np.ndarray,
) -> tuple[np.ndarray, tuple[str, ...]]:
    rule = {frozenset(pair): label for pair, label in joints.items()}
    names: dict[str, int] = {}
    out = np.zeros(len(region_a), dtype=np.int64)
    for a, b in np.unique(np.stack([region_a, region_b], axis=1), axis=0):
        pair = frozenset((regions[a].material, regions[b].material))
        if len(pair) > 1 and pair not in rule:
            raise ValueError(f"AEM.JOINT_MATERIAL: blocks of {' and '.join(sorted(pair))} touch; "
                             "give joints={(one, other): label} for that pair")
        label = regions[a].material if len(pair) == 1 else rule[pair]
        out[(region_a == a) & (region_b == b)] = names.setdefault(label, len(names))
    return out, tuple(names)


def build_block_graph(
    fem: FEMData,
    regions: Sequence[AEMRegion],
    *,
    springs: int = 10,
    supports: Mapping[str, Sequence[int]] | None = None,
    bars: Sequence[AEMBar] = (),
    joints: Mapping[tuple[str, str], str] | None = None,
    bond_nonconforming: bool = True,
    first_block_tag: int | None = None,
    first_interface_tag: int | None = None,
) -> BlockGraph:
    """Turn the 2D cells of ``regions`` into a graph of rigid blocks.

    Parameters
    ----------
    fem : FEMData
        The mesh, in the XY plane. Cells outside ``regions`` are left alone.
    regions : sequence of AEMRegion
        Which cells become blocks. A cell belongs to one region.
    springs : int
        Matrix spring pairs along each interface.
    supports : mapping ``{group: (ux, uy, rz)}``, optional
        1 holds the motion. A block is held when one of its faces lies on the
        group, or when its cell is in the group. A shared corner is not enough.
    bars : sequence of AEMBar, optional
        Reinforcement. A bar crosses an interface with its full area.
    joints : mapping ``{(material, material): label}``, optional
        The interface material between two different matrix materials.
    bond_nonconforming : bool
        Bond faces that touch without sharing both mesh nodes. False keeps
        unmerged seams and pre-cracks open.
    first_block_tag, first_interface_tag : int, optional
        Where the node and element tags start; by default after the last mesh
        node and element.

    Raises
    ------
    ValueError
        For cells that cannot be blocks (concave, overlapping, too thin, higher
        order), naming them, and for unusable declarations.
    """
    if not regions:
        raise ValueError("an AEM model needs at least one region")
    if int(springs) != springs or springs < 1:
        raise ValueError(f"springs must be a whole number >= 1, got {springs}")
    for r in regions:
        _positive(r.density, f"density of region {r.target!r}")
        _positive(r.thickness, f"thickness of region {r.target!r}")

    # Blocks.
    cells, nodes, triangle, region = _collect_cells(fem, regions)
    node_ids = np.asarray(fem.nodes.ids, dtype=np.int64)
    by_id = np.argsort(node_ids)
    xyz = np.asarray(fem.nodes.coords, dtype=np.float64)[
        by_id[np.searchsorted(node_ids, nodes, sorter=by_id)]]
    diameter = np.ptp(xyz, axis=1).max(axis=1)
    tilted = np.abs(xyz[..., 2]).max(axis=1) > _BOND_TOL * diameter
    if tilted.any():
        _refuse("NOT_IN_XY", "2D cells must lie in the plane z = 0", cells[tilted])
    quads = xyz[..., :2]

    local = quads - quads[:, :1]  # keeps the integrals exact far from the origin
    following = np.roll(local, -1, axis=1)
    area = 0.5 * _cross(local, following).sum(axis=1)
    clockwise = area < 0
    # Reversing a triangle must keep its repeated corner last.
    flip = np.where(triangle[:, None], [1, 0, 2, 2], [3, 2, 1, 0])
    flip = np.where(clockwise[:, None], flip, [0, 1, 2, 3])
    quads = np.take_along_axis(quads, flip[..., None], axis=1)
    nodes = np.take_along_axis(nodes, flip, axis=1)
    area = np.abs(area)
    _check_shape(cells, quads, triangle, area)
    _check_overlap(cells, quads)

    local = quads - quads[:, :1]
    following = np.roll(local, -1, axis=1)
    c = _cross(local, following)
    centre = ((local + following) * c[..., None]).sum(axis=1) / (6.0 * area[:, None])
    centroids = quads[:, 0] + centre
    u = local - centre[:, None]
    v = np.roll(u, -1, axis=1)
    polar = (_cross(u, v) * ((u * u) + (u * v) + (v * v)).sum(axis=2)).sum(axis=1) / 12.0
    thickness = np.array([float(r.thickness) for r in regions])[region]
    density = np.array([float(r.density) for r in regions])[region]
    mass = density * thickness * area

    # Interfaces: shared mesh edges first, then faces that only touch.
    notes: list[str] = []
    edges = _block_edges(nodes, quads)
    i, j, alone = _match_edges(edges)
    outline = edges[alone]
    pairs = np.stack([edges.block[i], edges.block[j]], axis=1)
    faces = edges.p[i]
    clipped = np.zeros(len(pairs), dtype=bool)
    if bond_nonconforming:
        i, j, overlap, gap, short, parallel = _facing_edges(outline)
        touch = parallel & (gap <= _BOND_TOL * short)
        whole = np.linalg.norm(overlap[:, 1] - overlap[:, 0], axis=1)
        full = [np.linalg.norm(outline.p[k, 1] - outline.p[k, 0], axis=1) for k in (i, j)]
        seam = touch & (np.abs(whole - np.maximum(*full)) <= _BOND_TOL * short)
        if seam.any():
            notes.append(
                f"AEM.DUPLICATE_NODE_BOND: bonded {seam.sum()} pair(s) of coincident faces with "
                "separate mesh nodes; pass bond_nonconforming=False to keep seams open")
        near = np.flatnonzero(~touch & (gap <= _GAP_WARN * short) & (whole > _GAP_WARN * short))
        if len(near):
            k = near[0]
            a, b = cells[outline.block[i[k]]], cells[outline.block[j[k]]]
            notes.append(
                f"AEM.NEAR_MISS_GAP: {len(near)} pair(s) of facing cells are close but not "
                f"bonded, for example {a} and {b} with a gap of {gap[k]:.3g}")
        pairs = np.concatenate([
            pairs, np.stack([outline.block[i[touch]], outline.block[j[touch]]], axis=1)])
        faces = np.concatenate([faces, overlap[touch]])
        clipped = np.concatenate([clipped, np.ones(int(touch.sum()), dtype=bool)])
        # A face bonded over its whole length is no longer outline.
        ends = np.concatenate([i[touch], j[touch]])
        bonded = np.bincount(ends, np.tile(whole[touch], 2), len(alone))
        length = np.linalg.norm(outline.p[:, 1] - outline.p[:, 0], axis=1)
        outline = outline[bonded < (1.0 - 10.0 * _BOND_TOL) * length]
    order = np.lexsort((faces[:, 0, 1], faces[:, 0, 0], pairs[:, 1], pairs[:, 0]))
    pairs, faces, clipped = pairs[order], faces[order], clipped[order]
    d = faces[:, 1] - faces[:, 0]
    normals = np.stack([d[:, 1], -d[:, 0]], axis=1) / np.linalg.norm(d, axis=1)[:, None]
    a, b = pairs.T
    lengths = np.einsum("nk,nk->n", centroids[b] - centroids[a], normals)
    materials, material_names = _interface_materials(regions, joints or {}, region[a], region[b])

    island = np.setdiff1d(np.arange(len(cells)), pairs)
    if len(island) and len(cells) > 1:
        notes.append(f"AEM.ISLAND_BLOCK: {len(island)} block(s) have no interface, for example "
                     f"cell {cells[island[0]]}")
    fixity, offset = _apply_supports(fem, supports or {}, cells, outline, centroids)

    # Reinforcement.
    paths = []
    for k, bar in enumerate(bars):
        label = bar.name or f"#{k}"
        _positive(bar.area, f"area of bar {label}")
        path = np.asarray(bar.points, dtype=np.float64)
        if path.ndim != 2 or path.shape[1] != 2 or len(path) < 2 or not np.isfinite(path).all():
            raise ValueError(f"bar {label} needs two or more finite (x, y) points")
        if not np.linalg.norm(np.diff(path, axis=0), axis=1).all():
            raise ValueError(f"bar {label} repeats a point")
        paths.append(path)
    names = tuple(bar.name or f"#{k}" for k, bar in enumerate(bars))
    hit, which, points, axes = bar_crossings(paths, faces, pairs, quads)
    missed = [names[k] for k in np.setdiff1d(np.arange(len(bars)), which)]
    if missed:
        notes.append(f"AEM.REBAR_NO_HIT: {len(missed)} bar(s) cross no interface, for example "
                     f"{missed[0]}")

    keep = np.ones((len(cells), 4), dtype=bool)
    keep[triangle, 3] = False
    if first_block_tag is None:
        first_block_tag = int(node_ids.max()) + 1
    if first_interface_tag is None:
        first_interface_tag = max(int(g.ids.max()) for g in fem.elements if len(g)) + 1

    angle = np.degrees(np.arccos(np.clip(
        lengths / np.linalg.norm(centroids[b] - centroids[a], axis=1), -1.0, 1.0)))
    if len(angle) and angle.max() > _REGULAR_DEG:
        notes.append(
            "AEM.IRREGULAR_CELLS: this is not a regular quad grid, so the elastic response is too "
            "soft: up to about 20% on Delaunay triangles and 10% on Voronoi cells (ADR 0146 D2, "
            "finding P5). Refining the mesh does not help")

    graph = BlockGraph(
        ndm=2,
        block_tags=first_block_tag + np.arange(len(cells)), block_cells=cells,
        block_regions=region, centroids=centroids,
        vertex_offsets=np.concatenate([[0], np.cumsum(keep.sum(axis=1))]), vertices=quads[keep],
        thickness=thickness, density=density, volume=area * thickness, mass=mass,
        inertia=density * thickness * polar, fixity=fixity, support_offset=offset,
        interface_tags=first_interface_tag + np.arange(len(pairs)), interface_blocks=pairs,
        face_points=faces, normals=normals, lengths=lengths,
        interface_thickness=np.minimum(thickness[a], thickness[b]),
        interface_springs=np.full(len(pairs), int(springs)), interface_materials=materials,
        interface_clipped=clipped, interface_grid=_in_a_grid(pairs, normals),
        crossing_interfaces=hit, crossing_bars=which, crossing_points=points, crossing_axes=axes,
        crossing_areas=np.array([float(bar.area) for bar in bars])[which],
        region_names=tuple(r.target for r in regions),
        region_materials=tuple(r.material for r in regions), material_names=material_names,
        bar_names=names, bar_materials=tuple(bar.material for bar in bars), warnings=tuple(notes))
    for note in notes:
        warnings.warn(note, AEMMeshWarning, stacklevel=2)
    return graph
