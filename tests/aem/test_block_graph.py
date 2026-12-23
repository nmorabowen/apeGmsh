"""The 2D dual-mesher against the gates of ADR 0146 (G1, G3, G4, G5, G9).

Expected values come from geometry, never from the mesher.
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pytest

from apeGmsh.mesh.aem import AEMBar, AEMMeshWarning, AEMRegion, build_block_graph
from apeGmsh.mesh.aem._pairs import box_pairs
from apeGmsh.mesh.FEMData import FEMData

SQUARE = [(0, 0), (1, 0), (1, 1), (0, 1)]
WALL = AEMRegion("Wall", material="concrete", density=2400.0, thickness=0.2)


def _fem(xy, cells, *, groups=None, nodes=None):
    """``cells`` is a list of tri3/quad4 rows of 0-based positions; ids run tri3 first."""
    by_type = {}
    for name, n in (("tri3", 3), ("quad4", 4)):
        rows = [c for c in cells if len(c) == n]
        if rows:
            by_type[name] = np.array(rows) + 1
    groups = groups or {"Wall": np.arange(1, len(cells) + 1)}
    return FEMData.from_arrays(np.asarray(xy, float), by_type, groups=groups, node_groups=nodes)


def _grid(nx, ny, *, lx=None, ly=1.0, jitter=0.0, triangles=False, seed=3):
    """Points and cells of a rectangle; ``jitter`` moves interior nodes, fraction of a cell."""
    rng = np.random.default_rng(seed)
    lx = nx / ny * ly if lx is None else lx
    i, j = np.meshgrid(np.arange(nx + 1), np.arange(ny + 1), indexing="ij")
    xy = np.stack([i * lx / nx, j * ly / ny], axis=-1)
    move = rng.uniform(-jitter, jitter, xy.shape) * [lx / nx, ly / ny]
    xy[1:-1, 1:-1] += move[1:-1, 1:-1]
    def at(a, b):
        return a * (ny + 1) + b
    cells = []
    for a in range(nx):
        for b in range(ny):
            q = (at(a, b), at(a + 1, b), at(a + 1, b + 1), at(a, b + 1))
            if not triangles:
                cells.append(q)
            elif rng.random() < 0.5:
                cells += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
            else:
                cells += [(q[1], q[2], q[3]), (q[1], q[3], q[0])]
    return xy.reshape(-1, 2), cells


def _quiet(*args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", AEMMeshWarning)
        return build_block_graph(*args, **kwargs)


MESHES = {
    "quads": {},
    "jittered quads": {"jitter": 0.25},
    "triangles": {"jitter": 0.25, "triangles": True},
}


# --- G1: the blocks are the region -----------------------------------------


@pytest.mark.parametrize("mesh", MESHES)
@pytest.mark.parametrize("angle, origin", [(0.0, (0.0, 0.0)), (0.61, (5.0e4, -2.0e4))])
@pytest.mark.parametrize("flip", [False, True])
def test_volume_mass_centroid_and_inertia_match_the_rectangle(mesh, angle, origin, flip):
    lx, ly = 3.0, 1.0
    xy, cells = _grid(9, 4, lx=lx, ly=ly, **MESHES[mesh])
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    xy = xy @ rot.T + origin
    if flip:
        cells = [c[::-1] for c in cells]
    g = _quiet(_fem(xy, cells), [WALL])

    mass = 2400.0 * 0.2 * lx * ly
    centre = rot @ [lx / 2, ly / 2] + origin
    assert g.num_blocks == len(cells)
    assert g.volume.sum() == pytest.approx(0.2 * lx * ly, rel=1e-9)
    assert g.mass.sum() == pytest.approx(mass, rel=1e-9)
    arm = g.centroids - centre
    np.testing.assert_allclose(g.mass @ arm / mass, 0.0, atol=1e-9)
    polar = g.inertia.sum() + g.mass @ (arm**2).sum(axis=1)
    assert polar == pytest.approx(mass * (lx**2 + ly**2) / 12.0, rel=1e-9)


@pytest.mark.parametrize("mesh", MESHES)
def test_interfaces_close_every_interior_block(mesh):
    """A closed outline has zero summed normal, which fails if a face is lost or turned."""
    xy, cells = _grid(6, 5, **MESHES[mesh])
    g = _quiet(_fem(xy, cells), [WALL])
    d = g.face_points[:, 1] - g.face_points[:, 0]
    area_vector = g.normals * np.linalg.norm(d, axis=1)[:, None]
    total, perimeter = np.zeros((g.num_blocks, 2)), np.zeros(g.num_blocks)
    for side, sign in ((0, 1.0), (1, -1.0)):
        np.add.at(total, g.interface_blocks[:, side], sign * area_vector)
        np.add.at(perimeter, g.interface_blocks[:, side], np.linalg.norm(d, axis=1))
    full = [np.linalg.norm(np.roll(v, -1, 0) - v, axis=1).sum()
            for v in (g.block_vertices(k) for k in range(g.num_blocks))]
    interior = np.isclose(perimeter, full)
    assert interior.sum() >= 12
    np.testing.assert_allclose(total[interior], 0.0, atol=1e-12)
    i, j = g.interface_blocks.T
    np.testing.assert_allclose(
        g.lengths, np.einsum("nk,nk->n", g.centroids[j] - g.centroids[i], g.normals))
    assert (g.lengths > 0).all()


def test_no_result_depends_on_the_length_unit():
    xy, cells = _grid(6, 4, jitter=0.25, triangles=True)
    bar = [(0.1, 0.33), (1.4, 0.71)]
    graphs = [
        _quiet(_fem(xy * s, cells), [WALL], bars=[AEMBar(np.array(bar) * s, 1e-4, "steel")])
        for s in (1e-3, 1.0, 1e3)]
    for g in graphs:
        np.testing.assert_array_equal(g.interface_blocks, graphs[1].interface_blocks)
        np.testing.assert_array_equal(g.crossing_interfaces, graphs[1].crossing_interfaces)


# --- Faces that touch without sharing mesh nodes ---------------------------


def _two_columns(gap=0.0, angle=0.0):
    """One 1x2 block against two 1x1 blocks across a seam ``gap`` wide."""
    xy = np.array([(0, 0), (1, 0), (1, 2), (0, 2),
                   (1 + gap, 0), (2, 0), (2, 1), (1 + gap, 1), (2, 2), (1 + gap, 2)], float)
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    return xy @ rot.T, [(0, 1, 2, 3), (4, 5, 6, 7), (7, 6, 8, 9)]


@pytest.mark.parametrize("angle", [0.0, 0.37, 2.0])
def test_a_hanging_node_gives_one_interface_per_overlap(angle):
    g = _quiet(_fem(*_two_columns(angle=angle)), [WALL])
    assert g.interface_blocks.tolist() == [[0, 1], [0, 2], [1, 2]]
    assert g.interface_clipped.tolist() == [True, True, False]
    d = g.face_points[:, 1] - g.face_points[:, 0]
    np.testing.assert_allclose(np.linalg.norm(d, axis=1), 1.0)


def test_open_seams_stay_open_on_request():
    g = build_block_graph(_fem(*_two_columns()), [WALL], bond_nonconforming=False)
    assert g.interface_blocks.tolist() == [[1, 2]]


def test_a_near_miss_gap_is_reported_and_not_bonded():
    with pytest.warns(AEMMeshWarning, match=r"NEAR_MISS_GAP.*gap of 0\.001"):
        g = build_block_graph(_fem(*_two_columns(gap=1e-3)), [WALL])
    assert g.interface_blocks.tolist() == [[1, 2]]


def test_coincident_faces_with_separate_nodes_are_reported():
    xy = [(0, 0), (1, 0), (1, 1), (0, 1), (1, 0), (2, 0), (2, 1), (1, 1)]
    fem = _fem(xy, [(0, 1, 2, 3), (4, 5, 6, 7)])
    with pytest.warns(AEMMeshWarning, match="DUPLICATE_NODE_BOND"):
        assert build_block_graph(fem, [WALL]).num_interfaces == 1
    with pytest.warns(AEMMeshWarning, match="ISLAND_BLOCK"):
        assert build_block_graph(fem, [WALL], bond_nonconforming=False).num_interfaces == 0


def _turned(xy, degrees, about):
    a = np.radians(degrees)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return (np.asarray(xy, float) - about) @ rot.T + about


def test_a_corner_that_grazes_a_face_is_not_bonded():
    corner = np.array([1.0, 1.0 - 5e-6])
    wedge = _turned([(1, 1), (2, 1), (2, 2), (1, 2)] + np.array([0, -5e-6]), -7.0, corner)
    xy = np.vstack([SQUARE, wedge])
    xy[4:, 0] += 1.0 - xy[4:, 0].min()
    assert _quiet(_fem(xy, [(0, 1, 2, 3), (4, 5, 6, 7)]), [WALL]).num_interfaces == 0
    xy = SQUARE + [(-1.4557, -20.0), (-0.4557, -20.0), (1.2, -0.1), (1.000000614, 5e-6)]
    assert _quiet(_fem(xy, [(0, 1, 2, 3), (4, 5, 6, 7)]), [WALL]).num_interfaces == 0


def test_a_support_on_a_bonded_seam_is_refused_like_one_on_a_shared_face():
    xy = [(0, 0), (1, 0), (1, 1), (0, 1), (1, 0), (2, 0), (2, 1), (1, 1)]
    fem = _fem(xy, [(0, 1, 2, 3), (4, 5, 6, 7)], nodes={"Seam": [2, 3, 5, 8]})
    with pytest.raises(ValueError, match="AEM.SUPPORT"):
        _quiet(fem, [WALL], supports={"Seam": (1, 1, 1)})
    g = _quiet(fem, [WALL], supports={"Seam": (1, 1, 1)}, bond_nonconforming=False)
    assert g.fixity.all()


# --- P5: a face in a grid takes 2G, a face in a row takes G -----------------


def _unit_cells(*corners):
    """Unit squares with their low corner at each of ``corners``, sharing nodes."""
    at = {}
    cells = [tuple(at.setdefault((x + a, y + b), len(at)) for a, b in SQUARE) for x, y in corners]
    return np.array(list(at), float), cells


@pytest.mark.parametrize("supports", [None, {"Base": (1, 1, 1)},
                                      {"Base": (1, 1, 1), "Tip": (1, 1, 0)}])
@pytest.mark.parametrize("angle", [0.0, 0.61, np.pi / 4])
def test_a_row_of_blocks_keeps_g(angle, supports):
    xy, cells = _unit_cells(*((0, y) for y in range(5)))
    ends = {"Base": np.flatnonzero(xy[:, 1] == 0) + 1, "Tip": np.flatnonzero(xy[:, 1] == 5) + 1}
    g = _quiet(_fem(_turned(xy, np.degrees(angle), (0, 0)), cells, nodes=ends), [WALL],
               supports=supports)
    assert g.interface_grid.tolist() == [False] * 4


@pytest.mark.parametrize("nx, ny", [(2, 2), (2, 9), (9, 2), (5, 6)])
@pytest.mark.parametrize("jitter", [0.0, 0.25])
def test_a_wall_two_blocks_wide_takes_2g_everywhere(nx, ny, jitter):
    assert _quiet(_fem(*_grid(nx, ny, jitter=jitter)), [WALL]).interface_grid.all()


def test_in_a_frame_only_the_deep_part_takes_2g():
    """A column one block wide under a beam two blocks deep, on a base two deep."""
    column = [(1, y) for y in range(2, 6)]
    deep = [(x, y) for x in range(4) for y in (0, 1, 6, 7)]
    g = _quiet(_fem(*_unit_cells(*column, *deep)), [WALL])
    middle = g.face_points.mean(axis=1)
    in_column = (middle[:, 0] == 1.5) & (middle[:, 1] > 2) & (middle[:, 1] < 6)
    assert in_column.sum() == 3
    # The faces at y = 2 and y = 6 belong to a block of the base or the beam too.
    assert np.array_equal(g.interface_grid, ~in_column)


def test_a_face_bonded_without_shared_nodes_counts():
    fem = _fem(*_two_columns())
    assert _quiet(fem, [WALL]).interface_grid.tolist() == [True] * 3
    alone = _quiet(fem, [WALL], bond_nonconforming=False)
    assert alone.interface_grid.tolist() == [False]
    # A row stays a row when its blocks are meshed one by one.
    xy = np.concatenate([np.array(SQUARE, float) + [0, y] for y in range(3)])
    row = _quiet(_fem(xy, np.arange(12).reshape(3, 4).tolist()), [WALL])
    assert row.interface_clipped.all() and row.interface_grid.tolist() == [False] * 2


@pytest.mark.parametrize("error", [0.0, 1e-9, 1e-4])
@pytest.mark.parametrize("angle", [0.0, 0.61, 2.0])
def test_rounding_does_not_decide_for_a_strip_of_right_triangles(angle, error):
    """The faces of its blocks are exactly 45 degrees apart: a row, so G."""
    xy, cells = _grid(1, 40, ly=40.0, triangles=True)
    xy = xy + np.random.default_rng(5).uniform(-error, error, xy.shape)
    g = _quiet(_fem(_turned(xy, np.degrees(angle), (0, 0)) + [5.0e3, -2.0e3], cells), [WALL])
    assert g.num_interfaces == 79 and not g.interface_grid.any()


def test_the_diagonals_of_right_triangles_take_2g_inside_a_wall():
    """45 degrees from both legs, but the legs cross, so the blocks are in a grid."""
    g = _quiet(_fem(*_grid(6, 6, triangles=True)), [WALL])
    middle = g.face_points.mean(axis=1)
    inside = ((middle > 1 / 6) & (middle < 5 / 6)).all(axis=1)
    diagonal = np.isclose(np.abs(g.normals[:, 0]), np.sqrt(0.5))
    assert (inside & diagonal).sum() == 16 and g.interface_grid[inside].all()


def test_the_grid_choice_matches_its_definition():
    """A thin strip of irregular triangles, so that both answers occur."""
    g = _quiet(_fem(*_grid(60, 2, ly=2.0, jitter=0.3, triangles=True, seed=11)), [WALL])
    line = np.degrees(np.arctan2(g.normals[:, 1], g.normals[:, 0]))
    crossed = set()
    for k in range(g.num_blocks):
        faces = np.flatnonzero((g.interface_blocks == k).any(axis=1))
        for a in faces:
            for b in faces:
                apart = abs(line[a] - line[b]) % 180.0
                if min(apart, 180.0 - apart) > 45.1:
                    crossed.add(k)
    want = [bool(crossed & {i, j}) for i, j in g.interface_blocks.tolist()]
    assert g.interface_grid.tolist() == want and 0 < sum(want) < len(want)


# --- G3: bad cells are refused by name -------------------------------------

@pytest.mark.parametrize("code, xy, cells, named", [
    ("CONCAVE_CELL", [(0, 0), (1, 0), (0.2, 0.2), (0, 1), (1, 1)], [(0, 1, 2, 3), (1, 4, 3, 2)],
     r": 1$"),
    ("CONCAVE_CELL", SQUARE, [(0, 2, 1, 3)], r": 1$"),
    ("SLIVER_CELL", [(0, 0), (1, 0), (1, 1e-7), (1, 1)], [(0, 1, 2), (0, 2, 3)], r": 1$"),
    ("SLIVER_CELL", [(0, 0), (1, 0), (1, 1), (1e-3, 1), (0, 1)], [(0, 1, 2, 3), (0, 3, 4)],
     r": 1$"),
    ("SLIVER_CELL", SQUARE[:1] * 3, [(0, 1, 2)], r": 1$"),
    ("SLIVER_CELL", [(0, 0), (1, 0), (0.5, 1), (0.5, 1)], [(0, 1, 2, 3)], r": 1$"),
    ("SLIVER_CELL", SQUARE, [(0, 1, 2, 2)], r": 1$"),
    ("OVERLAP", [(0, 0), (1e3, 0), (1e3, 1e3), (0, 1e3), (999.9998, 500), (1000.0008, 500),
                 (1000.0008, 500.001), (999.9998, 500.001)], [(0, 1, 2, 3), (4, 5, 6, 7)],
     r": 1/2$"),
    ("OVERLAP", SQUARE + [(0.5, 0), (1.5, 0), (1.5, 1), (0.5, 1)], [(0, 1, 2, 3), (4, 5, 6, 7)],
     r": 1/2$"),
    ("OVERLAP", SQUARE, [(0, 1, 2, 3), (0, 1, 2, 3)], r": 1/2$"),
    ("OVERLAP", SQUARE + [(0.4, 0.4), (0.6, 0.4), (0.5, 0.6)], [(4, 5, 6), (0, 1, 2, 3)],
     r": 1/2$"),
])
def test_bad_cells_are_refused_by_name(code, xy, cells, named):
    with pytest.raises(ValueError, match=rf"AEM\.{code}.*{named}"):
        build_block_graph(_fem(xy, cells), [WALL])


def test_a_thin_brick_is_not_a_sliver():
    assert build_block_graph(_fem(*_grid(3, 4, lx=6.0, ly=0.4)), [WALL]).num_blocks == 12


def test_higher_order_and_out_of_plane_cells_are_refused():
    xy = [(0, 0), (1, 0), (0, 1), (0.5, 0), (0.5, 0.5), (0, 0.5)]
    fem = FEMData.from_arrays(np.array(xy, float), {"tri6": np.arange(1, 7)[None]},
                              groups={"Wall": [1]})
    with pytest.raises(ValueError, match="CELL_TYPE: tri6"):
        build_block_graph(fem, [WALL])
    tilted = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 1), (0, 1, 1)], float)
    fem = FEMData.from_arrays(tilted, {"quad4": [[1, 2, 3, 4]]}, groups={"Wall": [1]})
    with pytest.raises(ValueError, match="NOT_IN_XY"):
        build_block_graph(fem, [WALL])


# --- G4: a bar keeps its full area across every cut ------------------------


def _steel_across(g, *, axis, at):
    """Bar area on the faces lying on the mesh line ``x_axis = at``."""
    on = np.isclose(g.face_points[:, :, axis], at).all(axis=1)
    return g.crossing_areas[on[g.crossing_interfaces]].sum()


@pytest.mark.parametrize("bar", [
    [(0.0, 0.3), (1.0, 0.3)],            # an ordinary bar
    [(0.0, 0.0), (1.0, 1.0)],            # through every node on the diagonal
    [(0.0, 1.0), (1.0, 0.0)],            # the other diagonal
    [(0.0, 0.5), (1.0, 0.5)],            # along a mesh line
    [(0.5, 1.0), (0.5, 0.0)],
    [(0.0, 0.0), (1.0, 0.0)],            # along the outline
    [(1.0, 0.0), (1.0, 1.0)],
    [(0.0, 0.3), (0.5, 0.3), (1.0, 0.3)],   # a joint on a face
    [(0.0, 0.25), (0.5, 0.5), (1.0, 0.9)],  # a bend at a node
])
def test_every_mesh_line_the_bar_spans_carries_its_full_area(bar):
    g = build_block_graph(_fem(*_grid(4, 4)), [WALL], bars=[AEMBar(bar, 3e-4, "steel")])
    p = np.array(bar)
    for axis in (0, 1):
        for at in (0.25, 0.5, 0.75):
            spans = p[0, axis] != p[-1, axis] and min(p[[0, -1], axis]) < at < max(p[[0, -1], axis])
            assert _steel_across(g, axis=axis, at=at) == pytest.approx(3e-4 if spans else 0.0)


@pytest.mark.parametrize("mesh", MESHES)
def test_crossings_form_a_path_from_the_first_block_to_the_last(mesh):
    """Any crack that separates the bar's ends then cuts it. Half the bars aim at a node."""
    xy, cells = _grid(8, 8, **MESHES[mesh])
    rng = np.random.default_rng(11)
    centre = np.array([xy[list(c)].mean(axis=0) for c in cells])
    bars, ends = [], []
    while len(ends) < 200:
        a, b = rng.choice(len(cells), 2, replace=False)
        path = [centre[a], centre[b]]
        if len(ends) % 2:
            path.insert(1, xy[rng.integers(len(xy))])
        # A quarter of the paths are two bars that meet at the node.
        parts = [path[:2], path[1:]] if len(ends) % 4 == 3 else [path]
        bars += [AEMBar(p, 1e-4, "steel", str(len(ends))) for p in parts]
        ends.append((a, b))
    fem = _fem(xy, cells)
    g = _quiet(fem, [WALL], bars=bars)
    owner = np.array([int(name) for name in g.bar_names])[g.crossing_bars]
    for k, (a, b) in enumerate(ends):
        hit = g.interface_blocks[g.crossing_interfaces[owner == k]]
        degree = np.bincount(hit.ravel(), minlength=g.num_blocks) % 2
        assert set(np.flatnonzero(degree)) == {a, b}


def test_bars_meeting_on_a_face_give_one_crossing():
    bars = [AEMBar([(0.0, 0.3), (0.5, 0.3)], 1e-4, "steel", "left"),
            AEMBar([(0.5, 0.3), (1.0, 0.3)], 1e-4, "steel", "right")]
    g = build_block_graph(_fem(*_grid(2, 2)), [WALL], bars=bars)
    assert _steel_across(g, axis=0, at=0.5) == pytest.approx(1e-4)


def _cuts(g):
    """Bar area across x = 0.5 and across y = 0.5 of a 2x2 unit grid."""
    return [_steel_across(g, axis=k, at=0.5) for k in (0, 1)]


@pytest.mark.parametrize("turn", range(4))
@pytest.mark.parametrize("back", [False, True])
@pytest.mark.parametrize("points, cuts", [
    ([(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)], (2, 2)),        # a closed stirrup
    ([(0, 1), (0, 0), (1, 0), (1, 1)], (1, 2)),                # a U-bar
    ([(0.4995, 0), (0.4995, 1), (0.501, 1)], (1, 1)),          # a short hook on the outline
    ([(0.4996, 1), (0.5004, 1)], (1, 0)),                      # a short bar on the outline
    ([(x, 1) for x in np.linspace(0.1, 0.9, 802)], (1, 0)),    # an outline bar in many pieces
])
def test_every_leg_on_the_outline_counts(points, cuts, turn, back):
    path = _turned(points, 90.0 * turn, np.array([0.5, 0.5]))[::-1 if back else 1]
    g = _quiet(_fem(*_grid(2, 2)), [WALL], bars=[AEMBar(path, 1.0, "steel")])
    assert _cuts(g) == pytest.approx(cuts[::-1] if turn % 2 else cuts)


@pytest.mark.parametrize("start", range(4))
def test_a_ring_around_an_opening_keeps_all_its_legs(start):
    xy, cells = _grid(6, 6, lx=3.0, ly=3.0)
    centre = np.array([xy[list(c)].mean(axis=0) for c in cells])
    cells = [c for c, m in zip(cells, centre) if not (1 < m[0] < 2 and 1 < m[1] < 2)]
    ring = [(1, 1), (2, 1), (2, 2), (1, 2)]
    ring = ring[start:] + ring[:start + 1]
    line = AEMBar([(0.2, 1), (2.8, 1)], 1.0, "steel")   # and a bar along one edge of it
    g = _quiet(_fem(xy, cells), [WALL], bars=[AEMBar(ring, 1.0, "steel")])
    assert [_steel_across(g, axis=k, at=1.5) for k in (0, 1)] == [2.0, 2.0]
    g = _quiet(_fem(xy, cells), [WALL], bars=[line])
    assert [_steel_across(g, axis=0, at=x) for x in (0.5, 1.0, 1.5, 2.0, 2.5)] == [1.0] * 5


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("one, other", [
    ([(0.1, 1.0), (0.4, 1.0), (0.5, 0.6)], [(0.5, 0.6), (0.9, 0.6)]),
    ([(0.1, 0.6), (0.5, 0.6)], [(0.5, 0.6), (1.0, 0.6), (1.0, 0.1)]),
    ([(0.1, 1.0), (0.5, 1.0)], [(0.5, 1.0), (0.9, 0.7)]),
    ([(0.1, 1.0), (0.5, 1.0)], [(0.9, 1.0), (0.5, 1.0)]),
])
def test_two_bars_that_meet_act_as_one(one, other, swap):
    """Wherever the joint falls, and whichever leg is on the outline."""
    bars = [AEMBar(p, 1.0, "steel") for p in ((other, one) if swap else (one, other))]
    g = _quiet(_fem(*_grid(2, 2)), [WALL], bars=bars)
    assert _cuts(g)[0] == pytest.approx(1.0)


@pytest.mark.parametrize("degrees", [0.0, 37.2011, 37.2, 45.0, 52.8, 127.2])
def test_a_bar_on_a_mesh_line_never_crosses_the_line_itself(degrees):
    xy, cells = _grid(2, 2)
    xy = _turned(xy, degrees, np.zeros(2))
    path = _turned([(0.1, 0.5), (0.9, 0.5)], degrees, np.zeros(2))
    g = _quiet(_fem(xy, cells), [WALL], bars=[AEMBar(path, 1.0, "steel")])
    assert len(g.crossing_areas) == 1


def _wall_with_holes(nx, ny, holes, degrees=0.0):
    """A wall of unit cells without the cells ``(column, row)`` in ``holes``."""
    xy, cells = _grid(nx, ny, lx=nx, ly=ny)
    cells = [c for k, c in enumerate(cells) if divmod(k, ny) not in holes]
    return _turned(xy, degrees, np.zeros(2)), cells


STAGGERED = {(1, 1), (2, 1), (5, 0), (6, 0)}  # an opening above y = 1, then one below it


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("bars", [
    [[(0.5, 1), (7.5, 1)]],
    [[(0.5, 1), (4, 1), (7.5, 1)]],
    [[(0.5, 1), (4, 1)], [(4, 1), (7.5, 1)]],
    [[(0.5, 1), (4, 1)], [(7.5, 1), (4, 1)]],
    [[(0.5, 1), (3, 1)], [(3, 1), (7.5, 1)]],
])
def test_a_bar_between_staggered_openings_changes_sides(bars, swap):
    bars = [AEMBar(p, 1.0, "steel") for p in (bars[::-1] if swap else bars)]
    g = _quiet(_fem(*_wall_with_holes(8, 2, STAGGERED)), [WALL], bars=bars)
    assert [_steel_across(g, axis=0, at=x) for x in range(1, 8)] == [1.0] * 7


def test_a_bar_stays_on_its_side_where_it_can():
    """Beside a notch the bar runs below the line, and has no need to cross it after."""
    bar = AEMBar([(0.2, 2), (1, 2), (3.8, 2)], 1.0, "steel")
    g = _quiet(_fem(*_wall_with_holes(4, 3, {(0, 2)})), [WALL], bars=[bar])
    assert [_steel_across(g, axis=0, at=x) for x in (1, 2, 3)] == [1.0] * 3
    assert _steel_across(g, axis=1, at=2) == 0.0


@pytest.mark.parametrize("degrees", [0.0, 90.0, 201.3])
@pytest.mark.parametrize("parts", ["one bar", "pieces", "bars"])
def test_a_bar_on_a_mesh_line_meets_every_cut_that_has_a_face(parts, degrees):
    """Random holes on both sides of the line; the holes alone give the expected cuts."""
    rng = np.random.default_rng(5)
    for _ in range(40):
        n = 10
        solid = rng.random((n, 2)) < 0.65
        holes = {(int(i), int(j)) for i, j in np.argwhere(~solid)}
        inner = np.sort(rng.choice(np.arange(1, 2 * n), 3, replace=False)) / 2.0
        x = [0.0, *inner, float(n)] if parts != "one bar" else [0.0, float(n)]
        path = _turned([(v, 1.0) for v in x], degrees, np.zeros(2))
        paths = [path] if parts != "bars" else [path[k:k + 2] for k in range(len(path) - 1)]
        g = _quiet(_fem(*_wall_with_holes(n, 2, holes, degrees)), [WALL],
                   bars=[AEMBar(p, 1.0, "steel") for p in paths])
        face = (solid[1:] & solid[:-1]).any(axis=1)
        edge = np.diff(g.face_points[g.crossing_interfaces], axis=1)[:, 0]
        across = np.abs(edge @ (path[-1] - path[0])) < 0.5 * n
        at = (g.crossing_points[across] - path[0]) @ (path[-1] - path[0]) / n
        got = np.bincount(np.rint(at).astype(int), minlength=n)[1:n]
        np.testing.assert_array_equal(got, face.astype(int), err_msg=f"{holes} {x}")


@pytest.mark.parametrize("gap", [3e-4, 0.3])
def test_a_hairpin_crosses_the_same_face_twice(gap):
    pin = AEMBar([(0.2, 0.1), (0.8, 0.1), (0.8, 0.1 + gap), (0.2, 0.1 + gap)], 1e-4,
                 "steel", "pin")
    g = build_block_graph(_fem(*_grid(2, 2)), [WALL], bars=[pin])
    np.testing.assert_allclose(g.crossing_points, [(0.5, 0.1), (0.5, 0.1 + gap)], atol=1e-4)
    np.testing.assert_allclose(g.crossing_axes, [(1, 0), (-1, 0)], atol=1e-12)


@pytest.mark.parametrize("tip", [(0.5, 0.25), (0.25, 0.5), (0.5, 0.5)])
@pytest.mark.parametrize("sx, sy", [(1, 1), (-1, 1), (1, -1), (-1, -1)])
def test_a_bend_that_only_touches_a_face_does_not_cross_it(tip, sx, sy):
    """Both ends are in one block, so no crack separates them."""
    end = np.array(tip) + 0.1 * np.array([sx, sy])
    bar = [end, tip, end + [0.05 * sx, 0.0]]
    g = _quiet(_fem(*_grid(2, 2)), [WALL], bars=[AEMBar(bar, 1.0, "steel")])
    assert len(g.crossing_areas) == 0


def test_a_bar_that_crosses_nothing_is_reported():
    bar = AEMBar([(5.0, 0.0), (5.0, 1.0)], 1e-4, "steel", "lost")
    with pytest.warns(AEMMeshWarning, match="REBAR_NO_HIT.*lost"):
        build_block_graph(_fem(*_grid(2, 2)), [WALL], bars=[bar])


# --- G5: a support holds faces, not corners --------------------------------


def test_only_blocks_with_a_face_on_the_support_are_held():
    xy, cells = _grid(8, 4, triangles=True)
    base = np.flatnonzero(xy[:, 1] == 0.0)
    fem = _fem(xy, cells, nodes={"Base": base + 1})
    g = _quiet(fem, [WALL], supports={"Base": (1, 1, 0)})
    on_base = [len(set(c) & set(base)) >= 2 for c in cells]
    touching = [len(set(c) & set(base)) >= 1 for c in cells]
    assert sum(on_base) == 8 < sum(touching)
    np.testing.assert_array_equal(g.fixity, np.outer(on_base, (1, 1, 0)))
    np.testing.assert_allclose(g.support_offset, np.where(on_base, g.centroids[:, 1], 0.0))


def test_a_corner_only_support_is_refused():
    fem = _fem(*_grid(2, 2), nodes={"Pin": [1]})
    with pytest.raises(ValueError, match="AEM.SUPPORT.*corner"):
        build_block_graph(fem, [WALL], supports={"Pin": (1, 1, 1)})


def test_supports_add_up_and_can_name_cells():
    xy, cells = _grid(2, 2)
    fem = _fem(xy, cells, groups={"Wall": [1, 2, 3, 4], "Foot": [1]},
               nodes={"Left": np.flatnonzero(xy[:, 0] == 0) + 1})
    g = build_block_graph(fem, [WALL], supports={"Foot": (0, 1, 1), "Left": (1, 0, 0)})
    assert g.fixity.tolist() == [[1, 1, 1], [1, 0, 0], [0, 0, 0], [0, 0, 0]]


# --- Regions and materials --------------------------------------------------


def _two_regions():
    return _fem(*_grid(3, 1), groups={"A": [1], "B": [2], "Beam": [3]})


def test_cells_outside_the_regions_are_left_alone():
    a = AEMRegion("A", "concrete", 2400.0, 0.3)
    b = AEMRegion("B", "concrete", 1800.0, 0.2)
    g = build_block_graph(_two_regions(), [a, b])
    assert g.block_cells.tolist() == [1, 2]
    assert g.mass.tolist() == pytest.approx([720.0, 360.0])
    assert g.interface_thickness.tolist() == [0.2]
    assert g.material_names == ("concrete",)
    assert g.block_tags.tolist() == [9, 10] and g.interface_tags.tolist() == [4]


def test_each_region_keeps_its_own_material():
    pair = [AEMRegion("A", "brick", 1800.0, 0.2), AEMRegion("B", "concrete", 2400.0, 0.2)]
    g = build_block_graph(_two_regions(), pair, joints={("concrete", "brick"): "mortar"})
    assert g.region_materials == ("brick", "concrete") and g.material_names == ("mortar",)


def test_two_materials_need_a_joint_rule():
    pair = [AEMRegion("A", "brick", 1800.0, 0.2), AEMRegion("B", "concrete", 2400.0, 0.2)]
    with pytest.raises(ValueError, match="JOINT_MATERIAL: blocks of brick and concrete"):
        build_block_graph(_two_regions(), pair)
    g = build_block_graph(_two_regions(), pair, joints={("concrete", "brick"): "mortar"})
    assert [g.material_names[k] for k in g.interface_materials] == ["mortar"]


def test_a_cell_cannot_be_in_two_regions():
    with pytest.raises(ValueError, match="SHARED_CELL.*: 1$"):
        build_block_graph(_fem(*_grid(1, 1), groups={"Wall": [1], "Same": [1]}),
                          [WALL, AEMRegion("Same", "concrete", 2400.0, 0.2)])


# --- The graph itself -------------------------------------------------------


def test_a_regular_grid_is_silent_and_an_irregular_one_warns_once():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        g = build_block_graph(_fem(*_grid(4, 4)), [WALL])
    assert g.warnings == () and g.quality().max_angle_deg == pytest.approx(0.0, abs=1e-5)
    with pytest.warns(AEMMeshWarning) as seen:
        g = build_block_graph(_fem(*_grid(4, 4, jitter=0.25)), [WALL])
    assert len(seen) == 1 and "IRREGULAR_CELLS" in str(seen[0].message)
    assert g.quality().max_angle_deg > 5.0


def test_the_graph_is_read_only_and_repeatable():
    fem = _fem(*_grid(5, 4, jitter=0.2, triangles=True))
    bars = [AEMBar([(0.1, 0.1), (1.0, 0.8)], 1e-4, "steel")]
    one, two = (_quiet(fem, [WALL], bars=bars, first_block_tag=100, first_interface_tag=500)
                for _ in range(2))
    for name, value in vars(one).items():
        np.testing.assert_array_equal(value, getattr(two, name))
        if isinstance(value, np.ndarray):
            assert not value.flags.writeable
    assert one.block_tags[0] == 100 and one.interface_tags[0] == 500


def test_box_pairs_match_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(60):
        n, m = rng.integers(1, 40, 2)
        lo_a = rng.uniform(-5, 5, (n, 2))
        hi_a = lo_a + rng.exponential(1.0, (n, 2))
        lo_b = np.round(rng.uniform(-5, 5, (m, 2)))
        hi_b = lo_b + rng.integers(0, 4, (m, 2))
        want = {(i, j) for i in range(n) for j in range(m)
                if (lo_a[i] <= hi_b[j]).all() and (lo_b[j] <= hi_a[i]).all()}
        got = list(zip(*(v.tolist() for v in box_pairs(lo_a, hi_a, lo_b, hi_b))))
        assert len(got) == len(want) and set(got) == want


def test_a_real_gmsh_mesh_with_line_supports():
    from apeGmsh import apeGmsh

    with apeGmsh(model_name="aem_wall", verbose=False) as g:
        geo = g.model.geometry
        p = [geo.add_point(x, y, 0.0) for x, y in ((0, 0), (2, 0), (2, 1), (0, 1))]
        lines = [geo.add_line(p[k], p[(k + 1) % 4]) for k in range(4)]
        surface = geo.add_plane_surface(geo.add_curve_loop(lines))
        g.physical.add_surface([surface], name="Wall")
        g.physical.add(1, [lines[0]], name="Base")
        g.mesh.recipe.structured(size=0.25, recombine=True, fallback="strict")
        fem = g.mesh.queries.get_fem_data(dim=2)
    graph = build_block_graph(fem, [WALL], supports={"Base": (1, 1, 1)})
    assert (graph.num_blocks, graph.num_interfaces) == (32, 52)
    assert graph.fixity[:, 0].sum() == 8


# --- G9: speed --------------------------------------------------------------


def test_twenty_thousand_blocks_with_bars_take_seconds():
    """A fifth of G9's 100,000 blocks, in all of its 10 s: only a lost algorithm fails this."""
    n = 142
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    k = (i * (n + 1) + j).ravel() + 1
    x = np.linspace(0.0, 1.0, n + 1)
    xy = np.stack(np.meshgrid(x, x, indexing="ij"), axis=-1).reshape(-1, 2)
    fem = FEMData.from_arrays(xy, {"quad4": np.stack([k, k + n + 1, k + n + 2, k + 1], axis=1)},
                              groups={"Wall": np.arange(1, n * n + 1)})
    y = (np.arange(40) + 0.5) / 40
    bars = [AEMBar([(0.0, v), (1.0, v)], 1e-4, "steel") for v in y]
    start = time.perf_counter()
    g = build_block_graph(fem, [WALL], bars=bars)
    assert time.perf_counter() - start < 10.0
    assert len(g.crossing_areas) == 40 * (n - 1)
