"""ADR 0146 slice M2 without an engine: what the bridge writes for AEM blocks.

Expected values come from the geometry of the wall, or from the element's
documented command line, never from the block graph alone.
"""
from __future__ import annotations

import math
import re
import types
import warnings
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest

from apeGmsh.mesh.aem import AEMMeshWarning, AEMRegion, build_block_graph
from apeGmsh.mesh.aem._mesher2d import faces_on
from apeGmsh.mesh.FEMData import FEMData
from apeGmsh.opensees import OpenSeesModel, apeSees
from apeGmsh.opensees._internal.aem_file import AEMFile
from apeGmsh.opensees._internal.aem_gate import AEMUnweldedWarning
from apeGmsh.opensees._internal.build.errors import BridgeError
from apeGmsh.opensees._internal.replay_types import ReplaySlotTypeWarning
from apeGmsh.opensees.aem import (
    ALL_AEM, AEMShearStrengthWarning, Blocks, Concrete, Elastic, Steel,
)
from apeGmsh.opensees.emitter import live

from ._walls import (
    CONCRETE, ELASTIC, RHO, STEEL, T, E, G, chain, frame_mesh, seam_mesh, wall, wall_mesh,
)


def _deck(ops: apeSees, folder: Path, name: str = "case.tcl") -> list[str]:
    ops.tcl(str(folder / name))
    return (folder / name).read_text(encoding="utf-8").splitlines()


def _rows(deck: list[str], verb: str) -> list[list[str]]:
    return [line.split() for line in deck if line.startswith(verb + " ")]


# -- the deck -----------------------------------------------------------------

def test_two_blocks_write_the_documented_element_line(tmp_path: Path) -> None:
    # Two 0.25 x 0.25 blocks, one on the other. Mesh nodes 1..6, so blocks 7 and 8.
    ops, _ = wall(wall_mesh(1, 2, 0.25, 0.5))
    deck = _deck(ops, tmp_path)
    assert _rows(deck, "node") == [["node", "7", "0.125", "0.125"], ["node", "8", "0.125", "0.375"]]
    (element,) = _rows(deck, "element")
    assert element[1] == "LadrunoAEMInterface2D"
    assert element[3:5] == ["7", "8"]
    p0, p1 = np.array(element[5:9], float).reshape(2, 2)
    assert sorted([p0[0], p1[0]]) == [0.0, 0.25] and p0[1] == p1[1] == 0.25
    # The element takes (dy, -dx) of its face as the normal from i to j.
    assert -(p1 - p0)[0] > 0
    assert element[9:11] == ["0.2", "10"]
    assert " ".join(element[11:]) == (
        "-E 30000000000.0 -G 12500000000.0 -concrete 2500000.0 30000000.0 0.002 0.006 "
        "3000000.0 0.7 0.25 0.1 0.002 -gf 100.0 -wSep 0.002 -minStiff 0.0001")
    mass = RHO * T * 0.0625
    for row in _rows(deck, "mass"):
        assert np.allclose(np.array(row[2:], float), [mass, mass, mass * 0.125 / 12.0], rtol=1e-12)
    assert len(_rows(deck, "mass")) == 2
    assert _rows(deck, "fix") == [["fix", "7", "1", "1", "1"]]


def test_an_elastic_face_has_no_concrete_options(tmp_path: Path) -> None:
    ops, _ = wall(wall_mesh(1, 2, 0.5, 1.0), material=ELASTIC)
    assert _rows(_deck(ops, tmp_path), "element")[0][11:] == [
        "-E", "30000000000.0", "-G", "12500000000.0"]


@pytest.mark.parametrize("route", ["tcl", "py"])
def test_principal_and_gf2_reach_the_deck_and_the_model_file(tmp_path: Path, route: str) -> None:
    """Three columns of blocks of different sizes. The faces between two blocks
    of the web take the options, and the others keep the line they had."""
    x, y = np.array([0.0, 0.2, 0.3, 0.45]), np.array([0.0, 0.1, 0.35])
    at = np.arange(1, 13).reshape(4, 3)
    fem = FEMData.from_arrays(
        [(a, b) for a in x for b in y],
        {"quad4": [(at[a, b], at[a + 1, b], at[a + 1, b + 1], at[a, b + 1])
                   for a in range(3) for b in range(2)]},
        groups={"Web": [1, 2, 3, 4], "Edge": [5, 6]})

    def write(web: Concrete, folder: Path) -> tuple[list[list[str]], h5py.File]:
        ops = apeSees(fem, units="N_m_s", _artifacts=False)
        ops.model(ndm=2, ndf=3)
        ops.aem.blocks([AEMRegion("Web", "web", RHO, T), AEMRegion("Edge", "edge", RHO, T)],
                       materials={"web": web, "edge": CONCRETE},
                       joints={("web", "edge"): "edge"})
        folder.mkdir()
        getattr(ops, route)(str(folder / f"case.{route}"))
        text = (folder / f"case.{route}").read_text(encoding="utf-8")
        return ([re.findall(r"[^\s,'()]+", line) for line in text.splitlines()
                 if "LadrunoAEMInterface2D" in line], h5py.File(folder / "case.aem.h5"))

    # Without them the file has no new data either.
    before, plain = write(CONCRETE, tmp_path / "without")
    with plain:
        assert "GF_II" not in plain["INTERFACES"] and set(plain["INTERFACES/FLAGS"][:]) == {6}
    after, model = write(replace(CONCRETE, principal=True, GfII=250.0), tmp_path / "with")
    with model:
        flags, energy = model["INTERFACES/FLAGS"][:], model["INTERFACES/GF_II"][:]
        ids, middle = model["BLOCKS/ID"][:].tolist(), model["BLOCKS/CENTROID"][:]
        assert model["INTERFACES/ID"][:].tolist() == [int(r[2]) for r in after]
    size = [np.diff(edge)[np.searchsorted(edge, m) - 1] for edge, m in zip((x, y), middle.T)]
    volume = dict(zip(ids, size[0] * size[1] * T))
    assert len(set(np.round(list(volume.values()), 9))) == 6
    web = 0
    for old, new, flag, gf2 in zip(before, after, flags, energy):
        assert new[:len(old)] == old
        i, j = int(new[3]), int(new[4])
        if max(middle[ids.index(i), 0], middle[ids.index(j), 0]) > 0.3:
            assert (len(new), flag, gf2) == (len(old), 6, 0.0)
            continue
        web += 1
        assert new[len(old):-2] == ["-gfII", "250.0", "-principal"]
        assert [float(v) for v in new[-2:]] == pytest.approx([volume[i], volume[j]], rel=1e-12)
        assert (flag, gf2) == (6 + 8 + 16, 250.0)
    assert (web, len(after)) == (4, 7)


def test_a_bar_is_written_on_each_face_it_crosses(tmp_path: Path) -> None:
    ops, _ = wall(wall_mesh(2, 4, 1.0, 2.0), bars=True)
    crossed = [r for r in _rows(_deck(ops, tmp_path), "element") if "-rebar" in r]
    assert len(crossed) == 3  # four storeys
    for row in crossed:
        at = row.index("-rebar") + 1
        values = np.array(row[at:at + 13], float)
        assert values[0] == pytest.approx(0.05, abs=1e-5) and values[2] == pytest.approx(2.0e-4)
        assert np.abs(values[3:5]) == pytest.approx([0.0, 1.0])
        assert tuple(values[5:]) == STEEL.row()
    assert sorted(float(r[r.index("-rebar") + 2]) for r in crossed) == pytest.approx(
        [0.5, 1.0, 1.5])


@pytest.mark.parametrize("triangles", [False, True])
@pytest.mark.parametrize("column", [False, True])
def test_g7_no_node_is_free_and_massless(tmp_path: Path, triangles: bool, column: bool) -> None:
    if triangles and column:
        pytest.skip("one mesh kind at a time")
    ops, blocks = wall(wall_mesh(3, 4, 0.9, 1.2, triangles=triangles, column=column))
    if column:
        ops.element.FourNodeQuad(
            pg="Column", thickness=T, material=ops.nDMaterial.ElasticIsotropic(E=E, nu=0.2))
        with pytest.warns(AEMUnweldedWarning, match="nothing joins them"):
            deck = _deck(ops, tmp_path)
    else:
        deck = _deck(ops, tmp_path)
    nodes = {r[1] for r in _rows(deck, "node")}
    massive = {r[1] for r in _rows(deck, "mass")}
    held = {n for r in _rows(deck, "element") if r[1] != "LadrunoAEMInterface2D"
            for n in r[3:7]}
    assert nodes == massive | held
    assert len(massive) == len(blocks.graph.block_tags)
    assert bool(held) == column
    used = {n for r in _rows(deck, "element") if r[1] == "LadrunoAEMInterface2D" for n in r[3:5]}
    assert used == massive


def test_block_and_mesh_node_tags_do_not_meet(tmp_path: Path) -> None:
    fem = wall_mesh(3, 4, 0.9, 1.2)
    before = set(map(int, fem.nodes.ids))
    ops, blocks = wall(fem)
    assert before.isdisjoint(map(int, blocks.graph.block_tags))
    assert set(map(int, fem.nodes.ids)) == before  # the caller's snapshot is untouched
    assert set(map(int, ops.fem.nodes.ids)) == before | set(map(int, blocks.graph.block_tags))
    assert {r[1] for r in _rows(_deck(ops, tmp_path), "node")} == set(
        map(str, blocks.graph.block_tags))


def test_the_name_selects_the_blocks(tmp_path: Path) -> None:
    ops, blocks = wall(wall_mesh(2, 2, 1.0, 1.0))
    with ops.pattern.Plain(series=ops.timeSeries.Linear()) as p:
        p.load(pg="aem", forces=(1.0, 0.0, 0.0))
    loads = [ln.split() for ln in _deck(ops, tmp_path) if ln.strip().startswith("load ")]
    assert {r[1] for r in loads} == set(map(str, blocks.graph.block_tags))


# -- loads --------------------------------------------------------------------

@pytest.mark.parametrize("triangles", [False, True])
def test_face_loads_keep_the_force_and_the_moment(triangles: bool) -> None:
    fem = wall_mesh(4, 3, 1.2, 0.9, triangles=triangles, jitter=0.2)
    _, blocks = wall(fem)
    traction = np.array([3.0e4, -2.0e5])
    loads = dict(blocks.face_loads("Top", traction))
    at = dict(zip(map(int, blocks.graph.block_tags), blocks.graph.centroids))
    total = np.array(list(loads.values()))
    assert np.allclose(total[:, :2].sum(axis=0), traction * 1.2 * T, rtol=1e-12)
    moment = sum(m + at[n][0] * fy - at[n][1] * fx for n, (fx, fy, m) in loads.items())
    assert moment == pytest.approx((0.6 * traction[1] - 0.9 * traction[0]) * 1.2 * T, rel=1e-12)
    assert set(blocks.on("Top")) == set(loads)


def test_weights_add_up_to_the_wall() -> None:
    _, blocks = wall(wall_mesh(4, 3, 1.2, 0.9, jitter=0.2))
    total = np.array([f for _, f in blocks.weights((0.0, -9.81))]).sum(axis=0)
    assert np.allclose(total, [0.0, -9.81 * RHO * T * 1.2 * 0.9, 0.0], rtol=1e-12)


def test_a_traction_on_cells_is_refused() -> None:
    _, blocks = wall(wall_mesh(2, 2, 1.0, 1.0))
    with pytest.raises(ValueError, match="needs a group of edges"):
        blocks.face_loads("Wall", (0.0, 1.0))
    assert len(blocks.on("Wall")) == 4


@pytest.mark.parametrize("turn, origin", [(0.0, (0.0, 0.0)), (0.6, (5.0e4, -2.0e4))])
@pytest.mark.parametrize("spans, free", [
    (((0.0, 0.4),), ((0.4, 1.0),)),
    (((0.2, 0.5),), ((0.0, 0.2), (0.5, 1.0))),            # the bond is in the middle
    (((0.1, 0.3), (0.3, 0.6)), ((0.0, 0.1), (0.6, 1.0))),  # two bonds that meet
    (((0.6, 0.9), (0.0, 0.3)), ((0.3, 0.6), (0.9, 1.0))),  # not in order along the face
])
def test_a_partly_bonded_face_is_loaded_where_it_is_free(
    spans: tuple[tuple[float, float], ...], free: tuple[tuple[float, float], ...],
    turn: float, origin: tuple[float, float],
) -> None:
    _, blocks = wall(seam_mesh(*spans, turn=turn, origin=origin), material=ELASTIC)
    c, s = math.cos(turn), math.sin(turn)
    # The traction pushes against the face, and turns with it.
    ((tag, force),) = blocks.face_loads("Seam", (1.0e5 * s, -1.0e5 * c))
    total = -1.0e5 * T * sum(b - a for a, b in free)
    # About the centroid of the lower block, at x = 0.5 of its face.
    moment = -1.0e5 * T * sum((b - a) * ((a + b) / 2.0 - 0.5) for a, b in free)
    assert force == pytest.approx((-s * total, c * total, moment), rel=1e-6, abs=1e-3)
    assert blocks.on("Seam") == (tag,) == (int(blocks.graph.block_tags[0]),)


@pytest.mark.parametrize("spans", [((0.0, 1.0),), ((0.0, 0.5), (0.5, 1.0))])
def test_a_bonded_seam_is_not_a_free_face(spans: tuple[tuple[float, float], ...]) -> None:
    fem = seam_mesh(*spans)
    _, blocks = wall(fem, material=ELASTIC)
    with pytest.raises(ValueError, match="no block has a free face on 'Seam'"):
        blocks.face_loads("Seam", (0.0, -1.0e5))
    with pytest.raises(ValueError, match="no block has a free face on 'Seam'"):
        blocks.on("Seam")
    # supports= reads the same graph the same way.
    with pytest.raises(ValueError, match="AEM.SUPPORT"):
        wall(fem, supports={"Seam": (1, 1, 1)})


def test_a_short_seam_at_a_sharp_corner_leaves_the_other_edge_whole() -> None:
    """Both ends of the seam are within the bond tolerance of the slanted edge,
    but the seam runs along the edge below it."""
    long, short = 1.0, 4.0e-4
    xy = np.array([
        (0.0, 0.5), (long, 0.5), (long, 0.521),  # a triangle with a corner of 1.2 degrees
        (0.0, 0.5 - short), (short, 0.5 - short), (short, 0.5), (0.0, 0.5)])
    fem = FEMData.from_arrays(
        xy, {"tri3": np.array([[1, 2, 3]]), "quad4": np.array([[4, 5, 6, 7]])},
        groups={"Wall": [1, 2]}, node_groups={"Base": [4, 5], "Slant": [1, 3], "Under": [1, 2]})
    _, blocks = wall(fem)
    for group, length in (("Slant", math.hypot(long, 0.021)), ("Under", long - short)):
        ((_, force),) = blocks.face_loads(group, (0.0, -1.0e5))
        assert force[1] == pytest.approx(-1.0e5 * T * length, rel=1e-9), group


def test_an_open_seam_is_loaded_on_both_sides() -> None:
    fem = seam_mesh((0.0, 0.5), (0.5, 1.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", AEMMeshWarning)
        graph = build_block_graph(fem, [AEMRegion("Wall", "concrete", RHO, T)],
                                  bond_nonconforming=False)
    held, faces = faces_on(fem, graph, "Seam")
    assert held.tolist() == [0, 1, 2]
    assert np.linalg.norm(faces[:, 1] - faces[:, 0], axis=1) == pytest.approx([1.0, 0.5, 0.5])


def test_a_group_of_other_cells_is_refused() -> None:
    _, blocks = wall(wall_mesh(2, 2, 1.0, 1.0, column=True))
    for call in (lambda: blocks.face_loads("Column", (1.0e5, 0.0)), lambda: blocks.on("Column")):
        with pytest.raises(ValueError, match="none of them is a block"):
            call()


# -- the explicit step ----------------------------------------------------------

@pytest.mark.parametrize("weight", [0.0, 0.2, 1.0])
def test_the_time_step_counts_the_whole_dowel(weight: float) -> None:
    """One free 0.1 x 0.4 block on a fixed one, with a thick bar at mid-width.

    With one free block the step is exact, so it equals ``2 / w_max`` of the
    two coupled motions, sway and rotation, or of the axial one.
    """
    b, h, area = 0.1, 0.4, 2.0e-3
    steel = Steel(E=200.0e9, G=77.0e9, fy=420.0e6, fu=550.0e6, shear_weight=weight)
    _, blocks = wall(wall_mesh(1, 2, b, 2.0 * h), material=ELASTIC, bars=True, bar_area=area,
                     steel=steel)
    x = (np.arange(10) + 0.5) / 10.0 * b - b / 2.0
    axial = (E * T * b + steel.E * area) / h
    shear = (G * T * b + steel.G * area) / h
    bend = E * T * b / h * np.mean(x**2)
    mass = RHO * T * b * h
    inertia = mass * (b**2 + h**2) / 12.0
    k = np.array([[shear, shear * h / 2.0], [shear * h / 2.0, shear * h**2 / 4.0 + bend]])
    m = np.array([mass, inertia])
    w2 = max(axial / mass, np.linalg.eigvalsh(k / np.sqrt(np.outer(m, m)))[-1])
    assert w2 > axial / mass  # the dowel is in the governing motion
    assert blocks.time_step() == pytest.approx(2.0 / math.sqrt(w2), rel=1e-6)


def test_the_time_step_counts_2g_in_a_grid() -> None:
    """In a wide grid of squares the fastest motion is every block spinning alike:
    four faces of stiffness ``2 G T`` slip, so ``w^2 = 24 G / (rho h^2)``. The
    step leaves some room, so ``G = E`` here: at ``E / 2`` it hides a missing 2."""
    h = 0.1
    _, blocks = wall(wall_mesh(8, 8, 8 * h, 8 * h), material=Elastic(E=E, G=E), supports={})
    limit = 2.0 / math.sqrt(24.0 * E / (RHO * h**2))
    assert 0.7 * limit < blocks.time_step() <= limit


def test_the_time_step_without_shear_stiffness_is_quiet() -> None:
    _, blocks = wall(wall_mesh(2, 2, 1.0, 1.0), material=Elastic(E=E, G=0.0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        step = blocks.time_step()
    assert 0.0 < step < math.inf


# -- the model file -------------------------------------------------------------

@pytest.mark.parametrize("route", ["tcl", "py"])
def test_g6_the_model_file_carries_the_deck_tags(tmp_path: Path, route: str) -> None:
    ops, blocks = wall(wall_mesh(2, 3, 0.8, 1.2), bars=True)
    ops.recorder.Ladruno(file="out.ladruno", nodal_responses=("displacement",), energy=True)
    deck = tmp_path / f"case.{route}"
    getattr(ops, route)(str(deck))
    text = deck.read_text(encoding="utf-8")
    line = next(ln for ln in text.splitlines() if "ladruno" in ln and "recorder" in ln)
    if route == "tcl":
        assert ("recorder ladruno out.ladruno -aemModel "
                "[file join [file dirname [info script]] {case.aem.h5}] -N displacement") in line
        assert line.endswith("-G energy")
        elements = [r[2:5] for r in _rows(text.splitlines(), "element")]
    else:
        assert ("'-aemModel', os.path.join(os.path.dirname(os.path.abspath(__file__)), "
                "\"case.aem.h5\"), '-N'") in line
        compile(text, str(deck), "exec")
        elements = [re.findall(r"\d+", m.group(1)) for m in re.finditer(
            r"ops\.element\('LadrunoAEMInterface2D', (\d+, \d+, \d+),", text)]
    with h5py.File(tmp_path / "case.aem.h5") as f:
        assert {k: f.attrs[k][0] for k in ("FORMAT", "GENERATOR", "UNIT_FORCE", "NDM")} == {
            "FORMAT": b"ladruno-aem-model", "GENERATOR": b"apeGmsh", "UNIT_FORCE": b"N", "NDM": 2}
        ids = f["BLOCKS/ID"][:]
        pairs = ids[f["INTERFACES/BLOCK_PAIRS"][:]]
        stored = np.column_stack([f["INTERFACES/ID"][:], pairs])
        assert np.array_equal(stored, np.array(elements, dtype=int))
        assert np.array_equal(ids, blocks.graph.block_tags)
        assert f["BLOCKS/MASS"][:].sum() == pytest.approx(RHO * T * 0.8 * 1.2, rel=1e-12)
        corners = f["BLOCKS/VERTICES"][:]
        assert corners.min(axis=0) == pytest.approx([0.0, 0.0])
        assert corners.max(axis=0) == pytest.approx([0.8, 1.2])
        assert tuple(f["INTERFACES/MAT_PARAMS"][0]) == (
            CONCRETE.E, CONCRETE.G, CONCRETE.ft, CONCRETE.fc, 0.002, 0.006, CONCRETE.tau0,
            CONCRETE.mu, 0.25, 0.1, 1.0e-4, 0.002, CONCRETE.Gf, CONCRETE.w_sep)
        assert tuple(f["INTERFACES/REBARS/MAT_PARAMS"][0]) == STEEL.row()
        assert len(f["INTERFACES/REBARS/IFACE_IDX"]) == 2


@pytest.mark.parametrize("keep_bars", [False, True])
@pytest.mark.parametrize("route", ["tcl", "py"])
def test_the_deck_and_the_model_file_agree_on_2g_face_by_face(
    tmp_path: Path, route: str, keep_bars: bool,
) -> None:
    ops, _ = wall(frame_mesh(0.25), bars=True, keep_bars=keep_bars)
    deck = tmp_path / f"case.{route}"
    getattr(ops, route)(str(deck))
    rows = [re.findall(r"[^\s,'()]+", line) for line in deck.read_text(encoding="utf-8").splitlines()
            if "LadrunoAEMInterface2D" in line]
    # Only the three faces inside the column, which is one block wide, keep G.
    level = np.array([(float(r[6]) + float(r[8])) / 2.0 for r in rows])
    grid = np.array(["-gridShear" in r for r in rows])
    assert np.array_equal(grid, level > 3.5 * 0.25) and (~grid).sum() == 3
    # The engine doubles G itself, and the bars keep their own.
    assert {float(r[r.index("-G") + 1]) for r in rows} == {G}
    assert {tuple(map(float, r[r.index("-rebar") + 6:][:8])) for r in rows if "-rebar" in r} == {
        STEEL.row()}
    with h5py.File(tmp_path / "case.aem.h5") as f:
        assert f["INTERFACES/ID"][:].tolist() == [int(r[2]) for r in rows]
        assert f["INTERFACES/FLAGS"][:].tolist() == [
            (4 if g else 0) + (0 if keep_bars else 2) for g in grid]
        assert set(f["INTERFACES/MAT_PARAMS"][:, 1]) == {G}


def test_a_foreign_model_file_stops_the_deck_too(tmp_path: Path) -> None:
    ops, _ = wall(wall_mesh(2, 2, 1.0, 1.0))
    (tmp_path / "case.aem.h5").write_text("mine")
    with pytest.raises(BridgeError, match="refusing to overwrite"):
        ops.tcl(str(tmp_path / "case.tcl"))
    assert (tmp_path / "case.aem.h5").read_text() == "mine"
    assert not (tmp_path / "case.tcl").exists()


def test_its_own_model_file_is_replaced(tmp_path: Path) -> None:
    ops, _ = wall(wall_mesh(2, 2, 1.0, 1.0))
    ids = []
    for _ in range(2):
        ops.tcl(str(tmp_path / "case.tcl"))
        with h5py.File(tmp_path / "case.aem.h5") as f:
            ids.append(f.attrs["SET_ID"][0])
    assert ids[0] != ids[1]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["case.aem.h5", "case.tcl"]


def test_a_deck_needs_units(tmp_path: Path) -> None:
    ops, _ = wall(wall_mesh(2, 2, 1.0, 1.0), units=None)
    with pytest.raises(BridgeError, match="construct the bridge with units="):
        ops.tcl(str(tmp_path / "case.tcl"))
    assert not list(tmp_path.iterdir())


def test_the_archive_holds_the_blocks_and_refuses_a_replay(tmp_path: Path) -> None:
    ops, blocks = wall(wall_mesh(2, 2, 1.0, 1.0), bars=True)
    ops.h5(str(tmp_path / "model.h5"))
    with warnings.catch_warnings():
        # Nothing to recover: the archive is never replayed.
        warnings.simplefilter("error", ReplaySlotTypeWarning)
        model = OpenSeesModel.from_h5(str(tmp_path / "model.h5"))
    assert len(model.elements()) == len(blocks.graph.interface_tags)
    for kind in ("tcl", "py"):
        with pytest.raises(NotImplementedError, match="archive declares AEM blocks"):
            model.build(kind)


def test_a_live_run_writes_one_model_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second recorder must not change the file the first one names."""
    calls: list[tuple[object, ...]] = []
    engine = types.ModuleType("engine")
    engine.recorder = lambda *args: calls.append(args)  # type: ignore[attr-defined]
    monkeypatch.setattr(live, "_get_ops", lambda: engine)
    _, blocks = wall(wall_mesh(2, 2, 1.0, 1.0))
    emitter = live.LiveOpsEmitter(wipe=False)
    emitter._aem_file = AEMFile.of(blocks, blocks.fem)
    emitter._aem_file.tags = {k: k + 1 for k in range(len(blocks.graph.interface_tags))}
    model, ids = tmp_path / "r1.aem.h5", []
    for name in ("r1", "r2"):
        emitter.recorder("ladruno", str(tmp_path / f"{name}.ladruno"), "-N", "displacement")
        with h5py.File(model) as f:
            ids.append(f.attrs["SET_ID"][0])
    assert ids[0] == ids[1]
    assert [c[2:4] for c in calls] == [("-aemModel", str(model))] * 2
    assert [p.name for p in tmp_path.iterdir()] == ["r1.aem.h5"]


# -- refusals -------------------------------------------------------------------

@pytest.mark.parametrize("system", ["BandSPD", "ProfileSPD", "Diagonal"])
def test_concrete_needs_a_full_matrix(tmp_path: Path, system: str) -> None:
    ops, _ = wall(wall_mesh(2, 2, 1.0, 1.0))
    chain(ops, system)
    with pytest.raises(BridgeError, match="unsymmetric stiffness"):
        ops.tcl(str(tmp_path / "case.tcl"))


def test_an_undeclared_system_is_refused(tmp_path: Path) -> None:
    ops, _ = wall(wall_mesh(2, 2, 1.0, 1.0))
    ops.analysis.Static()
    with pytest.raises(BridgeError, match="ProfileSPD"):
        ops.tcl(str(tmp_path / "case.tcl"))


def test_elastic_blocks_and_explicit_steps_take_any_system(tmp_path: Path) -> None:
    ops, _ = wall(wall_mesh(2, 2, 1.0, 1.0), material=ELASTIC)
    chain(ops, "BandSPD")
    ops.tcl(str(tmp_path / "elastic.tcl"))
    ops, _ = wall(wall_mesh(2, 2, 1.0, 1.0))
    ops.constraints.Plain()
    ops.numberer.Plain()
    ops.system.Diagonal()
    ops.algorithm.Linear()
    ops.integrator.CentralDifference()
    ops.analysis.Transient()
    ops.tcl(str(tmp_path / "explicit.tcl"))


def test_a_cell_is_a_block_or_an_element(tmp_path: Path) -> None:
    ops, _ = wall(wall_mesh(2, 2, 1.0, 1.0))
    ops.element.FourNodeQuad(
        pg="Wall", thickness=T, material=ops.nDMaterial.ElasticIsotropic(E=E, nu=0.2))
    with pytest.raises(BridgeError, match="already AEM blocks"):
        ops.tcl(str(tmp_path / "case.tcl"))


@pytest.mark.parametrize("what", ["fix", "load"])
def test_the_corners_of_blocks_take_nothing(tmp_path: Path, what: str) -> None:
    ops, _ = wall(wall_mesh(2, 2, 1.0, 1.0))
    if what == "fix":
        ops.fix(pg="Base", dofs=(1, 1, 1))
    else:
        with ops.pattern.Plain(series=ops.timeSeries.Linear()) as p:
            p.load(pg="Top", forces=(1.0, 0.0, 0.0))
    with pytest.raises(BridgeError, match="one node at its centroid"):
        ops.tcl(str(tmp_path / "case.tcl"))


def test_one_declaration_per_model() -> None:
    ops, _ = wall(wall_mesh(2, 2, 1.0, 1.0))
    with pytest.raises(ValueError, match="already has AEM blocks"):
        ops.aem.blocks([AEMRegion("Wall", "concrete", RHO, T)], materials={"concrete": CONCRETE})


def test_a_refused_call_leaves_nothing_behind() -> None:
    fem = wall_mesh(2, 2, 1.0, 1.0)
    ops = apeSees(fem, _artifacts=False)
    region = [AEMRegion("Wall", "concrete", RHO, T)]
    with pytest.raises(ValueError, match="ndm=2, ndf=3"):
        ops.aem.blocks(region, materials={"concrete": CONCRETE})
    ops.model(ndm=2, ndf=3)
    long = Concrete(E=E, G=G, ft=2.5e6, fc=30e6, Gf=20.0, w_sep=1e-3, tau0=3e6, mu=0.7)
    for materials, error, match in (
        ({}, ValueError, "no entry for 'concrete'"),
        ({"concrete": STEEL}, TypeError, "must be Elastic or Concrete"),
        ({"concrete": long}, ValueError, "AEM.SNAP_BACK"),
    ):
        with pytest.raises(error, match=match):
            ops.aem.blocks(region, materials=materials)
    with pytest.raises(ValueError, match="already names a physical group"):
        ops.aem.blocks(region, materials={"concrete": CONCRETE}, name="Wall")
    assert ops.fem is fem
    assert not ops._primitives


# -- cracking that snaps back -----------------------------------------------------

def _onset(s: float, t: float, G: float, Gf: float, GfII: float, ft: float = 2.5e6) -> float:
    """The limit where a face cracks under the tension ``s`` and the shear ``t``."""
    return 2.0 * (Gf * s**2 + GfII * t**2) / (
        ft * math.hypot(s, t) * (s**2 / E + t**2 / G))


@pytest.mark.parametrize("grid", [False, True])
@pytest.mark.parametrize("GfII", [None, 150.0, 1000.0])
@pytest.mark.parametrize("tau0, mu, principal", [
    (3.0e6, 0.7, False), (1.0e6, 0.7, False), (6.0e6, 0.7, False),
    (3.0e6, 0.7, True), (1.75e6, 0.7, True), (6.0e6, 0.7, True), (6.0e6, 0.0, True)])
def test_the_longest_spring_is_the_least_over_the_crack_line(
    tau0: float, mu: float, principal: bool, GfII: float | None, grid: bool,
) -> None:
    ft = 2.5e6
    m = replace(CONCRETE, tau0=tau0, mu=mu, principal=principal, GfII=GfII)
    use = (2.0 * G if grid else G, 100.0, 100.0 if GfII is None else GfII)
    share = np.linspace(0.0, 1.0, 501)
    line = ([(ft * a, tau0 - mu * ft * a) for a in share]
            + [(ft, (tau0 - mu * ft) * a) for a in share]) if principal else [
                (ft * a, tau0 * (1.0 - a)) for a in share]
    assert m.longest_spring(grid=grid) == pytest.approx(min(_onset(*p, *use) for p in line), rel=1e-5)
    # Never more than pure tension or pure shear allow.
    ends = 2.0 * E * 100.0 / ft**2, 2.0 * use[0] * use[2] / (ft * tau0)
    assert m.longest_spring(grid=grid) <= min(ends) * (1.0 + 1e-12)


def test_without_shear_the_longest_spring_is_that_of_tension() -> None:
    for change in ({"G": 0.0}, {"tau0": 0.0}):
        assert replace(CONCRETE, **change).longest_spring(grid=True) == 2.0 * E * 100.0 / 2.5e6**2


def test_snap_back_is_judged_face_by_face() -> None:
    """At 0.35 m the faces of a grid pass, and those of a single row do not."""
    assert CONCRETE.longest_spring(grid=False) == pytest.approx(1.0 / 3.0)
    assert CONCRETE.longest_spring(grid=True) == pytest.approx(2.0 / 3.0)
    wall(wall_mesh(2, 2, 0.7, 0.7))
    with pytest.raises(ValueError, match=r"AEM.SNAP_BACK: 'concrete' has springs 0\.35 long.*"
                                         r"0\.333 .*raise GfII, or lower tau0"):
        wall(frame_mesh(0.35))
    wall(frame_mesh(0.35), material=replace(CONCRETE, GfII=120.0))
    with pytest.raises(ValueError, match=r"from 0\.96 \(2 E Gf / ft\^2\).*raise Gf$"):
        wall(wall_mesh(2, 2, 2.0, 2.0), material=replace(CONCRETE, GfII=1000.0))


# -- the concrete ---------------------------------------------------------------

def test_a_high_tau0_warns_once_per_material() -> None:
    high = replace(CONCRETE, tau0=6.0e6)
    with pytest.warns(AEMShearStrengthWarning, match=r"'concrete' has tau0 = 2\.4 ft.*tau0 near "
                                                     r"ft, or principal=True") as caught:
        wall(wall_mesh(3, 3, 0.3, 0.3), material=high)
    assert len(caught) == 1 and caught[0].filename.endswith("_walls.py")
    with warnings.catch_warnings():
        warnings.simplefilter("error", AEMShearStrengthWarning)
        for quiet in (CONCRETE, ELASTIC, replace(high, principal=True),
                      replace(CONCRETE, tau0=1.5 * CONCRETE.ft)):
            wall(wall_mesh(3, 3, 0.3, 0.3), material=quiet)


@pytest.mark.parametrize("change, match", [
    ({"tau0": 0.0}, "needs G > 0 and tau0 > 0"), ({"G": 0.0}, "needs G > 0 and tau0 > 0"),
    ({"tau0": 1.74e6}, r"tau0 >= mu \* ft = 1\.75e\+06, got 1\.74e\+06: raise tau0 or lower mu"),
])
def test_principal_refuses_what_the_fork_refuses(change: dict[str, float], match: str) -> None:
    replace(CONCRETE, **change)
    with pytest.raises(ValueError, match=match):
        replace(CONCRETE, principal=True, **change)
    # 0.55 * 3.0e6 rounds up past 1.65e6, and the fork forgives that.
    replace(CONCRETE, principal=True, mu=0.55, ft=3.0e6, tau0=1.65e6)


@pytest.mark.parametrize("bad", [{"ft": 0.0}, {"Gf": -1.0}, {"E": float("nan")}, {"mu": -0.1},
                                 {"eps_cu": 0.001}, {"E": 1.4e10}, {"w_sep": "2"},
                                 {"GfII": 0.0}, {"GfII": float("inf")}, {"principal": 1}])
def test_concrete_refuses_bad_values(bad: dict[str, object]) -> None:
    good = {"E": E, "G": G, "ft": 2.5e6, "fc": 30e6, "Gf": 100.0, "w_sep": 2e-3, "tau0": 3e6,
            "mu": 0.7}
    with pytest.raises(ValueError):
        Concrete(**{**good, **bad})  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Elastic(E=0.0, G=G)
    with pytest.raises(ValueError):
        Steel(E=2e11, G=8e10, fy=4e8, fu=5e8, hardening=1.0)


def test_the_family_is_complete() -> None:
    assert ALL_AEM == (Blocks,)
