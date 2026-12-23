"""ADR 0146 slice M2 without an engine: what the bridge writes for AEM blocks.

Expected values come from the geometry of the wall, or from the element's
documented command line, never from the block graph alone.
"""
from __future__ import annotations

import re
from pathlib import Path

import h5py
import numpy as np
import pytest

from apeGmsh.mesh.aem import AEMRegion
from apeGmsh.opensees import OpenSeesModel, apeSees
from apeGmsh.opensees._internal.aem_gate import AEMUnweldedWarning
from apeGmsh.opensees._internal.build.errors import BridgeError
from apeGmsh.opensees.aem import ALL_AEM, Blocks, Concrete, Elastic, Steel

from ._walls import CONCRETE, ELASTIC, RHO, STEEL, T, E, G, chain, wall, wall_mesh


def _deck(ops: apeSees, folder: Path, name: str = "case.tcl") -> list[str]:
    ops.tcl(str(folder / name))
    return (folder / name).read_text(encoding="utf-8").splitlines()


def _rows(deck: list[str], verb: str) -> list[list[str]]:
    return [line.split() for line in deck if line.startswith(verb + " ")]


# -- the deck -----------------------------------------------------------------

def test_two_blocks_write_the_documented_element_line(tmp_path: Path) -> None:
    # Two 0.5 x 0.5 blocks, one on the other. Mesh nodes 1..6, so blocks 7 and 8.
    ops, _ = wall(wall_mesh(1, 2, 0.5, 1.0))
    deck = _deck(ops, tmp_path)
    assert _rows(deck, "node") == [["node", "7", "0.25", "0.25"], ["node", "8", "0.25", "0.75"]]
    (element,) = _rows(deck, "element")
    assert element[1] == "LadrunoAEMInterface2D"
    assert element[3:5] == ["7", "8"]
    p0, p1 = np.array(element[5:9], float).reshape(2, 2)
    assert sorted([p0[0], p1[0]]) == [0.0, 0.5] and p0[1] == p1[1] == 0.5
    # The element takes (dy, -dx) of its face as the normal from i to j.
    assert -(p1 - p0)[0] > 0
    assert element[9:11] == ["0.2", "10"]
    assert " ".join(element[11:]) == (
        "-E 30000000000.0 -G 12500000000.0 -concrete 2500000.0 30000000.0 0.002 0.006 "
        "3000000.0 0.7 0.25 0.1 0.002 -gf 100.0 -wSep 0.002 -minStiff 0.0001")
    mass = RHO * T * 0.25
    for row in _rows(deck, "mass"):
        assert np.allclose(np.array(row[2:], float), [mass, mass, mass * 0.5 / 12.0], rtol=1e-12)
    assert len(_rows(deck, "mass")) == 2
    assert _rows(deck, "fix") == [["fix", "7", "1", "1", "1"]]


def test_an_elastic_face_has_no_concrete_options(tmp_path: Path) -> None:
    ops, _ = wall(wall_mesh(1, 2, 0.5, 1.0), material=ELASTIC)
    assert _rows(_deck(ops, tmp_path), "element")[0][11:] == [
        "-E", "30000000000.0", "-G", "12500000000.0"]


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
    model = OpenSeesModel.from_h5(str(tmp_path / "model.h5"))
    assert len(model.elements()) == len(blocks.graph.interface_tags)
    for kind in ("tcl", "py"):
        with pytest.raises(NotImplementedError, match="archive declares AEM blocks"):
            model.build(kind)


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


@pytest.mark.parametrize("bad", [{"ft": 0.0}, {"Gf": -1.0}, {"E": float("nan")}, {"mu": -0.1},
                                 {"eps_cu": 0.001}, {"E": 1.4e10}, {"w_sep": "2"}])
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
