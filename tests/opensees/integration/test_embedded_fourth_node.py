"""A tie on a face that is not horizontal gets a fourth retained node (#3547).

``ASDEmbeddedNodeElement`` with three retained nodes and a slave that ties
translations drops the height of the slave from its local coordinates, so
its weights are wrong on every triangle that is not horizontal. With four
retained nodes it takes its tetrahedron branch, which is right.

The oracle is the element's own arithmetic, written here from
``ASDEmbeddedNodeElement.cpp`` (:func:`engine_weights`), against the affine
coordinates of the slave (:func:`affine`): every line of a deck must give
the slave a field that is linear in space. ``tests/opensees/live/
test_tie_planes_live.py`` runs the element itself.
"""
from __future__ import annotations

import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import h5py
import numpy as np
import pytest

from apeGmsh._kernel.records._constraints import InterpolationRecord
from apeGmsh.opensees import OpenSeesModel
from apeGmsh.opensees._internal.build.embedded_host import (
    WEIGHT_TOL,
    EmbeddedHosts,
    embedded_hosts,
    triangle_weight_error,
)
from apeGmsh.opensees._internal.build.errors import BridgeError
from apeGmsh.opensees._internal.compose import (
    ArchivedTieWeightsWarning,
    ReplaySkippedStreamWarning,
)
from apeGmsh.opensees.emitter.recording import RecordingEmitter

from tests.opensees._helpers.tag_plan import emit_tags, solid_rows
from tests.opensees._helpers.tied_blocks import (
    JOINTS,
    SOLIDS,
    blocks,
    bridge,
    chain,
    turn,
)

EXACT = 1.0e-9


# ---------------------------------------------------------------------------
# The element's arithmetic
# ---------------------------------------------------------------------------

def engine_weights(xs: np.ndarray, p: np.ndarray) -> np.ndarray:
    """The weights ``ASDEmbeddedNodeElement`` gives the 3 or 4 retained
    nodes ``xs`` for a slave at ``p`` that ties translations."""
    d = p - xs[0]
    e1, e2 = xs[1] - xs[0], xs[2] - xs[0]
    if len(xs) == 4:
        loc = np.linalg.inv(np.column_stack([e1, e2, xs[3] - xs[0]])) @ d
    else:
        n = np.cross(e1, e2)
        inv = np.linalg.inv(np.column_stack([e1, e2, n / np.linalg.norm(n)]))
        inv[:, 2] = 0.0          # the fault: TRI_3D_U and TRI_3D_UP
        loc = (inv @ d)[:2]
    return np.concatenate([[1.0 - loc.sum()], loc])


def affine(tri: np.ndarray, p: np.ndarray) -> np.ndarray:
    """The right weights of the projection of ``p`` on ``tri``."""
    a = np.column_stack([tri[1] - tri[0], tri[2] - tri[0]])
    xi, eta = np.linalg.lstsq(a, p - tri[0], rcond=None)[0]
    return np.array([1.0 - xi - eta, xi, eta])


#: The triangles of the issue, each with its slave at weights .5, .25, .25,
#: and the weights the engine gives them.
_TRIANGLES = {
    "horizontal": ([[0, 0, 0], [1, 0, 0], [0, 1, 0]], (0.5, 0.25, 0.25)),
    "vertical": ([[0, 0, 0], [0, 1, 0], [0, 0, 1]], (0.75, 0.25, 0.0)),
    "inclined": ([[0, 0, 0], [1, 0, 0], [0, 1, 1]], (0.625, 0.25, 0.125)),
}


@pytest.mark.parametrize("name", _TRIANGLES)
def test_the_error_is_the_one_of_the_element(name):
    xs, engine = _TRIANGLES[name]
    tri = np.array(xs, dtype=float)
    p = np.array([0.5, 0.25, 0.25]) @ tri
    assert engine_weights(tri, p) == pytest.approx(engine, abs=1e-12)
    want = np.abs(engine_weights(tri, p) - affine(tri, p)).max()
    assert triangle_weight_error(tri[None], p[None])[0] == pytest.approx(
        want, abs=1e-12)


def test_the_error_is_right_on_random_triangles_and_gaps():
    rng = np.random.default_rng(3547)
    tri, p = rng.normal(size=(200, 3, 3)), rng.normal(size=(200, 3))
    want = [np.abs(engine_weights(t, q) - affine(t, q)).max()
            for t, q in zip(tri, p)]
    assert triangle_weight_error(tri, p) == pytest.approx(want, rel=1e-8)


def test_a_slave_level_with_the_first_corner_needs_no_fourth_node():
    # The dropped term is the height over the first corner, so a slave at
    # that height is right on a vertical triangle too, and its line stays.
    tri = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    p = np.array([0.0, 0.4, 0.0])
    assert triangle_weight_error(tri[None], p[None])[0] < WEIGHT_TOL
    assert engine_weights(tri, p) == pytest.approx(affine(tri, p))


# ---------------------------------------------------------------------------
# The lines of a deck
# ---------------------------------------------------------------------------

def _lines(ops: Any) -> list[tuple[int, list[int], dict[str, Any]]]:
    """``(slave, retained nodes, keywords)`` of every line the bridge
    writes."""
    rec = RecordingEmitter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ops.build().emit(rec)
    return [(int(a[1]), [int(n) for n in a[2:]], kw)
            for name, a, kw in rec.calls if name == "embeddedNode"]


def _check_lines(fem: Any, lines: Any, *, gap: bool = False) -> None:
    """Every line gives the slave its right weights: exactly on the plane,
    and off it a linear field at its true position."""
    ids = {int(n): i for i, n in enumerate(fem.nodes.ids)}
    xyz = np.asarray(fem.nodes.coords, dtype=float)
    assert lines
    for slave, nodes, _kw in lines:
        xs, p = xyz[[ids[n] for n in nodes]], xyz[ids[slave]]
        w = engine_weights(xs, p)
        assert w.sum() == pytest.approx(1.0, abs=EXACT)
        if len(nodes) == 4:
            assert w @ xs == pytest.approx(p, abs=EXACT)
            assert np.linalg.det(xs[1:] - xs[0]) > 0.0
        if not gap:
            assert w[:3] == pytest.approx(affine(xs[:3], p), abs=EXACT)


@pytest.mark.parametrize("verb", ["tie", "tied_contact", "embedded"])
@pytest.mark.parametrize("joint", ["vertical", "inclined"])
def test_every_line_of_every_verb_is_right(joint, verb):
    opts = {} if verb == "embedded" else {"tolerance": 0.05}
    fem = blocks(joint, verb, stiffness=1e9, **opts)
    lines = _lines(bridge(fem))
    assert {len(n) for _s, n, _k in lines} == {3, 4}
    _check_lines(fem, lines)


@pytest.mark.parametrize("verb", ["tie", "tied_contact", "embedded"])
@pytest.mark.parametrize("gap", [0.0, 0.02])
def test_a_horizontal_joint_keeps_the_nodes_of_its_records(verb, gap):
    fem = blocks("horizontal", verb, gap=gap, stiffness=1e9,
                 tolerance=0.05)
    lines = _lines(bridge(fem))
    recs = {int(r.slave_node): [int(n) for n in r.master_nodes]
            for r in fem.elements.constraints.interpolations()}
    assert {s: n for s, n, _k in lines} == recs


@pytest.mark.parametrize("verb", ["tie", "embedded"])
def test_a_hexahedral_master(verb):
    fem = blocks("vertical", verb, master="hex8", stiffness=1e9)
    _check_lines(fem, _lines(bridge(fem, master="hex8")))


def test_a_second_order_master():
    fem = blocks("inclined", "embedded", master="tet10", stiffness=1e9)
    lines = _lines(bridge(fem, master="tet10"))
    _check_lines(fem, lines)
    corners = {int(n) for g in fem.elements if g.dim == 3
               for n in np.asarray(g.connectivity)[:, :4].ravel()}
    assert {n for _s, nodes, _k in lines for n in nodes} <= corners


def test_pressure_gets_the_same_repair():
    fem = blocks("vertical", "tie", pressure=True, stiffness=1e9,
                 stiffness_p=1e3)
    ops = bridge(fem)
    lines = _lines(ops)
    assert all(kw["pressure"] and kw["stiffness_p"] == 1e3
               for _s, _n, kw in lines)
    _check_lines(fem, lines)


@pytest.mark.parametrize("joint", ["vertical", "inclined"])
def test_a_gap_uses_the_true_position_of_every_slave(joint):
    # The ones level with the first corner included, whose three-node line
    # has no weight error: it would tie them to their feet on the face.
    fem = blocks(joint, "tie", gap=0.03, stiffness=1e9)
    lines = _lines(bridge(fem))
    assert {len(n) for _s, n, _k in lines} == {4}
    _check_lines(fem, lines, gap=True)


# ---------------------------------------------------------------------------
# The choice of the corner, for every solid
# ---------------------------------------------------------------------------

def _hosts(fem: Any, **kw: Any) -> EmbeddedHosts:
    """The hosts of ``fem`` with every solid written. No element of the
    bridge takes a prism, so this reads the plan, not a deck."""
    return embedded_hosts(emit_tags(fem, elements=solid_rows(fem), **kw))


@pytest.mark.parametrize("solid", SOLIDS)
@pytest.mark.parametrize("joint", ["vertical", "inclined"])
def test_the_fourth_node_is_a_corner_of_the_solid_behind(joint, solid):
    fem = blocks(joint, "embedded", master=solid, slave=solid,
                 stiffness=1e9)
    hosts = _hosts(fem)
    recs = list(fem.elements.constraints.interpolations())
    lines = [(int(r.slave_node), hosts.retained(r, lambda n: 3), {})
             for r in recs]
    _check_lines(fem, lines)
    n_corner = {"t": 4, "h": 8, "p": 6}[solid[0]]
    cells = [set(map(int, row[:n_corner])) for g in fem.elements
             if g.dim == 3 for row in np.asarray(g.connectivity)]
    behind = {int(n) for n in fem.nodes.select(pg="V1").ids}
    ids = {int(n): i for i, n in enumerate(fem.nodes.ids)}
    xyz = np.asarray(fem.nodes.coords)
    seen = 0
    for _s, nodes, _k in lines:
        if len(nodes) != 4:
            continue
        seen += 1
        assert nodes[3] in behind
        own = [c for c in cells if set(nodes) <= c]
        assert own
        # As well shaped as the best corner of its solid.
        assert _shape(xyz, ids, nodes) == pytest.approx(max(
            _shape(xyz, ids, [*nodes[:3], n])
            for c in cells if set(nodes[:3]) <= c for n in c - set(nodes[:3])),
            rel=1e-5)
    assert seen


def _shape(xyz: np.ndarray, ids: dict[int, int], nodes: list[int]) -> float:
    x = xyz[[ids[n] for n in nodes]]
    edges = [x[i] - x[j] for i in range(4) for j in range(i)]
    return float(abs(np.linalg.det(x[1:] - x[0]))
                 / np.mean(np.square(edges).sum(axis=1)) ** 1.5)


def _cube(order: slice = slice(None)) -> Any:
    """One brick, two elements thick, and one slave tied to the face between
    the two, x = 1. ``order`` reorders the elements."""
    xyz = [(x, y, z) for x in (0.0, 1.0, 2.0)
           for z in (0.0, 1.0) for y in (0.0, 1.0)]
    lay = [[4 * k + 1, 4 * k + 2, 4 * k + 4, 4 * k + 3] for k in range(3)]
    conn = np.array([lay[0] + lay[1], lay[1] + lay[2]])[order]
    group = SimpleNamespace(
        dim=3, type_code=5, type_name="hex8", npe=8,
        ids=np.array([1, 2])[order], connectivity=conn)
    rec = InterpolationRecord(
        kind="embedded", name="emb", slave_node=13, master_nodes=[5, 6, 7],
        weights=np.array([0.4, 0.3, 0.3]), dofs=[1, 2, 3], stiffness=1e9)

    class _Elements:
        constraints = SimpleNamespace(interpolations=lambda: iter([rec]))

        def __iter__(self):
            return iter([group])

    return SimpleNamespace(
        elements=_Elements(), rec=rec,
        nodes=SimpleNamespace(
            ids=np.arange(1, 14),
            coords=np.array([*xyz, (1.0, 0.3, 0.3)])))


def test_equal_corners_give_the_lowest_node_whatever_the_order():
    # Nodes 1 and 9, on either side of node 5, give the same shape.
    for fem in (_cube(), _cube(slice(None, None, -1))):
        nodes = _hosts(fem).retained(fem.rec, lambda n: 3)
        assert sorted(nodes[:3]) == [5, 6, 7] and nodes[3] == 1


# ---------------------------------------------------------------------------
# A slave off the plane whose three-node line has no weight error
# ---------------------------------------------------------------------------

def _level_slave() -> Any:
    """:func:`_cube` with its slave off the face and level with the first
    corner of the triangle."""
    fem = _cube()
    fem.nodes.coords[12] = (1.2, 0.3, 0.0)
    return fem


def test_a_level_slave_off_the_plane_takes_the_fourth_node():
    fem = _level_slave()
    nodes = _hosts(fem).retained(fem.rec, lambda n: 3)
    assert len(nodes) == 4
    xyz = fem.nodes.coords
    w = engine_weights(xyz[np.array(nodes) - 1], xyz[12])
    assert w @ xyz[np.array(nodes) - 1] == pytest.approx(xyz[12], abs=EXACT)


def test_a_level_slave_with_no_solid_keeps_its_right_line():
    # Its weights are those of its foot on the face, so nothing is wrong and
    # the build goes on. A slave with wrong weights still stops it.
    fem = _level_slave()
    assert embedded_hosts(emit_tags(fem)).retained(
        fem.rec, lambda n: 3) == [5, 6, 7]
    fem.nodes.coords[12] = (1.2, 0.3, 0.3)
    with pytest.raises(BridgeError, match="no solid element is behind"):
        embedded_hosts(emit_tags(fem)).retained(fem.rec, lambda n: 3)


def test_a_gap_on_a_face_level_to_round_off_changes_nothing():
    fem = _cube()
    fem.nodes.coords[12] = (1.3, 0.3, 0.3)
    fem.nodes.coords = fem.nodes.coords @ turn(-90.0 + 1.0e-5).T
    assert _hosts(fem).retained(fem.rec, lambda n: 3) == [5, 6, 7]


# ---------------------------------------------------------------------------
# Rotational ties
# ---------------------------------------------------------------------------

def test_rot_on_a_six_dof_slave_keeps_its_three_nodes():
    fem = _cube()
    fem.rec.rotational = True
    assert _hosts(fem).retained(fem.rec, lambda n: 6) == [5, 6, 7]


def test_rot_on_a_slave_with_fewer_dofs_is_repaired():
    # The element ignores -rot there and takes the wrong branch.
    fem = _cube()
    fem.rec.rotational = True
    assert len(_hosts(fem).retained(fem.rec, lambda n: 3)) == 4


def test_rot_without_the_dofs_of_the_slave_raises():
    fem = _cube()
    fem.rec.rotational = True
    with pytest.raises(BridgeError, match="'emb'.*DOFs of slave node 13"):
        _hosts(fem).retained(fem.rec, None)


# ---------------------------------------------------------------------------
# No solid behind the face
# ---------------------------------------------------------------------------

def _plate(verb: str, joint: str = "vertical", **options: Any) -> Any:
    """The blocks with the master ``V1`` left out of the model, so ``J1``
    is a plate."""
    from apeGmsh.opensees import apeSees

    fem = blocks(joint, verb, master="hex8", stiffness=1e9, **options)
    ops = apeSees(fem)
    ops.model(ndm=3, ndf=6)
    sec = ops.section.ElasticMembranePlateSection(E=1e4, nu=0.3, h=0.1)
    ops.element.ShellMITC4(pg="J1", section=sec)
    ops.element.stdBrick(
        pg="V2", material=ops.nDMaterial.ElasticIsotropic(E=1e4, nu=0.3))
    chain(ops)
    return ops


@pytest.mark.parametrize("verb, how", [
    ("tie", "Set enforce='equation' on it"),
    ("tied_contact", "Set enforce='equation' on it"),
    ("embedded", "g.constraints.tie"),
])
def test_a_plate_that_is_not_horizontal_raises(verb, how):
    ops = _plate(verb, tolerance=0.05)
    with pytest.raises(BridgeError) as err:
        _lines(ops)
    msg = str(err.value)
    assert f"{verb} 'joint'" in msg
    assert "no solid element is behind the face" in msg and how in msg


@pytest.mark.parametrize("ndf", [3, 6])
def test_the_error_offers_rot_to_a_six_dof_slave(ndf):
    # Two shells: 'equation' alone would make their joint a hinge. A slave
    # with 3 DOFs would ignore -rot, so it is not told of it.
    fem = _cube()
    hosts = embedded_hosts(emit_tags(fem))
    with pytest.raises(BridgeError, match="no solid element") as err:
        hosts.retained(fem.rec, lambda n: ndf)
    offered = "set rotational=True" in str(err.value)
    assert offered == (ndf == 6)
    if offered:
        assert "'equation' ties translations only" in str(err.value)
        fem.rec.rotational = True
        assert hosts.retained(fem.rec, lambda n: ndf) == [5, 6, 7]


def test_a_horizontal_plate_is_written():
    assert _lines(_plate("tie", "horizontal"))


def test_a_plate_with_equation_is_written():
    fem = blocks("vertical", "tie", enforce="equation")
    ops = bridge(fem, handler="Lagrange")
    assert _lines(ops) == []


def test_an_unknown_solid_raises():
    fem = _cube()
    next(iter(fem.elements)).type_code = 99
    with pytest.raises(BridgeError, match="Gmsh type 99"):
        _hosts(fem).retained(fem.rec, lambda n: 3)


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------

def _run(ops: Any, st: Any) -> None:
    st.analysis(
        test=ops.test.NormDispIncr(tol=1e-8, max_iter=10),
        algorithm=ops.algorithm.Linear(),
        integrator=ops.integrator.LoadControl(dlam=1.0),
        constraints=ops.constraints.Transformation(),
        numberer=ops.numberer.RCM(), system=ops.system.UmfPack(),
        analysis=ops.analysis.Static())
    st.run(n_increments=1, dt=1.0)


def _staged(fem: Any, plan: str, verb: str = "tie") -> Any:
    from apeGmsh.opensees import apeSees

    ops = apeSees(fem)
    ops.model(ndm=3, ndf=3)
    mat = ops.nDMaterial.ElasticIsotropic(E=1e4, nu=0.3)
    for pg in ("V1", "V2"):
        ops.element.FourNodeTetrahedron(pg=pg, material=mat)
    ops.fix(pg="Base", dofs=(1, 1, 1))
    with ops.stage(name="first") as st:
        if plan == "claimed":
            st.activate(pgs=["V2"])
            getattr(st, verb)(name="joint")
        _run(ops, st)
    if plan == "master removed":
        with ops.stage(name="dig") as st:
            st.remove_element(pg="V1")
            _run(ops, st)
    return ops


def test_a_tie_claimed_by_a_stage():
    fem = blocks("vertical", "tie", stiffness=1e9)
    _check_lines(fem, _lines(_staged(fem, "claimed")))


def test_the_stages_are_read_once_whatever_the_number_of_ties(monkeypatch):
    # Not once a tie: the cost grew with the square of their number.
    from apeGmsh.opensees._internal.build import embedded_host

    real, reads = embedded_host.planned_stage_records, []
    monkeypatch.setattr(embedded_host, "planned_stage_records",
                        lambda plan: reads.append(1) or real(plan))

    def count(n: int) -> int:
        reads.clear()
        lines = _lines(_staged(
            blocks("vertical", "tie", n=(2, n), stiffness=1e9), "claimed"))
        assert len(lines) == (n + 1) ** 2
        return len(reads)

    assert count(6) == count(2)


def test_a_solid_a_stage_removes_is_refused():
    fem = blocks("vertical", "tie", stiffness=1e9)
    with pytest.raises(BridgeError, match="is removed in stage 'dig'"):
        _lines(_staged(fem, "master removed"))


def test_a_solid_that_comes_after_the_tie_is_refused():
    # A membrane on the face holds its nodes from the start; the solid
    # behind it is placed in the stage.
    from apeGmsh.opensees import apeSees

    ops = apeSees(blocks("vertical", "tie", master="hex8", stiffness=1e9))
    ops.model(ndm=3, ndf=3)
    ops.element.LadrunoMembrane(
        pg="J1", section=ops.section.ElasticMembranePlateSection(
            E=1e4, nu=0.3, h=0.1))
    mat = ops.nDMaterial.ElasticIsotropic(E=1e4, nu=0.3)
    for pg in ("V1", "V2"):
        ops.element.stdBrick(pg=pg, material=mat)
    with ops.stage(name="fill") as st:
        st.activate(pgs=["V1"])
        _run(ops, st)
    with pytest.raises(BridgeError, match="is activated in a later stage"):
        _lines(ops)


# ---------------------------------------------------------------------------
# Partitions
# ---------------------------------------------------------------------------

def _per_rank(ops: Any) -> dict[int, list[tuple[Any, ...]]]:
    rec = RecordingEmitter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ops.build().emit(rec)
    out: dict[int, list[tuple[Any, ...]]] = {}
    rank = -1
    for name, args, kw in rec.calls:
        if name == "partition_open":
            rank = int(args[0])
        elif name == "partition_close":
            rank = -1
        out.setdefault(rank, []).append((name, args, kw))
    return out


def _check_ranks(ops: Any) -> tuple[int, dict[int, list[int]]]:
    """Every retained node is on the rank before its line, once. Returns
    how many fourth nodes are ghosts, and every line."""
    ghosts, lines = 0, {}
    fem = ops._fem
    owned = {int(r): {int(n) for n in p.node_ids}
             for r, p in enumerate(fem.partitions)}
    for rank, calls in _per_rank(ops).items():
        have: set[int] = set()
        for name, args, _kw in calls:
            if name == "node":
                assert args[0] not in have, f"node {args[0]} twice on {rank}"
                have.add(int(args[0]))
            elif name == "embeddedNode":
                nodes = [int(n) for n in args[2:]]
                assert {int(args[1]), *nodes} <= have
                lines[int(args[1])] = nodes
                ghosts += len(nodes) == 4 and nodes[3] not in owned[rank]
    return ghosts, lines


@pytest.mark.parametrize("gap", [0.0, 0.02])
@pytest.mark.parametrize("plan", ["flat", "claimed"])
def test_the_ranks_hold_the_fourth_node(plan, gap):
    fem = blocks("vertical", "tie", n=(3, 4), split=True, gap=gap,
                 stiffness=1e9)
    ops = bridge(fem) if plan == "flat" else _staged(fem, plan)
    ghosts, lines = _check_ranks(ops)
    assert ghosts, "no line needed a ghost: the test shows nothing"
    _check_lines(fem, [(s, n, {}) for s, n in lines.items()], gap=gap > 0.0)
    # The same nodes as the model on one rank.
    whole = blocks("vertical", "tie", n=(3, 4), gap=gap, stiffness=1e9)
    assert [*whole.nodes.ids] == [*fem.nodes.ids]
    assert lines == {s: n for s, n, _k in _lines(bridge(whole))}


def test_two_stages_do_not_declare_a_ghost_twice():
    # Each half of the joint is claimed by its own stage. The slave mesh is
    # fine, so nodes of both halves lie on one face and share its fourth.
    fem = blocks("vertical", "tie", n=(2, 5), split=True, stiffness=1e9)
    for i, rec in enumerate(fem.elements.constraints.interpolations()):
        rec.name = f"half{i % 2}"
    from apeGmsh.opensees import apeSees

    ops = apeSees(fem)
    ops.model(ndm=3, ndf=3)
    mat = ops.nDMaterial.ElasticIsotropic(E=1e4, nu=0.3)
    for pg in ("V1", "V2"):
        ops.element.FourNodeTetrahedron(pg=pg, material=mat)
    ops.fix(pg="Base", dofs=(1, 1, 1))
    for i in range(2):
        with ops.stage(name=f"s{i}") as st:
            st.tie(name=f"half{i}")
            _run(ops, st)
    ghosts, lines = _check_ranks(ops)
    assert ghosts and len(lines) == 36


# ---------------------------------------------------------------------------
# The archive
# ---------------------------------------------------------------------------

def _decks(ops: Any, tmp_path: Path, how: str) -> tuple[str, Path]:
    deck, path = tmp_path / f"b.{how}", tmp_path / "model.h5"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        getattr(ops, how)(str(deck), **({"flat": True} if how == "tcl" else {}))
        ops.h5(str(path))
    return deck.read_text(encoding="utf-8"), path


def _embedded_text(deck: str) -> list[list[str]]:
    return [ln.replace("ops.element(", "").replace("'", "").replace(",", " ")
            .replace(")", "").replace("element ", "").split()
            for ln in deck.splitlines() if "ASDEmbeddedNodeElement" in ln]


def _node_text(deck: str) -> list[str]:
    return [ln.split("#")[0].strip() for ln in deck.splitlines()
            if ln.strip().startswith(("node ", "ops.node("))]


def _replay(path: Path, how: str) -> str:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        warnings.simplefilter("error", ReplaySkippedStreamWarning)
        warnings.simplefilter("error", ArchivedTieWeightsWarning)
        out = OpenSeesModel.from_h5(str(path)).build(
            how, **({"flat": True} if how == "tcl" else {}))
    assert isinstance(out, str)
    return out


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("plan", ["flat", "claimed"])
@pytest.mark.parametrize("how", ["tcl", "py"])
def test_the_decks_and_the_replay_write_the_four_nodes(
        how, plan, split, tmp_path):
    fem = blocks("vertical", "tie", split=split, stiffness=1e9)
    ops = bridge(fem) if plan == "flat" else _staged(fem, plan)
    want = {s: n for s, n, _k in _lines(ops)}
    deck, path = _decks(ops, tmp_path, how)
    lines = _embedded_text(deck)
    assert {int(ln[2]): [int(n) for n in ln[3:ln.index("-K")]]
            for ln in lines} == want
    replay = _replay(path, how)
    assert _embedded_text(replay) == lines
    if how == "tcl":
        # Ghosts included: a rank declares the fourth nodes it does not own.
        # (A Python replay of a partitioned archive has no rank blocks.)
        assert _node_text(replay) == _node_text(deck)


def _old_archive(ops: Any, tmp_path: Path) -> Path:
    """The archive as it was written before #3547: three retained nodes, in
    the order of the record."""
    _deck, path = _decks(ops, tmp_path, "tcl")
    own = {int(r.slave_node): r.master_nodes
           for r in ops._fem.elements.constraints.interpolations()}
    (group,) = _constraint_groups(path)
    with h5py.File(path, "r+") as f:
        ds = f[group]["embeddedNode"]
        rows = ds[...]
        for row in rows:
            row["args"] = [*own[int(row["cnode"])], np.nan]
            row["n_args"] = 3
        ds[...] = rows
    return path


def _constraint_groups(path: Path) -> list[str]:
    found: list[str] = []
    with h5py.File(path, "r") as f:
        f.visit(lambda n: found.append(n.rsplit("/", 1)[0])
                if n.endswith("/embeddedNode") else None)
    return found


@pytest.mark.parametrize("plan", ["flat", "claimed"])
@pytest.mark.parametrize("verb", ["tie", "tied_contact"])
def test_an_old_archive_of_wrong_ties_warns_and_names_them(
        verb, plan, tmp_path):
    fem = blocks("vertical", verb, stiffness=1e9, tolerance=0.05)
    ops = bridge(fem) if plan == "flat" else _staged(fem, plan, verb)
    wrong = sum(len(n) == 4 for _s, n, _k in _lines(ops))
    path = _old_archive(ops, tmp_path)
    model = OpenSeesModel.from_h5(str(path))
    with pytest.warns(ArchivedTieWeightsWarning) as got:
        deck = model.build("tcl", flat=True)
    text = str([w for w in got if w.category is ArchivedTieWeightsWarning]
               [0].message)
    assert text.startswith(f"OpenSeesModel.build: {wrong} tied node(s)")
    assert f"'joint' ({wrong} nodes)" in text
    # It writes what the archive holds.
    assert {ln.index("-K") for ln in _embedded_text(deck)} == {6}


def test_an_old_archive_of_a_horizontal_joint_does_not_warn(tmp_path):
    fem = blocks("horizontal", "tie", stiffness=1e9)
    _deck, path = _decks(bridge(fem), tmp_path, "tcl")
    assert _embedded_text(_replay(path, "tcl")) == _embedded_text(_deck)


def test_the_joints_are_the_ones_the_names_say():
    for joint, want in (("vertical", (1, 0, 0)), ("horizontal", (0, 0, 1))):
        assert turn(JOINTS[joint]) @ [1.0, 0.0, 0.0] == pytest.approx(want)
