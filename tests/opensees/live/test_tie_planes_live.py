"""Live: a tie passes the right displacement on a joint of any plane (#3547).

``ASDEmbeddedNodeElement`` with three retained nodes uses wrong weights on
every triangle that is not horizontal, on stock OpenSees and on the fork.
The bridge gives those lines a fourth node. The oracles:

* the element: every line the bridge writes for a joint must give its slave
  the displacement of a field that is linear in space, at every solid type;
* the model: two blocks tied across the joint against one conformal block
  (matching meshes) and against ``enforce="equation"``, and the same model
  turned, which must give the same displacements.

Before the fix the vertical shear of the tied tet4 blocks was a third too
small; the PR body holds the numbers.
"""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest

pytest.importorskip("openseespy.opensees")

from apeGmsh.opensees._internal.build.embedded_host import (  # noqa: E402
    embedded_hosts,
)
from apeGmsh.opensees.emitter.live import (  # noqa: E402
    LiveOpsEmitter,
    get_backend_info,
    get_ops,
)

from tests.opensees._helpers.tag_plan import emit_tags, solid_rows  # noqa: E402
from tests.opensees._helpers.tied_blocks import (  # noqa: E402
    JOINTS,
    SOLIDS,
    blocks,
    bridge,
    run_deck,
    solve,
    solve_equation,
    wall_and_slab,
)

pytestmark = pytest.mark.live

SHEAR, PULL = (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)

#: A displacement field linear in space: a translation, a strain and a
#: rotation, none of them zero.
SHIFT = np.array([0.3, -0.2, 0.5])
GRAD = np.array([[0.2, 0.7, -0.4], [0.1, -0.3, 0.6], [0.9, 0.2, 0.4]])


def _static(ops: Any) -> None:
    ops.constraints("Transformation")
    ops.numberer("RCM")
    ops.system("UmfPack")
    ops.algorithm("Linear")
    ops.integrator("LoadControl", 1.0)
    ops.analysis("Static")
    assert ops.analyze(1) == 0


def _follow(nodes: dict[int, np.ndarray], lines: "list[tuple[int, list[int]]]",
            ndf: int = 3, **flags: Any) -> dict[int, np.ndarray]:
    """The displacement each slave takes when the retained nodes are given
    the linear field: the element alone, nothing else holds the slave. The
    fourth DOF, when there is one, is a pressure ``1 + x + 2 y - 3 z``."""
    emitter = LiveOpsEmitter(wipe=True)
    ops = get_ops()
    ops.model("basic", "-ndm", 3, "-ndf", ndf)
    slaves = {s for s, _n in lines}
    used = slaves | {n for _s, ns in lines for n in ns}
    for t in sorted(used):
        ops.node(t, *map(float, nodes[t]))
    for i, (slave, retained) in enumerate(lines, 1):
        emitter.embeddedNode(i, slave, *retained, stiffness=1.0e9, **flags)
    if ndf == 6:
        for t in used:
            ops.fix(t, 0, 0, 0, 1, 1, 1)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    for t in sorted(used - slaves):
        for d, v in enumerate(_field(nodes[t], ndf), 1):
            ops.sp(t, d, float(v))
    _static(ops)
    return {s: np.array(ops.nodeDisp(s)[:4 if ndf == 4 else 3])
            for s in slaves}


def _field(x: np.ndarray, ndf: int) -> np.ndarray:
    u = SHIFT + GRAD @ x
    return np.append(u, 1.0 + x @ [1.0, 2.0, -3.0]) if ndf == 4 else u


# ---------------------------------------------------------------------------
# The element
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("gap", [0.0, 0.03])
@pytest.mark.parametrize("solid", SOLIDS)
@pytest.mark.parametrize("joint", ["vertical", "inclined"])
def test_every_line_passes_a_linear_field(joint, solid, gap):
    fem = blocks(joint, "embedded", master=solid, slave=solid, gap=gap,
                 stiffness=1e9)
    hosts = embedded_hosts(emit_tags(fem, elements=solid_rows(fem)))
    lines = [(int(r.slave_node), hosts.retained(r, lambda n: 3))
             for r in fem.elements.constraints.interpolations()]
    xyz = {int(n): np.asarray(x) for n, x in
           zip(fem.nodes.ids, fem.nodes.coords)}
    assert any(len(n) == 4 for _s, n in lines)
    for slave, u in _follow(xyz, lines).items():
        assert u == pytest.approx(_field(xyz[slave], 3), abs=1e-8), slave


_TRI = {"horizontal": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
        "vertical": [[0, 0, 0], [0, 1, 0], [0, 0, 1]],
        "inclined": [[0, 0, 0], [1, 0, 0], [0, 1, 1]]}


def _corner_model(name: str) -> dict[int, np.ndarray]:
    tri = np.array(_TRI[name], dtype=float)
    normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
    return {i: x for i, x in enumerate(
        [*tri, tri[0] + normal, np.array([0.5, 0.25, 0.25]) @ tri], 1)}


@pytest.mark.parametrize("name, wrong", [
    ("horizontal", (0.5, 0.25, 0.25)), ("vertical", (0.75, 0.25, 0.0)),
    ("inclined", (0.625, 0.25, 0.125))])
def test_what_the_element_does_with_three_nodes(name, wrong):
    """The fault itself. When this fails on a new OpenSees the element is
    fixed there; the four-node line stays right."""
    xyz = _corner_model(name)
    u = _follow(xyz, [(5, [1, 2, 3])])[5]
    assert u == pytest.approx(
        np.array(wrong) @ [_field(xyz[i], 3) for i in (1, 2, 3)], abs=1e-8)
    u = _follow(xyz, [(5, [1, 2, 3, 4])])[5]
    assert u == pytest.approx(_field(xyz[5], 3), abs=1e-8)


@pytest.mark.parametrize("name", ["vertical", "inclined"])
def test_pressure_with_four_nodes(name):
    xyz = _corner_model(name)
    flags = {"pressure": True, "stiffness_p": 1.0e9}
    right = _field(xyz[5], 4)
    assert _follow(xyz, [(5, [1, 2, 3, 4])], 4, **flags)[5] == pytest.approx(
        right, abs=1e-8)
    # The three-node line has the same fault.
    assert _follow(xyz, [(5, [1, 2, 3])], 4, **flags)[5] != pytest.approx(
        right, abs=1e-2)


@pytest.mark.parametrize("name", _TRI)
def test_rot_on_six_dofs_is_right_with_three_nodes(name):
    """So the bridge leaves those lines alone."""
    xyz = _corner_model(name)
    u = _follow(xyz, [(5, [1, 2, 3])], 6, rotational=True)[5]
    assert u == pytest.approx(_field(xyz[5], 3), abs=1e-8)


@pytest.mark.parametrize("name", _TRI)
def test_rot_across_a_gap_moves_like_the_foot(name):
    """It projects the slave on the face, on any plane, so across a gap a
    rotation of the master is missed by the rotation times the gap."""
    xyz = _corner_model(name)
    foot = _field(xyz[5], 3)
    normal = np.cross(xyz[2] - xyz[1], xyz[3] - xyz[1])
    xyz[5] = xyz[5] + 0.05 * normal / np.linalg.norm(normal)
    u = _follow(xyz, [(5, [1, 2, 3])], 6, rotational=True)[5]
    assert u == pytest.approx(foot, abs=1e-8)
    assert np.abs(u - _field(xyz[5], 3)).max() > 5e-3


def test_rot_on_three_dofs_takes_the_wrong_branch():
    """So the bridge repairs those."""
    xyz = _corner_model("vertical")
    right = _field(xyz[5], 3)
    assert _follow(xyz, [(5, [1, 2, 3])], rotational=True)[5] != pytest.approx(
        right, abs=1e-2)
    assert _follow(xyz, [(5, [1, 2, 3, 4])], rotational=True)[5] == (
        pytest.approx(right, abs=1e-8))


def _penalty(xyz: dict[int, np.ndarray], retained: list[int]) -> float:
    """The stiffness of a slave against its fixed retained nodes, over the
    ``-K`` of the line."""
    emitter = LiveOpsEmitter(wipe=True)
    ops = get_ops()
    ops.model("basic", "-ndm", 3, "-ndf", 3)
    for t, x in xyz.items():
        ops.node(t, *map(float, x))
        if t != 5:
            ops.fix(t, 1, 1, 1)
    emitter.embeddedNode(1, 5, *retained, stiffness=1.0e3)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(5, 1.0, 0.0, 0.0)
    _static(ops)
    return 1.0e-3 / ops.nodeDisp(5, 1)


@pytest.mark.parametrize("depth", [1.0, 0.25, 0.1])
def test_the_penalty_keeps_its_size(depth):
    """Three nodes scale ``K`` by the root of the area of the face, four by
    the cube root of the volume behind it, turned so the volume is
    positive."""
    xyz = _corner_model("vertical")
    xyz[4] = xyz[1] + depth * (xyz[4] - xyz[1])
    three, four = _penalty(xyz, [1, 2, 3]), _penalty(xyz, [1, 2, 3, 4])
    assert three == pytest.approx(0.5 ** 0.5, rel=1e-6)
    assert four == pytest.approx((depth / 6.0) ** (1.0 / 3.0), rel=1e-6)
    assert 0.3 < four / three < 1.0
    assert _penalty(xyz, [1, 3, 2, 4]) == pytest.approx(-four, rel=1e-6)


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------

def _tied(joint: str, verb: str, solid: str, n: tuple[int, int],
          load: tuple[float, float, float], **options: Any) -> np.ndarray:
    options.setdefault("stiffness", 1e9)
    if verb == "tied_contact":
        options.setdefault("tolerance", 0.05)
    fem = blocks(joint, verb, master=solid, n=n, load=load, **options)
    return solve(fem, joint, master=solid)


@pytest.fixture(scope="module")
def equation(tmp_path_factory: Any) -> Any:
    """The tie with ``enforce="equation"``, solved once a case on the
    vertical joint: its weights come from the record and are exact, so a
    turned model gives the same displacements."""
    known: dict[Any, np.ndarray] = {}

    def solved(n: tuple[int, int], load: tuple[float, float, float],
               gap: float = 0.0) -> np.ndarray:
        key = (n, load, gap)
        if key not in known:
            fem = blocks("vertical", "tie", n=n, load=load, gap=gap,
                         enforce="equation")
            known[key] = solve_equation(
                fem, "vertical", tmp_path_factory.mktemp("equation"))
        return known[key]

    return solved


@pytest.mark.parametrize("load", [SHEAR, PULL], ids=["shear", "pull"])
@pytest.mark.parametrize("solid", ["tet4", "hex8"])
@pytest.mark.parametrize("joint", JOINTS)
def test_matching_blocks_move_like_one_block(joint, solid, load):
    one = solve(blocks(joint, None, master=solid, n=(3, 3), load=load),
                joint, master=solid)
    got = _tied(joint, "tie", solid, (3, 3), load)
    assert got == pytest.approx(one, rel=1e-4, abs=1e-8)


@pytest.mark.parametrize("load", [SHEAR, PULL], ids=["shear", "pull"])
@pytest.mark.parametrize("verb", ["tie", "tied_contact"])
@pytest.mark.parametrize("joint", JOINTS)
def test_blocks_of_two_sizes_move_like_the_equation(
        joint, verb, load, equation):
    want = equation((2, 3), load)
    got = _tied(joint, verb, "tet4", (2, 3), load)
    assert got == pytest.approx(want, rel=1e-4, abs=1e-8)


@pytest.mark.parametrize("verb, solid", [
    ("tie", "hex8"), ("embedded", "tet4"), ("embedded", "hex8"),
    ("embedded", "tet10"), ("embedded", "hex20"),
])
def test_a_turned_model_moves_the_same(verb, solid):
    """Against the horizontal joint, whose lines the fix does not touch.
    ``embedded`` and a quadrilateral face interpolate over a triangle of
    corners, so ``"equation"`` is not their answer."""
    if SOLIDS[solid][2] == 2 and get_backend_info().kind == "stock":
        pytest.skip(f"no {solid} runs on stock; the lines of such a "
                    "master are in "
                    "test_every_line_passes_a_linear_field")
    want = _tied("horizontal", verb, solid, (2, 3), SHEAR)
    for joint in ("vertical", "inclined"):
        got = _tied(joint, verb, solid, (2, 3), SHEAR)
        assert got == pytest.approx(want, rel=1e-4, abs=1e-8), joint


@pytest.mark.parametrize("verb", ["tie", "embedded"])
@pytest.mark.parametrize("joint", JOINTS)
def test_a_slab_tied_to_a_wall_with_rot_carries_its_moment(joint, verb):
    """A shell has no solid behind it. ``rotational=True`` needs none: the
    joint builds on any plane and moves like one mesh of the two shells."""
    got = wall_and_slab(joint, verb, rotational=True, stiffness=1e9)
    assert got == pytest.approx(wall_and_slab(joint, None), rel=1e-2)


def test_the_default_stiffness(equation):
    want = equation((2, 3), SHEAR)
    got = _tied("vertical", "tie", "tet4", (2, 3), SHEAR, stiffness="auto")
    assert got == pytest.approx(want, rel=5e-3, abs=1e-6)


@pytest.mark.parametrize("gap", [0.001, 0.01, 0.1])
@pytest.mark.parametrize("n, load, slope", [
    ((4, 5), PULL, 0.26), ((3, 4), SHEAR, 0.53),
    ((1, 3), (0.0, 1.0, 0.0), 1.29)], ids=["fine", "medium", "coarse"])
@pytest.mark.parametrize("joint", ["vertical", "inclined"])
def test_a_gap_moves_the_result_with_its_size_and_the_mesh(
        joint, n, load, slope, gap, equation):
    """The equation ties the slave to its foot on the face, the four-node
    element to its true position. The tip displacements part in proportion
    to ``gap`` (over the size of a master face), by a ``slope`` that the
    mesh and the load set: docs/concepts/constraints.md gives examples, not
    a limit."""
    got = _tied(joint, "tie", "tet4", n, load, gap=gap / n[0])
    want = equation(n, load, gap / n[0])
    k = int(np.argmax(load))
    assert got[k] / want[k] - 1.0 == pytest.approx(slope * gap, rel=0.12)


@pytest.mark.parametrize("gap", [0.0, 0.03])
@pytest.mark.parametrize("joint", JOINTS)
@pytest.mark.parametrize("solid", ["tet4", "hex8"])
def test_a_rigid_motion_passes_the_joint(joint, solid, gap):
    """The patch test: ``V1`` is given a rigid motion (small rotation) on
    every node, ``V2`` hangs from the joint alone and must follow it.
    Across a gap a horizontal joint passes the translation only: its lines
    tie the slaves to their feet on the face."""
    fem = blocks(joint, "tie", master=solid, n=(2, 3), gap=gap,
                 stiffness=1e9)
    spin = GRAD - GRAD.T
    if gap and joint == "horizontal":
        spin = 0.0 * spin
    xyz = {int(n): np.asarray(x) for n, x in
           zip(fem.nodes.ids, fem.nodes.coords)}
    ops = bridge(fem, master=solid, supports=False)
    held = {int(n) for n in fem.nodes.select(pg="V1").ids}
    with ops.pattern.Plain(series=ops.timeSeries.Linear()) as p:
        for t in sorted(held):
            for d, v in enumerate(SHIFT + spin @ xyz[t], 1):
                p.sp(node=t, dof=d, value=float(v))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert ops.analyze(steps=1) == 0
    live = get_ops()
    for t in set(xyz) - held:
        assert live.nodeDisp(t) == pytest.approx(
            SHIFT + spin @ xyz[t], abs=1e-6), t


def test_a_stage_that_claims_the_tie(tmp_path):
    from apeGmsh.opensees import apeSees

    fem = blocks("vertical", "tie", n=(2, 3), stiffness=1e9)
    want = solve(fem, "vertical")
    ops = apeSees(fem)
    ops.model(ndm=3, ndf=3)
    mat = ops.nDMaterial.ElasticIsotropic(E=1.0e4, nu=0.3)
    for pg in ("V1", "V2"):
        ops.element.FourNodeTetrahedron(pg=pg, material=mat)
    ops.fix(pg="Base", dofs=(1, 1, 1))
    with ops.stage(name="s") as st:
        st.activate(pgs=["V2"])
        st.tie(name="joint")
        with st.pattern(series=ops.timeSeries.Linear()) as p:
            p.from_model("p")
        st.analysis(
            test=ops.test.NormDispIncr(tol=1e-8, max_iter=10),
            algorithm=ops.algorithm.Linear(),
            integrator=ops.integrator.LoadControl(dlam=1.0),
            constraints=ops.constraints.Transformation(),
            numberer=ops.numberer.RCM(), system=ops.system.UmfPack(),
            analysis=ops.analysis.Static())
        st.run(n_increments=1, dt=1.0)
    # No live run takes a staged model, so this runs the deck.
    assert run_deck(ops, fem, "vertical", tmp_path) == pytest.approx(
        want, rel=1e-6, abs=1e-9)
