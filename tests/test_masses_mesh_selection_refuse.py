"""A distributed mass on a mesh selection refuses by name (#3518).

Line, surface and volume masses do not read selections, whether node sets or
element sets, and one resolved to zero mass without a word: the model then ran
with that part weightless.  A selection also shadows a physical group, label or
part of the same name.  Point masses need only nodes and still work.

Same defect and same message as the distributed loads
(``test_loads_mesh_selection_refuse.py``, #3154).
"""
from __future__ import annotations

import re

import gmsh
import numpy as np
import pytest

from apeGmsh import apeGmsh
from apeGmsh._kernel.resolvers._mass_resolver import MassResolver
from apeGmsh.assembly import Assembly
from apeGmsh.core._compose_errors import ChainPhaseError
from apeGmsh.opensees import apeSees

EDGE, FACE, BODY = "Edge", "Top", "Body"
KEY = {"line": "linear_density", "surface": "areal_density",
       "volume": "density"}
VERB_DIM = {"line": 1, "surface": 2, "volume": 3}
GROUP = {1: EDGE, 2: FACE, 3: BODY}
REDUCTIONS = ("lumped", "consistent")


@pytest.fixture
def cube(g):
    """Meshed unit cube with PGs Edge / Top / Body and matching labels."""
    g.model.geometry.add_box(0, 0, 0, 1, 1, 1, label="cube")
    g.physical.add_volume("cube", name=BODY)
    top = [t for d, t in gmsh.model.getEntities(2)
           if abs(gmsh.model.occ.getCenterOfMass(d, t)[2] - 1) < 1e-6]
    g.physical.add_surface(top, name=FACE)
    edge = [t for d, t in gmsh.model.getEntities(1)
            if np.allclose(gmsh.model.occ.getCenterOfMass(d, t), (0.5, 0, 1))]
    g.physical.add_curve(edge, name=EDGE)
    g.labels.add(2, top, "top_lbl")
    g.labels.add(1, edge, "edge_lbl")
    g.mesh.sizing.set_global_size(0.5)
    g.mesh.generation.generate(dim=3)
    return g


def _select(g, dim, name):
    """Store every node (dim 0) or every *dim*-element under *name*."""
    level = "node" if dim == 0 else "element"
    g.mesh_selection.select(level=level, dim=dim or 3).save_as(name)
    tag = g.mesh_selection.get_tag(dim, name)
    assert len(g.mesh_selection.get_entities(dim, tag)) > 0
    return tag


def _mass(g, verb, *args, rho=2.0, **kw):
    getattr(g.masses, verb)(*args, **{KEY[verb]: rho}, **kw)


def _masses(g):
    return g.mesh.queries.get_fem_data(dim=3).nodes.masses


# ---------------------------------------------------------------------
# The refusal
# ---------------------------------------------------------------------

@pytest.mark.parametrize("reduction", REDUCTIONS)
@pytest.mark.parametrize("dim", (0, 1, 2, 3))
@pytest.mark.parametrize("verb", KEY)
def test_a_distributed_mass_refuses_a_selection(cube, verb, dim, reduction):
    """Node sets and element sets; the name matches nothing else."""
    _select(cube, dim, "Sel")
    _mass(cube, verb, "Sel", reduction=reduction)
    with pytest.raises(ValueError, match="^Mass target 'Sel' is a mesh "
                                         "selection") as exc:
        _masses(cube)
    assert "neither node sets nor element sets" in str(exc.value)


def test_the_messages_are_the_same_text_for_masses_and_loads(cube):
    """The loads text is pinned word for word: sharing it must not change it."""
    tag = _select(cube, 3, "Sel")
    shared = (
        "do not read mesh selections, neither node sets nor element sets. "
        "Target a physical group, a label or a part. If 'Sel' also names one "
        "of those, the selection shadows it: reach a physical group with "
        "pg='Sel' and a label with label='Sel'; for a part, rename the "
        f"selection with g.mesh_selection.set_name(3, {tag}, ...). "
    )
    with pytest.raises(ValueError) as load:
        cube.loads._target_edges("Sel")
    assert str(load.value) == (
        "Target 'Sel' is a mesh selection. Line, surface and body loads (and "
        "normal magnitudes) " + shared
        + "g.loads.point accepts a mesh selection.")
    with pytest.raises(ValueError) as mass:
        cube.masses._target_edges("Sel")
    assert str(mass.value) == (
        "Mass target 'Sel' is a mesh selection. Line, surface and volume "
        "masses " + shared
        + "g.masses.point accepts a mesh selection, and puts its whole mass "
        "at every node.")


@pytest.mark.parametrize("keyword", ("tag", "pg", "label"))
def test_a_selection_name_by_keyword_is_not_found(cube, keyword):
    """The keywords never look at selections, so nothing resolves silently."""
    _select(cube, 3, "Sel")
    _mass(cube, "volume", **{keyword: "Sel"})
    with pytest.raises(KeyError, match="Mass target 'Sel' not found"):
        _masses(cube)


# ---------------------------------------------------------------------
# Each cure in the message, followed literally
# ---------------------------------------------------------------------

@pytest.mark.parametrize("verb,total", (
    ("line", 2.0), ("surface", 2.0), ("volume", 2.0)))
def test_a_selection_shadowing_a_group_refuses_and_pg_cures_it(
        cube, verb, total):
    dim = VERB_DIM[verb]
    name = GROUP[dim]
    cube.mesh_selection.from_physical(dim, name)  # takes the group's name
    _mass(cube, verb, name)
    with pytest.raises(ValueError, match=f"a physical group with pg='{name}'"):
        _masses(cube)
    cube.masses.mass_defs.clear()
    _mass(cube, verb, pg=name)
    assert _masses(cube).total_mass() == pytest.approx(total, rel=1e-12)


@pytest.mark.parametrize("verb,name", (
    ("line", "edge_lbl"), ("surface", "top_lbl"), ("volume", "cube")))
def test_a_selection_shadowing_a_label_refuses_and_label_cures_it(
        cube, verb, name):
    _select(cube, VERB_DIM[verb], name)
    _mass(cube, verb, name)
    with pytest.raises(ValueError, match=f"a label with label='{name}'"):
        _masses(cube)
    cube.masses.mass_defs.clear()
    _mass(cube, verb, label=name)
    assert _masses(cube).total_mass() == pytest.approx(2.0, rel=1e-12)


@pytest.fixture
def part(g):
    with g.parts.part("blk"):
        g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
    g.mesh.sizing.set_global_size(0.5)
    g.mesh.generation.generate(dim=3)
    return g


def test_a_selection_shadowing_a_part_refuses_and_a_rename_cures_it(part):
    """pg= and label= never look at parts, so the cure is the rename."""
    tag = _select(part, 3, "blk")
    _mass(part, "volume", "blk")
    cure = ("for a part, rename the selection with "
            f"g.mesh_selection.set_name(3, {tag}, ")
    with pytest.raises(ValueError, match=re.escape(cure)):
        _masses(part)
    part.mesh_selection.set_name(3, tag, "blk_sel")
    assert _masses(part).total_mass() == pytest.approx(2.0, rel=1e-12)


@pytest.mark.parametrize("n_parts", (1, 2, 3))
def test_the_rename_cures_a_part_on_a_partitioned_mesh_too(part, n_parts):
    """partition() moves the mesh to new entities; the part names the old."""
    part.mesh.partitioning.partition(n_parts)
    tag = _select(part, 3, "blk")
    _mass(part, "volume", "blk")
    with pytest.raises(ValueError, match="for a part, rename the selection"):
        _masses(part)
    part.mesh_selection.set_name(3, tag, "blk_sel")
    assert _masses(part).total_mass() == pytest.approx(2.0, rel=1e-12)


@pytest.fixture
def two_parts(g):
    """Two unit cubes that share the face x = 1, with a PG on it."""
    for i, name in enumerate(("left", "right")):
        with g.parts.part(name):
            g.model.geometry.add_box(i, 0, 0, 1, 1, 1)
    g.parts.fragment_all()
    shared = [t for d, t in gmsh.model.getEntities(2)
              if abs(gmsh.model.occ.getCenterOfMass(d, t)[0] - 1) < 1e-6]
    assert len(shared) == 1
    g.physical.add_surface(shared, name="Shared")
    g.mesh.sizing.set_global_size(0.5)
    g.mesh.generation.generate(dim=3)
    return g


@pytest.mark.parametrize("reduction", REDUCTIONS)
@pytest.mark.parametrize("n_parts", (1, 3))
def test_partitioning_does_not_change_the_mass(two_parts, n_parts, reduction):
    """Parts and raw tags, each verb: the unpartitioned mesh is the oracle.

    The cuts between partitions add elements of their own, which take no
    mass, and the face the two parts share is counted once per declaration.
    """
    g = two_parts
    shared = [(2, int(t)) for t in g.physical.entities("Shared")]
    solids = gmsh.model.getEntities(3)
    curve, point = gmsh.model.getEntities(1)[0], gmsh.model.getEntities(0)[0]
    declarations = [
        lambda: _mass(g, "volume", "left", reduction=reduction),
        lambda: _mass(g, "surface", "left", reduction=reduction),
        lambda: _mass(g, "line", "left", reduction=reduction),
        lambda: _mass(g, "volume", tag=solids, reduction=reduction),
        lambda: _mass(g, "surface", tag=shared, reduction=reduction),
        lambda: _mass(g, "line", tag=[curve], reduction=reduction),
        lambda: g.masses.point(tag=shared, mass=1.0),
        lambda: g.masses.point(tag=[curve], mass=1.0),
        lambda: g.masses.point(tag=[point], mass=1.0),
    ]

    def records():
        out = []
        for declare in declarations:
            g.masses.mass_defs.clear()
            declare()
            out.append(_masses(g))
        return out

    want = records()
    # the left cube, both cubes, and the shared unit face
    assert [want[i].total_mass() for i in (0, 3, 4)] == pytest.approx(
        [2.0, 4.0, 2.0])
    g.mesh.partitioning.partition(n_parts)
    for before, after in zip(want, records(), strict=True):
        np.testing.assert_array_equal(after.node_ids(), before.node_ids())
        np.testing.assert_allclose(
            after.mass_array(), before.mass_array(), rtol=1e-12)


def _metis(n):
    return lambda g: g.mesh.partitioning.partition(n)


def _scattered(n):
    """Element i goes to partition i % n: cuts everywhere."""
    def partition(g):
        tags = [int(t) for block in gmsh.model.mesh.getElements()[1]
                for t in block]
        g.mesh.partitioning.partition_explicit(
            n, tags, [i % n + 1 for i in range(len(tags))])
    return partition


def _embedded_line():
    """A line from a box corner into the box, and a point in a face."""
    occ = gmsh.model.occ
    tip, spot = occ.addPoint(.6, .7, .5), occ.addPoint(0, .45, .55)
    occ.synchronize()
    line = occ.addLine(1, tip)
    occ.synchronize()
    gmsh.model.mesh.embed(1, [line], 3, 1)
    gmsh.model.mesh.embed(0, [spot], 2, 1)


@pytest.mark.parametrize("meshdim", (2, 3))
@pytest.mark.parametrize("embed", (False, True))
@pytest.mark.parametrize("partition", (
    _metis(1), _metis(4), _metis(6), _scattered(3)),
    ids=("1", "4", "6", "scattered"))
def test_partitioning_does_not_change_the_nodes_of_a_point_mass(
        g, partition, embed, meshdim):
    """Every way to name a target; the unpartitioned mesh is the oracle.

    Where partitions meet, Gmsh leaves some nodes out of the boundary of
    each of them: one node of the volume with 4 partitions, one of the
    faces with 6, many when scattered.
    """
    g.model.geometry.add_box(0, 0, 0, 1, 1, 1, label="b")
    curves, faces = gmsh.model.getEntities(1), gmsh.model.getEntities(2)
    g.physical.add_volume("b", name="V")
    g.physical.add_surface([t for _, t in faces], name="F")
    g.physical.add_curve([t for _, t in curves], name="C")
    if embed:
        _embedded_line()
    g.mesh.sizing.set_global_size(0.35)
    g.mesh.generation.generate(dim=meshdim)
    targets = [
        {"tag": [(3, 1)]}, {"tag": faces}, {"tag": curves},
        *({"tag": [dt]} for dt in faces),
        {"tag": gmsh.model.getEntities(0)},
        {"pg": "V"}, {"pg": "F"}, {"pg": "C"}, {"label": "b"},
    ]

    def node_ids():
        out = []
        for target in targets:
            g.masses.mass_defs.clear()
            g.masses.point(mass=1.0, **target)
            out.append(g.mesh.queries.get_fem_data(
                dim=meshdim).nodes.masses.node_ids().tolist())
        return out

    want = node_ids()
    partition(g)
    for target, before, after in zip(targets, want, node_ids(), strict=True):
        assert after == before, target


def test_a_point_mass_on_one_partition_takes_the_nodes_of_its_elements(cube):
    cube.mesh.partitioning.partition(4)
    piece = next(dt for dt in gmsh.model.getEntities(3)
                 if gmsh.model.getParent(*dt)[0] == 3)
    cube.masses.point(tag=[piece], mass=1.0)
    want = {int(n) for block in gmsh.model.mesh.getElements(*piece)[2]
            for n in block}
    assert set(_masses(cube).node_ids().tolist()) == want
    assert len(want) < len(gmsh.model.mesh.getNodes()[0])


# ---------------------------------------------------------------------
# After the refusal: nothing half-applied
# ---------------------------------------------------------------------

def test_no_half_applied_masses_after_the_refusal(cube, tmp_path):
    """A good mass declared first is neither lost nor doubled."""
    _mass(cube, "volume", pg=BODY)
    good = cube.mesh.queries.get_fem_data()
    before = good.nodes.masses.mass_array().copy()

    tag = _select(cube, 2, "Sel")
    _mass(cube, "surface", "Sel")
    for _ in range(2):  # the failed extraction must not be cached
        with pytest.raises(ValueError, match="'Sel' is a mesh selection"):
            cube.mesh.queries.get_fem_data()
    assert [r.mass for r in cube.masses.mass_records] == [
        tuple(row) for row in before]

    # The snapshot taken before the refusal still emits its own masses.
    ops = apeSees(good)
    ops.model(ndm=3, ndf=3)
    mat = ops.nDMaterial.ElasticIsotropic(E=1.0, nu=0.2)
    ops.element.FourNodeTetrahedron(pg=BODY, material=mat)
    ops.mass_from_model()
    deck = tmp_path / "deck.tcl"
    ops.tcl(str(deck))
    emitted = np.array([[float(v) for v in line.split()[2:5]]
                        for line in deck.read_text().splitlines()
                        if line.startswith("mass ")])
    np.testing.assert_allclose(emitted.sum(axis=0), 2.0, rtol=1e-9)

    # Dropping the refused mass gives the same records as before it.
    cube.masses.mass_defs.pop()
    cube.mesh_selection.remove([(2, tag)])
    np.testing.assert_array_equal(_masses(cube).mass_array(), before)


# ---------------------------------------------------------------------
# Compose
# ---------------------------------------------------------------------

def test_a_mass_on_a_selection_never_reaches_a_composed_model(cube, tmp_path):
    """The source part cannot be saved with it, and a session loaded from a
    file, which takes no distributed masses at all, refuses it too."""
    _select(cube, 3, "Sel")
    _mass(cube, "volume", "Sel")
    path = tmp_path / "part.h5"
    with pytest.raises(ValueError, match="'Sel' is a mesh selection"):
        cube.mesh.queries.get_fem_data(dim=3).to_h5(str(path))
    assert not path.exists()

    cube.masses.mass_defs.clear()
    _mass(cube, "volume", pg=BODY)
    cube.mesh.queries.get_fem_data(dim=3).to_h5(str(path))
    pair = (Assembly("pair").instance("A", path)
            .instance("B", path, translate=(5.0, 0.0, 0.0))).fem()
    assert pair.nodes.masses.total_mass() == pytest.approx(4.0, rel=1e-12)

    loaded = apeGmsh.from_h5(str(path))
    with pytest.raises(ChainPhaseError, match="VolumeMassDef"):
        _mass(loaded, "volume", "Sel")


# ---------------------------------------------------------------------
# Nothing else resolves to nothing
# ---------------------------------------------------------------------

@pytest.mark.parametrize("verb,tags", (
    ("line", [(2, 1)]), ("surface", [(3, 1)]), ("volume", [(2, 1)]),
    ("volume", [(3, 99)])))
def test_a_raw_tag_without_elements_of_the_dimension_refuses(cube, verb, tags):
    _mass(cube, verb, tag=tags)
    with pytest.raises(ValueError, match=f"gives no mass: g.masses.{verb} "
                                         f"found no mesh {verb} elements"):
        _masses(cube)


def test_a_volume_mass_on_a_surface_mesh_refuses(g):
    g.model.geometry.add_box(0, 0, 0, 1, 1, 1, label="cube")
    _mass(g, "volume", "cube")
    g.mesh.sizing.set_global_size(0.5)
    g.mesh.generation.generate(dim=2)
    with pytest.raises(ValueError, match="'cube' gives no mass"):
        g.mesh.queries.get_fem_data(dim=2)


@pytest.mark.parametrize("target", ("Empty", [(0, 99)]))
def test_a_point_mass_with_no_node_refuses(cube, target):
    cube.mesh_selection.add(0, [], name="Empty")
    cube.masses.point(target, mass=1.0)
    with pytest.raises(ValueError, match="g.masses.point found no mesh nodes"):
        _masses(cube)


@pytest.fixture
def loaded_shell(cube, tmp_path):
    """A from_h5 session of the cube, meshed in 2-D only."""
    gmsh.model.mesh.clear()
    cube.mesh.generation.generate(dim=2)
    path = tmp_path / "shell.h5"
    cube.mesh.queries.get_fem_data().to_h5(str(path))
    return apeGmsh.from_h5(str(path))


@pytest.mark.parametrize("target", (BODY, "cube", [], ()))
def test_a_point_mass_with_no_node_refuses_after_from_h5(loaded_shell, target):
    """There the mass is applied at the call, and resolve() never runs."""
    with pytest.raises(ValueError, match="g.masses.point found no mesh nodes"):
        loaded_shell.masses.point(target, mass=1.0)
    assert loaded_shell.masses.mass_defs == []
    assert len(loaded_shell.mesh.queries.get_fem_data().nodes.masses) == 0


@pytest.mark.parametrize("target", (99999, [1, 99999], [(0, 99999)]))
def test_a_point_mass_on_an_unknown_node_refuses_after_from_h5(
        loaded_shell, target):
    with pytest.raises(ValueError, match=r"not in the mesh: \[99999\]"):
        loaded_shell.masses.point(target, mass=1.0)
    assert loaded_shell.masses.mass_defs == []
    assert len(loaded_shell.mesh.queries.get_fem_data().nodes.masses) == 0


def test_a_live_session_still_refuses_at_get_fem_data(cube):
    """It extracts again, so the call never refuses, cached snapshot or not."""
    gmsh.model.mesh.clear()
    cube.mesh.generation.generate(dim=2)
    cube.mesh.queries.get_fem_data()
    cube.masses.point("Later", mass=1.0)
    with pytest.raises(KeyError, match="Mass target 'Later' not found"):
        cube.mesh.queries.get_fem_data()
    _select(cube, 2, "Later")
    masses = cube.mesh.queries.get_fem_data().nodes.masses
    assert masses.total_mass() == len(gmsh.model.mesh.getNodes()[0])


# ---------------------------------------------------------------------
# Unchanged: these pass on main too
# ---------------------------------------------------------------------

def test_a_point_mass_after_from_h5_still_applies(loaded_shell):
    loaded_shell.masses.point(FACE, mass=1.0)
    loaded_shell.masses.point([1], mass=2.0)
    fem = loaded_shell.mesh.queries.get_fem_data()
    face = fem.nodes.select(FACE).ids
    assert fem.nodes.masses.total_mass() == len(face) + 2.0


@pytest.mark.parametrize("dim", (0, 1, 2, 3))
def test_a_point_mass_still_takes_a_selection(cube, dim):
    tag = _select(cube, dim, "Sel")
    nodes = np.sort(cube.mesh_selection.get_nodes(dim, tag)["tags"])
    cube.masses.point("Sel", mass=3.0, rotational=(1.0, 2.0, 4.0))
    got = _masses(cube)
    np.testing.assert_array_equal(got.node_ids(), nodes)
    np.testing.assert_array_equal(
        got.mass_array(), np.tile([3.0, 3.0, 3.0, 1.0, 2.0, 4.0],
                                  (len(nodes), 1)))


def _expected(verb, dim, entities, reduction, defn):
    """The kernel resolver fed straight from gmsh, with no target lookup."""
    ids, xyz, _ = gmsh.model.mesh.getNodes()
    order = np.argsort(ids)
    resolver = MassResolver(
        ids[order].astype(np.int64), xyz.reshape(-1, 3)[order], None, None)
    rows = []
    for tag in entities:
        _, _, conn = gmsh.model.mesh.getElements(dim, tag)
        rows += [[int(n) for n in row]
                 for block in conn for row in block.reshape(-1, dim + 1)]
    if dim == 3:
        rows = [np.asarray(row, dtype=np.int64) for row in rows]
    records = getattr(resolver, f"resolve_{verb}_{reduction}")(defn, rows)
    return {r.node_id: r.mass for r in records}


@pytest.mark.parametrize("reduction", REDUCTIONS)
@pytest.mark.parametrize("verb,label", (
    ("line", "edge_lbl"), ("surface", "top_lbl"), ("volume", "cube")))
def test_group_label_and_tag_give_the_kernel_records_bit_for_bit(
        cube, verb, label, reduction):
    dim = VERB_DIM[verb]
    entities = [int(t) for t in cube.physical.entities(GROUP[dim])]
    for how in ({"target": GROUP[dim]}, {"pg": GROUP[dim]},
                {"target": label}, {"label": label},
                {"target": [(dim, t) for t in entities]},
                {"tag": [(dim, t) for t in entities]}):
        cube.masses.mass_defs.clear()
        _mass(cube, verb, reduction=reduction, **how)
        got = _masses(cube)
        want = _expected(verb, dim, entities, reduction,
                         cube.masses.mass_defs[0])
        assert {r.node_id: r.mass for r in got} == want, how
        assert got.total_mass() == pytest.approx(2.0, rel=1e-12)


@pytest.mark.parametrize("reduction", REDUCTIONS)
def test_a_part_gives_the_kernel_records_bit_for_bit(part, reduction):
    _mass(part, "volume", "blk", reduction=reduction)
    entities = [t for _, t in gmsh.model.getEntities(3)]
    want = _expected("volume", 3, entities, reduction,
                     part.masses.mass_defs[0])
    assert {r.node_id: r.mass for r in _masses(part)} == want
