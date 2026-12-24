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
from contextlib import contextmanager

import gmsh
import numpy as np
import pytest

from apeGmsh import apeGmsh
from apeGmsh._kernel.resolvers._mass_resolver import MassResolver
from apeGmsh.assembly import Assembly
from apeGmsh.core._compose_errors import ChainPhaseError
from apeGmsh.core._target_mesh import TargetMesh, TargetWithoutElementsWarning
from apeGmsh.interop.stko import read_scd
from apeGmsh.interop.stko.translate_mesh import build_mesh
from apeGmsh.mesh import _fem_extract
from apeGmsh.opensees import apeSees
from tests.interop.test_stko_translate_mesh import _write_scd

# No test here may meet the warning, except those that expect it.
pytestmark = pytest.mark.filterwarnings(
    "error::apeGmsh.core._target_mesh.TargetWithoutElementsWarning")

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


# ---------------------------------------------------------------------
# A point mass takes the nodes of the elements of its target
# ---------------------------------------------------------------------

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


def _face(axis, value):
    return next(t for d, t in gmsh.model.getEntities(2) if abs(
        gmsh.model.occ.getCenterOfMass(d, t)[axis] - value) < 1e-6)


def _embedded(g):
    """A block with a line in its base, a point in its top and a line that
    runs from a corner into its inside."""
    g.model.geometry.add_box(0, 0, 0, 1, 1, 1, label="b")
    occ = gmsh.model.occ
    foot = occ.addLine(occ.addPoint(.23, .31, 0), occ.addPoint(.74, .62, 0))
    spot = occ.addPoint(.45, .55, 1)
    bar = occ.addLine(1, occ.addPoint(.6, .7, .5))
    occ.synchronize()
    gmsh.model.mesh.embed(1, [foot], 2, _face(2, 0))
    gmsh.model.mesh.embed(0, [spot], 2, _face(2, 1))
    gmsh.model.mesh.embed(1, [bar], 3, 1)
    g.mesh.sizing.set_global_size(0.35)


def _two_solids(g):
    """Two blocks that share the face x = 1."""
    for i in range(2):
        g.model.geometry.add_box(i, 0, 0, 1, 1, 1, label="b" * (i + 1))
    g.model.boolean.fragment([(3, 1)], [(3, 2)])
    g.mesh.sizing.set_global_size(0.35)


def _hexahedra(g):
    """Two stacked blocks, and a small one and a bar inside the lower one,
    not joined.  Each block has 3 x 3 x 3 hexahedra."""
    add = g.model.geometry
    add.add_box(0, 0, 0, 1, 1, 1, label="b")
    add.add_box(0, 0, 1, 1, 1, 1)
    add.add_box(.21, .22, .23, .3, .3, .3)
    add.add_line(add.add_point(.13, .17, .11), add.add_point(.81, .77, .89))
    g.mesh.sizing.set_global_size(1 / 3)
    for _, t in gmsh.model.getBoundary(
            gmsh.model.getEntities(2), combined=False, oriented=False):
        gmsh.model.mesh.setTransfiniteCurve(t, 4)
    for _, t in gmsh.model.getEntities(2):
        gmsh.model.mesh.setTransfiniteSurface(t)
        gmsh.model.mesh.setRecombine(2, t)
    for _, t in gmsh.model.getEntities(3):
        gmsh.model.mesh.setTransfiniteVolume(t)


def _element_nodes(dts, meshdim):
    """The oracle, read from the elements before ``partition()``."""
    while dts[0][0] > meshdim:
        dts = gmsh.model.getBoundary(dts, combined=False, oriented=False)
    return sorted({int(n) for d, t in dts
                   for block in gmsh.model.mesh.getElements(d, t)[2]
                   for n in block})


def _point_mass_nodes(g, meshdim=3, **target):
    g.masses.mass_defs.clear()
    g.masses.point(mass=1.0, **target)
    return g.mesh.queries.get_fem_data(
        dim=meshdim).nodes.masses.node_ids().tolist()


@pytest.mark.parametrize("partition", (
    None, _metis(1), _metis(2), _metis(6), _scattered(3)),
    ids=("plain", "1", "2", "6", "scattered"))
@pytest.mark.parametrize("build,meshdim", (
    (_embedded, 3), (_embedded, 2), (_two_solids, 3), (_hexahedra, 3)),
    ids=("embedded", "embedded-2D", "two-solids", "hexahedra"))
def test_a_point_mass_takes_the_nodes_of_the_targets_elements(
        g, build, meshdim, partition):
    """Every way to name a target, on a plain and a partitioned mesh.

    ``getNodes(includeBoundary=True)`` leaves out the nodes of embedded
    entities, and after ``partition()`` some nodes where partitions meet.
    """
    build(g)
    solids, faces, curves, points = (
        gmsh.model.getEntities(d) for d in (3, 2, 1, 0))
    base = [(2, _face(2, 0))]
    for name, dts in (("V", solids), ("F", faces), ("C", curves),
                      ("Base", base)):
        g.physical.add(dts[0][0], [t for _, t in dts], name=name)
        g.labels.add(dts[0][0], [t for _, t in dts], name.lower())
    g.mesh.generation.generate(dim=meshdim)
    targets = [
        ({"pg": "V"}, solids), ({"pg": "F"}, faces), ({"pg": "C"}, curves),
        ({"pg": "Base"}, base), ({"tag": points}, points),
        ({"tag": solids}, solids), ({"tag": faces}, faces),
        ({"tag": curves}, curves), ({"tag": [faces[0], curves[-1]]}, None),
        ({"label": "v"}, solids), ({"label": "f"}, faces),
        ({"label": "c"}, curves), ({"label": "b"}, solids[:1]),
        *(({"tag": [dt]}, [dt]) for dt in solids + faces + curves),
    ]
    want = [_element_nodes(dts, meshdim) if dts else sorted(
        {*_element_nodes(faces[:1], meshdim),
         *_element_nodes(curves[-1:], meshdim)}) for _, dts in targets]
    if partition:
        partition(g)
    for (target, _), nodes in zip(targets, want, strict=True):
        assert _point_mass_nodes(g, meshdim, **target) == nodes, target


@pytest.mark.parametrize("n_parts", (0, 3))
def test_a_curve_without_length_gives_its_end_node(g, n_parts):
    """The poles of a sphere, which Gmsh does not mesh, are no gap."""
    g.model.geometry.add_sphere(0, 0, 0, 1)
    curves = gmsh.model.getEntities(1)
    g.physical.add_curve([t for _, t in curves], name="Meridian")
    g.mesh.sizing.set_global_size(0.5)
    g.mesh.generation.generate(dim=3)
    assert [len(gmsh.model.mesh.getElements(*dt)[0]) for dt in curves] == [
        0, 1, 0]
    want = _element_nodes(curves, 3)
    if n_parts:
        g.mesh.partitioning.partition(n_parts)
    assert _point_mass_nodes(g, pg="Meridian") == want
    assert _point_mass_nodes(g, tag=curves) == want
    pole = _point_mass_nodes(g, tag=curves[:1])
    assert len(pole) == 1 and pole[0] in want


@contextmanager
def _mesh_options(**options):
    """Set Mesh.* options, which would outlive the session, for a while."""
    before = {k: gmsh.option.getNumber(f"Mesh.{k}") for k in options}
    try:
        for k, value in options.items():
            gmsh.option.setNumber(f"Mesh.{k}", value)
        yield
    finally:
        for k, value in before.items():
            gmsh.option.setNumber(f"Mesh.{k}", value)


def _reload(g, path, *, save_all=0, binary=0):
    """Write the mesh to a .msh file and read it into an empty model."""
    with _mesh_options(SaveAll=save_all, Binary=binary):
        gmsh.write(str(path))
    gmsh.clear()
    g.model.io.load_msh(path)


def _refuses(target, noun, tag):
    lack = "node" if noun == "Point" else "elements"
    return pytest.raises(ValueError, match="^" + re.escape(
        f"Mass target {target!r}: Gmsh has no {lack} for {noun} {tag}, so "
        f"what it adds to the target is not known. Mesh it, or leave it out"))


@contextmanager
def _warns(target, *names):
    """One warning for the mass, with the names and the cure."""
    with pytest.warns(TargetWithoutElementsWarning) as caught:
        yield
    text, = (str(w.message) for w in caught
             if w.category is TargetWithoutElementsWarning)
    assert text.startswith(
        f"Mass target {target!r}: Gmsh has no elements for "
        f"{', '.join(names)}, so nodes may be missing. Mesh it, or leave it "
        f"out of the target.")
    assert "save that file with Mesh.SaveAll" in text
    assert ("the pole of a sphere" in text) == ("Curve" in text)


def _gmsh_nodes(dts):
    return sorted({int(n) for d, t in dts for n in gmsh.model.mesh.getNodes(
        d, t, includeBoundary=True, returnParametricCoord=False)[0]})


@pytest.mark.parametrize("binary", (0, 1), ids=("ascii", "binary"))
def test_a_surface_without_elements_warns_on_a_plain_mesh(
        g, tmp_path, binary):
    """Read from a file with the elements of the solid and of one side.

    Gmsh does not give the nodes of the line in the base and of the point in
    the top, and it gives all nodes of the sides.  The mass takes what Gmsh
    gives, and warns of both alike.  After partition() Gmsh knows neither.
    """
    _embedded(g)
    kept, side, base = _face(0, 0), _face(0, 1), _face(2, 0)
    g.physical.add_volume([1], name=BODY)
    g.physical.add_surface([kept], name="Kept")
    g.mesh.generation.generate(dim=3)
    want = {t: _element_nodes([(2, t)], 3) for t in (kept, side, base)}
    _reload(g, tmp_path / "box.msh", binary=binary)
    g.physical.add_surface([kept, side], name="Both")
    assert not len(gmsh.model.mesh.getElements(2, side)[0])

    assert _point_mass_nodes(g, pg="Kept") == want[kept]
    for tag, complete in ((side, True), (base, False)):
        target = [(2, tag)]
        with _warns(target, f"Surface {tag}"):
            got = _point_mass_nodes(g, tag=target)
        assert got == _gmsh_nodes(target)
        assert (got == want[tag]) == complete
    with _warns("Both", f"Surface {side}"):
        assert _point_mass_nodes(g, pg="Both") == sorted(
            {*want[kept], *want[side]})

    g.mesh.partitioning.partition(2)
    assert _point_mass_nodes(g, pg="Kept") == want[kept]
    for target in ({"tag": [(2, side)]}, {"pg": "Both"}):
        with _refuses(next(iter(target.values())), "Surface", side):
            _point_mass_nodes(g, **target)


@pytest.fixture
def frame(g, tmp_path):
    """Column, beam and column, from a file with the elements of the first
    column and the last support.  Returns the points and the lines."""
    add = g.model.geometry
    p = [add.add_point(*xyz) for xyz in (
        (0, 0, 0), (0, 0, 3), (4, 0, 3), (4, 0, 0))]
    lines = [add.add_line(*ends) for ends in zip(p, p[1:])]
    g.physical.add_curve(lines[:1], name="Column")
    g.physical.add_point(p[3:], name="Support")
    g.mesh.sizing.set_global_size(0.5)
    g.mesh.generation.generate(dim=1)
    assert len(gmsh.model.mesh.getNodes()[0]) == 21
    _reload(g, tmp_path / "frame.msh")
    g.physical.add_curve(lines, name="Frame")
    return p, lines


def test_a_curve_without_elements_warns_on_a_plain_mesh(g, frame):
    """A reloaded frame: 8 of its 21 nodes, where main gave them silently."""
    _, lines = frame
    column = _element_nodes([(1, lines[0])], 1)
    lost = [f"Curve {t}" for t in lines[1:]]
    with _warns("Frame", *lost):
        got = _point_mass_nodes(g, meshdim=1, pg="Frame")
    assert got == _gmsh_nodes([(1, t) for t in lines])
    assert len(got) == 8 and set(got) > set(column)
    for t, name in zip(lines[1:], lost):
        with _warns([(1, t)], name):
            assert len(_point_mass_nodes(g, meshdim=1, tag=[(1, t)])) == 1
    assert _point_mass_nodes(g, meshdim=1, pg="Column") == column

    g.mesh.partitioning.partition(2)
    with _refuses("Frame", "Curve", lines[1]):
        _point_mass_nodes(g, meshdim=1, pg="Frame")


def test_every_mass_warns_once(g, frame):
    _, lines = frame
    g.masses.point("Frame", mass=1.0)
    g.masses.point("Column", mass=1.0)
    g.masses.point(tag=[(1, lines[2])], mass=1.0)
    with pytest.warns(TargetWithoutElementsWarning) as caught:
        g.mesh.queries.get_fem_data(dim=1)
    assert [str(w.message).split(":")[0] for w in caught
            if w.category is TargetWithoutElementsWarning] == [
        "Mass target 'Frame'", f"Mass target [(1, {lines[2]})]"]


def test_a_point_is_complete_with_its_node_and_refuses_without(g, frame):
    """The beam's right end is in no element of the file, so has no node.

    The column's ends have a node and no element.  Nothing can be missing
    there, so no warning, which this file turns into an error.  After
    partition() Gmsh does not know which node that is.
    """
    p, _ = frame
    pair = [(0, p[3]), (0, p[2])]
    for target in (pair[1:], pair):  # alone, and beside one that has a node
        with _refuses(target, "Point", p[2]) as exc:
            _point_mass_nodes(g, meshdim=1, tag=target)
        assert "Curve" not in str(exc.value)
    support = _point_mass_nodes(g, meshdim=1, pg="Support")
    assert len(support) == 1
    ids, xyz, _ = gmsh.model.mesh.getNodes()
    at = {tuple(c): int(n) for n, c in zip(ids, xyz.reshape(-1, 3))}
    foot, head = at[0, 0, 0], at[0, 0, 3]
    for tags, nodes in ((p[:1], [foot]), (p[1:2], [head]),
                        ([p[0], p[1], p[3]], [foot, head, *support])):
        assert not len(gmsh.model.mesh.getElements(0, tags[0])[0])
        assert _point_mass_nodes(
            g, meshdim=1, tag=[(0, t) for t in tags]) == sorted(nodes)

    g.mesh.partitioning.partition(2)
    assert _point_mass_nodes(g, meshdim=1, pg="Support") == support
    for t in p[1:3]:
        with _refuses([(0, t)], "Point", t):
            _point_mass_nodes(g, meshdim=1, tag=[(0, t)])


def test_a_surface_that_the_file_does_not_have_warns(g, tmp_path):
    """Only one face was saved: the base keeps the nodes of a shared edge.
    The volume is above the dimension of the mesh, and takes its faces."""
    g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
    side, base = _face(0, 0), _face(2, 0)
    g.physical.add_surface([side], name="Kept")
    g.mesh.sizing.set_global_size(0.4)
    g.mesh.generation.generate(dim=3)
    want = _element_nodes([(2, side)], 3)
    _reload(g, tmp_path / "side.msh")
    target = [(2, base)]
    with _warns(target, f"Surface {base}"):
        got = _point_mass_nodes(g, meshdim=2, tag=target)
    assert set(got) < set(want)
    with _warns([(3, 1)], *(f"Surface {t}" for _, t in gmsh.model.getBoundary(
            [(3, 1)], oriented=False) if t != side)):
        assert _point_mass_nodes(g, meshdim=2, tag=[(3, 1)]) == want


@pytest.mark.parametrize("n_parts", (0, 3))
def test_a_volume_that_was_never_meshed(g, n_parts):
    """Alone, and beside a meshed one that would hide it: the group has a
    volume of 2, and a volume mass on it gave 1."""
    _two_solids(g)
    g.physical.add_volume([1, 2], name="Both")
    g.mesh.generation.generate(dim=3)
    gmsh.model.mesh.clear([(3, 2)])
    if n_parts:
        g.mesh.partitioning.partition(n_parts)
    for name in ("Both", "bb"):
        g.masses.mass_defs.clear()
        _mass(g, "volume", name)
        with _refuses(name, "Volume", 2):
            _masses(g)
        with (_refuses(name, "Volume", 2) if n_parts else
              _warns(name, "Volume 2")):
            _point_mass_nodes(g, target=name)
    g.masses.mass_defs.clear()
    _mass(g, "volume", "b", rho=1.0)
    assert _masses(g).total_mass() == pytest.approx(1.0)


@pytest.mark.parametrize("reduction", REDUCTIONS)
@pytest.mark.parametrize("n_parts", (0, 2))
def test_a_distributed_mass_refuses_a_group_that_lacks_elements(
        g, tmp_path, n_parts, reduction):
    """Two unit faces or edges, and the file has the elements of one."""
    g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
    g.physical.add_volume([1], name=BODY)
    g.physical.add_surface([1], name="Face")
    g.physical.add_curve([1], name="Curve")
    g.mesh.sizing.set_global_size(0.4)
    g.mesh.generation.generate(dim=3)
    _reload(g, tmp_path / "box.msh")
    g.physical.add_surface([1, 2], name="Faces")
    g.physical.add_curve([1, 2], name="Curves")
    if n_parts:
        g.mesh.partitioning.partition(n_parts)
    for verb, one, both, noun in (("surface", "Face", "Faces", "Surface"),
                                  ("line", "Curve", "Curves", "Curve")):
        g.masses.mass_defs.clear()
        _mass(g, verb, both, reduction=reduction)
        with _refuses(both, noun, 2):
            _masses(g)
        g.masses.mass_defs.clear()
        _mass(g, verb, one, reduction=reduction)
        assert _masses(g).total_mass() == pytest.approx(2.0)


@pytest.mark.parametrize("n_parts", (0, 2))
def test_a_curve_without_length_from_a_file(g, tmp_path, n_parts):
    """There a pole looks like any curve without elements, and the message
    says what to do.  In the live model it does not refuse or warn."""
    g.model.geometry.add_sphere(0, 0, 0, 1)
    curves = gmsh.model.getEntities(1)
    g.mesh.sizing.set_global_size(0.5)
    g.mesh.generation.generate(dim=3)
    want = _element_nodes(curves, 3)

    def line_mass(tags):
        g.masses.mass_defs.clear()
        _mass(g, "line", tag=tags, rho=1.0)
        return _masses(g).total_mass()

    assert line_mass(curves) == pytest.approx(np.pi, rel=0.05)
    _reload(g, tmp_path / "all.msh", save_all=1)
    if n_parts:
        g.mesh.partitioning.partition(n_parts)
        with _refuses(curves, "Curve", 1) as exc:
            _point_mass_nodes(g, tag=curves)
        assert "the pole of a sphere" in str(exc.value)
    else:
        with _warns(curves, "Curve 1", "Curve 3"):
            assert _point_mass_nodes(g, tag=curves) == want
    with _refuses(curves, "Curve", 1) as exc:
        line_mass(curves)
    assert "the pole of a sphere" in str(exc.value)
    # the cure
    assert _point_mass_nodes(g, tag=curves[1:2]) == want
    assert line_mass(curves[1:2]) == pytest.approx(np.pi, rel=0.05)


def test_a_file_with_all_elements_gives_no_warning(g, tmp_path):
    """Mesh.SaveAll, the cure in the message: all nodes, embedded ones too."""
    _embedded(g)
    g.physical.add_volume([1], name=BODY)
    g.mesh.generation.generate(dim=3)
    want = {dt: _element_nodes([dt], 3) for dt in gmsh.model.getEntities()}
    _reload(g, tmp_path / "all.msh", save_all=1)
    for dt, nodes in want.items():
        assert _point_mass_nodes(g, tag=[dt]) == nodes


def _check_each_entity(g, meshdim, n_parts):
    """Each entity against its elements, read before partition()."""
    want = {dt: _element_nodes([dt], meshdim)
            for dt in gmsh.model.getEntities()}
    if n_parts:
        g.mesh.partitioning.partition(n_parts)
    for dt, nodes in want.items():
        assert nodes and _point_mass_nodes(g, meshdim, tag=[dt]) == nodes, dt


@pytest.mark.parametrize("n_parts", (0, 2))
def test_a_beam_from_a_msh_2_2_file_keeps_its_ends(g, tmp_path, n_parts):
    """That format does not say which points bound a curve."""
    add = g.model.geometry
    p = [add.add_point(x, 0, 0) for x in (0, 1, 2)]
    g.physical.add_curve(
        [add.add_line(*ends) for ends in zip(p, p[1:])], name="Beam")
    g.physical.add_point(p, name="Ends")
    g.mesh.sizing.set_global_size(0.5)
    g.mesh.generation.generate(dim=1)
    with _mesh_options(MshFileVersion=2.2):
        _reload(g, tmp_path / "beam.msh")
    assert not gmsh.model.getBoundary([(1, 1)])
    _check_each_entity(g, 1, n_parts)
    # 2 lines of 3 elements: 7 nodes
    assert _point_mass_nodes(g, meshdim=1, pg="Beam") == sorted(
        int(n) for n in gmsh.model.mesh.getNodes()[0])
    assert len(_point_mass_nodes(g, meshdim=1, pg="Beam")) == 7


@pytest.mark.parametrize("n_parts", (0, 2))
def test_a_solid_from_a_msh_2_2_file(g, tmp_path, n_parts):
    _embedded(g)
    g.mesh.generation.generate(dim=3)
    with _mesh_options(MshFileVersion=2.2):
        _reload(g, tmp_path / "box.msh", save_all=1)
    assert not gmsh.model.getBoundary([(3, 1)])
    _check_each_entity(g, 3, n_parts)


@pytest.mark.parametrize("n_parts", (0, 2))
def test_entities_that_own_no_node_give_those_of_their_elements(g, n_parts):
    """Discrete entities, as the STKO import makes them: the surface owns all
    nodes, and the curve and the point on it have elements but no node."""
    surface, curve, point = (
        gmsh.model.addDiscreteEntity(d) for d in (2, 1, 0))
    add = gmsh.model.mesh
    add.addNodes(2, surface, [1, 2, 3, 4, 5, 6],
                 [0, 0, 0, 1, 0, 0, 2, 0, 0, 0, 1, 0, 1, 1, 0, 2, 1, 0])
    add.addElementsByType(surface, 3, [1, 2], [1, 2, 5, 4, 2, 3, 6, 5])
    add.addElementsByType(curve, 1, [3, 4], [1, 2, 2, 3])
    add.addElementsByType(point, 15, [5], [3])
    if n_parts:
        g.mesh.partitioning.partition(n_parts)
    for dt, nodes in (((2, surface), [1, 2, 3, 4, 5, 6]),
                      ((1, curve), [1, 2, 3]), ((0, point), [3])):
        assert _point_mass_nodes(g, 2, tag=[dt]) == nodes


@pytest.mark.parametrize("n_parts", (0, 2, 3))
def test_the_curve_and_point_groups_of_an_stko_import(g, tmp_path, n_parts):
    """The import does not say which points bound a curve, and a node belongs
    to one entity only.  The nodes are those of the document's elements, drawn
    in ``test_stko_translate_mesh.py``."""
    build_mesh(g, read_scd(_write_scd(tmp_path / "model.scd")))
    want = {
        "Beam|Col": [1, 7], "Columns.edges": [1, 7],
        "All.edges": [1, 2, 3, 4, 5, 6, 7], "cond:1:base.edges": [1, 2, 3],
        "Columns.vertices": [7], "All.vertices": [1, 3, 4, 6, 7],
        "Master": [10], "cond:1:base.vertices": [1],
        "rd:2:10:master": [10], "rd:2:10:slaves": [2, 5],
    }
    assert set(want) == {gmsh.model.getPhysicalName(d, t) for d in (0, 1)
                         for _, t in gmsh.model.getPhysicalGroups(d)}
    if n_parts:
        g.mesh.partitioning.partition(n_parts)
    for name, nodes in want.items():
        assert _point_mass_nodes(g, meshdim=None, pg=name) == nodes, name


@pytest.mark.parametrize("n_parts", (0, 2))
def test_a_tag_that_is_not_in_the_model_refuses(cube, n_parts):
    """Also beside one that is, where the rest would hide it."""
    if n_parts:
        cube.mesh.partitioning.partition(n_parts)
    for verb, noun, dim in (("point", "Surface", 2), ("line", "Curve", 1),
                            ("surface", "Surface", 2), ("volume", "Volume", 3)):
        cube.masses.mass_defs.clear()
        tags = [(dim, 1), (dim, 99)]
        if verb == "point":
            cube.masses.point(tag=tags, mass=1.0)
        else:
            _mass(cube, verb, tag=tags)
        with pytest.raises(ValueError, match="^" + re.escape(
                f"Mass target {tags}: {noun} 99 is not in the model.")):
            _masses(cube)


@pytest.mark.parametrize("n_parts", (0, 4))
def test_the_lookup_has_a_stable_order(g, n_parts):
    """First seen on a plain mesh, as Gmsh gives them; ascending after
    partition().  Ties and contact depend on it."""
    _two_solids(g)
    g.mesh.generation.generate(dim=3)
    dts = [*reversed(gmsh.model.getEntities(2)), (3, 2)]
    want = dict.fromkeys(
        int(n) for d, t in dts for n in gmsh.model.mesh.getNodes(
            d, t, includeBoundary=True)[0])
    if n_parts:
        g.mesh.partitioning.partition(n_parts)
        want = sorted(want)
    got = TargetMesh().nodes(dts, "Target")
    assert got.dtype == np.int64
    assert got.tolist() == list(want)


def test_a_resolve_walks_the_partition_entities_once(two_parts, monkeypatch):
    """Not once per definition, and nothing is kept for the next resolve."""
    g = two_parts
    g.mesh.partitioning.partition(3)
    calls = []
    real = _fem_extract._source_entity
    monkeypatch.setattr(_fem_extract, "_source_entity",
                        lambda d, t: calls.append((d, t)) or real(d, t))
    shared = [(2, int(t)) for t in g.physical.entities("Shared")]
    for _ in range(4):
        g.masses.point(tag=shared, mass=1.0)
        _mass(g, "surface", tag=shared)
    ids, xyz, _ = gmsh.model.mesh.getNodes()
    order = np.argsort(ids)
    ids, xyz = ids[order].astype(np.int64), xyz.reshape(-1, 3)[order]
    for _ in range(2):
        calls.clear()
        g.masses.resolve(ids, xyz)
        assert sorted(calls) == sorted(gmsh.model.getEntities())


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
    ("line", [(2, 1)]), ("surface", [(3, 1)]), ("volume", [(2, 1)])))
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


def test_a_point_mass_with_no_node_refuses(cube):
    cube.mesh_selection.add(0, [], name="Empty")
    cube.masses.point("Empty", mass=1.0)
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
