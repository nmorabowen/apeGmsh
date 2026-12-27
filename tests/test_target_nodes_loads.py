"""A load, a prescribed displacement or a ``fem`` selection takes the nodes
and elements of its target, on a plain and on a partitioned mesh (#3537).

Before, ``getNodes(includeBoundary=True)`` left out the nodes of geometry
embedded in the target, and after ``partition()`` some nodes where partitions
meet.  A part or a raw ``(dim, tag)`` has no elements of its own there, so its
load was zero without a word.

The oracle is always read from Gmsh before ``partition()``.  The lookup itself
is tested with the masses (``test_masses_mesh_selection_refuse.py``).
"""
from __future__ import annotations

import re

import gmsh
import numpy as np
import pytest

from apeGmsh._kernel.resolvers._source import GmshSource
from apeGmsh.core._target_mesh import TargetMesh, TargetWithoutElementsWarning

# No test here may meet the warning, except those that expect it.
pytestmark = [
    pytest.mark.filterwarnings(
        "error::apeGmsh.core._target_mesh.TargetWithoutElementsWarning"),
    # The lower block is loaded on all its faces, also where another one is.
    pytest.mark.filterwarnings(
        "ignore::apeGmsh.core.LoadsComposite.PressureDirectionWarning"),
]

G = (0.0, 0.0, -1.0)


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


PARTITIONS = pytest.mark.parametrize(
    "partition", (_metis(1), _metis(2), _metis(6), _scattered(3)),
    ids=("1", "2", "6", "scattered"))


def _face(axis, value, volume=1):
    return next(t for d, t in gmsh.model.getBoundary(
        [(3, volume)], oriented=False)
        if abs(gmsh.model.occ.getCenterOfMass(d, t)[axis] - value) < 1e-6)


def _hexahedra(g):
    """Two stacked unit blocks, and a small one inside the lower one, not
    joined.  Each has 3 x 3 x 3 hexahedra, and METIS loses nodes on it."""
    for name, box in (("lo", (0, 0, 0, 1, 1, 1)), ("up", (0, 0, 1, 1, 1, 1)),
                      ("in", (.21, .22, .23, .3, .3, .3))):
        with g.parts.part(name):
            g.model.geometry.add_box(*box)
    g.mesh.sizing.set_global_size(1 / 3)
    for _, t in gmsh.model.getEntities(1):
        gmsh.model.mesh.setTransfiniteCurve(t, 4)
    for _, t in gmsh.model.getEntities(2):
        gmsh.model.mesh.setTransfiniteSurface(t)
        gmsh.model.mesh.setRecombine(2, t)
    for _, t in gmsh.model.getEntities(3):
        gmsh.model.mesh.setTransfiniteVolume(t)


def _embedded(g):
    """A unit block with a line in its base and a point in its top."""
    with g.parts.part("lo"):
        g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
    base, top = _face(2, 0), _face(2, 1)
    occ = gmsh.model.occ
    foot = occ.addLine(occ.addPoint(.23, .31, 0), occ.addPoint(.74, .62, 0))
    spot = occ.addPoint(.45, .55, 1)
    occ.synchronize()
    gmsh.model.mesh.embed(1, [foot], 2, base)
    gmsh.model.mesh.embed(0, [spot], 2, top)
    g.mesh.sizing.set_global_size(0.35)


#: of all solids
VOLUME = {_hexahedra: 2.027, _embedded: 1.0}
MODELS = pytest.mark.parametrize(
    "build", (_hexahedra, _embedded), ids=("hexahedra", "embedded"))


def _mesh(g, build, dim=3):
    """Mesh the model and name its entities.  Name -> its entities."""
    build(g)
    named = {
        "V": gmsh.model.getEntities(3),
        "F": gmsh.model.getBoundary([(3, 1)], oriented=False),
        "Base": [(2, _face(2, 0))], "Top": [(2, _face(2, 1))]}
    named["C"] = sorted(set(gmsh.model.getBoundary(
        named["F"], combined=False, oriented=False)))
    named["Around"] = gmsh.model.getBoundary(named["Base"], oriented=False)
    for name, dts in named.items():
        tags = [t for _, t in dts]
        g.physical.add(dts[0][0], tags, name=name)
        g.labels.add(dts[0][0], tags, name.lower())
    g.mesh.generation.generate(dim=dim)
    return named


def _gmsh_elements(dts):
    return {int(e) for d, t in dts
            for block in gmsh.model.mesh.getElements(d, t)[1] for e in block}


def _element_nodes(dts):
    return {int(n) for d, t in dts
            for block in gmsh.model.mesh.getElements(d, t)[2] for n in block}


def _varying(xyz):
    return 1.0 + xyz[0] + 2 * xyz[1] + 3 * xyz[2]


def _verbs():
    """Name -> (target, declaration, total force; None if not a check)."""
    out = {}

    def add(name, target, declare, total=None):
        out[name] = (target, declare, total)

    add("point.force", "V", lambda g, **t: g.loads.point.force(
        force=(1., 2., 3.), **t))
    add("point.moment", "F", lambda g, **t: g.loads.point.moment(
        moment=(1., 2., 3.), **t))
    # the radius takes every node of the target
    add("point.force_closest", "Base",
        lambda g, **t: g.loads.point.force_closest(
            (0, 0, 0), force=(1., 0., 0.), tol=9., **_within(t)))
    add("point.moment_closest", "C",
        lambda g, **t: g.loads.point.moment_closest(
            (0, 0, 0), moment=(1., 0., 0.), tol=9., **_within(t)))
    for form in ("tributary", "consistent", "element"):
        how = ({"target_form": "element"} if form == "element"
               else {"reduction": form})
        add(f"line-{form}", "C", lambda g, how=how, **t: g.loads.line(
            magnitude=1., direction=G, **how, **t), (0, 0, -12))
        add(f"line-varying-{form}", "C",
            lambda g, how=how, **t: g.loads.line(
                magnitude=_varying, direction=G, **how, **t), (0, 0, -48))
        if form != "element":
            add(f"line-away_from-{form}", "Around",
                lambda g, how=how, **t: g.loads.line(
                    magnitude=1., normal=True, away_from=(.5, .5, 0.),
                    **how, **t), (0, 0, 0))
            add(f"surface.shear-{form}", "Base",
                lambda g, how=how, **t: g.loads.surface.shear(
                    vector=(0., 1., 0.), **how, **t), (0, 1, 0))
        add(f"surface.pressure-{form}", "Base",
            lambda g, how=how, **t: g.loads.surface.pressure(
                magnitude=2., **how, **t), (0, 0, 2))
        add(f"surface.pressure-all-{form}", "F",
            lambda g, how=how, **t: g.loads.surface.pressure(
                magnitude=2., **how, **t))
        add(f"surface.traction-{form}", "F",
            lambda g, how=how, **t: g.loads.surface.traction(
                vector=G, **how, **t), (0, 0, -6))
        add(f"gravity-{form}", "V", lambda g, how=how, **t: g.loads.gravity(
            g=G, density=1., **how, **t), "weight")
        add(f"volume-{form}", "V", lambda g, how=how, **t: g.loads.volume(
            force_per_volume=G, **how, **t), "weight")
        # a surface of a plane model: the force is per area
        add(f"gravity-2D-{form}", "Base",
            lambda g, how=how, **t: g.loads.gravity(
                g=G, density=1., **how, **t), (0, 0, -1))
    resultant = "surface.force_resultant_center_mass"
    add(resultant, "F",
        lambda g, **t: g.loads.surface.force_resultant_center_mass(
            force=(1., 2., 3.), moment=(1., 0., 0.), **t), (1, 2, 3))
    add(f"{resultant}-normal", "Base",
        lambda g, **t: g.loads.surface.force_resultant_center_mass(
            magnitude=5., normal=True, **t), (0, 0, -5))
    add("displacements.point", "V", lambda g, **t: g.displacements.point(
        values=(.1, .2, .3), **t))
    add("displacements.surface", "F", lambda g, **t: g.displacements.surface(
        disp_xyz=(.1, 0, 0), rot_xyz=(0, 0, .2), **t))
    add("displacements.surface-normal", "Base",
        lambda g, **t: g.displacements.surface(
            magnitude=.1, normal=True, **t))
    # resolves its nodes through g.loads
    add("constraints.bc", "Base", lambda g, **t: g.constraints.bc(**t))
    return out


def _within(target):
    """The keywords that name the target of a ``*_closest`` verb."""
    return {"within" if k == "target" else k: v for k, v in target.items()}


VERBS = _verbs()
#: these give every node of the target the same, so they need all of them
NODE_VERBS = {name for name in VERBS if name.startswith((
    "point.", "surface.force_resultant", "displacements.", "constraints."))}


def _resolve(g, name, target, dim=3):
    """What the verb puts on each node, and on each element."""
    for declared in (g.loads.load_defs, g.displacements.disp_defs,
                     g.constraints._bc_defs):
        declared.clear()
    VERBS[name][1](g, **target)
    fem = g.mesh.queries.get_fem_data(dim=dim)
    out = {}
    for r in fem.nodes.loads:
        out[r.node_id] = np.concatenate([
            r.force_xyz or np.zeros(3), r.moment_xyz or np.zeros(3)])
    for r in fem.nodes.sp:
        out.setdefault(r.node_id, np.zeros(6))[r.dof - 1] = r.value + 1
    elements = {r.element_id: (r.load_type, r.params)
                for r in fem.elements.loads}
    return out, elements


def _targets(name, named):
    """Every way to name the target of the verb."""
    where = VERBS[name][0]
    ways = [{"pg": where}, {"label": where.lower()}, {"tag": named[where]},
            {"target": where}]
    # A part covers all its curves, faces and solids, so "V" and "F".
    if where in "VFC" and "resultant" not in name:
        ways.append({"target": "lo"})
    return ways


@pytest.mark.parametrize("n_parts", (2, 6))
@MODELS
@pytest.mark.parametrize("name", VERBS)
def test_a_verb_gives_the_same_on_a_partitioned_mesh(
        g, name, build, n_parts):
    where, _, total = VERBS[name]
    named = _mesh(g, build)
    targets = _targets(name, named)
    want = [_resolve(g, name, target) for target in targets]
    # The plain mesh, against Gmsh and against the totals by hand.  The
    # nodes of a part are those in its bounding box.
    for (nodes, elements), target in zip(want, targets, strict=True):
        assert nodes or elements
        if target == {"target": "lo"}:
            continue
        if name in NODE_VERBS:
            assert set(nodes) == _element_nodes(named[where])
        elif elements:
            assert set(elements) == _gmsh_elements(named[where])
        if total and nodes:
            if total == "weight":
                total = (0, 0, -VOLUME[build])
            np.testing.assert_allclose(
                sum(nodes.values())[:3], total, atol=1e-9)

    g.mesh.partitioning.partition(n_parts)
    for (nodes, elements), target in zip(want, targets, strict=True):
        got, got_elements = _resolve(g, name, target)
        assert set(got) == set(nodes), target
        for n in nodes:
            np.testing.assert_allclose(
                got[n], nodes[n], atol=1e-12, err_msg=str(target))
        assert got_elements == elements, target


@pytest.mark.parametrize("form", ("tributary", "consistent"))
@pytest.mark.parametrize("magnitude", (3.0, _varying), ids=("uniform", "field"))
@PARTITIONS
def test_a_normal_line_load_finds_the_surface_of_its_curve(
        g, partition, magnitude, form):
    """Its sign comes from the one surface the curve bounds.  The pieces of
    that surface, and the cuts between them, are not other surfaces."""
    with g.parts.part("plate"):
        g.model.geometry.add_rectangle(0, 0, 0, 2, 1)
    curves = gmsh.model.getEntities(1)
    bottom = [(d, t) for d, t in curves
              if abs(gmsh.model.occ.getCenterOfMass(d, t)[1]) < 1e-6]
    g.physical.add_curve([t for _, t in curves], name="All")
    g.labels.add(1, [t for _, t in bottom], "bottom")
    g.mesh.sizing.set_global_size(0.3)
    g.mesh.generation.generate(dim=2)

    def resolve(**target):
        g.loads.load_defs.clear()
        g.loads.line(magnitude=magnitude, normal=True, reduction=form,
                     **target)
        loads = g.mesh.queries.get_fem_data(dim=2).nodes.loads
        return {r.node_id: np.array(r.force_xyz) for r in loads}

    targets = ({"pg": "All"}, {"label": "bottom"}, {"tag": bottom},
               {"tag": curves}, {"target": "plate"})
    want = [resolve(**t) for t in targets]
    # positive pushes into the plate
    if magnitude == 3.0:
        for i, total in ((0, (0, 0, 0)), (1, (0, 6, 0)), (2, (0, 6, 0))):
            np.testing.assert_allclose(
                sum(want[i].values()), total, atol=1e-12)
    partition(g)
    for nodes, target in zip(want, targets):
        got = resolve(**target)
        assert set(got) == set(nodes), target
        for n in nodes:
            np.testing.assert_allclose(got[n], nodes[n], atol=1e-12)


@pytest.mark.parametrize("partition", (None, _metis(2), _scattered(3)),
                         ids=("plain", "2", "scattered"))
def test_a_normal_line_load_still_refuses_a_curve_between_two_surfaces(
        g, partition):
    for i in range(2):
        g.model.geometry.add_rectangle(i, 0, 0, 1, 1)
    g.model.boolean.fragment([(2, 1)], [(2, 2)])
    joint = next(t for d, t in gmsh.model.getEntities(1) if np.allclose(
        gmsh.model.occ.getCenterOfMass(d, t), (1, .5, 0)))
    g.physical.add_curve([joint], name="Joint")
    g.mesh.sizing.set_global_size(0.4)
    g.mesh.generation.generate(dim=2)
    if partition:
        partition(g)
    g.loads.line(pg="Joint", magnitude=1., normal=True)
    with pytest.raises(ValueError, match=f"curve {joint} bounds 2 surfaces"):
        g.mesh.queries.get_fem_data(dim=2)


@pytest.mark.parametrize(
    "partition", (None, _metis(1), _metis(2), _metis(6), _scattered(3)),
    ids=("plain", "1", "2", "6", "scattered"))
@pytest.mark.parametrize("dim", (3, 2))
@MODELS
def test_fem_selections_take_the_elements_of_the_target(
        g, build, dim, partition):
    named = _mesh(g, build, dim)
    if dim == 2:
        del named["V"]
    nodes = {name: _element_nodes(dts) for name, dts in named.items()}
    elements = {name: _gmsh_elements(dts) for name, dts in named.items()}
    part = g.parts.instances["lo"].entities
    of_part = _gmsh_elements([(d, t) for d, ts in part.items() for t in ts])
    if partition:
        partition(g)
    fem = g.mesh.queries.get_fem_data(dim=None)
    for name, dts in named.items():
        for how in ({"pg": name}, {"label": name.lower()}, {"target": dts},
                    {"target": name}):
            assert set(fem.nodes.select(**how).ids) == nodes[name], how
            assert set(fem.elements.select(**how).ids) == elements[name], how
    assert set(fem.elements.select("lo").ids) == of_part
    source = GmshSource(g)
    for name in named:
        assert source.nodes_for(name).tolist() == sorted(nodes[name])


def test_the_order_of_the_records_on_a_plain_mesh_is_that_of_gmsh(g):
    """Nothing is embedded, so nothing changes, order included."""
    named = _mesh(g, _hexahedra)
    for name in ("V", "F", "C"):
        g.loads.load_defs.clear()
        g.loads.point.force(pg=name, force=(1., 0., 0.))
        want: set[int] = set()
        for d, t in named[name]:
            want.update(int(n) for n in gmsh.model.mesh.getNodes(
                d, t, includeBoundary=True, returnParametricCoord=False)[0])
        fem = g.mesh.queries.get_fem_data(dim=3)
        assert [r.node_id for r in fem.nodes.loads] == list(want)


def _reload(g, path, version=4.1):
    """Write the mesh to a .msh file and read it into an empty model."""
    before = {o: gmsh.option.getNumber(o)
              for o in ("Mesh.MshFileVersion", "Mesh.SaveAll")}
    try:
        gmsh.option.setNumber("Mesh.MshFileVersion", version)
        gmsh.option.setNumber("Mesh.SaveAll", 0)
        gmsh.write(str(path))
    finally:
        for option, value in before.items():
            gmsh.option.setNumber(option, value)
    gmsh.clear()
    g.model.io.load_msh(path)


@pytest.mark.parametrize("n_parts", (0, 2))
def test_a_mesh_that_does_not_record_its_boundaries(g, tmp_path, n_parts):
    """A beam of two lines from a version 2.2 file: main gave 4 of 7 nodes."""
    add = g.model.geometry
    p = [add.add_point(x, 0, 0) for x in (0, 3, 6)]
    g.physical.add_curve([add.add_line(*p[:2]), add.add_line(*p[1:])],
                         name="Beam")
    g.physical.add_point(p, name="Ends")
    g.mesh.sizing.set_global_size(1.0)
    g.mesh.generation.generate(dim=1)
    _reload(g, tmp_path / "beam.msh", version=2.2)
    beam = [(1, int(t)) for t in g.physical.entities("Beam")]
    if n_parts:
        g.mesh.partitioning.partition(n_parts)
    for target in ({"pg": "Beam"}, {"tag": beam}):
        g.loads.load_defs.clear()
        g.displacements.disp_defs.clear()
        g.loads.point.force(force=(1., 0., 0.), **target)
        g.displacements.point(dofs=[1, 0, 0], **target)
        fem = g.mesh.queries.get_fem_data(dim=1)
        assert len(fem.nodes.loads) == len(list(fem.nodes.sp)) == 7
    assert len(fem.nodes.select(beam).ids) == 7


# ---------------------------------------------------------------------
# Nothing resolves to less than its target without a word
# ---------------------------------------------------------------------

@pytest.fixture
def half(g, tmp_path):
    """A block from a file that has the elements of one of two faces."""
    g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
    g.physical.add_volume([1], name="Body")
    g.physical.add_surface([1], name="Kept")
    g.mesh.sizing.set_global_size(0.4)
    g.mesh.generation.generate(dim=3)
    _reload(g, tmp_path / "box.msh")
    g.physical.add_surface([1, 2], name="Both")
    return g


@pytest.mark.parametrize("n_parts", (0, 2))
@pytest.mark.parametrize("name", (
    "surface.traction-tributary", "surface.traction-consistent",
    "surface.traction-element", "surface.pressure-tributary",
    "surface.shear-consistent", "gravity-2D-element",
    "point.force", "displacements.point", "displacements.surface",
    "constraints.bc"))
def test_a_group_that_lacks_elements(half, name, n_parts):
    """A verb that needs elements refuses.  One that needs only nodes takes
    those that Gmsh gives and warns, or refuses on a partitioned mesh."""
    if n_parts:
        half.mesh.partitioning.partition(n_parts)
    _resolve(half, name, {"pg": "Kept"})
    lacks = "^(bc t|T)arget 'Both': Gmsh has no elements for Surface 2"
    if n_parts or name not in NODE_VERBS:
        with pytest.raises(ValueError, match=lacks):
            _resolve(half, name, {"pg": "Both"})
    else:
        want = {int(n) for t in (1, 2) for n in gmsh.model.mesh.getNodes(
            2, t, includeBoundary=True)[0]}
        with pytest.warns(TargetWithoutElementsWarning, match=lacks):
            assert set(_resolve(half, name, {"pg": "Both"})[0]) == want


@pytest.mark.parametrize("n_parts", (0, 2))
def test_a_raw_selection_that_lacks_elements(half, n_parts):
    if n_parts:
        half.mesh.partitioning.partition(n_parts)
    fem = half.mesh.queries.get_fem_data(dim=None)
    text = re.escape("Target (2, 2): Gmsh has no elements for Surface 2")
    with pytest.raises(RuntimeError, match=text):
        fem.elements.select((2, 2))
    if n_parts:
        with pytest.raises(RuntimeError, match=text):
            fem.nodes.select((2, 2))
    else:
        with pytest.warns(TargetWithoutElementsWarning, match=text):
            assert len(fem.nodes.select((2, 2)).ids)
    for select in (fem.nodes.select, fem.elements.select):
        with pytest.raises(RuntimeError, match="Surface 99 is not in the mod"):
            select((2, 99))


@pytest.mark.parametrize("n_parts", (0, 2))
def test_a_target_without_elements_of_the_loads_dimension_refuses(g, n_parts):
    """Each gave zero load.  Only the 2-D mesh was generated."""
    named = _mesh(g, _embedded, dim=2)
    if n_parts:
        g.mesh.partitioning.partition(n_parts)
    for name, target, noun in (
            ("gravity-tributary", {"pg": "V"}, "volume"),
            ("gravity-element", {"target": "lo"}, "volume"),
            ("volume-consistent", {"tag": named["V"]}, "volume"),
            ("line-tributary", {"tag": named["F"]}, "line"),
            ("line-element", {"tag": named["F"]}, "line"),
            ("line-varying-element", {"tag": named["F"]}, "line"),
            ("surface.traction-consistent", {"tag": named["C"]}, "surface"),
            ("surface.traction-element", {"tag": named["C"]}, "surface")):
        shown = re.escape(repr(next(iter(target.values()))))
        with pytest.raises(ValueError, match=(
                f"^Target {shown} has no mesh {noun} elements")):
            _resolve(g, name, target, dim=2)
    g.loads.load_defs.clear()
    fem = g.mesh.queries.get_fem_data(dim=2)
    with pytest.raises(ValueError, match=r"Target \(3, 1\) has no mesh elem"):
        fem.elements.select((3, 1))


@pytest.mark.parametrize("n_parts", (0, 3))
def test_the_poles_of_a_sphere_are_not_a_gap(g, n_parts):
    """Gmsh never meshes these two curves, so the target is complete."""
    g.model.geometry.add_sphere(0, 0, 0, 1)
    curves = gmsh.model.getEntities(1)
    g.physical.add_curve([t for _, t in curves], name="Meridian")
    g.mesh.sizing.set_global_size(0.4)
    g.mesh.generation.generate(dim=3)
    arc, nodes = _gmsh_elements(curves), _element_nodes(curves)
    assert [bool(_gmsh_elements([dt])) for dt in curves] == [
        False, True, False]
    if n_parts:
        g.mesh.partitioning.partition(n_parts)
    for target in ({"pg": "Meridian"}, {"tag": curves}):
        got, _ = _resolve(g, "point.force", target)
        assert set(got) == nodes
        got, _ = _resolve(g, "line-tributary", target)
        assert set(got) == nodes
        assert sum(got.values())[2] == pytest.approx(-np.pi, rel=0.02)
        assert set(_resolve(g, "line-element", target)[1]) == arc
    fem = g.mesh.queries.get_fem_data(dim=None)
    assert set(fem.elements.select(curves).ids) == arc
    assert set(fem.nodes.select(curves).ids) == nodes


@pytest.mark.parametrize("name", (
    "point.force", "surface.force_resultant_center_mass",
    "displacements.point", "displacements.surface"))
def test_a_target_without_nodes_refuses(g, name):
    _mesh(g, _embedded)
    g.mesh_selection.add(0, [], name="Empty")
    with pytest.raises(ValueError, match="^Target 'Empty' has no mesh nodes"):
        _resolve(g, name, {"target": "Empty"})
    with pytest.raises(ValueError, match="Volume 99 is not in the model"):
        _resolve(g, name, {"tag": [(3, 1), (3, 99)]})


def test_the_entities_are_listed_once_per_resolve(g, monkeypatch):
    """Whatever the number of loads.  Nothing is kept for the next one."""
    named = _mesh(g, _embedded)
    g.mesh.partitioning.partition(2)
    walks = []
    read = TargetMesh._read_model
    monkeypatch.setattr(TargetMesh, "_read_model",
                        lambda self: walks.append(1) or read(self))

    def count(n):
        for _ in range(n):
            g.loads.point.force(pg="V", force=(1., 0., 0.))
            g.loads.surface.pressure(pg="Base", magnitude=1.)
            g.loads.gravity("lo", g=G, density=1.)
            g.displacements.point(tag=named["Base"])
        walks.clear()
        g.mesh.queries.get_fem_data(dim=3)
        return len(walks)

    assert count(1) == count(5)
    assert g.loads._target_mesh is None
    g.loads.gravity(pg="Nothing", density=1.)
    with pytest.raises(KeyError):
        g.mesh.queries.get_fem_data(dim=3)
    assert g.loads._target_mesh is None


# ---------------------------------------------------------------------
# A part whose tags a fragment or a fuse replaced
# ---------------------------------------------------------------------

#: name -> (the two parts, the one whose sides are replaced, its size)
FRAGMENTED: dict = {
    "stacked": (((0, 0, 0, 1, 1, 1), (0, 0, 1, 1, 1, 1)), "b", 1),
    "smaller-on-larger": (((0, 0, 0, 2, 2, 1), (.5, .5, 1, 1, 1, 1)), "a", 4),
    "plates": (((0, 0, 0, 1, 1), (1, 0, 0, 1, 1)), "b", 1),
}


def _fragmented(g, model, **how):
    """The model, meshed, and the dimension of its parts."""
    boxes = FRAGMENTED[model][0]
    dim = 3 if len(boxes[0]) == 6 else 2
    for name, box in zip("ab", boxes):
        with g.parts.part(name):
            if dim == 3:
                g.model.geometry.add_box(*box)
            else:
                g.model.geometry.add_rectangle(*box)
    g.parts.fragment_all(**how)
    g.mesh.sizing.set_global_size(0.4)
    g.mesh.generation.generate(dim=dim)
    return dim


def _lost(g, part):
    """The tags of the part that are not in the model."""
    return [(d, t) for d, ts in g.parts.get(part).entities.items()
            for t in ts if (d, t) not in gmsh.model.getEntities()]


@pytest.mark.parametrize("model", FRAGMENTED)
@pytest.mark.parametrize(
    "partition", (None, _metis(1), _metis(2), _metis(6), _scattered(3)),
    ids=("plain", "1", "2", "6", "scattered"))
def test_a_body_load_on_a_fragmented_part(g, model, partition):
    """The part has its volumes, and no tag that is not in the model: a
    partition entity with such a tag would not be its own."""
    dim = _fragmented(g, model)
    _, part, size = FRAGMENTED[model]
    assert not _lost(g, "a") + _lost(g, "b")
    own = {p: [(d, t) for d, ts in g.parts.get(p).entities.items()
               for t in ts] for p in "ab"}
    elements = {p: _gmsh_elements(dts) for p, dts in own.items()}
    body = _gmsh_elements([dt for dt in own[part] if dt[0] == dim])
    names = [f"{verb}-{form}" for verb in ("gravity", "volume")
             for form in ("tributary", "consistent", "element")]
    want = [_resolve(g, name, {"target": part}, dim) for name in names]
    for name, (nodes, loaded) in zip(names, want):
        if name.endswith("element"):
            assert set(loaded) == body
        else:
            np.testing.assert_allclose(
                sum(nodes.values())[:3], (0, 0, -size), atol=1e-9)
    if partition:
        partition(g)
    for name, (nodes, loaded) in zip(names, want):
        got, got_loaded = _resolve(g, name, {"target": part}, dim)
        assert set(got) == set(nodes)
        for n in nodes:
            np.testing.assert_allclose(got[n], nodes[n], atol=1e-12)
        assert got_loaded == loaded
    g.loads.load_defs.clear()
    fem = g.mesh.queries.get_fem_data(dim=None)
    assert {p: set(fem.elements.select(p).ids) for p in "ab"} == elements


@pytest.mark.parametrize(
    "partition", (None, _metis(1), _metis(2), _metis(6), _scattered(3)),
    ids=("plain", "1", "2", "6", "scattered"))
def test_a_part_loads_all_its_faces_and_curves(g, partition):
    """The joint of two unit cubes is one face, with the tag that it has in
    the lower one.  The upper cube still has six faces of area 1 and twelve
    edges of length 1."""
    _fragmented(g, "stacked", dim=3)
    part = g.parts.get("b").entities
    assert not _lost(g, "b")
    elements = {d: _gmsh_elements([(d, t) for t in part[d]]) for d in (1, 2)}
    if partition:
        partition(g)
    for name, total in (("surface.traction-tributary", 6),
                        ("line-consistent", 12), ("gravity-tributary", 1)):
        nodes, _ = _resolve(g, name, {"target": "b"})
        np.testing.assert_allclose(
            sum(nodes.values())[:3], (0, 0, -total), atol=1e-9)
    for name, dim in (("surface.traction-element", 2),
                      ("line-varying-element", 1)):
        assert set(_resolve(g, name, {"target": "b"})[1]) == elements[dim]


_LOWER, _UPPER = (0, 0, 0, 1, 1, 1), (0, 0, 1, 1, 1, 1)
#: name -> (the entity that the part had, the partitions that give its tag to
#: an entity of their own).  That one is a piece of the face, or of the curve,
#: that replaced the lost one.  It is inside its bounding box.
REPLACED: dict = {
    "side-fuse": ((2, 7), (3, 6)),
    "post-fuse": ((1, 13), (2, 3, 6)),
}


@pytest.mark.parametrize("n_parts", (0, 1, 2, 6, 16))
@pytest.mark.parametrize("how", ("fragment_all", "fragment"))
@pytest.mark.parametrize("had", ((2, 11), (1, 17), (2, 12), (1, 24)), ids=(
    "joint", "edge-of-joint", "roof", "edge-of-roof"))
def test_a_part_of_a_face_or_a_curve_follows_it(g, had, how, n_parts):
    """The part is a face or an edge of the upper cube.  At the joint the
    fragment leaves only the one of the lower cube, with another tag."""
    for i, box in enumerate((_LOWER, _UPPER), 1):
        g.model.geometry.add_box(*box)
        g.parts.register(f"solid{i}", [(3, i)])
    g.parts.register("it", [had])
    place = gmsh.model.occ.getBoundingBox(*had)
    if how == "fragment_all":
        g.parts.fragment_all(dim=3)
    else:
        g.model.boolean.fragment([1], [2], dim=3)
    assert (had in gmsh.model.getEntities()) is (place[5] > 1.5)
    now, = ((d, t) for d, ts in g.parts.get("it").entities.items() for t in ts)
    np.testing.assert_allclose(
        gmsh.model.occ.getBoundingBox(*now), place, atol=1e-6)
    g.mesh.sizing.set_global_size(0.4)
    g.mesh.generation.generate(dim=3)
    want = _gmsh_elements([now])
    if n_parts:
        g.mesh.partitioning.partition(n_parts)
    verb = {1: "line", 2: "surface.traction"}[had[0]]
    nodes, _ = _resolve(g, f"{verb}-tributary", {"target": "it"})
    np.testing.assert_allclose(sum(nodes.values())[:3], (0, 0, -1), atol=1e-9)
    assert set(_resolve(g, f"{verb}-element", {"target": "it"})[1]) == want
    g.loads.load_defs.clear()
    fem = g.mesh.queries.get_fem_data(dim=None)
    assert set(fem.elements.select("it").ids) == want


@pytest.mark.parametrize("model, n_parts", [
    (name, n) for name, row in REPLACED.items() for n in (0, *row[1])])
def test_a_part_of_a_fused_face_or_curve_refuses(g, model, n_parts):
    """The part is the face itself, not a solid with that face.  Its load
    went to another face, and ``select`` gave the elements of that one."""
    lost, _ = REPLACED[model]
    for i, box in enumerate((_UPPER, _LOWER), 1):
        g.model.geometry.add_box(*box)
        g.parts.register(f"solid{i}", [(3, i)])
    g.parts.register("it", [lost])
    g.model.boolean.fuse([1], [2], dim=3)
    assert lost not in gmsh.model.getEntities()
    g.mesh.sizing.set_global_size(0.4)
    g.mesh.generation.generate(dim=3)
    if n_parts:
        g.mesh.partitioning.partition(n_parts)
        assert lost in gmsh.model.getEntities()
        text = {1: "Curves", 2: "Surfaces"}[lost[0]] + (
            rf" \[{lost[1]}\] come from partition\(\)")
    else:
        text = {1: "Curve", 2: "Surface"}[lost[0]] + (
            f" {lost[1]} is not in the model")
    for name in {1: ("line-tributary", "line-consistent", "line-element",
                     "line-varying-element"),
                 2: ("surface.traction-tributary", "surface.pressure-element",
                     "surface.shear-consistent",
                     "displacements.surface-normal")}[lost[0]]:
        with pytest.raises(ValueError, match=f"^Target 'it': {text}"):
            _resolve(g, name, {"target": "it"})
    g.loads.load_defs.clear()
    g.displacements.disp_defs.clear()
    fem = g.mesh.queries.get_fem_data(dim=None)
    with pytest.raises(KeyError):
        fem.elements.select("it")


@pytest.mark.parametrize("n_parts", (0, 1, 2, 6))
def test_a_part_of_the_faces_of_a_solid_keeps_all_six(g, n_parts):
    """One of them is the joint, which has the tag of the lower cube now."""
    for i, box in enumerate((_LOWER, _UPPER), 1):
        g.model.geometry.add_box(*box)
        g.parts.register(f"solid{i}", [(3, i)])
    g.parts.register("skin", gmsh.model.getBoundary([(3, 2)], oriented=False))
    g.parts.fragment_all(dim=3)
    faces = [(2, t) for t in g.parts.get("skin").entities[2]]
    assert sorted(faces) == sorted(gmsh.model.getBoundary(
        [(3, t) for t in g.parts.get("solid2").entities[3]], oriented=False))
    g.mesh.sizing.set_global_size(0.4)
    g.mesh.generation.generate(dim=3)
    want = _gmsh_elements(faces)
    if n_parts:
        g.mesh.partitioning.partition(n_parts)
    fem = g.mesh.queries.get_fem_data(dim=None)
    assert set(fem.elements.select("skin").ids) == want
    nodes, _ = _resolve(g, "surface.traction-tributary", {"target": "skin"})
    np.testing.assert_allclose(sum(nodes.values())[:3], (0, 0, -6), atol=1e-9)


def _by_height(g):
    """What is at or under z = 1 goes to partition 1, the rest to 2."""
    read = gmsh.model.mesh
    tags = [int(t) for block in read.getElements()[1] for t in block]
    height = {int(n): z for n, z in zip(
        read.getNodes()[0], read.getNodes()[1].reshape(-1, 3)[:, 2])}
    g.mesh.partitioning.partition_explicit(2, tags, [
        1 if max(height[int(n)] for n in read.getElement(t)[1]) < 1 + 1e-6
        else 2 for t in tags])


@pytest.mark.parametrize("how", ("fragment_all", "fragment"))
@pytest.mark.parametrize(
    "partition", (None, _metis(1), _metis(2), _by_height),
    ids=("plain", "1", "2", "by-height"))
def test_a_part_of_two_faces_loads_both(g, how, partition):
    """A side of the lower cube keeps its tag, and the bottom of the upper one
    is the top of the lower one now."""
    side, bottom = (2, 1), (2, 11)
    for i, box in enumerate((_LOWER, _UPPER), 1):
        g.model.geometry.add_box(*box)
        g.parts.register(f"solid{i}", [(3, i)])
    g.parts.register("it", [side, bottom])
    if how == "fragment_all":
        g.parts.fragment_all(dim=3)
    else:
        g.model.boolean.fragment([1], [2], dim=3)
    assert bottom not in gmsh.model.getEntities()
    faces = [(2, t) for t in g.parts.get("it").entities[2]]
    assert sorted(gmsh.model.occ.getCenterOfMass(*f)[2] for f in faces) \
        == pytest.approx([.5, 1])
    g.mesh.sizing.set_global_size(0.4)
    g.mesh.generation.generate(dim=3)
    want = _gmsh_elements(faces)
    if partition:
        partition(g)
    nodes, _ = _resolve(g, "surface.traction-tributary", {"target": "it"})
    np.testing.assert_allclose(sum(nodes.values())[:3], (0, 0, -2), atol=1e-9)
    assert set(_resolve(
        g, "surface.traction-element", {"target": "it"})[1]) == want
    g.loads.load_defs.clear()
    fem = g.mesh.queries.get_fem_data(dim=None)
    assert set(fem.elements.select("it").ids) == want


@pytest.mark.parametrize("partition", (None, _metis(2)), ids=("plain", "2"))
def test_a_part_of_a_plane_model_loads_its_four_edges(g, partition):
    """``fragment_all(dim=2)`` replaces the joint edge of "b"."""
    _fragmented(g, "plates", dim=2)
    edges = _gmsh_elements([(1, t) for t in g.parts.get("b").entities[1]])
    if partition:
        partition(g)
    nodes, _ = _resolve(g, "line-tributary", {"target": "b"}, dim=2)
    np.testing.assert_allclose(sum(nodes.values())[:3], (0, 0, -4), atol=1e-9)
    assert set(_resolve(
        g, "line-element", {"target": "b"}, dim=2)[1]) == edges


@pytest.mark.parametrize(
    "partition", (None, _metis(2), _metis(6)), ids=("plain", "2", "6"))
@pytest.mark.parametrize("how", ("fragment_all", "dim", "fragment"))
@pytest.mark.parametrize("model", FRAGMENTED)
def test_a_part_loads_the_same_as_a_group_of_its_boundary(
        g, model, how, partition):
    """The group is made after the fragment, from the solids of the part."""
    boxes = FRAGMENTED[model][0]
    dim = 3 if len(boxes[0]) == 6 else 2
    for name, box in zip("ab", boxes):
        with g.parts.part(name):
            if dim == 3:
                g.model.geometry.add_box(*box)
            else:
                g.model.geometry.add_rectangle(*box)
    if how == "fragment":
        g.model.boolean.fragment([1], [2], dim=dim)
    else:
        g.parts.fragment_all(**({"dim": dim} if how == "dim" else {}))

    def boundary(part):
        return [t for _, t in g.model.queries.boundary(
            [(dim, t) for t in g.parts.get(part).entities[dim]])]

    for part in "ab":
        g.physical.add(dim - 1, boundary(part), name=f"unmeshed_{part}")
    g.mesh.sizing.set_global_size(0.4)
    g.mesh.generation.generate(dim=dim)
    if partition:
        partition(g)
    verb = {3: "surface.traction-tributary", 2: "line-tributary"}[dim]
    for part, box in zip("ab", boxes):
        x, y, *z = box[3:]
        size = 2 * (x*y + y*z[0] + x*z[0]) if z else 2 * (x + y)
        g.labels.add(dim - 1, boundary(part), name=f"meshed_{part}")
        for target in ({"pg": f"unmeshed_{part}"}, {"label": f"meshed_{part}"},
                       {"target": part}):
            nodes, _ = _resolve(g, verb, target, dim)
            np.testing.assert_allclose(
                sum(nodes.values())[:3], (0, 0, -size), atol=1e-9)


def test_a_part_registered_on_a_partitioned_mesh_that_is_moved(g):
    """Its box no longer fits, so its load refuses.  Registered again it
    works, and so does the group."""
    g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
    g.physical.add_surface(
        [t for _, t in gmsh.model.getEntities(2)], name="F")
    g.mesh.sizing.set_global_size(0.4)
    g.mesh.generation.generate(dim=3)
    g.mesh.partitioning.partition(2)
    g.parts.register("late", pg="F")

    def total(**target):
        nodes, _ = _resolve(g, "surface.traction-tributary", target)
        return sum(nodes.values())[:3]

    np.testing.assert_allclose(total(target="late"), (0, 0, -6), atol=1e-9)
    g.mesh.editing.affine_transform([1, 0, 0, 2, 0, 1, 0, 3, 0, 0, 1, 4])
    with pytest.raises(ValueError, match=(
            "^Target 'late': Surfaces .* a change of the mesh, after the "
            "part was registered")):
        total(target="late")
    np.testing.assert_allclose(total(pg="F"), (0, 0, -6), atol=1e-9)
    g.parts.delete("late")
    g.parts.register("late", pg="F")
    np.testing.assert_allclose(total(target="late"), (0, 0, -6), atol=1e-9)


@pytest.mark.parametrize("n_parts", (1, 2))
@pytest.mark.parametrize("dim, verb", (
    (3, "gravity"), (2, "surface.traction"), (1, "line")))
def test_a_part_registered_on_a_mesh_that_is_unpartitioned(
        g, dim, verb, n_parts):
    """The partition entities it holds are gone.  Its load refuses and says
    what to do.  Main gave the right load."""
    g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
    g.physical.add(dim, [t for _, t in gmsh.model.getEntities(dim)], name="G")
    g.mesh.sizing.set_global_size(0.4)
    g.mesh.generation.generate(dim=3)
    elements = _gmsh_elements(gmsh.model.getEntities(dim))
    g.mesh.partitioning.partition(n_parts)
    g.parts.register("late", pg="G")
    g.mesh.partitioning.unpartition()
    noun = {1: "Curve", 2: "Surface", 3: "Volume"}[dim]
    with pytest.raises(ValueError, match=(
            rf"^Target 'late': {noun} \d+ is not in the model\. The part "
            r"still names it\..*unpartition\(\).*physical group")):
        _resolve(g, f"{verb}-tributary", {"target": "late"})
    total = (0, 0, -{3: 1, 2: 6, 1: 12}[dim])

    def check(**target):
        nodes, _ = _resolve(g, f"{verb}-tributary", target)
        np.testing.assert_allclose(sum(nodes.values())[:3], total, atol=1e-9)

    check(pg="G")
    held = g.parts.get("late")
    g.parts.delete("late")
    g.parts.register("late", pg="G")
    check(target="late")
    # select() takes what is left, also of the part as it was
    g.parts._instances["late"] = held
    g.loads.load_defs.clear()
    fem = g.mesh.queries.get_fem_data(dim=None)
    assert set(fem.elements.select("late").ids) == elements


def test_a_raw_tag_that_is_not_in_the_model_says_nothing_of_a_part(g):
    _mesh(g, _hexahedra)
    with pytest.raises(ValueError, match=r"Surface 99 is not in the model\.$"):
        _resolve(g, "surface.traction-tributary", {"tag": [(2, 99)]})


def test_a_part_registered_between_two_partitions_refuses(g):
    """Its tags are now those of other entities.  The group follows."""
    g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
    top = _face(2, 1)
    g.physical.add_surface([top], name="F")
    g.mesh.sizing.set_global_size(0.4)
    g.mesh.generation.generate(dim=3)
    elements = _gmsh_elements([(2, top)])
    g.mesh.partitioning.partition(2)
    g.parts.register("late", pg="F")
    g.mesh.partitioning.partition(3)
    with pytest.raises(ValueError, match=(
            r"^Target 'late': Surfaces .* come from partition\(\).*"
            r"second partition\(\).* after the part was registered")):
        _resolve(g, "surface.traction-element", {"target": "late"})
    assert set(_resolve(
        g, "surface.traction-element", {"pg": "F"})[1]) == elements


def test_a_part_registered_after_partition(g):
    """Its group holds the faces and all the partition entities of them."""
    elements = _gmsh_elements(_mesh(g, _hexahedra)["F"])
    want, _ = _resolve(g, "surface.traction-tributary", {"pg": "F"})
    g.mesh.partitioning.partition(3)
    g.parts.delete("lo")
    g.parts.register("late", pg="F")
    got, _ = _resolve(g, "surface.traction-tributary", {"target": "late"})
    assert set(got) == set(want)
    for n in want:
        np.testing.assert_allclose(got[n], want[n], atol=1e-12)
    g.loads.load_defs.clear()
    fem = g.mesh.queries.get_fem_data(dim=None)
    assert set(fem.elements.select("late").ids) == elements


@pytest.mark.parametrize(
    "partition", (_metis(1), _metis(2), _metis(6), _scattered(3)),
    ids=("1", "2", "6", "scattered"))
@pytest.mark.parametrize("dim, verb", (
    (3, "gravity"), (2, "surface.traction"), (1, "line")))
def test_a_part_of_partition_entities(g, partition, dim, verb):
    """Registered as such, one part for each set of partitions.  They are not
    the volume, the faces or the curves that the entities were cut from."""
    whole = _mesh(g, _embedded)[{3: "V", 2: "F", 1: "C"}[dim]]
    partition(g)
    pieces: dict = {}
    for d, t in gmsh.model.getEntities(dim):
        if gmsh.model.getParent(d, t) in whole:
            of = "-".join(map(str, sorted(gmsh.model.getPartitions(d, t))))
            pieces.setdefault(f"on{of}", []).append((d, t))
    assert pieces
    g.parts.delete("lo")
    for name, dts in pieces.items():
        g.parts.register(name, dts)
    total = np.zeros(3)
    for name, dts in pieces.items():
        target = {"target": name}
        assert set(_resolve(g, f"{verb}-element", target)[1]) == \
            _gmsh_elements(dts)
        total += sum(_resolve(
            g, f"{verb}-tributary", target)[0].values())[:3]
    np.testing.assert_allclose(
        total, (0, 0, -{3: 1, 2: 6, 1: 12}[dim]), atol=1e-9)
    g.loads.load_defs.clear()
    fem = g.mesh.queries.get_fem_data(dim=None)
    for name, dts in pieces.items():
        assert set(fem.elements.select(name).ids) == _gmsh_elements(dts)


def test_a_part_adopted_from_a_partitioned_model(g):
    """It holds all entities, the cuts between partitions too.  They are not
    faces of the model."""
    named = _mesh(g, _embedded)
    want = _gmsh_elements(gmsh.model.getEntities())
    faces = _gmsh_elements(named["F"])
    g.mesh.partitioning.partition(2)
    g.parts.delete("lo")
    g.parts.from_model("all")
    assert _gmsh_elements([
        (2, t) for t in g.parts.get("all").entities[2]]) > faces
    assert set(_resolve(g, "surface.traction-element",
                        {"target": "all"})[1]) == faces
    g.loads.load_defs.clear()
    fem = g.mesh.queries.get_fem_data(dim=None)
    assert set(fem.elements.select("all").ids) == want


def test_a_mesh_whose_duplicate_nodes_were_merged(g):
    """Gmsh no longer lists the merged nodes on the second block: main found
    none of the 16 on the joint, and 12 on the top."""
    add = g.model.geometry.add_box
    add(0, 0, 0, 1, 1, 1)
    add(1, 0, 0, 1, 1, 1)
    for _, t in gmsh.model.getEntities(1):
        gmsh.model.mesh.setTransfiniteCurve(t, 4)
    for _, t in gmsh.model.getEntities(2):
        gmsh.model.mesh.setTransfiniteSurface(t)
        gmsh.model.mesh.setRecombine(2, t)
    for _, t in gmsh.model.getEntities(3):
        gmsh.model.mesh.setTransfiniteVolume(t)
    joint, top = _face(0, 1, volume=2), _face(2, 1, volume=2)
    g.mesh.generation.generate(dim=3)
    g.mesh.editing.remove_duplicate_nodes()
    for dts, count in (([(2, joint)], 16), ([(2, top)], 16), ([(3, 2)], 64)):
        for name in ("point.force", "displacements.point", "constraints.bc"):
            nodes, _ = _resolve(g, name, {"tag": dts})
            assert set(nodes) == _element_nodes(dts)
            assert len(nodes) == count
