"""A part gives the nodes of its own entities (#3540).

``build_node_map`` gave every node in the bounding box of the part: nodes of
other parts on a joint, in the corner of an L, around a post.  A verb on the
part then held, loaded or tied them, and ``tie`` tied nodes to themselves.  The
oracle is the connectivity of the elements inside the shape as it was drawn,
or the same verb on a physical group.
"""
from __future__ import annotations

import warnings

import gmsh
import numpy as np
import pytest

from apeGmsh import apeGmsh
from apeGmsh.assembly import Assembly
from apeGmsh.core._target_mesh import TargetWithoutElementsWarning
from apeGmsh.mesh.FEMData import FEMData
from apeGmsh.opensees import apeSees
from tests.test_target_nodes_constraints import (
    _bound, _cracked_plate, _cracked_solid, _flat, _hexahedra, _merged_plates,
    _merged_solids, _metis, _own_nodes, _scattered, _slaves_and_warnings)

PARTITIONS = pytest.mark.parametrize(
    "partition", (None, _metis(1), _metis(2), _metis(6), _scattered(3)),
    ids=("plain", "1", "2", "6", "scattered"))
pytestmark = pytest.mark.filterwarnings(
    "error::apeGmsh.core._target_mesh.TargetWithoutElementsWarning")


def _maps(g):
    tags, xyz, _ = gmsh.model.mesh.getNodes()
    nodes = g.parts.build_node_map(tags, xyz.reshape(-1, 3))
    return nodes, g.parts.build_face_map(nodes)


def _inside(*shapes):
    """The nodes of the elements that lie in one of *shapes*, ``(dim, box)``,
    read from the elements of the model."""
    tags, xyz, _ = gmsh.model.mesh.getNodes()
    at = dict(zip(tags.tolist(), xyz.reshape(-1, 3)))
    out = set()
    for dim, box in shapes:
        for e in gmsh.model.getEntities(dim):
            for ty, conn in zip(*gmsh.model.mesh.getElements(*e)[::2]):
                npe = gmsh.model.mesh.getElementProperties(ty)[3]
                for row in conn.reshape(-1, npe).tolist():
                    p = np.array([at[n] for n in row])
                    if ((p >= np.array(box[:3]) - 1e-6).all()
                            and (p <= np.array(box[3:]) + 1e-6).all()):
                        out |= set(row)
    return out


def _mesh(g, size=.35, dim=3):
    g.mesh.sizing.set_global_size(size)
    g.mesh.generation.generate(dim=dim)


# ---------------------------------------------------------------------
# The nodes of a part
# ---------------------------------------------------------------------

def _stack(g):
    with g.parts.part("lo"):
        g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
    with g.parts.part("up"):
        g.model.geometry.add_box(0, 0, 1, 1, 1, 1)
    return {"lo": [(3, (0, 0, 0, 1, 1, 1))], "up": [(3, (0, 0, 1, 1, 1, 2))]}


def _ell(g):
    """An L-shaped part with a post in its corner."""
    add = g.model.geometry
    with g.parts.part("L"):
        g.model.boolean.fuse(add.add_box(0, 0, 0, 2, 1, .5),
                             add.add_box(0, 0, .5, .5, 1, 1.5))
    with g.parts.part("post"):
        add.add_box(1, .25, .5, .5, .5, 1)
    return {"L": [(3, (0, 0, 0, 2, 1, .5)), (3, (0, 0, 0, .5, 1, 2))],
            "post": [(3, (1, .25, .5, 1.5, .75, 1.5))]}


def _nested(g):
    """A frame, a shell, a point and a block, in or at one solid."""
    add = g.model.geometry
    with g.parts.part("solid"):
        add.add_box(0, 0, 0, 1, 1, 1)
    with g.parts.part("block"):
        add.add_box(.3, .3, .3, .3, .3, .3)
    with g.parts.part("frame"):
        a, b, c = (add.add_point(*p) for p in (
            (.1, .1, .1), (.1, .1, .9), (.9, .1, .9)))
        add.add_line(a, b), add.add_line(b, c)
    with g.parts.part("shell"):
        add.add_rectangle(-.5, 0, 1, 2, 1)
    with g.parts.part("mixed"):
        add.add_box(1, 0, 0, 1, 1, 1)
        add.add_line(add.add_point(.5, .5, 1), add.add_point(.5, .5, 2))
    return {"solid": [(3, (0, 0, 0, 1, 1, 1))],
            "block": [(3, (.3, .3, .3, .6, .6, .6))],
            "frame": [(1, (.1, .1, .1, .1, .1, .9)),
                      (1, (.1, .1, .9, .9, .1, .9))],
            "shell": [(2, (-.5, 0, 1, 1.5, 1, 1))],
            "mixed": [(3, (1, 0, 0, 2, 1, 1)), (1, (.5, .5, 1, .5, .5, 2))]}


MODELS = pytest.mark.parametrize("build", (_stack, _ell, _nested),
                                 ids=("stack", "ell", "nested"))


@PARTITIONS
@pytest.mark.parametrize("join", ("none", "all", "all dim 3", "conformal"))
@MODELS
def test_a_part_gives_the_nodes_of_its_own_elements(g, build, join, partition):
    """Also after a boolean gave its points, edges and faces new tags."""
    shapes = build(g)
    if join == "none" and build is _nested:
        pytest.skip("the oracle cannot tell two shapes in one place apart")
    if join == "all":
        g.parts.fragment_all()
    elif join == "all dim 3":
        g.parts.fragment_all(dim=3)
    elif join == "conformal":
        g.model.queries.make_conformal(dims=[3])
    if join in ("all dim 3", "conformal") and build is _nested:
        # curves and surfaces stay apart from the solids, in the same place
        shapes = {k: shapes[k] for k in ("solid", "block")}
    _mesh(g)
    if join == "none":
        want = {k: _own_nodes([(3, t) for t in g.parts.get(k).entities[3]])
                for k in shapes}
    else:
        want = {k: _inside(*v) for k, v in shapes.items()}
    if partition:
        partition(g)
    nodes, faces = _maps(g)
    for name, own in want.items():
        assert nodes[name] == own and own, name
        assert set(faces[name].ravel().tolist()) <= own, name


def test_joined_parts_share_the_nodes_of_the_joint(g):
    _stack(g)
    g.parts.fragment_all()
    _mesh(g)
    face, = (dt for dt in gmsh.model.getEntities(2)
             if abs(gmsh.model.occ.getCenterOfMass(*dt)[2] - 1) < 1e-6)
    nodes, faces = _maps(g)
    joint = _own_nodes([face])
    assert nodes["lo"] & nodes["up"] == joint
    want = {tuple(sorted(row)) for row in gmsh.model.mesh.getElements(
        *face)[2][0].reshape(-1, 3).tolist()}
    for name in ("lo", "up"):
        rows = {tuple(sorted(row)) for row in faces[name].tolist()}
        assert want <= rows and len(rows) == len(faces[name])


def test_a_face_map_has_the_surface_of_the_part_only(g):
    _stack(g)
    _mesh(g)
    _, faces = _maps(g)
    for name in ("lo", "up"):
        solid = (3, g.parts.get(name).entities[3][0])
        own = gmsh.model.getBoundary([solid], oriented=False)
        want = sum(len(gmsh.model.mesh.getElements(*dt)[1][0]) for dt in own)
        assert len(faces[name]) == want
        assert set(faces[name].ravel().tolist()) == _own_nodes(own)


@pytest.mark.parametrize("n_parts", (0, 2))
def test_a_move_after_the_registration(g, n_parts):
    """A move gives new tags to all that bounds the shape."""
    _stack(g)
    g.parts.get("up").edit.translate(0, 0, .5)
    g.parts.get("up").edit.translate(0, 0, -.5)
    _mesh(g)
    want = {k: _own_nodes([(3, t) for t in g.parts.get(k).entities[3]])
            for k in ("lo", "up")}
    if n_parts:
        g.mesh.partitioning.partition(n_parts)
    assert dict(_maps(g)[0]) == want


@pytest.mark.parametrize("n_parts", (0, 2))
def test_a_part_that_is_one_point(g, n_parts):
    with g.parts.part("solid"):
        g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
    with g.parts.part("ref"):
        point = g.model.geometry.add_point(0, 0, 0)
    _mesh(g)
    want = {int(n) for n in gmsh.model.mesh.getNodes(0, point)[0]}
    if n_parts:
        g.mesh.partitioning.partition(n_parts)
    nodes, faces = _maps(g)
    # the corner of the solid is there too, in a node of its own
    assert nodes["ref"] == want and len(want) == 1
    assert not nodes["solid"] & want and not len(faces["ref"])


def test_two_instances_of_an_imported_solid(g, tmp_path):
    path = tmp_path / "ell.step"
    with apeGmsh(model_name="part", verbose=False) as source:
        add = source.model.geometry
        source.model.boolean.fuse(add.add_box(0, 0, 0, 2, 1, .5),
                                  add.add_box(0, 0, .5, .5, 1, 1.5))
        gmsh.model.occ.synchronize()
        gmsh.write(str(path))
    a = g.parts.import_step(path, label="a")
    b = g.parts.import_step(path, label="b", translate=(1, 0, 1))
    assert a.label == "a" and b.label == "b"
    _mesh(g)
    nodes, _ = _maps(g)
    for name in ("a", "b"):
        own = _own_nodes([(3, t) for t in g.parts.get(name).entities[3]])
        assert nodes[name] == own and own
    assert not nodes["a"] & nodes["b"]


def test_parts_apart_keep_their_records_and_the_order(g):
    """As the box gave them: a set filled in the order of the node tags."""
    add = g.model.geometry
    with g.parts.part("a"):
        add.add_box(0, 0, 0, 1, 1, 1)
    with g.parts.part("b"):
        add.add_box(3, 0, 0, 1, 1, 1)
    _mesh(g)
    tags, xyz, _ = gmsh.model.mesh.getNodes()
    xyz = xyz.reshape(-1, 3)
    nodes, _ = _maps(g)
    for name, x0 in (("a", 0), ("b", 3)):
        box = (xyz[:, 0] >= x0 - 1e-6) & (xyz[:, 0] <= x0 + 1 + 1e-6)
        assert list(nodes[name]) == list({int(t) for t in tags[box]})


# ---------------------------------------------------------------------
# A part without elements
# ---------------------------------------------------------------------

def _half_meshed(g):
    """``shell`` has a second surface that is not meshed."""
    add = g.model.geometry
    with g.parts.part("solid"):
        add.add_box(0, 0, 0, 1, 1, 1)
    with g.parts.part("shell"):
        add.add_rectangle(0, 0, 0, 1, 1)
        other = add.add_rectangle(4, 0, 0, 1, 1)
    _mesh(g)
    gmsh.model.mesh.clear([(2, int(other))])
    return int(other)


def test_an_unmeshed_part_warns_when_it_is_used(g):
    other = _half_meshed(g)
    g.constraints.bc("solid")
    fem = g.mesh.queries.get_fem_data()     # the module's filter: no warning
    solid = _bound(fem)[0]
    g.constraints.bc("shell")
    with pytest.warns(TargetWithoutElementsWarning, match=f"Surface {other}"):
        fem = g.mesh.queries.get_fem_data()
    shell = _bound(fem)[0] - solid
    # not the nodes of the solid, which lies in the box of the shell
    assert shell and shell == {int(n) for t in g.parts.get("shell").entities[2]
                               for n in gmsh.model.mesh.getNodes(
                                   2, t, includeBoundary=True)[0]}


def test_an_unmeshed_part_of_a_partitioned_mesh_raises_when_it_is_used(g):
    other = _half_meshed(g)
    g.mesh.partitioning.partition(2)
    g.constraints.bc("solid")
    fem = g.mesh.queries.get_fem_data()
    with pytest.raises(ValueError, match=f"Surface {other}"):
        fem.nodes.select("shell")
    assert "shell" not in dict(_maps(g)[0])


@pytest.mark.parametrize("verb", (
    lambda c: c.bc("shell"), lambda c: c.tie("shell", "solid", tolerance=.01),
    lambda c: c.tie("solid", "shell", tolerance=.01),
    lambda c: c.equal_dof("solid", "shell")),
    ids=("bc", "tie master", "tie slave", "equal_dof"))
def test_a_verb_on_that_part_raises(g, verb):
    other = _half_meshed(g)
    g.mesh.partitioning.partition(2)
    verb(g.constraints)
    with pytest.raises(ValueError, match=f"Surface {other}"):
        g.mesh.queries.get_fem_data()


def test_a_model_whose_only_part_has_no_elements_says_why(g):
    g.model.geometry.add_rectangle(0, 0, 0, 1, 1)
    with g.parts.part("a"):
        g.model.geometry.add_rectangle(4, 0, 0, 1, 1)
    _mesh(g, dim=2)
    gmsh.model.mesh.clear([(2, 2)])
    g.mesh.partitioning.partition(2)
    g.constraints.bc("a")
    with pytest.raises(ValueError, match="Surface 2"):
        g.mesh.queries.get_fem_data(dim=2)


@pytest.mark.parametrize("n_parts", (0, 1, 2, 6))
@pytest.mark.parametrize("verb", (
    lambda c: c.bc("roof"), lambda c: c.tie("lo", "roof", tolerance=2.)),
    ids=("bc", "tie"))
def test_a_part_of_a_face_that_a_boolean_replaced(g, verb, n_parts):
    """``fragment_all(dim=3)`` does not update a part that is a face, and
    ``partition()`` gives its tag to an entity somewhere else."""
    for i, name in enumerate(("lo", "up")):
        g.model.geometry.add_box(0, 0, i, 1, 1, 1)
        g.parts.register(name, [(3, i + 1)])
    g.parts.register("roof", [(2, 12)])
    g.parts.fragment_all(dim=3)
    assert (2, 12) not in gmsh.model.getEntities()
    _mesh(g, .4)
    roof = _inside((2, (0, 0, 2, 1, 1, 2)))
    if n_parts:
        g.mesh.partitioning.partition(n_parts)
        assert (2, 12) in gmsh.model.getEntities()
    assert _maps(g)[0]["roof"] == roof
    verb(g.constraints)
    g.mesh.queries.get_fem_data()


@pytest.mark.parametrize("n_parts", (0, 3, 6))
def test_a_part_of_a_face_that_is_gone_raises(g, n_parts):
    """``fuse()`` makes one face of two: the part has no face of its own."""
    g.model.geometry.add_box(0, 0, 1, 1, 1, 1)
    g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
    g.parts.register("side", [(2, 7)])
    g.model.boolean.fuse([1], [2], dim=3)
    _mesh(g, .4)
    if n_parts:
        g.mesh.partitioning.partition(n_parts)
        assert (2, 7) in gmsh.model.getEntities()
    g.constraints.bc("side")
    with pytest.raises(ValueError, match=(
            r"^Target 'side': Surfaces \[7\] come from partition" if n_parts
            else "Surface 7 is not in the model")):
        g.mesh.queries.get_fem_data()


# ---------------------------------------------------------------------
# A model that was changed after the registration, by an operation that does
# not tell the registry.  Gmsh gives the tags of what it replaced to others.
# ---------------------------------------------------------------------

def _box(x, y, z, dx=1, dy=1, dz=1):
    return 3, (x, y, z, x + dx, y + dy, z + dz)


def _apart(g):
    for name, x in (("left", 0), ("right", 5)):
        with g.parts.part(name):
            g.model.geometry.add_box(x, 0, 0, 1, 1, 1)
    return {"left": [_box(0, 0, 0)], "right": [_box(5, 0, 0)]}


def _columns(g):
    add = g.model.geometry
    for name, x in (("c1", 0), ("c2", 5)):
        with g.parts.part(name):
            add.add_line(add.add_point(x, 0, 0), add.add_point(x, 0, 2))
    return {"c1": [(1, (0, 0, 0, 0, 0, 2))], "c2": [(1, (5, 0, 0, 5, 0, 2))]}


def _shells(g):
    for name, x in (("s1", 0), ("s2", 5)):
        with g.parts.part(name):
            g.model.geometry.add_rectangle(x, 0, 0, 1, 1)
    return {"s1": [(2, (0, 0, 0, 1, 1, 0))], "s2": [(2, (5, 0, 0, 6, 1, 0))]}


def _splines(g):
    """Gmsh gives their length to four digits only."""
    add = g.model.geometry
    out = {}
    for name, x in (("b1", 0), ("b2", 9)):
        with g.parts.part(name):
            add.add_bspline([add.add_point(x + p, q, r) for p, q, r in (
                (0, 0, 0), (1, 2, .5), (2, -1, 1), (3, 1, 2))])
        # its control points are points of the part too
        box = (x - 1, -9, -9, x + 4, 9, 9)
        out[name] = [(1, box), (0, box)]
    return out


def _notched(g):
    """A block in the notch of an L, too small to change the volume."""
    add = g.model.geometry
    with g.parts.part("L"):
        g.model.boolean.fuse(add.add_box(0, 0, 0, 2, 1, .5),
                             add.add_box(0, 0, .5, .5, 1, 1.5))
    with g.parts.part("speck"):
        add.add_box(1, .25, .6, .008, .008, .008)
    return {"L": [_box(0, 0, 0, 2, 1, .5), _box(0, 0, 0, .5, 1, 2)],
            "speck": [_box(1, .25, .6, .008, .008, .008)]}


def _crossed_twice(g):
    """remove_duplicates() gives the tag of "p2" to a half of "p1", which is
    as large as "p2"."""
    out = {}
    for i, (x, dx) in enumerate(((0, 2), (5, 1), (1, 2), (5.5, 1)), 1):
        with g.parts.part(f"p{i}"):
            g.model.geometry.add_box(x, 0, 0, dx, 1, 1)
        out[f"p{i}"] = [_box(x, 0, 0, dx)]
    return out


def _crossed(g):
    for name, x in (("a", 0), ("b", .5)):
        with g.parts.part(name):
            g.model.geometry.add_box(x, x, x, 1, 1, 1)
    return {"a": [_box(0, 0, 0)], "b": [_box(.5, .5, .5)]}


def _crossed_x(g):
    for name, x in (("a", 0), ("b", .5)):
        with g.parts.part(name):
            g.model.geometry.add_box(x, 0, 0, 1, 1, 1)
    return {"a": [_box(0, 0, 0)], "b": [_box(.5, 0, 0)]}


def _pier(g):
    """A solid with a separate shell above it, and a shell that crosses."""
    add = g.model.geometry
    with g.parts.part("pier"):
        add.add_box(0, 0, 0, 1, 1, 1)
        add.add_rectangle(0, 0, 2, 1, 1)
    with g.parts.part("fin"):
        add.add_rectangle(.5, 0, 2, 2, 1)
    return {"pier": [_box(0, 0, 0), (2, (0, 0, 2, 1, 1, 2))],
            "fin": [(2, (.5, 0, 2, 2.5, 1, 2))]}


def _instances(g):
    """Drawn in one place and moved apart, as with ``g.parts.add()``."""
    for i in range(3):
        with g.parts.part(f"i{i}"):
            g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
        g.parts.get(f"i{i}").edit.translate(3 * i, 0, 0)
    return {f"i{i}": [_box(3 * i, 0, 0)] for i in range(3)}


def _shrunk(g):
    _apart(g)
    return {"left": [_box(0, 0, 0, .5, .5, .5)], "right": [_box(5, 0, 0)]}


def _z_half(g, *target):
    g.model.geometry.slice(*target, axis="z", offset=.5)


def _plane(g):
    return g.model.geometry.add_axis_cutting_plane("z", offset=.5)


def _notch(g):
    """A cut out of the left box, which slice() had split."""
    hole = g.model.geometry.add_box(.4, .4, .8, .2, .2, 1)
    top = [t for _, t in gmsh.model.getEntities(3) if t != hole
           and gmsh.model.occ.getCenterOfMass(3, t)[2] > .5
           and gmsh.model.occ.getCenterOfMass(3, t)[0] < 2]
    g.model.boolean.cut(top, hole)


def _solids():
    return [t for _, t in gmsh.model.getEntities(3)]


def _then(verb, *tool):
    """remove_duplicates() leaves no trace, and then a boolean that tells."""
    def apply(g):
        g.model.queries.remove_duplicates()
        solids = _solids()
        getattr(g.model.boolean, verb)(
            solids, [g.model.geometry.add_box(*tool)], dim=3)
    return apply


def _upper_half_away(g):
    _z_half(g)
    g.model.queries.remove([t for t in _solids() if min(
        gmsh.model.occ.getCenterOfMass(3, t)[2], .6) > .5], recursive=True)
    g.model.geometry.remove_orphans()


CHANGES = {
    "slice": (_apart, _z_half),
    "slice one": (_apart, lambda g: _z_half(g, 1)),
    "slice twice": (_apart, lambda g: (
        _z_half(g), g.model.geometry.slice(axis="x", offset=.25))),
    "cut_by_plane": (_apart, lambda g: g.model.geometry.cut_by_plane(
        1, _plane(g))),
    "cut_by_surface": (_apart, lambda g: g.model.geometry.cut_by_surface(
        1, _plane(g))),
    "columns": (_columns, lambda g: g.model.geometry.slice(
        axis="z", offset=1.)),
    "shells": (_shells, lambda g: g.model.geometry.slice(
        axis="x", offset=.5)),
    "stack": (_stack, lambda g: g.model.geometry.slice(axis="x", offset=.5)),
    "ell": (_ell, lambda g: g.model.geometry.slice(axis="y", offset=.5)),
    "joined ell": (_ell, lambda g: (
        g.parts.fragment_all(), g.model.geometry.slice(axis="z", offset=1.))),
    "instances": (_instances, _z_half),
    "splines": (_splines, lambda g: g.model.geometry.slice(
        axis="z", offset=.9)),
    "speck": (_notched, lambda g: g.model.geometry.slice(
        axis="x", offset=.2)),
    "scale": (_shrunk, lambda g: g.model.transforms.scale(1, .5, .5, .5)),
    "slice, fragment_all": (_apart, lambda g: (
        _z_half(g), g.parts.fragment_all())),
    "slice, cut": (_apart, lambda g: (_z_half(g), _notch(g))),
    "remove_duplicates": (_crossed,
                          lambda g: g.model.queries.remove_duplicates()),
    "remove_duplicates twice": (
        _crossed_twice, lambda g: g.model.queries.remove_duplicates()),
    "remove_duplicates, fragment_all": (_crossed, lambda g: (
        g.model.queries.remove_duplicates(), g.parts.fragment_all())),
    "remove_duplicates, cut": (
        _crossed_x, _then("cut", .7, .4, .8, .2, .2, 1)),
    # nothing is left of the face between the pieces
    "remove_duplicates, cut the joint": (
        _crossed_x, _then("cut", .45, -1, -1, .1, 4, 4)),
    "remove_duplicates, intersect": (
        _crossed_x, _then("intersect", -1, .2, .2, 4, .5, .5)),
    "remove_duplicates, fragment": (
        _crossed_x, _then("fragment", .7, .4, .8, .2, .2, 1)),
    "remove_duplicates, fragment elsewhere": (
        _crossed_x, _then("fragment", 3, .4, .8, .2, .2, 1)),
    "slice, remove": (_apart, _upper_half_away),
    "make_conformal": (_pier, lambda g: g.model.queries.make_conformal()),
    "make_conformal, fragment": (_crossed, lambda g: (
        g.model.queries.make_conformal(), g.model.boolean.fragment(
            [t for _, t in gmsh.model.getEntities(3)],
            g.model.geometry.add_box(.2, .2, -.5, .2, .2, 1)))),
    "make_conformal, slice": (_pier, lambda g: (
        g.model.queries.make_conformal(), _z_half(g))),
}


@pytest.mark.parametrize("n_parts", (0, 1, 3))
@pytest.mark.parametrize("change", CHANGES)
def test_a_part_after_an_operation_that_does_not_tell(g, change, n_parts):
    build, apply = CHANGES[change]
    shapes = build(g)
    apply(g)
    _mesh(g, dim=max(d for v in shapes.values() for d, _ in v))
    want = {k: _inside(*v) for k, v in shapes.items()}
    if n_parts:
        g.mesh.partitioning.partition(n_parts)
    nodes, faces = _maps(g)
    for name, own in want.items():
        assert nodes[name] == own and own, name
        assert set(faces[name].ravel().tolist()) <= own, name


@pytest.mark.parametrize("verb", ("cut", "fragment"))
def test_a_part_inside_another_one_that_is_cut_after_that(g, verb):
    """remove_duplicates() makes the outer one hollow."""
    for name, x, a in (("outer", 0, 2), ("inner", .5, .5)):
        with g.parts.part(name):
            g.model.geometry.add_box(x, x, x, a, a, a)
    _then(verb, 5, 0, 0, 1, 1, 1)(g)
    _mesh(g, .5)
    nodes, _ = _maps(g)
    assert nodes["inner"] == _inside(_box(.5, .5, .5, .5, .5, .5))
    assert nodes["outer"] == _inside(_box(0, 0, 0, 2, 2, 2))


@pytest.mark.parametrize("times", (1, 2))
def test_one_boolean_for_each_part_after_remove_duplicates(g, times):
    """The first one gives the piece of both parts an entry in the model.
    That it is beside the other piece says that it is of the second part."""
    for name, size in (("in", (1, .5, .5)), ("out", (1, 1, 1))):
        with g.parts.part(name):
            g.model.geometry.add_box(0, 0, 0, *size)
    for _ in range(times):
        g.model.queries.remove_duplicates()
    small, large = sorted(_solids(), key=lambda t: gmsh.model.occ.getMass(3, t))
    for solid in (small, large):
        g.model.boolean.cut(
            [solid], [g.model.geometry.add_box(5, 0, 0, 1, 1, 1)], dim=3)
    _mesh(g, .25)
    nodes, _ = _maps(g)
    assert nodes["in"] == _inside(_box(0, 0, 0, 1, .5, .5))
    assert nodes["out"] == _inside(_box(0, 0, 0))


def test_a_part_that_loses_a_piece_by_its_edit_raises(g):
    """``edit`` moves one of the two pieces."""
    _crossed_x(g)
    g.model.queries.remove_duplicates()
    g.parts.get("a").edit.translate(0, 0, 3)
    with pytest.raises(ValueError, match="^Target 'a'"):
        g.parts._made_of(g.parts.get("a"))


@pytest.mark.parametrize("post", ((1, 1, 0, 1, 1, 1), (.7, .7, 0, 1, 1, 1)),
                         ids=("beside", "overlap"))
@pytest.mark.parametrize("verb", ("cut", "fragment"))
def test_a_post_in_the_corner_of_a_cut_part(g, verb, post):
    """What the boolean leaves of the post is in the box of the other part.
    It does not fit in that part, so it is no piece of it."""
    geo = g.model.geometry
    with g.parts.part("ell"):
        g.model.boolean.cut(geo.add_box(0, 0, 0, 2, 2, 1),
                            geo.add_box(1, 1, -1, 2, 2, 3), dim=3)
    with g.parts.part("post"):
        geo.add_box(*post)
    getattr(g.model.boolean, verb)(
        _solids(), geo.add_box(.2, .2, .8, .2, .2, 1), dim=3)
    made_of = g.parts._made_of(g.parts.get("ell"))
    assert sum(gmsh.model.occ.getMass(*e) for e in made_of) == pytest.approx(
        3 if verb == "fragment" else 3 - .2 ** 3)


def test_an_edit_after_make_conformal(g):
    """It splits the solids and tells the lists of the parts.  Both parts have
    the piece in the middle, and ``edit`` takes it from the other one."""
    _crossed_x(g)
    g.model.queries.make_conformal()
    g.parts.get("a").edit.translate(0, 0, 3)
    g.model.geometry.remove_orphans()
    _mesh(g)
    nodes, _ = _maps(g)
    assert nodes["a"] == _inside(_box(0, 0, 3))
    with pytest.raises(ValueError, match="^Target 'b'"):
        nodes["b"]


@pytest.mark.parametrize("how", ("translate", "scale"))
def test_an_edit_of_a_part_that_slice_did_not_cut(g, how):
    """slice() makes a new entry for the whole part too."""
    _apart(g)
    g.model.geometry.slice(axis="x", offset=5.5)
    edit = g.parts.get("left").edit
    if how == "scale":
        edit.scale(2, center=(0, 0, 0))
        want = _box(0, 0, 0, 2, 2, 2)
    else:
        edit.translate(0, 0, 3)
        want = _box(0, 0, 3)
    _mesh(g)
    nodes, _ = _maps(g)
    assert nodes["left"] == _inside(want)
    assert nodes["right"] == _inside(_box(5, 0, 0))


@pytest.mark.parametrize("verb", ("cut", "fragment"))
def test_a_boolean_after_a_move(g, verb):
    """The other part is in the place that the first one had."""
    _apart(g)
    g.model.transforms.translate(1, 0, 7, 0)
    g.model.transforms.translate(2, -5, 0, 0)
    solids = _solids()
    getattr(g.model.boolean, verb)(
        solids, g.model.geometry.add_box(.4, .4, .8, .2, .2, 1))
    _mesh(g)
    nodes, _ = _maps(g)
    assert nodes["left"] == _inside(_box(0, 7, 0))
    assert nodes["right"] == _inside(_box(0, 0, 0))


def test_the_verbs_on_a_sliced_part(g):
    """A support on the right box held half of the left one."""
    _apart(g)
    _z_half(g)
    _mesh(g)
    g.constraints.bc("right")
    g.masses.point("left", mass=1.)
    fem = g.mesh.queries.get_fem_data()
    assert {r.node_id for r in fem.nodes.sp} == _inside(_box(5, 0, 0))
    assert {r.node_id for r in fem.nodes.masses} == _inside(_box(0, 0, 0))


def test_a_tie_between_parts_that_one_slice_joined(g):
    """slice() cuts the boxes against each other too: one mesh on the joint."""
    _stack(g)
    g.model.geometry.slice(axis="x", offset=.5)
    _mesh(g)
    joint = _inside((2, (0, 0, 1, 1, 1, 1)))
    nodes, _ = _maps(g)
    assert nodes["lo"] & nodes["up"] == joint
    g.constraints.tie("lo", "up", tolerance=.01)
    with pytest.raises(ValueError, match=(
            f"{len(joint)} of the .* already share their nodes")):
        g.mesh.queries.get_fem_data()


def test_a_tie_between_parts_sliced_one_by_one(g):
    _stack(g)
    for name in ("lo", "up"):
        g.model.geometry.slice(
            g.parts.get(name).entities[3], axis="x", offset=.5)
    lower, upper = [], []
    for face in _faces_at(1):
        solid, = gmsh.model.getAdjacencies(2, face)[0]
        z = gmsh.model.occ.getCenterOfMass(3, int(solid))[2]
        (upper if z > 1 else lower).append(face)
    assert len(lower) == len(upper) == 2
    g.physical.add(2, lower, name="Lower")
    g.physical.add(2, upper, name="Upper")
    _mesh(g)
    ties = []
    for pair in (("lo", "up"), ("Lower", "Upper")):
        g.constraints.clear()
        g.constraints.tie(*pair, tolerance=.001)
        ties.append(_ties(g.mesh.queries.get_fem_data()))
    assert set(ties[0]) == set(ties[1]) and len(ties[0]) > 20
    assert not any(s in m for s, m in ties[0].items())


MOVES = pytest.mark.parametrize("dx", (2, 5), ids=("one bay", "elsewhere"))


@MOVES
def test_a_row_that_was_moved(g, dx):
    """After a move by one bay a part stands where the next one was."""
    for i in range(3):
        with g.parts.part(f"c{i}"):
            g.model.geometry.add_box(2 * i, 0, 0, 1, 1, 1)
    g.model.transforms.translate([1, 2, 3], dx, 0, 0)
    _mesh(g)
    nodes, _ = _maps(g)
    for i in range(3):
        assert nodes[f"c{i}"] == _inside(_box(2 * i + dx, 0, 0))


@MOVES
@pytest.mark.parametrize("change", (
    _z_half, lambda g: (_z_half(g), g.parts.fragment_all())),
    ids=("slice", "slice, fragment_all"))
def test_a_row_that_was_moved_and_cut_raises(g, dx, change):
    """Only the place is left of a part, and another one is there now."""
    for i in range(3):
        with g.parts.part(f"c{i}"):
            g.model.geometry.add_box(2 * i, 0, 0, 1, 1, 1)
    g.model.transforms.translate([1, 2, 3], dx, 0, 0)
    change(g)
    _mesh(g)
    nodes, faces = _maps(g)
    for i in range(3):
        for by_part in (nodes, faces):
            with pytest.raises(ValueError, match=(
                    rf"^Target 'c{i}': .*Volume {i + 1}.*edit")):
                by_part[f"c{i}"]


@pytest.mark.parametrize("change", (
    _z_half, lambda g: (_z_half(g, 1), _z_half(g, 2)),
    lambda g: (_z_half(g, 2), _z_half(g, 1)),
    lambda g: (_z_half(g), g.model.geometry.slice(axis="x", offset=5.5))),
    ids=("all", "one by one", "the last first", "twice"))
@pytest.mark.parametrize("moved", (1, 2))
def test_a_part_that_stays_when_another_one_was_moved(g, moved, change):
    """The part that was moved and cut is lost.  The other one is not."""
    _apart(g)
    g.model.transforms.translate(moved, 0, 7, 0)
    change(g)
    _mesh(g)
    name, x = (("right", 5), ("left", 0))[moved - 1]
    lost = ("left", "right")[moved - 1]
    g.constraints.bc(name)
    assert _bound(g.mesh.queries.get_fem_data())[0] == _inside(_box(x, 0, 0))
    g.constraints.bc(lost)
    with pytest.raises(ValueError, match=f"^Target '{lost}'.*edit"):
        g.mesh.queries.get_fem_data()


def test_a_part_that_took_the_place_of_a_cut_one(g):
    """The same solids as in the test above, but the tags are not."""
    _apart(g)
    g.model.transforms.translate(2, -5, 7, 0)
    g.model.transforms.translate(1, 5, 0, 0)
    _z_half(g)
    for name in ("left", "right"):
        with pytest.raises(ValueError, match=f"^Target '{name}'"):
            g.parts._made_of(g.parts.get(name))


def test_instances_that_were_moved_apart_and_cut(g):
    """All have one place on record.  Only the first one is still there."""
    for i in range(3):
        with g.parts.part(f"i{i}"):
            g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
    for i in (1, 2):
        g.model.transforms.translate(i + 1, 3 * i, 0, 0)
    _z_half(g)
    _mesh(g)
    nodes, _ = _maps(g)
    assert nodes["i0"] == _inside(_box(0, 0, 0))
    for i in (1, 2):
        with pytest.raises(ValueError, match=f"^Target 'i{i}'"):
            nodes[f"i{i}"]


# What g.model.queries.remove() leaves of a part

def _two_solids(g):
    with g.parts.part("p"):
        g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
        g.model.geometry.add_box(2, 0, 0, 1, 1, 1)
    with g.parts.part("q"):
        g.model.geometry.add_box(6, 0, 0, 1, 1, 1)


@pytest.mark.parametrize("n_parts", (0, 2))
@pytest.mark.parametrize("change", (
    lambda g: None, _z_half, lambda g: g.parts.fragment_all(),
    lambda g: g.model.geometry.add_box(9, 0, 0, 1, 1, 1)),
    ids=("alone", "slice", "fragment_all", "another box"))
def test_a_part_has_what_remove_left_of_it(g, change, n_parts):
    _two_solids(g)
    g.model.queries.remove(2, recursive=True)
    change(g)
    _mesh(g)
    want = {"p": _inside(_box(0, 0, 0)), "q": _inside(_box(6, 0, 0))}
    if n_parts:
        g.mesh.partitioning.partition(n_parts)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        nodes, _ = _maps(g)
        assert {k: nodes[k] for k in want} == want


def test_a_missing_solid_that_can_be_elsewhere_warns(g):
    """remove() of one solid and slice() of an unregistered one look like a
    move of the first."""
    _two_solids(g)
    g.model.queries.remove(2, recursive=True)
    g.model.geometry.add_box(9, 0, 0, 1, 1, 1)
    _z_half(g)
    _mesh(g)
    nodes, _ = _maps(g)
    for name, x in (("p", 0), ("q", 6)):
        with pytest.warns(UserWarning, match=f"^Target '{name}'.*transforms"):
            assert nodes[name] == _inside(_box(x, 0, 0))


def test_a_whole_part_elsewhere_does_not_take_what_is_in_its_place(g):
    """It was moved.  Without its tag it looks like a part that lost half."""
    for name, y in (("big", 2), ("small", 1)):
        with g.parts.part(name):
            g.model.geometry.add_box(0, 0, 0, 1, y, 1)
    g.model.transforms.translate(1, 6, 0, 0)
    g.model.geometry.slice(axis="x", offset=9)
    g.model.geometry.slice(2, axis="z", offset=.5)
    with pytest.raises(ValueError, match="^Target 'big'"):
        g.parts._made_of(g.parts.get("big"))


def test_the_solid_of_another_part_among_those_of_a_part(g):
    """It was moved there, and cut.  It is not the solid that is missing."""
    with g.parts.part("p"):
        for x in (0, 2, 6):
            g.model.geometry.add_box(x, 0, 0, 1, 1, 1)
    with g.parts.part("q"):
        g.model.geometry.add_box(2, 5, 0, 1, 1, .8)
    g.model.transforms.translate(4, 1.5, -5, 0)
    g.model.queries.remove(2, recursive=True)
    _z_half(g)
    for name in "pq":
        with pytest.raises(ValueError, match=f"^Target '{name}'"):
            g.parts._made_of(g.parts.get(name))


def test_a_solid_that_was_moved_and_not_cut(g):
    """slice() cut the others of its part, and made a new entry for it."""
    with g.parts.part("p"):
        g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
        g.model.geometry.add_box(2, 0, 0, 1, 1, .4)
        g.model.geometry.add_box(6, 0, 0, 1, 1, 1)
    g.model.transforms.translate(2, 1.5, 0, 0)
    _z_half(g)
    _mesh(g)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        assert _maps(g)[0]["p"] == _inside(
            _box(0, 0, 0), _box(3.5, 0, 0, 1, 1, .4), _box(6, 0, 0))


def test_a_removed_part_does_not_take_a_part_that_was_inside_it(g):
    for name, a in (("outer", 2), ("inner", .5)):
        with g.parts.part(name):
            g.model.geometry.add_box(0, 0, 0, a, a, a)
    g.model.queries.remove(1, recursive=True)
    assert g.parts._made_of(g.parts.get("inner")) == [(3, 2)]
    with pytest.raises(ValueError, match="^Target 'outer'"):
        g.parts._made_of(g.parts.get("outer"))


def test_what_is_left_of_a_part_with_a_post_in_its_corner(g):
    """The pieces of the post are in the box of the part, and they would fit
    in what is missing of it."""
    geo = g.model.geometry
    with g.parts.part("ell"):
        g.model.boolean.cut(geo.add_box(0, 0, 0, 2, 2, 1),
                            geo.add_box(1, 1, -1, 2, 2, 3), dim=3)
    with g.parts.part("post"):
        geo.add_box(1.4, 1.4, 0, .5, .5, 1)
    _z_half(g)
    g.model.queries.remove([t for t in _solids() if gmsh.model.occ.getMass(
        3, t) > 1 and gmsh.model.occ.getCenterOfMass(3, t)[2] > .5],
        recursive=True)
    assert sum(gmsh.model.occ.getMass(*e) for e in g.parts._made_of(
        g.parts.get("post"))) == pytest.approx(.25)
    with pytest.raises(ValueError, match="^Target 'ell'"):
        g.parts._made_of(g.parts.get("ell"))


def test_a_removed_part_has_no_sides_if_something_is_in_its_place(g):
    """The pieces there can be its own."""
    for name, y in (("a", 0), ("b", .5)):
        with g.parts.part(name):
            g.model.geometry.add_box(0, y, 0, 1, 1, 1)
    g.model.queries.remove(1)
    with pytest.raises(ValueError, match="^Target 'a'"):
        g.parts._made_of(g.parts.get("a"))
    assert g.parts._made_of(g.parts.get("b")) == [(3, 2)]


def test_a_solid_that_was_moved_between_the_others_of_its_part(g):
    with g.parts.part("p"):
        for x in (0, 2, 6):
            g.model.geometry.add_box(x, 0, 0, 1, 1, 1)
    g.model.transforms.translate(2, 1.5, 0, 0)
    _z_half(g)
    _mesh(g)
    nodes, _ = _maps(g)
    with pytest.warns(UserWarning, match="^Target 'p'"):
        assert nodes["p"] == _inside(
            _box(0, 0, 0), _box(3.5, 0, 0), _box(6, 0, 0))


@pytest.mark.parametrize("recursive", (True, False))
def test_shells_of_which_one_was_removed(g, recursive):
    """Without *recursive* the edges of the removed one stay."""
    with g.parts.part("p"):
        for x in range(3):
            g.model.geometry.add_rectangle(x, 0, 0, 1, 1)
    g.model.queries.remove(2, dim=2, recursive=recursive)
    _mesh(g, dim=2)
    want = _inside(*((2, (x, 0, 0, x + 1, 1, 0)) for x in (0, 2)))
    if not recursive:
        want |= _inside((1, (1, 0, 0, 2, 1, 0)))
    assert _maps(g)[0]["p"] == want


@pytest.mark.parametrize("change", (
    lambda g: g.model.queries.remove(1),
    lambda g: (g.model.io.heal_shapes(), g.model.geometry.remove_orphans())),
    ids=("remove", "heal_shapes"))
def test_the_faces_of_a_solid_that_is_gone(g, change):
    _apart(g)
    change(g)
    _mesh(g, dim=3 if _solids() else 2)
    want = _inside((2, (0, 0, 0, 1, 1, 1)))
    nodes, faces = _maps(g)
    assert nodes["left"] == want and want
    assert set(faces["left"].ravel().tolist()) == want


def test_a_part_does_not_take_the_joint_of_a_removed_one(g):
    """The face is still there, as a side of the other solid."""
    _stack(g)
    g.parts.fragment_all()
    g.model.queries.remove(
        g.parts.get("lo").entities[3], recursive=True)
    _mesh(g)
    nodes, _ = _maps(g)
    assert nodes["up"] == _inside((3, (0, 0, 1, 1, 1, 2)))
    with pytest.raises(ValueError, match=r"^Target 'lo'.*remove\(\)"):
        nodes["lo"]


def test_a_cut_part_does_not_take_its_neighbour(g):
    """The place of the last one holds the second one, whole."""
    for i in range(3):
        with g.parts.part(f"c{i}"):
            g.model.geometry.add_box(2 * i, 0, 0, 1, 1, 1)
    g.model.transforms.translate([1, 2, 3], 2, 0, 0)
    _z_half(g, 3)
    _mesh(g)
    nodes, _ = _maps(g)
    for i in range(2):
        assert nodes[f"c{i}"] == _inside(_box(2 * i + 2, 0, 0))
    with pytest.raises(ValueError, match="^Target 'c2'"):
        nodes["c2"]


def test_a_shell_on_a_solid_that_is_sliced_alone(g):
    """The face of the solid stays whole, in the same place."""
    with g.parts.part("solid"):
        g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
    with g.parts.part("shell"):
        g.model.geometry.add_rectangle(0, 0, 1, 1, 1)
    pieces = g.model.geometry.slice(7, axis="x", offset=.5, dim=2)
    assert len(pieces) == 2
    _mesh(g)
    nodes, _ = _maps(g)
    assert nodes["shell"] == _own_nodes([(2, t) for t in pieces])
    assert not nodes["shell"] & nodes["solid"]


def test_a_part_that_was_lost_once_stays_lost(g):
    """The next boolean knows the tag, which is that of another piece."""
    _apart(g)
    g.model.transforms.translate([1, 2], 0, 0, 9)
    g.model.geometry.slice(axis="z", offset=9.5)
    for verb in (g.model.boolean.fragment, g.model.boolean.cut):
        pieces = [t for _, t in gmsh.model.getEntities(3)]
        verb(pieces, g.model.geometry.add_box(.4, .4, 9.8, .2, .2, 1))
    _mesh(g)
    nodes, _ = _maps(g)
    for name in ("left", "right"):
        with pytest.raises(ValueError, match=f"^Target '{name}'"):
            nodes[name]


def test_a_move_of_a_part_that_was_sliced(g):
    """``edit`` moves what has the old tag: one of the pieces."""
    _apart(g)
    _z_half(g)
    left = g.parts.get("left")
    assert len(g.parts._made_of(left)) == 2
    left.edit.translate(0, 0, 9)
    with pytest.raises(ValueError, match="^Target 'left'"):
        g.parts._made_of(left)


def test_a_shell_of_a_moved_part_is_not_left_out(g):
    """make_conformal() cuts the shell and not the solid."""
    add = g.model.geometry
    with g.parts.part("pier"):
        add.add_box(0, 0, 0, 1, 1, 1)
        add.add_rectangle(0, 0, 2, 1, 1)
    g.model.transforms.translate([(3, 1), (2, 7)], 10, 0, 0)
    with g.parts.part("fin"):
        add.add_rectangle(10.5, 0, 2, 2, 1)
    g.model.queries.make_conformal()
    _mesh(g)
    g.constraints.bc("fin")
    fem = g.mesh.queries.get_fem_data()     # the other part is not affected
    assert _bound(fem)[0] == _inside((2, (10.5, 0, 2, 12.5, 1, 2)))
    g.constraints.bc("pier")
    with pytest.raises(ValueError, match="^Target 'pier': Surface 7 is not"):
        g.mesh.queries.get_fem_data()


def test_a_part_without_its_geometry_does_not_spoil_the_others(g):
    _apart(g)
    g.model.queries.remove(2, recursive=True)
    _z_half(g)
    _mesh(g)
    nodes, _ = _maps(g)
    assert nodes["left"] == _inside(_box(0, 0, 0))
    with pytest.raises(ValueError, match="^Target 'right'"):
        nodes["right"]


@pytest.mark.parametrize("dim, with_model", ((3, False), (3, True), (2, False)))
def test_a_part_registered_after_partition(g, dim, with_model):
    """It holds partition entities, alone or with the entity they are of."""
    from apeGmsh.mesh._fem_extract import _source_entity

    g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
    g.model.geometry.add_box(0, 0, 1, 1, 1, 1)
    _mesh(g)
    want = _own_nodes([(dim, 1)])
    g.mesh.partitioning.partition(3)
    cut = [e for e in gmsh.model.getEntities(dim)
           if e[1] != 1 and _source_entity(*e) == 1]
    assert cut
    g.parts.register("late", [*([(dim, 1)] if with_model else []), *cut])
    assert _maps(g)[0]["late"] == want


# ---------------------------------------------------------------------
# The verbs, and where the map goes
# ---------------------------------------------------------------------

@pytest.mark.parametrize("joined", (False, True))
@MODELS
def test_every_node_verb_on_a_part_acts_on_its_own_nodes(g, build, joined):
    name = next(iter(build(g)))
    if joined:
        g.parts.fragment_all()
    _mesh(g)
    own = _own_nodes([(3, t) for t in g.parts.get(name).entities[3]])
    g.constraints.bc(name)
    with g.loads.case("p"):
        g.loads.point.force(name, force=(0, 0, -1.))
    g.masses.point(name, mass=1.)
    fem = g.mesh.queries.get_fem_data()
    assert {r.node_id for r in fem.nodes.sp} == own
    assert {r.node_id for r in fem.nodes.loads} == own
    assert {r.node_id for r in fem.nodes.masses} == own
    assert {int(n) for n in fem.nodes.select(name).ids} == own


def test_a_decoupled_node_in_the_box_is_not_of_the_part(g):
    _stack(g)
    _mesh(g)
    own = _own_nodes([(3, t) for t in g.parts.get("lo").entities[3]])
    g.decouple_node(coords=(.5, .5, .5), label="ref")
    g.constraints.bc("lo")
    fem = g.mesh.queries.get_fem_data()
    assert {r.node_id for r in fem.nodes.sp} == own


@pytest.mark.parametrize("n_parts", (0, 2))
def test_the_part_nodes_in_a_file_and_in_a_composition(g, tmp_path, n_parts):
    _ell(g)
    g.parts.fragment_all()
    _mesh(g)
    if n_parts:
        g.mesh.partitioning.partition(n_parts)
    fem = g.mesh.queries.get_fem_data()
    want = {k: {int(n) for n in fem.nodes.select(k).ids} for k in ("L", "post")}
    assert want == {k: set(v) for k, v in _maps(g)[0].items()}
    path = tmp_path / "model.h5"
    fem.to_h5(str(path))
    back = FEMData.from_h5(str(path))
    assert {k: {int(n) for n in back.nodes.select(k).ids} for k in want} == want
    if n_parts:
        return
    ops = apeSees(fem)
    ops.model(ndm=3, ndf=3)
    ops.h5(str(path))
    both = Assembly("two").instance("A", path).instance(
        "B", path, translate=(10., 0., 0.)).bridge(ndm=3, ndf=3).fem
    for name in want:
        own = fem.nodes.select(name).coords
        for copy, x in (("A", 0.), ("B", 10.)):
            got = both.nodes.select(f"{copy}.{name}").coords
            assert sorted(map(tuple, np.round(got - (x, 0, 0), 9))) == sorted(
                map(tuple, np.round(own, 9)))


# ---------------------------------------------------------------------
# Two parts joined by name
# ---------------------------------------------------------------------

def _faces_at(z):
    return [t for _, t in gmsh.model.getEntities(2)
            if abs(gmsh.model.occ.getCenterOfMass(2, t)[2] - z) < 1e-6]


def _named_stack(g, size=.35, fine=None):
    """The stack with its solids and the faces of the joint in groups."""
    _stack(g)
    lo, up = _faces_at(1)
    for name, dim, tags in (("LoTop", 2, [lo]), ("UpBase", 2, [up]),
                            ("Lo", 3, [1]), ("Up", 3, [2]),
                            ("Base", 2, _faces_at(0)), ("Top", 2, _faces_at(2))):
        g.physical.add(dim, tags, name=name)
    if fine:
        for d, t in gmsh.model.getBoundary([(2, up)], oriented=False):
            gmsh.model.mesh.setTransfiniteCurve(t, fine)
    _mesh(g, size)


def _ties(fem):
    """``slave -> its masters with a weight``."""
    out = {}
    for r in _flat([*fem.nodes.constraints, *fem.elements.constraints]):
        if hasattr(r, "weights") and r.weights is not None:
            masters = {int(m) for m, w in zip(r.master_nodes, r.weights)
                       if abs(w) > 1e-9}
        elif hasattr(r, "master_node"):
            masters = {int(r.master_node)}
        else:
            continue
        out.setdefault(int(r.slave_node), set()).update(masters)
    return out


JOINTS = {
    "tie": {"tolerance": .001}, "tied_contact": {"tolerance": .001},
    "equal_dof": {}, "penalty": {},
    "equal_dof_mixed": {"dof_pairs": [(1, 1)]}}


@pytest.mark.parametrize("verb", JOINTS)
def test_a_joint_by_part_is_the_joint_by_group(g, verb):
    _named_stack(g)
    got = []
    for pair in (("lo", "up"), ("LoTop", "UpBase")):
        g.constraints.clear()
        getattr(g.constraints, verb)(*pair, **JOINTS[verb])
        with warnings.catch_warnings():
            # by part, the nodes away from the joint have no pair
            warnings.filterwarnings("ignore", message=".*slave nodes of 'up'")
            got.append(_ties(g.mesh.queries.get_fem_data()))
    by_part, by_group = got
    assert by_part == by_group
    assert len(by_group) == len(_own_nodes([(2, _faces_at(1)[1])]))
    assert all(slave not in masters for slave, masters in by_part.items())


@pytest.mark.parametrize("verb", ("tie", "tied_contact"))
def test_only_the_surface_of_a_part_is_a_slave(g, verb):
    """The nodes inside have no face to be tied through."""
    _named_stack(g)
    shell = g.parts.get("up").entities[2]
    skin = _own_nodes([(2, t) for t in shell])
    inner = _own_nodes([(3, 2)]) - skin
    assert inner
    # a tolerance that reaches the whole part
    getattr(g.constraints, verb)("LoTop", "up", tolerance=5.)
    assert set(_ties(g.mesh.queries.get_fem_data())) == skin


def test_the_surface_of_a_part_with_a_shell_and_a_bar(g):
    add = g.model.geometry
    with g.parts.part("lo"):
        add.add_box(0, 0, 0, 1, 1, 1)
    with g.parts.part("up"):
        add.add_box(0, 0, 1, 1, 1, 1)
        shell = add.add_rectangle(0, 0, 2.5, 1, 1)
        bar = add.add_line(add.add_point(.5, .5, 3), add.add_point(.5, .5, 4))
    _mesh(g)
    skin = _own_nodes([
        *gmsh.model.getBoundary([(3, 2)], oriented=False),
        (2, int(shell)), (1, int(bar))])
    g.constraints.tie("lo", "up", tolerance=5.)
    slaves = set(_ties(g.mesh.queries.get_fem_data()))
    assert slaves == skin


def test_a_shell_as_slave_gives_all_its_nodes(g):
    add = g.model.geometry
    with g.parts.part("lo"):
        add.add_box(0, 0, 0, 1, 1, 1)
    with g.parts.part("slab"):
        slab = add.add_rectangle(0, 0, 1, 1, 1)
    _mesh(g)
    g.constraints.tie("lo", "slab", tolerance=.01)
    assert set(_ties(g.mesh.queries.get_fem_data())) == _own_nodes(
        [(2, int(slab))])


# ---------------------------------------------------------------------
# A node is never tied to itself
# ---------------------------------------------------------------------

#: with two solids that share a face
SELF_TIES = {
    **{verb: lambda c, a, b, verb=verb: getattr(c, verb)(a, b, **JOINTS[verb])
       for verb in JOINTS},
    "tie mortar": lambda c, a, b: c.tie(
        a, b, tolerance=.01, method="mortar", enforce="equation")}


@pytest.mark.parametrize("partition", (None, _metis(2)), ids=("plain", "2"))
@pytest.mark.parametrize("verb", SELF_TIES)
def test_two_sides_that_share_all_nodes_raise(g, verb, partition):
    """``remove_duplicate_nodes()`` joined the faces."""
    build = _hexahedra(g)
    g.mesh.editing.remove_duplicate_nodes()
    assert build.targets["Top"] != build.targets["Bot"]
    if partition:
        partition(g)
    SELF_TIES[verb](g.constraints, "Top", "Bot")
    with pytest.raises(ValueError, match="already share their nodes"):
        g.mesh.queries.get_fem_data()


@pytest.mark.parametrize("verb", JOINTS)
def test_joined_parts_that_are_tied_again_raise(g, verb):
    _stack(g)
    g.parts.fragment_all()
    _mesh(g)
    getattr(g.constraints, verb)("lo", "up", **JOINTS[verb])
    with pytest.raises(ValueError, match="already share their nodes"):
        g.mesh.queries.get_fem_data()


@pytest.mark.parametrize("verb", SELF_TIES)
def test_the_front_of_a_crack_is_left_out(g, verb):
    """The two lips meet there, and only there."""
    _cracked_solid(g)
    lips = [dt for dt in gmsh.model.getEntities(2)
            if gmsh.model.mesh.getElementTypes(*dt).size
            and np.ptp(_z(dt)) < 1e-6 and abs(_z(dt)[0] - 1) < 1e-6]
    assert len(lips) == 2
    a, b = (_own_nodes([dt]) for dt in lips)
    front = a & b
    assert front and a - b
    for name, dt in zip("ab", lips):
        g.physical.add(2, [dt[1]], name=f"lip {name}")
    SELF_TIES[verb](g.constraints, "lip a", "lip b")
    with pytest.warns(UserWarning, match=(
            f"{len(front)} of the {len(b)} slave nodes")):
        fem = g.mesh.queries.get_fem_data()
    ties = _ties(fem)
    assert set(ties) == b - front
    assert all(slave not in masters for slave, masters in ties.items())


def _z(dt):
    return gmsh.model.mesh.getNodes(*dt, includeBoundary=True)[1][2::3]


HUBS = {
    "rigid_link": {}, "rigid_body": {},
    "kinematic_coupling": {"dofs": [1, 2, 3]}}


@pytest.mark.parametrize("verb", HUBS)
def test_a_link_from_a_node_to_itself_raises(g, verb):
    g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
    corner = gmsh.model.getEntities(0)[0][1]
    g.physical.add(0, [corner], name="P")
    g.physical.add(0, [corner], name="Q")
    _mesh(g)
    getattr(g.constraints, verb)("P", "Q", **HUBS[verb])
    with pytest.raises(ValueError, match="already share their nodes"):
        g.mesh.queries.get_fem_data()


@pytest.mark.parametrize("verb", HUBS)
def test_a_hub_among_its_own_slaves_is_silent(g, verb):
    """A hub is often a node of the face that it drives."""
    g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
    (_, corner), = [e for e in gmsh.model.getEntities(0)
                    if not any(gmsh.model.getValue(0, e[1], []))]
    face, = _faces_at(0)
    g.physical.add(0, [corner], name="P")
    g.physical.add(2, [face], name="F")
    _mesh(g)
    getattr(g.constraints, verb)("P", "F", master_point=(0, 0, 0), **HUBS[verb])
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*slave nodes of")
        fem = g.mesh.queries.get_fem_data()
    hub = {int(n) for n in gmsh.model.mesh.getNodes(0, corner)[0]}
    slaves, masters = _bound(fem)
    assert masters == hub and slaves == _own_nodes([(2, face)]) - hub


@pytest.mark.parametrize("order", (1, 2))
def test_a_node_of_the_host_is_not_embedded(g, order):
    """A node in the middle of an edge neither: its host uses it."""
    add = g.model.geometry
    box = add.add_box(0, 0, 0, 1, 1, 1)
    line = add.add_line(add.add_point(.2, .3, .2), add.add_point(.8, .7, .9))
    g.model.boolean.fragment([(3, box)], [(1, line)])
    g.physical.add(3, [t for _, t in gmsh.model.getEntities(3)], name="Host")
    bar, = (t for _, t in gmsh.model.getEntities(1)
            if gmsh.model.getBoundingBox(1, t)[0] > .1
            and gmsh.model.getBoundingBox(1, t)[3] < .9)
    g.physical.add(1, [bar], name="Bar")
    g.mesh.sizing.set_global_size(.35)
    g.mesh.generation.generate(dim=3)
    if order == 2:
        g.mesh.generation.set_order(2)
    assert _own_nodes([(1, bar)]) <= _own_nodes(gmsh.model.getEntities(3))
    g.constraints.embedded("Host", "Bar")
    with pytest.warns(UserWarning, match="already share their nodes"):
        fem = g.mesh.queries.get_fem_data()
    assert not _ties(fem)


@pytest.mark.parametrize("dim", (2, 3))
def test_a_part_as_host_is_its_group(g, dim):
    add = g.model.geometry
    with g.parts.part("host"):
        if dim == 3:
            add.add_box(0, 0, 0, 1, 1, 1)
        else:
            add.add_rectangle(0, 0, 0, 1, 1)
    z = .2 * (dim == 3)
    with g.parts.part("bar"):
        add.add_line(add.add_point(.2, .3, z), add.add_point(.8, .7, 3 * z))
    bar = (1, max(t for _, t in gmsh.model.getEntities(1)))
    g.physical.add(dim, [1], name="H")
    g.physical.add(1, [bar[1]], name="B")
    _mesh(g, dim=dim)
    ties = []
    for host, slave in (("H", "B"), ("host", "bar")):
        g.constraints.clear()
        g.constraints.embedded(host, slave)
        ties.append(_ties(g.mesh.queries.get_fem_data(dim=dim)))
    assert ties[0] == ties[1] and set(ties[0]) == _own_nodes([bar])


def test_a_shell_part_in_a_contact_is_its_group(g):
    """Its curves and points were refused as sides of the contact."""
    add = g.model.geometry
    for name, args in (("m", (0, 0, 0, 1, 1)), ("s", (.2, .2, .1, .5, .5))):
        with g.parts.part(name):
            face = add.add_rectangle(*args)
        g.physical.add(2, [int(face)], name=name.upper())
    add.add_box(0, 0, -2, 1, 1, 1)      # a contact of faces needs a 3-D model
    _mesh(g)
    got = []
    for pair in (("M", "S"), ("m", "s")):
        g.constraints.clear()
        g.constraints.contact(*pair, kn=1e6)
        got.append(_bound(g.mesh.queries.get_fem_data()))
    assert got[0] == got[1] and all(got[0])


# ---------------------------------------------------------------------
# A contact slave curve that leaves out a node
# ---------------------------------------------------------------------

def _new_lip(g):
    """The lip that crack() made, from the mouth (0, 1) to the tip (1, 1)."""
    _cracked_plate(g)
    return max(gmsh.model.getEntities(1))


@pytest.mark.parametrize("build, at", (
    (lambda g: _merged_plates(g)["Foot"][0], (1, 0, 0)),
    (_new_lip, (1, 1, 0)),
    (lambda g: _cracked_plate(g)["Foot"][0], (0, 1, 0))),
    ids=("merged corner", "the tip of a lip", "a side at the mouth"))
def test_a_slave_curve_names_the_node_it_leaves_out(g, build, at):
    curve = build(g)
    g.physical.add(1, [curve[1]], name="Slave")
    g.constraints.contact_plane("Slave", normal=(0., 1.), point=(0., 0.), kn=1e6)
    slaves, warned = _slaves_and_warnings(g)
    (missing,), (text,) = _own_nodes([curve]) - slaves, warned
    assert f"Gmsh puts nodes [{missing}] of Curve {curve[1]} on" in text
    assert "by hand can do this on purpose" in text
    assert gmsh.model.mesh.getNode(missing)[0].tolist() == list(at)


def test_a_slave_surface_leaves_out_nothing(g):
    foot = _merged_solids(g)["Foot"]
    g.physical.add(2, [foot[0][1]], name="S")
    g.constraints.contact_plane(
        "S", normal=(0., 0., 1.), point=(0., 0., 0.), kn=1e6)
    slaves, warned = _slaves_and_warnings(g, 3)
    assert slaves == _own_nodes(foot) and not warned


# ---------------------------------------------------------------------
# Solved in OpenSees
# ---------------------------------------------------------------------

def _solve(g, pair):
    """The stack tied through *pair*, held at the base, pushed at the top.

    ``ASDEmbeddedNodeElement`` computes the weights itself.  On a triangle that
    is not horizontal they are wrong, unless its first node is as high as the
    slave.  An edge node of a part can be tied to such a face, so the node with
    the greatest weight comes first.
    """
    ops = pytest.importorskip("openseespy.opensees")
    g.constraints.clear()
    g.constraints.tie(*pair, tolerance=.01)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        fem = g.mesh.queries.get_fem_data()
    ties = [(int(r.slave_node), [int(r.master_nodes[i])
                                 for i in np.argsort(-np.asarray(r.weights))])
            for r in _flat(fem.elements.constraints)
            if getattr(r, "weights", None) is not None]
    xyz = dict(zip(np.asarray(fem.nodes.ids).tolist(), fem.nodes.coords))
    tets = [(int(i), [int(n) for n in conn]) for pg in ("Lo", "Up")
            for group in fem.elements.select(pg=pg).groups()
            for i, conn in zip(group.ids, group.connectivity)]
    nodes = sorted({n for _, conn in tets for n in conn})
    top = [n for n in nodes if xyz[n][2] > 2 - 1e-6]
    ops.wipe()
    try:
        ops.model("basic", "-ndm", 3, "-ndf", 3)
        for n in nodes:
            ops.node(n, *map(float, xyz[n]))
            if xyz[n][2] < 1e-6:
                ops.fix(n, 1, 1, 1)
        ops.nDMaterial("ElasticIsotropic", 1, 1000., .2)
        for i, conn in tets:
            ops.element("FourNodeTetrahedron", i, *conn, 1)
        for i, (slave, masters) in enumerate(ties, 1 + max(i for i, _ in tets)):
            assert abs(xyz[masters[0]][2] - xyz[slave][2]) < 1e-6
            ops.element("ASDEmbeddedNodeElement", i, slave, *masters, "-K", 1e7)
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        for n in top:
            ops.load(n, 10 / len(top), 0., 10 / len(top))
        ops.constraints("Plain")
        ops.numberer("RCM")
        ops.system("UmfPack")
        ops.algorithm("Linear")
        ops.integrator("LoadControl", 1.)
        ops.analysis("Static")
        assert ops.analyze(1) == 0
        return {n: np.array(ops.nodeDisp(n)) for n in nodes}, len(ties)
    finally:
        ops.wipe()


@pytest.mark.live
@pytest.mark.parametrize("fine", (None, 7), ids=("matching", "non-matching"))
def test_a_tie_by_part_moves_as_the_tie_by_group(g, fine):
    _named_stack(g, fine=fine)
    a, b = (_own_nodes([(2, t)]) for t in _faces_at(1))
    assert (len(a) == len(b)) == (fine is None)
    got, n_part = _solve(g, ("lo", "up"))   # first: later the names of
    want, n_group = _solve(g, ("LoTop", "UpBase"))  # parts are not known
    assert n_part == n_group == len(b)
    assert max(u[0] for u in want.values()) > .01
    for n, u in want.items():
        # The stiffness of a tie depends on the size of its face.
        np.testing.assert_allclose(got[n], u, rtol=0, atol=1e-6)
