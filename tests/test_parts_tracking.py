"""A part keeps its shapes through the operations on the model (#3540).

Each operation that replaces, deletes or moves shapes tells the parts what it
did.  Gmsh gives the tags of what it replaced to other shapes, so a part that is
not told takes the nodes of another one.  The oracle is the connectivity of the
elements inside the shape as it was drawn, or a physical group of its shapes.
"""
from __future__ import annotations

import warnings

import gmsh
import numpy as np
import pytest

from apeGmsh.core._parts_fragmentation import PartShapeChangedWarning
from tests.test_part_nodes import (
    _ell, _faces_at, _inside, _maps, _mesh, _stack, _ties)
from tests.test_target_nodes_constraints import _bound, _own_nodes

pytestmark = pytest.mark.filterwarnings(
    "error::apeGmsh.core._parts_fragmentation.PartShapeChangedWarning",
    "error::apeGmsh.core._target_mesh.TargetWithoutElementsWarning")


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


def _row(g, moved=0):
    for i in range(3):
        with g.parts.part(f"c{i}"):
            g.model.geometry.add_box(2 * i, 0, 0, 1, 1, 1)
    return {f"c{i}": [_box(2 * i + moved, 0, 0)] for i in range(3)}


def _three(g):
    """The one in the middle has nothing of its own."""
    out = {}
    for name, x in (("mid", .5), ("left", 0), ("right", 1)):
        with g.parts.part(name):
            g.model.geometry.add_box(x, 0, 0, 1, 1, 1)
        out[name] = [_box(x, 0, 0)]
    return out


def _now(build, **boxes):
    """*build*, with the place that the change gives to a part."""
    def drawn(g):
        return {**build(g), **{k: [b] for k, b in boxes.items()}}
    return drawn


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
    """remove_duplicates() and then a boolean on all solids."""
    def apply(g):
        g.model.queries.remove_duplicates()
        solids = _solids()
        getattr(g.model.boolean, verb)(
            solids, [g.model.geometry.add_box(*tool)], dim=3)
    return apply


def _conformal_then(verb, *tool):
    def apply(g):
        g.model.queries.remove_duplicates()
        g.model.queries.make_conformal()
        getattr(g.model.boolean, verb)(
            _solids(), [g.model.geometry.add_box(*tool)], dim=3)
    return apply


def _swap(g):
    g.model.transforms.translate(1, 5, 0, 0)
    g.model.transforms.translate(2, -5, 0, 0)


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
    "scale": (_now(_apart, left=_box(0, 0, 0, .5, .5, .5)), lambda g: g.model.transforms.scale(1, .5, .5, .5)),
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
    "remove_duplicates, make_conformal, fragment elsewhere": (
        _three, _conformal_then("fragment", 20, 20, 0, .2, .2, .2)),
    "remove_duplicates, make_conformal, cut": (
        _three, _conformal_then("cut", .6, .4, .8, .2, .2, 1)),
    # of "a" only the piece that is of "b" too is left
    "remove_duplicates, cut a piece": (
        _crossed_x, _then("cut", -.1, -.1, -.1, .6, 2, 2)),
    # moved by one bay a part stands where the next one was
    "row moved": (lambda g: _row(g, 2), lambda g: (
        g.model.transforms.translate([1, 2, 3], 2, 0, 0))),
    "row moved, slice": (lambda g: _row(g, 2), lambda g: (
        g.model.transforms.translate([1, 2, 3], 2, 0, 0), _z_half(g))),
    "swapped, slice": (
        _now(_apart, left=_box(5, 0, 0), right=_box(0, 0, 0)),
        lambda g: (_swap(g), _z_half(g))),
    "one moved, slice": (_now(_apart, left=_box(0, 7, 0)), lambda g: (
        g.model.transforms.translate(1, 0, 7, 0), _z_half(g))),
    "slice, scale the pieces": (
        _now(_apart, left=_box(0, 0, 0, 2, 2, 2)), lambda g: (
            _z_half(g), g.parts.get("left").edit.scale(
                2, center=(0, 0, 0)), g.model.geometry.remove_orphans())),
    "mirror": (_now(_apart, right=_box(-6, 0, 0)), lambda g: (
        g.model.transforms.mirror(2, 1, 0, 0, 0), _z_half(g))),
    "rotate": (_now(_apart, left=_box(-1, 0, 0)), lambda g: (
        g.model.transforms.rotate(1, np.pi / 2, az=1), _z_half(g))),
}


@pytest.mark.parametrize("n_parts", (0, 3))
@pytest.mark.parametrize("change", CHANGES)
def test_a_part_after_an_operation(g, change, n_parts):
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


def test_a_moved_part_with_a_shell_keeps_it(g):
    """make_conformal() cuts the shell and not the solid."""
    _pier(g)
    g.parts.delete("fin")
    g.model.transforms.translate([(3, 1), (2, 7)], 10, 0, 0)
    with g.parts.part("fin"):
        g.model.geometry.add_rectangle(10.5, 0, 2, 2, 1)
    g.model.queries.make_conformal()
    _mesh(g)
    nodes, _ = _maps(g)
    assert nodes["pier"] == _inside(
        _box(10, 0, 0), (2, (10, 0, 2, 11, 1, 2)))
    assert nodes["fin"] == _inside((2, (10.5, 0, 2, 12.5, 1, 2)))


@pytest.mark.parametrize("join", ("remove_duplicates", "make_conformal"))
def test_an_edit_of_a_part_that_shares_a_solid(g, join):
    """The solid in the middle goes with the part that is moved."""
    _crossed_x(g)
    getattr(g.model.queries, join)()
    g.parts.get("a").edit.translate(0, 0, 3)
    g.model.geometry.remove_orphans()
    _mesh(g)
    nodes, _ = _maps(g)
    assert nodes["a"] == _inside(_box(0, 0, 3))
    assert nodes["b"] == _inside(_box(1, 0, 0, .5), _box(.5, 0, 3, .5))


# What a boolean leaves of its objects and tools

def test_a_fragment_of_two_parts_that_are_one_solid(g):
    """Gmsh does nothing then, and returns an empty map."""
    for name in "ab":
        with g.parts.part(name):
            g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
    g.model.queries.remove_duplicates()
    g.parts.fragment_pair("a", "b", dim=3)
    g.parts.fragment_all(dim=3)
    for part in g.parts.instances.values():
        assert g.parts._made_of(part) == [(3, _solids()[0])]


def test_a_fuse_that_gives_two_solids(g):
    """Gmsh does not say which one has which input."""
    for name, x in (("a", 0), ("b", 1), ("far", 5)):
        with g.parts.part(name):
            g.model.geometry.add_box(x, 0, 0, 1, 1, 1)
    assert len(g.model.boolean.fuse([1], [2, 3], dim=3)) == 2
    _mesh(g)
    nodes, _ = _maps(g)
    assert nodes["a"] == nodes["b"] == _inside(_box(0, 0, 0, 2))
    assert nodes["far"] == _inside(_box(5, 0, 0))


@pytest.mark.parametrize("dim", (2, 3))
def test_a_fuse_with_one_shape_in_the_corner_of_another(g, dim):
    """The box of the L has the post in it too."""
    geo = g.model.geometry

    def add(x, y, dx, dy):
        return (geo.add_box(x, y, 0, dx, dy, 1) if dim == 3
                else geo.add_rectangle(x, y, 0, dx, dy))

    drawn = {"foot": (0, 0, 2, .5), "back": (0, .5, .5, 1.5),
             "post": (1, 1, .5, .5)}
    for name, at in drawn.items():
        with g.parts.part(name):
            add(*at)
    foot, back, post = (
        g.parts.get(k).entities[dim][0] for k in drawn)
    assert len(g.model.boolean.fuse([foot], [back, post], dim=dim)) == 2
    _mesh(g, dim=dim)
    ell, post = (_inside(*((dim, (x, y, 0, x + dx, y + dy, dim - 2))
                           for x, y, dx, dy in boxes))
                 for boxes in ([drawn["foot"], drawn["back"]],
                               [drawn["post"]]))
    nodes, _ = _maps(g)
    assert {"foot": ell, "back": ell, "post": post}.keys() == nodes.keys()
    assert nodes["post"] == post
    for name in ("foot", "back"):
        # an element can cross the line between the two boxes of the L
        assert nodes[name] >= ell and not nodes[name] & post


def test_a_fuse_of_shapes_in_the_corner_of_an_ell(g):
    """Both solids are new, and the box of the L has the small one in it.
    The centre of the small L is not in it."""
    add = g.model.geometry.add_box
    drawn = {"foot": (0, 0, 4, .5), "low": (1, 1, 1, .2),
             "left": (1, 1.2, .2, .8), "back": (0, .5, .5, 3.5),
             "top": (1, 2, .2, .5)}
    tag = {}
    for name, (x, y, dx, dy) in drawn.items():
        tag[name] = add(x, y, 0, dx, dy, 1)
    tag["low"], = g.model.boolean.fuse(tag["low"], tag["left"], dim=3)
    g.parts.register("small", [(3, tag["low"])])
    g.parts.register("foot", [(3, tag["foot"])])
    assert len(g.model.boolean.fuse(
        [tag["foot"], tag["low"]], [tag["back"], tag["top"]], dim=3)) == 2
    for name, volume in (("foot", 2 + 1.75), ("small", .2 + .16 + .1)):
        solid, = g.parts._made_of(g.parts.get(name))
        assert gmsh.model.occ.getMass(*solid) == pytest.approx(volume)


@pytest.mark.parametrize("dim", (1, 2))
def test_a_fuse_of_shapes_that_cross(g, dim):
    """Gmsh leaves the halves of lines and plates that cross apart."""
    geo = g.model.geometry
    if dim == 1:
        for name, at in (("x", (2, 0, 0)), ("y", (1, 1, 0))):
            with g.parts.part(name):
                geo.add_line(geo.add_point(2 - at[0], -at[1], 0),
                             geo.add_point(*at))
        box = {"x": (0, 0, 0, 2, 0, 0), "y": (1, -1, 0, 1, 1, 0)}
    else:
        for name in "xy":
            with g.parts.part(name):
                geo.add_rectangle(0, 0, 0, 2, 1)
        g.model.transforms.rotate(2, np.pi / 2, ax=1, az=0, cy=.5, dim=2)
        box = {"x": (0, 0, 0, 2, 1, 0), "y": (0, .5, -.5, 2, .5, .5)}
    assert len(g.model.boolean.fuse([1], [2], dim=dim)) == 4
    _mesh(g, dim=dim)
    nodes, _ = _maps(g)
    for name, at in box.items():
        assert nodes[name] == _inside((dim, at)), name


def test_a_group_that_is_fused_is_one_part(g):
    _apart(g)
    with g.parts.part("mid"):
        g.model.geometry.add_box(1, 0, 0, 4, 1, 1)
    g.parts.fuse_group(["left", "mid", "right"], label="beam")
    _z_half(g)
    _mesh(g)
    nodes, _ = _maps(g)
    assert set(nodes) == {"beam"}
    assert nodes["beam"] == _inside(_box(0, 0, 0, 6))


@pytest.mark.parametrize("keep", (False, True))
def test_a_part_that_is_the_tool_of_a_cut(g, keep):
    """Two pieces are left, and one gets the tag of the tool."""
    with g.parts.part("block"):
        g.model.geometry.add_box(0, 0, 0, 3, 1, 1)
    with g.parts.part("saw"):
        g.model.geometry.add_box(1, -1, -1, 1, 3, 3)
    g.model.boolean.cut([1], [2], dim=3, remove_tool=not keep)
    _mesh(g)
    nodes, _ = _maps(g)
    assert nodes["block"] == _inside(_box(0, 0, 0), _box(2, 0, 0))
    if keep:
        assert nodes["saw"] == _inside(_box(1, -1, -1, 1, 3, 3))
    else:
        with pytest.raises(ValueError, match=(
                r"^Target 'saw': g.model.boolean.cut\(\) left nothing")):
            nodes["saw"]


def test_a_part_that_is_a_tool_with_what_is_left_in_its_box(g):
    """A T that cuts a block in two.  One half gets the tag of the T."""
    geo = g.model.geometry
    geo.add_box(0, 0, 0, 3, 1, 1)
    with g.parts.part("T"):
        g.model.boolean.fuse(geo.add_box(1, 0, 0, 1, 1, 1.5),
                             geo.add_box(0, 0, 1.5, 3, 1, .5))
    g.model.boolean.cut([1], [2], dim=3)
    assert _solids() == [1, 2]
    _mesh(g)
    with pytest.raises(ValueError, match=(
            r"^Target 'T': g.model.boolean.cut\(\) left nothing")):
        _maps(g)[0]["T"]


def test_a_part_that_a_cut_removes(g):
    """A piece of the other two boxes gets its tag."""
    geo = g.model.geometry
    for name, *at in (("gone", 0, .5, 1, 2), ("a", 1, .5, 1, 1),
                      ("b", .5, 1, 2, 1)):
        with g.parts.part(name):
            geo.add_box(at[0], at[1], 0, at[2], at[3], 1)
    g.model.boolean.cut([1, 2, 3], [geo.add_box(0, .5, 0, 1, 2, 1)], dim=3)
    assert (3, 1) in gmsh.model.getEntities(3)
    _mesh(g)
    nodes, _ = _maps(g)
    assert nodes["a"] == _inside(_box(1, .5, 0))
    assert nodes["b"] == _inside(_box(1, 1, 0, 1.5))
    with pytest.raises(ValueError, match=(
            r"^Target 'gone': g.model.boolean.cut\(\) left nothing")):
        nodes["gone"]


def test_a_part_that_a_fragment_keeps(g):
    """remove_object=False: the solid is there with its pieces."""
    _apart(g)
    g.model.boolean.fragment(
        [1], [g.model.geometry.add_box(0, 0, .5, 1, 1, 2)], dim=3,
        remove_object=False)
    made_of = g.parts._made_of(g.parts.get("left"))
    assert (3, 1) in made_of
    assert sorted(gmsh.model.occ.getMass(*e) for e in made_of) \
        == pytest.approx([.5, .5, 1])


def test_a_part_that_an_intersection_leaves_out(g):
    _apart(g)
    g.model.boolean.intersect(
        [1, 2], [g.model.geometry.add_box(.5, 0, 0, 2, 1, 1)], dim=3)
    _mesh(g)
    nodes, _ = _maps(g)
    assert nodes["left"] == _inside(_box(.5, 0, 0, .5))
    with pytest.raises(ValueError, match=(
            r"^Target 'right': g.model.boolean.intersect\(\) left nothing")):
        nodes["right"]


# Operations on curves

def test_a_part_whose_line_was_replaced(g):
    """The first piece can get the tag of the line of another part."""
    _columns(g)
    line, = g.parts.get("c1").entities[1]
    new = g.model.geometry.replace_line(
        line, magnitude=.1, direction=(1, 0, 0), n_segments=4)
    _mesh(g, dim=1)
    nodes, _ = _maps(g)
    assert len(new) == 4 or len(new) == 2
    assert nodes["c1"] == _own_nodes([(1, t) for t in new])
    assert nodes["c2"] == _inside((1, (5, 0, 0, 5, 0, 2)))


def test_a_part_that_is_a_face_moves_with_its_solid(g):
    g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
    top, = (e for e in gmsh.model.getEntities(2) if gmsh.model.occ
            .getCenterOfMass(*e)[2] > .9)
    g.parts.register("top", [top])
    g.model.transforms.translate(1, 0, 0, 3)
    _mesh(g)
    assert _maps(g)[0]["top"] == _inside((2, (0, 0, 4, 1, 1, 4)))


def test_the_faces_that_remove_orphans_takes(g):
    """remove() leaves the faces of a solid, and they are the part then."""
    _stack(g)
    g.parts.fragment_all()
    g.model.queries.remove(g.parts.get("lo").entities[3], dim=3)
    joint, = (e for e in gmsh.model.getEntities(2) if gmsh.model.occ
              .getCenterOfMass(*e)[2] == pytest.approx(1))
    assert len(g.parts._made_of(g.parts.get("lo"))) == 6
    g.model.geometry.remove_orphans()
    assert g.parts._made_of(g.parts.get("lo")) == [joint]


def test_an_edge_that_only_gmsh_still_has(g):
    """A move of one of two joined plates leaves their old edge in the Gmsh
    model, and not in the geometry."""
    with g.parts.part("floor"):
        for x in (0, 1):
            g.model.geometry.add_rectangle(x, 0, 0, 1, 1)
    g.parts.fragment_all()
    left, right = g.parts.get("floor").entities[2]
    g.model.transforms.translate(right, 5, 0, 0, dim=2)
    assert set(gmsh.model.getEntities(1)) - set(gmsh.model.occ.getEntities(1))
    g.model.queries.remove(left, dim=2, recursive=True)
    assert g.parts._made_of(g.parts.get("floor")) == [(2, right)]


@pytest.mark.parametrize("n_parts", (0, 2))
def test_a_face_that_only_gmsh_still_has(g, n_parts):
    """The same for a solid that was cut by the face of a part.  The reason does
    not name partition(), also if the model is partitioned."""
    with g.parts.part("p"):
        gone = g.model.geometry.add_box(1, -1, -1, 1, 3, 3)
    g.model.geometry.add_box(0, 0, 0, 3, 1, 1)
    g.model.queries.remove(gone, dim=3)
    g.model.queries.make_conformal()
    left, = (t for _, t in gmsh.model.getEntities(3)
             if gmsh.model.occ.getCenterOfMass(3, t)[0] < 1)
    g.model.transforms.translate(left, -1, 0, 0)
    (_, face), = (set(gmsh.model.getEntities(2))
                  - set(gmsh.model.occ.getEntities(2)))
    if n_parts:
        g.model._metadata.clear()
        _mesh(g, .6)
        g.mesh.partitioning.partition(n_parts)
    with pytest.raises(ValueError, match=(
            rf"^Target 'p': Surface {face} is not in the model\. "
            r"g\.model\.transforms\.translate\(\) replaced the one of")):
        _maps(g)[0]["p"]


def test_a_solid_that_is_inside_out(g):
    """A fuse of tangent shapes can give one, and OCC a negative volume."""
    add = g.model.geometry
    with g.parts.part("p"):
        box = add.add_box(0, 1.5, .5, 2, 2, 1)
        g.model.boolean.fuse(add.add_cylinder(1, .5, 1, 0, 0, 1, 1), box)
    assert (3, 1) in g.parts._made_of(g.parts.get("p"))


# ---------------------------------------------------------------------
# A section that is moved to its place before it is a part
# ---------------------------------------------------------------------

PLACED = {      # and a rib between its flanges that does not touch it
    "translate": (dict(translate=(1., 0, 0)), (1.03, -.01, .49)),
    "rotate": (dict(rotate=(.3, 0, 0, 1)), (.03, -.01, .49)),
    "align": (dict(align="x"), (.49, .03, -.01)),
    "anchor": (dict(anchor="midspan"), (.03, -.01, -.01)),
}


def _placed(g, kind, how):
    """The nodes of the beam, by a function to call after the mesh."""
    place, rib = PLACED[how]
    getattr(g.sections, kind)(
        bf=.15, tf=.01, h=.2, tw=.007, length=1., label="beam", **place)
    with g.parts.part("rib"):
        if kind == "W_solid":
            g.model.geometry.add_box(*rib, .02, .02, .02)
        else:
            g.model.geometry.add_rectangle(*rib, .02, .02)
    dim = 3 if kind == "W_solid" else 2
    box = np.array([rib, np.add(rib, .02)]).ravel()
    return lambda: _inside((dim, (-9, -9, -9, 9, 9, 9))) - _inside((dim, box))


@pytest.mark.parametrize("kind", ("W_solid", "W_shell"))
@pytest.mark.parametrize("how", PLACED)
@pytest.mark.parametrize("change", (
    lambda g: g.model.queries.make_conformal(),
    lambda g: g.model.queries.remove_duplicates(),
    lambda g: g.model.geometry.slice(axis="z", offset=.02)),
    ids=("make_conformal", "remove_duplicates", "slice"))
def test_a_section_that_is_placed(g, change, how, kind):
    """The move gives new tags to what bounds the section."""
    beam = _placed(g, kind, how)
    change(g)
    _mesh(g, .1, dim=3 if kind == "W_solid" else 2)
    nodes, faces = _maps(g)
    own = beam()
    assert own and nodes["rib"]
    assert nodes["beam"] == own
    assert set(faces["beam"].ravel().tolist()) <= own


def test_the_verbs_on_a_section_that_is_placed(g):
    beam = _placed(g, "W_solid", "translate")
    g.model.queries.make_conformal()
    _mesh(g, .1)
    g.constraints.bc("beam")
    g.masses.point("beam", mass=1.)
    with g.loads.case("push"):
        g.loads.point.force("beam", force=(1., 0, 0))
    fem = g.mesh.queries.get_fem_data()
    own = beam()
    assert {r.node_id for r in fem.nodes.sp} == own
    assert {r.node_id for r in fem.nodes.masses} == own
    assert {r.node_id for r in fem.nodes.loads} == own


def test_a_section_that_is_placed_and_that_gmsh_changed(g):
    """Only what was gone when it became a part is left out."""
    _placed(g, "W_solid", "translate")
    solid = g.parts.get("beam").entities[3][0]
    gmsh.model.occ.remove([(3, solid)])
    gmsh.model.occ.synchronize()
    with pytest.warns(PartShapeChangedWarning, match=(
            f"^Target 'beam': Volume {solid} of the part changed")):
        g.parts._made_of(g.parts.get("beam"))


def test_a_wrong_tag_that_the_user_gives_is_reported(g):
    solid = g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
    g.parts.register("p", [(3, solid), (3, 99)])
    with pytest.warns(PartShapeChangedWarning, match=(
            "^Target 'p': Volume 99 of the part changed")):
        g.parts._made_of(g.parts.get("p"))


def test_the_plate_of_a_part_that_lies_on_its_solid(g):
    """fragment_all() makes it a face of the solid."""
    with g.parts.part("p"):
        g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
        g.model.geometry.add_rectangle(0, 0, 1, 1, 1)
    assert [d for d, _ in g.parts._made_of(g.parts.get("p"))] == [2, 3]
    g.parts.fragment_all()
    assert [d for d, _ in g.parts._made_of(g.parts.get("p"))] == [3]


@pytest.mark.parametrize("verb", ("remove", "fuse"))
def test_a_part_that_is_not_synchronized(g, verb):
    _apart(g)
    new = g.model.geometry.add_box(9, 0, 0, 1, 1, 1, sync=False)
    g.parts.register("new", [(3, new)])
    if verb == "remove":
        g.model.queries.remove([(3, new)])
        shapes = 6
    else:
        g.model.boolean.fuse(
            [1, new], [g.model.geometry.add_box(1, 0, 0, 1, 1, 1),
                       g.model.geometry.add_box(10, 0, 0, 1, 1, 1)], dim=3)
        shapes = 1
    assert len(g.parts._made_of(g.parts.get("new"))) == shapes


def test_the_profile_of_a_sweep_is_gone(g):
    geo = g.model.geometry
    with g.parts.part("profile"):
        face = geo.add_rectangle(0, 0, 0, 1, 1)
    path = geo.add_line(geo.add_point(0, 0, 0), geo.add_point(0, 0, 3))
    geo.sweep(face, [path])
    with pytest.raises(ValueError, match=(
            r"^Target 'profile': g.model.geometry.sweep\(\) left nothing")):
        g.parts._made_of(g.parts.get("profile"))


def test_an_import_that_removes_duplicates_tells_the_parts(g, tmp_path):
    """``dedupe`` acts on the whole model, not on the file only."""
    path = tmp_path / "far.step"
    g.model.geometry.add_box(20, 0, 0, 1, 1, 1)
    g.model.io.save_step(str(path))
    g.model.queries.remove(1, recursive=True)
    _crossed_x(g)
    g.parts.import_step(path, label="far", dedupe=True)
    _z_half(g)
    _mesh(g)
    nodes, _ = _maps(g)
    assert nodes["a"] == _inside(_box(0, 0, 0))
    assert nodes["b"] == _inside(_box(.5, 0, 0))


@pytest.mark.parametrize("verb", ("translate", "remove", "fuse"))
def test_an_operation_that_does_not_synchronize(g, verb):
    _apart(g)
    if verb == "translate":
        for _ in range(2):
            g.model.transforms.translate(1, 0, 0, 1, sync=False)
        want = _box(0, 0, 2)
    elif verb == "remove":
        new = g.model.geometry.add_box(9, 0, 0, 1, 1, 1, sync=False)
        g.model.queries.remove(new, recursive=True, sync=False)
        want = _box(0, 0, 0)
    else:
        new = g.model.geometry.add_box(1, 0, 0, 1, 1, 1)
        g.model.boolean.fuse([1, 2], [new], dim=3, sync=False)
        want = _box(0, 0, 0, 2)
    gmsh.model.occ.synchronize()
    _mesh(g)
    nodes, _ = _maps(g)
    assert nodes["left"] == _inside(want)
    assert nodes["right"] == _inside(_box(5, 0, 0))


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


def test_a_removed_part_does_not_take_a_part_that_was_inside_it(g):
    for name, a in (("outer", 2), ("inner", .5)):
        with g.parts.part(name):
            g.model.geometry.add_box(0, 0, 0, a, a, a)
    g.model.queries.remove(1, recursive=True)
    assert g.parts._made_of(g.parts.get("inner")) == [(3, 2)]
    with pytest.raises(ValueError, match="^Target 'outer'"):
        g.parts._made_of(g.parts.get("outer"))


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


DIGS = {
    "stack": {"p": (0, 0, 0, 1, 1, 1), "q": (0, 0, 1, 1, 1, 1)},
    "between": {"a": (-1, 0, 0, 1, 1, 1), "p": (0, 0, 0, 1, 1, 1),
                "b": (1, 0, 0, 1, 1, 1)},
    "soil": {"soil": (0, 0, 0, 3, 3, 1), "p": (1, 1, 0, 1, 1, 1)},
    "cavity": {"soil": (0, 0, 0, 3, 3, 3), "p": (1, 1, 1, 1, 1, 1)},
    "footing": {"soil": (0, 0, 0, 3, 3, 1), "p": (1, 1, .5, 1, 1, .5)},
}


@pytest.mark.parametrize("n_parts", (0, 3))
@pytest.mark.parametrize("recursive", (False, True))
@pytest.mark.parametrize("join", ("fragment_all", "remove_duplicates"))
@pytest.mark.parametrize("dig", DIGS)
def test_the_faces_that_a_removed_solid_leaves(
        g, dig, join, recursive, n_parts):
    """An excavation: the walls belong to the soil too, and a support on the
    part that was there holds them.  The oracle is a group of its faces."""
    for name, box in DIGS[dig].items():
        with g.parts.part(name):
            g.model.geometry.add_box(*box)
    getattr(g.parts if join == "fragment_all" else g.model.queries, join)()
    x, y, z, *size = DIGS[dig]["p"]
    solid, = [t for t in _solids() if np.allclose(
        gmsh.model.occ.getCenterOfMass(3, t),
        np.array([x, y, z]) + np.array(size) / 2)
        and np.isclose(gmsh.model.occ.getMass(3, t), np.prod(size))]
    faces = gmsh.model.getBoundary([(3, solid)], oriented=False)
    g.model.queries.remove(solid, recursive=recursive)
    left = [t for d, t in faces if (d, t) in gmsh.model.getEntities()]
    assert left
    g.physical.add(2, left, name="Walls")
    _mesh(g, .5)
    if n_parts:
        g.mesh.partitioning.partition(n_parts)
    bound = []
    for target in ("p", "Walls"):
        g.constraints.clear()
        g.constraints.bc(target)
        bound.append(_bound(g.mesh.queries.get_fem_data())[0])
    assert bound[0] == bound[1]


def test_a_part_of_which_one_half_was_removed(g):
    """The cut face bounds the other half of the part: it is not a shape of
    its own, so the next slice() does not lose it."""
    _apart(g)
    _upper_half_away(g)
    g.model.geometry.slice(axis="x", offset=.5)
    _mesh(g)
    nodes, _ = _maps(g)
    assert nodes["left"] == _inside(_box(0, 0, 0, 1, 1, .5))


def test_a_removed_part_and_the_one_in_its_place(g):
    """The two solids overlap and are not joined."""
    for name, y in (("a", 0), ("b", .5)):
        with g.parts.part(name):
            g.model.geometry.add_box(0, y, 0, 1, 1, 1)
    faces = gmsh.model.getBoundary([(3, 1)], oriented=False)
    g.model.queries.remove(1)
    assert sorted(g.parts._made_of(g.parts.get("a"))) == sorted(faces)
    assert g.parts._made_of(g.parts.get("b")) == [(3, 2)]


@pytest.mark.parametrize("first", ("slice", "remove"))
def test_a_row_of_which_one_was_removed(g, first):
    """With a solid of the same shape that is not a part."""
    _row(g)
    g.model.geometry.add_box(6, 0, 0, 1, 1, 1)

    def remove():
        g.model.queries.remove(
            [t for t in _solids()
             if 2 < gmsh.model.occ.getCenterOfMass(3, t)[0] < 3],
            recursive=True)

    if first == "remove":
        remove()
    _z_half(g)
    if first == "slice":
        remove()
        g.model.geometry.remove_orphans()
    _mesh(g)
    nodes, _ = _maps(g)
    assert nodes["c0"] == _inside(_box(0, 0, 0))
    assert nodes["c2"] == _inside(_box(4, 0, 0))
    with pytest.raises(ValueError, match=(
            r"^Target 'c1': g.model.queries.remove\(\) left nothing")):
        nodes["c1"]


def test_a_part_without_its_geometry_does_not_spoil_the_others(g):
    _apart(g)
    g.model.queries.remove(2, recursive=True)
    _mesh(g)
    g.constraints.bc("left")
    fem = g.mesh.queries.get_fem_data()
    assert _bound(fem)[0] == _inside(_box(0, 0, 0))
    g.constraints.bc("right")
    with pytest.raises(ValueError, match=GONE):
        g.mesh.queries.get_fem_data()


GONE = r"^Target 'right': g.model.queries.remove\(\) left nothing"


@pytest.mark.parametrize("verb", (
    lambda g: g.loads.point.force("right", force=(0, 0, -1.)),
    lambda g: g.masses.point("right", mass=1.),
    lambda g: g.constraints.tie("left", "right"),
    lambda g: g.constraints.equal_dof("right", "left")),
    ids=("load", "mass", "tie", "equal_dof"))
def test_a_verb_on_a_removed_part_names_the_cause(g, verb):
    """Also when a new shape has the tag that the part had."""
    _apart(g)
    g.model.queries.remove(2, recursive=True)
    assert g.model.geometry.add_box(9, 0, 0, 1, 1, 1) == 2
    _mesh(g)
    verb(g)
    with pytest.raises(ValueError, match=GONE):
        g.mesh.queries.get_fem_data()


def test_an_edit_of_a_removed_part_does_not_act_on_a_new_shape(g):
    _apart(g)
    part = g.parts.get("right")
    g.model.queries.remove(2, recursive=True)
    new = g.model.geometry.add_box(9, 0, 0, 1, 1, 1)
    for verb in (lambda: part.edit.translate(1, 0, 0),
                 lambda: part.edit.copy(label="z"),
                 lambda: g.parts.fragment_pair("left", "right"),
                 lambda: g.parts.fuse_group(["left", "right"])):
        with pytest.raises(ValueError, match=GONE):
            verb()
    part.edit.delete()
    assert _solids() == [1, new] and set(g.parts.instances) == {"left"}
    assert gmsh.model.occ.getCenterOfMass(3, new)[0] == pytest.approx(9.5)


@pytest.mark.parametrize("order", ("ab", "ba"))
def test_delete_of_a_part_that_shares_a_solid(g, order):
    """The other part keeps the face where the solid was."""
    _crossed_x(g)
    g.parts.fragment_all()
    gone, stays = order
    g.parts.get(gone).edit.delete()
    g.model.geometry.remove_orphans()
    _mesh(g)
    nodes, _ = _maps(g)
    x = {"a": 0, "b": 1}[stays]
    assert set(nodes) == {stays}
    assert nodes[stays] == _inside(_box(x, 0, 0, .5))


# What apeGmsh does not know

DIRECT = {
    "fragment": lambda occ: occ.fragment(
        [(3, 1)], [(3, occ.addBox(-1, -1, .5, 3, 3, 2))]),
    "translate": lambda occ: occ.translate([(3, 1)], 0, 0, .5),
    "remove": lambda occ: occ.remove([(3, 1)]),
    # the box gets the tag of the part
    "another box": lambda occ: (
        occ.remove([(3, 1)], recursive=True), occ.addBox(0, 0, 0, 2, 1, 1)),
}


@pytest.mark.parametrize("after", (False, True), ids=("alone", "slice"))
@pytest.mark.parametrize("change", DIRECT)
def test_a_part_that_gmsh_changed_gives_the_nodes_in_its_box(
        g, change, after):
    """As on a model without a record, but with a warning.  An operation that
    comes after it does not take what has the tag now for the part."""
    _apart(g)
    DIRECT[change](gmsh.model.occ)
    gmsh.model.occ.synchronize()
    if after:
        g.model.geometry.slice(axis="x", offset=.5)
    g.model._metadata.clear()       # it has the tags of before too
    _mesh(g, dim=3)
    tags, xyz, _ = gmsh.model.mesh.getNodes()
    xyz = xyz.reshape(-1, 3)
    box = set(tags[((xyz > -1e-6) & (xyz < 1 + 1e-6)).all(axis=1)].tolist())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        nodes, faces = _maps(g)
        assert nodes["right"] == _inside(_box(5, 0, 0))
    with pytest.warns(PartShapeChangedWarning, match=(
            "^Target 'left': Volume 1 of the part changed.*physical group")):
        assert nodes["left"] == box
    with pytest.warns(PartShapeChangedWarning):
        g.parts._made_of(g.parts.get("left"))
    assert set(faces["left"].ravel().tolist()) <= box


def test_a_verb_on_a_part_that_gmsh_changed_warns_once(g):
    _apart(g)
    gmsh.model.occ.translate([(3, 1)], 0, 0, .5)
    gmsh.model.occ.synchronize()
    _mesh(g)
    g.constraints.bc("right")
    with warnings.catch_warnings():
        warnings.simplefilter("error", PartShapeChangedWarning)
        g.mesh.queries.get_fem_data()
    g.constraints.bc("left")
    with pytest.warns(PartShapeChangedWarning) as given:
        g.mesh.queries.get_fem_data()
    assert len([w for w in given if w.category is PartShapeChangedWarning]) == 1


def test_a_part_after_heal_shapes(g):
    """It makes the solids into faces and has no map of what it did."""
    _apart(g)
    g.model.io.heal_shapes()
    g.model.geometry.remove_orphans()
    _mesh(g, dim=2)
    want = _inside((2, (0, 0, 0, 1, 1, 1)))
    nodes, faces = _maps(g)
    with pytest.warns(PartShapeChangedWarning, match="heal_shapes"):
        assert nodes["left"] == want and want
    assert set(faces["left"].ravel().tolist()) == want


# g.model.queries.remove_duplicates()

SAME = {
    "overlap": lambda add: [add.add_box(x, 0, 0, 2, 1, 1) for x in (0, 1, 2.5)],
    "touch": lambda add: [add.add_box(0, 0, 0, 1, 1, 1),
                          add.add_box(1, 0, 0, 1, 1, 1),
                          add.add_box(0, 0, 1, 2, 1, 1)],
    "same": lambda add: [add.add_box(x, 0, 0, 1, 1, 1) for x in (0, 0, 5)],
    "one": lambda add: [add.add_box(0, 0, 0, 1, 1, 1)],
    "with a shell": lambda add: [
        add.add_box(0, 0, 0, 1, 1, 1), add.add_box(9, 9, 9, 1, 1, 1),
        add.add_rectangle(-1, -1, .5, 3, 3)],
    "round": lambda add: [add.add_cylinder(0, 0, 0, 0, 0, 2, 1),
                          add.add_cylinder(0, 0, 1, 0, 0, 2, .5),
                          add.add_sphere(0, 0, 3, .7)],
    "plates": lambda add: [add.add_rectangle(0, 0, 0, 2, 1),
                           add.add_rectangle(1, 0, 0, 2, 1),
                           add.add_rectangle(0, 0, 0, 1, 1)],
    "frame": lambda add: [
        add.add_line(add.add_point(*a), add.add_point(*b)) for a, b in (
            ((0, 0, 0), (1, 0, 0)), ((1, 0, 0), (1, 1, 0)),
            ((.5, -1, 0), (.5, 1, 0)))],
    "slab on columns": lambda add: [
        add.add_box(0, 0, 0, 4, 4, .3),
        *(add.add_line(add.add_point(1, 1, z), add.add_point(1, 1, z + 3))
          for z in (-3, 0)), add.add_rectangle(0, 0, .3, 4, 4)],
}


@pytest.mark.parametrize("model", SAME)
def test_remove_duplicates_is_that_of_gmsh(g, model):
    """The same shapes with the same tags."""
    occ, got = gmsh.model.occ, []
    for remove in (occ.removeAllDuplicates, g.model.queries.remove_duplicates):
        occ.remove(occ.getEntities(), recursive=True)
        occ.synchronize()
        g.model._metadata.clear()
        SAME[model](g.model.geometry)
        remove()
        occ.synchronize()
        got.append({e: np.round([
            *occ.getBoundingBox(*e), *(occ.getCenterOfMass(*e) if e[0] else ()),
            *([occ.getMass(*e)] if e[0] else ())], 6).tolist()
            for e in occ.getEntities()})
    assert got[0] == got[1] and got[0]
