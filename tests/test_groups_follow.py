"""A group, a label and a part follow their shape through a fragment (#3544).

Gmsh gives new tags to the faces, edges and points of what it fragments, and
tells only what became of the shapes in the call.  A name that was given before
it lost faces, or held some that were gone, and its load was too small.

The oracle is the shape as it was drawn.  Every shape here is a box, or a plate
or a bar, which are boxes with a thickness of 0.  So the size of its sides is
known, and an entity lies on one of them if the box of the entity does.  The
sides that a name held are divided by an operation, but they stay the same size.
"""
from __future__ import annotations

import itertools
import math
import random
import warnings

import gmsh
import numpy as np
import pytest

from apeGmsh.core._parts_fragmentation import UnregisteredPartEntityWarning
from tests.test_target_nodes_loads import _resolve

DOWN = (0., 0., -1.)


# ---------------------------------------------------------------------
# The oracle
# ---------------------------------------------------------------------

def _entities(dim=-1):
    return {(int(d), int(t)) for d, t in gmsh.model.getEntities(dim)}


def _size(entity):
    return abs(gmsh.model.occ.getMass(*entity)) if entity[0] else 1.


def _total(entities):
    return sum(map(_size, entities))


def _side_size(box, dim):
    """The volume, area or length of all the sides of *box* of dimension
    *dim*, or how many corners it has."""
    long = [c for c in box[3:] if c]
    return sum(math.prod(c) for c in itertools.combinations(long, dim)
               ) * 2 ** (len(long) - dim)


def _on_a_side(entity, box):
    """Whether *entity* lies on a side of *box* of the same dimension."""
    at = gmsh.model.occ.getBoundingBox(*entity)
    ends = 0
    for low, high, x, dx in zip(at[:3], at[3:], box[:3], box[3:]):
        if low < x - 1e-5 or high > x + dx + 1e-5:
            return False
        ends += dx > 0 and high - low < 1e-5 and min(
            abs(low - x), abs(low - x - dx)) < 1e-5
    return ends >= sum(c > 0 for c in box[3:]) - entity[0]


def _closure(entities):
    """*entities* and what bounds them."""
    out, front = set(entities), set(entities)
    while front:
        front = {(d - 1, int(b)) for d, t in front if d
                 for b in gmsh.model.getAdjacencies(d, t)[1]} - out
        out |= front
    return out


def _draw(g, box):
    add = g.model.geometry
    x, y, z, dx, dy, dz = box
    if dx and dy and dz:
        return 3, add.add_box(*box)
    if dx and dy:
        return 2, add.add_rectangle(x, y, z, dx, dy)
    return 1, add.add_line(add.add_point(x, y, z),
                           add.add_point(x + dx, y + dy, z + dz))


def _draw_named(g, boxes):
    """Draw *boxes* as the parts A, B, ..., with a group and a label for the
    sides of each dimension."""
    shapes = {}
    for who, box in zip("ABCD", boxes):
        with g.parts.part(who):
            shapes[who] = _draw(g, box)
        for dim in range(4):
            tags = [t for d, t in _closure([shapes[who]]) if d == dim]
            if tags:
                g.physical.add(dim, tags, name=f"g{who}{dim}")
                g.labels.add(dim, tags, f"l{who}{dim}")
    return shapes


def _held(g, who, dim):
    """What the group, the label and the part have of dimension *dim*."""
    group = g.physical.get_tag(dim, f"g{who}{dim}")
    return {
        "group": list(g.physical.get_entities(dim, group)),
        "label": list(g.labels.entities(f"l{who}{dim}", dim=dim)),
        "part": list(g.parts.get(who).entities[dim])}


def _check(g, who, box, *, apart=False, kept=()):
    """The names of *who* have its sides, and nothing else.

    With *apart*, two shapes can have come apart at a joint, because one of
    them was cut alone.  The part has the side that bounds its own body.  A
    group cannot always tell, but it has one of the two.

    *kept* is what the part has beside the pieces, for its nodes."""
    top = sum(c > 0 for c in box[3:])
    body = [(top, t) for t in g.parts.get(who).entities[top]]
    # Its nodes are those of the shapes that it is made of.
    assert set(g.parts._made_of(g.parts.get(who))) == {*body, *kept}
    of_body = _closure(body)
    for dim in range(top, -1, -1):
        held = _held(g, who, dim)
        for kind, tags in held.items():
            entities = {(dim, int(t)) for t in tags}
            what = f"{kind} {who}, dimension {dim}"
            assert len(entities) == len(tags), what
            assert entities <= _entities(), what
            assert entities <= of_body or apart and kind != "part", what
            assert all(_on_a_side(e, box) for e in entities), what
            assert _total(entities) == pytest.approx(
                _side_size(box, dim)), what
        assert set(held["group"]) == set(held["label"])


def _check_model():
    """Gmsh has the shapes of OCC, at the same places.  It meshes its own."""
    occ = gmsh.model.occ
    assert _entities() == {(int(d), int(t)) for d, t in occ.getEntities()}
    for e in _entities():
        np.testing.assert_allclose(
            gmsh.model.getBoundingBox(*e), occ.getBoundingBox(*e), atol=1e-3)


@pytest.fixture
def silent():
    """No warning, except of shapes that no part has."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.simplefilter("ignore", UnregisteredPartEntityWarning)
        yield


# ---------------------------------------------------------------------
# Every operation on every pair
# ---------------------------------------------------------------------

PAIRS = {
    "stacked": ((0, 0, 0, 1, 1, 1), (0, 0, 1, 1, 1, .25)),
    "smaller-on-larger": ((0, 0, 0, 2, 2, 1), (.5, .5, 1, 1, 1, 1)),
    "overlapping": ((0, 0, 0, 1, 1, 1), (.5, .3, .2, 1, 1, 1)),
    "plates": ((0, 0, 0, 1, 1, 0), (1, 0, 0, .5, 1, 0)),
    "plates-over": ((0, 0, 0, 2, 2, 0), (1, 1, 0, 2, 2, 0)),
    "frame": ((0, 0, 0, 4, 0, 0), (2, 0, 0, 0, 0, 3)),
    "bar-in-slab": ((0, 0, 0, 4, 4, 0), (1, 1, 0, 2, 0, 0)),
    "bar-in-solid": ((0, 0, 0, 4, 2, 1), (.3, 1, .5, 3.4, 0, 0)),
    "plate-in-solid": ((0, 0, 0, 4, 2, 1), (.5, .5, .5, 3, 1, 0)),
    "plate-on-solid": ((0, 0, 0, 2, 2, 1), (.5, .5, 1, 1, 1, 0)),
}


def _joined(then):
    def do(g, a, b):
        g.parts.fragment_all()
        then(g, a, b)
    return do


OPERATIONS = {
    "fragment_all": lambda g, a, b: g.parts.fragment_all(),
    "fragment_all-dim": lambda g, a, b: g.parts.fragment_all(
        dim=max(a, b)[0]),
    "fragment_pair": lambda g, a, b: g.parts.fragment_pair("A", "B"),
    "boolean.fragment": lambda g, a, b: g.model.boolean.fragment(
        [a], [b], dim=a[0]),
    "make_conformal": lambda g, a, b: g.model.queries.make_conformal(),
    "remove_duplicates": lambda g, a, b: g.model.queries.remove_duplicates(),
    "slice": lambda g, a, b: g.model.geometry.slice(axis="x", offset=.4),
    "slice-one": lambda g, a, b: g.model.geometry.slice(
        [a[1]], axis="x", offset=.4, dim=a[0]),
    "fragment_all-twice": _joined(lambda g, a, b: g.parts.fragment_all()),
    "joined-slice": _joined(lambda g, a, b: g.model.geometry.slice(
        axis="x", offset=.4)),
    "joined-slice-one": _joined(lambda g, a, b: g.model.geometry.slice(
        f"lA{a[0]}", axis="x", offset=.4, dim=a[0])),
    "joined-slice-other": _joined(lambda g, a, b: g.model.geometry.slice(
        f"lB{b[0]}", axis="x", offset=2., dim=b[0])),
    "cut_by_plane": lambda g, a, b: g.model.geometry.cut_by_plane(
        [a[1]], g.model.geometry.add_axis_cutting_plane("x", offset=.4),
        keep_plane=False),
    "cut_by_surface": lambda g, a, b: g.model.geometry.cut_by_surface(
        [a[1]], g.model.geometry.add_rectangle(-9, -9, .4, 20, 20),
        keep_surface=False),
}


@pytest.mark.parametrize("operation", OPERATIONS)
@pytest.mark.parametrize("pair", PAIRS)
def test_every_name_has_the_sides_that_were_drawn(g, pair, operation, silent):
    a, b = _draw_named(g, PAIRS[pair]).values()
    if operation.startswith("cut_by") and a[0] < 3:
        pytest.skip("cuts solids only")
    if operation == "joined-slice-other" and PAIRS[pair][1][0] >= 2:
        pytest.skip("the plane does not meet it")
    with warnings.catch_warnings():
        if operation == "joined-slice-other":   # it can miss the smaller one
            warnings.simplefilter("ignore", UserWarning)
        OPERATIONS[operation](g, a, b)
    _check_model()
    for who, box in zip("AB", PAIRS[pair]):
        _check(g, who, box)


def test_bent_sides(g, silent):
    """A post on a slab, cut lengthwise and across."""
    add = g.model.geometry
    slab = add.add_box(0, 0, 0, 2, 2, 1)
    post = add.add_cylinder(1, 1, 1, 0, 0, 1, .4)
    wall = [t for d, t in _closure([(3, post)]) if d == 2
            and _size((d, t)) == pytest.approx(.8 * math.pi)]
    foot = [t for d, t in _closure([(3, post)]) if d == 2
            and gmsh.model.occ.getCenterOfMass(d, t)[2] == pytest.approx(1)]
    g.labels.add(2, wall, "wall")
    g.labels.add(2, foot, "foot")
    g.labels.add(2, [t for d, t in _closure([(3, slab)]) if d == 2], "slab")
    for step in (g.parts.fragment_all, lambda: add.slice(axis="x", offset=1.),
                 lambda: add.slice(axis="z", offset=1.5)):
        step()
        for name, area in (("wall", .8 * math.pi), ("foot", .16 * math.pi),
                           ("slab", 16)):
            assert _total((2, t) for t in g.labels.entities(name, dim=2)) \
                == pytest.approx(area)


# ---------------------------------------------------------------------
# Random models: joined, and then one shape alone is changed
# ---------------------------------------------------------------------

def _state(g):
    """Every entity with its place, and what every label has."""
    return ({e: tuple(round(c, 6) + 0. for c in
                      gmsh.model.occ.getBoundingBox(*e)) for e in _entities()},
            {n: sorted(g.labels.entities(n, dim=d))
             for d in range(4) for n in g.labels.get_all(dim=d)})


# The last four are of a longer run, and each found a fault of its own.
@pytest.mark.parametrize("seed", (*range(60), 383, 821, 1530, 1695))
def test_one_of_several_joined_shapes_is_changed(g, seed):
    """Boxes, plates and bars on a grid, so that they touch, overlap and lie in
    each other.  A call can refuse, and then it changes nothing."""
    r = random.Random(seed)

    def half(a, b):
        return r.randint(a, b) / 2

    kinds = r.choice(("BBPL", "B", "PPL"))
    boxes = []
    for i in range(r.randint(2, 4)):
        kind = r.choice(kinds) if i else kinds[0]
        boxes.append((
            half(0, 4), half(0, 4), half(0, 3) if "B" in kinds else 0.,
            half(2, 4), half(2, 4) if kind in "BP" else 0,
            half(1, 3) if kind == "B" else 0))
    shapes = _draw_named(g, boxes)
    warnings.simplefilter("ignore", UserWarning)
    r.choice((g.parts.fragment_all, g.model.queries.make_conformal))()
    for _ in range(3):
        who = r.choice(sorted(shapes))
        dim = shapes[who][0]
        one = r.choice(sorted(g.parts.get(who).entities[dim]))
        x, y = half(0, 5) + .27, half(0, 5) + .27
        z = gmsh.model.occ.getCenterOfMass(dim, one)[2]
        if r.random() < .5:
            g.model.geometry.slice([one], axis="x", offset=x, dim=dim)
        else:
            tool = _draw(g, ((x, y, z - .1, 1.1, 1.3, .9), (
                x, y, z, 1.1, 1.3, 0), (x, 0, z, 0, 6, 0))[3 - dim])
            g.model.sync()
            before = _state(g)
            try:
                g.model.boolean.fragment(
                    [(dim, one)], [tool], dim=dim, cleanup_free=False)
            except ValueError as refusal:
                assert "lies in or on" in str(refusal)
                assert _state(g) == before
                g.model.queries.remove([tool], recursive=True)
        _check_model()
        for name, box in zip("ABCD", boxes):
            _check(g, name, box, apart=True)


# ---------------------------------------------------------------------
# Loads
# ---------------------------------------------------------------------

@pytest.mark.parametrize("n_parts", (0, 1, 2, 6))
@pytest.mark.parametrize("operation", (
    "fragment_all", "boolean.fragment", "remove_duplicates", "joined-slice"))
def test_a_load_on_a_name_from_before_is_on_all_its_sides(
        g, operation, n_parts):
    boxes = PAIRS["stacked"]
    shapes = _draw_named(g, boxes)
    OPERATIONS[operation](g, *shapes.values())
    g.mesh.sizing.set_global_size(.4)
    g.mesh.generation.generate(dim=3)
    if n_parts:
        g.mesh.partitioning.partition(n_parts)
    for who, box in zip("AB", boxes):
        for dim, verb in ((2, "surface.traction-tributary"),
                          (1, "line-consistent"), (3, "gravity-tributary")):
            for target in ({"pg": f"g{who}{dim}"}, {"label": f"l{who}{dim}"},
                           {"target": who}):
                nodes, _ = _resolve(g, verb, target)
                np.testing.assert_allclose(
                    sum(nodes.values())[:3], (0, 0, -_side_size(box, dim)),
                    atol=1e-9, err_msg=f"{verb} on {target}")


def test_gravity_counts_the_overlap_of_a_part_once(g):
    """Two boxes of one part share half of their volume."""
    with g.parts.part("P"):
        g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
        g.model.geometry.add_box(.5, 0, 0, 1, 1, 1)
    g.parts.fragment_all()
    g.mesh.sizing.set_global_size(.5)
    g.mesh.generation.generate(dim=3)
    nodes, _ = _resolve(g, "gravity-tributary", {"target": "P"})
    np.testing.assert_allclose(
        sum(nodes.values())[:3], (0, 0, -1.5), atol=1e-9)


def test_a_load_on_a_removed_part_does_not_load_its_successor(g):
    """The new box gets the tag of the one that was removed."""
    with g.parts.part("P"):
        old = g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
    g.model.queries.remove(old, recursive=True)
    assert g.model.geometry.add_box(5, 0, 0, 1, 1, 1) == old
    g.mesh.sizing.set_global_size(.6)
    g.mesh.generation.generate(dim=3)
    for verb in ("surface.traction-tributary", "gravity-tributary"):
        with pytest.raises(ValueError, match="left nothing of the part"):
            _resolve(g, verb, {"target": "P"})


# ---------------------------------------------------------------------
# A shape that lies in or on another one
# ---------------------------------------------------------------------

GUESTS = {
    "bar-in": (1, 1, 2, 2, 0, 0), "plate-in": (1, 1, 2, 2, 2, 0),
    "bar-on": (1, 1, 4, 2, 0, 0), "plate-on": (1, 1, 4, 2, 2, 0)}


@pytest.mark.parametrize("guest", GUESTS.values(), ids=GUESTS)
@pytest.mark.parametrize("how", ("slice", "fragment"))
def test_a_guest_that_is_cut_alone_stays_joined(g, guest, how):
    """There is one guest in two pieces, and not the old one beside them, and
    the solid shares its nodes."""
    host = (0, 0, 0, 4, 4, 4)
    dim = _draw_named(g, (host, guest))["B"][0]
    g.parts.fragment_all()
    if how == "slice":
        g.model.geometry.slice("lB%d" % dim, axis="x", offset=2., dim=dim)
        assert len(g.parts.get("B").entities[dim]) == 2
    else:
        line = _draw(g, (2, .5, guest[2], 0, 1, 0))
        g.model.boolean.fragment(
            f"lB{dim}", [line], dim=dim, cleanup_free=False)
    _check_model()
    _check(g, "A", host)
    _check(g, "B", guest)
    faces = [e for e in _entities(2)]
    assert _total(faces) == pytest.approx(
        96 + (4 if dim == 2 and guest[2] == 2 else 0))
    g.mesh.sizing.set_global_size(.8)
    g.mesh.generation.generate(dim=3)
    solid = {int(n) for t in g.parts.get("A").entities[3]
             for block in gmsh.model.mesh.getElements(3, t)[2] for n in block}
    own = {int(n) for t in g.parts.get("B").entities[dim]
           for n in gmsh.model.mesh.getNodes(dim, t, True)[0]}
    assert own and own <= solid


def _standing(x, y, z, dy, dz):
    """A plate in the plane *x*."""
    occ = gmsh.model.occ
    t = occ.addRectangle(0, 0, 0, dz, dy)
    occ.rotate([(2, t)], 0, 0, 0, 0, 1, 0, -math.pi / 2)
    occ.translate([(2, t)], x, y, z)
    occ.synchronize()
    return 2, t


@pytest.mark.parametrize("tool", ((2, -1, -1, 9, 9), (2, 1, 1, 2, 3)),
                         ids=("through-the-solid", "to-the-joint"))
def test_a_tool_that_would_divide_another_solid_is_refused(g, tool, silent):
    """A plate in a solid under another one.  The tool divides the solid, or
    the face that it shares with the other one."""
    boxes = (0, 0, 0, 4, 4, 4), (1, 1, 2, 2, 2, 0), (0, 0, 4, 4, 4, 4)
    _draw_named(g, boxes)
    g.parts.fragment_all()
    solid, = g.parts.get("A").entities[3]
    tool = _standing(*tool)
    before = _state(g)
    with pytest.raises(ValueError, match=(
            rf"^g\.model\.boolean\.fragment\(\): .* \(3, {solid}\)")):
        g.model.boolean.fragment("lB2", [tool], dim=2, cleanup_free=False)
    assert _state(g) == before
    _check_model()
    # What the message says: the solids in the call as well.
    g.model.boolean.fragment(
        ["lB2", "lA3", "lC3"], [tool], dim=2, cleanup_free=False)
    _check_model()
    for who, box in zip("ABC", boxes):
        _check(g, who, box)


# ---------------------------------------------------------------------
# The same with nothing named: a model can get its names after the cuts
# ---------------------------------------------------------------------

@pytest.mark.parametrize("guest", GUESTS.values(), ids=GUESTS)
@pytest.mark.parametrize("how", ("slice", "fragment"))
def test_a_guest_without_a_name_stays_joined(g, guest, how):
    host = (0, 0, 0, 4, 4, 4)
    shapes = [_draw(g, box) for box in (host, guest)]
    dim = shapes[1][0]
    g.model.sync()
    g.parts.fragment_all()
    one, = (e for e in _entities(dim) if _on_a_side(e, guest))
    if how == "slice":
        g.model.geometry.slice([one[1]], axis="x", offset=2., dim=dim)
    else:
        line = _draw(g, (2, .5, guest[2], 0, 3, 0))
        g.model.sync()
        g.model.boolean.fragment([one], [line], dim=dim, cleanup_free=False)
    _check_model()
    pieces = [e for e in _entities(dim) if _on_a_side(e, guest)]
    assert _total(pieces) == pytest.approx(2 * dim)
    assert len(pieces) == 2
    solid, = _entities(3)
    g.mesh.sizing.set_global_size(.8)
    g.mesh.generation.generate(dim=3)
    of_solid = {int(n) for block in gmsh.model.mesh.getElements(*solid)[2]
                for n in block}
    for piece in pieces:
        own = {int(n) for n in gmsh.model.mesh.getNodes(*piece, True)[0]}
        assert own and own <= of_solid


def test_a_tool_that_would_divide_a_solid_is_refused_without_names(g):
    host, guest = (0, 0, 0, 4, 4, 4), (1, 1, 2, 2, 2, 0)
    solid, plate = (_draw(g, box) for box in (host, guest))
    g.model.sync()
    g.parts.fragment_all()
    solid, = _entities(3)
    plate, = (e for e in _entities(2) if _on_a_side(e, guest))
    tool = _standing(2, -1, -1, 9, 9)
    before = _state(g)
    with pytest.raises(ValueError, match=(
            rf"^g\.model\.boolean\.fragment\(\): .* \(3, {solid[1]}\)")):
        g.model.boolean.fragment([plate], [tool], dim=2, cleanup_free=False)
    assert _state(g) == before
    _check_model()
    g.model.boolean.fragment(
        [plate, solid], [tool], dim=2, cleanup_free=False)
    _check_model()
    assert len(_entities(3)) == 2
    assert _total(e for e in _entities(2) if _on_a_side(e, guest)) \
        == pytest.approx(4)


@pytest.mark.parametrize("seed", range(25))
def test_a_name_elsewhere_does_not_change_the_model(g, seed):
    """Joined shapes, and then single ones are changed: with nothing named the
    same shapes come out, and the same calls refuse, as with a label on a box
    that is far away."""
    def build(named):
        r = random.Random(seed)

        def half(a, b):
            return r.randint(a, b) / 2

        def places():
            return sorted((e[0], *(round(c, 4) + 0. for c in
                                   gmsh.model.occ.getBoundingBox(*e)),
                           round(_size(e), 4)) for e in _entities())

        gmsh.clear()
        g.model._metadata.clear()
        for i in range(r.randint(2, 4)):
            kind = r.choice("BBPL") if i else "B"
            _draw(g, (half(0, 4), half(0, 4), half(0, 3),
                      half(2, 4), half(2, 4) if kind in "BP" else 0,
                      half(1, 3) if kind == "B" else 0))
        far = g.model.geometry.add_box(90, 0, 0, 1, 1, 1)
        g.model.sync()
        if named:
            g.labels.add(3, [far], "far")
        g.parts.fragment_all()
        steps = [places()]
        for _ in range(3):
            # by place, because the tags need not be the same
            dim, one = r.choice(sorted(
                (e for e in _entities() if e[0] and (
                    e[0] > 1 or not len(gmsh.model.getAdjacencies(*e)[0]))
                 and gmsh.model.occ.getCenterOfMass(*e)[0] < 80),
                key=lambda e: (e[0], *(round(c, 4) + 0. for c in (
                    *gmsh.model.occ.getBoundingBox(*e), _size(e))))))
            x, y = half(0, 5) + .27, half(0, 5) + .27
            z = gmsh.model.occ.getCenterOfMass(dim, one)[2]
            if r.random() < .5:
                g.model.geometry.slice([one], axis="x", offset=x, dim=dim)
            else:
                tool = _draw(g, ((x, y, z - .1, 1.1, 1.3, .9), (
                    x, y, z, 1.1, 1.3, 0), (x, 0, z, 0, 6, 0))[3 - dim])
                g.model.sync()
                try:
                    g.model.boolean.fragment(
                        [(dim, one)], [tool], dim=dim, cleanup_free=False)
                except ValueError as refusal:
                    assert "lies in or on" in str(refusal)
                    steps.append("refused")
            _check_model()
            steps.append(places())
        return steps

    warnings.simplefilter("ignore", UserWarning)
    assert build(named=False) == build(named=True)


@pytest.mark.parametrize("pair", ("stacked", "smaller-on-larger", "plates",
                                  "bar-in-solid", "plate-on-solid"))
def test_make_conformal_without_names_leaves_a_model_that_meshes(g, pair):
    """It gives Gmsh the shapes together with their sides.  Gmsh then had the
    old sides of a shape that kept its tag, and what came next raised."""
    for box in PAIRS[pair]:
        _draw(g, box)
    g.model.sync()
    g.model.queries.make_conformal()
    _check_model()
    dim, box = max((sum(c > 0 for c in box[3:]), box) for box in PAIRS[pair])
    one = min(e for e in _entities(dim) if _on_a_side(e, box))
    middle = gmsh.model.occ.getCenterOfMass(*one)[0]
    g.model.geometry.slice([one[1]], axis="x", offset=middle, dim=dim)
    _check_model()
    g.mesh.sizing.set_global_size(.5)
    g.mesh.generation.generate(dim=dim)


def test_the_joint_of_a_solid_that_is_cut_alone_is_held_once(g, silent):
    """A group of all 11 faces of two joined cubes.  The joint is one face on
    the upper cube, and two on the lower one, which is cut."""
    _draw_named(g, PAIRS["stacked"])
    g.parts.fragment_all()
    faces = [t for _, t in _entities(2)]
    g.labels.add(2, faces, "all")
    area = _total((2, t) for t in faces)
    g.model.geometry.slice("lA3", axis="x", offset=.4)
    assert _total((2, t) for t in g.labels.entities("all", dim=2)) \
        == pytest.approx(area)


def test_a_line_on_an_edge_that_is_not_cut_stays_apart(g, silent):
    add = g.model.geometry
    plate = add.add_rectangle(0, 0, 0, 4, 4)
    edge, = (t for d, t in _entities(1)
             if gmsh.model.occ.getCenterOfMass(d, t)[1] == 0)
    bar = _draw(g, (0, 0, 0, 4, 0, 0))[1]
    g.labels.add(1, [bar], "bar")
    g.labels.add(1, [edge], "edge")
    g.model.boolean.fragment(
        [plate], [add.add_rectangle(1, 1, 0, 1, 1)], dim=2)
    assert g.labels.entities("bar", dim=1) == [bar]
    assert len(g.labels.entities("edge", dim=1)) == 1
    assert g.labels.entities("edge", dim=1) != [bar]


# ---------------------------------------------------------------------
# What else the call must leave as it is
# ---------------------------------------------------------------------

@pytest.mark.parametrize("sync", (True, False))
@pytest.mark.parametrize("keep", ("object", "tool"))
def test_an_input_that_the_call_keeps(g, keep, sync):
    """The solid stays, and its pieces lie at the same place.  Its names go to
    the pieces, so a load is not there twice.  Its part gives the nodes of
    both."""
    a, b = _draw_named(g, PAIRS["overlapping"]).values()
    g.model.boolean.fragment(
        [a], [b], cleanup_free=False, sync=sync, **{f"remove_{keep}": False})
    g.model.sync()
    kept = a if keep == "object" else b
    assert kept in _entities()
    for who, box in zip("AB", PAIRS["overlapping"]):
        _check(g, who, box, kept=[kept] * (who == "AB"[keep == "tool"]))
        assert kept[1] not in g.parts.get(who).entities[3]


def test_a_surface_that_a_cut_keeps(g, silent):
    """The solid stands with an edge on a slab, so it is joined to the slab
    again.  The surface also crosses the slab and must not divide it."""
    occ = gmsh.model.occ
    slab = g.model.geometry.add_box(0, 0, 0, 4, 4, 1, label="slab")
    roof = occ.addBox(0, 0, 0, 1, 2, 1)
    occ.rotate([(3, roof)], 0, 0, 0, 0, 1, 0, math.pi / 4)
    occ.translate([(3, roof)], 1.5, 1, 1 + math.sqrt(.5))
    occ.synchronize()
    g.labels.add(3, [roof], "roof")
    g.labels.add(2, [t for d, t in _closure([(3, slab)]) if d == 2], "faces")
    g.parts.fragment_all()
    surface = occ.addRectangle(-1, -1, 0, 8, 8)
    occ.rotate([(2, surface)], 0, 0, 0, 1, 0, 0, math.pi / 2)
    occ.translate([(2, surface)], 0, 2, 0)
    occ.synchronize()
    assert len(g.model.geometry.cut_by_surface("roof", surface)) == 2
    assert (2, surface) in _entities()
    assert len(g.labels.entities("slab", dim=3)) == 1
    assert _total((2, t) for t in g.labels.entities("faces", dim=2)) \
        == pytest.approx(48)


@pytest.mark.parametrize("operation", ("fragment_all", "remove_duplicates"))
def test_a_shape_that_did_not_change_keeps_its_mesh_settings(g, operation):
    """Also an L with a shape in its corner: that one is in the box of the L,
    but not in the L."""
    occ = gmsh.model.occ
    ell, _ = occ.cut([(2, occ.addRectangle(0, 0, 0, 2, 2))],
                     [(2, occ.addRectangle(1, 1, 0, 5, 5))])
    occ.synchronize()
    g.labels.add(2, [ell[0][1]], "ell")
    g.model.geometry.add_rectangle(1.2, 1.2, 0, .5, .5, label="corner")
    g.parts.fragment_all()
    gmsh.model.mesh.setRecombine(*ell[0])
    OPERATIONS[operation](g, None, None)
    g.mesh.sizing.set_global_size(.3)
    g.mesh.generation.generate(dim=2)
    quadrangles, triangles = 3, 2
    for name, kind in (("ell", quadrangles), ("corner", triangles)):
        tag, = g.labels.entities(name, dim=2)
        assert list(gmsh.model.mesh.getElementTypes(2, tag)) == [kind]


def test_a_shape_of_the_built_in_kernel_stays_in_its_part(g, silent):
    geo = gmsh.model.geo
    line = geo.addLine(geo.addPoint(9, 0, 0, tag=901),
                       geo.addPoint(10, 0, 0, tag=902), tag=901)
    geo.synchronize()
    a, b = (_draw(g, box) for box in PAIRS["stacked"])
    g.model.sync()
    g.parts.register("P", [a, (1, line)])
    g.model.boolean.fragment([a], [b])
    assert g.parts.get("P").entities[1] == [line]


def test_a_part_that_is_a_face_follows_it(g, silent):
    """... through a fragment and then a slice."""
    slab = (0, 0, 0, 2, 2, 1)
    for box in (slab, (.5, .5, 1, 1, 1, 1)):
        _draw(g, box)
    g.model.sync()
    top, = (e for e in _entities(2)
            if gmsh.model.occ.getCenterOfMass(*e) == pytest.approx((1, 1, 1))
            and _size(e) == pytest.approx(4))
    g.parts.register("F", [top])
    g.parts.fragment_all()
    g.model.geometry.slice(axis="x", offset=.8)
    face = g.parts.get("F")
    for entities in (g.parts._made_of(face),
                     [(2, t) for t in face.entities[2]]):
        assert _total(entities) == pytest.approx(4)
        assert all(_on_a_side(e, slab) for e in entities)


def test_an_import_has_its_own_pieces_only(g, tmp_path):
    """``dedupe=True`` joins the imported box to one that it touches."""
    under, over = PAIRS["stacked"]
    path = str(tmp_path / "box.step")
    box = _draw(g, over)
    g.model.sync()
    gmsh.write(path)
    g.model.queries.remove([box], recursive=True)
    with g.parts.part("old"):
        _draw(g, under)
    new = g.parts.import_step(path, label="new", dedupe=True)
    for part, box in ((g.parts.get("old"), under), (new, over)):
        for dim in range(4):
            entities = [(dim, t) for t in part.entities[dim]]
            assert _total(entities) == pytest.approx(_side_size(box, dim))
            assert all(_on_a_side(e, box) for e in entities)
    assert len(_entities(2)) == 11


@pytest.mark.parametrize("pair", PAIRS)
def test_a_model_without_names_gets_the_tags_of_gmsh(g, pair):
    """The call is then the plain one."""
    def draw():
        shapes = [_draw(g, box) for box in PAIRS[pair]]
        g.model.sync()
        return shapes

    def places():
        return {e: tuple(round(c, 5) + 0. for c in
                         gmsh.model.occ.getBoundingBox(*e))
                for e in _entities()}

    draw()
    tops = [e for d in (3, 2, 1) for e in sorted(_entities(d))]
    gmsh.model.occ.fragment(tops[:1], tops[1:])
    gmsh.model.occ.synchronize()
    want = places()
    gmsh.clear()
    g.model._metadata.clear()
    draw()
    g.parts.fragment_all()
    assert places() == want
