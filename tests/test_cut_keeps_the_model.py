"""slice(), cut_by_plane() and cut_by_surface() leave what they do not cut (#3552).

The oracle is what was drawn: the volume, area or length of the entities that
lie in the box of each shape, and their centre.
"""
from __future__ import annotations

import gmsh
import numpy as np
import pytest

#: The target, and what stands on it, beside it and far from it.
PEDESTAL = (1, 1, 0, 3, 3, 1.5)
OTHERS = {
    "block": (3, (3, 1, 0, 4, 3, 1.5)),
    "slab": (2, (0, 0, 1.5, 4, 4, 1.5)),
    "roof": (2, (0, 0, 2.5, 4, 4, 2.5)),
    "column": (1, (2, 2, 1.5, 2, 2, 2.5)),
    "beam": (1, (0, 2, 1.5, 4, 2, 1.5)),
    "brace": (1, (0, 0, 1.5, 0, 0, 2.2)),
}


def _draw(g, dim, box):
    x, y, z, a, b, c = box
    add = g.model.geometry
    if dim == 3:
        return add.add_box(x, y, z, a - x, b - y, c - z)
    if dim == 2:
        return add.add_rectangle(x, y, z, a - x, b - y)
    return add.add_line(add.add_point(x, y, z), add.add_point(a, b, c))


def _raw(dim, box):
    """The same with gmsh only."""
    x, y, z, a, b, c = box
    occ = gmsh.model.occ
    if dim == 3:
        return occ.addBox(x, y, z, a - x, b - y, c - z)
    if dim == 2:
        return occ.addRectangle(x, y, z, a - x, b - y)
    return occ.addLine(occ.addPoint(x, y, z), occ.addPoint(a, b, c))


def _size(entities):
    """Their volume, area or length, and centre."""
    sizes = [gmsh.model.occ.getMass(*e) for e in entities]
    centres = [gmsh.model.occ.getCenterOfMass(*e) for e in entities]
    return (round(sum(sizes), 6), *np.round(
        np.average(centres, axis=0, weights=sizes), 6) + 0.)


def _lying_in(dim, box):
    e = 1e-3
    gmsh.model.occ.synchronize()
    return gmsh.model.getEntitiesInBoundingBox(
        *np.subtract(box[:3], e), *np.add(box[3:], e), dim)


def _drawn(dim, box):
    side = np.subtract(box[3:], box[:3])
    return (float(np.prod(side[side > 0])), *np.add(box[:3], box[3:]) / 2)


def _pedestal():
    return [t for _, t in _lying_in(3, PEDESTAL)]


CUTS = {
    "slice": lambda g, axis, at: g.model.geometry.slice(
        _pedestal(), axis=axis, offset=at),
    "cut_by_plane": lambda g, axis, at: g.model.geometry.cut_by_plane(
        _pedestal(), g.model.geometry.add_axis_cutting_plane(axis, offset=at),
        keep_plane=False),
    "cut_by_surface": lambda g, axis, at: g.model.geometry.cut_by_surface(
        _pedestal(), g.model.geometry.add_axis_cutting_plane(axis, offset=at),
        keep_surface=False),
}
CUTS["cut_by_plane, plane kept"] = lambda g, axis, at: (
    g.model.geometry.cut_by_plane(
        _pedestal(), g.model.geometry.add_axis_cutting_plane(axis, offset=at)))


def _raw_fragment(g):
    ents = [e for d in (3, 2, 1) for e in gmsh.model.occ.getEntities(d)]
    gmsh.model.occ.fragment(ents[:1], ents[1:])
    gmsh.model.occ.synchronize()


JOINTS = {
    "none": lambda g: None,
    "fragment_all": lambda g: g.parts.fragment_all(),
    "make_conformal": lambda g: g.model.queries.make_conformal(
        dims=[2, 3]),
    "remove_duplicates": lambda g: g.model.queries.remove_duplicates(),
    "gmsh": _raw_fragment,
}


def _as_parts(g, tmp_path):
    for name, (dim, box) in OTHERS.items():
        with g.parts.part(name):
            _draw(g, dim, box)


def _as_shapes(g, tmp_path):
    for dim, box in OTHERS.values():
        _draw(g, dim, box)


def _with_gmsh(g, tmp_path):
    for dim, box in OTHERS.values():
        _raw(dim, box)


def _imported(g, tmp_path):
    here = gmsh.model.getCurrent()
    gmsh.model.add("file")
    for dim, box in OTHERS.values():
        _raw(dim, box)
    gmsh.model.occ.synchronize()
    path = str(tmp_path / "others.step")
    gmsh.write(path)
    gmsh.model.remove()
    gmsh.model.setCurrent(here)
    g.model.io.load_step(path)


MADE = {"parts": _as_parts, "shapes": _as_shapes, "gmsh": _with_gmsh,
        "import": _imported}


def _model(g, tmp_path, made, joint):
    with g.parts.part("pedestal"):
        _draw(g, 3, PEDESTAL)
    MADE[made](g, tmp_path)
    g.model.sync()
    JOINTS[joint](g)


def _assert_all_there(names=tuple(OTHERS)):
    for name in names:
        dim, box = OTHERS[name]
        found = _lying_in(dim, box)
        free = [e for e in found if not len(gmsh.model.getAdjacencies(*e)[0])]
        # the top of a pedestal that is not joined to the slab lies in it too
        assert pytest.approx(_drawn(dim, box)) in (
            _size(found), _size(free or found)), name


@pytest.mark.parametrize("cut", CUTS)
@pytest.mark.parametrize("joint", JOINTS)
@pytest.mark.parametrize("made", MADE)
def test_a_cut_keeps_the_other_shapes(g, tmp_path, made, joint, cut):
    _model(g, tmp_path, made, joint)
    _assert_all_there()
    CUTS[cut](g, "x", 1.6)
    halves = _pedestal()
    assert len(halves) == 2
    assert _size([(3, t) for t in halves]) == pytest.approx(
        _drawn(3, PEDESTAL))
    _assert_all_there()
    g.model.geometry.validate_pre_mesh()


@pytest.mark.parametrize("cut", CUTS)
@pytest.mark.parametrize("joint", ("none", "fragment_all"))
def test_the_names_of_the_other_shapes_stay(g, tmp_path, joint, cut):
    """Also the part of the slab on the pedestal, a side of a solid that is
    cut."""
    _model(g, tmp_path, "parts", "none")
    for name, (dim, _) in OTHERS.items():
        tags = [t for d, t in g.parts._made_of(g.parts.get(name))]
        g.labels.add(dim, tags, name=f"l_{name}")
        g.physical.add(dim, tags, name=f"g_{name}")
    JOINTS[joint](g)
    CUTS[cut](g, "x", 1.6)
    for name, (dim, box) in OTHERS.items():
        right = pytest.approx(_drawn(dim, box))
        for tags in (g.labels.entities(f"l_{name}", dim=dim),
                     g.physical.entities(f"g_{name}", dim=dim)):
            assert _size([(dim, t) for t in tags]) == right, name
        assert _size(g.parts._made_of(g.parts.get(name))) == right, name


@pytest.mark.parametrize("cut", CUTS)
def test_the_pieces_of_a_pair_and_of_a_group(g, cut):
    with g.parts.part("pedestal"):
        _draw(g, 3, PEDESTAL)
    for name, box in (("west", (0, 0, 2.5, 2, 4, 2.5)),
                      ("east", (2, 0, 2.5, 4, 4, 2.5)),
                      ("a", (0, 1, 4, 4, 3, 4)), ("b", (1, 0, 4, 3, 4, 4))):
        with g.parts.part(name):
            _draw(g, 2, box)
    g.parts.fuse_group(["west", "east"], label="roof")
    g.parts.fragment_pair("a", "b")
    CUTS[cut](g, "x", 1.6)
    _assert_all_there(["roof"])
    cross = _lying_in(2, (0, 0, 4, 4, 4, 4))
    assert len(cross) == 5
    assert _size(cross) == pytest.approx((12, 2, 2, 4))


@pytest.mark.parametrize("joint", ("fragment_all", "gmsh"))
def test_a_slice_of_a_plate_or_a_line_keeps_the_others(g, joint):
    for i in range(3):
        with g.parts.part(f"p{i}"):
            _draw(g, 2, (3 * i, 0, 0, 3 * i + 4, 4, 0))
    with g.parts.part("post"):
        _draw(g, 1, (4, 4, 0, 4, 4, 3))
    g.model.sync()
    JOINTS[joint](g)
    assert len(gmsh.model.getEntities(2)) == 5
    first, = (t for _, t in _lying_in(2, (0, 0, 0, 3, 4, 0)))
    assert len(g.model.geometry.slice([first], axis="x", offset=1.3, dim=2)
               ) == 2
    post, = (t for _, t in _lying_in(1, (4, 4, 0, 4, 4, 3)))
    assert len(g.model.geometry.slice([post], axis="z", offset=1, dim=1)) == 2
    assert len(gmsh.model.getEntities(2)) == 6
    assert _size(gmsh.model.getEntities(2)) == pytest.approx((40, 5, 2, 0))
    assert _size(_lying_in(1, (4, 4, 0, 4, 4, 3))) == pytest.approx(
        (3, 4, 4, 1.5))


# --- what lies in a target, and its sides ----------------------------------

def _arc(add, z):
    return add.add_arc(add.add_point(3, 1, z), add.add_point(1, 1, z),
                       add.add_point(1, 3, z))


def _line(add, z, *ends):
    return add.add_line(*(add.add_point(*p, z) for p in ends))


#: A shape in the square 0..4 x 0..4, and its length or area
IN_IT = {
    "arc": (1, _arc, np.pi),
    "circle": (1, lambda add, z: add.add_circle(2, 2, z, 1), 2 * np.pi),
    "line": (1, lambda add, z: _line(add, z, (1, 1), (3, 2)), 5 ** .5),
    "line in the plane": (
        1, lambda add, z: _line(add, z, (2, 1), (2, 3)), 2),
    "line beside the plane": (
        1, lambda add, z: _line(add, z, (.5, 1), (1, 1)), .5),
    "plate": (2, lambda add, z: add.add_rectangle(1, 1, z, 2, 2), 4),
    "disk": (2, lambda add, z: gmsh.model.occ.addDisk(2, 2, z, 1, 1), np.pi),
}


def _halve(g, dim, cut="slice"):
    """Cut every plate or solid at x = 2."""
    geo = g.model.geometry
    tags = [t for _, t in gmsh.model.getEntities(dim)]
    if cut == "slice":
        geo.slice(tags, axis="x", offset=2., dim=dim)
    else:
        geo.cut_by_plane(tags, geo.add_axis_cutting_plane("x", offset=2.),
                         keep_plane=False)


@pytest.mark.parametrize("body, z, cut", [
    ("slab", 0, "slice"), ("solid", 1, "slice"), ("solid", 1, "cut"),
    ("solid", .5, "slice"), ("solid", .5, "cut")])
@pytest.mark.parametrize("what", IN_IT)
def test_what_lies_in_a_target_is_cut_with_it(g, what, body, z, cut):
    """Its label, group and part have all of it, and nothing is there twice."""
    dim, draw, size = IN_IT[what]
    top = 2 if body == "slab" else 3
    with g.parts.part("body"):
        _draw(g, top, (0, 0, 0, 4, 4, top - 2))
    with g.parts.part("it"):
        tag = draw(g.model.geometry, z)
        g.model.sync()
    g.labels.add(dim, [tag], name="label")
    g.physical.add(dim, [tag], name="group")
    g.parts.fragment_all()
    for again in (False, True):
        if again:       # the joint after the last cut that the docs advise
            g.parts.fragment_all()
        else:
            _halve(g, top, cut)
        for tags in (g.labels.entities("label", dim=dim),
                     g.physical.entities("group", dim=dim)):
            assert sum(gmsh.model.occ.getMass(dim, t) for t in tags
                       ) == pytest.approx(size)
        # the centre of an arc is a shape of the part too
        made_of = [e for e in g.parts._made_of(g.parts.get("it"))
                   if e[0] == dim]
        assert sum(gmsh.model.occ.getMass(*e) for e in made_of
                   ) == pytest.approx(size)
        # no copy of it, and no entity that OCC does not know
        assert sorted(gmsh.model.getEntities()) == sorted(
            gmsh.model.occ.getEntities())
        where = [np.round(gmsh.model.occ.getCenterOfMass(*e), 6).tolist()
                 + [round(gmsh.model.occ.getMass(*e), 6)]
                 for e in gmsh.model.getEntities(dim)]
        assert len(where) == len(set(map(tuple, where)))
        g.model.geometry.validate_pre_mesh()


@pytest.mark.parametrize("named", (False, True))
def test_the_mesh_of_a_bar_and_of_the_two_halves_match(g, named):
    beam = _draw(g, 3, (0, 0, 0, 4, 1, 1))
    bar = _draw(g, 1, (.5, .5, .5, 3.5, .5, .5))
    g.model.sync()
    if named:
        g.physical.add(1, [bar], name="bar")
    gmsh.model.occ.fragment([(3, beam)], [(1, bar)])
    gmsh.model.occ.synchronize()
    g.model.geometry.slice([beam], axis="x", offset=1.7, dim=3)
    assert _size(_free()) == pytest.approx((3, 2, .5, .5))
    # an unnamed one is still a shape of the user
    assert g.model.geometry.find_orphans()[1] == []
    gmsh.option.setNumber("Mesh.MeshSizeMax", .5)
    gmsh.model.mesh.generate(3)
    of_solids = {n for _, t in gmsh.model.getEntities(3)
                 for ns in gmsh.model.mesh.getElements(3, t)[2] for n in ns}
    of_bar = {n for _, t in _free()
              for ns in gmsh.model.mesh.getElements(1, t)[2] for n in ns}
    assert len(of_bar) > 6 and of_bar <= of_solids


@pytest.mark.parametrize("cut", ("slice", "cut"))
@pytest.mark.parametrize("shape", ("box", "cylinder", "sphere", "torus"))
def test_the_names_of_the_sides_of_a_solid(g, shape, cut):
    """Each side has a label, bent ones too."""
    add = gmsh.model.occ
    {"box": lambda: add.addBox(1, 0, 0, 3, 2, 1),
     "cylinder": lambda: add.addCylinder(2.2, 0, 0, 0, 0, 3, 1),
     "sphere": lambda: add.addSphere(2.2, 0, 0, 1),
     "torus": lambda: add.addTorus(2.2, 0, 0, 2, .5)}[shape]()
    add.synchronize()
    right = {f"side {t}": gmsh.model.occ.getMass(2, t)
             for _, t in gmsh.model.getEntities(2)}
    for t, name in enumerate(right, 1):
        g.labels.add(2, [t], name=name)
    _halve(g, 3, cut)
    assert {name: sum(gmsh.model.occ.getMass(2, t)
                      for t in g.labels.entities(name, dim=2))
            for name in right} == pytest.approx(right)


# --- the tool -------------------------------------------------------------

@pytest.mark.parametrize("cut", ("cut_by_plane", "cut_by_surface"))
@pytest.mark.parametrize("at", (0, -.5))
def test_the_tags_are_those_that_gmsh_gives(g, at, cut):
    """A script can use the tag of a face: they stay the same."""
    def entities():
        return {e: np.round(gmsh.model.getBoundingBox(*e), 5).tolist()
                for e in gmsh.model.getEntities()}

    here, occ = gmsh.model.getCurrent(), gmsh.model.occ
    gmsh.model.add("gmsh")
    box = occ.addBox(at, at, at, 1, 1, 1)
    plane = occ.addRectangle(at - 1, at - 1, at + .5, 3, 3)
    occ.fragment([(3, box)], [(2, plane)])
    occ.synchronize()
    occ.remove([e for e in occ.getEntities(2)
                if not len(gmsh.model.getAdjacencies(*e)[0])], recursive=True)
    occ.synchronize()
    right = entities()
    gmsh.model.setCurrent(here)
    geo = g.model.geometry
    box = geo.add_box(at, at, at, 1, 1, 1)
    plane = geo.add_axis_cutting_plane("z", offset=at + .5)
    if cut == "cut_by_plane":
        geo.cut_by_plane(box, plane, keep_plane=False)
    else:
        geo.cut_by_surface(box, plane, keep_surface=False)
    assert [t for _, t in gmsh.model.getEntities(2)] == list(range(1, 12))
    assert gmsh.model.occ.getCenterOfMass(2, 8) == pytest.approx(
        (at + .5, at, at + .75))
    assert entities() == right


def _free():
    """The surfaces, curves and points that bound nothing."""
    gmsh.model.occ.synchronize()
    return [e for d in (2, 1, 0) for e in gmsh.model.getEntities(d)
            if not len(gmsh.model.getAdjacencies(*e)[0])]


@pytest.mark.parametrize("named", (False, True))
def test_a_cutting_surface_goes_with_its_edges(g, named):
    box = _draw(g, 3, PEDESTAL)
    tool = _draw(g, 2, (0, 0, 1, 4, 4, 1))
    if named:
        g.labels.add(2, [tool], name="tool")
        g.physical.add(2, [tool], name="tool")
    g.model.geometry.cut_by_surface(box, tool, keep_surface=False)
    assert _free() == []
    assert len(gmsh.model.getEntities(2)) == 11
    assert g.model.geometry.find_stale_metadata() == []


def test_a_beam_on_the_edge_of_the_cutting_surface_stays(g):
    box = _draw(g, 3, PEDESTAL)
    with g.parts.part("tool"):
        _draw(g, 2, (0, 0, 1, 4, 4, 1))
    with g.parts.part("edge beam"):
        _draw(g, 1, (0, 0, 1, 4, 0, 1))
    g.parts.fragment_pair("tool", "edge beam")
    tool, = (t for _, t in _lying_in(2, (0, 0, 1, 4, 4, 1)))
    beam, = _lying_in(1, (0, 0, 1, 4, 0, 1))
    assert (2, tool) in {(2, int(t)) for t in
                         gmsh.model.getAdjacencies(*beam)[0]}
    g.model.geometry.cut_by_surface(box, tool, keep_surface=False)
    assert _free() == [beam]
    assert g.parts._made_of(g.parts.get("edge beam")) == [beam]
    assert _size([beam]) == pytest.approx((4, 2, 0, 1))


def test_a_cut_at_a_face_that_is_there_leaves_nothing(g):
    """Also the edges of the plane go, of which the new entities can have
    the tags."""
    _draw(g, 3, PEDESTAL)
    _draw(g, 3, (0, 0, 1.5, 4, 4, 3))
    g.model.sync()
    g.parts.fragment_all()
    for at in (1.5, 1.5, 0):
        g.model.geometry.slice(_pedestal(), axis="z", offset=at)
    assert _free() == []
    assert len(gmsh.model.getEntities(3)) == 2


# --- find_orphans() and remove_orphans() ----------------------------------

def test_the_pieces_of_a_part_are_not_orphans(g, tmp_path):
    _model(g, tmp_path, "parts", "fragment_all")
    raw = _raw(2, (9, 9, 9, 10, 10, 9))
    gmsh.model.occ.synchronize()
    assert g.model.geometry.find_orphans()[2] == [raw]
    assert g.model.geometry.remove_orphans()[2] == [raw]
    _assert_all_there()
    g.model.geometry.validate_pre_mesh(strict=True)


def test_a_piece_that_gmsh_made_of_a_part_is_not_an_orphan(g):
    """The part gives what is in the box that it had."""
    for name, at in (("a", 0), ("b", 1)):
        with g.parts.part(name):
            _draw(g, 2, (at, at, 0, at + 2, at + 2, 0))
    g.model.sync()
    gmsh.model.occ.fragment([(2, 1)], [(2, 2)])
    raw = _raw(2, (9, 9, 9, 10, 10, 9))
    gmsh.model.occ.synchronize()
    assert g.model.geometry.find_orphans()[2] == [raw]
    assert g.model.geometry.remove_orphans()[2] == [raw]
    assert _size(gmsh.model.getEntities(2)) == pytest.approx((7, 1.5, 1.5, 0))


def test_a_fragment_with_clean_up_keeps_the_parts(g, tmp_path):
    _model(g, tmp_path, "parts", "fragment_all")
    raw = _raw(2, (9, 9, 9, 10, 10, 9))
    gmsh.model.occ.synchronize()
    pedestal, = _pedestal()
    tool = _draw(g, 3, (1, 1, -1, 3, 3, 0))
    g.model.boolean.fragment(pedestal, tool)
    _assert_all_there()
    assert (2, raw) not in gmsh.model.getEntities(2)


@pytest.mark.parametrize("what", ("solid", "plate", "line"))
def test_what_remove_left_of_a_part_is_an_orphan(g, what):
    """The sides of a shape that was deleted; what was drawn is not."""
    dim = {"solid": 3, "plate": 2, "line": 1}[what]
    with g.parts.part("gone"):
        _raw(dim, {3: PEDESTAL, 2: OTHERS["roof"][1],
                   1: OTHERS["brace"][1]}[dim])
        gmsh.model.occ.synchronize()
    with g.parts.part("roof"):
        _draw(g, 2, (9, 9, 0, 10, 10, 0))
        _draw(g, 1, (9, 9, 5, 10, 9, 5))
    g.parts.fragment_all()
    roof = sorted(g.parts._made_of(g.parts.get("roof")))
    g.model.queries.remove(g.parts._made_of(g.parts.get("gone")))
    assert g.parts._made_of(g.parts.get("gone"))
    g.model.geometry.remove_orphans()
    assert sorted(_free()) == roof
    assert sorted(g.parts._made_of(g.parts.get("roof"))) == roof


@pytest.mark.parametrize("order", (("solid", "slab"), ("slab", "solid")))
@pytest.mark.parametrize("parts", (1, 2))
def test_a_slab_on_a_solid_that_was_removed_is_not_an_orphan(
        g, order, parts):
    """The part of it on the solid is a side of the solid too."""
    shapes = {"solid": (3, _draw(g, 3, PEDESTAL)),
              "slab": (2, _draw(g, *OTHERS["slab"]))}
    if parts == 1:
        g.parts.register("both", [shapes[name] for name in order])
    else:
        for name in order:
            g.parts.register(name, [shapes[name]])
    g.parts.fragment_all()
    g.model.queries.remove(_pedestal(), dim=3)
    g.model.geometry.remove_orphans()
    _assert_all_there(["slab"])
    assert _size(gmsh.model.getEntities(2)) == pytest.approx((16, 2, 2, 1.5))


# --- load_step(dedupe=True) -----------------------------------------------

@pytest.mark.parametrize("tolerance", (None, 1e-5))
@pytest.mark.parametrize("kind", ("step", "iges", "brep"))
def test_dedupe_is_remove_duplicates_after_the_import(
        g, tmp_path, kind, tolerance):
    path = str(tmp_path / f"twice.{kind}")
    here = gmsh.model.getCurrent()
    gmsh.model.add("file")
    for box in (PEDESTAL, PEDESTAL, OTHERS["block"][1]):
        _raw(3, box)
    gmsh.model.occ.synchronize()
    gmsh.write(path)

    def load(name, **kwargs):
        gmsh.model.add(name)
        g.model._metadata.clear()
        found = getattr(g.model.io, f"load_{kind}")(path, **kwargs)
        if not kwargs:
            g.model.queries.remove_duplicates(tolerance=tolerance)
        else:
            assert {(d, t) for d, ts in found.items() for t in ts} == set(
                gmsh.model.getEntities())
        assert set(g.model._metadata) <= set(gmsh.model.getEntities())
        return [sorted(map(tuple, np.round([
            gmsh.model.getBoundingBox(*e) for e in gmsh.model.getEntities(d)
        ], 5) + 0.)) for d in range(4) if gmsh.model.getEntities(d)]

    right = load("two steps")
    assert load("one step", dedupe=tolerance or True) == right
    assert len(right[2]) == 11      # two boxes with a joint
    gmsh.model.setCurrent(here)
