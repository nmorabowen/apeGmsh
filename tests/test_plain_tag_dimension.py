"""A plain tag number is the shape of dimension ``dim=`` (#3557).

In OCC line 1, face 1 and solid 1 are three shapes.  The search went from
solids down to points, so a call with ``dim=2`` worked on the solid that has
the number of the face.
"""
from __future__ import annotations

import math

import gmsh
import numpy as np
import pytest

from apeGmsh.core._helpers import (
    as_dimtags, resolve_dim, resolve_to_dimtags, resolve_to_single_dimtag,
)

occ = gmsh.model.occ


def plates_and_boxes(g):
    """Surfaces 1 (2 x 1) and 2 (its right quarter) at z = 5, and solids 1
    and 2, of 1 and 8, whose faces are 3 to 14."""
    geo = g.model.geometry
    geo.add_rectangle(0, 0, 5, 2, 1, label="plate")
    geo.add_rectangle(1.5, 0, 5, .5, 1, label="patch")
    geo.add_box(10, 0, 0, 1, 1, 1, label="small")
    geo.add_box(20, 0, 0, 2, 2, 2, label="big")


def two_boxes(g):
    """Solids 1 and 2, faces 1 to 12, lines 1 to 24."""
    g.model.geometry.add_box(0, 0, 0, 1, 1, 1, label="A")
    g.model.geometry.add_box(5, 0, 0, 1, 1, 1, label="B")


def solids():
    return {t: (round(occ.getMass(3, t), 6),
                tuple(np.round(occ.getCenterOfMass(3, t), 6)))
            for _, t in gmsh.model.getEntities(3)}


def area(tags):
    return sum(occ.getMass(2, t) for t in tags)


def state(g):
    """All that a call can change: shapes, names, registry and parts."""
    return {
        "shapes": {e: tuple(np.round(occ.getBoundingBox(*e), 5))
                   for e in gmsh.model.getEntities()},
        "groups": sorted(
            (d, gmsh.model.getPhysicalName(d, t),
             tuple(gmsh.model.getEntitiesForPhysicalGroup(d, t)))
            for d, t in gmsh.model.getPhysicalGroups()),
        "registry": {k: dict(v) for k, v in g.model._metadata.items()},
        "parts": {n: ({d: sorted(t) for d, t in i.entities.items() if t},
                      sorted((s.entity, s.lost, s.replaced_by)
                             for s in i._shapes))
                  for n, i in g.parts._instances.items()},
    }


# ---------------------------------------------------------------------
# The calls of the issue
# ---------------------------------------------------------------------

def test_remove_a_plate_that_has_the_number_of_a_solid(g):
    plates_and_boxes(g)
    before = solids()
    g.model.queries.remove([1], dim=2)
    assert solids() == before
    assert (2, 1) not in gmsh.model.getEntities(2)
    assert g.labels.get_all(dim=2) == ["patch"]
    assert set(g.model._metadata) == {(2, 2), (3, 1), (3, 2)}


def test_remove_the_face_of_a_solid_changes_nothing(g):
    """Gmsh does not delete a shape that bounds another one."""
    two_boxes(g)
    g.model.select([(2, 1)]).to_label("face")
    g.model.select([(2, 1)]).to_physical("Face")
    before = state(g)
    g.model.queries.remove([1], dim=2)
    assert state(g) == before


@pytest.mark.parametrize("how", [
    dict(tags=[(2, 9)]), dict(tags=(2, 9)), dict(tags=[(2, 9)], dim=2),
    dict(tags=[9]), dict(tags=9), dict(tags=[9], dim=3),
], ids=repr)
def test_remove_a_face_as_before(g, how):
    """A pair, and ``dim=3``: the face stays and loses its label."""
    two_boxes(g)
    g.model.select([(2, 9)]).to_label("face")
    g.model._metadata[(2, 9)] = {"kind": "face"}
    g.model.queries.remove(**how)
    assert (2, 9) in gmsh.model.getEntities(2)
    assert g.labels.get_all(dim=2) == []
    assert (2, 9) not in g.model._metadata


def test_remove_takes_an_iterator(g):
    plates_and_boxes(g)
    before = solids()
    g.model.queries.remove(iter([1, (3, 2)]), dim=2)
    assert solids() == {1: before[1]}
    assert (2, 1) not in gmsh.model.getEntities(2)


def test_remove_the_side_of_a_plate_keeps_the_plate(g):
    g.model.geometry.add_rectangle(0, 0, 0, 2, 1, label="plate")
    before = state(g)
    g.model.queries.remove([1], dim=1)
    assert state(g) == before


def test_remove_a_free_line_that_has_the_number_of_a_plate(g):
    geo = g.model.geometry
    line = geo.add_line(geo.add_point(0, 0, 9), geo.add_point(1, 0, 9),
                        label="line")
    assert geo.add_rectangle(0, 0, 0, 2, 1, label="plate") == line == 1
    g.model.queries.remove(1, dim=1)
    assert (1, 1) not in gmsh.model.getEntities(1)
    assert area([1]) == pytest.approx(2)
    assert g.labels.get_all() == ["plate"]


@pytest.mark.parametrize("move, centre", [
    (lambda t: t.translate(1, 0, 0, 3, dim=2), (1, .5, 8)),
    (lambda t: t.rotate(1, math.pi / 2, dim=2), (-.5, 1, 5)),
    (lambda t: t.scale(1, 2, 2, 2, dim=2), (2, 1, 10)),
    (lambda t: t.mirror(1, 1, 0, 0, 0, dim=2), (-1, .5, 5)),
], ids=["translate", "rotate", "scale", "mirror"])
def test_a_move_moves_the_surface(g, move, centre):
    plates_and_boxes(g)
    before = solids()
    move(g.model.transforms)
    assert occ.getCenterOfMass(2, 1) == pytest.approx(centre)
    assert solids() == before


def test_copy_copies_the_surface(g):
    plates_and_boxes(g)
    before = solids()
    copies = g.model.transforms.copy(1, dim=2)
    assert solids() == before
    assert len(copies) == 1 and copies != [1]
    assert area(copies) == pytest.approx(2)


def test_extrude_and_revolve_take_the_surface(g):
    """``dim=2`` is their default."""
    plates_and_boxes(g)
    before = solids()
    t = g.model.transforms
    up = t.extrude(1, 0, 0, 3)
    turned = t.revolve(1, math.pi / 2, y=-1, ax=1, az=0, z=5)
    volumes = [occ.getMass(3, v) for out in (up, turned)
               for d, v in out if d == 3]
    # Pappus: the centre of the plate is 1.5 from the axis
    assert volumes == pytest.approx([2 * 3, 2 * 1.5 * math.pi / 2])
    assert {v: s for v, s in solids().items() if v in before} == before


def test_sweep_takes_the_surface(g):
    plates_and_boxes(g)
    geo = g.model.geometry
    path = geo.add_wire([geo.add_line(geo.add_point(0, 0, 5),
                                      geo.add_point(0, 0, 9))])
    out = g.model.transforms.sweep(1, path)
    assert sum(occ.getMass(3, t) for d, t in out if d == 3) == \
        pytest.approx(2 * 4)


@pytest.mark.parametrize("op, areas", [
    ("cut", [1.5]), ("intersect", [.5]), ("fuse", [2]),
    ("fragment", [.5, 1.5]),
])
def test_booleans_take_the_surfaces(g, op, areas):
    plates_and_boxes(g)
    before = solids()
    made = getattr(g.model.boolean, op)(1, 2, dim=2)
    assert solids() == before
    assert sorted(occ.getMass(2, t) for t in made) == pytest.approx(areas)


@pytest.mark.parametrize("profile", [1, "plate", (2, 1)], ids=repr)
def test_a_void_is_swept_from_a_surface_that_has_the_number_of_a_solid(
        g, profile):
    """Also by name or pair: the call uses the number inside."""
    plates_and_boxes(g)
    geo = g.model.geometry
    path = geo.add_wire([geo.add_line(geo.add_point(0, 0, 5),
                                      geo.add_point(0, 0, 9))])
    void = geo.add_void_sweep(profile, path)
    assert occ.getMass(3, void) == pytest.approx(2 * 4)


def square_void(g, x, *, wire, **kw):
    """A void of 1 x 1 x 4 that stands on a square of four curves."""
    geo = g.model.geometry
    square = geo.add_polyline(
        [(x, 1, 0), (x + 1, 1, 0), (x + 1, 2, 0), (x, 2, 0)], closed=True)
    path = geo.add_polyline([(x, 1, 0), (x, 1, 4)])
    return geo.add_void_sweep(square, geo.add_wire(path) if wire else path,
                              **kw)


def test_a_void_from_a_list_of_curves_along_a_wire(g):
    """The number of the profile, which is not synchronised, meant a line:
    the void was a surface, without an error.  There is no solid here."""
    void = square_void(g, 1, wire=True, label="void")
    assert solids() == {void: (4, (1.5, 1.5, 2))}
    assert g.model._metadata[(3, void)]["role"] == "void"
    assert g.labels.get_all(dim=3) == ["void"]


@pytest.mark.parametrize("wires", [(False, True), (True, False)])
def test_both_voids_are_cut(g, wires):
    """``apply_voids`` left out the one along the wire, without an error."""
    g.model.geometry.add_box(0, 0, 0, 6, 4, 4, label="host")
    for x, wire in zip((1, 4), wires):
        square_void(g, x, wire=wire)
    host = g.model.boolean.apply_voids("host")
    assert sum(occ.getMass(3, t) for t in host) == pytest.approx(96 - 2 * 4)
    g.mesh.sizing.set_global_size(2.)
    g.mesh.generation.generate(3)       # refuses a void that is left


def test_booleans_of_the_faces_of_solids_keep_the_solids(g):
    """The call of the issue: it deleted solid 2, or both."""
    two_boxes(g)
    before = solids()
    g.model.boolean.cut(1, 2, dim=2)
    assert solids() == before


@pytest.mark.parametrize("dim", [0, 1, 2])
def test_queries_answer_for_the_dimension_asked(g, dim):
    two_boxes(g)
    q = g.model.queries
    if dim:
        assert q.boundary(1, dim=dim) == gmsh.model.getBoundary([(dim, 1)])
    up, down = gmsh.model.getAdjacencies(dim, 1)
    assert q.adjacencies(1, dim=dim) == (list(up), list(down))


def test_select_takes_the_dimension_asked(g):
    two_boxes(g)
    assert list(g.model.select([1, 2], dim=2).result()) == [(2, 1), (2, 2)]


def test_mass_and_the_like_take_a_numpy_number(g):
    plates_and_boxes(g)
    q, one = g.model.queries, np.int64(1)
    assert q.mass(one, dim=2) == q.mass(1, dim=2) == pytest.approx(2)
    assert q.center_of_mass(one, dim=2) == q.center_of_mass(1, dim=2)
    assert q.bounding_box(one, dim=2) == q.bounding_box(1, dim=2)


# ---------------------------------------------------------------------
# The other callers
# ---------------------------------------------------------------------

def test_set_size_takes_a_point(g):
    two_boxes(g)
    sizing = g.mesh.sizing
    sizing.set_size(1, .1)
    assert g.mesh._directives[-1]["tags"] == [1]
    sizing.set_size(1, .1, dim=3)
    assert sorted(g.mesh._directives[-1]["tags"]) == list(range(1, 9))


def test_set_size_of_a_number_that_is_no_point(g):
    """It is looked for from solids down, as before."""
    two_boxes(g)
    g.mesh.sizing.set_size(20, .1)      # 16 points, 24 lines
    assert sorted(g.mesh._directives[-1]["tags"]) == sorted(
        t for _, t in gmsh.model.getBoundary([(1, 20)], oriented=False))


def test_set_transfinite_takes_the_surface(g):
    two_boxes(g)
    g.mesh.structured.set_transfinite(1, n=4, dim=2)
    g.mesh.generation.generate(2)
    quads = {t: len(gmsh.model.mesh.getElementsByType(3, t)[0])
             for _, t in gmsh.model.getEntities(2)}
    assert quads.pop(1) == 9
    assert not any(quads.values())


def test_relocate_nodes_takes_the_surface(g, monkeypatch):
    two_boxes(g)
    asked = []
    monkeypatch.setattr(gmsh.model.mesh, "relocateNodes",
                        lambda dim, tag: asked.append((dim, tag)))
    g.mesh.editing.relocate_nodes(dim=2, tag=1)
    g.mesh.editing.relocate_nodes(tag=1)
    assert asked == [(2, 1), (3, 1)]


def test_heal_shapes_takes_the_surface(g, monkeypatch):
    two_boxes(g)
    asked = []
    heal = occ.healShapes
    monkeypatch.setattr(occ, "healShapes", lambda **k: (
        asked.append(k["dimTags"]), heal(**k))[1])
    g.model.io.heal_shapes(1, dim=2)
    assert asked == [[(2, 1)]]


def test_a_solid_is_cut_by_a_surface_that_has_its_number(g):
    geo = g.model.geometry
    plane = geo.add_rectangle(-1, -1, .25, 3, 3)
    box = geo.add_box(0, 0, 0, 1, 1, 1)
    assert plane == box == 1
    pieces = geo.cut_by_surface(box, plane)
    assert sorted(occ.getMass(3, t) for t in pieces) == \
        pytest.approx([.25, .75])


@pytest.mark.parametrize("ref", [1, "plane", (2, 1)], ids=repr)
def test_a_solid_is_cut_by_a_plane_that_has_its_number(g, ref):
    """Also by name or pair: the call uses the number inside."""
    geo = g.model.geometry
    plane = geo.add_rectangle(-1, -1, .25, 3, 3, label="plane")
    box = geo.add_box(0, 0, 0, 1, 1, 1)
    assert plane == box == 1
    above, below = geo.cut_by_plane(box, ref)
    assert [occ.getMass(3, t) for t in above + below] == \
        pytest.approx([.75, .25])


@pytest.mark.parametrize("box, solid", [
    (1, 1), ("soil", 1), ((2, 1), 1), ("soil", 8),
], ids=repr)
def test_an_absorbing_shell_is_joined_to_the_soil(g, box, solid):
    """The skin was not, without an error, if a solid had the number of the
    soil, or of a surface of the skin, and the soil was given by name or
    pair."""
    soil = g.model.geometry.add_rectangle(0, 0, 0, 10, 10, label="soil")
    assert soil == 1
    occ.addBox(100, 0, 0, 1, 1, 1, tag=solid)   # its faces are 2 to 7
    occ.synchronize()
    g.parts.add_absorbing_shell_2d(box=box, element_size=5.)
    assert solids() == {solid: (1, (100.5, .5, .5))}
    g.mesh.generation.generate(2)
    xyz = np.round(gmsh.model.mesh.getNodes()[1].reshape(-1, 3), 6)
    ground = xyz[xyz[:, 0] < 50]
    # 2 x 2 elements of soil, and skin on the left, the right and below
    assert len(ground) == len(np.unique(ground, axis=0)) == 5 * 4


def test_an_import_joins_the_plates_that_it_read(g, tmp_path):
    """``fuse=True`` gives plain numbers and the dimension of the import."""
    path = str(tmp_path / "plates.step")
    gmsh.model.add("plates")
    occ.addRectangle(0, 0, 0, 2, 1)
    occ.addRectangle(1, 0, 0, 2, 1)
    occ.synchronize()
    gmsh.write(path)
    gmsh.model.remove()
    for tag in (50, 51):
        occ.addBox(3 * tag, 0, 0, 1, 1, 1, tag=tag)
    occ.synchronize()
    occ.addRectangle(0, 0, 9, 1, 1, tag=49)     # the import starts at 50
    occ.synchronize()
    before = solids()
    read = g.model.io.load_step(path, fuse=True)
    assert solids() == before
    assert list(read) == [2] and area(read[2]) == pytest.approx(3)


def test_a_tie_between_two_numbers_keeps_the_solids(g):
    """A constraint that is given a number means any shape that has it."""
    g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
    g.model.geometry.add_box(0, 0, 1, 1, 1, 1)
    g.physical.add(3, [1], name="Lower")
    g.physical.add(3, [2], name="Upper")
    g.constraints.tie(1, 2, tolerance=1e-3, name="numbers")
    g.constraints.tie("Lower", "Upper", tolerance=1e-3, name="names")
    g.mesh.sizing.set_global_size(.5)
    g.mesh.generation.generate(3)
    fem = g.mesh.queries.get_fem_data(dim=3)
    tied = {}
    for r in fem.elements.constraints:
        tied.setdefault(r.name, []).append(r.slave_node)
    assert len(tied["names"]) > 8
    assert sorted(tied["numbers"]) == sorted(tied["names"])


@pytest.mark.parametrize("make, master, slave, refused", [
    ("tie", 777, 2, "TieDef master, label 777: Surface 777"),
    ("tie", 777, 778, "TieDef master, label 777: Surface 777"),
    ("tie", 1, 777, "TieDef slave, label 777: Volume 777"),
    ("tied_contact", 777, 2, "TiedContactDef master, label 777: Surface 777"),
    ("tied_contact", 1, 777, "TiedContactDef slave, label 777: Surface 777"),
])
def test_a_constraint_names_the_number_that_no_shape_has(
        g, make, master, slave, refused):
    g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
    g.model.geometry.add_box(0, 0, 1, 1, 1, 1)
    getattr(g.constraints, make)(master, slave, tolerance=1e-3)
    g.mesh.sizing.set_global_size(1)
    g.mesh.generation.generate(3)
    with pytest.raises(ValueError, match=refused + " is not in the model"):
        g.mesh.queries.get_fem_data(dim=3)


def test_adapt_reads_the_numbers_of_a_tie_as_the_tie_does(g):
    from apeGmsh.adapt._invariants import _constraint_entities
    two_boxes(g)
    defn = g.constraints.tie(1, 2, tolerance=1e-3)
    assert _constraint_entities(g, defn, {}) == {
        ("master", 3, 1), ("slave", 3, 2)}


# ---------------------------------------------------------------------
# A plain number does what its (dim, tag) pair does
# ---------------------------------------------------------------------

CALLS = {
    "remove": lambda m, a, b: m.queries.remove([a], dim=2),
    "remove_recursive": lambda m, a, b: m.queries.remove(
        [a], dim=2, recursive=True),
    "translate": lambda m, a, b: m.transforms.translate(a, 0, 0, 3, dim=2),
    "copy": lambda m, a, b: m.transforms.copy([a, b], dim=2),
    "extrude": lambda m, a, b: m.transforms.extrude([a, b], 0, 0, 3),
    "cut": lambda m, a, b: m.boolean.cut(a, b, dim=2),
    "intersect": lambda m, a, b: m.boolean.intersect(a, b, dim=2),
    "fragment": lambda m, a, b: m.boolean.fragment(a, b, dim=2),
}


@pytest.mark.parametrize("call", CALLS)
def test_a_number_does_what_the_pair_does(call):
    """Shapes, labels, groups, registry and parts."""
    from apeGmsh import apeGmsh

    after = []
    for refs in ((1, 2), ((2, 1), (2, 2))):
        with apeGmsh(model_name=call, units=None) as g:
            geo = g.model.geometry
            with g.parts.part("plates"):
                geo.add_rectangle(0, 0, 5, 2, 1, label="plate")
                geo.add_rectangle(1.5, 0, 5, .5, 1, label="patch")
            with g.parts.part("boxes"):
                geo.add_box(10, 0, 0, 1, 1, 1, label="small")
                geo.add_box(20, 0, 0, 2, 2, 2, label="big")
            g.physical.add(2, [1], name="Plate")
            g.physical.add(3, [1, 2], name="Boxes")
            before = state(g)
            CALLS[call](g.model, *refs)
            after.append(state(g))
    assert after[0] == after[1]
    assert after[0]["shapes"] != before["shapes"]
    assert after[0]["parts"]["boxes"] == before["parts"]["boxes"]


# ---------------------------------------------------------------------
# What stays as it was: these pass before #3557 too
# ---------------------------------------------------------------------

def first_from_solids_down(tag, default):
    for d in (3, 2, 1, 0):
        if (d, tag) in gmsh.model.getEntities(d):
            return d
    return default


def test_dim_3_resolves_as_before(g):
    plates_and_boxes(g)
    for tag in (*range(1, 40), -1, 0):
        old = (first_from_solids_down(tag, 3), tag)
        assert resolve_dim(tag, 3) == old[0]
        assert as_dimtags(tag) == as_dimtags([tag]) == [old]
        assert resolve_to_dimtags(
            tag, default_dim=3, session=g) == [old]
        assert resolve_to_dimtags(
            [tag, tag], default_dim=3, session=g) == [old, old]


@pytest.mark.parametrize("dim", [0, 1, 2])
def test_a_number_that_the_dimension_does_not_have(g, dim):
    """It is looked for from solids down to points."""
    plates_and_boxes(g)
    there = {t for _, t in gmsh.model.getEntities(dim)}
    absent = [t for t in range(1, 60) if t not in there]
    assert absent
    for tag in absent:
        old = first_from_solids_down(tag, dim)
        assert resolve_dim(tag, dim) == old
        assert as_dimtags([tag], dim) == [(old, tag)]
        assert resolve_to_dimtags(
            [tag], default_dim=dim, session=g) == [(old, tag)]


def test_two_plates_need_no_dim(g):
    geo = g.model.geometry
    geo.add_rectangle(0, 0, 0, 2, 1)
    geo.add_rectangle(1.5, 0, 0, .5, 1)
    made = g.model.boolean.fragment([1], [2])
    assert sorted(occ.getMass(2, t) for t in made) == pytest.approx([.5, 1.5])


def test_names_and_pairs_resolve_as_before(g):
    plates_and_boxes(g)
    g.physical.add(3, [2], name="Group")
    with g.parts.part("part"):
        g.model.geometry.add_box(30, 0, 0, 1, 1, 1)
    part = {(d, t) for d, ts in g.parts.get("part").entities.items()
            for t in ts}
    for dim in range(4):
        def resolve(ref):
            return resolve_to_dimtags(ref, default_dim=dim, session=g)
        assert resolve("small") == [(3, 1)]
        assert resolve("plate") == [(2, 1)]
        assert resolve("Group") == [(3, 2)]
        assert set(resolve("part")) == part
        assert resolve((3, 1)) == resolve([(3, 1)]) == [(3, 1)]
        assert as_dimtags((1, 1), dim) == as_dimtags([(1, 1)], dim) == [(1, 1)]


# ---------------------------------------------------------------------
# Damage cases
# ---------------------------------------------------------------------

def test_a_mixed_list(g):
    plates_and_boxes(g)
    refs = [1, (3, 2), "patch", [2, "small"], np.int64(1), 14]
    assert resolve_to_dimtags(refs, default_dim=2, session=g) == [
        (2, 1), (3, 2), (2, 2), (2, 2), (3, 1), (2, 1), (2, 14)]
    before = solids()
    g.model.transforms.translate([1, (3, 2), "patch"], 0, 0, 3, dim=2)
    assert occ.getCenterOfMass(2, 1) == pytest.approx((1, .5, 8))
    assert occ.getCenterOfMass(2, 2) == pytest.approx((1.75, .5, 8))
    after = solids()
    assert after[1] == before[1]
    assert after[2] == (8, (21, 1, 4))


def test_a_bool_in_a_list_is_refused(g):
    two_boxes(g)
    with pytest.raises(TypeError, match="bool"):
        resolve_to_dimtags([1, True], default_dim=2, session=g)


def test_a_surface_that_is_not_synchronised(g):
    """Made with ``sync=False``: OCC has it, the model does not yet."""
    occ.addBox(10, 0, 0, 1, 1, 1, tag=7)    # its faces are 1 to 6
    occ.synchronize()
    occ.addRectangle(0, 0, 5, 2, 1, tag=7)
    before = solids()
    assert list(before) == [7]
    assert (2, 7) not in gmsh.model.getEntities(2)
    g.model.transforms.translate(7, 0, 0, 3, dim=2)
    assert occ.getCenterOfMass(2, 7) == pytest.approx((1, .5, 8))
    assert solids() == before


def three_lines(g):
    """Lines 1 to 3, of 1, on points 1 to 6, far from the rest."""
    geo = g.model.geometry
    for x in (50, 51, 52):
        geo.add_line(geo.add_point(x, 0, 0), geo.add_point(x, 1, 0))


@pytest.mark.parametrize("op, areas", [
    ("cut", [1.5]), ("intersect", [.5]), ("fuse", [2]),
    ("fragment", [.5, 1.5]),
])
def test_surfaces_made_without_sync_are_not_the_lines(g, op, areas):
    """The numbers meant lines 1 and 2, without an error."""
    three_lines(g)
    geo = g.model.geometry
    assert geo.add_rectangle(0, 0, 0, 2, 1, sync=False) == 1
    assert geo.add_rectangle(1.5, 0, 0, .5, 1, sync=False) == 2
    made = getattr(g.model.boolean, op)(1, 2, dim=2)
    assert sorted(occ.getMass(2, t) for t in made) == pytest.approx(areas)
    assert area(t for _, t in gmsh.model.getEntities(2)) == \
        pytest.approx(sum(areas))


def test_extrude_takes_a_surface_made_without_sync(g):
    three_lines(g)
    assert g.model.geometry.add_rectangle(0, 0, 0, 2, 1, sync=False) == 1
    g.model.transforms.extrude(1, 0, 0, 3)
    assert solids() == {1: (6, (1, .5, 1.5))}


def test_a_line_made_without_sync_is_not_the_point(g):
    three_lines(g)
    geo = g.model.geometry
    line = geo.add_line(geo.add_point(0, 0, 0), geo.add_point(1, 0, 0),
                        sync=False)
    assert line == 4
    g.model.transforms.translate(line, 0, 0, 5, dim=1)
    occ.synchronize()
    assert occ.getCenterOfMass(1, line) == pytest.approx((.5, 0, 5))
    assert gmsh.model.getValue(0, 4, []) == pytest.approx((51, 1, 0))


def test_an_import_without_sync_joins_its_plates(g, tmp_path):
    """The numbers of the plates meant lines."""
    path = str(tmp_path / "plates.step")
    gmsh.model.add("plates")
    occ.addRectangle(0, 0, 0, 2, 1)
    occ.addRectangle(1, 0, 0, 2, 1)
    occ.synchronize()
    gmsh.write(path)
    gmsh.model.remove()
    three_lines(g)
    read = g.model.io.load_step(path, fuse=True, sync=False)
    occ.synchronize()
    assert list(read) == [2] and area(read[2]) == pytest.approx(3)


def test_a_mesh_without_occ(g, tmp_path):
    """Discrete shapes, as a mesh that was loaded has."""
    two_boxes(g)
    g.mesh.sizing.set_global_size(1)
    g.mesh.generation.generate(3)
    path = str(tmp_path / "boxes.msh")
    gmsh.option.setNumber("Mesh.SaveAll", 1)
    gmsh.write(path)
    gmsh.model.add("loaded")
    gmsh.merge(path)
    assert not occ.getEntities()
    faces = g.model.queries.boundary([1], dim=2)
    assert faces and {d for d, _ in faces} == {1}
    assert g.model.queries.adjacencies(1, dim=2)[0] == [1]
    assert list(g.model.select(1, dim=2).result()) == [(2, 1)]


def test_shapes_of_two_kernels(g):
    """Surface 50 is of the built-in kernel, solid 50 of OCC."""
    geo = gmsh.model.geo
    points = [geo.addPoint(*p, 0, tag=100 + i) for i, p in enumerate(
        ((0, 0), (1, 0), (1, 1), (0, 1)))]
    lines = [geo.addLine(points[i], points[i - 3], tag=200 + i)
             for i in range(4)]
    geo.addPlaneSurface([geo.addCurveLoop(lines)], 50)
    geo.synchronize()
    occ.addBox(5, 0, 0, 1, 1, 1, tag=50)
    occ.synchronize()
    q = g.model.queries
    assert sorted(t for _, t in q.boundary(50, dim=2, oriented=False)) == lines
    assert len(q.boundary(50)) == 6


@pytest.mark.parametrize("refs", [
    [99, "held", 70], [99, ["held"], 70], [99, "held", "other", 70],
    [99, ["held", "other"], 70], [99, ["held", 70]],
    [99, [70, "held", "other"]],
], ids=repr)
def test_a_name_that_synchronises_the_model(g, refs):
    """A label of a shape made with ``sync=False`` does it, when it is asked
    for: only then surface 70 is in the model.  Every dimension is read for
    number 99 before, which no shape has."""
    g.model.geometry.add_rectangle(0, 0, 5, 2, 1, label="other")
    occ.addRectangle(0, 0, 7, 2, 1, tag=70)
    g.labels.add(2, [70], "held")
    assert (2, 70) not in gmsh.model.getEntities(2)
    found = resolve_to_dimtags(refs, default_dim=1, session=g)
    assert found[0] == (1, 99)
    assert (2, 70) in gmsh.model.getEntities(2)
    assert found.count((2, 70)) == 2


def test_a_long_list_reads_the_model_once(g, monkeypatch):
    """It read every dimension for each tag."""
    two_boxes(g)
    reads = []
    for kernel in (gmsh.model, occ):
        read = kernel.getEntities
        monkeypatch.setattr(kernel, "getEntities", lambda *a, read=read: (
            reads.append(a), read(*a))[1])
    tags = [1, 5, 20, 99] * 500
    pairs = [1, (3, 1), 99, (2, 5)] * 500
    mixed = [1, "A", 20, [5, "B"], (3, 1), [99, 1]] * 400
    for dim in range(4):
        for size, most, resolve in (
                (2000, 5, lambda: as_dimtags(tags, dim)),
                (2000, 5, lambda: as_dimtags(pairs, dim)),
                (2000, 5, lambda: resolve_to_dimtags(
                    tags, default_dim=dim, session=g)),
                (2000, 5, lambda: resolve_to_dimtags(
                    pairs, default_dim=dim, session=g)),
                # and once more after the first name
                (3200, 10, lambda: resolve_to_dimtags(
                    mixed, default_dim=dim, session=g))):
            reads.clear()
            assert len(resolve()) == size
            assert len(reads) <= most


def test_a_single_reference_takes_the_dimension_asked(g):
    two_boxes(g)
    assert resolve_to_single_dimtag(2, default_dim=2, session=g) == (2, 2)
    assert resolve_to_single_dimtag(2, default_dim=3, session=g) == (3, 2)
