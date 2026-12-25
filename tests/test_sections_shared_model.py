"""A section of ``g.sections`` in a model that already has shapes (#3551).

The builders extruded the first surface of the whole model, sliced the whole
model at the origin and labelled by a search over the whole model.  The oracle
is the same call in an empty model, and the closed form of the volume or area.
"""
from __future__ import annotations

import math

import gmsh
import pytest

from apeGmsh import apeGmsh
from apeGmsh.core._model_boolean import _boundary_closure

W = dict(bf=.15, tf=.01, h=.2, tw=.007)

#: builder: its arguments, the pieces, their volume or area together
BUILDERS = {
    "W_solid": (dict(W, length=1.), 7, .0044),
    "rect_solid": (dict(b=.2, h=.3, length=1.), 1, .06),
    "rect_hollow": (dict(b=.2, h=.3, t=.03, length=1.), 1, .06 - .14 * .24),
    "pipe_solid": (dict(r=.1, length=1.), 1, math.pi * .01),
    "pipe_hollow": (dict(r_outer=.1, t=.04, length=1.), 1,
                    math.pi * (.01 - .0036)),
    "angle_solid": (dict(b=.1, h=.15, t=.01, length=1.), 3, .0024),
    "channel_solid": (dict(W, length=1.), 5, .0044),
    "tee_solid": (dict(W, length=1.), 4, .0029),
    "W_shell": (dict(W, length=1.), 3, .5),
    "W_face": (W, 1, .0044),
    "rect_face": (dict(b=.2, h=.3), 1, .06),
    "rect_hollow_face": (dict(b=.2, h=.3, t=.03), 1, .06 - .14 * .24),
    "pipe_face": (dict(r=.1), 1, math.pi * .01),
    "pipe_hollow_face": (dict(r=.1, t=.04), 1, math.pi * (.01 - .0036)),
    "angle_face": (dict(b=.1, h=.15, t=.01), 1, .0024),
    "channel_face": (W, 1, .0044),
    "tee_face": (W, 1, .0029),
}
# 2 (bf tf) + h tw = .0044; one flange and the stem: .0029
SOLIDS = [k for k in BUILDERS if k.endswith(("solid", "hollow"))]


def _place(kind, placed):
    if not placed:
        return {}
    if kind.endswith("_face"):
        return dict(translate=(1., .5), rotate=30.)
    return dict(anchor="midspan", align="x", translate=(1., .5, .2),
                rotate=(.3, 0, 0, 1))


def _add(g, kind, label="new", placed=False, **place):
    return getattr(g.sections, kind)(
        label=label, **BUILDERS[kind][0], **(place or _place(kind, placed)))


# What is in the model before.  Each stands at the origin, on the planes of
# the section, and away from it.

def _w(g, kind):
    _add(g, "W_solid", "w0")
    _add(g, "W_solid", "w1", translate=(3., 0, 0))


def _own_kind(g, kind):
    """Also where the placed section comes to stand."""
    _add(g, kind, "k0")
    _add(g, kind, "k1", placed=True)
    _add(g, kind, "k2",
         translate=(3., 0) if kind.endswith("_face") else (3., 0, 0))


def _boxes(g, kind):
    with g.parts.part("other"):
        for x in (-.15, 5):
            g.model.geometry.add_box(x, x, 0, .3, .3, .3)


def _plates(g, kind):
    with g.parts.part("other"):
        for x in (-.15, 5):
            g.model.geometry.add_rectangle(x, x, 0, .3, .3)


def _lines(g, kind):
    add = g.model.geometry
    with g.parts.part("other"):
        for x in (0, 5):
            add.add_line(add.add_point(x, x, 0), add.add_point(x, x, 1))


def _numbered_boxes(g, kind):
    """Ten boxes have the faces 1 to 60, so the next face is number 61 too."""
    with g.parts.part("other"):
        for i in range(10):
            gmsh.model.occ.addBox(5 + i, 5, 0, .5, .5, .5, tag=61 + i)
        gmsh.model.occ.synchronize()


OTHERS = {"W": _w, "own_kind": _own_kind, "box": _boxes, "plate": _plates,
          "line": _lines, "numbered": _numbered_boxes}


def _form(dim, tag):
    """Size, centre and box of an entity."""
    occ = gmsh.model.occ
    box = gmsh.model.getBoundingBox(dim, tag)
    if dim:
        box = (occ.getMass(dim, tag), *occ.getCenterOfMass(dim, tag), *box)
    return tuple(round(v, 6) + 0. for v in box)


def _section(g, inst):
    """All of the section and of its labels, without the tags."""
    def forms(by_dim):
        return {d: sorted(_form(d, t) for t in tags)
                for d, tags in by_dim.items()}
    return (forms(inst.entities), tuple(round(v, 6) + 0. for v in inst.bbox),
            {n: forms(g.labels._entities_by_dim(n)) for n in inst.label_names})


def _model(g):
    """All that is in the model, with the tags."""
    return dict(
        entities={e: _form(*e) for e in gmsh.model.getEntities()},
        bounds={e: gmsh.model.getAdjacencies(*e)[1].tolist()
                for e in gmsh.model.getEntities()},
        labels={n: g.labels._entities_by_dim(n) for n in g.labels.get_all()},
        groups={(d, t): (gmsh.model.getPhysicalName(d, t),
                         gmsh.model.getEntitiesForPhysicalGroup(d, t).tolist())
                for d, t in g.physical.get_all()},
        parts={n: (i.entities, i.bbox, i.label_names, g.parts._made_of(i))
               for n, i in g.parts.instances.items()},
        registered=set(g.model._metadata))


@pytest.fixture(scope="module")
def alone():
    """``(kind, placed)``: the section in an empty model."""
    known = {}

    def get(kind, placed):
        if (kind, placed) not in known:
            name = gmsh.model.getCurrent()
            with apeGmsh(model_name="alone", verbose=False) as g:
                known[kind, placed] = _section(
                    g, _add(g, kind, placed=placed))
            gmsh.model.setCurrent(name)
        return known[kind, placed]
    return get


@pytest.mark.parametrize("placed", (False, True), ids=("origin", "placed"))
@pytest.mark.parametrize("kind", BUILDERS)
def test_the_first_section(g, kind, placed):
    _, pieces, size = BUILDERS[kind]
    inst = _add(g, kind, placed=placed)
    top = max(inst.entities)
    assert len(inst.entities[top]) == pieces
    # OCC measures a circle that was moved to 1 % only
    rel = .01 if placed and "pipe" in kind else 1e-6
    assert sum(gmsh.model.occ.getMass(top, t)
               for t in inst.entities[top]) == pytest.approx(size, rel=rel)
    assert {(d, t) for d, ts in inst.entities.items() for t in ts} \
        == set(gmsh.model.getEntities())


@pytest.mark.parametrize("placed", (False, True), ids=("origin", "placed"))
@pytest.mark.parametrize("other", OTHERS)
@pytest.mark.parametrize("kind", BUILDERS)
def test_the_section_and_the_others(g, alone, kind, other, placed):
    OTHERS[other](g, kind)
    for d in range(4):      # a label and a group on all that is there
        tags = [t for _, t in gmsh.model.getEntities(d)]
        if tags:
            g.labels.add(d, tags, name=f"old{d}")
            g.physical.add(d, tags, name=f"group{d}")
    _add_and_compare(g, alone, kind, placed)


def _add_and_compare(g, alone, kind, placed):
    """Rule 1: the section is that of an empty model, and what was in the
    model is the same as before."""
    want = alone(kind, placed)
    before = _model(g)

    inst = _add(g, kind, placed=placed)

    assert _section(g, inst) == want
    own = {(d, t) for d, ts in inst.entities.items() for t in ts}
    after = _model(g)
    assert set(after["entities"]) == set(before["entities"]) | own
    assert not own & set(before["entities"])
    assert before["registered"] <= after["registered"] \
        <= before["registered"] | own
    for what in ("entities", "bounds", "labels", "groups", "parts"):
        assert {k: after[what].get(k) for k in before[what]} == before[what]


# Shapes that nothing names: ``slice()`` deleted the plates and lines.

def _slab_on_columns(g):
    with g.parts.part("slab"):
        g.model.geometry.add_rectangle(-1, -1, .5, 6, 2)
    _add(g, "W_solid", "c1")
    _add(g, "W_solid", "c2", translate=(4., 0, 0))
    g.parts.fragment_all()


def _slabs_that_overlap(g):
    for x in (-1, 1):
        with g.parts.part(f"slab{x}"):
            g.model.geometry.add_rectangle(x, -1, 0, 4, 4)
    g.parts.fragment_all()


def _braces_that_cross(g):
    add = g.model.geometry
    for a, b in ((0, 3), (3, 0)):
        with g.parts.part(f"brace{a}"):
            add.add_line(add.add_point(a, 0, 0), add.add_point(b, 0, 3))
    g.parts.fragment_all()


def _raw(g):
    occ = gmsh.model.occ
    occ.addRectangle(-1, -1, 0, 3, 3)
    occ.addLine(occ.addPoint(0, 0, 0), occ.addPoint(0, 0, 2))
    occ.addPoint(5, 5, 5)
    occ.addBox(5, 0, 0, 1, 1, 1)
    occ.synchronize()


UNNAMED = {"slab": _slab_on_columns, "slabs": _slabs_that_overlap,
           "braces": _braces_that_cross, "raw": _raw}


@pytest.mark.parametrize("placed", (False, True), ids=("origin", "placed"))
@pytest.mark.parametrize("other", UNNAMED)
@pytest.mark.parametrize("kind", BUILDERS)
def test_the_section_and_shapes_without_a_name(g, alone, kind, other, placed):
    UNNAMED[other](g)
    dim = 1 if other == "braces" else 2
    names = g.labels._names_by_entity()
    assert any(e not in g.model._metadata and e not in names
               and not len(gmsh.model.getAdjacencies(*e)[0])
               for e in gmsh.model.getEntities(dim))
    _add_and_compare(g, alone, kind, placed)


def test_a_raw_plate_that_is_not_synchronized(g):
    gmsh.model.occ.addRectangle(5, 5, 0, 2, 2)
    _add(g, "W_solid")
    assert [gmsh.model.occ.getMass(2, t) for _, t in gmsh.model.getEntities(2)
            if not len(gmsh.model.getAdjacencies(2, t)[0])] \
        == pytest.approx([4.])


def test_the_mesh_of_a_slab_after_one_more_section(g):
    _slab_on_columns(g)
    _add(g, "W_solid", translate=(9., 0, 0))
    g.mesh.sizing.set_global_size(.5)
    g.mesh.generation.generate(3)
    meshed = 0.
    for t in g.parts.get("slab").entities[2]:
        for tags in gmsh.model.mesh.getElements(2, t)[1]:
            meshed += sum(gmsh.model.mesh.getElementQualities(tags, "volume"))
    assert meshed == pytest.approx(12.)


@pytest.mark.parametrize("kind", BUILDERS)
def test_placed_sections_mesh(g, kind):
    """No other operation follows the placing.  With the second, a curve loop
    has the number of a curve that the move of the first replaced."""
    size = BUILDERS[kind][2]
    for i in range(3):
        where = (2. * i + 1, 0) if kind.endswith("_face") else (2. * i + 1, 0, 0)
        inst = _add(g, kind, f"s{i}", translate=where)
        assert g.model.geometry.find_stale_metadata() == []
        assert set(_boundary_closure([
            (d, t) for d, t in g.parts._made_of(inst)])) \
            == {(d, t) for d, ts in inst.entities.items() for t in ts} \
            <= set(gmsh.model.getEntities())
    dim = max(inst.entities)
    g.mesh.sizing.set_global_size(.04 if "pipe" in kind else .2)
    g.mesh.generation.generate(dim)
    for i in range(3):
        meshed = 0.
        for t in g.labels.entities(f"s{i}", dim=dim):
            for etype, tags in zip(*gmsh.model.mesh.getElements(dim, t)[:2]):
                meshed += sum(gmsh.model.mesh.getElementQualities(
                    tags, "volume"))
        assert meshed == pytest.approx(size, rel=.05 if "pipe" in kind else 1e-6)


@pytest.mark.parametrize("kind", ("W_solid", "rect_hollow", "W_shell"))
def test_a_copy_of_a_placed_section(g, alone, kind):
    inst = _add(g, kind, placed=True)
    copy = inst.edit.copy(label="copy")
    entities, box, _ = _section(g, copy)
    want, want_box, _ = alone(kind, True)
    top = max(want)
    assert (entities[top], box) == (want[top], want_box)
    assert not set(copy.entities[top]) & set(inst.entities[top])


def test_two_placed_sections_that_cross_are_joined(g):
    _add(g, "rect_solid", "a", translate=(1., 0, 0))
    _add(g, "rect_solid", "b", anchor="midspan", align="x",
         translate=(1., 0, .5))
    g.parts.fragment_pair("a", "b")
    # each .06, and the part of both .2 x .2 x .3
    volume = {n: sum(gmsh.model.occ.getMass(3, t)
                     for t in g.parts.get(n).entities[3]) for n in "ab"}
    assert volume == pytest.approx({"a": .06, "b": .06})
    assert sum(gmsh.model.occ.getMass(*e) for e in gmsh.model.getEntities(3)) \
        == pytest.approx(.12 - .012)


def test_a_frame_of_two_columns_and_a_beam(g):
    """The beam ends on the webs of the columns."""
    column = dict(bf=.3, tf=.02, h=.4, tw=.02, length=3.)
    g.sections.W_solid(label="c1", **column)
    g.sections.W_solid(label="c2", translate=(4., 0, 0), **column)
    g.sections.W_solid(bf=.2, tf=.02, h=.3, tw=.02, length=3.98, label="beam",
                       align="x", translate=(.01, 0, 2.))
    g.parts.fragment_all()
    g.mesh.sizing.set_global_size(.3)
    g.mesh.generation.generate(3)
    volume = {"c1": 3. * .02, "c2": 3. * .02, "beam": 3.98 * .014}
    for name in volume:
        with g.loads.case(name):
            g.loads.gravity(name, density=7.85)
    fem = g.mesh.queries.get_fem_data(dim=3)
    weight = {name: sum(r.force_xyz[2] for r in fem.nodes.loads
                        if r.pattern == name) for name in volume}
    assert weight == pytest.approx(
        {name: -9.81 * 7.85 * v for name, v in volume.items()})
    # the webs hold the beam: they share its end nodes
    for name in ("c1", "c2"):
        assert set(fem.nodes.select(name).ids) \
            & set(fem.nodes.select("beam").ids)
