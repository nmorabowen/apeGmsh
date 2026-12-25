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
    _add(g, kind, "k0")
    _add(g, kind, "k1",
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
    """Their tags are those that the faces of the section get."""
    with g.parts.part("other"):
        for i, tag in enumerate(range(20, 80)):
            gmsh.model.occ.addBox(5 + i, 5, 0, .5, .5, .5, tag=tag)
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
    return (forms(inst.entities), inst.bbox and _form_box(inst.bbox),
            {n: forms(g.labels._entities_by_dim(n)) for n in inst.label_names})


def _form_box(box):
    return tuple(round(v, 6) + 0. for v in box)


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
    assert sum(gmsh.model.occ.getMass(top, t)
               for t in inst.entities[top]) == pytest.approx(size)
    assert {(d, t) for d, ts in inst.entities.items() for t in ts} \
        == set(gmsh.model.getEntities())


@pytest.mark.parametrize("placed", (False, True), ids=("origin", "placed"))
@pytest.mark.parametrize("other", OTHERS)
@pytest.mark.parametrize("kind", BUILDERS)
def test_the_section_and_the_others(g, alone, kind, other, placed):
    want = alone(kind, placed)
    OTHERS[other](g, kind)
    for d in range(4):      # a label and a group on all that is there
        tags = [t for _, t in gmsh.model.getEntities(d)]
        if tags:
            g.labels.add(d, tags, name=f"old{d}")
            g.physical.add(d, tags, name=f"group{d}")
    before = _model(g)

    inst = _add(g, kind, placed=placed)

    assert _section(g, inst) == want
    own = {(d, t) for d, ts in inst.entities.items() for t in ts}
    after = _model(g)
    assert set(after["entities"]) == set(before["entities"]) | own
    assert not own & set(before["entities"])
    assert before["registered"] <= after["registered"]
    for what in ("entities", "bounds", "labels", "groups", "parts"):
        assert {k: after[what].get(k) for k in before[what]} == before[what]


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
    entities, box, labels = _section(g, copy)
    assert (entities, box) == alone(kind, True)[:2]
    assert {n.removeprefix("copy.") for n in labels} - {"copy"} \
        == {n.removeprefix("new.") for n in inst.label_names} - {"new"}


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
    with g.loads.case("dead"):
        for name in volume:
            g.loads.gravity(name, density=7.85)
    fem = g.mesh.queries.get_fem_data(dim=3)
    weight = {name: sum(
        r.force_xyz[2] for r in fem.nodes.loads
        if r.node_id in set(fem.nodes.select(name).ids.tolist()))
        for name in volume}
    total = sum(r.force_xyz[2] for r in fem.nodes.loads)
    assert total == pytest.approx(-9.81 * 7.85 * sum(volume.values()))
    assert all(weight.values())
    # the webs hold the beam: they share its end nodes
    for name in ("c1", "c2"):
        assert set(fem.nodes.select(name).ids.tolist()) \
            & set(fem.nodes.select("beam").ids.tolist())
