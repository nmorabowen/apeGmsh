"""``g.loads.line(..., target_form="element")``: a partial span and a ramp are
measured along the line, not along each mesh element (#2420, #3559).

The oracle is by hand: the total force of the load and its first moment about
the first point of the line are the same for every mesh.  For a load that runs
linearly from ``p`` at ``a`` to ``q`` at ``b`` along the line::

    F = (p + q) / 2 (b - a)      M = (b - a) / 6 (p (2a + b) + q (a + 2b))
"""
from __future__ import annotations

import math

import gmsh
import numpy as np
import pytest

DOWN = (0.0, 0.0, -1.0)
MESHES = (1, 2, 5, 7)


def _points(g, *xyz):
    return [g.model.geometry.add_point(*p) for p in xyz]


def _group(g, *lines, name="Line"):
    g.physical.add_curve(list(lines), name=name)


def _divide(line, n, progression=1.0):
    gmsh.model.mesh.setTransfiniteCurve(line, n + 1, "Progression", progression)


def _load(g, name="Line", **how):
    """Declare one element-form load and resolve it: its records."""
    g.loads.load_defs.clear()
    how.setdefault("direction", DOWN)
    g.loads.line(name, target_form="element", **how)
    return list(g.mesh.queries.get_fem_data(dim=1).elements.loads)


def _pieces(records):
    """Of each record: the points where the load begins and ends, the force
    there, in the direction of the element."""
    for r in records:
        nodes = gmsh.model.mesh.getElement(r.element_id)[1][:2]
        i, j = (np.array(gmsh.model.mesh.getNode(n)[0]) for n in nodes)
        w = r.params
        p = np.array([w[k] for k in ("wx", "wy", "wz")])
        q = np.array([w.get(k + "_end", w[k]) for k in ("wx", "wy", "wz")])
        a, b = w.get("aL", 0.0), w.get("bL", 1.0)
        assert 0.0 <= a < b <= 1.0
        yield i + a * (j - i), i + b * (j - i), p, q


def _resultants(records, first):
    """The total force, and its first moment about *first* by distance."""
    force, moment = np.zeros(3), np.zeros(3)
    for x, y, p, q in _pieces(records):
        h = float(np.linalg.norm(y - x))
        s, t = (float(np.linalg.norm(z - first)) for z in (x, y))
        force += h * (p + q) / 2
        moment += h / 6 * (p * (2 * s + t) + q * (s + 2 * t))
    return force, moment


def _by_hand(p, q, a, b):
    p, q = np.array(p, dtype=float), np.array(q, dtype=float)
    return ((p + q) / 2 * (b - a),
            (b - a) / 6 * (p * (2 * a + b) + q * (a + 2 * b)))


def _check(records, first, p, q, a, b):
    for got, want in zip(_resultants(records, first), _by_hand(p, q, a, b)):
        np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9)


def _along_x(records):
    """The load as a function of x: ``(x, y, z of its start, end, forces)``
    from left to right, whichever way the elements run."""
    out = []
    for x, y, p, q in _pieces(records):
        if x[0] > y[0]:
            x, y, p, q = y, x, q, p
        out.append((*x, *y, *p, *q))
    return np.array(sorted(out))


#: keywords -> the load by hand: the two ends (p, q), and the span
LOADS = {
    "uniform": (dict(magnitude=10.0), (0, 0, -10), (0, 0, -10), (0, 1)),
    "span": (dict(magnitude=10.0, span=(.25, .75)),
             (0, 0, -10), (0, 0, -10), (.25, .75)),
    "ramp": (dict(magnitude=(10.0, 20.0)), (0, 0, -10), (0, 0, -20), (0, 1)),
    "ramp in a span": (dict(magnitude=(10.0, 20.0), span=(.1, .83)),
                       (0, 0, -10), (0, 0, -20), (.1, .83)),
    "vector": (dict(q_xyz=(1.0, 2.0, 3.0), span=(.3, 1.0)),
               (1, 2, 3), (1, 2, 3), (.3, 1.0)),
    "two vectors": (dict(q_xyz=((1.0, 0.0, 3.0), (0.0, -2.0, 6.0)),
                         span=(.0, .6)), (1, 0, 3), (0, -2, 6), (0, .6)),
    "inside one element": (dict(magnitude=(5.0, 0.0), span=(.501, .502)),
                           (0, 0, -5), (0, 0, 0), (.501, .502)),
}


@pytest.mark.parametrize("n", MESHES)
@pytest.mark.parametrize("mesh", ("equal", "graded", "order 2", "reversed",
                                  "renumbered"))
@pytest.mark.parametrize("load", LOADS)
def test_the_resultants_do_not_depend_on_the_mesh(g, n, mesh, load):
    """A skew line of 6 m from (1, 2, 3), so nothing is an axis."""
    first, last = np.array((1., 2., 3.)), np.array((5., 4., 7.))
    line = g.model.geometry.add_line(*_points(g, first, last))
    _group(g, line)
    _divide(line, n, 1.4 if mesh == "graded" else 1.0)
    g.mesh.generation.generate(dim=1)
    if mesh == "order 2":
        g.mesh.generation.set_order(2)
    elif mesh == "reversed":
        g.mesh.editing.reverse([(1, line)])
    elif mesh == "renumbered":
        g.mesh.partitioning.renumber(dim=1, method="hilbert")
    how, p, q, (a, b) = LOADS[load]
    records = _load(g, **how)
    _check(records, first, p, q, 6 * a, 6 * b)
    if load != "inside one element" and (a, b) == (0, 1):
        assert len(records) == n


def _straight(g, n, x0=0.0, x1=4.0):
    line = g.model.geometry.add_line(*_points(g, (x0, 0, 0), (x1, 0, 0)))
    _group(g, line)
    _divide(line, n)
    g.mesh.generation.generate(dim=1)
    return line


def test_a_span_that_ends_inside_two_elements(g):
    """The first row of the card: a 4 m line in two elements."""
    _straight(g, 2)
    one, two = _load(g, magnitude=10.0, span=(.25, .75))
    same = {"wx": 0.0, "wy": 0.0, "wz": -10.0,
            "wx_end": 0.0, "wy_end": 0.0, "wz_end": -10.0}
    assert one.params == {**same, "aL": 0.5, "bL": 1.0}
    assert two.params == {**same, "aL": 0.0, "bL": 0.5}


def test_a_ramp_is_one_ramp(g):
    """The second row: 10 to 20 along 4 m in five elements."""
    _straight(g, 5)
    records = _load(g, magnitude=(10.0, 20.0))
    assert [(r.params["aL"], r.params["bL"]) for r in records] == [(0., 1.)] * 5
    np.testing.assert_allclose(
        [(r.params["wz"], r.params["wz_end"]) for r in records],
        [(-10, -12), (-12, -14), (-14, -16), (-16, -18), (-18, -20)])


@pytest.mark.parametrize("n, progression, k", [
    (3, 1.0, 1), (7, 1.0, 3), (7, 1.3, 2), (49, 1.0, 30), (20, 0.9, 17)])
@pytest.mark.parametrize("x0", (0.0, 1e6))
def test_a_span_that_ends_on_a_node(g, n, progression, k, x0):
    """Whole elements get the plain record, and no element a sliver."""
    line = g.model.geometry.add_line(*_points(g, (x0, 0, 0), (x0 + .7, 0, 0)))
    _group(g, line)
    _divide(line, n, progression)
    g.mesh.generation.generate(dim=1)
    x = sorted(gmsh.model.mesh.getNodes(1, line, True)[1][::3])
    at = (x[k] - x[0]) / (x[-1] - x[0])
    before = _load(g, magnitude=10.0, span=(0.0, at))
    after = _load(g, magnitude=10.0, span=(at, 1.0))
    assert (len(before), len(after)) == (k, n - k)
    for r in before + after:
        assert r.params == {"wx": 0.0, "wy": 0.0, "wz": -10.0}
    # the ends of a ramp are its two magnitudes, to the last digit
    ramp = _load(g, magnitude=(10.0, 20.0), span=(at, 1.0))
    assert (ramp[0].params["wz"], ramp[-1].params["wz_end"]) == (-10.0, -20.0)
    assert all((r.params["aL"], r.params["bL"]) == (0.0, 1.0) for r in ramp)


def test_a_span_narrower_than_the_node_tolerance_is_not_lost(g):
    _straight(g, 2)
    for a, b in ((.5, .5 + 1e-8), (.5 - 1e-8, .5), (.5 - 1e-8, .5 + 1e-8)):
        records = _load(g, magnitude=10.0, span=(a, b))
        force, _ = _resultants(records, np.zeros(3))
        assert force[2] == pytest.approx(-40.0 * (b - a), rel=1e-6)


def test_an_arc_is_measured_along_its_elements(g):
    """A quarter of a circle of radius 2 in 8 equal chords: the middle half
    is 4 of them, and a ramp has the mean of its two values."""
    geo = g.model.geometry
    a, c, b = _points(g, (2, 0, 0), (0, 0, 0), (0, 2, 0))
    arc = geo.add_arc(a, c, b)
    _group(g, arc)
    _divide(arc, 8)
    g.mesh.generation.generate(dim=1)
    chord = 4 * math.sin(math.pi / 32)
    half = _load(g, magnitude=10.0, span=(.25, .75))
    assert len(half) == 4 and all("aL" not in r.params for r in half)
    for how, total in ((dict(magnitude=10.0, span=(.2, .9)), 7 * 8),
                       (dict(magnitude=(10.0, 20.0)), 15 * 8),
                       (dict(magnitude=(10.0, 20.0), span=(.2, .9)), 10.5 * 8)):
        force, _ = _resultants(_load(g, **how), np.zeros(3))
        assert force[2] == pytest.approx(-total * chord, rel=1e-12)


@pytest.mark.parametrize("reverse", (False, True))
def test_a_closed_curve_begins_at_its_point(g, reverse):
    """A circle has one point, at angle 0, and runs counter-clockwise."""
    circle = g.model.geometry.add_circle(0, 0, 0, 1)
    _group(g, circle)
    _divide(circle, 8)
    g.mesh.generation.generate(dim=1)
    if reverse:
        g.mesh.editing.reverse([(1, circle)])
    for along in (None, "each", "chain"):
        records = _load(g, magnitude=10.0, span=(0.0, .25), along=along)
        middles = {round(math.degrees(math.atan2(*(x + y)[1::-1])), 6)
                   for x, y, _, _ in _pieces(records)}
        assert middles == {22.5, 67.5}


def _girder(g, cut):
    """10 m drawn from right to left, met by columns at x = 4 and x = 7."""
    geo = g.model.geometry
    right, left = _points(g, (10, 0, 0), (0, 0, 0))
    geo.add_line(right, left)
    if cut:
        for x in (4, 7):
            geo.add_line(*_points(g, (x, 0, -3), (x, 0, 0)))
        g.parts.fragment_all(dim=1)
    girder = [t for _, t in gmsh.model.getEntities(1)
              if abs(gmsh.model.occ.getCenterOfMass(1, t)[2]) < 1e-9]
    assert len(girder) == (3 if cut else 1)
    _group(g, *girder)
    for t in girder:
        _divide(t, round(gmsh.model.occ.getMass(1, t)))
    g.mesh.generation.generate(dim=1)
    return girder


@pytest.mark.parametrize("how", (
    dict(magnitude=(10.0, 20.0)),
    dict(magnitude=10.0, span=(.15, .62)),
    dict(magnitude=(10.0, 0.0), span=(.25, .9)),
    dict(magnitude=lambda p: p[0], span=(.15, .62)),
))
def test_a_chain_gives_what_the_girder_gave_before_the_cut(g, how):
    from apeGmsh import apeGmsh
    girder = _girder(g, cut=True)
    records = _load(g, along="chain", **how)
    got = _along_x(records)
    each = _along_x(_load(g, along="each", **how))
    if not callable(how["magnitude"]):
        p, q = np.broadcast_to(how["magnitude"], 2)
        a, b = how.get("span", (0, 1))
        _check(records, np.array((10., 0, 0)), (0, 0, -p), (0, 0, -q),
               10 * a, 10 * b)
        # every line on its own: each has the force of the whole load, scaled
        assert each.shape != got.shape or not np.allclose(each, got)
    with pytest.raises(ValueError, match=(
            r"Target 'Line': lines \[\d+, \d+\] touch at \((4|7), 0, 0\).*"
            r"along='each'.*along='chain'")):
        _load(g, **how)
    # uniform over the full length: nothing to measure
    assert len(_load(g, magnitude=10.0)) == 10
    assert len(girder) == 3
    # the pieces of a partition are still the three lines, and one chain
    g.mesh.partitioning.partition(4)
    np.testing.assert_allclose(
        _along_x(_load(g, along="chain", **how)), got, atol=1e-12)
    with pytest.raises(ValueError, match="touch at"):
        _load(g, **how)
    with apeGmsh(model_name="whole", verbose=False) as whole:
        _girder(whole, cut=False)
        np.testing.assert_allclose(
            got, _along_x(_load(whole, **how)), atol=1e-9)


def test_lines_apart_are_measured_one_by_one(g):
    geo = g.model.geometry
    lines = [geo.add_line(*_points(g, (0, y, 0), (length, y, 0)))
             for y, length in ((0, 4), (3, 2))]
    _group(g, *lines)
    for t in lines:
        _divide(t, 5)
    g.mesh.generation.generate(dim=1)
    how = dict(magnitude=(10.0, 20.0), span=(.3, .8))
    for along in (None, "each", "chain"):
        records = _load(g, along=along, **how)
        for y, length in ((0, 4), (3, 2)):
            own = [r for r, (x, *_) in zip(records, _pieces(records))
                   if abs(x[1] - y) < 1e-9]
            _check(own, np.array((0., y, 0)), (0, 0, -10), (0, 0, -20),
                   .3 * length, .8 * length)


def _lines(g, *ends, join=True):
    """One line for each pair of points; equal points are one if *join*."""
    known = {}
    tags = []
    for pair in ends:
        pts = [known[p] if join and p in known else _points(g, p)[0]
               for p in pair]
        known.update(zip(pair, pts))
        tags.append(g.model.geometry.add_line(*pts))
    _group(g, *tags)
    for t in tags:
        _divide(t, 2)
    g.mesh.generation.generate(dim=1)
    return tags


O, A, B, C = (0, 0, 0), (2, 0, 0), (5, 0, 0), (2, 3, 0)


@pytest.mark.parametrize("join", (True, False))
def test_lines_that_end_in_the_same_place_touch(g, join):
    """Joined by a node or not, as #2420 asks."""
    one, two = _lines(g, (O, A), (A, B), join=join)
    how = dict(magnitude=(10.0, 20.0))
    with pytest.raises(ValueError, match=(
            rf"lines \[{one}, {two}\] touch at \(2, 0, 0\)")):
        _load(g, **how)
    _check(_load(g, along="chain", **how), np.zeros(3),
           (0, 0, -10), (0, 0, -20), 0, 5)
    each = _load(g, along="each", **how)
    assert sorted((r.params["wz"], r.params["wz_end"]) for r in each) == [
        (-15, -20), (-15, -20), (-10, -15), (-10, -15)]


@pytest.mark.parametrize("ends, match", [
    (((O, A), (A, B), (A, C)), r"lines \[1, 2, 3\] branch or cross at \(2, 0, 0\)"),
    (((O, A), (B, A)), r"lines \[1, 2\] both end at \(2, 0, 0\)"),
    (((A, O), (A, B)), r"lines \[1, 2\] both begin at \(2, 0, 0\)"),
    (((O, A), (A, C), (C, O)), r"lines \[1, 2, 3\] close a loop"),
])
def test_a_chain_is_one_open_path(g, ends, match):
    _lines(g, *ends)
    with pytest.raises(ValueError, match=f"Target 'Line'.*{match}.*along='each'"):
        _load(g, magnitude=10.0, span=(0.0, .5), along="chain")
    # what the message proposes works
    assert _load(g, magnitude=10.0, span=(0.0, .5), along="each")


def test_a_line_that_ends_on_a_node_inside_another_touches_it(g):
    """A beam that stops at the middle node of a girder, joined by hand."""
    geo = g.model.geometry
    girder = geo.add_line(*_points(g, (0, 0, 0), (4, 0, 0)))
    beam = geo.add_line(*_points(g, (2, 3, 0), (2, 0, 0)))
    _group(g, girder, beam)
    for t in (girder, beam):
        _divide(t, 2)
    g.mesh.generation.generate(dim=1)
    # not joined, and its end is not at an end of the girder
    how = dict(magnitude=10.0, span=(0.0, .5))
    assert len(_load(g, **how)) == 2
    g.mesh.editing.remove_duplicate_nodes()
    with pytest.raises(ValueError, match=r"touch at \(2, 0, 0\)"):
        _load(g, **how)
    with pytest.raises(ValueError, match=r"branch or cross at \(2, 0, 0\)"):
        _load(g, along="chain", **how)
    assert len(_load(g, along="each", **how)) == 2


def test_other_values_of_along_raise_at_the_call(g):
    with pytest.raises(ValueError, match="along"):
        g.loads.line("Line", magnitude=1.0, along="line", target_form="element")
    assert not g.loads.load_defs
    g.loads.line("Line", magnitude=1.0, along="chain", target_form="element")
    assert "along=chain" in g.loads.summary()["params"][0]


@pytest.mark.parametrize("scatter", (False, True))
@pytest.mark.parametrize("how", (
    dict(magnitude=(10.0, 20.0)), dict(magnitude=10.0, span=(.13, .62)),
    dict(magnitude=lambda p: p[0], span=(.13, .62)), dict(magnitude=10.0)))
def test_the_pieces_of_a_partition_are_the_line(g, scatter, how):
    _straight(g, 9)
    tags = [int(t) for block in gmsh.model.mesh.getElements()[1] for t in block]

    def resolved():
        return sorted(((r.element_id, r.params) for r in _load(g, **how)),
                      key=lambda r: r[0])

    want = resolved()
    if scatter:
        g.mesh.partitioning.partition_explicit(
            3, tags, [i % 3 + 1 for i in range(len(tags))])
    else:
        g.mesh.partitioning.partition(3)
    assert len(gmsh.model.getEntities(1)) > 1
    assert resolved() == want


@pytest.mark.parametrize("order", (1, 2))
@pytest.mark.parametrize("version", (2.2, 4.1))
def test_a_line_of_a_file(g, tmp_path, version, order):
    """Without geometry.  Version 2.2 does not say which points end a curve,
    so the orientation of the elements gives its direction."""
    from apeGmsh import apeGmsh
    _straight(g, 5, x0=4.0, x1=0.0)
    if order == 2:
        g.mesh.generation.set_order(2)
    path = tmp_path / "line.msh"
    gmsh.option.setNumber("Mesh.MshFileVersion", version)
    gmsh.write(str(path))
    gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
    with apeGmsh(model_name="read", verbose=False) as read:
        read.model.io.load_msh(path)
        how = dict(magnitude=(10.0, 20.0), span=(.1, .7))
        _check(_load(read, **how), np.array((4., 0, 0)),
               (0, 0, -10), (0, 0, -20), .4, 2.8)
        # against the direction of the curve, which only 4.1 still knows
        read.mesh.editing.reverse([(1, 1)])
        _check(_load(read, **how),
               np.array((4. if version == 4.1 else 0., 0, 0)),
               (0, 0, -10), (0, 0, -20), .4, 2.8)


def test_what_cannot_be_measured_raises(g):
    """By hand: a curve whose ends the model does not say, with elements that
    run both ways, then one that is closed, then one that is two paths."""
    def discrete(name, xyz, elements):
        t = gmsh.model.addDiscreteEntity(1)
        first = int(gmsh.model.mesh.getMaxNodeTag()) + 1
        gmsh.model.mesh.addNodes(
            1, t, range(first, first + len(xyz)), np.ravel(xyz).astype(float))
        gmsh.model.mesh.addElementsByType(
            t, 1, [], [first + n for e in elements for n in e])
        _group(g, t, name=name)

    row = [(x, 0, 0) for x in range(4)]
    discrete("both ways", row, [(0, 1), (2, 1), (2, 3)])
    discrete("closed", [(0, 0, 1), (1, 0, 1), (0, 1, 1)], [(0, 1), (1, 2), (2, 0)])
    discrete("two", [(x, 0, 2) for x in range(4)], [(0, 1), (2, 3)])
    # each element its own nodes, as crack() leaves them
    discrete("loose", [(0, 0, 3), (1, 0, 3), (1, 0, 3), (4, 0, 3)],
             [(2, 3), (0, 1)])
    discrete("closed, loose", [(0, 0, 4), (1, 0, 4), (0, 1, 4), (0, 0, 4)],
             [(0, 1), (1, 2), (2, 3)])
    for name, match in (("both ways", "which end"), ("closed", "is closed"),
                        ("closed, loose", "is closed"),
                        ("two", "not one path")):
        with pytest.raises(ValueError, match=f"Target '{name}'.*{match}"):
            _load(g, name, magnitude=10.0, span=(0.0, .5))
        assert _load(g, name, magnitude=10.0)
    _check(_load(g, "loose", magnitude=(10.0, 20.0), span=(0.0, .5)),
           np.array((0., 0, 3)), (0, 0, -10), (0, 0, -20), 0, 2)


def test_every_way_to_name_the_target(g):
    """Group, label, tag, part and instance, a curve named twice, and two
    groups that share one."""
    from apeGmsh import Part
    with g.parts.part("frame"):
        line = g.model.geometry.add_line(*_points(g, (0, 0, 0), (4, 0, 0)))
    beam = Part("beam")
    with beam:
        beam.model.geometry.add_line(
            beam.model.geometry.add_point(0, 0, 0),
            beam.model.geometry.add_point(4, 0, 0))
    g.parts.add(beam, label="there", translate=(0, 5, 0))
    other = next(t for _, t in gmsh.model.getEntities(1) if t != line)
    _group(g, line)
    _group(g, line, other, name="Both")
    g.labels.add(1, [line], "axis")
    for t in (line, other):
        _divide(t, 3)
    g.mesh.generation.generate(dim=1)
    how = dict(magnitude=(10.0, 20.0), span=(.2, .7))

    def resolved(target=None, **where):
        g.loads.load_defs.clear()
        g.loads.line(target, direction=DOWN, target_form="element",
                     **where, **how)
        return list(g.mesh.queries.get_fem_data(dim=1).elements.loads)

    want = resolved(pg="Line")
    _check(want, np.zeros(3), (0, 0, -10), (0, 0, -20), .8, 2.8)
    for where in ({"label": "axis"}, {"tag": [(1, line)]}, {"target": "axis"},
                  {"target": "frame"}):
        assert resolved(**where) == want
    there = resolved("there")
    _check(there, np.array((0., 5, 0)), (0, 0, -10), (0, 0, -20), .8, 2.8)
    assert resolved(pg="Both") == want + there
    # as a uniform load: the target names it twice, so it is loaded twice
    assert resolved(tag=[(1, line), (1, line)]) == want + want


@pytest.mark.parametrize("n", MESHES)
def test_a_callable_gives_the_value_in_the_middle_of_the_loaded_part(g, n):
    """Exact for a linear field: q(x) = 10 + 2.5 x on (1, 3)."""
    _straight(g, n)
    how = dict(magnitude=lambda p: 10.0 + 2.5 * p[0])
    records = _load(g, span=(.25, .75), **how)
    assert _resultants(records, np.zeros(3))[0][2] == pytest.approx(-30.0)
    for x, y, p, q in _pieces(records):
        assert p[2] == q[2] == pytest.approx(-10 - 1.25 * (x[0] + y[0]))
    # the full span: one value on each element, at its middle
    for r, (x, y, p, _) in zip(full := _load(g, **how), _pieces(full)):
        assert set(r.params) == {"wx", "wy", "wz"}
        assert p[2] == pytest.approx(-10 - 1.25 * (x[0] + y[0]))


@pytest.mark.parametrize("n", (1, 2, 4))
def test_a_callable_on_a_span_off_the_centre_has_the_right_total(g, n):
    """q(x) = 10 x on the second half of 4 m: 60, and not the 40 of its value
    at the middle of each element, one element included."""
    _straight(g, n)
    records = _load(g, magnitude=lambda p: 10.0 * p[0], span=(.5, 1.0))
    assert _resultants(records, np.zeros(3))[0][2] == pytest.approx(-60.0)
    if n == 1:
        assert records[0].params == {
            "wx": 0.0, "wy": 0.0, "wz": -30.0,
            "wx_end": 0.0, "wy_end": 0.0, "wz_end": -30.0,
            "aL": 0.5, "bL": 1.0}


def _arch(g):
    """Half a circle of radius 2 in the XZ plane, in 7 elements."""
    a, c, b = _points(g, (2, 0, 0), (0, 0, 0), (-2, 0, 0))
    top = _points(g, (0, 0, 2))[0]
    arcs = [g.model.geometry.add_arc(a, c, top),
            g.model.geometry.add_arc(top, c, b)]
    _group(g, *arcs)
    _divide(arcs[0], 3)
    _divide(arcs[1], 4)
    g.mesh.generation.generate(dim=1)


@pytest.mark.parametrize("magnitude", (10.0, -3.0, lambda p: 1.0 + p[2]))
def test_a_normal_load_has_the_normal_of_each_element(g, magnitude):
    """The third row.  Pressure from the centre pushes outwards, and the
    force on an element is that of the nodal form."""
    _arch(g)
    how = dict(magnitude=magnitude, normal=True, away_from=(0, 0, 0))
    records = _load(g, **how)
    assert len(records) == 7
    for r, (x, y, p, _) in zip(records, _pieces(records)):
        assert set(r.params) == {"wx", "wy", "wz"}
        middle = (x + y) / 2
        size = magnitude(middle) if callable(magnitude) else magnitude
        np.testing.assert_allclose(
            p, size * middle / np.linalg.norm(middle), atol=1e-12)
    force, _ = _resultants(records, np.zeros(3))
    g.loads.load_defs.clear()
    g.loads.line("Line", **how)
    nodal = g.mesh.queries.get_fem_data(dim=1).nodes.loads
    np.testing.assert_allclose(
        force, sum(np.array(r.force_xyz) for r in nodal), atol=1e-12)


def test_a_normal_ramp_has_the_size_of_the_ramp(g):
    _arch(g)
    records = _load(g, magnitude=(10.0, 20.0), normal=True, along="chain",
                    away_from=(0, 0, 0))
    ends = []
    for x, y, p, q in _pieces(records):
        out = (x + y) / np.linalg.norm(x + y)
        ends.append((p @ out, q @ out))
        for v in (p, q):
            np.testing.assert_allclose(v, (v @ out) * out, atol=1e-12)
    ends = np.array(ends)
    assert (ends[0, 0], ends[-1, 1]) == pytest.approx((10, 20))
    np.testing.assert_allclose(ends[1:, 0], ends[:-1, 1])
    assert np.all(np.diff(ends[:, 0]) > 0)


def test_a_normal_load_takes_its_sign_from_the_surface(g):
    """Without ``away_from``: a positive magnitude pushes into the plate."""
    g.model.geometry.add_rectangle(0, 0, 0, 4, 1)
    bottom = next(t for d, t in gmsh.model.getEntities(1)
                  if gmsh.model.occ.getCenterOfMass(d, t)[1] < 1e-9)
    _group(g, bottom)
    _divide(bottom, 3)
    g.mesh.generation.generate(dim=2)
    records = _load(g, magnitude=10.0, normal=True, span=(.25, .75))
    np.testing.assert_allclose(
        _resultants(records, np.zeros(3))[0], (0, 20, 0), atol=1e-9)


def test_a_normal_load_without_a_side_raises_as_in_nodal_form(g):
    _straight(g, 2)
    with pytest.raises(ValueError, match="no adjacent surface"):
        _load(g, magnitude=10.0, normal=True)


def test_the_records_are_in_the_file(g, tmp_path):
    from apeGmsh.mesh.FEMData import FEMData
    _straight(g, 5)
    g.loads.line("Line", magnitude=(10.0, 20.0), span=(.25, .75),
                 target_form="element")
    fem = g.mesh.queries.get_fem_data(dim=1)
    path = str(tmp_path / "model.h5")
    fem.to_h5(path)
    back = list(FEMData.from_h5(path).elements.loads)
    assert [(r.element_id, r.params) for r in back] == [
        (r.element_id, r.params) for r in fem.elements.loads]


def test_path():
    from apeGmsh.core.LoadsComposite import _path
    assert _path([(2, 3), (2, 1), (3, 4)]) == [(1, False), (0, True), (2, True)]
    assert _path([(1, 2), (3, 2), (3, 1)]) == [(0, True), (1, False), (2, True)]
    assert _path([(1, 2), (2, 3), (2, 4)]) is None
    assert _path([(1, 2), (3, 4)]) is None
    assert _path([(1, 2), (3, 4), (4, 3)]) is None


def test_places_are_the_same_across_a_cell_border():
    from apeGmsh.core.LoadsComposite import _places
    p = [np.array(v) for v in ((.9999, 0, 0), (1.0001, 0, 0), (1.5, 0, 0),
                               (0.9999, -.0004, 0))]
    assert _places(p, 1e-3) == [0, 0, 2, 0]
