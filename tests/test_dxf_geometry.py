"""DXF import: every curve lands where ezdxf says it is, or is named in a
warning (#3487).

The oracle is ezdxf reading the same file: ``path.make_path`` flattened
to a polyline, in world coordinates.  Imported curves are sampled through
``gmsh.model.getValue``.  The two polylines must lie within ``TOL`` of
each other in both directions (so neither a missing piece nor an extra
one passes), and their lengths must agree within ``LENGTH_RTOL``.

ezdxf evaluates a B-spline from parameter 0 to its last knot.  That is
the curve only when the knots are clamped and start at 0; the other
splines are compared against scipy's de Boor evaluation over the knots'
own domain.
"""
from __future__ import annotations

import math
import warnings

import gmsh
import numpy as np
import pytest

ezdxf = pytest.importorskip("ezdxf")
from ezdxf import path as ezpath  # noqa: E402

#: Largest distance between the two polylines.  Both chord errors are
#: below 1e-5 at the sizes drawn here (up to 10 units).
TOL = 2e-5
LENGTH_RTOL = 1e-5

UP = (0, 0, 1)
MIRRORED = (0, 0, -1)
TILTED = (1.0, 2.0, 3.0)


# -- oracle ------------------------------------------------------------


def _ezdxf_points(entity) -> np.ndarray:
    pts = ezpath.make_path(entity, segments=64, level=9).flattening(1e-6, segments=16)
    return np.array([tuple(p) for p in pts], dtype=float)


def _curve_points(tag: int, n: int = 3001) -> np.ndarray:
    lo, hi = gmsh.model.getParametrizationBounds(1, tag)
    u = np.linspace(lo[0], hi[0], n)
    return np.asarray(gmsh.model.getValue(1, tag, u), dtype=float).reshape(-1, 3)


def _length(polyline: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(polyline, axis=0), axis=1).sum())


def _worst_distance(points: np.ndarray, polylines: list[np.ndarray]) -> float:
    """Largest distance from any of *points* to the nearest polyline."""
    a = np.concatenate([p[:-1] for p in polylines])
    d = np.concatenate([np.diff(p, axis=0) for p in polylines])
    dd = np.maximum((d * d).sum(axis=1), 1e-300)
    worst = 0.0
    for p in points:
        t = np.clip(((p - a) * d).sum(axis=1) / dd, 0.0, 1.0)
        gap = p - (a + t[:, None] * d)
        worst = max(worst, float(np.sqrt((gap * gap).sum(axis=1).min())))
    return worst


def _assert_same_curves(tags, expected: list[np.ndarray]) -> None:
    got = [_curve_points(t) for t in tags]
    assert got, "no curve imported"
    assert _worst_distance(np.concatenate([p[::10] for p in got]), expected) < TOL
    every = np.concatenate(expected)
    step = max(1, len(every) // 400)
    assert _worst_distance(every[::step], got) < TOL
    # Not ``occ.getMass``: its quadrature is only good to about 1e-5.
    length = sum(map(_length, got))
    assert length == pytest.approx(sum(map(_length, expected)), rel=LENGTH_RTOL)


# -- drawing and loading -----------------------------------------------


@pytest.fixture
def load(g, tmp_path):
    """``load(draw)`` writes the DXF ``draw(modelspace)`` makes, imports
    it and returns ``(layers, entities ezdxf reads back)``."""
    count = 0

    def _load(draw):
        nonlocal count
        count += 1
        doc = ezdxf.new()
        draw(doc.modelspace())
        path = tmp_path / f"drawing_{count}.dxf"
        doc.saveas(str(path))
        layers = g.model.io.load_dxf(path)
        return layers, list(ezdxf.readfile(str(path)).modelspace())

    return _load


def _check_one(load, draw) -> list[int]:
    """Import one entity silently, compare it with ezdxf, return its curves."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        layers, (entity,) = load(draw)
    assert set(layers) == {entity.dxf.layer}
    tags = layers[entity.dxf.layer][1]
    assert sorted(tags) == sorted(t for _, t in gmsh.model.getEntities(1))
    _assert_same_curves(tags, [_ezdxf_points(entity)])
    _assert_no_stray_points()
    return tags


def _assert_no_stray_points() -> None:
    """Every point bounds a curve: a control point left behind would be
    a node of the mesh."""
    ends = {
        p for c in gmsh.model.getEntities(1)
        for p in gmsh.model.getBoundary([c], combined=False, oriented=False)
    }
    assert set(gmsh.model.getEntities(0)) == ends


# -- bulges ------------------------------------------------------------


@pytest.mark.parametrize("bulge", [1.0, -1.0, 0.3, -0.3, 1e-3, 1e-5])
def test_lwpolyline_bulge(load, bulge):
    tags = _check_one(load, lambda m: m.add_lwpolyline(
        [(0, 0, 0), (2, 1, bulge), (5, 0, 0), (6, 3, 0)], format="xyb"))
    assert [gmsh.model.getType(1, t) for t in tags] == ["Line", "Circle", "Line"]


def test_bulge_above_one_is_the_major_arc(load):
    tags = _check_one(load, lambda m: m.add_lwpolyline(
        [(0, 6, 0), (2, 1, 2.5), (5, 0, 0), (6, 6, 0)], format="xyb"))
    assert [gmsh.model.getType(1, t) for t in tags] == ["Line", "Circle", "Line"]


def test_semicircle_length_is_pi_r(load):
    """Closed form, with no ezdxf in it: bulge 1 over a chord of 2."""
    layers, _ = load(lambda m: m.add_lwpolyline([(0, 0, 1), (2, 0, 0)], format="xyb"))
    (tag,) = layers["0"][1]
    assert gmsh.model.occ.getMass(1, tag) == pytest.approx(math.pi, rel=1e-12)
    # Counter-clockwise from (0, 0) to (2, 0) passes below the chord.
    assert _curve_points(tag)[:, 1].min() == pytest.approx(-1.0, abs=1e-6)


def test_vanishing_bulge_is_a_line(load):
    tags = _check_one(load, lambda m: m.add_lwpolyline(
        [(0, 0, 1e-9), (5, 0, 0)], format="xyb"))
    assert [gmsh.model.getType(1, t) for t in tags] == ["Line"]


@pytest.mark.parametrize("bulge", [0.7, -0.7])
def test_bulge_on_the_closing_segment(load, bulge):
    tags = _check_one(load, lambda m: m.add_lwpolyline(
        [(0, 0, 0), (4, 0, 0), (4, 3, 0), (0, 3, bulge)], format="xyb", close=True))
    assert [gmsh.model.getType(1, t) for t in tags].count("Circle") == 1
    assert len(tags) == 4


def test_last_bulge_of_an_open_polyline_draws_nothing(load):
    assert len(_check_one(load, lambda m: m.add_lwpolyline(
        [(0, 0, 0), (4, 0, 0), (4, 3, 0.7)], format="xyb"))) == 2


@pytest.mark.parametrize("bulges", [(1, 1), (0.5, 0), (0, 0.5)])
def test_closed_polyline_of_two_vertices(load, bulges):
    """A circle of two semicircles (a round column), and a D shape."""
    assert len(_check_one(load, lambda m: m.add_lwpolyline(
        [(0, 0, bulges[0]), (2, 0, bulges[1])], format="xyb", close=True))) == 2


@pytest.mark.parametrize("extrusion", [UP, MIRRORED, TILTED])
@pytest.mark.parametrize("bulge", [0.0, 0.6])
def test_lwpolyline_elevation_and_extrusion(load, extrusion, bulge):
    _check_one(load, lambda m: m.add_lwpolyline(
        [(1, 0, 0), (4, 0, bulge), (5, 3, 0)], format="xyb",
        dxfattribs={"elevation": 2.5, "extrusion": extrusion}))


@pytest.mark.parametrize("extrusion", [UP, MIRRORED, TILTED])
@pytest.mark.parametrize("close", [False, True])
def test_polyline_2d_bulge_elevation_and_extrusion(load, extrusion, close):
    _check_one(load, lambda m: m.add_polyline2d(
        [(1, 0, 0.4), (4, 0, 0), (5, 3, -0.8)], format="xyb", close=close,
        dxfattribs={"elevation": (0, 0, 2.5), "extrusion": extrusion}))


def test_polyline_2d_without_elevation_uses_its_vertices(load):
    """Some writers leave the elevation at 0 and put it in the vertices."""
    def draw(m):
        p = m.add_polyline2d([(1, 0, 0.4), (4, 0, 0)], format="xyb")
        for v in p.vertices:
            v.dxf.location = v.dxf.location.replace(z=2.5)

    layers, _ = load(draw)
    (tag,) = layers["0"][1]
    assert _curve_points(tag)[:, 2] == pytest.approx(2.5)


def test_polyline_3d_keeps_world_coordinates(load):
    _check_one(load, lambda m: m.add_polyline3d([(0, 0, 0), (1, 0, 2), (3, 1, 5)]))


# -- bulges OCC builds no circle for -----------------------------------


def _off_the_arc(points: np.ndarray, p, q, bulge: float) -> float:
    """Largest distance of *points* from the circle of the plan segment
    *p* to *q*, in closed form.

    With s along the chord (length L) and d to the right of it, the
    circle is d^2 + s^2 - L s + 2 e d = 0, e = L (1 / bulge - bulge) / 4.
    The left side over 2 R is the distance to first order.  Neither term
    needs the centre, which a double cannot place at these radii.
    """
    chord = np.subtract(q, p)
    length = float(np.hypot(*chord))
    ux, uy = chord / length
    rel = points[:, :2] - np.asarray(p, dtype=float)
    s, d = rel @ (ux, uy), rel @ (uy, -ux)
    e = 0.25 * length * (1.0 / bulge - bulge)
    radius = 0.25 * length * (1.0 + bulge ** 2) / abs(bulge)
    return float(np.abs(d * d + s * s - length * s + 2 * e * d).max() / (2 * radius))


#: Radii 1.5e9, 7.5e8 and 1e9: far beyond what OCC closes a circle at.
FLAT = [(6000.0, 1e-6), (30000.0, -1e-5), (400000.0, 1e-4)]


@pytest.mark.parametrize("chord, bulge", FLAT)
@pytest.mark.parametrize("angle", [0.0, 0.7, 2.1, 4.0])
def test_flat_arc_in_millimetres(load, chord, bulge, angle):
    """A segment drawn nearly straight in a plan in millimetres aborted
    the import ("Could not create circle arc")."""
    p = (8000.0, 6000.0)
    q = (p[0] + chord * math.cos(angle), p[1] + chord * math.sin(angle))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        layers, _ = load(lambda m: m.add_lwpolyline(
            [(*p, bulge), (*q, 0)], format="xyb"))
    (tag,) = layers["0"][1]
    points = _curve_points(tag)
    assert _off_the_arc(points, p, q, bulge) < 1e-8
    # From p to q, and past the right (bulge > 0) or left of the chord.
    assert points[[0, -1], :2] == pytest.approx(np.array([p, q]), abs=1e-9)
    middle = points[len(points) // 2, :2] - 0.5 * np.add(p, q)
    right = np.array([q[1] - p[1], p[0] - q[0]])
    assert middle == pytest.approx(0.5 * bulge * right, abs=1e-8)
    _assert_no_stray_points()


@pytest.mark.parametrize("extrusion", [MIRRORED, TILTED])
def test_flat_arc_with_extrusion(load, extrusion):
    _check_one(load, lambda m: m.add_lwpolyline(
        [(1000, 0, 0), (4000, 0, 5e-6), (30000, 9000, 0)], format="xyb",
        dxfattribs={"elevation": 2500, "extrusion": extrusion}))


def test_plan_with_one_flat_arc_keeps_its_layers(load):
    """The review's drawing: ten beams were lost with the wall."""
    def draw(m):
        for i in range(10):
            m.add_line((1000 * i, -5000), (1000 * i, -2000), {"layer": "Beam"})
        m.add_lwpolyline(
            [(8000, 0, 0), (8000, 6000, 1e-6), (18000, 6000, 0), (18000, 0, 0)],
            format="xyb", dxfattribs={"layer": "Wall"})

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        layers, _ = load(draw)
    assert {n: len(d[1]) for n, d in layers.items()} == {"Beam": 10, "Wall": 3}
    assert _physical_layers() == {n: set(d[1]) for n, d in layers.items()}


@pytest.mark.parametrize("bulge", [1.0, -1.0, 2.5, 0.41, -0.3])
def test_bulge_far_from_the_origin(load, bulge):
    """UTM coordinates in millimetres: a double holds them to 1e-7, which
    is all OCC lets the end of a circle miss its point by."""
    origin = np.array([500_000_123.0, 1_000_000_456.0])
    chords = [(length * math.cos(a), length * math.sin(a))
              for a in range(6) for length in (400.0, 3000.0, 9000.0)]
    # Far enough apart that the major arcs do not cross.
    ends = [(origin + (1e5 * i, 0), origin + (1e5 * i, 0) + c)
            for i, c in enumerate(chords)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        layers, _ = load(lambda m: [
            m.add_lwpolyline([(*p, bulge), (*q, 0)], format="xyb",
                             dxfattribs={"layer": str(i)})
            for i, (p, q) in enumerate(ends)])
    assert len(layers) == len(ends) == 18
    for i, (p, q) in enumerate(ends):
        (tag,) = layers[str(i)][1]
        points = _curve_points(tag)
        length = float(np.hypot(*(q - p)))
        assert _off_the_arc(points, p, q, bulge) < 1e-6
        assert _length(points) == pytest.approx(
            length * 2 * math.atan(abs(bulge)) / math.sin(2 * math.atan(abs(bulge))),
            rel=1e-5)


def test_flat_arc_split_by_other_layers(load, g):
    """A line across it, one that stops on it and one that starts at its
    end: the pieces stay on the arc and on its layer."""
    p, q, bulge = (0.0, 0.0), (30000.0, 0.0), 1e-5
    sag = 0.5 * bulge * 30000
    # On the arc a quarter of the chord from its middle: 3/4 of the sag.
    tee = (7500.0, -0.75 * sag)

    def draw(m):
        m.add_lwpolyline([(*p, bulge), (*q, 0)], format="xyb",
                         dxfattribs={"layer": "Wall"})
        m.add_line((15000, -900), (15000, 900), {"layer": "Cross"})
        m.add_line(tee, (tee[0], 3000), {"layer": "Tee"})
        m.add_line(q, (30000, 5000), {"layer": "End"})

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        layers, _ = load(draw)
    assert {n: len(d[1]) for n, d in layers.items()} == {
        "Wall": 3, "Cross": 2, "Tee": 1, "End": 1}
    pieces = [_curve_points(t) for t in layers["Wall"][1]]
    assert _off_the_arc(np.concatenate(pieces), p, q, bulge) < 1e-8
    assert sorted(pts[:, 0].min() for pts in pieces) == pytest.approx(
        [0.0, 7500.0, 15000.0], abs=1e-6)
    g.mesh.generation.generate(1)


@pytest.mark.parametrize("bulge", [1.5e-5, -1.5e-5, 5e-6])
@pytest.mark.parametrize("p, q", [
    ((0, 0), (6000, 6000)),
    ((8000, 6000), (18000, 16000)),
    ((20000, 12000), (12000, 20000)),
    ((0, 0), (6000, 6040)),  # 0.2 degrees off
])
def test_flat_arc_crossed_at_its_middle(load, g, p, q, bulge):
    """At 45 degrees, by a line at right angles.  The merge joined neither
    curve to the other, and said nothing, when the arc was a spline of
    two spans that meet there."""
    (cx, cy), (dx, dy) = 0.5 * np.add(p, q), np.subtract(q, p) / 5

    def draw(m):
        m.add_lwpolyline([(*p, bulge), (*q, 0)], format="xyb",
                         dxfattribs={"layer": "Wall"})
        m.add_line((cx + dy, cy - dx), (cx - dy, cy + dx), {"layer": "Beam"})

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        layers, _ = load(draw)
    assert {n: len(d[1]) for n, d in layers.items()} == {"Wall": 2, "Beam": 2}
    # All four pieces end at one point, the arc's middle.
    middle = 0.5 * np.add(p, q) + 0.5 * bulge * np.subtract(q, p)[::-1] * (1, -1)
    shared = set.intersection(*(_ends(t) for d in layers.values() for t in d[1]))
    assert [xyz[:2] for xyz in shared] == [pytest.approx(middle, abs=2e-6)]
    assert _off_the_arc(np.concatenate([_curve_points(t) for t in layers["Wall"][1]]),
                        p, q, bulge) < 1e-8
    g.mesh.generation.generate(1)


@pytest.mark.parametrize("northing, far", [
    (1_073_000_000, False), (1_074_000_000, True), (9_900_000_000, True)])
def test_far_drawing_warns_that_crossings_may_be_lost(load, northing, far):
    """Past 2^30 a double rounds by more than OCC's 1e-7, and its merge
    misses crossings without a word."""
    from apeGmsh.core._model_io import WarnDxfFarFromOrigin

    def draw(m):
        m.add_lwpolyline([(5e8, northing, 0.41), (5e8 + 3000, northing + 3000, 0)],
                         format="xyb", dxfattribs={"layer": "Wall"})
        m.add_line((5e8, northing + 3000), (5e8 + 3000, northing), {"layer": "Beam"})

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        layers, _ = load(draw)
    assert set(layers) == {"Wall", "Beam"}
    assert [(w.category, w.filename) for w in caught] == (
        [(WarnDxfFarFromOrigin, __file__)] if far else [])


def test_far_points_alone_do_not_warn(load):
    """They cross nothing."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load(lambda m: m.add_point((5e8, 9.9e9, 0)))


def test_flat_arc_between_points_the_tolerance_joins(load, g, tmp_path):
    """``point_tolerance`` moves an arc's ends onto the points of other
    curves, here by more than the arc leaves its chord."""
    doc = ezdxf.new()
    m = doc.modelspace()
    m.add_line((0, 0), (0, -5000))
    m.add_line((8000, 0), (8000, -5000))
    # A bulge of 5e-5 passes 0.2 below its chord.  Its ends are drawn 0.2
    # above the lines', so its middle is on the line between those.
    m.add_lwpolyline([(0, 0.2, 5e-5), (8000, 0.2, 0)], format="xyb",
                     dxfattribs={"layer": "Arc"})
    path = tmp_path / "loose.dxf"
    doc.saveas(str(path))
    layers = g.model.io.load_dxf(path, point_tolerance=1.0)
    (tag,) = layers["Arc"][1]
    assert _ends(tag) == {(0.0, 0.0, 0.0), (8000.0, 0.0, 0.0)}
    assert _off_the_arc(_curve_points(tag), (0, 0), (8000, 0), 5e-5) < 1e-7


# -- object coordinate system ------------------------------------------


@pytest.mark.parametrize("extrusion", [UP, MIRRORED, TILTED])
@pytest.mark.parametrize("angles", [(0, 90), (30, 200), (300, 45)])
def test_arc_extrusion(load, extrusion, angles):
    _check_one(load, lambda m: m.add_arc(
        (5, 1, 2), 1.5, *angles, dxfattribs={"extrusion": extrusion}))


def test_mirrored_arc_is_on_the_other_side(load):
    """The case of #3487: drawn at x = 5 to 6, it belongs at x = -6 to -5."""
    tags = _check_one(load, lambda m: m.add_arc(
        (5, 0), 1, 0, 90, dxfattribs={"extrusion": MIRRORED}))
    x = _curve_points(tags[0])[:, 0]
    assert (x.min(), x.max()) == pytest.approx((-6.0, -5.0), abs=1e-9)


@pytest.mark.parametrize("extrusion", [UP, MIRRORED, TILTED])
def test_circle_extrusion(load, extrusion):
    _check_one(load, lambda m: m.add_circle(
        (5, 1, 2), 1.5, dxfattribs={"extrusion": extrusion}))


# -- splines -----------------------------------------------------------

CPS = [(0, 0, 0), (1, 3, 0), (2, -1, 1), (4, 2, 0), (5, 0, 0)]


def _add_spline(m, cps, knots, degree, weights=(), closed=False, layer="0"):
    s = m.add_spline(degree=degree, dxfattribs={"layer": layer})
    s.control_points = cps
    s.knots = knots
    if weights:
        s.weights = weights
    if closed:
        s.closed = True
    return s


@pytest.mark.parametrize("weights", [(), (1, 2, 0.5, 3, 1)])
@pytest.mark.parametrize("degree, knots", [
    (2, [0, 0, 0, 0.2, 0.9, 1, 1, 1]),
    (3, [0, 0, 0, 0, 0.15, 1, 1, 1, 1]),
])
def test_spline_degree_knots_and_weights(load, degree, knots, weights):
    (tag,) = _check_one(load, lambda m: _add_spline(m, CPS, knots, degree, weights))
    ends = gmsh.model.getBoundary([(1, tag)], combined=False, oriented=False)
    assert len(ends) == 2


def _de_boor(cps, knots, degree, weights=None, n=4001) -> np.ndarray:
    BSpline = pytest.importorskip("scipy.interpolate").BSpline
    c = np.asarray(cps, dtype=float)
    w = np.ones(len(c)) if weights is None else np.asarray(weights, dtype=float)
    h = BSpline(np.asarray(knots, float), np.column_stack([c * w[:, None], w]), degree)
    v = h(np.linspace(knots[degree], knots[-degree - 1], n))
    return v[:, :3] / v[:, 3:]


@pytest.mark.parametrize("cps, knots, degree, weights, closed", [
    # Clamped, with knots that do not start at 0.
    (CPS, [5, 5, 5, 5, 5.2, 6, 6, 6, 6], 3, None, False),
    # Unclamped and open: starts and ends away from its control points.
    (CPS, [0, 1, 2, 3, 4, 5, 6, 7], 2, None, False),
    # Closed and clamped, its last control point on the first; then with
    # different end weights.
    (CPS[:-1] + [(0, 0, 0)], [0, 0, 0, 0, 0.2, 1, 1, 1, 1], 3, None, True),
    (CPS[:-1] + [(0, 0, 0)], [0, 0, 0, 0, 0.2, 1, 1, 1, 1], 3, [1, 2, 1, 1, 3], True),
    # Closed and periodic, as CAD writes it: the first control points
    # repeat at the end and the knots are uniform.
    (CPS + CPS[:3], list(range(12)), 3, None, True),
    (CPS + CPS[:2], list(range(10)), 2, [1, 2, 1, 3, 1, 1, 2], True),
])
def test_spline_against_de_boor(load, cps, knots, degree, weights, closed):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        layers, _ = load(lambda m: _add_spline(m, cps, knots, degree, weights or (), closed))
    (tag,) = layers["0"][1]
    _assert_same_curves([tag], [_de_boor(cps, knots, degree, weights)])
    _assert_no_stray_points()
    # A closed spline has one seam vertex, so it closes on itself.
    assert len(gmsh.model.getEntities(0)) == (1 if closed else 2)


@pytest.mark.parametrize("tangents", [None, ((0, 1, 0), (1, 0, 0))])
def test_fit_point_spline(load, tangents):
    fit = [(0, 0, 0), (1, 2, 0), (3, 1, 0.5), (6, 2, 0)]

    def draw(m):
        s = m.add_spline(fit)
        if tangents:
            s.dxf.start_tangent, s.dxf.end_tangent = tangents

    tags = _check_one(load, draw)
    imported = [_curve_points(t) for t in tags]
    assert _worst_distance(np.array(fit, dtype=float), imported) < TOL


# -- ellipses ----------------------------------------------------------


@pytest.mark.parametrize("extrusion, major", [
    (UP, (3, 0, 0)), (UP, (2, 1.5, 0)), (MIRRORED, (2, 1.5, 0)),
    (TILTED, (3, 0, -1)),
])
@pytest.mark.parametrize("params", [(0, math.tau), (0.4, 2.0), (5.0, 1.0)])
def test_ellipse(load, extrusion, major, params):
    tags = _check_one(load, lambda m: m.add_ellipse(
        (1, 2, 3), major, 0.4, *params, dxfattribs={"extrusion": extrusion}))
    assert [gmsh.model.getType(1, t) for t in tags] == ["Ellipse"]


# -- what is not imported is named -------------------------------------


def _skip_messages(load, draw) -> tuple[list[str], dict]:
    from apeGmsh.core._model_io import WarnDxfEntitySkipped

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        layers, _ = load(draw)
    assert {w.category for w in caught} <= {WarnDxfEntitySkipped}, caught
    assert all(w.filename == __file__ for w in caught), "points at load_dxf's caller"
    return [str(w.message) for w in caught], layers


def test_one_warning_per_unsupported_kind(load):
    def draw(m):
        m.add_line((0, 0), (1, 0))
        for x in range(3):
            m.add_3dface([(x, 0), (x + 1, 0), (x + 1, 1)],
                         dxfattribs={"layer": "Slab" if x else "Walls"})
        m.add_solid([(0, 0), (1, 0), (0, 1)], dxfattribs={"layer": "Columns"})

    messages, layers = _skip_messages(load, draw)
    assert set(layers) == {"0"}
    face, solid = messages
    assert "3 3DFACE" in face and "'Slab': 2" in face and "'Walls': 1" in face
    assert "1 SOLID" in solid and "'Columns': 1" in solid


def test_annotation_is_one_summary_warning(load):
    def draw(m):
        m.doc.blocks.new("COL").add_line((0, 0), (1, 0))
        m.add_line((0, 0), (1, 0))
        for x in range(5):
            m.add_text("C1", dxfattribs={"layer": "Notes"}).set_placement((x, 0))
        m.add_mtext("note")
        m.add_blockref("COL", (3, 3), dxfattribs={"layer": "Marks"})
        m.add_hatch().paths.add_polyline_path([(0, 0), (1, 0), (1, 1)])

    messages, layers = _skip_messages(load, draw)
    assert set(layers) == {"0"}
    (message,) = messages
    for part in ("5 TEXT", "1 MTEXT", "1 INSERT", "1 HATCH", "'Marks'", "'Notes'"):
        assert part in message


def _closed_fit(m):
    m.add_spline([(0, 0), (1, 2), (3, 1)], dxfattribs={"layer": "S"}).closed = True


def _one_tangent(m):
    s = m.add_spline([(0, 0), (1, 2), (3, 1)], dxfattribs={"layer": "S"})
    s.dxf.start_tangent = (1, 0, 0)


def _open_ends_flagged_closed(m):
    _add_spline(m, CPS, [0, 0, 0, 0, 0.5, 1, 1, 1, 1], 3, closed=True, layer="S")


def _short_knots(m):
    _add_spline(m, CPS, [0, 0, 0, 0.5, 1, 1, 1], 3, layer="S")


def _spline_on_s(cps, knots, weights=()):
    return lambda m: _add_spline(m, cps, knots, 3, weights, layer="S")


CLAMPED = [0, 0, 0, 0, 0.5, 1, 1, 1, 1]


@pytest.mark.parametrize("draw, kind", [
    (_closed_fit, "SPLINE (closed, given by fit points only)"),
    (_one_tangent, "SPLINE (fit points with one end tangent)"),
    (_open_ends_flagged_closed, "SPLINE (closed, but its ends do not meet)"),
    (_short_knots, "SPLINE (invalid definition)"),
    # gmsh or OCC refuses these, and the import went down with them.
    (_spline_on_s([(i, i % 3, 0) for i in range(8)], [0] * 4 + [1] * 4 + [2] * 4),
     "SPLINE (invalid definition)"),
    (_spline_on_s(CPS, CLAMPED, (1, 1, 0, 1, 1)), "SPLINE (invalid definition)"),
    (_spline_on_s(CPS, CLAMPED, (1, 1, -1, 1, 1)), "SPLINE (invalid definition)"),
    (_spline_on_s(CPS, [0] * 9), "SPLINE (invalid definition)"),
    # Knots that go back were sorted, into another curve.
    (_spline_on_s(CPS, [0, 0, 0, 0, 0.5, 1, 1, 1, 0.9]), "SPLINE (invalid definition)"),
    (lambda m: m.add_spline([(0, 0), (0, 0), (3, 1)], dxfattribs={"layer": "S"}),
     "SPLINE (invalid definition)"),
    (lambda m: m.add_spline([(1, 1), (1, 1)], dxfattribs={"layer": "S"}),
     "SPLINE (invalid definition)"),
    # ezdxf divides by zero at the end of this one's domain.
    (_spline_on_s(CPS + [(6, 0, 0)], [0.1, 0.2, 0.3, 0.5, 0.6, 0.7, 0.7, 0.7, 0.7, 1]),
     "SPLINE (invalid definition)"),
    (lambda m: m.add_ellipse((0, 0), (3, 0), -0.5, 0, 1, dxfattribs={"layer": "S"}),
     "ELLIPSE (arc with a negative axis ratio)"),
    (lambda m: m.add_ellipse((0, 0), (3, 0), 0.5, 1, 1, dxfattribs={"layer": "S"}),
     "ELLIPSE (zero length)"),
    (lambda m: m.add_polymesh((3, 3), dxfattribs={"layer": "S"}), "POLYLINE (mesh)"),
])
def test_inexact_conversion_is_refused_by_name(load, draw, kind):
    messages, layers = _skip_messages(load, draw)
    assert layers == {} and gmsh.model.getEntities() == []
    (message,) = messages
    assert f"1 {kind}" in message and "'S': 1" in message


@pytest.mark.parametrize("code, value", [
    (40, "2.0"), (40, "0.0"), (40, "-3.0"), (11, "0.0"),  # axis ratio, major axis
])
def test_malformed_ellipse_is_refused_by_name(g, tmp_path, code, value):
    """ezdxf writes no such ellipse, so the file is edited."""
    from apeGmsh.core._model_io import WarnDxfEntitySkipped

    doc = ezdxf.new()
    doc.modelspace().add_ellipse((1, 2), (3, 0), 0.5, dxfattribs={"layer": "S"})
    doc.modelspace().add_line((0, 0), (1, 0), {"layer": "Beam"})
    path = tmp_path / "ellipse.dxf"
    doc.saveas(str(path))
    lines = path.read_text().split("\n")
    start = len(lines) - 1 - lines[::-1].index("ELLIPSE")
    at = next(i for i in range(start + 1, len(lines), 2) if lines[i].strip() == str(code))
    lines[at + 1] = value
    path.write_text("\n".join(lines))

    with pytest.warns(WarnDxfEntitySkipped, match=r"1 ELLIPSE \(invalid definition\)"):
        layers = g.model.io.load_dxf(path)
    assert set(layers) == {"Beam"} and len(gmsh.model.getEntities(1)) == 1


def test_refused_spline_leaves_the_rest_of_the_drawing(load):
    """The curves around it import, share their points and keep their
    layers; the spline leaves no point of its own."""
    def draw(m):
        m.add_line((-2, 0), (0, 0), {"layer": "Beam"})  # ends where it starts
        _add_spline(m, CPS, CLAMPED, 3, (1, 1, 0, 1, 1), layer="S")
        m.add_line((5, 0), (9, 0), {"layer": "Beam"})  # starts where it ends

    messages, layers = _skip_messages(load, draw)
    (message,) = messages
    assert "1 SPLINE (invalid definition)" in message
    assert set(layers) == {"Beam"}
    assert _segments(layers["Beam"][1]) == _seg(((-2, 0), (0, 0)), ((5, 0), (9, 0)))
    _assert_no_stray_points()


# -- layers of split curves --------------------------------------------


def _ends(tag: int) -> set[tuple[float, ...]]:
    return {
        tuple(round(float(c), 6) for c in gmsh.model.getValue(0, p, []))
        for _, p in gmsh.model.getBoundary([(1, tag)], combined=False, oriented=False)
    }


def _segments(tags) -> list[set]:
    return sorted((_ends(t) for t in tags), key=sorted)


def _seg(*xy) -> list[set]:
    return sorted(({(*map(float, a), 0.0), (*map(float, b), 0.0)} for a, b in xy),
                  key=sorted)


def _physical_layers() -> dict[str, set[int]]:
    return {
        gmsh.model.getPhysicalName(1, t):
            {int(e) for e in gmsh.model.getEntitiesForPhysicalGroup(1, t)}
        for _, t in gmsh.model.getPhysicalGroups(1)
    }


def test_split_curves_keep_their_parents_layer(load, g):
    """A T-junction, a crossing, a split arc, and two layers that meet at
    a point: each piece is on its parent's layer, with no warning."""
    def draw(m):
        m.add_line((0, 0), (4, 0), {"layer": "Beam"})
        m.add_line((2, 0), (2, 3), {"layer": "Wall"})        # T on Beam
        m.add_line((0, 10), (4, 10), {"layer": "Beam"})
        m.add_line((1, 9), (1, 11), {"layer": "Wall"})       # crossing
        m.add_line((4, 0), (6, 0), {"layer": "Brace"})       # end to end
        m.add_arc((20, 0), 2, 0, 180, dxfattribs={"layer": "Arc"})
        m.add_line((20, 0), (20, 5), {"layer": "Wall"})      # cuts the arc

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        layers, _ = load(draw)

    assert _segments(layers["Beam"][1]) == _seg(
        ((0, 0), (2, 0)), ((2, 0), (4, 0)), ((0, 10), (1, 10)), ((1, 10), (4, 10)))
    assert _segments(layers["Wall"][1]) == _seg(
        ((2, 0), (2, 3)), ((1, 9), (1, 10)), ((1, 10), (1, 11)),
        ((20, 0), (20, 2)), ((20, 2), (20, 5)))
    assert _segments(layers["Brace"][1]) == _seg(((4, 0), (6, 0)))
    assert _segments(layers["Arc"][1]) == _seg(((18, 0), (20, 2)), ((20, 2), (22, 0)))
    assert set(layers) == {"Beam", "Wall", "Brace", "Arc"}
    assert _physical_layers() == {n: set(d[1]) for n, d in layers.items()}
    # The registry holds live tags only, so the model still meshes.
    g.mesh.generation.generate(1)


def test_second_import_leaves_the_first_ones_curves_alone(load):
    """The second plan crosses the first.  Only its own curves are
    returned, and the first plan's group follows its pieces."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        first, _ = load(lambda m: m.add_line((0, 0), (4, 0), {"layer": "Beam"}))
        second, _ = load(lambda m: m.add_line((1, -1), (1, 1), {"layer": "Wall"}))
    assert set(first) == {"Beam"} and set(second) == {"Wall"}
    assert _segments(second["Wall"][1]) == _seg(((1, -1), (1, 0)), ((1, 0), (1, 1)))
    groups = _physical_layers()
    assert set(groups) == {"Beam", "Wall"}
    assert groups["Wall"] == set(second["Wall"][1])
    assert _segments(groups["Beam"]) == _seg(((0, 0), (1, 0)), ((1, 0), (4, 0)))


def test_layer_named_unmatched_is_a_layer(load):
    """``_unmatched`` is also the group of a curve of unknown origin; a
    drawing that uses the name has none, so nothing warns."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        layers, _ = load(lambda m: m.add_line((0, 0), (1, 0), {"layer": "_unmatched"}))
    assert layers == {"_unmatched": {1: [1]}}


def test_import_next_to_a_mesh_only_curve(load):
    """A curve the OCC kernel does not hold (``load_msh`` makes them) was
    in the model before, so it is neither listed nor warned about."""
    gmsh.model.addDiscreteEntity(1, 50)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        layers, _ = load(lambda m: m.add_line((0, 0), (1, 0), {"layer": "Beam"}))
    assert set(layers) == {"Beam"} and 50 not in layers["Beam"][1]


def test_import_next_to_overlapping_surfaces(load, g):
    """The merge fragments the surfaces and renumbers their edges; the
    drawing's curves are still the only ones in its layers."""
    for x in (0, 1):
        gmsh.model.occ.addRectangle(x, 0, 0, 2, 2)
    gmsh.model.occ.synchronize()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        layers, _ = load(lambda m: (
            m.add_line((10, 0), (12, 0), {"layer": "Beam"}),
            m.add_circle((20, 0), 1, {"layer": "Column"}),
        ))
    assert len(gmsh.model.getEntities(2)) == 3
    assert set(layers) == {"Beam", "Column"}
    assert _segments(layers["Beam"][1]) == _seg(((10, 0), (12, 0)))
    (circle,) = layers["Column"][1]
    assert gmsh.model.getType(1, circle) == "Circle"
    assert _physical_layers() == {n: set(d[1]) for n, d in layers.items()}


# -- plans that import as before ---------------------------------------


def test_plain_plan_is_unchanged(load):
    """Tags, layers and group numbers recorded at c0777d6e8, the commit
    before #3487, for a plan of lines, arcs and circles."""
    def draw(m):
        m.add_line((0, 0), (4, 0), {"layer": "V30x50"})
        m.add_line((0, 3), (4, 3), {"layer": "V30x50"})
        m.add_lwpolyline([(0, 0), (0, 3), (0, 6)], dxfattribs={"layer": "C80x80"})
        m.add_line((4, 0), (4, 3), {"layer": "C80x80"})
        m.add_arc((10, 0), 1, 30, 200, dxfattribs={"layer": "V30x50"})
        m.add_circle((20, 20), 2, {"layer": "Pile"})

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        layers, _ = load(draw)
    assert layers == {
        "V30x50": {1: [1, 2, 6]}, "C80x80": {1: [3, 4, 5]}, "Pile": {1: [7]},
    }
    assert [
        (t, gmsh.model.getPhysicalName(1, t)) for _, t in gmsh.model.getPhysicalGroups(1)
    ] == [(1, "V30x50"), (2, "C80x80"), (3, "Pile")]
    assert gmsh.model.getEntities(0) == [(0, t) for t in range(1, 9)]


def test_empty_file_imports_nothing(load):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        layers, _ = load(lambda m: None)
    assert layers == {} and gmsh.model.getEntities() == []
