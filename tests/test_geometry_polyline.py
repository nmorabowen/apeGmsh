"""Session tests for g.model.geometry.add_polyline (ADR 0097)."""
from __future__ import annotations

import math

import gmsh
import pytest

from apeGmsh.core._geometry_errors import WarnGeomSharpPolylineCorner


SQUARE = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)]


def test_add_polyline_open(g):
    tags = g.model.geometry.add_polyline(
        [(0, 0, 0), (1, 0, 0), (1, 1, 0)],
    )
    assert len(tags) == 2
    live = {t for _, t in gmsh.model.getEntities(1)}
    assert set(tags) <= live
    assert g.model._metadata[(1, tags[0])]["kind"] == "polyline"


def test_add_polyline_closed(g):
    tags = g.model.geometry.add_polyline(SQUARE, closed=True)
    assert len(tags) == 4


def test_add_polyline_label_groups_curves(g):
    tags = g.model.geometry.add_polyline(
        SQUARE, closed=True, label="opening_profile",
    )
    assert g.labels.has("opening_profile")
    ents = set(g.labels.entities("opening_profile"))
    assert ents == set(tags)


def test_add_polyline_fillet_inserts_arcs(g):
    tags = g.model.geometry.add_polyline(
        SQUARE, closed=True, fillet={1: 0.1, 3: 0.1},
    )
    # 4 lines + 2 arcs
    assert len(tags) == 6
    types = [gmsh.model.getType(1, t) for t in tags]
    assert types.count("Circle") == 2


def test_add_polyline_chamfer_stays_lines(g):
    tags = g.model.geometry.add_polyline(
        SQUARE, closed=True, chamfer={1: 0.1},
    )
    assert len(tags) == 5
    assert all(gmsh.model.getType(1, t) == "Line" for t in tags)


def test_add_polyline_sharp_corner_warns(g):
    with pytest.warns(WarnGeomSharpPolylineCorner, match="vertex 1"):
        g.model.geometry.add_polyline(
            [(0, 0, 0), (1, 0, 0), (1, 1, 0)],
        )


def test_add_polyline_fillet_suppresses_warning(g):
    import warnings
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        g.model.geometry.add_polyline(
            [(0, 0, 0), (1, 0, 0), (1, 1, 0)],
            fillet={1: 0.1},
        )
    sharp = [
        w for w in recorded
        if issubclass(w.category, WarnGeomSharpPolylineCorner)
    ]
    assert sharp == []


def test_filleted_path_pipes(g):
    """OCC addPipe succeeds on an L-path whose corner is filleted."""
    path = g.model.geometry.add_polyline(
        [(0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (2.0, 0.0, 2.0)],
        fillet={1: 0.3},
    )
    profile = g.model.geometry.add_polyline(
        [
            (0.0, -0.1, -0.1),
            (0.0,  0.1, -0.1),
            (0.0,  0.1,  0.1),
            (0.0, -0.1,  0.1),
        ],
        closed=True,
    )
    loop = g.model.geometry.add_curve_loop(profile)
    face = g.model.geometry.add_plane_surface(loop)
    out = g.model.geometry.sweep(face, path, label="pipe")
    assert out["volume"] is not None
    vols = [t for _, t in gmsh.model.getEntities(3)]
    assert out["volume"] in vols


@pytest.mark.parametrize("hw, length", [(0.01, 0.05), (10.0, 50.0)])
def test_sweep_finds_caps_at_any_scale(g, hw, length):
    """End caps are found for a short sweep too, not only above an
    absolute chord length (the old ``TOL = 0.1`` dropped them silently)."""
    path = g.model.geometry.add_polyline([(0.0, 0.0, 0.0), (0.0, 0.0, length)])
    profile = g.model.geometry.add_polyline(
        [(-hw, -hw, 0.0), (hw, -hw, 0.0), (hw, hw, 0.0), (-hw, hw, 0.0)],
        closed=True,
    )
    loop = g.model.geometry.add_curve_loop(profile)
    face = g.model.geometry.add_plane_surface(loop)
    out = g.model.geometry.sweep(face, path)
    assert out["start_cap"] is not None
    assert out["end_cap"] is not None
    assert out["start_cap"] != out["end_cap"]
    z0 = gmsh.model.occ.getCenterOfMass(2, out["start_cap"])[2]
    z1 = gmsh.model.occ.getCenterOfMass(2, out["end_cap"])[2]
    assert z0 == pytest.approx(0.0, abs=1e-9 * length)
    assert z1 == pytest.approx(length, rel=1e-9)


def _square_face(g, center, half):
    """Square profile in the plane z = const, centred on *center*."""
    x, y, z = center
    loop = g.model.geometry.add_curve_loop(g.model.geometry.add_polyline(
        [(x - half, y - half, z), (x + half, y - half, z),
         (x + half, y + half, z), (x - half, y + half, z)], closed=True))
    return g.model.geometry.add_plane_surface(loop)


def _quarter_arcs(radius, n):
    """*n* quarter arcs in the xz plane from (R, 0, 0); 4 close the ring."""
    occ = gmsh.model.occ
    center = occ.addPoint(0, 0, 0)
    pts = [occ.addPoint(radius * math.cos(k * math.pi / 2), 0,
                        radius * math.sin(k * math.pi / 2))
           for k in range(min(n + 1, 4))]
    pts += pts[:1] if n == 4 else []
    arcs = [occ.addCircleArc(a, center, b) for a, b in zip(pts, pts[1:])]
    occ.synchronize()
    return arcs


def _assert_section(tag, centroid, area):
    assert tag is not None
    assert gmsh.model.occ.getMass(2, tag) == pytest.approx(area, rel=1e-9)
    assert gmsh.model.occ.getCenterOfMass(2, tag) == pytest.approx(
        centroid, abs=1e-6 * math.sqrt(area))


@pytest.mark.parametrize("radius", [0.05, 1.0])
def test_sweep_end_cap_when_the_path_turns_back(g, radius):
    """The path ends at (0, 0, -R), but the point farthest from the start
    is (-R, 0, 0): the end cap is the end section, never a side face."""
    half = radius / 20
    out = g.model.geometry.sweep(
        _square_face(g, (radius, 0.0, 0.0), half), _quarter_arcs(radius, 3))
    _assert_section(out["start_cap"], (radius, 0.0, 0.0), 4 * half**2)
    _assert_section(out["end_cap"], (0.0, 0.0, -radius), 4 * half**2)


def test_sweep_end_cap_on_a_hook(g):
    path = g.model.geometry.add_polyline(
        [(0, 0, 0), (0, 0, 5), (1, 0, 5), (1, 0, 4)])
    out = g.model.geometry.sweep(_square_face(g, (0.0, 0.0, 0.0), 0.1), path)
    _assert_section(out["start_cap"], (0.0, 0.0, 0.0), 0.04)
    _assert_section(out["end_cap"], (1.0, 0.0, 4.0), 0.04)


@pytest.mark.parametrize("radius", [0.05, 1.0])
def test_sweep_closed_ring_has_no_caps(g, radius):
    """A ring drawn as four arcs closes, so no face is a cap."""
    out = g.model.geometry.sweep(
        _square_face(g, (radius, 0.0, 0.0), radius / 20),
        _quarter_arcs(radius, 4))
    assert out["volume"] is not None
    assert out["start_cap"] is None
    assert out["end_cap"] is None


def test_sweep_cap_is_not_a_congruent_side_face(g):
    """A cube swept from a profile corner: every face has the profile's
    area, and three of them touch the path end. The cap is the one the
    path runs through."""
    path = g.model.geometry.add_polyline([(0, 0, 0), (0, 0, 0.2)])
    out = g.model.geometry.sweep(_square_face(g, (0.1, 0.1, 0.0), 0.1), path)
    _assert_section(out["start_cap"], (0.1, 0.1, 0.0), 0.04)
    _assert_section(out["end_cap"], (0.1, 0.1, 0.2), 0.04)
