"""Which way ``g.loads.surface.pressure`` pushes, and when it warns.

Where every face of the target has a solid behind it on one side only,
``+P`` pushes into that solid.  The consistent reduction used to follow the
face connectivity, which gmsh points *into* the body on a cavity wall, so the
pressure pulled.  The oracle for a closed wall is the divergence theorem on
the meshed (curved) surface: ``sum x . F = 3 P V_cavity``, exact for the
isoparametric faces.

Every other target keeps the result it had before, and
``PressureDirectionWarning`` says why its direction is not clear.
"""
from __future__ import annotations

import gc
import warnings

import gmsh
import numpy as np
import pytest

from apeGmsh import apeGmsh
from apeGmsh._kernel.defs.loads import SurfaceLoadDef
from apeGmsh._kernel.resolvers._load_resolver import LoadResolver
from apeGmsh.core.LoadsComposite import PressureDirectionWarning
from apeGmsh.mesh.FEMData import FEMData

P = 2.0


def _records(fem, pattern=None):
    return [r for r in fem.nodes.loads
            if r.force_xyz is not None
            and (pattern is None or r.pattern == pattern)]


def _total(records):
    return np.sum([r.force_xyz for r in records], axis=0)


def _cavity(g, order):
    """Cube of side 4 with a spherical hole of radius 1, wall named 'Wall'."""
    box = gmsh.model.occ.addBox(-2, -2, -2, 4, 4, 4)
    ball = gmsh.model.occ.addSphere(0, 0, 0, 1)
    gmsh.model.occ.cut([(3, box)], [(3, ball)])
    gmsh.model.occ.synchronize()
    wall = [t for d, t in gmsh.model.getEntities(2)
            if gmsh.model.getType(d, t) == "Sphere"]
    gmsh.model.addPhysicalGroup(
        3, [t for _, t in gmsh.model.getEntities(3)], name="Body")
    gmsh.model.addPhysicalGroup(2, wall, name="Wall")
    g.mesh.sizing.set_global_size(0.9)
    g.mesh.generation.generate(dim=3)
    if order > 1:
        g.mesh.generation.set_order(order)


def _meshed_volume():
    """Volume of the isoparametric mesh, from gmsh's own Jacobians."""
    vol = 0.0
    etypes, _, _ = gmsh.model.mesh.getElements(3)
    for et in etypes:
        pts, w = gmsh.model.mesh.getIntegrationPoints(int(et), "Gauss6")
        _, dets, _ = gmsh.model.mesh.getJacobians(int(et), pts)
        vol += float(np.sum(np.reshape(dets, (-1, len(w))) @ np.asarray(w)))
    return vol


@pytest.mark.parametrize("order,basis", [
    (1, "lagrange"), (2, "lagrange"), (2, "bernstein")])
def test_cavity_wall_is_pushed_outward(g, order, basis):
    _cavity(g, order)
    cavity = 64.0 - _meshed_volume()
    with g.loads.case("cons"):
        g.loads.surface.pressure(
            "Wall", magnitude=P, reduction="consistent", basis=basis)
    with g.loads.case("trib"):
        g.loads.surface.pressure("Wall", magnitude=P)
    fem = g.mesh.queries.get_fem_data(dim=3)
    xyz = dict(zip((int(n) for n in fem.nodes.ids), np.asarray(fem.nodes.coords)))

    def work(pattern):
        return sum(float(np.dot(xyz[int(r.node_id)], r.force_xyz))
                   for r in _records(fem, pattern))

    # Pressure in the cavity pushes its wall away from the centre.
    assert work("trib") > 0.0
    if basis == "bernstein":
        # The nodes are control points here, so the volume is another
        # surface's; the direction is what is tested.
        assert work("cons") > 0.0
    else:
        np.testing.assert_allclose(work("cons"), 3 * P * cavity, rtol=1e-9)
    np.testing.assert_allclose(_total(_records(fem, "cons")), 0.0, atol=1e-9)


@pytest.mark.parametrize("order", [1, 2])
def test_each_cube_face_is_pushed_in(g, order):
    """``add_box`` faces, where the connectivity already pointed out."""
    g.model.geometry.add_box(0, 0, 0, 1, 1, 1, label="cube")
    g.physical.add_volume("cube", name="Body")
    faces = {}
    for d, t in g.model.queries.boundary("cube", dim=2):
        com = np.asarray(g.model.queries.center_of_mass(int(t), dim=2))
        faces[f"F{t}"] = np.round(2 * (com - 0.5))
        g.physical.add_surface([int(t)], name=f"F{t}")
    g.mesh.sizing.set_global_size(0.5)
    g.mesh.generation.generate(dim=3)
    if order > 1:
        g.mesh.generation.set_order(order)
    for name in faces:
        with g.loads.case(name):
            g.loads.surface.pressure(
                name, magnitude=P, reduction="consistent")
    fem = g.mesh.queries.get_fem_data(dim=3)
    for name, outward in faces.items():
        np.testing.assert_allclose(
            _total(_records(fem, name)), -P * outward, atol=1e-9)


def test_crack_faces_open_apart(g):
    """The two faces of a crack share a connectivity normal but not a body."""
    g.model.geometry.add_box(-50, -50, -50, 100, 100, 100, label="box")
    g.model.geometry.add_rectangle(-10, -10, 0, 20, 20, label="plane")
    g.model.boolean.fragment(objects="box", tools="plane", cleanup_free=False)
    g.physical.add_volume("box", name="Body")
    g.physical.add_surface("plane", name="Crack")
    g.mesh.sizing.set_global_size(20.0)
    g.mesh.generation.generate(dim=3)
    g.mesh.editing.crack("Crack", dim=2)
    for name in ("Crack_normal", "Crack_inverted"):
        for reduction in ("tributary", "consistent"):
            with g.loads.case(f"{name}-{reduction}"):
                g.loads.surface.pressure(
                    name, magnitude=P, reduction=reduction)
    fem = g.mesh.queries.get_fem_data(dim=3)
    for name, sign in (("Crack_normal", 1.0), ("Crack_inverted", -1.0)):
        for reduction in ("tributary", "consistent"):
            np.testing.assert_allclose(
                _total(_records(fem, f"{name}-{reduction}")),
                [0.0, 0.0, sign * P * 400.0], atol=1e-6)


@pytest.mark.parametrize("face", [
    [1, 2, 3, 5, 6, 7],     # connectivity normal +z, into the body
    [1, 3, 2, 7, 6, 5],     # connectivity normal -z, out of it
], ids=["normal-in", "normal-out"])
def test_flat_element_under_a_curved_face(g, face):
    """Midside nodes past the element's centroid do not turn the pressure.

    One tet10 on the face z = 4 B x y over the unit triangle, its apex H
    above the first corner, so the body is on the +z side.  The mapping has
    x, y linear and dz/dL4 = H everywhere: a valid element.  With B = 2 H the
    six face nodes average z = B/6, above the corner centroid z = H/4.
    By hand, the face's area vector towards the body is
    ``int (-4By, -4Bx, 1) dA = (-2B/3, -2B/3, 1/2)``.
    """
    H, B = 0.1, 0.2
    nodes = np.array([
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, H],
        [.5, 0, 0], [.5, .5, B], [0, .5, 0],
        [0, 0, H / 2], [0, .5, H / 2], [.5, 0, H / 2]], dtype=float)
    gmsh.model.addDiscreteEntity(2, 1)
    gmsh.model.addDiscreteEntity(3, 1, [1])
    gmsh.model.mesh.addNodes(3, 1, list(range(1, 11)), nodes.ravel())
    gmsh.model.mesh.addElementsByType(1, 9, [1], face)
    gmsh.model.mesh.addElementsByType(1, 11, [2], list(range(1, 11)))
    _, dets, _ = gmsh.model.mesh.getJacobians(
        11, gmsh.model.mesh.getIntegrationPoints(11, "Gauss6")[0])
    np.testing.assert_allclose(dets, H)
    gmsh.model.addPhysicalGroup(3, [1], name="Body")
    gmsh.model.addPhysicalGroup(2, [1], name="Wall")
    with g.loads.case("cons"):
        g.loads.surface.pressure("Wall", magnitude=P, reduction="consistent")
    with g.loads.case("trib"):
        g.loads.surface.pressure("Wall", magnitude=P)
    fem = g.mesh.queries.get_fem_data(dim=3)
    np.testing.assert_allclose(
        _total(_records(fem, "cons")),
        P * np.array([-2 * B / 3, -2 * B / 3, 0.5]), atol=1e-12)
    # Tributary works on the flat corner triangle.
    np.testing.assert_allclose(
        _total(_records(fem, "trib")), [0.0, 0.0, P * 0.5], atol=1e-12)


def test_traction_and_shear_do_not_read_the_orientation(g):
    _cavity(g, 2)
    with g.loads.case("t"):
        g.loads.surface.traction(
            "Wall", (0.0, 0.0, -P), reduction="consistent")
    before = g.loads._face_outward_normals
    g.loads._face_outward_normals = lambda faces: pytest.fail("not needed")
    try:
        fem = g.mesh.queries.get_fem_data(dim=3)
    finally:
        g.loads._face_outward_normals = before
    assert _total(_records(fem, "t"))[2] < 0.0


def test_surface_model_keeps_the_connectivity_normal(g):
    """No volumes, so there is no body to push into: unchanged."""
    g.model.geometry.add_rectangle(0, 0, 0, 1, 1, label="plate")
    g.physical.add_surface("plate", name="Plate")
    g.mesh.sizing.set_global_size(0.5)
    g.mesh.generation.generate(dim=2)
    with g.loads.case("c"):
        g.loads.surface.pressure("Plate", magnitude=P, reduction="consistent")
    fem = g.mesh.queries.get_fem_data(dim=2)
    np.testing.assert_allclose(
        _total(_records(fem, "c")), [0.0, 0.0, -P], atol=1e-12)


def test_resolver_flips_only_the_faces_that_disagree():
    tags = np.arange(1, 7)
    xyz = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                    [5, 0, 0], [6, 0, 0], [5, 1, 0]], dtype=float)
    r = LoadResolver(tags, xyz)
    defn = SurfaceLoadDef(target="x", magnitude=P, mode="pressure",
                          reduction="consistent")
    faces = [[1, 2, 3], [4, 5, 6]]
    up = np.array([0.0, 0.0, 1.0])
    recs = {int(x.node_id): x.force_xyz[2] for x in
            r.resolve_surface_consistent(defn, faces, outwards=[up, -up])}
    np.testing.assert_allclose([recs[i] for i in (1, 2, 3)], -P / 6)
    np.testing.assert_allclose([recs[i] for i in (4, 5, 6)], P / 6)


# ---------------------------------------------------------------------
# More clear targets: every face has a solid behind it, on one side only.
# ---------------------------------------------------------------------

REDUCTIONS = ("consistent", "tributary")


def _press(g, target, dim=3):
    """Pressure ``P`` on *target* per reduction; ``{reduction: records}``."""
    for red in REDUCTIONS:
        with g.loads.case(red):
            g.loads.surface.pressure(target, magnitude=P, reduction=red)
    fem = g.mesh.queries.get_fem_data(dim=dim)
    return fem, {red: _records(fem, red) for red in REDUCTIONS}


def _press_silently(g, target, dim=3):
    with warnings.catch_warnings():
        warnings.simplefilter("error", PressureDirectionWarning)
        return _press(g, target, dim)


def _extruded_base(g, size, height, recombined=False, mesh_size=1.0):
    """Square slab at z = 0, meshed dim=3; its base (PG 'Base') has its
    connectivity normal along +z, into the slab."""
    occ = gmsh.model.occ
    base = occ.addRectangle(0, 0, 0, size, size)
    occ.extrude([(2, base)], 0, 0, height)
    occ.synchronize()
    gmsh.model.addPhysicalGroup(
        3, [t for _, t in gmsh.model.getEntities(3)], name="Body")
    gmsh.model.addPhysicalGroup(2, [base], name="Base")
    if recombined:
        for _, c in gmsh.model.getBoundary([(2, base)], oriented=False):
            gmsh.model.mesh.setTransfiniteCurve(c, 4)
        gmsh.model.mesh.setTransfiniteSurface(base)
        gmsh.model.mesh.setRecombine(2, base)
    g.mesh.sizing.set_global_size(mesh_size)
    g.mesh.generation.generate(dim=3)


def test_extruded_slab_base_is_pushed_into_the_slab(g):
    """Convex, yet the source face of an extrusion has its connectivity
    normal into the body: the sign of its consistent pressure changed."""
    _extruded_base(g, 4, 0.5)
    _, recs = _press_silently(g, "Base")
    for red in REDUCTIONS:
        np.testing.assert_allclose(
            _total(recs[red]), [0.0, 0.0, P * 16.0], atol=1e-9)


def test_pyramid14_solid_orients_its_faces(g):
    """A recombined face on a volume of tetrahedra is backed by pyramids.
    At order 2 they are pyramid14, which is not in the element topology
    table either: the tributary pressure used to pull."""
    _extruded_base(g, 2, 1, recombined=True)
    g.mesh.generation.set_order(2)
    assert 14 in gmsh.model.mesh.getElementTypes(3)
    assert len(g.loads._target_faces("Base")[0]) == 4
    _, recs = _press_silently(g, "Base")
    for red in REDUCTIONS:
        np.testing.assert_allclose(
            _total(recs[red]), [0.0, 0.0, P * 4.0], atol=1e-9)


def test_prism18_solid_orients_its_faces(g):
    """A closed boundary in equilibrium: prism18 is not in the element
    topology table, and its faces used to keep the connectivity normal."""
    occ = gmsh.model.occ
    ring, _ = occ.cut([(2, occ.addDisk(0, 0, 0, 1.4, 1.4))],
                      [(2, occ.addDisk(0, 0, 0, 1, 1))])
    occ.extrude(ring, 0, 0, 1, numElements=[2], recombine=True)
    occ.synchronize()
    gmsh.model.addPhysicalGroup(
        3, [t for _, t in gmsh.model.getEntities(3)], name="Body")
    gmsh.model.addPhysicalGroup(
        2, [t for _, t in gmsh.model.getEntities(2)], name="All")
    g.mesh.sizing.set_global_size(0.6)
    g.mesh.generation.generate(dim=3)
    g.mesh.generation.set_order(2)
    assert list(gmsh.model.mesh.getElements(3)[0]) == [13]
    fem, recs = _press_silently(g, "All")
    xyz = dict(zip((int(n) for n in fem.nodes.ids), np.asarray(fem.nodes.coords)))
    np.testing.assert_allclose(_total(recs["tributary"]), 0.0, atol=1e-9)
    np.testing.assert_allclose(_total(recs["consistent"]), 0.0, atol=1e-9)
    # Divergence theorem again: sum x . F = -3 P V for a loaded solid.
    np.testing.assert_allclose(
        sum(float(np.dot(xyz[int(r.node_id)], r.force_xyz))
            for r in recs["consistent"]),
        -3 * P * _meshed_volume(), rtol=1e-9)


def test_both_crack_faces_in_one_target_do_not_warn(g):
    """They meet at the crack front, on opposite sides of one plane, but
    around the fold they bound the same body from outside."""
    g.model.geometry.add_box(-50, -50, -50, 100, 100, 100, label="box")
    g.model.geometry.add_rectangle(-10, -10, 0, 20, 20, label="plane")
    g.model.boolean.fragment(objects="box", tools="plane", cleanup_free=False)
    g.physical.add_volume("box", name="Body")
    g.physical.add_surface("plane", name="Crack")
    g.mesh.sizing.set_global_size(20.0)
    g.mesh.generation.generate(dim=3)
    g.mesh.editing.crack("Crack", dim=2)
    lips = [dt for name in ("Crack_normal", "Crack_inverted")
            for dt in g.loads._resolve_entities(name, expected_dim=2)]
    _, recs = _press_silently(g, lips)
    for red in REDUCTIONS:
        np.testing.assert_allclose(_total(recs[red]), 0.0, atol=1e-6)
        # Each lip carries P * 400, spread over nodes that the other shares
        # only at the front.
        fz = np.array([r.force_xyz[2] for r in recs[red]])
        assert fz.max() > 0.0 > fz.min()


def test_hexahedral_crack_lips(g):
    """At the crack front the hexahedron across the crack shares three
    corners with a lip face, but none of its own faces is that face."""
    X, Z = [-2, -1, 1, 2], [-2, 0, 2]
    occ = gmsh.model.occ
    boxes = [(3, occ.addBox(X[i], X[j], Z[k],
                            X[i + 1] - X[i], X[j + 1] - X[j], 2))
             for i in range(3) for j in range(3) for k in range(2)]
    occ.fragment(boxes[:1], boxes[1:])
    occ.synchronize()
    crack = [t for _, t in gmsh.model.getEntities(2)
             if np.allclose(occ.getCenterOfMass(2, t), 0, atol=1e-6)]
    for _, c in gmsh.model.getEntities(1):
        gmsh.model.mesh.setTransfiniteCurve(c, 3)
    for _, s in gmsh.model.getEntities(2):
        gmsh.model.mesh.setTransfiniteSurface(s)
        gmsh.model.mesh.setRecombine(2, s)
    for _, v in gmsh.model.getEntities(3):
        gmsh.model.mesh.setTransfiniteVolume(v)
    gmsh.model.addPhysicalGroup(
        3, [t for _, t in gmsh.model.getEntities(3)], name="Body")
    gmsh.model.addPhysicalGroup(2, crack, name="Crack")
    g.mesh.generation.generate(dim=3)
    assert list(gmsh.model.mesh.getElementTypes(3)) == [5]
    before = set(gmsh.model.getEntities(2))
    g.mesh.editing.crack("Crack", dim=2, side_labels=False)
    lips = [(2, crack[0]), *(set(gmsh.model.getEntities(2)) - before)]
    assert len(lips) == 2

    # The one node inside each 2 x 2 lip is not shared: the hexahedra that
    # use it are the body of that lip.
    pushes = []
    for lip in lips:
        faces = np.array(g.loads._target_faces([lip]))
        assert faces.shape == (4, 4)
        centre = next(n for n in faces[0] if (faces == n).any(axis=1).all())
        hexes = np.reshape(gmsh.model.mesh.getElementsByType(5)[1], (-1, 8))
        body = {int(n) for row in hexes if centre in row for n in row}
        side = np.sign(np.mean(
            [gmsh.model.mesh.getNode(n)[0][2] for n in body]))
        g.loads._clear_declarations()
        _, recs = _press_silently(g, [lip])
        for red in REDUCTIONS:
            np.testing.assert_allclose(
                _total(recs[red]), [0.0, 0.0, side * P * 4.0], atol=1e-9)
        pushes.append(side)
    assert sorted(pushes) == [-1.0, 1.0]


def test_quad_over_two_tetrahedra(g):
    """The own faces of the two tetrahedra are the halves of the quad."""
    gmsh.model.addDiscreteEntity(2, 1)
    gmsh.model.addDiscreteEntity(3, 1, [1])
    gmsh.model.mesh.addNodes(3, 1, [1, 2, 3, 4, 5], [
        0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, .5, .5, 1])
    gmsh.model.mesh.addElementsByType(1, 3, [1], [1, 2, 3, 4])
    gmsh.model.mesh.addElementsByType(1, 4, [2, 3], [1, 2, 3, 5, 1, 3, 4, 5])
    gmsh.model.addPhysicalGroup(3, [1], name="Body")
    gmsh.model.addPhysicalGroup(2, [1], name="Face")
    _, recs = _press_silently(g, "Face")
    for red in REDUCTIONS:
        np.testing.assert_allclose(
            _total(recs[red]), [0.0, 0.0, P], atol=1e-12)


def test_surface_named_twice_is_not_its_own_neighbour(g):
    """It is loaded twice, as before, and nothing cancels."""
    top = _slab_top(g)
    _, recs = _press_silently(g, [(2, top), (2, top)])
    for red in REDUCTIONS:
        np.testing.assert_allclose(
            _total(recs[red]), [0.0, 0.0, -2 * P * 4.0], atol=1e-9)


def _slab_top(g):
    slab = gmsh.model.occ.addBox(0, 0, 0, 2, 2, 1)
    gmsh.model.occ.synchronize()
    gmsh.model.addPhysicalGroup(3, [slab], name="Body")
    g.mesh.sizing.set_global_size(1.0)
    g.mesh.generation.generate(dim=3)
    return next(t for _, t in gmsh.model.getEntities(2)
                if gmsh.model.occ.getCenterOfMass(2, t)[2] > 0.9)


# ---------------------------------------------------------------------
# Targets whose direction is not clear: the result of before, and one
# warning per pressure.
# ---------------------------------------------------------------------

def _plane_with_boxes(g, boxes):
    """2 x 2 plane at z = 0 (PG 'Plane') fragmented with *boxes*, which
    are created, and so numbered, in the order given."""
    occ = gmsh.model.occ
    rect = occ.addRectangle(0, 0, 0, 2, 2)
    vols = [(3, occ.addBox(*b)) for b in boxes]
    occ.fragment([(2, rect)], vols)
    occ.synchronize()
    plane = [t for _, t in gmsh.model.getEntities(2)
             if abs(gmsh.model.getBoundingBox(2, t)[2]) < 1e-5
             and abs(gmsh.model.getBoundingBox(2, t)[5]) < 1e-5]
    gmsh.model.addPhysicalGroup(
        3, [t for _, t in gmsh.model.getEntities(3)], name="Body")
    gmsh.model.addPhysicalGroup(2, plane, name="Plane")
    g.mesh.sizing.set_global_size(0.5)
    g.mesh.generation.generate(dim=3)


ABOVE, ABOVE_L = (0, 0, 0, 2, 2, 1), (0, 0, 0, 1, 2, 1)
BELOW, BELOW_R = (0, 0, -1, 2, 2, 1), (1, 0, -1, 1, 2, 1)
BOTH = "{n} have a solid on both sides"
NONE = "have no solid behind them, and others do"
CANCELS = "from the opposite side to a neighbouring face, so the load partly"
OPPOSED = "have their solid on the opposite side to that of a neighbouring face"


def _before(g, fem, target):
    """The records of each reduction before the rule on clear targets:
    ``_face_outward_normals`` for tributary, connectivity for consistent."""
    r = LoadResolver(fem.nodes.ids, fem.nodes.coords)
    faces = g.loads._target_faces(target)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        normals = g.loads._face_outward_normals(faces)
    trib = r.resolve_surface_tributary(
        SurfaceLoadDef(target=target, magnitude=P, mode="pressure"),
        faces, outwards=normals)
    cons = r.resolve_surface_consistent(
        SurfaceLoadDef(target=target, magnitude=P, mode="pressure",
                       reduction="consistent"),
        g.loads._target_faces_full(target))
    return {"tributary": trib, "consistent": cons}


@pytest.mark.parametrize("boxes,cons,trib", [
    # Total F_z by hand, P * A = 8.  The consistent reduction follows the
    # connectivity, +z.  The tributary one pushes into the first solid that
    # gmsh lists, and against the connectivity where there is none.
    ([ABOVE, BELOW], (-8, [BOTH]), (8, [BOTH])),
    ([BELOW, ABOVE], (-8, [BOTH]), (-8, [BOTH])),
    ([ABOVE_L], (-8, [NONE]), (0, [NONE, CANCELS])),
    ([BELOW_R], (-8, [NONE]), (-8, [NONE])),
    ([ABOVE_L, BELOW_R], (-8, [OPPOSED]), (0, [CANCELS])),
], ids=["above-first", "below-first", "half-above", "half-below", "opposed"])
def test_unclear_target_keeps_its_result_and_warns(g, boxes, cons, trib):
    _plane_with_boxes(g, boxes)
    n = len(g.loads._target_faces("Plane"))
    with pytest.warns(PressureDirectionWarning) as caught:
        fem, recs = _press(g, "Plane")
    assert len(caught) == 2     # one per pressure
    before = _before(g, fem, "Plane")
    for w, (red, (fz, why)) in zip(
            caught, [("consistent", cons), ("tributary", trib)]):
        text = str(w.message)
        assert "'Plane'" in text and f"({red} reduction)" in text
        assert "surface.traction on the same target" in text
        for reason in (BOTH, NONE, CANCELS, OPPOSED):
            assert (reason.format(n=n) in text) == (reason in why), text
        assert w.filename == __file__   # the get_fem_data call in _press
        np.testing.assert_allclose(
            _total(recs[red]), [0.0, 0.0, fz], atol=1e-9)
        assert ({r.node_id: r.force_xyz for r in recs[red]}
                == {r.node_id: r.force_xyz for r in before[red]})
    # The autosave of end() resolves again: nothing new to say.
    with warnings.catch_warnings():
        warnings.simplefilter("error", PressureDirectionWarning)
        g.mesh.queries.get_fem_data()


def test_lumped_force_and_displacement_do_not_warn(g):
    """They share ``_face_outward_normals`` with the tributary pressure,
    which pushes into the solid listed first: outward is -z here."""
    _plane_with_boxes(g, [ABOVE, BELOW])
    with g.loads.case("lumped"):
        g.loads.surface.force_resultant_center_mass(
            "Plane", magnitude=5.0, normal=True)
    with g.displacements.case("sp"):
        g.displacements.surface("Plane", magnitude=0.1, normal=True)
    with g.loads.case("element"):
        g.loads.surface.pressure("Plane", magnitude=P, target_form="element")
    with warnings.catch_warnings():
        warnings.simplefilter("error", PressureDirectionWarning)
        fem = g.mesh.queries.get_fem_data(dim=3)
    np.testing.assert_allclose(
        _total(_records(fem, "lumped")), [0.0, 0.0, -5.0], atol=1e-9)
    uz = [float(sp.value) for sp in fem.nodes.sp if int(sp.dof) == 3]
    np.testing.assert_allclose(uz, -0.1, atol=1e-12)
    element = [r.params for r in fem.elements.loads]
    assert len(element) == len(g.loads._target_faces("Plane"))
    assert all(p["p"] == P for p in element)


@pytest.mark.parametrize("flipped", [False, True])
def test_shell_warns_only_when_its_normals_disagree(g, flipped):
    occ = gmsh.model.occ
    a, b = occ.addRectangle(0, 0, 0, 1, 2), occ.addRectangle(1, 0, 0, 1, 2)
    occ.fragment([(2, a)], [(2, b)])
    occ.synchronize()
    gmsh.model.addPhysicalGroup(2, [a, b], name="Slab")
    g.mesh.sizing.set_global_size(0.5)
    g.mesh.generation.generate(dim=2)
    if not flipped:
        _, recs = _press_silently(g, "Slab", dim=2)
    else:
        gmsh.model.mesh.reverse([(2, b)])
        with pytest.warns(PressureDirectionWarning, match=CANCELS) as caught:
            _, recs = _press(g, "Slab", dim=2)
        assert len(caught) == 2
        assert "solid" not in str(caught[0].message)
    for red in REDUCTIONS:
        np.testing.assert_allclose(
            _total(recs[red]), [0, 0, 0.0 if flipped else -P * 4.0],
            atol=1e-9)


def test_only_analysed_solids_count(g):
    """Shells taken from CAD volumes: the volumes are meshed, but they are
    not in the FEMData, so the wall between two of them is a plain shell."""
    _plane_with_boxes(g, [BELOW, ABOVE])
    _, recs = _press_silently(g, "Plane", dim=2)
    for red in REDUCTIONS:
        np.testing.assert_allclose(
            _total(recs[red]), [0.0, 0.0, -P * 4.0], atol=1e-9)
    g.loads._clear_declarations()
    with pytest.warns(PressureDirectionWarning, match="on both sides"):
        _press(g, "Plane", dim=3)


def test_shell_taken_from_a_cad_volume(tmp_path):
    """The base of a meshed box, analysed as a shell.  By hand, P * A = 8:
    tributary pushes into the CAD volume (+z), consistent against the
    element normal (-z).  The file that ``end()`` writes holds the volume,
    so there both push into it, and one warning names the consistent one."""
    path = tmp_path / "m.h5"
    with pytest.warns(PressureDirectionWarning) as caught:
        with apeGmsh(model_name="shell", save_to=path) as g:
            _extruded_base(g, 2, 1)
            fem, recs = _press_silently(g, "Base", dim=2)
            assert {t.name for t in fem.elements.types} == {"tri3"}
            n = len(g.loads._target_faces("Base"))
    text, = _direction_warnings(caught)
    assert "'Base' in case 'consistent' (consistent reduction)" in text
    assert str(path) in text and f"on {n} of its {n} faces" in text
    assert "fem.to_h5(path)" in text
    saved = FEMData.from_h5(str(path))
    for red, analysed in (("tributary", 8.0), ("consistent", -8.0)):
        np.testing.assert_allclose(
            _total(recs[red]), [0.0, 0.0, analysed], atol=1e-9)
        np.testing.assert_allclose(
            _total(_records(saved, red)), [0.0, 0.0, 8.0], atol=1e-9)


def _direction_warnings(caught):
    return [str(w.message) for w in caught
            if issubclass(w.category, PressureDirectionWarning)]


@pytest.mark.parametrize("how, name, saved, warned", [
    ("to_h5", "other.h5", -8.0, ["own.h5"]),
    ("to_h5", "own.h5", 8.0, ["own.h5"]),
    ("g.save", "other.h5", 8.0, ["other.h5", "own.h5"]),
])
def test_which_file_holds_the_analysed_shell_load(
        tmp_path, how, name, saved, warned):
    """The changelog and ``docs/how-to/face-pressure.md`` say how to save the
    analysed load (P * A = 8, -z): ``fem.to_h5`` on a file that the session
    does not write.  ``end()`` replaces the session's own file, and
    ``g.save()`` writes the volume too; each file they write is named in a
    warning.  If a row changes, correct both texts."""
    path = tmp_path / name
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with apeGmsh(model_name="shell", save_to=tmp_path / "own.h5") as g:
            _extruded_base(g, 2, 1)
            g.loads.surface.pressure(
                "Base", magnitude=P, reduction="consistent")
            fem = g.mesh.queries.get_fem_data(dim=2)
            np.testing.assert_allclose(
                _total(_records(fem)), [0.0, 0.0, -8.0], atol=1e-9)
            if how == "to_h5":
                fem.to_h5(str(path))
                np.testing.assert_allclose(
                    _total(_records(FEMData.from_h5(str(path)))),
                    [0.0, 0.0, -8.0], atol=1e-9)
            else:
                g.save(path)
    np.testing.assert_allclose(
        _total(_records(FEMData.from_h5(str(path)))),
        [0.0, 0.0, saved], atol=1e-9)
    said = _direction_warnings(caught)
    assert len(said) == len(warned)
    for text, file in zip(said, warned):
        assert f"{tmp_path / file} holds this load" in text


@pytest.mark.parametrize("extracted", [True, False])
def test_autosave_warns_only_of_a_pressure_not_yet_resolved(
        tmp_path, extracted):
    """A shell wall between two CAD volumes is silent at dim=2, and the
    volumes that ``end()`` adds were not analysed.  A pressure that nothing
    resolved before ``end()`` still gets its warning there."""
    g = apeGmsh(model_name="wall", save_to=tmp_path / "m.h5")
    g.begin()
    try:
        _plane_with_boxes(g, [BELOW, ABOVE])
        g.loads.surface.pressure("Plane", magnitude=P)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if extracted:
                g.mesh.queries.get_fem_data(dim=2)
                assert _direction_warnings(caught) == []
    finally:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            g.end()
    assert (tmp_path / "m.h5").exists()
    said = _direction_warnings(caught)
    assert len(said) == (0 if extracted else 1), said


def test_explicit_extraction_with_the_volumes_still_warns(tmp_path):
    """Only the autosave is exempt: the user asked for these solids, by
    ``get_fem_data()`` or by ``g.save()``."""
    with apeGmsh(model_name="wall", save_to=tmp_path / "m.h5") as g:
        _plane_with_boxes(g, [BELOW, ABOVE])
        g.loads.surface.pressure("Plane", magnitude=P)
        g.mesh.queries.get_fem_data(dim=2)
        with pytest.warns(PressureDirectionWarning, match="on both sides"):
            g.mesh.queries.get_fem_data()
        g.loads.surface.pressure("Plane", magnitude=P)
        g.mesh.queries.get_fem_data(dim=2)
        with pytest.warns(PressureDirectionWarning, match="on both sides"):
            g.save()


def test_each_definition_is_seen_under_the_default_filter(g):
    """Python prints one text once per line of code, so the text tells the
    definitions apart: by case, by name and by magnitude."""
    _plane_with_boxes(g, [BELOW, ABOVE])
    with g.loads.case("dead"):
        g.loads.surface.pressure("Plane", magnitude=P)
        g.loads.surface.pressure("Plane", magnitude=3.0)
        g.loads.surface.pressure("Plane", magnitude=P, name="soil")
    with g.loads.case("live"):
        g.loads.surface.pressure("Plane", magnitude=P)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        g.mesh.queries.get_fem_data(dim=3)
    said = _direction_warnings(caught)
    assert len(said) == 4, said
    assert ["'live'" in t for t in said] == [False, False, False, True]
    assert ["'soil'" in t for t in said] == [False, False, True, False]


# ---------------------------------------------------------------------
# A saved file that holds a pressure in the other direction (#3531).
# ---------------------------------------------------------------------

def _session(script, path=None, **kw):
    """Run ``script(g)`` in a session; return what its saves warned of."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with apeGmsh(model_name="m", save_to=path, **kw) as g:
            script(g)
    # "is not clear" is the other warning of this category.
    return [t for t in _direction_warnings(caught) if "holds this load" in t]


def _base_pressure(g, **kw):
    _extruded_base(g, 2, 1)
    g.loads.surface.pressure(
        "Base", **{"magnitude": P, "reduction": "consistent", **kw})


@pytest.mark.parametrize("dims, n", [
    ([], 0),            # nothing was extracted before
    ([2], 1),
    ([3], 0),
    ([None], 0),
    ([2, 3], 0),        # a helper view before the analysed solid
    ([3, 2], 1),        # the last one counts
    ([None, 2], 1),     # the save returns the cached first one
    ([None, 2, None], 0),   # and so does the last extraction
    ([2, 1], 1),
])
def test_save_is_compared_with_the_last_extraction(tmp_path, dims, n):
    def script(g):
        _base_pressure(g)
        for dim in dims:
            g.mesh.queries.get_fem_data(dim=dim)
    assert len(_session(script, tmp_path / "m.h5")) == n


@pytest.mark.parametrize("steps, last, n", [
    (["factory 2"], -8.0, 1),
    (["factory 3"], 8.0, 0),
    (["get 3", "factory 2"], -8.0, 1),
    (["get 2", "factory 3"], 8.0, 0),
    (["factory 3", "get 2"], -8.0, 1),
    (["factory 2", "get 3"], 8.0, 0),
    (["get None", "factory 2"], -8.0, 1),   # the save returns the cached one
    (["factory 2", "get None"], 8.0, 0),
    (["factory 2", "factory 3"], 8.0, 0),
    (["factory 3", "factory 2"], -8.0, 1),
])
def test_direct_factory_call_is_an_extraction(tmp_path, steps, last, n):
    """``FEMData.from_gmsh(session=g)`` is documented as equivalent to
    ``get_fem_data``.  By hand, P * A = 8: -z as a shell, +z in the file."""
    fems = []

    def script(g):
        _base_pressure(g)
        for step in steps:
            how, dim = step.split()
            dim = None if dim == "None" else int(dim)
            fems.append(g.mesh.queries.get_fem_data(dim=dim) if how == "get"
                        else FEMData.from_gmsh(session=g, dim=dim))
    said = _session(script, tmp_path / "m.h5")
    saved = FEMData.from_h5(str(tmp_path / "m.h5"))
    for fem, fz in ((fems[-1], last), (saved, 8.0)):
        np.testing.assert_allclose(
            _total(_records(fem)), [0.0, 0.0, fz], atol=1e-9)
    assert len(said) == n, said


@pytest.mark.parametrize("fails_in", ["loads", "masses"])
def test_failed_extraction_is_not_remembered(tmp_path, fails_in):
    """The masses are resolved after the loads, so there the directions of
    the failed dim=2 model were already known."""
    def script(g):
        _base_pressure(g)
        g.mesh.queries.get_fem_data(dim=3)
        if fails_in == "loads":
            g.loads.surface.pressure("no such group", magnitude=P)
            defs = g.loads.load_defs
        else:
            g.masses.point("no such group", mass=1.0)
            defs = g.masses.mass_defs
        with pytest.raises((KeyError, ValueError), match="no such group"):
            g.mesh.queries.get_fem_data(dim=2)
        defs.pop()
    assert _session(script, tmp_path / "m.h5") == []


def test_failed_factory_call_is_not_remembered(tmp_path):
    def script(g):
        _base_pressure(g)
        g.mesh.queries.get_fem_data(dim=3)
        g.loads.surface.pressure("no such group", magnitude=P)
        with pytest.raises((KeyError, ValueError), match="no such group"):
            FEMData.from_gmsh(session=g, dim=2)
        g.loads.load_defs.pop()
    assert _session(script, tmp_path / "m.h5") == []


def test_save_after_end_still_warns(tmp_path):
    """``g.save()`` works after ``end()``, from the snapshot it kept, so the
    directions must outlive the session."""
    with pytest.warns(PressureDirectionWarning):
        with apeGmsh(model_name="m", save_to=tmp_path / "m.h5") as g:
            _base_pressure(g)
            g.mesh.queries.get_fem_data(dim=2)
    with pytest.warns(PressureDirectionWarning, match="late.h5 holds this"):
        g.save(tmp_path / "late.h5")


def test_replaced_definitions_do_not_keep_their_directions(g):
    _extruded_base(g, 2, 1)
    for k in range(4):
        g.loads.load_defs.clear()
        g.loads.surface.pressure("Base", magnitude=1.0 + k)
        g.mesh.queries.get_fem_data(dim=2)
    gc.collect()
    g.mesh.queries.get_fem_data(dim=2)
    assert len(g.loads._pressed_by_user) == 1


def test_definition_set_aside_and_put_back_is_still_compared(tmp_path):
    """One case per extraction, then every case in the file."""
    def script(g):
        _base_pressure(g)
        g.loads.surface.pressure("Base", magnitude=3.0, reduction="consistent")
        both = list(g.loads.load_defs)
        for defn in both:
            g.loads.load_defs[:] = [defn]
            g.mesh.queries.get_fem_data(dim=2)
        g.loads.load_defs[:] = both
    assert len(_session(script, tmp_path / "m.h5")) == 2


def test_helper_view_of_a_solid_that_agrees_is_silent(tmp_path):
    """The outer faces of ``add_box`` have their connectivity outwards, so
    a dim=2 view after the solid pushes the same way."""
    def script(g):
        g.model.geometry.add_box(0, 0, 0, 2, 2, 1, label="box")
        gmsh.model.addPhysicalGroup(
            2, [t for _, t in gmsh.model.getEntities(2)], name="All")
        g.mesh.sizing.set_global_size(1.0)
        g.mesh.generation.generate(dim=3)
        _press(g, "All", dim=3)
        _press(g, "All", dim=2)
    assert _session(script, tmp_path / "m.h5") == []


def test_closed_cavity_is_compared_face_by_face(tmp_path):
    """The resultant over a closed wall is zero in both directions."""
    fems = []

    def script(g):
        _cavity(g, 1)
        fems.append(_press(g, "Wall", dim=2)[0])
    text, = _session(script, tmp_path / "m.h5")
    saved = FEMData.from_h5(str(tmp_path / "m.h5"))
    ours, theirs = ({r.node_id: r.force_xyz
                     for r in _records(f, "consistent")}
                    for f in (fems[0], saved))
    assert ours.keys() == theirs.keys()
    for node, force in ours.items():
        np.testing.assert_allclose(theirs[node], np.negative(force), atol=1e-12)
    np.testing.assert_allclose(np.sum(list(ours.values()), axis=0), 0, atol=1e-9)
    assert "'consistent'" in text


def _deck(g, folder):
    from apeGmsh.opensees import apeSees

    fem = g.mesh.queries.get_fem_data(dim=2)
    ops = apeSees(fem)
    ops.model(ndm=3, ndf=6)
    ops.element.ASDShellT3(pg="Base", section=(
        ops.section.ElasticMembranePlateSection(E=2e7, nu=0.2, h=0.2)))
    with ops.pattern.Plain(series=ops.timeSeries.Linear()) as p:
        p.from_model("default")
    ops.tcl(str(folder / "deck.tcl"))


@pytest.mark.parametrize("save_to", [False, True])
def test_file_of_the_bridge_is_kept_silently(tmp_path, monkeypatch, save_to):
    """The bridge writes the analysed view to the conventional path, and
    ``end()`` keeps it.  A file named in ``save_to=`` is the full model."""
    monkeypatch.setenv("APEGMSH_ARTIFACT_DIR", str(tmp_path))
    own = tmp_path / "own.h5"

    def script(g):
        _base_pressure(g)
        _deck(g, tmp_path)
    said = _session(script, own if save_to else None)
    np.testing.assert_allclose(
        _total(_records(FEMData.from_h5(str(tmp_path / "m.h5")))),
        [0.0, 0.0, -8.0], atol=1e-9)
    assert len(said) == (1 if save_to else 0), said
    if save_to:
        assert str(own) in said[0]


def test_no_warning_when_no_file_is_written(tmp_path):
    path = tmp_path / "m.h5"
    path.write_bytes(b"mine")

    def script(g):
        _base_pressure(g)
        g.mesh.queries.get_fem_data(dim=2)
    assert _session(script, path, overwrite=False) == []
    assert path.read_bytes() == b"mine"


def test_viewer_extraction_is_not_the_users(tmp_path, monkeypatch):
    """``g.mesh.viewer()`` reads the full model after the analysed view."""
    from apeGmsh.results import _app_stills

    monkeypatch.setattr(_app_stills, "open_fem", lambda fem, name: None)

    def script(g):
        _base_pressure(g)
        g.mesh.queries.get_fem_data(dim=2)
        g.mesh.viewer()
    assert len(_session(script, tmp_path / "m.h5")) == 1

    def viewer_only(g):
        _base_pressure(g)
        g.mesh.viewer()
    assert _session(viewer_only, tmp_path / "n.h5") == []


def test_reloaded_session_is_silent(tmp_path):
    def script(g):
        _base_pressure(g)
    _session(script, tmp_path / "m.h5")
    g = apeGmsh.from_h5(tmp_path / "m.h5")
    with warnings.catch_warnings():
        warnings.simplefilter("error", PressureDirectionWarning)
        g.mesh.queries.get_fem_data()
        g.save(tmp_path / "again.h5")


def _side_of_each_face():
    """``{three tags: outward vector of its side}`` of the 2x2x1 box."""
    return {
        frozenset(face): np.subtract(
            gmsh.model.occ.getCenterOfMass(2, s), (1.0, 1.0, 0.5))
        for _, s in gmsh.model.getEntities(2)
        for face in gmsh.model.mesh.getElementsByType(
            2, s)[1].reshape(-1, 3).tolist()}


def test_renumbered_mesh_is_not_compared_with_other_faces(tmp_path):
    """After ``renumber`` the same three tags can name a face elsewhere.
    The mesh must have three tags that move to the opposite side of the box:
    only there would a comparison by tags alone find the other direction."""
    def script(g):
        _extruded_base(g, 2, 1, mesh_size=0.2)
        gmsh.model.addPhysicalGroup(
            2, [t for _, t in gmsh.model.getEntities(2)], name="All")
        g.loads.surface.pressure("All", magnitude=P)
        g.mesh.queries.get_fem_data(dim=3)
        before = _side_of_each_face()
        g.mesh.partitioning.renumber(dim=3, base=1)
        after = _side_of_each_face()
        assert any(before[tags] @ after[tags] < -1e-6
                   for tags in before.keys() & after.keys()), (
            "no three tags moved to the opposite side: use another mesh size")
    assert _session(script, tmp_path / "m.h5") == []


@pytest.mark.parametrize("dims, magnitude, last, saved, n", [
    ([2], -P, -8.0, -8.0, 0),       # both turn, so the load is the same
    ([2], 0.0, -8.0, 0.0, 0),       # the file holds no load
    ([2], 2.5 * P, -8.0, 20.0, 1),
    ([3], -P, 8.0, -8.0, 0),        # the script's own change
    ([None, 2], -P, -8.0, 8.0, 1),  # the save returns the cached first one
])
def test_magnitude_edited_after_the_extraction(
        tmp_path, dims, magnitude, last, saved, n):
    """By hand, P * A = 8 on the base: -z as a shell, +z with the solid."""
    fems = []

    def script(g):
        _base_pressure(g)
        for dim in dims:
            fems.append(g.mesh.queries.get_fem_data(dim=dim))
        g.loads.load_defs[0].magnitude = magnitude
    said = _session(script, tmp_path / "m.h5")
    for fem, fz in ((fems[-1], last),
                    (FEMData.from_h5(str(tmp_path / "m.h5")), saved)):
        np.testing.assert_allclose(
            _total(_records(fem)), [0.0, 0.0, fz], atol=1e-9)
    assert len(said) == n, said


@pytest.mark.parametrize("factor, n", [(1, 1), (-1, 0)])
@pytest.mark.parametrize("magnitude", [
    np.array([P]), True, np.array([5.0, 7.0, P])], ids=str)
def test_magnitude_that_is_not_a_plain_number(tmp_path, magnitude, factor, n):
    """The resolvers take every value that multiplies a normal, for example
    the array of one value that ``scipy.optimize.fsolve`` returns.  By hand,
    p * A on the base with A = 4: -z as a shell, +z with the solid."""
    fems = []

    def script(g):
        _base_pressure(g, magnitude=magnitude)
        fems.append(g.mesh.queries.get_fem_data(dim=2))
        g.loads.load_defs[0].magnitude = factor * magnitude
    said = _session(script, tmp_path / "m.h5")
    fz = 4.0 * np.ravel(magnitude)[-1]
    for fem, total in ((fems[0], -fz),
                       (FEMData.from_h5(str(tmp_path / "m.h5")), factor * fz)):
        np.testing.assert_allclose(
            _total(_records(fem)), [0.0, 0.0, total], atol=1e-9)
    assert len(said) == n, said


def test_each_definition_has_its_own_warning_under_the_default_filter(
        tmp_path):
    """One name on three definitions: two differ in the file, and the third
    is the tributary one, which pushes into the CAD volume in both."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        with apeGmsh(model_name="m", save_to=tmp_path / "m.h5") as g:
            _base_pressure(g, name="wind")
            g.loads.surface.pressure(
                "Base", magnitude=3.0, reduction="consistent", name="wind")
            g.loads.surface.pressure("Base", magnitude=5.0, name="wind")
            g.mesh.queries.get_fem_data(dim=2)
    said = _direction_warnings(caught)
    assert len(said) == 2, said
    for text, magnitude in zip(said, (P, 3.0)):
        assert f"surface.pressure 'wind' of magnitude {magnitude} " in text


def test_equal_definitions_have_a_warning_each_under_the_default_filter(
        tmp_path):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        with apeGmsh(model_name="m", save_to=tmp_path / "m.h5") as g:
            _base_pressure(g)
            g.loads.surface.pressure(
                "Base", magnitude=P, reduction="consistent")
            g.mesh.queries.get_fem_data(dim=2)
    first, second = _direction_warnings(caught)
    assert second == f"{first} This is load number 2 with this same description."


def test_warning_as_an_error_leaves_both_files(tmp_path):
    """``-W error``: the error reaches the user, after the files."""
    with pytest.raises(PressureDirectionWarning, match="holds this load"):
        with warnings.catch_warnings():
            warnings.simplefilter("error", PressureDirectionWarning)
            with apeGmsh(model_name="m", save_to=tmp_path / "m.h5") as g:
                _base_pressure(g)
                g.mesh.queries.get_fem_data(dim=2)
    assert {p.name for p in tmp_path.iterdir()} == {"m.h5", "m.geometry.h5"}
    assert not gmsh.isInitialized()


@pytest.mark.parametrize(
    "magnitude", [[2.0], None, np.array([1.0, 2.0])],
    ids=["list", "none", "two-values"])
def test_a_pressure_with_no_faces_does_not_read_its_magnitude(g, magnitude):
    """A ``dim=1`` extraction of a ``dim=1`` mesh holds no face of the target:
    the error names the target and its missing faces, not the magnitude."""
    face = gmsh.model.occ.addRectangle(0, 0, 0, 1, 1)
    gmsh.model.occ.synchronize()
    gmsh.model.addPhysicalGroup(2, [face], name="Face")
    g.mesh.generation.generate(dim=1)
    g.loads.surface.pressure("Face", magnitude)
    with pytest.raises(ValueError, match=(
            "^Target 'Face' has no mesh surface elements to take the load")):
        g.mesh.queries.get_fem_data(dim=1)
