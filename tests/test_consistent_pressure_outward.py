"""Consistent pressure pushes into the body, whatever the connectivity says.

``g.loads.surface.pressure(+P)`` promises ``-P`` times the outward normal.
The tributary reduction took that normal from the adjacent volume; the
consistent one took it from the face connectivity, which gmsh points *into*
the body on a cavity wall, so the pressure pulled.  The oracle for a closed
wall is the divergence theorem on the meshed (curved) surface:
``sum x . F = 3 P V_cavity``, exact for the isoparametric faces.
"""
from __future__ import annotations

import warnings

import gmsh
import numpy as np
import pytest

from apeGmsh._kernel.defs.loads import SurfaceLoadDef
from apeGmsh._kernel.resolvers._load_resolver import LoadResolver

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
# One surface is loaded one way: faces with volume on both sides or on
# none, extruded bodies, and element types outside the topology table.
# ---------------------------------------------------------------------

REDUCTIONS = ("consistent", "tributary")


def _press(g, target, reductions=REDUCTIONS):
    """Pressure ``P`` on *target* per reduction; ``{reduction: records}``."""
    for red in reductions:
        with g.loads.case(red):
            g.loads.surface.pressure(target, magnitude=P, reduction=red)
    fem = g.mesh.queries.get_fem_data(dim=3)
    return fem, {red: _records(fem, red) for red in reductions}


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


ABOVE_L, ABOVE_R = (0, 0, 0, 1, 2, 1), (1, 0, 0, 1, 2, 1)
BELOW, BELOW_R = (0, 0, -1, 2, 2, 1), (1, 0, -1, 1, 2, 1)


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("size", [0.7, 0.4])
def test_plate_inside_one_solid_gets_the_whole_resultant(g, size, order):
    """Soil on both sides: no outward, so the connectivity normal (+z)."""
    g.model.geometry.add_box(-2, -2, -1, 4, 4, 2, label="soil")
    g.model.geometry.add_rectangle(-1, -1, 0, 2, 2, label="plate")
    g.model.boolean.fragment(objects="soil", tools="plate", cleanup_free=False)
    g.physical.add_volume("soil", name="Body")
    g.physical.add_surface("plate", name="Plate")
    g.mesh.sizing.set_global_size(size)
    g.mesh.generation.generate(dim=3)
    if order > 1:
        g.mesh.generation.set_order(order)
    # The same helper orients the lumped force and the face displacement.
    with g.loads.case("lumped"):
        g.loads.surface.force_resultant_center_mass(
            "Plate", magnitude=5.0, normal=True)
    with g.displacements.case("sp"):
        g.displacements.surface("Plate", magnitude=0.1, normal=True)
    fem, recs = _press(g, "Plate")
    for red in REDUCTIONS:
        np.testing.assert_allclose(
            _total(recs[red]), [0.0, 0.0, -P * 4.0], atol=1e-9)
    np.testing.assert_allclose(
        _total(_records(fem, "lumped")), [0.0, 0.0, 5.0], atol=1e-9)
    uz = [float(sp.value) for sp in fem.nodes.sp if int(sp.dof) == 3]
    np.testing.assert_allclose(uz, 0.1, atol=1e-12)


@pytest.mark.parametrize("boxes", [
    [ABOVE_L, BELOW, ABOVE_R], [ABOVE_L, ABOVE_R, BELOW],
    [BELOW, ABOVE_L, ABOVE_R]], ids=["mixed", "above-first", "below-first"])
def test_interface_does_not_depend_on_the_order_of_the_volumes(g, boxes):
    _plane_with_boxes(g, boxes)
    _, recs = _press(g, "Plane")
    for red in REDUCTIONS:
        np.testing.assert_allclose(
            _total(recs[red]), [0.0, 0.0, -P * 4.0], atol=1e-9)


@pytest.mark.parametrize("boxes,fz", [
    ([ABOVE_L], P * 4.0),               # half backed, half free
    ([BELOW_R], -P * 4.0),
    ([BELOW_R, ABOVE_L, ABOVE_R], P * 4.0),   # half backed, half buried
], ids=["block-above", "block-below", "half-buried"])
def test_partly_backed_plate_is_pushed_one_way(g, boxes, fz):
    """The part bounding a solid is pushed into it, and the rest with it."""
    _plane_with_boxes(g, boxes)
    _, recs = _press(g, "Plane")
    for red in REDUCTIONS:
        np.testing.assert_allclose(_total(recs[red]), [0, 0, fz], atol=1e-9)
        assert all(r.force_xyz[2] * fz >= 0.0 for r in recs[red])


def test_solids_on_opposite_sides_of_one_target_warn(g):
    """Each half is pushed into its own solid, which is not one uniform
    pressure on the plane: it cancels, and that is said."""
    _plane_with_boxes(g, [ABOVE_L, BELOW_R])
    with pytest.warns(UserWarning, match="opposite sides"):
        _, recs = _press(g, "Plane")
    for red in REDUCTIONS:
        np.testing.assert_allclose(_total(recs[red]), 0.0, atol=1e-9)
        assert max(r.force_xyz[2] for r in recs[red]) > 0.1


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
    lips = [g.loads._target_faces(n) for n in ("Crack_normal", "Crack_inverted")]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        nz = [n[2] for n in g.loads._face_outward_normals(lips[0] + lips[1])]
    np.testing.assert_allclose(
        nz, [-1.0] * len(lips[0]) + [1.0] * len(lips[1]), atol=1e-12)


def test_extruded_slab_base_is_pushed_into_the_slab(g):
    """Convex, yet the source face of an extrusion has its connectivity
    normal into the body: the sign of its consistent pressure changed."""
    occ = gmsh.model.occ
    base = occ.addRectangle(0, 0, 0, 4, 4)
    occ.extrude([(2, base)], 0, 0, 0.5)
    occ.synchronize()
    gmsh.model.addPhysicalGroup(
        3, [t for _, t in gmsh.model.getEntities(3)], name="Body")
    gmsh.model.addPhysicalGroup(2, [base], name="Base")
    g.mesh.sizing.set_global_size(1.0)
    g.mesh.generation.generate(dim=3)
    _, recs = _press(g, "Base")
    for red in REDUCTIONS:
        np.testing.assert_allclose(
            _total(recs[red]), [0.0, 0.0, P * 16.0], atol=1e-9)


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
    fem, recs = _press(g, "All")
    xyz = dict(zip((int(n) for n in fem.nodes.ids), np.asarray(fem.nodes.coords)))
    np.testing.assert_allclose(_total(recs["tributary"]), 0.0, atol=1e-9)
    np.testing.assert_allclose(_total(recs["consistent"]), 0.0, atol=1e-9)
    # Divergence theorem again: sum x . F = -3 P V for a loaded solid.
    np.testing.assert_allclose(
        sum(float(np.dot(xyz[int(r.node_id)], r.force_xyz))
            for r in recs["consistent"]),
        -3 * P * _meshed_volume(), rtol=1e-9)


# ---------------------------------------------------------------------
# Surfaces with volume on both sides everywhere: neighbouring CAD faces
# can have opposite connectivity normals (the base of an extrusion).
# ---------------------------------------------------------------------

def _inclusion(g, shape="block", first="inclusion", soil_top=1.5):
    """Inclusion of height 1 on z = -0.5, extruded, conformal in a soil
    box.  Returns ``({name: its surface tags}, its volume tag)``."""
    occ = gmsh.model.occ

    def add_soil():
        return [(3, occ.addBox(-1.5, -1.5, -1.5, 3, 3, 1.5 + soil_top))]

    soil = add_soil() if first != "inclusion" else []
    base = (occ.addRectangle(-.5, -.5, -.5, 1, 1) if shape == "block"
            else occ.addDisk(0, 0, -.5, .5, .5))
    inc = [dt for dt in occ.extrude([(2, base)], 0, 0, 1) if dt[0] == 3]
    soil = soil or add_soil()
    if first == "pit":      # excavated, then filled
        soil, _ = occ.cut(soil, inc, removeTool=False)
    occ.fragment(soil, inc)
    occ.synchronize()
    gmsh.model.addPhysicalGroup(
        3, [t for _, t in gmsh.model.getEntities(3)], name="Body")
    vol = next(t for _, t in gmsh.model.getEntities(3)
               if occ.getMass(3, t) < 1.01)
    faces = {"base": [], "sides": [], "top": []}
    for _, t in gmsh.model.getBoundary([(3, vol)], oriented=False):
        z = occ.getCenterOfMass(2, t)[2]
        faces["base" if z < -.4 else "top" if z > .4 else "sides"].append(t)
    g.mesh.sizing.set_global_size(0.5)
    g.mesh.generation.generate(dim=3)
    return faces, vol


def _work(fem, records):
    """``sum x . F``: ``-3 P V`` for a pressure all around the volume V."""
    xyz = dict(zip((int(n) for n in fem.nodes.ids),
                   np.asarray(fem.nodes.coords)))
    return sum(float(np.dot(xyz[int(r.node_id)], r.force_xyz))
               for r in records)


@pytest.mark.parametrize("shape", ["block", "disk"])
@pytest.mark.parametrize("first", ["inclusion", "soil", "pit"])
def test_closed_interface_is_in_equilibrium(g, shape, first):
    """The pressure pushes into the inclusion, whichever volume gmsh
    numbers first."""
    faces, vol = _inclusion(g, shape, first)
    gmsh.model.addPhysicalGroup(2, sum(faces.values(), []), name="T")
    pts, w = gmsh.model.mesh.getIntegrationPoints(4, "Gauss1")
    _, dets, _ = gmsh.model.mesh.getJacobians(4, pts, vol)
    volume = float(np.sum(dets) * w[0])
    fem, recs = _press(g, "T")
    for red in REDUCTIONS:
        np.testing.assert_allclose(_total(recs[red]), 0.0, atol=1e-9)
        np.testing.assert_allclose(
            _work(fem, recs[red]), -3 * P * volume, rtol=1e-9)


@pytest.mark.parametrize("flipped", ["none", "base", "all"])
@pytest.mark.parametrize("parts,fz,work", [
    (("base", "sides", "top"), 0.0, -6.0),
    (("base", "sides"), 2.0, -5.0),     # a footing's interface
    (("base", "top"), 0.0, -2.0),       # not connected
], ids=["closed", "base-sides", "base-top"])
def test_inclusion_interface_ignores_the_connectivity(
        g, parts, fz, work, flipped):
    """By hand for the unit cube centred at the origin: ``P * 1`` per
    face, each a distance 1/2 from it, pushing towards it."""
    faces, _ = _inclusion(g)
    flip = {"none": [], "base": faces["base"],
            "all": sum(faces.values(), [])}[flipped]
    if flip:
        gmsh.model.mesh.reverse([(2, t) for t in flip])
    gmsh.model.addPhysicalGroup(2, sum((faces[p] for p in parts), []), name="T")
    fem, recs = _press(g, "T")
    for red in REDUCTIONS:
        np.testing.assert_allclose(_total(recs[red]), [0, 0, fz], atol=1e-9)
        np.testing.assert_allclose(_work(fem, recs[red]), work, atol=1e-9)


def test_buried_base_goes_with_the_exposed_top(g):
    """The block's top is free, so it has an outward; its base touches the
    soil and no face of the target, but bounds the same block."""
    faces, _ = _inclusion(g, soil_top=0.5)
    gmsh.model.addPhysicalGroup(2, faces["base"] + faces["top"], name="T")
    fem, recs = _press(g, "T")
    for red in REDUCTIONS:
        np.testing.assert_allclose(_total(recs[red]), 0.0, atol=1e-9)
        np.testing.assert_allclose(_work(fem, recs[red]), -2.0, atol=1e-9)


def test_lumped_force_and_displacement_on_a_footing_interface(g):
    """They follow the mean outward of base and sides, which is -z."""
    faces, _ = _inclusion(g)
    gmsh.model.addPhysicalGroup(2, faces["base"] + faces["sides"], name="T")
    with g.loads.case("lumped"):
        g.loads.surface.force_resultant_center_mass(
            "T", magnitude=5.0, normal=True)
    with g.displacements.case("sp"):
        g.displacements.surface("T", magnitude=0.1, normal=True)
    fem = g.mesh.queries.get_fem_data(dim=3)
    np.testing.assert_allclose(
        _total(_records(fem, "lumped")), [0.0, 0.0, -5.0], atol=1e-9)
    uz = [float(sp.value) for sp in fem.nodes.sp if int(sp.dof) == 3]
    np.testing.assert_allclose(uz, -0.1, atol=1e-12)


@pytest.mark.parametrize("flip", [False, True])
def test_curved_interface_between_layers_keeps_its_connectivity(g, flip):
    """A sheet encloses nothing, so its bulge must not choose the side."""
    occ = gmsh.model.occ
    pts = [occ.addPoint(4 * i / 4, 4 * j / 4, 0.4 * (i == 2 and j == 2))
           for j in range(5) for i in range(5)]
    sheet = occ.addBSplineSurface(pts, 5)
    box = occ.addBox(0, 0, -1, 4, 4, 2)
    occ.fragment([(3, box)], [(2, sheet)])
    occ.synchronize()
    assert len(gmsh.model.getEntities(3)) == 2
    layer = [t for _, t in gmsh.model.getEntities(2)
             if len(gmsh.model.getAdjacencies(2, t)[0]) == 2]
    gmsh.model.addPhysicalGroup(3, [1, 2], name="Body")
    gmsh.model.addPhysicalGroup(2, layer, name="Layer")
    g.mesh.sizing.set_global_size(0.8)
    g.mesh.generation.generate(dim=3)
    if flip:
        gmsh.model.mesh.reverse([(2, t) for t in layer])
    face = g.loads._target_faces("Layer")[0]
    p = [gmsh.model.mesh.getNode(n)[0] for n in face[:3]]
    up = np.sign(np.cross(p[1] - p[0], p[2] - p[0])[2])
    _, recs = _press(g, "Layer")
    for red in REDUCTIONS:
        np.testing.assert_allclose(
            _total(recs[red])[2], -up * P * 16.0, rtol=1e-9)


@pytest.mark.parametrize("flipped,fz", [(1, -P * 4.0), (0, P * 4.0)])
def test_flat_interface_with_mixed_connectivity_is_loaded_one_way(
        g, flipped, fz):
    """Nothing to wrap around: the first face's normal decides."""
    _plane_with_boxes(g, [ABOVE_L, ABOVE_R, BELOW])
    plane = [t for _, t in gmsh.model.getEntities(2)
             if len(gmsh.model.getAdjacencies(2, t)[0]) == 2
             and abs(gmsh.model.occ.getCenterOfMass(2, t)[2]) < 1e-6]
    assert len(plane) == 2
    gmsh.model.mesh.reverse([(2, plane[flipped])])
    _, recs = _press(g, "Plane")
    for red in REDUCTIONS:
        np.testing.assert_allclose(_total(recs[red]), [0, 0, fz], atol=1e-9)
