"""
Derived rotational inertia — parallel-axis form.

`derive_rotational=True` on a Volume/Surface mass def computes per-node
rotational inertia from the element shape functions:

    I_xx^(I) = ρ ∫ N_I (y²+z²) dΩ − M_I (y_I²+z_I²)        (cyclic)

with ``x, y, z`` measured from the mean of the element's node
coordinates (#3245), so the global origin does not enter.

The governing physical invariant is **kinetic-energy consistency**:
the *assembled* rotational KE under a rigid rotation equals the
continuum value,

    Σ_I [ M_I r⊥,I² + I_⊥⊥^(I) ]  ==  ρ ∫_Ω r⊥² dΩ

about any axis on affine elements, and about the element's own
reference point on the others.  Away from that point a non-affine
element keeps a small error, because its HRZ masses do not reproduce
its centre of mass.

Individual per-node I values may be negative — they are parallel-axis
corrections, not standalone inertias. Tests assert the assembled
identity, never per-node positivity.
"""
from __future__ import annotations

import unittest

import numpy as np
import pytest

from apeGmsh.core.MassesComposite import _validate_derive_rotational
from apeGmsh.core.masses.defs import SurfaceMassDef, VolumeMassDef
from apeGmsh._kernel.resolvers._mass_resolver import MassResolver


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_CUBE = np.array([
    [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
    [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
], dtype=float)

_TET = np.array(
    [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float,
)

_QUAD = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float,
)


def _assembled_rot_ke(recs, coords_by_id):
    """(Tx, Ty, Tz) assembled rotational-KE coefficients about the
    three global axes through the origin.
    """
    Tx = Ty = Tz = 0.0
    for r in recs:
        x, y, z = coords_by_id[r.node_id]
        mx, my, mz, ixx, iyy, izz = r.mass
        Tx += mx * (y * y + z * z) + ixx
        Ty += my * (x * x + z * z) + iyy
        Tz += mz * (x * x + y * y) + izz
    return Tx, Ty, Tz


# =====================================================================
# Kinetic-energy consistency — the core invariant
# =====================================================================

class TestKineticEnergyConsistency(unittest.TestCase):

    def test_hex8_unit_cube_all_axes(self):
        tags = np.arange(1, 9, dtype=np.int64)
        r = MassResolver(tags, _CUBE)
        recs = r.resolve_volume_consistent(
            VolumeMassDef(target="c", density=1.0, derive_rotational=True),
            [tags],
        )
        cmap = {i + 1: _CUBE[i] for i in range(8)}
        Tx, Ty, Tz = _assembled_rot_ke(recs, cmap)
        # ∫(y²+z²) over [0,1]³ = 2/3, same for all axes by symmetry
        for T in (Tx, Ty, Tz):
            self.assertAlmostEqual(T, 2.0 / 3.0, places=9)

    def test_offset_cube_parallel_axis_correct(self):
        """Element far from the origin: the parallel-axis subtraction
        must keep the assembled KE equal to the continuum value.
        """
        shift = np.array([10.0, 10.0, 10.0])
        coords = _CUBE + shift
        tags = np.arange(1, 9, dtype=np.int64)
        r = MassResolver(tags, coords)
        recs = r.resolve_volume_consistent(
            VolumeMassDef(target="c", density=1.0, derive_rotational=True),
            [tags],
        )
        cmap = {i + 1: coords[i] for i in range(8)}
        Tx, _, _ = _assembled_rot_ke(recs, cmap)
        # ∫_{10}^{11}(y²+z²) over the unit cube = 2·(11³−10³)/3
        continuum = 2.0 * (11.0**3 - 10.0**3) / 3.0
        self.assertAlmostEqual(Tx, continuum, places=6)

    def test_tet4(self):
        tags = np.array([1, 2, 3, 4], dtype=np.int64)
        r = MassResolver(tags, _TET)
        recs = r.resolve_volume_consistent(
            VolumeMassDef(target="t", density=1.0, derive_rotational=True),
            [tags],
        )
        cmap = {i + 1: _TET[i] for i in range(4)}
        Tx, _, _ = _assembled_rot_ke(recs, cmap)
        # ∫(y²+z²) over the unit ref tet = 2·(1/60) = 1/30
        self.assertAlmostEqual(Tx, 1.0 / 30.0, places=9)

    def test_total_translational_mass_conserved(self):
        tags = np.arange(1, 9, dtype=np.int64)
        r = MassResolver(tags, _CUBE)
        recs = r.resolve_volume_consistent(
            VolumeMassDef(target="c", density=7.0, derive_rotational=True),
            [tags],
        )
        self.assertAlmostEqual(
            sum(x.mass[0] for x in recs), 7.0 * 1.0, places=9,
        )


# =====================================================================
# Per-node values are signed parallel-axis corrections
# =====================================================================

class TestPerNodeValuesAreCorrections(unittest.TestCase):

    def test_cube_nodes_share_one_negative_value(self):
        """The eight corners of a cube are equivalent, so their inertias
        are equal: ρ∫N_I(y²+z²) − M_I(y_I²+z_I²) = 1/48 − 1/16 about the
        centre.  Measured from the global origin they differed by corner,
        and some were positive (#3245).
        """
        tags = np.arange(1, 9, dtype=np.int64)
        r = MassResolver(tags, _CUBE)
        recs = r.resolve_volume_consistent(
            VolumeMassDef(target="c", density=1.0, derive_rotational=True),
            [tags],
        )
        rot = np.array([x.mass[3:] for x in recs])
        np.testing.assert_allclose(rot, -1.0 / 24.0, rtol=1e-12)


# =====================================================================
# Surface variant
# =====================================================================

class TestSurfaceDerivedRotational(unittest.TestCase):

    def test_unit_plate_izz(self):
        tags = np.array([1, 2, 3, 4], dtype=np.int64)
        r = MassResolver(tags, _QUAD)
        recs = r.resolve_surface_consistent(
            SurfaceMassDef(
                target="p", areal_density=1.0, derive_rotational=True,
            ),
            [[1, 2, 3, 4]],
        )
        cmap = {i + 1: _QUAD[i] for i in range(4)}
        _, _, Tz = _assembled_rot_ke(recs, cmap)
        # ∫(x²+y²) over the unit square = 2/3
        self.assertAlmostEqual(Tz, 2.0 / 3.0, places=9)


# =====================================================================
# Composition with dofs=
# =====================================================================

class TestComposesWithDofs(unittest.TestCase):

    def test_dofs_masks_translational_not_rotational(self):
        tags = np.arange(1, 9, dtype=np.int64)
        r = MassResolver(tags, _CUBE)
        recs = r.resolve_volume_consistent(
            VolumeMassDef(
                target="c", density=1.0,
                derive_rotational=True, dofs=[1, 2],
            ),
            [tags],
        )
        for x in recs:
            self.assertAlmostEqual(x.mass[2], 0.0)   # z translational masked
        # rotational still present (non-trivial)
        self.assertTrue(any(abs(x.mass[3]) > 1e-9 for x in recs))


# =====================================================================
# Validator
# =====================================================================

class TestValidator(unittest.TestCase):

    def test_default_false(self):
        self.assertFalse(_validate_derive_rotational(
            False, rotational=None, reduction="lumped",
        ))

    def test_ok_on_consistent(self):
        self.assertTrue(_validate_derive_rotational(
            True, rotational=None, reduction="consistent",
        ))

    def test_raises_with_explicit_rotational(self):
        with self.assertRaises(ValueError) as ctx:
            _validate_derive_rotational(
                True, rotational=(1, 2, 3), reduction="consistent",
            )
        self.assertIn("mutually exclusive", str(ctx.exception))

    def test_raises_on_lumped(self):
        with self.assertRaises(ValueError) as ctx:
            _validate_derive_rotational(
                True, rotational=None, reduction="lumped",
            )
        self.assertIn("consistent", str(ctx.exception))


# =====================================================================
# Independence from the global origin (#3245)
# =====================================================================

_SHIFTS = (0.0, 1e2, 1e5, 1e7)
_DIRECTION = np.array([1.0, -0.5, 0.25])

_TRAPEZOID = np.array(
    [[0, 0, 0], [2, 0, 0], [1.5, 1, 0], [0.2, 1, 0]], dtype=float,
)

# Bottom face 2 x 2, top face 1 x 1 and off-centre: non-constant Jacobian.
_FRUSTUM = np.array([
    [0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0],
    [0.2, 0.3, 1], [1.2, 0.3, 1], [1.2, 1.3, 1], [0.2, 1.3, 1],
], dtype=float)


# The trapezoid extruded by 0.5.  Its Jacobian does not vary along the
# height, so the hex8 rule integrates the second moments exactly.
_PRISM = np.vstack([_TRAPEZOID, _TRAPEZOID + [0, 0, 0.5]])


def _curved_tri6():
    p = np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0]], dtype=float)
    mid = [(p[a] + p[b]) / 2 for a, b in ((0, 1), (1, 2), (2, 0))]
    mid[1] = mid[1] + [0.15, 0.2, 0.1]          # bow one side
    return np.vstack([p, mid])


def _curved_tet10():
    p = np.array(
        [[0, 0, 0], [2, 0, 0], [0, 1, 0], [0, 0, 1.5]], dtype=float,
    )
    # Gmsh tet10 edge order
    edges = ((0, 1), (1, 2), (2, 0), (3, 0), (2, 3), (1, 3))
    mid = [(p[a] + p[b]) / 2 for a, b in edges]
    mid[1] = mid[1] + [0.15, 0.2, 0.0]
    mid[5] = mid[5] + [0.1, 0.0, 0.15]
    return np.vstack([p, mid])


def _nodal(coords, conns, dim, **kw):
    """``(n, 6)`` nodal masses of unit density, in the order of *coords*."""
    tags = np.arange(1, len(coords) + 1, dtype=np.int64)
    r = MassResolver(tags, coords)
    kw.setdefault("derive_rotational", True)
    if dim == 2:
        recs = r.resolve_surface_consistent(
            SurfaceMassDef(target="b", areal_density=1.0, **kw),
            [[int(n) for n in c] for c in conns],
        )
    else:
        recs = r.resolve_volume_consistent(
            VolumeMassDef(target="b", density=1.0, **kw),
            [np.asarray(c, dtype=np.int64) for c in conns],
        )
    out = np.zeros((len(coords), 6))
    for x in recs:
        out[x.node_id - 1] = x.mass
    return out


def _total_about(nodal, coords, point):
    d2 = (coords - point) ** 2
    perp = d2.sum(axis=1)[:, None] - d2
    return (nodal[:, :3] * perp + nodal[:, 3:]).sum(axis=0)


def _polygons(polys):
    """``(area, centroid, polar moment about the centroid)`` of a set of
    plane polygons, from the closed-form boundary sums (no quadrature)."""
    A, S, J = 0.0, np.zeros(2), 0.0
    for p in polys:
        q = np.roll(p, -1, axis=0)
        k = p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]
        s = np.sign(k.sum())
        A += s * k.sum() / 2
        S += s * ((p + q) * k[:, None]).sum(axis=0) / 6
        J += s * ((p * p + p * q + q * q).sum(axis=1) * k).sum() / 12
    c = S / A
    return A, c, J - A * float(c @ c)


def _tets(tets):
    """``(volume, centroid, (Ixx, Iyy, Izz) about the centroid)`` of a set
    of straight tets, from the closed-form vertex sums (no quadrature)."""
    V, S, D = 0.0, np.zeros(3), np.zeros(3)
    for p in tets:
        v = abs(np.linalg.det(p[1:] - p[0])) / 6
        s = p.sum(axis=0)
        V += v
        S += v * s / 4
        D += v / 20 * ((p * p).sum(axis=0) + s * s)
    c = S / V
    D = D - V * c * c
    return V, c, D.sum() - D


# This prism has planar faces, so any split into tets fills it exactly.
_KUHN = (
    (0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6),
    (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6),
)

_ELEMENTS = {
    "quad4": (_TRAPEZOID, 2),
    "tri6": (_curved_tri6(), 2),
    "hex8": (_FRUSTUM, 3),
    "tet10": (_curved_tet10(), 3),
}


@pytest.mark.parametrize("shift", _SHIFTS)
@pytest.mark.parametrize("name", list(_ELEMENTS))
def test_nodal_inertia_ignores_a_rigid_shift(name, shift):
    """Tolerance: a coordinate near X is stored to within ``spacing(X)/2``,
    so an inertia of scale ``M L²`` moves by a few ``M L · spacing(X)``.
    Ten of those are allowed; at 1e7 that is 2e-8 of ``M L²``.
    """
    coords, dim = _ELEMENTS[name]
    conn = [np.arange(1, len(coords) + 1)]
    ref = _nodal(coords, conn, dim)
    got = _nodal(coords + shift * _DIRECTION, conn, dim)

    M = ref[:, 0].sum()
    L = np.ptp(coords, axis=0).max()
    atol = 10 * M * L * np.spacing(shift + L)
    np.testing.assert_allclose(got[:, 3:], ref[:, 3:], rtol=0, atol=atol)


def test_non_affine_total_is_exact_about_the_element_point():
    """The centring point is the mean of the node coordinates: about it the
    total matches the closed form even on a tapered element."""
    p = _TRAPEZOID.mean(axis=0)
    A, c, J = _polygons([_TRAPEZOID[:, :2]])
    d = c - p[:2]
    got = _total_about(_nodal(_TRAPEZOID, [[1, 2, 3, 4]], 2), _TRAPEZOID, p)
    np.testing.assert_allclose(got[2], J + A * float(d @ d), rtol=1e-12)

    p = _PRISM.mean(axis=0)
    V, c, inertia = _tets([_PRISM[list(t)] for t in _KUHN])
    d2 = (c - p) ** 2
    nodal = _nodal(_PRISM, [np.arange(1, 9)], 3)
    np.testing.assert_allclose(
        _total_about(nodal, _PRISM, p),
        inertia + V * (d2.sum() - d2), rtol=1e-12,
    )


@pytest.mark.parametrize("shift, rtol", [(0.0, 1e-12), (1e5, 1e-9), (1e7, 1e-7)])
def test_affine_totals_match_the_closed_form(shift, rtol):
    """Triangle, rectangle, tet and box: exact about the centre, as before
    near the origin, and now also far from it."""
    s = shift * _DIRECTION
    tri = np.array([[0, 0, 0], [3, 0, 0], [1, 2, 0]], dtype=float)
    rect = _QUAD * [2, 1, 1]
    for coords in (tri, rect):
        _, c, J = _polygons([coords[:, :2]])
        conn = [np.arange(1, len(coords) + 1)]
        got = _total_about(
            _nodal(coords + s, conn, 2), coords, np.append(c, 0.0),
        )
        np.testing.assert_allclose(got[2], J, rtol=rtol)

    tet = _TET * [3, 2, 1]
    _, c, inertia = _tets([tet])
    got = _total_about(_nodal(tet + s, [np.arange(1, 5)], 3), tet, c)
    np.testing.assert_allclose(got, inertia, rtol=rtol)

    a, b, h = 3.0, 2.0, 1.0
    box = _CUBE * [a, b, h]
    got = _total_about(
        _nodal(box + s, [np.arange(1, 9)], 3), box, box.mean(axis=0),
    )
    exact = a * b * h / 12 * np.array(
        [b * b + h * h, a * a + h * h, a * a + b * b])
    np.testing.assert_allclose(got, exact, rtol=rtol)


@pytest.mark.parametrize("name", list(_ELEMENTS))
def test_translational_masses_are_the_hrz_ones(name):
    """Deriving the inertia leaves the translational masses bit-identical."""
    coords, dim = _ELEMENTS[name]
    coords = coords + 1e5 * _DIRECTION
    conn = [np.arange(1, len(coords) + 1)]
    plain = _nodal(coords, conn, dim, derive_rotational=False)
    assert np.array_equal(_nodal(coords, conn, dim)[:, :3], plain[:, :3])
    assert not plain[:, 3:].any()


def test_holed_plate_total_at_every_shift(g):
    """A 2 x 1 plate with a hole, recombined quads: the inertia about the
    plate's centre is within 0.5 % of the closed form of the meshed
    polygons at every shift.  The rest is the HRZ masses' own error."""
    geo = g.model.geometry
    plate = geo.add_rectangle(0, 0, 0, 2, 1)
    rim = geo.add_curve_loop([geo.add_circle(0.6, 0.5, 0, 0.25)])
    hole = geo.add_plane_surface([rim])
    cut = g.model.boolean.cut(plate, hole, dim=2)
    g.physical.add_surface(cut, name="Plate")
    g.masses.surface(
        "Plate", areal_density=1.0, reduction="consistent",
        derive_rotational=True,
    )
    g.mesh.sizing.set_global_size(0.12)
    g.mesh.structured.set_recombine("Plate")
    g.mesh.generation.generate(dim=2)
    fem = g.mesh.queries.get_fem_data(dim=2)

    row = {int(t): i for i, t in enumerate(fem.nodes.ids)}
    coords = np.asarray(fem.nodes.coords, dtype=float)
    faces = [
        [row[int(n)] + 1 for n in conn]
        for group in fem.elements for conn in group.connectivity
    ]
    assert {len(f) for f in faces} == {4}, "the plate must be all quads"
    _, c, J = _polygons([coords[np.array(f) - 1, :2] for f in faces])
    centre = np.append(c, 0.0)

    # What the public verb resolved is what the shifted runs repeat.
    resolved = np.zeros((len(coords), 6))
    for m in fem.nodes.masses:
        resolved[row[m.node_id]] = m.mass
    np.testing.assert_array_equal(resolved, _nodal(coords, faces, 2))

    for shift in _SHIFTS:
        nodal = _nodal(coords + shift * _DIRECTION, faces, 2)
        got = _total_about(nodal, coords, centre)[2]
        assert abs(got / J - 1.0) < 5e-3, (shift, got, J)


if __name__ == "__main__":
    unittest.main()
