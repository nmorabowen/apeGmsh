"""
Derived rotational inertia — parallel-axis form.

`derive_rotational="rigid_body"` on a Volume/Surface mass def computes per-node
rotational inertia from the element shape functions:

    I_xx^(I) = ρ ∫ N_I (y²+z²) dΩ − M_I (y_I²+z_I²)        (cyclic)

with ``x, y, z`` measured from the mean of the element's node
coordinates (#3245), so the global origin does not enter.

The governing physical invariant is **kinetic-energy consistency**:
the *assembled* rotational KE under a rigid rotation equals the
continuum value,

    Σ_I [ M_I r⊥,I² + I_⊥⊥^(I) ]  ==  ρ ∫_Ω r⊥² dΩ

about any axis parallel to a global one on affine elements, and about
those through the element's own reference point on the others, provided
that no ``dofs=`` mask drops a direction of ``M_I``.  The
products of inertia are not corrected; they are exact only on rectangles
and boxes with edges along the global axes.  Away from that point a non-affine
element keeps a small error, because its HRZ masses do not reproduce
its centre of mass.

Individual per-node I values may be negative — they are parallel-axis
corrections, not standalone inertias. Tests assert the assembled
identity, never per-node positivity.  On a part that deforms they make
the mass matrix indefinite, so ``True`` is refused and the user opts in
with ``"rigid_body"`` (#3491).
"""
from __future__ import annotations

import unittest

import numpy as np
import pytest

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
            VolumeMassDef(target="c", density=1.0, reduction="consistent",
                          derive_rotational="rigid_body"),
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
            VolumeMassDef(target="c", density=1.0, reduction="consistent",
                          derive_rotational="rigid_body"),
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
            VolumeMassDef(target="t", density=1.0, reduction="consistent",
                          derive_rotational="rigid_body"),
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
            VolumeMassDef(target="c", density=7.0, reduction="consistent",
                          derive_rotational="rigid_body"),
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
            VolumeMassDef(target="c", density=1.0, reduction="consistent",
                          derive_rotational="rigid_body"),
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
                target="p", areal_density=1.0, reduction="consistent",
                derive_rotational="rigid_body",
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
                target="c", density=1.0, reduction="consistent",
                derive_rotational="rigid_body", dofs=[1, 2],
            ),
            [tags],
        )
        for x in recs:
            self.assertAlmostEqual(x.mass[2], 0.0)   # z translational masked
        # rotational still present (non-trivial)
        self.assertTrue(any(abs(x.mass[3]) > 1e-9 for x in recs))


# =====================================================================
# The opt-in excludes rotational= and needs reduction="consistent"
# =====================================================================

_CONTRADICTIONS = [
    (dict(rotational=(9.0, 9.0, 9.0), reduction="consistent"),
     "mutually exclusive"),
    (dict(reduction="lumped"), "requires reduction='consistent'"),
    (dict(), "requires reduction='consistent'"),      # "lumped" by default
]


@pytest.mark.parametrize("kw, reason", _CONTRADICTIONS)
@pytest.mark.parametrize("verb", ["surface", "volume"])
def test_verb_refuses_a_contradictory_opt_in(g, verb, kw, reason):
    density = {"surface": "areal_density", "volume": "density"}[verb]
    with pytest.raises(ValueError, match=reason):
        getattr(g.masses, verb)(
            "Part", derive_rotational="rigid_body", **{density: 1.0}, **kw)
    assert g.masses.mass_defs == []


@pytest.mark.parametrize("kw, reason", _CONTRADICTIONS)
@pytest.mark.parametrize("cls", [SurfaceMassDef, VolumeMassDef])
def test_definition_refuses_a_contradictory_opt_in(cls, kw, reason):
    """Built directly, a definition used to drop the ``rotational=`` values,
    or to derive nothing, without a word."""
    with pytest.raises(ValueError, match=reason):
        cls(target="b", derive_rotational="rigid_body", **kw)


@pytest.mark.parametrize("cls", [SurfaceMassDef, VolumeMassDef])
def test_resolver_refuses_a_contradiction_set_on_a_built_definition(cls):
    defn = cls(target="b", reduction="consistent",
               derive_rotational="rigid_body")
    defn.rotational = (9.0, 9.0, 9.0)
    r = MassResolver(np.arange(1, 9), _CUBE)
    resolve = (r.resolve_surface_consistent if cls is SurfaceMassDef
               else r.resolve_volume_consistent)
    with pytest.raises(ValueError, match="mutually exclusive"):
        resolve(defn, [])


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
    kw.setdefault("derive_rotational", "rigid_body")
    kw.setdefault("reduction", "consistent")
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
        derive_rotational="rigid_body",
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


# =====================================================================
# Refused unless the part is a rigid body (#3491)
# =====================================================================

_REFUSED = [True, np.True_, 1, 0, None, "rigid", "RIGID_BODY", ""]


def _assert_refusal(exc, value):
    text = str(exc.value)
    assert text.startswith(f"derive_rotational={value!r} is not accepted")
    for part in ("negative at the nodes", "eigen and transient",
                 "rigid diaphragm is not enough", "Leave the option off",
                 'derive_rotational="rigid_body"', "all six DOFs",
                 "all three translational directions", "no dofs= mask",
                 "edges along the global axes", "not the products of inertia",
                 "negative eigenvalue"):
        assert part in text


@pytest.mark.parametrize("value", _REFUSED, ids=repr)
@pytest.mark.parametrize("verb", ["surface", "volume"])
def test_verb_refuses_everything_but_the_opt_in(g, verb, value):
    density = {"surface": "areal_density", "volume": "density"}[verb]
    with pytest.raises(ValueError) as exc:
        getattr(g.masses, verb)(
            "Part", reduction="consistent", derive_rotational=value,
            **{density: 1.0},
        )
    _assert_refusal(exc, value)
    assert g.masses.mass_defs == []


@pytest.mark.parametrize("value", _REFUSED, ids=repr)
@pytest.mark.parametrize("cls", [SurfaceMassDef, VolumeMassDef])
def test_definition_refuses_everything_but_the_opt_in(cls, value):
    with pytest.raises(ValueError) as exc:
        cls(target="b", derive_rotational=value)
    _assert_refusal(exc, value)


@pytest.mark.parametrize("cls", [SurfaceMassDef, VolumeMassDef])
def test_resolver_refuses_true_set_on_a_built_definition(cls):
    """A definition is a mutable dataclass, so the resolver checks again."""
    defn = cls(target="b", reduction="consistent")
    defn.derive_rotational = True
    r = MassResolver(np.arange(1, 9), _CUBE)
    resolve = (r.resolve_surface_consistent if cls is SurfaceMassDef
               else r.resolve_volume_consistent)
    with pytest.raises(ValueError) as exc:
        resolve(defn, [])
    _assert_refusal(exc, True)


@pytest.mark.parametrize("cls", [SurfaceMassDef, VolumeMassDef])
def test_definition_keeps_the_two_accepted_values(cls):
    assert cls(target="b").derive_rotational is False
    assert cls(target="b", derive_rotational=np.False_).derive_rotational is False
    opted = cls(target="b", reduction="consistent",
                derive_rotational="rigid_body")
    assert opted.derive_rotational == "rigid_body"


# Nodal (Ixx, Iyy, Izz) that ``derive_rotational=True`` gave at f311a6de919d,
# the last commit that accepted it, for the elements in ``_ELEMENTS``.
_BEFORE = {
    "quad4": [
        [-0.06631944444444443, -0.24253269675925926, -0.30885214120370375],
        [-0.06631944444444443, -0.34995630787037024, -0.41627575231481473],
        [-0.07118055555555554, -0.06116869212962958, -0.13234924768518513],
        [-0.07118055555555555, -0.13490480324074075, -0.2060853587962963],
    ],
    "tri6": [
        [-0.016327858318313404, -0.060170230405886316, -0.07627796486611033],
        [-0.016313059951028205, -0.11023778674114348, -0.12641521706432313],
        [-0.02865356055437284, -0.05981117555089726, -0.08831647118199937],
        [-0.05746627597320031, 0.038027738297668714, -0.01961333215430923],
        [-0.036990860446484294, -0.02174503816372257, -0.05250683155398472],
        [0.012145719025905692, -0.2104758194916408, -0.19849720386569628],
    ],
    "hex8": [
        [-0.19959490740740732, -0.1775752314814814, -0.29036458333333315],
        [-0.19959490740740732, -0.32271412037037017, -0.4355034722222219],
        [-0.2963541666666665, -0.32271412037037017, -0.5322627314814811],
        [-0.29635416666666664, -0.1775752314814814, -0.3871238425925926],
        [-0.11737268518518512, -0.1344155092592592, -0.14414930555555547],
        [-0.11737268518518508, -0.04830439814814804, -0.0580381944444443],
        [-0.059965277777777735, -0.048304398148148055, -0.0006307870370369922],
        [-0.05996527777777778, -0.13441550925925919, -0.08674189814814813],
    ],
    "tet10": [
        [-0.010263984912795952, -0.02076099621139219, -0.01733848846894687],
        [-0.009595587270940328, -0.02979818510251222, -0.026828798615099552],
        [-0.015025680618288937, -0.020541633591650295, -0.022283434013792455],
        [-0.023228559593980166, -0.033764556636115745, -0.017244181604247538],
        [-0.010022257942305492, -0.000628359878811921, 0.0029724178585690333],
        [-0.01720791336233211, -0.01495959816769056, -0.01913916981174369],
        [-0.007018751633825692, -0.02144136041014351, -0.012738009160885369],
        [-0.005075871335503558, -0.015046267664251461, -0.017645514447438546],
        [8.489618578938485e-06, -0.014079720617448103, -0.012203487707522706],
        [-0.015139071779793935, -0.015104687234642755, -0.006197608703941475],
    ],
}


@pytest.mark.parametrize("name", list(_ELEMENTS))
def test_opt_in_replaces_true_with_the_same_values(name):
    coords, dim = _ELEMENTS[name]
    conn = [np.arange(1, len(coords) + 1)]
    with pytest.raises(ValueError, match="rigid_body"):
        _nodal(coords, conn, dim, derive_rotational=True)
    got = _nodal(coords, conn, dim, derive_rotational="rigid_body")
    np.testing.assert_allclose(got[:, 3:], _BEFORE[name], rtol=0, atol=1e-14)


def test_volume_verb_opt_in(g):
    """One 2 x 1 x 0.5 brick, off the origin.  Each corner carries M/8 and
    ``M/8 [(b² + h²)/12 − (b² + h²)/4]`` about x (cyclic)."""
    a, b, h, rho = 2.0, 1.0, 0.5, 3.0
    g.model.geometry.add_box(7.0, -4.0, 2.0, a, b, h, label="Block")
    g.mesh.structured.set_transfinite_box("Block", n=2)
    defn = g.masses.volume(
        "Block", density=rho, reduction="consistent",
        derive_rotational="rigid_body",
    )
    assert defn.derive_rotational == "rigid_body"
    g.mesh.generation.generate(dim=3)
    fem = g.mesh.queries.get_fem_data(dim=3)

    got = np.array([m.mass for m in fem.nodes.masses])
    share = rho * a * b * h / 8
    inertia = -share / 6 * np.array(
        [b * b + h * h, a * a + h * h, a * a + b * b])
    np.testing.assert_allclose(
        got, np.tile([share, share, share, *inertia], (8, 1)), rtol=1e-12)


def _rotation(axis, degrees):
    """Rotation matrix about global x (0), y (1) or z (2)."""
    a = np.radians(degrees)
    i, j = (axis + 1) % 3, (axis + 2) % 3
    R = np.eye(3)
    R[i, i] = R[j, j] = np.cos(a)
    R[j, i], R[i, j] = np.sin(a), -np.sin(a)
    return R


def _box_inertia(M, sides, R):
    """``(exact, opted in)`` inertia tensors of a box or plate turned by
    *R*, about its centre, for one element.

    Its corners are at half the sides, so plain lumping gives second
    moments ``M a²/4`` where the exact ones are ``M a²/12``.  The opt-in
    corrects the diagonal of the tensor and leaves the products three
    times too large.
    """
    s2 = np.asarray(sides, dtype=float) ** 2
    exact = R @ np.diag(M / 12 * (s2.sum() - s2)) @ R.T
    opted = 3 * exact
    np.fill_diagonal(opted, np.diag(exact))
    return exact, opted


def _inertia_tensor(nodal, coords):
    """Assembled inertia tensor about the origin."""
    r2 = (coords ** 2).sum(axis=1)
    m = nodal[:, 0]
    return (np.diag((m * r2).sum() + nodal[:, 3:].sum(axis=0))
            - np.einsum("n,ni,nj->ij", m, coords, coords))


_BLOCK = (3.0, 1.2, 0.8)


@pytest.mark.parametrize("sides, axis, degrees, positive", [
    (_BLOCK, 2, 0, True),
    (_BLOCK, 2, 30, False),
    ((2.0, 2.0, 0.0), 2, 30, True),      # square, turned in its plane
    ((2.0, 2.0, 0.0), 0, 30, True),      # square, tilted out of its plane
    ((10.0, 0.2, 0.0), 2, 45, False),
])
def test_products_of_inertia_are_not_corrected(sides, axis, degrees, positive):
    """The limit the docstrings state: with edges along the global axes the
    whole tensor is exact; inclined, only its diagonal is, and a principal
    inertia can be negative."""
    dim = 3 if sides[2] else 2
    corners = (_CUBE - 0.5) if dim == 3 else (_QUAD - [0.5, 0.5, 0])
    R = _rotation(axis, degrees)
    coords = (corners * sides) @ R.T
    nodal = _nodal(coords, [np.arange(1, len(coords) + 1)], dim)
    M = nodal[:, 0].sum()
    exact, opted = _box_inertia(M, sides, R)
    got = _inertia_tensor(nodal, coords)
    atol = 1e-12 * np.abs(exact).max()
    np.testing.assert_allclose(got, opted, rtol=0, atol=atol)
    if degrees == 0:
        np.testing.assert_allclose(got, exact, rtol=0, atol=atol)
    assert (np.linalg.eigvalsh(got)[0] > 0) == positive


def test_a_right_triangle_can_have_a_negative_principal_inertia():
    """Legs along the global axes do not help a triangle."""
    tri = np.array([[0, 0, 0], [3, 0, 0], [0, 2, 0]], dtype=float)
    tri -= tri.mean(axis=0)
    got = _inertia_tensor(_nodal(tri, [[1, 2, 3]], 2), tri)
    assert np.linalg.eigvalsh(got)[0] < -1e-3 * np.abs(got).max()


def _masked_inertia(M, sides, n, dofs):
    """Diagonal of the opted-in inertia tensor, about its centre, of an
    aligned box or plate of ``n`` elements a side, mass in *dofs* only.

    The nodal masses alone give the second moments ``M a²/12 (1 + 2/n²)``.
    The opt-in brings the full mass down to ``M a²/12``; a mask takes off
    the whole nodal moment of each direction it drops.
    """
    s2 = np.asarray(sides, dtype=float) ** 2 / 12 * M
    nodal = s2 * (1 + 2 / n**2)
    out = s2.sum() - s2
    for i in range(3):
        for a, d in ((i + 1, i + 2), (i + 2, i + 1)):
            if d % 3 + 1 not in dofs:       # m_d · x_a² turns about axis i
                out[i] -= nodal[a % 3]
    return out


@pytest.mark.parametrize("sides", [(4.0, 4.0, 0.0), _BLOCK])
@pytest.mark.parametrize("dofs", [None, [1, 2, 3], [1, 2], [3], [1]])
def test_a_dofs_mask_does_not_mask_the_correction(sides, dofs):
    """The other limit the docstrings state: the opt-in needs the mass in
    all three directions.  With one dropped, a principal inertia of these
    one-element parts is negative."""
    dim = 3 if sides[2] else 2
    corners = (_CUBE - 0.5) if dim == 3 else (_QUAD - [0.5, 0.5, 0])
    coords = corners * sides
    nodal = _nodal(coords, [np.arange(1, len(coords) + 1)], dim, dofs=dofs)
    M = nodal[:, :3].max(axis=1).sum()
    m, x2 = nodal[:, :3], coords ** 2
    got = np.array([
        (m[:, (i + 1) % 3] * x2[:, (i + 2) % 3]
         + m[:, (i + 2) % 3] * x2[:, (i + 1) % 3] + nodal[:, 3 + i]).sum()
        for i in range(3)])
    exact = _masked_inertia(M, sides, 1, (1, 2, 3))
    np.testing.assert_allclose(
        got, _masked_inertia(M, sides, 1, dofs or (1, 2, 3)),
        rtol=0, atol=1e-12 * exact.max())
    if dofs in (None, [1, 2, 3]):
        np.testing.assert_allclose(got, exact, rtol=1e-12)
    else:
        assert got.min() < 0


def _tied_eigenvalues(ops, nodes, masses, centre, k, kr, rotary, quads=()):
    """The six eigenvalues of *nodes* tied by ``rigidLink beam`` to a hub at
    *centre* on six springs; *rotary* scales the nodal inertias."""
    hub = max(nodes) + 1
    ops.wipe()
    try:
        ops.model("basic", "-ndm", 3, "-ndf", 6)
        for t, x in nodes.items():
            ops.node(t, *map(float, x))
        for t in (hub, hub + 1):
            ops.node(t, *map(float, centre))
        ops.fix(hub + 1, 1, 1, 1, 1, 1, 1)
        ops.section("ElasticMembranePlateSection", 1, 30e9, 0.2, 0.2, 0.0)
        for e, c in enumerate(quads, start=1):
            ops.element("ShellMITC4", e, *c, 1)
        for dof in range(1, 7):
            ops.uniaxialMaterial("Elastic", dof, k if dof < 4 else kr)
        ops.element("zeroLength", len(quads) + 1, hub + 1, hub,
                    "-mat", *range(1, 7), "-dir", *range(1, 7))
        for t, m in masses.items():
            ops.rigidLink("beam", hub, t)
            ops.mass(t, *map(float, m[:3]), *map(float, rotary * m[3:]))
        ops.constraints("Transformation")
        ops.numberer("RCM")
        ops.system("UmfPack")
        ops.algorithm("Linear")
        ops.integrator("LoadControl", 0.0)
        ops.analysis("Static")
        return np.sort(ops.eigen("-fullGenLapack", 6))
    finally:
        ops.wipe()


@pytest.mark.live
@pytest.mark.parametrize("degrees", [0, 30])
def test_inclined_block_keeps_a_false_mode(g, degrees):
    """One hex, 3 x 1.2 x 0.8, tied to its centre and turned in plan.

    At 0 degrees the opt-in gives the closed-form modes.  At 30 degrees the
    products of inertia are three times too large and one eigenvalue is
    negative, although every node is tied.  With the option off, all of
    them are positive and none is above the exact one.
    """
    ops = pytest.importorskip("openseespy.opensees")
    rho, k, kr = 2400.0, 4.0e6, 2.0e7
    a, b, h = _BLOCK
    g.model.geometry.add_box(-a / 2, -b / 2, -h / 2, a, b, h, label="Block")
    if degrees:
        g.model.transforms.rotate(
            "Block", np.radians(degrees), az=1.0, dim=3)
    g.mesh.structured.set_transfinite_box("Block", n=2)
    g.masses.volume("Block", density=rho, reduction="consistent",
                    derive_rotational="rigid_body")
    g.mesh.generation.generate(dim=3)
    fem = g.mesh.queries.get_fem_data(dim=3)
    nodes = {int(t): x for t, x in zip(fem.nodes.ids, fem.nodes.coords)}
    assert len(nodes) == 8
    masses = {int(m.node_id): np.array(m.mass) for m in fem.nodes.masses}

    M = rho * a * b * h
    tensors = _box_inertia(M, _BLOCK, _rotation(2, degrees))
    exact, expected = (
        np.sort([k / M] * 3 + list(kr / np.linalg.eigvalsh(J)))
        for J in tensors)

    def eigenvalues(rotary):
        return _tied_eigenvalues(
            ops, nodes, masses, np.zeros(3), k, kr, rotary)

    opted = eigenvalues(1.0)
    np.testing.assert_allclose(opted, expected, rtol=1e-6)
    if degrees:
        assert opted[0] < 0 < exact[0]
    else:
        np.testing.assert_allclose(opted, exact, rtol=1e-6)
    plain = eigenvalues(0.0)
    assert (plain > 0).all() and (plain <= exact * (1 + 1e-6)).all()


def _tied_plate(g, L, n, rho, centre, **mass_kw):
    """``(nodes, quads, masses)`` of an opted-in square plate."""
    plate = g.model.geometry.add_rectangle(
        centre[0] - L / 2, centre[1] - L / 2, centre[2], L, L)
    g.physical.add_surface(plate, name="Plate")
    g.mesh.structured.set_transfinite("Plate", n=n + 1, dim=2)
    opted = g.masses.surface(
        "Plate", areal_density=rho, reduction="consistent",
        derive_rotational="rigid_body", **mass_kw,
    )
    assert opted.derive_rotational == "rigid_body"
    g.mesh.generation.generate(dim=2)
    fem = g.mesh.queries.get_fem_data(dim=2)
    nodes = {int(t): x for t, x in zip(fem.nodes.ids, fem.nodes.coords)}
    quads = [[int(t) for t in c] for grp in fem.elements
             for c in grp.connectivity]
    assert (len(nodes), len(quads)) == ((n + 1) ** 2, n * n)
    masses = {int(m.node_id): np.array(m.mass) for m in fem.nodes.masses}
    return nodes, quads, masses


@pytest.mark.live
@pytest.mark.parametrize("dofs, negative", [
    ([1, 2, 3], 0), ([1, 2], 2), ([3], 1),
])
def test_masked_plate_keeps_false_modes(g, dofs, negative):
    """The plate of the next test with a ``dofs=`` mask: aligned and fully
    tied, but plan mass alone leaves both rockings with a negative
    eigenvalue, and vertical mass alone leaves the torsion with one."""
    ops = pytest.importorskip("openseespy.opensees")
    L, n, rho, k, kr = 4.0, 8, 480.0, 4.0e6, 2.0e7
    centre = np.array([12.0, -3.0, 5.0])
    nodes, quads, masses = _tied_plate(g, L, n, rho, centre, dofs=dofs)
    M = rho * L * L
    expected = np.sort(
        [k / M] * len(dofs)
        + list(kr / _masked_inertia(M, (L, L, 0.0), n, dofs)))
    got = _tied_eigenvalues(ops, nodes, masses, centre, k, kr, 1.0, quads)
    # A direction without mass gives an infinite eigenvalue.
    got = got[np.abs(got) < 1e12]
    np.testing.assert_allclose(got, expected, rtol=1e-6)
    assert (got < 0).sum() == negative


@pytest.mark.live
def test_rigid_plate_frequencies_match_the_closed_form(g):
    """A 4 x 4 plate of 8 x 8 shells, every node tied to its centre by
    ``rigidLink beam``, on six springs.  As one rigid body its modes are
    three translations ``sqrt(k/M)``, two rockings ``sqrt(kr/(M L²/12))``
    and one torsion ``sqrt(kr/(M L²/6))``.

    Plain lumping overestimates both inertias by the factor ``1 + 2/n²``,
    3.1 % here, so with the option off the rotations are 1.5 % low.
    """
    ops = pytest.importorskip("openseespy.opensees")
    L, n, rho, k, kr = 4.0, 8, 480.0, 4.0e6, 2.0e7
    centre = np.array([12.0, -3.0, 5.0])
    nodes, quads, masses = _tied_plate(g, L, n, rho, centre)

    def frequencies(rotary):
        return np.sqrt(_tied_eigenvalues(
            ops, nodes, masses, centre, k, kr, rotary, quads))

    M = rho * L * L
    shift, torsion, rocking = (
        np.sqrt(k / M), np.sqrt(kr / (M * L * L / 6)),
        np.sqrt(kr / (M * L * L / 12)))
    exact = np.array([shift] * 3 + [torsion] + [rocking] * 2)
    rtol = 1e-6
    np.testing.assert_allclose(frequencies(1.0), exact, rtol=rtol)

    plain = frequencies(0.0) / exact
    np.testing.assert_allclose(plain[:3], 1.0, rtol=rtol)
    np.testing.assert_allclose(
        plain[3:], (1 + 2 / n**2) ** -0.5, rtol=rtol)
    assert (1 - plain[3:] > 1000 * rtol).all()


if __name__ == "__main__":
    unittest.main()
