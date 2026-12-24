"""``derive_rotational`` on ``g.masses.surface`` / ``volume`` is removed (#3491).

The option gave negative nodal rotary inertias, and with them wrong modes.
Three things are held here:

* any value but ``False`` is refused, and the message names the replacement;
* without the option the masses are the ones of bac3dde881ad, before the
  removal;
* the replacements give the closed-form modes of a rigid part on stock
  OpenSees: one point mass at the centre of mass of a part whose nodes have
  six DOFs, and plain distributed mass on solids.
"""
from __future__ import annotations

from itertools import product

import numpy as np
import pytest

from apeGmsh._kernel.defs.masses import SurfaceMassDef, VolumeMassDef
from apeGmsh._kernel.resolvers._mass_resolver import MassResolver
from apeGmsh.opensees import apeSees
from apeGmsh.opensees.element.zero_length import ZeroLengthMatDir

_DENSITY = {"surface": "areal_density", "volume": "density"}


@pytest.mark.parametrize("value", [True, "rigid_body", 1, np.True_, None])
@pytest.mark.parametrize("verb", list(_DENSITY))
def test_any_value_but_false_is_refused(g, verb, value):
    with pytest.raises(ValueError, match="this option is removed") as exc:
        getattr(g.masses, verb)(
            "Part", **{_DENSITY[verb]: 1.0}, reduction="consistent",
            derive_rotational=value)
    assert repr(value) in str(exc.value)
    assert "g.masses.point(" in str(exc.value)
    assert "rotational=)" in str(exc.value)
    assert "six DOFs (shells, not solids)" in str(exc.value)
    assert g.masses.mass_defs == []


@pytest.mark.parametrize("dofs", [None, [1, 2]])
@pytest.mark.parametrize("verb", list(_DENSITY))
def test_false_declares_what_the_default_declares(g, verb, dofs):
    g.model.geometry.add_box(0, 0, 0, 1, 1, 1, label="Part")
    declare = getattr(g.masses, verb)
    kw = {_DENSITY[verb]: 1.0, "reduction": "consistent", "dofs": dofs}
    target = [(2, 1)] if verb == "surface" else "Part"
    assert declare(target, derive_rotational=False, **kw) == declare(target, **kw)


# One distorted element per type, and its nodal masses at unit density on
# bac3dde881ad.
_QUAD = [[0, 0, 0], [2, 0, 0], [1.5, 1, 0], [0.2, 1, 0]]
_ELEMENTS = {
    "tri3": ([[0, 0, 0], [3, 0, 0], [1, 2, 0]], 2, [1.0] * 3),
    "quad4": (_QUAD, 2, [0.4125] * 4),
    "tet4": ([[0, 0, 0], [3, 0, 0], [0, 2, 0], [0.5, 0.2, 1]], 3, [0.25] * 4),
    "hex8": ([[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0], [0.2, 0.3, 1],
              [1.2, 0.3, 1], [1.2, 1.3, 1], [0.2, 1.3, 1]], 3, [7 / 24] * 8),
}


@pytest.mark.parametrize("dofs", [None, [1, 3]])
@pytest.mark.parametrize("name", list(_ELEMENTS))
def test_masses_are_the_ones_before_the_removal(name, dofs):
    coords, dim, before = _ELEMENTS[name]
    tags = np.arange(1, len(coords) + 1)
    resolver = MassResolver(tags, np.array(coords, dtype=float))
    if dim == 2:
        records = resolver.resolve_surface_consistent(
            SurfaceMassDef(target="b", areal_density=1.0, dofs=dofs),
            [tags.tolist()])
    else:
        records = resolver.resolve_volume_consistent(
            VolumeMassDef(target="b", density=1.0, dofs=dofs), [tags])
    assert [r.node_id for r in records] == tags.tolist()
    got = np.array([r.mass for r in records])
    carried = [d - 1 for d in dofs or (1, 2, 3)]
    expected = np.zeros((len(tags), 6))
    expected[:, carried] = np.reshape(before, (-1, 1))
    np.testing.assert_allclose(got, expected, rtol=1e-13, atol=0)


@pytest.mark.parametrize("kw", [{}, {"derive_rotational": False}])
@pytest.mark.parametrize("dofs", [None, [1, 3]])
def test_second_order_surface_keeps_its_corner_masses(g, dofs, kw):
    """One 3 x 1.2 quad9 through the verb: a quarter of the mass on each
    corner, none on the other nodes, as on bac3dde881ad."""
    g.model.geometry.add_rectangle(0, 0, 0, 3.0, 1.2, label="Part")
    g.mesh.structured.set_transfinite("Part", n=2, dim=2)
    g.mesh.structured.set_recombine("Part")
    g.masses.surface(
        "Part", areal_density=1.0, reduction="consistent", dofs=dofs, **kw)
    g.mesh.generation.generate(dim=2)
    g.mesh.generation.set_order(2)
    fem = g.mesh.queries.get_fem_data(dim=2)
    assert len(fem.nodes.ids) == 9
    share = [0.9 * (d in (dofs or (1, 2, 3))) for d in (1, 2, 3)] + [0.0] * 3
    got = [m.mass for m in fem.nodes.masses]
    np.testing.assert_allclose(got, [share] * 4, rtol=1e-13, atol=0)


# ---------------------------------------------------------------------------
# The replacements, on a rigid part carried by springs at its own corners
# ---------------------------------------------------------------------------

_CENTRE = np.array((12.0, -3.0, 5.0))
_K = np.array((3.0e6, 5.0e6, 7.0e6))    # N/m, x, y and z spring at each corner


def _grounds(g, sides):
    """One ground node on each corner: four for a slab, eight for a block."""
    signs = np.array(list(product((-1, 1), repeat=3)))
    corners = np.unique(_CENTRE + signs * np.array(sides) / 2, axis=0)
    return [g.decouple_node(coords=tuple(c), label=f"Ground{i}")
            for i, c in enumerate(corners)]


def _hang(ops, fem, part, grounds, ndf):
    """Springs from the corner nodes of *part*, not from its hub, so that a
    hub that is loose from the part has nothing to hold it."""
    springs = [ops.uniaxialMaterial.ElasticMaterial(E=k) for k in _K]
    for ground in grounds:
        node, = fem.nodes.select(part).nearest_to(ground.coords, count=1).ids
        ops.ndf(ground, ndf=ndf)
        ops.element.ZeroLength(nodes=(ground.tag, int(node)), mat_dirs=tuple(
            ZeroLengthMatDir(material=m, dof=i) for i, m in enumerate(springs, 1)))
        ops.fix(nodes=[ground.tag], dofs=(1,) * ndf)


def _inertia(mass, sides):
    a, b, h = np.square(sides)
    return mass / 12 * np.array((b + h, a + h, a + b))


def _assert_rigid_modes(ops, mass, inertia, sides, corners, rtol):
    """The corners are symmetric about the centre of mass, so the six modes
    do not couple: ``sum(k) / M``, and ``sum(k_y z**2 + k_z y**2) / Ixx``
    with its two companions."""
    x2, y2, z2 = np.square(sides) / 4
    kx, ky, kz = _K
    turn = np.array((ky * z2 + kz * y2, kx * z2 + kz * x2, kx * y2 + ky * x2))
    exact = np.sqrt(corners * np.concatenate((_K / mass, turn / inertia)))
    got = ops.eigen(6, solver="-fullGenLapack").omega
    np.testing.assert_allclose(np.sort(got), np.sort(exact), rtol=rtol)


@pytest.mark.live
def test_rigid_slab_recipe(g):
    """All the mass on the hub, all the springs on the slab: only the tie
    joins them. The three inertias differ, and no permutation of them gives
    the same frequencies."""
    pytest.importorskip("openseespy.opensees")
    sides, mass = (4.0, 3.0, 0.0), 8000.0
    inertia = _inertia(mass, sides)
    g.model.geometry.add_rectangle(
        *(_CENTRE - np.array(sides) / 2), *sides[:2], label="Slab")
    g.physical.add_surface(["Slab"], name="Slab")
    g.mesh.structured.set_transfinite("Slab", n=5, dim=2)
    g.model.geometry.add_point(*_CENTRE, label="Hub")
    g.constraints.rigid_body("Hub", "Slab")
    g.masses.point("Hub", mass=mass, rotational=tuple(inertia))
    grounds = _grounds(g, sides)
    g.mesh.generation.generate(dim=2)
    fem = g.mesh.queries.get_fem_data(dim=2)

    ops = apeSees(fem)
    ops.model(ndm=3, ndf=6)
    section = ops.section.ElasticMembranePlateSection(E=30e9, nu=0.2, h=0.2)
    ops.element.ShellMITC4(pg="Slab", section=section)
    _hang(ops, fem, "Slab", grounds, ndf=6)
    ops.mass_from_model()
    _assert_rigid_modes(ops, mass, inertia, sides, corners=4, rtol=1e-6)


@pytest.mark.live
@pytest.mark.parametrize("n", [2, 4])
def test_rigid_solid_takes_plain_mass(g, n):
    """Solids have no hub: their mass stays distributed. A line of n equal
    lumped elements has ``1 + 2/n**2`` times the exact ``L**2 / 12``, and so
    does each inertia of a block with n elements along every side."""
    pytest.importorskip("openseespy.opensees")
    sides, density = (3.0, 1.2, 0.8), 2500.0
    mass = density * np.prod(sides)
    g.model.geometry.add_box(
        *(_CENTRE - np.array(sides) / 2), *sides, label="Block")
    g.physical.add_volume(["Block"], name="Block")
    g.mesh.structured.set_transfinite_box("Block", n=n + 1)
    g.masses.volume("Block", density=density)
    grounds = _grounds(g, sides)
    g.mesh.generation.generate(dim=3)
    fem = g.mesh.queries.get_fem_data(dim=3)

    ops = apeSees(fem)
    ops.model(ndm=3, ndf=3)
    material = ops.nDMaterial.ElasticIsotropic(E=30e13, nu=0.2)
    ops.element.stdBrick(pg="Block", material=material)
    _hang(ops, fem, "Block", grounds, ndf=3)
    ops.mass_from_model()
    lumped = _inertia(mass, sides) * (1 + 2 / n**2)
    _assert_rigid_modes(ops, mass, lumped, sides, corners=8, rtol=1e-4)
