"""``derive_rotational`` on ``g.masses.surface`` / ``volume`` is removed (#3491).

The option gave negative nodal rotary inertias, and with them wrong modes.
Three things are held here:

* any value but ``False`` is refused, and the message names the replacement;
* without the option the masses are the ones of bac3dde881ad, before the
  removal;
* the replacement for a rigid part, one point mass at its centre of mass,
  gives the closed-form modes on stock OpenSees.
"""
from __future__ import annotations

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
# The replacement: a point mass at the centre of mass of a rigid part
# ---------------------------------------------------------------------------

_CENTRE = (12.0, -3.0, 5.0)
_K, _KR = 4.0e6, 2.0e7      # N/m and N m/rad, springs from the hub to ground


def _hub(g, mass, inertia):
    """The part's own node at its centre of mass, and a ground node."""
    g.model.geometry.add_point(*_CENTRE, label="Hub")
    g.masses.point("Hub", mass=mass, rotational=inertia)
    return g.decouple_node(coords=_CENTRE, label="Ground")


def _on_springs(fem, ground):
    """The bridge of *fem*, its hub on six uncoupled springs."""
    ops = apeSees(fem)
    ops.model(ndm=3, ndf=6)
    shift = ops.uniaxialMaterial.ElasticMaterial(E=_K)
    turn = ops.uniaxialMaterial.ElasticMaterial(E=_KR)
    ops.element.ZeroLength(nodes=("Ground", "Hub"), mat_dirs=tuple(
        ZeroLengthMatDir(material=shift if dof < 4 else turn, dof=dof)
        for dof in range(1, 7)))
    ops.fix(nodes=[ground.tag], dofs=(1, 1, 1, 1, 1, 1))
    ops.mass_from_model()
    ops.constraints.Transformation()
    return ops


def _assert_rigid_modes(ops, mass, inertia):
    """Three translations ``sqrt(k/M)`` and three rotations ``sqrt(kr/I)``."""
    exact = np.sqrt([_K / mass] * 3 + [_KR / i for i in inertia])
    got = ops.eigen(6, solver="-fullGenLapack").omega
    np.testing.assert_allclose(np.sort(got), np.sort(exact), rtol=1e-6)


@pytest.mark.live
def test_rigid_slab_recipe(g):
    """A 4 x 4 slab of 8 x 8 shells: 22.8 rad/s three times, torsion at
    31.2 and rocking at 44.2 twice."""
    pytest.importorskip("openseespy.opensees")
    side, mass = 4.0, 480.0 * 16
    inertia = (mass * side**2 / 12, mass * side**2 / 12, mass * side**2 / 6)
    x, y, z = _CENTRE
    g.model.geometry.add_rectangle(
        x - side / 2, y - side / 2, z, side, side, label="Slab")
    g.physical.add_surface(["Slab"], name="Slab")
    g.mesh.structured.set_transfinite("Slab", n=9, dim=2)
    ground = _hub(g, mass, inertia)
    g.constraints.rigid_body("Hub", "Slab")
    g.mesh.generation.generate(dim=2)
    fem = g.mesh.queries.get_fem_data(dim=2)

    ops = _on_springs(fem, ground)
    section = ops.section.ElasticMembranePlateSection(E=30e9, nu=0.2, h=0.2)
    ops.element.ShellMITC4(pg="Slab", section=section)
    _assert_rigid_modes(ops, mass, inertia)


@pytest.mark.live
def test_rigid_block_recipe(g):
    """A 3 x 1.2 x 0.8 block of solid elements, whose nodes have three DOFs:
    all its faces are tied, and three different inertias tell the axes apart."""
    pytest.importorskip("openseespy.opensees")
    a, b, h = 3.0, 1.2, 0.8
    mass = 1000.0 * a * b * h
    inertia = tuple(
        mass / 12 * s for s in (b * b + h * h, a * a + h * h, a * a + b * b))
    x, y, z = _CENTRE
    g.model.geometry.add_box(
        x - a / 2, y - b / 2, z - h / 2, a, b, h, label="Block")
    g.physical.add_volume(["Block"], name="Block")
    g.physical.add_surface(
        g.model.queries.boundary("Block", oriented=False), name="Faces")
    g.mesh.structured.set_transfinite_box("Block", n=3)
    ground = _hub(g, mass, inertia)
    g.constraints.node_to_surface("Hub", "Faces")
    g.mesh.generation.generate(dim=3)
    fem = g.mesh.queries.get_fem_data(dim=3)

    ops = _on_springs(fem, ground)
    material = ops.nDMaterial.ElasticIsotropic(E=30e9, nu=0.2)
    ops.element.stdBrick(pg="Block", material=material)
    _assert_rigid_modes(ops, mass, inertia)
