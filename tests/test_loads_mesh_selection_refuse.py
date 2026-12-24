"""A distributed load on a mesh selection refuses by name.

Line, surface and body loads do not read selections, whether node sets or
element sets, and one resolved to zero records without a word.  A selection
also shadows a physical group, label or part of the same name, so the zero
could reach a load that named a perfectly good target.  Point loads need only
nodes and still work.
"""
from __future__ import annotations

import re

import gmsh
import numpy as np
import pytest

EDGE, FACE, BODY = "Edge", "Top", "Body"


@pytest.fixture
def cube(g):
    """Meshed unit cube: PGs Edge / Top / Body, selections Sel1 / Sel2 / Sel3."""
    g.model.geometry.add_box(0, 0, 0, 1, 1, 1, label="cube")
    g.physical.add_volume("cube", name=BODY)
    top = [t for d, t in gmsh.model.getEntities(2)
           if abs(gmsh.model.occ.getCenterOfMass(d, t)[2] - 1) < 1e-6]
    g.physical.add_surface(top, name=FACE)
    edge = [t for d, t in gmsh.model.getEntities(1)
            if np.allclose(gmsh.model.occ.getCenterOfMass(d, t), (0.5, 0, 1))]
    g.physical.add_curve(edge, name=EDGE)
    g.mesh.sizing.set_global_size(0.5)
    g.mesh.generation.generate(dim=3)
    for dim, name in ((1, EDGE), (2, FACE), (3, BODY)):
        g.mesh_selection.from_physical(dim, name, ms_name=f"Sel{dim}")
    return g


DISTRIBUTED = {
    "line": lambda L, t, **k: L.line(t, magnitude=1.0, **k),
    "line-varying": lambda L, t, **k: L.line(
        t, magnitude=lambda p: 1.0 + p[0], **k),
    "line-normal": lambda L, t, **k: L.line(
        t, magnitude=1.0, normal=True, away_from=(0.5, 0.5, 1.0), **k),
    "pressure": lambda L, t, **k: L.surface.pressure(t, magnitude=1.0, **k),
    "traction": lambda L, t, **k: L.surface.traction(t, (0, 0, -1.0), **k),
    "shear": lambda L, t, **k: L.surface.shear(t, (1.0, 0, 0), **k),
    "gravity": lambda L, t, **k: L.gravity(t, density=1.0, **k),
    "volume": lambda L, t, **k: L.volume(t, force_per_volume=(0, 0, -1.0), **k),
}
NODAL = [{"reduction": "tributary"}, {"reduction": "consistent"}]
ELEMENT = [{"target_form": "element"}]
CASES = [
    (verb, "Sel1" if verb.startswith("line") else
     "Sel2" if verb in ("pressure", "traction", "shear") else "Sel3", kw)
    for verb in DISTRIBUTED
    for kw in NODAL + ([] if verb in ("line-normal", "shear") else ELEMENT)
]


@pytest.mark.parametrize(
    "verb,sel,kw", CASES,
    ids=[f"{v}-{next(iter(k.values()))}" for v, _, k in CASES])
def test_distributed_load_refuses_the_selection(cube, verb, sel, kw):
    with cube.loads.case("c"):
        DISTRIBUTED[verb](cube.loads, sel, **kw)
    with pytest.raises(ValueError, match=f"'{sel}' is a mesh selection"):
        cube.mesh.queries.get_fem_data(dim=3)


@pytest.mark.parametrize("dim,verb", [
    (1, "line"), (2, "pressure"), (3, "gravity"), (3, "volume")])
def test_an_element_set_refuses_and_is_not_called_a_node_set(cube, dim, verb):
    """Element sets store connectivity, so the reason must cover them too."""
    ms = cube.mesh_selection
    ms.select(level="element", dim=dim).in_box(
        (-1, -1, -1), (2, 2, 2)).save_as("Elems")
    stored = ms.get_elements(dim, ms.get_tag(dim, "Elems"))
    assert stored["connectivity"].shape[0] == len(stored["element_ids"]) > 0
    with cube.loads.case("c"):
        DISTRIBUTED[verb](cube.loads, "Elems")
    with pytest.raises(ValueError, match="'Elems' is a mesh selection") as exc:
        cube.mesh.queries.get_fem_data(dim=3)
    assert "neither node sets nor element sets" in str(exc.value)
    assert "no element connectivity" not in str(exc.value)


def _gravity_total(g, **target):
    g.loads.load_defs.clear()
    with g.loads.case("c"):
        g.loads.gravity(**target, density=1.0, g=(0, 0, -10.0))
    fem = g.mesh.queries.get_fem_data(dim=3)
    return np.sum([r.force_xyz for r in fem.nodes.loads], axis=0)


def test_a_selection_shadowing_a_label_refuses_and_label_cures_it(cube):
    cube.mesh_selection.from_physical(3, BODY, ms_name="cube")
    with pytest.raises(ValueError, match="a label with label='cube'"):
        _gravity_total(cube, target="cube")
    np.testing.assert_allclose(
        _gravity_total(cube, label="cube"), (0, 0, -10.0), atol=1e-9)


def test_a_selection_shadowing_a_part_refuses_and_a_rename_cures_it(g):
    """pg= and label= never look at parts, so the message must not offer them."""
    with g.parts.part("blk"):
        g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
    g.mesh.sizing.set_global_size(0.5)
    g.mesh.generation.generate(dim=3)
    ms = g.mesh_selection
    ms.select(level="element", dim=3).save_as("blk")
    tag = ms.get_tag(3, "blk")
    cure = f"for a part, rename the selection with g.mesh_selection.set_name(3, {tag}, "
    with pytest.raises(ValueError, match=re.escape(cure)):
        _gravity_total(g, target="blk")
    for keyword in ("pg", "label"):
        with pytest.raises(KeyError, match="'blk' not found"):
            _gravity_total(g, **{keyword: "blk"})
    ms.set_name(3, tag, "blk_sel")
    np.testing.assert_allclose(
        _gravity_total(g, target="blk"), (0, 0, -10.0), atol=1e-9)


def test_a_selection_shadowing_a_group_refuses_and_pg_cures_it(cube):
    cube.mesh_selection.from_physical(3, BODY)  # named 'Body' by default
    with cube.loads.case("c"):
        cube.loads.gravity(BODY, density=1.0)
    with pytest.raises(ValueError, match="a physical group with pg='Body'"):
        cube.mesh.queries.get_fem_data(dim=3)
    cube.loads.load_defs.clear()
    with cube.loads.case("c"):
        cube.loads.gravity(pg=BODY, density=1.0, g=(0, 0, -10.0))
    fem = cube.mesh.queries.get_fem_data(dim=3)
    total = np.sum([r.force_xyz for r in fem.nodes.loads], axis=0)
    np.testing.assert_allclose(total, (0, 0, -10.0), atol=1e-9)


def test_face_normal_forms_refuse_too(cube):
    """Already an error, but one that blamed missing face elements."""
    with cube.loads.case("c"):
        cube.loads.surface.force_resultant_center_mass(
            "Sel2", magnitude=1.0, normal=True)
    with pytest.raises(ValueError, match="'Sel2' is a mesh selection"):
        cube.mesh.queries.get_fem_data(dim=3)
    cube.loads.load_defs.clear()
    with cube.displacements.case("d"):
        cube.displacements.surface("Sel2", magnitude=1.0, normal=True)
    with pytest.raises(ValueError, match="'Sel2' is a mesh selection"):
        cube.mesh.queries.get_fem_data(dim=3)


def test_node_only_loads_still_take_a_selection(cube):
    (n_face,) = [len(s["node_ids"]) for s in cube.mesh_selection._sets.values()
                 if s["name"] == "Sel2"]
    with cube.loads.case("p"):
        cube.loads.point.force("Sel2", (0, 0, -1.0))
    with cube.loads.case("f"):
        cube.loads.surface.force_resultant_center_mass(
            "Sel2", force=(0, 0, -6.0))
    fem = cube.mesh.queries.get_fem_data(dim=3)
    by = {p: np.sum([r.force_xyz for r in fem.nodes.loads if r.pattern == p],
                    axis=0) for p in ("p", "f")}
    np.testing.assert_allclose(by["p"], (0, 0, -float(n_face)), atol=1e-9)
    np.testing.assert_allclose(by["f"], (0, 0, -6.0), atol=1e-9)
