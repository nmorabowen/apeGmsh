"""
``g.mesh.adapt.check_straight_order2`` — straight tet10 or a refusal
(ADR 0136 D1, Amendment 1 R5; slice A136-S2).

Oracle: every mid-edge node of every tet10 (tri6 in 2-D) is compared
with the midpoint of its edge, computed here from gmsh's nodes, to
``1e-12`` of the edge length (a relative gate, not a coincidence
tolerance).  A curved request raises: ``Mesh.HighOrderOptimize != 0``,
and mid-edge nodes snapped onto a curved boundary.
"""
from __future__ import annotations

from contextlib import contextmanager
from itertools import combinations

import gmsh
import numpy as np
import pytest

from apeGmsh import apeGmsh
from apeGmsh.core._compose_errors import ChainPhaseError
from apeGmsh.mesh._mesh_adapt import MeshAdaptError

#: gmsh's tet10 and tri6 mid-edge nodes, by the corner pair they split.
_TET10_EDGES = {4: (0, 1), 5: (1, 2), 6: (0, 2), 7: (0, 3), 8: (2, 3), 9: (1, 3)}
_TRI6_EDGES = {3: (0, 1), 4: (1, 2), 5: (0, 2)}


#: gmsh defaults of every option these tests set.  gmsh options are
#: process-wide and outlive a session whenever another holder keeps gmsh
#: initialized, so each session pins them on entry and restores the
#: values it found on exit (no leak in, none out).
_PINNED = {
    "General.NumThreads": 1.0, "Mesh.RandomSeed": 1.0,
    "Mesh.Algorithm": 6.0, "Mesh.Algorithm3D": 1.0, "Mesh.Optimize": 1.0,
    "Mesh.MeshSizeMax": 1e22, "Mesh.MeshSizeMin": 0.0,
    "Mesh.HighOrderOptimize": 0.0, "Mesh.SecondOrderLinear": 0.0,
    "Mesh.SecondOrderIncomplete": 0.0, "Mesh.MeshSizeExtendFromBoundary": 1.0,
    "Mesh.MeshSizeFromPoints": 1.0, "Mesh.MeshSizeFromCurvature": 0.0,
}


@contextmanager
def _session(name: str):
    g = apeGmsh(model_name=name, verbose=False)
    g.begin()
    found = {k: gmsh.option.getNumber(k) for k in _PINNED}
    for k, v in _PINNED.items():
        gmsh.option.setNumber(k, v)
    try:
        yield g
    finally:
        for k, v in found.items():
            gmsh.option.setNumber(k, v)
        g.end()


def _box_plate() -> None:
    gmsh.model.occ.addBox(0, 0, 0, 1, 1, 1)
    gmsh.model.occ.addRectangle(0.2, 0.2, 0.5, 0.6, 0.6)
    gmsh.model.occ.fragment([(3, 1)], [(2, 7)])
    gmsh.model.occ.synchronize()


def _independent_max_offset(dim: int, code: int, edges: dict) -> tuple[float, int]:
    """Max |x_mid - (x_a + x_b)/2| / |x_b - x_a| over all elements; count."""
    types, _, nodes = gmsh.model.mesh.getElements(dim)
    assert [int(t) for t in types] == [code], types
    ntags, xyz, _ = gmsh.model.mesh.getNodes()
    pos = {int(t): i for i, t in enumerate(ntags)}
    X = np.asarray(xyz).reshape(-1, 3)
    npe = max(edges) + 1
    conn = np.asarray(nodes[0], dtype=np.int64).reshape(-1, npe)
    x = X[np.vectorize(pos.get)(conn)]
    worst = 0.0
    for k, (a, b) in edges.items():
        rel = (np.linalg.norm(x[:, k] - 0.5 * (x[:, a] + x[:, b]), axis=1)
               / np.linalg.norm(x[:, b] - x[:, a], axis=1))
        worst = max(worst, float(rel.max()))
    return worst, conn.shape[0] * len(edges)


def test_edge_tables_match_gmsh_reference_elements():
    """The oracle's edge tables are gmsh's, read from the reference nodes."""
    with _session("o2_ref"):
        for code, edges in ((11, _TET10_EDGES), (9, _TRI6_EDGES)):
            _, _, _, npe, ref, nprim = gmsh.model.mesh.getElementProperties(code)
            ref = np.asarray(ref).reshape(npe, -1)
            for k, (a, b) in edges.items():
                assert np.array_equal(ref[k], 0.5 * (ref[a] + ref[b]))
            assert sorted(edges) == list(range(nprim, npe))
            assert {tuple(sorted(v)) for v in edges.values()} == set(
                combinations(range(nprim), 2))


class TestStraightTet10:
    def test_box_tet10_is_straight(self):
        """Every tet10 node at its edge midpoint to 1e-12 of the edge length."""
        with _session("o2_box") as g:
            _box_plate()
            gmsh.option.setNumber("Mesh.MeshSizeMax", 0.2)
            gmsh.option.setNumber("Mesh.SecondOrderLinear", 1)
            g.mesh.generation.generate(3)
            g.mesh.adapt.optimize_slivers()
            g.mesh.generation.set_order(2)
            worst, n_checked = _independent_max_offset(3, 11, _TET10_EDGES)
            assert worst <= 1e-12, worst
            assert g.mesh.adapt.check_straight_order2() == n_checked > 0
            assert g.mesh.adapt.check_quality() > 0

    def test_adapted_box_tet10_is_straight(self):
        """The same gate on a mesh sized by an applied SizeField."""
        with _session("o2_src") as g:
            _box_plate()
            gmsh.option.setNumber("Mesh.MeshSizeMax", 0.15)
            g.mesh.generation.generate(3)
            fem = g.mesh.queries.get_fem_data()
            sf = g.mesh.adapt.size_field(
                np.ones(len(fem.elements)), p=1.0, budget=2000, h_min=0.01,
                h_max=0.3, r_min=0.25, r_max=4.0, grade=1.5)
        with _session("o2_next") as g:
            _box_plate()
            gmsh.option.setNumber("Mesh.SecondOrderLinear", 1)
            g.mesh.adapt.apply(sf)
            g.mesh.generation.generate(3)
            g.mesh.adapt.optimize_slivers()
            g.mesh.generation.set_order(2)
            worst, n_checked = _independent_max_offset(3, 11, _TET10_EDGES)
            assert worst <= 1e-12, worst
            assert g.mesh.adapt.check_straight_order2() == n_checked

    def test_high_order_optimize_is_a_curved_request(self):
        with _session("o2_hoo") as g:
            _box_plate()
            gmsh.option.setNumber("Mesh.MeshSizeMax", 0.3)
            g.mesh.generation.generate(3)
            g.mesh.generation.set_order(2)
            gmsh.option.setNumber("Mesh.HighOrderOptimize", 2)
            with pytest.raises(MeshAdaptError, match="HighOrderOptimize = 2"):
                g.mesh.adapt.check_straight_order2()

    def test_curved_boundary_raises(self):
        """Mid-edge nodes snapped onto a sphere are off their edge midpoints."""
        with _session("o2_sphere") as g:
            gmsh.model.occ.addSphere(0, 0, 0, 1.0)
            gmsh.model.occ.synchronize()
            gmsh.option.setNumber("Mesh.MeshSizeMax", 0.4)
            gmsh.option.setNumber("Mesh.SecondOrderLinear", 0)
            g.mesh.generation.generate(3)
            g.mesh.generation.set_order(2)
            worst, _ = _independent_max_offset(3, 11, _TET10_EDGES)
            assert worst > 1e-6
            with pytest.raises(MeshAdaptError, match=r"node \d+ of element \d+ sits"):
                g.mesh.adapt.check_straight_order2()

    def test_straight_on_a_sphere_passes(self):
        """SecondOrderLinear = 1 keeps the same sphere straight."""
        with _session("o2_sphere_lin") as g:
            gmsh.model.occ.addSphere(0, 0, 0, 1.0)
            gmsh.model.occ.synchronize()
            gmsh.option.setNumber("Mesh.MeshSizeMax", 0.4)
            gmsh.option.setNumber("Mesh.SecondOrderLinear", 1)
            g.mesh.generation.generate(3)
            g.mesh.generation.set_order(2)
            assert g.mesh.adapt.check_straight_order2() > 0

    def test_linear_mesh_has_nothing_to_check(self):
        with _session("o2_linear") as g:
            _box_plate()
            gmsh.option.setNumber("Mesh.MeshSizeMax", 0.3)
            g.mesh.generation.generate(3)
            assert g.mesh.adapt.check_straight_order2() == 0

    def test_optimize_slivers_refuses_an_order2_mesh(self):
        with _session("o2_opt") as g:
            _box_plate()
            gmsh.option.setNumber("Mesh.MeshSizeMax", 0.3)
            g.mesh.generation.generate(3)
            g.mesh.generation.set_order(2)
            with pytest.raises(MeshAdaptError, match="then raise the order"):
                g.mesh.adapt.optimize_slivers()

    def test_refuses_a_session_loaded_from_h5(self, tmp_path):
        """It has no gmsh model: it must not vouch for another session's mesh."""
        path = tmp_path / "saved.h5"
        with _session("o2_saved") as g:
            _box_plate()
            g.mesh.generation.generate(3)
            g.mesh.queries.get_fem_data().to_h5(str(path))
        loaded = apeGmsh.from_h5(path)
        with _session("o2_other") as other:
            _box_plate()
            other.mesh.generation.generate(3)
            other.mesh.generation.set_order(2)
            # gmsh holds a mesh this check would accept.
            assert other.mesh.adapt.check_straight_order2() > 0
            with pytest.raises(
                    ChainPhaseError,
                    match=r"check_straight_order2\(\) requires a live gmsh"):
                loaded.mesh.adapt.check_straight_order2()


class TestStraightTri6:
    def test_square_tri6_is_straight(self):
        with _session("o2_tri6") as g:
            gmsh.model.occ.addRectangle(0, 0, 0, 1, 1)
            gmsh.model.occ.synchronize()
            gmsh.option.setNumber("Mesh.MeshSizeMax", 0.1)
            g.mesh.generation.generate(2)
            g.mesh.generation.set_order(2)
            worst, n_checked = _independent_max_offset(2, 9, _TRI6_EDGES)
            assert worst <= 1e-12
            assert g.mesh.adapt.check_straight_order2() == n_checked

    def test_disk_tri6_curved_raises(self):
        with _session("o2_disk") as g:
            gmsh.model.occ.addDisk(0, 0, 0, 1, 1)
            gmsh.model.occ.synchronize()
            gmsh.option.setNumber("Mesh.MeshSizeMax", 0.3)
            gmsh.option.setNumber("Mesh.SecondOrderLinear", 0)
            g.mesh.generation.generate(2)
            g.mesh.generation.set_order(2)
            with pytest.raises(MeshAdaptError, match="curved"):
                g.mesh.adapt.check_straight_order2()

    def test_quad8_refused(self):
        with _session("o2_quad8") as g:
            gmsh.model.occ.addRectangle(0, 0, 0, 1, 1)
            gmsh.model.occ.synchronize()
            g.mesh.structured.set_transfinite((2, 1), n=4, recombine=True)
            g.mesh.generation.generate(2)
            g.mesh.generation.set_order(2, bubble=False)
            with pytest.raises(MeshAdaptError, match="tet10 .* and tri6 .* only"):
                g.mesh.adapt.check_straight_order2()
