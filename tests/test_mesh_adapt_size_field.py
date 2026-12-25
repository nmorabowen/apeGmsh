"""
``g.mesh.adapt`` — the size field of an adaptive remesh (ADR 0136 D2,
Amendment 1 R4; slice A136-S2).

Oracles
-------
* Closed forms: the predicted count of a field held at ``h_max`` is
  ``f · V / (c h_max³)`` with ``c = 1/(6√2)``; a solved field predicts
  exactly ``budget``; ``rescaled`` multiplies by ``(count/budget)^(1/3)``.
* The grading bound is measured, not assumed: the largest neighbouring
  vertex ratio is ``<= grade``.
* gmsh gates (ADR 0136 S2): a prescribed size halves the element size in
  a region within 20 %; a model-data view raises; the tensor path gives a
  median aspect ratio above 5 in its band; on a box with an embedded
  surface the tet4 count lands within ±20 % of budget after at most one
  rescale (or the floor is reported), the surface stays conforming, the
  quality floor holds, and the mesh regenerates identically under a fixed
  seed and one thread.
"""
from __future__ import annotations

import math
import pickle
import re
import warnings
from contextlib import contextmanager
from types import SimpleNamespace

import gmsh
import numpy as np
import pytest

from apeGmsh import apeGmsh
from apeGmsh._kernel.payloads import ElementGroup
from apeGmsh.core._compose_errors import ChainPhaseError
from apeGmsh.mesh._element_types import make_type_info
from apeGmsh.mesh._mesh_adapt import (
    _OTHER_SIZE_SOURCES,
    DEFAULT_QUALITY_FLOOR,
    AdaptBudgetWarning,
    MeshAdaptError,
    MeshQualityError,
    SizeField,
    _SourceMesh,
)
from apeGmsh.mesh._mesh_recipe import MeshRecipeError

C3 = 1.0 / (6.0 * math.sqrt(2.0))

#: The S2 box fixture's law arguments (see _box_field).
LAW = dict(p=1.0, h_min=0.01, h_max=0.15, r_min=0.1, r_max=10.0, grade=1.5)


# =====================================================================
# Fixtures
# =====================================================================


def _box_plate() -> int:
    """Unit box with an embedded 0.6 x 0.6 plate at z = 0.5.

    Returns the plate's surface tag after the fragment.
    """
    gmsh.model.occ.addBox(0, 0, 0, 1, 1, 1)
    gmsh.model.occ.addRectangle(0.2, 0.2, 0.5, 0.6, 0.6)
    out, _ = gmsh.model.occ.fragment([(3, 1)], [(2, 7)])
    gmsh.model.occ.synchronize()
    inside = [t for d, t in gmsh.model.getEntities(2)
              if _is_plate(gmsh.model.getBoundingBox(d, t))]
    assert len(inside) == 1, inside
    return inside[0]


def _is_plate(bb) -> bool:
    return bb[2] > 0.4 and bb[5] < 0.6 and bb[0] > 0.1 and bb[3] < 0.9


def _deterministic() -> None:
    gmsh.option.setNumber("General.NumThreads", 1)
    gmsh.option.setNumber("Mesh.RandomSeed", 1)
    gmsh.option.setNumber("Mesh.Algorithm3D", 1)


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
    "Mesh.MeshSizeFactor": 1.0,
}

#: The budget gate of ADR 0136 S2, a test on these fixtures: ``g.mesh.adapt``
#: does not promise the count (card amendment 3 of A136-S2; S3 measures it).
GATE_TOL = 0.20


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


def _centroids(fem) -> np.ndarray:
    ids = np.asarray(fem.nodes.ids, dtype=np.int64)
    X = np.asarray(fem.nodes.coords, dtype=np.float64)
    order = np.argsort(ids)
    out = []
    for grp in fem.elements:
        rows = order[np.searchsorted(ids[order], grp.connectivity)]
        out.append(X[rows].mean(axis=1))
    return np.vstack(out)


def _eta_peak(fem, centre) -> np.ndarray:
    c = _centroids(fem)
    r = np.linalg.norm(c - np.asarray(centre, dtype=float), axis=1)
    return 1.0 / (0.05 + r) ** 2


def _box_field(budget: int, *, name: str = "src", **over) -> SizeField:
    """Iteration-k session on the box: source mesh, broker, size field."""
    args = dict(LAW, **over)
    with _session(name) as g:
        _box_plate()
        _deterministic()
        gmsh.option.setNumber("Mesh.MeshSizeMax", 0.12)
        g.mesh.generation.generate(3)
        fem = g.mesh.queries.get_fem_data()
        eta = _eta_peak(fem, (0.8, 0.8, 0.5))
        return g.mesh.adapt.size_field(eta, budget=budget, **args)


def _remesh_box(field, name: str = "next") -> dict:
    """Iteration-k+1 session: apply, generate, optimise, check."""
    with _session(name) as g:
        plate = _box_plate()
        _deterministic()
        g.mesh.adapt.apply(field)
        g.mesh.generation.generate(3)
        g.mesh.adapt.optimize_slivers()
        worst = g.mesh.adapt.check_quality()
        _, tet_tags, tet_nodes = gmsh.model.mesh.getElements(3)
        ntags, xyz, _ = gmsh.model.mesh.getNodes()
        _, _, plate_nodes = gmsh.model.mesh.getElements(2, plate)
        return dict(
            n=int(sum(len(t) for t in tet_tags)),
            worst=worst,
            tets=np.asarray(tet_nodes[0], dtype=np.int64).reshape(-1, 4),
            node_tags=np.asarray(ntags, dtype=np.int64),
            xyz=np.asarray(xyz).reshape(-1, 3),
            plate_tris=np.asarray(plate_nodes[0], dtype=np.int64).reshape(-1, 3),
        )


def _stub_fem(points, groups):
    """A broker stand-in: ``nodes.ids/coords`` and element groups."""
    ids = np.arange(1, len(points) + 1, dtype=np.int64)
    return SimpleNamespace(
        nodes=SimpleNamespace(ids=ids, coords=np.asarray(points, dtype=float)),
        elements=groups,
    )


def _group(code: int, name: str, npe: int, dim: int, conn) -> ElementGroup:
    info = make_type_info(code, name, dim, 1, npe)
    conn = np.asarray(conn, dtype=np.int64)
    return ElementGroup(info, np.arange(1, len(conn) + 1), conn)


# =====================================================================
# Damage cases — arguments and eta, before any read
# =====================================================================


@pytest.fixture
def box_session():
    """An iteration-k session on the box.

    Function-scoped on purpose: gmsh's options and views are process-wide
    and survive until the last session ends, so a session held open
    across tests would leak ``Mesh.MeshSizeMax`` (and views) into every
    later fresh session.
    """
    with _session("adapt_args") as g:
        _box_plate()
        gmsh.option.setNumber("Mesh.MeshSizeMax", 0.25)
        g.mesh.generation.generate(3)
        fem = g.mesh.queries.get_fem_data()
        yield g, fem


def _ok_eta(fem):
    return np.ones(len(fem.elements))


class TestArguments:
    @pytest.mark.parametrize("bad, match", [
        (lambda n: np.ones(n - 1), "eta has"),
        (lambda n: np.ones(n + 3), "eta has"),
        (lambda n: np.array([]), "eta is empty"),
        (lambda n: np.ones((n, 1)), "eta must be 1-D"),
        (lambda n: np.r_[np.ones(n - 1), -1.0], r"eta\[\d+\] = -1.0 is negative"),
        (lambda n: np.r_[np.nan, np.ones(n - 1)], r"eta\[0\] = nan is not finite"),
        (lambda n: np.r_[np.ones(n - 1), np.inf], r"is not finite"),
    ])
    def test_bad_eta_raises_by_name(self, box_session, bad, match):
        g, fem = box_session
        with pytest.raises(ValueError, match=match):
            g.mesh.adapt.size_field(bad(len(fem.elements)), budget=1000, **LAW)

    @pytest.mark.parametrize("over, match", [
        (dict(h_min=0.2, h_max=0.1), r"h_min \(0.2\) > h_max \(0.1\)"),
        (dict(r_min=2.0, r_max=1.0), r"r_min \(2.0\) > r_max \(1.0\)"),
        (dict(grade=0.9), "grade must be >= 1"),
        (dict(p=0.0), "p must be finite and > 0"),
        (dict(p=-1.0), "p must be finite and > 0"),
        (dict(h_min=0.0), "h_min must be finite and > 0"),
        (dict(h_max=math.inf), "h_max must be finite and > 0"),
        (dict(f=0.0), "f must be finite and > 0"),
    ])
    def test_bad_bounds_refused(self, box_session, over, match):
        g, fem = box_session
        with pytest.raises(ValueError, match=match):
            g.mesh.adapt.size_field(_ok_eta(fem), budget=1000, **dict(LAW, **over))

    @pytest.mark.parametrize("budget", [0, -5])
    def test_budget_must_be_positive(self, box_session, budget):
        g, fem = box_session
        with pytest.raises(ValueError, match="budget must be > 0"):
            g.mesh.adapt.size_field(_ok_eta(fem), budget=budget, **LAW)

    @pytest.mark.parametrize("budget", [True, 1000.0])
    def test_budget_must_be_int(self, box_session, budget):
        g, fem = box_session
        with pytest.raises(TypeError, match="budget must be an int"):
            g.mesh.adapt.size_field(_ok_eta(fem), budget=budget, **LAW)

    @pytest.mark.parametrize("missing", ["budget", "h_min", "h_max"])
    def test_floor_and_budget_are_required(self, box_session, missing):
        """INV-5: h_min, h_max and budget have no default."""
        g, fem = box_session
        kw = dict(LAW, budget=1000)
        kw.pop(missing)
        with pytest.raises(TypeError, match=missing):
            g.mesh.adapt.size_field(_ok_eta(fem), **kw)

    def test_no_broker_refused(self):
        with _session("adapt_nobroker") as g:
            _box_plate()
            g.mesh.generation.generate(3)
            with pytest.raises(MeshAdaptError, match="get_fem_data"):
                g.mesh.adapt.size_field(np.ones(10), budget=1000, **LAW)

    def test_size_field_calls_no_gmsh(self, box_session, monkeypatch):
        """A read of the broker: it works with the gmsh API unplugged."""
        g, fem = box_session

        class _Unplugged:
            def __getattr__(self, name):
                raise AssertionError(f"size_field touched gmsh.{name}")

        import apeGmsh.mesh._mesh_adapt as mod
        monkeypatch.setattr(mod, "gmsh", _Unplugged())
        sf = g.mesh.adapt.size_field(_eta_peak(fem, (0.5, 0.5, 0.5)),
                                     budget=2000, **LAW)
        assert sf.dim == 3


# =====================================================================
# The law: closed forms, zero eta, floor, grading
# =====================================================================


class TestLaw:
    def test_solved_field_predicts_the_budget(self, box_session):
        g, fem = box_session
        sf = g.mesh.adapt.size_field(_eta_peak(fem, (0.8, 0.8, 0.5)),
                                     budget=3000, **LAW)
        assert sf.predicted_count == pytest.approx(3000, rel=1e-6)
        # the closed form, recomputed from the stored element sizes
        vol = _tet_volumes(sf.points, sf.simplices)
        assert sf.predicted_count == pytest.approx(
            sf.f * np.sum(vol / sf.element_sizes ** 3) / C3, rel=1e-12)
        assert vol.sum() == pytest.approx(1.0, rel=1e-12)

    def test_h_e_is_the_regular_tet_edge(self):
        """``h_e = (6√2 V_e)^(1/3)``: a regular tet of edge 2 gives 2."""
        a = 2.0
        pts = np.array([
            [0, 0, 0], [a, 0, 0], [a / 2, a * math.sqrt(3) / 2, 0],
            [a / 2, a * math.sqrt(3) / 6, a * math.sqrt(2.0 / 3.0)],
        ])
        src = _SourceMesh(_stub_fem(pts, [_group(4, "Tetrahedron 4", 4, 3, [[1, 2, 3, 4]])]))
        assert src.h_old[0] == pytest.approx(a, rel=1e-12)

    def test_all_zero_eta_goes_to_h_max(self, box_session):
        g, fem = box_session
        with warnings.catch_warnings():
            warnings.simplefilter("error", AdaptBudgetWarning)
            sf = g.mesh.adapt.size_field(np.zeros(len(fem.elements)),
                                         budget=10_000, **LAW)
        np.testing.assert_allclose(sf.sizes, LAW["h_max"], rtol=1e-12)
        np.testing.assert_allclose(sf.element_sizes, LAW["h_max"], rtol=0)
        assert sf.eta_target is None
        # the h_max floor, closed form: f V / (c h_max^3), V = 1
        assert sf.predicted_count == pytest.approx(
            0.45 / (C3 * LAW["h_max"] ** 3), rel=1e-12)

    @pytest.mark.parametrize("r_max", [1.0, 1.5])
    def test_all_zero_eta_respects_r_max(self, box_session, r_max):
        """All-zero η: ``min(r_max · h_old, h_max)``, not ``h_max`` (R6).

        ``r_max = 1`` (refine-only) keeps the old size.
        """
        g, fem = box_session
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", AdaptBudgetWarning)
            sf = g.mesh.adapt.size_field(np.zeros(len(fem.elements)),
                                         budget=10_000, **dict(LAW, r_max=r_max, h_max=1.0))
        src = _SourceMesh(fem)
        want = np.clip(r_max * src.h_old, LAW["h_min"], 1.0)
        assert np.all(want < 1.0)          # the r_max side binds, not h_max
        np.testing.assert_allclose(sf.element_sizes, want[src.owner], rtol=1e-12)

    # -- the law element by element, with every clip binding ------------
    # Wide size bounds and a huge grade leave only the [r_min, r_max] clip
    # and the vertex mean to shape the field, so each is checked against
    # its closed form (finding 5 of the Fable review of 18568614).

    WIDE = dict(p=1.0, h_min=1e-4, h_max=10.0, r_min=0.5, r_max=2.0, grade=1e6)

    def _wide_field(self, g, fem, eta_all, t=None, **over):
        src = _SourceMesh(fem)
        args = dict(self.WIDE, **over)
        if t is None:
            t = float(np.median(eta_all[src.elem_rows]))
        with warnings.catch_warnings():
            warnings.simplefilter("error", AdaptBudgetWarning)
            sf = g.mesh.adapt.size_field(eta_all, budget=10**9, eta_target=t, **args)
        assert sf.eta_target == pytest.approx(t, rel=1e-12)
        return sf, src, args

    def test_law_clips_the_ratio_to_r_bounds(self, box_session):
        g, fem = box_session
        eta = _eta_peak(fem, (0.8, 0.8, 0.5))
        sf, src, a = self._wide_field(g, fem, eta)
        ratio = (sf.eta_target / eta[src.elem_rows]) ** (1.0 / a["p"])
        # both ends of the clip bind somewhere
        assert ratio.min() < a["r_min"] and ratio.max() > a["r_max"]
        want = np.clip(src.h_old * np.clip(ratio, a["r_min"], a["r_max"]),
                       a["h_min"], a["h_max"])
        np.testing.assert_allclose(sf.element_sizes, want[src.owner], rtol=1e-12)

    def test_vertex_size_is_the_volume_weighted_mean(self, box_session):
        g, fem = box_session
        sf, src, _ = self._wide_field(g, fem, _eta_peak(fem, (0.8, 0.8, 0.5)))
        vol = _tet_volumes(sf.points, sf.simplices)
        n = sf.n_vertices
        idx = sf.simplices.ravel()
        h4 = np.repeat(sf.element_sizes, 4)
        weighted = (np.bincount(idx, np.repeat(vol, 4) * h4, n)
                    / np.bincount(idx, np.repeat(vol, 4), n))
        plain = np.bincount(idx, h4, n) / np.bincount(idx, minlength=n)
        # the oracle discriminates: the plain mean is measurably different
        assert np.max(np.abs(plain / weighted - 1.0)) > 1e-2
        np.testing.assert_allclose(sf.sizes, weighted, rtol=1e-12)

    @pytest.mark.parametrize("r_max", [2.0, 1.0])
    def test_zero_eta_elements_take_r_max(self, box_session, r_max):
        """Mixed η: a zero-η element gets ``min(r_max · h_old, h_max)``.

        Not the law at ``η = 1``: with ``η_target`` inside ``(r_min, r_max)``
        that would give ``η_target · h_old``.
        """
        g, fem = box_session
        src = _SourceMesh(fem)
        eta = _eta_peak(fem, (0.8, 0.8, 0.5))
        zero = src.elem_rows[::5]
        eta[zero] = 0.0
        # η_target = 1.5 sits strictly inside (r_min, r_max = 2): a zero
        # treated as η = 1 would get 1.5 · h_old, not 2 · h_old.
        sf, _, a = self._wide_field(g, fem, eta, t=1.5, r_min=0.1, r_max=r_max)
        is_zero = eta[src.elem_rows] == 0.0
        assert is_zero.sum() == len(zero)
        want = np.minimum(r_max * src.h_old[is_zero], a["h_max"])
        per_elem = np.empty(src.n_elem)
        per_elem[src.owner] = sf.element_sizes
        np.testing.assert_allclose(per_elem[is_zero], want, rtol=1e-12)

    def test_budget_below_floor_reports_the_floor(self, box_session):
        g, fem = box_session
        floor = 0.45 / (C3 * LAW["h_max"] ** 3)           # 1131.4
        with pytest.warns(AdaptBudgetWarning, match="below the floor") as rec:
            sf = g.mesh.adapt.size_field(_eta_peak(fem, (0.8, 0.8, 0.5)),
                                         budget=500, **LAW)
        assert f"{floor:.0f}" in str(rec[0].message)
        assert rec[0].message.expected_count == pytest.approx(floor, rel=1e-9)
        assert rec[0].message.budget == 500
        assert sf.predicted_count == pytest.approx(floor, rel=1e-9)
        assert sf.budget == 500

    @pytest.mark.parametrize("budget", [1000, 1100, 1130])
    def test_budget_just_below_the_floor_warns(self, box_session, budget):
        """No threshold (card amendment 3): floor 1131 against budgets
        1000 (+13 %), 1100 (+3 %) and 1130 (+0.1 %) all warn (Fable review
        of da75e411, finding 1: 1000 and 1100 were silent)."""
        g, fem = box_session
        floor = 0.45 / (C3 * LAW["h_max"] ** 3)           # 1131.4
        assert 1.0 < floor / budget < 1.14
        with pytest.warns(AdaptBudgetWarning, match="below the floor") as rec:
            sf = g.mesh.adapt.size_field(_eta_peak(fem, (0.8, 0.8, 0.5)),
                                         budget=budget, **LAW)
        assert len(rec) == 1
        assert rec[0].message.expected_count == pytest.approx(floor, rel=1e-9)
        assert rec[0].message.budget == budget
        assert sf.predicted_count == pytest.approx(floor, rel=1e-9)

    def test_budget_at_the_floor_is_silent(self, box_session):
        """The floor rounded up is reachable: the bound does not bind."""
        g, fem = box_session
        floor = 0.45 / (C3 * LAW["h_max"] ** 3)
        with warnings.catch_warnings():
            warnings.simplefilter("error", AdaptBudgetWarning)
            sf = g.mesh.adapt.size_field(_eta_peak(fem, (0.8, 0.8, 0.5)),
                                         budget=math.ceil(floor), **LAW)
        assert sf.predicted_count == pytest.approx(math.ceil(floor), rel=1e-6)

    def test_budget_above_ceiling_warns(self, box_session):
        g, fem = box_session
        with pytest.warns(AdaptBudgetWarning, match="above what the bounds allow") as rec:
            sf = g.mesh.adapt.size_field(_eta_peak(fem, (0.8, 0.8, 0.5)),
                                         budget=10**9, **LAW)
        assert rec[0].message.expected_count == pytest.approx(sf.predicted_count)
        assert rec[0].message.budget == 10**9

    def test_budget_just_above_the_ceiling_warns(self, box_session):
        """No threshold (card amendment 3): 5 % above the ceiling warns
        (Fable review of da75e411, finding 5: un-thresholding this warning
        left the suite green)."""
        g, fem = box_session
        eta = _eta_peak(fem, (0.8, 0.8, 0.5))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", AdaptBudgetWarning)
            ceiling = g.mesh.adapt.size_field(eta, budget=10**9, **LAW).predicted_count
        budget = int(ceiling * 1.05)
        with pytest.warns(AdaptBudgetWarning, match="above what the bounds allow") as rec:
            sf = g.mesh.adapt.size_field(eta, budget=budget, **LAW)
        assert len(rec) == 1
        assert rec[0].message.expected_count == pytest.approx(ceiling, rel=1e-12)
        assert sf.predicted_count == pytest.approx(ceiling, rel=1e-12)
        # and one element below the ceiling is reachable: silent
        with warnings.catch_warnings():
            warnings.simplefilter("error", AdaptBudgetWarning)
            g.mesh.adapt.size_field(eta, budget=int(ceiling) - 1, **LAW)

    def test_eta_target_is_capped_by_the_budget(self, box_session):
        g, fem = box_session
        eta = _eta_peak(fem, (0.8, 0.8, 0.5))
        solved = g.mesh.adapt.size_field(eta, budget=3000, **LAW)
        loose = g.mesh.adapt.size_field(eta, budget=3000, eta_target=solved.eta_target * 2,
                                        **LAW)
        assert loose.eta_target == pytest.approx(solved.eta_target * 2)
        assert loose.predicted_count < 3000
        tight = g.mesh.adapt.size_field(eta, budget=3000, eta_target=solved.eta_target / 2,
                                        **LAW)
        assert tight.eta_target == pytest.approx(solved.eta_target, rel=1e-5)

    @pytest.mark.parametrize("grade", [1.0, 1.2, 1.5, 3.0])
    def test_grading_bound_is_measured(self, box_session, grade):
        g, fem = box_session
        sf = g.mesh.adapt.size_field(_eta_peak(fem, (0.8, 0.8, 0.5)),
                                     budget=6000, **dict(LAW, grade=grade))
        ratio = _max_neighbour_ratio(sf)
        assert ratio <= grade * (1.0 + 1e-12), ratio
        assert sf.sizes.min() >= LAW["h_min"] and sf.sizes.max() <= LAW["h_max"]

    def test_r_clip_alone_does_not_grade(self, box_session):
        """The [r_min, r_max] clip does not bound neighbours; grading does."""
        g, fem = box_session
        eta = _eta_peak(fem, (0.8, 0.8, 0.5))
        loose = g.mesh.adapt.size_field(eta, budget=6000, **dict(LAW, grade=1e6))
        tight = g.mesh.adapt.size_field(eta, budget=6000, **dict(LAW, grade=1.2))
        assert _max_neighbour_ratio(loose) > 1.2
        assert _max_neighbour_ratio(tight) <= 1.2 * (1.0 + 1e-12)
        assert np.all(tight.sizes <= loose.sizes * (1.0 + 1e-15))


def _tet_volumes(points, simplices):
    x = points[simplices]
    return np.abs(np.einsum(
        "ij,ij->i", np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]),
        x[:, 3] - x[:, 0])) / 6.0


def _max_neighbour_ratio(sf: SizeField) -> float:
    s = sf.simplices
    k = s.shape[1]
    e = np.vstack([s[:, [i, j]] for i in range(k) for j in range(i + 1, k)])
    a, b = sf.sizes[e[:, 0]], sf.sizes[e[:, 1]]
    return float(np.max(np.maximum(a, b) / np.minimum(a, b)))


# =====================================================================
# Source mesh shapes
# =====================================================================


class TestSourceMesh:
    def test_mixed_3d_types_refused(self):
        with _session("adapt_mixed") as g:
            gmsh.model.occ.addBox(0, 0, 0, 1, 1, 1)
            gmsh.model.occ.addBox(2, 0, 0, 1, 1, 1)
            gmsh.model.occ.synchronize()
            g.mesh.structured.set_transfinite((3, 1), n=3, recombine=True)
            gmsh.option.setNumber("Mesh.MeshSizeMax", 0.4)
            g.mesh.generation.generate(3)
            fem = g.mesh.queries.get_fem_data()
            assert {grp.type_name for grp in fem.elements if grp.dim == 3} == {
                "hex8", "tet4"}
            with pytest.raises(MeshAdaptError, match="tetrahedral meshes only"):
                g.mesh.adapt.size_field(np.ones(len(fem.elements)), budget=100, **LAW)

    def test_no_simplices_refused(self):
        pts = [[0, 0, 0], [1, 0, 0]]
        fem = _stub_fem(pts, [_group(1, "Line 2", 2, 1, [[1, 2]])])
        with pytest.raises(MeshAdaptError, match="no simplices"):
            _SourceMesh(fem)

    def test_degenerate_element_refused(self):
        pts = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]]   # flat tet
        fem = _stub_fem(pts, [_group(4, "Tetrahedron 4", 4, 3, [[1, 2, 3, 4]])])
        with pytest.raises(MeshAdaptError, match="zero volume"):
            _SourceMesh(fem)

    def test_quads_split_and_sized_by_their_side(self):
        pts = [[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0]]
        fem = _stub_fem(pts, [_group(3, "Quadrilateral 4", 4, 2, [[1, 2, 3, 4]])])
        src = _SourceMesh(fem)
        assert src.dim == 2
        assert src.simplices.shape == (2, 3)
        assert src.h_old[0] == pytest.approx(2.0)
        assert src.measures.sum() == pytest.approx(4.0)

    def test_lower_dim_eta_checked_but_unused(self, box_session):
        g, fem = box_session
        eta = _eta_peak(fem, (0.8, 0.8, 0.5))
        dims = np.concatenate([np.full(len(grp), grp.dim) for grp in fem.elements])
        bumped = eta.copy()
        bumped[dims < 3] *= 1e6
        a = g.mesh.adapt.size_field(eta, budget=3000, **LAW)
        b = g.mesh.adapt.size_field(bumped, budget=3000, **LAW)
        np.testing.assert_array_equal(a.sizes, b.sizes)


# =====================================================================
# SizeField — plain data
# =====================================================================


class TestSizeField:
    def test_pickles_by_value_and_is_read_only(self, box_session):
        g, fem = box_session
        sf = g.mesh.adapt.size_field(_eta_peak(fem, (0.8, 0.8, 0.5)),
                                     budget=3000, **LAW)
        back = pickle.loads(pickle.dumps(sf))
        for name in ("points", "simplices", "sizes", "element_sizes"):
            np.testing.assert_array_equal(getattr(back, name), getattr(sf, name))
            assert not getattr(sf, name).flags.writeable
        assert (back.budget, back.f, back.dim) == (sf.budget, sf.f, sf.dim)
        with pytest.raises(AttributeError):
            sf.budget = 1  # type: ignore[misc]

    def test_rescaled_is_the_cube_root(self, box_session):
        g, fem = box_session
        sf = g.mesh.adapt.size_field(_eta_peak(fem, (0.8, 0.8, 0.5)),
                                     budget=3000, **LAW)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", AdaptBudgetWarning)
            r = sf.rescaled(3600)
        k = (3600 / 3000) ** (1.0 / 3.0)
        np.testing.assert_allclose(
            r.sizes, np.clip(sf.sizes * k, sf.h_min, sf.h_max), rtol=0)
        assert r.budget == 3000
        assert _max_neighbour_ratio(r) <= sf.grade * (1.0 + 1e-12)
        assert r.predicted_count < sf.predicted_count

    def test_unclipped_rescale_is_silent_and_exact(self, box_session):
        g, fem = box_session
        sf = g.mesh.adapt.size_field(_eta_peak(fem, (0.8, 0.8, 0.5)),
                                     budget=3000, **LAW)
        k = (2400 / 3000) ** (1.0 / 3.0)
        assert np.all(sf.element_sizes * k >= sf.h_min)     # no clip binds
        assert np.all(sf.sizes * k >= sf.h_min)
        with warnings.catch_warnings():
            warnings.simplefilter("error", AdaptBudgetWarning)
            r = sf.rescaled(2400)
        assert r.predicted_count == pytest.approx(sf.predicted_count * 3000 / 2400, rel=1e-12)

    def test_rescale_saturated_at_h_max_is_reported(self, box_session):
        """A field held at ``h_max`` cannot coarsen: the expected count is ``count``."""
        g, fem = box_session
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", AdaptBudgetWarning)   # the floor
            sf = g.mesh.adapt.size_field(np.zeros(len(fem.elements)),
                                         budget=1000, **LAW)
        assert np.all(sf.element_sizes == LAW["h_max"])
        with pytest.warns(AdaptBudgetWarning, match=r"saturates at h_max \(0.15\)") as rec:
            r = sf.rescaled(1500)
        assert "Expected count after the rescale: 1500 (+50% of budget)" in str(
            rec[0].message)
        assert rec[0].message.expected_count == pytest.approx(1500, rel=1e-12)
        assert rec[0].message.budget == 1000
        np.testing.assert_allclose(r.sizes, sf.sizes, rtol=1e-12)
        assert r.predicted_count == pytest.approx(sf.predicted_count, rel=1e-12)

    @pytest.mark.parametrize("count", [1001, 1100, 1500])
    def test_saturated_rescale_warns_however_small_the_miss(self, box_session, count):
        """No threshold (card amendment 3): a clip that binds warns, at
        +0.1 % as at +50 % (Fable review of da75e411, finding 1: the
        14 % threshold left +21 % misses silent)."""
        g, fem = box_session
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", AdaptBudgetWarning)   # the floor
            sf = g.mesh.adapt.size_field(np.zeros(len(fem.elements)),
                                         budget=1000, **LAW)
        with pytest.warns(AdaptBudgetWarning, match="saturates at h_max") as rec:
            r = sf.rescaled(count)
        assert len(rec) == 1
        assert rec[0].message.expected_count == pytest.approx(count, rel=1e-12)
        np.testing.assert_allclose(r.sizes, sf.sizes, rtol=1e-12)   # the clip bound

    def test_partial_clip_warns(self, box_session):
        """A clip on a few vertices binds too: the rescale is not uniform."""
        g, fem = box_session
        sf = g.mesh.adapt.size_field(_eta_peak(fem, (0.8, 0.8, 0.5)),
                                     budget=6000, **LAW)
        k = (6600 / 6000) ** (1.0 / 3.0)
        hit = sf.sizes * k > sf.h_max
        assert 0 < hit.sum() < hit.size, hit.sum()
        with pytest.warns(AdaptBudgetWarning, match="saturates at h_max") as rec:
            sf.rescaled(6600)
        assert f"on {int(hit.sum())} of {hit.size} vertices" in str(rec[0].message)

    def test_rescale_expected_count_is_the_vertex_field(self):
        """``expected_count = count · N(rescaled) / N`` on the vertex sizes the
        view carries, not on the law's element sizes (Fable review of
        da75e411, finding 5: reverting to the element ratio left the suite
        green).  One unit tet, three vertices at ``h_max``, one below it,
        the element size at ``h_max``: the element ratio is 1, the vertex
        ratio is not."""
        pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
        h = np.array([0.15, 0.15, 0.15, 0.05])
        sf = SizeField(dim=3, points=pts, simplices=np.array([[0, 1, 2, 3]]),
                       sizes=h, element_sizes=np.array([0.15]), budget=1000,
                       predicted_count=1000.0, f=0.45, h_min=0.01, h_max=0.15,
                       grade=3.0, eta_target=1.0)
        count = 2000
        k = (count / 1000) ** (1.0 / 3.0)
        h_new = np.minimum(h * k, 0.15)
        want = count * np.mean(h_new ** -3.0) / np.mean(h ** -3.0)
        assert abs(want / count - 1.0) > 0.1            # the oracle discriminates
        with pytest.warns(AdaptBudgetWarning) as rec:
            sf.rescaled(count)
        assert rec[0].message.expected_count == pytest.approx(want, rel=1e-12)

    @pytest.mark.parametrize("sizes, elem, n_vert, n_elem", [
        ([0.15, 0.15, 0.15, 0.05], 0.05, 3, 0),     # the vertex clip alone binds
        ([0.05, 0.05, 0.05, 0.05], 0.15, 0, 1),     # the element clip alone binds
    ])
    def test_either_clip_alone_warns(self, sizes, elem, n_vert, n_elem):
        """The vertex sizes (the view) and the element sizes (the predicted
        count) are clipped separately; either clip binding warns (Fable
        review of 59c21f39, nit 4: dropping either check left the suite
        green).  Rescale by 2^(1/3): 0.15 clips at h_max, 0.05 does not."""
        pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
        sf = SizeField(dim=3, points=pts, simplices=np.array([[0, 1, 2, 3]]),
                       sizes=np.array(sizes), element_sizes=np.array([elem]),
                       budget=1000, predicted_count=1000.0, f=0.45, h_min=0.01,
                       h_max=0.15, grade=3.0, eta_target=1.0)
        with pytest.warns(AdaptBudgetWarning, match="saturates at h_max") as rec:
            sf.rescaled(2000)
        assert len(rec) == 1
        assert (f"on {n_vert} of 4 vertices ({n_elem} of 1 elements)"
                in str(rec[0].message))

    def test_budget_warning_pickles_with_its_count(self):
        w = AdaptBudgetWarning("m", 1234.5, 1000)
        back = pickle.loads(pickle.dumps(w))
        assert (str(back), back.expected_count, back.budget) == ("m", 1234.5, 1000)

    def test_rescale_saturated_at_h_min_is_reported(self, box_session):
        g, fem = box_session
        sf = g.mesh.adapt.size_field(np.zeros(len(fem.elements)), budget=3000,
                                     **dict(LAW, h_min=0.15))
        with pytest.warns(AdaptBudgetWarning, match=r"saturates at h_min \(0.15\)") as rec:
            sf.rescaled(1000)
        assert "Expected count after the rescale: 1000 (-67% of budget)" in str(
            rec[0].message)
        assert rec[0].message.expected_count == pytest.approx(1000, rel=1e-12)

    @pytest.mark.parametrize("bad, exc", [(0, ValueError), (-1, ValueError),
                                          (1.5, TypeError), (True, TypeError)])
    def test_rescaled_count_checked(self, box_session, bad, exc):
        g, fem = box_session
        sf = g.mesh.adapt.size_field(_ok_eta(fem), budget=3000, **LAW)
        with pytest.raises(exc):
            sf.rescaled(bad)


# =====================================================================
# apply — list data only, joins the recipe Min, all or nothing
# =====================================================================


def _field_state(g):
    return dict(
        views=sorted(gmsh.view.getTags()),
        fields=sorted(gmsh.model.mesh.field.list()),
        bg=g.mesh._background_field_tag,
        dirs=len(g.mesh._directives),
        folded=list(g.mesh.recipe._folded_external_tags),
        min=g.mesh.recipe._min_field_tag,
        sources={k: gmsh.option.getNumber(k) for k in _OTHER_SIZE_SOURCES},
    )


def _min_members(g) -> set[int]:
    tag = g.mesh.recipe._min_field_tag
    return {int(t) for t in gmsh.model.mesh.field.getNumbers(tag, "FieldsList")}


@pytest.fixture(scope="module")
def small_field():
    return _box_field(1500, name="adapt_small_src")


class TestApply:
    def test_model_data_view_raises_inv3(self):
        with _session("adapt_modeldata") as g:
            _box_plate()
            gmsh.option.setNumber("Mesh.MeshSizeMax", 0.3)
            g.mesh.generation.generate(3)
            _, tags, _ = gmsh.model.mesh.getElements(3)
            v = g.view.add_element_scalar("eta", tags[0], np.ones(len(tags[0])))
            before = _field_state(g)
            with pytest.raises(MeshAdaptError, match="model data, not list data"):
                g.mesh.adapt.apply(v)
            assert _field_state(g) == before

    def test_gmsh_refuses_the_model_data_view(self):
        """Why INV-3 exists: gmsh's own failure once the mesh is cleared."""
        with _session("adapt_modeldata_gmsh") as g:
            _box_plate()
            gmsh.option.setNumber("Mesh.MeshSizeMax", 0.3)
            g.mesh.generation.generate(3)
            _, tags, _ = gmsh.model.mesh.getElements(3)
            v = g.view.add_element_scalar("eta", tags[0], np.full(len(tags[0]), 0.1))
            gmsh.model.mesh.clear()
            f = gmsh.model.mesh.field.add("PostView")
            gmsh.model.mesh.field.setNumber(f, "ViewTag", v)
            gmsh.model.mesh.field.setAsBackgroundMesh(f)
            with pytest.raises(Exception, match="current mesh for background"):
                gmsh.model.mesh.generate(3)

    def test_unknown_view_and_type_refused(self, small_field):
        with _session("adapt_badview") as g:
            _box_plate()
            with pytest.raises(MeshAdaptError, match="no gmsh view has tag"):
                g.mesh.adapt.apply(9999)
            with pytest.raises(TypeError, match="SizeField or a view tag"):
                g.mesh.adapt.apply("eta")  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                g.mesh.adapt.apply(True)  # type: ignore[arg-type]

    def test_dimension_mismatch_refused(self, small_field):
        with _session("adapt_dim") as g:
            gmsh.model.occ.addRectangle(0, 0, 0, 1, 1)
            gmsh.model.occ.synchronize()
            before = _field_state(g)
            with pytest.raises(MeshAdaptError, match="3-D but the model is 2-D"):
                g.mesh.adapt.apply(small_field)
            assert _field_state(g) == before

    def test_apply_after_broker_is_chain_phase(self, small_field):
        """INV-1: ChainPhaseError stays the guard."""
        with _session("adapt_inv1") as g:
            _box_plate()
            gmsh.option.setNumber("Mesh.MeshSizeMax", 0.3)
            g.mesh.generation.generate(3)
            g.mesh.queries.get_fem_data()
            with pytest.raises(ChainPhaseError, match="g.mesh.adapt.apply"):
                g.mesh.adapt.apply(small_field)

    def test_joins_min_after_the_last_recipe_region(self, small_field):
        with _session("adapt_min_after") as g:
            plate = _box_plate()
            g.mesh.recipe.unstructured((3, 1), max_size=0.05)
            g.mesh.recipe.unstructured((2, plate), max_size=0.07)
            regions = set(g.mesh.recipe._region_field_tags)
            with pytest.warns(AdaptBudgetWarning, match="recipe_region_field"):
                ftag = g.mesh.adapt.apply(small_field)
            assert _min_members(g) == regions | {ftag}
            assert g.mesh._background_field_tag == g.mesh.recipe._min_field_tag

    def test_recipe_region_after_apply_keeps_the_field(self, small_field):
        with _session("adapt_min_before") as g:
            _box_plate()
            ftag = g.mesh.adapt.apply(small_field)
            g.mesh.recipe.unstructured((3, 1), max_size=0.05)
            assert ftag in _min_members(g)
            assert g.mesh._background_field_tag == g.mesh.recipe._min_field_tag

    def test_existing_user_background_is_folded_not_replaced(self, small_field):
        with _session("adapt_user_bg") as g:
            _box_plate()
            mine = g.mesh.field.math_eval("0.2")
            g.mesh.field.set_background(mine)
            with pytest.warns(AdaptBudgetWarning, match="field_background"):
                ftag = g.mesh.adapt.apply(small_field)
            assert _min_members(g) == {mine, ftag}

    def test_failure_part_way_leaves_nothing(self, small_field, monkeypatch):
        with _session("adapt_rollback") as g:
            _box_plate()
            g.mesh.recipe.unstructured((3, 1), max_size=0.05)
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 12)
            before = _field_state(g)
            assert before["sources"]["Mesh.MeshSizeFromPoints"] == 1
            members = _min_members(g)

            def boom():
                raise RuntimeError("injected")

            monkeypatch.setattr(g.mesh.recipe, "_refresh_min_field", boom)
            with pytest.raises(RuntimeError, match="injected"),                     pytest.warns(AdaptBudgetWarning, match="recipe_region_field"):
                g.mesh.adapt.apply(small_field)
            monkeypatch.undo()
            assert _field_state(g) == before
            assert _min_members(g) == members

    @staticmethod
    def _surface_tris(small_field, *, fail: bool) -> int:
        """Surface-mesh a coarse box after an optional failed apply, then a
        fine field that is never set as background reuses the freed tag."""
        with _session("adapt_rollback_nobg") as g:
            _box_plate()
            gmsh.option.setNumber("Mesh.MeshSizeMax", 0.3)
            if fail:
                orig = g.mesh.recipe._refresh_min_field

                def boom():
                    raise RuntimeError("injected")

                g.mesh.recipe._refresh_min_field = boom
                try:
                    with pytest.raises(RuntimeError, match="injected"):
                        g.mesh.adapt.apply(small_field)
                finally:
                    g.mesh.recipe._refresh_min_field = orig
                assert g.mesh._background_field_tag is None
            g.mesh.field.math_eval("0.05")
            g.mesh.generation.generate(2)
            return sum(len(t) for t in gmsh.model.mesh.getElements(2)[1])

    def test_failure_without_prior_background_clears_it(self, small_field):
        """Rollback with no prior background clears gmsh's background id.

        Otherwise the next field that reuses the removed tag silently
        becomes the background (Fable review of 18568614, finding 2).
        """
        clean = self._surface_tris(small_field, fail=False)
        after = self._surface_tris(small_field, fail=True)
        assert after == clean, (clean, after)

    def test_tensor_background_refuses_any_later_apply(self):
        """``apply(TT)`` then ``apply(scalar)`` refuses, like the opposite order."""
        with _session("adapt_tensor_first") as g:
            _square(g)
            P = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], float)
            T = np.array([[0, 1, 2], [1, 3, 2]])
            vt = g.view.add_list_tensor("m", P, T, np.tile(np.diag([100.0, 1e4, 1.0]), (4, 1, 1)))
            vs = g.view.add_list_scalar("h", P, T, np.full(4, 0.05))
            gmsh.option.setNumber("Mesh.Algorithm", 7)
            ftag = g.mesh.adapt.apply(vt)
            before = _field_state(g)
            for v in (vs, vt):
                with pytest.raises(MeshAdaptError, match="already an anisotropic"):
                    g.mesh.adapt.apply(v)
                assert _field_state(g) == before
            assert g.mesh._background_field_tag == ftag
            assert g.mesh.recipe._min_field_tag is None

    @pytest.mark.parametrize("tracked", ["user", "apply"])
    def test_tensor_refuses_a_tracked_scalar_background(self, tracked):
        """``apply(TT)`` never replaces a tracked background, scalar or not
        (Fable delta review of a8397c25, finding 2)."""
        with _session("adapt_tensor_after_scalar") as g:
            _square(g)
            P = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], float)
            T = np.array([[0, 1, 2], [1, 3, 2]])
            vt = g.view.add_list_tensor("m", P, T, np.tile(np.diag([100.0, 1e4, 1.0]), (4, 1, 1)))
            gmsh.option.setNumber("Mesh.Algorithm", 7)
            if tracked == "user":
                g.mesh.field.set_background(g.mesh.field.math_eval("0.2"))
            else:
                g.mesh.adapt.apply(g.view.add_list_scalar("h", P, T, np.full(4, 0.05)))
            bg = g.mesh._background_field_tag
            assert bg is not None
            before = _field_state(g)
            with pytest.raises(MeshAdaptError, match="must be the only background"):
                g.mesh.adapt.apply(vt)
            assert _field_state(g) == before
            assert g.mesh._background_field_tag == bg

    def test_apply_switches_the_other_size_sources_off(self, small_field):
        """Points, curvature and boundary extension cannot cap the field
        (Fable delta review of a8397c25, finding 1); the directive keeps
        the values it found."""
        with _session("adapt_sources") as g:
            _box_plate()
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 12)
            found = {k: gmsh.option.getNumber(k) for k in _OTHER_SIZE_SOURCES}
            assert found == {"Mesh.MeshSizeFromPoints": 1.0,
                             "Mesh.MeshSizeFromCurvature": 12.0,
                             "Mesh.MeshSizeExtendFromBoundary": 1.0}
            g.mesh.adapt.apply(small_field)
            assert {k: gmsh.option.getNumber(k) for k in _OTHER_SIZE_SOURCES} == dict.fromkeys(
                _OTHER_SIZE_SOURCES, 0.0)
            assert g.mesh._directives[-1]["size_sources_off"] == found

    def test_size_factor_check_runs_before_any_write(self, small_field):
        with _session("adapt_factor") as g:
            _box_plate()
            gmsh.option.setNumber("Mesh.MeshSizeFactor", 0.5)
            before = _field_state(g)
            with warnings.catch_warnings():
                warnings.simplefilter("error", UserWarning)
                with pytest.raises(UserWarning, match="MeshSizeFactor = 0.5"):
                    g.mesh.adapt.apply(small_field)
            assert _field_state(g) == before
            with pytest.warns(AdaptBudgetWarning, match="MeshSizeFactor") as rec:
                g.mesh.adapt.apply(small_field)
        # every size halves, so the count is 2^3 times the field's (nit 4)
        (w,) = [w.message for w in rec if "MeshSizeFactor" in str(w.message)]
        assert w.expected_count == pytest.approx(
            small_field.predicted_count * 8.0, rel=1e-12)
        assert w.budget == small_field.budget

    def test_clamp_check_runs_before_any_write(self, small_field):
        """The clamp warning is a check: raised as an error, nothing is written."""
        with _session("adapt_clamp") as g:
            _box_plate()
            gmsh.option.setNumber("Mesh.MeshSizeMax", 0.05)
            before = _field_state(g)
            with warnings.catch_warnings():
                warnings.simplefilter("error", UserWarning)
                with pytest.raises(UserWarning, match="global clamp"):
                    g.mesh.adapt.apply(small_field)
            assert _field_state(g) == before
            with pytest.warns(AdaptBudgetWarning, match="global clamp") as rec:
                ftag = g.mesh.adapt.apply(small_field)
            assert ftag in _min_members(g)
        # the expected count is the vertex field clipped by the clamp
        m = _tet_volumes(small_field.points, small_field.simplices)
        s = small_field.sizes
        want = small_field.predicted_count * (
            np.sum(m * np.mean(np.clip(s, 0.0, 0.05)[small_field.simplices] ** -3.0, axis=1))
            / np.sum(m * np.mean(s[small_field.simplices] ** -3.0, axis=1)))
        assert rec[0].message.expected_count == pytest.approx(want, rel=1e-12)
        assert rec[0].message.budget == small_field.budget

    @pytest.mark.parametrize("option, value, match", [
        ("Mesh.MeshSizeFactor", 0.5, "MeshSizeFactor = 0.5 scales every size of the view"),
        ("Mesh.MeshSizeMax", 0.1, r"global clamp .* cuts the view's sizes"),
        ("Mesh.MeshSizeMin", 0.1, r"global clamp .* cuts the view's sizes"),
    ])
    def test_view_tag_warns_clamp_and_factor_before_any_write(
            self, small_field, option, value, match):
        """A view tag carries no budget, but the clamp and the factor still
        bind: ``MeshSizeFactor = 0.5`` gave 9387 tets against 1452 with no
        warning (Fable review of 59c21f39, nit 2).  ``UserWarning``, with
        no count."""
        assert small_field.sizes.min() < 0.1 < small_field.sizes.max()
        with _session("adapt_view_checks") as g:
            _box_plate()
            v = gmsh.view.add("mine")
            gmsh.view.addListData(v, *small_field.list_data())
            gmsh.option.setNumber(option, value)
            w = self._warned_before_write(g, v, UserWarning, match)
        assert not isinstance(w, AdaptBudgetWarning)

    def test_view_tag_inside_the_clamp_is_silent(self, small_field):
        """The clamp check reads the view's own values: a clamp that holds
        all of them binds nothing."""
        with _session("adapt_view_clamp_quiet") as g:
            _box_plate()
            v = gmsh.view.add("mine")
            gmsh.view.addListData(v, *small_field.list_data())
            gmsh.option.setNumber("Mesh.MeshSizeMin", float(small_field.sizes.min()))
            gmsh.option.setNumber("Mesh.MeshSizeMax", float(small_field.sizes.max()))
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                g.mesh.adapt.apply(v)

    # -- size sources apply cannot neutralise (card amendment 3) ----------

    @staticmethod
    def _warned_before_write(g, field, category, match):
        """Raised as an error the warning leaves nothing written; as a
        warning, apply goes on.  Returns the warning."""
        before = _field_state(g)
        with warnings.catch_warnings():
            warnings.simplefilter("error", category)
            with pytest.raises(category, match=match):
                g.mesh.adapt.apply(field)
        assert _field_state(g) == before
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            g.mesh.adapt.apply(field)
        hits = [w.message for w in rec
                if issubclass(w.category, category) and re.search(match, str(w.message))]
        assert len(hits) == 1, [str(w.message) for w in rec]
        return hits[0]

    def test_size_callback_warns_before_any_write(self, small_field):
        """A size callback caps the field: 9924 tets for budget 1200 in the
        Fable review of da75e411 (finding 2), with no warning."""
        with _session("adapt_callback") as g:
            _box_plate()
            g.mesh.sizing.set_size_callback(lambda dim, tag, x, y, z, lc: min(lc, 0.08))
            try:
                w = self._warned_before_write(
                    g, small_field, AdaptBudgetWarning,
                    "'set_size_callback'.*returns the size gmsh meshes to")
            finally:
                gmsh.model.mesh.removeSizeCallback()
        assert (w.expected_count, w.budget) == (small_field.predicted_count,
                                                small_field.budget)

    @pytest.mark.parametrize("how", ["set_size", "set_size_all_points"])
    def test_point_sizes_warn_they_no_longer_count(self, small_field, how):
        with _session("adapt_points") as g:
            _box_plate()
            if how == "set_size":
                g.mesh.sizing.set_size([(3, 1)], 0.05)
            else:
                g.mesh.sizing.set_size_all_points(0.05)
            w = self._warned_before_write(g, small_field, UserWarning,
                                          f"'{how}' directive.*no longer count")
        assert not isinstance(w, AdaptBudgetWarning)

    def test_recipe_regions_and_a_user_background_warn(self, small_field):
        with _session("adapt_regions") as g:
            _box_plate()
            g.mesh.recipe.unstructured((3, 1), max_size=0.05)
            self._warned_before_write(g, small_field, AdaptBudgetWarning,
                                      "'recipe_region_field'")
        with _session("adapt_user_bg_warns") as g:
            _box_plate()
            g.mesh.field.set_background(g.mesh.field.math_eval("0.2"))
            self._warned_before_write(g, small_field, AdaptBudgetWarning,
                                      "'field_background'")

    def test_transfinite_warns(self, small_field):
        with _session("adapt_transfinite") as g:
            _box_plate()
            curve = gmsh.model.getEntities(1)[0][1]
            g.mesh.structured.set_transfinite_curve(curve, 5)
            self._warned_before_write(g, small_field, AdaptBudgetWarning,
                                      "'transfinite_curve'")

    @pytest.mark.parametrize("kind", [
        "set_size_callback", "recipe_region_field", "field_background",
        "adapt_apply", "recipe_structured", "transfinite_curve",
        "transfinite_surface", "transfinite_volume", "transfinite_automatic",
        "recombine",
    ])
    def test_every_capping_kind_warns(self, small_field, kind):
        """Each directive kind that caps or overrides the field warns as one
        apply cannot neutralise, not as an unknown kind (Fable review of
        59c21f39, nit 4: silencing six of them left the suite green).  The
        list is written out here, not read from the module's table."""
        with _session("adapt_capping_kind") as g:
            _box_plate()
            # a user background's tag, not one apply or the recipe set
            g.mesh._directives.append({"kind": kind, "field_tag": -1})
            self._warned_before_write(
                g, small_field, AdaptBudgetWarning,
                f"'{kind}' directive\\(s\\): .*apply cannot neutralise")

    def test_own_backgrounds_are_not_a_user_background(self, small_field):
        """The recipe's Min and an earlier apply's field are logged as
        'field_background' too; they report as their own kinds, never as a
        user background (nit 4: dropping that skip left the suite green)."""
        with _session("adapt_own_bg") as g:
            _box_plate()
            g.mesh.recipe.unstructured((3, 1), max_size=0.05)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", AdaptBudgetWarning)
                g.mesh.adapt.apply(small_field)
            assert "field_background" in {d["kind"] for d in g.mesh._directives}
            with warnings.catch_warnings(record=True) as rec:
                warnings.simplefilter("always")
                g.mesh.adapt.apply(small_field)
        kinds = sorted(re.findall(r"has \d+ '(\w+)' directive",
                                  " ".join(str(w.message) for w in rec)))
        assert kinds == ["adapt_apply", "recipe_region_field"], kinds

    def test_unknown_directive_kind_warns(self, small_field):
        """Fail closed: apply does not guess whether a new kind caps."""
        with _session("adapt_unknown_kind") as g:
            _box_plate()
            g.mesh._directives.append({"kind": "not_a_kind_apply_knows"})
            self._warned_before_write(g, small_field, AdaptBudgetWarning,
                                      "'not_a_kind_apply_knows'.*does not know")

    def test_a_plain_session_warns_nothing(self, small_field):
        with _session("adapt_quiet") as g:
            _box_plate()
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                g.mesh.adapt.apply(small_field)

    def test_overlapping_session_warns_the_switch_off_is_process_wide(self, small_field):
        """Another session holding gmsh keeps the switch-off: a never-adapted
        session meshed 48 tets against 37,047 (Fable review of da75e411,
        finding 3)."""
        with _session("adapt_outer"):
            with _session("adapt_inner") as inner:
                _box_plate()
                self._warned_before_write(inner, small_field, UserWarning,
                                          "process-wide")

    @pytest.mark.parametrize("left_behind", ["ended_session", "inline_part", "raw_model"])
    def test_ended_session_leaves_no_overlap_warning(self, small_field, left_behind):
        """A nested session or an inline ``with Part`` that has ended no
        longer holds gmsh, and a model that raw gmsh left behind never did:
        no overlap warning (Fable review of 59c21f39, nit 1: the model-list
        check warned, and under ``-W error`` refused the apply)."""
        from apeGmsh import Part
        other = f"adapt_left_{left_behind}"

        def _box():
            gmsh.model.occ.addBox(0, 0, 0, 1, 1, 1)
            gmsh.model.occ.synchronize()

        with _session("adapt_outer_alone") as outer:
            if left_behind == "ended_session":
                with _session(other):
                    _box()
            elif left_behind == "inline_part":
                with Part(other, auto_persist=False):
                    _box()
            else:
                gmsh.model.add(other)
                _box()
                gmsh.model.setCurrent("adapt_outer_alone")
            _box_plate()
            # only the raw model is still there: what the old check saw
            assert (other in gmsh.model.list()) == (left_behind == "raw_model")
            with warnings.catch_warnings():
                warnings.simplefilter("error", UserWarning)
                outer.mesh.adapt.apply(small_field)

    def test_field_crosses_sessions_by_value(self, small_field):
        """No gmsh tag in the SizeField: apply twice, two sessions, same view data."""
        datas = []
        for name in ("adapt_cross_a", "adapt_cross_b"):
            with _session(name) as g:
                _box_plate()
                before = set(gmsh.view.getTags())
                g.mesh.adapt.apply(small_field)
                (vtag,) = set(gmsh.view.getTags()) - before
                types, counts, data = gmsh.view.getListData(vtag)
                datas.append((list(types), [int(c) for c in counts], data))
        assert datas[0][0] == ["SS"] and datas[0][1] == [small_field.simplices.shape[0]]
        np.testing.assert_array_equal(datas[0][2][0], datas[1][2][0])


# =====================================================================
# Gates on gmsh (ADR 0136 S2)
# =====================================================================


def _square(g):
    gmsh.model.occ.addRectangle(0, 0, 0, 1, 1)
    gmsh.model.occ.synchronize()
    gmsh.option.setNumber("General.NumThreads", 1)


def _tri_sizes(dim2_xy=True):
    _, _, nodes = gmsh.model.mesh.getElements(2)
    ntags, xyz, _ = gmsh.model.mesh.getNodes()
    order = np.argsort(ntags)
    X = np.asarray(xyz).reshape(-1, 3)
    conn = np.asarray(nodes[0], dtype=np.int64).reshape(-1, 3)
    x = X[order[np.searchsorted(np.asarray(ntags)[order], conn)]]
    area = 0.5 * np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1)
    return x, np.sqrt(4.0 * area / math.sqrt(3.0))


class TestGates2D:
    def test_prescribed_size_halves_the_region(self):
        """A list-data field with h/2 on the left half: measured ratio 0.5 ± 20 %."""
        with _session("adapt_halve") as g:
            _square(g)
            gmsh.option.setNumber("Mesh.MeshSizeMax", 0.1)
            g.mesh.generation.generate(2)
            ntags, xyz, _ = gmsh.model.mesh.getNodes()
            P = np.asarray(xyz).reshape(-1, 3)
            _, _, nodes = gmsh.model.mesh.getElements(2)
            row = {int(t): i for i, t in enumerate(ntags)}
            tris = np.array([row[int(n)] for n in nodes[0]]).reshape(-1, 3)
            h = np.where(P[:, 0] < 0.5, 0.025, 0.05)
            gmsh.model.mesh.clear()
            v = g.view.add_list_scalar("h", P, tris, h)
            g.mesh.adapt.apply(v)
            g.mesh.generation.generate(2)
            x, size = _tri_sizes()
            cx = x[:, :, 0].mean(axis=1)
            ratio = np.mean(size[cx < 0.4]) / np.mean(size[cx > 0.6])
            assert 0.4 <= ratio <= 0.6, ratio

    def test_tensor_path_is_anisotropic(self):
        """``"TT"`` + BAMG: median aspect ratio above 5 in the band."""
        with _session("adapt_tensor") as g:
            _square(g)
            gmsh.option.setNumber("Mesh.MeshSizeMax", 0.1)
            g.mesh.generation.generate(2)
            ntags, xyz, _ = gmsh.model.mesh.getNodes()
            P = np.asarray(xyz).reshape(-1, 3)
            _, _, nodes = gmsh.model.mesh.getElements(2)
            row = {int(t): i for i, t in enumerate(ntags)}
            tris = np.array([row[int(n)] for n in nodes[0]]).reshape(-1, 3)
            band = (P[:, 1] > 0.4) & (P[:, 1] < 0.6)
            hy = np.where(band, 0.01, 0.1)
            M = np.zeros((len(P), 3, 3))
            M[:, 0, 0] = 1 / 0.1 ** 2
            M[:, 1, 1] = 1 / hy ** 2
            M[:, 2, 2] = 1.0
            gmsh.model.mesh.clear()
            v = g.view.add_list_tensor("metric", P, tris, M)
            gmsh.option.setNumber("Mesh.Algorithm", 7)
            # the source mesh's clamp is still set: apply cannot read a metric
            with pytest.warns(UserWarning, match="tensor view"):
                ftag = g.mesh.adapt.apply(v)
            assert g.mesh._background_field_tag == ftag
            g.mesh.generation.generate(2)
            x, _ = _tri_sizes()
            cy = x[:, :, 1].mean(axis=1)
            inb = (cy > 0.45) & (cy < 0.55)
            dx = np.ptp(x[inb, :, 0], axis=1)
            dy = np.ptp(x[inb, :, 1], axis=1)
            assert np.median(dx / dy) > 5.0, np.median(dx / dy)
            # a recipe region cannot join an anisotropic background
            with pytest.raises(MeshRecipeError, match="anisotropic"):
                g.mesh.recipe.unstructured((2, 1), max_size=0.05)

    def test_tensor_refusals(self):
        with _session("adapt_tensor_refuse") as g:
            _square(g)
            P = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], float)
            T = np.array([[0, 1, 2], [1, 3, 2]])
            M = np.tile(np.eye(3), (4, 1, 1))
            v = g.view.add_list_tensor("m", P, T, M)
            with pytest.raises(MeshAdaptError, match="BAMG"):
                g.mesh.adapt.apply(v)
            gmsh.option.setNumber("Mesh.Algorithm", 7)
            g.mesh.recipe.unstructured((2, 1), max_size=0.2)
            with pytest.raises(MeshAdaptError, match="cannot join the recipe"):
                g.mesh.adapt.apply(v)

    def test_tensor_view_warns_whenever_a_clamp_is_set(self):
        """apply reads no sizes from a metric, so any clamp that is set
        warns before the first write (probed: ``MeshSizeMax = 0.05`` gives
        1636 triangles against 660 on the band metric); gmsh's defaults
        warn nothing (Fable review of 59c21f39, nit 2)."""
        with _session("adapt_tensor_clamp") as g:
            _square(g)
            P = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], float)
            T = np.array([[0, 1, 2], [1, 3, 2]])
            v = g.view.add_list_tensor("m", P, T, np.tile(np.eye(3), (4, 1, 1)))
            gmsh.option.setNumber("Mesh.Algorithm", 7)
            gmsh.option.setNumber("Mesh.MeshSizeMax", 0.5)
            before = _field_state(g)
            with warnings.catch_warnings():
                warnings.simplefilter("error", UserWarning)
                with pytest.raises(UserWarning, match="does not read sizes from a tensor view"):
                    g.mesh.adapt.apply(v)
            assert _field_state(g) == before
            gmsh.option.setNumber("Mesh.MeshSizeMax", 1e22)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                g.mesh.adapt.apply(v)

    def test_size_field_from_eta_meets_2d_budget(self):
        """2-D: "ST" view, ``f`` passed for Frontal-Delaunay (measured ≈ 1.17)."""
        with _session("adapt_2d_src") as g:
            _square(g)
            gmsh.option.setNumber("Mesh.MeshSizeMax", 0.05)
            g.mesh.generation.generate(2)
            fem = g.mesh.queries.get_fem_data()
            eta = _eta_peak(fem, (0.8, 0.8, 0.0))
            sf = g.mesh.adapt.size_field(eta, p=1.0, budget=2000, h_min=0.002,
                                         h_max=0.1, r_min=0.05, r_max=10.0,
                                         grade=1.5, f=1.17)
        assert sf.dim == 2 and sf.list_data()[0] == "ST"
        with _session("adapt_2d_next") as g:
            _square(g)
            g.mesh.adapt.apply(sf)
            g.mesh.generation.generate(2)
            n = len(gmsh.model.mesh.getElements(2)[1][0])
            g.mesh.adapt.check_quality()
        assert 0.8 <= n / 2000 <= 1.2, n


class TestGates3D:
    @pytest.mark.parametrize("h_max, budget", [
        (0.15, 500), (0.15, 1000), (0.15, 1200), (0.15, 1600), (0.15, 2000),
        (0.15, 4000), (0.15, 8000), (0.15, 16000), (10.0, 500), (10.0, 1200),
        (0.25, 610), (0.25, 620),
    ])
    def test_budget_within_20pct_after_one_rescale(self, h_max, budget):
        """Within ±20 % after at most one rescale, or a bound binds and
        says so.

        ``g.mesh.adapt`` does not promise the count (card amendment 3; S3
        measures it), so this gate is a test on the fixture: a miss after
        the rescale must come with an :class:`AdaptBudgetWarning` from
        ``size_field`` (the floor) or ``rescaled`` (the clip binds).
        ``h_max = 0.15`` saturates from 500 to about 2000 (Fable review of
        18568614, finding 1); ``h_max = 10`` never binds, so only gmsh's
        other size sources could cap the field (Fable delta review of
        a8397c25, finding 1: 500 ended at +170 % and 1200 at +47 %, silent);
        ``h_max = 0.25`` at 610 and 620 ended at +21 % and +23 % with a
        14 %-thresholded report silent (Fable review of da75e411, finding 1).
        """
        reports: list = []
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always", AdaptBudgetWarning)
            sf = _box_field(budget, name=f"adapt_b{budget}_src", h_max=h_max)
        reports += [w.message for w in rec if issubclass(w.category, AdaptBudgetWarning)]
        floor = 0.45 / (C3 * h_max ** 3)
        if budget < floor:
            assert sf.predicted_count == pytest.approx(floor, rel=1e-9)
        n0 = n = _remesh_box(sf, name=f"adapt_b{budget}_k1")["n"]
        if abs(n / budget - 1.0) > GATE_TOL:
            with warnings.catch_warnings(record=True) as rec:
                warnings.simplefilter("always", AdaptBudgetWarning)
                r = sf.rescaled(n)
            reports += [w.message for w in rec
                        if issubclass(w.category, AdaptBudgetWarning)]
            n = _remesh_box(r, name=f"adapt_b{budget}_k1r")["n"]
        if abs(n / budget - 1.0) > GATE_TOL:
            # a miss after the rescale is never silent here: a bound bound
            assert reports, (budget, n0, n)
            assert all(w.budget == budget for w in reports)
            return
        assert abs(n / budget - 1.0) <= GATE_TOL, (budget, n0, n)

    def test_embedded_surface_conforms_and_quality_holds(self):
        sf = _box_field(4000, name="adapt_conf_src")
        out = _remesh_box(sf, name="adapt_conf")
        assert out["worst"] >= DEFAULT_QUALITY_FLOOR
        faces = set()
        for tet in out["tets"]:
            for skip in range(4):
                faces.add(tuple(sorted(np.delete(tet, skip))))
        plate = {tuple(sorted(t)) for t in out["plate_tris"]}
        assert plate and plate <= faces, len(plate - faces)
        # and the plate faces are interior: each is shared by two tets
        counts: dict = {}
        for tet in out["tets"]:
            for skip in range(4):
                k = tuple(sorted(np.delete(tet, skip)))
                if k in plate:
                    counts[k] = counts.get(k, 0) + 1
        assert set(counts.values()) == {2}

    def test_regenerates_identically_with_seed_and_one_thread(self):
        sf = _box_field(3000, name="adapt_det_src")
        a = _remesh_box(sf, name="adapt_det_a")
        b = _remesh_box(pickle.loads(pickle.dumps(sf)), name="adapt_det_b")
        np.testing.assert_array_equal(a["node_tags"], b["node_tags"])
        np.testing.assert_array_equal(a["xyz"], b["xyz"])
        np.testing.assert_array_equal(a["tets"], b["tets"])


# =====================================================================
# Slivers and the quality floor
# =====================================================================


class TestQuality:
    def test_unoptimised_slivers_fail_then_optimise_passes(self):
        with _session("adapt_sliver") as g:
            _box_plate()
            gmsh.option.setNumber("Mesh.Optimize", 0)
            gmsh.option.setNumber("Mesh.MeshSizeMax", 0.12)
            _deterministic()
            g.mesh.generation.generate(3)
            with pytest.raises(MeshQualityError, match=r"element \d+ has minSICN"):
                g.mesh.adapt.check_quality()
            g.mesh.adapt.optimize_slivers()
            assert g.mesh.adapt.check_quality() >= DEFAULT_QUALITY_FLOOR

    def test_floor_that_cannot_hold_raises(self):
        with _session("adapt_floor") as g:
            _box_plate()
            gmsh.option.setNumber("Mesh.MeshSizeMax", 0.2)
            g.mesh.generation.generate(3)
            g.mesh.adapt.optimize_slivers()
            with pytest.raises(MeshQualityError, match="< floor 0.99"):
                g.mesh.adapt.check_quality(0.99)

    @pytest.mark.parametrize("floor", [0.0, -0.1, 1.5])
    def test_floor_range(self, floor):
        with _session("adapt_floor_rng") as g:
            _box_plate()
            g.mesh.generation.generate(3)
            with pytest.raises(ValueError, match="floor must be in"):
                g.mesh.adapt.check_quality(floor)

    def test_optimize_slivers_is_a_mesh_verb(self):
        with _session("adapt_opt_inv1") as g:
            _box_plate()
            g.mesh.generation.generate(3)
            g.mesh.queries.get_fem_data()
            with pytest.raises(ChainPhaseError, match="optimize_slivers"):
                g.mesh.adapt.optimize_slivers()

    def test_check_quality_refuses_a_session_loaded_from_h5(self, tmp_path):
        """It has no gmsh model: it must not grade another session's mesh."""
        path = tmp_path / "saved.h5"
        with _session("adapt_saved") as g:
            _box_plate()
            g.mesh.generation.generate(3)
            g.mesh.queries.get_fem_data().to_h5(str(path))
        loaded = apeGmsh.from_h5(path)
        with _session("adapt_other") as other:
            _box_plate()
            other.mesh.generation.generate(3)
            # gmsh holds a mesh this check would accept.
            assert other.mesh.adapt.check_quality(1e-6) > 0
            with pytest.raises(ChainPhaseError,
                               match=r"check_quality\(\) requires a live gmsh"):
                loaded.mesh.adapt.check_quality(1e-6)
