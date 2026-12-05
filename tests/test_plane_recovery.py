"""Per-element out-of-plane recovery: model-record parsing + σ_zz/ε_zz fill."""
from __future__ import annotations

import copy
import dataclasses
import gc
import warnings
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from apeGmsh.results import _plane_recovery as pr


class _Stub(SimpleNamespace):
    """A model stub that, like every apeGmsh broker, can be weakly referenced
    (a bare ``SimpleNamespace`` cannot: see the uncached test below)."""


def _model(elements, materials):
    return _Stub(
        elements=lambda: elements,
        materials=lambda family=None: materials,
    )


def _elem(token, args, fem_eid):
    return SimpleNamespace(type_token=token, args=tuple(args), fem_eid=fem_eid)


def _mat(token, tag, params):
    return SimpleNamespace(type_token=token, tag=tag, params=tuple(params))


@pytest.fixture(autouse=True)
def _clear_cache():
    # Identity-keyed finalizers are left alone: each tracks a live model,
    # and purges only its own key when that model is collected.
    pr._CACHE.clear()
    pr._WARNED.clear()
    yield
    pr._CACHE.clear()
    pr._WARNED.clear()


# ---------------------------------------------------------------------
# Record parsing → {fem_eid: (plane_type, nu)}
# ---------------------------------------------------------------------

def test_positional_quad_plane_strain_elastic():
    model = _model(
        [_elem("quad", (0.5, "PlaneStrain", 7), fem_eid=1)],
        [_mat("ElasticIsotropic", 7, (30e9, 0.2, 2400.0))],
    )
    assert pr.plane_recovery_map(model) == {1: ("PlaneStrain", 0.2)}


def test_tri31_plane_stress():
    model = _model(
        [_elem("tri31", (0.5, "PlaneStress", 3), fem_eid=9)],
        [_mat("ElasticIsotropic", 3, (1.0, 0.25, 0.0))],
    )
    assert pr.plane_recovery_map(model) == {9: ("PlaneStress", 0.25)}


def test_ladruno_quad_type_flag_and_default():
    # explicit -type flag
    m1 = _model(
        [_elem("LadrunoQuad", (5, "-type", "PlaneStress", "-thick", 0.2), 1)],
        [_mat("ElasticIsotropic", 5, (1.0, 0.3, 0.0))],
    )
    assert pr.plane_recovery_map(m1) == {1: ("PlaneStress", 0.3)}
    pr._CACHE.clear()
    # no -type flag → PlaneStrain default
    m2 = _model(
        [_elem("LadrunoCST", (5,), 2)],
        [_mat("ElasticIsotropic", 5, (1.0, 0.3, 0.0))],
    )
    assert pr.plane_recovery_map(m2) == {2: ("PlaneStrain", 0.3)}


def test_ladruno_lst_classified():
    """The 6-node LST is a flag-style 2-D element like its CST sibling."""
    # no -type flag → the fork's PlaneStrain default
    m1 = _model(
        [_elem("LadrunoLST", (4, "-geom", "finite", "-thick", 1.0), 1)],
        [_mat("ElasticIsotropic", 4, (1.0, 0.3, 0.0))],
    )
    assert pr.plane_recovery_map(m1) == {1: ("PlaneStrain", 0.3)}
    pr._CACHE.clear()
    m2 = _model(
        [_elem("LadrunoLST", (4, "-type", "PlaneStress", "-thick", 1.0), 2)],
        [_mat("ElasticIsotropic", 4, (1.0, 0.3, 0.0))],
    )
    assert pr.plane_recovery_map(m2) == {2: ("PlaneStress", 0.3)}


def test_ladruno_up_2d_is_plane_strain_3d_is_not():
    """LadrunoUP spans both dimensions; the perm component count decides."""
    m2d = _model(
        [_elem("LadrunoUP",
               (6, "-thick", 1.0, "-Kf", 2.2e9, "-poro", 0.4, "-rhoF", 1000.0,
                "-perm", 1e-9, 1e-9), 1)],
        [_mat("ElasticIsotropic", 6, (1.0, 0.3, 0.0))],
    )
    assert pr.plane_recovery_map(m2d) == {1: ("PlaneStrain", 0.3)}
    pr._CACHE.clear()
    m3d = _model(
        [_elem("LadrunoUP",
               (6, "-Kf", 2.2e9, "-poro", 0.4, "-rhoF", 1000.0,
                "-permH", 1e-5, 1e-5, 1e-5, "-gammaW", 9810.0), 1)],
        [_mat("ElasticIsotropic", 6, (1.0, 0.3, 0.0))],
    )
    assert pr.plane_recovery_map(m3d) == {}


def test_kg_material_nu_derivation():
    K, G = 5.0, 3.0
    model = _model(
        [_elem("quad", (0.5, "PlaneStrain", 1), fem_eid=1)],
        [_mat("J2Plasticity", 1, (K, G, 250.0, 300.0, 0.1, 0.0, 0.0))],
    )
    nu = pr.plane_recovery_map(model)[1][1]
    assert nu == pytest.approx((3 * K - 2 * G) / (2 * (3 * K + G)))


def test_asdplastic_poissons_ratio_token_scan():
    model = _model(
        [_elem("quad", (0.5, "PlaneStrain", 1), fem_eid=1)],
        [_mat("ASDPlasticMaterial3D", 1,
              ("YoungsModulus", 2.0e7, "PoissonsRatio", 0.33, "Cohesion", 1e4))],
    )
    assert pr.plane_recovery_map(model)[1] == ("PlaneStrain", pytest.approx(0.33))


def test_unparseable_element_absent():
    model = _model(
        [_elem("stdBrick", (999,), fem_eid=1)],   # 3-D element, no plane_type
        [_mat("ElasticIsotropic", 999, (1.0, 0.2, 0.0))],
    )
    assert pr.plane_recovery_map(model) == {}


# ---------------------------------------------------------------------
# Column injection
# ---------------------------------------------------------------------

def _stress_cols(xx, yy):
    return {
        "stress_xx": np.array([xx], dtype=float),
        "stress_yy": np.array([yy], dtype=float),
    }


def test_inject_plane_strain_stress():
    model = _model(
        [_elem("quad", (0.5, "PlaneStrain", 1), fem_eid=1)],
        [_mat("ElasticIsotropic", 1, (1.0, 0.3, 0.0))],
    )
    cols = _stress_cols([10.0], [0.0])
    ok = pr.inject_out_of_plane(cols, np.array([1]), prefix="stress", model=model)
    assert ok
    np.testing.assert_allclose(cols["stress_zz"], [[0.3 * 10.0]])


def test_inject_plane_stress_strain():
    model = _model(
        [_elem("quad", (0.5, "PlaneStress", 1), fem_eid=1)],
        [_mat("ElasticIsotropic", 1, (1.0, 0.25, 0.0))],
    )
    cols = {
        "strain_xx": np.array([[0.01]], dtype=float),
        "strain_yy": np.array([[0.0]], dtype=float),
    }
    pr.inject_out_of_plane(cols, np.array([1]), prefix="strain", model=model)
    np.testing.assert_allclose(cols["strain_zz"], [[-0.25 / 0.75 * 0.01]])


def test_inject_mixed_model_per_element():
    model = _model(
        [_elem("quad", (0.5, "PlaneStrain", 1), fem_eid=1),
         _elem("quad", (0.5, "PlaneStress", 1), fem_eid=2)],
        [_mat("ElasticIsotropic", 1, (1.0, 0.3, 0.0))],
    )
    cols = _stress_cols([10.0, 10.0], [0.0, 0.0])
    pr.inject_out_of_plane(cols, np.array([1, 2]), prefix="stress", model=model)
    # elem 1 (plane strain) → 0.3·10 = 3; elem 2 (plane stress) → 0
    np.testing.assert_allclose(cols["stress_zz"], [[3.0, 0.0]])


def test_inject_noop_when_zz_present():
    cols = {"stress_xx": np.array([[1.0]]), "stress_yy": np.array([[1.0]]),
            "stress_zz": np.array([[9.0]])}
    model = _model([_elem("quad", (0.5, "PlaneStrain", 1), 1)],
                   [_mat("ElasticIsotropic", 1, (1.0, 0.3, 0.0))])
    assert pr.inject_out_of_plane(cols, np.array([1]), prefix="stress", model=model) is False
    np.testing.assert_allclose(cols["stress_zz"], [[9.0]])   # untouched


def test_inject_noop_when_model_empty():
    model = _model([], [])
    cols = _stress_cols([10.0], [0.0])
    assert pr.inject_out_of_plane(cols, np.array([1]), prefix="stress", model=model) is False
    assert "stress_zz" not in cols


def test_recorded_zz_finite_used_verbatim():
    # A fully-recorded (finite) σ_zz is left untouched (no reconstruction).
    cols = {"stress_xx": np.array([[10.0]]), "stress_yy": np.array([[0.0]]),
            "stress_zz": np.array([[7.0]])}
    model = _model([_elem("quad", (0.5, "PlaneStrain", 1), 1)],
                   [_mat("ElasticIsotropic", 1, (1.0, 0.3, 0.0))])
    assert pr.inject_out_of_plane(cols, np.array([1]), prefix="stress", model=model) is False
    np.testing.assert_allclose(cols["stress_zz"], [[7.0]])


# ---------------------------------------------------------------------
# Unrecoverable elements are reported, never silent
# ---------------------------------------------------------------------

def test_warns_and_names_unclassifiable_token():
    """The whole point: an unknown 2-D token must not fail silently."""
    model = _model(
        [_elem("SomeFutureTri9", (7, "-thick", 1.0), fem_eid=1)],
        [_mat("ElasticIsotropic", 7, (1.0, 0.3, 0.0))],
    )
    cols = _stress_cols([10.0], [0.0])
    with pytest.warns(pr.OutOfPlaneRecoveryWarning, match="SomeFutureTri9"):
        assert pr.inject_out_of_plane(
            cols, np.array([1]), prefix="stress", model=model,
        ) is False
    assert "stress_zz" not in cols


def test_warns_when_plane_strain_material_nu_unreadable():
    model = _model(
        [_elem("quad", (0.5, "PlaneStrain", 1), fem_eid=1)],
        [_mat("SomeExoticNDMaterial", 1, (1.0, 2.0, 3.0))],   # no ν to read
    )
    cols = _stress_cols([10.0], [0.0])
    with pytest.warns(pr.OutOfPlaneRecoveryWarning, match="Poisson"):
        pr.inject_out_of_plane(cols, np.array([1]), prefix="stress", model=model)
    np.testing.assert_allclose(cols["stress_zz"], [[0.0]])


def test_no_warning_when_zero_is_the_exact_answer():
    """Plane stress → σ_zz = 0 exactly; nothing to report."""
    model = _model(
        [_elem("quad", (0.5, "PlaneStress", 1), fem_eid=1)],
        [_mat("ElasticIsotropic", 1, (1.0, 0.3, 0.0))],
    )
    cols = _stress_cols([10.0], [0.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error", pr.OutOfPlaneRecoveryWarning)
        pr.inject_out_of_plane(cols, np.array([1]), prefix="stress", model=model)


def test_warning_fires_once_per_situation():
    """The viewer re-reads every frame — one warning, not one per redraw."""
    model = _model([_elem("SomeFutureTri9", (7,), fem_eid=1)], [])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(5):
            pr.inject_out_of_plane(
                _stress_cols([10.0], [0.0]), np.array([1]),
                prefix="stress", model=model,
            )
    assert sum(
        issubclass(w.category, pr.OutOfPlaneRecoveryWarning) for w in caught
    ) == 1


def test_recorded_zz_nan_sentinel_reconstructed_per_gp():
    # NaN sentinel (material couldn't supply σ_zz) is filled; finite kept.
    model = _model(
        [_elem("quad", (0.5, "PlaneStrain", 1), fem_eid=1),
         _elem("quad", (0.5, "PlaneStrain", 1), fem_eid=2)],
        [_mat("ElasticIsotropic", 1, (1.0, 0.3, 0.0))],
    )
    cols = {
        "stress_xx": np.array([[10.0, 10.0]]),
        "stress_yy": np.array([[0.0, 0.0]]),
        "stress_zz": np.array([[np.nan, 5.0]]),   # gp0 unavailable, gp1 recorded
    }
    ok = pr.inject_out_of_plane(cols, np.array([1, 2]), prefix="stress", model=model)
    assert ok
    # gp0 reconstructed = 0.3·10 = 3; gp1 keeps the recorded 5.
    np.testing.assert_allclose(cols["stress_zz"], [[3.0, 5.0]])


# ---------------------------------------------------------------------
# A recorded σ_zz: finite is silent, NaN names the material
# ---------------------------------------------------------------------

def _recorded_zz_model():
    return _model(
        [_elem("LadrunoLST", (1,), fem_eid=1)],
        [_mat("LadrunoJ2", 1, (1.333e8, 8e7, 1.2e5))],
    )


def test_recorded_finite_zz_raises_no_warning():
    """A genuinely recorded σ_zz is the answer — nothing to report."""
    cols = {"stress_xx": np.array([[10.0]]), "stress_yy": np.array([[2.0]]),
            "stress_zz": np.array([[7.0]])}
    with warnings.catch_warnings():
        warnings.simplefilter("error", pr.OutOfPlaneRecoveryWarning)
        assert pr.inject_out_of_plane(
            cols, np.array([1]), prefix="stress",
            model=_recorded_zz_model(),
        ) is False


def test_recorded_nan_zz_warns_about_the_material_not_the_model():
    """A NaN σ_zz means ``NDMaterial::getStressZZ`` had no override — the
    element and its idealization parsed fine.  Pointing the user at
    ``plane=`` / ``nu=`` (the unclassifiable-element remedy) would send
    them the wrong way, so the message must be a different one."""
    cols = {"stress_xx": np.array([[10.0]]), "stress_yy": np.array([[0.0]]),
            "stress_zz": np.array([[np.nan]])}
    with pytest.warns(pr.OutOfPlaneRecoveryWarning) as caught:
        pr.inject_out_of_plane(
            cols, np.array([1]), prefix="stress", model=_recorded_zz_model(),
        )
    messages = [str(w.message) for w in caught]
    assert len(messages) == 1
    assert "getStressZZ" in messages[0]
    assert "could not be classified" not in messages[0]


def test_recorded_nan_zz_warning_fires_once():
    """Same dedupe contract as the unrecovered warning — the viewer
    re-reads every frame."""
    model = _recorded_zz_model()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(4):
            pr.inject_out_of_plane(
                {"stress_xx": np.array([[10.0]]),
                 "stress_yy": np.array([[0.0]]),
                 "stress_zz": np.array([[np.nan]])},
                np.array([1]), prefix="stress", model=model,
            )
    assert sum(
        issubclass(w.category, pr.OutOfPlaneRecoveryWarning) for w in caught
    ) == 1


# ---------------------------------------------------------------------
# #2923: the cache key carries the model, not only the mesh
# ---------------------------------------------------------------------
# ``snapshot_id`` hashes the mesh alone, so one mesh run as plane strain
# and then as plane stress shares it. Keyed on it, the second model read
# the first model's plane map and its warning was deduped away.

_SID = "same-mesh-snapshot"

# (model_hash of the first model, of the second): distinct content
# hashes; no hash on either; and the in-memory compose path, where
# model_hash is the snapshot_id itself and so names no bridge zone.
_HASH_PAIRS = pytest.mark.parametrize(
    "hashes", [("hash-a", "hash-b"), (None, None), (_SID, _SID)],
    ids=["model_hash", "no_model_hash", "model_hash_is_snapshot"],
)


def _model_on(mhash, elements, materials, *, sid=_SID):
    return _Stub(
        snapshot_id=sid,
        lineage=SimpleNamespace(model_hash=mhash),
        elements=lambda: elements,
        materials=lambda family=None: materials,
    )


def _oop_warnings(caught):
    return [w for w in caught
            if issubclass(w.category, pr.OutOfPlaneRecoveryWarning)]


@_HASH_PAIRS
def test_same_mesh_other_plane_reads_its_own_map(hashes):
    strain = _model_on(hashes[0], [_elem("quad", (0.5, "PlaneStrain", 1), 1)],
                       [_mat("ElasticIsotropic", 1, (1.0, 0.2, 0.0))])
    stress = _model_on(hashes[1], [_elem("quad", (0.5, "PlaneStress", 1), 1)],
                       [_mat("ElasticIsotropic", 1, (1.0, 0.3, 0.0))])
    assert pr.plane_recovery_map(strain) == {1: ("PlaneStrain", 0.2)}
    assert pr.plane_recovery_map(stress) == {1: ("PlaneStress", 0.3)}

    # σ_zz = ν(σ_xx+σ_yy) under plane strain, exactly 0 under plane stress.
    cols = _stress_cols([10.0], [0.0])
    pr.inject_out_of_plane(cols, np.array([1]), prefix="stress", model=stress)
    np.testing.assert_allclose(cols["stress_zz"], [[0.0]])
    cols = _stress_cols([10.0], [0.0])
    pr.inject_out_of_plane(cols, np.array([1]), prefix="stress", model=strain)
    np.testing.assert_allclose(cols["stress_zz"], [[2.0]])


@_HASH_PAIRS
def test_second_model_on_same_mesh_still_warns(hashes):
    known = _model_on(hashes[0], [_elem("quad", (0.5, "PlaneStrain", 1), 1)],
                      [_mat("ElasticIsotropic", 1, (1.0, 0.2, 0.0))])
    unknown = _model_on(hashes[1], [_elem("SomeFutureTri9", (1,), 1)], [])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pr.inject_out_of_plane(_stress_cols([10.0], [0.0]), np.array([1]),
                               prefix="stress", model=known)
        cols = _stress_cols([10.0], [0.0])
        injected = pr.inject_out_of_plane(cols, np.array([1]),
                                          prefix="stress", model=unknown)
    hits = _oop_warnings(caught)
    assert len(hits) == 1 and "SomeFutureTri9" in str(hits[0].message)
    assert injected is False and "stress_zz" not in cols


@_HASH_PAIRS
def test_same_warning_situation_fires_once_per_model(hashes):
    """Dedupe is per model: two models in the same situation each warn."""
    a = _model_on(hashes[0], [_elem("SomeFutureTri9", (1,), 1)], [])
    b = _model_on(hashes[1], [_elem("SomeFutureTri9", (1,), 1)], [])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for model in (a, b, a, b):
            pr.inject_out_of_plane(_stress_cols([10.0], [0.0]), np.array([1]),
                                   prefix="stress", model=model)
    assert len(_oop_warnings(caught)) == 2


def test_brokers_over_one_archive_share_one_entry():
    """Same snapshot_id and model_hash is the same content: one map, one
    warning, however many broker objects read it."""
    records = ([_elem("SomeFutureTri9", (1,), 1)], [])
    a, b = _model_on("hash-a", *records), _model_on("hash-a", *records)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for model in (a, b):
            pr.inject_out_of_plane(_stress_cols([10.0], [0.0]), np.array([1]),
                                   prefix="stress", model=model)
    assert len(_oop_warnings(caught)) == 1
    assert pr._cache_key(a) == pr._cache_key(b)
    assert len(pr._CACHE) == 1


# ---------------------------------------------------------------------
# #2931: an identity key lives exactly as long as its model
# ---------------------------------------------------------------------
# A model with no usable model_hash is keyed by id(model). One
# weakref.finalize per model purges its entries when it is collected; the
# 8-model LRU it replaced rebuilt every map once 9+ such models were read
# in turn, and kept up to 8 closed models resident.

_UNKNOWN = [_elem("SomeFutureTri9", (1,), 1)]


def _counted(model):
    """``model`` with its map builds counted: ``materials()`` is read only
    when the plane map is (re)built, never on the warning path."""
    builds = []
    model.materials = lambda family=None: builds.append(1) or ()
    return model, builds


def _read(model):
    pr.inject_out_of_plane(_stress_cols([10.0], [0.0]), np.array([1]),
                           prefix="stress", model=model)


def test_many_identity_models_build_each_map_once():
    """F1: twelve live id-keyed models read in turn, four times over. Each
    map is built once and each due warning fires once (the LRU of 8 built
    48 maps and fired 48 warnings here)."""
    models = [_counted(_model_on(None, _UNKNOWN, [])) for _ in range(12)]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(4):
            for model, _builds in models:
                _read(model)
    assert [len(builds) for _model, builds in models] == [1] * 12
    assert len(_oop_warnings(caught)) == 12


def test_collected_model_leaves_nothing_behind():
    """F2: once a model is deleted and collected, its map and its warning
    dedupe are gone, and nothing in the module kept it alive."""
    model = _model_on(None, _UNKNOWN, [])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pr.OutOfPlaneRecoveryWarning)
        _read(model)
    key = pr._cache_key(model)
    assert key == ("id", id(model)) and key in pr._CACHE
    assert [w for w in pr._WARNED if w[0] == key]
    ref = weakref.ref(model)
    del model
    gc.collect()
    assert ref() is None
    assert key not in pr._CACHE
    assert not [w for w in pr._WARNED if w[0] == key]
    assert key not in pr._FINALIZERS


def test_recycled_id_never_returns_a_stale_map():
    """An entry under this id with no live finalizer belonged to a dead
    model whose id CPython recycled; it must not be served."""
    model = _model_on(None, [_elem("quad", (0.5, "PlaneStress", 1), 1)],
                      [_mat("ElasticIsotropic", 1, (1.0, 0.3, 0.0))])
    stale = ("id", id(model))
    pr._CACHE[stale] = {1: ("PlaneStrain", 0.2)}
    pr._WARNED.add((stale, "stress", 1, 0, ("SomeFutureTri9",)))
    assert pr.plane_recovery_map(model) == {1: ("PlaneStress", 0.3)}
    assert not [w for w in pr._WARNED if w[0] == stale]


def test_same_model_read_many_times_has_one_finalizer():
    model = _model_on(None, _UNKNOWN, [])
    assert weakref.getweakrefcount(model) == 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pr.OutOfPlaneRecoveryWarning)
        for _ in range(3):
            _read(model)
            pr.plane_recovery_map(model)
    assert weakref.getweakrefcount(model) == 1


def test_model_hash_key_registers_no_finalizer():
    """The content-hash path is unchanged: no identity, no finalizer."""
    model = _model_on("hash-a", _UNKNOWN, [])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pr.OutOfPlaneRecoveryWarning)
        _read(model)
    assert pr._cache_key(model) == ("model_hash", _SID, "hash-a")
    assert weakref.getweakrefcount(model) == 0


def test_unweakrefable_model_is_rebuilt_and_never_filed():
    """A model that cannot be weakly referenced is never keyed by a bare
    id(): its map is rebuilt and its warning fires on every read."""
    model, builds = _counted(SimpleNamespace(
        snapshot_id=_SID, lineage=None, elements=lambda: _UNKNOWN))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(3):
            _read(model)
    assert len(builds) == 3 and len(_oop_warnings(caught)) == 3
    assert pr._cache_key(model) is pr._UNCACHED
    assert not pr._CACHE and not pr._WARNED
    assert ("id", id(model)) not in pr._FINALIZERS


class _CyclicOwner:
    """Holds a model in a reference cycle, like a Results <-> composite
    pair: only the cycle collector frees it, so its model's finalizer runs
    at whatever allocation starts a collection."""

    def __init__(self, model):
        self.model, self.me = model, self


def test_purge_survives_a_finalizer_firing_mid_snapshot():
    """#2931 review F1: a collection that starts inside ``_purge``'s scan of
    ``_WARNED`` runs other models' finalizers, which shrink ``_WARNED``.
    The scan must not raise ``Set changed size during iteration``.

    The collection is forced: the gen-0 threshold is set ``offset``
    allocations ahead, swept so it lands inside the scan. The bare
    ``tuple(_WARNED)`` snapshot fails here on CPython 3.10.11 and 3.11.15
    (CI's interpreter) at offset 3. From 3.12, collections run only at
    eval-breaker points, never inside a C-level iteration, so there this
    test can only pass.
    """
    old_threshold = gc.get_threshold()
    was_enabled = gc.isenabled()
    try:
        for offset in range(40):
            gc.collect()
            pr._WARNED.clear()
            gc.disable()
            for _ in range(6):
                model = _Stub()
                pr._WARNED.add((pr._cache_key(model), "stress", 1, 0, ()))
                _CyclicOwner(model)
            del model
            gc.set_threshold(gc.get_count()[0] + offset, 1000, 1000)
            gc.enable()
            pr._purge(("id", -1))  # no model has id -1: a pure scan
            gc.set_threshold(*old_threshold)
            gc.collect()
            assert not pr._WARNED, offset  # every finalizer purged its own
    finally:
        gc.set_threshold(*old_threshold)
        if was_enabled:
            gc.enable()
        else:
            gc.disable()


_FIXTURES =Path(__file__).resolve().parents[1] / "apeGmshViewer" / "fixtures"


def _von_mises_max(stem):
    """Max von Mises of a viewer fixture, and its out-of-plane warnings."""
    from apeGmsh.opensees import OpenSeesModel
    from apeGmsh.results import Results

    model = OpenSeesModel.from_h5(str(_FIXTURES / f"{stem}.h5"))
    with Results.from_native(str(_FIXTURES / f"{stem}.results.h5"),
                             model=model) as results:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            slab = results.elements.gauss.get(component="von_mises_stress")
    return float(np.nanmax(slab.values)), len(_oop_warnings(caught))


def test_viewer_fixture_pair_is_order_independent():
    """#2923's reproducer: elem_mixed and extrap_plane share a mesh
    snapshot. extrap_plane alone reads 144.599 and warns; read after
    elem_mixed it read 141.086 with no warning."""
    alone = _von_mises_max("extrap_plane")
    pr._CACHE.clear()
    pr._WARNED.clear()
    _von_mises_max("elem_mixed")
    after = _von_mises_max("extrap_plane")
    assert alone[0] == pytest.approx(144.599, abs=1e-3)
    assert alone[1] == 1
    assert after == alone


def test_brokers_are_weakly_referenceable_and_unchanged():
    """Every broker that reaches the cache key can carry a finalizer:
    OpenSeesModel (from_h5 and the compose path share the class) through
    its hand-added ``__weakref__`` slot, FEMData natively. The slot changes
    nothing else: still slotted, frozen, and compared field by field."""
    from apeGmsh.opensees import OpenSeesModel

    model = OpenSeesModel.from_h5(str(_FIXTURES / "extrap_plane.h5"))
    assert weakref.ref(model)() is model
    assert weakref.ref(model.fem)() is model.fem
    assert not hasattr(model, "__dict__")
    assert OpenSeesModel.__slots__ == tuple(
        f.name for f in dataclasses.fields(OpenSeesModel))
    with pytest.raises(dataclasses.FrozenInstanceError):
        model._ndm = 3
    dup = copy.copy(model)
    assert dup is not model and dup == model
    assert OpenSeesModel.__hash__ is not object.__hash__
