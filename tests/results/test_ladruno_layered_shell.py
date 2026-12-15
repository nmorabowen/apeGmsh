"""Layered ASDShellQ4 + LadrunoIMKBeam channels of a ``recorder ladruno`` file.

Fixture: ``tests/fixtures/ladruno/layered_shell_imk.ladruno`` (generator:
``_generate_fixtures.py::_layered_shell_imk``, a real Ladruno-fork run), a
2x2 wall of layered ASDShellQ4 (ASDConcrete3D -implex concrete layers 0, 2,
4 and PlateRebar ASDSteel1D layers 1, 3) in the x-z plane, plus one
LadrunoIMKBeam column whose base hinge yields.

Every expected value is decoded here straight from the bucket's DATA and
COLUMN_MAP with h5py, independently of the reader.
"""
from __future__ import annotations

import shutil
import warnings
from pathlib import Path

import h5py
import numpy as np
import pytest

from apeGmsh.results import Results

FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "fixtures" / "ladruno" / "layered_shell_imk.ladruno"
)
_ON_EL = "MODEL_STAGE[1]/RESULTS/ON_ELEMENTS"
_SHELL = "203-ASDShellQ4[201:0:0]"
_IMK = "33003-LadrunoIMKBeam[1:0:0]"


@pytest.fixture(scope="module")
def results() -> Results:
    return Results.from_ladruno(str(FIXTURE))


def _raw(token: str, key: str = _SHELL):
    with h5py.File(FIXTURE, "r") as f:
        b = f[f"{_ON_EL}/{token}/{key}"]
        cm = b["COLUMN_MAP"]
        return (
            np.asarray(b["DATA"][...], dtype=np.float64),
            np.asarray(b["ID"][...]).ravel().astype(np.int64),
            np.asarray(cm["GAUSS_ID"][...]).ravel(),
            np.asarray(cm["NUM_COMP"][...]).ravel(),
            np.asarray(cm["MULTIPLICITY"][...]).ravel(),
        )


def _decode_layers(token: str, comp: int) -> dict[tuple[int, int, int], np.ndarray]:
    """``(element_id, gp, layer) -> (T,)`` for component ``comp`` of a
    per-layer bucket, walking COLUMN_MAP's runs (MULTIPLICITY layers of
    NUM_COMP columns each)."""
    data, ids, gauss, ncomp, mult = _raw(token)
    out: dict[tuple[int, int, int], np.ndarray] = {}
    for e_row, eid in enumerate(ids):
        col, layer, last_gp = 0, 0, None
        for g, nc, m in zip(gauss, ncomp, mult):
            if g != last_gp:
                layer, last_gp = 0, g
            for _ in range(int(m)):
                if nc:
                    out[(int(eid), int(g), layer)] = data[:, e_row, col + comp]
                col += int(nc)
                layer += 1
    return out


# ── 1. shell resultants / generalized strains at the Gauss points ───────


@pytest.mark.parametrize("component, token, k", [
    ("membrane_force_xx", "section.force", 0),
    ("membrane_force_xy", "section.force", 2),
    ("bending_moment_yy", "section.force", 4),
    ("transverse_shear_yz", "section.force", 7),
    ("membrane_strain_xx", "section.deformation", 0),
    ("curvature_xy", "section.deformation", 5),
])
def test_shell_resultants_match_raw_columns(results, component, token, k):
    assert component in results.elements.gauss.available_components()
    slab = results.elements.gauss.get(component=component)
    data, ids, gauss, ncomp, _ = _raw(token)
    assert set(ncomp.tolist()) == {8}
    row_of = {int(e): i for i, e in enumerate(ids)}
    # A GaussSlab lists each element's GPs in the recorded order.
    seen: dict[int, int] = {}
    for j, eid in enumerate(slab.element_index.tolist()):
        gp = seen.get(eid, 0)
        seen[eid] = gp + 1
        np.testing.assert_allclose(
            slab.values[:, j], data[:, row_of[eid], 8 * gp + k],
        )
    assert set(seen.values()) == {4}


# ── 2. per-layer material responses ─────────────────────────────────────


@pytest.mark.parametrize("component, token, k", [
    ("damage_tension", "material.fiber.damage", 0),
    ("damage_compression", "material.fiber.damage", 1),
    ("crack_width", "material.fiber.crackWidth", 0),
    ("crack_c1_x", "material.fiber.crackPattern", 0),
    ("crack_c2_z", "material.fiber.crackPattern", 5),
    ("implex_error", "material.fiber.implexError", 0),
])
def test_layer_response_matches_raw_columns(results, component, token, k):
    assert component in results.elements.layers.available_components()
    slab = results.elements.layers.get(component=component)
    expected = _decode_layers(token, k)
    got = {
        (int(e), int(g), int(lay)): slab.values[:, j]
        for j, (e, g, lay) in enumerate(zip(
            slab.element_index, slab.gp_index, slab.layer_index,
        ))
    }
    assert got.keys() == expected.keys()
    for key, v in expected.items():
        np.testing.assert_allclose(got[key], v)


def test_concrete_only_responses_skip_the_rebar_layers(results):
    dmg = results.elements.layers.get(component="damage_tension")
    assert sorted(set(dmg.layer_index.tolist())) == [0, 2, 4]
    # implexError ("Error") is written by the steel layers too.
    err = results.elements.layers.get(component="implex_error")
    assert sorted(set(err.layer_index.tolist())) == [0, 1, 2, 3, 4]
    # Thickness comes from the section's layer table.
    t = dict(zip(dmg.layer_index.tolist(), dmg.thickness.tolist()))
    assert t == pytest.approx({0: 0.08, 2: 0.04, 4: 0.08})
    assert float(np.nanmax(dmg.values)) > 0.5      # the wall base cracks


def _rewrite_crack_width(path: Path, nc, mult, cols_per_gp) -> np.ndarray:
    """Rewrite the crackWidth bucket's COLUMN_MAP into runs; return DATA."""
    with h5py.File(path, "r+") as f:
        b = f[f"{_ON_EL}/material.fiber.crackWidth/{_SHELL}"]
        cm = b["COLUMN_MAP"]
        n_gp = 4
        gauss = np.repeat(np.arange(n_gp), len(nc))
        entries = gauss.size
        for name, vals in (
            ("GAUSS_ID", gauss),
            ("NUM_COMP", np.tile(nc, n_gp)),
            ("MULTIPLICITY", np.tile(mult, n_gp)),
            ("FIBER_ID", np.full(entries, -1)),
            ("SECTION_TAG", np.full(entries, -1)),
            ("LEVELS", np.full(entries, 4)),
        ):
            del cm[name]
            cm.create_dataset(name, data=vals.reshape(-1, 1).astype(np.int32))
        names = "\n".join(("cw" if c else "") for c in np.tile(nc, n_gp))
        cm.attrs["COMP_NAMES"] = np.bytes_(names)
        t, n_e = b["DATA"].shape[:2]
        data = np.arange(t * n_e * n_gp * cols_per_gp, dtype=np.float64)
        data = data.reshape(t, n_e, n_gp * cols_per_gp)
        del b["DATA"]
        b.create_dataset("DATA", data=data)
        b.attrs["NUM_COLUMNS"] = np.array([data.shape[2]], dtype=np.int32)
    return data


@pytest.mark.parametrize("nc, mult, layers", [
    # one zero-width run of three layers between two carrying layers
    ([1, 0, 1], [1, 3, 1], [0, 4]),
    # carrying runs of two layers (MULTIPLICITY > 1 with data)
    ([1, 0, 1], [2, 1, 2], [0, 1, 3, 4]),
])
def test_layer_runs_expand_by_multiplicity(tmp_path, nc, mult, layers):
    path = tmp_path / "runs.ladruno"
    shutil.copy(FIXTURE, path)
    data = _rewrite_crack_width(path, nc, mult, len(layers))
    slab = Results.from_ladruno(str(path)).elements.layers.get(
        component="crack_width",
    )
    with h5py.File(path, "r") as f:
        ids = np.asarray(f[f"{_ON_EL}/material.fiber.crackWidth/{_SHELL}/ID"][...]).ravel()
    row_of = {int(e): i for i, e in enumerate(ids)}
    assert sorted(set(slab.layer_index.tolist())) == layers
    for j, (e, g, lay) in enumerate(zip(
        slab.element_index, slab.gp_index, slab.layer_index,
    )):
        col = int(g) * len(layers) + layers.index(int(lay))
        np.testing.assert_array_equal(
            slab.values[:, j], data[:, row_of[int(e)], col],
        )


def test_missing_section_table_warns_and_reads_nan_thickness(tmp_path):
    from apeGmsh.results.readers._ladruno_element_io import (
        LayerThicknessUnknownWarning,
    )
    path = tmp_path / "nosec.ladruno"
    shutil.copy(FIXTURE, path)
    with h5py.File(path, "r+") as f:
        del f["MODEL_STAGE[1]/MODEL/SECTION_ASSIGNMENTS"]
    r = Results.from_ladruno(str(path))
    with pytest.warns(LayerThicknessUnknownWarning):
        slab = r.elements.layers.get(component="damage_tension")
    assert np.isnan(slab.thickness).all()
    assert slab.values.size


# ── 3. LadrunoIMKBeam hinges: one station per end ───────────────────────


@pytest.mark.parametrize("component, token, cols", [
    ("hinge_rotation_z", "hingeRotation", (0, 1)),
    ("hinge_rotation_y", "hingeRotation", (2, 3)),
    ("hinge_moment_z", "hingeMoment", (0, 1)),
    ("hinge_moment_y", "hingeMoment", (2, 3)),
    ("chord_rotation_z", "basicDeformation", (1, 2)),
    ("chord_rotation_y", "basicDeformation", (3, 4)),
])
def test_hinge_stations_are_the_two_ends(results, component, token, cols):
    assert component in results.elements.line_stations.available_components()
    slab = results.elements.line_stations.get(component=component, ids=[100])
    data, ids, *_ = _raw(token, _IMK)
    assert ids.tolist() == [100]
    np.testing.assert_array_equal(slab.station_natural_coord, [-1.0, 1.0])
    np.testing.assert_allclose(slab.values[:, 0], data[:, 0, cols[0]])
    np.testing.assert_allclose(slab.values[:, 1], data[:, 0, cols[1]])


def test_base_hinge_yields(results):
    m = results.elements.line_stations.get(component="hinge_moment_z", ids=[100])
    th = results.elements.line_stations.get(component="hinge_rotation_z", ids=[100])
    # Steel01 hinge: Fy = 50 at the fixed base (end i), the top stays elastic.
    assert abs(m.values[-1, 0]) == pytest.approx(50.3, abs=0.5)
    assert abs(th.values[-1, 0]) > 1e-3
    assert abs(th.values[-1, 1]) < 1e-9


# ── 4. every listed component reads ─────────────────────────────────────


@pytest.mark.parametrize("composite", ["gauss", "layers", "line_stations"])
def test_every_available_component_reads(results, composite):
    comp = getattr(results.elements, composite)
    names = comp.available_components()
    assert names
    for name in names:
        slab = comp.get(component=name)
        assert slab.values.size, name


# ── 5. layered crack map ────────────────────────────────────────────────


def test_layer_crack_map_faces_sit_on_the_wall_faces(results):
    from apeGmsh.results._layer_cracks import layer_crack_map

    cm = layer_crack_map(results, step=-1)
    assert cm.n_segments > 0
    assert set(np.unique(cm.face).tolist()) == {-1, 1}
    # Each face draws its own outer concrete layer.
    assert set(cm.layer[cm.face == -1].tolist()) == {0}
    assert set(cm.layer[cm.face == 1].tolist()) == {4}
    mid = cm.segments.mean(axis=1)
    # The wall lies in y = 0; the faces are lifted half the concrete
    # thickness (0.08 + 0.04 + 0.08) / 2 = 0.1 off it, on opposite sides.
    y_plus = np.unique(np.round(mid[cm.face == 1, 1], 9))
    y_minus = np.unique(np.round(mid[cm.face == -1, 1], 9))
    assert y_plus.size == 1 and y_minus.size == 1
    assert abs(y_plus[0]) == pytest.approx(0.1)
    assert y_plus[0] == pytest.approx(-y_minus[0])
    # A segment runs along the crack: across its in-plane normal.
    d = cm.segments[:, 1] - cm.segments[:, 0]
    np.testing.assert_allclose(np.einsum("ij,ij->i", d, cm.normal), 0, atol=1e-9)
    assert np.allclose(d[:, 1], 0)
    assert (cm.opening > 0).all()


def test_layer_crack_map_selects_faces_and_layers(results):
    from apeGmsh.results._layer_cracks import layer_crack_map

    both = layer_crack_map(results, step=-1)
    plus = layer_crack_map(results, step=-1, face="plus")
    assert plus.n_segments == int((both.face == 1).sum())
    inner = layer_crack_map(results, step=-1, layers=[2])
    assert set(inner.layer.tolist()) <= {2}
    assert (inner.face == 0).all()
    wide = layer_crack_map(results, step=-1, min_opening=float(both.opening.max()))
    assert wide.n_segments <= 2


def test_plot_layer_cracks_draws(results):
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ax = results.plot.layer_cracks(plane="xz", deform=4.0)
    assert len(ax.collections) >= 1
    ax2 = results.plot.layer_cracks(plane="xz", color_by="opening", face="plus")
    assert ax2 is not None
    plt.close("all")


def test_layer_crack_map_refuses_without_crack_vectors(tmp_path):
    from apeGmsh.results._layer_cracks import layer_crack_map

    path = tmp_path / "nocrack.ladruno"
    shutil.copy(FIXTURE, path)
    with h5py.File(path, "r+") as f:
        del f[f"{_ON_EL}/material.fiber.crackPattern"]
    with pytest.raises(RuntimeError, match="crackPattern"):
        layer_crack_map(Results.from_ladruno(str(path)))


def test_fixture_is_quiet_to_read(results):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        results.elements.layers.get(component="crack_width")
        results.elements.line_stations.get(component="hinge_moment_z")


def test_von_mises_shell_takes_the_layered_depth_from_the_file(results):
    # No model.h5: the depth is the section table's layer sum,
    # 0.08 + 0.002 + 0.04 + 0.002 + 0.08 = 0.204.
    auto = results.elements.gauss.get(component="von_mises_shell")
    explicit = results.elements.gauss.get(
        component="von_mises_shell", thickness=0.204,
    )
    np.testing.assert_allclose(auto.values, explicit.values)
