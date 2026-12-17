"""Stills and launchers on apeGmshViewer (V5; ``apeGmsh.results._app_stills``).

Every still verb draws one ``apegmsh-view/1`` spec through
``agent_view.render_stills``, and every launcher starts the app through
``agent_view.open_in_app``. No app runs here: a fake ``render_stills``
records each spec and writes a stand-in PNG per shot, and a fake
``open_in_app`` records the file it was handed. The ``.ladruno`` shots
themselves are pinned by ``tests/results/test_app_plate_stills.py``,
``test_stills_gauss_components_v2.py`` and ``tests/assess/test_assess_figures_v2.py``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import apeGmsh.agent_view as agent_view
from apeGmsh.results import Results
from apeGmsh.results import _app_stills as stills


@pytest.fixture
def demo_results() -> Results:
    return Results.demo(n_steps=2, n_elements=2)


@pytest.fixture
def fake_app(monkeypatch: pytest.MonkeyPatch) -> dict:
    """``render_stills`` without the app: it reads back the model file it is
    handed while that still exists, and writes one stand-in PNG per shot."""
    import h5py

    seen: dict = {"specs": [], "node_counts": []}

    def _fake(spec, out, **kwargs):
        seen["specs"].append(json.loads(json.dumps(spec)))
        with h5py.File(spec["files"]["model"], "r") as f:
            seen["node_counts"].append(int(f["nodes"]["ids"].shape[0]))
        out = Path(out)
        out.mkdir(parents=True)
        shots = []
        for shot in spec["shots"]:
            (out / f"{shot['name']}.png").write_bytes(b"png")
            shots.append({"name": shot["name"], "status": "ok", "png": f"{shot['name']}.png"})
        return {"shots": shots}

    monkeypatch.setattr(agent_view, "render_stills", _fake)
    monkeypatch.delenv("APEGMSH_SKIP_VIEWER", raising=False)
    return seen


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch) -> list:
    """``open_in_app`` without the app: records the file and its size."""
    calls: list = []

    def _fake(path):
        p = Path(path)
        calls.append((p, p.stat().st_size if p.is_file() else None))
        return "proc"

    monkeypatch.setattr(agent_view, "open_in_app", _fake)
    monkeypatch.delenv("APEGMSH_SKIP_VIEWER", raising=False)
    return calls


# =====================================================================
# The skip
# =====================================================================


def test_skip_viewer_results_render_writes_nothing(demo_results, tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("APEGMSH_SKIP_VIEWER", "1")
    out = tmp_path / "missing" / "uz.png"
    assert demo_results.render(out, view="contour") is None
    assert not (tmp_path / "missing").exists()
    assert "[skip viewer] APEGMSH_SKIP_VIEWER set" in capsys.readouterr().out


def test_skip_viewer_fem_render_writes_nothing(demo_results, tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("APEGMSH_SKIP_VIEWER", "1")
    out = tmp_path / "mesh.png"
    assert demo_results.fem.render(out) is None
    assert not out.exists()
    assert "[skip viewer] APEGMSH_SKIP_VIEWER set" in capsys.readouterr().out


def test_skip_viewer_render_pack_returns_empty(demo_results, tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("APEGMSH_SKIP_VIEWER", "1")
    dest = tmp_path / "pack"
    assert demo_results.render_pack(dest) == ()
    assert not dest.exists()
    assert "[skip viewer] APEGMSH_SKIP_VIEWER set" in capsys.readouterr().out


@pytest.mark.parametrize("view", ["mesh", "contour", "deformed"])
def test_closed_views_accepted_under_skip(demo_results, tmp_path, monkeypatch, view) -> None:
    monkeypatch.setenv("APEGMSH_SKIP_VIEWER", "1")
    assert demo_results.render(tmp_path / f"{view}.png", view=view) is None


def test_skip_viewer_launchers_start_nothing(demo_results, monkeypatch, capsys) -> None:
    monkeypatch.setenv("APEGMSH_SKIP_VIEWER", "1")
    monkeypatch.setattr(agent_view, "open_in_app", lambda p: pytest.fail("the app was started"))
    assert demo_results.viewer() is None
    assert demo_results.fem.viewer() is None
    assert "[skip viewer]" in capsys.readouterr().out


# =====================================================================
# The closed token sets, refused before any app runs
# =====================================================================


@pytest.mark.parametrize("view", ["poster", "setup", "contour "])
def test_closed_view_set(demo_results, tmp_path, monkeypatch, view) -> None:
    monkeypatch.setenv("APEGMSH_SKIP_VIEWER", "1")
    with pytest.raises(ValueError, match="view must be one of"):
        demo_results.render(tmp_path / "x.png", view=view)


@pytest.mark.parametrize("camera", ["iso ", "front", "camera"])
def test_closed_camera_set(demo_results, tmp_path, monkeypatch, camera) -> None:
    monkeypatch.setenv("APEGMSH_SKIP_VIEWER", "1")
    with pytest.raises(ValueError, match="camera must be one of"):
        demo_results.render(tmp_path / "x.png", camera=camera)


def test_bad_deform_raises(demo_results, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("APEGMSH_SKIP_VIEWER", "1")
    with pytest.raises(ValueError, match="deform must be"):
        demo_results.render(tmp_path / "x.png", deform="auto")


def test_reactions_view_is_refused(demo_results, tmp_path, monkeypatch) -> None:
    """Parity plan G1: no reactions still; the refusal names the nodal contour."""
    monkeypatch.setenv("APEGMSH_SKIP_VIEWER", "1")
    with pytest.raises(ValueError, match="reaction_force"):
        demo_results.render(tmp_path / "r.png", view="reactions")


def test_step_out_of_range_raises(demo_results, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("APEGMSH_SKIP_VIEWER", "1")
    for step in (99, -99):
        with pytest.raises(ValueError, match="out of range"):
            demo_results.render(tmp_path / "x.png", step=step)
    assert demo_results.render(tmp_path / "neg.png", step=-1) is None


def test_module_helpers_match_public_tokens() -> None:
    assert stills._VIEWS == frozenset({"mesh", "contour", "deformed", "reactions"})
    assert stills._CAMERAS == frozenset({"iso", "xy", "xz", "yz"})
    assert stills._require_deform(2.0) == ("displacement", 2.0)
    assert stills._require_deform(("velocity", 0.5)) == ("velocity", 0.5)
    assert stills._require_deform(None) is None


def test_no_fem_render_pack(demo_results) -> None:
    assert not hasattr(demo_results.fem, "render_pack")


# =====================================================================
# ADR 0094 Amendment 3: the planar camera default
# =====================================================================

_PLANAR = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [3.0, 4.0, 0.0], [0.0, 4.0, 0.0]])
_SOLID = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [3.0, 4.0, 0.0], [0.0, 4.0, 5.0]])


@pytest.mark.parametrize("coords, expected", [(_PLANAR, "xy"), (_SOLID, "iso")])
def test_resolve_camera_default(coords, expected) -> None:
    assert stills._resolve_camera(None, coords) == expected
    assert stills._resolve_camera("iso", coords) == "iso"


# =====================================================================
# fem.render / g.mesh.render: one mesh shot of a temporary model.h5 (G7, R1)
# =====================================================================


def test_fem_render_goes_through_a_temporary_model_h5(demo_results, tmp_path, fake_app) -> None:
    fem = demo_results.fem
    out = tmp_path / "figs" / "mesh.png"
    assert fem.render(out, camera="yz", window_size=(320, 240)) == out and out.is_file()
    (spec,) = fake_app["specs"]
    assert spec["spec"] == "apegmsh-view/1"
    assert set(spec["files"]) == {"model"}
    assert spec["size"] == [320, 240]
    assert spec["shots"] == [{"name": "mesh", "camera": "+x"}]
    assert fake_app["node_counts"] == [len(fem.nodes.ids)]
    assert not Path(spec["files"]["model"]).exists()


def test_fem_render_planar_default_is_top(demo_results, tmp_path, fake_app) -> None:
    """R3: camera=None is xy for a planar model, which the app calls top."""
    from apeGmsh.results._geometry import is_planar

    fem = demo_results.fem
    fem.render(tmp_path / "m.png")
    expected = "top" if is_planar(fem.nodes.coords) else "iso"
    assert fake_app["specs"][-1]["shots"][0]["camera"] == expected


def test_fem_render_skip_env_never_runs_the_app(demo_results, tmp_path, fake_app, monkeypatch) -> None:
    monkeypatch.setenv("APEGMSH_SKIP_VIEWER", "1")
    assert demo_results.fem.render(tmp_path / "m.png") is None
    assert fake_app["specs"] == []


def _plate_session():
    from apeGmsh import apeGmsh

    g = apeGmsh(model_name="app_stills_plate", verbose=False, _artifacts=False)
    g.begin()
    g.model.geometry.add_rectangle(0.0, 0.0, 0.0, 2.0, 1.0, label="plate")
    g.mesh.structured.set_transfinite("plate", n=(3, 2))
    g.mesh.generation.generate(dim=2)
    return g


def test_mesh_render_and_viewer_go_through_the_fem_snapshot(tmp_path, fake_app, opened) -> None:
    g = _plate_session()
    try:
        n_nodes = len(g.mesh.queries.get_fem_data().nodes.ids)
        out = tmp_path / "mesh.png"
        assert g.mesh.render(out) == out and out.is_file()
        assert fake_app["node_counts"] == [n_nodes]
        assert fake_app["specs"][0]["shots"] == [{"name": "mesh", "camera": "iso"}]
        assert g.mesh.viewer() == "proc"
    finally:
        g.end()
    ((model, size),) = opened
    assert model.name == "app_stills_plate.h5" and size
    import h5py

    with h5py.File(model, "r") as f:
        assert int(f["nodes"]["ids"].shape[0]) == n_nodes


# =====================================================================
# The launchers
# =====================================================================


def test_fem_viewer_opens_a_written_model_file(demo_results, opened, capsys) -> None:
    assert demo_results.fem.viewer() == "proc"
    ((model, size),) = opened
    assert model.suffix == ".h5" and size
    assert str(model) in capsys.readouterr().out


def test_results_viewer_refuses_anything_but_ladruno(tmp_path, opened) -> None:
    from tests.conftest import _open_model_from_h5
    from tests.results._x2_plate import write_plate_results as _write_plate_results

    native = _write_plate_results(tmp_path)
    with Results.from_native(native, model=_open_model_from_h5(native)) as r:
        with pytest.raises(ValueError, match=r"our viewer is ladruno only.*x2_plate\.h5"):
            r.viewer()
    assert opened == []


def test_results_viewer_opens_the_ladruno(tmp_path, opened) -> None:
    from tests.results._x2_plate import write_plate_ladruno as _write_plate_ladruno

    path = _write_plate_ladruno(tmp_path)
    with Results.from_ladruno(path) as r:
        assert r.viewer() == "proc"
    ((target, _),) = opened
    assert target == Path(path)


def test_results_viewer_needs_the_stem_model(tmp_path, opened) -> None:
    from tests.results._x2_plate import write_plate_ladruno as _write_plate_ladruno

    path = _write_plate_ladruno(tmp_path)
    with Results.from_ladruno(path) as r:
        Path(path).with_suffix(".h5").unlink()
        with pytest.raises(FileNotFoundError, match=r"plate\.h5"):
            r.viewer()
    assert opened == []


def test_open_in_app_hands_the_file_to_the_app(tmp_path, monkeypatch) -> None:
    """The app's view mode takes the file as its one positional argument."""
    exe = tmp_path / "apeGmshViewer.exe"
    exe.write_bytes(b"")
    model = tmp_path / "m.h5"
    model.write_bytes(b"h5")
    monkeypatch.setenv("APEGMSH_VIEWER", str(exe))
    seen: dict = {}

    class _Popen:
        def __init__(self, argv, **kwargs):
            seen["argv"], seen["kwargs"] = argv, kwargs

    monkeypatch.setattr(agent_view.subprocess, "Popen", _Popen)
    agent_view.open_in_app(model)
    assert seen["argv"] == [str(exe), str(model.resolve())]
    assert seen["kwargs"]["stdout"] is agent_view.subprocess.DEVNULL
    with pytest.raises(FileNotFoundError, match="no such file"):
        agent_view.open_in_app(tmp_path / "absent.h5")


def test_off_windows_the_launchers_name_the_install(monkeypatch) -> None:
    monkeypatch.setattr(agent_view.sys, "platform", "linux")
    monkeypatch.delenv("APEGMSH_VIEWER", raising=False)
    with pytest.raises(FileNotFoundError, match="Windows-only today") as e:
        agent_view.find_viewer()
    assert "npm run dist" in str(e.value)


# =====================================================================
# Removed for one release with a message
# =====================================================================


def test_model_render_is_removed_with_its_replacement() -> None:
    from apeGmsh import apeGmsh

    g = apeGmsh(model_name="removed_render", verbose=False, _artifacts=False)
    g.begin()
    try:
        assert not hasattr(g.model, "render")
        with pytest.raises(AttributeError, match=r"g\.model\.render was removed.*g\.mesh\.render"):
            g.model.render("x.png")
        with pytest.raises(AttributeError, match="no attribute 'renderr'"):
            g.model.renderr  # noqa: B018
    finally:
        g.end()
