"""``python -m apeGmsh.viewers`` — the apeGmshViewer launcher and the ``render`` door.

V5 (2026-12-16): apeGmshViewer is the only viewer and still renderer.
``python -m apeGmsh.viewers <path>`` starts the app on a ``model.h5`` or a
``.ladruno`` (beside its ``<stem>.h5``) and returns; any other file is refused
by name ("our viewer is ladruno only"). ``python -m apeGmsh.viewers render …``
draws through ``apeGmsh.agent_view.render_stills`` with one ``apegmsh-view/1``
spec (ADR 0128 slice 6). The ``app_backend`` tests replace the app with a fake
that records the spec and writes stand-in PNGs; the launcher tests replace
``open_in_app``. No window opens here.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

import apeGmsh.agent_view as agent_view
import apeGmsh.viewers.__main__ as main_mod
from apeGmsh.viewers.__main__ import main

_MAIN_PY = (
    Path(__file__).resolve().parents[2]
    / "src" / "apeGmsh" / "viewers" / "__main__.py"
)


@pytest.fixture
def opened(monkeypatch):
    """``open_in_app`` without the app: the files it was handed."""
    calls: list = []
    monkeypatch.setattr(agent_view, "open_in_app", lambda path: calls.append(Path(path)) or "proc")
    return calls


# =====================================================================
# The launcher
# =====================================================================

def test_main_opens_a_ladruno_in_the_app(ladruno_set, opened):
    assert main([str(ladruno_set)]) == 0
    assert opened == [ladruno_set]


def test_main_opens_a_model_h5_in_the_app(ladruno_set, opened):
    model = ladruno_set.with_suffix(".h5")
    assert main([str(model)]) == 0
    assert opened == [model]


def test_main_skips_under_the_env_after_checking_the_file(ladruno_set, opened, monkeypatch, capsys):
    """``APEGMSH_SKIP_VIEWER`` starts nothing, but a bad file still exits 2."""
    monkeypatch.setenv("APEGMSH_SKIP_VIEWER", "1")
    assert main([str(ladruno_set)]) == 0
    assert "[skip viewer]" in capsys.readouterr().out
    ladruno_set.with_suffix(".h5").unlink()
    assert main([str(ladruno_set)]) == 2
    assert opened == []


def test_file_named_render_h5_stays_the_launcher(ladruno_set, tmp_path, opened):
    """A model file named ``render.h5`` is not the S5 subcommand."""
    model = tmp_path / "render.h5"
    model.write_bytes(ladruno_set.with_suffix(".h5").read_bytes())
    assert main([str(model)]) == 0
    assert opened == [model]


@pytest.mark.parametrize("name", ["run.mpco", "run.results.h5"])
def test_main_refuses_every_results_source_but_ladruno(tmp_path, opened, capsys, name):
    src = tmp_path / name
    if name.endswith(".h5"):
        import h5py

        with h5py.File(src, "w") as f:
            f.create_group("stages")
    else:
        src.write_bytes(b"x")
    assert main([str(src)]) == 2
    assert "ladruno only" in capsys.readouterr().err
    assert opened == []


def test_main_ladruno_needs_its_stem_model(ladruno_set, opened, capsys):
    ladruno_set.with_suffix(".h5").unlink()
    assert main([str(ladruno_set)]) == 2
    assert "run.h5" in capsys.readouterr().err
    assert opened == []


def test_main_missing_file_returns_2(tmp_path, opened, capsys):
    assert main([str(tmp_path / "nope.h5")]) == 2
    assert "not found" in capsys.readouterr().err
    assert opened == []


def test_main_without_the_app_exits_2(ladruno_set, monkeypatch, capsys):
    """Off Windows, or not installed: exit 2 with the install message."""
    monkeypatch.setattr(agent_view.sys, "platform", "linux")
    monkeypatch.delenv("APEGMSH_VIEWER", raising=False)
    assert main([str(ladruno_set)]) == 2
    assert "Windows-only" in capsys.readouterr().err


# =====================================================================
# ADR 0094 S5 — ``render`` subcommand: argument errors
# =====================================================================

def test_render_pack_and_output_returns_2(tmp_path: Path, capsys):
    fpath = tmp_path / "run.h5"
    fpath.write_bytes(b"")
    code = main([
        "render", str(fpath), str(tmp_path / "x.png"),
        "--pack", str(tmp_path / "pack"),
    ])
    assert code == 2
    assert "not both" in capsys.readouterr().err


def test_render_missing_output_returns_2(tmp_path: Path, capsys):
    fpath = tmp_path / "run.h5"
    fpath.write_bytes(b"")
    assert main(["render", str(fpath)]) == 2
    assert "OUTPUT.png" in capsys.readouterr().err


def test_render_missing_file_returns_2(tmp_path: Path, capsys):
    code = main(["render", str(tmp_path / "nope.h5"), str(tmp_path / "x.png")])
    assert code == 2
    assert "not found" in capsys.readouterr().err


def test_render_bad_view_exits_nonzero(tmp_path: Path, capsys):
    fpath = tmp_path / "run.h5"
    fpath.write_bytes(b"")
    with pytest.raises(SystemExit) as excinfo:
        main(["render", str(fpath), str(tmp_path / "x.png"), "--view", "poster"])
    assert excinfo.value.code != 0
    assert "view" in capsys.readouterr().err.lower()


def test_render_step_out_of_range_exits_2(app_backend, ladruno_set, tmp_path, capsys):
    code = main(["render", str(ladruno_set), str(tmp_path / "x.png"), "--step", "99"])
    assert code == 2
    assert "out of range" in capsys.readouterr().err
    assert not (tmp_path / "x.png").exists()
    assert app_backend.specs == []


def test_render_model_h5_skips_under_the_env(tmp_path, monkeypatch, capsys):
    from tests.opensees.h5._opensees_model_fixtures import build_simple_frame_fem

    monkeypatch.setenv("APEGMSH_SKIP_VIEWER", "1")
    path = tmp_path / "model.h5"
    build_simple_frame_fem().to_h5(str(path))
    assert main_mod._is_model_only(path) is True
    out = tmp_path / "mesh.png"
    assert main(["render", str(path), str(out)]) == 0
    assert not out.exists()
    assert "[skip viewer] APEGMSH_SKIP_VIEWER set" in capsys.readouterr().out


def test_render_model_h5_rejects_pack(tmp_path: Path, capsys):
    from tests.opensees.h5._opensees_model_fixtures import build_simple_frame_fem

    path = tmp_path / "model.h5"
    build_simple_frame_fem().to_h5(str(path))
    assert main(["render", str(path), "--pack", str(tmp_path / "pack")]) == 2
    assert "fem.render_pack" in capsys.readouterr().err


def test_is_model_only_false_for_empty_h5(tmp_path: Path):
    fpath = tmp_path / "run.h5"
    fpath.write_bytes(b"")
    assert main_mod._is_model_only(fpath) is False


def test_the_cli_has_no_event_loop():
    """AST: nothing in the module names exec_ / QMainWindow / ResultsViewer."""
    tree = ast.parse(_MAIN_PY.read_text(encoding="utf-8"))
    for child in ast.walk(tree):
        if isinstance(child, ast.Attribute):
            assert child.attr not in {"exec_", "exec", "QMainWindow", "ResultsViewer"}, child.attr
        if isinstance(child, ast.Name):
            assert child.id not in {"QMainWindow", "ResultsViewer"}, child.id


# =====================================================================
# The render door: apegmsh-view/1 through agent_view
# =====================================================================


class _FakeApp:
    """``agent_view.render_stills`` without the app: records each spec,
    writes one stand-in PNG per shot and an all-ok manifest, as the app
    does on exit 0 (``apeGmshViewer/src/spec/manifest.ts``)."""

    def __init__(self) -> None:
        self.specs: list[dict] = []

    def __call__(self, spec, out, **kwargs):
        self.specs.append(json.loads(json.dumps(spec)))
        out = Path(out)
        assert not out.exists(), "the app refuses an --out that is not empty"
        out.mkdir(parents=True)
        shots = []
        for shot in spec["shots"]:
            (out / f"{shot['name']}.png").write_bytes(b"\x89PNG stand-in")
            shots.append({"name": shot["name"], "status": "ok", "png": f"{shot['name']}.png"})
        manifest = {"spec": spec["spec"], "shots": shots}
        (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return manifest


@pytest.fixture
def app_backend(monkeypatch):
    """The app path, on any platform, with a fake app."""
    fake = _FakeApp()
    monkeypatch.setattr(agent_view, "render_stills", fake)
    monkeypatch.delenv("APEGMSH_SKIP_VIEWER", raising=False)
    return fake


@pytest.fixture
def ladruno_set(tmp_path: Path) -> Path:
    """The demo's run as one stem: ``run.h5`` beside ``run.ladruno``,
    the pair the app opens (``main/pairing.ts``). The demo writes
    ``demo_model.h5`` / ``demo_results.ladruno``, which do not pair."""
    import shutil

    from apeGmsh.results import Results

    src = tmp_path / "demo"
    demo = Results.demo(n_steps=3, n_elements=4, path=src)
    demo.close()
    run = tmp_path / "set"
    run.mkdir()
    shutil.copy(src / "demo_model.h5", run / "run.h5")
    shutil.copy(src / "demo_results.ladruno", run / "run.ladruno")
    return run / "run.ladruno"


def _auto_scale_oracle(ladruno: Path) -> float:
    """G3's closed form, computed here from the raw slabs: 0.12 of the
    bbox diagonal over the largest |u| component at the last step."""
    from apeGmsh.results import Results

    with Results.from_ladruno(ladruno, model_h5=ladruno.with_suffix(".h5")) as r:
        coords = np.asarray(r.fem.nodes.coords, dtype=float)
        stage = r.stage(r.stages[-1].id)
        comps = set(stage.nodes.available_components())
        peak = max(
            float(np.nanmax(np.abs(np.asarray(stage.nodes.get(component=c, time=-1).values))))
            for c in ("displacement_x", "displacement_y", "displacement_z") if c in comps
        )
    diag = float(np.linalg.norm(coords.max(axis=0) - coords.min(axis=0)))
    return 0.12 * diag / peak


def test_app_pack_is_one_v2_spec(app_backend, ladruno_set, tmp_path, capsys):
    """G5: the pack is ONE apegmsh-view/1 spec (mesh, contour, deformed),
    reactions dropped (G1), history kept as matplotlib (G6), and the
    app's manifest kept beside the PNGs."""

    dest = tmp_path / "pack"
    dest.mkdir()
    (dest / "old.txt").write_text("a pack folder may hold files")
    code = main(["render", str(ladruno_set), "--pack", str(dest), "--json"])
    assert code == 0, capsys.readouterr()
    assert len(app_backend.specs) == 1
    spec = app_backend.specs[0]
    assert spec["spec"] == "apegmsh-view/1"
    assert Path(spec["files"]["model"]) == ladruno_set.with_suffix(".h5").resolve()
    assert Path(spec["files"]["results"]) == ladruno_set.resolve()
    shots = {s["name"]: s for s in spec["shots"]}
    assert list(shots) == ["mesh", "contour", "deformed"]
    assert "stage" not in shots["mesh"]
    for name in ("contour", "deformed"):
        assert shots[name]["stage"] == 0
        assert shots[name]["step"] == 2  # the last of 3 steps
        # v1's starter heuristic (uz first): the demo records all three axes.
        assert shots[name]["contour"] == {"field": "DISPLACEMENT", "component": "z"}
    assert "deform" not in shots["contour"]
    assert shots["deformed"]["deform"]["scale"] == pytest.approx(
        _auto_scale_oracle(ladruno_set), rel=1e-12,
    )
    for name in ("mesh.png", "contour.png", "deformed.png", "manifest.json", "old.txt"):
        assert (dest / name).is_file(), name
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["ok"] is True
    written = [Path(p).name for p in out["written"]]
    assert written[:3] == ["mesh.png", "contour.png", "deformed.png"]
    assert "reactions.png" not in written


def test_app_still_maps_the_flags(app_backend, ladruno_set, tmp_path):
    """R13, R19, R20, R5-R8: component, step, deform, camera and size map onto one shot."""
    out = tmp_path / "stills" / "ux.png"
    code = main([
        "render", str(ladruno_set), str(out),
        "--view", "deformed", "--component", "displacement_x",
        "--step", "-2", "--deform", "40", "--camera", "xz",
        "--window", "640x480",
    ])
    assert code == 0
    spec = app_backend.specs[-1]
    assert spec["size"] == [640, 480]
    (shot,) = spec["shots"]
    assert shot["camera"] == "-y"
    assert shot["step"] == 1
    assert shot["contour"] == {"field": "DISPLACEMENT", "component": "x"}
    assert shot["deform"] == {"scale": 40.0}
    assert out.is_file()


@pytest.mark.parametrize("camera, expected", [
    ("iso", "iso"), ("xy", "top"), ("xz", "-y"), ("yz", "+x"),
])
def test_app_model_h5_is_a_mesh_shot(app_backend, ladruno_set, tmp_path, camera, expected):
    """R1, R3-R7: a model.h5 on disk is the spec's files.model, no copy."""
    model = ladruno_set.with_suffix(".h5")
    out = tmp_path / "mesh.png"
    assert main(["render", str(model), str(out), "--camera", camera]) == 0
    spec = app_backend.specs[-1]
    assert spec["files"] == {"model": str(model.resolve())}
    assert spec["shots"] == [{"name": "mesh", "camera": expected}]
    assert out.is_file()


@pytest.mark.parametrize("name", ["run.mpco", "run.results.h5"])
def test_app_refuses_every_source_but_ladruno(app_backend, tmp_path, capsys, name):
    """R22b, R31, G8: .ladruno only; the refusal names it; no app run."""
    src = tmp_path / name
    if name.endswith(".h5"):
        import h5py

        with h5py.File(src, "w") as f:
            f.create_group("stages")
    else:
        src.write_bytes(b"x")
    code = main(["render", str(src), str(tmp_path / "x.png")])
    assert code == 2
    assert ".ladruno" in capsys.readouterr().err
    assert app_backend.specs == []


@pytest.mark.parametrize("flags, needle", [
    (["--view", "reactions"], "G1"),
    (["--view", "contour", "--deform", "velocity,2"], "G4"),
])
def test_app_refuses_the_dropped_stills(app_backend, ladruno_set, tmp_path, capsys, flags, needle):
    code = main(["render", str(ladruno_set), str(tmp_path / "x.png"), *flags])
    assert code == 2
    assert needle in capsys.readouterr().err
    assert app_backend.specs == []


def test_app_model_h5_must_be_the_stem_model(app_backend, ladruno_set, tmp_path, capsys):
    """The app opens a .ladruno with its own <stem>.h5; another model is refused."""
    other = tmp_path / "other.h5"
    other.write_bytes(ladruno_set.with_suffix(".h5").read_bytes())
    code = main(["render", str(ladruno_set), str(tmp_path / "x.png"), "--model-h5", str(other)])
    assert code == 2
    assert "stem rule" in capsys.readouterr().err
    assert app_backend.specs == []


def test_app_without_the_app_exits_2(ladruno_set, tmp_path, monkeypatch, capsys):
    """G9: no app is an error, never a silent skip."""
    def _missing(spec, out, **kwargs):
        raise FileNotFoundError("apeGmshViewer was not found")

    monkeypatch.setattr(agent_view, "render_stills", _missing)
    monkeypatch.delenv("APEGMSH_SKIP_VIEWER", raising=False)
    out = tmp_path / "x.png"
    assert main(["render", str(ladruno_set), str(out)]) == 2
    assert "apeGmshViewer was not found" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("name", ["run.h5", "run.mpco"])
@pytest.mark.parametrize("pack", [False, True])
def test_app_skip_viewer_skips_any_source(app_backend, tmp_path, monkeypatch, capsys, name, pack):
    """VA6e amendment 2: APEGMSH_SKIP_VIEWER=1 skips for a non-.ladruno source, exit 0,
    as in-process render and assess do (VA6b); the .ladruno check is not reached."""
    from apeGmsh.results import Results

    real = Results.demo(n_steps=2, n_elements=2)
    opened: list = []
    monkeypatch.setattr(main_mod, "_open_results", lambda path, model_h5: opened.append(model_h5) or real)
    monkeypatch.setenv("APEGMSH_SKIP_VIEWER", "1")
    src = tmp_path / name
    src.write_bytes(b"")
    target = tmp_path / ("pack" if pack else "x.png")
    model = tmp_path / "model.h5"
    flags = ["--pack", str(target)] if pack else [str(target)]
    code = main(["render", str(src), *flags, "--model-h5", str(model), "--json"])
    out = capsys.readouterr().out
    assert code == 0, out
    assert "[skip viewer] APEGMSH_SKIP_VIEWER set" in out
    assert json.loads(out.strip().splitlines()[-1]) == {"ok": True, "written": []}
    assert opened == [model]  # the caller's --model-h5
    assert not target.exists()
    assert app_backend.specs == []
