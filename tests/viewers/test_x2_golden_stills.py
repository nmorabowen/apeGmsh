"""The X2 plate: the shared fixture and goldens, and the stills it pins on apeGmshViewer.

X2-a pinned the VTK stills of ``Results.render`` / ``render_pack`` /
``assess(figures=True)`` here. V5 moved every still onto apeGmshViewer and
deleted the VTK stills, so the still tests below are the ``apegmsh-view/1``
shots a fake app records. The plate fixture, the manifest and the frame
comparison stay for the ``export_animation`` oracles
(``test_x2_export_animation_golden.py``, ``test_x2_numeric_oracle_anim.py``),
which import this module and go with the Qt results window.

Regenerate the animation goldens only from CI's renderer:
``APEGMSH_REGEN_GOLDENS=1`` (the repo ``.gitignore`` has ``*.png``, so commit
them with ``git add -f``); a mismatch message carries the actual downsampled
frame as base64 PNG (``X2GOLDEN-BEGIN <name> <base64> X2GOLDEN-END``).
"""
from __future__ import annotations

import base64
import io
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from apeGmsh.results import Results

_GOLDEN_DIR = Path(__file__).resolve().parent / "golden_stills"
_MANIFEST = json.loads((_GOLDEN_DIR / "manifest.json").read_text("utf-8"))
_WINDOW = tuple(_MANIFEST["window"])
_CAMERA = _MANIFEST["camera"]
_TOL = _MANIFEST["tolerance"]
_REGEN = bool(os.environ.get("APEGMSH_REGEN_GOLDENS"))


# =====================================================================
# Fixture model
# =====================================================================


class FakeApp:
    """``agent_view.render_stills`` without the app: records each spec and
    writes a stand-in PNG per shot and an all-ok manifest, as the app does on
    exit 0 (``apeGmshViewer/src/spec/manifest.ts``)."""

    def __init__(self) -> None:
        self.specs: list[dict] = []

    def __call__(self, spec: Any, out: Any, **kwargs: Any) -> dict:
        self.specs.append(json.loads(json.dumps(spec)))
        out = Path(out)
        out.mkdir(parents=True)
        shots = []
        for shot in spec["shots"]:
            (out / f"{shot['name']}.png").write_bytes(b"\x89PNG stand-in")
            shots.append({"name": shot["name"], "status": "ok", "png": f"{shot['name']}.png"})
        manifest = {"spec": spec["spec"], "shots": shots}
        (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return manifest


@pytest.fixture
def app_backend(monkeypatch: pytest.MonkeyPatch) -> FakeApp:
    """The ``apegmsh-view/1`` path, on any platform, with a fake app."""
    import apeGmsh.agent_view as agent_view

    fake = FakeApp()
    monkeypatch.setattr(agent_view, "render_stills", fake)
    monkeypatch.delenv("APEGMSH_SKIP_VIEWER", raising=False)
    return fake


def _plate_fem_and_data() -> tuple[Any, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """8x2 quad plate (4 x 1, z=0) + a 5-step static stage.

    ``displacement_y`` carries a sine whose wave number grows with the
    step, so each step paints a different pattern even after the contour
    rescales to its own range. Reactions sit on the x=0 edge and rotate
    with the step. No ``displacement_z`` is recorded, so the pack's
    default component resolves to ``displacement_x``.
    """
    from apeGmsh import apeGmsh

    fix = _MANIFEST["fixture"]
    g = apeGmsh(model_name="x2_golden", verbose=False, _artifacts=False)
    g.begin()
    try:
        g.model.geometry.add_rectangle(
            0.0, 0.0, 0.0, fix["lx"], fix["ly"], label="plate",
        )
        g.physical.add_surface("plate", name="Plate")
        g.mesh.structured.set_transfinite("plate", n=tuple(fix["n"]))
        g.mesh.generation.generate(dim=2)
        fem = g.mesh.queries.get_fem_data(dim=2)
    finally:
        g.end()

    ids = np.asarray(fem.nodes.ids, dtype=np.int64)
    xyz = np.asarray(fem.nodes.coords, dtype=np.float64)
    x, y = xyz[:, 0], xyz[:, 1]
    lx = float(fix["lx"])
    n_steps = int(fix["n_steps"])
    k = np.arange(n_steps, dtype=np.float64).reshape(-1, 1)
    amp = k / (n_steps - 1)
    uy = 0.5 * amp * (x / lx) ** 2 + 0.1 * np.sin(np.pi * x * (k + 1) / lx)
    ux = 0.1 * amp * (0.5 - y) * (x / lx)
    edge = np.where(np.isclose(x, 0.0), 1.0, 0.0)
    rx = (amp + 0.1) * edge * (y - 0.5) * (k + 1)
    ry = -(amp + 0.1) * edge * (1.0 + y)
    return fem, ids, np.linspace(0.0, 1.0, n_steps), {
        "displacement_x": ux,
        "displacement_y": uy,
        "reaction_force_x": rx,
        "reaction_force_y": ry,
    }


def _write_plate_results(dest: Path) -> Path:
    """The plate (:func:`_plate_fem_and_data`) as a native results file."""
    from apeGmsh.results.writers import NativeWriter

    fem, ids, time, components = _plate_fem_and_data()
    path = dest / "x2_plate.h5"
    with NativeWriter(path) as w:
        w.open(fem=fem)
        sid = w.begin_stage(name="push", kind="static", time=time)
        w.write_nodes(sid, "partition_0", node_ids=ids, components=components)
        w.end_stage()
    return path


def _write_plate_ladruno(dest: Path) -> Path:
    """The same plate as the pair apeGmshViewer opens (R22b): ``plate.h5``, the
    mesh, beside ``plate.ladruno``, the stage as the fork's recorder lays it out
    (``ndm`` 2: the native file's x and y components). A broker-only
    ``to_h5`` declares no ``/meta/ndm``, and the app then refuses to guess a
    zero z for a deformed shape, so the mesh is declared 2-D, as the bridge
    stamps a 2-D model."""
    import h5py

    from apeGmsh.results.readers._ladruno_writer import NodalStage, write_nodal_stages

    fem, ids, time, components = _plate_fem_and_data()
    model = dest / "plate.h5"
    fem.to_h5(str(model))
    with h5py.File(model, "r+") as f:
        f["meta"].attrs["ndm"] = 2
    return write_nodal_stages(
        dest / "plate.ladruno", model_h5=model, node_ids=ids,
        coords=np.asarray(fem.nodes.coords, dtype=np.float64), ndm=2,
        stages=[NodalStage("static", time, ids, components)],
        source="the X2 plate fixture", recorded_stages=[None],
    )


@pytest.fixture(scope="module")
def plate_h5(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _write_plate_results(tmp_path_factory.mktemp("x2_golden"))


@pytest.fixture
def plate(plate_h5: Path, monkeypatch: pytest.MonkeyPatch):
    """The plate Results, with the render environment pinned.

    The theme is a process global seeded from the user's QSettings, so a
    developer's saved theme would otherwise change every pixel. Pin the
    CI default in memory (``set_theme`` would persist it).
    """
    from tests.conftest import _open_model_from_h5
    from apeGmsh.viewers.ui.theme import PALETTES, THEME

    monkeypatch.delenv("APEGMSH_SKIP_VIEWER", raising=False)
    monkeypatch.setattr(THEME, "_current", PALETTES[_MANIFEST["theme"]])
    with Results.from_native(
        plate_h5, model=_open_model_from_h5(plate_h5),
    ) as r:
        yield r


# =====================================================================
# Comparison
# =====================================================================


def _read_png(path: Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _downsample(frame: np.ndarray) -> np.ndarray:
    f = int(_TOL["downsample"])
    rgb = np.asarray(frame)[..., :3].astype(np.float64)
    h, w = rgb.shape[0] // f * f, rgb.shape[1] // f * f
    blocks = rgb[:h, :w].reshape(h // f, f, w // f, f, 3).mean(axis=(1, 3))
    return np.rint(blocks).astype(np.uint8)


def _png_bytes(arr: np.ndarray) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(arr, "RGB").save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _diff_verdict(actual: np.ndarray, golden: np.ndarray) -> str | None:
    """``None`` when ``actual`` (downsampled) matches ``golden``."""
    if actual.shape != golden.shape:
        return f"shape {actual.shape} != golden {golden.shape}"
    delta = np.abs(actual.astype(np.int16) - golden.astype(np.int16)).max(axis=2)
    worst = int(delta.max())
    bad = float((delta > int(_TOL["bad_delta"])).mean())
    if worst <= int(_TOL["max_delta"]) and bad <= float(_TOL["max_bad_fraction"]):
        return None
    return (
        f"max block delta {worst} (limit {_TOL['max_delta']}), "
        f"{bad:.2%} blocks > {_TOL['bad_delta']} "
        f"(limit {float(_TOL['max_bad_fraction']):.2%})"
    )


def _assert_goldens(*stills: tuple[np.ndarray, str]) -> None:
    """Compare every ``(frame, golden name)``; report all misses at once.

    The goldens are CI's renderer (Linux + Mesa). Windows desktop GL lays
    the scalar bar out several blocks to the right, so off Linux a miss
    is a skip naming the platform. On Linux it is a failure that carries
    each actual frame as base64 PNG, so a golden can be lifted from the
    CI log.
    """
    misses: list[str] = []
    for frame, name in stills:
        actual = _downsample(frame)
        golden_path = _GOLDEN_DIR / name
        if _REGEN:
            golden_path.write_bytes(_png_bytes(actual))
            continue
        if golden_path.exists():
            verdict = _diff_verdict(actual, _read_png(golden_path))
        else:
            verdict = "golden file missing (PNGs are .gitignored: add -f)"
        if verdict is None:
            continue
        b64 = base64.b64encode(_png_bytes(actual)).decode("ascii")
        misses.append(
            f"golden still {name!r} differs: {verdict}.\n"
            f"X2GOLDEN-BEGIN {name} {b64} X2GOLDEN-END"
        )
    if not misses:
        return
    if not sys.platform.startswith("linux"):
        pytest.skip(
            f"goldens are CI's Linux/Mesa frames; {sys.platform} rendered "
            f"{len(misses)} still(s) differently (judged on CI only)",
        )
    raise AssertionError("\n".join(misses))


# =====================================================================
# The still verbs on apeGmshViewer, from the plate's .ladruno
# =====================================================================
#
# The parity plan maps each still above onto one apegmsh-view/1 shot; the
# literals here are its rows: R4-R7 (camera "xy" is the app's "top"), R13 (a
# nodal component as {field, component}), R18/G3 (the auto scale), R22 (the
# stage by index), R26/G1 (no reactions still), R27/G6 (history.png stays
# matplotlib). The fake app records the spec; no window opens.


@pytest.fixture(scope="module")
def plate_set(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _write_plate_ladruno(tmp_path_factory.mktemp("x2_golden_app"))


@pytest.fixture
def plate_app(plate_set: Path):
    with Results.from_ladruno(plate_set) as r:
        yield r


def _plate_auto_scale() -> float:
    """G3 in closed form from the fixture's own arrays: 0.12 of the bounding
    diagonal over the largest |u| component at the last step."""
    fem, _, _, comps = _plate_fem_and_data()
    xyz = np.asarray(fem.nodes.coords, dtype=float)
    peak = max(float(np.abs(comps[c][-1]).max()) for c in ("displacement_x", "displacement_y"))
    return 0.12 * float(np.linalg.norm(xyz.max(axis=0) - xyz.min(axis=0))) / peak


@pytest.mark.parametrize("view", ["mesh", "contour", "deformed"])
def test_app_render_view_is_one_shot(app_backend, plate_app, tmp_path: Path, view: str) -> None:
    spec = _MANIFEST["render"][view]
    out = tmp_path / f"{view}.png"
    written = plate_app.render(
        out, view=view, component=spec["component"], step=spec["step"],
        camera=_CAMERA, window_size=_WINDOW,
    )
    assert written == out and out.is_file()
    (sent,) = app_backend.specs
    assert sent["size"] == list(_WINDOW) and sent["chrome"] == "model"
    assert sent["files"] == {
        "model": str(plate_app.path.with_suffix(".h5").resolve()),
        "results": str(plate_app.path.resolve()),
    }
    (shot,) = sent["shots"]
    if view == "mesh":
        assert shot == {"name": "still", "camera": "top"}
        return
    assert shot["camera"] == "top"
    assert (shot["stage"], shot["step"]) == (0, _MANIFEST["fixture"]["n_steps"] - 1)
    assert shot["contour"] == {"field": "DISPLACEMENT", "component": "y"}
    if view == "deformed":
        assert shot["deform"]["scale"] == pytest.approx(_plate_auto_scale(), rel=1e-12)
    else:
        assert "deform" not in shot


def test_app_render_reactions_is_dropped(app_backend, plate_app, tmp_path: Path) -> None:
    """G1 (R11): no reactions still on the app path; the refusal names the nodal contour."""
    with pytest.raises(ValueError, match="reaction_force"):
        plate_app.render(tmp_path / "r.png", view="reactions", component="reactions")
    assert app_backend.specs == []


def test_app_render_pack_and_assess_are_one_spec(app_backend, plate_app, tmp_path: Path) -> None:
    """G5: the pack (and assess's figures) is ONE spec: the v1 file set without
    reactions.png (G1, R26), history.png still matplotlib (G6, R27)."""
    expected = [n for n in _MANIFEST["render_pack"]["files"] if n != "reactions.png"]
    written = plate_app.render_pack(tmp_path / "pack", camera=_CAMERA, window_size=_WINDOW)
    assert [p.name for p in written] == expected
    report = plate_app.assess(figures=True, out_dir=tmp_path / "assess")
    assert [p.name for p in report.figures] == [n for n in _MANIFEST["assess_figures"] if n != "reactions.png"]
    pack, assess = app_backend.specs
    assert pack["shots"] == assess["shots"]
    assert [s["name"] for s in pack["shots"]] == ["mesh", "contour", "deformed"]
    # v1's starter heuristic: no displacement_z is recorded, so displacement_x.
    assert pack["shots"][1]["contour"] == {"field": "DISPLACEMENT", "component": "x"}
