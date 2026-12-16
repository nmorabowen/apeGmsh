"""App goldens: what the built apeGmshViewer draws, pinned (V5 PR1).

The VTK stills and their Linux goldens (``tests/viewers/golden_stills``)
leave with Qt and PyVista (maintainer ruling, 2026-12-16). This module is
their replacement, added before anything is deleted: the same plate
(``conftest.PLATE``), drawn by the real app through
``agent_view.render_stills``, in the four views v1 pinned (mesh, contour,
deformed, reactions), plus one mesh-only still of a ``model.h5`` with no
results, drawn by the public ``fem.render`` verb.

Two things are checked per shot:

1. **The pixels**, against PNG goldens lifted from the ``app-capture`` job's
   windows-latest frames (``goldens/``). Both frames are block-averaged by
   ``tolerance.downsample`` and compared per channel, the method of
   ``tests/viewers/test_x2_golden_stills.py``: a frame fails when any block
   moves more than ``max_delta`` levels, or more than ``max_bad_fraction``
   of blocks move more than ``bad_delta``. A wrong step, component or
   deformed shape moves whole blocks by tens of levels;
   ``test_goldens_tell_the_views_apart`` proves the tolerance does reject
   one view drawn as another.
2. **The manifest**, against the fixture's own arrays: the contour's range
   and extrema (value and node), and the auto deform scale (G3 in closed
   form). These do not depend on the renderer, so they hold on any machine.

Goldens are CI's renderer, not a developer's GPU. Off the lane
(``APEGMSH_APP_CAPTURE_REQUIRED`` unset) a pixel miss skips with the
measured difference; on the lane it fails. Regenerate only from CI: the
job uploads every downsampled frame it drew (``$APEGMSH_APP_CAPTURE_OUT``,
artifact ``app-capture-frames``); download it into ``goldens/`` and commit
with ``git add -f`` (the repo ignores ``*.png``). Never widen the tolerance
to absorb a miss: first check the miss is the same picture.
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from .conftest import PLATE, REQUIRED

pytestmark = pytest.mark.app_capture

_GOLDEN_DIR = Path(__file__).resolve().parent / "goldens"
_TOL = json.loads((_GOLDEN_DIR / "tolerance.json").read_text("utf-8"))
_SIZE = [640, 360]
_FRAMES_OUT = os.environ.get("APEGMSH_APP_CAPTURE_OUT")
_LAST = PLATE["n_steps"] - 1


# =====================================================================
# Comparison (the X2 method)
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


def _assert_golden(png: Path, name: str) -> None:
    """Compare one drawn still with ``goldens/<name>``; keep the frame for CI's artifact."""
    actual = _downsample(_read_png(png))
    if _FRAMES_OUT:
        Path(_FRAMES_OUT).mkdir(parents=True, exist_ok=True)
        (Path(_FRAMES_OUT) / name).write_bytes(_png_bytes(actual))
    golden = _GOLDEN_DIR / name
    verdict = (
        _diff_verdict(actual, _read_png(golden)) if golden.is_file()
        else "golden file missing (PNGs are .gitignored: add -f)"
    )
    if verdict is None:
        return
    message = f"app still {name!r} differs from its golden: {verdict}"
    if not REQUIRED:
        pytest.skip(f"{message}; the goldens are the app-capture job's windows-latest frames, judged there")
    raise AssertionError(message)


# =====================================================================
# The plate's four views, one render
# =====================================================================


def _spec(plate: dict[str, Any]) -> dict[str, Any]:
    nodal = {"stage": 0, "step": "last", "camera": "top"}
    return {
        "spec": "apegmsh-view/1",
        "chrome": "model",
        "theme": "light",
        "size": _SIZE,
        "files": {"model": str(plate["model"]), "results": str(plate["results"])},
        "shots": [
            {"name": "mesh", "camera": "top"},
            {**nodal, "name": "contour",
             "contour": {"field": "DISPLACEMENT", "component": "y", "range": "step"}},
            {**nodal, "name": "deformed",
             "contour": {"field": "DISPLACEMENT", "component": "y", "range": "step"},
             "deform": {}},
            {**nodal, "name": "reactions",
             "contour": {"field": "REACTION_FORCE", "component": "y"}},
        ],
    }


@pytest.fixture(scope="module")
def drawn(plate: dict[str, Any], tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], Path]:
    """The four shots, drawn once: ``(manifest, out folder)``."""
    from apeGmsh.agent_view import render_stills

    out = tmp_path_factory.mktemp("app_drawn") / "out"
    return render_stills(_spec(plate), out), out


def _shot(drawn: tuple[dict[str, Any], Path], name: str) -> dict[str, Any]:
    (entry,) = [s for s in drawn[0]["shots"] if s["name"] == name]
    assert entry["status"] == "ok", entry["reason"]
    assert entry["image"] == _SIZE
    return entry


@pytest.mark.parametrize("view", ["mesh", "contour", "deformed", "reactions"])
def test_app_view_matches_golden(drawn, view: str) -> None:
    entry = _shot(drawn, view)
    _assert_golden(drawn[1] / entry["png"], f"{view}.png")


# =====================================================================
# The manifest, against the fixture's arrays
# =====================================================================


def _assert_extrema(contour: dict[str, Any], values: np.ndarray, ids: np.ndarray) -> None:
    """``extrema.recorded`` names the fixture's own min and max, and the nodes holding them."""
    rec = contour["extrema"]["recorded"]
    assert rec is not None
    for end, pick in (("min", np.argmin), ("max", np.argmax)):
        i = int(pick(values))
        assert rec[end]["value"] == pytest.approx(float(values[i]), rel=1e-6, abs=1e-12)
        # A tie (the reaction edge) may name any node holding the value.
        holders = {int(n) for n in ids[np.isclose(values, values[i], rtol=1e-9, atol=1e-15)]}
        assert rec[end]["node"] in holders


def test_app_mesh_manifest(drawn) -> None:
    entry = _shot(drawn, "mesh")
    assert entry["contour"] is None and entry["deform"] is None
    assert entry["pairing"]["state"] == "paired"


def test_app_contour_manifest(drawn, plate) -> None:
    entry = _shot(drawn, "contour")
    assert entry["stage"]["index"] == 0 and entry["step"] == _LAST
    c = entry["contour"]
    assert c["drawn"] is True and (c["field"], c["source"]) == ("DISPLACEMENT", "nodal")
    uy = plate["comps"]["displacement_y"][_LAST]
    assert c["range"]["mode"] == "step"
    assert c["range"]["min"] == pytest.approx(float(uy.min()), rel=1e-6)
    assert c["range"]["max"] == pytest.approx(float(uy.max()), rel=1e-6)
    _assert_extrema(c, uy, plate["ids"])
    assert c["no_data"]["count"] == 0
    assert entry["deform"] is None


def test_app_deformed_manifest(drawn, plate) -> None:
    """G3: the scale the spec left out is the auto scale of the step drawn,
    0.12 of the bounding diagonal over the largest |u| component there."""
    entry = _shot(drawn, "deformed")
    d = entry["deform"]
    assert d["state"] == "ready" and d["scale_auto"] is True and d["undeformed"] == 0
    xyz = np.asarray(plate["fem"].nodes.coords, dtype=float)
    peak = max(float(np.abs(plate["comps"][c][_LAST]).max()) for c in ("displacement_x", "displacement_y"))
    auto = 0.12 * float(np.linalg.norm(xyz.max(axis=0) - xyz.min(axis=0))) / peak
    assert d["scale"] == pytest.approx(auto, rel=1e-9)
    _assert_extrema(entry["contour"], plate["comps"]["displacement_y"][_LAST], plate["ids"])


def test_app_reactions_manifest(drawn, plate) -> None:
    """The reactions view on the app is a nodal contour of REACTION_FORCE (v1's
    arrows are G1's dropped glyph); its default range is the whole history."""
    entry = _shot(drawn, "reactions")
    c = entry["contour"]
    assert c["drawn"] is True and c["field"] == "REACTION_FORCE"
    ry = plate["comps"]["reaction_force_y"]
    assert c["range"]["mode"] == "history"
    assert c["range"]["history_scan"]["status"] == "done"
    assert c["range"]["min"] == pytest.approx(float(ry.min()), rel=1e-6)
    assert c["range"]["max"] == pytest.approx(float(ry.max()), rel=1e-6)
    _assert_extrema(c, ry[_LAST], plate["ids"])


# =====================================================================
# fem.render: a model.h5 with no results, through the public verb
# =====================================================================


def test_fem_render_mesh_only_matches_golden(plate, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``fem.render`` on the app path (Windows' stills backend) writes the
    FEMData to a temporary ``model.h5`` and draws one mesh shot of it, with
    no results file (G7, R1)."""
    from apeGmsh.viewers import render as render_mod

    monkeypatch.delenv("APEGMSH_SKIP_VIEWER", raising=False)
    monkeypatch.setattr(render_mod, "_stills_backend", lambda: "app")
    out = tmp_path / "fem_mesh.png"
    written = plate["fem"].render(out, camera="xy", window_size=tuple(_SIZE))
    assert written == out and out.is_file()
    assert _read_png(out).shape == (_SIZE[1], _SIZE[0], 3)
    _assert_golden(out, "fem_mesh.png")


# =====================================================================
# The tolerance must reject one view drawn as another
# =====================================================================


def test_goldens_tell_the_views_apart() -> None:
    """Mutation proof on the committed goldens: every pair of distinct views
    (a missing contour, a missing deformed shape, the wrong field) is a miss
    under the tolerance."""
    names = ["mesh.png", "contour.png", "deformed.png", "reactions.png"]
    frames = {n: _read_png(_GOLDEN_DIR / n) for n in [*names, "fem_mesh.png"] if (_GOLDEN_DIR / n).is_file()}
    if len(frames) < 5:
        if REQUIRED:
            pytest.fail("the goldens are not all committed")
        pytest.skip("goldens not committed yet")
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert _diff_verdict(frames[a], frames[b]) is not None, f"the tolerance accepts {b} as {a}"
