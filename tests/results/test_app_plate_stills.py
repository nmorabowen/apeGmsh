"""The X2 plate's stills on apeGmshViewer: the spec each verb sends, and the numbers the app draws.

Moved from ``tests/viewers/test_x2_golden_stills.py`` and
``test_x2_numeric_oracle.py`` when V5 deleted the Qt/PyVista viewers
(2026-12-16). The parity plan's rows R16 (a nodal component as
``{field, component}``), R18/G3 (the auto scale), R22 (the stage by index),
R26/G1 (no reactions still) and R27/G6 (``history.png`` stays matplotlib).
The fake app records the spec; no window opens. The last test draws with a
real source build named by ``APEGMSH_VIEWER`` and skips without one.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from apeGmsh.results import Results
from tests.results._x2_plate import (
    CAMERA,
    FIXTURE,
    PACK_FILES,
    RENDER,
    WINDOW,
    app_backend,  # noqa: F401  (fixture)
    plate_auto_scale,
    plate_fem_and_data,
    write_plate_ladruno,
)

V_ATOL = 1e-6


@pytest.fixture(scope="module")
def plate_set(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_plate_ladruno(tmp_path_factory.mktemp("x2_plate_app"))


@pytest.fixture
def plate_app(plate_set: Path):
    with Results.from_ladruno(plate_set) as r:
        yield r


@pytest.mark.parametrize("view", ["mesh", "contour", "deformed"])
def test_app_render_view_is_one_shot(app_backend, plate_app, tmp_path: Path, view: str) -> None:  # noqa: F811
    spec = RENDER[view]
    out = tmp_path / f"{view}.png"
    written = plate_app.render(
        out, view=view, component=spec["component"], step=spec["step"],
        camera=CAMERA, window_size=WINDOW,
    )
    assert written == out and out.is_file()
    (sent,) = app_backend.specs
    assert sent["size"] == list(WINDOW) and sent["chrome"] == "model"
    assert sent["files"] == {
        "model": str(plate_app.path.with_suffix(".h5").resolve()),
        "results": str(plate_app.path.resolve()),
    }
    (shot,) = sent["shots"]
    if view == "mesh":
        assert shot == {"name": "still", "camera": "top"}
        return
    assert shot["camera"] == "top"
    assert (shot["stage"], shot["step"]) == (0, FIXTURE["n_steps"] - 1)
    assert shot["contour"] == {"field": "DISPLACEMENT", "component": "y"}
    if view == "deformed":
        assert shot["deform"]["scale"] == pytest.approx(plate_auto_scale(), rel=1e-12)
    else:
        assert "deform" not in shot


def test_app_render_reactions_is_dropped(app_backend, plate_app, tmp_path: Path) -> None:  # noqa: F811
    """G1 (R11): no reactions still on the app path; the refusal names the nodal contour."""
    with pytest.raises(ValueError, match="reaction_force"):
        plate_app.render(tmp_path / "r.png", view="reactions", component="reactions")
    assert app_backend.specs == []


def test_app_render_pack_and_assess_are_one_spec(app_backend, plate_app, tmp_path: Path) -> None:  # noqa: F811
    """G5: the pack (and assess's figures) is ONE spec: the v1 file set without
    reactions.png (G1, R26), history.png still matplotlib (G6, R27)."""
    expected = [n for n in PACK_FILES if n != "reactions.png"]
    written = plate_app.render_pack(tmp_path / "pack", camera=CAMERA, window_size=WINDOW)
    assert [p.name for p in written] == expected
    report = plate_app.assess(figures=True, out_dir=tmp_path / "assess")
    assert [p.name for p in report.figures] == expected
    pack, assess = app_backend.specs
    assert pack["shots"] == assess["shots"]
    assert [s["name"] for s in pack["shots"]] == ["mesh", "contour", "deformed"]
    # v1's starter heuristic: no displacement_z is recorded, so displacement_x.
    assert pack["shots"][1]["contour"] == {"field": "DISPLACEMENT", "component": "x"}


def test_app_draws_the_fixture_data(plate_app, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The numbers apeGmshViewer states it drew (its manifest) are the fixture's.

    Drawn by a source build named by ``APEGMSH_VIEWER`` (never the installed
    app); skipped without one.
    """
    import apeGmsh.agent_view as agent_view

    named = os.environ.get("APEGMSH_VIEWER")
    if not named or not Path(named).is_file():
        pytest.skip("APEGMSH_VIEWER does not name a source build of apeGmshViewer")
    monkeypatch.delenv("APEGMSH_SKIP_VIEWER", raising=False)
    real, manifests = agent_view.render_stills, []
    monkeypatch.setattr(agent_view, "render_stills", lambda spec, out, **k: manifests.append(real(spec, out, **k)) or manifests[-1])
    for view in ("contour", "deformed"):
        spec = RENDER[view]
        plate_app.render(tmp_path / f"{view}.png", view=view, component=spec["component"],
                         step=spec["step"], camera=CAMERA, window_size=WINDOW)
    _, ids, _, comps = plate_fem_and_data()
    uy, last = comps["displacement_y"], int(FIXTURE["n_steps"]) - 1
    for manifest in manifests:
        (entry,) = manifest["shots"]
        assert entry["status"] == "ok", entry["reason"]
        assert entry["step"] == last
        c = entry["contour"]
        assert (c["drawn"], c["source"], c["field"], c["label"]) == (True, "nodal", "DISPLACEMENT", "y")
        assert (c["range"]["mode"], c["range"]["min"], c["range"]["max"]) == (
            "history", pytest.approx(uy.min(), abs=V_ATOL), pytest.approx(uy.max(), abs=V_ATOL))
        rec = c["extrema"]["recorded"]
        for end, i in (("min", int(np.argmin(uy[last]))), ("max", int(np.argmax(uy[last])))):
            assert rec[end]["value"] == pytest.approx(uy[last][i], abs=V_ATOL)
            assert rec[end]["node"] == int(ids[i])
    assert manifests[0]["shots"][0]["deform"] is None
    deform = manifests[1]["shots"][0]["deform"]
    assert deform["state"] == "ready"
    assert deform["scale"] == pytest.approx(plate_auto_scale(), rel=1e-12)
