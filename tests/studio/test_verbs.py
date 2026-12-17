"""ADR 0095 S4b — the assess worker (no live Gmsh in the test); --animate left in V5."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace


from apeGmsh.studio.__main__ import main
from apeGmsh.studio._verbs import assess_artifact


def _report(**kwargs):
    defaults = dict(
        text="Verdict: ok",
        findings=(
            SimpleNamespace(
                code="RES.U_VS_DIAG",
                severity="info",
                message="ratio noted",
                detail={"ratio": 0.01},
            ),
        ),
        skipped=(("RES.ENERGY_ERR", "no energy channel"),),
        figures=(),
    )
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


def test_assess_artifact_fem(tmp_path: Path, monkeypatch) -> None:
    src = tmp_path / "model.h5"
    src.write_bytes(b"x")
    fem = SimpleNamespace(assess=lambda **kw: _report())
    monkeypatch.setattr("apeGmsh.studio._verbs._is_model_only", lambda p: True)
    monkeypatch.setattr("apeGmsh.studio._verbs._open_fem", lambda p: fem)
    payload = assess_artifact(src, figures=False)
    assert payload["ok"] is True
    assert payload["source"] == "fem"
    assert payload["findings"][0]["code"] == "RES.U_VS_DIAG"
    assert payload["skipped"][0]["code"] == "RES.ENERGY_ERR"


def test_assess_artifact_missing(tmp_path: Path) -> None:
    payload = assess_artifact(tmp_path / "nope.h5")
    assert payload["ok"] is False
    assert payload["returncode"] == 2


def test_assess_cli_json(tmp_path: Path, monkeypatch, capsys) -> None:
    src = tmp_path / "model.h5"
    src.write_bytes(b"x")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "apeGmsh.studio._verbs.assess_artifact",
        lambda *a, **k: {
            "ok": True,
            "returncode": 0,
            "source": "fem",
            "text": "ok",
            "findings": [],
            "skipped": [],
            "figures": [],
        },
    )
    assert main(["--assess", str(src), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["source"] == "fem"


def test_animate_cli_names_its_removal(tmp_path: Path, capsys) -> None:
    src = tmp_path / "run.h5"
    src.write_bytes(b"x")
    assert main(["--animate", str(src)]) == 2
    err = capsys.readouterr().err
    assert "--animate was removed" in err and "apeGmsh.viewers render" in err


def test_status_and_assess_conflict(capsys) -> None:
    assert main(["--status", "--assess", "x.h5"]) == 2
    assert "only one" in capsys.readouterr().err
