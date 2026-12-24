"""ADR 0095 S5g — project.json entry script (host presence left in V5)."""
from __future__ import annotations

from pathlib import Path

from apeGmsh.studio._mcp import run_until
from apeGmsh.studio._project import (
    read_project,
    resolve_entry_script,
    write_project,
)


def test_write_and_read_project(tmp_path: Path) -> None:
    script = tmp_path / "box.py"
    script.write_text("pass\n", encoding="utf-8")
    write_project(tmp_path, script=script)
    proj = read_project(tmp_path)
    assert proj is not None
    assert proj["schema"] == 1
    assert proj["script"] == "box.py"
    assert resolve_entry_script(None, root=tmp_path) == script.resolve()


def test_resolve_entry_script_explicit_wins(tmp_path: Path) -> None:
    write_project(tmp_path, script=tmp_path / "a.py")
    other = tmp_path / "b.py"
    other.write_text("pass\n", encoding="utf-8")
    assert resolve_entry_script(other, root=tmp_path) == other.resolve()


def test_run_until_uses_project_json(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace

    script = tmp_path / "box.py"
    script.write_text("pass\n", encoding="utf-8")
    write_project(tmp_path, script=script)
    recorded: dict = {}

    def fake_run(argv, **kwargs):
        recorded["argv"] = list(argv)
        return SimpleNamespace(returncode=0, stdout="ok\n", stderr="")

    monkeypatch.setattr("apeGmsh.studio._mcp.subprocess.run", fake_run)
    result = run_until(None, phase="model", root=tmp_path)
    assert result["ok"] is True
    assert str(script.resolve()) in recorded["argv"]


def test_run_until_no_script_no_project(tmp_path: Path) -> None:
    result = run_until(None, phase="model", root=tmp_path)
    assert result["ok"] is False
    assert result["error"]["code"] == "NO_SCRIPT"


