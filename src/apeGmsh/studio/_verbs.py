"""Studio assess worker (ADR 0095 S4b).

Loaded only by ``python -m apeGmsh.studio --assess``. The MCP process
shells here so it never imports Gmsh or the stills (INV-5). ``render``
is the existing ``python -m apeGmsh.viewers render`` door (ADR 0094 S5)
— not duplicated. The S4d ``--animate`` worker left in V5 with the VTK
animation export.

Visors land under ``.apegmsh/visors/`` (generated; INV-12).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ._paths import visors_path


def assess_artifact(
    path: str | Path,
    *,
    figures: bool = False,
    model_h5: str | Path | None = None,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """``fem.assess()`` or ``results.assess()`` on an on-disk artifact."""
    src = Path(path)
    if not src.is_file():
        return {
            "ok": False,
            "returncode": 2,
            "error": f"file not found: {src}",
            "path": str(src),
        }
    dest = Path(out_dir) if out_dir is not None else visors_path()
    model = Path(model_h5) if model_h5 is not None else None
    if _is_model_only(src):
        report = _open_fem(src).assess(figures=figures, out_dir=dest)
        source = "fem"
    else:
        report = _open_results(src, model).assess(
            figures=figures, out_dir=dest,
        )
        source = "results"
    return {
        "ok": True,
        "returncode": 0,
        "source": source,
        "path": str(src.resolve()),
        "text": report.text,
        "findings": [_finding_dict(f) for f in report.findings],
        "skipped": [
            {"code": code, "reason": reason} for code, reason in report.skipped
        ],
        "figures": [str(p) for p in report.figures],
    }


def dumps_assess(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, default=str)


def _finding_dict(finding: Any) -> dict[str, Any]:
    detail = getattr(finding, "detail", None)
    return {
        "code": finding.code,
        "severity": finding.severity,
        "message": finding.message,
        "detail": _jsonable(detail),
    }


def _jsonable(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(x) for x in obj]
    return str(obj)


def _is_model_only(path: Path) -> bool:
    from apeGmsh.viewers.__main__ import _is_model_only as impl

    return impl(path)


def _open_fem(path: Path) -> Any:
    from apeGmsh.viewers.__main__ import _open_fem as impl

    return impl(path)


def _open_results(path: Path, model_h5: Path | None) -> Any:
    from apeGmsh.viewers.__main__ import _open_results as impl

    return impl(path, model_h5)
