"""``python -m apeGmsh.studio SCRIPT.py`` — replay a script up to a phase.

Replays the script with the Gmsh session held open up to ``--phase``
and reports where it stopped. A successful stop writes
``.apegmsh/names.json`` and appends ``.apegmsh/runs.jsonl`` under the
resolved project root (``--root`` / ``APEGMSH_ROOT`` / nearest
``.apegmsh/`` / cwd — INV-15). The Qt host that used to open after the
replay, and its pick sharing, left in V5 (2026-12-16): apeGmshViewer is
the only viewer (``g.mesh.viewer()``, ``results.viewer()``).

``python -m apeGmsh.studio --status`` reads those files without replay.
``--assess PATH`` is the S4b worker; ``--animate`` was removed in V5.
``--pin`` / ``--emit-report`` are S4c/Amendment 2 (ledger pin + docs/
Markdown archive; ``--format html|canvas`` are skins of the same bundle).
Stills go through ``python -m apeGmsh.viewers render``.

``python -m apeGmsh.studio init --name <habitat> --model <model_id>
[--root DIR] [--no-git]`` stamps a fresh habitat from the packaged
template (ADR 0095 Amendment 6, S7a) and git-inits it with one initial
commit unless ``--no-git`` (Amendment 8, S9a) — see
``apeGmsh.studio._init_habitat``.

``python -m apeGmsh.studio example list [--tag T] | show <name> |
copy <name> [--dest DIR]`` — the oracle-bearing example library (ADR
0095 Amendment 7, S8a) — see ``apeGmsh.studio._examples``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence


def main(argv: Optional[Sequence[str]] = None) -> int:
    # `init` / `example` are special-cased on the raw argv, ahead of the
    # `script` positional's Path resolution below: each takes its own
    # subcommand/flags, not a script path, so neither can share that
    # parser. A script literally named `init` or `example` (unusual —
    # no `.py`) needs a path prefix, e.g. `./init` or `init.py`.
    raw = list(sys.argv[1:]) if argv is None else list(argv)
    if raw and raw[0] == "init":
        from apeGmsh.studio._init_habitat import main as init_main

        return init_main(raw[1:])
    if raw and raw[0] == "example":
        from apeGmsh.studio._examples import main as example_main

        return example_main(raw[1:])

    parser = argparse.ArgumentParser(
        prog="python -m apeGmsh.studio",
        description=(
            "Replay an apeGmsh script (session held open) up to --phase. "
            "A successful stop writes "
            ".apegmsh/names.json and appends .apegmsh/runs.jsonl under the "
            "resolved project root (--root / APEGMSH_ROOT / nearest "
            ".apegmsh/ / cwd). "
            "--status prints that state without replaying. "
            "--assess is the headless S4b worker. "
            "--pin / --emit-report are S4c (docs/ markdown archive; "
            "html/canvas are skins of the same bundle)."
        ),
    )
    parser.add_argument(
        "script",
        nargs="?",
        type=Path,
        default=None,
        help="Path to the apeGmsh Python script to replay.",
    )
    parser.add_argument(
        "--root",
        type=str,
        default=None,
        help=(
            "Project root for .apegmsh/ habitat files (INV-15). "
            "Empty / whitespace is treated as unset. "
            "Default: APEGMSH_ROOT, else nearest ancestor with .apegmsh/, "
            "else cwd."
        ),
    )
    parser.add_argument(
        "--phase",
        choices=("model", "mesh", "results"),
        default="model",
        help=(
            "Stop at this gate: model = before generate(), "
            "mesh = before apeSees/Results, results = run to completion "
            "(default: model)."
        ),
    )
    parser.add_argument(
        "--no-viewer",
        action="store_true",
        help=(
            "Accepted and ignored: the replay never opens a viewer since "
            "V5 (the Qt host was removed)."
        ),
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Print last run + names from .apegmsh/ (no replay).",
    )
    parser.add_argument(
        "--assess",
        type=Path,
        default=None,
        metavar="PATH",
        help=(
            "Assess a model.h5 or results file (no replay). "
            "Prints markdown, or JSON with --json."
        ),
    )
    parser.add_argument(
        "--figures",
        action="store_true",
        help="With --assess, write stills under .apegmsh/visors/.",
    )
    parser.add_argument(
        "--animate",
        type=Path,
        default=None,
        metavar="PATH",
        help="Removed in V5 (the VTK animation export went with PyVista).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Chapter path for --emit-report.",
    )
    parser.add_argument(
        "--model-h5",
        dest="model_h5",
        type=Path,
        default=None,
        help=(
            "Sibling model.h5 for .mpco (assess), or the model "
            "archive to pin with --pin."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="With --status, --assess, --pin, or --emit-report, print JSON.",
    )
    parser.add_argument(
        "--pin",
        action="store_true",
        help="Pin model.h5 / results path+hash into .apegmsh/runs.jsonl.",
    )
    parser.add_argument(
        "--results",
        dest="results_path",
        type=Path,
        default=None,
        help="With --pin, results file (.h5 / .mpco / .ladruno).",
    )
    parser.add_argument(
        "--emit-report",
        dest="emit_report",
        action="store_true",
        help="Write a ReportBundle skin (markdown archive; html/canvas skins).",
    )
    parser.add_argument(
        "--format",
        dest="report_format",
        choices=("markdown", "html", "canvas"),
        default="markdown",
        help=(
            "emit_report format (markdown archive; html print skin; "
            "canvas live Cursor projection)."
        ),
    )
    parser.add_argument(
        "--pin-id",
        dest="pin_id",
        default=None,
        help="With --emit-report, use this pin id (default: last pin).",
    )
    args = parser.parse_args(argv)

    from apeGmsh.studio._paths import resolve_root

    root = resolve_root(args.root)

    if args.animate is not None:
        print(
            "error: --animate was removed (apeGmshViewer is the only viewer): "
            "no replacement yet; `python -m apeGmsh.viewers render RUN.ladruno "
            "OUT.png --step N` writes one still per step",
            file=sys.stderr,
        )
        return 2

    n_modes = sum(
        (
            bool(args.status),
            args.assess is not None,
            bool(args.pin),
            bool(args.emit_report),
        )
    )
    if n_modes > 1:
        print(
            "error: pass only one of --status, --assess, "
            "--pin, --emit-report",
            file=sys.stderr,
        )
        return 2

    if args.status:
        return _print_status(as_json=args.as_json, root=root)
    if args.assess is not None:
        return _run_assess(args, root=root)
    if args.pin:
        return _run_pin(args, root=root)
    if args.emit_report:
        return _run_emit(args, root=root)

    script = args.script
    if script is None:
        from apeGmsh.studio._project import OutsideRootError, resolve_entry_script

        try:
            script = resolve_entry_script(None, root=root)
        except OutsideRootError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if script is None:
            print(
                "error: no script= and no .apegmsh/project.json entry "
                "(or pass --status / --assess / --pin / "
                "--emit-report)",
                file=sys.stderr,
            )
            return 2
    else:
        from apeGmsh.studio._paths import resolve_under

        script = resolve_under(root, script)
    if not script.is_file():
        print(f"error: script not found: {script}", file=sys.stderr)
        return 2

    from apeGmsh.studio._replay import ReplayRunner

    runner = ReplayRunner(root=root)
    result = runner.run_until(script, phase=args.phase)
    if not result.ok:
        err = result.error or "replay failed"
        print(err, file=sys.stderr)
        if str(err).startswith("BUSY:"):
            return 3
        return 1
    if result.session is None:
        print(
            "error: script did not open an apeGmsh session",
            file=sys.stderr,
        )
        return 2

    print(
        f"replay ok  phase={result.phase}  "
        f"stopped_at={result.stopped_at!r}  "
        f"session={result.session.name!r}  hash={result.geometry_hash}"
    )
    if result.session.is_active:
        result.session.end()
    return 0


def _print_status(*, as_json: bool, root: Path) -> int:
    from apeGmsh.studio._status import collect_status, format_status, has_studio_state

    payload = collect_status(root)
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        print(format_status(payload))
    return 0 if has_studio_state(payload) else 2


def _run_assess(args: argparse.Namespace, *, root: Path) -> int:
    import contextlib
    from datetime import datetime, timezone

    from apeGmsh.studio._assess_snapshot import build_snapshot, write_snapshot
    from apeGmsh.studio._paths import visors_path
    from apeGmsh.studio._verbs import assess_artifact, dumps_assess

    try:
        with contextlib.redirect_stdout(sys.stderr):
            payload = assess_artifact(
                args.assess,
                figures=args.figures,
                model_h5=args.model_h5,
                out_dir=visors_path(root),
            )
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if payload.get("ok"):
        model_h5 = (
            Path(args.model_h5).resolve() if args.model_h5 is not None else None
        )
        target = Path(payload["path"]) if payload.get("path") else args.assess.resolve()
        snapshot = build_snapshot(
            payload,
            target=target,
            model_h5=model_h5,
            root=root,
            ts=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
        write_snapshot(root, snapshot)
    if args.as_json:
        print(dumps_assess(payload))
    elif payload.get("ok"):
        print(payload.get("text") or "")
    else:
        print(payload.get("error") or "assess failed", file=sys.stderr)
    return int(payload.get("returncode") or (0 if payload.get("ok") else 1))


def _run_pin(args: argparse.Namespace, *, root: Path) -> int:
    from apeGmsh.studio._bundle import results_pin

    try:
        payload = results_pin(
            args.model_h5, args.results_path, root=root,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.as_json:
        print(json.dumps(payload, indent=2, default=str))
    else:
        print(payload.get("id") or "")
    return 0 if payload.get("ok") else 1


def _run_emit(args: argparse.Namespace, *, root: Path) -> int:
    from apeGmsh.studio._bundle import emit_report

    try:
        payload = emit_report(
            format=args.report_format,
            output=args.output,
            pin_id=args.pin_id,
            root=root,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.as_json:
        print(json.dumps(payload, indent=2, default=str))
    elif payload.get("path"):
        print(payload["path"])
    return 0 if payload.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
