"""``python -m apeGmsh.viewers`` — open a file in apeGmshViewer, or write stills.

``python -m apeGmsh.viewers <path>`` starts apeGmshViewer on a model file
(``model.h5``) or a ``.ladruno`` results file and returns at once; the app
pairs a ``.ladruno`` with the ``<stem>.h5`` beside it. Our viewer is ladruno
only (#2655): any other results file is refused by name.

``python -m apeGmsh.viewers render <path> …`` writes stills, each flag one
``apegmsh-view/1`` shot drawn by apeGmshViewer (ADR 0128 slice 6; the parity
plan). A standalone ``model.h5`` is ``fem.render``; results must be a
``.ladruno`` beside its ``<stem>.h5`` (R22b, R31). The studio MCP shells here.
The first token must be exactly ``render``; a file named ``render.h5`` still
opens the app.

apeGmshViewer is Windows-only today. Without it either command exits 2 with
the message saying how to install it (G9).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional, Sequence


def _open_results(path: Path, model_h5: Optional[Path]):
    """Pick the right reader by extension.

    Delegates to :func:`apeGmsh.results._open.open_results` — the
    dispatch belongs beside the readers, and the session render door
    (ADR 0098 S5c) needs it without importing this module, which flips
    at S6. Kept as a wrapper so this CLI's ``sys.exit(2)`` contract for
    a ``.mpco`` without its sibling archive is unchanged.
    """
    from apeGmsh.results._open import open_results

    try:
        return open_results(path, model_h5)
    except ValueError as exc:
        if "--model-h5" in str(exc):
            print(f"error: {exc}", file=sys.stderr)
            sys.exit(2)
        raise


def _is_model_only(path: Path) -> bool:
    """True when ``path`` is a standalone ``model.h5`` (no results stages).

    ``.mpco`` / ``.ladruno`` are always results. A native results file
    carries ``/stages``. A FEMData ``to_h5`` archive has ``/meta`` and
    ``/nodes`` at the root and no ``/stages`` — that is ``fem.render``.
    Unreadable files return False so ``_open_results`` can raise.
    """
    if path.suffix.lower() in {".mpco", ".ladruno"}:
        return False
    try:
        import h5py
        with h5py.File(path, "r") as f:
            if "stages" in f:
                return False
            if any(str(k).startswith("MODEL_STAGE[") for k in f.keys()):
                return False
            info = (f["INFO"] if "INFO" in f else None)
            if info is not None and "GENERATOR" in info.attrs:
                return False
            return "meta" in f and "nodes" in f
    except Exception:
        return False


def _open_fem(path: Path):
    # ADR 0014: viewers/ may not import apeGmsh.mesh. OpenSeesModel.from_h5
    # is already allowed on this CLI (Phase 8) and yields .fem.
    from apeGmsh.opensees import OpenSeesModel
    return OpenSeesModel.from_h5(path).fem


def _parse_deform_flag(text: str):
    """``SCALE`` or ``FIELD,SCALE`` — same shapes as ``results.render``."""
    raw = str(text).strip()
    if "," in raw:
        field, scale = raw.split(",", 1)
        field = field.strip()
        if not field:
            raise argparse.ArgumentTypeError(
                "deform FIELD,SCALE needs a non-empty field name."
            )
        try:
            return (field, float(scale))
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"deform scale must be a number; got {scale!r}."
            ) from exc
    try:
        return float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "deform must be SCALE or FIELD,SCALE; "
            f"got {text!r}."
        ) from exc


def _parse_window_flag(text: str):
    """``WxH`` pixels, e.g. ``1280x720``."""
    raw = str(text).strip().lower()
    if raw.count("x") != 1:
        raise argparse.ArgumentTypeError(
            "window must be WxH (e.g. 1280x720)."
        )
    w_s, h_s = raw.split("x", 1)
    try:
        width, height = int(w_s), int(h_s)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "window must be WxH with integer pixels."
        ) from exc
    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError(
            "window dimensions must be positive."
        )
    return (width, height)


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv_list = list(sys.argv[1:] if argv is None else argv)
    if argv_list and argv_list[0] == "render":
        return _main_render(argv_list[1:])
    return _main_interactive(argv_list)


def _main_interactive(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m apeGmsh.viewers",
        description=(
            "Open a model.h5 or a .ladruno results file in apeGmshViewer. "
            "Use `python -m apeGmsh.viewers render …` to write stills."
        ),
    )
    parser.add_argument(
        "path",
        help="A model.h5, or a .ladruno with its <stem>.h5 beside it.",
    )
    args = parser.parse_args(argv)

    path = Path(args.path)
    if not path.exists():
        print(f"error: file not found: {path}", file=sys.stderr)
        return 2
    from apeGmsh.agent_view import ladruno_files, open_in_app

    try:
        if path.suffix.lower() == ".ladruno":
            ladruno_files(path)
        elif not _is_model_only(path):
            raise ValueError(
                f"{path.name} is not a model.h5 or a .ladruno: our viewer is "
                f"ladruno only (#2655). Record the run with `recorder ladruno` "
                f"(or convert it with Results.convert_mpco)."
            )
        if os.environ.get("APEGMSH_SKIP_VIEWER"):
            print("[skip viewer] APEGMSH_SKIP_VIEWER set")
            return 0
        open_in_app(path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def _main_render(argv: Sequence[str]) -> int:
    """``python -m apeGmsh.viewers render …`` — stills, no Qt event loop."""
    from apeGmsh.results._app_stills import _CAMERAS, _DEFAULT_WINDOW, _VIEWS

    default_window = f"{_DEFAULT_WINDOW[0]}x{_DEFAULT_WINDOW[1]}"
    parser = argparse.ArgumentParser(
        prog="python -m apeGmsh.viewers render",
        description=(
            "Write stills drawn by apeGmshViewer (ADR 0128), the same "
            "shots results.render / fem.render take in-process."
        ),
    )
    parser.add_argument(
        "path",
        help=(
            "A .ladruno results file (its <stem>.h5 beside it) or a "
            "standalone model.h5 (fem.render)."
        ),
    )
    parser.add_argument(
        "output",
        nargs="?",
        default=None,
        help="Output PNG (required unless --pack DIR).",
    )
    parser.add_argument(
        "--view",
        choices=sorted(_VIEWS),
        default="contour",
        help="Closed view set (default: contour). Unused with --pack.",
    )
    parser.add_argument(
        "--component",
        default=None,
        metavar="NAME",
        help="Nodal component (default: S1 default_contour_component).",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=-1,
        metavar="N",
        help="Step index (default: -1 = last). Out of range is an error.",
    )
    parser.add_argument(
        "--deform",
        type=_parse_deform_flag,
        default=None,
        help="SCALE or FIELD,SCALE (same as results.render deform=).",
    )
    parser.add_argument(
        "--camera",
        choices=sorted(_CAMERAS),
        default="iso",
        help="Closed camera set (default: iso).",
    )
    parser.add_argument(
        "--window",
        type=_parse_window_flag,
        default=_DEFAULT_WINDOW,
        metavar="WxH",
        help=f"Pixel size (default: {default_window}).",
    )
    parser.add_argument(
        "--pack",
        dest="pack",
        default=None,
        type=Path,
        metavar="DIR",
        help="Write results.render_pack(DIR) instead of one still.",
    )
    parser.add_argument(
        "--model-h5",
        dest="model_h5",
        default=None,
        type=Path,
        help=(
            "The model beside the .ladruno; it must be its <stem>.h5 "
            "(the app's stem rule)."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print {\"ok\": true, \"written\": [...]} instead of path lines.",
    )
    args = parser.parse_args(argv)

    path = Path(args.path)
    if not path.exists():
        print(f"error: file not found: {path}", file=sys.stderr)
        return 2

    if args.pack is not None and args.output is not None:
        print(
            "error: pass either OUTPUT.png or --pack DIR, not both.",
            file=sys.stderr,
        )
        return 2
    if args.pack is None and args.output is None:
        print(
            "error: OUTPUT.png is required unless --pack DIR is given.",
            file=sys.stderr,
        )
        return 2

    try:
        if _is_model_only(path):
            return _render_fem(path, args)
        return _render_results_app(path, args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        # No apeGmshViewer (G9), no <stem>.h5 beside a .ladruno, or a refusal.
        return _exit_error(exc, args)


def _render_fem(path: Path, args: argparse.Namespace) -> int:
    if args.pack is not None:
        msg = (
            "error: --pack requires a results file; "
            "there is no fem.render_pack."
        )
        if getattr(args, "as_json", False):
            print(json.dumps({"ok": False, "written": [], "error": msg}))
        else:
            print(msg, file=sys.stderr)
        return 2
    return _render_fem_app(path, args)


def _render_fem_app(path: Path, args: argparse.Namespace) -> int:
    """R1: the model file on disk is the spec's ``files.model``; no copy."""
    from apeGmsh.agent_view import mesh_spec, shoot
    from apeGmsh.results._app_stills import _SKIP_ENV, _app_camera, _app_size, _env_skips

    spec = mesh_spec(path, camera=_app_camera(args.camera), size=_app_size(args.window))
    if _env_skips():
        print(_SKIP_ENV)
        return _exit_written(None, as_json=getattr(args, "as_json", False))
    _, written = shoot(spec, {"mesh": Path(args.output)})
    return _exit_written(written["mesh"], as_json=getattr(args, "as_json", False))


def _render_results_app(path: Path, args: argparse.Namespace) -> int:
    """The results door: a ``.ladruno`` and its ``<stem>.h5``; under
    ``APEGMSH_SKIP_VIEWER=1`` any source skips, as in-process ``assess`` does."""
    from apeGmsh.agent_view import ladruno_files
    from apeGmsh.results._app_stills import _env_skips, app_pack, app_still

    files = None if _env_skips() else ladruno_files(path, args.model_h5)
    results = _open_results(path, args.model_h5 if files is None else Path(files["model"]))
    try:
        if args.pack is not None:
            written = app_pack(
                results, args.pack, files=files,
                camera=args.camera, window_size=args.window,
            )
        else:
            written = app_still(
                results, Path(args.output), files=files,
                view=args.view, component=args.component, step=args.step,
                deform=args.deform, camera=args.camera,
                window_size=args.window,
            )
    finally:
        results.close()
    return _exit_written(written, as_json=getattr(args, "as_json", False))


def _exit_error(exc: BaseException, args: argparse.Namespace) -> int:
    if getattr(args, "as_json", False):
        print(json.dumps({"ok": False, "written": [], "error": str(exc)}))
    else:
        print(f"error: {exc}", file=sys.stderr)
    return 2


def _exit_written(written, *, as_json: bool = False) -> int:
    """Skip (None / ()) is exit 0. Print each written Path (or JSON)."""
    paths: list[str] = []
    if written is None or written == ():
        paths = []
    elif isinstance(written, tuple):
        paths = [str(item) for item in written]
    else:
        paths = [str(written)]
    if as_json:
        print(json.dumps({"ok": True, "written": paths}))
    else:
        for item in paths:
            print(item)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
