"""``session.render`` — an offscreen still of one pane (ADR 0098 §1).

The session-side counterpart of ``render_results``: same offscreen
plotter, same theme, same camera defaults, same GL-skip discipline —
kept in this module (the VTK stills it shared moved onto apeGmshViewer). What differs is the picture source: the pane is
realized from the session IR (``realize_pane``), not from ``view=``
tokens; the closed picture space is the §4 slot catalog (amended ADR
0094 INV-10).

``APEGMSH_SKIP_VIEWER=1`` or no GL prints the ``[skip viewer]`` notice
and returns ``None`` — no file, no partial file.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from apeGmsh.results._app_stills import _resolve_camera

from ._realize import realize_pane

# The VTK still machinery, kept here for the session's ``render`` and
# ``export_animation`` alone since the still verbs moved onto apeGmshViewer
# (V5 PR2: ``viewers/render.py`` and ``viewers/_stills.py`` were deleted).
# It goes with the Qt results window.
_SKIP_ENV = "[skip viewer] APEGMSH_SKIP_VIEWER set"
_SKIP_GL = "[skip viewer] no GL context"
# VTK/pyvista raise these when the offscreen window cannot start.
# TypeError / ValueError / AttributeError are bugs and must propagate.
_GL_EXC = (RuntimeError, OSError)
_DEFAULT_WINDOW = (1280, 720)


def _env_skips() -> bool:
    return bool(os.environ.get("APEGMSH_SKIP_VIEWER"))


def _open_plotter(window_size: tuple[int, int]) -> Any:
    try:
        import pyvista as pv
        return pv.Plotter(off_screen=True, window_size=list(window_size))
    except _GL_EXC:
        print(_SKIP_GL)
        return None


def _apply_theme(plotter: Any) -> None:
    try:
        from apeGmsh.viewers.scene.background import apply_background
        from apeGmsh.viewers.ui.theme import THEME
        apply_background(plotter, THEME.current)
    except Exception:
        pass


def _apply_camera(plotter: Any, camera: str) -> None:
    if camera == "iso":
        plotter.view_isometric()
    elif camera == "xy":
        plotter.view_xy()
    elif camera == "xz":
        plotter.view_xz()
    else:
        plotter.view_yz()
    plotter.reset_camera()


def _screenshot(plotter: Any, path: "str | Path") -> Optional[Path]:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    # PyVista only writes known image suffixes; keep .png on the temp.
    tmp = out.with_name(out.stem + ".partial" + out.suffix)
    try:
        plotter.screenshot(str(tmp))
    except _GL_EXC:
        tmp.unlink(missing_ok=True)
        print(_SKIP_GL)
        return None
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    if not tmp.exists() or tmp.stat().st_size == 0:
        tmp.unlink(missing_ok=True)
        print(_SKIP_GL)
        return None
    tmp.replace(out)
    return out



if TYPE_CHECKING:
    from apeGmsh.results.session import MeshView, ResultsSession


def resolve_pane(session: "ResultsSession", pane: Any) -> Any:
    """The pane ``render`` / ``realize`` address (§1).

    ``None`` resolves to the session's only pane — with one pane no id
    is needed; more than one (or none) refuses loudly. A string is a
    stable pane id; a pane object must be a member of this session.
    """
    if pane is None:
        panes = session.panes
        if len(panes) == 1:
            return panes[0]
        raise ValueError(
            f"This session has {len(panes)} panes — address one by id "
            f"(have: {[p.id for p in panes]})."
        )
    if isinstance(pane, str):
        return session.pane(pane)
    return pane


def render_still(
    session: "ResultsSession",
    pane: Any,
    path: "str | Path",
    *,
    camera: Optional[str] = None,
    window_size: tuple[int, int] = _DEFAULT_WINDOW,
) -> Optional[Path]:
    """Write one still of ``pane``. Returns the Path or ``None`` on skip.

    ``camera=`` defaults to ``xy`` for a planar model, ``iso``
    otherwise (ADR 0094 Amendment 3) — same rule as ``results.render``.
    """
    from apeGmsh.results.session import MeshView

    view = resolve_pane(session, pane)
    if not isinstance(view, MeshView):
        raise NotImplementedError(
            f"session.render writes stills of mesh panes; pane "
            f"{view.id!r} is a plot pane. The still of those same "
            f"queries is results.plot (§10's own routing), and "
            f"session.realize(pane) hands you the arrays. A plot pane "
            f"draws to a live Qt canvas (S4-2); an OFFSCREEN chart "
            f"still is a separate thing — its size, dpi and palette "
            f"are none of them settled here — and belongs with the S5 "
            f"snapshot render."
        )
    results = session.results
    if results is None:
        raise RuntimeError(
            "This session has no Results bound — construct it via "
            "results.session() to realize or render."
        )
    if results.fem is None:
        raise RuntimeError(
            "session.render requires a bound FEMData "
            "(construct with model= / model_h5= or call results.bind)."
        )
    camera = _resolve_camera(camera, results.fem.nodes.coords)
    if _env_skips():
        print(_SKIP_ENV)
        return None

    from ..backends import PyVistaQtBackend

    plotter = None
    try:
        plotter = _open_plotter(window_size)
        if plotter is None:
            return None
        _apply_theme(plotter)
        backend = PyVistaQtBackend(plotter)
        realize_pane(session, view, backend)
        _apply_camera(plotter, camera)
        return _screenshot(plotter, path)
    finally:
        if plotter is not None:
            try:
                plotter.close()
            except Exception:
                pass


__all__ = ["render_still", "resolve_pane"]
