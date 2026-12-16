"""Stills and launchers on apeGmshViewer, the one viewer (V5, 2026-12-16 ruling).

Every still verb (``results.render``, ``results.render_pack``,
``fem.render``, ``g.mesh.render``) and every launcher (``results.viewer()``,
``fem.viewer()``, ``g.mesh.viewer()``) goes through the app: a still is one
``apegmsh-view/1`` shot drawn by :func:`apeGmsh.agent_view.shoot`, and a
launcher starts the app on a file with :func:`apeGmsh.agent_view.open_in_app`.
The VTK stills are gone. The app is Windows-only today, so off Windows these
verbs raise :class:`FileNotFoundError` from :func:`~apeGmsh.agent_view.find_viewer`.

Each ``view=`` token maps to one shot (the parity plan,
``internal_docs/plan_viewer_agent_stills_parity.md``):

| view | shot |
|---|---|
| ``mesh`` | camera only |
| ``contour`` | the stage and step, and the component as the app's contour (R13, R16b, R16c) |
| ``deformed`` | as ``contour``, plus a displacement warp (auto-scaled when no scale, G3) |
| ``reactions`` | refused (G1) |

Results are drawn from the ``.ladruno`` :attr:`Results.path` names and the
``<stem>.h5`` beside it (R22b): "our viewer is ladruno only" (#2655).

``APEGMSH_SKIP_VIEWER=1`` returns ``None`` (or ``()``), prints the
``[skip viewer]`` notice and never starts the app.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import warnings
from pathlib import Path
from typing import Any, Optional, Union

from apeGmsh import agent_view
from apeGmsh.agent_view import (
    CAMERAS,
    MODE_FIELDS,
    NODAL_FIELDS,
    SPEC_VERSION,
    ladruno_files,
    mesh_spec,
    shoot,
)
from apeGmsh.results.readers._ladruno_element_io import (
    _block_canonicals,
    is_fiber_token,
    parse_blocks,
    resolve_generic_gauss_blocks,
)
from apeGmsh.results.readers._ladruno_multi import discover_partition_files

DeformArg = Union[float, tuple[str, float], None]

_SKIP_ENV = "[skip viewer] APEGMSH_SKIP_VIEWER set"
_DEFAULT_WINDOW = (1280, 720)
_HISTORY_LABEL = "[matplotlib]"
_VIEWS: frozenset[str] = frozenset({"mesh", "contour", "deformed", "reactions"})
_CAMERAS: frozenset[str] = frozenset({"iso", "xy", "xz", "yz"})
_AXES = ("x", "y", "z")
#: The session path's auto-deform rule: the largest |u| becomes this fraction
#: of the model diagonal (``studio/_verbs.py`` keeps the same number).
_DEFORM_FRACTION = 0.12


def _env_skips() -> bool:
    return bool(os.environ.get("APEGMSH_SKIP_VIEWER"))


# =====================================================================
# Token validation (the closed view= / camera= / deform= sets, ADR 0094)
# =====================================================================


def _require_view(view: str) -> str:
    token = str(view)
    if token not in _VIEWS:
        raise ValueError(f"view must be one of {sorted(_VIEWS)}; got {view!r}.")
    return token


def _require_camera(camera: str) -> str:
    token = str(camera)
    if token not in _CAMERAS:
        raise ValueError(f"camera must be one of {sorted(_CAMERAS)}; got {camera!r}.")
    return token


def _resolve_camera(camera: Optional[str], coords: Any) -> str:
    """ADR 0094 Amendment 3: ``camera=None`` is ``xy`` for a planar model and
    ``iso`` otherwise; an explicit value (``"iso"`` included) is honoured."""
    if camera is None:
        from apeGmsh.results._geometry import is_planar

        camera = "xy" if is_planar(coords) else "iso"
    return _require_camera(camera)


def _require_deform(deform: DeformArg) -> Optional[tuple[str, Optional[float]]]:
    """``None``; a number is ``('displacement', scale)``; a ``(field, scale)`` pair as given."""
    if deform is None:
        return None
    if isinstance(deform, (int, float)) and not isinstance(deform, bool):
        return ("displacement", float(deform))
    if isinstance(deform, (tuple, list)) and len(deform) == 2:
        return (str(deform[0]), float(deform[1]))
    raise ValueError(
        "deform must be None, a number (displacement scale), "
        f"or a (field, scale) pair; got {deform!r}."
    )


def _app_camera(camera: str) -> str:
    return CAMERAS[_require_camera(camera)]


def _app_size(window_size: tuple[int, int]) -> list[int]:
    width, height = window_size
    return [int(width), int(height)]


# =====================================================================
# Launchers
# =====================================================================


def open_results(results: Any) -> "Optional[subprocess.Popen[bytes]]":
    """``results.viewer()``: the app on the ``.ladruno`` and its ``<stem>.h5``."""
    if _env_skips():
        print(_SKIP_ENV)
        return None
    source = results.path
    if source is None or not str(source).lower().endswith(".ladruno"):
        name = "these in-memory Results" if source is None else Path(source).name
        raise ValueError(
            f"results.viewer() opens apeGmshViewer, and our viewer is ladruno only "
            f"(#2655): {name} is not a .ladruno file. Record the run with "
            f"`recorder ladruno` (or convert it with Results.convert_mpco) and open "
            f"it with Results.from_ladruno."
        )
    ladruno_files(source)  # <stem>.h5 must be beside it
    return agent_view.open_in_app(source)


def open_fem(fem: Any, name: str = "model") -> "Optional[subprocess.Popen[bytes]]":
    """``fem.viewer()`` / ``g.mesh.viewer()``: write the snapshot to a model file
    the app opens. The file stays in a fresh temporary folder (the app reads it
    after this returns) and its path is printed."""
    if _env_skips():
        print(_SKIP_ENV)
        return None
    folder = Path(tempfile.mkdtemp(prefix="apegmsh-view-"))
    model = folder / f"{name or 'model'}.h5"
    fem.to_h5(str(model))
    print(f"[viewer] opening {model}")
    return agent_view.open_in_app(model)


# =====================================================================
# Mesh stills
# =====================================================================


def render_fem(
    fem: Any,
    path: "str | Path",
    *,
    camera: Optional[str] = None,
    window_size: tuple[int, int] = _DEFAULT_WINDOW,
) -> Optional[Path]:
    """``fem.render``: one undeformed mesh shot through a temporary ``model.h5`` (G7)."""
    camera = _resolve_camera(camera, fem.nodes.coords)
    if _env_skips():
        print(_SKIP_ENV)
        return None
    with tempfile.TemporaryDirectory(prefix="apegmsh-fem-") as tmp:
        model = Path(tmp) / "model.h5"
        fem.to_h5(str(model))
        spec = mesh_spec(model, camera=_app_camera(camera), size=_app_size(window_size))
        _, written = shoot(spec, {"mesh": Path(path)})
    return written["mesh"]


# =====================================================================
# Results stills
# =====================================================================


def render_results_still(
    results: Any,
    path: "str | Path",
    *,
    view: str = "contour",
    component: Optional[str] = None,
    step: int = -1,
    deform: DeformArg = None,
    camera: Optional[str] = None,
    window_size: tuple[int, int] = _DEFAULT_WINDOW,
) -> Optional[Path]:
    """``results.render``: one shot of the ``.ladruno`` (R22b)."""
    files = None if _env_skips() else results_files(results, "render")
    return app_still(
        results, path, files=files,
        view=view, component=component, step=step, deform=deform,
        camera=camera, window_size=window_size,
    )


def render_results_pack(
    results: Any,
    out_dir: "str | Path",
    *,
    camera: Optional[str] = None,
    window_size: tuple[int, int] = _DEFAULT_WINDOW,
) -> tuple[Path, ...]:
    """``results.render_pack``: the canned pack as one spec (G5)."""
    files = None if _env_skips() else results_files(results, "render_pack")
    return app_pack(results, out_dir, files=files, camera=camera, window_size=window_size)


def default_contour_component(results: Any) -> Optional[str]:
    """The S1 starter heuristic (uz, ux, uy, then the first nodal component in
    canonical-axis order) over every stage's nodal components (the scoped
    stage's only, on a stage-scoped Results). ``None`` when nothing nodal is recorded."""
    nodal: set[str] = set()
    for stage in _pack_stages(results):
        try:
            nodal.update(results.stage(stage.id).nodes.available_components())
        except Exception:
            continue
    if not nodal:
        return None
    for comp in ("displacement_z", "displacement_x", "displacement_y"):
        if comp in nodal:
            return comp
    return sorted(nodal, key=_component_sort_key)[0]


#: Canonical axis order of the S1 starter. Tensor indices first, so
#: ``stress_xz`` does not split as ``z``.
_AXIS_ORDER: dict[str, int] = {
    "xx": 10, "yy": 11, "zz": 12, "xy": 13, "yz": 14, "xz": 15,
    "x": 0, "y": 1, "z": 2,
}


def _component_sort_key(name: str) -> tuple[int, str]:
    for suffix, rank in _AXIS_ORDER.items():
        if name.endswith("_" + suffix):
            return (rank, name)
    return (999, name)


def _resolve_stage(results: Any) -> str:
    """The stage a still draws (X2-g, #1742): the scoped stage, else the only
    one, else the LAST. A scope naming no stage in the file raises."""
    stages = list(results.stages)
    if not stages:
        raise RuntimeError("results.render requires at least one stage.")
    scoped = getattr(results, "_stage_id", None)
    if scoped is not None:
        if not any(str(s.id) == str(scoped) for s in stages):
            raise RuntimeError(
                f"results.render: the scoped stage {scoped!r} is not in "
                f"this results file (stages: {[s.id for s in stages]})."
            )
        return str(scoped)
    return str(stages[-1].id)


def _warn_if_unscoped(results: Any, verb: str) -> None:
    """Warn when a still falls back to the last of several stages (#1750)."""
    if getattr(results, "_stage_id", None) is not None:
        return
    stages = list(results.stages)
    if len(stages) <= 1:
        return
    last = stages[-1]
    name = getattr(last, "name", None) or last.id
    warnings.warn(
        f"results.{verb}() on a Results with {len(stages)} stages and "
        f"none selected draws the LAST stage, {name!r}. Pick one with "
        f"results.stage({name!r}).{verb}(...) (any stage name or id).",
        UserWarning,
        stacklevel=4,
    )


def _pack_stages(results: Any) -> list[Any]:
    scoped = getattr(results, "_stage_id", None)
    stages = list(results.stages)
    if scoped is None:
        return stages
    return [s for s in stages if str(s.id) == str(scoped)]


def _resolve_step(results: Any, stage_id: str, step: int) -> int:
    n = int(results.stage(stage_id).n_steps)
    if n <= 0:
        raise ValueError("results.render has no steps to index.")
    idx = int(step)
    if idx < 0:
        idx = n + idx
    if idx < 0 or idx >= n:
        raise ValueError(
            f"step={step!r} is out of range for {n} step(s) "
            f"(valid 0..{n - 1}, or Python negatives)."
        )
    return idx


class ContourDataError(RuntimeError, ValueError):
    """No data for the requested contour component (a ``RuntimeError`` and a
    ``ValueError``, as both former callers caught one or the other)."""


def _contour_topology(results: Any, stage_id: str, quantity: str) -> str:
    """``"nodes"`` or ``"gauss"``: where ``quantity`` comes from, recorded or
    derived; loud when the stage can produce it at neither level."""
    from apeGmsh.results import _shell_thickness
    from apeGmsh.results._derived import available_derived, is_shell_derived

    components = results.inspect.components(stage=stage_id)
    nodal, gauss = set(components.get("nodes", ())), set(components.get("gauss", ()))
    if quantity in nodal:
        return "nodes"
    if quantity in gauss:
        return "gauss"
    if is_shell_derived(quantity) and not _shell_thickness.is_resolvable(
        getattr(results, "model", None),
    ):
        raise ContourDataError(
            f"Contour quantity {quantity!r} needs the shell thickness, and none "
            f"could be read from this model's section records. Read it directly "
            f"with results.elements.gauss.get(component={quantity!r}, thickness=<t>)."
        )
    if quantity in available_derived(nodal):
        return "nodes"
    if quantity in available_derived(gauss):
        return "gauss"
    raise ContourDataError(
        f"Contour quantity {quantity!r} is not recorded in stage {stage_id!r}, "
        f"and cannot be derived from what is (nodal: {sorted(nodal)}; gauss: "
        f"{sorted(gauss)}). Use results.inspect.diagnose({quantity!r}) for the "
        f"routing detail."
    )


def _require_deform_field(results: Any, stage_id: str, field: str) -> None:
    """Refuse before drawing: never write an undeformed 'deformed' still."""
    try:
        recorded = set(results.stage(stage_id).nodes.available_components())
    except Exception:
        recorded = set()
    if not any(f"{field}_{axis}" in recorded for axis in _AXES):
        raise ValueError(
            f"view='deformed' needs a recorded {field}_* field; none is present."
        )


def _extrema_node(results: Any, component: str) -> Optional[int]:
    """Node id of max |component| at the last step."""
    import numpy as np

    try:
        slab = results.nodes.get(component=component, time=-1)
    except Exception:
        return None
    values = np.asarray(slab.values)
    ids = np.asarray(slab.node_ids)
    if values.size == 0 or ids.size == 0:
        return None
    row = values[-1] if values.ndim >= 2 else values
    row = np.asarray(row, dtype=np.float64).reshape(-1)
    if row.size != ids.size:
        return None
    finite = np.isfinite(row)
    if not finite.any():
        return None
    masked = np.where(finite, np.abs(row), -1.0)
    return int(ids[int(np.argmax(masked))])


def _try_history(results: Any, path: "str | Path", component: Optional[str]) -> Optional[Path]:
    """Matplotlib history at the extrema node, labelled ``[matplotlib]`` (G6)."""
    if component is None:
        return None
    node = _extrema_node(results, component)
    if node is None:
        return None
    try:
        import matplotlib
        try:
            matplotlib.use("Agg")
        except Exception:
            pass
        import matplotlib.pyplot as plt
    except Exception:
        return None
    out = Path(path)
    try:
        ax = results.plot.history(node=node, component=component)
        series_len = len(ax.lines[0].get_xdata()) if ax.lines else 0
        if series_len < 2:
            plt.close(ax.figure)
            return None
        ax.set_title(f"{_HISTORY_LABEL} history at node {node} ({component})")
        out.parent.mkdir(parents=True, exist_ok=True)
        ax.figure.savefig(out)
        plt.close(ax.figure)
    except Exception:
        return None
    if not out.exists() or out.stat().st_size == 0:
        return None
    return out


def results_files(results: Any, verb: str) -> dict[str, str]:
    """The spec's ``files`` for a ``Results`` (R22b): only the ``.ladruno`` its
    :attr:`Results.path` names, with ``<stem>.h5`` beside it. A ``to_units`` view
    and a ``fem=`` / ``bind()`` override (``_require_pair_fem``) are refused."""
    source = results.path
    if source is None:
        raise ValueError(
            f"results.{verb} draws through apeGmshViewer, which reads a .ladruno "
            f"file; these Results have no source file (ADR 0122 D1; R22b). Open "
            f"the run's .ladruno with Results.from_ladruno."
        )
    if results.units != results.source_units:
        raise ValueError(
            f"results.{verb} draws {Path(source).name} as recorded, in "
            f"{results.source_units}; a to_units({results.units!r}) view is held "
            f"only in memory, so it is refused (R22b). Render the Results the "
            f".ladruno opened, without to_units."
        )
    files = ladruno_files(source)
    _require_pair_fem(results, files, verb)
    return files


def _require_pair_fem(results: Any, files: dict[str, str], verb: str) -> None:
    """R22b: a stamped ``fem_hash`` must be ``<stem>.h5``'s, and the bound FEMData its
    mesh: the same node ids and coordinates, and the same cells as a multiset of node-id
    sets (element ids, type names and node order differ by writer)."""
    import h5py
    import numpy as np

    from apeGmsh.opensees import OpenSeesModel

    pair, model = OpenSeesModel.from_h5(files["model"]), Path(files["model"]).name
    with h5py.File(files["results"], "r") as h5:
        stamp = h5["INFO/PROVENANCE"].attrs.get("fem_hash") if "INFO/PROVENANCE" in h5 else None
    stamp = stamp.decode() if isinstance(stamp, bytes) else stamp
    if stamp is not None and pair.lineage.fem_hash and str(stamp) != pair.lineage.fem_hash:
        raise ValueError(
            f"the .ladruno and {model} do not pair: its stamped fem_hash {stamp} is not "
            f"{model}'s {pair.lineage.fem_hash} (R22b). Write the model the run used as {model}."
        )

    def nodes(f: Any) -> list:
        return sorted(zip(np.asarray(f.nodes.ids).tolist(), np.asarray(f.nodes.coords, dtype=float).tolist()))

    def cells(f: Any) -> list:
        return sorted(tuple(sorted(row)) for g in f.elements for row in np.asarray(g.connectivity).tolist())
    mine, theirs = cells(results.fem), cells(pair.fem)
    # Either side without elements (a .ladruno MODEL group may record nodes only): nodes decide alone.
    if nodes(results.fem) == nodes(pair.fem) and (not mine or not theirs or mine == theirs):
        return
    raise ValueError(
        f"results.{verb} draws {model}'s mesh, but these Results are bound "
        f"to another FEMData (a fem= or bind() override, R22b). Render them without it."
    )


def _stage_index(results: Any, stage_id: str) -> int:
    for i, stage in enumerate(results.stages):
        if str(stage.id) == str(stage_id):
            return i
    raise RuntimeError(f"stage {stage_id!r} is not in this results file")


def _app_contour(results: Any, stage_id: str, component: str) -> dict[str, str]:
    """A recorded nodal axis component (R13), a stored Gauss component (R16b) or a von Mises
    scalar of a Gauss tensor (R16c) as the app's contour; anything else is refused, never guessed."""
    topology = _contour_topology(results, stage_id, component)
    stage = results.stage(stage_id)
    prefix, _, axis = component.rpartition("_")
    table = MODE_FIELDS if stage.kind == "mode" else NODAL_FIELDS
    if component in set(stage.nodes.available_components()) and axis in _AXES and prefix in table:
        return {"field": table[prefix], "component": axis}
    gauss = results.inspect.components(stage=stage_id).get("gauss", ())
    if component in gauss:
        return _app_gauss_contour(results, component)
    if topology == "gauss" and component in ("von_mises_stress", "von_mises_strain"):
        # The app derives it in the one element field holding every Voigt column of the tensor, at one mode (state/contour.ts elementContourFields); a skip's stand-in (R22b) names no mode.
        cols = {c: _app_gauss_contour(results, c) for c in sorted(gauss) if c.rpartition("_")[0] == axis and c.rpartition("_")[2] in ("xx", "yy", "zz", "xy", "yx", "yz", "zy", "xz", "zx")}
        picks = {(s["field"], s["gauss"]) for s in cols.values() if "gauss" in s}
        if len(picks) > 1 or not cols:
            raise ContourDataError(f"{component!r} is drawn from one element field holding its whole tensor at one Gauss mode only (R16c); its columns are {sorted((c, s['component'], s.get('gauss')) for c, s in cols.items())}")
        return {**next(iter(cols.values())), "component": component}
    raise ContourDataError(f"component {component!r} has no apegmsh-view/1 contour here: the stills draw a recorded nodal axis component of {sorted(table)} (e.g. displacement_z), a stored "
                           "Gauss component (e.g. stress_xx) or von_mises_stress / von_mises_strain of a Gauss tensor. For another one, write a spec and call apeGmsh.agent_view.render_stills.")


def _app_gauss_contour(results: Any, component: str) -> dict[str, str]:
    """R16b: the app names a ``.ladruno`` Gauss column ``<token>/<label>`` (the file's own
    COMP_NAMES label) in the element field ``<token>`` (``reader/ladrunoElements.ts``):
    the column this reader reads as ``component`` (``_block_canonicals``), one in every
    part of the set the app opens, or refused. A block renamed in place (the shell
    families, ``_name_shell_blocks``) keeps the file's label at the same position. The
    mode is v1's averaged still: ``gauss_cell_averaged`` at one Gauss point, else
    ``gauss_node`` (the app labels its per-group fallback). Any other source is drawn nothing, so it passes only under the skip."""
    import h5py

    if results.path is None or Path(results.path).suffix.lower() != ".ladruno":
        if not _env_skips():
            raise ContourDataError(f"a stored Gauss component is drawn from a .ladruno only (R22b); {results.path} is not one")
        return {"field": component, "component": component, "source": "element"}
    hits: set[tuple[str, str, bool]] = set()
    n_gauss = 0
    for part in discover_partition_files(results.path):
        with h5py.File(part, "r") as h5:
            for stage in (h5[k] for k in h5 if k.startswith("MODEL_STAGE[")):
                on = stage["RESULTS/ON_ELEMENTS"] if "RESULTS/ON_ELEMENTS" in stage else {}
                for token, key in ((t, k) for t in on if not is_fiber_token(t) for k in on[t]):
                    try:
                        blocks = parse_blocks(on[token][key])
                    except (KeyError, ValueError):
                        continue
                    filed = {(o.col_start, o.gauss_id): o.comp_names for o in blocks}
                    gauss = [b for b in resolve_generic_gauss_blocks(blocks, token=token, bucket_key=key) if b.gauss_id >= 0]
                    for b in gauss:
                        own = filed.get((b.col_start, b.gauss_id)) if b.catalog_named else b.comp_names
                        own = own if own is not None and len(own) == len(b.comp_names) else None
                        for i in (i for i, c in enumerate(_block_canonicals(token, b)) if c == component):
                            hits.add((token, own[i] if own else b.comp_names[i], own is None))
                            n_gauss = max(n_gauss, len(gauss))
    if len(hits) != 1 or next(iter(hits))[2]:
        raise ContourDataError(f"stored Gauss component {component!r} is not one column the app names in {Path(results.path).name}: {sorted(h[:2] for h in hits) or 'none'}"
                               f"{' (named by the response catalog, not by the file)' if any(h[2] for h in hits) else ''} (R16b).")
    token, label, _ = next(iter(hits))
    mode = "cell_averaged" if n_gauss <= 1 else "node"
    return {"field": token, "component": f"{token}/{label}", "source": "element", "gauss": mode}


def _auto_deform_scale(results: Any, stage_id: str, step: int) -> float:
    """G3: the largest |u| component at the drawn step becomes ``_DEFORM_FRACTION``
    of the model diagonal; 1 when either is zero."""
    import numpy as np

    from apeGmsh.results._geometry import model_diagonal

    stage = results.stage(stage_id)
    recorded = set(stage.nodes.available_components())
    max_d = 0.0
    for axis in _AXES:
        name = f"displacement_{axis}"
        if name not in recorded:
            continue
        values = np.asarray(stage.nodes.get(component=name, time=step).values, dtype=float)
        finite = values[np.isfinite(values)]
        if finite.size:
            max_d = max(max_d, float(np.abs(finite).max()))
    diag = model_diagonal(np.asarray(results.fem.nodes.coords, dtype=float))
    if max_d > 0.0 and diag > 0.0:
        return float(_DEFORM_FRACTION * diag / max_d)
    return 1.0


def _require_fem(results: Any, verb: str) -> None:
    if results.fem is None:
        raise RuntimeError(
            f"results.{verb} requires a bound FEMData "
            "(construct with model= / model_h5= or call results.bind)."
        )


def app_shot_for_view(
    results: Any,
    *,
    name: str,
    view: str,
    component: Optional[str],
    step: int,
    deform: DeformArg,
    camera: str,
) -> dict[str, Any]:
    """One ``apegmsh-view/1`` shot for a ``view=`` token (parity plan R9-R22): the
    stage by index (R22); ``reactions`` (G1) and a velocity or acceleration warp (G4)
    refused; ``deformed`` with no scale auto-scaled (G3)."""
    view = _require_view(view)
    deform_spec = _require_deform(deform)
    if view == "reactions":
        raise ValueError(
            "view='reactions' has no apegmsh-view/1 still (parity plan G1, "
            "dropped 2026-11-02). Contour reaction_force_<axis> instead."
        )
    if deform_spec is not None and view != "mesh" and deform_spec[0] != "displacement":
        raise ValueError(
            f"apegmsh-view/1 warps by displacement only (parity plan G4, "
            f"dropped 2026-11-02); deform field {deform_spec[0]!r} is refused."
        )
    shot: dict[str, Any] = {"name": name, "camera": _app_camera(camera)}
    if view == "mesh":
        return shot
    stage_id = _resolve_stage(results)
    step_i = _resolve_step(results, stage_id, step)
    quantity = component or default_contour_component(results)
    if quantity is None:
        raise ValueError(
            "view='contour'/'deformed' needs a nodal component; "
            "none is recorded. Pass component= explicitly."
        )
    shot["stage"] = _stage_index(results, stage_id)
    shot["step"] = step_i
    shot["contour"] = _app_contour(results, stage_id, quantity)
    if view == "deformed" or deform_spec is not None:
        _require_deform_field(results, stage_id, "displacement")
        scale = deform_spec[1] if deform_spec is not None else None
        if scale is None:
            scale = _auto_deform_scale(results, stage_id, step_i)
        shot["deform"] = {"scale": float(scale)}
    return shot


def app_still(
    results: Any,
    path: "str | Path",
    *,
    files: Optional[dict[str, str]],
    view: str = "contour",
    component: Optional[str] = None,
    step: int = -1,
    deform: DeformArg = None,
    camera: Optional[str] = None,
    window_size: tuple[int, int] = _DEFAULT_WINDOW,
) -> Optional[Path]:
    """``results.render`` drawn by apeGmshViewer from ``files`` (:func:`ladruno_files`):
    the written Path, ``None`` only under ``APEGMSH_SKIP_VIEWER=1``;
    ``AgentViewError`` on a refusal, ``FileNotFoundError`` without the app (G9)."""
    _warn_if_unscoped(results, "render")
    _require_fem(results, "render")
    camera = _resolve_camera(camera, results.fem.nodes.coords)
    shot = app_shot_for_view(
        results, name="still", view=view, component=component, step=step,
        deform=deform, camera=camera,
    )
    if files is None or _env_skips():
        print(_SKIP_ENV)
        return None
    spec = {"spec": SPEC_VERSION, "chrome": "model", "files": dict(files), "size": _app_size(window_size), "shots": [shot]}
    _, written = shoot(spec, {"still": Path(path)})
    return written["still"]


def app_pack_spec(
    results: Any,
    *,
    files: dict[str, str],
    camera: str,
    window_size: tuple[int, int],
) -> dict[str, Any]:
    """G5: the canned pack as ONE ``apegmsh-view/1`` spec (R23-R28): ``mesh``, then
    ``contour`` and ``deformed`` (only with a displacement) at the last step with the
    default component. No ``reactions`` (G1); ``history.png`` stays matplotlib (G6)."""
    shots = [app_shot_for_view(
        results, name="mesh", view="mesh", component=None, step=-1,
        deform=None, camera=camera,
    )]
    component = _pack_component(results)
    if component is not None:
        shots.append(app_shot_for_view(
            results, name="contour", view="contour", component=component,
            step=-1, deform=None, camera=camera,
        ))
        # No recorded displacement: the deformed still is left out, as v1.
        if _has_displacement(results, _resolve_stage(results)):
            shots.append(app_shot_for_view(
                results, name="deformed", view="deformed", component=component,
                step=-1, deform=None, camera=camera,
            ))
    return {"spec": SPEC_VERSION, "chrome": "model", "files": dict(files), "size": _app_size(window_size), "shots": shots}


def _pack_component(results: Any) -> Optional[str]:
    try:
        return default_contour_component(results)
    except (RuntimeError, ValueError):
        return None


def _has_displacement(results: Any, stage_id: str) -> bool:
    recorded = set(results.stage(stage_id).nodes.available_components())
    return any(f"displacement_{axis}" in recorded for axis in _AXES)


def app_pack(
    results: Any,
    out_dir: "str | Path",
    *,
    files: Optional[dict[str, str]],
    camera: Optional[str] = None,
    window_size: tuple[int, int] = _DEFAULT_WINDOW,
) -> tuple[Path, ...]:
    """``results.render_pack`` drawn by apeGmshViewer from ``files``: a PNG per shot
    of :func:`app_pack_spec`, the app's ``manifest.json`` (ADR 0128 D3) and
    ``history.png``; the PNG paths in pack order, ``()`` only under the skip."""
    _warn_if_unscoped(results, "render_pack")
    _require_fem(results, "render_pack")
    if files is None or _env_skips():
        print(_SKIP_ENV)
        return ()
    camera = _resolve_camera(camera, results.fem.nodes.coords)
    spec = app_pack_spec(results, files=files, camera=camera, window_size=window_size)
    dest = Path(out_dir)
    targets = {shot["name"]: dest / f"{shot['name']}.png" for shot in spec["shots"]}
    manifest, written = shoot(spec, targets)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    paths = [written[shot["name"]] for shot in spec["shots"]]
    history = _try_history(results, dest / "history.png", _pack_component(results))
    if history is not None:
        paths.append(history)
    return tuple(paths)


__all__ = [
    "ContourDataError",
    "app_pack",
    "app_pack_spec",
    "app_shot_for_view",
    "app_still",
    "default_contour_component",
    "open_fem",
    "open_results",
    "render_fem",
    "render_results_pack",
    "render_results_still",
    "results_files",
]
