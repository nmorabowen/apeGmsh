"""The app's source files for a ``Results`` (R22b): the fork-format half of
:mod:`apeGmsh.results._app_stills`.

apeGmshViewer reads one results format, the ``.ladruno`` beside its
``<stem>.h5`` (the #2655 ruling, "our viewer is ladruno only"), so the checks
that name that format live here, behind the fork seam, and the stills module
stays format-neutral.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from apeGmsh.agent_view import ladruno_files

_SUFFIX = ".ladruno"


def is_app_source(path: Any) -> bool:
    """True when ``path`` is a ``.ladruno`` file name (the app's only results format)."""
    return path is not None and Path(path).suffix.lower() == _SUFFIX


def viewer_source(results: Any) -> str:
    """``results.viewer()``'s file: the ``.ladruno`` :attr:`Results.path` names,
    with ``<stem>.h5`` beside it. Any other source is refused by name."""
    source = results.path
    if not is_app_source(source):
        name = "these in-memory Results" if source is None else Path(source).name
        raise ValueError(
            f"results.viewer() opens apeGmshViewer, and our viewer is ladruno only "
            f"(#2655): {name} is not a .ladruno file. Record the run with "
            f"`recorder ladruno` (or convert it with Results.convert_mpco) and open "
            f"it with Results.from_ladruno."
        )
    ladruno_files(source)  # <stem>.h5 must be beside it
    return str(source)


def gauss_source_refusal(path: Any) -> str:
    """The refusal for a stored Gauss component of a source the app cannot read."""
    return f"a stored Gauss component is drawn from a .ladruno only (R22b); {path} is not one"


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
