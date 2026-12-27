"""``LadrunoReader`` — reads a single ``.ladruno`` HDF5 file.

The Ladruno recorder is the fork's *canonical* recorder; this reader is
the sibling of :class:`apeGmsh.results.readers._mpco.MPCOReader`. Per the
canonicity contract it reads the file **direct** — HDF5 groups → the
``ResultsReader`` protocol slabs, lazily, with no transcode to a derived
on-disk representation.

Reads cover: file identity + ``FORMAT_VERSION`` window, stage enumeration,
time vectors, the self-describing FEM (``MODEL/`` →
:meth:`FEMData.from_ladruno_model`), nodal reads (``RESULTS/ON_NODES`` —
chunked ``DATA[T×nIds×nComp]``), element/gauss/line-station reads (L2b-2),
section-level line stations + fiber stress/strain (L2b-3), and layered-shell
layer state (written under the fiber tokens with several components per
layer, read into the MPCO reader's ``LayerSlab``, #1995). Spring reads
return empty slabs by design — a ``.ladruno`` has no distinct spring level
(zeroLength state flows through the element/gauss reads).

Key layout facts (verified against fork build ``605affeb``, FORMAT_VERSION 1):

* ``INFO`` attrs ``GENERATOR="Ladruno"``, ``FORMAT_VERSION`` (int).
* ``MODEL_STAGE[<k>]`` — integer-indexed stage groups, attr ``KIND``
  (``static``/``transient``/``eigen``).
* ``RESULTS/ON_NODES/<RESULT>`` (e.g. ``DISPLACEMENT``) — attr
  ``COMPONENTS`` (comma-joined labels ``"Ux,Uy"``); datasets ``ID[n,1]``,
  ``DATA[T,n,nComp]``, ``TIME[T]``, ``STEP[T]``.

A killed run (M2-S8 #3003; fork schema §7b.2 at ``ladruno-v20261116``): the
file opens by the reader rule (``_ladruno_open.open_ladruno``: plain, else
SWMR-read, else a repaired copy; the user's file is never written), and its
stages follow the stage rule (``_ladruno_open.stage_report``): a torn LAST
stage is skipped after a plain open or a repaired copy, and refused after an
SWMR-read open; an earlier stage that does not read refuses the file. On a
killed file (superblock flags other than 0x00) every stage is cut to T', the
fewest rows any of its streaming results holds in ``DATA``, ``TIME`` or
``STEP``: the time vector, and so every time-series read, stops there. A
cleanly closed file is read as it is. A live writer's lock is
``_ladruno_open.LadrunoFileBusyError``.
"""
from __future__ import annotations

import warnings
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, Optional, Sequence, cast

import numpy as np
from numpy import ndarray

from ..._vocabulary import PER_ELEMENT_NODAL_FORCES
from ...opensees._response_catalog import (
    PER_MATERIAL_STRAIN_CLASSES,
    catalog_token_for_keyword,
    gauss_routing_for_canonical,
    mpco_gauss_group_aliases,
    needs_per_material_strain,
    parse_mpco_element_key,
)
from .._slabs import (
    ElementActiveSlab,
    ElementSlab,
    FiberSlab,
    GaussSlab,
    LayerSlab,
    LineStationSlab,
    NodeSlab,
    SpringSlab,
)
from .._time import resolve_time_slice
from ..schema._versions import LADRUNO_SUPPORTED_FORMAT_VERSIONS
from . import _ladruno_element_io as _eio
from . import _mpco_element_io as _melem
from ._buckets import (
    _PROGRAM_STAGE_KINDS,
    PARTITION_REDUCTION_NONE,
    PARTITION_REDUCTIONS,
    ModeEntry,
    RotationMask,
    _empty_element_slab,
    _empty_fiber_slab,
    _empty_gauss_slab,
    _empty_layer_slab,
    _empty_line_station_slab,
    _empty_node_slab,
    _empty_spring_slab,
    attach_nodes_ndf,
    canonical_node_component,
    discover_modes,
    is_modal_result_name,
    locate_node_component,
    modal_components,
    mode_stage_layout,
    model_node_ids,
    partition_reduction_from_name,
    read_mode_shape,
    SNAPSHOTS_CLEAN,
    SNAPSHOTS_REFUSE,
    SNAPSHOTS_SKIP,
    torn_mode_snapshots,
)
from ._ladruno_element_io import SpatialDimUnknown
from ._ladruno_hyperslab import read_hyperslab
from ._ladruno_modes import (
    MODAL_ELEMENT_GROUP,
    ElementResults,
    ModeElementResultsMissing,
    mode_element_results,
    result_groups,
    stage_element_results,
)
from ._ladruno_open import (
    LadrunoStages,
    LadrunoStageSkippedWarning,
    STEP_SWMR,
    OpenedLadruno,
    open_ladruno,
    stage_report,
)
from ._ladruno_aem import AemStage, scan_aem_stages
from ._ladruno_particles import ParticleStage, scan_particle_stages
from ._mpco import MPCOStrainNotRecorded
from ._protocol import ResultLevel, StageInfo, TimeSlice

if TYPE_CHECKING:
    import h5py

    from ...mesh.FEMData import FEMData
    from ...opensees.opensees_model import OpenSeesModel
    from .._slabs import LocalAxes
    from ._buckets import RolesSource
    from ._tag_translation import ElementTagTranslator


_STAGE_PREFIX = "MODEL_STAGE["
_SUFFIX = ".ladruno"
#: ``PROVENANCE@writer``'s mark on a recorder transcode
#: (``_ladruno_writer._writer("recorders")``).
_TRANSCODE_MARK = "recorders->ladruno"

_DIM_UNKNOWN = (
    "no INFO/SPATIAL_DIM, and no single MODEL/NODES/COORDINATES width "
    "of 1, 2 or 3"
)


def _stage_sort_key(name: str) -> "tuple[int, str]":
    """Numeric-stamp sort key for ``MODEL_STAGE[<k>]`` group names."""
    try:
        return (int(name[len(_STAGE_PREFIX):].rstrip("]")), name)
    except ValueError:
        return (2**31, name)


# Ladruno stage KIND → protocol StageInfo.kind ("transient"|"static"|"mode").
# ``eigen`` is not a mode: the recorder promotes EVERY stage of a recorder
# that asks for ``modesOfVibration`` to ``KIND=eigen`` (it overwrites the
# ``-kind`` option, default ``static``), so a gravity stage recorded beside
# modes says ``eigen`` too. The stage keeps its steps as a ``static`` stage
# and each recorded mode becomes its own ``kind="mode"`` stage.
_KIND_MAP = {"static": "static", "transient": "transient", "eigen": "static"}


class StageKindMismatchWarning(UserWarning):
    """The program's stage kinds disagree with the ``.ladruno``'s ``KIND``s.

    The fork stamps each ``MODEL_STAGE`` with the kind it ran, so a
    disagreement means the program stages were paired onto the wrong
    file stages (order or count).  Per #2079 Q7 the file keeps its own
    ``MODEL_STAGE[<k>]`` names and kinds; select stages by those names
    or by id.
    """


def warn_stage_kind_conflicts(conflicts: "Sequence[str]") -> None:
    """Warn :class:`StageKindMismatchWarning` over every conflict."""
    warnings.warn(
        StageKindMismatchWarning(
            "attach_stage_names: the program's stage kinds disagree with "
            f"the kinds the file records ({'; '.join(conflicts)}). The "
            "pairing is misaligned (stage order or count), so no stage is "
            "renamed: the file keeps its MODEL_STAGE names and kinds "
            "(#2079 Q7)."
        ),
        stacklevel=3,
    )


class StageStampRefused(ValueError):
    """``INFO/PROVENANCE@stage_names`` cannot name the file's stages.

    Raised (ADR 0122 D3, #2823) when the stamp is not a JSON array of
    strings, counts other than the file's ``MODEL_STAGE`` groups, differs
    between the parts of a set, or contradicts the program it is opened
    with: a name the program does not declare, or a program stage whose
    kind is not the ``KIND`` the file recorded. The message names the
    stage and the stamp. Nothing is renamed.
    """


class StageRecord(NamedTuple):
    """One ``MODEL_STAGE`` group as the stage-name binding sees it.

    ``kind`` is the raw ``KIND`` (of the first part that is not an
    ``EMPTY_PARTITION``), ``None`` when no part records one.
    ``modes_only`` is a stage that records ``KIND="eigen"`` and no
    ``TIME`` axis: it holds modes and no analysis step, so it is never a
    program stage (``EigenResult.to_ladruno``, ``capture_live_modes``, a
    modes-only stage of a converted ``.mpco``).
    """

    group: str
    kind: Optional[str]
    modes_only: bool


class StageStamp(NamedTuple):
    """A ``.ladruno``'s (or a set's) stages and its stamped stage names.

    ``names`` is ``INFO/PROVENANCE@stage_names``, one per ``MODEL_STAGE``
    in order, or ``None`` when the file carries none. A stamped name equal
    to its own ``MODEL_STAGE[<k>]`` group name says the stage is not a
    program stage.
    """

    stages: "tuple[StageRecord, ...]"
    names: "Optional[tuple[str, ...]]"
    source: str
    #: ``PROVENANCE@writer`` names the ``.out`` recorder transcode, which
    #: may hold its stages in any order of the program's.
    transcoded: bool = False
    #: ``INFO/PROVENANCE@stage_display_names``: the names shown in place of
    #: the bound program names (a ``stage_names=`` override); ``None``
    #: when absent. Binding never comes from them.
    display: "Optional[tuple[str, ...]]" = None


def read_stage_stamp(paths: "Sequence[str | Path]") -> StageStamp:
    """The stages and ``stage_names`` of a ``.ladruno`` or of a part set.

    Raises :class:`StageStampRefused` for a malformed or miscounted
    ``stage_names`` or ``stage_display_names``, one the parts disagree on
    (one part stamped, the other not, or with other names), or display
    names with no ``stage_names`` to bind by; and ``ValueError`` when the
    parts hold different numbers of ``MODEL_STAGE`` groups.

    Each file opens as :class:`LadrunoReader` opens it (the reader rule of
    schema §7b.2), and its stages are the ones the stage rule reads: a torn
    last stage the reader skips is not one of them (the reader warns).
    """
    files = [Path(p) for p in paths]
    source = files[0].name if len(files) == 1 else f"{files[0].name} (+{len(files) - 1} parts)"
    per_part: list[list[tuple[str, Optional[str], bool, bool]]] = []
    stamps: list[Optional[tuple[str, ...]]] = []
    shown: list[Optional[tuple[str, ...]]] = []
    transcoded = False
    for path in files:
        with open_ladruno(path) as opened:
            h5 = opened.h5
            with warnings.catch_warnings():
                # The reader that reads the file warns of a skipped stage.
                warnings.simplefilter("ignore", LadrunoStageSkippedWarning)
                groups = list(stage_report(opened).names)
            rows = []
            for name in groups:
                grp = h5[name]
                kind = _decode(grp.attrs["KIND"]) if "KIND" in grp.attrs else None
                empty = _attr_int(grp.attrs, "EMPTY_PARTITION", default=0) == 1
                results = _child(grp, "RESULTS")
                timed = results is not None and any(
                    bucket in results
                    and LadrunoReader._find_time_dataset(results[bucket]) is not None
                    for bucket in ("ON_NODES", "ON_ELEMENTS", "ON_DOMAIN", "ON_REGIONS")
                )
                rows.append((name, kind, kind == "eigen" and not timed, empty))
            per_part.append(rows)
            prov = _child(h5, "INFO/PROVENANCE")
            if prov is not None and "writer" in prov.attrs:
                transcoded |= _TRANSCODE_MARK in _decode(prov.attrs["writer"])
            stamps.append(_stage_list(prov, "stage_names", path, groups))
            shown.append(_stage_list(prov, "stage_display_names", path, groups))
            if shown[-1] is not None and stamps[-1] is None:
                raise StageStampRefused(
                    f"{path.name}: INFO/PROVENANCE@stage_display_names "
                    f"{list(shown[-1])} has no stage_names to bind the stages "
                    "by; nothing is renamed.")
    if len({len(rows) for rows in per_part}) > 1:
        raise ValueError(
            f"{source}: the parts hold different numbers of MODEL_STAGE "
            f"groups ({[len(rows) for rows in per_part]}).")
    for attr, got in (("stage_names", stamps), ("stage_display_names", shown)):
        if any(s != got[0] for s in got[1:]):
            raise StageStampRefused(
                f"{source}: the parts carry different INFO/PROVENANCE@{attr} "
                f"({dict(zip((p.name for p in files), got))}); a set is "
                "stamped as one.")
    stages = []
    for k in range(len(per_part[0])):
        column = [rows[k] for rows in per_part]
        live = [row for row in column if not row[3]] or column
        stages.append(StageRecord(
            group=live[0][0], kind=live[0][1],
            modes_only=all(row[2] for row in live),
        ))
    return StageStamp(tuple(stages), stamps[0], source, transcoded, shown[0])


def _stage_list(
    prov: "Optional[h5py.Group]", attr: str, path: Path, groups: "list[str]",
) -> "Optional[tuple[str, ...]]":
    """``INFO/PROVENANCE@<attr>`` as one string per ``MODEL_STAGE``;
    ``None`` when absent. Malformed or miscounted refuses."""
    import json

    if prov is None or attr not in prov.attrs:
        return None
    raw = _decode(prov.attrs[attr])
    try:
        names = json.loads(raw)
    except ValueError as e:
        raise StageStampRefused(
            f"{path.name}: INFO/PROVENANCE@{attr} is not JSON ({e}): {raw!r}."
        ) from e
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise StageStampRefused(
            f"{path.name}: INFO/PROVENANCE@{attr} is not a JSON array of "
            f"strings: {raw!r}.")
    if len(names) != len(groups):
        raise StageStampRefused(
            f"{path.name}: INFO/PROVENANCE@{attr} names {len(names)} "
            f"stage(s) {names} but the file holds {len(groups)} MODEL_STAGE "
            f"group(s) {groups}.")
    return tuple(names)


def stamped_stage_binding(
    path: Path, model_h5: Path, ids: "Sequence[str]", here: "Sequence[str]",
    names: "Sequence[str]",
) -> "Optional[tuple[bool, bool]]":
    """Whether stages bound as ``here`` are the binding ``path``'s stamp gives.

    ``ids`` and ``here`` are the host stages' ids and their names as a
    combination term reads them (``stage_<i>`` when unnamed); ``names``
    the program of ``model_h5``. ``(the stamp binds exactly here, the stamp
    names a program stage)``; ``None`` when ``path`` is no ``.ladruno`` (or
    set) carrying ``stage_names`` for these stages, or when it was stamped
    against another archive (its ``model_hash`` / ``fem_hash`` are not
    ``model_h5``'s ``/meta/lineage`` ones): the stamp vouches for its own
    program's names only, so another program that shares them is judged
    as an unstamped file would be.
    """
    import h5py

    from ._ladruno_multi import discover_partition_files

    if path.suffix != _SUFFIX:
        return None
    parts = discover_partition_files(path)
    stamp = read_stage_stamp(parts)
    if stamp.names is None or len(stamp.names) != len(ids):
        return None
    keys = ("model_hash", "fem_hash")
    with h5py.File(parts[0], "r") as f:
        prov = f["INFO/PROVENANCE"].attrs
        stamped = {k: _decode(prov[k]) if k in prov else None for k in keys}
    with h5py.File(model_h5, "r") as f:
        lineage = _child(f, "meta/lineage")
        held = {k: _decode(lineage.attrs[k])
                if lineage is not None and k in lineage.attrs else None
                for k in keys}
    if stamped != held:
        return None
    want = [n if n in names else i for i, n in zip(ids, stamp.names)]
    if stamp.display is not None:   # the shown names are the stages' names
        want = list(stamp.display)
    known = all(n in names or n == rec.group
                for n, rec in zip(stamp.names, stamp.stages))
    return known and list(here) == want, any(n in names for n in stamp.names)


class LadrunoRepeatedNodeId(ValueError):
    """A ``.ladruno`` node ``ID`` list names one node id more than once.

    Raised when the file is opened, for the model's node list
    (``MODEL/NODES/ID``) and for every node-result ``ID``. A repeated
    model id gives one node two coordinates, and the FEMData built from
    the file two nodes with one id. A repeated result id reads as two
    columns of one node, and a part set that sums partition copies
    (``PARTITION_REDUCTION=SUM``) would count that node twice. A node in
    two *part files* is legal: that is the copy the sum combines.

    ``file`` is the file path, ``dataset`` the HDF5 path of the ``ID``
    dataset, and ``repeated`` maps each repeated id to the rows it sits at.
    ``model`` is true when the dataset is the model's node list.
    """

    def __init__(
        self, file: Path, dataset: str, repeated: "dict[int, list[int]]",
        *, model: bool = False,
    ) -> None:
        self.file = file
        self.dataset = dataset
        self.repeated = repeated
        self.model = model
        shown = dict(list(repeated.items())[:_REPEATED_SHOWN])
        more = (
            f" and {len(repeated) - _REPEATED_SHOWN} more"
            if len(repeated) > _REPEATED_SHOWN else ""
        )
        why = (
            "a repeated id would give one node two coordinates, and the "
            "FEMData built from the file two nodes with one id."
            if model else
            "a repeated id would read as two columns, and a part set that "
            "sums partition copies (PARTITION_REDUCTION=SUM) would count it "
            "twice."
        )
        super().__init__(
            f"{file}: {dataset} lists node id(s) more than once "
            f"(id: rows {shown}{more}). Each node is listed once per file; "
            f"{why} The file is malformed."
        )


class LadrunoRepeatedElementId(ValueError):
    """A ``.ladruno`` ``MODEL/LOCAL_AXES`` gives one element id two frames.

    Raised when the file is opened. ``MODEL/LOCAL_AXES`` keeps one
    ``<classTag>-<Class>/{ID, FRAME}`` group per class, and an element has
    one frame, so an id is listed once per stage over *all* of a stage's
    class groups. A repeat within one ``ID``, or an id in two classes'
    ``ID`` lists, would be resolved by the last write: the element takes
    another row's frame and the repeated row's element is lost (#2322).

    ``file`` is the file path, ``datasets`` the ``ID`` datasets the
    repeats sit in, and ``repeated`` maps each repeated id to its
    ``(dataset, row)`` places.
    """

    def __init__(
        self, file: Path, repeated: "dict[int, list[tuple[str, int]]]",
    ) -> None:
        self.file = file
        self.repeated = repeated
        self.datasets = tuple(sorted({
            ds for places in repeated.values() for ds, _ in places
        }))
        shown = "; ".join(
            f"{eid} at " + ", ".join(f"{ds} row {row}" for ds, row in places)
            for eid, places in list(repeated.items())[:_REPEATED_SHOWN]
        )
        more = (
            f"; and {len(repeated) - _REPEATED_SHOWN} more"
            if len(repeated) > _REPEATED_SHOWN else ""
        )
        super().__init__(
            f"{file}: MODEL/LOCAL_AXES lists element id(s) more than once "
            f"in {', '.join(self.datasets)} (element {shown}{more}). An "
            f"element has one frame, listed once over every class's ID; a "
            f"repeated id would give an element another row's frame and "
            f"drop the repeated row's element. The file is malformed."
        )


class LadrunoEmptyLocalAxesId(ValueError):
    """A ``.ladruno`` ``MODEL/LOCAL_AXES/<class>`` group whose ``ID`` is
    empty while its ``FRAME`` holds frames.

    Raised when the file is opened. ``FRAME`` holds one 4-value quaternion
    ``(w, x, y, z)`` per ``ID`` row, so frames with no id belong to no
    element; they used to be skipped without a word (#2322). An empty
    ``ID`` with an empty ``FRAME`` is a consistent empty group and opens.
    Any other ``FRAME``/``ID`` count disagreement is not refused here: the
    layered-shell read warns and recomputes it (#2090).

    ``file`` is the file path, ``group`` the class group's HDF5 path and
    ``frame_shape`` the ``FRAME`` shape.
    """

    def __init__(
        self, file: Path, group: str, frame_shape: "tuple[int, ...]",
    ) -> None:
        self.file = file
        self.group = group
        self.frame_shape = frame_shape
        super().__init__(
            f"{file}: {group}/ID is empty (0 ids) but {group}/FRAME has "
            f"shape {frame_shape}. FRAME holds one 4-value frame "
            f"(w, x, y, z) per ID row, so these frames belong to no "
            f"element. The file is malformed."
        )


#: How many repeated ids a :class:`LadrunoRepeatedNodeId` or
#: :class:`LadrunoRepeatedElementId` message names.
_REPEATED_SHOWN = 10


def _repeated_rows(ids: ndarray) -> "dict[int, list[int]]":
    """Each id ``ids`` lists more than once, mapped to its rows; ``{}``
    when every id is distinct.

    The fork writes ids ascending, so a strictly increasing list (one
    pairwise comparison) is accepted without sorting; any other list is
    sorted once, so an unsorted list of distinct ids passes. The
    comparison never subtracts: ``np.diff`` wraps in int64, so
    ``[0, 2**63 - 1, -2, 0]`` would read as increasing.

    The ids come out ascending, each with its rows ascending. One stable
    argsort finds them all, in O(N log N): a run of equal ids in sorted
    order is one repeated id, and the stable sort keeps its rows in file
    order (#2363; a scan of ``ids`` per repeated id was O(R·N)).
    """
    if ids.size < 2 or bool((ids[1:] > ids[:-1]).all()):
        return {}
    order = np.argsort(ids, kind="stable")
    ordered = ids[order]
    same = ordered[1:] == ordered[:-1]
    if not same.any():
        return {}
    # A run of equal ids starts where the sorted id changes.
    starts = np.flatnonzero(np.concatenate(([True], ~same)))
    ends = np.append(starts[1:], ordered.size)
    multi = ends - starts > 1
    rows = order.tolist()
    return {
        int(n): rows[s:e]
        for n, s, e in zip(
            ordered[starts[multi]].tolist(),
            starts[multi].tolist(), ends[multi].tolist(),
        )
    }

#: Stage subgroups whose result groups carry a node ``ID`` list: the time
#: series (with the modal groups) and the ``-envelope`` extremes.
_NODE_ID_GROUPS = ("RESULTS/ON_NODES", "RESULTS/ENVELOPES/ON_NODES")


class NodeEnvelope(NamedTuple):
    """Per-node time-reduced extremes for one component (recorder
    ``-envelope``). All arrays are aligned by ``node_ids``; ``arg_step`` is
    the 0-based step index at which ``absmax`` occurred (no TIME axis is
    stored in an envelope file, so the step index — the recorder's
    ``commitTag`` — is reported instead of a time)."""
    node_ids: ndarray
    min: ndarray
    max: ndarray
    absmax: ndarray
    arg_step: ndarray


class _Sentinel:
    pass


_SENTINEL = _Sentinel()


def _decode(value) -> str:
    """Coerce an h5py string attr (bytes / 1-elem array / str) to str."""
    if isinstance(value, np.ndarray):
        value = value.flat[0] if value.size else b""
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return str(value)


def _attr_int(attrs, name: str, default: int) -> int:
    if name not in attrs:
        return default
    v = attrs[name]
    if isinstance(v, np.ndarray):
        return int(v.flat[0]) if v.size else default
    return int(v)


def _child(group: "h5py.Group", path: str):
    """Safe multi-segment traversal; ``None`` if any segment is missing."""
    cur = group
    for seg in path.split("/"):
        if seg == "" or seg not in cur:
            return None
        cur = cur[seg]
    return cur


class _StagesView:
    """A file as a scan over its stages sees it: ``INFO`` and the
    ``MODEL_STAGE`` groups the stage rule reads (schema §7b.2), never a torn
    last stage it skipped."""

    def __init__(self, h5: "h5py.File", names: "Sequence[str]") -> None:
        self._h5 = h5
        self._names = tuple(names)

    def __iter__(self):
        yield from ("INFO", *self._names)

    def __contains__(self, name: object) -> bool:
        return name == "INFO" or name in self._names

    def __getitem__(self, name: str):
        if name not in self:
            raise KeyError(name)
        return self._h5[name]


def _per_material_strain_token(component: str) -> Optional[str]:
    """The catalog token of ``component`` when it is a strain that a
    :data:`PER_MATERIAL_STRAIN_CLASSES` class could answer, else ``None``
    (a stress, or a component with no Gauss routing)."""
    routing = gauss_routing_for_canonical(component)
    if routing is None:
        return None
    if not any(needs_per_material_strain(cls, routing[1])
               for cls in PER_MATERIAL_STRAIN_CLASSES):
        return None
    return routing[1]


def _strain_bucket_ids(
    on_elements: Any, component: str, catalog_token: str,
) -> "list[ndarray]":
    """The ``ID`` rows of every bucket under a strain token of
    ``on_elements``, the element results read: the group aliases the MPCO
    reader scans for ``component`` (``strains``, ``material.strain``),
    or a token the catalog reads as ``catalog_token``."""
    import h5py

    if on_elements is None:
        return []
    routing = gauss_routing_for_canonical(component)
    aliases = mpco_gauss_group_aliases(routing[0]) if routing else ()
    out: "list[ndarray]" = []
    for token in on_elements:
        if not (token in aliases or token == catalog_token
                or catalog_token_for_keyword(token) == catalog_token):
            continue
        token_grp = on_elements[token]
        if not isinstance(token_grp, h5py.Group):
            continue
        for bucket in token_grp.values():
            if isinstance(bucket, h5py.Group) and "ID" in bucket:
                out.append(np.asarray(bucket["ID"][...],
                                      dtype=np.int64).ravel())
    return out


class LadrunoLineStationSourcesMixed(UserWarning):
    """One element reads different station sets for different components
    (#2932, the ``.ladruno`` twin of the MPCO reader's
    ``MPCOLineStationSourcesMixed``, #2070).

    A beam whose sections answer no shear (``add_section`` over an
    ``Elastic`` section without ``-alpha``, beside ``add("localForce")``)
    records a section-level bucket of ``P, Mz`` only. Its ``shear_y``
    falls to the next-ranked source, the ``localForce`` end stations,
    while its axial force and moment read at every section. Each value is
    right, so the read answers; the warning names, by element class, the
    elements, the station count they read the component at, and the
    components the section bucket does carry with its station count.
    """


#: The element levels a mode stage answers, when the file holds them
#: (:mod:`._ladruno_modes`).
_MODE_ELEMENT_LEVELS = (
    ResultLevel.ELEMENTS, ResultLevel.LINE_STATIONS, ResultLevel.GAUSS,
)


def _mode_number(entry: ModeEntry) -> int:
    """The ``<i>`` of the entry's ``MODE_<i>``."""
    return int(entry.mode_key[len("MODE_"):])


class LadrunoReader:
    """Reads one ``.ladruno`` file into the ``ResultsReader`` protocol."""

    def __init__(self, path: "str | Path") -> None:
        self._path = Path(path)
        # The reader rule (schema §7b.2): a killed run opens SWMR-read, or
        # through a repaired copy; a live writer's lock is busy.
        self._opened: OpenedLadruno = open_ladruno(self._path)
        self._h5: "h5py.File" = self._opened.h5
        # A file that fails the identity check (or any setup after the
        # open, or an interrupt) is closed before the original error
        # propagates, so it stays unlocked while the traceback lives.
        try:
            self._validate_identity()
            # The stage rule: the stages that read, and each one's T' on a
            # killed file. Every later walk over the stages uses these.
            self._stage_rule: LadrunoStages = stage_report(self._opened)
            self._refuse_repeated_node_ids()
            self._refuse_malformed_local_axes()
            # ADR 0134 D3: the MODEL_STAGE groups holding a particle
            # group; a file the contract forbids is refused here.
            self._particle_groups = scan_particle_stages(
                cast("h5py.File", _StagesView(self._h5, self._stage_rule.names)),
                self._path,
            )
            self._particle_stages: dict[str, ParticleStage] = {}
            # ADR 0142 D3: the MODEL_STAGE groups holding AEM groups;
            # half-groups, minor < 3, and part files are refused here.
            self._aem_groups = scan_aem_stages(
                cast("h5py.File", _StagesView(self._h5, self._stage_rule.names)),
                self._path,
            )
            self._aem_stages: dict[str, AemStage] = {}
            self._stage_cache: Optional[list[StageInfo]] = None
            self._stage_to_grp: dict[str, str] = {}
            # Mode stage id -> (host MODEL_STAGE group, its ModeEntry).
            # Mode stages are not MODEL_STAGE groups, so they stay out of
            # ``_stage_to_grp`` (which lists the host stages, ``stage_<i>``).
            self._mode_refs: dict[str, tuple[str, ModeEntry]] = {}
            # (host MODEL_STAGE group, STEP_<k>) -> the element results of
            # that modal set and each mode's row, or None: it has none.
            self._mode_elements: dict[
                tuple[str, str],
                Optional[tuple[ElementResults, dict[int, int]]],
            ] = {}
            self._fem_cache: "Optional[FEMData] | _Sentinel" = _SENTINEL
            self._tag_map: "Optional[ElementTagTranslator]" = None
            self._rotation_mask = RotationMask(self._path.name)
        except BaseException:
            self.close()
            raise

    # -- identity / lifecycle ------------------------------------------

    def _validate_identity(self) -> None:
        info = (self._h5["INFO"] if "INFO" in self._h5 else None)
        if info is None or "GENERATOR" not in info.attrs:
            raise ValueError(
                f"{self._path} is not a Ladruno file: missing INFO/GENERATOR. "
                "from_ladruno expects a '.ladruno' written by the Ladruno "
                "recorder."
            )
        gen = _decode(info.attrs["GENERATOR"])
        if gen != "Ladruno":
            raise ValueError(
                f"{self._path}: INFO/GENERATOR is {gen!r}, expected 'Ladruno' "
                "(a '.mpco' or foreign HDF5 was passed to from_ladruno)."
            )
        ver = _attr_int(info.attrs, "FORMAT_VERSION", default=-1)
        if ver not in LADRUNO_SUPPORTED_FORMAT_VERSIONS:
            raise ValueError(
                f"{self._path}: INFO/FORMAT_VERSION={ver} is not supported by "
                f"this reader (supported: {LADRUNO_SUPPORTED_FORMAT_VERSIONS}). "
                "Update apeGmsh, or the file was written by a newer/older "
                "Ladruno format."
            )

    def _refuse_repeated_node_ids(self) -> None:
        """Raise :class:`LadrunoRepeatedNodeId` if a node ``ID`` repeats.

        Checks, per stage, the model's node list ``MODEL/NODES/ID`` and the
        ``ID`` of every result group under ``RESULTS/ON_NODES`` (modal
        groups included) and ``RESULTS/ENVELOPES/ON_NODES``: every node
        list the reader reads.
        """
        import h5py

        for stage in self._stage_rule.names:
            nodes = _child(self._h5[stage], "MODEL/NODES")
            # A MODEL/NODES without an ID lists no node; the FEMData read
            # that needs it fails on that read.
            if isinstance(nodes, h5py.Group) and "ID" in nodes:
                self._refuse_repeated_ids(nodes["ID"], model=True)
            for base in _NODE_ID_GROUPS:
                group = _child(self._h5[stage], base)
                if group is None:
                    continue
                for res_name in group:
                    res = group[res_name]
                    # A child that holds no ID lists no node, so it
                    # cannot repeat one; a read that needs its ID
                    # fails on that read.
                    if not isinstance(res, h5py.Group) or "ID" not in res:
                        continue
                    self._refuse_repeated_ids(res["ID"], model=False)

    def _refuse_repeated_ids(self, dataset, *, model: bool) -> None:
        """Raise :class:`LadrunoRepeatedNodeId` if ``dataset`` repeats an
        id (the check is :func:`_repeated_rows`)."""
        ids = np.asarray(dataset[...], dtype=np.int64).ravel()
        repeated = _repeated_rows(ids)
        if repeated:
            raise LadrunoRepeatedNodeId(
                self._path, dataset.name, repeated, model=model,
            )

    def _refuse_malformed_local_axes(self) -> None:
        """Refuse a stage's ``MODEL/LOCAL_AXES`` that would give an element
        another row's frame, or frames to no element (#2322).

        Per stage, no element id may repeat within one ``<class>/ID`` or
        across the classes' ``ID`` lists (:class:`LadrunoRepeatedElementId`),
        and an empty ``ID`` may not sit beside stored frames
        (:class:`LadrunoEmptyLocalAxesId`). Every reader of the frames
        (``read_local_axes``, the line-station quaternions, the
        layered-shell frames) reads them from a file opened here.

        Not refused here: any other ``FRAME``/``ID`` count disagreement
        (the layered-shell read warns and recomputes it, #2090), and a
        child that is not a group or lacks either dataset; those are left
        to the readers.

        The groups are concatenated in the order of their first id, so the
        fork's ascending, class-contiguous ids keep :func:`_repeated_rows`'s
        sorted fast path.
        """
        import h5py

        for stage in self._stage_rule.names:
            axes = _child(self._h5[stage], "MODEL/LOCAL_AXES")
            if not isinstance(axes, h5py.Group):
                continue
            id_lists: list[tuple[str, ndarray]] = []
            for cls_name in axes:
                sub = axes[cls_name]
                if (not isinstance(sub, h5py.Group) or "ID" not in sub
                        or "FRAME" not in sub):
                    continue
                ids = np.asarray(sub["ID"][...], dtype=np.int64).ravel()
                if ids.size == 0 and sub["FRAME"].size:
                    raise LadrunoEmptyLocalAxesId(
                        self._path, sub.name,
                        tuple(int(s) for s in sub["FRAME"].shape),
                    )
                if ids.size:
                    id_lists.append((sub["ID"].name, ids))
            if not id_lists:
                continue
            id_lists.sort(key=lambda item: int(item[1][0]))
            sizes = np.array([ids.size for _, ids in id_lists])
            starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
            repeated = _repeated_rows(
                np.concatenate([ids for _, ids in id_lists]),
            )
            if repeated:
                places: dict[int, list[tuple[str, int]]] = {}
                for eid, rows in repeated.items():
                    owner = np.searchsorted(starts, rows, side="right") - 1
                    places[eid] = [
                        (id_lists[k][0], int(r - starts[k]))
                        for k, r in zip(owner.tolist(), rows)
                    ]
                raise LadrunoRepeatedElementId(self._path, places)

    def close(self) -> None:
        # Closes the file, and removes a repaired copy (reader rule step 3).
        try:
            self._opened.close()
        except Exception:
            pass

    @property
    def format_minor_version(self) -> int:
        """Current ``INFO/FORMAT_MINOR_VERSION`` (re-read on :meth:`reopen`)."""
        info = self._h5["INFO"] if "INFO" in self._h5 else None
        return _attr_int(info.attrs, "FORMAT_MINOR_VERSION", default=0) if info is not None else 0

    def reopen(self) -> None:
        """Re-open the underlying ``.ladruno`` file and re-scan ``INFO`` and stages.

        Handles in-place SWMR upgrades where a later stage adds AEM or
        ``-active`` and rewrites ``INFO/FORMAT_MINOR_VERSION`` from ``1`` to
        ``4`` (ADR 0142 Slice 5 / Round 14 live SWMR reopen rule).
        """
        self.close()
        self._opened = open_ladruno(self._path)
        self._h5 = self._opened.h5
        try:
            self._validate_identity()
            self._stage_rule = stage_report(self._opened)
            self._refuse_repeated_node_ids()
            self._refuse_malformed_local_axes()
            self._particle_groups = scan_particle_stages(
                cast("h5py.File", _StagesView(self._h5, self._stage_rule.names)),
                self._path,
            )
            self._particle_stages = {}
            self._aem_groups = scan_aem_stages(
                cast("h5py.File", _StagesView(self._h5, self._stage_rule.names)),
                self._path,
            )
            self._aem_stages = {}
            self._stage_cache = None
            self._stage_to_grp = {}
            self._mode_refs = {}
            self._mode_elements = {}
            self._fem_cache = _SENTINEL
        except BaseException:
            self.close()
            raise

    @property
    def open_step(self) -> int:
        """The reader-rule step that opened the file (schema §7b.2): 1 a
        plain open, 2 SWMR-read (a run killed with SWMR armed), 3 a repaired
        copy (a run killed during a layout step)."""
        return self._opened.step

    @property
    def killed(self) -> bool:
        """Whether the file's superblock says a writer never closed it
        (flags other than 0x00): its stages are then cut to T'."""
        return self._stage_rule.killed

    def committed_steps(self, stage_id: str) -> Optional[int]:
        """T' of a host stage on a killed file (schema §7b.2), the rows every
        read of it stops at; None on a cleanly closed file (no cut) or for a
        stage with no streaming result. A mode stage has none."""
        if self._stage_cache is None:
            self.stages()
        if stage_id in self._mode_refs:
            return None
        return self._stage_rule.committed[
            self._resolve_stage_group(stage_id).name.lstrip("/")]

    def _cut(self, grp: "h5py.Group") -> Optional[int]:
        """The rows of ``grp``'s stage a read may use (T'), or None."""
        return self._stage_rule.committed.get(grp.name.lstrip("/"))

    def __enter__(self) -> "LadrunoReader":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def attach_tag_map(self, tag_map: "ElementTagTranslator") -> None:
        """Store the fem_eid↔ops-tag translator (ADR 0043 slice 1.3).

        Element/gauss/line reads relabel ops↔fem_eid through it whenever
        the bound model records an element_meta pairing (composed models
        AND sparsely-renumbered meshes), exactly like :class:`MPCOReader`.
        The translator is told the ops tags this file records (#2066).
        """
        tag_map.declare_recorded(self._recorded_element_tags())
        self._tag_map = tag_map

    def _recorded_element_tags(self) -> "ndarray":
        """Ops tags of every element the file records, over all stages:
        the ``MODEL/ELEMENTS`` listing (column 0 of each class group's
        ``CONNECTIVITY``; a recorder ``-R`` region writes only its
        elements there), ``MODEL/LOCAL_AXES``, and each
        ``RESULTS/ON_ELEMENTS`` bucket ``ID``, the modes' included."""
        import h5py

        if self._stage_cache is None:
            self.stages()
        parts = [np.empty(0, dtype=np.int64)]
        for name in self._stage_to_grp.values():
            stage = self._h5[name]
            elements = _child(stage, "MODEL/ELEMENTS")
            for grp in elements.values() if elements is not None else ():
                if isinstance(grp, h5py.Group) and "CONNECTIVITY" in grp:
                    conn = grp["CONNECTIVITY"]
                    if conn.ndim == 2 and conn.shape[0]:
                        parts.append(np.asarray(conn[:, 0], dtype=np.int64))
            local_axes = _child(stage, "MODEL/LOCAL_AXES")
            for sub in local_axes.values() if isinstance(local_axes, h5py.Group) else ():
                if isinstance(sub, h5py.Group) and "ID" in sub:
                    parts.append(np.asarray(
                        sub["ID"][...], dtype=np.int64).ravel())
            for token in result_groups(_child(stage, "RESULTS/ON_ELEMENTS")):
                for bucket in token.values() if isinstance(token, h5py.Group) else ():
                    if isinstance(bucket, h5py.Group) and "ID" in bucket:
                        parts.append(np.asarray(
                            bucket["ID"][...], dtype=np.int64).ravel())
        return np.unique(np.concatenate(parts))

    def attach_nodes_ndf(
        self, nodes_ndf: "dict[int, int] | None", ndm: int, *,
        roles: "RolesSource",
    ) -> None:
        """Store the model's per-node ndf and DOF roles: rotation reads
        (time series and envelopes) then give NaN at a node whose DOF
        layout has no such rotation (#1971), or whose elements say that
        slot is no rotation (a u-p pore pressure, #2029). ``None`` is an
        archive older than nodes_ndf."""
        if self._stage_cache is None:
            self.stages()
        self._rotation_mask.attach(nodes_ndf, ndm, model_node_ids(
            [self._h5[name] for name in self._stage_to_grp.values()],
        ), roles=roles)

    def _element_read_translation(
        self, element_ids: "Optional[ndarray]",
    ) -> "tuple[Optional[ndarray], Any]":
        """Per-read ``(bucket_filter, index_to_fem_fn)`` — consistent pair.

        Both directions of one read are decided together (see
        :meth:`ElementTagTranslator.read_translation`): each filter id
        translates on its own, and an id the files cannot return warns.
        """
        if self._tag_map is None:
            return element_ids, (lambda index: index)
        return self._tag_map.read_translation(element_ids)

    # -- stages / time -------------------------------------------------

    def stage_kind_conflicts(
        self, names: "Sequence[str]", kinds: "Sequence[str]",
    ) -> list[str]:
        """The host stages whose recorded ``KIND`` disagrees with ``kinds``.

        It refuses what :meth:`MPCOReader.attach_stage_names` refuses: a
        count mismatch over the non-mode stages, or a kind outside
        ``static``/``transient``.  Then it compares each host stage's raw
        ``KIND`` attribute with the program kind paired onto it.  Only a
        raw ``static`` or ``transient`` is evidence.  ``eigen`` is not: the
        recorder writes it on every stage of a recorder that asks for
        modes, transient ones included (see ``_KIND_MAP``).  A stage with
        no ``KIND`` (older builds), with ``eigen``, or marked
        ``EMPTY_PARTITION`` (it has no say, as in the part pairing) is not
        compared.  Any other ``KIND`` counts as a conflict.
        """
        hosts = [s for s in self.stages() if s.kind != "mode"]
        if not len(names) == len(kinds) == len(hosts):
            raise ValueError(
                f"attach_stage_names: {len(names)} names and "
                f"{len(kinds)} kinds for {len(hosts)} MODEL_STAGE groups "
                f"in {self._path.name}."
            )
        bad = sorted({str(k) for k in kinds} - _PROGRAM_STAGE_KINDS)
        if bad:
            raise ValueError(
                f"attach_stage_names: stage kinds {bad} are not program "
                f"stage kinds {sorted(_PROGRAM_STAGE_KINDS)}."
            )
        out = []
        for s, n, k in zip(hosts, names, kinds):
            attrs = self._h5[self._stage_to_grp[s.id]].attrs
            if "KIND" not in attrs or self.is_empty_partition(s.id):
                continue
            raw = _decode(attrs["KIND"])
            if raw != "eigen" and raw != str(k):
                out.append(
                    f"{self._path.name} {s.name} records KIND {raw!r} but "
                    f"program stage {str(n)!r} is {str(k)!r}"
                )
        return out

    def attach_stage_names(
        self, names: "Sequence[str]", kinds: "Sequence[str]",
    ) -> None:
        """Name and kind the capture stages after the program's stages.

        The sibling of :meth:`MPCOReader.attach_stage_names` (#2100): the
        ``ops.stage(name=...)`` names and each stage's ``analysis`` kind
        live in the sibling ``model.h5``, and the caller pairs them
        positionally over the non-mode stages once it has checked the
        counts.  A count mismatch or a kind outside ``static``/
        ``transient`` raises.  Stage ids are untouched; the
        ``MODEL_STAGE[<k>]`` name moves to :attr:`StageInfo.aliases`.
        Mode stages keep their own names and kind.

        Unlike an ``.mpco``, a ``.ladruno`` stage records its ``KIND``.
        Where it disagrees with the program kind the pairing is
        misaligned (wrong stage order or count), so per #2079 Q7 nothing
        is renamed: the file keeps its names and kinds and
        :class:`StageKindMismatchWarning` lists the conflicts.  The
        program kind fills in only where a stage records no ``KIND``, or
        ``eigen`` (no evidence of static or transient).

        A stage given its own current name and kind is left as it is (no
        alias is added): the caller pairs only some stages (#2823) and
        passes the rest through unchanged.
        """
        conflicts = self.stage_kind_conflicts(names, kinds)
        if conflicts:
            warn_stage_kind_conflicts(conflicts)
            return
        current = self.stages()
        hosts = [s for s in current if s.kind != "mode"]
        new = {s.id: (str(n), str(k)) for s, n, k in zip(hosts, names, kinds)
               if (str(n), str(k)) != (s.name, s.kind)}
        program = self._renamed_program_names(hosts, new)
        self._stage_cache = [
            replace(s, name=new[s.id][0], kind=new[s.id][1],
                    aliases=(s.name, *program.get(s.id, ()), *s.aliases))
            if s.id in new else s
            for s in current
        ]

    def _renamed_program_names(
        self, hosts: "list[StageInfo]", new: "dict[str, tuple[str, str]]",
    ) -> "dict[str, tuple[str]]":
        """``{stage id: (program name,)}`` for each stage this file shows by
        its ``stage_display_names`` instead of its stamped program name:
        the program name stays an alias, so ``stage(<program name>)`` reads
        the same stage after a rename (the stamp refuses a display name
        that another stage answers to)."""
        prov = _child(self._h5, "INFO/PROVENANCE")
        groups = [self._stage_to_grp[s.id] for s in hosts]
        bound = _stage_list(prov, "stage_names", self._path, groups)
        shown = _stage_list(prov, "stage_display_names", self._path, groups)
        if bound is None or shown is None:
            return {}
        return {
            s.id: (program,)
            for s, program, display, group in zip(hosts, bound, shown, groups)
            if s.id in new and new[s.id][0] == display
            and program not in (display, group)
        }

    def stages(self) -> list[StageInfo]:
        if self._stage_cache is not None:
            return list(self._stage_cache)
        hosts: list[StageInfo] = []
        # The stages the stage rule reads (schema §7b.2), sorted by the
        # numeric stamp inside ``MODEL_STAGE[<k>]`` — lexicographic sorting
        # would put MODEL_STAGE[10] before MODEL_STAGE[2] once a run
        # reaches ten stages.
        names = list(self._stage_rule.names)
        # The modes-snapshot crash rule (schema §7b.2) follows the stage
        # rule: on a killed file opened plainly or through a repaired copy
        # (flags 0x01) a damaged snapshot is skipped with every later one;
        # on one opened SWMR-read (flags 0x05) it refuses by name; on a
        # cleanly closed file one that does not open refuses by name.
        if not self._stage_rule.killed:
            rule = SNAPSHOTS_CLEAN
        elif self._opened.step == STEP_SWMR:
            rule = SNAPSHOTS_REFUSE
        else:
            rule = SNAPSHOTS_SKIP
        torn_snapshots = torn_mode_snapshots(
            [(n, _child(self._h5[n], "RESULTS/ON_NODES")) for n in names],
            source=self._path.name, rule=rule,
        )
        host_sets = []
        for i, name in enumerate(names):
            stage_id = f"stage_{i}"
            self._stage_to_grp[stage_id] = name
            grp = self._h5[name]
            kind_raw = _decode(grp.attrs["KIND"]) if "KIND" in grp.attrs else "static"
            kind = _KIND_MAP.get(kind_raw, "static")
            time = self._time_for_group(grp)
            hosts.append(
                StageInfo(
                    id=stage_id, name=name, kind=kind, n_steps=int(time.size),
                )
            )
            on_nodes = _child(grp, "RESULTS/ON_NODES")
            host_sets.append(
                [] if on_nodes is None else discover_modes(
                    on_nodes, source=f"{self._path.name} {name}",
                    skip_steps=torn_snapshots.get(name, frozenset()),
                )
            )
        # Each recorded mode is its own kind="mode" stage, listed
        # right after the MODEL_STAGE that holds it (the layout of a
        # native results file).
        modes_after: dict[int, list[StageInfo]] = {}
        for h, sid, mname, entry in mode_stage_layout(
            [s.id for s in hosts], names, host_sets,
        ):
            self._mode_refs[sid] = (names[h], entry)
            modes_after.setdefault(h, []).append(StageInfo(
                id=sid, name=mname, kind="mode", n_steps=1,
                eigenvalue=entry.eigenvalue,
                frequency_hz=entry.frequency_hz,
                period_s=entry.period_s,
                mode_index=entry.mode_index,
            ))
        out: list[StageInfo] = []
        for h, host in enumerate(hosts):
            out.append(host)
            out.extend(modes_after.get(h, []))
        self._stage_cache = out
        return list(out)

    def _on_mode_refusal(self, stage_id: str, what: str) -> str:
        """Why ``what`` cannot be read from mode stage ``stage_id``."""
        holds = ("the mode shape at nodes only"
                 if self._mode_element_results(stage_id) is None else
                 "the mode shape at nodes and its element, line-station and "
                 "gauss results")
        return (
            f"{self._path}: stage {stage_id!r} is a mode stage; it holds "
            f"{holds}, so {what} cannot be read "
            "from it. Read the stage that recorded the analysis steps."
        )

    def _refuse_on_mode(self, stage_id: str, what: str) -> None:
        """Fail loud on a read no mode stage answers."""
        if self._stage_cache is None:
            self.stages()
        if stage_id in self._mode_refs:
            raise ValueError(self._on_mode_refusal(stage_id, what))

    def _mode_element_results(
        self, stage_id: str,
    ) -> "Optional[tuple[ElementResults, dict[int, int]]]":
        """The element results of ``stage_id``'s modal set and each mode's
        row in them (:func:`mode_element_results`), or ``None``."""
        host, entry = self._mode_refs[stage_id]
        key = (host, entry.step_key)
        if key not in self._mode_elements:
            self._mode_elements[key] = mode_element_results(
                _child(self._h5[host], "RESULTS/ON_ELEMENTS"), entry.step_key,
                {_mode_number(e): e.eigenvalue
                 for h, e in self._mode_refs.values()
                 if (h, e.step_key) == key},
                source=self._path.name,
            )
        return self._mode_elements[key]

    def _element_source(
        self, stage_id: str, t_idx: ndarray, *, family: str, component: str,
    ) -> "tuple[Any, ndarray]":
        """The element results a read of ``stage_id`` walks, and the ``DATA``
        rows of its steps ``t_idx``: the steps themselves on a stage, the
        mode's one row on a mode stage. Refuses by name when there are none.
        """
        if stage_id not in self._mode_refs:
            return self._require_element_results(
                self._on_elements(stage_id),
                family=family, component=component, stage_id=stage_id,
            ), t_idx
        found = self._mode_element_results(stage_id)
        if found is None:
            # ``family`` without its gloss: "gauss (stress / strain)".
            raise ModeElementResultsMissing(self._on_mode_refusal(
                stage_id, f"{family.split(' (')[0]} component {component!r}"))
        results, row_of = found
        host, entry = self._mode_refs[stage_id]
        number = _mode_number(entry)
        if number not in row_of:
            raise ValueError(
                f"{self._path}: {family} component {component!r} cannot be "
                f"read from stage {stage_id!r}: MODE in {host}/RESULTS/"
                f"ON_ELEMENTS/{MODAL_ELEMENT_GROUP}/DATA/{entry.step_key} "
                f"lists {sorted(row_of)}, so the file holds no element "
                f"results of {entry.mode_key}."
            )
        return results, np.full(np.shape(t_idx), row_of[number], dtype=np.int64)

    def _refuse_unrecorded_on_mode(
        self, stage_id: str, component: str, level: ResultLevel,
    ) -> None:
        """Refuse a read that found nothing because no element result of the
        modes is ``component``: a combination over empty slabs is empty, with
        no word. An ``element_ids`` that selects no row reads empty."""
        if stage_id not in self._mode_refs:
            return
        # The listing leaves out a token of another level (``section.force``),
        # which ``read_elements`` reads.
        found = self._mode_element_results(stage_id)
        if level is ResultLevel.ELEMENTS and found and component in found[0]:
            return
        listed = self.available_components(stage_id, level)
        if component not in listed:
            raise ModeElementResultsMissing(
                f"{self._path}: mode stage {stage_id!r} records no "
                f"{component!r} at the {level.value} level; it records {listed}."
            )

    def _refuse_on_particles(self, stage_id: str, what: str) -> None:
        """Fail loud on a node or element read of a particle-only stage."""
        grp = self._resolve_stage_group(stage_id)
        if stage_id in self._mode_refs:
            return
        name = grp.name.lstrip("/")
        if (name in self._particle_groups
                and _attr_int(grp.attrs, "EMPTY_PARTITION", default=0) == 1):
            raise ValueError(
                f"{self._path.name}: stage {stage_id!r} ({name}) holds MPM "
                f"particles only, so {what} cannot be read from it. Read "
                "it with results.particles.get(...) (ADR 0134 D4)."
            )
        if (name in self._aem_groups
                and _attr_int(grp.attrs, "EMPTY_PARTITION", default=0) == 1):
            raise ValueError(
                f"{self._path.name}: stage {stage_id!r} ({name}) holds AEM "
                f"blocks/interfaces only, so {what} cannot be read from it. "
                "Read it with results.aem.blocks.get(...) or "
                "results.aem.interfaces.get(...) (ADR 0142 D4)."
            )

    def aem_stage_ids(self) -> list[str]:
        """The stage ids whose ``MODEL_STAGE`` holds AEM groups."""
        if self._stage_cache is None:
            self.stages()
        return [sid for sid, name in self._stage_to_grp.items()
                if name in self._aem_groups]

    def aem_stage(self, stage_id: str) -> AemStage:
        """The AEM group of ``stage_id`` (ADR 0142 D3), or a refusal."""
        grp = self._resolve_stage_group(stage_id)
        name = grp.name.lstrip("/")
        if stage_id in self._mode_refs or name not in self._aem_groups:
            raise ValueError(
                f"{self._path.name}: stage {stage_id!r} holds no AEM group; "
                f"the stages with AEM groups are {self.aem_stage_ids()}."
            )
        if stage_id not in self._aem_stages:
            stage = AemStage(grp, where=f"{self._path.name} {name}")
            stage.validate()
            self._aem_stages[stage_id] = stage
        return self._aem_stages[stage_id]

    def particle_stage_ids(self) -> list[str]:
        """The stage ids whose ``MODEL_STAGE`` holds a particle group."""
        if self._stage_cache is None:
            self.stages()
        return [sid for sid, name in self._stage_to_grp.items()
                if name in self._particle_groups]

    def particle_stage(self, stage_id: str) -> ParticleStage:
        """The particle group of ``stage_id`` (ADR 0134 D3), or a refusal."""
        grp = self._resolve_stage_group(stage_id)
        name = grp.name.lstrip("/")
        if stage_id in self._mode_refs or name not in self._particle_groups:
            raise ValueError(
                f"{self._path.name}: stage {stage_id!r} holds no particle "
                f"group; the stages with particles are "
                f"{self.particle_stage_ids()}."
            )
        if stage_id not in self._particle_stages:
            stage = ParticleStage(grp, where=f"{self._path.name} {name}")
            # A stage the contract refuses is never cached: every access
            # re-raises, and nothing of it is read in part.
            stage.validate()
            self._particle_stages[stage_id] = stage
        return self._particle_stages[stage_id]

    def _resolve_stage_group(self, stage_id: str) -> "h5py.Group":
        if self._stage_cache is None:
            self.stages()
        if stage_id in self._mode_refs:
            # A mode stage reads its host's group (model, partition flag,
            # modal groups); its own reads branch on ``_mode_refs``.
            return self._h5[self._mode_refs[stage_id][0]]
        if stage_id not in self._stage_to_grp:
            raise KeyError(
                f"Unknown stage_id {stage_id!r}; available: "
                f"{sorted([*self._stage_to_grp, *self._mode_refs])}."
            )
        return self._h5[self._stage_to_grp[stage_id]]

    def _time_for_group(self, grp: "h5py.Group") -> ndarray:
        """Read a stage's TIME axis from the first result that has one.

        On a killed file the axis stops at the stage's T' (schema §7b.2),
        so every read that resolves its steps against it stops there too.
        """
        results = _child(grp, "RESULTS")
        if results is None:
            return np.array([], dtype=np.float64)
        cut = self._cut(grp)
        # ON_NODES/<res>/TIME is the canonical source; fall back to any
        # ON_* result group carrying a TIME dataset (never via group .get()).
        for bucket in ("ON_NODES", "ON_ELEMENTS", "ON_DOMAIN", "ON_REGIONS"):
            if bucket not in results:
                continue
            t = self._find_time_dataset(results[bucket])
            if t is not None:
                rows = t[...] if cut is None else t[:cut]
                return np.asarray(rows, dtype=np.float64).flatten()
        # Pure-AEM stages expose the crash-safe committed ON_AEM_BLOCKS TIME
        # prefix (min across STEP/TIME/DISPLACEMENT/VELOCITY/ENERGY/...).
        grp_name = grp.name.lstrip("/")
        if grp_name in self._aem_groups and "ON_AEM_BLOCKS" in results:
            aem_stage = AemStage(grp, where=f"{self._path.name} {grp_name}")
            _, times = aem_stage.committed_block_steps()
            return times if cut is None else times[:cut]
        return np.array([], dtype=np.float64)

    @staticmethod
    def _find_time_dataset(group: "h5py.Group"):
        """Depth-first search for a ``TIME`` dataset under ``group``.

        A modes result (``MODES_OF_VIBRATION(U|R)``, and the modes' element
        results) holds no ``TIME`` of the stage and is not entered: its
        snapshots are read only by the modes-snapshot crash rule, which skips
        one that does not open.
        """
        import h5py

        for key in group:
            if is_modal_result_name(key) or key == MODAL_ELEMENT_GROUP:
                continue
            item = group[key]
            if key == "TIME" and isinstance(item, h5py.Dataset):
                return item
            if isinstance(item, h5py.Group):
                found = LadrunoReader._find_time_dataset(item)
                if found is not None:
                    return found
        return None

    def time_vector(self, stage_id: str) -> ndarray:
        grp = self._resolve_stage_group(stage_id)
        if stage_id in self._mode_refs:
            return np.array([0.0], dtype=np.float64)
        return self._time_for_group(grp)

    def partitions(self, stage_id: str) -> list[str]:
        return ["partition_0"]

    def is_empty_partition(self, stage_id: str) -> bool:
        """``True`` when the stage is marked ``EMPTY_PARTITION = 1``.

        Fork WP-165: a part file whose process held no node of the
        recorded set writes zero-length ``MODEL/NODES`` and no node or
        element results for that stage. It is a valid empty contribution
        to a partitioned set, not a broken file.
        """
        grp = self._resolve_stage_group(stage_id)
        return _attr_int(grp.attrs, "EMPTY_PARTITION", default=0) == 1

    def partition_manifest(self) -> "dict[str, Any]":
        """The ``INFO`` partition and run-identity attributes.

        Keys ``PARTITIONED``, ``PARTITION_ID``, ``NUM_PARTITIONS`` (int or
        ``None``) and ``RUN_ID``, ``RUN_ID_SCOPE`` (str or ``None``). A
        missing attribute is ``None``: files written before the manifest
        (or before fork WP-165, for the run identity) do not carry it.
        """
        info = self._h5["INFO"]
        out: "dict[str, Any]" = {}
        for name in ("PARTITIONED", "PARTITION_ID", "NUM_PARTITIONS"):
            out[name] = (
                _attr_int(info.attrs, name, default=-1)
                if name in info.attrs else None
            )
        for name in ("RUN_ID", "RUN_ID_SCOPE"):
            out[name] = (
                _decode(info.attrs[name]).strip("\x00 ")
                if name in info.attrs else None
            )
        return out

    # -- model / fem ---------------------------------------------------

    @property
    def units(self) -> "Optional[str]":
        """Canonical unit system ID from ``INFO/PROVENANCE@units``, or ``None``."""
        info = self._h5["INFO"] if "INFO" in self._h5 else None
        if info is None or "PROVENANCE" not in info:
            return None
        prov = info["PROVENANCE"]
        if "units" not in prov.attrs:
            return None
        raw = _decode(prov.attrs["units"]).strip()
        if not raw:
            return None
        from ...units import resolve_unit_system

        try:
            return resolve_unit_system(raw)
        except (TypeError, ValueError):
            return None

    def fem(self) -> "Optional[FEMData]":
        if not isinstance(self._fem_cache, _Sentinel):
            return self._fem_cache  # type: ignore[return-value]
        if self._stage_cache is None:
            self.stages()
        if not self._stage_to_grp:
            self._fem_cache = None
            return None
        # Use the last stage's MODEL (most up-to-date geometry), skipping
        # stages marked EMPTY_PARTITION (zero-length NODES, fork WP-165):
        # a part file that never held a node contributes no FEM.
        grp = None
        for i in reversed(range(len(self._stage_to_grp))):
            cand = self._h5[self._stage_to_grp[f"stage_{i}"]]
            if _attr_int(cand.attrs, "EMPTY_PARTITION", default=0) != 1:
                grp = cand
                break
        if grp is None:
            self._fem_cache = None
            return None
        model_grp = (grp["MODEL"] if "MODEL" in grp else None)
        if model_grp is None:
            self._fem_cache = None
            return None
        from ...mesh.FEMData import FEMData
        built_fem = FEMData.from_ladruno_model(model_grp)
        built_fem.units = self.units
        self._fem_cache = built_fem
        return self._fem_cache  # type: ignore[return-value]

    def opensees_model(self) -> "Optional[OpenSeesModel]":
        """Build a **minimal** in-memory ``OpenSeesModel`` from the
        self-describing ``MODEL`` group — the canonical/self-sufficient
        path (schema Principle 0: a ``.ladruno`` *is* the native path,
        no sibling ``model.h5`` required).

        A ``.ladruno`` carries no ``/opensees`` bridge zone, so the bridge
        collections (materials/sections/transforms/elements/…) are empty;
        the broker wraps the file's geometry + inferred ``ndm``/``ndf``.
        ``from_ladruno`` prefers an explicit ``model_h5=`` when richer
        lineage / bridge records are wanted. This is **read-time
        interpretation**, not a transcode — nothing is re-encoded to disk.
        """
        fem = self.fem()
        if fem is None:
            if not self._particle_groups and not self._aem_groups:
                return None
            # An all-particle (ADR 0134 D3) or pure-AEM (ADR 0142 D3) file:
            # every stage is the recorder's empty stage. Wrap that stage's
            # empty MODEL group so the file opens without model_h5=, and
            # node/element reads refuse by name.
            from ...mesh.FEMData import FEMData
            last = (
                self.particle_stage_ids()[-1]
                if self._particle_groups else self.aem_stage_ids()[-1]
            )
            fem = FEMData.from_ladruno_model(
                self._resolve_stage_group(last)["MODEL"])
            fem.units = self.units
        from types import MappingProxyType

        from ...opensees.opensees_model import OpenSeesModel
        ndm = _eio._file_spatial_dim(self._h5)
        if ndm is None:
            raise SpatialDimUnknown(
                f"{self._path.name}: the spatial dimension is unknown "
                f"({_DIM_UNKNOWN}), so the model's ndm cannot be built. "
                f"Pass model_h5= to supply the model."
            )
        # A ``.ladruno`` does NOT record ndf — the DISPLACEMENT field is
        # always 3 translations regardless of rotational DOFs, so it can't
        # be inferred from result widths. The minimal broker uses ndm as a
        # safe default; pass ``model_h5=`` when the exact ndf matters
        # (e.g. reaction/rotation shorthand on a 6-DOF model).
        ndf = ndm
        return OpenSeesModel(
            _fem=fem,
            _model_name="ladruno",
            _ndm=ndm,
            _ndf=ndf,
            _snapshot_id="",
            _materials_by_family=MappingProxyType({}),
            _sections=(),
            _transforms=(),
            _beam_integration=(),
            _time_series=(),
            _elements=(),
            _fixes=(),
            _masses=(),
            _patterns=(),
            _recorders=(),
            _analysis_attrs=MappingProxyType({}),
            _analyze_call=None,
            _cuts=(),
            _sweeps=(),
        )

    # -- components / reads --------------------------------------------

    def available_components(
        self, stage_id: str, level: ResultLevel,
    ) -> list[str]:
        grp = self._resolve_stage_group(stage_id)
        if level is ResultLevel.PARTICLES:
            if stage_id not in self.particle_stage_ids():
                return []
            return self.particle_stage(stage_id).components()
        if level is ResultLevel.AEM_BLOCKS:
            if stage_id not in self.aem_stage_ids():
                return []
            return self.aem_stage(stage_id).block_components()
        if level is ResultLevel.AEM_INTERFACES:
            if stage_id not in self.aem_stage_ids():
                return []
            return self.aem_stage(stage_id).interface_components()
        if level is ResultLevel.NODES:
            on_nodes = _child(grp, "RESULTS/ON_NODES")
            if on_nodes is None:
                return []
            if stage_id in self._mode_refs:
                return modal_components(on_nodes)
            return self._node_components_of(on_nodes)

        on_elements = self._on_elements(stage_id)
        if stage_id in self._mode_refs:
            if level not in _MODE_ELEMENT_LEVELS:
                return []
            found = self._mode_element_results(stage_id)
            if (found is None
                    or _mode_number(self._mode_refs[stage_id][1]) not in found[1]):
                return []
            on_elements = found[0]
        if on_elements is None:
            return []
        if level is ResultLevel.GAUSS:
            return sorted(_eio.gauss_available(on_elements))
        if level is ResultLevel.LINE_STATIONS:
            return sorted(_eio.line_station_available(on_elements))
        if level is ResultLevel.ELEMENTS:
            ndm = _eio._file_spatial_dim(self._h5)
            if ndm is not None:
                return sorted(_eio.element_available(on_elements, ndm=ndm))
            indexed = _eio.indexed_nodal_force_buckets(on_elements)
            # Without indexed P<a>_<b> buckets no decode consults ndm
            # (axis-named columns name their quantity), so 3 never
            # reaches an answer here.
            listed = _eio.element_available(on_elements, ndm=3)
            if not indexed:
                return sorted(listed)
            # An indexed column is a translation only up to ndm. The read
            # refuses the global-frame names, so the listing leaves them
            # out; the localForce decode does not consult ndm.
            nodal = {
                c for c in listed.intersection(PER_ELEMENT_NODAL_FORCES)
                if _eio.nodal_force_token(c) == _eio.NODAL_FORCE_TOKEN
            }
            warnings.warn(
                f"{self._path.name}: the spatial dimension is unknown "
                f"({_DIM_UNKNOWN}), so the element components leave out "
                f"{sorted(nodal)}: the globalForce bucket(s) {indexed} "
                f"name their columns by DOF index, which reads as a "
                f"translation only up to that dimension. The raw "
                f"globalForce token stays readable.",
                UserWarning,
                stacklevel=2,
            )
            return sorted(listed.difference(nodal))
        if level is ResultLevel.FIBERS:
            return sorted(_eio.fiber_available(on_elements))
        if level is ResultLevel.LAYERS:
            return sorted(_eio.layer_available(on_elements))
        # SPRINGS: a .ladruno has no distinct spring level — zeroLength
        # material/force state is reachable through read_gauss /
        # read_elements. See _ladruno_element_io.
        return []

    def _locate_node_component(
        self, on_nodes: "h5py.Group", component: str,
    ) -> "Optional[tuple[str, int]]":
        # The group comes from the translation's precedence, never from
        # HDF5 iteration order.
        return locate_node_component(
            (
                (res_name, _decode(on_nodes[res_name].attrs["COMPONENTS"])
                 .split(","))
                for res_name in on_nodes
                if "COMPONENTS" in on_nodes[res_name].attrs
            ),
            component,
        )

    def node_partition_reduction(
        self, stage_id: str, component: str,
    ) -> "Optional[str]":
        """How the partition copies of ``component`` combine.

        Returns ``"NONE"``, ``"SUM"`` or ``"UNSUPPORTED"``, read from the
        ``PARTITION_REDUCTION`` attribute of the result group that holds
        the component, or from the group name when the file predates the
        attribute. ``None`` when the file does not record the component.
        """
        on_nodes = _child(self._resolve_stage_group(stage_id), "RESULTS/ON_NODES")
        if on_nodes is None:
            return None
        if stage_id in self._mode_refs:
            # A mode shape is the same at every copy of a node.
            if component in modal_components(on_nodes):
                return PARTITION_REDUCTION_NONE
            return None
        loc = self._locate_node_component(on_nodes, component)
        if loc is None:
            return None
        res_name, _ = loc
        res = on_nodes[res_name]
        if "PARTITION_REDUCTION" not in res.attrs:
            return partition_reduction_from_name(res_name)
        kind = _decode(res.attrs["PARTITION_REDUCTION"]).strip("\x00 ").upper()
        if kind not in PARTITION_REDUCTIONS:
            raise ValueError(
                f"{self._path}: {res_name}/PARTITION_REDUCTION is {kind!r}; "
                f"expected one of {PARTITION_REDUCTIONS}."
            )
        return kind

    def read_nodes(
        self,
        stage_id: str,
        component: str,
        *,
        node_ids: "Optional[ndarray]" = None,
        time_slice: TimeSlice = None,
    ) -> NodeSlab:
        self._refuse_on_particles(stage_id, f"node component {component!r}")
        slab = self._read_nodes_as_recorded(
            stage_id, component, node_ids=node_ids, time_slice=time_slice,
        )
        return self._rotation_mask.apply(slab, _child(
            self._resolve_stage_group(stage_id), "MODEL/ELEMENTS",
        ))

    def _read_nodes_as_recorded(
        self,
        stage_id: str,
        component: str,
        *,
        node_ids: "Optional[ndarray]" = None,
        time_slice: TimeSlice = None,
    ) -> NodeSlab:
        grp = self._resolve_stage_group(stage_id)
        time = self.time_vector(stage_id)
        t_idx = resolve_time_slice(time_slice, time)
        on_nodes = _child(grp, "RESULTS/ON_NODES")
        if on_nodes is None:
            return _empty_node_slab(component, time, t_idx)
        if stage_id in self._mode_refs:
            got = read_mode_shape(
                on_nodes, self._mode_refs[stage_id][1], component,
                node_ids=node_ids,
            )
            if got is None:
                return _empty_node_slab(component, time, t_idx)
            shape, shape_ids = got
            return NodeSlab(
                component=component,
                values=np.repeat(shape[None, :], t_idx.size, axis=0),
                node_ids=shape_ids, time=time[t_idx],
            )
        loc = self._locate_node_component(on_nodes, component)
        if loc is None:
            return _empty_node_slab(component, time, t_idx)
        res_name, col = loc
        res = on_nodes[res_name]
        ids = np.asarray(res["ID"][...], dtype=np.int64).flatten()
        # DATA is chunked [T × nIds × nComp]: read only the requested
        # steps, nodes and column (a hyperslab), never the whole array.
        rows: "Optional[ndarray]" = None
        sel_ids = ids
        if node_ids is not None:
            want = np.asarray(node_ids, dtype=np.int64)
            rows = np.flatnonzero(np.isin(ids, want))
            sel_ids = ids[rows]
        vals = read_hyperslab(
            res["DATA"], t_idx, rows, np.array([col]),
        )[:, :, 0]  # (T, N)
        return NodeSlab(
            component=component, values=vals, node_ids=sel_ids, time=time[t_idx],
        )

    # -- local axes (beam/shell orientation — Ladruno-only extension) --

    def _raw_local_axes(self, stage_id: str) -> dict[int, ndarray]:
        """Recorded ``{ops_tag: quaternion}`` map from ``MODEL/LOCAL_AXES``."""
        import h5py

        grp = self._resolve_stage_group(stage_id)
        la = _child(grp, "MODEL/LOCAL_AXES")
        id_to_quat: dict[int, ndarray] = {}
        if isinstance(la, h5py.Group):
            for cls_name in la:
                sub = la[cls_name]
                if (not isinstance(sub, h5py.Group) or "ID" not in sub
                        or "FRAME" not in sub):
                    continue
                ids = np.asarray(sub["ID"][...]).flatten().astype(np.int64)
                frames = np.asarray(
                    sub["FRAME"][...], dtype=np.float64,
                ).reshape(-1, 4)
                for eid, frame in zip(ids, frames):
                    id_to_quat[int(eid)] = frame
        return id_to_quat

    def has_element_active(self, stage_id: str) -> bool:
        """Whether ``stage_id`` carries ``RESULTS/ON_ELEMENTS/ACTIVE`` (minor >= 4)."""
        grp = self._resolve_stage_group(stage_id)
        if stage_id in self._mode_refs:
            return False
        return _child(grp, "RESULTS/ON_ELEMENTS/ACTIVE") is not None

    def read_element_active(
        self,
        stage_id: str,
        *,
        element_ids: "Optional[ndarray]" = None,
        time_slice: TimeSlice = None,
    ) -> ElementActiveSlab:
        """Read per-step FE element ``ACTIVE`` mask from ``RESULTS/ON_ELEMENTS/ACTIVE``."""
        self._refuse_on_mode(stage_id, "element active masks")
        grp = self._resolve_stage_group(stage_id)
        ag = _child(grp, "RESULTS/ON_ELEMENTS/ACTIVE")
        if ag is None:
            raise ValueError(
                f"{self._path.name}: stage {stage_id!r} has no RESULTS/ON_ELEMENTS/ACTIVE "
                "group (record with '-active' or on a mixed FE+AEM minor-4 stage)."
            )
        raw_ids = np.asarray(ag["ID"][...], dtype=np.int64).ravel()
        cut = self._cut(grp)
        n_rows = min(int(ag["STEP"].shape[0]), int(ag["TIME"].shape[0]), int(ag["DATA"].shape[0]))
        if cut is not None:
            n_rows = min(n_rows, cut)
        steps = np.asarray(ag["STEP"][:n_rows], dtype=np.int64).ravel()
        times = np.asarray(ag["TIME"][:n_rows], dtype=np.float64).ravel()
        t_idx = resolve_time_slice(time_slice, times)
        if element_ids is None:
            e_pos = np.arange(raw_ids.size, dtype=np.int64)
            out_ids = raw_ids.astype(np.int32)
        else:
            wanted = np.asarray(element_ids, dtype=np.int64).ravel()
            id_to_pos = {int(eid): pos for pos, eid in enumerate(raw_ids)}
            missing = [int(eid) for eid in wanted if int(eid) not in id_to_pos]
            if missing:
                raise KeyError(
                    f"{self._path.name} {stage_id}: element id(s) {missing[:10]} "
                    "not found in RESULTS/ON_ELEMENTS/ACTIVE/ID."
                )
            e_pos = np.asarray([id_to_pos[int(eid)] for eid in wanted], dtype=np.int64)
            out_ids = raw_ids[e_pos].astype(np.int32)
        ds = ag["DATA"]
        if t_idx.size == 0:
            vals = np.empty((0, e_pos.size), dtype=np.uint8)
        elif t_idx.size == 1:
            k = int(t_idx[0])
            vals = np.asarray(ds[k : k + 1], dtype=np.uint8)[:, e_pos]
        elif int(t_idx[-1] - t_idx[0]) == t_idx.size - 1 and bool(np.all(np.diff(t_idx) == 1)):
            vals = np.asarray(ds[int(t_idx[0]) : int(t_idx[-1]) + 1], dtype=np.uint8)[:, e_pos]
        else:
            vals = np.stack([np.asarray(ds[int(k)], dtype=np.uint8)[e_pos] for k in t_idx], axis=0)
        return ElementActiveSlab(
            values=vals,
            element_ids=out_ids,
            step=steps[t_idx],
            time=times[t_idx],
        )

    def read_local_axes(
        self,
        stage_id: str,
        *,
        element_ids: "Optional[ndarray]" = None,
    ) -> "LocalAxes":
        """Per-element local frames from ``MODEL/LOCAL_AXES``.

        Ladruno groups frames by class (``<classTag>-<ClassName>/{ID,
        FRAME}``); this flattens them into one ``{element_id: quaternion}``
        lookup, relabelled to ``fem_eid`` when a tag translator is
        attached. ``element_ids=None`` returns every recorded frame (sorted
        by id); an explicit list returns those ids with an identity-frame
        fallback for any element without a recorded frame.

        The reference frame only: the per-step co-rotational stream
        ``RESULTS/ON_ELEMENTS/LOCAL_AXES`` is not read here. Its layout
        (#2451) is one class bucket ``{ID[nE], DATA[T, nE, 3|4|9]}`` with
        optional ``STEP[T]`` and ``TIME[T]`` (the fork writes 4-wide
        quaternions), fork schema §7.0, not §5's ``DATA/STEP_<k>``; the
        viewer's ``reader/ladrunoLocalAxes.ts`` reads it.

        An explicit list translates like every element read (#2933): an
        id that names two elements of the model archive is refused, and
        only the requested elements' frames are relabelled, so two frames
        never fold into one id.
        """
        from .._slabs import LocalAxes

        if element_ids is not None:
            # A copy: the returned ids must not alias the caller's array.
            element_ids = np.asarray(element_ids, dtype=np.int64).flatten()
        bucket, index_to_fem = self._element_read_translation(element_ids)
        raw = self._raw_local_axes(stage_id)
        if raw:
            raw_ids = np.fromiter(raw.keys(), dtype=np.int64, count=len(raw))
            if bucket is not None:
                raw_ids = raw_ids[np.isin(raw_ids, bucket)]
            fem_ids = index_to_fem(raw_ids)
            id_to_quat = {
                int(fid): raw[int(oid)]
                for fid, oid in zip(fem_ids, raw_ids)
            }
        else:
            id_to_quat = {}
        if element_ids is None:
            out_ids = np.array(sorted(id_to_quat), dtype=np.int64)
        else:
            out_ids = element_ids
        quats = np.tile(
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            (out_ids.size, 1),
        )
        for k, eid in enumerate(out_ids):
            q = id_to_quat.get(int(eid))
            if q is not None:
                quats[k, :] = q
        return LocalAxes(element_ids=out_ids, quaternions=quats)

    # -- energy balance (Ladruno-only extension, not in the protocol) --

    def read_energy(
        self,
        stage_id: str,
        *,
        region: "Optional[int]" = None,
        time_slice: TimeSlice = None,
    ) -> "tuple[list[str], ndarray, ndarray]":
        """Read the energy-balance time history (recorder ``-G energy``).

        Returns ``(component_names, values[T, nComp], time[T])``.
        ``region=None`` → whole-domain ``RESULTS/ON_DOMAIN/energyBalance``;
        ``region=<tag>`` → the matching row of
        ``RESULTS/ON_REGIONS/energyBalance``. Raises if the channel is
        absent (energy was not requested at record time).
        """
        self._refuse_on_mode(stage_id, "the energy balance")
        grp = self._resolve_stage_group(stage_id)
        bucket = "ON_REGIONS" if region is not None else "ON_DOMAIN"
        eg = _child(grp, f"RESULTS/{bucket}/energyBalance")
        if eg is None:
            name = grp.name.lstrip("/")
            if name in self._aem_groups and self.format_minor_version < 4:
                if region is not None:
                    raise ValueError(
                        f"{self._path.name}: per-region energy (region={region}) "
                        "is not recorded on minor-3 AEM stages; pass region=None."
                    )
                cols, values, time = self.aem_stage(stage_id).read_canonical_energy()
                t_idx = resolve_time_slice(time_slice, time)
                return cols, values[t_idx], time[t_idx]
            raise ValueError(
                f"This .ladruno has no {bucket}/energyBalance channel — "
                "energy was not recorded. Add the recorder's '-G energy' "
                "verb at record time."
            )
        cols = [c.strip() for c in _decode(eg.attrs["COMPONENTS"]).split(",")]
        ids = np.asarray(eg["ID"][...], dtype=np.int64).flatten()
        # A killed file's stage stops at T' (schema §7b.2).
        cut = self._cut(grp)
        time = np.asarray(
            eg["TIME"][...] if cut is None else eg["TIME"][:cut],
            dtype=np.float64,
        ).flatten()
        if region is None:
            row = 0
        else:
            matches = np.where(ids == int(region))[0]
            if matches.size == 0:
                raise ValueError(
                    f"region {region} is not in this .ladruno's per-region "
                    f"energy (recorded region tags: {ids.tolist()})."
                )
            row = int(matches[0])
        t_idx = resolve_time_slice(time_slice, time)
        # (T, nComp): one region row of DATA[T × nIds × nComp].
        values = read_hyperslab(eg["DATA"], t_idx, np.array([row]))[:, 0, :]
        return cols, values, time[t_idx]

    def available_energy_regions(self, stage_id: str) -> list[int]:
        """Region tags for which per-region energy was recorded.

        Returns the ``RESULTS/ON_REGIONS/energyBalance/ID`` tags in
        recording order (the recorder's ``-G energy <tag...>`` regions),
        so a caller can discover which tag to pass to :meth:`read_energy`.
        Empty when only the whole-model balance (``ON_DOMAIN``) was
        recorded, or when energy was not recorded at all.
        """
        grp = self._resolve_stage_group(stage_id)
        eg = _child(grp, "RESULTS/ON_REGIONS/energyBalance")
        if eg is None or stage_id in self._mode_refs:
            return []
        ids = np.asarray(eg["ID"][...], dtype=np.int64).flatten()
        return [int(t) for t in ids]

    # -- node envelopes (recorder -envelope, Ladruno-only extension) ---

    def available_node_envelope_components(self, stage_id: str) -> list[str]:
        """Canonical node components present under ``RESULTS/ENVELOPES/
        ON_NODES`` (the recorder's ``-envelope`` mode). Empty when the file
        was not recorded with ``-envelope`` (the time-series ``ON_NODES``
        path then carries the data instead)."""
        grp = self._resolve_stage_group(stage_id)
        env = _child(grp, "RESULTS/ENVELOPES/ON_NODES")
        if env is None or stage_id in self._mode_refs:
            return []
        return self._node_components_of(env)

    def read_node_envelope(
        self,
        stage_id: str,
        component: str,
        *,
        node_ids: "Optional[ndarray]" = None,
    ) -> NodeEnvelope:
        """Per-node time-reduced extremes for ``component`` (recorder
        ``-envelope``).

        Reads ``RESULTS/ENVELOPES/ON_NODES/<RESULT>/{MIN,MAX,ABSMAX,
        ARG_STEP}`` — componentwise running extremes the recorder
        accumulates *instead of* a time series when ``-envelope`` is set.
        Raises :class:`ValueError` if the file has no node envelopes (it
        was recorded as a plain time series) or the component is absent.
        A rotation a node does not have reads NaN, with ``arg_step``
        ``-1``, as :meth:`read_nodes` masks it.
        """
        self._refuse_on_mode(stage_id, "node envelopes")
        grp = self._resolve_stage_group(stage_id)
        env = _child(grp, "RESULTS/ENVELOPES/ON_NODES")
        if env is None:
            raise ValueError(
                "This .ladruno has no RESULTS/ENVELOPES/ON_NODES — it was "
                "not recorded with the '-envelope' flag (the time-series "
                "ON_NODES path carries the data; use read_nodes instead)."
            )
        loc = self._locate_node_component(env, component)
        if loc is None:
            avail = self._node_components_of(env)
            raise ValueError(
                f"component {component!r} is not in this .ladruno's node "
                f"envelopes (available: {avail})."
            )
        res_name, col = loc
        res = env[res_name]
        ids = np.asarray(res["ID"][...], dtype=np.int64).flatten()
        if node_ids is not None:
            mask = np.isin(ids, np.asarray(node_ids, dtype=np.int64))
        else:
            mask = np.ones(ids.size, dtype=bool)

        absent = self._rotation_mask.absent(
            component, ids[mask], _child(grp, "MODEL/ELEMENTS"),
        )

        def _col(name: str, dtype) -> ndarray:
            out = np.asarray(res[name][...], dtype=dtype)[mask, col]
            if absent is not None:
                out[absent] = np.nan if dtype is np.float64 else -1
            return out

        return NodeEnvelope(
            node_ids=ids[mask],
            min=_col("MIN", np.float64),
            max=_col("MAX", np.float64),
            absmax=_col("ABSMAX", np.float64),
            arg_step=_col("ARG_STEP", np.int64),
        )

    @staticmethod
    def _node_components_of(on_nodes: "h5py.Group") -> list[str]:
        """Canonical node components carried by an ``ON_NODES``-shaped group
        (shared by the time-series and envelope paths — both key result
        groups by ``COMPONENTS``)."""
        out: list[str] = []
        for res_name in on_nodes:
            res = on_nodes[res_name]
            if "COMPONENTS" not in res.attrs:
                continue
            for label in _decode(res.attrs["COMPONENTS"]).split(","):
                canon = canonical_node_component(res_name, label.strip())
                if canon is not None and canon not in out:
                    out.append(canon)
        return out

    # -- element-level reads (L2b-2) -----------------------------------

    def _on_elements(self, stage_id: str) -> Any:
        """The stage's own ``RESULTS/ON_ELEMENTS``, without its modes'."""
        grp = self._resolve_stage_group(stage_id)
        return stage_element_results(_child(grp, "RESULTS/ON_ELEMENTS"))

    def _require_element_results(
        self, on_elements: "Optional[h5py.Group]", *,
        family: str, component: str, stage_id: str,
    ) -> "h5py.Group":
        """Fail loud when the stage records no element results at all.

        The empty-container answer this replaces once cost a full field
        capture — see :func:`_eio.require_element_results` for the scope
        rule (missing *group*, not missing component).
        """
        return _eio.require_element_results(
            on_elements, family=family, component=component,
            source=self._path, stage_id=stage_id,
        )

    def read_elements(
        self, stage_id: str, component: str, *,
        element_ids: "Optional[ndarray]" = None, time_slice: TimeSlice = None,
    ) -> ElementSlab:
        self._refuse_on_particles(stage_id, f"element component {component!r}")
        time = self.time_vector(stage_id)
        t_idx = resolve_time_slice(time_slice, time)
        on_e, rows = self._element_source(
            stage_id, t_idx, family="element", component=component,
        )
        bucket_ids, index_to_fem = self._element_read_translation(element_ids)
        # A ``nodal_resisting_*`` name decodes ``globalForce`` per node by
        # the spatial dimension (a ``_local_`` one decodes ``localForce``
        # by the catalog's class layout), and refuses by name when the
        # file is unable to answer. A token read does not use the
        # dimension.
        ndm: Optional[int] = None
        if component in PER_ELEMENT_NODAL_FORCES:
            ndm = _eio._file_spatial_dim(self._h5)
            if ndm is None:
                indexed = _eio.indexed_nodal_force_buckets(on_e)
                if indexed and (_eio.nodal_force_token(component)
                                == _eio.NODAL_FORCE_TOKEN):
                    raise SpatialDimUnknown(
                        f"{self._path.name}: element component "
                        f"{component!r} decodes the globalForce bucket(s) "
                        f"{indexed}, whose columns are named by DOF index "
                        f"and read as a translation only up to the spatial "
                        f"dimension. The file gives none ({_DIM_UNKNOWN}). "
                        f"Read the globalForce token for the raw columns."
                    )
                # No globalForce bucket is indexed (or the name reads
                # localForce), so the decode answers the same at any ndm:
                # axis-named columns name their quantity, a mixed or
                # unparseable bucket is refused either way, and the
                # localForce layout comes from the class.
                ndm = 3
        result = _eio.read_element_slab(
            on_e, component,
            t_idx=rows, element_ids=bucket_ids, ndm=ndm,
        )
        if result is None:
            self._refuse_unrecorded_on_mode(
                stage_id, component, ResultLevel.ELEMENTS)
            return _empty_element_slab(component, time, time_slice)
        values, eids = result
        return ElementSlab(
            component=component, values=values,
            element_ids=index_to_fem(eids), time=time[t_idx],
        )

    def read_line_stations(
        self, stage_id: str, component: str, *,
        element_ids: "Optional[ndarray]" = None, time_slice: TimeSlice = None,
    ) -> LineStationSlab:
        self._refuse_on_particles(stage_id, f"line-station component {component!r}")
        time = self.time_vector(stage_id)
        t_idx = resolve_time_slice(time_slice, time)
        grp = self._resolve_stage_group(stage_id)
        on_e, rows = self._element_source(
            stage_id, t_idx, family="line-station", component=component,
        )
        bucket_ids, index_to_fem = self._element_read_translation(element_ids)
        result = _eio.read_line_station_slab(
            on_e, component,
            t_idx=rows, element_ids=bucket_ids,
            model_elements=_child(grp, "MODEL/ELEMENTS"),
        )
        if result is None:
            self._refuse_unrecorded_on_mode(
                stage_id, component, ResultLevel.LINE_STATIONS)
            return _empty_line_station_slab(component, time, t_idx)
        values, element_index, station_coord = result
        if np.size(t_idx):
            self._warn_mixed_station_sources(
                on_e, component, element_index, index_to_fem,
            )
        fem_index = index_to_fem(element_index)
        return LineStationSlab(
            component=component, values=values,
            element_index=fem_index,
            station_natural_coord=station_coord, time=time[t_idx],
            local_axes_quaternion=self._line_station_quaternions(
                stage_id, element_index,
            ),
        )

    def _warn_mixed_station_sources(
        self, on_e: "h5py.Group", component: str, element_index: ndarray,
        index_to_fem: Any,
    ) -> None:
        """One :class:`LadrunoLineStationSourcesMixed` for a line-stations
        read whose elements took ``component`` from a lower-ranked source
        while their section-level bucket records the component's siblings.

        A section-level bucket (``LEVELS==2``) that records components of
        ``component``'s family (section forces, or section deformations)
        but not ``component`` itself leaves its elements to
        ``localForce``/``basicForce``. Those in ``element_index`` (the
        file's tags the read returns) are grouped by ``(class, components,
        section station count)``; an element some other section bucket
        serves ``component`` for read at its sections and is not mixed.
        An unparseable bucket is passed over: the slab read already named
        it.
        """
        force = set(_eio._SECTION_FORCE_TO_CANONICAL.values())
        deform = set(_eio._SECTION_DEFORM_TO_CANONICAL.values())
        family = (force if component in force
                  else deform if component in deform else None)
        if family is None or element_index.size == 0:
            return
        tags, counts = np.unique(element_index, return_counts=True)
        served: list[ndarray] = []
        # (class, components, section station count), the bucket's ids
        without: list[tuple[tuple[str, tuple[str, ...], int], ndarray]] = []
        for token in on_e:
            for key in on_e[token]:
                bucket = on_e[token][key]
                try:
                    blocks = _eio.parse_blocks(bucket)
                except (KeyError, ValueError):
                    continue
                comps: list[str] = []
                gauss: set[int] = set()
                for b in blocks:
                    if b.level != 2:
                        continue
                    for name in b.comp_names:
                        canon = _eio.section_canonical(name)
                        if canon in family:
                            gauss.add(b.gauss_id)
                            if canon not in comps:
                                comps.append(canon)
                if not comps or "ID" not in bucket:
                    continue
                ids = np.asarray(bucket["ID"][...], dtype=np.int64).ravel()
                if component in comps:
                    served.append(ids)
                    continue
                without.append(((_eio._class_name(key) or "<unparsed>",
                                 tuple(comps), len(gauss)), ids))
        if not without:
            return
        # Vectorised over the read's tags: a per-id Python walk of every
        # bucket would cost each read the whole file's element count.
        pending = (~np.isin(tags, np.concatenate(served)) if served
                   else np.ones(tags.size, dtype=bool))
        mixed: dict[tuple[str, tuple[str, ...], int],
                    tuple[set[int], list[ndarray]]] = {}
        # The last bucket that lists a tag names its entry.
        for entry, ids in reversed(without):
            hit = pending & np.isin(tags, ids)
            if not hit.any():
                continue
            pending &= ~hit
            n_set, group = mixed.setdefault(entry, (set(), []))
            n_set.update(counts[hit].tolist())
            group.append(tags[hit])
        if not mixed:
            return
        parts = []
        for (cls, comps_t, n_sec), (n_set, group) in sorted(mixed.items()):
            eids = np.sort(np.asarray(
                index_to_fem(np.concatenate(group)), dtype=np.int64))
            n_read = " or ".join(str(n) for n in sorted(n_set))
            parts.append(
                f"{cls} element(s) {eids[:10].tolist()}"
                f"{' ...' if eids.size > 10 else ''} read {component!r} at "
                f"{n_read} station(s) from localForce/basicForce, but "
                f"{list(comps_t)} at {n_sec} section station(s), whose "
                f"section bucket records no {component!r}")
        warnings.warn(
            f".ladruno line-stations read of {component!r} in "
            f"{self._path.name} mixes station sets: " + "; ".join(parts)
            + f". Each value is right, but the element's components do not "
            f"share stations. A section that answers {component!r} reads "
            f"every component at the sections.",
            LadrunoLineStationSourcesMixed, stacklevel=3,
        )

    def _line_station_quaternions(
        self, stage_id: str, element_index: ndarray,
    ) -> "Optional[ndarray]":
        """Per-row beam quaternion for a line-station slab, or ``None``.

        Maps each row's element tag to its ``MODEL/LOCAL_AXES`` frame.
        Returns ``None`` when the stage records no frames at all (the
        diagram then falls back to node geometry); otherwise a ``(sum_S, 4)``
        array with NaN rows for elements that have no recorded frame
        (per-element fallback).
        """
        id_to_quat = self._raw_local_axes(stage_id)
        if not id_to_quat:
            return None
        nan_row = np.full(4, np.nan, dtype=np.float64)
        return np.stack([
            id_to_quat.get(int(e), nan_row) for e in element_index
        ])

    def read_gauss(
        self, stage_id: str, component: str, *,
        element_ids: "Optional[ndarray]" = None, time_slice: TimeSlice = None,
    ) -> GaussSlab:
        self._refuse_on_particles(stage_id, f"gauss component {component!r}")
        time = self.time_vector(stage_id)
        t_idx = resolve_time_slice(time_slice, time)
        grp = self._resolve_stage_group(stage_id)
        on_elements = self._on_elements(stage_id)
        if (stage_id not in self._mode_refs
                and (on_elements is None or not len(on_elements))
                and _per_material_strain_token(component) is not None):
            # A part with no element results can still list a Tri31
            # element the read covers. The partitioned reader drops such a
            # part (MissingElementResults), so the listing is checked
            # first.
            bucket_ids, index_to_fem = self._element_read_translation(
                element_ids)
            self._refuse_unrecorded_strain(
                grp, on_elements, component, np.empty(0, dtype=np.int64),
                element_ids=bucket_ids, index_to_fem=index_to_fem,
            )
        on_e, rows = self._element_source(
            stage_id, t_idx, family="gauss (stress / strain)",
            component=component,
        )
        bucket_ids, index_to_fem = self._element_read_translation(element_ids)
        result = _eio.read_gauss_slab(
            on_e, _child(grp, "MODEL/ELEMENTS"), component,
            t_idx=rows, element_ids=bucket_ids,
        )
        self._refuse_unrecorded_strain(
            grp, on_e, component,
            np.empty(0, dtype=np.int64) if result is None else result[1],
            element_ids=bucket_ids, index_to_fem=index_to_fem,
        )
        if result is None:
            self._refuse_unrecorded_on_mode(
                stage_id, component, ResultLevel.GAUSS)
            return _empty_gauss_slab(component, time, t_idx)
        values, element_index, natural_coords = result
        return GaussSlab(
            component=component, values=values,
            element_index=index_to_fem(element_index),
            natural_coords=natural_coords, local_axes_quaternion=None,
            time=time[t_idx],
        )

    def _refuse_unrecorded_strain(
        self,
        stage: "h5py.Group",
        on_elements: Any,
        component: str,
        returned: ndarray,
        *,
        element_ids: "Optional[ndarray]",
        index_to_fem: Any,
    ) -> None:
        """Raise :class:`MPCOStrainNotRecorded` when a strain read covers
        elements of a class with no element-level strain response and the
        file holds no strain row for them (#2895, the ``.ladruno`` side of
        #2893).

        The elements in scope are those of ``stage``'s ``MODEL/ELEMENTS``
        listing (column 0 of each class group's ``CONNECTIVITY``) whose
        class is in ``PER_MATERIAL_STRAIN_CLASSES`` and whose catalog
        strain row carries ``component``, narrowed to ``element_ids``
        (OpenSees tags; ``None`` asks for every element). An element is
        recorded when the read returns a column for it (``returned``) or
        its ID is in any strain-token bucket of ``on_elements``, the
        element results read (``strains``, ``material.strain``), as on the
        MPCO side: a bucket that holds the element but not ``component``
        answers like a stress read of a missing column, so it is not
        refused. A stage that lists no elements has none in scope.
        """
        import h5py

        catalog_token = _per_material_strain_token(component)
        # Not a strain read for any such class (a stress read): no listing
        # is looked at.
        if catalog_token is None:
            return
        elements = _child(stage, "MODEL/ELEMENTS")
        if elements is None:
            return
        wanted = (None if element_ids is None
                  else np.asarray(element_ids, dtype=np.int64))
        in_scope: dict[str, list[ndarray]] = {}
        for grp_name in elements:
            grp = elements[grp_name]
            if not (isinstance(grp, h5py.Group) and "CONNECTIVITY" in grp):
                continue
            conn = grp["CONNECTIVITY"]
            if not (conn.ndim == 2 and conn.shape[0] and conn.shape[1]):
                continue
            tags = np.asarray(conn[:, 0], dtype=np.int64)
            if wanted is not None:
                tags = tags[np.isin(tags, wanted)]
            if not tags.size:
                continue
            try:
                key = parse_mpco_element_key(grp_name)
            except ValueError as exc:
                # Only a listing the read covers can hide such a class.
                raise ValueError(
                    f".ladruno gauss read of {component!r} in "
                    f"{self._path.name}: the element listing {grp.name} "
                    f"names no class ({exc}), and the read covers its "
                    f"element(s) "
                    f"{np.asarray(index_to_fem(tags), np.int64).tolist()}, "
                    f"so it cannot tell whether they answer element-level "
                    f"strain."
                ) from exc
            if not needs_per_material_strain(key.class_name, catalog_token):
                continue
            # A class whose strain row lacks the component would not answer
            # it from any record; one with no row is kept in scope.
            layout = _melem.catalog_layout(
                key, catalog_token, where=grp.name,
            )
            answers = layout is None or component in (
                layout.component_layout
                + (_melem._PLANE_OUT_OF_PLANE.get(layout.component_layout),)
            )
            if not answers:
                continue
            in_scope.setdefault(key.class_name, []).append(tags)
        if not in_scope:
            return
        recorded = np.concatenate(
            [np.asarray(returned, dtype=np.int64).ravel()]
            + _strain_bucket_ids(on_elements, component, catalog_token),
        )
        missing = {
            cls: np.setdiff1d(np.concatenate(parts), recorded)
            for cls, parts in in_scope.items()
        }
        missing = {cls: ids for cls, ids in missing.items() if ids.size}
        if not missing:
            return
        listing = "; ".join(
            f"{cls} element(s) "
            f"{np.asarray(index_to_fem(ids), dtype=np.int64).tolist()}"
            for cls, ids in sorted(missing.items())
        )
        classes = sorted(missing)
        raise MPCOStrainNotRecorded(
            f".ladruno gauss read of {component!r} in {self._path.name} "
            f"covers {listing}, and the file holds no {component!r} rows "
            f"for them. {', '.join(classes)} answers no element-level "
            f"strain (ops.eleResponse(eid, 'strains') is empty), so a "
            f"strains record leaves those elements out, and the read would "
            f"drop them in silence. Record the strain with "
            f"element_class_name={classes[0]!r} on the recorder "
            f"declaration, which records it per Gauss point "
            f"(material.strain), or read only elements of other classes "
            f"(element_ids, or a physical group without them)."
        )

    def read_fibers(
        self, stage_id: str, component: str, *,
        element_ids: "Optional[ndarray]" = None,
        gp_indices: "Optional[ndarray]" = None, time_slice: TimeSlice = None,
    ) -> FiberSlab:
        self._refuse_on_mode(stage_id, f"fiber component {component!r}")
        self._refuse_on_particles(stage_id, f"fiber component {component!r}")
        time = self.time_vector(stage_id)
        t_idx = resolve_time_slice(time_slice, time)
        grp = self._resolve_stage_group(stage_id)
        on_e = self._require_element_results(
            self._on_elements(stage_id),
            family="fiber", component=component, stage_id=stage_id,
        )
        bucket_ids, index_to_fem = self._element_read_translation(element_ids)
        result = _eio.read_fiber_slab(
            on_e, _child(grp, "MODEL/ELEMENTS"),
            _child(grp, "MODEL/SECTION_ASSIGNMENTS"), component,
            t_idx=t_idx, element_ids=bucket_ids,
            gp_indices=gp_indices,
        )
        if result is None:
            return _empty_fiber_slab(component, time, t_idx)
        values, ei, gpi, station_xi, y, z, area, mtag = result
        return FiberSlab(
            component=component, values=values,
            element_index=index_to_fem(ei), gp_index=gpi,
            y=y, z=z, area=area, material_tag=mtag, time=time[t_idx],
            station_natural_coord=station_xi,
        )

    def read_layers(
        self, stage_id: str, component: str, *,
        element_ids: "Optional[ndarray]" = None,
        gp_indices: "Optional[ndarray]" = None,
        layer_indices: "Optional[ndarray]" = None, time_slice: TimeSlice = None,
    ) -> LayerSlab:
        """Layered-shell layer state, as the MPCO reader returns it.

        A layered shell writes under the fiber tokens with several
        components per layer (``fiber_stress_<c>`` / ``fiber_strain_<c>``);
        the frame comes from the file's node coordinates, since a
        ``.ladruno`` stores no shell ``LOCAL_AXES`` (#1995). A stage with
        no ``RESULTS/ON_ELEMENTS`` reads an empty slab and lists no layer
        component: the partitioned reader concatenates every rank's layer
        read, and a rank may hold no element.
        """
        self._refuse_on_mode(stage_id, f"layer component {component!r}")
        self._refuse_on_particles(stage_id, f"layer component {component!r}")
        time = self.time_vector(stage_id)
        t_idx = resolve_time_slice(time_slice, time)
        grp = self._resolve_stage_group(stage_id)
        on_e = self._on_elements(stage_id)
        if on_e is None:
            return _empty_layer_slab(component, time, t_idx)
        bucket_ids, index_to_fem = self._element_read_translation(element_ids)
        result = _eio.read_layer_slab(
            on_e, _child(grp, "MODEL"), component,
            t_idx=t_idx, element_ids=bucket_ids,
            gp_indices=gp_indices, layer_indices=layer_indices,
        )
        if result is None:
            return _empty_layer_slab(component, time, t_idx)
        values, ei, gpi, lyri, subi, thick, quat = result
        return LayerSlab(
            component=component, values=values,
            element_index=index_to_fem(ei), gp_index=gpi,
            layer_index=lyri, sub_gp_index=subi, thickness=thick,
            local_axes_quaternion=quat, time=time[t_idx],
        )

    def read_springs(
        self, stage_id: str, component: str, *,
        element_ids: "Optional[ndarray]" = None, time_slice: TimeSlice = None,
    ) -> SpringSlab:
        # A .ladruno has no distinct spring level: zeroLength force and
        # material stress/strain are already reachable via read_elements
        # (the ``force`` token) and read_gauss (``material.stress`` →
        # stress_xx). No bespoke spring slab. Always empty here.
        self._refuse_on_particles(stage_id, f"spring component {component!r}")
        time = self.time_vector(stage_id)
        return _empty_spring_slab(
            component, time, resolve_time_slice(time_slice, time),
        )


def attach_model_nodes_ndf(
    reader: object, model_h5: "str | Path", ndm: int,
) -> None:
    """Attach ``model_h5``'s per-node ndf and DOF roles to a one-file
    reader, or to every part of a partitioned one (#1971, #2028, #2029);
    see :func:`_mpco_nodal_io.attach_nodes_ndf`."""
    from ._ladruno_multi import LadrunoMultiPartitionReader

    attach_nodes_ndf(
        reader, (LadrunoReader, LadrunoMultiPartitionReader), model_h5, ndm,
    )
