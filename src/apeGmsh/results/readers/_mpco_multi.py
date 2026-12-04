"""Multi-partition MPCO reader.

OpenSees parallel runs (OpenSeesMP / OpenSeesSP) produce one ``.mpco``
file per MPI rank, named ``<stem>.part-<N>.mpco`` with ``<N>`` from 0
to (n_ranks − 1). Each partition holds the slice of nodes and
elements that lived on its rank, plus its own ``MODEL`` group (so
mid-analysis a partition's MODEL describes only the rank-local
topology) and the corresponding ``RESULTS`` slice.

Boundary nodes are typically replicated across partitions — each rank
keeps a local copy with identical kinematics, but a reaction or an
unbalanced load there is only that rank's share. Elements are disjoint:
each element lives on exactly one rank.

This module exposes :class:`MPCOMultiPartitionReader`, a thin façade
that wraps N :class:`MPCOReader` instances and implements the same
``ResultsReader`` protocol with stitching at read time:

- **Stages / time vector** — validated to match across partitions
  (a divergent stage list aborts construction loudly).
- **FEM** — union of nodes by ID (boundary duplicates collapse to a
  single row, first partition wins on coords) + concatenated
  per-element-class groups.
- **Component discovery** — union across partitions.
- **Slab reads** — node reads merge by ID, keeping the first copy of
  kinematics and summing the copies of reactions and unbalanced loads
  (see :func:`_merge_node_slabs`); element/gauss/line-station/
  fiber/layer/spring reads concatenate along the spatial axis, then
  sort by element id (see :func:`_id_order`), so a stitched read is in
  the serial read's order rather than grouped by rank.

Per the existing protocol, ``partitions(stage_id)`` returns one
``"partition_<i>"`` per wrapped reader. Callers that want
per-partition data can subset by element ID; the merge logic is
internal.
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Sequence

import numpy as np
from numpy import ndarray

from .._slabs import (
    ElementSlab,
    FiberSlab,
    GaussSlab,
    LayerSlab,
    LineStationSlab,
    NodeSlab,
    SpringSlab,
)
from . import _mpco_nodal_io as _mnodal
from ._gauss_refusals import refuse_mixed_gauss_dims
from ._mpco import MPCOGaussDimensionMixed, MPCOReader
from ._mpco_refusals import MPCOElementInTwoBuckets
from ._mpco_translation import (
    PARTITION_REDUCTION_NONE,
    PARTITION_REDUCTION_SUM,
    PARTITION_REDUCTION_UNSUPPORTED,
)
from ._protocol import ResultLevel, StageInfo, TimeSlice

if TYPE_CHECKING:
    from ...mesh.FEMData import FEMData


# ``Recorder.part-0.mpco`` style; the partition number is captured.
_PARTITION_FILENAME_RE = re.compile(
    r"^(?P<stem>.+?)\.part-(?P<idx>\d+)\.mpco$"
)


def discover_partition_files(path: str | Path) -> list[Path]:
    """Find every ``<stem>.part-<N>.mpco`` sibling of ``path``.

    Returns the sorted list (by partition index). If ``path`` does
    not match the partition naming convention, returns ``[path]``
    unchanged.

    Examples
    --------
    Given ``Recorder.part-0.mpco`` in a directory that also holds
    ``Recorder.part-1.mpco`` and ``Recorder.part-2.mpco``, returns
    all three sorted by index.
    """
    p = Path(path)
    m = _PARTITION_FILENAME_RE.match(p.name)
    if m is None:
        return [p]
    stem = m.group("stem")
    parent = p.parent
    matches: list[tuple[int, Path]] = []
    for sib in parent.glob(f"{stem}.part-*.mpco"):
        sm = _PARTITION_FILENAME_RE.match(sib.name)
        if sm is None or sm.group("stem") != stem:
            continue
        matches.append((int(sm.group("idx")), sib))
    if not matches:
        return [p]
    matches.sort(key=lambda pair: pair[0])
    # Verify partitions are contiguous from 0; fall back to "just
    # this file" if anything is missing — partial partition sets are
    # almost certainly user error and shouldn't be silently merged.
    indices = [i for i, _ in matches]
    if indices != list(range(len(indices))):
        raise ValueError(
            f"Partition files for stem {stem!r} are not contiguous "
            f"from 0 — found indices {indices}. Expected "
            f"{list(range(max(indices) + 1))}."
        )
    return [path for _, path in matches]


class MPCOMultiPartitionReader:
    """Façade over N :class:`MPCOReader` instances.

    Implements the :class:`apeGmsh.results.readers._protocol.ResultsReader`
    protocol structurally — duck-typed alongside ``MPCOReader`` and
    ``NativeReader``.
    """

    def __init__(self, paths: list[str | Path]) -> None:
        # Bound first, so ``close()`` / ``__del__`` find a list on a
        # facade whose construction failed.
        self._readers: list[MPCOReader] = []
        if not paths:
            raise ValueError(
                "MPCOMultiPartitionReader requires at least one path."
            )
        self._paths = [Path(p) for p in paths]
        # A part that fails to open, or a failed (or interrupted)
        # consistency read, closes every part opened so far and re-raises
        # the original error, so the part files stay unlocked.
        try:
            for p in self._paths:
                self._readers.append(MPCOReader(p))
            _validate_warning_once_per_mode(
                self._validate_consistency, self._paths,
            )
        except BaseException:
            self.close()
            raise
        self._fem_cache: "Optional[FEMData] | _Sentinel" = _SENTINEL
        # One AbsentDofWarning per façade, not one per part.
        self._absent_dof_warned = [False]

    def attach_tag_map(self, tag_map: "Any") -> None:
        """Forward the fem_eid↔ops-tag translator to every child reader.

        ADR 0043 slice 1.3 — each child :class:`MPCOReader` relabels its
        own ops-keyed slabs to fem_eid space; this façade stitches the
        already-fem-keyed partition slabs, so it needs no translation of
        its own. The map is mirrored locally so introspection
        (``_tag_map``) sees the same state as on a single-file reader.
        """
        self._tag_map = tag_map
        for r in self._readers:
            r.attach_tag_map(tag_map)

    def attach_nodes_ndf(
        self, nodes_ndf: "dict[int, int] | None", ndm: int, *,
        roles: "_mnodal.RolesSource",
    ) -> None:
        """Forward the model's per-node ndf and DOF roles to every part
        (#2028), so a partitioned rotation read masks as a one-file one
        does. Each part checks the ndf against its own ``MODEL/NODES``;
        ``roles`` is one shared source, read once for every part."""
        for r in self._readers:
            r.attach_nodes_ndf(nodes_ndf, ndm, roles=roles)

    def spatial_dim(self) -> int:
        """Coordinate column count of the capture; partition 0 answers (#1393)."""
        return self._readers[0].spatial_dim()

    def attach_stage_names(
        self, names: "Sequence[str]", kinds: "Sequence[str]",
    ) -> None:
        """Forward the program's stage names and kinds to every child
        reader (#1324, #1948).

        :meth:`stages` answers from partition 0, but every child keeps
        its own stage list, so each is renamed — the construction-time
        consistency check already proved they agree.
        """
        for r in self._readers:
            r.attach_stage_names(names, kinds)

    # ------------------------------------------------------------------
    # Construction-time validation
    # ------------------------------------------------------------------

    def _validate_consistency(self) -> None:
        """Stages and time vectors must match across all partitions."""
        per_reader_stages = [
            tuple((s.id, s.name, s.kind, s.n_steps) for s in r.stages())
            for r in self._readers
        ]
        first = per_reader_stages[0]
        for i, sigs in enumerate(per_reader_stages[1:], start=1):
            if sigs != first:
                raise ValueError(
                    f"Partition {i} ({self._paths[i].name}) reports "
                    f"different stage signatures than partition 0: "
                    f"got {sigs}, expected {first}."
                )
        # Time vectors must match per stage (same step count + values).
        for stage in self._readers[0].stages():
            t0 = self._readers[0].time_vector(stage.id)
            for i, r in enumerate(self._readers[1:], start=1):
                ti = r.time_vector(stage.id)
                if ti.shape != t0.shape:
                    raise ValueError(
                        f"Partition {i} time vector for stage "
                        f"{stage.name!r} has shape {ti.shape}; "
                        f"expected {t0.shape}."
                    )
                if not np.allclose(ti, t0):
                    raise ValueError(
                        f"Partition {i} time vector for stage "
                        f"{stage.name!r} differs from partition 0."
                    )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        for r in self._readers:
            try:
                r.close()
            except Exception:
                pass

    def __enter__(self) -> "MPCOMultiPartitionReader":
        return self

    def __del__(self) -> None:
        # Release every per-partition h5py handle on GC so jupyter
        # cell re-runs don't hold Windows file locks on the .mpco.
        self.close()

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Protocol — stage / time / partitions
    # ------------------------------------------------------------------

    def stages(self) -> list[StageInfo]:
        return self._readers[0].stages()

    def time_vector(self, stage_id: str) -> ndarray:
        return self._readers[0].time_vector(stage_id)

    def _part_names(self) -> list[str]:
        """Each part's file name, in ``self._readers`` order: the labels
        a stitch refusal names."""
        return [p.name for p in self._paths]

    def partitions(self, stage_id: str) -> list[str]:
        return [f"partition_{i}" for i in range(len(self._readers))]

    # ------------------------------------------------------------------
    # FEM — merge across partitions
    # ------------------------------------------------------------------

    def fem(self) -> "Optional[FEMData]":
        if not isinstance(self._fem_cache, _Sentinel):
            return self._fem_cache
        per_partition = [r.fem() for r in self._readers]
        # If every partition is missing FEM, surface None.
        if all(f is None for f in per_partition):
            self._fem_cache = None
            return None
        merged = _merge_partition_fems(per_partition)
        self._fem_cache = merged
        return merged

    def opensees_model(self):
        """MPCO files carry no ``/opensees/`` zone — always ``None``.

        Mirrors :meth:`MPCOReader.opensees_model`. Multi-partition
        MPCO runs share the same constraint: the zone is unique to
        apeGmsh-produced native files, so any model handle must be
        threaded through ``model_h5=`` on :meth:`Results.from_mpco`.
        """
        return None

    # ------------------------------------------------------------------
    # Component discovery — union across partitions
    # ------------------------------------------------------------------

    def available_components(
        self, stage_id: str, level: ResultLevel,
    ) -> list[str]:
        out: set[str] = set()
        for r in self._readers:
            out.update(r.available_components(stage_id, level))
        return sorted(out)

    # ------------------------------------------------------------------
    # Slab reads
    # ------------------------------------------------------------------

    def read_nodes(
        self,
        stage_id: str,
        component: str,
        *,
        node_ids: Optional[ndarray] = None,
        time_slice: TimeSlice = None,
    ) -> NodeSlab:
        with _mnodal.RotationMask.one_warning(self._absent_dof_warned):
            slabs = [
                r.read_nodes(
                    stage_id, component,
                    node_ids=node_ids, time_slice=time_slice,
                )
                for r in self._readers
            ]
        return _merge_node_slabs(
            slabs, component,
            _node_reduction(self._readers, self._paths, stage_id, component),
        )

    def read_elements(
        self,
        stage_id: str,
        component: str,
        *,
        element_ids: Optional[ndarray] = None,
        time_slice: TimeSlice = None,
    ) -> ElementSlab:
        slabs = [
            r.read_elements(
                stage_id, component,
                element_ids=element_ids, time_slice=time_slice,
            )
            for r in self._readers
        ]
        return _concat_element_slabs(slabs, component, self._part_names())

    def read_line_stations(
        self,
        stage_id: str,
        component: str,
        *,
        element_ids: Optional[ndarray] = None,
        time_slice: TimeSlice = None,
    ) -> LineStationSlab:
        slabs = [
            r.read_line_stations(
                stage_id, component,
                element_ids=element_ids, time_slice=time_slice,
            )
            for r in self._readers
        ]
        return _concat_line_station_slabs(slabs, component, self._part_names())

    def read_gauss(
        self,
        stage_id: str,
        component: str,
        *,
        element_ids: Optional[ndarray] = None,
        time_slice: TimeSlice = None,
    ) -> GaussSlab:
        slabs = [
            r.read_gauss(
                stage_id, component,
                element_ids=element_ids, time_slice=time_slice,
            )
            for r in self._readers
        ]
        return _concat_gauss_slabs(
            slabs, component, self._part_names(),
            reader="MPCO", mixed_error=MPCOGaussDimensionMixed,
        )

    def read_fibers(
        self,
        stage_id: str,
        component: str,
        *,
        element_ids: Optional[ndarray] = None,
        gp_indices: Optional[ndarray] = None,
        time_slice: TimeSlice = None,
    ) -> FiberSlab:
        slabs = [
            r.read_fibers(
                stage_id, component,
                element_ids=element_ids,
                gp_indices=gp_indices,
                time_slice=time_slice,
            )
            for r in self._readers
        ]
        return _concat_fiber_slabs(slabs, component, self._part_names())

    def read_layers(
        self,
        stage_id: str,
        component: str,
        *,
        element_ids: Optional[ndarray] = None,
        gp_indices: Optional[ndarray] = None,
        layer_indices: Optional[ndarray] = None,
        time_slice: TimeSlice = None,
    ) -> LayerSlab:
        slabs = [
            r.read_layers(
                stage_id, component,
                element_ids=element_ids,
                gp_indices=gp_indices,
                layer_indices=layer_indices,
                time_slice=time_slice,
            )
            for r in self._readers
        ]
        return _concat_layer_slabs(slabs, component, self._part_names())

    def read_springs(
        self,
        stage_id: str,
        component: str,
        *,
        element_ids: Optional[ndarray] = None,
        time_slice: TimeSlice = None,
    ) -> SpringSlab:
        slabs = [
            r.read_springs(
                stage_id, component,
                element_ids=element_ids,
                time_slice=time_slice,
            )
            for r in self._readers
        ]
        return _concat_spring_slabs(slabs, component, self._part_names())


# =====================================================================
# Stitching helpers — node merge, element concat
# =====================================================================

def _validate_warning_once_per_mode(validate, paths) -> None:
    """Run ``validate()``, which reads every part's stages, and re-emit
    the warnings it raised.

    Each part file sees the same eigen solution, so a non-positive
    eigenvalue would warn once per part. It is re-emitted once per mode
    (the first part's message); every other warning passes through as is.
    """
    from ._mpco_nodal_io import NON_POSITIVE_EIGENVALUE

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        validate()
    seen: set[str] = set()
    for w in caught:
        text = str(w.message)
        if NON_POSITIVE_EIGENVALUE in text:
            key = text
            for p in paths:
                key = key.replace(Path(p).name, "<part>")
            if key in seen:
                continue
            seen.add(key)
        warnings.warn(w.message, stacklevel=3)


def _first_nonempty_time(slabs) -> ndarray:
    for s in slabs:
        if s.time.size:
            return s.time
    return np.array([], dtype=np.float64)


def _node_reduction(readers, paths, stage_id: str, component: str) -> str:
    """The one reduction kind every partition reports for ``component``.

    Partitions that do not record the component (``None``) have no say.
    Partitions that disagree are refused: the stitch would have to guess.
    """
    per_part = [
        (p.name, r.node_partition_reduction(stage_id, component))
        for r, p in zip(readers, paths)
    ]
    kinds = {k for _, k in per_part if k is not None}
    if len(kinds) > 1:
        raise ValueError(
            f"Partitions disagree on PARTITION_REDUCTION for {component!r}: "
            f"{[(n, k) for n, k in per_part if k is not None]}. The part "
            "files are not from one run."
        )
    return kinds.pop() if kinds else PARTITION_REDUCTION_NONE


def _merge_node_slabs(
    slabs: list[NodeSlab], component: str,
    reduction: str = PARTITION_REDUCTION_NONE,
) -> NodeSlab:
    """Union node IDs across partitions, one column per unique ID.

    The columns come back in ascending node-id order (``np.unique``),
    the order a serial file lists its nodes in; never grouped by rank,
    and never in the order of a requested ``node_ids=`` list.

    A node on a partition interface is in several partitions.
    ``reduction`` says how its copies combine (Ladruno schema §7.1):

    - ``"NONE"``: the copies are the same (kinematics); the first
      partition that has the node wins.
    - ``"SUM"``: each rank stored only its own elements' share
      (reactions, unbalanced loads); the copies are added. A node held
      by one partition keeps its value.
    - ``"UNSUPPORTED"``: each copy is a partial that no sum recovers;
      refused.
    """
    if reduction == PARTITION_REDUCTION_UNSUPPORTED:
        raise ValueError(
            f"{component!r} is PARTITION_REDUCTION=UNSUPPORTED: each "
            "partition file holds only its own rank's partial, and no "
            "sum of the partials gives the model value. Read the part "
            "files one at a time, or rerun serially."
        )
    if not slabs:
        return _empty_node(component)
    time = _first_nonempty_time(slabs)
    T = int(time.size)
    pieces = [sl for sl in slabs if sl.node_ids.size]
    if not pieces:
        return NodeSlab(
            component=component,
            values=np.zeros((T, 0), dtype=np.float64),
            node_ids=np.array([], dtype=np.int64),
            time=time,
        )
    all_ids = np.concatenate([sl.node_ids for sl in pieces])
    all_vals = np.concatenate([sl.values for sl in pieces], axis=1)
    # ``return_index`` uses a stable sort: ``first`` is the column of
    # each node's first copy in partition order.
    master_ids, first, inverse = np.unique(
        all_ids, return_index=True, return_inverse=True,
    )
    if reduction == PARTITION_REDUCTION_SUM:
        # Group the copies of each node next to each other, then add
        # each group. Every master ID has at least one copy, so the
        # group starts are strictly increasing.
        order = np.argsort(inverse, kind="stable")
        starts = np.searchsorted(inverse[order], np.arange(master_ids.size))
        values = np.add.reduceat(all_vals[:, order], starts, axis=1)
    else:
        values = all_vals[:, first]
    return NodeSlab(
        component=component, values=np.asarray(values, dtype=np.float64),
        node_ids=master_ids, time=time,
    )


def _refuse_element_in_two_partitions(
    ids_per_part: Sequence[ndarray], sources: Sequence[str], *, what: str,
) -> None:
    """Raise :class:`MPCOElementInTwoBuckets` when an element id comes
    back from two partitions.

    Each element lives on exactly one rank, so the stitch concatenates
    without dedupe; an id in two parts would read twice (#2221). Within
    one part an id repeats legitimately (one row per Gauss point, station
    or fiber), and the part's own reader refuses a repeat inside one
    file. Nodes are not checked here: boundary nodes are shared by
    design, and :func:`_merge_node_slabs` merges them.
    """
    if len(ids_per_part) != len(sources):
        raise ValueError(
            f"{len(ids_per_part)} partition slabs but {len(sources)} "
            f"partition names; the stitch cannot name a part."
        )
    uniq = [np.unique(np.asarray(i, dtype=np.int64)) for i in ids_per_part]
    if sum(1 for u in uniq if u.size) < 2:
        return
    all_ids = np.concatenate(uniq)
    owners = np.repeat(np.arange(len(uniq)), [u.size for u in uniq])
    order = np.argsort(all_ids, kind="stable")
    sorted_ids = all_ids[order]
    repeat = np.flatnonzero(sorted_ids[1:] == sorted_ids[:-1])
    if repeat.size == 0:
        return
    j = int(repeat[0])
    eid = int(sorted_ids[j])
    first = sources[int(owners[order[j]])]
    second = sources[int(owners[order[j + 1]])]
    n_ids = np.unique(sorted_ids[repeat]).size
    more = (
        f" {n_ids - 1} more element id(s) the read returns repeat too."
        if n_ids > 1 else ""
    )
    raise MPCOElementInTwoBuckets(
        f"Partitioned {what}: element {eid} comes back from two partition "
        f"files, {first} and {second}. Each element lives on exactly one "
        f"rank, so the part files are corrupt or not from one run; the "
        f"read refuses rather than return element {eid} twice.{more}"
    )


def _id_order(ids: ndarray) -> Optional[ndarray]:
    """The stable permutation that puts the stitched rows in ascending
    element-id order, or ``None`` when they already are.

    The stitch reads each partition in turn, so its raw concatenation is
    grouped by rank: rank 0's elements, then rank 1's, whatever ids each
    rank holds. A serial (single-file) read returns the file's order,
    which the recorders write ascending by element id within each bucket,
    and the readers never reorder to the order of a requested ``ids=``
    list. Sorting the stitch by element id makes a partitioned read
    return what the serial read of the same model returns (exactly so
    when the token has one bucket, or its buckets hold ascending,
    non-interleaved id ranges, the common case), instead of an order
    that depends on how the partitioner dealt out the elements.

    The sort is stable, so the several rows one element owns (Gauss
    points, stations, fibers, layers) keep their order; each element
    lives on one rank, so its rows stay contiguous.
    """
    ids = np.asarray(ids)
    if ids.size < 2 or bool((ids[1:] >= ids[:-1]).all()):
        return None
    return np.argsort(ids, kind="stable")


def _concat_element_slabs(
    slabs: list[ElementSlab], component: str, sources: Sequence[str],
) -> ElementSlab:
    """Concatenate element slabs along the element axis (disjoint by
    partition: an element in two parts refuses, see
    :func:`_refuse_element_in_two_partitions`)."""
    time = _first_nonempty_time(slabs)
    _refuse_element_in_two_partitions(
        [s.element_ids for s in slabs], sources,
        what=f"element read of {component!r}",
    )
    nonempty = [s for s in slabs if s.element_ids.size]
    if not nonempty:
        return ElementSlab(
            component=component,
            values=np.zeros((time.size, 0, 0), dtype=np.float64),
            element_ids=np.array([], dtype=np.int64),
            time=time,
        )
    values = np.concatenate([s.values for s in nonempty], axis=1)
    element_ids = np.concatenate([s.element_ids for s in nonempty])
    order = _id_order(element_ids)
    if order is not None:
        values, element_ids = values[:, order], element_ids[order]
    return ElementSlab(
        component=component, values=values,
        element_ids=element_ids, time=time,
    )


def _concat_line_station_slabs(
    slabs: list[LineStationSlab], component: str, sources: Sequence[str],
) -> LineStationSlab:
    time = _first_nonempty_time(slabs)
    _refuse_element_in_two_partitions(
        [s.element_index for s in slabs], sources,
        what=f"line-station read of {component!r}",
    )
    nonempty = [s for s in slabs if s.element_index.size]
    if not nonempty:
        return LineStationSlab(
            component=component,
            values=np.zeros((time.size, 0), dtype=np.float64),
            element_index=np.array([], dtype=np.int64),
            station_natural_coord=np.array([], dtype=np.float64),
            time=time,
        )
    # Stitch the per-row beam quaternion when any partition carries one
    # (Ladruno MODEL/LOCAL_AXES); parts without a frame array contribute
    # NaN rows so the result stays row-aligned. None when no part has one
    # (MPCO/native carry no LOCAL_AXES → all None → None).
    quats = None
    if any(s.local_axes_quaternion is not None for s in nonempty):
        parts = []
        for s in nonempty:
            if s.local_axes_quaternion is not None:
                parts.append(np.asarray(s.local_axes_quaternion))
            else:
                parts.append(np.full((s.element_index.size, 4), np.nan))
        quats = np.concatenate(parts, axis=0)
    values = np.concatenate([s.values for s in nonempty], axis=1)
    element_index = np.concatenate([s.element_index for s in nonempty])
    station = np.concatenate([s.station_natural_coord for s in nonempty])
    order = _id_order(element_index)
    if order is not None:
        values, element_index = values[:, order], element_index[order]
        station = station[order]
        if quats is not None:
            quats = quats[order]
    return LineStationSlab(
        component=component,
        values=values,
        element_index=element_index,
        station_natural_coord=station,
        time=time,
        local_axes_quaternion=quats,
    )


def _concat_gauss_slabs(
    slabs: list[GaussSlab],
    component: str,
    sources: Sequence[str],
    *,
    reader: str,
    mixed_error: type[ValueError],
) -> GaussSlab:
    """Concatenate Gauss slabs along the GP axis.

    An element in two parts refuses
    (:func:`_refuse_element_in_two_partitions`). So do parts whose
    natural coordinates differ in width (a 2-D-parent shell part beside a
    3-D-parent solid part): ``mixed_error`` names a part of each width,
    as the single-file read does (#2221). A part whose points have no
    natural coordinates at all (width 0) is padded with NaN to the others'
    width, as before.
    """
    time = _first_nonempty_time(slabs)
    _refuse_element_in_two_partitions(
        [s.element_index for s in slabs], sources,
        what=f"gauss read of {component!r}",
    )
    pairs = [(s, src) for s, src in zip(slabs, sources, strict=True)
             if s.element_index.size]
    nonempty = [s for s, _ in pairs]
    if not nonempty:
        return GaussSlab(
            component=component,
            values=np.zeros((time.size, 0), dtype=np.float64),
            element_index=np.array([], dtype=np.int64),
            natural_coords=np.zeros((0, 3), dtype=np.float64),
            local_axes_quaternion=None,
            time=time,
        )
    refuse_mixed_gauss_dims(
        [(f"{src} (element {int(s.element_index[0])})",
          int(s.natural_coords.shape[1])) for s, src in pairs],
        component=component, reader=reader,
        source=f"the {len(sources)} partition files", error=mixed_error,
    )
    max_dim = max(s.natural_coords.shape[1] for s in nonempty)
    coords = [
        s.natural_coords if s.natural_coords.shape[1] == max_dim
        else np.full((s.natural_coords.shape[0], max_dim), np.nan)
        for s in nonempty
    ]
    values = np.concatenate([s.values for s in nonempty], axis=1)
    element_index = np.concatenate([s.element_index for s in nonempty])
    natural = np.concatenate(coords, axis=0)
    order = _id_order(element_index)
    if order is not None:
        values, element_index = values[:, order], element_index[order]
        natural = natural[order]
    return GaussSlab(
        component=component,
        values=values,
        element_index=element_index,
        natural_coords=natural,
        local_axes_quaternion=None,
        time=time,
    )


def _concat_fiber_slabs(
    slabs: list[FiberSlab], component: str, sources: Sequence[str],
) -> FiberSlab:
    time = _first_nonempty_time(slabs)
    _refuse_element_in_two_partitions(
        [s.element_index for s in slabs], sources,
        what=f"fiber read of {component!r}",
    )
    nonempty = [s for s in slabs if s.element_index.size]
    if not nonempty:
        return FiberSlab(
            component=component,
            values=np.zeros((time.size, 0), dtype=np.float64),
            element_index=np.array([], dtype=np.int64),
            gp_index=np.array([], dtype=np.int64),
            y=np.array([], dtype=np.float64),
            z=np.array([], dtype=np.float64),
            area=np.array([], dtype=np.float64),
            material_tag=np.array([], dtype=np.int64),
            time=time,
        )
    # Station ξ: NaN-fill partitions that carry no stations iff at
    # least one does; all-None stays None (matches the slab contract).
    if any(s.station_natural_coord is not None for s in nonempty):
        station = np.concatenate([
            s.station_natural_coord
            if s.station_natural_coord is not None
            else np.full(s.element_index.size, np.nan, dtype=np.float64)
            for s in nonempty
        ])
    else:
        station = None
    values = np.concatenate([s.values for s in nonempty], axis=1)
    rows = {
        name: np.concatenate([getattr(s, name) for s in nonempty])
        for name in (
            "element_index", "gp_index", "y", "z", "area", "material_tag",
        )
    }
    order = _id_order(rows["element_index"])
    if order is not None:
        values = values[:, order]
        rows = {name: arr[order] for name, arr in rows.items()}
        if station is not None:
            station = station[order]
    return FiberSlab(
        component=component,
        values=values,
        **rows,
        time=time,
        station_natural_coord=station,
    )


def _concat_layer_slabs(
    slabs: list[LayerSlab], component: str, sources: Sequence[str],
) -> LayerSlab:
    time = _first_nonempty_time(slabs)
    _refuse_element_in_two_partitions(
        [s.element_index for s in slabs], sources,
        what=f"layer read of {component!r}",
    )
    nonempty = [s for s in slabs if s.element_index.size]
    if not nonempty:
        return LayerSlab(
            component=component,
            values=np.zeros((time.size, 0), dtype=np.float64),
            element_index=np.array([], dtype=np.int64),
            gp_index=np.array([], dtype=np.int64),
            layer_index=np.array([], dtype=np.int64),
            sub_gp_index=np.array([], dtype=np.int64),
            thickness=np.array([], dtype=np.float64),
            local_axes_quaternion=np.zeros((0, 4), dtype=np.float64),
            time=time,
        )
    values = np.concatenate([s.values for s in nonempty], axis=1)
    rows = {
        name: np.concatenate([getattr(s, name) for s in nonempty], axis=0)
        for name in (
            "element_index", "gp_index", "layer_index", "sub_gp_index",
            "thickness", "local_axes_quaternion",
        )
    }
    order = _id_order(rows["element_index"])
    if order is not None:
        values = values[:, order]
        rows = {name: arr[order] for name, arr in rows.items()}
    return LayerSlab(
        component=component,
        values=values,
        **rows,
        time=time,
    )


def _concat_spring_slabs(
    slabs: list[SpringSlab], component: str, sources: Sequence[str],
) -> SpringSlab:
    time = _first_nonempty_time(slabs)
    _refuse_element_in_two_partitions(
        [s.element_index for s in slabs], sources,
        what=f"spring read of {component!r}",
    )
    nonempty = [s for s in slabs if s.element_index.size]
    if not nonempty:
        return SpringSlab(
            component=component,
            values=np.zeros((time.size, 0), dtype=np.float64),
            element_index=np.array([], dtype=np.int64),
            time=time,
        )
    values = np.concatenate([s.values for s in nonempty], axis=1)
    element_index = np.concatenate([s.element_index for s in nonempty])
    order = _id_order(element_index)
    if order is not None:
        values, element_index = values[:, order], element_index[order]
    return SpringSlab(
        component=component,
        values=values,
        element_index=element_index,
        time=time,
    )


# =====================================================================
# FEM merge
# =====================================================================

def _merge_partition_fems(
    fems: list["Optional[FEMData]"],
) -> "Optional[FEMData]":
    """Merge per-partition FEMData snapshots into one model-wide snapshot.

    Strategy:

    - **Nodes**: union by ID. First partition that owns a node ID
      keeps its coordinates; later duplicates (boundary copies) are
      dropped.
    - **Elements**: per-class concatenation. Different partitions may
      hold disjoint elements of the same class — merge their groups.
    - **Physical groups / labels**: dropped from the merged FEMData.
      Per-partition MPCO regions describe rank-local node sets that
      don't correspond to anything meaningful at the merged level.
    """
    from ...mesh._element_types import ElementGroup
    from ...mesh._group_set import LabelSet, PhysicalGroupSet
    from ...mesh.FEMData import (
        ElementComposite, FEMData, MeshInfo, NodeComposite,
    )

    real = [f for f in fems if f is not None]
    if not real:
        return None
    if len(real) == 1:
        return real[0]

    # Node merge — union by ID, first-occurrence wins on coords.
    seen_ids: dict[int, int] = {}     # node_id → row in merged array
    merged_ids: list[int] = []
    merged_coords: list[ndarray] = []
    for f in real:
        ids = np.asarray(f.nodes.ids, dtype=np.int64)
        coords = np.asarray(f.nodes.coords, dtype=np.float64)
        for i, nid in enumerate(ids):
            int_nid = int(nid)
            if int_nid in seen_ids:
                continue
            seen_ids[int_nid] = len(merged_ids)
            merged_ids.append(int_nid)
            merged_coords.append(coords[i])
    node_ids_arr = np.array(merged_ids, dtype=np.int64)
    coords_arr = (
        np.stack(merged_coords, axis=0)
        if merged_coords
        else np.zeros((0, 3), dtype=np.float64)
    )

    # Element merge — per-class concatenation. ``code`` is the
    # negated class_tag (synthetic) and matches across partitions for
    # the same OpenSees class. ``ElementComposite`` exposes its
    # underlying type-keyed dict via ``_groups`` (no public accessor).
    merged_groups: dict[int, ElementGroup] = {}
    for f in real:
        for code, grp in f.elements._groups.items():
            if code in merged_groups:
                existing = merged_groups[code]
                merged_ids_e = np.concatenate(
                    [existing.ids, grp.ids],
                ).astype(np.int64)
                merged_conn = np.concatenate(
                    [existing.connectivity, grp.connectivity], axis=0,
                ).astype(np.int64)
                # Element type info — npe and dim are immutable; bump
                # the count on a fresh ElementTypeInfo.
                from ...mesh._element_types import make_type_info
                info = make_type_info(
                    code=existing.element_type.code,
                    gmsh_name=existing.element_type.gmsh_name,
                    dim=existing.element_type.dim,
                    order=existing.element_type.order,
                    npe=existing.element_type.npe,
                    count=int(merged_ids_e.size),
                )
                merged_groups[code] = ElementGroup(
                    element_type=info,
                    ids=merged_ids_e,
                    connectivity=merged_conn,
                )
            else:
                merged_groups[code] = grp

    nodes = NodeComposite(
        node_ids=node_ids_arr,
        node_coords=coords_arr,
        physical=PhysicalGroupSet({}),
        labels=LabelSet({}),
    )
    elements = ElementComposite(
        groups=merged_groups,
        physical=PhysicalGroupSet({}),
        labels=LabelSet({}),
    )
    n_elems = sum(int(g.ids.size) for g in merged_groups.values())
    info = MeshInfo(
        n_nodes=int(node_ids_arr.size),
        n_elems=n_elems,
        bandwidth=0,
        types=[g.element_type for g in merged_groups.values()],
    )
    return FEMData(nodes=nodes, elements=elements, info=info)


# =====================================================================
# Internal sentinel + empty helpers
# =====================================================================

class _Sentinel:
    pass


_SENTINEL = _Sentinel()


def _empty_node(component: str) -> NodeSlab:
    return NodeSlab(
        component=component,
        values=np.zeros((0, 0), dtype=np.float64),
        node_ids=np.array([], dtype=np.int64),
        time=np.array([], dtype=np.float64),
    )


__all__ = [
    "MPCOMultiPartitionReader",
    "discover_partition_files",
]
