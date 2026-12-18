"""Reference reader for the bridge's ``model.h5`` archive.

This module ships:

* :class:`SchemaVersionError` / :class:`MalformedH5Error` — explicit
  exception types the viewer team can catch.
* :func:`open` — entry-point that opens a file, performs the strict
  ``major`` schema-version check, and returns an :class:`H5Model`.
* :class:`H5Model` — a thin read-only accessor over the file. The
  viewer team is expected to subclass or wrap this; the per-feature
  methods here cover the minimal contract.

Phase 8 (ADR 0019) — the dict-style accessors (``materials() -> dict``
etc.) have been pruned; every typed accessor formerly named
``*_typed()`` now uses the unsuffixed name.  Callers receive immutable
typed records from :mod:`apeGmsh.opensees._internal.typed_records`.

Schema-version compatibility (ADR 0023):

* Per-zone schema versioning is the authoritative validation rule.
  The bridge zone is validated against
  :func:`schema_version.reader_version(OPENSEES)` and its floor
  (ADR 0113 (#1303)): any file whose ``opensees_schema_version`` falls
  inside ``[X.F.*, X.Y.*]`` is accepted; everything else raises
  :class:`SchemaVersionError`.
* Legacy single-stamp files (only ``/meta/schema_version``, no per-zone
  keys) are accepted via the envelope fallback in
  :func:`schema_version.read_zone_version`.
"""
from __future__ import annotations

import builtins
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import (
    TYPE_CHECKING, Any, Iterator, Mapping, Sequence, cast, get_args,
)

from .caps import SolveStamp
from .._target import TargetMode
from .._internal.schema_version import (
    NEUTRAL,
    OPENSEES,
    SchemaVersion,
    SchemaVersionError,
    read_zone_version,
    reader_version,
    validate_zone_version,
)
from .._internal.typed_records import (
    BeamIntegrationRecord,
    DampingObjectRecord,
    DeclContext,
    MaterialRecord,
    PatternRecord,
    RecorderRecord,
    RegionRecord,
    SectionComplexRecord,
    SectionSimpleRecord,
    TimeSeriesRecord,
    TransformRecord,
)

if TYPE_CHECKING:
    import h5py

    from apeGmsh._kernel.records._compose import ComposeRecord
    from .._internal.build.records import InitialStressRecord
    from .._internal.replay_types import SlotTypes


__all__ = [
    "CommandRecordRO",
    "DeclOpaque",
    "DeclParamsRO",
    "DeclRef",
    "DeclStruct",
    "DeclarationRO",
    "DeclarationTable",
    "EmbeddedRebarRecordRO",
    "EquationConstraintRecordRO",
    "H5Model",
    "MalformedH5Error",
    "PartitionEmittedRecord",
    "ProgramAbsentError",
    "ProgramDeclAbsentError",
    "ProgramRun",
    "SchemaVersionError",
    "TARGET_MODES",
    "emit_index_map",
    "emit_index_of",
    "open",
    "records_program_decl",
]

#: ``/opensees/decls@program_decl`` (A7): ``/opensees/program``'s ``decl``
#: column records every call's proved declaration. A 2.31+ emit writes it.
PROGRAM_DECL_COMPLETE = "complete"
#: The column was never recorded: every file below 2.31.0 (which has no
#: marker and reads as this), and a ``to_h5`` rewrite of one, which is
#: stamped 2.31 but echoes the source's all ``-1`` column.
PROGRAM_DECL_ABSENT = "absent"
PROGRAM_DECL_MARKERS: frozenset[str] = frozenset(
    {PROGRAM_DECL_COMPLETE, PROGRAM_DECL_ABSENT})


@dataclass(frozen=True, slots=True)
class PartitionEmittedRecord:
    """Read-side view of one ``/opensees/partitions/partition_NN`` group.

    Schema 2.10.0 (ADR 0027).  The reader returns these as the value
    of :meth:`H5Model.partitions`; they mirror the bridge's
    :class:`apeGmsh.mesh._kernel.records._partitions.PartitionRecord`
    (the broker / mesh side) but are intentionally a separate type —
    that record is the unpartitioned-time topology snapshot used by
    the broker to assign rank ownership; this record is the emitted
    rank's per-block emit log captured by :class:`H5Emitter`.  The
    two need not stay aligned beyond the ``rank`` field — e.g. the
    emitted block can carry foreign-declared nodes from
    cross-partition MP constraints that don't appear on the broker's
    side (ADR 0027 §"Decision" INV-2).

    Attributes
    ----------
    rank
        OpenSeesMP rank id this block scopes.  Matches the value
        passed to :meth:`H5Emitter.partition_open`.
    element_ids
        Tuple of OpenSees element tags owned by this rank, in
        emission order.
    node_ids
        Tuple of OpenSees node tags declared on this rank's block,
        deduped within the block.  Includes any foreign-declared
        nodes from replicated MP constraints.
    boundary_node_ids
        Tuple of node tags shared with at least one other rank
        (per-rank set intersected against the union of every other
        rank's node set).  Empty when the model carries only one
        partition.
    """

    rank: int
    element_ids: tuple[int, ...]
    node_ids: tuple[int, ...]
    boundary_node_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ProgramRun:
    """One row of ``/opensees/program`` (ADR 0114 R2, schema 2.23.0).

    The calls ``first`` .. ``first + count - 1`` (1-based emit indices)
    are ``method`` calls that wrote rows ``row`` .. ``row + count - 1``
    of ``store`` in ``stage`` (``-1``: global). ``store`` is ``""`` and
    ``row`` ``-1`` for calls the archive does not carry (``ledger``
    verbs). ``row`` is the record's ordinal among the records ``method``
    wrote to ``store`` in that stage, in emit order; a partition-
    replicated call repeats its first capture's row. ``decl`` is the
    ``/opensees/decls`` row of the declaration that made the calls, when
    the emit proved it (A7, opensees 2.31.0), else ``-1``. Only an archive
    whose joins are recorded (:func:`records_program_decl`) gives ``-1``
    the meaning "no declaration"; elsewhere (every file below 2.31.0, and
    a ``to_h5`` rewrite of one) it means "not recorded".
    :meth:`H5Model.program_declarations` is the join that knows the
    difference.
    """

    first: int
    count: int
    method: str
    store: str
    row: int
    stage: int
    decl: int


@dataclass(frozen=True, slots=True)
class EmbeddedRebarRecordRO:
    """One ``/opensees/constraints/embeddedRebar`` row (K2b, schema 2.29.0).

    A ``g.reinforce`` ``LadrunoEmbeddedRebar`` tie as the build wrote it:
    ``ele_tag`` its planned element tag, ``args`` the positional arguments
    after the tag (each keeping its Python type), ``name`` the
    ``mp_constraint_comment`` label (``""`` when none). A replay writes
    ``element LadrunoEmbeddedRebar ele_tag *args`` from these alone.
    """

    ele_tag: int
    args: tuple[int | float | str, ...]
    name: str


@dataclass(frozen=True, slots=True)
class EquationConstraintRecordRO:
    """One ``/opensees/constraints/equationConstraint`` row (opensees 2.35.0).

    One ``equationConstraint`` line the global pass wrote, in its OpenSees
    sum-to-zero form ``ccoef * u[cdof](cnode) + sum rcoef * u[rdof](rnode)
    = 0``: an ``enforce="equation"`` tie's line per tied DOF, or an
    ``apeSees.equation_constraint`` row. ``retained`` holds the ``(rnode,
    rdof, rcoef)`` triples in call order; ``name`` is the
    ``mp_constraint_comment`` label the line carried (a tie's first line),
    ``""`` when none. The H5 writer buffers the same record.
    """

    cnode: int
    cdof: int
    ccoef: float
    retained: tuple[tuple[int, int, float], ...]
    name: str = ""


@dataclass(frozen=True, slots=True)
class CommandRecordRO:
    """One ``/opensees/commands`` row (ADR 0114 R3a, schema 2.23.0).

    A call with no typed store: ``method`` is the Protocol method
    (``rayleigh``, ``eigen``, ``modal_damping``, ``profiler`` or
    ``command``), ``token`` the OpenSees verb of a ``command`` row,
    ``stage`` ``-1`` for a global call. ``args`` keep their Python type;
    ``names[i]`` is ``""`` for a positional argument and the keyword
    otherwise. ``emit_index`` is the call's 1-based emit index, derived
    from ``/opensees/program``.
    """

    method: str
    token: str
    stage: int
    args: tuple[int | float | str, ...]
    names: tuple[str, ...]
    emit_index: int

    @property
    def positional(self) -> tuple[int | float | str, ...]:
        """The arguments passed by position, in order."""
        return tuple(a for a, n in zip(self.args, self.names) if not n)

    @property
    def keywords(self) -> dict[str, int | float | str]:
        """The arguments passed by keyword."""
        return {n: a for a, n in zip(self.args, self.names) if n}


@dataclass(frozen=True, slots=True)
class DeclarationRO:
    """One ``/opensees/decls`` row (ADR 0114 R5, K1-6, opensees 2.25.0).

    ``key`` is the declaration path (``opensees/<family>/<name|#k>``),
    the path of its ``/provenance`` record; ``name`` is the user's
    ``name=``, ``""`` when unnamed; ``synth`` marks an object apeGmsh
    synthesised inside a user verb.
    """

    key: str
    family: str
    name: str
    synth: bool


@dataclass(frozen=True, slots=True)
class DeclRef:
    """A parameter that references another declaration (K1-7): ``key`` is
    its ``/opensees/decls`` key, resolved by
    :meth:`DeclarationTable.by_key`."""

    key: str


@dataclass(frozen=True, slots=True)
class DeclStruct:
    """A value dataclass held by a parameter (a ``Fiber`` patch, a
    ``ShellLayer``): its class name and its own fields by name."""

    type: str
    fields: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class DeclOpaque:
    """An object a parameter holds that the archive records by class
    name only (an orientation, a ``SectionProperties``): its lowering
    lives in the hashed stores."""

    type: str


@dataclass(frozen=True, slots=True)
class DeclParamsRO:
    """One ``/opensees/decl_params`` row (ADR 0114 A6/Q4, K1-7, opensees
    2.26.0): a declaration's parameters by field name.

    ``type`` is the primitive class. ``params`` maps each dataclass field
    to its value: a scalar, ``None``, a tuple (nested kept), a mapping, a
    :class:`DeclRef`, a :class:`DeclStruct` or a :class:`DeclOpaque`.
    ``params_names`` names the argv slots of the declaration's store row,
    one per slot, when the archive found the argv equal to the fields,
    else ``None`` (the slots are unnamed). ``transf_ref``,
    ``integration_ref`` and ``section_ref`` are the declaration keys of
    every ``GeomTransf`` / ``BeamIntegration`` / ``Section`` the row's
    fields reference, in dataclass field order and depth-first within a
    field (a ``HingeRadau`` lists ``section_i``, ``section_j``,
    ``section_interior``), ``()`` when there is none. ``params_json`` is
    the row's stored text, which a rewrite echoes verbatim.
    """

    type: str
    params: Mapping[str, Any]
    params_names: tuple[str, ...] | None
    transf_ref: tuple[str, ...]
    integration_ref: tuple[str, ...]
    section_ref: tuple[str, ...]
    params_json: str


@dataclass(frozen=True, slots=True)
class DeclarationTable:
    """``/opensees/decls``: the declarations and their joins (K1-6).

    ``decls`` holds one :class:`DeclarationRO` per declaration. ``tags``
    holds the ``(kind, first, count, decl)`` runs of the tagged ones: the
    tags ``first .. first + count - 1`` of allocator kind ``kind`` are
    declaration ``decl``'s (a fan-out element or transform shares its
    spec's). ``rows`` maps a tagless store path below ``/opensees``
    (``bcs/fix``, ``bcs/mass``, ``recorders``,
    ``stages/stage_NNN/bcs/fix`` ...) to one declaration index per row.
    ``params`` maps a declaration index to its :class:`DeclParamsRO`
    entries (``/opensees/decl_params``, K1-7): one per owner of the key,
    in call order, so a ``region`` name declared by several calls or a
    repeated ``initial_stress`` name lists every call; every other key
    has exactly one. Empty for a file below 2.26.0 or one no bridge emit
    wrote. ``program_decl`` is the group's ``@program_decl`` marker:
    ``"complete"`` when ``/opensees/program``'s ``decl`` column records
    every call's proved declaration (a 2.31+ emit), ``"absent"`` when it
    was never recorded (every file below 2.31.0, and a ``to_h5`` rewrite
    of one); see :func:`records_program_decl`.
    """

    decls: tuple[DeclarationRO, ...]
    tags: tuple[tuple[str, int, int, int], ...]
    rows: Mapping[str, tuple[int, ...]]
    # A factory, not an instance: Python 3.11 refuses an unhashable
    # dataclass default (a mappingproxy is one); 3.12 accepts it.
    params: Mapping[int, tuple[DeclParamsRO, ...]] = field(
        default_factory=lambda: MappingProxyType({}))
    program_decl: str = PROGRAM_DECL_ABSENT

    def params_for(self, key: str) -> tuple[DeclParamsRO, ...]:
        """The parameter entries of the declaration keyed ``key``, one
        per owner in call order; a key the table lacks, or one without a
        ``decl_params`` row (a file without the group), raises
        :class:`KeyError`."""
        for i, d in enumerate(self.decls):
            if d.key == key:
                if i not in self.params:
                    raise KeyError(
                        f"/opensees/decl_params has no row for {key!r}.")
                return self.params[i]
        raise KeyError(f"/opensees/decls has no declaration {key!r}.")

    def by_key(self, key: str) -> DeclarationRO:
        """The declaration whose key is ``key``; an unknown key raises."""
        for d in self.decls:
            if d.key == key:
                return d
        raise KeyError(f"/opensees/decls has no declaration {key!r}.")

    def for_tag(self, kind: str, tag: int) -> DeclarationRO:
        """The declaration of tag ``tag`` of allocator kind ``kind``.

        Raises :class:`KeyError` when no run covers it, so a caller never
        reads a declaration the archive does not record.
        """
        for k, first, count, decl in self.tags:
            if k == kind and first <= int(tag) < first + count:
                return self.decls[decl]
        raise KeyError(f"/opensees/decls has no declaration for {kind} {tag}.")

    def for_row(self, store: str, row: int) -> DeclarationRO:
        """The declaration of row ``row`` of tagless store ``store``.

        Raises :class:`KeyError` for a store the table does not cover and
        :class:`IndexError` for a row past its end.
        """
        if store not in self.rows:
            raise KeyError(
                f"/opensees/decls/rows has no store {store!r}; it covers "
                f"{sorted(self.rows)}."
            )
        return self.decls[self.rows[store][row]]


def _decode_decl_value(value: Any, keys: "set[str]", where: str) -> Any:
    """Decode one ``decl_params`` JSON value: a ``{"$decl": key}`` object
    to :class:`DeclRef` (its key must be a declaration), ``{"$struct",
    "fields"}`` to :class:`DeclStruct`, ``{"$opaque"}`` to
    :class:`DeclOpaque`, a list to a tuple, any other object to a
    read-only mapping; an object with an unknown ``$`` tag raises."""
    if isinstance(value, list):
        return tuple(
            _decode_decl_value(v, keys, f"{where}[{i}]")
            for i, v in enumerate(value))
    if not isinstance(value, dict):
        return value
    tags = {k for k in value if k.startswith("$")}
    if not tags:
        return MappingProxyType({
            k: _decode_decl_value(v, keys, f"{where}[{k!r}]")
            for k, v in value.items()})
    if set(value) == {"$decl"}:
        key = value["$decl"]
        if not isinstance(key, str) or key not in keys:
            raise MalformedH5Error(
                f"/opensees/decl_params: {where} references {key!r}, which "
                "/opensees/decls does not declare.")
        return DeclRef(key=key)
    if set(value) == {"$struct", "fields"} and isinstance(value["fields"], dict):
        return DeclStruct(
            type=str(value["$struct"]),
            fields=MappingProxyType({
                k: _decode_decl_value(v, keys, f"{where}.{k}")
                for k, v in value["fields"].items()}))
    if set(value) == {"$opaque"}:
        return DeclOpaque(type=str(value["$opaque"]))
    raise MalformedH5Error(
        f"/opensees/decl_params: {where} carries the unknown tag(s) "
        f"{sorted(tags)}; the reader knows $decl, $struct and $opaque.")


def _read_decl_params(
    g: Any, keys: "Sequence[str]",
) -> dict[int, tuple[DeclParamsRO, ...]]:
    """Read ``/opensees/decl_params`` (K1-7, opensees 2.26.0) into
    ``decl row -> (DeclParamsRO, ...)``, one entry per owner of the key in
    row (call) order. Columns that differ in length, a ``decl`` out of
    range, ``params`` that is not a JSON object, a reference or ``*_ref``
    to a key the declarations lack, or a ``params_names`` that is not a
    JSON list of str raise :class:`MalformedH5Error`."""
    import json

    import numpy as np

    def strings(name: str) -> list[str]:
        return [str(_decode_bytes(v)) for v in g[name][()]]

    decl = [int(v) for v in np.asarray(g["decl"][()])]
    columns = {
        name: strings(name) for name in ("type", "params", "params_names")}
    n = len(decl)
    if any(len(c) != n for c in columns.values()):
        raise MalformedH5Error(
            "/opensees/decl_params: decl, type, params and params_names "
            "differ in length.")
    known = set(keys)
    # Each ``*_ref`` is an index run: row i's keys are
    # ``key[first[i] : first[i] + count[i]]``, in field order.
    ref_runs: dict[str, list[tuple[str, ...]]] = {}
    for col in ("transf_ref", "integration_ref", "section_ref"):
        run = g[col]
        first = [int(v) for v in np.asarray(run["first"][()])]
        count = [int(v) for v in np.asarray(run["count"][()])]
        run_keys = [str(_decode_bytes(v)) for v in run["key"][()]]
        if len(first) != n or len(count) != n:
            raise MalformedH5Error(
                f"/opensees/decl_params/{col}: first and count have "
                f"{len(first)} and {len(count)} entries; there are {n} rows.")
        rows_refs: list[tuple[str, ...]] = []
        for i in range(n):
            a, c = first[i], count[i]
            if a < 0 or c < 0 or a + c > len(run_keys):
                raise MalformedH5Error(
                    f"/opensees/decl_params/{col} row {i} runs "
                    f"{a}..{a + c} past its {len(run_keys)} keys.")
            refs = tuple(run_keys[a:a + c])
            for ref in refs:
                if ref not in known:
                    raise MalformedH5Error(
                        f"/opensees/decl_params/{col} row {i} is {ref!r}, "
                        "which /opensees/decls does not declare.")
            rows_refs.append(refs)
        ref_runs[col] = rows_refs
    out: dict[int, list[DeclParamsRO]] = {}
    for i in range(n):
        row = decl[i]
        if not 0 <= row < len(keys):
            raise MalformedH5Error(
                f"/opensees/decl_params row {i} points at declaration "
                f"{row}; there are {len(keys)}.")
        where = f"{keys[row]!r}"
        try:
            raw = json.loads(columns["params"][i])
        except ValueError as exc:
            raise MalformedH5Error(
                f"/opensees/decl_params: params of {where} is not JSON: "
                f"{exc}.") from None
        if not isinstance(raw, dict):
            raise MalformedH5Error(
                f"/opensees/decl_params: params of {where} is not an "
                "object of field name -> value.")
        params = MappingProxyType({
            str(k): _decode_decl_value(v, known, f"{where}.{k}")
            for k, v in raw.items()})
        names_text = columns["params_names"][i]
        names: tuple[str, ...] | None = None
        if names_text:
            try:
                names_raw = json.loads(names_text)
            except ValueError:
                names_raw = None
            if (not isinstance(names_raw, list)
                    or not all(isinstance(s, str) for s in names_raw)):
                raise MalformedH5Error(
                    f"/opensees/decl_params: params_names of {where} is "
                    "not a JSON list of str.")
            names = tuple(names_raw)
        out.setdefault(row, []).append(DeclParamsRO(
            type=columns["type"][i], params=params, params_names=names,
            transf_ref=ref_runs["transf_ref"][i],
            integration_ref=ref_runs["integration_ref"][i],
            section_ref=ref_runs["section_ref"][i],
            params_json=columns["params"][i]))
    return {row: tuple(entries) for row, entries in out.items()}


#: The ``/opensees`` solve-stamp attributes (ADR 0114 D6, opensees
#: 2.24.0), written together: any subset is a malformed stamp.
_SOLVE_STAMP_ATTRS: tuple[str, ...] = (
    "will_solve", "solve_mode", "solve_refusals", "solve_refusals_flat",
    "requires",
)


#: The values ``/opensees@target_mode`` may hold (opensees 2.36.0):
#: ``OpenSeesTarget.mode``. The writer stores only ``"fork"`` / ``"stock"``;
#: an absent attribute reads as ``"auto"``.
TARGET_MODES: frozenset[str] = frozenset(get_args(TargetMode))


class ProgramAbsentError(RuntimeError):
    """The archive has no ``/opensees/program``, so it holds no emit order.

    A file written below opensees 2.23.0 has none, and neither does one
    rewritten from such a file (``OpenSeesModel.to_h5`` does not invent an
    order the source never recorded).
    """


class ProgramDeclAbsentError(LookupError):
    """The archive does not record its program's declaration joins.

    Raised by a decl-join query (:meth:`H5Model.program_declarations`) on a
    file whose ``/opensees/decls@program_decl`` is ``"absent"`` (every file
    below opensees 2.31.0, and a ``to_h5`` rewrite of one) or that has no
    ``/opensees/decls``: its ``decl`` column says nothing about a call, so
    it is never presented as "undeclared". The rest of the file reads.
    """


def emit_index_of(
    runs: "Sequence[ProgramRun]",
    method: str, row: int, *, stage: int = -1,
) -> int:
    """The 1-based emit index of the call that wrote ``row`` of
    ``method``'s store in ``stage`` (ADR 0114 Q2).

    The first run that covers the row is the record's own capture; a
    later one is a partition replica. Raises :class:`ProgramAbsentError`
    when there is no program at all, and :class:`LookupError` when no run
    covers the row, so a caller never reads an order the file lacks.
    """
    if not runs:
        raise ProgramAbsentError(
            "this archive predates /opensees/program (opensees 2.23.0), or "
            "was rewritten from a file that does, so it records no emit "
            f"order; emit_index({method!r}, {row}, stage={stage}) has no "
            "answer."
        )
    for run in runs:
        if (run.method == method and run.stage == stage and run.row >= 0
                and run.row <= row < run.row + run.count):
            return run.first + (row - run.row)
    raise LookupError(
        f"/opensees/program has no {method!r} call writing row {row} "
        f"in stage {stage}."
    )


def emit_index_map(
    runs: "Sequence[ProgramRun]", method: str, *, stage: int = -1,
) -> dict[int, int]:
    """``{row: emit index}`` for every row of ``method``'s store in
    ``stage`` that a run covers, built in one pass over ``runs``.

    Agrees with :func:`emit_index_of` on every row it holds: the first
    run that covers a row wins. A caller joining many rows looks each up
    here and hands a missing one to :func:`emit_index_of`, which raises
    the error that row's own lookup raises; calling
    :func:`emit_index_of` once per row scans every run each time.
    """
    out: dict[int, int] = {}
    for run in runs:
        if run.method != method or run.stage != stage or run.row < 0:
            continue
        for k in range(run.count):
            out.setdefault(run.row + k, run.first + k)
    return out


class MalformedH5Error(ValueError):
    """Raised when a file is missing the mandatory ``/meta`` group or
    when a required group is structurally invalid (e.g. a compound
    dataset is missing one of its declared fields)."""


class BridgeOnlyArchiveError(MalformedH5Error):
    """Raised by :meth:`OpenSeesModel.from_h5` on a bridge-only archive.

    The file carries a ``/meta`` group but no neutral zone (no ``nodes``
    group), for example an archive written from a ``FEMStub``-built
    ``apeSees``.  Replay needs the mesh, so such a file cannot be
    rehydrated (#1797).  Not a :class:`KeyError`: the raw h5py
    ``KeyError`` it replaces was never a documented contract.
    """


def open(path: str, *, meta_path: str = "meta") -> H5Model:
    """Open ``path`` and version-check it.

    Parameters
    ----------
    path
        File system path to a bridge ``model.h5`` (standalone) or a
        composed ``results.h5`` carrying ``/opensees/`` at root.
    meta_path
        HDF5 path to the bridge meta group inside the file.  Default
        ``"meta"`` reads ``/meta`` at root (the standalone shape).
        For ADR 0020 composed results files, pass ``"model/meta"`` so
        the schema check validates the bridge-stamped meta under
        ``/model/`` instead of the results envelope ``/meta`` at
        root.  Cleanup follow-up to the Phase 4 ``/opensees_archive/``
        removal.

    Returns
    -------
    H5Model
        Owns the underlying h5py handle; closes on
        :meth:`H5Model.close` or context-manager exit.

    Raises
    ------
    SchemaVersionError
        If the file's opensees-zone version falls outside the
        reader's floor-to-current range (ADR 0113 (#1303)).  Includes
        legacy single-stamp files whose envelope ``schema_version``
        resolves to an unsupported version via the envelope-fallback rule.
    MalformedH5Error
        If the meta group at ``meta_path`` is missing entirely, the
        ``schema_version`` attr is empty, or the version string is not
        semver-shaped.
    """
    import h5py
    f = h5py.File(path, "r")
    try:
        meta_key = meta_path.lstrip("/")
        # Auto-detect the composed results.h5 layout (ADR 0020): the
        # caller used the standalone default, but the root ``/meta`` is
        # only a lineage stub (no ``schema_version``) while ``/model/meta``
        # carries the bridge-stamped meta — so read the bridge zone from
        # ``/model``.  Mirrors ``OpenSeesModel.from_h5``'s
        # ``_resolve_fem_root_for_read`` (#441).  Probe children with
        # ``in`` (never ``Group.get``) per the h5py optional-child hazard.
        if meta_key == "meta":
            root_meta_ok = (
                "meta" in f
                and "schema_version" in f["meta"].attrs
                and bool(str(f["meta"].attrs["schema_version"]))
            )
            if (
                not root_meta_ok
                and "model" in f
                and "meta" in f["model"]
                and "schema_version" in f["model"]["meta"].attrs
            ):
                meta_key = "model/meta"
        if meta_key not in f:
            raise MalformedH5Error(
                f"{path}: missing /{meta_key} group; not a bridge model.h5"
            )
        meta_attrs = f[meta_key].attrs
        # Empty / missing envelope still surfaces as MalformedH5Error
        # (existing test contract); semver-malformed value too.
        if "schema_version" not in meta_attrs or not str(
            meta_attrs["schema_version"]
        ):
            raise MalformedH5Error(
                f"{path}: /{meta_key}/schema_version attribute is empty"
            )
        try:
            file_version = read_zone_version(meta_attrs, OPENSEES)
        except ValueError as exc:
            raise MalformedH5Error(
                f"{path}: /{meta_key} schema-version attr is not "
                f"semver-shaped: {exc}"
            ) from exc
        if file_version is None:
            raise MalformedH5Error(
                f"{path}: /{meta_key} carries no opensees zone version"
            )
        # ADR 0113 (#1303) floor check — refuses below-floor / too-new /
        # wrong-major with text naming the supported range.
        #
        # Exception (broker-only neutral files): when the file
        # carries an explicit ``neutral_schema_version`` (the
        # broker-emit marker stamped by ``FEMData.to_h5``) AND no
        # ``/opensees/`` zone is present, treat it as a neutral-only
        # file: every ``/opensees/`` accessor returns an empty list,
        # and the opensees-zone version check is skipped.  Without
        # this carve-out, neutral-only broker output gets refused as
        # "opensees version too old" whenever the neutral and opensees
        # reader minors drift apart — but those files are perfectly
        # valid for the neutral reader path.
        #
        # The tolerance is intentionally narrow: foreign / hand-rolled
        # files that carry only the envelope ``schema_version`` (no
        # ``neutral_schema_version``, no ``/opensees/`` group) still
        # go through the normal version check, so a 2.5.0 stub gets
        # rejected as before.
        opensees_group_key = "opensees"
        has_opensees_zone = opensees_group_key in f
        has_neutral_key = "neutral_schema_version" in meta_attrs
        skip_opensees_window = (
            not has_opensees_zone and has_neutral_key
        )
        if not skip_opensees_window:
            try:
                validate_zone_version(
                    file_version, reader_version(OPENSEES), zone=OPENSEES,
                )
            except SchemaVersionError as exc:
                raise SchemaVersionError(f"{path}: {exc}") from None
        return H5Model(f, path=path, meta_path=meta_key)
    except Exception:
        f.close()
        raise


class H5Model:
    """Read-only accessor over a bridge model.h5 file.

    Construct via :func:`open`. Iterate or use the typed accessors:

    >>> import apeGmsh.opensees.emitter.h5_reader as reader
    >>> m = reader.open("model.h5")
    >>> m.schema_version
    '2.0.0'
    >>> m.meta()["ndm"]
    3
    >>> m.materials()                          # doctest: +SKIP
    [MaterialRecord(type_token='Steel02', tag=1, params=(...)), ...]
    """

    def __init__(
        self, f: h5py.File, *, path: str, meta_path: str = "meta",
    ) -> None:
        self._f: h5py.File = f
        self._path: str = path
        # Normalise to an h5py key (no leading slash) so ``self._f[key]``
        # works whether the caller passed ``/meta`` or ``meta``.  The
        # default ``meta`` keeps the standalone-file case byte-identical.
        self._meta_path: str = meta_path.lstrip("/")
        # Neutral-zone base group.  A standalone ``model.h5`` keeps the
        # neutral zone (nodes / elements / physical_groups / labels /
        # loads / masses / constraints / compose provenance) at root.  A
        # composed ``results.h5`` (ADR 0020; ``meta_path`` like
        # ``"model/meta"``) puts it under that parent group instead, while
        # ``/opensees`` orientation + ``/stages`` results stay at root.
        # For the standalone case ``self._neutral is self._f`` so every
        # existing read is byte-identical.
        _neutral_root = (
            self._meta_path.rsplit("/", 1)[0] if "/" in self._meta_path else ""
        )
        self._neutral = (
            self._f[_neutral_root]
            if _neutral_root and _neutral_root in self._f
            else self._f
        )
        # K R1b-S2: built on first use by :meth:`slot_types`.
        self._slot_types: "SlotTypes | None" = None

    # -- Lifecycle -------------------------------------------------------

    def close(self) -> None:
        """Close the underlying HDF5 handle."""
        self._f.close()

    def __enter__(self) -> H5Model:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def handle(self) -> h5py.File:
        """Raw h5py file handle — for advanced use beyond this API."""
        return self._f

    @property
    def path(self) -> Path:
        """The on-disk source the reader was opened against.

        ADR 0026 (H5ModelReader Protocol) requires this property so
        adapters can expose their file backing for callers that need
        a path (subprocess argv, error messages, debugging).  Returns
        a :class:`pathlib.Path` regardless of how the source was
        passed to :func:`open` — the stored ``self._path`` is the
        original ``str``.
        """
        return Path(self._path)

    # -- Capability probes (ADR 0026) -----------------------------------

    def has_opensees_orientation(self) -> bool:
        """``True`` iff the file carries the orientation sidecar.

        Both ``/opensees/transforms`` and ``/opensees/element_meta``
        must be present.  This is the gate
        :func:`apeGmsh.viewers.data._h5_probe.has_opensees_orientation`
        applies — the standalone function exists for path-only
        callers; this method is the equivalent on an already-open
        reader (cheaper: no second ``h5py.File`` open).

        Producer-agnostic: both the bridge writer (``apeSees(fem).h5()``)
        and :class:`apeGmsh.opensees.ModelData` write the same
        byte-equivalent zone (ADR 0018 INV-16), so the probe needs
        no provenance check — it asks the file directly.

        Existence of *both* groups is the contract; the join in
        :meth:`element_local_axes_vecxz` requires both.  A file with
        the zones but only ``-1`` sentinel rows still returns
        ``True`` here and degrades gracefully inside the join
        (ADR 0018 INV-11 — "write+degrade on nothing-injected").
        """
        return (
            "opensees/transforms" in self._f
            and "opensees/element_meta" in self._f
        )

    def has_neutral_zone(self) -> bool:
        """``True`` iff the file carries the rich neutral zone.

        The probe re-uses the ``neutral_schema_version`` marker that
        :func:`open` already inspects at construction time
        (``h5_reader.py:157``) to recognise broker-emit files.  An
        apeGmsh-written ``model.h5`` always returns ``True``.  Foreign
        formats whose adapters synthesise a neutral view from the
        bridge zone return ``True`` once the synthesis is complete;
        bridge-only adapters return ``False`` (the viewer degrades
        to fem-only rendering, mirroring the MPCO asymmetry).
        """
        meta_attrs = _attrs_as_dict(self._f[self._meta_path])
        return "neutral_schema_version" in meta_attrs

    # -- Required reads --------------------------------------------------

    @property
    def schema_version(self) -> str:
        version: str = str(self._f[self._meta_path].attrs["schema_version"])
        return version

    def meta(self) -> dict[str, Any]:
        """Return the bridge meta group's attributes as a plain dict.

        Reads from the ``meta_path`` supplied to :func:`open` (default
        ``/meta``).  For composed results files
        (``meta_path="/model/meta"``) this is the bridge meta under
        ``/model/``, not the results envelope at root.
        """
        return _attrs_as_dict(self._f[self._meta_path])

    # -- Optional reads --------------------------------------------------

    def material(self, family: str, name: str) -> dict[str, Any]:
        """Return one material's attrs.

        Raises :class:`KeyError` if missing.
        """
        return _attrs_as_dict(self._f[f"opensees/materials/{family}/{name}"])

    def transform_arrays(self, name: str) -> dict[str, Any]:
        """Return ``{per_element_vecxz?, per_element_emitted_tag?,
        jnt_offset?}`` for one ``/opensees/transforms/{name}`` group.

        Companion to :meth:`transforms` (which exposes only attrs).
        Raises ``KeyError`` if the transform group is missing.  The H5
        emitter writes one group per ``geomTransf`` call (documented
        schema deviation), so both datasets are single-row — one for an
        explicit-``vecxz`` transform, one per distinct vecxz for an
        orientation-driven fan-out.
        """
        sub = self._f[f"opensees/transforms/{name}"]
        out: dict[str, Any] = {}
        if "per_element_vecxz" in sub:
            out["per_element_vecxz"] = sub["per_element_vecxz"][:]
        if "per_element_emitted_tag" in sub:
            out["per_element_emitted_tag"] = sub["per_element_emitted_tag"][:]
        if "jnt_offset" in sub:  # opensees 2.37.0
            out["jnt_offset"] = sub["jnt_offset"][:]
        return out

    def elements(self) -> dict[str, dict[str, Any]]:
        return self._group_attrs_map("elements")

    def analysis(self) -> dict[str, Any] | None:
        a = (self._f["opensees/analysis"] if "opensees/analysis" in self._f else None)
        if a is None:
            return None
        return _attrs_as_dict(a)

    def element_meta(self) -> dict[str, dict[str, Any]]:
        """Return ``{type_token: attrs}`` for ``/opensees/element_meta``.

        Phase 8.5 added this OpenSees-specific element-metadata zone
        (positional args, cross-references) alongside the broker's
        neutral ``/elements/{gmsh_alias}`` group.  Companion to
        :meth:`element_meta_arrays` for the actual datasets.
        """
        return self._group_attrs_map("opensees/element_meta")

    def element_meta_arrays(self, type_token: str) -> dict[str, Any]:
        """Return ``{ids, fem_eids?, partition_ids?, args?, args_str?}``
        for one element-meta group.

        Raises ``KeyError`` if the type group is missing.

        ``fem_eids`` is the Phase 8.6 mapping that pairs each
        OpenSees tag with the FEM element id it was fanned out from.
        Sentinel value ``-1`` (matches
        :data:`apeGmsh.opensees._internal.tag_resolution.MISSING_FEM_ELEMENT_ID`)
        marks records emitted outside a bridge fan-out.

        ``partition_ids`` is the schema 2.10.0 (ADR 0027) column
        carrying the rank each element was emitted under.  Sentinel
        ``-1`` marks records emitted outside a ``partition_open`` /
        ``partition_close`` bracket.  Optional — pre-2.10.0 archives
        will not carry it.
        """
        sub = self._f[f"opensees/element_meta/{type_token}"]
        out: dict[str, Any] = {"ids": sub["ids"][:]}
        if "fem_eids" in sub:
            out["fem_eids"] = sub["fem_eids"][:]
        if "partition_ids" in sub:
            out["partition_ids"] = sub["partition_ids"][:]
        if "args" in sub:
            out["args"] = sub["args"][:]
        if "args_str" in sub:
            out["args_str"] = sub["args_str"][:]
        return out

    def nodes_ndf(self) -> "dict[int, int] | None":
        """Return ``{node_tag: effective_ndf}`` from ``/opensees/nodes_ndf``
        (schema 2.14.0, ADR 0048/0049 PR-2), or ``None`` when the archive
        carries no such group.

        The *effective* ndf is what the deck emitted per node (the
        ``fem.nodes.ndf_for`` override else the ``ops.model`` envelope) — the
        one bridge-owned per-node ndf store. ``None`` (not an empty dict) marks
        a pre-2.13.0 or bridge-only archive, so callers fall back to the
        neutral-zone path. Uses ``name in group`` (H5Lexists) per the
        optional-child hazard, never ``Group.get``.
        """
        if "opensees" not in self._f or "nodes_ndf" not in self._f["opensees"]:
            return None
        grp = self._f["opensees/nodes_ndf"]
        tags = grp["tags"][:]
        ndf = grp["ndf"][:]
        return {int(t): int(n) for t, n in zip(tags, ndf)}

    def element_local_axes_vecxz(self) -> dict[int, Any]:
        """Return ``{fem_element_id: vecxz}`` for every beam-column element.

        Joins three zones the archive keeps separate:

        * ``/opensees/transforms/*`` — each group carries the geomTransf
          ``tag`` (``per_element_emitted_tag``) and its ``vecxz``
          reference vector (``per_element_vecxz``).
        * ``/opensees/element_meta/{type_token}`` — each element's
          positional ``args`` tail (one slot is the geomTransf tag) and
          ``fem_eids`` mapping the row back to the broker FEM element id.
        * The OpenSees element vocabulary
          (:mod:`apeGmsh.opensees._element_capabilities`) — tells us
          *which* ``args`` slot holds the transf tag, per element type.

        Keyed by FEM element id so a viewer (which speaks the broker's
        ``/elements/{gmsh_alias}`` ids) can look up the orientation of
        any line element without knowing OpenSees tags.

        Returns an empty dict when the file carries no transforms or no
        element-meta (mesh-only / pre-bridge archives) — never raises
        for a well-formed but enrichment-light file.
        """
        import numpy as np

        transforms_grp = (self._f["opensees/transforms"] if "opensees/transforms" in self._f else None)
        meta_grp = (self._f["opensees/element_meta"] if "opensees/element_meta" in self._f else None)
        if transforms_grp is None or meta_grp is None:
            return {}

        # emitted geomTransf tag -> vecxz (3,)
        tag_to_vecxz: dict[int, Any] = {}
        for tname in transforms_grp:
            arr = self.transform_arrays(tname)
            vec = arr.get("per_element_vecxz")
            tags = arr.get("per_element_emitted_tag")
            if vec is None or tags is None:
                continue
            vec = np.asarray(vec, dtype=np.float64).reshape(-1, 3)
            tags = np.asarray(tags).reshape(-1)
            for row in range(min(len(tags), len(vec))):
                tag_to_vecxz[int(tags[row])] = vec[row].copy()
        if not tag_to_vecxz:
            return {}

        # The transf slot differs between the 2-D and 3-D vocabularies,
        # and before neutral 2.34.0 ``/meta/ndm`` is the mesh dimension
        # (a 3-D frame with a shell slab stamped 2), so resolve the
        # ops.model ndm through the shim (#1291, #1358, #1368).
        # A bridge-only file carries no /nodes, and its stamp needs none;
        # the salvage of an older stamp does, so the loader refuses.
        def _coords() -> Any:
            if "nodes" not in self._neutral:
                raise MalformedH5Error(
                    "/meta/ndm predates neutral 2.34.0 and the file has no "
                    "/nodes; salvaging the ndm needs the model's node "
                    "coordinates (#1368)."
                )
            return self._neutral["nodes/coords"]

        ndm = read_spatial_ndm(self.meta(), self._f, coords=_coords)

        # h5_reader lives in opensees.emitter, so it may consult the
        # element vocabulary directly (the viewer cannot — that's why
        # this join lives here; see ADR 0014 / viewer-integration.md).
        from apeGmsh.opensees._element_capabilities import _ELEM_REGISTRY

        out: dict[int, Any] = {}
        for type_token in meta_grp:
            idx = _transf_arg_tail_index(type_token, ndm, _ELEM_REGISTRY)
            if idx is None:
                continue
            try:
                arrays = self.element_meta_arrays(type_token)
            except KeyError:
                continue
            args = arrays.get("args")
            fem_eids = arrays.get("fem_eids")
            if args is None or fem_eids is None:
                continue
            args = np.asarray(args, dtype=np.float64)
            fem_eids = np.asarray(fem_eids).reshape(-1)
            if args.ndim != 2 or idx >= args.shape[1]:
                continue
            for row in range(min(args.shape[0], len(fem_eids))):
                fem_eid = int(fem_eids[row])
                if fem_eid < 0:        # -1: emitted outside a bridge fan-out
                    continue
                raw = args[row, idx]
                if not np.isfinite(raw):
                    continue
                vec = tag_to_vecxz.get(int(round(float(raw))))
                if vec is not None:
                    out[fem_eid] = vec
        return out

    # -- Typed accessors (ADR 0019) -------------------------------------
    #
    # These return the public dataclasses from
    # ``apeGmsh.opensees._internal.typed_records``.  Phase 8 (ADR 0019)
    # made the typed accessors the sole read surface; the legacy
    # dict-style accessors were pruned.
    #
    # Every method probes optional children with ``in`` (H5Lexists),
    # NOT ``Group.get()`` — per ADR 0018 INV-15 / the
    # ``project_h5py_optional_child_get_hazard`` PR #261 pattern.

    def materials(self) -> list[MaterialRecord]:
        """Return every ``/opensees/materials/{family}/{name}`` group as
        a flat list of :class:`MaterialRecord`.

        Both uniaxial and nD families are flattened into one list; the
        ``family`` axis is recoverable from the OpenSees domain (the
        bridge would re-issue the right call on
        :meth:`emitter.uniaxialMaterial` vs
        :meth:`emitter.nDMaterial`).  :meth:`materials_by_family`
        preserves the partition when the caller needs it.
        """
        out: list[MaterialRecord] = []
        if "opensees" not in self._f:
            return out
        ops = self._f["opensees"]
        if "materials" not in ops:
            return out
        materials = ops["materials"]
        for family in materials:
            fam_group = materials[family]
            for name in fam_group:
                out.append(self._material_record(fam_group[name], family))
        return out

    def materials_by_family(
        self,
    ) -> dict[str, list[MaterialRecord]]:
        """Like :meth:`materials` but returns
        ``{"uniaxial": [...], "nd": [...]}``.

        Empty families are omitted (a file with only uniaxial materials
        produces ``{"uniaxial": [...]}``, not ``{"uniaxial": [...],
        "nd": []}``).
        """
        out: dict[str, list[MaterialRecord]] = {}
        if "opensees" not in self._f:
            return out
        ops = self._f["opensees"]
        if "materials" not in ops:
            return out
        materials = ops["materials"]
        for family in materials:
            fam_group = materials[family]
            recs = [self._material_record(fam_group[name], family)
                    for name in fam_group]
            if recs:
                out[family] = recs
        return out

    def names(self) -> list[tuple[str, str, int]]:
        """Return the bridge-side ``(name, kind, tag)`` aliases from
        ``/opensees/names`` (empty when none were registered).

        This is the read-protocol channel through which the viewers
        (ADR 0026 — they consume only ``h5_reader``) resolve a
        primitive's human name back to its ``(kind, tag)`` for labelling.
        """
        out: list[tuple[str, str, int]] = []
        if "opensees" not in self._f:
            return out
        ops = self._f["opensees"]
        if "names" not in ops:
            return out
        g = ops["names"]
        for nm, kd, tg in zip(g["name"][()], g["kind"][()], g["tag"][()]):
            out.append((str(_decode_bytes(nm)), str(_decode_bytes(kd)), int(tg)))
        return out

    def sections(
        self,
    ) -> list[SectionSimpleRecord | SectionComplexRecord]:
        """Return every ``/opensees/sections/{name}`` group as a typed
        record.

        Complex sections (with ``patches`` / ``fibers`` / ``layers``
        sub-datasets) become :class:`SectionComplexRecord`; simple
        ones become :class:`SectionSimpleRecord`.  The discriminator
        is the presence of any of the three sub-datasets.
        """
        out: list[SectionSimpleRecord | SectionComplexRecord] = []
        if "opensees" not in self._f:
            return out
        ops = self._f["opensees"]
        if "sections" not in ops:
            return out
        sections = ops["sections"]
        for name in sections:
            g = sections[name]
            out.append(self._section_record(g))
        return out

    def transforms(self) -> list[TransformRecord]:
        """Return every ``/opensees/transforms/{name}`` group as a typed
        record.

        Schema deviation (see :class:`TransformRecord` docstring):
        one record per ``geomTransf`` call, not per spec.  The
        ``vec`` field carries the single emitted ``vecxz`` (first row
        of ``per_element_vecxz``).
        """
        out: list[TransformRecord] = []
        if "opensees" not in self._f:
            return out
        ops = self._f["opensees"]
        if "transforms" not in ops:
            return out
        for name in ops["transforms"]:
            out.append(self._transform_record(ops["transforms"][name]))
        return out

    def beam_integration(self) -> list[BeamIntegrationRecord]:
        """Return every ``/opensees/beam_integration/{name}`` group."""
        out: list[BeamIntegrationRecord] = []
        if "opensees" not in self._f:
            return out
        ops = self._f["opensees"]
        if "beam_integration" not in ops:
            return out
        for name in ops["beam_integration"]:
            g = ops["beam_integration"][name]
            attrs = _attrs_as_dict(g)
            params = self._read_param_array(g, "params", kind="beamIntegration")
            out.append(BeamIntegrationRecord(
                type_token=str(attrs.get("type", "")),
                tag=int(attrs.get("tag", 0)),
                args=tuple(params),
            ))
        return out

    def time_series(self) -> list[TimeSeriesRecord]:
        """Return every ``/opensees/time_series/{name}`` group."""
        out: list[TimeSeriesRecord] = []
        if "opensees" not in self._f:
            return out
        ops = self._f["opensees"]
        if "time_series" not in ops:
            return out
        for name in ops["time_series"]:
            g = ops["time_series"][name]
            attrs = _attrs_as_dict(g)
            params = self._read_param_array(g, "params", kind="timeSeries")
            out.append(TimeSeriesRecord(
                type_token=str(attrs.get("type", "")),
                tag=int(attrs.get("tag", 0)),
                args=tuple(params),
            ))
        return out

    def dampings(self) -> list[DampingObjectRecord]:
        """Return every ``/opensees/dampings/{name}`` group (ADR 0053 D3b)."""
        out: list[DampingObjectRecord] = []
        if "opensees" not in self._f:
            return out
        ops = self._f["opensees"]
        if "dampings" not in ops:
            return out
        for name in ops["dampings"]:
            g = ops["dampings"][name]
            attrs = _attrs_as_dict(g)
            params = self._read_param_array(g, "params", kind="damping")
            out.append(DampingObjectRecord(
                type_token=str(attrs.get("type", "")),
                tag=int(attrs.get("tag", 0)),
                args=tuple(params),
            ))
        return out

    def regions(self) -> list[RegionRecord]:
        """Return every top-level ``/opensees/regions/region_NNN`` group.

        The flat (non-stage) regions, in write order: the region-scoped
        ``rayleigh`` / damping attaches (``-ele ... -rayleigh ...``,
        ``-ele ... -damp $tag``), the recorder fan-out regions and the named
        ones. Each row is the resolved OpenSees call (``tag`` plus the flag
        tail in ``params``), so it replays without its K1-6 declaration.
        Stage-bound regions are on :meth:`stages`. An absent group yields
        an empty list; a row missing ``tag`` or ``params`` raises
        :class:`MalformedH5Error`.
        """
        out: list[RegionRecord] = []
        if "opensees" not in self._f or "regions" not in self._f["opensees"]:
            return out
        grp = self._f["opensees"]["regions"]
        # ``region_{idx:03d}``: the numeric index is the write order, and
        # a plain sort scrambles it past 999 (``region_1000`` < ``region_999``).
        for name in sorted(grp, key=_recorder_group_order):
            g = grp[name]
            attrs = _attrs_as_dict(g)
            if "tag" not in attrs or ("params" not in attrs
                                      and "params" not in g):
                raise MalformedH5Error(
                    f"/opensees/regions/{name}: missing tag or params; the "
                    "writer always stamps both."
                )
            out.append(RegionRecord(
                tag=int(attrs["tag"]),
                args=_rayleigh_tail_as_floats(
                    self._read_param_array(g, "params"),
                    where=f"/opensees/regions/{name}",
                ),
            ))
        return out

    def initial_stress(self) -> "list[InitialStressRecord]":
        """Return every ``/opensees/initial_stress/stress_NNN`` group.

        ADR 0055 Phase 1 — the global ``ops.initial_stress(...)`` records,
        reconstructed into declarative :class:`InitialStressRecord`s (the
        same value class the bridge buffers, so replay re-runs the existing
        emit helpers).  Empty when the archive carries no such group (a
        vanilla file, or a pre-2.16.0 archive).  Uses ``name in group``
        (H5Lexists) per the optional-child hazard, never ``Group.get``.
        """
        if "opensees" not in self._f:
            return []
        ops = self._f["opensees"]
        if "initial_stress" not in ops:
            return []
        return self._initial_stress_from_group(ops["initial_stress"])

    def initial_stress_param_tags(self) -> "tuple[tuple[int, int, int], ...]":
        """The stored ramp tags of every :meth:`initial_stress` record, in
        the same order (schema 2.27.0, K1-8): ``(xx, yy, zz)`` each.

        Empty when the archive carries no global initial stress, or when
        it predates :data:`PARAM_TAGS_FROM` (its replay re-mints them).
        """
        if "opensees" not in self._f:
            return ()
        ops = self._f["opensees"]
        if "initial_stress" not in ops:
            return ()
        return _initial_stress_param_tags(
            ops["initial_stress"], "/opensees/initial_stress")

    def opensees_zone_version(self) -> SchemaVersion:
        """The file's opensees-zone schema version (per-zone stamp, else
        the envelope fallback :func:`open` validated)."""
        version = read_zone_version(
            _attrs_as_dict(self._f[self._meta_path]), OPENSEES)
        if version is None:
            raise MalformedH5Error(
                f"/{self._meta_path} carries no opensees zone version")
        return version

    @staticmethod
    def _initial_stress_from_group(grp: Any) -> "list[InitialStressRecord]":
        """Reconstruct ``stress_NNN`` children of ``grp`` (shared by the
        global zone and each ``stage_NNN/initial_stress`` sub-group —
        same declarative field set, ADR 0055)."""
        from .._internal.build.records import InitialStressRecord

        out: "list[InitialStressRecord]" = []
        # Zero-padded ``stress_NNN`` names sort in registration order.
        for name in sorted(grp):
            g = grp[name]
            attrs = _attrs_as_dict(g)
            if "elements" in g:
                elements: "tuple[int, ...] | None" = tuple(
                    int(e) for e in g["elements"][:]
                )
                pg: "str | None" = None
            else:
                elements = None
                pg = str(attrs.get("pg", ""))
            out.append(InitialStressRecord(
                name=str(attrs.get("name", "")),
                pg=pg,
                elements=elements,
                sigma_xx=float(attrs.get("sigma_xx", 0.0)),
                sigma_yy=float(attrs.get("sigma_yy", 0.0)),
                sigma_zz=float(attrs.get("sigma_zz", 0.0)),
                ramp_steps=int(attrs.get("ramp_steps", 0)),
                lambda_install=float(attrs.get("lambda_install", 1.0)),
            ))
        return out

    def stages(self) -> "list[Any]":
        """Return every ``/opensees/stages/stage_NNN`` group as a
        :class:`~apeGmsh.opensees._internal.typed_records.StageRecordRO`.

        ADR 0055 Phase 2 — the staged-archival read side.  Walks the
        zero-padded ``stage_NNN`` groups in name order (== registration
        order == replay order) and reconstructs the captured resolved
        emit stream plus the declarative complement.  Empty when the
        archive carries no stages (vanilla, or pre-2.18.0).

        Raises
        ------
        MalformedH5Error
            On a structurally inconsistent stages zone — ``n_stages``
            attr disagreeing with the group count, a stage missing its
            ``analyze_steps``, or an ``emit_index`` sequence whose
            length disagrees with its sibling dataset.  A corrupt or
            partially-written archive must never load as a different
            staged program.
        """
        from .._internal.typed_records import (
            FixRecord,
            MassRecord,
            RegionRecord,
            StageRecordRO,
        )

        out: "list[Any]" = []
        if "opensees" not in self._f:
            return out
        ops = self._f["opensees"]
        if "stages" not in ops:
            return out
        stages = ops["stages"]
        names = sorted(stages)
        n_attr = int(_attrs_as_dict(stages).get("n_stages", -1))
        if n_attr != len(names):
            raise MalformedH5Error(
                f"/opensees/stages: n_stages={n_attr} but "
                f"{len(names)} stage groups present — corrupt or "
                "partially-written archive."
            )
        if not names:
            # The writer early-returns before creating the group when
            # no stage exists, so an EMPTY stages group is malformed —
            # tolerating it would silently route a staged archive
            # through the flat replay (staged program amputated).
            raise MalformedH5Error(
                "/opensees/stages: group present but carries no "
                "stage_NNN children — corrupt or hand-stripped archive."
            )
        for idx, gname in enumerate(names):
            if gname != f"stage_{idx:03d}":
                raise MalformedH5Error(
                    f"/opensees/stages: expected contiguous zero-padded "
                    f"stage_{idx:03d}, found {gname!r}."
                )
            g = stages[gname]
            attrs = _attrs_as_dict(g)
            if "name" not in attrs:
                raise MalformedH5Error(
                    f"/opensees/stages/{gname}: missing name attr — "
                    "malformed stage group."
                )
            if "analyze_steps" not in attrs:
                raise MalformedH5Error(
                    f"/opensees/stages/{gname}: missing analyze_steps — "
                    "malformed stage bracket."
                )

            # -- BCs (preserve the global-ndf padded width) ------------
            fixes: "list[FixRecord]" = []
            masses: "list[MassRecord]" = []
            if "bcs" in g:
                bcs = g["bcs"]
                if "fix" in bcs:
                    for row in bcs["fix"][:]:
                        fixes.append(FixRecord(
                            tag=int(_decode_bytes(row["target"])),
                            dofs=tuple(int(d) for d in row["dofs"]),
                        ))
                if "mass" in bcs:
                    for row in bcs["mass"][:]:
                        masses.append(MassRecord(
                            tag=int(_decode_bytes(row["target"])),
                            values=tuple(float(v) for v in row["values"]),
                        ))

            # -- Regions (resolved echo + emit_index provenance) -------
            regions: "list[RegionRecord]" = []
            region_seq: "list[int]" = []
            if "regions" in g:
                rgrp = g["regions"]
                for rname in sorted(rgrp):
                    rg = rgrp[rname]
                    rattrs = _attrs_as_dict(rg)
                    if "tag" not in rattrs or "emit_index" not in rattrs:
                        raise MalformedH5Error(
                            f"/opensees/stages/{gname}/regions/{rname}: "
                            "missing tag or emit_index — corrupt stage "
                            "region (the writer always stamps both)."
                        )
                    regions.append(RegionRecord(
                        tag=int(rattrs["tag"]),
                        args=_rayleigh_tail_as_floats(
                            self._read_param_array(rg, "params"),
                            where=f"/opensees/stages/{gname}/regions/{rname}",
                        ),
                    ))
                    region_seq.append(int(rattrs["emit_index"]))

            # -- MP constraints ----------------------------------------
            equal_dofs, rigid_links, rigid_diaphragms, embedded_nodes = (
                _read_mp_rows(g["constraints"]) if "constraints" in g
                else ([], [], [], []))
            # Opensees 2.40.0: a stage-claimed equation tie's lines, each
            # with its per-stage emit_index (both or neither; the group
            # below 2.40.0, which no writer made, is refused by name).
            equation_constraints: "tuple[EquationConstraintRecordRO, ...]" = ()
            equation_constraint_seq: "tuple[int, ...]" = ()
            cons_g = g["constraints"] if "constraints" in g else {}
            has_eq = "equationConstraint" in cons_g
            has_eq_seq = "equationConstraint_emit_index" in cons_g
            if has_eq or has_eq_seq:
                where = f"/opensees/stages/{gname}/constraints/equationConstraint"
                version = self.opensees_zone_version()
                if not archives_stage_equation_constraints(version):
                    raise MalformedH5Error(
                        f"{where} is in an opensees {version} file; the "
                        "writer stores a stage's equationConstraint lines "
                        "from opensees "
                        f"{'.'.join(map(str, STAGE_EQUATION_CONSTRAINT_FROM))}"
                        " on.")
                if not (has_eq and has_eq_seq):
                    raise MalformedH5Error(
                        f"{where}: the rows and equationConstraint_emit_index "
                        "come together; the file holds only one of them.")
                equation_constraints = _read_equation_constraint_rows(
                    cons_g["equationConstraint"], where)
                import h5py
                import numpy as np

                seq_ds = cons_g["equationConstraint_emit_index"]
                if not (isinstance(seq_ds, h5py.Dataset)
                        and seq_ds.ndim == 1
                        and np.issubdtype(seq_ds.dtype, np.integer)):
                    raise MalformedH5Error(
                        f"{where}_emit_index is not a 1-D integer dataset; "
                        "the writer stores one int64 entry per row.")
                equation_constraint_seq = tuple(int(v) for v in seq_ds[()])
                if len(equation_constraint_seq) != len(equation_constraints):
                    raise MalformedH5Error(
                        f"{where}: {len(equation_constraint_seq)} "
                        "equationConstraint_emit_index entries for "
                        f"{len(equation_constraints)} rows.")

            # -- MP emit_index seqs (ADR 0055 P2.3; absent pre-P2.3 →
            # empty → replay falls back to the fixed kind order) -------
            def _mp_seq(name: str) -> "tuple[int, ...]":
                if "constraints" in g and name in g["constraints"]:
                    return tuple(int(v) for v in g["constraints"][name][:])
                return ()
            equal_dof_seq = _mp_seq("equalDOF_emit_index")
            rigid_link_seq = _mp_seq("rigidLink_emit_index")
            rigid_diaphragm_seq = _mp_seq("rigidDiaphragm_emit_index")
            embedded_node_seq = _mp_seq("embeddedNode_emit_index")

            # -- Patterns (ordered by emit_index) + recorders -----------
            pattern_pairs: "list[tuple[int, PatternRecord]]" = []
            if "patterns" in g:
                pgrp = g["patterns"]
                for pname in pgrp:
                    pg_ = pgrp[pname]
                    p_attrs = _attrs_as_dict(pg_)
                    if "emit_index" not in p_attrs:
                        # The writer always stamps it; a missing stamp
                        # would silently reorder the staged program
                        # (and the echo would re-write emit_index=0,
                        # laundering the corruption permanently).
                        raise MalformedH5Error(
                            f"/opensees/stages/{gname}/patterns/{pname}: "
                            "missing emit_index — corrupt stage pattern."
                        )
                    seq = int(p_attrs["emit_index"])
                    pattern_pairs.append((seq, self._pattern_record(pg_)))
                pattern_pairs.sort(key=lambda t: t[0])
            recorders_ro: "list[Any]" = []
            if "recorders" in g:
                rgrp2 = g["recorders"]
                for rname in sorted(rgrp2, key=_recorder_group_order):
                    recorders_ro.append(self._recorder_record(rgrp2[rname]))

            # -- Rayleigh + removals -----------------------------------
            rayleighs: "list[tuple[float, float, float, float]]" = []
            rayleigh_seq: "list[int]" = []
            if "rayleigh" in g:
                for row in g["rayleigh"][:]:
                    rayleighs.append((
                        float(row[0]), float(row[1]),
                        float(row[2]), float(row[3]),
                    ))
                if "rayleigh_emit_index" in g:
                    rayleigh_seq = [
                        int(v) for v in g["rayleigh_emit_index"][:]
                    ]
                if len(rayleigh_seq) != len(rayleighs):
                    raise MalformedH5Error(
                        f"/opensees/stages/{gname}: rayleigh_emit_index "
                        "length disagrees with the rayleigh dataset."
                    )
            remove_sps: "list[tuple[int, int]]" = []
            if "remove_sp" in g:
                for row in g["remove_sp"][:]:
                    remove_sps.append((int(row[0]), int(row[1])))
            remove_elements: "list[int]" = []
            if "remove_element" in g:
                remove_elements = [int(t) for t in g["remove_element"][:]]
            update_material_stages: "list[tuple[int, int]]" = []
            if "update_material_stage" in g:
                for row in g["update_material_stage"][:]:
                    update_material_stages.append((int(row[0]), int(row[1])))

            # -- Per-stage chain attrs ---------------------------------
            chain_attrs: "dict[str, Any]" = {}
            if "analysis" in g:
                import numpy as np

                for key, value in g["analysis"].attrs.items():
                    decoded = _decode_bytes(value)
                    if isinstance(decoded, np.ndarray):
                        decoded = tuple(decoded.tolist())
                    chain_attrs[str(key)] = decoded

            # -- Declarative complement --------------------------------
            activated_pgs: "tuple[str, ...]" = ()
            if "activated_pgs" in g:
                activated_pgs = tuple(
                    str(_decode_bytes(v)) for v in g["activated_pgs"][:]
                )
            initial_stress = (
                self._initial_stress_from_group(g["initial_stress"])
                if "initial_stress" in g else []
            )
            initial_stress_tags = (
                _initial_stress_param_tags(
                    g["initial_stress"],
                    f"/opensees/stages/{gname}/initial_stress")
                if "initial_stress" in g else ()
            )
            absorb: "list[tuple[str | None, tuple[int, ...] | None]]" = []
            absorb_tags: "tuple[tuple[tuple[int, int], ...], ...]" = ()
            if "activate_absorbing" in g:
                agrp = g["activate_absorbing"]
                absorb_tags = _param_rows(
                    [(a, agrp[a]) for a in sorted(agrp)],
                    f"/opensees/stages/{gname}/activate_absorbing")
                for aname in sorted(agrp):
                    ag = agrp[aname]
                    if "elements" in ag:
                        absorb.append((
                            None,
                            tuple(int(e) for e in ag["elements"][:]),
                        ))
                    elif "pg" in _attrs_as_dict(ag):
                        absorb.append((
                            str(_attrs_as_dict(ag)["pg"]), None,
                        ))
                    else:
                        raise MalformedH5Error(
                            f"/opensees/stages/{gname}/"
                            f"activate_absorbing/{aname}: neither pg "
                            "attr nor elements dataset — corrupt "
                            "absorbing-flip record."
                        )
            # K1-8 (schema 2.27.0): the two formerly refused verbs.
            updates, update_tags = self._update_parameters_from_stage(
                g, gname)
            zero_velocities = self._zero_velocities_from_stage(g)

            # -- Tri-state attrs (presence-encoded) --------------------
            set_creep_attr = attrs.get("set_creep_on")
            out.append(StageRecordRO(
                name=str(attrs.get("name", "")),
                analyze_steps=int(attrs["analyze_steps"]),
                analyze_dt=(
                    float(attrs["analyze_dt"])
                    if "analyze_dt" in attrs else None
                ),
                set_time=(
                    float(attrs["set_time"])
                    if "set_time" in attrs else None
                ),
                set_creep_on=(
                    bool(int(set_creep_attr))
                    if set_creep_attr is not None else None
                ),
                pre_analyze_reset=bool(
                    int(attrs.get("pre_analyze_reset", 0))
                ),
                domain_changed=bool(int(attrs.get("domain_change", 0))),
                activated_pgs=activated_pgs,
                owned_node_ids=tuple(
                    int(t) for t in g["owned_node_ids"][:]
                ) if "owned_node_ids" in g else (),
                owned_element_ids=tuple(
                    int(t) for t in g["owned_element_ids"][:]
                ) if "owned_element_ids" in g else (),
                fixes=tuple(fixes),
                masses=tuple(masses),
                regions=tuple(regions),
                region_seq=tuple(region_seq),
                equal_dofs=tuple(equal_dofs),
                rigid_links=tuple(rigid_links),
                rigid_diaphragms=tuple(rigid_diaphragms),
                embedded_nodes=tuple(embedded_nodes),
                equal_dof_seq=equal_dof_seq,
                rigid_link_seq=rigid_link_seq,
                rigid_diaphragm_seq=rigid_diaphragm_seq,
                embedded_node_seq=embedded_node_seq,
                equation_constraints=equation_constraints,
                equation_constraint_seq=equation_constraint_seq,
                patterns=tuple(p for _, p in pattern_pairs),
                pattern_seq=tuple(s for s, _ in pattern_pairs),
                recorders=tuple(recorders_ro),
                rayleighs=tuple(rayleighs),
                rayleigh_seq=tuple(rayleigh_seq),
                remove_sps=tuple(remove_sps),
                remove_elements=tuple(remove_elements),
                update_material_stages=tuple(update_material_stages),
                chain_attrs=chain_attrs,
                initial_stress=tuple(initial_stress),
                activate_absorbing=tuple(absorb),
                update_parameters=updates,
                zero_velocities=zero_velocities,
                initial_stress_param_tags=initial_stress_tags,
                absorbing_param_tags=absorb_tags,
                update_parameter_param_tags=update_tags,
            ))
        return out

    @staticmethod
    def _update_parameters_from_stage(
        g: Any, gname: str,
    ) -> "tuple[tuple[Any, ...], tuple[tuple[tuple[int, int], ...], ...]]":
        """A stage's ``update_parameter/update_NNN`` records and their
        ``param_tags`` rows (schema 2.27.0, K1-8); empty below it."""
        from .._internal.build.records import UpdateParameterRecord

        if "update_parameter" not in g:
            return (), ()
        ugrp = g["update_parameter"]
        where = f"/opensees/stages/{gname}/update_parameter"
        names = sorted(ugrp)
        records: "list[Any]" = []
        for uname in names:
            ug = ugrp[uname]
            attrs = _attrs_as_dict(ug)
            if "name" not in attrs or "value" not in attrs:
                raise MalformedH5Error(
                    f"{where}/{uname}: no name / value attr — corrupt "
                    "s.update_parameter record.")
            if "elements" in ug:
                elements: "tuple[int, ...] | None" = tuple(
                    int(e) for e in ug["elements"][:])
                pg: "str | None" = None
            elif "pg" in attrs:
                elements, pg = None, str(attrs["pg"])
            else:
                raise MalformedH5Error(
                    f"{where}/{uname}: neither pg attr nor elements "
                    "dataset — corrupt s.update_parameter record.")
            records.append(UpdateParameterRecord(
                name=str(attrs["name"]),
                value=float(attrs["value"]),
                pg=pg,
                elements=elements,
                mat_tag=(int(attrs["mat_tag"]) if "mat_tag" in attrs
                         else None),
            ))
        tags = _param_rows([(u, ugrp[u]) for u in names], where)
        if len(tags) != len(records):
            raise MalformedH5Error(
                f"{where}: an s.update_parameter record carries no "
                "param_tags; the 2.27.0 writer stores them on every one.")
        return tuple(records), tags

    @staticmethod
    def _zero_velocities_from_stage(g: Any) -> "tuple[Any, ...]":
        """A stage's ``zero_velocities/zero_NNN`` records (schema 2.27.0,
        K1-8): a ``nodes`` dataset, or none for the whole domain."""
        from .._internal.build.records import ZeroVelocityRecord

        if "zero_velocities" not in g:
            return ()
        zgrp = g["zero_velocities"]
        return tuple(
            ZeroVelocityRecord(nodes=(
                tuple(int(n) for n in zgrp[z]["nodes"][:])
                if "nodes" in zgrp[z] else None))
            for z in sorted(zgrp))

    def patterns(self) -> list[PatternRecord]:
        """Return every ``/opensees/patterns/{name}`` group.

        ``loads`` / ``sps`` / ``ele_loads`` sub-lists are populated
        from the corresponding compound datasets; the connectivity
        between a pattern's stored args and the time-series it
        references is preserved by the ``args`` tuple (the
        ``series_ref`` attr the schema also writes is consumed only
        by validators).
        """
        out: list[PatternRecord] = []
        if "opensees" not in self._f:
            return out
        ops = self._f["opensees"]
        if "patterns" not in ops:
            return out
        for name in ops["patterns"]:
            out.append(self._pattern_record(ops["patterns"][name]))
        return out

    def declarations(self) -> DeclarationTable | None:
        """Return ``/opensees/decls`` (ADR 0114 R5, K1-6, opensees 2.25.0).

        ``None`` when the file carries no ``decls`` group: every file below
        2.25.0, and one no bridge emit wrote (a replay rewrite, a
        declarative ``ModelData`` file). A group whose columns disagree in
        length, whose ``tags`` or ``rows`` point past the declarations, or
        whose ``rows`` column does not match its store's row count raises
        :class:`MalformedH5Error`.
        """
        import numpy as np

        if "opensees" not in self._f or "decls" not in self._f["opensees"]:
            return None
        ops = self._f["opensees"]
        g = ops["decls"]

        def strings(grp: Any, name: str) -> list[str]:
            return [str(_decode_bytes(v)) for v in grp[name][()]]

        keys = strings(g, "key")
        families = strings(g, "family")
        names = strings(g, "name")
        synth = [int(v) for v in np.asarray(g["synth"][()])]
        n = len(keys)
        if not len(families) == len(names) == len(synth) == n:
            raise MalformedH5Error(
                "/opensees/decls: key, family, name and synth differ in "
                f"length ({n}, {len(families)}, {len(names)}, {len(synth)})."
            )
        decls = tuple(
            DeclarationRO(key=k, family=fm, name=nm, synth=bool(s))
            for k, fm, nm, s in zip(keys, families, names, synth)
        )

        def in_range(where: str, values: "Sequence[int]") -> None:
            bad = [v for v in values if not 0 <= v < n]
            if bad:
                raise MalformedH5Error(
                    f"/opensees/decls/{where} points at declaration "
                    f"{bad[0]}; there are {n}."
                )

        t = g["tags"]
        kinds = strings(t, "kind")
        cols = [[int(v) for v in np.asarray(t[c][()])]
                for c in ("first", "count", "decl")]
        if any(len(c) != len(kinds) for c in cols):
            raise MalformedH5Error(
                "/opensees/decls/tags: kind, first, count and decl differ "
                "in length."
            )
        in_range("tags/decl", cols[2])
        tags = tuple(zip(kinds, cols[0], cols[1], cols[2]))

        rows: dict[str, tuple[int, ...]] = {}

        def visit(path: str, obj: Any) -> None:
            import h5py

            if not isinstance(obj, h5py.Dataset):
                return
            column = tuple(int(v) for v in np.asarray(obj[()]))
            in_range(f"rows/{path}", column)
            # A dataset store (``bcs/fix``) has one row per entry, a group
            # store (``recorders``) one child per record, and the columnar
            # ``commands`` group one entry of ``method`` per row.
            if path not in ops:
                expected = 0
            elif isinstance(ops[path], h5py.Group) and "method" in ops[path]:
                expected = len(ops[path]["method"])
            else:
                expected = len(ops[path])
            if len(column) != expected:
                raise MalformedH5Error(
                    f"/opensees/decls/rows/{path} has {len(column)} entries; "
                    f"/opensees/{path} has {expected} records."
                )
            rows[path] = column

        g["rows"].visititems(visit)
        params = (
            _read_decl_params(ops["decl_params"], keys)
            if "decl_params" in ops else {}
        )
        marker = str(_decode_bytes(
            g.attrs.get("program_decl", PROGRAM_DECL_ABSENT)))
        if marker not in PROGRAM_DECL_MARKERS:
            raise MalformedH5Error(
                f"/opensees/decls@program_decl is {marker!r}; expected one "
                f"of {sorted(PROGRAM_DECL_MARKERS)}.")
        return DeclarationTable(
            decls=decls, tags=tags, rows=MappingProxyType(rows),
            params=MappingProxyType(params), program_decl=marker)

    def program(self) -> tuple[ProgramRun, ...]:
        """Return ``/opensees/program`` as :class:`ProgramRun` values.

        Empty for a file below opensees 2.23.0, which has no program.
        The runs must tile ``[1, @emit_count]`` in order; a file whose
        runs do not raises :class:`MalformedH5Error`.
        """
        if "opensees" not in self._f or "program" not in self._f["opensees"]:
            return ()
        ds = self._f["opensees"]["program"]
        fields = ("first", "count", "method", "store", "row", "stage", "decl")
        names = tuple(ds.dtype.names or ())
        if names != fields:
            raise MalformedH5Error(
                f"/opensees/program has fields {names}; expected {fields}."
            )
        methods = [str(_decode_bytes(m)) for m in ds.attrs["methods"]]
        stores = [str(_decode_bytes(m)) for m in ds.attrs["stores"]]
        emit_count = int(ds.attrs["emit_count"])
        ops = self._f["opensees"]
        # A7: a run's decl is -1 or a /opensees/decls row.
        n_decls = len(ops["decls"]["key"]) if "decls" in ops else 0
        runs: list[ProgramRun] = []
        expected = 1
        for rec in ds[()]:
            first, count, m, st, row, stage, decl = (int(v) for v in rec)
            if (first != expected or count < 1 or not 0 <= m < len(methods)
                    or not -1 <= st < len(stores)):
                raise MalformedH5Error(
                    f"/opensees/program run {len(runs)} "
                    f"(first={first}, count={count}, method={m}, store={st}) "
                    "does not continue the emit order."
                )
            if decl != -1 and not 0 <= decl < n_decls:
                raise MalformedH5Error(
                    f"/opensees/program run {len(runs)} names declaration "
                    f"{decl}; /opensees/decls holds {n_decls}."
                )
            expected = first + count
            runs.append(ProgramRun(
                first=first, count=count, method=methods[m],
                store=stores[st] if st >= 0 else "", row=row, stage=stage,
                decl=decl,
            ))
        if expected != emit_count + 1:
            raise MalformedH5Error(
                f"/opensees/program runs end at {expected - 1}; "
                f"@emit_count is {emit_count}."
            )
        return tuple(runs)

    def program_declarations(
        self,
    ) -> "tuple[tuple[ProgramRun, DeclarationRO | None], ...]":
        """Each ``/opensees/program`` run with the declaration that made
        its calls, ``None`` for a ``-1`` run (no declaration proved at
        emit; ``h5-schema.md`` lists the cases), A7, opensees 2.31.0.

        Fails closed: an archive that does not record the joins
        (:func:`records_program_decl` is False) raises
        :class:`ProgramDeclAbsentError` rather than present its ``-1``
        column as "undeclared". :meth:`program` still reads it.
        """
        table = self.declarations()
        if not records_program_decl(table):
            raise ProgramDeclAbsentError(
                "/opensees/program: the declaration joins are not recorded "
                "in this archive (/opensees/decls@program_decl is not "
                f"{PROGRAM_DECL_COMPLETE!r}: a file below opensees 2.31.0, "
                "or a to_h5 rewrite of one); its decl column says nothing "
                "about a call. Re-emit the model through apeSees.h5 to "
                "record them.")
        assert table is not None
        return tuple(
            (run, None if run.decl == -1 else table.decls[run.decl])
            for run in self.program())

    def emit_index(self, method: str, row: int, *, stage: int = -1) -> int:
        """The 1-based emit index of ``row`` of ``method``'s store in
        ``stage`` (``-1`` global), from ``/opensees/program`` (ADR 0114
        Q2). See :func:`emit_index_of`."""
        return emit_index_of(self.program(), method, row, stage=stage)

    def target_mode(self) -> TargetMode:
        """Return ``/opensees@target_mode`` (opensees 2.36.0, #2375).

        The bridge's pinned ``OpenSeesTarget.mode``: ``"fork"`` or
        ``"stock"``. An absent attribute (every file below 2.36.0, and an
        unpinned model's) reads as ``"auto"``. A value that is not one
        string of :data:`TARGET_MODES`, the empty string included, raises
        :class:`MalformedH5Error` naming the attribute.
        """
        import numpy as np

        if "opensees" not in self._f:
            return "auto"
        attrs = self._f["opensees"].attrs
        if "target_mode" not in attrs:
            return "auto"
        raw = attrs["target_mode"]
        arr = np.asarray(raw)
        value = _decode_bytes(arr[()]) if arr.shape == () else None
        if not isinstance(value, str) or value not in TARGET_MODES:
            raise MalformedH5Error(
                f"/opensees@target_mode is {raw!r}; expected one string of "
                f"{sorted(TARGET_MODES)} (an absent attribute reads as "
                "'auto').")
        return cast(TargetMode, str(value))

    def solve_stamp(self) -> SolveStamp | None:
        """Return the ``/opensees`` solve stamp (ADR 0114 D6, opensees 2.24.0).

        ``None`` when the file carries no ``@will_solve`` (every file
        below 2.24.0, and a 2.24 file written before the bridge stamped
        it): absent is "unknown", never a default. The five attributes
        are written together, so a ``@will_solve`` without
        ``@solve_mode``, ``@solve_refusals``, ``@solve_refusals_flat`` or
        ``@requires``, a ``@will_solve`` that is not the integer scalar 0
        or 1, a mode outside :data:`SOLVE_MODES`, a flat stamp whose two
        verdicts differ, or a token array that is not a 1-D array of
        strings raises :class:`MalformedH5Error`.
        """
        import numpy as np

        if "opensees" not in self._f:
            return None
        attrs = self._f["opensees"].attrs
        if "will_solve" not in attrs:
            partial = sorted(n for n in _SOLVE_STAMP_ATTRS if n in attrs)
            if partial:
                raise MalformedH5Error(
                    f"/opensees carries {partial} without @will_solve; the "
                    "writer stamps the five together, so this is a partial "
                    "stamp, not an unstamped file."
                )
            return None
        raw = attrs["will_solve"]
        arr = np.asarray(raw)
        if (arr.shape != () or not np.issubdtype(arr.dtype, np.integer)
                or int(arr) not in (0, 1)):
            raise MalformedH5Error(
                f"/opensees@will_solve is {raw!r}; the writer only stamps "
                "the int8 0 or 1."
            )
        if "solve_mode" not in attrs:
            raise MalformedH5Error(
                "/opensees@solve_mode is missing while @will_solve is "
                "present; the writer stamps the five together."
            )
        mode_arr = np.asarray(attrs["solve_mode"])
        if mode_arr.shape != ():
            raise MalformedH5Error(
                f"/opensees@solve_mode has shape {mode_arr.shape}; expected "
                "one string."
            )
        mode = str(_decode_bytes(mode_arr))
        tokens: dict[str, tuple[str, ...]] = {}
        for name in ("solve_refusals", "solve_refusals_flat", "requires"):
            if name not in attrs:
                raise MalformedH5Error(
                    f"/opensees@{name} is missing while @will_solve is "
                    "present; the writer stamps the five together."
                )
            values = np.asarray(attrs[name])
            if values.ndim != 1:
                raise MalformedH5Error(
                    f"/opensees@{name} has shape {values.shape}; expected a "
                    "1-D array of strings."
                )
            decoded = tuple(str(_decode_bytes(v)) for v in values)
            if not all(decoded):
                raise MalformedH5Error(
                    f"/opensees@{name} holds an empty token: {decoded!r}."
                )
            tokens[name] = decoded
        try:
            return SolveStamp(
                will_solve=bool(int(arr)),
                solve_refusals=tokens["solve_refusals"],
                requires=tokens["requires"],
                solve_mode=mode,
                solve_refusals_flat=tokens["solve_refusals_flat"],
            )
        except ValueError as exc:
            raise MalformedH5Error(f"/opensees solve stamp: {exc}") from None

    def commands(self) -> tuple[CommandRecordRO, ...]:
        """Return every ``/opensees/commands`` row, in write order.

        Empty when the file has none (a model with no such call, or a
        file below opensees 2.23.0).
        """
        if "opensees" not in self._f or "commands" not in self._f["opensees"]:
            return ()
        g = self._f["opensees"]["commands"]
        methods = [str(_decode_bytes(v)) for v in g["method"][()]]
        tokens = [str(_decode_bytes(v)) for v in g["token"][()]]
        stages = [int(v) for v in g["stage"][()]]
        offsets = [int(v) for v in g["arg_offsets"][()]]
        nums = g["args"][()]
        strs = [str(_decode_bytes(v)) for v in g["args_str"][()]]
        kinds = [int(v) for v in g["arg_kinds"][()]]
        arg_names = [str(_decode_bytes(v)) for v in g["arg_names"][()]]
        n = len(methods)
        if not (len(tokens) == len(stages) == n and len(offsets) == n + 1
                and offsets[0] == 0 and offsets[-1] == len(kinds)
                == len(nums) == len(strs) == len(arg_names)):
            raise MalformedH5Error(
                "/opensees/commands columns disagree in length."
            )
        runs = self.program()
        seen: dict[tuple[str, int], int] = {}
        # One emit-index map per (method, stage), not one program scan per
        # row; a row no run covers raises through emit_index_of.
        index_maps: dict[tuple[str, int], dict[int, int]] = {}
        out: list[CommandRecordRO] = []
        for i in range(n):
            args: list[int | float | str] = []
            for j in range(offsets[i], offsets[i + 1]):
                kind = kinds[j]
                if kind == 0:
                    args.append(int(nums[j]))
                elif kind == 1:
                    args.append(float(nums[j]))
                elif kind == 2:
                    args.append(strs[j])
                else:
                    raise MalformedH5Error(
                        f"/opensees/commands arg_kinds[{j}] = {kind}; "
                        "expected 0 (int), 1 (float) or 2 (str)."
                    )
            key = (methods[i], stages[i])
            row = seen.get(key, 0)
            seen[key] = row + 1
            index_map = index_maps.get(key)
            if index_map is None:
                index_map = index_maps[key] = emit_index_map(
                    runs, methods[i], stage=stages[i])
            emit_index = index_map.get(row)
            if emit_index is None:
                emit_index = emit_index_of(
                    runs, methods[i], row, stage=stages[i])
            out.append(CommandRecordRO(
                method=methods[i], token=tokens[i], stage=stages[i],
                args=tuple(args),
                names=tuple(arg_names[offsets[i]:offsets[i + 1]]),
                emit_index=emit_index,
            ))
        return tuple(out)

    def embedded_rebars(self) -> tuple[EmbeddedRebarRecordRO, ...]:
        """Return every ``/opensees/constraints/embeddedRebar`` row, in
        write order (K2b, schema 2.29.0).

        Empty when the file has none: a model without a reinforce tie, or
        a file below :data:`EMBEDDED_REBAR_FROM`, whose replay re-derives
        its ties from the neutral zone instead.
        """
        if "opensees" not in self._f:
            return ()
        ops = self._f["opensees"]
        if "constraints" not in ops or "embeddedRebar" not in ops["constraints"]:
            return ()
        where = "/opensees/constraints/embeddedRebar"
        g = ops["constraints"]["embeddedRebar"]
        tags = [int(v) for v in g["ele_tag"][()]]
        names = [str(_decode_bytes(v)) for v in g["name"][()]]
        offsets = [int(v) for v in g["arg_offsets"][()]]
        nums = g["args"][()]
        strs = [str(_decode_bytes(v)) for v in g["args_str"][()]]
        kinds = [int(v) for v in g["arg_kinds"][()]]
        n = len(tags)
        if not (len(names) == n and len(offsets) == n + 1
                and offsets[0] == 0 and offsets[-1] == len(kinds)
                == len(nums) == len(strs)
                and all(a <= b for a, b in zip(offsets, offsets[1:]))):
            raise MalformedH5Error(f"{where} columns disagree in length.")
        out: list[EmbeddedRebarRecordRO] = []
        for i in range(n):
            args: list[int | float | str] = []
            for j in range(offsets[i], offsets[i + 1]):
                kind = kinds[j]
                if kind == 0:
                    args.append(int(nums[j]))
                elif kind == 1:
                    args.append(float(nums[j]))
                elif kind == 2:
                    args.append(strs[j])
                else:
                    raise MalformedH5Error(
                        f"{where} arg_kinds[{j}] = {kind}; expected 0 (int), "
                        "1 (float) or 2 (str)."
                    )
            out.append(EmbeddedRebarRecordRO(
                ele_tag=tags[i], args=tuple(args), name=names[i]))
        return tuple(out)

    def equation_constraints(self) -> tuple[EquationConstraintRecordRO, ...]:
        """Return every ``/opensees/constraints/equationConstraint`` row, in
        write order (opensees 2.35.0).

        Empty when the file has none: no global ``equationConstraint``
        line, or a file below :data:`EQUATION_CONSTRAINT_FROM`, which
        stores none (its replay refuses an ``enforce="equation"`` tie and
        reads the ``apeSees.equation_constraint`` rows from
        ``/opensees/decl_params``). Raises :class:`MalformedH5Error` on the
        group in a file below that minor, on columns that disagree, and on
        a DOF below 1 or a zero or non-finite coefficient, which no writer
        stores and OpenSees rejects.
        """
        if "opensees" not in self._f:
            return ()
        ops = self._f["opensees"]
        if "constraints" not in ops or "equationConstraint" not in ops["constraints"]:
            return ()
        where = "/opensees/constraints/equationConstraint"
        version = self.opensees_zone_version()
        if not archives_equation_constraints(version):
            raise MalformedH5Error(
                f"{where} is in an opensees {version} file; the writer "
                "stores equationConstraint lines from opensees "
                f"{'.'.join(map(str, EQUATION_CONSTRAINT_FROM))} on.")
        return _read_equation_constraint_rows(
            ops["constraints"]["equationConstraint"], where)

    def mp_constraints(
        self,
    ) -> "tuple[tuple[Any, ...], tuple[Any, ...], tuple[Any, ...], tuple[Any, ...]]":
        """Return the global ``/opensees/constraints`` MP rows (schema 2.7.0).

        ``(equal_dofs, rigid_links, rigid_diaphragms, embedded_nodes)``,
        each in write order, as the typed records a stage's buckets use
        (:meth:`stages`). These are the MP lines the bridge emitted
        outside every stage block: a partitioned archive captures each
        replicated line once (ADR 0027 INV-1), so the rows are flat. All
        four are empty when the file has no ``/opensees/constraints``
        group or none of the four datasets.
        """
        if "opensees" not in self._f or "constraints" not in self._f["opensees"]:
            return (), (), (), ()
        eq, rl, rd, en = _read_mp_rows(self._f["opensees"]["constraints"])
        return tuple(eq), tuple(rl), tuple(rd), tuple(en)

    def recorders(self) -> list[RecorderRecord]:
        """Return every ``/opensees/recorders/{name}`` group.

        Schema 2.3.0 unifies typed and declared recorders; the typed
        record's ``decl_context`` field carries the declaration
        metadata for ``kind="declared"`` entries (None for typed
        primitives).

        Ordered by the numeric suffix of ``recorder_name``
        (``{kind}_{idx}``, idx unpadded) — h5py's alphabetical
        iteration would scramble mixed kinds and ``_10`` before
        ``_2``, silently reordering the replayed declarations and
        drifting ``model_hash`` across a ``from_h5 → to_h5`` round
        trip (ADR 0055 gate-2 finding).
        """
        out: list[RecorderRecord] = []
        if "opensees" not in self._f:
            return out
        ops = self._f["opensees"]
        if "recorders" not in ops:
            return out
        for name in sorted(ops["recorders"], key=_recorder_group_order):
            out.append(self._recorder_record(ops["recorders"][name]))
        return out

    def partitions(self) -> list[PartitionEmittedRecord]:
        """Return every ``/opensees/partitions/partition_NN`` sub-group.

        Schema 2.10.0 (ADR 0027).  Returns ``[]`` when no partition
        group is present in the file (back-compat: pre-2.10.0 archives
        and 2.10.x archives written outside any
        :meth:`H5Emitter.partition_open` / :meth:`partition_close`
        bracket both produce an empty list).

        The list is ordered by the ``partition_NN`` group ordinal
        (insertion order on write — h5py preserves group creation
        order).  Each record carries the rank id plus the three
        int64 arrays as immutable tuples.
        """
        out: list[PartitionEmittedRecord] = []
        if "opensees" not in self._f:
            return out
        ops = self._f["opensees"]
        if "partitions" not in ops:
            return out
        partitions = ops["partitions"]
        for name in partitions:
            g = partitions[name]
            attrs = _attrs_as_dict(g)
            element_ids = (
                tuple(int(v) for v in g["element_ids"][:])
                if "element_ids" in g else ()
            )
            node_ids = (
                tuple(int(v) for v in g["node_ids"][:])
                if "node_ids" in g else ()
            )
            boundary = (
                tuple(int(v) for v in g["boundary_node_ids"][:])
                if "boundary_node_ids" in g else ()
            )
            out.append(PartitionEmittedRecord(
                rank=int(attrs.get("rank", 0)),
                element_ids=element_ids,
                node_ids=node_ids,
                boundary_node_ids=boundary,
            ))
        return out

    # -- Private decoders for the typed accessors -----------------------

    def _material_record(self, g: Any, family: str) -> MaterialRecord:
        if family not in _MATERIAL_KINDS:
            raise MalformedH5Error(
                f"/opensees/materials/{family}: unknown material family; "
                f"the writer writes {sorted(_MATERIAL_KINDS)}.")
        attrs = _attrs_as_dict(g)
        params = self._read_param_array(
            g, "params", kind=_MATERIAL_KINDS[family])
        return MaterialRecord(
            type_token=str(attrs.get("type", "")),
            tag=int(attrs.get("tag", 0)),
            params=tuple(params),
        )

    def _section_record(
        self, g: Any,
    ) -> SectionSimpleRecord | SectionComplexRecord:
        attrs = _attrs_as_dict(g)
        params = self._read_param_array(g, "params", kind="section")
        has_complex_body = (
            "patches" in g or "fibers" in g or "layers" in g
        )
        type_token = str(attrs.get("type", ""))
        tag = int(attrs.get("tag", 0))
        if not has_complex_body:
            return SectionSimpleRecord(
                type_token=type_token, tag=tag, params=tuple(params),
            )
        from .._internal.typed_records import (
            FiberRecord, LayerRecord, PatchRecord,
        )
        patches: list[PatchRecord] = []
        fibers: list[FiberRecord] = []
        layers: list[LayerRecord] = []
        if "patches" in g:
            for row in g["patches"][:]:
                kind = _decode_bytes(row["kind"])
                # The reader has no symbolic mat-tag to recover here;
                # the writer stored ``material_ref`` as a path string
                # plus the patch args (ny, nz, coords).  Re-construct
                # the patch ``args`` shape from the dataset row so
                # downstream code can re-emit through the Protocol.
                # ``args = (mat_tag, ny, nz, *coords)`` matches the
                # writer's ``_decode_patch`` reverse.
                mat_tag = self._material_tag_from_ref(
                    _decode_bytes(row["material_ref"])
                )
                coords = _strip_nan_pad(
                    [float(c) for c in row["coords"]],
                    _PATCH_COORD_ARITY.get(str(kind), 0),
                )
                patches.append(PatchRecord(
                    kind=str(kind),
                    args=(int(mat_tag), int(row["ny"]), int(row["nz"]),
                          *coords),
                ))
        if "fibers" in g:
            for row in g["fibers"][:]:
                mat_tag = self._material_tag_from_ref(
                    _decode_bytes(row["material_ref"])
                )
                fibers.append(FiberRecord(
                    y=float(row["y"]),
                    z=float(row["z"]),
                    area=float(row["area"]),
                    mat_tag=int(mat_tag),
                ))
        if "layers" in g:
            for row in g["layers"][:]:
                kind = _decode_bytes(row["kind"])
                mat_tag = self._material_tag_from_ref(
                    _decode_bytes(row["material_ref"])
                )
                line = _strip_nan_pad(
                    [float(v) for v in row["line"]],
                    _LAYER_LINE_ARITY.get(str(kind), 0),
                )
                layers.append(LayerRecord(
                    kind=str(kind),
                    args=(int(mat_tag), int(row["n_bars"]),
                          float(row["area"]), *line),
                ))
        return SectionComplexRecord(
            type_token=type_token, tag=tag, params=tuple(params),
            patches=patches, fibers=fibers, layers=layers,
        )

    def _transform_record(self, g: Any) -> TransformRecord:
        import numpy as np

        attrs = _attrs_as_dict(g)
        vec_arr = np.asarray(g["per_element_vecxz"][:]).reshape(-1)
        # Each emitted call produces a single-row ``per_element_vecxz``
        # (1, 3); the first three values are the vecxz tuple.
        vec = tuple(float(v) for v in vec_arr[:3])
        jnt: tuple[float, ...] = ()
        if "jnt_offset" in g:  # opensees 2.37.0; absent = no -jntOffset
            jnt_arr = np.asarray(g["jnt_offset"][:])
            if jnt_arr.shape not in ((1, 4), (1, 6)):
                raise MalformedH5Error(
                    f"{g.name}/jnt_offset has shape {jnt_arr.shape}; the "
                    "bridge writes (1, 4) in 2-D or (1, 6) in 3-D."
                )
            jnt = tuple(float(v) for v in jnt_arr.reshape(-1))
        return TransformRecord(
            type_token=str(attrs.get("type", "")),
            tag=int(attrs.get("tag", 0)),
            vec=vec,
            jnt_offset=jnt,
        )

    def _pattern_record(self, g: Any) -> PatternRecord:
        from .._internal.typed_records import (
            EleLoadRecord, LoadRecord, SPRecord,
        )

        attrs = _attrs_as_dict(g)
        params = self._read_param_array(g, "params")
        # On read we don't see the original direction attr — the
        # writer surfaces ``direction`` for UniformExcitation as an
        # explicit attr alongside ``params``; we ignore it because
        # ``params`` already carries the direction in slot 0.
        loads: list[LoadRecord] = []
        sps: list[SPRecord] = []
        ele_loads: list[EleLoadRecord] = []
        if "loads" in g:
            for row in g["loads"][:]:
                target = int(_decode_bytes(row["target"]))
                forces = tuple(
                    float(v) for v in row["forces"]
                    if not _is_nan(v)
                )
                loads.append(LoadRecord(target=target, forces=forces))
        if "sps" in g:
            for row in g["sps"][:]:
                sps.append(SPRecord(
                    target=int(_decode_bytes(row["target"])),
                    dof=int(row["dof"]),
                    value=float(row["value"]),
                ))
        if "element_loads" in g:
            for row in g["element_loads"][:]:
                args: list[int | float | str] = []
                for cell in row:
                    s = _decode_bytes(cell)
                    if s == "":
                        continue
                    # The writer stored numeric values via ``repr(v)``;
                    # try to recover the original type.  Fall back to
                    # string on parse failure.
                    args.append(_parse_repr(s))
                ele_loads.append(EleLoadRecord(args=tuple(args)))
        # ADR 0055 Phase 2: stage HOLD lines (ADR 0052) — absent on
        # every global pattern.
        sp_holds: list[tuple[int, int]] = []
        if "sp_holds" in g:
            for row in g["sp_holds"][:]:
                sp_holds.append((int(row[0]), int(row[1])))
        return PatternRecord(
            type_token=str(attrs.get("type", "")),
            tag=int(attrs.get("tag", 0)),
            args=tuple(params),
            loads=loads, sps=sps, ele_loads=ele_loads,
            sp_holds=sp_holds,
        )

    def _recorder_ids(self, g: Any) -> "tuple[int, ...] | None":
        """A declared recorder's ``ids``: the attribute, or past the
        attribute limit an int64 dataset of the same name (opensees
        2.34.0, #2404). ``None`` when the record carries neither."""
        in_attrs, in_group = "ids" in g.attrs, "ids" in g
        if in_attrs and in_group:
            raise MalformedH5Error(
                f"{g.name}: 'ids' is both an attribute and a dataset; the "
                "writer stores one form.")
        if in_group:
            self._require_large_array_datasets(g, "ids")
            return tuple(int(i) for i in _dataset_values(g, "ids"))
        if not in_attrs:
            return None
        return tuple(int(i) for i in _as_seq(g.attrs["ids"]))

    def _recorder_record(self, g: Any) -> RecorderRecord:
        attrs = _attrs_as_dict(g)
        params = self._read_param_array(g, "params")
        kind_attr = str(attrs.get("kind", "typed"))
        ctx: DeclContext | None = None
        if kind_attr == "declared":
            # All declaration-metadata attrs are present together
            # (writer writes them as one block — see
            # ``H5Emitter._write_recorders``).
            ctx = DeclContext(
                declaration_name=str(attrs.get("declaration_name", "")),
                record_name=str(attrs.get("record_name", "")) or None,
                category=str(attrs.get("category", "")),
                components=tuple(
                    str(s) for s in _as_seq(attrs.get("components"))
                ),
                raw=tuple(str(s) for s in _as_seq(attrs.get("raw"))),
                pg=tuple(str(s) for s in _as_seq(attrs.get("pg"))),
                label=tuple(str(s) for s in _as_seq(attrs.get("label"))),
                selection=tuple(
                    str(s) for s in _as_seq(attrs.get("selection"))
                ),
                ids=self._recorder_ids(g),
                dt=_attr_or_none(attrs.get("dt"), float),
                n_steps=_attr_or_none(attrs.get("n_steps"), int),
                file_root=str(attrs.get("file_root", ".")),
            )
        return RecorderRecord(
            kind=str(attrs.get("type", "")),
            args=tuple(params),
            decl_context=ctx,
        )

    def _read_param_array(
        self, g: Any, key: str, *, kind: str | None = None,
    ) -> tuple[int | float | str, ...]:
        """Decode a ``params`` / ``args`` attr pair back into the original
        positional ``*args`` tuple.

        Mirrors the inverse of :func:`apeGmsh.opensees.emitter._h5_write._write_param_array`:
        slot ``i`` is the string from ``{key}_str[i]`` when non-empty,
        otherwise the float from ``{key}[i]``, an integral one as an int.
        ``kind`` names a tagged store (``uniaxialMaterial``, ``section``
        ...): its row's slots then take the int/float type the archived
        declaration emits there (:class:`~apeGmsh.opensees._internal.
        replay_types.SlotTypes`, K R1b-S2), keyed on the group's ``type``
        and ``tag``.
        """
        nums, strs, as_dataset = param_array_slots(g, key)
        if as_dataset:
            self._require_large_array_datasets(g, key)
        out: list[int | float | str] = []
        for i, num in enumerate(nums):
            if i < len(strs) and strs[i] != "":
                out.append(strs[i])
            else:
                # Recover int from a float when the value is whole;
                # the writer collapsed both via ``float(v)``, so
                # ``_decode_patch`` etc. cast back to int.  Preserve
                # int-ness here so the replayed args are byte-stable
                # for integer-valued slots.
                if num.is_integer():
                    out.append(int(num))
                else:
                    out.append(float(num))
        if kind is None or not self.slot_types().active:
            return tuple(out)
        return self.slot_types().recover(
            kind, int(_decode_bytes(g.attrs["tag"])),
            str(_decode_bytes(g.attrs["type"])), out)

    def _require_large_array_datasets(self, g: Any, key: str) -> None:
        """Refuse a dataset-form ``key`` in a file below
        :data:`LARGE_ARRAY_DATASETS_FROM`: no writer before it made one."""
        version = self.opensees_zone_version()
        if ((version.major, version.minor, version.patch)
                < LARGE_ARRAY_DATASETS_FROM):
            raise MalformedH5Error(
                f"{g.name}/{key} is a dataset in an opensees "
                f"{version} file; a large array is stored as a dataset "
                "from opensees "
                f"{'.'.join(map(str, LARGE_ARRAY_DATASETS_FROM))} on."
            )

    def slot_types(self) -> "SlotTypes":
        """The archive's :class:`~apeGmsh.opensees._internal.replay_types.
        SlotTypes`, built once from :meth:`declarations` and the
        ``/opensees/computed_sections`` rows (K R1b-S2): a computed
        section's moduli take the type of the values that table records."""
        cached = self._slot_types
        if cached is None:
            from .._internal._computed_sections_h5 import (
                COMPUTED_SECTIONS_GROUP,
            )
            from .._internal.replay_types import SlotTypes

            computed: list[tuple[int, str]] = []
            ops = self._f["opensees"] if "opensees" in self._f else None
            if ops is not None and COMPUTED_SECTIONS_GROUP in ops:
                g = ops[COMPUTED_SECTIONS_GROUP]
                computed = [
                    (int(tag), str(_decode_bytes(payload)))
                    for tag, payload in zip(g["tag"][()], g["payload"][()])]
            cached = SlotTypes(self.declarations(), computed=computed)
            self._slot_types = cached
        return cached

    def _material_tag_from_ref(self, ref: str) -> int:
        """Reverse ``/opensees/materials/{family}/{type}_{tag}`` → ``tag``.

        Returns ``0`` for an empty / unparseable ref so the round-trip
        produces a stable shape even when a material reference is
        broken; validators flag the bad ref through :meth:`validate`.
        """
        if not ref:
            return 0
        # Group name shape is ``{type_token}_{tag}``; tag is after the
        # last underscore.
        leaf = ref.rsplit("/", 1)[-1]
        suffix = leaf.rsplit("_", 1)
        if len(suffix) != 2:
            return 0
        try:
            return int(suffix[1])
        except ValueError:
            return 0

    # -- Neutral-zone reads (Phase 8.5) ---------------------------------

    def nodes(self) -> dict[str, Any]:
        """Return ``{ids, coords}`` for ``/nodes`` (empty dict if absent).

        ``ids`` is a 1-D int64 array; ``coords`` is ``(N, 3)`` float64.
        """
        g = (self._neutral["nodes"] if "nodes" in self._neutral else None)
        if g is None:
            return {}
        return {
            "ids": g["ids"][:],
            "coords": g["coords"][:],
        }

    def element_arrays(self, type_name: str) -> dict[str, Any]:
        """Return ``{ids, connectivity}`` for one ``/elements/{type}`` group.

        Companion to :meth:`elements` (which exposes only attrs).
        Raises ``KeyError`` if the type group is missing.
        """
        sub = self._neutral[f"elements/{type_name}"]
        out: dict[str, Any] = {"ids": sub["ids"][:]}
        if "connectivity" in sub:
            out["connectivity"] = sub["connectivity"][:]
        return out

    def physical_groups(self) -> dict[str, dict[str, Any]]:
        """Return root-level ``/physical_groups`` shape.

        Each entry is ``{dim, tag, name, node_ids, node_coords,
        element_ids?}`` — ``element_ids`` is present only for dim>=1
        groups.  Empty dict if ``/physical_groups`` is absent.
        """
        return self._read_named_index("physical_groups")

    def labels(self) -> dict[str, dict[str, Any]]:
        """Return root-level ``/labels`` shape (same fields as :meth:`physical_groups`)."""
        return self._read_named_index("labels")

    def mesh_selections(self) -> dict[str, dict[str, Any]]:
        """Return root-level ``/mesh_selections`` shape.

        Same fields as :meth:`physical_groups` / :meth:`labels` —
        post-mesh selection sets (``fem.mesh_selection``) the broker
        captures at ``get_fem_data()`` time.  Schema 2.4.0 addition
        (Phase 8.7 commit 2); empty dict for pre-2.4.0 files.
        """
        return self._read_named_index("mesh_selections")

    def constraints(self) -> dict[str, Any]:
        """Return ``{kind: compound_array}`` for ``/constraints/{kind}``.

        Each value is the raw compound h5py dataset content (the
        symmetric ``target_kind`` / ``target`` / ``payload_kind`` /
        ``payload`` rows from :mod:`apeGmsh.mesh._record_h5`).  Empty
        dict if no ``/constraints`` group is present.
        """
        g = (self._neutral["constraints"] if "constraints" in self._neutral else None)
        if g is None:
            return {}
        return {kind: g[kind][:] for kind in g}

    def loads(self) -> dict[str, dict[str, Any]]:
        """Return ``{kind: {pattern: compound_array}}`` for ``/loads``.

        Kinds are ``"nodal"``, ``"element"``, ``"sp"`` — each maps to
        a per-pattern dict of compound arrays.  Empty dict if no
        ``/loads`` group is present.
        """
        g = (self._neutral["loads"] if "loads" in self._neutral else None)
        if g is None:
            return {}
        out: dict[str, dict[str, Any]] = {}
        for kind in g:
            sub = g[kind]
            out[kind] = {pat: sub[pat][:] for pat in sub}
        return out

    def masses(self) -> Any:
        """Return the ``/masses`` compound array, or ``None`` if absent."""
        ds = (self._neutral["masses"] if "masses" in self._neutral else None)
        if ds is None:
            return None
        return ds[:]

    # -- Compose provenance (Schema 2.9.0; ADR 0038 / Phase 3D.1) -------
    #
    # The three methods below widen the H5ModelReader Protocol (ADR 0026)
    # with compose-awareness so viewers + cuts + future foreign adapters
    # can query the composition graph of a loaded model without coupling
    # to the writer-side ``FEMData`` API.  Backward compatible: schema
    # 2.8.x files (no ``/composed_from/`` group, no ``module_label``
    # parallel datasets) decode as "uncomposed" — iter yields nothing,
    # ``composed_for_*`` returns ``None`` for every id.
    #
    # Probes optional children with ``in`` (H5Lexists), NOT
    # ``Group.get()`` — per the h5py optional-child .get() hazard
    # (``project_h5py_optional_child_get_hazard`` PR #261).

    def iter_composed_from(self) -> Iterator["ComposeRecord"]:
        """Yield each :class:`ComposeRecord` on this model in module-label order.

        Reads ``/composed_from/{safe_label}/`` per ADR 0038 §"Schema".
        Yields nothing when the file is uncomposed (the ``/composed_from/``
        group is omitted by the writer when ``fem.composed_from`` is
        empty — absence is the canonical "uncomposed" signal on disk)
        or when the file pre-dates schema 2.9.0.

        The order is *sorted by storage key* — the writer's
        ``safe = label.replace("/", "_")`` derivation makes this
        equivalent to "sorted by ``ComposeRecord.label``" for the
        common case where labels don't contain ``/``.  Nested-compose
        labels (Phase 3E) will land their own ordering contract.
        """
        from apeGmsh._kernel.records._compose import ComposeRecord

        if "composed_from" not in self._neutral:
            return
        parent = self._neutral["composed_from"]
        # ``hasattr(.keys)`` filters out the case where a stray non-group
        # ended up at this key — mirrors ``_read_composed_from`` in the
        # broker reader.
        if not hasattr(parent, "keys"):
            return
        import numpy as np

        for key in sorted(parent.keys()):
            sub = parent[key]
            if not hasattr(sub, "keys"):
                continue
            attrs = sub.attrs
            label = str(attrs.get("label", key))
            source_path = str(attrs.get("source_path", ""))
            source_fem_hash = str(attrs.get("source_fem_hash", ""))
            source_neutral_schema_version = str(
                attrs.get("source_neutral_schema_version", "")
            )
            translate_raw = attrs.get(
                "translate", np.zeros(3, dtype=np.float64),
            )
            translate = tuple(
                float(x) for x in np.asarray(
                    translate_raw, dtype=np.float64,
                ).reshape(-1)[:3]
            )
            rotate: tuple[float, float, float, float] | None = None
            if "rotate" in attrs:
                rotate_raw = np.asarray(
                    attrs["rotate"], dtype=np.float64,
                ).reshape(-1)
                rotate = tuple(  # type: ignore[assignment]
                    float(x) for x in rotate_raw[:4]
                )
            partition_rank: int | None = None
            if "partition_rank" in attrs:
                partition_rank = int(attrs["partition_rank"])
            composed_at = str(attrs.get("composed_at", ""))

            properties: dict[str, Any] = {}
            if "properties" in sub:
                prop_attrs = sub["properties"].attrs
                for pk in prop_attrs:
                    raw = prop_attrs[pk]
                    if isinstance(raw, np.ndarray) and raw.shape == ():
                        raw = raw.item()
                    if isinstance(raw, bytes):
                        raw = raw.decode("utf-8", errors="replace")
                    properties[str(pk)] = raw

            yield ComposeRecord(
                label=label,
                source_path=source_path,
                source_fem_hash=source_fem_hash,
                source_neutral_schema_version=source_neutral_schema_version,
                translate=translate,  # type: ignore[arg-type]
                rotate=rotate,
                partition_rank=partition_rank,
                composed_at=composed_at,
                properties=properties,
            )

    def composed_for_node(self, node_id: int) -> str | None:
        """Return the module label that owns ``node_id``, or ``None`` for host.

        ``None`` is returned for both "host-owned" (the
        ``/nodes/module_label`` row is the empty string) and "not
        present" (the file pre-dates schema 2.9.0, the
        ``module_label`` parallel dataset is absent, or ``node_id``
        does not appear in ``/nodes/ids``).  Callers that need to
        distinguish the two cases must consult :meth:`nodes` directly.

        The conflated-``None`` return matches the convention of
        :meth:`analysis` and :meth:`masses` (which also collapse
        "absent" and "empty" into ``None``).
        """
        if "nodes" not in self._neutral:
            return None
        nodes_grp = self._neutral["nodes"]
        if "ids" not in nodes_grp or "module_label" not in nodes_grp:
            return None
        import numpy as np

        ids = np.asarray(nodes_grp["ids"][:], dtype=np.int64)
        matches = np.flatnonzero(ids == int(node_id))
        if matches.size == 0:
            return None
        row = int(matches[0])
        labels = nodes_grp["module_label"][:]
        if row >= len(labels):
            return None
        raw = labels[row]
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="replace")
        label = str(raw)
        return label if label else None

    def composed_for_element(self, element_id: int) -> str | None:
        """Return the module label that owns ``element_id``, or ``None``.

        Walks every ``/elements/{type}/`` sub-group looking for
        ``element_id`` in the type's ``ids`` dataset; returns the
        matching row's ``module_label`` value when found.  Returns
        ``None`` for the same conflated reasons as
        :meth:`composed_for_node` — host-owned (empty string label),
        schema 2.8.x file (no ``module_label`` dataset), or
        ``element_id`` not present in any element-type group.
        """
        if "elements" not in self._neutral:
            return None
        elements_grp = self._neutral["elements"]
        if not hasattr(elements_grp, "keys"):
            return None
        import numpy as np

        target = int(element_id)
        for type_name in elements_grp:
            sub = elements_grp[type_name]
            if not hasattr(sub, "keys"):
                continue
            if "ids" not in sub or "module_label" not in sub:
                continue
            ids = np.asarray(sub["ids"][:], dtype=np.int64)
            matches = np.flatnonzero(ids == target)
            if matches.size == 0:
                continue
            row = int(matches[0])
            labels = sub["module_label"][:]
            if row >= len(labels):
                return None
            raw = labels[row]
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", errors="replace")
            label = str(raw)
            return label if label else None
        return None

    def bulk_module_labels_for_nodes(self) -> dict[int, str]:
        """Return ``{node_id: module_label}`` for every non-host node.

        Bulk equivalent of :meth:`composed_for_node` for the viewer's
        per-entity coloring path (Phase 3F.2a — schema 2.9.0 / ADR
        0038).  Reads the full ``/nodes/ids`` + ``/nodes/module_label``
        parallel datasets in one pass; host-owned rows (empty-string
        label) are excluded from the returned mapping.

        Returns an empty dict for pre-2.9.0 archives (the
        ``module_label`` dataset is absent) and for archives written
        with no compose merges (the dataset is present but every row
        is the empty string — the broker's writer always emits it now,
        but every row is ``""`` until a ``compose()`` call runs).

        Probes optional children with ``in`` (H5Lexists) per the h5py
        optional-child .get() hazard documented in PR #261.
        """
        out: dict[int, str] = {}
        if "nodes" not in self._neutral:
            return out
        nodes_grp = self._neutral["nodes"]
        if "ids" not in nodes_grp or "module_label" not in nodes_grp:
            return out
        import numpy as np

        ids = np.asarray(nodes_grp["ids"][:], dtype=np.int64)
        labels = nodes_grp["module_label"][:]
        n = min(len(ids), len(labels))
        for i in range(n):
            raw = labels[i]
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", errors="replace")
            label = str(raw)
            if label == "":
                continue
            out[int(ids[i])] = label
        return out

    def bulk_module_labels_for_elements(self) -> dict[int, str]:
        """Return ``{element_id: module_label}`` for every non-host element.

        Bulk equivalent of :meth:`composed_for_element` — walks every
        ``/elements/{type}/`` sub-group and joins its ``ids`` with its
        ``module_label`` parallel dataset (schema 2.9.0 / ADR 0038).
        Host-owned rows (empty-string label) are excluded.

        Returns an empty dict for pre-2.9.0 archives and for archives
        with no compose merges (same conflation as
        :meth:`bulk_module_labels_for_nodes`).

        Probes optional children with ``in`` (H5Lexists) per the h5py
        optional-child .get() hazard documented in PR #261.
        """
        out: dict[int, str] = {}
        if "elements" not in self._neutral:
            return out
        elements_grp = self._neutral["elements"]
        if not hasattr(elements_grp, "keys"):
            return out
        import numpy as np

        for type_name in elements_grp:
            sub = elements_grp[type_name]
            if not hasattr(sub, "keys"):
                continue
            if "ids" not in sub or "module_label" not in sub:
                continue
            ids = np.asarray(sub["ids"][:], dtype=np.int64)
            labels = sub["module_label"][:]
            n = min(len(ids), len(labels))
            for i in range(n):
                raw = labels[i]
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", errors="replace")
                label = str(raw)
                if label == "":
                    continue
                out[int(ids[i])] = label
        return out

    def _read_named_index(
        self, group_name: str,
    ) -> dict[str, dict[str, Any]]:
        """Walk a root-level named index (``physical_groups`` or ``labels``).

        Neutral schema 2.10.0 (B2): walks ``{group_name}/node_side/``
        and ``{group_name}/element_side/`` and returns a merged
        ``{name -> entry}`` dict so the prior single-namespace
        consumers (viewer, tests) keep working.  When the same name
        appears on both sides the element-side entry overlays the
        node-side fields — its ``element_ids`` dataset is the only
        side-discriminator the existing callers need.  ``{}`` when
        the root group is absent or both sub-trees are absent.
        """
        if group_name not in self._neutral:
            return {}
        parent = self._neutral[group_name]
        out: dict[str, dict[str, Any]] = {}
        # PGs + labels use the 2.10.0 sub-tree split; ``mesh_selections``
        # still uses the flat shape (one entry per safe-name directly
        # under the root group).  Dispatch by detecting the side groups.
        has_split = (
            "node_side" in parent or "element_side" in parent
        )
        if has_split:
            # Walk node_side first, then element_side — element-side
            # wins on overlapping safe-names so ``element_ids`` (the
            # only side-discriminator the viewer reads) is reachable.
            for side in ("node_side", "element_side"):
                if side not in parent:
                    continue
                side_grp = parent[side]
                if not hasattr(side_grp, "keys"):
                    continue
                for sub_name in side_grp:
                    sub = side_grp[sub_name]
                    if not hasattr(sub, "keys"):
                        continue
                    entry: dict[str, Any] = dict(out.get(sub_name, {}))
                    entry.update(_attrs_as_dict(sub))
                    if "node_ids" in sub:
                        entry["node_ids"] = sub["node_ids"][:]
                    if "node_coords" in sub:
                        entry["node_coords"] = sub["node_coords"][:]
                    if "element_ids" in sub:
                        entry["element_ids"] = sub["element_ids"][:]
                    out[sub_name] = entry
            return out
        # Flat layout (mesh_selections, or an empty PG/labels group).
        for sub_name in parent:
            sub = parent[sub_name]
            if not hasattr(sub, "keys"):
                continue
            entry = _attrs_as_dict(sub)
            if "node_ids" in sub:
                entry["node_ids"] = sub["node_ids"][:]
            if "node_coords" in sub:
                entry["node_coords"] = sub["node_coords"][:]
            if "element_ids" in sub:
                entry["element_ids"] = sub["element_ids"][:]
            out[sub_name] = entry
        return out

    def _group_attrs_map(
        self, group: str,
    ) -> dict[str, dict[str, Any]]:
        # ``opensees/*`` orientation lives at root; the neutral ``elements``
        # group follows the neutral base (root, or ``/model`` for composed).
        base = (
            self._f
            if group.split("/", 1)[0] in ("opensees", "stages")
            else self._neutral
        )
        if group not in base:
            return {}
        g = base[group]
        return {name: _attrs_as_dict(g[name]) for name in g}

    # -- Validation ------------------------------------------------------

    def validate(self) -> list[str]:
        """Walk the file checking every schema invariant we can mechanically
        verify. Returns a list of violation messages — empty means valid.

        Checked invariants:

        * ``/meta`` has all the required attrs.
        * ``schema_version`` parses as semver.
        * Material / section names match their internal ``tag`` attr
          (i.e. ``Steel02_3``'s ``tag`` attr is 3) — this is the H5
          emitter's convention and a fast inconsistency check.
        * Patches' ``material_ref`` paths resolve to existing groups.
        * Fibers' ``material_ref`` paths resolve.
        * Pattern ``series_ref`` paths resolve.
        """
        errors: list[str] = []
        errors.extend(self._validate_meta())
        errors.extend(self._validate_materials_naming())
        errors.extend(self._validate_section_refs())
        errors.extend(self._validate_pattern_refs())
        return errors

    def _validate_meta(self) -> list[str]:
        out: list[str] = []
        if self._meta_path not in self._f:
            out.append(f"missing /{self._meta_path} group")
            return out
        meta = self._f[self._meta_path]
        required = (
            "schema_version", "apeGmsh_version", "created_iso",
            "ndm", "ndf", "snapshot_id", "model_name",
        )
        for attr in required:
            if attr not in meta.attrs:
                out.append(
                    f"/{self._meta_path} missing required attr {attr!r}"
                )
        return out

    def _validate_materials_naming(self) -> list[str]:
        out: list[str] = []
        materials = (self._f["opensees/materials"] if "opensees/materials" in self._f else None)
        if materials is None:
            return out
        for family in materials:
            fam_group = materials[family]
            for name in fam_group:
                g = fam_group[name]
                attr_tag = int(g.attrs.get("tag", -1))
                expected_suffix = f"_{attr_tag}"
                if not name.endswith(expected_suffix):
                    out.append(
                        f"/opensees/materials/{family}/{name}: name does not "
                        f"end with _{attr_tag} (tag attr says {attr_tag})"
                    )
        return out

    def _validate_section_refs(self) -> list[str]:
        out: list[str] = []
        sections = (self._f["opensees/sections"] if "opensees/sections" in self._f else None)
        if sections is None:
            return out
        for name in sections:
            sec = sections[name]
            patches = (sec["patches"] if "patches" in sec else None)
            if patches is not None:
                for row in patches[:]:
                    ref = _decode_bytes(row["material_ref"])
                    if ref and ref not in self._f:
                        out.append(
                            f"/opensees/sections/{name}/patches: material_ref "
                            f"{ref!r} not found in file"
                        )
            fibers = (sec["fibers"] if "fibers" in sec else None)
            if fibers is not None:
                for row in fibers[:]:
                    ref = _decode_bytes(row["material_ref"])
                    if ref and ref not in self._f:
                        out.append(
                            f"/opensees/sections/{name}/fibers: material_ref "
                            f"{ref!r} not found in file"
                        )
        return out

    def _validate_pattern_refs(self) -> list[str]:
        out: list[str] = []
        patterns = (self._f["opensees/patterns"] if "opensees/patterns" in self._f else None)
        if patterns is None:
            return out
        for name in patterns:
            p = patterns[name]
            ref = p.attrs.get("series_ref")
            if ref:
                ref_str = ref if isinstance(ref, str) else str(ref)
                if ref_str not in self._f:
                    out.append(
                        f"/opensees/patterns/{name}: series_ref {ref_str!r} "
                        "not found in file"
                    )
        return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

#: First neutral-zone version whose ``/meta/ndm`` is the ``ops.model``
#: spatial dimension (#1291), as a ``(major, minor, patch)`` triple.
#: Older writers stamped the highest element dimension of the mesh, so
#: a 3-D frame of line elements read ``1``.
META_NDM_IS_SPATIAL_FROM: tuple[int, int, int] = (2, 34, 0)

#: First opensees-zone version whose archive stores every parameter tag
#: the build planned (K1-8): ``param_tags`` on each initial stress,
#: absorbing flip and ``s.update_parameter`` record. A replay of an
#: archive at or above it reads them and mints none; one below it re-mints
#: them (``compose.py``, the pre-2.27 tag-law waivers).
PARAM_TAGS_FROM: tuple[int, int, int] = (2, 27, 0)


def archives_param_tags(version: "SchemaVersion") -> bool:
    """True iff an archive at opensees-zone ``version`` stores its
    parameter tags (``>= PARAM_TAGS_FROM``)."""
    return (version.major, version.minor, version.patch) >= PARAM_TAGS_FROM


#: First opensees-zone version whose archive stores every reinforce tie the
#: build wrote (K2b): ``/opensees/constraints/embeddedRebar``. A replay of an
#: archive at or above it writes those rows and mints no tie tag; one below
#: it re-derives the ties from the neutral zone (``compose.py``, the
#: pre-2.29 tag-law waiver).
EMBEDDED_REBAR_FROM: tuple[int, int, int] = (2, 29, 0)


#: First opensees-zone version whose archive stores every global
#: ``equationConstraint`` line the build wrote:
#: ``/opensees/constraints/equationConstraint``, an ``enforce="equation"``
#: tie's lines and the ``apeSees.equation_constraint`` rows alike. A replay
#: of an archive at or above it writes those rows; one below it refuses an
#: equation-route tie by name and reads the user rows from
#: ``/opensees/decl_params``.
EQUATION_CONSTRAINT_FROM: tuple[int, int, int] = (2, 35, 0)

#: The columns of ``/opensees/constraints/equationConstraint``: ``n`` rows
#: (``cnode``, ``cdof``, ``ccoef``, ``name``) over ``m`` retained terms
#: (``ret_node``, ``ret_dof``, ``ret_coef``), row ``i`` owning terms
#: ``ret_offsets[i]:ret_offsets[i + 1]``.
_EQUATION_CONSTRAINT_COLUMNS: tuple[str, ...] = (
    "cnode", "cdof", "ccoef", "name",
    "ret_offsets", "ret_node", "ret_dof", "ret_coef")


def archives_equation_constraints(version: "SchemaVersion") -> bool:
    """True iff an archive at opensees-zone ``version`` stores its global
    ``equationConstraint`` lines (``>= EQUATION_CONSTRAINT_FROM``)."""
    return ((version.major, version.minor, version.patch)
            >= EQUATION_CONSTRAINT_FROM)


#: First opensees-zone version whose stage blocks store their
#: ``equationConstraint`` lines: ``/opensees/stages/stage_NNN/
#: constraints/equationConstraint`` with ``equationConstraint_emit_index``,
#: the lines of every ``enforce="equation"`` tie a stage claims. A replay
#: of an archive below it refuses such a tie by name.
STAGE_EQUATION_CONSTRAINT_FROM: tuple[int, int, int] = (2, 40, 0)


def archives_stage_equation_constraints(version: "SchemaVersion") -> bool:
    """True iff an archive at opensees-zone ``version`` stores its stage
    blocks' ``equationConstraint`` lines
    (``>= STAGE_EQUATION_CONSTRAINT_FROM``)."""
    return ((version.major, version.minor, version.patch)
            >= STAGE_EQUATION_CONSTRAINT_FROM)


def _read_equation_constraint_rows(
    g: Any, where: str,
) -> tuple[EquationConstraintRecordRO, ...]:
    """The rows of one ``equationConstraint`` group at ``where`` (the
    global one or a stage block's), in write order.

    Raises :class:`MalformedH5Error` on a dataset in place of the group,
    a missing column, an empty group, columns that disagree, a row with no
    retained term, and a DOF below 1 or a zero or non-finite coefficient,
    which no writer stores and OpenSees rejects.
    """
    import h5py
    import numpy as np

    if not isinstance(g, h5py.Group):
        raise MalformedH5Error(f"{where} is a dataset; the writer stores a group.")
    missing = sorted(set(_EQUATION_CONSTRAINT_COLUMNS) - set(g.keys()))
    if missing:
        raise MalformedH5Error(f"{where} lacks the column(s) {missing}.")
    col = {k: _dataset_values(g, k) for k in _EQUATION_CONSTRAINT_COLUMNS}
    cnode = [int(v) for v in col["cnode"]]
    cdof = [int(v) for v in col["cdof"]]
    ccoef = [float(v) for v in col["ccoef"]]
    names = [str(_decode_bytes(v)) for v in col["name"]]
    offsets = [int(v) for v in col["ret_offsets"]]
    rnode = [int(v) for v in col["ret_node"]]
    rdof = [int(v) for v in col["ret_dof"]]
    rcoef = [float(v) for v in col["ret_coef"]]
    n, m = len(cnode), len(rnode)
    if n == 0:
        raise MalformedH5Error(
            f"{where} holds no row; the writer writes the group only "
            "when a line exists.")
    if not (len(cdof) == len(ccoef) == len(names) == n
            and len(offsets) == n + 1 and offsets[0] == 0
            and offsets[-1] == m == len(rdof) == len(rcoef)
            and all(a < b for a, b in zip(offsets, offsets[1:]))):
        raise MalformedH5Error(
            f"{where} columns disagree in length, or a row holds no "
            "retained term.")
    coefs = np.asarray([*ccoef, *rcoef], dtype=np.float64)
    if (not bool(np.all(np.isfinite(coefs))) or bool(np.any(coefs == 0.0))
            or min(cdof + rdof) < 1):
        raise MalformedH5Error(
            f"{where} holds a DOF below 1 or a zero or non-finite "
            "coefficient, which no writer stores.")
    return tuple(
        EquationConstraintRecordRO(
            cnode=cnode[i], cdof=cdof[i], ccoef=ccoef[i],
            retained=tuple(
                (rnode[j], rdof[j], rcoef[j])
                for j in range(offsets[i], offsets[i + 1])),
            name=names[i])
        for i in range(n))


def archives_embedded_rebar(version: "SchemaVersion") -> bool:
    """True iff an archive at opensees-zone ``version`` stores its reinforce
    ties (``>= EMBEDDED_REBAR_FROM``)."""
    return (
        (version.major, version.minor, version.patch) >= EMBEDDED_REBAR_FROM)


#: The first opensees minor whose ``/opensees/program`` ``decl`` column
#: records each call's declaration (A7). Below it the column is
#: ``-1`` throughout, so a ``-1`` there says nothing about the call; and
#: the column is hashed, so a tool comparing a model's ``model_hash``
#: across this boundary sees the archive's one-time change, not corruption.
#: The version alone does not prove the joins are recorded: a ``to_h5``
#: rewrite of an older file is stamped at or above it. Ask
#: :func:`records_program_decl`, which reads the marker.
PROGRAM_DECL_FROM: tuple[int, int, int] = (2, 31, 0)


def records_program_decl(table: "DeclarationTable | None") -> bool:
    """True iff the archive whose :meth:`H5Model.declarations` is
    ``table`` records the declaration of each program call: its
    ``/opensees/decls@program_decl`` is ``"complete"``. False with no
    ``decls`` group, for every file below 2.31.0 (no marker), and for a
    ``to_h5`` rewrite of one (marker ``"absent"``)."""
    return table is not None and table.program_decl == PROGRAM_DECL_COMPLETE



def _read_mp_rows(cons: Any) -> "tuple[list[Any], list[Any], list[Any], list[Any]]":
    """The four MP-constraint buckets of one ``constraints`` group.

    ``cons`` is ``/opensees/constraints`` (the global rows) or a stage's
    ``constraints`` sub-group; both hold the same compound datasets
    (schema 2.7.0). Returns ``(equal_dofs, rigid_links, rigid_diaphragms,
    embedded_nodes)`` as typed records, in write order. A dataset that is
    absent reads as empty: the writer omits an empty bucket.
    """
    from .._internal.typed_records import (
        EmbeddedNodeRecord,
        EqualDOFRecord,
        RigidDiaphragmRecord,
        RigidLinkRecord,
    )

    equal_dofs: "list[EqualDOFRecord]" = []
    rigid_links: "list[RigidLinkRecord]" = []
    rigid_diaphragms: "list[RigidDiaphragmRecord]" = []
    embedded_nodes: "list[EmbeddedNodeRecord]" = []
    if "equalDOF" in cons:
        for row in cons["equalDOF"][:]:
            # equalDOF dofs are a 1-based dof LIST — the
            # compound pads the tail with 0, which is NOT
            # a valid dof.  Trim trailing pads so the
            # public .stages() surface never exposes
            # dof-0 entries (re-write re-pads to the same
            # global-ndf width, so the echo stays stable).
            raw = [int(d) for d in row["dofs"]]
            while raw and raw[-1] == 0:
                raw.pop()
            equal_dofs.append(EqualDOFRecord(
                master=int(row["master"]),
                slave=int(row["slave"]),
                dofs=tuple(raw),
                name=str(_decode_bytes(row["name"])),
            ))
    if "rigidLink" in cons:
        for row in cons["rigidLink"][:]:
            rigid_links.append(RigidLinkRecord(
                kind=str(_decode_bytes(row["kind"])),
                master=int(row["master"]),
                slave=int(row["slave"]),
                name=str(_decode_bytes(row["name"])),
            ))
    if "rigidDiaphragm" in cons:
        for row in cons["rigidDiaphragm"][:]:
            n_slaves = int(row["n_slaves"])
            rigid_diaphragms.append(RigidDiaphragmRecord(
                perp_dir=int(row["perp_dir"]),
                master=int(row["master"]),
                slaves=tuple(
                    int(s) for s in row["slaves"][:n_slaves]
                ),
                name=str(_decode_bytes(row["name"])),
            ))
    if "embeddedNode" in cons:
        for row in cons["embeddedNode"][:]:
            n_args = int(row["n_args"])
            has_kp = bool(int(row["has_stiffness_p"]))
            embedded_nodes.append(EmbeddedNodeRecord(
                ele_tag=int(row["ele_tag"]),
                cnode=int(row["cnode"]),
                args=tuple(
                    int(a) for a in row["args"][:n_args]
                ),
                stiffness=float(row["stiffness"]),
                stiffness_p=(
                    float(row["stiffness_p"]) if has_kp
                    else None
                ),
                rotational=bool(int(row["rotational"])),
                pressure=bool(int(row["pressure"])),
                name=str(_decode_bytes(row["name"])),
            ))
    return equal_dofs, rigid_links, rigid_diaphragms, embedded_nodes

def _initial_stress_param_tags(
    grp: Any, where: str,
) -> "tuple[tuple[int, int, int], ...]":
    """The ``param_tags`` of each ``stress_NNN`` child of ``grp``, in name
    order; ``()`` when none carries one (an archive below
    :data:`PARAM_TAGS_FROM`). Some but not all refuses."""
    out: "list[tuple[int, int, int]]" = []
    names = sorted(grp)
    for name in names:
        attrs = _attrs_as_dict(grp[name])
        if "param_tags" not in attrs:
            continue
        tags = tuple(int(t) for t in attrs["param_tags"])
        if len(tags) != 3:
            raise MalformedH5Error(
                f"{where}/{name}@param_tags holds {len(tags)} tags; an "
                "initial stress has three (XX, YY, ZZ).")
        out.append((tags[0], tags[1], tags[2]))
    if out and len(out) != len(names):
        raise MalformedH5Error(
            f"{where}: {len(out)} of {len(names)} stress_NNN groups carry "
            "param_tags; a 2.27.0 writer stores them on every record.")
    return tuple(out)


def _param_rows(
    groups: "Sequence[tuple[str, Any]]", where: str,
) -> "tuple[tuple[tuple[int, int], ...], ...]":
    """The ``param_tags`` ``(rank, pid)`` rows of each flip or update
    group, in order; ``()`` when none carries them. Some but not all, or
    rows naming more than one tag, refuses. A zero-row run is a record
    that wrote no flip (a rewritten pre-2.27 record whose target holds no
    element); the replay checks it still resolves none."""
    out: "list[tuple[tuple[int, int], ...]]" = []
    for name, g in groups:
        if "param_tags" not in g:
            continue
        data = g["param_tags"][:]
        rows = tuple((int(r[0]), int(r[1])) for r in data)
        if rows and len({pid for _r, pid in rows}) != 1:
            raise MalformedH5Error(
                f"{where}/{name}/param_tags rows {rows!r} do not name one "
                "parameter tag.")
        out.append(rows)
    if out and len(out) != len(groups):
        raise MalformedH5Error(
            f"{where}: {len(out)} of {len(groups)} groups carry param_tags; "
            "a 2.27.0 writer stores them on every record.")
    return tuple(out)


def read_spatial_ndm(
    meta: "Mapping[str, Any]", f: Any, *, coords: Any,
) -> int:
    """Return the model's spatial ndm from a ``/meta`` attribute mapping (#1291).

    A file written at neutral ``2.34.0`` or later carries the
    ``ops.model`` ndm in ``/meta/ndm`` and is read as-is: a missing
    attribute is a malformed file, not a case to guess.  An older file
    stamped the mesh dimension instead; :func:`_salvage_pre_spatial_ndm`
    recovers the spatial ndm from the transforms under ``f["opensees"]``
    or refuses (#1358).  ``0`` is the broker-only "undeclared" sentinel
    and comes back as-is; callers that need a dimension refuse it.

    ``meta`` is the attribute mapping (``H5Model.meta()`` or an h5py
    ``attrs``); ``f`` is the group holding ``opensees/``; ``coords`` is
    the model's ``(N, 3)`` node coordinates (an array, an h5py dataset,
    or a zero-argument callable returning one), which the salvage never
    truncates.  Only the salvage reads them: a reader whose file may
    carry no ``/nodes`` passes a loader that raises, so a trusted stamp
    never needs coordinates and a salvage never runs without them.

    A bridge-only file (``H5Emitter`` with no broker neutral zone) carries
    a per-zone ``opensees_schema_version`` and no neutral stamp; its
    ``/meta/ndm`` is the bridge's own ``ops.model`` ndm, so it is read
    as-is too.  Its envelope ``schema_version`` repeats the opensees
    version, and borrowing that as a neutral version would misfile it as
    a pre-2.34.0 neutral file (#1389).  The envelope stands in for the
    neutral version only on a true single-stamp legacy file, one with no
    per-zone key at all (ADR 0023).
    """
    if (
        read_zone_version(meta, NEUTRAL, envelope_fallback=False) is None
        and read_zone_version(meta, OPENSEES, envelope_fallback=False)
        is not None
    ):
        return _trusted_meta_ndm(meta, "bridge-only file, no neutral zone")
    version = read_zone_version(meta, NEUTRAL)
    if version is not None and (
        (version.major, version.minor, version.patch)
        >= META_NDM_IS_SPATIAL_FROM
    ):
        return _trusted_meta_ndm(meta, f"neutral_schema_version={version}")
    return _salvage_pre_spatial_ndm(int(meta.get("ndm", 0)), f, coords)


def _trusted_meta_ndm(meta: "Mapping[str, Any]", why: str) -> int:
    """``/meta/ndm`` of a file whose stamp is the ``ops.model`` ndm."""
    try:
        return int(meta["ndm"])
    except KeyError as exc:
        raise MalformedH5Error(
            f"/meta/ndm is missing ({why}); the writer always stamps the "
            "ops.model ndm."
        ) from exc


def _salvage_pre_spatial_ndm(stamp: int, f: Any, coords: Any) -> int:
    """The spatial ndm of a file older than ``META_NDM_IS_SPATIAL_FROM``.

    ``stamp`` is that file's ``/meta/ndm``: the highest element
    dimension of the mesh, a lower bound on the spatial ndm.  The
    evidence is the width of each ``per_element_vecxz`` (one row per
    emitted ``geomTransf``, holding exactly the vector it emitted):

    * ``0`` — a ``geomTransf`` with no vecxz.  Only a 2-D bridge emits
      one (since opensees 2.5.0, a0107165); every 3-D ``geomTransf``
      carries a vecxz.  The file is 2-D (#1358).
    * ``3`` — a 3-D bridge, or a 2-D one that passed an explicit or
      orientation-derived vecxz before 47c49319 (``orientation=``) and
      #1212 (``vecxz=``) refused it.  The width cannot tell those apart,
      and it widens without dropping a coordinate, so the salvage lifts
      the stamp to 3, as #1300 did.

    Width ``0`` beside width ``3``, or beside a 3-D mesh stamp, is a
    conflict; any other width was never written.  Both refuse.  The
    result must not drop a coordinate: when the nodes use a column at
    or past it, the reader refuses rather than truncate them.
    """
    widths = _vecxz_widths(f)
    unknown = widths - {0, 3}
    if unknown:
        raise MalformedH5Error(
            f"/opensees/transforms: per_element_vecxz width(s) "
            f"{sorted(unknown)}; a bridge writes 0 (2-D) or 3 (3-D)."
        )
    if 0 in widths:
        if 3 in widths or stamp > 2:
            raise MalformedH5Error(
                "cannot salvage /meta/ndm from a file older than neutral "
                f"{'.'.join(map(str, META_NDM_IS_SPATIAL_FROM))}: the "
                f"evidence is in conflict (mesh-dimension stamp {stamp}, "
                f"vecxz widths {sorted(widths)}); a 2-D geomTransf has no "
                "vecxz, a 3-D one always has one."
            )
        ndm = 2
    elif 3 in widths:
        ndm = max(stamp, 3)
    else:
        ndm = stamp
    if callable(coords):
        coords = coords()
    _refuse_dropped_coords(ndm, coords, stamp, widths)
    return ndm


def _vecxz_widths(f: Any) -> "set[int]":
    """The ``per_element_vecxz`` widths under ``/opensees/transforms``."""
    if "opensees" not in f or "transforms" not in f["opensees"]:
        return set()
    widths: set[int] = set()
    for tname, g in f["opensees/transforms"].items():
        if "per_element_vecxz" not in g:
            raise MalformedH5Error(
                f"/opensees/transforms/{tname}: no per_element_vecxz; "
                "every geomTransf the bridge writes carries one."
            )
        shape = g["per_element_vecxz"].shape
        if len(shape) != 2:
            raise MalformedH5Error(
                f"/opensees/transforms/{tname}/per_element_vecxz has "
                f"shape {shape}; the bridge writes (N, width)."
            )
        widths.add(int(shape[1]))
    return widths


#: Coordinates within this fraction of the model's extent of zero are
#: float noise, not a dimension (a planar Gmsh model can carry ~1e-17).
_DROPPED_COORD_RTOL: float = 1e-9


def _refuse_dropped_coords(
    ndm: int, coords: Any, stamp: int, widths: "set[int]",
) -> None:
    """Refuse a salvaged ``ndm`` that would truncate a non-zero coordinate."""
    import numpy as np

    xyz = np.asarray(coords, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[0] == 0 or ndm >= xyz.shape[1]:
        return
    scale = float(np.abs(xyz).max())
    dropped = np.abs(xyz[:, ndm:]).max(axis=0)
    used = [ndm + i for i, v in enumerate(dropped) if v > _DROPPED_COORD_RTOL * scale]
    if used:
        axes = ", ".join("xyz"[c] for c in used)
        raise MalformedH5Error(
            "cannot salvage /meta/ndm from a file older than neutral "
            f"{'.'.join(map(str, META_NDM_IS_SPATIAL_FROM))}: the evidence "
            f"(mesh-dimension stamp {stamp}, vecxz widths {sorted(widths)}) "
            f"resolves ndm={ndm}, which would drop the non-zero {axes} "
            "node coordinates. Refusing rather than guessing the dimension."
        )


def _recorder_group_order(name: str) -> "tuple[int, str]":
    """Sort key recovering recorder emit order from group names.

    ``recorder_name`` is ``{kind}_{idx}`` with an UNPADDED idx, so a
    plain alphabetical sort scrambles mixed kinds (``Element_1`` before
    ``Node_0``) and double digits (``Node_10`` before ``Node_2``).  The
    numeric suffix IS the emit index; the name breaks ties for foreign
    files without one.
    """
    head, _, tail = name.rpartition("_")
    if head and tail.isdigit():
        return (int(tail), name)
    return (0, name)


def _attrs_as_dict(group: Any) -> dict[str, Any]:
    """Convert an h5py attrs view to a plain dict, decoding bytes."""
    out: dict[str, Any] = {}
    for key, value in group.attrs.items():
        out[key] = _decode_bytes(value)
    return out


#: ``/opensees/materials/{family}`` -> the ``decls`` tag kind of its rows.
_MATERIAL_KINDS: dict[str, str] = {
    "uniaxial": "uniaxialMaterial",
    "nd": "nDMaterial",
}


def _rayleigh_tail_as_floats(
    args: "Sequence[int | float | str]", *, where: str,
) -> tuple[int | float | str, ...]:
    """Return a region's args with the four ``-rayleigh`` coefficients as floats.

    The bridge writes ``region $tag -ele ... -rayleigh αM βK βK0 βKc``
    with float coefficients, and ``_write_param_array`` stores every
    numeric slot as float64, so :meth:`H5Model._read_param_array`
    recovers a whole-valued one (``0.0``) as an int. A replayed deck
    would then render ``0`` where the bridge wrote ``0.0``; the
    coefficients are floats by construction, so cast them back. A
    ``-rayleigh`` not followed by four numbers raises
    :class:`MalformedH5Error` naming ``where``.
    """
    out = list(args)
    for k, a in enumerate(out):
        if a != "-rayleigh":
            continue
        tail = out[k + 1:k + 5]
        if len(tail) < 4 or any(isinstance(v, str) for v in tail):
            raise MalformedH5Error(
                f"{where}: -rayleigh must be followed by four coefficients "
                f"(alphaM betaK betaK0 betaKc); got {tuple(tail)!r}."
            )
        for j in range(k + 1, k + 5):
            out[j] = float(out[j])
        break
    return tuple(out)


def _is_nan(value: Any) -> bool:
    """Return ``True`` iff ``value`` is a NaN (used to strip the
    schema's NaN padding: the ``forces`` slots of typed
    :class:`PatternRecord` loads, and Fiber ``coords`` / ``line``)."""
    try:
        return bool(value != value)
    except Exception:
        return False


#: Coordinates each Fiber ``patch`` / ``layer`` kind takes (the
#: schema's Fiber section). The writer pads ``coords`` to 8 and
#: ``line`` to 6 with NaN; a circ layer's two angles are optional.
_PATCH_COORD_ARITY = {"rect": 4, "quad": 8, "circ": 6}
_LAYER_LINE_ARITY = {"straight": 4, "circ": 4}


def _strip_nan_pad(values: "list[float]", arity: int) -> "list[float]":
    """Drop the writer's trailing NaN padding from a ``patches/coords``
    or ``layers/line`` row, never below the kind's ``arity``: a NaN among
    the real coordinates is a bad value, and stays for the emitters'
    non-finite guard (#1356) to refuse."""
    n = len(values)
    while n > arity and _is_nan(values[n - 1]):
        n -= 1
    return values[:n]


def _parse_repr(s: str) -> int | float | str:
    """Reverse ``repr(v)`` for the limited (int / float / str) value
    set the ``element_loads`` writer stores.

    Used by the typed pattern accessor; for tokens the writer left as
    a real string (``"-type"`` / ``"-ele"`` flags), ``s`` is just the
    string and we keep it as-is.
    """
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        pass
    # Strip surrounding repr-style quotes if present.
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        return s[1:-1]
    return s


#: First opensees-zone version whose writer stores an array past the HDF5
#: attribute limit as a dataset of the same name: a ``params`` /
#: ``params_str`` pair and a declared recorder's ``ids``. No file below it
#: holds one, so the reader refuses a dataset form there.
LARGE_ARRAY_DATASETS_FROM: tuple[int, int, int] = (2, 34, 0)


def _dataset_values(g: Any, key: str) -> Any:
    """The values of dataset ``g[key]``; :class:`MalformedH5Error` when
    ``key`` names a group."""
    import h5py

    node = g[key]
    if not isinstance(node, h5py.Dataset):
        raise MalformedH5Error(
            f"{g.name}/{key} is a group; the writer stores a dataset there.")
    return node[()]


def _decode_strs(raw: Any) -> list[str]:
    return [item.decode("utf-8", "replace") if isinstance(item, bytes)
            else str(item) for item in raw]


def param_array_slots(
    g: Any, key: str,
) -> "tuple[Any, list[str], bool]":
    """Read the ``{key}`` / ``{key}_str`` pair
    :func:`~apeGmsh.opensees.emitter._h5_write._write_param_array` wrote.

    Returns ``(nums, strs, as_dataset)``: the float64 slots, the string
    slots (empty when the pair has no ``{key}_str``) and whether the pair
    was read from datasets (the opensees 2.34.0 form of an array past the
    attribute limit, #2404). An absent pair reads as no slots. A pair split
    across the two forms, or a key present in both, raises
    :class:`MalformedH5Error`: the writer switches the pair together.
    """
    import numpy as np

    skey = f"{key}_str"
    in_attrs = [k for k in (key, skey) if k in g.attrs]
    in_group = [k for k in (key, skey) if k in g]
    if in_attrs and in_group:
        raise MalformedH5Error(
            f"{g.name}: {in_attrs} are attributes and {in_group} datasets; "
            "the writer stores the params pair in one form.")
    if in_group:
        if key not in g:
            raise MalformedH5Error(
                f"{g.name}/{skey} is a dataset with no {key!r} beside it.")
        nums = np.asarray(_dataset_values(g, key), dtype=np.float64)
        strs = (_decode_strs(_dataset_values(g, skey)) if skey in g else [])
        return nums, strs, True
    if key not in g.attrs:
        return np.empty(0, dtype=np.float64), [], False
    nums = np.asarray(g.attrs[key], dtype=np.float64)
    strs = _decode_strs(g.attrs[skey]) if skey in g.attrs else []
    return nums, strs, False


def _as_seq(value: Any) -> "list[Any]":
    """Coerce an h5py attr to a list (passes through tuples / lists /
    arrays; wraps scalars in a one-element list)."""
    import numpy as np

    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, np.ndarray):
        return list(value)
    return [value]


def _attr_or_none(value: Any, cast: Any) -> Any:
    """Return ``cast(value)`` if ``value`` is truthy / present, else
    ``None``.

    The H5 emitter writes ``None`` attrs as empty strings (per
    ``_set_attr``); the typed reader should recover ``None`` so the
    typed-record discriminators round-trip.
    """
    if value is None:
        return None
    if isinstance(value, str) and value == "":
        return None
    try:
        return cast(value)
    except (TypeError, ValueError):
        return None


def _decode_bytes(v: Any) -> Any:
    """Decode bytes / arrays-of-bytes to UTF-8 strings. Leave others alone."""
    if isinstance(v, bytes):
        return v.decode("utf-8", errors="replace")
    # h5py sometimes returns 0-D arrays for scalar string attrs.
    try:
        import numpy as np
        if isinstance(v, np.ndarray) and v.dtype.kind in ("O", "S"):
            if v.shape == ():
                item = v.item()
                if isinstance(item, bytes):
                    return item.decode("utf-8", errors="replace")
                return item
    except ImportError:  # pragma: no cover  - numpy is a hard dep
        pass
    return v


# Re-exported from `.._element_capabilities` so the writer
# (`H5Emitter.add_oriented_elements`) and this reader share ONE
# definition of the transf-slot lookup (ADR 0018 INV-3).  Existing
# import path `from apeGmsh.opensees.emitter.h5_reader import
# _transf_arg_tail_index, _FORCE_DISP_BEAMS` is preserved.
from .._element_capabilities import _FORCE_DISP_BEAMS, _transf_arg_tail_index  # noqa: F401,E402


# Re-export under the builtin name shadow so users can write
# ``h5_reader.open(...)``. Keep ``builtins.open`` accessible via a
# different alias inside this module if ever needed.
_ = builtins.open  # silence linters about the shadow
