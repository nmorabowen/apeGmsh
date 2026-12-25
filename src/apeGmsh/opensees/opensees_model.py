"""
``OpenSeesModel`` — read-side broker for one ``model.h5`` archive.

ADR 0019 introduces a third role on the OpenSees side that is
distinct from both :class:`apeSees` (full bridge, write-only) and
:class:`ModelData` (vanilla side-feeder, orientation-only).
:class:`OpenSeesModel` reads an archived ``model.h5`` into a frozen
Python object carrying typed record collections and an embedded
:class:`FEMData`.

Surface (per ADR 0019 §Decision):

.. code-block:: python

    om = OpenSeesModel.from_h5(path)                # rehydrate
    om.to_h5(path)                                   # round-trip
    om.build(target)                                 # re-emit:
                                                     # 'tcl' | 'py' | 'live' | 'h5'

    om.fem                                           # embedded FEMData
    om.materials() / om.sections() / om.transforms() / om.beam_integration()
    om.time_series() / om.patterns() / om.recorders() / om.cuts() / om.sweeps()

    om.lineage                                       # ADR 0021 lineage chain
    om.snapshot_id                                   # composite model hash

Invariants honored
==================

**INV-1.**  :class:`apeSees` does NOT gain ``from_h5`` — the read side
lives in *this* class.  Importing :mod:`apeGmsh.opensees.apesees`
never reaches this module.

**INV-2.**  :class:`OpenSeesModel` is not a unification of
:class:`apeSees` and :class:`ModelData`.  Three roles, three classes;
the write-side asymmetry (full bridge vs orientation-only enrichment)
stays.  This class is read-mostly; :meth:`build` re-emits the
rehydrated record graph but introduces no new mutable surface.

**INV-3.**  No ``h5py`` write surface on this class.  :meth:`to_h5`
delegates to :func:`apeGmsh.opensees._internal.compose._compose_model_h5`,
which owns the schema authority.  Enforced by an AST scan in the
companion test suite.

**INV-4.**  :class:`FEMData` is lazy-imported.  Import-time graph for
:mod:`apeGmsh.opensees` gains no eager edge to
:mod:`apeGmsh.mesh`; the embedded ``FEMData`` is bound inside
:meth:`from_h5`.

**INV-5.**  ``build(target)`` replays the tags the archive stores and
allocates none of its own.  A tag is written once, by the bridge's
build, and the archive keeps it (ADR 0114 D4, which supersedes ADR
0019 INV-5), so the replayed deck carries the same tags as the build
that wrote the archive, with no masking.  Since opensees 2.27.0 (K1-8)
that includes every ``parameter`` tag (initial stress, absorbing flip,
``s.update_parameter``), and since 2.29.0 (K2b) every reinforce tie.
Three waived replay paths still re-derive tags, each for an older
archive only, behind a version check in ``compose.py``: the reinforce
ties of an archive below 2.29.0, and the initial-stress and staged
parameters of one below 2.27.0; each is waived on
``tests/opensees/contract/tag_law_ledger.txt`` and pinned to the
forward deck's tags by ``test_tag_law_replay_pins.py``.

See also
========

- :doc:`/architecture/decisions/0019-opensees-model-read-side-broker`
- :doc:`/architecture/decisions/0114-the-archive-is-the-program`
- :doc:`/architecture/decisions/0018-modeldata-vanilla-opensees-enrichment`
- :doc:`/architecture/decisions/0011-h5-as-fourth-emit-target`
- :doc:`/architecture/decisions/0020-results-carries-opensees-model`
- :doc:`/architecture/decisions/0021-lineage-chain-replaces-snapshot-id`
- :mod:`apeGmsh.opensees._internal.typed_records` — the record types
  this class exposes through its accessors.
- :mod:`apeGmsh.opensees._internal.compose` — the single composer +
  the new ``_replay_into`` helper used by :meth:`build`.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Callable, Iterable, Literal, Mapping, Sequence

import numpy as np

from ._internal._combinations_h5 import (
    Combination,
    CombinationsZone,
    read_combinations,
)
from ._internal.lineage import Lineage
from .emitter.caps import (
    REQUIRES_TOKENS,
    SolveStamp,
    binding_systems,
    flat_requires,
    is_mpi_system,
)
from ._internal.typed_records import (
    BeamIntegrationRecord,
    DampingObjectRecord,
    ElementRecord,
    FixRecord,
    MassRecord,
    MaterialRecord,
    PatternRecord,
    RecorderRecord,
    RegionRecord,
    SectionComplexRecord,
    SectionSimpleRecord,
    TimeSeriesRecord,
    TransformRecord,
)

if TYPE_CHECKING:  # pragma: no cover - import for type checkers only
    from apeGmsh.assess import AssessmentReport
    from apeGmsh.cuts import SectionCutDef, SectionSweepDef
    from apeGmsh.mesh.FEMData import FEMData
    from apeGmsh.results.Results import Results

    from ._internal.build.records import InitialStressRecord
    from ._internal.compose import _ReplayOrder
    from ._target import BackendInfo, TargetMode
    from .emitter.h5 import H5Emitter
    from .emitter.py import PyEmitter
    from .emitter.tcl import TclEmitter


__all__ = ["OpenSeesModel"]


def _fixes_at_node_width(
    fixes: "Sequence[FixRecord]",
    nodes_ndf: "Mapping[int, int]",
    store: str,
) -> "tuple[FixRecord, ...]":
    """Cut each envelope-wide ``fix`` row back to its node's ndf.

    The writer pads every row to the ``ops.model`` envelope (a fixed-width
    compound), so a 2-DOF node under ``ndf=3`` reads back ``(1, 1, 0)``
    while the bridge emitted ``fix n 1 1``. ``nodes_ndf`` is the per-node
    ndf the deck emitted (``/opensees/nodes_ndf``, every broker node). An
    archive without one (empty map: pre-2.14.0, no neutral fallback)
    replays every node at the envelope, so its rows already match. With a
    map, a fixed node it lacks, a row narrower than the node, or a set flag
    past the node's ndf is a corrupt archive and raises.
    """
    if not nodes_ndf:
        return tuple(fixes)
    from .emitter.h5_reader import MalformedH5Error

    out: list[FixRecord] = []
    for rec in fixes:
        tag = int(rec.tag)
        if tag not in nodes_ndf:
            raise MalformedH5Error(
                f"{store}: node {tag} is fixed but /opensees/nodes_ndf has "
                "no ndf for it, so the row's width cannot be recovered."
            )
        width = int(nodes_ndf[tag])
        if len(rec.dofs) < width or any(int(d) for d in rec.dofs[width:]):
            raise MalformedH5Error(
                f"{store}: node {tag} has ndf {width} but its fix row is "
                f"{tuple(rec.dofs)!r}; only zero padding may follow the "
                "node's own DOFs."
            )
        out.append(replace(rec, dofs=tuple(rec.dofs[:width])))
    return tuple(out)


def _fem_element_arity(fem: Any) -> dict[int, int]:
    """``{FEM element id: node count}`` over every element group of
    ``fem``: the connectivity width a fanned-out element row was emitted
    with (K R1b-S2, the dry run of :meth:`OpenSeesModel._load_elements`)."""
    out: dict[int, int] = {}
    for group in fem.elements:
        width = int(group.connectivity.shape[1])
        out.update(dict.fromkeys((int(e) for e in group.ids), width))
    return out


def _equation_constraint_records(declarations: Any) -> "tuple[Any, ...]":
    """The archive's ``apeSees.equation_constraint`` rows, in call order.

    Each row's declaration has a ``/opensees/decl_params`` entry (the only
    record of the row in an archive below opensees 2.35.0, which stores no
    ``equationConstraint`` line; the reader checks the stored rows against
    it from that minor on)
    (K1-7, opensees 2.26.0): an ``EquationConstraintRecord`` with ``cnode``,
    ``cdof``, ``ccoef`` and ``retained``. Each is re-validated by
    ``make_equation_constraint_record``. A declaration whose entry is
    missing or does not read as that record raises: replay never
    drops the tie silently.
    """
    if declarations is None:
        # No /opensees/decls: the archive cannot say whether it had rows,
        # so the replay goes ahead and says so rather than refusing a file
        # that is otherwise readable.
        import warnings

        from ._internal._stacklevel import _stacklevel_outside_package
        from .emitter.h5 import H5LedgerWarning
        warnings.warn(
            "model.h5: the archive has no /opensees/decls (it predates "
            "opensees 2.25.0, or no bridge emit wrote it), so replay cannot "
            "verify apeSees.equation_constraint rows: a deck rebuilt from it "
            "omits any the model had.",
            H5LedgerWarning,
            stacklevel=_stacklevel_outside_package(),
        )
        return ()
    from ._internal.build.records import make_equation_constraint_record
    from .emitter.h5_reader import MalformedH5Error

    fields = {"cnode", "cdof", "ccoef", "retained"}
    out = []
    for i, decl in enumerate(declarations.decls):
        if decl.family != "equation_constraint":
            continue
        rows = declarations.params.get(i, ())
        if (len(rows) != 1 or rows[0].type != "EquationConstraintRecord"
                or set(rows[0].params) != fields):
            raise MalformedH5Error(
                f"/opensees/decls: equation_constraint {decl.key!r} has no "
                "readable EquationConstraintRecord row in "
                "/opensees/decl_params (an archive below opensees 2.26.0 "
                "stores none), so a replayed deck would drop the tie. "
                f"Found {[(r.type, sorted(r.params)) for r in rows]!r}."
            )
        p = rows[0].params
        out.append(make_equation_constraint_record(
            p["cnode"], p["cdof"], p["ccoef"], p["retained"]))
    return tuple(out)


def _user_equation_count(declarations: Any) -> int:
    """The number of ``apeSees.equation_constraint`` declarations."""
    if declarations is None:
        return 0
    return sum(1 for d in declarations.decls
               if d.family == "equation_constraint")


def _equation_rows(
    model: Any, program: "Sequence[Any]", declarations: Any,
) -> "tuple[tuple[int | None, Any], ...]":
    """The archive's global ``equationConstraint`` lines as ``(emit index,
    row)`` pairs, in emit order.

    From opensees 2.35.0 they are the stored rows
    (:meth:`H5Model.equation_constraints`): every line the global pass
    wrote, the ``enforce="equation"`` ties' and then the
    ``apeSees.equation_constraint`` rows (the bridge writes those last in
    its MP pass). The last ``K`` rows must equal the ``K`` user rows'
    ``/opensees/decl_params`` records, else :class:`MalformedH5Error`
    (an archive with no ``/opensees/decls`` has none to check).

    Below 2.35.0 the archive stores no line: a tie's are lost (the replay
    refuses it, :func:`~._internal.compose.refuse_unreplayable_streams`)
    and the user rows are their ``decl_params`` records, joined to the
    last ``K`` global ``equationConstraint`` calls of the program (the
    bridge's order); a file with no program keeps them unjoined (``None``).
    """
    from .emitter.h5_reader import (
        EquationConstraintRecordRO,
        MalformedH5Error,
        archives_equation_constraints,
    )

    # Read first: it refuses the store in a file below 2.35.0.
    stored = model.equation_constraints()
    if archives_equation_constraints(model.opensees_zone_version()):
        # No /opensees/decls (a rewrite of a file below 2.25.0): the rows
        # are every line the source carried, so there is nothing to check.
        users = (_equation_constraint_records(declarations)
                 if declarations is not None else ())
        tail = stored[len(stored) - len(users):] if users else ()
        if len(users) > len(stored) or any(
                (r.cnode, r.cdof, r.ccoef, r.retained)
                != (u.cnode, u.cdof, u.ccoef, u.retained)
                for r, u in zip(tail, users)):
            raise MalformedH5Error(
                "/opensees/constraints/equationConstraint: its last "
                f"{len(users)} row(s) are not the archive's "
                f"{len(users)} apeSees.equation_constraint row(s) in "
                "/opensees/decl_params; the two disagree.")
        indices = (_emit_indices(program, "equationConstraint", len(stored))
                   if program else None)
        return tuple(
            (indices[i] if indices is not None else None, row)
            for i, row in enumerate(stored))
    # No /opensees/decls (below 2.25.0): nothing to join. The deck targets
    # say so when they build (:meth:`OpenSeesModel._populate_emitter`), not
    # every reader that opens the file.
    users = (_equation_constraint_records(declarations)
             if declarations is not None else ())
    if not users:
        return ()
    calls = [run.first + k for run in program
             if run.method == "equationConstraint" and int(run.stage) == -1
             for k in range(int(run.count))]
    if program and len(calls) < len(users):
        raise MalformedH5Error(
            f"/opensees/program holds {len(calls)} global equationConstraint "
            f"call(s), fewer than the archive's {len(users)} "
            "apeSees.equation_constraint row(s).")
    at = calls[len(calls) - len(users):] if program else [None] * len(users)
    return tuple(
        (i, EquationConstraintRecordRO(
            cnode=u.cnode, cdof=u.cdof, ccoef=u.ccoef, retained=u.retained))
        for i, u in zip(at, users))


def _link_user_equation_calls(
    program: "Sequence[Any]", k: int,
) -> "tuple[Any, ...]":
    """``program`` with its last ``k`` global ``equationConstraint`` calls
    linked to rows ``0 .. k-1`` of the opensees 2.35.0 store.

    The ``to_h5`` rewrite of an archive below 2.35.0 stores its ``k``
    ``apeSees.equation_constraint`` rows (:func:`_equation_rows`), and the
    echoed program must say which call wrote each, as a 2.35 writer's
    does. Those calls are the source's last ``k`` (the bridge writes the
    user rows last), each in a run of its own; a tie's calls stay
    unlinked, since the source stores no line for them.
    """
    from .emitter.h5_reader import ProgramRun
    from .emitter.verbs import VERBS

    if not k:
        return tuple(program)
    store = VERBS["equationConstraint"].store.partition("|")[0]
    total = sum(int(r.count) for r in program
                if r.method == "equationConstraint" and int(r.stage) == -1)
    if total < k:
        raise ValueError(
            f"_link_user_equation_calls: {total} global equationConstraint "
            f"call(s) for {k} user row(s).")
    out: "list[Any]" = []
    seen = 0
    for run in program:
        if run.method != "equationConstraint" or int(run.stage) != -1:
            out.append(run)
            continue
        if run.store:
            raise ValueError(
                "_link_user_equation_calls: the program already links an "
                "equationConstraint call to a store; it is no pre-2.35 file.")
        for j in range(int(run.count)):
            user_row = seen - (total - k)
            seen += 1
            out.append(ProgramRun(
                first=int(run.first) + j, count=1, method=run.method,
                store=store if user_row >= 0 else "",
                row=user_row if user_row >= 0 else -1,
                stage=-1, decl=int(run.decl)))
    return tuple(out)


#: The ``/opensees/constraints`` datasets of :meth:`H5Model.mp_constraints`,
#: each with the verb that wrote it, in the bridge's fixed kind order
#: (``emit_mp_constraints``), which a file with no program falls back to.
#: The ``equationConstraint`` lines (opensees 2.35.0,
#: :func:`_equation_rows`) join them by emit index.
_MP_BUCKETS = ("equalDOF", "rigidLink", "rigidDiaphragm", "embeddedNode")
_MP_KIND_ORDER = ("rigidLink", "equalDOF", "rigidDiaphragm", "embeddedNode")


def _emit_indices(
    program: "Sequence[Any]", method: str, n: int,
) -> "list[int]":
    """``[emit_index_of(program, method, i) for i in range(n)]`` (global
    stage), in one pass over ``program`` instead of one per row.

    :func:`~.emitter.h5_reader.emit_index_of` scans every run for each
    row, which is quadratic when each constraint is its own call: 50,001
    ``equalDOF`` rows cost minutes in :meth:`OpenSeesModel.from_h5`
    (#2544). The first run that covers a row wins, as there (a later one
    is a partition replica); a row no run covers is handed to
    ``emit_index_of`` so it raises the same ``LookupError``.
    """
    from .emitter.h5_reader import emit_index_of

    first: "dict[int, int]" = {}
    for run in program:
        if run.method != method or run.stage != -1 or run.row < 0:
            continue
        for k in range(min(run.count, max(0, n - run.row))):
            first.setdefault(run.row + k, run.first + k)
    return [first[i] if i in first else emit_index_of(program, method, i)
            for i in range(n)]


def _mp_rows_in_bridge_order(
    buckets: "Sequence[Sequence[Any]]", program: "Sequence[Any]",
    equation_rows: "Sequence[tuple[int | None, Any]]" = (),
) -> "tuple[tuple[int | None, Any], ...]":
    """The global MP rows as ``(emit index, row)`` pairs, in the order the
    bridge emitted them (#2405).

    ``buckets`` is :meth:`H5Model.mp_constraints` (the :data:`_MP_BUCKETS`
    order) and ``equation_rows`` the :func:`_equation_rows` pairs. With a ``/opensees/program`` each row is joined to the call
    that wrote it, and a row no call wrote raises (``LookupError``);
    without one (below opensees 2.23.0, or a model made from the
    emitter's buffers) the index is ``None`` and the rows keep the
    bridge's fixed kind order.
    """
    by_verb = dict(zip(_MP_BUCKETS, buckets, strict=True))
    rows: "list[tuple[int | None, Any]]" = []
    for verb in _MP_KIND_ORDER:
        indices = (_emit_indices(program, verb, len(by_verb[verb]))
                   if program else None)
        for i, row in enumerate(by_verb[verb]):
            rows.append((indices[i] if indices is not None else None, row))
    # Without a program the lines go last: the user rows are, and a
    # tie's position among the other kinds is not recorded.
    rows.extend(equation_rows)
    if program:
        rows.sort(key=lambda it: int(it[0] or 0))
    return tuple(rows)


def _materials_in_emit_order(
    recs: "Sequence[MaterialRecord]",
    method: str,
    program: "Sequence[Any]",
    declarations: Any,
) -> "tuple[MaterialRecord, ...]":
    """``recs`` in the order the bridge emitted them (#1814).

    The store keys each record by ``{type}_{tag}`` and HDF5 iterates the
    group by name, so the read order puts ``Parallel_3`` before
    ``Steel01_1``. A deck needs every wrapper after the materials it
    references, which the bridge's ``topological_order`` guarantees and
    ``/opensees/program`` records. Each ``method`` call there names its
    declaration (opensees 2.31.0, A7), and ``/opensees/decls/tags`` names
    that declaration's tag, so a record's emit index is the first call of
    its declaration (a partition replica repeats the ``(stage, row)`` of
    its first capture and is skipped).

    A record no call joins to (a material a side pass mints with no
    declaration, ``decl = -1``) follows the joined ones, in tag order:
    no declared material can reference it, since it did not exist when
    the declaration was made.

    An archive that records no joins (below 2.31.0, or a rewrite of one)
    falls back to tag order. The bridge mints a material's tag when it
    is registered, and a wrapper is registered after its members unless
    the user ``register``-ed the wrapper first (P11); that one case has
    no order to recover on such a file.
    """
    from .emitter.h5_reader import records_program_decl

    if not records_program_decl(declarations):
        return tuple(sorted(recs, key=lambda r: int(r.tag)))
    tags_of: dict[int, list[int]] = {}
    for kind, first, count, decl in declarations.tags:
        if kind == method:
            tags_of.setdefault(int(decl), []).extend(
                range(int(first), int(first) + int(count)))
    emit_of_tag: dict[int, int] = {}
    calls_of_decl: dict[int, int] = {}
    seen_rows: set[tuple[int, int]] = set()
    for run in program:
        if run.method != method or run.decl < 0:
            continue
        for i in range(run.count):
            key = (int(run.stage), int(run.row) + i)
            if key in seen_rows:
                continue
            seen_rows.add(key)
            k = calls_of_decl.get(run.decl, 0)
            calls_of_decl[run.decl] = k + 1
            tags = tags_of.get(int(run.decl), [])
            if k < len(tags):
                emit_of_tag.setdefault(tags[k], int(run.first) + i)

    def _key(rec: MaterialRecord) -> tuple[int, int]:
        emit = emit_of_tag.get(int(rec.tag))
        return (0, emit) if emit is not None else (1, int(rec.tag))

    return tuple(sorted(recs, key=_key))


# Type alias for the read-side section discriminated union.
SectionRecord = SectionSimpleRecord | SectionComplexRecord


class _WeakReferenceable:
    """Gives :class:`OpenSeesModel` a ``__weakref__`` slot (#2931).

    ``@dataclass(slots=True)`` leaves it out, and ``weakref_slot=True``
    needs Python 3.11. A base class keeps the broker slotted (no
    ``__dict__``) while consumers such as the results-side plane-recovery
    cache tie an entry's lifetime to the model with ``weakref.finalize``.
    """

    __slots__ = ("__weakref__",)


@dataclass(frozen=True, slots=True)
class OpenSeesModel(_WeakReferenceable):
    """Read-side broker for one ``model.h5`` archive.

    Construct via :meth:`from_h5` (loads an archived file) or
    :meth:`from_compose_buffers` (used by the bridge to materialise
    an instance from its just-built buffers without a
    write-then-read round trip).  The class is frozen: every record
    collection is exposed as a read-only view, and there is no
    public setter for any field.

    The :meth:`build` method re-emits the rehydrated graph to a
    target ('tcl' / 'py' / 'live' / 'h5' / a path).  Tag identity
    may diverge from a fresh :meth:`apeSees.run` for the same FEM —
    see ADR 0019 INV-5.
    """

    # -- Stored fields (private; surface via accessors / properties) -----
    _fem: "FEMData"
    _model_name: str
    _ndm: int
    _ndf: int
    _snapshot_id: str
    _materials_by_family: Mapping[str, tuple[MaterialRecord, ...]]
    _sections: tuple[SectionRecord, ...]
    _transforms: tuple[TransformRecord, ...]
    _beam_integration: tuple[BeamIntegrationRecord, ...]
    _time_series: tuple[TimeSeriesRecord, ...]
    _elements: tuple[ElementRecord, ...]
    _fixes: tuple[FixRecord, ...]
    _masses: tuple[MassRecord, ...]
    _patterns: tuple[PatternRecord, ...]
    _recorders: tuple[RecorderRecord, ...]
    _analysis_attrs: Mapping[str, Any]
    _analyze_call: "tuple[int, float | None] | None"
    _cuts: tuple["SectionCutDef", ...]
    _sweeps: tuple["SectionSweepDef", ...]
    _lineage: Lineage = field(default_factory=Lineage)
    #: Bridge-side name aliases — ``(name, kind, tag)`` records read
    #: from ``/opensees/names`` (ADR sidecar; empty when none registered).
    _names: tuple[tuple[str, str, int], ...] = field(default_factory=tuple)
    #: ComputedSection provenance — ``(tag, analyzer_name, payload)``
    #: rows read from ``/opensees/computed_sections`` (ADR 0078
    #: Amendment A1; empty when no ComputedSection emitted).
    _computed_sections: tuple[tuple[int, str, str], ...] = field(
        default_factory=tuple
    )
    #: ``/opensees/combinations`` as read (ADR 0130 D4; opensees 2.39.0).
    _combinations: CombinationsZone = field(default_factory=CombinationsZone)
    #: Tagged damping objects read from ``/opensees/dampings`` (ADR 0053
    #: D3b; empty when none emitted). Replayed before elements so an
    #: element-flag ``-damp`` resolves.
    _dampings: tuple[DampingObjectRecord, ...] = field(default_factory=tuple)
    #: Top-level ``region`` calls read from ``/opensees/regions`` (empty
    #: when none emitted). The resolved rows, replayed verbatim: ``to_h5``
    #: writes them back, and the deck targets emit them after the global
    #: ``rayleigh`` commands (the bridge's "region wins" order).
    #: Stage-bound regions ride ``_stages``.
    _regions: tuple[RegionRecord, ...] = field(default_factory=tuple)
    #: Effective per-node ndf read from ``/opensees/nodes_ndf`` (ADR 0048).
    #: The single read-side ndf source for re-emit — element-class inference
    #: cannot be re-run from rehydrated ``ElementRecord``s, so the deck's
    #: emitted map is persisted and read back here. Empty for older files
    #: without the group (re-emit then falls to the envelope for all nodes).
    _nodes_ndf: "dict[int, int]" = field(default_factory=dict)
    #: Global ``ops.initial_stress(...)`` records read from
    #: ``/opensees/initial_stress`` (ADR 0055 Phase 1; empty when none
    #: declared or a pre-2.16.0 archive). Declarative — replay re-runs the
    #: emit helpers, regenerating the parameter / ramp-proc / addToParameter
    #: deck byte-identically. Per-stage initial stress rides ``_stages``.
    _initial_stress: "tuple[InitialStressRecord, ...]" = field(
        default_factory=tuple,
    )
    #: The stored ramp tags of each ``_initial_stress`` record (K1-8,
    #: opensees 2.27.0): ``(xx, yy, zz)`` each, in order. Empty below
    #: 2.27.0, where the replay re-mints them (the stage records carry
    #: their own, on :class:`StageRecordRO`).
    _initial_stress_param_tags: "tuple[tuple[int, int, int], ...]" = field(
        default_factory=tuple,
    )
    #: The archive's opensees-zone schema version (the reader's
    #: ``SchemaVersion``), which the replay's parameter-tag check reads
    #: (``compose._archives_param_tags``). ``None`` for a model not read
    #: from a file, whose replay of a parameter-bearing record refuses.
    _opensees_version: "Any | None" = None
    #: Staged-analysis records read from ``/opensees/stages`` (ADR 0055
    #: Phase 2; empty for vanilla and pre-2.18.0 archives).  Value-form
    #: :class:`StageRecordRO` instances — ``to_h5`` echoes them back
    #: through ``H5Emitter.restore_stage_blocks`` (hash-stable round
    #: trip); the tcl / py / live re-emit targets fail loud until the
    #: staged replay lands (ADR 0055 P2.3).
    _stages: "tuple[Any, ...]" = field(default_factory=tuple)
    #: Partition emit records read from ``/opensees/partitions`` (ADR
    #: 0027 schema 2.10.0; empty for unpartitioned models and pre-2.10.0
    #: archives).  ``to_h5`` echoes them back through
    #: ``H5Emitter.restore_partition_blocks`` so the partition zone and
    #: the ``element_meta/*/partition_ids`` columns survive a re-write
    #: instead of silently dropping (P5.0b / ADR 0055 Phase 5
    #: groundwork).  The tcl / py / live re-emit targets stay
    #: partition-blind (flat single-process degrade — the documented
    #: precedent).
    _partitions: "tuple[Any, ...]" = field(default_factory=tuple)
    #: ``/opensees/bcs@mass_from_model`` (ADR 0112 amendment 5, #1304):
    #: the bridge declared ``mass_from_model()``, so the archive holds no
    #: ``/opensees/bcs/mass`` rows for the snapshot masses.  Replay streams
    #: ``fem.nodes.masses`` instead; ``to_h5`` re-marks the file.
    _mass_from_model: bool = False
    #: ``/opensees/program`` and ``/opensees/commands`` (ADR 0114 R2/R3a,
    #: opensees 2.23.0; empty below it), as the reader's ``ProgramRun`` /
    #: ``CommandRecordRO`` values. Replay places the command rows;
    #: ``to_h5`` echoes both through ``H5Emitter.restore_program``.
    _program: "tuple[Any, ...]" = field(default_factory=tuple)
    _commands: "tuple[Any, ...]" = field(default_factory=tuple)
    #: ``/opensees@will_solve`` / ``@solve_refusals`` / ``@requires`` (ADR
    #: 0114 D6, opensees 2.24.0), or ``None`` for a file without them.
    #: Replay to a deck or the live domain fails closed on a stored
    #: refusal; ``build('live')`` refuses on stock openseespy when
    #: ``requires`` names the fork; ``to_h5`` echoes the stamp.
    _solve_stamp: "SolveStamp | None" = None
    #: ``/opensees@target_mode`` (opensees 2.36.0): the bridge's
    #: ``OpenSeesTarget.mode``; ``"auto"`` when absent. A pinned mode
    #: stamps the replay deck as the bridge does, and ``"fork"`` joins
    #: :meth:`replay_requires`; ``to_h5`` echoes it.
    _target_mode: "TargetMode" = "auto"
    #: ``/opensees/decls`` (ADR 0114 R5, K1-6, opensees 2.25.0) as the
    #: reader's ``DeclarationTable``, or ``None`` for a file without it
    #: (below 2.25.0, or written by no bridge emit).
    _declarations: "Any | None" = None
    #: ``/opensees/constraints/embeddedRebar`` (K2b, opensees 2.29.0) as
    #: the reader's ``EmbeddedRebarRecordRO`` rows: every reinforce tie the
    #: build wrote. Empty for a model without a tie and for an archive
    #: below 2.29.0, whose replay re-derives its ties from the neutral zone.
    _embedded_rebars: "tuple[Any, ...]" = field(default_factory=tuple)
    #: The global ``/opensees/constraints`` MP rows (schema 2.7.0) as
    #: ``(emit index | None, row)`` pairs in the bridge's emit order
    #: (:func:`_mp_rows_in_bridge_order`). The deck targets replay
    #: them at the bridge's slot 7b and ``to_h5`` writes them back.
    _mp_constraints: "tuple[tuple[int | None, Any], ...]" = field(
        default_factory=tuple)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def from_h5(
        cls,
        path: str | Path,
        *,
        fem_root: str = "/",
        opensees_root: str = "/opensees",
    ) -> "OpenSeesModel":
        """Load an archived ``model.h5`` into a typed broker.

        Reads the neutral zone via :meth:`FEMData.from_h5` and the
        ``/opensees/...`` zone via the typed accessors on
        :class:`H5Model`.  Cuts and sweeps come from
        :func:`apeGmsh.cuts._h5_io.read_cuts_and_sweeps`.

        Parameters
        ----------
        path
            File system path to the ``model.h5`` archive.
        fem_root
            Sub-group root for the embedded :class:`FEMData` rich
            neutral zone.  Default ``"/"`` rehydrates from a
            standalone ``model.h5``.  Per ADR 0020 (Phase 4 cleanup),
            composed ``results.h5`` files carry the same rich layout
            under ``/model/``.  The default auto-detects this: when a
            composed ``results.h5`` is passed without overriding
            ``fem_root``, the embedded ``/model/`` zone is resolved
            transparently (paired with the verbatim ``/opensees`` zone
            at root).  Pass ``fem_root="/model"`` explicitly to force
            it; any explicit value is honoured unchanged.
        opensees_root
            HDF5 path to the bridge ``/opensees`` zone.  Default
            ``"/opensees"`` works for both standalone model.h5 files
            and composed results.h5 files because the composed file
            copies the bridge zone verbatim at root (no nested
            sub-namespace).  Surfaced so callers can override for
            non-default layouts.  NOTE: today only the
            ``/opensees/names`` sidecar read honours this kwarg —
            every typed accessor in ``h5_reader`` (materials …
            stages) is root-fixed at ``"opensees"``, so a non-default
            root yields a model whose bridge zones (including any
            staged program) are silently empty.  Pass non-default
            values only for names-sidecar relocation.

        Raises
        ------
        FileNotFoundError
            ``path`` does not exist.
        apeGmsh.opensees.emitter.h5_reader.SchemaVersionError
            Schema major mismatch.
        apeGmsh.opensees.emitter.h5_reader.MalformedH5Error
            ``/meta`` is missing or unparseable.
        apeGmsh.opensees.emitter.h5_reader.BridgeOnlyArchiveError
            The archive has ``/meta`` but no neutral zone (no ``nodes``
            group), so there is no mesh to replay (#1797).  Raised
            before anything else is read.
        """
        # Lazy FEMData import — ADR 0019 INV-4 (no module-level edge
        # from ``apeGmsh.opensees`` to ``apeGmsh.mesh``).
        from apeGmsh.mesh.FEMData import FEMData

        from apeGmsh.cuts._h5_io import read_cuts_and_sweeps

        from .emitter import h5_reader

        spath = str(path)
        # Auto-detect the composed results.h5 layout (ADR 0020) so a
        # caller can pass the composed file directly without knowing the
        # neutral zone lives under /model/.  Explicit fem_root is kept.
        fem_root = _resolve_fem_root_for_read(spath, fem_root)
        _refuse_bridge_only(spath, fem_root, opensees_root)
        fem = FEMData.from_h5(spath, root=fem_root)

        # Locate the bridge meta — it lives at ``{fem_root}/meta`` so
        # ``h5_reader.open`` can validate the bridge schema major at
        # the right group (the file root ``/meta`` of a composed
        # results.h5 is the results envelope, not the bridge meta).
        if fem_root in ("", "/"):
            meta_path = "meta"
        else:
            meta_path = f"{fem_root.strip('/')}/meta"

        cuts, sweeps = read_cuts_and_sweeps(spath, meta_path=meta_path)

        from ._internal._names_h5 import read_names

        names = read_names(spath, opensees_root=opensees_root)
        combinations = read_combinations(spath, opensees_root=opensees_root)

        from ._internal._computed_sections_h5 import read_computed_sections

        computed_sections = read_computed_sections(
            spath, opensees_root=opensees_root,
        )

        with h5_reader.open(spath, meta_path=meta_path) as model:
            meta = model.meta()
            model_name = str(meta.get("model_name", "model"))
            ndm = h5_reader.read_spatial_ndm(
                meta, model.handle, coords=fem.nodes.coords,
            )
            ndf = int(meta.get("ndf", 0))
            snapshot_id = str(meta.get("snapshot_id", ""))

            # ADR 0055 Phase 2: the staged-archival read side.  The
            # reader fails loud (MalformedH5Error) on a structurally
            # inconsistent stages zone; an absent group (vanilla /
            # pre-2.18.0) yields an empty tuple and the flat paths.
            # Read first: the typed stores below join the declarations
            # (K R1b-S2 slot types), whose row counts check the stages
            # zone; a broken stages zone names itself before that.
            stages = tuple(model.stages())
            materials_by_family = model.materials_by_family()
            sections = tuple(model.sections())
            transforms = tuple(model.transforms())
            beam_integration = tuple(model.beam_integration())
            time_series = tuple(model.time_series())
            dampings = tuple(model.dampings())
            # The top-level regions: the rewrite echoes them and the deck
            # targets replay them (a region-scoped rayleigh lives here).
            regions = tuple(model.regions())
            initial_stress = tuple(model.initial_stress())
            # K1-8: the ramps' stored tags, and the version that says
            # whether the archive stores them (2.27.0) or the replay
            # re-mints them (below it).
            initial_stress_param_tags = model.initial_stress_param_tags()
            opensees_version = model.opensees_zone_version()
            # P5.0b: partition emit records — echoed back on ``to_h5``
            # so a partitioned archive round-trips hash-stable.
            partitions = tuple(model.partitions())
            patterns = tuple(model.patterns())
            recorders = tuple(model.recorders())
            program = model.program()
            commands = model.commands()
            embedded_rebars = model.embedded_rebars()
            solve_stamp = model.solve_stamp()
            target_mode = model.target_mode()
            declarations = model.declarations()
            mp_constraints = _mp_rows_in_bridge_order(
                model.mp_constraints(), program,
                _equation_rows(model, program, declarations))

            elements = cls._load_elements(model, fem)
            fixes, masses = cls._load_bcs(model)
            mass_from_model = cls._load_mass_from_model(model)
            analysis_attrs, analyze_call = cls._load_analysis(model)
            # ADR 0048: capture the effective per-node ndf map persisted
            # at /opensees/nodes_ndf. This is the read-side ndf source for
            # re-emit (inference cannot run from rehydrated ElementRecords).
            nodes_ndf = model.nodes_ndf() or {}
            if not nodes_ndf:
                # Pre-2.14.0 archive: /opensees/nodes_ndf is absent. Recover
                # any per-node ndf the legacy neutral broker zone
                # (/nodes/ndf) still carries, so a mixed-ndf model written
                # before this schema re-emits correctly instead of silently
                # flattening every node to the envelope. (This is the
                # neutral-zone fallback h5_reader.nodes_ndf() documents.)
                _bnodes = getattr(fem, "nodes", None)
                if _bnodes is not None:
                    for _nid in getattr(_bnodes, "ids", ()):
                        try:
                            nodes_ndf[int(_nid)] = int(_bnodes.ndf_for(int(_nid)))
                        except LookupError:
                            pass
            # /opensees/bcs/fix stores every row at the
            # envelope width; cut each back to its node's own ndf, as
            # the bridge emitted it.
            fixes = _fixes_at_node_width(
                fixes, nodes_ndf, "/opensees/bcs/fix")
            stages = tuple(
                replace(st, fixes=_fixes_at_node_width(
                    st.fixes, nodes_ndf,
                    f"/opensees/stages/stage_{i:03d}/bcs/fix"))
                for i, st in enumerate(stages)
            )

        # ADR 0021 lineage chain.  Read the stamped ``/meta/lineage``
        # attrs and recompute them from the loaded zones; on mismatch,
        # surface drift warnings — never raise (INV-2).
        lineage = _resolve_lineage(spath, fem, fem_root)

        return cls(
            _fem=fem,
            _model_name=model_name,
            _ndm=ndm,
            _ndf=ndf,
            _snapshot_id=snapshot_id,
            _materials_by_family=MappingProxyType(
                {fam: tuple(recs) for fam, recs in materials_by_family.items()}
            ),
            _sections=sections,
            _transforms=transforms,
            _beam_integration=beam_integration,
            _time_series=time_series,
            _elements=elements,
            _fixes=fixes,
            _masses=masses,
            _patterns=patterns,
            _recorders=recorders,
            _dampings=dampings,
            _regions=regions,
            _analysis_attrs=MappingProxyType(dict(analysis_attrs)),
            _analyze_call=analyze_call,
            _cuts=tuple(cuts),
            _sweeps=tuple(sweeps),
            _lineage=lineage,
            _names=tuple(names),
            _computed_sections=tuple(computed_sections),
            _combinations=combinations,
            _nodes_ndf=nodes_ndf,
            _initial_stress=initial_stress,
            _initial_stress_param_tags=initial_stress_param_tags,
            _opensees_version=opensees_version,
            _stages=stages,
            _partitions=partitions,
            _mass_from_model=mass_from_model,
            _program=program,
            _commands=commands,
            _solve_stamp=solve_stamp,
            _target_mode=target_mode,
            _declarations=declarations,
            _embedded_rebars=embedded_rebars,
            _mp_constraints=mp_constraints,
        )

    @classmethod
    def from_compose_buffers(
        cls,
        fem: "FEMData",
        emitter: "H5Emitter",
        *,
        snapshot_id: str,
        cuts: "Sequence[SectionCutDef]" = (),
        sweeps: "Sequence[SectionSweepDef]" = (),
    ) -> "OpenSeesModel":
        """Materialise an :class:`OpenSeesModel` from a populated
        :class:`H5Emitter`'s buffers.

        Publishes an :class:`OpenSeesModel` for a just-built emitter
        without a write-then-read round-trip — the buffers already
        carry the same typed records this class wraps.  (No production
        caller today; kept for future ``compose_model`` flows and
        exercised by the broker test suite.)

        Parameters mirror the emitter's accumulator state directly;
        the helper builds the immutable views.

        Raises
        ------
        RuntimeError
            When the emitter carries captured stage buckets without
            the declarative complement (``set_stage_records`` never
            ran) or with a still-open stage bracket — mirroring the
            ``_write_stages`` bypass guards.  Freezing such buckets
            would silently drop ``activated_pgs`` / per-stage
            initial-stress / ``activate_absorbing`` (and skip the
            phantom-node fail-loud), and ``restore_stage_blocks``
            would later mark them attached, laundering the truncated
            state past the write-side guard (ADR 0055 gate-2).
        """
        from ._internal.schema_version import OPENSEES, reader_version
        from .emitter._h5_blocks import _partition_blocks_to_ro, _stage_block_to_ro

        if emitter._stage_current is not None:
            raise RuntimeError(
                "OpenSeesModel.from_compose_buffers: stage block "
                f"{emitter._stage_current.name!r} is still open — "
                "unbalanced stage_open/stage_close."
            )
        if emitter._stage_blocks and not emitter._stage_records_attached:
            raise RuntimeError(
                "OpenSeesModel.from_compose_buffers: emitter carries "
                f"{len(emitter._stage_blocks)} captured stage "
                "bracket(s) but set_stage_records() was never called — "
                "freezing now would silently drop the declarative "
                "complement (activated_pgs / per-stage initial_stress "
                "/ activate_absorbing)."
            )

        materials_by_family: dict[str, tuple[MaterialRecord, ...]] = {}
        if emitter._uniaxial:
            materials_by_family["uniaxial"] = tuple(emitter._uniaxial)
        if emitter._nd:
            materials_by_family["nd"] = tuple(emitter._nd)
        sections: tuple[SectionRecord, ...] = (
            tuple(emitter._sections_simple) + tuple(emitter._sections_complex)
        )

        # ADR 0021 lineage — for the in-memory compose path the
        # broker's own ``snapshot_id`` is authoritative (no h5 round-
        # trip yet).  ``model_hash`` carries the bridge-stamped value
        # opaquely; Phase 6 doesn't recompute over the in-flight
        # emitter buffers (the canonical-bytes contract is on disk).
        try:
            fem_hash = str(fem.snapshot_id)
        except Exception:
            fem_hash = ""
        lineage = Lineage(
            fem_hash=fem_hash,
            model_hash=snapshot_id or None,
        )

        # ADR 0048: per-node ndf is inferred at emit and persisted to
        # /opensees/nodes_ndf; the in-memory emitter buffers don't carry
        # it, so a model published straight from buffers re-emits with the
        # envelope fallback for every node (this path has no production
        # caller — write-then-from_h5 is the round-trip that preserves the
        # inferred map).

        return cls(
            _fem=fem,
            _model_name=emitter._model_name,
            _ndm=int(emitter._ndm or 0),
            _ndf=int(emitter._ndf or 0),
            _snapshot_id=snapshot_id,
            _materials_by_family=MappingProxyType(materials_by_family),
            _sections=sections,
            _transforms=tuple(emitter._transforms),
            _beam_integration=tuple(emitter._beam_integrations),
            _time_series=tuple(emitter._time_series),
            _elements=tuple(emitter._elements),
            _fixes=tuple(emitter._fixes),
            _masses=tuple(emitter._masses),
            _mass_from_model=emitter._mass_from_model,
            _solve_stamp=emitter.solve_stamp(),
            _target_mode=emitter._target_mode,
            _patterns=tuple(emitter._patterns_complete),
            _recorders=tuple(emitter._recorders),
            _dampings=tuple(emitter._dampings),
            _regions=tuple(emitter._regions),
            _initial_stress=tuple(emitter._initial_stress_records),
            # K2b: the ties the buffers stored (a 2.29.0 archive's rows).
            _embedded_rebars=tuple(emitter._embedded_rebars),
            # The global MP rows, in the fixed kind order (no program).
            _mp_constraints=_mp_rows_in_bridge_order(
                (emitter._equal_dofs, emitter._rigid_links,
                 emitter._rigid_diaphragms, emitter._embedded_nodes), (),
                tuple((None, r) for r in emitter._equation_constraints)),
            # K1-8: the buffers are this writer's own, so they hold the
            # tags a 2.27.0 archive stores.
            _initial_stress_param_tags=tuple(
                emitter._initial_stress_param_tags),
            _opensees_version=reader_version(OPENSEES),
            # ADR 0055 Phase 2: freeze any captured stage buckets into
            # read-side records (set_stage_records must have run — the
            # buckets carry the declarative complement by then).
            _stages=tuple(
                _stage_block_to_ro(blk) for blk in emitter._stage_blocks
            ),
            # P5.0b: freeze any captured partition blocks the same way
            # a write-then-from_h5 round trip would surface them.
            _partitions=tuple(
                _partition_blocks_to_ro(emitter._partition_blocks)
            ),
            _analysis_attrs=MappingProxyType(dict(emitter._analysis_attrs)),
            _analyze_call=emitter._analyze_call,
            _cuts=tuple(cuts),
            _sweeps=tuple(sweeps),
            _lineage=lineage,
        )

    # ------------------------------------------------------------------
    # Output — write / build
    # ------------------------------------------------------------------

    def to_h5(self, path: str | Path) -> None:
        """Write the broker contents back to a ``model.h5`` file.

        Delegates to the shared
        :func:`apeGmsh.opensees._internal.compose._compose_model_h5`
        composer (the same one :meth:`apeSees.h5` and
        :meth:`ModelData.write` use).  No ``h5py`` write surface
        lives on this class — INV-3.

        Output is byte-equivalent to the source ``model.h5``
        (modulo ``/meta/created_iso``, which the bridge always
        re-stamps with the current UTC timestamp).

        Parameters
        ----------
        path
            Destination path.
        """
        # ``_compose_h5`` builds its own fresh emitter via the H5-only
        # population path; this instance only supplies the type.  (The
        # old ``_build_h5_emitter`` pre-populated one through the FLAT
        # replay and discarded it — pure waste, and a staged model
        # would trip the flat-replay guard before reaching the
        # stage-aware compose path.)
        self._require_declared_ndm()
        from .emitter.h5 import H5Emitter

        emitter = H5Emitter(
            model_name=self._model_name,
            snapshot_id=self._snapshot_id,
        )
        self._compose_h5(emitter, str(path))

    def submodel(
        self,
        inside: "Iterable[int] | Callable[[np.ndarray], np.ndarray]",
        *,
        boundary_name: str = "Cut",
        stages: Literal["keep", "patterns"] = "keep",
    ) -> "OpenSeesModel":
        """A region of this model as its own model, every tag kept.

        ``inside`` names the region's nodes: an iterable of node tags, or a
        function of the ``(N, 3)`` node coordinates returning a boolean mask
        (``lambda xyz: xyz[:, 2] < 914.5``). An element stays when at least
        one of its nodes is inside, with all its nodes; a reinforce tie
        stays when every node it names stays. The kept nodes that are not
        inside are the *boundary*: the node label ``boundary_name`` in the
        neutral zone, with no SP, for the caller to drive (a history
        recorded on the full model maps onto it, tag for tag).

        Fixes, nodal loads and stage patterns keep only their kept nodes;
        recorders are dropped. ``stages="patterns"`` (one stage at most)
        keeps the stage's load patterns as model-level ones and drops its
        analysis: the deck declares the loads and runs nothing, so a driver
        can constrain the boundary before the first ``analyze``. A boundary
        that hangs free (a bar node past the cut) makes the stage as kept
        (``"keep"``) singular. Write the result with :meth:`to_h5` and
        :meth:`build`. A stream the cut does not support yet refuses by
        name (``NotImplementedError``).
        """
        from ._internal.submodel import submodel as _submodel

        if callable(inside):
            ids = np.asarray(self.fem.nodes.ids, dtype=np.int64)
            mask = np.asarray(inside(np.asarray(self.fem.nodes.coords)), dtype=bool)
            if mask.shape != ids.shape:
                raise ValueError(
                    f"submodel: inside(xyz) returned shape {mask.shape}; "
                    f"expected {ids.shape}")
            return _submodel(self, ids[mask].tolist(), boundary_name=boundary_name,
                             stages=stages)
        return _submodel(self, inside, boundary_name=boundary_name, stages=stages)

    def build(
        self,
        target: Literal["tcl", "py", "live", "h5"] | str,
        *,
        out: "str | Path | None" = None,
        flat: bool = False,
    ) -> "str | None":
        """Re-emit the rehydrated graph to a build target.

        Supported targets:

        - ``"tcl"`` — return the Tcl deck as a string (or write it
          when ``out=`` is given).
        - ``"py"`` — return the openseespy deck as a string (or
          write it when ``out=`` is given).
        - ``"live"`` — drive an in-process
          :class:`LiveOpsEmitter` (requires openseespy);
          ``out=`` is ignored.  Returns ``None``.
        - ``"h5"`` — write a new ``model.h5`` to ``out=`` (which is
          required for the ``h5`` target).  Returns ``None``.

        ``flat=True`` (``"tcl"`` and ``"py"`` only) mirrors
        ``apeSees.tcl(flat=True)``.  It drops exactly the analysis-chain
        ``numberer`` and ``system`` lines that the archive recorded with a
        ``numberer_runtime_fallback`` / ``system_runtime_fallback`` attr:
        the ADR 0027 INV-5 auto-chain a partitioned emit writes (``if
        {[catch {numberer ParallelPlain} _err]} { numberer RCM }`` and the
        ``Mumps`` / ``UmfPack`` pair), in the global chain and in every
        stage's.  The bridge's single-domain emit never auto-emits them.
        Nothing else changes: a ``numberer`` or ``system`` the user
        declared (no fallback attr) is replayed, and so is every other
        line.  An archive with no fallback attr replays the same deck
        either way.  ``flat=False`` (the default) replays the recorded
        auto-chain as written.  ``flat=True`` is refused for ``"live"``
        and ``"h5"``: the live domain runs the recorded runtime
        conditional as is, and an ``h5`` rewrite must keep the attrs.

        .. note::

            **Tag identity may diverge from a fresh
            ``apeSees(fem).run()``** for the same FEM.  ADR 0019
            INV-5 — the bridge's :class:`TagAllocator` allocations
            are not preserved across an H5 round-trip; this method
            replays the stored tags as-is.  Callers needing
            bridge-time tag stability should hold the
            :class:`BuiltModel` directly.

        Raises
        ------
        ValueError
            ``target`` is unrecognised, the archive declares no ndm
            (a broker-only ``fem.to_h5`` file, ``/meta/ndm = 0``), or
            ``flat=True`` is passed for a target other than ``"tcl"``
            or ``"py"``.
        TypeError
            ``out=`` missing for the ``"h5"`` target.
        """
        # The target first: an unknown one is named as such, flat or not.
        if target not in ("tcl", "py", "live", "h5"):
            raise ValueError(
                f"OpenSeesModel.build: unknown target {target!r}. "
                "Supported targets are 'tcl', 'py', 'live', 'h5'."
            )
        if flat and target not in ("tcl", "py"):
            raise ValueError(
                f"OpenSeesModel.build({target!r}, flat=True): flat applies "
                "to the 'tcl' and 'py' decks only. It drops the recorded "
                "ADR 0027 INV-5 numberer/system auto-chain; the 'live' "
                "domain runs that runtime conditional as recorded, and an "
                "'h5' rewrite must keep its attrs."
            )
        self._require_declared_ndm()
        # An archived rigidDiaphragm whose master is fixed on some in-plane
        # DOFs only, under Transformation, refuses before any emitter
        # exists (the live one wipes the domain on creation).
        from ._internal.compose import (
            refuse_archived_partly_fixed_diaphragms,
            refuse_archived_stage_routes,
            warn_archived_tie_weights,
        )

        refuse_archived_partly_fixed_diaphragms(
            ndm=self._ndm, fixes=self._fixes,
            mp_constraints=self._mp_constraints,
            analysis_attrs=dict(self._analysis_attrs),
            patterns=self._patterns, stages=self._stages)
        # So does an archived stage flip that the stage close refuses.
        refuse_archived_stage_routes(
            stages=self._stages, elements=self._elements,
            declarations=self._declarations, fem=self._fem,
            requires=self.replay_requires())
        if target in ("tcl", "py", "live"):
            # ADR 0114 D6: fail closed on the stored refusals before any
            # emit. The archive skipped the solve-time gates and recorded
            # which would refuse; a deck or domain built from it would
            # carry the solve those gates exist to stop.
            self._refuse_stored_solve_refusals(target)
            # A stream the replay cannot write refuses here, before any
            # emitter exists: the live one wipes the domain on creation.
            from ._internal.compose import refuse_unreplayable_streams

            refuse_unreplayable_streams(
                self._fem, equation_rows=self._equation_tie_rows())
            # A partitioned archive that cannot tell a ghost's SP rows
            # from a stage's own refuses here too.
            self._deck_stages()
        warn_archived_tie_weights(
            ndm=self._ndm, fem=self._fem, nodes_ndf=self.nodes_ndf,
            ndf=self._ndf, mp_constraints=self._mp_constraints,
            stages=self._stages)
        if target == "tcl":
            return self._build_text("tcl", out, flat=flat)
        if target == "py":
            return self._build_text("py", out, flat=flat)
        if target == "live":
            self._build_live()
            return None
        if target == "h5":
            if out is None:
                raise TypeError(
                    "OpenSeesModel.build('h5'): the 'out=' kwarg is "
                    "required for the h5 target."
                )
            self.to_h5(out)
        return None

    # ------------------------------------------------------------------
    # Read-only properties
    # ------------------------------------------------------------------

    @property
    def fem(self) -> "FEMData":
        """The embedded :class:`FEMData` (lazy-imported per INV-4)."""
        return self._fem

    @property
    def model_name(self) -> str:
        """``/meta/model_name`` value from the source archive."""
        return self._model_name

    @property
    def units(self) -> str | None:
        """``/meta/units`` canonical unit system ID from the source archive, or ``None``."""
        return getattr(self._fem, "units", None)

    @property
    def ndm(self) -> int:
        """``/meta/ndm`` value from the source archive.

        ``0`` on a broker-only archive (``fem.to_h5`` without the
        bridge): no ``ops.model`` declaration was ever made, so no
        deck can be built from it (:meth:`build` and :meth:`to_h5`
        refuse).
        """
        return self._ndm

    def _require_declared_ndm(self) -> None:
        """Refuse to emit a model whose archive declares no ndm (#1291)."""
        if int(self._ndm) < 1:
            raise ValueError(
                "OpenSeesModel: model.h5 has no declared ndm: written by "
                "fem.to_h5 without the bridge (/meta/ndm = 0). Build the "
                "model through apeSees(fem) and ops.model(ndm=, ndf=) first; "
                "a deck cannot be emitted without its spatial dimension."
            )

    @property
    def ndf(self) -> int:
        """``/meta/ndf`` value from the source archive."""
        return self._ndf

    @property
    def nodes_ndf(self) -> Mapping[int, int]:
        """Read-only ``{node: ndf}``: the per-node ndf the deck emitted.

        Read from ``/opensees/nodes_ndf`` (ADR 0048), or recovered from
        the neutral ``/nodes/ndf`` on an older archive. Empty when neither
        is present (a model published straight from emitter buffers); no
        envelope value is filled in for a missing node.
        """
        return MappingProxyType(self._nodes_ndf)

    @property
    def snapshot_id(self) -> str:
        """Composite hash (``/meta/snapshot_id`` on the source archive).

        Phase 3 surfaces the byte string exactly as the bridge or
        :meth:`ModelData.write` stamped it.  Phase 6 (ADR 0021)
        replaces this with a recomputed canonical-bytes hash plus a
        drift warning when the recomputed value disagrees with the
        stamped one.
        """
        return self._snapshot_id

    @property
    def lineage(self) -> Lineage:
        """The Phase-6 lineage chain (Phase-3 stub).

        Only ``fem_hash`` and ``model_hash`` are populated in Phase
        3; ``results_hash`` is set by :class:`Results` in Phase 4
        and ``warnings`` are emitted by the Phase-6 lineage
        verifier.
        """
        return self._lineage

    # ------------------------------------------------------------------
    # Typed-record accessors
    # ------------------------------------------------------------------

    def materials(
        self, *, family: "str | None" = None,
    ) -> tuple[MaterialRecord, ...]:
        """Return the material records.

        ``family=None`` returns every material across both families
        (``uniaxial`` and ``nd``) in their write-time order.
        ``family="uniaxial"`` / ``"nd"`` returns just that subset.

        The returned tuple is immutable; mutating the underlying
        record dataclasses raises ``FrozenInstanceError`` (every
        typed record is frozen — see
        :mod:`apeGmsh.opensees._internal.typed_records`).
        """
        if family is None:
            out: list[MaterialRecord] = []
            for recs in self._materials_by_family.values():
                out.extend(recs)
            return tuple(out)
        return tuple(self._materials_by_family.get(family, ()))

    def materials_by_family(
        self,
    ) -> Mapping[str, tuple[MaterialRecord, ...]]:
        """Return ``{family: (recs, ...)}`` as a read-only mapping."""
        return self._materials_by_family

    def sections(self) -> tuple[SectionRecord, ...]:
        """Return every section record.

        Complex (Fiber) sections are :class:`SectionComplexRecord`
        with populated ``patches`` / ``fibers`` / ``layers``; simple
        sections are :class:`SectionSimpleRecord`.
        """
        return self._sections

    def transforms(self) -> tuple[TransformRecord, ...]:
        """Return every transform record.

        Schema deviation: one record per ``geomTransf`` call (not
        per spec) — see :class:`TransformRecord` docstring.
        """
        return self._transforms

    def beam_integration(self) -> tuple[BeamIntegrationRecord, ...]:
        """Return every ``beamIntegration`` declaration."""
        return self._beam_integration

    def time_series(self) -> tuple[TimeSeriesRecord, ...]:
        """Return every ``timeSeries`` declaration."""
        return self._time_series

    def dampings(self) -> tuple[DampingObjectRecord, ...]:
        """Return every ``damping`` object declaration (ADR 0053 D3b)."""
        return self._dampings

    def regions(self) -> tuple[RegionRecord, ...]:
        """Return every top-level ``region`` call (``/opensees/regions``).

        The resolved rows in write order: region-scoped ``rayleigh`` and
        damping attaches, recorder fan-out regions, named regions. Empty
        when the archive emitted none. Stage-bound regions are on
        :meth:`stages`.
        """
        return self._regions

    def stages(self) -> "tuple[Any, ...]":
        """Return every staged-analysis record (ADR 0055 Phase 2).

        One :class:`~apeGmsh.opensees._internal.typed_records.StageRecordRO`
        per ``ops.stage(...)`` block, in registration order.  Empty for
        vanilla models and pre-2.18.0 archives.  ``to_h5`` echoes these
        back verbatim (hash-stable round trip); the tcl / py / live
        re-emit targets fail loud while staged replay is pending
        (ADR 0055 P2.3).
        """
        return self._stages

    def _deck_stages(self) -> "tuple[Any, ...]":
        """The stages the deck targets replay: :meth:`stages` without the
        ``fix`` / ``remove_sp`` rows a partitioned emit stored for a ghost
        node's replay of its owner's earlier SP history (#2530). Refuses
        a partitioned archive that cannot tell those rows apart. ``to_h5``
        echoes :meth:`stages` unchanged."""
        from ._internal.compose import stages_without_ghost_sp_rows

        return stages_without_ghost_sp_rows(
            stages=self._stages, fixes=self._fixes,
            declarations=self._declarations,
            partitioned=bool(self._partitions))

    def partitions(self) -> "tuple[Any, ...]":
        """Return every emitted partition block (ADR 0027 schema 2.10.0).

        One :class:`~apeGmsh.opensees.emitter.h5_reader.PartitionEmittedRecord`
        per ``/opensees/partitions/partition_NN`` group, in group
        order.  Empty for unpartitioned models and pre-2.10.0
        archives.  ``to_h5`` echoes these back through
        ``H5Emitter.restore_partition_blocks`` (P5.0b — hash-stable
        round trip); tcl / py / live re-emit stays flat
        (single-process degrade, the documented precedent).
        """
        return self._partitions

    def initial_stress(self) -> "tuple[InitialStressRecord, ...]":
        """Return every global ``ops.initial_stress(...)`` record (ADR 0055).

        Empty when none were declared or the archive predates schema
        2.16.0.  Per-stage initial stress is not surfaced here — staged H5
        archival is still fail-loud (ADR 0055 Phase 2).
        """
        return self._initial_stress

    def patterns(self) -> tuple[PatternRecord, ...]:
        """Return every load / motion pattern.

        ``Plain`` and ``MultiSupport`` records carry populated
        ``loads`` / ``sps`` / ``ele_loads``; single-line patterns
        (``UniformExcitation``) keep their body in ``args``.
        """
        return self._patterns

    @property
    def declarations(self) -> "Any | None":
        """The archive's declarations (ADR 0114 R5, K1-6, opensees 2.25.0).

        A :class:`~apeGmsh.opensees.emitter.h5_reader.DeclarationTable`:
        every bridge declaration's key (``opensees/<family>/<name|#k>``)
        and ``name=``, joined to its tags (``for_tag(kind, tag)``) and to
        the rows of the tagless stores (``for_row("bcs/fix", i)``), so
        the names given to ``fix``, ``mass`` and the recorders read back.
        ``None`` for a file that carries none (below 2.25.0, or one no
        bridge emit wrote).
        """
        return self._declarations

    @property
    def solve_stamp(self) -> "SolveStamp | None":
        """The archive's ``/opensees`` solve stamp (ADR 0114 D6, opensees
        2.24.0): ``will_solve``, ``solve_refusals`` and ``requires``;
        ``None`` for a file that carries none (below 2.24.0)."""
        return self._solve_stamp

    @property
    def target_mode(self) -> "TargetMode":
        """The archive's ``/opensees@target_mode`` (opensees 2.36.0): the
        bridge's ``OpenSeesTarget.mode``, ``"auto"`` when absent."""
        return self._target_mode

    #: The partition mode every tcl / py / live replay emits: the read
    #: side is partition-blind (the flat single-domain degrade), so the
    #: stored verdict it answers to is the flat one.
    _REPLAY_SOLVE_MODE = "flat"

    def _archived_chains(self) -> "tuple[Mapping[str, Any], ...]":
        """The archive's analysis-chain attrs, the global chain first, then
        each stage's."""
        return (self._analysis_attrs,
                *(stage.chain_attrs for stage in self._stages))

    def _archived_systems(self) -> tuple[str, ...]:
        """The ``system`` types the archive's analysis chains bind a replay
        to (:func:`~apeGmsh.opensees.emitter.caps.binding_systems`)."""
        return binding_systems(self._archived_chains())

    def replay_requires(self) -> tuple[str, ...]:
        """The ``/opensees@requires`` tokens a replay of this archive needs.

        Every replay target emits flat, so a ``"mpi"`` the stamp derived
        from a partitioned ``solve_mode`` does not apply; ``"mpi"`` stays
        only when the archived chain declares a Mumps-family or
        ``Parallel*`` system. ``"fork"`` is added when the archived chain
        declares a fork-only type
        (:func:`~apeGmsh.opensees.emitter.caps.flat_requires`), also for an
        archive without a stamp (below 2.24.0), whose stored chain is all
        that is known. ``"fork"`` is added too for a fork-pinned archive
        (``target_mode == "fork"``, opensees 2.36.0): the bridge's
        ``OpenSeesTarget(mode="fork")`` asserts the fork on the live path
        and is known to run it at stage close (#2375, #2444).
        """
        verbs = self._verbs_replay_requires()
        if self._target_mode == "fork" and "fork" not in verbs:
            return tuple(sorted((*verbs, "fork")))
        return verbs

    def _verbs_replay_requires(self) -> tuple[str, ...]:
        """:meth:`replay_requires` without the ``target_mode`` pin: what the
        archived verbs and chains alone need."""
        stamp = self._solve_stamp
        requires = () if stamp is None else stamp.requires
        return flat_requires(requires, chains=self._archived_chains())

    def _refuse_stored_solve_refusals(self, target: str) -> None:
        stamp = self._solve_stamp
        if stamp is None:
            return
        refused = stamp.refusals_for(self._REPLAY_SOLVE_MODE)
        if not refused:
            return
        from ._internal.build.errors import BridgeError

        raise BridgeError(
            f"OpenSeesModel.build({target!r}): the archive records that "
            f"a {self._REPLAY_SOLVE_MODE} solve of this model is refused "
            "by the gate(s) " + ", ".join(repr(i) for i in refused)
            + " (/opensees@solve_refusals"
            + ("" if self._REPLAY_SOLVE_MODE == stamp.solve_mode else "_flat")
            + f"; the archive's own {stamp.solve_mode} verdict is "
            f"{list(stamp.solve_refusals)!r}). A deck built from it would "
            "carry the solve those gates exist to stop, so the replay "
            "fails closed. Fix the model (declare the system / datum the "
            "gate names) and archive it again; build('h5') still echoes "
            "the file as it is."
        )

    def program(self) -> "tuple[Any, ...]":
        """Return the ``/opensees/program`` runs (ADR 0114 R2); empty for
        an archive below opensees 2.23.0."""
        return self._program

    def commands(self) -> "tuple[Any, ...]":
        """Return the ``/opensees/commands`` rows (ADR 0114 R3a)."""
        return self._commands

    def emit_index(self, method: str, row: int, *, stage: int = -1) -> int:
        """The 1-based emit index of ``row`` of ``method``'s store in
        ``stage``; delegates to :func:`h5_reader.emit_index_of` (Q2)."""
        from .emitter.h5_reader import emit_index_of

        return emit_index_of(self._program, method, row, stage=stage)

    def recorders(self) -> tuple[RecorderRecord, ...]:
        """Return every ``recorder`` call.

        Schema 2.3.0 unifies typed and declared recorders; the
        :attr:`RecorderRecord.kind_label` property returns ``"typed"``
        / ``"declared"`` without forcing the caller to introspect
        ``decl_context``.
        """
        return self._recorders

    def elements(self) -> tuple[ElementRecord, ...]:
        """Return every ``element`` call.

        For records loaded from an archive (via :meth:`from_h5`),
        ``connectivity`` is empty ``()`` — the writer drops the
        connectivity prefix (the broker zone carries it).
        """
        return self._elements

    def fixes(self) -> tuple[FixRecord, ...]:
        """Return every model-level ``fix`` directive."""
        return self._fixes

    def masses(self) -> tuple[MassRecord, ...]:
        """Return every model-level ``mass`` directive."""
        return self._masses

    def analysis(self) -> Mapping[str, Any]:
        """Return the analysis-chain attrs as a read-only mapping.

        Keys mirror the H5 emitter accumulator: ``handler`` /
        ``numberer`` / ``system`` / ``test`` / ``algorithm`` /
        ``integrator`` / ``analysis``; trailing ``_args`` entries
        carry the positional arg tuples when present.
        """
        return self._analysis_attrs

    def analyze_call(self) -> "tuple[int, float | None] | None":
        """Return the archived ``ops.analyze(steps=..., dt=...)`` call.

        ``None`` when no analyze was archived — including an
        eigen-only deck: ``eigen`` / ``eigen_feast`` are runtime
        one-shot retrievals and are never written to the archive
        (ADR 0094 Amendment 2).
        """
        return self._analyze_call

    def assess(
        self, *, results: "Results | None" = None,
    ) -> "AssessmentReport":
        """Compile a v1 solver-zone :class:`~apeGmsh.assess.AssessmentReport`
        (ADR 0094 Amendment 2).

        ``results=`` adds the ``RES.ZERO_U`` cross-check; omitted, it
        is listed in ``report.skipped``. No ``figures=`` — there is
        no ``osm.render``.
        """
        from apeGmsh.assess import assess_opensees
        return assess_opensees(self, results=results)

    def cuts(self) -> tuple["SectionCutDef", ...]:
        """Return the apeGmsh.cuts ``SectionCutDef`` records."""
        return self._cuts

    def sweeps(self) -> tuple["SectionSweepDef", ...]:
        """Return the apeGmsh.cuts ``SectionSweepDef`` records."""
        return self._sweeps

    def names(self) -> tuple[tuple[str, str, int], ...]:
        """Return the bridge-side ``(name, kind, tag)`` alias records.

        The persisted ``ops.<family>.<Type>(..., name=...)`` aliases
        (empty when none were registered).  Use :meth:`tag_for_name` /
        :meth:`name_for` for keyed lookups.
        """
        return self._names

    def combinations(self) -> tuple[Combination, ...]:
        """Return the combinations ``apeSees`` declared (ADR 0130 D4), in
        file order, without any row refused at read (a warning names those).
        Empty below opensees 2.39.0.
        """
        return self._combinations.valid

    def computed_sections(self) -> tuple[tuple[int, str, str], ...]:
        """Return the ``ComputedSection`` provenance rows
        ``(tag, analyzer_name, payload_json)`` (ADR 0078 Amendment A1).

        ``tag`` joins to the section records; ``payload_json`` is the
        provenance blob (kind, reference moduli / ``GJ``, disconnected
        policy, part/element counts, materials).  Empty when the model
        carried no ``ComputedSection``s (including every pre-2.20.0
        file).
        """
        return self._computed_sections

    def tag_for_name(self, name: str) -> "tuple[str, int] | None":
        """Resolve a registered name to ``(kind, tag)``, or ``None``.

        The downstream counterpart of the bridge's authoring-time
        ``name=`` — lets a results / viewer caller turn ``"rebar"`` back
        into the OpenSees ``(kind, tag)`` it was emitted as.
        """
        for nm, kind, tag in self._names:
            if nm == name:
                return kind, tag
        return None

    def name_for(self, tag: int, kind: str) -> "str | None":
        """Reverse lookup: the alias for ``(kind, tag)``, or ``None``.

        Useful for labelling a primitive in the viewer / a plot legend
        by its human name instead of the bare integer tag.
        """
        for nm, k, t in self._names:
            if t == tag and k == kind:
                return nm
        return None

    # ==================================================================
    # Private — internal construction helpers
    # ==================================================================

    @staticmethod
    def _load_elements(model: Any, fem: Any) -> tuple[ElementRecord, ...]:
        """Walk ``/opensees/element_meta`` into typed :class:`ElementRecord`.

        Mirrors :meth:`ModelData.from_h5`'s element rehydrate path:
        the writer drops the connectivity prefix so the stored args
        are just the tail; on re-emit we keep ``connectivity=()`` so
        a future ``to_h5`` is byte-stable (the same ``arity=0`` /
        same tail land at the same datasets).

        Each tail slot takes the int/float type its declaration emits
        there (K R1b-S2, :class:`~apeGmsh.opensees._internal.replay_types.
        SlotTypes`); the dry run needs the row's node count, which is its
        inline connectivity or its FEM element's (``fem``, the archive's
        own neutral zone).
        """
        import numpy as np

        from .emitter.h5_reader import MalformedH5Error

        f = model.handle
        if "opensees" not in f or "element_meta" not in f["opensees"]:
            return ()
        slot_types = model.slot_types()
        arity = _fem_element_arity(fem) if slot_types.active else {}
        em_grp = f["opensees/element_meta"]
        out: list[ElementRecord] = []
        for type_group_name in em_grp:
            g = em_grp[type_group_name]
            if "ids" not in g or "fem_eids" not in g:
                continue
            ids = np.asarray(g["ids"][...]).reshape(-1)
            fem_eids = np.asarray(g["fem_eids"][...]).reshape(-1)
            args_arr = (
                np.asarray(g["args"][...])
                if "args" in g else np.zeros((len(ids), 0))
            )
            args_str = g["args_str"][...] if "args_str" in g else None
            # ADR 0049: inline connectivity for node-pair (fem_eid<0) rows —
            # endpoints with no neutral gmsh cell to source from.
            inline_conn = (
                g["inline_connectivity"][...]
                if "inline_connectivity" in g else None
            )
            type_token = type_group_name
            if "type" in g.attrs:
                attr_v = g.attrs["type"]
                if isinstance(attr_v, bytes):
                    type_token = attr_v.decode("utf-8", "replace")
                else:
                    type_token = str(attr_v)
            n_rows = min(len(ids), len(fem_eids))
            for i in range(n_rows):
                row_args: list[float | int | str] = []
                if args_arr.ndim == 2 and args_arr.shape[1] > 0:
                    for j in range(args_arr.shape[1]):
                        if args_str is not None:
                            s = args_str[i, j]
                            if isinstance(s, bytes):
                                s = s.decode("utf-8", "replace")
                            if s != "":
                                row_args.append(str(s))
                                continue
                        v = args_arr[i, j]
                        if np.isnan(v):
                            row_args.append(float("nan"))
                            continue
                        # Recover int when whole, mirroring the writer.
                        if float(v).is_integer():
                            row_args.append(int(v))
                        else:
                            row_args.append(float(v))
                # Trim TRAILING ragged-pad cells: the type group stores a
                # rectangular (N, max_tail) matrix, so a row shorter than
                # the group's widest sibling (e.g. an absorbing side panel
                # next to bottom panels carrying ``-fx <tag>``) is padded
                # at the END with NaN + empty-string — replaying those
                # pads would emit literal ``nan`` args.  Interior NaNs
                # (the orientation-inject placeholder tail) are real slots
                # and stay.
                while row_args and isinstance(row_args[-1], float) and np.isnan(
                    row_args[-1]
                ):
                    row_args.pop()
                fem_eid = int(fem_eids[i])
                has_inline = (
                    inline_conn is not None
                    and fem_eid < 0
                    and i < len(inline_conn)
                    and len(inline_conn[i]) > 0
                )
                if slot_types.active and (has_inline or fem_eid > 0):
                    if has_inline:
                        assert inline_conn is not None
                        n_nodes = len(inline_conn[i])
                    elif fem_eid in arity:
                        n_nodes = arity[fem_eid]
                    else:
                        raise MalformedH5Error(
                            f"/opensees/element_meta/{type_group_name}: "
                            f"element {int(ids[i])} is fanned out from FEM "
                            f"element {fem_eid}, which the archive's neutral "
                            "zone does not hold.")
                    row_args = list(slot_types.recover(
                        "element", int(ids[i]), type_token, row_args,
                        nodes=n_nodes))
                # ADR 0049: a node-pair row (fem_eid<0) restores its
                # connectivity from inline_connectivity and re-prepends it to
                # args, so the record is fully formed (connectivity set + args
                # carry the iNode/jNode prefix) for tcl/py/live re-emit AND
                # byte-stable on H5 re-write (the writer re-slices args by
                # len(connectivity) and re-stores inline_connectivity).  PG
                # rows keep connectivity=() and are re-attached later from the
                # FEM via _rehydrate_element_connectivity.
                conn: tuple[int, ...] = ()
                if has_inline:
                    assert inline_conn is not None
                    conn = tuple(int(c) for c in inline_conn[i])
                    row_args = [*conn, *row_args]
                out.append(ElementRecord(
                    type_token=type_token,
                    tag=int(ids[i]),
                    args=tuple(row_args),
                    connectivity=conn,
                    fem_eid=int(fem_eids[i]),
                ))
        return tuple(out)

    @staticmethod
    def _load_bcs(
        model: Any,
    ) -> "tuple[tuple[FixRecord, ...], tuple[MassRecord, ...]]":
        """Walk ``/opensees/bcs`` into typed :class:`FixRecord` /
        :class:`MassRecord` sequences."""
        f = model.handle
        if "opensees" not in f or "bcs" not in f["opensees"]:
            return ((), ())
        bcs = f["opensees/bcs"]
        fixes: list[FixRecord] = []
        masses: list[MassRecord] = []
        if "fix" in bcs:
            for row in bcs["fix"][:]:
                tag = int(_decode(row["target"]))
                dofs = tuple(int(d) for d in row["dofs"])
                fixes.append(FixRecord(tag=tag, dofs=dofs))
        if "mass" in bcs:
            for row in bcs["mass"][:]:
                tag = int(_decode(row["target"]))
                # The writer stores zero-padded slots; preserve the
                # padding so byte-equivalence on re-emit holds.
                values = tuple(float(v) for v in row["values"])
                masses.append(MassRecord(tag=tag, values=values))
        return tuple(fixes), tuple(masses)

    @staticmethod
    def _load_mass_from_model(model: Any) -> bool:
        """Read ``/opensees/bcs@mass_from_model`` (opensees 2.22.0).

        Absent means the bridge streamed every mass into
        ``/opensees/bcs/mass`` (every file before 2.22.0).  Any value
        other than the integer scalar 1 (an array, a string, a float, 0)
        is a corrupt marker and raises ``MalformedH5Error``.
        """
        import numpy as np

        from .emitter.h5_reader import MalformedH5Error

        f = model.handle
        if "opensees" not in f or "bcs" not in f["opensees"]:
            return False
        attrs = f["opensees/bcs"].attrs
        if "mass_from_model" not in attrs:
            return False
        raw = attrs["mass_from_model"]
        arr = np.asarray(raw)
        if (
            arr.shape != ()
            or not np.issubdtype(arr.dtype, np.integer)
            or int(arr) != 1
        ):
            raise MalformedH5Error(
                f"/opensees/bcs@mass_from_model is {raw!r}; the writer "
                "only stamps 1."
            )
        return True

    def _snapshot_mass_records(self) -> "tuple[MassRecord, ...]":
        """The ``mass_from_model()`` masses, as the forward bridge emits them.

        Mirrors ``BuiltModel._emit_masses``: each ``fem.nodes.masses`` entry
        maps onto its node's effective ndf (``/opensees/nodes_ndf``, else
        the envelope) through ``broker_mass_components``, in snapshot
        order.  Empty unless the archive is marked.
        """
        if not self._mass_from_model:
            return ()
        from ._internal.build.patterns import broker_mass_components

        out: list[MassRecord] = []
        for m in self._fem.nodes.masses:
            nid = int(m.node_id)
            ndf = int(self._nodes_ndf.get(nid, self._ndf))
            out.append(MassRecord(
                tag=nid,
                values=tuple(float(v) for v in broker_mass_components(
                    m.mass, ndf, int(self._ndm), node=nid)),
            ))
        return tuple(out)

    @staticmethod
    def _load_analysis(
        model: Any,
    ) -> "tuple[dict[str, Any], tuple[int, float | None] | None]":
        """Read ``/opensees/analysis`` into a flat attrs dict.

        Returns the attrs dict (mirroring ``H5Emitter._analysis_attrs``)
        plus the ``(steps, dt)`` tuple from ``analyze_steps`` /
        ``analyze_dt`` when present.
        """
        f = model.handle
        if "opensees" not in f or "analysis" not in f["opensees"]:
            return {}, None
        a = f["opensees/analysis"]
        attrs: dict[str, Any] = {}
        analyze_call: "tuple[int, float | None] | None" = None
        for key, value in a.attrs.items():
            decoded = _decode(value)
            if key == "analyze_steps":
                steps = int(decoded)
                # Preserve dt if also stamped.
                dt: float | None = None
                if "analyze_dt" in a.attrs:
                    dt_raw = a.attrs["analyze_dt"]
                    dt_dec = _decode(dt_raw)
                    if isinstance(dt_dec, (int, float)):
                        dt = float(dt_dec)
                analyze_call = (steps, dt)
                continue
            if key == "analyze_dt":
                continue  # consumed alongside analyze_steps
            # Tuple-shaped attrs (handler_args, system_args, ...) come
            # back as numpy arrays; keep them as tuples in the dict so
            # the replay path can splat them.
            try:
                import numpy as np

                if isinstance(decoded, np.ndarray):
                    decoded = tuple(decoded.tolist())
            except ImportError:  # pragma: no cover - numpy is a hard dep
                pass
            attrs[key] = decoded
        return attrs, analyze_call

    # ==================================================================
    # Private — emit helpers
    # ==================================================================

    def _deck_materials(
        self,
    ) -> "tuple[tuple[MaterialRecord, ...], tuple[MaterialRecord, ...]]":
        """The uniaxial and nD records in the bridge's emit order (#1814).

        A model read from a file reorders its store-order records
        (:func:`_materials_in_emit_order`); one made from the emitter's
        buffers (:meth:`from_compose_buffers`, no ``_opensees_version``)
        already holds them in call order. Only the deck targets need it:
        the ``h5`` rewrite keys each record by name.
        """
        uniaxial = self._materials_by_family.get("uniaxial", ())
        nd = self._materials_by_family.get("nd", ())
        if self._opensees_version is None:
            return tuple(uniaxial), tuple(nd)
        return (
            _materials_in_emit_order(
                uniaxial, "uniaxialMaterial", self._program, self._declarations),
            _materials_in_emit_order(
                nd, "nDMaterial", self._program, self._declarations),
        )

    def _replay_order(self) -> "_ReplayOrder | None":
        """The bridge's emit order for the deck targets (K R1b-S1, #2193).

        ``None`` (the fixed category order) for a model made from the
        emitter's buffers (no ``_opensees_version``: it holds its records
        in call order already) and for an archive whose
        ``/opensees/decls@program_decl`` is not ``"complete"`` (every file
        below opensees 2.31.0, and a ``to_h5`` rewrite of one): such a
        file records no order to merge by.

        A partitioned archive (a ``partition_open`` call in its program)
        records the ADR 0027 emit, which declares every material and
        series above the partition blocks that hold the nodes and
        elements. Its order sorts each unit by the ``_emit_flat`` section
        first (:meth:`_ReplayOrder.section`, K R1b-S3b, #2277), so the
        replay writes the single-domain deck ``apeSees.tcl(flat=True)``
        writes.
        """
        from ._internal.compose import _ReplayOrder
        from .emitter.h5_reader import records_program_decl

        if (self._opensees_version is None
                or not records_program_decl(self._declarations)):
            return None
        return _ReplayOrder(self._program, self._declarations)

    def _equation_tie_rows(self) -> "tuple[Any, ...]":
        """The archived equation-tie lines: the global
        ``equationConstraint`` rows of :attr:`_mp_constraints` without the
        ``apeSees.equation_constraint`` rows, which are the last ones, then
        every stage block's (opensees 2.40.0; a user row is never staged)."""
        from .emitter.h5_reader import EquationConstraintRecordRO

        rows = [r for _i, r in self._mp_constraints
                if isinstance(r, EquationConstraintRecordRO)]
        staged = [r for st in self._stages for r in st.equation_constraints]
        return (*rows[:len(rows) - _user_equation_count(self._declarations)],
                *staged)

    def _stores_equation_lines(self) -> bool:
        """Whether the source archive stores its ``equationConstraint``
        lines (opensees 2.35.0); a model with no source version (made from
        the emitter's buffers) holds them."""
        from .emitter.h5_reader import archives_equation_constraints

        return (self._opensees_version is None
                or archives_equation_constraints(self._opensees_version))

    def _echoed_program(self) -> "tuple[Any, ...]":
        """The program the ``to_h5`` rewrite echoes: the source's, with a
        pre-2.35 source's user ``equationConstraint`` calls linked to the
        rows the rewrite stores (:func:`_link_user_equation_calls`)."""
        program = tuple(self._program)
        if not program or self._stores_equation_lines():
            return program
        return _link_user_equation_calls(
            program, _user_equation_count(self._declarations))

    def _populate_emitter(
        self, emitter: Any, *, flat: bool = False, deck: bool = False,
    ) -> None:
        """Walk the record graph and drive ``emitter`` through the
        schema-relevant Protocol methods.

        ``flat`` is :meth:`build`'s (``"tcl"`` / ``"py"`` only). ``deck``
        replays :meth:`_deck_stages` (the deck targets) instead of the
        stored stages, which the ``to_h5`` capture helpers walk as stored.

        This is the body of the tcl / py / live :meth:`build` targets.
        Delegates to
        :func:`apeGmsh.opensees._internal.compose._replay_into`
        which centralises the protocol-call order.

        For non-H5 targets we rehydrate each :class:`ElementRecord`'s
        connectivity from the broker FEM (the H5 writer dropped the
        connectivity prefix per
        :meth:`H5Emitter._write_element_argstack`).
        """
        from ._internal.compose import _replay_into, _replay_staged_into

        uniaxial, nd = self._deck_materials()
        simple_sections = tuple(
            s for s in self._sections if isinstance(s, SectionSimpleRecord)
        )
        complex_sections = tuple(
            s for s in self._sections if isinstance(s, SectionComplexRecord)
        )
        # ADR 0048: widen the per-node tuple to carry the effective ndf
        # the deck emitted, read back from ``/opensees/nodes_ndf`` (the
        # sole read-side ndf source — element-class inference cannot be
        # re-run from rehydrated ``ElementRecord``s). Emit ``-ndf K`` only
        # when it differs from the envelope ``self._ndf``; otherwise pass
        # ``None`` so the ``ops.model(ndm, ndf=K)`` directive supplies it
        # (elide-on-equal, matching the live emit and keeping re-emitted
        # decks byte-stable).
        def _ndf_or_none(nid: int) -> int | None:
            val = self._nodes_ndf.get(int(nid))
            if val is None or int(val) == int(self._ndf):
                return None
            return int(val)

        # Rehydrate connectivity per element from the broker FEM —
        # without this the tcl/py/live targets emit invalid element
        # calls (missing iNode / jNode prefix).
        elements_with_conn = self._rehydrate_element_connectivity(self._elements)

        # The interior of a LadrunoMembrane(pg=...) panel is not part of
        # the deck the bridge emitted (membrane_interior_nodes): the
        # replay skips the same nodes.
        skip = self.membrane_interior_nodes(elements_with_conn)
        nodes = tuple(
            (
                int(nid),
                (float(c[0]), float(c[1]), float(c[2])),
                _ndf_or_none(int(nid)),
            )
            for nid, c in zip(self._fem.nodes.ids, self._fem.nodes.coords)
            if int(nid) not in skip
        )

        # With no /opensees/decls the archive cannot say whether it had
        # apeSees.equation_constraint rows: the deck says so, at any version.
        # Every bridge emit writes the decls, so a 2.35 file without them is
        # a rewrite of a file below 2.25.0 (which lost its rows) or no
        # bridge's: neither proves its stored lines complete.
        if self._declarations is None:
            _equation_constraint_records(None)

        # g.reinforce deck-replay (A4 full): the bond material name→tag map
        # `emit_reinforce_ties` needs to resolve a tie's `-bond <name>` is the
        # `/opensees/names` sidecar (the forward bridge's name-alias map).
        # Perfect-bond ties don't consult it; bond ties fail loud if absent.
        reinforce_name_to_tag = {
            str(nm): int(tag) for nm, _kind, tag in self._names
        }

        replay_kwargs: "dict[str, Any]" = dict(
            ndm=self._ndm,
            ndf=self._ndf,
            nodes=nodes,
            uniaxial_materials=uniaxial,
            nd_materials=nd,
            simple_sections=simple_sections,
            complex_sections=complex_sections,
            transforms=self._transforms,
            beam_integrations=self._beam_integration,
            time_series=self._time_series,
            dampings=self._dampings,
            # A partitioned archive holds a fan-out region once per rank
            # that writes it; a deck declares each tag once.
            regions=_merge_region_rows(self._regions),
            elements=elements_with_conn,
            fixes=self._fixes,
            # ADR 0112 amendment 5: a marked archive re-streams the
            # snapshot masses after the explicit ones, as the bridge did.
            masses=self._masses + self._snapshot_mass_records(),
            patterns=self._patterns,
            recorders=self._recorders,
            fem=self._fem,
            initial_stress=self._initial_stress,
            # K1-8: the stored ramp tags, and the version compose checks
            # before reading them (2.27.0) or re-minting them (below it).
            initial_stress_param_tags=self._initial_stress_param_tags,
            opensees_version=self._opensees_version,
            analysis_attrs=dict(self._analysis_attrs),
            analyze_call=self._analyze_call,
            reinforce_name_to_tag=reinforce_name_to_tag,
            # Every equationConstraint line is an ``mp_constraints`` row
            # (:func:`_equation_rows`), the user rows of a pre-2.35 archive
            # included, so none replays as ``equation_constraints``.
            embedded_rebars=self._embedded_rebars,
            mp_constraints=self._mp_constraints,
            order=self._replay_order(),
        )

        # ADR 0055 P2.3: a staged archive re-emits through the staged
        # replay (global prefix with stage-owned topology filtered out,
        # then per-stage blocks).  The Live target raises upfront inside
        # _replay_staged_into.  Non-staged models take the flat path.
        if self._stages:
            _replay_staged_into(
                emitter,
                stages=self._deck_stages() if deck else self._stages,
                commands=self._commands,
                program=self._program, flat=flat,
                declarations=self._declarations,
                requires=self.replay_requires(), **replay_kwargs,
            )
        else:
            _replay_into(
                emitter, commands=self._commands, flat=flat, **replay_kwargs,
            )

    def membrane_interior_nodes(
        self, elements: "tuple[ElementRecord, ...] | None" = None,
    ) -> "frozenset[int]":
        """The fem nodes the archived deck did not declare: the interior of
        each ``LadrunoMembrane(pg=...)`` panel.

        The replay twin of the bridge's
        :func:`~apeGmsh.opensees._internal.build.ndf.membrane_interior_nodes`:
        the nodes of the membranes' physical-group cells (the ``pg`` read
        from ``/opensees/decl_params``) that no archived element touches,
        counting each membrane's ``-nodes`` / ``-hole`` / ``-supportNodes`` /
        ``-diaphragmNodes``.
        ``frozenset()`` for an archive with no ``pg=`` membrane, or one too
        old to carry ``/opensees/decl_params``.
        """
        decls = self._declarations
        if decls is None:
            return frozenset()
        pgs: list[str] = []
        for rows in decls.params.values():
            for row in rows:
                if row.type == "LadrunoMembrane":
                    pg = row.params.get("pg")
                    if isinstance(pg, str) and pg:
                        pgs.append(pg)
        if not pgs:
            return frozenset()
        from ._internal.build.pg_expand import expand_pg_to_elements

        cand: set[int] = set()
        for pg in dict.fromkeys(pgs):
            fan = expand_pg_to_elements(self._fem, pg)
            for _eid, conn in fan:
                cand.update(conn)
        if elements is None:
            elements = self._rehydrate_element_connectivity(self._elements)
        keep: set[int] = set()
        for rec in elements:
            keep.update(int(n) for n in rec.connectivity)
            if rec.type_token == "LadrunoMembrane":
                taking = False
                for a in rec.args:
                    if isinstance(a, str):
                        taking = a in (
                            "-nodes", "-hole", "-supportNodes",
                            "-diaphragmNodes",
                        )
                    elif taking and float(a) == int(float(a)):
                        keep.add(int(float(a)))
        return frozenset(cand - keep)

    def _rehydrate_element_connectivity(
        self, records: tuple[ElementRecord, ...],
    ) -> tuple[ElementRecord, ...]:
        """Re-attach connectivity prefix to records loaded from h5.

        The H5 writer drops the per-element connectivity prefix
        (``_write_element_argstack`` writes ``args[arity:]`` only).
        Tcl / Py / Live emitters need the full call shape:
        ``element <type> <tag> <iNode> <jNode> ... <transfTag>
        <integrationTag>``.  This helper looks up each FEM element
        id in ``self._fem.elements`` and prepends the connectivity to
        ``args``, returning fresh :class:`ElementRecord` instances.

        Records emitted outside a bridge fan-out
        (``fem_eid == MISSING_FEM_ELEMENT_ID``, i.e. ``-1``) are
        returned unchanged — their connectivity is unrecoverable
        from the FEM, and the H5 path tolerates the empty prefix.
        """
        if not records:
            return records
        try:
            fem_elem_index = self._build_fem_element_index()
        except Exception:
            # The broker doesn't expose ``.elements`` iteration the way
            # we expect — fall back to passing records through
            # unchanged (the H5 round-trip path doesn't need the
            # prefix anyway).
            return records
        out: list[ElementRecord] = []
        for rec in records:
            if rec.connectivity or rec.fem_eid <= 0:
                out.append(rec)
                continue
            conn = fem_elem_index.get(int(rec.fem_eid))
            if conn is None:
                out.append(rec)
                continue
            out.append(ElementRecord(
                type_token=rec.type_token,
                tag=rec.tag,
                args=(*conn, *rec.args),
                connectivity=conn,
                fem_eid=rec.fem_eid,
            ))
        return tuple(out)

    def _build_fem_element_index(self) -> dict[int, tuple[int, ...]]:
        """Return ``{fem_element_id: connectivity_tuple}`` over the FEM."""
        index: dict[int, tuple[int, ...]] = {}
        for group in self._fem.elements:
            ids = group.ids
            conn = group.connectivity
            for i in range(len(ids)):
                index[int(ids[i])] = tuple(int(c) for c in conn[i])
        return index

    def _populate_emitter_h5(
        self,
        emitter: "H5Emitter",
        initial_stress_param_tags: "Sequence[tuple[int, int, int]] | None" = None,
        embedded_rebars: "Sequence[Any] | None" = None,
    ) -> None:
        """H5-only population: skip ``model``+``node`` emit so the
        compose path keeps producing byte-equivalent output.

        The H5 emitter records the ``model``/``node`` calls in
        ``self._ndm`` / ``self._node_*`` buffers, but the broker
        side (:func:`_compose_model_h5`) writes the canonical neutral
        zone from ``self._fem`` directly — the bridge's own ``/meta``
        / ``/nodes`` are written only as a fallback when the broker
        path is unavailable.  Driving ``model`` / ``node`` here would
        leave duplicate or shadowed state on the emitter; the records
        we need on the H5 side are everything *after* nodes.
        """
        from ._internal.compose import _replay_into

        uniaxial = self._materials_by_family.get("uniaxial", ())
        nd = self._materials_by_family.get("nd", ())
        simple_sections = tuple(
            s for s in self._sections if isinstance(s, SectionSimpleRecord)
        )
        complex_sections = tuple(
            s for s in self._sections if isinstance(s, SectionComplexRecord)
        )
        # Set ndm / ndf on the H5 emitter so ``/meta`` carries the
        # right values when the broker zone is unavailable (fallback
        # path).  When the broker zone IS written, _compose_model_h5
        # overwrites ``/meta`` with the broker-stamped attrs and the
        # bridge's model() call is harmless.
        emitter.model(ndm=int(self._ndm), ndf=int(self._ndf))

        _replay_into(
            emitter,
            ndm=self._ndm,
            ndf=self._ndf,
            # nodes empty — the H5 emitter does NOT write /nodes
            # (the broker does); driving emitter.node() here would
            # leave dead state on the emitter.
            nodes=(),
            uniaxial_materials=uniaxial,
            nd_materials=nd,
            simple_sections=simple_sections,
            complex_sections=complex_sections,
            transforms=self._transforms,
            beam_integrations=self._beam_integration,
            time_series=self._time_series,
            dampings=self._dampings,
            # Echo the top-level regions so ``_write_regions`` writes the
            # group back (store order; the H5 emitter has no slot).
            regions=self._regions,
            elements=self._elements,
            fixes=self._fixes,
            masses=self._masses,
            patterns=self._patterns,
            recorders=self._recorders,
            analysis_attrs=dict(self._analysis_attrs),
            analyze_call=self._analyze_call,
            # K2b: the reinforce ties the rewrite stores (2.29.0): the
            # source's own rows, or for a pre-2.29 source the ties its
            # deck replay re-derives (:meth:`_echo_embedded_rebars`).
            embedded_rebars=(self._embedded_rebars if embedded_rebars is None
                             else tuple(embedded_rebars)),
            # The rewrite keeps the global MP rows.
            mp_constraints=self._mp_constraints,
            # ADR 0099: no deck here — ``H5Emitter.model`` only stores
            # ndm/ndf, so a builder-ndf bracket is never persisted as a
            # line and the INV-1 hoist would buy this path nothing.
            # Opting out keeps the archive-rewrite fixed point exactly
            # as it was, by construction rather than by argument.
            deck_ordering=False,
        )
        # ADR 0055 Phase 1: initial-stress does NOT route through
        # ``_replay_into`` on the H5 path — its emit helpers drive the
        # no-op'd ``step_hook_ramp`` / ``addToParameter`` and would NOT
        # persist the group.  Instead hand the declarative records to the
        # emitter side-channel (mirroring ``apeSees.h5``) so
        # ``_write_initial_stress`` re-emits the group on ``to_h5`` and the
        # round-trip stays byte-stable.  K1-8: with the stored ramp tags
        # (re-minted once for a pre-2.27 source, :meth:`_echo_param_tags`).
        emitter.set_initial_stress_records(
            self._initial_stress,
            param_tags=(self._initial_stress_param_tags
                        if initial_stress_param_tags is None
                        else initial_stress_param_tags))
        # ADR 0112 amendment 5: re-mark, never re-stream, so the rewrite
        # keeps the archive (and model_hash) a fixed point.
        if self._mass_from_model:
            emitter.mark_mass_from_model()

    def _echo_param_tags(
        self,
    ) -> "tuple[tuple[tuple[int, int, int], ...], tuple[Any, ...]]":
        """The parameter tags a rewrite stores (K1-8, opensees 2.27.0):
        ``(global ramp tags, stage records)``.

        A 2.27.0 file stores every one, so a source at or above
        ``PARAM_TAGS_FROM`` echoes its own. A source below it stores none;
        its replay re-mints them (the pre-2.27 tag-law waivers), and the
        rewrite stores what that replay mints, so it replays to the same
        deck and its own replay mints nothing. The capture replays the
        model once into a recorder that keeps only the parameter calls.
        That replay is flat, so a flip's row is ``(-1, pid)`` even when
        the source was partitioned.
        """
        from .emitter.h5_reader import archives_param_tags

        stages = tuple(self._stages)
        needs = bool(self._initial_stress) or any(
            st.initial_stress or st.activate_absorbing for st in stages)
        if (not needs or self._opensees_version is None
                or archives_param_tags(self._opensees_version)):
            return tuple(self._initial_stress_param_tags), stages

        import dataclasses
        import warnings

        from ._internal.compose import ReplaySkippedStreamWarning
        from .emitter.recording import RecordingEmitter

        keep = frozenset({"stage_open", "step_hook_ramp", "flip_element_stage"})

        class _ParamCalls(list):  # type: ignore[type-arg]
            def append(self, call: Any) -> None:
                if call[0] in keep:
                    super().append(call)

        capture = RecordingEmitter()
        capture.calls = _ParamCalls()
        with warnings.catch_warnings():
            # The capture is no deck; the build that makes one warns.
            warnings.simplefilter("ignore", ReplaySkippedStreamWarning)
            self._populate_emitter(capture)
        stage = -1
        ramps: "dict[int, dict[str, tuple[int, int, int]]]" = {}
        flips: "dict[int, list[int]]" = {}
        for name, args, kwargs in capture.calls:
            if name == "stage_open":
                stage += 1
            elif name == "step_hook_ramp":
                xx, yy, zz = (int(t) for t, _v in kwargs["targets"])
                ramps.setdefault(stage, {})[str(args[0])] = (xx, yy, zz)
            else:
                flips.setdefault(stage, []).append(int(args[0]))

        def ramp_tags(
            records: "Sequence[Any]", k: int,
        ) -> "tuple[tuple[int, int, int], ...]":
            held = ramps.get(k, {})
            missing = [r.name for r in records if r.name not in held]
            if missing:
                raise RuntimeError(
                    f"OpenSeesModel.to_h5: the replay of this pre-2.27 archive "
                    f"wrote no ramp for initial stress {missing}.")
            return tuple(held[r.name] for r in records)

        # The replay writes a flip for each record that resolves an element,
        # in record order, and none for one whose target is empty (allowed
        # before 2.27.0): such a record keeps an empty run of rows.
        from ._internal.build.records import ActivateAbsorbingRecord
        from ._internal.build.ownership import FemToOpsTagMap
        from ._internal.build.stage_emit import absorbing_ele_tags

        eid_to_tag = FemToOpsTagMap.from_pairs(
            (int(e.fem_eid), int(e.tag))
            for e in self._elements if int(e.fem_eid) >= 0)
        out = []
        for k, st in enumerate(stages):
            pids = iter(flips.get(k, []))
            rows: "list[tuple[tuple[int, int], ...]]" = []
            for pg, els in st.activate_absorbing:
                rec = ActivateAbsorbingRecord(pg=pg, elements=els)
                if not absorbing_ele_tags(rec, self._fem, eid_to_tag):
                    rows.append(())
                    continue
                pid = next(pids, None)
                if pid is None:
                    raise RuntimeError(
                        f"OpenSeesModel.to_h5: stage {st.name!r} of this "
                        "pre-2.27 archive: its replay wrote fewer absorbing "
                        "flips than its records address.")
                rows.append(((-1, pid),))
            if next(pids, None) is not None:
                raise RuntimeError(
                    f"OpenSeesModel.to_h5: stage {st.name!r} of this pre-2.27 "
                    "archive: its replay wrote more absorbing flips than its "
                    "records address.")
            out.append(dataclasses.replace(
                st,
                initial_stress_param_tags=ramp_tags(st.initial_stress, k),
                absorbing_param_tags=tuple(rows),
            ))
        return ramp_tags(self._initial_stress, -1), tuple(out)

    def _echo_embedded_rebars(self) -> "tuple[Any, ...]":
        """The reinforce ties a rewrite stores (K2b, opensees 2.29.0).

        A 2.29.0 file stores every tie, so a source at or above
        ``EMBEDDED_REBAR_FROM`` echoes its own rows. A source below it
        stores none; its deck replay re-derives the ties from the neutral
        zone (the pre-2.29 tag-law waiver), and the rewrite stores what
        that replay writes, so it replays to the same deck and its own
        replay derives nothing. The capture replays the model once into a
        recorder that keeps only the tie calls and their labels.
        """
        from ._internal.build.constraints_plan import reinforce_tie_records
        from .emitter.h5_reader import (
            EmbeddedRebarRecordRO, archives_embedded_rebar,
        )

        if (self._embedded_rebars or not reinforce_tie_records(self._fem)
                or self._opensees_version is None
                or archives_embedded_rebar(self._opensees_version)):
            return tuple(self._embedded_rebars)

        import warnings

        from ._internal.compose import ReplaySkippedStreamWarning
        from .emitter.recording import RecordingEmitter

        # A label belongs to the MP call right after it, so the other MP
        # verbs are kept too: one of them consumes a label a tie must not.
        keep = frozenset({
            "mp_constraint_comment", "embedded_rebar", "equalDOF",
            "equalDOF_mixed", "rigidLink", "rigidDiaphragm", "embeddedNode",
            "embedded_node", "equationConstraint", "contact", "contact_plane",
        })

        class _TieCalls(list):  # type: ignore[type-arg]
            def append(self, call: Any) -> None:
                if call[0] in keep:
                    super().append(call)

        capture = RecordingEmitter()
        capture.calls = _TieCalls()
        with warnings.catch_warnings():
            # The capture is no deck; the build that makes one warns.
            warnings.simplefilter("ignore", ReplaySkippedStreamWarning)
            self._populate_emitter(capture)
        out: "list[Any]" = []
        label = ""
        for name, args, _kwargs in capture.calls:
            if name == "mp_constraint_comment":
                label = str(args[0])
                continue
            if name != "embedded_rebar":
                label = ""
                continue
            out.append(EmbeddedRebarRecordRO(
                ele_tag=int(args[0]), args=tuple(args[1:]), name=label))
            label = ""
        return tuple(out)

    def _compose_h5(self, emitter: "H5Emitter", path: str) -> None:
        """Compose the H5 file at ``path`` using the shared composer.

        Note: this method is the **only** entry point on the class
        that opens the H5 file for writing, and even then the actual
        ``h5py.File("w", ...)`` call happens inside
        :func:`_compose_model_h5` — not here.  INV-3 enforcement
        target.
        """
        from ._internal.compose import _compose_model_h5

        # Build a fresh emitter with the H5-only population path so
        # the file's /opensees/... zone matches the source archive
        # (the caller's emitter instance only supplies the type).
        emitter_fresh: "H5Emitter" = type(emitter)(
            model_name=self._model_name,
            snapshot_id=self._snapshot_id,
            target_mode=self._target_mode,
        )
        # K1-8: the parameter tags the rewrite stores (a 2.27.0 file stores
        # every one): the source's own, or for a pre-2.27 source the tags
        # its replay re-mints, captured once.
        global_tags, stages = self._echo_param_tags()
        self._populate_emitter_h5(
            emitter_fresh, initial_stress_param_tags=global_tags,
            embedded_rebars=self._echo_embedded_rebars())
        # ADR 0055 Phase 2: echo the staged records back into capture
        # buckets so ``_write_stages`` re-emits the stages zone — the
        # from_h5 → to_h5 round trip is hash-stable by store-and-echo.
        if stages:
            emitter_fresh.restore_stage_blocks(stages)
        # P5.0b: echo the partition blocks back so /opensees/partitions
        # + the element_meta partition_ids columns survive the re-write
        # (must run AFTER _populate_emitter_h5 — the restore re-stamps
        # _element_ranks against the populated element pool).
        if self._partitions:
            emitter_fresh.restore_partition_blocks(self._partitions)
        # ADR 0114 R2/R3a: echo the emit order and the command rows. The
        # category-major replay above cannot regenerate the order, and it
        # passes no commands, so the echo is their only source here. A
        # source below 2.23.0 has no program: echoing that absence keeps
        # the replay's own tape out of the file, which is not the order the
        # bridge emitted.
        emitter_fresh.restore_program(
            self._echoed_program(), self._commands)
        # ADR 0114 D6: echo the solve stamp. ``@requires`` regenerates
        # from the echoed program's methods and the rewritten stores, so
        # it equals a current source's; a source below 2.33.0 gains the
        # value tokens its model implies ("mpco", "mpi"). A source
        # without a stamp (below 2.24.0) stays without one.
        if self._solve_stamp is not None:
            emitter_fresh.set_solve_stamp(
                will_solve=self._solve_stamp.will_solve,
                solve_mode=self._solve_stamp.solve_mode,
                solve_refusals=self._solve_stamp.solve_refusals,
                solve_refusals_flat=self._solve_stamp.solve_refusals_flat,
            )
        # ADR 0114 R5 (K1-6): echo the declarations; the replay keeps
        # every store's row order, so the rows columns still apply.
        if self._declarations is not None:
            emitter_fresh.restore_declarations(self._declarations)
        # ADR 0130 D4: echo the table verbatim, a refused row included.
        emitter_fresh.set_combinations(self._combinations.rows_for_rewrite())
        _compose_model_h5(
            self._fem,
            emitter_fresh,
            path,
            model_name=self._model_name,
            ndm=int(self._ndm),
            ndf=int(self._ndf),
            cuts=self._cuts,
            sweeps=self._sweeps,
            names=self._names,
            computed_sections=self._computed_sections,
            snapshot_id=self._snapshot_id or None,
            nodes_ndf=dict(self._nodes_ndf),
            geometry_nodes=self.membrane_interior_nodes(),
        )

    def _build_text(
        self, kind: Literal["tcl", "py"], out: "str | Path | None",
        *, flat: bool = False,
    ) -> str:
        """Render the deck for the ``tcl`` or ``py`` target.

        Returns the deck as a string; if ``out=`` is given, writes it
        to that path as well.
        """
        from ._target import OpenSeesTarget
        from .emitter.tcl import deck_backend

        self._refuse_aem_replay(kind)
        # The archive keeps the target's mode, never its machine paths
        # (opensees 2.36.0): the rebuilt deck stamps as the bridge's did.
        backend = deck_backend(OpenSeesTarget(mode=self._target_mode))
        # ADR 0134 D1/D2: an archive with ``mpm`` rows replays its particle
        # set too, seeded from the stored rows and the neutral-zone mesh,
        # beside the deck it writes and checked before either is written.
        mpm_rows = self._mpm_rows()
        particles = None
        stale = None
        if not mpm_rows and out is not None:
            # D1: a deck with no mpm rows drops the apeGmsh set the deck it
            # overwrites reads (decided here, removed once it is written).
            from ._mpm import stale_particle_set

            stale = stale_particle_set(str(out))
        if mpm_rows:
            if out is None:
                raise ValueError(
                    f"OpenSeesModel.build({kind!r}): the archive declares mpm "
                    "members, whose particle set is written beside the deck "
                    "as <deck stem>.particles.h5 (ADR 0134 D1); pass out= "
                    "for the deck's path.")
            from .mpm import prepare_particle_set

            particles = prepare_particle_set(
                self._fem, mpm_rows, str(out), model_units=self.units)
        emitter: "TclEmitter | PyEmitter"
        if kind == "tcl":
            from .emitter.tcl import TclEmitter

            emitter = TclEmitter(backend=backend)
        else:
            from .emitter.py import PyEmitter

            emitter = PyEmitter(backend=backend)
        if particles is not None:
            emitter.bind_particle_set(str(particles.path))
        self._populate_emitter(emitter, flat=flat, deck=True)
        text = "\n".join(emitter.lines()) + "\n"
        if particles is not None:
            from ._mpm import write_particle_set

            write_particle_set(particles)
        if out is not None:
            from ._mpm import write_deck_then_remove

            # D1: a stale set goes only once its deck is replaced.
            write_deck_then_remove(str(out), lambda f: f.write(text), stale)
        return text

    def _refuse_aem_replay(self, kind: str) -> None:
        """ADR 0146 D4: an AEM model always comes with its ``.aem.h5``, and the
        archive does not hold the block shapes that file needs."""
        if any(e.type_token == "LadrunoAEMInterface2D" for e in self._elements):
            raise NotImplementedError(
                f"OpenSeesModel.build({kind!r}): the archive declares AEM blocks, and a "
                "rebuilt deck would lack its .aem.h5. Emit it from the script that made the "
                "model")

    def _mpm_rows(self) -> "tuple[tuple[int | float | str, ...], ...]":
        """The archived ``mpm`` rows (ADR 0134 D2), the arguments after
        the token, in emit order."""
        return tuple(
            tuple(c.positional) for c in self._commands
            if c.method == "command" and c.token == "mpm")

    def _build_live(self) -> None:
        """Drive an in-process :class:`LiveOpsEmitter` over the deck.

        ADR 0019 INV-5: tag identity may diverge from a fresh
        :meth:`apeSees.run` for the same FEM.  Documented; not a bug.
        """
        # ADR 0055 P2.3 — staged guard BEFORE constructing the emitter:
        # ``LiveOpsEmitter()`` imports openseespy, so on an
        # openseespy-less interpreter (the curated CI gate) a staged
        # archive would die with ImportError before ever reaching the
        # staged-replay guard in ``_replay_staged_into``.  Same message
        # as that guard (kept there as defense in depth for direct
        # callers).
        if self._stages:
            raise NotImplementedError(
                "OpenSeesModel.build('live'): live re-emit of a staged "
                "archive is not supported (LiveOpsEmitter.stage_open "
                "raises). Use build('tcl') / build('py') for staged "
                "decks."
            )
        from .emitter.live import (
            MPM_LIVE_REFUSAL,
            LiveOpsEmitter,
            get_backend_info,
        )

        self._refuse_aem_replay("live")
        # ADR 0134 D1/D7: MPM is deck-only; refuse before the wipe.
        if self._mpm_rows():
            raise RuntimeError(
                "OpenSeesModel.build('live'): " + MPM_LIVE_REFUSAL.format(
                    what="mpm rows"))
        # ADR 0114 D6: a model whose flat replay needs the fork, an MPCO
        # build or an MPI system cannot be built into this domain; refuse
        # before the wipe, naming the gap. The flat replay's own need, not
        # the archive's partitioned deck's (``replay_requires``). An
        # archive without a stamp is judged on its stored chain alone.
        stamp = self._solve_stamp
        requires = self.replay_requires()
        if stamp is not None:
            stamp = replace(stamp, requires=requires)
        elif requires:
            stamp = SolveStamp(will_solve=True, requires=requires)
        refuse_live_requires(
            stamp, get_backend_info(),
            mpi_systems=tuple(
                s for s in self._archived_systems() if is_mpi_system(s)),
            pinned=tuple(t for t in requires
                         if t not in self._verbs_replay_requires()))
        emitter = LiveOpsEmitter(wipe=True)
        self._populate_emitter(emitter, deck=True)


def refuse_live_requires(
    stamp: "SolveStamp | None", backend: "BackendInfo", *,
    mpi_systems: "Sequence[str]" = (),
    pinned: "Sequence[str]" = (),
) -> None:
    """Raise when ``stamp.requires`` names a capability ``backend`` lacks.

    The tokens are :data:`~apeGmsh.opensees.emitter.caps.REQUIRES_TOKENS`.
    ``"fork"`` and ``"mpco"`` are met by a ``BackendInfo`` of kind
    ``"fork"`` (``ladrunoBuild()`` answered a sha; the fork builds the
    MPCO recorder, pip openseespy does not). ``"mpi"`` is never met: the
    live target is one in-process domain, not a multi-rank MPI run. Any
    other token is unknown to this bridge and refuses too: an archive
    from a newer bridge must not be solved on a guess. ``build('live')``
    hands in the flat replay's tokens
    (:meth:`OpenSeesModel.replay_requires`) and the MPI systems its chain
    declares (``mpi_systems``), which the message names. ``pinned`` are the
    tokens only the ``/opensees@target_mode`` pin adds (``"fork"`` for a
    fork-pinned archive whose verbs need no fork, opensees 2.36.0): the
    message names that attribute as their source, and ``@requires`` as the
    source of the rest.
    """
    if stamp is None or not stamp.requires:
        return
    from ._internal.build.errors import BridgeError

    missing = unmet_requires(stamp.requires, backend.kind)
    if not missing:
        return
    known = [t for t in missing if t in REQUIRES_TOKENS]
    unknown = [t for t in missing if t not in REQUIRES_TOKENS]
    hints: list[str] = []
    if any(t in ("fork", "mpco") for t in known):
        hints.append(
            "Run it with the Ladruno fork on PYTHONPATH (or "
            "APEGMSH_OPENSEES_BIN), or build('tcl') / build('py') and run "
            "the deck with a fork binary.")
    if "mpi" in known and mpi_systems:
        hints.append(
            "'mpi': this replay declares system "
            + ", ".join(repr(s) for s in mpi_systems)
            + ", which needs an MPI run that one in-process domain is "
            "not. Declare a serial system (UmfPack, ProfileSPD, ...) and "
            "archive the model again.")
    elif "mpi" in known:
        hints.append(
            "'mpi' needs a multi-rank MPI run, which one in-process domain "
            "is not; a partitioned model's own deck (apeSees.tcl() / .py()) "
            "runs under mpiexec.")
    if unknown:
        hints.append(
            "This bridge knows no backend that provides "
            + ", ".join(repr(t) for t in unknown)
            + "; the archive was written by a newer bridge.")
    from_verbs = [t for t in missing if t not in pinned]
    from_pin = [t for t in missing if t in pinned]
    sources: list[str] = []
    if from_verbs:
        sources.append(
            "the archive's verbs require "
            + ", ".join(repr(t) for t in from_verbs) + " (/opensees@requires)")
    if from_pin:
        sources.append(
            "the archive is pinned to "
            + ", ".join(repr(t) for t in from_pin)
            + " (/opensees@target_mode: the bridge was built with "
            "OpenSeesTarget(mode='fork'), which asserts the fork)")
    raise BridgeError(
        "OpenSeesModel.build('live'): " + " and ".join(sources)
        + f", but the bound openseespy is a "
        f"{backend.kind} build ({backend.source}). " + " ".join(hints)
    )


def unmet_requires(
    requires: "Sequence[str]", backend_kind: str,
) -> tuple[str, ...]:
    """The tokens of ``requires`` an in-process backend of kind
    ``backend_kind`` (``"fork"`` or ``"stock"``) does not meet: ``"fork"``
    and ``"mpco"`` unless it is the fork, ``"mpi"`` always (one process is
    not an MPI run), and every token this bridge does not know."""
    met = {"fork", "mpco"} if backend_kind == "fork" else set()
    return tuple(t for t in requires if t not in met)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _decode(value: Any) -> Any:
    """Decode an h5py compound-field bytes value (mirrors
    ``h5_reader._decode_bytes``)."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _merge_region_rows(
    regions: "Sequence[RegionRecord]",
) -> tuple[RegionRecord, ...]:
    """One region row per tag for the deck targets.

    A partitioned emit writes a fan-out region once per rank that holds a
    member, each row carrying that rank's subset (the
    ``/opensees/regions`` store keeps every row, so the H5 echo stays a
    fixed point). A deck declares a tag once, so rows sharing a tag merge
    by member union (:func:`_union_member_region_args`) when both are a
    member-list form the bridge's per-rank fan-out writes: ``-node ids``,
    ``-ele ids`` or ``-node ids -ele ids``. Two rows sharing a tag in any
    other shape (a ``-rayleigh`` or ``-damp`` tail, ``-eleRange``, an
    empty flag list) have no safe union and raise ``ValueError`` naming
    the tag: replaying both would redefine the region silently.
    """
    out: "list[RegionRecord]" = []
    by_tag: "dict[int, int]" = {}
    for rec in regions:
        tag = int(rec.tag)
        idx = by_tag.get(tag)
        if idx is None:
            by_tag[tag] = len(out)
            out.append(rec)
            continue
        merged = _union_member_region_args(out[idx].args, rec.args)
        if merged is None:
            raise ValueError(
                f"OpenSeesModel.build: /opensees/regions holds two rows for "
                f"region {tag} that are not both '-node ids', '-ele ids' or "
                f"'-node ids -ele ids' member lists ({out[idx].args!r} and "
                f"{rec.args!r}); a deck cannot declare the tag twice and "
                "there is no safe union."
            )
        out[idx] = RegionRecord(tag=tag, args=merged)
    return tuple(out)


def _split_member_region_args(
    args: "tuple[int | float | str, ...]",
) -> "tuple[list[int], list[int]] | None":
    """``(node_ids, ele_ids)`` of a member-list region tail, else ``None``.

    The accepted tails are exactly the three the bridge's per-rank region
    fan-out writes (``apesees.py`` recorder regions): ``-node ids``,
    ``-ele ids`` and ``-node ids -ele ids``, each flag once, ``-node``
    first, every list non-empty and integer. Anything else (another flag,
    a flag repeated or out of order, an empty list, a non-integer id) is
    ``None``.
    """
    lists: "dict[str, list[int]]" = {}
    flag: "str | None" = None
    for v in args:
        if isinstance(v, str):
            if v not in ("-node", "-ele") or v in lists:
                return None
            if flag is not None and not lists[flag]:
                return None
            if v == "-node" and "-ele" in lists:
                return None
            flag = v
            lists[v] = []
        elif flag is not None and isinstance(v, int) and not isinstance(v, bool):
            lists[flag].append(v)
        else:
            return None
    if flag is None or not lists[flag]:
        return None
    return lists.get("-node", []), lists.get("-ele", [])


def _union_member_region_args(
    old: "tuple[int | float | str, ...]",
    new: "tuple[int | float | str, ...]",
) -> "tuple[int | float | str, ...] | None":
    """Union two member-list region tails into one, as the flat deck writes it.

    Replay-only (the H5 writer keeps ``_h5_blocks._merge_node_region_args``,
    so what it archives, and ``model_hash``, do not change). Both tails
    must parse under :func:`_split_member_region_args`, else ``None``. The
    result is ``-node <union>`` then ``-ele <union>``, each list in
    first-occurrence order with duplicates dropped and each flag present
    only when its union is non-empty: the flat bridge's own
    ``-node … -ele …`` order. A rank row with only ``-node`` (it owns no
    element of the region) or only ``-ele`` merges the same way.
    """
    a = _split_member_region_args(old)
    b = _split_member_region_args(new)
    if a is None or b is None:
        return None

    def _union(first: "list[int]", second: "list[int]") -> "list[int]":
        seen = set(first)
        out = list(first)
        for v in second:
            if v not in seen:
                seen.add(v)
                out.append(v)
        return out

    nodes = _union(a[0], b[0])
    eles = _union(a[1], b[1])
    merged: "list[int | float | str]" = []
    if nodes:
        merged += ["-node", *nodes]
    if eles:
        merged += ["-ele", *eles]
    return tuple(merged)


def _resolve_lineage(
    path: str,
    fem: "FEMData",
    fem_root: str,
) -> Lineage:
    """Read ``/meta/lineage`` + recompute; build the Phase-6 chain.

    ADR 0021 INV-2 — never raises.  On any divergence between stored
    and recomputed hashes, appends a warning to :attr:`Lineage.warnings`
    with the :data:`LINEAGE_WARNING_PREFIX` prefix.  When ``/meta/
    lineage`` is absent (legacy file), the function recomputes the
    chain and emits a "lineage absent — legacy file" warning so the
    surface stays uniform.

    The function imports the lineage helpers lazily so the existing
    import-DAG polarity (apeGmsh.opensees ↛ apeGmsh.mesh at import
    time) stays intact.
    """
    import h5py

    from ._internal.lineage import (
        LINEAGE_GROUP,
        WARNING_PREFIX,
        compute_fem_hash,
        compute_model_hash,
        read_stored_lineage,
    )

    # Embedded FEM's snapshot_id is the authoritative ``fem_hash``
    # source — INV-1 byte-identity is the contract.
    try:
        fem_snapshot = str(fem.snapshot_id)
    except Exception:
        fem_snapshot = ""

    warnings_list: list[str] = []
    stored_fem: "str | None" = None
    stored_model: "str | None" = None
    recomputed_model: "str | None" = None

    try:
        with h5py.File(path, "r") as f:
            meta_path = _resolve_meta_path(fem_root)
            meta_grp = f.get(meta_path) if meta_path in f else None
            if meta_grp is not None and LINEAGE_GROUP in meta_grp:
                stored_fem, stored_model, _ = read_stored_lineage(meta_grp)
            else:
                warnings_list.append(
                    WARNING_PREFIX
                    + "lineage absent — legacy file; recomputed without "
                    "stored hashes to compare against."
                )

            # Recompute model_hash from the loaded /opensees zone.
            if "opensees" in f:
                try:
                    recomputed_model = compute_model_hash(
                        fem_snapshot, f["opensees"],
                    )
                except Exception as exc:
                    warnings_list.append(
                        WARNING_PREFIX
                        + f"model_hash recompute failed: {exc!r}"
                    )

            # Recompute fem_hash from the on-disk neutral zone — sanity
            # for INV-1.  Compare against fem.snapshot_id below.
            recomputed_fem: "str | None" = None
            neutral_grp = _resolve_neutral_group(f, fem_root)
            if neutral_grp is not None:
                try:
                    recomputed_fem = compute_fem_hash(neutral_grp)
                except Exception as exc:
                    warnings_list.append(
                        WARNING_PREFIX
                        + f"fem_hash recompute failed: {exc!r}"
                    )
    except OSError as exc:
        # File no longer accessible (deleted, locked).  Surface as a
        # warning; the broker is otherwise usable from already-loaded
        # in-memory state.
        warnings_list.append(
            WARNING_PREFIX
            + f"could not reopen file for lineage recompute: {exc!r}"
        )
        recomputed_fem = None

    # Compare stored vs recomputed.
    if stored_fem is not None and recomputed_fem is not None:
        if stored_fem != recomputed_fem:
            warnings_list.append(
                WARNING_PREFIX
                + "fem layer drift: stored fem_hash="
                f"{stored_fem!r} != recomputed {recomputed_fem!r}"
            )
    if stored_model is not None and recomputed_model is not None:
        if stored_model != recomputed_model:
            warnings_list.append(
                WARNING_PREFIX
                + "opensees layer drift: stored model_hash="
                f"{stored_model!r} != recomputed {recomputed_model!r}"
            )

    # The Lineage published to consumers carries the *recomputed*
    # values: they're the authoritative current state of the bytes on
    # disk.  Warnings record the divergence from what was stamped.
    return Lineage(
        fem_hash=fem_snapshot,
        model_hash=recomputed_model,
        warnings=tuple(warnings_list),
    )


def _resolve_meta_path(fem_root: str) -> str:
    """Return the relative path to the ``meta`` group under ``fem_root``."""
    if fem_root in ("", "/"):
        return "meta"
    return f"{fem_root.strip('/')}/meta"


def _resolve_neutral_group(f: Any, fem_root: str) -> Any:
    """Return the neutral-zone group, or ``None`` when absent."""
    if fem_root in ("", "/"):
        # Standalone model.h5 — neutral zone is at root.
        if "nodes" in f:
            return f
        return None
    key = fem_root.lstrip("/")
    if key not in f:
        return None
    return f[key]


def _refuse_bridge_only(path: str, fem_root: str, opensees_root: str) -> None:
    """Raise ``BridgeOnlyArchiveError`` when ``fem_root`` has no neutral zone.

    A bridge-only archive (a stamped ``meta`` under ``fem_root`` and the
    bridge zone at ``opensees_root``, but no ``nodes``, e.g. one written
    from a ``FEMStub``) cannot be replayed (#1797).  Checked up front so
    the caller sees a named refusal instead of h5py's raw ``KeyError``
    from deep inside the neutral-zone read.

    The bridge zone counts under ``fem_root`` (a standalone archive, or
    one nested whole under a group) or at ``opensees_root`` from the file
    root, where the typed reader reads it: a composed results file keeps
    ``/opensees`` at the root beside ``/model``, so ``fem_root="/model"``
    with no ``/model/nodes`` is refused too (#1880).  Any other file
    without a neutral zone (a missing ``fem_root`` group or ``meta``, a
    results-only file whose ``/meta`` is an unstamped lineage stub, a
    file with no bridge zone) is left to the reader's own errors,
    unchanged.
    """
    import h5py

    from .emitter.h5_reader import BridgeOnlyArchiveError

    key = fem_root.strip("/")
    bridge = opensees_root.strip("/")
    with h5py.File(path, "r") as f:
        if key and key not in f:
            return
        group = f[key] if key else f
        if "nodes" in group:
            return
        if "opensees" not in group and not (bridge and bridge in f):
            return
        if "meta" not in group or not str(
            group["meta"].attrs.get("schema_version", "")
        ):
            return
        prefix = f"/{key}/" if key else "/"
        present = ", ".join(prefix + name for name in sorted(group.keys()))
        raise BridgeOnlyArchiveError(
            f"{path}: the archive carries no FEM (no neutral zone: no "
            f"'nodes' group under {prefix}), so it cannot be replayed. "
            f"Zones present: {present}. It is a bridge-only archive, e.g. "
            "one written from a FEMStub; write it from an apeSees built on "
            "a real FEMData."
        )


def _resolve_fem_root_for_read(path: str, fem_root: str) -> str:
    """Resolve the neutral-zone root, auto-detecting composed results.h5.

    Composed results files (ADR 0020) embed the rich neutral zone under
    ``/model/`` while the file-root ``/meta`` carries only the results
    envelope's lineage stub (written by
    :meth:`NativeWriter._require_lineage_meta_group` — no
    ``schema_version``, no neutral zone).  A caller who passes a
    composed ``results.h5`` to :meth:`OpenSeesModel.from_h5` without
    overriding ``fem_root`` would otherwise read that stub and raise
    ``MalformedH5Error: /meta/schema_version attribute is empty``.

    When the standalone default (``"/"``) is in effect and the file has
    no root-level neutral zone but does carry a ``/model`` one,
    transparently resolve to ``/model`` so the embedded zone Just Works.
    Any explicit ``fem_root`` is honoured unchanged.  Probes children
    with ``in`` (never ``Group.get``) per the h5py optional-child
    hazard.
    """
    if fem_root not in ("", "/"):
        return fem_root
    import h5py

    with h5py.File(path, "r") as f:
        # A usable root-level neutral zone ⇒ standalone model.h5.
        root_has_neutral = (
            "meta" in f
            and "schema_version" in f["meta"].attrs
            and bool(str(f["meta"].attrs["schema_version"]))
            and "nodes" in f
        )
        if root_has_neutral:
            return fem_root
        # Composed-results signature: embedded /model carrying its own
        # meta + neutral zone.
        if "model" in f and "meta" in f["model"] and "nodes" in f["model"]:
            return "/model"
    return fem_root


