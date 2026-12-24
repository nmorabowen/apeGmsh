"""stage_emit: part of the ``build/`` package (S2-a split of ``_internal/build.py``)."""
from __future__ import annotations

import numbers
import re
from typing import TYPE_CHECKING

from typing import (
    Any,
    Callable,
    Iterable,
    Literal,
    Mapping,
    NamedTuple,
    Protocol,
    Sequence,
    TypeAlias,
)

from ..tag_allocator import TagAllocator
from .errors import BridgeError, TagPlanMiss, plan_owner
from .fork_types import ForkOnlyType, fork_only_lines
from .records import (
    ActivateAbsorbingRecord,
    InitialStressRecord,
    UpdateParameterRecord,
    ZeroVelocityRecord,
)
from .pg_expand import expand_pg_to_elements
from .ownership import (
    FemToOpsTagMap,
    SortedIntToInt,
    resolve_initial_stress_elements,
)


if TYPE_CHECKING:
    from ...emitter.base import Emitter
    from ..._target import BackendInfo
    from apeGmsh.mesh.FEMData import FEMData
    from ..tag_plan import TagPlan


class DeclCursor(Protocol):
    """Opens the declaration of the record whose calls follow (K1-6).

    The bridge's ``BuiltModel._decl_cursor`` gives an archival emitter one
    that forwards to ``H5Emitter.set_declaration``; a deck's does nothing.
    The writers below bracket each record's calls with :meth:`open` /
    :meth:`close`, so ``/opensees/program`` records the declaration that
    made each ``step_hook_ramp``, ``addToParameter``,
    ``flip_element_stage``, ``update_parameter``, ``set_node_vel`` and
    ``set_node_accel`` call: a proof at emit time, as for ``fix``.
    """

    def open(self, owner: object) -> None:
        """The calls that follow are ``owner``'s declaration's."""

    def close(self) -> None:
        """The calls that follow belong to no declaration."""


class _NoDeclCursor:
    """The cursor that opens nothing: a deck, and the archive replays of
    ``compose.py``, whose records carry no declaration row."""

    __slots__ = ()

    def open(self, owner: object) -> None:
        del owner

    def close(self) -> None:
        pass


#: The no-op :class:`DeclCursor`, the default where ``compose.py`` calls in.
NO_DECL_CURSOR: DeclCursor = _NoDeclCursor()


class ParameterSite(NamedTuple):
    """One place an emit declares ``parameter`` tags.

    ``record`` declares them, ``rank`` is the runtime rank whose
    ``partition_open`` block writes them (``None`` outside any block),
    ``verb`` is the emitter verb that writes them, and ``n_tags`` is how
    many it declares there: three for an initial stress (its XX, YY and
    ZZ ramps), one for a stage flip or update that resolves an element on
    that rank, none for one that resolves none. ``ele_tags`` are the
    OpenSees element tags a flip or update addresses on that rank, as the
    plan resolved them (empty for an initial stress).
    """

    record: Any
    rank: int | None
    verb: str
    n_tags: int
    ele_tags: tuple[int, ...] = ()


class PlannedParameter(NamedTuple):
    """One :class:`ParameterSite` as the tag plan numbers it.

    ``ele_tags`` are the site's resolved element tags, which the flip and
    update writers read instead of resolving the record again.
    """

    record: Any
    rank: int | None
    verb: str
    tags: tuple[int, ...]
    ele_tags: tuple[int, ...] = ()


#: The verbs that declare ``parameter`` tags, and how many each declares
#: per site: an initial stress's ramp (XX, YY, ZZ), and the one-shot
#: absorbing flip and ``s.update_parameter`` (one, or none on a rank that
#: holds none of the record's elements).
PARAMETER_VERBS: dict[str, frozenset[int]] = {
    "step_hook_ramp": frozenset({3}),
    "flip_element_stage": frozenset({0, 1}),
    "update_parameter": frozenset({0, 1}),
}


def initial_stress_sites(
    records: "Iterable[InitialStressRecord]",
) -> list[ParameterSite]:
    """The parameter site of each initial stress: three ramp tags, written
    once, outside any partition block."""
    return [ParameterSite(rec, None, "step_hook_ramp", 3) for rec in records]


def parameter_flip_sites(
    verb: str,
    records: "Sequence[ActivateAbsorbingRecord | UpdateParameterRecord]",
    ele_tags: "Sequence[tuple[int, ...]]",
    rank: int | None,
) -> list[ParameterSite]:
    """The parameter site of each flip or update record on ``rank``: one
    tag if it resolves an element there (``ele_tags``), else none."""
    if verb not in ("flip_element_stage", "update_parameter"):
        raise BridgeError(f"parameter_flip_sites: unknown verb {verb!r}.")
    if len(records) != len(ele_tags):
        raise BridgeError(
            "parameter_flip_sites: one element list per record is needed.")
    return [
        ParameterSite(rec, rank, verb, 1 if tags_ else 0, tuple(tags_))
        for rec, tags_ in zip(records, ele_tags)
    ]


def plan_parameters(
    sites: "Iterable[ParameterSite]", tags: TagAllocator,
) -> tuple[PlannedParameter, ...]:
    """Mint each site's ``parameter`` tags, in order.

    The allocation loop of the initial-stress, absorbing-flip and
    ``update_parameter`` emits, moved out of them (ADR 0114 D4, amended).
    The build's tag plan runs it once per emit mode over every site the
    mode's emit writes (``tag_plan._plan_parameters``); the two waived
    replay writers (:func:`replay_initial_stress_global`,
    :func:`replay_activate_absorbing`) run it over their own sites.
    """
    out: list[PlannedParameter] = []
    for site in sites:
        if site.n_tags not in PARAMETER_VERBS.get(site.verb, ()):
            raise BridgeError(
                f"plan_parameters: a {site.verb!r} site declares "
                f"{site.n_tags} parameter tags; the verbs and their counts "
                f"are {dict(PARAMETER_VERBS)}."
            )
        minted: list[int] = []
        for _ in range(site.n_tags):
            minted.append(tags.allocate("parameter"))
        out.append(PlannedParameter(
            site.record, site.rank, site.verb, tuple(minted), site.ele_tags))
    return tuple(out)


def number_parameters(
    sites: "Iterable[ParameterSite]",
    canonical: "Iterable[PlannedParameter]",
) -> tuple[PlannedParameter, ...]:
    """Each site's ``parameter`` tags, read from the canonical walk.

    ``canonical`` is :func:`plan_parameters`'s result over the flat
    emit's sites, one per record. A partitioned emit writes a flip or an
    update once per rank that holds its elements, each time with the tag
    the flat walk gave its record, so a tag is rank-invariant. A site
    that declares tags its record holds none of (or holds for another
    verb) raises :class:`TagPlanMiss`.
    """
    by_record: dict[int, PlannedParameter] = {}
    for line in canonical:
        if by_record.setdefault(id(line.record), line) is not line:
            raise TagPlanMiss(
                f"number_parameters: the canonical walk holds "
                f"{plan_owner(line.record)} twice; it declares one site per "
                "record (ADR 0114 D4, amended)."
            )
    out: list[PlannedParameter] = []
    for site in sites:
        if site.n_tags not in PARAMETER_VERBS.get(site.verb, ()):
            raise BridgeError(
                f"number_parameters: a {site.verb!r} site declares "
                f"{site.n_tags} parameter tags; the verbs and their counts "
                f"are {dict(PARAMETER_VERBS)}."
            )
        held: tuple[int, ...] = ()
        if site.n_tags:
            minted = by_record.get(id(site.record))
            if (minted is None or minted.record is not site.record
                    or minted.verb != site.verb
                    or len(minted.tags) != site.n_tags):
                raise TagPlanMiss(
                    f"the {site.verb!r} site of {plan_owner(site.record)} at "
                    f"rank {site.rank} declares {site.n_tags} parameter "
                    "tag(s) the canonical (flat-order) walk did not number "
                    "(ADR 0114 D4, amended)."
                )
            held = minted.tags
        out.append(PlannedParameter(
            site.record, site.rank, site.verb, held, site.ele_tags))
    return tuple(out)


def _planned_parameters(
    sites: "Sequence[ParameterSite]", tag_plan: "TagPlan",
) -> list[PlannedParameter]:
    """Each site as ``tag_plan`` numbers it, in order.

    The plan must hold each site's record at its rank, written by its
    verb, with as many tags as the site declares, or it raises
    :class:`TagPlanMiss` (ADR 0114 D4, amended).
    """
    return [tag_plan.parameters.line_at(site) for site in sites]


def write_planned_ramps(
    emitter: "Emitter", lines: "Iterable[PlannedParameter]",
    *, cursor: DeclCursor = NO_DECL_CURSOR,
) -> dict[str, tuple[int, int, int]]:
    """Write each planned initial-stress ramp; mint nothing.

    One :meth:`Emitter.step_hook_ramp` per line, under the line's three
    planned tags (XX, YY, ZZ), with the line's record's declaration open
    on ``cursor``. Returns ``{record_name: (xx, yy, zz)}``.
    """
    out: dict[str, tuple[int, int, int]] = {}
    for line in lines:
        if line.verb != "step_hook_ramp" or len(line.tags) != 3:
            raise BridgeError(
                f"write_planned_ramps: a {line.verb!r} line with "
                f"{len(line.tags)} tags is not an initial-stress ramp.")
        rec = line.record
        xx_tag, yy_tag, zz_tag = line.tags
        targets = (
            (xx_tag, rec.sigma_xx * rec.lambda_install),
            (yy_tag, rec.sigma_yy * rec.lambda_install),
            (zz_tag, rec.sigma_zz * rec.lambda_install),
        )
        cursor.open(rec)
        try:
            emitter.step_hook_ramp(
                name=rec.name,
                targets=targets,
                n_steps_to_full=float(rec.ramp_steps),
                phase="before",
            )
        finally:
            cursor.close()
        out[rec.name] = (xx_tag, yy_tag, zz_tag)
    return out


def emit_initial_stress_global(
    records: "Iterable[InitialStressRecord]",
    emitter: "Emitter",
    tag_plan: "TagPlan",
    *, cursor: DeclCursor,
) -> dict[str, tuple[int, int, int]]:
    """Emit the global side of each :class:`InitialStressRecord`.

    For each record, takes its three parameter tags (XX, YY, ZZ) from
    the build's tag plan (:func:`_planned_parameters`), then calls
    :meth:`Emitter.step_hook_ramp` (:func:`write_planned_ramps`), which
    bundles the dispatcher boilerplate (once), the parameter
    declarations, the per-step proc, and the dispatcher registration.

    Returns the mapping ``{record_name: (xx_tag, yy_tag, zz_tag)}`` so
    the per-rank ``addToParameter`` fan-out (see
    :func:`emit_initial_stress_addtoparameter`) can reach the same
    tags without re-allocating.
    """
    return write_planned_ramps(emitter, _planned_parameters(
        initial_stress_sites(records), tag_plan), cursor=cursor)


def replay_initial_stress_global(
    records: "Iterable[InitialStressRecord]",
    emitter: "Emitter",
    tags: TagAllocator,
) -> dict[str, tuple[int, int, int]]:
    """:func:`emit_initial_stress_global`, numbering the ramps from ``tags``.

    The standalone ramp writer, for the deck replay alone (the
    ``initial-stress-replay`` and ``staged-replay-params`` waivers of the
    tag-law ledger): the archive stores the declarative record, not its
    parameter tags, so the replay plans them from its own allocator
    through :func:`plan_parameters`, the loop the tag plan runs.
    """
    return write_planned_ramps(emitter, plan_parameters(
        initial_stress_sites(records), tags))


def emit_initial_stress_addtoparameter(
    records: "Iterable[InitialStressRecord]",
    emitter: "Emitter",
    fem: "FEMData",
    name_to_param_tags: dict[str, tuple[int, int, int]],
    fem_eid_to_ops_tag: "FemToOpsTagMap",
    element_owner: "SortedIntToInt | None" = None,
    partition_rank: int | None = None,
    *, cursor: DeclCursor = NO_DECL_CURSOR,
) -> None:
    """Emit ``addToParameter`` for each element covered by each record.

    Each record's calls run with its declaration open on ``cursor``.

    Per-rank semantics: if ``partition_rank`` is supplied (MP-mode
    emission inside a ``partition_open`` block), elements are filtered
    against ``element_owner`` and only owned elements emit.  Single-
    partition / flat callers pass ``partition_rank=None`` and the
    filter is skipped.

    Elements whose FEM id is in ``fem_eid_to_ops_tag`` but does NOT
    match this rank (in MP mode) are silently skipped — they belong
    to a different rank.  Elements whose FEM id is ABSENT from
    ``fem_eid_to_ops_tag`` entirely (e.g. the user passed an
    ``elements=[bad_id]`` that doesn't match any registered Element
    primitive) raise :class:`BridgeError` in single-partition mode
    so the user sees the mistake (red-team M6).  Under MP the same
    eid might legitimately be missing on this rank because it's
    owned by another rank — there we keep the silent-skip behaviour.
    """
    components = (
        ("commitStressIncrementXX", 0),
        ("commitStressIncrementYY", 1),
        ("commitStressIncrementZZ", 2),
    )
    is_partitioned_mode = partition_rank is not None
    for rec in records:
        param_tags = name_to_param_tags[rec.name]
        cursor.open(rec)
        try:
            for eid in resolve_initial_stress_elements(rec, fem):
                if is_partitioned_mode and element_owner is not None:
                    owner = element_owner.get(int(eid))
                    if owner is None or owner != partition_rank:
                        continue
                ops_tag = fem_eid_to_ops_tag.get(int(eid))
                if ops_tag is None:
                    if is_partitioned_mode:
                        continue  # owned by another rank; silent skip OK.
                    raise BridgeError(
                        f"initial_stress {rec.name!r}: element id {int(eid)} "
                        "is not registered with any Element primitive "
                        "(would silently no-op the addToParameter response).  "
                        "Either remove it from ``elements=`` or register the "
                        "matching Element primitive via "
                        "``ops.element.<Type>(pg=...)``."
                    )
                for response, idx in components:
                    emitter.addToParameter(
                        int(param_tags[idx]), int(ops_tag), response,
                    )
        finally:
            cursor.close()


def _flip_ele_tags(
    rec: "ActivateAbsorbingRecord | UpdateParameterRecord",
    fem: "FEMData",
    fem_eid_to_ops_tag: "FemToOpsTagMap",
    element_owner: "SortedIntToInt | None",
    partition_rank: int | None,
    unregistered: "Callable[[int], str]",
) -> tuple[int, ...]:
    """The OpenSees tags of ``rec``'s elements that ``partition_rank`` flips.

    ``rec`` targets its elements by ``pg`` or explicit ``elements``. In MP
    mode (``partition_rank`` set) only this rank's owned elements count,
    and an eid absent from ``fem_eid_to_ops_tag`` is skipped (it lives on
    another rank). In single-partition mode an absent eid raises
    :class:`BridgeError` with the message ``unregistered(eid)`` (the user
    named an element no primitive emitted).
    """
    if rec.elements is not None:
        eids: tuple[int, ...] = rec.elements
    elif rec.pg is not None:
        eids = tuple(eid for eid, _conn in expand_pg_to_elements(fem, rec.pg))
    else:  # pragma: no cover — validated at the call site
        eids = ()
    is_partitioned_mode = partition_rank is not None
    ops_tags: list[int] = []
    for eid in eids:
        if is_partitioned_mode and element_owner is not None:
            owner = element_owner.get(int(eid))
            if owner is None or owner != partition_rank:
                continue
        ops_tag = fem_eid_to_ops_tag.get(int(eid))
        if ops_tag is None:
            if is_partitioned_mode:
                continue  # owned by another rank; silent skip OK.
            raise BridgeError(unregistered(int(eid)))
        ops_tags.append(int(ops_tag))
    return tuple(ops_tags)


def update_parameter_ele_tags(
    rec: "UpdateParameterRecord",
    fem: "FEMData",
    fem_eid_to_ops_tag: "FemToOpsTagMap",
    element_owner: "SortedIntToInt | None" = None,
    partition_rank: int | None = None,
) -> tuple[int, ...]:
    """The OpenSees tags ``rec``'s ``updateParameter`` addresses on
    ``partition_rank`` (:func:`_flip_ele_tags`)."""
    def unregistered(eid: int) -> str:
        return (
            f"update_parameter {rec.name!r}: element id {eid} "
            "is not registered with any Element primitive (the "
            "updateParameter would silently no-op).  Either drop it "
            "from elements= or declare the matching Element "
            "primitive via ops.element.<Type>(pg=...)."
        )
    return _flip_ele_tags(rec, fem, fem_eid_to_ops_tag, element_owner,
                          partition_rank, unregistered)


def absorbing_ele_tags(
    rec: "ActivateAbsorbingRecord",
    fem: "FEMData",
    fem_eid_to_ops_tag: "FemToOpsTagMap",
    element_owner: "SortedIntToInt | None" = None,
    partition_rank: int | None = None,
) -> tuple[int, ...]:
    """The OpenSees tags ``rec``'s stage flip addresses on
    ``partition_rank`` (:func:`_flip_ele_tags`)."""
    def unregistered(eid: int) -> str:
        return (
            f"activate_absorbing: element id {eid} is not "
            "registered with any Element primitive (the stage flip "
            "would silently no-op).  Emit the absorbing elements via "
            "``ops.element.absorbing_boundary(skin=...)`` first."
        )
    return _flip_ele_tags(rec, fem, fem_eid_to_ops_tag, element_owner,
                          partition_rank, unregistered)


def emit_update_parameters(
    records: "Iterable[UpdateParameterRecord]",
    emitter: "Emitter",
    tag_plan: "TagPlan",
    partition_rank: int | None = None,
    *, cursor: DeclCursor,
) -> None:
    """Emit ``s.update_parameter`` for each record.

    Same per-rank contract as :func:`emit_activate_absorbing`: the two
    verbs drive the same OpenSees primitive, only the argv tail and the
    value differ. Each (record, rank) that addresses an element writes its
    own ``parameter`` tag, so each block is self-contained and a later
    stage may re-declare. The tag and the elements it addresses on
    ``partition_rank`` (:func:`update_parameter_ele_tags`, resolved once,
    by the build's tag plan) are the plan's; :func:`write_planned_flips`
    writes them.
    """
    lines = tag_plan.parameters.flip_lines(
        "update_parameter", tuple(records), partition_rank)
    write_planned_flips(emitter, lines, [line.ele_tags for line in lines],
                        cursor=cursor)


def emit_activate_absorbing(
    records: "Iterable[ActivateAbsorbingRecord]",
    emitter: "Emitter",
    tag_plan: "TagPlan",
    partition_rank: int | None = None,
    *, cursor: DeclCursor,
) -> None:
    """Emit the absorbing-boundary stage flip for each record (ADR 0054 AB-3).

    For each record, the one-shot ``parameter`` / ``addToParameter ...
    stage`` / ``updateParameter 1`` / ``remove parameter`` block via
    :meth:`Emitter.flip_element_stage`, over the OpenSees tags of its
    elements (``pg`` or explicit ``elements``) on ``partition_rank``.

    The build's tag plan resolves those elements once
    (:func:`absorbing_ele_tags`): in MP mode (``partition_rank`` set) only
    the rank's owned elements are flipped, and an eid absent from the
    element plan is skipped (it lives on another rank); in single-partition
    mode an absent eid is a hard :class:`BridgeError` (the user named an
    element no primitive emitted). Each (record, rank) that flips an
    element writes its own ``parameter`` tag, which the plan gives it, so
    each block is self-contained; :func:`write_planned_flips` writes it.
    """
    lines = tag_plan.parameters.flip_lines(
        "flip_element_stage", tuple(records), partition_rank)
    write_planned_flips(emitter, lines, [line.ele_tags for line in lines],
                        cursor=cursor)


def replay_activate_absorbing(
    records: "Iterable[ActivateAbsorbingRecord]",
    emitter: "Emitter",
    fem: "FEMData",
    fem_eid_to_ops_tag: "FemToOpsTagMap",
    tags: TagAllocator,
) -> None:
    """:func:`emit_activate_absorbing` on a flat deck, numbering the flips
    from ``tags``.

    The standalone flip writer, for the staged deck replay alone (the
    ``staged-replay-params`` waiver of the tag-law ledger): the archive
    stores no parameter tag, so the replay resolves each record's elements
    (:func:`absorbing_ele_tags`) and plans its tag from its own allocator
    through :func:`plan_parameters`, the loop the tag plan runs.
    """
    records = tuple(records)
    resolved = [
        absorbing_ele_tags(rec, fem, fem_eid_to_ops_tag) for rec in records]
    lines = plan_parameters(parameter_flip_sites(
        "flip_element_stage", records, resolved, None), tags)
    write_planned_flips(emitter, lines, resolved)


def write_planned_flips(
    emitter: "Emitter",
    lines: "Sequence[PlannedParameter]",
    ele_tags: "Sequence[tuple[int, ...]]",
    *, cursor: DeclCursor = NO_DECL_CURSOR,
) -> None:
    """Write each planned absorbing flip or update; mint nothing.

    Each call runs with its line's record's declaration open on
    ``cursor``.

    ``ele_tags`` holds, per line, the OpenSees tags its record addresses
    on the line's rank (:func:`absorbing_ele_tags`,
    :func:`update_parameter_ele_tags`). A line with a tag writes one
    :meth:`Emitter.flip_element_stage` or :meth:`Emitter.update_parameter`
    under it; a line without one (no element on its rank) writes nothing.
    """
    if len(lines) != len(ele_tags):
        raise BridgeError(
            "write_planned_flips: one element list per planned line is "
            "needed.")
    for line, ops_tags in zip(lines, ele_tags):
        if line.verb not in ("flip_element_stage", "update_parameter"):
            raise BridgeError(
                f"write_planned_flips: unknown verb {line.verb!r}; it "
                "writes flip_element_stage and update_parameter lines.")
        if len(line.tags) != (1 if ops_tags else 0):
            raise BridgeError(
                f"write_planned_flips: a {line.verb!r} line holds "
                f"{len(line.tags)} tags for {len(ops_tags)} elements; a "
                "line takes one tag iff it addresses an element.")
        if not line.tags:
            continue
        (pid,) = line.tags
        rec = line.record
        cursor.open(rec)
        try:
            if line.verb == "flip_element_stage":
                emitter.flip_element_stage(pid, ops_tags)
                continue
            args: tuple[str | int, ...] = (
                (rec.name,) if rec.mat_tag is None
                else (rec.name, int(rec.mat_tag))
            )
            emitter.update_parameter(pid, ops_tags, args, float(rec.value))
        finally:
            cursor.close()


def zero_velocity_targets_by_record(
    records: "Iterable[ZeroVelocityRecord]",
    all_node_ids: "Iterable[int]",
) -> "list[tuple[ZeroVelocityRecord, list[int]]]":
    """Resolve a stage's ``s.zero_velocities`` pool, record by record.

    ``nodes=None`` expands to ``all_node_ids`` (the whole domain). Each
    record keeps the nodes no earlier record named, in first-seen order,
    so a node named by two records is the first one's (the rule of
    ``BuiltModel._claim_ghost_fixes``) and the deck zeroes it once.
    Concatenated, the lists are :func:`zero_velocity_target_nodes`.
    """
    out: list[tuple[ZeroVelocityRecord, list[int]]] = []
    seen: set[int] = set()
    domain: tuple[int, ...] | None = None
    for rec in records:
        if rec.nodes is None:
            if domain is None:
                domain = tuple(int(n) for n in all_node_ids)
            targets: "Iterable[int]" = domain
        else:
            targets = rec.nodes
        mine: list[int] = []
        for nid in targets:
            n = int(nid)
            if n not in seen:
                seen.add(n)
                mine.append(n)
        out.append((rec, mine))
    return out


def zero_velocity_target_nodes(
    records: "Iterable[ZeroVelocityRecord]",
    all_node_ids: "Iterable[int]",
) -> "list[int]":
    """Resolve a stage's ``s.zero_velocities`` pool to its node list.

    ``nodes=None`` expands to ``all_node_ids`` (the whole domain).
    Order is first-seen; duplicates across records collapse, so calling
    the verb twice on overlapping sets does not double the deck.
    """
    return [n for _rec, nodes in zero_velocity_targets_by_record(
        records, all_node_ids) for n in nodes]


def emit_zero_velocities(
    nodes: "Iterable[int]",
    emitter: "Emitter",
    effective_ndf: "Mapping[int, int]",
    envelope_ndf: int,
) -> None:
    """Emit the nodal velocity / acceleration zeroing for ``nodes``.

    Per node, one ``setNodeVel`` then one ``setNodeAccel`` per DOF of
    that node's effective ndf (``effective_ndf`` is the ADR 0048
    inferred map; nodes absent from it fall back to the ``ops.model``
    envelope).  Both commands carry ``-commit`` — see
    :meth:`Emitter.set_node_vel` for why that is mandatory rather than
    cosmetic.
    """
    for nid in nodes:
        node = int(nid)
        ndf = int(effective_ndf.get(node, envelope_ndf))
        for dof in range(1, ndf + 1):
            emitter.set_node_vel(node, dof, 0.0)
        for dof in range(1, ndf + 1):
            emitter.set_node_accel(node, dof, 0.0)


def emit_zero_velocities_by_record(
    targets: "Iterable[tuple[ZeroVelocityRecord, Sequence[int]]]",
    emitter: "Emitter",
    effective_ndf: "Mapping[int, int]",
    envelope_ndf: int,
    *, cursor: DeclCursor,
) -> None:
    """:func:`emit_zero_velocities` over each record's nodes
    (:func:`zero_velocity_targets_by_record`), with the record's
    declaration open on ``cursor``. A record with no node left writes
    nothing; the deck is :func:`emit_zero_velocities` over the
    concatenated nodes."""
    for rec, nodes in targets:
        if not nodes:
            continue
        cursor.open(rec)
        try:
            emit_zero_velocities(nodes, emitter, effective_ndf, envelope_ndf)
        finally:
            cursor.close()


#: The nDMaterial classes whose flip to a plastic stage runs a
#: per-instance ``Elastic2Plastic()`` that ``updateMaterialStage`` gives
#: the first carrying element only.  ``stage/_builder.py`` re-exports
#: it as ``FIRST_ELEMENT_ONLY_PLASTIC_INIT``.
SWEPT_MATERIAL_CLASSES: frozenset[str] = frozenset(
    {"ManzariDafalias", "LadrunoSANISAND"},
)

#: The element type tokens, as the ``element`` verb receives them, whose
#: element hands ``materialState <tag>`` to every integration-point
#: material, mapped to where the nDMaterial tag sits in the verb's argv:
#: an index, or ``None`` for "the integer right before the first option
#: string" (``LadrunoUP``, whose node count varies with its shape).  The
#: tokens of ``stage/_builder.MATERIAL_STATE_ELEMENTS``, one per class
#: (``SixNodeTri`` emits ``tri6n``).
MATERIAL_STATE_ELEMENT_TOKENS: dict[str, int | None] = {
    "tri6n": 8,
    "FourNodeTetrahedron": 4,
    "SSPquad": 4,
    "SSPquadUP": 4,
    "SSPbrick": 8,
    "BezierTri6": 8,
    "BezierTet10": 10,
    "LadrunoUP": None,
    "LadrunoQuad": 4,
    "LadrunoCST": 3,
    "LadrunoLST": 6,
    "LadrunoBrick": 8,
    "LadrunoBrick20": 20,
}


#: The nDMaterial wrappers, by type token (the bridge class has the same
#: name), whose ``setParameter`` hands every name on to the material they
#: wrap, mapped to the argv index of that material's tag.  An element of
#: a wrapper over a swept material is a carrier of the swept material:
#: its ``materialState <tag>`` reaches the wrapped integration points.
#: Each entry is measured against the per-element reference
#: (``tests/opensees/integration/test_md_stage_route_elements.py``):
#: ``PlaneStrain`` on stock 3.8.0 and the fork, ``StagedStrain`` on the
#: fork build 79e062367.  ``LogStrain``, ``LogStrain2D`` and
#: ``InitDefGrad`` forward ``setParameter`` in the fork source too, but
#: are not listed: over ManzariDafalias the first two end the process
#: (``ManzariDafalias::getType`` exits, on 79e062367 and at ``FORK_PIN``
#: 100eb9ae alike: a fork defect), and ``InitDefGrad`` takes only a
#: finite-strain inner (``tests/opensees/integration/
#: test_md_stage_ladruno_at_pin.py`` pins all three outcomes).  The
#: stage close refuses a multi-element plastic flip reached through any
#: primitive outside this table, so it is the one resolution both sides
#: use.
MATERIAL_STATE_WRAPPERS: dict[str, int] = {
    "PlaneStrain": 0,
    "StagedStrain": 0,
}


class ForkBuildFloor(NamedTuple):
    """A Ladruno fork build floor that an emitted deck checks at its start.

    A deck cannot order two build shas, so the floor is proven by a
    ``probe`` command: one that every fork build at or after the floor
    registers, in the classic Tcl and the Python engines alike, while
    stock OpenSees and every older fork build lack it.  The deck that
    needs the floor stops with :func:`fork_floor_message` when the
    running build has no such command (#2504).
    """

    #: The command the running build must expose.
    probe: str
    #: The floor, as the message names it.
    floor: str
    #: What goes wrong below the floor, as the message names it.
    failure: str


#: The ``materialState`` forwarding of the Ladruno continuum solids.  Fork
#: commit ``64a0341a6`` (WP-124 C10) lets ``materialState`` through
#: ``LadrunoShell::isMaterialPointToken`` to ``forwardToMaterials``.
#: Without it these elements read the name as a per-point address and
#: drop it, so a flip reaches the first element only
#: (``updateMaterialStage``) or none (``setParameter``,
#: ``updateParameter``): measured on fork build 79e062367, and forwarding
#: bit for bit at ``FORK_PIN`` 100eb9ae.  ``ladrunoSchema`` enters the
#: fork in ``d9ff64c03``, a descendant of ``64a0341a6``, so every build
#: that registers it forwards.  A build that forwards but predates the
#: command is refused (fail closed).
LADRUNO_SOLID_MATERIAL_STATE_FLOOR = ForkBuildFloor(
    probe="ladrunoSchema",
    floor="a Ladruno fork build at or after FORK_PIN 100eb9ae "
          "(fork PR #859)",
    failure="the switch reaches the first element or none, and the run "
            "gives a wrong answer without a warning (apeGmsh issues #2445, "
            "#2504)",
)

#: Element class -> the fork build floor a ``materialState`` update of
#: one of its elements needs.  The five classes emit their class name as
#: their ``element`` token, so the key is both.  One table for both sides:
#: ``stage/_builder.py`` derives its fork-floor classes from it, and the
#: deck emitters guard on it (:class:`MaterialStageCarriers`).
MATERIAL_STATE_FORK_FLOOR: dict[str, ForkBuildFloor] = {
    cls: LADRUNO_SOLID_MATERIAL_STATE_FLOOR
    for cls in ("LadrunoQuad", "LadrunoCST", "LadrunoLST", "LadrunoBrick",
                "LadrunoBrick20")
}


def fork_floor_message(floor: ForkBuildFloor) -> str:
    """The error a deck stops with below ``floor``.

    One line of plain text, so both targets quote it as is: no Tcl
    substitution character and no backslash.
    """
    classes = ", ".join(sorted(
        cls for cls, f in MATERIAL_STATE_FORK_FLOOR.items() if f == floor))
    message = (
        f"apeGmsh: this deck switches materialState on {classes} "
        f"elements, which hand it to their materials only on "
        f"{floor.floor}. The running OpenSees has no {floor.probe} "
        "command, so it is stock OpenSees or an older fork build, where "
        f"{floor.failure}. Rebuild the Ladruno fork at or after FORK_PIN."
    )
    _refuse_tcl_syntax("fork_floor_message", message)
    return message


def _refuse_tcl_syntax(who: str, message: str) -> None:
    """Raise when ``message`` holds a character Tcl would substitute:
    both targets quote a guard message as is."""
    bad = sorted(set(message) & set('[]{}$"\\\n'))
    if bad:
        raise BridgeError(
            f"{who}: {bad!r} in the guard message would be read as Tcl "
            "syntax; reword it.")


#: The Ladruno fork commit that stops the ManzariDafalias constructors
#: resetting their class-wide stage flag.
MD_STATIC_FIX_COMMIT = "43b235bbb753113c3fdee7922e6e037c9ed138df"

#: The ``ladrunoSchema`` v1 capability that promises that fix
#: (``kCapabilities`` in the fork's ``SRC/interpreter/LadrunoSchema.h``,
#: listed at ``FORK_PIN`` ``3eb195bbc``).  The fork defines a capability's
#: absence as "older build, refuse", so a v0 schema, which predates every
#: name, lacks it.
MD_STAGE_FLAG_CAPABILITY = "mdStageFlagPreserved"


class ForkBuildCapability(NamedTuple):
    """A behaviour a Ladruno fork build must promise by name before an
    emitted deck runs on it (#2518).

    Some fixes change no command and no option token, so no
    :class:`ForkBuildFloor` probe can tell a fixed build from an older
    one, and a sha cannot be ordered.  ``ladrunoSchema`` v1 lists such
    behaviours in its ``capabilities``.  The deck asks the running build:
    one without ``ladrunoBuild`` (stock) runs on; one with it runs only
    when ``ladrunoSchema`` answers schema v1 whose ``capabilities`` list
    holds :attr:`capability`.  Every other answer stops the deck with
    :attr:`message`: no ``ladrunoSchema`` command, a call that fails, a
    v0 schema, another version, or a list without the name (fail closed,
    as ``_target`` reads any version but 0 and 1 as unknown).  A
    command-existence probe would not do: v0 builds register
    ``ladrunoSchema`` too.  The live route asks the engine it drives the
    same question (:func:`engine_has_capability`).
    """

    #: The ``capabilities`` entry the running build must list.
    capability: str
    #: The error the deck stops with.
    message: str


def engine_has_capability(
    guard: ForkBuildCapability, info: "BackendInfo", ops: object,
) -> bool:
    """Whether the engine ``ops``, which ``info`` describes, passes
    ``guard``, as the deck's check would answer on it.

    A readable schema (``info.schema``, v0 or v1) answers by its
    ``capabilities``: empty for v0.  Without one, only an engine with no
    ``ladrunoBuild`` command (stock) passes; a fork whose schema is
    unknown (``schema is None``: no ``ladrunoSchema``, a failing call,
    another version, a build that answers no sha) is refused, never
    passed (fail closed).
    """
    if info.schema is not None:
        return guard.capability in info.schema.capabilities
    return not hasattr(ops, "ladrunoBuild")  # apegmsh-lint: getattr-undefined-ok fork-only OpenSees command, the one fork signal; the deck guard asks the same


class ForkBuildAllowlist(NamedTuple):
    """Ladruno fork builds that an emitted deck accepts by exact sha.

    The deck asks the running build for ``ladrunoBuild``.  A build without
    the command runs on when :attr:`stock_runs` (stock OpenSees, which the
    guard says is right) and stops otherwise (a fork-only feature that
    stock ignores).  A build with it must answer one of :attr:`builds`,
    else the deck stops with :attr:`message`: an unknown, unmeasured or
    unanswering fork build is refused (fail closed).  Used where no
    command marks the fix, so no :class:`ForkBuildFloor` probe can
    (#2516).
    """

    #: The accepted ``ladrunoBuild()`` answers, 40 lowercase hex each.
    builds: tuple[str, ...]
    #: The error the deck stops with.
    message: str
    #: Whether a build without ``ladrunoBuild`` (stock) runs on.
    stock_runs: bool = True
    #: When set (with ``stock_runs`` False), a build without
    #: ``ladrunoBuild`` runs on iff its ``version`` answer starts with
    #: ``X.Y.Z`` at or after this; any other answer stops the deck.
    stock_min_version: "tuple[int, int, int] | None" = None


#: A check an emitted deck runs on the build at its start.
ForkBuildGuard: TypeAlias = (
    "ForkBuildFloor | ForkBuildAllowlist | ForkBuildCapability | ForkOnlyType")


#: The error :data:`MD_STATIC_RESET_GUARD` stops a deck with, and the live
#: route raises: one message on every route.
MD_STATIC_RESET_MESSAGE = (
    "apeGmsh: this model builds an element or material after a stage "
    "flipped the class-wide stage flag ManzariDafalias::mElastFlag of "
    "ManzariDafalias and LadrunoSANISAND, and solves before flipping "
    "it again. A Ladruno fork build without fork commit "
    f"{MD_STATIC_FIX_COMMIT[:9]} resets that flag in the material "
    "constructor, so every one of these materials would go back to "
    "elastic with no warning (apeGmsh issues #2444, #2518). The "
    "running OpenSees is a Ladruno fork build whose ladrunoSchema does "
    f"not report the {MD_STAGE_FLAG_CAPABILITY} capability, so it cannot "
    "be shown to carry the fix. Rebuild the Ladruno fork at FORK_PIN, "
    "flip the whole group again after the activation, or activate these "
    "elements before the flip."
)


#: The guard a deck whose solve could see the ManzariDafalias constructor
#: reset runs (:meth:`MaterialStageCarriers.solve_fork_guards`), and the
#: question the live route asks the engine it drives
#: (``LiveOpsEmitter``, :func:`engine_has_capability`).
MD_STATIC_RESET_GUARD = ForkBuildCapability(
    capability=MD_STAGE_FLAG_CAPABILITY, message=MD_STATIC_RESET_MESSAGE)


#: The ``ladrunoSchema`` v1 capability that promises ``recorder ladruno
#: ... -R tag -RN nodeTag`` (fork WP-234): the node channel records the
#: ``-R`` element nodes plus the ``-RN`` region's nodes.  A build without
#: it fails on the unknown ``-RN`` option or, older still, ignores it.
LADRUNO_NODE_REGION_CAPABILITY = "recorderLadrunoNodeRegion"

#: The error :data:`LADRUNO_NODE_REGION_GUARD` stops a deck with, and the
#: live route raises: one message on every route.
LADRUNO_NODE_REGION_MESSAGE = (
    "apeGmsh: this Ladruno recorder filters nodes and elements together "
    "(nodes_pg or nodes with elements_pg or elements), so it is emitted as "
    "two regions read by recorder ladruno -R and -RN (fork WP-234). One "
    "OpenSees region cannot hold both lists, so without -RN the nodes "
    "outside the recorded elements would be dropped with no error. The "
    "running OpenSees is a Ladruno fork build whose ladrunoSchema does not "
    f"report the {LADRUNO_NODE_REGION_CAPABILITY} capability. Rebuild the "
    "Ladruno fork at or after WP-234, or drop one of the two selectors."
)

#: The guard a deck with a ``recorder ladruno ... -RN`` line runs, and the
#: question the live route asks the engine it drives.
LADRUNO_NODE_REGION_GUARD = ForkBuildCapability(
    capability=LADRUNO_NODE_REGION_CAPABILITY,
    message=LADRUNO_NODE_REGION_MESSAGE)


#: The Ladruno fork merge that completes fork WP-202, WP-203 and WP-205:
#: ASD shell ``-pDelta``, ``responseSpectrumAnalysis -scale`` and
#: ``modalProperties`` after ``eigen -feast``.
C83_FORK_COMMIT = "c83ee812e1fa53d870004687e6b2a26e24e89d1d"

#: Fork builds measured for :data:`C83_FORK_COMMIT`, by exact
#: ``ladrunoBuild()`` sha: does the build carry it?  No command marks these
#: features, and a sha cannot be ordered, so a build joins only once its
#: ancestry is checked on the fork, and every fork build not listed
#: ``True`` is refused (fail closed).  A ``FORK_PIN`` bump adds its row (a
#: unit lock fails otherwise).
FORK_BUILD_HAS_C83: dict[str, bool] = {
    # FORK_PIN ladruno-v20261216 (3775e2685): c83ee812e is its ancestor
    # (GitHub compare: ahead 1159, behind 0). It is 3eb195bbc plus 571
    # commits, ending in the WP-306 MPM hardening merge.
    "3775e268551c247befb78c809ca7e9745c43cd6d": True,
    # ladruno-v20261123b (3eb195bbc): c83ee812e is its ancestor
    # (GitHub compare: ahead 588, behind 0). It is 23e0f0002 plus 121 commits: MPM two-phase particles (WP-232l,
    # OpenSees#1116), LadrunoRCConcrete add-ons (WP-241, WP-243), the
    # LadrunoNDFiber section (WP-245), the MPM footing track (WP-244),
    # `model testNDMaterial` (WP-248, OpenSees#1142) and the mpm usage
    # line naming every subcommand (OpenSees#1144).
    "3eb195bbccb8b78a8982267179a8a0b2b7e03977": True,
    # ladruno-v20261120 (23e0f0002): c83ee812e is its ancestor
    # (GitHub compare: ahead 467, behind 0). It is f9864cfec plus
    # 4 commits: WP-242, ASDShellQ4/T3 answer localAxes so
    # `recorder ladruno` writes their frames (OpenSees#1133).
    "23e0f000283675b935bfd1c00a4533550fa053e0": True,
    # ladruno-v20261119 (f9864cfec): c83ee812e is its ancestor
    # (GitHub compare: ahead 463, behind 0). It is cfe478254 plus
    # 4 commits: WP-235 `hingeStatus` beam response (OpenSees#1113)
    # and the LadrunoBondSlip reversal friction slider (OpenSees#1115).
    "f9864cfec04c92a4a602d202ffe3237e01004858": True,
    # ladruno-v20261118b (cfe478254): c83ee812e is its ancestor
    # (GitHub compare: ahead 459, behind 0). It is 3e738308c plus
    # 61 commits: WP-232k MPM soil models (SANISAND, HS/HSSmall at
    # particles), the new gridvel forms, `mpm stage`; mode F now applies
    # gridvel and refuses pforce/condForce (OpenSees#1109).
    "cfe47825407f2918081eb8083d5865206ddbfd69": True,
    # ladruno-v20261118 (3e738308c): c83ee812e is its ancestor
    # (GitHub compare: ahead 398, behind 0). It is 6ee968060 plus
    # 35 commits: MPM B-spline bases (WP-232i) and anti-locking F-bar
    # (WP-232j), the WP-234 recorder node region, and CPML late-time
    # stability.
    "3e738308c79846fe4bd76687d3af3c705a582c91": True,
    # ladruno-v20261116 (6ee968060): c83ee812e is its ancestor
    # (GitHub compare: ahead 363, behind 0). It is f0b9a1df6 plus
    # 68 commits: the crash-safe (SWMR) recorder and its torn-last-stage
    # rule, the MPM implicit mode A, writer presize and M0b measurements,
    # and the LadrunoIMKBeam -endZones loads.
    "6ee9680606e3d5d62c410d286547b8009d581159": True,
    # ladruno-v20261114 (f0b9a1df6): c83ee812e is its ancestor
    # (GitHub compare: ahead 295, behind 0). It is 6050d78e1 plus
    # 84 commits: the MPM driver, contracts and particle writer, and
    # the LadrunoHS, recorder and SANISAND fixes.
    "f0b9a1df699f9634fd89c5942d69d90fe5ad27c4": True,
    # ladruno-v20261103 (6050d78e1): c83ee812e is its ancestor
    # (GitHub compare: ahead 211, behind 0). It is 23d937bc4 plus
    # 123 commits: the LadrunoConcrete3D tangent, concrete integration,
    # beam-column, contact and integrator fixes.
    "6050d78e105bd4fc3a15ddb8ee521aa861a4dafe": True,
    # ladruno-v20261030b (23d937bc4): c83ee812e is its ancestor
    # (GitHub compare: ahead 88, behind 0). It is c9004f48d plus
    # 6 commits: summed material return codes saturate (Tri31,
    # FourNodeQuad, LadrunoQuad, Domain::update) and a recorder test.
    "23d937bc4011d1b29230671511531e23f777d78c": True,
    # ladruno-v20261030 (c9004f48d): c83ee812e is its ancestor
    # (GitHub compare: ahead 82, behind 0). It is 6ee6a04fd plus
    # 5 commits that change only LadrunoConcrete3D.
    "c9004f48db4849473c4e277665bc9fd63cb84f87": True,
    # ladruno-v20261029 (6ee6a04fd): c83ee812e is its ancestor
    # (GitHub compare: ahead 77, behind 0). It is 3 commits past
    # 9aadc76cc and changes only the release workflow.
    "6ee6a04fdc9e8a4699b9c483284151f80b48f701": True,
    # ladruno-v20261028: c83ee812e is its ancestor (GitHub
    # compare: ahead 74, behind 0).
    "9aadc76cc2fba68365d3d3d26a751fbb600f0228": True,
    # ladruno-v20261023: c83ee812e is its ancestor.
    "bdb69cea5a9fb17f474cb526e745ac5efb89b0be": True,
    # A build one commit past fork wp/209 (0f2e73c2e), on fork branch
    # build/86893bd: c83ee812e is its ancestor (GitHub compare: ahead 20,
    # behind 0).
    "86893bdf12a27799c73f5c0930b4c815d1b0592a": True,
    # The maintainer's venv build, which predates it: -pDelta runs without
    # the geometric stiffness, and modalProperties after eigen -feast exits
    # the process.
    "79e0623670c61c768357a01dff1477a4a0ef7e06": False,
}


def fork_build_has_c83(build: "str | None") -> bool:
    """Whether the build that answers ``ladrunoBuild()`` with ``build`` is
    measured to carry :data:`C83_FORK_COMMIT` (:data:`FORK_BUILD_HAS_C83`).

    ``None`` (stock, or a fork build without the stamp) and every unlisted
    sha are ``False``.
    """
    return FORK_BUILD_HAS_C83.get(build or "", False)


#: The error ``p_delta=True`` stops with below :data:`C83_FORK_COMMIT`:
#: the live route raises it and :data:`ASDSHELL_PDELTA_GUARD` stops a deck
#: with it.
ASDSHELL_PDELTA_MESSAGE = (
    "apeGmsh: p_delta=True on ASDShellQ4 or ASDShellT3 emits -pDelta, the "
    "initial-stress geometric stiffness of fork WP-205, which only a "
    "Ladruno fork build at or after fork commit "
    f"{C83_FORK_COMMIT[:9]} honours. Stock OpenSees and older fork builds "
    "accept the token and run without the geometric stiffness, a wrong "
    "answer with no warning (apeGmsh PR #2493). The running OpenSees has "
    "no ladrunoBuild command, or its ladrunoBuild sha is not one measured "
    "to carry that commit. Rebuild the Ladruno fork at FORK_PIN."
)

#: The guard a deck with an ASD shell ``-pDelta`` element runs: stock is
#: refused too, since it ignores the token.
ASDSHELL_PDELTA_GUARD = ForkBuildAllowlist(
    builds=tuple(sorted(
        sha for sha, ok in FORK_BUILD_HAS_C83.items() if ok)),
    message=ASDSHELL_PDELTA_MESSAGE,
    stock_runs=False)


def is_asdshell_p_delta(
    ele_type: str, args: "Sequence[int | float | str]",
) -> bool:
    """Whether ``element ele_type ... *args`` is an ASD shell with
    ``-pDelta``: the element the live route and :data:`ASDSHELL_PDELTA_GUARD`
    hold to :data:`C83_FORK_COMMIT`."""
    return ele_type in ("ASDShellQ4", "ASDShellT3") and "-pDelta" in args


#: The error :meth:`EigenResult.modal_properties` raises after
#: ``eigen_feast`` below :data:`C83_FORK_COMMIT`.
FEAST_MODAL_PROPERTIES_MESSAGE = (
    "EigenResult.modal_properties: modalProperties after eigen -feast "
    "needs a Ladruno fork build at or after fork commit "
    f"{C83_FORK_COMMIT[:9]} (fork WP-203). An older build ends the "
    "process (DomainModalProperties: inconsistent eigenvector matrix and "
    "ID), and the running build's ladrunoBuild sha is not one measured to "
    "carry that commit. Rebuild the Ladruno fork at FORK_PIN, or call "
    "apeSees.modal_properties, which runs its own ARPACK solve."
)


#: The Ladruno fork commit (fork WP-208) from which a
#: ``LadrunoMembrane`` with ``-diaphragmNodes`` or ``-f11``/``-f22``/
#: ``-f12`` passes the patch test: on ``c83ee812e``, which first parses
#: them, a uniform stretch reads ``R / (E t eps S)`` = 0.72 to 0.74.
MEMBRANE_WP208_FORK_COMMIT = "b6d3e3d212430c85760ec8f8e344c8a7bfbad92f"

#: Fork builds measured for :data:`MEMBRANE_WP208_FORK_COMMIT`, by exact
#: ``ladrunoBuild()`` sha.  No command marks WP-208, so no
#: :class:`ForkBuildFloor` probe can, and a sha cannot be ordered: a build
#: joins once its ancestry is checked on the fork (GitHub compare), and
#: every fork build not listed ``True`` is refused (fail closed).  A
#: ``FORK_PIN`` bump adds its row (a unit lock fails otherwise).
FORK_BUILD_HAS_MEMBRANE_WP208: dict[str, bool] = {
    # The floor commit itself.
    MEMBRANE_WP208_FORK_COMMIT: True,
    # FORK_PIN ladruno-v20261216 (3775e2685): b6d3e3d21 is its ancestor
    # (GitHub compare: ahead 1157, behind 0). It is 3eb195bbc plus 571
    # commits, ending in the WP-306 MPM hardening merge.
    "3775e268551c247befb78c809ca7e9745c43cd6d": True,
    # ladruno-v20261123b (3eb195bbc): b6d3e3d21 is its ancestor
    # (GitHub compare: ahead 586, behind 0). It is 23e0f0002 plus 121 commits: MPM two-phase particles (WP-232l,
    # OpenSees#1116), LadrunoRCConcrete add-ons (WP-241, WP-243), the
    # LadrunoNDFiber section (WP-245), the MPM footing track (WP-244),
    # `model testNDMaterial` (WP-248, OpenSees#1142) and the mpm usage
    # line naming every subcommand (OpenSees#1144).
    "3eb195bbccb8b78a8982267179a8a0b2b7e03977": True,
    # ladruno-v20261120 (23e0f0002): b6d3e3d21 is its ancestor
    # (GitHub compare: ahead 465, behind 0). It is f9864cfec plus
    # 4 commits: WP-242, ASDShellQ4/T3 answer localAxes so
    # `recorder ladruno` writes their frames (OpenSees#1133).
    "23e0f000283675b935bfd1c00a4533550fa053e0": True,
    # ladruno-v20261119 (f9864cfec): b6d3e3d21 is its ancestor
    # (GitHub compare: ahead 461, behind 0). It is cfe478254 plus
    # 4 commits: WP-235 `hingeStatus` beam response (OpenSees#1113)
    # and the LadrunoBondSlip reversal friction slider (OpenSees#1115).
    "f9864cfec04c92a4a602d202ffe3237e01004858": True,
    # ladruno-v20261118b (cfe478254): b6d3e3d21 is its ancestor
    # (GitHub compare: ahead 457, behind 0). It is 3e738308c plus
    # 61 commits: WP-232k MPM soil models (SANISAND, HS/HSSmall at
    # particles), the new gridvel forms, `mpm stage`; mode F now applies
    # gridvel and refuses pforce/condForce (OpenSees#1109).
    "cfe47825407f2918081eb8083d5865206ddbfd69": True,
    # ladruno-v20261118 (3e738308c): b6d3e3d21 is its ancestor
    # (GitHub compare: ahead 396, behind 0). It is 6ee968060 plus
    # 35 commits: MPM B-spline bases (WP-232i) and anti-locking F-bar
    # (WP-232j), the WP-234 recorder node region, and CPML late-time
    # stability.
    "3e738308c79846fe4bd76687d3af3c705a582c91": True,
    # ladruno-v20261116 (6ee968060): b6d3e3d21 is its ancestor
    # (GitHub compare: ahead 361, behind 0). It is f0b9a1df6 plus
    # 68 commits: the crash-safe (SWMR) recorder and its torn-last-stage
    # rule, the MPM implicit mode A, writer presize and M0b measurements,
    # and the LadrunoIMKBeam -endZones loads.
    "6ee9680606e3d5d62c410d286547b8009d581159": True,
    # ladruno-v20261114 (f0b9a1df6): b6d3e3d21 is its ancestor
    # (GitHub compare: ahead 293, behind 0). It is 6050d78e1 plus
    # 84 commits: the MPM driver, contracts and particle writer, and
    # the LadrunoHS, recorder and SANISAND fixes.
    "f0b9a1df699f9634fd89c5942d69d90fe5ad27c4": True,
    # ladruno-v20261103 (6050d78e1): b6d3e3d21 is its ancestor
    # (GitHub compare: ahead 209, behind 0). It is 23d937bc4 plus
    # 123 commits: the LadrunoConcrete3D tangent, concrete integration,
    # beam-column, contact and integrator fixes.
    "6050d78e105bd4fc3a15ddb8ee521aa861a4dafe": True,
    # ladruno-v20261030b (23d937bc4): b6d3e3d21 is its ancestor
    # (GitHub compare: ahead 86, behind 0). It is c9004f48d plus
    # 6 commits: summed material return codes saturate (Tri31,
    # FourNodeQuad, LadrunoQuad, Domain::update) and a recorder test.
    "23d937bc4011d1b29230671511531e23f777d78c": True,
    # ladruno-v20261030 (c9004f48d): b6d3e3d21 is its ancestor
    # (GitHub compare: ahead 80, behind 0). It is 6ee6a04fd plus
    # 5 commits that change only LadrunoConcrete3D.
    "c9004f48db4849473c4e277665bc9fd63cb84f87": True,
    # ladruno-v20261029 (6ee6a04fd): b6d3e3d21 is its ancestor
    # (GitHub compare: ahead 75, behind 0). It is 3 commits past
    # 9aadc76cc and changes only the release workflow.
    "6ee6a04fdc9e8a4699b9c483284151f80b48f701": True,
    # ladruno-v20261028 (compare: ahead 72, behind 0).
    "9aadc76cc2fba68365d3d3d26a751fbb600f0228": True,
    # ladruno-v20261023: b6d3e3d21 is its ancestor.
    "bdb69cea5a9fb17f474cb526e745ac5efb89b0be": True,
    # A ladruno build after the floor (compare: ahead 15, behind 0).
    "a8bcc07e901b99bad841357ee0b8a8d1de609aec": True,
    # A local build of fork wp/209 (0f2e73c2e, ahead 17 of the floor).
    "86893bdf12a27799c73f5c0930b4c815d1b0592a": True,
    # The maintainer's venv build, which predates c83ee812e.
    "79e0623670c61c768357a01dff1477a4a0ef7e06": False,
}


def fork_build_has_membrane_wp208(build: "str | None") -> bool:
    """Whether the build that answers ``ladrunoBuild()`` with ``build`` is
    measured to carry :data:`MEMBRANE_WP208_FORK_COMMIT`.

    ``None`` (stock, or a fork build without the stamp) and every unlisted
    sha are ``False``.
    """
    return FORK_BUILD_HAS_MEMBRANE_WP208.get(build or "", False)


#: The ``LadrunoMembrane`` options that need
#: :data:`MEMBRANE_WP208_FORK_COMMIT`.
MEMBRANE_WP208_OPTIONS = ("-diaphragmNodes", "-f11", "-f22", "-f12")

#: The error a ``LadrunoMembrane`` with :data:`MEMBRANE_WP208_OPTIONS`
#: stops with below the floor: the live route raises it and
#: :data:`MEMBRANE_WP208_GUARD` stops a deck with it.
MEMBRANE_WP208_MESSAGE = (
    "apeGmsh: this LadrunoMembrane uses diaphragm_nodes= or f11=, f22=, "
    "f12=, which give the right in-plane stiffness only on a Ladruno fork "
    "build at or after fork commit "
    f"{MEMBRANE_WP208_FORK_COMMIT[:9]} (fork WP-208). Fork build "
    "c83ee812e accepts them with an in-plane stiffness 26 to 28 percent "
    "low, a wrong answer with no warning, and older builds and stock "
    "OpenSees refuse them. The running OpenSees has no ladrunoBuild "
    "command, or its ladrunoBuild sha is not one measured to carry that "
    "commit. Rebuild the Ladruno fork at FORK_PIN."
)

#: The guard a deck with such a membrane runs: stock is refused too, since
#: it has no ``LadrunoMembrane``.
MEMBRANE_WP208_GUARD = ForkBuildAllowlist(
    builds=tuple(sorted(
        sha for sha, ok in FORK_BUILD_HAS_MEMBRANE_WP208.items() if ok)),
    message=MEMBRANE_WP208_MESSAGE,
    stock_runs=False)


def is_membrane_wp208(
    ele_type: str, args: "Sequence[int | float | str]",
) -> bool:
    """Whether ``element ele_type ... *args`` is a ``LadrunoMembrane`` with
    one of :data:`MEMBRANE_WP208_OPTIONS`: the element the live route and
    :data:`MEMBRANE_WP208_GUARD` hold to :data:`MEMBRANE_WP208_FORK_COMMIT`."""
    return ele_type == "LadrunoMembrane" and any(
        a in MEMBRANE_WP208_OPTIONS for a in args if isinstance(a, str))


#: The Ladruno fork commit from which every 3-D beam element the bridge
#: emits honours a 3-D ``eleLoad -beamUniform`` with a partial span or a
#: trapezoid (``wy wz wx aL bL [wyb wzb wxb]``, the fork's
#: ``Beam3dPartialUniformLoad``).  Fork WP-098 (``9d3c3216d``) adds the
#: load to ``ElasticTimoshenkoBeam3d``, ``DispBeamColumn3d`` and
#: ``LadrunoDispBeamColumn3d`` and makes ``ElasticBeam3d`` read the tail;
#: fork WP-200 (this commit, a descendant of ``9d3c3216d``) adds it to
#: the 3-D ``LadrunoIMKBeam``.  ``forceBeamColumn`` honoured it before;
#: ``LadrunoForceBeamColumn`` enters later (``9f4e92c77``) with it.
#: Fork build 79e062367, an ancestor of both, keeps only the start values
#: on ``elasticBeamColumn`` and drops the whole load on the other three
#: (``tests/opensees/live/test_beam_uniform_3d_trapezoid_live.py``).
BEAM3D_PARTIAL_LOAD_FORK_COMMIT = "34df942c75fa8006da7fa930d32645c0fd37b20f"

#: Fork builds measured for :data:`BEAM3D_PARTIAL_LOAD_FORK_COMMIT`, by
#: exact ``ladrunoBuild()`` sha.  No command marks the load, so no
#: :class:`ForkBuildFloor` probe can, and a sha cannot be ordered: a build
#: joins once its ancestry is checked on the fork by a GitHub compare
#: (a build GitHub cannot see is not listed), and every fork build not
#: listed ``True`` is refused
#: (fail closed).  A ``FORK_PIN`` bump adds its row (a unit lock fails
#: otherwise).
FORK_BUILD_HAS_BEAM3D_PARTIAL_LOAD: dict[str, bool] = {
    # The floor commit itself.
    BEAM3D_PARTIAL_LOAD_FORK_COMMIT: True,
    # FORK_PIN ladruno-v20261216 (3775e2685): 34df942c7 is its ancestor
    # (GitHub compare: ahead 1187, behind 0). It is 3eb195bbc plus 571
    # commits, ending in the WP-306 MPM hardening merge.
    "3775e268551c247befb78c809ca7e9745c43cd6d": True,
    # ladruno-v20261123b (3eb195bbc): 34df942c7 is its ancestor
    # (GitHub compare: ahead 616, behind 0). It is 23e0f0002 plus 121 commits: MPM two-phase particles (WP-232l,
    # OpenSees#1116), LadrunoRCConcrete add-ons (WP-241, WP-243), the
    # LadrunoNDFiber section (WP-245), the MPM footing track (WP-244),
    # `model testNDMaterial` (WP-248, OpenSees#1142) and the mpm usage
    # line naming every subcommand (OpenSees#1144).
    "3eb195bbccb8b78a8982267179a8a0b2b7e03977": True,
    # ladruno-v20261120 (23e0f0002): 34df942c7 is its ancestor
    # (GitHub compare: ahead 495, behind 0). It is f9864cfec plus
    # 4 commits: WP-242, ASDShellQ4/T3 answer localAxes so
    # `recorder ladruno` writes their frames (OpenSees#1133).
    "23e0f000283675b935bfd1c00a4533550fa053e0": True,
    # ladruno-v20261119 (f9864cfec): 34df942c7 is its ancestor
    # (GitHub compare: ahead 491, behind 0). It is cfe478254 plus
    # 4 commits: WP-235 `hingeStatus` beam response (OpenSees#1113)
    # and the LadrunoBondSlip reversal friction slider (OpenSees#1115).
    "f9864cfec04c92a4a602d202ffe3237e01004858": True,
    # ladruno-v20261118b (cfe478254): 34df942c7 is its ancestor
    # (GitHub compare: ahead 487, behind 0). It is 3e738308c plus
    # 61 commits: WP-232k MPM soil models (SANISAND, HS/HSSmall at
    # particles), the new gridvel forms, `mpm stage`; mode F now applies
    # gridvel and refuses pforce/condForce (OpenSees#1109).
    "cfe47825407f2918081eb8083d5865206ddbfd69": True,
    # ladruno-v20261118 (3e738308c): 34df942c7 is its ancestor
    # (GitHub compare: ahead 426, behind 0). It is 6ee968060 plus
    # 35 commits: MPM B-spline bases (WP-232i) and anti-locking F-bar
    # (WP-232j), the WP-234 recorder node region, and CPML late-time
    # stability.
    "3e738308c79846fe4bd76687d3af3c705a582c91": True,
    # ladruno-v20261116 (6ee968060): 34df942c7 is its ancestor
    # (GitHub compare: ahead 391, behind 0). It is f0b9a1df6 plus
    # 68 commits: the crash-safe (SWMR) recorder and its torn-last-stage
    # rule, the MPM implicit mode A, writer presize and M0b measurements,
    # and the LadrunoIMKBeam -endZones loads.
    "6ee9680606e3d5d62c410d286547b8009d581159": True,
    # ladruno-v20261114 (f0b9a1df6): 34df942c7 is its ancestor
    # (GitHub compare: ahead 323, behind 0). It is 6050d78e1 plus
    # 84 commits: the MPM driver, contracts and particle writer, and
    # the LadrunoHS, recorder and SANISAND fixes.
    "f0b9a1df699f9634fd89c5942d69d90fe5ad27c4": True,
    # ladruno-v20261103 (6050d78e1): 34df942c7 is its ancestor
    # (GitHub compare: ahead 239, behind 0). It is 23d937bc4 plus
    # 123 commits: the LadrunoConcrete3D tangent, concrete integration,
    # beam-column, contact and integrator fixes.
    "6050d78e105bd4fc3a15ddb8ee521aa861a4dafe": True,
    # ladruno-v20261030b (23d937bc4): 34df942c7 is its ancestor
    # (GitHub compare: ahead 116, behind 0). It is c9004f48d plus
    # 6 commits: summed material return codes saturate (Tri31,
    # FourNodeQuad, LadrunoQuad, Domain::update) and a recorder test.
    "23d937bc4011d1b29230671511531e23f777d78c": True,
    # ladruno-v20261030 (c9004f48d): 34df942c7 is its ancestor
    # (GitHub compare: ahead 110, behind 0). It is 6ee6a04fd plus
    # 5 commits that change only LadrunoConcrete3D.
    "c9004f48db4849473c4e277665bc9fd63cb84f87": True,
    # ladruno-v20261029 (6ee6a04fd): 34df942c7 is its ancestor
    # (GitHub compare: ahead 105, behind 0). It is 3 commits past
    # 9aadc76cc and changes only the release workflow.
    "6ee6a04fdc9e8a4699b9c483284151f80b48f701": True,
    # ladruno-v20261028 (compare: ahead 102, behind 0).
    "9aadc76cc2fba68365d3d3d26a751fbb600f0228": True,
    # ladruno-v20261023 (compare: ahead 35, behind 0); the live
    # oracle tests/opensees/live/test_beam_uniform_3d_trapezoid_live.py
    # passes on it.
    "bdb69cea5a9fb17f474cb526e745ac5efb89b0be": True,
    # Fork WP-208, b6d3e3d21 (compare: ahead 30, behind 0).
    "b6d3e3d212430c85760ec8f8e344c8a7bfbad92f": True,
    # A ladruno build after WP-208 (compare: ahead 45, behind 0).
    "a8bcc07e901b99bad841357ee0b8a8d1de609aec": True,
    # Fork branch build/86893bd, one commit past wp/209 (compare: ahead
    # 48, behind 0).
    "86893bdf12a27799c73f5c0930b4c815d1b0592a": True,
    # The maintainer's venv build, an ancestor of 9d3c3216d: the live
    # oracle fails 24 of its 28 cases on it.
    "79e0623670c61c768357a01dff1477a4a0ef7e06": False,
}


def fork_build_has_beam3d_partial_load(build: "str | None") -> bool:
    """Whether the build that answers ``ladrunoBuild()`` with ``build`` is
    measured to carry :data:`BEAM3D_PARTIAL_LOAD_FORK_COMMIT`.

    ``None`` (stock, or a fork build without the stamp) and every unlisted
    sha are ``False``.
    """
    return FORK_BUILD_HAS_BEAM3D_PARTIAL_LOAD.get(build or "", False)


#: The error a 3-D partial or trapezoidal ``-beamUniform`` stops with below
#: the floor: the live route raises it and
#: :data:`BEAM3D_PARTIAL_LOAD_GUARD` stops a deck with it.
BEAM3D_PARTIAL_LOAD_MESSAGE = (
    "apeGmsh: a 3-D eleLoad -type -beamUniform with a partial span or a "
    "trapezoid on any element but forceBeamColumn requires the Ladruno "
    "fork at or after fork commit "
    f"{BEAM3D_PARTIAL_LOAD_FORK_COMMIT[:9]} (fork WP-098 and WP-200). "
    "Older builds give a wrong answer with no warning: fork build "
    "79e062367 keeps only the start values on elasticBeamColumn and "
    "drops the whole load on ElasticTimoshenkoBeam, dispBeamColumn and "
    "LadrunoDispBeamColumn while analyze returns 0 (apeGmsh issues "
    "#2550, #2565). The running OpenSees has no ladrunoBuild command, or "
    "its ladrunoBuild sha is not one measured to carry that commit. "
    "Rebuild the Ladruno fork at FORK_PIN."
)

#: The guard a deck with a 3-D partial or trapezoidal ``-beamUniform``
#: runs: stock is refused too, as the live route always refused it.
BEAM3D_PARTIAL_LOAD_GUARD = ForkBuildAllowlist(
    builds=tuple(sorted(
        sha for sha, ok in FORK_BUILD_HAS_BEAM3D_PARTIAL_LOAD.items()
        if ok)),
    message=BEAM3D_PARTIAL_LOAD_MESSAGE,
    stock_runs=False)


def is_beam3d_partial_load(
    args: "Sequence[int | float | str]", ndm: int,
) -> bool:
    """Whether ``eleLoad *args`` in an ``ndm`` model is a 3-D
    ``-beamUniform`` with a partial span or a trapezoid: more than the
    three values ``wy wz wx`` after the type.  The load the live route and
    :data:`BEAM3D_PARTIAL_LOAD_GUARD` hold to
    :data:`BEAM3D_PARTIAL_LOAD_FORK_COMMIT`."""
    if ndm != 3 or "-type" not in args:
        return False
    at = list(args).index("-type")
    return (
        at + 1 < len(args) and args[at + 1] == "-beamUniform"
        and len(args) - (at + 2) > 3)


#: The element tokens whose 3-D partial or trapezoidal ``-beamUniform`` is
#: right only at or after :data:`BEAM3D_PARTIAL_LOAD_FORK_COMMIT`, counted
#: in the fork source by ``LOAD_TAG_Beam3dPartialUniformLoad`` branches:
#: ``ElasticBeam3d`` has one that ignores the tail before ``9d3c3216d``;
#: ``ElasticTimoshenkoBeam3d``, ``DispBeamColumn3d`` and
#: ``LadrunoDispBeamColumn3d`` gain theirs at ``9d3c3216d``;
#: ``LadrunoIMKBeam`` gains its at the floor; ``LadrunoForceBeamColumn``
#: first exists after the floor, so it needs it too.  Listed for the
#: record and the tests: the check itself refuses every token outside
#: :data:`BEAM3D_PARTIAL_LOAD_SAFE_ELEMENTS` (fail closed).
BEAM3D_PARTIAL_LOAD_FLOOR_ELEMENTS: frozenset[str] = frozenset({
    "elasticBeamColumn", "ElasticTimoshenkoBeam", "dispBeamColumn",
    "LadrunoDispBeamColumn", "LadrunoIMKBeam", "LadrunoForceBeamColumn",
})

#: The element tokens that honour the load without
#: :data:`BEAM3D_PARTIAL_LOAD_FORK_COMMIT`, though only on a build that
#: carries :data:`FORCE_BEAM_PARTIAL_LOAD_COMMIT`
#: (:data:`FORCE_BEAM_PARTIAL_LOAD_GUARD`).
BEAM3D_PARTIAL_LOAD_SAFE_ELEMENTS: frozenset[str] = frozenset({
    "forceBeamColumn",
})

#: The upstream OpenSees commit that makes ``ForceBeamColumn3d`` read the
#: tail of the 3-D partial load (``computeReactions`` and
#: ``computeSectionForces``).  Builds before it ignore the trapezoid part,
#: and the ``OPS_VERSION`` 3.6.0 tag, which predates it, carries no
#: partial-load branch at all.
FORCE_BEAM_PARTIAL_LOAD_COMMIT = "f4c791df6a5886cd0a98e08be29582ae691eaa1c"

#: The first ``OPS_VERSION`` every build of which carries
#: :data:`FORCE_BEAM_PARTIAL_LOAD_COMMIT`: upstream ``f1d16ac7f`` sets
#: "3.7.0" and descends from it (GitHub compare: ahead 212, behind 0), and
#: tag v3.7.0 contains it.  "3.6.0" names builds on both sides (tag v3.6.0
#: is 652 commits behind it), so a build that answers 3.6.0 is refused,
#: openseespy 3.6.0.3 included although it carries the fix.
FORCE_BEAM_PARTIAL_LOAD_STOCK_VERSION: tuple[int, int, int] = (3, 7, 0)

#: Fork builds measured for :data:`FORCE_BEAM_PARTIAL_LOAD_COMMIT`, by
#: exact ``ladrunoBuild()`` sha, each by a GitHub compare on the fork.
#: Every fork build not listed ``True`` is refused (fail closed).  A
#: ``FORK_PIN`` bump adds its row (a unit lock fails otherwise).
FORK_BUILD_HAS_FORCE_BEAM_PARTIAL_LOAD: dict[str, bool] = {
    # The 3-D partial-load floor commit (compare: ahead 4045, behind 0).
    BEAM3D_PARTIAL_LOAD_FORK_COMMIT: True,
    # FORK_PIN ladruno-v20261216 (3775e2685): f4c791df6 is its ancestor
    # (GitHub compare: ahead 5232, behind 0). It is 3eb195bbc plus 571
    # commits, ending in the WP-306 MPM hardening merge.
    "3775e268551c247befb78c809ca7e9745c43cd6d": True,
    # ladruno-v20261123b (3eb195bbc): f4c791df6 is its ancestor
    # (GitHub compare: ahead 4661, behind 0). It is 23e0f0002 plus 121 commits: MPM two-phase particles (WP-232l,
    # OpenSees#1116), LadrunoRCConcrete add-ons (WP-241, WP-243), the
    # LadrunoNDFiber section (WP-245), the MPM footing track (WP-244),
    # `model testNDMaterial` (WP-248, OpenSees#1142) and the mpm usage
    # line naming every subcommand (OpenSees#1144).
    "3eb195bbccb8b78a8982267179a8a0b2b7e03977": True,
    # ladruno-v20261120 (23e0f0002): f4c791df6 is its ancestor
    # (GitHub compare: ahead 4540, behind 0). It is f9864cfec plus
    # 4 commits: WP-242, ASDShellQ4/T3 answer localAxes so
    # `recorder ladruno` writes their frames (OpenSees#1133).
    "23e0f000283675b935bfd1c00a4533550fa053e0": True,
    # ladruno-v20261119 (f9864cfec): f4c791df6 is its ancestor
    # (GitHub compare: ahead 4536, behind 0). It is cfe478254 plus
    # 4 commits: WP-235 `hingeStatus` beam response (OpenSees#1113)
    # and the LadrunoBondSlip reversal friction slider (OpenSees#1115).
    "f9864cfec04c92a4a602d202ffe3237e01004858": True,
    # ladruno-v20261118b (cfe478254): f4c791df6 is its ancestor
    # (GitHub compare: ahead 4532, behind 0). It is 3e738308c plus
    # 61 commits: WP-232k MPM soil models (SANISAND, HS/HSSmall at
    # particles), the new gridvel forms, `mpm stage`; mode F now applies
    # gridvel and refuses pforce/condForce (OpenSees#1109).
    "cfe47825407f2918081eb8083d5865206ddbfd69": True,
    # ladruno-v20261118 (3e738308c): f4c791df6 is its ancestor
    # (GitHub compare: ahead 4471, behind 0). It is 6ee968060 plus
    # 35 commits: MPM B-spline bases (WP-232i) and anti-locking F-bar
    # (WP-232j), the WP-234 recorder node region, and CPML late-time
    # stability.
    "3e738308c79846fe4bd76687d3af3c705a582c91": True,
    # ladruno-v20261116 (6ee968060): f4c791df6 is its ancestor
    # (GitHub compare: ahead 4436, behind 0). It is f0b9a1df6 plus
    # 68 commits: the crash-safe (SWMR) recorder and its torn-last-stage
    # rule, the MPM implicit mode A, writer presize and M0b measurements,
    # and the LadrunoIMKBeam -endZones loads.
    "6ee9680606e3d5d62c410d286547b8009d581159": True,
    # ladruno-v20261114 (f0b9a1df6): f4c791df6 is its ancestor
    # (GitHub compare: ahead 4368, behind 0). It is 6050d78e1 plus
    # 84 commits: the MPM driver, contracts and particle writer, and
    # the LadrunoHS, recorder and SANISAND fixes.
    "f0b9a1df699f9634fd89c5942d69d90fe5ad27c4": True,
    # ladruno-v20261103 (6050d78e1): f4c791df6 is its ancestor
    # (GitHub compare: ahead 4284, behind 0). It is 23d937bc4 plus
    # 123 commits: the LadrunoConcrete3D tangent, concrete integration,
    # beam-column, contact and integrator fixes.
    "6050d78e105bd4fc3a15ddb8ee521aa861a4dafe": True,
    # ladruno-v20261030b (23d937bc4): f4c791df6 is its ancestor
    # (GitHub compare: ahead 4161, behind 0). It is c9004f48d plus
    # 6 commits: summed material return codes saturate (Tri31,
    # FourNodeQuad, LadrunoQuad, Domain::update) and a recorder test.
    "23d937bc4011d1b29230671511531e23f777d78c": True,
    # ladruno-v20261030 (c9004f48d): f4c791df6 is its ancestor
    # (GitHub compare: ahead 4155, behind 0). It is 6ee6a04fd plus
    # 5 commits that change only LadrunoConcrete3D.
    "c9004f48db4849473c4e277665bc9fd63cb84f87": True,
    # ladruno-v20261029 (6ee6a04fd): f4c791df6 is its ancestor
    # (GitHub compare: ahead 4150, behind 0). It is 3 commits past
    # 9aadc76cc and changes only the release workflow.
    "6ee6a04fdc9e8a4699b9c483284151f80b48f701": True,
    # ladruno-v20261028 (compare: ahead 4147, behind 0).
    "9aadc76cc2fba68365d3d3d26a751fbb600f0228": True,
    # ladruno-v20261023 (compare: ahead 4080, behind 0).
    "bdb69cea5a9fb17f474cb526e745ac5efb89b0be": True,
    # Fork WP-208 (compare: ahead 4075, behind 0).
    "b6d3e3d212430c85760ec8f8e344c8a7bfbad92f": True,
    # A ladruno build after WP-208 (compare: ahead 4090, behind 0).
    "a8bcc07e901b99bad841357ee0b8a8d1de609aec": True,
    # Fork branch build/86893bd (compare: ahead 4093, behind 0).
    "86893bdf12a27799c73f5c0930b4c815d1b0592a": True,
    # The maintainer's venv build (compare: ahead 3472, behind 0); the
    # live oracle passes forceBeamColumn on it.
    "79e0623670c61c768357a01dff1477a4a0ef7e06": True,
}


def fork_build_has_force_beam_partial_load(build: "str | None") -> bool:
    """Whether the fork build that answers ``ladrunoBuild()`` with
    ``build`` is measured to carry :data:`FORCE_BEAM_PARTIAL_LOAD_COMMIT`.

    ``None`` and every unlisted sha are ``False``.
    """
    return FORK_BUILD_HAS_FORCE_BEAM_PARTIAL_LOAD.get(build or "", False)


def stock_version_has_force_beam_partial_load(version: object) -> bool:
    """Whether a stock build that answers ``version()`` with ``version``
    carries :data:`FORCE_BEAM_PARTIAL_LOAD_COMMIT`
    (:data:`FORCE_BEAM_PARTIAL_LOAD_STOCK_VERSION`).  An answer that does
    not start with ``X.Y.Z`` is ``False``."""
    parsed = parse_ops_version(version)
    return parsed is not None and (
        parsed >= FORCE_BEAM_PARTIAL_LOAD_STOCK_VERSION)


#: The error a 3-D partial or trapezoidal ``-beamUniform`` on
#: ``forceBeamColumn`` alone stops with on a build that lacks
#: :data:`FORCE_BEAM_PARTIAL_LOAD_COMMIT`.
FORCE_BEAM_PARTIAL_LOAD_MESSAGE = (
    "apeGmsh: a 3-D eleLoad -type -beamUniform with a partial span or a "
    "trapezoid on forceBeamColumn needs a build with upstream OpenSees "
    f"commit {FORCE_BEAM_PARTIAL_LOAD_COMMIT[:9]}: OpenSees "
    f"{'.'.join(map(str, FORCE_BEAM_PARTIAL_LOAD_STOCK_VERSION))} or "
    "later, or a Ladruno fork build measured to carry it. Older builds "
    "drop the trapezoid part or the whole load, a wrong answer with no "
    "warning (apeGmsh issue #2565). The running OpenSees reports a "
    "version before that or one that cannot be read, or its ladrunoBuild "
    "sha is not one measured to carry the commit. openseespy 3.6.0.3 "
    "carries it but reports 3.6.0 like the 3.6.0 builds without it, so it "
    "is refused too. Upgrade OpenSees, or rebuild the Ladruno fork at "
    "FORK_PIN."
)

#: The guard a deck runs when its 3-D partial load reaches
#: ``forceBeamColumn`` alone: a listed fork build, or stock at or after
#: :data:`FORCE_BEAM_PARTIAL_LOAD_STOCK_VERSION`.
FORCE_BEAM_PARTIAL_LOAD_GUARD = ForkBuildAllowlist(
    builds=tuple(sorted(
        sha for sha, ok in FORK_BUILD_HAS_FORCE_BEAM_PARTIAL_LOAD.items()
        if ok)),
    message=FORCE_BEAM_PARTIAL_LOAD_MESSAGE,
    stock_runs=False,
    stock_min_version=FORCE_BEAM_PARTIAL_LOAD_STOCK_VERSION)


class Beam3dPartialLoadTargets:
    """Which build a 3-D partial or trapezoidal ``-beamUniform`` needs,
    from the element tags it reaches.

    An emitter notes every element it creates and removes.  Only the tags
    of :data:`BEAM3D_PARTIAL_LOAD_SAFE_ELEMENTS` are kept, so the memory is
    theirs and nothing else.  A load whose every target is a kept tag needs
    :data:`FORCE_BEAM_PARTIAL_LOAD_GUARD`; one with any other target (a
    listed element, an unknown token, a tag never created, or a target list
    other than ``-ele t1 t2 ...``) needs :data:`BEAM3D_PARTIAL_LOAD_GUARD`
    (fail closed).
    """

    def __init__(self) -> None:
        self._safe: set[int] = set()

    def note_element(self, ele_type: str, tag: int) -> None:
        if ele_type in BEAM3D_PARTIAL_LOAD_SAFE_ELEMENTS:
            self._safe.add(int(tag))
        else:
            self._safe.discard(int(tag))

    def note_removed(self, tag: int) -> None:
        self._safe.discard(int(tag))

    def guard_for(
        self, args: "Sequence[int | float | str]", ndm: int,
    ) -> "ForkBuildAllowlist | None":
        """The guard ``eleLoad *args`` in an ``ndm`` model needs, or
        ``None`` for a load outside this check."""
        if not is_beam3d_partial_load(args, ndm):
            return None
        if not args or args[0] != "-ele":
            return BEAM3D_PARTIAL_LOAD_GUARD
        targets = args[1:list(args).index("-type")]
        if not targets or any(
                isinstance(t, bool) or not isinstance(t, numbers.Integral)
                or int(t) not in self._safe for t in targets):
            return BEAM3D_PARTIAL_LOAD_GUARD
        return FORCE_BEAM_PARTIAL_LOAD_GUARD


def fork_guard_lines(
    guard: ForkBuildGuard, dialect: 'Literal["py", "tcl"]',
) -> list[str]:
    """The deck lines that run ``guard`` in ``dialect``, unindented.

    A :class:`ForkBuildFloor` stops the deck when the build lacks its
    probe command; a :class:`ForkBuildAllowlist` when the build has
    ``ladrunoBuild`` and it does not answer a listed sha, or lacks it and
    the guard is not ``stock_runs``; a :class:`ForkBuildCapability` when
    the build has ``ladrunoBuild`` and its ``ladrunoSchema`` is not a v1
    schema listing the capability; a :class:`~.fork_types.ForkOnlyType`
    when the build is not the fork.  Any other object raises.
    """
    if isinstance(guard, ForkOnlyType):
        _refuse_tcl_syntax("ForkOnlyType", guard.message)
        return fork_only_lines(guard, dialect)
    if isinstance(guard, ForkBuildCapability):
        return _capability_lines(guard, dialect)
    if isinstance(guard, ForkBuildFloor):
        message = fork_floor_message(guard)
        if dialect == "tcl":
            return [f'if {{[info commands {guard.probe}] eq ""}} {{',
                    f'    error "{message}"',
                    "}"]
        return [f"if not hasattr(ops, {guard.probe!r}):",
                f"    raise SystemExit({message!r})"]
    if isinstance(guard, ForkBuildAllowlist):
        _refuse_tcl_syntax("ForkBuildAllowlist", guard.message)
        for sha in guard.builds:
            if len(sha) != 40 or set(sha) - set("0123456789abcdef"):
                raise BridgeError(
                    f"ForkBuildAllowlist: {sha!r} is not a 40-hex "
                    "ladrunoBuild sha.")
        if guard.stock_min_version is not None:
            return _versioned_allowlist_lines(guard, dialect)
        if not guard.stock_runs:
            if dialect == "tcl":
                return ['if {[info commands ladrunoBuild] eq "" || '
                        "[catch {ladrunoBuild} _apesees_build] || "
                        f"[lsearch -exact {{{' '.join(guard.builds)}}} "
                        "[string trim $_apesees_build]] < 0} {",
                        f'    error "{guard.message}"',
                        "}"]
            return ["try:",
                    "    _apesees_build = str(ops.ladrunoBuild()).strip()",
                    "except Exception:",
                    "    _apesees_build = ''",
                    f"if _apesees_build not in {tuple(guard.builds)!r}:",
                    f"    raise SystemExit({guard.message!r})"]
        if dialect == "tcl":
            return ['if {[info commands ladrunoBuild] ne ""} {',
                    "    if {[catch {ladrunoBuild} _apesees_build] || "
                    f"[lsearch -exact {{{' '.join(guard.builds)}}} "
                    "[string trim $_apesees_build]] < 0} {",
                    f'        error "{guard.message}"',
                    "    }",
                    "}"]
        return ["if hasattr(ops, 'ladrunoBuild'):",
                "    try:",
                "        _apesees_build = str(ops.ladrunoBuild()).strip()",
                "    except Exception:",
                "        _apesees_build = ''",
                f"    if _apesees_build not in {tuple(guard.builds)!r}:",
                f"        raise SystemExit({guard.message!r})"]
    raise BridgeError(
        f"fork_guard_lines: {type(guard).__name__} is not a fork build "
        "guard (ForkBuildFloor, ForkBuildAllowlist, ForkBuildCapability or "
        "ForkOnlyType).")


#: A capability name the guards can quote as is: in a Tcl regexp, in a
#: Python string literal, and as a JSON string without escapes.
_CAPABILITY_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]*")


def _capability_lines(
    guard: ForkBuildCapability, dialect: 'Literal["py", "tcl"]',
) -> list[str]:
    """:func:`fork_guard_lines` for a :class:`ForkBuildCapability`.

    Tcl has no JSON parser, so it matches the compact JSON the fork
    renders: ``"schema_version":1`` (not 10, not 1.0) and the name
    quoted as one entry of the ``"capabilities":[...]`` list (after the
    ``[`` or a comma, before a comma or the ``]``).  The py deck parses
    the answer with ``json.loads`` and checks the same two facts.
    """
    _refuse_tcl_syntax("ForkBuildCapability", guard.message)
    cap = guard.capability
    if not _CAPABILITY_RE.fullmatch(cap):
        raise BridgeError(
            f"ForkBuildCapability: {cap!r} is not a ladrunoSchema "
            "capability name (a letter, then letters, digits or _).")
    if dialect == "tcl":
        return ['if {[info commands ladrunoBuild] ne ""} {',
                '    if {[info commands ladrunoSchema] eq "" || '
                "[catch {ladrunoSchema} _apesees_schema] || "
                r'![regexp {"schema_version"\s*:\s*1([^0-9.eE]|$)} '
                "$_apesees_schema] || "
                r'![regexp {"capabilities"\s*:\s*\[(\s*|[^]]*,\s*)"'
                f'{cap}'
                r'"\s*[],]} $_apesees_schema]} {',
                f'        error "{guard.message}"',
                "    }",
                "}"]
    return ["if hasattr(ops, 'ladrunoBuild'):",
            "    try:",
            "        import json as _apesees_json",
            "        _apesees_schema = _apesees_json.loads(ops.ladrunoSchema())",
            "        _apesees_v = _apesees_schema['schema_version']",
            "        _apesees_caps = _apesees_schema['capabilities']",
            "        _apesees_ok = (type(_apesees_v) is int and _apesees_v == 1"
            f" and type(_apesees_caps) is list and {cap!r} in _apesees_caps)",
            "    except Exception:",
            "        _apesees_ok = False",
            "    if not _apesees_ok:",
            f"        raise SystemExit({guard.message!r})"]


def parse_ops_version(text: object) -> "tuple[int, int, int] | None":
    """The ``X.Y.Z`` an OpenSees ``version`` answer starts with (both
    interpreters return ``OPS_VERSION`` as is, e.g. ``"3.8.0"``), or
    ``None`` when it starts with anything else."""
    m = _OPS_VERSION_RE.match(str(text))
    if m is None:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


_OPS_VERSION_RE = re.compile(r"\s*(\d+)\.(\d+)\.(\d+)")


def _versioned_allowlist_lines(
    guard: ForkBuildAllowlist, dialect: 'Literal["py", "tcl"]',
) -> list[str]:
    """:func:`fork_guard_lines` for an allowlist whose stock side runs on
    from :attr:`ForkBuildAllowlist.stock_min_version`."""
    assert guard.stock_min_version is not None
    if guard.stock_runs:
        raise BridgeError(
            "ForkBuildAllowlist: stock_min_version needs stock_runs=False.")
    floor = guard.stock_min_version
    if dialect == "tcl":
        return [
            'if {[info commands ladrunoBuild] eq ""} {',
            "    if {[catch {version} _apesees_version] || "
            r"![regexp {^\s*(\d+\.\d+\.\d+)} $_apesees_version "
            "-> _apesees_v] || "
            f"[package vcompare $_apesees_v {'.'.join(map(str, floor))}] "
            "< 0} {",
            f'        error "{guard.message}"',
            "    }",
            "} elseif {[catch {ladrunoBuild} _apesees_build] || "
            f"[lsearch -exact {{{' '.join(guard.builds)}}} "
            "[string trim $_apesees_build]] < 0} {",
            f'    error "{guard.message}"',
            "}"]
    return [
        "if hasattr(ops, 'ladrunoBuild'):",
        "    try:",
        "        _apesees_build = str(ops.ladrunoBuild()).strip()",
        "    except Exception:",
        "        _apesees_build = ''",
        f"    if _apesees_build not in {tuple(guard.builds)!r}:",
        f"        raise SystemExit({guard.message!r})",
        "else:",
        "    import re as _apesees_re",
        "    try:",
        "        _apesees_version = str(ops.version())",
        "    except Exception:",
        "        _apesees_version = ''",
        "    _apesees_v = _apesees_re.match("
        r"r'\s*(\d+)\.(\d+)\.(\d+)', _apesees_version)",
        "    if _apesees_v is None or tuple("
        f"int(g) for g in _apesees_v.groups()) < {floor!r}:",
        f"        raise SystemExit({guard.message!r})"]


def _carried_material_tag(
    token: str, argv: "Sequence[int | float | str]",
) -> int:
    """The nDMaterial tag an element of ``token`` carries in ``argv``.

    Raises :class:`BridgeError` when ``argv`` does not hold an integer
    where :data:`MATERIAL_STATE_ELEMENT_TOKENS` says the tag sits.
    """
    where = MATERIAL_STATE_ELEMENT_TOKENS[token]
    if where is None:
        first_str = next(
            (i for i, v in enumerate(argv) if isinstance(v, str)), None)
        where = -1 if first_str is None else first_str - 1
    value = argv[where] if 0 <= where < len(argv) else None
    if isinstance(value, bool) or not isinstance(value, int):
        raise BridgeError(
            f"element {token}: no nDMaterial tag at argv position {where} "
            f"of {tuple(argv)!r}; the stage-flip sweep cannot tell which "
            "material the element carries.  Update "
            "MATERIAL_STATE_ELEMENT_TOKENS with the element's grammar."
        )
    return int(value)


class StageFlagResetWatch:
    """Whether a solve could see the ManzariDafalias constructor reset
    (#2516), from the calls an emitter makes.

    On a fork build without :data:`MD_STATIC_FIX_COMMIT` the constructor
    of a ``FORK_RESETS_STAGE_STATIC`` class sets the class-wide stage
    flag to elastic, and every new element copies its material through
    it.  So an ``element`` or ``nDMaterial`` made after a user flip left
    the group at a non-zero stage, with no flip of the group again before
    the next solve verb, gives that build's answer and no other:
    :attr:`pending`.  Every element counts, whatever it carries: an
    element of an unknown grammar could copy the material, so the watch
    never misses one (fail closed).  A flip of the group after the
    construction, and before the solve, makes every build agree
    (``Elastic2Plastic()`` runs on each flip, whatever the flag held).

    The deck emitters keep one in :class:`MaterialStageCarriers` and set
    :attr:`rank` inside a partition block: the static is per process, so
    a line inside a block acts on that rank only, and rank ``None`` is a
    line outside every block, which every rank runs.  ``LiveOpsEmitter``
    keeps one at rank ``None`` and feeds it only the calls that reach the
    engine.
    """

    def __init__(self) -> None:
        from ...stage._builder import (
            CLASS_WIDE_STAGE_FLAG,
            FORK_RESETS_STAGE_STATIC,
            STAGE_FLAG_PARAMETERS,
        )
        #: The partition rank the next calls run on (``None``: every rank).
        self.rank: int | None = None
        # The class-wide group of each FORK_RESETS_STAGE_STATIC class; the
        # stage a user flip left each group at, and the groups a
        # construction reset since, both keyed by (group, rank).
        self._reset_classes: dict[str, str] = {
            cls: CLASS_WIDE_STAGE_FLAG[cls] for cls in FORK_RESETS_STAGE_STATIC}
        self._flag_params = STAGE_FLAG_PARAMETERS
        self._reset_group: dict[int, str] = {}
        self._group_stage: dict[tuple[str, int | None], int] = {}
        self._reset_pending: set[tuple[str, int | None]] = set()

    @property
    def pending(self) -> bool:
        """Whether a construction reset a group on a resetting build and no
        flip set it again."""
        return bool(self._reset_pending)

    def note_construction(self) -> None:
        """An ``element`` or ``nDMaterial``: on a resetting build every
        group a user flip left non-zero, on the ranks that run the line,
        is now elastic there."""
        rank = self.rank
        for (group, at), stage in self._group_stage.items():
            if stage != 0 and (rank is None or at is None or at == rank):
                self._reset_pending.add((group, rank))

    def note_material(self, mat_type: str, tag: int) -> None:
        """``nDMaterial mat_type tag ...``: a construction, and the tag's
        group from now on."""
        self.note_construction()
        if mat_type in self._reset_classes:
            self._reset_group[int(tag)] = self._reset_classes[mat_type]
        else:
            self._reset_group.pop(int(tag), None)

    def _set_group_stage(self, group: str, stage: int) -> None:
        """A flip of ``group`` to ``stage``: it sets the flag on the ranks
        that run the line.  A flip on every rank heals every pending
        reset of the group; a flip on one rank heals only that rank's,
        never one every rank owes (fail closed)."""
        rank = self.rank
        if rank is None:
            for key in [k for k in self._group_stage if k[0] == group]:
                del self._group_stage[key]
            self._reset_pending = {
                k for k in self._reset_pending if k[0] != group}
        else:
            self._reset_pending.discard((group, rank))
        self._group_stage[(group, rank)] = int(stage)

    def note_flip(self, mat_tag: int, stage: int) -> None:
        """A user flip of ``mat_tag`` to ``stage`` (``updateMaterialStage``
        or a stage-flag ``updateParameter``): it sets its group's flag on
        every build."""
        group = self._reset_group.get(int(mat_tag))
        if group is not None:
            self._set_group_stage(group, int(stage))

    def note_parameter(
        self, args: "Sequence[int | float | str]", value: float,
    ) -> None:
        """An ``updateParameter`` on ``args``: a stage-flag name sets the
        flag of the material it names.  One with no material tag reaches
        every material of its elements, so it may set any group's flag
        and heals none."""
        if not args or args[0] not in self._flag_params:
            return
        if len(args) > 1:
            self.note_flip(int(args[1]), int(value))
            return
        if int(value) != 0:
            for group in set(self._reset_group.values()):
                self._group_stage[(group, self.rank)] = int(value)


class MaterialStageCarriers:
    """Which emitted elements carry each swept material (#2445).

    Every deck emitter keeps one and feeds it its ``nDMaterial``,
    ``element``, ``remove_element`` and ``partition_open`` /
    ``partition_close`` calls.  ``updateMaterialStage`` alone reaches a
    material through ``MaterialStageParameter::setDomain``, which stops at
    the FIRST element that accepts it, so a :data:`SWEPT_MATERIAL_CLASSES`
    flip to a plastic stage would run ``Elastic2Plastic()`` on that
    element's integration points only.  :meth:`flip_commands` therefore
    precedes the flip of such a material on two or more carriers with::

        setParameter -val <stage> -ele <every carrier> materialState <tag>

    ``setParameter`` with an element list builds an
    ``ElementStateParameter`` that offers ``materialState <tag>`` to each
    listed element and updates each one that accepts it, so every
    integration-point material of the tag runs its own stage update,
    ``Elastic2Plastic()`` included.  OpenSees numbers the transient
    parameter itself and removes it, as ``updateMaterialStage`` does, so
    the deck carries no parameter tag.  The list names the carriers only:
    DruckerPrager, BoundingCamClay and the stress-density models accept
    ``materialState`` without checking the tag, so a sweep that reached
    their elements would switch them too.  An element of another rank is
    skipped by OpenSees (it is not in that rank's domain).

    The ``updateMaterialStage`` line still follows every flip: it sets the
    class-wide flag, reaches the elements that refresh their stage caches
    only on it (``LadrunoUP``), and its second ``Elastic2Plastic()`` on the
    first element repeats the first.  A stage ``0`` flip, a material of
    any other class, and a material on one carrier keep the single
    ``updateMaterialStage`` line.  A carrier of a class outside
    :data:`MATERIAL_STATE_ELEMENT_TOKENS` is not tracked: the stage close
    refuses a multi-element plastic flip of such a material.

    The carriers are the elements emitted before the flip, so an element
    a later stage activates is not listed; the archive replays the same
    calls in the same order, so its deck lists the same elements.

    It also notes each element of a :data:`MATERIAL_STATE_FORK_FLOOR`
    class.  :meth:`flip_fork_floors` and :meth:`fork_floors` name the
    floors a sweep or a ``materialState`` update of such an element
    needs, and the deck emitters check each at the deck's start
    (#2504).  The check is derived from the calls, like the lines it
    guards, so ``model_hash`` does not see it.

    And it watches for the ManzariDafalias constructor reset
    (:class:`StageFlagResetWatch`, #2516): :meth:`solve_fork_guards`
    names :data:`MD_STATIC_RESET_GUARD` when a solve could see it.  The
    flag is per process, so the watch keeps each partition rank apart: a
    flip inside one rank's block heals that rank only.
    """

    def __init__(self) -> None:
        self._swept: set[int] = set()
        # wrapper tag -> the tag it wraps (MATERIAL_STATE_WRAPPERS only).
        self._wraps: dict[int, int] = {}
        # material tag -> rank (None: outside any partition block) ->
        # element tags, in emission order.
        self._carriers: dict[int, dict[int | None, dict[int, None]]] = {}
        self._rank: int | None = None
        # element tag -> its MATERIAL_STATE_FORK_FLOOR floor.
        self._floors: dict[int, ForkBuildFloor] = {}
        self._reset = StageFlagResetWatch()

    def note_flip(self, mat_tag: int, stage: int) -> None:
        """A user flip of ``mat_tag`` to ``stage``
        (:meth:`StageFlagResetWatch.note_flip`)."""
        self._reset.note_flip(mat_tag, stage)

    def note_parameter(
        self, args: "Sequence[int | float | str]", value: float,
    ) -> None:
        """An ``updateParameter`` on ``args``
        (:meth:`StageFlagResetWatch.note_parameter`)."""
        self._reset.note_parameter(args, value)

    def solve_fork_guards(self) -> tuple[ForkBuildGuard, ...]:
        """The guards a solve verb needs: :data:`MD_STATIC_RESET_GUARD`
        once a construction reset a group on a resetting build and no
        flip set it again."""
        return (MD_STATIC_RESET_GUARD,) if self._reset.pending else ()

    def note_material(
        self, mat_type: str, tag: int,
        params: "Sequence[int | float | str]" = (),
    ) -> None:
        tag = int(tag)
        self._reset.note_material(mat_type, tag)
        self._wraps.pop(tag, None)
        if mat_type in SWEPT_MATERIAL_CLASSES:
            self._swept.add(tag)
            return
        self._swept.discard(tag)
        if mat_type in MATERIAL_STATE_WRAPPERS:
            where = MATERIAL_STATE_WRAPPERS[mat_type]
            inner = params[where] if where < len(params) else None
            if isinstance(inner, bool) or not isinstance(inner, int):
                raise BridgeError(
                    f"nDMaterial {mat_type} {tag}: no wrapped material tag "
                    f"at argv position {where} of {tuple(params)!r}; the "
                    "stage-flip update cannot tell what it wraps.  Update "
                    "MATERIAL_STATE_WRAPPERS with the wrapper's grammar."
                )
            self._wraps[tag] = int(inner)

    def _resolve(self, mat: int) -> int:
        """The material ``mat`` wraps, through every forwarding wrapper."""
        seen = {mat}
        while mat in self._wraps:
            mat = self._wraps[mat]
            if mat in seen:  # pragma: no cover - OpenSees refuses a cycle
                break
            seen.add(mat)
        return mat

    def note_element(
        self, token: str, tag: int, argv: "Sequence[int | float | str]",
    ) -> None:
        self._reset.note_construction()
        floor = MATERIAL_STATE_FORK_FLOOR.get(token)
        if floor is not None:
            self._floors[int(tag)] = floor
        if token not in MATERIAL_STATE_ELEMENT_TOKENS:
            return
        mat = self._resolve(_carried_material_tag(token, argv))
        if mat in self._swept:
            by_rank = self._carriers.setdefault(mat, {})
            by_rank.setdefault(self._rank, {})[int(tag)] = None

    def note_removed(self, tag: int) -> None:
        self._floors.pop(int(tag), None)
        for by_rank in self._carriers.values():
            for tags in by_rank.values():
                tags.pop(int(tag), None)

    def partition_open(self, rank: int) -> None:
        self._rank = int(rank)
        self._reset.rank = int(rank)

    def partition_close(self) -> None:
        self._rank = None
        self._reset.rank = None

    def _carriers_of(self, mat_tag: int) -> tuple[int, ...]:
        by_rank = self._carriers.get(int(mat_tag), {})
        if self._rank is None:
            ranks: "Iterable[int | None]" = by_rank
        else:
            ranks = (None, self._rank)
        out: dict[int, None] = {}
        for rank in ranks:
            out.update(by_rank.get(rank, {}))
        return tuple(out)

    def _sweep(self, tag: int, value: int) -> tuple[int, ...]:
        """The carriers a flip of ``tag`` to ``value`` updates one by
        one; empty when the flip is the bare ``updateMaterialStage``."""
        carriers = self._carriers_of(tag)
        if value < 1 or tag not in self._swept or len(carriers) < 2:
            return ()
        return carriers

    def fork_floors(
        self, ele_tags: "Iterable[int]",
    ) -> tuple[ForkBuildFloor, ...]:
        """The floors a ``materialState`` update of ``ele_tags`` needs
        (:data:`MATERIAL_STATE_FORK_FLOOR`), each once, in first-seen
        order."""
        out: dict[ForkBuildFloor, None] = {}
        for et in ele_tags:
            floor = self._floors.get(int(et))
            if floor is not None:
                out[floor] = None
        return tuple(out)

    def flip_fork_floors(
        self, mat_tag: int, stage: int,
    ) -> tuple[ForkBuildFloor, ...]:
        """The floors the flip :meth:`flip_commands` emits needs: those
        of its swept carriers.  The bare ``updateMaterialStage`` needs
        none: on one carrier it reaches the only element on any build."""
        return self.fork_floors(self._sweep(int(mat_tag), int(stage)))

    def flip_commands(
        self, mat_tag: int, stage: int,
    ) -> tuple[tuple[str, tuple[int | float | str, ...]], ...]:
        """The commands one flip of ``mat_tag`` to ``stage`` emits, as
        ``(command, argv)``; every target renders them alike."""
        tag = int(mat_tag)
        value = int(stage)
        ums = ("updateMaterialStage", ("-material", tag, "-stage", value))
        carriers = self._sweep(tag, value)
        if not carriers:
            return (ums,)
        return (
            ("setParameter", (
                "-val", float(value), "-ele", *carriers,
                "materialState", str(tag))),
            ums,
        )


def _int_tokens(argv: "Sequence[Any]") -> set[int]:
    """Every integer in ``argv``, numpy integers included (not bools)."""
    return {int(v) for v in argv
            if isinstance(v, numbers.Integral) and not isinstance(v, bool)}


class SweptMaterialReach:
    """Which emitted elements MAY carry each swept material, for an emitter
    that cannot write the carrier sweep (``LiveOpsEmitter``, #2457).

    Unlike :class:`MaterialStageCarriers` it knows no grammar, so it
    over-counts on purpose.  Any command whose argv holds a reaching tag
    as an integer may refer to it, and its own tag then reaches too: a
    material wrapping it (any wrapper, not only
    :data:`MATERIAL_STATE_WRAPPERS`), a section on it or on such a
    section, a fiber section whose ``fiber`` / ``patch`` / ``layer`` names
    it, a beam integration on such a section.  An element whose argv holds
    a reaching tag may carry it (a node tag equal to it counts too).
    Material, section and integration tags share one set, since a
    collision only over-counts.  An over-count refuses a flip that was
    safe; it never passes one that was not.
    """

    def __init__(self) -> None:
        # swept tag -> the tags that may reach it (itself, and wrappers).
        self._reach: dict[int, set[int]] = {}
        # swept tag -> element tags that may carry it.
        self._carriers: dict[int, set[int]] = {}

    def note_material(
        self, mat_type: str, tag: int,
        params: "Sequence[int | float | str]" = (),
    ) -> None:
        tag = int(tag)
        if mat_type in SWEPT_MATERIAL_CLASSES:
            self._reach[tag] = {tag}
            self._carriers[tag] = set()
            return
        self.note_referrer(tag, params)

    def note_referrer(self, tag: int, argv: "Sequence[Any]") -> None:
        """A material, section, beam integration or fiber-section member
        ``tag`` whose argv is ``argv``: it reaches every swept material a
        tag in ``argv`` reaches."""
        ints = _int_tokens(argv)
        for reach in self._reach.values():
            if ints & reach:
                reach.add(int(tag))

    def note_element(self, tag: int, argv: "Sequence[Any]") -> None:
        ints = _int_tokens(argv)
        for swept, reach in self._reach.items():
            if ints & reach:
                self._carriers[swept].add(int(tag))

    def note_removed(self, tag: int) -> None:
        for carriers in self._carriers.values():
            carriers.discard(int(tag))

    def carriers(self, mat_tag: int) -> int | None:
        """How many elements may carry ``mat_tag``; ``None`` when it is
        not a :data:`SWEPT_MATERIAL_CLASSES` material."""
        found = self._carriers.get(int(mat_tag))
        return None if found is None else len(found)


#: One SP-constraint operation in a node's owner-side command stream,
#: replayed onto that node's ghost copies (ADR 0027 INV-2).  Either
#: ``("fix", flags)`` — the 0/1 fixity vector ``ops.fix`` / ``s.fix``
#: took — or ``("remove", dof)`` — the 1-based DOF index ``s.remove_sp``
#: took.  Ordered: a ``fix`` never releases, so only the sequence
#: distinguishes "fixed then freed" from "never fixed".
GhostSPOp: "TypeAlias" = tuple[str, Any]


def emit_ghost_sp_ops(
    emitter: "Emitter", tag: int, ops: "Iterable[GhostSPOp]",
) -> None:
    """Replay one node's SP-constraint op stream onto its ghost copy.

    ``("fix", flags)`` renders ``fix <tag> *flags``; ``("remove", dof)``
    renders ``remove sp <tag> <dof>``.  Replaying the owner's commands
    **in order** — rather than reducing them to a net fixity vector —
    is what keeps the ghost exact when a stage releases a constraint it
    set earlier: ``fix`` is additive per flagged DOF and never releases,
    so only the ordered stream carries the difference between "fixed
    then freed" and "never fixed".
    """
    for kind, payload in ops:
        if kind == "fix":
            emitter.fix(int(tag), *payload)
        else:
            emitter.remove_sp(int(tag), int(payload))
