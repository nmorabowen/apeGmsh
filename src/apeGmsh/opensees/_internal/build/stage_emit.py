"""stage_emit: part of the ``build/`` package (S2-a split of ``_internal/build.py``)."""
from __future__ import annotations

import numbers
from typing import TYPE_CHECKING

from typing import (
    Any,
    Callable,
    Iterable,
    Mapping,
    NamedTuple,
    Protocol,
    Sequence,
    TypeAlias,
)

from ..tag_allocator import TagAllocator
from .errors import BridgeError, TagPlanMiss, plan_owner
from .fork_guards import (
    SWEPT_MATERIAL_CLASSES as SWEPT_MATERIAL_CLASSES,
    MATERIAL_STATE_ELEMENT_TOKENS as MATERIAL_STATE_ELEMENT_TOKENS,
    MATERIAL_STATE_WRAPPERS as MATERIAL_STATE_WRAPPERS,
    ForkBuildFloor as ForkBuildFloor,
    LADRUNO_SOLID_MATERIAL_STATE_FLOOR as LADRUNO_SOLID_MATERIAL_STATE_FLOOR,
    MATERIAL_STATE_FORK_FLOOR as MATERIAL_STATE_FORK_FLOOR,
    fork_floor_message as fork_floor_message,
    MD_STATIC_FIX_COMMIT as MD_STATIC_FIX_COMMIT,
    MD_STAGE_FLAG_CAPABILITY as MD_STAGE_FLAG_CAPABILITY,
    ForkBuildCapability as ForkBuildCapability,
    engine_has_capability as engine_has_capability,
    ForkBuildAllowlist as ForkBuildAllowlist,
    fork_build_passes as fork_build_passes,
    ForkBuildGuard as ForkBuildGuard,
    MD_STATIC_RESET_MESSAGE as MD_STATIC_RESET_MESSAGE,
    MD_STATIC_RESET_GUARD as MD_STATIC_RESET_GUARD,
    LADRUNO_NODE_REGION_CAPABILITY as LADRUNO_NODE_REGION_CAPABILITY,
    LADRUNO_NODE_REGION_MESSAGE as LADRUNO_NODE_REGION_MESSAGE,
    LADRUNO_NODE_REGION_GUARD as LADRUNO_NODE_REGION_GUARD,
    C83_FORK_COMMIT as C83_FORK_COMMIT,
    ASDSHELL_PDELTA_CAPABILITY as ASDSHELL_PDELTA_CAPABILITY,
    FEAST_MODAL_PROPERTIES_CAPABILITY as FEAST_MODAL_PROPERTIES_CAPABILITY,
    FORK_BUILD_HAS_C83 as FORK_BUILD_HAS_C83,
    fork_build_has_c83 as fork_build_has_c83,
    ASDSHELL_PDELTA_MESSAGE as ASDSHELL_PDELTA_MESSAGE,
    ASDSHELL_PDELTA_GUARD as ASDSHELL_PDELTA_GUARD,
    is_asdshell_p_delta as is_asdshell_p_delta,
    FEAST_MODAL_PROPERTIES_MESSAGE as FEAST_MODAL_PROPERTIES_MESSAGE,
    FEAST_MODAL_PROPERTIES_GUARD as FEAST_MODAL_PROPERTIES_GUARD,
    MEMBRANE_WP208_FORK_COMMIT as MEMBRANE_WP208_FORK_COMMIT,
    MEMBRANE_WP208_CAPABILITY as MEMBRANE_WP208_CAPABILITY,
    FORK_BUILD_HAS_MEMBRANE_WP208 as FORK_BUILD_HAS_MEMBRANE_WP208,
    fork_build_has_membrane_wp208 as fork_build_has_membrane_wp208,
    MEMBRANE_WP208_OPTIONS as MEMBRANE_WP208_OPTIONS,
    MEMBRANE_WP208_MESSAGE as MEMBRANE_WP208_MESSAGE,
    MEMBRANE_WP208_GUARD as MEMBRANE_WP208_GUARD,
    is_membrane_wp208 as is_membrane_wp208,
    BEAM3D_PARTIAL_LOAD_FORK_COMMIT as BEAM3D_PARTIAL_LOAD_FORK_COMMIT,
    BEAM3D_PARTIAL_LOAD_CAPABILITY as BEAM3D_PARTIAL_LOAD_CAPABILITY,
    FORK_BUILD_HAS_BEAM3D_PARTIAL_LOAD as FORK_BUILD_HAS_BEAM3D_PARTIAL_LOAD,
    fork_build_has_beam3d_partial_load as fork_build_has_beam3d_partial_load,
    BEAM3D_PARTIAL_LOAD_MESSAGE as BEAM3D_PARTIAL_LOAD_MESSAGE,
    BEAM3D_PARTIAL_LOAD_GUARD as BEAM3D_PARTIAL_LOAD_GUARD,
    is_beam3d_partial_load as is_beam3d_partial_load,
    BEAM3D_PARTIAL_LOAD_FLOOR_ELEMENTS as BEAM3D_PARTIAL_LOAD_FLOOR_ELEMENTS,
    BEAM3D_PARTIAL_LOAD_SAFE_ELEMENTS as BEAM3D_PARTIAL_LOAD_SAFE_ELEMENTS,
    FORCE_BEAM_PARTIAL_LOAD_COMMIT as FORCE_BEAM_PARTIAL_LOAD_COMMIT,
    FORCE_BEAM_PARTIAL_LOAD_CAPABILITY as FORCE_BEAM_PARTIAL_LOAD_CAPABILITY,
    FORCE_BEAM_PARTIAL_LOAD_STOCK_VERSION as FORCE_BEAM_PARTIAL_LOAD_STOCK_VERSION,
    FORK_BUILD_HAS_FORCE_BEAM_PARTIAL_LOAD as FORK_BUILD_HAS_FORCE_BEAM_PARTIAL_LOAD,
    fork_build_has_force_beam_partial_load as fork_build_has_force_beam_partial_load,
    stock_version_has_force_beam_partial_load as stock_version_has_force_beam_partial_load,
    FORCE_BEAM_PARTIAL_LOAD_MESSAGE as FORCE_BEAM_PARTIAL_LOAD_MESSAGE,
    FORCE_BEAM_PARTIAL_LOAD_GUARD as FORCE_BEAM_PARTIAL_LOAD_GUARD,
    Beam3dPartialLoadTargets as Beam3dPartialLoadTargets,
    fork_guard_lines as fork_guard_lines,
    parse_ops_version as parse_ops_version,
    _carried_material_tag,
)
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
