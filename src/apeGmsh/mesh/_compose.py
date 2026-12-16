"""apeGmsh.mesh._compose — the ADR 0038 compose engine and its readers.

The merge engine — tag-offset reservation, namespace prefix sweep,
record rewrite, the tag-collision verifier and the merge — has one
private entry, :func:`_compose_module`, which ``Assembly.bridge`` calls
for each instance (ADR 0117). The public ``g.compose`` /
``FEMData.compose`` were removed in AS5-c (ADR 0117 D7).

The session-level :class:`Compose` facade keeps the readers
``compose_inspect`` / ``compose_list`` / ``compose_tree``, the
:class:`ComposedModule` handle and the typed exception hierarchy.

Cross-references
----------------
* ADR 0038 §"g.compose() signature" — the entry-point contract.
* ADR 0038 §"Companion helpers (v1)" — inspect / list shape.
* ADR 0038 §"Tag-collision verifier" — the typed errors defined here.
* Phase 3A.1 substrate (PR #361):
  :class:`apeGmsh._kernel.records._compose.ComposeRecord` +
  :class:`apeGmsh._kernel.record_sets.ComposeSet` carry the provenance
  this facade will produce in Phase 3B.2 and inspects today.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field, fields as _dc_fields, replace as _dc_replace
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .._kernel.records._compose import ComposeRecord
from ..core._compose_errors import (
    ComposeDepthExceededError as _CoreComposeDepthExceededError,
)
from ..core._compose_errors import ComposeInterfaceSizeWarning

if TYPE_CHECKING:
    from .._core import apeGmsh
    from .FEMData import FEMData


# ---------------------------------------------------------------------------
# Exception hierarchy (ADR 0038 §"Tag-collision verifier")
# ---------------------------------------------------------------------------


class ComposeError(Exception):
    """Base for all compose-time errors per ADR 0038."""


class ComposeLabelError(ComposeError, ValueError):
    """Invalid ``label=`` per ADR 0038 §"g.compose() signature" line 94.

    Raised when ``label`` is empty, carries the namespace separator
    ``.``, the depth-boundary separator ``/``, whitespace, or starts /
    ends with ``_`` (the reserved-prefix convention).
    """


class ComposeAnchorError(ComposeError, ValueError):
    """``anchor=`` combined with a non-zero ``translate=`` per ADR 0038
    §"g.compose() signature" line 104.

    ``anchor`` is sugar that resolves to a translate; the two are
    mutually exclusive."""


class ComposeCapacityError(ComposeError, ValueError):
    """Source span exceeds the configured reservation cap per ADR 0038
    §"Tag-collision verifier" check 5.

    Raised by the merge engine in Phase 3B.2 when an explicit
    ``compose_size_per_module=N`` is smaller than the source's actual
    tag span.  The exception type lives in 3B.1 so callers writing
    forward-compatible try/excepts can catch it today.
    """


class ComposeDepthExceededError(
    _CoreComposeDepthExceededError, ComposeError,
):
    """Nested-compose depth exceeds ``max_compose_depth`` per ADR 0038
    §"Nested composition".

    Phase 3E.1 wires the check into the merge engine.  The canonical
    error class lives at
    :class:`apeGmsh.core._compose_errors.ComposeDepthExceededError`;
    this facade-side subclass also inherits from :class:`ComposeError`
    so callers using ``except ComposeError`` continue to catch it
    alongside the other facade compose errors
    (:class:`ComposeLabelError`, :class:`ComposeAnchorError`,
    :class:`ComposeCapacityError`,
    :class:`ComposeNamespaceCollisionError`).

    Inheritance order: ``_CoreComposeDepthExceededError`` first so
    ``isinstance(err, apeGmsh.core._compose_errors.ComposeDepthExceededError)``
    holds for code outside the mesh package.
    """


class ComposeNamespaceCollisionError(ComposeError, ValueError):
    """Post-rewrite PG-name collision per ADR 0038 §"Tag-collision
    verifier" check 4.

    Raised by the verifier in Phase 3B.2; defined here so callers can
    write forward-compatible exception handlers.
    """


class ComposeTagCollisionError(ComposeError, ValueError):
    """Post-merge ``(dim, tag)`` key collision in a named-group or
    mesh-selection merge.

    Sibling of :class:`ComposeNamespaceCollisionError` (which guards
    post-rewrite NAME collisions): this one guards the int-keyed
    ``(dim, tag)`` side.  The rewriter offsets every bundle group key
    into the module's reserved tag window, so a collision here means
    an entry would be silently overwritten — losing the group's node /
    element membership and turning any downstream by-name resolution
    (e.g. ``g.constraints.tie(master_label=...)``) into a silent no-op.
    Raised instead of dropping data.
    """


class ComposeTagCollisionWarning(UserWarning):
    """A bundle group's ``(dim, tag)`` key collided during merge and
    was re-keyed to a free tag.

    The rewriter's reserved-window offset makes collisions impossible
    by construction for gmsh-auto-assigned PG tags; this warning fires
    only for pathological explicit tags that escape the window.  No
    data is lost — the entry is re-keyed deterministically — but the
    persisted ``(dim, tag)`` differs from the offset formula, so the
    condition is surfaced loudly.
    """


class ComposeReinforceCrossPartError(ComposeError, ValueError):
    """An embedded-reinforcement tie spans two source Parts (ADR 0067 P5.1).

    A ``LadrunoEmbeddedRebar`` tie inverse-maps a rebar node into the
    shape functions of ONE host element, so its ``rebar_node`` and
    ``host_nodes`` must live in the same Part. When a composed source's
    Part structure puts them in different Parts, the offset rewrite would
    silently produce a tie with broken conformal topology — so compose
    rejects it. (Unlike a tied-contact ``SurfaceCouplingRecord``, which is
    *designed* to bridge surfaces and may legitimately span Parts, an
    embedded tie's bond assumes a co-meshed host.) Recovery: flatten the
    source's Part structure, or keep each rebar within one Part.
    """


class ComposeFilterWarning(UserWarning):
    """One-line warning per filtered-with-warning record kind per
    compose call per ADR 0038 §"Merge semantics".

    Emitted by the merge engine in Phase 3B.2 for the stages /
    time-series / load-patterns kinds.  Defined here so the warning
    class lives with its sibling errors.
    """


class ComposeDroppedStreamWarning(UserWarning):
    """The source module carries a non-empty neutral-zone stream that
    compose does not carry, so the composed module arrives without it.

    One warning per dropped stream per compose call, naming the stream
    and its record count (program slice B2-2, D9).  The streams that
    trip it are listed in :data:`_UNCARRIED_ELEMENT_STREAMS`, which is
    empty today: ``elements.rebar_elements`` is carried since AS2a
    (ADR 0117 D4).  Carried streams and empty ones stay silent.  Silence per call with
    ``warnings.simplefilter("ignore", ComposeDroppedStreamWarning)``.

    It also fires once per module whose file carries a building
    registration (``/building``, ADR 0143 Amendment 1): the composed model
    keeps the host's registration only, because a rotation, a translation
    and two level ladders have no safe merge (:func:`_warn_dropped_building`).
    """


# ---------------------------------------------------------------------------
# Nested composition — depth tracking + separator alternation (Phase 3E.1)
# ---------------------------------------------------------------------------
#
# ADR 0038 §"Nested composition" — three coupled rules for composing
# a source that is itself a composed assembly:
#
#   1. Depth limit: ``source_depth >= max_compose_depth`` raises
#      :class:`ComposeDepthExceededError`.  Default ``max_compose_depth = 3``.
#   2. Separator alternation: at depth N the outer namespace separator
#      flips ``.`` ↔ ``/`` so depth boundaries stay parseable.  Convention:
#      depth 1 = ``.``, depth 2 = ``/``, depth 3 = ``.``, ... (odd = ``.``,
#      even = ``/``).
#   3. Provenance graft: source's existing ``composed_from`` records get
#      their labels re-prefixed with the outer label (using the depth-N
#      separator) and surface in the host's flat ``composed_from`` chain.

#: Default cap on nested-compose depth per ADR 0038 §"Nested composition".
#: Class constant on :class:`Compose`; the public ``compose(...)`` method
#: also accepts ``max_compose_depth=N`` as a per-call override.
DEFAULT_MAX_COMPOSE_DEPTH: int = 3

#: Advisory threshold on a compose's interface size per ADR 0038
#: §"v1 scope gate" (Phase 3F.1).  The Phase 1 microbenchmark passed
#: at 10k x 4 ranks but breached emit / parse / RSS thresholds at
#: 100k x 8 ranks; the middle-branch decision was to ship compose at
#: full scope and emit a :class:`ComposeInterfaceSizeWarning` when the
#: caller's compose lands in the regime where downstream cross-rank
#: emit / parse cost may become a problem.
#:
#: "Interface size" here is the count of MP-style constraint records
#: in the rewritten bundle (node-side + element-side) — each replicates
#: across ranks per ADR 0027's cross-partition emission rules, so the
#: replication cost scales with the constraint count regardless of
#: rank count.  Constants in :data:`apeGmsh.mesh._compose` rather than
#: a sub-config because the threshold is a property of the Phase 1
#: gate, not user configuration.
WARN_INTERFACE_SIZE: int = 50_000

#: Separators allowed at compose-namespace boundaries.  The first entry
#: is the canonical "outer" separator at depth 1; the alternation rule
#: walks this tuple modulo ``len(_DEPTH_SEPARATORS)``.
_DEPTH_SEPARATORS: tuple[str, ...] = (".", "/")


def _separator_for_depth(depth: int) -> str:
    """Return the namespace separator for a compose at *result* depth.

    ADR 0038 §"Nested composition" — depth 1 (first compose) uses ``.``;
    depth 2 uses ``/``; depth 3 uses ``.``; ... and so on (odd → ``.``,
    even → ``/``).  The alternation makes nesting depth structurally
    visible to anyone parsing the joined label.

    Parameters
    ----------
    depth : int
        The result depth — i.e. ``source_depth + 1``.  Must be ``>= 1``;
        depth 0 (no compose at all) does not appear in any label and
        callers should not query the separator for it.

    Returns
    -------
    str
        ``"."`` when ``depth`` is odd, ``"/"`` when ``depth`` is even.
    """
    if depth < 1:
        raise ValueError(
            f"depth must be >= 1, got {depth} — depth 0 has no separator"
        )
    # depth 1 → index 0 → "."; depth 2 → index 1 → "/"; depth 3 → 0 → ".".
    return _DEPTH_SEPARATORS[(depth - 1) % len(_DEPTH_SEPARATORS)]


def _label_depth(label: str) -> int:
    """Return the compose depth encoded in a joined module label.

    A label without any separator is depth 1 (the leaf of a single
    compose); each additional separator (either ``.`` or ``/``) marks
    one more level of nesting.

    Examples
    --------
    >>> _label_depth("bolt")
    1
    >>> _label_depth("partA.bolt_head")
    2
    >>> _label_depth("assemblyM/partA.bolt_head")
    3
    >>> _label_depth("bayP.assemblyM/partA.bolt_head")
    4
    """
    if not label:
        return 0
    seps = sum(1 for ch in label if ch in _DEPTH_SEPARATORS)
    return seps + 1


def _compose_depth_of_records(records: "tuple[ComposeRecord, ...]") -> int:
    """Return the max compose depth across a ``composed_from`` tuple.

    Returns 0 when ``records`` is empty (an uncomposed FEMData).
    Otherwise the result is the max :func:`_label_depth` across the
    record labels — a flat-graft tuple's depth equals the highest
    joined-label depth in the chain.
    """
    if not records:
        return 0
    return max(_label_depth(rec.label) for rec in records)


def _join_module_label(outer: str, inner: str, *, result_depth: int) -> str:
    """Prefix ``inner`` with ``outer`` using the depth-N separator.

    Used by the provenance graft when ``outer`` is being composed
    around a source whose ``composed_from`` already carries
    ``inner``-labeled records.  The result's depth is ``result_depth``
    (``= _label_depth(inner) + 1`` for the grafted entry, or
    ``result_depth = 1 + source_depth`` for the new top-level entry
    when ``inner`` is empty / leaf-only).

    Parameters
    ----------
    outer : str
        The new top-level compose label assigned by the caller.
        Validated upstream to contain no separators.
    inner : str
        The pre-existing joined label from the source's
        ``composed_from``.  May contain mixed ``.`` / ``/`` separators
        from earlier composes.
    result_depth : int
        The depth at which the joined label sits in the resulting
        host's ``composed_from`` chain.  Drives the separator choice.

    Returns
    -------
    str
        ``"{outer}{sep}{inner}"`` where ``sep`` = depth-``result_depth``
        separator.  When ``inner`` is empty, returns ``outer``.
    """
    if not inner:
        return outer
    sep = _separator_for_depth(result_depth)
    return f"{outer}{sep}{inner}"


# ── Tree view (compose_tree) — derived from flat composed_from ─────


def _split_joined_label(label: str) -> tuple[str, ...]:
    """Inverse of :func:`_join_module_label`: split a joined label into
    its per-depth component tuple.

    A joined label is built by progressively joining components with
    the depth-N separator picked by :func:`_separator_for_depth`.  For
    a result-depth-N label, the LEFTMOST separator is at depth N (the
    outermost join), the next is at depth N-1, and so on down to
    depth 2 (the join between the last two components).  This helper
    walks the label left-to-right, validates that each separator
    matches the expected depth-N alternation, and returns the
    components as a tuple in outer-to-inner order.

    Examples
    --------
    >>> _split_joined_label("partA")
    ('partA',)
    >>> _split_joined_label("outer/inner")
    ('outer', 'inner')
    >>> _split_joined_label("top.assemblyM/partA")
    ('top', 'assemblyM', 'partA')

    Raises
    ------
    ComposeError
        When a separator at position k from the left does not match
        ``_separator_for_depth(N - k + 1)`` — i.e. the label was not
        produced by :func:`_join_module_label` and the alternation
        rule is violated.  This is the fail-loud signal the spec
        calls out (a label like ``"top/foo/bar"`` — `/` at the
        outermost depth where `.` is expected).
    """
    if not label:
        return ()
    n = _label_depth(label)
    if n == 1:
        return (label,)
    # Collect separator positions in left-to-right order.
    sep_positions = [
        i for i, ch in enumerate(label) if ch in _DEPTH_SEPARATORS
    ]
    # n - 1 == len(sep_positions) by construction of _label_depth.
    # Validate each separator's identity against the alternation rule.
    for k, idx in enumerate(sep_positions, start=1):
        expected_depth = n - k + 1
        expected_sep = _separator_for_depth(expected_depth)
        if label[idx] != expected_sep:
            raise ComposeError(
                f"compose_tree: joined label {label!r} violates the "
                f"separator-alternation rule at position {idx} "
                f"(separator {label[idx]!r} at depth {expected_depth}, "
                f"expected {expected_sep!r} per ADR 0038 §'Nested "
                f"composition'). The label was not produced by "
                f"_join_module_label and cannot be parsed."
            )
    # Split at the validated separator positions.
    components: list[str] = []
    prev = 0
    for idx in sep_positions:
        components.append(label[prev:idx])
        prev = idx + 1
    components.append(label[prev:])
    # Defensive: empty component slots indicate two adjacent separators
    # or a leading/trailing separator — fail-loud (cannot round-trip).
    for c in components:
        if not c:
            raise ComposeError(
                f"compose_tree: joined label {label!r} has an empty "
                f"component (adjacent separators or leading/trailing "
                f"separator); not a valid _join_module_label output."
            )
    return tuple(components)


@dataclass(frozen=True)
class ComposeTreeNode:
    """One node in a derived compose-tree view of ``fem.composed_from``.

    A :class:`ComposeTreeNode` reconstructs the nested-compose
    hierarchy from the flat-graft storage shipped by PR #369: each
    record in :attr:`FEMData.composed_from` carries its full joined
    label (``"outer.middle/inner"`` etc.) and surfaces as a top-level
    entry.  :meth:`FEMData.compose_tree` parses those joined labels
    via :func:`_split_joined_label` and returns a tuple of root
    nodes, each carrying its direct children recursively.

    Parameters
    ----------
    label : str
        The component name at this level — i.e. the original
        user-supplied ``label=`` from the compose call that produced
        this node.  For nested composes this is the leaf component
        (e.g. ``"partA"``), NOT the joined label
        (e.g. ``"outer/partA"``); the joined label lives on
        :attr:`record`.
    record : ComposeRecord
        The flat :class:`ComposeRecord` from ``fem.composed_from``
        corresponding to this node.  Its ``label`` is the joined
        joined label (full path from the root).
    children : tuple[ComposeTreeNode, ...]
        Direct child nodes — composes that were nested INSIDE this
        one at the next depth.  Empty tuple for leaf nodes.

    Notes
    -----
    Frozen and hashable — mirrors the rest of the compose package's
    frozen-dataclass conventions (:class:`ComposeRecord`,
    :class:`ComposedModule`, :class:`_RewrittenBundle`).
    """

    label: str
    record: "ComposeRecord"
    children: "tuple[ComposeTreeNode, ...]" = ()


def _build_compose_tree(
    records: "tuple[ComposeRecord, ...]",
) -> "tuple[ComposeTreeNode, ...]":
    """Build a tuple of root :class:`ComposeTreeNode` from a flat
    ``composed_from`` tuple.

    Each record's joined label is parsed via
    :func:`_split_joined_label` into per-depth components; the tree
    is assembled by inserting each (components, record) pair at the
    path described by the components.

    Per the flat-graft contract (PR #369), every non-leaf path-prefix
    also appears as its own top-level :class:`ComposeRecord` in the
    flat list (e.g. depth-3 host has ``["bayP", "bayP/assemblyM",
    "bayP.assemblyM/partA"]``), so the tree-builder finds a record at
    every node it constructs.

    Parameters
    ----------
    records : tuple[ComposeRecord, ...]
        Flat compose records, typically ``tuple(fem.composed_from)``.

    Returns
    -------
    tuple[ComposeTreeNode, ...]
        Root nodes in sorted (compose-label) order.  Empty tuple
        when ``records`` is empty (an uncomposed FEMData).
    """
    if not records:
        return ()
    # Index records by their joined label for O(1) lookup during the
    # depth-first tree build.  ComposeSet already enforces uniqueness
    # by joined label, but we accept any tuple here.
    by_label: dict[str, "ComposeRecord"] = {rec.label: rec for rec in records}

    # Group records by their depth-1 root component.  Walk every
    # record once, split it, and bucket by ``components[0]``.
    roots_to_descendants: dict[str, list[tuple[tuple[str, ...], "ComposeRecord"]]] = {}
    for rec in records:
        components = _split_joined_label(rec.label)
        # Defensive: _split_joined_label returned () only for the
        # empty-label case; ComposeLabelError forbids empty user labels
        # so this should be unreachable on valid records.
        if not components:
            raise ComposeError(
                f"compose_tree: record {rec!r} has an empty joined label; "
                "this should be unreachable per ComposeLabelError."
            )
        root = components[0]
        roots_to_descendants.setdefault(root, []).append((components, rec))

    def _build_subtree(
        prefix_components: tuple[str, ...],
    ) -> "ComposeTreeNode":
        """Build the subtree rooted at the record whose components
        equal ``prefix_components``."""
        # Reconstruct the joined label inside-out: start from the
        # innermost (leaf) component at depth 1, then wrap each outer
        # component using the depth-N separator from
        # :func:`_join_module_label`.  E.g. for components
        # ``("bayP", "assemblyM", "partA")``: start ``"partA"`` →
        # wrap with ``"assemblyM"`` at depth 2 → ``"assemblyM/partA"``
        # → wrap with ``"bayP"`` at depth 3 →
        # ``"bayP.assemblyM/partA"``.
        join_label = prefix_components[-1]
        for k in range(len(prefix_components) - 1, 0, -1):
            outer = prefix_components[k - 1]
            result_depth = len(prefix_components) - k + 1
            join_label = _join_module_label(
                outer, join_label, result_depth=result_depth,
            )
        record = by_label.get(join_label)
        if record is None:
            # Shouldn't happen given the flat-graft contract, but
            # surface it loudly if a record is missing — caller
            # passed a malformed records tuple.
            raise ComposeError(
                f"compose_tree: missing record for joined label "
                f"{join_label!r}; the flat-graft contract requires "
                f"every ancestor path to appear as a top-level "
                f"ComposeRecord."
            )
        # Find direct children: any record whose components are
        # exactly ``prefix_components + (next_comp,)`` for some next.
        prefix_len = len(prefix_components)
        child_components_seen: set[tuple[str, ...]] = set()
        for components, _rec in roots_to_descendants[prefix_components[0]]:
            if len(components) == prefix_len + 1 and (
                components[:prefix_len] == prefix_components
            ):
                child_components_seen.add(components)
        children = tuple(
            _build_subtree(c)
            for c in sorted(child_components_seen)
        )
        return ComposeTreeNode(
            label=prefix_components[-1],
            record=record,
            children=children,
        )

    roots = tuple(
        _build_subtree((root_name,))
        for root_name in sorted(roots_to_descendants.keys())
    )
    return roots


def _read_source_composed_from(source_path: "str | Path") -> tuple:
    """Best-effort read of a source H5's ``/composed_from/`` group.

    Returns an empty tuple when the source is uncomposed (no
    ``/composed_from/`` group on disk) or pre-2.9.0 (the group can't
    exist on those schemas).  Used by the depth check to validate
    nested-compose limits before any merge work runs.

    Probes optional children with ``in`` per the h5py optional-child
    ``.get()`` hazard (``project_h5py_optional_child_get_hazard``).
    """
    import h5py

    from ._femdata_h5_io import _read_composed_from

    p = Path(source_path)
    with h5py.File(str(p), "r") as f:
        if "composed_from" not in f:
            return ()
        return _read_composed_from(f["composed_from"])


# ---------------------------------------------------------------------------
# Rewritten bundle + rewrite engine (Phase 3B.2a / ADR 0038)
# ---------------------------------------------------------------------------
#
# The bundle is the output of the read+rewrite half of compose.  Phase
# 3B.2b will consume it to merge into the host ``FEMData``; this PR
# only ships the producer.  See ADR 0038 §"Tag-offset scheme" and
# §"Tag-reference rewrite checklist".


@dataclass(frozen=True)
class _RewrittenBundle:
    """Internal: rewritten IMPORT-verdict records ready to merge.

    Produced by :func:`_rewrite_source_for_compose`; consumed by Phase
    3B.2b's host-merge step.  Carries the rewritten record lists keyed
    by record kind plus the compose metadata needed to populate the
    host's :class:`~apeGmsh._kernel.records._compose.ComposeRecord`.

    FILTER + DISCARD verdicts are dropped silently in this slice —
    3B.2b emits the user-facing :class:`ComposeFilterWarning`.  The
    bundle is a flat container — no analysis happens during
    construction; rewrites are applied before instantiation.
    """

    # ── Compose metadata (populates ComposeRecord in 3B.2b) ────────
    label: str
    source_path: str
    source_fem_hash: str
    source_neutral_schema_version: str
    translate: tuple[float, float, float]
    rotate: tuple[float, float, float, float] | None
    partition_rank: int | None
    properties: dict
    composed_at: str

    # ── Reservation window ─────────────────────────────────────────
    base: int
    size: int
    source_span: int
    source_min_tag: int

    # ── Rewritten IMPORT records ───────────────────────────────────
    #
    # Container shape matches what 3B.2b will iterate to splice into
    # the host broker.  Nodes / elements are stored as raw numpy
    # arrays (the broker's native shape) — the rewriter rebuilds
    # them from a fresh ``read_fem_h5`` call so the bundle owns its
    # own buffers (no aliasing back to the source file).  PG / label
    # records remain in their broker dict shape because the broker
    # has no dataclass wrapping; constraint / load / mass / SP
    # records carry the dataclass instances with offset-rewritten
    # tag fields and ``{label}.``-prefixed name fields.
    node_ids: np.ndarray
    node_coords: np.ndarray
    node_ndf: np.ndarray | None
    # elements: ``{type_code: ElementGroup}`` mirroring the broker's
    # ``ElementComposite._groups``.  Each group's ``ids`` and
    # ``connectivity`` are offset-rewritten.
    element_groups: dict
    # Per-side PG / label dict — the broker's native
    # ``{(dim, tag): info_dict}`` shape; ``info_dict`` carries the
    # rewritten ``node_ids`` / ``element_ids`` arrays and the
    # ``{label}.``-prefixed ``name`` string.
    node_physical: dict
    elem_physical: dict
    node_labels: dict
    elem_labels: dict
    # Mesh selections: ``MeshSelectionStore`` instance (or ``None``).
    mesh_selection: Any
    # Parts: ``{label_str: set[int]}`` (node-side, element-side).
    part_node_map: dict
    part_elem_map: dict
    # Constraint / load / SP record lists.  Each entry is a dataclass
    # instance with offset-rewritten tag fields.  Masses are NOT a
    # record tuple here — they live columnar on ``mass_set`` below
    # (ADR 0065 v2 review hardening: the old eager
    # ``mass_records=tuple(mass_set)`` boxed one MassRecord per node on
    # every compose — ~GBs at multi-M nodes — and nothing consumed it).
    node_constraints: tuple
    elem_constraints: tuple
    nodal_loads: tuple
    element_loads: tuple
    sp_records: tuple
    # Nested provenance graft (Phase 3E.1 / ADR 0038 §"Nested
    # composition"): the source's own ``composed_from`` records,
    # each with its ``label`` already re-prefixed with the outer
    # compose label via :func:`_join_module_label` (so the merge
    # engine can splice them directly into the host's flat
    # ``composed_from`` chain).  Empty tuple when the source is
    # uncomposed (the depth-1 case).
    grafted_compose_records: tuple = ()
    # ADR 0065 v2 / plan_emit_memory_columnar.md C1–C3 — the columnar
    # rewritten masses (offset node_ids), the vectorized sibling of
    # the retired ``mass_records`` tuple.  The merge adopts these columns
    # directly instead of the O(N²) per-record ``with_mass`` append loop.
    # ``None`` only for a hand-built bundle with no masses.
    mass_set: "Any | None" = None
    # Pre-joined module_label arrays for nodes / elements (Phase 3E.1).
    # When the source is depth-0 (uncomposed) these are ``None`` and
    # the merge engine falls back to the simple "stamp every row with
    # ``bundle.label``" path.  When the source is nested, each row's
    # joined label is ``label`` for source-host-owned rows or
    # ``{label}{sep}{inner}`` for rows that came from a prior compose.
    node_module_label_joined: "np.ndarray | None" = None
    element_module_label_joined: "dict[int, np.ndarray] | None" = None
    # Per-node provenance (decoupled nodes — ADR 0049), aligned to
    # ``node_ids``.  ``None`` when the source has no decoupled nodes.
    node_provenance: "np.ndarray | None" = None
    # Per-element source entity (neutral 2.36.0), keyed like
    # ``element_groups`` and aligned to each group's ``ids``.  Carried
    # verbatim, never offset: entity tags are not element or node tags,
    # and ``module_label`` namespaces them per module.  ``None`` when
    # the source carries no stream.
    element_entity: "dict[int, np.ndarray] | None" = None
    # Embedded-reinforcement ties (ADR 0067 P5.1): the source's
    # ``elements.reinforce_ties`` (ReinforceTieRecord), offset-rewritten
    # via tag_rewrite_spec (rebar_node scalar + host_nodes array; name +
    # bond namespace-prefixed).  Empty when the source has no rebar.
    reinforce_ties: tuple = ()
    # Node-to-host embedment ties (ADR 0073 g.embed): the source's
    # ``elements.embed_ties`` (EmbedTieRecord), offset-rewritten via
    # tag_rewrite_spec (node scalar + host_nodes array; name
    # namespace-prefixed).  Empty when the source declares no embeds.
    embed_ties: tuple = ()
    # Fork contact interactions (ADR 0073): the source's
    # ``elements.contacts`` (ContactRecord) and ``elements.contact_planes``
    # (ContactPlaneRecord), offset-rewritten via tag_rewrite_spec
    # (master_faces / slave_nodes / slave_faces node tags; name
    # namespace-prefixed), with the records' own geometry (``outward`` /
    # ``normal`` direction vectors, ``point`` position) carried through
    # the module's rotate+translate.  Empty when the source declares no
    # contacts.
    contacts: tuple = ()
    contact_planes: tuple = ()
    # Oriented coincident-pair zeroLength interfaces (ADR 0093 S6): the
    # source's ``elements.interfaces`` (InterfaceRecord), offset-rewritten
    # via tag_rewrite_spec (master_node / slave_node / phantom_node node
    # tags + the backing_element element tag, all on the module's single
    # reservation offset; the nested phantom-bridge equalDOF is rewritten
    # recursively), with the record's own geometry (the ``orient``
    # 6-tuple's two direction vectors, the ``phantom_coords`` position)
    # carried through the module's rotate+translate per INV-2.  Empty
    # when the source declares no interfaces.
    interfaces: tuple = ()
    # Auto-emitted rebar elements (ADR 0117 D4): bar cells offset, PG
    # prefixed, material ``{label}.{name}``.
    rebar_elements: tuple = ()
    source_units: "str | None" = None


# ── Helper: schema-version + tag-span reader ───────────────────────


def _compute_source_span(
    source_path: "str | Path",
) -> tuple[int, int, int]:
    """Return ``(span, min_tag, max_tag)`` from a 2.8/2.9 source H5.

    ADR 0038 §"Tag-offset scheme — per-module auto-sizing".  For
    2.9.x sources, ``span`` is read from the ``/meta/@tag_span_max``
    attribute (O(1)).  For 2.8.x sources lacking that attribute, falls
    back to a dataset scan over ``/nodes/ids`` + ``/elements/{type}/ids``
    and emits one :class:`UserWarning` per call:

        "source written by pre-2.9.0 apeGmsh; tag span computed by
         dataset scan — re-save under 2.9.0 to skip this on future
         composes"

    The min/max include both nodes and elements (compose reserves one
    window covering both classes uniformly — see ADR 0038 line 294).

    Raises
    ------
    SchemaVersionError
        When the source's neutral schema is below the reader's floor
        (ADR 0113 (#1303); e.g. pre-2.10.x) or newer than the reader.
    """
    import h5py

    from apeGmsh.opensees.emitter.h5_reader import MalformedH5Error
    from apeGmsh.opensees._internal.schema_version import (
        NEUTRAL,
        read_zone_version,
        reader_version,
        validate_zone_version,
    )

    p = Path(source_path)
    with h5py.File(str(p), "r") as f:
        if "meta" not in f:
            raise MalformedH5Error(
                f"{p}: missing /meta group; not an apeGmsh model.h5"
            )
        meta_attrs = f["meta"].attrs
        # Schema gate — pre-2.10.x is below the reader's floor and
        # surfaces a typed SchemaVersionError (the same surface
        # ``read_fem_h5`` raises on stale sources).
        file_version = read_zone_version(meta_attrs, NEUTRAL)
        if file_version is not None:
            validate_zone_version(
                file_version, reader_version(NEUTRAL), zone=NEUTRAL,
            )

        # 2.9.x fast path: /meta/@tag_span_max is present.
        if "tag_span_max" in meta_attrs:
            span = int(meta_attrs["tag_span_max"])
            min_tag, max_tag = _scan_min_max_tags(f)
            # Defensive: if the span attr disagrees with the scan
            # (re-saved file?), trust the scan — span is derived from
            # min/max in the writer.  Tests assert the 2.9 happy path
            # uses the attr value, so prefer it when consistent.
            if max_tag - min_tag + 1 == span:
                return span, min_tag, max_tag
            return max_tag - min_tag + 1, min_tag, max_tag

        # 2.8.x fallback: one-shot warning + dataset scan.
        warnings.warn(
            f"source written by pre-2.9.0 apeGmsh; tag span computed by "
            f"dataset scan — re-save under 2.9.0 to skip this on future "
            f"composes",
            UserWarning,
            stacklevel=2,
        )
        min_tag, max_tag = _scan_min_max_tags(f)
        return max_tag - min_tag + 1, min_tag, max_tag


def _scan_min_max_tags(f: Any) -> tuple[int, int]:
    """Dataset scan over ``/nodes/ids`` + ``/elements/{type}/ids``.

    Returns ``(min_tag, max_tag)`` covering both nodes and elements.
    An empty H5 returns ``(0, 0)`` — the compose engine handles that
    edge case at the reservation step.
    """
    mins: list[int] = []
    maxs: list[int] = []
    if "nodes" in f and "ids" in f["nodes"]:
        nids = f["nodes/ids"][...]
        if nids.size > 0:
            mins.append(int(nids.min()))
            maxs.append(int(nids.max()))
    if "elements" in f:
        for type_name in f["elements"].keys():
            sub = f["elements"][type_name]
            if hasattr(sub, "keys") and "ids" in sub:
                eids = sub["ids"][...]
                if eids.size > 0:
                    mins.append(int(eids.min()))
                    maxs.append(int(eids.max()))
    if not mins:
        return 0, 0
    return min(mins), max(maxs)


# ── Helper: reservation window math ────────────────────────────────


def _compute_reservation(
    source_span: int,
    host_max_tag: int,
    previous_reservations: tuple[tuple[int, int], ...] = (),
    *,
    granularity: int = 1_000_000,
    compose_size_per_module: int | None = None,
) -> tuple[int, int]:
    """Return ``(base, size)`` per ADR 0038 §"Tag-offset scheme".

    Parameters
    ----------
    source_span : int
        Source's ``max_tag - min_tag + 1`` (from
        :func:`_compute_source_span`).
    host_max_tag : int
        The host's current maximum tag — the reservation must sit
        strictly above it.  Pass ``0`` for an empty host.
    previous_reservations : tuple of (base, size)
        Reservations already issued under previous compose calls.
        When non-empty, the new base is ``previous_base + previous_size``
        of the last entry rather than rounded up from ``host_max_tag``.
    granularity : int, default 1_000_000
        Power-of-10 round-up unit (``Compose.RESERVATION_GRANULARITY``).
    compose_size_per_module : int or None
        Explicit reservation-size floor.  When supplied, ``size`` is
        ``max(auto_size, compose_size_per_module)``.

    Returns
    -------
    (int, int)
        ``(base, size)`` of the new reservation window.
    """
    # Auto-size from the source's actual span.
    auto_size = (
        (source_span + granularity - 1) // granularity
    ) * granularity
    # ``compose_size_per_module`` is a FLOOR (advisory headroom for
    # users who expect the source to grow — ADR 0038 line 264-270);
    # the rewriter still computes the natural size and takes the
    # larger of the two.
    if compose_size_per_module is not None:
        size = max(auto_size, compose_size_per_module)
    else:
        size = auto_size
    # Empty source edge case — span 0 round-trips to size 0 which
    # would collapse the reservation.  Snap to one granularity unit so
    # the rest of the pipeline has a non-degenerate window.
    if size == 0:
        size = granularity

    if previous_reservations:
        prev_base, prev_size = previous_reservations[-1]
        base = prev_base + prev_size
    else:
        # First compose: round host_max_tag up to the next granularity
        # boundary so the reservation sits clearly above existing tags.
        base = (
            (host_max_tag + granularity) // granularity
        ) * granularity
    return base, size


# ── Helper: geometric transform ────────────────────────────────────


def _apply_geometric_transform(
    xyz: np.ndarray,
    *,
    translate: tuple[float, float, float],
    rotate: tuple[float, float, float, float] | None,
) -> np.ndarray:
    """Apply rotate-then-translate to an ``(N, 3)`` node-coord array.

    ``rotate`` is axis-angle ``(x, y, z, theta)`` with ``theta`` in
    radians, matching ``gmsh.model.occ.rotate(...)`` (ADR 0038 line 101).
    ``translate`` is a 3-vector applied AFTER rotation.  Returns a NEW
    array; input is not mutated.  When ``rotate is None`` AND
    ``translate == (0, 0, 0)``, returns the input unchanged
    (no-copy fast path).
    """
    arr = np.asarray(xyz, dtype=np.float64)
    is_identity_translate = all(float(t) == 0.0 for t in translate)
    if rotate is None and is_identity_translate:
        return arr  # no-copy fast path

    out = arr
    if rotate is not None:
        ax, ay, az, theta = (
            float(rotate[0]), float(rotate[1]),
            float(rotate[2]), float(rotate[3]),
        )
        # Normalise the axis (Gmsh's rotate is axis-angle; the axis
        # must be a unit vector for the Rodrigues formula).
        axis = np.array([ax, ay, az], dtype=np.float64)
        norm = float(np.linalg.norm(axis))
        if norm == 0.0:
            # Degenerate axis with non-zero theta is ill-defined; fall
            # back to identity rotation (consistent with gmsh's tolerant
            # behaviour).
            out = arr.copy()
        else:
            axis = axis / norm
            c = float(np.cos(theta))
            s = float(np.sin(theta))
            one_minus_c = 1.0 - c
            kx, ky, kz = float(axis[0]), float(axis[1]), float(axis[2])
            # Rodrigues rotation matrix.
            R = np.array([
                [c + kx * kx * one_minus_c,
                 kx * ky * one_minus_c - kz * s,
                 kx * kz * one_minus_c + ky * s],
                [ky * kx * one_minus_c + kz * s,
                 c + ky * ky * one_minus_c,
                 ky * kz * one_minus_c - kx * s],
                [kz * kx * one_minus_c - ky * s,
                 kz * ky * one_minus_c + kx * s,
                 c + kz * kz * one_minus_c],
            ], dtype=np.float64)
            out = arr @ R.T

    if not is_identity_translate:
        out = out + np.array(translate, dtype=np.float64)
    return out


def _record_geometry_fields() -> dict[type, tuple[tuple[str, ...], ...]]:
    """The instance frame rule (ADR 0117), field by field.

    Each constraint record kind the merge carries maps to ``(points,
    directions, nested)``: points move by ``R x + t``, directions
    (unit vectors, normals, offsets, an angular velocity) by ``R v``
    only, and ``nested`` names the child record lists to walk. Every
    other field is a tag, a weight, a natural coordinate or a scalar,
    which no rigid placement changes. A record kind missing here raises
    in :func:`_place_record_geometry`: a new kind must be classified
    before it can be composed.
    """
    from .._kernel.records._constraints import (
        ContactPlaneRecord, ContactRecord, EmbedTieRecord, InterfaceRecord,
        InterpolationRecord, NodeGroupRecord, NodePairRecord,
        NodeToSurfaceRecord, ReinforceTieRecord, SurfaceCouplingRecord,
    )
    return {
        NodePairRecord: ((), ("offset",), ()),
        NodeGroupRecord: ((), ("offsets", "plane_normal", "omega"), ()),
        InterpolationRecord: (("projected_point",), (), ()),
        SurfaceCouplingRecord: ((), (), ("slave_records",)),
        NodeToSurfaceRecord: (
            ("phantom_coords",), (),
            ("rigid_link_records", "equal_dof_records")),
        ReinforceTieRecord: ((), ("direction",), ()),
        EmbedTieRecord: ((), (), ()),
        ContactRecord: ((), ("outward",), ()),
        ContactPlaneRecord: (("point",), ("normal",), ()),
        InterfaceRecord: (
            ("phantom_coords",), ("orient",), ("equal_dof_records",)),
    }


def _place_vectors(
    value: Any,
    *,
    translate: tuple[float, float, float],
    rotate: tuple[float, float, float, float] | None,
    what: str,
) -> Any:
    """Place a stack of 3-vectors, keeping the container (tuple / ndarray)."""
    arr = np.asarray(value, dtype=np.float64)
    if arr.size % 3:
        raise ValueError(
            f"compose: {what} has {arr.size} components, not a stack of "
            f"3-vectors; it cannot be placed by the module transform.")
    moved = _apply_geometric_transform(
        arr.reshape(-1, 3), translate=translate, rotate=rotate,
    )
    if isinstance(value, np.ndarray):
        return moved.reshape(arr.shape)
    return tuple(float(x) for x in moved.reshape(-1))


def _place_record_geometry(
    rec: Any,
    *,
    translate: tuple[float, float, float],
    rotate: tuple[float, float, float, float] | None,
) -> Any:
    """Carry a constraint record's own geometry through the module transform.

    The node coords move by ``R x + t``, so the geometry a record caches
    must move with them (ADR 0117, the instance frame rule): a point
    (``phantom_coords``, ``projected_point``, a contact plane's
    ``point``) by ``R x + t``; a direction (``outward``, ``normal``,
    ``plane_normal``, ``direction``, ``omega``, the stacked ``orient``
    triad, the ``offset`` / ``offsets`` vectors) by ``R v``, never
    translated. Rotating only part of an ``orient`` stack would leave
    the pair's frame non-orthogonal, so every vector in it turns.
    ``outward="winding"`` carries no vector: the side follows the master
    chain's winding, whose node coords already moved.

    Raises ``TypeError`` for a record kind with no entry in
    :func:`_record_geometry_fields`. Returns ``rec`` unchanged when no
    field applies.
    """
    table = _record_geometry_fields()
    try:
        points, directions, nested = table[type(rec)]
    except KeyError:
        raise TypeError(
            f"compose: record kind {type(rec).__name__} has no entry in "
            f"the instance frame table; classify each of its point and "
            f"direction fields in _record_geometry_fields."
        ) from None
    kind = type(rec).__name__
    changes: dict[str, Any] = {}
    for fname in points:
        value = getattr(rec, fname)
        if value is not None:
            changes[fname] = _place_vectors(
                value, translate=translate, rotate=rotate,
                what=f"{kind}.{fname}")
    if rotate is not None:
        for fname in directions:
            value = getattr(rec, fname)
            if value is None or isinstance(value, str):
                continue
            changes[fname] = _place_vectors(
                value, translate=(0.0, 0.0, 0.0), rotate=rotate,
                what=f"{kind}.{fname}")
    for fname in nested:
        changes[fname] = [
            _place_record_geometry(child, translate=translate, rotate=rotate)
            for child in getattr(rec, fname)
        ]
    return _dc_replace(rec, **changes) if changes else rec


#: The instance frame rule for load records (ADR 0117, the load note):
#: every field's class. ``by_source`` is a nodal force or moment, which
#: turns by ``R v`` unless the record is a reduced body force; ``params``
#: is classified per load type in :data:`_ELEMENT_LOAD_PARAMS`; the rest
#: (tags, names, DOF indices, scalars, flags) never transform.
_LOAD_FIELDS: dict[str, dict[str, str]] = {
    "NodalLoadRecord": {
        "kind": "token", "pattern": "name", "name": "name",
        "node_id": "tag", "force_xyz": "by_source",
        "moment_xyz": "by_source", "basis": "token", "source": "token",
    },
    "ElementLoadRecord": {
        "kind": "token", "pattern": "name", "name": "name",
        "element_id": "tag", "load_type": "token", "params": "params",
    },
    "SPRecord": {
        "kind": "token", "pattern": "name", "name": "name",
        "node_id": "tag", "dof": "dof", "value": "scalar",
        "is_homogeneous": "flag",
    },
}

#: Element-load ``params`` by ``load_type``: the key groups that form one
#: authored 3-vector (turn by ``R v``) and the keys that stay put. Gravity
#: ``g`` and a body force ``bf`` are global (ADR 0117's load note):
#: rotating a module never tilts its weight.
_ELEMENT_LOAD_PARAMS: dict[str, tuple[tuple[tuple[str, ...], ...], tuple[str, ...]]] = {
    "beamUniform": ((("wx", "wy", "wz"), ("wx_end", "wy_end", "wz_end")), ("aL", "bL")),
    "surfacePressure": ((("direction",),), ("p", "normal")),
    "bodyForce": ((), ("g", "density", "bf")),
}

#: The instance frame rule for the mass record (ADR 0117, the mass
#: note): ``mass`` holds two diagonal tensors, the translational
#: ``(mx, my, mz)`` and the rotary ``(Ixx, Iyy, Izz)``, which turn by
#: ``R diag Rᵀ`` (a value per DOF is a tensor, not a DOF index); the tag
#: and the name never transform.
_MASS_FIELDS: dict[str, dict[str, str]] = {
    "MassRecord": {"node_id": "tag", "mass": "diagonal", "name": "name"},
}

#: A turned mass tensor counts as diagonal when each off-diagonal entry
#: ``(i, j)`` is within this fraction of the larger of its two turned
#: diagonal values ``|M_ii|``, ``|M_jj|``, with a floor of ``64 eps`` times
#: the triple's largest value for the roundoff a zero pair still carries.
_MASS_DIAGONAL_RTOL = 1e-9


def _place_mass_columns(
    mass: np.ndarray,
    *,
    rotate: tuple[float, float, float, float] | None,
    label: str,
    node_ids: np.ndarray,
) -> np.ndarray:
    """Turn the ``(N, 6)`` mass columns by the module rotation.

    Each row holds two diagonal tensors, ``(mx, my, mz)`` and
    ``(Ixx, Iyy, Izz)``, and each turns as ``R diag(d) Rᵀ``. Rows whose
    triple is isotropic (``d == m I``, which ``R`` leaves alone) and
    ``rotate=None`` are left untouched. Otherwise the turned tensor must
    be diagonal, each off-diagonal entry within :data:`_MASS_DIAGONAL_RTOL`
    of the larger of its two turned diagonal values (axis-aligned rotations
    permute the values; a rotation about the
    axis of a transversely isotropic triple keeps them), and the emitted
    values are the source entries themselves, matched to the turned
    diagonal, so every surviving value stays byte-identical to the deck's
    ``repr``. A row the rotation makes non-diagonal raises
    :class:`ComposeError` naming the instance and its nodes, because
    OpenSees ``mass`` takes a diagonal only.

    ``mass`` is the caller's private copy: it is rewritten in place and
    returned. ``node_ids`` are the source-frame ids, for the message.
    """
    if rotate is None or mass.shape[0] == 0:
        return mass
    finite = np.isfinite(mass).all(axis=1)
    if not finite.all():
        broken = node_ids[~finite]
        shown = ", ".join(str(int(i)) for i in broken[:5])
        raise ComposeError(
            f"compose: instance {label!r} is rotated, but the mass on "
            f"node(s) {shown} is not finite, so it cannot be turned; fix "
            f"the source masses or compose it without rotate=.")
    # ``_apply_geometric_transform`` maps rows by ``x @ R.T``, so the
    # identity stack comes back as ``R.T`` (and as ``I`` for the
    # degenerate zero axis it tolerates).
    R = _apply_geometric_transform(
        np.eye(3), translate=(0.0, 0.0, 0.0), rotate=rotate,
    ).T
    for lo, what in ((0, "translational mass"), (3, "rotary inertia")):
        d = mass[:, lo:lo + 3]
        aniso = ~((d[:, 0] == d[:, 1]) & (d[:, 1] == d[:, 2]))
        if not aniso.any():
            continue
        rows = np.flatnonzero(aniso)
        uniq, inverse = np.unique(d[rows], axis=0, return_inverse=True)
        inverse = np.asarray(inverse).reshape(-1)
        turned = np.einsum("ik,nk,jk->nij", R, uniq, R)      # (U, 3, 3)
        diag = np.einsum("nii->ni", turned)                   # (U, 3)
        off = np.abs(turned)
        off[:, (0, 1, 2), (0, 1, 2)] = 0.0
        # Each off-diagonal entry is judged against its own pair of turned
        # diagonal values, so a tiny mass beside a huge one is not hidden
        # by the huge one. A pair whose turned values are both zero (the
        # diaphragm rotary ``(0, 0, Izz)``) still carries the roundoff of
        # the triple's largest value, so the tolerance has that floor.
        # ``~(a <= b)`` keeps a NaN from passing.
        mag = np.abs(diag)
        pair = np.maximum(mag[:, :, None], mag[:, None, :])     # (U, 3, 3)
        floor = 64.0 * np.finfo(np.float64).eps * np.abs(uniq).max(axis=1)
        tol = np.maximum(_MASS_DIAGONAL_RTOL * pair, floor[:, None, None])
        bad = ~(off <= tol).all(axis=(1, 2))
        if bad.any():
            offenders = node_ids[rows[np.isin(inverse, np.flatnonzero(bad))]]
            shown = ", ".join(str(int(i)) for i in offenders[:5])
            more = f", … ({offenders.size} nodes)" if offenders.size > 5 else ""
            ax = tuple(float(v) for v in rotate[:3])
            raise ComposeError(
                f"compose: instance {label!r} is rotated by "
                f"{math.degrees(float(rotate[3])):g} degrees about {ax}, "
                f"which turns the anisotropic {what} on node(s) {shown}"
                f"{more} into a non-diagonal tensor, and OpenSees `mass` "
                f"takes a diagonal only. Rotate the instance by a multiple "
                f"of 90 degrees about a coordinate axis, make that mass "
                f"isotropic, or author it on the assembled model instead.")
        # The turned diagonal is a permutation of the source triple (same
        # eigenvalues): emit the nearest source entry, never the product.
        nearest = np.abs(diag[:, :, None] - uniq[:, None, :]).argmin(axis=2)
        placed = np.take_along_axis(uniq, nearest, axis=1)
        mass[rows, lo:lo + 3] = placed[inverse]
    return mass


def _place_load_record(
    rec: Any,
    *,
    rotate: tuple[float, float, float, float] | None,
) -> Any:
    """Carry a load record through the module rotation (ADR 0117).

    A nodal force or moment authored in the module (``source`` one of
    :data:`NodalLoadSource.BOUNDARY_KINDS`) and an element load's authored
    direction turn by ``R v``. A reduced self-weight or body force
    (``source`` in ``BODY_KINDS``, an element ``g`` / ``bf``) stays global,
    and a DOF index, a scalar or a tag never transforms. A load never
    translates.

    Raises ``TypeError`` for a record kind, field or element-load
    parameter the frame tables do not classify, and ``ComposeError``
    when a rotated module carries a nodal vector whose ``source`` does not
    say whether it is a body force (a record from a file older than
    neutral schema 2.35.0).
    """
    from .._kernel.records._kinds import NodalLoadSource

    kind = type(rec).__name__
    table = _LOAD_FIELDS.get(kind)
    if table is None:
        raise TypeError(
            f"compose: load record kind {kind} has no entry in the "
            f"instance frame table _LOAD_FIELDS.")
    unclassified = {f.name for f in _dc_fields(rec)} - set(table)
    if unclassified:
        raise TypeError(
            f"compose: {kind} fields {sorted(unclassified)} are not "
            f"classified in the instance frame table _LOAD_FIELDS.")
    changes: dict[str, Any] = {}
    if kind == "ElementLoadRecord":
        groups = _ELEMENT_LOAD_PARAMS.get(rec.load_type)
        if groups is None:
            raise TypeError(
                f"compose: element load type {rec.load_type!r} has no "
                f"entry in _ELEMENT_LOAD_PARAMS.")
        turned, kept = groups
        known = {k for grp in turned for k in grp} | set(kept)
        if set(rec.params) - known:
            raise TypeError(
                f"compose: {rec.load_type} params "
                f"{sorted(set(rec.params) - known)} are not classified in "
                f"_ELEMENT_LOAD_PARAMS.")
        if rotate is not None:
            params = dict(rec.params)
            for grp in turned:
                missing = [k for k in grp if k not in params]
                if len(missing) == len(grp):
                    continue
                if missing:
                    raise TypeError(
                        f"compose: {rec.load_type} params lack {missing}; "
                        f"the vector {grp} cannot be turned in part.")
                values = [params[k] for k in grp]
                if len(grp) == 1:
                    params[grp[0]] = _place_vectors(
                        values[0], translate=(0.0, 0.0, 0.0), rotate=rotate,
                        what=f"{rec.load_type}.{grp[0]}")
                else:
                    moved = _place_vectors(
                        tuple(values), translate=(0.0, 0.0, 0.0),
                        rotate=rotate, what=f"{rec.load_type}.{grp}")
                    params.update(zip(grp, moved))
            changes["params"] = params
    elif rotate is not None and "by_source" in table.values():
        vectors = [f for f, c in table.items()
                   if c == "by_source" and getattr(rec, f) is not None]
        if vectors and rec.source not in NodalLoadSource.ALL:
            raise ComposeError(
                f"compose: node {rec.node_id} carries a load with source "
                f"{rec.source!r}, so a rotated module cannot tell an "
                f"authored force (which turns) from a self-weight (which "
                f"stays global). Re-save the module under neutral schema "
                f">= 2.35.0, or compose it without rotate=.")
        if rec.source not in NodalLoadSource.BODY_KINDS:
            for f in vectors:
                changes[f] = _place_vectors(
                    getattr(rec, f), translate=(0.0, 0.0, 0.0),
                    rotate=rotate, what=f"{kind}.{f}")
    return _dc_replace(rec, **changes) if changes else rec


# ── Helper: per-record tag-offset + namespace rewrite ──────────────


def _prefix_namespaced_name(
    outer_label: str, inner_name: str | None,
) -> str | None:
    """Prefix a namespaced *name* (PG name, label, part label, …) with
    ``outer_label`` honouring the depth-N alternation rule (Phase
    3E.1 / ADR 0038 §"Nested composition").

    Convention for names that are *not* compose labels: an
    uncomposed leaf carries 0 separators; each prior compose adds
    one separator at the outer boundary.  The new outer prefix's
    separator is therefore at depth = ``(seps in inner) + 1``:

    * ``inner = "top_flange"`` (0 seps) → depth 1, sep ``.``,
      result ``"outer.top_flange"``.
    * ``inner = "conn_a.top_flange"`` (1 sep) → depth 2, sep ``/``,
      result ``"outer/conn_a.top_flange"``.
    * ``inner = "frame/conn_a.top_flange"`` (2 seps) → depth 3,
      sep ``.``, result ``"outer.frame/conn_a.top_flange"``.

    Note that compose *labels* (entries in ``fem.composed_from``)
    are a different namespace where the leaf is at depth 1 rather
    than depth 0; use :func:`_join_module_label` for those.

    Returns ``None`` unchanged when ``inner_name`` is ``None``; the
    caller decides whether to short-circuit.
    """
    if inner_name is None:
        return None
    inner = str(inner_name)
    seps = sum(1 for ch in inner if ch in _DEPTH_SEPARATORS)
    depth = seps + 1
    sep = _separator_for_depth(depth)
    return f"{outer_label}{sep}{inner}"


def _rewrite_record(
    rec: Any,
    *,
    offset: int,
    label: str,
) -> Any:
    """Return a copy of ``rec`` with tag fields offset + name fields
    namespace-prefixed.

    Iterates the record's ``tag_rewrite_spec`` class attribute (ADR 0038
    §"Tag-reference rewrite checklist").  A ``None`` spec means the
    record is opt-out (DISCARD / DEFER verdicts) and the caller skips
    it without invoking this helper.

    Nested record lists (e.g. ``NodeToSurfaceRecord.rigid_link_records``)
    are walked recursively via the ``nested_records`` key.

    Name prefixing honours the depth-N separator alternation rule
    (Phase 3E.1 / ADR 0038 §"Nested composition") via
    :func:`_prefix_namespaced_name` — a leaf name uses ``.``; a name
    that already carries one inner separator uses ``/`` at the outer
    boundary; and so on.

    Returns a NEW record instance; ``rec`` is not mutated.
    """
    spec = getattr(rec, "tag_rewrite_spec", None)
    if spec is None:
        raise TypeError(
            f"record kind {type(rec).__name__} has no tag_rewrite_spec; "
            f"cover-set drift — add a ClassVar declaration per "
            f"ADR 0038 §'Tag-reference rewrite checklist'"
        )

    # Build a kwargs dict of the changed fields and pass to dataclasses.replace.
    changes: dict[str, Any] = {}

    for fname in spec.get("tag_fields_scalar", ()):
        current = getattr(rec, fname)
        if current is None:
            continue
        changes[fname] = int(current) + offset

    for fname in spec.get("tag_fields_array", ()):
        current = getattr(rec, fname)
        if current is None:
            continue
        # Preserve container type: list-in -> list-out; ndarray-in ->
        # ndarray-out.  Both shapes occur on the resolved records
        # (NodeGroupRecord.slave_nodes is a list; phantom_nodes is too;
        # NodeToSurfaceRecord.phantom_coords is ndarray — but coords
        # aren't tag-bearing, so they're not in tag_fields_array).
        if isinstance(current, np.ndarray):
            changes[fname] = current.astype(np.int64) + np.int64(offset)
        else:
            changes[fname] = [int(x) + offset for x in current]

    for fname in spec.get("name_fields", ()):
        current = getattr(rec, fname)
        if current is None:
            continue
        # ``pattern`` defaults to ``"default"`` on LoadRecord — still
        # namespaced so loads in different modules carrying the same
        # pattern name don't collide on the host.  Depth-N alternation
        # (Phase 3E.1) preserves the inner separator structure when
        # the source carries nested-compose names.
        changes[fname] = _prefix_namespaced_name(label, current)

    for fname in spec.get("nested_records", ()):
        current = getattr(rec, fname)
        if current is None:
            continue
        changes[fname] = [
            _rewrite_record(child, offset=offset, label=label)
            for child in current
        ]

    return _dc_replace(rec, **changes)


def _rewrite_mass_set(
    source_masses: Any,
    *,
    offset: int,
    label: str,
    rotate: tuple[float, float, float, float] | None = None,
) -> Any:
    """Vectorized offset-rewrite of a columnar :class:`MassSet`.

    ADR 0065 v2 / plan_emit_memory_columnar.md C1–C3 — the columnar fast
    path for the mass leg of ``tag_rewrite_spec``.  ``MassRecord`` only has
    a scalar tag field (``node_id``) and a name field, so the rewrite is a
    single ``node_ids + offset`` array add plus a namespace-prefix on the
    (sparse) named rows — identical results to per-record
    :func:`_rewrite_record`, but without boxing one record per node.
    The mass columns then go through the module rotation
    (:func:`_place_mass_columns`, the frame table :data:`_MASS_FIELDS`).

    Falls back to the generic record path for any non-columnar mass set.
    Raises ``TypeError`` for a ``MassRecord`` field the frame table does
    not classify.
    """
    from apeGmsh._kernel.record_sets import MassSet
    from apeGmsh._kernel.records._masses import MassRecord

    unclassified = (
        {f.name for f in _dc_fields(MassRecord)}
        - set(_MASS_FIELDS["MassRecord"]))
    if unclassified:
        raise TypeError(
            f"compose: MassRecord fields {sorted(unclassified)} are not "
            f"classified in the instance frame table _MASS_FIELDS.")

    node_ids_fn = getattr(source_masses, "node_ids", None)
    mass_arr_fn = getattr(source_masses, "mass_array", None)
    if not (callable(node_ids_fn) and callable(mass_arr_fn)):
        # Generic fallback — record-by-record (small / stub sets).
        recs = [
            _rewrite_record(rec, offset=offset, label=label)
            for rec in source_masses
        ]
        if rotate is not None and recs:
            placed = _place_mass_columns(
                np.array([r.mass for r in recs], dtype=np.float64),
                rotate=rotate, label=label,
                node_ids=np.array([r.node_id - offset for r in recs]),
            )
            recs = [
                _dc_replace(r, mass=tuple(float(v) for v in row))
                for r, row in zip(recs, placed)
            ]
        return MassSet(recs)

    old_ids = np.asarray(node_ids_fn(), dtype=np.int64)
    new_ids = old_ids + np.int64(offset)
    # Mass values are copied verbatim (single copy) — untouched by the
    # tag rewrite, so deck float ``repr`` is preserved bit-for-bit; only
    # an anisotropic row of a rotated instance is rewritten, in place.
    new_mass = _place_mass_columns(
        np.array(mass_arr_fn(), dtype=np.float64, copy=True),
        rotate=rotate, label=label, node_ids=old_ids,
    )
    old_names = getattr(source_masses, "_names", {}) or {}
    new_names: dict[int, str] = {
        int(i): str(_prefix_namespaced_name(label, str(nm)))
        for i, nm in old_names.items()
    }
    return MassSet(node_ids=new_ids, mass=new_mass, names=new_names)


def _concat_mass_sets(host_masses: Any, bundle_mass_set: Any) -> Any:
    """Concatenate host + bundle mass columns into one :class:`MassSet`.

    ADR 0065 v2 / plan_emit_memory_columnar.md C1–C3 — the columnar merge
    that replaces the O(N²) per-record ``with_mass`` append loop.  Host
    rows come first, then bundle rows (byte-identical ordering to the
    previous ``list(host) + [bundle…]`` append order).  Falls back to
    concatenating record lists when either side is non-columnar.
    """
    from apeGmsh._kernel.record_sets import MassSet

    host_ids_fn = getattr(host_masses, "node_ids", None)
    host_mass_fn = getattr(host_masses, "mass_array", None)
    b_ids_fn = getattr(bundle_mass_set, "node_ids", None)
    b_mass_fn = getattr(bundle_mass_set, "mass_array", None)

    if not (callable(host_ids_fn) and callable(host_mass_fn)
            and callable(b_ids_fn) and callable(b_mass_fn)):
        # Record-path fallback (stub sets or a legacy bundle without
        # ``mass_set``): rebuild from records, preserving host-then-bundle
        # order.
        recs = list(host_masses)
        if bundle_mass_set is not None:
            recs.extend(bundle_mass_set)
        return MassSet(recs)

    host_ids = np.asarray(host_ids_fn(), dtype=np.int64)
    host_mass = np.asarray(host_mass_fn(), dtype=np.float64)
    b_ids = np.asarray(b_ids_fn(), dtype=np.int64)
    b_mass = np.asarray(b_mass_fn(), dtype=np.float64)

    node_ids = np.concatenate([host_ids, b_ids])
    mass = np.concatenate([host_mass, b_mass], axis=0)

    # Names are sparse dicts keyed by row index — shift the bundle's keys
    # past the host block.
    host_names = dict(getattr(host_masses, "_names", {}) or {})
    off = len(host_ids)
    for i, nm in (getattr(bundle_mass_set, "_names", {}) or {}).items():
        host_names[off + i] = nm
    return MassSet(node_ids=node_ids, mass=mass, names=host_names)


def _guard_reinforce_cross_part(
    source: Any, ties: Any, *, label: str,
    node_attr: str = "rebar_node", kind: str = "reinforce",
) -> None:
    """Raise :class:`ComposeReinforceCrossPartError` if any embedded tie's
    constrained node + ``host_nodes`` span two different source Parts (ADR
    0067 P5.1) — the offset rewrite would otherwise produce a tie with
    broken conformal topology. No-op when the source has fewer than two
    Parts (no cross-Part possible) or carries no Part map (legacy source).

    Applies to both tie kinds sharing the co-meshed-host assumption:
    ``ReinforceTieRecord`` (default; the constrained node is
    ``rebar_node``) and ``EmbedTieRecord`` (``node_attr="node"``,
    ``kind="embed"`` — ADR 0073 g.embed)."""
    if not ties:
        return
    part_map = getattr(source.nodes, "_part_node_map", None) or {}
    if len(part_map) < 2:
        return
    node_part: dict[int, str] = {}
    for pname, nids in part_map.items():
        for nid in nids:
            node_part[int(nid)] = pname
    for tie in ties:
        anchor = int(getattr(tie, node_attr))
        nodes = [anchor, *(int(h) for h in tie.host_nodes)]
        # A node not in any named Part (e.g. a bare embedded rebar node that
        # was never assigned to a Part) is treated as unconstrained and does
        # NOT count toward the span — the guard fires only on >= 2 distinct
        # *named* Parts. This is deliberate: raising on no-Part nodes would
        # false-positive on legitimate single-Part-with-partial-map sources;
        # the real corruption case (host nodes split across two named Parts)
        # is still caught (adversarial-review C15).
        parts = {node_part[n] for n in nodes if n in node_part}
        if len(parts) > 1:
            raise ComposeReinforceCrossPartError(
                f"compose: {kind} tie at node {anchor} in "
                f"source {label!r} spans Parts {sorted(parts)} — its "
                f"{node_attr} + host_nodes {list(tie.host_nodes)} are not in "
                f"one Part. An embedded tie assumes a co-meshed host; "
                f"keep each tie within one Part, or flatten the source's "
                f"Part structure."
            )


# ── Helper: rewrite the broker dict-shaped PG / label entries ──────


def _rewrite_named_groups(
    groups: dict,
    *,
    offset: int,
    label: str,
    translate: tuple[float, float, float],
    rotate: tuple[float, float, float, float] | None,
) -> dict:
    """Return a copy of a ``{(dim, tag): info_dict}`` mapping with
    the KEY tag, ``node_ids`` / ``element_ids`` / ``connectivity``
    offset, the ``name`` namespaced and the cached ``node_coords``
    placed by the module transform (the same one ``nodes.coords``
    gets).

    The key's ``tag`` is offset into the module's reserved window with
    the same ``offset`` already applied to node / element ids.  Gmsh
    auto-assigns PG / label tags ``1, 2, 3, ...`` in EVERY source, so
    without the key offset every composed module re-uses the host's
    ``(dim, tag)`` pairs and the merge in :func:`_merged_named_groups`
    would collide (historically: silent overwrite — each compose
    destroyed the previous module's groups).  Offsetting the keys the
    same way node / element tags are offset makes bundle keys disjoint
    from the host's (and from every other module's) by construction.

    The ``info_dict`` carries object-dtype arrays under ``node_ids`` /
    ``element_ids`` (cast by :class:`NamedGroupSet.__init__`); we work
    in int64 space for the math and let the consumer recoerce.
    """
    out: dict = {}
    for key, info in groups.items():
        d, t = key
        key = (int(d), int(t) + int(offset))
        new_info: dict = {}
        for k, v in info.items():
            if k == "name":
                # Phase 3E.1: depth-N alternation when ``v`` carries
                # inner separators from earlier composes; depth-1 ``.``
                # for leaf names (the common case).
                new_info[k] = _prefix_namespaced_name(label, v)
            elif k in ("node_ids", "element_ids", "connectivity"):
                if v is None:
                    new_info[k] = v
                else:
                    arr = np.asarray(v, dtype=np.int64)
                    if arr.size == 0:
                        new_info[k] = arr
                    else:
                        new_info[k] = arr + np.int64(offset)
            elif k == "node_coords":
                new_info[k] = _place_cached_coords(v, translate, rotate)
            else:
                # Forward unknown keys (e.g. nested per-type 'groups')
                # untouched — 3B.2b will handle the rewrite if needed.
                new_info[k] = v
        out[key] = new_info
    return out


# ── Helper: rewrite the parts maps ─────────────────────────────────


def _rewrite_part_map(
    part_map: dict,
    *,
    offset: int,
    label: str,
) -> dict:
    """Return a copy of ``{part_label: set[int]}`` with each set's int
    members offset and each part_label namespace-prefixed.

    Phase 3E.1: when a part_label already carries inner separators
    from a nested-compose source, the outer prefix uses the next-
    depth separator per :func:`_prefix_namespaced_name`.
    """
    out: dict = {}
    for plabel, members in part_map.items():
        new_label = _prefix_namespaced_name(label, plabel)
        if new_label is None:  # plabel was None (defensive)
            continue
        out[new_label] = {int(x) + offset for x in members}
    return out


# ── Helper: rewrite the mesh-selection store ───────────────────────


def _place_cached_coords(
    v: Any,
    translate: tuple[float, float, float],
    rotate: tuple[float, float, float, float] | None,
) -> Any:
    """Place a group's cached ``(N, 3)`` ``node_coords`` like the node table."""
    return _apply_geometric_transform(
        np.asarray(v, dtype=np.float64).reshape(-1, 3),
        translate=translate, rotate=rotate,
    )


def _rewrite_mesh_selection(
    store: Any,
    *,
    offset: int,
    label: str,
    translate: tuple[float, float, float],
    rotate: tuple[float, float, float, float] | None,
) -> Any:
    """Return a fresh ``MeshSelectionStore`` with the KEY tags and the
    member tag arrays offset, the selection names namespaced and the
    cached ``node_coords`` placed by the module transform.

    The key offset mirrors :func:`_rewrite_named_groups` — selection
    sets re-use small per-source tags, so without it a second composed
    module's selections would collide with (and historically silently
    overwrite) the first module's in :func:`_merged_mesh_selection`.

    Returns ``None`` when ``store`` is ``None`` (mirrors the input
    nullable signal).
    """
    if store is None:
        return None
    from .MeshSelectionSet import MeshSelectionStore

    sets: dict = {}
    for (dim, tag), info in store._sets.items() if hasattr(store, "_sets") \
            else {}.items():
        new_info: dict = {}
        for k, v in info.items():
            if k == "name":
                # Phase 3E.1 depth-N alternation.
                new_info[k] = _prefix_namespaced_name(label, v)
            elif k in ("node_ids", "element_ids", "connectivity"):
                if v is None:
                    new_info[k] = v
                else:
                    arr = np.asarray(v, dtype=np.int64)
                    if arr.size == 0:
                        new_info[k] = arr
                    else:
                        new_info[k] = arr + np.int64(offset)
            elif k == "node_coords":
                new_info[k] = _place_cached_coords(v, translate, rotate)
            else:
                new_info[k] = v
        sets[(int(dim), int(tag) + int(offset))] = new_info
    if not sets:
        return None
    return MeshSelectionStore(sets)


# ── Top-level rewrite entry point ──────────────────────────────────


def _rewrite_source_for_compose(
    source_path: "str | Path",
    *,
    label: str,
    translate: tuple[float, float, float],
    rotate: tuple[float, float, float, float] | None,
    partition_rank: int | None,
    properties: dict,
    base: int,
    size: int,
    source_span: int,
    source_min_tag: int,
    max_compose_depth: int = DEFAULT_MAX_COMPOSE_DEPTH,
) -> _RewrittenBundle:
    """Read the source H5, rewrite all IMPORT records, return a bundle.

    Pipeline (ADR 0038 §"Tag-offset scheme" + §"Tag-reference rewrite
    checklist" + §"Namespace rule"):

    1. ``read_fem_h5(source_path)`` → source :class:`FEMData`.
    2. Compute offset = ``base - source_min_tag``.
    3. For each registered record kind, apply ``tag_rewrite_spec``:

       * DISCARD verdict (``tag_rewrite_spec = None``):
         drop silently — PartitionRecord, ComposeRecord (deferred to
         3E.1's nested-provenance graft).
       * IMPORT verdict: offset every tag-bearing field; prefix every
         name-bearing field with ``"{label}."``.

    4. Apply geometric transform to node coordinates.
    5. Drop FILTER kinds silently — 3B.2b owns the
       :class:`ComposeFilterWarning` emission.

    The bundle is **read-only output**.  NEVER touches the host
    FEMData; NEVER calls into :class:`Compose` facade state; NEVER
    fires the verifier (3B.2c).
    """
    from ._femdata_h5_io import read_fem_h5
    from ._element_types import ElementGroup
    from .._kernel.records._partitions import PartitionRecord  # noqa: F401

    offset = base - source_min_tag
    source = read_fem_h5(str(source_path))

    # ── Nested composition (Phase 3E.1 / ADR 0038 §"Nested composition")
    #
    # 1. Compute source depth from the source's own ``composed_from``
    #    chain.  Fail-loud BEFORE any rewrite work runs if composing
    #    this source would push past ``max_compose_depth``.
    # 2. Compute the result depth + the depth-N separator used to glue
    #    the outer label onto inner (grafted) labels.
    # 3. Build the grafted ``ComposeRecord`` tuple — each source record
    #    gets its ``label`` re-prefixed with ``{outer_label}{sep}``.
    source_composed_from = tuple(source.composed_from) if (
        source.composed_from
    ) else ()
    source_depth = _compose_depth_of_records(source_composed_from)
    if source_depth >= max_compose_depth:
        raise ComposeDepthExceededError(
            f"compose(label={label!r}, source={str(source_path)!r}) would "
            f"exceed the maximum compose depth ({max_compose_depth}): "
            f"source's own compose depth is {source_depth} (max label depth in "
            f"source.composed_from), and composing it would create a "
            f"depth-{source_depth + 1} entry on the host. Flatten the "
            f"source by re-baking it, or save an intermediate archive of "
            f"fewer levels and instance that, before composing."
        )
    result_depth = source_depth + 1

    # Re-prefix the source's existing composed_from records.
    from .._kernel.records._compose import ComposeRecord as _ComposeRecord
    grafted_records = tuple(
        _ComposeRecord(
            label=_join_module_label(label, rec.label, result_depth=(
                _label_depth(rec.label) + 1
            )),
            source_path=rec.source_path,
            source_fem_hash=rec.source_fem_hash,
            source_neutral_schema_version=rec.source_neutral_schema_version,
            translate=rec.translate,
            rotate=rec.rotate,
            partition_rank=rec.partition_rank,
            composed_at=rec.composed_at,
            properties=dict(rec.properties) if rec.properties else {},
        )
        for rec in source_composed_from
    )

    # 1. Nodes — offset ids, apply geometric transform to coords.
    src_node_ids = np.asarray(source.nodes.ids, dtype=np.int64)
    src_node_coords = np.asarray(source.nodes.coords, dtype=np.float64)
    new_node_ids = src_node_ids + np.int64(offset)
    new_node_coords = _apply_geometric_transform(
        src_node_coords, translate=translate, rotate=rotate,
    )
    src_node_ndf = getattr(source.nodes, "_ndf", None)
    new_node_ndf = (
        np.asarray(src_node_ndf, dtype=np.int8)
        if src_node_ndf is not None
        else None
    )
    src_node_prov = getattr(source.nodes, "_provenance", None)
    new_node_provenance = (
        np.asarray(src_node_prov, dtype=np.int8)
        if src_node_prov is not None
        else None
    )

    # 2. Elements — offset ids + connectivity per type.
    new_element_groups: dict = {}
    for type_code, group in source.elements._groups.items():
        old_ids = np.asarray(group.ids, dtype=np.int64)
        old_conn = np.asarray(group.connectivity, dtype=np.int64)
        new_ids = old_ids + np.int64(offset)
        new_conn = old_conn + np.int64(offset)
        new_element_groups[type_code] = ElementGroup(
            element_type=group.element_type,
            ids=new_ids,
            connectivity=new_conn,
        )
    src_entity = source.elements.entity
    new_element_entity = (
        None if src_entity is None
        else {code: np.array(arr, dtype=np.int32)
              for code, arr in src_entity.items()}
    )

    # 3. Physical groups + labels — rewrite the dict-shaped name maps
    #    on both node-side and element-side composites.
    new_node_physical = _rewrite_named_groups(
        source.nodes.physical._groups, offset=offset, label=label,
        translate=translate, rotate=rotate,
    )
    new_elem_physical = _rewrite_named_groups(
        source.elements.physical._groups, offset=offset, label=label,
        translate=translate, rotate=rotate,
    )
    new_node_labels = _rewrite_named_groups(
        source.nodes.labels._groups, offset=offset, label=label,
        translate=translate, rotate=rotate,
    )
    new_elem_labels = _rewrite_named_groups(
        source.elements.labels._groups, offset=offset, label=label,
        translate=translate, rotate=rotate,
    )

    # 4. Mesh selections (optional).
    new_mesh_selection = _rewrite_mesh_selection(
        source.mesh_selection, offset=offset, label=label,
        translate=translate, rotate=rotate,
    )

    # 5. Parts maps — namespace the part_label keys + offset members.
    new_part_node_map = _rewrite_part_map(
        getattr(source.nodes, "_part_node_map", {}) or {},
        offset=offset, label=label,
    )
    new_part_elem_map = _rewrite_part_map(
        getattr(source.elements, "_part_elem_map", {}) or {},
        offset=offset, label=label,
    )

    # 6. Constraint / load / mass / SP records — apply tag_rewrite_spec.
    #    Every constraint record also carries its points and directions
    #    through the module transform (_place_record_geometry).
    new_node_constraints = tuple(
        _place_record_geometry(
            _rewrite_record(rec, offset=offset, label=label),
            translate=translate, rotate=rotate,
        )
        for rec in source.nodes.constraints
    )
    new_elem_constraints = tuple(
        _place_record_geometry(
            _rewrite_record(rec, offset=offset, label=label),
            translate=translate, rotate=rotate,
        )
        for rec in source.elements.constraints
    )
    new_nodal_loads = tuple(
        _place_load_record(
            _rewrite_record(rec, offset=offset, label=label), rotate=rotate,
        )
        for rec in source.nodes.loads
    )
    new_element_loads = tuple(
        _place_load_record(
            _rewrite_record(rec, offset=offset, label=label), rotate=rotate,
        )
        for rec in source.elements.loads
    )
    new_sp_records = tuple(
        _place_load_record(
            _rewrite_record(rec, offset=offset, label=label), rotate=rotate,
        )
        for rec in source.nodes.sp
    )
    # Masses: vectorized columnar offset-rewrite (ADR 0065 v2 /
    # plan_emit_memory_columnar.md C1–C3). ``new_mass_set`` carries the
    # remapped columns and is the ONLY mass channel on the bundle — no
    # record-tuple view is materialised (review hardening: the eager
    # ``tuple(new_mass_set)`` boxed every node's record on the compose
    # hot path and had no consumer). The mass tensors turn with the
    # instance, or the rewrite refuses before anything merges.
    new_mass_set = _rewrite_mass_set(
        source.nodes.masses, offset=offset, label=label, rotate=rotate,
    )
    # Embedded-reinforcement ties (ADR 0067 P5.1): guard cross-Part ties
    # (broken conformal topology) BEFORE rewriting, then offset-rewrite
    # rebar_node + host_nodes and namespace-prefix the name + bond.
    source_ties = getattr(source.elements, "reinforce_ties", None) or ()
    _guard_reinforce_cross_part(source, source_ties, label=label)
    new_reinforce_ties = tuple(
        _place_record_geometry(
            _rewrite_record(rec, offset=offset, label=label),
            translate=translate, rotate=rotate,
        )
        for rec in source_ties
    )
    # Node-to-host embedment ties (ADR 0073 g.embed): same cross-Part
    # guard (an embed's node + host_nodes share the co-meshed-host
    # assumption), then offset-rewrite node + host_nodes and
    # namespace-prefix the name.
    source_embed_ties = getattr(source.elements, "embed_ties", None) or ()
    _guard_reinforce_cross_part(
        source, source_embed_ties, label=label,
        node_attr="node", kind="embed",
    )
    new_embed_ties = tuple(
        _place_record_geometry(
            _rewrite_record(rec, offset=offset, label=label),
            translate=translate, rotate=rotate,
        )
        for rec in source_embed_ties
    )
    # Fork contacts (ADR 0073): offset-rewrite the node-tag fields
    # (master_faces / slave_nodes / slave_faces), then carry each
    # record's own geometry (outward / normal direction vectors, plane
    # point) through the module transform — the node coords moved, so
    # the contact geometry must move with them.
    new_contacts = tuple(
        _place_record_geometry(
            _rewrite_record(rec, offset=offset, label=label),
            translate=translate, rotate=rotate,
        )
        for rec in (getattr(source.elements, "contacts", None) or ())
    )
    new_contact_planes = tuple(
        _place_record_geometry(
            _rewrite_record(rec, offset=offset, label=label),
            translate=translate, rotate=rotate,
        )
        for rec in (getattr(source.elements, "contact_planes", None) or ())
    )
    # Oriented coincident-pair zeroLength interfaces (ADR 0093 S6): the
    # same two-step as the contacts above — offset-rewrite the tag
    # fields (master_node / slave_node / phantom_node / backing_element,
    # plus the nested phantom-bridge equalDOF, all on the module's one
    # reservation offset), then carry the record's own geometry through
    # the module transform (INV-2: both orient direction vectors rotate,
    # phantom_coords rotates AND translates).
    new_interfaces = tuple(
        _place_record_geometry(
            _rewrite_record(rec, offset=offset, label=label),
            translate=translate, rotate=rotate,
        )
        for rec in (getattr(source.elements, "interfaces", None) or ())
    )
    # Auto-emitted rebar elements (ADR 0117 D4, AS2a): offset the bar
    # cells, prefix the bar PG as every PG is, and prefix the material as
    # a bridge name (``{label}.{name}``, the rehydrator's rule), so the
    # bar binds to the instance's own rehydrated material.
    new_rebar_elements = tuple(
        _dc_replace(
            rec,
            pg=_prefix_namespaced_name(label, rec.pg),
            material=f"{label}.{rec.material}",
            connectivity=tuple(
                (int(i) + offset, int(j) + offset) for i, j in rec.connectivity),
        )
        for rec in source.elements.rebar_elements
    )
    # Streams the source carries that this rewrite does NOT place on the
    # bundle (none today).  Warn once per non-empty one so a drop is
    # never silent (B2-2 / D9).
    _warn_dropped_streams(source, label=label)
    # The module's building registration never travels: the host's does
    # (ADR 0143 Amendment 1).  Warn once for this module if it had one.
    _warn_dropped_building(source, label=label)

    # 7. Joined module_label arrays (Phase 3E.1).  The source's
    #    per-row ``_module_label`` arrays carry inner labels from
    #    earlier composes; we re-prefix each non-empty inner with
    #    ``{label}{sep_for_inner_depth}{inner}``.  Empty source rows
    #    (source's own host content) become a plain ``{label}``
    #    stamp.  When the source is uncomposed (depth 0), the
    #    bundle leaves these as ``None`` so the merge engine takes
    #    its simple stamp-every-row-with-bundle.label path.
    node_module_label_joined: "np.ndarray | None" = None
    element_module_label_joined: "dict[int, np.ndarray] | None" = None
    if source_depth > 0:
        src_node_ml = getattr(source.nodes, "_module_label", None)
        if src_node_ml is not None:
            node_module_label_joined = _rewrite_module_labels(
                src_node_ml, outer_label=label,
            )
        # else: the source carries no nested module_label dataset on
        # nodes — falls through to the merge engine's default stamp.
        src_elem_ml = getattr(source.elements, "_module_label", None)
        if src_elem_ml:
            element_module_label_joined = {
                code: _rewrite_module_labels(arr, outer_label=label)
                for code, arr in src_elem_ml.items()
            }

    # ── DISCARD / DEFER kinds (silently dropped per ADR 0038 §"Merge
    # semantics"; 3B.2b will emit warnings for FILTER kinds): the
    # module's own PartitionSet (line 168) and nested-compose
    # ComposeRecord (line 211, now handled by 3E.1's provenance graft
    # via ``grafted_records`` above).  ``read_fem_h5`` already
    # populates these on the source FEMData; the PartitionSet is
    # deliberately not carried through the bundle.  FILTER kinds
    # (stages, time-series, load-patterns, recorders, analysis
    # settings, /results/) are not part of the neutral zone
    # ``read_fem_h5`` parses — they live in the OpenSees zone and
    # never enter the bundle in 3B.2a.

    composed_at = datetime.now(tz=timezone.utc).isoformat()

    return _RewrittenBundle(
        label=label,
        source_path=str(source_path),
        source_fem_hash=str(source.snapshot_id),
        source_neutral_schema_version=_read_neutral_schema_str(source_path),
        translate=translate,
        rotate=rotate,
        partition_rank=partition_rank,
        properties=dict(properties or {}),
        composed_at=composed_at,
        base=base,
        size=size,
        source_span=source_span,
        source_min_tag=source_min_tag,
        node_ids=new_node_ids,
        node_coords=new_node_coords,
        node_ndf=new_node_ndf,
        node_provenance=new_node_provenance,
        element_groups=new_element_groups,
        element_entity=new_element_entity,
        node_physical=new_node_physical,
        elem_physical=new_elem_physical,
        node_labels=new_node_labels,
        elem_labels=new_elem_labels,
        mesh_selection=new_mesh_selection,
        part_node_map=new_part_node_map,
        part_elem_map=new_part_elem_map,
        node_constraints=new_node_constraints,
        elem_constraints=new_elem_constraints,
        nodal_loads=new_nodal_loads,
        element_loads=new_element_loads,
        sp_records=new_sp_records,
        mass_set=new_mass_set,
        grafted_compose_records=grafted_records,
        node_module_label_joined=node_module_label_joined,
        element_module_label_joined=element_module_label_joined,
        reinforce_ties=new_reinforce_ties,
        embed_ties=new_embed_ties,
        contacts=new_contacts,
        contact_planes=new_contact_planes,
        interfaces=new_interfaces,
        rebar_elements=new_rebar_elements,
        source_units=getattr(source, "units", None),
    )


def _rewrite_module_labels(
    src_labels: np.ndarray,
    *,
    outer_label: str,
) -> np.ndarray:
    """Re-prefix an array of inner module labels with ``outer_label``.

    Phase 3E.1 / ADR 0038 §"Nested composition".  For each row:

    * Empty inner → ``outer_label`` (the source's host content becomes
      the new module-leaf).
    * Non-empty inner → ``{outer_label}{sep}{inner}`` where ``sep`` is
      the depth-N separator for the joined label's depth (``_label_depth
      (inner) + 1``).

    Returns a fresh ``object``-dtype ndarray; the input is not mutated.
    """
    out: list[str] = []
    for raw in src_labels:
        if isinstance(raw, (bytes, bytearray)):
            inner = raw.decode("utf-8", errors="replace")
        else:
            inner = str(raw) if raw is not None else ""
        if not inner:
            out.append(outer_label)
        else:
            depth = _label_depth(inner) + 1
            sep = _separator_for_depth(depth)
            out.append(f"{outer_label}{sep}{inner}")
    return np.array(out, dtype=object)


def _read_neutral_schema_str(source_path: "str | Path") -> str:
    """Best-effort: read ``/meta/@neutral_schema_version`` as a string.

    Used by :func:`_rewrite_source_for_compose` to populate the
    bundle's ``source_neutral_schema_version`` for the future
    :class:`ComposeRecord`.  Empty string when absent (very old files).
    """
    import h5py

    with h5py.File(str(source_path), "r") as f:
        if "meta" not in f:
            return ""
        attrs = f["meta"].attrs
        raw = attrs.get("neutral_schema_version", "")
        if isinstance(raw, (bytes, bytearray)):
            return raw.decode("utf-8", errors="replace")
        return str(raw)


# ---------------------------------------------------------------------------
# ComposedModule — live handle to one composed source module
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ComposedModule:
    """Live handle to one composed source module in the host session.

    Wraps a :class:`ComposeRecord` provenance entry plus an optional
    back-reference to the host :class:`FEMData` so the handle can later
    introspect the broker (PG inventory, label inventory, record counts
    contributed by this module).

    Phase 3B.1 ships the handle's identity surface (``label`` /
    ``source_path`` / ``translate`` / ``rotate`` / ``partition_rank``);
    the introspection methods (:meth:`pgs`, :meth:`labels`,
    :meth:`record_counts`) are stubbed pending the Phase 3B.2 merge
    engine that populates the ``module_label`` parallel datasets they
    walk.
    """

    record: "ComposeRecord"
    _fem: "FEMData | None" = field(default=None, repr=False, compare=False)

    # ── Identity passthroughs ───────────────────────────────────

    @property
    def label(self) -> str:
        """Namespace label assigned at compose time."""
        return self.record.label

    @property
    def source_path(self) -> str:
        """Path of the source ``model.h5`` that contributed this module."""
        return self.record.source_path

    @property
    def translate(self) -> tuple[float, float, float]:
        """XYZ translation applied at compose time."""
        return self.record.translate

    @property
    def rotate(self) -> tuple[float, float, float, float] | None:
        """Optional axis-angle rotation applied at compose time."""
        return self.record.rotate

    @property
    def partition_rank(self) -> int | None:
        """Layer-2 partition-rank hint per ADR 0038 §"Rank model"."""
        return self.record.partition_rank

    # ── Introspection (stubbed until Phase 3B.2) ────────────────

    def pgs(self) -> tuple[str, ...]:
        """PG names contributed by this module.

        Lands in Phase 3B.2 — needs the ``module_label`` parallel
        dataset populated by the merge engine.
        """
        raise NotImplementedError(
            "ComposedModule.pgs() needs the module_label parallel "
            "dataset populated by the merge engine; lands in Phase 3B.2."
        )

    def labels(self) -> tuple[str, ...]:
        """Label names contributed by this module.

        Lands in Phase 3B.2 — needs the ``module_label`` parallel
        dataset populated by the merge engine.
        """
        raise NotImplementedError(
            "ComposedModule.labels() needs the module_label parallel "
            "dataset populated by the merge engine; lands in Phase 3B.2."
        )

    def record_counts(self) -> dict[str, int]:
        """Per-record-kind counts contributed by this module.

        Lands in Phase 3B.2 — needs the ``module_label`` parallel
        dataset populated by the merge engine.
        """
        raise NotImplementedError(
            "ComposedModule.record_counts() needs the module_label "
            "parallel dataset populated by the merge engine; lands in "
            "Phase 3B.2."
        )


# ---------------------------------------------------------------------------
# Compose — session-level facade
# ---------------------------------------------------------------------------


class Compose:
    """Session-level compose readers per ADR 0038.

    Single per-session instance behind :meth:`apeGmsh.compose_inspect`,
    :meth:`apeGmsh.compose_list` and :meth:`apeGmsh.compose_tree`. It also
    holds the label / rank validators and the
    :data:`RESERVATION_GRANULARITY` knob the engine
    (:func:`_compose_module`) uses. The ``compose`` writer was removed in
    AS5-c (ADR 0117 D7).
    """

    #: Reservation granularity for per-module tag windows per ADR 0038
    #: §"Tag-offset scheme — per-module auto-sizing".  Each compose call
    #: rounds the source's tag-span up to a multiple of this value when
    #: computing the host-side reservation.  Power-of-10 keeps the log
    #: messages human-readable; Phase 3B.2 uses it inside the merge
    #: engine.
    RESERVATION_GRANULARITY: int = 1_000_000

    def __init__(self, session: "apeGmsh") -> None:
        self._session = session

    # ── Public API ────────────────────────────────────────────────

    def compose_inspect(self, path: "str | Path") -> dict:
        """Read a module's H5 header without composing it.

        Returns a metadata-only summary — does NOT parse bulk record
        bodies.  ADR 0038 §"Companion helpers (v1)" line 121.

        Keys
        ----
        ``fem_hash`` : str
            ``snapshot_id`` from ``/meta``; empty string when absent.
        ``neutral_schema_version`` : str
            ``neutral_schema_version`` from ``/meta``; empty string
            when absent (e.g. very old files).
        ``tag_span_max`` : int
            ``tag_span_max`` from ``/meta``; ``0`` for pre-2.9.0 files
            that lacked the attribute.
        ``pg_inventory`` : tuple[str, ...]
            Sorted physical-group names.
        ``label_inventory`` : tuple[str, ...]
            Sorted label names.
        ``record_counts`` : dict[str, int]
            Counts for the major record kinds present on disk.
        ``filtered`` : dict[str, int]
            The filtered-audit (ADR 0055 Phase 3 / ADR 0038 §195-196):
            warn-kind analysis content this source carries that
            ``g.compose`` would DROP with a
            :class:`ComposeFilterWarning` — ``{"stages": n,
            "time_series": n, "patterns": n}``, present-and-non-zero
            kinds only.  Empty dict when the source carries no
            droppable analysis content (or no ``/opensees/`` zone at
            all).  Mirrors the compose-time warning probe exactly, so
            a module can be audited BEFORE composing it.
        ``composed_from`` : tuple[ComposeRecord, ...]
            ``ComposeRecord`` entries from ``/composed_from/`` (empty
            for uncomposed sources).
        ``compose_tree`` : tuple[ComposeTreeNode, ...]
            Derived tree-view of the source's nested compose hierarchy,
            reconstructed from the flat ``composed_from`` list via the
            separator-alternation rule (depth-1 ``.``, depth-2 ``/``,
            ...). Empty tuple for uncomposed sources. Useful for
            previewing what ``g.compose_tree()`` would yield AFTER
            composing this source. Identical to
            :meth:`compose_tree` semantics — same builder, same
            ``ComposeTreeNode`` dataclass.
        ``properties`` : dict
            File-level properties slot.  ADR 0038 stores ``properties``
            per-module under each ``/composed_from/{label}/properties/``
            sub-group; the inspect-level entry is reserved for a future
            file-wide annotation surface and is ``{}`` today.
        """
        import h5py  # local import — keeps mesh package import-time light

        p = Path(path)
        with h5py.File(str(p), "r") as f:
            meta_attrs: dict[str, Any] = {}
            if "meta" in f:
                meta_attrs = dict(f["meta"].attrs)

            fem_hash = str(meta_attrs.get("snapshot_id", ""))
            neutral_schema_version = str(
                meta_attrs.get("neutral_schema_version", "")
            )
            tag_span_max = int(meta_attrs.get("tag_span_max", 0))

            pg_inventory = _read_named_group_inventory(f, "physical_groups")
            label_inventory = _read_named_group_inventory(f, "labels")
            record_counts = _read_record_counts(f)

            # ADR 0055 Phase 3 / ADR 0038 §195-196: the filtered-audit —
            # which warn-kind analysis content this source carries that
            # compose would DROP (FILTER verdict).  Same counting the
            # compose-time warning probe uses, surfaced read-only so a
            # user can audit a module BEFORE composing it.
            filtered = _filter_kind_counts(f)

            # ``_read_composed_from`` is the canonical reader for
            # ``/composed_from/`` and tolerates absence by returning ().
            from ._femdata_h5_io import _read_composed_from
            composed_from = _read_composed_from(
                f["composed_from"] if "composed_from" in f else None
            )

        # Derived tree view of the source's compose hierarchy —
        # uses the same _build_compose_tree helper as g.compose_tree()
        # so users can preview the nested shape WITHOUT first composing.
        # Returns () for uncomposed sources (composed_from is empty).
        compose_tree = _build_compose_tree(composed_from)

        return {
            "fem_hash": fem_hash,
            "neutral_schema_version": neutral_schema_version,
            "tag_span_max": tag_span_max,
            "pg_inventory": pg_inventory,
            "label_inventory": label_inventory,
            "record_counts": record_counts,
            "filtered": filtered,
            "composed_from": composed_from,
            "compose_tree": compose_tree,
            "properties": {},
        }

    def compose_tree(self) -> "tuple[ComposeTreeNode, ...]":
        """Derived tree view of the host's nested-compose hierarchy.

        Reconstructs the nested-compose tree from the host's flat
        ``fem.composed_from`` chain.  Returns a tuple of root
        :class:`ComposeTreeNode` instances — each carrying its
        :class:`ComposeRecord` plus any direct children parsed from
        the joined labels via the separator-alternation rule
        (depth-1 ``.``, depth-2 ``/``, depth-3 ``.``, ...).

        Empty tuple for an uncomposed FEMData or a session that has
        not yet extracted a FEMData snapshot.

        See :meth:`FEMData.compose_tree` — the canonical primitive
        this session shim delegates to.  Companion to
        :meth:`compose_list` (flat-view) and :meth:`compose_inspect`
        (single-source-H5 view).

        Notes
        -----
        Storage stays flat per PR #369; the tree is a derived view,
        not a separate on-disk representation.  Joined labels parse
        unambiguously because :class:`ComposeLabelError` forbids
        ``.`` and ``/`` in user-supplied ``label=``, so every
        separator in a joined label sits at a known depth.
        """
        fem = self._current_fem()
        if fem is None:
            return ()
        return fem.compose_tree()

    def compose_list(self) -> tuple[ComposedModule, ...]:
        """Composed modules currently on the host session.

        Returns modules in compose-call order (the
        :class:`ComposeSet`'s ascending-label order, which matches the
        compose-order-independent canonicalisation of ADR 0038
        §"Lineage chain extension").  Empty tuple when no modules are
        composed or no FEM has been extracted yet.
        """
        fem = self._current_fem()
        if fem is None:
            return ()

        composed_from = getattr(fem, "composed_from", None)
        if not composed_from:
            return ()

        return tuple(
            ComposedModule(record=rec, _fem=fem) for rec in composed_from
        )

    # ── Defensive accessors ───────────────────────────────────────

    def _current_fem(self) -> "FEMData | None":
        """Best-effort fetch of the host session's current ``FEMData``.

        Returns ``None`` when no FEM has been extracted yet (e.g. the
        session was constructed but never ``begin()``-ed, or
        ``get_fem_data()`` would raise because gmsh has no mesh).
        Used by :meth:`compose_list` to gracefully degrade.

        Chain-phase sessions (built via :meth:`apeGmsh.from_h5`) carry
        ``_fem`` directly with no gmsh state behind them; fall back to
        that cached snapshot when ``mesh.queries`` is unavailable.
        """
        # Chain-phase short-circuit: prefer the cached chain head.
        cached = getattr(self._session, "_fem", None)
        if cached is not None and getattr(
            self._session, "_fem_from_h5", False,
        ):
            return cached
        try:
            return self._session.mesh.queries.get_fem_data()
        except Exception:
            # Intentionally swallow — compose_list is read-only and
            # must not blow up when called pre-mesh.  Real errors
            # surface elsewhere.
            return cached  # may still be None — caller handles it

    # ── Validators ────────────────────────────────────────────────

    @staticmethod
    def _validate_label(label: str) -> None:
        """Enforce ADR 0038 §"g.compose() signature" line 94 label rules.

        Required: non-empty string, no ``.`` (namespace separator), no
        ``/`` (depth-boundary separator), no whitespace, no leading or
        trailing ``_`` (reserved-prefix convention).
        """
        if not isinstance(label, str):
            raise ComposeLabelError(
                f"compose label must be a string, got {type(label).__name__}"
            )
        if not label:
            raise ComposeLabelError(
                "compose label must be non-empty per ADR 0038 "
                "§'g.compose() signature'."
            )
        if "." in label:
            raise ComposeLabelError(
                f"compose label {label!r} contains '.' (the namespace "
                "separator); ADR 0038 §'Namespace rule' reserves it."
            )
        if "/" in label:
            raise ComposeLabelError(
                f"compose label {label!r} contains '/' (the "
                "depth-boundary separator); ADR 0038 §'Namespace rule' "
                "reserves it."
            )
        if any(ch.isspace() for ch in label):
            raise ComposeLabelError(
                f"compose label {label!r} contains whitespace."
            )
        if label.startswith("_") or label.endswith("_"):
            raise ComposeLabelError(
                f"compose label {label!r} cannot start or end with '_'."
            )

    @staticmethod
    def _validate_partition_rank(partition_rank: int | None) -> None:
        """Enforce ADR 0038 §"Layer 2" line 420: ``K >= 0``.

        Phase 3B.1 surfaces a plain :class:`ValueError` because the
        constraint is a simple integer-range check; no compose-specific
        semantic context applies.  Callers catching :class:`ValueError`
        (which :class:`ComposeError` subclasses share) still see it.
        """
        if partition_rank is None:
            return
        if not isinstance(partition_rank, int) or isinstance(
            partition_rank, bool
        ):
            raise ValueError(
                f"compose(partition_rank=...) must be an int or None, "
                f"got {type(partition_rank).__name__}"
            )
        if partition_rank < 0:
            raise ValueError(
                f"compose(partition_rank={partition_rank}) must be "
                ">= 0 per ADR 0038 §'Rank model — Layer 2'."
            )


# ---------------------------------------------------------------------------
# Helpers used by compose_inspect
# ---------------------------------------------------------------------------


def _read_named_group_inventory(f: Any, group_name: str) -> tuple[str, ...]:
    """Return sorted names of a named-index group (PG / labels) or ().

    Neutral schema 2.10.0 (B2): the writer splits node-side and
    element-side entries into ``{group_name}/node_side/`` +
    ``{group_name}/element_side/`` sub-trees.  This helper walks both
    and returns the deduplicated union of names — compose-inspect's
    intent ("what named groups does this archive declare?") is
    side-agnostic.
    """
    if group_name not in f:
        return ()
    parent = f[group_name]
    names: set[str] = set()
    for side in ("node_side", "element_side"):
        if side not in parent:
            continue
        side_grp = parent[side]
        if not hasattr(side_grp, "keys"):
            continue
        for key in side_grp.keys():
            sub = side_grp[key]
            if not hasattr(sub, "attrs"):
                continue
            name_attr = sub.attrs.get("name", key)
            names.add(
                name_attr.decode("utf-8")
                if isinstance(name_attr, (bytes, bytearray))
                else str(name_attr)
            )
    return tuple(sorted(names))


def _read_record_counts(f: Any) -> dict[str, int]:
    """Count rows in the major record kinds present on the file.

    Probes optional groups with ``in`` per the h5py optional-child
    ``.get()`` hazard (project_h5py_optional_child_get_hazard).
    """
    counts: dict[str, int] = {}

    if "nodes" in f and "ids" in f["nodes"]:
        counts["nodes"] = int(f["nodes/ids"].shape[0])
    else:
        counts["nodes"] = 0

    elements_total = 0
    if "elements" in f:
        for type_name in f["elements"].keys():
            sub = f["elements"][type_name]
            if hasattr(sub, "keys") and "ids" in sub:
                elements_total += int(sub["ids"].shape[0])
    counts["elements"] = elements_total

    for kind, dataset in (
        ("constraints", "constraints"),
        ("loads", "loads"),
        ("masses", "masses"),
    ):
        total = 0
        if dataset in f:
            node = f[dataset]
            if hasattr(node, "shape"):
                # Top-level dataset (e.g. /masses, /loads).
                total = int(node.shape[0])
            elif hasattr(node, "keys"):
                # Sub-grouped (e.g. /constraints/{kind} datasets).
                for child in node.keys():
                    sub = node[child]
                    if hasattr(sub, "shape"):
                        total += int(sub.shape[0])
        counts[kind] = total

    return counts


# ---------------------------------------------------------------------------
# Reservation helpers used by the compose merge engine
# ---------------------------------------------------------------------------


def _host_max_tag(fem: "FEMData") -> int:
    """Return the max tag across the host's nodes + elements.

    Mirrors :func:`_compute_tag_span_max` in
    :mod:`apeGmsh.mesh._femdata_h5_io` but returns only the upper
    bound — that's what the reservation formula needs to compute the
    base for the first compose call.  Empty broker → 0.
    """
    maxs: list[int] = []
    node_ids = np.asarray(fem.nodes.ids, dtype=np.int64)
    if node_ids.size > 0:
        maxs.append(int(node_ids.max()))
    for group in fem.elements:
        ids = np.asarray(group.ids, dtype=np.int64)
        if ids.size > 0:
            maxs.append(int(ids.max()))
    return max(maxs) if maxs else 0


# ---------------------------------------------------------------------------
# Merge engine (Phase 3B.2c / ADR 0038)
# ---------------------------------------------------------------------------


def _compose_module(
    fem: "FEMData",
    source: "str | Path",
    *,
    label: str,
    translate: tuple[float, float, float],
    rotate: tuple[float, float, float, float] | None,
    partition_rank: int | None,
) -> "FEMData":
    """Return a new :class:`FEMData`: ``fem`` plus the module at ``source``.

    The engine entry ``Assembly.bridge`` merges each instance through
    (ADR 0117; the public ``g.compose`` / ``FEMData.compose`` were
    removed in AS5-c). ``fem`` is unchanged. Every IMPORT-verdict record
    of the source is namespaced under ``label``, offset into its own tag
    window (ADR 0038 §"Tag-offset scheme"), rotated then translated (the
    instance frame rule), and merged after the tag-collision verifier.
    The nested-compose depth cap is :data:`DEFAULT_MAX_COMPOSE_DEPTH`.
    It emits the FILTER, dropped-stream and interface-size warnings.
    """
    Compose._validate_label(label)
    Compose._validate_partition_rank(partition_rank)
    source_span, source_min_tag, _source_max_tag = (
        _compute_source_span(source))
    base, size = _compute_reservation(
        source_span=source_span,
        host_max_tag=_host_max_tag(fem),
        previous_reservations=(),
        granularity=Compose.RESERVATION_GRANULARITY,
        compose_size_per_module=None,
    )
    bundle = _rewrite_source_for_compose(
        source_path=source,
        label=label,
        translate=translate,
        rotate=rotate,
        partition_rank=partition_rank,
        properties={},
        base=base,
        size=size,
        source_span=source_span,
        source_min_tag=source_min_tag,
        max_compose_depth=DEFAULT_MAX_COMPOSE_DEPTH,
    )
    _emit_filter_warnings(source, label)
    _warn_interface_size(bundle, threshold=WARN_INTERFACE_SIZE)
    new_fem = _merge_bundle_into_fem(fem, bundle)
    return _rebuild_partitions_from_modules(new_fem)


def _merge_bundle_into_fem(
    fem: "FEMData",
    bundle: "_RewrittenBundle",
    *,
    compose_size_per_module: int | None = None,
) -> "FEMData":
    """Return a new :class:`FEMData` extending ``fem`` with ``bundle``.

    Pure transform — ``fem`` is unchanged; the returned :class:`FEMData`
    carries every record in both predecessors merged into a single
    snapshot.  The bundle's records were offset + namespace-rewritten
    by :func:`_rewrite_source_for_compose`, so there are no tag /
    PG-name collisions to resolve here (ADR 0038 §"Tag-offset scheme"
    + §"Namespace rule" guarantees that).

    Merge rules (ADR 0038 §"Merge semantics"):

    * Nodes / elements / PGs / labels / mesh-selections / parts /
      constraints / loads / masses / SP: concatenate (host first,
      bundle second).  PG / label dicts merge by key with no
      duplicates by construction (namespace rule).
    * ``fem.composed_from``: extended with a new :class:`ComposeRecord`
      built from the bundle's metadata.
    * ``module_label`` parallel arrays: host rows keep their existing
      label (empty string for host-owned rows, prior compose label
      for prior-composed rows); bundle's rows are stamped with the
      bundle's label.

    Phase 3B.2d / ADR 0038 — verifier wiring.  Before any merge work
    runs, the five tag-collision verifier checks fire against the
    bundle's reservation + import data against the host's existing
    reservations + PG inventory.  Failures raise the typed exceptions
    :class:`~apeGmsh.core._compose_errors.PartTagCollisionError` /
    :class:`~apeGmsh.core._compose_errors.ComposeInvariantError` /
    :class:`~apeGmsh.core._compose_errors.ComposeCapacityError`.
    """
    from .FEMData import (
        FEMData, NodeComposite, ElementComposite, MeshInfo,
        _compute_bandwidth,
    )
    from ._element_types import ElementGroup
    from .._kernel.records._compose import ComposeRecord
    from .._kernel.record_sets import ComposeSet

    # ── 0. Verifier (Phase 2.2 wiring — ADR 0038 §"Tag-collision
    #      verifier") ──────────────────────────────────────────────
    _run_compose_verifier(
        fem=fem, bundle=bundle,
        compose_size_per_module=compose_size_per_module,
    )

    # ── 1. Concatenate node ids + coords ─────────────────────────
    host_node_ids = np.asarray(fem.nodes.ids, dtype=np.int64)
    host_node_coords = np.asarray(fem.nodes.coords, dtype=np.float64)
    bundle_node_ids = np.asarray(bundle.node_ids, dtype=np.int64)
    bundle_node_coords = np.asarray(bundle.node_coords, dtype=np.float64)
    new_node_ids = np.concatenate([host_node_ids, bundle_node_ids])
    new_node_coords = (
        np.concatenate([host_node_coords, bundle_node_coords], axis=0)
        if host_node_coords.size or bundle_node_coords.size
        else np.zeros((0, 3), dtype=np.float64)
    )

    # ── 2. Node ndf — concatenate when either side declares it ──
    host_ndf = getattr(fem.nodes, "_ndf", None)
    bundle_ndf = bundle.node_ndf
    if host_ndf is None and bundle_ndf is None:
        new_ndf: "np.ndarray | None" = None
    else:
        host_part = (
            np.asarray(host_ndf, dtype=np.int8)
            if host_ndf is not None
            else np.zeros(host_node_ids.shape, dtype=np.int8)
        )
        bundle_part = (
            np.asarray(bundle_ndf, dtype=np.int8)
            if bundle_ndf is not None
            else np.zeros(bundle_node_ids.shape, dtype=np.int8)
        )
        new_ndf = np.concatenate([host_part, bundle_part])

    # ── 2b. Node provenance — decoupled nodes (ADR 0049).  Same
    #      concatenate-when-either-side-declares pattern as ndf.
    host_prov = getattr(fem.nodes, "_provenance", None)
    bundle_prov = bundle.node_provenance
    if host_prov is None and bundle_prov is None:
        new_provenance: "np.ndarray | None" = None
    else:
        host_prov_part = (
            np.asarray(host_prov, dtype=np.int8)
            if host_prov is not None
            else np.zeros(host_node_ids.shape, dtype=np.int8)
        )
        bundle_prov_part = (
            np.asarray(bundle_prov, dtype=np.int8)
            if bundle_prov is not None
            else np.zeros(bundle_node_ids.shape, dtype=np.int8)
        )
        new_provenance = np.concatenate([host_prov_part, bundle_prov_part])

    # ── 3. Node module_label — host rows keep their label; bundle
    #      rows are stamped with the bundle's label.  Always allocate
    #      so the writer + ``ComposedModule.pgs()`` introspection
    #      have a deterministic shape after the first compose.
    #      Phase 3E.1: when the bundle carries a pre-joined module
    #      label array (nested-compose case), use it instead of the
    #      flat stamp so depth-N rows inherit the joined inner label.
    host_ml = getattr(fem.nodes, "_module_label", None)
    if host_ml is None:
        host_ml_arr = np.array([""] * host_node_ids.size, dtype=object)
    else:
        host_ml_arr = np.asarray(host_ml, dtype=object)
    if bundle.node_module_label_joined is not None:
        bundle_ml_arr = np.asarray(
            bundle.node_module_label_joined, dtype=object,
        )
    else:
        bundle_ml_arr = np.array(
            [bundle.label] * bundle_node_ids.size, dtype=object,
        )
    new_node_module_label = np.concatenate([host_ml_arr, bundle_ml_arr])

    # ── 4. Elements — merge per-type groups ─────────────────────
    new_element_groups: dict[int, ElementGroup] = dict(fem.elements._groups)
    # Build a parallel new module_label dict aligned with the result
    # groups.  Seed with what's already on the host (may be None).
    host_elem_ml = getattr(fem.elements, "_module_label", None)
    new_elem_module_label: dict[int, np.ndarray] = {}
    for code, host_group in new_element_groups.items():
        host_size = host_group.ids.size
        if host_elem_ml is not None and code in host_elem_ml:
            new_elem_module_label[code] = np.asarray(
                host_elem_ml[code], dtype=object,
            )
        else:
            new_elem_module_label[code] = np.array(
                [""] * host_size, dtype=object,
            )
    # Per-element source entity: concatenated host+bundle
    # per type, values never rewritten.  Same rule as ndf/provenance:
    # the result carries the stream when either side does, filling
    # ``-1`` (unknown) for the stream-less side's rows.
    host_entity = fem.elements.entity
    bundle_entity = bundle.element_entity
    carry_entity = host_entity is not None or bundle_entity is not None
    new_elem_entity: dict[int, np.ndarray] = {}
    if carry_entity:
        for code, host_group in new_element_groups.items():
            new_elem_entity[code] = (
                np.asarray(host_entity[code], dtype=np.int32)
                if host_entity is not None
                else np.full(host_group.ids.shape, -1, dtype=np.int32)
            )

    for code, bundle_group in bundle.element_groups.items():
        b_ids = np.asarray(bundle_group.ids, dtype=np.int64)
        b_conn = np.asarray(bundle_group.connectivity, dtype=np.int64)
        b_size = b_ids.size
        # Phase 3E.1: use bundle's pre-joined element labels when
        # present (nested-compose case); fall back to flat-stamp.
        if (
            bundle.element_module_label_joined is not None
            and code in bundle.element_module_label_joined
        ):
            b_label_arr = np.asarray(
                bundle.element_module_label_joined[code], dtype=object,
            )
        else:
            b_label_arr = np.array([bundle.label] * b_size, dtype=object)
        if carry_entity:
            b_entity_arr = (
                np.asarray(bundle_entity[code], dtype=np.int32)
                if bundle_entity is not None
                else np.full(b_ids.shape, -1, dtype=np.int32)
            )
            new_elem_entity[code] = (
                np.concatenate([new_elem_entity[code], b_entity_arr])
                if code in new_elem_entity else b_entity_arr
            )
        if code in new_element_groups:
            host_group = new_element_groups[code]
            merged_ids = np.concatenate([
                np.asarray(host_group.ids, dtype=np.int64), b_ids,
            ])
            merged_conn = np.concatenate([
                np.asarray(host_group.connectivity, dtype=np.int64),
                b_conn,
            ], axis=0)
            new_element_groups[code] = ElementGroup(
                element_type=host_group.element_type,
                ids=merged_ids,
                connectivity=merged_conn,
            )
            new_elem_module_label[code] = np.concatenate([
                new_elem_module_label[code], b_label_arr,
            ])
        else:
            # New type only present in the bundle.
            new_element_groups[code] = ElementGroup(
                element_type=bundle_group.element_type,
                ids=b_ids,
                connectivity=b_conn,
            )
            new_elem_module_label[code] = b_label_arr

    # ── 5. Physical groups + labels — merge dicts (namespace-prefixed
    #      keys / names guarantee no collisions per ADR 0038 §"Namespace
    #      rule")
    new_node_pgs = _merged_named_groups(
        fem.nodes.physical._groups, bundle.node_physical,
    )
    new_elem_pgs = _merged_named_groups(
        fem.elements.physical._groups, bundle.elem_physical,
    )
    new_node_labels = _merged_named_groups(
        fem.nodes.labels._groups, bundle.node_labels,
    )
    new_elem_labels = _merged_named_groups(
        fem.elements.labels._groups, bundle.elem_labels,
    )

    # ── 6. Mesh selection store — combine host's + bundle's ────
    new_mesh_selection = _merged_mesh_selection(
        fem.mesh_selection, bundle.mesh_selection,
    )

    # ── 7. Parts maps — merge dicts (keys namespace-prefixed) ──
    new_part_node_map: dict = dict(
        getattr(fem.nodes, "_part_node_map", {}) or {}
    )
    for k, v in (bundle.part_node_map or {}).items():
        new_part_node_map[k] = set(v)
    new_part_elem_map: dict = dict(
        getattr(fem.elements, "_part_elem_map", {}) or {}
    )
    for k, v in (bundle.part_elem_map or {}).items():
        new_part_elem_map[k] = set(v)

    # ── 8. Build the new FEMData with merged composites ────────
    from ._group_set import PhysicalGroupSet, LabelSet

    # Masses — concatenate host + bundle columns in ONE shot (ADR 0065 v2 /
    # plan_emit_memory_columnar.md C1–C3). This replaces the previous
    # ``masses=list(host)`` boxing + O(N²) per-record ``with_mass`` append
    # loop; the constraint / load / sp legs still use the record path below.
    new_mass_set = _concat_mass_sets(fem.nodes.masses, bundle.mass_set)

    new_nodes = NodeComposite(
        node_ids=new_node_ids,
        node_coords=new_node_coords,
        physical=PhysicalGroupSet(new_node_pgs),
        labels=LabelSet(new_node_labels),
        constraints=list(fem.nodes.constraints),
        loads=list(fem.nodes.loads),
        sp=list(fem.nodes.sp),
        masses=new_mass_set,
        partitions=getattr(fem.nodes, "_partitions", None) or None,
        part_node_map=new_part_node_map or None,
        ndf=new_ndf,
        module_label=new_node_module_label,
        provenance=new_provenance,
        # The host's producing Gmsh model. Host ids and coords are kept
        # verbatim and bundle tags sit above the host's max, so a raw
        # (dim, tag), which can only name a host entity, still resolves.
        gmsh_source=getattr(fem.nodes, "_gmsh_source", None),
    )
    new_elements = ElementComposite(
        groups=new_element_groups,
        physical=PhysicalGroupSet(new_elem_pgs),
        labels=LabelSet(new_elem_labels),
        constraints=list(fem.elements.constraints),
        loads=list(fem.elements.loads),
        partitions=getattr(fem.elements, "_partitions", None) or None,
        part_elem_map=new_part_elem_map or None,
        module_label=new_elem_module_label,
        entity=new_elem_entity if carry_entity else None,
        # ADR 0067 P5.1: carry the host's own ties + append the bundle's
        # rewritten ties (the with_* transforms below shallow-copy the
        # ElementComposite, preserving this list by reference).
        reinforce_ties=(list(getattr(fem.elements, "reinforce_ties", []))
                        + list(bundle.reinforce_ties)),
        # ADR 0073 g.embed: carry the host's own embed ties + append the
        # bundle's rewritten ones — same pattern as the reinforce-tie
        # carry above (before this, the rebuilt ElementComposite silently
        # dropped BOTH sides' embed ties).
        embed_ties=(list(getattr(fem.elements, "embed_ties", []))
                    + list(bundle.embed_ties)),
        # ADR 0073: carry the host's own contacts + append the bundle's
        # rewritten ones — same pattern as the reinforce-tie carry above
        # (before this, the rebuilt ElementComposite silently dropped
        # BOTH sides' contact records).
        contacts=(list(getattr(fem.elements, "contacts", []))
                  + list(bundle.contacts)),
        contact_planes=(list(getattr(fem.elements, "contact_planes", []))
                        + list(bundle.contact_planes)),
        # ADR 0093 S6: carry the host's own interfaces + append the
        # bundle's rewritten ones — same pattern as the contact carry
        # above. Both sides matter: without the host term the rebuilt
        # ElementComposite drops the host's springs, without the bundle
        # term the composed module arrives unsprung.
        interfaces=(list(getattr(fem.elements, "interfaces", []))
                    + list(bundle.interfaces)),
        # ADR 0067 P5.2 / ADR 0117 D4: the host's auto-emitted rebar
        # elements plus the bundle's rewritten ones.
        rebar_elements=(list(getattr(fem.elements, "rebar_elements", []))
                        + list(bundle.rebar_elements)),
        gmsh_source=getattr(fem.elements, "_gmsh_source", None),
    )

    # ── 9. Recompute MeshInfo so summary / bandwidth reflect the
    #      merged geometry.  Element-type infos are rebuilt from the
    #      merged groups (counts change).
    new_types = []
    for code, grp in new_element_groups.items():
        et = grp.element_type
        # ``ElementTypeInfo`` is a frozen dataclass; recreate with
        # the updated count.
        from ._element_types import make_type_info
        new_types.append(make_type_info(
            code=et.code, gmsh_name=et.gmsh_name, dim=et.dim,
            order=et.order, npe=et.npe, count=int(grp.ids.size),
        ))
    new_info = MeshInfo(
        n_nodes=int(new_node_ids.size),
        n_elems=int(sum(g.ids.size for g in new_element_groups.values())),
        bandwidth=_compute_bandwidth(new_element_groups),
        types=new_types,
    )

    # ── 10. Extend composed_from with a new ComposeRecord +
    #        the grafted nested-provenance records (Phase 3E.1).
    new_record = ComposeRecord(
        label=bundle.label,
        source_path=bundle.source_path,
        source_fem_hash=bundle.source_fem_hash,
        source_neutral_schema_version=bundle.source_neutral_schema_version,
        translate=bundle.translate,
        rotate=bundle.rotate,
        partition_rank=bundle.partition_rank,
        composed_at=bundle.composed_at,
        properties=dict(bundle.properties),
    )
    existing_records = tuple(fem.composed_from) if fem.composed_from else ()
    grafted = tuple(bundle.grafted_compose_records or ())
    new_composed_from = ComposeSet(
        (*existing_records, new_record, *grafted),
    )

    host_units = getattr(fem, "units", None)
    src_units = bundle.source_units
    if (
        host_units is not None
        and src_units is not None
        and host_units != src_units
    ):
        raise ComposeError(
            f"compose(label={bundle.label!r}): unit system mismatch between "
            f"host ({host_units!r}) and source module ({src_units!r})."
        )
    merged_units = host_units if host_units is not None else src_units

    new_fem = FEMData(
        nodes=new_nodes,
        elements=new_elements,
        info=new_info,
        mesh_selection=new_mesh_selection,
        composed_from=new_composed_from,
        units=merged_units,
    )
    # ADR 0143 Amendment 1: the host's building registration rides on the
    # merged snapshot unchanged; the module's was dropped, with one
    # warning, by :func:`_warn_dropped_building`.  ``building`` is not a
    # constructor parameter (no hash reads it), so the fresh FEMData
    # starts at ``None`` and must be given it here.
    new_fem.building = fem.building

    # ── 11. Append the bundle's constraint / load / SP records.  One
    #       pass routes every record to its broker bucket, then one
    #       ``_replaced`` swaps the five record sets in.  A
    #       ``with_constraint`` / ``with_load`` call per record would copy
    #       the whole record list and both composites each time, which is
    #       quadratic in the record count.
    #       The routing is ``FEMData.with_constraint`` / ``with_load``'s
    #       dispatch, in the same record order, refusing an unknown
    #       record type with the same ``TypeError`` for the same record.
    #       Every record is routed before anything is built, so a refusal
    #       leaves nothing half-extended.
    from .._kernel.records._constraints import (
        NodePairRecord, NodeGroupRecord, NodeToSurfaceRecord,
        InterpolationRecord, SurfaceCouplingRecord,
    )
    from .._kernel.records._loads import (
        NodalLoadRecord, ElementLoadRecord, SPRecord,
    )

    add_node_constraints: list = []
    add_elem_constraints: list = []
    add_nodal_loads: list = []
    add_element_loads: list = []
    add_sp: list = []
    for rec in (*bundle.node_constraints, *bundle.elem_constraints):
        if isinstance(rec, (NodePairRecord, NodeGroupRecord,
                            NodeToSurfaceRecord)):
            add_node_constraints.append(rec)
        elif isinstance(rec, (InterpolationRecord, SurfaceCouplingRecord)):
            add_elem_constraints.append(rec)
        elif isinstance(rec, SPRecord):
            add_sp.append(rec)
        else:
            raise TypeError(
                f"FEMData.with_constraint: unsupported record type "
                f"{type(rec).__name__!r} — expected a ConstraintRecord "
                f"subclass or SPRecord."
            )
    for rec in (*bundle.nodal_loads, *bundle.element_loads,
                *bundle.sp_records):
        if isinstance(rec, NodalLoadRecord):
            add_nodal_loads.append(rec)
        elif isinstance(rec, ElementLoadRecord):
            add_element_loads.append(rec)
        elif isinstance(rec, SPRecord):
            add_sp.append(rec)
        else:
            raise TypeError(
                f"FEMData.with_load: unsupported record type "
                f"{type(rec).__name__!r} — expected NodalLoadRecord, "
                f"ElementLoadRecord, or SPRecord."
            )
    if (add_node_constraints or add_elem_constraints or add_nodal_loads
            or add_element_loads or add_sp):
        n_set, e_set = new_fem.nodes, new_fem.elements
        new_fem = new_fem._replaced(
            nodes=new_fem._replaced_nodes(
                constraints=type(n_set.constraints)(
                    [*n_set.constraints, *add_node_constraints]),
                loads=type(n_set.loads)([*n_set.loads, *add_nodal_loads]),
                sp=type(n_set.sp)([*n_set.sp, *add_sp]),
            ),
            elements=new_fem._replaced_elements(
                constraints=type(e_set.constraints)(
                    [*e_set.constraints, *add_elem_constraints]),
                loads=type(e_set.loads)(
                    [*e_set.loads, *add_element_loads]),
            ),
        )
    # Masses were merged columnar into ``new_nodes`` above (ADR 0065 v2 /
    # plan_emit_memory_columnar.md C1–C3) — no per-record ``with_mass``
    # append loop here.

    return new_fem


_RANK_OVERRIDE = (
    "compose rank model: overriding the existing partition assignment "
    "with the composed modules' ranks per ADR 0038 §'Rank model — "
    "Layer 3'. Re-run partition refinement (g.mesh.partitioning.partition) "
    "AFTER compose to keep a METIS-driven partition.")


def _rebuild_partitions_from_modules(fem: "FEMData") -> "FEMData":
    """Phase 3B.2d / ADR 0038 §"Rank model" — eager populator.

    Walks the host's :attr:`fem.composed_from` chain and writes a
    ``module_label → partition_rank`` map onto the host's node /
    element ``_partitions`` back-stores so the broker reports the
    composed modules as separate partitions.

    Three layers of rank assignment (ADR 0038 §"Rank model"):

    * **Layer 1 (default)** — auto-assign one rank per module in
      compose order: host nodes/elements land on rank 0, the
      first composed module on rank 1, the second on rank 2, etc.
      Activated when every ``ComposeRecord.partition_rank`` is
      ``None``.
    * **Layer 2 (hint)** — when one or more modules carry an
      explicit ``partition_rank=K`` hint on their ``ComposeRecord``,
      those ranks override the Layer-1 default for that module.
      Other modules get auto-assigned around the hints to avoid
      collisions (sequential lowest-unused integer).
    * **Layer 3 (METIS override)** — when the user later runs
      partition refinement that overrides module ranks, the caller
      is responsible for emitting a :class:`UserWarning` noting the
      override.  This populator emits the warning itself when it
      detects that ``fem`` already carries explicit per-node /
      per-element partition assignments AND a Layer-1/2 module map
      would disagree.

    Pure-ish helper: ``fem`` is not deep-copied — the partition
    back-stores are replaced in place on the existing composite
    instances + a new :class:`PartitionSet` is built on the result.
    Returns a new :class:`FEMData` carrying the rebuilt partitions
    so callers can chain transforms.
    """
    composed = getattr(fem, "composed_from", None)
    if not composed:
        return fem

    # The host claims rank 0 when it owns an element or a node that is not
    # a decoupled reference node. A host-less chain (ADR 0117's Assembly:
    # an empty broker, or one holding only reference nodes) is ranked by
    # its hints alone: none leaves it unpartitioned, so its deck is serial
    # (an empty rank-0 block would hold no element), and its reference
    # nodes follow rank 0.
    elem_ml = getattr(fem.elements, "_module_label", None) or {}
    node_ml = fem.nodes._module_label
    host_nodes = (fem.nodes.ids if node_ml is None else np.asarray(
        fem.nodes.ids)[np.asarray(node_ml, dtype=object) == ""])
    host_claims_rank_0 = bool(
        set(host_nodes.tolist()) - set(fem.nodes.decoupled_ids.tolist())
    ) or any(
        len(grp.ids) > 0 and (elem_ml.get(code) is None
                              or any(str(lbl) == "" for lbl in elem_ml[code]))
        for code, grp in fem.elements._groups.items())
    if not host_claims_rank_0 and all(
            rec.partition_rank is None for rec in composed):
        if fem.nodes._partitions or fem.elements._partitions:
            warnings.warn(_RANK_OVERRIDE, UserWarning, stacklevel=2)
        fem.nodes._partitions = {}
        fem.elements._partitions = {}
        return _rebuilt_fem(fem)

    # Layer 1 / 2 — assign each module a rank.
    rank_by_label: dict[str, int] = {}
    used: set[int] = {0} if host_claims_rank_0 else set()
    # First pass — honour Layer-2 hints.
    for rec in composed:
        if rec.partition_rank is not None:
            r = int(rec.partition_rank)
            if r in used:
                # Collision between two Layer-2 hints OR between a hint
                # and the host rank.  Raise a clear error rather than
                # silently overriding — ADR 0038 §"Rank model".
                raise ValueError(
                    f"rank model: module {rec.label!r} has "
                    f"partition_rank={r} which collides with another "
                    f"module's hint or the host's rank-0 reservation."
                )
            used.add(r)
            rank_by_label[rec.label] = r
    # Second pass — auto-assign the unhinted modules from the lowest
    # unused integer.
    auto_cursor = 0
    for rec in composed:
        if rec.label in rank_by_label:
            continue
        while auto_cursor in used:
            auto_cursor += 1
        rank_by_label[rec.label] = auto_cursor
        used.add(auto_cursor)
        auto_cursor += 1

    # Layer 3 — detect METIS override.  We only warn when the existing
    # partition record on the host carries IDs that this compose's
    # rank assignment does NOT cover (i.e. the user ran METIS at some
    # point AND the partition IDs don't match the rank set the
    # populator would assign).  A prior compose's partition record
    # uses {0, rank_by_label...} which by construction matches; only a
    # user-driven METIS run would produce a different set.
    existing_node_parts = getattr(fem.nodes, "_partitions", {}) or {}
    existing_elem_parts = getattr(fem.elements, "_partitions", {}) or {}
    if existing_node_parts or existing_elem_parts:
        expected = {0, *rank_by_label.values()}
        existing = (
            set(existing_node_parts.keys())
            | set(existing_elem_parts.keys())
        )
        if not existing.issubset(expected):
            warnings.warn(_RANK_OVERRIDE, UserWarning, stacklevel=2)

    # ── Build the partition dicts ────────────────────────────────
    node_ids = np.asarray(fem.nodes.ids, dtype=np.int64)
    node_ml_arr = (
        np.asarray(fem.nodes._module_label, dtype=object)
        if fem.nodes._module_label is not None
        else np.array([""] * node_ids.size, dtype=object)
    )

    new_node_parts: dict[int, dict] = {0: {"node_ids": [], "element_ids": []}}
    for r in rank_by_label.values():
        new_node_parts[r] = {"node_ids": [], "element_ids": []}

    for i, nid in enumerate(node_ids):
        lbl = str(node_ml_arr[i]) if i < node_ml_arr.size else ""
        r = rank_by_label.get(lbl, 0)
        new_node_parts[r]["node_ids"].append(int(nid))

    new_elem_parts: dict[int, dict] = {0: {"node_ids": [], "element_ids": []}}
    for r in rank_by_label.values():
        new_elem_parts[r] = {"node_ids": [], "element_ids": []}

    for code, grp in fem.elements._groups.items():
        eids = np.asarray(grp.ids, dtype=np.int64)
        ml_arr = (
            np.asarray(elem_ml.get(code), dtype=object)
            if elem_ml.get(code) is not None
            else np.array([""] * eids.size, dtype=object)
        )
        for i, eid in enumerate(eids):
            lbl = str(ml_arr[i]) if i < ml_arr.size else ""
            r = rank_by_label.get(lbl, 0)
            new_elem_parts[r]["element_ids"].append(int(eid))

    # Convert lists → int64 arrays for the broker's contract.
    for r, info in new_node_parts.items():
        info["node_ids"] = np.array(info["node_ids"], dtype=np.int64)
        info["element_ids"] = np.array(info["element_ids"], dtype=np.int64)
    for r, info in new_elem_parts.items():
        info["element_ids"] = np.array(info["element_ids"], dtype=np.int64)
        info["node_ids"] = np.array(info["node_ids"], dtype=np.int64)

    # Mutate the existing composites in place (private back-stores
    # are documented as the broker's source of truth for partitions).
    fem.nodes._partitions = new_node_parts
    fem.elements._partitions = new_elem_parts
    return _rebuilt_fem(fem)


def _rebuilt_fem(fem: "FEMData") -> "FEMData":
    """Rebuild the public PartitionSet by constructing a fresh
    :class:`FEMData` — its ``__init__`` reads the partition dicts
    straight off the composites' ``_partitions`` back-stores, so
    the returned snapshot exposes the just-assigned ranks via
    ``fem.partitions``.  Pass mesh_selection + composed_from + info
    through unchanged so the chain head is otherwise intact."""
    from .FEMData import FEMData as _FEMData
    new = _FEMData(
        nodes=fem.nodes,
        elements=fem.elements,
        info=fem.info,
        mesh_selection=fem.mesh_selection,
        composed_from=fem.composed_from,
        units=getattr(fem, "units", None),
    )
    # The host's building registration (ADR 0143 Amendment 1), which
    # the constructor does not take.
    new.building = fem.building
    return new


def _run_compose_verifier(
    *,
    fem: "FEMData",
    bundle: "_RewrittenBundle",
    compose_size_per_module: int | None,
) -> None:
    """Run the 5 ADR 0038 tag-collision checks for one bundle merge.

    Pulls reservations + import data from the host FEMData + the
    rewritten bundle and dispatches to
    :func:`apeGmsh.core._tag_collision_verifier.tag_collision_verify`.

    Reservation reconstruction
    --------------------------
    Each :class:`~apeGmsh._kernel.records._compose.ComposeRecord` does
    not yet carry on-disk ``(base, size)`` extents — the schema can
    grow that in a follow-up — so previously-composed modules'
    reservations are reconstructed as ``[host_max_tag + 1, total]``
    sweeps over the host's ``module_label`` arrays.  This is a
    conservative approximation: the verifier's check 2 (disjoint
    reservations) is the only check that uses the historical
    reservations, and reconstructing from the actual occupied tag
    range gives the same disjointness verdict the writer's offset
    formula did at the time.
    """
    from ..core._tag_collision_verifier import (
        ImportedRecords,
        ReservationRecord,
        tag_collision_verify,
    )

    # New reservation — the bundle's own (base, size) pair.
    new_reservation = ReservationRecord(
        label=bundle.label, base=bundle.base, size=bundle.size,
    )
    # Reconstruct prior reservations from the host's composed_from
    # chain.  When the chain is empty (first compose) this is the
    # only reservation handed to the verifier.
    prior: list[ReservationRecord] = []
    composed = getattr(fem, "composed_from", None)
    if composed:
        for prev_rec in composed:
            base, size = _reconstruct_reservation_for_label(
                fem, prev_rec.label,
            )
            if size > 0:
                prior.append(ReservationRecord(
                    label=prev_rec.label, base=base, size=size,
                ))
    reservations: tuple[ReservationRecord, ...] = (*prior, new_reservation)

    # Host PG name inventory — node-side + element-side.
    host_pg_names = _collect_pg_names(fem)

    # Imports — the bundle's rewritten tag inventory.
    imported_tags: list[int] = []
    imported_tags.extend(int(x) for x in bundle.node_ids)
    for grp in bundle.element_groups.values():
        imported_tags.extend(int(x) for x in grp.ids)
    # Source-side PG name inventory before namespacing (so check 4's
    # ``{label}.``-prefix can run uniformly).
    source_pg_names: list[str] = []
    for entry in bundle.node_physical.values():
        n = entry.get("name", "")
        # Bundle entries already carry namespace-prefixed names
        # (``_rewrite_named_groups`` applied ``{label}.`` to them);
        # strip the prefix for the verifier so check 4 reproduces
        # the prefix itself.
        if isinstance(n, str) and n.startswith(f"{bundle.label}."):
            source_pg_names.append(n[len(bundle.label) + 1:])
        elif isinstance(n, str):
            source_pg_names.append(n)
    for entry in bundle.elem_physical.values():
        n = entry.get("name", "")
        if isinstance(n, str) and n.startswith(f"{bundle.label}."):
            source_pg_names.append(n[len(bundle.label) + 1:])
        elif isinstance(n, str):
            source_pg_names.append(n)

    constraint_refs = tuple(
        _bundle_constraint_refs(bundle)
    )

    module_imports = {
        bundle.label: ImportedRecords(
            tags=imported_tags,
            pg_names=source_pg_names,
            constraint_refs=constraint_refs,
            source_span=bundle.source_span,
        ),
    }

    tag_collision_verify(
        reservations=reservations,
        host_pg_names=host_pg_names,
        module_imports=module_imports,
        compose_size_per_module=compose_size_per_module,
    )


def _reconstruct_reservation_for_label(
    fem: "FEMData", label: str,
) -> tuple[int, int]:
    """Return ``(base, size)`` covering the tag range owned by ``label``.

    Walks the host's ``module_label`` parallel arrays on nodes +
    elements, gathers every tag stamped with ``label``, and computes
    ``(min, max - min + 1)``.  Returns ``(0, 0)`` when ``label`` owns
    no rows (defensive — empty module).
    """
    mins: list[int] = []
    maxs: list[int] = []
    node_ml = getattr(fem.nodes, "_module_label", None)
    if node_ml is not None:
        node_ml_arr = np.asarray(node_ml, dtype=object)
        mask = np.array(
            [str(x) == label for x in node_ml_arr], dtype=bool,
        )
        if mask.any():
            node_ids = np.asarray(fem.nodes.ids, dtype=np.int64)[mask]
            if node_ids.size > 0:
                mins.append(int(node_ids.min()))
                maxs.append(int(node_ids.max()))
    elem_ml = getattr(fem.elements, "_module_label", None)
    if elem_ml is not None:
        for code, grp in fem.elements._groups.items():
            arr = elem_ml.get(code)
            if arr is None:
                continue
            ml_arr = np.asarray(arr, dtype=object)
            mask = np.array(
                [str(x) == label for x in ml_arr], dtype=bool,
            )
            if mask.any():
                eids = np.asarray(grp.ids, dtype=np.int64)[mask]
                if eids.size > 0:
                    mins.append(int(eids.min()))
                    maxs.append(int(eids.max()))
    if not mins:
        return 0, 0
    base = min(mins)
    size = max(maxs) - base + 1
    return base, size


def _collect_pg_names(fem: "FEMData") -> tuple[str, ...]:
    """Gather every PG name from the host (node + element side)."""
    out: list[str] = []
    for entry in fem.nodes.physical._groups.values():
        n = entry.get("name", "")
        if isinstance(n, str) and n:
            out.append(n)
    for entry in fem.elements.physical._groups.values():
        n = entry.get("name", "")
        if isinstance(n, str) and n:
            out.append(n)
    return tuple(out)


def _bundle_constraint_refs(bundle: "_RewrittenBundle"):
    """Yield :class:`ConstraintReference` for every tag-bearing field on
    every constraint record in ``bundle``.

    Iterates ``tag_rewrite_spec`` to find which fields are tags so the
    verifier can confirm each lands inside the bundle's reservation
    window (check 3 — cover-set drift detection).

    Recurses into ``nested_records`` exactly the way
    :func:`_rewrite_record` does (ADR 0093 S6): the rewriter has always
    offset nested children, but the verifier used to stop at the parent
    spec, so a nested record's tags were rewritten and then never
    checked. That covers :class:`InterfaceRecord`'s phantom-bridge
    ``equal_dof_records`` and — retroactively — every other nested
    stream, e.g. :class:`NodeToSurfaceRecord`'s ``rigid_link_records``
    / ``equal_dof_records`` and :class:`SurfaceCouplingRecord`'s
    ``slave_records``.
    """
    from ..core._tag_collision_verifier import ConstraintReference

    record_streams = (
        bundle.node_constraints,
        bundle.elem_constraints,
        bundle.reinforce_ties,
        bundle.embed_ties,
        bundle.contacts,
        bundle.contact_planes,
        bundle.interfaces,
    )

    def _walk(rec: Any, prefix: str = ""):
        spec = getattr(rec, "tag_rewrite_spec", None)
        if spec is None:
            return
        kind = type(rec).__name__
        for fname in spec.get("tag_fields_scalar", ()):
            val = getattr(rec, fname, None)
            if val is None:
                continue
            yield ConstraintReference(
                kind=kind, field_name=f"{prefix}{fname}", tag=int(val),
            )
        for fname in spec.get("tag_fields_array", ()):
            vals = getattr(rec, fname, None)
            if vals is None:
                continue
            # Contact face connectivity is a 2-D ``(n_faces, nps)``
            # array — flatten so every referenced node tag is checked.
            if isinstance(vals, np.ndarray):
                vals = vals.ravel()
            for i, v in enumerate(vals):
                yield ConstraintReference(
                    kind=kind, field_name=f"{prefix}{fname}[{i}]",
                    tag=int(v),
                )
        for fname in spec.get("nested_records", ()):
            children = getattr(rec, fname, None)
            if not children:
                continue
            for i, child in enumerate(children):
                yield from _walk(child, prefix=f"{prefix}{fname}[{i}].")

    for stream in record_streams:
        for rec in stream:
            yield from _walk(rec)
    # Rebar cells carry no tag_rewrite_spec (a nested pair tuple); their
    # node tags are offset by the bespoke carry in the rewriter (AS2a).
    for rec in bundle.rebar_elements:
        for k, (i, j) in enumerate(rec.connectivity):
            for end, tag in (("i", i), ("j", j)):
                yield ConstraintReference(
                    kind=type(rec).__name__,
                    field_name=f"connectivity[{k}].{end}", tag=int(tag),
                )


def _next_free_group_key(
    merged: dict, dim: int, tag: int,
) -> tuple[int, int]:
    """Deterministically pick a FREE ``(dim, tag)`` key in ``merged``.

    Starts one past the larger of ``tag`` and the current max tag for
    ``dim`` (free by definition; the loop is a belt-and-braces probe).
    Used only by the defensive collision branches in
    :func:`_merged_named_groups` / :func:`_merged_mesh_selection` — a
    fixed single shift (the historical ``tag + 1_000_000_000``) is NOT
    collision-safe: with 3+ modules every module shifts to the SAME
    key and silently overwrites the previous module's entry.
    """
    candidate = max(
        (int(k[1]) for k in merged if int(k[0]) == int(dim)),
        default=0,
    )
    candidate = max(candidate, int(tag)) + 1
    while (int(dim), candidate) in merged:  # pragma: no cover — probe
        candidate += 1
    return (int(dim), candidate)


def _merged_named_groups(
    host_groups: dict, bundle_groups: dict,
) -> dict:
    """Merge two ``{(dim, tag): info_dict}`` mappings LOSSLESSLY.

    Bundle names are distinct from host names by the namespace rule
    (ADR 0038 §"Namespace rule") — bundle ``info["name"]`` has been
    prefixed with ``"{label}."``.  Bundle KEYS are distinct from host
    keys because :func:`_rewrite_named_groups` offsets the ``(dim,
    tag)`` tag into the module's reserved tag window, so collisions
    are impossible by construction for gmsh-auto-assigned tags.

    Defensive branch: should a pathological explicit tag still land on
    an occupied key, the entry is re-keyed to a probed FREE key (never
    overwritten) and :class:`ComposeTagCollisionWarning` is emitted.
    The final count invariant ``len(out) == len(host) + len(bundle)``
    is enforced with :class:`ComposeTagCollisionError` so silent group
    loss is structurally impossible.
    """
    out = dict(host_groups)
    for key, info in bundle_groups.items():
        if key in out:
            d, t = key
            free_key = _next_free_group_key(out, d, t)
            warnings.warn(
                f"compose: named-group key (dim={d}, tag={t}) from the "
                f"composed bundle collides with an existing group "
                f"{out[key].get('name', '')!r} — re-keyed "
                f"{info.get('name', '')!r} to (dim={free_key[0]}, "
                f"tag={free_key[1]}). No data lost, but the tag no "
                f"longer follows the reserved-window offset formula.",
                ComposeTagCollisionWarning,
                stacklevel=2,
            )
            out[free_key] = info
        else:
            out[key] = info
    if len(out) != len(host_groups) + len(bundle_groups):
        raise ComposeTagCollisionError(
            f"compose: named-group merge lost entries — expected "
            f"{len(host_groups)} host + {len(bundle_groups)} bundle = "
            f"{len(host_groups) + len(bundle_groups)} groups, got "
            f"{len(out)}. This is a compose bug (a (dim, tag) key was "
            f"overwritten); a lost group makes every downstream "
            f"by-name lookup against it a silent no-op."
        )
    return out


def _merged_mesh_selection(host_store: Any, bundle_store: Any) -> Any:
    """Merge two :class:`MeshSelectionStore` instances into one.

    ``None`` on either side falls back to the other; both ``None``
    returns ``None``.  Both populated returns a fresh store with the
    union of their entries — lossless under the same key-offset /
    probe-on-collision / count-invariant contract as
    :func:`_merged_named_groups`.
    """
    if host_store is None and bundle_store is None:
        return None
    if host_store is None:
        return bundle_store
    if bundle_store is None:
        return host_store
    from .MeshSelectionSet import MeshSelectionStore

    merged: dict = {}
    n_host = 0
    n_bundle = 0
    if hasattr(host_store, "_sets"):
        merged.update(host_store._sets)
        n_host = len(host_store._sets)
    if hasattr(bundle_store, "_sets"):
        n_bundle = len(bundle_store._sets)
        for key, info in bundle_store._sets.items():
            # Defensive collision handling (same as _merged_named_groups):
            # probe for a FREE key — never overwrite.
            if key in merged:
                d, t = key
                free_key = _next_free_group_key(merged, d, t)
                warnings.warn(
                    f"compose: mesh-selection key (dim={d}, tag={t}) "
                    f"from the composed bundle collides with existing "
                    f"selection {merged[key].get('name', '')!r} — "
                    f"re-keyed {info.get('name', '')!r} to "
                    f"(dim={free_key[0]}, tag={free_key[1]}).",
                    ComposeTagCollisionWarning,
                    stacklevel=2,
                )
                merged[free_key] = info
            else:
                merged[key] = info
    if len(merged) != n_host + n_bundle:
        raise ComposeTagCollisionError(
            f"compose: mesh-selection merge lost entries — expected "
            f"{n_host} host + {n_bundle} bundle = {n_host + n_bundle} "
            f"selections, got {len(merged)}."
        )
    if not merged:
        return None
    return MeshSelectionStore(merged)


# ---------------------------------------------------------------------------
# FILTER-warning emission (Phase 3B.2c / ADR 0038)
# ---------------------------------------------------------------------------


#: Warn-kind FILTER groups under ``/opensees/``: H5 child name →
#: human noun used in the :class:`ComposeFilterWarning` message.
#: Recorders / analysis / results are FILTER-silent and deliberately
#: absent.  Shared by the compose-time warning probe and the
#: ``compose_inspect`` ``filtered`` audit (ADR 0055 Phase 3).
_FILTER_WARN_KINDS: "tuple[tuple[str, str], ...]" = (
    ("stages", "stages"),
    ("time_series", "time-series"),
    ("patterns", "load patterns"),
)


def _filter_kind_counts(f: "Any") -> "dict[str, int]":
    """Count the warn-kind FILTER groups present in an open source H5.

    Returns ``{h5_child_name: n_children}`` for each
    :data:`_FILTER_WARN_KINDS` group present with at least one child;
    empty dict when the ``/opensees/`` zone is absent or carries no
    droppable analysis content.  Metadata-only (no bulk record reads).
    """
    counts: "dict[str, int]" = {}
    ops_zone = f["opensees"] if "opensees" in f else None
    if ops_zone is None or not hasattr(ops_zone, "keys"):
        return counts
    for child, _noun in _FILTER_WARN_KINDS:
        if child in ops_zone:
            grp = ops_zone[child]
            n = len(list(grp.keys())) if hasattr(grp, "keys") else 0
            if n > 0:
                counts[child] = n
    return counts


def _emit_filter_warnings(source_path: "str | Path", label: str) -> None:
    """Emit one :class:`ComposeFilterWarning` per FILTER kind found.

    Reads the source H5's metadata (no bulk record reads) and emits a
    user-visible warning for each FILTER-verdict record kind present
    that is *not* silent.  Per ADR 0038 §"Merge semantics":

    =============== ==================================================
    FILTER kind     Warning?
    =============== ==================================================
    stages          yes — analysis-time, not inherited
    time-series     yes
    load-patterns   yes
    recorders       silent
    analysis        silent
    results         silent
    =============== ==================================================
    """
    import h5py

    p = Path(source_path)
    if not p.exists():
        return  # caller already handled missing-file; nothing to warn about.

    try:
        with h5py.File(str(p), "r") as f:
            counts = _filter_kind_counts(f)
    except (OSError, KeyError):
        # Read errors are non-fatal for the warning probe — the merge
        # engine has already loaded the IMPORT records successfully via
        # the rewrite step.
        return
    nouns = dict(_FILTER_WARN_KINDS)
    for child, n in counts.items():
        noun = nouns[child]
        warnings.warn(
            f"module {label!r} carries {n} {noun}; "
            f"{noun} are analysis-time and not inherited "
            f"under compose. Re-declare on the host.",
            ComposeFilterWarning,
            stacklevel=3,
        )


#: Element-side neutral-zone streams that :func:`_rewrite_source_for_compose`
#: reads from the source but does not place on the bundle, so the merge
#: engine's ElementComposite rebuild carries only the host's.  Every
#: other ``ElementComposite`` / ``NodeComposite`` stream is carried
#: (ties, contacts, planes, interfaces, constraints, loads, sp, masses,
#: parts, labels) or is an ADR 0038 DISCARD verdict rebuilt on the host
#: (the module's own PartitionSet).  A stream leaves this tuple the day
#: the bundle carries it; a new uncarried stream joins it, so the drop
#: warns instead of passing silently (B2-2 / D9).  ``rebar_elements``
#: left it in AS2a (ADR 0117 D4).
_UNCARRIED_ELEMENT_STREAMS: "tuple[str, ...]" = ()


def _warn_dropped_streams(source: "FEMData", *, label: str) -> None:
    """Emit one :class:`ComposeDroppedStreamWarning` per non-empty source
    stream in :data:`_UNCARRIED_ELEMENT_STREAMS`.

    Warns iff the source carries a non-empty stream that compose does
    not carry: an empty stream stays silent, and a stream the bundle
    carries never enters the tuple.  The message names the stream and
    its record count.  Attribute access is direct (not ``getattr`` with a
    default): the stream is a public ``ElementComposite`` attribute, so a
    missing one is a contract break and must raise.
    """
    for stream in _UNCARRIED_ELEMENT_STREAMS:
        n = len(getattr(source.elements, stream))
        if n == 0:
            continue
        warnings.warn(
            f"compose(label={label!r}): module carries {n} "
            f"elements.{stream} that compose does not carry; the composed "
            f"module arrives without them. Re-declare them on the host "
            f"(for rebar_elements: g.rebar.place(..., emit_elements=True) "
            f"on the host cage), or silence with warnings.simplefilter("
            f"\"ignore\", ComposeDroppedStreamWarning).",
            ComposeDroppedStreamWarning,
            stacklevel=4,
        )


def _warn_dropped_building(source: "FEMData", *, label: str) -> None:
    """Emit one :class:`ComposeDroppedStreamWarning` if the source module
    carries a building registration (ADR 0143 Amendment 1).

    Compose and ``Assembly`` carry the host's registration only.  A
    module's levels and grid lines are not merged into it: the module is
    placed by a rotation and a translation, and two level ladders cannot
    share one strictly increasing table.  So the module's registration is
    dropped, and this says so once per module, whether or not the host has
    one.  A module without a registration stays silent.  Access is direct
    (not ``getattr`` with a default): ``building`` is a public
    :class:`FEMData` attribute, so a missing one is a contract break.
    """
    reg = source.building
    if reg is None:
        return
    warnings.warn(
        f"compose(label={label!r}): module carries a building registration "
        f"({len(reg.levels)} levels, {len(reg.grids)} grid lines) that "
        f"compose does not carry; the composed model keeps the host's "
        f"registration only (none without a host). Declare the levels and "
        f"grid lines on the host, or set them on the merged snapshot with "
        f"fem.with_building(reg); silence with warnings.simplefilter("
        f"\"ignore\", ComposeDroppedStreamWarning).",
        ComposeDroppedStreamWarning,
        stacklevel=4,
    )


# ---------------------------------------------------------------------------
# Interface-size advisory (Phase 3F.1 / ADR 0038 §"v1 scope gate")
# ---------------------------------------------------------------------------


def _count_interface_size(bundle: "_RewrittenBundle") -> int:
    """Return the count of MP-style constraint records in ``bundle``.

    Phase 3F.1 / ADR 0038 §"v1 scope gate".  The gate matrix
    (``tests/benchmarks/test_cross_rank_constraint_cost.py``) measured
    emit / parse cost as a function of an ``interface_size`` parameter
    that counts the embedded interpolation constraints in the
    fixture.  At compose time the same quantity is the count of
    constraint records carried by the rewritten bundle — each of
    those records will, at emit time, fan out across ranks per
    ADR 0027's cross-partition emission rules (``equalDOF``,
    ``rigidLink``, ``rigidDiaphragm``, ``embeddedNode``,
    ``mp_constraint_comment``), so the cost scales with the
    constraint count regardless of rank count.

    Counts the node-side + element-side constraint streams on the
    bundle.  Other interface-class proxies (interface node count, PG
    member counts) are correlated but indirect; the constraint count
    matches the gate fixture's framing exactly.
    """
    return len(bundle.node_constraints) + len(bundle.elem_constraints)


def _warn_interface_size(
    bundle: "_RewrittenBundle",
    *,
    threshold: "int | None" = None,
) -> None:
    """Emit a :class:`ComposeInterfaceSizeWarning` when ``bundle`` sits
    above the advisory threshold.

    Phase 3F.1 / ADR 0038 §"v1 scope gate".  Predicate is
    strictly-greater-than so the threshold value itself does NOT
    trip the warning — only counts that exceed it.  ``threshold=None``
    disables the warning entirely (escape hatch for callers who have
    already accepted the cost).

    Emits at most one warning per call regardless of how many
    constraint records the bundle carries.
    """
    if threshold is None:
        return
    count = _count_interface_size(bundle)
    if count <= threshold:
        return
    warnings.warn(
        f"compose(label={bundle.label!r}): module carries {count} "
        f"interface-class constraints (> {threshold}); downstream "
        f"cross-rank emit / parse cost may dominate per ADR 0038 "
        f"§\"v1 scope gate\". Consider splitting the source into "
        f"smaller modules, or silence with warnings.simplefilter("
        f"\"ignore\", ComposeInterfaceSizeWarning).",
        ComposeInterfaceSizeWarning,
        stacklevel=3,
    )
