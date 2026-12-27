"""
Labels — geometry-time entity naming via internal physical groups.
==================================================================

Accessed via ``g.labels``.  Labels are human-readable names for
geometry entities that survive slicing, boolean operations, and
the STEP round-trip.  They are backed by Gmsh physical groups
whose names carry an internal ``_label:`` prefix so they are
invisible to solver-facing code (``g.physical``, ``fem.physical``,
the OpenSees exporter).

Two-tier naming
---------------
* **Labels** (``g.labels``) — geometry-time bookkeeping.
  Created automatically when ``label=`` is passed to any
  ``g.model.geometry.add_*`` method.  Used for addressing
  entities by name during boolean ops, slicing, and Part
  composition.  NOT visible to the solver.

* **Physical groups** (``g.physical``) — solver-time naming.
  Created explicitly by the user for boundary conditions,
  materials, and loads.  Visible to ``fem.physical`` and the
  OpenSees exporter.

The user promotes a label to a physical group when they are
ready to expose it to the solver::

    # Build and slice
    g.model.geometry.add_box(0, 0, 0, 1, 1, 3, label="shaft")
    g.model.geometry.slice("shaft", axis='z', offset=1.5)

    # Promote to a solver-facing PG
    tags = g.labels.entities("shaft")
    g.physical.add_volume(tags, name="column_shaft")

Boolean safety
--------------
Both label PGs and user PGs survive every OCC boolean operation
(``fragment``, ``fuse``, ``cut``, ``intersect``).  A fragment tells
what became of every entity: see ``_shape_map.py``.  For the others two
module-level functions — :func:`snapshot_physical_groups` and
:func:`remap_physical_groups` — implement a snapshot-then-remap
pattern that the call site wraps around the OCC call.  It looks for
the faces, edges and points by their size and place, and can miss some.

Naming convention
-----------------
At the Gmsh level, a label named ``"shaft"`` is stored as a
physical group with name ``"_label:shaft"``.  The prefix is
stripped by every method on this composite so the user never
sees it.  ``g.physical`` filters OUT any PG whose name starts
with ``_label:`` so the two tiers do not interfere.
"""
from __future__ import annotations

import uuid
import warnings
import weakref
from contextlib import contextmanager
from typing import TYPE_CHECKING, Iterator

import gmsh
import numpy as np

from apeGmsh._logging import _HasLogging
from apeGmsh._types import DimTag

from ._pg_name_index import PGNameIndex

if TYPE_CHECKING:
    from apeGmsh._types import SessionProtocol as _SessionBase
    from apeGmsh._session import _SessionBase as _Session

# The internal ``_label:`` prefix predicates were RELOCATED to
# apeGmsh._kernel._label_prefix (selection-unification-v2 P1-K, HT4):
# core/Labels.py is NOT wholesale-relocatable (it eagerly ``import
# gmsh`` and hosts a gmsh-driven class), but these four helpers are
# pure ``str`` logic.  Re-exported here via a downward ``core`` ->
# ``_kernel`` edge (the intended layering direction) so the in-file
# uses below, ``from apeGmsh.core.Labels import add_prefix`` /
# ``is_label_pg`` / ``strip_prefix`` / ``LABEL_PREFIX``, and the
# byte-unchanged contract/pin tests keep resolving.  Flagged as a
# P3/P4 internal-cleanup candidate.
from apeGmsh._kernel._label_prefix import (  # noqa: F401
    LABEL_PREFIX,
    add_prefix,
    is_label_pg,
    strip_prefix,
)


# =====================================================================
# Boolean-safe PG preservation
# =====================================================================
#
# Gmsh's OCC boolean operations destroy physical group membership after
# synchronize().  For a fragment, call ``_shape_map.fragment``.  For fuse,
# cut and intersect, these two functions implement a snapshot-then-remap
# pattern that the call site must wrap around the OCC call:
#
#     snap = snapshot_physical_groups()
#     result, result_map = gmsh.model.occ.cut(obj, tool, ...)
#     gmsh.model.occ.synchronize()
#     remap_physical_groups(snap, obj + tool, result_map)
#
# Or use the context manager for simpler call sites:
#
#     with pg_preserved() as pg:
#         result, result_map = gmsh.model.occ.cut(obj, tool, ...)
#         pg.set_result(obj + tool, result_map)
# =====================================================================


# ─────────────────────────────────────────────────────────────────────
# Geometric signature matching
# ─────────────────────────────────────────────────────────────────────
#
# OCC's ``outDimTagsMap`` maps inputs to outputs at the input dim
# (volumes -> volumes for a 3D cut).  Sub-entity lineage — which
# pre-op face/edge/vertex became which post-op one — is **not**
# exposed by the gmsh Python API, so the snapshot/remap pattern alone
# cannot track sub-entities through a boolean.  The two failure modes
# from this gap were "Cannot remap (sub-topology renumbering)" and
# "is now empty" warnings for line/surface PGs after a cut.
#
# ─── Escape hatch if this approach hits its limits ──────────────────
# Gmsh's ``OCC_Internals::booleanOperator`` (gmsh source,
# ``src/geo/GModelIO_OCC.cpp``) already calls OCC's
# ``BRepAlgoAPI::Modified()/Generated()/IsDeleted()`` on every input
# shape — it just iterates top-level inputs only (no
# ``TopExp_Explorer`` descent into sub-shapes), and the builder is
# stack-local so we can't query it post-hoc.  Two paths to recover
# the real OCC sub-shape lineage if/when the geometric heuristic
# becomes the bottleneck:
#
# 1. **Upstream patch (preferred).**  ~120 LOC adding a TopExp
#    descent in each boolean ``case`` and a sidecar
#    ``OCC_Internals::_lastBooleanLineage`` exposed via
#    ``gmsh.model.occ.getLastBooleanLineage()``.  The data is
#    already computed; only the binding is missing.  File the issue
#    on gitlab.onelab.info/gmsh/gmsh with the patch sketch.
#
# 2. **pythonocc-core sidecar (fallback if upstream rejects).**
#    Run the boolean through ``pythonocc-core`` in parallel,
#    harvest ``Modified()/Generated()/IsDeleted()`` per sub-shape,
#    map back to gmsh tags via the same geometric signatures.
#    Closes the cut-interface gap (``Generated()`` returns those
#    explicitly).  Caveat: gmsh internally runs ``SimplifyResult()``
#    after every boolean (collinear-edge consolidation, coplanar-
#    face merge) which pythonocc won't see — the two BReps can
#    diverge on cleanup ops.  Mitigation: replace gmsh's boolean
#    call with pythonocc's entirely and re-import the result, OR
#    accept the divergence on the small fraction of ops where
#    simplification fires.
#
# Effort estimates: option 1 is ~8-16h if upstream accepts;
# option 2 is ~2-3 days including the dependency story.  Don't
# implement either pre-emptively — the geometric heuristic below
# handles the common case (splits, merges, simple cuts) cleanly.
#
# These helpers add a geometric fallback: capture a tag-agnostic
# signature (bbox + centroid + dim-specific orientation) for every
# PG entity pre-op, and after the boolean match each pre-op signature
# against current entities at the same dim by bidirectional
# centroid-in-bbox containment plus a direction/normal-parallel
# check.  Handles splits, simple cuts, fragments, and merges
# generically.  See the module docstring for the failure modes that
# remain (new entities introduced by the cut interface, fully-
# consumed entities, coincident-then-ambiguous geometry).

# Angular tolerance for direction/normal parallelism — cos of ~5°.
_PARALLEL_COS_TOL = 0.9962


def _model_tolerance() -> float:
    """Geometric tolerance scaled to the live model's bounding box.

    ``1e-7 * model_diag`` matches OCC's default precision setting
    and is comfortably above the floating-point noise OCC adds when
    rebuilding a BRep across a boolean.  Falls back to ``1e-6`` for
    an empty model or a getBoundingBox failure (rare; some Gmsh
    builds raise on a fresh model before any entity exists).
    """
    try:
        bb = gmsh.model.getBoundingBox(-1, -1)
        diag = max(bb[3] - bb[0], bb[4] - bb[1], bb[5] - bb[2])
        if diag > 0:
            return max(1e-9, diag * 1e-7)
    except Exception:
        pass
    return 1e-6


def _entity_signature(dim: int, tag: int) -> dict | None:
    """Compute a tag-agnostic geometric signature for an entity.

    Returns ``None`` when the entity is not in the model (caller
    must call this on a known-live tag, typically pre-op).

    Signature shape::

        {
            'bbox':      (xmin, ymin, zmin, xmax, ymax, zmax),
            'centroid':  (cx, cy, cz),
            'direction': (dx, dy, dz) | None,   # dim=1 only
            'normal':    (nx, ny, nz) | None,   # dim=2 only
            'kind':      str,                   # gmsh.model.getType
            'mass':      float | None,          # length/area/volume
        }

    ``kind`` is the OCC type name (``'Line'``, ``'Circle'``,
    ``'Plane'``, ``'Cylinder'``, ``'BSpline curve'``, etc.).
    Cheap categorical filter that rejects matches across surface
    types (a planar face cannot match a cylindrical one no matter
    how their bboxes overlap).

    ``mass`` is length for 1D, area for 2D, volume for 3D.  Used
    as a *post-match sanity check* (Σ child masses should be
    close to the parent mass under a clean split or no-op) rather
    than a per-pair rejection — preserves matches when masses
    drift slightly under OCC simplification, and surfaces a
    warning when they drift badly.
    """
    try:
        bb = gmsh.model.getBoundingBox(dim, tag)
    except Exception:
        return None
    bbox = tuple(float(v) for v in bb)

    sig: dict = {
        'bbox': bbox,
        'direction': None,
        'normal': None,
        'kind': '',
        'mass': None,
    }

    try:
        sig['kind'] = str(gmsh.model.getType(dim, tag))
    except Exception:
        sig['kind'] = ''

    if dim >= 1:
        try:
            m = gmsh.model.occ.getMass(dim, tag)
            if m is not None:
                sig['mass'] = float(m)
        except Exception:
            sig['mass'] = None

    if dim == 0:
        try:
            pos = gmsh.model.getValue(0, tag, [])
        except Exception:
            return None
        sig['centroid'] = (float(pos[0]), float(pos[1]), float(pos[2]))
        return sig

    # For dim>=1, use OCC's center of mass; fall back to bbox center
    # if the entity is degenerate enough that getCenterOfMass throws.
    try:
        com = gmsh.model.occ.getCenterOfMass(dim, tag)
        sig['centroid'] = (float(com[0]), float(com[1]), float(com[2]))
    except Exception:
        sig['centroid'] = (
            0.5 * (bbox[0] + bbox[3]),
            0.5 * (bbox[1] + bbox[4]),
            0.5 * (bbox[2] + bbox[5]),
        )

    if dim == 1:
        # Endpoint-to-endpoint direction.  Curved edges may have a
        # direction at their endpoints that doesn't match the local
        # tangent at the midpoint — for the matching rule, what
        # matters is that pre-op and post-op halves of the SAME curve
        # share the same endpoint chord direction, which they do
        # under any well-behaved OCC split.
        try:
            bnd = gmsh.model.getBoundary(
                [(1, tag)], oriented=False, recursive=False,
            )
            pts = [b for b in bnd if int(b[0]) == 0]
            if len(pts) >= 2:
                p0 = gmsh.model.getValue(0, int(pts[0][1]), [])
                p1 = gmsh.model.getValue(0, int(pts[-1][1]), [])
                d = (p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
                n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) ** 0.5
                if n > 1e-12:
                    sig['direction'] = (d[0] / n, d[1] / n, d[2] / n)
        except Exception:
            pass
    elif dim == 2:
        # Face normal at the parametric midpoint.  ``getNormal`` wants
        # a flat list of ``[u0, v0, u1, v1, ...]`` so we pass the
        # midpoint of the parameter bounds.  Some surface types
        # (trimmed, periodic) may not honour this; on failure the
        # signature leaves normal=None and the matching rule falls
        # back to bbox + centroid alone.
        try:
            pb = gmsh.model.getParametrizationBounds(2, tag)
            u_mid = 0.5 * (pb[0][0] + pb[1][0])
            v_mid = 0.5 * (pb[0][1] + pb[1][1])
            nrm = gmsh.model.getNormal(tag, [u_mid, v_mid])
            n = (
                nrm[0] * nrm[0] + nrm[1] * nrm[1] + nrm[2] * nrm[2]
            ) ** 0.5
            if n > 1e-12:
                sig['normal'] = (nrm[0] / n, nrm[1] / n, nrm[2] / n)
        except Exception:
            pass

    return sig


# The compatibility rule (bidirectional centroid-in-bbox + kind
# equality + direction/normal parallelism within ~5°) is implemented
# vectorized inside ``remap_physical_groups._geometric_match``.
# The matching axes:
#
# * Splits: child centroid lies inside parent bbox (one direction).
# * Merges: parent centroid lies inside child bbox (the other
#   direction).  Captures fuse and fragment merge-products.
# * ``kind`` (gmsh.model.getType): hard categorical filter — a
#   planar face cannot match a cylindrical one regardless of bbox
#   overlap.  Empty ``kind`` on either side skips the check (don't
#   reject when OCC didn't report a type).
# * Direction (1D) or normal (2D): cos(angle) >= ``_PARALLEL_COS_TOL``
#   when both sides have it; skipped when either is missing.


class _PGPreserver:
    """Collects boolean result info and remaps PGs on context exit."""

    __slots__ = (
        '_snap', '_input_dts', '_result_map', '_result', '_absorbed',
        '_skip_names',
    )

    def __init__(self, snap: list[dict]) -> None:
        self._snap = snap
        self._input_dts: list[DimTag] | None = None
        self._result_map: list[list[DimTag]] | None = None
        self._result: list[DimTag] | None = None
        self._absorbed = False
        self._skip_names: set[str] = set()

    def set_result(
        self,
        input_dimtags: list[DimTag],
        result_map: list[list[DimTag]],
        *,
        result: list[DimTag] | None = None,
        absorbed_into_result: bool = False,
    ) -> None:
        self._input_dts = input_dimtags
        self._result_map = result_map
        self._result = result
        self._absorbed = absorbed_into_result

    def skip(self, names: set[str] | list[str]) -> None:
        """Mark PG names to bypass during the post-op remap.

        The caller takes ownership: snapshot entries with these names
        are silently dropped (no warning, no recreate) on context
        exit.  Used by Part-side topology-rebuild hooks (e.g. DRM
        box line PGs) that re-derive these PGs from a stored
        predicate after the boolean has finished — the snapshot data
        would be stale and the standard remap can't track sub-entity
        renumbering for them anyway.
        """
        self._skip_names.update(names)


@contextmanager
def pg_preserved_identity() -> Iterator[None]:
    """Snapshot PGs on entry, recreate them on exit with the same tags.

    For OCC operations that preserve entity tags but still wipe
    physical-group membership on ``synchronize()`` — transforms
    (translate, rotate, scale, mirror), ``copy``, and the sweep ops
    (extrude, revolve) where the input entities survive unchanged.

    Use :func:`pg_preserved` instead for boolean ops, which need
    ``result_map``-driven remapping.
    """
    snap = snapshot_physical_groups()
    yield
    remap_physical_groups(snap, [], [])


@contextmanager
def pg_preserved() -> Iterator[_PGPreserver]:
    """Context manager that snapshots PGs on entry and remaps on exit.

    Usage::

        with pg_preserved() as pg:
            result, result_map = gmsh.model.occ.fragment(obj, tool, ...)
            pg.set_result(obj + tool, result_map, result=result)
        # PGs are automatically remapped here
    """
    snap = snapshot_physical_groups()
    ctx = _PGPreserver(snap)
    yield ctx
    if ctx._input_dts is not None and ctx._result_map is not None:
        remap_physical_groups(
            ctx._snap, ctx._input_dts, ctx._result_map,
            result=ctx._result,
            absorbed_into_result=ctx._absorbed,
            skip_pg_names=ctx._skip_names,
        )


def snapshot_physical_groups() -> list[dict]:
    """Capture every physical group (both ``_label:*`` and user PGs).

    Call this **before** any OCC boolean + synchronize sequence.
    Held labels (see :meth:`Labels.add`) are bound first, so the
    boolean remaps them like any other.

    Each entry carries per-entity geometric signatures
    (``entity_signatures``) so the post-op remap can fall back to
    geometric containment matching when ``outDimTagsMap`` doesn't
    cover an entity (i.e. for all sub-entities of a boolean — OCC
    doesn't expose sub-shape lineage to gmsh's Python API).

    Returns
    -------
    list[dict]
        One entry per PG: ``{'dim', 'pg_tag', 'name', 'entity_tags',
        'entity_signatures'}``.  ``entity_signatures`` is a
        ``{tag: signature}`` dict; tags whose signature could not
        be computed (zero-extent, unknown surface type) are omitted
        — the geometric fallback simply skips them.
    """
    bind_held_labels()
    snapshot: list[dict] = []
    for (dim, pg_tag), ent_tags in _physical_groups_entities().items():
        name = gmsh.model.getPhysicalName(dim, pg_tag)
        sigs: dict[int, dict] = {}
        for t in ent_tags:
            t_int = int(t)
            sig = _entity_signature(dim, t_int)
            if sig is not None:
                sigs[t_int] = sig
        snapshot.append({
            'dim':               dim,
            'pg_tag':            pg_tag,
            'name':              name,
            'entity_tags':       ent_tags,
            'entity_signatures': sigs,
        })
    return snapshot


def _physical_groups_entities() -> dict[DimTag, list[int]]:
    """``(dim, pg_tag) -> entity tags`` of every physical group.

    ``getEntitiesForPhysicalGroup`` scans every entity of the dim, so
    reading G groups one by one costs O(G * E).
    ``getPhysicalGroupsEntities`` reads them all in one scan (gmsh
    4.15 has it; a build without it takes the per-group path).
    """
    # apegmsh-lint: getattr-undefined-ok gmsh API probe, absent in older gmsh
    if hasattr(gmsh.model, 'getPhysicalGroupsEntities'):
        dts, ents = gmsh.model.getPhysicalGroupsEntities()
        return {
            (int(d), int(t)): [int(et) for _, et in es]
            for (d, t), es in zip(dts, ents)
        }
    return {
        (int(d), int(t)): [
            int(et) for et in gmsh.model.getEntitiesForPhysicalGroup(d, t)
        ]
        for d, t in gmsh.model.getPhysicalGroups()
    }


def remap_physical_groups(
    snapshot: list[dict],
    input_dimtags: list[DimTag],
    result_map: list[list[DimTag]],
    *,
    result: list[DimTag] | None = None,
    absorbed_into_result: bool = False,
    skip_pg_names: set[str] | None = None,
) -> None:
    """Recreate PGs with remapped entity tags after a boolean operation.

    Must be called **after** ``occ.synchronize()``.

    Parameters
    ----------
    snapshot
        Value returned by :func:`snapshot_physical_groups`.
    input_dimtags
        The ``obj + tool`` dimtags that were passed to the OCC boolean
        call — same ordering as ``result_map``.
    result_map
        The second return value of the OCC boolean call.  ``result_map[i]``
        lists the dimtags that ``input_dimtags[i]`` became.
    result
        The first return value of the OCC boolean call — the list of
        all surviving dimtags.  Required for the absorbed-fallback
        when ``absorbed_into_result=True``: OCC's fuse returns
        ``result_map=[[], []]`` even though the merged volume exists,
        so ``result_map`` alone cannot tell us where to remap to.
    absorbed_into_result : bool, default False
        When True, entities whose ``result_map`` entry is empty are
        remapped to the **result** entities at the same dimension
        (the material merged, so the PG should follow).  Use this
        for ``fuse`` and ``intersect``.  When False (the default,
        appropriate for ``cut``), empty mappings mean the entity was
        consumed and a warning is emitted.
    skip_pg_names : set[str], optional
        PG names whose snapshot entries should be silently dropped
        on this pass — the old PG is removed, no recreate, no
        warnings.  Used by topology-rebuild hooks (e.g. DRM box
        line PGs) that re-derive these PGs from a stored predicate
        after the boolean.  The standard remap can't track
        sub-entity renumbering for them anyway — OCC doesn't expose
        edge-level parent→child lineage.

    Notes
    -----
    * Entities in a PG that were **inputs** to the boolean are remapped
      through ``result_map``.
    * Entities that were **not** inputs are kept if they still exist in
      the model.  If they disappeared (sub-topology casualty of a
      higher-dim boolean), a warning is emitted and they are dropped.
    * If a PG becomes entirely empty, a warning is emitted and the PG
      is not recreated.
    """
    if not snapshot:
        return
    skip_set: set[str] = set(skip_pg_names) if skip_pg_names else set()

    # -- Build old-dimtag → [new-dimtags] mapping ----------------------
    dt_map: dict[DimTag, list[DimTag]] = {}
    for old_dt, new_dts in zip(input_dimtags, result_map):
        key = (int(old_dt[0]), int(old_dt[1]))
        dt_map[key] = [(int(d), int(t)) for d, t in new_dts]

    # -- Collect surviving entities per dimension (for absorbed-entity
    # fallback).  Prefer ``result`` (the first OCC return value) when
    # available because OCC's ``fuse`` leaves ``result_map`` empty
    # even when the merged entity exists in ``result``.  Fall back to
    # what ``result_map`` exposes for callers that did not pass it.
    result_by_dim: dict[int, list[int]] = {}
    source = result if result is not None else [
        dt for new_dts in result_map for dt in new_dts
    ]
    for d, t in source:
        result_by_dim.setdefault(int(d), []).append(int(t))
    for d in result_by_dim:
        result_by_dim[d] = sorted(set(result_by_dim[d]))

    # -- Current model entities (post-synchronize) ---------------------
    current_entities: set[DimTag] = set()
    for d in range(4):
        for _, t in gmsh.model.getEntities(d):
            current_entities.add((d, int(t)))

    # -- Geometric-fallback index: vectorized arrays of current-entity
    # signatures, built lazily per dim.  Two optimisations layered on
    # top of the scalar baseline:
    #
    # 1. **Transform fast path** — when ``input_dimtags`` is empty
    #    (``pg_preserved_identity`` for translate/rotate/copy), the
    #    geometric search is a guaranteed no-op (the pre-op signature
    #    won't match the post-transform geometry, and the keep-as-is
    #    branch handles tag preservation).  Skip signature build
    #    entirely.
    #
    # 2. **bbox pre-filter** — for each current entity, we always need
    #    its bbox to know if it's a candidate for any pre-op PG entity
    #    at the same dim.  Skip the expensive ``getCenterOfMass`` /
    #    ``getMass`` / ``getNormal`` calls for entities whose bbox
    #    doesn't overlap any pre-op bbox.  On a 10k-entity model with
    #    sparse PG coverage this typically skips >95% of the OCC work.
    geom_tol = _model_tolerance()
    is_boolean = bool(input_dimtags)

    # -- Untouched-survivor partition (coincident-entity fix) ----------
    # An entity that was NOT a boolean input and whose tag survived the
    # op with an *unchanged* signature (same kind + bbox + centroid
    # within tolerance) was never operated on by OCC — e.g. a standalone
    # curve that merely coincides geometrically with a genuine
    # sub-entity of an input.  Two consequences, both required to keep
    # coincident-but-distinct curves from collapsing onto each other:
    #
    #   (a) the survivor keeps its own tag verbatim instead of being
    #       re-discovered geometrically (handled in the main loop), and
    #   (b) it is excluded from the geometric-match candidate pool so a
    #       genuine sub-entity of an input can't absorb it (handled in
    #       ``_ensure_dim_indexed``).
    #
    # The signature check is what separates "OCC never touched this"
    # (keep verbatim) from "OCC split this but kept the parent tag on
    # one half" (signature changes -> still needs geometric matching).
    untouched_tags: dict[int, set[int]] = {}
    if is_boolean:
        for entry in snapshot:
            d_e = int(entry['dim'])
            pre_sigs_e = entry.get('entity_signatures', {})
            for et in entry['entity_tags']:
                if (d_e, et) in dt_map:
                    continue
                if (d_e, et) not in current_entities:
                    continue
                pre_sig = pre_sigs_e.get(et)
                if pre_sig is None:
                    continue
                cur_sig = _entity_signature(d_e, et)
                if cur_sig is None:
                    continue
                if (cur_sig.get('kind') or '') != (pre_sig.get('kind') or ''):
                    continue
                if not (
                    np.allclose(
                        cur_sig['bbox'], pre_sig['bbox'],
                        atol=geom_tol, rtol=0.0,
                    )
                    and np.allclose(
                        cur_sig['centroid'], pre_sig['centroid'],
                        atol=geom_tol, rtol=0.0,
                    )
                ):
                    continue
                untouched_tags.setdefault(d_e, set()).add(et)

    pre_bboxes_by_dim: dict[int, np.ndarray] = {}
    if is_boolean:
        for entry in snapshot:
            d_e = int(entry['dim'])
            sigs = entry.get('entity_signatures', {})
            if not sigs:
                continue
            bboxes = np.array(
                [s['bbox'] for s in sigs.values()], dtype=np.float64,
            )
            if d_e in pre_bboxes_by_dim:
                pre_bboxes_by_dim[d_e] = np.vstack(
                    [pre_bboxes_by_dim[d_e], bboxes]
                )
            else:
                pre_bboxes_by_dim[d_e] = bboxes

    current_idx: dict[int, dict | None] = {}

    def _ensure_dim_indexed(d: int) -> None:
        if d in current_idx:
            return
        if not is_boolean or d not in pre_bboxes_by_dim:
            current_idx[d] = None
            return

        pre_bboxes = pre_bboxes_by_dim[d]
        pre_mins = pre_bboxes[:, 0:3]
        pre_maxs = pre_bboxes[:, 3:6]
        # Exclude untouched survivors: an entity OCC never touched is
        # not a remap target for any other PG entity (see the
        # untouched-survivor partition above).
        untouched_for_d = untouched_tags.get(d, frozenset())

        tags_list: list[int] = []
        bboxes_list: list[tuple[float, ...]] = []
        centroids_list: list[tuple[float, float, float]] = []
        directions_list: list[tuple[float, float, float]] = []
        has_direction_list: list[bool] = []
        normals_list: list[tuple[float, float, float]] = []
        has_normal_list: list[bool] = []
        kinds_list: list[str] = []
        masses_list: list[float] = []

        for _, t in gmsh.model.getEntities(d):
            t_int = int(t)
            if t_int in untouched_for_d:
                continue
            try:
                bb = gmsh.model.getBoundingBox(d, t_int)
            except Exception:
                continue
            bbox = (
                float(bb[0]), float(bb[1]), float(bb[2]),
                float(bb[3]), float(bb[4]), float(bb[5]),
            )
            # bbox pre-filter: vectorized AABB-overlap against every
            # pre-op bbox at this dim.  Skip the full signature
            # build for non-candidates.
            cb_min = np.array(bbox[0:3]) - geom_tol
            cb_max = np.array(bbox[3:6]) + geom_tol
            overlap = (
                (cb_min <= pre_maxs) & (pre_mins <= cb_max)
            ).all(axis=1)
            if not overlap.any():
                continue

            sig = _entity_signature(d, t_int)
            if sig is None:
                continue

            tags_list.append(t_int)
            bboxes_list.append(sig['bbox'])
            centroids_list.append(sig['centroid'])
            dir_v = sig.get('direction')
            if dir_v is not None:
                directions_list.append(dir_v)
                has_direction_list.append(True)
            else:
                directions_list.append((0.0, 0.0, 0.0))
                has_direction_list.append(False)
            n_v = sig.get('normal')
            if n_v is not None:
                normals_list.append(n_v)
                has_normal_list.append(True)
            else:
                normals_list.append((0.0, 0.0, 0.0))
                has_normal_list.append(False)
            kinds_list.append(sig.get('kind', '') or '')
            m = sig.get('mass')
            masses_list.append(float(m) if m is not None else float('nan'))

        if not tags_list:
            current_idx[d] = None
            return

        current_idx[d] = {
            'tags':          np.array(tags_list, dtype=np.int64),
            'bboxes':        np.array(bboxes_list, dtype=np.float64),
            'centroids':     np.array(centroids_list, dtype=np.float64),
            'directions':    np.array(directions_list, dtype=np.float64),
            'has_direction': np.array(has_direction_list, dtype=bool),
            'normals':       np.array(normals_list, dtype=np.float64),
            'has_normal':    np.array(has_normal_list, dtype=bool),
            'kinds':         np.array(kinds_list, dtype='<U32'),
            'masses':        np.array(masses_list, dtype=np.float64),
        }

    def _geometric_match(
        dim: int, pre_sig: dict | None,
    ) -> tuple[list[int], float]:
        """Find current entities compatible with ``pre_sig``.

        Returns ``(tags, child_mass_sum)``.  The mass sum is computed
        inline to avoid a second pass through the array for the
        mass-balance check; entries whose mass is ``NaN`` (signature
        computation couldn't reach OCC) are excluded via
        ``np.nansum``.
        """
        if pre_sig is None:
            return [], 0.0
        _ensure_dim_indexed(dim)
        idx = current_idx.get(dim)
        if idx is None:
            return [], 0.0

        # ── dim 0: position-distance only ──────────────────────────
        if dim == 0:
            pre_c = np.array(pre_sig['centroid'], dtype=np.float64)
            deltas = idx['centroids'] - pre_c
            dist_sq = (deltas * deltas).sum(axis=1)
            mask = dist_sq < geom_tol * geom_tol
            if not mask.any():
                return [], 0.0
            return idx['tags'][mask].tolist(), 0.0

        # ── Bidirectional centroid-in-bbox ────────────────────────
        pre_bbox = np.asarray(pre_sig['bbox'], dtype=np.float64)
        pre_min, pre_max = pre_bbox[0:3], pre_bbox[3:6]
        pre_c = np.array(pre_sig['centroid'], dtype=np.float64)

        centroids = idx['centroids']
        bboxes = idx['bboxes']

        child_in_pre = (
            (centroids >= pre_min - geom_tol).all(axis=1)
            & (centroids <= pre_max + geom_tol).all(axis=1)
        )
        pre_in_child = (
            (pre_c >= bboxes[:, 0:3] - geom_tol).all(axis=1)
            & (pre_c <= bboxes[:, 3:6] + geom_tol).all(axis=1)
        )
        mask = child_in_pre | pre_in_child

        # ── Kind filter ───────────────────────────────────────────
        pre_kind = (pre_sig.get('kind') or '')
        if pre_kind:
            kinds = idx['kinds']
            mask &= (kinds == '') | (kinds == pre_kind)

        # ── Direction (1D) or normal (2D) parallelism ─────────────
        if dim == 1:
            pre_dir = pre_sig.get('direction')
            if pre_dir is not None:
                pre_dir_arr = np.asarray(pre_dir, dtype=np.float64)
                dots = np.abs(idx['directions'] @ pre_dir_arr)
                mask &= (
                    ~idx['has_direction'] | (dots >= _PARALLEL_COS_TOL)
                )
        elif dim == 2:
            pre_n = pre_sig.get('normal')
            if pre_n is not None:
                pre_n_arr = np.asarray(pre_n, dtype=np.float64)
                dots = np.abs(idx['normals'] @ pre_n_arr)
                mask &= (
                    ~idx['has_normal'] | (dots >= _PARALLEL_COS_TOL)
                )

        if not mask.any():
            return [], 0.0

        matched_tags = idx['tags'][mask].tolist()
        matched_masses = idx['masses'][mask]
        child_mass_sum = float(np.nansum(matched_masses))
        return matched_tags, child_mass_sum

    # Mass-balance tolerance: 5% slack absorbs OCC's BRep rebuilding
    # noise on every-day cuts while still flagging the egregious
    # "matched twice the area we should have" case that means the
    # match picked up a spurious sibling.
    _MASS_BALANCE_TOL = 0.05

    def _check_mass_balance(
        dim: int, pre_sig: dict | None, matches: list[int],
        child_mass_sum: float, pg_name: str, pre_tag: int,
    ) -> None:
        """Warn when matched-children total mass disagrees with parent.

        Validation only — never rejects a match.  Geometric matching
        can pick up a spurious sibling whose bbox happens to overlap
        the parent; the mass sum then exceeds the parent by a wide
        margin.  Conversely, a hole left by a cut (some children
        consumed) shows as a deficit — informational, since the
        ``was consumed`` warning already covers the wholly-deleted
        case but mass adds a quantitative signal for partial loss.
        """
        if pre_sig is None or not matches:
            return
        parent_mass = pre_sig.get('mass')
        if parent_mass is None or parent_mass <= 0.0:
            return
        if child_mass_sum <= 0.0:
            return
        ratio = child_mass_sum / parent_mass
        # Tolerate splits (ratio < 1 + tol) and merges where the
        # matched entity is the union of several parents (ratio
        # well above 1 is then expected from THIS parent's view).
        # Flag only an over-match by ≥ (1 + 2·tol) on a single
        # parent — that's the "false sibling" signal.
        if ratio > 1.0 + 2.0 * _MASS_BALANCE_TOL:
            warnings.warn(
                f"Physical group '{pg_name}' (dim={dim}): geometric "
                f"match for entity {pre_tag} produced children with "
                f"{ratio:.2f}× the parent mass — possible false "
                f"sibling match.  Inspect the PG before relying on "
                f"it.",
                stacklevel=3,
            )
        elif ratio < 1.0 - _MASS_BALANCE_TOL and len(matches) == 1:
            # Single match with significant mass deficit usually
            # means the entity was partly consumed — informational.
            warnings.warn(
                f"Physical group '{pg_name}' (dim={dim}): geometric "
                f"match for entity {pre_tag} recovered only "
                f"{ratio:.2f}× the parent mass — part of the entity "
                f"was consumed by the boolean.",
                stacklevel=3,
            )

    # -- Remap every PG, then replace only the ones that changed --------
    # synchronize() keeps a PG on the entities that survived it, so a
    # PG whose remapped entities equal what it holds now is already
    # right and is left alone.  The rest are removed in one call (gmsh
    # skips a missing group there) and recreated.
    current_pgs = _physical_groups_entities()
    stale: list[DimTag] = []
    recreate: list[tuple[int, list[int], str]] = []
    for entry in snapshot:
        dim = entry['dim']
        old_pg_tag = entry['pg_tag']
        name = entry['name']
        old_tags = entry['entity_tags']

        # Caller owns this PG name — they recreated it from a stored
        # predicate before this loop ran (e.g. DRM-box line PGs).
        # Skip BEFORE touching ``removePhysicalGroups``: synchronize()
        # wipes PG membership, and Gmsh may reuse the snapshot's
        # ``old_pg_tag`` for the caller's freshly-created PG —
        # blindly removing ``(dim, old_pg_tag)`` would destroy the
        # caller's work.
        if name in skip_set:
            continue

        # Remap each entity tag.
        #
        # For entities at the input dim (volumes for a 3D cut), the
        # OCC ``result_map`` gives us a precise parent→child list and
        # we use it directly.  For sub-entities (faces / edges /
        # vertices) gmsh has no equivalent map, so we fall back to a
        # geometric search by signature — *always*, even when the
        # old tag happens to still exist in ``current_entities``.
        # The reason for "always": OCC's cut can split a sub-entity
        # while keeping the parent's tag on one of the halves; if we
        # short-circuited on "old tag still alive" we'd capture that
        # half but miss its newly-tagged sibling.  The geometric
        # search picks up both pieces — the centroid of each surviving
        # half lies inside the pre-op bbox, and direction/normal
        # agreement disambiguates against unrelated parallel edges.
        pre_sigs = entry.get('entity_signatures', {})
        new_tags: list[int] = []
        for et in old_tags:
            old_dt = (dim, et)
            if old_dt in dt_map:
                # Entity was a boolean input — remap via result_map.
                mapped = [t for d, t in dt_map[old_dt] if d == dim]
                if mapped:
                    new_tags.extend(mapped)
                    continue
                if absorbed_into_result:
                    fallback = result_by_dim.get(dim, [])
                    if fallback:
                        new_tags.extend(fallback)
                        continue
                # Empty mapping at the input dim: ``outDimTagsMap``
                # is authoritative here (e.g. a cut's tool is
                # consumed, OCC returns ``[]``).  Don't run the
                # geometric fallback — for input-dim entities it
                # tends to find spurious "merge products" (the cut
                # survivor has a centroid inside the tool's bbox),
                # producing false-sibling matches at multiples of
                # the parent mass.  Trust the API; emit the
                # ``was consumed`` warning.
                warnings.warn(
                    f"Physical group '{name}' (dim={dim}): entity "
                    f"{et} was consumed by the boolean operation.",
                    stacklevel=3,
                )
                continue

            # Not a boolean input — sub-entity path.
            #
            # Fast path: when there was no boolean at all
            # (``input_dimtags`` empty -> ``pg_preserved_identity``
            # for translate/rotate/copy), tags preserve through the
            # operation and the geometric search would just waste
            # cycles computing post-transform signatures that can't
            # match the pre-op ones.  Skip straight to keep-as-is.
            if not is_boolean:
                if old_dt in current_entities:
                    new_tags.append(et)
                else:
                    warnings.warn(
                        f"Physical group '{name}' (dim={dim}): entity "
                        f"{et} was lost (entity no longer in the model "
                        f"after a non-boolean operation).",
                        stacklevel=3,
                    )
                continue

            # Untouched survivor: tag is stable and geometrically
            # unchanged — OCC never operated on it (e.g. a standalone
            # curve coincident with a genuine sub-entity of an input).
            # Keep it verbatim; geometric matching here would re-absorb
            # the coincident sibling and collapse the two PGs together.
            if et in untouched_tags.get(dim, frozenset()):
                new_tags.append(et)
                continue

            # Boolean sub-entity path.  Always go through geometric
            # matching even when the old tag is alive: OCC can split
            # a sub-entity while keeping the parent's tag on one of
            # the halves; the keep-as-is shortcut would capture that
            # half but miss the newly-tagged sibling.
            pre_sig = pre_sigs.get(et)
            geo_matches, child_mass_sum = _geometric_match(dim, pre_sig)
            if geo_matches:
                new_tags.extend(geo_matches)
                _check_mass_balance(
                    dim, pre_sig, geo_matches, child_mass_sum, name, et,
                )
            elif old_dt in current_entities:
                # Signature couldn't be computed pre-op but the tag
                # still resolves — keep it.
                new_tags.append(et)
            else:
                warnings.warn(
                    f"Physical group '{name}' (dim={dim}): entity {et} "
                    f"was lost (no geometric descendant in the post-op "
                    f"model).",
                    stacklevel=3,
                )

        new_tags = sorted(set(new_tags))
        held = current_pgs.get((dim, old_pg_tag))
        if (
            new_tags and held is not None
            and sorted(held) == new_tags
            and gmsh.model.getPhysicalName(dim, old_pg_tag) == name
        ):
            continue
        # Removed even when synchronize() already dropped it: that
        # clears the name gmsh still holds for the tag.
        stale.append((dim, old_pg_tag))
        if new_tags:
            recreate.append((dim, new_tags, name))
        elif old_tags:
            warnings.warn(
                f"Physical group '{name}' (dim={dim}) is now empty — "
                f"no geometric descendants survived the boolean.",
                stacklevel=3,
            )

    if stale:
        gmsh.model.removePhysicalGroups(stale)
    for dim, new_tags, name in recreate:
        new_pg = gmsh.model.addPhysicalGroup(dim, new_tags)
        gmsh.model.setPhysicalName(dim, new_pg, name)


# =====================================================================
# Label PG cleanup after entity removal
# =====================================================================


def cleanup_label_pgs(removed_dimtags: list[DimTag]) -> None:
    """Remove deleted entity tags from label PGs.

    Call after ``occ.remove()`` + ``synchronize()`` when the caller
    knows exactly which entities were deleted.  Drops any label PG
    that becomes empty after the cleanup.

    Only touches ``_label:*`` PGs — user-facing PGs are left alone
    because the caller may want different semantics there.
    """
    if not removed_dimtags:
        return
    removed_set = {(int(d), int(t)) for d, t in removed_dimtags}
    for dim, pg_tag in list(gmsh.model.getPhysicalGroups()):
        name = gmsh.model.getPhysicalName(dim, pg_tag)
        if not is_label_pg(name):
            continue
        ent_tags = list(gmsh.model.getEntitiesForPhysicalGroup(dim, pg_tag))
        new_tags = [int(t) for t in ent_tags if (dim, int(t)) not in removed_set]
        if len(new_tags) == len(ent_tags):
            continue  # nothing changed
        # Gmsh raises bare Exception — can't narrow the catch.
        try:
            gmsh.model.removePhysicalGroups([(dim, pg_tag)])
        except Exception:
            pass
        if new_tags:
            new_pg = gmsh.model.addPhysicalGroup(dim, new_tags)
            gmsh.model.setPhysicalName(dim, new_pg, name)


def reconcile_label_pgs() -> None:
    """Remove stale entity tags from ALL label PGs.

    Walks every ``_label:*`` PG and drops any tag whose entity no
    longer exists in the Gmsh model.  Use this after operations
    like ``removeAllDuplicates()`` that renumber entities without
    providing a result map.
    """
    current: set[DimTag] = set()
    for d in range(4):
        for _, t in gmsh.model.getEntities(d):
            current.add((d, int(t)))

    for dim, pg_tag in list(gmsh.model.getPhysicalGroups()):
        name = gmsh.model.getPhysicalName(dim, pg_tag)
        if not is_label_pg(name):
            continue
        ent_tags = list(gmsh.model.getEntitiesForPhysicalGroup(dim, pg_tag))
        new_tags = [int(t) for t in ent_tags if (dim, int(t)) in current]
        if len(new_tags) == len(ent_tags):
            continue  # nothing changed
        # Gmsh raises bare Exception — can't narrow the catch.
        try:
            gmsh.model.removePhysicalGroups([(dim, pg_tag)])
        except Exception:
            pass
        if new_tags:
            new_pg = gmsh.model.addPhysicalGroup(dim, new_tags)
            gmsh.model.setPhysicalName(dim, new_pg, name)


# ---------------------------------------------------------------------
# Held labels: a label on entities created with ``sync=False``
# ---------------------------------------------------------------------
#
# A physical group can only name entities the gmsh model already knows,
# and an OCC entity reaches the model at the next ``synchronize``.  A
# label asked for before that is held on its ``Labels`` and bound at the
# next synchronising apeGmsh call: ``g.model.sync()``, a label query,
# a boolean / transform (``snapshot_physical_groups``), ``generate`` and
# ``get_fem_data``.  Before, gmsh dropped it without a word.

_HOLDERS: "weakref.WeakSet[Labels]" = weakref.WeakSet()


def _is_bound(dim: int, tag: int) -> bool:
    """True when the gmsh model knows entity ``(dim, tag)``.

    ``getType`` raises for an entity OCC holds but the model does not
    yet; gmsh prints that as an error, so the terminal is muted for the
    probe.
    """
    terminal = gmsh.option.getNumber("General.Terminal")
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        gmsh.model.getType(int(dim), int(tag))
        return True
    except Exception:
        return False
    finally:
        gmsh.option.setNumber("General.Terminal", terminal)


#: gmsh model attribute naming the ``Labels`` whose held labels belong to
#: that model.  gmsh names models, and names repeat (every unnamed
#: session's model is ``''``, as is gmsh's default model), so the model a
#: label was held in is told by this mark, never by its name.  It is set
#: on the first held label and removed once all are bound, so a session
#: that never holds one (``sync=True``) never carries it.
_HELD_MARK = "apeGmsh.heldLabels"


def _current_mark() -> list[str]:
    """The current model's ``_HELD_MARK``, ``[]`` when it has none.

    Read through ``getAttributeNames`` first: in gmsh 4.15
    ``getAttribute`` on a missing name creates an empty entry, which a
    ``.msh`` write then saves as a section of its own.
    """
    if _HELD_MARK not in gmsh.model.getAttributeNames():
        return []
    return list(gmsh.model.getAttribute(_HELD_MARK))


def bind_held_labels() -> None:
    """Bind the held labels of the session whose model is current.

    ``_HOLDERS`` spans every session in the process, but a held tag
    means an entity of its own session's model: each holder binds only
    while that model is the current gmsh model (``Labels._bind_held``),
    so a nested session's call never binds another session's labels.
    """
    for labels in list(_HOLDERS):
        labels._bind_held()


def _still_held(session: "_SessionBase | _Session") -> list[str]:
    """Names of the labels ``session`` holds after a bind attempt."""
    names: set[str] = set()
    for labels in list(_HOLDERS):
        if labels._parent is session:
            names.update(name for _, name in labels._held)
    return sorted(names)


def sync_held_labels(session: "_SessionBase") -> None:
    """``g.model.sync()``: bind held labels; warn for the session's own
    labels it cannot bind because another session's model is current."""
    bind_held_labels()
    names = _still_held(session)
    if names:
        warnings.warn(
            f"g.model.sync() did not bind labels {names} of session "
            f"{session.name!r}: they were asked for with sync=False and "
            f"the current gmsh model is another session's, whose entities "
            f"carry the same tags.  They stay held; call g.model.sync() "
            f"before beginning another session.",
            stacklevel=3,
        )


def release_held_labels(session: "_Session") -> None:
    """At ``session.end()``: bind the session's held labels, or warn.

    A label still held after the bind is one whose model was not the
    current gmsh model when the session ended (another session's was),
    so it cannot be created and is dropped with a warning naming it.
    """
    bind_held_labels()
    names = _still_held(session)
    if not names:
        return
    for labels in list(_HOLDERS):
        if labels._parent is session:
            labels._held = {}
            _HOLDERS.discard(labels)
    warnings.warn(
        f"Labels {names} of session {session.name!r} were asked for with "
        f"sync=False and are dropped: when the session ended, the current "
        f"gmsh model was another session's, so they could not be bound.  "
        f"Call g.model.sync() before beginning another session.",
        stacklevel=3,
    )


class Labels(_HasLogging):
    """Geometry-time entity naming composite (``g.labels``).

    Backed by Gmsh physical groups with an internal ``_label:``
    prefix.  See the module docstring for the two-tier naming
    architecture.
    """

    _log_prefix = "Labels"

    # H5-safe counterpart quoted when a query is refused on a
    # chain-phase session — labels snapshot onto the broker as a
    # LabelSet, not as the PhysicalGroupSet the default text names.
    _H5_ALTERNATIVE = (
        "fem.nodes.labels / fem.elements.labels (LabelSet), where "
        "fem = g.mesh.queries.get_fem_data()"
    )

    def __init__(self, parent: "_SessionBase") -> None:
        self._parent = parent
        # (dim, name) -> tags of labels asked for before their entities
        # were synchronised; bound by ``_bind_held``.
        self._held: dict[tuple[int, str], list[int]] = {}
        # This composite's mark (``_HELD_MARK``) on the model it holds in.
        self._mark = uuid.uuid4().hex
        # ``_label:`` name -> {dim: pg_tag}; every lookup is checked
        # against gmsh (the rule is in core/_pg_name_index.py).
        self._index = PGNameIndex(is_label_pg)
        # (dim, pg_tag) -> entity tags, read once by ``_bulk_entities``.
        self._bulk: dict[DimTag, list[int]] | None = None

    def _find(self, name: str) -> dict[int, int]:
        """``{dim: pg_tag}`` of label *name* (no prefix), empty if none."""
        return self._index.lookup(add_prefix(name))

    def _require_kernel(self, verb: str) -> None:
        """Refuse a query that would read the absent gmsh kernel."""
        from ._compose_errors import raise_if_no_live_kernel
        raise_if_no_live_kernel(
            self._parent, verb, alternative=self._H5_ALTERNATIVE,
        )
        self._bind_held()

    def _owns_current_model(self) -> bool:
        """True when the current gmsh model is the one this composite
        holds labels in: it carries this composite's ``_HELD_MARK``.

        The mark, not the model's name, says so: names repeat (an
        unnamed session's model shares ``''`` with gmsh's default one).
        """
        return (
            self._parent.is_active
            and _current_mark() == [self._mark]
        )

    def _bind_held(self) -> None:
        """Synchronise once and create every held label.

        Only while this session's model is the current gmsh model: the
        held tags name entities of that model, and the same tags exist
        in any other.  A held tag the model no longer has when the label
        is bound (the entity was removed or consumed first) is reported,
        never dropped silently.  Each label leaves ``_held`` only once
        it is bound, so an error part-way loses none of the rest.
        """
        if not self._held or not self._owns_current_model():
            return
        from ._compose_errors import chain_phase_guard
        chain_phase_guard(self._parent, "g.labels (binding labels held from sync=False)")
        gmsh.model.occ.synchronize()
        for key in list(self._held):
            dim, name = key
            tags = self._held[key]
            live = [t for t in tags if _is_bound(dim, t)]
            gone = sorted(set(tags) - set(live))
            if gone:
                warnings.warn(
                    f"Label {name!r} (dim={dim}): entities {gone} were "
                    f"created with sync=False and no longer exist when "
                    f"the label is bound, so the label does not cover "
                    f"them.  Synchronise (g.model.sync()) before removing "
                    f"or consuming them.",
                    stacklevel=3,
                )
            if live:
                self._add_bound(dim, live, name, record=False)
            del self._held[key]
        _HOLDERS.discard(self)
        gmsh.model.removeAttribute(_HELD_MARK)

    # ------------------------------------------------------------------
    # Create / update
    # ------------------------------------------------------------------

    def add(self, dim: int, tags: list[int], name: str) -> int:
        """Create a label for the given entities.

        If a label with the same name and dimension already exists,
        the tags are **merged** into the existing PG rather than
        creating a duplicate.

        Parameters
        ----------
        dim : int
            Entity dimension (0–3).
        tags : list[int]
            Entity tags to label.
        name : str
            Human-readable label name (without prefix).

        Returns
        -------
        int
            The Gmsh physical-group tag backing this label, or ``0``
            when any of *tags* is not synchronised yet (an entity made
            with ``sync=False``): the label is then held and created at
            the next ``g.model.sync()``, label query, boolean /
            transform, ``generate`` or ``get_fem_data``.

        Raises
        ------
        ValueError
            If *tags* is empty or *name* is empty (#1364).  Before,
            an empty *tags* registered nothing and returned silently.
        """
        # Phase 3B.2d / ADR 0038 — labels round-trip via the
        # FEMData broker; mutating them post-extraction would diverge
        # the broker from gmsh.
        from ._compose_errors import chain_phase_guard
        chain_phase_guard(self._parent, f"g.labels.add({name!r})")
        # Refuse before any gmsh call, so a refused add leaves no PG
        # behind; an empty label would otherwise register nothing.
        if not strip_prefix(name):
            raise ValueError(
                f"g.labels.add(dim={dim}, name={name!r}): a label needs "
                f"a non-empty name."
            )
        tags = [int(t) for t in tags]
        if not tags:
            raise ValueError(
                f"g.labels.add(dim={dim}, tags=[], name={name!r}): no "
                f"entities to label, so the label would not exist.  Check "
                f"the selection or query that produced the tags."
            )
        if not all(_is_bound(dim, t) for t in tags):
            # Entities created with sync=False: the model does not know
            # them yet, and gmsh would drop the group silently.  Hold the
            # label until the next synchronising apeGmsh call, marking
            # the model it is held in (``_HELD_MARK``).
            mark = _current_mark()
            if mark != [self._mark]:
                if mark or self._held:
                    raise RuntimeError(
                        f"g.labels.add({name!r}) on entities made with "
                        f"sync=False: the current gmsh model is not the one "
                        f"this session holds labels in (another session's "
                        f"model is current), so the label cannot be held "
                        f"for the right entities.  Call g.model.sync() "
                        f"before beginning another session."
                    )
                gmsh.model.setAttribute(_HELD_MARK, [self._mark])
            first = (dim, name) not in self._held
            self._held.setdefault((dim, name), []).extend(tags)
            _HOLDERS.add(self)
            if first:
                from apeGmsh._internal.provenance import capture
                capture(self._parent, "neutral", "labels", name)
            self._log(f"add({name!r}, dim={dim}, tags={tags}) held until sync")
            return 0
        # Held labels are bound first, so a merge keeps the call order.
        self._bind_held()
        return self._add_bound(dim, tags, name)

    def _add_bound(
        self, dim: int, tags: list[int], name: str, *, record: bool = True,
    ) -> int:
        """``add`` on entities the gmsh model knows (``record``: capture
        the provenance record of a new label)."""
        prefixed = add_prefix(name)

        found = self._index.lookup(prefixed)

        # Check if this label already exists at this dim — merge
        # rather than duplicate.
        existing_tag = found.get(dim)
        if existing_tag is not None:
            existing_ents = list(
                gmsh.model.getEntitiesForPhysicalGroup(dim, existing_tag)
            )
            new_tags = set(int(t) for t in tags)
            truly_new = new_tags - set(existing_ents)
            if truly_new:
                warnings.warn(
                    f"Label {name!r} (dim={dim}) already exists with "
                    f"{len(existing_ents)} entity(ies). Merging "
                    f"{len(truly_new)} new tag(s) into it. If this is "
                    f"unintentional, use a different label name.",
                    stacklevel=4,
                )
            merged = sorted(set(existing_ents) | new_tags)
            gmsh.model.removePhysicalGroups([(dim, existing_tag)])
            self._index.drop(dim, existing_tag)
            pg_tag = gmsh.model.addPhysicalGroup(dim, merged)
            gmsh.model.setPhysicalName(dim, pg_tag, prefixed)
            self._index.note(dim, pg_tag)
            self._log(f"add({name!r}, dim={dim}) merged into pg_tag={pg_tag}")
            return pg_tag

        # Check if the same label name exists at a DIFFERENT dim —
        # warn about cross-dim shadowing.
        for other_dim in range(4):
            if other_dim == dim:
                continue
            if other_dim in found:
                warnings.warn(
                    f"Label {name!r} already exists at dim={other_dim}, "
                    f"now also being created at dim={dim}. This may "
                    f"cause ambiguous lookups when dim= is not specified.",
                    stacklevel=4,
                )
                break

        pg_tag = gmsh.model.addPhysicalGroup(dim, [int(t) for t in tags])
        gmsh.model.setPhysicalName(dim, pg_tag, prefixed)
        self._index.note(dim, pg_tag)
        self._log(f"add({name!r}, dim={dim}, tags={tags}) -> pg_tag={pg_tag}")
        # ADR 0112 D3: the label's creation is its declaration.  A merge
        # into an existing label (above) keeps the creating record; a held
        # label recorded when it was held.
        if record:
            from apeGmsh._internal.provenance import capture
            capture(self._parent, "neutral", "labels", name)
        return pg_tag

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def entities(self, name: str, *, dim: int | None = None) -> list[int]:
        """Return entity tags for a label.

        Parameters
        ----------
        name : str
            Label name (without prefix).
        dim : int, optional
            Restrict to a single dimension.  When None, searches
            all dimensions.  If the label exists at exactly one
            dimension, returns those entities.  If it exists at
            multiple dimensions, raises ``ValueError`` asking the
            caller to specify ``dim=``.

        Returns
        -------
        list[int]
            Entity tags.

        Raises
        ------
        KeyError
            When no label with this name exists.
        ValueError
            When ``dim=None`` and the label exists at multiple
            dimensions.
        """
        self._require_kernel(f"g.labels.entities({name!r})")
        found = self._find(name)

        if dim is not None:
            # Direct lookup at a specific dimension
            if dim in found:
                return [
                    int(t)
                    for t in gmsh.model.getEntitiesForPhysicalGroup(
                        dim, found[dim],
                    )
                ]
            available = self.get_all()
            raise KeyError(
                f"no label {name!r} found at dim={dim}. "
                f"Available labels: {available}"
            )

        # dim=None — search all dimensions, require unambiguous match
        matches = sorted(found.items())  # (pg_dim, pg_tag)

        if not matches:
            available = self.get_all()
            raise KeyError(
                f"no label {name!r} found. Available labels: {available}"
            )

        if len(matches) == 1:
            pg_dim, pg_tag = matches[0]
            return [
                int(t)
                for t in gmsh.model.getEntitiesForPhysicalGroup(
                    pg_dim, pg_tag,
                )
            ]

        dims_found = sorted(set(d for d, _ in matches))
        raise ValueError(
            f"Label {name!r} exists at multiple dimensions "
            f"{dims_found}. Specify dim= to disambiguate, e.g. "
            f"g.labels.entities({name!r}, dim={dims_found[-1]})"
        )

    def get_all(self, *, dim: int = -1) -> list[str]:
        """Return all label names (without prefix).

        Parameters
        ----------
        dim : int, default -1
            Filter by dimension.  ``-1`` returns all dimensions.
        """
        self._require_kernel("g.labels.get_all()")
        names: list[str] = []
        for d, t in gmsh.model.getPhysicalGroups(dim):
            pg_name = gmsh.model.getPhysicalName(d, t)
            if is_label_pg(pg_name):
                names.append(strip_prefix(pg_name))
        return sorted(set(names))

    def summary(self):
        """DataFrame describing every label in the model.

        Mirrors :meth:`PhysicalGroups.summary` but returns only the
        internal label PGs (with the ``_label:`` prefix stripped).

        Returns
        -------
        pd.DataFrame  indexed by ``(dim, pg_tag)`` with columns
        ``name``, ``n_entities``, ``entity_tags``.
        """
        self._require_kernel("g.labels.summary()")
        import pandas as pd
        rows: list[dict] = []
        for d, t in gmsh.model.getPhysicalGroups():
            pg_name = gmsh.model.getPhysicalName(d, t)
            if not is_label_pg(pg_name):
                continue
            entities = gmsh.model.getEntitiesForPhysicalGroup(d, t)
            rows.append({
                'dim'        : d,
                'pg_tag'     : t,
                'name'       : strip_prefix(pg_name),
                'n_entities' : len(entities),
                'entity_tags': ", ".join(str(x) for x in entities),
            })
        if not rows:
            return pd.DataFrame(
                columns=['dim', 'pg_tag', 'name', 'n_entities', 'entity_tags']
            )
        return (
            pd.DataFrame(rows)
            .set_index(['dim', 'pg_tag'])
            .sort_index()
        )

    def _entities_by_dim(self, name: str) -> dict[int, list[int]]:
        """``{dim: entity tags}`` of label *name*, empty if none.

        One index lookup for every dim, where ``has(dim=d)`` then
        ``entities(dim=d)`` per dim costs two lookups for each.
        """
        self._require_kernel(f"g.labels.entities({name!r})")
        found = sorted(self._find(name).items())
        if self._bulk is not None:
            return {d: list(self._bulk.get((d, pg), [])) for d, pg in found}
        return {
            d: [int(t) for t in gmsh.model.getEntitiesForPhysicalGroup(d, pg)]
            for d, pg in found
        }

    @contextmanager
    def _bulk_entities(self) -> Iterator[None]:
        """Serve ``_entities_by_dim`` from one read of every group.

        ``getEntitiesForPhysicalGroup`` scans every entity of the dim,
        so resolving L label names one by one costs O(L * E).  Inside
        this block the group contents come from one
        ``getPhysicalGroupsEntities`` taken on entry; the group tags
        still come from the checked index.  Only for a stretch that
        writes no physical group, such as resolving a list of refs.
        """
        if self._bulk is not None:
            yield
            return
        self._require_kernel("g.labels.entities()")
        self._bulk = _physical_groups_entities()
        try:
            yield
        finally:
            self._bulk = None

    def has(self, name: str, *, dim: int | None = None) -> bool:
        """Return True if a label with this name exists."""
        # Guarded ahead of the delegation so the message names has(),
        # not the entities() call underneath it.
        self._require_kernel(f"g.labels.has({name!r})")
        found = self._find(name)
        if dim is not None:
            return dim in found
        if len(found) > 1:
            self.entities(name)     # raises the multi-dim ValueError
        return bool(found)

    # ------------------------------------------------------------------
    # Remove / rename
    # ------------------------------------------------------------------

    def remove(self, name: str, *, dim: int | None = None) -> None:
        """Delete a label (and its backing physical group).

        Parameters
        ----------
        name : str
            Label name (without prefix).
        dim : int, optional
            Restrict to a single dimension.  When None, removes the
            label at **all** dimensions where it exists.

        Raises
        ------
        KeyError
            When no label with this name exists.
        """
        # Frozen post-extraction for the same reason as add(): the
        # broker's LabelSet is a snapshot, so deleting the backing PG
        # here would leave the two disagreeing about what exists.
        from ._compose_errors import chain_phase_guard
        chain_phase_guard(self._parent, f"g.labels.remove({name!r})")
        self._bind_held()
        dims = [dim] if dim is not None else [0, 1, 2, 3]
        removed = False
        for d in dims:
            # Until none is left: a duplicate-named PG at d surfaces on
            # the next lookup, as the old scan removed every match.
            while (pg_tag := self._find(name).get(d)) is not None:
                gmsh.model.removePhysicalGroups([(d, pg_tag)])
                self._index.drop(d, pg_tag)
                removed = True
        if not removed:
            raise KeyError(
                f"no label {name!r} found"
                + (f" at dim={dim}" if dim is not None else "")
                + f". Available labels: {self.get_all()}"
            )
        self._log(f"remove({name!r}, dim={dim})")

    def rename(self, old_name: str, new_name: str, *, dim: int | None = None) -> None:
        """Rename a label in place, preserving its entity membership.

        Parameters
        ----------
        old_name : str
            Current label name (without prefix).
        new_name : str
            New label name (without prefix).
        dim : int, optional
            Restrict to a single dimension.  When None, renames the
            label at **all** dimensions where it exists.

        Raises
        ------
        KeyError
            When no label with *old_name* exists.
        ValueError
            When a label *new_name* already exists at a dim being
            renamed.  Nothing is renamed at any dim: merging two labels
            is not what ``rename`` does.
        """
        from ._compose_errors import chain_phase_guard
        chain_phase_guard(
            self._parent, f"g.labels.rename({old_name!r} -> {new_name!r})",
        )
        self._bind_held()
        new_prefixed = add_prefix(new_name)
        dims = [dim] if dim is not None else [0, 1, 2, 3]
        if add_prefix(old_name) != new_prefixed:
            # Checked for every dim before any group is touched: gmsh
            # keeps one group per name and dim, so the recreated group
            # would lose its name to the one already there.
            old_dims, new_dims = self._find(old_name), self._find(new_name)
            clash = [d for d in dims if d in old_dims and d in new_dims]
            if clash:
                raise ValueError(
                    f"cannot rename label {old_name!r} to {new_name!r}: "
                    f"label {new_name!r} already exists at dim={clash[0]}"
                    + (f" (and dims {clash[1:]})" if len(clash) > 1 else "")
                    + ". Remove it first, or pick another name."
                )
        renamed = False
        for d in dims:
            if add_prefix(old_name) == new_prefixed:
                # Nothing to move; the loop below would re-find the
                # group it just recreated under the same name forever.
                renamed = renamed or d in self._find(old_name)
                continue
            while (pg_tag := self._find(old_name).get(d)) is not None:
                # Read entities, remove old PG, create new one
                ent_tags = list(
                    gmsh.model.getEntitiesForPhysicalGroup(d, pg_tag)
                )
                gmsh.model.removePhysicalGroups([(d, pg_tag)])
                self._index.drop(d, pg_tag)
                new_pg = gmsh.model.addPhysicalGroup(d, [int(t) for t in ent_tags])
                gmsh.model.setPhysicalName(d, new_pg, new_prefixed)
                self._index.note(d, new_pg)
                renamed = True
        if not renamed:
            raise KeyError(
                f"no label {old_name!r} found"
                + (f" at dim={dim}" if dim is not None else "")
                + f". Available labels: {self.get_all()}"
            )
        self._log(f"rename({old_name!r} -> {new_name!r}, dim={dim})")
        # ADR 0112 D3: the new name is declared here.
        from apeGmsh._internal.provenance import capture
        capture(self._parent, "neutral", "labels", new_name)

    # ------------------------------------------------------------------
    # Promote to physical group
    # ------------------------------------------------------------------

    def promote_to_physical(
        self,
        label_name: str,
        *,
        pg_name: str | None = None,
        dim: int | None = None,
    ) -> int:
        """Copy a label's entities into a solver-facing physical group.

        The label remains intact — this is a **copy**, not a move.
        The new PG is visible to ``g.physical``, ``fem.physical``,
        and the OpenSees exporter.

        The write goes through :meth:`g.physical.add
        <apeGmsh.mesh.PhysicalGroups.PhysicalGroups.add>`, so it carries
        the same upsert contract: when a PG named *pg_name* already
        exists at the label's dimension, the label's entities are
        **merged** into it (union) and its tag is returned; promoting
        several labels into one name builds one group.  A *pg_name*
        held by a PG at another dimension raises ``ValueError``.
        Before #1332 a second promotion into an existing name created
        a new PG whose name gmsh refused to duplicate, so the entities
        landed in an unnamed group that no ``pg=`` consumer could see.

        Parameters
        ----------
        label_name : str
            Label to promote.
        pg_name : str, optional
            Name for the physical group.  Defaults to the label name
            (without prefix).
        dim : int, optional
            Dimension to promote.  Required when the label exists
            at multiple dimensions.

        Returns
        -------
        int
            Physical-group tag: the existing PG's when merged, else
            the new one's.

        Raises
        ------
        ValueError
            If *pg_name* already names a PG at a different dimension,
            or carries the reserved ``_label:`` prefix.
        """
        # Creates a solver-facing PG, so it is a PG mutation and frozen
        # on the same terms as g.physical.add().  Guarded ahead of the
        # entities() read below so a chain-phase caller gets the
        # mutation message rather than the query one.
        from ._compose_errors import chain_phase_guard
        chain_phase_guard(
            self._parent, f"g.labels.promote_to_physical({label_name!r})",
        )
        out_name = pg_name or label_name
        # Refused here, before any gmsh write, so the message names
        # the pg_name= knob.  physical.add() refuses it too.
        if is_label_pg(out_name):
            raise ValueError(
                f"g.labels.promote_to_physical({label_name!r}, "
                f"pg_name={out_name!r}): names starting with "
                f"{LABEL_PREFIX!r} are reserved for labels.  Pass a "
                f"pg_name= without that prefix."
            )
        tags = self.entities(label_name, dim=dim)

        # Resolve the dim from the label's PG
        resolved_dim = dim
        if resolved_dim is None:
            resolved_dim = max(self._find(label_name), default=None)
        if resolved_dim is None:
            raise KeyError(f"label {label_name!r} not found")

        # A PG name maps to one dimension.  physical.add() refuses the
        # cross-dim reuse too, but its message cannot name pg_name=,
        # the knob a promote caller turns.
        physical = self._parent.physical
        held_at = [
            d for d in (0, 1, 2, 3)
            if d != resolved_dim and physical.get_tag(d, out_name) is not None
        ]
        if held_at:
            raise ValueError(
                f"g.labels.promote_to_physical({label_name!r}): the "
                f"physical group {out_name!r} already exists at "
                f"dim={held_at[0]}, but label {label_name!r} is at "
                f"dim={resolved_dim}.  A physical-group name maps to one "
                f"dimension; pass a distinct pg_name=."
            )

        # Through g.physical.add, never a raw addPhysicalGroup: add()
        # upserts an existing name at this dim, and gmsh silently
        # leaves a second PG of the same name unnamed (#1332).
        # ``_parent.physical`` is in the Composite Parent Contract
        # (apeGmsh/_session.py).
        pg_tag = physical.add(resolved_dim, tags, name=out_name)
        self._log(
            f"promote_to_physical({label_name!r}) -> "
            f"PG {out_name!r} (dim={resolved_dim}, {len(tags)} entities)"
        )
        # ADR 0112 D3: this creates a physical group without passing
        # through g.physical.add, so it captures the same path.
        from apeGmsh._internal.provenance import capture
        capture(self._parent, "neutral", "physical_groups", out_name)
        return pg_tag

    def reverse_map(self, *, dim: int = -1) -> dict[DimTag, str]:
        """Build a ``(dim, tag) -> label_name`` reverse lookup.

        Useful when callers need to find labels for many entities at
        once without repeated ``entities()`` calls.

        Parameters
        ----------
        dim : int, default -1
            Filter by dimension.  ``-1`` returns all dimensions.
        """
        self._require_kernel("g.labels.reverse_map()")
        result: dict[DimTag, str] = {}
        for d, pg_tag in gmsh.model.getPhysicalGroups(dim):
            pg_name = gmsh.model.getPhysicalName(d, pg_tag)
            if not is_label_pg(pg_name):
                continue
            name = strip_prefix(pg_name)
            for t in gmsh.model.getEntitiesForPhysicalGroup(d, pg_tag):
                result[(int(d), int(t))] = name
        return result

    def _names_by_entity(self) -> dict[DimTag, list[str]]:
        """``(dim, tag) -> every label holding it``, in one pass.

        :meth:`labels_for_entity` for many entities at once: that one
        lists every label per call.
        """
        self._require_kernel("g.labels.labels_for_entity()")
        result: dict[DimTag, list[str]] = {}
        for d, pg_tag in gmsh.model.getPhysicalGroups():
            pg_name = gmsh.model.getPhysicalName(d, pg_tag)
            if not is_label_pg(pg_name):
                continue
            name = strip_prefix(pg_name)
            for t in gmsh.model.getEntitiesForPhysicalGroup(d, pg_tag):
                result.setdefault((int(d), int(t)), []).append(name)
        return result

    def labels_for_entity(self, dim: int, tag: int) -> list[str]:
        """Return all label names that contain the given entity."""
        self._require_kernel("g.labels.labels_for_entity()")
        names: list[str] = []
        for d, pg_tag in gmsh.model.getPhysicalGroups(dim):
            pg_name = gmsh.model.getPhysicalName(d, pg_tag)
            if not is_label_pg(pg_name):
                continue
            ent_tags = gmsh.model.getEntitiesForPhysicalGroup(d, pg_tag)
            if tag in ent_tags:
                names.append(strip_prefix(pg_name))
        return names

    def __repr__(self) -> str:
        # Reports the no-kernel case rather than raising: __repr__ runs
        # in debuggers, logging and pytest output, where an exception
        # would mask whatever is actually being inspected.  Checked
        # before the try/except so a chain-phase session is not
        # mislabelled "session closed" — it was never open.
        from ._compose_errors import is_kernelless_session
        if is_kernelless_session(self._parent):
            return "Labels(no live gmsh kernel — from_h5 session)"
        try:
            labels = self.get_all()
            return f"Labels({len(labels)} labels: {labels[:5]}{'...' if len(labels) > 5 else ''})"
        except Exception:
            return "Labels(session closed)"
