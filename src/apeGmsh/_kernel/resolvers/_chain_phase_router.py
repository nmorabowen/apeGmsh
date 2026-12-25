"""Chain-phase routing helpers — Phase 3B.2d / Compose v1.1-A.

When a session is in *chain phase* (``g._fem is not None``) the broker
is canonical and the legacy "store def → re-extract on next
get_fem_data()" pattern is broken: chain-phase ``get_fem_data()`` short-
circuits to the cached FEMData and never re-resolves the def lists.

This module provides the bridge: given a session whose latest broker
snapshot is ``g._fem``, plus a freshly-built definition (``BCDef`` /
``PointMassDef`` / ``EqualDOFDef`` / etc.), it resolves the def against
the FEMData via :class:`FEMDataSource` and returns a new :class:`FEMData`
with the resulting records appended via the broker's ``with_*``
transforms.

Scope
-----
The chain-phase router covers def types whose resolution can be answered
out of the broker without a live gmsh session:

* ``BCDef`` → one :class:`SPRecord` per restrained DOF per node.
* ``PointMassDef`` → one :class:`MassRecord` per resolved node.
* ``PointLoadDef`` → one :class:`NodalLoadRecord` per resolved node.

Plus the node-only interface-bridging constraints (Compose v1.1-A):

* ``EqualDOFDef`` → one :class:`NodePairRecord` per co-located pair.
* ``RigidLinkDef`` → one :class:`NodePairRecord` per slave node.
* ``RigidDiaphragmDef`` → one :class:`NodeGroupRecord`.

These use :class:`FEMDataSource.nodes_for` to resolve master/slave
labels into node-id sets, then run the same pure-Python
:class:`~apeGmsh._kernel.resolvers._constraint_resolver.ConstraintResolver`
the build-phase path uses.  No gmsh state required.

Embedded (Compose v1.1-A.2 / ADR 0041)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``EmbeddedDef`` joined the chain-phase router in v1.1-A.2 via the new
:meth:`FEMDataSource.host_subelements_for` element-side query.  The
branch resolves the host to virtual sub-tet rows, gathers embedded
nodes, drops coincident corners, and runs the same pure-numpy
:meth:`ConstraintResolver.resolve_embedded` the build-phase path
uses.  Output ``InterpolationRecord`` rows land on
``fem.elements.constraints`` via ``with_constraint(record)``.

Building declarations (ADR 0143 S2b)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``g.building``'s ``Levels`` and ``GridLine`` resolve against nothing:
the branch adds them to ``fem.building`` through
:func:`~apeGmsh._kernel.building.snapshot_registration`, so a
``from_h5`` session can add grid lines (or the levels) to the
registration its file carries, refused with the reason the verb gives.
A live session does not route them (:func:`try_chain_phase_route`): its
next extraction stamps the composite's declarations.

Tied contact (Compose v1.1-A.2 PR B / ADR 0041)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``TiedContactDef`` joined the chain-phase router in v1.1-A.2 PR B via
the new :meth:`FEMDataSource.boundary_faces_for` element-side query.
The branch resolves master and slave surface labels to face-
connectivity arrays (filtering the broker's dim=2 ElementGroups by
node-ownership per ADR 0041 §"Decision 5"), pulls the master/slave
node sets via :meth:`FEMDataSource.nodes_for`, and runs the same
pure-numpy :meth:`ConstraintResolver.resolve_tied_contact` the
build-phase path uses.  Output ``SurfaceCouplingRecord`` lands on
``fem.elements.constraints`` via ``with_constraint(record)``.

Per ADR 0041 §"Decision 5", chain phase does NOT synthesize face
connectivity from volume elements — when the broker has no dim=2
ElementGroups, :meth:`boundary_faces_for` raises ``ValueError`` with
the documented "re-extract with `dim=None`" remedy.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from apeGmsh.mesh.FEMData import FEMData


class _UnroutableTarget(TypeError):
    """A def target shape the chain-phase router deliberately does not
    cover (mesh-selection sentinels, ``(dim, tag)`` element targets, …).

    Raised only by :func:`_resolve_target_to_node_ids` so that
    :func:`try_chain_phase_route` can distinguish the documented
    fall-through from a *real* ``TypeError`` bug inside
    :func:`route_def_to_fem` — the latter now propagates instead of
    being silently converted into a bump-counter fallback.
    """


def try_chain_phase_route(session, defn) -> bool:
    """Composite-side entry point: try routing ``defn`` against ``session._fem``.

    Returns ``True`` when the def was successfully resolved + applied to
    ``session._fem`` (which is replaced with a new snapshot in place);
    returns ``False`` when ``defn``'s shape exceeds this minimum-viable
    router's coverage or the session is in build phase (``_fem is None``).
    The caller falls back to the bump-counter pattern in the False case.

    Strictness (silent-failures slice 2)
    ------------------------------------
    Leniency is only sound when a *later* resolution exists.  In a LIVE
    session (gmsh running, ``_fem`` merely a cache) a failed route falls
    back to the bump-counter: the next ``get_fem_data()`` re-extracts
    and the build-phase resolvers fail loud there.  In a ``from_h5`` /
    compose chain session (``session._fem_from_h5``) there is no gmsh
    and never another extraction — a def the router cannot apply would
    be silently dropped forever.  So when ``_fem_from_h5`` is set:

    * ``KeyError`` from name resolution propagates (the name can never
      be created later);
    * an unrouted def kind / unroutable target raises
      :class:`~apeGmsh.core._compose_errors.ChainPhaseError` naming the
      def type and the remedy.

    In live sessions the old swallow is kept for ``KeyError`` and the
    documented :class:`_UnroutableTarget` fall-through; any other
    ``TypeError`` is a router bug and propagates in both modes.
    """
    fem = getattr(session, "_fem", None)
    if fem is None:
        return False
    strict = bool(getattr(session, "_fem_from_h5", False))
    if not strict and _is_building_declaration(defn):
        # A live session's cached registration is a copy of g.building's
        # stores, which the next extraction stamps afresh; after clear()
        # it still holds the cleared ladder, so adding to it would refuse
        # a new one.  The bump-counter fallback is the whole contract here.
        return False
    try:
        new_fem = route_def_to_fem(fem, defn)
    except _UnroutableTarget as exc:
        if strict:
            raise _chain_phase_error(
                f"{type(defn).__name__} has a target shape the chain-"
                f"phase router does not support ({exc}); in a "
                f"from_h5/compose session it would be silently dropped "
                f"— declare it in the source session before saving, or "
                f"pass a label / physical-group name."
            ) from exc
        return False
    except KeyError:
        if strict:
            # No later extraction exists to resolve the name — a
            # swallowed KeyError here is a permanent silent no-op.
            raise
        return False
    if new_fem is None:
        if strict:
            raise _chain_phase_error(
                f"{type(defn).__name__} cannot be applied in a chain-"
                f"phase (from_h5/compose) session — the chain-phase "
                f"router does not cover this def kind, and with no gmsh "
                f"state there is no later extraction to resolve it: the "
                f"def would be silently dropped.  Declare it in the "
                f"source part session before saving instead."
            )
        return False
    session._fem = new_fem
    # Mark the cache fresh so the next ``get_fem_data()`` returns the
    # updated snapshot without an extraction attempt (the broker is
    # already in sync via the ``with_*`` transform).
    if hasattr(session, "_mark_fem_fresh"):
        session._mark_fem_fresh()
    return True


def _is_building_declaration(defn) -> bool:
    """``defn`` is a ``g.building`` declaration (ADR 0143 S2b)."""
    from ..building import GridLine, Levels

    return isinstance(defn, (Levels, GridLine))


def _chain_phase_error(message: str):
    """Build a ``ChainPhaseError`` (lazy import — ``core`` imports this
    ``_kernel`` module, so the reverse import must stay function-local)."""
    from apeGmsh.core._compose_errors import ChainPhaseError

    return ChainPhaseError(message)


def route_def_to_fem(fem: "FEMData", defn) -> "FEMData | None":
    """Try to resolve ``defn`` directly into ``fem`` via ``with_*``.

    Returns a new :class:`FEMData` with the records appended on
    success; returns ``None`` when ``defn``'s shape needs geometry-
    aware reduction this router does not cover yet (the caller falls
    back to the bump-counter pattern).

    No exceptions escape — resolution failures (e.g. unknown target
    name) propagate as :class:`KeyError` from the underlying source
    adapter; type-mismatch falls through as ``None``.
    """
    from apeGmsh._kernel.defs.constraints import (
        BCDef,
        DistributingCouplingDef,
        EmbeddedDef,
        EqualDOFDef,
        EqualDOFMixedDef,
        KinematicCouplingDef,
        PenaltyDef,
        RigidBodyDef,
        RigidDiaphragmDef,
        RigidLinkDef,
        TieDef,
        TiedContactDef,
    )
    from apeGmsh._kernel.defs.masses import PointMassDef
    from apeGmsh._kernel.defs.loads import PointLoadDef
    from apeGmsh._kernel.records._loads import (
        NodalLoadRecord,
        SPRecord,
    )
    from apeGmsh._kernel.records._masses import MassRecord
    from ._source import FEMDataSource
    from ..building import GridLine, Levels, snapshot_registration

    # ── Levels / GridLine → fem.building (ADR 0143 S2b) ───────────
    # Added to the registration the snapshot carries (a from_h5 session
    # adds to the one its file stored), every rule checked whole; a
    # refusal raises BuildingError, never a fall-through.
    if isinstance(defn, (Levels, GridLine)):
        return fem.with_building(snapshot_registration(fem, [defn]))

    source = FEMDataSource(fem)

    # ── BCDef → SPRecord ──────────────────────────────────────────
    if isinstance(defn, BCDef):
        node_ids = _resolve_target_to_node_ids(source, defn.target)
        new_fem = fem
        for nid in sorted(node_ids):
            for d_idx, mask in enumerate(defn.dofs):
                if mask != 1:
                    continue
                rec = SPRecord(
                    name=defn.name,
                    node_id=int(nid),
                    dof=d_idx + 1,
                    value=0.0,
                    is_homogeneous=True,
                )
                new_fem = new_fem.with_load(rec)
        return new_fem

    # ── PointMassDef → MassRecord ────────────────────────────────
    if isinstance(defn, PointMassDef):
        node_ids = _resolve_target_to_node_ids(source, defn.target)
        rot = defn.rotational or (0.0, 0.0, 0.0)
        dofs = defn.dofs or [1, 2, 3]
        mass_by_dof = {d: defn.mass for d in dofs}
        new_fem = fem
        for nid in sorted(node_ids):
            translational = tuple(
                float(mass_by_dof.get(i + 1, 0.0)) for i in range(3)
            )
            mass6 = (
                translational[0], translational[1], translational[2],
                float(rot[0]), float(rot[1]), float(rot[2]),
            )
            rec = MassRecord(
                name=defn.name,
                node_id=int(nid),
                mass=mass6,
            )
            new_fem = new_fem.with_mass(rec)
        return new_fem

    # ── PointLoadDef → NodalLoadRecord ───────────────────────────
    if isinstance(defn, PointLoadDef):
        node_ids = _resolve_target_to_node_ids(source, defn.target)
        f = defn.force_xyz
        m = defn.moment_xyz
        force_xyz = (
            (float(f[0]), float(f[1]), float(f[2]))
            if f is not None and any(abs(float(v)) > 0.0 for v in f)
            else None
        )
        moment_xyz = (
            (float(m[0]), float(m[1]), float(m[2]))
            if m is not None and any(abs(float(v)) > 0.0 for v in m)
            else None
        )
        if force_xyz is None and moment_xyz is None:
            # Zero load — nothing to apply.
            return fem
        new_fem = fem
        for nid in sorted(node_ids):
            rec = NodalLoadRecord(
                pattern=defn.pattern,
                name=defn.name,
                node_id=int(nid),
                force_xyz=force_xyz,
                moment_xyz=moment_xyz,
                source=defn.kind,
            )
            new_fem = new_fem.with_load(rec)
        return new_fem

    # ── EqualDOFDef → NodePairRecord ──────────────────────────────
    # NB EqualDOFMixedDef is NOT an EqualDOFDef subclass — check it first
    # so the symmetric branch doesn't shadow it (it would, were it a sub).
    if isinstance(defn, EqualDOFMixedDef):
        return _route_equal_dof_mixed(fem, source, defn)

    if isinstance(defn, EqualDOFDef):
        return _route_equal_dof(fem, source, defn)

    # ── RigidLinkDef → NodePairRecord ─────────────────────────────
    if isinstance(defn, RigidLinkDef):
        return _route_rigid_link(fem, source, defn)

    # ── PenaltyDef → NodePairRecord ───────────────────────────────
    if isinstance(defn, PenaltyDef):
        return _route_penalty(fem, source, defn)

    # ── RigidDiaphragmDef → NodeGroupRecord ───────────────────────
    if isinstance(defn, RigidDiaphragmDef):
        return _route_rigid_diaphragm(fem, source, defn)

    # ── EmbeddedDef → InterpolationRecord(s) (Compose v1.1-A.2) ───
    if isinstance(defn, EmbeddedDef):
        return _route_embedded(fem, source, defn)

    # ── TiedContactDef → SurfaceCouplingRecord (v1.1-A.2 PR B) ────
    if isinstance(defn, TiedContactDef):
        return _route_tied_contact(fem, source, defn)

    # ── TieDef → InterpolationRecord(s) (PG-constraints follow-on) ─
    if isinstance(defn, TieDef):
        return _route_tie(fem, source, defn)

    # ── KinematicCouplingDef / RigidBodyDef → NodeGroupRecord ─────
    if isinstance(defn, (KinematicCouplingDef, RigidBodyDef)):
        return _route_kinematic_coupling(fem, source, defn)

    # ── DistributingCouplingDef → InterpolationRecord (RBE3) ──────
    if isinstance(defn, DistributingCouplingDef):
        return _route_distributing(fem, source, defn)

    # ── Unsupported def shape ─────────────────────────────────────
    return None


def _route_equal_dof(fem: "FEMData", source, defn) -> "FEMData":
    """Resolve ``EqualDOFDef`` against ``fem`` and append node-pair records.

    Build-phase parity — uses the same
    :class:`~apeGmsh._kernel.resolvers._constraint_resolver.ConstraintResolver`
    that the meshed path uses; only the master/slave node sets come
    from :meth:`FEMDataSource.nodes_for` rather than from
    ``g.parts.build_node_map``.
    """
    from apeGmsh._kernel.resolvers._constraint_resolver import (
        ConstraintResolver,
    )

    master_nodes = {
        int(t) for t in source.nodes_for(defn.master_label)
    }
    slave_nodes = {
        int(t) for t in source.nodes_for(defn.slave_label)
    }
    resolver = _build_resolver(fem, ConstraintResolver)
    records = resolver.resolve_equal_dof(defn, master_nodes, slave_nodes)
    if getattr(defn, "axis", None) is not None:
        tied = {
            int(n) for r in (getattr(fem.nodes, "constraints", None) or ())
            if getattr(r, "kind", None) == "equal_dof"
            for n in (r.master_node, r.slave_node)
        }
        shared = sorted({
            n for r in records for n in (int(r.master_node), int(r.slave_node))
        } & tied)
        if shared:
            raise ValueError(
                f"g.constraints.periodic({defn.master_label!r}, "
                f"{defn.slave_label!r}): nodes {shared[:5]} are already "
                f"tied by an earlier equal_dof; periodic ties that meet are "
                f"merged only when declared before the first get_fem_data."
            )
    new_fem = fem
    for rec in records:
        new_fem = new_fem.with_constraint(rec)
    return new_fem


def _route_equal_dof_mixed(fem: "FEMData", source, defn) -> "FEMData":
    """Resolve ``EqualDOFMixedDef`` against ``fem`` and append node-pair records.

    Mirrors :func:`_route_equal_dof` exactly — same co-location matching
    via the shared :class:`ConstraintResolver` — only the resolve method
    differs (``resolve_equal_dof_mixed`` carries the RDOF/CDOF couples).
    """
    from apeGmsh._kernel.resolvers._constraint_resolver import (
        ConstraintResolver,
    )

    master_nodes = {
        int(t) for t in source.nodes_for(defn.master_label)
    }
    slave_nodes = {
        int(t) for t in source.nodes_for(defn.slave_label)
    }
    resolver = _build_resolver(fem, ConstraintResolver)
    records = resolver.resolve_equal_dof_mixed(defn, master_nodes, slave_nodes)
    new_fem = fem
    for rec in records:
        new_fem = new_fem.with_constraint(rec)
    return new_fem


def _route_rigid_link(fem: "FEMData", source, defn) -> "FEMData":
    """Resolve ``RigidLinkDef`` against ``fem`` and append node-pair records."""
    from apeGmsh._kernel.resolvers._constraint_resolver import (
        ConstraintResolver,
    )

    master_nodes = {
        int(t) for t in source.nodes_for(defn.master_label)
    }
    slave_nodes = {
        int(t) for t in source.nodes_for(defn.slave_label)
    }
    resolver = _build_resolver(fem, ConstraintResolver)
    records = resolver.resolve_rigid_link(defn, master_nodes, slave_nodes)
    new_fem = fem
    for rec in records:
        new_fem = new_fem.with_constraint(rec)
    return new_fem


def _route_penalty(fem: "FEMData", source, defn) -> "FEMData":
    """Resolve ``PenaltyDef`` against ``fem`` and append node-pair records.

    Mirrors :func:`_route_equal_dof` — same co-location matching via the
    shared :class:`ConstraintResolver`; only ``resolve_penalty`` differs
    (it carries the penalty stiffness onto the record).
    """
    from apeGmsh._kernel.resolvers._constraint_resolver import (
        ConstraintResolver,
    )

    master_nodes = {
        int(t) for t in source.nodes_for(defn.master_label)
    }
    slave_nodes = {
        int(t) for t in source.nodes_for(defn.slave_label)
    }
    resolver = _build_resolver(fem, ConstraintResolver)
    records = resolver.resolve_penalty(defn, master_nodes, slave_nodes)
    new_fem = fem
    for rec in records:
        new_fem = new_fem.with_constraint(rec)
    return new_fem


def _route_rigid_diaphragm(fem: "FEMData", source, defn) -> "FEMData":
    """Resolve ``RigidDiaphragmDef`` against ``fem`` and append a group record.

    Mirrors :meth:`ConstraintsComposite._resolve_diaphragm` — the
    diaphragm gathers ``master_label`` ∪ ``slave_label`` nodes and
    filters by plane proximity inside the resolver.
    """
    from apeGmsh._kernel.resolvers._constraint_resolver import (
        ConstraintResolver,
    )

    m = {int(t) for t in source.nodes_for(defn.master_label)}
    s = {int(t) for t in source.nodes_for(defn.slave_label)}
    all_in = m | s
    resolver = _build_resolver(fem, ConstraintResolver)
    # The resolver refuses a plane with no master or no slave, so every
    # record here has both.
    record = resolver.resolve_rigid_diaphragm(defn, all_in, master_nodes=m)
    return fem.with_constraint(record)


def _route_embedded(fem: "FEMData", source, defn) -> "FEMData":
    """Resolve ``EmbeddedDef`` against ``fem`` and append interpolation records.

    Mirrors :meth:`ConstraintsComposite._resolve_embedded` over the
    chain-phase ``FEMDataSource``: pulls Kuhn-decomposed sub-tets via
    :meth:`FEMDataSource.host_subelements_for`, gathers embedded node
    ids via :meth:`FEMDataSource.nodes_for`, drops embedded nodes that
    are nodes of the host elements (already rigidly attached via shared
    connectivity), then runs
    :meth:`ConstraintResolver.resolve_embedded` — the same pure-numpy
    resolver the build-phase path uses.

    Returns the ``fem`` unchanged, with a warning, when no embedded node
    survives that filter (no records to append).  Resolver-side
    fail-louds (e.g. a slave node lying outside every host element)
    propagate as :class:`ValueError` — chain-phase callers see the
    same errors the build path raises.
    """
    from apeGmsh._kernel.resolvers._constraint_resolver import (
        ConstraintResolver,
        not_host_nodes,
    )

    # Host sub-elements via the FEMDataSource Phase 2 method.  Raises
    # KeyError for an unknown target — propagates to
    # try_chain_phase_route, where the bump-counter fallback would
    # have masked it before v1.1-A.2.  We keep the KeyError path
    # consistent with the rest of the router (resolution failures
    # surface only at extraction time).
    host_elems = source.host_subelements_for(defn.master_label)

    # Embedded nodes via the node-side resolution.  ``nodes_for``
    # raises KeyError on unknown targets — same propagation contract.
    embedded_nodes = {
        int(t) for t in source.nodes_for(defn.slave_label)
    }
    if not embedded_nodes:
        # Nothing to embed.  Skip cleanly — mirrors the build-phase
        # contract where an empty embedded set is silent (the build
        # path raises on no nodes from gmsh, but in chain phase the
        # broker would have raised in nodes_for already).
        return fem

    # Drop embedded nodes that are nodes of the host — they're
    # already rigidly attached via shared connectivity.  Build-phase
    # parity: ``_resolve_embedded`` does the same dedup at
    # ConstraintsComposite.py.
    embedded_nodes = not_host_nodes(
        defn, embedded_nodes, source._nodes_from_element_ids(
            source._element_ids_for_target(defn.master_label)))
    if not embedded_nodes:
        # Nothing to resolve, no records to append, fem unchanged.
        return fem

    resolver = _build_resolver(fem, ConstraintResolver)
    records = resolver.resolve_embedded(defn, host_elems, embedded_nodes)
    new_fem = fem
    for rec in records:
        new_fem = new_fem.with_constraint(rec)
    return new_fem


def _route_tied_contact(fem: "FEMData", source, defn) -> "FEMData":
    """Resolve ``TiedContactDef`` against ``fem`` and append a surface record.

    Mirrors :meth:`ConstraintsComposite._resolve_face_both` over the
    chain-phase ``FEMDataSource``: pulls master + slave face
    connectivity via :meth:`FEMDataSource.boundary_faces_for` (which
    filters the broker's dim=2 ElementGroups by node-ownership per
    ADR 0041 §"Decision 5"), gathers master and slave node sets via
    :meth:`FEMDataSource.nodes_for`, and runs
    :meth:`ConstraintResolver.resolve_tied_contact` — the same pure-
    numpy resolver the build-phase path uses.

    Fail-loud (silent-failures slice 2): an empty resolved interface
    (zero master faces after the node filter, or an empty
    :class:`SurfaceCouplingRecord`) raises :class:`ValueError` — a tie
    that bonds nothing while the model still solves is the
    converged-but-wrong outcome this program exists to kill.  An empty
    record is never appended (the phantom-record guard stays).

    Resolution failures (e.g. an unknown master / slave label) raise
    :class:`KeyError` from :meth:`boundary_faces_for` /
    :meth:`nodes_for`; :func:`try_chain_phase_route` swallows those
    only in LIVE sessions (re-extraction resolves them later) and
    re-raises in from_h5/compose sessions.  Broker-shape failures (no
    dim=2 groups, mixed surface element types) raise
    :class:`ValueError` from :meth:`boundary_faces_for`; those always
    propagate, per ADR 0041 §"Decision 5".
    """
    from apeGmsh._kernel.resolvers._constraint_resolver import (
        ConstraintResolver,
    )

    # Master + slave face connectivity from the broker's dim=2 groups.
    # KeyError on unknown name; ValueError on no-dim=2-groups (both
    # propagate — KeyError is swallowed upstream).
    master_face_conn = source.boundary_faces_for(defn.master_label)
    slave_face_conn = source.boundary_faces_for(defn.slave_label)

    # Fail-loud (silent-failures slice 2): an empty interface means the
    # tie bonds nothing while the model still solves.  ValueError is
    # deliberately not swallowed by try_chain_phase_route.
    if master_face_conn.size == 0:
        raise ValueError(
            f"tied_contact {defn.name or ''!s}: master label "
            f"{defn.master_label!r} resolved to zero surface faces in "
            f"the chain head — nothing to project onto, the interface "
            f"would bond nothing."
        )

    # Master + slave node sets (full Tier 1 → 2 walk).  KeyError on
    # unknown name — propagated.
    master_nodes = {
        int(t) for t in source.nodes_for(defn.master_label)
    }
    slave_nodes = {
        int(t) for t in source.nodes_for(defn.slave_label)
    }

    resolver = _build_resolver(fem, ConstraintResolver)
    record = resolver.resolve_tied_contact(
        defn, master_face_conn, slave_face_conn,
        master_nodes, slave_nodes,
    )

    # An empty record (no slave interpolation records produced) means
    # nothing was tied — fail loud instead of appending nothing (the
    # phantom-record guard stays: we never append an empty record).
    if not record.slave_records:
        raise ValueError(
            f"tied_contact {defn.name or ''!s}: resolved 0 slave "
            f"records — no node of {defn.slave_label!r} projects onto "
            f"{defn.master_label!r} within tolerance={defn.tolerance} "
            f"— the interface would bond nothing.  Check the tolerance "
            f"against the interface gap and that the labels name the "
            f"two touching surfaces."
        )
    return fem.with_constraint(record)


def _require_nodes(source, label, kind, role) -> set:
    """Resolve a label to a NON-EMPTY node set — fail loud.

    The chain-phase node resolvers (``resolve_kinematic_coupling`` /
    ``resolve_distributing``) fall back to the *global* closest node when
    handed an empty candidate set, which would silently bind the
    constraint to an arbitrary node.  Guard against that here, mirroring
    the build-phase ``_resolve_nodes`` fail-loud.  The ``ValueError``
    propagates through :func:`try_chain_phase_route` (which only swallows
    ``KeyError``/``TypeError``) so an empty target is a hard error, not a
    silent no-op.
    """
    nodes = {int(t) for t in source.nodes_for(label)}
    if not nodes:
        raise ValueError(
            f"{kind}: {role} label {label!r} resolved to zero nodes in "
            f"the FEMData chain head — cannot bind the constraint.")
    return nodes


def _route_tie(fem: "FEMData", source, defn) -> "FEMData":
    """Resolve ``TieDef`` against ``fem`` and append interpolation records.

    Non-matching mesh tie: each slave node is projected onto the master
    surface's faces (the broker's dim=2 ElementGroups, via
    :meth:`FEMDataSource.boundary_faces_for`) and interpolated through the
    face shape functions — the same pure-numpy ``resolve_tie`` the
    build-phase path uses.  Mirrors :func:`_route_tied_contact`, but the
    slave side is a node set rather than a surface.

    Fail-loud (silent-failures slice 2): a tie that resolves ZERO
    records leaves the slave side completely unattached while the model
    still solves — the converged-but-wrong outcome this program exists
    to kill.  Zero master faces raises :class:`ValueError` here (a more
    specific message than the resolver could give); the zero-projected
    / partial-projection guards live in
    :meth:`ConstraintResolver.resolve_tie` — the shared choke point of
    the build-phase and chain-phase tie / tied_contact routes.
    ``ValueError`` is deliberately never swallowed by
    :func:`try_chain_phase_route`.
    """
    from apeGmsh._kernel.resolvers._constraint_resolver import (
        ConstraintResolver,
    )

    master_faces = source.boundary_faces_for(defn.master_label)

    # ── method="mortar" (ADR 0086): face-face integral tie ─────────
    # Both sides come from the broker's dim=2 groups (the TiedContactDef
    # pattern). The mortar kernel is fail-loud end to end — every
    # degenerate case raises MortarTieError (a ValueError, which
    # try_chain_phase_route does NOT swallow), so a mortar tie can
    # never silently resolve to nothing in chain phase.
    if getattr(defn, "method", "collocation") == "mortar":
        if master_faces.size == 0:
            raise ValueError(
                f"TieDef(method='mortar'): master label "
                f"{defn.master_label!r} resolved to zero surface faces "
                f"in the FEMData chain head — cannot integrate the tie."
            )
        slave_faces = source.boundary_faces_for(defn.slave_label)
        if slave_faces.size == 0:
            raise ValueError(
                f"TieDef(method='mortar'): slave label "
                f"{defn.slave_label!r} resolved to zero surface faces "
                f"in the FEMData chain head — cannot integrate the tie."
            )
        resolver = _build_resolver(fem, ConstraintResolver)
        records = resolver.resolve_tie_mortar(defn, master_faces, slave_faces)
        new_fem = fem
        for rec in records:
            new_fem = new_fem.with_constraint(rec)
        return new_fem

    if master_faces.size == 0:
        raise ValueError(
            f"tie {defn.name or ''!s}: master label "
            f"{defn.master_label!r} resolved to zero surface faces in "
            f"the chain head (the broker's dim=2 groups contain no face "
            f"fully owned by its node set) — nothing to project onto, "
            f"the slave side would be left unattached."
        )
    slave_nodes = _require_nodes(source, defn.slave_label, "TieDef", "slave")

    resolver = _build_resolver(fem, ConstraintResolver)
    records = resolver.resolve_tie(defn, master_faces, slave_nodes)
    new_fem = fem
    for rec in records:
        new_fem = new_fem.with_constraint(rec)
    return new_fem


def _route_kinematic_coupling(fem: "FEMData", source, defn) -> "FEMData":
    """Resolve ``KinematicCouplingDef`` / ``RigidBodyDef`` → NodeGroupRecord.

    RBE2 (kinematic coupling) / rigid body: the master reference node
    rigidly drives the slave node set.  Uses the same
    ``resolve_kinematic_coupling`` the build path uses; only the node
    sets come from :meth:`FEMDataSource.nodes_for`.  Guards the phantom-
    record case (no slaves survive) like :func:`_route_rigid_diaphragm`.
    """
    from apeGmsh._kernel.resolvers._constraint_resolver import (
        ConstraintResolver,
    )

    kind = type(defn).__name__
    master_nodes = _require_nodes(source, defn.master_label, kind, "master")
    slave_nodes = _require_nodes(source, defn.slave_label, kind, "slave")

    resolver = _build_resolver(fem, ConstraintResolver)
    record = resolver.resolve_kinematic_coupling(
        defn, master_nodes, slave_nodes)
    if not record.slave_nodes:
        return fem
    return fem.with_constraint(record)


def _route_distributing(fem: "FEMData", source, defn) -> "FEMData":
    """Resolve ``DistributingCouplingDef`` → InterpolationRecord (RBE3).

    Distributes a reference load over a deformable node set.
    ``weighting="area"`` additionally needs the slave surface's face
    connectivity for the tributary-area accumulation — pulled from the
    broker's dim=2 ElementGroups via
    :meth:`FEMDataSource.boundary_faces_for`, mirroring the build-phase
    ``_resolve_distributing``.  A ``ValueError`` from ``boundary_faces_for``
    (no dim=2 groups) propagates as the documented hard error.
    """
    from apeGmsh._kernel.resolvers._constraint_resolver import (
        ConstraintResolver,
    )

    kind = type(defn).__name__
    master_nodes = _require_nodes(source, defn.master_label, kind, "master")
    slave_nodes = _require_nodes(source, defn.slave_label, kind, "slave")

    slave_face_conn = None
    if getattr(defn, "weighting", "uniform") in ("area", "footprint"):
        slave_face_conn = source.boundary_faces_for(defn.slave_label)

    resolver = _build_resolver(fem, ConstraintResolver)
    record = resolver.resolve_distributing(
        defn, master_nodes, slave_nodes, slave_face_conn=slave_face_conn)
    return fem.with_constraint(record)


def _build_resolver(fem: "FEMData", resolver_cls):
    """Build a :class:`ConstraintResolver` from FEMData arrays.

    The resolver only needs ``node_tags`` + ``node_coords`` for the
    three node-only constraint paths (no element connectivity).  Pass
    them in directly so we avoid the cost of materialising the full
    element table from the broker.
    """
    return resolver_cls(
        node_tags=np.asarray(fem.nodes.ids, dtype=np.int64),
        node_coords=np.asarray(fem.nodes.coords, dtype=np.float64),
    )


def _resolve_target_to_node_ids(source, target) -> np.ndarray:
    """Coerce a ``target`` field (str, int, list of ...) to int64 ids.

    Strings route through :meth:`FEMDataSource.nodes_for`; raw ints
    (or lists thereof) are taken at face value.  This is intentionally
    narrow — defs with mesh-selection sentinels, ``(dim, tag)`` lists,
    or other complex targets fall through to ``None`` at the caller.
    """
    if isinstance(target, str):
        return source.nodes_for(target)
    if isinstance(target, int):
        return np.array([int(target)], dtype=np.int64)
    if isinstance(target, (list, tuple)):
        ints: list[int] = []
        for x in target:
            if isinstance(x, int):
                ints.append(int(x))
            elif (
                isinstance(x, tuple) and len(x) == 2
                and all(isinstance(y, int) for y in x)
            ):
                # (dim, tag) — for nodes only (dim=0).  Otherwise we
                # do not have enough info to resolve here; let the
                # caller fall back to bump-counter.
                d, t = x
                if d == 0:
                    ints.append(int(t))
                else:
                    raise _UnroutableTarget(
                        f"chain-phase routing: (dim, tag) target with "
                        f"dim={d} requires element-connectivity walk "
                        f"not yet wired in chain phase."
                    )
            else:
                raise _UnroutableTarget(
                    f"chain-phase routing: unsupported target element "
                    f"{x!r} (type {type(x).__name__})."
                )
        return np.array(sorted(set(ints)), dtype=np.int64)
    raise _UnroutableTarget(
        f"chain-phase routing: unsupported target type "
        f"{type(target).__name__}; pass a label/PG name (str), a bare "
        f"node id (int), or a list of those."
    )
