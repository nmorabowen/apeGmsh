"""
Stage 2 — :class:`ConstraintResolver`.

Converts geometry-level :mod:`constraint definitions
<apeGmsh._kernel.defs.constraints>` into concrete
:mod:`records <apeGmsh.mesh.records._constraints>` by attaching
mesh data (node tags, coordinates, connectivity) and running the
appropriate geometric search / projection per constraint kind.

The resolver works with raw NumPy arrays and is solver-agnostic —
nothing in here imports Gmsh or OpenSees.
"""

from __future__ import annotations

import warnings
from itertools import chain
from typing import Iterable, Iterator, Sequence

import numpy as np
from numpy import ndarray

from apeGmsh._kernel.defs.constraints import (
    ConstraintDef,
    DistributingCouplingDef,
    EqualDOFDef,
    EqualDOFMixedDef,
    KinematicCouplingDef,
    NodeToSurfaceDef,
    NodeToSurfaceSpringDef,
    PenaltyDef,
    RigidBodyDef,
    RigidDiaphragmDef,
    RigidLinkDef,
    TieDef,
    TiedContactDef,
)
from apeGmsh._kernel.records._constraints import (
    InterpolationRecord,
    NodeGroupRecord,
    NodePairRecord,
    NodeToSurfaceRecord,
    SurfaceCouplingRecord,
)
from apeGmsh._kernel.records._kinds import ConstraintKind

from ._geom import (
    SHAPE_FUNCTIONS,
    _SpatialIndex,
    _is_inside_parametric,
    _project_point_to_face,
)


def _barycentric_tri3(
    p: ndarray,
    corners: ndarray,
) -> tuple[ndarray, float | None, ndarray]:
    """Barycentric coordinates of *p* in a tri3 with 3D *corners*.

    Returns ``(weights, excess, parametric)`` where ``weights`` are
    the three shape-function values summing to 1, ``excess`` is
    ``-min(weight)`` (0 when p is inside; positive when outside), and
    ``parametric`` is ``(v, w)`` corresponding to corners 1 and 2.

    Projects the point onto the triangle plane (handles embedded
    nodes that are slightly off-plane in 2D meshes).
    """
    A, B, C = corners[0], corners[1], corners[2]
    v0 = B - A
    v1 = C - A
    v2 = p - A
    d00 = float(np.dot(v0, v0))
    d01 = float(np.dot(v0, v1))
    d11 = float(np.dot(v1, v1))
    d20 = float(np.dot(v2, v0))
    d21 = float(np.dot(v2, v1))
    denom = d00 * d11 - d01 * d01
    if abs(denom) < 1e-30:
        return np.zeros(3), None, np.zeros(2)
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    u = 1.0 - v - w
    weights = np.array([u, v, w], dtype=float)
    excess = -float(weights.min())
    return weights, max(excess, 0.0), np.array([v, w], dtype=float)


def _barycentric_tet4(
    p: ndarray,
    corners: ndarray,
) -> tuple[ndarray, float | None, ndarray]:
    """Barycentric coordinates of *p* in a tet4 with 3D *corners*.

    Returns ``(weights, excess, parametric)`` where ``weights`` are
    the four shape-function values summing to 1, ``excess`` is
    ``-min(weight)`` (0 when p is inside; positive when outside), and
    ``parametric`` is ``(v, w, x)`` corresponding to corners 1, 2, 3.
    """
    A, B, C, D = corners[0], corners[1], corners[2], corners[3]
    M = np.column_stack([B - A, C - A, D - A])
    rhs = p - A
    det = float(np.linalg.det(M))
    if abs(det) < 1e-30:
        return np.zeros(4), None, np.zeros(3)
    try:
        coeffs = np.linalg.solve(M, rhs)
    except np.linalg.LinAlgError:
        return np.zeros(4), None, np.zeros(3)
    v, w, x = float(coeffs[0]), float(coeffs[1]), float(coeffs[2])
    u = 1.0 - v - w - x
    weights = np.array([u, v, w, x], dtype=float)
    excess = -float(weights.min())
    return weights, max(excess, 0.0), np.array([v, w, x], dtype=float)


def _containing_subelement(
    p: ndarray,
    host_coords: ndarray,
    bary_tol: float,
) -> Iterator[int]:
    """Yield the host sub-element that contains *p*, or nothing.

    Checks every sub-element whose bounding box holds *p*, so the answer
    does not depend on element shape or grading. A tri3 box is widened by
    a tenth of its size because an embedded node may sit slightly off the
    triangle plane; when several triangles contain the projection, the
    one closest to *p* wins.
    """
    lo, hi = host_coords.min(axis=1), host_coords.max(axis=1)
    is_tri = host_coords.shape[1] == 3
    pad = (0.1 if is_tri else 1e-5) * (hi - lo).max(axis=1, keepdims=True)
    in_box = np.all((lo - pad <= p) & (p <= hi + pad), axis=1)
    barycentric = _barycentric_tri3 if is_tri else _barycentric_tet4

    found: int | None = None
    found_off = float("inf")
    for ei in np.flatnonzero(in_box):
        weights, excess, _ = barycentric(p, host_coords[ei])
        if excess is None or excess > bary_tol:
            continue
        off = float(np.linalg.norm(weights @ host_coords[ei] - p))
        if off < found_off:
            found, found_off = int(ei), off
    if found is not None:
        yield found


def _already_joined(
    defn: ConstraintDef, shared: Iterable[int], n_slaves: int, n_tied: int,
) -> None:
    """Report the slave nodes that are nodes of the master as well.

    A node is never tied to itself, nor to a face that uses it, so the
    caller left the *shared* nodes out.  Raises when that leaves nothing to
    tie, and warns when it does not.
    """
    nodes = sorted(int(n) for n in shared)
    if not nodes:
        return
    some = f"{nodes[:10]}{', ...' * (len(nodes) > 10)}"
    text = (
        f"{defn.kind} {defn.name or ''}: {len(nodes)} of the {n_slaves} "
        f"slave nodes of {defn.slave_label!r} are nodes of "
        f"{defn.master_label!r} too: {some}. ")
    if n_tied:
        warnings.warn(
            text + f"A node is not tied to itself, so they are left out; "
            f"the other {n_tied} are tied.", UserWarning, stacklevel=4)
        return
    rest = n_slaves - len(nodes)
    raise ValueError(
        text + "The two sides already share their nodes, as after "
        "fragment_all() or remove_duplicate_nodes(), "
        + (f"and none of the other {rest} has a pair within the tolerance. "
           if rest else "so there is nothing left to tie. ")
        + "Leave the constraint out, or name two sides that do not share "
        "nodes.")


def not_host_nodes(
    defn: ConstraintDef, embedded: set[int], host: Iterable[int],
) -> set[int]:
    """The *embedded* nodes that are no nodes of the *host* elements.

    The others are attached already.  That is common, as for the end of a
    bar on a host node, so this warns only when no node is left.
    """
    rest = embedded.difference(int(n) for n in host)
    if embedded and not rest:
        warnings.warn(
            f"embedded {defn.name or ''}: every node of {defn.slave_label!r} "
            f"({len(embedded)}) is a node of {defn.master_label!r} too, so "
            f"the two already share their nodes and nothing is embedded.",
            UserWarning, stacklevel=3)
    return rest


class ConstraintResolver:
    """
    Converts constraint definitions into resolved records.

    The resolver works with raw numpy arrays of node coordinates
    and connectivity — it does NOT depend on Gmsh or any solver.
    This makes it fully portable.

    Parameters
    ----------
    node_tags : ndarray, shape (n_nodes,)
        Node tags (IDs) from the mesh.
    node_coords : ndarray, shape (n_nodes, 3)
        Nodal coordinates.
    elem_tags : ndarray, shape (n_elems,)
        Element tags.
    connectivity : ndarray, shape (n_elems, n_nodes_per_elem)
        Element connectivity (node tags).
    face_connectivity : list of ndarray, optional
        Element face connectivity for surface elements.
        If ``None``, the resolver extracts faces from the
        volume connectivity.
    """

    def __init__(
        self,
        node_tags: ndarray,
        node_coords: ndarray,
        elem_tags: ndarray | None = None,
        connectivity: ndarray | None = None,
    ) -> None:
        self.node_tags = np.asarray(node_tags, dtype=int)
        self.node_coords = np.asarray(node_coords, dtype=float)

        # Tag -> index mapping
        self._tag_to_idx: dict[int, int] = {
            int(t): i for i, t in enumerate(self.node_tags)
        }

        self.elem_tags = (
            np.asarray(elem_tags, dtype=int) if elem_tags is not None
            else None
        )
        self.connectivity = (
            np.asarray(connectivity, dtype=int) if connectivity is not None
            else None
        )

        # Running high-water mark for phantom node tag generation.
        # Each resolve_node_to_surface() call advances this so that
        # multiple calls never produce overlapping phantom tag ranges.
        self._next_phantom_tag: int = int(self.node_tags.max()) + 1

        # KD-tree for spatial queries (built lazily)
        self._tree = None

    @property
    def tree(self):
        """Lazily build a KD-tree for nearest-neighbour queries."""
        if self._tree is None:
            self._tree = _SpatialIndex(self.node_coords)
        return self._tree

    def _coords_of(self, tag: int) -> ndarray:
        """Get coordinates of a node by tag."""
        return self.node_coords[self._tag_to_idx[tag]]

    def _closest_node(
        self,
        point: ndarray | Sequence[float],
    ) -> tuple[int, float]:
        """Find the closest node tag and distance to *point*."""
        point = np.asarray(point, dtype=float)
        dist, idx = self.tree.query(point)
        return int(self.node_tags[idx]), float(dist)

    def _closest_node_in_set(
        self,
        point: ndarray | Sequence[float],
        candidates: set[int] | list[int],
    ) -> tuple[int, float]:
        """Find the closest node to *point* inside a candidate tag set."""
        candidate_list = sorted(int(tag) for tag in candidates)
        if not candidate_list:
            return self._closest_node(point)

        point = np.asarray(point, dtype=float)
        coords = np.array([self._coords_of(tag) for tag in candidate_list])
        dists = np.linalg.norm(coords - point, axis=1)
        idx = int(np.argmin(dists))
        return candidate_list[idx], float(dists[idx])

    def _match_node_pairs(
        self,
        master_tags: set[int],
        slave_tags: set[int],
        tolerance: float,
        defn: ConstraintDef | None = None,
    ) -> list[tuple[int, int]]:
        """
        Find co-located (master, slave) node pairs within tolerance.

        Returns list of (master_tag, slave_tag) tuples.  A node of both
        sides is no pair, and is reported for *defn*
        (:func:`_already_joined`).
        """
        # Build sub-tree from master nodes
        master_list = sorted(master_tags)
        if not master_list:
            return []
        master_coords = np.array([
            self._coords_of(t) for t in master_list
        ])
        master_tree = _SpatialIndex(master_coords)

        pairs = []
        shared: list[int] = []
        claimed: dict[int, list[int]] = {}
        for st in sorted(slave_tags):
            sc = self._coords_of(st)
            dist, idx = master_tree.query(sc)
            if dist <= tolerance:
                mt = master_list[idx]
                if mt != st:     # don't pair a node with itself
                    pairs.append((mt, st))
                    claimed.setdefault(mt, []).append(st)
                else:
                    shared.append(st)

        # Many-to-one is a degenerate, over-constraining match (the
        # same master co-located with several slaves within
        # tolerance): emitting all of them produces redundant /
        # conflicting MPCs the solver would silently choke on.  Fail
        # loud instead of shipping a quietly-wrong constraint.
        multi = {m: s for m, s in claimed.items() if len(s) > 1}
        if multi:
            raise ValueError(
                f"co-located pairing is ambiguous: master node(s) "
                f"{sorted(multi)} each matched >1 slave within "
                f"tolerance={tolerance} ({multi}).  The interface is "
                f"not cleanly co-located — tighten the tolerance, "
                f"deduplicate coincident nodes, or use tie (shape-"
                f"function interpolation) for a non-matching mesh."
            )
        if defn is not None:
            _already_joined(defn, shared, len(slave_tags), len(pairs))
        return pairs

    def _match_periodic_pairs(
        self,
        master_tags: set[int],
        slave_tags: set[int],
        tolerance: float,
        axis: int,
        *,
        where: str,
    ) -> list[tuple[int, int]]:
        """Pair every master node with the one slave node whose
        coordinates off ``axis`` match within ``tolerance``.

        The pairing must be one-to-one and complete: a node of either
        side with no partner, two partners, or a partner already taken
        raises, naming the first offenders, so a periodic boundary never
        ties only part of a face.
        """
        if set(master_tags) & set(slave_tags):
            shared = sorted(set(master_tags) & set(slave_tags))
            raise ValueError(
                f"periodic {where!r}: nodes {shared[:5]} are on both "
                f"sides; the two sides must be disjoint."
            )
        keep = [i for i in range(3) if i != axis]
        masters = sorted(master_tags)
        slaves = sorted(slave_tags)
        if not masters or not slaves:
            raise ValueError(
                f"periodic {where!r}: the {'master' if not masters else 'slave'}"
                f" side has no nodes."
            )
        m_xyz = np.array([self._coords_of(t) for t in masters])[:, keep]
        s_xyz = np.array([self._coords_of(t) for t in slaves])[:, keep]
        tree = _SpatialIndex(np.column_stack(
            [m_xyz, np.zeros(len(masters))]))
        pairs: list[tuple[int, int]] = []
        taken: dict[int, int] = {}
        unmatched: list[tuple[int, tuple[float, ...]]] = []
        for st, xy in zip(slaves, s_xyz):
            dist, idx = tree.query(np.array([xy[0], xy[1], 0.0]))
            if dist > tolerance:
                unmatched.append((st, ", ".join(
                    f"{'xyz'[i]}={float(v):.9g}" for i, v in zip(keep, xy))))
                continue
            mt = masters[int(idx)]
            if mt in taken:
                raise ValueError(
                    f"periodic {where!r}: master node {mt} matches slave "
                    f"nodes {taken[mt]} and {st} within tolerance="
                    f"{tolerance}; tighten the tolerance."
                )
            taken[mt] = st
            pairs.append((mt, st))
        lonely = [t for t in masters if t not in taken]
        if unmatched or lonely:
            raise ValueError(
                f"periodic {where!r}: the two sides do not pair node for "
                f"node off axis {'xyz'[axis]} within tolerance={tolerance}"
                f" — slave nodes with no master: {unmatched[:5]}; master "
                f"nodes with no slave: {lonely[:5]}. Mesh both sides "
                f"alike (e.g. transfinite with the same node counts)."
            )
        return pairs

    # ------------------------------------------------------------------
    # Resolve methods — one per constraint level
    # ------------------------------------------------------------------

    def resolve_equal_dof(
        self,
        defn: EqualDOFDef,
        master_nodes: set[int],
        slave_nodes: set[int],
    ) -> list[NodePairRecord]:
        """
        Resolve an EqualDOF definition into node pair records.

        Parameters
        ----------
        defn : EqualDOFDef
        master_nodes : set[int]
            Node tags belonging to the master instance.
        slave_nodes : set[int]
            Node tags belonging to the slave instance.
        """
        if getattr(defn, "axis", None) is None:
            pairs = self._match_node_pairs(
                master_nodes, slave_nodes, defn.tolerance, defn,
            )
        else:
            pairs = self._match_periodic_pairs(
                master_nodes, slave_nodes, defn.tolerance, int(defn.axis),
                where=defn.name or f"{defn.master_label}->{defn.slave_label}",
            )
        dofs = defn.dofs or [1, 2, 3, 4, 5, 6]
        return [
            NodePairRecord(
                kind=ConstraintKind.EQUAL_DOF,
                name=defn.name,
                master_node=mt,
                slave_node=st,
                dofs=list(dofs),
            )
            for mt, st in pairs
        ]

    def resolve_equal_dof_mixed(
        self,
        defn: "EqualDOFMixedDef",
        master_nodes: set[int],
        slave_nodes: set[int],
    ) -> list[NodePairRecord]:
        """
        Resolve an EqualDOF_Mixed definition into node pair records.

        Identical co-location matching to :meth:`resolve_equal_dof`, but
        each record carries BOTH the retained DOFs
        (:attr:`NodePairRecord.master_dofs`) and the constrained DOFs
        (:attr:`NodePairRecord.dofs`), paired by index, from
        ``defn.dof_pairs`` — emitted downstream as
        ``equalDOF_Mixed`` (``RDOF_i`` / ``CDOF_i`` couples).
        """
        pairs = self._match_node_pairs(
            master_nodes, slave_nodes, defn.tolerance, defn,
        )
        rdofs = [int(r) for r, _ in defn.dof_pairs]
        cdofs = [int(c) for _, c in defn.dof_pairs]
        return [
            NodePairRecord(
                kind=ConstraintKind.EQUAL_DOF_MIXED,
                name=defn.name,
                master_node=mt,
                slave_node=st,
                dofs=list(cdofs),
                master_dofs=list(rdofs),
            )
            for mt, st in pairs
        ]

    def resolve_rigid_link(
        self,
        defn: RigidLinkDef,
        master_nodes: set[int],
        slave_nodes: set[int],
    ) -> list[NodePairRecord]:
        """
        Resolve a rigid link definition.

        If ``master_point`` is specified, find the closest master node.
        Then link all slave nodes to that master via rigid offset.
        """
        # Find master node
        if defn.master_point is not None:
            master_tag, _ = self._closest_node_in_set(defn.master_point, master_nodes)
        else:
            if master_nodes:
                coords = np.array([self._coords_of(t) for t in master_nodes])
                centroid = coords.mean(axis=0)
                master_tag, _ = self._closest_node_in_set(centroid, master_nodes)
            else:
                centroid = self.node_coords.mean(axis=0)
                master_tag, _ = self._closest_node(centroid)

        master_xyz = self._coords_of(master_tag)
        kind = f"rigid_{defn.link_type}"

        if kind == ConstraintKind.RIGID_BEAM:
            dofs = [1, 2, 3, 4, 5, 6]
        else:
            dofs = [1, 2, 3]

        records = []
        for st in sorted(slave_nodes):
            if st == master_tag:
                continue
            slave_xyz = self._coords_of(st)
            offset = slave_xyz - master_xyz
            records.append(NodePairRecord(
                kind=kind,
                name=defn.name,
                master_node=master_tag,
                slave_node=st,
                dofs=list(dofs),
                offset=offset,
            ))
        if not records:
            _already_joined(
                defn, slave_nodes & {master_tag}, len(slave_nodes), 0)
        return records

    def resolve_penalty(
        self,
        defn: PenaltyDef,
        master_nodes: set[int],
        slave_nodes: set[int],
    ) -> list[NodePairRecord]:
        """Resolve a penalty definition into node pair records."""
        pairs = self._match_node_pairs(
            master_nodes, slave_nodes, defn.tolerance, defn,
        )
        dofs = defn.dofs or [1, 2, 3, 4, 5, 6]
        return [
            NodePairRecord(
                kind=ConstraintKind.PENALTY,
                name=defn.name,
                master_node=mt,
                slave_node=st,
                dofs=list(dofs),
                penalty_stiffness=defn.stiffness,
            )
            for mt, st in pairs
        ]

    def resolve_rigid_diaphragm(
        self,
        defn: RigidDiaphragmDef,
        all_nodes: set[int],
        *,
        master_nodes: set[int],
    ) -> NodeGroupRecord:
        """
        Resolve a rigid diaphragm.

        Collects the nodes of ``all_nodes`` (master ∪ slave) within
        ``plane_tolerance`` of the diaphragm plane.

        * ``defn.master_point is None`` (D3, #1778): ``master_nodes``
          must hold exactly one node.  It is the master, and the plane
          passes through it.  Any other count is refused, and so is a
          plane that collects no slave node besides the master.
        * ``defn.master_point`` given: the plane passes through the
          point.  A one-node ``master_nodes`` is the master and must lie
          in the plane; otherwise the master-set plane node closest to
          the point becomes master, never a slave-set node (see
          :meth:`_pick_diaphragm_master`).  A plane that collects fewer
          than two nodes (no master, or no slave), or no node of the
          master set, is refused.
        """
        normal = np.asarray(defn.plane_normal, dtype=float)
        normal = normal / np.linalg.norm(normal)
        if defn.master_point is None:
            return self._resolve_diaphragm_on_master(
                defn, all_nodes, master_nodes, normal)
        mp = np.asarray(defn.master_point, dtype=float)
        d = np.dot(normal, mp)

        # Collect nodes near the plane
        plane_nodes = []
        for tag in all_nodes:
            c = self._coords_of(tag)
            dist_to_plane = abs(np.dot(normal, c) - d)
            if dist_to_plane <= defn.plane_tolerance:
                plane_nodes.append(tag)

        if len(plane_nodes) < 2:
            # No master, or a master with nothing to drive: the record
            # would emit ``rigidDiaphragm 3 0`` or a slaveless line.
            raise ValueError(
                f"rigid_diaphragm({defn.master_label!r}, "
                f"{defn.slave_label!r}): the plane through master_point="
                f"{tuple(float(v) for v in mp)} with normal "
                f"{tuple(float(v) for v in normal)} (plane_tolerance="
                f"{defn.plane_tolerance}) collects {len(plane_nodes)} "
                f"node(s) of the master and slave sets; a diaphragm needs "
                f"a master and at least one slave in the plane. Check the "
                f"point's out-of-plane coordinate, or omit master_point to "
                f"take the plane from a one-node master.")

        master_tag = self._pick_diaphragm_master(
            defn, mp, normal, sorted(int(t) for t in plane_nodes),
            {int(t) for t in master_nodes})

        slave_tags = [t for t in plane_nodes if t != master_tag]
        master_xyz = self._coords_of(master_tag)
        offsets = np.array([
            self._coords_of(t) - master_xyz for t in slave_tags
        ]) if slave_tags else None

        return NodeGroupRecord(
            kind=ConstraintKind.RIGID_DIAPHRAGM,
            name=defn.name,
            master_node=master_tag,
            slave_nodes=slave_tags,
            dofs=list(defn.constrained_dofs),
            offsets=offsets,
            plane_normal=normal,
        )

    def _pick_diaphragm_master(
        self,
        defn: RigidDiaphragmDef,
        mp: ndarray,
        normal: ndarray,
        plane_nodes: list[int],
        master_nodes: set[int],
    ) -> int:
        """The master of an explicit-``master_point`` diaphragm.

        * A one-node master set is the master, wherever the point is;
          it must lie in the plane.
        * Otherwise the master is the master-set plane node nearest the
          point, the lowest tag on a tie.  A slave-set node is never the
          master, however near the point.  The master set must hold a
          plane node.
        """
        where = (f"rigid_diaphragm({defn.master_label!r}, "
                 f"{defn.slave_label!r})")
        plane = (f"the plane through master_point="
                 f"{tuple(float(v) for v in mp)} with normal "
                 f"{tuple(float(v) for v in normal)} (plane_tolerance="
                 f"{defn.plane_tolerance})")
        on_plane = set(plane_nodes)
        if len(master_nodes) == 1:
            master_tag = next(iter(master_nodes))
            if master_tag not in on_plane:
                xyz = self._coords_of(master_tag)
                off = float(np.dot(normal, xyz - mp))
                raise ValueError(
                    f"{where}: master node {master_tag} at "
                    f"{tuple(float(v) for v in xyz)} lies {off:g} off "
                    f"{plane}; the declared master must lie in the "
                    f"diaphragm plane. Move master_point into the "
                    f"master's plane, or omit it to take the plane from "
                    f"the master.")
            return master_tag
        if not master_nodes & on_plane:
            raise ValueError(
                f"{where}: none of the {len(master_nodes)} node(s) of "
                f"master {defn.master_label!r} lies in {plane}; the "
                f"master would be a node of the slave set. Check the "
                f"master label and the point's out-of-plane coordinate.")
        candidates = sorted(master_nodes & on_plane)
        coords = np.array([self._coords_of(t) for t in candidates])
        dists = np.linalg.norm(coords - mp, axis=1)
        span = float(np.ptp(coords, axis=0).max())
        tie = float(dists.min()) + 1e-9 * max(span, 1.0)
        return min(t for t, dd in zip(candidates, dists) if dd <= tie)

    def _resolve_diaphragm_on_master(
        self,
        defn: RigidDiaphragmDef,
        all_nodes: set[int],
        master_nodes: set[int],
        normal: ndarray,
    ) -> NodeGroupRecord:
        """The ``master_point=None`` branch of :meth:`resolve_rigid_diaphragm`."""
        where = (f"rigid_diaphragm({defn.master_label!r}, "
                 f"{defn.slave_label!r})")
        if len(master_nodes) != 1:
            raise ValueError(
                f"{where}: master_point is omitted, so the master "
                f"{defn.master_label!r} must resolve to exactly one node, "
                f"but it resolves to {len(master_nodes)}. Label the single "
                f"master node, or pass master_point=(x, y, z) to pick the "
                f"plane node nearest to it.")
        master_tag = int(next(iter(master_nodes)))
        master_xyz = self._coords_of(master_tag)
        d = np.dot(normal, master_xyz)
        slave_tags = sorted(
            int(t) for t in all_nodes
            if int(t) != master_tag
            and abs(np.dot(normal, self._coords_of(t)) - d)
            <= defn.plane_tolerance)
        if not slave_tags:
            raise ValueError(
                f"{where}: no node of {defn.slave_label!r} lies within "
                f"plane_tolerance={defn.plane_tolerance} of the plane "
                f"through master node {master_tag} at "
                f"{tuple(float(v) for v in master_xyz)} with normal "
                f"{tuple(float(v) for v in normal)}; the diaphragm would "
                f"constrain nothing.")
        offsets = np.array([
            self._coords_of(t) - master_xyz for t in slave_tags
        ])
        return NodeGroupRecord(
            kind=ConstraintKind.RIGID_DIAPHRAGM,
            name=defn.name,
            master_node=master_tag,
            slave_nodes=slave_tags,
            dofs=list(defn.constrained_dofs),
            offsets=offsets,
            plane_normal=normal,
        )

    def resolve_kinematic_coupling(
        self,
        defn: KinematicCouplingDef | RigidBodyDef,
        master_nodes: set[int],
        slave_nodes: set[int],
    ) -> NodeGroupRecord:
        """
        Resolve kinematic coupling or rigid body constraint.
        """
        master_tag, _ = self._closest_node_in_set(defn.master_point, master_nodes)
        master_xyz = self._coords_of(master_tag)

        slaves = sorted(slave_nodes - {master_tag})
        if not slaves:
            _already_joined(
                defn, slave_nodes & {master_tag}, len(slave_nodes), 0)
        offsets = np.array([
            self._coords_of(t) - master_xyz for t in slaves
        ]) if slaves else None

        as_element = False
        mass = None
        omega = None
        if isinstance(defn, RigidBodyDef):
            dofs = [1, 2, 3, 4, 5, 6]
            control = None
            as_element = defn.as_element
            mass = defn.mass
            omega = defn.omega
        else:
            # kinematic_coupling: dofs=None ⇒ "all the slave has" — record an
            # empty list so the LadrunoKinematicCoupling emit omits ``-dof``
            # (the fork element's own default, ragged-layout aware).
            dofs = list(defn.dofs) if defn.dofs else []
            # Carry the explicit penalty knobs onto the record; store None
            # when every knob is at its default (no flags to emit).
            ctrl = getattr(defn, "control", None)
            control = ctrl if (ctrl is not None and not ctrl.is_default) else None

        return NodeGroupRecord(
            kind=defn.kind,
            name=defn.name,
            master_node=master_tag,
            slave_nodes=slaves,
            dofs=dofs,
            offsets=offsets,
            control=control,
            as_element=as_element,
            mass=mass,
            omega=omega,
        )

    def resolve_tie(
        self,
        defn: TieDef,
        master_face_conn: ndarray,
        slave_nodes: set[int],
    ) -> list[InterpolationRecord]:
        """
        Resolve a surface tie via closest-point projection.

        For each slave node, find the closest master face, project
        onto it, and compute shape function weights.

        Parameters
        ----------
        defn : TieDef
        master_face_conn : ndarray, shape (n_faces, n_nodes_per_face)
            Connectivity of master surface element faces (node tags).
        slave_nodes : set[int]
            Slave node tags to project.  Those that are nodes of a master
            face are attached already and are left out.

        Returns
        -------
        list[InterpolationRecord]

        Raises
        ------
        ValueError
            When ZERO slave nodes project within ``defn.tolerance``, or
            all that do are nodes of the master faces already —
            a tie that resolves no records leaves the slave side
            completely unattached while the model still solves
            (converged-but-wrong).  Shared choke point: both the
            build-phase and chain-phase tie/tied_contact paths resolve
            through here, so the guard covers all four routes.

        Warns
        -----
        UserWarning
            When only SOME slave nodes project (out-of-tolerance nodes
            are skipped).  Legitimate when the slave surface extends
            past the master patch — otherwise the tolerance is too
            tight for the interface gap.  Also when SOME of them are
            nodes of the master faces.
        """
        dofs = defn.dofs or [1, 2, 3]
        records = []
        shared = slave_nodes & set(master_face_conn.ravel().tolist())
        n_slaves = len(slave_nodes)
        slave_nodes = slave_nodes - shared

        # Pre-compute face centroids for quick nearest-face search
        n_faces = master_face_conn.shape[0]
        n_fpn = master_face_conn.shape[1]
        face_centroids = np.zeros((n_faces, 3))
        face_coords_list = []
        for fi in range(n_faces):
            nodes = master_face_conn[fi]
            coords = np.array([self._coords_of(int(n)) for n in nodes])
            face_coords_list.append(coords)
            face_centroids[fi] = coords.mean(axis=0)

        face_tree = _SpatialIndex(face_centroids)

        for st in sorted(slave_nodes):
            s_xyz = self._coords_of(st)

            # Find K nearest face centroids, try projection on each
            K = min(5, n_faces)
            _, face_indices = face_tree.query(s_xyz, k=K)
            if isinstance(face_indices, (int, np.integer)):
                face_indices = [face_indices]

            best_dist = float('inf')
            best_record = None

            for fi in face_indices:
                fi = int(fi)
                fc = face_coords_list[fi]
                fn = master_face_conn[fi]

                try:
                    xi_eta, proj, dist = _project_point_to_face(s_xyz, fc)
                except Exception:  # apegmsh-lint: resolve-swallow-ok per-face fallback; slaves that project nowhere raise/warn below
                    continue

                if dist > defn.tolerance:
                    continue

                if not _is_inside_parametric(xi_eta, n_fpn):
                    continue

                if dist < best_dist:
                    best_dist = dist
                    shape_fn = SHAPE_FUNCTIONS[n_fpn]
                    weights = shape_fn(xi_eta[0], xi_eta[1])

                    best_record = InterpolationRecord(
                        kind=ConstraintKind.TIE,
                        name=defn.name,
                        slave_node=st,
                        master_nodes=[int(n) for n in fn],
                        weights=weights,
                        dofs=list(dofs),
                        projected_point=proj,
                        parametric_coords=xi_eta,
                        stiffness=defn.stiffness,
                        stiffness_p=defn.stiffness_p,
                        rotational=defn.rotational,
                        pressure=defn.pressure,
                        enforce=getattr(defn, "enforce", "penalty"),
                        control=(
                            _ctrl if (_ctrl := getattr(defn, "control", None))
                            is not None and not _ctrl.is_default else None),
                    )

            if best_record is not None:
                records.append(best_record)

        _already_joined(defn, shared, n_slaves, len(records))
        if slave_nodes and not records:
            raise ValueError(
                f"tie {defn.name or ''!s}: resolved 0 records — none of "
                f"the {len(slave_nodes)} slave nodes of "
                f"{defn.slave_label!r} projects onto "
                f"{defn.master_label!r} within "
                f"tolerance={defn.tolerance} — the slave side would be "
                f"left completely unattached.  Check the tolerance "
                f"against the interface gap and that the labels name "
                f"the two touching surfaces."
            )
        if len(records) < len(slave_nodes):
            warnings.warn(
                f"tie {defn.name or ''!s}: only {len(records)} of "
                f"{len(slave_nodes)} slave nodes of "
                f"{defn.slave_label!r} projected onto "
                f"{defn.master_label!r} within "
                f"tolerance={defn.tolerance}; the rest are NOT tied. "
                f"Legitimate when the slave surface extends past the "
                f"master patch — otherwise raise the tolerance.",
                UserWarning,
                stacklevel=3,
            )
        return records

    def resolve_tie_mortar(
        self,
        defn: TieDef,
        master_face_conn: ndarray,
        slave_face_conn: ndarray,
    ) -> list[InterpolationRecord]:
        """Resolve a ``method="mortar"`` tie (ADR 0086).

        Dual-basis integral mortar over the slave/master facet overlaps
        — one :class:`InterpolationRecord` per slave node, weights from
        ``P = D_dual⁻¹ M`` instead of collocated shape functions, so
        neither side's interpolation order is imposed on the other.
        ``defn.tolerance`` is the out-of-plane coincidence tolerance;
        ``defn.outward`` optionally orients the interface plane.

        Fail-loud by design: every degenerate case (non-flat interface,
        ambiguous normal, non-convex facet, curved edge, overlapping
        master facets, coverage gap, partition-of-unity failure, tri6
        slave facets) raises
        :class:`~apeGmsh._kernel.resolvers._mortar.MortarTieError` — a
        mortar tie never silently resolves to nothing.
        """
        from .._mortar import compute_dual_mortar_rows

        dofs = defn.dofs or [1, 2, 3]
        rows = compute_dual_mortar_rows(
            slave_face_conn,
            master_face_conn,
            self._coords_of,
            gap_tol=defn.tolerance,
            outward=defn.outward,
        )
        n_slaves = len(rows)
        shared = {int(row[0]) for row in rows} & set(
            np.asarray(master_face_conn).ravel().tolist())
        rows = [row for row in rows if int(row[0]) not in shared]
        _already_joined(defn, shared, n_slaves, len(rows))
        return [
            InterpolationRecord(
                kind=ConstraintKind.TIE,
                name=defn.name,
                slave_node=int(tag_s),
                master_nodes=list(m_tags),
                weights=weights,
                dofs=list(dofs),
                enforce=defn.enforce,
            )
            for tag_s, m_tags, weights in rows
        ]

    def resolve_distributing(
        self,
        defn: DistributingCouplingDef,
        master_nodes: set[int],
        slave_nodes: set[int],
        slave_face_conn: "ndarray | None" = None,
    ) -> InterpolationRecord:
        """Resolve an RBE3 distributing coupling to an InterpolationRecord.

        The reference (dependent) node R is the master-side node closest
        to ``defn.master_point``; the **independents** are the slave-side
        node set (minus R if it overlaps). The record carries R in
        ``slave_node`` and the independents in ``master_nodes`` — the
        field names read backwards for RBE3 (R is the *dependent*, the
        "master_nodes" are the independents it is fit from), but the
        geometry maps 1:1 onto the fork emit
        ``element LadrunoDistributingCoupling $tag $R $N $i1..iN``.

        ``weighting="uniform"`` leaves weights ``None`` ⇒ the emit omits
        ``-w`` and the fork element uses equal weights.

        ``weighting="area"`` computes per-independent **tributary areas**
        over ``slave_face_conn`` (the slave surface's face connectivity,
        shape ``(n_faces, n_per_face)``): each face's area is split
        equally among its nodes and accumulated — the same lumping model
        as ``g.loads`` surface-tributary resolution, so the RBE3 force
        distribution matches a uniform traction lumped onto the same
        surface. Weights are returned in the **same sorted independent
        order** the record emits (``-w[i]`` pairs with ``i_i``); the fork
        normalizes by ``W = Σw`` so only proportionality matters. Fails
        loud if an independent node lies on no slave face (a node-set /
        face-set mismatch would silently zero its share).
        """
        ref_tag, _ = self._closest_node_in_set(defn.master_point, master_nodes)
        independents = sorted(slave_nodes - {ref_tag})
        if not independents:
            raise ValueError(
                "distributing_coupling: no independent nodes resolved — the "
                "slave set is empty or contains only the reference node. The "
                "reference (master) and independents (slaves) must be distinct "
                "node sets."
            )
        weights = None
        weighting = getattr(defn, "weighting", "uniform")
        if weighting == "area":
            weights = self._tributary_areas(
                independents, slave_face_conn, name=defn.name,
            )
        elif weighting == "footprint":
            independents, weights = self._footprint_weights(
                set(independents), slave_face_conn, defn.footprint,
                name=defn.name,
            )
        ctrl = getattr(defn, "control", None)
        control = ctrl if (ctrl is not None and not ctrl.is_default) else None
        return InterpolationRecord(
            kind=defn.kind,
            name=defn.name,
            slave_node=ref_tag,
            master_nodes=independents,
            weights=weights,
            control=control,
        )

    def _footprint_weights(
        self,
        candidates: set[int],
        face_conn: "ndarray | None",
        footprint,
        *,
        name: str | None = None,
    ) -> tuple[list[int], ndarray]:
        """Overlap-area weights of a footprint over a face set.

        ``footprint`` is a tuple of convex planar polygons. Each slave
        face, projected onto a polygon's plane, is clipped by it; the
        overlap area is split equally among the face's nodes, and the
        shares of all the polygons add. Returns the nodes with a positive
        share (among ``candidates``, sorted) and their weights in that
        order. Fails loud when the footprint overlaps no face.
        """
        from ._footprint import face_overlap_shares

        label = f" {name!r}" if name else ""
        if face_conn is None or np.asarray(face_conn).size == 0:
            raise ValueError(
                f"distributing_coupling{label}: weighting='footprint' needs "
                "the slave surface's face connectivity, but none was "
                "resolved — is the slave label a meshed surface?"
            )
        conn = np.asarray(face_conn, dtype=np.int64)
        order = np.argsort(self.node_tags, kind="stable")
        pos = np.searchsorted(self.node_tags, conn, sorter=order)
        idx = order[np.clip(pos, 0, len(order) - 1)]
        if not np.array_equal(self.node_tags[idx], conn):
            raise ValueError(
                f"distributing_coupling{label}: a slave face names a node "
                "the resolver does not know."
            )
        face_coords = self.node_coords[idx]
        acc: dict[int, float] = {}
        for poly in footprint:  # one or more convex polygons; shares add
            for f, s in face_overlap_shares(face_coords, np.asarray(poly, float)):
                for nid in conn[f]:
                    if int(nid) in candidates:
                        acc[int(nid)] = acc.get(int(nid), 0.0) + s
        nodes = sorted(t for t, w in acc.items() if w > 0.0)
        if not nodes:
            raise ValueError(
                f"distributing_coupling{label}: weighting='footprint' — the "
                "footprint overlaps no face of the slave surface (check its "
                "position and that it lies in the surface's plane)."
            )
        return nodes, np.array([acc[t] for t in nodes], dtype=float)

    def _tributary_areas(
        self,
        node_tags: list[int],
        face_conn: "ndarray | None",
        *,
        name: str | None = None,
    ) -> ndarray:
        """Per-node tributary areas over a face connectivity.

        Each face's area (fan triangulation from its first node — the
        same polygon model as the load resolver's ``face_area``) is
        split equally among the face's nodes; a node's tributary area
        is the sum of its shares over all incident faces.  Returns the
        areas aligned to ``node_tags`` order.  Face nodes outside
        ``node_tags`` (e.g. the reference node, or boundary nodes
        excluded from the set) keep their share — it is simply not
        reported — but a *listed* node with zero accumulated area fails
        loud: it lies on no face, so an area weight would silently
        zero its load share.
        """
        label = f" {name!r}" if name else ""
        if face_conn is None or np.asarray(face_conn).size == 0:
            raise ValueError(
                f"distributing_coupling{label}: weighting='area' needs the "
                "slave surface's face connectivity, but none was resolved — "
                "is the slave label a meshed surface (or a volume with "
                "boundary faces)?"
            )
        trib = {int(t): 0.0 for t in node_tags}
        listed = set(trib.keys())
        for row in np.asarray(face_conn):
            face = [int(n) for n in row]
            if len(face) < 3:
                continue
            p0 = self._coords_of(face[0])
            area = 0.0
            for i in range(1, len(face) - 1):
                p1 = self._coords_of(face[i])
                p2 = self._coords_of(face[i + 1])
                area += 0.5 * float(np.linalg.norm(np.cross(p1 - p0, p2 - p0)))
            if area <= 0.0:
                continue
            share = area / len(face)
            for nid in face:
                if nid in listed:
                    trib[nid] += share
        zero = [t for t in node_tags if trib[int(t)] <= 0.0]
        if zero:
            raise ValueError(
                f"distributing_coupling{label}: weighting='area' found no "
                f"incident slave face for independent node(s) {zero} — the "
                "independent node set and the slave surface faces do not "
                "match. Scope both to the same surface (slave_entities=) or "
                "use weighting='uniform'."
            )
        return np.array([trib[int(t)] for t in node_tags], dtype=float)

    def resolve_tied_contact(
        self,
        defn: TiedContactDef,
        master_face_conn: ndarray,
        slave_face_conn: ndarray,
        master_nodes: set[int],
        slave_nodes: set[int],
    ) -> SurfaceCouplingRecord:
        """Resolve a surface-to-surface tie — **one-directional**.

        Slave-surface nodes are interpolated onto the master faces
        (the standard tied-contact / Abaqus ``*TIE`` convention: the
        slave conforms to the master, which is the reference).

        The previous implementation also projected master nodes onto
        slave faces and concatenated both directions — a node could
        then be a slave in one direction and a master-face node in
        the other, producing cyclic / over-determined MPCs the
        constraint handler cannot satisfy.  ``slave_face_conn`` is
        accepted for dispatch-signature stability but unused.
        """
        dofs = defn.dofs or [1, 2, 3]

        # Slave nodes -> master faces (slave conforms to master).
        tie_fwd = TieDef(
            master_label=defn.master_label,
            slave_label=defn.slave_label,
            tolerance=defn.tolerance,
            dofs=dofs,
            stiffness=defn.stiffness,
            stiffness_p=defn.stiffness_p,
            rotational=defn.rotational,
            pressure=defn.pressure,
            enforce=getattr(defn, "enforce", "penalty"),
            control=getattr(defn, "control", None),
        )
        all_records = self.resolve_tie(
            tie_fwd, master_face_conn, slave_nodes,
        )

        return SurfaceCouplingRecord(
            kind=ConstraintKind.TIED_CONTACT,
            name=defn.name,
            slave_records=all_records,
            master_nodes=sorted(master_nodes),
            slave_nodes=sorted(slave_nodes),
            dofs=list(dofs),
        )

    def resolve_node_to_surface(
        self,
        defn: NodeToSurfaceDef,
        master_tag: int,
        slave_nodes: set[int],
    ) -> NodeToSurfaceRecord:
        """
        Resolve a 6-DOF node to 3-DOF surface coupling.

        Steps:

        1. Use the master node tag directly (already resolved from
           ``master_label`` as bare node tag).
        2. Generate phantom node tags — one per slave, starting at
           ``max(all_existing_tags) + 1``.
        3. Build rigid-beam records: master -> each phantom.
        4. Build equalDOF records: each phantom -> original slave
           (translations only).

        Parameters
        ----------
        defn : NodeToSurfaceDef
        master_tag : int
            The 6-DOF master node tag (dim=0).
        slave_nodes : set[int]
            Node tags belonging to the slave surface (dim=2, 3-DOF).

        Returns
        -------
        NodeToSurfaceRecord
        """

        master_xyz = self._coords_of(master_tag)
        slave_list = sorted(slave_nodes - {master_tag})
        if not slave_list:
            _already_joined(
                defn, slave_nodes & {master_tag}, len(slave_nodes), 0)
        dofs = defn.dofs or [1, 2, 3]

        # -- 2. Generate phantom node tags (unique across calls) --
        start = self._next_phantom_tag
        phantom_tags = list(range(start, start + len(slave_list)))
        self._next_phantom_tag = start + len(slave_list)

        phantom_coords = np.array([
            self._coords_of(t) for t in slave_list
        ])

        # -- 3. Rigid beam: master -> phantom --
        # No dofs list: OpenSees `rigidLink('beam', ...)` picks DOFs
        # from the model's ndf at emit time. The caller's DOF space is
        # not known at resolve time and apeGmsh refuses to guess.
        rigid_records = []
        for phantom_tag, slave_tag in zip(phantom_tags, slave_list):
            slave_xyz = self._coords_of(slave_tag)
            offset = slave_xyz - master_xyz
            rigid_records.append(NodePairRecord(
                kind=ConstraintKind.RIGID_BEAM,
                name=defn.name,
                master_node=master_tag,
                slave_node=phantom_tag,
                offset=offset,
            ))

        # -- 4. EqualDOF: phantom -> slave (translations only) --
        edof_records = []
        for phantom_tag, slave_tag in zip(phantom_tags, slave_list):
            edof_records.append(NodePairRecord(
                kind=ConstraintKind.EQUAL_DOF,
                name=defn.name,
                master_node=phantom_tag,
                slave_node=slave_tag,
                dofs=list(dofs),
            ))

        return NodeToSurfaceRecord(
            kind=ConstraintKind.NODE_TO_SURFACE,
            name=defn.name,
            master_node=master_tag,
            slave_nodes=slave_list,
            phantom_nodes=phantom_tags,
            phantom_coords=phantom_coords,
            rigid_link_records=rigid_records,
            equal_dof_records=edof_records,
            dofs=list(dofs),
        )

    def resolve_embedded(
        self,
        defn,
        host_elems: ndarray,
        embedded_nodes: set[int] | list[int],
    ) -> list[InterpolationRecord]:
        """
        Resolve an embedded-element constraint.

        Each embedded node is located inside a host element (tri3 in
        2D or tet4 in 3D) via barycentric coordinates. The resulting
        shape-function weights couple the embedded node to the host
        element's corner nodes, matching the kinematics of
        ``ASDEmbeddedNodeElement`` in OpenSees.

        Parameters
        ----------
        defn : EmbeddedDef
            Only ``defn.tolerance`` and ``defn.name`` are consulted.
        host_elems : ndarray, shape (n_elems, 3 | 4)
            Node-tag connectivity of the host elements. A row of 3
            is treated as tri3; a row of 4 is treated as tet4.
        embedded_nodes : iterable of int
            Node tags to embed.

        Returns
        -------
        list[InterpolationRecord]
            One record per embedded node successfully located.
        """
        host_elems = np.asarray(host_elems, dtype=int)
        if host_elems.ndim != 2 or host_elems.shape[0] == 0:
            return []

        npe = int(host_elems.shape[1])
        if npe not in (3, 4):
            raise ValueError(
                f"resolve_embedded: host elements must be tri3 (npe=3) "
                f"or tet4 (npe=4), got npe={npe}"
            )

        # Pre-compute corner coords per element and centroids for the
        # nearest-element search.
        n_elems = host_elems.shape[0]
        host_coords = np.zeros((n_elems, npe, 3), dtype=float)
        for ei in range(n_elems):
            for ni in range(npe):
                host_coords[ei, ni] = self._coords_of(int(host_elems[ei, ni]))
        centroids = host_coords.mean(axis=1)
        centroid_tree = _SpatialIndex(centroids)

        tol = float(defn.tolerance)
        # ``bary_tol`` is the inside-the-element early-break threshold
        # (resolver short-circuits once a host gives an inside hit).
        # The user-facing acceptance threshold is ``tol`` — applied
        # below as a fail-loud gate after the best-candidate search.
        bary_tol = 1e-6

        records: list[InterpolationRecord] = []
        K = min(16, n_elems)

        for en in sorted(int(t) for t in embedded_nodes):
            p = self._coords_of(en)
            _, cand = centroid_tree.query(p, k=K)
            if isinstance(cand, (int, np.integer)):
                cand = [int(cand)]
            else:
                cand = [int(c) for c in np.atleast_1d(cand)]

            best_record: InterpolationRecord | None = None
            best_excess = float("inf")

            # The nearest centroids are only a first guess: on elongated
            # or graded hosts the element that contains the node may not
            # be among them. The full search is a generator, so it runs
            # only when no guess contains the node (no ``break`` below).
            for ei in chain(
                cand, _containing_subelement(p, host_coords, bary_tol)):
                corners = host_coords[ei]
                if npe == 3:
                    weights, excess, xi_eta = _barycentric_tri3(p, corners)
                    parametric = xi_eta
                else:
                    weights, excess, xi_etz = _barycentric_tet4(p, corners)
                    parametric = xi_etz

                if excess is None:
                    continue

                # "Inside" when all barycentric coords are non-negative
                # within bary_tol. Take the first hit; if none is fully
                # inside, keep the one with the smallest excess so the
                # caller can inspect via the log.
                if excess < best_excess:
                    best_excess = excess
                    best_record = InterpolationRecord(
                        kind=ConstraintKind.EMBEDDED,
                        name=defn.name,
                        slave_node=en,
                        master_nodes=[int(t) for t in host_elems[ei]],
                        weights=weights,
                        dofs=[1, 2, 3],
                        projected_point=p.copy(),
                        parametric_coords=parametric,
                        excess=float(excess),
                        stiffness=defn.stiffness,
                        stiffness_p=defn.stiffness_p,
                        rotational=defn.rotational,
                        pressure=defn.pressure,
                    )
                if excess <= bary_tol:
                    break

            if best_record is None:
                continue

            # Fail-loud gate on the user-facing barycentric excess
            # threshold.  ``best_excess`` accounts for float math via
            # ``bary_tol`` — an inside hit short-circuits the search
            # with excess <= 1e-6 ≈ 0.  An off-host node that survives
            # the search has ``best_excess > 0`` (extrapolation); we
            # accept only when ``best_excess <= defn.tolerance``, else
            # raise with a clear message naming the slave node so the
            # user can either fix the geometry / mesh or set a wider
            # tolerance explicitly.
            if best_excess > tol + bary_tol:
                raise ValueError(
                    f"resolve_embedded: slave node {en} lies outside "
                    f"every host element (barycentric excess "
                    f"{best_excess:.3e}, tolerance {tol:.3e}).  Fix the "
                    f"geometry/mesh so the embedded node falls inside "
                    f"the host, OR set `EmbeddedDef.tolerance` to a "
                    f"value >= {best_excess:.3e} if extrapolation is "
                    f"intentional.  Constraint name: {defn.name!r}."
                )
            records.append(best_record)

        return records

    def resolve_node_to_surface_spring(
        self,
        defn: "NodeToSurfaceSpringDef",
        master_tag: int,
        slave_nodes: set[int],
    ) -> NodeToSurfaceRecord:
        """
        Resolve a spring-variant 6-DOF → 3-DOF surface coupling.

        Identical phantom-node generation and equalDOF records as
        :meth:`resolve_node_to_surface`. The only difference is that
        the master → phantom rigid-link records are tagged with
        ``kind='rigid_beam_stiff'`` so they are routed through
        ``stiff_beam_groups()`` at emission time (becoming stiff
        ``elasticBeamColumn`` elements) instead of
        ``rigid_link_groups()`` (which would emit ``rigidLink`` and
        hit the ill-conditioning described in
        :class:`NodeToSurfaceSpringDef`).
        """

        master_xyz = self._coords_of(master_tag)
        slave_list = sorted(slave_nodes - {master_tag})
        if not slave_list:
            _already_joined(
                defn, slave_nodes & {master_tag}, len(slave_nodes), 0)
        dofs = defn.dofs or [1, 2, 3]

        start = self._next_phantom_tag
        phantom_tags = list(range(start, start + len(slave_list)))
        self._next_phantom_tag = start + len(slave_list)

        phantom_coords = np.array([
            self._coords_of(t) for t in slave_list
        ])

        # Stiff beams: master → phantom. Same structure as the
        # constraint-based variant but tagged with a distinct kind so
        # the mesh iterators can route them to the element emission
        # path.
        stiff_records = []
        for phantom_tag, slave_tag in zip(phantom_tags, slave_list):
            slave_xyz = self._coords_of(slave_tag)
            offset = slave_xyz - master_xyz
            stiff_records.append(NodePairRecord(
                kind=ConstraintKind.RIGID_BEAM_STIFF,
                name=defn.name,
                master_node=master_tag,
                slave_node=phantom_tag,
                offset=offset,
            ))

        edof_records = []
        for phantom_tag, slave_tag in zip(phantom_tags, slave_list):
            edof_records.append(NodePairRecord(
                kind=ConstraintKind.EQUAL_DOF,
                name=defn.name,
                master_node=phantom_tag,
                slave_node=slave_tag,
                dofs=list(dofs),
            ))

        return NodeToSurfaceRecord(
            kind=ConstraintKind.NODE_TO_SURFACE_SPRING,
            name=defn.name,
            master_node=master_tag,
            slave_nodes=slave_list,
            phantom_nodes=phantom_tags,
            phantom_coords=phantom_coords,
            rigid_link_records=stiff_records,
            equal_dof_records=edof_records,
            dofs=list(dofs),
        )


def collapse_periodic_pairs(
    records: "Sequence[NodePairRecord]",
) -> list[NodePairRecord]:
    """Merge periodic pairs that share nodes onto one master per group.

    Two periodic directions (x and y sides of a square, faces of a box)
    pair a corner or edge node twice, or chain a slave on to another
    slave. ``equalDOF`` cannot express that: under the Transformation
    handler a node constrained twice, or a constrained retained node,
    solves the whole model wrong without a warning. Within one DOF set the
    pairs form groups of nodes that must move together; each group gets
    the one node no pair slaves as master and every other node as its
    slave. A group with no such node (a cycle) or two, or a node tied on
    two different DOF sets, raises.
    """
    by_dofs: dict[tuple[int, ...], list[NodePairRecord]] = {}
    for rec in records:
        by_dofs.setdefault(tuple(int(d) for d in rec.dofs), []).append(rec)
    owner: dict[int, tuple[int, ...]] = {}
    for dofs, recs in by_dofs.items():
        for rec in recs:
            for n in (int(rec.master_node), int(rec.slave_node)):
                if owner.setdefault(n, dofs) != dofs:
                    raise ValueError(
                        f"periodic ties on DOFs {owner[n]} and {dofs} share "
                        f"node {n}; give every periodic tie that meets at a "
                        f"node the same dofs."
                    )
    out: list[NodePairRecord] = []
    for dofs, recs in by_dofs.items():
        parent: dict[int, int] = {}

        def find(n: int) -> int:
            parent.setdefault(n, n)
            while parent[n] != n:
                parent[n] = parent[parent[n]]
                n = parent[n]
            return n

        name_of: dict[int, "str | None"] = {}
        slaves: set[int] = set()
        for rec in recs:
            m, sl = int(rec.master_node), int(rec.slave_node)
            parent[find(m)] = find(sl)
            slaves.add(sl)
            name_of.setdefault(sl, rec.name)
        groups: dict[int, list[int]] = {}
        for n in list(parent):
            groups.setdefault(find(n), []).append(n)
        for members in groups.values():
            roots = [n for n in members if n not in slaves]
            if len(roots) != 1:
                raise ValueError(
                    f"periodic ties over nodes {sorted(members)[:8]} have "
                    f"{len(roots)} free masters {roots[:4]}; each group of "
                    f"tied nodes needs exactly one (a cycle of ties, or a "
                    f"group pinned twice, cannot be written as equalDOF)."
                )
            root = roots[0]
            for n in sorted(members):
                if n != root:
                    out.append(NodePairRecord(
                        kind=ConstraintKind.EQUAL_DOF, name=name_of.get(n),
                        master_node=root, slave_node=n, dofs=list(dofs)))
    return out


__all__ = ["ConstraintResolver", "collapse_periodic_pairs", "not_host_nodes"]
