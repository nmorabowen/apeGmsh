"""MassResolver — pure mesh math that turns MassDef into MassRecord.

Receives raw arrays (node tags, coords, optional connectivity) plus a
mass definition, and returns a list of resolved per-node
:class:`~apeGmsh.mesh.records._masses.MassRecord` entries.  No Gmsh
queries (the composite handles target resolution before calling
here), no solver imports.

Two reduction strategies are supported:

* **lumped** — equal split per node on the translational DOFs listed
  in ``defn.dofs`` (default: 1, 2, 3) plus optional fixed rotational
  inertia from ``defn.rotational``.
* **consistent** — HRZ (Hinton–Rock–Zienkiewicz) diagonal-scaling
  lumping.  Each element's total mass is distributed in proportion to
  ``∫ N_I² dΩ_ref`` (normalized), via :mod:`apeGmsh.fem._hrz`.  For
  first-order elements (tet4, hex8, tri3, quad4, line2, wedge6) the
  weights are all ``1/n`` so this is *bit-identical to lumped*; for
  higher-order elements (tet10, hex20, hex27, tri6, quad8, quad9)
  mid-edge / face / center nodes get their physically-correct larger
  share instead of an incorrect equal split.

  HRZ still emits a strictly *diagonal* nodal mass — it is the correct
  diagonalized mass, not a true consistent matrix.  The off-diagonal
  node coupling of a genuine consistent matrix has no destination
  through ``ops.mass``; for that, use the element's own ``-cMass``
  flag at the OpenSees level and skip this composite for that region.
  The HRZ weights are computed on the reference element (affine
  Jacobian) — exact for parallelepiped/affine elements, a standard
  approximation for curved higher-order ones.
"""
from __future__ import annotations

import numpy as np
from numpy import ndarray

from apeGmsh._kernel.defs.masses import (
    LineMassDef,
    PointMassDef,
    SurfaceMassDef,
    VolumeMassDef,
    check_derive_rotational,
)
from apeGmsh.fem._hrz import (
    hrz_weights,
    reference_quadrature,
    surface_code,
    volume_code,
)
from apeGmsh.fem._shape_functions import (
    compute_jacobian_dets,
    get_shape_functions,
)
from apeGmsh._kernel.records._masses import MassRecord


# ======================================================================
# Helpers
# ======================================================================

# hex8 → 6-tetrahedron decomposition (must match element_volume's hex8 path
# vertex-for-vertex so the vectorized bulk volume is bit-identical to the
# scalar per-element computation).
_HEX8_TETS = (
    (0, 1, 2, 5), (0, 2, 3, 7), (0, 5, 2, 6),
    (0, 5, 6, 7), (0, 7, 2, 6), (0, 4, 5, 7),
)


def _signed_six_volumes(pts: ndarray, a: int, b: int, c: int, d: int) -> ndarray:
    """Per-element ``|(AB) · (AC × AD)|`` for the tet ``(a,b,c,d)``.

    ``pts`` is ``(M, npe, 3)``.  Computed with the SAME primitive order as
    the scalar path (``np.cross`` then a per-row dot) so the result is
    bit-identical to :meth:`MassResolver.element_volume`.
    """
    ab = pts[:, b] - pts[:, a]
    ac = pts[:, c] - pts[:, a]
    ad = pts[:, d] - pts[:, a]
    cr = np.cross(ac, ad)
    dot = ab[:, 0] * cr[:, 0] + ab[:, 1] * cr[:, 1] + ab[:, 2] * cr[:, 2]
    return np.abs(dot) / 6.0


def _accumulate(accum: dict[int, ndarray], node_id: int, vec6: ndarray) -> None:
    """Accumulate a length-6 mass vector into the per-node sum."""
    if node_id in accum:
        accum[node_id] += vec6
    else:
        accum[node_id] = vec6.copy()


def _accum_to_records(accum: dict[int, ndarray], *, name: str | None) -> list[MassRecord]:
    out: list[MassRecord] = []
    for nid, vec in accum.items():
        out.append(MassRecord(
            node_id=int(nid),
            mass=tuple(float(v) for v in vec),
            name=name,
        ))
    return out


def _build_vec6(
    m_share: float,
    dofs: list[int] | tuple[int, ...] | None,
    rotational: tuple[float, float, float] | None,
) -> ndarray:
    """Assemble a length-6 mass vector honoring ``dofs`` + ``rotational``.

    Translational positions are 0,1,2 (1-based DOFs 1,2,3); rotational
    are 3,4,5 (DOFs 4,5,6).  Composes cleanly: ``dofs=[1,2]`` zeroes the
    z-translational slot but leaves the rotational tuple alone.
    """
    vec = np.zeros(6)
    if dofs is None:
        vec[0] = vec[1] = vec[2] = m_share
    else:
        for d in dofs:
            vec[d - 1] = m_share
    if rotational is not None:
        vec[3] = float(rotational[0])
        vec[4] = float(rotational[1])
        vec[5] = float(rotational[2])
    return vec


# ======================================================================
# MassResolver
# ======================================================================

class MassResolver:
    """Convert :class:`MassDef` instances to :class:`MassRecord` lists.

    Pure mesh math — receives raw arrays, returns record lists.
    The composite handles target -> mesh-entity resolution before
    calling these methods.
    """

    def __init__(
        self,
        node_tags: ndarray,
        node_coords: ndarray,
        elem_tags: ndarray | None = None,
        connectivity: ndarray | None = None,
    ) -> None:
        self.node_tags = np.asarray(node_tags, dtype=np.int64)
        self.node_coords = np.asarray(node_coords, dtype=np.float64).reshape(-1, 3)
        self.elem_tags = (
            np.asarray(elem_tags, dtype=np.int64) if elem_tags is not None else None
        )
        self.connectivity = (
            np.asarray(connectivity, dtype=np.int64) if connectivity is not None else None
        )
        self._node_to_idx = {int(t): i for i, t in enumerate(self.node_tags)}

    # ------------------------------------------------------------------
    # Geometry helpers (shared with LoadResolver semantics)
    # ------------------------------------------------------------------

    def coords_of(self, node_id: int) -> ndarray:
        return self.node_coords[self._node_to_idx[int(node_id)]]

    def edge_length(self, n1: int, n2: int) -> float:
        return float(np.linalg.norm(self.coords_of(n1) - self.coords_of(n2)))

    def face_area(self, node_ids: list[int]) -> float:
        if len(node_ids) < 3:
            return 0.0
        p0 = self.coords_of(node_ids[0])
        area = 0.0
        for i in range(1, len(node_ids) - 1):
            p1 = self.coords_of(node_ids[i])
            p2 = self.coords_of(node_ids[i + 1])
            area += 0.5 * float(np.linalg.norm(np.cross(p1 - p0, p2 - p0)))
        return area

    def element_volume(self, conn_row: ndarray) -> float:
        """Volume of one solid element.

        * ``n == 4`` (tet4): exact analytic scalar triple product.
        * ``n == 8`` (hex8): exact 6-tetrahedron decomposition.
        * any other catalog type (wedge6, tet10, hex20, hex27):
          isoparametric ``V = ∫_{Ω_ref} |J(ξ)| dξ`` via the shared
          shape-function Jacobian + reference quadrature — exact for
          affine elements, the standard high-accuracy approximation
          for curved higher-order ones.
        * unknown element type: bounding-box last resort.
        """
        n = len(conn_row)
        pts = np.array([self.coords_of(int(nid)) for nid in conn_row])
        if n == 4:
            # single signed tet volume — shares _signed_six_volumes with the
            # vectorized bulk path so both are bit-identical.
            return float(_signed_six_volumes(pts[None, :, :], 0, 1, 2, 3)[0])
        if n == 8:
            tot = 0.0
            for a, b, c, d in _HEX8_TETS:
                tot += float(_signed_six_volumes(pts[None, :, :], a, b, c, d)[0])
            return float(tot)
        code = volume_code(n)
        if code is not None:
            catalog = get_shape_functions(code)
            if catalog is not None:
                _, dN_fn, geom_kind, _ = catalog
                qp, qw = reference_quadrature(code)
                detJ = compute_jacobian_dets(
                    qp, pts[None, :, :], dN_fn, geom_kind,
                )[0]
                return float(np.sum(qw * detJ))
        # Unknown element type (pyramid, wedge15, …) — bbox last resort.
        mn, mx = pts.min(axis=0), pts.max(axis=0)
        return float(np.prod(mx - mn))

    def element_volumes_bulk(self, elements: "list[ndarray]") -> ndarray:
        """Vectorized volumes for a list of element connectivities.

        Bit-identical to ``[self.element_volume(e) for e in elements]`` but
        groups by node count and computes the hex8 / tet4 bulk (the common
        solid-mesh case) with a few whole-array passes instead of per-element
        ``np.cross`` — the per-element loop spent ~95% of its time in
        ``np.cross`` axis-handling overhead (648k tiny calls for a 108k-hex
        model).  Non-hex8/tet4 types fall back to the scalar path.
        """
        m = len(elements)
        vols = np.empty(m, dtype=np.float64)
        by_n: dict[int, list[int]] = {}
        for i, row in enumerate(elements):
            by_n.setdefault(len(row), []).append(i)
        for n, idxs in by_n.items():
            if n in (8, 4):
                pos = np.asarray(idxs, dtype=np.intp)
                conn = np.stack([np.asarray(elements[i]) for i in idxs])  # (M,n)
                conn_idx = np.array(
                    [[self._node_to_idx[int(t)] for t in row] for row in conn],
                    dtype=np.intp,
                )
                pts = self.node_coords[conn_idx]  # (M, n, 3)
                if n == 8:
                    tot = np.zeros(len(idxs), dtype=np.float64)
                    for a, b, c, d in _HEX8_TETS:
                        tot += _signed_six_volumes(pts, a, b, c, d)
                else:  # n == 4
                    tot = _signed_six_volumes(pts, 0, 1, 2, 3)
                vols[pos] = tot
            else:
                for i in idxs:
                    vols[i] = self.element_volume(elements[i])
        return vols

    # ------------------------------------------------------------------
    # Lumped mass — translational only, equal split per node
    # ------------------------------------------------------------------

    def resolve_point_lumped(
        self,
        defn: PointMassDef,
        node_set: set[int],
    ) -> list[MassRecord]:
        """Apply the same point mass to every node in *node_set*.

        Honors ``defn.dofs`` (translational mask) and
        ``defn.rotational`` (rotational inertia tuple).
        """
        vec = _build_vec6(float(defn.mass), defn.dofs, defn.rotational)
        accum: dict[int, ndarray] = {}
        for nid in node_set:
            _accumulate(accum, nid, vec)
        return _accum_to_records(accum, name=defn.name)

    def resolve_line_lumped(
        self,
        defn: LineMassDef,
        edges: list[tuple[int, int]],
    ) -> list[MassRecord]:
        """Distribute line mass by tributary length.

        Each node receives ``ρₗ × Σ(adjacent_edge_length / 2)`` of
        translational mass on the DOFs listed in ``defn.dofs``
        (default: 1, 2, 3).  ``defn.rotational`` (if set) attaches
        a fixed rotational inertia to every receiving node.
        """
        rho_l = float(defn.linear_density)
        dofs = defn.dofs
        rot = defn.rotational
        accum: dict[int, ndarray] = {}
        for n1, n2 in edges:
            half_L = 0.5 * self.edge_length(n1, n2)
            m_share = rho_l * half_L
            vec = _build_vec6(m_share, dofs, rot)
            _accumulate(accum, n1, vec)
            _accumulate(accum, n2, vec)
        return _accum_to_records(accum, name=defn.name)

    def resolve_surface_lumped(
        self,
        defn: SurfaceMassDef,
        faces: list[list[int]],
    ) -> list[MassRecord]:
        """Distribute surface mass by tributary area.

        Honors ``defn.dofs`` (translational mask) and
        ``defn.rotational`` (rotational inertia tuple).
        """
        rho_a = float(defn.areal_density)
        dofs = defn.dofs
        rot = defn.rotational
        accum: dict[int, ndarray] = {}
        for face in faces:
            A = self.face_area(face)
            if A <= 0:
                continue
            m_share = rho_a * A / len(face)
            vec = _build_vec6(m_share, dofs, rot)
            for nid in face:
                _accumulate(accum, int(nid), vec)
        return _accum_to_records(accum, name=defn.name)

    def resolve_volume_lumped(
        self,
        defn: VolumeMassDef,
        elements: list[ndarray],
    ) -> list[MassRecord]:
        """Distribute volume mass equally to element nodes (lumped).

        Honors ``defn.dofs`` (translational mask) and
        ``defn.rotational`` (rotational inertia tuple).
        """
        rho = float(defn.density)
        dofs = defn.dofs
        rot = defn.rotational
        accum: dict[int, ndarray] = {}
        vols = self.element_volumes_bulk(elements)
        for conn_row, V in zip(elements, vols):
            V = float(V)
            if V <= 0:
                continue
            m_share = rho * V / len(conn_row)
            vec = _build_vec6(m_share, dofs, rot)
            for nid in conn_row:
                _accumulate(accum, int(nid), vec)
        return _accum_to_records(accum, name=defn.name)

    # ------------------------------------------------------------------
    # Consistent mass — full ∫ρ N N dV (couples nodes within element)
    # ------------------------------------------------------------------

    def resolve_point_consistent(
        self,
        defn: PointMassDef,
        node_set: set[int],
    ) -> list[MassRecord]:
        """Point mass is unambiguous — same as lumped."""
        return self.resolve_point_lumped(defn, node_set)

    def resolve_line_consistent(
        self,
        defn: LineMassDef,
        edges: list[tuple[int, int]],
    ) -> list[MassRecord]:
        """Consistent line mass for 2-node line element.

        For a line element with constant linear density ρₗ and length L::

            M_consistent = ρₗL/6 · [[2, 1], [1, 2]]

        Each node receives the diagonal entry (2ρₗL/6) plus a coupling
        term to the other node (ρₗL/6).  Lumped is `M = ρₗL/2 · I`,
        so the diagonal sum is the same — but consistent has
        off-diagonal coupling.

        Per-node accumulation matches lumped at the diagonal level
        (2ρₗL/6 + ρₗL/6 = ρₗL/2).  This implementation emits the
        diagonal-equivalent (which matches lumped numerically for
        2-node lines) — true off-diagonal coupling requires the
        solver to support consistent element mass via ``-cMass``
        or equivalent.
        """
        rho_l = float(defn.linear_density)
        accum: dict[int, ndarray] = {}
        for n1, n2 in edges:
            L = self.edge_length(n1, n2)
            # Consistent diagonal contribution: (2/6 + 1/6)·ρₗL = ρₗL/2
            m_share = 0.5 * rho_l * L
            vec = np.array([m_share, m_share, m_share, 0.0, 0.0, 0.0])
            _accumulate(accum, n1, vec)
            _accumulate(accum, n2, vec)
        return _accum_to_records(accum, name=defn.name)

    def _hrz_distribute(
        self,
        accum: dict[int, ndarray],
        conn,
        m_elem: float,
        gmsh_code: "int | None",
        dofs,
        rot,
    ) -> None:
        """Spread one element's total mass to its nodes via HRZ weights.

        HRZ (Hinton–Rock–Zienkiewicz) lumping distributes ``m_elem`` in
        proportion to ``∫ N_I² dΩ_ref`` (normalized).  For first-order
        elements every weight is ``1/n`` so this is bit-identical to
        equal-share.  For higher-order elements mid-edge / face / center
        nodes get their physically-correct larger share.

        Falls back to equal-share if ``gmsh_code`` is unknown (an
        element type not in the shape-function catalog).
        """
        n = len(conn)
        if gmsh_code is None:
            weights = [1.0 / n] * n
        else:
            weights = hrz_weights(gmsh_code)
            if len(weights) != n:
                # Connectivity node count disagrees with the catalog
                # entry (unexpected ordering / partial element) — stay
                # safe with equal-share rather than mis-weighting.
                weights = [1.0 / n] * n
        for w, nid in zip(weights, conn):
            _accumulate(accum, int(nid), _build_vec6(m_elem * w, dofs, rot))

    def _hrz_distribute_derived(
        self,
        accum: dict[int, ndarray],
        conn,
        rho: float,
        m_elem: float,
        gmsh_code: "int | None",
        dofs,
    ) -> None:
        """HRZ translational split + shape-function-derived rotational.

        Translational mass is HRZ-distributed exactly as
        :meth:`_hrz_distribute`.  In addition, each node gets the
        parallel-axis rotational inertia

            I_xx^(I) = ρ ∫ N_I (y²+z²) dΩ − M_I (y_I²+z_I²)   (cyclic)

        where ``M_I = m_elem · w_I`` is the node's HRZ translational
        share and ``x, y, z`` are measured from the **element's own
        reference point**, the mean of its node coordinates.  The
        global origin does not enter, so a rigid shift of the model
        leaves every nodal value unchanged.

        Per element, ``Σ M_I r⊥,I² + Σ I^(I)`` equals ``ρ ∫ r⊥² dΩ``
        about the reference point (the N_I sum to one), as far as the
        element's quadrature rule integrates it.  About any
        other point it is exact when the HRZ masses reproduce the
        element's centre of mass: affine elements.  On the others
        (non-parallelogram quads, tapered hexes, curved order-2
        elements) the assembled inertia keeps a small error, linear in
        the offset between the HRZ centre and the true centre of mass
        and in the distance from the element to the point.  That error
        belongs to the translational masses, not to these values.  A
        hex tapered along its height adds a smaller one: the 2-point
        rule under-integrates its second moments.  On a hex with warped
        faces the element mass ``m_elem`` itself is off, because
        :meth:`element_volume` splits the hex into six tets: 4.35 % on a
        unit cube with one top corner raised to 1.6, low or high
        depending on the corner.

        Per-node emitted Ixx/Iyy/Izz are usually **negative** — they
        are parallel-axis corrections, not standalone inertias.  The
        physical guarantee is on the assembled Ixx, Iyy and Izz, not per
        node, so the caller must have opted in with ``"rigid_body"``:
        every node tied to one rigid body in all six DOFs.

        ``dofs`` masks the translational masses only; the inertias are
        those that correct the full ``M_I``.  With a direction masked
        the assembled Ixx, Iyy and Izz are not the continuum ones, and
        some can be negative.

        The products of inertia keep the excess of plain lumping, which
        a diagonal nodal mass cannot take off.  It is zero on rectangles
        and boxes with edges along the global axes.  On other elements
        the assembled inertia tensor can be indefinite.

        If ``gmsh_code`` is unknown (element type not in the catalog)
        the rotational integral cannot be evaluated; the node gets
        HRZ translational mass with zero rotational inertia.
        """
        n = len(conn)
        coords = np.array(
            [self.coords_of(int(nid)) for nid in conn], dtype=float,
        )
        catalog = (
            get_shape_functions(gmsh_code)
            if gmsh_code is not None else None
        )
        if catalog is None:
            # No shape functions — equal-share translational, no
            # derived rotational.
            for nid in conn:
                _accumulate(
                    accum, int(nid),
                    _build_vec6(m_elem / n, dofs, None),
                )
            return

        N_fn, dN_fn, geom_kind, _ = catalog
        weights = hrz_weights(gmsh_code)
        if len(weights) != n:
            weights = [1.0 / n] * n
        weights = np.asarray(weights, dtype=float)

        qp, qw = reference_quadrature(gmsh_code)
        # Everything below is measured from the element's reference point,
        # not the global origin: about the origin, a non-affine element
        # keeps a term proportional to its distance from it, and an affine
        # one loses precision by subtracting two large numbers.
        coords = coords - coords.mean(axis=0)
        N = N_fn(qp)                                   # (nq, n)
        detJ = compute_jacobian_dets(
            qp, coords[None, :, :], dN_fn, geom_kind,
        )[0]                                            # (nq,)
        xq = N @ coords                                 # (nq, 3) IP from ref
        wJ = qw * detJ                                  # (nq,)

        # Second moments  S_ii^(I) = ρ ∫ N_I r_⊥² dΩ
        rxx = xq[:, 1] ** 2 + xq[:, 2] ** 2             # for Ixx (y²+z²)
        ryy = xq[:, 0] ** 2 + xq[:, 2] ** 2             # for Iyy (x²+z²)
        rzz = xq[:, 0] ** 2 + xq[:, 1] ** 2             # for Izz (x²+y²)
        Sxx = rho * (N * (wJ * rxx)[:, None]).sum(axis=0)   # (n,)
        Syy = rho * (N * (wJ * ryy)[:, None]).sum(axis=0)
        Szz = rho * (N * (wJ * rzz)[:, None]).sum(axis=0)

        m_node = m_elem * weights                       # (n,) HRZ trans.
        Ixx = Sxx - m_node * (coords[:, 1] ** 2 + coords[:, 2] ** 2)
        Iyy = Syy - m_node * (coords[:, 0] ** 2 + coords[:, 2] ** 2)
        Izz = Szz - m_node * (coords[:, 0] ** 2 + coords[:, 1] ** 2)

        for i, nid in enumerate(conn):
            vec = _build_vec6(float(m_node[i]), dofs, None)
            vec[3] = float(Ixx[i])
            vec[4] = float(Iyy[i])
            vec[5] = float(Izz[i])
            _accumulate(accum, int(nid), vec)

    def resolve_surface_consistent(
        self,
        defn: SurfaceMassDef,
        faces: list[list[int]],
    ) -> list[MassRecord]:
        """HRZ-lumped surface mass.

        Distributes ``ρ_a · A`` per face to its nodes using HRZ
        weights keyed by node count (tri3/quad4 → equal-share by
        construction; tri6/quad8/quad9 → mid-side nodes correctly
        weighted).  Honors ``defn.dofs`` and ``defn.rotational``.
        """
        rho_a = float(defn.areal_density)
        dofs = defn.dofs
        rot = defn.rotational
        derive = check_derive_rotational(
            defn.derive_rotational, rotational=rot, reduction=defn.reduction)
        accum: dict[int, ndarray] = {}
        for face in faces:
            A = self.face_area(face)
            if A <= 0:
                continue
            code = surface_code(len(face))
            if derive:
                self._hrz_distribute_derived(
                    accum, face, rho_a, rho_a * A, code, dofs,
                )
            else:
                self._hrz_distribute(
                    accum, face, rho_a * A, code, dofs, rot,
                )
        return _accum_to_records(accum, name=defn.name)

    def resolve_volume_consistent(
        self,
        defn: VolumeMassDef,
        elements: list[ndarray],
    ) -> list[MassRecord]:
        """HRZ-lumped volume mass.

        Distributes ``ρ · V`` per element to its nodes using HRZ
        weights keyed by node count (tet4/hex8/wedge6 → equal-share by
        construction; tet10/hex20/hex27 → higher-order nodes correctly
        weighted).  Honors ``defn.dofs`` and ``defn.rotational``.

        The element volume comes from :meth:`element_volume`, now
        isoparametric (``∫|J|dξ``) for every catalog element type —
        exact for tet4 / hex8 / affine higher-order, high-accuracy for
        curved higher-order.  The HRZ *distribution* is correct
        regardless.
        """
        rho = float(defn.density)
        dofs = defn.dofs
        rot = defn.rotational
        derive = check_derive_rotational(
            defn.derive_rotational, rotational=rot, reduction=defn.reduction)
        accum: dict[int, ndarray] = {}
        vols = self.element_volumes_bulk(elements)
        for conn_row, V in zip(elements, vols):
            V = float(V)
            if V <= 0:
                continue
            code = volume_code(len(conn_row))
            if derive:
                self._hrz_distribute_derived(
                    accum, conn_row, rho, rho * V, code, dofs,
                )
            else:
                self._hrz_distribute(
                    accum, conn_row, rho * V, code, dofs, rot,
                )
        return _accum_to_records(accum, name=defn.name)


__all__ = ["MassResolver"]
