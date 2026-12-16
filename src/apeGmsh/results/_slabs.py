"""Slab dataclasses returned by ``ResultsReader`` implementations.

A slab carries one component's values plus enough location metadata
that the caller can interpret each row without re-deriving it. They
are numpy-native and immutable; the viewer wraps them in ``xarray``
when it wants labeled axes.

Shape conventions (single-stage, post-stitching across partitions):

================  ========================  =================================================
Slab              ``values`` shape          Location index fields
================  ========================  =================================================
NodeSlab          ``(T, N)``                ``node_ids: (N,)``
ElementSlab       ``(T, E, npe)``           ``element_ids: (E,)``
LineStationSlab   ``(T, sum_S)``            ``element_index, station_natural_coord: (sum_S,)``
GaussSlab         ``(T, sum_GP)``           ``element_index: (sum_GP,)``,
                                            ``natural_coords: (sum_GP, dim)``
FiberSlab         ``(T, sum_F)``            ``element_index, gp_index, y, z, area,
                                            material_tag: (sum_F,)``,
                                            ``station_natural_coord: (sum_F,) | None``
LayerSlab         ``(T, sum_L)``            ``element_index, gp_index, layer_index,
                                            sub_gp_index, thickness: (sum_L,)``
ParticleSlab      ``(S, nComp)`` ragged     ``particle_ids: (S,)``, ``offsets: (T+1,)``
AemBlockSlab      ``(T, B[, nComp])``       ``block_ids: (B,)``, ``step: (T,)``
AemInterfaceSlab  ``(T, I[, nComp])``       ``interface_ids: (I,)``, ``block_pairs: (I, 2)``, ``step: (T,)``
================  ========================  =================================================

``GaussCensus`` is not a slab: it is the subset of ONE ``GaussSlab``
time row that met a predicate (see ``Results.elements.gauss``'s
``tension_census`` / ``corner_census``).

For a single time step (``time_slice`` was a scalar), ``T`` is 1 and
the leading axis is preserved — the caller can squeeze if desired.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from numpy import ndarray


@dataclass(frozen=True)
class LocalAxes:
    """Per-element local coordinate frames (beam / shell orientation).

    Read from a ``.ladruno`` ``MODEL/LOCAL_AXES`` group — the orientation a
    ``.mpco`` does **not** carry for beam-columns (so apeGmsh can orient
    line / section-force diagrams straight from ``.ladruno`` for wired
    element classes, instead of the native ``vecxz`` path).

    ``quaternions`` are scalar-first ``(w, x, y, z)``, mapping global →
    element-local at the reference configuration. The local axes are the
    **rows** of the rotation matrix (OpenSees ``quatFromMat`` stores the
    transpose convention), so ``matrices[k]`` has row 0 = local x, row 1 =
    local y, row 2 = local z — each expressed in global coordinates.
    Elements with no recorded frame get the identity quaternion.
    """

    element_ids: ndarray         # (n,)
    quaternions: ndarray         # (n, 4) scalar-first (w, x, y, z)

    @property
    def matrices(self) -> ndarray:
        """``(n, 3, 3)`` per-element rotations; **rows are the local axes**
        in global coordinates."""
        q = np.asarray(self.quaternions, dtype=np.float64).reshape(-1, 4)
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        m = np.empty((q.shape[0], 3, 3), dtype=np.float64)
        m[:, 0, 0] = 1 - 2 * (y * y + z * z)
        m[:, 0, 1] = 2 * (x * y - z * w)
        m[:, 0, 2] = 2 * (x * z + y * w)
        m[:, 1, 0] = 2 * (x * y + z * w)
        m[:, 1, 1] = 1 - 2 * (x * x + z * z)
        m[:, 1, 2] = 2 * (y * z - x * w)
        m[:, 2, 0] = 2 * (x * z - y * w)
        m[:, 2, 1] = 2 * (y * z + x * w)
        m[:, 2, 2] = 1 - 2 * (x * x + y * y)
        return m

    @property
    def x_axis(self) -> ndarray:
        """``(n, 3)`` — each element's local x-axis (beam axis) in global coords."""
        return self.matrices[:, 0, :]

    @property
    def y_axis(self) -> ndarray:
        """``(n, 3)`` — each element's local y-axis in global coords."""
        return self.matrices[:, 1, :]

    @property
    def z_axis(self) -> ndarray:
        """``(n, 3)`` — each element's local z-axis in global coords."""
        return self.matrices[:, 2, :]


@dataclass(frozen=True)
class NodeSlab:
    """Node-level result values."""
    component: str
    values: ndarray              # (T, N)
    node_ids: ndarray            # (N,)
    time: ndarray                # (T,)

    def item(self) -> float:
        """The slab's one value, as a ``float`` (ADR 0115 D3).

        Raises :class:`ValueError` unless ``values`` holds exactly one
        value: one node at one time step. Narrow the read first, by node
        (``label=``, ``pg=``, ``ids=``) and by time (``time=-1``). It
        replaces ``.values[-1, 0]``, which answers silently from whatever
        the slab holds.
        """
        values = np.asarray(self.values)
        if values.size != 1:
            raise ValueError(
                f"NodeSlab.item(): {self.component!r} holds {values.size} "
                f"values (shape {values.shape}: time steps x nodes); item() "
                "needs exactly one. Narrow the read to one node "
                "(label=, pg=, ids=) and one step (time=-1)."
            )
        return float(values.reshape(-1)[0])


@dataclass(frozen=True)
class ElementSlab:
    """Per-element-node values (e.g. globalForce / localForce)."""
    component: str
    values: ndarray              # (T, E, npe)
    element_ids: ndarray         # (E,)
    time: ndarray                # (T,)


@dataclass(frozen=True)
class LineStationSlab:
    """Beam line-diagram values per integration station."""
    component: str
    values: ndarray              # (T, sum_S)
    element_index: ndarray       # (sum_S,) — parent element per row
    station_natural_coord: ndarray  # (sum_S,) — in [-1, +1]
    time: ndarray                # (T,)
    # Per-row beam local frame (scalar-first quaternion, global→local at
    # reference), row-aligned with ``element_index``. Populated from
    # ``.ladruno`` ``MODEL/LOCAL_AXES`` so a consumer can orient the diagram
    # by the recorder's true cross-section roll instead of guessing from
    # node geometry. ``None`` when no frames are recorded (e.g. trusses, or
    # readers — MPCO/native — that carry no LOCAL_AXES); rows for elements
    # without a recorded frame are filled with NaN so the consumer can fall
    # back to geometry per element.
    local_axes_quaternion: Optional[ndarray] = None  # (sum_S, 4) or None


@dataclass(frozen=True)
class GaussSlab:
    """Continuum Gauss-point values.

    ``natural_coords`` are gmsh reference coordinates for every family:
    ``[-1, +1]^d`` for lines, quads and hexes, and ``(u, v[, w])`` on the
    unit simplex for triangles and tets, where node 0 carries
    ``1 - u - v[ - w]`` and node ``k`` the ``k``-th coordinate (the frame
    the gmsh shape functions in :mod:`apeGmsh.fem._shape_functions` take).
    Every reader converts its source's frame to this once, at the source
    (#2228): an element's barycentric rule is never passed through. To get
    global coordinates, call ``slab.global_coords(fem)`` — interpolates
    through the bound ``FEMData``'s element shape functions for hex8 /
    quad4, falling back to a centroid + bbox-scaled approximation for
    element types that don't yet have explicit shape-fn support.
    """
    component: str
    values: ndarray              # (T, sum_GP)
    element_index: ndarray       # (sum_GP,)
    natural_coords: ndarray      # (sum_GP, dim)
    local_axes_quaternion: Optional[ndarray]  # (E, 4) for shells, else None
    time: ndarray                # (T,)

    def global_coords(self, fem) -> ndarray:
        """Map per-GP natural coords to ``(sum_GP, 3)`` world coords.

        Uses element shape functions for supported types (hex8, quad4);
        falls back to ``centroid + 0.5 * bbox_span * natural`` for
        others — visualization-faithful for axis-aligned elements.
        """
        from ._gauss_world_coords import compute_global_coords
        return compute_global_coords(self, fem)


@dataclass(frozen=True)
class GaussCensus:
    """The Gauss points of a :class:`GaussSlab` that met a predicate.

    A census answers "how many, and where" at ONE instant — the count
    plus the location metadata needed to draw or tabulate the matching
    points. It carries the same ``element_index`` / ``natural_coords``
    pair a :class:`GaussSlab` does, so
    :meth:`global_coords` behaves identically.

    ``count`` is ``element_index.size``; ``examined`` is how many Gauss
    points the predicate ran over, so ``count / examined`` is the
    fraction without a second read. Both are needed: a census of 12 is
    a different fact at 40 Gauss points than at 40 000.
    """
    component: str               # the component the predicate ran on
    predicate: str               # human-readable, e.g. "mean_stress >= 0"
    count: int
    examined: int
    values: ndarray              # (count,) the matching values
    element_index: ndarray       # (count,)
    natural_coords: ndarray      # (count, dim)
    time: float                  # the instant the census was taken at

    def global_coords(self, fem) -> ndarray:
        """Map the matching GPs to ``(count, 3)`` world coords.

        Same reconstruction (and same
        :class:`~apeGmsh.results._gauss_world_coords.WarnGaussCoordsApproximate`
        caveat) as :meth:`GaussSlab.global_coords`.
        """
        from ._gauss_world_coords import compute_global_coords_from_arrays
        return compute_global_coords_from_arrays(
            self.element_index, self.natural_coords, fem,
        )


@dataclass(frozen=True)
class FiberSlab:
    """Fiber-level values within fiber-section GPs."""
    component: str
    values: ndarray              # (T, sum_F)
    element_index: ndarray       # (sum_F,) — parent element
    gp_index: ndarray            # (sum_F,) — parent GP within element
    y: ndarray                   # (sum_F,) — section-local y
    z: ndarray                   # (sum_F,) — section-local z
    area: ndarray                # (sum_F,)
    material_tag: ndarray        # (sum_F,)
    time: ndarray                # (T,)
    # Per-row station natural coordinate ξ ∈ [-1, +1] along the parent
    # beam — the TRUE integration-point location from the recorder
    # (MPCO ``GP_X`` / .ladruno ``QUADRATURE/GP_PARAM`` / live
    # ``integrationPoints``), not a synthesized spread. ``None`` when
    # the reader carries no station info at all (e.g. files written
    # before this field existed); NaN rows for elements whose rule is
    # unknown — consumers fall back per element (and say so, ADR 0056
    # INV-6).
    station_natural_coord: Optional[ndarray] = None  # (sum_F,) or None


@dataclass(frozen=True)
class LayerSlab:
    """Layered shell layer values (one row per (elem, surf_gp, layer, sub_gp))."""
    component: str
    values: ndarray              # (T, sum_L)
    element_index: ndarray       # (sum_L,)
    gp_index: ndarray            # (sum_L,) — surface GP
    layer_index: ndarray         # (sum_L,)
    sub_gp_index: ndarray        # (sum_L,) — through-thickness GP
    thickness: ndarray           # (sum_L,)
    local_axes_quaternion: ndarray  # (sum_L, 4)
    time: ndarray                # (T,)


@dataclass(frozen=True)
class ParticleSlab:
    """Particle values in the file's own ragged layout (ADR 0134 D4).

    Particles move, appear and disappear, so an output's particle count
    varies. The slab keeps the ``.ladruno`` CSR layout (contract 232a
    §2.5): output ``k`` is rows ``offsets[k]:offsets[k + 1]`` of
    ``values`` and ``particle_ids``.

    ================  =============================================
    ``values``        ``(S, nComp)``, concatenated over outputs
    ``particle_ids``  ``(S,)``, sorted within each output
    ``offsets``       ``(T + 1,)``, ``offsets[0] = 0``, ``offsets[T] = S``
    ``time``          ``(T,)`` the Domain time; it may restart in a stage
    ``step``          ``(T,)`` the Domain commit tag, strictly increasing
    ``registry_ids``  ``(M,)`` the stage registry rows this read covers
    ``components``    ``nComp`` labels, as the file spells them
    ================  =============================================

    Outputs are keyed by index or ``step``, never by ``time``.
    """

    component: str
    values: ndarray              # (S, nComp)
    particle_ids: ndarray        # (S,)
    offsets: ndarray             # (T + 1,)
    time: ndarray                # (T,)
    step: ndarray                # (T,)
    registry_ids: ndarray        # (M,)
    components: tuple[str, ...]

    @property
    def n_outputs(self) -> int:
        return int(np.asarray(self.offsets).size - 1)

    def output(self, k: int) -> "tuple[ndarray, ndarray]":
        """Output ``k``'s ``(particle_ids (n,), values (n, nComp))``."""
        n = self.n_outputs
        if not -n <= k < n:
            raise IndexError(
                f"ParticleSlab.output({k}): {self.component!r} holds {n} "
                "output(s)."
            )
        k = k % n
        a, b = int(self.offsets[k]), int(self.offsets[k + 1])
        return self.particle_ids[a:b], self.values[a:b]

    def dense(self) -> ndarray:
        """``(T, M, nComp)`` aligned to :attr:`registry_ids`, ``NaN`` where a
        particle is absent from an output."""
        values = np.asarray(self.values)
        reg = np.asarray(self.registry_ids, dtype=np.int64)
        ids = np.asarray(self.particle_ids, dtype=np.int64)
        out = np.full(
            (self.n_outputs, reg.size, values.shape[1]), np.nan,
            dtype=np.result_type(values.dtype, np.float32),
        )
        if ids.size == 0:
            return out
        pos = np.searchsorted(reg, ids)
        bad = (pos >= reg.size) | (reg[np.minimum(pos, reg.size - 1)] != ids)
        if bool(bad.any()):
            raise ValueError(
                f"ParticleSlab.dense(): {self.component!r} holds particle "
                f"id(s) {np.unique(ids[bad])[:10].tolist()} that are not "
                "in its registry (contract C2-ID)."
            )
        rows = np.repeat(np.arange(self.n_outputs), np.diff(self.offsets))
        out[rows, pos, :] = values
        return out

    def item(self) -> float:
        """The slab's one value, as a ``float`` (ADR 0115 D3).

        Raises :class:`ValueError` unless ``values`` holds exactly one
        value: one particle, one component, one output. Narrow the read
        by particle (``ids=``), component (``"FIELD/label"``) and output
        (``time=-1``) first.
        """
        values = np.asarray(self.values)
        if values.size != 1:
            raise ValueError(
                f"ParticleSlab.item(): {self.component!r} holds "
                f"{values.size} values ({self.n_outputs} output(s), "
                f"{values.shape[0]} row(s) x {values.shape[1] if values.ndim == 2 else 1} "
                "component(s)); item() needs exactly one. Narrow the read "
                "to one particle (ids=), one component ('FIELD/label') "
                "and one output (time=-1)."
            )
        return float(values.reshape(-1)[0])


@dataclass(frozen=True)
class AemBlockSlab:
    """Dense hyperslab-backed AEM rigid-block result values (ADR 0142 D4).

    ================  =============================================
    ``values``        ``(T, B)`` scalar or ``(T, B, nComp)`` vector
    ``block_ids``     ``(B,)`` int64 block ids
    ``step``          ``(T,)`` int64 Domain commit tags
    ``time``          ``(T,)`` float64 simulation time
    ``components``    component labels as stored / derived
    ================  =============================================
    """

    component: str
    values: ndarray              # (T, B) or (T, B, nComp)
    block_ids: ndarray           # (B,)
    step: ndarray                # (T,)
    time: ndarray                # (T,)
    components: tuple[str, ...] = ()

    @property
    def n_outputs(self) -> int:
        return int(np.asarray(self.step).size)

    def output(self, k: int) -> "tuple[ndarray, ndarray]":
        """Output ``k``'s ``(block_ids (B,), values[k])``."""
        n = self.n_outputs
        if not -n <= k < n:
            raise IndexError(
                f"AemBlockSlab.output({k}): {self.component!r} holds {n} "
                "output(s)."
            )
        return self.block_ids, self.values[k % n]

    def item(self) -> float:
        """The slab's one value, as a ``float`` (ADR 0115 D3, ADR 0142 D4).

        Raises :class:`ValueError` unless ``values`` holds exactly one
        scalar value (one block, one output, one component).
        """
        values = np.asarray(self.values)
        if values.size != 1:
            raise ValueError(
                f"AemBlockSlab.item() expects a single value, got shape "
                f"{values.shape} ({values.size} values) for "
                f"{self.component!r}. Narrow the read with ids= and time=/step=."
            )
        return float(values.reshape(-1)[0])


@dataclass(frozen=True)
class AemInterfaceSlab:
    """Dense hyperslab-backed AEM dual-interface result values (ADR 0142 D4).

    ==================  =====================================================
    ``values``          ``(T, I)`` scalar or ``(T, I, nComp)`` vector
    ``interface_ids``   ``(I,)`` int64 interface ids
    ``block_pairs``     ``(I, 2)`` int64 ``(bi, bj)`` 0-based block positions
    ``step``            ``(T,)`` int64 Domain commit tags
    ``time``            ``(T,)`` float64 simulation time
    ``components``      component labels as stored / derived
    ==================  =====================================================
    """

    component: str
    values: ndarray              # (T, I) or (T, I, nComp)
    interface_ids: ndarray       # (I,)
    block_pairs: ndarray         # (I, 2)
    step: ndarray                # (T,)
    time: ndarray                # (T,)
    components: tuple[str, ...] = ()

    @property
    def n_outputs(self) -> int:
        return int(np.asarray(self.step).size)

    def output(self, k: int) -> "tuple[ndarray, ndarray, ndarray]":
        """Output ``k``'s ``(interface_ids (I,), block_pairs (I, 2), values[k])``."""
        n = self.n_outputs
        if not -n <= k < n:
            raise IndexError(
                f"AemInterfaceSlab.output({k}): {self.component!r} holds {n} "
                "output(s)."
            )
        return self.interface_ids, self.block_pairs, self.values[k % n]

    def item(self) -> float:
        """The slab's one value, as a ``float`` (ADR 0115 D3, ADR 0142 D4).

        Raises :class:`ValueError` unless ``values`` holds exactly one
        scalar value (one interface, one output, one component).
        """
        values = np.asarray(self.values)
        if values.size != 1:
            raise ValueError(
                f"AemInterfaceSlab.item() expects a single value, got shape "
                f"{values.shape} ({values.size} values) for "
                f"{self.component!r}. Narrow the read with ids= and time=/step=."
            )
        return float(values.reshape(-1)[0])


@dataclass(frozen=True)
class AemRebarSlab:
    """Dense hyperslab-backed AEM rebar result values (ADR 0142 Slice 5, minor 4).

    ================  =====================================================
    ``values``        ``(T, R)`` scalar (``STRAIN``, ``STRESS``, ``STATE_CODE``)
    ``rebar_ids``     ``(R,)`` int32/int64 rebar ids
    ``iface_index``   ``(R,)`` int32 0-based host interface indices
    ``step``          ``(T,)`` int64 Domain commit tags
    ``time``          ``(T,)`` float64 simulation time
    ``components``    component labels as stored
    ================  =====================================================
    """

    component: str
    values: ndarray              # (T, R)
    rebar_ids: ndarray           # (R,)
    iface_index: ndarray         # (R,)
    step: ndarray                # (T,)
    time: ndarray                # (T,)
    components: tuple[str, ...] = ()

    @property
    def n_outputs(self) -> int:
        return int(np.asarray(self.step).size)

    def output(self, k: int) -> "tuple[ndarray, ndarray, ndarray]":
        """Output ``k``'s ``(rebar_ids (R,), iface_index (R,), values[k])``."""
        n = self.n_outputs
        if not -n <= k < n:
            raise IndexError(
                f"AemRebarSlab.output({k}): {self.component!r} holds {n} "
                "output(s)."
            )
        return self.rebar_ids, self.iface_index, self.values[k % n]

    def item(self) -> float:
        """The slab's one value, as a ``float`` (ADR 0115 D3, ADR 0142 Slice 5)."""
        values = np.asarray(self.values)
        if values.size != 1:
            raise ValueError(
                f"AemRebarSlab.item() expects a single value, got shape "
                f"{values.shape} ({values.size} values) for "
                f"{self.component!r}. Narrow the read with ids= and time=/step=."
            )
        return float(values.reshape(-1)[0])


@dataclass(frozen=True)
class AemContactSlab:
    """CSR ragged AEM active-contact force slab (ADR 0142 Slice 5, minor 4).

    ================  =====================================================
    ``points``        ``(C, ndm)`` float64 world contact points
    ``force``         ``(C, ndm)`` float64 world contact force on ``pair_ids[:, 0]``
    ``pair_ids``      ``(C, 2)`` int32 ``[block_id_i, block_id_j_or_-1]``
    ``offsets``       ``(T + 1,)`` int64 CSR offsets per output
    ``step``          ``(T,)`` int64 Domain commit tags
    ``time``          ``(T,)`` float64 simulation time
    ================  =====================================================
    """

    points: ndarray              # (C, ndm)
    force: ndarray               # (C, ndm)
    pair_ids: ndarray            # (C, 2)
    offsets: ndarray             # (T + 1,)
    step: ndarray                # (T,)
    time: ndarray                # (T,)

    @property
    def n_outputs(self) -> int:
        return int(np.asarray(self.offsets).size - 1)

    def output(self, k: int) -> "tuple[ndarray, ndarray, ndarray]":
        """Output ``k``'s ``(points (c, ndm), force (c, ndm), pair_ids (c, 2))``."""
        n = self.n_outputs
        if not -n <= k < n:
            raise IndexError(
                f"AemContactSlab.output({k}): contact slab holds {n} output(s)."
            )
        kk = k % n
        a, b = int(self.offsets[kk]), int(self.offsets[kk + 1])
        return self.points[a:b], self.force[a:b], self.pair_ids[a:b]


@dataclass(frozen=True)
class ElementActiveSlab:
    """Per-step FE element ``ACTIVE`` mask from ``RESULTS/ON_ELEMENTS/ACTIVE``.

    ================  =====================================================
    ``values``        ``(T, E)`` uint8 mask (``1`` = active, ``0`` = deactivated)
    ``element_ids``   ``(E,)`` int32/int64 element tags
    ``step``          ``(T,)`` int64 Domain commit tags
    ``time``          ``(T,)`` float64 simulation time
    ================  =====================================================
    """

    values: ndarray              # (T, E) uint8
    element_ids: ndarray         # (E,)
    step: ndarray                # (T,)
    time: ndarray                # (T,)

    @property
    def n_outputs(self) -> int:
        return int(np.asarray(self.step).size)

    def output(self, k: int) -> "tuple[ndarray, ndarray]":
        """Output ``k``'s ``(element_ids (E,), values[k] (E,))``."""
        n = self.n_outputs
        if not -n <= k < n:
            raise IndexError(
                f"ElementActiveSlab.output({k}): active slab holds {n} output(s)."
            )
        return self.element_ids, self.values[k % n]


@dataclass(frozen=True)
class AemConversionLog:
    """CSR conversion event log from ``RESULTS/ON_DOMAIN/CONVERSIONS`` (Stage 2 seam)."""

    event_step: ndarray          # (E,) int32
    event_time: ndarray          # (E,) float64
    direction: ndarray           # (E,) uint8 (0 = FE_TO_AEM)
    fe_offsets: ndarray          # (E + 1,) int64
    fe_element_ids: ndarray      # (nFE,) int32
    block_offsets: ndarray       # (E + 1,) int64
    block_ids: ndarray           # (nBlk,) int32
    iface_offsets: ndarray       # (E + 1,) int64
    iface_ids: ndarray           # (nIfc,) int32
    energy_delta: ndarray        # (E,) float64 (positive = energy removed)

    @property
    def n_events(self) -> int:
        return int(np.asarray(self.event_step).size)

    def event(self, k: int) -> dict[str, object]:
        """Return conversion event ``k`` as a plain dictionary."""
        n = self.n_events
        if not -n <= k < n:
            raise IndexError(
                f"AemConversionLog.event({k}): log holds {n} event(s)."
            )
        kk = k % n
        return {
            "step": int(self.event_step[kk]),
            "time": float(self.event_time[kk]),
            "direction": int(self.direction[kk]),
            "fe_element_ids": self.fe_element_ids[int(self.fe_offsets[kk]) : int(self.fe_offsets[kk + 1])],
            "block_ids": self.block_ids[int(self.block_offsets[kk]) : int(self.block_offsets[kk + 1])],
            "iface_ids": self.iface_ids[int(self.iface_offsets[kk]) : int(self.iface_offsets[kk + 1])],
            "energy_delta": float(self.energy_delta[kk]),
        }


@dataclass(frozen=True)
class SpringSlab:
    """Zero-length spring values (one column per element, one spring index).

    ``component`` encodes which spring is represented (e.g.
    ``"spring_force_0"`` for the force in the first configured spring
    direction). Each column in ``values`` corresponds to one element;
    ``element_index`` carries the raw OpenSees element tag so the
    caller can correlate columns with elements without needing a
    separate ID array.

    ================  ========================
    ``values``        ``(T, E)``
    ``element_index`` ``(E,)``
    ================  ========================
    """
    component: str
    values: ndarray              # (T, E)
    element_index: ndarray       # (E,)
    time: ndarray                # (T,)
