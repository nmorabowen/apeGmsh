"""
Element capability map for the OpenSees bridge.

Contains ``_ElemSpec`` dataclass, ``_ELEM_REGISTRY`` dictionary mapping
OpenSees element names to their mesh/material requirements, and the
Tcl/Python command renderers.

Lives next to :mod:`apeGmsh.opensees._response_catalog` because the
registry is OpenSees-class metadata that the bridge owns.  The recorder
declaration helper consults it during ``Recorders.resolve(...)`` to
validate per-element capability flags (``has_gauss``, ``has_fibers``,
``has_layers``, ``has_line_stations``, ``has_nodal_forces``).

Relocated from ``apeGmsh.solvers._element_specs`` in Phase 8.3b.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Final, NoReturn

from apeGmsh._types import DimTag  # noqa: F401  — re-exported by OpenSees.py

from ._internal.types import BeamIntegration, Damping, GeomTransf, TimeSeries


# ---------------------------------------------------------------------------
# Gmsh element type -> (corner_node_count, topological_dim)
# ---------------------------------------------------------------------------
_ETYPE_INFO: dict[int, tuple[int, int]] = {
    1:  (2, 1),   # 2-node line
    2:  (3, 2),   # 3-node triangle
    3:  (4, 2),   # 4-node quad
    4:  (4, 3),   # 4-node tet
    5:  (8, 3),   # 8-node hex
    6:  (6, 3),   # 6-node prism
    7:  (5, 3),   # 5-node pyramid
    9:  (6, 2),   # 6-node second-order triangle
    11: (10, 3),  # 10-node second-order tet
    16: (8, 2),   # 8-node second-order quad
    17: (20, 3),  # 20-node second-order hex
    15: (1, 0),   # 1-node point
}

# ---------------------------------------------------------------------------
# Slot default values used when the caller omits an extra parameter
# ---------------------------------------------------------------------------
_DEFAULTS: dict[str, Any] = {
    "bodyForce": [0.0, 0.0, 0.0],
    "thick"    : 1.0,
    "eleType"  : "PlaneStress",
    "A"        : 1.0,
    "E"        : 200e9,
    "G"        : 77e9,
    "Jx"       : 1.0,
    "Iy"       : 1.0,
    "Iz"       : 1.0,
    "Avy"      : 1.0,
    "Avz"      : 1.0,
}

# ---------------------------------------------------------------------------
# Element specification
# ---------------------------------------------------------------------------

@dataclass
class _ElemSpec:
    """
    Full description of what a single OpenSees element type requires
    from the mesh, material registries, and model dimensions.
    """
    mat_family  : str                         # "nd" | "uni" | "section" | "none"
    needs_transf: bool                        # must reference a geomTransf
    ndm_ok      : frozenset[int]              # valid ndm values
    ndf_ok      : frozenset[int]              # valid ndf values
    gmsh_etypes : frozenset[int]              # acceptable gmsh element-type codes
    node_reorder: dict[int, tuple[int, ...]]  # etype -> local-index permutation
    slots       : tuple[str, ...]  = ()       # ndm-independent slot order
    slots_2d    : tuple[str, ...] | None = None  # overrides slots for ndm=2
    slots_3d    : tuple[str, ...] | None = None  # overrides slots for ndm=3

    # Recorder capabilities — used by recorder resolution
    # to validate at declaration time. ``has_*`` describes whether the
    # element class *can* expose results at that topology level —
    # specific instances may or may not, but the class supports it.
    has_gauss          : bool = False     # continuum integration points
    has_fibers         : bool = False     # fiber-section beams
    has_layers         : bool = False     # layered shells / through-thickness
    has_line_stations  : bool = False     # beam section forces along length

    # C++ class name — the key used by RESPONSE_CATALOG entries in
    # _element_response.py. When None, the registry key (the user-facing
    # ops_type) IS the C++ class name (e.g. "Tri31", "SSPquad"). Set
    # explicitly when they differ, e.g. ops_type="stdBrick" → "Brick",
    # ops_type="quad" → "FourNodeQuad". Used to populate
    # ResolvedRecorderRecord.element_class_name so the .out transcoder
    # can disambiguate elements that share a flat-size (e.g. Tri31 and
    # SSPquad both produce 3-column 2D stress records).
    cpp_class_name     : str | None = None

    # Per-node DOF FLOOR keyed by ndm, for ADR 0048 ndf inference. The
    # element's *minimum* dof/node at a given ndm — distinct from ``ndf_ok``
    # (the *tolerance* set of node-ndf values the element can operate at).
    # Leave ``None`` for single-``ndf_ok`` elements (the floor is that sole
    # value); supply a map ONLY for multi-ndm elements the set cannot collapse
    # (a 3D beam needs 6, not the set-min 3).
    ndf_required       : dict[int, int] | None = None

    # Per-SLOT DOF floors for heterogeneous intra-element ndf (ADR 0074 —
    # the LadrunoUP Taylor–Hood shapes: vertex carriers need ``ndm+1``,
    # mid-edge nodes need ``ndm``).  Keyed by the fan-out NODE COUNT (the
    # only shape signal the connectivity chunks carry); each tuple has
    # exactly that many entries, one floor per connectivity slot.  Node
    # counts absent from the map fall back to the scalar
    # :meth:`required_floor` path.  A per-slot element is STRICT: the
    # inference validates each node's resolved ndf against exactly its
    # slot floor (the fork element loud-errors on any deviation), so the
    # slot groups carry ``{floor}`` as their ``ndf_ok`` — the class-level
    # ``ndf_ok`` stays the union across slots/ndm for the coarse ADR-0046
    # disjointness guard.  ``None`` (every element predating ADR 0074)
    # keeps today's scalar behaviour unchanged.
    ndf_floor_per_slot : dict[int, tuple[int, ...]] | None = None

    # Whether the element ACTS on a material's refused trial strain (ADR
    # 0105 D4 / fork ADR-94 B2).  Values below are taken from the fork's
    # refusal-propagation audit, fork PR #838, "Element refusal roster"
    # (``Ladruno_implementation/LEDGER_quirks.md``) — the single
    # authoritative copy, 52 ``NDMaterial``-hosting elements classified as
    # FORWARD / SENTINEL / DISCARD.  ``True``: FORWARD (any nonzero
    # material code reaches ``update()``'s return) or SENTINEL
    # (``LadrunoBrick`` — filters for exactly ``LADRUNO_MATERIAL_REFUSED``,
    # per ADR-33/34, not a plain forwarder, but the sentinel it forwards is
    # exactly what a capped SANISAND raises).  ``False``: DISCARD — MEASURED
    # to discard every material return code, so ``strict_convergence`` and
    # every other fail-loud material contract is invisible on it
    # (``stdBrick``: ``Brick::update()`` assigns the code and returns 0
    # unconditionally; pinned by the fork's
    # ``test_R2_strict_convergence_is_a_noop_on_stdbrick``).  ``None``: the
    # roster does not cover this element (not an ``NDMaterial`` host —
    # section-based shells, uniaxial trusses/beams, raw-float elements) or
    # it is otherwise unmeasured — the gate stays silent rather than guess.
    propagates_material_refusal : bool | None = None

    def get_slots(self, ndm: int) -> tuple[str, ...]:
        if ndm == 2 and self.slots_2d is not None:
            return self.slots_2d
        if ndm == 3 and self.slots_3d is not None:
            return self.slots_3d
        return self.slots

    def required_floor(self, ndm: int, local_index: int | None = None) -> int:
        """Minimum dof/node this element requires at *ndm* (ADR 0048).

        A mesh node's inferred ndf is the ``max`` of ``required_floor`` over its
        incident elements, then validated against every incident element's
        :attr:`ndf_ok` (the shell-on-solid / quad+beam ``∩`` gate).

        ``local_index`` is **reserved** for mixed ``u-p`` elements whose corner
        and mid-side nodes carry different ndf (ADR 0048 position-aware seam).
        The per-slot resolution shipped with ADR 0074 routes through
        :attr:`ndf_floor_per_slot` (keyed by fan-out node count) instead of
        this parameter — the scalar path here stays position-uniform.
        """
        if self.ndf_required is not None:
            try:
                return self.ndf_required[ndm]
            except KeyError:
                raise ValueError(
                    f"required_floor: no ndf_required entry for ndm={ndm} "
                    f"(have {sorted(self.ndf_required)})"
                ) from None
        if len(self.ndf_ok) == 1:
            return next(iter(self.ndf_ok))
        raise ValueError(
            f"required_floor: multi-valued ndf_ok={sorted(self.ndf_ok)} needs "
            f"an explicit ndf_required map on this _ElemSpec"
        )

    def supports(self, recorder_category: str) -> bool:
        """True if this element class supports the given recorder category.

        Categories are the ones used by ``ops.recorder.*`` —
        ``"gauss"``, ``"fibers"``, ``"layers"``, ``"line_stations"``.
        ``"nodes"`` and ``"elements"`` (per-element-node forces) are
        always supported and not checked here.
        """
        if recorder_category == "gauss":
            return self.has_gauss
        if recorder_category == "fibers":
            return self.has_fibers
        if recorder_category == "layers":
            return self.has_layers
        if recorder_category == "line_stations":
            return self.has_line_stations
        if recorder_category in ("nodes", "elements"):
            return True
        return False

    @property
    def expected_pg_dim(self) -> int | None:
        """
        Physical-group entity dimension inferred from element topology.
        Returns ``None`` when gmsh_etypes spans more than one topological dim.
        """
        dims = {_ETYPE_INFO[et][1] for et in self.gmsh_etypes if et in _ETYPE_INFO}
        return next(iter(dims)) if len(dims) == 1 else None


# ---------------------------------------------------------------------------
# LadrunoUP shape tables (ADR 0074) — SINGLE SOURCE OF TRUTH
# ---------------------------------------------------------------------------
# One unified u-p element spans five shapes selected by (ndm, nodeCount):
# (2,3) T3 · (2,4) Q4 · (2,6) Bézier T6-TH · (3,8) H8 · (3,10) Bézier
# Tet10-TH (OPS_LadrunoUP.cpp:149-157).  Every consumer — the typed class's
# ``_emit`` dispatch (element/solid.py), the build-time legality /
# straight-side pass and the per-slot ndf inference (_internal/build/) —
# imports THESE tables; when the fork grows a P5 shape (Q9/H20) it is added
# here once.  Node counts do not collide across ndm today, but shape identity
# is authoritative by ETYPE where the mesh provides it (a quad8 surface has
# 8 nodes yet is NOT an H8 — see the legality pass).

#: Gmsh element-type codes with a LadrunoUP shape provider, by ndm.
LADRUNO_UP_ETYPES_BY_NDM: dict[int, frozenset[int]] = {
    2: frozenset({2, 3, 9}),    # tri3, quad4, tri6
    3: frozenset({5, 11}),      # hexa8, tet10
}

#: Fan-out node counts with a shape provider, by ndm (fallback signal for
#: mesh sources that carry no etype metadata).
LADRUNO_UP_SHAPES_BY_NDM: dict[int, frozenset[int]] = {
    2: frozenset({3, 4, 6}),
    3: frozenset({8, 10}),
}

#: The Taylor–Hood (quadratic Bézier) subset — these demand ``-pOrder
#: linear``, refuse ``-stab``, and carry the straight-side setDomain guard.
LADRUNO_UP_TH_ETYPES: frozenset[int] = frozenset({9, 11})
LADRUNO_UP_TH_NODE_COUNTS: frozenset[int] = frozenset({6, 10})

#: Mid-edge slot -> (vertex slot a, vertex slot b) for the TH shapes, in
#: Gmsh connectivity order (used verbatim by the fork element): tri6
#: mid-edges 3,4,5 on edges (0,1),(1,2),(2,0); tet10 mid-edges 4..9 on
#: edges (0,1),(1,2),(0,2),(0,3),(2,3),(1,3).  Pinned to
#: ``LadrunoUPShapes.h`` / ``LadrunoUP.cpp`` setDomain — the SAME canonical
#: tet10 edge order as ``apeGmsh._basis._bernstein_tet`` (the Larenas
#: N9<->N10 Gmsh-swap table) and the O11 identity test
#: (tests/opensees/integration/test_bezier_tet10_o11.py); if this ever
#: changes, those must move in lockstep.
LADRUNO_UP_MIDEDGE_SLOTS: dict[int, tuple[tuple[int, int, int], ...]] = {
    6: ((3, 0, 1), (4, 1, 2), (5, 2, 0)),
    10: ((4, 0, 1), (5, 1, 2), (6, 0, 2), (7, 0, 3), (8, 2, 3), (9, 1, 3)),
}


def _up_slot_floors(count: int, ndm: int) -> tuple[int, ...]:
    """Per-slot ndf floors for a TH shape: ``ndm+1`` on vertex (pressure-
    carrier) slots, ``ndm`` on the mid-edge slots — derived from
    :data:`LADRUNO_UP_MIDEDGE_SLOTS` so the tables cannot desynchronize."""
    floors = [ndm + 1] * count
    for m_slot, _a, _b in LADRUNO_UP_MIDEDGE_SLOTS[count]:
        floors[m_slot] = ndm
    return tuple(floors)


# ---------------------------------------------------------------------------
# Gmsh hex20 -> serendipity slot order (ADR 72 / LadrunoBrick20)
# ---------------------------------------------------------------------------
# The ONE non-identity ``node_reorder`` in this registry. Gmsh's hex20
# (etype 17) and the serendipity "Local Node Pattern" the fork's
# LadrunoBrick20 uses agree on the 8 corners (lower ring CCW, then upper
# ring CCW) and disagree on all 12 mid-edge slots.
#
# LadrunoHex20Shape.h ORDERING MEMO (upstream Twenty_Node_Brick / shap3dv):
#     slots  8-11  lower-ring mid-edges : (0,1) (1,2) (2,3) (3,0)
#     slots 12-15  upper-ring mid-edges : (4,5) (5,6) (6,7) (7,4)
#     slots 16-19  vertical  mid-edges  : (0,4) (1,5) (2,6) (3,7)
# Gmsh's own etype-17 edge order:
#      8:(0,1)  9:(0,3) 10:(0,4) 11:(1,2) 12:(1,5) 13:(2,3)
#     14:(2,6) 15:(3,7) 16:(4,5) 17:(4,7) 18:(5,6) 19:(6,7)
#
# Feeding Gmsh order through unpermuted is caught — the fork reports a
# non-positive Jacobian and marks the element DEAD — but the message
# points at mesh distortion, not at node order, so get it right here.
# ``LadrunoBrick20._emit`` imports THIS tuple; there is no second copy.
GMSH_HEX20_TO_SERENDIPITY: tuple[int, ...] = (
    0, 1, 2, 3, 4, 5, 6, 7,       # corners — shared by both conventions
    8, 11, 13, 9,                 # lower ring  (0,1) (1,2) (2,3) (3,0)
    16, 18, 19, 17,               # upper ring  (4,5) (5,6) (6,7) (7,4)
    10, 12, 14, 15,               # verticals   (0,4) (1,5) (2,6) (3,7)
)


# ---------------------------------------------------------------------------
# Element registry
# ---------------------------------------------------------------------------
_ELEM_REGISTRY: dict[str, _ElemSpec] = {

    # ── 3-D solid ──────────────────────────────────────────────────────────
    "FourNodeTetrahedron": _ElemSpec(
        mat_family="nd", needs_transf=False,
        ndm_ok=frozenset({3}), ndf_ok=frozenset({3}),
        gmsh_etypes=frozenset({4}),
        node_reorder={4: (0, 1, 2, 3)},
        slots=("nodes", "matTag", "bodyForce"),
        has_gauss=True,
        propagates_material_refusal=False,
    ),
    "TenNodeTetrahedron": _ElemSpec(
        mat_family="nd", needs_transf=False,
        ndm_ok=frozenset({3}), ndf_ok=frozenset({3}),
        gmsh_etypes=frozenset({11}),
        node_reorder={11: (0,1,2,3,4,5,6,7,8,9)},
        slots=("nodes", "matTag", "bodyForce"),
        has_gauss=True,
        propagates_material_refusal=True,
    ),
    "stdBrick": _ElemSpec(
        mat_family="nd", needs_transf=False,
        ndm_ok=frozenset({3}), ndf_ok=frozenset({3}),
        gmsh_etypes=frozenset({5}),
        node_reorder={5: (0,1,2,3,4,5,6,7)},
        slots=("nodes", "matTag", "bodyForce"),
        has_gauss=True,
        cpp_class_name="Brick",
        propagates_material_refusal=False,
    ),
    "bbarBrick": _ElemSpec(
        mat_family="nd", needs_transf=False,
        ndm_ok=frozenset({3}), ndf_ok=frozenset({3}),
        gmsh_etypes=frozenset({5}),
        node_reorder={5: (0,1,2,3,4,5,6,7)},
        slots=("nodes", "matTag", "bodyForce"),
        has_gauss=True,
        cpp_class_name="BbarBrick",
        propagates_material_refusal=False,
    ),
    "SSPbrick": _ElemSpec(
        mat_family="nd", needs_transf=False,
        ndm_ok=frozenset({3}), ndf_ok=frozenset({3}),
        gmsh_etypes=frozenset({5}),
        node_reorder={5: (0,1,2,3,4,5,6,7)},
        slots=("nodes", "matTag", "bodyForce"),
        has_gauss=True,
        propagates_material_refusal=False,
    ),
    # Ladruno-fork unified 8-node hex (tag 33002). Token == C++ class name ==
    # registry key ("LadrunoBrick"), so no cpp_class_name / alias. Standard
    # Brick node order, byte-identical to Gmsh hex8 (etype 5) → identity
    # reorder. ``-formulation``/``-geom``/``-hourglass``/``-lumped``/``-b``/
    # ``-damp`` are all flag-prefixed, emitted from the dataclass, NOT slots.
    "LadrunoBrick": _ElemSpec(
        mat_family="nd", needs_transf=False,
        ndm_ok=frozenset({3}), ndf_ok=frozenset({3}),
        gmsh_etypes=frozenset({5}),
        node_reorder={5: (0,1,2,3,4,5,6,7)},
        slots=("nodes", "matTag"),
        has_gauss=True,
        propagates_material_refusal=True,
    ),
    # Ladruno-fork 20-node serendipity quadratic hex (tag 33018, ADR 72), the
    # second-order sibling of LadrunoBrick. Token == C++ class name == registry
    # key, so no cpp_class_name / alias. UNLIKE every other entry the node
    # order is NOT byte-identical to Gmsh's — see GMSH_HEX20_TO_SERENDIPITY
    # above, which ``LadrunoBrick20._emit`` applies. ``-formulation``/
    # ``-lumped``/``-b``/``-damp`` are flag-prefixed, emitted from the
    # dataclass, NOT slots. ``-hourglass`` is a hard fork error by design
    # (ADR 72 §2.2) and the typed class refuses it before emission.
    "LadrunoBrick20": _ElemSpec(
        mat_family="nd", needs_transf=False,
        ndm_ok=frozenset({3}), ndf_ok=frozenset({3}),
        gmsh_etypes=frozenset({17}),
        node_reorder={17: GMSH_HEX20_TO_SERENDIPITY},
        slots=("nodes", "matTag"),
        has_gauss=True,
        propagates_material_refusal=True,
    ),
    # Ladruno-fork unified Biot u-p saturated-porous continuum (tag 33017,
    # ADR 0074). Token == C++ class name == registry key ("LadrunoUP"), so no
    # cpp_class_name / alias. One class spans FIVE shapes selected by
    # (ndm, nodeCount) — (2,3) T3 · (2,4) Q4 · (2,6) Bézier T6-TH · (3,8) H8 ·
    # (3,10) Bézier Tet10-TH — hence the multi-dim gmsh_etypes (expected_pg_dim
    # is None; the ADR-0074 legality pass validates each pg group's ETYPE
    # against LADRUNO_UP_ETYPES_BY_NDM below).  Gmsh connectivity is used
    # verbatim for every shape (identity reorders; the Bézier control points
    # coincide with the straight-sided Gmsh nodes).  All options are
    # flag-prefixed, emitted from the dataclass, NOT slots.
    #
    # ndf story (ADR 0074 D2): equal-order shapes carry p on every node —
    # floor ndm+1 via ndf_required.  The Taylor–Hood shapes are heterogeneous
    # INSIDE one element: vertex slots ndm+1, mid-edge slots ndm — derived
    # per slot from LADRUNO_UP_MIDEDGE_SLOTS below (single source of truth;
    # 6-node = T6 exists only at ndm=2, 10-node = Tet10 only at ndm=3, so the
    # tuples carry concrete values).  ndf_ok is the union across slots/ndm for
    # the coarse guard; inference validates per-slot exactly (the fork element
    # loud-errors either way).
    "LadrunoUP": _ElemSpec(
        mat_family="nd", needs_transf=False,
        ndm_ok=frozenset({2, 3}), ndf_ok=frozenset({2, 3, 4}),
        gmsh_etypes=frozenset({2, 3, 9, 5, 11}),
        node_reorder={
            2: (0, 1, 2),
            3: (0, 1, 2, 3),
            9: (0, 1, 2, 3, 4, 5),
            5: (0, 1, 2, 3, 4, 5, 6, 7),
            11: (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
        },
        slots=("nodes", "matTag"),
        has_gauss=True,
        ndf_required={2: 3, 3: 4},
        ndf_floor_per_slot={
            6: _up_slot_floors(6, 2),
            10: _up_slot_floors(10, 3),
        },
        propagates_material_refusal=True,
    ),
    # ASDEA staged absorbing-boundary brick (ADR 0054). Token == C++ class ==
    # registry key. Takes raw G/v/rho + a btype string (NOT a matTag), so
    # ``mat_family="none"``; the typed ``ASDAbsorbingBoundary3D`` dataclass emits
    # everything from its own ``_emit`` (G/v/rho/btype + optional -fx/-fy/-fz),
    # so ``slots`` is informational. ndf_ok={3} drives ADR-0048 inference for the
    # skin nodes (standard solid DOFs). No recorder responses exposed here.
    "ASDAbsorbingBoundary3D": _ElemSpec(
        mat_family="none", needs_transf=False,
        ndm_ok=frozenset({3}), ndf_ok=frozenset({3}),
        gmsh_etypes=frozenset({5}),
        node_reorder={5: (0,1,2,3,4,5,6,7)},
        slots=("nodes",),
    ),
    # 2D plane-strain sibling (ADR 0054, AB-5).  Quad skin cell; same
    # raw-floats grammar plus an out-of-plane ``thickness``; everything is
    # emitted from the typed dataclass's ``_emit``.  The element accepts
    # ndf >= 2 but standard plane-strain soil is ndf=2.
    "ASDAbsorbingBoundary2D": _ElemSpec(
        mat_family="none", needs_transf=False,
        ndm_ok=frozenset({2}), ndf_ok=frozenset({2}),
        gmsh_etypes=frozenset({3}),
        node_reorder={3: (0,1,2,3)},
        slots=("nodes",),
    ),

    # ── 2-D solid ──────────────────────────────────────────────────────────
    "quad": _ElemSpec(
        mat_family="nd", needs_transf=False,
        ndm_ok=frozenset({2}), ndf_ok=frozenset({2}),
        gmsh_etypes=frozenset({3}),
        node_reorder={3: (0,1,2,3)},
        slots=("nodes", "thick", "eleType", "matTag"),
        has_gauss=True,
        cpp_class_name="FourNodeQuad",
        propagates_material_refusal=True,
    ),
    "tri31": _ElemSpec(
        mat_family="nd", needs_transf=False,
        ndm_ok=frozenset({2}), ndf_ok=frozenset({2}),
        gmsh_etypes=frozenset({2}),
        node_reorder={2: (0,1,2)},
        slots=("nodes", "thick", "eleType", "matTag"),
        has_gauss=True,
        cpp_class_name="Tri31",
        propagates_material_refusal=True,
    ),
    # Gmsh tri6 (etype 9) node ordering matches the OpenSees SixNodeTri
    # shape-function ordering 1-on-1 (corners 1-3, then mid-edges
    # 1-2, 2-3, 3-1) — see SixNodeTri.cpp:1322 shape functions.
    "tri6n": _ElemSpec(
        mat_family="nd", needs_transf=False,
        ndm_ok=frozenset({2}), ndf_ok=frozenset({2}),
        gmsh_etypes=frozenset({9}),
        node_reorder={9: (0,1,2,3,4,5)},
        slots=("nodes", "thick", "eleType", "matTag"),
        has_gauss=True,
        cpp_class_name="SixNodeTri",
        propagates_material_refusal=True,
    ),
    # Ladruno-fork Bézier (Bernstein) quadratic triangle. Token == C++
    # class name == registry key ("BezierTri6"), so no cpp_class_name and
    # no _CLASS_TOKEN_ALIASES entry. Gmsh tri6 (etype 9) order matches the
    # element's control-point order verbatim (straight-sided), so the
    # reorder is identity — same basis as tri6n. ``body_force`` is
    # flag-prefixed (-bodyForce), emitted from the dataclass, NOT a slot.
    "BezierTri6": _ElemSpec(
        mat_family="nd", needs_transf=False,
        ndm_ok=frozenset({2}), ndf_ok=frozenset({2}),
        gmsh_etypes=frozenset({9}),
        node_reorder={9: (0,1,2,3,4,5)},
        slots=("nodes", "thick", "eleType", "matTag"),
        has_gauss=True,
        propagates_material_refusal=True,
    ),
    # Ladruno-fork Bézier (Bernstein) quadratic tetrahedron. Token ==
    # class name == registry key. Gmsh tet10 (etype 11) edge order
    # (1-2,2-3,1-3,1-4,3-4,2-4) is byte-identical to TenNodeTetrahedron's
    # control-point order (the O11 identity, locked by a mid-edge-midpoint
    # round-trip test) → identity reorder, no permutation. ``body_force``
    # is flag-prefixed (-bodyForce), emitted from the dataclass, NOT a slot.
    "BezierTet10": _ElemSpec(
        mat_family="nd", needs_transf=False,
        ndm_ok=frozenset({3}), ndf_ok=frozenset({3}),
        gmsh_etypes=frozenset({11}),
        node_reorder={11: (0,1,2,3,4,5,6,7,8,9)},
        slots=("nodes", "matTag"),
        has_gauss=True,
        propagates_material_refusal=True,
    ),
    "SSPquad": _ElemSpec(
        mat_family="nd", needs_transf=False,
        ndm_ok=frozenset({2}), ndf_ok=frozenset({2}),
        gmsh_etypes=frozenset({3}),
        node_reorder={3: (0,1,2,3)},
        slots=("nodes", "matTag", "thick", "eleType"),
        has_gauss=True,
        propagates_material_refusal=False,
    ),
    # Stock UWelements 4-node u-p plane quad (tag 120, SSPquadUP.cpp). Token
    # == C++ class name == registry key. Every node carries (ux, uy, p), so
    # ndf_ok={3} is the inference floor; the parser reads per-node ndf (no
    # builder gate). p is the VELOCITY of DOF 3 (the upstream integral-p
    # trick); see element/solid_up.py. Its setResponse hands stress /
    # strain to the PlaneStrain material copy. The positional tail is
    # emitted from the dataclass, NOT slots.
    "SSPquadUP": _ElemSpec(
        mat_family="nd", needs_transf=False,
        ndm_ok=frozenset({2}), ndf_ok=frozenset({3}),
        gmsh_etypes=frozenset({3}),
        node_reorder={3: (0,1,2,3)},
        slots=("nodes", "matTag"),
        has_gauss=True,
        # DISCARD: update() calls setTrialStrain and returns 0
        # regardless of the material's return code.
        propagates_material_refusal=False,
    ),
    # Ladruno-fork unified 4-node plane continuum (tag 33007), 2D sibling of
    # LadrunoBrick. Token == C++ class name == registry key ("LadrunoQuad"),
    # so no cpp_class_name / alias. Standard CCW quad order, byte-identical to
    # Gmsh quad4 (etype 3) → identity reorder. ``-formulation``/``-type``/
    # ``-thick``/``-rho``/``-body``/``-pressure`` are all flag-prefixed,
    # emitted from the dataclass, NOT slots. The fork parser hard-gates on the
    # BUILDER ndf (must be 2) → also listed in ``_BUILDER_NDF_GATED`` below.
    "LadrunoQuad": _ElemSpec(
        mat_family="nd", needs_transf=False,
        ndm_ok=frozenset({2}), ndf_ok=frozenset({2}),
        gmsh_etypes=frozenset({3}),
        node_reorder={3: (0,1,2,3)},
        slots=("nodes", "matTag"),
        has_gauss=True,
        propagates_material_refusal=True,
    ),
    # Ladruno-fork 3-node constant-strain triangle (tag 33008), thin 2D sibling
    # of LadrunoQuad. Token == C++ class name == registry key ("LadrunoCST"),
    # so no cpp_class_name / alias. Standard CCW triangle order, byte-identical
    # to Gmsh tri3 (etype 2) → identity reorder. ``-type``/``-thick``/``-rho``/
    # ``-body``/``-pressure`` are all flag-prefixed, emitted from the dataclass,
    # NOT slots (no ``-formulation`` axis on a CST). The fork parser hard-gates
    # on the BUILDER ndf (must be 2) → also listed in ``_BUILDER_NDF_GATED``.
    "LadrunoCST": _ElemSpec(
        mat_family="nd", needs_transf=False,
        ndm_ok=frozenset({2}), ndf_ok=frozenset({2}),
        gmsh_etypes=frozenset({2}),
        node_reorder={2: (0,1,2)},
        slots=("nodes", "matTag"),
        has_gauss=True,
        propagates_material_refusal=True,
    ),
    # Ladruno-fork 6-node linear-strain triangle (tag 33016, ADR 70 P3) — the
    # second-order sibling of LadrunoCST. Token == C++ class name == registry
    # key. Node order matches upstream SixNodeTri (corners CCW, then mid-edges
    # 1-2, 2-3, 3-1), byte-identical to Gmsh tri6 (etype 9) → identity reorder,
    # same basis as ``tri6n`` / ``BezierTri6``. ``-type``/``-geom``/``-thick``/
    # ``-rho``/``-body``/``-pressure`` are flag-prefixed, emitted from the
    # dataclass, NOT slots. There is no ``-formulation`` axis worth exposing:
    # bbar/F-bar are rank-deficient on the T6 (ADR 70 P3). The fork parser
    # hard-gates on the BUILDER ndf (must be 2) → also in ``_BUILDER_NDF_GATED``.
    "LadrunoLST": _ElemSpec(
        mat_family="nd", needs_transf=False,
        ndm_ok=frozenset({2}), ndf_ok=frozenset({2}),
        gmsh_etypes=frozenset({9}),
        node_reorder={9: (0,1,2,3,4,5)},
        slots=("nodes", "matTag"),
        has_gauss=True,
        propagates_material_refusal=True,
    ),

    # ── 3-D shell (section-based) ──────────────────────────────────────────
    # Shells use a section; with a layered section they expose
    # through-thickness layer responses (has_layers).
    "ShellMITC4": _ElemSpec(
        mat_family="section", needs_transf=False,
        ndm_ok=frozenset({3}), ndf_ok=frozenset({6}),
        gmsh_etypes=frozenset({3}),
        node_reorder={3: (0,1,2,3)},
        slots=("nodes", "secTag"),
        has_gauss=True, has_layers=True,
    ),
    "ShellDKGQ": _ElemSpec(
        mat_family="section", needs_transf=False,
        ndm_ok=frozenset({3}), ndf_ok=frozenset({6}),
        gmsh_etypes=frozenset({3}),
        node_reorder={3: (0,1,2,3)},
        slots=("nodes", "secTag"),
        has_gauss=True, has_layers=True,
    ),
    "ShellNLDKGQ": _ElemSpec(
        mat_family="section", needs_transf=False,
        ndm_ok=frozenset({3}), ndf_ok=frozenset({6}),
        gmsh_etypes=frozenset({3}),
        node_reorder={3: (0,1,2,3)},
        slots=("nodes", "secTag"),
        has_gauss=True, has_layers=True,
    ),
    "ASDShellQ4": _ElemSpec(
        mat_family="section", needs_transf=False,
        ndm_ok=frozenset({3}), ndf_ok=frozenset({6}),
        gmsh_etypes=frozenset({3}),
        node_reorder={3: (0,1,2,3)},
        slots=("nodes", "secTag"),
        has_gauss=True, has_layers=True,
    ),
    "LadrunoMembrane": _ElemSpec(
        mat_family="section", needs_transf=False,
        ndm_ok=frozenset({2, 3}), ndf_ok=frozenset({1, 2, 3, 4, 5, 6}),
        gmsh_etypes=frozenset({2, 3}),
        node_reorder={2: (0, 1, 2), 3: (0, 1, 2, 3)},
        slots=("nodes",),
        ndf_required={2: 1, 3: 1},
    ),

    # ── 1-D truss (uniaxial material) ──────────────────────────────────────
    # Trusses report force as a single per-element scalar (no GPs,
    # no along-length stations, no fibers).
    "truss": _ElemSpec(
        mat_family="uni", needs_transf=False,
        ndm_ok=frozenset({2, 3}), ndf_ok=frozenset({2, 3, 6}),
        gmsh_etypes=frozenset({1}),
        node_reorder={1: (0, 1)},
        slots=("nodes", "A", "matTag"),
        cpp_class_name="Truss",
        ndf_required={2: 2, 3: 3},  # truss adapts; floor = ndm (first ndm dofs)
    ),
    "corotTruss": _ElemSpec(
        mat_family="uni", needs_transf=False,
        ndm_ok=frozenset({2, 3}), ndf_ok=frozenset({2, 3, 6}),
        gmsh_etypes=frozenset({1}),
        node_reorder={1: (0, 1)},
        slots=("nodes", "A", "matTag"),
        cpp_class_name="CorotTruss",
        ndf_required={2: 2, 3: 3},
    ),

    # ── AEM interface: two block nodes, everything else as options ──────
    "LadrunoAEMInterface2D": _ElemSpec(
        mat_family="none", needs_transf=False,
        ndm_ok=frozenset({2}), ndf_ok=frozenset({3}),
        gmsh_etypes=frozenset({1}),
        node_reorder={1: (0, 1)},
        slots=("nodes",),
        ndf_required={2: 3},
    ),

    # ── 1-D beam (no section material; section props as scalars + geomTransf)
    "elasticBeamColumn": _ElemSpec(
        mat_family="none", needs_transf=True,
        ndm_ok=frozenset({2, 3}), ndf_ok=frozenset({3, 6}),
        gmsh_etypes=frozenset({1}),
        node_reorder={1: (0, 1)},
        slots_2d=("nodes", "A", "E", "Iz", "transfTag"),
        slots_3d=("nodes", "A", "E", "G", "Jx", "Iy", "Iz", "transfTag"),
        has_line_stations=True,
        ndf_required={2: 3, 3: 6},  # 2D beam: ux,uy,rz; 3D beam: 3 disp + 3 rot
    ),
    "ElasticTimoshenkoBeam": _ElemSpec(
        mat_family="none", needs_transf=True,
        ndm_ok=frozenset({2, 3}), ndf_ok=frozenset({3, 6}),
        gmsh_etypes=frozenset({1}),
        node_reorder={1: (0, 1)},
        slots_2d=("nodes", "E", "G", "A", "Iz", "Avy", "transfTag"),
        slots_3d=("nodes", "E", "G", "A", "Jx", "Iy", "Iz", "Avy", "Avz", "transfTag"),
        has_line_stations=True,
        ndf_required={2: 3, 3: 6},
    ),
    "LadrunoIMKBeam": _ElemSpec(
        mat_family="uni", needs_transf=True,
        ndm_ok=frozenset({2, 3}), ndf_ok=frozenset({3, 6}),
        gmsh_etypes=frozenset({1}),
        node_reorder={1: (0, 1)},
        slots_2d=("nodes", "A", "E", "Iz", "transfTag"),
        slots_3d=("nodes", "A", "E", "G", "Jx", "Iy", "Iz", "transfTag"),
        has_line_stations=True,
        ndf_required={2: 3, 3: 6},
    ),
}


# ---------------------------------------------------------------------------
# Per-node DOF requirement lookup (shell-on-solid node-sharing guard)
# ---------------------------------------------------------------------------

#: Python ``Element`` subclass name -> :data:`_ELEM_REGISTRY` token, for
#: the handful of classes whose class name differs from the OpenSees
#: token they emit (``ops.element(<token>, ...)``).  Every other element
#: class name equals its token.
_CLASS_TOKEN_ALIASES: dict[str, str] = {
    "FourNodeQuad": "quad",
    "Tri31": "tri31",
    "SixNodeTri": "tri6n",
    "Truss": "truss",
    "CorotTruss": "corotTruss",
    "_AEMInterface2D": "LadrunoAEMInterface2D",
}

#: ``ndf_ok`` for ``Element`` subclasses that ship a ``_emit`` but have
#: no :data:`_ELEM_REGISTRY` entry (force/disp beams use ``beamIntegration``
#: rather than scalar slots and are special-cased via ``_FORCE_DISP_BEAMS``;
#: the ``zeroLength`` family is explicit-node + adaptive).  Consumed by the
#: shell-on-solid node-sharing guard (ADR 0046) via
#: :func:`element_class_ndf_ok`: plain ``zeroLength`` accepts any node ndf
#: (``{1..6}``) so it never forms a disjoint pair, while the force/disp beams
#: carry ``{3, 6}`` like their scalar-slot counterparts.
#:
#: ``ZeroLengthSection`` is **NOT** adaptive — ``setDomain()`` aborts unless
#: every node carries exactly 3 (2D) or 6 (3D) dof (*"element only works for
#: 3 (2d) or 6 (3d) dof per node"*, ``ZeroLengthSection.cpp:247``); a too-low
#: ndf makes the element **silently absent** (the command errors but analysis
#: proceeds with no spring). So it carries ``{3, 6}`` — the full section-DOF
#: set, exactly like the beams — not the ``{1..6}`` of plain ``zeroLength``.
_EXTRA_CLASS_NDF_OK: dict[str, "frozenset[int]"] = {
    "ASDShellT3": frozenset({6}),
    "forceBeamColumn": frozenset({3, 6}),
    "dispBeamColumn": frozenset({3, 6}),
    # Ladruno-fork disp/force beams — ndm-dispatched, 2D ndf=3 / 3D ndf=6 like the
    # standard force/disp beams.
    "LadrunoDispBeamColumn": frozenset({3, 6}),
    "LadrunoForceBeamColumn": frozenset({3, 6}),
    "InertiaTruss": frozenset({2, 3, 6}),
    "ZeroLength": frozenset({1, 2, 3, 4, 5, 6}),
    "ZeroLengthSection": frozenset({3, 6}),
    # twoNodeLink / CoupledZeroLength are adaptive like plain zeroLength
    # (any node ndf; the parser handles 2-12 numDOF).
    "TwoNodeLink": frozenset({1, 2, 3, 4, 5, 6}),
    "CoupledZeroLength": frozenset({1, 2, 3, 4, 5, 6}),
}

#: ``required_floor`` (ndm -> minimum dof/node) for the multi-ndm extras
#: above (ADR 0048 ndf inference).  Single-valued extras (``ASDShellT3``)
#: derive their floor from the sole ``ndf_ok`` member, as
#: :data:`_ELEM_REGISTRY` entries do, so they need no entry here.  Adaptive
#: plain ``zeroLength`` maps to ``1`` — the floor that never inflates the
#: per-node ``max`` (the structural / decoupled side supplies the real count;
#: ADR 0049).  ``ZeroLengthSection`` is NOT adaptive: it *demands* the full
#: section-DOF floor (3 in 2D, 6 in 3D) or OpenSees silently drops it, so it
#: mirrors the beams.
_EXTRA_CLASS_REQUIRED_FLOOR: dict[str, dict[int, int]] = {
    "forceBeamColumn": {2: 3, 3: 6},
    "dispBeamColumn": {2: 3, 3: 6},
    "LadrunoDispBeamColumn": {2: 3, 3: 6},
    "LadrunoForceBeamColumn": {2: 3, 3: 6},
    "InertiaTruss": {2: 2, 3: 3},
    "ZeroLength": {2: 1, 3: 1},
    "ZeroLengthSection": {2: 3, 3: 6},
    "TwoNodeLink": {2: 1, 3: 1},
    "CoupledZeroLength": {2: 1, 3: 1},
}


class _UnknownType(Enum):
    """The type of :data:`Unknown`, the fail-closed answer of
    :func:`element_capability`.

    A one-member ``Enum`` so that ``spec is Unknown`` narrows for mypy
    and the member survives ``copy``/``pickle`` as the same object.  It
    is deliberately NOT ``None`` and NOT ``False``: the per-helper
    lookups below answer ``None``/``False`` for a class the registry has
    never heard of, and every caller reads that as "permissive, skip".
    ``Unknown`` cannot be read that way by accident because it has no
    truth value at all: ``bool(Unknown)`` raises, so ``if not spec:`` on
    a lookup result fails loud instead of silently taking the permissive
    branch.  Test for it with ``spec is Unknown``.
    """

    Unknown = "Unknown"

    def __bool__(self) -> NoReturn:
        raise TypeError(
            "Unknown element capability has no truth value; test for it "
            "with `spec is Unknown` (apeGmsh.opensees._element_capabilities)."
        )

    def __repr__(self) -> str:
        return "Unknown"


#: Sentinel returned by :func:`element_capability` for any class name the
#: registry cannot resolve.  See :class:`_UnknownType` for why it is
#: neither ``None`` nor falsy.
Unknown: Final = _UnknownType.Unknown


#: Element classes the bridge removed, each with the error a spelling of it
#: raises: ``ops.element.<Class>``, :func:`element_capability`, and the
#: readback token table (``_readback._CLASS_FOR_TOKEN``). A removed class is
#: refused by name, never answered as :data:`Unknown`, so a model.h5 or a
#: script that still names it learns what to use instead.
REMOVED_ELEMENT_CLASSES: Final[dict[str, str]] = {
    "ShellMITC3": (
        "ShellMITC3 was removed from the bridge (#2092): no OpenSees build "
        "has the element (neither the Ladruno fork pin nor upstream), so a "
        "model using it failed at emit. Use ops.element.ASDShellT3 for a "
        "3-node shell. ShellDKGT is the other working 3-node OpenSees shell; "
        "the bridge has no typed primitive for it."
    ),
}


def refuse_removed_element(class_name: str) -> None:
    """Raise ``ValueError`` naming the replacements when ``class_name`` is a
    class in :data:`REMOVED_ELEMENT_CLASSES`; return otherwise."""
    message = REMOVED_ELEMENT_CLASSES.get(class_name)
    if message is not None:
        raise ValueError(message)


def element_capability(class_name: str) -> "_ElemSpec | _UnknownType":
    """The single registry lookup: an ``Element`` subclass's :class:`_ElemSpec`,
    or :data:`Unknown` when :data:`_ELEM_REGISTRY` has no entry for it after
    :data:`_CLASS_TOKEN_ALIASES` resolution.

    Every ``element_*`` helper below routes through this function.  A
    class that ships an ``_emit`` but carries no ``_ElemSpec`` (the
    :data:`_EXTRA_CLASS_NDF_OK` roster) is ``Unknown`` here too: the
    lock test ``tests/opensees/unit/test_element_capability_unknown.py``
    enumerates every concrete element primitive and fails on ``Unknown``
    unless the class sits on its reasoned exception list, so a new
    element cannot land without either a registry entry or a written
    reason.

    A class in :data:`REMOVED_ELEMENT_CLASSES` raises ``ValueError``
    naming its replacements.
    """
    token = _CLASS_TOKEN_ALIASES.get(class_name, class_name)
    refuse_removed_element(token)
    spec = _ELEM_REGISTRY.get(token)
    return Unknown if spec is None else spec


def element_class_ndf_ok(class_name: str) -> "frozenset[int] | None":
    """Return the set of per-node ``ndf`` values an ``Element`` subclass
    accepts, or ``None`` when the class is unclassifiable (no
    :data:`_ELEM_REGISTRY` entry and no :data:`_EXTRA_CLASS_NDF_OK`
    fallback).

    Used by the build-time shell-on-solid node-sharing guard
    (:func:`apeGmsh.opensees._internal.build.ndf.validate_node_ndf_element_compat`):
    a node shared by two elements whose ``ndf_ok`` sets are disjoint
    cannot be assembled by OpenSees (``FE_Element::setID`` sizes the
    element's equation map to its own ``numDOF`` and truncates when a
    node carries more DOFs than the element expects).

    ``None`` is the conservative "unknown — do not constrain" answer:
    the guard never fires on an element type it cannot classify, so a
    missing entry yields a false negative (silent), never a false
    positive (spurious raise).  Callers that must fail closed use
    :func:`element_capability` and test for :data:`Unknown` instead.
    """
    spec = element_capability(class_name)
    if spec is not Unknown:
        return spec.ndf_ok
    return _EXTRA_CLASS_NDF_OK.get(class_name)


def element_required_floor(
    class_name: str, ndm: int, local_index: "int | None" = None,
) -> "int | None":
    """Return an ``Element`` subclass's minimum dof/node at *ndm* (ADR 0048),
    or ``None`` when unclassifiable (no :data:`_ELEM_REGISTRY` entry and no
    single-valued :data:`_EXTRA_CLASS_NDF_OK` fallback).

    Companion to :func:`element_class_ndf_ok`: that returns the *tolerance*
    set, this returns the *floor* the node-ndf inference maxes over.  ``None``
    is the conservative "unknown" answer — inference fails loud on a node whose
    incident element it cannot classify rather than guessing.

    ``local_index`` is reserved for mixed ``u-p`` elements (see
    :meth:`_ElemSpec.required_floor`); ignored for every registered element.
    """
    spec = element_capability(class_name)
    if spec is not Unknown:
        return spec.required_floor(ndm, local_index)
    floor_map = _EXTRA_CLASS_REQUIRED_FLOOR.get(class_name)
    if floor_map is not None:
        try:
            return floor_map[ndm]
        except KeyError:
            raise ValueError(
                f"required_floor: no entry for ndm={ndm} on extra class "
                f"{class_name!r} (have {sorted(floor_map)})"
            ) from None
    extra = _EXTRA_CLASS_NDF_OK.get(class_name)
    if extra is not None and len(extra) == 1:
        return next(iter(extra))
    return None


def element_ndf_slot_floors(
    class_name: str, node_count: int,
) -> "tuple[int, ...] | None":
    """Return the per-SLOT ndf floors for one fanned-out element, or ``None``.

    ADR 0074 (heterogeneous intra-element ndf).  ``None`` — the near-universal
    answer — means "position-uniform": the caller uses the scalar
    :func:`element_required_floor` for every slot.  A tuple has exactly
    ``node_count`` entries, one floor per connectivity slot, and marks the
    element STRICT: each node must carry exactly its slot value (the slot
    group's ``ndf_ok`` is ``{floor}``).
    """
    spec = element_capability(class_name)
    if spec is Unknown or spec.ndf_floor_per_slot is None:
        return None
    floors = spec.ndf_floor_per_slot.get(int(node_count))
    if floors is not None and len(floors) != int(node_count):
        token = _CLASS_TOKEN_ALIASES.get(class_name, class_name)
        raise ValueError(
            f"ndf_floor_per_slot[{node_count}] on {token!r} has "
            f"{len(floors)} entries — must match the node count."
        )
    return floors


def element_ndf_strict(class_name: str) -> bool:
    """True when the class validates per-node ndf EXACTLY (ADR 0074).

    A class carrying :attr:`_ElemSpec.ndf_floor_per_slot` (``LadrunoUP``)
    loud-errors in the fork when any node's ndf deviates from its slot
    value — including on its position-uniform (equal-order) shapes, whose
    nodes must carry exactly ``ndm+1``.  Inference therefore validates
    such a class's nodes against ``{floor}`` instead of the class-level
    ``ndf_ok`` union.
    """
    spec = element_capability(class_name)
    return spec is not Unknown and spec.ndf_floor_per_slot is not None


def element_propagates_material_refusal(class_name: str) -> "bool | None":
    """Whether an ``Element`` subclass acts on a material's refusal.

    ``True`` / ``False`` are the MEASURED answers on the registry entry
    (:attr:`_ElemSpec.propagates_material_refusal`); ``None`` is
    "unknown" — an unregistered class, or a registered one nobody has
    measured — and the ADR 0105 D4 gate never warns on ``None``.
    """
    spec = element_capability(class_name)
    return None if spec is Unknown else spec.propagates_material_refusal


def element_class_ndm_ok(class_name: str) -> "frozenset[int] | None":
    """Return the set of ``ndm`` values an ``Element`` subclass supports, or
    ``None`` when unclassifiable (no :data:`_ELEM_REGISTRY` entry).

    Used by the ADR 0048 ``ndm`` compatibility guard: a model's declared
    ``ndm`` must lie in the intersection of every element's ``ndm_ok``; an
    empty intersection (a 2D ``quad`` and a 3D ``stdBrick``) is a coordinate-
    dimension mix OpenSees cannot host.  ``None`` is skipped by the guard
    (conservative — never a false positive on an unregistered class).
    """
    spec = element_capability(class_name)
    if spec is not Unknown:
        return spec.ndm_ok
    return None


#: Element tokens whose upstream OPS_ parser hard-gates on the BUILDER
#: state (``OPS_GetNDM() != 2 || OPS_GetNDF() != 2``) and refuses to parse
#: — ignoring per-node ndf entirely.  Under a mixed-ndf envelope (e.g.
#: ``ndf=3`` because the model also carries beams; soil nodes inferred
#: ``ndf=2`` per ADR 0048/0049) the deck dies at the first such element
#: with *"WARNING -- model dimensions and/or nodal DOF not compatible
#: with quad element"*.  The emit orchestrators bracket these element
#: blocks with a ``model basic -ndf 2`` re-issue + envelope restore
#: (re-issuing ``model`` does not wipe the domain — the same trick STKO
#: decks use for their per-subset ndf switches).
#:
#: Audited against the fork source 2026-06-09: ``OPS_FourNodeQuad``
#: (FourNodeQuad.cpp:56) and ``OPS_SixNodeTri`` (SixNodeTri.cpp:49) gate;
#: ``Tri31``, ``BezierTri6``/``BezierTet10`` and every exposed 3D solid
#: (FourNodeTetrahedron / TenNodeTetrahedron / LadrunoBrick / stdBrick)
#: have no builder gate.  The Ladruno plane elements ``LadrunoQuad``
#: (OPS_LadrunoQuad.cpp:41) and ``LadrunoCST`` (OPS_LadrunoCST.cpp:41) DO gate
#: (``ndm != 2 || ndf != 2`` → refuse), so they need the bracket too.
#:
#: ``LadrunoUP`` (OPS_LadrunoUP.cpp:162, ADR 0074) gates its EQUAL-ORDER
#: shapes on ``ndf == ndm+1`` and deliberately skips the gate for the
#: Taylor–Hood quadratic shapes (their mixed-ndf modeling pattern leaves the
#: builder in either state; setDomain validates per node).  The need is
#: ndm-dependent, hence the ``dict[int, int]`` value form; the bracket is
#: harmless for TH shapes (no gate to violate), so the whole class rides it.
_BUILDER_NDF_GATED: "dict[str, int | dict[int, int]]" = {
    "quad": 2,
    "tri6n": 2,
    "LadrunoQuad": 2,
    "LadrunoCST": 2,
    "LadrunoLST": 2,
    # The equal-order builder gate IS the inference floor (the parser's
    # ndf == ndm+1 demand) — reference the registry's map rather than
    # carrying a second copy of the literal.
    "LadrunoUP": _ELEM_REGISTRY["LadrunoUP"].ndf_required,  # type: ignore[dict-item]
}


#: Frame element tokens whose parser demands the FRAME builder ndf (2-D: 3,
#: 3-D: 6) and refuses otherwise — on both interpreters, never consulting
#: the nodes' per-node ``-ndf``.  Unlike :data:`_BUILDER_NDF_GATED` these
#: are NOT bracketed: a bracket would purge the ``geomTransf`` /
#: ``beamIntegration`` / ``damping`` they reference (ADR 0099 INV-1/INV-3),
#: so the envelope itself must be the frame ndf, and the emit refuses
#: otherwise (``validate_frame_builder_ndf``).
#:
#: Audited against the fork source 2026-11-07: ``ElasticBeam2d.cpp:80`` /
#: ``ElasticBeam3d.cpp:128`` (py) and ``TclElasticBeamCommand.cpp:63-65,
#: 181-183`` (Tcl); ``ForceBeamColumn2d.cpp:100`` / ``3d.cpp:104`` and
#: ``DispBeamColumn2d.cpp:156`` / ``3d.cpp:147`` (py; the Tcl
#: ``TclForceBeamColumnCommand.cpp:103-110`` also takes 2-D ndf 4, outside
#: the intersection); ``ElasticTimoshenkoBeam2d.cpp:85`` /
#: ``3d.cpp:81``; ``OPS_LadrunoDispBeamColumn.cpp:72-78``;
#: ``OPS_LadrunoIMKBeam.cpp:99-107``.  ``LadrunoForceBeamColumn`` has no
#: source in the audited tree; it is listed by analogy with its Disp twin.
_FRAME_BUILDER_NDF: "dict[str, dict[int, int]]" = {
    token: {2: 3, 3: 6}
    for token in (
        "elasticBeamColumn",
        "forceBeamColumn",
        "dispBeamColumn",
        "ElasticTimoshenkoBeam",
        "LadrunoDispBeamColumn",
        "LadrunoForceBeamColumn",
        "LadrunoIMKBeam",
    )
}


def element_frame_builder_ndf(class_name: str, ndm: int) -> "int | None":
    """Return the builder ``ndf`` a frame element's parser demands at
    ``ndm`` (see :data:`_FRAME_BUILDER_NDF`), or ``None`` when the class
    has no frame gate."""
    token = _CLASS_TOKEN_ALIASES.get(class_name, class_name)
    return _FRAME_BUILDER_NDF.get(token, {}).get(int(ndm))


def element_builder_ndf(
    class_name: str, ndm: "int | None" = None,
) -> "int | None":
    """Return the BUILDER ``ndf`` an ``Element`` subclass's upstream parser
    demands (see :data:`_BUILDER_NDF_GATED`), or ``None`` when the parser
    reads per-node ndf like everything else (no bracket needed).

    ``ndm`` is consulted only for the classes whose gate is ndm-dependent
    (``LadrunoUP``: ``ndf = ndm+1``); omitting it for one of those raises.
    """
    token = _CLASS_TOKEN_ALIASES.get(class_name, class_name)
    need = _BUILDER_NDF_GATED.get(token)
    if isinstance(need, dict):
        if ndm is None:
            raise ValueError(
                f"element_builder_ndf: {token!r} has an ndm-dependent builder "
                f"gate {need} — pass ndm."
            )
        try:
            return need[int(ndm)]
        except KeyError:
            raise ValueError(
                f"element_builder_ndf: no builder-ndf entry for ndm={ndm} on "
                f"{token!r} (have {sorted(need)})"
            ) from None
    return need


# ---------------------------------------------------------------------------
# Builder-scoped declarations -- what a bracket DESTROYS (ADR 0099 INV-2)
# ---------------------------------------------------------------------------

#: Primitive families whose OpenSees declaration is destroyed by a
#: ``model BasicBuilder`` re-issue -- the other half of the
#: :data:`_BUILDER_NDF_GATED` audit.  ``specifyModelBuilder`` (fork
#: ``SRC/modelbuilder/tcl/myCommands.cpp:85``) deletes the old builder
#: before constructing the new one, and ``~TclModelBuilder()`` (fork
#: ``SRC/modelbuilder/tcl/TclModelBuilder.cpp:681``) purges a set of
#: *process-global* registries on the way out.  The ``Domain`` is a
#: file-static that is reused, so nodes and elements survive -- which is
#: exactly why :func:`open_builder_ndf_bracket`'s "does not wipe the
#: domain" premise read as safe and hid this.
#:
#: Measured on Ladruno build ``25a0647f``, one probe deck per row:
#:
#:   * **survive** -- ``node``, ``uniaxialMaterial``, ``nDMaterial``,
#:     ``section``, and the analysis chain (their ``clearAll`` calls are
#:     commented out in the destructor, or they are not builder-owned).
#:   * **destroyed** -- ``timeSeries``, ``geomTransf``,
#:     ``beamIntegration``, ``damping``.  ``damping`` is the dangerous
#:     one: ``region -damp`` WARNS and continues rather than erroring,
#:     so the deck runs and reports an undamped answer.
#:
#: The destructor also clears ``frictionModel`` / ``limitCurve`` /
#: ``damageModel`` / ``hystereticBackbone``; none of the four is
#: reachable from apeGmsh today (no primitive, no namespace, no
#: ``Emitter`` Protocol method).  Whoever wires friction bearings adds
#: them here.
#: Primitive base -> the OpenSees declaration keyword it emits, so a
#: diagnostic can name ``geomTransf`` rather than the concrete class
#: ``Linear`` (which is also a TimeSeries spelling) -> the element
#: ARG-TAIL FLAGS through which an element line references one by tag.
#:
#: The third column exists for the replay guard: a rehydrated deck record
#: carries flags and ints, not typed primitives, so ``dependencies()`` is
#: unavailable and the reference has to be recognised in the arg tail.
#: Keeping it in this table rather than at the call site is INV-2 -- one
#: row to re-audit when the fork changes.  Positional (unflagged)
#: references -- ``dispBeamColumn``'s transfTag / integrationTag -- are
#: deliberately NOT listed: no gated element takes one (the five non-quad
#: gated classes are ``nodes matTag`` + options, and ``quad`` is
#: ``nodes thick type matTag``), so a flag scan is sufficient AND cannot
#: false-positive on an ungated element's positional tag.
_BUILDER_SCOPED_KINDS: "tuple[tuple[type, str, tuple[str, ...]], ...]" = (
    # -fx/-fy/-fz ride ASDAbsorbingBoundary* (ungated) -- listed so the
    # set is complete if a gated absorbing shape ever lands.
    (TimeSeries,      "timeSeries",      ("-fx", "-fy", "-fz")),
    (GeomTransf,      "geomTransf",      ()),
    (BeamIntegration, "beamIntegration", ()),
    # -damp is emitted by exactly one helper (``damp_args``,
    # ``_internal/tag_resolution.py``); ``quad`` is the only gated class
    # carrying a ``damp`` field today.
    (Damping,         "damping",         ("-damp",)),
)

_BUILDER_SCOPED_BASES: "tuple[type, ...]" = tuple(
    base for base, _kw, _flags in _BUILDER_SCOPED_KINDS
)

#: ``flag token -> declaration keyword``, derived from the one table.
_BUILDER_SCOPED_FLAGS: "dict[str, str]" = {
    flag: keyword
    for _base, keyword, flags in _BUILDER_SCOPED_KINDS
    for flag in flags
}


def builder_scoped_kind_for_arg(arg: object) -> "str | None":
    """The declaration keyword an element ARG-TAIL token references.

    ``None`` for anything that is not a builder-scoped flag.  Used by the
    replay-side guard, which sees deck records rather than specs.
    """
    return _BUILDER_SCOPED_FLAGS.get(arg) if isinstance(arg, str) else None


def is_builder_scoped(prim: object) -> bool:
    """True iff ``prim``'s declaration dies at the next ``model`` re-issue.

    See :data:`_BUILDER_SCOPED_KINDS` for the fork audit behind the set.
    """
    return isinstance(prim, _BUILDER_SCOPED_BASES)


def builder_scoped_kind(prim: object) -> "str | None":
    """The OpenSees keyword ``prim`` declares, if it is builder-scoped."""
    for base, keyword, _flags in _BUILDER_SCOPED_KINDS:
        if isinstance(prim, base):
            return keyword
    return None


# ---------------------------------------------------------------------------
# Transf-arg-tail slot lookup (shared single source of truth, ADR 0018 INV-3)
# ---------------------------------------------------------------------------

#: Beam-column element types whose geomTransf tag is the first positional
#: arg after connectivity (``args`` tail index 0).  These are absent from
#: :data:`_ELEM_REGISTRY` (which only carries the scalar-property beam
#: forms); the position is a stable OpenSees convention:
#: ``element forceBeamColumn $ele $iN $jN $transfTag $integrationTag``.
#: ``LadrunoDispBeamColumn`` shares the ``$iN $jN $transfTag $integrationTag``
#: layout (transfTag at tail index 0), so it joins this set.
#: ``LadrunoIMKBeam`` does NOT — its transfTag follows inline section
#: properties (``A E [G Jx Iy] Iz $transfTag``), not at tail 0.
_FORCE_DISP_BEAMS: frozenset[str] = frozenset(
    {"forceBeamColumn", "dispBeamColumn", "LadrunoDispBeamColumn", "LadrunoForceBeamColumn"})


def _transf_arg_tail_index(
    type_token: str, ndm: int, registry: dict[str, Any],
) -> "int | None":
    """Return the ``args``-tail index of the geomTransf tag, or ``None``.

    ``args`` is the element's positional list *after* the connectivity
    prefix is dropped (h5-schema.md ``/opensees/element_meta``).  In the
    vocabulary the connectivity prefix is the leading ``"nodes"`` slot,
    so the tail index is ``slots.index("transfTag") - 1``.  ``None``
    means "this element type carries no geomTransf" (solids, trusses,
    shells) — the caller skips it.

    Single source of truth for the writer/reader join (ADR 0018 INV-3).
    Both :class:`H5Emitter.add_oriented_elements` (writer) and
    :meth:`h5_reader.H5Model.element_local_axes_vecxz` (reader) consult
    this function so the transf tag is always written at the slot the
    reader will read.
    """
    if type_token in _FORCE_DISP_BEAMS:
        return 0
    spec = registry.get(type_token)
    if spec is None:
        return None
    if ndm == 2:
        slots = getattr(spec, "slots_2d", None)
    elif ndm == 3:
        slots = getattr(spec, "slots_3d", None)
    else:
        slots = None
    if slots is None:
        slots = (
            getattr(spec, "slots_3d", None)
            or getattr(spec, "slots_2d", None)
            or getattr(spec, "slots", None)
        )
    if not slots or "transfTag" not in slots:
        return None
    return int(slots.index("transfTag")) - 1


def known_beam_type_tokens(ndm: int) -> tuple[str, ...]:
    """Return the sorted tuple of beam-type tokens with a transf slot at ``ndm``.

    Used at inject time (ADR 0018 INV-7) to validate a user-supplied
    ``ele_type`` and produce a helpful raise message listing the valid
    options.
    """
    tokens = sorted(_FORCE_DISP_BEAMS)
    for token, spec in _ELEM_REGISTRY.items():
        if not getattr(spec, "needs_transf", False):
            continue
        if _transf_arg_tail_index(token, ndm, _ELEM_REGISTRY) is not None:
            tokens.append(token)
    return tuple(sorted(set(tokens)))


# ---------------------------------------------------------------------------
# Out-of-plane σ_zz capability (plane-strain stress response)
# ---------------------------------------------------------------------------
#
# The fork exposes a 4-component plane-element response
# ``stressesPlaneStrain`` = ``[σxx, σyy, σxy, σzz]`` per Gauss point — a
# strict superset of the 3-component ``stresses``.  The σzz term comes from
# ``NDMaterial::getStressZZ()``, whose base implementation returns
# ``quiet_NaN`` (``NDMaterial.cpp:226``).  Recording the 4-component form on
# an element/material pair that cannot supply σ33 therefore writes an
# all-NaN column, which is strictly WORSE than the ν-recovery fallback in
# :mod:`apeGmsh.results._plane_recovery` (NaN propagates silently through von
# Mises, the principals and every other invariant).  Both lists below are the
# gate that keeps that from happening; they were audited against the fork
# source on 2026-08-18.

#: The recorder response token that carries σzz.  The fork canonicalizes it
#: to ``stressPlaneStrain`` internally (``LadrunoResponseTokens.h:74``); the
#: spelling emitted here is the one every plane element's ``setResponse``
#: matches directly.
STRESS_PLANE_STRAIN_RESPONSE: str = "stressesPlaneStrain"

#: apeGmsh ``Element`` classes whose ``setResponse`` accepts
#: :data:`STRESS_PLANE_STRAIN_RESPONSE` — ``FourNodeQuad.cpp:1396``,
#: ``Tri31.cpp:1260``, ``BezierTri6.cpp:1552``, ``LadrunoQuad.cpp:1522``,
#: ``LadrunoCST.cpp:773``, ``LadrunoLST.cpp:874``.  ``SixNodeTri`` and
#: ``LadrunoUP`` are plane elements WITHOUT the branch, so they are absent.
SIGMA_ZZ_ELEMENT_CLASSES: frozenset[str] = frozenset({
    "BezierTri6",
    "FourNodeQuad",
    "LadrunoCST",
    "LadrunoLST",
    "LadrunoQuad",
    "Tri31",
})

#: apeGmsh ``NDMaterial`` classes that expose a real σ33 through the
#: plane-strain view an element requests with ``getCopy("PlaneStrain")``:
#: ``ElasticIsotropic`` → ``ElasticIsotropicPlaneStrain2D.cpp:138``,
#: ``J2Plasticity`` → ``J2PlaneStrain.cpp:191``, ``DruckerPrager`` →
#: ``DruckerPragerPlaneStrain.cpp:122``, ``PlaneStrain`` (the 3-D wrapper) →
#: ``PlaneStrainMaterial.cpp:228``.  ``LadrunoJ2`` (``LadrunoJ2.cpp:407``)
#: and ``LadrunoConcrete3D`` (``LadrunoConcrete3D.cpp:485``) answer only when
#: their own ``dim == DIM_PSTRAIN`` — which is exactly what the
#: ``plane_type`` gate in :func:`element_records_stress_zz` enforces.  Every
#: other nD material inherits the NaN default.
SIGMA_ZZ_MATERIAL_CLASSES: frozenset[str] = frozenset({
    "DruckerPrager",
    "ElasticIsotropic",
    "J2Plasticity",
    "LadrunoConcrete3D",
    "LadrunoJ2",
    "PlaneStrain",
})

#: apeGmsh ``NDMaterial`` classes that must not be paired with an ``ssp``
#: element formulation.  The ``ssp`` stabilization stiffness is built from the
#: material's INITIAL tangent, and ``ManzariDafalias::initialize()``
#: (``ManzariDafalias.cpp:826-864``) evaluates that tangent through the
#: ``GetElasticModuli`` call at ``:855`` at a hard-coded reference stress
#: ``p = P_atm``, regardless of the model's real confinement — so at low or
#: high confinement the stabilization is scaled from the wrong reference.
#: ``SAniSandMS`` is a separate implementation, not a subclass, but its own
#: ``initialize()`` (``SAniSandMS.cpp:1010-1013``) hard-codes the same
#: ``p = P_atm`` reference, so the pairing is unsafe there too.
#: Known upstream ``ssp``
#: defect; fix deferred (TIMs report item 9), so the pairing only warns.
#: ``LadrunoSANISAND`` is the fork's C++ subclass of ``ManzariDafalias``;
#: its ``initialize()`` chains to the base's (``LadrunoSANISAND.cpp:527``),
#: so the hard-coded ``p = P_atm`` reference carries over unchanged.
SSP_UNSAFE_MATERIAL_CLASSES: frozenset[str] = frozenset({
    "ManzariDafalias",
    "SAniSandMS",
    "LadrunoSANISAND",
})


def element_records_stress_zz(spec: Any) -> bool:
    """True when an ``Element`` spec's Gauss points can record a real σ_zz.

    All three conditions must hold: the element class has the
    :data:`STRESS_PLANE_STRAIN_RESPONSE` branch, it is configured for plane
    strain (a plane-stress view leaves σzz at the material's NaN default —
    and σzz is 0 there by definition anyway), and its nD material overrides
    ``getStressZZ``.  Anything unrecognised answers ``False``: the caller
    then keeps the plain ``stresses`` token and the read side reconstructs
    σzz from ν, which is an approximation but never a NaN.
    """
    if type(spec).__name__ not in SIGMA_ZZ_ELEMENT_CLASSES:
        return False
    if getattr(spec, "plane_type", None) != "PlaneStrain":
        return False
    return type(getattr(spec, "material", None)).__name__ in (
        SIGMA_ZZ_MATERIAL_CLASSES
    )


def cpp_class_name_for_pgs(
    bridge: Any, pgs: "tuple[str, ...] | None",
) -> "str | None":
    """The single C++ element class covering ``pgs``, or ``None``.

    Walks ``bridge._primitives`` for ``Element`` instances whose ``pg``
    is in ``pgs`` and maps each through :data:`_ELEM_REGISTRY`.  Returns
    ``None`` when there is no bridge, no PG was named, or the PGs span
    more than one class — the ``.out`` transcoder needs exactly one.

    Feeds ``element_class_name`` on both read routes.  ``_identify_layout``
    cannot separate two catalog entries that share a flat column width
    (``LadrunoLST`` and ``BezierTri6`` are both 3 GP x 4 components under
    ``stress_plane_strain``, and both 3 GP x 3 under ``stress``), so
    without this hint such a record raises ``Ambiguous catalog match``
    and the user has to name the class by hand.
    """
    if not pgs or bridge is None:
        return None
    from ._internal.types import Element

    wanted = set(pgs)
    names: set[str] = set()
    for prim in getattr(bridge, "_primitives", ()):
        if not isinstance(prim, Element):
            continue
        if getattr(prim, "pg", None) not in wanted:
            continue
        ops_type = type(prim).__name__
        spec = _ELEM_REGISTRY.get(ops_type)
        names.add(spec.cpp_class_name or ops_type if spec else ops_type)
    if len(names) == 1:
        return next(iter(names))
    return None


# ---------------------------------------------------------------------------
# Runtime capability probes (ADR 0108)
# ---------------------------------------------------------------------------

#: How many floats the fork's ``ladrunoBranch`` material response returns —
#: ``[branch, gamma0, gamma1, f1_trial, f2_trial, forcedAccept, I1,
#: detAmin]`` (``DruckerPrager::getLadrunoBranch()``, fork ADR-95).  The
#: names of those eight columns live on the READ side
#: (``results.readers._ladruno_element_io._MATERIAL_BUCKET_TOKENS``); the
#: bridge deliberately knows only the width, so the layering stays
#: results -> opensees and not back.
LADRUNO_BRANCH_WIDTH = 8

#: Element classes whose ``setResponse`` forwards ``material <gp> <token>``
#: to the NDMaterial, so the probe below can be aimed at one of their
#: elements (fork ADR-95 forwards ``ladrunoBranch`` on exactly these).
LADRUNO_BRANCH_ELEMENT_CLASSES: frozenset[str] = frozenset({
    "LadrunoBrick",
    "LadrunoBrick20",
    "BezierTet10",
    "TenNodeTetrahedron",
})


def probe_ladruno_branch(
    ops: Any, element_tag: int, *, gauss_point: int = 1,
) -> bool:
    """True when this engine answers the ADR-95 DruckerPrager diagnostic.

    Calls ``ops.eleResponse(element_tag, "material", "<gp>",
    "ladrunoBranch")`` on a live domain and reports whether it came back
    with the documented :data:`LADRUNO_BRANCH_WIDTH` floats.

    **An empty reply is the capability probe.**  Every engine older than
    fork build ``61b3efa04``
    (:data:`~apeGmsh.opensees.material.nd.DP_ADR95_MIN_FORK_BUILD`) — and
    every stock openseespy — parses a ``DruckerPrager`` deck identically
    and answers ``[]`` here, because the response did not exist.  That
    same engine also gets the tension-cutoff return map wrong, so the
    empty list is not just "no diagnostic": it is "do not believe this
    run's collapse load on quadratic solid elements".  The ASD-DP sibling
    (``ASDPlasticMaterial3D`` + ``DruckerPrager_YF``) needs a second,
    later floor, ``67474aeb7``, for its apex classification; there is no
    response token for that one, so it cannot be probed this way —
    compare :func:`apeGmsh.opensees.emitter.live.get_backend_build`.

    ``element_tag`` must name an element of a class in
    :data:`LADRUNO_BRANCH_ELEMENT_CLASSES` using a UW ``DruckerPrager``
    material; anything else answers ``[]`` for reasons that have nothing
    to do with the build, and the caller would misread it as an old
    engine.  ``gauss_point`` is 1-based, as OpenSees counts them.

    Raises ``ValueError`` on a reply that is neither empty nor exactly
    eight long: a third width means the fork changed the response and
    every by-position name downstream is now wrong — louder is better
    than a mislabelled census.
    """
    vals = ops.eleResponse(
        int(element_tag), "material", str(int(gauss_point)), "ladrunoBranch",
    )
    n = len(vals)
    if n == 0:
        return False
    if n != LADRUNO_BRANCH_WIDTH:
        raise ValueError(
            f"ops.eleResponse({element_tag}, 'material', "
            f"'{gauss_point}', 'ladrunoBranch') returned {n} values; fork "
            f"ADR-95 documents exactly {LADRUNO_BRANCH_WIDTH} "
            f"([branch, gamma0, gamma1, f1_trial, f2_trial, forcedAccept, "
            f"I1, detAmin]). Refusing to answer the probe: a changed width "
            f"means the by-position column names in the .ladruno reader "
            f"(material.ladrunoBranch) no longer describe what the engine "
            f"writes."
        )
    return True
