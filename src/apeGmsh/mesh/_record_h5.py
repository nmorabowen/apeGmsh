"""Symmetric compound-dtype helpers for the broker's record-set H5 writers.

Master plan
([phase-8-untangle.md §3 (deleted in N3, pinned at a9f8b670)](https://github.com/nmorabowen/apeGmsh/blob/a9f8b670df700dd5b1a9c40f5c7d1f25dd1d400b/architecture/phase-8-untangle.md))
specifies that every record-set group in ``model.h5`` shares the same
outer 4-field compound:

* ``target_kind``  — vlen utf-8, one of ``"node"`` / ``"element"`` / ``"pg"``
* ``target``       — vlen utf-8, tag (str) or PG name
* ``payload_kind`` — vlen utf-8, record subtype (e.g. ``"rigid_beam"``)
* ``payload``      — compound, per-kind nested dtype

:func:`make_record_dtype` returns the outer compound for any payload
dtype.  Per-record-type payload dtype factories live alongside:
:func:`node_pair_payload_dtype`, :func:`node_group_payload_dtype`,
:func:`interpolation_payload_dtype`, :func:`surface_coupling_payload_dtype`,
:func:`node_to_surface_payload_dtype`, :func:`nodal_load_payload_dtype`,
:func:`element_load_payload_dtype`, :func:`sp_payload_dtype`,
:func:`mass_payload_dtype`.

The actual broker-side writer that builds rows of these dtypes lives in
:mod:`apeGmsh.mesh._femdata_h5_io` (Phase 8.5).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    pass


__all__ = [
    "element_load_payload_dtype",
    "interpolation_payload_dtype",
    "make_record_dtype",
    "mass_payload_dtype",
    "node_group_payload_dtype",
    "node_pair_payload_dtype",
    "node_to_surface_payload_dtype",
    "nodal_load_payload_dtype",
    "rebar_element_payload_dtype",
    "reinforce_tie_payload_dtype",
    "sp_payload_dtype",
    "surface_coupling_payload_dtype",
]


def _utf8() -> Any:
    """Return the h5py variable-length UTF-8 string dtype."""
    import h5py
    return h5py.string_dtype(encoding="utf-8")


def _vlen(scalar_dtype: Any) -> Any:
    """Return an h5py variable-length array dtype for the given scalar."""
    import h5py
    return h5py.vlen_dtype(np.dtype(scalar_dtype))


def make_record_dtype(payload_dtype: np.dtype) -> np.dtype:
    """Return the 4-field outer compound for a record-set dataset.

    Every record-set dataset on disk has rows of this dtype.  The
    ``payload`` field's nested compound type is what differs from
    kind to kind; the outer three string fields are universal so a
    viewer can dispatch on ``payload_kind`` with one reader.
    """
    return np.dtype([
        ("target_kind", _utf8()),
        ("target", _utf8()),
        ("payload_kind", _utf8()),
        ("payload", payload_dtype),
    ])


# ---------------------------------------------------------------------------
# Constraint payload dtypes
# ---------------------------------------------------------------------------


def node_pair_payload_dtype() -> np.dtype:
    """Payload dtype for :class:`NodePairRecord`.

    Used by kinds ``equal_dof``, ``rigid_beam``, ``rigid_beam_stiff``,
    ``rigid_rod``, ``penalty``.  ``offset`` is filled with NaN when
    the record carries no offset (e.g. ``equal_dof``);
    ``penalty_stiffness`` is NaN when not a ``penalty`` record.

    The ``name`` field (added in neutral schema 2.5.0) carries the
    pre-mesh declaration name (e.g. ``"wall_pin"``).  Empty string
    means no name was set.  Old 2.4.0 files lack this field and the
    reader probes it presence-detected.
    """
    return np.dtype([
        ("master_node", np.int64),
        ("slave_node", np.int64),
        ("dofs", _vlen(np.int64)),
        ("offset", np.float64, (3,)),
        ("penalty_stiffness", np.float64),
        ("name", _utf8()),
        # Retained-node DOFs for ``equal_dof_mixed`` (ADR 0069, schema
        # 2.17.0). Empty vlen array means "no master_dofs" (every kind
        # other than equal_dof_mixed). Pre-2.17.0 files lack this column;
        # the reader probes ``p.dtype.names`` and falls back to ``None``.
        ("master_dofs", _vlen(np.int64)),
    ])


def node_group_payload_dtype() -> np.dtype:
    """Payload dtype for :class:`NodeGroupRecord`.

    Used by kinds ``rigid_diaphragm``, ``rigid_body``,
    ``kinematic_coupling``.  ``offsets`` is stored as a flat
    ``vlen-float64`` of length ``3 * n_slaves`` (reshape on read);
    ``plane_normal`` is NaN-filled when absent.

    The ``name`` field (added in neutral schema 2.5.0) carries the
    pre-mesh declaration name.  Old 2.4.0 files lack this field.
    """
    return np.dtype([
        ("master_node", np.int64),
        ("slave_nodes", _vlen(np.int64)),
        ("dofs", _vlen(np.int64)),
        ("offsets", _vlen(np.float64)),
        ("plane_normal", np.float64, (3,)),
        ("name", _utf8()),
        # Fork coupling knobs (schema 2.12.0; kinematic_coupling only).
        *_coupling_control_fields(),
        # LadrunoRigidBody emission (ADR 0071, schema 2.19.0; rigid_body
        # only): ``as_element`` 0/1, ``mass`` NaN when condensed. Column
        # names match the NodeGroupRecord fields (record-parity contract).
        # Pre-2.19.0 files lack these — reader probes presence, decodes
        # as_element=False / mass=None.
        ("as_element", np.uint8),
        ("mass", np.float64),
        # LadrunoRigidBody initial angular velocity (ADR 0071 follow-up,
        # schema 2.20.0; rigid_body only): NaN-filled (3,) when no -omega.
        # Pre-2.20.0 files lack it — reader probes presence, decodes None.
        ("omega", np.float64, (3,)),
    ])


def interpolation_payload_dtype() -> np.dtype:
    """Payload dtype for :class:`InterpolationRecord`.

    Used by kinds ``tie``, ``distributing``, ``embedded``.
    ``projected_point`` and ``parametric_coords`` are NaN-filled when
    absent.

    The ``name`` field (added in neutral schema 2.5.0) carries the
    pre-mesh declaration name.  Old 2.4.0 files lack this field.

    Schema 2.8.0 adds five typed columns so the
    ASDEmbeddedNodeElement options carried on the record round-trip
    through H5: ``stiffness`` (``-K``, float64), ``stiffness_p``
    (``-KP``, float64, NaN when ``None``) + ``has_stiffness_p``
    (uint8 presence flag — NaN isn't a clean sentinel because 0 is
    valid penalty data), ``rotational`` (``-rot``, uint8 0/1),
    ``pressure`` (``-p``, uint8 0/1), and ``excess`` (float64, NaN
    when ``None`` — populated by ``resolve_embedded`` as the
    barycentric excess of the slave w.r.t. its host).  Pre-2.8.0
    files lack these columns; the reader probes presence via
    ``p.dtype.names`` and falls back to dataclass defaults
    (``stiffness=1e18``, the rest ``None``/``False``).
    """
    return np.dtype([
        ("slave_node", np.int64),
        ("master_nodes", _vlen(np.int64)),
        ("weights", _vlen(np.float64)),
        ("dofs", _vlen(np.int64)),
        ("projected_point", np.float64, (3,)),
        ("parametric_coords", np.float64, (2,)),
        ("name", _utf8()),
        # ASDEmbeddedNodeElement options (schema 2.8.0)
        ("stiffness", np.float64),
        ("stiffness_p", np.float64),
        ("has_stiffness_p", np.uint8),
        ("rotational", np.uint8),
        ("pressure", np.uint8),
        ("excess", np.float64),
        # Enforcement route (ADR 0068): "penalty" | "penalty_al" |
        # "equation". Pre-2.14.0 files lack this column; the reader probes
        # ``p.dtype.names`` and falls back to "penalty".
        ("enforce", _utf8()),
        # Fork coupling knobs (schema 2.12.0; distributing only).
        *_coupling_control_fields(),
        # stiffness="auto" sentinel (schema 2.27.0): 1 ⇒ the record's
        # penalty stiffness is resolved at emit from the host material
        # (K = α·E_host·L_char) and the ``stiffness`` column holds a
        # placeholder.  Pre-2.27.0 files lack the column; the reader
        # probes presence and decodes the numeric ``stiffness``.
        ("stiffness_auto", np.uint8),
    ])


def _coupling_control_fields() -> list[tuple]:
    """Structured-dtype columns for :class:`CouplingControl` (schema 2.12.0;
    host auto-scalers added in 2.13.0).

    Carries the explicit fork-coupling knobs so they round-trip:
    ``cpl_has`` (uint8 presence flag — distinguishes "no control / use
    fork defaults" from "control with all-default values", and lets a
    NaN-free reader reconstruct ``None`` vs a real object), ``cpl_k`` /
    ``cpl_kr`` / ``cpl_dtcr`` (float64, NaN when the knob is unset),
    ``cpl_enforce`` (uint8: 0=penalty, 1=al), ``cpl_absolute`` (uint8
    0/1). Pre-2.12.0 files lack these columns; the reader probes
    ``p.dtype.names`` and falls back to ``control=None``.

    Schema 2.13.0 adds the host auto-scalers: ``cpl_k_auto`` (uint8 0/1 —
    ``k="auto"``; ``cpl_k`` is NaN then), ``cpl_k_alpha`` (float64, NaN
    when unset), ``cpl_host`` (int64 **FEM element id** — stable across
    emits, deliberately NOT the emit-time ops tag; ``-1`` = none) and
    ``cpl_wcap`` (float64, NaN when unset). 2.12.0 files lack these four;
    the reader probes ``cpl_k_auto`` and falls back to the v1 knobs only.

    Schema 2.33.0 adds ``cpl_al_update`` (uint8 code 0=unset / 1=commit /
    2=iter — the ``-alUpdate`` AL Uzawa cadence from fork PR #839).
    Pre-2.33.0 files lack it; the reader probes presence and decodes
    ``al_update=None`` (which IS the fork default cadence, so the meaning
    of an older file is unchanged).
    """
    return [
        ("cpl_has", np.uint8),
        ("cpl_k", np.float64),
        ("cpl_kr", np.float64),
        ("cpl_enforce", np.uint8),
        ("cpl_dtcr", np.float64),
        ("cpl_absolute", np.uint8),
        # Host auto-scalers (schema 2.13.0).
        ("cpl_k_auto", np.uint8),
        ("cpl_k_alpha", np.float64),
        ("cpl_host", np.int64),
        ("cpl_wcap", np.float64),
        # EmbeddedNodeControl pressure tie (ADR 0069 follow-up, schema
        # 2.18.0). Present ⇒ the decoded control is an EmbeddedNodeControl;
        # ``cpl_pressure`` 0/1, ``cpl_kp`` NaN when unset. Pre-2.18.0 files
        # lack these two; the reader probes ``cpl_pressure`` presence and
        # decodes the base CouplingControl.
        ("cpl_pressure", np.uint8),
        ("cpl_kp", np.float64),
        # AL Uzawa cadence (fork PR #839, schema 2.33.0). uint8 code
        # 0=unset (-alUpdate omitted ⇒ the fork default "commit"),
        # 1="commit", 2="iter". Pre-2.33.0 files lack the column; the
        # reader probes ``cpl_al_update`` presence and decodes ``None``.
        ("cpl_al_update", np.uint8),
    ]


def surface_coupling_payload_dtype() -> np.dtype:
    """Payload dtype for :class:`SurfaceCouplingRecord`.

    Used by kinds ``tied_contact``, ``mortar``.  The dense
    ``mortar_operator`` matrix is stored as a flat
    ``vlen-float64`` whose row-major shape is recorded in
    ``mortar_operator_shape`` (``(rows, cols)``); ``(0, 0)`` and an
    empty flat array signal "no mortar operator".

    The per-slave-node ``slave_records`` list (one
    :class:`InterpolationRecord` per slave for ``tied_contact``;
    also carried by ``mortar``) **is** persisted, CSR-flattened
    across the ``sr_*`` fields, so a ``tied_contact`` (which has no
    ``mortar_operator``) round-trips losslessly instead of decoding
    to a hollow coupling.  Older files lack the ``sr_*`` fields; the
    reader detects their absence structurally (by payload-field
    signature, not schema version) and yields ``slave_records=[]``
    (the legacy behaviour) for them.

    Schema 2.8.0 mirrors the ``interpolation_payload_dtype``
    extension into the sr_* lane so the ASDEmbeddedNodeElement
    options on each slave record round-trip too — without them, a
    tied_contact / mortar whose slave records carry a custom ``-K``
    silently reverts to the dataclass defaults on read, then the
    bridge emits ``-K 1e18`` instead.  Pre-2.8.0 files lack
    ``sr_stiffness`` / ``sr_stiffness_p`` / ``sr_has_stiffness_p`` /
    ``sr_rotational`` / ``sr_pressure`` / ``sr_excess``; presence is
    probed structurally (same pattern as the original ``sr_*``
    detection).

    Schema 2.12.0 likewise mirrors the ``cpl_*`` CouplingControl
    columns (see :func:`_coupling_control_fields`) into the sr_* lane
    as per-slave vlen arrays, so a slave record carrying explicit
    fork-coupling knobs round-trips.  Pre-2.12.0 files lack the
    ``sr_cpl_*`` fields; presence is probed structurally.  Schema
    2.13.0 extends the mirror with the host auto-scalers
    (``sr_cpl_k_auto`` / ``sr_cpl_k_alpha`` / ``sr_cpl_host`` /
    ``sr_cpl_wcap``), probed independently via ``sr_cpl_k_auto``.
    """
    return np.dtype([
        ("master_nodes", _vlen(np.int64)),
        ("slave_nodes", _vlen(np.int64)),
        ("dofs", _vlen(np.int64)),
        ("mortar_operator_shape", np.int64, (2,)),
        ("mortar_operator", _vlen(np.float64)),
        # slave_records (per-slave InterpolationRecord) — CSR-flattened
        # so the ragged list round-trips without a nested dtype.
        ("sr_slave_nodes", _vlen(np.int64)),     # (n_sr,)
        ("sr_master_counts", _vlen(np.int64)),   # (n_sr,) split sizes
        ("sr_master_nodes", _vlen(np.int64)),    # concat, split by counts
        ("sr_weights", _vlen(np.float64)),       # concat, same split
        ("sr_dof_counts", _vlen(np.int64)),      # (n_sr,) split sizes
        ("sr_dofs", _vlen(np.int64)),            # concat, split by dof_counts
        ("sr_projected", _vlen(np.float64)),     # 3*n_sr (NaN per missing)
        ("sr_parametric", _vlen(np.float64)),    # 2*n_sr (NaN per missing)
        # name (neutral schema 2.5.0): pre-mesh declaration name.
        # Old 2.4.0 files lack this field; reader probes presence.
        ("name", _utf8()),
        # ASDEmbeddedNodeElement options per slave record (schema 2.8.0)
        ("sr_stiffness", _vlen(np.float64)),       # (n_sr,)
        ("sr_stiffness_p", _vlen(np.float64)),     # (n_sr,) NaN when None
        ("sr_has_stiffness_p", _vlen(np.uint8)),   # (n_sr,) 0/1 presence
        ("sr_rotational", _vlen(np.uint8)),        # (n_sr,) 0/1
        ("sr_pressure", _vlen(np.uint8)),          # (n_sr,) 0/1
        ("sr_excess", _vlen(np.float64)),          # (n_sr,) NaN when None
        # Enforcement route per slave record (ADR 0068, schema 2.14.0):
        # uint8 code 0=penalty 1=penalty_al 2=equation. Pre-2.14.0 files
        # lack this; reader probes presence and falls back to penalty.
        ("sr_enforce", _vlen(np.uint8)),           # (n_sr,)
        # CouplingControl per slave record (schema 2.12.0 mirror of
        # the cpl_* columns; see _coupling_control_fields).
        ("sr_cpl_has", _vlen(np.uint8)),           # (n_sr,) 0/1 presence
        ("sr_cpl_k", _vlen(np.float64)),           # (n_sr,) NaN when unset
        ("sr_cpl_kr", _vlen(np.float64)),          # (n_sr,) NaN when unset
        ("sr_cpl_enforce", _vlen(np.uint8)),       # (n_sr,) 0=penalty 1=al
        ("sr_cpl_dtcr", _vlen(np.float64)),        # (n_sr,) NaN when unset
        ("sr_cpl_absolute", _vlen(np.uint8)),      # (n_sr,) 0/1
        # Host auto-scalers per slave record (schema 2.13.0 mirror).
        ("sr_cpl_k_auto", _vlen(np.uint8)),        # (n_sr,) 0/1
        ("sr_cpl_k_alpha", _vlen(np.float64)),     # (n_sr,) NaN when unset
        ("sr_cpl_host", _vlen(np.int64)),          # (n_sr,) FEM eid, -1=none
        ("sr_cpl_wcap", _vlen(np.float64)),        # (n_sr,) NaN when unset
        # EmbeddedNodeControl pressure tie per slave (schema 2.18.0 mirror).
        ("sr_cpl_pressure", _vlen(np.uint8)),      # (n_sr,) 0/1
        ("sr_cpl_kp", _vlen(np.float64)),          # (n_sr,) NaN when unset
        # AL Uzawa cadence per slave (schema 2.33.0 mirror of
        # ``cpl_al_update``): 0=unset, 1=commit, 2=iter.
        ("sr_cpl_al_update", _vlen(np.uint8)),     # (n_sr,) 0/1/2
        # stiffness="auto" sentinel per slave record (schema 2.27.0
        # mirror of ``stiffness_auto``): 1 ⇒ resolved at emit from the
        # host material; the ``sr_stiffness`` entry holds a placeholder.
        ("sr_stiffness_auto", _vlen(np.uint8)),    # (n_sr,) 0/1
    ])


def node_to_surface_payload_dtype() -> np.dtype:
    """Payload dtype for :class:`NodeToSurfaceRecord`.

    Used by kinds ``node_to_surface`` and ``node_to_surface_spring``.

    Stores the high-level fields directly (``master_node``,
    ``slave_nodes``, ``phantom_nodes``, ``phantom_coords``, ``dofs``).
    The nested ``rigid_link_records`` and ``equal_dof_records`` lists
    of :class:`NodePairRecord` are NOT stored — they are derivable
    from the high-level fields by the same expansion the resolver
    runs (one rigid_beam link per phantom + one equal_dof from each
    phantom to its slave for translational DOFs).
    """
    return np.dtype([
        ("master_node", np.int64),
        ("slave_nodes", _vlen(np.int64)),
        ("phantom_nodes", _vlen(np.int64)),
        ("phantom_coords", _vlen(np.float64)),
        ("dofs", _vlen(np.int64)),
        # name (neutral schema 2.5.0): pre-mesh declaration name.
        # Old 2.4.0 files lack this field; reader probes presence.
        ("name", _utf8()),
    ])


def reinforce_tie_payload_dtype() -> np.dtype:
    """Payload dtype for :class:`ReinforceTieRecord` (neutral schema 2.15.0).

    One resolved ``LadrunoEmbeddedRebar`` tie (g.reinforce / ADR 20 R2b):
    a 1-to-N coupling of one rebar node to the host element's nodes — so
    this is simpler than ``surface_coupling_payload_dtype`` (no CSR-of-CSR;
    ``host_nodes`` + the parallel ``weights`` are single vlen arrays).
    Optional scalars use the NaN sentinel (floats) / ``""`` (strings); a
    ``has_*`` flag disambiguates "absent" from "empty" for the vlen /
    fixed-shape geometric fields.  The co-rotated bar-axis columns
    (``corot`` + ``shape_b`` / ``has_shape_b``, ADR 20 §10.5, additive in
    neutral 2.26.0) carry the ``-corot -shapeB`` point-B weights (parallel to
    ``host_nodes``).  The yield-penetration columns (``yield_pen`` +
    ``bar_nodes``, additive in neutral 2.37.0) carry ``-yieldPen epsY epsSu
    -barNodes n1 [n2]``.  Stored in a dedicated ``/reinforce_ties`` group (NOT
    under ``/constraints/``, whose subset-match reader dispatch would
    mis-route it).
    """
    return np.dtype([
        ("rebar_node", np.int64),
        ("host_nodes", _vlen(np.int64)),     # the -shape host node list
        ("weights", _vlen(np.float64)),      # Nᵢ(ξ), parallel to host_nodes
        ("has_weights", np.uint8),           # 0 ⇒ weights is None
        ("direction", np.float64, (3,)),     # unit bar axis d̂ (NaN ⇒ None)
        ("has_direction", np.uint8),
        ("corot", np.uint8),                 # 0/1 co-rotated bar axis (-corot)
        ("shape_b", _vlen(np.float64)),      # NshapeB point-B weights (-shapeB)
        ("has_shape_b", np.uint8),           # 0 ⇒ shape_b is None (no corot)
        ("bond_scale", np.float64),          # π·d_b·L_trib  (NaN ⇒ None)
        ("bond", _utf8()),                   # LadrunoBondSlip name ("" ⇒ None)
        ("perfect", np.float64),             # perfect-bond kAxial (NaN ⇒ None)
        ("kt", np.float64),                  # transverse penalty (NaN ⇒ None)
        ("kt_alpha", np.float64),            # (NaN ⇒ None)
        ("enforce", _utf8()),                # "penalty" | ...
        ("bipenalty", np.uint8),             # 0/1
        ("dtcr", np.float64),                # (NaN ⇒ None)
        ("excess", np.float64),              # inverse-map diag (NaN ⇒ None)
        ("in_bounds", np.uint8),             # 0/1
        ("name", _utf8()),                   # pre-mesh declaration ("" ⇒ None)
        ("yield_pen", np.float64, (2,)),     # (eps_y, eps_su) (NaN ⇒ None)
        ("bar_nodes", _vlen(np.int64)),      # -barNodes (empty when off)
    ])


def rebar_element_payload_dtype() -> np.dtype:
    """Payload dtype for :class:`RebarElementRecord` (neutral schema 2.16.0).

    One auto-emitted structural rebar element (g.rebar.place(
    emit_elements=True), ADR 0067 P5.2 / B1a): the bar's PG label, its
    structural-element kind + uniaxial-material **name** + area, and the
    bar's resolved 2-node line cells (``connectivity``, flat ``2·n_cells``
    int64, reshaped ``(-1, 2)`` on read; ``n_cells`` carried for validation).
    Stored in a dedicated ``/rebar_elements`` group (its own group, like
    ``/reinforce_ties`` — not under ``/constraints|loads|masses``).
    """
    return np.dtype([
        ("pg", _utf8()),                     # bar physical-group label
        ("element", _utf8()),                # "truss" | "beam"
        ("material", _utf8()),               # uniaxial-material name
        ("area", np.float64),                # π·d_b²/4
        ("role", _utf8()),                   # bar role (diagnostics)
        ("connectivity", _vlen(np.int64)),   # flat 2·n_cells (i, j) pairs
        ("n_cells", np.int64),               # len(connectivity)//2 (validation)
    ])


def embed_tie_payload_dtype() -> np.dtype:
    """Payload dtype for :class:`EmbedTieRecord` (neutral schema 2.22.0).

    One resolved ``LadrunoEmbeddedNode`` tie (g.embed): the isotropic sibling
    of :func:`reinforce_tie_payload_dtype` — a 1-to-N coupling of one
    constrained node to the host element's nodes (no bar axis / bond law /
    tributary length). Optional scalars use the NaN sentinel; a ``has_weights``
    flag disambiguates "absent" from "empty". Stored in a dedicated
    ``/embed_ties`` group (NOT under ``/constraints/``, whose subset-match
    reader dispatch would mis-route it).
    """
    return np.dtype([
        ("node", np.int64),                  # the constrained (slave) node
        ("host_nodes", _vlen(np.int64)),     # the -shape host node list
        ("weights", _vlen(np.float64)),      # Nᵢ(ξ), parallel to host_nodes
        ("has_weights", np.uint8),           # 0 ⇒ weights is None
        ("k", np.float64),                   # isotropic penalty (NaN ⇒ None)
        ("k_alpha", np.float64),             # (NaN ⇒ None)
        ("enforce", _utf8()),                # "penalty" | "al"
        ("bipenalty", np.uint8),             # 0/1
        ("dtcr", np.float64),                # (NaN ⇒ None)
        ("staged", np.uint8),                # 1 ⇒ g0 birth; 0 ⇒ -absolute
        ("excess", np.float64),              # inverse-map diag (NaN ⇒ None)
        ("in_bounds", np.uint8),             # 0/1
        ("name", _utf8()),                   # declaration name ("" ⇒ None)
    ])


def contact_payload_dtype() -> np.dtype:
    """Payload dtype for :class:`ContactRecord` (neutral schema 2.21.0).

    One resolved fork contact interaction (g.constraints.contact /
    g.constraints.mortar; ADR 0073). The master is always a faceted surface
    (``master_faces`` flat ``nps·n_faces`` int64, reshaped ``(-1, nps)`` on
    read); the slave is either a node set (NTS, ``slave_nodes``) or a faceted
    surface (mortar, ``slave_faces`` + ``slave_nps``). Optional penalties that
    accept the ``"auto"`` sentinel (``kn``/``eps_n``/``eps_t``) use a
    ``*_mode`` flag (0 ⇒ None, 1 ⇒ "auto", 2 ⇒ numeric in the float column);
    ``soft`` (``float | bool | None``) uses ``soft_mode`` (0 ⇒ None/off, 1 ⇒
    bare ``-soft`` default SOFSCL, 2 ⇒ numeric). Plain optional floats use the
    NaN sentinel; optional integer counts (``max_aug``/``ngp``) use NaN in a
    float column (decoded via round). The edge-edge fallback columns (ADR-57
    E2–E7, additive in neutral 2.25.0) mirror these: ``edge_kn`` uses
    ``edge_kn_mode`` (auto/None/numeric) and ``edge_soft`` uses
    ``edge_soft_mode`` (None/bare/numeric). ``thickness`` (the 2D mortar
    plane-model out-of-plane thickness, additive in neutral 2.31.0) is a
    plain NaN-sentinel float — NaN decodes to ``None``, which IS the fork
    default 1.0, so a file that predates the column reads back as the
    h = 1 it always meant. ``outward_mode`` (additive in
    neutral 2.30.0) is the same idiom for orientation — 0 none / 1 the
    vector in ``outward`` / 2 the fork's declared-winding sentinel, which
    carries no vector at all. A 2D ``outward`` is Z-PADDED into the same
    ``(3,)`` slot rather than reshaped: a 2D direction genuinely has
    z = 0, so nothing downstream (the ``[:3]`` truncations, compose's
    rotation) needs a 2D branch. Stored in a dedicated ``/contacts`` group
    (its own group, like ``/reinforce_ties`` — not under ``/constraints/``,
    whose subset-match reader dispatch would mis-route it; and contacts resolve
    to ``fem.elements.contacts``, a serial-only subsystem).
    """
    return np.dtype([
        ("formulation", _utf8()),            # "nts" | "mortar"
        ("master_faces", _vlen(np.int64)),   # flat nps·n_faces (corner conn)
        ("master_nps", np.int64),            # 2 (2D seg) | 3 (tri) | 4 (quad)
        ("slave_nodes", _vlen(np.int64)),    # NTS node set (empty ⇒ has=0)
        ("has_slave_nodes", np.uint8),       # 0 ⇒ slave_nodes is None (mortar)
        ("slave_faces", _vlen(np.int64)),    # mortar faceted slave (flat)
        ("slave_nps", np.int64),             # mortar slave stride (0 ⇒ NTS)
        ("has_slave_faces", np.uint8),       # 0 ⇒ slave_faces is None (NTS)
        ("outward", np.float64, (3,)),       # global sign ref (NaN ⇒ None)
        ("has_outward", np.uint8),           # 0 ⇒ outward is None
        ("kn", np.float64),                  # NTS normal penalty value
        ("kn_mode", np.uint8),               # 0 None | 1 auto | 2 numeric
        ("kt", np.float64),                  # NTS tangential (NaN ⇒ None)
        ("mu", np.float64),                  # friction coeff (NaN ⇒ None)
        ("eps_n", np.float64),               # mortar ALM normal penalty value
        ("eps_n_mode", np.uint8),            # 0 None | 1 auto | 2 numeric
        ("eps_t", np.float64),               # mortar tangential penalty value
        ("eps_t_mode", np.uint8),            # 0 None | 1 auto | 2 numeric
        ("cohesion", np.float64),            # (NaN ⇒ None)
        ("tau_max", np.float64),             # Tresca cap (NaN ⇒ None)
        ("aug_tol", np.float64),             # Uzawa tol (NaN ⇒ None)
        ("max_aug", np.float64),             # int|None (NaN ⇒ None, else round)
        ("ngp", np.float64),                 # int|None (NaN ⇒ None, else round)
        ("tie", np.uint8),                   # 0/1 permanent mesh-tie
        ("soft", np.float64),                # SOFSCL value (mode 2)
        ("soft_mode", np.uint8),             # 0 None/off | 1 bare True | 2 num
        ("visc", np.float64),                # viscous μ_c (NaN ⇒ None)
        ("consistent_tan", np.uint8),        # 0/1
        ("geom_tan", np.uint8),              # 0/1
        ("cell", np.float64),                # broad-phase cell scale (NaN ⇒ None)
        # Edge-edge fallback (ADR-57 E2–E7; neutral schema 2.25.0).
        ("edge_edge", np.uint8),             # 0/1 enable the fallback
        ("edge_kn", np.float64),             # edge normal penalty value
        ("edge_kn_mode", np.uint8),          # 0 None | 1 auto | 2 numeric
        ("edge_band", np.float64),           # gap activation band (NaN ⇒ None)
        ("edge_mu", np.float64),             # edge friction coeff (NaN ⇒ None)
        ("edge_kt", np.float64),             # edge tangential (NaN ⇒ None)
        ("edge_cohesion", np.float64),       # (NaN ⇒ None)
        ("edge_tau_max", np.float64),        # edge Tresca cap (NaN ⇒ None)
        ("edge_consistent_tan", np.uint8),   # 0/1
        ("edge_soft", np.float64),           # edge SOFSCL value (mode 2)
        ("edge_soft_mode", np.uint8),        # 0 None/off | 1 bare True | 2 num
        ("edge_alm", np.uint8),              # 0/1
        ("edge_aug_tol", np.float64),        # edge ALM tol (NaN ⇒ None)
        # Orientation mode (2D contact; neutral schema 2.30.0). A separate
        # column, NOT an extra `has_outward` state: has_outward decodes as
        # `int(...) == 1`, so a 2 would silently decode to None and the
        # winding declaration would VANISH. Winding therefore writes
        # has_outward=0 + outward=(NaN,NaN,NaN) as well, so a reader that
        # predates this column degrades to "no outward" — which makes the
        # fork run its own centroid vote and abort loudly, rather than run
        # a mis-oriented contact.
        ("outward_mode", np.uint8),          # 0 none | 1 vector | 2 winding
        # 2D mortar plane-model thickness h (neutral 2.31.0); NaN ⇒ None ⇒
        # the fork default 1.0. Presence-probed on read like `cell` (2.23.0).
        # APPENDED, not inserted next to `tie` where it belongs
        # semantically: `_encode_contact` writes an un-keyed POSITIONAL
        # tuple, so dtype order and tuple order are coupled by index alone
        # with nothing to catch a drift. Every prior additive column landed
        # here for the same reason — keeping the coupling monotonic means a
        # version-to-version field index only ever grows.
        ("thickness", np.float64),
        ("name", _utf8()),                   # declaration name ("" ⇒ None)
    ])


def interface_payload_dtype() -> np.dtype:
    """Payload dtype for :class:`InterfaceRecord` (neutral schema 2.29.0,
    the ``orient_t2`` column additive in 2.32.0).

    One resolved ``g.constraints.interface()`` coincident-pair zeroLength
    (ADR 0093 S6). Flat by construction — every field on the record is a
    scalar, a fixed-width vector, or the single optional nested equalDOF
    of the mixed-ndf phantom bridge (D4).

    Encoding conventions, all borrowed from the sibling dtypes rather
    than invented here:

    * ``orient`` is a fixed ``(6,)`` float64 with a ``has_orient``
      presence flag (the ``outward`` / ``has_outward`` pattern of
      :func:`contact_payload_dtype` — NaN alone is not a clean sentinel
      for a vector whose components may legitimately be 0). It holds
      the zeroLength ``-orient`` argument at BOTH master dimensions; the
      3D record's third vector rides in the appended ``orient_t2`` /
      ``has_orient_t2`` pair, which is what leaves a 2D row's bytes
      exactly where 2.29.0 put them.
    * The two declarative laws are decomposed into fixed-width kind
      strings + their scalar params, the ``cpl_*`` decomposition pattern
      of :func:`_coupling_control_fields`: ``normal_kind`` /
      ``tangential_kind`` are ``""`` when the law is ``None``, and the
      per-kind optional floats (``tau_b_n`` / ``gap`` / ``tau_b``) use
      the NaN sentinel.
    * Optional integers use ``-1`` (``phantom_node`` / ``phantom_ndf``),
      the ``cpl_host`` convention; ``phantom_coords`` is a ``(3,)``
      float64 with its own ``has_phantom_coords`` flag.
    * The nested ``equal_dof_records`` list is persisted in the ``eq_*``
      lane — the flattened-nested-record mechanism of
      :func:`surface_coupling_payload_dtype`'s ``sr_*`` lane, minus the
      CSR split-size bookkeeping because the list is 0-or-1 by
      construction (one phantom bridge per mixed-ndf pair, D4; the
      encoder refuses a longer list rather than silently truncating).

    Stored in a dedicated ``/interfaces`` group (its own group, like
    ``/contacts`` — not under ``/constraints/``, whose subset-match
    reader dispatch would mis-route it; interfaces resolve to
    ``fem.elements.interfaces``, an additive side-list).
    """
    return np.dtype([
        ("master_node", np.int64),           # INV-1 iNode (real continuum)
        ("slave_node", np.int64),            # INV-1 jNode (real slave)
        ("backing_element", np.int64),       # INV-5 ownership anchor
        ("orient", np.float64, (6,)),        # (x1,x2,x3, yp1,yp2,yp3)
        ("has_orient", np.uint8),            # 0 ⇒ orient is None
        ("a_trib", np.float64),              # ell_trib * thickness (D3)
        # NormalLaw (D1) — "" kind ⇒ normal_law is None.
        ("normal_kind", _utf8()),            # "ent" | "epp_gap" | "elastic"
        ("normal_k_per_area", np.float64),
        ("normal_tau_b_n", np.float64),      # epp_gap only (NaN ⇒ None)
        ("normal_gap", np.float64),          # epp_gap only (NaN ⇒ None)
        # TangentialLaw (D1) — "" kind ⇒ tangential_law is None.
        ("tangential_kind", _utf8()),        # "epp" | "elastic"
        ("tangential_k_per_area", np.float64),
        ("tangential_tau_b", np.float64),    # epp only (NaN ⇒ None)
        # Mixed-ndf phantom bridge (D4).
        ("phantom_node", np.int64),          # -1 ⇒ None (equal-ndf pair)
        ("phantom_coords", np.float64, (3,)),
        ("has_phantom_coords", np.uint8),    # 0 ⇒ phantom_coords is None
        ("phantom_ndf", np.int64),           # -1 ⇒ None
        # The nested equalDOF (retained=slave_node, constrained=phantom).
        ("eq_has", np.uint8),                # 0 ⇒ equal_dof_records == []
        ("eq_kind", _utf8()),
        ("eq_master_node", np.int64),
        ("eq_slave_node", np.int64),
        ("eq_dofs", _vlen(np.int64)),
        ("eq_name", _utf8()),                # "" ⇒ None
        ("name", _utf8()),                   # declaration name ("" ⇒ None)
        # The 3D surface master's SECOND in-plane tangent (neutral
        # 2.32.0, TIMs A10 S2). ``orient`` above stays exactly six floats
        # — it is the zeroLength ``-orient`` argument and a 2D row's
        # bytes are unchanged — and a 3D row carries t2 here, flagged,
        # so the record round-trips at its own width. APPENDED for the
        # ``thickness`` reason two dtypes up: the encoder writes an
        # un-keyed POSITIONAL tuple, so dtype order and tuple order are
        # coupled by index alone; every additive column lands at the end
        # and a field index only ever grows.
        ("orient_t2", np.float64, (3,)),
        ("has_orient_t2", np.uint8),         # 0 ⇒ a 2D (6-float) orient
    ])


def contact_plane_payload_dtype() -> np.dtype:
    """Payload dtype for :class:`ContactPlaneRecord` (neutral schema 2.24.0).

    One resolved fork rigid-plane contact (g.constraints.contact_plane; ADR
    0073). The slave is always a node set (``slave_nodes``, the
    ``contactSurface -slave`` set); the plane is analytical (``normal`` +
    ``point``) with a numeric normal penalty ``kn`` (no ``"auto"``). Optional
    ``visc`` uses the NaN sentinel; ``soft`` (``float | bool | None``) uses
    ``soft_mode`` (0 ⇒ None/off, 1 ⇒ bare ``-soft`` default SOFSCL, 2 ⇒
    numeric). Stored in a dedicated ``/contact_planes`` group (its own group,
    like ``/contacts`` — serial-only, resolves to ``fem.elements.contact_planes``).

    A 2D plane is Z-PADDED into the same ``(3,)`` slots rather than reshaped —
    the ``outward`` decision of :func:`contact_payload_dtype`. A 2D normal
    genuinely has nz = 0, so the layout, the value domain and the reader are
    all unchanged and this lane needs **no schema bump**: a record written
    before 2D was reachable and one written after are the same bytes.
    """
    return np.dtype([
        ("slave_nodes", _vlen(np.int64)),    # contactSurface -slave set
        ("normal", np.float64, (3,)),        # plane outward normal (2D: z-pad)
        ("point", np.float64, (3,)),         # a point on the plane (2D: z-pad)
        ("kn", np.float64),                  # normal penalty (numeric)
        ("visc", np.float64),                # viscous μ_c (NaN ⇒ None)
        ("soft", np.float64),                # SOFSCL value (mode 2)
        ("soft_mode", np.uint8),             # 0 None/off | 1 bare True | 2 num
        ("name", _utf8()),                   # declaration name ("" ⇒ None)
    ])


# ---------------------------------------------------------------------------
# Load payload dtypes
# ---------------------------------------------------------------------------


def nodal_load_payload_dtype() -> np.dtype:
    """Payload dtype for :class:`NodalLoadRecord`.

    ``force_xyz`` / ``moment_xyz`` are stored as ``(3,)`` float64
    arrays; absent components are NaN-filled.  The pattern name lives
    in the outer ``target_kind`` / ``target`` layer — every record
    set is one pattern per dataset
    (``/loads/nodal/{pattern}/``).

    The ``name`` field (added in neutral schema 2.5.0) carries the
    pre-mesh declaration name.  Old 2.4.0 files lack this field.

    The ``basis`` field (added in neutral schema 2.28.0, ADR 0091)
    carries the shape-function family a consistent reduction integrated
    against (``"lagrange"`` / ``"bernstein"``); ``""`` ⇒ ``None``
    (basis-insensitive record).  Old files lack this field and decode
    ``basis=None``.

    The ``source`` field (added in neutral schema 2.35.0, #1338)
    carries the ``kind`` of the definition the record was reduced from
    (:class:`~apeGmsh._kernel.records._kinds.NodalLoadSource`); ``""``
    ⇒ ``None`` (unknown).  Old files lack this field and decode
    ``source=None``.
    """
    return np.dtype([
        ("node_id", np.int64),
        ("force_xyz", np.float64, (3,)),
        ("moment_xyz", np.float64, (3,)),
        ("name", _utf8()),
        ("basis", _utf8()),
        ("source", _utf8()),
    ])


def element_load_payload_dtype() -> np.dtype:
    """Payload dtype for :class:`ElementLoadRecord`.

    The ``params: dict`` field is arbitrary (different keys per
    ``load_type`` — ``beamUniform`` carries wx/wy/wz,
    ``surfacePressure`` carries pressure, …).  No fixed typed
    compound captures the union, so we serialise it to a JSON string
    in ``params_json``.  Documented compromise; consumers parse the
    JSON or interpret per ``load_type``.

    The ``name`` field (added in neutral schema 2.5.0) carries the
    pre-mesh declaration name.  Old 2.4.0 files lack this field.
    """
    return np.dtype([
        ("element_id", np.int64),
        ("load_type", _utf8()),
        ("params_json", _utf8()),
        ("name", _utf8()),
    ])


def sp_payload_dtype() -> np.dtype:
    """Payload dtype for :class:`SPRecord` (single-point constraint).

    ``is_homogeneous`` is stored as int64 (0 / 1) since HDF5
    compound types don't have a native boolean.

    The ``name`` field (added in neutral schema 2.5.0) carries the
    pre-mesh declaration name.  Old 2.4.0 files lack this field.
    """
    return np.dtype([
        ("node_id", np.int64),
        ("dof", np.int64),
        ("value", np.float64),
        ("is_homogeneous", np.int64),
        ("name", _utf8()),
    ])


# ---------------------------------------------------------------------------
# Mass payload dtype
# ---------------------------------------------------------------------------


def mass_payload_dtype() -> np.dtype:
    """Payload dtype for :class:`MassRecord`.

    Always six components: ``(mx, my, mz, Ixx, Iyy, Izz)``.  The
    OpenSees bridge maps them onto each node's DOFs by ``(ndm, ndf)``
    when emitting ``mass`` commands; the broker zone stores the full
    6-vector so a
    consumer can pick whichever components it needs.

    The ``name`` field (added in neutral schema 2.5.0) carries the
    pre-mesh declaration name.  Old 2.4.0 files lack this field.
    """
    return np.dtype([
        ("node_id", np.int64),
        ("mass", np.float64, (6,)),
        ("name", _utf8()),
    ])
