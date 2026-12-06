"""
Stage 1 — Constraint Definitions (pre-mesh, geometry-level intent).

These dataclasses describe *what* the user wants tied together at the
geometry level. They carry no node tags. After meshing, the
:class:`~apeGmsh.mesh._constraint_resolver.ConstraintResolver`
converts each definition into concrete records
(see :mod:`apeGmsh.mesh.records._constraints`).

See :mod:`apeGmsh.mesh._constraint_resolver` for the resolver layer
and :mod:`apeGmsh.mesh.records` for the full constraint taxonomy
(Level 1-4) and resolved record types.
"""

from __future__ import annotations

import math
import numbers
import warnings
from dataclasses import dataclass, field

from .._coupling_control import CouplingControl


def _is_real_number(v: object) -> bool:
    """True for a real numeric scalar — including numpy float32/float64/int
    scalars (which register as ``numbers.Real``) but EXCLUDING ``bool``
    (``True``/``False`` are ``int`` subclasses and must not pass as a
    penalty/coefficient)."""
    return isinstance(v, numbers.Real) and not isinstance(v, bool)


def _check_positive(
    value: object, label: str, kind: str, *,
    allow_zero: bool = False, integer: bool = False,
) -> None:
    """Validate an optional numeric knob: ``None`` skips; otherwise it must be
    a real, FINITE number (numpy scalars OK, bool rejected), ``> 0`` (or
    ``>= 0`` when ``allow_zero``), and a whole number when ``integer``. The
    finiteness gate is load-bearing: ``nan``/``inf`` slip past every ``<``/
    ``==`` comparison and a non-finite penalty poisons the contact tangent."""
    if value is None:
        return
    if not _is_real_number(value):
        raise ValueError(
            f"{kind}: {label} must be a real number, got {value!r}")
    if not math.isfinite(float(value)):  # type: ignore[arg-type]
        raise ValueError(f"{kind}: {label} must be finite, got {value!r}")
    if integer and not float(value).is_integer():  # type: ignore[arg-type]
        raise ValueError(f"{kind}: {label} must be an integer, got {value!r}")
    if value < 0 or (not allow_zero and value == 0):  # type: ignore[operator]
        rel = ">= 0" if allow_zero else "> 0"
        raise ValueError(f"{kind}: {label} must be {rel}, got {value!r}")


def _check_auto_or_positive(
    value: object, label: str, kind: str, *, allow_zero: bool = False,
) -> None:
    """Validate a knob that may be the literal ``"auto"`` sentinel or a
    positive (or non-negative, when ``allow_zero``) real number. A non-
    ``"auto"`` string (e.g. ``"AUTO"`` / a typo) is rejected at construction
    rather than blowing up opaquely in the emitter's ``float()`` call."""
    if value is None:
        return
    if isinstance(value, str):
        if value != "auto":
            raise ValueError(
                f"{kind}: {label} must be a number or 'auto', got {value!r}")
        return
    _check_positive(value, label, kind, allow_zero=allow_zero)


def _is_auto_or_pos(value: object) -> bool:
    """True if ``value`` is the ``"auto"`` sentinel or a real number > 0 — the
    "has a base penalty" test for the SOFT modifier (``-soft`` needs a real
    ``kn``/``eps_n`` the implicit run falls back to)."""
    if value == "auto":
        return True
    return _is_real_number(value) and float(value) > 0  # type: ignore[arg-type]


def _validate_asd_embedded_options(
    rotational: bool,
    pressure: bool,
    stiffness_p: float | None,
    kind: str,
) -> None:
    """Fail-loud validation of ASDEmbeddedNodeElement-bound flags.

    Mirrors the C++ parser's mutual-exclusion check at
    ``ASDEmbeddedNodeElement.cpp:276`` and refuses combinations that
    OpenSees would either reject at parse time or silently ignore.
    """
    if rotational and pressure:
        raise ValueError(
            f"{kind}: rotational and pressure are mutually exclusive "
            f"(ASDEmbeddedNodeElement parser rejects both -rot and -p)."
        )
    if stiffness_p is not None and not pressure:
        raise ValueError(
            f"{kind}: stiffness_p (-KP) is only meaningful when "
            f"pressure=True; OpenSees ignores -KP outside the u-p path."
        )


#: Valid ``enforce=`` routes for surface-coupling ties (ADR 0068 §1).
#:   "penalty"    → ASDEmbeddedNodeElement (penalty element, default)
#:   "penalty_al" → LadrunoEmbeddedNode    (penalty + AL + bipenalty, fork)
#:   "equation"   → EQ_Constraint          (exact; Lagrange/LadrunoProjection)
_TIE_ENFORCE_MODES = ("penalty", "penalty_al", "equation")


def _validate_tie_enforce(
    enforce: str,
    *,
    rotational: bool,
    pressure: bool,
    stiffness_p: float | None,
    control: "CouplingControl | None",
    kind: str,
) -> None:
    """Validate ``enforce=`` and the route-specific knob compatibility
    (ADR 0068 §1, INV-3).

    Routes & their knobs:
      * ``"penalty"``    → ASDEmbeddedNodeElement: ``stiffness``/
        ``stiffness_p``/``rotational``/``pressure``; NO ``control``.
      * ``"penalty_al"`` → LadrunoEmbeddedNode: ``control`` (CouplingControl
        — ``-k``/``-kAlpha``/``-host``/``-enforce al``/``-bipenalty``/
        ``-absolute``); translations-only in v1 (no ``rotational``/
        ``pressure``/``stiffness_p``).
      * ``"equation"``   → EQ_Constraint: exact, handler-enforced;
        translations-only, no penalty/control knobs.
    """
    if enforce not in _TIE_ENFORCE_MODES:
        raise ValueError(
            f"{kind}: enforce must be one of {_TIE_ENFORCE_MODES}, got "
            f"{enforce!r}."
        )
    # control (CouplingControl) configures the LadrunoEmbeddedNode element —
    # only meaningful on the penalty_al route.
    if control is not None and enforce != "penalty_al":
        raise ValueError(
            f"{kind}: control= (CouplingControl) configures the "
            f"LadrunoEmbeddedNode 'penalty_al' route and is not valid with "
            f"enforce={enforce!r}. Use enforce='penalty_al', or drop control."
        )
    # equation + penalty_al are TRANSLATIONS-ONLY routes (v1): the
    # ASDEmbeddedNodeElement penalty knobs don't apply.
    if enforce in ("equation", "penalty_al"):
        bad = []
        if rotational:
            bad.append("rotational")
        if pressure:
            bad.append("pressure")
        if stiffness_p is not None:
            bad.append("stiffness_p")
        if bad:
            route = ("an exact EQ_Constraint" if enforce == "equation"
                     else "the LadrunoEmbeddedNode tie")
            raise ValueError(
                f"{kind}: {', '.join(bad)} is an ASDEmbeddedNodeElement-only "
                f"option and cannot be combined with enforce={enforce!r} "
                f"({route} ties translations only in v1). Use "
                f"enforce='penalty', or configure the penalty_al element via "
                f"control=CouplingControl(...)."
            )


@dataclass
class ConstraintDef:
    """Base class for all constraint definitions."""
    kind: str
    master_label: str          # Assembly instance label
    slave_label: str           # Assembly instance label
    name: str | None = None    # optional user name


# ── Single-point constraint (no master/slave) ────────────────────────

@dataclass
class BCDef:
    """Homogeneous single-point constraint — fix a pattern to ground.

    Deliberately **not** a :class:`ConstraintDef` subclass: a boundary
    condition is an *essential* (Dirichlet) constraint with no master
    and no slave, so the master/slave contract every other constraint
    obeys does not apply.  After meshing it resolves — via the same
    dimension-agnostic target→nodes path the load/SP family uses — to
    one homogeneous :class:`~apeGmsh.mesh.records._loads.SPRecord`
    (``value=0.0, is_homogeneous=True``) per restrained DOF per node,
    landing in ``fem.nodes.sp`` (the same channel as
    ``g.displacements.surface``), **not** ``fem.nodes.constraints``.

    Parameters
    ----------
    target : str or list[(dim, tag)]
        Pattern to fix.  Resolved label → physical group → raw tags
        (or a mesh selection), exactly like ``g.displacements.surface``.
    target_source : str
        ``"label"`` / ``"pg"`` / ``"tag"`` / ``"auto"`` — produced by
        ``LoadsComposite._coalesce_target``; selects the resolution
        path at mesh time.
    dofs : list[int]
        Restraint **mask** (``1`` = constrained, ``0`` = free), in
        DOF order ``[ux, uy, uz, rx, ry, rz]``.  Default ``[1, 1, 1]``.
        This is the OpenSees ``ops.fix`` / ``face_sp`` convention —
        *not* the index-list convention of ``equal_dof(dofs=...)``.
    name : str or None
        Friendly name shown in summaries / the viewer.
    """
    target: str | list[tuple[int, int]]
    target_source: str = "auto"
    dofs: list[int] = field(default_factory=lambda: [1, 1, 1])
    name: str | None = None
    kind: str = field(init=False, default="bc")


# ── Level 1: Node-to-Node ────────────────────────────────────────────

@dataclass
class EqualDOFDef(ConstraintDef):
    """
    Co-located nodes share selected DOFs.

    After meshing, the resolver finds node pairs within *tolerance*
    on the interface between master and slave instances, and produces
    one :class:`NodePairRecord` per pair.

    Parameters
    ----------
    dofs : list[int] or None
        DOF numbers to constrain (1-based: 1=ux, 2=uy, 3=uz,
        4=rx, 5=ry, 6=rz).  ``None`` = all DOFs.
    tolerance : float
        Spatial distance (in model units) within which two nodes
        are considered co-located.
    master_entities : list of (dim, tag), optional
        Limit the master search to specific geometric entities.
    slave_entities : list of (dim, tag), optional
        Limit the slave search to specific geometric entities.
    axis : int or None
        Periodic pairing (``g.constraints.periodic``): the coordinate
        index (0, 1, 2) the two sides are separated along. Nodes pair
        when their *other* coordinates match within *tolerance*, every
        node of both sides must pair one-to-one, and an unmatched node
        raises. ``None`` (``equal_dof``) pairs co-located nodes only.
    """
    kind: str = field(init=False, default="equal_dof")
    dofs: list[int] | None = None
    tolerance: float = 1e-6
    master_entities: list[tuple[int, int]] | None = None
    slave_entities: list[tuple[int, int]] | None = None
    axis: int | None = None


@dataclass
class EqualDOFMixedDef(ConstraintDef):
    """
    Co-located nodes share *differently-numbered* DOFs.

    The mixed analog of :class:`EqualDOFDef`: instead of tying DOF ``i``
    on the master to DOF ``i`` on the slave, each entry of
    :attr:`dof_pairs` ties an explicit ``(retained_dof, constrained_dof)``
    couple — e.g. master ``ux`` to slave ``rz``.  Resolves, like
    ``equal_dof``, to one :class:`NodePairRecord` per co-located pair
    (kind ``equal_dof_mixed``, carrying both
    :attr:`~NodePairRecord.master_dofs` and
    :attr:`~NodePairRecord.dofs`), and emits
    ``ops.equalDOF_Mixed(R, C, numDOF, RDOF1, CDOF1, ...)`` downstream.

    Parameters
    ----------
    dof_pairs : list[(int, int)]
        ``(retained_dof, constrained_dof)`` couples, 1-based
        (``1=ux, 2=uy, 3=uz, 4=rx, 5=ry, 6=rz``).  The two members of a
        couple may differ (that is the whole point of the mixed form);
        an all-equal list is just :class:`EqualDOFDef` spelled the long way.
    tolerance : float
        Spatial distance (model units) within which two nodes are
        considered co-located.  Same semantics as
        :attr:`EqualDOFDef.tolerance`.
    master_entities : list of (dim, tag), optional
        Limit the master (retained) search to specific geometric entities.
    slave_entities : list of (dim, tag), optional
        Limit the slave (constrained) search to specific geometric entities.
    """
    kind: str = field(init=False, default="equal_dof_mixed")
    dof_pairs: list[tuple[int, int]] = field(default_factory=list)
    tolerance: float = 1e-6
    master_entities: list[tuple[int, int]] | None = None
    slave_entities: list[tuple[int, int]] | None = None

    def __post_init__(self) -> None:
        if not self.dof_pairs:
            raise ValueError(
                "equal_dof_mixed: dof_pairs is required and must be "
                "non-empty — each entry a (retained_dof, constrained_dof) "
                "1-based couple."
            )
        for pair in self.dof_pairs:
            if len(pair) != 2:
                raise ValueError(
                    f"equal_dof_mixed: each dof_pairs entry must be a "
                    f"(retained_dof, constrained_dof) couple, got {pair!r}."
                )
            rdof, cdof = pair
            for label, d in (("retained", rdof), ("constrained", cdof)):
                if not isinstance(d, int) or isinstance(d, bool) or d < 1:
                    raise ValueError(
                        f"equal_dof_mixed: {label} DOF must be a 1-based "
                        f"int, got {d!r} in {pair!r}."
                    )


@dataclass
class RigidLinkDef(ConstraintDef):
    """
    Rigid bar connecting master and slave nodes.

    ``rigid_beam``  ->  full 6-DOF coupling (translations + rotations)::

        u_s = u_m + θ_m × r       (translations)
        θ_s = θ_m                  (rotations)

    ``rigid_rod``  ->  translations only, rotations independent::

        u_s = u_m + θ_m × r
        (θ_s free)

    Parameters
    ----------
    link_type : ``"beam"`` or ``"rod"``
    master_point : (x,y,z) or None
        If given, the master is the *nearest* node in the master set
        to this point.  If ``None``, the master is the node nearest
        the master set's centroid.
    slave_entities : list of (dim, tag), optional
        Geometric entities whose nodes become slaves.
    tolerance : float
        Reserved.  **Not currently enforced** for master selection
        (the nearest node is taken unconditionally); kept for API
        stability and a future proximity-gated check.
    """
    kind: str = field(init=False, default="rigid_link")
    link_type: str = "beam"
    master_point: tuple[float, float, float] | None = None
    slave_entities: list[tuple[int, int]] | None = None
    tolerance: float = 1e-6


@dataclass
class PenaltyDef(ConstraintDef):
    """
    Soft spring between co-located node pairs.

    Numerically approximates EqualDOF when K -> ∞.  Useful when
    hard constraints cause ill-conditioning.

    Parameters
    ----------
    stiffness : float
        Penalty spring stiffness (force/length units).
    dofs : list[int] or None
        DOFs to penalise.
    tolerance : float
        Node-matching tolerance.
    """
    kind: str = field(init=False, default="penalty")
    stiffness: float = 1e10
    dofs: list[int] | None = None
    tolerance: float = 1e-6
    master_entities: list[tuple[int, int]] | None = None
    slave_entities: list[tuple[int, int]] | None = None


# ── Level 2: Node-to-Group ───────────────────────────────────────────

@dataclass
class RigidDiaphragmDef(ConstraintDef):
    """
    In-plane rigid body constraint.  All slave nodes at a given
    plane follow the master node for in-plane DOFs.

    Classic use: floor slabs in multi-story buildings — all nodes
    at a floor elevation share in-plane translation + rotation
    about the out-of-plane axis.

    Parameters
    ----------
    master_point : (x, y, z) or None
        ``None`` (the default): the master label must resolve to
        exactly one node, which is both the master and the point the
        diaphragm plane passes through; any other count is refused at
        resolution.  A point: the plane passes through it.  A master
        label of one node is the master, and must lie in the plane;
        with several, the master is the master-label plane node nearest
        the point; a slave-label node is never the master.
    plane_normal : (nx, ny, nz)
        Normal to the diaphragm plane.  (0,0,1) = horizontal floor.
    constrained_dofs : list[int]
        DOFs constrained in-plane.  For a horizontal floor with
        Z as vertical: [1, 2, 6]  (ux, uy, rz).
    plane_tolerance : float
        Distance from the plane within which nodes are collected.
    """
    kind: str = field(init=False, default="rigid_diaphragm")
    master_point: tuple[float, float, float] | None = None
    plane_normal: tuple[float, float, float] = (0.0, 0.0, 1.0)
    constrained_dofs: list[int] = field(default_factory=lambda: [1, 2, 6])
    plane_tolerance: float = 1.0


@dataclass
class RigidBodyDef(ConstraintDef):
    """
    Full rigid body constraint: all 6 DOFs of every slave node
    follow the master.

    By default the body is emitted as a chain of ``rigidLink "beam"``
    constraints (master → each slave). Set ``as_element=True`` to emit the
    fork ``element LadrunoRigidBody`` instead (class tag 33015, **3D
    only**): the whole node set ``{master, *slaves}`` becomes one 6-DOF
    rigid body with a private internal centre-of-mass node and condensed
    mass — which the rigidLink chain cannot represent (no body mass, no
    CoM, no explicit-dynamics support). **Fork-only:** the element line
    emits on any build but needs the Ladruno fork to run.

    Parameters
    ----------
    master_point : (x, y, z)
        Master node location.
    slave_entities : list of (dim, tag), optional
        Geometric entities whose nodes become slaves.
    as_element : bool, default False
        Emit ``element LadrunoRigidBody`` over ``{master, *slaves}`` (3D
        only) instead of the ``rigidLink`` chain.
    mass : float or None
        Total body mass for the ``as_element`` form (``-mass``); ``None``
        condenses the mass from the slaves' own nodal mass. Ignored by the
        ``rigidLink`` form (raises if set without ``as_element``).
    omega : (wx, wy, wz) or None
        Initial body-frame angular velocity for the ``as_element`` form
        (``-omega``, an explicit-dynamics initial condition — the body
        spins from t=0). ``None`` ⇒ no initial spin. Only valid with
        ``as_element=True``.
    """
    kind: str = field(init=False, default="rigid_body")
    master_point: tuple[float, float, float] = (0.0, 0.0, 0.0)
    slave_entities: list[tuple[int, int]] | None = None
    as_element: bool = False
    mass: float | None = None
    omega: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        if self.mass is not None:
            if not self.as_element:
                raise ValueError(
                    "rigid_body: mass= only applies to the as_element=True "
                    "(LadrunoRigidBody) form; the rigidLink chain has no "
                    "body mass. Pass as_element=True, or drop mass."
                )
            if self.mass < 0:
                raise ValueError(
                    f"rigid_body: mass must be >= 0, got {self.mass!r}."
                )
        if self.omega is not None:
            if not self.as_element:
                raise ValueError(
                    "rigid_body: omega= (initial angular velocity) only "
                    "applies to the as_element=True (LadrunoRigidBody) form. "
                    "Pass as_element=True, or drop omega."
                )
            if len(self.omega) != 3:
                raise ValueError(
                    f"rigid_body: omega must be a (wx, wy, wz) triple, got "
                    f"{self.omega!r}."
                )


@dataclass
class KinematicCouplingDef(ConstraintDef):
    """
    RBE2 / kinematic coupling — a reference (master) node rigidly drives
    a set of slave nodes.

    Emitted as the Ladruno-fork ``element LadrunoKinematicCoupling``
    (class tag 33012): a penalty rigid-body driver with the correct
    moment-arm transport ``u_i = u_R + θ_R × d_i`` (so an *offset*
    reference is handled rigidly — unlike the old ``equalDOF`` expansion,
    which ignored the lever arm). **Fork-only:** the deck emits on any
    build, but running it needs the Ladruno fork; stock OpenSees fails
    loud at the element line.

    Parameters
    ----------
    master_point : (x, y, z)
        Reference (master) node location — must carry the rotational DOFs
        (ndf 6 in 3D / 3 in 2D); the fork refuses a too-small reference.
    slave_entities : list of (dim, tag), optional
        Geometric entities whose nodes become slaves (may mix 3- and
        6-DOF nodes — the element resolves the ragged layout).
    dofs : list[int] or None
        1-based dependent components to tie on each slave (``-dof``).
        ``None`` (default) ties *every DOF the slave has* (the element's
        own default), which is the right behaviour for a mixed 3/6-DOF
        slave set; pass an explicit list to restrict (e.g. ``[1, 2, 3]``
        for translations only).
    """
    kind: str = field(init=False, default="kinematic_coupling")
    master_point: tuple[float, float, float] = (0.0, 0.0, 0.0)
    slave_entities: list[tuple[int, int]] | None = None
    dofs: list[int] | None = None
    #: Explicit penalty / enforcement knobs (see :class:`CouplingControl`).
    control: CouplingControl = field(default_factory=CouplingControl)


# ── Level 3: Node-to-Surface ─────────────────────────────────────────

@dataclass
class TieDef(ConstraintDef):
    """
    Surface tie via shape function interpolation.

    Each slave node is projected onto the closest master element
    face.  Its DOFs are constrained to the master face via::

        u_slave = Σ  N_i(ξ,η) · u_master_i

    where N_i are the shape functions of the master face element
    evaluated at the projected parametric coordinates.

    This is what Abaqus ``*TIE`` does.  It preserves displacement
    continuity even with non-matching meshes.

    Parameters
    ----------
    master_entities : list of (dim, tag)
        Master surface entities.
    slave_entities : list of (dim, tag)
        Slave surface entities (nodes on these are projected).
    dofs : list[int] or None
        DOFs to tie.  None = all translational DOFs [1,2,3].
    tolerance : float
        Maximum projection distance.  Slave nodes farther than
        this from the master surface are skipped.
    """
    kind: str = field(init=False, default="tie")
    master_entities: list[tuple[int, int]] | None = None
    slave_entities: list[tuple[int, int]] | None = None
    dofs: list[int] | None = None
    tolerance: float = 1.0
    #: Penalty stiffness (penalty routes). ``"auto"`` (default since the
    #: silent-failures slice B) resolves at emit from the host material
    #: (K = α·E_host·L_char) — any fixed number is unit-blind (the old
    #: 1e18 C++-parity default stalls Newton in N/mm/MPa models).
    stiffness: "float | str" = "auto"
    stiffness_p: float | None = None
    rotational: bool = False
    pressure: bool = False
    #: Enforcement route (ADR 0068 §1): "penalty" (ASDEmbeddedNodeElement,
    #: default) | "penalty_al" (LadrunoEmbeddedNode) | "equation"
    #: (EQ_Constraint, exact — Lagrange/LadrunoProjection handler).
    enforce: str = "penalty"
    #: LadrunoEmbeddedNode penalty/AL/bipenalty knobs (ADR 0068 P4) — only
    #: with enforce="penalty_al"; reuses the RBE2/RBE3 CouplingControl.
    control: CouplingControl | None = None
    #: Weight-computation method (ADR 0086): "collocation" (default —
    #: closest-point projection, master shape functions at the projected
    #: point) | "mortar" (dual-basis integral mortar over the slave/master
    #: facet overlaps — neither side's interpolation order is imposed on
    #: the other; v1 requires enforce="equation" and a flat coincident
    #: interface, and reinterprets ``tolerance`` as the out-of-plane
    #: coincidence tolerance).
    method: str = "collocation"
    #: ADR 0086 D3 — interface-plane normal override, method="mortar"
    #: only. Normally derived from master facet winding; needed only when
    #: the winding sum cancels (the kernel raises naming this knob).
    outward: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        _check_auto_or_positive(self.stiffness, "stiffness", "TieDef")
        _validate_asd_embedded_options(
            self.rotational, self.pressure, self.stiffness_p, "TieDef",
        )
        _validate_tie_enforce(
            self.enforce, rotational=self.rotational, pressure=self.pressure,
            stiffness_p=self.stiffness_p, control=self.control, kind="TieDef",
        )
        if self.method not in ("collocation", "mortar"):
            raise ValueError(
                f"TieDef: method must be 'collocation' or 'mortar', got "
                f"{self.method!r}."
            )
        if self.method == "mortar" and self.enforce != "equation":
            raise ValueError(
                f"TieDef: method='mortar' requires enforce='equation' in "
                f"v1 (ADR 0086) — the mortar rows couple a slave node to "
                f"an arbitrary number of masters, which the penalty "
                f"element routes do not accept. Got enforce="
                f"{self.enforce!r}."
            )
        if self.outward is not None and self.method != "mortar":
            raise ValueError(
                "TieDef: outward= orients the mortar interface plane and "
                "is only valid with method='mortar' (collocation needs no "
                "normal — it projects point-to-face)."
            )


@dataclass
class DistributingCouplingDef(ConstraintDef):
    """
    RBE3 / distributing coupling — a reference (dependent) node is the
    weighted-average rigid-body fit of a set of independent nodes, and a
    load applied at the reference is distributed to the set as a
    statically-equivalent force pattern, **adding no stiffness** to the
    independents (the set stays free to deform).

    Emitted as the Ladruno-fork ``element LadrunoDistributingCoupling``
    (class tag 33011). It is the inverse-role sibling of
    :class:`KinematicCouplingDef` (RBE2): there the single node is the
    rigid *master*; here it is the flexible *dependent*. **Fork-only:**
    the deck emits on any build, but running it needs the Ladruno fork.

    Parameters
    ----------
    master_point : (x, y, z)
        Location of the reference (dependent) node R — must carry the
        rotational DOFs (ndf 6 in 3D / 3 in 2D) so a moment transmits.
    slave_entities : list of (dim, tag), optional
        Geometric entities whose nodes become the **independent** set
        (translations-only is fine — the fit injects no rotational
        stiffness into them).
    weighting : ``"uniform"`` | ``"area"``
        ``"uniform"`` ⇒ equal weights (``-w`` omitted ⇒ the fork
        element's equal-weight default). ``"area"`` ⇒ the resolver
        computes per-independent **tributary areas** over the slave
        surface faces (each face's area split equally among its nodes —
        the ``g.loads`` surface-tributary lumping model) and stores
        them on the record's ``weights`` ⇒ ``-w w1..wN`` emitted in the
        sorted independent order. ``"footprint"`` ⇒ the weights are the
        **overlap areas** of each slave face with the convex planar
        polygon ``footprint`` (each face's overlap split equally among
        its nodes); only the nodes with a positive share become
        independents, so a footprint can sit anywhere on a coarser mesh.
    footprint : tuple of polygons, optional
        The convex planar polygons (each a tuple of (x, y, z)) of
        ``weighting="footprint"``, whose shares add; ``None`` for the
        other weightings.
    """
    kind: str = field(init=False, default="distributing")
    master_point: tuple[float, float, float] = (0.0, 0.0, 0.0)
    slave_entities: list[tuple[int, int]] | None = None
    weighting: str = "uniform"
    footprint: tuple[tuple[tuple[float, float, float], ...], ...] | None = None
    #: Explicit penalty / enforcement knobs (see :class:`CouplingControl`).
    control: CouplingControl = field(default_factory=CouplingControl)


@dataclass
class EmbeddedDef(ConstraintDef):
    """
    Embedded element constraint: nodes of a lower-dimensional
    element (beam, truss) are constrained to the displacement
    field of a higher-dimensional host element (solid).

    Used for reinforcement in concrete, stiffeners in shells, etc.

    Parameters
    ----------
    host_entities : list of (dim, tag), optional
        Host volume/surface entities.  Settable via
        ``g.constraints.embedded(..., host_entities=...)``; when
        omitted the whole ``host_label`` is used.
    embedded_entities : list of (dim, tag), optional
        Embedded line/surface entities.  Settable via
        ``embedded(..., embedded_entities=...)``; when omitted the
        whole ``embedded_label`` is used.
    tolerance : float
        Maximum **dimensionless barycentric excess** allowed when
        locating an embedded node inside a host element.  ``0.0``
        (the default) means strictly inside; ``0.05`` allows ~5%
        extrapolation; ``inf`` accepts everything (the pre-Phase-2
        behaviour).  An embedded node whose excess exceeds this
        threshold raises ``ValueError`` from the resolver naming the
        offending slave node and its excess — fail-loud, since
        accepting an extrapolated node silently produces an
        ``ASDEmbeddedNodeElement`` with negative shape-function
        weights and the wrong physics.
    host_coupling : {"linear"}
        Reserved keyword that pins the coupling kinematics for this
        embed.  Only ``"linear"`` is currently accepted: the embedded
        node is coupled to **3 or 4 corner nodes** of a host tri/tet
        sub-element via linear barycentric shape functions, matching
        the kinematics of OpenSees ``ASDEmbeddedNodeElement``.

        For non-simplex / higher-order hosts (tri6, tet10, quad4,
        quad8, quad9, hex8, hex20, prism6, prism15, pyramid5,
        pyramid13) the
        ``ConstraintsComposite._collect_host_subelements`` collector
        decomposes the host into linear sub-tris / sub-tets using
        corner nodes only and ignores midside nodes.  Consequence:
        the embedded coupling does NOT see the host's native
        bilinear / trilinear / quadratic displacement field — only
        a linear projection over the corner subset that brackets
        the embedded point.

        Per-hex asymmetry: two embedded nodes inside the same hex8
        may couple to *different* 4-corner subsets depending on
        which of the 6 Kuhn sub-tets contains each one.  This is
        geometrically correct under linear coupling but can surprise
        readers of the resolved records.

        The keyword is reserved (not just documented) so that a
        future ``"trilinear"`` / ``"biquadratic"`` option can be
        added without changing the public API; pre-existing models
        will keep producing identical numerical results because
        ``"linear"`` stays the default.
    """
    kind: str = field(init=False, default="embedded")
    host_entities: list[tuple[int, int]] | None = None
    embedded_entities: list[tuple[int, int]] | None = None
    tolerance: float = 0.0
    #: Penalty stiffness. ``"auto"`` (default since the silent-failures
    #: slice B) resolves at emit from the host material — see
    #: :class:`TieDef`.
    stiffness: "float | str" = "auto"
    stiffness_p: float | None = None
    rotational: bool = False
    pressure: bool = False
    host_coupling: str = "linear"

    def __post_init__(self) -> None:
        _check_auto_or_positive(self.stiffness, "stiffness", "EmbeddedDef")
        _validate_asd_embedded_options(
            self.rotational, self.pressure, self.stiffness_p,
            "EmbeddedDef",
        )
        if self.host_coupling != "linear":
            raise ValueError(
                f"EmbeddedDef: host_coupling={self.host_coupling!r} "
                f"is reserved but not yet implemented.  Only "
                f"'linear' is currently accepted (coupling to 3 or "
                f"4 corner nodes via barycentric shape functions, "
                f"matching ASDEmbeddedNodeElement).  Future values "
                f"('trilinear' for hex hosts, 'biquadratic' for "
                f"quadratic hosts) would require a new OpenSees "
                f"element class that supports higher-order coupling."
            )


@dataclass
class ReinforceDef(ConstraintDef):
    """Embedded reinforcement: tie a pre-meshed rebar line PG into a
    non-matching solid host via the Ladruno ``LadrunoEmbeddedRebar``
    coupling element (Mode P penalty).

    The geometry-side def captured by ``g.reinforce(...)``. Unlike
    :class:`EmbeddedDef` (which Kuhn-decomposes every host to a corner
    sub-tet and ties to 3-4 corners), the reinforcement resolver inverts
    each rebar node into the **actual** host element (hex8 → 8-node
    trilinear weights, tet4 → barycentric) via the guarded inverse map
    (:mod:`apeGmsh._kernel.geometry._inverse_map`), and emits one
    ``LadrunoEmbeddedRebar`` per rebar node with an anisotropic axial
    (bond-slip or perfect) + transverse-penalty tie.

    The rebar ``corotTruss`` itself and the steel / bond materials are
    declared **separately** on the bridge; this def only references the
    ``bond`` material by name (Option B layering — the geometry composite
    never resolves OpenSees tags).

    Parameters
    ----------
    master_label
        The solid host PG (``host=``).
    slave_label
        The pre-meshed rebar **line** PG (``bars=``).
    bond
        Name of a ``LadrunoBondSlip`` material for the axial law
        (``-bond``). Mutually exclusive with ``perfect``.
    perfect
        Perfect-bond axial penalty ``kAxial`` (``-perfect``). Mutually
        exclusive with ``bond``.
    bar_diameter, bar_area
        Bar geometry for ``bondScale = π·d_b·L_trib``. Supply one;
        ``bar_area`` derives ``d_b = 2·sqrt(A/π)``. Required for ``bond``.
    kt, kt_alpha
        Transverse penalty (``-kt`` / ``-ktAlpha``); ``"auto"`` (default)
        scales it to the host stiffness.
    enforce
        ``"penalty"`` (default) or ``"al"`` (augmented Lagrangian).
    bipenalty, dtcr
        Explicit bipenalty critical-time-step control (``-bipenalty
        -dtcr``). ``bipenalty=True`` + a positive ``dtcr`` budget keeps the
        coupling stiffness from shrinking the explicit critical step below
        ``dtcr``. Penalty-enforcement only (the fork auto-disables it under
        ``enforce="al"``); the ``-wcap`` host-frequency form is deferred
        with the ``-xi`` path.
    corot
        Co-rotate the bar axis each step from the current host geometry
        (``-corot``, ADR 20 §10.5): the axial/transverse split stays
        frame-objective under large host rotation. ``False`` (default) ⇒ the
        frozen reference ``-dir``. When ``True`` the resolver computes a
        second point **B** along the bar within each rebar node's host and
        emits ``-shapeB`` (the host-element-tag-free corot path); the fork
        forms ``d̂ = normalize(Σ NshapeB·x − Σ Nshape·x)`` from current host
        node positions.
    yield_pen
        ``(eps_y, eps_su)`` of the bar steel ⇒ yield penetration on every
        tie (``-yieldPen epsY epsSu -barNodes …``): the fork reduces the bond
        by MC2010 Ω_y from the axial strain of the bar segments at the tie.
        Bond law only; ``None`` (default) ⇒ off.
    tolerance
        Acceptance threshold on the inverse-map barycentric/parametric
        excess (ADR 20 D3).
    snap
        ``False`` (default) → a rebar node outside every host raises;
        ``True`` → project it onto the nearest host + warn.
    """

    kind: str = field(init=False, default="reinforce")
    host_entities: list[tuple[int, int]] | None = None
    bars_entities: list[tuple[int, int]] | None = None
    bond: str | None = None
    perfect: float | None = None
    bar_diameter: float | None = None
    bar_area: float | None = None
    kt: float | None = None
    kt_alpha: float | None = None
    enforce: str = "penalty"
    bipenalty: bool = False
    dtcr: float | None = None
    corot: bool = False
    yield_pen: "tuple[float, float] | None" = None
    tolerance: float = 1.0e-6
    snap: bool = False

    def __post_init__(self) -> None:
        if (self.bond is None) == (self.perfect is None):
            raise ValueError(
                "ReinforceDef: supply exactly one axial law — bond (a "
                "LadrunoBondSlip material name) or perfect (a kAxial value)"
            )
        if self.yield_pen is not None:
            if self.bond is None:
                raise ValueError(
                    "ReinforceDef: yield_pen needs the bond law (-yieldPen is "
                    "valid only with -bond), not perfect."
                )
            try:
                eps_y, eps_su = (float(v) for v in self.yield_pen)
            except (TypeError, ValueError):
                raise ValueError(
                    f"ReinforceDef: yield_pen must be (eps_y, eps_su), got "
                    f"{self.yield_pen!r}"
                ) from None
            if not 0.0 < eps_y < eps_su:
                raise ValueError(
                    f"ReinforceDef: yield_pen needs 0 < eps_y < eps_su, got "
                    f"({eps_y!r}, {eps_su!r})"
                )
            self.yield_pen = (eps_y, eps_su)
        if self.enforce not in ("penalty", "al"):
            raise ValueError(
                f"ReinforceDef: enforce must be 'penalty' or 'al', got "
                f"{self.enforce!r}"
            )
        # Explicit bipenalty critical-time-step control (R3). The `-shape`
        # path supports the user-supplied `-dtcr <dt>` budget only; `-wcap`
        # reads the host frequency and needs the `-host`/`-xi` form (deferred
        # with `-xi`/`-kt auto`). bipenalty is auto-disabled under augmented
        # Lagrangian — the fork gates it on penalty enforcement.
        if self.bipenalty:
            if self.dtcr is None:
                raise ValueError(
                    "ReinforceDef: bipenalty=True needs an explicit dtcr "
                    "(the critical-time-step budget); the -wcap host-query "
                    "form is deferred with the -xi path."
                )
            if self.enforce != "penalty":
                raise ValueError(
                    "ReinforceDef: bipenalty is gated on enforce='penalty' "
                    "(the fork auto-disables it under augmented Lagrangian)."
                )
        if self.dtcr is not None:
            if not self.bipenalty:
                raise ValueError(
                    "ReinforceDef: dtcr is only valid with bipenalty=True."
                )
            if self.dtcr <= 0:
                raise ValueError(
                    f"ReinforceDef: dtcr must be > 0, got {self.dtcr!r}"
                )
        # v1 emits the `-shape` path (apeGmsh-computed weights, host-element-
        # tag-free). `-kt auto` reads the host's getInitialStiff and needs the
        # `-host`/`-xi` form — deferred with the `-xi` optimisation. A numeric
        # kt or None (→ the fork's default transverse penalty) is supported.
        if self.kt == "auto":  # type: ignore[comparison-overlap]
            raise ValueError(
                "ReinforceDef: kt='auto' needs the `-xi` host-query path "
                "(host stiffness scaling), which is deferred; pass a numeric "
                "kt or leave it None (fork default transverse penalty)."
            )
        if self.bond is not None and self.bar_diameter is None and self.bar_area is None:
            raise ValueError(
                "ReinforceDef: a bond law needs the bar geometry for "
                "bondScale = π·d_b·L_trib — supply bar_diameter or bar_area"
            )
        if self.bar_area is not None and self.bar_area <= 0:
            raise ValueError(
                f"ReinforceDef: bar_area must be > 0, got {self.bar_area!r}"
            )
        if self.bar_diameter is not None and self.bar_diameter <= 0:
            raise ValueError(
                f"ReinforceDef: bar_diameter must be > 0, got "
                f"{self.bar_diameter!r}"
            )

    @property
    def diameter(self) -> float | None:
        """Resolved bar diameter — explicit ``bar_diameter`` or derived
        from ``bar_area`` (``d = 2·sqrt(A/π)``)."""
        if self.bar_diameter is not None:
            return self.bar_diameter
        if self.bar_area is not None:
            from math import pi, sqrt
            return 2.0 * sqrt(self.bar_area / pi)
        return None


@dataclass
class EmbedDef(ConstraintDef):
    """General node-to-host embedment: tie a node set into a non-matching
    solid host via the Ladruno ``LadrunoEmbeddedNode`` coupling element
    (ELE 33006, the isotropic sibling of ``LadrunoEmbeddedRebar``).

    The geometry-side def captured by ``g.embed(...)``. Each node of the
    constrained set is inverse-mapped into the host element it falls inside
    (the same guarded inverse map as :class:`ReinforceDef`), and emits one
    ``LadrunoEmbeddedNode`` per node with an isotropic translational
    (U-only) penalty / AL tie and g0 stress-free birth.

    Unlike :class:`EmbeddedDef` (which emits the upstream
    ``ASDEmbeddedNodeElement`` with a raw 1e18 penalty), this targets the
    *conditioned* fork element (``-k`` numeric / AL / explicit-safe
    bipenalty / stress-free birth). It is a distinct, opt-in generator;
    ``g.constraints.embedded`` is left untouched.

    Parameters
    ----------
    master_label
        The solid host PG / part label (``host=``).
    slave_label
        The constrained node set PG / part label (``nodes=``).
    k
        Isotropic penalty ``Ku`` (``-k``). ``None`` → the fork default.
        ``"auto"`` is deferred (needs the ``-host``/``-xi`` host-query
        path, like ``g.reinforce``); pass a numeric value or leave ``None``.
    k_alpha
        Auto-scale multiplier (``-kAlpha``) — only meaningful with
        ``k="auto"`` (deferred); accepted for forward compatibility.
    enforce
        ``"penalty"`` (default) or ``"al"`` (augmented Lagrangian).
    explicit, dtcr
        Explicit bipenalty critical-time-step control (``-bipenalty
        -dtcr``). ``explicit=True`` + a positive ``dtcr`` keeps the tie
        stiffness from shrinking the explicit step below ``dtcr``.
        Penalty-enforcement only (auto-disabled under ``"al"``); the
        ``-wcap`` host-frequency form is deferred with the ``-xi`` path.
    staged
        ``True`` (default) → g0 stress-free birth (a node added onto an
        already-deformed host activates at zero force). ``False`` → emit
        ``-absolute`` (legacy absolute tie ``u_c = ΣN_i·u_host``).
    tolerance
        Inverse-map acceptance threshold on the parametric excess.
    snap
        ``False`` (default) → a node outside every host raises; ``True`` →
        project it onto the nearest host + warn.
    """

    kind: str = field(init=False, default="embed")
    host_entities: list[tuple[int, int]] | None = None
    nodes_entities: list[tuple[int, int]] | None = None
    k: float | None = None
    k_alpha: float | None = None
    enforce: str = "penalty"
    explicit: bool = False
    dtcr: float | None = None
    staged: bool = True
    tolerance: float = 1.0e-6
    snap: bool = False

    def __post_init__(self) -> None:
        if self.enforce not in ("penalty", "al"):
            raise ValueError(
                f"EmbedDef: enforce must be 'penalty' or 'al', got "
                f"{self.enforce!r}"
            )
        # Explicit bipenalty critical-time-step control. The `-shape` path
        # (apeGmsh-computed weights, host-element-tag-free) supports the
        # user-supplied `-dtcr <dt>` budget only; `-wcap` reads the host
        # frequency and needs the `-host`/`-xi` form (deferred with `-xi`).
        # bipenalty is auto-disabled under augmented Lagrangian.
        if self.explicit:
            if self.dtcr is None:
                raise ValueError(
                    "EmbedDef: explicit=True needs an explicit dtcr (the "
                    "critical-time-step budget); the -wcap host-query form "
                    "is deferred with the -xi path."
                )
            if self.enforce != "penalty":
                raise ValueError(
                    "EmbedDef: explicit bipenalty is gated on "
                    "enforce='penalty' (auto-disabled under augmented "
                    "Lagrangian)."
                )
        if self.dtcr is not None:
            if not self.explicit:
                raise ValueError(
                    "EmbedDef: dtcr is only valid with explicit=True."
                )
            if self.dtcr <= 0:
                raise ValueError(
                    f"EmbedDef: dtcr must be > 0, got {self.dtcr!r}"
                )
        # v1 emits the `-shape` path (host-element-tag-free). `-k auto`
        # reads the host stiffness and needs the `-host`/`-xi` form —
        # deferred with the `-xi` optimisation (same as g.reinforce's kt).
        if self.k == "auto":  # type: ignore[comparison-overlap]
            raise ValueError(
                "EmbedDef: k='auto' needs the `-xi` host-query path "
                "(host stiffness scaling), which is deferred; pass a numeric "
                "k or leave it None (fork default penalty)."
            )
        # Range validation — a non-positive penalty reaches the fork kernel
        # unchecked and silently destabilises the tie. (k="auto" is rejected
        # above; the helper accepts numpy scalars and rejects bool.)
        _check_positive(self.k, "k (penalty stiffness)", "EmbedDef")
        _check_positive(self.k_alpha, "k_alpha", "EmbedDef")


@dataclass
class ContactDef(ConstraintDef):
    """Face-to-face contact between two meshed surfaces, emitted as the fork's
    `contactSurface` + `contact` pair (node-to-segment or mortar/ALM).

    The geometry-side def captured by ``g.constraints.contact(...)``. The
    master is a faceted surface; the slave is a node set (NTS) or a faceted
    surface (mortar). apeGmsh resolves the face connectivity + (optionally) an
    outward normal from the CAD geometry, then emits `contactSurface` defs +
    the `contact` verb + `constraints('LadrunoContact')`.

    Parameters
    ----------
    master_label, slave_label
        The two surface PG / part labels in contact.
    formulation
        ``"nts"`` (node-to-segment penalty, slave = node set) or ``"mortar"``
        (segment-to-segment ALM, slave = faceted surface).
    kn, kt, mu
        NTS normal/tangential penalty + Coulomb friction. ``kn`` may be
        ``"auto"`` (sized from the solid). Mortar rejects ``kn``/``kt``.
    eps_n, eps_t
        Mortar ALM normal/tangential penalty (``"auto"`` allowed). NTS rejects.
    cohesion, tau_max
        Mortar friction-cone adhesion intercept + Tresca shear cap.
    aug_tol, max_aug, ngp
        Mortar Uzawa augmentation tolerance / max augmentations / slave-facet
        Gauss order.
    tie
        Permanent mesh-tie bond (mortar only; mutually exclusive with friction).
    thickness
        **2D mortar only** — the plane-model out-of-plane thickness ``h``
        (fork ``-thickness``, default 1.0). The mortar lane's interval
        integrals produce force **per unit thickness**, so the fork applies
        ``h`` ONCE, at its 2D injection site, to ``eps_n`` / ``eps_t`` /
        ``visc`` / the friction clamps (``cohesion`` / ``tau_max``) and the
        tie stiffness. Three conventions live here and must not be
        conflated:

        1. The **element** thickness (``ops.element.FourNodeQuad(thickness=…)``)
           is baked into the element's own stiffness; contact never re-reads
           or re-derives it.
        2. ``thickness=h`` scales the **explicit** per-unit-thickness
           penalties listed above — apeGmsh only emits ``-thickness h``; the
           scaling itself is entirely fork-side.
        3. ``eps_n="auto"`` is **NOT** h-scaled: it resolves from the owning
           element's ``getInitialStiff()``, which already absorbs the
           element's thickness, so re-scaling it by ``h`` would be an h²
           error (regression-gated fork-side). ``eps_t`` INHERITS that
           provenance when it is ``"auto"`` (or when friction defaults it
           from ``eps_n``), so the pair moves together: both h-scale under
           an explicit ``eps_n``, neither h-scales under an auto one.

        The NTS lane has no ``-thickness`` at all (``kn`` is force per unit
        length of gap, never a pressure) and the fork's parser refuses the
        flag there; a 3D mortar deck's thickness lives in its elements and
        the fork FATALs on ``-thickness`` at ``handle()``. Both are refused
        here instead — the second at resolve time, where the model dimension
        is known.
    outward
        Optional single outward direction. ``None`` (default) → emit no
        ``-outward``; the fork derives a correct PER-FACET normal from
        connectivity (the right choice for separated bodies and for curved /
        closed / solid-part masters). Pass an explicit ``(ox, oy, oz)`` ONLY
        for an initially-COINCIDENT (zero-gap) contact, where the fork's
        per-pair sign reference (slave − segment-centroid) is in-plane and
        ambiguous — there the explicit direction pins the sign (matches the
        fork's "use -outward for just-penetrated starts"). A single global
        outward is wrong on a non-flat master (it skips perpendicular facets
        and inverts opposed ones), so only set it for an effectively flat
        interface.

        **2D (``ndm=2``) models** take a 2-vector ``(ox, oy)`` — it is
        z-padded to ``(ox, oy, 0.0)`` on the record and the emitter drops the
        third component back off, because the fork REJECTS the 3-component
        form on a 2D surface. And 2D is where an explicit direction is
        usually needed at all: the fork's 2D lanes orient from an
        interface-level centroid vote that is genuinely ambiguous on a FLUSH
        interface (the masonry joint, the footing on soil) and aborts there.

        ``outward="winding"`` (2D NTS only) declares the side through the
        master chain's own winding instead of a vector — the fork's
        ``-outward winding``. Exact per segment, so it orients curved and
        closed masters that no single direction can, and no direction is
        auto-derived by apeGmsh. It needs a fork build carrying the mode;
        older builds refuse the keyword at parse.
    master_entities, slave_entities
        Restrict each side to specific Gmsh entities (default = whole label).
    soft
        Explicit-only Courant-stable SOFT penalty (``-soft``, ADR 0073).
        ``True`` ⇒ the fork default SOFSCL (0.10); a float ⇒ an explicit SOFSCL.
        Sizes the contact stiffness from the nodal mass + timestep under
        explicit dynamics so contact never throttles ``dt_cr`` (impact /
        pounding / recontact runs at the structural ``dt``); inert under
        implicit (which uses the base penalty). NTS = SOFT=1, mortar = SOFT=2.
        Requires a base penalty (``kn``/``eps_n``); mutually exclusive with
        ``tie``. A SOFSCL above the coupled-stability bound (mortar > 0.25,
        NTS > 1) warns.
    visc
        Viscous normal-stabilisation coefficient μ_c (``-visc``): a
        velocity-proportional normal damper (``p_visc = μ_c·gap_rate``) that
        bleeds chatter / snap-through energy in the pounding / rocking / uplift
        regime. ``0`` ⇒ off (inert in statics, v ≡ 0). Mutually exclusive with
        ``tie`` (a permanent bond has no contact-chatter to damp).
    consistent_tan
        Opt into the non-symmetric consistent friction tangent
        (``-consistanttan``) for true quadratic Newton on frictional contact.
        REQUIRES a non-symmetric solver (``system FullGeneral`` / ``UmfPack`` /
        ``BandGeneral``) — a symmetric solver silently drops the off-diagonal
        coupling and corrupts the solve. The default (symmetric) tangent is
        correct on any solver.
    geom_tan
        Opt the NTS segment lane into the consistent ∂n/∂u geometric normal
        tangent (``-geomtan``) for quadratic Newton on curved / large-sliding
        interfaces. Symmetric ⇒ solver-safe on any system. **NTS-only** (the
        fork refuses it on the mortar lane).
    cell
        Broad-phase cell-size scale (``-cell``): the spatial-hash bucket size as
        a fraction of the median segment diagonal (must be > 0; a huge value ⇒ 1
        bucket ⇒ brute force). A performance-tuning knob; omitted ⇒ the fork
        default. Applies to both formulations.
    edge_edge
        Enable the perpendicular **edge-edge** contact fallback (``-edgeedge``,
        fork ADR-57 E2): the ``cos_t→0`` pairs the face-mortar clip degenerates
        on get a dedicated segment-to-segment penalty. **Mortar-only** (the fork
        routes it off the mortar lane); off ⇒ byte-identical. The other
        ``edge_*`` knobs require ``edge_edge=True`` (the fork ignores ``-edge*``
        without ``-edgeedge``).
    edge_kn
        Edge-edge normal penalty (``-edgeKn auto|<val>``): ``"auto"`` ⇒ sized per
        master facet (like ``eps_n="auto"``); a value ⇒ fixed; ``None`` (default)
        ⇒ the resolved mortar penalty.
    edge_band
        Gap activation band ``d_band`` for the edge-edge fallback (``-edgeBand``);
        ``None`` ⇒ sized from the facet edge length at run time.
    edge_mu, edge_kt, edge_cohesion, edge_tau_max
        Edge-edge Coulomb/Tresca friction (``-edgeMu``/``-edgeKt``/
        ``-edgeCohesion``/``-edgeTauMax``) — the unified cone
        ``min(μN+c, τmax)``. All ``None`` ⇒ frictionless edge contact.
    edge_consistent_tan
        Opt the edge-edge friction into the non-symmetric consistent Csl tangent
        (``-edgeConsistentTan``). Like ``consistent_tan``, REQUIRES a
        non-symmetric solver (``system FullGeneral`` / ``UmfPack`` /
        ``BandGeneral``) when edge friction is active — a symmetric solver
        silently drops the off-diagonal coupling and corrupts the solve.
    edge_soft
        Explicit-only Courant-stable SOFT penalty on the edge-edge fallback
        (``-edgeSoft [SOFSCL]``, fork ADR-57 E5): ``True`` ⇒ the fork default
        SOFSCL (0.10), a float ⇒ an explicit SOFSCL. Under explicit dynamics the
        edge penalty becomes ``k_soft = SOFSCL·4·m_eff/dt²``; inert under
        implicit. A SOFSCL > 1 warns (ω·dt = 2√SOFSCL > 2).
    edge_alm
        Opt the edge-edge fallback into the one-scalar commit-cycle augmented
        Lagrangian (``-edgeAlm``, fork ADR-57 E6); off ⇒ the E2 penalty path.
        Implicit-only.
    edge_aug_tol
        Edge-edge ALM augmentation tolerance metadata (``-edgeAugTol``); the
        held-load proc passes its own tol.
    """

    kind: str = field(init=False, default="contact")
    master_entities: list[tuple[int, int]] | None = None
    slave_entities: list[tuple[int, int]] | None = None
    formulation: str = "nts"
    kn: float | str | None = None
    kt: float | None = None
    mu: float | None = None
    eps_n: float | str | None = None
    eps_t: float | str | None = None
    cohesion: float | None = None
    tau_max: float | None = None
    aug_tol: float | None = None
    max_aug: int | None = None
    ngp: int | None = None
    tie: bool = False
    #: 2D mortar plane-model thickness (fork `-thickness`); None ⇒ the fork
    #: default 1.0. Mortar-only and 2D-only — see the class docstring.
    thickness: float | None = None
    outward: tuple | None = None
    # Extension modifiers (ADR 0073). explicit-only: soft/visc; solver-coupled:
    # consistent_tan/geom_tan; broad-phase tuning: cell.
    soft: float | bool | None = None
    visc: float | None = None
    consistent_tan: bool = False
    geom_tan: bool = False
    cell: float | None = None
    # Edge-edge fallback (ADR-57 E2–E7 / ADR 0073). Mortar-only; the edge_*
    # params require edge_edge=True.
    edge_edge: bool = False
    edge_kn: float | str | None = None
    edge_band: float | None = None
    edge_mu: float | None = None
    edge_kt: float | None = None
    edge_cohesion: float | None = None
    edge_tau_max: float | None = None
    edge_consistent_tan: bool = False
    edge_soft: float | bool | None = None
    edge_alm: bool = False
    edge_aug_tol: float | None = None

    _MORTAR_ONLY = ("eps_n", "eps_t", "cohesion", "tau_max",
                    "aug_tol", "max_aug", "ngp")
    _NTS_ONLY = ("kn", "kt")

    def __post_init__(self) -> None:
        if self.formulation not in ("nts", "mortar"):
            raise ValueError(
                f"ContactDef: formulation must be 'nts' or 'mortar', got "
                f"{self.formulation!r}"
            )
        if self.formulation == "nts":
            present = [f for f in self._MORTAR_ONLY
                       if getattr(self, f) is not None]
            if present:
                raise ValueError(
                    f"ContactDef: formulation='nts' does not accept the "
                    f"mortar-only params {present}; use formulation='mortar' "
                    f"or drop them."
                )
            if self.tie:
                raise ValueError(
                    "ContactDef: tie=True requires formulation='mortar' (a "
                    "permanent mesh-tie bond is a mortar feature)."
                )
            # `-thickness` is a -mortar-only option fork-side (its parser
            # refuses it on the NTS lane by name): the NTS penalty kn is a
            # force per unit length of gap, never a pressure, and `kn="auto"`
            # already absorbs the element thickness through
            # getInitialStiff(). Refuse here rather than emit a command the
            # fork aborts.
            if self.thickness is not None:
                raise ValueError(
                    "ContactDef: thickness is a mortar-only option (the "
                    "fork's NTS penalty kn is force per unit LENGTH of gap, "
                    "never a pressure, so there is no per-unit-thickness "
                    "density to scale — the NTS lane has no -thickness at "
                    "all). Use formulation='mortar', or drop thickness and "
                    "size kn for the real out-of-plane thickness."
                )
        else:  # mortar
            present = [f for f in self._NTS_ONLY
                       if getattr(self, f) is not None]
            if present:
                raise ValueError(
                    f"ContactDef: formulation='mortar' does not accept the "
                    f"NTS-only params {present} (use eps_n/eps_t instead)."
                )
            if self.tie and (self.mu is not None or self.cohesion is not None
                             or self.tau_max is not None):
                raise ValueError(
                    "ContactDef: tie=True (mesh-tie bond) is mutually "
                    "exclusive with friction (mu/cohesion/tau_max)."
                )
        if isinstance(self.outward, str):
            # The declared-winding sentinel (fork `-outward winding`), the
            # `kn="auto"` idiom applied to orientation: no vector is passed
            # at all — the side is declared through the master chain's
            # winding, which is exact per segment and so works on curved
            # and closed masters a single direction cannot orient.
            if self.outward != "winding":
                raise ValueError(
                    f"ContactDef: outward must be a direction vector or the "
                    f"sentinel 'winding', got {self.outward!r}"
                )
            if self.formulation != "nts":
                raise ValueError(
                    f"ContactDef: outward='winding' is NTS-only — the fork "
                    f"shipped declared-winding orientation on the NTS lane "
                    f"only, and its 2D mortar lane has no chain scan to rest "
                    f"it on, so a flush mortar interface still needs an "
                    f"explicit outward=(ox, oy). Got "
                    f"formulation={self.formulation!r}."
                )
        elif self.outward is not None:
            if len(self.outward) not in (2, 3):
                raise ValueError(
                    f"ContactDef: outward must be a 2-vector (ox, oy) in a 2D "
                    f"model or a 3-vector (ox, oy, oz), got {self.outward!r}"
                )
            if not any(abs(float(x)) > 0.0 for x in self.outward):
                raise ValueError(
                    f"ContactDef: outward must be a non-zero direction, got "
                    f"all-zero {self.outward!r}"
                )
            # Z-PAD, never reshape: a 2D direction genuinely HAS oz = 0, so
            # the record, the (3,) H5 slot and compose's rotation (a z=0
            # vector rotates correctly under any in-plane rotation) all stay
            # one shape. The emitter drops the third component back off in a
            # 2D deck — the fork rejects the 3-component form on a 2D
            # surface — which is the only place the arity differs.
            vec = tuple(float(x) for x in self.outward)
            self.outward = vec if len(vec) == 3 else vec + (0.0,)
        # A mortar mesh-tie (tie=True) bonds a COINCIDENT, coplanar interface —
        # so the fork's per-pair sign reference (slave − segment-centroid) lies
        # in the surface plane and gate H2 (LadrunoContactProjection.h) silently
        # refuses every tie pair, integrating the tie to ZERO force with no
        # error. A single global outward IS correct for a flat tie interface, so
        # require it explicitly (we never auto-derive — ADR 0073).
        if self.tie and self.outward is None:
            raise ValueError(
                "ContactDef: a mortar mesh-tie (tie=True) needs an explicit "
                "outward=(ox, oy, oz) — the master surface normal toward the "
                "slave. A tie interface is coincident-flat, so without it the "
                "fork's per-pair sign reference is in-plane and gate H2 "
                "silently drops every tie pair to zero force (the tie would "
                "bond nothing)."
            )
        # Range validation — the fork parser does NOT enforce these for the
        # plain contact path; an out-of-range value reaches the C++ kernel
        # unchecked (a negative penalty silently destabilises the solve). The
        # helpers accept numpy scalars, reject bool, and validate the "auto"
        # sentinel string (a typo like "AUTO" fails here, not opaquely later).
        # kn / eps_n: zero is a documented fork sentinel (the P1b zero-force-
        # topology / inert-contact path; addContact rejects only kn<0), so
        # allow_zero. tau_max<=0 is the fork's "no Tresca cap" sentinel.
        _check_auto_or_positive(self.kn, "kn (normal penalty)", "ContactDef",
                                allow_zero=True)
        _check_positive(self.kt, "kt (tangential penalty)", "ContactDef",
                        allow_zero=True)
        _check_positive(self.mu, "mu (friction coefficient)", "ContactDef",
                        allow_zero=True)
        _check_auto_or_positive(
            self.eps_n, "eps_n (mortar normal penalty)", "ContactDef",
            allow_zero=True)
        _check_auto_or_positive(
            self.eps_t, "eps_t (mortar tangential penalty)", "ContactDef")
        _check_positive(self.cohesion, "cohesion", "ContactDef",
                        allow_zero=True)
        _check_positive(self.tau_max, "tau_max (Tresca shear cap)", "ContactDef",
                        allow_zero=True)
        _check_positive(self.aug_tol, "aug_tol", "ContactDef")
        _check_positive(self.max_aug, "max_aug", "ContactDef", integer=True)
        _check_positive(self.ngp, "ngp (Gauss order)", "ContactDef",
                        integer=True)
        # The fork refuses h <= 0 at parse ("need h > 0"); zero is NOT an
        # off-sentinel here (the default is 1.0), so no allow_zero.
        _check_positive(self.thickness, "thickness (2D mortar plane-model "
                        "thickness h)", "ContactDef")
        self._validate_extensions()

    def _validate_extensions(self) -> None:
        """Validate the ADR-0073 extension modifiers against the fork's
        ``OPS_LadrunoContact`` option loop — refuse the combinations the fork
        would itself abort on (a silently-dropped contact command), mirroring
        the bare-``kn`` / ``tie``-needs-``outward`` gates above.
        """
        # geom_tan (-geomtan) is the NTS segment lane's ∂n/∂u tangent; the fork
        # refuses it on the mortar lane (its mortar geometric tangent is a
        # separate deferral).
        if self.geom_tan and self.formulation != "nts":
            raise ValueError(
                "ContactDef: geom_tan (-geomtan) is NTS-only; the fork's "
                "mortar lane refuses it (the mortar geometric tangent is "
                "separately deferred)."
            )
        # soft (-soft SOFSCL): the explicit Courant-stable SOFT penalty.
        soft_enabled = self.soft is not None and self.soft is not False
        if soft_enabled:
            sofscl: float | None
            if isinstance(self.soft, bool):
                sofscl = None  # bare -soft → the fork default SOFSCL (0.10)
            elif _is_real_number(self.soft):
                sofscl = float(self.soft)  # type: ignore[arg-type]
                if not math.isfinite(sofscl):
                    raise ValueError(
                        f"ContactDef: soft (SOFSCL) must be finite, got "
                        f"{self.soft!r}")
                if sofscl <= 0:
                    raise ValueError(
                        f"ContactDef: soft (SOFSCL) must be > 0 (the fork "
                        f"treats SOFSCL<=0 as off — drop soft instead), got "
                        f"{self.soft!r}")
            else:
                raise ValueError(
                    f"ContactDef: soft must be True (fork default SOFSCL) or a "
                    f"positive number, got {self.soft!r}")
            # A permanent bond is not a soft contact penalty — the fork refuses
            # -soft with -tie. (tie always implies mortar here.)
            if self.tie:
                raise ValueError(
                    "ContactDef: soft is mutually exclusive with tie=True (a "
                    "permanent mesh-tie bond is not a soft contact penalty)."
                )
            # SOFT needs a base penalty: it sizes k_soft under explicit, but an
            # implicit run (and the byte-identity contract) uses the base
            # penalty — the fork ABORTS the `contact` command without one. NTS ⇒
            # kn (auto | >0); mortar ⇒ eps_n (auto | >0).
            if self.formulation == "nts":
                if not _is_auto_or_pos(self.kn):
                    raise ValueError(
                        "ContactDef: soft (NTS SOFT=1) needs a base penalty — "
                        "set kn='auto' or a positive kn. SOFT sizes k_soft "
                        "under explicit; an implicit run uses the base kn."
                    )
            elif not _is_auto_or_pos(self.eps_n):
                raise ValueError(
                    "ContactDef: soft (mortar SOFT=2) needs a base penalty — "
                    "set eps_n='auto' or a positive eps_n. SOFT sizes k_soft "
                    "under explicit; an implicit run uses the base eps_n."
                )
            # Coupled-stability warning (mirrors the fork): mortar SOFT=2 couples
            # facet-shared nodes, so its per-node Courant bound understates the
            # true central-difference limit — warn above 0.25; NTS SOFT=1 warns
            # above 1 (ω·dt = 2√SOFSCL > 2).
            if sofscl is not None:
                if self.formulation == "mortar" and sofscl > 0.25:
                    warnings.warn(
                        f"ContactDef: soft SOFSCL={sofscl} > 0.25 — mortar "
                        f"SOFT=2's per-node Courant bound is "
                        f"necessary-not-sufficient; inter-node coupling in the "
                        f"assembled segment stiffness can destabilise the "
                        f"central-difference step near SOFSCL≈0.3. Use SOFSCL "
                        f"≤ 0.25 (default 0.1) unless a finer dt margin is "
                        f"verified.",
                        UserWarning, stacklevel=3)
                elif self.formulation == "nts" and sofscl > 1.0:
                    warnings.warn(
                        f"ContactDef: soft SOFSCL={sofscl} > 1 — the contact "
                        f"mode ω·dt = 2√SOFSCL > 2 is unstable under central "
                        f"difference; use SOFSCL ≤ 1 (default 0.1).",
                        UserWarning, stacklevel=3)
        # visc (-visc μ_c): viscous normal stabilization. The fork refuses it
        # with -tie (a bond has no chatter regime). 0 is the fork's off
        # sentinel; reject only negative / non-finite.
        _check_positive(self.visc, "visc (viscous coefficient μ_c)",
                        "ContactDef", allow_zero=True)
        # The fork refuses -visc with -tie only when the coefficient is active
        # (LadrunoContact ~767: ``if (muc > 0.0 && isTie)``); visc=0 is the
        # off-sentinel and is accepted with a tie, so gate on visc>0 to avoid
        # over-rejecting.
        if self.visc is not None and float(self.visc) > 0 and self.tie:
            raise ValueError(
                "ContactDef: visc is not allowed with tie=True (a permanent "
                "bond has no contact-chatter regime to damp)."
            )
        # cell (-cell frac): broad-phase spatial-hash cell-size scale. The fork
        # wants a strictly positive fraction ("need a positive frac"); a huge
        # value degenerates to brute force. Applies to both formulations.
        _check_positive(self.cell, "cell (broad-phase cell-size scale)",
                        "ContactDef")
        self._validate_edge_edge()

    def _validate_edge_edge(self) -> None:
        """Validate the ADR-57 E2–E7 edge-edge fallback modifiers against the
        fork's ``OPS_LadrunoContact`` parser — the perpendicular segment-to-
        segment fallback for a ``-mortar`` contact.

        Two fail-loud gates the fork enforces (mirroring the geom_tan NTS-only /
        soft-needs-penalty gates above): ``-edgeedge`` requires ``-mortar``, and
        the ``-edge*`` params require ``-edgeedge`` (the fork warns-and-IGNORES
        them otherwise — apeGmsh fails loud rather than silently drop them).
        """
        # "Set" = edge_edge enabled, any numeric edge_* given, or an edge flag.
        edge_soft_on = self.edge_soft is not None and self.edge_soft is not False
        edge_numeric = (
            self.edge_kn, self.edge_band, self.edge_mu, self.edge_kt,
            self.edge_cohesion, self.edge_tau_max, self.edge_aug_tol,
        )
        any_edge_param = (
            any(v is not None for v in edge_numeric)
            or self.edge_consistent_tan or self.edge_alm or edge_soft_on
        )
        if not (self.edge_edge or any_edge_param):
            return
        # Gate 1: the whole edge-edge fallback is mortar-only (the fork routes
        # the cos_t→0 pairs off the mortar lane; -edgeedge requires -mortar).
        if self.formulation != "mortar":
            raise ValueError(
                "ContactDef: edge-edge contact (edge_edge / the edge_* params) "
                "is mortar-only — the fork routes the perpendicular edge-edge "
                "fallback off the mortar lane. Use formulation='mortar', or "
                "drop the edge_* params."
            )
        # Gate 2: the edge_* params require edge_edge=True (the fork ignores
        # -edge* without -edgeedge → silently dropped knobs; fail loud instead).
        if any_edge_param and not self.edge_edge:
            raise ValueError(
                "ContactDef: the edge_* parameters require edge_edge=True (the "
                "fork ignores -edge* without -edgeedge). Set edge_edge=True, or "
                "drop the edge_* params."
            )
        # Range validation — the fork reads these unchecked (a negative penalty
        # poisons the edge tangent). edge_kn takes the "auto" sentinel; the
        # friction analogues mirror their face-to-face siblings (allow_zero).
        _check_auto_or_positive(
            self.edge_kn, "edge_kn (edge-edge normal penalty)", "ContactDef")
        _check_positive(self.edge_band, "edge_band (gap activation band)",
                        "ContactDef")
        _check_positive(self.edge_mu, "edge_mu (edge friction coefficient)",
                        "ContactDef", allow_zero=True)
        _check_positive(self.edge_kt, "edge_kt (edge tangential penalty)",
                        "ContactDef", allow_zero=True)
        _check_positive(self.edge_cohesion, "edge_cohesion", "ContactDef",
                        allow_zero=True)
        _check_positive(self.edge_tau_max, "edge_tau_max (edge Tresca cap)",
                        "ContactDef", allow_zero=True)
        _check_positive(self.edge_aug_tol, "edge_aug_tol", "ContactDef")
        # edge_soft (-edgeSoft SOFSCL): the explicit Courant-stable SOFT penalty
        # on the edge fallback. True ⇒ bare flag (fork default 0.10); a numeric
        # SOFSCL must be finite + > 0 (the fork treats SOFSCL ≤ 0 as off). A
        # SOFSCL > 1 warns (ω·dt = 2√SOFSCL > 2), mirroring the fork.
        if edge_soft_on and not isinstance(self.edge_soft, bool):
            if not _is_real_number(self.edge_soft):
                raise ValueError(
                    f"ContactDef: edge_soft must be True (fork default SOFSCL) "
                    f"or a positive number, got {self.edge_soft!r}")
            sofscl = float(self.edge_soft)  # type: ignore[arg-type]
            if not math.isfinite(sofscl):
                raise ValueError(
                    f"ContactDef: edge_soft (SOFSCL) must be finite, got "
                    f"{self.edge_soft!r}")
            if sofscl <= 0:
                raise ValueError(
                    f"ContactDef: edge_soft (SOFSCL) must be > 0 (the fork "
                    f"treats SOFSCL<=0 as off — drop edge_soft instead), got "
                    f"{self.edge_soft!r}")
            if sofscl > 1.0:
                warnings.warn(
                    f"ContactDef: edge_soft SOFSCL={sofscl} > 1 — the edge "
                    f"mode ω·dt = 2√SOFSCL > 2 is unstable under central "
                    f"difference; use SOFSCL ≤ 1 (default 0.1).",
                    UserWarning, stacklevel=3)


@dataclass
class ContactPlaneDef(ConstraintDef):
    """Rigid analytical-plane contact (fork ``contactPlane``; ADR 0073).

    A meshed slave surface contacts a fixed, infinite **rigid plane** defined by
    an outward ``normal`` and a ``point`` on it, with a normal penalty ``kn``.
    The plane is frictionless and fixed (no master mesh) — use it for a rigid
    floor / wall / foundation where the counter-body needn't be meshed. The
    slave nodes are emitted as a ``contactSurface -slave`` set; the plane and
    penalty go on the ``contactPlane`` verb (resolved by the same
    ``LadrunoContact`` handler). Fork-only at run time.

    Parameters
    ----------
    slave_label : str
        The meshed surface PG / part label whose nodes contact the plane.
    normal : (float, float, float) | (float, float)
        The plane's outward unit normal (toward the slave / open side). **In a
        2D model** it is the 2-vector ``(nx, ny)``, Z-PADDED here to
        ``(nx, ny, 0.0)`` — see the note below.
    point : (float, float, float) | (float, float)
        Any point on the plane; ``(px, py)`` in a 2D model, z-padded likewise.
    kn : float
        Normal penalty stiffness (**required**; the fork reads it as a plain
        value — there is no ``"auto"`` sizing on ``contactPlane``).
    visc : float, optional
        Viscous normal-stabilisation coefficient μ_c (``-visc``).
    soft : float | bool, optional
        Explicit-only Courant-stable SOFT penalty (``-soft``): ``True`` ⇒ the
        fork default SOFSCL 0.10, a float ⇒ an explicit SOFSCL.
    slave_entities : list of (dim, tag), optional
        Restrict the slave to specific Gmsh entities.
    name : str, optional
        Friendly name (round-trips into the emitted deck comment).
    """

    kind: str = field(init=False, default="contact_plane")
    # A rigid plane has no master mesh; the base ``master_label`` is unused
    # (defaulted empty so it isn't a required positional).
    master_label: str = ""
    slave_label: str = ""
    slave_entities: list[tuple[int, int]] | None = None
    normal: tuple | None = None
    point: tuple | None = None
    kn: float | None = None
    visc: float | None = None
    soft: float | bool | None = None

    def __post_init__(self) -> None:
        if not self.slave_label:
            raise ValueError("ContactPlaneDef: slave_label is required.")
        # Z-PAD, never reshape — the ContactDef.outward decision applied to
        # the plane's geometry. A 2D plane's normal genuinely HAS nz = 0 and
        # its point pz = 0, so the record, the (3,) H5 slots and compose's
        # rotation (a z=0 vector rotates correctly under any in-plane
        # rotation) all stay one shape, and the emitted line stays the one
        # permanently-valid zero-padded 9-arg form. Unlike ``-outward`` there
        # is no arity to drop back off at emit.
        for nm, v in (("normal", self.normal), ("point", self.point)):
            if v is None or len(tuple(v)) not in (2, 3):
                raise ValueError(
                    f"ContactPlaneDef: {nm} must be a 3-vector (or a 2-vector "
                    f"in a 2D model), got {v!r}.")
        self.normal = tuple(float(x) for x in self.normal)
        self.point = tuple(float(x) for x in self.point)
        if len(self.normal) == 2:
            self.normal += (0.0,)
        if len(self.point) == 2:
            self.point += (0.0,)
        n = self.normal
        if sum(c * c for c in n) == 0.0:
            raise ValueError("ContactPlaneDef: normal must be non-zero.")
        if self.kn is None:
            raise ValueError(
                "ContactPlaneDef: kn (normal penalty) is required — the fork "
                "contactPlane reads it as a plain value, with no 'auto' sizing."
            )
        _check_positive(self.kn, "kn (normal penalty)", "ContactPlaneDef")
        _check_positive(self.visc, "visc (viscous coefficient μ_c)",
                        "ContactPlaneDef", allow_zero=True)
        # soft: a bare True, or a strictly-positive SOFSCL; reject <= 0.
        if not isinstance(self.soft, bool) and self.soft is not None:
            _check_positive(self.soft, "soft (SOFSCL)", "ContactPlaneDef")


@dataclass
class InterfaceDef(ConstraintDef):
    """Oriented coincident-pair zeroLength interface (ADR 0093).

    The geometry-side def captured by ``g.constraints.interface(...)``:
    one ``zeroLength`` per coincident (master, slave) node pair, with
    per-pair local axes taken from the **master face geometry** and
    per-pair tributary-scaled normal / tangential laws. The master is a
    free boundary of a meshed continuum — a dim-1 line in a 2D model, a
    dim-2 surface in a 3D one (TIMs A10 S2) — and the slave is the
    node-for-node coincident wire or skin facing it.

    Which dimension applies is the model's, not the def's, and the def
    cannot see it: the fields below that only exist in one dimension
    (``thickness``, the accepted ``slave_ndf`` values) are checked
    against the live model by ``ConstraintsComposite.interface()`` at
    declaration and by the resolver at resolve. What is validated HERE
    is only what holds in both.

    Parameters
    ----------
    master_label, slave_label
        The master curve / surface PG / part label (a free boundary of
        the continuum) and the coincident slave label. The two node sets
        must be disjoint and node-for-node coincident.
    normal, tangential
        The declarative per-area laws
        (:class:`~apeGmsh._kernel.records._constraints.NormalLaw` /
        :class:`~apeGmsh._kernel.records._constraints.TangentialLaw`,
        ADR 0093 D1). Stored on each record and translated to typed
        uniaxial materials, scaled by that pair's ``A_trib``, only at
        emit — the verb carries no OpenSees types (INV-4).
    thickness
        Out-of-plane thickness, ``> 0``: ``A_trib = ell_trib *
        thickness`` (D3). **Required on a 2D line master** — the verb
        refuses to guess it (sign-off question 2, settled
        explicit-only) — and ``None`` on a 3D surface master, which has
        a real area and no out-of-plane direction to take a depth from.
    tolerance
        Coincidence radius for the node pairing.
    slave_ndf
        Which ndf the slave will be declared with — an **explicit**
        decision, never inferred. At resolve time apeGmsh cannot know
        whether the slave wire becomes an OpenSees truss (ndf 2) or a
        beam (ndf 3), or whether a 3D skin is a solid, a u-p soil node
        or a shell: element classes are assigned at ``ops.element``
        declaration, i.e. *after* resolution. On a 2D line master:

        * ``None`` (default) / ``2`` — the slave matches the 2D
          continuum's ndf, and the zeroLength connects the two real
          nodes directly. No phantom.
        * ``3`` — a beam slave. ``ZeroLength::setDomain`` refuses
          ``dofNd1 != dofNd2``, so each pair gets a phantom bridge
          (ADR 0093 D4): a 2-dof phantom at the slave's coordinates,
          ``equalDOF(retained=beam node, constrained=phantom,
          dofs=[1,2])``, and the zeroLength running master continuum ->
          phantom. The beam's rotation DOF is never touched (the hinge
          semantics the campaign asks for).

        On a 3D surface master, ``None`` / ``3`` / ``4`` (u-p soil) /
        ``6`` (shell) — all connecting directly, with no phantom at all:
        fork #808 / ADR 96 takes a mixed 3D pair whose ends are both
        ndf >= 3, acting on DOFs 1-3 and leaving every further DOF an
        untouched passenger, so the whole reason D4 exists is gone.

        The dimensional split means the accepted set is checked where
        the model dimension is visible (``ConstraintsComposite`` and the
        resolver), not here. Validating the declaration against the ndf
        actually inferred from the emitted elements is ADR 0093 S5's job
        (emit time is the first moment that ndf exists).
    master_entities, slave_entities
        Restrict each side to specific Gmsh entities (default = the
        whole label).
    name
        Friendly name — carried onto every record, and the handle a
        future ``s.interface(name=...)`` stage claim will use (INV-6).
    """

    kind: str = field(init=False, default="interface")
    master_entities: list[tuple[int, int]] | None = None
    slave_entities: list[tuple[int, int]] | None = None
    normal: object | None = None
    tangential: object | None = None
    thickness: float | None = None
    tolerance: float = 1e-6
    slave_ndf: int | None = None

    #: Every ``slave_ndf`` any master dimension accepts — the UNION, not
    #: the per-dimension set. 2D takes ``(None, 2, 3)`` (``3`` mints the
    #: D4 phantom bridge); 3D takes ``(None, 3, 4, 6)`` (all direct).
    #: Which of the two applies needs the live model, so the def only
    #: catches values no dimension would ever take.
    _SLAVE_NDF_VALUES = (None, 2, 3, 4, 6)

    def __post_init__(self) -> None:
        # Imported here, not at module scope: defs are stage-1 data and
        # records are stage-2: keeping the dependency inside the
        # validator avoids a module-level defs -> records edge.
        from ..records._constraints import NormalLaw, TangentialLaw

        if not isinstance(self.normal, NormalLaw):
            raise ValueError(
                f"InterfaceDef: normal must be a NormalLaw (ADR 0093 D1 "
                f"— a declarative per-area law, e.g. "
                f"NormalLaw(kind='ent', k_per_area=...)), got "
                f"{self.normal!r}.")
        if not isinstance(self.tangential, TangentialLaw):
            raise ValueError(
                f"InterfaceDef: tangential must be a TangentialLaw "
                f"(ADR 0093 D1, e.g. TangentialLaw(kind='epp', "
                f"k_per_area=..., tau_b=...)), got {self.tangential!r}.")
        # ``None`` is the 3D surface master's thickness (there is none);
        # the 2D "required" half is enforced where the model dimension
        # is visible. A supplied value is still checked here.
        if self.thickness is not None:
            _check_positive(self.thickness, "thickness", "InterfaceDef")
        _check_positive(self.tolerance, "tolerance", "InterfaceDef")
        if self.slave_ndf not in self._SLAVE_NDF_VALUES:
            raise ValueError(
                f"InterfaceDef: slave_ndf must be one of "
                f"{self._SLAVE_NDF_VALUES} — the union over both master "
                f"dimensions (2D: None/2 direct, 3 = beam slave with the "
                f"ADR 0093 D4 phantom bridge; 3D: None/3/4/6, all "
                f"direct per ADR 96) — got {self.slave_ndf!r}.")


# ── Level 2b: Mixed-DOF coupling ────────────────────────────────────

@dataclass
class NodeToSurfaceDef(ConstraintDef):
    """
    6-DOF node to 3-DOF surface coupling via phantom (duplicate) nodes.

    Connects a 6-DOF master node (beam, frame, or any reference
    point) to a group of 3-DOF slave nodes on a surface (solid
    elements) through an intermediate layer of phantom nodes that
    carry full 6-DOF kinematics.

    The resolver:

    1. **Duplicates** each slave node -> creates phantom node tags
       at the same coordinates (6-DOF intermediaries).
    2. **Rigid links** master -> each phantom node (``rigid_beam``),
       propagating rotational effects through the offset arm::

           u_phantom = u_master + θ_master × r

    3. **EqualDOF** phantom -> original slave, translations only
       ``[1, 2, 3]`` (rotations discarded since the solid has none).

    This is the standard technique for mixed-dimensionality
    coupling (Abaqus ``*COUPLING, KINEMATIC`` on solids; OpenSees
    manual rigid-link + equalDOF pattern).

    Unlike other constraint definitions that take string labels,
    this one accepts **bare tags**:

    - ``master_label``: node tag (int, dim=0) — the 6-DOF node.
    - ``slave_label``: surface entity tag (int, dim=2) — the
      Gmsh surface whose nodes become the 3-DOF slaves.

    Parameters
    ----------
    dofs : list[int] or None
        Translational DOFs coupled to the solid.  Default [1, 2, 3].
    master_point : (x, y, z) or None
        **Ignored.**  The master is taken directly from the
        ``master_label`` node tag (this def uses bare tags, see
        above); there is no proximity master-detection.  Retained
        only for dataclass/API stability.
    tolerance : float
        **Ignored** for the same reason.  Retained for API
        stability.
    """
    kind: str = field(init=False, default="node_to_surface")
    master_point: tuple[float, float, float] | None = None
    dofs: list[int] | None = None
    tolerance: float = 1e-6


@dataclass
class NodeToSurfaceSpringDef(NodeToSurfaceDef):
    """
    Spring-based variant of :class:`NodeToSurfaceDef`.

    Same topology as ``NodeToSurfaceDef`` — a 6-DOF master node is
    coupled to the 3-DOF nodes of a surface through an intermediate
    layer of phantom nodes — but the master → phantom link is emitted
    downstream as a **stiff** ``elasticBeamColumn`` element instead of
    a kinematic ``rigidLink('beam', …)`` constraint.

    Why this variant exists
    -----------------------
    The standard ``NodeToSurfaceDef`` uses rigidLink + equalDOF. That
    chain works perfectly for most cases — rigid load transfer,
    prescribed translations at a master, fully-fixed masters — but
    breaks down when all three of the following are true:

    * The master has **free rotational DOFs** (fork support, free
      bending rotations at a simply-supported end).
    * A **moment** is applied directly to those free rotation DOFs.
    * The slave side is a solid element with ``ndf=3`` (tet4, hex8,
      …), so the rigid-link constraint back-propagates stiffness to
      the master rotations only through kinematic coupling — no
      element attaches directly to ``master.ry`` / ``master.rz``.

    Under those conditions the reduced stiffness matrix becomes
    ill-conditioned and OpenSees's solver fails with
    *"numeric analysis returns 1 -- UmfpackGenLinSolver::solve"*.

    The spring variant fixes it by giving the master's rotation DOFs
    **direct element stiffness**: each master → phantom link becomes
    a stiff ``elasticBeamColumn`` element whose 6-DOF stiffness matrix
    contributes terms on the master's rotation diagonal regardless of
    any constraint handler gymnastics. Conditioning stays good.

    Trade-offs
    ----------
    * **Pro** — robust for fork supports + moment loading.
    * **Pro** — element-level stiffness is directly assembled into K,
      so no penalty factor to tune.
    * **Con** — each master → phantom link is now an **element**, so
      the element count grows by ``n_slaves`` per coupling. For a
      typical face with ~30 slave nodes this is ~30 extra
      ``elasticBeamColumn`` elements per ``node_to_surface_spring``
      call. Negligible in solve time.
    * **Con** — approximate-rigid rather than truly rigid: the stiff
      beams have finite stiffness, so there is a tiny compliance in
      the coupling. Choose the section properties so they are orders
      of magnitude stiffer than the downstream elements.

    Parameters
    ----------
    Inherited from :class:`NodeToSurfaceDef`.

    See Also
    --------
    NodeToSurfaceDef : constraint-based variant.
    """
    kind: str = field(init=False, default="node_to_surface_spring")


# ── Level 4: Surface-to-Surface ──────────────────────────────────────

@dataclass
class TiedContactDef(ConstraintDef):
    """
    Full surface-to-surface tie.  Every node on the slave surface
    is tied to the master surface via shape function interpolation.

    One-directional (slave conforms to master): an earlier bidirectional
    variant was removed because projecting master nodes onto slave faces as
    well produced cyclic / over-determined MPCs the constraint handler
    cannot satisfy.

    Parameters
    ----------
    master_entities : list of (dim, tag)
    slave_entities : list of (dim, tag)
    dofs : list[int] or None
    tolerance : float
    """
    kind: str = field(init=False, default="tied_contact")
    master_entities: list[tuple[int, int]] | None = None
    slave_entities: list[tuple[int, int]] | None = None
    dofs: list[int] | None = None
    tolerance: float = 1.0
    #: Penalty stiffness. ``"auto"`` (default since the silent-failures
    #: slice B) resolves at emit from the host material — see
    #: :class:`TieDef`.
    stiffness: "float | str" = "auto"
    stiffness_p: float | None = None
    rotational: bool = False
    pressure: bool = False
    #: Enforcement route (ADR 0068 §1): "penalty" | "penalty_al" | "equation".
    enforce: str = "penalty"
    #: LadrunoEmbeddedNode knobs (penalty_al only); see :class:`CouplingControl`.
    control: CouplingControl | None = None

    def __post_init__(self) -> None:
        _check_auto_or_positive(
            self.stiffness, "stiffness", "TiedContactDef")
        _validate_asd_embedded_options(
            self.rotational, self.pressure, self.stiffness_p,
            "TiedContactDef",
        )
        _validate_tie_enforce(
            self.enforce, rotational=self.rotational, pressure=self.pressure,
            stiffness_p=self.stiffness_p, control=self.control,
            kind="TiedContactDef",
        )


__all__ = [
    "ConstraintDef",
    "BCDef",
    "EqualDOFDef",
    "EqualDOFMixedDef",
    "RigidLinkDef",
    "PenaltyDef",
    "RigidDiaphragmDef",
    "RigidBodyDef",
    "KinematicCouplingDef",
    "TieDef",
    "DistributingCouplingDef",
    "EmbeddedDef",
    "ReinforceDef",
    "EmbedDef",
    "ContactDef",
    "ContactPlaneDef",
    "InterfaceDef",
    "NodeToSurfaceDef",
    "NodeToSurfaceSpringDef",
    "TiedContactDef",
]
