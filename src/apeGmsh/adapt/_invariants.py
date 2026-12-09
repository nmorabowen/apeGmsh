"""INV-2 of ADR 0136: the driver proves the declarations re-resolved.

INV-2 is entity-level (owner ruling 2, #3211). After each iteration the driver
takes a :class:`DeclarationCensus` of the session and its broker: for every
constraint (each ``g.constraints`` kind: interfaces, ties, ``bc`` and the
rest), prescribed displacement and nodal load, the geometric entities it
resolves to, the number of records it produced, and, for a load, its total
force and moment. Each mass declaration (``g.masses``) is held the same way
as a load, its total mass and rotary inertia in place of the force and moment
(owner ruling on masses, #3211). :func:`compare` raises
:class:`InvariantBroken`, naming the declaration, when

- a declaration resolves to no geometric entity or to no record (empty);
- a declaration appears or disappears between two iterations;
- its entities differ from the previous iteration's;
- a load's or a mass's total moves from iteration 0's by more than
  ``load_rtol`` times iteration 0's gross magnitude ``sum |f_i|``. A point
  load or a point mass on a target whose node count grows with the mesh
  fails here: its total scales with the node count. The rotary inertia of a
  mass with ``derive_rotational=True`` is compared about a fixed point,
  iteration 0's centroid of that mass: ``sum (I_i + m_i r_i^2)``. Its
  per-node values are parallel-axis corrections whose raw sum shrinks with
  the element size, so only the total about a fixed point survives a
  refinement. Its bound is ``load_rtol`` times that total's magnitude at
  iteration 0 (the nodal values have no gross of their own: they move with
  the origin). On affine elements (simplices, parallelograms,
  parallelepipeds) the verdict does not depend on where the origin is, up
  to round-off, which grows with the body's distance ``d`` from the origin:
  the nodal values are corrections about the global origin, so the total
  about the centroid is a difference of terms of size ``m d^2`` and loses
  digits as ``(d / L)^2`` for a body of size ``L`` (#3245). On a box of
  hexahedra its relative error is below 1e-9 at ``d / L = 100``, 3e-7 at
  1e3, 5e-4 at 1e4 and 0.1 to 0.3 at 1e5. A body farther than about 1e3 times its
  size can then be refused at a tight ``load_rtol``, and beyond about 1e4
  times its size the error reaches the usual ``load_rtol`` and the verdict
  is not reliable. On any other element (a general quadrilateral or hexahedron, a curved
  order-2 cell) the resolver's nodal values are exact only about the
  global origin (#3245), so such a mass is refused by name
  (``unchecked-declaration``) instead of compared. A fixed ``rotational=``
  keeps the raw sum and its gross.

A pair or record count may change: refining an interface surface turns 9
pairs into 16, and that is the point of refining it. The entities are
``(dim, tag)`` sets of the gmsh model and the totals are sums, so the census
compares no coordinates and adds no point-coincidence tolerance.
``load_rtol`` bounds how far a mesh may change a total: it is a
discretisation bound (a chord on a curved loaded boundary is shorter than the
arc), not a coincidence tolerance. It is relative to the gross magnitude,
never to the net total, so a load whose net is near zero by construction (a
pressure on a closed surface) is held to its own scale.

The census covers every declaration store of a session (:data:`STORES`).
A store INV-2 cannot check (contact, ``g.embed``, ``g.reinforce``,
``g.rebar``) is refused when it holds a declaration, and so is a constraint
type the census does not know: nothing is skipped silently.

The broker merges masses per node, so the census resolves each mass
declaration on its own, through the composite's own per-def resolution, and
refuses (``mass-census``) unless those totals add up to the broker's.

Two ``build`` habits are refused before the broker exists: a
``g.mesh_selection`` set (it names mesh tags, which no rebuild re-resolves),
and a ``g.decouple_node`` def carried in from an earlier session (its ``tag``
was minted against that session's mesh).

The package's error classes live here, the lowest module of the package, so
the estimator adapters and the driver share them without an import cycle.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional, Sequence

import gmsh
import numpy as np

from apeGmsh._kernel.defs.constraints import (
    DistributingCouplingDef,
    EmbeddedDef,
    EqualDOFDef,
    EqualDOFMixedDef,
    InterfaceDef,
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
from apeGmsh._kernel.defs.masses import MassDef, SurfaceMassDef, VolumeMassDef
from apeGmsh._kernel.records._kinds import ConstraintKind, NodalLoadSource
from apeGmsh._kernel.resolvers._mass_resolver import MassResolver
from apeGmsh.core.MassesComposite import _DISPATCH as _MASS_DISPATCH
from apeGmsh.core._helpers import resolve_to_dimtags
from apeGmsh.core._resolution import resolve_target
from apeGmsh.fem._hrz import surface_code, volume_code

__all__ = [
    "AdaptError",
    "AdaptRefused",
    "Declaration",
    "DeclarationCensus",
    "InvariantBroken",
    "STORES",
    "census",
    "compare",
    "refuse_build_state",
]

#: The key of a declaration: ``(kind, pattern, name)``. ``kind`` is the
#: constraint's kind (``"interface"``, ``"tie"``, ``"bc"``, ...), the
#: displacement's, the load's, or ``"<kind>_mass"`` for a mass (a load kind
#: is also called ``"point"``); ``pattern`` is ``None`` for a constraint and
#: a mass.
DeclKey = tuple[str, Optional[str], Optional[str]]

#: Every declaration store of a session (the keys of
#: ``core/_declarations.py``'s ``_PROVENANCE_FAMILY``; a test holds the two
#: equal, and another pins each policy) -> ``(composite, policy)``.
#: ``checked``: in the census; ``counted``: the decoupled-node counts;
#: ``refused``: INV-2 cannot check it, so a declaration there is refused.
STORES: dict[str, tuple[str, str]] = {
    "constraint_defs": ("constraints", "checked"),
    "_bc_defs": ("constraints", "checked"),
    "interface_defs": ("constraints", "checked"),
    "contact_defs": ("constraints", "refused"),
    "contact_plane_defs": ("constraints", "refused"),
    "load_defs": ("loads", "checked"),
    "disp_defs": ("displacements", "checked"),
    "node_defs": ("decoupled_nodes", "counted"),
    "node_set_defs": ("decoupled_nodes", "counted"),
    "embed_defs": ("embed", "refused"),
    "reinforce_defs": ("reinforce", "refused"),
    "placements": ("rebar", "refused"),
    "_emit_members": ("rebar", "refused"),
    "mass_defs": ("masses", "checked"),
}

#: The kind of a mass declaration's key, per mass def type (a dataclass
#: field default, so the class attribute holds it).
_MASS_KINDS: frozenset[str] = frozenset(
    f"{getattr(cls, 'kind')}_mass" for cls in _MASS_DISPATCH)

#: Per constraint def type, how its resolver names the two roles:
#: ``(master explicit-entities field, slave field, lookup)``; a ``None``
#: field is one the type does not have. ``lookup`` follows the resolver
#: (``core/ConstraintsComposite.py``):
#:   ``label``: a ``g.decouple_node`` label, else a ``g.parts`` instance,
#:              else the shared label -> physical-group resolver
#:              (``_resolve_nodes`` / ``_resolve_faces``);
#:   ``pg``:    a ``g.parts`` instance, else a physical group by name
#:              (``_entities_for_label``);
#:   ``tags``:  the master is a point-entity tag, the slave a comma list of
#:              surface tags (``_resolve_node_to_surface``).
#: A def type missing here is refused (``constraint-kind``).
_ROLES: dict[type, tuple[Optional[str], Optional[str], str]] = {
    EqualDOFDef: ("master_entities", "slave_entities", "label"),
    EqualDOFMixedDef: ("master_entities", "slave_entities", "label"),
    RigidLinkDef: (None, "slave_entities", "label"),
    PenaltyDef: ("master_entities", "slave_entities", "label"),
    RigidDiaphragmDef: (None, None, "label"),
    RigidBodyDef: (None, "slave_entities", "label"),
    KinematicCouplingDef: (None, "slave_entities", "label"),
    TieDef: ("master_entities", "slave_entities", "label"),
    DistributingCouplingDef: (None, "slave_entities", "label"),
    TiedContactDef: ("master_entities", "slave_entities", "label"),
    EmbeddedDef: ("host_entities", "embedded_entities", "pg"),
    NodeToSurfaceDef: (None, None, "tags"),
    NodeToSurfaceSpringDef: (None, None, "tags"),
    InterfaceDef: ("master_entities", "slave_entities", "pg"),
}

#: A record kind whose def has another kind: ``rigid_link`` resolves to a
#: ``rigid_beam`` or a ``rigid_rod`` record. Every other kind is the def's.
_DEF_KIND_OF_RECORD = {
    ConstraintKind.RIGID_BEAM: "rigid_link",
    ConstraintKind.RIGID_ROD: "rigid_link",
}


class AdaptError(RuntimeError):
    """Base of the errors ``apeGmsh.adapt`` raises."""


class AdaptRefused(AdaptError):
    """The driver refused an argument, a ``build`` or an estimate.

    ``reason`` is one word a test or a caller can match; ``detail`` says what
    was refused and where.
    """

    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


class InvariantBroken(AdaptError):
    """INV-2: a declaration did not resolve as INV-2 requires on iteration ``k``."""

    def __init__(self, k: int, changes: Sequence[str]) -> None:
        listed = "; ".join(changes)
        super().__init__(
            f"INV-2 broken at iteration {k}: every constraint, displacement, "
            f"load and mass must resolve, on every iteration, to a non-empty "
            f"set on the same geometric entities: {listed}")
        self.k = k
        self.changes = tuple(changes)


@dataclass(frozen=True)
class Declaration:
    """One declaration as one iteration resolved it.

    - ``entities``: ``(role, dim, tag)`` for every geometric entity the
      declaration names; the role is ``master`` / ``slave`` for a
      constraint with two sides and ``target`` / ``within`` otherwise. A
      ``g.decouple_node`` side is ``(role, "decoupled", label)``, and a
      ``force_closest`` / ``moment_closest`` load also holds
      ``("xyz", x, y, z)``, its declared point;
    - ``records``: the records it produced (informative; may change
      between iterations);
    - ``force``, ``moment``: a load's summed nodal force and moment; for a
      mass, its summed translational mass ``(mx, my, mz)`` and rotary
      inertia ``(Ixx, Iyy, Izz)`` (zero for anything else);
    - ``gross``: the sums of the per-node magnitudes of those two, the
      scale ``load_rtol`` is relative to;
    - ``declared``: ``False`` for a record group of the broker that no
      declaration of the session owns;
    - ``derived``: for a mass with ``derive_rotational=True``, one row per
      record, ``(m, x, y, z, Ixx, Iyy, Izz)`` (``m`` the node's
      translational share, ``x, y, z`` its coordinates), from which
      :func:`compare` takes the rotary inertia about a fixed point;
      ``None`` for anything else.
    """

    kind: str
    pattern: Optional[str]
    name: Optional[str]
    entities: frozenset[tuple[Any, ...]]
    records: int
    force: tuple[float, float, float] = (0.0, 0.0, 0.0)
    moment: tuple[float, float, float] = (0.0, 0.0, 0.0)
    gross: tuple[float, float] = (0.0, 0.0)
    declared: bool = True
    derived: Optional[np.ndarray] = field(default=None, compare=False, repr=False)

    @property
    def is_load(self) -> bool:
        return self.kind in NodalLoadSource.ALL

    @property
    def is_mass(self) -> bool:
        return self.kind in _MASS_KINDS

    @property
    def label(self) -> str:
        """How a message names the declaration."""
        if self.is_mass:
            return f"mass {self.name!r} ({self.kind.removesuffix('_mass')})"
        if self.is_load:
            return f"load {self.name!r} ({self.kind}, pattern {self.pattern!r})"
        if self.pattern is not None:
            return f"{self.kind} {self.name!r} (pattern {self.pattern!r})"
        return f"{self.kind} {self.name!r}"


@dataclass(frozen=True)
class DeclarationCensus:
    """What INV-2 compares between two iterations.

    - ``declarations``: ``(kind, pattern, name) -> Declaration`` for every
      constraint (``g.constraints``: ``constraint_defs``, ``bc``,
      ``interface_defs``), prescribed displacement (``g.displacements``),
      nodal load (``g.loads``) and mass (``g.masses``), and for any record
      group of the broker
      that no declaration owns (it holds no entity, so it fails as empty);
    - ``decoupled``: ``(source, label) -> count`` of the session's
      ``g.decouple_node`` (source ``""``) and ``g.decouple_node_set``
      declarations.
    """

    declarations: Mapping[DeclKey, Declaration]
    decoupled: Mapping[tuple[str, Optional[str]], int]


def refuse_build_state(g: Any, k: int, seen_decoupled: Sequence[Any]) -> None:
    """Refuse what ``build`` may not leave on session ``k`` (INV-2).

    ``seen_decoupled`` holds the decoupled-node defs of every earlier
    session; a def among them, or one whose ``tag`` is already set before
    this session's broker exists, was carried across iterations.
    """
    if len(g.mesh_selection):
        raise AdaptRefused(
            "mesh-selection",
            f"iteration {k}: build(g) created {len(g.mesh_selection)} "
            f"g.mesh_selection set(s). A mesh selection names mesh tags, "
            f"which a rebuild does not re-resolve; select by label or "
            f"physical group instead")
    for defn in g.decoupled_nodes.node_defs:
        carried = any(defn is old for old in seen_decoupled)
        if carried or defn.tag is not None:
            raise AdaptRefused(
                "carried-decoupled",
                f"iteration {k}: the g.decouple_node def labelled "
                f"{defn.label!r} already holds tag {defn.tag} from an earlier "
                f"session. Declare it again in build(g) on every iteration")


# -- entity resolution --------------------------------------------------------

def _tagged(role: str, dimtags: Iterable[Sequence[Any]]) -> set[tuple[Any, ...]]:
    return {(role,) + tuple(int(v) for v in dt) for dt in dimtags}


def _part_entities(g: Any, label: Any) -> Optional[list[tuple[int, int]]]:
    inst = g.parts.instances.get(label) if isinstance(label, str) else None
    if inst is None:
        return None
    return [(int(dim), int(tag)) for dim, tags in inst.entities.items() for tag in tags]


def _physical_group_entities(name: str) -> list[tuple[int, int]]:
    """Entities of the user physical groups called ``name`` (any dimension)."""
    found: list[tuple[int, int]] = []
    for dim, pg in gmsh.model.getPhysicalGroups():
        if gmsh.model.getPhysicalName(dim, pg) == name:
            found += [(int(dim), int(t))
                      for t in gmsh.model.getEntitiesForPhysicalGroup(dim, pg)]
    return found


def _role_entities(g: Any, defn: Any, role: str, explicit_field: Optional[str],
                   lookup: str) -> set[tuple[Any, ...]]:
    if explicit_field is not None:
        explicit = getattr(defn, explicit_field)
        if explicit:
            return _tagged(role, explicit)
    label = defn.master_label if role == "master" else defn.slave_label
    if lookup == "tags":
        if role == "master":
            return {(role, 0, int(label))}
        return {(role, 2, int(t)) for t in str(label).split(",") if t}
    if lookup == "label" and label in {d.label for d in g.decoupled_nodes.node_defs}:
        return {(role, "decoupled", label)}
    part = _part_entities(g, label)
    if part is not None:
        return _tagged(role, part)
    if lookup == "pg":
        return _tagged(role, _physical_group_entities(label))
    return _tagged(role, resolve_to_dimtags(label, default_dim=2, session=g))


def _constraint_entities(g: Any, defn: Any) -> frozenset[tuple[Any, ...]]:
    master_field, slave_field, lookup = _ROLES[type(defn)]
    return frozenset(_role_entities(g, defn, "master", master_field, lookup)
                     | _role_entities(g, defn, "slave", slave_field, lookup))


def _target_entities(g: Any, defn: Any) -> frozenset[tuple[Any, ...]]:
    """A load's, a displacement's, a ``bc``'s or a mass's entities (the
    shared target resolver)."""
    def resolve(target: Any, source: str) -> list:
        return resolve_target(g, target, source, not_found_prefix="Target", noun="load")

    if isinstance(defn, MassDef):
        return frozenset(_tagged("target", resolve(defn.target, defn.target_source)))
    if defn.kind == NodalLoadSource.POINT_CLOSEST:
        out = {("xyz",) + tuple(float(c) for c in defn.xyz_request)}
        if defn.within is not None:
            out |= _tagged("within", resolve(defn.within, defn.within_source))
        return frozenset(out)
    return frozenset(_tagged("target", resolve(defn.target, defn.target_source)))


# -- census --------------------------------------------------------------------

def _declare(found: dict[DeclKey, Any], key: DeclKey, defn: Any, what: str) -> None:
    if key in found:
        raise AdaptRefused(
            "ambiguous-declaration",
            f"two {what} declarations share kind {key[0]!r}, pattern {key[1]!r} "
            f"and name {key[2]!r}, so INV-2 cannot tell their records apart. "
            f"Give each its own name=")
    found[key] = defn


def _refuse_unchecked(g: Any) -> None:
    """A declaration in a store INV-2 cannot check is refused, never skipped."""
    for store, (composite, policy) in STORES.items():
        if policy != "refused":
            continue
        held = getattr(getattr(g, composite), store)
        if len(held):
            kinds = sorted({type(d).__name__ for d in held})
            raise AdaptRefused(
                "unchecked-declaration",
                f"g.{composite} holds {len(held)} declaration(s) "
                f"({', '.join(kinds)}) that INV-2 cannot prove re-resolved on "
                f"a new mesh, so the driver refuses them rather than skip them")


#: Relative round-off allowed between the census's per-declaration mass
#: totals and the broker's per-node sum: the same terms, added in another
#: order.
_MASS_SUM_RTOL = 1e-9

#: How far, relative to an element's extent, a node may sit from the affine
#: image of its reference position and the element still count as affine
#: (round-off of the mesher's coordinates, not a modelling tolerance).
_AFFINE_RTOL = 1e-9


class _CensusResolver(MassResolver):
    """:class:`MassResolver` that also keeps the cells its consistent
    surface and volume resolutions integrated, every call's, since the
    census last reset ``cells`` to ``None``: ``cells`` is a list of
    ``(gmsh code, node ids)``, the code the resolver infers from the node
    count (``None`` for a count it has no element for). ``cells`` stays
    ``None`` when the composite resolved a def without either method."""

    cells: Optional[list[tuple[Optional[int], Sequence[int]]]] = None

    def _keep(self, code: Any, conns: Any) -> None:
        if self.cells is None:
            self.cells = []
        self.cells.extend((code(len(c)), c) for c in conns)

    def resolve_surface_consistent(self, defn: Any, faces: Any) -> Any:
        self._keep(surface_code, faces)
        return super().resolve_surface_consistent(defn, faces)

    def resolve_volume_consistent(self, defn: Any, elements: Any) -> Any:
        self._keep(volume_code, elements)
        return super().resolve_volume_consistent(defn, elements)


def _non_affine(cells: Sequence[tuple[Optional[int], Sequence[int]]],
                resolver: MassResolver) -> Counter[str]:
    """The cells whose geometric map is not affine, counted per element name.

    A cell is affine when every node is the affine image of its reference
    position (gmsh's ``localNodeCoord``): the least-squares affine fit of
    the nodes leaves no residual beyond :data:`_AFFINE_RTOL` of the cell's
    extent. Every simplex is; a quadrilateral or hexahedron only as a
    parallelogram or parallelepiped; an order-2 cell only with straight
    edges and centred mid-nodes. A cell of a node count the resolver has no
    element for is counted too.
    """
    groups: dict[Optional[int], list[Sequence[int]]] = {}
    for code, conn in cells:
        groups.setdefault(code, []).append(conn)
    bad: Counter[str] = Counter()
    for code, conns in groups.items():
        if code is None:
            bad["element of no known type"] += len(conns)
            continue
        name, dim, _, n, ref, _ = gmsh.model.mesh.getElementProperties(code)
        basis = np.column_stack((np.ones(n), np.reshape(ref, (n, dim))))
        xyz = np.array([[resolver.coords_of(int(t)) for t in conn] for conn in conns],
                       dtype=np.float64).reshape(-1, n, 3)
        xyz -= xyz.mean(axis=1, keepdims=True)
        fit = np.einsum("nk,kj,ejd->end", basis, np.linalg.pinv(basis), xyz)
        resid = np.abs(xyz - fit).max(axis=(1, 2))
        extent = np.ptp(xyz, axis=1).max(axis=1)
        if (count := int(np.count_nonzero(resid > _AFFINE_RTOL * extent))):
            bad[name] += count
    return bad


def _refuse_non_affine(mdef: Any, cells: Any, resolver: MassResolver) -> None:
    """Refuse a ``derive_rotational=True`` mass on a non-affine element.

    The resolver's derived nodal inertia is a parallel-axis correction
    about the global origin. Taken about another point it is exact only
    when the lumped first moment ``sum M_I r_I`` equals the element's
    ``rho * integral(r)``, which holds for affine cells (simplices,
    parallelograms, parallelepipeds) and not for a general quadrilateral,
    hexahedron or curved order-2 cell. There :func:`compare`'s total about
    iteration 0's centroid would depend on where the origin is, so the
    census refuses the mass by name until the resolver is fixed (#3245).
    """
    if cells is None:
        raise AdaptRefused(
            "unchecked-declaration",
            f"mass {mdef.name!r} ({mdef.kind}) derives its rotary inertia "
            f"(derive_rotational=True), but the census did not see the "
            f"elements it was integrated on, so INV-2 cannot prove its "
            f"inertia independent of the origin; the driver refuses it")
    bad = _non_affine(cells, resolver)
    if bad:
        kinds = ", ".join(f"{count} {name}" for name, count in sorted(bad.items()))
        raise AdaptRefused(
            "unchecked-declaration",
            f"mass {mdef.name!r} ({mdef.kind}) derives its rotary inertia "
            f"(derive_rotational=True) on elements that are not affine "
            f"({kinds} of {len(cells)}): there the resolver's derived inertia "
            f"is exact only about the global origin (#3245), so INV-2 cannot "
            f"hold it independent of the origin. Mesh it with simplices or "
            f"parallelograms / parallelepipeds, or give a fixed rotational=")


def _mass_terms(g: Any, fem: Any
                ) -> dict[DeclKey, tuple[int, list[float], Optional[np.ndarray]]]:
    """Each mass declaration's records and totals,
    ``key -> (records, sums, derived)``.

    The broker sums the masses of every declaration per node, so a record
    no longer names its declaration. The census resolves each declaration
    on its own through the composite's dispatch (``core/MassesComposite``),
    the code ``MassesComposite.resolve`` runs for it, on the broker's node
    pool. ``sums`` is ``(mx, my, mz, Ixx, Iyy, Izz, sum |m|, sum |I|)``;
    ``derived`` is :attr:`Declaration.derived` (``None`` unless the def
    derives its rotary inertia).
    The per-declaration totals must add up to the broker's (refused as
    ``mass-census`` otherwise), so the split cannot drift from the broker.
    """
    out: dict[DeclKey, tuple[int, list[float], Optional[np.ndarray]]] = {}
    mdefs = list(g.masses.mass_defs)
    if mdefs:
        ids = np.asarray(fem.nodes.ids, dtype=np.int64)
        coords = np.asarray(fem.nodes.coords, dtype=np.float64)
        resolver = _CensusResolver(ids, coords)
        node_map = g.parts.build_node_map(ids, coords) if g.parts.instances else None
        all_nodes = {int(t) for t in ids}
    for mdef in mdefs:
        method = _MASS_DISPATCH.get(type(mdef), {}).get(mdef.reduction)
        if method is None:
            raise AdaptRefused(
                "mass-kind",
                f"mass {mdef.name!r} is a {type(mdef).__name__} with reduction "
                f"{mdef.reduction!r}, which the INV-2 census does not know how "
                f"to resolve; the driver refuses it rather than skip it")
        key: DeclKey = (f"{mdef.kind}_mass", None, mdef.name)
        if key in out:
            raise AdaptRefused(
                "ambiguous-declaration",
                f"two mass declarations share kind {mdef.kind!r} and name "
                f"{mdef.name!r}, so INV-2 cannot tell their totals apart. "
                f"Give each its own name=")
        cols: list[list[float]] = [[] for _ in range(8)]
        resolver.cells = None
        recs = getattr(g.masses, method)(resolver, mdef, node_map, all_nodes)
        for rec in recs:
            m = [float(v) for v in rec.mass]
            for i, v in enumerate(m + [math.hypot(*m[:3]), math.hypot(*m[3:])]):
                cols[i].append(v)
        derived: Optional[np.ndarray] = None
        if isinstance(mdef, (SurfaceMassDef, VolumeMassDef)) and mdef.derive_rotational:
            _refuse_non_affine(mdef, resolver.cells, resolver)
            # The resolver's parallel-axis term uses the node's scalar share,
            # which every translational DOF the def keeps carries.
            derived = np.array(
                [[max(rec.mass[:3]), *resolver.coords_of(rec.node_id), *rec.mass[3:]]
                 for rec in recs], dtype=np.float64).reshape(-1, 7)
            derived.setflags(write=False)
        out[key] = (len(recs), [math.fsum(c) for c in cols], derived)

    broker = np.zeros(6)
    gross = 0.0
    for rec in fem.nodes.masses:
        vec = np.asarray(rec.mass, dtype=float)
        broker += vec
        gross += float(np.abs(vec).sum())
    split = [math.fsum(s[i] for _, s, _ in out.values()) for i in range(6)]
    if not np.allclose(split, broker, rtol=0.0, atol=_MASS_SUM_RTOL * gross):
        raise AdaptRefused(
            "mass-census",
            f"the mass declarations resolved one by one total {tuple(split)}, "
            f"but the broker's nodal masses total {tuple(broker.tolist())}: the "
            f"census cannot attribute the broker's masses to their declarations")
    return out


def census(g: Any, fem: Any) -> DeclarationCensus:
    """Take the INV-2 census of session ``g`` and its broker ``fem``."""
    _refuse_unchecked(g)
    if len(fem.elements.loads):
        kinds = sorted({str(r.load_type) for r in fem.elements.loads})
        raise AdaptRefused(
            "element-load",
            f"{len(fem.elements.loads)} element-form load record(s) "
            f"({', '.join(kinds)}): INV-2 sums nodal loads only and cannot "
            f"prove an element-form load re-resolved. Declare it with "
            f"target_form='nodal'")

    defs: dict[DeclKey, Any] = {}
    for cdef in [*g.constraints.interface_defs, *g.constraints.constraint_defs]:
        if type(cdef) not in _ROLES:
            raise AdaptRefused(
                "constraint-kind",
                f"constraint {cdef.name!r} is a {type(cdef).__name__} "
                f"({cdef.kind!r}), which the INV-2 census does not know how to "
                f"resolve; the driver refuses it rather than skip it")
        _declare(defs, (cdef.kind, None, cdef.name), cdef, "constraint")
    bcs: dict[Optional[str], DeclKey] = {}
    for bdef in g.constraints._bc_defs:
        key: DeclKey = (bdef.kind, None, bdef.name)
        _declare(defs, key, bdef, "constraint")
        bcs[bdef.name] = key
    sps: dict[tuple[Optional[str], Optional[str]], DeclKey] = {}
    for ddef in g.displacements.disp_defs:
        key = (ddef.kind, ddef.pattern, ddef.name)
        if ddef.name in bcs:
            raise AdaptRefused(
                "ambiguous-declaration",
                f"a g.constraints.bc and a g.displacements declaration share "
                f"the name {ddef.name!r}, so INV-2 cannot tell their records "
                f"apart. Give each its own name=")
        _declare(defs, key, ddef, "displacement")
        sps[(ddef.pattern, ddef.name)] = key
    for ldef in g.loads.load_defs:
        if ldef.kind not in NodalLoadSource.ALL:
            raise AdaptRefused(
                "load-kind",
                f"load {ldef.name!r} is a {ldef.kind!r} declaration, not one of "
                f"{sorted(NodalLoadSource.ALL)}: INV-2 cannot check it")
        _declare(defs, (ldef.kind, ldef.pattern, ldef.name), ldef, "load")
    masses = _mass_terms(g, fem)
    for mdef in g.masses.mass_defs:
        defs[(f"{mdef.kind}_mass", None, mdef.name)] = mdef

    counts: Counter[DeclKey] = Counter()
    for irec in fem.elements.interfaces:
        counts[(ConstraintKind.INTERFACE, None, irec.name)] += 1
    for crec in [*fem.nodes.constraints, *fem.elements.constraints]:
        counts[(_DEF_KIND_OF_RECORD.get(crec.kind, crec.kind), None, crec.name)] += 1
    for sp in fem.nodes.sp:
        owner = sps.get((sp.pattern, sp.name)) or bcs.get(sp.name)
        counts[owner if owner is not None else (sp.kind, sp.pattern, sp.name)] += 1
    terms: dict[DeclKey, list[list[float]]] = {}
    for rec in fem.nodes.loads:
        if rec.source not in NodalLoadSource.ALL:
            raise AdaptRefused(
                "load-source",
                f"nodal load {rec.name!r} on node {rec.node_id} has source "
                f"{rec.source!r}, not one of {sorted(NodalLoadSource.ALL)}")
        key = (rec.source, rec.pattern, rec.name)
        counts[key] += 1
        f = tuple(float(v) for v in (rec.force_xyz or (0.0, 0.0, 0.0)))
        m = tuple(float(v) for v in (rec.moment_xyz or (0.0, 0.0, 0.0)))
        cols = terms.setdefault(key, [[] for _ in range(8)])
        for i, v in enumerate(f + m + (math.hypot(*f), math.hypot(*m))):
            cols[i].append(v)

    for key, (records, _, _) in masses.items():
        counts[key] += records

    declarations: dict[DeclKey, Declaration] = {}
    for key in set(defs) | set(counts):
        defn = defs.get(key)
        if defn is None:
            entities: frozenset[tuple[Any, ...]] = frozenset()
        elif type(defn) in _ROLES:
            entities = _constraint_entities(g, defn)
        else:
            entities = _target_entities(g, defn)
        if key in masses:
            s = masses[key][1]
        elif key in terms:
            s = [math.fsum(c) for c in terms[key]]
        else:
            s = [0.0] * 8
        declarations[key] = Declaration(
            kind=key[0], pattern=key[1], name=key[2], entities=entities,
            records=counts.get(key, 0), force=(s[0], s[1], s[2]),
            moment=(s[3], s[4], s[5]), gross=(s[6], s[7]), declared=defn is not None,
            derived=masses[key][2] if key in masses else None)

    decoupled: Counter[tuple[str, Optional[str]]] = Counter()
    for ndef in g.decoupled_nodes.node_defs:
        decoupled[("", ndef.label)] += 1
    for sdef in g.decoupled_nodes.node_set_defs:
        decoupled[(sdef.source, sdef.label)] += 1

    return DeclarationCensus(declarations=declarations, decoupled=dict(decoupled))


# -- comparison ----------------------------------------------------------------

def _entity_list(ents: Iterable[tuple[Any, ...]]) -> str:
    return ", ".join(str(e) for e in sorted(ents, key=repr)) or "none"


def _total_moved(what: str, a: tuple[float, ...], b: tuple[float, ...],
                 gross: float, load_rtol: float, at: int,
                 scale: str = "the gross") -> Optional[str]:
    """``None`` when total ``b`` is within ``load_rtol * gross`` of ``a``.

    ``gross`` is the reference iteration's ``sum |f_i|``, never the net
    total: a pressure on a closed surface nets about zero, and a bound on
    the net would refuse every mesh change of it. ``scale`` names it in the
    message.
    """
    delta = math.dist(a, b)
    if delta <= load_rtol * gross:
        return None
    rel = delta / gross if gross else math.inf
    return (f"total {what} {a} at iteration {at}, now {b} (change {rel:.3g} "
            f"of {scale} {gross:.6g} > load_rtol {load_rtol:g})")


def _centroid(rows: np.ndarray) -> np.ndarray:
    """The mass-weighted centroid of ``rows`` (:attr:`Declaration.derived`);
    the plain mean of the nodes when the total mass is not positive (zero,
    where any fixed point gives the same total, or negative); both move with
    the body."""
    if not len(rows):
        return np.zeros(3)
    m = rows[:, 0]
    total = math.fsum(m)
    if total > 0.0:
        return np.array([math.fsum(m * rows[:, i]) / total for i in (1, 2, 3)])
    return rows[:, 1:4].mean(axis=0)


def _inertia_about(rows: np.ndarray, point: np.ndarray) -> tuple[float, float, float]:
    """``sum (I_i + m_i r_i^2)`` about ``point``, per axis (``r_i`` the
    distance of node ``i`` from the axis through ``point``)."""
    d = rows[:, 1:4] - point
    sq = d * d
    about = rows[:, 4:7] + rows[:, :1] * np.column_stack(
        (sq[:, 1] + sq[:, 2], sq[:, 0] + sq[:, 2], sq[:, 0] + sq[:, 1]))
    return (math.fsum(about[:, 0]), math.fsum(about[:, 1]), math.fsum(about[:, 2]))


def _rotary_moved(first: Declaration, now: Declaration, load_rtol: float,
                  at: int) -> Optional[str]:
    """A mass's rotary inertia check: the raw nodal sum for a fixed
    ``rotational=``; the total about iteration ``at``'s centroid for a
    ``derive_rotational=True`` mass.

    A derived nodal value is a parallel-axis correction, not an inertia,
    and it depends on where the origin is, so no per-node gross is fit to
    scale the bound. The total about the centroid is the body's
    ``rho * integral(r^2)`` per axis: non-negative, with no cancelling
    terms, so its magnitude at iteration ``at`` is the scale, and the total,
    the centroid and the scale all move with the body, never with the
    origin. That holds on affine elements only, the ones the census lets
    through (:func:`_refuse_non_affine`).
    """
    if first.derived is None and now.derived is None:
        return _total_moved("rotary inertia", first.moment, now.moment,
                            first.gross[1], load_rtol, at)
    if first.derived is None or now.derived is None:
        how = ("derived (derive_rotational=True)", "not derived")
        was, is_ = how if first.derived is not None else how[::-1]
        return f"rotary inertia {was} at iteration {at}, {is_} now"
    point = _centroid(first.derived)
    a = _inertia_about(first.derived, point)
    b = _inertia_about(now.derived, point)
    where = ", ".join(f"{float(c):.6g}" for c in point)
    return _total_moved(f"rotary inertia about iteration {at}'s centroid ({where})",
                        a, b, math.hypot(*a), load_rtol, at, scale="its magnitude")


def compare(prev: Optional[DeclarationCensus], cur: DeclarationCensus, k: int, *,
            load_rtol: float, base: Optional[DeclarationCensus] = None) -> None:
    """Raise :class:`InvariantBroken` when ``cur`` breaks INV-2.

    ``prev`` is iteration ``k - 1``'s census (``None`` at ``k = 0``, where
    only emptiness is checked). Entities are compared with ``prev``; load
    totals with ``base``, iteration 0's census (``prev`` when omitted), so a
    total cannot drift by ``load_rtol`` per iteration, and relative to the
    reference's gross magnitude.
    """
    changes: list[str] = []
    for key in sorted(cur.declarations, key=repr):
        decl = cur.declarations[key]
        if not decl.declared:
            changes.append(f"{decl.label}: {decl.records} record(s) in the broker "
                           f"that no declaration of the session owns")
        elif not decl.entities:
            changes.append(f"{decl.label}: resolves to no geometric entity")
        elif decl.records == 0:
            changes.append(f"{decl.label}: resolves empty (no records on "
                           f"{_entity_list(decl.entities)})")
    if prev is not None:
        for key in sorted(set(prev.declarations) | set(cur.declarations), key=repr):
            was, now = prev.declarations.get(key), cur.declarations.get(key)
            if now is None:
                assert was is not None
                changes.append(f"{was.label}: declared at iteration {k - 1}, "
                               f"not declared now")
            elif was is None:
                changes.append(f"{now.label}: not declared at iteration {k - 1}, "
                               f"declared now")
            elif was.entities != now.entities:
                changes.append(
                    f"{now.label}: resolves on different entities than at iteration "
                    f"{k - 1}: lost {_entity_list(was.entities - now.entities)}; "
                    f"gained {_entity_list(now.entities - was.entities)}")
        ref, at = (prev, k - 1) if base is None else (base, 0)
        for key in sorted(set(ref.declarations) & set(cur.declarations), key=repr):
            first, now = ref.declarations[key], cur.declarations[key]
            if not (now.is_load or now.is_mass):
                continue
            if now.is_mass:
                found = [_total_moved("mass", first.force, now.force, first.gross[0],
                                      load_rtol, at),
                         _rotary_moved(first, now, load_rtol, at)]
            else:
                found = [_total_moved(what, a, b, gross, load_rtol, at)
                         for what, a, b, gross in (
                             ("force", first.force, now.force, first.gross[0]),
                             ("moment", first.moment, now.moment, first.gross[1]))]
            changes += [f"{now.label}: {moved}" for moved in found if moved is not None]
        for dkey in sorted(set(prev.decoupled) | set(cur.decoupled), key=repr):
            da, db = prev.decoupled.get(dkey, 0), cur.decoupled.get(dkey, 0)
            if da != db:
                what = ("g.decouple_node" if not dkey[0]
                        else f"g.decouple_node_set({dkey[0]!r})")
                changes.append(f"{what} labelled {dkey[1]!r}: {da} declared, now {db}")
    if changes:
        raise InvariantBroken(k, changes)
