"""INV-2 of ADR 0136: the driver proves the declarations re-resolved.

INV-2 is entity-level (owner ruling 2, #3211). After each iteration the driver
takes a :class:`DeclarationCensus` of the session and its broker: for every
constraint (each ``g.constraints`` kind: interfaces, ties, ``bc`` and the
rest), prescribed displacement and nodal load, the geometric entities it
resolves to, the number of records it produced, the values it declares (for
a constraint or a displacement), and, for a load, its total force and moment.
Each mass declaration (``g.masses``) is held the same way as a load, its total
mass and rotary inertia in place of the force and moment (owner ruling on
masses, #3211). The levels and grid lines of ``g.building``
name no gmsh entity; the census holds their declared numbers instead.
:func:`compare` raises :class:`InvariantBroken`, naming the declaration, when

- a declaration resolves to no geometric entity or to no record (empty);
- a declaration appears or disappears between two iterations;
- its entities differ from the previous iteration's;
- a constraint or a prescribed displacement declares another value:
  ``master_point``, ``dofs``, the prescribed displacement, or any other
  field of its def (:func:`_declared_values`), compared exactly;
- a load's or a mass's total moves from iteration 0's by more than
  ``load_rtol`` times iteration 0's gross magnitude ``sum |f_i|``. A point
  load or a point mass on a target whose node count grows with the mesh
  fails here: its total scales with the node count. So does the rotary
  inertia of a distributed mass with a fixed ``rotational=``, which the
  resolver adds at the nodes of every element.

A pair or record count may change: refining an interface surface turns 9
pairs into 16, and that is the point of refining it. The entities are
``(dim, tag)`` sets of the gmsh model and the totals are sums, so the census
compares no mesh coordinates and adds no point-coincidence tolerance (a
declared value, point, elevation or grid line is compared as declared,
exactly). An entity is its ``(dim, tag)``, so geometry that changes under an
unchanged tag shows only through a load's or a mass's total. A load or a mass
is held by its total alone: a changed magnitude of a load whose net total is
zero does not show.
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

Three ``build`` habits are refused before the broker exists: a
``g.mesh_selection`` set (it names mesh tags, which no rebuild re-resolves);
a ``g.decouple_node`` def carried in from an earlier session (its ``tag``
was minted against that session's mesh); and a partitioned mesh, whose
partition entities replace the geometric ones and depend on the mesh, and on
which a point load or a point mass can miss nodes of its target (#3525).

The package's error classes live here, the lowest module of the package, so
the estimator adapters and the driver share them without an import cycle.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, fields
from typing import Any, Iterable, Mapping, Optional, Sequence

import gmsh
import numpy as np

from apeGmsh._kernel.building import GridLine, Levels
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
from apeGmsh._kernel.defs.masses import MassDef
from apeGmsh._kernel.records._kinds import ConstraintKind, NodalLoadSource
from apeGmsh._kernel.resolvers._mass_resolver import MassResolver
from apeGmsh.core.MassesComposite import _DISPATCH as _MASS_DISPATCH
from apeGmsh.core._helpers import resolve_to_dimtags
from apeGmsh.core._resolution import resolve_target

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
#: is also called ``"point"``), and ``"levels"`` or ``"grid"`` for
#: ``g.building``; ``pattern`` is ``None`` for all but a load and a
#: displacement.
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
    "level_defs": ("building", "checked"),
    "grid_defs": ("building", "checked"),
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

#: The def fields that say which declaration it is or where it acts: the key
#: and the resolved entities already hold them.
_WHERE = frozenset({
    "kind", "name", "pattern", "master_label", "slave_label", "target",
    "target_source", "master_entities", "slave_entities", "host_entities",
    "embedded_entities",
})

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
            f"set on the same geometric entities, every constraint and "
            f"displacement must declare the same values, and g.building must "
            f"declare the same levels and grid lines: {listed}")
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
      ``("xyz", x, y, z)``, its declared point. For ``g.building`` they are
      the declared numbers: ``("level", name, elevation)`` per level (and
      ``("tol", tol)`` when declared), or ``("line", family, x0, y0, x1, y1)``;
    - ``records``: the records it produced (informative; may change
      between iterations);
    - ``force``, ``moment``: a load's summed nodal force and moment; for a
      mass, its summed translational mass ``(mx, my, mz)`` and rotary
      inertia ``(Ixx, Iyy, Izz)`` (zero for anything else);
    - ``gross``: the sums of the per-node magnitudes of those two, the
      scale ``load_rtol`` is relative to;
    - ``declared``: ``False`` for a record group of the broker that no
      declaration of the session owns;
    - ``values``: a constraint's or a displacement's other declared fields,
      ``(field, value)`` each (``dofs``, ``master_point``, ``disp_xyz``, ...).
      Empty for a load and a mass, whose totals are held instead, and for
      ``g.building``, whose numbers are its ``entities``.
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
    values: tuple[tuple[str, Any], ...] = ()

    @property
    def is_load(self) -> bool:
        return self.kind in NodalLoadSource.ALL

    @property
    def is_mass(self) -> bool:
        return self.kind in _MASS_KINDS

    @property
    def label(self) -> str:
        """How a message names the declaration."""
        if self.kind == "levels":
            return "g.building.levels"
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
      nodal load (``g.loads``), mass (``g.masses``), level ladder and grid
      line (``g.building``), and for any record group of the broker that no
      declaration owns (it holds no entity, so it fails as empty);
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

    A partitioned mesh is refused whatever it declares: gmsh moves the mesh
    to partition entities, whose tags depend on the mesh, and where
    partitions meet a node can sit on an entity that no target returns, so
    a point load or a point mass loses it without a word (#3525). Both the
    entity sets and the totals INV-2 compares would then be the
    partitioner's, not the declaration's.
    """
    if (parts := gmsh.model.getNumberOfPartitions()):
        raise AdaptRefused(
            "partitioned",
            f"iteration {k}: build(g) partitioned the mesh into {parts} "
            f"part(s). On a partitioned mesh a point load or a point mass can "
            f"miss nodes of its target, and the entities a declaration "
            f"resolves to depend on the partitions (#3525), so INV-2 cannot "
            f"be checked. Leave g.mesh.partitioning.partition out of build(g), "
            f"or undo it there with g.mesh.partitioning.unpartition()")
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


def _plain(value: Any) -> Any:
    """``value`` with every list and array turned into a tuple: a copy that a
    later build cannot change, and that ``==`` compares."""
    if isinstance(value, np.ndarray):
        value = value.tolist()
    return tuple(_plain(v) for v in value) if isinstance(value, (list, tuple)) else value


def _declared_values(defn: Any) -> tuple[tuple[str, Any], ...]:
    """What a constraint or a displacement declares besides its target. A load
    and a mass are held by their totals, ``g.building`` by its entities."""
    if isinstance(defn, (MassDef, Levels, GridLine)) or defn.kind in NodalLoadSource.ALL:
        return ()
    return tuple((f.name, _plain(getattr(defn, f.name)))
                 for f in fields(defn) if f.name not in _WHERE)


def _building_entities(defn: Any) -> frozenset[tuple[Any, ...]]:
    """What a ``g.building`` declaration says. An undeclared ``tol`` is left
    out: the snapshot takes it from the mesh's bounding box."""
    if isinstance(defn, GridLine):
        return frozenset({("line", defn.family, *defn.p0, *defn.p1)})
    out: set[tuple[Any, ...]] = {
        ("level", name, z) for name, z in zip(defn.names, defn.elevations)}
    if defn.tol is not None:
        out.add(("tol", defn.tol))
    return frozenset(out)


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

def _mass_terms(g: Any, fem: Any) -> dict[DeclKey, tuple[int, list[float]]]:
    """Each mass declaration's records and totals, ``key -> (records, sums)``.

    The broker sums the masses of every declaration per node, so a record
    no longer names its declaration. The census resolves each declaration
    on its own through the composite's dispatch (``core/MassesComposite``),
    the code ``MassesComposite.resolve`` runs for it, on the broker's node
    pool. ``sums`` is ``(mx, my, mz, Ixx, Iyy, Izz, sum |m|, sum |I|)``.
    The per-declaration totals must add up to the broker's (refused as
    ``mass-census`` otherwise), so the split cannot drift from the broker.
    """
    out: dict[DeclKey, tuple[int, list[float]]] = {}
    mdefs = list(g.masses.mass_defs)
    if mdefs:
        ids = np.asarray(fem.nodes.ids, dtype=np.int64)
        coords = np.asarray(fem.nodes.coords, dtype=np.float64)
        resolver = MassResolver(ids, coords)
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
        recs = getattr(g.masses, method)(resolver, mdef, node_map, all_nodes)
        for rec in recs:
            m = [float(v) for v in rec.mass]
            for i, v in enumerate(m + [math.hypot(*m[:3]), math.hypot(*m[3:])]):
                cols[i].append(v)
        out[key] = (len(recs), [math.fsum(c) for c in cols])

    broker = np.zeros(6)
    gross = 0.0
    for rec in fem.nodes.masses:
        vec = np.asarray(rec.mass, dtype=float)
        broker += vec
        gross += float(np.abs(vec).sum())
    split = [math.fsum(s[i] for _, s in out.values()) for i in range(6)]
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
    for lev in g.building.level_defs:
        _declare(defs, ("levels", None, None), lev, "g.building.levels")
    for line in g.building.grid_defs:
        _declare(defs, ("grid", None, line.name), line, "g.building grid line")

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

    for key, (records, _) in masses.items():
        counts[key] += records
    if fem.building is not None:
        if fem.building.levels:
            counts[("levels", None, None)] = len(fem.building.levels)
        for line in fem.building.grids:
            counts[("grid", None, line.name)] += 1

    declarations: dict[DeclKey, Declaration] = {}
    for key in set(defs) | set(counts):
        defn = defs.get(key)
        if defn is None:
            entities: frozenset[tuple[Any, ...]] = frozenset()
        elif type(defn) in _ROLES:
            entities = _constraint_entities(g, defn)
        elif isinstance(defn, (Levels, GridLine)):
            entities = _building_entities(defn)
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
            values=() if defn is None else _declared_values(defn))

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
                 gross: float, load_rtol: float, at: int) -> Optional[str]:
    """``None`` when total ``b`` is within ``load_rtol * gross`` of ``a``.

    ``gross`` is the reference iteration's ``sum |f_i|``, never the net
    total: a pressure on a closed surface nets about zero, and a bound on
    the net would refuse every mesh change of it.
    """
    delta = math.dist(a, b)
    if delta <= load_rtol * gross:
        return None
    rel = delta / gross if gross else math.inf
    return (f"total {what} {a} at iteration {at}, now {b} (change {rel:.3g} "
            f"of the gross {gross:.6g} > load_rtol {load_rtol:g})")


def compare(prev: Optional[DeclarationCensus], cur: DeclarationCensus, k: int, *,
            load_rtol: float, base: Optional[DeclarationCensus] = None) -> None:
    """Raise :class:`InvariantBroken` when ``cur`` breaks INV-2.

    ``prev`` is iteration ``k - 1``'s census (``None`` at ``k = 0``, where
    only emptiness is checked). Entities and declared values are compared
    with ``prev``; load totals with ``base``, iteration 0's census (``prev``
    when omitted), so a total cannot drift by ``load_rtol`` per iteration, and
    relative to the reference's gross magnitude.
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
            else:
                if was.entities != now.entities:
                    changes.append(
                        f"{now.label}: resolves on different entities than at iteration "
                        f"{k - 1}: lost {_entity_list(was.entities - now.entities)}; "
                        f"gained {_entity_list(now.entities - was.entities)}")
                changes += [
                    f"{now.label}: declares {field}={b!r}, but {field}={a!r} at "
                    f"iteration {k - 1}"
                    for (field, a), (_, b) in zip(was.values, now.values) if a != b]
        ref, at = (prev, k - 1) if base is None else (base, 0)
        for key in sorted(set(ref.declarations) & set(cur.declarations), key=repr):
            first, now = ref.declarations[key], cur.declarations[key]
            if not (now.is_load or now.is_mass):
                continue
            what = ("mass", "rotary inertia") if now.is_mass else ("force", "moment")
            found = (_total_moved(what[0], first.force, now.force, first.gross[0],
                                  load_rtol, at),
                     _total_moved(what[1], first.moment, now.moment, first.gross[1],
                                  load_rtol, at))
            changes += [f"{now.label}: {moved}" for moved in found if moved is not None]
        for dkey in sorted(set(prev.decoupled) | set(cur.decoupled), key=repr):
            da, db = prev.decoupled.get(dkey, 0), cur.decoupled.get(dkey, 0)
            if da != db:
                verb = ("g.decouple_node" if not dkey[0]
                        else f"g.decouple_node_set({dkey[0]!r})")
                changes.append(f"{verb} labelled {dkey[1]!r}: {da} declared, now {db}")
    if changes:
        raise InvariantBroken(k, changes)
