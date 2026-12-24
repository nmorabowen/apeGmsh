"""
MassesComposite -- Define and resolve nodal masses.

Two-stage pipeline mirroring :class:`LoadsComposite` but simpler:

1. **Define** (pre-mesh): factory methods (``point``, ``line``,
   ``surface``, ``volume``) store :class:`MassDef` objects.
2. **Resolve** (post-mesh): :meth:`resolve` delegates to
   :class:`MassResolver` and accumulates per-node mass into a
   :class:`MassSet`.  Auto-called by ``Mesh.get_fem_data()``.

There is **no pattern grouping** — mass is intrinsic to the model.
Multiple mass definitions targeting the same nodes accumulate.

Targets accept any of:
    * a list of ``(dim, tag)`` tuples
    * a part label (``g.parts.instances[label]``)
    * a physical group name (``g.physical``)
    * a mesh selection name (``g.mesh_selection``), for ``point`` only
"""
from __future__ import annotations

from typing import TYPE_CHECKING, TypeVar

import numpy as np

if TYPE_CHECKING:
    from apeGmsh._core import apeGmsh as _ApeGmshSession

from apeGmsh._kernel.defs.masses import (
    LineMassDef,
    MassDef,
    PointMassDef,
    SurfaceMassDef,
    VolumeMassDef,
)
from apeGmsh._kernel.resolvers._mass_resolver import MassResolver
from apeGmsh._kernel.record_sets import MassSet
from apeGmsh._kernel.records._masses import MassRecord

from ._compose_errors import is_kernelless_session
from ._declarations import _DeclarationsMixin


# (MassDefType, reduction) -> method name on MassesComposite
_DISPATCH: dict[type, dict[str, str]] = {
    PointMassDef: {
        "lumped":     "_resolve_point",
        "consistent": "_resolve_point",
    },
    LineMassDef: {
        "lumped":     "_resolve_line_lumped",
        "consistent": "_resolve_line_consistent",
    },
    SurfaceMassDef: {
        "lumped":     "_resolve_surface_lumped",
        "consistent": "_resolve_surface_consistent",
    },
    VolumeMassDef: {
        "lumped":     "_resolve_volume_lumped",
        "consistent": "_resolve_volume_consistent",
    },
}

_MassT = TypeVar("_MassT", bound=MassDef)


def _validate_translational_dofs(dofs):
    """Normalise + validate a translational DOF mask.

    Returns ``None`` (default, all three translational DOFs) or a
    fresh list of ints drawn from {1, 2, 3}.  Rejects empty lists and
    any DOF outside {1, 2, 3} with a clear message pointing the user
    at ``rotational=`` for the rotational side.
    """
    if dofs is None:
        return None
    dofs = list(dofs)
    if not dofs:
        raise ValueError(
            "dofs= must be non-empty; omit the kwarg for default "
            "translational [1, 2, 3]."
        )
    bad = [d for d in dofs if d not in (1, 2, 3)]
    if bad:
        raise ValueError(
            f"dofs= only masks translational DOFs from {{1, 2, 3}}; "
            f"got {bad}. For rotational inertia, pass "
            f"rotational=(Ixx, Iyy, Izz) instead."
        )
    return [int(d) for d in dofs]


def _validate_rotational(rot):
    """Normalise + validate a rotational inertia triple."""
    if rot is None:
        return None
    rot = tuple(rot)
    if len(rot) != 3:
        raise ValueError(
            f"rotational= must be a length-3 tuple (Ixx, Iyy, Izz); "
            f"got length {len(rot)}."
        )
    return tuple(float(v) for v in rot)


def _refuse_derive_rotational(value) -> None:
    """Refuse the removed ``derive_rotational`` option (#3491)."""
    if value is False:
        return
    raise ValueError(
        f"derive_rotational={value!r}: this option is removed, because its "
        f"nodal rotary inertias were negative and gave wrong modes. Leave it "
        f"off: the error of plain lumping falls as the mesh is refined. If "
        f"the part is rigid and its nodes have six DOFs (shells, not solids), "
        f"give it no distributed mass and put its mass and inertia on the "
        f"rigid body's own node, with g.masses.point(..., mass=, "
        f"rotational=); its docstring shows how."
    )


def _add_partition_entities(dts: list[tuple]) -> list[tuple]:
    """*dts* plus the partition entities that now hold their mesh.

    ``gmsh.model.mesh.partition`` moves the mesh of each entity to new
    partition entities.  Physical groups and labels follow it; a part and a
    raw tag still name the emptied entity.  Without partitions *dts* comes
    back as it is.
    """
    import gmsh
    from apeGmsh.mesh._fem_extract import _source_entity

    if not gmsh.model.getNumberOfPartitions():
        return dts
    named = set(dts)
    moved: dict[tuple, list[tuple]] = {}
    for dim in {d for d, _ in dts}:
        for _, tag in gmsh.model.getEntities(dim):
            if (dim, tag) not in named:
                source = (dim, _source_entity(dim, tag))
                moved.setdefault(source, []).append((dim, tag))
    return [e for dt in dts for e in (dt, *moved.get(dt, ()))]


def _partitioned_nodes(dts: list[tuple]) -> set[int]:
    """The nodes *dts* had before ``partition()``, by *includeBoundary*.

    Gmsh's ``getNodes(includeBoundary=True)`` cannot say on a partitioned
    mesh: a node where partitions meet may sit on an entity that is not in
    the boundary of any partition it belongs to.  The elements still name
    every node, so they are read instead, those of the boundary too for an
    entity with no elements of its own.  Before ``partition()`` that query
    leaves out the nodes of entities embedded in the target (a column line
    in a slab), so they are left out here.  A partition entity named by the
    caller gives the nodes of its own elements.
    """
    import gmsh
    from apeGmsh.mesh._fem_extract import _source_entity

    def closure(entities) -> set[tuple]:
        out = layer = set(entities)
        while layer:
            layer = set(gmsh.model.getBoundary(
                list(layer), combined=False, oriented=False)) - out
            out = out | layer
        return out

    def nodes(entities) -> set[int]:
        return {
            int(n) for d, t in _add_partition_entities(list(entities))
            for block in gmsh.model.mesh.getElements(d, t)[2] for n in block}

    named = set(dts) & set(gmsh.model.getEntities())
    sources = {(d, _source_entity(d, t)) for d, t in named}
    whole = closure(dt for dt in sources if dt[1] > 0)
    embedded = closure(
        e for d, t in whole if d in (2, 3)
        for e in gmsh.model.mesh.getEmbedded(d, t))
    found = nodes(named | closure(named & sources))
    return (found - nodes(embedded)) | (found & nodes(embedded & whole))


class MassesComposite(_DeclarationsMixin):
    """Solver-agnostic nodal-mass composite — declare on geometry,
    accumulate per-node mass after meshing.

    Two-stage pipeline
    ------------------
    1. **Declare** (pre-mesh): the factory methods on this composite
       (:meth:`point`, :meth:`line`, :meth:`surface`, :meth:`volume`)
       store :class:`~apeGmsh.solvers.Masses.MassDef` dataclasses
       describing *intent* on geometric targets — concentrated
       lumps, line densities, areal densities, or material density
       on volumes.
    2. **Resolve** (post-mesh): :meth:`resolve` (called automatically
       by :meth:`Mesh.queries.get_fem_data`) walks the def list,
       hands each one to
       :class:`~apeGmsh.solvers.Masses.MassResolver`, and
       **accumulates** contributions across overlapping targets so
       each node ends up with at most one
       :class:`~apeGmsh.solvers.Masses.MassRecord`.

    Resolved records land on ``fem.nodes.masses`` as a
    :class:`~apeGmsh.mesh._record_set.MassSet`. Each record carries
    a length-6 mass vector ``(mx, my, mz, Ixx, Iyy, Izz)``;
    the OpenSees bridge maps it onto each node's DOFs by ``(ndm, ndf)``
    (``(mx, my[, Izz])`` in 2-D; positional in 3-D).

    No patterns
    -----------
    Unlike :class:`LoadsComposite`, masses are **not** grouped by
    pattern. Mass is intrinsic to the model — there is one nodal
    mass per node regardless of which load pattern is active.

    Reduction modes
    ---------------
    Each factory accepts ``reduction="lumped"`` (default) or
    ``reduction="consistent"``:

    * **lumped** — each element's total mass is split equally
      among its corner nodes. Diagonal mass matrix; cheap and
      stable for explicit dynamics.
    * **consistent** — line elements use the proper
      ``ρ_l L / 6 · [[2,1],[1,2]]`` consistent matrix; surface
      and volume paths currently fall through to lumped because,
      for tri3 / quad4 / tet4 / hex8 with constant density, the
      consistent diagonal sum equals the lumped per-node share.
      The separate paths are kept so higher-order types (tri6,
      quad8, tet10, hex20) can be wired in without changing the
      public API.

    Avoiding double-counting
    ------------------------
    These records reach an ``apeSees`` deck only when the bridge
    restates them: ``ops.mass_from_model()`` streams each one as an
    explicit ``mass`` line (or write ``ops.mass(...)`` yourself), and a
    deck that does neither warns at emit
    (``UnconsumedModelDefinitionWarning``). Once emitted, a non-zero
    ``rho`` on your OpenSees material or section adds to them. Either:

    * keep ``rho=0`` on the material and let this composite carry
      all inertia, **or**
    * skip the matching :meth:`volume` / :meth:`surface` call and
      let the material handle it.

    Target identification
    ---------------------
    Targets follow the same flexible scheme as :class:`LoadsComposite`.
    A positional ``target`` is tried in this order, and the first match
    wins:

    ===  ========================  =============================
    #    Source                    Provided by
    ===  ========================  =============================
    1    raw ``list[(dim, tag)]``  the caller
    2    mesh selection name       ``g.mesh_selection``
    3    label (Tier 1, prefixed)  ``_label:`` physical groups
    4    physical group (Tier 2)   user-authored PGs
    5    part label                ``g.parts._instances``
    ===  ========================  =============================

    Pass ``pg=`` / ``label=`` / ``tag=`` to bypass auto-resolution
    and pin a specific source.

    :meth:`line`, :meth:`surface` and :meth:`volume` do not read mesh
    selections, neither node sets nor element sets: a target that
    matches at step 2 raises a ``ValueError``.  :meth:`point` accepts
    one, and puts its whole ``mass`` at every node.

    A ``KeyError`` is raised if no source has the name, and a
    ``ValueError`` if the target has no mesh nodes or elements to take
    the mass.  Both come from :meth:`Mesh.queries.get_fem_data`; an
    unknown name also stops :meth:`Mesh.generation.generate`.  In a
    session loaded with ``apeGmsh.from_h5`` the mesh already exists, so
    :meth:`point` raises both at the call.

    Examples
    --------
    Declare three sources of mass and resolve to nodes::

        with apeGmsh(model_name="frame") as g:
            # ... geometry + Parts ...

            # Lumped mass at the top of a tower
            g.masses.point("Antenna", mass=350.0)

            # Cladding mass spread along an exterior edge
            g.masses.line("Cladding", linear_density=120.0)

            # Self-mass of all column volumes
            g.masses.volume("Columns", density=7850.0)

            g.mesh.generation.generate(dim=3)
            fem = g.mesh.queries.get_fem_data(dim=3)

            for m in fem.nodes.masses:
                ops.mass(m.node_id, *m.mass[:3])    # ndm=3 only
            print("Total mass:", fem.nodes.masses.total_mass())
    """

    _DECLARATION_STORES = {"mass_defs": tuple(_DISPATCH)}

    def __init__(self, parent: "_ApeGmshSession") -> None:
        self._parent = parent
        self.mass_defs: list[MassDef] = []
        # ADR 0065 v2 / plan_emit_memory_columnar.md C1–C3: the resolved
        # masses live columnar in ``_mass_set`` (a ``MassSet``); the legacy
        # ``mass_records`` list attribute is a *lazy* materialisation (see
        # the property below) so introspection keeps working without the
        # 7M-object resident graph that motivated the columnar store.
        self._mass_set: "MassSet | None" = None

    @property
    def mass_records(self) -> "list[MassRecord]":
        """Resolved records as a list (lazy view over the columnar set).

        Materialises transient ``MassRecord`` objects on access — kept for
        introspection back-compat; the hot path reads columns off
        ``_mass_set`` and never boxes the whole list.
        """
        return list(self._mass_set) if self._mass_set is not None else []

    # ------------------------------------------------------------------
    # Factory methods
    # ------------------------------------------------------------------

    def point(
        self,
        target=None,
        *,
        pg=None, label=None, tag=None,
        mass: float,
        rotational: tuple | None = None,
        dofs: list[int] | None = None,
        reduction: str = "lumped",
        name: str | None = None,
    ) -> PointMassDef:
        """Concentrated mass at every node of *target*.

        The same scalar ``mass`` (and optional rotational inertia
        triple) is applied to every targeted node. Useful for
        equipment, lumped fixtures, or any localised inertial
        contribution that doesn't come from a material density.

        Resolution emits one
        :class:`~apeGmsh.solvers.Masses.MassRecord` per targeted
        node, accumulated with any other mass contributions on the
        same node.

        Parameters
        ----------
        target : str or list of (dim, tag), optional
            Target node(s). See class docstring for the lookup
            order.
        pg, label, tag :
            Explicit-source overrides.
        mass : float
            Translational mass (per node) in model mass units.
        rotational : (Ixx, Iyy, Izz), optional
            Rotational inertia triple. Required for ``ndf >= 4``
            models that carry rotational DOFs. Default ``None``
            stores zero rotational inertia.
        dofs : list[int], optional
            Translational DOF mask (subset of ``{1, 2, 3}``). The
            scalar ``mass`` is applied only to the listed DOFs; the
            others receive zero translational mass. Default ``None``
            applies mass to all three (1=ux, 2=uy, 3=uz). Rotational
            inertia (DOFs 4-6) is independent — set it via
            ``rotational=``.
        reduction : ``"lumped"`` or ``"consistent"``, default
            ``"lumped"``
            Has no effect for point masses (already lumped) — the
            argument is accepted for API symmetry with the
            distributed factories.
        name : str, optional
            Friendly name.

        Returns
        -------
        PointMassDef

        Raises
        ------
        KeyError
            If ``target`` doesn't resolve.

        Examples
        --------
        Equipment mass on a slab corner::

            g.masses.point(
                "Equipment", mass=2500.0,
                rotational=(800.0, 800.0, 1200.0),
            )

        The mass of a rigid part whose nodes have six DOFs, such as a
        slab of shells. The part carries no distributed mass and no
        ``rho``. One node at its centre of mass carries its mass and
        inertia, and its nodes are tied to that node in all six DOFs::

            g.model.geometry.add_point(xc, yc, zc, label="Hub")
            g.constraints.rigid_body("Hub", "Slab")
            g.masses.point("Hub", mass=M, rotational=(Ixx, Iyy, Izz))
            ...
            ops.model(ndm=3, ndf=6)     # gives the hub its six DOFs
            ops.mass_from_model()

        This is not for solid elements, whose nodes have three DOFs:
        the bridge refuses ``rigid_body`` on them, and
        ``node_to_surface`` leaves the hub loose from the part, because
        it ties in two steps and the default ``Transformation`` handler
        does not carry the second. Give a solid part its mass with
        :meth:`volume`. On a rigid block of ``n`` equal hexahedra along
        each side that makes the rotary inertia ``1 + 2/n**2`` times the
        exact one, so with ``n = 8`` a rotation frequency is 1.5 % low.

        ``rotational`` holds ``Ixx``, ``Iyy`` and ``Izz`` about the
        global axes through the node. A part turned away from those
        axes also has products of inertia, which a nodal mass cannot
        carry: its rotation frequencies are then not exact.
        """
        t, src = self._coalesce_target(target, pg=pg, label=label, tag=tag)
        return self._add_def(PointMassDef(
            target=t, target_source=src, name=name, reduction=reduction,
            dofs=_validate_translational_dofs(dofs),
            mass=mass, rotational=_validate_rotational(rotational),
        ))

    def line(
        self,
        target=None,
        *,
        pg=None, label=None, tag=None,
        linear_density: float,
        rotational: tuple | None = None,
        dofs: list[int] | None = None,
        reduction: str = "lumped",
        name: str | None = None,
    ) -> LineMassDef:
        """Distributed line mass on the curve(s) of *target*.

        ``linear_density`` is in mass per unit length (e.g. kg/m).
        Each curve element contributes ``linear_density × edge_length``
        of mass, distributed to its end nodes:

        * ``"lumped"``: split equally between the two end nodes
          (``½ × ρ_l × L`` each).
        * ``"consistent"``: shape-function-integrated 2-node line
          mass matrix ``ρ_l L / 6 · [[2, 1], [1, 2]]``. The
          diagonal-summed nodal share equals ``ρ_l L / 2`` — same
          as lumped at the diagonal level — so the visible
          difference today is only in the coupling term emitted
          for solvers that consume it.

        Use cases: cladding mass per unit length on shells, ducts
        or piping along a beam, façade panels along an edge.

        Parameters
        ----------
        target : str or list of (dim, tag)
            Curve(s) carrying the line mass.
        pg, label, tag :
            Explicit-source overrides.
        linear_density : float
            Mass per unit length.
        rotational : (Ixx, Iyy, Izz), optional
            Fixed rotational inertia attached to every node receiving
            mass from this def. apeGmsh does not derive rotational
            inertia from ``linear_density`` — the user supplies it.
            Default ``None`` (no rotational mass).
        dofs : list[int], optional
            Translational DOF mask (subset of ``{1, 2, 3}``). Default
            ``None`` applies to all three.
        reduction : ``"lumped"`` or ``"consistent"``, default
            ``"lumped"``
            Lumping scheme.
        name : str, optional
            Friendly name.

        Returns
        -------
        LineMassDef

        Raises
        ------
        KeyError
            If ``target`` doesn't resolve.

        Examples
        --------
        Curtain-wall cladding along a building edge::

            g.masses.line("PerimeterEdge", linear_density=85.0)
        """
        t, src = self._coalesce_target(target, pg=pg, label=label, tag=tag)
        return self._add_def(LineMassDef(
            target=t, target_source=src, name=name, reduction=reduction,
            dofs=_validate_translational_dofs(dofs),
            linear_density=linear_density,
            rotational=_validate_rotational(rotational),
        ))

    def surface(
        self,
        target=None,
        *,
        pg=None, label=None, tag=None,
        areal_density: float,
        rotational: tuple | None = None,
        derive_rotational: bool = False,
        dofs: list[int] | None = None,
        reduction: str = "lumped",
        name: str | None = None,
    ) -> SurfaceMassDef:
        """Distributed surface mass on the face(s) of *target*.

        ``areal_density`` is in mass per unit area (e.g. kg/m² or
        ``ρ × t`` for a shell of thickness ``t``). Each face element
        contributes ``areal_density × face_area`` of mass,
        distributed to its corner nodes:

        * ``"lumped"``: equal split among corner nodes
          (``ρ_a × A / n_corners`` each).
        * ``"consistent"``: for tri3 / quad4 with constant areal
          density the consistent diagonal sum equals lumped, so
          the resolver currently falls through to the lumped
          implementation. The separate path is reserved for
          future higher-order shells.

        Use cases: slab self-mass when modelled as a 2-D shell,
        cladding panels, water mass on a deck, pavement.

        Parameters
        ----------
        target : str or list of (dim, tag)
            Surface(s) carrying the areal mass.
        pg, label, tag :
            Explicit-source overrides.
        areal_density : float
            Mass per unit area. For a shell of constant thickness
            ``t`` and material density ``ρ``, pass ``ρ * t``.
        rotational : (Ixx, Iyy, Izz), optional
            Fixed rotational inertia attached to every node receiving
            mass from this def. Default ``None`` (no rotational mass).
        derive_rotational : bool, default ``False``
            Removed: any value other than ``False`` raises
            ``ValueError``. For a part that is rigid, see :meth:`point`.
        dofs : list[int], optional
            Translational DOF mask (subset of ``{1, 2, 3}``). Default
            ``None`` applies to all three.
        reduction : ``"lumped"`` or ``"consistent"``, default
            ``"lumped"``
            Lumping scheme.
        name : str, optional
            Friendly name.

        Returns
        -------
        SurfaceMassDef

        Examples
        --------
        Concrete slab self-mass via shell areal density::

            g.masses.surface(
                "Slab",
                areal_density=2400.0 * 0.20,   # ρ·t (kg/m²)
            )
        """
        _refuse_derive_rotational(derive_rotational)
        t, src = self._coalesce_target(target, pg=pg, label=label, tag=tag)
        return self._add_def(SurfaceMassDef(
            target=t, target_source=src, name=name, reduction=reduction,
            dofs=_validate_translational_dofs(dofs),
            areal_density=areal_density,
            rotational=_validate_rotational(rotational),
        ))

    def volume(
        self,
        target=None,
        *,
        pg=None, label=None, tag=None,
        density: float,
        rotational: tuple | None = None,
        derive_rotational: bool = False,
        dofs: list[int] | None = None,
        reduction: str = "lumped",
        name: str | None = None,
    ) -> VolumeMassDef:
        """Distributed mass from material density over the volume(s)
        of *target*.

        ``density`` is in mass per unit volume (e.g. kg/m³). Each
        volume element contributes ``density × element_volume`` of
        mass, distributed to its corner nodes:

        * ``"lumped"``: equal split among the element's corner
          nodes (``ρ × V / n_corners`` each).
        * ``"consistent"``: for tet4 / hex8 with constant density
          the consistent diagonal sum equals lumped, so the
          resolver currently falls through to the lumped
          implementation. The separate path is reserved for
          future higher-order solid types.

        Pair this with a matching :meth:`loads.gravity` call for
        gravitational body weight. **Don't double-count** — see the
        class docstring on avoiding double-counting when the
        OpenSees material also carries ``rho``.

        Parameters
        ----------
        target : str or list of (dim, tag)
            Volume(s) carrying the mass.
        pg, label, tag :
            Explicit-source overrides.
        density : float
            Material density (mass per unit volume).
        rotational : (Ixx, Iyy, Izz), optional
            Fixed rotational inertia attached to every node receiving
            mass from this def. Default ``None``.
        derive_rotational : bool, default ``False``
            Removed: any value other than ``False`` raises
            ``ValueError``. For a part that is rigid, see :meth:`point`.
        dofs : list[int], optional
            Translational DOF mask (subset of ``{1, 2, 3}``). Default
            ``None`` applies to all three (1=ux, 2=uy, 3=uz).
        reduction : ``"lumped"`` or ``"consistent"``, default
            ``"lumped"``
            Lumping scheme.
        name : str, optional
            Friendly name.

        Returns
        -------
        VolumeMassDef

        See Also
        --------
        loads.gravity : Apply matching gravitational body weight.

        Examples
        --------
        Steel column self-mass::

            g.masses.volume("Columns", density=7850.0)
        """
        _refuse_derive_rotational(derive_rotational)
        t, src = self._coalesce_target(target, pg=pg, label=label, tag=tag)
        return self._add_def(VolumeMassDef(
            target=t, target_source=src, name=name, reduction=reduction,
            dofs=_validate_translational_dofs(dofs),
            density=density,
            rotational=_validate_rotational(rotational),
        ))

    @staticmethod
    def _coalesce_target(target, *, pg=None, label=None, tag=None):
        """Resolve explicit pg=/label=/tag= into (target, source) pair.

        Exactly one of ``target``/``pg=``/``label=``/``tag=`` may be
        given. Passing more than one is a hard error rather than a
        silent precedence pick: an ignored target specifier otherwise
        surfaces much later as an opaque resolution ``KeyError``.
        """
        specified = [n for n, v in (("target", target), ("pg", pg),
                                     ("label", label), ("tag", tag))
                     if v is not None]
        if len(specified) > 1:
            hint = (" (Did you mean name= for a friendly label?)"
                    if "label" in specified else "")
            raise ValueError(
                f"Conflicting target specifiers: {', '.join(specified)}. "
                f"Pass exactly one of target=, pg=, label=, or tag=. "
                f"target= auto-resolves (label -> PG -> tag); "
                f"pg=/label=/tag= force a single resolution path." + hint)
        if tag is not None:
            return tag, "tag"
        if pg is not None:
            return pg, "pg"
        if label is not None:
            return label, "label"
        if target is not None:
            return target, "auto"
        raise ValueError(
            "One of target, pg=, label=, or tag= is required.")

    # ------------------------------------------------------------------
    # Internal: store + validate
    # ------------------------------------------------------------------

    def _add_def(self, defn: _MassT) -> _MassT:
        cfg = _DISPATCH.get(type(defn), {})
        if defn.reduction not in cfg:
            raise ValueError(
                f"{type(defn).__name__} does not support "
                f"reduction={defn.reduction!r}.  Supported: {list(cfg.keys())}"
            )
        if isinstance(defn, PointMassDef) \
                and is_kernelless_session(self._parent):
            self._refuse_massless_point(defn)
        return self._declare(defn)

    def _refuse_massless_point(self, defn: PointMassDef) -> None:
        """Refuse a point mass on no node of a ``from_h5`` session's mesh.

        The chain-phase router applies the mass at the call and
        :meth:`resolve` never runs, so the check cannot wait for it.
        """
        from apeGmsh._kernel.resolvers._chain_phase_router import (
            _resolve_target_to_node_ids,
            _UnroutableTarget,
        )
        from apeGmsh._kernel.resolvers._source import FEMDataSource

        source = FEMDataSource(self._parent._fem)
        try:
            nodes = _resolve_target_to_node_ids(source, defn.target)
        except _UnroutableTarget:
            return  # _declare refuses it, with the router's own message
        if len(nodes) == 0:
            raise ValueError(
                f"Mass target {defn.target!r} gives no mass: "
                f"g.masses.point found no mesh nodes on it. Check the "
                f"target, and that the saved mesh has elements of its "
                f"dimension."
            )
        missing = nodes[~np.isin(nodes, source.node_ids())]
        if len(missing):
            raise ValueError(
                f"Mass target {defn.target!r} names nodes that are not in "
                f"the mesh: {missing[:10].tolist()}. In a from_h5 session "
                f"a number, or the tag of a (0, tag) pair, is a node id."
            )

    def validate_pre_mesh(self) -> None:
        """Validate every registered mass's target can be resolved.

        Called by :meth:`Mesh.generate` before meshing so typos fail
        fast.  Raw ``(dim, tag)`` lists are skipped.
        """
        for defn in self.mass_defs:
            target = defn.target
            if not isinstance(target, str):
                continue
            self._resolve_target(target, source=defn.target_source)

    # ------------------------------------------------------------------
    # Target resolution (same lookup order as LoadsComposite)
    # ------------------------------------------------------------------

    def _resolve_target(self, target, source: str = "auto", *,
                        expected_dim: int | None = None) -> list[tuple]:
        """Resolve target -> list of ``(dim, tag)`` or mesh-selection sentinel.

        Thin facade over :func:`apeGmsh.core._resolution.resolve_target`
        (the one shared tier engine — also used by
        :meth:`LoadsComposite._resolve_target`).  Lookup order
        (``source="auto"``): raw DimTag list -> mesh selection name
        (returned as the ``[("__ms__", dim, tag)]`` sentinel) -> label
        (Tier 1, ``_label:`` PG) -> physical group (Tier 2) -> part
        label; ``source="pg"``/``"label"`` restrict to that tier.  A
        label/part is unioned across every matching dimension;
        ``expected_dim`` scopes a name-resolved target to one dim and
        fails loud if none match.  Raw DimTag lists and mesh
        selections bypass this scoping.
        """
        from apeGmsh.core._resolution import resolve_target

        return resolve_target(
            self._parent, target, source,
            expected_dim=expected_dim,
            not_found_prefix="Mass target",
            noun="mass",
        )

    def _resolve_entities(self, target, source: str = "auto", *,
                          expected_dim: int | None = None) -> list[tuple]:
        """:meth:`_resolve_target`, refusing a mesh selection.

        For the masses that integrate over elements (same rule as
        :meth:`LoadsComposite._resolve_entities`).
        """
        from apeGmsh.core._resolution import refuse_mesh_selection

        dts = self._resolve_target(target, source=source,
                                   expected_dim=expected_dim)
        refuse_mesh_selection(
            dts, target, subject="Mass target",
            readers="Line, surface and volume masses",
            accepts="g.masses.point accepts a mesh selection, and puts "
                    "its whole mass at every node.",
        )
        return _add_partition_entities(dts)

    def _target_nodes(self, target, node_map, all_nodes,
                      source: str = "auto") -> set[int]:
        dts = self._resolve_target(target, source=source)
        if dts and dts[0][0] == "__ms__":
            _, dim, tag = dts[0]
            ms = self._parent.mesh_selection
            info = ms._sets.get((dim, tag))
            if info is None:
                # S5: silent return set() -> fail-loud raise
                raise KeyError(
                    f"mass target {target!r} resolved to mesh-selection "
                    f"sentinel ('__ms__', {dim}, {tag}), but that set is "
                    f"absent from g.mesh_selection._sets — the named "
                    f"selection is gone or the store is inconsistent. "
                    f"Refusing to silently bind this mass to zero nodes "
                    f"(fail loud)."
                )
            return set(int(n) for n in info.get("node_ids", []))

        parts = getattr(self._parent, "parts", None)
        if isinstance(target, str) and parts is not None:
            if target in getattr(parts, "_instances", {}):
                if node_map is not None and target in node_map:
                    return set(node_map[target])

        import gmsh
        if gmsh.model.getNumberOfPartitions():
            return _partitioned_nodes(dts)
        nodes: set[int] = set()
        for d, t in dts:
            try:
                nt, _, _ = gmsh.model.mesh.getNodes(
                    dim=int(d), tag=int(t),
                    includeBoundary=True, returnParametricCoord=False,
                )
                nodes.update(int(n) for n in nt)
            except Exception:
                pass
        return nodes

    def _target_edges(self, target, source: str = "auto") -> list[tuple[int, int]]:
        dts = self._resolve_entities(target, source=source, expected_dim=1)
        import gmsh
        from apeGmsh.mesh._element_types import element_topology
        edges: list[tuple[int, int]] = []
        for d, t in dts:
            if d != 1:
                continue
            try:
                etypes, _, enodes_list = gmsh.model.mesh.getElements(d, t)
            except Exception:
                continue
            for etype, enodes in zip(etypes, enodes_list):
                topo = element_topology(etype, dim=1,
                                        context=f"mass target {target!r}")
                arr = np.asarray(enodes, dtype=np.int64).reshape(-1, topo.npe)
                for row in arr:
                    # gmsh lists a line's two end nodes first
                    edges.append((int(row[0]), int(row[1])))
        return edges

    def _target_faces(self, target, source: str = "auto") -> list[list[int]]:
        dts = self._resolve_entities(target, source=source, expected_dim=2)
        import gmsh
        from apeGmsh.mesh._element_types import element_topology
        faces: list[list[int]] = []
        for d, t in dts:
            if d != 2:
                continue
            try:
                etypes, _, enodes_list = gmsh.model.mesh.getElements(d, t)
            except Exception:
                continue
            for etype, enodes in zip(etypes, enodes_list):
                topo = element_topology(etype, dim=2,
                                        context=f"mass target {target!r}")
                arr = np.asarray(enodes, dtype=np.int64).reshape(-1, topo.npe)
                for row in arr:
                    faces.append([int(n) for n in row[:topo.n_corner]])
        return faces

    def _target_elements(self, target, source: str = "auto"):
        dts = self._resolve_entities(target, source=source, expected_dim=3)
        import gmsh
        from apeGmsh.mesh._element_types import element_topology
        conns: list[np.ndarray] = []
        for d, t in dts:
            if d != 3:
                continue
            try:
                etypes, _, enodes_list = gmsh.model.mesh.getElements(d, t)
            except Exception:
                continue
            for etype, enodes in zip(etypes, enodes_list):
                topo = element_topology(etype, dim=3, integrable=True,
                                        context=f"mass target {target!r}")
                arr = np.asarray(enodes, dtype=np.int64).reshape(-1, topo.npe)
                for row in arr:
                    conns.append(row)
        return conns

    # ------------------------------------------------------------------
    # resolve()
    # ------------------------------------------------------------------

    def resolve(
        self,
        node_tags,
        node_coords,
        elem_tags=None,
        connectivity=None,
        *,
        node_map=None,
        face_map=None,
    ) -> MassSet:
        """Resolve all stored MassDefs into a :class:`MassSet`.

        Multiple definitions targeting overlapping nodes are
        accumulated — each node ends up with at most one
        :class:`MassRecord` whose vector is the sum of contributions.
        """
        resolver = MassResolver(
            node_tags, node_coords, elem_tags, connectivity,
        )
        all_nodes = set(int(t) for t in node_tags)

        # Per-node accumulator across all defs
        accum: dict[int, np.ndarray] = {}

        for defn in self.mass_defs:
            cfg = _DISPATCH[type(defn)]
            method_name = cfg.get(defn.reduction)
            if method_name is None:
                raise ValueError(
                    f"{type(defn).__name__} does not support "
                    f"reduction={defn.reduction!r}"
                )
            method = getattr(self, method_name)
            raw_records = method(resolver, defn, node_map, all_nodes)
            if not raw_records:
                found = {
                    "point": "nodes",
                    "line": "line elements",
                    "surface": "surface elements",
                    "volume": "volume elements",
                }[defn.kind]
                raise ValueError(
                    f"Mass target {defn.target!r} gives no mass: "
                    f"g.masses.{defn.kind} found no mesh {found} on it. "
                    f"Check the target, its dimension, and that the mesh "
                    f"was generated at that dimension."
                )
            for r in raw_records:
                vec = np.asarray(r.mass, dtype=float)
                if r.node_id in accum:
                    accum[r.node_id] += vec
                else:
                    accum[r.node_id] = vec.copy()

        # Build the columnar MassSet directly from the per-node accumulator
        # (ADR 0065 v2 / plan_emit_memory_columnar.md C1–C3). Ordering is
        # sorted-by-node-id, byte-identical to the previous
        # ``sorted(accum.items())`` record list — the resolver never boxes
        # one MassRecord per node. Names are unused here (resolved masses
        # are anonymous; the pre-mesh def name is dropped at accumulation,
        # matching the previous behaviour).
        items = sorted(accum.items())
        n = len(items)
        node_ids = np.empty(n, dtype=np.int64)
        mass = np.zeros((n, 6), dtype=np.float64)
        for i, (nid, vec) in enumerate(items):
            node_ids[i] = int(nid)
            mass[i, :] = vec
        mass_set = MassSet(node_ids=node_ids, mass=mass)
        self._mass_set = mass_set
        return mass_set

    # ------------------------------------------------------------------
    # Private dispatch methods
    # ------------------------------------------------------------------

    def _resolve_point(self, resolver, defn, node_map, all_nodes):
        src = getattr(defn, 'target_source', 'auto')
        nodes = self._target_nodes(defn.target, node_map, all_nodes, source=src)
        return resolver.resolve_point_lumped(defn, nodes)

    def _resolve_line_lumped(self, resolver, defn, node_map, all_nodes):
        src = getattr(defn, 'target_source', 'auto')
        edges = self._target_edges(defn.target, source=src)
        return resolver.resolve_line_lumped(defn, edges)

    def _resolve_line_consistent(self, resolver, defn, node_map, all_nodes):
        src = getattr(defn, 'target_source', 'auto')
        edges = self._target_edges(defn.target, source=src)
        return resolver.resolve_line_consistent(defn, edges)

    def _resolve_surface_lumped(self, resolver, defn, node_map, all_nodes):
        src = getattr(defn, 'target_source', 'auto')
        faces = self._target_faces(defn.target, source=src)
        return resolver.resolve_surface_lumped(defn, faces)

    def _resolve_surface_consistent(self, resolver, defn, node_map, all_nodes):
        src = getattr(defn, 'target_source', 'auto')
        faces = self._target_faces(defn.target, source=src)
        return resolver.resolve_surface_consistent(defn, faces)

    def _resolve_volume_lumped(self, resolver, defn, node_map, all_nodes):
        src = getattr(defn, 'target_source', 'auto')
        elements = self._target_elements(defn.target, source=src)
        return resolver.resolve_volume_lumped(defn, elements)

    def _resolve_volume_consistent(self, resolver, defn, node_map, all_nodes):
        src = getattr(defn, 'target_source', 'auto')
        elements = self._target_elements(defn.target, source=src)
        return resolver.resolve_volume_consistent(defn, elements)

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.mass_defs)

    def __repr__(self) -> str:
        if not self.mass_defs:
            return "MassesComposite(empty)"
        return f"MassesComposite({len(self.mass_defs)} defs)"
