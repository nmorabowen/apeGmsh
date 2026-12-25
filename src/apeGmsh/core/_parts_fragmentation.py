"""Fragmentation mixin for PartsRegistry — fragment_all, fragment_pair, fuse_group."""
from __future__ import annotations

import warnings
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Iterator

import gmsh

from ._shape_map import _Entities, _Shape, closure, combine, fragment
from apeGmsh._types import DimTag

if TYPE_CHECKING:
    from ._parts_registry import Instance
    from ._shape_map import Became


class UnregisteredPartEntityWarning(UserWarning):
    """Emitted when ``fragment_all`` runs against entities not adopted by any part.

    Tagged subclass so tests can filter these without losing genuine
    ``UserWarning`` signal. Real users in interactive sessions still see
    the message; pytest's default filter ignores it (see
    ``pyproject.toml`` ``[tool.pytest.ini_options]``).
    """


class PartShapeChangedWarning(UserWarning):
    """A shape of a part changed and apeGmsh does not know into what, so the
    part gives the nodes in the box it had."""


# ---------------------------------------------------------------------------
# What a part is made of
# ---------------------------------------------------------------------------

@contextmanager
def parts_told(session: Any, by: str) -> Iterator[None]:
    """Tell ``g.parts`` which of its shapes an operation *by* removes.  Such a
    shape becomes what is left of its boundary."""
    parts = getattr(session, "parts", None)
    if parts is None or not parts._instances:
        yield
        return
    gmsh.model.occ.synchronize()
    parts._mark_lost()
    sides: dict[DimTag, list[DimTag]] = {}
    _read_sides([s.entity for i in parts._instances.values()
                 for s in i._shapes if not (s.lost or s.replaced_by)], sides)
    before = set(gmsh.model.occ.getEntities())
    yield
    there = set(gmsh.model.occ.getEntities())
    parts._without(
        {e: _left_of(e, sides, there) for e in before - there}, by)


def _read_sides(entities: list[DimTag],
                sides: dict[DimTag, list[DimTag]]) -> None:
    """Put what bounds *entities*, and what bounds that, in *sides*."""
    while entities:
        for d, t in entities:
            sides[d, t] = [(d - 1, int(b)) for b in
                           gmsh.model.getAdjacencies(d, t)[1]] if d else []
        entities = list({b for e in entities for b in sides[e]} - set(sides))


def _left_of(entity: DimTag, sides: dict[DimTag, list[DimTag]],
             there: set[DimTag]) -> list[DimTag]:
    """What is still there of what bounds *entity*."""
    return list(dict.fromkeys(
        e for side in sides.get(entity, ())
        for e in ([side] if side in there else _left_of(side, sides, there))))


def _top_shapes(entities: list[DimTag]) -> list[DimTag]:
    """Those of *entities* that bound no other of them."""
    from ._model_boolean import _boundary_closure

    low: set[DimTag] = set()
    dims = {d for d, _ in entities}
    for dim in sorted(dims)[1:]:
        low |= {e for e in _boundary_closure(
            [e for e in entities if e[0] == dim]) if e[0] < dim}
    return [e for e in entities if e not in low]


class _PartsFragmentationMixin:
    """Mixin providing fragment/fuse operations on tracked instances.

    Expects ``self._instances``, ``self._parent``, and
    ``self._compute_bbox`` from the host class.
    """

    # Host-provided attribute contract (supplied by PartsRegistry).
    # These are declared here without assignment so mypy knows they
    # exist on ``self`` inside this mixin's methods.
    if TYPE_CHECKING:
        _instances: dict[str, "Instance"]
        _parent: Any

        def _register_instance(
            self, inst: "Instance", *, given: bool = False,
        ) -> "Instance": ...

        @staticmethod
        def _compute_bbox(
            dimtags: list[DimTag],
        ) -> tuple[float, float, float, float, float, float] | None: ...

    def _mark_lost(self) -> None:
        """A shape that is not as recorded was changed by something else than
        apeGmsh: it is lost, whatever now has its tag."""
        model = _Entities()
        for inst in self._instances.values():
            for s in inst._shapes:
                s.lost = s.lost or not (s.replaced_by or model.has(s))

    def _follow(self, became: "Became", by: str) -> None:
        """Give every part what an operation made of its shapes."""
        model = _Entities()
        for inst in self._instances.values():
            shapes: dict[Any, _Shape] = {}
            for s in inst._shapes:
                now = [s]
                if (s.entity in became.old or s.entity in became.between) \
                        and not (s.lost or s.replaced_by):
                    new, _, merged = became.of([s.entity])
                    if merged and not new:
                        s.replaced_by = by
                    else:
                        now = [_Shape(e, model.form(e), left=s.left)
                               for e in new]
                for n in now:
                    shapes.setdefault(
                        (n.entity, bool(n.lost or n.replaced_by)), n)
            if inst._shapes and not shapes:
                inst._emptied_by = by
                inst.entities.clear()
            inst._shapes = list(shapes.values())
            held = [(d, t) for d, ts in inst.entities.items() for t in ts]
            if not (became.old.keys() | became.between) & set(held):
                continue
            new, _, _ = became.of(held)
            tops = [e for e in new if e in {s.entity for s in inst._shapes}]
            if became.sides_unknown and tops:
                # one with those of another shape: the sides as they are now
                outer = gmsh.model.getBoundary(tops, oriented=False)
                new = [*tops, *closure(outer)]
            for d in inst.entities:
                inst.entities[d] = sorted(
                    {t for k, t in new if k == d and model.form((k, t))})

    def _without(self, gone: dict[DimTag, list[DimTag]], by: str) -> None:
        """Take what is gone from every part, and give it what is left."""
        model = _Entities()
        for inst in self._instances.values() if gone else ():
            held = [(d, t) for d, ts in inst.entities.items() for t in ts]
            inst.entities.clear()
            for d, t in dict.fromkeys(
                    n for e in held for n in gone.get(e, [e])):
                inst.entities.setdefault(d, []).append(t)
            shapes: dict[Any, _Shape] = {}
            for s in inst._shapes:
                known = not (s.lost or s.replaced_by)
                for n in ([_Shape(e, model.form(e), left=True)
                           for e in gone[s.entity]]
                          if known and s.entity in gone else [s]):
                    # drawn too: a slab on a solid that was removed
                    first = shapes.setdefault((n.entity, known), n)
                    first.left = first.left and n.left
            # what is left of a solid can bound another one of the part
            now = [e for e, known in shapes if known]
            low = set(now) - set(_top_shapes(now))
            if inst._shapes and not shapes:
                inst._emptied_by = by
            inst._shapes = [s for (e, known), s in shapes.items()
                            if not (known and e in low)]

    def _refuse_emptied(self, *instances: "Instance") -> None:
        """Raise for a part that an operation left nothing of, or made one
        with another shape.  A tag in its list can be that of a new shape."""
        for inst in instances:
            by = {s.replaced_by for s in inst._shapes}
            if by and "" not in by and not any(inst.entities.values()):
                raise ValueError(
                    f"Target {inst.label!r}: {', '.join(sorted(by))} made the "
                    f"part one with a shape that is not of the part.")
            if inst._emptied_by and not inst._shapes:
                raise ValueError(
                    f"Target {inst.label!r}: {inst._emptied_by} left nothing "
                    f"of the part.")

    def _reap_consumed_metadata(self, input_ents: list[DimTag]) -> None:
        """Pop ``model._metadata`` entries for fragment inputs OCC
        consumed, and for the edges and points that went with them.

        The Model-side booleans (``_bool_op``) pop consumed inputs the
        same way; without this a later closed-world
        ``validate_pre_mesh`` fails on the stale keys (e.g. a
        ``g.sections.rect_face`` rectangle consumed by
        ``fragment_pair``).
        """
        meta = self._parent.model._metadata
        if not meta:
            return
        surviving = {
            (int(d), int(t)) for d, t in gmsh.model.getEntities()
        }
        given = {(int(d), int(t)) for d, t in input_ents}
        top = max((d for d, _ in given), default=0)
        for key in list(meta):
            if key not in surviving and (key in given or key[0] < top):
                del meta[key]

    def fragment_all(self, *, dim: int | None = None) -> list[int]:
        """Fragment all entities so interfaces become conformal.

        Updates each Instance.entities in-place with post-fragment tags.

        When the registry holds entities at multiple dimensions (e.g. a
        3D solid foundation plus a 2D shell wall sitting on its top
        face), the OCC fragment call is invoked with the union of all
        present dims so the shell becomes conformal against the volume
        face rather than being silently dropped from the operation.
        Pass ``dim=`` explicitly to restrict fragmentation to a single
        dimension (legacy behaviour).

        Parameters
        ----------
        dim : int, optional
            Target dimension.  When None, auto-detects ALL dimensions
            present in the registry/model (mixed-dim shell-on-solid
            workflows fragment conformally).  When set, only that dim
            participates and the returned list contains tags at that
            dim only.

        Returns
        -------
        list[int]
            Tags of all surviving entities.  When ``dim`` is set the
            list is the surviving tags at that dim only.  When ``dim``
            is None and multiple dims fragment, the list contains the
            tags of the highest dim present so single-dim callers
            (the existing volume-only tests) see the same shape they
            used to.
        """
        # ── Auto-detect dims ────────────────────────────────────────
        # Single-dim mode (legacy or explicit ``dim=``): the OCC
        # fragment call uses entities at one dim only.  Multi-dim
        # mode (auto + multiple dims present): include every dim that
        # is either tracked or present in the model.
        if dim is None:
            present_dims = [d for d in (3, 2, 1) if gmsh.model.getEntities(d)]
            if not present_dims:
                raise RuntimeError("No entities found.")
            return self._fragment_dims(present_dims)
        return self._fragment_dims([dim])

    def _fragment_dims(self, dims: list[int]) -> list[int]:
        """Internal: fragment entities at the given dims as a group.

        Builds an OCC fragment input list spanning every dim, runs the
        op once, and remaps registries on every dim.  ``dims`` is the
        full set of dims to include (e.g. ``[3]`` for legacy single-dim
        or ``[3, 2]`` for shell-on-solid).  Returns surviving tags at
        the highest dim in ``dims`` (matches the legacy single-dim
        return shape; callers that want the full survivor set per dim
        should walk ``gmsh.model.getEntities(d)`` after the call).
        """
        # Collect all entities across all requested dims.
        ents_by_dim: dict[int, list[tuple[int, int]]] = {
            d: list(gmsh.model.getEntities(d)) for d in dims
        }
        all_ents: list[tuple[int, int]] = []
        for d in dims:
            all_ents.extend(ents_by_dim[d])

        # Warn per-dim about untracked entities — keep the existing
        # "not tracked by any part" warning shape so callers depending
        # on it (test_fragment_all_warns_untracked) still trip.
        for d in dims:
            tracked = set()
            for inst in self._instances.values():
                for t in inst.entities.get(d, []):
                    tracked.add(t)
            d_tags = set(t for _, t in ents_by_dim[d])
            orphans = d_tags - tracked
            if orphans:
                warnings.warn(
                    f"{len(orphans)} entities at dim={d} are not tracked "
                    f"by any part (tags: {sorted(orphans)}).  They will "
                    f"participate in fragmentation but won't be remapped.  "
                    f"Use g.parts.register() or g.parts.from_model() to "
                    f"adopt them.",
                    UnregisteredPartEntityWarning,
                    stacklevel=3,
                )

        # Nothing to fragment when fewer than 2 entities total.
        if len(all_ents) < 2:
            return [t for _, t in all_ents]

        obj = [all_ents[0]]
        tool = list(all_ents[1:])
        input_ents = obj + tool

        result, _, _ = fragment(
            self._parent, obj, tool, "g.parts.fragment_all()")

        self._reap_consumed_metadata(input_ents)

        # ADR 0038 §"Tag-collision verifier" — safety-net call site.
        # Today ``fragment_all`` only sees host-side geometry (no
        # composed modules in flight), so the verifier runs with an
        # empty ``module_imports`` mapping and trivially short-circuits
        # via the no-op fast path.  Phase 3 (``g.compose()`` facade,
        # ``src/apeGmsh/mesh/_compose.py``) will populate the
        # reservations + module imports here so the verifier's five
        # checks fire against real merge data.  Leaving the call wired
        # now keeps the integration point obvious and exercises the
        # import path so a misnamed verifier surfaces at every
        # fragment instead of only at the first compose call.
        from ._tag_collision_verifier import tag_collision_verify
        tag_collision_verify(
            reservations=(),
            host_pg_names=(),
            module_imports={},
        )

        # Return surviving tags at the highest requested dim.  When
        # the caller passed multiple dims (shell-on-solid), the highest
        # dim is the most "complete" answer; lower-dim survivors are
        # reachable through ``gmsh.model.getEntities(d)`` directly.
        top_dim = max(dims)
        return [t for d, t in result if d == top_dim]

    def fragment_pair(
        self,
        label_a: str,
        label_b: str,
        *,
        dim: int | None = None,
    ) -> list[int]:
        """Fragment two instances against each other.

        Supports cross-dimensional pairs — e.g. a 2D shell wall placed
        against a 3D solid foundation's top face.  When the two
        instances live at different dimensions and ``dim`` is None,
        every entity at every dim each Part owns is included in a
        single OCC fragment call so the shell becomes conformal at the
        volume-face interface.  Passing ``dim=`` explicitly restricts
        the operation to that single dimension (legacy behaviour) and
        raises ``RuntimeError`` if the requested dim is missing from
        either Part.

        Returns
        -------
        list[int]
            Surviving entity tags at the highest dimension that
            participated in the operation.
        """
        inst_a = self._instances[label_a]
        inst_b = self._instances[label_b]
        self._refuse_emptied(inst_a, inst_b)

        if dim is not None:
            # Legacy explicit-dim path: both Parts must own entities
            # at the requested dim.
            if dim not in inst_a.entities or dim not in inst_b.entities:
                raise RuntimeError(
                    f"Part '{label_a}' or '{label_b}' has no entities "
                    f"at dim={dim}."
                )
            obj = [(dim, t) for t in inst_a.entities.get(dim, [])]
            tool = [(dim, t) for t in inst_b.entities.get(dim, [])]
        else:
            # Auto-dim path: include every dim each Part owns.  Shells
            # against volumes (dim 2 vs 3) now go through OCC as a
            # single mixed-dim fragment call — OCC supports mixed-dim
            # objects/tools and will produce conformal fragments.
            a_dims = {d for d, ts in inst_a.entities.items() if ts}
            b_dims = {d for d, ts in inst_b.entities.items() if ts}
            if not a_dims:
                raise RuntimeError(
                    f"Part '{label_a}' has no entities to fragment."
                )
            if not b_dims:
                raise RuntimeError(
                    f"Part '{label_b}' has no entities to fragment."
                )
            obj = [
                (d, t) for d in sorted(a_dims)
                for t in inst_a.entities.get(d, [])
            ]
            tool = [
                (d, t) for d in sorted(b_dims)
                for t in inst_b.entities.get(d, [])
            ]

        input_ents = obj + tool

        result, _, _ = fragment(
            self._parent, obj, tool, "g.parts.fragment_pair()")

        self._reap_consumed_metadata(input_ents)

        # Return surviving tags at the highest dim that participated
        # so single-dim callers keep their existing result shape.
        if not input_ents:
            return []
        top_dim = max(d for d, _ in input_ents)
        return [t for d, t in result if d == top_dim]

    def fuse_group(
        self,
        labels: list[str],
        *,
        label: str | None = None,
        dim: int | None = None,
        properties: dict | None = None,
    ) -> "Instance":
        """Fuse multiple instances into a single new instance.

        Calls ``gmsh.model.occ.fuse()`` on the entities of the listed
        instances at the target dimension.  Internal interfaces vanish,
        the surviving entities are stored under a new instance, and the
        old instances are removed from the registry.

        Parameters
        ----------
        labels : list of str
            Existing instance labels to fuse (minimum 2).
        label : str, optional
            Name for the resulting instance.  Defaults to the first
            label in the list (the "survivor").
        dim : int, optional
            Target dimension.  Auto-detects highest common dimension
            across all listed instances if None.
        properties : dict, optional
            Metadata for the new instance.  Inherits from the first
            label if None.

        Returns
        -------
        Instance
            The new fused instance.
        """
        from ._parts_registry import Instance

        # ── Validate input ──────────────────────────────────────────
        if len(labels) < 2:
            raise ValueError(
                f"fuse_group requires at least 2 labels, got {len(labels)}."
            )
        if len(set(labels)) != len(labels):
            raise ValueError(f"fuse_group: duplicate labels in {labels}.")
        for lbl in labels:
            if lbl not in self._instances:
                raise ValueError(f"No part '{lbl}'.")

        new_label = label if label is not None else labels[0]
        if new_label in self._instances and new_label not in labels:
            raise ValueError(
                f"Part label '{new_label}' already exists "
                f"and is not in the fuse list."
            )

        instances = [self._instances[lbl] for lbl in labels]
        self._refuse_emptied(*instances)

        # ── Auto-detect common dimension ────────────────────────────
        if dim is None:
            for d in (3, 2, 1):
                if all(d in inst.entities and inst.entities[d]
                       for inst in instances):
                    dim = d
                    break
            else:
                raise RuntimeError(
                    f"No common dimension across instances {labels}."
                )

        # ── Collect entities ────────────────────────────────────────
        obj_inst = instances[0]
        tool_insts = instances[1:]

        obj = [(dim, t) for t in obj_inst.entities.get(dim, [])]
        tool_dt: list[tuple[int, int]] = []
        for tool_inst in tool_insts:
            tool_dt.extend((dim, t) for t in tool_inst.entities.get(dim, []))

        if not obj or not tool_dt:
            raise RuntimeError(
                f"fuse_group: no entities at dim={dim} in one of {labels}."
            )

        # ── OCC fuse ────────────────────────────────────────────────
        result, _, _ = combine(
            self._parent, "fuse", obj, tool_dt, "g.parts.fuse_group()")
        self._reap_consumed_metadata([*obj, *tool_dt])
        dims = {d for inst in instances for d, ts in inst.entities.items() if ts}

        # ── Drop old instances from registry ────────────────────────
        for lbl in labels:
            del self._instances[lbl]

        # ── Build new instance ──────────────────────────────────────
        new_entities: dict[int, list[int]] = {}
        for d, t in sorted(closure(result), reverse=True):
            if d in dims:
                new_entities.setdefault(d, []).append(t)

        new_props = (
            dict(properties) if properties is not None
            else dict(obj_inst.properties)
        )

        inst = Instance(
            label=new_label,
            part_name=new_label,
            entities=new_entities,
            properties=new_props,
            bbox=self._compute_bbox(result),
        )
        return self._register_instance(inst)
