"""Fragmentation mixin for PartsRegistry — fragment_all, fragment_pair, fuse_group."""
from __future__ import annotations

import itertools
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterable, Iterator, Sequence

import gmsh
import numpy as np

from ._shape_map import fragment
from .Labels import pg_preserved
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

@dataclass(eq=False)
class _Form:
    """Size and place of an OCC entity."""
    size: float             # volume, area or length; 1 for a point
    centre: np.ndarray
    box: np.ndarray

    @classmethod
    def of(cls, dim: int, tag: int) -> "_Form":
        occ = gmsh.model.occ
        box = np.array(occ.getBoundingBox(dim, tag))
        if dim == 0:
            return cls(1., (box[:3] + box[3:]) / 2, box)
        # OCC gives a negative volume for a solid that is inside out
        return cls(abs(occ.getMass(dim, tag)),
                   np.array(occ.getCenterOfMass(dim, tag)), box)

    @property
    def _tol(self) -> float:
        return float(1e-4 * np.linalg.norm(self.box[3:] - self.box[:3])
                     + 1e-9 * np.abs(self.box).max() + 1e-6)

    def same(self, other: "_Form") -> bool:
        return bool(
            abs(self.size - other.size) <= 1e-4 * self.size
            and np.abs(self.centre - other.centre).max() <= self._tol
            and np.abs(self.box - other.box).max() <= self._tol)

    def holds(self, other: "_Form") -> bool:
        """Whether the box of *other* is in its box."""
        return bool((other.box[:3] >= self.box[:3] - self._tol).all()
                    and (other.box[3:] <= self.box[3:] + self._tol).all())


class _Entities:
    """The entities of the model, each read once."""

    def __init__(self) -> None:
        self._occ: dict[DimTag, _Form | None] = dict.fromkeys(
            gmsh.model.occ.getEntities())
        self._all: set[DimTag] | None = None

    def form(self, entity: DimTag) -> _Form | None:
        """None for an entity that the OCC kernel does not have."""
        if entity not in self._occ:
            return None
        form = self._occ[entity]
        if form is None:
            form = self._occ[entity] = _Form.of(*entity)
        return form

    def __contains__(self, entity: DimTag) -> bool:
        if self._all is None:
            self._all = {*self._occ, *gmsh.model.getEntities()}
        return entity in self._all

    def has(self, shape: "_Shape") -> bool:
        """Whether *shape* is there, as it was recorded."""
        now = self.form(shape.entity)
        if shape.form is not None:
            return now is not None and shape.form.same(now)
        return shape.entity in self


@dataclass(eq=False)
class _Shape:
    """An entity that a part is made of, as apeGmsh last knew it."""
    entity: DimTag
    #: None for an entity that the OCC kernel does not have
    form: _Form | None
    #: it was changed, and not by apeGmsh
    lost: bool = False
    #: the operation that replaced it with it is not known what
    replaced_by: str = ""
    #: a point in it, for the fuse that comes
    point: list[float] | None = None
    #: it is only what a removal left of a shape that is gone
    left: bool = False


@dataclass(eq=False)
class _Told:
    """What an operation did: see :func:`parts_told`."""
    result_map: Sequence[Sequence[DimTag]] | None = None
    result: Sequence[DimTag] = ()


@contextmanager
def parts_told(session: Any, inputs: Iterable[DimTag], by: str,
               op: str = "fragment") -> Iterator[_Told]:
    """Tell ``g.parts`` what an operation on *inputs* does to its parts.

    Every operation that replaces, deletes or moves entities runs in one of
    these, except those of :func:`._shape_map.fragment`, which tells them
    itself.  *by* names it in the messages.  *op* is

    * ``"fragment"``, ``"cut"``, ``"intersect"``, ``"fuse"``: put the map that
      Gmsh returns in ``told.result_map``, and for a fuse its entities in
      ``told.result``;
    * ``"remove"``: a removed shape becomes what is left of its boundary;
    * ``"move"``: the entities keep their tags.

    Nothing is told if the operation raises, or puts no map.
    """
    told = _Told()
    parts = getattr(session, "parts", None)
    if parts is None or not parts._instances:
        yield told
        return
    given = [(int(d), int(t)) for d, t in inputs]
    if op in ("fuse", "remove"):    # these read the model below
        gmsh.model.occ.synchronize()
    near = parts._before(given, op)
    sides: dict[DimTag, list[DimTag]] = {}
    before: set[DimTag] = set()
    if op == "remove":
        _read_sides([s.entity for s in near], sides)
        before = set(gmsh.model.occ.getEntities())
    yield told
    if op == "remove":
        there = set(gmsh.model.occ.getEntities())
        given = sorted(before - there)
        told.result_map = [_left_of(e, sides, there) for e in given]
    elif op == "move":
        told.result_map = [[e] for e in given]
    if told.result_map is not None:
        parts._remap_from_result(
            given, told.result_map, result=told.result, by=by, op=op)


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


def _point_in(entity: DimTag, form: _Form) -> list[float] | None:
    """A point in *entity*: its centre, or for a bent one another of its box."""
    grid = itertools.product((.13, .31, .47, .59, .73, .89), repeat=3)
    low, size = form.box[:3], form.box[3:] - form.box[:3]
    for p in itertools.chain([form.centre], (low + size * g for g in grid)):
        if gmsh.model.isInside(*entity, p.tolist()):
            return [float(x) for x in p]
    return None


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
        """Mark the shapes that are not as recorded: something else than
        apeGmsh changed them, whatever now has their tag."""
        model = _Entities()
        for inst in self._instances.values():
            for s in inst._shapes:
                s.lost = s.lost or not (s.replaced_by or model.has(s))

    def _follow(self, became: "Became", by: str) -> None:
        """Give every part what a fragment made of its shapes."""
        model = _Entities()
        for inst in self._instances.values():
            held = [(d, t) for d, ts in inst.entities.items() for t in ts]
            shapes: dict[Any, _Shape] = {}
            for s in inst._shapes:
                now = [s]
                if s.entity in became and not (s.lost or s.replaced_by):
                    # A shape that the call keeps is of the part, and so are
                    # its pieces.
                    kept = s.entity in became.kept and model.has(s)
                    now = [s] * kept + [
                        _Shape(e, model.form(e), left=s.left)
                        for e in became.of([s.entity], held)]
                for n in now:
                    first = shapes.setdefault(
                        (n.entity, bool(n.lost or n.replaced_by)), n)
                    first.left = first.left and n.left
            if inst._shapes and not shapes:
                inst._emptied_by = by
            inst._shapes = list(shapes.values())
            if any(e in became for e in held):
                new = [e for e in became.of(held) if e in model]
                for d in inst.entities:
                    inst.entities[d] = sorted(t for k, t in new if k == d)

    def _before(self, inputs: list[DimTag], op: str) -> list[_Shape]:
        """The shapes that an operation on *inputs* can change.

        One that is not as recorded was changed by something else before: it is
        lost, whatever now has its tag.
        """
        if op == "remove":
            from ._model_boolean import _boundary_closure
            reach = _boundary_closure(inputs)
        else:
            reach = set(inputs)
        top = 0 if op == "remove" else max((d for d, _ in inputs), default=0)
        near = [s for inst in self._instances.values() for s in inst._shapes
                if not (s.lost or s.replaced_by)
                and (s.entity in reach or s.entity[0] < top)]
        model = _Entities()
        for s in near:
            s.lost = not model.has(s)
        if op == "fuse":
            for s in near:
                if s.entity in reach and s.form is not None and not s.lost:
                    s.point = _point_in(s.entity, s.form)
        return [s for s in near if not s.lost]

    def _remap_from_result(
        self,
        input_ents: list[DimTag],
        result_map: Sequence[Sequence[DimTag]],
        *,
        result: Sequence[DimTag] = (),
        by: str = "a boolean",
        op: str = "fragment",
    ) -> None:
        """Give every part what an operation made of its entities.

        ``result_map[i]`` is what became of ``input_ents[i]``.  It counts in
        the same dimension only, so that a surface does not become part of a
        solid; except after a removal, where the sides of a solid take its
        place.  This rewrites ``Instance.entities`` and the shapes that the
        part is made of (``PartsRegistry._made_of``).

        An entity that bounds an input is not in the map.  A part that is such
        an entity, as the face of a solid, does not know what became of it.
        """
        if not input_ents or not result_map:    # Gmsh had nothing to do
            return
        model = _Entities()
        table: dict[DimTag, list[DimTag]] = {
            (int(d), int(t)): [
                (int(nd), int(nt)) for nd, nt in new
                if op == "remove" or int(nd) == int(d)]
            for (d, t), new in zip(input_ents, result_map)}
        every = [s for inst in self._instances.values() for s in inst._shapes]
        for s in every:
            if s.entity in table and not s.lost and s.form is not None:
                self._correct(s, table, result, model, op)
        if op == "fuse":
            for e, new in table.items():
                if not new:     # not a shape of a part, or lost
                    new += dict.fromkeys(r for r in result if r[0] == e[0])
        top = max(d for d, _ in table)
        for inst in self._instances.values():
            self._remap_entities(inst.entities, table, op)
            shapes: dict[Any, _Shape] = {}
            for s in inst._shapes:
                became = [s]
                if s.lost or s.replaced_by:
                    pass
                elif s.entity in table:
                    # an operation can keep its inputs
                    kept = [s.entity] if model.has(s) else []
                    became = [_Shape(e, model.form(e),
                                     left=s.left or op == "remove")
                              for e in kept + table[s.entity]]
                elif (op != "remove" and s.entity[0] < top
                        and not model.has(s)):
                    if op == "move" and model.form(s.entity) is not None:
                        # with the solid that it bounds
                        s.form = model.form(s.entity)
                    else:
                        s.replaced_by = by
                for new_shape in became:
                    known = new_shape.lost or new_shape.replaced_by
                    first = shapes.setdefault(
                        (new_shape.entity, bool(known)), new_shape)
                    # drawn too: a slab on a solid that was removed
                    first.left = first.left and new_shape.left
            if op == "remove":
                # what is left of a solid can bound another one of the part
                now = [s for s in shapes.values()
                       if not (s.lost or s.replaced_by)]
                low = ({s.entity for s in now}
                       - set(_top_shapes([s.entity for s in now])))
                shapes = {k: s for k, s in shapes.items()
                          if s not in now or s.entity not in low}
            if inst._shapes and not shapes:
                inst._emptied_by = by
            inst._shapes = list(shapes.values())

    @staticmethod
    def _correct(shape: _Shape, table: dict[DimTag, list[DimTag]],
                 result: Sequence[DimTag], model: _Entities, op: str) -> None:
        """Correct the entry of *shape* in the map that Gmsh gave.

        The map of a fragment is right.  The others can name the tag of an
        input that is gone, because another result has it now, and that of a
        fuse can be empty.
        """
        e, form = shape.entity, shape.form
        now = model.form(e)
        if form is None or op not in ("cut", "intersect", "fuse"):
            return
        if op != "fuse":
            if e in table[e] and now is not None and not form.holds(now):
                table[e].remove(e)
        elif model.has(shape):
            table[e] = [e]
        else:
            every = [(r, f) for r in dict.fromkeys(
                (int(d), int(t)) for d, t in result)
                if r[0] == e[0] and (f := model.form(r))]
            into = [r for r, f in every if f.holds(form)]
            if len(into) > 1 and shape.point is not None:
                gmsh.model.occ.synchronize()
                into = [r for r in into if gmsh.model.isInside(*r, shape.point)]
            # surfaces and curves that are fused can stay apart
            pieces = [(r, f) for r, f in every
                      if r in table[e] and form.holds(f)]
            if abs(sum(f.size for _, f in pieces) - form.size
                   ) <= 1e-4 * form.size:
                into = [r for r, _ in pieces]
            else:
                shape.lost = len(into) != 1
            table[e] = into

    @staticmethod
    def _remap_entities(entities: dict[int, list[int]],
                        table: dict[DimTag, list[DimTag]], op: str) -> None:
        out: dict[int, list[int]] = {}
        for d in sorted(entities, reverse=True):
            out.setdefault(d, [])
            for t in entities[d]:
                for nd, nt in table.get((d, t), [(d, t)]):
                    # what a removal leaves can be in the list already
                    if nd == d or nt not in out.setdefault(nd, []):
                        out[nd].append(nt)
        if op == "remove":
            out = {d: list(dict.fromkeys(ts)) for d, ts in out.items() if ts}
        # A part that remove() left nothing of keeps its list, as a name that
        # the verbs know.  They raise then: see _refuse_emptied().
        if out or op != "remove":
            entities.clear()
            entities.update(out)

    def _refuse_emptied(self, *instances: "Instance") -> None:
        """Raise for a part that an operation left nothing of.  A tag in its
        list can be that of a new shape."""
        for inst in instances:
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

        Updates each Instance.entities in-place with post-fragment tags,
        also those of the faces, edges and points that bound its shapes.
        Physical groups and labels follow their shapes in the same way.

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

        Raises
        ------
        ValueError
            With ``dim``, if one of its shapes lies in or on a body of another
            dimension that the other shapes would divide too, as in
            ``g.model.boolean.fragment()``.  Nothing is changed.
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
        input_ents = obj + tool_dt

        with pg_preserved() as pg, parts_told(
                self._parent, input_ents, "g.parts.fuse_group()",
                "fuse") as told:
            result, result_map = gmsh.model.occ.fuse(
                obj, tool_dt, removeObject=True, removeTool=True,
            )
            gmsh.model.occ.synchronize()
            pg.set_result(input_ents, result_map, absorbed_into_result=True)
            told.result_map, told.result = result_map, result

        # ── Drop old instances from registry ────────────────────────
        for lbl in labels:
            del self._instances[lbl]

        # ── Build new instance ──────────────────────────────────────
        new_entities: dict[int, list[int]] = {}
        for d, t in result:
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
