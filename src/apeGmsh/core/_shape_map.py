"""What an OCC operation made of every shape, for parts, groups and labels.

Gmsh gives the map of an operation for its inputs only.  So the shapes that
matter go into the call too:

* :func:`fragment` passes what bounds the inputs, lower shapes first.  The map
  is then exact in every dimension, and the model is the same.
* :func:`combine` (cut, intersect, fuse) cannot: OCC refuses inputs of mixed
  dimensions there.  It copies the shapes before, and afterwards has OCC
  fragment the copies with the result: what a new shape and an old one have in
  common is what the two maps have in common.
* :func:`moved` walks what bounds a shape before and after, in the same order.

With nothing named and no parts all three only make the call.
"""
from __future__ import annotations

import itertools
import warnings
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import gmsh
import numpy as np

from apeGmsh._types import DimTag

from .Labels import _physical_groups_entities, bind_held_labels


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
        self._others: set[DimTag] | None = None

    def form(self, entity: DimTag) -> _Form | None:
        """None for an entity that the OCC kernel does not have."""
        if entity not in self._occ:
            return None
        form = self._occ[entity]
        if form is None:
            form = self._occ[entity] = _Form.of(*entity)
        return form

    def has(self, shape: "_Shape") -> bool:
        """Whether *shape* is there, as it was recorded."""
        now = self.form(shape.entity)
        if shape.form is not None:
            return now is not None and shape.form.same(now)
        if self._others is None:
            self._others = set(gmsh.model.getEntities())
        return shape.entity in self._others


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
class Became:
    """What became of the shapes that an operation took or that bound them.

    A shape is a set of pieces.  A new shape is what became of old ones if all
    its pieces are of theirs."""
    old: dict[DimTag, set[DimTag]] = field(default_factory=dict)
    new: dict[DimTag, set[DimTag]] = field(default_factory=dict)
    #: the sides are not in the maps
    sides_unknown: bool = False
    #: a side between a shape that changed and one that did not: what it is
    #: on the first and on the second.  ``old`` does not have it.
    between: dict[DimTag, tuple[set[DimTag], set[DimTag]]] = field(
        default_factory=dict)
    #: after a move, when the two sides of *between* are at two places: the
    #: other sides of the shapes that did not move, and what was moved.
    #: Otherwise the two are at one place, and a name must hold it once.
    beyond: set[DimTag] = field(default_factory=set)
    given: set[DimTag] = field(default_factory=set)
    _with: dict[DimTag, set[DimTag]] = field(default_factory=dict)

    def of(self, shapes: Iterable[DimTag]
           ) -> tuple[list[DimTag], list[DimTag], list[DimTag]]:
        """The new shapes, those of *shapes* that left nothing, and those
        that are now one with a shape that is not in *shapes*."""
        if not self._with:
            for n, pieces in self.new.items():
                for p in pieces:
                    self._with.setdefault(p, set()).add(n)
        shapes = list(dict.fromkeys(shapes))
        known = [e for e in shapes if e in self.old]
        out = {e: None for e in shapes
               if e not in self.old and e not in self.between}
        # It goes with the shape that the other sides are of.  Alone it stays,
        # unless it was moved itself.
        beside = not self.beyond.isdisjoint(out)
        for e in shapes:
            if e in self.between:
                on, off = self.between[e]
                mine = known or e in self.given and not beside
                out.update(dict.fromkeys(sorted(
                    (on if mine else set())
                    | (off if beside or not mine else set()))))
        pieces = set().union(*(self.old[e] for e in known))
        fits = {n for p in pieces for n in self._with.get(p, ())
                if self.new[n] <= pieces}
        gone, merged = [], []
        for e in known:
            into = {n for p in self.old[e] for n in self._with.get(p, ())}
            out.update(dict.fromkeys(sorted(into & fits)))
            if into - fits:
                merged.append(e)
            elif not into:
                gone.append(e)
        return list(out), gone, merged


def _point_in(entity: DimTag, form: _Form) -> list[float] | None:
    """A point in *entity*: its centre, or for a bent one another of its box."""
    grid = itertools.product((.13, .31, .47, .59, .73, .89), repeat=3)
    low, size = form.box[:3], form.box[3:] - form.box[:3]
    for p in itertools.chain([form.centre], (low + size * g for g in grid)):
        if gmsh.model.isInside(*entity, p.tolist()):
            return [float(x) for x in p]
    return None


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


def closure(shapes: Iterable[DimTag]) -> set[DimTag]:
    """*shapes*, what bounds them and what lies in them."""
    out = {(int(d), int(t)) for d, t in shapes}
    front = list(out)
    while front:
        d, t = front.pop()
        if d == 0:
            continue
        low = [(d - 1, int(b)) for b in gmsh.model.getAdjacencies(d, t)[1]]
        if d > 1:
            low += [(int(k), int(b))
                    for k, b in gmsh.model.mesh.getEmbedded(d, t)]
        for e in low:
            if e not in out:
                out.add(e)
                front.append(e)
    return out


def _hosts() -> dict[DimTag, set[DimTag]]:
    """The faces and solids that an entity lies in and does not bound, as a
    line in a slab after ``fragment_all()``."""
    hosts: dict[DimTag, set[DimTag]] = {}
    for d in (2, 3):
        for _, t in gmsh.model.getEntities(d):
            for low, tag in gmsh.model.mesh.getEmbedded(d, t):
                hosts.setdefault((int(low), int(tag)), set()).add((d, int(t)))
    return hosts


def _above(shapes: Iterable[DimTag]) -> set[DimTag]:
    """What *shapes* bound or lie in, and what that bounds or lies in."""
    hosts = _hosts()
    below = set(shapes)
    out: set[DimTag] = set()
    front = list(below)
    while front:
        d, t = e = front.pop()
        for u in [*((d + 1, int(k)) for k in
                    gmsh.model.getAdjacencies(d, t)[0]), *hosts.get(e, ())]:
            if u not in out:
                out.add(u)
                front.append(u)
    return out - below


def _refuse_across(whole: set[DimTag], tools: list[DimTag],
                   ours: set[DimTag], by: str) -> None:
    """Raise if *tools* divide a shape of *whole*, which is not cut, or change
    a side that it has with one that is not in *whole*.  The model stays."""
    occ = gmsh.model.occ
    if not tools:
        return
    low = sorted(closure(whole) - ours)
    before = set(occ.getEntities())
    _, images = occ.fragment(low, tools, removeObject=False, removeTool=False)
    now = {e: {(int(d), int(t)) for d, t in m if d == e[0]}
           for e, m in zip(low, images)}
    occ.remove(sorted(set(occ.getEntities()) - before, reverse=True))
    occ.synchronize()
    bad = [e for e, m in now.items() if m != {e} and (
        len(m) > 1 if e in whole else not _above([e]) <= whole)]
    if bad:
        body = max(whole & (_above(bad) | set(bad)))
        raise ValueError(
            f"{by}: a shape in the call lies in or on {body}, which is not in "
            f"it and which the other shapes would cut too.  Give {body} as "
            f"well, or use g.model.geometry.slice(): it cuts only its targets.")


def _clear(shapes: Sequence[DimTag], images: Sequence[Sequence[DimTag]],
           gone: Iterable[DimTag]) -> None:
    """After a fragment of *shapes*: remove those of *gone* that OCC replaced
    and Gmsh still has, and have ``synchronize()`` read what changed again.
    An entity whose tag stays is not read again by itself, and the old one does
    not fit the new model: ``Could not fix wire``.  One that did not change
    keeps the mesh settings that it has."""
    occ = gmsh.model.occ
    new = [{(int(d), int(t)) for d, t in m} for m in images]
    left = set(gone).intersection(occ.getEntities()).difference(*new)
    if left:
        occ.remove(sorted(left, reverse=True))
    same = {e for e, m in zip(shapes, new) if m == {e}}
    there = set(gmsh.model.getEntities())
    changed = ({*shapes, *gone} - same) & there
    # A shape that now lies in another one changes it, and both keep their tag.
    low = sorted(e for e in set(occ.getEntities()).difference(there).union(
        *new) if e[0] < 3)
    box = np.array([occ.getBoundingBox(*e) for e in low]).reshape(-1, 6)
    for e in same - changed:
        if e[0] > 1:
            b = np.array(occ.getBoundingBox(*e))
            within = ((box[:, :3] >= b[:3] - 1e-6)
                      & (box[:, 3:] <= b[3:] + 1e-6)).all(axis=1)
            if {low[k] for k in np.flatnonzero(within)
                    if low[k][0] < e[0]} - closure([e]):
                changed.add(e)
    _read_again(changed | _above(changed))
    occ.synchronize()


def _read_again(shapes: Iterable[DimTag]) -> None:
    """Have ``synchronize()`` read *shapes* from OCC again: see :func:`_clear`."""
    there = set(gmsh.model.getEntities())
    gmsh.model.removeEntities(sorted(there.intersection(shapes), reverse=True))


class _Names:
    """The groups, the labels and the parts before an operation."""

    def __init__(self, session: Any, parts: bool = True) -> None:
        bind_held_labels()
        self.groups = {
            pg: (gmsh.model.getPhysicalName(*pg), tags)
            for pg, tags in _physical_groups_entities().items()}
        reg = getattr(session, "parts", None) if parts else None
        self.parts = reg if reg is not None and reg._instances else None
        self.shapes = {(d, t) for (d, _), (_, tags) in self.groups.items()
                       for t in tags}
        self.held: set[DimTag] = set()
        if self.parts is not None:
            for inst in self.parts._instances.values():
                self.shapes |= {s.entity for s in inst._shapes}
                self.held |= {(d, t) for d, ts in inst.entities.items()
                              for t in ts}
            self.parts._mark_lost()

    def __bool__(self) -> bool:
        return bool(self.groups) or self.parts is not None

    def follow(self, became: Became, by: str,
               skip: Iterable[str] = ()) -> None:
        """Give every group and label what became of its shapes."""
        now = _physical_groups_entities()
        stale, again = [], []
        for (dim, pg), (name, tags) in self.groups.items():
            if name in skip:
                continue
            new, gone, merged = became.of((dim, t) for t in tags)
            keep = sorted(t for _, t in new)
            for es, what in ((gone, "was consumed by the boolean operation"),
                             (merged, "is now one with an entity that is not "
                                      "in the group")):
                if es:
                    warnings.warn(
                        f"Physical group '{name}' (dim={dim}): entity "
                        f"{', '.join(str(t) for _, t in es)} {what} ({by}).",
                        stacklevel=4)
            if keep and sorted(now.get((dim, pg), ())) == keep:
                continue
            stale.append((dim, pg))
            if keep:
                again.append((dim, pg, keep, name))
            elif tags:
                warnings.warn(
                    f"Physical group '{name}' (dim={dim}) is now empty: "
                    f"{by} left nothing of it.", stacklevel=4)
        if stale:
            gmsh.model.removePhysicalGroups(stale)
        for dim, pg, keep, name in again:
            gmsh.model.setPhysicalName(
                dim, gmsh.model.addPhysicalGroup(dim, keep, pg), name)


def fragment(
    session: Any, objects: Sequence[DimTag], tools: Sequence[DimTag], by: str,
    *, remove_object: bool = True, remove_tool: bool = True,
    sync: bool = True, inside: bool = False, skip: Callable = tuple,
) -> tuple[list[DimTag], list[list[DimTag]], Became]:
    """``occ.fragment``: its result, its map for the inputs, and what became
    of everything.  With *inside*, what lies in the inputs is cut too."""
    occ = gmsh.model.occ
    given = [(int(d), int(t)) for d, t in (*objects, *tools)]
    names = _Names(session)
    if not (names or inside):
        result, images = occ.fragment(
            objects, tools, removeObject=remove_object, removeTool=remove_tool)
        if sync:
            occ.synchronize()
        return result, images, Became()

    occ.synchronize()
    removed = {*(given[:len(objects)] if remove_object else ()),
               *(given[len(objects):] if remove_tool else ())}
    reach = closure(given)
    low = reach - set(given)
    whole = (low & (names.shapes | names.held)
             or any((d + 1, int(u)) in reach for d, t in given
                    for u in gmsh.model.getAdjacencies(d, t)[0]))
    if not whole:
        low = {e for e in low
               if inside and not len(gmsh.model.getAdjacencies(*e)[0])}
    # What bounds a shape that is not cut stays, and the pieces come beside it.
    ours = closure(removed)
    own: set[DimTag] = set()
    uppers: dict[DimTag, list[DimTag]] = {}
    for e in sorted(reach, reverse=True):
        uppers[e] = [(e[0] + 1, int(u)) for u in
                     gmsh.model.getAdjacencies(*e)[0]]
        if e in removed or e in ours and own.issuperset(uppers[e]):
            own.add(e)
    # What an input lies in or bounds, and is not cut, is joined again after it.
    around = _above(ours) - own if names and _above(own) else set()
    if around and not inside:
        _refuse_across(around - set(given), [
            e for e in given if not _above([e]) - own], ours, by)
    # A shape must come before those that it bounds, or its map is wrong.
    out = (sorted((low & own) | removed) if whole else list(dict.fromkeys(
        e for e in (*given[:len(objects)], *sorted(low & own),
                    *given[len(objects):]) if e in removed or e in low & own)))
    stay = sorted((low - own) | (set(given) - removed))
    before = set(occ.getEntities())
    if out:
        result, images = occ.fragment(out, stay, removeTool=False)
    else:
        result, images = occ.fragment(stay, [], removeObject=False)
    if not images:      # one shape alone: OCC did nothing
        result = [*out, *stay]
        images = [[e] for e in result]
    if names:
        _clear([*out, *stay], images, out)
    else:
        occ.synchronize()
    live = set(occ.getEntities())
    became = Became()
    sides = (low - own) & ours
    for e, image in zip([*out, *stay], images):
        new = {(int(d), int(t)) for d, t in image if d == e[0]} & live
        if e in sides:
            became.between[e] = new, {e}
            continue
        if e in stay:       # an operation can keep its inputs
            new.add(e)
        became.old[e] = new
        became.new.update((n, {n}) for n in new)
    if around:
        if inside:      # the cutting plane does not cut them
            loose = {n for e in given[len(objects):] for n in became.old[e]
                     if not len(gmsh.model.getAdjacencies(*n)[0])}
            occ.remove(sorted(loose), recursive=True)
            occ.synchronize()
        # A host brings the shapes that lay in it back, with new tags
        back = set(occ.getEntities()).difference(before, *became.old.values())
        became = _join(around, became, set(out), back)
    mapped = [sorted(became.old[e]) for e in given]
    given_images = {n for m in mapped for n in m}
    result = [e for e in dict.fromkeys(map(tuple, result)) if e in live] \
        if not around else sorted(given_images)
    low_new = {n for e in low for n in became.old.get(e, ())} - given_images
    low_new |= {n for on, _ in became.between.values() for n in on}
    result = [e for e in result if e not in low_new]
    _tell(session, names, became, by, skip)
    return result, mapped, became


def _join(whole: set[DimTag], became: Became, cut: set[DimTag],
          back: set[DimTag]) -> Became:
    """Cut the hosts by the pieces of what lay in them."""
    occ = gmsh.model.occ
    live = set(occ.getEntities())
    pieces = {n for e in cut for n in became.old[e]} & live
    inputs = sorted((closure(whole) | closure(pieces) | back) & live)
    _, images = occ.fragment(inputs, [])
    images = images or [[e] for e in inputs]
    _clear(inputs, images, [*inputs, *cut])
    live = set(occ.getEntities())
    then = {e: {(int(d), int(t)) for d, t in m if d == e[0]} & live
            for e, m in zip(inputs, images)}

    def after(new: set[DimTag]) -> set[DimTag]:
        return set().union(*(then.get(n, {n}) for n in new)) & live

    out = Became({e: after(new) for e, new in became.old.items()},
                 between={e: (after(on), after(off))
                          for e, (on, off) in became.between.items()})
    for e, new in then.items():
        out.old.setdefault(e, new)
    for new in out.old.values():
        out.new.update((n, {n}) for n in new)
    return out


def combine(
    session: Any, op: str, objects: Sequence[DimTag], tools: Sequence[DimTag],
    by: str, *, remove_object: bool = True, remove_tool: bool = True,
    sync: bool = True, skip: Callable = tuple,
) -> tuple[list[DimTag], list[list[DimTag]], Became]:
    """``occ.cut``, ``occ.intersect`` or ``occ.fuse``, as :func:`fragment`."""
    occ = gmsh.model.occ
    given = [(int(d), int(t)) for d, t in (*objects, *tools)]
    names = _Names(session)
    if not names:
        result, images = getattr(occ, op)(
            objects, tools, removeObject=remove_object, removeTool=remove_tool)
        if sync:
            occ.synchronize()
        return result, images, Became()

    occ.synchronize()
    reach = closure(given)
    for e in names.shapes & {
            *(given[:len(objects)] if remove_object else ()),
            *(given[len(objects):] if remove_tool else ())}:
        whole = _above([e]) - set(given)
        if whole:       # its name would have to be at two places
            raise ValueError(
                f"{by}: {e} lies in or on {max(whole)}, which would keep it "
                f"as it was.  Do this before the two are joined "
                f"(g.parts.fragment_all(), g.model.boolean.fragment()).")
    beside = closure(_above(reach))
    # Not the inputs: a copy of a solid would give other numbers to the new ones
    ask = (names.shapes & reach) - set(given)
    of_tools = closure(given[len(objects):]) & ask if op == "cut" else set()
    if of_tools:
        ask |= closure(given[:len(objects)]) - set(given)
    # The pole of a cone is a curve without length, and has no copy.
    poles = {e: _Form.of(*e).centre for e in ask
             if e[0] == 1 and occ.getMass(*e) < 1e-9}
    ask = sorted(ask.difference(poles))
    shapes = [_Shape(e, form := _Form.of(*e), point=(
        _point_in(e, form) if op == "fuse" else None)) for e in given]
    copies = {}
    for d in range(4):      # of several dimensions it gives the highest only
        same = [e for e in ask if e[0] == d]
        copies.update(zip(same, occ.copy(same) if same else (), strict=True))
    result, images = getattr(occ, op)(
        objects, tools, removeObject=remove_object, removeTool=remove_tool)
    if beyond := _above(given):     # they still have the input as it was
        _read_again(beyond.union(given))
    occ.synchronize()
    live = set(gmsh.model.occ.getEntities())
    became = Became(dict.fromkeys(reach, set()), sides_unknown=True)
    made = closure(result) if result else set()
    keep = closure([*(() if remove_object else given[:len(objects)]),
                    *(() if remove_tool else given[len(objects):])])
    for d in range(3):
        olds = [e for e in ask if e[0] == d]
        news = sorted(e for e in made if e[0] == d)
        if olds and news:
            _, common = occ.fragment([copies[e] for e in olds], news,
                                     removeObject=False, removeTool=False)
            common = [{(int(k), int(t)) for k, t in m if k == d}
                      for m in common]
            became.old.update(zip(olds, common))
            became.new.update(zip(news, common[len(olds):]))
    for e, at in poles.items():
        became.old[e] = {n for n in made if n[0] == 1 and occ.getMass(*n)
                         < 1e-9 and np.allclose(_Form.of(*n).centre, at)}
        became.new.update((n, {n}) for n in became.old[e])
    # A tool gives a cut new sides, and not those that were there before.
    ours = [became.old[e] for e in ask if e not in of_tools]
    for e in of_tools:
        became.old[e] = became.old[e].difference(*ours)
    scratch = sorted(set(occ.getEntities()) - (live - closure(copies.values())))
    occ.remove(scratch[::-1])
    occ.synchronize()
    table = {e: list(dict.fromkeys(
        (int(d), int(t)) for d, t in m if d == e[0] and (d, t) in live))
        for e, m in zip(given, images)}
    if op == "cut" and remove_tool:     # nothing of a tool is in the result
        table.update((e, []) for e in given[len(objects):])
    model = _Entities()
    for s in shapes:
        _correct(s, table, result, model, op)
    for e, new in table.items():
        became.old[e] = set(new)
        became.new.update((n, {n}) for n in new)
    for e in keep & {*ask, *given}:     # an operation can keep its inputs
        own = became.new.setdefault(e, {e})
        # the names of a kept tool stay on it, not on the wall that it left
        became.old[e] = own if e in of_tools else became.old[e] | own
    # What is there and not in the result: a bar that lay in a solid, which OCC
    # leaves beside its pieces, or a side of a shape that was not in the call.
    rest = (reach & live) - made - keep - set(given)
    pieces = set().union(*(became.new.get(n, ()) for n in made))
    occ.remove(sorted(e for e in rest - beside if became.old[e] & pieces),
               recursive=True)
    occ.synchronize()
    for e in (rest - beside).intersection(occ.getEntities()):
        became.old[e] = became.new[e] = {e}
    became.between = {e: (set(became.of([e])[0]), {e}) for e in rest & beside}
    for e in became.between:
        del became.old[e]
    mapped = [table[e] for e in given]
    _tell(session, names, became, by, skip)
    return result, mapped, became


def _in_order(shape: DimTag) -> list[tuple[DimTag, int]]:
    """What bounds *shape* and lies in it, as Gmsh lists it, and how many
    sides each has."""
    d, t = shape
    sides = [] if d == 0 else [
        (int(k), abs(int(b))) for k, b in gmsh.model.getBoundary(
            [shape], combined=False, oriented=False)]
    if d > 1:
        sides += [(int(k), int(b))
                  for k, b in gmsh.model.mesh.getEmbedded(d, t)]
    return [(shape, len(sides)), *(e for side in sides
                                   for e in _in_order(side))]


@contextmanager
def moved(session: Any, inputs: Sequence[DimTag], by: str
          ) -> Iterator[Sequence[DimTag]]:
    """An operation that gives what bounds *inputs* and lies in them new tags.
    An input that bounds or lies in another one can get a new tag too.

    Gives the inputs in the order that Gmsh needs: after a solid and then a
    bar in it, ``synchronize()`` can fail with ``Could not fix wire``."""
    names = _Names(session)
    if not names:
        yield inputs
        return
    gmsh.model.occ.synchronize()
    given = {(int(d), int(t)) for d, t in inputs}
    # Gmsh can list the sides from another one than OCC, or have an embedding
    # that only the mesh has, and that does not move: OCC decides.
    ours = closure(given)
    _read_again(ours | _above(ours))
    gmsh.model.occ.synchronize()
    ours = closure(given)
    near = _above(ours)             # what shares a side with them
    others = closure(near)
    # The highest ones keep their tags: the rest is reached through them.
    of_given = set().union(*(closure([e]) - {e} for e in given))
    of_near = set().union(*(closure([e]) - {e} for e in near))
    before = {e: _in_order(e) for e in (given - of_given) | (near - of_near)}
    _read_again(ours | near)
    try:
        yield sorted(given)
    finally:
        gmsh.model.occ.synchronize()
    on: dict[DimTag, set[DimTag]] = {}
    off: dict[DimTag, set[DimTag]] = {}
    for e, sides in before.items():
        for (a, n), (b, m) in zip(sides, _in_order(e), strict=True):
            if n != m:
                raise RuntimeError(f"{by}: {e} has other sides now.")
            (on if e in given else off).setdefault(a, set()).add(b)
    became = Became({e: n for e, n in on.items() if e not in others},
                    between={e: (on[e], off[e]) for e in on if e in others},
                    beyond=others - ours, given=given)
    # those of a neighbour have new tags too
    became.old.update((e, n) for e, n in off.items() if e not in on
                      and n != {e})
    became.new = {n: {n} for new in became.old.values() for n in new}
    _tell(session, names, became, by)


@contextmanager
def same_tags(session: Any) -> Iterator[None]:
    """For a copy or an extrusion: ``synchronize()`` empties the groups."""
    names = _Names(session, parts=False)
    yield
    names.follow(Became(), "the operation")


def replaced(session: Any, old: DimTag, new: Sequence[DimTag],
             by: str) -> None:
    """Tell the parts that *new* was drawn in the place of *old*."""
    parts = getattr(session, "parts", None)
    if parts is not None and parts._instances:
        parts._follow(Became({old: set(new)}, {n: {n} for n in new}), by)


def _tell(session: Any, names: _Names, became: Became, by: str,
          skip: Callable = tuple) -> None:
    if names.parts is not None:
        names.parts._follow(became, by)
    names.follow(became, by, skip())
