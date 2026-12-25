"""What a fragment made of every shape, for parts, groups and labels.

Gmsh tells what ``occ.fragment`` made of its inputs, and of nothing else.  The
faces, edges and points of the inputs get new tags too, and a part, a physical
group or a label can name them.  So :func:`fragment` passes to Gmsh, with the
inputs, all that bounds them.  Then the map has every shape, nothing has to be
looked for by its size or place, and the parts and the names take what the map
says.

If the model has no group, no label and no part, the call is the plain one,
unless a shape in it lies in or bounds one that is not in the call.  These two
stay joined, or the call refuses, with or without names.

Words used here: a *side* of a shape is a face, an edge or a point that bounds
it.  A *guest* lies in a face or a solid (its *host*) and does not bound it, as
a bar in a slab after ``fragment_all()``.
"""
from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import gmsh
import numpy as np

from apeGmsh._types import DimTag

from .Labels import _physical_groups_entities, bind_held_labels

#: the hosts of each guest
_Hosts = dict[DimTag, set[DimTag]]


@dataclass(eq=False)
class _Joint:
    """A side that a shape that was cut had with one that was not.  They can
    come apart there, so it can be two things now."""
    cut: set[DimTag]            #: its pieces, on the shape that was cut
    rest: set[DimTag]           #: what it is on the other one
    #: the shapes that it was a side of, and all sides that each of these had
    #: in the dimension of this one
    shapes: dict[DimTag, set[DimTag]]
    cut_shapes: set[DimTag]     #: those of them that were cut
    rest_shapes: set[DimTag]    #: those that were not.  The others are joints.

    def takes_cut(self, name: set[DimTag],
                  taken: dict[DimTag, bool]) -> bool:
        """Whether a name has the pieces: if they are on the shape that the
        name has too, as a part does, or has most of the sides of.  *taken* is
        the answer for the joints of the name that this one can be a side of.
        If that does not tell, the name has the one that did not change."""
        def share(shapes: set[DimTag], cut: bool) -> float:
            return max((
                1. if e in shapes and e in name or taken.get(e) is cut
                else len(sides & name) / len(sides) if e in shapes else 0.
                for e, sides in self.shapes.items()), default=0.)
        return share(self.cut_shapes, True) > share(self.rest_shapes, False)


@dataclass(eq=False)
class Became:
    """What an operation made of the shapes that it took."""
    old: dict[DimTag, set[DimTag]] = field(default_factory=dict)
    joints: dict[DimTag, _Joint] = field(default_factory=dict)
    #: inputs that are still there beside their pieces (``removeObject=False``)
    kept: set[DimTag] = field(default_factory=set)

    def __contains__(self, shape: DimTag) -> bool:
        return shape in self.old or shape in self.joints

    def of(self, shapes: Iterable[DimTag],
           name: Iterable[DimTag] = ()) -> list[DimTag]:
        """What *shapes* are now, each once.

        They have to be all those of one name, because it depends on them which
        side of a joint the name has.  For a part of them, give all as *name*.
        """
        shapes = set(shapes)
        name = shapes.union(name)
        taken: dict[DimTag, bool] = {}
        for e in sorted(name & self.joints.keys(), reverse=True):
            taken[e] = self.joints[e].takes_cut(name, taken)
        out: set[DimTag] = set()
        for e in shapes:
            if e in taken:
                joint = self.joints[e]
                out |= joint.cut if taken[e] else joint.rest
            else:
                out |= self.old.get(e, {e})
        return sorted(out)


# ---------------------------------------------------------------------------
# Reading the model
# ---------------------------------------------------------------------------

def closure(shapes: Iterable[DimTag]) -> set[DimTag]:
    """*shapes*, their sides and their guests, and those of these."""
    out = {(int(d), int(t)) for d, t in shapes}
    front = list(out)
    while front:
        d, t = front.pop()
        if d == 0:
            continue
        low = _sides((d, t))
        if d > 1:
            low |= {(int(k), int(b))
                    for k, b in gmsh.model.mesh.getEmbedded(d, t)}
        front += low - out
        out |= low
    return out


def guests() -> _Hosts:
    """Every guest of the model, with its hosts."""
    hosts: _Hosts = {}
    for d in (2, 3):
        for _, t in gmsh.model.getEntities(d):
            for low, tag in gmsh.model.mesh.getEmbedded(d, t):
                hosts.setdefault((int(low), int(tag)), set()).add((d, int(t)))
    return hosts


def _bounded_by(shape: DimTag) -> list[DimTag]:
    """The shapes that *shape* is a side of."""
    d, t = shape
    return [(d + 1, int(u)) for u in gmsh.model.getAdjacencies(d, t)[0]]


def _sides(shape: DimTag) -> set[DimTag]:
    """The sides of *shape* of the next lower dimension."""
    d, t = shape
    return {(d - 1, int(b)) for b in gmsh.model.getAdjacencies(d, t)[1]}


def _above(shapes: Iterable[DimTag], hosts: _Hosts) -> set[DimTag]:
    """What *shapes* are sides or guests of, and what that is of.  Without
    *shapes*."""
    below = set(shapes)
    out: set[DimTag] = set()
    front = list(below)
    while front:
        e = front.pop()
        for u in (*_bounded_by(e), *hosts.get(e, ())):
            if u not in out:
                out.add(u)
                front.append(u)
    return out - below


def _occ_entities() -> set[DimTag]:
    return {(int(d), int(t)) for d, t in gmsh.model.occ.getEntities()}


def _same_dim(shape: DimTag, image: Iterable[DimTag]) -> set[DimTag]:
    return {(int(d), int(t)) for d, t in image if int(d) == shape[0]}


# ---------------------------------------------------------------------------
# Making Gmsh read what OCC changed
# ---------------------------------------------------------------------------

def _read_again(shapes: set[DimTag]) -> None:
    """Have Gmsh read *shapes* from OCC again.

    ``synchronize()`` reads only the tags that Gmsh does not have.  A shape can
    keep its tag and have other sides than before, and Gmsh then meshes the old
    one, or says "Could not fix wire".  What is read again loses the mesh
    settings that were put on it, so it is only what changed.
    """
    there = shapes.intersection(gmsh.model.getEntities())
    gmsh.model.removeEntities(sorted(there, reverse=True))
    gmsh.model.occ.synchronize()


def _synchronize(shapes: Sequence[DimTag], images: Sequence[Iterable[DimTag]],
                 removed: Iterable[DimTag], hosts: _Hosts) -> None:
    """``synchronize()`` after a fragment of *shapes*, of which *removed* were
    to go."""
    occ = gmsh.model.occ
    now = [_same_dim(e, m) for e, m in zip(shapes, images)]
    there = {(int(d), int(t)) for d, t in gmsh.model.getEntities()}
    # OCC leaves a side that it replaced, if something else still has it.
    left = (set(removed) & _occ_entities()).difference(*now)
    if left:
        occ.remove(sorted(left, reverse=True))
    same = {e for e, m in zip(shapes, now) if m == {e}}
    changed = ({*shapes, *removed} - same) & there
    changed |= _above(changed, hosts)
    kept = {e: closure([e]) for e in same - changed if e[0] > 1}
    low = sorted(e for e in set().union(*now, _occ_entities() - there)
                 if e[0] < 3)
    _read_again(changed)
    # A shape that keeps its tag has changed too if it has a new guest.
    box = np.array([occ.getBoundingBox(*e) for e in low]).reshape(-1, 6)
    changed = set()
    for host, had in kept.items():
        b = np.array(occ.getBoundingBox(*host))
        near = np.flatnonzero(((box[:, :3] >= b[:3] - 1e-6)
                               & (box[:, 3:] <= b[3:] + 1e-6)).all(axis=1))
        if any(low[k][0] < host[0] and low[k] not in had
               and _lies_in(low[k], host) for k in near):
            changed.add(host)
    if changed:
        _read_again(changed | _above(changed, guests()))


def _lies_in(shape: DimTag, host: DimTag) -> bool:
    """Whether *shape*, which is in the box of *host*, lies in it."""
    p = _point_of(shape)
    if p is None:
        return True     # not known: read the host again
    if host[0] == 2:    # isInside() looks along the normal of the face
        at, _ = gmsh.model.getClosestPoint(*host, p)
        if np.abs(at - p).max() > 1e-6:
            return False
    return bool(gmsh.model.isInside(*host, p))


def _point_of(shape: DimTag) -> np.ndarray | None:
    """A point in *shape*, not on its sides."""
    d, t = shape
    if d == 0:
        return np.array(gmsh.model.getValue(0, t, []))
    low, high = gmsh.model.getParametrizationBounds(d, t)
    for f in (.47, .31, .73, .11, .89):
        for g in ((.53, .29, .71, .13, .91) if d == 2 else (f,)):
            at = [a + (b - a) * c for a, b, c in zip(low, high, (f, g))]
            if d == 1 or gmsh.model.isInside(2, t, at, True):
                return np.array(gmsh.model.getValue(d, t, at))
    return None


# ---------------------------------------------------------------------------
# The names
# ---------------------------------------------------------------------------

class _Names:
    """The groups, the labels and the parts, as they are before an operation."""

    def __init__(self, session: Any) -> None:
        bind_held_labels()
        self._groups = {
            pg: (gmsh.model.getPhysicalName(*pg), tags)
            for pg, tags in _physical_groups_entities().items()}
        parts = getattr(session, "parts", None)
        self._parts = parts if parts is not None and parts._instances else None
        #: every shape that one of them has
        self.shapes: set[DimTag] = {
            (d, t) for (d, _), (_, tags) in self._groups.items() for t in tags}
        if self._parts is not None:
            self._parts._mark_lost()
            for inst in self._parts._instances.values():
                self.shapes |= {s.entity for s in inst._shapes}
                self.shapes |= {(d, t) for d, tags in inst.entities.items()
                                for t in tags}

    def __bool__(self) -> bool:
        return bool(self._groups) or self._parts is not None

    def follow(self, became: Became, by: str,
               rebuild: Callable[[], Iterable[str]]) -> None:
        """Give each of them what became of its shapes."""
        if self._parts is not None:
            self._parts._follow(became, by)
        rebuilt = set(rebuild())
        now = _physical_groups_entities()
        stale, again = [], []
        for (dim, pg), (name, tags) in self._groups.items():
            if name in rebuilt:
                continue
            keep = sorted(t for _, t in became.of((dim, t) for t in tags))
            if keep and sorted(now.get((dim, pg), ())) == keep:
                continue
            stale.append((dim, pg))
            if keep:
                again.append((dim, pg, keep, name))
            gone = [t for t in tags if became.old.get((dim, t)) == set()]
            if gone:
                warnings.warn(
                    f"Physical group '{name}' (dim={dim}): {by} left nothing "
                    f"of entity {', '.join(map(str, gone))}"
                    + ("." if keep else ", and the group is now empty."),
                    stacklevel=5)
        if stale:
            gmsh.model.removePhysicalGroups(stale)
        for dim, pg, keep, name in again:
            gmsh.model.setPhysicalName(
                dim, gmsh.model.addPhysicalGroup(dim, keep, pg), name)


# ---------------------------------------------------------------------------
# The operation
# ---------------------------------------------------------------------------

def fragment(
    session: Any, objects: Sequence[DimTag], tools: Sequence[DimTag], by: str,
    *, remove_object: bool = True, remove_tool: bool = True, sync: bool = True,
    slicing: bool = False, rebuild: Callable[[], Iterable[str]] = tuple,
) -> tuple[list[DimTag], list[list[DimTag]], Became]:
    """``occ.fragment``, and the parts, groups and labels follow.

    Returns the result and the map of the inputs as ``occ.fragment`` does, and
    what became of every shape.  *by* names the call in messages.

    *slicing* is for a cut of *objects* by one surface, *tools*.  Then the
    guests of the objects are cut too, named or not, and the surface divides no
    shape that is not in the call.  Without it such a call raises
    ``ValueError`` before anything changes: see :func:`_refuse_to_divide`.

    *rebuild* is called when the parts are right.  It returns the names of
    groups that it made itself, which are then left alone.
    """
    occ = gmsh.model.occ
    given = [(int(d), int(t)) for d, t in (*objects, *tools)]
    names = _Names(session)
    occ.synchronize()
    hosts = guests()
    removed = {*(given[:len(objects)] if remove_object else ()),
               *(given[len(objects):] if remove_tool else ())}
    reach = closure(given)
    # Whether the call has a shape and a side of it, as make_conformal() does.
    with_sides = any(u in reach for e in given for u in _bounded_by(e))

    # What goes: the inputs that are removed, and all in or around them that is
    # of no other shape.
    reach_of_removed = closure(removed)
    goes: set[DimTag] = set()
    for e in sorted(reach, reverse=True):
        if e in removed or (e in reach_of_removed
                            and goes.issuperset(_bounded_by(e))):
            goes.add(e)
    # What has a side or a guest that goes, and is not in the call itself.  It
    # is joined to the pieces after the cut.
    around = (_above(reach_of_removed, hosts) - goes
              if _above(goes, hosts) else set())
    if not (names or around - set(given)):      # no name, nothing to join
        around = set()
        if not slicing:
            result, images = occ.fragment(
                objects, tools, removeObject=remove_object,
                removeTool=remove_tool)
            if with_sides:
                _synchronize(given, images or [[e] for e in given], (), hosts)
            elif sync:
                occ.synchronize()
            return result, images, Became()
    if around and not slicing:
        _refuse_to_divide(
            around - set(given),
            [e for e in given if not _above([e], hosts) - goes],
            reach_of_removed, hosts, by)

    low = reach - set(given)
    # The sides are passed only if it matters what becomes of one, because the
    # tags of the result can depend on them.
    with_sides = with_sides or bool(low & names.shapes)
    if not with_sides:
        low = {e for e in low if slicing and not _bounded_by(e)}

    joints = {}
    for e in low & (reach_of_removed - goes):
        above = {u: {x for x in closure([u]) if x[0] == e[0]}
                 for u in _above([e], hosts)}
        joints[e] = above, goes & set(above), set(above) - reach_of_removed

    # The map is wrong for a shape that comes after one that it is a side of.
    if with_sides:
        first = sorted(low & goes | removed)
    else:
        first = [e for e in dict.fromkeys((
            *given[:len(objects)], *sorted(low & goes), *given[len(objects):]))
            if e in removed or e in low & goes]
    stay = sorted(low - goes | set(given) - removed)
    before = _occ_entities()
    if first:
        _, images = occ.fragment(first, stay, removeTool=False)
    else:
        _, images = occ.fragment(stay, [], removeObject=False)
    inputs = [*first, *stay]
    images = images or [[e] for e in inputs]    # OCC does nothing with one
    if names or around:
        _synchronize(inputs, images, first, hosts)
    else:
        occ.synchronize()

    live = _occ_entities()
    became = Became(kept=set(given) - removed)
    for e, image in zip(inputs, images):
        new = _same_dim(e, image) & live
        if e in joints:
            became.joints[e] = _Joint(new, {e}, *joints[e])
        else:
            became.old[e] = new
    if around:
        if slicing and remove_tool:     # the surface does not cut the hosts
            rest = [n for e in given[len(objects):] for n in became.old[e]
                    if not _bounded_by(n)]
            occ.remove(rest, recursive=True)
            occ.synchronize()
        # A host that lost a guest can have it again, with a new tag.
        back = _occ_entities().difference(before, *became.old.values())
        became = _join(around, became, first, back)
    names.follow(became, by, rebuild)
    images = [sorted(became.old[e]) for e in given]
    return sorted({n for m in images for n in m}), images, became


def _refuse_to_divide(others: set[DimTag], tools: list[DimTag],
                      cut: set[DimTag], hosts: _Hosts, by: str) -> None:
    """Raise if *tools* divide one of *others*, or a side that it has with a
    shape that is neither in *others* nor in the call.

    *others* are not in the call, and have a side or a guest that is cut
    (*cut*).  They would come apart from it, or from their neighbours.  It is
    tried on copies, so the model stays as it is.
    """
    if not tools:
        return
    occ = gmsh.model.occ
    tried = sorted(closure(others) - cut)
    before = _occ_entities()
    _, images = occ.fragment(tried, tools, removeObject=False,
                             removeTool=False)
    occ.remove(sorted(_occ_entities() - before, reverse=True))
    occ.synchronize()
    bad = set()
    for e, image in zip(tried, images):
        new = _same_dim(e, image)
        if len(new) > 1 if e in others else (
                new != {e} and not _above([e], hosts) <= others):
            bad.add(e)
    if bad:
        body = max(others & (bad | _above(bad, hosts)))
        raise ValueError(
            f"{by}: a shape in the call lies in or on {body}, which is not in "
            f"the call and which the other shapes would divide too. Nothing "
            f"was changed. Put {body} in the call as well, or use "
            f"g.model.geometry.slice(), which divides only its targets.")


def _join(around: set[DimTag], became: Became, cut: Iterable[DimTag],
          back: set[DimTag]) -> Became:
    """Join *around* to the pieces of *cut*, and return what became of all."""
    occ = gmsh.model.occ
    before = _occ_entities()
    pieces = {n for e in cut for n in became.old[e]} & before
    inputs = sorted((closure(around) | closure(pieces) | back) & before)
    hosts = guests()
    _, images = occ.fragment(inputs, [])
    images = images or [[e] for e in inputs]
    _synchronize(inputs, images, [*inputs, *cut], hosts)
    live = _occ_entities()
    then = {e: _same_dim(e, m) & live for e, m in zip(inputs, images)}

    def after(new: set[DimTag]) -> set[DimTag]:
        # A piece that was removed before is not in *before*, and its tag can
        # be that of another shape now.
        return set().union(*(then.get(n, {n}) for n in new & before))

    return Became(
        {**then, **{e: after(new) for e, new in became.old.items()}},
        {e: replace(j, cut=after(j.cut), rest=after(j.rest))
         for e, j in became.joints.items()},
        became.kept)
