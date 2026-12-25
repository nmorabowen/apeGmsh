"""Topology-driven sweep that removes orphan dim<=2 geometry left
behind by OCC boolean / fragment / cut operations.

Two sweeps:

* :func:`sweep_dangling` looks at the whole model.  A dim<=2 entity
  stays IFF it bounds a registered dim=3 volume at some depth OR is
  user-intentional (:func:`_user_intentional`).  It runs when the user
  asks for it: :meth:`_Geometry.remove_orphans` and
  :meth:`_Boolean.fragment` with ``cleanup_free=True``.
* :func:`sweep_cut` looks only at what a cut made
  (:meth:`_Geometry.slice`, :meth:`_Geometry.cut_by_surface`): the rest
  of its tool, and curves and points on top of others.  A cut must not
  delete a shape that was in the model before it (#3552).

Both reap stale ``_metadata`` keys whose tags no longer exist in OCC.

This module owns no public API on its own — :meth:`_Geometry.find_orphans`
/ :meth:`_Geometry.remove_orphans` / :meth:`_Geometry.validate_pre_mesh`
are the user-facing surface; the bool / cut ops call this internally.
"""
from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Iterable, Sequence

import gmsh

from .Labels import (
    _physical_groups_entities, bind_held_labels, cleanup_label_pgs)
from ._parts_fragmentation import (
    PartShapeChangedWarning, _Entities, _Form, parts_told)

if TYPE_CHECKING:
    from .Model import Model


DimTag = tuple[int, int]


def _gather_keep_set(model: "Model") -> set[DimTag]:
    """Return every dimtag that the sweep must preserve.

    Two protection seeds:

    1. **Every registered volume** plus its full boundary closure
       (surfaces → curves → points).  Volumes are always kept; the
       sweep is dim<=2 only.
    2. **Every user-intentional non-volume entity** (in
       ``model._metadata`` or carrying a label) plus its own boundary
       closure.  This is what protects standalone embedded shells
       and pure 2D meshable surfaces — their boundary curves and
       points bound no volume, but they bound a user-intentional
       surface, which is the same load-bearing semantics.

    ``gmsh.model.getBoundary(..., recursive=True)`` returns ONLY the
    leaf points, not the intermediate surfaces/curves — so the walk
    is done explicitly dim-by-dim with ``recursive=False``.
    """
    keep: set[DimTag] = set()
    of_parts = _part_shapes(model, find=True)

    # Seed: every volume + every user-intentional non-volume.
    seed_by_dim: dict[int, list[int]] = {0: [], 1: [], 2: [], 3: []}
    for _, v in gmsh.model.getEntities(3):
        seed_by_dim[3].append(int(v))
        keep.add((3, int(v)))
    for d in (2, 1, 0):
        for _, t in gmsh.model.getEntities(d):
            if _user_intentional(model, d, int(t), of_parts):
                seed_by_dim[d].append(int(t))
                keep.add((d, int(t)))

    # Walk boundary closure of every seeded dim — dim-by-dim, top down.
    # ``getBoundary`` requires inputs at the same dim, so feed one dim
    # at a time.  Each iteration accumulates its children into the
    # next-lower dim's seed list, so a dim=3 seed propagates all the
    # way down to dim=0 in three passes.
    for parent_dim in (3, 2, 1):
        parents = seed_by_dim[parent_dim]
        if not parents:
            continue
        children = gmsh.model.getBoundary(
            [(parent_dim, t) for t in parents],
            oriented=False, recursive=False, combined=False,
        )
        for d_c, t_c in children:
            d_c_abs, t_c_abs = abs(int(d_c)), abs(int(t_c))
            if (d_c_abs, t_c_abs) not in keep:
                keep.add((d_c_abs, t_c_abs))
                seed_by_dim[d_c_abs].append(t_c_abs)

    return keep


def _part_shapes(model: "Model", *, find: bool = False) -> set[DimTag]:
    """The shapes that the parts of ``g.parts`` are made of, without what
    ``g.model.queries.remove()`` left of a shape that it deleted.

    A part that ``gmsh.model.occ`` changed does not know its shapes.  With
    *find* it has all that is in the box it had, as in ``_made_of()``.
    """
    parts = getattr(model._parent, "parts", None)
    if parts is None:
        return set()
    out: set[DimTag] = set()
    for inst in parts._instances.values():
        out |= {s.entity for s in inst._shapes
                if not (s.lost or s.replaced_by or s.left)}
        if find:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", PartShapeChangedWarning)
                try:
                    made_of = parts._made_of(inst)
                except ValueError:      # not known, or nothing is left
                    continue
            out |= set(made_of) - {s.entity for s in inst._shapes if s.left}
    return out


def _user_intentional(
    model: "Model", d: int, t: int, of_parts: set[DimTag],
) -> bool:
    """True iff (d, t) is something the user explicitly created and
    wants preserved even though it does not bound a volume.

    Four channels for "user-intentional", checked in order:

    1. ``model._metadata`` — every apeGmsh ``add_*`` primitive
       registers here, so a standalone rectangle / point / cutting
       plane survives.  Closed-world channel: only entries that
       apeGmsh itself wrote.
    2. apeGmsh label PG membership via :meth:`Labels.labels_for_entity`
       — catches entities the user attached to via ``g.labels.add``
       or via the ``label=`` kwarg on ``add_*``.  Tier-1
       (``_label:*``-prefixed) PGs only.
    3. **Raw user physical group membership** via
       :func:`gmsh.model.getPhysicalGroupsForEntity` — catches
       workflows that bypass the apeGmsh facade entirely
       (``gmsh.model.geo.addPoint`` / ``gmsh.model.geo.addLine`` +
       ``gmsh.model.addPhysicalGroup`` directly).  Without this
       channel a raw-gmsh-built frame would have every line and
       corner point classified as orphan even though the user
       plainly tagged them with a name like ``"Columns"``.
    4. A shape that a part is made of (*of_parts*).  The pieces that
       ``g.parts.fragment_all()`` makes are not in ``_metadata``.
    """
    return (d, t) in model._metadata or _named(model, d, t, of_parts)


def _named(
    model: "Model", d: int, t: int, of_parts: set[DimTag],
) -> bool:
    """Whether (d, t) has a label or a group, or is a shape of a part."""
    if (d, t) in of_parts:
        return True
    labels_comp = getattr(model._parent, "labels", None)
    if labels_comp is not None:
        try:
            names = labels_comp.labels_for_entity(d, t)
        except Exception:
            names = []
        if names:
            return True
    try:
        pgs = gmsh.model.getPhysicalGroupsForEntity(d, t)
    except Exception:
        return False
    return len(pgs) > 0


def sweep_dangling(
    model: "Model",
    *,
    max_dim: int = 2,
    dry_run: bool = False,
) -> dict[int, list[int]]:
    """Remove dim<=``max_dim`` entities that bound no registered
    volume and are not user-intentional.  Also reaps stale
    ``model._metadata`` entries whose tag is no longer in OCC.

    Parameters
    ----------
    model
        The :class:`Model` instance whose ``_metadata`` and labels
        composite drive the "user-intentional" check.
    max_dim
        Highest dimension to sweep (default 2 — surfaces and below).
        Volumes are never swept by this helper.
    dry_run
        When True, return the dimtags that *would* be removed without
        touching OCC or ``model._metadata``.

    Returns
    -------
    dict[int, list[int]]
        ``{dim: [tags]}`` for every dim in ``range(max_dim + 1)``,
        listing the tags that were (or would be) removed.
    """
    gmsh.model.occ.synchronize()
    if not dry_run:
        with parts_told(
                model._parent,
                [e for e in gmsh.model.getEntities() if e[0] <= max_dim],
                "the removal of shapes that bound no solid", "remove"):
            return _sweep(model, max_dim, dry_run)
    return _sweep(model, max_dim, dry_run)


def _sweep(
    model: "Model", max_dim: int, dry_run: bool,
) -> dict[int, list[int]]:
    """:func:`sweep_dangling`, without telling the parts."""
    from ._model_boolean import _boundary_closure

    of_parts = _part_shapes(model, find=True)
    keep_dimtags = _gather_keep_set(model)

    removed: dict[int, list[int]] = {d: [] for d in range(max_dim + 1)}
    removed_dts: list[DimTag] = []

    # Sweep top-down (surfaces -> curves -> points) so that a curve
    # left dangling once its parent surface is removed gets picked
    # up on this same pass.  Sync between dims so that ``getEntities``
    # at each level reflects what ``occ.remove(..., recursive=True)``
    # already cascaded away — otherwise the sweep tries to drop
    # already-dead tags and OCC emits "Unknown entity" warnings.
    for d in range(max_dim, -1, -1):
        if not dry_run:
            gmsh.model.occ.synchronize()
        for _, t in list(gmsh.model.getEntities(d)):
            t = int(t)
            dt = (d, t)
            if dt in keep_dimtags:
                continue
            if dry_run:
                removed[d].append(t)
                continue
            # A side that has a name of its own stays.
            sides = _boundary_closure([dt]) - {dt}
            try:
                gmsh.model.occ.remove(
                    [dt],
                    recursive=not any(
                        _named(model, *e, of_parts) for e in sides))
            except Exception:
                # OCC refuses when the entity is still bound by
                # something outside the sweep envelope.  That is a
                # legitimate "leave it alone" signal; record nothing
                # and move on.
                continue
            model._metadata.pop(dt, None)
            removed[d].append(t)
            removed_dts.append(dt)

    if not dry_run:
        _reap_stale(model, removed_dts)
    return removed


def _reap_stale(model: "Model", removed: list[DimTag]) -> None:
    """Drop the ``_metadata`` keys and the label entries of entities that
    are not in OCC any more: consumed geometry."""
    live = {(int(d), int(t)) for d, t in gmsh.model.getEntities()}
    for dt in list(model._metadata):
        if dt not in live:
            model._metadata.pop(dt, None)
    gmsh.model.occ.synchronize()
    # OCC keeps what lies in a shape that stays.
    gone = [dt for dt in removed if dt not in live]
    if gone:
        cleanup_label_pgs(gone)


def own_entities(surface: DimTag) -> set[DimTag]:
    """*surface* with those of its edges and points that bound nothing else."""
    from ._model_boolean import _boundary_closure

    own: set[DimTag] = set()
    closure = _boundary_closure([surface])
    for d, t in sorted(closure, reverse=True):
        if (d, t) == surface or all(
                (d + 1, int(up)) in own
                for up in gmsh.model.getAdjacencies(d, t)[0]):
            own.add((d, t))
    return own


def only_a_tool(model: "Model", surface: DimTag) -> bool:
    """Whether nothing else goes with *surface* if OCC removes it: no line
    lies in it, and its edges and points bound no other shape and have no
    name."""
    from ._model_boolean import _boundary_closure

    closure = _boundary_closure([surface])
    of_parts = _part_shapes(model)
    return (own_entities(surface) == closure
            and not len(gmsh.model.mesh.getEmbedded(*surface))
            and not any(_named(model, *e, of_parts)
                        for e in closure - {surface}))


def others(targets: Iterable[DimTag], tool: set[DimTag]) -> set[DimTag]:
    """The entities of the model that are not of *tool*, not a target and
    not what bounds one."""
    from ._model_boolean import _boundary_closure

    return ({(int(d), int(t)) for d, t in gmsh.model.getEntities()}
            - _boundary_closure(list(targets)) - tool)


def _hosts() -> dict[DimTag, set[DimTag]]:
    """The faces and solids that an entity lies in and does not bound, as a
    line in a slab after ``fragment_all()``."""
    hosts: dict[DimTag, set[DimTag]] = {}
    for d in (2, 3):
        for _, t in gmsh.model.getEntities(d):
            for low, tag in gmsh.model.mesh.getEmbedded(d, t):
                hosts.setdefault((int(low), int(tag)), set()).add((d, int(t)))
    return hosts


def carried_along(
    model: "Model", targets: list[DimTag],
) -> dict[DimTag, _Form]:
    """What a cut of *targets* cuts too, and that has to be followed.

    That is what bounds only targets and has a name or is a shape of a part,
    and what lies in them and bounds nothing: a line in a slab, a bar in a
    beam.  The cut gets these as objects, because Gmsh says only of its inputs
    what became of them.
    """
    from ._model_boolean import _boundary_closure

    hosts = _hosts()
    reach = _boundary_closure(targets)
    reach |= _boundary_closure([e for e in hosts if hosts[e] & reach])
    bind_held_labels()
    named = _part_shapes(model).union(*(
        {(dim, t) for t in tags}
        for (dim, _), tags in _physical_groups_entities().items()))
    forms = _Entities()
    gone, out = set(targets), {}
    for d, t in sorted(reach - gone, reverse=True):
        bounds = {(d + 1, int(up))
                  for up in gmsh.model.getAdjacencies(d, t)[0]}
        if not bounds | hosts.get((d, t), set()) <= gone:
            continue
        gone.add((d, t))
        form = forms.form((d, t))
        if form is not None and ((d, t) in named or not bounds):
            out[d, t] = form
    return out


def follow(
    model: "Model", carried: dict[DimTag, _Form],
    result_map: Sequence[Sequence[DimTag]], rest: set[DimTag],
) -> dict[DimTag, list[DimTag]]:
    """The pieces of each entity of :func:`carried_along`, which take its
    ``_metadata``.

    *result_map* is what Gmsh gives for them, and *rest* what :func:`others`
    gave before the cut.  The map is right for an entity that was cut.  One
    that was not can have another tag now, and the map gives the old one.  An
    entity of which the pieces are not found is left out.
    """
    forms = _Entities()
    out: dict[DimTag, list[DimTag]] = {}
    for (e, form), new in zip(carried.items(), result_map):
        now = forms.form(e)
        if now is not None and form.same(now):
            out[e] = [e]
            continue
        pieces = [(n, f) for n in dict.fromkeys(
            (int(d), int(t)) for d, t in new)
            if n[0] == e[0] and (f := forms.form(n)) and form.holds(f)]
        if pieces and abs(sum(f.size for _, f in pieces) - form.size
                          ) <= 1e-4 * form.size:
            out[e] = [n for n, _ in pieces]
            continue
        near = gmsh.model.getEntitiesInBoundingBox(
            *(form.box[:3] - form._tol), *(form.box[3:] + form._tol), e[0])
        for n in ((int(d), int(t)) for d, t in near):
            if n not in rest and (f := forms.form(n)) and form.same(f):
                out[e] = [n]
                break
    # A curve loop has a tag of its own, which can be that of a curve too.
    known = {e: model._metadata.pop(e) for e in out if e in model._metadata
             and model._metadata[e].get('kind') != 'curve_loop'}
    for e, entry in known.items():
        for n in out[e]:
            model._metadata[n] = dict(entry)
    return out


def sweep_cut(
    model: "Model", rest: set[DimTag], targets: Iterable[DimTag],
    tool: Iterable[DimTag],
) -> None:
    """Remove what a cut leaves behind, and nothing else.

    *rest* is what :func:`others` gave before the cut, *targets* what became
    of the targets, and *tool* what became of the tool (empty if it stays).
    What goes, if it bounds nothing that stays and has no name of its own:

    * the tool;
    * a curve or a point that the cut made on top of others.  If it lies
      alone, or in a face or a solid that stays, it is a shape of the user
      under a new tag, as a line in a slab that was cut.
    """
    from ._model_boolean import _boundary_closure

    gmsh.model.occ.synchronize()
    # The Gmsh model can have entities that OCC has not any more.
    there = {(int(d), int(t)) for d, t in gmsh.model.occ.getEntities()}
    stay = rest | set(targets)
    of_tool = _boundary_closure([e for e in tool if e not in stay])
    of_parts = _part_shapes(model)
    hosts = _hosts()
    out: set[DimTag] = set()
    for d, t in sorted(there - stay, reverse=True):
        if d == 3 or not hosts.get((d, t), set()) <= out or any(
                (d + 1, int(up)) not in out
                for up in gmsh.model.getAdjacencies(d, t)[0]):
            continue
        # The label of a tool goes with it.
        if d == 2 and (d, t) in of_tool or (
                d < 2 and not _named(model, d, t, of_parts)
                and ((d, t) in of_tool or _on_others((d, t), out))):
            out.add((d, t))
    gone = sorted(out, reverse=True)
    if gone:
        with parts_told(model._parent, gone,
                        "the removal of the cutting surface", "remove"):
            gmsh.model.occ.remove(gone)
            gmsh.model.occ.synchronize()
    _reap_stale(model, gone)


def _on_others(entity: DimTag, out: set[DimTag]) -> bool:
    """Whether a curve or a point lies on others that are not in *out*."""
    d, t = entity
    near = gmsh.model.getEntitiesInBoundingBox
    at = [0.]
    if d:
        (low,), (high,) = gmsh.model.getParametrizationBounds(d, t)
        at = [low + (high - low) * f for f in (.07, .31, .59, .93)]
    for u in at:
        p = gmsh.model.getValue(d, t, [u] if d else [])
        if d == 0:
            found = near(*(p - 1e-6), *(p + 1e-6), 0)
        else:
            found = [e for e in gmsh.model.getEntities(1)
                     if gmsh.model.isInside(1, e[1], p)]
        if all(e == entity or e in out for e in found):
            return False
    return True
