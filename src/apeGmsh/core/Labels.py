"""
Labels — geometry-time entity naming via internal physical groups.
==================================================================

Accessed via ``g.labels``.  Labels are human-readable names for
geometry entities that survive slicing, boolean operations, and
the STEP round-trip.  They are backed by Gmsh physical groups
whose names carry an internal ``_label:`` prefix so they are
invisible to solver-facing code (``g.physical``, ``fem.physical``,
the OpenSees exporter).

Two-tier naming
---------------
* **Labels** (``g.labels``) — geometry-time bookkeeping.
  Created automatically when ``label=`` is passed to any
  ``g.model.geometry.add_*`` method.  Used for addressing
  entities by name during boolean ops, slicing, and Part
  composition.  NOT visible to the solver.

* **Physical groups** (``g.physical``) — solver-time naming.
  Created explicitly by the user for boundary conditions,
  materials, and loads.  Visible to ``fem.physical`` and the
  OpenSees exporter.

The user promotes a label to a physical group when they are
ready to expose it to the solver::

    # Build and slice
    g.model.geometry.add_box(0, 0, 0, 1, 1, 3, label="shaft")
    g.model.geometry.slice("shaft", axis='z', offset=1.5)

    # Promote to a solver-facing PG
    tags = g.labels.entities("shaft")
    g.physical.add_volume(tags, name="column_shaft")

Boolean safety
--------------
Both label PGs and user PGs survive every OCC boolean operation
(``fragment``, ``fuse``, ``cut``, ``intersect``): see ``_shape_map``.
Users never need to re-resolve labels after a boolean.

Naming convention
-----------------
At the Gmsh level, a label named ``"shaft"`` is stored as a
physical group with name ``"_label:shaft"``.  The prefix is
stripped by every method on this composite so the user never
sees it.  ``g.physical`` filters OUT any PG whose name starts
with ``_label:`` so the two tiers do not interfere.
"""
from __future__ import annotations

import uuid
import warnings
import weakref
from contextlib import contextmanager
from typing import TYPE_CHECKING, Iterator

import gmsh

from apeGmsh._logging import _HasLogging
from apeGmsh._types import DimTag

from ._pg_name_index import PGNameIndex

if TYPE_CHECKING:
    from apeGmsh._types import SessionProtocol as _SessionBase
    from apeGmsh._session import _SessionBase as _Session

# The internal ``_label:`` prefix predicates were RELOCATED to
# apeGmsh._kernel._label_prefix (selection-unification-v2 P1-K, HT4):
# core/Labels.py is NOT wholesale-relocatable (it eagerly ``import
# gmsh`` and hosts a gmsh-driven class), but these four helpers are
# pure ``str`` logic.  Re-exported here via a downward ``core`` ->
# ``_kernel`` edge (the intended layering direction) so the in-file
# uses below, ``from apeGmsh.core.Labels import add_prefix`` /
# ``is_label_pg`` / ``strip_prefix`` / ``LABEL_PREFIX``, and the
# byte-unchanged contract/pin tests keep resolving.  Flagged as a
# P3/P4 internal-cleanup candidate.
from apeGmsh._kernel._label_prefix import (  # noqa: F401
    LABEL_PREFIX,
    add_prefix,
    is_label_pg,
    strip_prefix,
)


def _physical_groups_entities() -> dict[DimTag, list[int]]:
    """``(dim, pg_tag) -> entity tags`` of every physical group.

    ``getEntitiesForPhysicalGroup`` scans every entity of the dim, so
    reading G groups one by one costs O(G * E).
    ``getPhysicalGroupsEntities`` reads them all in one scan (gmsh
    4.15 has it; a build without it takes the per-group path).
    """
    # apegmsh-lint: getattr-undefined-ok gmsh API probe, absent in older gmsh
    if hasattr(gmsh.model, 'getPhysicalGroupsEntities'):
        dts, ents = gmsh.model.getPhysicalGroupsEntities()
        return {
            (int(d), int(t)): [int(et) for _, et in es]
            for (d, t), es in zip(dts, ents)
        }
    return {
        (int(d), int(t)): [
            int(et) for et in gmsh.model.getEntitiesForPhysicalGroup(d, t)
        ]
        for d, t in gmsh.model.getPhysicalGroups()
    }


# =====================================================================
# Label PG cleanup after entity removal
# =====================================================================


def cleanup_label_pgs(removed_dimtags: list[DimTag]) -> None:
    """Remove deleted entity tags from label PGs.

    Call after ``occ.remove()`` + ``synchronize()`` when the caller
    knows exactly which entities were deleted.  Drops any label PG
    that becomes empty after the cleanup.

    Only touches ``_label:*`` PGs — user-facing PGs are left alone
    because the caller may want different semantics there.
    """
    if not removed_dimtags:
        return
    removed_set = {(int(d), int(t)) for d, t in removed_dimtags}
    for dim, pg_tag in list(gmsh.model.getPhysicalGroups()):
        name = gmsh.model.getPhysicalName(dim, pg_tag)
        if not is_label_pg(name):
            continue
        ent_tags = list(gmsh.model.getEntitiesForPhysicalGroup(dim, pg_tag))
        new_tags = [int(t) for t in ent_tags if (dim, int(t)) not in removed_set]
        if len(new_tags) == len(ent_tags):
            continue  # nothing changed
        # Gmsh raises bare Exception — can't narrow the catch.
        try:
            gmsh.model.removePhysicalGroups([(dim, pg_tag)])
        except Exception:
            pass
        if new_tags:
            new_pg = gmsh.model.addPhysicalGroup(dim, new_tags)
            gmsh.model.setPhysicalName(dim, new_pg, name)


def reconcile_label_pgs() -> None:
    """Remove stale entity tags from ALL label PGs.

    Walks every ``_label:*`` PG and drops any tag whose entity no
    longer exists in the Gmsh model.  Use this after operations
    like ``removeAllDuplicates()`` that renumber entities without
    providing a result map.
    """
    current: set[DimTag] = set()
    for d in range(4):
        for _, t in gmsh.model.getEntities(d):
            current.add((d, int(t)))

    for dim, pg_tag in list(gmsh.model.getPhysicalGroups()):
        name = gmsh.model.getPhysicalName(dim, pg_tag)
        if not is_label_pg(name):
            continue
        ent_tags = list(gmsh.model.getEntitiesForPhysicalGroup(dim, pg_tag))
        new_tags = [int(t) for t in ent_tags if (dim, int(t)) in current]
        if len(new_tags) == len(ent_tags):
            continue  # nothing changed
        # Gmsh raises bare Exception — can't narrow the catch.
        try:
            gmsh.model.removePhysicalGroups([(dim, pg_tag)])
        except Exception:
            pass
        if new_tags:
            new_pg = gmsh.model.addPhysicalGroup(dim, new_tags)
            gmsh.model.setPhysicalName(dim, new_pg, name)


# ---------------------------------------------------------------------
# Held labels: a label on entities created with ``sync=False``
# ---------------------------------------------------------------------
#
# A physical group can only name entities the gmsh model already knows,
# and an OCC entity reaches the model at the next ``synchronize``.  A
# label asked for before that is held on its ``Labels`` and bound at the
# next synchronising apeGmsh call: ``g.model.sync()``, a label query,
# a boolean / transform (``snapshot_physical_groups``), ``generate`` and
# ``get_fem_data``.  Before, gmsh dropped it without a word.

_HOLDERS: "weakref.WeakSet[Labels]" = weakref.WeakSet()


def _is_bound(dim: int, tag: int) -> bool:
    """True when the gmsh model knows entity ``(dim, tag)``.

    ``getType`` raises for an entity OCC holds but the model does not
    yet; gmsh prints that as an error, so the terminal is muted for the
    probe.
    """
    terminal = gmsh.option.getNumber("General.Terminal")
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        gmsh.model.getType(int(dim), int(tag))
        return True
    except Exception:
        return False
    finally:
        gmsh.option.setNumber("General.Terminal", terminal)


#: gmsh model attribute naming the ``Labels`` whose held labels belong to
#: that model.  gmsh names models, and names repeat (every unnamed
#: session's model is ``''``, as is gmsh's default model), so the model a
#: label was held in is told by this mark, never by its name.  It is set
#: on the first held label and removed once all are bound, so a session
#: that never holds one (``sync=True``) never carries it.
_HELD_MARK = "apeGmsh.heldLabels"


def _current_mark() -> list[str]:
    """The current model's ``_HELD_MARK``, ``[]`` when it has none.

    Read through ``getAttributeNames`` first: in gmsh 4.15
    ``getAttribute`` on a missing name creates an empty entry, which a
    ``.msh`` write then saves as a section of its own.
    """
    if _HELD_MARK not in gmsh.model.getAttributeNames():
        return []
    return list(gmsh.model.getAttribute(_HELD_MARK))


def bind_held_labels() -> None:
    """Bind the held labels of the session whose model is current.

    ``_HOLDERS`` spans every session in the process, but a held tag
    means an entity of its own session's model: each holder binds only
    while that model is the current gmsh model (``Labels._bind_held``),
    so a nested session's call never binds another session's labels.
    """
    for labels in list(_HOLDERS):
        labels._bind_held()


def _still_held(session: "_SessionBase | _Session") -> list[str]:
    """Names of the labels ``session`` holds after a bind attempt."""
    names: set[str] = set()
    for labels in list(_HOLDERS):
        if labels._parent is session:
            names.update(name for _, name in labels._held)
    return sorted(names)


def sync_held_labels(session: "_SessionBase") -> None:
    """``g.model.sync()``: bind held labels; warn for the session's own
    labels it cannot bind because another session's model is current."""
    bind_held_labels()
    names = _still_held(session)
    if names:
        warnings.warn(
            f"g.model.sync() did not bind labels {names} of session "
            f"{session.name!r}: they were asked for with sync=False and "
            f"the current gmsh model is another session's, whose entities "
            f"carry the same tags.  They stay held; call g.model.sync() "
            f"before beginning another session.",
            stacklevel=3,
        )


def release_held_labels(session: "_Session") -> None:
    """At ``session.end()``: bind the session's held labels, or warn.

    A label still held after the bind is one whose model was not the
    current gmsh model when the session ended (another session's was),
    so it cannot be created and is dropped with a warning naming it.
    """
    bind_held_labels()
    names = _still_held(session)
    if not names:
        return
    for labels in list(_HOLDERS):
        if labels._parent is session:
            labels._held = {}
            _HOLDERS.discard(labels)
    warnings.warn(
        f"Labels {names} of session {session.name!r} were asked for with "
        f"sync=False and are dropped: when the session ended, the current "
        f"gmsh model was another session's, so they could not be bound.  "
        f"Call g.model.sync() before beginning another session.",
        stacklevel=3,
    )


class Labels(_HasLogging):
    """Geometry-time entity naming composite (``g.labels``).

    Backed by Gmsh physical groups with an internal ``_label:``
    prefix.  See the module docstring for the two-tier naming
    architecture.
    """

    _log_prefix = "Labels"

    # H5-safe counterpart quoted when a query is refused on a
    # chain-phase session — labels snapshot onto the broker as a
    # LabelSet, not as the PhysicalGroupSet the default text names.
    _H5_ALTERNATIVE = (
        "fem.nodes.labels / fem.elements.labels (LabelSet), where "
        "fem = g.mesh.queries.get_fem_data()"
    )

    def __init__(self, parent: "_SessionBase") -> None:
        self._parent = parent
        # (dim, name) -> tags of labels asked for before their entities
        # were synchronised; bound by ``_bind_held``.
        self._held: dict[tuple[int, str], list[int]] = {}
        # This composite's mark (``_HELD_MARK``) on the model it holds in.
        self._mark = uuid.uuid4().hex
        # ``_label:`` name -> {dim: pg_tag}; every lookup is checked
        # against gmsh (the rule is in core/_pg_name_index.py).
        self._index = PGNameIndex(is_label_pg)
        # (dim, pg_tag) -> entity tags, read once by ``_bulk_entities``.
        self._bulk: dict[DimTag, list[int]] | None = None

    def _find(self, name: str) -> dict[int, int]:
        """``{dim: pg_tag}`` of label *name* (no prefix), empty if none."""
        return self._index.lookup(add_prefix(name))

    def _require_kernel(self, verb: str) -> None:
        """Refuse a query that would read the absent gmsh kernel."""
        from ._compose_errors import raise_if_no_live_kernel
        raise_if_no_live_kernel(
            self._parent, verb, alternative=self._H5_ALTERNATIVE,
        )
        self._bind_held()

    def _owns_current_model(self) -> bool:
        """True when the current gmsh model is the one this composite
        holds labels in: it carries this composite's ``_HELD_MARK``.

        The mark, not the model's name, says so: names repeat (an
        unnamed session's model shares ``''`` with gmsh's default one).
        """
        return (
            self._parent.is_active
            and _current_mark() == [self._mark]
        )

    def _bind_held(self) -> None:
        """Synchronise once and create every held label.

        Only while this session's model is the current gmsh model: the
        held tags name entities of that model, and the same tags exist
        in any other.  A held tag the model no longer has when the label
        is bound (the entity was removed or consumed first) is reported,
        never dropped silently.  Each label leaves ``_held`` only once
        it is bound, so an error part-way loses none of the rest.
        """
        if not self._held or not self._owns_current_model():
            return
        from ._compose_errors import chain_phase_guard
        chain_phase_guard(self._parent, "g.labels (binding labels held from sync=False)")
        gmsh.model.occ.synchronize()
        for key in list(self._held):
            dim, name = key
            tags = self._held[key]
            live = [t for t in tags if _is_bound(dim, t)]
            gone = sorted(set(tags) - set(live))
            if gone:
                warnings.warn(
                    f"Label {name!r} (dim={dim}): entities {gone} were "
                    f"created with sync=False and no longer exist when "
                    f"the label is bound, so the label does not cover "
                    f"them.  Synchronise (g.model.sync()) before removing "
                    f"or consuming them.",
                    stacklevel=3,
                )
            if live:
                self._add_bound(dim, live, name, record=False)
            del self._held[key]
        _HOLDERS.discard(self)
        gmsh.model.removeAttribute(_HELD_MARK)

    # ------------------------------------------------------------------
    # Create / update
    # ------------------------------------------------------------------

    def add(self, dim: int, tags: list[int], name: str) -> int:
        """Create a label for the given entities.

        If a label with the same name and dimension already exists,
        the tags are **merged** into the existing PG rather than
        creating a duplicate.

        Parameters
        ----------
        dim : int
            Entity dimension (0–3).
        tags : list[int]
            Entity tags to label.
        name : str
            Human-readable label name (without prefix).

        Returns
        -------
        int
            The Gmsh physical-group tag backing this label, or ``0``
            when any of *tags* is not synchronised yet (an entity made
            with ``sync=False``): the label is then held and created at
            the next ``g.model.sync()``, label query, boolean /
            transform, ``generate`` or ``get_fem_data``.

        Raises
        ------
        ValueError
            If *tags* is empty or *name* is empty (#1364).  Before,
            an empty *tags* registered nothing and returned silently.
        """
        # Phase 3B.2d / ADR 0038 — labels round-trip via the
        # FEMData broker; mutating them post-extraction would diverge
        # the broker from gmsh.
        from ._compose_errors import chain_phase_guard
        chain_phase_guard(self._parent, f"g.labels.add({name!r})")
        # Refuse before any gmsh call, so a refused add leaves no PG
        # behind; an empty label would otherwise register nothing.
        if not strip_prefix(name):
            raise ValueError(
                f"g.labels.add(dim={dim}, name={name!r}): a label needs "
                f"a non-empty name."
            )
        tags = [int(t) for t in tags]
        if not tags:
            raise ValueError(
                f"g.labels.add(dim={dim}, tags=[], name={name!r}): no "
                f"entities to label, so the label would not exist.  Check "
                f"the selection or query that produced the tags."
            )
        if not all(_is_bound(dim, t) for t in tags):
            # Entities created with sync=False: the model does not know
            # them yet, and gmsh would drop the group silently.  Hold the
            # label until the next synchronising apeGmsh call, marking
            # the model it is held in (``_HELD_MARK``).
            mark = _current_mark()
            if mark != [self._mark]:
                if mark or self._held:
                    raise RuntimeError(
                        f"g.labels.add({name!r}) on entities made with "
                        f"sync=False: the current gmsh model is not the one "
                        f"this session holds labels in (another session's "
                        f"model is current), so the label cannot be held "
                        f"for the right entities.  Call g.model.sync() "
                        f"before beginning another session."
                    )
                gmsh.model.setAttribute(_HELD_MARK, [self._mark])
            first = (dim, name) not in self._held
            self._held.setdefault((dim, name), []).extend(tags)
            _HOLDERS.add(self)
            if first:
                from apeGmsh._internal.provenance import capture
                capture(self._parent, "neutral", "labels", name)
            self._log(f"add({name!r}, dim={dim}, tags={tags}) held until sync")
            return 0
        # Held labels are bound first, so a merge keeps the call order.
        self._bind_held()
        return self._add_bound(dim, tags, name)

    def _add_bound(
        self, dim: int, tags: list[int], name: str, *, record: bool = True,
    ) -> int:
        """``add`` on entities the gmsh model knows (``record``: capture
        the provenance record of a new label)."""
        prefixed = add_prefix(name)

        found = self._index.lookup(prefixed)

        # Check if this label already exists at this dim — merge
        # rather than duplicate.
        existing_tag = found.get(dim)
        if existing_tag is not None:
            existing_ents = list(
                gmsh.model.getEntitiesForPhysicalGroup(dim, existing_tag)
            )
            new_tags = set(int(t) for t in tags)
            truly_new = new_tags - set(existing_ents)
            if truly_new:
                warnings.warn(
                    f"Label {name!r} (dim={dim}) already exists with "
                    f"{len(existing_ents)} entity(ies). Merging "
                    f"{len(truly_new)} new tag(s) into it. If this is "
                    f"unintentional, use a different label name.",
                    stacklevel=4,
                )
            merged = sorted(set(existing_ents) | new_tags)
            gmsh.model.removePhysicalGroups([(dim, existing_tag)])
            self._index.drop(dim, existing_tag)
            pg_tag = gmsh.model.addPhysicalGroup(dim, merged)
            gmsh.model.setPhysicalName(dim, pg_tag, prefixed)
            self._index.note(dim, pg_tag)
            self._log(f"add({name!r}, dim={dim}) merged into pg_tag={pg_tag}")
            return pg_tag

        # Check if the same label name exists at a DIFFERENT dim —
        # warn about cross-dim shadowing.
        for other_dim in range(4):
            if other_dim == dim:
                continue
            if other_dim in found:
                warnings.warn(
                    f"Label {name!r} already exists at dim={other_dim}, "
                    f"now also being created at dim={dim}. This may "
                    f"cause ambiguous lookups when dim= is not specified.",
                    stacklevel=4,
                )
                break

        pg_tag = gmsh.model.addPhysicalGroup(dim, [int(t) for t in tags])
        gmsh.model.setPhysicalName(dim, pg_tag, prefixed)
        self._index.note(dim, pg_tag)
        self._log(f"add({name!r}, dim={dim}, tags={tags}) -> pg_tag={pg_tag}")
        # ADR 0112 D3: the label's creation is its declaration.  A merge
        # into an existing label (above) keeps the creating record; a held
        # label recorded when it was held.
        if record:
            from apeGmsh._internal.provenance import capture
            capture(self._parent, "neutral", "labels", name)
        return pg_tag

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def entities(self, name: str, *, dim: int | None = None) -> list[int]:
        """Return entity tags for a label.

        Parameters
        ----------
        name : str
            Label name (without prefix).
        dim : int, optional
            Restrict to a single dimension.  When None, searches
            all dimensions.  If the label exists at exactly one
            dimension, returns those entities.  If it exists at
            multiple dimensions, raises ``ValueError`` asking the
            caller to specify ``dim=``.

        Returns
        -------
        list[int]
            Entity tags.

        Raises
        ------
        KeyError
            When no label with this name exists.
        ValueError
            When ``dim=None`` and the label exists at multiple
            dimensions.
        """
        self._require_kernel(f"g.labels.entities({name!r})")
        found = self._find(name)

        if dim is not None:
            # Direct lookup at a specific dimension
            if dim in found:
                return [
                    int(t)
                    for t in gmsh.model.getEntitiesForPhysicalGroup(
                        dim, found[dim],
                    )
                ]
            available = self.get_all()
            raise KeyError(
                f"no label {name!r} found at dim={dim}. "
                f"Available labels: {available}"
            )

        # dim=None — search all dimensions, require unambiguous match
        matches = sorted(found.items())  # (pg_dim, pg_tag)

        if not matches:
            available = self.get_all()
            raise KeyError(
                f"no label {name!r} found. Available labels: {available}"
            )

        if len(matches) == 1:
            pg_dim, pg_tag = matches[0]
            return [
                int(t)
                for t in gmsh.model.getEntitiesForPhysicalGroup(
                    pg_dim, pg_tag,
                )
            ]

        dims_found = sorted(set(d for d, _ in matches))
        raise ValueError(
            f"Label {name!r} exists at multiple dimensions "
            f"{dims_found}. Specify dim= to disambiguate, e.g. "
            f"g.labels.entities({name!r}, dim={dims_found[-1]})"
        )

    def get_all(self, *, dim: int = -1) -> list[str]:
        """Return all label names (without prefix).

        Parameters
        ----------
        dim : int, default -1
            Filter by dimension.  ``-1`` returns all dimensions.
        """
        self._require_kernel("g.labels.get_all()")
        names: list[str] = []
        for d, t in gmsh.model.getPhysicalGroups(dim):
            pg_name = gmsh.model.getPhysicalName(d, t)
            if is_label_pg(pg_name):
                names.append(strip_prefix(pg_name))
        return sorted(set(names))

    def summary(self):
        """DataFrame describing every label in the model.

        Mirrors :meth:`PhysicalGroups.summary` but returns only the
        internal label PGs (with the ``_label:`` prefix stripped).

        Returns
        -------
        pd.DataFrame  indexed by ``(dim, pg_tag)`` with columns
        ``name``, ``n_entities``, ``entity_tags``.
        """
        self._require_kernel("g.labels.summary()")
        import pandas as pd
        rows: list[dict] = []
        for d, t in gmsh.model.getPhysicalGroups():
            pg_name = gmsh.model.getPhysicalName(d, t)
            if not is_label_pg(pg_name):
                continue
            entities = gmsh.model.getEntitiesForPhysicalGroup(d, t)
            rows.append({
                'dim'        : d,
                'pg_tag'     : t,
                'name'       : strip_prefix(pg_name),
                'n_entities' : len(entities),
                'entity_tags': ", ".join(str(x) for x in entities),
            })
        if not rows:
            return pd.DataFrame(
                columns=['dim', 'pg_tag', 'name', 'n_entities', 'entity_tags']
            )
        return (
            pd.DataFrame(rows)
            .set_index(['dim', 'pg_tag'])
            .sort_index()
        )

    def _entities_by_dim(self, name: str) -> dict[int, list[int]]:
        """``{dim: entity tags}`` of label *name*, empty if none.

        One index lookup for every dim, where ``has(dim=d)`` then
        ``entities(dim=d)`` per dim costs two lookups for each.
        """
        self._require_kernel(f"g.labels.entities({name!r})")
        found = sorted(self._find(name).items())
        if self._bulk is not None:
            return {d: list(self._bulk.get((d, pg), [])) for d, pg in found}
        return {
            d: [int(t) for t in gmsh.model.getEntitiesForPhysicalGroup(d, pg)]
            for d, pg in found
        }

    @contextmanager
    def _bulk_entities(self) -> Iterator[None]:
        """Serve ``_entities_by_dim`` from one read of every group.

        ``getEntitiesForPhysicalGroup`` scans every entity of the dim,
        so resolving L label names one by one costs O(L * E).  Inside
        this block the group contents come from one
        ``getPhysicalGroupsEntities`` taken on entry; the group tags
        still come from the checked index.  Only for a stretch that
        writes no physical group, such as resolving a list of refs.
        """
        if self._bulk is not None:
            yield
            return
        self._require_kernel("g.labels.entities()")
        self._bulk = _physical_groups_entities()
        try:
            yield
        finally:
            self._bulk = None

    def has(self, name: str, *, dim: int | None = None) -> bool:
        """Return True if a label with this name exists."""
        # Guarded ahead of the delegation so the message names has(),
        # not the entities() call underneath it.
        self._require_kernel(f"g.labels.has({name!r})")
        found = self._find(name)
        if dim is not None:
            return dim in found
        if len(found) > 1:
            self.entities(name)     # raises the multi-dim ValueError
        return bool(found)

    # ------------------------------------------------------------------
    # Remove / rename
    # ------------------------------------------------------------------

    def remove(self, name: str, *, dim: int | None = None) -> None:
        """Delete a label (and its backing physical group).

        Parameters
        ----------
        name : str
            Label name (without prefix).
        dim : int, optional
            Restrict to a single dimension.  When None, removes the
            label at **all** dimensions where it exists.

        Raises
        ------
        KeyError
            When no label with this name exists.
        """
        # Frozen post-extraction for the same reason as add(): the
        # broker's LabelSet is a snapshot, so deleting the backing PG
        # here would leave the two disagreeing about what exists.
        from ._compose_errors import chain_phase_guard
        chain_phase_guard(self._parent, f"g.labels.remove({name!r})")
        self._bind_held()
        dims = [dim] if dim is not None else [0, 1, 2, 3]
        removed = False
        for d in dims:
            # Until none is left: a duplicate-named PG at d surfaces on
            # the next lookup, as the old scan removed every match.
            while (pg_tag := self._find(name).get(d)) is not None:
                gmsh.model.removePhysicalGroups([(d, pg_tag)])
                self._index.drop(d, pg_tag)
                removed = True
        if not removed:
            raise KeyError(
                f"no label {name!r} found"
                + (f" at dim={dim}" if dim is not None else "")
                + f". Available labels: {self.get_all()}"
            )
        self._log(f"remove({name!r}, dim={dim})")

    def rename(self, old_name: str, new_name: str, *, dim: int | None = None) -> None:
        """Rename a label in place, preserving its entity membership.

        Parameters
        ----------
        old_name : str
            Current label name (without prefix).
        new_name : str
            New label name (without prefix).
        dim : int, optional
            Restrict to a single dimension.  When None, renames the
            label at **all** dimensions where it exists.

        Raises
        ------
        KeyError
            When no label with *old_name* exists.
        ValueError
            When a label *new_name* already exists at a dim being
            renamed.  Nothing is renamed at any dim: merging two labels
            is not what ``rename`` does.
        """
        from ._compose_errors import chain_phase_guard
        chain_phase_guard(
            self._parent, f"g.labels.rename({old_name!r} -> {new_name!r})",
        )
        self._bind_held()
        new_prefixed = add_prefix(new_name)
        dims = [dim] if dim is not None else [0, 1, 2, 3]
        if add_prefix(old_name) != new_prefixed:
            # Checked for every dim before any group is touched: gmsh
            # keeps one group per name and dim, so the recreated group
            # would lose its name to the one already there.
            old_dims, new_dims = self._find(old_name), self._find(new_name)
            clash = [d for d in dims if d in old_dims and d in new_dims]
            if clash:
                raise ValueError(
                    f"cannot rename label {old_name!r} to {new_name!r}: "
                    f"label {new_name!r} already exists at dim={clash[0]}"
                    + (f" (and dims {clash[1:]})" if len(clash) > 1 else "")
                    + ". Remove it first, or pick another name."
                )
        renamed = False
        for d in dims:
            if add_prefix(old_name) == new_prefixed:
                # Nothing to move; the loop below would re-find the
                # group it just recreated under the same name forever.
                renamed = renamed or d in self._find(old_name)
                continue
            while (pg_tag := self._find(old_name).get(d)) is not None:
                # Read entities, remove old PG, create new one
                ent_tags = list(
                    gmsh.model.getEntitiesForPhysicalGroup(d, pg_tag)
                )
                gmsh.model.removePhysicalGroups([(d, pg_tag)])
                self._index.drop(d, pg_tag)
                new_pg = gmsh.model.addPhysicalGroup(d, [int(t) for t in ent_tags])
                gmsh.model.setPhysicalName(d, new_pg, new_prefixed)
                self._index.note(d, new_pg)
                renamed = True
        if not renamed:
            raise KeyError(
                f"no label {old_name!r} found"
                + (f" at dim={dim}" if dim is not None else "")
                + f". Available labels: {self.get_all()}"
            )
        self._log(f"rename({old_name!r} -> {new_name!r}, dim={dim})")
        # ADR 0112 D3: the new name is declared here.
        from apeGmsh._internal.provenance import capture
        capture(self._parent, "neutral", "labels", new_name)

    # ------------------------------------------------------------------
    # Promote to physical group
    # ------------------------------------------------------------------

    def promote_to_physical(
        self,
        label_name: str,
        *,
        pg_name: str | None = None,
        dim: int | None = None,
    ) -> int:
        """Copy a label's entities into a solver-facing physical group.

        The label remains intact — this is a **copy**, not a move.
        The new PG is visible to ``g.physical``, ``fem.physical``,
        and the OpenSees exporter.

        The write goes through :meth:`g.physical.add
        <apeGmsh.mesh.PhysicalGroups.PhysicalGroups.add>`, so it carries
        the same upsert contract: when a PG named *pg_name* already
        exists at the label's dimension, the label's entities are
        **merged** into it (union) and its tag is returned; promoting
        several labels into one name builds one group.  A *pg_name*
        held by a PG at another dimension raises ``ValueError``.
        Before #1332 a second promotion into an existing name created
        a new PG whose name gmsh refused to duplicate, so the entities
        landed in an unnamed group that no ``pg=`` consumer could see.

        Parameters
        ----------
        label_name : str
            Label to promote.
        pg_name : str, optional
            Name for the physical group.  Defaults to the label name
            (without prefix).
        dim : int, optional
            Dimension to promote.  Required when the label exists
            at multiple dimensions.

        Returns
        -------
        int
            Physical-group tag: the existing PG's when merged, else
            the new one's.

        Raises
        ------
        ValueError
            If *pg_name* already names a PG at a different dimension,
            or carries the reserved ``_label:`` prefix.
        """
        # Creates a solver-facing PG, so it is a PG mutation and frozen
        # on the same terms as g.physical.add().  Guarded ahead of the
        # entities() read below so a chain-phase caller gets the
        # mutation message rather than the query one.
        from ._compose_errors import chain_phase_guard
        chain_phase_guard(
            self._parent, f"g.labels.promote_to_physical({label_name!r})",
        )
        out_name = pg_name or label_name
        # Refused here, before any gmsh write, so the message names
        # the pg_name= knob.  physical.add() refuses it too.
        if is_label_pg(out_name):
            raise ValueError(
                f"g.labels.promote_to_physical({label_name!r}, "
                f"pg_name={out_name!r}): names starting with "
                f"{LABEL_PREFIX!r} are reserved for labels.  Pass a "
                f"pg_name= without that prefix."
            )
        tags = self.entities(label_name, dim=dim)

        # Resolve the dim from the label's PG
        resolved_dim = dim
        if resolved_dim is None:
            resolved_dim = max(self._find(label_name), default=None)
        if resolved_dim is None:
            raise KeyError(f"label {label_name!r} not found")

        # A PG name maps to one dimension.  physical.add() refuses the
        # cross-dim reuse too, but its message cannot name pg_name=,
        # the knob a promote caller turns.
        physical = self._parent.physical
        held_at = [
            d for d in (0, 1, 2, 3)
            if d != resolved_dim and physical.get_tag(d, out_name) is not None
        ]
        if held_at:
            raise ValueError(
                f"g.labels.promote_to_physical({label_name!r}): the "
                f"physical group {out_name!r} already exists at "
                f"dim={held_at[0]}, but label {label_name!r} is at "
                f"dim={resolved_dim}.  A physical-group name maps to one "
                f"dimension; pass a distinct pg_name=."
            )

        # Through g.physical.add, never a raw addPhysicalGroup: add()
        # upserts an existing name at this dim, and gmsh silently
        # leaves a second PG of the same name unnamed (#1332).
        # ``_parent.physical`` is in the Composite Parent Contract
        # (apeGmsh/_session.py).
        pg_tag = physical.add(resolved_dim, tags, name=out_name)
        self._log(
            f"promote_to_physical({label_name!r}) -> "
            f"PG {out_name!r} (dim={resolved_dim}, {len(tags)} entities)"
        )
        # ADR 0112 D3: this creates a physical group without passing
        # through g.physical.add, so it captures the same path.
        from apeGmsh._internal.provenance import capture
        capture(self._parent, "neutral", "physical_groups", out_name)
        return pg_tag

    def reverse_map(self, *, dim: int = -1) -> dict[DimTag, str]:
        """Build a ``(dim, tag) -> label_name`` reverse lookup.

        Useful when callers need to find labels for many entities at
        once without repeated ``entities()`` calls.

        Parameters
        ----------
        dim : int, default -1
            Filter by dimension.  ``-1`` returns all dimensions.
        """
        self._require_kernel("g.labels.reverse_map()")
        result: dict[DimTag, str] = {}
        for d, pg_tag in gmsh.model.getPhysicalGroups(dim):
            pg_name = gmsh.model.getPhysicalName(d, pg_tag)
            if not is_label_pg(pg_name):
                continue
            name = strip_prefix(pg_name)
            for t in gmsh.model.getEntitiesForPhysicalGroup(d, pg_tag):
                result[(int(d), int(t))] = name
        return result

    def _names_by_entity(self) -> dict[DimTag, list[str]]:
        """``(dim, tag) -> every label holding it``, in one pass.

        :meth:`labels_for_entity` for many entities at once: that one
        lists every label per call.
        """
        self._require_kernel("g.labels.labels_for_entity()")
        result: dict[DimTag, list[str]] = {}
        for d, pg_tag in gmsh.model.getPhysicalGroups():
            pg_name = gmsh.model.getPhysicalName(d, pg_tag)
            if not is_label_pg(pg_name):
                continue
            name = strip_prefix(pg_name)
            for t in gmsh.model.getEntitiesForPhysicalGroup(d, pg_tag):
                result.setdefault((int(d), int(t)), []).append(name)
        return result

    def labels_for_entity(self, dim: int, tag: int) -> list[str]:
        """Return all label names that contain the given entity."""
        self._require_kernel("g.labels.labels_for_entity()")
        names: list[str] = []
        for d, pg_tag in gmsh.model.getPhysicalGroups(dim):
            pg_name = gmsh.model.getPhysicalName(d, pg_tag)
            if not is_label_pg(pg_name):
                continue
            ent_tags = gmsh.model.getEntitiesForPhysicalGroup(d, pg_tag)
            if tag in ent_tags:
                names.append(strip_prefix(pg_name))
        return names

    def __repr__(self) -> str:
        # Reports the no-kernel case rather than raising: __repr__ runs
        # in debuggers, logging and pytest output, where an exception
        # would mask whatever is actually being inspected.  Checked
        # before the try/except so a chain-phase session is not
        # mislabelled "session closed" — it was never open.
        from ._compose_errors import is_kernelless_session
        if is_kernelless_session(self._parent):
            return "Labels(no live gmsh kernel — from_h5 session)"
        try:
            labels = self.get_all()
            return f"Labels({len(labels)} labels: {labels[:5]}{'...' if len(labels) > 5 else ''})"
        except Exception:
            return "Labels(session closed)"
