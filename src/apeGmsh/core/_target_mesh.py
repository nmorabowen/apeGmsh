"""From the entities of a target to its mesh nodes and elements.

One rule: **the nodes of a target are the nodes of its own elements**, on a
plain mesh and on a partitioned one.  Asking Gmsh with
``getNodes(includeBoundary=True)`` breaks it in four ways:

* It leaves out the nodes of entities *embedded* in the target, such as a wall
  foot in a slab, although the target's elements use them.
* It leaves out the ends of a curve when the mesh does not record which points
  bound it: a ``.msh`` file of version 2.2, or a mesh of discrete entities.
* It goes by the entity a node is on, not by the elements that use it.
  ``remove_duplicate_nodes()`` keeps one node on one of the entities that
  touch, and ``crack()`` gives elements new nodes: the target then misses
  nodes, or gets those of the other lip.
* ``partition()`` moves the mesh to new partition entities.  Physical groups
  and labels follow it, but a raw ``(dim, tag)`` or a part does not.  And a
  node where partitions meet can be on the boundary of none of them.

An entity can lack elements although the mesh has its dimension: it was never
meshed, or the ``.msh`` file it came from does not have them.  It raises
``ValueError``.  Only :meth:`TargetMesh.nodes` on a plain mesh takes the nodes
that Gmsh gives and warns.  There a point that has its node is complete, so it
does not warn, and a point without a node raises.
"""
from __future__ import annotations

import warnings
from collections.abc import Iterable, Sequence

import gmsh
import numpy as np

DimTag = tuple[int, int]

_NOUN = ("Point", "Curve", "Surface", "Volume")


class TargetWithoutElementsWarning(UserWarning):
    """Entities of a target have no elements, so nodes of it may be missing."""


class TargetMesh:
    """The mesh of targets, for one resolve.

    It does not notice a change of the model after the first lookup.  ``dts``
    is a list of ``(dim, tag)``, and ``what`` names the target in the messages
    (``"Mass target 'Slab'"``).  An entity that is not in the model raises.
    """

    def __init__(self) -> None:
        self._known: set[DimTag] | None = None
        #: model entity -> the partition entities that were cut from it
        self._pieces: dict[DimTag, list[DimTag]] = {}
        #: the other way round
        self._source: dict[DimTag, DimTag] = {}

    def sources(self, dts: Iterable[Sequence[int]], what: str) -> list[DimTag]:
        """*dts* as model entities, to ask Gmsh what bounds them.

        A group holds the emptied entity and the partition entities cut from
        it: with partitions each model entity is named once.  Without them
        *dts* comes back as it is.
        """
        if not gmsh.model.getNumberOfPartitions():
            return [(int(d), int(t)) for d, t in dts]
        named = self._named(dts, what)
        return list(dict.fromkeys(self._source.get(e, e) for e in named))

    def entities(self, dts: Iterable[Sequence[int]], what: str,
                 dim: int) -> list[DimTag]:
        """*dts*, each followed by the partition entities cut from it.

        Read the elements of dimension *dim* of a target from these.  Raises
        ``ValueError`` if the mesh has that dimension and an entity of it has
        no elements, unless it is a curve without length.
        """
        named = self._named(dts, what)
        for d, t in named if dim <= _mesh_dim() else ():
            if d == dim and not _no_length(d, t) and not any(
                    _meshed(*e) for e in self._own((d, t))):
                raise _refusal(what, d, t)
        given = set(named)
        return [e for dt in named for e in (
            dt, *(p for p in self._own(dt)[1:] if p not in given))]

    def elements(self, dts: Iterable[Sequence[int]], what: str,
                 dim: int) -> list[tuple[int, int, int, np.ndarray]]:
        """The elements of :meth:`entities`: ``(dim, tag, type, nodes)`` for
        each model entity and Gmsh element type in it.

        A partitioned mesh gives them in the order of the plain one, by
        element tag: a search for the nearest host takes the first of those
        that are equally near.
        """
        found = self.entities(dts, what, dim)
        read = gmsh.model.mesh.getElements
        if not gmsh.model.getNumberOfPartitions():
            return [(d, t, int(etype), nodes) for d, t in found
                    for etype, _, nodes in zip(*read(d, t))]
        blocks: dict[DimTag, dict[int, list[tuple[np.ndarray, np.ndarray]]]] = {
            source: {} for source in self.sources(found, what)}
        for e in dict.fromkeys(found):
            for etype, tags, nodes in zip(*read(*e)):
                blocks[self._source.get(e, e)].setdefault(
                    int(etype), []).append((tags, nodes))
        rows = []
        for (d, t), types in blocks.items():
            for etype, pieces in sorted(types.items()):
                tags = _joined([p[0] for p in pieces])
                nodes = _joined([p[1] for p in pieces])
                rows.append((d, t, etype, nodes.reshape(len(tags), -1)[
                    np.argsort(tags)].ravel()))
        return rows

    def nodes(self, dts: Iterable[Sequence[int]], what: str, *,
              own_curves: bool = False) -> np.ndarray:
        """The mesh nodes of *dts*, boundary and embedded ones too, each once.

        Without partitions they come in the order that Gmsh gives them, then
        those that Gmsh leaves out; with partitions they are ascending.  An
        entity without elements raises with partitions and warns without them;
        for a point see the module docstring.  A curve without length gives
        its end node.

        *own_curves* is for the slave side of a contact.  Someone who builds a
        curve by hand can keep a node of its elements out of the slave set, by
        putting it on another entity.  With *own_curves* a curve of *dts* so
        gives only those nodes of its elements that Gmsh puts on it and on its
        ends, if there are any.  Gmsh shows other curves alike, and they miss
        a node too: one whose ends the mesh does not record, and one that
        ``remove_duplicate_nodes()`` or ``crack()`` changed.  So this warns of
        the nodes it leaves out.  See :meth:`_own_nodes` for a partitioned
        mesh.
        """
        named = self._named(dts, what)
        top = _mesh_dim()
        parts = {e: _with_elements(e, top) for e in named}
        if gmsh.model.getNumberOfPartitions():
            meshed = dict.fromkeys(p for ps in parts.values() for p in ps)
            loose = [e for e in parts
                     if own_curves and e[0] == 1 and e in meshed]
            for e in loose:
                del meshed[e]
            # a curve covers the partition entities cut from it
            loose = [e for e in loose
                     if e not in self._source or self._source[e] not in loose]
            ids = np.unique(_joined(self._partitioned(meshed, what)))
            return self._own_nodes(loose, ids, what) if loose else ids
        blocks: list[np.ndarray] = []
        rest: list[np.ndarray] = []
        off: dict[int, list[np.ndarray]] = {}
        bare: dict[DimTag, None] = {}
        for (d, t), ps in parts.items():
            found = gmsh.model.mesh.getNodes(
                d, t, includeBoundary=True, returnParametricCoord=False)[0]
            read = [gmsh.model.mesh.getElements(*p)[2] for p in ps]
            conn = [nodes for types in read for nodes in types]
            if read and all(read):
                found = found[np.isin(found, _joined(conn))]
                if own_curves and d == 1 and len(found):
                    off[t], conn = conn, []
            for (pd, pt), types in zip(ps, read):
                if types:
                    continue
                if pd == 0:
                    if not len(gmsh.model.mesh.getNodes(
                            0, pt, returnParametricCoord=False)[0]):
                        raise _refusal(what, pd, pt)
                elif not _no_length(pd, pt):
                    bare[pd, pt] = None
            if len(found):
                blocks.append(found)
                rest.extend(conn)
            else:
                blocks.extend(conn)
        if bare:
            warnings.warn(
                _message(what, list(bare), "nodes may be missing"),
                TargetWithoutElementsWarning, stacklevel=2)
        ids, first = np.unique(_joined(blocks + rest), return_index=True)
        _warn_left_out(off, ids, what, (
            "A curve built by hand can do this on purpose. Otherwise the "
            "nodes are missing: remove_duplicate_nodes() and crack() put "
            "them there, and a mesh from a .msh file of version 2.2 or from "
            "STKO does not say which points end a curve."))
        return ids[np.argsort(first)]

    def _own(self, entity: DimTag) -> tuple[DimTag, ...]:
        """*entity* and the partition entities cut from it."""
        return (entity, *self._pieces.get(entity, ()))

    def _named(self, dts: Iterable[Sequence[int]], what: str) -> list[DimTag]:
        named = [(int(d), int(t)) for d, t in dts]
        if self._known is None:
            self._known = self._read_model()
        for d, t in named:
            if (d, t) not in self._known:
                noun = _NOUN[d] if 0 <= d <= 3 else f"dimension {d}, tag"
                raise ValueError(f"{what}: {noun} {t} is not in the model.")
        return named

    def _read_model(self) -> set[DimTag]:
        from apeGmsh.mesh._fem_extract import _source_entity

        entities = [(int(d), int(t)) for d, t in gmsh.model.getEntities()]
        if gmsh.model.getNumberOfPartitions():
            for d, t in entities:
                # -1 for the cuts between partitions and for ghosts, whose
                # elements are not elements of the model
                source = _source_entity(d, t)
                if source not in (t, -1):
                    self._pieces.setdefault((d, source), []).append((d, t))
                    self._source[d, t] = (d, source)
        return set(entities)

    def _own_nodes(self, curves: list[DimTag], others: np.ndarray,
                   what: str) -> np.ndarray:
        """``own_curves`` of a partitioned mesh, for *curves*.

        ``partition()`` puts each node on the first entity whose elements use
        it, points first, then by tag.  So a node that was left out may now be
        on its curve, and one that was not may be on another.  This warns of
        the nodes it leaves out; *others* are nodes that the target has anyway.
        """
        from apeGmsh.mesh._fem_extract import _model_entity

        model: dict[DimTag, DimTag] = {}

        def entity_of(node: int) -> DimTag:
            d, t = gmsh.model.mesh.getNode(node)[2:4]
            at = (int(d), int(t))
            if at not in model:
                model[at] = _model_entity(*at)
            return model[at]

        kept = [others]
        off: dict[int, list[np.ndarray]] = {}
        for curve in curves:
            source = self._source.get(curve, curve)
            own = {source, *_boundary([source])}
            conn = np.unique(_joined(self._partitioned([curve], what)))
            on = np.array([entity_of(int(n)) in own for n in conn], dtype=bool)
            if on.any() and not on.all():
                off.setdefault(source[1], []).append(conn[~on])
                conn = conn[on]
            kept.append(conn)
        ids = np.unique(_joined(kept))
        _warn_left_out(off, ids, what, (
            "After partition() Gmsh no longer knows if a node was left out "
            "of its curve on purpose. Compare with the same model without "
            "partitions."))
        return ids

    def _partitioned(self, meshed: Iterable[DimTag],
                     what: str) -> list[np.ndarray]:
        """The connectivity of *meshed*, as ``partition()`` left it."""
        read: dict[DimTag, list[np.ndarray]] = {}

        def elements(entity: DimTag) -> bool:
            own = self._own(entity)
            for e in own:
                if e not in read:
                    read[e] = gmsh.model.mesh.getElements(*e)[2]
            return any(read[e] for e in own)

        for d, t in meshed:
            if elements((d, t)):
                continue
            if _no_length(d, t) and elements(_boundary([(d, t)])[0]):
                continue
            raise _refusal(what, d, t)
        return [conn for blocks in read.values() for conn in blocks]


def _warn_left_out(off: dict[int, list[np.ndarray]], ids: np.ndarray,
                   what: str, why: str) -> None:
    """Warn of the nodes in *off*, ``{curve: node arrays}``, that are not in
    *ids*."""
    lost = {t: np.setdiff1d(_joined(nodes), ids) for t, nodes in off.items()}
    lost = {t: nodes for t, nodes in lost.items() if len(nodes)}
    if lost:
        out = np.unique(_joined(list(lost.values())))
        names = ", ".join(f"Curve {t}" for t in sorted(lost)[:10])
        names += ", ..." * (len(lost) > 10)
        warnings.warn(
            f"{what}: Gmsh puts nodes {out[:10].tolist()} of {names} on "
            f"another entity, so they are left out ({len(out)} in all). {why}",
            UserWarning, stacklevel=4)


def _mesh_dim() -> int:
    """The highest dimension that has elements, 0 without a mesh."""
    return max((d for d in range(4)
                if len(gmsh.model.mesh.getElementTypes(d))), default=0)


def _with_elements(entity: DimTag, top: int) -> list[DimTag]:
    """*entity*, or what bounds it if the mesh stops at dimension *top*: a
    volume of a 2-D mesh has no elements, and its faces do."""
    layer = [entity]
    while layer and layer[0][0] > top:
        layer = list(dict.fromkeys(_boundary(layer)))
    return layer


def _meshed(dim: int, tag: int) -> bool:
    return len(gmsh.model.mesh.getElementTypes(dim, tag)) > 0


def _no_length(dim: int, tag: int) -> bool:
    """Whether the live geometry shows a pole of a sphere or a tip of a cone.
    Gmsh never meshes such a curve, and its one node is its end."""
    return (dim == 1 and gmsh.model.getType(dim, tag) == "Unknown"
            and len(set(_boundary([(dim, tag)]))) == 1)


def _refusal(what: str, dim: int, tag: int) -> ValueError:
    return ValueError(_message(what, [(dim, tag)], (
        "what it adds to the target is not known"), "elements" if dim else "node"))


def _message(what: str, bare: list[DimTag], effect: str,
             lack: str = "elements") -> str:
    names = ", ".join(f"{_NOUN[d]} {t}" for d, t in bare[:10])
    names += ", ..." * (len(bare) > 10)
    text = (f"{what}: Gmsh has no {lack} for {names}, so {effect}. Mesh it, "
            f"or leave it out of the target. If it was read from a .msh file, "
            f"save that file with Mesh.SaveAll: without it, a model with "
            f"physical groups loses the elements outside them.")
    if any(d == 1 for d, _ in bare):
        text += (" A curve without length, such as the pole of a sphere or "
                 "the tip of a cone, never has any: leave it out. Its node "
                 "is on the curves that end there.")
    return text


def _boundary(entities: list[DimTag]) -> list[DimTag]:
    return [(int(d), int(t)) for d, t in gmsh.model.getBoundary(
        entities, combined=False, oriented=False)]


def _joined(blocks: list[np.ndarray]) -> np.ndarray:
    if not blocks:
        return np.empty(0, dtype=np.int64)
    return np.concatenate([np.asarray(b, dtype=np.int64) for b in blocks])
