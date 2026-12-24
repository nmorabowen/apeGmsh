"""From the entities of a target to its mesh nodes and elements.

One rule: **the nodes of a target are the nodes of its own elements**, on a
plain mesh and on a partitioned one.  Asking Gmsh with
``getNodes(includeBoundary=True)`` breaks it in two ways:

* On any mesh it leaves out the nodes of entities *embedded* in the target
  (a wall foot in a slab), although the target's elements use them.
* ``partition()`` moves the mesh of each entity to new partition entities.
  Physical groups and labels follow it, but a raw ``(dim, tag)`` or a part
  still names the emptied entity.  And a node where partitions meet can sit
  on an entity that is in the boundary of no partition around it.

An entity of a dimension that the mesh has can lack elements of its own: it
was never meshed, or the ``.msh`` file it came from does not have them.  What
it adds to the target is then not known, and it raises ``ValueError``.  Only
:meth:`TargetMesh.nodes` on a plain mesh lets some through: points and curves,
which Gmsh reads right, and a surface if the elements of a volume behind it show
that Gmsh gives all of its nodes.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence

import gmsh
import numpy as np

DimTag = tuple[int, int]

_NOUN = ("Point", "Curve", "Surface", "Volume")


class TargetMesh:
    """The mesh of targets, for one resolve.

    The entities of the model are listed once, at the first lookup, however
    many targets are looked up.  Make a new one for every resolve: it does
    not notice a later change of the model or the mesh.

    ``dts`` is a list of ``(dim, tag)``, and ``what`` names the target in the
    errors (``"Mass target 'Slab'"``).  An entity that is not in the model
    raises ``ValueError``.
    """

    def __init__(self) -> None:
        self._known: set[DimTag] | None = None
        #: model entity -> the partition entities that were cut from it
        self._pieces: dict[DimTag, list[DimTag]] = {}

    def entities(self, dts: Iterable[Sequence[int]], what: str,
                 dim: int) -> list[DimTag]:
        """*dts*, each followed by the partition entities cut from it.

        Read the elements of dimension *dim* of a target from these.  Without
        partitions this is *dts* as given.  Raises ``ValueError`` if the mesh
        has dimension *dim* and an entity of that dimension has no elements,
        unless it is a curve without length.
        """
        named = self._named(dts, what)
        if dim <= _mesh_dim():
            for d, t in named:
                if d == dim and not any(
                        _meshed(*e) for e in self._own((d, t))) \
                        and not (d == 1 and _no_length(t)):
                    raise _no_elements(what, d, t)
        given = set(named)
        return [e for dt in named for e in (
            dt, *(p for p in self._own(dt)[1:] if p not in given))]

    def nodes(self, dts: Iterable[Sequence[int]], what: str) -> np.ndarray:
        """The mesh nodes of *dts*, boundary and embedded ones too, each once.

        In first-seen order without partitions, and ascending with them.
        Empty if there is no mesh on *dts*.  Raises ``ValueError`` if an
        entity lacks the elements that would name its nodes, with the
        exceptions in the module docstring.
        """
        named = self._named(dts, what)
        # A volume of a 2-D mesh has no elements, and its faces do.
        top = _mesh_dim()
        meshed: dict[DimTag, None] = {}
        layer = named
        while layer:
            meshed.update(dict.fromkeys(e for e in layer if e[0] <= top))
            above = [e for e in layer if e[0] > top]
            layer = _boundary(above) if above else []
        if gmsh.model.getNumberOfPartitions():
            return np.unique(_joined(self._partitioned(meshed, what)))
        blocks = [gmsh.model.mesh.getNodes(
            d, t, includeBoundary=True, returnParametricCoord=False)[0]
            for d, t in named]
        for d, t in meshed:
            if d < 2:  # nothing can be embedded in these
                continue
            if _meshed(d, t):
                blocks.extend(gmsh.model.mesh.getElements(d, t)[2])
            elif d == 3 or not _keeps_its_nodes(t):
                raise _no_elements(what, d, t)
        ids, first = np.unique(_joined(blocks), return_index=True)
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
        return set(entities)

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
            if d == 1 and _no_length(t) and elements(_boundary([(d, t)])[0]):
                continue
            raise _no_elements(what, d, t)
        return [conn for blocks in read.values() for conn in blocks]


def _mesh_dim() -> int:
    """The highest dimension that has elements, 0 without a mesh."""
    return max((d for d in range(4)
                if len(gmsh.model.mesh.getElementTypes(d))), default=0)


def _meshed(dim: int, tag: int) -> bool:
    return len(gmsh.model.mesh.getElementTypes(dim, tag)) > 0


def _above(dim: int, tag: int) -> list[int]:
    """The entities of dimension ``dim + 1`` that *tag* is a boundary of."""
    return [int(t) for t in gmsh.model.getAdjacencies(dim, tag)[0]]


def _no_length(curve: int) -> bool:
    """Whether *curve* is the pole of a sphere or the tip of a cone.

    Gmsh does not mesh such a curve, and its one node is its end.  In a mesh
    read from a file it looks like a closed curve whose elements are missing.
    That one has nodes of its own if a surface or volume around it is meshed.
    ``partition()`` takes them away, so this cannot tell the two apart then.
    """
    if len(set(_boundary([(1, curve)]))) != 1:
        return False
    if gmsh.model.getType(1, curve) == "Unknown":
        return True
    return (not gmsh.model.getNumberOfPartitions()
            and not len(gmsh.model.mesh.getNodes(1, curve)[0])
            and any(_meshed(2, s) or any(_meshed(3, v) for v in _above(2, s))
                    for s in _above(1, curve)))


def _keeps_its_nodes(surface: int) -> bool:
    """Whether Gmsh gives all nodes of a *surface* without elements.

    It leaves out those of entities embedded in it.  After a reload from a
    file ``getEmbedded`` no longer names an embedded point, nor anything from
    a binary file, so the facets of the volume behind the surface decide.
    """
    volumes = [v for v in _above(2, surface) if _meshed(3, v)]
    if not volumes:
        return False
    mesh, volume = gmsh.model.mesh, volumes[0]
    types, _, conns = mesh.getElements(3, volume)
    embedded = np.setdiff1d(
        _joined(conns), mesh.getNodes(3, volume, includeBoundary=True)[0])
    if not len(embedded):
        return True
    # Each of those nodes is inside the volume or on one of its surfaces.  In
    # the second case it is in facets of one element only, and all of their
    # nodes are on that surface.
    here = np.union1d(
        embedded, mesh.getNodes(2, surface, includeBoundary=True)[0])
    outside, elsewhere = [], []
    for corners in (3, 4):
        found = []
        for etype in types:
            n = len(mesh.getElementFaceNodes(
                etype, corners, volume, primary=True)) // corners
            if n:
                facets = mesh.getElementFaceNodes(
                    etype, corners, volume).reshape(n, -1)
                found.append(facets[np.isin(facets, embedded).any(axis=1)])
        if found:
            facets, count = np.unique(
                np.sort(np.concatenate(found), axis=1), axis=0,
                return_counts=True)
            facets = facets[count == 1]
            outside.append(facets.ravel())
            elsewhere.append(
                facets[~np.isin(facets, here).all(axis=1)].ravel())
    lost = np.setdiff1d(
        np.intersect1d(embedded, _joined(outside)), _joined(elsewhere))
    return not len(lost)


def _no_elements(what: str, dim: int, tag: int) -> ValueError:
    text = (f"{what}: {_NOUN[dim]} {tag} has no elements of its own, so what "
            f"it adds to the target is not known. Mesh it, or leave it out "
            f"of the target. A .msh file may lack its elements: if the model "
            f"has physical groups, Gmsh writes only their elements, unless "
            f"Mesh.SaveAll is set.")
    if dim == 1:
        text += (" A curve without length, such as the pole of a sphere or "
                 "the tip of a cone, never has any: leave it out. Its node "
                 "is on the curves that end there.")
    return ValueError(text)


def _boundary(entities: list[DimTag]) -> list[DimTag]:
    return [(int(d), int(t)) for d, t in gmsh.model.getBoundary(
        entities, combined=False, oriented=False)]


def _joined(blocks: list[np.ndarray]) -> np.ndarray:
    if not blocks:
        return np.empty(0, dtype=np.int64)
    return np.concatenate([np.asarray(b, dtype=np.int64) for b in blocks])
