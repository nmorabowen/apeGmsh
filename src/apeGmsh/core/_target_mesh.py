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

    def entities(self, dts: Iterable[Sequence[int]], what: str) -> list[DimTag]:
        """*dts*, each followed by the partition entities cut from it.

        Read the elements of a target from these.  Without partitions this
        is *dts* as given.  An entity may have no elements.
        """
        named = self._named(dts, what)
        given = set(named)
        return [e for dt in named for e in (
            dt, *(p for p in self._pieces.get(dt, ()) if p not in given))]

    def nodes(self, dts: Iterable[Sequence[int]], what: str) -> np.ndarray:
        """The mesh nodes of *dts*, boundary and embedded ones too, each once.

        In first-seen order without partitions, and ascending with them.
        Empty if there is no mesh on *dts*.  On a partitioned mesh, an
        entity that lacks the elements to name its nodes raises
        ``ValueError``.
        """
        named = self._named(dts, what)
        # A volume of a 2-D mesh has no elements, and its faces do.
        top = max((d for d in range(4)
                   if len(gmsh.model.mesh.getElementTypes(d))), default=0)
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
            if d >= 2:  # only these can have entities embedded in them
                blocks.extend(gmsh.model.mesh.getElements(d, t)[2])
        ids, first = np.unique(_joined(blocks), return_index=True)
        return ids[np.argsort(first)]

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
            own = (entity, *self._pieces.get(entity, ()))
            for e in own:
                if e not in read:
                    read[e] = gmsh.model.mesh.getElements(*e)[2]
            return any(read[e] for e in own)

        for d, t in meshed:
            if elements((d, t)):
                continue
            # The pole of a sphere or the tip of a cone is a curve of no
            # length.  Gmsh does not mesh it, and its one node is its end.
            ends = set(_boundary([(d, t)])) if d == 1 else set()
            if len(ends) == 1 and gmsh.model.getType(d, t) == "Unknown" \
                    and elements(ends.pop()):
                continue
            raise ValueError(
                f"{what}: {_NOUN[d]} {t} has no elements of its own, and on "
                f"a partitioned mesh its nodes cannot be found without them. "
                f"A .msh file may lack them: if the model has physical groups, "
                f"Gmsh writes only their elements, unless Mesh.SaveAll is set."
            )
        return [conn for blocks in read.values() for conn in blocks]


def _boundary(entities: list[DimTag]) -> list[DimTag]:
    return [(int(d), int(t)) for d, t in gmsh.model.getBoundary(
        entities, combined=False, oriented=False)]


def _joined(blocks: list[np.ndarray]) -> np.ndarray:
    if not blocks:
        return np.empty(0, dtype=np.int64)
    return np.concatenate([np.asarray(b, dtype=np.int64) for b in blocks])
