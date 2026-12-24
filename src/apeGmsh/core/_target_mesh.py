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

An entity can lack elements although the mesh has its dimension: it was never
meshed, or the ``.msh`` file it came from does not have them.  It raises
``ValueError``.  Only :meth:`TargetMesh.nodes` on a plain mesh takes the nodes
that Gmsh gives and warns, unless the entity is a point without a node.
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
                        and not _no_length(d, t):
                    raise _no_elements(what, d, t)
        given = set(named)
        return [e for dt in named for e in (
            dt, *(p for p in self._own(dt)[1:] if p not in given))]

    def nodes(self, dts: Iterable[Sequence[int]], what: str) -> np.ndarray:
        """The mesh nodes of *dts*, boundary and embedded ones too, each once.

        In first-seen order without partitions, and ascending with them.
        An entity without elements raises with partitions and warns without
        them (module docstring).  A curve without length gives its end node.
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
        bare: list[DimTag] = []
        for d, t in meshed:
            if _meshed(d, t):
                if d >= 2:  # nothing can be embedded in points and curves
                    blocks.extend(gmsh.model.mesh.getElements(d, t)[2])
            elif d == 0 and not len(gmsh.model.mesh.getNodes(
                    0, t, returnParametricCoord=False)[0]):
                raise _no_elements(what, d, t)
            elif not _no_length(d, t):
                bare.append((d, t))
        if bare:
            have = "has" if len(bare) == 1 else "have"
            warnings.warn(_message(what, bare, (
                f"{have} no elements in the mesh, so nodes may be missing")),
                TargetWithoutElementsWarning, stacklevel=2)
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
            if _no_length(d, t) and elements(_boundary([(d, t)])[0]):
                continue
            raise _no_elements(what, d, t)
        return [conn for blocks in read.values() for conn in blocks]


def _mesh_dim() -> int:
    """The highest dimension that has elements, 0 without a mesh."""
    return max((d for d in range(4)
                if len(gmsh.model.mesh.getElementTypes(d))), default=0)


def _meshed(dim: int, tag: int) -> bool:
    return len(gmsh.model.mesh.getElementTypes(dim, tag)) > 0


def _no_length(dim: int, tag: int) -> bool:
    """Whether this is the pole of a sphere or the tip of a cone.

    Gmsh does not mesh such a curve, and its one node is its end.  A mesh read
    from a ``.msh`` file does not show it.
    """
    return (dim == 1 and gmsh.model.getType(dim, tag) == "Unknown"
            and len(set(_boundary([(dim, tag)]))) == 1)


def _no_elements(what: str, dim: int, tag: int) -> ValueError:
    fault = ("has no node that Gmsh knows" if dim == 0 else
             "has no elements of its own")
    return ValueError(_message(what, [(dim, tag)], (
        f"{fault}, so what it adds to the target is not known")))


def _message(what: str, bare: list[DimTag], fault: str) -> str:
    names = ", ".join(f"{_NOUN[d]} {t}" for d, t in bare[:10])
    if len(bare) > 10:
        names += f" and {len(bare) - 10} more"
    text = (f"{what}: {names} {fault}. Mesh what is missing, or leave it out "
            f"of the target. If it was read from a .msh file, save that file "
            f"with Mesh.SaveAll set: without it, Gmsh writes only the "
            f"elements of the physical groups, if the model has any.")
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
