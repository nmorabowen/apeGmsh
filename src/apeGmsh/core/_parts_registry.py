"""
PartsRegistry — Instance management for multi-part workflows.

Replaces Assembly.py's instance storage, CAD import, fragmentation,
and node/face mapping.  Registered as ``g.parts``.

Four entry points for creating instances:

* ``with g.parts.part("beam"):`` — context manager, diff-based tracking
* ``g.parts.register("slab", [(3, tag)])`` — manual tagging
* ``g.parts.add(part_obj, label="col")`` — import a saved Part
* ``g.parts.import_step("file.step", label="col")`` — import CAD file

Usage::

    g = apeGmsh("bridge")
    g.begin()

    with g.parts.part("beam"):
        g.model.geometry.add_box(0, 0, 0, 1, 0.5, 10)

    g.parts.import_step("slab.step", label="slab", translate=(0, 0, 10))
    g.parts.fragment_all()

    # Build node map for constraint resolution
    fem = g.mesh.queries.get_fem_data(dim=3)
    nm  = g.parts.build_node_map(fem.nodes.ids, fem.nodes.coords)
"""
from __future__ import annotations

import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Collection, Iterable

import gmsh
import numpy as np

from ._parts_fragmentation import _PartsFragmentationMixin
from ._target_mesh import _NOUN, TargetMesh

if TYPE_CHECKING:
    from apeGmsh._session import _SessionBase
    from apeGmsh.core.Part import Part
    from apeGmsh.core._instance_edit import InstanceEdit

from apeGmsh._types import DimTag


# ---------------------------------------------------------------------------
# Instance dataclass  (same fields as Assembly's Instance)
# ---------------------------------------------------------------------------

@dataclass
class Instance:
    """Bookkeeping record for one part placement.

    Attributes
    ----------
    label       : unique name inside the session
    part_name   : name of the source Part or file stem
    file_path   : CAD file that was imported (None for inline parts)
    entities    : ``{dim: [tag, ...]}`` — updated in-place by fragment
    translate   : applied translation (dx, dy, dz)
    rotate      : applied rotation (angle_rad, ax, ay, az[, cx, cy, cz])
    properties  : arbitrary user metadata
    bbox        : axis-aligned bounding box (xmin, ymin, zmin, xmax, ymax, zmax)
    label_names : label names created for this instance (Tier 1
                  naming, e.g. ``["col_A.shaft", "col_A.top"]``).
                  Populated by ``_import_cad`` when the Part's CAD
                  file has a ``.apegmsh.json`` sidecar carrying
                  label definitions.  These are NOT solver-facing
                  physical groups — use ``g.labels.entities(name)``
                  to resolve entity tags, and
                  ``g.labels.promote_to_physical(name)`` to create
                  a solver PG when ready.
    """
    label: str
    part_name: str
    file_path: Path | None = None
    entities: dict[int, list[int]] = field(default_factory=dict)
    translate: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotate: tuple[float, ...] | None = None
    properties: dict[str, Any] = field(default_factory=dict)
    bbox: tuple[float, float, float, float, float, float] | None = None
    label_names: list[str] = field(default_factory=list)
    labels: "_InstanceLabels" = field(init=False, repr=False)
    edit: "InstanceEdit" = field(init=False, repr=False, default=None)  # type: ignore[assignment]
    #: What the part is made of: see ``PartsRegistry._made_of``.
    _shapes: "_Shapes | None" = field(
        init=False, repr=False, compare=False, default=None)

    def __post_init__(self) -> None:
        object.__setattr__(self, 'labels', _InstanceLabels(self))
        # ``edit`` is attached by the registry at registration time —
        # see ``PartsRegistry._register_instance``.  Defaults to None
        # for unregistered Instances (e.g. during construction).

    def __setattr__(self, name: str, value: Any) -> None:
        """``inst.edit`` sets ``bbox`` after each move, and nothing else tells
        the registry of it."""
        object.__setattr__(self, name, value)
        if name == "bbox" and self._shapes is not None:
            self.edit._registry._moved(self)


#: Kinds in ``Model._metadata`` of the booleans that tell the registry which
#: entities replaced which.
_TRACKED = frozenset({"fuse", "cut", "intersect", "fragment"})
#: The kinds of slice() and cut_by_surface(), which do not tell it.
_CUTS = frozenset({"slice_fragment", "cut_fragment", "cut_interface"})


@dataclass(eq=False)
class _Side:
    """An entity that bounds a shape directly, as a face does a volume."""
    tag: int
    size: float
    box: np.ndarray
    #: it bounded another entity too
    shared: bool


@dataclass(eq=False)
class _Shape:
    """An entity of a part that bounds no other of its entities, as it was
    when its tag was last known to be right."""
    dim: int
    tag: int
    #: None for an entity that the OCC kernel does not have
    form: "_Form | None"
    #: its entry in ``Model._metadata``
    entry: dict[str, Any] | None
    #: the entities of its dimension that shared a side with it
    beside: set[int] = field(default_factory=set)
    sides: list[_Side] = field(default_factory=list)
    #: it bounded nothing: not the face of a solid
    loose: bool = True
    #: the tag is known to be wrong
    lost: bool = False
    #: ``inst.edit`` moved what had the tag, and that was not this shape
    astray: bool = False


@dataclass(eq=False)
class _Shapes:
    """What a part is made of."""
    shapes: list[_Shape]
    #: ``Instance.entities`` when this was recorded
    when: dict[int, list[int]]


@dataclass(eq=False)
class _Form:
    """Size, place and proportions of one OCC entity."""
    size: float             # volume, area or length; 1 for a point
    centre: np.ndarray
    box: np.ndarray
    inertia: np.ndarray     # principal values, about the centre

    @classmethod
    def of(cls, dim: int, tag: int) -> "_Form":
        occ = gmsh.model.occ
        box = np.array(occ.getBoundingBox(dim, tag))
        if dim == 0:
            return cls(1., (box[:3] + box[3:]) / 2, box, np.zeros(3))
        return cls(occ.getMass(dim, tag),
                   np.array(occ.getCenterOfMass(dim, tag)), box,
                   np.linalg.eigvalsh(np.reshape(
                       occ.getMatrixOfInertia(dim, tag), (3, 3))))

    def is_brick(self, dim: int) -> bool:
        """Whether it fills its box, so that all that is in the box is of it."""
        sides = np.sort(self.box[3:] - self.box[:3])[3 - dim:]
        return bool(self.size >= (1 - 1e-6) * sides.prod())

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.box[3:] - self.box[:3]))

    def filled_by(self, size: float, centre: np.ndarray, rtol: float) -> bool:
        """Whether entities of this total *size* and *centre* fill it."""
        return bool(abs(size - self.size) <= rtol * self.size
                    and np.linalg.norm(centre - self.centre)
                    <= 10 * rtol * self.length + 1e-9 * np.abs(self.box).max())

    def same_kind(self, other: "_Form") -> bool:
        """Whether *other* can be this entity after a move."""
        return bool(abs(self.size - other.size) <= 1e-6 * self.size
                    and np.allclose(self.inertia, other.inertia, rtol=1e-5,
                                    atol=1e-5 * float(self.inertia.max())))

    def holds(self, boxes: np.ndarray) -> np.ndarray:
        """Which of *boxes* are inside its box.  The boxes of curved entities
        are not exact."""
        tol = 1e-3 * self.length + 1e-6
        return np.all((boxes[:, :3] >= self.box[:3] - tol)
                      & (boxes[:, 3:] <= self.box[3:] + tol), axis=1)

    def overlaps(self, boxes: np.ndarray) -> np.ndarray:
        """Which of *boxes* have more than a side in common with its box."""
        tol = 1e-3 * self.length + 1e-6
        flat = self.box[3:] - self.box[:3] <= 2 * tol
        return np.all(((boxes[:, :3] < self.box[3:] - tol)
                       & (boxes[:, 3:] > self.box[:3] + tol)) | flat, axis=1
                      ) & self.meets(boxes)

    def meets(self, boxes: np.ndarray) -> np.ndarray:
        """Which of *boxes* touch or overlap its box."""
        tol = 1e-6 * self.length + 1e-6
        return np.all((boxes[:, :3] <= self.box[3:] + tol)
                      & (boxes[:, 3:] >= self.box[:3] - tol), axis=1)


def _in_box(boxes: np.ndarray, box: Iterable[float]) -> np.ndarray:
    low, high = np.reshape(list(box), (2, 3))
    return np.all((boxes[:, :3] >= low - 1e-6)
                  & (boxes[:, 3:] <= high + 1e-6), axis=1)


class _Entities:
    """The OCC entities of the model with their forms, each read once."""

    def __init__(self) -> None:
        self._forms: dict[int, dict[int, _Form | None]] = {}
        self._tables: dict[int, tuple[np.ndarray, ...]] = {}
        #: the ``id`` of the part, the dimension and the box, for each shape
        #: on record
        self.places: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    def form(self, dim: int, tag: int) -> _Form | None:
        """None for an entity that the OCC kernel does not have."""
        if dim not in self._forms:
            self._forms[dim] = dict.fromkeys(
                t for _, t in gmsh.model.occ.getEntities(dim))
        known = self._forms[dim]
        if tag not in known:
            return None
        form = known[tag]
        if form is None:
            form = known[tag] = _Form.of(dim, tag)
        return form

    def table(self, dim: int) -> tuple[np.ndarray, ...]:
        """Tags, sizes, centres and boxes of all entities of *dim*."""
        if dim not in self._tables:
            tags = [t for _, t in gmsh.model.occ.getEntities(dim)]
            forms = [f for f in (self.form(dim, t) for t in tags) if f]
            self._tables[dim] = (
                np.array(tags, dtype=np.int64),
                np.array([f.size for f in forms]),
                np.array([f.centre for f in forms]).reshape(-1, 3),
                np.array([f.box for f in forms]).reshape(-1, 6))
        return self._tables[dim]


class _InstanceLabels:
    """Attribute-access helper for Part labels on an Instance.

    Accessed via ``inst.labels``.  Each Part label becomes an
    attribute that returns the prefixed label string ready to
    pass to any method::

        inst = g.parts.add(column, label="col")
        inst.labels.web            # -> "col.web"
        inst.labels.top_flange     # -> "col.top_flange"
        inst.labels.start_face     # -> "col.start_face"

    Typos raise ``AttributeError`` with the list of available
    labels.  Combined with the shared entity resolver, the user
    never types a raw label string.
    """

    __slots__ = ('_inst',)

    def __init__(self, inst: Instance) -> None:
        object.__setattr__(self, '_inst', inst)

    def __getattr__(self, name: str) -> str:
        inst = object.__getattribute__(self, '_inst')
        prefixed = f"{inst.label}.{name}"
        if prefixed in inst.label_names:
            return prefixed
        available = [
            n.split('.', 1)[1] for n in inst.label_names if '.' in n
        ]
        raise AttributeError(
            f"Instance '{inst.label}' has no label '{name}'. "
            f"Available: {available}"
        )

    def __dir__(self) -> list[str]:
        """Enable IDE autocomplete for available labels."""
        inst = object.__getattribute__(self, '_inst')
        return [
            n.split('.', 1)[1] for n in inst.label_names if '.' in n
        ]

    def __repr__(self) -> str:
        inst = object.__getattribute__(self, '_inst')
        names = [n.split('.', 1)[1] for n in inst.label_names if '.' in n]
        return f"InstanceLabels({names})"


def _top_shapes(entities: dict[int, list[int]]) -> dict[int, list[int]]:
    """Those of *entities* that bound no other of them."""
    from ._model_boolean import _boundary_closure

    low: set[DimTag] = set()
    for dim in (3, 2, 1):
        above = [(dim, t) for t in entities.get(dim, [])]
        low |= {e for e in _boundary_closure(above) if e[0] < dim}
    return {d: [t for t in ts if (d, t) not in low]
            for d, ts in entities.items()}


def _beside(dim: int, tag: int) -> set[int]:
    """The entities of dimension *dim* that share a side with this one."""
    if not dim or (dim, tag) not in gmsh.model.getEntities(dim):
        return set()
    return {int(t) for side in gmsh.model.getAdjacencies(dim, tag)[1]
            for t in gmsh.model.getAdjacencies(dim - 1, int(side))[0]} - {tag}


def _sides_of(dim: int, tag: int) -> list[_Side]:
    if not dim or (dim, tag) not in gmsh.model.getEntities(dim):
        return []
    occ = gmsh.model.occ
    known = {t for _, t in occ.getEntities(dim - 1)}
    return [
        _Side(t, occ.getMass(dim - 1, t) if dim > 1 else 1.,
              np.array(occ.getBoundingBox(dim - 1, t)),
              len(gmsh.model.getAdjacencies(dim - 1, t)[0]) > 1)
        for t in map(int, gmsh.model.getAdjacencies(dim, tag)[1]) if t in known]


def _is_loose(dim: int, tag: int) -> bool:
    """Whether it bounds nothing, as a shell or a frame does."""
    return dim == 3 or (dim, tag) not in gmsh.model.getEntities(dim) or (
        not len(gmsh.model.getAdjacencies(dim, tag)[0]))


def _shapes_of(inst: Instance) -> list[_Shape]:
    return [] if inst._shapes is None else inst._shapes.shapes


@dataclass(eq=False)
class _Found:
    """Where a shape of a part is now."""
    part: Instance
    shape: _Shape
    #: None if it is not known
    entities: list[DimTag] | None = None
    #: found by the place it had, not by its tag
    by_place: bool = False
    #: found by its tag, in another place
    moved: bool = False
    #: the size of what is not there any more
    missing: float = 0.
    #: what is in its place can be of another part
    refused: bool = False
    #: why the entities can be wrong
    doubt: str | None = None


class _PartMap(dict[str, Any]):
    """``{part label: nodes or faces}``.

    A part whose nodes or faces are not known is in :attr:`refused`, with the
    reason.  ``map[label]`` raises it, and ``label in map`` is true, so that no
    verb goes on to look for another target of that name.  Iteration and
    ``get`` leave the part out: a model that does not use it is right.  For
    the same reason ``map[label]`` gives the warnings about a part that are in
    :attr:`doubts`, and building the map does not.
    """

    def __init__(self) -> None:
        super().__init__()
        self.refused: dict[str, str] = {}
        self.doubts: dict[str, list[Warning]] = {}

    def __bool__(self) -> bool:
        return bool(len(self) or self.refused)

    def __getitem__(self, label: str) -> Any:
        for doubt in self.doubts.get(label, ()):
            warnings.warn(doubt, stacklevel=2)
        return super().__getitem__(label)

    def __contains__(self, label: object) -> bool:
        return super().__contains__(label) or label in self.refused

    def __missing__(self, label: str) -> Any:
        if label in self.refused:
            raise ValueError(self.refused[label])
        raise KeyError(label)


# ---------------------------------------------------------------------------
# PartsRegistry composite
# ---------------------------------------------------------------------------

class PartsRegistry(_PartsFragmentationMixin):
    """Instance management composite — registered as ``g.parts``."""

    def __init__(self, parent: "_SessionBase") -> None:
        self._parent = parent
        self._instances: dict[str, Instance] = {}
        self._counter: int = 0
        #: Entities that are known to be of a part or of a boolean.  Another
        #: one can be of ``remove_duplicates()``: see :meth:`_is_new`.
        self._known: set[DimTag] = set()

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def instances(self) -> dict[str, Instance]:
        """Read-only view of all instances."""
        return dict(self._instances)

    # ------------------------------------------------------------------
    # Internal: instance registration with edit-composite wiring
    # ------------------------------------------------------------------

    def _register_instance(self, inst: Instance) -> Instance:
        """Add ``inst`` to the registry and attach an ``InstanceEdit``.

        All entry points (context manager, register, add, import_step,
        SectionsBuilder) funnel through here so every Instance has
        ``inst.edit`` wired up at registration time.
        """
        # Phase 3B.2d / ADR 0038 — parts registration is build-phase
        # only; the chain-phase broker carries its own immutable
        # ``parts.maps`` snapshot.
        from ._compose_errors import chain_phase_guard
        chain_phase_guard(
            self._parent, f"g.parts.<register>({inst.label})"
        )
        from ._instance_edit import InstanceEdit

        self._instances[inst.label] = inst
        object.__setattr__(inst, 'edit', InstanceEdit(inst, self))
        model = _Entities()
        self._record_shapes(inst, [
            self._shape(d, t, model) for d, ts in _top_shapes(inst.entities).items()
            for t in ts])
        self._known |= {(s.dim, s.tag) for s in _shapes_of(inst)}
        return inst

    # ------------------------------------------------------------------
    # Entry point 1: Context manager (inline geometry)
    # ------------------------------------------------------------------

    @contextmanager
    def part(self, label: str):
        """Track entities created inside the block as a named part.

        Yields the label string.  After the block, any entities that
        exist now but didn't before are stored as an Instance.

        Example::

            with g.parts.part("beam"):
                g.model.geometry.add_box(0, 0, 0, 1, 0.5, 10)
        """
        if label in self._instances:
            raise ValueError(f"Part label '{label}' already exists.")

        before = {d: set(t for _, t in gmsh.model.getEntities(d)) for d in range(4)}
        yield label
        after = {d: set(t for _, t in gmsh.model.getEntities(d)) for d in range(4)}

        entities: dict[int, list[int]] = {}
        for d in range(4):
            new_tags = sorted(after[d] - before[d])
            if new_tags:
                entities[d] = new_tags

        dimtags = [(d, t) for d, tags in entities.items() for t in tags]
        inst = Instance(
            label=label,
            part_name=label,
            entities=entities,
            bbox=self._compute_bbox(dimtags) if dimtags else None,
        )
        self._register_instance(inst)

    # ------------------------------------------------------------------
    # Entry point 2: Manual registration
    # ------------------------------------------------------------------

    def register(
        self,
        name: str,
        dimtags: list[DimTag] | None = None,
        *,
        label: str | None = None,
        pg: str | None = None,
        dim: int | None = None,
    ) -> Instance:
        """Tag existing entities under a part name.

        Exactly one of ``dimtags``, ``label``, or ``pg`` must be given.

        Parameters
        ----------
        name : str
            Unique part name.
        dimtags : list of (dim, tag), optional
            Entities to assign directly.  Also accepted positionally
            as the second argument.
        label : str, optional
            Name of an apeGmsh label (``g.labels``) whose entities
            should be adopted.
        pg : str, optional
            Name of a physical group (``g.physical``) whose entities
            should be adopted.
        dim : int, optional
            Forwarded to ``g.labels.entities(label, dim=dim)`` when
            using ``label=`` and the label spans multiple dimensions.

        Returns
        -------
        Instance
        """
        provided = sum(x is not None for x in (dimtags, label, pg))
        if provided != 1:
            raise TypeError(
                "register() requires exactly one of dimtags=, label=, "
                f"or pg= (got {provided})."
            )

        if label is not None:
            labels_comp = self._parent.labels
            if dim is not None:
                tags = labels_comp.entities(label, dim=dim)
                resolved: list[DimTag] = [(dim, int(t)) for t in tags]
            else:
                # Raises ValueError on multi-dim, KeyError on missing
                labels_comp.entities(label)
                resolved = []
                for d in range(4):
                    try:
                        d_tags = labels_comp.entities(label, dim=d)
                    except KeyError:
                        continue
                    resolved = [(d, int(t)) for t in d_tags]
                    break
        elif pg is not None:
            physical = self._parent.physical
            resolved = []
            for d in range(4):
                pg_tag = physical.get_tag(d, pg)
                if pg_tag is None:
                    continue
                resolved.extend(
                    (d, int(t)) for t in physical.get_entities(d, pg_tag)
                )
            if not resolved:
                raise KeyError(f"No physical group named {pg!r}.")
            pg_dims = {d for d, _ in resolved}
            if len(pg_dims) > 1:
                raise ValueError(
                    f"Physical group {pg!r} exists at multiple "
                    f"dimensions {sorted(pg_dims)}. Multi-dimensional "
                    f"physical groups are not supported."
                )
        else:
            resolved = [(int(d), int(t)) for d, t in dimtags]

        if name in self._instances:
            raise ValueError(f"Part label '{name}' already exists.")

        # Ownership check — each entity can belong to at most one part
        for d, t in resolved:
            for existing_label, existing_inst in self._instances.items():
                if t in existing_inst.entities.get(d, []):
                    raise ValueError(
                        f"Entity (dim={d}, tag={t}) already belongs to "
                        f"part '{existing_label}'. Remove it first."
                    )

        entities: dict[int, list[int]] = {}
        for d, t in resolved:
            entities.setdefault(d, []).append(t)

        inst = Instance(
            label=name,
            part_name=name,
            entities=entities,
            bbox=self._compute_bbox(resolved) if resolved else None,
        )
        self._register_instance(inst)
        return inst

    # ------------------------------------------------------------------
    # Entry point 3: Adopt existing model geometry
    # ------------------------------------------------------------------

    def from_model(
        self,
        label: str,
        *,
        dim: int | None = None,
        tags: list[int] | None = None,
    ) -> Instance:
        """Adopt entities already in the Gmsh session as a named part.

        Useful after ``g.model.io.load_step()`` or ``g.model.io.load_iges()``
        when you want the imported geometry tracked for constraints
        and fragmentation.

        Parameters
        ----------
        label : str
            Part name.
        dim : int, optional
            Dimension to adopt.  If None, adopts all dimensions.
        tags : list[int], optional
            Specific entity tags to adopt.  If None, adopts all
            **untracked** entities (not already assigned to a part).

        Returns
        -------
        Instance

        Examples
        --------
        ::

            # Load geometry, then adopt it
            g.model.io.load_step("bracket.step")
            g.parts.from_model("bracket")

            # Adopt only specific volumes
            g.parts.from_model("slab", dim=3, tags=[1, 2])
        """
        if label in self._instances:
            raise ValueError(f"Part label '{label}' already exists.")

        # Collect already-tracked tags per dim
        tracked: dict[int, set[int]] = {}
        for inst in self._instances.values():
            for d, ts in inst.entities.items():
                tracked.setdefault(d, set()).update(ts)

        # Determine which dims to scan
        dims = [dim] if dim is not None else list(range(4))

        entities: dict[int, list[int]] = {}
        for d in dims:
            all_tags_d = [t for _, t in gmsh.model.getEntities(d)]
            if tags is not None:
                # User specified exact tags — use them
                adopted = [t for t in all_tags_d if t in tags]
            else:
                # Adopt untracked entities
                adopted = [t for t in all_tags_d if t not in tracked.get(d, set())]
            if adopted:
                entities[d] = sorted(adopted)

        if not entities:
            import warnings
            warnings.warn(
                f"No entities to adopt for part '{label}'.  "
                f"All entities are already tracked or the session is empty.",
                stacklevel=2,
            )

        dimtags = [(d, t) for d, ts in entities.items() for t in ts]
        inst = Instance(
            label=label,
            part_name=label,
            entities=entities,
            bbox=self._compute_bbox(dimtags) if dimtags else None,
        )
        self._register_instance(inst)
        return inst

    # ------------------------------------------------------------------
    # Entry point 4: Import a Part object
    # ------------------------------------------------------------------

    def add(
        self,
        part: "Part",
        *,
        label: str | None = None,
        translate: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotate: tuple[float, ...] | None = None,
        highest_dim_only: bool = False,
    ) -> Instance:
        """Import a saved Part into the session.

        Parameters
        ----------
        part : Part
            Must have been ``save()``-d to disk.
        label : str, optional
            Auto-generated as ``"{part.name}_1"`` if omitted.
        translate, rotate : placement transforms.
        highest_dim_only : import only the highest dimension; the
            default (False) also imports free lower-dimension shapes
            (beam / column curves beside a shell).
        """
        if not part.has_file:
            hint = (
                "Call part.save('file.step') explicitly"
                if not getattr(part, "_auto_persist", True)
                else
                "Exit the Part's `with` block (or call part.end()) "
                "before calling parts.add(part) so auto-persist can "
                "write the tempfile, OR call part.save('file.step') "
                "explicitly"
            )
            raise FileNotFoundError(
                f"Part '{part.name}' has no file to import.  {hint}."
            )
        if label is None:
            self._counter += 1
            label = f"{part.name}_{self._counter}"
        # part.has_file was checked above; this implies file_path
        # is not None. Narrow the type for mypy.
        assert part.file_path is not None
        return self._import_cad(
            file_path=part.file_path,
            label=label,
            part_name=part.name,
            translate=translate,
            rotate=rotate,
            highest_dim_only=highest_dim_only,
            properties=dict(part.properties),
        )

    # ------------------------------------------------------------------
    # Entry point 5b: Parametric plane-wave box (soil + absorbing skin)
    # ------------------------------------------------------------------

    def add_plane_wave_box(
        self,
        *,
        x: tuple[float, int],
        y: tuple[float, int],
        z,
        skin_thickness=None,
        center: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotation_z_deg: float = 0.0,
        name: str | None = None,
        names: dict[str, str] | None = None,
        apply_transfinite: bool = True,
    ):
        """Build a structured soil box wrapped by an ASDAbsorbingBoundary skin.

        A *plane-wave box* is an axis-aligned structured soil box plus a
        one-element-thick absorbing **offset shell** on its five truncation
        faces (the local ``+Z`` top is the free surface and is never shelled).
        Soil + shell form one rectangular block; the shell is decomposed into
        face / vertical-edge / bottom-edge / bottom-corner regions, each tagged
        with its OpenSees ``btype``.  The companion bridge element
        (``ASDAbsorbingBoundary3D``) fans out one element per skin-region hex.

        Built directly in the live session (no Part/STEP round-trip); pairs with
        — but does not use — :meth:`add_DRM_box`.  See ADR 0054.

        Parameters
        ----------
        x, y : (size, n_elements)
            Lateral soil extent (symmetric, centred) and element count.
        z : (depth, n_elements) | list[(depth, n_elements)]
            Vertical soil extent (downward, free surface at the top) and element
            count.  Pass a top → bottom ``list`` of layers for a stratified column
            (e.g. ``z=[(15, 3), (25, 5)]``); each layer gets its own soil + lateral
            skin PGs, so it can take its own absorbing material via
            ``ops.element.absorbing_boundary(materials=[m0, m1, …])`` (ADR 0054 AB-1c).
        skin_thickness : float | (tx, ty, tz) | None
            Absorbing-skin thickness.  ``None`` (default) matches the adjacent
            soil element size per face.  A skin much thicker than the adjacent
            soil element warns (`WarnAbsorbingSkinAspect`) — it absorbs poorly.
        center : (cx, cy, cz)
            World location of the soil top-face centre (free surface).
        rotation_z_deg : float
            Must be ``0`` — the ASDAbsorbingBoundary3D element requires
            boundary-face normals along global X or Y, so a rotated absorbing
            box is rejected by the solver.
        name, names, apply_transfinite :
            PG-name prefix, per-PG override dict, and transfinite toggle —
            mirroring :meth:`add_DRM_box`.

        Returns
        -------
        AbsorbingSkinResult
            PG names (``soil_pg``, ``skin_pgs`` by btype, ``skin_all_pg``,
            ``bottom_pgs``, ``free_surface_pg``), ``axes``, and placement.

        Example
        -------
        ::

            res = g.parts.add_plane_wave_box(
                x=(605, 22), y=(605, 20), z=(420, 16),
            )
            g.mesh.generation.generate(dim=3)
            # res.skin_pgs["L"], res.skin_all_pg, res.bottom_pgs ...
        """
        from apeGmsh.parts.plane_wave_box import build_plane_wave_box

        return build_plane_wave_box(
            self._parent,
            x=x, y=y, z=z,
            skin_thickness=skin_thickness,
            center=center,
            rotation_z_deg=rotation_z_deg,
            name=name,
            names=names,
            apply_transfinite=apply_transfinite,
        )

    def add_DRM_box_from_h5drm(
        self,
        *,
        h5drm: str,
        crd_scale: float = 1000.0,
        buffer: int = 0,
        absorbing: bool = False,
        name: str | None = None,
        names: dict[str, str] | None = None,
        apply_transfinite: bool = True,
    ):
        """Build a structured soil box matched to an ``.h5drm`` station grid.

        Reads a ShakerMaker-style ``.h5drm`` DRM dataset and builds, in the live
        session, a single transfinite hex box whose nodes land EXACTLY on the
        dataset stations (so OpenSees' H5DRM node-matching is trivial), tags the
        soil volume + the six outer boundary faces (the dataset "b" shell) as
        physical groups, and returns the **frame contract** the matching
        ``ops.pattern.H5DRM(...)`` consumes — so the user never re-derives the
        km→m / centred / z-down handshake.  See ADR 0066.

        The dataset-keyed sibling of the parametric :meth:`add_DRM_box` (an SSI
        inner/transition/outer layout, NOT keyed to a dataset).  Geometry + PGs
        only — assign the soil material and elements via the bridge
        (``ops.nDMaterial`` + ``ops.element.stdBrick(pg=result.soil_pg)``).

        Parameters
        ----------
        h5drm : str
            Path to the ``.h5drm`` dataset (``DRM_Data/{xyz,internal}`` +
            ``DRM_Metadata/drmbox_x0``).  The station grid must be a complete,
            uniform, isotropic regular grid.
        crd_scale : float
            Station-units → model-units scale.  ShakerMaker stations are in km,
            FE models in m ⇒ default ``1000.0``.
        buffer : int
            Number of exterior soil layers to add OUTWARD on the four sides + the
            bottom (never the free surface), at the same grid spacing.  ``0``
            (default) builds just the inner DRM box.  A free DRM box diverges
            (rigid-body null-space excited by the residual), so a real run needs a
            buffer + a far boundary: the buffer hexes carry only NON-dataset
            nodes, so H5DRM excludes them from the effective-force set
            (H5DRMLoadPattern.cpp:580).  Apply the boundary on
            ``result.exterior_pgs`` via the bridge (``ops.fix`` for the validated
            fixed far field).
        absorbing : bool
            When ``True`` (requires ``buffer >= 1``), wrap the buffered box in a
            one-element **ASD absorbing skin** (btype-tagged ghost layer) on the
            sides + bottom — the production-SSI boundary (ADR 0054).  The skin
            sits on the buffer's outer (NON-dataset) faces, so it never lands on
            the DRM ``b`` shell.  ``result.skin`` is then an ``AbsorbingSkinResult``
            ready for ``ops.element.absorbing_boundary(skin=result.skin, ...)`` +
            the staged ``s.activate_absorbing()`` flip.
        name, names, apply_transfinite :
            PG-name prefix, per-PG override dict, and transfinite toggle —
            mirroring :meth:`add_DRM_box`.

        Returns
        -------
        DRMBoxFromH5Result
            ``soil_pg``, ``boundary_pgs`` (by face key), ``boundary_all_pg``,
            ``free_surface_pg``, ``exterior_pgs`` (sides+bottom), the frame
            contract (``crd_scale`` / ``transform`` / ``x0`` / ``center``), and
            the grid descriptor (``origin`` / ``spacing`` / ``counts``).

        Example
        -------
        ::

            drm = g.parts.add_DRM_box_from_h5drm("motions.h5drm")
            g.mesh.generation.generate(dim=3)
            fem = g.mesh.queries.get_fem_data(dim=3)
            ops = apeSees(fem)
            soil = ops.nDMaterial.ElasticIsotropic(E=E, nu=nu, rho=rho)
            ops.element.stdBrick(pg=drm.soil_pg, material=soil)
            with ops.pattern.H5DRM(h5drm="motions.h5drm"):   # defaults match drm
                pass
        """
        from apeGmsh.parts.h5drm_box import build_drm_box_from_h5drm

        return build_drm_box_from_h5drm(
            self._parent,
            h5drm=h5drm,
            crd_scale=crd_scale,
            buffer=buffer,
            absorbing=absorbing,
            name=name,
            names=names,
            apply_transfinite=apply_transfinite,
        )

    def add_station_soil_box(
        self,
        lattice,
        *,
        drm: bool = True,
        exterior=None,
        boundary: str = "fixed",
        skin_thickness=None,
        nearfield=None,
        pit=None,
        name: str = "soil",
        apply_transfinite: bool = True,
    ):
        """Build a soil box whose DRM layer sits on the stations of an ``.h5drm``.

        One builder, two configurations sharing one interior (ADR 0118):

        * ``drm=True`` — interior + a one-cell DRM layer between the file's
          two station shells + ``exterior`` + a ``"fixed"`` (PG for
          ``ops.fix``) or ``"absorbing"`` (ASD skin) outer boundary. Every
          DRM-layer node is a station; no other node is near one.
        * ``drm=False`` — the same interior wrapped by an absorbing skin
          (``boundary="absorbing"``, base input on ``result.skin.bottom_pgs``),
          no DRM layer, no exterior.

        Parameters
        ----------
        lattice : SoilLattice
            ``SoilLattice.from_h5drm(path, crd_scale=, transform=, x0=)``
            with the values the deck's ``pattern H5DRM`` carries, or
            ``SoilLattice.regular(lo=, hi=, spacing=)`` for a box with no file.
        drm : bool
            Build the DRM layer (needs a lattice from an ``.h5drm`` and an
            ``exterior``).
        exterior : Exterior | None
            ``Exterior(thickness, size)``; ``thickness`` is ``t`` or
            ``(lateral, bottom)``.
        boundary : {"fixed", "absorbing", "none"}
            Outer boundary of the soil. ``"absorbing"`` needs a z-up lattice
            (the ASD skin's ``B`` face is its min-z face); a z-down one is
            refused.
        skin_thickness : float | (tx, ty, tz) | None
            Absorbing skin thickness; ``None`` = the adjacent cell size.
        nearfield : NearField | None
            A block in a hole of the lattice with its own spacing, tied by
            ``ASDEmbeddedNodeElement`` (``couple="embedded"``).
        pit : Pit | None
            A void reaching the free surface, cut from the near-field block
            (or from the lattice when its planes are lattice lines).
        name : str
            PG-name prefix (``"<name>_domain"``, ``"<name>_drm"``, ...).

        Returns
        -------
        StationSoilBoxResult
            PG names, ``frame.pattern_kwargs()`` for ``ops.pattern.H5DRM``,
            the absorbing ``skin``, expected hex / node counts and
            ``station_check(fem)``, the check of the meshed DRM layer against
            the stations.

        Example
        -------
        ::

            from apeGmsh.parts import SoilLattice, Exterior, NearField, Pit
            lat = SoilLattice.from_h5drm(
                "motion.h5drm", crd_scale=1e6,
                transform=((0, 1, 0), (1, 0, 0), (0, 0, -1)),
                x0=(22000.0, 15500.0, 0.0))
            soil = g.parts.add_station_soil_box(
                lat, exterior=Exterior((22500.0, 22500.0), 4500.0),
                nearfield=NearField(lo=(-13000.0, -19500.0, -27500.0),
                                    hi=(57000.0, 50500.0, 0.0),
                                    size=(2500.0, 2500.0, 1000.0)),
                pit=Pit(lo=(0.0, 0.0, -6000.0), hi=(44000.0, 31000.0, 0.0)))
            # mesh; fem = ...get_fem_data(dim=3); soil.station_check(fem);
            # apeSees(fem); stdBrick on soil.domain_pg;
            # ops.fix(pg=soil.boundary_pg, dofs=(1, 1, 1));
            # ops.pattern.H5DRM(factor=1000.0, **soil.frame.pattern_kwargs())
        """
        from apeGmsh.parts.station_box import build_station_soil_box

        return build_station_soil_box(
            self._parent, lattice,
            drm=drm, exterior=exterior,
            boundary=boundary,  # type: ignore[arg-type]
            skin_thickness=skin_thickness, nearfield=nearfield, pit=pit,
            name=name, apply_transfinite=apply_transfinite,
        )

    def add_absorbing_shell(
        self,
        *,
        box,
        element_size,
        skin_thickness=None,
        faces: tuple[str, ...] | None = None,
        layers: list[tuple[float, int]] | None = None,
        name: str | None = None,
        names: dict[str, str] | None = None,
        apply_transfinite: bool = True,
    ):
        """Weld a one-element ASDAbsorbingBoundary skin onto your own soil box.

        The *bring-your-own-box* counterpart to :meth:`add_plane_wave_box`: you
        build the soil box (its placement, PGs, the material/structure you later
        put on it), and this wraps a one-element-thick absorbing **skin** onto its
        five truncation faces — the local ``+Z`` top is the free surface and is
        never shelled.  Returns the *same* :class:`AbsorbingSkinResult` as
        :meth:`add_plane_wave_box`, so the bridge element
        (``ops.element.absorbing_boundary``) and the staged flip
        (``s.activate_absorbing``) consume it identically.  See ADR 0054 (AB-1b).

        The skin discretization is **size-based** and (re)applied to box + skin
        together after the weld: gmsh cannot report transfinite counts back and
        the boolean ``fragment`` renumbers entities, so the box's prior mesh state
        is irrelevant — this call makes box + skin one structured hex region.

        Parameters
        ----------
        box :
            The soil box — a PG / label name or a volume handle.  Must resolve to
            exactly **one axis-aligned rectangular** volume (fail-loud otherwise;
            rotated / curved / multi-volume boxes are out of scope for this slice).
        element_size : float | (sx, sy, sz)
            Target soil element size; sets the structured node counts on box+skin.
        skin_thickness : float | (tx, ty, tz) | None
            Absorbing-skin thickness.  ``None`` (default) matches ``element_size``
            per axis (one element thick).
        faces : tuple[str, ...] | None
            Restrict the skin to a subset of ``("L","R","F","K","B")`` (e.g. omit a
            symmetry plane).  ``None`` (default) shells all five truncation faces.
        layers : list[(depth, n_elements)] | None
            Stratify the box top → bottom (depths must sum to the box's z-extent).
            Slices the box into per-layer soil volumes and splits the lateral skin
            per layer, so each layer can take its own absorbing material via
            ``ops.element.absorbing_boundary(materials=[m0, m1, …])`` (ADR 0054
            AB-1c).  ``None`` (default) = homogeneous.
        name, names, apply_transfinite :
            PG-name prefix, per-PG override dict, and transfinite toggle — mirroring
            :meth:`add_plane_wave_box`.  When ``box`` is a name, ``soil_pg`` is
            reported as that name (no duplicate PG is created).

        Returns
        -------
        AbsorbingSkinResult
            PG names (``soil_pg``, ``skin_pgs`` by btype, ``skin_all_pg``,
            ``bottom_pgs``, ``free_surface_pg``), ``axes``, and placement.

        Example
        -------
        ::

            g.model.geometry.add_box(0, 0, -40, 20, 20, 40, label="soil")
            res = g.parts.add_absorbing_shell(box="soil", element_size=2.5)
            g.mesh.generation.generate(dim=3)
            # res.skin_all_pg, res.bottom_pgs, res.free_surface_pg ...
        """
        from apeGmsh.parts.plane_wave_box import build_absorbing_shell

        return build_absorbing_shell(
            self._parent,
            box=box,
            element_size=element_size,
            skin_thickness=skin_thickness,
            faces=faces,
            layers=layers,
            name=name,
            names=names,
            apply_transfinite=apply_transfinite,
        )

    def add_plane_wave_box_2d(
        self,
        *,
        x: tuple[float, int],
        y,
        skin_thickness=None,
        center: tuple[float, float] = (0.0, 0.0),
        rotation_z_deg: float = 0.0,
        name: str | None = None,
        names: dict[str, str] | None = None,
        apply_transfinite: bool = True,
    ):
        """Build a 2D plane-strain soil box wrapped by an absorbing skin.

        The 2D sibling of :meth:`add_plane_wave_box` (ADR 0054, AB-5): a
        structured soil rectangle in the global **X–Y plane at z = 0** (X
        lateral, Y vertical, free surface at the local top ``y = 0``) plus a
        one-element-thick absorbing skin on its three truncation faces.
        Skin regions carry the 2D btypes — ``L`` = min-X, ``R`` = max-X,
        ``B`` = min-Y, corners ``BL``/``BR`` — and fan out to
        ``ASDAbsorbingBoundary2D`` quads via
        ``ops.element.absorbing_boundary(skin=…, thickness=…)`` (the 2D
        element needs the out-of-plane slab thickness).

        Parameters
        ----------
        x : (size, n_elements)
            Lateral soil extent (symmetric, centred) and element count.
        y : (depth, n_elements) | list[(depth, n_elements)]
            Vertical soil extent (downward, free surface at the top).  Pass a
            top → bottom ``list`` of layers for a stratified column; each
            layer gets its own soil + lateral skin PGs for per-layer
            absorbing materials (``materials=[…]``).
        skin_thickness : float | (tx, ty) | None
            Absorbing-skin thickness.  ``None`` (default) matches the
            adjacent soil element size per face.
        center : (cx, cy)
            World location of the soil top-face centre (free surface).
        rotation_z_deg : float
            Must be ``0`` — the ASDAbsorbingBoundary2D element has **no**
            distortion handling (it sizes itself from sorted nodal x/y
            coordinates), so a rotated skin runs with silently wrong terms.
        name, names, apply_transfinite :
            PG-name prefix, per-PG override dict, and transfinite toggle.

        Returns
        -------
        AbsorbingSkinResult
            Same shape as the 3D result (``ndm == 2``; ``free_surface_pg``
            is a dim-1 edge PG).

        Example
        -------
        ::

            res = g.parts.add_plane_wave_box_2d(x=(100, 20), y=(50, 10))
            g.mesh.generation.generate(dim=2)
            # res.skin_pgs -> {"B": ..., "L": ..., "R": ..., "BL": ..., "BR": ...}
        """
        from apeGmsh.parts.plane_wave_box import build_plane_wave_box_2d

        return build_plane_wave_box_2d(
            self._parent,
            x=x, y=y,
            skin_thickness=skin_thickness,
            center=center,
            rotation_z_deg=rotation_z_deg,
            name=name,
            names=names,
            apply_transfinite=apply_transfinite,
        )

    def add_absorbing_shell_2d(
        self,
        *,
        box,
        element_size,
        skin_thickness=None,
        faces: tuple[str, ...] | None = None,
        layers: list[tuple[float, int]] | None = None,
        name: str | None = None,
        names: dict[str, str] | None = None,
        apply_transfinite: bool = True,
    ):
        """Weld a one-element absorbing skin onto your own 2D soil rectangle.

        The bring-your-own-box 2D entry (ADR 0054, AB-5), mirroring
        :meth:`add_absorbing_shell`: ``box`` must resolve to exactly one
        axis-aligned rectangular **surface** lying flat in a ``z = const``
        plane.  The skin goes on the ``L``/``R``/``B`` truncation edges (the
        top is the free surface); ``faces=`` restricts it (subset of
        ``("L", "R", "B")``, e.g. drop a symmetry edge).  ``layers``
        stratifies box + lateral skin top → bottom (depths must sum to the
        box's y-extent).  Discretization is size-based and (re)applied to
        box + skin together after the weld, as in 3D.

        Returns
        -------
        AbsorbingSkinResult
            Same shape as the 3D result (``ndm == 2``).

        Example
        -------
        ::

            g.model.geometry.add_rectangle(0, -50, 0, 100, 50, label="soil")
            res = g.parts.add_absorbing_shell_2d(box="soil", element_size=5.0)
            g.mesh.generation.generate(dim=2)
        """
        from apeGmsh.parts.plane_wave_box import build_absorbing_shell_2d

        return build_absorbing_shell_2d(
            self._parent,
            box=box,
            element_size=element_size,
            skin_thickness=skin_thickness,
            faces=faces,
            layers=layers,
            name=name,
            names=names,
            apply_transfinite=apply_transfinite,
        )

    # ------------------------------------------------------------------
    # Entry point 5: Parametric DRM-box primitive
    # ------------------------------------------------------------------

    def add_DRM_box(
        self,
        *,
        x_inner: tuple[float, int],
        x_layer: tuple[float, int],
        x_outer: tuple[float, int],
        y_inner: tuple[float, int],
        y_layer: tuple[float, int],
        y_outer: tuple[float, int],
        z_top: tuple[float, int],
        z_mid: tuple[float, int],
        z_bottom: tuple[float, int],
        center: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotation_z_deg: float = 0.0,
        name: str | None = None,
        names: dict[str, str] | None = None,
        apply_transfinite: bool = True,
        tag_line_pgs: bool = True,
    ):
        """Build, place, and tag a Domain-Reduction-Method soil box.

        A DRM box is a layered solid with three concentric regions
        per lateral axis (inner core | transition layer | outer
        absorbing layer) and a downward Z stack (top | mid | bottom).
        The classic symmetric case has ``5 * 5 * 3 = 75`` axis-aligned
        hex sub-volumes, each meshed structured-hex with per-region
        element counts.

        ``center=(0, 0, 0)`` puts the top-face centre of the inner
        box at the origin (free-surface convention).  Rotation is
        applied CCW about ``+Z`` at ``center``; the rotated frame
        survives every step (volume PGs, line PGs, transfinite
        cascade) because we classify by world-coords transformed
        back to the local frame.

        Parameters
        ----------
        x_inner, x_layer, x_outer, y_inner, y_layer, y_outer :
            ``(size, n_elements)`` tuples — symmetric layered lateral
            axes.  Each segment's element count drives the
            transfinite cascade.
        z_top, z_mid, z_bottom :
            ``(size, n_elements)`` tuples — downward Z stack with the
            free surface at ``z = 0`` (inner-box top).
        center :
            World-coordinate location for the top-face centre of the
            inner box.
        rotation_z_deg :
            CCW rotation about ``+Z`` applied at ``center``, in
            degrees.
        name :
            Instance label and default PG prefix.  When ``None``,
            uses ``"drm_box"``.  PGs default to ``inner_box`` /
            ``transition_box`` / ``outer_box`` (and the matching
            ``lines_*`` curves); when ``name`` is given they become
            ``{name}_inner_box`` etc.
        names :
            Per-PG override dict.  Keys: ``inner_pg``, ``transition_pg``,
            ``outer_pg``, ``line_pg_<region>_<axis>`` (e.g.
            ``line_pg_inner_x``, ``line_pg_top_z``).  Each override
            replaces the entire PG name (the ``name`` prefix is
            ignored for that key).
        apply_transfinite :
            When True (default), apply the structured-hex transfinite
            cascade to every sub-volume using the per-region element
            counts in ``axis_x`` / ``axis_y`` / ``axis_z``.
        tag_line_pgs :
            When True (default), tag axis-parallel edges by region
            into curve PGs ``lines_{region}_{axis}``.  When False,
            ``result.line_pgs`` is empty.

        Returns
        -------
        DRMBoxResult
            Frozen summary with PG names, Axis1D descriptors, the
            applied ``center`` and ``rotation_z`` (in radians).

        Example
        -------
        ::

            res = g.parts.add_DRM_box(
                x_inner=(605, 10), x_layer=(10, 1), x_outer=(20, 2),
                y_inner=(605, 10), y_layer=(10, 1), y_outer=(20, 2),
                z_top=(50, 5), z_mid=(50, 5), z_bottom=(200, 20),
                center=(0, 0, 0),
            )
            g.mesh.generation.generate(dim=3)
            # res.inner_pg == "inner_box", res.transition_pg == "transition_box",
            # res.outer_pg == "outer_box"
        """
        import math
        import numpy as np

        from apeGmsh.parts.drm_box import DRMBox, DRMBoxResult

        instance_label = name or "drm_box"

        # Resolve PG names — ``name`` acts as a prefix unless the user
        # supplied ``names`` overrides.  When ``name is None`` we keep
        # the bare defaults so the simple case stays terse.
        prefix = f"{name}_" if name else ""
        pg_defaults = {
            "inner_pg":      f"{prefix}inner_box",
            "transition_pg": f"{prefix}transition_box",
            "outer_pg":      f"{prefix}outer_box",
        }
        line_pg_defaults: dict[str, str] = {}
        # Lateral axes carry 3 regions; Z carries 3 regions of its
        # own.  The dict keys mirror the spec example
        # ``{'inner_x', 'layer_x', 'top_z'}``.
        for region in ("inner", "layer", "outer"):
            for axis in ("x", "y"):
                line_pg_defaults[f"{region}_{axis}"] = (
                    f"{prefix}lines_{region}_{axis}"
                )
        for region in ("top", "mid", "bottom"):
            line_pg_defaults[f"{region}_z"] = (
                f"{prefix}lines_{region}_z"
            )

        overrides = dict(names or {})
        for k, default in pg_defaults.items():
            if k in overrides:
                pg_defaults[k] = str(overrides[k])
        # Line-PG override keys look like ``line_pg_inner_x``.
        for key in list(line_pg_defaults):
            override_key = f"line_pg_{key}"
            if override_key in overrides:
                line_pg_defaults[key] = str(overrides[override_key])

        # ── Build the DRM-box Part in its own session ────────────────
        # ``Part.begin()`` calls ``gmsh.model.add(part.name)``, which
        # makes the Part's model the current gmsh model.  The Part's
        # ``end()`` decrements the gmsh refcount but does NOT switch
        # the current model back, so without an explicit
        # ``setCurrent`` here ``self.add(drm)`` would importShapes into
        # the Part's model (doubling the volume count in the live
        # session).  Snapshot the assembly's model name first and
        # restore it after the Part's ``with`` block exits.
        assembly_model_name = self._parent.name
        drm = DRMBox(
            x_inner=x_inner, x_layer=x_layer, x_outer=x_outer,
            y_inner=y_inner, y_layer=y_layer, y_outer=y_outer,
            z_top=z_top, z_mid=z_mid, z_bottom=z_bottom,
            name=f"_drm_part_{instance_label}",
        )
        with drm:
            drm.build()
        gmsh.model.setCurrent(assembly_model_name)
        # ``drm`` now has an auto-persisted STEP tempfile.

        theta = math.radians(float(rotation_z_deg))
        rotate_arg: tuple[float, ...] | None
        if abs(theta) > 1e-15:
            # OCC rotate at world origin — then translate.  This
            # matches ``_apply_transforms``: rotate first about
            # axis through (0, 0, 0), then translate by ``center``.
            rotate_arg = (theta, 0.0, 0.0, 1.0)
        else:
            rotate_arg = None

        inst = self.add(
            drm,
            label=instance_label,
            translate=center,
            rotate=rotate_arg,
        )

        # Release the Part's tempfile — we've imported the geometry
        # and no longer need the on-disk STEP.  ``drm`` is otherwise
        # garbage-collected at function exit, but cleanup() here
        # avoids waiting for GC.
        drm.cleanup()

        # ── Classify each sub-volume in the local frame ─────────────
        cx, cy, cz = (float(v) for v in center)
        cos_t, sin_t = math.cos(theta), math.sin(theta)

        def to_local(world_xyz):
            """Inverse of: rotate CCW about +Z at origin, then translate by center."""
            wx, wy, wz = world_xyz
            # subtract translation
            dx, dy, dz = wx - cx, wy - cy, wz - cz
            # inverse rotation
            lx = cos_t * dx + sin_t * dy
            ly = -sin_t * dx + cos_t * dy
            lz = dz
            return lx, ly, lz

        # Volume-PG classifier — matches the canonical DRM layout
        # the user's notebook expressed via in_box selection:
        #
        #   * ``inner_box`` = the single inner-inner-top sub-volume
        #     (the geometric "inner box" where the embedded structure
        #     lives).
        #   * ``transition_box`` = the layer-bounded AABB
        #     ``[-x_LL,+x_LL] x [-y_LL,+y_LL] x [-(z_top+z_mid), 0]``
        #     minus the inner box.  i.e. sub-vols whose lateral region
        #     is ``inner`` or ``layer`` AND whose Z region is ``top`` or
        #     ``mid``, with the single ``inner`` cell carved out.
        #   * ``outer_box`` = everything else — the absorbing region,
        #     including the inner-inner-mid / inner-inner-bottom
        #     sub-vols below the structure (per the user's geometric
        #     AABB rule, those z layers are not inside the transition
        #     shell).
        inner_vols: list[int] = []
        transition_vols: list[int] = []
        outer_vols: list[int] = []
        # ``per_class_counts`` ⇒ list of (vol_tag, nx, ny, nz)
        per_vol_counts: list[tuple[int, int, int, int]] = []

        for vtag in inst.entities.get(3, []):
            com_world = self._parent.model.queries.center_of_mass(
                int(vtag), dim=3,
            )
            lx, ly, lz = to_local(com_world)
            rx = drm.axis_x.region_of(lx)
            ry = drm.axis_y.region_of(ly)
            rz = drm.axis_z.region_of(lz)
            nx = drm.axis_x.count_for(lx)
            ny = drm.axis_y.count_for(ly)
            nz = drm.axis_z.count_for(lz)
            per_vol_counts.append((int(vtag), nx, ny, nz))

            is_inner = (rx == "inner" and ry == "inner" and rz == "top")
            inside_transition_bbox = (
                rx in ("inner", "layer")
                and ry in ("inner", "layer")
                and rz in ("top", "mid")
            )
            if is_inner:
                inner_vols.append(int(vtag))
            elif inside_transition_bbox:
                transition_vols.append(int(vtag))
            else:
                outer_vols.append(int(vtag))

        physical = self._parent.physical
        if inner_vols:
            physical.add(3, inner_vols, name=pg_defaults["inner_pg"])
        if transition_vols:
            physical.add(3, transition_vols, name=pg_defaults["transition_pg"])
        if outer_vols:
            physical.add(3, outer_vols, name=pg_defaults["outer_pg"])

        # ── Optional: transfinite cascade per sub-volume ────────────
        if apply_transfinite:
            structured = self._parent.mesh.structured
            for vtag, nx, ny, nz in per_vol_counts:
                # Tuple form ``n=(nx, ny, nz)`` orders by principal
                # axis (closest-global-axis), so it is rotation-safe
                # by construction — the dict form would require
                # global-axis-aligned edges and raise here.  Axis1D
                # stores element counts; ``set_transfinite`` takes
                # node counts (``n_nodes - 1`` elements per curve).
                structured.set_transfinite(
                    (3, vtag),
                    n=(nx + 1, ny + 1, nz + 1),
                    recombine=True,
                )

        # ── Optional: line PGs per (region, axis) ───────────────────
        line_pgs_out: dict[str, str] = {}
        if tag_line_pgs:
            from apeGmsh.parts.drm_box import classify_drm_box_lines

            all_curves = [int(t) for _d, t in gmsh.model.getEntities(1)]
            classified = classify_drm_box_lines(
                axis_x=drm.axis_x,
                axis_y=drm.axis_y,
                axis_z=drm.axis_z,
                center=(cx, cy, cz),
                rotation_z=theta,
                line_pg_names=line_pg_defaults,
                curve_tags=all_curves,
            )
            # Invert line_pg_defaults so we can pair back to region keys
            # for the result's ``line_pgs`` dict.
            name_to_key = {v: k for k, v in line_pg_defaults.items()}
            for pg_name, edge_tags in classified.items():
                physical.add(1, edge_tags, name=pg_name)
                line_pgs_out[name_to_key[pg_name]] = pg_name

        # ── Stash rebuild-required state on the Instance ────────────
        # The line-PG classifier is a pure function of (axes, center,
        # rotation, curve_tags), so a future boolean that mutates the
        # box can drop the stale PGs and replay the classifier against
        # the post-cut curves.  We persist: the axis construction
        # params (so Axis1D can be rebuilt), the line-PG name map
        # (so we know which PGs are owned by this Part), the center,
        # and rotation_z.  See ``rebuild_drm_box_line_pgs`` in
        # ``apeGmsh.parts.drm_box``.
        inst.properties.setdefault("drm_box", {}).update({
            "line_pgs": dict(line_pgs_out),
            "center": (cx, cy, cz),
            "rotation_z": float(theta),
        })

        return DRMBoxResult(
            inner_pg=pg_defaults["inner_pg"],
            transition_pg=pg_defaults["transition_pg"],
            outer_pg=pg_defaults["outer_pg"],
            line_pgs=line_pgs_out,
            axes={
                "x": drm.axis_x,
                "y": drm.axis_y,
                "z": drm.axis_z,
            },
            center=(cx, cy, cz),
            rotation_z=float(theta),
        )

    # ------------------------------------------------------------------
    # Entry point 4: Import a STEP/IGES file
    # ------------------------------------------------------------------

    def import_step(
        self,
        file_path: str | Path,
        *,
        label: str | None = None,
        translate: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotate: tuple[float, ...] | None = None,
        highest_dim_only: bool = False,
        heal: bool | float | str = False,
        dedupe: bool | float = False,
        properties: dict[str, Any] | None = None,
    ) -> Instance:
        """Import a STEP or IGES file as a named instance.

        Parameters
        ----------
        file_path : path
            STEP (.step, .stp) or IGES (.iges, .igs) file.
        label : str, optional
            Auto-generated from file stem if omitted.
        translate, rotate : placement transforms.
        heal : bool, float, or "auto"
            Heal the imported CAD immediately after import — same
            semantics as :meth:`g.model.io.load_step <_IO.load_step>`:
            ``True`` / ``"auto"`` use a scale-aware tolerance, a float
            overrides, ``False`` (default) imports raw and emits a
            :class:`WarnGeomImportHealth` advisory if slivers are found.
            Best-effort for sidecar-carrying parts (healing renumbers,
            so anchors rebind against the healed geometry).
        dedupe : bool or float
            Merge coincident entities after import (and after heal).
        properties : arbitrary metadata.
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"CAD file not found: {file_path}")
        if label is None:
            self._counter += 1
            label = f"{file_path.stem}_{self._counter}"
        return self._import_cad(
            file_path=file_path,
            label=label,
            part_name=file_path.stem,
            translate=translate,
            rotate=rotate,
            highest_dim_only=highest_dim_only,
            heal=heal,
            dedupe=dedupe,
            properties=properties or {},
        )

    # ------------------------------------------------------------------
    # Fragment
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Node / face maps (for constraint resolution)
    # ------------------------------------------------------------------

    def _shape(self, dim: int, tag: int, model: _Entities) -> _Shape:
        dim, tag = int(dim), int(tag)
        return _Shape(dim, tag, model.form(dim, tag), self._entry(dim, tag),
                      _beside(dim, tag), _sides_of(dim, tag), _is_loose(dim, tag))

    def _entry(self, dim: int, tag: int) -> dict[str, Any] | None:
        return self._parent.model._metadata.get((int(dim), int(tag)))

    def _record_shapes(self, inst: Instance, shapes: list[_Shape]) -> None:
        inst._shapes = _Shapes(
            shapes, {d: list(ts) for d, ts in inst.entities.items()})

    def _moved(self, inst: Instance) -> None:
        """Read the shapes of *inst* again after ``inst.edit``."""
        model = _Entities()
        solids = inst.entities.get(3, [])
        if inst._shapes is not None and solids != inst._shapes.when.get(3, []):
            # make_conformal() split some, and told the lists
            self._record_shapes(inst, [
                s for s in _shapes_of(inst) if s.dim < 3] + [
                self._shape(3, t, model) for t in dict.fromkeys(solids)])
        for shape in _shapes_of(inst):
            form, now = shape.form, model.form(shape.dim, shape.tag)
            if now is None or form is None:
                continue
            tags, *_, boxes = model.table(shape.dim)
            mine = np.isin(tags, inst.entities.get(shape.dim, []))
            if not shape.lost and (form.same_kind(now) or not (
                    (form.holds(boxes) & ~mine).any() if self._replaced(shape)
                    else self._is_new(shape.dim, tags[form.meets(boxes) & ~mine]))):
                shape.form = now
                shape.entry = self._entry(shape.dim, shape.tag)
            else:
                # pieces of it are still where it was
                shape.lost = shape.astray = True

    def _is_new(self, dim: int, tags: Iterable[int]) -> bool:
        """Whether one of *tags* can be of ``remove_duplicates()``, which
        makes no entry in ``Model._metadata`` for a new entity.
        ``make_conformal()`` then makes one, as a boolean does."""
        return any((dim, int(t)) not in self._known and (
            (entry := self._entry(dim, t)) is None or entry["kind"] == "fragment")
            for t in tags)

    def _replaced(self, shape: _Shape) -> bool:
        """Whether an operation that does not tell the registry, such as
        ``slice()``, gave the tag of *shape* to another entity.  A tag that
        is not in the model, or has a wrong form, is seen without this."""
        now, then = self._entry(shape.dim, shape.tag), shape.entry
        if shape.lost:
            return True
        if now is None or now is then or now["kind"] in _TRACKED:
            return False
        return then is not None or now["kind"] in _CUTS

    def _made_of(self, inst: Instance) -> list[DimTag]:
        """The entities that *inst* is made of: those that bound no other of
        its entities.  A box is its volume, a frame its curves.

        Only they can be trusted.  A boolean and a move give new tags to what
        bounds a shape, and ``inst.entities`` then keeps old ones, which can
        belong to an entity of another part.  So the shapes are recorded when
        the part is registered.  The booleans of ``g.model.boolean`` and
        ``g.parts`` update them, and so does ``inst.edit``.

        Other operations do not say what they replaced: ``slice()``,
        ``cut_by_plane()``, ``cut_by_surface()``, ``remove_duplicates()``,
        ``make_conformal()``.  Gmsh gives the old tags to new entities, so
        that a tag exists says nothing.  This compares each shape with its
        record, and takes the entities that fill its place exactly if it is
        not there.  After ``remove()`` the part has what is left of it.  When
        this cannot tell, it raises ``ValueError``, or warns if the entities
        are more likely right than wrong.
        """
        model = _Entities()
        shapes = [_Found(inst, s) for s in _shapes_of(inst)]
        for f in shapes:
            self._find(f, model)
        if shapes and not any(f.entities is None or f.by_place for f in shapes):
            return list(dict.fromkeys(e for f in shapes for e in f.entities or ()))
        doubts: dict[str, list[Warning]] = {}
        found = self._find_shapes(doubts)[inst.label]
        if isinstance(found, str):
            raise ValueError(f"Target {inst.label!r}: {found}")
        for doubt in doubts.get(inst.label, ()):
            warnings.warn(doubt, stacklevel=2)
        return found

    def _find_shapes(self, doubts: dict[str, list[Warning]]
                     ) -> dict[str, "list[DimTag] | str"]:
        """:meth:`_made_of` for every part, or why it is not known.  The
        warnings about a part go to *doubts*."""
        out: dict[str, list[DimTag] | str] = {}
        for label, found in self._find_all(_Entities()).items():
            lost = [f.shape for f in found if f.entities is None]
            made_of = list(dict.fromkeys(
                e for f in found for e in f.entities or ()))
            if not found:
                out[label] = "the part has no entities."
            elif lost or not made_of:
                out[label] = self._what_is_lost(
                    lost or [f.shape for f in found])
            else:
                out[label] = made_of
                doubts[label] = [
                    UserWarning(f"Target {label!r}: {why}")
                    for why in dict.fromkeys(f.doubt for f in found) if why]
        return out

    def _find_all(self, model: _Entities) -> "dict[str, list[_Found]]":
        """Where each shape of each part is."""
        found = {label: [_Found(inst, s) for s in _shapes_of(inst)]
                 for label, inst in self._instances.items()}
        every = [f for fs in found.values() for f in fs]

        def entities(some: Iterable[_Found]) -> set[DimTag]:
            return {e for f in some for e in f.entities or ()}

        for f in every:
            self._find(f, model)
        # One shape can stand in the box of another, as a post in the corner
        # of an L: what is known of the others is left out.
        again = True
        while again:
            taken = entities(every)
            again = False
            for f in every:
                if f.entities is None:
                    self._find(f, model, taken)
                    again |= f.entities is not None
        by_tag = entities(f for f in every if not f.by_place)
        # If one shape of a part was moved away, the others were not removed
        still = {id(f.part) for f in every} - {
            id(f.part) for f in every if f.moved and not (
                f.part.bbox and (now := model.form(f.shape.dim, f.shape.tag))
                and _in_box(now.box[None], f.part.bbox)[0])}
        for f in every:
            if f.entities is None and id(f.part) in still:
                self._find_rest(f, model, by_tag)
        self._refuse_doubtful(every, model)
        taken = entities(every)
        for f in every:
            if f.entities is None and not f.refused and id(f.part) in still:
                self._find_bounds(f, model, taken, by_tag)
        for f in every:
            if f.missing and f.entities is not None:
                self._doubt_removed(f, [
                    g for g in every if g.part is f.part], taken, model)
        return found

    def _doubt_removed(self, f: _Found, of_part: list[_Found],
                       taken: Collection[DimTag], model: _Entities) -> None:
        """What is missing of a shape was removed.  Or ``g.model.transforms``
        moved it, and it is one of the pieces that no part accounts for."""
        dim = f.shape.dim
        tags, sizes, _, boxes = model.table(dim)
        # those that a user drew, and did not register, are no pieces
        drawn = {t for t in tags.tolist() if (entry := self._entry(dim, t))
                 and entry["kind"] not in _TRACKED | _CUTS and not any(
                     entry is s.entry for inst in self._instances.values()
                     for s in _shapes_of(inst))}
        free = np.array([(dim, t) not in taken and t not in drawn
                         for t in tags.tolist()], dtype=bool)
        if not free.any():
            return
        if f.part.bbox is not None:
            free &= _in_box(boxes, f.part.bbox)
            missing = sum(g.missing for g in of_part if g.shape.dim == dim)
            if free.any():
                # a solid that was moved to another place between the others
                if abs(sizes[free].sum() - missing) > 1e-3 * missing:
                    f.entities = None
                    return
                f.entities = (f.entities or []) + [
                    (dim, int(t)) for t in tags[free]]
        f.doubt = (
            f"{_NOUN[dim]} {f.shape.tag} is not whole in the place it had, "
            f"and the part has only what is in its bounding box. That is "
            f"right after g.model.queries.remove(). If g.model.transforms "
            f"moved a piece out of it, use a physical group or a label.")

    def _refuse_doubtful(self, every: list[_Found], model: _Entities) -> None:
        """Refuse what was found by its place and is of another part.

        A shape that ``g.model.transforms`` moved, and that was cut there, is
        lost.  It can be what now stands in the place of another shape, and
        then the model has entities that no part accounts for.  The same
        entities are there if only the lost one was moved.  The tags tell the
        two apart: Gmsh numbers the pieces in the order of what it cut.
        """
        def refuse(f: _Found) -> None:
            f.entities, f.refused = None, True

        by_tag = {e for f in every if not f.by_place for e in f.entities or ()}
        moved = {e for f in every if f.moved for e in f.entities or ()}
        standing = {id(f.part) for f in every if f.entities}
        for dim in {f.shape.dim for f in every if f.by_place}:
            tags, sizes = model.table(dim)[:2]
            same = [(f, f.shape.tag, f.shape.form) for f in every
                    if f.shape.dim == dim and f.shape.form is not None]
            free = ~np.isin(tags, [
                t for f in every for d, t in f.entities or () if d == dim])
            if not free.any():
                continue
            for f, _, form in same:
                here = set(f.entities or ())
                if f.by_place and here & moved and (
                        sizes[free].sum() >= form.size * (1 - 1e-3)):
                    refuse(f)
            # The lowest tag that another entity has now.  Gmsh gives new tags
            # above all that exist, so one operation replaced all entities
            # with a higher tag, in order, and this is a piece of the first.
            reused = min((t for _, t, form in same
                         if (now := model.form(dim, t)) is not None
                         and not form.same_kind(now)), default=np.inf)
            lost = [(f, t, form) for f, t, form in same if f.entities is None
                    # else its pieces are known
                    and not (t == reused and t in tags[free])]
            centres = np.array([form.centre for _, _, form in same])
            shuffled = False
            for f, tag, form in same:
                if f.by_place and not f.refused and tag < reused and (
                        tag in tags[free]) and any(
                            form.same_kind(its) for _, _, its in lost):
                    # whole, in another place: its place was taken
                    free |= np.isin(tags, [t for _, t in f.entities or ()])
                    free &= tags != tag
                    refuse(f)
                    shuffled = True
            for f, tag, form in same:
                own = [t for _, t in f.entities or ()]
                if not f.by_place or f.refused or tag == reused and tag in own:
                    continue
                below = float(sizes[free & (tags < min(own))].sum())
                above = float(sizes[free & (tags > min(own))].sum())
                some = form.size * (1 - 1e-3)

                def out_of_order(others: list[tuple[int, _Form]]) -> bool:
                    """Whether there is more on one side of *f* than *others*
                    account for, and less on the other side."""
                    low = sum(its.size for t, its in others if t < tag)
                    high = sum(its.size for t, its in others if t > tag)
                    return any(form.same_kind(its) for _, its in others) and (
                        below - low >= some and above < high * (1 - 1e-3)
                        or above - high >= some and below < low * (1 - 1e-3))

                near = np.abs(centres - form.centre).max(axis=1)
                twins = [(t, its) for g, t, its in (
                    same[i] for i in np.flatnonzero(near <= 1e-3 * form.length + 1e-6))
                         if g is not f and g.by_place and form.same_kind(its)
                         and form.filled_by(its.size, its.centre, 1e-6)]
                # the others were removed, if their part still stands
                gone = twins + [(t, its) for g, t, its in lost
                                if id(g.part) not in standing]
                # one operation cut them all, so that the order counts
                sure = shuffled or reused <= min([tag, *(t for t, _ in gone)])
                if sure and out_of_order(gone) and abs(below + above - sum(
                        its.size for _, its in gone)) <= 1e-3 * form.size:
                    refuse(f)
                elif out_of_order(twins + [(t, its) for _, t, its in lost]) or (
                        below + above >= some and (
                            twins and not sure or by_tag.issuperset(f.entities or ()))):
                    f.doubt = (
                        f"{_NOUN[dim]} {tag} was cut, and the part has the "
                        f"entities that fill its place. If g.model.transforms "
                        f"moved it before that, they are of another part: use "
                        f"a physical group or a label.")

    @staticmethod
    def _what_is_lost(shapes: list[_Shape]) -> str:
        dim, tag = shapes[0].dim, shapes[0].tag
        same = sorted(s.tag for s in shapes if s.dim == dim)
        if (dim, tag) in gmsh.model.occ.getEntities(dim):
            what = f"what became of {_NOUN[dim]} {tag} is not known"
        elif (dim, tag) in gmsh.model.getEntities(dim):
            what = (f"{_NOUN[dim]}s {same} come from partition(), and the part "
                    f"was not registered with them")
        else:
            what = f"{_NOUN[dim]} {tag} is not in the model"
        return (
            f"{what}. g.model.queries.remove() left nothing of the part, or "
            f"an operation changed the shape and did not tell g.parts "
            f"what it became: slice(), cut_by_plane(), cut_by_surface(), "
            f"remove_duplicates(), make_conformal(), a boolean of the solid "
            f"that a face or a curve is on, or g.model.transforms. The "
            f"entities that are now in its place do not fill it exactly, or "
            f"can be those of another part. Use a physical group or a label, "
            f"or register the part after that operation. Move a part with "
            f"g.parts.get(label).edit.")

    def _apart(self, f: _Found, model: _Entities) -> tuple[bool, bool]:
        """Whether no shape of another part touched it, and whether none of
        its dimension overlapped it, by their boxes."""
        form = f.shape.form
        assert form is not None
        if model.places is None:
            places = [(id(part), s.dim, s.form.box)
                      for part in self._instances.values()
                      for s in _shapes_of(part) if s.form is not None]
            model.places = (np.array([p for p, _, _ in places]),
                            np.array([d for _, d, _ in places]),
                            np.array([box for _, _, box in places]))
        of, dims, at = model.places
        others = of != id(f.part)
        return (not (form.meets(at) & others).any(),
                not (form.overlaps(at) & others & (dims == f.shape.dim)).any())

    def _find(self, f: _Found, model: _Entities,
              taken: Collection[DimTag] = ()) -> None:
        """Find the whole shape.  *taken* are entities of other shapes."""
        shape = f.shape
        dim, tag, form = shape.dim, shape.tag, shape.form
        if form is None:
            f.entities = [(dim, tag)]
            return
        if shape.astray:
            return
        now = model.form(dim, tag)
        if now is not None and form.filled_by(now.size, now.centre, 1e-6):
            f.entities = [(dim, tag)]
            return
        moved = now if not self._replaced(shape) else None

        tags, sizes, centres, boxes = model.table(dim)
        inside = form.holds(boxes)
        apart = self._apart(f, model)[0]

        def fills(some: np.ndarray) -> bool:
            size = float(sizes[some].sum())
            if not size:
                return False
            centre = sizes[some] @ centres[some] / size
            # Gmsh integrates free-form shapes roughly
            return form.filled_by(size, centre, 1e-6) and bool(
                apart or sizes[some].min() > 1e-5 * form.size
            ) or apart and form.filled_by(size, centre, 1e-3)

        def free() -> np.ndarray:
            """Those that bound nothing: not the face of a solid beside it."""
            return np.array([
                ok and not len(gmsh.model.getAdjacencies(dim, int(t))[0])
                for t, ok in zip(tags, inside)], dtype=bool)

        fill: np.ndarray | None = None
        for choice in (lambda: inside, free, lambda: inside & ~np.isin(
                tags, [t for d, t in taken if d == dim])):
            some = choice()
            if fills(some):
                fill = some
                break
        here = [] if fill is None else [(dim, int(t)) for t in tags[fill]]
        if moved is not None:
            if form.same_kind(moved) and len(here) < 2:
                # Another one like it can stand in the place it had.  Pieces
                # there say that it was cut, and that the tag is of a piece.
                f.entities, f.moved = [(dim, tag)], True
                return
            if not here and form.holds(moved.box[None])[0] and (
                    tags[inside].tolist() == [tag]):
                f.entities = [(dim, tag)]       # scaled down, and alone
                return
        if here:
            f.entities, f.by_place = here, True

    def _is_elsewhere(self, shape: _Shape, model: _Entities) -> bool:
        """Whether the tag of a shape that is not in its place can be right."""
        now = model.form(shape.dim, shape.tag)
        return now is not None and shape.form is not None and (
            not self._replaced(shape) or shape.form.same_kind(now))

    def _find_rest(self, f: _Found, model: _Entities,
                   by_tag: Collection[DimTag]) -> None:
        """Find what a boolean or ``remove()`` left of the shape.  *by_tag*
        are entities of other shapes that are found by their tags."""
        dim, form = f.shape.dim, f.shape.form
        if form is None or f.shape.astray:
            return
        now = model.form(dim, f.shape.tag)
        if (now is not None and form.same_kind(now)
                and (dim, f.shape.tag) not in by_tag and f.part.bbox is not None
                and _in_box(now.box[None], f.part.bbox)[0]):
            # moved to another place between the others of the part
            f.entities, f.moved = [(dim, f.shape.tag)], True
            return
        apart, alone = self._apart(f, model)
        if not (apart or f.shape.loose):
            return
        tags, sizes, _, boxes = model.table(dim)
        near = form.overlaps(boxes) | form.holds(boxes)
        if not apart:
            near = np.array([bool(ok) and _is_loose(dim, int(t))
                             for t, ok in zip(tags, near)], dtype=bool)
        others = np.isin(tags, [t for d, t in by_tag if d == dim])
        if not alone and (not form.is_brick(dim) or (near & others).any()):
            return
        size = float(sizes[near].sum())
        if not 0 < size <= form.size * (1 + 1e-6) or (
                near & ~form.holds(boxes)).any():
            return
        here = [(dim, int(t)) for t in tags[near]]
        if (dim, f.shape.tag) not in here and self._is_elsewhere(f.shape, model):
            return
        f.entities, f.by_place = here, True
        f.missing = max(form.size - size, 0.)

    def _find_bounds(self, f: _Found, model: _Entities,
                     taken: Collection[DimTag],
                     by_tag: Collection[DimTag]) -> None:
        """Find the sides that ``remove()`` left of the shape, if no piece of
        it can be in its place.  *taken* are entities of the shapes that are
        found, and *by_tag* those that are whole."""
        dim, form = f.shape.dim, f.shape.form
        if form is None or f.shape.astray or self._is_elsewhere(f.shape, model):
            return
        tags, *_, boxes = model.table(dim)
        alone = self._apart(f, model)[1]
        # a boolean can have made a face part of a larger one
        near = form.holds if f.shape.loose else form.overlaps
        if any((dim, t) not in by_tag and ((dim, t) not in taken or not alone)
               and (not f.shape.loose or _is_loose(dim, t))
               for t in tags[near(boxes)].tolist()):
            return
        f.entities, f.missing = self._sides_left(f, model, taken), form.size

    def _sides_left(self, f: _Found, model: _Entities,
                    taken: Collection[DimTag]) -> list[DimTag]:
        """The sides of a removed shape that are still in the model.

        Those that bound nothing else, and those that it shared with what is
        beside it.  A side of a solid that only touched it is not its own.
        """
        dim, form = f.shape.dim, f.shape.form
        assert form is not None
        left: list[DimTag] = []
        joints: list[int] = []
        for d in range(dim):
            tags, *_, boxes = model.table(d)
            for t in tags[form.holds(boxes)].tolist():
                if _is_loose(d, t):
                    if (d, t) not in taken or t in f.part.entities.get(d, []):
                        left.append((d, t))
                elif d == dim - 1:
                    joints.append(t)
        if not joints:
            return left
        tags, sizes, _, boxes = model.table(dim - 1)
        mine = np.isin(tags, [t for d, t in left if d == dim - 1])
        bound = np.isin(tags, joints)
        any_loose = mine.any()
        others = {side.tag: side for inst in self._instances.values()
                  for s in _shapes_of(inst) if s is not f.shape and s.dim == dim
                  for side in s.sides}
        for side in f.shape.sides:
            tol = 1e-3 * form.length + 1e-6
            here = np.all((boxes[:, :3] >= side.box[:3] - tol)
                          & (boxes[:, 3:] <= side.box[3:] + tol), axis=1)
            if sizes[here & mine].sum() >= side.size * (1 - 1e-3):
                continue        # what is there only touched it
            for t in tags[here & bound].tolist():
                own = side.shared or t == side.tag or any_loose
                if not own:
                    at = others.get(t)
                    own = at is None or not np.allclose(
                        at.box, model.form(dim - 1, t).box, atol=tol)
                if own:
                    left.append((dim - 1, t))
        return list(dict.fromkeys(left))

    @staticmethod
    def _bounded_by(shapes: list[DimTag], mesh: TargetMesh,
                    label: str) -> set[DimTag]:
        """*shapes* and all that bounds them, as entities of the model: never
        the cuts between partitions."""
        from ._model_boolean import _boundary_closure
        return _boundary_closure(mesh.sources(shapes, f"Target {label!r}"))

    def _was_cut_before(self, shape: _Shape, became: list[int],
                        source: dict[DimTag, set[int]], model: _Entities) -> bool:
        """Whether *shape* had lost pieces before a boolean that turned its
        tag into *became*, and still has them beside those.

        Nothing else says so after ``remove_duplicates()``.  *source* gives
        the tags that an entity came from.
        """
        dim, form = shape.dim, shape.form
        tags, sizes, _, boxes = model.table(dim)
        if form is None:
            return False
        mine = np.isin(tags, became)
        held = form.holds(boxes)
        rest = held & ~mine
        inside = not (mine & ~held).any()
        if inside:
            rest &= sizes + sizes[mine].sum() <= form.size * (1 + 1e-6)
        if not rest.any():
            return False
        sides = {t for b in became for t in _beside(dim, b)}
        return any(
            t in sides and not source.get((dim, t), {t}) & shape.beside
            for t in tags[rest].tolist()) or self._is_new(dim, {
                old for t in tags[
                    (form.meets(boxes) | (not inside)) & ~mine].tolist()
                for old in source.get((dim, t), {t})})

    def _remap_from_result(self, input_ents: list[DimTag],
                           result_map: list[list[DimTag]],
                           **how: Any) -> None:
        """Update the entities of every part after a boolean, and the shapes
        it is made of in the same way."""
        parts = self._instances
        given = {(int(d), int(t)) for d, t in input_ents}
        source: dict[DimTag, set[int]] = {}
        for (d, old), new in zip(input_ents, result_map):
            for e in new:
                if e[0] == d:
                    source.setdefault((int(d), int(e[1])), set()).add(int(old))
        model = _Entities()
        # one stand-in for each shape that the boolean had as input
        stand_ins: dict[tuple[str, int], Instance] = {}
        wrong: set[tuple[str, int]] = set()     # before this boolean
        for label, inst in parts.items():
            when = {} if inst._shapes is None else inst._shapes.when
            # make_conformal() rewrites the lists of the dimensions in which
            # it split something
            split = {d for d, ts in inst.entities.items() if ts != when.get(d)}
            for i, s in enumerate(_shapes_of(inst)):
                if s.form is not None and (s.dim in split or self._replaced(s)):
                    wrong.add((label, i))
                elif (s.dim, s.tag) in given:
                    stand_ins[label, i] = Instance(
                        label, label, entities={s.dim: [s.tag]})
        super()._remap_from_result(input_ents, result_map, **how)
        self._instances = stand_ins     # type: ignore[assignment]
        try:
            super()._remap_from_result(input_ents, result_map, **how)
        finally:
            self._instances = parts
        for label, inst in parts.items():
            shapes: list[_Shape] = []
            for i, s in enumerate(_shapes_of(inst)):
                became = [s]
                if (label, i) in stand_ins:
                    tags = stand_ins[label, i].entities[s.dim]
                    # g.parts.fragment_all() and fragment_pair() give no
                    # keywords, and they take nothing away
                    if s.form is not None and (self._was_cut_before(
                            s, tags, source, model) if how else abs(sum(
                                form.size for t in tags
                                if (form := model.form(s.dim, t)) is not None)
                                - s.form.size) > 1e-3 * s.form.size):
                        wrong.add((label, i))
                    else:
                        became = [self._shape(s.dim, t, model) for t in tags]
                shapes += ([replace(s, lost=True)] if (label, i) in wrong
                           else became)
            self._record_shapes(inst, list(
                {(s.dim, s.tag, s.lost): s for s in shapes}.values()))
        self._known = (self._known - given) | {
            e for e, old in source.items() if not self._is_new(e[0], old)}
        if not wrong:
            return
        for label, found in self._find_all(model).items():
            shapes = []
            for f in found:
                s, now = f.shape, f.entities or []
                shapes += [s] if not s.lost or f.doubt or not any(
                    d == s.dim for d, _ in now) else [
                        self._shape(*e, model) for e in now]
            self._record_shapes(parts[label], shapes)

    def build_node_map(
        self,
        node_tags: np.ndarray,
        node_coords: np.ndarray,
    ) -> dict[str, set[int]]:
        """The mesh nodes of each part: ``{label: {node_tag, ...}}``.

        They are the nodes of the elements of the part's own entities, kept
        to *node_tags*, on a plain mesh and on a partitioned one.  Parts that
        share nodes, as after ``fragment_all()``, both give them.
        *node_coords* is not used.

        An entity of a part can have no elements.  On a plain mesh this takes
        the nodes that Gmsh has for it, and ``map[label]`` warns
        (``TargetWithoutElementsWarning``).  A part whose nodes are not known,
        such as one with that entity in a partitioned mesh, is not in the
        items of the map; ``map[label]`` raises ``ValueError`` with the
        reason.
        """
        from ._compose_errors import raise_if_no_live_kernel
        raise_if_no_live_kernel(
            self._parent, "g.parts.build_node_map()",
            alternative=(
                "fem.nodes.select(<part>), where fem = "
                "g.mesh.queries.get_fem_data()"
            ),
        )
        tags = np.asarray(node_tags)
        mesh = TargetMesh()
        out = _PartMap()
        for label, made_of in self._find_shapes(out.doubts).items():
            if isinstance(made_of, str):
                out.refused[label] = f"Target {label!r}: {made_of}"
                continue
            try:
                with warnings.catch_warnings(record=True) as doubts:
                    warnings.simplefilter("always")
                    own = mesh.nodes(made_of, f"Target {label!r}")
            except ValueError as why:
                out.refused[label] = str(why)
                continue
            out[label] = set(int(t) for t in tags[np.isin(tags, own)])
            out.doubts[label] += [
                w.message for w in doubts if isinstance(w.message, Warning)]
        return out

    def build_face_map(
        self,
        node_map: dict[str, set[int]],
    ) -> dict[str, np.ndarray]:
        """The surface elements of each part of *node_map*.

        They are those of the surfaces that the part is made of or that bound
        its solids, and all their nodes are in *node_map*.  Returns
        ``{label: face_connectivity_array}``.  A part whose faces are not
        known is left out as in :meth:`build_node_map`.
        """
        from ._compose_errors import raise_if_no_live_kernel
        raise_if_no_live_kernel(
            self._parent, "g.parts.build_face_map()",
            alternative=(
                "fem.elements, where fem = g.mesh.queries.get_fem_data() "
                "— the surface connectivity this partitions is already "
                "in the broker"
            ),
        )
        surfaces = gmsh.model.getEntities(2)
        mesh = TargetMesh()
        out = _PartMap()
        if isinstance(node_map, _PartMap):
            out.refused.update(node_map.refused)
        # parts can have the same surfaces: the pieces of one solid
        read: dict[tuple[DimTag, ...], np.ndarray] = {}
        made_of = self._find_shapes({})
        for label, nodes in node_map.items():
            shapes = made_of[self.get(label).label]
            if isinstance(shapes, str):
                out.refused[label] = f"Target {label!r}: {shapes}"
                continue
            try:
                own = self._bounded_by(shapes, mesh, label)
                skin = tuple(e for e in surfaces if e in own)
                if skin not in read:
                    read[skin] = self._collect_surface_faces(
                        list(skin), mesh, f"Target {label!r}")
            except ValueError as why:
                out.refused[label] = str(why)
                continue
            faces = read[skin]
            out[label] = faces[np.all(np.isin(faces, list(nodes)), axis=1)]
        return out

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get(self, label: str) -> Instance:
        """Return the Instance registered under ``label``.

        Useful when you didn't store the return value of
        :meth:`add` / :meth:`import_step` and want to access an
        Instance later — e.g. to apply ``inst.edit.*`` transforms::

            g.parts.add(beam, label="b1")
            g.parts.get("b1").edit.translate(0, 0, 50)

        Raises
        ------
        KeyError
            If no instance is registered under ``label``.  The error
            message lists the available labels so you can spot a typo.
        """
        if label not in self._instances:
            available = sorted(self._instances)
            raise KeyError(
                f"No instance labeled {label!r}.  "
                f"Available: {available}"
            )
        return self._instances[label]

    def labels(self) -> list[str]:
        """Return all instance labels in insertion order."""
        return list(self._instances.keys())

    def rename(self, old_label: str, new_label: str) -> None:
        """Rename an instance.

        Raises
        ------
        KeyError   if *old_label* does not exist.
        ValueError if *new_label* already exists.
        """
        if old_label not in self._instances:
            raise KeyError(f"No part '{old_label}'.")
        if new_label in self._instances:
            raise ValueError(f"Part '{new_label}' already exists.")
        inst = self._instances.pop(old_label)
        inst.label = new_label
        self._instances[new_label] = inst

    def delete(self, label: str) -> None:
        """Remove an instance from the registry.

        The entities remain in the Gmsh session — they become
        "untracked" and will appear under the Untracked group
        in the viewer's Parts tab.

        Raises
        ------
        KeyError if *label* does not exist.
        """
        if label not in self._instances:
            raise KeyError(f"No part '{label}'.")
        self._instances.pop(label)

    # ------------------------------------------------------------------
    # Private: CAD import (shared by add() and import_step())
    # ------------------------------------------------------------------

    def _import_cad(
        self,
        file_path: Path,
        label: str,
        part_name: str,
        translate: tuple[float, float, float],
        rotate: tuple[float, ...] | None,
        highest_dim_only: bool,
        heal: bool | float | str = False,
        dedupe: bool | float = False,
        properties: dict[str, Any] | None = None,
    ) -> Instance:
        """Import CAD geometry, apply transforms, store instance."""
        if label in self._instances:
            raise ValueError(f"Part label '{label}' already exists.")

        # Snapshot pre-import entities so heal / dedupe (which renumber)
        # can re-derive the surviving imported set — mirrors
        # ``_IO._import_shapes``.
        will_mutate = bool(heal) or bool(dedupe)
        snapshot: dict[int, set[int]] = (
            {d: {t for _, t in gmsh.model.getEntities(d)} for d in range(4)}
            if will_mutate else {}
        )

        raw = gmsh.model.occ.importShapes(
            str(file_path), highestDimOnly=highest_dim_only,
        )
        gmsh.model.occ.synchronize()

        if heal:
            from ._model_io import (
                _model_bbox_diag, _suggested_heal_tolerance, _top_level_entities,
            )
            if heal is True or heal == "auto":
                heal_tol = _suggested_heal_tolerance(_model_bbox_diag())
            else:
                heal_tol = float(heal)
            if raw:
                self._parent.model.io.heal_shapes(
                    _top_level_entities(list(raw)),
                    tolerance=heal_tol, sync=True,
                )
        if dedupe:
            dedupe_tol = None if dedupe is True else float(dedupe)
            self._parent.model.queries.remove_duplicates(
                tolerance=dedupe_tol, sync=True,
            )
        if will_mutate:
            raw = [
                (d, t)
                for d in range(4)
                for t in sorted(
                    {t for _, t in gmsh.model.getEntities(d)}
                    - snapshot.get(d, set())
                )
            ]
        elif not heal:
            # Raw import: surface a non-mutating health advisory so the
            # assembly path gets the same signal as g.model.io.load_step.
            self._parent.model.io.diagnose(warn=True)

        # ``importShapes`` returns a flat list with every sub-entity at
        # every dimension, and the same lower-dim tags appear multiple
        # times because shared edges/points belong to several faces.
        # Deduplicate per dim as we collect.
        entities: dict[int, list[int]] = {}
        seen: dict[int, set[int]] = {}
        for dim, tag in raw:
            tag_set = seen.setdefault(dim, set())
            if tag in tag_set:
                continue
            tag_set.add(tag)
            entities.setdefault(dim, []).append(tag)

        # Flat list of EVERY entity we imported — used for bbox and
        # anchor rebinding (both want the full set).
        dimtags_all = [(d, t) for d, tags in entities.items() for t in tags]

        # OCC transforms propagate through sub-topology automatically:
        # translating a volume moves its surfaces, edges, and vertices
        # in one operation.  Passing the full ``dimtags_all`` list to
        # ``translate`` raises "OpenCASCADE transform changed the
        # number of shapes" because the lower-dim sub-shapes try to
        # transform twice.  Use the imported shapes — the entities that
        # bound nothing, which includes free beam / column curves
        # beside a shell — as the transform handles.
        from ._model_io import _top_level_entities
        shape_dimtags = _top_level_entities(dimtags_all)
        top_dim = max(entities) if entities else -1
        self._apply_transforms(shape_dimtags, translate, rotate)
        dx, dy, dz = translate
        if rotate is not None or any(v != 0.0 for v in (dx, dy, dz)):
            # OCC keeps the tags of the transformed shapes but rebinds
            # their sub-entities under new tags, so the imported tags
            # below the shapes are stale: re-derive them from the
            # moved shapes' boundary closure, kept to the dims the
            # import recorded (``highest_dim_only=True`` records only
            # the top dim, and must stay that way after a move).
            from ._model_boolean import _boundary_closure
            kept_dims = set(entities)
            entities = {}
            for d, t in sorted(_boundary_closure(shape_dimtags)):
                if d in kept_dims:
                    entities.setdefault(d, []).append(t)
            dimtags_all = [(d, t) for d, tags in entities.items() for t in tags]

        # Rebind labels from the sidecar (if present).
        # For each label defined in the Part, re-create it as a
        # label PG (Tier 1) in the Assembly with an instance-scoped
        # name: "{instance_label}.{pg_name}".  These are NOT user-
        # facing physical groups — the user promotes them when ready.
        label_names: list[str] = []
        # ADR 0112 D3: the user's call declares the instance label.  It is
        # captured here, before the sidecar labels ("{label}.{pg}") and the
        # umbrella label are created, so the call's one record is the
        # instance's and those synthesised labels record none.
        from apeGmsh._internal.provenance import capture
        capture(self._parent, "neutral", "labels", label)
        # The umbrella-label block below (around the final ``if
        # labels_comp is not None and top_dim >= 0:``) runs even when
        # there is no sidecar payload, so ``labels_comp`` must be
        # defined before the ``if payload is not None`` branch.
        labels_comp = getattr(self._parent, 'labels', None)
        if isinstance(file_path, Path):
            from ._part_anchors import read_sidecar, rebind_physical_groups
            payload = read_sidecar(file_path)
            if payload is not None:
                anchors = payload.get('anchors', [])
                # Rebind against every entity of THIS import, sub-
                # entities included (the sidecar may carry anchors at
                # any dim, and ``entities`` from importShapes is only
                # the top dim when ``highest_dim_only=True``): the
                # boundary closure of the imported shapes.  Matching
                # against the whole model made each ``add`` O(model)
                # and let an anchor claim another instance's
                # coincident entity.
                from ._model_boolean import _boundary_closure
                own_entities: dict[int, list[int]] = {}
                for d, t in sorted(_boundary_closure(shape_dimtags)):
                    own_entities.setdefault(d, []).append(t)
                pg_matches = rebind_physical_groups(
                    anchors=anchors,
                    imported_entities=own_entities,
                    translate=(dx, dy, dz),
                    rotate=rotate,
                    gmsh_module=gmsh,
                )
                if labels_comp is not None and pg_matches:
                    for pg_name, dimtags in pg_matches.items():
                        prefixed = f"{label}.{pg_name}"
                        by_dim: dict[int, list[int]] = {}
                        for d, t in dimtags:
                            by_dim.setdefault(d, []).append(t)
                        for d, tags in by_dim.items():
                            try:
                                labels_comp.add(d, tags, name=prefixed)
                                label_names.append(prefixed)
                            except Exception as exc:
                                import warnings
                                warnings.warn(
                                    f"Label rebinding failed for "
                                    f"{prefixed!r} (dim={d}): {exc}",
                                    stacklevel=2,
                                )

        # Create umbrella label for the entire Part instance.
        # This allows ``fem.nodes.get(label="column")`` to return
        # all nodes of the part, not just a sub-component.
        if labels_comp is not None and top_dim >= 0:
            shapes_by_dim: dict[int, list[int]] = {}
            for d, t in shape_dimtags:
                shapes_by_dim.setdefault(d, []).append(t)
            for d, tags in shapes_by_dim.items():
                try:
                    labels_comp.add(d, tags, name=label)
                    if label not in label_names:
                        label_names.append(label)
                except Exception as exc:
                    import warnings
                    warnings.warn(
                        f"Umbrella label creation failed for "
                        f"{label!r} (dim={d}): {exc}",
                        stacklevel=2,
                    )

        inst = Instance(
            label=label,
            part_name=part_name,
            file_path=file_path.resolve() if isinstance(file_path, Path) else file_path,
            entities=entities,
            translate=(dx, dy, dz),
            rotate=rotate,
            properties=properties or {},
            bbox=self._compute_bbox(dimtags_all),
            label_names=label_names,
        )
        self._register_instance(inst)
        return inst

    # ------------------------------------------------------------------
    # Private: transforms (DRY — used by _import_cad)
    # ------------------------------------------------------------------

    @staticmethod
    def _apply_transforms(
        dimtags: list[DimTag],
        translate: tuple[float, float, float],
        rotate: tuple[float, ...] | None,
    ) -> None:
        """Apply rotation then translation to dimtags."""
        if not dimtags:
            return
        if rotate is not None:
            if len(rotate) == 4:
                angle, ax, ay, az = rotate
                cx = cy = cz = 0.0
            elif len(rotate) == 7:
                angle, ax, ay, az, cx, cy, cz = rotate
            else:
                raise ValueError(
                    "rotate must be (angle, ax, ay, az) or "
                    "(angle, ax, ay, az, cx, cy, cz)"
                )
            gmsh.model.occ.rotate(dimtags, cx, cy, cz, ax, ay, az, angle)
            gmsh.model.occ.synchronize()

        dx, dy, dz = translate
        if dx != 0.0 or dy != 0.0 or dz != 0.0:
            gmsh.model.occ.translate(dimtags, dx, dy, dz)
            gmsh.model.occ.synchronize()

    # ------------------------------------------------------------------
    # Private: spatial helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_bbox(
        dimtags: list[DimTag],
    ) -> tuple[float, float, float, float, float, float] | None:
        """Compute the AABB of a set of entities."""
        if not dimtags:
            return None
        xmin = ymin = zmin = float("inf")
        xmax = ymax = zmax = float("-inf")
        for dim, tag in dimtags:
            try:
                bb = gmsh.model.getBoundingBox(dim, tag)
                xmin = min(xmin, bb[0])
                ymin = min(ymin, bb[1])
                zmin = min(zmin, bb[2])
                xmax = max(xmax, bb[3])
                ymax = max(ymax, bb[4])
                zmax = max(zmax, bb[5])
            except Exception:
                # Entity may lack a valid bbox (e.g. degenerate edge).
                # Skipping is safe — if ALL fail, the method returns None.
                pass
        if xmin == float("inf"):
            return None
        return (xmin, ymin, zmin, xmax, ymax, zmax)

    def _collect_surface_faces(
        self,
        entities: list[DimTag] | None = None,
        mesh: TargetMesh | None = None,
        what: str = "Surface faces",
    ) -> np.ndarray:
        """Collect surface element connectivity as a rectangular array.

        A volume gives the surfaces that bound it.  Without *entities*,
        every surface of the model.  Never the cuts between partitions,
        which Gmsh meshes with faces of its own.  A surface of *entities*
        without elements raises and names *what*.

        A partitioned mesh gives the faces in the order of the plain one: a
        tie takes the first of the faces that are equally near.
        """
        mesh = mesh or TargetMesh()
        if entities is None:
            surface_ents = list(gmsh.model.getEntities(2))
            if gmsh.model.getNumberOfPartitions():
                from apeGmsh.mesh._fem_extract import _is_partition_artifact
                surface_ents = [e for e in surface_ents
                                if not _is_partition_artifact(*e)]
        else:
            surface_ents = []
            # The volumes of the model, not their partitions, whose
            # boundary has the cuts.
            for dim, tag in (
                    [e for e in entities if e[0] != 3]
                    + mesh.sources([e for e in entities if e[0] == 3], what)
                    if gmsh.model.getNumberOfPartitions() else entities):
                if dim == 2:
                    surface_ents.append((2, tag))
                elif dim == 3:
                    for bd, bt in gmsh.model.getBoundary(
                        [(dim, tag)], oriented=False,
                    ):
                        if bd == 2:
                            surface_ents.append((bd, bt))
            surface_ents = mesh.entities(surface_ents, what, 2)

        blocks: list[np.ndarray] = []
        ranks: list[np.ndarray] = []
        elements: list[np.ndarray] = []
        rank = {s: i for i, s in enumerate(mesh.sources(surface_ents, what))}
        npe: int | None = None
        for _, tag in surface_ents:
            etypes, etags, node_tags = gmsh.model.mesh.getElements(dim=2, tag=tag)
            for etype, own, enodes in zip(etypes, etags, node_tags):
                if len(enodes) == 0:
                    continue
                _, _, _, n_nodes, _, _ = gmsh.model.mesh.getElementProperties(etype)
                if npe is None:
                    npe = int(n_nodes)
                elif npe != int(n_nodes):
                    raise ValueError(
                        "Mixed surface element types not supported in "
                        "automatic face extraction."
                    )
                blocks.append(np.array(enodes, dtype=int).reshape(-1, int(n_nodes)))
                elements.append(own)
                ranks.append(np.full(
                    len(own), rank[mesh.sources([(2, tag)], what)[0]]))

        if not blocks:
            return np.empty((0, 0), dtype=int)
        faces = np.vstack(blocks)
        if gmsh.model.getNumberOfPartitions():
            faces = faces[np.lexsort(
                (np.concatenate(elements), np.concatenate(ranks)))]
        return faces

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        n = len(self._instances)
        return f"<PartsRegistry {n} instance{'s' if n != 1 else ''}>"
