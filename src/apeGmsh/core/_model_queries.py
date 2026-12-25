from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Iterator

import gmsh
import pandas as pd

from ._helpers import _INT, DimTag, Tag, TagsLike, _is_dimtag_tuple
from .Labels import (
    bind_held_labels,
    pg_preserved,
    cleanup_label_pgs,
    reconcile_label_pgs,
)
from ._parts_fragmentation import parts_told
# selection-unification v2 P3-R / §6.3 M-CORRECTION (REVISED): only
# ``Plane`` survives (the retained ``_Queries.plane``); ``Selection``/
# ``_select_impl``/``Line`` were referenced solely by the removed
# ``select``/``select_all*``/``line`` bodies.  The symbol *definitions*
# stay in ``._selection`` (load-bearing for the retained
# ``Selection.select``/``EntitySelection``/P2-G chain).
from ._selection import Plane

if TYPE_CHECKING:
    from apeGmsh._session import _SessionBase
    from .Model import Model


@contextmanager
def _temporary_tolerance(
    tolerance: float | None,
    keys: tuple[str, ...] = ("Geometry.Tolerance", "Geometry.ToleranceBoolean"),
) -> Iterator[None]:
    """Temporarily override Gmsh tolerance options, restoring on exit."""
    saved: dict[str, float] = {}
    if tolerance is not None:
        for key in keys:
            saved[key] = gmsh.option.getNumber(key)
            gmsh.option.setNumber(key, tolerance)
    try:
        yield
    finally:
        for key, val in saved.items():
            gmsh.option.setNumber(key, val)


def merge_duplicates(
    session: "_SessionBase",
) -> tuple[list[DimTag], list[DimTag], list[list[DimTag]]]:
    """``gmsh.model.occ.removeAllDuplicates()``, and what became of what.

    That call fragments the entities of the highest dimension and does not say
    what it made of them.  This does the same, tells ``g.parts``, and returns
    the inputs, the result and the image of each input.
    """
    occ = gmsh.model.occ
    top = max((dim for dim, _ in occ.getEntities()), default=0)
    inputs = occ.getEntities(top)
    if len(inputs) < 2:     # gmsh fragments nothing below two entities
        return inputs, inputs, [[dt] for dt in inputs]
    with parts_told(session, inputs,
                    "g.model.queries.remove_duplicates()") as told:
        result, images = occ.fragment(inputs, [])
        told.result_map = images
    return inputs, result, images


class _Queries:
    """Queries sub-composite — remove, topology queries, and registry."""

    # These read the BRep model, which ``model.h5`` does not store at
    # all — it persists the FEMData snapshot (nodes / elements / PGs /
    # labels), not the geometry kernel's entities.  So unlike the mesh
    # queries there is no like-for-like broker replacement; the honest
    # advice is to work from mesh coordinates or rebuild the geometry.
    _H5_ALTERNATIVE = (
        "BRep geometry is not stored in model.h5, so there is no broker "
        "equivalent — derive what you need from the mesh "
        "(fem.nodes.node_coords / fem.elements, where "
        "fem = g.mesh.queries.get_fem_data()), or rebuild the geometry "
        "in a live session"
    )

    def __init__(self, model: "Model") -> None:
        self._model = model

    def _require_kernel(self, verb: str) -> None:
        """Refuse a query that would read the absent gmsh kernel."""
        from ._compose_errors import raise_if_no_live_kernel
        raise_if_no_live_kernel(
            self._model._parent, verb, alternative=self._H5_ALTERNATIVE,
        )

    def _require_unfrozen(self, verb: str) -> None:
        """Refuse a mutation once the broker snapshot is canonical.

        The freeze guard, not :meth:`_require_kernel` — three members
        of this composite mutate geometry despite the module name, and
        a mutation desyncs the broker on any chain-phase session, not
        only on the kernel-less ``from_h5`` ones.
        """
        from ._compose_errors import chain_phase_guard
        chain_phase_guard(self._model._parent, verb)

    # ------------------------------------------------------------------
    # Remove
    # ------------------------------------------------------------------

    def remove(
        self,
        tags     : TagsLike,
        *,
        dim      : int  = 3,
        recursive: bool = False,
        sync     : bool = True,
    ) -> None:
        """
        Delete entities from the model.

        A shape that bounds another one stays: Gmsh does not delete the
        face of a solid, and says nothing.  If it was given by its plain
        number with ``dim=`` below 3, it keeps its label.

        Parameters
        ----------
        dim : int
            The dimension of plain tag numbers: ``remove([1], dim=2)``
            deletes surface 1, also when there is a solid 1.  A number that
            no shape of dimension *dim* has is looked for from solids down
            to points.
        recursive : bool
            If True, also delete all lower-dimensional entities that are
            exclusively owned by these entities.
        """
        # A geometry mutation despite living on the queries composite:
        # it deletes entities and drops their Model._metadata rows, so
        # post-extraction it would diverge the broker from gmsh exactly
        # as g.model.<geometry> would.
        self._require_unfrozen(f"g.model.queries.remove({tags!r})")
        refs = ([tags] if isinstance(tags, _INT) or _is_dimtag_tuple(tags)
                else list(tags))
        dim_tags = self._model._as_dimtags(refs, dim)
        with parts_told(self._model._parent, dim_tags,
                        "g.model.queries.remove()", "remove"):
            gmsh.model.occ.remove(dim_tags, recursive=recursive)
            if sync:
                gmsh.model.occ.synchronize()
        # Gmsh leaves a shape that bounds another one.  A pair, and a number
        # with dim=3, still lose the label and the registry row then (#3557).
        numbers = {(dim, ref) for ref in refs if isinstance(ref, _INT)}
        stays = (numbers.intersection(gmsh.model.occ.getEntities(dim))
                 if numbers and dim in (0, 1, 2) else ())
        gone = [dt for dt in dim_tags if dt not in stays]
        for dt in gone:
            self._model._metadata.pop(dt, None)
        cleanup_label_pgs(gone)
        self._model._log(f"removed {gone} (recursive={recursive})")

    def remove_duplicates(
        self,
        *,
        tolerance: float | None = None,
        sync     : bool         = True,
    ) -> _Queries:
        """
        Merge all coincident OCC entities in the current model.

        Does what ``gmsh.model.occ.removeAllDuplicates()`` does: it walks every
        dimension (points -> curves -> surfaces -> volumes) and collapses
        entities that are geometrically identical within the OCC tolerance.
        Solids that overlap are split, and ``g.parts`` follows the pieces.
        The internal registry is then reconciled so only entities that
        survive the merge are tracked.

        This is the recommended post-processing step after importing IGES
        or STEP files, which routinely produce coincident points and
        overlapping curves at shared frame joints.

        Parameters
        ----------
        tolerance : float | None
            Geometric merge tolerance.  When provided, temporarily overrides
            ``Geometry.Tolerance`` and ``Geometry.ToleranceBoolean`` for the
            duration of this call, then restores the previous values.
            Use this when the IGES exporter introduced small coordinate
            imprecisions (e.g. ``tolerance=1e-3`` for mm-scale models).
            When None (default), the current Gmsh tolerance is used unchanged.
        sync : bool
            Synchronise the OCC kernel after merging (default True).
            Set to False only if you intend to call ``model.sync()``
            manually as part of a larger batch operation.

        Returns
        -------
        self — for method chaining

        Example
        -------
        ::

            imported = g.model.io.load_iges("Frame3D.iges", highest_dim_only=False)
            g.model.queries.remove_duplicates(tolerance=1e-3)
            g.plot.geometry(label_tags=True)
        """
        self._require_unfrozen("g.model.queries.remove_duplicates()")
        before = {d: len(gmsh.model.getEntities(d)) for d in range(4)}

        with _temporary_tolerance(tolerance):
            merge_duplicates(self._model._parent)

        if sync:
            gmsh.model.occ.synchronize()

        # Reconcile metadata — drop any (dim, tag) pairs that no longer
        # exist in the gmsh model after the merge.
        surviving: set[tuple[int, int]] = {
            (dim, tag)
            for dim in range(4)
            for _, tag in gmsh.model.getEntities(dim)
        }
        stale_dts = [dt for dt in self._model._metadata if dt not in surviving]
        for dt in stale_dts:
            del self._model._metadata[dt]

        # Reconcile label PGs: walk them all and drop dead entity tags.
        reconcile_label_pgs()

        after = {d: len(gmsh.model.getEntities(d)) for d in range(4)}
        removed = {d: before[d] - after[d] for d in range(4) if before[d] != after[d]}
        tol_str = f"tolerance={tolerance}" if tolerance is not None else ""
        self._model._log(
            f"remove_duplicates({tol_str}): merged {removed} entities "
            f"(before={before}, after={after})"
        )
        return self

    def make_conformal(
        self,
        *,
        dims     : list[int] | None = None,
        tolerance: float | None     = None,
        sync     : bool             = True,
    ) -> _Queries:
        """
        Fragment all entities against each other to produce a conformal model.

        Canonical fix for two flavours of disjoint topology:

        * **IGES/STEP imports** — CAD exporters routinely produce coincident
          vertices on separate BRep objects (column endpoints, beam endpoints)
          that share an XYZ but have no shared OCC point.
        * **Arc-built wires (``add_arc`` / ``add_circle(angle1,angle2)`` /
          ``add_ellipse(angle1,angle2)``)** — OCC creates fresh endpoint
          points on each partial-arc curve rather than welding to existing
          point tags. A wire built as `arc + line + line` is then topologically
          three disjoint pieces; the mesh produces two nodes at every
          arc-line junction with no moment continuity. ``make_conformal(dims=[1])``
          welds them at the geometry layer.

        A conformal model is required for FEM meshing because elements must
        share nodes at junctions rather than having two independent nodes
        at the same location.

        This method calls ``gmsh.model.occ.fragment()`` with all entities of
        the requested dimensions as both objects and tools.  OCC computes all
        intersections, splits curves at shared points, and merges coincident
        vertices — leaving a single connected topology.

        Parameters
        ----------
        dims : list[int] | None
            Dimensions to fragment.  Defaults to all non-empty dimensions
            present in the model (typically ``[1]`` for wireframe frames,
            ``[1, 2]`` for mixed models).  Pass ``[1]`` explicitly to
            restrict to curves only and avoid fragmenting surfaces.
        tolerance : float | None
            Geometric tolerance for OCC's intersection / coincidence detection.
            Temporarily overrides ``Geometry.ToleranceBoolean`` for the duration
            of the fragment call, then restores the original value.
            Use this when curves only touch at endpoints (no proper crossing)
            and the default OCC tolerance is too tight to detect them —
            e.g. ``tolerance=1.0`` for mm-scale models.
            When None (default), the current Gmsh tolerance is used unchanged.
        sync : bool
            Synchronise the OCC kernel after fragmenting (default True).

        Returns
        -------
        self — for method chaining

        Warnings
        --------
        ``make_conformal()`` **renumbers OCC entities**. Any
        :class:`Part` instances already constructed against the pre-fragment
        model hold stale entity-tag dicts in their ``Instance.entities``
        attribute, and a best-effort remap runs only for parts registered
        on the session at call time. For correctness:

        * **Preferred:** call ``make_conformal()`` *before* constructing
          ``Part`` / ``Assembly`` instances.
        * **Otherwise:** rebuild any ``Part`` instances after fragmenting.

        Same caveat for hand-stored ``(dim, tag)`` references in user code —
        fragment refreshes tags, so cached lookups will dangle.

        Example
        -------
        ::

            m1.model.io.load_iges("Frame3D.iges", highest_dim_only=False)
            m1.remove_duplicates(tolerance=1.0)
            m1.model.queries.make_conformal(dims=[1], tolerance=1.0)
            m1.plot.geometry(label_tags=True)
        """
        self._require_unfrozen("g.model.queries.make_conformal()")
        # Entities made with sync=False reach the model (and their held
        # labels bind) before the entity lists below are read.
        bind_held_labels()
        before = {d: len(gmsh.model.getEntities(d)) for d in range(4)}

        if dims is None:
            dims = [d for d in range(4) if gmsh.model.getEntities(d)]

        all_dimtags: list[tuple[int, int]] = [
            (d, tag)
            for d in dims
            for _, tag in gmsh.model.getEntities(d)
        ]

        if not all_dimtags:
            self._model._log("make_conformal(): no entities found, nothing to do")
            return self

        with pg_preserved() as pg, \
             _temporary_tolerance(tolerance, keys=("Geometry.ToleranceBoolean",)), \
             parts_told(self._model._parent, all_dimtags,
                        "g.model.queries.make_conformal()") as told:
            _, result_map = gmsh.model.occ.fragment(
                all_dimtags, [], removeObject=True, removeTool=True,
            )
            if sync:
                gmsh.model.occ.synchronize()
            pg.set_result(all_dimtags, result_map)
            told.result_map = result_map

        # Rebuild metadata from scratch — fragment renumbers entities.
        # Only kind/normal/point metadata is preserved; labels live
        # in g.labels (Gmsh PGs) and are remapped by remap_physical_groups.
        old_metadata = dict(self._model._metadata)
        self._model._metadata.clear()
        for d in range(4):
            for _, tag in gmsh.model.getEntities(d):
                old_entry = old_metadata.get((d, tag))
                if old_entry:
                    self._model._metadata[(d, tag)] = old_entry
                else:
                    self._model._metadata[(d, tag)] = {'kind': 'fragment'}

        after = {d: len(gmsh.model.getEntities(d)) for d in range(4)}
        delta = {d: after[d] - before[d] for d in range(4) if before[d] != after[d]}
        tol_str = f", tolerance={tolerance}" if tolerance is not None else ""
        self._model._log(
            f"make_conformal(dims={dims}{tol_str}): entity delta={delta} "
            f"(before={before}, after={after})"
        )
        return self

    # Alias so both ``model.fragment_all()`` and ``model.make_conformal()``
    # work — mirrors the Assembly API naming convention.
    fragment_all = make_conformal

    # ------------------------------------------------------------------
    # Geometry queries
    # ------------------------------------------------------------------

    def bounding_box(
        self,
        tag,
        *,
        dim: int = 3,
    ) -> tuple[float, float, float, float, float, float]:
        """
        Return the axis-aligned bounding box of an entity.

        ``tag`` accepts an int, a label, a PG name, or a ``(dim, tag)``
        tuple.  Must resolve to exactly one entity.  When ``tag`` is a
        bare int, ``dim`` is honoured as an explicit dimension hint
        (no live-model lookup) — important because Gmsh tag spaces are
        per-dimension, so the same int can refer to different entities
        at different dims.

        Returns
        -------
        (xmin, ymin, zmin, xmax, ymax, zmax)

        Example
        -------
        ``xmin, ymin, zmin, xmax, ymax, zmax = g.model.queries.bounding_box("box")``
        """
        self._require_kernel("g.model.queries.bounding_box()")
        if isinstance(tag, int) and not isinstance(tag, bool):
            return gmsh.model.getBoundingBox(dim, tag)
        from ._helpers import resolve_to_single_dimtag
        d, t = resolve_to_single_dimtag(
            tag, default_dim=dim, session=self._model._parent,
            what="bounding_box target",
        )
        return gmsh.model.getBoundingBox(d, t)

    def center_of_mass(
        self,
        tag,
        *,
        dim: int = 3,
    ) -> tuple[float, float, float]:
        """
        Return the center of mass of an entity.

        ``tag`` accepts an int, a label, a PG name, or a ``(dim, tag)``
        tuple.  Must resolve to exactly one entity.  Bare ints are
        interpreted at ``dim`` directly (no live-model lookup).

        Example
        -------
        ``cx, cy, cz = g.model.queries.center_of_mass("box")``
        """
        self._require_kernel("g.model.queries.center_of_mass()")
        if isinstance(tag, int) and not isinstance(tag, bool):
            return gmsh.model.occ.getCenterOfMass(dim, tag)
        from ._helpers import resolve_to_single_dimtag
        d, t = resolve_to_single_dimtag(
            tag, default_dim=dim, session=self._model._parent,
            what="center_of_mass target",
        )
        return gmsh.model.occ.getCenterOfMass(d, t)

    def mass(
        self,
        tag,
        *,
        dim: int = 3,
    ) -> float:
        """
        Return the mass (volume for 3D, area for 2D, length for 1D)
        of an entity.

        ``tag`` accepts an int, a label, a PG name, or a ``(dim, tag)``
        tuple.  Must resolve to exactly one entity.  Bare ints are
        interpreted at ``dim`` directly (no live-model lookup).

        Example
        -------
        ``vol = g.model.queries.mass("box")``
        """
        self._require_kernel("g.model.queries.mass()")
        if isinstance(tag, int) and not isinstance(tag, bool):
            return gmsh.model.occ.getMass(dim, tag)
        from ._helpers import resolve_to_single_dimtag
        d, t = resolve_to_single_dimtag(
            tag, default_dim=dim, session=self._model._parent,
            what="mass target",
        )
        return gmsh.model.occ.getMass(d, t)

    def boundary(
        self,
        tags: TagsLike,
        *,
        dim      : int  = 3,
        oriented : bool = False,
        combined : bool = True,
        recursive: bool = False,
    ) -> list[DimTag]:
        """
        Return the boundary entities of the given entities.

        Parameters
        ----------
        tags : int, label, PG name, ``(dim, tag)``, or list thereof.
            Strings are resolved as label first (Tier 1, ``g.labels``),
            then user physical-group name (Tier 2, ``g.physical``).
        dim : the dimension of plain tag numbers: ``boundary(1, dim=2)``
            is that of surface 1, also when there is a solid 1.  A number
            that no shape of dimension *dim* has is looked for from solids
            down to points.  A name brings its own dimensions.
        oriented : if True, return oriented boundary (signs on tags).
        combined : if True, return the boundary of the combined entities.
        recursive : if True, recurse down to dimension 0.

        Returns
        -------
        list[DimTag]
            Boundary entities as (dim, tag) pairs.

        Example
        -------
        ::

            faces = g.model.queries.boundary(vol_tag)            # by tag
            edges = g.model.queries.boundary("Plate", dim=2)     # by label
        """
        self._require_kernel("g.model.queries.boundary()")
        if isinstance(tags, str):
            from ._helpers import _resolve_string_to_dimtags
            dt = _resolve_string_to_dimtags(
                tags, default_dim=dim, session=self._model._parent,
            )
        elif (
            isinstance(tags, list)
            and tags
            and all(isinstance(t, str) for t in tags)
        ):
            from ._helpers import _resolve_string_to_dimtags
            dt = []
            for name in tags:
                dt.extend(_resolve_string_to_dimtags(
                    name, default_dim=dim, session=self._model._parent,
                ))
        else:
            dt = self._model._as_dimtags(tags, dim)
        return gmsh.model.getBoundary(
            dt,
            combined=combined,
            oriented=oriented,
            recursive=recursive,
        )

    def _resolve_to_dimtags(self, tag) -> list[DimTag]:
        """Resolve int / label / PG / dimtag (or list of) to dimtags."""
        if isinstance(tag, str):
            from ._helpers import _resolve_string_to_dimtags
            return _resolve_string_to_dimtags(
                tag, default_dim=3, session=self._model._parent,
            )
        return self._model._as_dimtags(tag)

    def boundary_curves(self, tag) -> list[DimTag]:
        """
        Return all unique curves (dim = 1) on the boundary of an entity.

        Wraps the two-step query needed to get a volume's edges:
        ``boundary(vol)`` skips straight to vertices when ``recursive=True``,
        so the correct pattern is to fetch faces first, then walk each face's
        boundary individually with ``combined=False`` (so shared edges are not
        cancelled), and deduplicate the result.

        Parameters
        ----------
        tag : int, label, PG name, ``(dim, tag)`` tuple, or list thereof.

        Returns
        -------
        list[DimTag]
            ``(1, curve_tag)`` pairs, deduplicated.

        Example
        -------
        ::

            edges = g.model.queries.boundary_curves('box')   # 12 edges
            edges = g.model.queries.boundary_curves(surf)    # 4 edges of a face
        """
        # Guarded here as well as in boundary(), so the message names
        # this call rather than the delegate underneath it.
        self._require_kernel("g.model.queries.boundary_curves()")
        owners = self._resolve_to_dimtags(tag)
        # If the entities are already curves, return them deduplicated.
        if all(d == 1 for d, _ in owners):
            return list(dict.fromkeys(owners))
        # Surfaces → walk one more level with combined=False to keep shared edges.
        if all(d == 2 for d, _ in owners):
            return list(dict.fromkeys(
                self.boundary(owners, combined=False, oriented=False)
            ))
        # Volumes (or mixed): faces first, then their individual boundaries.
        faces = self.boundary(owners, oriented=False)
        return list(dict.fromkeys(
            self.boundary(faces, combined=False, oriented=False)
        ))

    def boundary_points(self, tag) -> list[DimTag]:
        """
        Return all unique points (dim = 0) on the boundary of an entity.

        Equivalent to ``boundary(tag, recursive=True)`` for volumes —
        Gmsh's recursive walk goes straight to dim=0 — but provided as a
        named alias for symmetry with ``boundary_curves``.

        Example
        -------
        ::

            corners = g.model.queries.boundary_points('box')   # 8 corners
        """
        self._require_kernel("g.model.queries.boundary_points()")
        owners = self._resolve_to_dimtags(tag)
        return list(dict.fromkeys(
            dt for dt in self.boundary(owners, oriented=False, recursive=True)
            if dt[0] == 0
        ))

    def adjacencies(
        self,
        tag: Tag,
        *,
        dim: int = 3,
    ) -> tuple[list[Tag], list[Tag]]:
        """
        Return entities adjacent to the given entity.

        ``dim`` is the dimension of *tag*: ``adjacencies(1, dim=2)`` is
        about surface 1, also when there is a solid 1.  If no shape of
        dimension *dim* has the tag, it is looked for from solids down to
        points.

        Returns
        -------
        (upward, downward)
            ``upward`` — tags of entities of ``dim + 1`` that contain
            this entity.
            ``downward`` — tags of entities of ``dim - 1`` on this
            entity's boundary.

        Example
        -------
        ::

            up, down = g.model.queries.adjacencies(face_tag, dim=2)
            # up   = volumes bounded by this face
            # down = curves on this face's boundary
        """
        self._require_kernel("g.model.queries.adjacencies()")
        d = self._model._resolve_dim(tag, dim)
        up, down = gmsh.model.getAdjacencies(d, tag)
        return list(up), list(down)

    def entities_in_bounding_box(
        self,
        xmin: float, ymin: float, zmin: float,
        xmax: float, ymax: float, zmax: float,
        *,
        dim: int = -1,
    ) -> list[DimTag]:
        """
        Return all entities inside a bounding box.

        Parameters
        ----------
        xmin, ymin, zmin, xmax, ymax, zmax : box limits.
        dim : restrict to this dimension (-1 = all dimensions).

        Returns
        -------
        list[DimTag]

        Example
        -------
        ::

            # Find all entities in a region
            found = g.model.queries.entities_in_bounding_box(
                0, 0, 0,  10, 10, 10, dim=3
            )
        """
        self._require_kernel("g.model.queries.entities_in_bounding_box()")
        return gmsh.model.getEntitiesInBoundingBox(
            xmin, ymin, zmin, xmax, ymax, zmax, dim,
        )

    # ------------------------------------------------------------------
    # Geometric primitives — factories so users never need to import
    # ------------------------------------------------------------------

    def plane(self, *args, **kwargs) -> Plane:
        """
        Construct a :class:`Plane` for use with
        ``m.model.select(...).crossing_plane(plane, mode=...)`` (or any
        other API that accepts a plane spec).

        Forms accepted
        --------------
        ``plane(z=0)`` / ``plane(x=5)``
            Axis-aligned plane.
        ``plane(p1, p2, p3)``
            Plane through three non-collinear points.
        ``plane(normal=(0, 0, 1), through=(0, 0, 5))``
            Direct construction from a normal and an anchor point.

        Example
        -------
        ::

            mid = m.model.queries.plane(z=2.5)
            faces_cut = m.model.select(faces, dim=2).crossing_plane(
                mid, mode="crossing")
            below     = m.model.select(faces, dim=2).crossing_plane(
                mid, mode="not_crossing")
        """
        if args and not kwargs:
            if len(args) == 3:
                return Plane.through(*args)
            raise ValueError(
                "plane(*args) needs 3 points; got "
                f"{len(args)}.  Did you mean plane(z=0)?"
            )
        if kwargs and not args:
            if 'normal' in kwargs and 'through' in kwargs:
                import numpy as _np
                n = _np.asarray(kwargs['normal'], dtype=float)
                n = n / _np.linalg.norm(n)
                a = _np.asarray(kwargs['through'], dtype=float)
                return Plane(normal=n, anchor=a)
            return Plane.at(**kwargs)
        raise ValueError(
            "plane() takes either an axis kwarg (z=0), 3 positional points, "
            "or normal=/through= kwargs."
        )

    # ------------------------------------------------------------------
    # Registry
    # ------------------------------------------------------------------

    def registry(self) -> pd.DataFrame:
        """
        Return a DataFrame of all entities created through this helper.

        Indexed by ``(dim, tag)`` — matching Gmsh's identity model where
        tags are only unique within a dimension.

        Columns: ``kind``, ``label``

        The ``label`` column is populated from ``g.labels`` (the single
        source of truth), not from the metadata dict.
        """
        if not self._model._metadata:
            return pd.DataFrame(columns=['dim', 'tag', 'kind', 'label'])

        # Build label reverse map from g.labels
        labels_comp = getattr(self._model._parent, 'labels', None)
        label_map: dict[tuple[int, int], str] = {}
        if labels_comp is not None:
            try:
                label_map = labels_comp.reverse_map()
            except Exception:
                pass

        rows = []
        for (dim, tag), info in self._model._metadata.items():
            row = {'dim': dim, 'tag': tag, **info}
            row['label'] = label_map.get((dim, tag), '')
            rows.append(row)
        return (
            pd.DataFrame(rows)
            .set_index(['dim', 'tag'])
            .sort_index()
        )
