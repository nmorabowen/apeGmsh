from __future__ import annotations

import math
from typing import TYPE_CHECKING

import gmsh

from ._helpers import Tag, DimTag, resolve_to_dimtags
from .Labels import pg_preserved_identity
from ._parts_fragmentation import parts_told
from apeGmsh._types import EntityRefs

if TYPE_CHECKING:
    from .Model import Model


class _Transforms:
    """Transform and extrusion/revolution sub-composite extracted from Model."""

    def __init__(self, model: "Model") -> None:
        self._model = model

    def _resolve_dt(self, refs: EntityRefs, dim: int) -> list[DimTag]:
        """Resolve any flexible-ref form to ``[(dim, tag), ...]``.

        Accepts int / str (label or PG name) / ``(dim, tag)`` / list of
        any mix; bare ints are of dimension *dim* if the model has such
        a shape (see :func:`resolve_dim`).
        """
        # Phase 3B.2d / ADR 0038 — every public transform method
        # routes through ``_resolve_dt`` to translate its tag
        # argument; centralising the freeze guard here covers
        # translate / rotate / scale / mirror / copy / extrude /
        # revolve / sweep / thru_sections in one place.
        from ._compose_errors import chain_phase_guard
        chain_phase_guard(
            self._model._parent, "g.model.transforms.<mutate>"
        )
        return resolve_to_dimtags(
            refs, default_dim=dim, session=self._model._parent,
        )

    # ------------------------------------------------------------------
    # Transforms  (all return self for chaining)
    # ------------------------------------------------------------------

    def translate(
        self,
        tags: EntityRefs,
        dx: float, dy: float, dz: float,
        *,
        dim : int  = 3,
        sync: bool = True,
    ) -> "_Transforms":
        """
        Translate entities by (dx, dy, dz).

        ``tags`` accepts int / label / PG name / ``(dim, tag)`` / list
        of any mix.  *dim* is the dimension of plain tag numbers:
        ``translate(1, ..., dim=2)`` moves surface 1, also when there is a
        solid 1.  A number that no shape of dimension *dim* has is looked
        for from solids down to points.  To move the face of a solid takes
        it out of the solid, which keeps its own.

        Example
        -------
        ::

            g.model.transforms.translate(box, 5, 0, 0)
            g.model.transforms.translate("col.body", 0, 0, 5)
        """
        with pg_preserved_identity():
            dts = self._resolve_dt(tags, dim)
            with parts_told(self._model._parent, dts,
                            "g.model.transforms.translate()", "move"):
                gmsh.model.occ.translate(dts, dx, dy, dz)
                if sync:
                    gmsh.model.occ.synchronize()
        self._model._log(f"translate by ({dx}, {dy}, {dz})")
        return self

    def rotate(
        self,
        tags  : EntityRefs,
        angle : float,
        *,
        ax: float = 0.0, ay: float = 0.0, az: float = 1.0,
        cx: float = 0.0, cy: float = 0.0, cz: float = 0.0,
        dim : int  = 3,
        sync: bool = True,
    ) -> "_Transforms":
        """
        Rotate entities around an axis through (cx, cy, cz) with direction
        (ax, ay, az) by ``angle`` radians.

        ``tags`` accepts any flexible-ref form, and *dim* is the dimension
        of plain tag numbers (see :meth:`translate`).

        Example
        -------
        ``g.model.transforms.rotate(box, math.pi / 4, az=1)``
        """
        with pg_preserved_identity():
            dts = self._resolve_dt(tags, dim)
            with parts_told(self._model._parent, dts,
                            "g.model.transforms.rotate()", "move"):
                gmsh.model.occ.rotate(
                    dts,
                    cx, cy, cz,
                    ax, ay, az,
                    angle,
                )
                if sync:
                    gmsh.model.occ.synchronize()
        self._model._log(
            f"rotate {math.degrees(angle):.2f}\u00b0 about axis=({ax},{ay},{az}) "
            f"through ({cx},{cy},{cz})"
        )
        return self

    def scale(
        self,
        tags: EntityRefs,
        sx: float, sy: float, sz: float,
        *,
        cx: float = 0.0, cy: float = 0.0, cz: float = 0.0,
        dim : int  = 3,
        sync: bool = True,
    ) -> "_Transforms":
        """
        Scale (dilate) entities by (sx, sy, sz) from centre (cx, cy, cz).

        ``tags`` accepts any flexible-ref form, and *dim* is the dimension
        of plain tag numbers (see :meth:`translate`).

        Example
        -------
        ``g.model.transforms.scale(box, 2, 2, 2)``   # uniform double
        """
        with pg_preserved_identity():
            dts = self._resolve_dt(tags, dim)
            with parts_told(self._model._parent, dts,
                            "g.model.transforms.scale()", "move"):
                gmsh.model.occ.dilate(
                    dts,
                    cx, cy, cz,
                    sx, sy, sz,
                )
                if sync:
                    gmsh.model.occ.synchronize()
        self._model._log(f"scale ({sx},{sy},{sz}) about ({cx},{cy},{cz})")
        return self

    def mirror(
        self,
        tags: EntityRefs,
        a: float, b: float, c: float, d: float,
        *,
        dim : int  = 3,
        sync: bool = True,
    ) -> "_Transforms":
        """
        Mirror entities through the plane ax + by + cz + d = 0.

        ``tags`` accepts any flexible-ref form, and *dim* is the dimension
        of plain tag numbers (see :meth:`translate`).

        Example
        -------
        ``g.model.transforms.mirror(box, 1, 0, 0, 0)``   # reflect through YZ plane
        """
        with pg_preserved_identity():
            dts = self._resolve_dt(tags, dim)
            with parts_told(self._model._parent, dts,
                            "g.model.transforms.mirror()", "move"):
                gmsh.model.occ.mirror(dts, a, b, c, d)
                if sync:
                    gmsh.model.occ.synchronize()
        self._model._log(f"mirror through plane {a}x + {b}y + {c}z + {d} = 0")
        return self

    def copy(
        self,
        tags: EntityRefs,
        *,
        dim : int  = 3,
        sync: bool = True,
    ) -> list[Tag]:
        """
        Duplicate entities.  Returns the tags of the new copies.

        ``tags`` accepts any flexible-ref form, and *dim* is the dimension
        of plain tag numbers (see :meth:`translate`).

        Example
        -------
        ``copies = g.model.transforms.copy([box, sphere])``
        """
        with pg_preserved_identity():
            new_dimtags = gmsh.model.occ.copy(self._resolve_dt(tags, dim))
            if sync:
                gmsh.model.occ.synchronize()
        new_tags = [t for _, t in new_dimtags]
        self._model._log(f"copy -> new tags {new_tags}")
        return new_tags

    # ------------------------------------------------------------------
    # Extrusion / Revolution  (generative sweep ops)
    # ------------------------------------------------------------------

    def extrude(
        self,
        tags: EntityRefs,
        dx: float, dy: float, dz: float,
        *,
        dim          : int             = 2,
        num_elements : list[int] | None = None,
        heights      : list[float] | None = None,
        recombine    : bool            = False,
        sync         : bool            = True,
    ) -> list[DimTag]:
        """
        Linear extrusion \u2014 sweeps entities along (dx, dy, dz).

        Creates new geometry one dimension up: point -> curve,
        curve -> surface, surface -> volume.

        Parameters
        ----------
        tags : entities to extrude.
        dx, dy, dz : extrusion vector.
        dim : the dimension of plain tag numbers (default 2, a surface;
            see :meth:`translate`).
        num_elements : structured layer counts, e.g. ``[10]`` for
            10 layers.  Empty list (default) = unstructured.
        heights : relative heights per layer, e.g. ``[0.3, 0.7]``.
            Must sum to 1.0 when provided.  Empty = uniform layers.
        recombine : if True, produce hex/quad elements instead of
            tet/tri (requires structured layers).
        sync : synchronise OCC kernel after extrusion (default True).

        Returns
        -------
        list[DimTag]
            All generated (dim, tag) pairs.  For a surface -> volume
            extrusion the list contains the top face, the volume, and
            the lateral faces \u2014 index into it to assign physical groups.

        Example
        -------
        ::

            surf = g.model.geometry.add_plane_surface(loop)
            out  = g.model.transforms.extrude(surf, 0, 0, 3.0, num_elements=[10])
            # out[0] = (2, top_face), out[1] = (3, volume), ...
        """
        dt = self._resolve_dt(tags, dim)
        ne = num_elements if num_elements is not None else []
        ht = heights if heights is not None else []
        with pg_preserved_identity():
            result: list[tuple[int, int]] = gmsh.model.occ.extrude(
                dt, dx, dy, dz,
                numElements=ne,
                heights=ht,
                recombine=recombine,
            )
            if sync:
                gmsh.model.occ.synchronize()
        for d, t in result:
            self._model._register(d, t, None, 'extrude')
        self._model._log(
            f"extrude({dt}, ({dx},{dy},{dz})) -> {len(result)} entities"
        )
        return result

    def revolve(
        self,
        tags  : EntityRefs,
        angle : float,
        *,
        x : float = 0.0, y : float = 0.0, z : float = 0.0,
        ax: float = 0.0, ay: float = 0.0, az: float = 1.0,
        dim          : int             = 2,
        num_elements : list[int] | None = None,
        heights      : list[float] | None = None,
        recombine    : bool            = False,
        sync         : bool            = True,
    ) -> list[DimTag]:
        """
        Revolution \u2014 sweeps entities around an axis.

        Parameters
        ----------
        tags : entities to revolve.
        angle : sweep angle in radians (2\u03c0 for full revolution).
        x, y, z : point on the rotation axis.
        ax, ay, az : direction vector of the rotation axis.
        dim : the dimension of plain tag numbers (default 2, a surface;
            see :meth:`translate`).
        num_elements, heights, recombine : same as :meth:`extrude`.
        sync : synchronise OCC kernel (default True).

        Returns
        -------
        list[DimTag]
            All generated (dim, tag) pairs.

        Example
        -------
        ::

            # Revolve a cross-section 360\u00b0 around the Y axis
            out = g.model.transforms.revolve(profile, 2 * math.pi, ay=1)
        """
        dt = self._resolve_dt(tags, dim)
        ne = num_elements if num_elements is not None else []
        ht = heights if heights is not None else []
        with pg_preserved_identity():
            result: list[tuple[int, int]] = gmsh.model.occ.revolve(
                dt, x, y, z, ax, ay, az, angle,
                numElements=ne,
                heights=ht,
                recombine=recombine,
            )
            if sync:
                gmsh.model.occ.synchronize()
        for d, t in result:
            self._model._register(d, t, None, 'revolve')
        self._model._log(
            f"revolve({dt}, angle={math.degrees(angle):.1f}\u00b0, "
            f"axis=({ax},{ay},{az}) through ({x},{y},{z})) "
            f"-> {len(result)} entities"
        )
        return result

    # ------------------------------------------------------------------
    # Sweep along a path  (OCC pipe)
    # ------------------------------------------------------------------

    def sweep(
        self,
        profiles : EntityRefs,
        path     : Tag,
        *,
        dim       : int        = 2,
        trihedron : str        = "DiscreteTrihedron",
        label     : str | None = None,
        sync      : bool       = True,
    ) -> list[DimTag]:
        """
        Sweep one or more profile entities along an arbitrary wire.

        This is the "constant-section sweep" operation: a single profile
        (point, curve, or surface) is translated along *path*, generating
        geometry one dimension up — point -> curve, curve -> surface,
        surface -> volume.  Unlike :meth:`extrude` the path does not have
        to be a straight line: it can be any OCC wire built from lines,
        arcs, splines, or a mix, assembled via
        :meth:`~Model.add_wire`.

        Parameters
        ----------
        profiles : entity or entities to sweep.  For a solid you
            normally pass a plane surface.
        path : tag of an OCC wire to sweep along (use
            :meth:`~Model.add_wire` to build it).  A curve_loop can be
            used for closed paths.
        dim : the dimension of plain tag numbers in *profiles*
            (default 2, a surface; see :meth:`translate`).
        trihedron : how the profile frame is transported along the
            path.  One of ``"DiscreteTrihedron"`` (default),
            ``"CorrectedFrenet"``, ``"Fixed"``, ``"Frenet"``,
            ``"ConstantNormal"``, ``"Darboux"``, ``"GuideAC"``,
            ``"GuidePlan"``, ``"GuideACWithContact"``,
            ``"GuidePlanWithContact"``.  Most structural workflows
            want the default; use ``"Frenet"`` for smooth curves
            without inflection and ``"Fixed"`` to keep the profile's
            orientation constant in world space.
        label : optional label applied to the highest-dimension
            survivor of the sweep (the volume for a surface sweep).
        sync : synchronise the OCC kernel after the call (default
            True).

        Returns
        -------
        list[DimTag]
            All generated ``(dim, tag)`` pairs.  Index into the list
            to grab the volume, the lateral faces, or the end caps and
            assign them to physical groups.

        Example
        -------
        ::

            section = g.model.geometry.add_plane_surface(loop, label="I_section")
            path    = g.model.geometry.add_wire([arc1, line1, arc2])
            out     = g.model.transforms.sweep(section, path, label="curved_beam")
        """
        dt = self._resolve_dt(profiles, dim)
        with pg_preserved_identity():
            result: list[tuple[int, int]] = gmsh.model.occ.addPipe(
                dt, int(path), trihedron=trihedron,
            )
            if sync:
                gmsh.model.occ.synchronize()

        if result and label is not None:
            max_dim = max(d for d, _ in result)
            for d, t in result:
                lbl = label if d == max_dim else None
                self._model._register(d, t, lbl, 'sweep')
        else:
            for d, t in result:
                self._model._register(d, t, None, 'sweep')

        self._model._log(
            f"sweep({dt}, path={path}, trihedron={trihedron!r}) "
            f"-> {len(result)} entities"
        )
        return result

    # ------------------------------------------------------------------
    # Variable-section sweep  (OCC thru-sections / loft)
    # ------------------------------------------------------------------

    def thru_sections(
        self,
        wires : list[Tag],
        *,
        make_solid     : bool       = True,
        make_ruled     : bool       = False,
        max_degree     : int        = -1,
        continuity     : str        = "",
        parametrization: str        = "",
        smoothing      : bool       = False,
        label          : str | None = None,
        sync           : bool       = True,
    ) -> list[DimTag]:
        """
        Variable-section sweep — loft a volume (or surface shell)
        through an ordered list of wires.

        This is the right operation when the cross-section *changes*
        along the sweep: a tapered column, a transition piece between
        two different flange shapes, a blended nozzle.  Each wire
        defines one intermediate section; OCC builds a smooth surface
        that interpolates between them and (optionally) caps the ends
        to produce a solid.

        All wires should be topologically similar (same number of
        sub-curves in the same order) for reliable lofting.  Open wires
        produce a skin; closed wires with ``make_solid=True`` produce a
        solid.

        Parameters
        ----------
        wires : ordered list of wire tags (build each one with
            :meth:`~Model.add_wire`).  At least two wires are required.
        make_solid : if True (default), cap the ends and return a
            solid; if False, return only the skinned surface(s).
        make_ruled : if True, force the lateral faces to be ruled
            surfaces (linear interpolation between adjacent sections).
        max_degree : maximum degree of the resulting surface
            (``-1`` = OCC default).
        continuity : ``"C0"``, ``"G1"``, ``"C1"``, ``"G2"``, ``"C2"``,
            ``"C3"``, or ``"CN"`` (``""`` = OCC default).
        parametrization : ``"ChordLength"``, ``"Centripetal"``, or
            ``"IsoParametric"`` (``""`` = OCC default).
        smoothing : if True, apply a smoothing pass to the resulting
            surface.
        label : optional label applied to the highest-dimension
            survivor (the volume when ``make_solid=True``).
        sync : synchronise the OCC kernel after the call (default
            True).

        Returns
        -------
        list[DimTag]
            All generated ``(dim, tag)`` pairs.

        Example
        -------
        ::

            w_base = g.model.geometry.add_wire([lb1, lb2, lb3, lb4])
            w_top  = g.model.geometry.add_wire([lt1, lt2, lt3, lt4])
            out    = g.model.transforms.thru_sections(
                [w_base, w_top],
                make_solid=True,
                label="tapered_column",
            )
        """
        if len(wires) < 2:
            raise ValueError(
                "thru_sections requires at least two wires (got "
                f"{len(wires)})."
            )
        with pg_preserved_identity():
            result: list[tuple[int, int]] = gmsh.model.occ.addThruSections(
                list(wires),
                makeSolid      = make_solid,
                makeRuled      = make_ruled,
                maxDegree      = max_degree,
                continuity     = continuity,
                parametrization= parametrization,
                smoothing      = smoothing,
            )
            if sync:
                gmsh.model.occ.synchronize()

        if result and label is not None:
            max_dim = max(d for d, _ in result)
            for d, t in result:
                lbl = label if d == max_dim else None
                self._model._register(d, t, lbl, 'thru_sections')
        else:
            for d, t in result:
                self._model._register(d, t, None, 'thru_sections')

        self._model._log(
            f"thru_sections(wires={list(wires)}, solid={make_solid}) "
            f"-> {len(result)} entities"
        )
        return result
