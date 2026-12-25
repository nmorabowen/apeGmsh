"""
SectionsBuilder — composite for building sections directly in session.
=====================================================================

Accessed via ``g.sections``.  Builds parametric cross-section
geometry directly in the current apeGmsh session — no Part
intermediary, no STEP round-trip, no sidecar.  Labels are created
natively in the session's label system.

Returns an :class:`Instance` with ``.labels`` accessor so the user
can address sub-regions by name.

Usage::

    with apeGmsh("frame") as g:
        col = g.sections.W_solid(
            bf=150, tf=20, h=300, tw=10, length=2000, label="col",
        )
        col.labels.web           # -> "col.web"
        col.labels.start_face    # -> "col.start_face"
"""
from __future__ import annotations

import math
import warnings
from contextlib import contextmanager
from typing import TYPE_CHECKING, Callable, Sequence

import gmsh

if TYPE_CHECKING:
    from apeGmsh._types import DimTag
    from apeGmsh._types import SessionProtocol as _SessionBase
    from apeGmsh.core._parts_registry import Instance


from apeGmsh._logging import _HasLogging
from apeGmsh.core._geometry_errors import WarnGeomCoincidentFace
from apeGmsh.core._model_boolean import _boundary_closure
from apeGmsh.core._section_placement import apply_placement
from ._classify import (
    classify_end_faces,
    classify_w_volumes,
    classify_w_outer_faces,
    classify_tee_outer_faces,
    classify_angle_outer_faces,
)


@contextmanager
def silent_section_slices():
    """Suppress :class:`WarnGeomCoincidentFace` inside a section builder.

    Parametric section profiles (W, channel, T, double-angle, etc.)
    deliberately slice at face coordinates (``tw/2``, ``h/2``, ...)
    to produce hex-friendly sub-volumes.  Every one of those slices
    coincides with a face of the just-extruded profile and would fire
    a :class:`WarnGeomCoincidentFace`.  The advisory is meant for
    user code where the coincidence is accidental; in the section
    builders it's by design, and the post-op sweep handles the
    orphan regardless.  Wrap each builder's slice block in this
    context manager.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WarnGeomCoincidentFace)
        yield


class _PrefixedLabels:
    """Proxy that prepends ``prefix.`` to every :meth:`add` call.

    Lets the standalone classify helpers (which use bare names like
    ``"body"``, ``"start_face"``) work inside a shared session where
    labels must be namespaced per instance.
    """
    __slots__ = ("_labels", "_prefix")

    def __init__(self, labels, prefix: str) -> None:
        self._labels = labels
        self._prefix = prefix

    def add(self, dim, tags, name: str) -> None:
        self._labels.add(dim, tags, name=f"{self._prefix}.{name}")


def _faces_of(volumes: list[int]) -> list[int]:
    """The faces of *volumes*."""
    return _with_bounds([(3, t) for t in volumes])[2]


def _with_bounds(shapes: "list[DimTag]") -> dict[int, list[int]]:
    """``{dim: [tag, ...]}`` of *shapes* and of all that bounds them."""
    entities: dict[int, list[int]] = {}
    for d, t in sorted(_boundary_closure(shapes)):
        entities.setdefault(d, []).append(t)
    return entities


class SectionsBuilder(_HasLogging):
    """Direct in-session section builder (``g.sections``)."""

    _log_prefix = "Sections"

    def __init__(self, parent: "_SessionBase") -> None:
        self._parent = parent

    @contextmanager
    def _others_kept(self):
        """Keep the shapes that are in the model now.

        ``slice()`` ends with a sweep of the whole model.  It deletes the
        plates and lines that are not in ``_metadata`` and have no label or
        group: the pieces of ``g.parts.fragment_all()``, raw gmsh shapes
        (#3552).  In here they are in ``_metadata``.  They leave it after,
        also a curve that has the number of a curve loop of the section.
        """
        meta = self._parent.model._metadata
        gmsh.model.occ.synchronize()
        others = [e for e in gmsh.model.getEntities() if e not in meta]
        meta.update({e: {} for e in others})
        try:
            yield
        finally:
            for e in others:
                meta.pop(e, None)

    def _extrude_and_slice(
        self,
        profile: list[int],
        length: float,
        cuts: Sequence[tuple[str, float]],
    ) -> list[int]:
        """Extrude *profile* along +Z and cut it at the ``(axis, offset)``
        planes, and nothing else.  Returns the volumes."""
        geo = self._parent.model.geometry
        # (dim, tag): a bare tag could be read as a volume of the model
        out = self._parent.model.transforms.extrude(
            [(2, t) for t in profile], 0, 0, length)
        vols = [t for d, t in out if d == 3]
        with silent_section_slices():
            for axis, offset in cuts:
                vols = geo.slice(vols, axis=axis, offset=offset, dim=3)
        return sorted(vols)

    def _build_section(
        self,
        build_fn: "Callable[[], list[DimTag]]",
        label: str,
        translate: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotate: tuple[float, ...] | None = None,
        lc: float = 1e22,
        *,
        anchor=None,
        align=None,
        length: float | None = None,
    ) -> "Instance":
        """Shared helper: run the build function, place what it made and
        register it as an Instance.

        ``build_fn`` returns the shapes of the section: its volumes, or
        the surfaces of a shell or a face.  The model can hold other
        shapes, so nothing here or in ``build_fn`` reads the whole model.
        """
        # Phase 3B.2d / ADR 0038 — section-builder mutates gmsh state +
        # the parts registry, both forbidden in chain phase.
        from apeGmsh.core._compose_errors import chain_phase_guard
        chain_phase_guard(self._parent, f"g.sections.<build>({label})")
        from apeGmsh.core._parts_registry import Instance

        parts = getattr(self._parent, 'parts', None)

        # Check instance label uniqueness BEFORE building geometry.
        # If we build first and check later, a duplicate label leaves
        # orphaned geometry + labels in the session with no cleanup.
        if parts is not None and label in parts._instances:
            raise ValueError(
                f"Section label '{label}' already exists in the "
                f"session. Use a different label."
            )

        meta = self._parent.model._metadata
        known = set(meta)

        # Creates geometry + labels directly in the current session
        with self._others_kept():
            shapes = build_fn()
        entities = _with_bounds(shapes)

        # OCC operations (add_rectangle, extrude, fragment, …) create
        # BRep points with lc=0.  If MeshSizeFromPoints is on (default),
        # those zeros override set_global_size and cause
        # "Wrong mesh element size lc = 0" errors.
        # When lc is the default 1e22, section points impose no size
        # constraint — set_global_size governs.  When the user passes a
        # specific value, that becomes the section's target element size.
        new_pts = entities.get(0, [])
        if new_pts:
            gmsh.model.mesh.setSize([(0, t) for t in new_pts], lc)

        # Compose anchor/align (local-frame placement) AND the user's
        # translate/rotate into one affine matrix and apply via a
        # single OCC call.  Each separate sync would renumber boundary
        # sub-topology and force its own snap/restore cycle — composing
        # avoids that entirely.  ``affected`` keeps the PG handling
        # scoped to this section in a shared session.
        needs_placement = (
            anchor is not None or align is not None
            or translate != (0.0, 0.0, 0.0) or rotate is not None
        )
        if needs_placement:
            affected: list[tuple[int, int]] = [
                (int(d), int(t))
                for d, tags in entities.items()
                for t in tags
            ]
            apply_placement(
                anchor if anchor is not None else "start",
                align if align is not None else "z",
                length=length,
                user_translate=translate,
                user_rotate=rotate,
                dimtags=shapes,
                affected=affected,
            )
            # The move gave new tags to all that bounds the shapes.
            entities = _with_bounds(shapes)

        # What the build registered and is gone now (the points and curves
        # that the move replaced, a curve loop) would stop ``generate()``.
        live = set(gmsh.model.getEntities())
        for dt in set(meta) - known - live:
            del meta[dt]

        # Labels of this section: by (dim, tag), because a volume of
        # another part can have the tag of a face of this one.
        labels_comp = getattr(self._parent, 'labels', None)
        label_names: list[str] = []
        if labels_comp is not None:
            names = labels_comp._names_by_entity()
            label_names = sorted({
                name for d, tags in entities.items() for t in tags
                for name in names.get((d, t), ())
            })

        # Create umbrella label for the entire section instance
        # (mirrors _parts_registry._import_cad).
        if labels_comp is not None:
            top_dim = max(entities)
            try:
                labels_comp.add(top_dim, entities[top_dim], name=label)
                label_names.append(label)
            except Exception as exc:
                import warnings
                warnings.warn(
                    f"Umbrella label creation failed for "
                    f"{label!r} (dim={top_dim}): {exc}",
                    stacklevel=2,
                )

        # Compute bbox
        bbox = None
        if parts is not None:
            dimtags_all = [
                (d, t) for d, tags in entities.items() for t in tags
            ]
            bbox = parts._compute_bbox(dimtags_all)

        # Register as an Instance in parts registry
        if parts is not None:
            parts._counter += 1

        inst = Instance(
            label=label,
            part_name=label,
            entities=entities,
            translate=translate,
            rotate=rotate,
            bbox=bbox,
            label_names=label_names,
        )

        if parts is not None:
            parts._register_instance(inst)

        self._log(
            f"built {label!r}: {sum(len(v) for v in entities.values())} "
            f"entities, labels={label_names}"
        )
        return inst

    # ------------------------------------------------------------------
    # W-shape solid
    # ------------------------------------------------------------------

    def W_solid(
        self,
        bf: float,
        tf: float,
        h: float,
        tw: float,
        length: float,
        *,
        anchor="start",
        align="z",
        label: str = "W_solid",
        lc: float = 1e22,
        translate: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotate: tuple[float, ...] | None = None,
    ) -> "Instance":
        """Build a W-shape solid directly in the current session.

        Same geometry as :func:`apeGmsh.sections.W_solid` but
        without a Part intermediary.  Returns an Instance with
        ``.labels`` accessor.

        Parameters
        ----------
        anchor : str or (x, y, z), default ``"start"``
            Re-origin the section in its local frame before optional
            ``align`` and before the user's ``translate``/``rotate``.
            See :func:`apeGmsh.core._section_placement.compute_anchor_offset`.
        align : str or (ax, ay, az), default ``"z"``
            Reorient the local +Z axis to a world direction.
            See :func:`apeGmsh.core._section_placement.compute_alignment_rotation`.
        lc : float
            Target element size for this section's BRep points.
            Default ``1e22`` imposes no constraint — element size
            is governed by :meth:`set_global_size` alone.

        Example
        -------
        ::

            with apeGmsh("frame") as g:
                col = g.sections.W_solid(
                    bf=150, tf=20, h=300, tw=10, length=2000,
                    label="col", lc=50,
                )
                g.mesh.sizing.set_global_size(100)
                g.mesh.generation.generate(3)
        """
        def _build():
            geo = self._parent.model.geometry
            boo = self._parent.model.boolean

            total_h = 2 * tf + h
            outer  = geo.add_rectangle(x=-bf/2, y=-total_h/2, z=0, dx=bf, dy=total_h)
            void_l = geo.add_rectangle(x=-bf/2, y=-h/2, z=0, dx=bf/2-tw/2, dy=h)
            void_r = geo.add_rectangle(x=tw/2,  y=-h/2, z=0, dx=bf/2-tw/2, dy=h)
            profile = boo.cut(
                (2, outer), [(2, void_l), (2, void_r)], dim=2)
            vols = self._extrude_and_slice(profile, length, (
                ('x', -tw/2), ('x', tw/2), ('y', h/2), ('y', -h/2)))

            lbl = _PrefixedLabels(self._parent.labels, label)
            classify_w_volumes(h, tw, tf, bf, lbl, volumes=vols)
            classify_end_faces(length, lbl, faces=_faces_of(vols))
            return [(3, t) for t in vols]

        return self._build_section(
            _build, label, translate, rotate, lc=lc,
            anchor=anchor, align=align, length=length,
        )

    # ------------------------------------------------------------------
    # Rectangular solid
    # ------------------------------------------------------------------

    def rect_solid(
        self,
        b: float,
        h: float,
        length: float,
        *,
        anchor="start",
        align="z",
        label: str = "rect",
        lc: float = 1e22,
        translate: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotate: tuple[float, ...] | None = None,
    ) -> "Instance":
        """Build a solid rectangular bar directly in the session.

        Parameters
        ----------
        lc : float
            Target element size for this section's BRep points.
            Default ``1e22`` imposes no constraint.
        """
        def _build():
            tag = self._parent.model.geometry.add_box(
                -b/2, -h/2, 0, b, h, length,
            )
            self._parent.labels.add(3, [tag], name=f"{label}.body")
            return [(3, tag)]

        return self._build_section(
            _build, label, translate, rotate, lc=lc,
            anchor=anchor, align=align, length=length,
        )

    # ------------------------------------------------------------------
    # Hollow rectangular (HSS)
    # ------------------------------------------------------------------

    def rect_hollow(
        self,
        b: float,
        h: float,
        t: float,
        length: float,
        *,
        anchor="start",
        align="z",
        label: str = "rect_hollow",
        lc: float = 1e22,
        translate: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotate: tuple[float, ...] | None = None,
    ) -> "Instance":
        """Build a hollow rectangular tube (HSS) directly in the session.

        Parameters
        ----------
        b : float
            Outer width (X-direction).
        h : float
            Outer height (Y-direction).
        t : float
            Wall thickness.
        length : float
            Extrusion length (Z-direction).
        lc : float
            Target element size. Default ``1e22`` imposes no constraint.
        """
        def _build():
            geo = self._parent.model.geometry
            outer = geo.add_box(-b/2, -h/2, 0, b, h, length)
            inner = geo.add_box(-b/2 + t, -h/2 + t, 0, b - 2*t, h - 2*t, length)
            vols = self._parent.model.boolean.cut((3, outer), [(3, inner)])
            lbl = _PrefixedLabels(self._parent.labels, label)
            lbl.add(3, vols, name="body")
            classify_end_faces(length, lbl, faces=_faces_of(vols))
            return [(3, t) for t in vols]

        return self._build_section(
            _build, label, translate, rotate, lc=lc,
            anchor=anchor, align=align, length=length,
        )

    # ------------------------------------------------------------------
    # Circular pipe (solid)
    # ------------------------------------------------------------------

    def pipe_solid(
        self,
        r: float,
        length: float,
        *,
        anchor="start",
        align="z",
        label: str = "pipe_solid",
        lc: float = 1e22,
        translate: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotate: tuple[float, ...] | None = None,
    ) -> "Instance":
        """Build a solid circular bar directly in the session.

        Parameters
        ----------
        r : float
            Radius.
        length : float
            Extrusion length (Z-direction).
        lc : float
            Target element size. Default ``1e22`` imposes no constraint.
        """
        def _build():
            tag = self._parent.model.geometry.add_cylinder(0, 0, 0, 0, 0, length, r)
            lbl = _PrefixedLabels(self._parent.labels, label)
            lbl.add(3, [tag], name="body")
            classify_end_faces(length, lbl, faces=_faces_of([tag]))
            return [(3, tag)]

        return self._build_section(
            _build, label, translate, rotate, lc=lc,
            anchor=anchor, align=align, length=length,
        )

    # ------------------------------------------------------------------
    # Hollow circular pipe
    # ------------------------------------------------------------------

    def pipe_hollow(
        self,
        r_outer: float,
        t: float,
        length: float,
        *,
        anchor="start",
        align="z",
        label: str = "pipe_hollow",
        lc: float = 1e22,
        translate: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotate: tuple[float, ...] | None = None,
    ) -> "Instance":
        """Build a hollow circular pipe directly in the session.

        Parameters
        ----------
        r_outer : float
            Outer radius.
        t : float
            Wall thickness.
        length : float
            Extrusion length (Z-direction).
        lc : float
            Target element size. Default ``1e22`` imposes no constraint.
        """
        def _build():
            geo = self._parent.model.geometry
            outer = geo.add_cylinder(0, 0, 0, 0, 0, length, r_outer)
            inner = geo.add_cylinder(0, 0, 0, 0, 0, length, r_outer - t)
            vols = self._parent.model.boolean.cut((3, outer), [(3, inner)])
            lbl = _PrefixedLabels(self._parent.labels, label)
            lbl.add(3, vols, name="body")
            classify_end_faces(length, lbl, faces=_faces_of(vols))
            return [(3, t) for t in vols]

        return self._build_section(
            _build, label, translate, rotate, lc=lc,
            anchor=anchor, align=align, length=length,
        )

    # ------------------------------------------------------------------
    # L-shape (angle)
    # ------------------------------------------------------------------

    def angle_solid(
        self,
        b: float,
        h: float,
        t: float,
        length: float,
        *,
        anchor="start",
        align="z",
        label: str = "angle_solid",
        lc: float = 1e22,
        translate: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotate: tuple[float, ...] | None = None,
    ) -> "Instance":
        """Build an L-shape (angle) directly in the session.

        Parameters
        ----------
        b : float
            Horizontal leg width (X-direction).
        h : float
            Vertical leg height (Y-direction).
        t : float
            Thickness of both legs.
        length : float
            Extrusion length (Z-direction).
        lc : float
            Target element size. Default ``1e22`` imposes no constraint.
        """
        def _build():
            geo = self._parent.model.geometry
            boo = self._parent.model.boolean

            h_leg = geo.add_rectangle(x=0, y=0, z=0, dx=b, dy=t)
            v_leg = geo.add_rectangle(x=0, y=0, z=0, dx=t, dy=h)
            profile = boo.fuse([(2, h_leg)], [(2, v_leg)], dim=2)
            vols = self._extrude_and_slice(
                profile, length, (('x', t), ('y', t)))
            faces = _faces_of(vols)

            lbl = _PrefixedLabels(self._parent.labels, label)
            h_tags, v_tags = [], []
            for tag in vols:
                com = gmsh.model.occ.getCenterOfMass(3, tag)
                if com[1] < t:
                    h_tags.append(tag)
                else:
                    v_tags.append(tag)
            if h_tags:
                lbl.add(3, h_tags, name="horizontal_leg")
            if v_tags:
                lbl.add(3, v_tags, name="vertical_leg")
            classify_end_faces(length, lbl, faces=faces)
            classify_angle_outer_faces(lbl, faces=faces)
            return [(3, t) for t in vols]

        return self._build_section(
            _build, label, translate, rotate, lc=lc,
            anchor=anchor, align=align, length=length,
        )

    # ------------------------------------------------------------------
    # C-shape (channel)
    # ------------------------------------------------------------------

    def channel_solid(
        self,
        bf: float,
        tf: float,
        h: float,
        tw: float,
        length: float,
        *,
        anchor="start",
        align="z",
        label: str = "channel_solid",
        lc: float = 1e22,
        translate: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotate: tuple[float, ...] | None = None,
    ) -> "Instance":
        """Build a C-shape (channel) directly in the session.

        Parameters
        ----------
        bf : float
            Flange width.
        tf : float
            Flange thickness.
        h : float
            Clear web height (between flanges).
        tw : float
            Web thickness.
        length : float
            Extrusion length (Z-direction).
        lc : float
            Target element size. Default ``1e22`` imposes no constraint.
        """
        def _build():
            geo = self._parent.model.geometry
            boo = self._parent.model.boolean

            total_h = h + 2 * tf
            outer = geo.add_rectangle(x=0, y=-total_h/2, z=0, dx=bf, dy=total_h)
            void  = geo.add_rectangle(x=tw, y=-h/2, z=0, dx=bf - tw, dy=h)
            profile = boo.cut((2, outer), [(2, void)], dim=2)
            vols = self._extrude_and_slice(
                profile, length, (('x', tw), ('y', h/2), ('y', -h/2)))
            faces = _faces_of(vols)

            lbl = _PrefixedLabels(self._parent.labels, label)
            classify_w_volumes(h, tw, tf, bf, lbl, volumes=vols)
            classify_end_faces(length, lbl, faces=faces)
            classify_w_outer_faces(h, tf, lbl, faces=faces)
            return [(3, t) for t in vols]

        return self._build_section(
            _build, label, translate, rotate, lc=lc,
            anchor=anchor, align=align, length=length,
        )

    # ------------------------------------------------------------------
    # T-shape (tee)
    # ------------------------------------------------------------------

    def tee_solid(
        self,
        bf: float,
        tf: float,
        h: float,
        tw: float,
        length: float,
        *,
        anchor="start",
        align="z",
        label: str = "tee_solid",
        lc: float = 1e22,
        translate: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotate: tuple[float, ...] | None = None,
    ) -> "Instance":
        """Build a T-shape (tee) directly in the session.

        Parameters
        ----------
        bf : float
            Flange width.
        tf : float
            Flange thickness.
        h : float
            Stem height.
        tw : float
            Stem thickness.
        length : float
            Extrusion length (Z-direction).
        lc : float
            Target element size. Default ``1e22`` imposes no constraint.
        """
        def _build():
            geo = self._parent.model.geometry
            boo = self._parent.model.boolean

            flange = geo.add_rectangle(x=-bf/2, y=0, z=0, dx=bf, dy=tf)
            stem   = geo.add_rectangle(x=-tw/2, y=-h, z=0, dx=tw, dy=h)
            profile = boo.fuse([(2, flange)], [(2, stem)], dim=2)
            vols = self._extrude_and_slice(
                profile, length, (('x', -tw/2), ('x', tw/2), ('y', 0)))
            faces = _faces_of(vols)

            lbl = _PrefixedLabels(self._parent.labels, label)
            flange_tags, stem_tags = [], []
            for tag in vols:
                com = gmsh.model.occ.getCenterOfMass(3, tag)
                if com[1] >= 0:
                    flange_tags.append(tag)
                else:
                    stem_tags.append(tag)
            if flange_tags:
                lbl.add(3, flange_tags, name="flange")
            if stem_tags:
                lbl.add(3, stem_tags, name="stem")
            classify_end_faces(length, lbl, faces=faces)
            classify_tee_outer_faces(h, tf, lbl, faces=faces)
            return [(3, t) for t in vols]

        return self._build_section(
            _build, label, translate, rotate, lc=lc,
            anchor=anchor, align=align, length=length,
        )

    # ------------------------------------------------------------------
    # Flat-face builders (ADR 0078 S5) — cross-section faces for the
    # section-properties analyzer.  Same shape parameters as the solid
    # recipes minus the extrusion arguments (length / anchor / align);
    # in-plane translate=(dx, dy) + scalar rotate in degrees; auto-PG
    # named after ``label`` on the built surface(s).
    # ------------------------------------------------------------------

    def _build_face(
        self,
        build_fn: Callable[[], list[int]],
        label: str,
        translate: tuple[float, float],
        rotate: float | None,
        lc: float,
    ) -> "Instance":
        """Shared flat-face wrapper: run ``build_fn``, which returns its
        surfaces, auto-PG them by ``label``, then delegate placement (in-plane
        translate/rotate about the world origin) to
        :meth:`_build_section`."""
        try:
            dx, dy = (float(v) for v in translate)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Flat-face builders take an in-plane translate=(dx, dy); "
                f"got {translate!r}."
            ) from exc

        def _build() -> "list[DimTag]":
            faces = build_fn()
            self._parent.physical.add(2, faces, name=label)
            return [(2, t) for t in faces]

        user_rotate = (
            None if rotate is None
            else (math.radians(float(rotate)), 0.0, 0.0, 1.0)
        )
        return self._build_section(
            _build, label, (dx, dy, 0.0), user_rotate, lc=lc,
        )

    def W_face(
        self,
        bf: float,
        tf: float,
        h: float,
        tw: float,
        *,
        label: str = "W_face",
        lc: float = 1e22,
        translate: tuple[float, float] = (0.0, 0.0),
        rotate: float | None = None,
    ) -> "Instance":
        """W-shape cross-section face (centred on the origin).

        Same profile as :meth:`W_solid` (``bf`` flange width, ``tf``
        flange thickness, ``h`` clear web height, ``tw`` web
        thickness) without the extrusion.  ``rotate`` is an in-plane
        angle in degrees about the world origin, applied before
        ``translate``.
        """
        def _profile():
            geo = self._parent.model.geometry
            boo = self._parent.model.boolean
            total_h = 2 * tf + h
            outer  = geo.add_rectangle(
                x=-bf/2, y=-total_h/2, z=0, dx=bf, dy=total_h,
            )
            void_l = geo.add_rectangle(
                x=-bf/2, y=-h/2, z=0, dx=bf/2 - tw/2, dy=h,
            )
            void_r = geo.add_rectangle(
                x=tw/2, y=-h/2, z=0, dx=bf/2 - tw/2, dy=h,
            )
            return boo.cut(
                (2, outer), [(2, void_l), (2, void_r)], dim=2)

        return self._build_face(_profile, label, translate, rotate, lc)

    def rect_face(
        self,
        b: float,
        h: float,
        *,
        label: str = "rect_face",
        lc: float = 1e22,
        translate: tuple[float, float] = (0.0, 0.0),
        rotate: float | None = None,
    ) -> "Instance":
        """Solid rectangular cross-section face (centred on the origin)."""
        def _profile():
            return [self._parent.model.geometry.add_rectangle(
                x=-b/2, y=-h/2, z=0, dx=b, dy=h,
            )]

        return self._build_face(_profile, label, translate, rotate, lc)

    def rect_hollow_face(
        self,
        b: float,
        h: float,
        t: float,
        *,
        label: str = "rect_hollow_face",
        lc: float = 1e22,
        translate: tuple[float, float] = (0.0, 0.0),
        rotate: float | None = None,
    ) -> "Instance":
        """Hollow rectangular (HSS) cross-section face: outer ``b × h``,
        wall thickness ``t``, centred on the origin."""
        def _profile():
            geo = self._parent.model.geometry
            outer = geo.add_rectangle(x=-b/2, y=-h/2, z=0, dx=b, dy=h)
            inner = geo.add_rectangle(
                x=-b/2 + t, y=-h/2 + t, z=0, dx=b - 2*t, dy=h - 2*t,
            )
            return self._parent.model.boolean.cut(
                (2, outer), [(2, inner)], dim=2)

        return self._build_face(_profile, label, translate, rotate, lc)

    def pipe_face(
        self,
        r: float,
        *,
        label: str = "pipe_face",
        lc: float = 1e22,
        translate: tuple[float, float] = (0.0, 0.0),
        rotate: float | None = None,
    ) -> "Instance":
        """Solid circular cross-section face of radius ``r`` at the
        origin."""
        def _profile():
            geo = self._parent.model.geometry
            c = geo.add_circle(0.0, 0.0, 0.0, r)
            loop = geo.add_curve_loop([c])
            return [geo.add_plane_surface([loop])]

        return self._build_face(_profile, label, translate, rotate, lc)

    def pipe_hollow_face(
        self,
        r: float,
        t: float,
        *,
        label: str = "pipe_hollow_face",
        lc: float = 1e22,
        translate: tuple[float, float] = (0.0, 0.0),
        rotate: float | None = None,
    ) -> "Instance":
        """Hollow circular (pipe) cross-section face: outer radius
        ``r``, wall thickness ``t``, centred on the origin."""
        def _profile():
            geo = self._parent.model.geometry
            outer = geo.add_curve_loop(
                [geo.add_circle(0.0, 0.0, 0.0, r)]
            )
            inner = geo.add_curve_loop(
                [geo.add_circle(0.0, 0.0, 0.0, r - t)]
            )
            return [geo.add_plane_surface([outer, inner])]

        return self._build_face(_profile, label, translate, rotate, lc)

    def angle_face(
        self,
        b: float,
        h: float,
        t: float,
        *,
        label: str = "angle_face",
        lc: float = 1e22,
        translate: tuple[float, float] = (0.0, 0.0),
        rotate: float | None = None,
    ) -> "Instance":
        """L-shape (angle) cross-section face — heel at the origin,
        horizontal leg ``b`` and vertical leg ``h`` of thickness ``t``
        (same profile as :meth:`angle_solid`)."""
        def _profile():
            geo = self._parent.model.geometry
            h_leg = geo.add_rectangle(x=0, y=0, z=0, dx=b, dy=t)
            v_leg = geo.add_rectangle(x=0, y=0, z=0, dx=t, dy=h)
            return self._parent.model.boolean.fuse(
                [(2, h_leg)], [(2, v_leg)], dim=2)

        return self._build_face(_profile, label, translate, rotate, lc)

    def channel_face(
        self,
        bf: float,
        tf: float,
        h: float,
        tw: float,
        *,
        label: str = "channel_face",
        lc: float = 1e22,
        translate: tuple[float, float] = (0.0, 0.0),
        rotate: float | None = None,
    ) -> "Instance":
        """C-shape (channel) cross-section face — web on the y-axis,
        opening toward +x (same profile as :meth:`channel_solid`)."""
        def _profile():
            geo = self._parent.model.geometry
            total_h = h + 2 * tf
            outer = geo.add_rectangle(
                x=0, y=-total_h/2, z=0, dx=bf, dy=total_h,
            )
            void = geo.add_rectangle(
                x=tw, y=-h/2, z=0, dx=bf - tw, dy=h,
            )
            return self._parent.model.boolean.cut(
                (2, outer), [(2, void)], dim=2)

        return self._build_face(_profile, label, translate, rotate, lc)

    def tee_face(
        self,
        bf: float,
        tf: float,
        h: float,
        tw: float,
        *,
        label: str = "tee_face",
        lc: float = 1e22,
        translate: tuple[float, float] = (0.0, 0.0),
        rotate: float | None = None,
    ) -> "Instance":
        """T-shape (tee) cross-section face — flange on top (y in
        ``[0, tf]``), stem hanging below (same profile as
        :meth:`tee_solid`)."""
        def _profile():
            geo = self._parent.model.geometry
            flange = geo.add_rectangle(x=-bf/2, y=0, z=0, dx=bf, dy=tf)
            stem   = geo.add_rectangle(x=-tw/2, y=-h, z=0, dx=tw, dy=h)
            return self._parent.model.boolean.fuse(
                [(2, flange)], [(2, stem)], dim=2)

        return self._build_face(_profile, label, translate, rotate, lc)

    def plot_faces(self, *, ax=None, annotate: bool = True):
        """Preview the session's flat-face geometry **before meshing**.

        Draws the boundary polylines of every dim-2 entity in the
        current (synchronized) model and, when ``annotate=True``, marks
        each face's centroid with the plain physical-group name
        covering it (the ``*_face`` builders' auto-PG) — falling back
        to the entity tag.  Matplotlib only; returns the ``Axes``.
        """
        from apeGmsh.core._compose_errors import raise_if_no_live_kernel
        raise_if_no_live_kernel(
            self._parent, "g.sections.plot_faces()",
            alternative=(
                "BRep geometry is not stored in model.h5, so there is "
                "nothing to preview — run this in the session that "
                "still owns the geometry, before saving"
            ),
        )
        import matplotlib.pyplot as plt
        import numpy as np

        if ax is None:
            _, ax = plt.subplots()

        # plain (non-label) PG name per dim-2 entity tag
        pg_of: dict[int, str] = {}
        for dim, pg_tag in gmsh.model.getPhysicalGroups(2):
            name = gmsh.model.getPhysicalName(dim, pg_tag)
            if name.startswith("_label:"):
                continue
            for t in gmsh.model.getEntitiesForPhysicalGroup(dim, pg_tag):
                pg_of[int(t)] = name

        for _, face in gmsh.model.getEntities(2):
            for cdim, ctag in gmsh.model.getBoundary(
                [(2, face)], oriented=False, recursive=False,
            ):
                if cdim != 1:
                    continue
                lo, hi = gmsh.model.getParametrizationBounds(1, abs(ctag))
                ts = np.linspace(float(lo[0]), float(hi[0]), 48)
                pts = np.array([
                    gmsh.model.getValue(1, abs(ctag), [t]) for t in ts
                ])
                ax.plot(pts[:, 0], pts[:, 1], "-", color="0.2",
                        linewidth=1.0)
            if annotate:
                com = gmsh.model.occ.getCenterOfMass(2, face)
                ax.annotate(
                    pg_of.get(int(face), f"face {face}"),
                    (com[0], com[1]),
                    ha="center", va="center", fontsize=8, color="tab:blue",
                )
        ax.set_aspect("equal")
        ax.set_title("section faces (geometry preview)")
        return ax

    # ------------------------------------------------------------------
    # W-shape shell (mid-surfaces)
    # ------------------------------------------------------------------

    def W_shell(
        self,
        bf: float,
        tf: float,
        h: float,
        tw: float,
        length: float,
        *,
        anchor="start",
        align="z",
        label: str = "W_shell",
        lc: float = 1e22,
        translate: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotate: tuple[float, ...] | None = None,
    ) -> "Instance":
        """Build a W-shape as 3 mid-surface shell rectangles.

        Parameters
        ----------
        lc : float
            Target element size for this section's BRep points.
            Default ``1e22`` imposes no constraint.
        """
        def _build():
            from apeGmsh.sections.shell import _build_rect_surface
            geo = self._parent.model.geometry
            y_top = h/2 + tf/2
            y_bot = -(h/2 + tf/2)

            top = _build_rect_surface(
                geo,
                -bf/2, y_top, 0,  bf/2, y_top, 0,
                bf/2, y_top, length,  -bf/2, y_top, length,
                label=f"{label}.top_flange",
            )
            bottom = _build_rect_surface(
                geo,
                -bf/2, y_bot, 0,  bf/2, y_bot, 0,
                bf/2, y_bot, length,  -bf/2, y_bot, length,
                label=f"{label}.bottom_flange",
            )
            web = _build_rect_surface(
                geo,
                0, -h/2, 0,  0, h/2, 0,
                0, h/2, length,  0, -h/2, length,
                label=f"{label}.web",
            )
            self._parent.model.sync()
            return [(2, top), (2, bottom), (2, web)]

        return self._build_section(
            _build, label, translate, rotate, lc=lc,
            anchor=anchor, align=align, length=length,
        )
