from __future__ import annotations
import math
from typing import TYPE_CHECKING, Literal

import gmsh
import numpy as np
from numpy import ndarray

from ._geometry_topology import (
    carried_along, follow, only_a_tool, others, own_entities, sweep_cut,
    sweep_dangling)
from ._helpers import DimTag, EntityRef, Tag
from .Labels import pg_preserved
from ._parts_fragmentation import parts_told

if TYPE_CHECKING:
    from .Model import Model


# Unit vectors for the three coordinate axes — used by
# :meth:`_Geometry.add_axis_cutting_plane`.  Module-level constants so
# they are not rebuilt on every call.  Callers that rotate the
# returned vector MUST ``.copy()`` first.
_AXIS_UNIT_VEC: dict[str, ndarray] = {
    'x': np.array([1.0, 0.0, 0.0]),
    'y': np.array([0.0, 1.0, 0.0]),
    'z': np.array([0.0, 0.0, 1.0]),
}

# Column index inside the (xmin, ymin, zmin, xmax, ymax, zmax) tuple
# returned by ``gmsh.model.getBoundingBox`` for each axis — used by
# :meth:`_Geometry._warn_if_coincident_face`.  Add 3 to get the high
# bound (zmax = idx 5 for axis='z').
_AXIS_IDX: dict[str, int] = {'x': 0, 'y': 1, 'z': 2}

# Accepted values for :meth:`_Geometry.slice`'s ``dim`` selector: a single
# entity dimension, or ``'all'`` to slice every maximal entity in the model.
SliceDim = Literal['all', 1, 2, 3]


def _open_path_ends(curves: list[Tag]) -> list[tuple[ndarray, ndarray]] | None:
    """The two free ends of a curve chain, as ``(xyz, tangent)``.

    ``None`` when the chain has no two free ends (a closed path).
    """
    ends: list[tuple[ndarray, ndarray]] = []
    length = 0.0
    for t in curves:
        tag = abs(int(t))
        length += float(gmsh.model.occ.getMass(1, tag))
        lo, hi = gmsh.model.getParametrizationBounds(1, tag)
        for u in (lo[0], hi[0]):
            ends.append((
                np.asarray(gmsh.model.getValue(1, tag, [u]), dtype=float),
                np.asarray(gmsh.model.getDerivative(1, tag, [u]), dtype=float),
            ))
    xyz = np.array([p for p, _ in ends])
    free = [
        e for e in ends
        if np.sum(np.linalg.norm(xyz - e[0], axis=1) <= 1e-6 * length) == 1
    ]
    return free if len(free) == 2 else None


def _facing(surface: Tag, direction: ndarray) -> float:
    """How squarely *direction* crosses *surface* (0 when it runs along it)."""
    lo, hi = gmsh.model.getParametrizationBounds(2, int(surface))
    normal = gmsh.model.getNormal(
        int(surface), [(a + b) / 2 for a, b in zip(lo, hi)])
    return abs(float(np.dot(normal, direction)))


class _Geometry:
    """Points, curves, surfaces, and solid primitive creation methods."""

    def __init__(self, model: "Model") -> None:
        self._model = model

    # ------------------------------------------------------------------
    # Shared input resolution
    # ------------------------------------------------------------------

    def _resolve_entity_tag(
        self,
        ref: EntityRef,
        *,
        dim: int,
        what: str,
        allow_sign: bool = False,
    ) -> int:
        """Resolve a single point/curve reference to a bare Gmsh tag.

        Lets every builder accept the same flexible reference shapes the
        rest of the library does — raw tag, label name, physical-group
        name, part label, or ``(dim, tag)`` — instead of integer tags
        only.

        * ``int`` — passed through **verbatim** (explicit user intent;
          negative tags preserved for orientation, never validated).
        * ``str`` — resolved via the standard contract
          (:func:`resolve_to_single_dimtag`): label (Tier 1) → physical
          group (Tier 2) → part (Tier 3), scoped to *dim*.  Must
          identify exactly one entity or it raises ``ValueError``.
        * ``(dim, tag)`` — tag extracted.

        When ``allow_sign`` is set (curve loops / wires), a leading
        ``'-'`` on a string label requests reversed orientation,
        mirroring the negative-integer-tag convention — e.g.
        ``'-col_right'`` resolves ``'col_right'`` then negates the tag.
        """
        sign = 1
        if allow_sign and isinstance(ref, str) and ref.startswith('-'):
            sign, ref = -1, ref[1:]
        if isinstance(ref, int) and not isinstance(ref, bool):
            return ref
        from ._helpers import resolve_to_single_dimtag
        _, tag = resolve_to_single_dimtag(
            ref,
            default_dim=dim,
            session=self._model._parent,
            what=what,
        )
        return sign * int(tag)

    # ------------------------------------------------------------------
    # Points  (dim = 0)
    # ------------------------------------------------------------------

    def add_point(
        self,
        x: float, y: float, z: float,
        *,
        mesh_size: float      = 0.0,
        lc       : float | None = None,
        label    : str | None = None,
        sync     : bool       = True,
    ) -> Tag:
        """
        Add a single point.

        Parameters
        ----------
        x, y, z   : coordinates
        mesh_size : target element size at this point (0 = use global size)
        lc        : alias for *mesh_size* (Gmsh characteristic length)

        Returns
        -------
        int tag of the new point.
        """
        if lc is not None:
            mesh_size = lc
        tag = gmsh.model.occ.addPoint(x, y, z, meshSize=mesh_size)
        if sync:
            gmsh.model.occ.synchronize()
        self._model._log(f"add_point({x}, {y}, {z}) -> tag {tag}")
        return self._model._register(0, tag, label, 'point')

    # ------------------------------------------------------------------
    # Curves  (dim = 1)
    # ------------------------------------------------------------------

    def add_line(
        self,
        start: EntityRef,
        end  : EntityRef,
        *,
        label: str | None = None,
        sync : bool       = True,
    ) -> Tag:
        """
        Add a straight line segment between two existing points.

        Parameters
        ----------
        start, end : point references — raw tag, label name, physical
            group, part label, or ``(dim, tag)``.  Each must resolve to
            exactly one point.
        """
        start = self._resolve_entity_tag(start, dim=0, what="point")
        end   = self._resolve_entity_tag(end,   dim=0, what="point")
        tag = gmsh.model.occ.addLine(start, end)
        if sync:
            gmsh.model.occ.synchronize()
        self._model._log(f"add_line({start} -> {end}) -> tag {tag}")
        return self._model._register(1, tag, label, 'line')

    def add_imperfect_line(
        self,
        start: EntityRef,
        end  : EntityRef,
        *,
        magnitude : float = 0.0,
        direction : tuple[float, float, float],
        shape     : Literal['kink', 'sine', 'multi_mode'] = 'kink',
        n_segments: int = 8,
        modes     : list[tuple[int, float]] | None = None,
        label     : str | None = None,
        sync      : bool = True,
    ) -> list[Tag]:
        """
        Add a line with a built-in geometric imperfection.

        Used for seeding initial out-of-straightness on columns, struts,
        or braces before running a corotational / nonlinear buckling
        analysis. The imperfection is baked into the **geometry** as a
        polyline through intermediate points — there is no solver-side
        perturbation. The resulting line segments are a drop-in
        replacement for a single :meth:`add_line` call and can be
        grouped into a single physical group via
        ``m.physical.add_curve(tags=[...])``.

        Parameters
        ----------
        start, end : point tags
            Endpoints of the imperfect line (straight-line length L).
        magnitude : float
            Peak perpendicular offset of the imperfection envelope.
            Typical engineering choices are ``L/500`` to ``L/1000``.
            Ignored when ``shape='multi_mode'`` — amplitudes come from
            the per-mode entries of ``modes``.
        direction : (dx, dy, dz)
            Direction hint for the offset. The vector is projected onto
            the plane perpendicular to the line axis and normalized.
            Only the perpendicular component matters; e.g. for a
            diagonal brace you can pass ``(0, 1, 0)`` to request an
            out-of-plane-Y offset and the method takes care of
            orthogonality. Raises ``ValueError`` if the vector is
            parallel to the line axis.
        shape : str
            * ``'kink'``   — single midspan intermediate point, two
              line segments. Produces a triangular bent; pedagogically
              clean but not physically smooth.
            * ``'sine'``   — half-sine envelope
              ``y(s) = magnitude · sin(π·s/L)`` discretized into
              ``n_segments`` pieces. Matches the first Euler buckling
              mode exactly; recommended for quantitative work.
            * ``'multi_mode'`` — superposition of multiple sinusoidal
              modes, ``y(s) = Σ_k  a_k · sin(k·π·s/L)`` where
              ``(k, a_k)`` pairs come from ``modes``. Used to seed
              more than one buckling mode at once.
        n_segments : int
            Number of line pieces the imperfect line is split into.
            Only meaningful for ``'sine'`` (default 8) and
            ``'multi_mode'`` (default 8). ``'kink'`` always uses
            exactly 2 segments regardless of this value.
        modes : list[(int, float)], optional
            Required when ``shape='multi_mode'``. Each entry is a
            ``(mode_number, amplitude)`` pair. The mode number ``k``
            must be a positive integer; the amplitude is absolute (not
            relative to ``magnitude``).
        label : str, optional
            Label applied to *all* resulting line segments. The
            intermediate interior points remain anonymous (no labels).
        sync : bool
            Whether to synchronise the OCC kernel after creation.

        Returns
        -------
        list[Tag]
            Line tags in geometric order from ``start`` to ``end``.
            Pass the list directly to ``m.physical.add_curve``.

        Examples
        --------
        Kinked brace with an L/1000 midspan offset in the global-Y
        direction::

            tags = m.model.geometry.add_imperfect_line(
                p_base, p_top,
                magnitude=L_brace/1000,
                direction=(0, 1, 0),
                shape='kink',
                label='brace',
            )

        Half-sine imperfection discretised into 16 segments::

            tags = m.model.geometry.add_imperfect_line(
                p1, p2,
                magnitude=L/500,
                direction=(1, 0, 0),
                shape='sine',
                n_segments=16,
                label='column',
            )

        First + third mode seeding::

            tags = m.model.geometry.add_imperfect_line(
                p1, p2,
                direction=(0, 0, 1),
                shape='multi_mode',
                modes=[(1, L/1000), (3, L/5000)],
                n_segments=24,
            )
        """
        # ── Resolve endpoint references to point tags ───────────
        start = self._resolve_entity_tag(start, dim=0, what="point")
        end   = self._resolve_entity_tag(end,   dim=0, what="point")

        # ── Resolve endpoint coordinates ────────────────────────
        p0 = np.asarray(
            gmsh.model.getValue(0, int(start), []), dtype=float)
        p1 = np.asarray(
            gmsh.model.getValue(0, int(end),   []), dtype=float)
        axis_vec = p1 - p0
        L = float(np.linalg.norm(axis_vec))
        if L <= 0.0:
            raise ValueError(
                f"add_imperfect_line: zero-length axis "
                f"({start} -> {end}); endpoints coincide.")
        axis_unit = axis_vec / L

        # ── Project direction perpendicular to axis ─────────────
        dir_arr = np.asarray(direction, dtype=float)
        if dir_arr.shape != (3,):
            raise ValueError(
                f"direction must be a length-3 vector, got shape "
                f"{dir_arr.shape}")
        perp = dir_arr - float(np.dot(dir_arr, axis_unit)) * axis_unit
        perp_mag = float(np.linalg.norm(perp))
        if perp_mag < 1e-12 * max(L, 1.0):
            raise ValueError(
                f"direction {tuple(direction)} is (nearly) parallel to "
                f"the line axis {tuple(axis_unit)}; pick a direction "
                f"with a perpendicular component.")
        perp_unit = perp / perp_mag

        # ── Build the (arc-length fraction, offset) pairs ───────
        if shape == 'kink':
            s_list     = [0.5]
            offset_list = [magnitude]
            n_interior = 1
        elif shape == 'sine':
            if n_segments < 2:
                raise ValueError(
                    f"n_segments must be >= 2 for shape='sine', "
                    f"got {n_segments}")
            s_list = [i / n_segments for i in range(1, n_segments)]
            offset_list = [
                magnitude * math.sin(math.pi * s) for s in s_list
            ]
            n_interior = n_segments - 1
        elif shape == 'multi_mode':
            if not modes:
                raise ValueError(
                    "shape='multi_mode' requires a non-empty 'modes' "
                    "list of (mode_number, amplitude) pairs.")
            if n_segments < 2:
                raise ValueError(
                    f"n_segments must be >= 2 for shape='multi_mode', "
                    f"got {n_segments}")
            s_list = [i / n_segments for i in range(1, n_segments)]
            offset_list = []
            for s in s_list:
                total = 0.0
                for k, a in modes:
                    if k <= 0 or int(k) != k:
                        raise ValueError(
                            f"mode number must be a positive integer, "
                            f"got {k}")
                    total += float(a) * math.sin(int(k) * math.pi * s)
                offset_list.append(total)
            n_interior = n_segments - 1
        else:
            raise ValueError(
                f"shape must be 'kink', 'sine', or 'multi_mode'; "
                f"got {shape!r}")

        # ── Create intermediate points + segment lines ──────────
        line_tags: list[Tag] = []
        prev = int(start)
        for s, off in zip(s_list, offset_list):
            pos = p0 + s * (p1 - p0) + off * perp_unit
            pt = gmsh.model.occ.addPoint(
                float(pos[0]), float(pos[1]), float(pos[2]))
            ln = gmsh.model.occ.addLine(prev, pt)
            line_tags.append(ln)
            prev = pt

        # Final segment from last interior point to the end.
        ln = gmsh.model.occ.addLine(prev, int(end))
        line_tags.append(ln)

        if sync:
            gmsh.model.occ.synchronize()

        # Register metadata for every segment (kind='imperfect_line').
        # Labels are skipped here: if we passed ``label`` to ``_register``
        # it would call ``labels.add`` once per segment and emit a
        # "duplicate label" warning on every call after the first. We
        # batch them in a single ``labels.add`` below so the label PG
        # contains all segments from the start.
        for ln in line_tags:
            self._model._register(1, ln, None, 'imperfect_line')

        # Batch-label all segments under one name (if requested).
        if label and getattr(self._model._parent, '_auto_pg_from_label', False):
            labels_comp = getattr(self._model._parent, 'labels', None)
            if labels_comp is not None:
                try:
                    labels_comp.add(1, list(line_tags), name=label)
                except Exception as exc:
                    import warnings as _warn
                    _warn.warn(
                        f"Label {label!r} (dim=1, tags={line_tags}) could "
                        f"not be created: {exc}",
                        stacklevel=2,
                    )

        self._model._log(
            f"add_imperfect_line({start} -> {end}, shape={shape!r}, "
            f"n_interior={n_interior}, magnitude={magnitude}) "
            f"-> {len(line_tags)} segment(s) {line_tags}")
        return list(line_tags)

    def replace_line(
        self,
        line_tag  : Tag,
        *,
        magnitude : float = 0.0,
        direction : tuple[float, float, float],
        shape     : Literal['kink', 'sine', 'multi_mode'] = 'kink',
        n_segments: int = 8,
        modes     : list[tuple[int, float]] | None = None,
        sync      : bool = True,
    ) -> list[Tag]:
        """
        Retrofit an existing straight line with a geometric imperfection.

        Use this when you built the frame with plain :meth:`add_line`
        calls and then want to introduce an imperfection on a specific
        member without rebuilding the whole geometry. The method:

        1. Validates that ``line_tag`` points to a straight line
           (``kind='line'`` in the model metadata; arcs, splines, and
           already-imperfect lines are rejected).
        2. Looks up the two endpoint points from the line's boundary.
        3. Records every physical group (user-facing PGs **and** label
           PGs of the form ``_label:…``) that contains the line.
        4. Deletes the old curve — endpoints are preserved because
           other geometry likely references them.
        5. Calls :meth:`add_imperfect_line` between the same endpoints
           to build the new polyline.
        6. Re-wires every recorded physical group: the old line tag is
           swapped out and the new segment tags are spliced in, so any
           PG that used to reference the straight line now references
           the full imperfect polyline.

        Parameters
        ----------
        line_tag : int
            Tag of the existing straight line to replace.
        magnitude, direction, shape, n_segments, modes :
            Same semantics as :meth:`add_imperfect_line`.
        sync : bool
            Whether to synchronise the OCC kernel at the end.

        Returns
        -------
        list[Tag]
            New line tags in geometric order. Same layout as
            :meth:`add_imperfect_line` would return.
        """
        line_tag = int(line_tag)

        # 1. Reject anything that isn't a plain straight line.
        meta = self._model._metadata.get((1, line_tag), {})
        kind = meta.get('kind')
        if kind != 'line':
            raise ValueError(
                f"replace_line only works on straight lines created via "
                f"add_line (kind='line'), got kind={kind!r} for tag "
                f"{line_tag}. Rebuild the geometry explicitly if you "
                f"need to replace an arc, spline, or already-imperfect "
                f"line.")

        # 2. Recover endpoints via the curve's boundary.
        try:
            bnd = gmsh.model.getBoundary(
                [(1, line_tag)], oriented=False)
        except Exception as exc:
            raise ValueError(
                f"Line {line_tag} does not exist in the OCC kernel: "
                f"{exc}") from exc
        point_tags = [int(t) for (d, t) in bnd if d == 0]
        if len(point_tags) != 2:
            raise ValueError(
                f"Line {line_tag} has {len(point_tags)} boundary "
                f"point(s); expected exactly 2.")
        start_tag, end_tag = point_tags

        # 3. Record every dim-1 PG that contains this line. Capture
        # both the PG tag (for removal) and its name + entity list
        # (for re-creation) in a single scan so we don't walk the PG
        # table twice.
        old_pgs: list[tuple[int, str, list[int]]] = []
        for (pg_dim, pg_tag) in gmsh.model.getPhysicalGroups(dim=1):
            ents = [
                int(e) for e in
                gmsh.model.getEntitiesForPhysicalGroup(pg_dim, pg_tag)
            ]
            if line_tag not in ents:
                continue
            try:
                name = gmsh.model.getPhysicalName(pg_dim, pg_tag)
            except Exception:
                name = ''
            other = [e for e in ents if e != line_tag]
            old_pgs.append((int(pg_tag), name, other))

        # 4. Delete the old physical groups FIRST, then the line.
        # Removing the PGs first prevents Gmsh's internal synchronise
        # from seeing a dangling entity reference when the line is
        # deleted — otherwise it fires "Unknown entity ... in physical
        # group" warnings.
        if old_pgs:
            gmsh.model.removePhysicalGroups(
                [(1, pg_tag) for (pg_tag, _n, _o) in old_pgs])

        with parts_told(self._model._parent, [(1, line_tag)],
                        "g.model.geometry.replace_line()") as told:
            # Delete the line itself (recursive=False keeps the endpoints).
            gmsh.model.occ.remove([(1, line_tag)], recursive=False)
            gmsh.model.occ.synchronize()

            # Drop the old line from model metadata.
            self._model._metadata.pop((1, line_tag), None)

            # 5. Build the new polyline. Pass ``label=None`` so no label
            # PGs are auto-created — we re-create the captured PGs
            # (including the ``_label:…`` one if present) below in a
            # single pass. ``sync=True`` is important: the new line tags
            # must be committed into Gmsh's model state before we add
            # physical groups referencing them, otherwise Gmsh accepts
            # the PG at the model level but warns about "Unknown entity"
            # on the next OCC synchronise.
            new_tags = self.add_imperfect_line(
                start_tag, end_tag,
                magnitude=magnitude,
                direction=direction,
                shape=shape,
                n_segments=n_segments,
                modes=modes,
                label=None,
                sync=True,
            )
            told.result_map = [[(1, int(t)) for t in new_tags]]

        # 6. Re-create every captured PG with (other_ents ∪ new_tags)
        # and the original name. We pass ``name=`` to ``addPhysicalGroup``
        # in one atomic call (rather than ``addPhysicalGroup`` + a
        # separate ``setPhysicalName``) to avoid a brief inconsistent-
        # -state window that some Gmsh builds complain about after a
        # recent ``removePhysicalGroups``.
        new_tag_set = set(int(t) for t in new_tags)
        for (_old_pg_tag, name, other_ents) in old_pgs:
            merged = sorted(set(other_ents) | new_tag_set)
            try:
                gmsh.model.addPhysicalGroup(
                    1, merged, tag=-1, name=name or "")
            except Exception as exc:
                import warnings as _warn
                _warn.warn(
                    f"replace_line: could not re-create PG "
                    f"{name!r}: {exc}",
                    stacklevel=2,
                )

        if sync:
            gmsh.model.occ.synchronize()

        self._model._log(
            f"replace_line({line_tag}, shape={shape!r}, "
            f"magnitude={magnitude}) -> {len(new_tags)} segment(s) "
            f"{new_tags}, re-wired {len(old_pgs)} PG(s)")
        return list(new_tags)

    def sweep(
        self,
        profile_face  : Tag,
        path_curves   : list[Tag],
        *,
        label         : str | None = None,
        cleanup       : bool       = True,
        sync          : bool       = True,
    ) -> dict:
        """
        Sweep a planar profile face along a chain of curves (a polyline
        path) to produce a 3-D solid volume.

        Wraps ``gmsh.model.occ.addWire`` + ``gmsh.model.occ.addPipe``
        and — optionally — cleans up the intermediate geometry that
        would otherwise cause trouble downstream:

        * **The profile face** that was used as the input to the pipe.
          It persists as an orphan at the first station of the sweep,
          which means when you try to identify the start cap by bbox
          you pick up two coincident surfaces and their mesh nodes
          double up.
        * **The path curves** themselves. These live along the
          centroid line of the swept solid — i.e. **inside** the
          volume — and Gmsh happily meshes them into ``line2``
          elements whose nodes sit interior to the tet mesh and are
          *not* shared with any tet4 element. Those become floating
          null-space DOFs if you emit them to OpenSees.

        With ``cleanup=True`` (the default) both are removed after the
        pipe has produced the volume, so the only surfaces left in the
        model are the ones that actually bound the solid (the two end
        caps + the ``n_path_segments * n_profile_edges`` ruled side
        surfaces).

        Parameters
        ----------
        profile_face : int
            Tag of a planar surface that serves as the cross-section.
            Most commonly built with ``addCurveLoop`` + ``addPlaneSurface``
            on a closed polyline of vertices. Must be perpendicular —
            at least roughly — to the start of the path; Gmsh orients
            the local frame automatically using the Frenet trihedron.
        path_curves : list[int]
            Ordered list of curve tags that form the path the profile
            is swept along. Typically the return value of
            :meth:`add_imperfect_line` or :meth:`replace_line`.
        label : str, optional
            If given, the resulting volume is labelled. End caps and
            side surfaces remain unlabelled — run the usual
            ``select_surfaces(in_box=…)`` + ``to_physical`` pass to
            group them explicitly.
        cleanup : bool
            Remove the original profile face and path curves after
            the pipe is built. Defaults to True. Set to False if you
            want to preserve the profile/path for downstream use
            (e.g. another sweep on a branched path).
        sync : bool
            Whether to synchronise the OCC kernel at the end.

        Returns
        -------
        dict
            ``{'volume': tag, 'start_cap': tag, 'end_cap': tag}``.
            ``start_cap`` is the section where the profile sits and
            ``end_cap`` the section at the other end of the path. A
            surface is a cap only if its area and centroid match the
            profile carried to that end; an entry with no match is
            ``None``. A closed path has no caps, so both are ``None``.

        Examples
        --------
        Swept solid I-beam with a half-sine imperfection in the
        weak-axis direction::

            # 1. Imperfect path
            p0 = g.model.geometry.add_point(0, 0, 0, lc=200)
            p1 = g.model.geometry.add_point(L, 0, 0, lc=200)
            path = g.model.geometry.replace_line(
                g.model.geometry.add_line(p0, p1),
                magnitude=L/1000, direction=(0, 1, 0),
                shape='sine', n_segments=16,
            )

            # 2. Rectangular profile at x = 0
            corners = [
                (0, -t/2, -h/2), (0, +t/2, -h/2),
                (0, +t/2, +h/2), (0, -t/2, +h/2),
            ]
            pts = [gmsh.model.occ.addPoint(*c) for c in corners]
            lns = [gmsh.model.occ.addLine(pts[i], pts[(i+1) % 4])
                   for i in range(4)]
            loop = gmsh.model.occ.addCurveLoop(lns)
            profile = gmsh.model.occ.addPlaneSurface([loop])
            gmsh.model.occ.synchronize()

            # 3. Sweep
            swept = g.model.geometry.sweep(profile, path, label='beam')
            # swept['volume']    — the solid tag
            # swept['start_cap'] — surface tag at path start
            # swept['end_cap']   — surface tag at path end
        """
        # Snapshot the set of existing volumes + surfaces so we can
        # identify the ones the pipe creates. Synchronise first: the
        # path is read below, and it may have been built with sync=False.
        gmsh.model.occ.synchronize()
        before_vols  = set(int(t) for (_d, t) in gmsh.model.getEntities(3))
        before_surfs = set(int(t) for (_d, t) in gmsh.model.getEntities(2))

        # Read the section and the path now: cleanup removes both.
        prof_com = np.asarray(
            gmsh.model.occ.getCenterOfMass(2, int(profile_face)),
            dtype=float)
        prof_area = float(gmsh.model.occ.getMass(2, int(profile_face)))
        ends = _open_path_ends(path_curves)

        # Build the wire + pipe.
        wire = gmsh.model.occ.addWire(
            [int(t) for t in path_curves], checkClosed=False)
        gmsh.model.occ.addPipe(
            [(2, int(profile_face))], wire)
        gmsh.model.occ.synchronize()

        # Cleanup — remove the original profile face (recursive, so
        # its boundary lines/points go too) and the path curves that
        # live along the volume centroid.
        if cleanup:
            profile = [(2, int(profile_face))]
            path = [(1, int(t)) for t in path_curves]
            with parts_told(self._model._parent, profile + path,
                            "g.model.geometry.sweep()", "remove"):
                try:
                    gmsh.model.occ.remove(profile, recursive=True)
                except Exception:
                    pass
                try:
                    gmsh.model.occ.remove(path, recursive=False)
                except Exception:
                    pass
                gmsh.model.occ.synchronize()

        # Find the new volume and end caps.
        after_vols = [
            int(t) for (_d, t) in gmsh.model.getEntities(3)
            if int(t) not in before_vols
        ]
        volume_tag = after_vols[0] if after_vols else None

        # The pipe carries the profile rigidly along the path, so an end
        # cap has the profile's area. The start cap is the profile in
        # place; the end cap's centroid is as far from the path end as
        # the profile's centroid is from the path start. A closed path
        # has no caps.
        start_cap = None
        end_cap   = None
        if volume_tag is not None and ends is not None:
            size = math.sqrt(prof_area)
            sections = [
                (int(t), np.asarray(
                    gmsh.model.occ.getCenterOfMass(2, int(t)), dtype=float))
                for (_d, t) in gmsh.model.getEntities(2)
                if int(t) not in before_surfs
                and abs(gmsh.model.occ.getMass(2, int(t)) - prof_area)
                <= 1e-4 * prof_area
            ]
            near, far = sorted(
                ends, key=lambda e: float(np.linalg.norm(e[0] - prof_com)))
            offset = float(np.linalg.norm(near[0] - prof_com))

            starts = [
                t for t, com in sections
                if np.linalg.norm(com - prof_com) <= 1e-4 * size]
            if starts:
                start_cap = starts[0]
            stops = [
                t for t, com in sections
                if t != start_cap
                and abs(np.linalg.norm(com - far[0]) - offset)
                <= 1e-4 * size]
            if stops:
                # On a short sweep from a profile corner a side face can
                # match too; the path runs along it, not through it.
                end_cap = max(stops, key=lambda t: _facing(t, far[1]))

        if volume_tag is not None and label:
            self._model._register(3, volume_tag, label, 'swept_solid')

        if sync:
            gmsh.model.occ.synchronize()

        self._model._log(
            f"sweep(profile={profile_face}, n_path={len(path_curves)}) "
            f"-> volume={volume_tag}, start_cap={start_cap}, "
            f"end_cap={end_cap}")

        return {
            'volume':    volume_tag,
            'start_cap': start_cap,
            'end_cap':   end_cap,
        }

    def add_arc(
        self,
        start : EntityRef,
        center: EntityRef,
        end   : EntityRef,
        *,
        through_point: bool       = False,
        label        : str | None = None,
        sync         : bool       = True,
    ) -> Tag:
        """
        Add a circular arc defined by three existing points.

        Parameters
        ----------
        start  : point reference — start of the arc
        center : point reference — interpretation depends on
            ``through_point``:

            * ``through_point=False`` (default) — the **centre of the
              circle** (not on the arc).  All three points must be
              equidistant from this centre.
            * ``through_point=True`` — a point the arc **passes
              through** (e.g. the apex of an arch).  The circle is
              fitted through ``start``, this point, and ``end``.

        end    : point reference — end of the arc
        through_point : bool
            Switches the meaning of ``center`` as above.  Use
            ``True`` for the common "arc through 3 points" case —
            ``add_arc(left, apex, right, through_point=True)`` — where
            you know a point on the arc but not the circle centre.

        Each point accepts a raw tag, label name, physical group, part
        label, or ``(dim, tag)`` and must resolve to exactly one point.

        Note
        ----
        With ``through_point=False`` the arc is the *shorter* of the
        two possible arcs unless you reverse the start/end order.

        See Also
        --------
        :meth:`apeGmsh.core._model_queries._Queries.make_conformal` — when
        an arc joins straight lines to form a closed wire, OCC may create
        duplicate endpoint vertices at the arc-line junctions instead of
        welding to the existing point tags. The wire then meshes as
        disjoint pieces with no moment continuity at the corners. Call
        ``g.model.queries.make_conformal(dims=[1])`` after assembling the
        wire to weld the topology.
        """
        start  = self._resolve_entity_tag(start,  dim=0, what="point")
        center = self._resolve_entity_tag(center, dim=0, what="point")
        end    = self._resolve_entity_tag(end,    dim=0, what="point")
        tag = gmsh.model.occ.addCircleArc(
            start, center, end, center=not through_point)
        if sync:
            gmsh.model.occ.synchronize()
        mid_role = "through" if through_point else "centre"
        self._model._log(
            f"add_arc(start={start}, {mid_role}={center}, "
            f"end={end}) -> tag {tag}")
        return self._model._register(1, tag, label, 'arc')

    def add_arch(
        self,
        start: EntityRef,
        apex : EntityRef,
        end  : EntityRef,
        *,
        label: str | None = None,
        sync : bool       = True,
    ) -> list[Tag]:
        """
        Add a circular arch through three points as **two** arcs that
        share the apex as a topological vertex.

        Unlike :meth:`add_arc` with ``through_point=True`` — which fits
        a *single* circular arc through ``start``/``apex``/``end`` and
        leaves the apex as a floating construction point that the mesher
        discards (so a physical group placed on the apex resolves to a
        node that never makes it into the mesh) — ``add_arch`` builds the
        arch as two arcs ``start -> apex`` and ``apex -> end`` of the
        *same* circle.  The apex is then a real vertex, guaranteeing a
        conforming mesh node exactly at the crown — the node you want for
        a crown load, a monitoring point, or a midspan physical group.

        Both halves lie on one circle, so they are tangent-continuous at
        the apex (no geometric kink).  The circle centre is computed from
        the three points, used to construct the arcs, then removed so it
        leaves no stray node at the centre of curvature.

        Parameters
        ----------
        start, apex, end : point references — raw tag, label name,
            physical group, part label, or ``(dim, tag)``.  Each must
            resolve to exactly one point.  ``apex`` is a point **on** the
            arch (the crown), not the circle centre.
        label : str, optional
            Label applied to **both** arc halves, so
            ``g.labels.entities(label)`` (and any physical group promoted
            from it) covers the whole arch.
        sync : bool
            Whether to synchronise the OCC kernel after creation.

        Returns
        -------
        list[Tag]
            ``[arc_start_apex, arc_apex_end]`` in geometric order.  Pass
            the list directly to ``g.physical.add_curve``.

        Raises
        ------
        ValueError
            If the three points are collinear or coincident (no circle
            is defined).

        Note
        ----
        Like :meth:`add_arc`, when the arch joins straight lines to form
        a closed wire, OCC may create duplicate endpoint vertices at the
        arc-line junctions.  Call
        ``g.model.queries.make_conformal(dims=[1])`` after assembling the
        wire to weld the topology.

        See Also
        --------
        :meth:`add_arc` — single-curve circular arc (apex *not* preserved
        as a vertex).
        """
        start_t = self._resolve_entity_tag(start, dim=0, what="point")
        apex_t  = self._resolve_entity_tag(apex,  dim=0, what="point")
        end_t   = self._resolve_entity_tag(end,   dim=0, what="point")

        a = np.asarray(gmsh.model.getValue(0, int(start_t), []), dtype=float)
        b = np.asarray(gmsh.model.getValue(0, int(apex_t),  []), dtype=float)
        c = np.asarray(gmsh.model.getValue(0, int(end_t),   []), dtype=float)

        # Circumcentre of the three points (centre of the unique circle
        # through start/apex/end).
        ab  = b - a
        ac  = c - a
        ab2 = float(np.dot(ab, ab))
        ac2 = float(np.dot(ac, ac))
        n   = np.cross(ab, ac)
        n2  = float(np.dot(n, n))
        if ab2 <= 0.0 or ac2 <= 0.0 or n2 <= 1e-18 * ab2 * ac2:
            raise ValueError(
                f"add_arch: points {tuple(a)}, {tuple(b)}, {tuple(c)} are "
                f"collinear or coincident — no circular arch is defined. "
                f"Use add_line / add_polyline for a straight member.")
        to_centre = (
            np.cross(n, ab) * ac2 + np.cross(ac, n) * ab2
        ) / (2.0 * n2)
        centre = a + to_centre

        centre_t = gmsh.model.occ.addPoint(
            float(centre[0]), float(centre[1]), float(centre[2]))
        arc1 = gmsh.model.occ.addCircleArc(
            int(start_t), centre_t, int(apex_t), center=True)
        arc2 = gmsh.model.occ.addCircleArc(
            int(apex_t), centre_t, int(end_t), center=True)
        # The centre is a pure construction point — drop it so it does
        # not become a stray mesh node at the centre of curvature.
        gmsh.model.occ.remove([(0, centre_t)], recursive=False)
        if sync:
            gmsh.model.occ.synchronize()

        self._model._log(
            f"add_arch(start={start_t}, apex={apex_t}, end={end_t}) "
            f"-> arcs {arc1}, {arc2} (apex kept as vertex)")

        arc_tags: list[Tag] = [arc1, arc2]
        # Register both halves with no label, then batch-label under one
        # name (mirrors add_imperfect_line) so the label PG holds both
        # arcs from the start and we avoid a duplicate-label warning.
        for t in arc_tags:
            self._model._register(1, t, None, 'arc')
        if label and getattr(self._model._parent, '_auto_pg_from_label', False):
            labels_comp = getattr(self._model._parent, 'labels', None)
            if labels_comp is not None:
                try:
                    labels_comp.add(1, list(arc_tags), name=label)
                except Exception as exc:
                    import warnings as _warn
                    _warn.warn(
                        f"Label {label!r} (dim=1, tags={arc_tags}) could "
                        f"not be created: {exc}",
                        stacklevel=2,
                    )
        return arc_tags

    def add_circle(
        self,
        cx: float, cy: float, cz: float,
        radius: float,
        *,
        angle1: float     = 0.0,
        angle2: float     = 2 * math.pi,
        label : str | None = None,
        sync  : bool       = True,
    ) -> Tag:
        """
        Add a full circle (or arc sector) as a single curve entity.

        Unlike ``add_arc``, this does **not** require pre-existing point
        tags — it creates the circle directly from centre + radius.

        Parameters
        ----------
        cx, cy, cz : centre
        radius     : radius
        angle1     : start angle in radians (default 0)
        angle2     : end angle in radians   (default 2π = full circle)

        Note
        ----
        Partial arcs (``angle2 - angle1 < 2π``) joined to other curves
        in a closed wire are a classic source of disjoint topology — OCC
        does not weld arc endpoints to existing point tags. After
        assembling such a wire call
        :meth:`apeGmsh.core._model_queries._Queries.make_conformal`
        (``g.model.queries.make_conformal(dims=[1])``) to fragment-weld
        the arc-line junctions.
        """
        tag = gmsh.model.occ.addCircle(cx, cy, cz, radius,
                                        angle1=angle1, angle2=angle2)
        if sync:
            gmsh.model.occ.synchronize()
        self._model._log(
            f"add_circle(centre=({cx},{cy},{cz}), r={radius}, "
            f"[{math.degrees(angle1):.1f}°->{math.degrees(angle2):.1f}°]) -> tag {tag}"
        )
        return self._model._register(1, tag, label, 'circle')

    def add_ellipse(
        self,
        cx: float, cy: float, cz: float,
        r_major: float, r_minor: float,
        *,
        angle1: float      = 0.0,
        angle2: float      = 2 * math.pi,
        label : str | None = None,
        sync  : bool       = True,
    ) -> Tag:
        """
        Add a full ellipse (or elliptic arc) as a single curve entity.

        Parameters
        ----------
        cx, cy, cz : centre
        r_major    : semi-major axis (along X before any rotation)
        r_minor    : semi-minor axis
        angle1     : start angle in radians
        angle2     : end angle in radians

        Note
        ----
        Partial ellipses (``angle2 - angle1 < 2π``) joined to other curves
        in a closed wire are a classic source of disjoint topology — OCC
        does not weld ellipse endpoints to existing point tags. After
        assembling such a wire call
        :meth:`apeGmsh.core._model_queries._Queries.make_conformal`
        (``g.model.queries.make_conformal(dims=[1])``) to fragment-weld
        the arc-line junctions, or use
        :meth:`apeGmsh.mesh.FEMData.InspectComposite.find_coincident_node_pairs`
        on the resulting FEM to surface unbridged coincident nodes.
        """
        tag = gmsh.model.occ.addEllipse(cx, cy, cz, r_major, r_minor,
                                         angle1=angle1, angle2=angle2)
        if sync:
            gmsh.model.occ.synchronize()
        self._model._log(
            f"add_ellipse(centre=({cx},{cy},{cz}), a={r_major}, b={r_minor}) -> tag {tag}"
        )
        return self._model._register(1, tag, label, 'ellipse')

    def add_spline(
        self,
        point_tags: list[EntityRef],
        *,
        label: str | None = None,
        sync : bool       = True,
    ) -> Tag:
        """
        Add a C2-continuous spline curve **through** the given points
        (interpolating spline).

        Parameters
        ----------
        point_tags : ordered list of point references the spline passes
                     through (raw tag, label, PG, part, or ``(dim, tag)``;
                     each must resolve to one point).  Minimum 2 points;
                     for a closed spline repeat the first reference at the
                     end.

        Example
        -------
        ::

            p1 = g.model.geometry.add_point(0, 0, 0)
            p2 = g.model.geometry.add_point(1, 1, 0)
            p3 = g.model.geometry.add_point(2, 0, 0)
            s  = g.model.geometry.add_spline([p1, p2, p3])
        """
        if len(point_tags) < 2:
            raise ValueError("add_spline requires at least 2 point tags.")
        point_tags = [
            self._resolve_entity_tag(p, dim=0, what="point")
            for p in point_tags
        ]
        tag = gmsh.model.occ.addSpline(point_tags)
        if sync:
            gmsh.model.occ.synchronize()
        self._model._log(f"add_spline({point_tags}) -> tag {tag}")
        return self._model._register(1, tag, label, 'spline')

    def add_bspline(
        self,
        point_tags   : list[EntityRef],
        *,
        degree        : int         = 3,
        weights       : list[float] | None = None,
        knots         : list[float] | None = None,
        multiplicities: list[int]   | None = None,
        label         : str | None  = None,
        sync          : bool        = True,
    ) -> Tag:
        """
        Add a B-spline curve with explicit control points.

        Control points are **not** interpolated (the curve is attracted to
        them, not forced through them), which is different from
        ``add_spline``.

        Parameters
        ----------
        point_tags     : control-point tags
        degree         : polynomial degree (default 3 = cubic)
        weights        : optional rational weights (len = len(point_tags))
        knots          : optional knot vector
        multiplicities : optional knot multiplicities
        """
        if len(point_tags) < 2:
            raise ValueError("add_bspline requires at least 2 point tags.")
        point_tags = [
            self._resolve_entity_tag(p, dim=0, what="point")
            for p in point_tags
        ]
        tag = gmsh.model.occ.addBSpline(
            point_tags,
            degree=degree,
            weights=weights        or [],
            knots=knots            or [],
            multiplicities=multiplicities or [],
        )
        if sync:
            gmsh.model.occ.synchronize()
        self._model._log(f"add_bspline(ctrl_pts={point_tags}, degree={degree}) -> tag {tag}")
        return self._model._register(1, tag, label, 'bspline')

    def add_bezier(
        self,
        point_tags: list[EntityRef],
        *,
        label: str | None = None,
        sync : bool       = True,
    ) -> Tag:
        """
        Add a Bézier curve.

        Parameters
        ----------
        point_tags : control-point tags.  The curve starts at the first
                     point and ends at the last; intermediate points are
                     control handles (not interpolated).
        """
        if len(point_tags) < 2:
            raise ValueError("add_bezier requires at least 2 point tags.")
        point_tags = [
            self._resolve_entity_tag(p, dim=0, what="point")
            for p in point_tags
        ]
        tag = gmsh.model.occ.addBezier(point_tags)
        if sync:
            gmsh.model.occ.synchronize()
        self._model._log(f"add_bezier({point_tags}) -> tag {tag}")
        return self._model._register(1, tag, label, 'bezier')

    # ------------------------------------------------------------------
    # Polyline  (dim = 1)
    # ------------------------------------------------------------------

    def add_polyline(
        self,
        points,
        *,
        closed : bool = False,
        fillet : dict[int, float] | None = None,
        chamfer: dict[int, float] | None = None,
        label  : str | None = None,
        sync   : bool = True,
    ) -> list[Tag]:
        """
        Add a polyline through 3-D control points, optionally closed,
        with per-vertex fillet or chamfer.

        This is the missing builder named by :meth:`add_arch`'s error
        text (ADR 0097).  Returns **persistent curve tags** — lines plus
        any inserted fillet arcs / chamfer segments — suitable as a
        sweep path (:meth:`add_wire` + :meth:`sweep`) or a closed
        profile (:meth:`add_curve_loop` + :meth:`add_plane_surface`).
        The OCC wire itself stays a transient construction object and
        is *not* returned or labelled.

        Parameters
        ----------
        points : sequence of (x, y, z)
            Control vertices in order.  A repeated closing vertex on a
            closed polyline is dropped.
        closed : bool
            If True, connect the last vertex back to the first.
        fillet : dict[int, float], optional
            Vertex index → fillet radius.  Trims both adjacent legs and
            inserts a circular arc.  Open-polyline endpoints cannot be
            filleted.  The same vertex cannot also appear in *chamfer*.
        chamfer : dict[int, float], optional
            Vertex index → setback distance.  Trims both adjacent legs
            and inserts a straight chamfer.  Same endpoint / collision
            rules as *fillet*.
        label : str, optional
            Label applied to **all** resulting curves as a group, so
            ``g.labels.entities(label)`` covers the whole polyline.
        sync : bool
            Synchronise the OCC kernel after creation (default True).

        Returns
        -------
        list[Tag]
            Ordered curve tags (lines and arcs) along the polyline.

        Raises
        ------
        ValueError
            Degenerate input, fillet+chamfer on the same vertex, setback
            larger than an adjacent segment, or a collinear / U-turn
            corner asked to take a fillet.

        Notes
        -----
        Interior vertices of an *open* polyline whose turning angle
        exceeds 30° with no fillet or chamfer emit
        :class:`WarnGeomSharpPolylineCorner` — OCC ``addPipe`` kinks at
        sharp path corners.  Closed profiles do not warn (they are not
        pipe paths).
        """
        from ._compose_errors import chain_phase_guard
        from ._geometry_errors import WarnGeomSharpPolylineCorner
        from ._polyline import (
            expand_polyline,
            normalize_polyline_points,
            sharp_untreated_vertices,
        )
        import warnings as _warn

        chain_phase_guard(self._model._parent, "g.model.geometry.add_polyline")
        pts = normalize_polyline_points(points, closed=closed)
        treated = set(fillet or {}) | set(chamfer or {})
        # Sharp-corner warning is for sweep *paths* (open polylines).
        # A closed profile's 90° corners become longitudinal edges of
        # the solid; they do not kink OCC addPipe.
        if not closed:
            for idx, deg in sharp_untreated_vertices(
                pts, closed=closed, treated=treated,
            ):
                _warn.warn(
                    f"add_polyline: vertex {idx} turns {deg:.1f}° with no "
                    f"fillet/chamfer — OCC sweep (addPipe) may kink. Pass "
                    f"fillet={{{idx}: R}} or chamfer={{{idx}: D}}.",
                    WarnGeomSharpPolylineCorner,
                    stacklevel=2,
                )
        segments = expand_polyline(
            pts, closed=closed, fillet=fillet, chamfer=chamfer,
        )

        def _pt_tag(xyz: np.ndarray) -> int:
            key = tuple(round(float(c), 12) for c in xyz)
            tag = point_tags.get(key)
            if tag is None:
                tag = gmsh.model.occ.addPoint(key[0], key[1], key[2])
                point_tags[key] = tag
            return tag

        point_tags: dict[tuple[float, float, float], int] = {}
        curve_tags: list[Tag] = []
        centre_tags: list[int] = []
        for seg in segments:
            s = _pt_tag(seg.start)
            e = _pt_tag(seg.end)
            if seg.kind == "arc":
                c = _pt_tag(seg.center)
                centre_tags.append(c)
                tag = gmsh.model.occ.addCircleArc(s, c, e, center=True)
            else:
                tag = gmsh.model.occ.addLine(s, e)
            curve_tags.append(tag)

        for c in centre_tags:
            try:
                gmsh.model.occ.remove([(0, int(c))], recursive=False)
            except Exception:
                pass
            key = next((k for k, t in point_tags.items() if t == c), None)
            if key is not None:
                point_tags.pop(key, None)

        if sync:
            gmsh.model.occ.synchronize()

        for t in curve_tags:
            self._model._register(1, t, None, "polyline")
        if label and getattr(self._model._parent, "_auto_pg_from_label", False):
            labels_comp = getattr(self._model._parent, "labels", None)
            if labels_comp is not None:
                try:
                    labels_comp.add(1, list(curve_tags), name=label)
                except Exception as exc:
                    import warnings as _warn2
                    _warn2.warn(
                        f"Label {label!r} (dim=1, tags={curve_tags}) could "
                        f"not be created: {exc}",
                        stacklevel=2,
                    )
        self._model._log(
            f"add_polyline(n={len(pts)}, closed={closed}, "
            f"fillet={fillet or {}}, chamfer={chamfer or {}}) "
            f"-> {curve_tags}"
        )
        return list(curve_tags)

    # ------------------------------------------------------------------
    # Wire / surface builders  (dim = 1 -> 2)
    # ------------------------------------------------------------------

    def add_wire(
        self,
        curve_tags: list[EntityRef],
        *,
        check_closed: bool       = False,
        label       : str | None = None,
        sync        : bool       = True,
    ) -> Tag:
        """
        Assemble an ordered list of curve tags into an OpenCASCADE wire
        (open or closed).  Wires are the path input for sweep operations
        (:meth:`sweep`) and the section input for lofted volumes
        (:meth:`thru_sections`).

        Unlike :meth:`add_curve_loop`, a wire does **not** need to be
        closed.  This is what makes it suitable as a sweep path.

        Parameters
        ----------
        curve_tags : ordered curve references (raw tag, label, PG, part,
            or ``(dim, tag)``; each must resolve to one curve).  A
            leading ``'-'`` on a label name — or a negative tag —
            reverses that curve's orientation.  Curves must be connected
            end-to-end but may share only geometrically identical
            endpoints (OCC allows topologically distinct but coincident
            points).
        check_closed : if True, the underlying OCC call verifies that
            the wire forms a closed loop and raises otherwise.
        label : **not supported** — passing a non-None value raises
            ``ValueError`` (see Note).

        Returns
        -------
        int tag of the new OCC wire.  This is **not** a persistent,
        meshable model entity — use it immediately as the ``path``
        argument to :meth:`sweep` or an element of ``wires`` for
        :meth:`thru_sections`.

        Note
        ----
        An OpenCASCADE wire is a transient construction object, not a
        model entity.  Its tag is allocated in the curve tag-space and,
        after ``synchronize()``, it does **not** appear as its own
        ``dim=1`` entity — the tag instead aliases one of the member
        curves.  Consequently the wire is **not** added to the entity
        registry, and ``label=`` is rejected: a label would silently
        attach the name to an unrelated curve.  To name the member
        curves as a group, group the curves themselves, e.g.
        ``m.model.select([c1, c2, c3]).to_physical(name=...)``.

        Example
        -------
        ::

            p0 = g.model.geometry.add_point(0, 0, 0, sync=False)
            p1 = g.model.geometry.add_point(1, 0, 0, sync=False)
            p2 = g.model.geometry.add_point(1, 1, 0, sync=False)
            p3 = g.model.geometry.add_point(1, 1, 2, sync=False)
            l1 = g.model.geometry.add_line(p0, p1, sync=False)
            l2 = g.model.geometry.add_line(p1, p2, sync=False)
            l3 = g.model.geometry.add_line(p2, p3, sync=False)
            path = g.model.geometry.add_wire([l1, l2, l3])
            g.model.transforms.sweep(section, path)
        """
        # Creates OCC geometry, so it is frozen like the other add_*
        # primitives — it is only absent from the usual _register()
        # chokepoint because a wire is transient and deliberately not
        # entered in the entity registry (see Note above).
        from ._compose_errors import chain_phase_guard
        chain_phase_guard(self._model._parent, "g.model.geometry.add_wire")
        if label is not None:
            raise ValueError(
                "add_wire does not accept label=: an OpenCASCADE wire "
                "is a transient construction object, not a persistent "
                "model entity. Its tag is allocated in the curve "
                "tag-space and after synchronize() aliases an existing "
                "curve, so a label would silently attach the name to "
                "that unrelated curve.\n"
                "  - To use the wire as a sweep / thru_sections path, "
                "pass the returned tag directly: "
                "path = add_wire([...]); sweep(profile, path)\n"
                "  - To name the member curves as a group, group the "
                "curves themselves: "
                "m.model.select([c1, c2, ...]).to_physical(name=...)"
            )
        curve_tags = [
            self._resolve_entity_tag(c, dim=1, what="curve", allow_sign=True)
            for c in curve_tags
        ]
        tag = gmsh.model.occ.addWire(curve_tags, checkClosed=check_closed)
        if sync:
            gmsh.model.occ.synchronize()
        self._model._log(
            f"add_wire({curve_tags}, closed={check_closed}) -> tag {tag}")
        return tag

    def add_curve_loop(
        self,
        curve_tags: list[EntityRef],
        *,
        label: str | None = None,
        sync : bool       = True,
    ) -> Tag:
        """
        Assemble an ordered list of curve references into a closed wire
        (curve loop).  The result is used as input to
        ``add_plane_surface`` or ``add_surface_filling``.

        Parameters
        ----------
        curve_tags : ordered curve references forming a closed loop
                     (raw tag, label, PG, part, or ``(dim, tag)``; each
                     must resolve to one curve).  Reverse a curve's
                     orientation with a negative tag **or** a leading
                     ``'-'`` on its label name, e.g. ``'-col_right'``.

        Example
        -------
        ::

            loop = g.model.geometry.add_curve_loop([l1, l2, l3, l4])
            surf = g.model.geometry.add_plane_surface(loop)

            # by label, with one reversed curve
            loop = g.model.geometry.add_curve_loop(
                ['col_left', 'arch', '-col_right'])
        """
        curve_tags = [
            self._resolve_entity_tag(c, dim=1, what="curve", allow_sign=True)
            for c in curve_tags
        ]
        tag = gmsh.model.occ.addCurveLoop(curve_tags)
        if sync:
            gmsh.model.occ.synchronize()
        self._model._log(f"add_curve_loop({curve_tags}) -> tag {tag}")
        return self._model._register(1, tag, label, 'curve_loop')

    def add_plane_surface(
        self,
        wire_tags: EntityRef | list[EntityRef],
        *,
        label: str | None = None,
        sync : bool       = True,
        as_void: bool     = False,
    ) -> Tag:
        """
        Create a planar surface bounded by one or more curve loops.

        Parameters
        ----------
        wire_tags : reference (or list of references) to curve loops —
                    raw tag, label, PG, part, or ``(dim, tag)``; each
                    must resolve to one curve loop.  The first loop is
                    the outer boundary; any additional loops define holes.
        as_void : bool
            If True, mark the surface as a 2-D boolean tool (ADR 0097).

        Example
        -------
        ::

            outer = g.model.geometry.add_curve_loop([l1, l2, l3, l4])
            hole  = g.model.geometry.add_curve_loop([h1, h2, h3, h4])
            surf  = g.model.geometry.add_plane_surface([outer, hole])
        """
        if not isinstance(wire_tags, list):
            wire_tags = [wire_tags]
        wire_tags = [
            self._resolve_entity_tag(w, dim=1, what="curve loop")
            for w in wire_tags
        ]
        tag = gmsh.model.occ.addPlaneSurface(wire_tags)
        if sync:
            gmsh.model.occ.synchronize()
        self._model._log(f"add_plane_surface(wires={wire_tags}) -> tag {tag}")
        return self._model._register(
            2, tag, label, 'plane_surface', role="void" if as_void else None,
        )

    def add_surface_filling(
        self,
        wire_tag: EntityRef,
        *,
        label: str | None = None,
        sync : bool       = True,
    ) -> Tag:
        """
        Create a surface filling bounded by a single curve loop, using a
        Coons-patch style interpolation (non-planar surfaces).

        Parameters
        ----------
        wire_tag : reference to the bounding curve loop — raw tag,
                   label, PG, part, or ``(dim, tag)``; must resolve to
                   one curve loop.
        """
        wire_tag = self._resolve_entity_tag(
            wire_tag, dim=1, what="curve loop")
        tag = gmsh.model.occ.addSurfaceFilling(wire_tag)
        if sync:
            gmsh.model.occ.synchronize()
        self._model._log(f"add_surface_filling(wire={wire_tag}) -> tag {tag}")
        return self._model._register(2, tag, label, 'surface_filling')

    def add_rectangle(
        self,
        x: float, y: float, z: float,
        dx: float, dy: float,
        *,
        plane     : Literal['xy', 'yz', 'xz'] = 'xy',
        angles_deg: tuple[float, float, float] | None = None,
        angles_rad: tuple[float, float, float] | None = None,
        pivot     : tuple[float, float, float]        = (0.0, 0.0, 0.0),
        rounded_radius: float = 0.0,
        label: str | None = None,
        sync : bool       = True,
        as_void: bool     = False,
    ) -> Tag:
        """
        Add a rectangular planar surface on one of the canonical planes.

        The rectangle's **corner** is anchored at **(x, y, z)** and its
        extents **dx**/**dy** run along the two in-plane axes selected by
        ``plane``:

        =========  ===============  ===============  ================
        ``plane``  ``dx`` axis      ``dy`` axis      constant
        =========  ===============  ===============  ================
        ``'xy'``   world **X**      world **Y**      ``z``  (default)
        ``'xz'``   world **X**      world **Z**      ``y``
        ``'yz'``   world **Y**      world **Z**      ``x``
        =========  ===============  ===============  ================

        For a fully arbitrary orientation, build on the nearest canonical
        plane and rotate in place with ``angles_deg`` / ``angles_rad`` —
        three angles applied as successive rotations about world X, then Y,
        then Z, through a pivot point measured **as an offset from the
        rectangle's geometric centre**.  (For a centre-anchored square with
        an arbitrary normal, see :meth:`add_cutting_plane`.)

        Useful as a cutting tool for :meth:`fragment` — a 2D rectangle
        fragmented against a 3D solid splits the solid along the
        rectangle's plane.

        Parameters
        ----------
        x, y, z : float
            Corner of the rectangle.
        dx, dy : float
            Extents along the two in-plane axes selected by ``plane``
            (see the table above).
        plane : {'xy', 'yz', 'xz'}
            Canonical plane the rectangle lives on.  Default ``'xy'``.
        angles_deg, angles_rad : (rx, ry, rz), optional
            Rotation angles about world X, Y, Z, applied in that order
            through ``pivot``.  Pass exactly one of the two — supplying
            both raises ``ValueError``.  Either may be ``None`` (no
            rotation).
        pivot : (px, py, pz)
            Pivot point expressed as an **offset from the rectangle's
            centre**.  ``(0, 0, 0)`` (default) rotates about the centre;
            ``(dx/2, dy/2, 0)`` would rotate about the bottom-left
            corner, etc.  Ignored when no angles are given.
        rounded_radius : float
            If > 0, rounds the four corners with this radius.
        label : str, optional
            Human-readable label stored in the internal registry.
        sync : bool
            Synchronise the OCC kernel after creation (default True).

        Returns
        -------
        Tag
            Surface tag of the new rectangle.

        Example
        -------
        ::

            # Split a solid at mid-height with a cutting plane
            bb = gmsh.model.getBoundingBox(3, 1)
            xmin, ymin, zmin, xmax, ymax, zmax = bb
            zmid = (zmin + zmax) / 2
            pad = 1.0
            rect = m1.model.geometry.add_rectangle(
                xmin - pad, ymin - pad, zmid,
                (xmax - xmin) + 2*pad,
                (ymax - ymin) + 2*pad,
            )
            result = m1.model.boolean.fragment(objects=[1], tools=[rect], dim=3)

            # Inclined crack plane: 30 about X through the centre
            m.model.geometry.add_rectangle(
                -10, -10, 0, 20, 20,
                angles_deg=(30, 0, 0), label='plane',
            )

            # A vertical wall on the YZ plane at x = 0, corner at origin
            g.model.geometry.add_rectangle(0, 0, 0, 4, 3, plane='yz')
        """
        if angles_deg is not None and angles_rad is not None:
            raise ValueError(
                "add_rectangle: pass either angles_deg or angles_rad, "
                "not both."
            )
        if plane not in ('xy', 'yz', 'xz'):
            raise ValueError(
                f"add_rectangle: plane must be 'xy', 'yz', or 'xz', "
                f"got {plane!r}."
            )
        angles = angles_rad
        if angles_deg is not None:
            angles = tuple(math.radians(a) for a in angles_deg)

        # Build in the local XY plane with the corner at the origin, then
        # orient onto the requested plane and translate the corner to
        # (x, y, z).  Anchoring at the origin keeps the plane rotation
        # pivoting about the corner so the corner-anchored contract holds;
        # routing through addRectangle preserves rounded_radius on every
        # plane.
        tag = gmsh.model.occ.addRectangle(
            0.0, 0.0, 0.0, dx, dy, roundedRadius=rounded_radius,
        )
        if plane == 'xz':
            # local +Y -> world +Z (local +X stays +X)
            gmsh.model.occ.rotate([(2, tag)], 0, 0, 0, 1, 0, 0, math.pi / 2)
        elif plane == 'yz':
            # cyclic X->Y, Y->Z about the (1,1,1) diagonal
            gmsh.model.occ.rotate([(2, tag)], 0, 0, 0, 1, 1, 1, 2 * math.pi / 3)
        gmsh.model.occ.translate([(2, tag)], x, y, z)

        # In-plane world axes for dx (u) and dy (v), used to locate the
        # centre when an extra in-place rotation is requested.
        _PLANE_AXES = {
            'xy': ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
            'xz': ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            'yz': ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        }
        u, v = (np.asarray(a, dtype=float) for a in _PLANE_AXES[plane])

        if angles is not None:
            centre = np.array([x, y, z], dtype=float) + (dx / 2.0) * u + (dy / 2.0) * v
            cx, cy, cz = (centre + np.asarray(pivot, dtype=float)).tolist()
            rx, ry, rz = angles
            if rx:
                gmsh.model.occ.rotate(
                    [(2, tag)], cx, cy, cz, 1, 0, 0, rx,
                )
            if ry:
                gmsh.model.occ.rotate(
                    [(2, tag)], cx, cy, cz, 0, 1, 0, ry,
                )
            if rz:
                gmsh.model.occ.rotate(
                    [(2, tag)], cx, cy, cz, 0, 0, 1, rz,
                )

        if sync:
            gmsh.model.occ.synchronize()

        rot_msg = ""
        if angles is not None:
            rot_msg = (
                f", angles_rad=({angles[0]:.4f},{angles[1]:.4f},"
                f"{angles[2]:.4f}), pivot_offset={pivot}"
            )
        self._model._log(
            f"add_rectangle(origin=({x},{y},{z}), size=({dx},{dy}), "
            f"plane={plane!r}"
            f"{f', r={rounded_radius}' if rounded_radius else ''}"
            f"{rot_msg}) -> tag {tag}"
        )
        return self._model._register(
            2, tag, label, 'rectangle', role="void" if as_void else None,
        )

    def add_cutting_plane(
        self,
        point          : list[float] | ndarray,
        normal_vector  : list[float] | ndarray,
        *,
        size           : float | None = None,
        label          : str | None   = None,
        sync           : bool         = True,
    ) -> Tag:
        """
        Create a square planar surface through ``point`` with the given
        normal, suitable for clipping / section / visualisation views.

        The surface is a plain BRep face built from 4 points + 4 lines
        + a curve loop + a plane surface, so it behaves exactly like
        any other registered surface (it can be selected, meshed as a
        discrete 2-D grid, exported to STEP, etc.).  It is *not* a
        Gmsh clipping plane in the rendering sense — it is real
        geometry.

        Parameters
        ----------
        point : array-like of 3 floats
            A point on the plane.
        normal_vector : array-like of 3 floats
            Plane normal.  Need not be unit-length — it is normalised
            internally.
        size : float, optional
            Edge length of the square, which is then centred on
            ``point``.  When ``None`` (default), the square covers the
            whole model, wherever it stands: its edge is
            ``2 × max(model_bbox_diagonal, 1.0)`` and its centre is the
            point of the plane nearest to the middle of the model.
        label : str, optional
            Human-readable label stored in the internal registry.
        sync : bool, optional
            Synchronise the OCC kernel after creation (default True).

        Returns
        -------
        Tag
            Surface tag of the new cutting plane.

        Example
        -------
        ::

            # A vertical plane through (0, 0, 0) with normal (1, 0, 0)
            g.model.geometry.add_cutting_plane(
                point=(0, 0, 0), normal_vector=(1, 0, 0),
            )
        """
        p = np.asarray(point, dtype=float)
        n = np.asarray(normal_vector, dtype=float)
        n_norm = float(np.linalg.norm(n))
        if n_norm == 0.0:
            raise ValueError("normal_vector must be non-zero")
        n = n / n_norm

        # Pick size from the current model bounding box when not given.
        # ``getBoundingBox`` requires a synchronised OCC state, so this
        # is the only hard reason for a pre-sync.  When the caller
        # supplies an explicit ``size``, we do not sync until the end.
        if size is None:
            gmsh.model.occ.synchronize()
            xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(-1, -1)
            diag = float(np.linalg.norm([xmax - xmin, ymax - ymin, zmax - zmin]))
            size = 2.0 * max(diag, 1.0)
            to_middle = np.array(
                [xmin + xmax, ymin + ymax, zmin + zmax]) / 2.0 - p
            centre = p + to_middle - np.dot(to_middle, n) * n
        else:
            centre = p

        # Orthonormal basis (u, v) spanning the plane.  v does not need
        # explicit normalisation: if ``n`` and ``u`` are unit and
        # orthogonal, then ``cross(n, u)`` is also unit.
        ref = (
            np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9
            else np.array([0.0, 1.0, 0.0])
        )
        u = np.cross(n, ref)
        u /= np.linalg.norm(u)
        v = np.cross(n, u)

        half = size / 2.0
        corner_coeffs = [(-half, -half), (half, -half), (half, half), (-half, half)]
        corners = [centre + a * u + b * v for a, b in corner_coeffs]

        # Delegate to the existing BRep primitives so the new points,
        # lines, loop, and surface all flow through ``_register`` /
        # ``_log`` with the correct kinds.  Defer every sub-sync so we
        # sync exactly once at the end (or zero times if sync=False).
        pt_tags  = [
            self.add_point(float(c[0]), float(c[1]), float(c[2]), sync=False)
            for c in corners
        ]
        ln_tags  = [
            self.add_line(pt_tags[i], pt_tags[(i + 1) % 4], sync=False)
            for i in range(4)
        ]
        loop_tag = self.add_curve_loop(ln_tags, sync=False)
        # Defer the label until AFTER the sync below: a label PG bind
        # via gmsh.model.addPhysicalGroup requires the entity to be
        # visible to Gmsh, which only happens post-synchronize.
        tag      = self.add_plane_surface(loop_tag, sync=False)

        if sync:
            gmsh.model.occ.synchronize()

        self._model._log(
            f"add_cutting_plane(point={tuple(p)}, normal={tuple(n)}, "
            f"size={size}) -> tag {tag}"
        )
        # Re-register as a cutting plane (overwrites the
        # ``plane_surface`` metadata kind from add_plane_surface) and,
        # now that the surface is synced, bind the label PG.  When
        # sync=False the caller has opted out of syncing, so we only
        # update the metadata kind and skip label registration to
        # avoid the "Unknown entity" warning.
        if sync:
            self._model._register(2, tag, label, 'cutting_plane')
        else:
            self._model._metadata[(2, tag)] = {'kind': 'cutting_plane'}
        entry = self._model._metadata.get((2, tag))
        if entry is not None:
            entry['point']  = tuple(float(x) for x in p)
            entry['normal'] = tuple(float(x) for x in n)
        return tag

    def add_axis_cutting_plane(
        self,
        axis          : Literal['x', 'y', 'z'],
        offset        : float = 0.0,
        *,
        origin        : list[float] | ndarray | None = None,
        rotation      : float                        = 0.0,
        rotation_about: Literal['x', 'y', 'z'] | None = None,
        label         : str | None                   = None,
        sync          : bool                         = True,
    ) -> Tag:
        """
        Add an axis-aligned cutting plane, optionally tilted by a rotation.

        Convenience wrapper around :meth:`add_cutting_plane`; the surface
        covers the whole model, wherever it stands.  The plane is
        initially defined as **normal to** ``axis`` (so ``axis='z'`` produces
        a horizontal XY-plane).  It is then:

        1. Offset along its base normal by ``offset``.
        2. Rotated by ``rotation`` degrees about ``rotation_about``
           (if both are given), producing a tilted plane through the same
           anchor point.

        Parameters
        ----------
        axis : {'x', 'y', 'z'}
            Axis the plane is **normal to**.  ``'z'`` -> XY plane, etc.
        offset : float, optional
            Signed distance along the base normal from ``origin``
            (or from the global origin if ``origin`` is None).
        origin : array-like of 3 floats, optional
            Anchor point before the offset is applied.  Defaults to (0, 0, 0).
        rotation : float, optional
            Rotation angle in **degrees**.  Requires ``rotation_about``
            to have any effect — passing ``rotation`` without
            ``rotation_about`` raises ``ValueError`` so silent
            no-ops do not sneak through.
        rotation_about : {'x', 'y', 'z'}, optional
            Axis about which the base normal is rotated.  Must differ
            from ``axis`` for the rotation to have any effect.
        label : str, optional
            Human-readable label stored in the internal registry.
        sync : bool, optional
            Synchronise the OCC kernel after creation (default True).

        Returns
        -------
        Tag
            Surface tag of the new cutting plane.

        Examples
        --------
        Horizontal plane at z = 3::

            g.model.geometry.add_axis_cutting_plane('z', offset=3.0)

        Vertical YZ-plane passing through x = 1.5::

            g.model.geometry.add_axis_cutting_plane('x', offset=1.5)

        Horizontal plane tilted 15° about the y-axis::

            g.model.geometry.add_axis_cutting_plane(
                'z', offset=0.0,
                rotation=15.0, rotation_about='y',
            )
        """
        if axis not in _AXIS_UNIT_VEC:
            raise ValueError(
                f"axis must be one of 'x', 'y', 'z'; got {axis!r}"
            )
        if rotation != 0.0 and rotation_about is None:
            raise ValueError(
                "rotation was provided without rotation_about — pass "
                "rotation_about='x'|'y'|'z' to tilt the plane, or drop "
                "the rotation argument to keep it axis-aligned."
            )

        base_normal = _AXIS_UNIT_VEC[axis].copy()

        if rotation_about is not None and rotation != 0.0:
            if rotation_about not in _AXIS_UNIT_VEC:
                raise ValueError(
                    f"rotation_about must be one of 'x', 'y', 'z'; "
                    f"got {rotation_about!r}"
                )
            if rotation_about == axis:
                self._model._log(
                    f"add_axis_cutting_plane: rotation_about='{rotation_about}' "
                    f"equals axis='{axis}'; rotation has no effect."
                )
            else:
                theta = np.deg2rad(rotation)
                k     = _AXIS_UNIT_VEC[rotation_about]
                c, s  = np.cos(theta), np.sin(theta)
                # Rodrigues' rotation formula — k is a unit vector.
                base_normal = (
                    base_normal * c
                    + np.cross(k, base_normal) * s
                    + k * np.dot(k, base_normal) * (1.0 - c)
                )

        if origin is None:
            origin_arr = np.zeros(3)
        else:
            origin_arr = np.asarray(origin, dtype=float)
        if origin_arr.shape != (3,):
            raise ValueError(
                f"origin must be a length-3 vector; got shape {origin_arr.shape}"
            )

        point = origin_arr + offset * base_normal

        # Coincident-face advisory: an axis-aligned cutting plane that
        # sits at the same coordinate as an existing face leaves the
        # tool stranded after OCC ``fragment`` consumes it.  The sweep
        # picks the orphan up, but warning here lets users refactor
        # the offset to avoid the coincidence entirely.  Skip tilted
        # planes — the bbox-degeneracy test below is exact for axis-
        # aligned planes only.
        if rotation == 0.0 or rotation_about is None or rotation_about == axis:
            self._warn_if_coincident_face(axis, point[_AXIS_IDX[axis]])

        self._model._log(
            f"add_axis_cutting_plane(axis={axis!r}, offset={offset}, "
            f"origin={tuple(origin_arr)}, rotation={rotation}, "
            f"rotation_about={rotation_about!r}) "
            f"-> point={tuple(point)}, normal={tuple(base_normal)}"
        )

        return self.add_cutting_plane(
            point=point,
            normal_vector=base_normal,
            label=label,
            sync=sync,
        )

    def _warn_if_coincident_face(
        self,
        axis: Literal['x', 'y', 'z'],
        coord: float,
        *,
        tol: float = 1e-6,
    ) -> None:
        """Emit :class:`WarnGeomCoincidentFace` if any existing face is
        coplanar with the about-to-be-built axis-aligned plane.

        Test: a face's bbox is degenerate (extent < ``tol``) along the
        plane's normal axis AND that axis lies within ``tol`` of
        ``coord``.  Degeneracy plus colocation is sufficient for
        axis-aligned faces (their bbox collapses to a strip in the
        normal direction iff they ARE normal-perpendicular).  Skip the
        check for 2D-only models — there is no fragmentation to
        worry about and the sweep would never run.
        """
        import warnings
        from ._geometry_errors import WarnGeomCoincidentFace
        if not gmsh.model.getEntities(3):
            return
        axis_idx = _AXIS_IDX[axis]
        for _, t in gmsh.model.getEntities(2):
            try:
                bbox = gmsh.model.getBoundingBox(2, int(t))
            except Exception:
                continue
            lo = bbox[axis_idx]
            hi = bbox[axis_idx + 3]
            if abs(hi - lo) <= tol and abs((lo + hi) / 2.0 - coord) <= tol:
                warnings.warn(
                    f"axis-aligned cutting plane at {axis}={coord} "
                    f"coincides with existing surface tag {int(t)} "
                    f"(bbox {axis} extent {lo}..{hi}). OCC fragment "
                    f"may leave a stranded surface; the post-op sweep "
                    f"will reap it, but consider offsetting the plane "
                    f"to avoid the coincidence.",
                    WarnGeomCoincidentFace,
                    stacklevel=4,
                )
                return

    # ------------------------------------------------------------------
    # Cutting operations
    # ------------------------------------------------------------------

    def _collect_volume_tags(self) -> list[Tag]:
        """Return every 3-D entity tag in the model."""
        return [int(t) for _, t in gmsh.model.getEntities(3)]

    def _resolve_label_to_tags(self, label: str) -> list[Tag]:
        """Resolve a label string to dim=3 entity tags.

        Delegates to the labels composite (Tier 1, backed by Gmsh
        PGs) — the single source of truth for label→tag resolution.

        Returns an empty list when no match is found — the caller
        decides whether to raise.
        """
        labels_comp = getattr(self._model._parent, 'labels', None)
        if labels_comp is not None:
            try:
                return labels_comp.entities(label, dim=3)
            except KeyError:
                pass
        return []

    def _normalize_solid_input(
        self,
        solid: Tag | str | list[Tag | str] | None,
        collector,
    ) -> list[Tag]:
        """Coerce the ``solid`` argument into a concrete list of tags.

        Accepts:

        * ``None`` — every registered volume (via ``collector()``).
        * ``int`` — a single tag, wrapped into a one-element list.
        * ``str`` — a registry label; resolved to every dim=3 entity
          whose ``label`` field matches.  This is the key feature
          for chained slicing: after a slice the original tag is
          consumed but the label can be propagated to the fragments,
          so the next slice can still say ``slice("shaft", ...)``.
        * ``list`` — a mix of ints and/or strings, each resolved
          individually and concatenated.
        """
        if solid is None:
            tags = collector()
        elif isinstance(solid, str):
            tags = self._resolve_label_to_tags(solid)
        elif isinstance(solid, int):
            tags = [int(solid)]
        elif isinstance(solid, (list, tuple)):
            tags = []
            for item in solid:
                if isinstance(item, str):
                    tags.extend(self._resolve_label_to_tags(item))
                else:
                    tags.append(int(item))
        else:
            tags = [int(solid)]
        if not tags:
            raise ValueError(
                "no solids to cut — pass an explicit tag list, a "
                "label string, or register at least one volume "
                "before calling the cut"
            )
        return tags

    def cut_by_surface(
        self,
        solid          : Tag | str | list[Tag | str] | None,
        surface,
        *,
        keep_surface   : bool = True,
        remove_original: bool = True,
        label          : str | None = None,
        tolerance      : float | None = None,
    ) -> list[Tag]:
        """
        Split one or more solids with an arbitrary cutting surface.

        Uses OCC's ``fragment`` operation under the hood, which splits
        every input shape at its intersections and keeps **all**
        resulting sub-shapes.  Unlike :meth:`cut_by_plane`, this method
        does not classify the output pieces — callers that need
        "above/below" semantics should use :meth:`cut_by_plane` (which
        delegates here and adds the classification step).

        With ``keep_surface=False`` the pieces of the surface that bound
        no solid are removed after the cut, with their edges and points.
        Every other shape of the model stays as it is.

        Parameters
        ----------
        solid : Tag, list[Tag], or None
            Volume(s) to cut.  When ``None``, every registered volume
            in the model is cut against the surface.
        surface : Tag, str, or (2, tag)
            The cutting surface.  Can be any registered 2-D entity —
            a plane from :meth:`add_cutting_plane`, a STEP-imported
            trimmed surface, a Coons patch, etc.  Accepts a raw tag,
            a label or PG name, or an explicit ``(2, tag)`` tuple.
            Must resolve to exactly one surface.
        keep_surface : bool, default True
            Leave the (now-trimmed) surface in the model after the
            cut.  Useful when you want to mesh the cut interface as a
            shared face for conformal ties.  Set to ``False`` to
            delete it.
        remove_original : bool, default True
            Consume the original solid(s) so only the cut pieces
            remain.  When ``False``, OCC keeps the originals alongside
            the pieces, which usually produces overlapping geometry
            and is rarely what you want.
        label : str, optional
            Label applied to every new volume fragment in the
            registry.  Pass ``None`` to leave the fragments unlabelled.
        tolerance : float, optional
            Override ``Geometry.ToleranceBoolean`` for the duration of
            the fragment (restored afterwards).  Raise it (e.g.
            ``tolerance=1e-3`` on a mm-scale model) when a near-
            coincident cutting surface defeats OCC's default
            coincidence detection and the cut produces nothing or leaves
            debris.  ``None`` (default) leaves the global tolerance
            unchanged.

        Returns
        -------
        list[Tag]
            Solid tags of the fragments produced by the cut, in the
            order OCC returns them.  An empty list means the cut
            produced nothing new (shouldn't happen unless the surface
            misses every input solid entirely).

        Example
        -------
        ::

            box   = g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
            plane = g.model.geometry.add_axis_cutting_plane('z', offset=0.5)
            pieces = g.model.geometry.cut_by_surface(box, plane)
        """
        solid_tags = self._normalize_solid_input(solid, self._collect_volume_tags)

        # Sync before resolving: the dim auto-detector queries
        # gmsh.model.getEntities, which only sees synced OCC state.
        # Without this, an unsynced surface tag can be misread as a
        # stale curve sharing the same numeric tag value.
        from ._helpers import resolve_to_single_dimtag
        gmsh.model.occ.synchronize()
        surf_dim, surf_tag = resolve_to_single_dimtag(
            surface, default_dim=2, session=self._model._parent,
            what="cutting surface",
        )
        if surf_dim != 2:
            raise ValueError(
                f"cut_by_surface: surface ref {surface!r} resolved to "
                f"dim={surf_dim} (tag {surf_tag}); expected a 2-D entity."
            )

        obj_dt = [(3, int(t)) for t in solid_tags]
        tool_dt = [(2, int(surf_tag))]

        from ._model_queries import _temporary_tolerance
        own = set() if keep_surface else own_entities(tool_dt[0])
        # What else bounds or is an edge of the tool would go with it, so
        # then the tool is removed after the cut and not by it.
        with_cut = not keep_surface and only_a_tool(self._model, tool_dt[0])
        carried = (carried_along(self._model, obj_dt)
                   if remove_original else {})
        rest = others([*obj_dt, *carried], own)
        with pg_preserved() as pg, _temporary_tolerance(
            tolerance, keys=("Geometry.ToleranceBoolean",),
        ), parts_told(
            self._model._parent, obj_dt + tool_dt,
            "g.model.geometry.cut_by_surface()",
        ) as told:
            out_dimtags, result_map = gmsh.model.occ.fragment(
                [*obj_dt, *carried],
                tool_dt,
                removeObject=remove_original,
                removeTool=with_cut,
            )
            # Always sync before PG remap — remap needs topology visible.
            gmsh.model.occ.synchronize()
            for dt in [*(obj_dt if remove_original else ()), *own]:
                self._model._metadata.pop(dt, None)
            sides = follow(self._model, carried,
                           result_map[len(obj_dt):-1], rest)
            result_map = [*result_map[:len(obj_dt)], result_map[-1]]
            pg.set_result([*obj_dt, *tool_dt, *sides],
                          [*result_map, *sides.values()])
            told.result_map, told.sides = result_map, sides

        new_volume_tags: list[Tag] = [
            int(t) for (d, t) in out_dimtags if d == 3
        ]

        # Register metadata for new fragments. Label= is only passed
        # when the user explicitly provided one; inherited labels are
        # already handled by the snapshot-remap above.
        for t in new_volume_tags:
            self._model._register(3, t, label, 'cut_fragment')

        if keep_surface:
            surviving_surfaces = [
                int(t) for (d, t) in out_dimtags
                if d == 2 and (d, t) in result_map[-1]
            ]
            for t in surviving_surfaces:
                if (2, t) not in self._model._metadata:
                    self._model._register(2, t, None, 'cut_interface')

        sweep_cut(self._model, rest, out_dimtags if keep_surface else
                  [e for m in result_map[:len(obj_dt)] for e in m],
                  [] if keep_surface else
                  [*([] if with_cut else tool_dt), *result_map[-1]])

        self._model._log(
            f"cut_by_surface(solids={solid_tags}, surface={int(surf_tag)}) "
            f"-> {len(new_volume_tags)} volume fragment(s): {new_volume_tags}"
        )
        return new_volume_tags

    def cut_by_plane(
        self,
        solid          : Tag | str | list[Tag | str] | None,
        plane,
        *,
        keep_plane     : bool = True,
        remove_original: bool = True,
        above_direction: list[float] | ndarray | None = None,
        label_above    : str | None = None,
        label_below    : str | None = None,
        sync           : bool = True,
        tolerance      : float | None = None,
    ) -> tuple[list[Tag], list[Tag]]:
        """
        Split one or more solids with a plane and classify the
        resulting pieces by which side of the plane they sit on.

        Thin wrapper around :meth:`cut_by_surface` that additionally
        computes which fragments are "above" (same side as the plane
        normal) vs "below" the plane.  The normal direction is
        resolved from, in order of priority:

        1. An explicit ``above_direction`` argument.
        2. The ``normal`` and ``point`` stashed in the registry by
           :meth:`add_cutting_plane` / :meth:`add_axis_cutting_plane`.
        3. ``gmsh.model.getNormal`` sampled at the parametric centre
           of the plane surface.

        Parameters
        ----------
        solid : Tag, list[Tag], or None
            Volume(s) to cut.  ``None`` = every registered volume.
        plane : Tag
            Planar surface to cut with.  Accepts a raw tag, a label
            or PG name, or an explicit ``(2, tag)`` tuple — must
            resolve to exactly one 2-D entity.  Ideally built by
            :meth:`add_cutting_plane` so its normal and point are in
            the registry; other planar surfaces work too but require
            an explicit ``above_direction`` or fall back to querying
            Gmsh.
        keep_plane : bool, default True
            Leave the trimmed plane in the model as a registered
            surface (useful for meshing the cut interface).
        remove_original : bool, default True
            Consume the original solid(s).
        above_direction : array-like of 3 floats, optional
            Override the plane's normal direction.  Pieces whose
            centroid dotted with this vector (relative to the plane
            point) is positive are classified as "above".
        label_above, label_below : str, optional
            Labels applied to the above / below fragment solids.
        sync : bool, default True
            Synchronise the OCC kernel after the cut.

        Returns
        -------
        tuple[list[Tag], list[Tag]]
            ``(above_tags, below_tags)`` — solid tags on each side of
            the plane, classified by the sign of
            ``(centroid - plane_point) · normal``.

        Example
        -------
        ::

            col = g.model.geometry.add_box(0, 0, 0, 1, 1, 3)
            pl  = g.model.geometry.add_axis_cutting_plane('z', offset=1.5)

            top, bot = g.model.geometry.cut_by_plane(
                col, pl,
                label_above="col_upper", label_below="col_lower",
            )
        """
        # Sync before resolving: the dim auto-detector queries
        # gmsh.model.getEntities, which only sees synced OCC state.
        # Without this, an unsynced plane tag can be misread as a
        # stale curve sharing the same numeric tag value.
        from ._helpers import resolve_to_single_dimtag
        gmsh.model.occ.synchronize()
        plane_dim, plane_tag = resolve_to_single_dimtag(
            plane, default_dim=2, session=self._model._parent,
            what="cutting plane",
        )
        if plane_dim != 2:
            raise ValueError(
                f"cut_by_plane: plane ref {plane!r} resolved to "
                f"dim={plane_dim} (tag {plane_tag}); expected a 2-D entity."
            )
        plane_tag = int(plane_tag)
        normal, point = self._resolve_plane_normal(
            plane_tag, above_direction,
        )

        # Perform the actual cut via the general surface method.
        fragments = self.cut_by_surface(
            solid,
            plane_tag,
            keep_surface=keep_plane,
            remove_original=remove_original,
            label=None,          # we re-label by side below
            tolerance=tolerance,
        )

        above_dt, below_dt = self._classify_fragments(
            [(3, int(t)) for t in fragments], normal, point,
            label_above=label_above,
            label_below=label_below,
        )
        above_tags = [t for _, t in above_dt]
        below_tags = [t for _, t in below_dt]

        if not above_tags or not below_tags:
            import warnings
            from ._geometry_errors import WarnGeomOneSidedCut
            warnings.warn(
                f"cut_by_plane: plane {plane_tag} produced only one "
                f"side ({len(above_tags)} above, {len(below_tags)} "
                f"below) — the plane likely sits outside the solid's "
                f"bounding box. Returning the tuple anyway so callers "
                f"that pattern-match on (above, below) don't crash.",
                WarnGeomOneSidedCut,
                stacklevel=2,
            )

        if sync:
            gmsh.model.occ.synchronize()

        self._model._log(
            f"cut_by_plane(plane={plane_tag}) -> "
            f"above={above_tags}, below={below_tags}"
        )
        return above_tags, below_tags

    def _resolve_plane_normal(
        self,
        plane_tag: int,
        above_direction: list[float] | ndarray | None,
    ) -> tuple[ndarray, ndarray]:
        """Resolve a cutting plane's normal and a point on the plane.

        Tries three sources in order: explicit *above_direction*,
        stashed metadata from ``add_cutting_plane``, and finally
        ``gmsh.model.getNormal``.

        Returns ``(unit_normal, point_on_plane)`` as numpy arrays.
        """
        entry = self._model._metadata.get((2, plane_tag))
        stashed_normal = entry.get('normal') if entry else None
        stashed_point  = entry.get('point')  if entry else None

        if above_direction is not None:
            normal = np.asarray(above_direction, dtype=float)
            norm_len = float(np.linalg.norm(normal))
            if norm_len == 0.0:
                raise ValueError("above_direction must be non-zero")
            normal = normal / norm_len
            if stashed_point is not None:
                point = np.asarray(stashed_point, dtype=float)
            else:
                point = self._any_point_on_surface(plane_tag)
            return normal, point

        if stashed_normal is not None and stashed_point is not None:
            return (
                np.asarray(stashed_normal, dtype=float),
                np.asarray(stashed_point, dtype=float),
            )

        # Fall back to gmsh.model.getNormal at the parametric midpoint.
        gmsh.model.occ.synchronize()
        try:
            nxyz = gmsh.model.getNormal(plane_tag, [0.5, 0.5])
        except Exception as exc:
            raise ValueError(
                f"cut_by_plane: plane tag {plane_tag} has no registry "
                f"normal and Gmsh could not compute one — pass "
                f"above_direction=... explicitly. ({exc})"
            ) from exc
        normal = np.asarray(nxyz, dtype=float)
        norm_len = float(np.linalg.norm(normal))
        if norm_len == 0.0:
            raise ValueError(
                f"cut_by_plane: plane tag {plane_tag} returned a zero "
                f"normal from Gmsh; pass above_direction=..."
            )
        return normal / norm_len, self._any_point_on_surface(plane_tag)

    def _classify_fragments(
        self,
        fragments: list[DimTag],
        normal: ndarray,
        point: ndarray,
        *,
        label_above: str | None,
        label_below: str | None,
    ) -> tuple[list[DimTag], list[DimTag]]:
        """Classify fragments (any dim) as above/below a plane.

        Sorts *fragments* — a list of ``(dim, tag)`` pairs — by the sign
        of ``(centroid - point) . normal`` and optionally labels each
        side via ``g.labels``.  ``getCenterOfMass`` is valid at dim 1, 2,
        and 3, so the same classification works for sliced curves,
        surfaces, and volumes alike.
        """
        above: list[DimTag] = []
        below: list[DimTag] = []
        labels_comp = getattr(self._model._parent, 'labels', None)

        for d, t in fragments:
            com = np.asarray(
                gmsh.model.occ.getCenterOfMass(int(d), int(t)), dtype=float,
            )
            signed = float(np.dot(com - point, normal))
            if signed >= 0.0:
                above.append((int(d), int(t)))
                self._try_label(labels_comp, label_above, int(d), int(t))
            else:
                below.append((int(d), int(t)))
                self._try_label(labels_comp, label_below, int(d), int(t))

        return above, below

    @staticmethod
    def _try_label(
        labels_comp, label: str | None, dim: int, tag: Tag,
    ) -> None:
        """Apply a label to an entity at ``dim``, warning on failure."""
        if label is None or labels_comp is None:
            return
        try:
            labels_comp.add(dim, [tag], name=label)
        except Exception as exc:
            import warnings
            warnings.warn(
                f"Label {label!r} for fragment (dim={dim}, tag={tag}) "
                f"could not be created: {exc}",
                stacklevel=3,
            )

    def _any_point_on_surface(self, surface_tag: Tag) -> ndarray:
        """Return a point in space known to lie on ``surface_tag``.

        Used by :meth:`cut_by_plane` when the plane's defining point
        is not in the registry — we ask OCC for the centre of mass
        of the surface, which always lies on the surface for planar
        faces (and is a reasonable proxy for curved ones).
        """
        com = gmsh.model.occ.getCenterOfMass(2, int(surface_tag))
        return np.asarray(com, dtype=float)

    # ------------------------------------------------------------------
    # Dimension-aware target resolution (used by slice)
    # ------------------------------------------------------------------

    def _collect_maximal_dimtags(self) -> list[DimTag]:
        """Return every *maximal* entity in the model as ``(dim, tag)``.

        A maximal entity is one that does not bound any higher-dimensional
        entity: every volume, every surface that bounds no volume, and
        every curve that bounds no surface.  This is the set
        :meth:`slice` operates on when ``dim='all'`` — it slices the
        model's "real" parts (a solid model's volumes, a shell model's
        surfaces, a frame model's curves) without separately re-slicing
        the boundary faces/edges those parts already carry.  For a pure
        solid model it collapses to exactly the volume list, preserving
        the historical solid-only behaviour.
        """
        gmsh.model.occ.synchronize()
        vols  = [(3, int(t)) for _, t in gmsh.model.getEntities(3)]
        surfs = [(2, int(t)) for _, t in gmsh.model.getEntities(2)]
        curvs = [(1, int(t)) for _, t in gmsh.model.getEntities(1)]

        def _boundary_set(dim_tags: list[DimTag]) -> set[DimTag]:
            if not dim_tags:
                return set()
            bnd = gmsh.model.getBoundary(
                dim_tags, combined=False, oriented=False, recursive=False,
            )
            return {(int(d), abs(int(t))) for d, t in bnd}

        faces_of_vols = _boundary_set(vols)
        edges_of_surfs = _boundary_set(surfs)

        maximal: list[DimTag] = list(vols)
        maximal += [dt for dt in surfs if dt not in faces_of_vols]
        maximal += [dt for dt in curvs if dt not in edges_of_surfs]
        return maximal

    def _highest_dim_of_tag(self, tag: int) -> int | None:
        """Return the highest dim at which ``tag`` is a live entity.

        Gmsh tags are not unique across dimensions (a box's volume,
        a face, and an edge can all be tag 1), so a bare integer target
        with ``dim='all'`` is resolved to the highest dimension the tag
        occupies — i.e. treated as the maximal entity it represents.
        Returns ``None`` when the tag exists at no dimension.
        """
        for d in (3, 2, 1):
            for _, t in gmsh.model.getEntities(d):
                if int(t) == int(tag):
                    return d
        return None

    def _resolve_label_dimtags(
        self, name: str, dim: SliceDim,
    ) -> list[DimTag]:
        """Resolve a label to ``(dim, tag)`` pairs honouring ``dim``.

        With an explicit ``dim`` only entities at that dimension are
        returned; with ``dim='all'`` the label's entities are gathered
        across every dimension it exists at (a label may legitimately
        live at more than one dim).
        """
        labels_comp = getattr(self._model._parent, 'labels', None)
        if labels_comp is None:
            return []
        if dim == 'all':
            out: list[DimTag] = []
            for d in (1, 2, 3):
                try:
                    out += [(d, int(t)) for t in labels_comp.entities(name, dim=d)]
                except KeyError:
                    continue
            return out
        try:
            return [(dim, int(t)) for t in labels_comp.entities(name, dim=dim)]
        except KeyError:
            return []

    def _resolve_target_dimtags(
        self,
        target: Tag | str | list[Tag | str] | None,
        *,
        dim: SliceDim,
    ) -> list[DimTag]:
        """Coerce the ``slice`` target into a concrete ``(dim, tag)`` list.

        Mirrors :meth:`_normalize_solid_input` but is dimension-aware:

        * ``None`` — every maximal entity (``dim='all'``) or every entity
          at the requested ``dim``.
        * ``int`` — a raw tag, resolved to its highest dimension when
          ``dim='all'`` or paired with the explicit ``dim``.
        * ``str`` — a label, resolved across the requested dimension(s).
        * ``list`` — a mix of the above, resolved item-by-item.
        """
        gmsh.model.occ.synchronize()
        if target is None:
            if dim == 'all':
                dts = self._collect_maximal_dimtags()
            else:
                dts = [(dim, int(t)) for _, t in gmsh.model.getEntities(dim)]
        else:
            items = list(target) if isinstance(target, (list, tuple)) else [target]
            dts = []
            for item in items:
                if isinstance(item, str):
                    dts += self._resolve_label_dimtags(item, dim)
                else:
                    t = int(item)
                    if dim == 'all':
                        d = self._highest_dim_of_tag(t)
                        if d is None:
                            raise ValueError(
                                f"slice target tag {t} exists at no "
                                f"dimension — pass an explicit dim= or a "
                                f"live tag."
                            )
                        dts.append((d, t))
                    else:
                        dts.append((dim, t))
        if not dts:
            raise ValueError(
                "no entities to slice — pass an explicit tag/label, "
                "select a dim that has entities, or register geometry "
                "before calling slice()"
            )
        return dts

    @staticmethod
    def _meets_axis_plane(
        targets: list[DimTag], plane_tag: int, axis: Literal['x', 'y', 'z'],
        coord: float,
    ) -> bool:
        """Whether the surface *plane_tag*, in the plane ``axis = coord``,
        cuts or touches a target."""
        i = _AXIS_IDX[axis]
        occ = gmsh.model.occ
        for d, t in targets:
            # The box that OCC gives for a bent shape can be too large.
            box = occ.getBoundingBox(int(d), int(t))
            if (box[i] - 1e-6 <= coord <= box[i + 3] + 1e-6
                    and occ.getDistance(2, plane_tag, int(d), int(t))[0]
                    <= 1e-6):
                return True
        return False

    def _fragment_targets(
        self,
        obj_dimtags: list[DimTag],
        plane_tag: int,
        *,
        label: str | None,
        tolerance: float | None,
    ) -> list[DimTag]:
        """Fragment ``obj_dimtags`` (any dim) by a dim-2 plane surface.

        Shared core of :meth:`slice`'s dimension-generic cut: runs the
        OCC ``fragment`` with the plane as the tool (always consumed),
        preserves physical groups / labels across the split, drops the
        consumed originals from ``_metadata`` and registers each new
        fragment at its own dimension, and removes the rest of the plane.
        Returns the new fragment ``(dim, tag)`` pairs that descend from
        the *objects*.

        The OCC ``fragment`` result map — parallel to ``obj_dt + tool_dt``
        — is the only reliable way to separate object fragments from the
        tool's own fragments when the two share a dimension (e.g. slicing
        a dim-2 surface with a dim-2 cutting plane): both land in
        ``out_dimtags`` at the same dim, so a plain dim filter would
        miscount the plane's pieces as fragments.
        """
        obj_dims = {int(d) for d, _ in obj_dimtags}
        obj_dt = [(int(d), int(t)) for d, t in obj_dimtags]
        tool_dt: list[DimTag] = [(2, int(plane_tag))]

        from ._model_queries import _temporary_tolerance
        gmsh.model.occ.synchronize()
        own = own_entities(tool_dt[0])
        carried = carried_along(self._model, obj_dt)
        rest = others([*obj_dt, *carried], own)
        with pg_preserved() as pg, _temporary_tolerance(
            tolerance, keys=("Geometry.ToleranceBoolean",),
        ), parts_told(
            self._model._parent, obj_dt + tool_dt, "g.model.geometry.slice()",
        ) as told:
            _, result_map = gmsh.model.occ.fragment(
                [*obj_dt, *carried], tool_dt,
                removeObject=True, removeTool=True,
            )
            gmsh.model.occ.synchronize()
            for dt in [*obj_dt, *own]:
                self._model._metadata.pop(dt, None)
            sides = follow(self._model, carried,
                           result_map[len(obj_dt):-1], rest)
            result_map = [*result_map[:len(obj_dt)], result_map[-1]]
            pg.set_result([*obj_dt, *tool_dt, *sides],
                          [*result_map, *sides.values()])
            told.result_map, told.sides = result_map, sides

        # result_map[i] is the child list of input i; take only the
        # object inputs (the first len(obj_dt) entries), keeping each
        # child at its own dimension and de-duplicating.
        seen: set[DimTag] = set()
        new_dimtags: list[DimTag] = []
        for children in result_map[: len(obj_dt)]:
            for d, t in children:
                dt = (int(d), int(t))
                if dt[0] in obj_dims and dt not in seen:
                    seen.add(dt)
                    new_dimtags.append(dt)

        for d, t in new_dimtags:
            self._model._register(d, t, label, 'slice_fragment')

        sweep_cut(self._model, rest, new_dimtags, result_map[-1])
        return new_dimtags

    # ------------------------------------------------------------------
    # Slice (atomic cut + cleanup)
    # ------------------------------------------------------------------

    def slice(
        self,
        target  : Tag | str | list[Tag | str] | None = None,
        *,
        axis    : Literal['x', 'y', 'z'],
        offset  : float = 0.0,
        point   : list[float] | ndarray | None = None,
        dim     : SliceDim = 'all',
        classify: bool = False,
        label   : str | None = None,
        sync    : bool = True,
        tolerance: float | None = None,
    ) -> list[Tag] | tuple[list[Tag], list[Tag]]:
        """
        Slice entities at an axis-aligned plane in one atomic call.

        Internally creates a temporary cutting plane, fragments the
        target entities, removes the cutting plane (and any trimmed
        geometry it left behind), and returns the fragments.  Every
        entity that is not a target stays as it is; one that lies in a
        target or bounds it is cut with it and keeps its label, group
        and part.  If the plane is
        coincident with an existing face, :class:`WarnGeomCoincidentFace`
        fires first as an advisory; the plane is removed regardless.
        If the plane meets none of the targets, it cuts nothing and
        :class:`WarnGeomSliceMissed` says so; targets that overlap are
        still cut by each other.

        The plane location is given **either** as ``offset`` (signed
        distance from the global origin along the axis) **or** as
        ``point`` (a point the plane passes through) — not both.

        Parameters
        ----------
        target : Tag, str, list, or None
            Entity (or entities) to slice — a raw tag, a label name, or
            a list of either.  ``None`` slices everything the plane
            crosses, governed by ``dim``.  (Renamed from ``solid``; the
            operation is no longer volume-only.)
        axis : {'x', 'y', 'z'}
            Axis the plane is **normal to**.  ``'z'`` slices with
            a horizontal XY-plane, etc.
        offset : float, default 0.0
            Signed distance along the axis from the global origin.
            Mutually exclusive with ``point``.
        point : array-like of 3 floats, optional
            A point the cutting plane passes through.  Only the
            coordinate along ``axis`` matters (the plane is axis-aligned),
            but a full 3-vector is accepted for convenience.  Mutually
            exclusive with a non-zero ``offset``.
        dim : {1, 2, 3, 'all'}, default 'all'
            Which entity dimension to slice.  ``'all'`` (default) slices
            every *maximal* entity in the model — volumes in a solid
            model, surfaces in a shell model, curves in a frame model —
            which collapses to the historical volume-only behaviour for
            solid models.  An explicit ``1`` / ``2`` / ``3`` restricts
            the cut to entities of exactly that dimension.  Bare integer
            targets under ``'all'`` resolve to their highest dimension.
        classify : bool, default False
            When True, returns ``(positive_side, negative_side)``
            classified by the plane's normal direction (the positive
            axis direction).  When False (default), returns all
            fragments as a flat list.
        label : str, optional
            Label applied to every fragment in the registry.
        sync : bool, default True
            Synchronise the OCC kernel after the operation.

        Returns
        -------
        list[Tag]
            All fragment tags (when ``classify=False``).
        tuple[list[Tag], list[Tag]]
            ``(positive_side, negative_side)`` fragments classified
            by which side of the plane each piece's centroid sits on
            (when ``classify=True``).

        Example
        -------
        ::

            # Slice a box at y = 0.5
            box = g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
            pieces = g.model.geometry.slice(box, axis='y', offset=0.5)

            # Slice through a point instead of an offset
            g.model.geometry.slice(box, axis='z', point=(0, 0, 0.5))

            # Slice and classify
            top, bot = g.model.geometry.slice(
                box, axis='z', offset=0.5, classify=True,
            )

            # Slice every shell surface at x = 0
            g.model.geometry.slice(axis='x', offset=0.0, dim=2)
        """
        if dim not in ('all', 1, 2, 3):
            raise ValueError(
                f"dim must be 1, 2, 3, or 'all'; got {dim!r}"
            )
        if point is not None and offset != 0.0:
            raise ValueError(
                "pass either point= or offset=, not both — point gives the "
                "plane location directly; offset gives it relative to the "
                "global origin."
            )

        # Resolve targets BEFORE creating the cutting plane — the plane
        # is itself a dim-2 surface, so a target=None / dim in {2,'all'}
        # collection done afterwards would sweep it up as an operand and
        # fragment the plane against itself.
        obj_dimtags = self._resolve_target_dimtags(target, dim=dim)

        # Build the cutting plane.  point= anchors the plane (offset 0
        # along the normal); otherwise offset= from the global origin.
        if point is not None:
            plane_tag = self.add_axis_cutting_plane(
                axis, offset=0.0, origin=point, sync=False,
            )
        else:
            plane_tag = self.add_axis_cutting_plane(
                axis, offset=offset, sync=False,
            )

        # Read the plane geometry *before* the fragment consumes it.
        normal, plane_point = self._resolve_plane_normal(plane_tag, None)
        missed = not self._meets_axis_plane(
            obj_dimtags, plane_tag, axis, plane_point[_AXIS_IDX[axis]])

        new_dimtags = self._fragment_targets(
            obj_dimtags, plane_tag,
            label=None if classify else label,
            tolerance=tolerance,
        )

        if missed:
            import warnings
            from ._geometry_errors import WarnGeomSliceMissed
            warnings.warn(
                f"slice: the plane {axis} = {float(plane_point[_AXIS_IDX[axis]])} "
                f"meets none of the {len(obj_dimtags)} target(s) and cuts "
                f"none of them. Check offset= or point=.",
                WarnGeomSliceMissed,
                stacklevel=2,
            )

        result: list[Tag] | tuple[list[Tag], list[Tag]]
        if classify:
            above, below = self._classify_fragments(
                new_dimtags, normal, plane_point,
                label_above=label, label_below=label,
            )
            if not missed and (not above or not below):
                import warnings
                from ._geometry_errors import WarnGeomOneSidedCut
                warnings.warn(
                    f"slice: plane produced only one side "
                    f"({len(above)} above, {len(below)} below) — the "
                    f"plane likely sits outside the target's bounding "
                    f"box. Returning the tuple anyway so callers that "
                    f"pattern-match on (above, below) don't crash.",
                    WarnGeomOneSidedCut,
                    stacklevel=2,
                )
            result = ([t for _, t in above], [t for _, t in below])
        else:
            result = [t for _, t in new_dimtags]

        if sync:
            gmsh.model.occ.synchronize()

        self._model._log(
            f"slice(axis={axis!r}, offset={offset}, point={point}, "
            f"dim={dim!r}, classify={classify}) -> "
            f"{len(new_dimtags)} fragment(s)"
        )
        return result

    # ------------------------------------------------------------------
    # Orphan-geometry inspection / cleanup
    # ------------------------------------------------------------------

    def find_orphans(self) -> dict[int, list[int]]:
        """Inspect the model for orphan geometry without modifying it.

        Returns the dimtags that :meth:`remove_orphans` (and
        :meth:`_Boolean.fragment` with ``cleanup_free=True``) would
        reap: dim<=2 entities that bound no registered volume and are
        not user-intentional (not in ``model._metadata``, no label or
        physical group, not a shape of a part).  What
        ``g.model.queries.remove()`` leaves of a part is an orphan.

        Returns
        -------
        dict[int, list[int]]
            ``{0: [...], 1: [...], 2: [...]}`` — orphan tags at every
            dim <= 2.  An empty list at every key means the model is
            clean.
        """
        return sweep_dangling(self._model, dry_run=True)

    def remove_orphans(
        self,
        *,
        dry_run: bool = False,
    ) -> dict[int, list[int]]:
        """Run the orphan sweep manually.

        Identical algorithm to the sweep that
        ``g.model.boolean.fragment(cleanup_free=True)`` runs — exposed
        so callers can clean up after a hand-written OCC operation or
        after pickling / re-loading geometry from a side channel.

        Parameters
        ----------
        dry_run
            When True, behave like :meth:`find_orphans` (no
            modification) but return the same dict shape.

        Returns
        -------
        dict[int, list[int]]
            ``{dim: [tags]}`` — the tags that were (or would be)
            removed.
        """
        return sweep_dangling(self._model, dry_run=dry_run)

    def find_stale_metadata(self) -> list[DimTag]:
        """Return ``model._metadata`` keys whose tag is no longer in OCC.

        **Closed-world inspection.**  Walks only the entries the
        apeGmsh ``add_*`` / boolean / cut / fragment primitives
        recorded — never the live OCC entity list.  By construction
        it cannot false-positive on raw ``gmsh.model.geo.*`` /
        ``gmsh.model.occ.*`` workflows: those workflows don't
        populate ``_metadata`` in the first place, so any key the
        check inspects came from apeGmsh's own code, and a stale key
        means an apeGmsh-managed entity was consumed without a
        matching cleanup.

        Counterpart to :meth:`find_orphans`, which does the full
        open-world scan and so MUST stay opt-in (see
        :meth:`validate_pre_mesh` rationale below).

        Returns
        -------
        list[tuple[int, int]]
            Stale ``(dim, tag)`` keys, in iteration order.  Empty
            list means every registered key still points at a live
            OCC entity.
        """
        # A read diagnostic, not a mutation: synchronize() pushes OCC
        # into the model but changes no content, so this takes the
        # kernel guard rather than the freeze guard.  validate_pre_mesh
        # inherits it through this call, which is why it needs none of
        # its own — and Mesh.generate, its only internal caller, is
        # already frozen upstream.
        from ._compose_errors import raise_if_no_live_kernel
        raise_if_no_live_kernel(
            self._model._parent,
            "g.model.geometry.find_stale_metadata()",
            alternative=(
                "there is nothing to check on a chain-phase session — "
                "the broker snapshot has no OCC entities behind it, so "
                "no _metadata key can be stale"
            ),
        )
        gmsh.model.occ.synchronize()
        live: set[DimTag] = set()
        for d in range(4):
            for _, t in gmsh.model.getEntities(d):
                live.add((d, int(t)))
        return [dt for dt in self._model._metadata if dt not in live]

    def validate_pre_mesh(self, *, strict: bool = False) -> None:
        """Raise :class:`GeometryValidationError` on pre-mesh hazards.

        Two modes, gated by ``strict``:

        - ``strict=False`` (default; what :meth:`Mesh.generate`
          auto-invokes) — runs :meth:`find_stale_metadata` only.
          Closed-world.  Catches the actual leak class the audit was
          chasing: an apeGmsh boolean / cut / fragment op consumed
          an entity without cleaning its ``_metadata`` key.  Cannot
          false-positive on raw-``gmsh.model.geo.*`` workflows
          (they don't populate ``_metadata``).
        - ``strict=True`` (opt-in) — runs :meth:`find_orphans` and
          raises on any orphan dim<=2 entity.  Open-world.  Users
          opt in when they know their build script stays inside the
          apeGmsh facade (``_metadata`` + ``g.labels`` channels);
          raw-gmsh users WILL trip it on legitimate models.

        The split is deliberate: closed-world is the auto-fire mode
        because it cannot punish users for working below the apeGmsh
        facade.  Open-world is opt-in for the same reason.

        Mirrors :meth:`MassesComposite.validate_pre_mesh` /
        :meth:`LoadsComposite.validate_pre_mesh` /
        :meth:`ConstraintsComposite.validate_pre_mesh` (those are
        intrinsically closed-world; the ``strict=False`` default
        here matches the same contract — only inspect what the
        composite itself recorded).
        """
        from ._geometry_errors import GeometryValidationError
        if strict:
            orphans = self.find_orphans()
            offending = {d: ts for d, ts in orphans.items() if ts}
            if offending:
                raise GeometryValidationError(
                    f"geometry carries orphan entities that bound no "
                    f"registered volume: {offending}. Run "
                    f"g.model.geometry.remove_orphans() to sweep them, "
                    f"or call g.model.geometry.find_orphans() to "
                    f"inspect first."
                )
            return
        stale = self.find_stale_metadata()
        if stale:
            raise GeometryValidationError(
                f"model._metadata has stale entries — keys point at "
                f"tags no longer in OCC: {stale}. An apeGmsh boolean "
                f"/ cut / fragment op consumed these entities without "
                f"cleaning their registry entries. Run "
                f"g.model.geometry.remove_orphans() to sweep them "
                f"(which also reaps stale metadata), or file an issue "
                f"naming the operation that produced the leak."
            )
        voids = [
            dt for dt, meta in self._model._metadata.items()
            if meta.get("role") == "void"
        ]
        if voids:
            labels_comp = getattr(self._model._parent, "labels", None)
            names: list[str] = []
            for d, t in voids:
                labs: list[str] = []
                if labels_comp is not None:
                    try:
                        labs = labels_comp.labels_for_entity(int(d), int(t))
                    except Exception:
                        labs = []
                if labs:
                    names.append(repr(labs[0]))
                else:
                    names.append(f"(dim={int(d)}, tag={int(t)})")
            raise GeometryValidationError(
                f"unapplied void tools would mesh as solids: "
                f"{', '.join(names)}. Call g.model.boolean.cut(host, "
                f"tool) or g.model.boolean.apply_voids(host) first."
            )

    # ------------------------------------------------------------------
    # Primitives  (dim = 3 solids)
    # ------------------------------------------------------------------

    def _add_solid(
        self, tag: int, kind: str, desc: str,
        *, label: str | None, sync: bool, as_void: bool = False,
    ) -> Tag:
        """Common tail for every solid primitive: sync, log, register."""
        if sync:
            gmsh.model.occ.synchronize()
        self._model._log(f"{desc} -> tag {tag}")
        return self._model._register(
            3, tag, label, kind, role="void" if as_void else None,
        )

    def _mark_as_void(self, dim: int, tag: int) -> None:
        """Stamp ``role='void'`` on a registered (or just-created) entity."""
        key = (int(dim), int(tag))
        if key not in self._model._metadata:
            self._model._register(int(dim), int(tag), None, "void_tool")
        self._model._metadata[key]["role"] = "void"

    @staticmethod
    def _is_curve_sequence(ref) -> bool:
        """True when *ref* is a list/tuple of curve tags, not a dimtag.

        A 2-tuple whose first element is in ``{0,1,2,3}`` is treated as
        a ``(dim, tag)`` pair — pass two curve tags as a *list*.
        """
        if not isinstance(ref, (list, tuple)) or not ref:
            return False
        if (
            isinstance(ref, tuple)
            and len(ref) == 2
            and isinstance(ref[0], int)
            and not isinstance(ref[0], bool)
            and ref[0] in (0, 1, 2, 3)
            and isinstance(ref[1], int)
            and not isinstance(ref[1], bool)
        ):
            return False
        return all(
            isinstance(x, int) and not isinstance(x, bool) for x in ref
        )

    def add_box(
        self,
        x: float, y: float, z: float,
        dx: float, dy: float, dz: float,
        *,
        label: str | None = None,
        sync : bool       = True,
        as_void: bool     = False,
    ) -> Tag:
        """
        Add an axis-aligned box.

        Parameters
        ----------
        x, y, z       : origin corner
        dx, dy, dz    : extents along X, Y, Z
        as_void : bool
            If True, mark the box as a boolean tool (ADR 0097).  It
            must be subtracted via :meth:`_Boolean.cut` /
            :meth:`_Boolean.apply_voids` before ``generate()``.
        """
        tag = gmsh.model.occ.addBox(x, y, z, dx, dy, dz)
        return self._add_solid(
            tag, 'box', f"add_box(origin=({x},{y},{z}), size=({dx},{dy},{dz}))",
            label=label, sync=sync, as_void=as_void,
        )

    def add_sphere(
        self,
        cx: float, cy: float, cz: float,
        radius: float,
        *,
        label: str | None = None,
        sync : bool       = True,
        as_void: bool     = False,
    ) -> Tag:
        """Add a sphere centred at (cx, cy, cz) with the given radius.

        ``as_void=True`` marks the sphere as a boolean tool (ADR 0097).
        """
        tag = gmsh.model.occ.addSphere(cx, cy, cz, radius)
        return self._add_solid(
            tag, 'sphere', f"add_sphere(centre=({cx},{cy},{cz}), r={radius})",
            label=label, sync=sync, as_void=as_void,
        )

    def add_cylinder(
        self,
        x: float, y: float, z: float,
        dx: float, dy: float, dz: float,
        radius: float,
        *,
        angle: float      = 2 * math.pi,
        label: str | None = None,
        sync : bool       = True,
        as_void: bool     = False,
    ) -> Tag:
        """
        Add a cylinder.

        Parameters
        ----------
        x, y, z    : base-circle centre
        dx, dy, dz : axis direction vector (length = height of cylinder)
        radius     : base radius
        angle      : sweep angle in radians (default 2π = full cylinder)
        as_void : bool
            If True, mark the cylinder as a boolean tool (ADR 0097).
        """
        tag = gmsh.model.occ.addCylinder(x, y, z, dx, dy, dz, radius, angle=angle)
        return self._add_solid(
            tag, 'cylinder',
            f"add_cylinder(base=({x},{y},{z}), axis=({dx},{dy},{dz}), r={radius})",
            label=label, sync=sync, as_void=as_void,
        )

    def add_cone(
        self,
        x: float, y: float, z: float,
        dx: float, dy: float, dz: float,
        r1: float, r2: float,
        *,
        angle: float      = 2 * math.pi,
        label: str | None = None,
        sync : bool       = True,
        as_void: bool     = False,
    ) -> Tag:
        """
        Add a cone / truncated cone.

        Parameters
        ----------
        x, y, z    : base-circle centre
        dx, dy, dz : axis vector
        r1         : base radius
        r2         : top radius (0 = sharp cone)
        angle      : sweep angle in radians
        as_void : bool
            If True, mark the cone as a boolean tool (ADR 0097).
        """
        tag = gmsh.model.occ.addCone(x, y, z, dx, dy, dz, r1, r2, angle=angle)
        return self._add_solid(
            tag, 'cone', f"add_cone(base=({x},{y},{z}), r1={r1}, r2={r2})",
            label=label, sync=sync, as_void=as_void,
        )

    def add_torus(
        self,
        cx: float, cy: float, cz: float,
        r1: float, r2: float,
        *,
        angle: float      = 2 * math.pi,
        label: str | None = None,
        sync : bool       = True,
        as_void: bool     = False,
    ) -> Tag:
        """
        Add a torus.

        Parameters
        ----------
        cx, cy, cz : centre
        r1         : major radius (axis to tube centre)
        r2         : minor radius (tube cross-section)
        angle      : sweep angle in radians
        as_void : bool
            If True, mark the torus as a boolean tool (ADR 0097).
        """
        tag = gmsh.model.occ.addTorus(cx, cy, cz, r1, r2, angle=angle)
        return self._add_solid(
            tag, 'torus', f"add_torus(centre=({cx},{cy},{cz}), R={r1}, r={r2})",
            label=label, sync=sync, as_void=as_void,
        )

    def add_wedge(
        self,
        x: float, y: float, z: float,
        dx: float, dy: float, dz: float,
        ltx: float,
        *,
        label: str | None = None,
        sync : bool       = True,
        as_void: bool     = False,
    ) -> Tag:
        """
        Add a right-angle wedge.

        Parameters
        ----------
        x, y, z    : origin corner
        dx, dy, dz : extents
        ltx        : top X extent (0 = sharp wedge)
        as_void : bool
            If True, mark the wedge as a boolean tool (ADR 0097).
        """
        tag = gmsh.model.occ.addWedge(x, y, z, dx, dy, dz, ltx=ltx)
        return self._add_solid(
            tag, 'wedge',
            f"add_wedge(origin=({x},{y},{z}), size=({dx},{dy},{dz}), ltx={ltx})",
            label=label, sync=sync, as_void=as_void,
        )

    def _resolve_profile_face(self, profile, *, sync: bool) -> Tag:
        """Face tag from an existing surface ref or a closed curve list.

        Curve lists are built with raw OCC (no ``_metadata`` entry) so
        :meth:`sweep` cleanup can delete the construction face without
        leaving a stale registry key.
        """
        if self._is_curve_sequence(profile):
            loop = gmsh.model.occ.addCurveLoop([int(t) for t in profile])
            tag = gmsh.model.occ.addPlaneSurface([loop])
            if sync:
                gmsh.model.occ.synchronize()
            return tag
        return self._resolve_entity_tag(profile, dim=2, what="profile face")

    def add_void_sweep(
        self,
        profile,
        path,
        *,
        label: str | None = None,
        sync : bool       = True,
    ) -> Tag:
        """
        Sweep a profile along a path and mark the solid as a void tool.

        Orchestration over the shipped pipe (ADR 0097) — does not add a
        third sweep.  A list of path curve tags delegates to
        :meth:`sweep` (interior path cleanup).  A wire tag delegates to
        :meth:`_Transforms.sweep`.

        Parameters
        ----------
        profile : surface ref or list of curve tags
            Existing dim-2 face, or a closed curve-tag list (typically
            from :meth:`add_polyline` with ``closed=True``) that is
            promoted to a plane surface.
        path : list of curve tags, or a wire tag
            Sweep trajectory.  Pass a *list* of curve tags from
            :meth:`add_polyline`; a 2-tuple is a dimtag, not two curves.
        label : str, optional
            Label on the resulting volume.
        sync : bool
            Synchronise the OCC kernel after the sweep (default True).

        Returns
        -------
        Tag
            Volume tag of the void tool.  Subtract it with
            :meth:`_Boolean.cut` or :meth:`_Boolean.apply_voids`.
        """
        from ._compose_errors import chain_phase_guard
        chain_phase_guard(
            self._model._parent, "g.model.geometry.add_void_sweep",
        )
        face = self._resolve_profile_face(profile, sync=False)
        if self._is_curve_sequence(path):
            path_curves = [int(t) for t in path]
            out = self.sweep(
                face, path_curves, label=label, cleanup=True, sync=sync,
            )
            volume = out.get("volume")
            if volume is None:
                raise RuntimeError(
                    "add_void_sweep: sweep produced no volume. Check that "
                    "the profile is a closed face roughly perpendicular "
                    "to the start of the path."
                )
            vol_tag = int(volume)
            # sweep(cleanup=True) deletes the path curves; drop their
            # registry keys so validate_pre_mesh does not see them as stale.
            for t in path_curves:
                self._model._metadata.pop((1, t), None)
            if self._is_curve_sequence(profile):
                for t in profile:
                    self._model._metadata.pop((1, int(t)), None)
        else:
            path_tag = self._resolve_entity_tag(path, dim=1, what="sweep path")
            result = self._model.transforms.sweep(
                face, path_tag, dim=2, label=label, sync=sync,
            )
            if not result:
                raise RuntimeError(
                    "add_void_sweep: transforms.sweep returned no entities."
                )
            max_dim = max(d for d, _ in result)
            vols = [int(t) for d, t in result if int(d) == max_dim]
            if len(vols) != 1:
                raise RuntimeError(
                    f"add_void_sweep: expected one dim-{max_dim} survivor, "
                    f"got {vols}."
                )
            vol_tag = vols[0]
        dim = 3
        try:
            gmsh.model.getBoundingBox(3, vol_tag)
        except Exception:
            dim = 2
        self._mark_as_void(dim, vol_tag)
        self._model._log(
            f"add_void_sweep(profile={profile!r}, path={path!r}) -> {vol_tag}"
        )
        return vol_tag

    def add_void_loft(
        self,
        sections: list,
        *,
        make_solid: bool = True,
        make_ruled: bool = False,
        label: str | None = None,
        sync : bool = True,
    ) -> Tag:
        """
        Loft through two or more section polylines and mark the solid
        as a void tool.

        Delegates to :meth:`_Transforms.thru_sections` (ADR 0097).
        When every section is a curve-tag list, sub-curve counts must
        match (fillet the same vertices on every section).

        Parameters
        ----------
        sections : list of curve-tag lists or wire tags
            At least two.  Curve-tag lists typically come from
            :meth:`add_polyline` with ``closed=True``.
        make_solid, make_ruled
            Forwarded to :meth:`_Transforms.thru_sections`.
        label : str, optional
            Label on the highest-dimension survivor.
        sync : bool
            Synchronise the OCC kernel after the loft (default True).

        Returns
        -------
        Tag
            Volume (or surface, if ``make_solid=False``) tag of the
            void tool.
        """
        from ._compose_errors import chain_phase_guard
        chain_phase_guard(
            self._model._parent, "g.model.geometry.add_void_loft",
        )
        if not isinstance(sections, (list, tuple)) or len(sections) < 2:
            raise ValueError(
                "add_void_loft requires at least two sections "
                f"(got {0 if not sections else len(sections)})."
            )
        wires: list[int] = []
        counts: list[int] = []
        for sec in sections:
            if self._is_curve_sequence(sec):
                counts.append(len(sec))
                wires.append(
                    self.add_wire(list(sec), check_closed=True, sync=False)
                )
            else:
                wires.append(
                    self._resolve_entity_tag(sec, dim=1, what="section wire")
                )
        if len(counts) >= 2 and len(set(counts)) > 1:
            raise ValueError(
                f"add_void_loft: section curve counts must match after "
                f"fillet (got {counts}). Apply the same vertex "
                f"fillet/chamfer map to every section."
            )
        result = self._model.transforms.thru_sections(
            wires,
            make_solid=make_solid,
            make_ruled=make_ruled,
            label=label,
            sync=sync,
        )
        if not result:
            raise RuntimeError(
                "add_void_loft: thru_sections returned no entities."
            )
        max_dim = max(int(d) for d, _ in result)
        tags = [int(t) for d, t in result if int(d) == max_dim]
        if len(tags) != 1:
            raise RuntimeError(
                f"add_void_loft: expected one dim-{max_dim} survivor, "
                f"got {tags}."
            )
        self._mark_as_void(max_dim, tags[0])
        self._model._log(
            f"add_void_loft(n_sections={len(sections)}) -> {tags[0]}"
        )
        return tags[0]
