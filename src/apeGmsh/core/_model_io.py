from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import gmsh

from ._helpers import Tag, TagsLike
from ._geometry_errors import WarnGeomHealSkipsSewing, WarnGeomImportHealth
from .Labels import pg_preserved

if TYPE_CHECKING:
    from .Model import Model


# ── CAD-health diagnostics (non-mutating) ────────────────────────────
#: Edge/face "tiny" threshold, relative to the model's bbox diagonal.
#: An edge shorter than ``_REL_TINY · diag`` (or a face below that
#: squared) is flagged as a sliver that commonly defeats meshing /
#: booleans.  Advisory only — never mutates.
_REL_TINY: float = 1e-4

#: Suggested heal tolerance, relative to the bbox diagonal.  Used both
#: by :meth:`_IO.diagnose` (what to print) and by ``heal=True`` /
#: ``heal="auto"`` on import (what to actually pass to ``healShapes``).
#: Conservative — small enough not to merge genuine features, large
#: enough to close the µm-scale gaps typical of exported CAD.
_REL_HEAL: float = 1e-6


def _model_bbox_diag() -> float:
    """Bounding-box diagonal of the whole model, or ``0.0`` when the
    model is empty (``getBoundingBox`` returns non-finite extents)."""
    try:
        xn, yn, zn, xx, yx, zx = gmsh.model.getBoundingBox(-1, -1)
    except Exception:
        return 0.0
    pts = (xn, yn, zn, xx, yx, zx)
    if not all(math.isfinite(v) for v in pts):
        return 0.0
    return math.dist((xn, yn, zn), (xx, yx, zx))


def _free_curves_and_points() -> list[tuple[int, int]]:
    """Curves and points that bound nothing higher (beam / column
    lines, reference points)."""
    return [
        (d, t)
        for d in (1, 0)
        for _, t in gmsh.model.getEntities(d)
        if len(gmsh.model.getAdjacencies(d, t)[0]) == 0
    ]


def _top_level_entities(
    dimtags: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """The entities of ``dimtags`` that bound nothing higher, once each,
    in order: a CAD import's shapes (volumes, faces of a shell, free
    beam / column curves) without their sub-entities."""
    seen: set[tuple[int, int]] = set()
    top: list[tuple[int, int]] = []
    for d, t in dimtags:
        if (d, t) in seen:
            continue
        seen.add((d, t))
        if d == 3 or len(gmsh.model.getAdjacencies(d, t)[0]) == 0:
            top.append((d, t))
    return top


def _suggested_heal_tolerance(diag: float) -> float:
    """Scale-aware heal tolerance for a model whose bbox diagonal is
    ``diag``.  Falls back to the legacy absolute ``1e-8`` for an empty
    / zero-extent model."""
    return _REL_HEAL * diag if diag > 0 else 1e-8


@dataclass(frozen=True)
class ImportHealth:
    """Non-mutating health report for imported / current CAD geometry.

    Returned by :meth:`_IO.diagnose`.  Carries the per-dimension entity
    counts, the sliver tallies, the model scale, and a suggested
    ``heal=`` tolerance — but never changes the geometry.
    """

    dim_counts: dict[int, int]
    highest_dim: int
    bbox_diag: float
    short_edges: tuple[int, ...]
    tiny_faces: tuple[int, ...]
    suggested_tolerance: float

    @property
    def n_solids(self) -> int:
        return self.dim_counts.get(3, 0)

    @property
    def is_suspect(self) -> bool:
        """True when slivers are present (the unambiguous dirty-CAD
        signal).  A surface-only import (``highest_dim < 3``) is *not*
        treated as suspect on its own — shell models import that way on
        purpose — so the advisory does not false-positive on them."""
        return bool(self.short_edges or self.tiny_faces)

    def advisory(self) -> str:
        return (
            f"imported geometry: {self.n_solids} solid(s), "
            f"{len(self.short_edges)} edge(s) shorter than "
            f"{_REL_TINY:.0e}·diag, {len(self.tiny_faces)} tiny face(s). "
            f"Slivers commonly defeat meshing / booleans — re-import "
            f"with heal='auto' (≈ {self.suggested_tolerance:.2e}) or "
            f"dedupe=True, or call g.model.io.diagnose() to inspect."
        )

    def __str__(self) -> str:
        return (
            f"ImportHealth(solids={self.n_solids}, "
            f"dims={self.dim_counts}, highest_dim={self.highest_dim}, "
            f"short_edges={len(self.short_edges)}, "
            f"tiny_faces={len(self.tiny_faces)}, "
            f"bbox_diag={self.bbox_diag:.4g}, "
            f"suggested_tolerance={self.suggested_tolerance:.2e})"
        )


def _compute_health() -> ImportHealth:
    """Scan the current model (non-mutating) and build an
    :class:`ImportHealth`.  Sub-entities are read straight from gmsh,
    so the sliver tallies work even when the import used
    ``highest_dim_only=True`` (the solids' boundary edges/faces still
    live in the OCC kernel)."""
    counts = {d: len(gmsh.model.getEntities(d)) for d in range(4)}
    highest = max((d for d in range(4) if counts[d]), default=-1)
    diag = _model_bbox_diag()
    short_edges: list[int] = []
    tiny_faces: list[int] = []
    if diag > 0:
        edge_tol = _REL_TINY * diag
        face_tol = edge_tol * edge_tol
        for _, t in gmsh.model.getEntities(1):
            try:
                length = gmsh.model.occ.getMass(1, t)
            except Exception:
                continue  # degenerate edge — advisory scan skips it
            if 0.0 < length < edge_tol:
                short_edges.append(int(t))
        for _, t in gmsh.model.getEntities(2):
            try:
                area = gmsh.model.occ.getMass(2, t)
            except Exception:
                continue
            if 0.0 < area < face_tol:
                tiny_faces.append(int(t))
    return ImportHealth(
        dim_counts=counts,
        highest_dim=highest,
        bbox_diag=diag,
        short_edges=tuple(short_edges),
        tiny_faces=tuple(tiny_faces),
        suggested_tolerance=_suggested_heal_tolerance(diag),
    )


class WarnDxfLayerMismatch(UserWarning):
    """Advisory: :meth:`_IO.load_dxf` could not map every DXF curve to
    exactly one layer after OCC's duplicate removal (#1532).

    Three cases, one warning each: a DXF curve that left no curve in the
    model (its layer PG is short one curve, or absent when the layer
    lost every curve); a surviving curve that descends from entities on
    several layers (drawn twice, or overlapping, on two layers: the curve
    joins every such layer PG); and a curve whose origin is unknown (it
    joins the ``_unmatched`` PG).  The geometry itself is imported
    either way, so this is a warning and not an error: raising here would
    leave the OCC writes already made in the model with no layer PGs at
    all.

    Subclass of :class:`UserWarning` so it can be silenced with
    ``warnings.simplefilter('ignore', WarnDxfLayerMismatch)``.
    """


class WarnDxfEntitySkipped(UserWarning):
    """Advisory: the DXF holds entities :meth:`_IO.load_dxf` did not
    import (#3487).

    One warning per entity kind, naming the kind, how many and their
    layers.  Annotation and block references (:data:`_DXF_ANNOTATION`)
    share a single warning.

    Subclass of :class:`UserWarning` so it can be silenced with
    ``warnings.simplefilter('ignore', WarnDxfEntitySkipped)``.
    """


class WarnDxfFarFromOrigin(UserWarning):
    """Advisory: after :meth:`_IO.load_dxf` the model reaches so far from
    the origin that OCC may leave crossing curves unjoined (#3487).

    The limit is :data:`_MAX_COORDINATE`.  The curves themselves are
    placed as well as a double allows; what is unreliable is the merge
    that splits them where they meet.

    Subclass of :class:`UserWarning` so it can be silenced with
    ``warnings.simplefilter('ignore', WarnDxfFarFromOrigin)``.
    """


#: DXF entity types that carry no geometry of their own to import, or
#: refer to a block.  ``load_dxf`` reports them in one summary warning.
_DXF_ANNOTATION: frozenset[str] = frozenset({
    'TEXT', 'MTEXT', 'ATTDEF', 'ATTRIB', 'DIMENSION', 'ARC_DIMENSION',
    'LARGE_RADIAL_DIMENSION', 'LEADER', 'MULTILEADER', 'MLEADER',
    'TOLERANCE', 'HATCH', 'MPOLYGON', 'INSERT', 'ACAD_TABLE', 'SHAPE',
    'IMAGE', 'WIPEOUT', 'PDFUNDERLAY', 'DWFUNDERLAY', 'DGNUNDERLAY',
    'OLEFRAME', 'OLE2FRAME', 'VIEWPORT', 'LIGHT', 'SUN',
})

#: A bulge below this is a straight segment, as in ezdxf: the arc leaves
#: its chord by under 5e-7 of the chord's length.
_MIN_BULGE: float = 1e-6

#: Largest radius at which a bulge becomes an OCC circle.  OCC wants the
#: ends of an edge within 1e-7 of its curve, whatever the drawing's unit,
#: and a double no longer places a circle that well from about 2e8.  A
#: nearly straight segment (radius chord / (4 bulge)) gets there.
_MAX_CIRCLE_RADIUS: float = 1e8

#: Largest coordinate at which rounding to a double (half a unit in the
#: last place) stays within OCC's 1e-7.  Farther out, as in a plan in UTM
#: millimetres, the merge misses some crossings and reports none of them.
_MAX_COORDINATE: float = 2.0 ** 30

_Point3 = tuple[float, float, float]


class _DXFImporter:
    """Encapsulates the DXF -> OCC geometry conversion pipeline.

    Owns point deduplication, per-entity-type conversion, and
    post-dedup layer rebuilding.  Instantiated by :meth:`_IO.load_dxf`.
    """

    def __init__(self, model: "Model", tol: float) -> None:
        self._model = model
        self._tol = tol
        self._pt_cache: dict[tuple[int, int, int], Tag] = {}
        self._pt_xyz: dict[Tag, _Point3] = {}
        #: ``(layer, tag)`` of every curve a converter created.
        self._records: list[tuple[str, Tag]] = []
        #: ``{kind: {layer: count}}`` of the entities not imported.
        self._skipped: dict[str, dict[str, int]] = {}
        self._pt_to_layer: dict[tuple[int, int, int], str] = {}

    # -- helpers ----------------------------------------------------------

    def _point_key(self, x: float, y: float, z: float) -> tuple[int, int, int]:
        inv = 1.0 / self._tol
        return (round(x * inv), round(y * inv), round(z * inv))

    def _get_or_add_point(self, x: float, y: float, z: float) -> Tag:
        key = self._point_key(x, y, z)
        if key in self._pt_cache:
            return self._pt_cache[key]
        tag = gmsh.model.occ.addPoint(x, y, z)
        self._pt_cache[key] = tag
        self._pt_xyz[tag] = (x, y, z)
        self._model._register(0, tag, None, 'dxf_point')
        return tag

    def _skip(self, kind: str, entity) -> None:
        per_layer = self._skipped.setdefault(kind, {})
        layer = entity.dxf.layer
        per_layer[layer] = per_layer.get(layer, 0) + 1

    @staticmethod
    def _ocs_axes(ocs) -> dict[str, list[float]]:
        """The ``zAxis`` / ``xAxis`` arguments that place an
        ``addCircle`` in *ocs*; none when it is the world system."""
        if not ocs.transform:
            return {}
        return {'zAxis': list(ocs.uz), 'xAxis': list(ocs.ux)}

    def _add_bulge_arc(
        self, p1: Tag, p2: Tag, bulge: float, normal: _Point3,
    ) -> Tag:
        """The arc of a polyline segment, from *p1* to *p2* about
        *normal*: a circle, or where OCC cannot build one the same arc as
        a rational B-spline, whose ends are the points themselves."""
        # From the points, not the vertices they stand for: the tolerance
        # may have moved them, by more than a flat arc leaves its chord.
        a, b = self._pt_xyz[p1], self._pt_xyz[p2]
        chord = [v - u for u, v in zip(a, b)]
        right = [
            chord[1] * normal[2] - chord[2] * normal[1],
            chord[2] * normal[0] - chord[0] * normal[2],
            chord[0] * normal[1] - chord[1] * normal[0],
        ]
        half = [0.5 * (u + v) for u, v in zip(a, b)]
        # The bulge is the tangent of a quarter of the arc's angle,
        # positive counter-clockwise: the arc's midpoint is half the
        # bulge times the chord to the right of it.
        mid = [h + 0.5 * bulge * w for h, w in zip(half, right)]
        square = 1.0 + bulge * bulge
        radius = math.hypot(*chord) * square / (4.0 * abs(bulge))
        occ = gmsh.model.occ
        scaffold = [occ.addPoint(*mid)]
        tag: Tag | None = None
        if radius <= _MAX_CIRCLE_RADIUS:
            try:
                tag = occ.addCircleArc(p1, scaffold[0], p2, center=False)
            except Exception:
                # Coordinates from about 1e9 (UTM in millimetres) round
                # by more than the 1e-7 too, so OCC refuses some circles.
                pass
        if tag is None and abs(bulge) < 0.5:
            # One quadratic span.  The tangents at the ends meet
            # bulge / (1 - bulge^2) chords to the right of the chord's
            # middle; the weight there is the cosine of half the arc's
            # angle.  Not two spans for every arc: OCC's merge misses a
            # line that crosses a flat one at the joint between them.
            rest = 1.0 - bulge * bulge
            scaffold.append(occ.addPoint(
                *(h + bulge / rest * w for h, w in zip(half, right))))
            tag = occ.addBSpline(
                [p1, scaffold[1], p2],
                degree=2, weights=[1.0, rest / square, 1.0],
                knots=[0.0, 1.0], multiplicities=[3, 3],
            )
        elif tag is None:
            # Near a half circle and past it those tangents meet far away
            # or not at all: one span per half.  The tangents at a half's
            # ends meet on the line through the midpoint parallel to the
            # chord, (1 + bulge^2) / 4 chords from it; the weight there
            # is the cosine of a quarter of the arc's angle.
            for k in (-0.25 * square, 0.25 * square):
                scaffold.append(
                    occ.addPoint(*(m + k * c for m, c in zip(mid, chord))))
            w = 1.0 / math.sqrt(square)
            tag = occ.addBSpline(
                [p1, scaffold[1], scaffold[0], scaffold[2], p2],
                degree=2, weights=[1.0, w, 1.0, w, 1.0],
                knots=[0.0, 0.5, 1.0], multiplicities=[3, 2, 3],
            )
        occ.remove([(0, p) for p in scaffold])
        return tag

    # -- per-entity-type converters ---------------------------------------
    #
    # LINE, POINT, SPLINE, ELLIPSE and 3-D POLYLINE hold world
    # coordinates.  ARC, CIRCLE, LWPOLYLINE and 2-D POLYLINE hold
    # coordinates of the object coordinate system (OCS) their extrusion
    # vector defines; ``entity.ocs()`` maps them to the world.

    def _convert_point(self, entity) -> None:
        pt = entity.dxf.location
        self._get_or_add_point(pt.x, pt.y, pt.z)
        self._pt_to_layer[self._point_key(pt.x, pt.y, pt.z)] = entity.dxf.layer

    def _convert_line(self, entity) -> None:
        s, e = entity.dxf.start, entity.dxf.end
        p1 = self._get_or_add_point(s.x, s.y, s.z)
        p2 = self._get_or_add_point(e.x, e.y, e.z)
        self._records.append((entity.dxf.layer, gmsh.model.occ.addLine(p1, p2)))

    def _convert_arc(self, entity) -> None:
        ocs = entity.ocs()
        c = ocs.to_wcs(entity.dxf.center)
        a1 = math.radians(entity.dxf.start_angle)
        a2 = math.radians(entity.dxf.end_angle)
        if a2 <= a1:
            a2 += 2.0 * math.pi
        tag = gmsh.model.occ.addCircle(
            c.x, c.y, c.z, entity.dxf.radius, angle1=a1, angle2=a2,
            **self._ocs_axes(ocs),
        )
        self._records.append((entity.dxf.layer, tag))

    def _convert_circle(self, entity) -> None:
        ocs = entity.ocs()
        c = ocs.to_wcs(entity.dxf.center)
        tag = gmsh.model.occ.addCircle(
            c.x, c.y, c.z, entity.dxf.radius, **self._ocs_axes(ocs),
        )
        self._records.append((entity.dxf.layer, tag))

    def _convert_ellipse(self, entity) -> None:
        try:
            tool = entity.construction_tool()
        except ValueError:  # ezdxf: a major axis of zero length
            self._skip("ELLIPSE (invalid definition)", entity)
            return
        span = tool.param_span
        if span < 1e-9:
            self._skip("ELLIPSE (zero length)", entity)
            return
        full = math.isclose(span, 2.0 * math.pi, abs_tol=1e-9)
        if tool.ratio < 0 and not full:
            # ezdxf itself places such an arc on either half, depending
            # on the call.
            self._skip("ELLIPSE (arc with a negative axis ratio)", entity)
            return
        major = tool.major_axis
        c = tool.center
        r1 = major.magnitude
        try:
            tag = gmsh.model.occ.addEllipse(
                c.x, c.y, c.z, r1, r1 * abs(tool.ratio),
                angle1=tool.start_param, angle2=tool.start_param + span,
                zAxis=list(tool.extrusion), xAxis=list(major),
            )
        except Exception:  # an axis ratio of 0, or above 1
            self._skip("ELLIPSE (invalid definition)", entity)
            return
        self._records.append((entity.dxf.layer, tag))

    def _convert_polyline(self, entity) -> None:
        # Vertices in world coordinates, and the bulge of the segment
        # that starts at each.
        vertices: list[_Point3]
        if entity.dxftype() == 'LWPOLYLINE':
            # A lightweight polyline is planar: 2-D vertices at one
            # elevation.
            z = float(entity.dxf.elevation)
            raw = entity.get_points(format='xyb')
            local = [(x, y, z) for x, y, _ in raw]
            bulges = [b for _, _, b in raw]
            closed = entity.closed
            planar = True
        else:
            if entity.is_polygon_mesh or entity.is_poly_face_mesh:
                self._skip("POLYLINE (mesh)", entity)
                return
            planar = entity.is_2d_polyline
            # The elevation of a 2-D polyline overrides its vertices' z.
            z = float(entity.dxf.elevation.z) if planar else 0.0
            local = [
                (v.dxf.location.x, v.dxf.location.y, z or v.dxf.location.z)
                for v in entity.vertices
            ]
            bulges = [v.dxf.bulge if planar else 0.0 for v in entity.vertices]
            closed = entity.is_closed
        bulges = [b if abs(b) >= _MIN_BULGE else 0.0 for b in bulges]
        ocs = entity.ocs() if planar else None

        def to_wcs(p: _Point3) -> _Point3:
            if ocs is None or not ocs.transform:
                return p
            w = ocs.to_wcs(p)
            return (w.x, w.y, w.z)

        normal: _Point3 = (0.0, 0.0, 1.0)
        if ocs is not None and ocs.transform:
            normal = (ocs.uz.x, ocs.uz.y, ocs.uz.z)
        vertices = [to_wcs(p) for p in local]
        pts = [self._get_or_add_point(*v) for v in vertices]

        n = len(pts)
        segments = [(i, i + 1) for i in range(n - 1)]
        # Two vertices close only when a bulge keeps the way back off
        # the way out.
        if closed and (n > 2 or (n == 2 and any(bulges))):
            segments.append((n - 1, 0))

        for i, j in segments:
            # A segment of zero length has no arc; addLine refuses it.
            if bulges[i] and pts[i] != pts[j]:
                tag = self._add_bulge_arc(pts[i], pts[j], bulges[i], normal)
            else:
                tag = gmsh.model.occ.addLine(pts[i], pts[j])
            self._records.append((entity.dxf.layer, tag))

    def _convert_spline(self, entity) -> None:
        by_fit_points = entity.control_point_count() == 0
        if by_fit_points:
            # ezdxf interpolates fit points as CAD does (cubic, chord
            # parameters, the given end tangents or free ends).  It does
            # not close the curve smoothly, nor use a lone tangent.
            if entity.closed:
                self._skip("SPLINE (closed, given by fit points only)", entity)
                return
            if entity.dxf.hasattr("start_tangent") != entity.dxf.hasattr("end_tangent"):
                self._skip("SPLINE (fit points with one end tangent)", entity)
                return
        try:
            tool = entity.construction_tool()
            degree = tool.degree
            knots = [float(k) for k in tool.knots()]
            if knots != sorted(knots):
                raise ValueError("a knot is less than the one before it")
            cps: list[_Point3] = [(p.x, p.y, p.z) for p in tool.control_points]
            # The curve runs over [knots[degree], knots[-degree - 1]].  A
            # clamped one starts and ends at its end control points.
            clamped = knots[0] == knots[degree] and knots[-1] == knots[-degree - 1]
            start, end = (
                (cps[0], cps[-1]) if clamped
                else (tuple(tool.point(knots[degree])),
                      tuple(tool.point(knots[-degree - 1])))
            )
        except (ArithmeticError, LookupError, ValueError):
            # ezdxf refuses too few points or a wrong knot or weight
            # count; it divides by zero on a fit point given twice in a
            # row and on some repeated knots.
            self._skip("SPLINE (invalid definition)", entity)
            return
        returns = self._point_key(*start) == self._point_key(*end)
        if entity.closed and not returns:
            self._skip("SPLINE (closed, but its ends do not meet)", entity)
            return
        if clamped and returns:
            cps[-1] = cps[0]

        # A clamped open spline shares its end points with the other
        # curves.  The rest are scaffolding: they are not in the drawing,
        # and OCC gives a closed or unclamped curve its own end vertices.
        shared = {0, len(cps) - 1} if clamped and not returns else set()
        fresh = [i for i in shared if self._point_key(*cps[i]) not in self._pt_cache]
        pts = [
            self._get_or_add_point(*p) if i in shared else gmsh.model.occ.addPoint(*p)
            for i, p in enumerate(cps)
        ]
        distinct = sorted(set(knots))
        scaffold = [(0, p) for i, p in enumerate(pts) if i not in shared]
        try:
            tag = gmsh.model.occ.addBSpline(
                pts, degree=degree, weights=[float(w) for w in tool.weights()],
                knots=distinct, multiplicities=[knots.count(k) for k in distinct],
            )
        except Exception:
            # gmsh or OCC refuses the numbers (a weight of zero, an inner
            # knot repeated more than degree times).  Nothing of the
            # spline may stay behind.
            for i in fresh:
                del self._pt_cache[self._point_key(*cps[i])]
            gmsh.model.occ.remove(scaffold + [(0, pts[i]) for i in fresh])
            self._skip("SPLINE (invalid definition)", entity)
            return
        gmsh.model.occ.remove(scaffold)
        self._records.append((entity.dxf.layer, tag))

    # -- dispatch table ---------------------------------------------------

    _CONVERTERS: dict[str, str] = {
        'POINT': '_convert_point',
        'LINE': '_convert_line',
        'ARC': '_convert_arc',
        'CIRCLE': '_convert_circle',
        'ELLIPSE': '_convert_ellipse',
        'LWPOLYLINE': '_convert_polyline',
        'POLYLINE': '_convert_polyline',
        'SPLINE': '_convert_spline',
    }

    # -- main entry point -------------------------------------------------

    def run(
        self,
        file_path: Path,
        create_physical_groups: bool,
        sync: bool,
    ) -> dict[str, dict[int, list[Tag]]]:
        try:
            import ezdxf
        except ImportError:
            raise ImportError(
                "ezdxf is required for DXF import.  "
                "Install it with:  pip install ezdxf"
            )

        if not file_path.exists():
            raise FileNotFoundError(f"DXF file not found: {file_path}")

        doc = ezdxf.readfile(str(file_path))
        msp = doc.modelspace()

        # Refuse a layer name the layer PGs cannot take before any
        # gmsh write, so a refused load imports nothing.  The set holds
        # every name _rebuild_layers can produce: the file's layers,
        # plus ``_unmatched`` for a curve of unknown origin.
        if create_physical_groups:
            self._refuse_layer_pg_names({
                entity.dxf.layer for entity in msp
                if entity.dxftype() in self._CONVERTERS
            } | {"_unmatched"})

        # Both lists: the kernel's may be ahead of the last synchronize,
        # and an imported mesh is in the model's only.
        before = {
            dt for dt in gmsh.model.occ.getEntities() + gmsh.model.getEntities()
            if dt[0] < 2
        }

        # Convert entities
        for entity in msp:
            etype = entity.dxftype()
            method_name = self._CONVERTERS.get(etype)
            if method_name:
                getattr(self, method_name)(entity)
            else:
                self._skip(etype, entity)

        reach = self._reach()

        # Merge duplicates & synchronise, then rebuild the layer mapping
        # from the surviving entities
        layers = self._rebuild_layers(before, self._merge_duplicates())

        if create_physical_groups:
            # Through g.physical.add, never a raw addPhysicalGroup: add()
            # upserts a name that exists at this dim, where gmsh would
            # leave a second same-named PG unnamed.
            physical = self._model._parent.physical
            for layer_name, dim_tags in layers.items():
                for dim, tags in dim_tags.items():
                    if tags:
                        physical.add(dim, tags, name=layer_name)

        layer_summary = {
            name: {d: len(ts) for d, ts in ents.items()}
            for name, ents in layers.items()
        }
        self._model._log(f"loaded DXF <- {file_path.name}  layers={layer_summary}")
        self._warn_skipped()
        self._warn_far(reach)
        return layers

    def _refuse_layer_pg_names(self, names: set[str]) -> None:
        """Raise if a layer PG cannot take one of *names* (#1364).

        Layer PGs hold curves (``_rebuild_layers`` maps dim 1 only).
        A name with the reserved label prefix, or one a PG holds at
        another dim, is refused; ``g.physical.add`` would refuse the
        latter too, but only after earlier layers had been written.
        """
        # Lazy: keeps the eager core -> _kernel import graph unchanged
        # (tests/test_import_dag_polarity.py).
        from apeGmsh._kernel._label_prefix import LABEL_PREFIX, is_label_pg
        reserved = sorted(n for n in names if is_label_pg(n))
        if reserved:
            raise ValueError(
                f"load_dxf: layer name(s) {reserved} start with the "
                f"reserved {LABEL_PREFIX!r} prefix.  Rename the layer(s), "
                f"or pass create_physical_groups=False."
            )
        physical = self._model._parent.physical
        held = sorted(
            (n, d) for n in names for d in (0, 2, 3)
            if physical.get_tag(d, n) is not None
        )
        if held:
            raise ValueError(
                f"load_dxf: layer physical groups are curves (dim=1), but "
                f"(name, dim) {held} already name physical groups at "
                f"another dim.  A physical-group name maps to one "
                f"dimension: rename the layer(s) or those groups, or pass "
                f"create_physical_groups=False."
            )

    def _reach(self) -> float:
        """Largest coordinate, in size, of the curves about to be merged:
        the model's own too, but 0 when the drawing added none."""
        occ = gmsh.model.occ
        curves = occ.getEntities(1) if self._records else []
        return max(
            (abs(v) for dt in curves for v in occ.getBoundingBox(*dt)),
            default=0.0,
        )

    @staticmethod
    def _merge_duplicates() -> dict[Tag, list[Tag]] | None:
        """Merge coincident entities and split curves where they meet.

        The same operation as ``gmsh.model.occ.removeAllDuplicates``
        (fragment every entity of the highest dimension), which does not
        say what became of each entity.  The fragment does, so layers and
        the physical groups already in the model follow their curves.

        Returns ``{curve: [curves it became]}``, or ``None`` when the
        model holds surfaces or volumes: gmsh then fragments those only,
        and curves that bound none of them keep their tags.
        """
        occ = gmsh.model.occ
        top = max((dim for dim, _ in occ.getEntities()), default=0)
        inputs = occ.getEntities(top)
        with pg_preserved() as pg:
            images = [[dt] for dt in inputs]
            if len(inputs) > 1:  # gmsh fragments nothing below two entities
                result, images = occ.fragment(inputs, [])
                pg.set_result(inputs, images, result=result)
            occ.synchronize()
        if top > 1:
            return None
        return {
            tag: [t for d, t in new if d == 1]
            for (dim, tag), new in zip(inputs, images) if dim == 1
        }

    def _rebuild_layers(
        self,
        before: set[tuple[int, int]],
        images: dict[Tag, list[Tag]] | None,
    ) -> dict[str, dict[int, list[Tag]]]:
        """Map every curve this import left in the model to the layer(s)
        of the DXF entities it came from.

        *before* holds the curves and points that were in the model
        before the import; they, and their pieces, are in no layer.
        *images* is :meth:`_merge_duplicates`'s answer.
        """
        live = {(int(d), int(t)) for d, t in gmsh.model.getEntities()}
        meta = self._model._metadata

        parents: dict[Tag, set[str]] = {}
        unknown: list[Tag] = []
        lost: dict[str, int] = {}
        for layer, tag in self._records:
            pieces = [
                t for t in ([tag] if images is None else images.get(tag, []))
                if (1, t) in live
            ]
            for t in pieces:
                parents.setdefault(t, set()).add(layer)
            if not pieces:
                lost[layer] = lost.get(layer, 0) + 1

        # A curve that was in the model keeps its registration; so do its
        # pieces.  All old keys go first: OCC reuses freed tags.
        prior: set[Tag] = set()
        inherited: dict[tuple[int, int], dict] = {}
        for tag in (t for d, t in before if d == 1 and images is not None):
            old_meta = meta.pop((1, tag), None)
            for t in images.get(tag, [tag]):
                prior.add(t)
                if old_meta is not None:
                    inherited[(1, t)] = old_meta
        meta.update(inherited)

        if images is not None:
            for d, t in live:
                if d == 1 and t not in parents and t not in prior:
                    parents[t] = {"_unmatched"}
                    unknown.append(t)

        layers: dict[str, dict[int, list[Tag]]] = {}
        multi_layer: list[tuple[Tag, list[str]]] = []
        for tag in sorted(parents):
            names = sorted(parents[tag])
            if len(names) > 1:
                multi_layer.append((tag, names))
            self._model._register(1, tag, None, 'dxf')
            for name in names:
                layers.setdefault(name, {}).setdefault(1, []).append(tag)
        for dim, tag in sorted(live - before):
            if dim == 0:
                self._model._register(dim, tag, None, 'dxf_point')
        # The merge renumbers points and curves: a key whose tag is gone
        # would fail the check ``generate()`` runs.
        for dt in [dt for dt in meta if dt[0] < 2 and dt not in live]:
            del meta[dt]

        self._warn_mismatches(lost, multi_layer, sorted(unknown), layers)
        return layers

    def _warn_mismatches(
        self,
        lost: dict[str, int],
        multi_layer: list[tuple[Tag, list[str]]],
        unknown: list[Tag],
        layers: dict[str, dict[int, list[Tag]]],
    ) -> None:
        if lost:
            empty = sorted(name for name in lost if name not in layers)
            warnings.warn(WarnDxfLayerMismatch(
                f"load_dxf: {sum(lost.values())} DXF curve(s) left no curve "
                f"in the model, per layer {lost}; layer(s) {empty} matched "
                f"nothing and get no physical group."
            ), stacklevel=5)
        if unknown:  # not ``layers``: a drawing may name a layer that way
            warnings.warn(WarnDxfLayerMismatch(
                f"load_dxf: curve(s) {unknown} descend from "
                f"no DXF entity and from no curve that was in the model; "
                f"they are in the '_unmatched' group."
            ), stacklevel=5)
        if multi_layer:
            shown = ", ".join(f"curve {t} -> {names}" for t, names in multi_layer[:5])
            more = f" (+{len(multi_layer) - 5} more)" if len(multi_layer) > 5 else ""
            warnings.warn(WarnDxfLayerMismatch(
                f"load_dxf: {len(multi_layer)} imported curve(s) match DXF "
                f"entities on several layers (duplicates drawn on more than "
                f"one layer); each joins every such layer group: {shown}{more}."
            ), stacklevel=5)

    def _warn_far(self, reach: float) -> None:
        if reach > _MAX_COORDINATE:
            warnings.warn(WarnDxfFarFromOrigin(
                f"load_dxf: the curves reach coordinate {reach:.4g}.  Past "
                f"{_MAX_COORDINATE:.4g} drawing units a double cannot hold "
                f"the 1e-7 OCC works to, so curves that cross or meet may "
                f"be left unjoined, sharing no node.  Move the drawing near "
                f"the origin, or draw it in a larger unit, and import again."
            ), stacklevel=4)

    def _warn_skipped(self) -> None:
        annotation: list[str] = []
        annotation_layers: set[str] = set()
        for kind, per_layer in sorted(self._skipped.items()):
            count = sum(per_layer.values())
            if kind in _DXF_ANNOTATION:
                annotation.append(f"{count} {kind}")
                annotation_layers.update(per_layer)
                continue
            warnings.warn(WarnDxfEntitySkipped(
                f"load_dxf: {count} {kind} not imported, per layer "
                f"{per_layer}.  load_dxf cannot convert this kind; redraw "
                f"it as lines, arcs or polylines if it is part of the model."
            ), stacklevel=4)
        if annotation:
            warnings.warn(WarnDxfEntitySkipped(
                f"load_dxf: annotation and block references not imported: "
                f"{', '.join(annotation)}, on layer(s) "
                f"{sorted(annotation_layers)}.  Explode an INSERT in the CAD "
                f"tool if its block holds geometry of the model."
            ), stacklevel=4)


class _IO:
    """IO sub-composite — import/export IGES, STEP, DXF, MSH."""

    # The importers mutate the model and carry the freeze guard.  The
    # exporters only read it out, so they take the kernel guard and
    # stay legal on a live post-extraction session, which still has a
    # model worth writing.
    _H5_ALTERNATIVE = (
        "g.save(path) to persist the chain-phase model as model.h5; to "
        "emit a CAD/mesh file, run the export in the source session "
        "that still owns the gmsh geometry"
    )

    def __init__(self, model: "Model") -> None:
        self._model = model

    def _require_kernel(self, verb: str) -> None:
        """Refuse an export that would read the absent gmsh kernel."""
        from ._compose_errors import raise_if_no_live_kernel
        raise_if_no_live_kernel(
            self._model._parent, verb, alternative=self._H5_ALTERNATIVE,
        )

    # ------------------------------------------------------------------
    # IO
    # ------------------------------------------------------------------

    def _import_shapes(
        self,
        file_path      : Path,
        kind           : str,
        highest_dim_only: bool,
        sync           : bool,
        heal           : bool | float | str = False,
        dedupe         : bool | float = False,
        fuse           : bool = False,
        label          : str | None = None,
    ) -> dict[int, list[Tag]]:
        """
        Core import helper shared by ``load_iges``, ``load_step`` and
        ``load_brep``.

        Calls ``gmsh.model.occ.importShapes``, captures the returned
        (dim, tag) pairs, registers every imported entity, and returns a
        dimension-indexed dict so callers can address entities immediately.

        Order of operations when optional steps are enabled:
        ``import -> heal -> dedupe -> fuse -> label``.

        Returns
        -------
        dict[int, list[Tag]]
            ``{dim: [tag, ...]}`` — e.g. ``{3: [1, 2], 2: [5, 6, 7]}``
        """
        will_mutate = bool(heal) or bool(dedupe)

        # Snapshot pre-existing entities so we can re-derive the
        # "imported set" even after heal/dedupe rewrite the kernel.
        snapshot: dict[int, set[Tag]] = (
            {
                d: {t for _, t in gmsh.model.getEntities(d)}
                for d in range(4)
            }
            if will_mutate else {}
        )

        raw: list[tuple[int, int]] = gmsh.model.occ.importShapes(
            str(file_path),
            highestDimOnly=highest_dim_only,
        )
        if sync or will_mutate:
            gmsh.model.occ.synchronize()

        # Defer label until after optional fuse — fuse consumes its
        # inputs and re-labels the survivor, so pre-labeling would
        # orphan the PG.
        for dim, tag in raw:
            self._model._register(dim, tag, None, kind)

        heal_tol: float | None = None
        if heal:
            # ``heal=True`` / ``heal="auto"`` derive a scale-aware
            # tolerance from the model bbox (a fixed 1e-8 is meaningless
            # across unit systems); an explicit float overrides.
            if heal is True or heal == "auto":
                heal_tol = _suggested_heal_tolerance(_model_bbox_diag())
            else:
                heal_tol = float(heal)
            if raw:
                # The shapes only: OCC heals a list one entity at a
                # time, so re-healing every sub-entity is slow and adds
                # nothing.
                self.heal_shapes(
                    _top_level_entities(list(raw)),
                    tolerance=heal_tol, sync=True,
                )

        if dedupe:
            dedupe_tol = None if dedupe is True else float(dedupe)
            self._model._parent.queries.remove_duplicates(
                tolerance=dedupe_tol, sync=True,
            )

        # Re-derive the surviving imported set.
        if will_mutate:
            result: dict[int, list[Tag]] = {}
            for d in range(4):
                live = {t for _, t in gmsh.model.getEntities(d)}
                new = sorted(live - snapshot.get(d, set()))
                if new:
                    result[d] = new
                    for t in new:
                        if (d, t) not in self._model._metadata:
                            self._model._register(d, t, None, kind)
        else:
            # importShapes repeats shared sub-entities (an edge once per
            # face it bounds): keep each tag once.
            result = {}
            for dim, tag in dict.fromkeys(raw):
                result.setdefault(dim, []).append(tag)

        fused = False
        if fuse and result:
            top_dim = max(result)
            top_tags = result[top_dim]
            if len(top_tags) >= 2:
                merged = self._model.boolean.fuse(
                    top_tags[:1], top_tags[1:],
                    dim=top_dim, sync=sync, label=label,
                )
                # Lower-dim sub-imports (only present when
                # highest_dim_only=False) are invalidated by the
                # volume fuse — drop them from the returned dict.
                result = {top_dim: merged}
                fused = True

        if label is not None and not fused:
            # The imported shapes carry the label, not their
            # sub-entities (one label per dim they span).
            labels_comp = getattr(self._model._parent, 'labels', None)
            if labels_comp is not None:
                shapes: dict[int, list[Tag]] = {}
                for d, t in _top_level_entities(
                    [(d, t) for d, ts in result.items() for t in ts]
                ):
                    shapes.setdefault(d, []).append(t)
                for dim, tags in shapes.items():
                    labels_comp.add(dim, tags, name=label)

        dim_summary = {d: len(ts) for d, ts in result.items()}
        suffix = ""
        if heal:
            suffix += f"  healed(tol={heal_tol:.2e})"
        if dedupe:
            suffix += "  deduped" + (
                f"(tol={float(dedupe)})" if dedupe is not True else ""
            )
        if fused:
            suffix += "  fused"
        if label:
            suffix += f"  label={label!r}"
        self._model._log(
            f"loaded {kind.upper()} <- {file_path.name}  {dim_summary}{suffix}"
        )

        # Advisory: a raw (un-healed) import that shows slivers gets one
        # non-mutating WarnGeomImportHealth so the user knows to re-run
        # with heal=. Skipped when the user already healed (the slivers
        # would be gone) or fused (single survivor, scan is moot).
        if not heal and not fused:
            self.diagnose(warn=True)

        return result

    def load_iges(
        self,
        file_path       : Path | str,
        *,
        highest_dim_only: bool = False,
        sync            : bool = True,
        heal            : bool | float | str = False,
        dedupe          : bool | float = False,
        fuse            : bool = False,
        label           : str | None = None,
    ) -> dict[int, list[Tag]]:
        """
        Import an IGES file into the current model.

        All imported entities are registered and their tags are returned so
        you can immediately use them in boolean ops or transforms.

        Parameters
        ----------
        highest_dim_only : bool
            False (default): import every shape in the file and return
            every entity (volumes, faces, edges, vertices), so free
            lower-dimension shapes beside the top dimension (beam /
            column curves next to a shell) come in too.  True: import
            only the highest dimension (volumes for solids, surfaces for
            surface models); free lower-dimension shapes are dropped.
            ``heal=`` and ``label=`` act on the imported shapes either
            way, not on their sub-entities.
        heal : bool, float, or "auto"
            Run ``heal_shapes`` on the imported entities immediately
            after import.  ``True`` and ``"auto"`` derive a
            **scale-aware** tolerance from the model bounding box
            (``≈ 1e-6 · bbox_diagonal``) — a fixed absolute tolerance is
            meaningless across unit systems.  A float overrides it
            (e.g. ``heal=1e-3``).  ``False`` (default) imports raw and,
            if the result shows slivers, emits a non-mutating
            :class:`WarnGeomImportHealth` advisory (see
            :meth:`diagnose`).  For non-tolerance knobs, call
            ``heal_shapes()`` directly.
        dedupe : bool or float
            Run ``g.model.queries.remove_duplicates`` after the import
            (and after heal, if enabled).  ``True`` uses the current
            Gmsh tolerance; a float overrides it for the call.
        fuse : bool
            If True, union all imported top-dimension entities into a
            single survivor via ``g.model.boolean.fuse``.  No-op when
            the import yields fewer than two entities at the top
            dimension.  Combined with ``highest_dim_only=False``, the
            lower-dim sub-imports are discarded since the volume fuse
            invalidates them.
        label : str, optional
            Global label attached to all imported entities (or to the
            fused survivor, when ``fuse=True``).  Resolvable via
            ``g.labels.entities(name)``.

        Returns
        -------
        dict[int, list[Tag]]
            ``{dim: [tag, ...]}`` indexed by dimension.

        Example
        -------
        ::

            imported = g.model.io.load_iges("part.iges")
            bodies   = imported[3]           # all imported volume tags
            flange   = bodies[0]             # first imported volume

            boss = g.model.geometry.add_cylinder(10, 10, 0,  0, 0, 5,  3)
            result = g.model.boolean.fuse(flange, boss)
        """
        return self._import_shapes(
            Path(file_path), 'iges', highest_dim_only, sync,
            heal=heal, dedupe=dedupe, fuse=fuse, label=label,
        )

    def load_step(
        self,
        file_path       : Path | str,
        *,
        highest_dim_only: bool = False,
        sync            : bool = True,
        heal            : bool | float | str = False,
        dedupe          : bool | float = False,
        fuse            : bool = False,
        label           : str | None = None,
    ) -> dict[int, list[Tag]]:
        """
        Import a STEP file into the current model.

        All imported entities are registered and their tags are returned so
        you can immediately use them in boolean ops or transforms.

        Parameters
        ----------
        highest_dim_only : bool
            False (default): import every shape in the file and return
            every entity (volumes, faces, edges, vertices), so free
            lower-dimension shapes beside the top dimension (beam /
            column curves next to a shell) come in too.  True: import
            only the highest dimension (volumes for solids, surfaces for
            surface models); free lower-dimension shapes are dropped.
            ``heal=`` and ``label=`` act on the imported shapes either
            way, not on their sub-entities.
        heal : bool, float, or "auto"
            Run ``heal_shapes`` on the imported entities immediately
            after import.  ``True`` and ``"auto"`` derive a
            **scale-aware** tolerance from the model bounding box
            (``≈ 1e-6 · bbox_diagonal``) — a fixed absolute tolerance is
            meaningless across unit systems.  A float overrides it
            (e.g. ``heal=1e-3``).  ``False`` (default) imports raw and,
            if the result shows slivers, emits a non-mutating
            :class:`WarnGeomImportHealth` advisory (see
            :meth:`diagnose`).  For non-tolerance knobs, call
            ``heal_shapes()`` directly.
        dedupe : bool or float
            Run ``g.model.queries.remove_duplicates`` after the import
            (and after heal, if enabled).  ``True`` uses the current
            Gmsh tolerance; a float overrides it for the call.
        fuse : bool
            If True, union all imported top-dimension entities into a
            single survivor via ``g.model.boolean.fuse``.  No-op when
            the import yields fewer than two entities at the top
            dimension.  Combined with ``highest_dim_only=False``, the
            lower-dim sub-imports are discarded since the volume fuse
            invalidates them.
        label : str, optional
            Global label attached to all imported entities (or to the
            fused survivor, when ``fuse=True``).  Resolvable via
            ``g.labels.entities(name)``.

        Returns
        -------
        dict[int, list[Tag]]
            ``{dim: [tag, ...]}`` indexed by dimension.

        Example
        -------
        ::

            # one-shot: import an assembly, clean + fuse + label
            imported = g.model.io.load_step(
                "assembly.step",
                heal=True, dedupe=True, fuse=True, label="frame",
            )
            body = imported[3][0]   # single fused volume
        """
        return self._import_shapes(
            Path(file_path), 'step', highest_dim_only, sync,
            heal=heal, dedupe=dedupe, fuse=fuse, label=label,
        )

    def load_brep(
        self,
        file_path       : Path | str,
        *,
        highest_dim_only: bool = False,
        sync            : bool = True,
        heal            : bool | float | str = False,
        dedupe          : bool | float = False,
        fuse            : bool = False,
        label           : str | None = None,
    ) -> dict[int, list[Tag]]:
        """
        Import an OpenCASCADE BREP file into the current model.

        BREP is OCC's native format (what STKO and other OCC-based
        pre-processors write), so it keeps exact curve types and the
        shared topology that STEP / IGES exports can lose.  Same
        signature, options and return shape as :meth:`load_step`.

        Parameters
        ----------
        highest_dim_only, heal, dedupe, fuse, label
            As in :meth:`load_step`.

        Returns
        -------
        dict[int, list[Tag]]
            ``{dim: [tag, ...]}`` indexed by dimension.

        Example
        -------
        ::

            # shell + free columns: both come in
            imported = g.model.io.load_brep("frame.brep")
            slabs_and_walls = imported[2]
        """
        return self._import_shapes(
            Path(file_path), 'brep', highest_dim_only, sync,
            heal=heal, dedupe=dedupe, fuse=fuse, label=label,
        )

    def heal_shapes(
        self,
        tags: TagsLike | None = None,
        *,
        dim             : int   = 3,
        tolerance       : float = 1e-8,
        fix_degenerated : bool  = True,
        fix_small_edges : bool  = True,
        fix_small_faces : bool  = True,
        sew_faces       : bool  = True,
        make_solids     : bool  = True,
        sync            : bool  = True,
    ) -> _IO:
        """
        Heal topology issues in imported CAD geometry (STEP / IGES).

        Wraps ``gmsh.model.occ.healShapes`` which fixes common issues
        such as degenerate edges, tiny faces, gaps between faces, and
        open shells that should be solids.

        Parameters
        ----------
        tags : entities to heal (default: all entities in the model).
            OCC heals an explicit list one entity at a time, so only
            the default sews faces together.
        dim : default dimension for bare integer tags.
        tolerance : healing tolerance (default 1e-8).
        fix_degenerated : fix degenerate edges/faces.
        fix_small_edges : remove edges smaller than tolerance.
        fix_small_faces : remove faces smaller than tolerance.
        sew_faces : reconnect open shells at shared edges.
        make_solids : close healed shells into solids.
        sync : synchronise OCC kernel (default True).

        Returns
        -------
        self — for method chaining.

        Notes
        -----
        Sewing everything drops every free curve and point (they belong
        to no face): in a frame + shell model that deletes the columns.
        So when ``tags=None`` and the model has faces plus free curves
        or points, the call heals without sewing and emits
        :class:`WarnGeomHealSkipsSewing`.

        Example
        -------
        ::

            imported = g.model.io.load_step("legacy_part.step")
            g.model.io.heal_shapes(tolerance=1e-3)
        """
        # Phase 3B.2d / ADR 0038 — chain-phase freeze.  ``heal_shapes``
        # mutates the OCC kernel even for entities already in the
        # broker, so it's gated unconditionally rather than relying on
        # ``_register`` (which only runs for new outputs).
        from ._compose_errors import chain_phase_guard
        chain_phase_guard(self._model._parent, "g.model.io.heal_shapes")
        if tags is not None:
            dt = self._model._as_dimtags(tags, dim)
        else:
            dt = []  # empty = heal everything
            free = _free_curves_and_points() if sew_faces else []
            if free and gmsh.model.getEntities(2):
                n_curves = sum(1 for d, _ in free if d == 1)
                warnings.warn(WarnGeomHealSkipsSewing(
                    f"heal_shapes(): sewing faces would delete the model's "
                    f"{n_curves} free curve(s) and {len(free) - n_curves} "
                    f"free point(s); healing without sewing instead. To sew, "
                    f"heal the faces before adding the free curves."
                ), stacklevel=2)
                sew_faces = False

        out: list[tuple[int, int]] = gmsh.model.occ.healShapes(
            dimTags=dt,
            tolerance=tolerance,
            fixDegenerated=fix_degenerated,
            fixSmallEdges=fix_small_edges,
            fixSmallFaces=fix_small_faces,
            sewFaces=sew_faces,
            makeSolids=make_solids,
        )
        if sync:
            gmsh.model.occ.synchronize()

        for d, t in out:
            if (d, t) not in self._model._metadata:
                self._model._register(d, t, None, 'healed')
        self._model._log(
            f"heal_shapes(tol={tolerance}) -> {len(out)} entities output"
        )
        return self

    def diagnose(self, *, warn: bool = False) -> ImportHealth:
        """Report CAD health of the current model **without mutating it**.

        Scans the live OCC geometry and returns an :class:`ImportHealth`
        with per-dimension entity counts, sliver tallies (edges / faces
        far below the model scale), the bbox diagonal, and a suggested
        ``heal=`` tolerance.  Nothing is healed, deduped, or
        renumbered — this is the look-before-you-leap counterpart to
        :meth:`heal_shapes` (which *does* mutate and renumber).

        Parameters
        ----------
        warn : bool, default False
            When True, emit a :class:`WarnGeomImportHealth` advisory if
            the report :attr:`~ImportHealth.is_suspect` (slivers
            present).  ``load_step`` / ``load_iges`` use this internally
            on a raw (un-healed) import.

        Returns
        -------
        ImportHealth

        Example
        -------
        ::

            g.model.io.load_step("messy.step")        # raw
            report = g.model.io.diagnose()
            if report.is_suspect:
                g.model.io.load_step("messy.step", heal="auto", dedupe=True)
        """
        health = _compute_health()
        if warn and health.is_suspect:
            warnings.warn(WarnGeomImportHealth(health.advisory()), stacklevel=2)
        return health

    def save_iges(self, file_path: Path | str) -> None:
        """
        Export the current model to IGES.

        The ``.iges`` extension is appended automatically if omitted.
        """
        # Guarded before the write: on a kernel-less session gmsh.write
        # does not fail, it emits whatever empty model it holds — a
        # plausible-looking CAD file with nothing in it.
        self._require_kernel("g.model.io.save_iges()")
        file_path = Path(file_path).with_suffix('.iges')
        gmsh.write(str(file_path))
        self._model._log(f"saved IGES -> {file_path}")

    def save_step(self, file_path: Path | str) -> None:
        """
        Export the current model to STEP.

        The ``.step`` extension is appended automatically if omitted.
        """
        self._require_kernel("g.model.io.save_step()")
        file_path = Path(file_path).with_suffix('.step')
        gmsh.write(str(file_path))
        self._model._log(f"saved STEP -> {file_path}")

    # ------------------------------------------------------------------
    # DXF (AutoCAD) — parsed with ezdxf, geometry built via OCC kernel
    # ------------------------------------------------------------------

    def load_dxf(
        self,
        file_path: Path | str,
        *,
        point_tolerance: float = 1e-6,
        create_physical_groups: bool = True,
        sync: bool = True,
    ) -> dict[str, dict[int, list[Tag]]]:
        """
        Import a DXF file into the current model.

        Uses ``ezdxf`` to parse the DXF (supports all AutoCAD versions
        from R12 to 2024+), then builds Gmsh geometry through the OCC
        kernel.  AutoCAD **layers** become Gmsh physical groups
        automatically.

        Supported DXF entity types: ``LINE``, ``ARC``, ``CIRCLE``,
        ``ELLIPSE``, ``LWPOLYLINE`` and ``POLYLINE`` (arc segments
        included), ``SPLINE``, ``POINT``.  Curves are placed by their
        extrusion vector, so a mirrored drawing imports where CAD shows
        it.  A spline given by fit points only is interpolated the way
        ``ezdxf`` reproduces CAD's.

        Anything else in the drawing is not imported, and a
        ``WarnDxfEntitySkipped`` names it: one warning per entity type
        with its count and layers, and one for all text, dimensions,
        hatches and block references together.  Blocks are not expanded.

        Curves that cross or meet are split there.  Each piece stays on
        its parent's layer, and a physical group the model already had
        follows the pieces of its curves.  At coordinates past about 1e9
        drawing units (a plan in UTM millimetres) crossings can be missed,
        and a ``WarnDxfFarFromOrigin`` says so: move the drawing near the
        origin.

        Parameters
        ----------
        file_path : Path or str
            Path to the ``.dxf`` file.
        point_tolerance : float
            Distance below which two DXF endpoints are considered
            coincident and share a single Gmsh point.  Default ``1e-6``.
        create_physical_groups : bool
            If True (default), a physical group is created for each DXF
            layer.  If False, entities are created but no physical groups
            are made (useful when you want to assign groups manually).
        sync : bool
            Synchronise the OCC kernel after import (default True).

        Returns
        -------
        dict[str, dict[int, list[Tag]]]
            ``{layer_name: {dim: [tag, ...]}}``

            Each key is a DXF layer name.  Values map entity dimension
            to lists of Gmsh tags created from that layer.  Curves that
            were in the model before the import are not listed.

        Example
        -------
        ::

            # AutoCAD drawing with layers: "C80x80", "V30x50"
            layers = g.model.io.load_dxf("frame_2D.dxf")

            # layers == {
            #     "C80x80": {1: [1, 2, 3, 4]},
            #     "V30x50": {1: [5, 6, 7, 8, 9]},
            # }

            # Physical groups are already created — ready for meshing.
            # Access beam curves:
            beam_curves = layers["V30x50"][1]
        """
        importer = _DXFImporter(self._model, point_tolerance)
        return importer.run(Path(file_path), create_physical_groups, sync)

    def save_dxf(self, file_path: Path | str) -> None:
        """
        Export the current model to DXF.

        The ``.dxf`` extension is appended automatically if omitted.
        """
        self._require_kernel("g.model.io.save_dxf()")
        file_path = Path(file_path).with_suffix('.dxf')
        gmsh.write(str(file_path))
        self._model._log(f"saved DXF -> {file_path}")

    def save_msh(self, file_path: Path | str) -> None:
        """
        Export the current model to Gmsh's native MSH format.

        Unlike STEP/IGES, this preserves **everything**: geometry, mesh,
        physical groups, and partition data.

        The ``.msh`` extension is appended automatically if omitted.
        """
        self._require_kernel("g.model.io.save_msh()")
        file_path = Path(file_path).with_suffix('.msh')
        gmsh.option.setNumber("Mesh.SaveAll", 1)
        gmsh.write(str(file_path))
        self._model._log(f"saved MSH -> {file_path}")

    def load_msh(
        self,
        file_path: Path | str,
    ) -> dict[int, list[Tag]]:
        """
        Import a Gmsh ``.msh`` file using ``gmsh.merge``.

        Unlike ``load_iges`` / ``load_step``, this preserves physical
        groups, mesh data, and partition info — because ``.msh`` is
        Gmsh's native format.

        Parameters
        ----------
        file_path : Path or str
            Path to the ``.msh`` file.

        Returns
        -------
        dict[int, list[Tag]]
            ``{dim: [tag, ...]}`` of all entities after merge.
        """
        # Phase 3B.2d / ADR 0038 — chain-phase freeze.
        from ._compose_errors import chain_phase_guard
        chain_phase_guard(self._model._parent, "g.model.io.load_msh")
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"MSH file not found: {file_path}")

        gmsh.merge(str(file_path))

        result: dict[int, list[Tag]] = {}
        for d in range(4):
            for dim, tag in gmsh.model.getEntities(d):
                result.setdefault(dim, []).append(tag)

        dim_summary = {d: len(ts) for d, ts in result.items()}
        self._model._log(f"loaded MSH <- {file_path.name}  {dim_summary}")
        return result

    def load_geo(
        self,
        file_path: Path | str,
    ) -> dict[int, list[Tag]]:
        """
        Import a Gmsh ``.geo`` script using ``gmsh.merge``.

        The script is executed in the active model, so any ``Mesh N;``
        statements inside the file will run.  The CAD kernel used for
        synchronization is auto-detected by scanning the file head for
        ``SetFactory("OpenCASCADE")``:

        - found  -> ``gmsh.model.occ.synchronize()``
        - absent -> ``gmsh.model.geo.synchronize()``

        Parameters
        ----------
        file_path : Path or str
            Path to the ``.geo`` file.

        Returns
        -------
        dict[int, list[Tag]]
            ``{dim: [tag, ...]}`` of all entities after merge.
        """
        # Phase 3B.2d / ADR 0038 — chain-phase freeze.
        from ._compose_errors import chain_phase_guard
        chain_phase_guard(self._model._parent, "g.model.io.load_geo")
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"GEO file not found: {file_path}")

        head = file_path.read_text(encoding="utf-8", errors="ignore")[:4096]
        use_occ = "SetFactory(\"OpenCASCADE\")" in head

        gmsh.merge(str(file_path))
        if use_occ:
            gmsh.model.occ.synchronize()
            kernel = "occ"
        else:
            gmsh.model.geo.synchronize()
            kernel = "geo"

        result: dict[int, list[Tag]] = {}
        for d in range(4):
            for dim, tag in gmsh.model.getEntities(d):
                result.setdefault(dim, []).append(tag)

        dim_summary = {d: len(ts) for d, ts in result.items()}
        self._model._log(
            f"loaded GEO <- {file_path.name} [{kernel}]  {dim_summary}"
        )
        return result
