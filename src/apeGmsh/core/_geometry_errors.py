"""Error and warning types for the geometry composite.

Kept narrow: one class per failure mode, with a clear ``__str__``
that names the offending entity.  Mirrors the
``_compose_errors`` module that hosts the compose-side typed errors
(:class:`ComposeInterfaceSizeWarning`, etc.) — both modules live in
``core/`` so callers in ``core/``, ``mesh/``, and ``opensees/`` can
import them without introducing a layering cycle.
"""
from __future__ import annotations


class GeometryValidationError(RuntimeError):
    """Raised by :meth:`_Geometry.validate_pre_mesh` when the model
    carries orphan geometry that would silently poison meshing.

    Mirrors :meth:`MassesComposite.validate_pre_mesh` /
    :meth:`LoadsComposite.validate_pre_mesh` /
    :meth:`ConstraintsComposite.validate_pre_mesh` — the failure mode
    is the same (a name/state that would crash deeper in the pipeline)
    and the recovery is the same (fix the source then retry).

    The message names the orphan dimtags so the caller can either
    delete them by hand or run :meth:`_Geometry.remove_orphans` to
    sweep them.
    """


class WarnGeomCoincidentFace(UserWarning):
    """Advisory: a cutting plane / surface is coplanar with an
    existing face of an operand within OCC's positional tolerance.

    OCC's :func:`fragment` consumes such a tool but typically leaves a
    free-floating surface at the coincident location.  The clean-up of
    the cut (:func:`sweep_cut`) removes it, but the warning
    fires first so users who built the geometry on purpose can
    refactor to avoid the coincidence entirely.

    Subclass of :class:`UserWarning` so it can be silenced with
    ``warnings.simplefilter('ignore', WarnGeomCoincidentFace)`` when
    callers accept the cost.
    """


class WarnGeomImportHealth(UserWarning):
    """Advisory: a freshly-imported CAD file shows topology that will
    likely defeat meshing or boolean ops.

    Emitted by :meth:`_IO.load_step` / :meth:`_IO.load_iges` (and the
    parts import path) after a non-mutating :meth:`_IO.diagnose` scan
    flags one or more of: no solid formed (imported as loose
    surfaces/shells), edges or faces far below the model scale, or a
    suspicious entity-count profile.  The message names the counts and
    a suggested ``heal=`` tolerance so the user can re-import with
    healing — the import itself is **never** mutated on the user's
    behalf (healing renumbers entities, so it stays opt-in).

    Subclass of :class:`UserWarning` so it can be silenced with
    ``warnings.simplefilter('ignore', WarnGeomImportHealth)`` when
    callers know their CAD is clean.
    """


class WarnGeomHealSkipsSewing(UserWarning):
    """Advisory: :meth:`_IO.heal_shapes` healed the whole model without
    sewing faces, because sewing would have deleted its free curves and
    points.

    OCC's heal-everything call sews the faces into shells and drops
    every entity that belongs to no face, so a frame + shell model
    (STKO-style: shells plus beam / column lines) would lose its frame.
    The message names how many free curves and points were kept.  Heal
    the faces before adding the frame lines when sewing is needed.
    """


class WarnGeomSharpPolylineCorner(UserWarning):
    """Advisory: a polyline vertex turns more than 30° with no fillet
    or chamfer (ADR 0097).

    OCC ``addPipe`` (``g.model.transforms.sweep`` /
    ``g.model.geometry.sweep``) kinks or fails at sharp path corners.
    The warning names the vertex index and turning angle so the author
    can pass ``fillet=`` / ``chamfer=`` on :meth:`_Geometry.add_polyline`.
    Emitted for open polylines only (closed profiles are not pipe paths).

    Subclass of :class:`UserWarning` so it can be silenced with
    ``warnings.simplefilter('ignore', WarnGeomSharpPolylineCorner)``.
    """


class WarnGeomOneSidedCut(UserWarning):
    """Advisory: a plane-cut produced fragments on only one side of
    the plane.

    Means the plane sits at or outside the operand's bounding box, so
    the "cut" was effectively a no-op classification (every fragment
    landed on the same side).  Almost always a sign that the
    ``offset`` argument is wrong; the operation still returns the
    expected tuple shape so downstream code that pattern-matches on
    ``(above, below)`` doesn't crash.

    Subclass of :class:`UserWarning` so it can be silenced with
    ``warnings.simplefilter('ignore', WarnGeomOneSidedCut)``.
    """


class WarnGeomSliceMissed(WarnGeomOneSidedCut):
    """Advisory: the plane of a :meth:`_Geometry.slice` meets none of its
    targets, so it cuts none of them.

    Almost always a sign that ``offset=`` or ``point=`` is wrong.  There
    is no warning when the plane cuts or touches at least one target.
    """
