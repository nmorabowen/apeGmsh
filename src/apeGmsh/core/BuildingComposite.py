"""BuildingComposite -- ``g.building``: a model's levels and grid lines.

The session composite of ADR 0143 D1 (Amendment 1, S2b).  It declares
the building registration a ``model.h5`` stores in its ``/building``
zone: the levels (elevations along ``up``, base first) and the grid
lines (vertical planes through two plan points, grouped in families).
Nothing here resolves against the mesh; the registration is a
declaration the viewer and the story extractors read.

Verbs
-----
* :meth:`levels` -- the level ladder, once until :meth:`clear`.
* :meth:`grid` -- one grid line through two plan points.
* :meth:`grid_lines` -- a family of parallel lines at offsets along an
  axis, in a frame rotated about ``+z``; it stores plain rows.
* :meth:`clear` -- forget every declaration.

Each verb checks its declaration against the ones before it with the
registration rules of ``_kernel/building.py`` and refuses with a
:class:`~apeGmsh._kernel.building.BuildingError`, whose ``reason`` is
the one a stored zone would be refused with.  ``tol`` is the declared
one, else resolved when the snapshot freezes
(:func:`~apeGmsh._kernel.building.default_tol`), so the rules that read
it run again then: ``get_fem_data()`` raises ``BuildingError`` when a
declaration fails the resolved ``tol`` (``levels([0, 1e-6, 10])`` passes
the verb, then is refused when the snapshot freezes).

A declaration made after ``get_fem_data()`` appears in the next
snapshot (the :class:`_DeclarationsMixin` cache bump: a live session's
cached snapshot is never added to, the next extraction stamps the
declarations).  In a ``from_h5`` session the chain-phase router adds it
to the registration the file carries.  The registration moves none of
``snapshot_id``, ``fem_hash`` and the model hash; the artifact content
hash does move with it, since the file's ``/building`` zone changes.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Any, Literal, cast

from apeGmsh._kernel.building import (
    VERB_TOL,
    BuildingError,
    GridLine,
    Levels,
    default_tol,
    plan_point,
    registration_from,
    snapshot_registration,
)

from ._compose_errors import is_kernelless_session
from ._declarations import _DeclarationsMixin

if TYPE_CHECKING:
    from apeGmsh._core import apeGmsh as _ApeGmshSession


def _turn(angle: float) -> tuple[float, float]:
    """``(cos, sin)`` of ``angle`` degrees, exact on a quarter turn so an
    orthogonal family stores exact coordinates (``cos 90deg`` is
    ``6e-17`` in floating point, not ``0``)."""
    quarter, rest = divmod(angle, 90.0)
    if rest == 0.0:
        return ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))[int(quarter) % 4]
    rad = math.radians(angle)
    return (math.cos(rad), math.sin(rad))


class BuildingComposite(_DeclarationsMixin):
    """``g.building``: declare a building's levels and grid lines.

    ``g.building.levels([0, 3.5, 7.0], names=["Base", "L1", "Roof"])``
    declares the ladder; ``g.building.grid("A", (0, 0), (0, 30),
    family="letters")`` one grid line; ``g.building.grid_lines(["1", "2",
    "3"], [0, 6, 12], family="numbers", extent=(-1, 31))`` a family.  The
    next ``g.mesh.queries.get_fem_data()`` carries them as
    ``fem.building`` (a
    :class:`~apeGmsh._kernel.building.BuildingRegistration`), and
    ``model.h5`` stores them in ``/building``.
    """

    _DECLARATION_STORES = {"level_defs": (Levels,), "grid_defs": (GridLine,)}
    _PROVENANCE_ZONE = "building"

    def __init__(self, parent: "_ApeGmshSession") -> None:
        self._parent = parent
        self.level_defs: list[Levels] = []
        self.grid_defs: list[GridLine] = []

    # ------------------------------------------------------------------
    # Verbs
    # ------------------------------------------------------------------

    def levels(
        self,
        elevations: Sequence[float],
        *,
        names: Sequence[str] | None = None,
        tol: float | None = None,
    ) -> Levels:
        """Declare the levels: ``elevations`` along ``+z``, base first.

        Parameters
        ----------
        elevations : sequence of float
            At least two, finite and strictly increasing, every spacing
            above ``tol``.
        names : sequence of str, optional
            One unique name per level, the base first; default
            ``Base, Story1, Story2, ...``.
        tol : float, optional
            The elevation tolerance the viewer's story bands and the
            story extractors read.  Default: resolved when the snapshot
            freezes, ``1e-6 * max(d, 1)`` with ``d`` the diagonal of the
            mesh's bounding box.

        Raises
        ------
        BuildingError
            ``levels-redeclared`` on a second call (a live session may
            ``clear()`` first; a ``from_h5`` session keeps its file's),
            ``levels-count``, ``levels-order``, ``names-count``,
            ``empty-name``, ``duplicate`` or ``bad-tol``.
        """
        defn = self._checked(
            "levels", lambda: [Levels(
                # Levels normalises and checks what it is given.
                elevations=cast(Any, elevations), names=cast(Any, names), tol=tol)])
        return self._declare(defn[0])

    def grid(
        self,
        name: str,
        p0: Sequence[float],
        p1: Sequence[float],
        *,
        family: str,
    ) -> GridLine:
        """Declare one grid line, the vertical plane through ``p0`` and ``p1``.

        ``p0`` and ``p1`` are plan points ``(x, y)``; ``family`` groups the
        lines a reader steps through and labels.

        Raises
        ------
        BuildingError
            ``empty-name`` (``name`` or ``family``), ``bad-point``,
            ``duplicate`` (a line of that name exists) or ``zero-length``.
        """
        defn = self._checked(
            "grid", lambda: [GridLine(
                name=name, family=family, p0=cast(Any, p0), p1=cast(Any, p1))])
        return self._declare(defn[0])

    def grid_lines(
        self,
        names: Sequence[str],
        offsets: Sequence[float],
        *,
        family: str,
        axis: Literal["x", "y"] = "x",
        extent: Sequence[float],
        angle: float = 0.0,
        origin: Sequence[float] = (0.0, 0.0),
    ) -> tuple[GridLine, ...]:
        """Declare a family of parallel grid lines, one per name.

        In the plan frame rotated ``angle`` degrees about ``+z`` at
        ``origin``, ``axis="x"`` puts line ``k`` at ``x' = offsets[k]``,
        drawn from ``y' = extent[0]`` to ``extent[1]``; ``axis="y"`` puts
        it at ``y' = offsets[k]``, from ``x' = extent[0]`` to
        ``extent[1]``.  The lines are stored as plain rows, as
        :meth:`grid` would store them, so a skewed family is one call
        with ``angle=30``.  Either every line is declared or none is.

        Raises
        ------
        BuildingError
            ``names-count`` (``names`` and ``offsets`` differ in length),
            ``empty`` (no line), ``bad-point`` (an offset, ``extent``,
            ``origin`` or ``angle`` that is not finite), and every
            :meth:`grid` reason for each line.
        ValueError
            ``axis`` is not ``"x"`` or ``"y"``.
        """
        if axis not in ("x", "y"):
            raise ValueError(
                f"g.building.grid_lines: axis must be 'x' or 'y'; got {axis!r}.")
        return tuple(self._declare(line) for line in self._checked(
            "grid_lines",
            lambda: _family(names, offsets, family=family, axis=axis,
                            extent=extent, angle=angle, origin=origin)))

    def clear(self) -> None:
        """Forget every level and grid line declared in this session.

        Raises :class:`~apeGmsh.core._compose_errors.ChainPhaseError` in a
        ``from_h5`` session, whose registration came from the file.
        """
        self._clear_declarations()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _checked(
        self, verb: str, build: Callable[[], Iterable[Levels | GridLine]],
    ) -> list:
        """The declarations ``build()`` makes, refused unless they join
        the ones before them, as the next snapshot will hold them.

        In a ``from_h5`` session that is the registration the chain head
        carries (the file's, plus what the router added), under its
        ``tol``.  In a live session it is this session's declarations,
        under the declared ``tol``, else the one the cached snapshot's
        nodes resolve (the mesh is frozen once a snapshot exists), else
        :data:`~apeGmsh._kernel.building.VERB_TOL`.  A refusal names the
        verb and keeps its reason.
        """
        try:
            new = list(build())
            head = self._parent._fem
            if is_kernelless_session(self._parent):
                snapshot_registration(head, new)
            else:
                registration_from(
                    None, [*self.level_defs, *self.grid_defs, *new],
                    tol=VERB_TOL if head is None else default_tol(head.nodes.coords))
        except BuildingError as exc:
            remedy = ""
            if (exc.reason == "levels-redeclared"
                    and not is_kernelless_session(self._parent)):
                remedy = "  Call g.building.clear() first to replace it."
            raise BuildingError(
                exc.reason, f"g.building.{verb}: {exc}{remedy}") from exc
        return new

    def __repr__(self) -> str:
        return (f"BuildingComposite({len(self.level_defs)} level declaration(s), "
                f"{len(self.grid_defs)} grid line(s))")


def _family(
    names: object,
    offsets: object,
    *,
    family: str,
    axis: str,
    extent: object,
    angle: object,
    origin: object,
) -> list[GridLine]:
    """The grid lines :meth:`BuildingComposite.grid_lines` declares."""
    where = "grid_lines"

    def rows(value: object, what: str, reason: str) -> tuple:
        if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
            raise BuildingError(
                reason, f"{where}: {what} must be a sequence; got {value!r}.")
        return tuple(value)

    names_t = rows(names, "names", "names-count")
    offsets_t = rows(offsets, "offsets", "bad-point")
    if len(names_t) != len(offsets_t):
        raise BuildingError(
            "names-count",
            f"{where}: names has {len(names_t)} entries; offsets has "
            f"{len(offsets_t)} (one name per line).")
    if not names_t:
        raise BuildingError("empty", f"{where}: declares no grid line.")
    e0, e1 = plan_point(extent, "extent", where)
    ox, oy = plan_point(origin, "origin", where)
    try:
        degrees = float(angle)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise BuildingError(
            "bad-point", f"{where}: angle must be a number; got {angle!r}."
        ) from exc
    if not math.isfinite(degrees):
        raise BuildingError(
            "bad-point", f"{where}: angle must be finite; got {angle!r}.")
    c, s = _turn(degrees)
    lines = []
    for name, offset in zip(names_t, offsets_t):
        o = plan_point((offset, 0.0), f"offset of {name!r}", where)[0]
        ends = ((o, e0), (o, e1)) if axis == "x" else ((e0, o), (e1, o))
        p0, p1 = ((ox + c * u - s * v, oy + s * u + c * v) for u, v in ends)
        lines.append(GridLine(name=name, family=family, p0=p0, p1=p1))
    return lines
