"""The building registration and its one contract (ADR 0143 D1, Amendment 1).

A building registration names the levels and grid lines of a model: what
``model.h5`` stores in its ``/building`` zone (``mesh/_building_h5.py``),
what ``FEMData.building`` carries and what the story extractors of
``opensees/building.py`` read. This module is that contract, in one place:

* :class:`BuildingRegistration` and :class:`GridLine`, frozen and
  validated when built, so an invalid registration cannot exist;
* :func:`check_levels` and :func:`level_names`, the levels rules that
  ``opensees/building.py::_check_levels`` / ``_level_names`` import (their
  messages and their ``ValueError`` type are unchanged);
* :class:`BuildingError` and :data:`REASONS`, the closed list of refusal
  reasons, spelled the same in Python and in the app's reader
  (``internal_docs/proposal_building_zone.md``, "The merged refusal list").
* :class:`Levels` and :func:`registration_from`, what the ``g.building``
  verbs declare and the one place their declarations become a
  registration: the session at the verb and when it freezes a snapshot,
  and the chain-phase router in a ``from_h5`` session (ADR 0143 S2b).

A refusal takes the whole registration, never a row: dropping one level
would renumber every story above it.
"""
from __future__ import annotations

import math
import numbers
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterable, Sequence

import numpy as np
import numpy.typing as npt

from ._names import name_problem

if TYPE_CHECKING:
    from apeGmsh.mesh.FEMData import FEMData

__all__ = [
    "REASONS",
    "UP_VALUES",
    "VERB_TOL",
    "BuildingError",
    "BuildingRegistration",
    "GridLine",
    "Levels",
    "check_levels",
    "build_registration",
    "check_registration",
    "default_tol",
    "level_names",
    "plan_point",
    "registration_from",
    "snapshot_registration",
]

FloatArray = npt.NDArray[np.float64]

#: Every reason a registration or a ``/building`` zone is refused. The app's
#: reader returns the same strings (``tests/fixtures/building_cases.json``).
REASONS: tuple[str, ...] = (
    "version",            # key without group or the reverse, unparsable, out of range
    "columns",            # missing table or column, wrong dtype or shape, unequal lengths, non-UTF-8
    "empty",              # neither a level nor a grid line
    "bad-up",             # @up missing or not one of UP_VALUES
    "bad-tol",            # @tol missing, not a float64, not finite, or <= 0
    "levels-count",       # exactly one level (StoryForces: fewer than two)
    "levels-order",       # non-finite, not strictly increasing, or a spacing <= tol
    "levels-redeclared",  # a second g.building.levels() call (the verb, S2b)
    "names-count",        # a names list whose length is not the number of levels
    "empty-name",         # a level, grid or family name that breaks the name rule
    "duplicate",          # two levels, or two grid lines, with one name
    "bad-point",          # a grid point that is not two finite numbers
    "zero-length",        # a grid line with |p1 - p0| <= tol
)

#: The ``up`` values building 1.0 knows. ``opensees/building.py`` reads
#: elevation as ``coords[:, 2]``, so any other axis would make the viewer and
#: the story tables disagree; widening the set is a later minor.
UP_VALUES: tuple[str, ...] = ("+z",)


class BuildingError(ValueError):
    """A building registration, or a ``/building`` zone, is refused.

    ``reason`` is one of :data:`REASONS`. It subclasses ``ValueError`` so
    the story extractors keep raising the type they always raised.
    """

    def __init__(self, reason: str, message: str) -> None:
        if reason not in REASONS:
            raise ValueError(
                f"BuildingError: unknown reason {reason!r}; expected one of "
                f"{REASONS!r}")
        super().__init__(message)
        self.reason = reason


# ---------------------------------------------------------------------------
# The levels rules (shared with opensees/building.py)
# ---------------------------------------------------------------------------


def check_levels(
    levels: Sequence[float], where: str, *, tol: float | None = None,
) -> FloatArray:
    """The elevations as a float64 array, refused unless there are at least
    two, all finite and strictly increasing; with ``tol``, every spacing
    must also exceed it (``levels-count``, ``levels-order``)."""
    z = np.asarray([float(v) for v in levels], dtype=np.float64)
    if z.ndim != 1 or z.size < 2:
        raise BuildingError(
            "levels-count",
            f"{where}: levels needs at least two elevations "
            f"(the base and one level); got {list(z)}.")
    if not np.all(np.isfinite(z)) or np.any(np.diff(z) <= 0.0):
        raise BuildingError(
            "levels-order",
            f"{where}: levels must be finite and strictly "
            f"increasing; got {list(z)}.")
    if tol is not None and np.any(np.diff(z) <= tol):
        raise BuildingError(
            "levels-order",
            f"{where}: every level spacing must exceed tol={tol!r}; "
            f"got {list(z)}.")
    return z


def level_names(
    names: Sequence[str] | None, n_levels: int, where: str,
) -> tuple[str, ...]:
    """One name per level, the base first: ``Base, Story1, ...`` when
    ``names`` is ``None``; refused when the count differs (``names-count``)
    or a name repeats (``duplicate``)."""
    if names is None:
        return ("Base",) + tuple(f"Story{i}" for i in range(1, n_levels))
    out = tuple(str(s) for s in names)
    if len(out) != n_levels:
        raise BuildingError(
            "names-count",
            f"{where}: names has {len(out)} entries; levels has "
            f"{n_levels} (one name per level, the base first).")
    if len(set(out)) != len(out):
        raise BuildingError(
            "duplicate", f"{where}: names must be unique; got {list(out)}.")
    return out


def _name_rule(value: object, what: str, where: str) -> None:
    """Refuse ``value`` unless it holds the ``.user.h5`` name rule (ADR 0130
    A2: non-empty NFC UTF-8, no control character, no outer whitespace)."""
    problem = name_problem(value)
    if problem is not None:
        raise BuildingError(
            "empty-name", f"{where}: {what} {value!r} is refused: {problem}.")


# ---------------------------------------------------------------------------
# The registration
# ---------------------------------------------------------------------------


def plan_point(value: object, what: str, where: str) -> tuple[float, float]:
    """``value`` as two finite floats ``(x, y)``; anything else is refused
    with ``bad-point`` (the grid points, and the plan pairs the
    ``g.building.grid_lines`` verb builds them from)."""
    if isinstance(value, (str, bytes)):  # "12" would read as (1.0, 2.0)
        raise BuildingError(
            "bad-point", f"{where}: {what} must be two numbers (x, y); got {value!r}.")
    try:
        seq = [float(v) for v in value]  # type: ignore[attr-defined]
    except (TypeError, ValueError) as exc:
        raise BuildingError(
            "bad-point",
            f"{where}: {what} must be two numbers (x, y); got {value!r}."
        ) from exc
    if len(seq) != 2 or not all(math.isfinite(v) for v in seq):
        raise BuildingError(
            "bad-point",
            f"{where}: {what} must be two finite numbers (x, y); got {value!r}.")
    return (seq[0], seq[1])


@dataclass(frozen=True)
class GridLine:
    """One grid line: the vertical plane through the plan points ``p0`` and
    ``p1`` (``(x, y)`` while ``up`` is ``+z``). ``family`` groups the lines a
    reader steps through; row order is declaration order, and ``p0 -> p1`` is
    kept as given (ADR 0143 D3's normal is ``up x (p1 - p0)``)."""

    name: str
    family: str
    p0: tuple[float, float]
    p1: tuple[float, float]

    def __post_init__(self) -> None:
        where = f"GridLine {self.name!r}"
        _name_rule(self.name, "grid name", where)
        _name_rule(self.family, "family", where)
        object.__setattr__(self, "p0", plan_point(self.p0, "p0", where))
        object.__setattr__(self, "p1", plan_point(self.p1, "p1", where))


@dataclass(frozen=True, kw_only=True)
class BuildingRegistration:
    """The levels and grid lines of a building (ADR 0143 D1, Amendment 1).

    ``levels`` are the elevations along ``up``, base first, strictly
    increasing with every spacing above ``tol``; ``names`` holds one name per
    level. ``grids`` are the grid lines in declaration order. ``tol`` is the
    resolved tolerance, stored so the viewer and the story extractors read
    one number; it is required (every field is keyword-only). A
    registration holds at least one level or one grid line.
    Every rule is checked when it is built (:func:`check_registration`), so
    an instance is always valid; equality compares every row, in order.
    """

    tol: float
    levels: tuple[float, ...] = ()
    names: tuple[str, ...] = ()
    grids: tuple[GridLine, ...] = ()
    up: str = "+z"

    def __post_init__(self) -> None:
        levels, names, grids = _rows(self.levels, self.names, self.grids)
        object.__setattr__(self, "levels", levels)
        object.__setattr__(self, "names", names)
        object.__setattr__(self, "grids", grids)
        object.__setattr__(self, "tol", _as_tol(self.tol))
        check_registration(self)


def _rows(
    levels: object, names: object, grids: object,
) -> tuple[tuple[float, ...], tuple[str, ...], tuple[Any, ...]]:
    """``levels``, ``names`` and ``grids`` as tuples, refused when one is
    not a sequence of rows: ``None``, a string (``"03"`` would read as the
    levels ``(0.0, 3.0)``), or anything that does not iterate."""
    where = "BuildingRegistration"

    def rows(value: object, what: str, reason: str) -> tuple[Any, ...]:
        if value is None or isinstance(value, (str, bytes)):
            raise BuildingError(
                reason, f"{where}: {what} must be a sequence; got {value!r}.")
        try:
            return tuple(value)  # type: ignore[call-overload]
        except TypeError as exc:
            raise BuildingError(
                reason, f"{where}: {what} must be a sequence; got {value!r}."
            ) from exc

    level_rows = rows(levels, "levels", "levels-order")
    try:
        out_levels = tuple(float(v) for v in level_rows)
    except (TypeError, ValueError) as exc:
        raise BuildingError(
            "levels-order", f"{where}: levels must be numbers; got {levels!r}."
        ) from exc
    return (out_levels, rows(names, "names", "names-count"),
            rows(grids, "grids", "bad-point"))


def _as_tol(tol: object) -> object:
    """A real number as a float; anything else as given (``bad-tol`` later)."""
    if isinstance(tol, numbers.Real) and not isinstance(tol, bool):
        return float(tol)
    return tol


def _check_head(
    up: object, tol: object, levels: tuple[float, ...],
    names: tuple[Any, ...], n_grids: int, where: str,
) -> float:
    """The rules before the grid rows, in order: ``bad-up``, ``bad-tol``,
    ``empty``, the levels, the level names. Returns ``tol``."""
    if not isinstance(up, str) or up not in UP_VALUES:
        raise BuildingError(
            "bad-up", f"{where}: up must be one of {UP_VALUES!r}; got {up!r}.")
    if (not isinstance(tol, float) or not math.isfinite(tol) or tol <= 0.0):
        raise BuildingError(
            "bad-tol",
            f"{where}: tol must be a finite float above 0; got {tol!r}.")
    n_levels = len(levels)
    if n_levels == 0 and n_grids == 0:
        raise BuildingError(
            "empty", f"{where}: a registration holds at least one level or "
            "one grid line.")
    if n_levels:
        check_levels(levels, where, tol=tol)
    if len(names) != n_levels:
        raise BuildingError(
            "names-count",
            f"{where}: names has {len(names)} entries; levels has "
            f"{n_levels} (one name per level, the base first).")
    for name in names:
        _name_rule(name, "level name", where)
    level_names(names, n_levels, where)
    return tol


def build_registration(
    *,
    tol: float,
    levels: Sequence[float] = (),
    names: Sequence[str] = (),
    grids: Sequence[tuple[str, str, Sequence[float], Sequence[float]]] = (),
    up: str = "+z",
) -> BuildingRegistration:
    """A registration from plain rows, ``grids`` as ``(name, family, p0,
    p1)`` tuples, refused in the documented order: ``bad-up``, ``bad-tol``,
    ``empty``, the levels, the level names, then each grid line whole
    (name, family, points, ``duplicate``, ``zero-length``) before the
    next. The
    ``/building`` reader builds through it, so a zone with several faults
    names the same first reason as :func:`check_registration`.
    """
    where = "BuildingRegistration"
    lv, nm, rows = _rows(levels, names, grids)
    tol_f = _check_head(up, _as_tol(tol), lv, nm, len(rows), where)
    lines = []
    seen: set[str] = set()
    for row in rows:
        try:
            name, family, p0, p1 = row
        except (TypeError, ValueError) as exc:
            raise BuildingError(
                "bad-point",
                f"{where}: a grid row is (name, family, p0, p1); got {row!r}."
            ) from exc
        line = GridLine(name=name, family=family, p0=p0, p1=p1)
        _check_grid_row(line, seen, tol_f, where)
        lines.append(line)
    return BuildingRegistration(
        levels=lv, names=nm, grids=tuple(lines), tol=tol, up=up)


def check_registration(reg: BuildingRegistration) -> None:
    """Refuse ``reg`` with :class:`BuildingError` unless every rule holds.

    The constructor calls it, and so does every writer before it opens a
    file, so a registration altered after construction is still refused.
    The order is the order the reasons are listed in
    ``building_cases.json``: ``bad-up``, ``bad-tol``, ``empty``, the levels
    rules, the level names, then the grid lines.
    """
    where = "BuildingRegistration"
    tol = _check_head(reg.up, reg.tol, reg.levels, reg.names, len(reg.grids), where)
    seen: set[str] = set()
    for line in reg.grids:
        _check_grid_row(line, seen, tol, where)


def _check_grid_row(line: object, seen: set[str], tol: float, where: str) -> None:
    """One grid row, every rule in order: a ``GridLine``, its name, its
    family, its points, a name not in ``seen`` (then added), and a length
    above ``tol``. Every row is checked whole before the next one, so the
    first faulty row names the reason."""
    if not isinstance(line, GridLine):
        raise BuildingError(
            "bad-point", f"{where}: grids holds {line!r}, not a GridLine.")
    line_where = f"{where}: grid {line.name!r}"
    _name_rule(line.name, "grid name", line_where)
    _name_rule(line.family, "family", line_where)
    p0 = plan_point(line.p0, "p0", line_where)
    p1 = plan_point(line.p1, "p1", line_where)
    if line.name in seen:
        raise BuildingError(
            "duplicate", f"{where}: two grid lines are named {line.name!r}.")
    seen.add(line.name)
    if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) <= tol:
        raise BuildingError(
            "zero-length",
            f"{line_where}: |p1 - p0| must exceed tol={tol!r}; got "
            f"p0={p0}, p1={p1}.")


# ---------------------------------------------------------------------------
# The declarations (the g.building verbs, ADR 0143 S2b)
# ---------------------------------------------------------------------------

#: The tolerance a declaration is checked with before a snapshot resolves
#: its own: the smallest positive normal float, so the rules that read
#: ``tol`` (a level spacing, a grid line's length) refuse only a spacing or
#: a length of zero.  Never stored: a registration takes the declared
#: ``tol`` or the one :func:`default_tol` resolves when a snapshot freezes.
VERB_TOL: float = sys.float_info.min


@dataclass(frozen=True, kw_only=True)
class Levels:
    """The levels one ``g.building.levels()`` call declared.

    ``elevations`` are the levels along ``up``, base first; ``names`` holds
    one name per level (``Base, Story1, ...`` when declared as ``None``);
    ``tol`` is the declared tolerance, or ``None`` for the one the snapshot
    resolves (:func:`default_tol`).  Built only through the registration
    rules (:func:`build_registration`), so an instance always holds them
    under its own ``tol`` (or :data:`VERB_TOL`).
    """

    elevations: tuple[float, ...]
    names: tuple[str, ...] | None = None
    tol: float | None = None

    def __post_init__(self) -> None:
        where = "Levels"
        elevations, _, _ = _rows(self.elevations, (), ())
        if not elevations:
            check_levels(elevations, where)  # levels-count
        names = (level_names(None, len(elevations), where)
                 if self.names is None else _rows((), self.names, ())[1])
        tol = None if self.tol is None else _as_tol(self.tol)
        reg = build_registration(
            tol=VERB_TOL if tol is None else tol,  # type: ignore[arg-type]
            levels=elevations, names=names)
        object.__setattr__(self, "elevations", reg.levels)
        object.__setattr__(self, "names", reg.names)
        object.__setattr__(self, "tol", None if tol is None else reg.tol)


def default_tol(coords: object) -> float:
    """``1e-6 * max(d, 1)``, ``d`` the diagonal of the bounding box of
    ``coords`` (``(N, 3)``; ``0`` when there are no nodes): the tolerance a
    snapshot resolves when no ``levels(..., tol=)`` declared one, the rule
    ``opensees/building.py`` applies to its own ``tol=None``."""
    xyz = np.asarray(coords, dtype=np.float64)
    span = (float(np.linalg.norm(xyz.max(axis=0) - xyz.min(axis=0)))
            if xyz.size else 0.0)
    return 1e-6 * max(span, 1.0)


def registration_from(
    base: BuildingRegistration | None,
    declarations: Iterable[Levels | GridLine],
    *,
    tol: float,
) -> BuildingRegistration | None:
    """``base`` with ``declarations`` added in order, checked whole.

    A :class:`Levels` sets the levels, and is refused with
    ``levels-redeclared`` when ``base`` or an earlier declaration already
    set them; a :class:`GridLine` is appended after ``base``'s lines.  The
    tolerance is the last declared ``Levels.tol``, else ``base.tol``, else
    ``tol``.  Every other rule is :func:`build_registration`'s, so a
    declaration is refused with the reason a stored zone would be.
    ``None`` when there is no ``base`` and nothing was declared.
    """
    if base is not None:
        check_registration(base)
        levels, names = base.levels, base.names
        lines = list(base.grids)
        resolved = base.tol
    else:
        levels, names, lines, resolved = (), (), [], tol
    declared: float | None = None
    for defn in declarations:
        if isinstance(defn, Levels):
            if levels:
                raise BuildingError(
                    "levels-redeclared",
                    f"BuildingRegistration: the levels are already declared "
                    f"({list(levels)}); a building has one ladder.  Call "
                    f"g.building.clear() first to replace it.")
            levels, names = defn.elevations, defn.names or ()
            if defn.tol is not None:
                declared = defn.tol
        elif isinstance(defn, GridLine):
            lines.append(defn)
        else:
            raise TypeError(
                f"registration_from: {type(defn).__name__} is not a "
                f"building declaration (Levels or GridLine).")
    if not levels and not lines:
        return None
    return build_registration(
        tol=resolved if declared is None else declared,
        levels=levels, names=names,
        grids=[(g.name, g.family, g.p0, g.p1) for g in lines])


def snapshot_registration(
    fem: "FEMData", declarations: Iterable[Levels | GridLine],
) -> BuildingRegistration | None:
    """``fem``'s registration with ``declarations`` added, ``tol``
    resolved from ``fem``'s nodes (:func:`default_tol`) when neither the
    registration nor a declaration fixes one.  What a snapshot freezes,
    and what the chain-phase router adds to a loaded model."""
    return registration_from(
        fem.building, declarations, tol=default_tol(fem.nodes.coords))
