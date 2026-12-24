"""The Level-A driver of ADR 0136: one fresh session per iteration (D1, D6).

Per iteration ``k`` the driver

1. opens a new ``apeGmsh`` session and calls ``build(g, size_field)``
   (``size_field`` is ``None`` at ``k = 0``);
2. refuses a ``g.mesh_selection`` set, a carried ``g.decouple_node`` def, a
   partitioned mesh and a broker taken inside ``build`` (INV-1, INV-2);
3. runs the after-rebuild checks: sliver optimisation, the shape-quality
   floor, and straight edges when the mesh is second order. gmsh optimises
   slivers on the linear mesh only, so on a second-order mesh the first step
   is ``build``'s, before it raises the order; the floor still holds there;
4. takes the broker and, when a size field was applied and the element count
   misses ``budget`` by more than ``budget_tol``, rebuilds **once** on a fresh
   session with ``size_field.rescaled(count)``, never rescaled again.
   What the rescale warned is passed on unchanged (the same instance),
   also when the rebuild raises, and a measured count that still misses
   the budget is always warned as :class:`AdaptMeasuredBudgetWarning`.
   The rescale is held to ``r_max``: no size goes past the one the field
   asks for where every ratio is ``r_max``. When every size is there
   already (a budget below what ``r_max`` can reach) nothing is left to
   rescale, so the mesh is kept and the miss is warned;
5. checks INV-2 (every constraint, displacement, load and mass resolves to
   a non-empty set on the same geometric entities as at ``k - 1``, every
   constraint and displacement declares the same values, every decoupled
   node stays where it was, every load and mass
   total stays within ``load_rtol`` of iteration 0's gross magnitude, and
   ``g.building`` declares the same levels and grid lines)
   and writes the model archive ``<study>-k<k>.h5``;
6. calls ``run(fem, k)``. An exception propagates;
7. unless the run returned :class:`RunFailed`, calls
   ``estimate(product, fem, k)`` and checks ``eta`` (real, length, finite,
   non-negative) before anything is meshed again;
8. asks the stop predicate (a failed run included: ``history[-1].failed``
   marks it), writes the iteration's row of ``<study>.variants.json``, and,
   unless it stopped, builds the next size field on session ``k`` (a read;
   the session is closed after it). After a failed run that did not stop,
   the next iteration reuses the same size field.

Only the size field crosses from session ``k`` to ``k + 1``: session ``k``
ends, and gmsh is finalized with it, before session ``k + 1`` begins, so no
gmsh option or view carries over. A gmsh held by another session would keep
them, and is refused (``gmsh-held``) before every build. Besides,
``g.mesh.adapt.apply`` switches off the gmsh sizing options of
:data:`SIZING_OPTIONS` process-wide; the driver snapshots them when each
session opens and restores them before it ends. The size-field operations go
through a hook (:class:`MeshAdaptHook`, which calls ``g.mesh.adapt``, ADR
0136 S2); a study or a test may pass its own.
"""
from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import gmsh
import numpy as np

from apeGmsh._core import apeGmsh
from apeGmsh.core._compose_errors import chain_phase_guard
from apeGmsh.mesh._mesh_adapt import _OTHER_SIZE_SOURCES as SIZING_OPTIONS
from apeGmsh.mesh._mesh_adapt import AdaptBudgetWarning, SizeField
from apeGmsh.results.user import VariantDef, write_variants
from apeGmsh.results.user._names import name_problem
from apeGmsh.results.user._variants import path_problem

from ._estimators import Estimator
from ._invariants import (
    AdaptError,
    AdaptRefused,
    DeclarationCensus,
    census,
    compare,
    refuse_build_state,
)

__all__ = [
    "AdaptBudgetWarning",
    "AdaptMeasuredBudgetWarning",
    "AdaptError",
    "AdaptRefused",
    "Iteration",
    "MeshAdaptHook",
    "RunFailed",
    "Study",
    "converge",
]

#: Stop reasons written to the ``stop`` param of a D6 row.
CONTINUE = "continue"
TARGET = "target"
PREDICATE = "predicate"
MAX_ITER = "max_iter"


class AdaptMeasuredBudgetWarning(AdaptBudgetWarning):
    """The *measured* element count misses the budget, and the driver will
    not rescale (again).

    Warned whenever the rebuild on the rescaled field measures a count off
    the budget by more than ``budget_tol``, or ``r_max`` leaves the rescale
    no size to change, whether or not the field warned:
    ``g.mesh.adapt`` promises no count, and an estimate that varies strongly
    between elements can miss the budget by a third with no other warning.
    The :class:`AdaptBudgetWarning` of ``g.mesh.adapt`` carries the count it
    expects; this subclass carries the count gmsh gave, as
    ``measured_count`` (and as ``expected_count`` too, for code that reads
    the base class). A filter on :class:`AdaptBudgetWarning` catches both;
    the class, or the ``measured_count`` attribute, tells them apart.
    """

    def __init__(self, message: str, measured_count: float, budget: int) -> None:
        super().__init__(message, measured_count, budget)
        self.measured_count = int(measured_count)


@dataclass(frozen=True)
class RunFailed:
    """The product a ``run`` returns when its analysis failed (R2).

    The driver records it (``Iteration.failed``), asks the stop predicate
    with it in the history, and, unless the predicate stops, runs one more
    iteration on the same size field. The error target never counts a failed
    run, and :attr:`Study.converged` is ``False`` when the last run failed.
    """

    reason: str

    def __post_init__(self) -> None:
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError(
                f"RunFailed(reason=...) needs a non-empty string; got {self.reason!r}")


@dataclass(frozen=True)
class Iteration:
    """One iteration as the stop predicate sees it (R3).

    ``product`` is what ``run`` returned, unchanged. ``n_elements`` counts the
    broker's elements of the highest dimension (the count the budget refers
    to); ``eta`` covers every broker element. ``global_estimate`` is
    ``sqrt(sum(eta**2))``, ``None`` for a failed run. ``budget_ratio`` is
    ``n_elements / budget`` when a size field was applied, else ``None``.
    """

    k: int
    product: Any
    n_elements: int
    global_estimate: Optional[float]
    wall_time: float
    archive: Path
    failed: Optional[RunFailed] = None
    budget_ratio: Optional[float] = None
    rescaled: bool = False


@dataclass(frozen=True)
class Study:
    """The finished loop: its history, why it stopped, and its manifest."""

    history: tuple[Iteration, ...]
    stop_reason: str
    manifest: Path

    @property
    def converged(self) -> bool:
        """The predicate (or the target) fired on a run that did not fail."""
        return (self.stop_reason in (TARGET, PREDICATE)
                and self.history[-1].failed is None)


class MeshAdaptHook:
    """The size-field operations the driver calls, on ``g.mesh.adapt``.

    A replacement implements the same four methods; each takes the session
    ``g`` of the iteration first. When its ``size_field`` returns a
    :class:`~apeGmsh.mesh._mesh_adapt.SizeField`, the driver calls it a second
    time with an all-zero estimate, for the sizes at ``r_max``, and holds the
    budget rescale to them. Any other field must hold its own ``rescaled`` to
    the ``r_max`` that ``size_field`` was given.
    """

    def size_field(self, g: Any, eta: np.ndarray, **kwargs: Any) -> Any:
        """``g.mesh.adapt.size_field(eta, **kwargs)`` on iteration k's session."""
        return g.mesh.adapt.size_field(eta, **kwargs)

    def optimize_slivers(self, g: Any) -> None:
        g.mesh.adapt.optimize_slivers()

    def check_quality(self, g: Any, floor: Optional[float]) -> None:
        """``check_quality(floor)``; ``None`` takes ``g.mesh.adapt``'s default."""
        if floor is None:
            g.mesh.adapt.check_quality()
        else:
            g.mesh.adapt.check_quality(floor)

    def check_straight_order2(self, g: Any) -> None:
        g.mesh.adapt.check_straight_order2()


def _mesh_order() -> int:
    """The highest element order in the current gmsh model's mesh."""
    return max((int(gmsh.model.mesh.getElementProperties(t)[2])
                for t in gmsh.model.mesh.getElementTypes()), default=0)


def _domain_count(fem: Any) -> int:
    """Broker elements of the highest dimension present."""
    groups = list(fem.elements)
    top = max(grp.dim for grp in groups)
    return sum(len(grp) for grp in groups if grp.dim == top)


def _checked_eta(eta: Any, n: int, k: int) -> np.ndarray:
    """R1: one finite, non-negative float per broker element, else raise."""
    try:
        raw = np.asarray(eta)
        # numpy drops an imaginary part with only a warning. An object array
        # may hold it in a Python, a numpy or a 0-d array entry.
        if np.iscomplexobj(raw) or (raw.dtype == object and any(
                np.iscomplexobj(v) for v in raw.flat)):
            raise AdaptRefused(
                "eta-complex", f"iteration {k}: estimate returned complex values; "
                               f"eta is one real number per element (take the "
                               f"modulus or the real part in estimate)")
        arr = np.array(raw, dtype=float)
    except (TypeError, ValueError) as exc:
        raise AdaptRefused(
            "eta-type", f"iteration {k}: estimate returned {type(eta).__name__}, "
                        f"not an array of floats ({exc})") from exc
    if arr.ndim != 1 or arr.shape[0] != n:
        raise AdaptRefused(
            "eta-length", f"iteration {k}: estimate returned shape {arr.shape}; the "
                          f"broker has {n} elements, so eta needs shape ({n},)")
    bad = np.flatnonzero(~np.isfinite(arr))
    if bad.size:
        raise AdaptRefused(
            "eta-not-finite", f"iteration {k}: eta[{bad[0]}] = {arr[bad[0]]} "
                              f"({bad.size} non-finite entries)")
    neg = np.flatnonzero(arr < 0)
    if neg.size:
        raise AdaptRefused(
            "eta-negative", f"iteration {k}: eta[{neg[0]}] = {arr[neg[0]]} "
                            f"({neg.size} negative entries)")
    arr.setflags(write=False)
    return arr


def _positive(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(value) or value <= 0:
        raise AdaptRefused("bad-argument", f"{name}={value!r} must be a positive finite number")
    return float(value)


class _Loop:
    """One call of :func:`converge`: its arguments and its running state."""

    def __init__(self, build: Callable[[Any, Any], Any], hook: Any, *, study: str,
                 units: Any, quality_floor: Optional[float]) -> None:
        self.build = build
        self.hook = hook
        self.study = study
        self.units = units
        self.quality_floor = quality_floor
        #: Decoupled-node defs of every session so far (identity, INV-2).
        self.seen_decoupled: list[Any] = []
        #: The open session and its sizing options as they were when it opened.
        self._open: Optional[tuple[Any, dict[str, float]]] = None

    def end(self, g: Any) -> None:
        """End session ``g``, its :data:`SIZING_OPTIONS` restored first.

        Ending a session that already ended (or never opened here) only
        calls ``g.end()``.
        """
        if self._open is not None and self._open[0] is g:
            saved = self._open[1]
            self._open = None
            if gmsh.isInitialized():
                for option, value in saved.items():
                    gmsh.option.setNumber(option, value)
        g.end()

    def rebuild(self, k: int, size_field: Any) -> tuple[Any, Any]:
        """A fresh session for iteration ``k``, built, checked and extracted.

        The session is returned open; on any raise it is closed first.

        gmsh must be finalized when the session opens: options and views are
        process-wide, and ``g.end()`` resets them only when no other session
        holds gmsh. A held gmsh would carry iteration ``k``'s options and
        views (a size field's, a ``build``'s) into ``k + 1``, so it is refused.
        """
        if gmsh.isInitialized():
            raise AdaptRefused(
                "gmsh-held",
                f"iteration {k}: gmsh is still initialized before the fresh "
                f"session opens (another apeGmsh session, or a gmsh.initialize(), "
                f"holds it), so gmsh options and views would carry over from the "
                f"previous session. Close every other session, and any session "
                f"build(g) opens, before calling converge")
        g = apeGmsh(model_name=f"{self.study}-k{k}", units=self.units, verbose=False,
                    overwrite=False, _artifacts=False)
        g.begin()
        self._open = (g, {option: gmsh.option.getNumber(option)
                          for option in SIZING_OPTIONS})
        try:
            self.build(g, size_field)
            # INV-1: a broker taken inside build() would make every mesh verb
            # below raise; ChainPhaseError stays the guard, named here.
            chain_phase_guard(
                g, f"apeGmsh.adapt iteration {k}: build(g) called get_fem_data(), "
                   f"but the driver must check the mesh before the broker exists")
            refuse_build_state(g, k, self.seen_decoupled)
            second_order = _mesh_order() >= 2
            if not second_order:
                self.hook.optimize_slivers(g)
            self._check(k, "quality", lambda: self.hook.check_quality(g, self.quality_floor))
            if second_order:
                self._check(k, "straightness", lambda: self.hook.check_straight_order2(g))
            fem = g.mesh.queries.get_fem_data()
            self.seen_decoupled.extend(g.decoupled_nodes.node_defs)
            if len(fem.elements) == 0:
                raise AdaptRefused("empty-mesh", f"iteration {k}: build(g) left no elements")
            return g, fem
        except BaseException:
            self.end(g)
            raise

    @staticmethod
    def _check(k: int, what: str, check: Callable[[], None]) -> None:
        try:
            check()
        except AdaptError:
            raise
        except Exception as exc:
            raise AdaptRefused(
                what, f"iteration {k}: the mesh failed the {what} check after "
                      f"the rebuild: {type(exc).__name__}: {exc}") from exc


def converge(
    build: Callable[[Any, Any], Any],
    run: Callable[[Any, int], Any],
    estimate: Estimator,
    *,
    study: str,
    folder: "str | Path",
    max_iter: int,
    budget: int,
    h_min: float,
    h_max: float,
    r_min: float,
    r_max: float,
    p: float,
    grade: float,
    load_rtol: float,
    target: Optional[float] = None,
    stop: Optional[Callable[[Sequence[Iteration]], bool]] = None,
    budget_tol: float = 0.2,
    quality_floor: Optional[float] = None,
    units: Any = None,
    size_field_hook: Any = None,
) -> Study:
    """Run a Level-A mesh-convergence study (ADR 0136 D1, D6).

    Parameters
    ----------
    build
        ``build(g, size_field)`` authors geometry, labels, sizing,
        declarations and the mesh on the fresh session ``g``; it applies a
        non-``None`` ``size_field`` with ``g.mesh.adapt.apply(size_field)``.
        It must not call ``get_fem_data`` (refused, INV-1), create
        ``g.mesh_selection`` sets (refused, INV-2) or leave the mesh
        partitioned (refused, INV-2 and #3525). Meshing twice is harmless:
        the last mesh is the one checked and extracted. The driver optimises
        slivers on a linear mesh; a ``build`` that raises the order calls
        ``g.mesh.adapt.optimize_slivers()`` itself before
        ``g.mesh.generation.set_order(2)``.
    run
        ``run(fem, k)`` runs the analysis and returns any product (R2), or a
        :class:`RunFailed`, which ``stop`` sees in the history. An exception
        propagates and writes no row.
    estimate
        ``estimate(product, fem, k) -> eta``, one non-negative real float per
        element of ``fem`` in broker order (R1). :func:`~apeGmsh.adapt.zz` and
        :func:`~apeGmsh.adapt.indicator` adapt ``results.error``.
    study, folder
        The manifest is ``<folder>/<study>.variants.json`` and iteration
        ``k``'s archive ``<folder>/<study>-k<k>.h5``. None of them may exist.
    max_iter
        The iteration limit (``>= 1``), required.
    budget, h_min, h_max, r_min, r_max, p, grade
        Passed to ``size_field`` (INV-5, R6). ``r_max = 1`` refines only.
        The budget rescale is held to ``r_max`` too: it asks no element for
        more than ``r_max`` times its size in the previous mesh, so a mesh
        above the budget can stay above it (warned). When every element is
        at ``r_max`` already, the mesh is kept and not rescaled.
    load_rtol
        INV-2's bound on how far a load's total force (and the sum of its nodal
        moments) may move from iteration 0's, relative to iteration 0's gross
        magnitude ``sum |f_i|`` (never the net total, which a pressure on a
        closed surface makes about zero); required, in ``(0, 1)``.
        It is a **discretisation bound**, not a coincidence tolerance: a
        load on a straight or flat boundary, or a body load on a volume the
        mesh fills exactly, keeps its total to round-off at any mesh, while a
        load on a curved boundary changes it with the chord error, which
        shrinks as the mesh refines. Set it to the change you accept between
        the coarsest and the finest mesh. A point load spread over every node
        of a curve or a surface grows with the node count, and fails INV-2 by
        design. Every constraint (each ``g.constraints`` kind), prescribed
        displacement and load must also resolve, on every iteration, to a
        non-empty set on the same geometric entities as the previous one
        (:class:`~apeGmsh.adapt.InvariantBroken`); its pair or record count
        may change. A constraint and a prescribed displacement must also
        declare the same values: ``dofs``, ``master_point``, the prescribed
        displacement, and every other argument, a stiffness or a
        ``tolerance`` included, compared exactly. An entity is its gmsh
        ``(dim, tag)``: geometry that changes under an unchanged tag (a face
        that grows between two builds) is not detected, except through a
        load's or a mass's total or a decoupled node's ``point=``. A load whose
        net total is zero hides a changed magnitude in the same way: a pressure
        on a closed surface, and a moment applied to a face
        (``g.loads.surface.force_resultant_center_mass(moment=...)``), which
        resolves to nodal forces that sum to zero and to no nodal moment. The
        moment compared is the sum of the nodal moments, not the moment of the
        nodal forces, so such a moment can triple and pass.
        A ``g.decouple_node`` must keep its coordinates (a ``point=``, the
        coordinates it resolves to), and a ``g.decouple_node_set`` its
        source entities, ``offset`` and ``tie_dofs``. A callable ``offset``
        is called again on the previous iteration's source coordinates and
        must return the same offsets there, so it must be a function of the
        coordinates it is given; a change that shows only at other
        coordinates is not detected.
        Contact, ``g.embed``, ``g.reinforce`` and ``g.rebar`` declarations
        are refused (``unchecked-declaration``). A mass
        (``g.masses``) is held as a load is, its total mass and its summed
        nodal rotary inertia in place of the force and moment: a point mass
        on a target that gains nodes, or a fixed ``rotational=`` on a
        distributed mass, grows with the node count and fails.
        ``g.building`` must declare the same levels and grid lines on every
        iteration.
    target, stop
        ``stop(history) -> bool`` ends the loop (R3). Without ``stop`` the
        loop ends when the global estimate reaches ``target``. One of the two
        is required; ``target`` is written to every row when given.
    budget_tol
        The relative miss of the budget that triggers the one rescale. The
        count after it can still miss, by a third or more when the estimate
        varies strongly between elements; that is warned
        (:class:`AdaptMeasuredBudgetWarning`), not refused.
    quality_floor
        Passed to ``check_quality``; ``None`` takes ``g.mesh.adapt``'s default.
    units
        The sessions' unit system, written to each archive.
    size_field_hook
        Replaces :class:`MeshAdaptHook` (the calls on ``g.mesh.adapt``).
    """
    for name, fn in (("build", build), ("run", run), ("estimate", estimate)):
        if not callable(fn):
            raise AdaptRefused("bad-argument", f"{name}={fn!r} is not callable")
    if stop is not None and not callable(stop):
        raise AdaptRefused("bad-argument", f"stop={stop!r} is not callable")
    if not isinstance(max_iter, int) or isinstance(max_iter, bool) or max_iter < 1:
        raise AdaptRefused("bad-argument", f"max_iter={max_iter!r} must be an int >= 1")
    if not isinstance(budget, int) or isinstance(budget, bool) or budget < 1:
        raise AdaptRefused("bad-argument", f"budget={budget!r} must be an int >= 1")
    h_lo, h_hi = _positive("h_min", h_min), _positive("h_max", h_max)
    r_lo, r_hi = _positive("r_min", r_min), _positive("r_max", r_max)
    _positive("p", p)
    if h_lo > h_hi or r_lo > r_hi or _positive("grade", grade) < 1:
        raise AdaptRefused(
            "bad-argument", f"need h_min <= h_max, r_min <= r_max and grade >= 1; got "
                            f"h=[{h_min}, {h_max}], r=[{r_min}, {r_max}], grade={grade}")
    if not 0 < _positive("budget_tol", budget_tol) < 1:
        raise AdaptRefused("bad-argument", f"budget_tol={budget_tol!r} must lie in (0, 1)")
    if not 0 < _positive("load_rtol", load_rtol) < 1:
        raise AdaptRefused("bad-argument", f"load_rtol={load_rtol!r} must lie in (0, 1)")
    if stop is None and target is None:
        raise AdaptRefused("no-stop", "give stop=<predicate> or target=<global error>")
    if target is not None:
        if isinstance(target, bool) or not isinstance(target, (int, float)) \
                or not math.isfinite(target) or target < 0:
            raise AdaptRefused("bad-argument", f"target={target!r} must be a finite number >= 0")

    if not isinstance(study, str) or name_problem(study) is not None or "/" in study:
        raise AdaptRefused(
            "bad-study", f"study={study!r}: a study label is a non-empty name with no "
                         f"'/' ({name_problem(study) if isinstance(study, str) else 'not a string'})")
    problem = path_problem(f"{study}-k0.h5")
    if problem is not None:
        raise AdaptRefused("bad-study", f"study={study!r}: its archive name {study}-k0.h5 is refused: {problem}")
    root = Path(folder)
    if not root.is_dir():
        raise AdaptRefused("bad-folder", f"folder={str(root)!r} is not a directory")
    manifest = root / f"{study}.variants.json"
    taken = [manifest] if manifest.exists() else []
    taken += [root / f"{study}-k{k}.h5" for k in range(max_iter)
              if (root / f"{study}-k{k}.h5").exists()]
    if taken:
        raise AdaptRefused(
            "study-exists", f"{', '.join(str(t) for t in taken)} already exist(s); the "
                            f"driver never overwrites a study. Use a new study label or folder")

    hook = MeshAdaptHook() if size_field_hook is None else size_field_hook
    loop = _Loop(build, hook, study=study, units=units, quality_floor=quality_floor)
    history: list[Iteration] = []
    size_field: Any = None
    ceiling: Optional[SizeField] = None
    previous: Optional[DeclarationCensus] = None
    first: Optional[DeclarationCensus] = None
    reason = MAX_ITER

    for k in range(max_iter):
        started = time.perf_counter()
        g, fem = loop.rebuild(k, size_field)
        try:
            n = _domain_count(fem)
            ratio: Optional[float] = None
            rescaled = False
            if size_field is not None:
                ratio = n / budget
                if abs(ratio - 1.0) > budget_tol:
                    said: list[warnings.WarningMessage] = []
                    try:
                        with warnings.catch_warnings(record=True) as said:
                            warnings.simplefilter("always")
                            field = _held(size_field.rescaled(n), ceiling)
                        rescaled = ceiling is None or not np.array_equal(
                            field.sizes, size_field.sizes)
                        if rescaled:
                            loop.end(g)
                            g, fem = loop.rebuild(k, field)
                    except BaseException:
                        _pass_on(said)  # a failed rebuild keeps the field's report
                        raise
                    if rescaled:
                        n = _domain_count(fem)
                        ratio = n / budget
                        _report_rescale(said, k, n, budget, budget_tol)
                    else:
                        _pass_on(said)
                        _warn_miss(k, n, budget, budget_tol,
                                   f"every size is already at its bound "
                                   f"(r_max={r_max}, h_min={h_min}, h_max={h_max}), "
                                   f"so a rescale changes nothing and the mesh is kept")

            current = census(g, fem)
            compare(previous, current, k, load_rtol=load_rtol, base=first)
            first = current if first is None else first
            previous = current

            archive = f"{study}-k{k}.h5"
            g.save(root / archive)
            product = run(fem, k)

            failed = product if isinstance(product, RunFailed) else None
            eta: Optional[np.ndarray] = None
            if failed is None:
                eta = _checked_eta(estimate(product, fem, k), len(fem.elements), k)
            rec = Iteration(k=k, product=product, n_elements=n,
                            global_estimate=(None if eta is None
                                             else float(np.sqrt(np.sum(eta * eta)))),
                            wall_time=time.perf_counter() - started,
                            archive=root / archive, failed=failed,
                            budget_ratio=ratio, rescaled=rescaled)
            history.append(rec)
            if stop is not None:
                # Asked on a failed run too: history[-1].failed marks it, and
                # Study.converged is False whenever the last run failed.
                fired = stop(tuple(history))
                if not isinstance(fired, (bool, np.bool_)):
                    raise AdaptRefused(
                        "bad-stop", f"iteration {k}: stop(history) returned "
                                    f"{type(fired).__name__}, not a bool")
                reason = PREDICATE if fired else CONTINUE
            elif rec.global_estimate is None:
                reason = CONTINUE  # the error target never counts a failed run
            else:
                assert target is not None
                reason = TARGET if rec.global_estimate <= target else CONTINUE
            if reason == CONTINUE and k == max_iter - 1:
                reason = MAX_ITER
            _write_row(manifest, rec, archive, reason, target, study)
            if reason != CONTINUE:
                break
            if eta is None:
                continue  # a failed run: one more iteration, on the same size field
            law = dict(p=p, budget=budget, h_min=h_min, h_max=h_max,
                       r_min=r_min, r_max=r_max, grade=grade)
            size_field = hook.size_field(g, eta, **law)
            ceiling = _ceiling(hook, g, size_field, len(eta), law)
        finally:
            loop.end(g)

    return Study(history=tuple(history), stop_reason=reason, manifest=manifest)


def _ceiling(hook: Any, g: Any, field: Any, n: int,
             law: dict[str, Any]) -> Optional[SizeField]:
    """The largest sizes ``r_max`` allows on the mesh ``field`` was read from:
    the field of an all-zero estimate, whose every ratio is ``r_max``.
    ``None`` for a hook's own field, which holds its own rescale."""
    if not isinstance(field, SizeField):
        return None
    with warnings.catch_warnings():
        # Its count is not a mesh anybody asked for.
        warnings.simplefilter("ignore", AdaptBudgetWarning)
        top = hook.size_field(g, np.zeros(n), **law)
    if not isinstance(top, SizeField) or top.sizes.shape != field.sizes.shape:
        raise AdaptRefused(
            "size-field", f"size_field returned a SizeField for the estimate and "
                          f"{top!r} for an all-zero one on the same mesh, so the "
                          f"rescale cannot be held to r_max")
    return top


def _held(field: Any, ceiling: Optional[SizeField]) -> Any:
    """``field`` with no size above ``ceiling``'s (R6). The smaller of two
    graded fields is graded."""
    if ceiling is None or not (np.any(field.sizes > ceiling.sizes)
                               or np.any(field.element_sizes > ceiling.element_sizes)):
        return field
    held = replace(field, sizes=np.minimum(field.sizes, ceiling.sizes),
                   element_sizes=np.minimum(field.element_sizes, ceiling.element_sizes))
    # A rescale by 1 keeps the sizes and recomputes predicted_count from them.
    return held.rescaled(held.budget)


def _pass_on(said: Sequence[warnings.WarningMessage]) -> None:
    """Warn recorded warnings again unchanged: the same instance, so its
    class and attributes (``expected_count`` and ``budget``) reach the
    caller."""
    for w in said:
        warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)


def _report_rescale(said: Sequence[warnings.WarningMessage], k: int, n: int,
                    budget: int, budget_tol: float) -> None:
    """Report the one rescale after its rebuild.

    ``said`` holds what ``size_field.rescaled(count)`` warned; each is
    warned again unchanged (:func:`_pass_on`). ``AdaptBudgetWarning``
    there says a size bound binds and carries the count it *expects*; it
    promises nothing about the count gmsh gives. The rebuild's *measured*
    count is the guarantee: whenever it misses the budget by more than
    ``budget_tol``, the driver warns :class:`AdaptMeasuredBudgetWarning`
    with it, whether or not the field warned.
    """
    _pass_on(said)
    if abs(n / budget - 1.0) > budget_tol:
        _warn_miss(k, n, budget, budget_tol,
                   "it misses the budget after the one rescale and is not "
                   "rescaled again", stacklevel=4)


def _warn_miss(k: int, n: int, budget: int, budget_tol: float, why: str,
               stacklevel: int = 3) -> None:
    warnings.warn(AdaptMeasuredBudgetWarning(
        f"apeGmsh.adapt iteration {k}: the mesh has {n} elements against a "
        f"budget of {budget} (ratio {n / budget:.3f}, tolerance {budget_tol}); "
        f"{why}", n, budget), stacklevel=stacklevel)


def _write_row(manifest: Path, rec: Iteration, archive: str, reason: str,
               target: Optional[float], study: str) -> None:
    """D6: one row per iteration, after its archive exists."""
    params: dict[str, Any] = {"k": rec.k, "elements": rec.n_elements, "stop": reason}
    if rec.global_estimate is not None:
        params["error"] = rec.global_estimate
    if target is not None:
        params["target"] = float(target)
    if rec.failed is not None:
        params["run_failed"] = rec.failed.reason
    if rec.budget_ratio is not None:
        params["budget_ratio"] = rec.budget_ratio
        params["rescaled"] = rec.rescaled
    write_variants(manifest, [VariantDef(label=f"{study}-k{rec.k}", path=archive, params=params)])
