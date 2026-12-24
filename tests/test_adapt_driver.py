"""ADR 0136 S3: the Level-A driver ``apeGmsh.adapt.converge``.

Most tests run the loop through a stub size-field hook passed as the driver's
own ``size_field_hook=`` argument; gmsh is never monkeypatched. The stub's
field is a mesh division count that ``build`` reads; each test asserts what
the driver hands the hook and what it records, so the oracle is the driver's
contract (R1-R3, R6 pass-through, the one rescale, D6 rows), not a mesh
measurement.

The section "on the real size field" runs ``g.mesh.adapt`` (S2) instead: the
prescribed-array and ``r_max = 1`` gates of ADR 0136 Amendment 1, the count
after the one rescale on a rough estimate, and a second-order study.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import pytest

from apeGmsh.adapt import (
    AdaptBudgetWarning,
    AdaptMeasuredBudgetWarning,
    AdaptRefused,
    InvariantBroken,
    Iteration,
    MeshAdaptHook,
    RunFailed,
    converge,
    indicator,
    zz,
)
from apeGmsh.core._compose_errors import ChainPhaseError
from apeGmsh.mesh import _mesh_adapt
from apeGmsh.results.user import VariantsWriteRefused, read_variants


# ── the stub size-field hook ─────────────────────────────────────────

@dataclass(frozen=True)
class StubField:
    """A size field as plain data: the box's transfinite division count."""

    n: int
    budget: int
    rescale_n: Optional[int] = None
    rescaled_from: Optional[int] = None

    def rescaled(self, count: int) -> "StubField":
        return replace(self, n=self.rescale_n or self.n, rescale_n=None, rescaled_from=count)


class StubHook:
    """Records every call; ``size_field`` returns ``StubField(next_n)``."""

    def __init__(self, next_n: int = 4, rescale_n: Optional[int] = None,
                 quality_fails_at: Optional[int] = None) -> None:
        self.next_n = next_n
        self.rescale_n = rescale_n
        self.quality_fails_at = quality_fails_at
        self.calls: list[Any] = []
        self.fields: list[StubField] = []
        self.size_field_args: list[tuple[np.ndarray, dict]] = []
        self.rebuilds = 0

    def size_field(self, g: Any, eta: np.ndarray, **kwargs: Any) -> StubField:
        self.size_field_args.append((eta, kwargs))
        field = StubField(self.next_n, kwargs["budget"], rescale_n=self.rescale_n)
        self.fields.append(field)
        return field

    def optimize_slivers(self, g: Any) -> None:
        self.calls.append("slivers")
        self.rebuilds += 1

    def check_quality(self, g: Any, floor: Optional[float]) -> None:
        self.calls.append(("quality", floor))
        if self.quality_fails_at is not None and self.rebuilds - 1 == self.quality_fails_at:
            raise ValueError("min SICN 0.004 at element 17 is below the floor 0.1")

    def check_straight_order2(self, g: Any) -> None:
        self.calls.append("straight")


def box_build(log: list, *, order: int = 1):
    """``build(g, field)``: a unit box, ``field.n`` divisions (3 at k = 0)."""

    def build(g: Any, field: Optional[StubField]) -> None:
        log.append((g, field))
        n = 3 if field is None else field.n
        box = g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
        g.model.sync()
        g.mesh.structured.set_transfinite([(3, box)], n=n)
        g.mesh.generation.generate(3)
        if order == 2:
            g.mesh.generation.set_order(2)

    return build


def ones(product: Any, fem: Any, k: int) -> np.ndarray:
    return np.ones(len(fem.elements))


def kwargs(tmp_path, hook, **over: Any) -> dict:
    base = dict(study="box", folder=tmp_path, max_iter=3, budget=27,
                h_min=0.01, h_max=1.0, r_min=0.25, r_max=2.0, p=1.0, grade=1.5,
                load_rtol=1e-6, target=0.0, size_field_hook=hook)
    base.update(over)
    return base


def rows(tmp_path, study: str = "box") -> list[dict]:
    doc = json.loads((tmp_path / f"{study}.variants.json").read_text(encoding="utf-8"))
    return doc["variants"]


# ── R1: the estimate ─────────────────────────────────────────────────

def test_prescribed_eta_reaches_the_size_field_unchanged(tmp_path) -> None:
    """Gate (Amendment 1): the driver builds its field from exactly the
    estimator's array, with the study's arguments, on iteration k's session."""
    hook, log = StubHook(), []
    prescribed: dict[int, np.ndarray] = {}

    def estimate(product: Any, fem: Any, k: int) -> np.ndarray:
        prescribed[k] = np.linspace(0.0, 1.0, len(fem.elements)) + k
        return prescribed[k]

    study = converge(box_build(log), lambda fem, k: k, estimate,
                     **kwargs(tmp_path, hook, max_iter=2, r_max=1.0,
                              stop=lambda h: False, target=None))
    assert len(hook.size_field_args) == 1
    eta, kw = hook.size_field_args[0]
    np.testing.assert_array_equal(eta, prescribed[0])
    assert kw == dict(p=1.0, budget=27, h_min=0.01, h_max=1.0,
                      r_min=0.25, r_max=1.0, grade=1.5)
    # R6 pass-through: r_max = 1 reaches the size field as given.
    assert kw["r_max"] == 1.0
    # The next build got that field and nothing else from session 0.
    assert [f for _, f in log] == [None, hook.fields[0]]
    assert log[1][1] is hook.fields[0]
    assert log[0][0] is not log[1][0]
    assert not log[0][0].is_active and not log[1][0].is_active
    assert study.history[1].global_estimate == pytest.approx(
        float(np.sqrt(np.sum(prescribed[1] ** 2))))


@pytest.mark.parametrize("bad, reason", [
    (lambda n: np.ones(n - 1), "eta-length"),
    (lambda n: np.ones((n, 1)), "eta-length"),
    (lambda n: np.r_[np.ones(n - 1), -1e-3], "eta-negative"),
    (lambda n: np.r_[np.ones(n - 1), np.nan], "eta-not-finite"),
    (lambda n: np.r_[np.ones(n - 1), np.inf], "eta-not-finite"),
    (lambda n: ["a"] * n, "eta-type"),
    # numpy would drop the imaginary part with only a ComplexWarning.
    (lambda n: np.ones(n) + 1e-3j, "eta-complex"),
    (lambda n: np.ones(n, dtype=complex), "eta-complex"),
    (lambda n: [1.0] * (n - 1) + [1j], "eta-complex"),
    (lambda n: np.array([1.0] * (n - 1) + [np.complex128(1j)], dtype=object), "eta-complex"),
    (lambda n: np.array([np.array(1j)] + [1.0] * (n - 1), dtype=object), "eta-complex"),
])
def test_a_bad_eta_raises_before_meshing(tmp_path, bad, reason) -> None:
    """Gate (Amendment 1): wrong length, negative, NaN or inf raises before
    the next build, before the size field, and writes no row. So does a
    complex estimate, an all-real one included (card amendment 6)."""
    hook, log = StubHook(), []
    with pytest.raises(AdaptRefused) as info:
        converge(box_build(log), lambda fem, k: k,
                 lambda product, fem, k: bad(len(fem.elements)),
                 **kwargs(tmp_path, hook))
    assert info.value.reason == reason
    assert "iteration 0" in str(info.value)
    assert len(log) == 1 and hook.size_field_args == []
    assert not (tmp_path / "box.variants.json").exists()


# ── R2: the opaque product ───────────────────────────────────────────

def test_a_dict_product_passes_unchanged_to_estimate_and_stop(tmp_path) -> None:
    """Gate (Amendment 1): a product holding two per-element fields (Lower,
    Upper) reaches estimate and stop as the same object."""
    hook, products, seen_by_estimate, seen_by_stop = StubHook(), [], [], []

    def run(fem: Any, k: int) -> dict:
        n = len(fem.elements)
        product = {"lower": np.full(n, 1.0), "upper": np.full(n, 1.5 - 0.2 * k)}
        products.append(product)
        return product

    def estimate(product: dict, fem: Any, k: int) -> np.ndarray:
        seen_by_estimate.append(product)
        return product["upper"] - product["lower"]

    def stop(history) -> bool:
        seen_by_stop.append(tuple(h.product for h in history))
        return False

    study = converge(box_build([]), run, estimate,
                     **kwargs(tmp_path, hook, stop=stop, target=None))
    assert all(a is b for a, b in zip(seen_by_estimate, products))
    assert all(a is b for a, b in zip(seen_by_stop[-1], products))
    assert [h.product for h in study.history] == products
    assert all(isinstance(h, Iteration) for h in study.history)


def test_run_failed_leads_to_one_more_iteration_on_the_same_field(tmp_path) -> None:
    """Gate (Amendment 1): RunFailed is recorded, not converged, and the
    loop goes on with the size field the failed iteration used."""
    hook, log, stop_calls = StubHook(), [], []

    def run(fem: Any, k: int) -> Any:
        return RunFailed("no convergence at step 7") if k == 1 else {"k": k}

    study = converge(box_build(log), run, ones,
                     **kwargs(tmp_path, hook, max_iter=4,
                              stop=lambda h: stop_calls.append(len(h)) or h[-1].k == 2,
                              target=None))
    assert [h.k for h in study.history] == [0, 1, 2]
    assert study.history[1].failed == RunFailed("no convergence at step 7")
    assert study.history[1].global_estimate is None
    assert stop_calls == [1, 2, 3]  # asked on the failed iteration too
    assert log[2][1] is log[1][1] is hook.fields[0]  # same field, one more try
    assert study.stop_reason == "predicate" and study.converged
    written = rows(tmp_path)
    assert written[1]["params"]["run_failed"] == "no convergence at step 7"
    assert written[1]["params"]["stop"] == "continue"
    assert "error" not in written[1]["params"]


def test_the_predicate_sees_a_failed_run_and_can_stop_on_it(tmp_path) -> None:
    """ADR 0136 D1: a failed run is a product the predicate can recognise.
    The reviewer's reproducer: the same field fails every time, and a
    predicate that stops after two failures ends the loop there, by
    predicate, unconverged, instead of rebuilding the same mesh to max_iter."""
    hook, log, histories = StubHook(), [], []

    def stop(history: Any) -> bool:
        histories.append(history)
        return sum(h.failed is not None for h in history) >= 2

    study = converge(box_build(log), lambda fem, k: RunFailed("diverged at step 3"), ones,
                     **kwargs(tmp_path, hook, max_iter=6, stop=stop, target=None))
    assert [h.k for h in study.history] == [0, 1] and len(log) == 2
    assert [len(h) for h in histories] == [1, 2]
    assert histories[-1][-1].failed == RunFailed("diverged at step 3")
    assert study.stop_reason == "predicate" and not study.converged
    assert hook.size_field_args == []  # no estimate, so no new field after a failure
    assert [r["params"]["stop"] for r in rows(tmp_path)] == ["continue", "predicate"]


def test_the_error_target_never_counts_a_failed_run(tmp_path) -> None:
    """The default predicate: a failed run has no estimate and continues; the
    next run that succeeds is held to the target as usual."""
    study = converge(box_build([]),
                     lambda fem, k: RunFailed("diverged") if k == 0 else k, ones,
                     **kwargs(tmp_path, StubHook(), max_iter=3, target=1e9))
    assert [h.failed is not None for h in study.history] == [True, False]
    assert study.stop_reason == "target" and study.converged


def test_run_failed_at_the_limit_stops_unconverged(tmp_path) -> None:
    study = converge(box_build([]), lambda fem, k: RunFailed("diverged"), ones,
                     **kwargs(tmp_path, StubHook(), max_iter=2))
    assert study.stop_reason == "max_iter" and not study.converged
    assert [r["params"]["stop"] for r in rows(tmp_path)] == ["continue", "max_iter"]
    assert all(r["params"]["run_failed"] == "diverged" for r in rows(tmp_path))


def test_run_raising_propagates_and_writes_no_row(tmp_path) -> None:
    def run(fem: Any, k: int) -> Any:
        if k == 1:
            raise RuntimeError("solver crashed")
        return k

    with pytest.raises(RuntimeError, match="solver crashed"):
        converge(box_build([]), run, ones,
                 **kwargs(tmp_path, StubHook(), stop=lambda h: False, target=None))
    assert [r["label"] for r in rows(tmp_path)] == ["box-k0"]
    assert (tmp_path / "box-k1.h5").is_file()  # the archive precedes the row


def test_run_failed_needs_a_reason() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        RunFailed("  ")


def test_a_load_total_is_held_to_iteration_0_not_to_the_one_before(tmp_path) -> None:
    """INV-2: a total that grows 0.4 % per iteration is inside ``load_rtol`` of
    the step before every time, but 0.8 % from iteration 0 at k = 2."""
    state = {"k": -1}
    box = box_build([])

    def magnitude(xyz: Any) -> float:
        return 1.004 ** state["k"]

    def build(g: Any, field: Any) -> None:
        state["k"] += 1
        box(g, field)
        g.physical.add(1, [1], name="edge")
        g.loads.line("edge", magnitude=magnitude, name="Q")

    with pytest.raises(InvariantBroken) as info:
        converge(build, lambda fem, k: k, ones,
                 **kwargs(tmp_path, StubHook(), max_iter=4, load_rtol=0.005,
                          stop=lambda h: False, target=None))
    assert info.value.k == 2
    assert "total force" in str(info.value)
    assert [r["label"] for r in rows(tmp_path)] == ["box-k0", "box-k1"]


# ── R3: the stop predicate ───────────────────────────────────────────

def test_a_predicate_stops_at_the_iteration_it_names(tmp_path) -> None:
    """Gate (Amendment 1): the loop stops at the named iteration."""
    study = converge(box_build([]), lambda fem, k: k, ones,
                     **kwargs(tmp_path, StubHook(), max_iter=6,
                              stop=lambda h: len(h) == 3, target=None))
    assert [h.k for h in study.history] == [0, 1, 2]
    assert study.stop_reason == "predicate"
    assert [r["params"]["stop"] for r in rows(tmp_path)] == ["continue", "continue", "predicate"]


def test_a_predicate_that_never_fires_stops_at_the_limit(tmp_path) -> None:
    """Gate (Amendment 1): the reason is in the D6 row."""
    study = converge(box_build([]), lambda fem, k: k, ones,
                     **kwargs(tmp_path, StubHook(), max_iter=3,
                              stop=lambda h: False, target=None))
    assert len(study.history) == 3 and not study.converged
    assert study.stop_reason == "max_iter"
    assert rows(tmp_path)[-1]["params"]["stop"] == "max_iter"


def test_the_default_predicate_is_the_error_target(tmp_path) -> None:
    def estimate(product: Any, fem: Any, k: int) -> np.ndarray:
        eta = np.zeros(len(fem.elements))
        eta[0] = 4.0 / (k + 1)  # global estimate 4, 2, 1.33, ...
        return eta

    study = converge(box_build([]), lambda fem, k: k, estimate,
                     **kwargs(tmp_path, StubHook(), max_iter=5, target=2.0))
    assert [h.global_estimate for h in study.history] == [4.0, 2.0]
    assert study.stop_reason == "target" and study.converged
    assert rows(tmp_path)[-1]["params"]["target"] == 2.0


def test_stop_must_return_a_bool(tmp_path) -> None:
    with pytest.raises(AdaptRefused, match="bad-stop"):
        converge(box_build([]), lambda fem, k: k, ones,
                 **kwargs(tmp_path, StubHook(), stop=lambda h: "yes", target=None))


# ── D6: one row per iteration ────────────────────────────────────────

def test_each_iteration_is_a_variant_beside_its_archive(tmp_path) -> None:
    study = converge(box_build([]), lambda fem, k: k, ones,
                     **kwargs(tmp_path, StubHook(), max_iter=2, target=0.0))
    manifest = read_variants(study.manifest)
    assert manifest.refused == ()
    assert [(v.label, v.path) for v in manifest.variants] == [
        ("box-k0", "box-k0.h5"), ("box-k1", "box-k1.h5")]
    first, second = (v.params for v in manifest.variants)
    # eta = 1 on every broker element (8 points, 24 lines, 24 quads, 8 hexes).
    assert first == {"k": 0, "elements": 8, "stop": "continue",
                     "error": pytest.approx(math.sqrt(64)), "target": 0.0}
    assert second["k"] == 1 and second["elements"] == 27 and second["stop"] == "max_iter"
    assert second["budget_ratio"] == 1.0 and second["rescaled"] is False
    for h in study.history:
        assert h.archive.is_file()


# ── the one rescale ──────────────────────────────────────────────────

def test_a_budget_miss_rebuilds_once_with_the_rescaled_field(tmp_path) -> None:
    hook, log = StubHook(next_n=5, rescale_n=4), []  # 64 elements, then 27
    with warnings_as_errors():
        study = converge(box_build(log), lambda fem, k: k, ones,
                         **kwargs(tmp_path, hook, max_iter=2))
    assert [f.n if f else None for _, f in log] == [None, 5, 4]
    assert log[2][1].rescaled_from == 64
    assert study.history[1].rescaled and study.history[1].n_elements == 27
    assert rows(tmp_path)[1]["params"]["rescaled"] is True


def test_a_second_miss_is_reported_not_rescaled_again(tmp_path) -> None:
    hook, log = StubHook(next_n=5, rescale_n=6), []  # 64, then 125: both miss 27
    with pytest.warns(AdaptBudgetWarning, match="after the one rescale"):
        study = converge(box_build(log), lambda fem, k: k, ones,
                         **kwargs(tmp_path, hook, max_iter=2))
    assert len(log) == 3  # k0, k1, k1 rescaled; never a fourth build
    assert study.history[1].n_elements == 125
    assert rows(tmp_path)[1]["params"]["budget_ratio"] == pytest.approx(125 / 27)


CLIP = "the clip at h_max binds"


@dataclass(frozen=True)
class SayingField(StubField):
    """A field whose ``rescaled`` warns ``says()`` first, as S2's does when a
    size bound binds."""

    says: Any = None

    def rescaled(self, count: int) -> StubField:
        import warnings
        warnings.warn(self.says(), stacklevel=2)
        return super().rescaled(count)


class SayingHook(StubHook):
    def __init__(self, says: Any, **kw: Any) -> None:
        super().__init__(**kw)
        self.says = says

    def size_field(self, g: Any, eta: np.ndarray, **kwargs: Any) -> StubField:
        return SayingField(self.next_n, kwargs["budget"], rescale_n=self.rescale_n,
                           says=self.says)


def s2_says() -> AdaptBudgetWarning:
    return AdaptBudgetWarning(CLIP, 40.0, 27)


def caught(tmp_path, hook: StubHook) -> list:
    import warnings
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        converge(box_build([]), lambda fem, k: k, ones, **kwargs(tmp_path, hook, max_iter=2))
    return [w.message for w in got]


def said(tmp_path, hook: StubHook) -> list:
    return [(type(m), str(m)) for m in caught(tmp_path, hook)]


MISS_125 = ("apeGmsh.adapt iteration 1: the mesh has 125 elements against a budget of "
            "27 (ratio 4.630, tolerance 0.2); it misses the budget after the one rescale "
            "and is not rescaled again")


def test_s2s_budget_warning_passes_unchanged_and_the_measured_miss_is_warned(tmp_path) -> None:
    """S2's warning (a bound binds; the count it expects) reaches the caller
    as the same instance, its attributes kept, never rebuilt from one
    argument; the rebuild's measured miss is the driver's own warning, as S2
    promises nothing about the count gmsh gives (S2's third review). One
    filter catches both, and only the driver's has a ``measured_count``
    (card amendment 4)."""
    first, second = caught(tmp_path, SayingHook(s2_says, next_n=5, rescale_n=6))
    assert type(first) is AdaptBudgetWarning and str(first) == CLIP
    assert (first.expected_count, first.budget) == (40.0, 27)
    assert not hasattr(first, "measured_count")
    assert type(second) is AdaptMeasuredBudgetWarning and str(second) == MISS_125
    assert (second.measured_count, second.expected_count, second.budget) == (125, 125.0, 27)


def test_the_measured_miss_is_a_subclass_of_s2s_warning() -> None:
    """Card amendment 6: there is one AdaptBudgetWarning, S2's, and the
    driver's warning pickles with its own arguments."""
    import pickle

    assert AdaptBudgetWarning is _mesh_adapt.AdaptBudgetWarning
    assert issubclass(AdaptMeasuredBudgetWarning, _mesh_adapt.AdaptBudgetWarning)
    measured = pickle.loads(pickle.dumps(AdaptMeasuredBudgetWarning("missed", 125, 27)))
    assert (type(measured), str(measured), measured.measured_count, measured.budget) == (
        AdaptMeasuredBudgetWarning, "missed", 125, 27)


def test_s2s_budget_warning_alone_when_the_rebuild_hits(tmp_path) -> None:
    assert said(tmp_path, SayingHook(s2_says, next_n=5, rescale_n=4)) == [
        (AdaptBudgetWarning, CLIP)]


@pytest.mark.parametrize("category", [UserWarning, RuntimeWarning])
def test_an_unrelated_warning_keeps_its_category_and_does_not_carry_the_miss(
        tmp_path, category) -> None:
    """A UserWarning with no budget in it is passed on as it was; the miss
    is the driver's own AdaptBudgetWarning (Fable review of c96c6eff)."""
    assert said(tmp_path, SayingHook(lambda: category("units are not set"),
                                     next_n=5, rescale_n=6)) == [
        (category, "units are not set"), (AdaptMeasuredBudgetWarning, MISS_125)]


def test_a_rebuild_that_raises_keeps_the_fields_warning(tmp_path) -> None:
    """The rescaled rebuild fails its quality check: the error propagates,
    and what the rescale warned still reaches the caller."""
    import warnings
    hook = SayingHook(s2_says, next_n=5, rescale_n=4, quality_fails_at=2)
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        with pytest.raises(AdaptRefused) as info:
            converge(box_build([]), lambda fem, k: k, ones,
                     **kwargs(tmp_path, hook, max_iter=2))
    assert info.value.reason == "quality" and "iteration 1" in str(info.value)
    (only,) = [w.message for w in got]
    assert type(only) is AdaptBudgetWarning and only.expected_count == 40.0


@pytest.mark.parametrize("next_n", [3, 5])  # 8 or 64 elements against 27
def test_a_refine_only_study_is_rescaled_on_either_side_of_its_budget(
        tmp_path, next_n) -> None:
    """r_max = 1 does not switch the one rescale off. A field that is not a
    ``SizeField`` holds its own rescale to r_max, so the driver calls its
    ``size_field`` once and takes ``rescaled`` as it comes."""
    hook, log = StubHook(next_n=next_n, rescale_n=4), []
    with warnings_as_errors():
        study = converge(box_build(log), lambda fem, k: k, ones,
                         **kwargs(tmp_path, hook, max_iter=2, r_max=1.0))
    assert [f.n if f else None for _, f in log] == [None, next_n, 4]
    assert study.history[1].rescaled and study.history[1].n_elements == 27
    assert len(hook.size_field_args) == 1


def test_a_silent_rescale_that_hits_reports_nothing(tmp_path) -> None:
    assert said(tmp_path, StubHook(next_n=5, rescale_n=4)) == []


def test_the_sizing_options_are_restored_before_each_session_ends(tmp_path, monkeypatch) -> None:
    """``g.mesh.adapt.apply`` switches off gmsh's sizing options process-wide; a build
    here does the same. Every session, the rescaled one included, ends with
    them as they were when it opened (S2's third review)."""
    import gmsh

    from apeGmsh._core import apeGmsh as Session
    from apeGmsh.adapt._driver import SIZING_OPTIONS

    def options() -> tuple:
        return tuple(gmsh.option.getNumber(o) for o in SIZING_OPTIONS)

    opened, ended, changed = [], [], []
    begin, end = Session.begin, Session.end

    def recording_begin(self: Any, *a: Any, **kw: Any) -> Any:
        out = begin(self, *a, **kw)
        opened.append(options())
        return out

    def recording_end(self: Any, *a: Any, **kw: Any) -> Any:
        if self.is_active:
            ended.append(options())
        return end(self, *a, **kw)

    monkeypatch.setattr(Session, "begin", recording_begin)
    monkeypatch.setattr(Session, "end", recording_end)
    inner = box_build([])

    def build(g: Any, field: Optional[StubField]) -> None:
        inner(g, field)
        if field is not None:  # what apply does
            for option, value in zip(SIZING_OPTIONS, (0, 12, 0)):
                gmsh.option.setNumber(option, value)
            changed.append(options())

    converge(build, lambda fem, k: k, ones,
             **kwargs(tmp_path, StubHook(next_n=5, rescale_n=4), max_iter=2,
                      stop=lambda h: False, target=None))
    assert len(opened) == len(ended) == 3  # k0, k1, k1 rescaled
    assert changed and all(c != opened[0] for c in changed)
    assert ended == opened


@pytest.mark.parametrize("fails", ["build", "quality"])
def test_the_sizing_options_are_restored_when_the_rebuild_raises(
        tmp_path, monkeypatch, fails) -> None:
    """Fable review of 4f95e0cd: a build that raises after apply, or a
    rebuilt mesh that fails its quality check, still ends the session with
    the sizing options as they were when it opened."""
    import gmsh

    from apeGmsh._core import apeGmsh as Session
    from apeGmsh.adapt._driver import SIZING_OPTIONS

    def options() -> tuple:
        return tuple(gmsh.option.getNumber(o) for o in SIZING_OPTIONS)

    opened, ended = [], []
    begin, end = Session.begin, Session.end

    def recording_begin(self: Any, *a: Any, **kw: Any) -> Any:
        out = begin(self, *a, **kw)
        opened.append(options())
        return out

    def recording_end(self: Any, *a: Any, **kw: Any) -> Any:
        if self.is_active:
            ended.append(options())
        return end(self, *a, **kw)

    monkeypatch.setattr(Session, "begin", recording_begin)
    monkeypatch.setattr(Session, "end", recording_end)
    inner = box_build([])

    def build(g: Any, field: Optional[StubField]) -> None:
        inner(g, field)
        if field is not None:  # what apply does
            for option, value in zip(SIZING_OPTIONS, (0, 12, 0)):
                gmsh.option.setNumber(option, value)
            if fails == "build":
                raise RuntimeError("build failed after apply")

    hook = StubHook(next_n=4, quality_fails_at=1 if fails == "quality" else None)
    with pytest.raises(RuntimeError if fails == "build" else AdaptRefused):
        converge(build, lambda fem, k: k, ones,
                 **kwargs(tmp_path, hook, max_iter=2, stop=lambda h: False, target=None))
    assert len(opened) == len(ended) == 2  # k0, then k1, which raised
    assert ended == opened


# ── after every rebuild ──────────────────────────────────────────────

def test_the_checks_run_after_every_rebuild(tmp_path) -> None:
    hook = StubHook(next_n=5, rescale_n=4)
    converge(box_build([]), lambda fem, k: k, ones,
             **kwargs(tmp_path, hook, max_iter=2, quality_floor=0.2))
    assert hook.calls == ["slivers", ("quality", 0.2)] * 3


def test_straightness_is_checked_on_a_second_order_mesh(tmp_path) -> None:
    """gmsh optimises slivers on the linear mesh only (S2 refuses order 2),
    so there the step is ``build``'s; the quality floor still holds."""
    hook = StubHook()
    converge(box_build([], order=2), lambda fem, k: k, ones,
             **kwargs(tmp_path, hook, max_iter=1))
    assert hook.calls == [("quality", None), "straight"]


def test_quality_below_the_floor_raises_naming_the_iteration(tmp_path) -> None:
    hook = StubHook(quality_fails_at=1)
    with pytest.raises(AdaptRefused, match="iteration 1") as info:
        converge(box_build([]), lambda fem, k: k, ones,
                 **kwargs(tmp_path, hook, stop=lambda h: False, target=None))
    assert info.value.reason == "quality"
    assert "below the floor" in str(info.value)
    assert [r["label"] for r in rows(tmp_path)] == ["box-k0"]


# ── what build may not do ────────────────────────────────────────────

def test_build_taking_the_broker_is_refused(tmp_path) -> None:
    """INV-1: ChainPhaseError stays the guard, naming the driver."""
    inner = box_build([])

    def build(g: Any, field: Any) -> None:
        inner(g, field)
        g.mesh.queries.get_fem_data()

    with pytest.raises(ChainPhaseError, match="apeGmsh.adapt iteration 0"):
        converge(build, lambda fem, k: k, ones, **kwargs(tmp_path, StubHook()))


def test_build_meshing_twice_is_harmless(tmp_path) -> None:
    inner = box_build([])

    def build(g: Any, field: Any) -> None:
        inner(g, field)
        g.mesh.generation.generate(3)

    study = converge(build, lambda fem, k: k, ones,
                     **kwargs(tmp_path, StubHook(), max_iter=1))
    assert study.history[0].n_elements == 8


def test_a_mesh_selection_in_build_is_refused(tmp_path) -> None:
    inner = box_build([])

    def build(g: Any, field: Any) -> None:
        inner(g, field)
        g.mesh_selection.add(0, [1, 2], name="corner")

    with pytest.raises(AdaptRefused, match="mesh-selection"):
        converge(build, lambda fem, k: k, ones, **kwargs(tmp_path, StubHook()))


def test_an_empty_mesh_is_refused(tmp_path) -> None:
    def build(g: Any, field: Any) -> None:
        g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
        g.model.sync()

    with pytest.raises(AdaptRefused, match="empty-mesh"):
        converge(build, lambda fem, k: k, ones, **kwargs(tmp_path, StubHook()))


# ── arguments and the study's files ──────────────────────────────────

@pytest.mark.parametrize("over, reason", [
    ({"max_iter": 0}, "bad-argument"),
    ({"max_iter": True}, "bad-argument"),
    ({"budget": 0}, "bad-argument"),
    ({"h_min": 2.0}, "bad-argument"),
    ({"r_min": 3.0}, "bad-argument"),
    ({"grade": 0.5}, "bad-argument"),
    ({"p": 0.0}, "bad-argument"),
    ({"budget_tol": 1.0}, "bad-argument"),
    ({"load_rtol": 0.0}, "bad-argument"),
    ({"load_rtol": 1.0}, "bad-argument"),
    ({"load_rtol": float("nan")}, "bad-argument"),
    ({"load_rtol": True}, "bad-argument"),
    ({"target": None}, "no-stop"),
    ({"target": float("nan")}, "bad-argument"),
    ({"study": ""}, "bad-study"),
    ({"study": " box"}, "bad-study"),
    ({"study": "a/b"}, "bad-study"),
])
def test_bad_arguments_are_refused_before_any_build(tmp_path, over, reason) -> None:
    log: list = []
    with pytest.raises(AdaptRefused) as info:
        converge(box_build(log), lambda fem, k: k, ones,
                 **kwargs(tmp_path, StubHook(), **over))
    assert info.value.reason == reason
    assert log == []


@pytest.mark.parametrize("existing", ["box-k1.h5", "box.variants.json"])
def test_an_existing_study_is_never_overwritten(tmp_path, existing) -> None:
    """An archive or the manifest alone is enough to refuse the study label."""
    (tmp_path / existing).write_bytes(b"")
    log: list = []
    with pytest.raises(AdaptRefused, match="study-exists") as info:
        converge(box_build(log), lambda fem, k: k, ones, **kwargs(tmp_path, StubHook()))
    assert existing in str(info.value)
    assert log == []


def test_write_variants_refusal_surfaces(tmp_path) -> None:
    """A manifest another writer broke mid-study: write_variants' own
    refusal reaches the caller, and the broken file is left alone."""
    manifest = tmp_path / "box.variants.json"

    def run(fem: Any, k: int) -> int:
        if k == 1:
            manifest.write_text('{"format": "apegmsh-variants", "version": "9.0.0"}',
                                encoding="utf-8")
        return k

    with pytest.raises(VariantsWriteRefused) as info:
        converge(box_build([]), run, ones,
                 **kwargs(tmp_path, StubHook(), stop=lambda h: False, target=None))
    assert info.value.reason == "major"
    assert "9.0.0" in manifest.read_text(encoding="utf-8")


# ── the default hook and the D3 adapters ─────────────────────────────

def test_the_default_hook_calls_g_mesh_adapt() -> None:
    calls: list = []
    adapt = SimpleNamespace(
        size_field=lambda eta, **kw: calls.append(("size_field", kw)) or "F",
        optimize_slivers=lambda: calls.append("slivers"),
        check_quality=lambda *a: calls.append(("quality", a)),
        check_straight_order2=lambda: calls.append("straight"))
    g = SimpleNamespace(mesh=SimpleNamespace(adapt=adapt))
    hook = MeshAdaptHook()
    assert hook.size_field(g, np.ones(2), budget=5) == "F"
    hook.optimize_slivers(g)
    hook.check_quality(g, None)
    hook.check_quality(g, 0.3)
    hook.check_straight_order2(g)
    assert calls == [("size_field", {"budget": 5}), "slivers", ("quality", ()),
                     ("quality", (0.3,)), "straight"]


def test_the_d3_adapters_refuse_a_product_without_error() -> None:
    for estimate in (zz(step=-1), indicator("plastic_strain", kind="gradient")):
        with pytest.raises(AdaptRefused) as info:
            estimate({"lower": 1}, None, 0)
        assert info.value.reason == "no-estimator"
        assert "S1" in str(info.value)


def test_the_d3_adapters_call_results_error() -> None:
    error = SimpleNamespace(zz=lambda step: ("zz", step),
                            indicator=lambda field, kind: ("ind", field, kind))
    product = SimpleNamespace(error=error)
    assert zz(-1)(product, None, 0) == ("zz", -1)
    assert indicator("pe", kind="rate")(product, None, 0) == ("ind", "pe", "rate")


class warnings_as_errors:
    """``with warnings_as_errors():`` turns AdaptBudgetWarning into a failure."""

    def __enter__(self) -> None:
        import warnings
        self._cm = warnings.catch_warnings()
        self._cm.__enter__()
        warnings.simplefilter("error", AdaptBudgetWarning)

    def __exit__(self, *exc: Any) -> None:
        self._cm.__exit__(*exc)


# -- session k ends before session k + 1 begins ---------------------------------

#: A gmsh option the leak tests set, its gmsh default, and the value they write.
LEAK_OPTION, LEAK_DEFAULT, LEAK_VALUE = "Mesh.MeshSizeMax", 1e22, 0.123


class LeakyHook(StubHook):
    """``size_field`` writes a gmsh option and a view on session k, as an
    ``apply`` or a field's own view may."""

    def size_field(self, g: Any, eta: np.ndarray, **kwargs: Any) -> StubField:
        import gmsh

        gmsh.option.setNumber(LEAK_OPTION, LEAK_VALUE)
        gmsh.view.add("eta")
        return super().size_field(g, eta, **kwargs)


def test_no_gmsh_option_or_view_leaks_into_the_next_iteration(tmp_path) -> None:
    """Iteration k's size field and build write a gmsh option and a view; the
    build of k + 1 opens on gmsh defaults and no view, and session k is
    closed by then."""
    import gmsh

    seen: list[tuple[float, list, bool]] = []
    log: list = []
    inner = box_build(log)

    def build(g: Any, field: Optional[StubField]) -> None:
        seen.append((gmsh.option.getNumber(LEAK_OPTION), list(gmsh.view.getTags()),
                     len(log) > 0 and log[-1][0].is_active))
        inner(g, field)
        gmsh.option.setNumber(LEAK_OPTION, LEAK_VALUE)
        gmsh.view.add("build")

    hook = LeakyHook()
    converge(build, lambda fem, k: k, ones,
             **kwargs(tmp_path, hook, max_iter=3, stop=lambda h: False, target=None))
    assert len(hook.size_field_args) == 2
    assert seen == [(LEAK_DEFAULT, [], False)] * 3
    assert not gmsh.isInitialized()


def test_a_gmsh_held_by_another_session_is_refused(tmp_path) -> None:
    """With gmsh held, g.end() would not reset it and k's options and views
    would reach k + 1: the driver refuses before any build."""
    from apeGmsh import apeGmsh

    log: list = []
    outer = apeGmsh(model_name="outer", verbose=False, _artifacts=False)
    outer.begin()
    try:
        with pytest.raises(AdaptRefused) as info:
            converge(box_build(log), lambda fem, k: k, ones, **kwargs(tmp_path, StubHook()))
    finally:
        outer.end()
    assert info.value.reason == "gmsh-held" and "iteration 0" in str(info.value)
    assert log == []


def test_a_session_left_open_during_iteration_k_is_refused_at_the_next(tmp_path) -> None:
    """A session that ``run`` opens and keeps holds gmsh past session k."""
    from apeGmsh import apeGmsh

    log: list = []
    kept: list = []

    def run(fem: Any, k: int) -> int:
        if not kept:
            kept.append(apeGmsh(model_name="side", verbose=False, _artifacts=False).begin())
        return k

    try:
        with pytest.raises(AdaptRefused) as info:
            converge(box_build(log), run, ones,
                     **kwargs(tmp_path, StubHook(), stop=lambda h: False, target=None))
    finally:
        for side in kept:
            side.end()
    assert info.value.reason == "gmsh-held" and "iteration 1" in str(info.value)
    assert len(log) == 1


# -- on the real size field (g.mesh.adapt, ADR 0136 S2) -------------------------

PEAK = (0.8, 0.8, 0.5)


def tet_build(h: float, log: list):
    """A unit box of tet4: size ``h`` at k = 0, then the applied size field.
    One thread and a fixed seed, so the same build gives the same mesh."""
    import gmsh

    def build(g: Any, field: Any) -> None:
        log.append(field)
        g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
        g.model.sync()
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.option.setNumber("Mesh.RandomSeed", 1)
        if field is None:
            gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        else:
            g.mesh.adapt.apply(field)
        g.mesh.generation.generate(3)

    return build


def tets(fem: Any) -> tuple[np.ndarray, np.ndarray]:
    """The tets' corner coordinates ``(n, 4, 3)`` and their equivalent edges
    ``(6 sqrt(2) V)^(1/3)``, in broker order."""
    ids = np.asarray(fem.nodes.ids)
    order = np.argsort(ids)
    (grp,) = [e for e in fem.elements if e.dim == 3]
    rows_ = order[np.searchsorted(ids[order], np.asarray(grp.connectivity)[:, :4])]
    x = np.asarray(fem.nodes.coords)[rows_]
    volume = np.abs(np.linalg.det(x[:, 1:] - x[:, :1])) / 6.0
    return x, (6.0 * math.sqrt(2.0) * volume) ** (1.0 / 3.0)


def on_dim(fem: Any, dim: int, values: np.ndarray) -> np.ndarray:
    """``eta`` in broker order: ``values`` on the elements of dimension
    ``dim``, 0 on the others. The point elements come after the tets."""
    return np.concatenate([values if e.dim == dim else np.zeros(len(e))
                           for e in fem.elements])


def peak(product: Any, fem: Any, k: int) -> np.ndarray:
    """An estimate that peaks at PEAK: 1 / (0.05 + r)^2 on the tets and 0 on
    the boundary elements."""
    r = np.linalg.norm(tets(fem)[0].mean(axis=1) - np.array(PEAK), axis=1)
    return on_dim(fem, 3, 1.0 / (0.05 + r) ** 2)


def real(tmp_path, **over: Any) -> dict:
    args = kwargs(tmp_path, None, max_iter=2, budget=3000, h_min=0.005, r_min=0.1,
                  r_max=1.0, stop=lambda h: False, target=None)
    args.update(over)
    return args


def test_the_driver_reproduces_g_mesh_adapt_size_field(tmp_path) -> None:
    """Gate (Amendment 1): a run whose callable returns a prescribed array
    hands the next build the field that ``g.mesh.adapt.size_field`` builds
    from the same array on the same mesh, to the last bit."""
    from apeGmsh import apeGmsh

    log: list = []
    law = dict(p=1.0, budget=1500, h_min=0.005, h_max=1.0, r_min=0.1, r_max=1.0,
               grade=1.5)
    converge(tet_build(0.2, log), lambda fem, k: k, peak,
             **real(tmp_path, budget_tol=0.99, **law))
    g = apeGmsh(model_name="by-hand", verbose=False, _artifacts=False)
    g.begin()
    try:
        tet_build(0.2, [])(g, None)
        g.mesh.adapt.optimize_slivers()
        fem = g.mesh.queries.get_fem_data()
        by_hand = g.mesh.adapt.size_field(peak(None, fem, 0), **law)
    finally:
        g.end()
    assert len(log) == 2 and type(log[1]) is _mesh_adapt.SizeField
    for name in ("points", "simplices", "sizes", "element_sizes"):
        np.testing.assert_array_equal(getattr(log[1], name), getattr(by_hand, name))
    for name in ("budget", "predicted_count", "h_min", "h_max", "grade", "eta_target"):
        assert getattr(log[1], name) == getattr(by_hand, name)
    assert np.ptp(by_hand.sizes) > 0.05  # the array shaped the field


def growth(old: Any, new: Any) -> np.ndarray:
    """Per tet of ``new``: its size over that of the ``old`` tet that holds
    its centroid (found by barycentric coordinates)."""
    (x_old, h_old), (x_new, h_new) = tets(old), tets(new)
    inv = np.linalg.inv(x_old[:, 1:] - x_old[:, :1])
    out = []
    for centre, h in zip(x_new.mean(axis=1), h_new):
        b = np.einsum("ej,ejk->ek", centre - x_old[:, 0], inv)
        inside = np.minimum(b.min(axis=1), 1.0 - b.sum(axis=1))
        assert inside.max() > -1e-9
        out.append(h / h_old[int(np.argmax(inside))])
    return np.array(out)


@pytest.mark.filterwarnings("ignore::apeGmsh.mesh._mesh_adapt.AdaptBudgetWarning")
@pytest.mark.parametrize("budget", [500, 3000])
def test_r_max_1_only_refines(tmp_path, budget) -> None:
    """Gate (Amendment 1, R6): with r_max = 1 no element of iteration k + 1
    exceeds the iteration-k element containing it, beyond the grading
    tolerance.

    The size asked for on each old element is at most its own, exactly, in
    the field each mesh was finally built on; the measured tets stay within
    ``grade`` of their container, as sizes are averaged to the vertices. The
    source mesh has about 1100 tets, so a budget of 3000 refines and 500
    asks for coarsening: rescaling that mesh to its budget asked every
    element for 1.23 times its size (measured)."""
    fems: list = []
    log: list = []
    study = converge(tet_build(0.2, log), lambda fem, k: fems.append(fem), peak,
                     **real(tmp_path, budget=budget, max_iter=3, grade=2.0))
    assert fems[0].elements and study.history[0].n_elements > 2 * 500
    at = 0
    for k in (1, 2):
        at += 2 if study.history[k].rescaled else 1
        asked = log[at].element_sizes / tets(fems[k - 1])[1]
        assert asked.max() <= 1.0 + 1e-9
        assert growth(fems[k - 1], fems[k]).max() <= 2.0
    assert at == len(log) - 1


def plate_build(log: list):
    """A unit square of tri3: size 0.1 at k = 0, then the applied field."""
    import gmsh

    def build(g: Any, field: Any) -> None:
        log.append(field)
        g.model.geometry.add_rectangle(0, 0, 0, 1, 1)
        g.model.sync()
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.option.setNumber("Mesh.RandomSeed", 1)
        if field is None:
            gmsh.option.setNumber("Mesh.MeshSizeMax", 0.1)
        else:
            g.mesh.adapt.apply(field)
        g.mesh.generation.generate(2)

    return build


def tri_sizes(field: Any) -> np.ndarray:
    """The old triangles of ``field``: their equivalent edges
    ``(4 A / sqrt(3))^(1/2)``, from the shoelace formula."""
    (x0, y0), (x1, y1), (x2, y2) = np.moveaxis(field.points[field.simplices][..., :2], 0, 2)
    area = 0.5 * np.abs((x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0))
    return np.sqrt(4.0 * area / math.sqrt(3.0))


@pytest.mark.parametrize("budget", [3000, 6000])
def test_a_refining_study_that_overshoots_is_rescaled_within_r_max_1(tmp_path, budget) -> None:
    """A uniform estimate and r_max = 1: the first mesh refines and
    overshoots (measured 1.37 and 1.27 times the budget). The rescale then
    only refines less, so it runs, meets the budget, warns nothing, and still
    asks every element for less than its old size (gate R6)."""
    fems: list = []
    log: list = []
    with warnings_as_errors():
        study = converge(tet_build(0.2, log), lambda fem, k: fems.append(fem), ones,
                         **real(tmp_path, budget=budget, grade=2.0))
    last = study.history[1]
    assert last.rescaled and len(log) == 3
    assert last.budget_ratio == pytest.approx(1.0, abs=0.1)
    assert (log[2].element_sizes / tets(fems[0])[1]).max() < 0.7
    assert growth(*fems).max() <= 2.0


@pytest.mark.parametrize("budget", [1000, 3000])
def test_a_refine_only_study_in_2d_meets_its_budget_on_every_iteration(tmp_path, budget) -> None:
    """The driver does not pass ``f``, whose default is the 3-D value, so a
    2-D field gives about 2.3 times the budget before its rescale. At k = 1
    the rescale leaves every size far below the old one. At k = 2 the mesh is
    at its budget already: the rescale brings the sizes back to the old ones
    and is held there, at r_max = 1."""
    log: list = []
    study = converge(plate_build(log), lambda fem, k: k, ones,
                     **real(tmp_path, budget=budget, max_iter=3))
    assert [h.rescaled for h in study.history] == [False, True, True]
    assert len(log) == 5
    for k, (first, final) in enumerate((log[1:3], log[3:5]), start=1):
        assert study.history[k].budget_ratio == pytest.approx(1.0, abs=0.1)
        before, asked = (f.element_sizes / tri_sizes(f) for f in (first, final))
        assert before.max() < (0.4 if k == 1 else 0.7)
        assert asked.max() < 0.6 if k == 1 else asked.max() == pytest.approx(1.0, abs=1e-9)
        # predicted_count is that of the sizes the field ended with.
        assert final.predicted_count == pytest.approx(
            final.f * np.sum((tri_sizes(final) / final.element_sizes) ** 2))


@pytest.mark.parametrize("r_max", [1.0, 1.5])
def test_the_rescale_holds_the_elements_at_r_max_and_rescales_the_others(
        tmp_path, r_max) -> None:
    """An estimate of 1 where x < 0.8 and 1e-6 beyond: the law leaves the
    right strip at r_max times its size. The mesh overshoots, the rescale
    enlarges the elements at the left only (by about 1.34), the budget is
    met, and the vertex sizes stay graded."""
    def strip(product: Any, fem: Any, k: int) -> np.ndarray:
        ids = np.asarray(fem.nodes.ids)
        order = np.argsort(ids)
        (grp,) = [e for e in fem.elements if e.dim == 2]
        at = order[np.searchsorted(ids[order], np.asarray(grp.connectivity))]
        x = np.asarray(fem.nodes.coords)[at].mean(axis=1)[:, 0]
        return on_dim(fem, 2, np.where(x < 0.8, 1.0, 1e-6))

    log: list = []
    study = converge(plate_build(log), lambda fem, k: k, strip,
                     **real(tmp_path, budget=1000, r_max=r_max))
    first, final = log[1:]
    assert study.history[1].rescaled
    assert study.history[1].budget_ratio == pytest.approx(1.0, abs=0.1)
    left = first.points[first.simplices].mean(axis=1)[:, 0] < 0.8
    asked = final.element_sizes / tri_sizes(final)
    np.testing.assert_allclose(asked[~left], r_max, rtol=1e-9)
    grown = final.element_sizes[left] / first.element_sizes[left]
    assert grown.min() > 1.3 and np.ptp(grown) < 1e-9 and asked[left].max() < r_max
    for i, j in ((0, 1), (1, 2), (2, 0)):
        a, b = final.sizes[final.simplices[:, i]], final.sizes[final.simplices[:, j]]
        assert np.maximum(a / b, b / a).max() <= final.grade * (1 + 1e-12)


@pytest.mark.filterwarnings("ignore::apeGmsh.mesh._mesh_adapt.AdaptBudgetWarning")
@pytest.mark.parametrize("r_max", [1.0, 1.1])
def test_a_field_already_at_r_max_is_kept_and_warned(tmp_path, r_max) -> None:
    """A budget of 300 is below what r_max reaches from about 1100 tets:
    every size sits at r_max times the old one, a rescale could only pass it,
    and the mesh is kept, not built again. The row says so."""
    log: list = []
    with pytest.warns(AdaptMeasuredBudgetWarning, match=f"r_max={r_max}.*the mesh is kept") as got:
        study = converge(tet_build(0.2, log), lambda fem, k: k, ones,
                         **real(tmp_path, budget=300, r_max=r_max, grade=2.0))
    last = study.history[1]
    assert len(log) == 2 and not last.rescaled
    (only,) = [w.message for w in got if isinstance(w.message, AdaptMeasuredBudgetWarning)]
    assert only.measured_count == last.n_elements > 1.2 * 300
    # g.mesh.adapt says once that the budget is out of reach: the field the
    # driver reads the bound from is not reported.
    assert [type(w.message) for w in got].count(AdaptBudgetWarning) == 1
    params = rows(tmp_path)[1]["params"]
    assert params["rescaled"] is False
    assert params["budget_ratio"] == pytest.approx(last.n_elements / 300)


@pytest.mark.filterwarnings("ignore::apeGmsh.mesh._mesh_adapt.AdaptBudgetWarning")
def test_r_max_above_1_coarsens_where_r_max_1_does_not(tmp_path) -> None:
    """The control of the gate above: with r_max = 4 and a budget of 500 the
    same study does enlarge elements past the grading tolerance."""
    fems: list = []
    converge(tet_build(0.2, []), lambda fem, k: fems.append(fem), peak,
             **real(tmp_path, budget=500, r_max=4.0, grade=2.0))
    assert growth(*fems).max() > 2.0


def test_a_rough_estimate_misses_the_budget_after_the_rescale_and_is_warned(tmp_path) -> None:
    """Card amendment 6: a lognormal estimate (sigma 1.2) varies strongly
    from element to element, and averaging the sizes to the vertices drops
    the small ones. The mesh still misses the budget by about a third after
    the one rescale (measured: 635, then 4984 tets for 8000), no size bound
    binds, so ``g.mesh.adapt`` says nothing, and the driver's measured count
    is the only report."""
    import warnings

    def rough(product: Any, fem: Any, k: int) -> np.ndarray:
        return np.random.default_rng(0).lognormal(0.0, 1.2, len(fem.elements))

    log: list = []
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        study = converge(tet_build(0.12, log), lambda fem, k: k, rough,
                         **real(tmp_path, budget=8000, r_min=0.25, r_max=4.0, h_max=0.5))
    last = study.history[1]
    assert last.rescaled and len(log) == 3
    assert 0.4 < last.budget_ratio < 0.8
    (only,) = [w.message for w in got]
    assert type(only) is AdaptMeasuredBudgetWarning
    assert (only.measured_count, only.budget) == (last.n_elements, 8000)


def test_a_second_order_study_runs_on_the_real_size_field(tmp_path) -> None:
    """``g.mesh.adapt.optimize_slivers`` refuses an order-2 mesh, so
    ``build`` optimises before it raises the order; the driver then checks
    the floor and the straight edges, and the next field is built."""
    log: list = []
    linear = tet_build(0.3, log)

    def build(g: Any, field: Any) -> None:
        linear(g, field)
        g.mesh.adapt.optimize_slivers()
        g.mesh.generation.set_order(2)

    fems: list = []
    study = converge(build, lambda fem, k: fems.append(fem), peak,
                     **real(tmp_path, budget=1500, budget_tol=0.99))
    assert [h.k for h in study.history] == [0, 1] and log[1] is not None
    for fem in fems:
        (grp,) = [e for e in fem.elements if e.dim == 3]
        assert np.asarray(grp.connectivity).shape[1] == 10
