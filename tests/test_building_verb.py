"""ADR 0143 S2b: the ``g.building`` session composite.

Oracles (``internal_docs/proposal_building_zone.md``, "The API", point 7):

* declaring through ``g.building`` and taking ``get_fem_data()`` gives a
  ``fem.building`` equal to a hand-built ``BuildingRegistration``, ``tol``
  resolved in closed form (``1e-6 * max(sqrt(3), 1)`` for the unit box);
* a declaration made after ``get_fem_data()`` is in the next snapshot
  (the ``_DeclarationsMixin`` cache contract);
* ``grid_lines(axis="x", angle=90)`` equals hand-computed ``grid()`` rows,
  ``angle=30`` a skewed family;
* every verb refusal, by reason, leaving the declarations as they were;
* declare -> ``to_h5`` -> ``from_h5`` is equal; a ``from_h5`` session adds
  to the registration its file carries;
* ``snapshot_id`` and ``fem_hash`` do not move with a declaration.
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import h5py
import pytest

import apeGmsh as apegmsh_pkg
from apeGmsh import apeGmsh
from apeGmsh._kernel.building import (
    BuildingError,
    BuildingRegistration,
    GridLine,
    Levels,
)
from apeGmsh.core._compose_errors import ChainPhaseError
from apeGmsh.mesh.FEMData import FEMData
from apeGmsh.opensees._internal.lineage import compute_fem_hash

#: ``default_tol`` of the unit box: ``1e-6 * max(|(1, 1, 1)|, 1)``.
UNIT_BOX_TOL = 1e-6 * math.sqrt(3.0)


@contextmanager
def _box(name: str, *, mesh: bool = True) -> Iterator[apeGmsh]:
    """A unit-box session, meshed unless ``mesh=False``."""
    with apeGmsh(model_name=name, verbose=False) as g:
        if mesh:
            g.model.geometry.add_box(0, 0, 0, 1, 1, 1, label="b")
            g.physical.add_volume("b", name="B")
            g.mesh.sizing.set_global_size(0.5)
            g.mesh.generation.generate(dim=3)
        yield g


def _declare_reference(g: apeGmsh) -> None:
    g.building.levels([0.0, 0.4, 1.0], names=["Base", "Mezz", "Roof"])
    g.building.grid("A", (0.0, -0.2), (0.0, 1.2), family="letters")
    g.building.grid_lines(["1", "2"], [0.0, 1.0], family="numbers",
                          axis="y", extent=(-0.2, 1.2))


def _reference(tol: float = UNIT_BOX_TOL) -> BuildingRegistration:
    """What :func:`_declare_reference` declares, written by hand."""
    return BuildingRegistration(
        tol=tol,
        levels=(0.0, 0.4, 1.0),
        names=("Base", "Mezz", "Roof"),
        grids=(
            GridLine(name="A", family="letters", p0=(0.0, -0.2), p1=(0.0, 1.2)),
            GridLine(name="1", family="numbers", p0=(-0.2, 0.0), p1=(1.2, 0.0)),
            GridLine(name="2", family="numbers", p0=(-0.2, 1.0), p1=(1.2, 1.0)),
        ),
    )


# ---------------------------------------------------------------------------
# The snapshot carries the declarations
# ---------------------------------------------------------------------------


def test_declared_registration_equals_the_hand_built_one() -> None:
    with _box("bv_reference") as g:
        _declare_reference(g)
        fem = g.mesh.queries.get_fem_data()
    assert fem.building == _reference()
    assert fem.building.tol == pytest.approx(UNIT_BOX_TOL, rel=1e-12)


def test_a_declared_tol_is_kept_and_default_names_are_filled() -> None:
    with _box("bv_tol") as g:
        g.building.levels([0.0, 0.5, 1.0], tol=1e-3)
        fem = g.mesh.queries.get_fem_data()
    assert fem.building == BuildingRegistration(
        tol=1e-3, levels=(0.0, 0.5, 1.0), names=("Base", "Story1", "Story2"))


def test_no_declaration_means_no_registration() -> None:
    with _box("bv_none") as g:
        assert g.mesh.queries.get_fem_data().building is None


def test_a_declaration_after_get_fem_data_is_in_the_next_snapshot() -> None:
    """The cache contract (proposal point 7): the second ``get_fem_data()``
    is not the snapshot taken before the declaration."""
    with _box("bv_cache") as g:
        before = g.mesh.queries.get_fem_data()
        assert before.building is None
        _declare_reference(g)
        after = g.mesh.queries.get_fem_data()
        assert after is not before
        assert after.building == _reference()
        # And it stays fresh: the next call hands back the same snapshot.
        assert g.mesh.queries.get_fem_data() is after
        g.building.grid("B", (0.5, -0.2), (0.5, 1.2), family="letters")
        last = g.mesh.queries.get_fem_data()
    assert [line.name for line in last.building.grids] == ["A", "1", "2", "B"]
    assert before.building is None and after.building == _reference()


def test_clear_forgets_the_declarations_and_levels_can_be_declared_again() -> None:
    with _box("bv_clear") as g:
        _declare_reference(g)
        assert g.mesh.queries.get_fem_data().building is not None
        g.building.clear()
        assert g.building.level_defs == [] and g.building.grid_defs == []
        assert g.mesh.queries.get_fem_data().building is None
        g.building.levels([0.0, 1.0])
        fem = g.mesh.queries.get_fem_data()
    assert fem.building == BuildingRegistration(
        tol=UNIT_BOX_TOL, levels=(0.0, 1.0), names=("Base", "Story1"))


def test_levels_right_after_clear_is_not_refused_by_the_stale_snapshot() -> None:
    """``clear()`` empties the stores and bumps the cache, but the cached
    snapshot still holds the old ladder.  A live session never adds a
    declaration to that snapshot (the next extraction stamps the stores),
    so this ``levels()`` is not refused as ``levels-redeclared``, as it
    was when the router added to the stale snapshot."""
    with _box("bv_clear_stale") as g:
        g.building.levels([0.0, 1.0])
        assert g.mesh.queries.get_fem_data().building is not None
        g.building.clear()
        g.building.levels([0.0, 0.5, 1.0])
        fem = g.mesh.queries.get_fem_data()
    assert fem.building is not None
    assert fem.building.levels == (0.0, 0.5, 1.0)


def test_declarations_move_neither_snapshot_id_nor_fem_hash(tmp_path: Path) -> None:
    with _box("bv_hash") as g:
        plain = g.mesh.queries.get_fem_data()
        _declare_reference(g)
        declared = g.mesh.queries.get_fem_data()
    assert declared.building is not None and plain.building is None
    assert declared.snapshot_id == plain.snapshot_id
    plain.to_h5(tmp_path / "plain.h5")
    declared.to_h5(tmp_path / "declared.h5")
    with h5py.File(tmp_path / "plain.h5", "r") as a, \
            h5py.File(tmp_path / "declared.h5", "r") as b:
        assert "building" in b and "building" not in a
        assert compute_fem_hash(a) == compute_fem_hash(b)


def test_provenance_records_the_building_paths() -> None:
    with _box("bv_prov") as g:
        _declare_reference(g)
        fem = g.mesh.queries.get_fem_data()
    paths = {r.path for r in fem.provenance.records}
    # One record per user call: grid_lines records its first line.
    assert {"building/levels/#1", "building/grids/A",
            "building/grids/1"} <= paths
    assert not any(p.startswith("neutral/levels") or p.startswith("neutral/grids")
                   for p in paths)


# ---------------------------------------------------------------------------
# grid_lines geometry
# ---------------------------------------------------------------------------


def test_grid_lines_at_90_degrees_equal_hand_computed_grid_rows() -> None:
    """In the frame turned 90 degrees at ``origin = (1, 2)``, line ``k`` at
    ``x' = o_k`` from ``y' = -1`` to ``11`` is the world segment
    ``(1 + 1, 2 + o_k) -> (1 - 11, 2 + o_k)``."""
    with _box("bv_g90", mesh=False) as g:
        made = g.building.grid_lines(
            ["1", "2", "3"], [0.0, 6.0, 12.5], family="numbers", axis="x",
            extent=(-1.0, 11.0), angle=90.0, origin=(1.0, 2.0))
    with _box("bv_g90_hand", mesh=False) as h:
        by_hand = tuple(
            h.building.grid(name, (2.0, 2.0 + o), (-10.0, 2.0 + o), family="numbers")
            for name, o in (("1", 0.0), ("2", 6.0), ("3", 12.5)))
    assert made == by_hand


def test_grid_lines_axis_y_is_the_transpose() -> None:
    with _box("bv_gy", mesh=False) as g:
        made = g.building.grid_lines(["A", "B"], [0.0, 5.0], family="letters",
                                     axis="y", extent=(0.0, 8.0))
    assert made == (
        GridLine(name="A", family="letters", p0=(0.0, 0.0), p1=(8.0, 0.0)),
        GridLine(name="B", family="letters", p0=(0.0, 5.0), p1=(8.0, 5.0)),
    )


def test_grid_lines_at_30_degrees_is_a_skewed_family() -> None:
    """Each line runs along ``(-sin 30, cos 30)``; consecutive lines sit
    ``6 * (cos 30, sin 30)`` apart; neither is a plan axis."""
    c, s = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
    with _box("bv_g30", mesh=False) as g:
        made = g.building.grid_lines(["S1", "S2"], [0.0, 6.0], family="skew",
                                     extent=(0.0, 10.0), angle=30.0)
    for line in made:
        dx, dy = (line.p1[0] - line.p0[0], line.p1[1] - line.p0[1])
        assert (dx, dy) == pytest.approx((-10.0 * s, 10.0 * c), abs=1e-12)
        assert abs(dx) > 1.0 and abs(dy) > 1.0
    step = (made[1].p0[0] - made[0].p0[0], made[1].p0[1] - made[0].p0[1])
    assert step == pytest.approx((6.0 * c, 6.0 * s), abs=1e-12)
    assert {line.family for line in made} == {"skew"}


# ---------------------------------------------------------------------------
# Refusals at the verb
# ---------------------------------------------------------------------------


def _seed(g: apeGmsh) -> None:
    g.building.levels([0.0, 3.0, 6.0])
    g.building.grid("A", (0.0, 0.0), (0.0, 10.0), family="letters")


_GRID_LINES = dict(family="numbers", extent=(0.0, 10.0))

REFUSALS: list[tuple[str, str, Any]] = [
    # levels
    ("levels-redeclared", "levels", lambda b: b.levels([0.0, 1.0])),
    ("levels-count", "levels", lambda b: b.levels([0.0])),
    ("levels-count", "levels", lambda b: b.levels([])),
    ("levels-order", "levels", lambda b: b.levels([0.0, 0.0])),
    ("levels-order", "levels", lambda b: b.levels([3.0, 1.0])),
    ("levels-order", "levels", lambda b: b.levels([0.0, math.nan])),
    ("levels-order", "levels", lambda b: b.levels("03")),
    ("levels-order", "levels", lambda b: b.levels([0.0, 1e-4], tol=1e-3)),
    ("names-count", "levels", lambda b: b.levels([0.0, 1.0], names=["Base"])),
    ("duplicate", "levels", lambda b: b.levels([0.0, 1.0], names=["L", "L"])),
    ("empty-name", "levels", lambda b: b.levels([0.0, 1.0], names=["Base", ""])),
    ("empty-name", "levels", lambda b: b.levels([0.0, 1.0], names=["Base", " L1"])),
    ("bad-tol", "levels", lambda b: b.levels([0.0, 1.0], tol=-1.0)),
    ("bad-tol", "levels", lambda b: b.levels([0.0, 1.0], tol=math.inf)),
    ("bad-tol", "levels", lambda b: b.levels([0.0, 1.0], tol="1e-3")),
    # grid
    ("empty-name", "grid", lambda b: b.grid("", (0, 0), (1, 0), family="f")),
    ("empty-name", "grid", lambda b: b.grid("B", (0, 0), (1, 0), family="")),
    ("bad-point", "grid", lambda b: b.grid("B", (0, math.nan), (1, 0), family="f")),
    ("bad-point", "grid", lambda b: b.grid("B", "12", (1, 0), family="f")),
    ("bad-point", "grid", lambda b: b.grid("B", (0, 0, 0), (1, 0), family="f")),
    ("duplicate", "grid", lambda b: b.grid("A", (5, 0), (5, 10), family="f")),
    ("zero-length", "grid", lambda b: b.grid("B", (2, 2), (2, 2), family="f")),
    # grid_lines
    ("names-count", "grid_lines",
     lambda b: b.grid_lines(["1", "2"], [0.0], **_GRID_LINES)),
    ("names-count", "grid_lines", lambda b: b.grid_lines("12", [0.0, 1.0], **_GRID_LINES)),
    ("empty", "grid_lines", lambda b: b.grid_lines([], [], **_GRID_LINES)),
    ("bad-point", "grid_lines",
     lambda b: b.grid_lines(["1"], [math.nan], **_GRID_LINES)),
    ("bad-point", "grid_lines",
     lambda b: b.grid_lines(["1"], [0.0], family="n", extent=(0.0,))),
    ("bad-point", "grid_lines",
     lambda b: b.grid_lines(["1"], [0.0], family="n", extent=(0, 1), origin="xy")),
    ("bad-point", "grid_lines",
     lambda b: b.grid_lines(["1"], [0.0], angle=math.nan, **_GRID_LINES)),
    ("duplicate", "grid_lines",
     lambda b: b.grid_lines(["1", "1"], [0.0, 5.0], **_GRID_LINES)),
    ("duplicate", "grid_lines",
     lambda b: b.grid_lines(["2", "A"], [0.0, 5.0], **_GRID_LINES)),
    ("zero-length", "grid_lines",
     lambda b: b.grid_lines(["1"], [0.0], family="n", extent=(4.0, 4.0))),
    ("empty-name", "grid_lines",
     lambda b: b.grid_lines(["1", "2"], [0.0, 5.0], family="", extent=(0, 1))),
]


@pytest.mark.parametrize(
    "reason, verb, call", REFUSALS,
    ids=[f"{verb}-{reason}-{i}" for i, (reason, verb, _) in enumerate(REFUSALS)])
def test_every_verb_refusal_names_its_reason_and_stores_nothing(
    reason: str, verb: str, call: Any,
) -> None:
    with _box(f"bv_refuse_{verb}", mesh=False) as g:
        _seed(g)
        before = (list(g.building.level_defs), list(g.building.grid_defs))
        with pytest.raises(BuildingError) as info:
            call(g.building)
        assert info.value.reason == reason
        assert str(info.value).startswith(f"g.building.{verb}: ")
        assert (g.building.level_defs, g.building.grid_defs) == before


def test_grid_lines_refuses_an_unknown_axis() -> None:
    with _box("bv_axis", mesh=False) as g:
        with pytest.raises(ValueError, match="axis must be 'x' or 'y'"):
            g.building.grid_lines(["1"], [0.0], family="n", axis="z",
                                  extent=(0.0, 1.0))
        assert g.building.grid_defs == []


def test_after_a_snapshot_the_verb_checks_its_resolved_tol() -> None:
    """Once a snapshot exists its resolved ``tol`` (``~1.7e-6`` here)
    applies at the verb: a ``1e-7`` line is refused then, not at the next
    ``get_fem_data()``."""
    with _box("bv_head_tol") as g:
        g.mesh.queries.get_fem_data()
        with pytest.raises(BuildingError) as info:
            g.building.grid("tiny", (0.0, 0.0), (1e-7, 0.0), family="f")
        assert info.value.reason == "zero-length"
        assert g.building.grid_defs == []


def test_a_short_line_passes_the_verb_and_is_refused_when_tol_resolves() -> None:
    """Before any snapshot only a zero length is known to be refused; the
    resolved ``tol`` refuses a ``1e-7`` line when the snapshot freezes."""
    with _box("bv_freeze_tol") as g:
        g.building.grid("tiny", (0.0, 0.0), (1e-7, 0.0), family="f")
        with pytest.raises(BuildingError) as info:
            g.mesh.queries.get_fem_data()
        assert info.value.reason == "zero-length"
        g.building.clear()


# ---------------------------------------------------------------------------
# model.h5 round trip and from_h5 sessions
# ---------------------------------------------------------------------------


def _reference_file(tmp_path: Path) -> tuple[Path, FEMData]:
    with _box("bv_file") as g:
        _declare_reference(g)
        fem = g.mesh.queries.get_fem_data()
    path = tmp_path / "declared.h5"
    fem.to_h5(path)
    return path, fem


def test_declare_to_h5_from_h5_round_trip(tmp_path: Path) -> None:
    path, fem = _reference_file(tmp_path)
    assert FEMData.from_h5(str(path)).building == fem.building == _reference()


def test_a_from_h5_session_adds_to_the_loaded_registration(tmp_path: Path) -> None:
    path, fem = _reference_file(tmp_path)
    g = apegmsh_pkg.apeGmsh.from_h5(path)
    line = g.building.grid("B", (0.5, -0.2), (0.5, 1.2), family="letters")
    head = g.mesh.queries.get_fem_data()
    want = BuildingRegistration(
        tol=fem.building.tol, levels=fem.building.levels,
        names=fem.building.names, grids=(*fem.building.grids, line))
    assert head.building == want
    assert head.snapshot_id == fem.snapshot_id
    out = tmp_path / "added.h5"
    head.to_h5(out)
    assert FEMData.from_h5(str(out)).building == want


@pytest.mark.parametrize("reason, call", [
    ("levels-redeclared", lambda b: b.levels([0.0, 2.0])),
    ("duplicate", lambda b: b.grid("A", (0.9, 0.0), (0.9, 1.0), family="f")),
    ("duplicate", lambda b: b.grid_lines(["9", "2"], [0.0, 0.5], family="f",
                                         extent=(0.0, 1.0))),
])
def test_a_from_h5_session_refuses_against_the_loaded_registration(
    tmp_path: Path, reason: str, call: Any,
) -> None:
    path, fem = _reference_file(tmp_path)
    g = apegmsh_pkg.apeGmsh.from_h5(path)
    with pytest.raises(BuildingError) as info:
        call(g.building)
    assert info.value.reason == reason
    # Nothing half-applied: grid_lines' first line is not in the head.
    assert g.mesh.queries.get_fem_data().building == fem.building
    assert g.building.grid_defs == []


def test_a_from_h5_session_without_a_registration_resolves_tol(tmp_path: Path) -> None:
    with _box("bv_plain") as g:
        plain = g.mesh.queries.get_fem_data()
    path = tmp_path / "plain.h5"
    plain.to_h5(path)
    s = apegmsh_pkg.apeGmsh.from_h5(path)
    s.building.levels([0.0, 1.0])
    assert s.mesh.queries.get_fem_data().building == BuildingRegistration(
        tol=UNIT_BOX_TOL, levels=(0.0, 1.0), names=("Base", "Story1"))


def test_levels_redeclared_names_clear_only_where_clear_works(tmp_path: Path) -> None:
    """A live session is told to ``clear()`` first; a ``from_h5`` session,
    where ``clear()`` raises ``ChainPhaseError``, is not."""
    with _box("bv_redeclared_live", mesh=False) as g:
        g.building.levels([0.0, 1.0])
        with pytest.raises(BuildingError) as live:
            g.building.levels([0.0, 2.0])
    assert live.value.reason == "levels-redeclared"
    assert "g.building.clear()" in str(live.value)
    path, _ = _reference_file(tmp_path)
    h = apegmsh_pkg.apeGmsh.from_h5(path)
    with pytest.raises(BuildingError) as loaded:
        h.building.levels([0.0, 1.0])
    assert loaded.value.reason == "levels-redeclared"
    assert "clear" not in str(loaded.value)


def test_a_spacing_below_the_resolved_tol_is_refused_at_freeze() -> None:
    """``levels([0, 1e-6, 10])`` passes the verb (no snapshot yet), and the
    resolved ``tol`` (``1e-6 * |(10, 10, 10)|``) refuses it at freeze."""
    with apeGmsh(model_name="bv_freeze_levels", verbose=False) as g:
        g.model.geometry.add_box(0, 0, 0, 10, 10, 10)
        g.mesh.sizing.set_global_size(5.0)
        g.mesh.generation.generate(dim=3)
        g.building.levels([0.0, 1e-6, 10.0])
        with pytest.raises(BuildingError) as info:
            g.mesh.queries.get_fem_data()
        assert info.value.reason == "levels-order"
        g.building.clear()


def test_clear_in_a_from_h5_session_is_refused(tmp_path: Path) -> None:
    path, _ = _reference_file(tmp_path)
    g = apegmsh_pkg.apeGmsh.from_h5(path)
    with pytest.raises(ChainPhaseError):
        g.building.clear()


# ---------------------------------------------------------------------------
# The declaration types
# ---------------------------------------------------------------------------


def test_levels_holds_the_rules_it_was_built_under() -> None:
    lv = Levels(elevations=[0, 1, 2])
    assert lv == Levels(elevations=(0.0, 1.0, 2.0),
                        names=("Base", "Story1", "Story2"))
    assert lv.tol is None
    with pytest.raises(BuildingError) as info:
        Levels(elevations=[0.0, 1.0], names=None, tol=0.0)
    assert info.value.reason == "bad-tol"

