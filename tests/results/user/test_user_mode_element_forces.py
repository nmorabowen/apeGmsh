"""Combinations over the element forces of modes (ADR 0130 A5, ADR 0124 D6).

A term's factor is one number per mode (a spectrum's ``Gamma Sa / omega^2``),
the same for a displacement and a force, and each force is combined from the
modes' forces, never from a combined displacement. The file is
``tests/results/_mode_elements_file.py``'s; the oracle is the CQC formula
written out here over the arrays that builder wrote.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest

from apeGmsh.results import Results
from apeGmsh.results.user import Combination, StateAddress, Term, write_user_file
from tests.results._mode_elements_file import (
    BEAM,
    FORCE_BEAM,
    LAMBDA,
    modal_values,
    write_modes,
)
from tests.results.user.test_user_evaluate_results import _model

FACTORS = (0.031, -0.012, 0.0007)
XI = 0.05


def _terms(factors=FACTORS) -> tuple[Term, ...]:
    return tuple(Term("mode", "stage_0", -1, k + 1, f) for k, f in enumerate(factors))


def _cqc(per_mode: np.ndarray) -> np.ndarray:
    """Der Kiureghian's CQC at one damping, over ``(mode, value)``."""
    e = np.asarray(FACTORS)[:, None] * per_mode
    w = np.sqrt(LAMBDA)
    total = np.zeros(e.shape[1])
    for i in range(3):
        for j in range(3):
            b = w[j] / w[i]
            rho = 8 * XI**2 * (1 + b) * b**1.5 / (
                (1 - b**2) ** 2 + 4 * XI**2 * b * (1 + b) ** 2)
            total += rho * e[i] * e[j]
    return np.sqrt(total)


@pytest.fixture
def combos(tmp_path: Path):
    path = write_modes(tmp_path / "run.ladruno")
    write_user_file(
        tmp_path / "run.user.h5", _model(tmp_path / "run.h5"), results_file=path,
        combinations=[
            Combination("E", "cqc", _terms(), damping=XI),
            Combination("srss", "srss", _terms()),
            Combination("Ex", "linear", (_terms()[0],)),
            Combination("Ey", "linear", (_terms()[1],)),
            Combination("100/30", "directional",
                        (Term("combination", "Ex"), Term("combination", "Ey")), fraction=0.3),
            Combination("env", "envelope", _terms((1.0, 1.0, 1.0)), envelope="absmax"),
        ])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = Results.from_ladruno(path)
    with results:
        yield results.combinations()


def test_cqc_of_a_line_station_component(combos) -> None:
    got = combos.evaluate("E", "bending_moment_z", level="line_stations").field
    ends = modal_values("localForce", BEAM)[:, :, [2, 5]]        # signs drop out of CQC
    sections = modal_values("section.force", FORCE_BEAM)[:, 0, 1::2]
    want = _cqc(np.concatenate([ends.reshape(3, 4), sections], axis=1))
    rows = {(int(i), int(s)): v for (i, s), v in zip(got.keys.tolist(), got.values[:, 0])}
    keys = [(1, 0), (1, 1), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2)]
    assert sorted(rows) == keys
    np.testing.assert_allclose([rows[k] for k in keys], want, rtol=1e-12)


@pytest.mark.parametrize("component, columns", [
    ("localForce", range(6)), ("nodal_resisting_moment_z", (2, 5))])
def test_cqc_of_an_element_end_force(combos, component: str, columns) -> None:
    token = "localForce" if component == "localForce" else "globalForce"
    got = combos.evaluate("E", component, level="elements").field
    per_mode = modal_values(token, BEAM)[:, :, list(columns)]
    np.testing.assert_allclose(got.values[:, 0], _cqc(per_mode.reshape(3, -1)), rtol=1e-12)
    assert np.unique(got.keys["id"]).tolist() == [1, 2]


def test_the_close_modes_make_cqc_other_than_srss(combos) -> None:
    """Else the formula's cross terms would go untested."""
    cqc, srss = (combos.evaluate(n, "localForce", level="elements").field.values for n in ("E", "srss"))
    assert np.max(np.abs(cqc / srss - 1.0)) > 0.1


def test_the_other_rules_read_the_modes_too(combos) -> None:
    f = modal_values("localForce", BEAM).reshape(3, -1)
    e = np.asarray(FACTORS)[:, None] * f
    a, b = np.abs(e[0]), np.abs(e[1])
    for name, want in (
        ("srss", np.sqrt((e**2).sum(axis=0))),
        ("100/30", np.maximum(a + 0.3 * b, b + 0.3 * a)),
        ("env", np.abs(f).max(axis=0)),
    ):
        got = combos.evaluate(name, "localForce", level="elements").field.values[:, 0]
        np.testing.assert_allclose(got, want, rtol=1e-12)


def test_one_mode_alone_reads_its_forces(combos) -> None:
    got = combos.evaluate(StateAddress("mode", "stage_0", -1, 3), "localForce", level="elements")
    np.testing.assert_array_equal(
        got.field.values[:, 0], modal_values("localForce", BEAM)[2].ravel())
    assert got.signed


def test_a_component_no_mode_records_refuses(combos) -> None:
    with pytest.raises(ValueError, match="records no 'torsion'"):
        combos.evaluate("E", "torsion", level="line_stations")
