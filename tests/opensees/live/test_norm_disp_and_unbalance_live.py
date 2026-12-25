"""Live check: OpenSees reads ``NormDispAndUnbalance`` as the bridge emits it.

One ``Steel01`` spring (E = 1, fy = 1, b = 0.1) takes a load of 2 in one
step.  The first Newton correction is 2 and leaves a residual of 0.9; the
second is 9 and closes it.  Which correction the test accepts tells which
tolerance the engine put where.
"""
from __future__ import annotations

from typing import Any

import pytest

from apeGmsh.opensees import apeSees
from apeGmsh.opensees.element.zero_length import ZeroLengthMatDir
from apeGmsh.opensees.emitter.live import LiveOpsEmitter

from tests.opensees.live._springs import coincident_spring

pytestmark = pytest.mark.live


def _run(test: str, **kwargs: Any) -> tuple[int, int, float]:
    """``(rc, iterations, residual)`` of the one-step solve."""
    pytest.importorskip("openseespy.opensees")
    fem: Any = coincident_spring()
    ops = apeSees(fem)
    ops.model(ndm=2, ndf=2)
    steel = ops.uniaxialMaterial.Steel01(fy=1.0, E=1.0, b=0.1)
    ops.element.ZeroLength(
        pg="Cols", mat_dirs=(ZeroLengthMatDir(material=steel, dof=1),))
    ops.fix(pg="Base", dofs=(1, 1))
    ops.fix(pg="Top", dofs=(0, 1))
    with ops.pattern.Plain(series=ops.timeSeries.Linear()) as p:
        p.load(pg="Top", forces=(2.0, 0.0))
    ops.constraints.Plain()
    ops.numberer.Plain()
    ops.system.BandGeneral()
    getattr(ops.test, test)(**kwargs)
    ops.algorithm.Newton()
    ops.integrator.LoadControl(dlam=1.0)
    ops.analysis.Static()

    live = LiveOpsEmitter(wipe=True)
    ops.build().emit(live)
    rc = live.analyze(steps=1)
    u = live.ops.nodeDisp(2, 1)
    force = u if u <= 1.0 else 1.0 + 0.1 * (u - 1.0)
    return rc, live.ops.testIter(), abs(2.0 - force)


def test_it_refuses_the_unbalanced_step_a_displacement_test_accepts() -> None:
    rc, iterations, residual = _run("NormDispIncr", tol=10.0, max_iter=20)
    assert (rc, iterations) == (0, 1)
    assert residual == pytest.approx(0.9)

    rc, iterations, residual = _run(
        "NormDispAndUnbalance", tol_disp=10.0, tol_unbalance=1e-8,
        max_iter=20)
    assert (rc, iterations) == (0, 2)
    assert residual == pytest.approx(0.0, abs=1e-8)


def test_the_displacement_tolerance_is_read_as_its_own() -> None:
    # The residual closes at iteration 2; the correction only at 3.
    rc, iterations, _ = _run(
        "NormDispAndUnbalance", tol_disp=1e-8, tol_unbalance=10.0,
        max_iter=20)
    assert (rc, iterations) == (0, 3)


def test_max_iter_is_read_after_both_tolerances() -> None:
    rc, _, _ = _run(
        "NormDispAndUnbalance", tol_disp=1e-8, tol_unbalance=1e-8,
        max_iter=2)
    assert rc != 0
