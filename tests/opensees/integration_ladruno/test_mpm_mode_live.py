"""The fork side of ``mpm.Mode`` and ``mpm.Solver`` (ADR 0134 Amendment 7).

``mpm mode quasiStatic|implicit -matrixFree`` and ``mpm solver matrixFree ...``
(``OPS_LadrunoMPM.cpp``). Each deck is emitted by ``apeSees.py`` and run on the
pinned fork in a fresh process, like ``test_mpm_gridvel_live.py``. Models are
2-D columns ``0.4 x 1.0`` at h = 0.1, ppc = 2 (160 particles), with the sides
fixed in x and the base fixed, so every closed form is one of uniaxial strain.

* **quasiStatic finds the column under its weight in one step.** An explicit
  run could not: it refuses a step of 1 s. A particle does not hold the stress
  of its own depth: with two rows per cell and the GIMP basis the pair of a
  cell splits evenly about it, by ``rho g h / 4`` each, so the mean of each
  cell row is compared with ``-rho g (H - y)``.
* **implicit falls freely with** ``v = -g (t - dt / 2)``, not ``-g t``: the
  particles start with zero acceleration, so the first step of an average
  acceleration scheme counts half.
* **the engine holds the settings the deck writes**, read back from it.
* **a deck without -coarseAfter runs with the fork's own default**, which the
  engine does not report: it shows in the iterations of a long linear solve.

These run on the pin with ``precond="block"``. Its parser has no
``-precond twoLevel`` (fork #1484), so the two tests of the coarse grid skip
there, and no warrant row is one of them.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import apeGmsh
from apeGmsh.opensees import apeSees
from apeGmsh.opensees import mpm as mpm_mod
from apeGmsh.results import Results
from tests.opensees.mpm._meshes import grid_nodes, make_fem, quads

pytestmark = pytest.mark.ladruno_fork

_FORK_IMPORT = (
    "from apeGmsh.opensees.emitter.live import get_ops\nops = get_ops()\n")
#: The pin that predates ``-precond twoLevel`` (fork #1484). Delete it, and the
#: two branches that read it, with the pin bump. The whole sha, so a later
#: build that loses the option fails and does not skip.
_PIN_WITHOUT_COARSE_GRID = "3775e268551c247befb78c809ca7e9745c43cd6d"

H, PPC, RHO, GRAV = 0.1, 2, 1000.0, 9.81
W, HC = 0.4, 1.0
E, NU = 1.0e7, 0.3
BULK, SHEAR = E / (3.0 * (1.0 - 2.0 * NU)), E / (2.0 * (1.0 + NU))
#: The confined (P-wave) modulus, and the lateral ratio of uniaxial strain.
M = E * (1.0 - NU) / ((1.0 + NU) * (1.0 - 2.0 * NU))
K0 = NU / (1.0 - NU)
#: A weak Drucker-Prager soil: its cone is below the elastic K0 state.
SIGMA_Y, FRICTION = 1.0e3, 0.1
ROOT23 = math.sqrt(2.0 / 3.0)

#: Added at the end of the deck: what the engine says about itself.
_TAIL = '''
import json as _json
def _q(*a):
    out = ops.mpm(*a)
    return [float(v) for v in (out if isinstance(out, (list, tuple)) else [out])]
_said = {"config": _q("debug", "matrixFreeConfig"),
         "krylov": _q("info", "mfKrylovIters")[0]}
try:
    _said["coarse"] = _q("info", "mfCoarseBuilds")[0]
except Exception:
    _said["coarse"] = None
with open("said.json", "w") as f:
    _json.dump(_said, f)
'''


def _env() -> "dict[str, str]":
    src = str(Path(apeGmsh.__file__).resolve().parents[1])
    env = dict(os.environ, LADRUNO_OPENSEES_QUIET="1")
    env["PYTHONPATH"] = os.pathsep.join(
        [src, *filter(None, [os.environ.get("PYTHONPATH")])])
    return env


def _column(kind: str, *, sides: bool = True, base: bool = True,
            weak: bool = False, tall: int = 1, **solver: Any) -> apeSees:
    """The column, ``tall`` times as high as ``HC``."""
    nodes, ids = grid_nodes((2, 5 * tall), (0.0, 0.0), (W, tall * HC))
    ops = apeSees(make_fem(nodes, {"Column": quads(ids)}), units="N_m_s",
                  _artifacts=False)
    ops.model(ndm=2, ndf=2)
    if weak:
        ops.nDMaterial.DruckerPrager(
            K=BULK, G=SHEAR, sigmaY=SIGMA_Y, rho=FRICTION, rhoBar=FRICTION,
            Kinf=0.0, Ko=0.0, delta1=0.0, delta2=0.0, H=0.0, theta=1.0,
            name="soil")
    else:
        ops.nDMaterial.ElasticIsotropic(E=E, nu=NU, name="soil")
    ops.fix(pg="Column", dofs=[1, 1])          # no free FE DOF (fork v1)
    ops.mpm.grid(origin=(0.0, 0.0), h=H, cells=(4, 10 * tall + 3))
    ops.mpm.body("Column", material="soil", density=RHO, ppc=PPC)
    if sides:
        ops.mpm.fix("xmin", "x")
        ops.mpm.fix("xmax", "x")
    if base:
        ops.mpm.fix("ymin", "xy")
    ops.mpm.mode(kind)
    ops.mpm.solver(**{"precond": "block", **solver})
    return ops


def _launch(root: Path, name: str, ops: apeSees) -> "tuple[Any, Path, str]":
    """Emit ``ops`` with a particle output, run the deck on the fork, and
    return the finished process, its folder and the emitted text."""
    d = root / name
    d.mkdir()
    deck = d / f"{name}.py"
    ops.py(str(deck))
    text = deck.read_text(encoding="utf-8")
    stock = "import openseespy.opensees as ops"
    assert stock in text
    deck.write_text(text.replace(stock, _FORK_IMPORT) + _TAIL, encoding="utf-8")
    proc = subprocess.run([sys.executable, str(deck)], cwd=d, env=_env(),
                          capture_output=True, text=True, check=False)
    return proc, d, text


def _run(root: Path, name: str, build: Callable[[], apeSees],
         loads: Callable[[apeSees], object], mode: str) -> "dict[str, Any]":
    ops = build()
    ops.mpm.output(str(root / name / "out.ladruno").replace("\\", "/"), every=1,
                   fields=("VELOCITY", "STRESS"))
    loads(ops)
    proc, d, text = _launch(root, name, ops)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    r = Results.from_ladruno(str(d / "out.ladruno"))
    try:
        assert r.particles.info().mode == mode
        out: dict[str, Any] = {"deck": text}
        for key in ("POSITION", "VELOCITY", "STRESS"):
            s = r.particles.get(component=key)
            out[key] = [np.asarray(s.output(k)[1]) for k in range(s.n_outputs)]
        out["time"] = np.asarray(s.time)
        return {**out, **json.loads((d / "said.json").read_text(encoding="utf-8"))}
    finally:
        r.close()


def _weigh(steps: int, dt: float) -> Callable[[apeSees], None]:
    def loads(ops: apeSees) -> None:
        ops.mpm.gravity(0.0, -GRAV)
        ops.mpm.analyze(steps, dt)
    return loads


def test_mpm_mode_quasistatic_column_stands_under_its_weight_on_fork(
    tmp_path: Path, record_property: Any,
) -> None:
    """The warrant row of ``mpm.Mode``: one step of 1 s, and the column holds
    ``sigma_yy = -rho g (H - y)`` in every cell row."""
    run = _run(tmp_path, "weight", lambda: _column("quasiStatic"),
               _weigh(1, 1.0), "quasi-static")
    y, syy = run["POSITION"][0][:, 1], run["STRESS"][-1][:, 1]
    row = np.floor(y / H + 1e-9).astype(int)
    assert syy.size == 160 and set(row.tolist()) == set(range(10))
    mean = np.array([syy[row == k].mean() for k in range(10)])
    want = -RHO * GRAV * (HC - H * (np.arange(10) + 0.5))
    err = float(np.abs(mean - want).max() / (RHO * GRAV * HC))
    record_property("weight_rel_err", err)
    assert err < 1e-6


def test_mpm_solver_settings_reach_the_engine_on_fork(tmp_path: Path) -> None:
    """The warrant row of ``mpm.Solver``: the engine answers the five values
    apeGmsh wrote, each another than its own default, and the restart count
    :data:`apeGmsh.opensees.mpm.FORK_KRYLOV_RESTARTS` claims."""
    run = _run(tmp_path, "settings",
               lambda: _column("quasiStatic", tol=2.0e-6, max_iter=33, krylov=150),
               _weigh(1, 1.0), "quasi-static")
    got = run["config"]
    assert got[0] == 1.0                                     # matrix-free
    assert got[8] == 2.0e-6                                  # -tol
    assert (got[10], got[11]) == (33.0, 150.0)               # -maxIter, -krylov
    assert got[12] == mpm_mod.FORK_KRYLOV_RESTARTS
    assert got[15] == 1.0                                    # node blocks
    assert (got[2], got[3], got[4]) == (0.5, 0.25, 0.0)      # Newmark, unasked


def test_implicit_free_fall_on_fork(tmp_path: Path, record_property: Any) -> None:
    """A free column falls with ``v = -g (t - dt / 2)``. ``-g t`` would be
    11 % higher here and is not what a correct run gives: the particles start
    with zero acceleration, so the first step counts half."""
    steps, dt = 5, 2.0e-3
    run = _run(tmp_path, "fall",
               lambda: _column("implicit", sides=False, base=False),
               lambda ops: _weigh(steps, dt)(ops), "implicit")
    t = float(run["time"][-1])
    np.testing.assert_allclose(t, steps * dt, rtol=1e-9)
    v = float(run["VELOCITY"][-1][:, 1].mean())
    record_property("fall_v", v)
    np.testing.assert_allclose(v, -GRAV * (t - dt / 2), rtol=1e-4)


def test_a_step_that_cannot_converge_stops_the_deck_on_fork(tmp_path: Path) -> None:
    """Two solver iterations and a residual of 1e-14 cannot be met. The deck
    stops at its ``analyze``; the same deck with the default values runs on."""
    def deck(**solver: Any) -> apeSees:
        ops = _column("quasiStatic", **solver)
        ops.mpm.gravity(0.0, -GRAV)
        ops.mpm.analyze(1, 1.0)
        return ops

    proc, d, _ = _launch(tmp_path, "tight", deck(tol=1e-14, max_iter=1, krylov=1))
    assert proc.returncode != 0
    assert "ERROR mpm analyze" in proc.stdout + proc.stderr
    assert not (d / "said.json").exists()
    proc, d, _ = _launch(tmp_path, "normal", deck())
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    assert (d / "said.json").exists()


def test_gridvel_strains_the_column_in_quasistatic_on_fork(tmp_path: Path) -> None:
    """The top of the column is pressed down by ``v`` times the area of the
    trapezoid profile under each step, so the stress grows by ``M v dPhi / H``;
    and an affine velocity ``L x`` strains it by ``L dt``."""
    v, dt = -5.0e-4, 2.0

    def press(ops: apeSees) -> None:
        ops.mpm.gridvel("top", ((-0.01, HC - 0.01), (W + 0.01, 1.31)), ("free", v),
                        profile=(dt, 2 * dt, 6 * dt))
        ops.mpm.analyze(6, dt)

    run = _run(tmp_path, "press", lambda: _column("quasiStatic"), press,
               "quasi-static")
    means = [float(s[:, 1].mean()) for s in run["STRESS"]]
    # At rest for one step, up over two, one at v, down over two.
    np.testing.assert_allclose(np.diff(means) / (M * v * dt / HC),
                               [0.0, 0.25, 0.75, 1.0, 0.75, 0.25], atol=2e-3)

    def strain(ops: apeSees) -> None:
        ops.mpm.gridvelAffine("squeeze", ((-0.2, -0.2), (0.6, 1.4)),
                              ((v, 0.0), (0.0, 0.0)))
        ops.mpm.analyze(1, dt)

    run = _run(tmp_path, "strain",
               lambda: _column("quasiStatic", sides=False, base=False), strain,
               "quasi-static")
    np.testing.assert_allclose(run["STRESS"][-1][:, 0], M * v * dt, rtol=5e-3)
    np.testing.assert_allclose(run["STRESS"][-1][:, 1], K0 * M * v * dt, rtol=5e-3)


def test_stage_works_in_quasistatic_on_fork(tmp_path: Path) -> None:
    """Drucker-Prager soil weighed at stage 0 (elastic) holds the lateral
    ratio ``nu / (1 - nu)`` of uniaxial strain, a state outside its cone; at
    stage 2 the next step brings it back to the cone, at a higher ratio."""
    def staged(ops: apeSees) -> None:
        ops.mpm.gravity(0.0, -GRAV)
        ops.mpm.stage("soil", 0)
        ops.mpm.analyze(1, 1.0)
        ops.mpm.stage("soil", 2)
        ops.mpm.analyze(1, 1.0)

    run = _run(tmp_path, "staged", lambda: _column("quasiStatic", weak=True),
               staged, "quasi-static")
    deep = run["POSITION"][0][:, 1] < 0.4
    elastic, plastic = (s[deep] for s in run["STRESS"][-2:])
    np.testing.assert_allclose(elastic[:, 0] / elastic[:, 1], K0, rtol=5e-3)

    def outside_cone(s: np.ndarray, szz_ratio: float) -> np.ndarray:
        """``f1`` with ``sigma_zz = szz_ratio * sigma_yy`` (both faces of a
        laterally confined column see the same ratio)."""
        sxx, syy = s[:, 0], s[:, 1]
        szz = szz_ratio * syy
        p = (sxx + syy + szz) / 3.0
        dev = np.sqrt((sxx - p) ** 2 + (syy - p) ** 2 + (szz - p) ** 2)
        return dev + FRICTION * 3.0 * p - ROOT23 * SIGMA_Y

    assert (outside_cone(elastic, K0) > 0.0).all()
    ratio = plastic[:, 0] / plastic[:, 1]
    assert (ratio > K0 + 0.05).all(), ratio.min()


def test_the_coarse_grid_gives_the_block_answer_on_fork(
    tmp_path: Path, record_property: Any,
) -> None:
    """The two preconditioners solve one system: the stresses agree, and the
    engine says that it built a coarse grid, without which the comparison
    would say nothing. It is asked for at once: this column needs 20
    iterations. Not a warrant row: it skips on the pin."""
    from apeGmsh.opensees.emitter.live import get_backend_build

    if get_backend_build() == _PIN_WITHOUT_COARSE_GRID:
        ops = _column("quasiStatic", precond="twoLevel")
        ops.mpm.analyze(1, 1.0)
        proc, d, _ = _launch(tmp_path, "refused", ops)
        assert proc.returncode != 0 and not (d / "said.json").exists()
        assert "-precond" in proc.stdout + proc.stderr
        pytest.skip("this fork release refuses -precond twoLevel (fork #1484)")
    runs = {
        p: _run(tmp_path, p, lambda p=p, kw=kw: _column(
                    "quasiStatic", tol=1e-7, precond=p, **kw),
                _weigh(1, 1.0), "quasi-static")
        for p, kw in (("twoLevel", {"coarse_after": 0}), ("block", {}))}
    assert runs["block"]["config"][15] == 1.0
    assert runs["twoLevel"]["config"][15] == 2.0
    assert runs["block"]["coarse"] == 0.0 and runs["twoLevel"]["coarse"] >= 1.0
    diff = np.abs(runs["block"]["STRESS"][-1] - runs["twoLevel"]["STRESS"][-1]).max()
    record_property("two_level_rel_diff", float(diff) / (RHO * GRAV * HC))
    assert diff < 1e-6 * RHO * GRAV * HC


def test_the_fork_default_of_coarse_after_is_the_one_apegmsh_checks_on_fork(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, record_property: Any,
) -> None:
    """A deck without ``-coarseAfter`` takes exactly the iterations of one that
    writes :data:`apeGmsh.opensees.mpm.FORK_COARSE_AFTER`, and each later
    start costs one iteration more. So this fails when the fork changes its
    default, and when apeGmsh writes another value. The column is ten times as
    high, because the linear solve must last longer than the default. One
    thread, so that the count repeats. Not a warrant row: it skips on the pin."""
    from apeGmsh.opensees.emitter.live import get_backend_build

    if get_backend_build() == _PIN_WITHOUT_COARSE_GRID:
        pytest.skip("this fork release refuses -precond twoLevel (fork #1484)")
    monkeypatch.setenv("LADRUNO_THREADS", "1")
    after = mpm_mod.FORK_COARSE_AFTER

    def iterations(name: str, **solver: int) -> float:
        run = _run(tmp_path, name,
                   lambda: _column("quasiStatic", tall=10, precond="twoLevel",
                                   **solver),
                   _weigh(1, 1.0), "quasi-static")
        assert run["coarse"] >= 1.0
        assert ("-coarseAfter" in run["deck"]) == bool(solver)
        return float(run["krylov"])

    left_out = iterations("left_out")
    record_property("coarse_after_default_iterations", left_out)
    assert left_out == iterations("default", coarse_after=after)
    assert left_out + 1 == iterations("later", coarse_after=after + 1)
