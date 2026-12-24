"""The stock engine behind the deck checks of #3511, on closed forms.

The py deck runs in a child process on whatever ``openseespy`` this
interpreter has. On stock it stops with the message. With the check taken out
it runs to the end, exits 0 and is wrong: that half proves the first one can
see the defect.

* ``TenNodeTetrahedron``: a cube, nu=0, base fixed, consistent traction q on
  the top: ``u = q H / E``. Stock gives 6 times that.
* ``integrator LadrunoLoadControl 0.25``: two steps end at load factor 0.5.
  Stock warns and steps with its default ``LoadControl 1.0``: 2.0.

If a stock wheel ever ships a right ``TenNodeTetrahedron``, the 6x test fails:
lift the refusal in ``_internal/build/fork_types.py``.
"""
from __future__ import annotations

import subprocess
import sys
import warnings
from pathlib import Path

import pytest

from apeGmsh import apeGmsh
from apeGmsh.opensees import OpenSeesModel, apeSees
from apeGmsh.opensees._internal.build.fork_types import (
    TET10_FORK_GUARD,
    ForkOnlyType,
    integrator_fork_guard,
)
from apeGmsh.opensees._internal.build.stage_emit import fork_guard_lines

pytestmark = pytest.mark.live

E, H, Q = 1000.0, 1.0, 3.0
U_EXACT = Q * H / E

_GUARDS = {
    "tet10": TET10_FORK_GUARD,
    "integrator": integrator_fork_guard("LadrunoLoadControl"),
}
#: case -> (the right answer, stock's answer)
_ANSWERS = {"tet10": (U_EXACT, 6 * U_EXACT), "integrator": (0.5, 2.0)}


def _run(*argv: str) -> "subprocess.CompletedProcess[str]":
    return subprocess.run(
        [sys.executable, *argv], capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=300, check=False)


@pytest.fixture(scope="module")
def deck_engine() -> str:
    """What a py deck run by this interpreter imports: ``"stock"`` or
    ``"fork"``; skips when it imports nothing."""
    probe = _run("-c", "import openseespy.opensees as ops\n"
                       "print('KIND', hasattr(ops, 'ladrunoBuild'))")
    if probe.returncode != 0:
        pytest.skip(f"no openseespy for a py deck: {probe.stderr[-300:]}")
    return "fork" if "KIND True" in probe.stdout else "stock"


def _model(case: str) -> "tuple[apeSees, int]":
    """The cube, and a node of its top face."""
    with apeGmsh(model_name="cube", verbose=False) as g:
        g.model.geometry.add_box(0.0, 0.0, 0.0, 1.0, 1.0, H, label="v")
        g.physical.add_volume("v", name="Body")
        for z, name in ((0.0, "Base"), (H, "Top")):
            g.physical.add_surface(
                g.model.select(None, dim=2)
                .in_box((-1, -1, z - 0.01), (2, 2, z + 0.01)).result().tags(),
                name=name)
        with g.loads.case("pull"):
            g.loads.surface.traction(
                "Top", vector=(0.0, 0.0, Q), reduction="consistent")
        g.mesh.sizing.set_global_size(0.7)
        g.mesh.generation.generate(dim=3)
        if case == "tet10":
            g.mesh.generation.set_order(2, bubble=False)
        fem = g.mesh.queries.get_fem_data(dim=None)
    ops = apeSees(fem)
    ops.model(ndm=3, ndf=3)
    mat = ops.nDMaterial.ElasticIsotropic(E=E, nu=0.0)
    ops.fix(pg="Base", dofs=(1, 1, 1))
    with ops.pattern.Plain(series=ops.timeSeries.Linear()) as p:
        p.from_model("pull")
    ops.constraints.Transformation()
    ops.numberer.RCM()
    ops.system.UmfPack()
    ops.test.NormDispIncr(tol=1e-10, max_iter=10)
    ops.algorithm.Linear()
    if case == "tet10":
        ops.element.TenNodeTetrahedron(pg="Body", material=mat)
        ops.integrator.LoadControl(dlam=0.5)
    else:
        ops.element.FourNodeTetrahedron(pg="Body", material=mat)
        ops.integrator.LadrunoLoadControl(dlam=0.25)
    ops.analysis.Static()
    return ops, int(min(fem.nodes.select(pg="Top").ids))


def _deck(case: str, path: Path) -> str:
    """Write the py deck at ``path``: two steps, then its answer printed."""
    ops, top = _model(case)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ops.py(str(path), analyze_steps=2)
    text = path.read_text(encoding="utf-8")
    answer = "ops.getTime()" if case == "integrator" else (
        f"ops.nodeDisp({top}, 3)")
    text += f"\nprint('ANSWER', repr({answer}))\n"
    path.write_text(text, encoding="utf-8")
    return text


def _answer(run: "subprocess.CompletedProcess[str]") -> float:
    (line,) = [ln for ln in run.stdout.splitlines() if ln.startswith("ANSWER")]
    return float(line.split()[1])


def _without_guard(text: str, guard: ForkOnlyType) -> str:
    block = "\n".join(fork_guard_lines(guard, "py")) + "\n"
    assert text.count(block) == 1
    return text.replace(block, "")


@pytest.mark.parametrize("case", _GUARDS)
def test_the_deck_stops_on_stock_with_the_message(
    tmp_path: Path, deck_engine: str, case: str,
) -> None:
    if deck_engine != "stock":
        pytest.skip("stock-only: this interpreter's openseespy is the fork")
    _deck(case, tmp_path / "m.py")
    run = _run(str(tmp_path / "m.py"))
    assert run.returncode != 0
    assert _GUARDS[case].message in run.stderr
    assert "ANSWER" not in run.stdout


@pytest.mark.parametrize("case", _GUARDS)
def test_without_the_check_stock_exits_0_with_the_wrong_answer(
    tmp_path: Path, deck_engine: str, case: str,
) -> None:
    if deck_engine != "stock":
        pytest.skip("stock-only: this interpreter's openseespy is the fork")
    text = _without_guard(_deck(case, tmp_path / "m.py"), _GUARDS[case])
    (tmp_path / "bare.py").write_text(text, encoding="utf-8")
    run = _run(str(tmp_path / "bare.py"))
    assert run.returncode == 0, run.stderr
    assert _answer(run) == pytest.approx(_ANSWERS[case][1], rel=1e-9)


@pytest.mark.parametrize("case", _GUARDS)
def test_a_run_on_stock_raises(
    tmp_path: Path, deck_engine: str, case: str,
) -> None:
    """``ops.py(run=True)``, and the deck replayed from the archive."""
    if deck_engine != "stock":
        pytest.skip("stock-only: this interpreter's openseespy is the fork")
    ops, _ = _model(case)
    with pytest.raises(RuntimeError, match="requires the Ladruno fork|6x too"):
        ops.py(str(tmp_path / "m.py"), run=True, analyze_steps=2,
               python=sys.executable)
    ops.h5(str(tmp_path / "m.h5"))
    OpenSeesModel.from_h5(str(tmp_path / "m.h5")).build(
        "py", out=str(tmp_path / "replay.py"))
    run = _run(str(tmp_path / "replay.py"))
    assert run.returncode != 0
    assert _GUARDS[case].message in run.stderr


@pytest.mark.ladruno_fork
@pytest.mark.parametrize("case", _GUARDS)
def test_the_deck_runs_on_the_fork_and_is_right(
    tmp_path: Path, deck_engine: str, case: str,
) -> None:
    if deck_engine != "fork":
        pytest.skip("this interpreter's openseespy is stock")
    _deck(case, tmp_path / "m.py")
    run = _run(str(tmp_path / "m.py"))
    assert run.returncode == 0, run.stderr
    assert _answer(run) == pytest.approx(_ANSWERS[case][0], rel=1e-9)
