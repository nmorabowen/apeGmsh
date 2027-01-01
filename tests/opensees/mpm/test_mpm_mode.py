"""``ops.mpm.mode`` and ``ops.mpm.solver`` on the bridge (ADR 0134 Amendment 7).

``mpm mode quasiStatic|implicit -matrixFree`` selects the fork's implicit
engine and ``mpm solver matrixFree ...`` says how a step is solved
(``OPS_LadrunoMPM.cpp``, ``sub == "mode"`` and ``sub == "solver"``). Oracles:

* the deck lines, spelled out, in declaration order; a deck without a mode
  holds the ``mpm`` lines it held before;
* ``model.h5`` holds the two rows and replays them;
* every refusal names its cause, and leaves no deck, no set, no declaration;
* the thread warning is raised for a run of an implicit model and for nothing
  else.

The fork side is ``integration_ladruno/test_mpm_mode_live.py``.
"""
from __future__ import annotations

import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from apeGmsh.opensees import OpenSeesModel, apeSees
from apeGmsh.opensees import apesees as apesees_mod
from apeGmsh.opensees import mpm as mpm_mod
from apeGmsh.opensees._internal.build.errors import BridgeError

from ._meshes import grid_nodes, make_fem, quads

H = 0.1
REFUSED = (BridgeError, mpm_mod.MPMError)
SOLVER_TCL = ("mpm solver matrixFree -tol 1e-05 -maxIter 60 -krylov 200 "
              "-precond twoLevel")
SAND_KW = dict(
    G0=264.32, nu=0.3129, e_init=0.6944, Mc=1.3309, c=0.71, lambda_c=0.027,
    e0=0.83, ksi=0.45, P_atm=101.0, m=0.005, h0=1.3, Ch=0.968, nb=3.5,
    A0=0.05, nd=5.75, z_max=12.5, cz=1100.0, rho=2.0)


def _bridge(*, material: str = "soil") -> apeSees:
    """A 1.0 x 0.4 block on the base of the grid, its mesh nodes fixed."""
    nodes, ids = grid_nodes((4, 2), (0.5, 0.0), (1.5, 0.4))
    ops = apeSees(make_fem(nodes, {"Soil": quads(ids)}), units="N_m_s",
                  _artifacts=False)
    ops.model(ndm=2, ndf=2)
    ops.nDMaterial.ElasticIsotropic(E=1.0e7, nu=0.3, name="soil")
    if material == "sand":
        ops.nDMaterial.LadrunoSANISAND(**SAND_KW, name="sand")
    ops.fix(pg="Soil", dofs=[1, 1])
    ops.mpm.grid(origin=(0.0, 0.0), h=H, cells=(20, 10))
    ops.mpm.body("Soil", material=material, density=1000.0, ppc=2)
    ops.mpm.fix("ymin", "xy")
    ops.mpm.gravity(0.0, -9.81)
    return ops


def _implicit(ops: apeSees, kind: str = "quasiStatic", **solver: Any) -> apeSees:
    ops.mpm.mode(kind)
    ops.mpm.solver(**solver)
    return ops


def _mpm_lines(text: str, start: str) -> list[str]:
    return [ln for ln in text.splitlines() if ln.startswith(start)]


def _no_files(tmp_path: Path) -> None:
    assert sorted(p.name for p in tmp_path.iterdir()) == []


# -- the deck -----------------------------------------------------------------

@pytest.mark.parametrize("kind", ["quasiStatic", "implicit"])
def test_mode_and_solver_write_the_fork_lines(tmp_path: Path, kind: str) -> None:
    ops = _implicit(_bridge(), kind)
    ops.mpm.analyze(10, 0.1)
    ops.tcl(str(tmp_path / "a.tcl"))
    ops.py(str(tmp_path / "b.py"))
    tcl = _mpm_lines((tmp_path / "a.tcl").read_text(encoding="utf-8"), "mpm ")
    assert tcl[2:] == [
        "mpm fix ymin xy", "mpm gravity 0.0 -9.81",
        f"mpm mode {kind} -matrixFree", SOLVER_TCL, "mpm analyze 10 0.1"]
    py = _mpm_lines((tmp_path / "b.py").read_text(encoding="utf-8"), "ops.mpm(")
    assert py[-3:] == [
        f"ops.mpm('mode', '{kind}', '-matrixFree')",
        "ops.mpm('solver', 'matrixFree', '-tol', 1e-05, '-maxIter', 60, "
        "'-krylov', 200, '-precond', 'twoLevel')",
        "ops.mpm('analyze', 10, 0.1)"]


@pytest.mark.parametrize("solver,tail", [
    ({}, "twoLevel"),
    ({"coarse_after": 0}, "twoLevel -coarseAfter 0"),
    ({"coarse_after": 80}, "twoLevel -coarseAfter 80"),
    ({"precond": "block"}, "block"),
])
def test_the_deck_holds_coarse_after_only_when_given(
    tmp_path: Path, solver: "dict[str, Any]", tail: str,
) -> None:
    """Left out, the fork's default holds. ``0`` is a value, not "left out",
    and so is the fork's own 80. The fork refuses the option beside ``block``."""
    ops = _implicit(_bridge(), **solver)
    ops.mpm.analyze(1, 1.0)
    ops.tcl(str(tmp_path / "a.tcl"))
    text = (tmp_path / "a.tcl").read_text(encoding="utf-8")
    assert _mpm_lines(text, "mpm solver") == [
        f"mpm solver matrixFree -tol 1e-05 -maxIter 60 -krylov 200 -precond {tail}"]


def test_a_deck_without_mode_is_unchanged(tmp_path: Path) -> None:
    """Without the two members the ``mpm`` lines are the explicit deck's."""
    ops = _bridge()
    ops.mpm.damping(0.05)
    ops.mpm.analyze(10, 1.0e-4)
    ops.tcl(str(tmp_path / "a.tcl"))
    lines = _mpm_lines((tmp_path / "a.tcl").read_text(encoding="utf-8"), "mpm ")
    assert lines == [
        "mpm grid 7 -origin 0.0 0.0 -h 0.1 -cells 20 10",
        "mpm particles -file [file join [file dirname [info script]] "
        "{a.particles.h5}]",
        "mpm fix ymin xy", "mpm gravity 0.0 -9.81", "mpm damping local 0.05",
        "mpm analyze 10 0.0001"]


def test_the_archive_replays_mode_and_solver(tmp_path: Path) -> None:
    ops = _implicit(_bridge(), "implicit", krylov=100, coarse_after=80)
    ops.mpm.analyze(10, 0.1)
    ops.h5(str(tmp_path / "m.h5"))
    ops.tcl(str(tmp_path / "a.tcl"))
    model = OpenSeesModel.from_h5(str(tmp_path / "m.h5"))
    rows = [r.args for r in model.commands() if r.token == "mpm"]
    assert ("mode", "implicit", "-matrixFree") in rows
    assert ("solver", "matrixFree", "-tol", 1e-5, "-maxIter", 60, "-krylov",
            100, "-precond", "twoLevel", "-coarseAfter", 80) in rows
    model.build("tcl", out=str(tmp_path / "r.tcl"))
    deck, replay = (
        _mpm_lines((tmp_path / f).read_text(encoding="utf-8"), "mpm ")
        for f in ("a.tcl", "r.tcl"))
    assert [ln.replace("r.particles", "a.particles") for ln in replay] == deck


# -- refusals of one member ---------------------------------------------------

@pytest.mark.parametrize("make,match", [
    (lambda: mpm_mod.Mode(kind="explicit"),
     r"Mode\.kind must be one of \('quasiStatic', 'implicit'\), got 'explicit'; "
     r"the explicit engine is the default, so leave out ops\.mpm\.mode"),
    (lambda: mpm_mod.Mode(kind="static"), r"Mode\.kind .*got 'static'"),
    (lambda: mpm_mod.Solver(tol=0.0), r"Solver\.tol must be > 0 and < 1, got 0\.0"),
    (lambda: mpm_mod.Solver(tol=1.0), r"Solver\.tol must be > 0 and < 1, got 1\.0"),
    (lambda: mpm_mod.Solver(tol="1e-5"),  # type: ignore[arg-type]
     r"Solver\.tol must be a number"),
    (lambda: mpm_mod.Solver(max_iter=0), r"Solver\.max_iter must be an integer >= 1"),
    (lambda: mpm_mod.Solver(krylov=0), r"Solver\.krylov must be an integer >= 1"),
    (lambda: mpm_mod.Solver(precond="diag"),
     r"Solver\.precond must be one of \('twoLevel', 'block'\), got 'diag'"),
    (lambda: mpm_mod.Solver(precond="block", coarse_after=0),
     r"Solver\.coarse_after belongs to precond='twoLevel'"),
    (lambda: mpm_mod.Solver(coarse_after=-1),
     r"Solver\.coarse_after must be an integer >= 0"),
    (lambda: mpm_mod.Solver(coarse_after=800),
     r"Solver\.coarse_after=800 never starts the coarse grid: it must be below "
     r"krylov \* 4 = 800"),
    (lambda: mpm_mod.Solver(krylov=20),
     r"Solver\.krylov=20 never starts the coarse grid: without coarse_after the "
     r"fork starts it after 80 iterations, .* at most krylov \* 4 = 80 "),
])
def test_mode_and_solver_arguments_refuse_by_name(
    make: Callable[[], Any], match: str,
) -> None:
    with pytest.raises(mpm_mod.MPMError, match=match):
        make()


def test_the_last_useful_coarse_after_is_admitted() -> None:
    assert mpm_mod.Solver(coarse_after=799).args()[-1] == 799
    assert mpm_mod.Solver(krylov=1, coarse_after=3).args()[-1] == 3


def test_the_smallest_krylov_that_reaches_the_fork_default_is_admitted() -> None:
    """21 * 4 = 84 iterations reach the fork's 80; 20 * 4 do not. A smaller
    ``krylov`` is fine with a value it reaches, or without a coarse grid."""
    assert mpm_mod.Solver(krylov=21).args()[-1] == "twoLevel"
    assert mpm_mod.Solver(krylov=20, coarse_after=0).args()[-1] == 0
    assert mpm_mod.Solver(krylov=20, precond="block").args()[-1] == "block"


def test_a_second_mode_or_solver_refuses_at_the_call() -> None:
    ops = _implicit(_bridge())
    n = len(ops._primitives)
    with pytest.raises(mpm_mod.MPMError,
                       match=r"apeSees\.mpm\.mode: this model already declares"):
        ops.mpm.mode("implicit")
    with pytest.raises(mpm_mod.MPMError,
                       match=r"apeSees\.mpm\.solver: this model already declares"):
        ops.mpm.solver()
    with pytest.raises(mpm_mod.MPMError, match="Solver.tol"):
        ops.mpm.solver(tol=2.0)
    assert len(ops._primitives) == n


# -- refusals of the model ----------------------------------------------------

def _late(word: str) -> Callable[[apeSees], None]:
    def declare(ops: apeSees) -> None:
        if word == "solver":
            ops.mpm.mode("quasiStatic")
        ops.mpm.analyze(1, 1.0)
        if word == "mode":
            ops.mpm.mode("quasiStatic")
        ops.mpm.solver()
    return declare


def _beside(kind: str, member: Callable[[apeSees], Any]) -> Callable[[apeSees], None]:
    def declare(ops: apeSees) -> None:
        member(ops)
        _implicit(ops, kind)
    return declare


REFUSALS: list[tuple[str, Callable[[apeSees], Any], str]] = [
    ("mode-alone", lambda ops: ops.mpm.mode("quasiStatic"),
     r"ops\.mpm\.mode\('quasiStatic'\) needs ops\.mpm\.solver\(\)"),
    ("solver-alone", lambda ops: ops.mpm.solver(),
     r"ops\.mpm\.solver has no effect in the explicit engine"),
    ("late-mode", _late("mode"),
     r"ops\.mpm\.mode is declared after an ops\.mpm\.analyze that runs steps"),
    ("late-solver", _late("solver"),
     r"ops\.mpm\.solver is declared after an ops\.mpm\.analyze that runs steps"),
    ("wall-qs", _beside("quasiStatic", lambda ops: ops.mpm.wall("xmin", 0.3)),
     r"ops\.mpm\.wall works in the explicit engine only"),
    ("wall-im", _beside("implicit", lambda ops: ops.mpm.wall("xmin", 0.3)),
     r"ops\.mpm\.wall works in the explicit engine only"),
    ("damping", _beside("quasiStatic", lambda ops: ops.mpm.damping(0.05)),
     r"ops\.mpm\.damping \(local damping\) works in the explicit engine only"),
    ("safety", _beside("implicit", lambda ops: ops.mpm.safety(0.9)),
     r"ops\.mpm\.safety scales the explicit step limit"),
    ("flip-qs", _beside("quasiStatic", lambda ops: ops.mpm.flip(0.99)),
     r"ops\.mpm\.flip has no effect with ops\.mpm\.mode\('quasiStatic'\)"),
]


@pytest.mark.parametrize("dialect", ["tcl", "stream", "py", "h5"])
@pytest.mark.parametrize("declare,match", [(d, m) for _, d, m in REFUSALS],
                         ids=[i for i, _, _ in REFUSALS])
def test_model_wide_mode_refusals(
    tmp_path: Path, declare: Callable[[apeSees], Any], match: str, dialect: str,
) -> None:
    ops = _bridge()
    declare(ops)
    ops.mpm.analyze(1, 1.0)
    out = str(tmp_path / f"a.{'tcl' if dialect == 'stream' else dialect}")
    with pytest.raises(REFUSED, match=match):
        if dialect == "stream":
            ops.tcl(out, stream=True)
        else:
            getattr(ops, dialect)(out)
    _no_files(tmp_path)


@pytest.mark.parametrize("cls,make", [
    ("mode", lambda: mpm_mod.Mode(kind="implicit")),
    ("solver", lambda: mpm_mod.Solver()),
])
def test_two_of_one_member_in_a_block_refuse(cls: str, make: Any) -> None:
    """The block's own check: a member registered past the namespace."""
    ops = _implicit(_bridge())
    block = [*ops.build().mpm_members(), make()]
    with pytest.raises(mpm_mod.MPMError,
                       match=rf"declares ops\.mpm\.{cls} at most once"):
        mpm_mod.mpm_block(block, ndm=2)


def test_flip_is_admitted_in_implicit(tmp_path: Path) -> None:
    """A Newmark step has a velocity, so the FLIP fraction acts on it."""
    ops = _bridge()
    ops.mpm.flip(0.99)
    _implicit(ops, "implicit")
    ops.mpm.analyze(1, 0.01)
    ops.tcl(str(tmp_path / "a.tcl"))
    assert "mpm flip 0.99" in (tmp_path / "a.tcl").read_text(encoding="utf-8")


def test_an_analyze_of_zero_steps_does_not_fix_the_mode(tmp_path: Path) -> None:
    ops = _bridge()
    ops.mpm.analyze(0, 1.0)
    _implicit(ops)
    ops.mpm.analyze(1, 1.0)
    ops.tcl(str(tmp_path / "a.tcl"))
    assert (tmp_path / "a.tcl").is_file()


def test_a_solver_before_its_mode_is_admitted(tmp_path: Path) -> None:
    ops = _bridge()
    ops.mpm.solver()
    ops.mpm.mode("quasiStatic")
    ops.mpm.analyze(1, 1.0)
    ops.tcl(str(tmp_path / "a.tcl"))
    text = (tmp_path / "a.tcl").read_text(encoding="utf-8")
    assert text.index("mpm solver") < text.index("mpm mode")


def test_sanisand_with_mode_says_not_offered(tmp_path: Path) -> None:
    ops = _implicit(_bridge(material="sand"))
    ops.mpm.analyze(1, 1.0)
    with pytest.raises(REFUSED, match=(
            r"mpm body 'Soil' is LadrunoSANISAND: with ops\.mpm\.mode this "
            r"material is not offered yet")):
        ops.tcl(str(tmp_path / "a.tcl"))
    ops = _bridge(material="sand")
    ops.mpm.analyze(1, 1.0e-4)
    with pytest.raises(REFUSED, match=(
            r"mpm body 'Soil' is LadrunoSANISAND, and the fork refuses SANISAND "
            r"particles in explicit mode F .*Without ops\.mpm\.mode the deck "
            r"runs mode F")):
        ops.tcl(str(tmp_path / "a.tcl"))
    _no_files(tmp_path)


# -- ordinary analysis commands -----------------------------------------------

CHAIN: list[tuple[str, Callable[[apeSees], Any]]] = [
    ("Plain", lambda ops: ops.constraints.Plain()),
    ("RCM", lambda ops: ops.numberer.RCM()),
    ("UmfPack", lambda ops: ops.system.UmfPack()),
    ("NormUnbalance", lambda ops: ops.test.NormUnbalance(tol=1e-6, max_iter=10)),
    ("Newton", lambda ops: ops.algorithm.Newton()),
    ("Newmark", lambda ops: ops.integrator.Newmark(gamma=0.6, beta=0.3025)),
    ("Transient", lambda ops: ops.analysis.Transient()),
]


def test_the_chain_cases_are_every_family() -> None:
    ops = _bridge()
    prims = [declare(ops) for _, declare in CHAIN]
    bases = apesees_mod._ANALYSIS_CHAIN_BASES
    assert len(prims) == len(bases)
    assert all(any(isinstance(p, b) for p in prims) for b in bases)


@pytest.mark.parametrize("dialect", ["tcl", "py", "h5"])
@pytest.mark.parametrize("name,declare", CHAIN, ids=[n for n, _ in CHAIN])
def test_every_analysis_chain_family_refuses_with_mode(
    tmp_path: Path, name: str, declare: Callable[[apeSees], Any], dialect: str,
) -> None:
    """The matrix-free step reads none of them, except a Newmark: that one
    changes gamma and beta without a word."""
    ops = _bridge()
    declare(ops)
    _implicit(ops, "implicit")
    ops.mpm.analyze(1, 0.01)
    with pytest.raises(BridgeError, match=(
            rf"ops\.mpm\.mode runs its own matrix-free solve and reads no "
            rf"analysis commands; remove {name} ")):
        getattr(ops, dialect)(str(tmp_path / f"a.{dialect}"))
    _no_files(tmp_path)


def test_a_chain_without_mode_still_emits(tmp_path: Path) -> None:
    ops = _bridge()
    for _, declare in CHAIN:
        declare(ops)
    ops.mpm.analyze(1, 1.0e-4)
    ops.tcl(str(tmp_path / "a.tcl"))
    assert "integrator Newmark" in (tmp_path / "a.tcl").read_text(encoding="utf-8")


class _NoCluster:
    def submit(self, *a: Any, **k: Any) -> Any:
        raise AssertionError("the job was submitted")


@pytest.mark.parametrize("verb", ["tcl", "py", "run_remote"])
def test_analyze_steps_refuses_with_mode(tmp_path: Path, verb: str) -> None:
    ops = _implicit(_bridge())
    ops.mpm.analyze(1, 1.0)
    job = tmp_path / "job"
    job.mkdir()
    with pytest.raises(BridgeError, match=(
            r"analyze_steps= appends an ordinary analyze, which an MPM model "
            r"with ops\.mpm\.mode cannot run; declare ops\.mpm\.analyze")):
        if verb == "run_remote":
            ops.run_remote(str(job), cluster=_NoCluster(),  # type: ignore[arg-type]
                           analyze_steps=10, analyze_dt=0.1)
        else:
            getattr(ops, verb)(str(job / f"a.{verb}"), analyze_steps=10,
                               analyze_dt=0.1)
    _no_files(job)


# -- the thread warning -------------------------------------------------------

def _run(ops: apeSees, verb: str, path: Path, monkeypatch: pytest.MonkeyPatch,
         *, run: bool = True) -> list[str]:
    """The thread warnings of ``ops.<verb>(run=)``, OpenSees stubbed out."""
    ran: list[Any] = []
    monkeypatch.setattr(apesees_mod, "stream_run",
                        lambda *a, **k: ran.append(a))
    monkeypatch.setattr(apesees_mod, "_resolve_opensees_binary",
                        lambda *a, **k: "OpenSees")
    monkeypatch.setattr(apesees_mod, "log_proves_completion", lambda p: False)
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        getattr(ops, verb)(str(path / f"a.{verb}"), run=run)
    assert len(ran) == int(run)
    found = [w for w in got if issubclass(w.category, mpm_mod.MPMThreadsWarning)]
    assert all(w.filename == __file__ for w in found), "it names the caller's line"
    return [str(w.message) for w in found]


@pytest.mark.parametrize("verb", ["tcl", "py"])
@pytest.mark.parametrize("value", [None, "", "  "])
def test_a_run_without_threads_warns_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, verb: str, value: str | None,
) -> None:
    monkeypatch.delenv("LADRUNO_THREADS", raising=False)
    if value is not None:
        monkeypatch.setenv("LADRUNO_THREADS", value)
    ops = _implicit(_bridge())
    ops.mpm.analyze(1, 1.0)
    (message,) = _run(ops, verb, tmp_path, monkeypatch)
    assert "uses one thread, because LADRUNO_THREADS is not set" in message


@pytest.mark.parametrize("verb", ["tcl", "py"])
@pytest.mark.parametrize("case", ["one", "twelve", "explicit", "emit-only"])
def test_no_thread_warning_when_there_is_nothing_to_say(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, verb: str, case: str,
) -> None:
    monkeypatch.delenv("LADRUNO_THREADS", raising=False)
    if case in ("one", "twelve"):
        monkeypatch.setenv("LADRUNO_THREADS", {"one": "1", "twelve": "12"}[case])
    ops = _bridge() if case == "explicit" else _implicit(_bridge())
    ops.mpm.analyze(1, 1.0e-4)
    assert _run(ops, verb, tmp_path, monkeypatch, run=case != "emit-only") == []
