"""A deck never runs wrong in silence on stock OpenSees (#3511, #2434).

Stock accepts two kinds of type and gets them wrong with exit code 0:
``TenNodeTetrahedron`` (6x too soft) and a fork-only ``integrator`` (openseespy
warns and solves with another one). For both, and on every route that writes a deck:

* a target pinned to stock raises, and leaves no file;
* any other target writes a deck that stops on a build which is not the fork,
  with the message the live route raises.

The decks are run here against stand-ins (a ``tkinter`` Tcl interpreter whose
unknown commands answer 0, a fake ``openseespy``), so the ``suite`` lane holds
them without a backend. The engine behind the refusals, on a real stock
openseespy, is in ``tests/opensees/live/test_stock_deck_guard_live.py``.
"""
from __future__ import annotations

import json
import subprocess
import sys
import types
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import pytest

from apeGmsh import apeGmsh
from apeGmsh.opensees import OpenSeesModel, OpenSeesTarget, apeSees
from apeGmsh.opensees._internal.build.errors import BridgeError
from apeGmsh.opensees._internal.build.fork_types import (
    TET10_FORK_GUARD,
    ForkOnlyType,
    integrator_fork_guard,
)
from apeGmsh.opensees._internal.build.stage_emit import fork_guard_lines
from apeGmsh.opensees._results_route import RUN_COMPLETE_MARKER, write_tcl_driver
from apeGmsh.opensees.emitter import live
from apeGmsh.opensees.emitter.caps import FORK_CHAIN
from apeGmsh.opensees.emitter.py import PyEmitter
from apeGmsh.opensees.emitter.tcl import TclEmitter, deck_backend

from tests.opensees.h5.test_h5_solve_stamp import (
    _CHAIN_TOKENS,
    _FORK,
    _TRANSIENT,
    _chain_frame,
)

_SHA = "0123456789abcdef" * 2 + "01234567"

#: The two damage cases, each with the guard its deck must carry.
_GUARDS = {
    "tet10": TET10_FORK_GUARD,
    "integrator": integrator_fork_guard("LadrunoLoadControl"),
}
_CASES = tuple(_GUARDS)


# ---------------------------------------------------------------------------
# The models: a unit cube, the fork-only type the only difference
# ---------------------------------------------------------------------------


@lru_cache(maxsize=None)
def _fem(order: int, parts: int) -> Any:
    with apeGmsh(model_name="cube", verbose=False) as g:
        g.model.geometry.add_box(0.0, 0.0, 0.0, 1.0, 1.0, 1.0, label="v")
        g.physical.add_volume("v", name="Body")
        for z, name in ((0.0, "Base"), (1.0, "Top")):
            g.physical.add_surface(
                g.model.select(None, dim=2)
                .in_box((-1, -1, z - 0.01), (2, 2, z + 0.01)).result().tags(),
                name=name)
        g.mesh.sizing.set_global_size(1.0)
        g.mesh.generation.generate(dim=3)
        if order == 2:
            g.mesh.generation.set_order(2, bubble=False)
        if parts > 1:
            g.mesh.partitioning.partition(parts)
        return g.mesh.queries.get_fem_data(dim=None)


def _model(case: "str | None", mode: "str | None", *, parts: int = 1,
           staged: bool = False) -> apeSees:
    """``case`` in the model (``None``: tet4 under ``LoadControl``), for a
    target of ``mode`` (``None``: no target)."""
    ops = apeSees(
        _fem(2 if case == "tet10" else 1, parts),
        opensees=None if mode is None else OpenSeesTarget(mode=mode))  # type: ignore[arg-type]
    ops.model(ndm=3, ndf=3)
    mat = ops.nDMaterial.ElasticIsotropic(E=1000.0, nu=0.0, rho=1.0)
    (ops.element.TenNodeTetrahedron if case == "tet10"
     else ops.element.FourNodeTetrahedron)(pg="Body", material=mat)
    ops.fix(pg="Base", dofs=(1, 1, 1))
    chain = dict(
        test=ops.test.NormDispIncr(tol=1e-8, max_iter=10),
        algorithm=ops.algorithm.Linear(),
        integrator=(ops.integrator.LadrunoLoadControl(dlam=0.5)
                    if case == "integrator"
                    else ops.integrator.LoadControl(dlam=0.5)),
        constraints=ops.constraints.Transformation(),
        numberer=ops.numberer.ParallelRCM() if parts > 1 else ops.numberer.RCM(),
        system=ops.system.Mumps() if parts > 1 else ops.system.UmfPack(),
        analysis=ops.analysis.Static(),
    )
    series = ops.timeSeries.Linear()
    if staged:
        with ops.stage(name="push") as s:
            with s.pattern(series=series) as p:
                p.load(pg="Top", forces=(0.0, 0.0, 1.0))
            s.analysis(**chain)
            s.run(n_increments=1)
    else:
        with ops.pattern.Plain(series=series) as p:
            p.load(pg="Top", forces=(0.0, 0.0, 1.0))
    return ops


# ---------------------------------------------------------------------------
# The routes that write a deck (damage case 4)
# ---------------------------------------------------------------------------

#: name -> (model options, emit into ``deck``)
_ROUTES: "dict[str, tuple[dict[str, Any], Callable[[apeSees, Path], Any]]]" = {
    "tcl": ({}, lambda o, d: o.tcl(str(d), analyze_steps=1)),
    "tcl-stream": ({}, lambda o, d: o.tcl(str(d), stream=True, analyze_steps=1)),
    "tcl-staged": ({"staged": True}, lambda o, d: o.tcl(str(d))),
    "tcl-partitioned": ({"parts": 2},
                        lambda o, d: o.tcl(str(d), analyze_steps=1)),
    "tcl-partitioned-flat": ({"parts": 2}, lambda o, d: o.tcl(
        str(d), flat=True, analyze_steps=1)),
    "tcl-per-rank": ({"parts": 2}, lambda o, d: o.tcl(
        str(d), per_rank=True, analyze_steps=1)),
    "tcl-per-rank-stream": ({"parts": 2}, lambda o, d: o.tcl(
        str(d), per_rank=True, stream=True, analyze_steps=1)),
    "tcl-staged-partitioned": ({"parts": 2, "staged": True},
                               lambda o, d: o.tcl(str(d))),
    "tcl-partitioned-stream": ({"parts": 2}, lambda o, d: o.tcl(
        str(d), stream=True, analyze_steps=1)),
    "tcl-staged-partitioned-stream": ({"parts": 2, "staged": True},
                                      lambda o, d: o.tcl(str(d), stream=True)),
    "modal-feast": ({}, lambda o, d: o.modal_deck(str(d), band=(0.0, 10.0))),
    "modal-arpack": ({"parts": 2}, lambda o, d: o.modal_deck(
        str(d), solver="arpack", num_modes=1)),
    "py": ({}, lambda o, d: o.py(str(d), analyze_steps=1)),
    "py-staged": ({"staged": True}, lambda o, d: o.py(str(d))),
    "py-partitioned": ({"parts": 2}, lambda o, d: o.py(
        str(d), analyze_steps=1)),
    "py-staged-partitioned": ({"parts": 2, "staged": True},
                              lambda o, d: o.py(str(d))),
}


def _route(name: str, case: "str | None", mode: "str | None", out: Path) -> Path:
    options, emit = _ROUTES[name]
    deck = out / ("m.py" if name.startswith("py") else "m.tcl")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        emit(_model(case, mode, **options), deck)
    return deck


@pytest.fixture(autouse=True)
def _artifacts_elsewhere(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """The automatic ``model.h5`` goes to its own folder, so ``tmp_path``
    holds the deck's files and nothing else."""
    monkeypatch.setenv(
        "APEGMSH_ARTIFACT_DIR", str(tmp_path_factory.mktemp("artifacts")))


@pytest.mark.parametrize("case", _CASES)
@pytest.mark.parametrize("route", _ROUTES)
def test_a_stock_pin_refuses_and_leaves_no_file(
    tmp_path: Path, route: str, case: str,
) -> None:
    with pytest.raises(BridgeError) as err:
        _route(route, case, "stock", tmp_path)
    assert str(err.value).startswith(_GUARDS[case].message)
    assert "OpenSeesTarget(mode='stock')" in str(err.value)
    assert list(tmp_path.rglob("*")) == []


@pytest.mark.parametrize("case", _CASES)
@pytest.mark.parametrize("verb", ["tcl", "py"])
def test_a_stock_pin_refuses_before_a_run(
    tmp_path: Path, verb: str, case: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from apeGmsh.opensees import apesees

    monkeypatch.setattr(apesees, "stream_run", lambda *a, **k: pytest.fail(
        "the refused deck ran"))
    with pytest.raises(BridgeError):
        getattr(_model(case, "stock"), verb)(
            str(tmp_path / "deck"), run=True, analyze_steps=1)
    assert list(tmp_path.rglob("*")) == []


# ---------------------------------------------------------------------------
# The written decks, run on a stand-in for stock and for the fork
# ---------------------------------------------------------------------------


#: Sources argv[1] once per rank in argv[3:] (``-``: no ``getPID``), where
#: every OpenSees command answers 0 and ``ladrunoBuild`` answers argv[2]
#: (``-``: no such command). Prints one ``[error, calls, printed]`` a rank.
_TCL_RUNNER = """
import json, sys, tkinter
script, build, *ranks = sys.argv[1:]
out = []
for rank in ranks:
    tcl = tkinter.Tcl()
    tcl.eval("set calls {}; set printed {}")
    tcl.eval("proc unknown {cmd args} "
             "{global calls; lappend calls $cmd; return 0}")
    tcl.eval("rename puts _puts; proc puts {args} "
             "{global printed; lappend printed [lindex $args end]}")
    if build != "-":
        tcl.eval("proc ladrunoBuild {} { return {%s} }" % build)
    if rank != "-":
        tcl.eval("proc getPID {} { return %s }" % rank)
    error = None
    try:
        tcl.eval("source {%s}" % script)
    except tkinter.TclError as e:
        error = str(e)
    out.append([error, *(list(tcl.splitlist(tcl.eval("set " + name)))
                         for name in ("calls", "printed"))])
print(json.dumps(out))
"""


def _run_tcl(
    script: Path, build: "str | None", ranks: "tuple[int, ...]" = (),
) -> "list[tuple[str | None, list[str], list[str]]]":
    """Source ``script`` in a plain Tcl interpreter, once per rank:
    ``(error, commands called, lines printed)`` each. In its own process:
    Tcl now and then fails to read a file inside a long pytest process."""
    pytest.importorskip("tkinter")
    done = subprocess.run(
        [sys.executable, "-S", "-c", _TCL_RUNNER, script.as_posix(), build or "-",
         *([str(r) for r in ranks] or ["-"])],
        cwd=script.parent, capture_output=True, text=True, encoding="utf-8",
        check=False)
    assert done.returncode == 0, done.stderr
    return [tuple(run) for run in json.loads(done.stdout)]


def _run_py(
    script: Path, build: "str | None", monkeypatch: pytest.MonkeyPatch,
) -> "tuple[object, list[str]]":
    """Execute ``script`` over a fake ``openseespy``:
    ``(SystemExit code, commands called)``."""
    calls: list[str] = []

    class _Ops(types.ModuleType):
        def __getattr__(self, name: str) -> Any:
            if name.startswith(("_", "ladruno")) or name == "getPID":
                raise AttributeError(name)
            return lambda *a: calls.append(name) or 0

    ops = _Ops("openseespy.opensees")
    if build is not None:
        ops.ladrunoBuild = lambda: build  # type: ignore[attr-defined]
    package = types.ModuleType("openseespy")
    package.opensees = ops  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "openseespy", package)
    monkeypatch.setitem(sys.modules, "openseespy.opensees", ops)
    monkeypatch.chdir(script.parent)  # a modal deck writes beside itself
    code: object = None
    try:
        exec(compile(script.read_text(encoding="utf-8"), str(script), "exec"),
             {"__name__": "__main__", "__file__": str(script)})
    except SystemExit as e:
        code = e.code
    return code, calls


#: A streamed deck has its start on disk already when it meets an integrator,
#: so it checks just before that line: commands run first, but no analysis. A
#: tet10 is known before the stream opens, so its check is at the start.
_STREAMED = {name for name in _ROUTES if name.endswith("-stream")}
_SOLVES = {"analyze", "eigen"}


@pytest.mark.parametrize("mode", [None, "fork"])
@pytest.mark.parametrize("case", _CASES)
@pytest.mark.parametrize("route", _ROUTES)
def test_any_other_deck_stops_itself_on_stock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str, case: str,
    mode: "str | None",
) -> None:
    deck = _route(route, case, mode, tmp_path)
    message = _GUARDS[case].message
    if deck.suffix == ".py":
        assert _run_py(deck, None, monkeypatch) == (message, [])
        return
    ranks = tuple(range(_ROUTES[route][0].get("parts", 1)))
    for error, calls, _ in _run_tcl(deck, None, ranks):
        assert error == message
        if route in _STREAMED and case == "integrator":
            assert not _SOLVES & set(calls)
        else:
            assert calls == []


@lru_cache(maxsize=None)
def _fem_tet10_on_rank_1() -> Any:
    """A tet10 cube on rank 1 and a bar of 2-node lines on rank 0."""
    import gmsh

    with apeGmsh(model_name="cube_and_bar", verbose=False) as g:
        geo = g.model.geometry
        geo.add_box(0.0, 0.0, 0.0, 1.0, 1.0, 1.0, label="v")
        g.physical.add_volume("v", name="Body")
        geo.add_line(geo.add_point(5.0, 0.0, 0.0),
                     geo.add_point(5.0, 0.0, 1.0), label="bar")
        g.physical.add_curve("bar", name="Bar")
        g.mesh.sizing.set_global_size(1.0)
        g.mesh.generation.generate(dim=3)
        g.mesh.generation.set_order(2, bubble=False)
        g.mesh.editing.split_higher_order_lines("Bar", policy="split")
        # The bar is the one curve away from the cube.
        parts = {int(tag): 1 + (gmsh.model.getBoundingBox(dim, ent)[0] < 4.0)
                 for dim, ent in gmsh.model.getEntities()
                 for tags in gmsh.model.mesh.getElements(dim, ent)[1]
                 for tag in tags}
        g.mesh.partitioning.partition_explicit(
            2, list(parts), list(parts.values()))
        return g.mesh.queries.get_fem_data(dim=None)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("per_rank", [False, True])
def test_a_rank_without_a_tet10_stops_too(
    tmp_path: Path, per_rank: bool, stream: bool,
) -> None:
    """If only the ranks that own a tet10 stopped, the others would go on and
    wait for them in MPI: the run would hang."""
    ops = apeSees(_fem_tet10_on_rank_1())
    ops.model(ndm=3, ndf=3)
    ops.element.TenNodeTetrahedron(
        pg="Body", material=ops.nDMaterial.ElasticIsotropic(E=1.0, nu=0.0))
    ops.element.Truss(
        pg="Bar", A=1.0, material=ops.uniaxialMaterial.ElasticMaterial(E=1.0))
    deck = tmp_path / "m.tcl"
    ops.tcl(str(deck), per_rank=per_rank, stream=stream)

    on_fork = _run_tcl(deck, _SHA, (0, 1))
    assert [error for error, _, _ in on_fork] == [None, None]
    # The bar's two to four trusses are the whole of rank 0.
    n_elements = [calls.count("element") for _, calls, _ in on_fork]
    assert 0 < n_elements[0] < 5 < n_elements[1]
    for error, calls, _ in _run_tcl(deck, None, (0, 1)):
        assert error == TET10_FORK_GUARD.message
        assert calls == []


@pytest.mark.parametrize("case", _CASES)
@pytest.mark.parametrize("route", ["tcl", "py"])
def test_mode_auto_writes_the_deck_of_no_target(
    tmp_path: Path, route: str, case: str,
) -> None:
    texts = []
    for mode in (None, "auto"):
        out = tmp_path / str(mode)
        out.mkdir()
        texts.append(_route(route, case, mode, out).read_text(encoding="utf-8"))
    assert texts[0] == texts[1]


@pytest.mark.parametrize("case", _CASES)
@pytest.mark.parametrize("route", _ROUTES)
def test_the_deck_runs_to_its_end_on_the_fork(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str, case: str,
) -> None:
    deck = _route(route, case, None, tmp_path)
    if deck.suffix == ".py":
        code, calls = _run_py(deck, _SHA, monkeypatch)
        assert code is None
    else:
        ((error, calls, _),) = _run_tcl(deck, _SHA, (0,))
        assert error is None
    assert "element" in calls and "integrator" in calls


@pytest.mark.parametrize("case", _CASES)
def test_the_run_driver_reports_no_completion_on_stock(
    tmp_path: Path, case: str,
) -> None:
    """``ops.tcl(run=True)``: ``OpenSees.exe`` exits 0 after a Tcl error, so
    the run is judged by the driver's last line, which stock never reaches."""
    driver = Path(write_tcl_driver(str(_route("tcl", case, None, tmp_path))))
    ((error, _, printed),) = _run_tcl(driver, None)
    assert error is not None and _GUARDS[case].message in error
    assert not any(RUN_COMPLETE_MARKER in line for line in printed)
    ((error, _, printed),) = _run_tcl(driver, _SHA)
    assert error is None
    assert any(RUN_COMPLETE_MARKER in line for line in printed)


@pytest.mark.parametrize("mode", [None, "stock", "fork"])
@pytest.mark.parametrize("route", _ROUTES)
def test_a_deck_without_such_a_type_has_no_check(
    tmp_path: Path, route: str, mode: "str | None",
) -> None:
    deck = _route(route, None, mode, tmp_path)
    for file in [deck, *tmp_path.rglob("*.tcl")]:
        assert not [ln for ln in file.read_text(encoding="utf-8").splitlines()
                    if "ladrunoBuild" in ln and "_apesees_sha" not in ln]


# ---------------------------------------------------------------------------
# The replay of an archive
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", [None, "fork"])
@pytest.mark.parametrize("case", _CASES)
def test_the_replay_writes_the_same_deck(
    tmp_path: Path, case: str, mode: "str | None",
) -> None:
    ops = _model(case, mode)
    ops.tcl(str(tmp_path / "m.tcl"), flat=True)
    ops.py(str(tmp_path / "m.py"))
    ops.h5(str(tmp_path / "m.h5"))
    replay = OpenSeesModel.from_h5(str(tmp_path / "m.h5"))
    for kind in ("tcl", "py"):
        text = replay.build(kind, flat=True) if kind == "tcl" else replay.build(kind)
        assert text == (tmp_path / f"m.{kind}").read_text(encoding="utf-8")
        for line in fork_guard_lines(_GUARDS[case], kind):  # type: ignore[arg-type]
            assert line in text.splitlines()


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("kind", ["tcl", "py"])
@pytest.mark.parametrize("case", _CASES)
def test_the_replay_of_a_stock_pinned_archive_refuses(
    tmp_path: Path, case: str, kind: str, staged: bool,
) -> None:
    """The archive itself is written (it does not solve) and keeps the pin."""
    archive = tmp_path / "m.h5"
    _model(case, "stock", staged=staged).h5(str(archive))
    replay = OpenSeesModel.from_h5(str(archive))
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(BridgeError) as err:
        replay.build(kind, out=str(out / "deck"))
    assert str(err.value).startswith(_GUARDS[case].message)
    assert list(out.iterdir()) == []


# ---------------------------------------------------------------------------
# Every fork-only integrator
# ---------------------------------------------------------------------------

_INTEGRATORS = [r for r, t in _CHAIN_TOKENS["integrator"].items() if t == _FORK]


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("row", _INTEGRATORS)
def test_every_fork_only_integrator_is_covered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, row: str, staged: bool,
) -> None:
    solve = {} if staged else {
        "analyze_steps": 1, "analyze_dt": 0.01 if row in _TRANSIENT else None}
    ops = _chain_frame("integrator", row, staged=staged)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ops.tcl(str(tmp_path / "m.tcl"), **solve)
        ops.py(str(tmp_path / "m.py"), **solve)
    ((error, calls, _),) = _run_tcl(tmp_path / "m.tcl", None)
    code, py_calls = _run_py(tmp_path / "m.py", None, monkeypatch)
    assert error == code and calls == py_calls == []
    assert str(error).startswith(f"integrator {row.split('[')[0]}")

    ops._opensees = OpenSeesTarget(mode="stock")
    for verb in ("tcl", "py"):
        with pytest.raises(BridgeError), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            getattr(ops, verb)(str(tmp_path / "refused"), **solve)
    assert not (tmp_path / "refused").exists()


@pytest.mark.parametrize("emitter", [TclEmitter, PyEmitter])
@pytest.mark.parametrize("token", sorted(FORK_CHAIN["integrator"]))
def test_the_emitters_read_the_fork_chain_in_any_case(
    emitter: Any, token: str,
) -> None:
    dialect = "tcl" if emitter is TclEmitter else "py"
    em = emitter()
    em.integrator(token, 1.0)
    em.integrator(token, 2.0)
    guard = fork_guard_lines(integrator_fork_guard(token), dialect)
    lines = em.lines()
    at = lines.index(guard[0])
    assert lines[at:at + len(guard)] == guard
    assert sum(integrator_fork_guard(token).message in ln for ln in lines) == 1
    with pytest.raises(BridgeError):
        emitter(backend=deck_backend(OpenSeesTarget(mode="stock"))).integrator(
            token, 1.0)


# ---------------------------------------------------------------------------
# One text, and the check itself
# ---------------------------------------------------------------------------


class _Stock:
    """Stock-shaped stand-in for the live route: no ``ladrunoBuild``."""

    def element(self, *args: object) -> None:
        pytest.fail("the refused element reached the engine")

    integrator = element


@pytest.mark.parametrize("case", _CASES)
def test_the_live_route_raises_the_text_the_deck_stops_with(case: str) -> None:
    le = live.LiveOpsEmitter.__new__(live.LiveOpsEmitter)
    le._ops = _Stock()  # type: ignore[assignment]
    le._in_partition = False
    le._fork_verified_types = set()
    with pytest.raises(RuntimeError) as err:
        if case == "tet10":
            le.element("TenNodeTetrahedron", 1, *range(1, 11), 1)
        else:
            le.integrator("LadrunoLoadControl", 1.0)
    assert str(err.value) == _GUARDS[case].message


def test_the_texts_name_the_type_the_failure_and_the_way_out() -> None:
    for word in ("TenNodeTetrahedron", "6x too small", "FourNodeTetrahedron",
                 "stdBrick", "Ladruno fork"):
        assert word in _GUARDS["tet10"].message, word
    # openseespy goes on after an unknown integrator; OpenSees.exe stops.
    for word in ("LadrunoLoadControl", "Stock openseespy accepts",
                 "default integrator", "exits 0",
                 "Stock OpenSees.exe stops at the integrator line",
                 "Run it on the fork"):
        assert word in _GUARDS["integrator"].message, word


def _boom() -> str:
    raise RuntimeError("boom")


#: ``ladrunoBuild`` answers, and whether the build is the fork: the
#: resolver's rule (``_target.backend_info_of``).
_ANSWERS: "list[tuple[str, bool]]" = [
    (_SHA, True), (f" {_SHA}\n", True), (_SHA.upper(), True),
    ("", False), ("unknown", False), (_SHA[:9], False), (_SHA + "0", False),
    ("g" * 40, False),
]


def test_the_check_agrees_with_the_resolver_on_every_answer() -> None:
    from apeGmsh.opensees._target import backend_info_of

    tkinter = pytest.importorskip("tkinter")
    guard = TET10_FORK_GUARD
    tcl_text = "\n".join(fork_guard_lines(guard, "tcl"))
    py_code = compile("\n".join(fork_guard_lines(guard, "py")), "<g>", "exec")
    for answer, fork in _ANSWERS:
        engine = types.SimpleNamespace(ladrunoBuild=lambda a=answer: a)
        assert (backend_info_of(engine).kind == "fork") is fork, answer
        tcl = tkinter.Tcl()
        tcl.eval(f"proc ladrunoBuild {{}} {{ return {{{answer}}} }}")
        if fork:
            tcl.eval(tcl_text)
            exec(py_code, {"ops": engine})
            continue
        with pytest.raises(tkinter.TclError) as err:
            tcl.eval(tcl_text)
        assert str(err.value) == guard.message, answer
        with pytest.raises(SystemExit) as stop:
            exec(py_code, {"ops": engine})
        assert stop.value.code == guard.message, answer
    # No command, and a command that fails.
    tcl = tkinter.Tcl()
    for setup in ("", "proc ladrunoBuild {} { error boom }"):
        tcl.eval(setup)
        with pytest.raises(tkinter.TclError):
            tcl.eval(tcl_text)
    for engine in (types.SimpleNamespace(),
                   types.SimpleNamespace(ladrunoBuild=_boom)):
        with pytest.raises(SystemExit):
            exec(py_code, {"ops": engine})


def test_a_message_tcl_would_substitute_raises() -> None:
    for dialect in ("tcl", "py"):
        with pytest.raises(BridgeError, match="Tcl syntax"):
            fork_guard_lines(ForkOnlyType("m [x]"), dialect)  # type: ignore[arg-type]
