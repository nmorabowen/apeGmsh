"""The five fork-fix guards accept a build by capability or by sha.

``ASDSHELL_PDELTA_GUARD``, ``FEAST_MODAL_PROPERTIES_GUARD`` (live only),
``MEMBRANE_WP208_GUARD``, ``BEAM3D_PARTIAL_LOAD_GUARD`` and
``FORCE_BEAM_PARTIAL_LOAD_GUARD`` pass a fork build whose ``ladrunoSchema``
v1 lists the guard's capability, or whose ``ladrunoBuild`` sha is in the
guard's table. Everything else is refused, on the live route and in the Tcl
and py decks alike. No fork build lists the five names yet, so the engines
here are stubs.
"""
from __future__ import annotations

import types
from typing import Any, Callable, NamedTuple, cast

import numpy as np
import pytest

from apeGmsh.opensees._internal.build.errors import BridgeError
from apeGmsh.opensees._internal.build.stage_emit import (
    ASDSHELL_PDELTA_GUARD,
    BEAM3D_PARTIAL_LOAD_GUARD,
    FEAST_MODAL_PROPERTIES_GUARD,
    FORCE_BEAM_PARTIAL_LOAD_GUARD,
    MEMBRANE_WP208_GUARD,
    ForkBuildAllowlist,
    fork_build_passes,
    fork_guard_lines,
)
from apeGmsh.opensees._target import backend_info_of
from apeGmsh.opensees.analysis.eigen import EigenResult
from apeGmsh.opensees.emitter import live
from apeGmsh.opensees.emitter.live import LiveOpsEmitter
from tests.opensees.integration.test_deck_md_static_guard import schema_json

#: A sha in all the tables, whose real schema lists none of the names.
_LISTED = "3eb195bbccb8b78a8982267179a8a0b2b7e03977"
_UNLISTED = "c" * 40

GUARDS: dict[str, ForkBuildAllowlist] = {
    "asdShellPDelta": ASDSHELL_PDELTA_GUARD,
    "membraneDiaphragmOptions": MEMBRANE_WP208_GUARD,
    "beam3dPartialLoad": BEAM3D_PARTIAL_LOAD_GUARD,
    "forceBeamPartialLoad": FORCE_BEAM_PARTIAL_LOAD_GUARD,
}
_FEAST = "feastModalProperties"
#: Every new name. ``GUARDS`` holds the ones a deck checks too; the FEAST
#: check is live only (:func:`test_feast_modal_properties`).
_NAMES = (*GUARDS, _FEAST)


class _Case(NamedTuple):
    build: "str | None"
    #: The ``ladrunoSchema`` answer; ``None``: no such command.
    schema: "str | None"
    ok: bool
    raises: bool = False


def _cases(cap: str) -> dict[str, _Case]:
    def v1(*caps: str, build: str = _UNLISTED, version: int = 1) -> str:
        return schema_json(version=version, caps=caps, build=build)

    others = tuple(name for name in _NAMES if name != cap)
    v0 = schema_json(version=0, caps=None, build=_UNLISTED)
    return {
        "capability": _Case(_UNLISTED, v1(cap), True),
        "capability among others": _Case(
            _UNLISTED, v1("aaa", cap, "zzz"), True),
        "capability absent": _Case(
            _UNLISTED, v1("mdStageFlagPreserved"), False),
        "only the other four": _Case(_UNLISTED, v1(*others), False),
        "empty list": _Case(_UNLISTED, v1(), False),
        "a longer name": _Case(_UNLISTED, v1(cap + "X"), False),
        "v0": _Case(_UNLISTED, v0, False),
        "v2 lists it": _Case(_UNLISTED, v1(cap, version=2), False),
        "no schema": _Case(_UNLISTED, None, False),
        "schema raises": _Case(_UNLISTED, None, False, raises=True),
        "schema not JSON": _Case(_UNLISTED, "not json", False),
        "listed sha, no schema": _Case(_LISTED, None, True),
        "listed sha, v0": _Case(
            _LISTED, schema_json(version=0, caps=None), True),
        "listed sha without the capability": _Case(
            _LISTED, v1("mdStageFlagPreserved", build=_LISTED), True),
    }


_PARAMS = [
    pytest.param(cap, case, id=f"{cap}-{name}")
    for cap in GUARDS for name, case in _cases(cap).items()]


class _Engine:
    """A stub OpenSees module: records ``element`` and ``eleLoad``."""

    def __init__(self, case: _Case, version: str = "3.8.0") -> None:
        self.calls: list[tuple[Any, ...]] = []
        self.version = lambda: version
        if case.build is not None:
            self.ladrunoBuild = lambda: case.build
        if case.raises:
            def boom() -> str:
                raise RuntimeError("boom")
            self.ladrunoSchema: Callable[[], Any] = boom
        elif case.schema is not None:
            self.ladrunoSchema = lambda: case.schema

    def element(self, *args: Any) -> None:
        self.calls.append(("element", *args))

    def eleLoad(self, *args: Any) -> None:  # noqa: N802
        self.calls.append(("eleLoad", *args))


_STOCK = _Case(None, None, False)


def _live(engine: _Engine) -> LiveOpsEmitter:
    le = LiveOpsEmitter.__new__(LiveOpsEmitter)
    le._ops = engine  # type: ignore[assignment]
    le._in_partition = False
    le._fork_verified_types = set()
    le._model_ndm = 3
    le._element_fork_gated = (  # type: ignore[method-assign]
        lambda ele_type, tag, args, key: engine.element(ele_type, tag, *args))
    return le


_LOAD = ("-ele", 7, "-type", "-beamUniform", -10.0, -4.0, 1.0, 0.25, 0.75)


def _guarded_call(cap: str, le: LiveOpsEmitter) -> tuple[Any, ...]:
    """Make the live call the guard holds; return the engine call it is."""
    if cap == "asdShellPDelta":
        args: tuple[Any, ...] = ("ASDShellQ4", 1, 1, 2, 3, 4, 8, "-pDelta")
        le.element(*args)
        return ("element", *args)
    if cap == "membraneDiaphragmOptions":
        args = ("LadrunoMembrane", 1, "-nodes", 1, 2, 3,
                "-stiff", 1.0, 0.2, 0.1, "-f11", 0.5)
        le.element(*args)
        return ("element", *args)
    beam = ("elasticBeamColumn" if cap == "beam3dPartialLoad"
            else "forceBeamColumn")
    le.element(beam, 7, 1, 2, 1.0)
    le.eleLoad(*_LOAD)
    return ("eleLoad", *_LOAD)


def _tcl_error(guard: ForkBuildAllowlist, case: _Case,
               version: str = "3.8.0") -> "str | None":
    tkinter = pytest.importorskip("tkinter")
    tcl = tkinter.Tcl()
    tcl.eval(f"proc version {{}} {{ return {version} }}")
    if case.build is not None:
        tcl.eval(f"proc ladrunoBuild {{}} {{ return {case.build} }}")
    if case.raises:
        tcl.eval("proc ladrunoSchema {} { error boom }")
    elif case.schema is not None:
        tcl.eval(f"proc ladrunoSchema {{}} {{ return {{{case.schema}}} }}")
    try:
        tcl.eval("\n".join(fork_guard_lines(guard, "tcl")))
    except tkinter.TclError as err:
        return str(err)
    return None


def _py_error(guard: ForkBuildAllowlist, engine: object) -> "str | None":
    try:
        exec("\n".join(fork_guard_lines(guard, "py")), {"ops": engine})
    except SystemExit as err:
        return str(err.code)
    return None


def test_each_guard_names_its_capability() -> None:
    guards = {**GUARDS, _FEAST: FEAST_MODAL_PROPERTIES_GUARD}
    for cap, guard in guards.items():
        assert guard.capability == cap
        assert cap in guard.message
        assert _LISTED in guard.builds and _UNLISTED not in guard.builds
    # One sha table serves both c83 features.
    assert FEAST_MODAL_PROPERTIES_GUARD.builds == ASDSHELL_PDELTA_GUARD.builds
    assert FEAST_MODAL_PROPERTIES_GUARD.stock_runs is False


@pytest.mark.parametrize("cap, case", _PARAMS)
def test_the_live_route(cap: str, case: _Case) -> None:
    engine = _Engine(case)
    if case.ok:
        assert _guarded_call(cap, _live(engine)) == engine.calls[-1]
        return
    with pytest.raises(RuntimeError) as err:
        _guarded_call(cap, _live(engine))
    assert str(err.value) == GUARDS[cap].message
    # Refused before the guarded call reaches the engine.
    assert not any("-pDelta" in c or "-f11" in c or c[0] == "eleLoad"
                   for c in engine.calls)


@pytest.mark.parametrize("cap, case", _PARAMS)
def test_the_tcl_deck(cap: str, case: _Case) -> None:
    guard = GUARDS[cap]
    assert _tcl_error(guard, case) == (None if case.ok else guard.message)


@pytest.mark.parametrize("cap, case", _PARAMS)
def test_the_py_deck(cap: str, case: _Case) -> None:
    guard = GUARDS[cap]
    assert _py_error(guard, _Engine(case)) == (
        None if case.ok else guard.message)


@pytest.mark.parametrize("cap", list(GUARDS))
def test_stock_is_unchanged(cap: str) -> None:
    """Stock is refused by three guards; the forceBeamColumn one reads its
    version. ``engine_has_capability`` passes stock, so this pins that the
    capability route never lets stock through."""
    guard = GUARDS[cap]
    assert not fork_build_passes(guard, backend_info_of(_Engine(_STOCK)))
    for version in ("3.6.0", "3.8.0"):
        runs = cap == "forceBeamPartialLoad" and version == "3.8.0"
        want = None if runs else guard.message
        assert _tcl_error(guard, _STOCK, version) == want
        assert _py_error(guard, _Engine(_STOCK, version)) == want
        engine = _Engine(_STOCK, version)
        with pytest.raises(RuntimeError) as err:
            _guarded_call(cap, _live(engine))
        # On 3.8.0 the live stock refusal of every partial form raises.
        assert (str(err.value) == guard.message) is not runs


@pytest.mark.parametrize("cap", list(GUARDS))
def test_a_module_without_ladruno_build_is_not_a_fork(cap: str) -> None:
    """A schema alone does not make a fork: without ``ladrunoBuild`` the
    build is judged as stock on every route."""
    guard = GUARDS[cap]
    case = _Case(None, schema_json(caps=(cap,), build=_UNLISTED), False)
    assert not fork_build_passes(guard, backend_info_of(_Engine(case)))
    assert _tcl_error(guard, case, "3.6.0") == guard.message
    assert _py_error(guard, _Engine(case, "3.6.0")) == guard.message


@pytest.mark.parametrize("cap", list(GUARDS))
def test_a_schema_of_another_build_is_refused_live(cap: str) -> None:
    """The live reader takes a schema whose ``build`` is not the
    ``ladrunoBuild`` sha as unknown and refuses. The deck check reads the
    list only, as it does for every ``ForkBuildCapability``
    (``test_md_stage_flag_capability._LIVE_ONLY_REFUSES``), so live is
    never the looser of the two."""
    case = _Case(_UNLISTED, schema_json(caps=(cap,), build="0" * 40), False)
    assert not fork_build_passes(GUARDS[cap], backend_info_of(_Engine(case)))
    assert _py_error(GUARDS[cap], _Engine(case)) is None
    assert _tcl_error(GUARDS[cap], case) is None


def _only(*caps: str) -> _Case:
    """An unlisted build whose schema lists exactly ``caps``."""
    return _Case(_UNLISTED, schema_json(caps=caps, build=_UNLISTED), True)


def _feast_modal_error(
    monkeypatch: pytest.MonkeyPatch, case: _Case,
) -> "str | None":
    """What ``modal_properties`` after ``eigen_feast`` raises on the build,
    checking that a refused call never reaches the engine."""
    info = backend_info_of(_Engine(case))
    monkeypatch.setattr(live, "get_backend_info", lambda: info)
    called: list[bool] = []
    fake = types.SimpleNamespace(
        modal_properties=lambda *, unorm=False: called.append(unorm) or {})
    result = EigenResult(
        eigenvalues=np.array([4.0, 9.0]), _live=cast(Any, fake),
        _bridge=cast(Any, object()), _ndm=3, _ndf=6,
        _epoch=live.domain_epoch(), _feast=True)
    try:
        result.modal_properties()
    except RuntimeError as err:
        assert called == []
        return str(err)
    assert called == [False]
    return None


@pytest.mark.parametrize(
    "case", [pytest.param(c, id=n) for n, c in
             (*_cases(_FEAST).items(), ("stock", _STOCK))])
def test_feast_modal_properties(
    monkeypatch: pytest.MonkeyPatch, case: _Case,
) -> None:
    assert _feast_modal_error(monkeypatch, case) == (
        None if case.ok else FEAST_MODAL_PROPERTIES_GUARD.message)


def test_a_build_that_lists_only_one_c83_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The two c83 features have one sha table but two names: each name
    opens its own feature and not the other."""
    shell, feast = ASDSHELL_PDELTA_GUARD, FEAST_MODAL_PROPERTIES_GUARD

    case = _only("asdShellPDelta")
    _guarded_call("asdShellPDelta", _live(_Engine(case)))
    assert _tcl_error(shell, case) is None
    assert _py_error(shell, _Engine(case)) is None
    assert _feast_modal_error(monkeypatch, case) == feast.message

    case = _only(_FEAST)
    assert _feast_modal_error(monkeypatch, case) is None
    with pytest.raises(RuntimeError) as err:
        _guarded_call("asdShellPDelta", _live(_Engine(case)))
    assert str(err.value) == shell.message
    assert _tcl_error(shell, case) == shell.message
    assert _py_error(shell, _Engine(case)) == shell.message


def test_a_load_on_both_kinds_of_beam_needs_beam3d_partial_load_only() -> None:
    """``beam3dPartialLoad`` includes the ``forceBeamColumn`` promise, so
    it is enough for one load on both kinds; ``forceBeamPartialLoad`` is
    not."""
    load = ("-ele", 7, 8, *_LOAD[2:])
    for cap, ok in (("beam3dPartialLoad", True),
                    ("forceBeamPartialLoad", False)):
        engine = _Engine(_only(cap))
        le = _live(engine)
        le.element("forceBeamColumn", 7, 1, 2, 1.0)
        le.element("elasticBeamColumn", 8, 2, 3, 1.0)
        if ok:
            le.eleLoad(*load)
            assert engine.calls[-1] == ("eleLoad", *load)
            continue
        with pytest.raises(RuntimeError) as err:
            le.eleLoad(*load)
        assert str(err.value) == BEAM3D_PARTIAL_LOAD_GUARD.message
        assert engine.calls[-1][0] == "element"


@pytest.mark.parametrize("dialect", ["tcl", "py"])
def test_a_capability_the_deck_cannot_quote_raises(dialect: Any) -> None:
    bad = ForkBuildAllowlist(builds=(_LISTED,), message="m",
                             stock_runs=False, capability="a b")
    with pytest.raises(BridgeError, match="capability name"):
        fork_guard_lines(bad, dialect)
