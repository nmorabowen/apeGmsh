"""The live route refuses a non-finite float before openseespy sees it (#1356).

#1356 gave the Tcl and py deck emitters a non-finite guard: a ``nan`` or
``inf`` argument raises ``BridgeError`` naming the command and the
argument, instead of a deck that dies at run time. The live emitter had
none, and openseespy does not check either: it hands the value to the
engine. On 2026-12-17 a Fiber ``model.h5`` replay passed the writer's NaN
padding to ``patch circ`` (#3442), and the Ladruno build ended the Python
process with exit 127 and no exception; it took the shared pytest
process with it. The guard now sits in ``_CoercingOps``, the one seam
every ``self._ops.X(...)`` call of the live emitter passes through.

Two oracles. The unit half drives the proxy and the emitter against a
recording fake module and checks that the refusal lands with no call
recorded. It never runs a NaN through the real backend, because a
regression there would end the shared pytest process (AGENTS.md). The
``live`` half issues the call that killed the process, on the bound
backend, in a child interpreter, and checks the child raises
``BridgeError`` and exits normally.
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import apeGmsh
from apeGmsh.opensees._internal.build.errors import BridgeError
from apeGmsh.opensees.emitter import live
from apeGmsh.opensees.emitter.base import StrategySpec
from apeGmsh.opensees.emitter.live import LiveOpsEmitter, _CoercingOps
from apeGmsh.opensees.emitter.py import PyEmitter
from apeGmsh.opensees.emitter.tcl import TclEmitter


NAN = math.nan
INF = math.inf

#: The call that ended the process on 2026-12-17: a circ patch carrying
#: the ``coords float[8]`` NaN padding past its six coordinates.
_CIRC_WITH_PAD: tuple[Any, ...] = (
    "circ", 1, 8, 1, 0.0, 0.0, 0.0, 0.01, 0.0, 360.0, NAN, NAN,
)


def _recording_module(*names: str) -> types.ModuleType:
    """A ``ModuleType`` whose ``names`` record ``(name, args)`` into
    ``mod.calls`` and return ``0``."""
    mod = types.ModuleType("openseespy.opensees")
    mod.calls = []  # type: ignore[attr-defined]

    def _make(name: str) -> Any:
        def _fn(*args: Any) -> int:
            mod.calls.append((name, args))  # type: ignore[attr-defined]
            return 0
        return _fn

    for name in names:
        setattr(mod, name, _make(name))
    return mod


_VERBS = (
    "wipe", "model", "node", "uniaxialMaterial", "section", "patch", "layer",
    "parameter", "addToParameter", "updateParameter", "remove",
    "algorithm", "analyze",
)


@pytest.fixture
def mod(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """A recording fake bound as the live backend for the test."""
    m = _recording_module(*_VERBS)
    monkeypatch.setattr(live, "_get_ops", lambda: m)
    return m


def _verbs_called(m: types.ModuleType) -> list[str]:
    return [name for name, _ in m.calls]  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# The proxy
# ---------------------------------------------------------------------------

#: (bad value, its ``repr`` once the proxy has coerced it).
_BAD: list[tuple[Any, str]] = [
    (NAN, "nan"),
    (INF, "inf"),
    (-INF, "-inf"),
    (np.float64(NAN), "nan"),            # subclasses float
    (np.float32(INF), "inf"),            # coerced, then checked
    (np.array(NAN), "nan"),              # 0-d array, coerced
    ([0.0, NAN], "[0.0, nan]"),          # openseespy reads list items
    # A container is not coerced, so it shows as its own repr.
    ((1.0, np.float32(-INF)), repr((1.0, np.float32(-INF)))),
    ([[1.0], [INF]], "[[1.0], [inf]]"),
]


@pytest.mark.parametrize(("bad", "shown"), _BAD)
def test_proxy_refuses_a_non_finite_argument_before_the_call(
    bad: Any, shown: str,
) -> None:
    m = _recording_module("patch")
    with pytest.raises(BridgeError) as info:
        _CoercingOps(m).patch("circ", 1, 8, 1, 0.0, bad)
    assert str(info.value).startswith(
        f"ops.patch('circ', ...): argument 5 is {shown};")
    assert str(info.value).endswith("Fix the value at its source (#1356).")
    assert m.calls == []  # type: ignore[attr-defined]


def test_proxy_names_the_first_offender() -> None:
    m = _recording_module("node")
    with pytest.raises(BridgeError,
                       match=r"^ops\.node\(\.\.\.\): argument 2 is nan;"):
        _CoercingOps(m).node(1, 0.0, NAN, INF)
    assert m.calls == []  # type: ignore[attr-defined]


def test_proxy_names_the_first_offender_after_a_numpy_coercion() -> None:
    """A numpy argument sends the call down the coercing path; the
    position still counts the call's own arguments."""
    m = _recording_module("node")
    with pytest.raises(BridgeError, match=r"argument 3 is inf;"):
        _CoercingOps(m).node(np.int64(1), np.float32(0.5), 1.0, INF)
    assert m.calls == []  # type: ignore[attr-defined]


def test_proxy_forwards_finite_extremes_unchanged() -> None:
    """Large, tiny and signed-zero floats are finite: the fast path
    forwards the same tuple."""
    seen: list[tuple[Any, ...]] = []
    m = types.ModuleType("openseespy.opensees")
    m.node = lambda *args: seen.append(args)  # type: ignore[attr-defined]
    args = (1, 1.7976931348623157e308, -0.0, 5e-324, "-mass", True, -1e308)
    assert live._coerce_args(args) is args
    _CoercingOps(m).node(*args)
    assert seen == [args]


# ---------------------------------------------------------------------------
# The emitter, and its agreement with the decks
# ---------------------------------------------------------------------------

def test_emitter_refuses_the_padded_circ_patch(mod: types.ModuleType) -> None:
    e = LiveOpsEmitter(wipe=False)
    e.model(ndm=2, ndf=3)
    e.uniaxialMaterial("Elastic", 1, 200.0)
    e.section_open("Fiber", 1, "-GJ", 1.0)
    with pytest.raises(BridgeError, match=r"argument 10 is nan"):
        e.patch(*_CIRC_WITH_PAD)
    assert _verbs_called(mod) == ["model", "uniaxialMaterial", "section"]


def test_emitter_refuses_a_non_finite_node_coordinate(
    mod: types.ModuleType,
) -> None:
    e = LiveOpsEmitter(wipe=False)
    e.model(ndm=3, ndf=3)
    with pytest.raises(BridgeError, match=r"^ops\.node\(\.\.\.\): argument 3 is inf;"):
        e.node(1, 0.0, 0.0, INF)
    assert "node" not in _verbs_called(mod)


def _refusal(emit: Any) -> str:
    with pytest.raises(BridgeError) as info:
        emit()
    return str(info.value)


def test_live_refusal_names_what_the_py_deck_names(
    mod: types.ModuleType,
) -> None:
    """The call and the argument read the same as the py deck's refusal;
    the Tcl deck names the same position in its own idiom."""
    got = _refusal(lambda: LiveOpsEmitter(wipe=False).patch(*_CIRC_WITH_PAD))
    py = _refusal(lambda: PyEmitter().patch(*_CIRC_WITH_PAD))
    tcl = _refusal(lambda: TclEmitter().patch(*_CIRC_WITH_PAD))
    assert got.split(";")[0] == py.split(";")[0] == (
        "ops.patch('circ', ...): argument 10 is nan")
    assert tcl.split(";")[0] == "patch circ: argument 10 is nan"
    for msg in (got, py, tcl):
        assert "non-finite float (nan/inf)" in msg
        assert msg.endswith("Fix the value at its source (#1356).")


@pytest.mark.parametrize(
    ("targets", "n_steps", "why"),
    [
        (((7, NAN),), 10.0, "target of parameter 7 is nan"),
        (((7, 1.0),), INF, "n_steps_to_full is inf"),
    ],
)
def test_ramp_refused_at_registration(
    mod: types.ModuleType,
    targets: tuple[tuple[int, float], ...], n_steps: float, why: str,
) -> None:
    """As the decks refuse it before any hook line: here before any
    ``parameter`` reaches the domain, not at the first ``analyze`` step
    (and an ``inf`` divisor would never ramp at all)."""
    e = LiveOpsEmitter(wipe=False)
    got = _refusal(lambda: e.step_hook_ramp(
        "r", targets=targets, n_steps_to_full=n_steps))
    py = _refusal(lambda: PyEmitter().step_hook_ramp(
        "r", targets=targets, n_steps_to_full=n_steps))
    assert got.split(";")[0] == py.split(";")[0] == f"step hook ramp 'r': {why}"
    assert mod.calls == []  # type: ignore[attr-defined]
    assert not e._step_hooks_registered


def test_ladder_rung_refused_before_the_loop(mod: types.ModuleType) -> None:
    """Rung 2 would run only once an increment escalated past rung 1.
    The decks refuse it before the loop, and so does live: no
    ``analyze`` or ``algorithm`` call reaches the domain."""
    strategy = StrategySpec(name="s", rungs=(
        ("Newton",), ("ModifiedNewton", "-initial"),
        ("KrylovNewton", "-maxDim", 3, "-tol", NAN),
    ))
    e = LiveOpsEmitter(wipe=False)
    got = _refusal(lambda: e.analyze(steps=4, strategy=strategy))
    py = _refusal(lambda: PyEmitter().analyze(steps=4, strategy=strategy))
    assert got.split(";")[0] == py.split(";")[0] == (
        "analyze strategy 's' rung 2: argument 4 is nan")
    assert mod.calls == []  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Live: the call that ended the process, in a child interpreter
# ---------------------------------------------------------------------------

_CHILD = r"""
import math
import sys

from apeGmsh.opensees._internal.build.errors import BridgeError
from apeGmsh.opensees.emitter.live import LiveOpsEmitter

e = LiveOpsEmitter(wipe=True)
e.model(ndm=2, ndf=3)
e.uniaxialMaterial("Elastic", 1, 200.0)
e.section_open("Fiber", 1, "-GJ", 1.0)
nan = math.nan
try:
    e.patch("circ", 1, 8, 1, 0.0, 0.0, 0.0, 0.01, 0.0, 360.0, nan, nan)
except BridgeError as exc:
    print("REFUSED", exc, flush=True)
else:
    print("REACHED-OPENSEESPY", flush=True)
e.ops.wipe()
print("CHILD-DONE", flush=True)
"""


@pytest.mark.live
def test_the_padded_circ_patch_is_refused_on_the_bound_backend() -> None:
    """Without the guard the Ladruno build exits 127 with no output past
    the call (observed 2026-12-17); a backend that survives the call
    prints ``REACHED-OPENSEESPY``. Either way this fails. The child
    imports the apeGmsh this test imported (the worktree's ``src``)."""
    src = str(Path(apeGmsh.__file__).resolve().parents[1])
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (src, env.get("PYTHONPATH")) if p)
    out = subprocess.run(
        [sys.executable, "-c", _CHILD], env=env,
        capture_output=True, text=True, check=False, timeout=300,
    )
    tail = (out.stdout[-1500:], out.stderr[-2000:])
    assert out.returncode == 0, (out.returncode, *tail)
    assert "REFUSED ops.patch('circ', ...): argument 10 is nan;" in out.stdout, tail
    assert "CHILD-DONE" in out.stdout, tail
