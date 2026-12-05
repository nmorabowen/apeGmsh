"""``ASDConcrete3D(implex_report=...)``: ``-implexReport explicit`` and its gate.

The flag makes an IMPL-EX ASDConcrete3D report the explicit (equilibrated)
stress after commit. It is on jaabell/OpenSees ``ladruño`` from 88624901a;
the ASDConcrete3D parser skips unknown tokens, so an older build runs the
implicit report with no error. No bound module can prove it carries the
flag, so the live route refuses it and the deck emitters warn. Fork-free:
fake ``ops`` modules.
"""
from __future__ import annotations

import warnings
from typing import cast
from unittest.mock import MagicMock

import pytest

from apeGmsh.opensees import apeSees
from apeGmsh.opensees.emitter.live import LiveOpsEmitter
from apeGmsh.opensees.emitter.py import PyEmitter
from apeGmsh.opensees.emitter.recording import RecordingEmitter
from apeGmsh.opensees.emitter.tcl import TclEmitter
from apeGmsh.opensees.material.nd import (
    ASD_IMPLEX_REPORT_MIN_BUILD,
    ASDConcrete3D,
    ASDImplexReportBuildWarning,
)

_FC = dict(E=30_000.0, v=0.2, fc=30.0)


def _args(m: ASDConcrete3D) -> tuple[object, ...]:
    em = RecordingEmitter()
    m._emit(em, tag=1)
    (_, args, _), = em.calls
    return tuple(args)


class _Ops:
    def __init__(self) -> None:
        self.calls: list[tuple[object, ...]] = []

    def nDMaterial(self, *args: object) -> None:   # noqa: N802
        self.calls.append(args)


class _StampedOps(_Ops):
    def ladrunoBuild(self) -> str:                  # noqa: N802
        return "0" * 40


def _live(ops: object) -> LiveOpsEmitter:
    le = LiveOpsEmitter.__new__(LiveOpsEmitter)
    le._ops = ops  # type: ignore[assignment]
    le._in_partition = False
    return le


# -- the keyword ------------------------------------------------------------

def test_default_is_implicit_and_emits_nothing() -> None:
    m = ASDConcrete3D.from_fc(**_FC, implex=True)
    assert m.implex_report == "implicit"
    assert "-implexReport" not in _args(m)


def test_explicit_emits_the_flag_and_its_value_after_implex() -> None:
    args = _args(ASDConcrete3D.from_fc(**_FC, implex=True,
                                       implex_report="explicit"))
    i = args.index("-implexReport")
    assert args[i + 1] == "explicit"
    assert args.index("-implex") < i


def test_explicit_without_implex_is_refused() -> None:
    with pytest.raises(ValueError, match="requires implex=True"):
        ASDConcrete3D.from_fc(**_FC, implex_report="explicit")


def test_implicit_without_implex_is_fine() -> None:
    m = ASDConcrete3D.from_fc(**_FC, implex_report="implicit")
    assert "-implexReport" not in _args(m)


@pytest.mark.parametrize("bad", ["Explicit", "equilibrated", ""])
def test_unknown_mode_is_refused(bad: str) -> None:
    with pytest.raises(ValueError, match="implex_report must be one of"):
        ASDConcrete3D.from_fc(**_FC, implex=True,
                              implex_report=bad)  # type: ignore[arg-type]


def test_raw_and_stko_constructors_carry_it() -> None:
    base = ASDConcrete3D.from_fc(**_FC, implex=True)
    raw = ASDConcrete3D(
        E=base.E, v=base.v, Te=base.Te, Ts=base.Ts, Td=base.Td,
        Ce=base.Ce, Cs=base.Cs, Cd=base.Cd, lch_ref=base.lch_ref,
        implex=True, implex_report="explicit",
    )
    assert "-implexReport" in _args(raw)
    stko = ASDConcrete3D.from_stko(E=30_000.0, v=0.2, fcp=30.0, implex=True,
                                   implex_report="explicit")
    assert "-implexReport" in _args(stko)


def test_bridge_namespace_forwards_it() -> None:
    ops = apeSees(cast("object", MagicMock(name="FEMData")))
    a = ops.nDMaterial.ASDConcrete3D(**_FC, implex=True,
                                     implex_report="explicit")
    b = ops.nDMaterial.ASDConcrete3DSTKO(E=30_000.0, v=0.2, fcp=30.0,
                                         implex=True, implex_report="explicit")
    assert a.implex_report == b.implex_report == "explicit"


# -- the build gate ---------------------------------------------------------

def test_the_floor_is_the_jaabell_merge() -> None:
    assert ASD_IMPLEX_REPORT_MIN_BUILD == "88624901a"


def test_live_refuses_the_flag_before_the_call() -> None:
    # A ladrunoBuild stamp is Nico's line, which lacks the flag, so even a
    # stamped build is refused.
    m = ASDConcrete3D.from_fc(**_FC, implex=True, implex_report="explicit")
    for ops in (_Ops(), _StampedOps()):
        with pytest.raises(RuntimeError, match="silently skips"):
            m._emit(_live(ops), tag=1)
        assert ops.calls == []


def test_live_runs_the_implicit_default() -> None:
    ops = _Ops()
    ASDConcrete3D.from_fc(**_FC, implex=True)._emit(_live(ops), tag=1)
    assert len(ops.calls) == 1


@pytest.mark.parametrize("emitter_cls", [TclEmitter, PyEmitter])
def test_deck_emitters_warn_and_still_emit(emitter_cls: type) -> None:
    em = emitter_cls()
    m = ASDConcrete3D.from_fc(**_FC, implex=True, implex_report="explicit")
    with pytest.warns(ASDImplexReportBuildWarning, match="88624901a"):
        m._emit(em, tag=1)
    line = em.lines()[-1]
    assert "-implexReport" in line and "explicit" in line


@pytest.mark.parametrize("emitter_cls", [TclEmitter, PyEmitter])
def test_deck_emitters_silent_without_the_flag(emitter_cls: type) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", ASDImplexReportBuildWarning)
        ASDConcrete3D.from_fc(**_FC, implex=True)._emit(
            emitter_cls(), tag=1)
