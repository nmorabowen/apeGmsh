"""Build gate for the ``LadrunoRC*`` options that need a recent fork build.

Before fork PR #923 the parser ignored an unknown option, so an engine that
lacks one ran another material with no error (the #1184 hole). The live route
refuses such an engine and the deck emitters, which cannot see it, warn.
Fork-free: drives the emitters against fake ``ops`` modules.
"""
from __future__ import annotations

import json
import re
import warnings

import pytest

from apeGmsh.opensees._rc_c2_flags import _FLOORS
from apeGmsh.opensees.emitter.live import LiveOpsEmitter
from apeGmsh.opensees.emitter.py import PyEmitter
from apeGmsh.opensees.emitter.tcl import TclEmitter
from apeGmsh.opensees.material.nd import (
    LADRUNO_RC_C2_MIN_BUILD,
    LADRUNO_RC_CRACK_GATE_MIN_BUILD,
    LADRUNO_RC_CRACK_SHEAR_MIN_BUILD,
    LADRUNO_RC_DUAL_TANGENT_MIN_BUILD,
    LadrunoRCBuildWarning,
    LadrunoRCConcrete,
    LadrunoRCFiniteStrain,
)

_RAW = dict(E=30e3, nu=0.2, Ce=(0.0, 1e-3), Cs=(0.0, 30.0),
            Te=(0.0, 1e-4, 1e-3), Ts=(0.0, 3.0, 0.1))
_SHA = "0" * 40

#: One keyword per gated option, and the floor its messages must name.
_GATED = [
    ({"beta_c": 189.0}, "-betaC", LADRUNO_RC_C2_MIN_BUILD),
    ({"cracked_nu": 0.0}, "-crackedNu", LADRUNO_RC_C2_MIN_BUILD),
    ({"crack_gate": "damage"}, "-crackGate", LADRUNO_RC_CRACK_GATE_MIN_BUILD),
    ({"tangent": "dual"}, "-dualTangent", LADRUNO_RC_DUAL_TANGENT_MIN_BUILD),
    ({"crack_shear_law": "vc", "crack_spacing": 150.0}, "-crackShearLaw",
     LADRUNO_RC_CRACK_SHEAR_MIN_BUILD),
]


class _Ops:
    """No ``ladrunoBuild``: stock openseespy, or a fork build before #718."""

    def __init__(self) -> None:
        self.calls: list[tuple[object, ...]] = []

    def nDMaterial(self, *args: object) -> None:   # noqa: N802
        self.calls.append(args)


class _StampedOps(_Ops):
    """A stamped fork build without ``ladrunoSchema`` (before fork PR #972)."""

    def ladrunoBuild(self) -> str:                  # noqa: N802
        return _SHA


class _SchemaOps(_StampedOps):
    """A fork build whose ``ladrunoSchema`` lists ``tokens`` for both classes."""

    def __init__(self, *tokens: str) -> None:
        super().__init__()
        table = {t: {"nargs": 1, "since": "x"} for t in ("-Ce", *tokens)}
        self._schema = json.dumps({
            "schema_version": 0, "build": _SHA, "engine": "dl", "commands": [],
            "options": {"LadrunoRCConcrete": table,
                        "LadrunoRCFiniteStrain": table},
        })

    def ladrunoSchema(self) -> str:                 # noqa: N802
        return self._schema


class _NewerSchemaOps(_StampedOps):
    """A fork build whose schema version this apeGmsh does not read."""

    def ladrunoSchema(self) -> str:                 # noqa: N802
        return json.dumps({"schema_version": 99})


def _live(ops: object) -> LiveOpsEmitter:
    le = LiveOpsEmitter.__new__(LiveOpsEmitter)
    le._ops = ops  # type: ignore[assignment]
    le._in_partition = False
    return le


def test_every_gated_option_is_covered_here() -> None:
    assert {flag for _, flag, _ in _GATED} == set(_FLOORS)
    for floor in _FLOORS.values():
        assert re.fullmatch(r"[0-9a-f]{9}", floor.min_build)


@pytest.mark.parametrize("cls, kw, flag, floor", [
    (cls, *row) for row in _GATED
    for cls in (LadrunoRCConcrete, LadrunoRCFiniteStrain)
    # the finite-strain class has no crack-shear law
    if (cls, row[1]) != (LadrunoRCFiniteStrain, "-crackShearLaw")
])
def test_live_refuses_an_engine_without_the_option(
    cls: type, kw: dict, flag: str, floor: str,
) -> None:
    others = [f for f in _FLOORS if f != flag]
    for ops in (_Ops(), _StampedOps(), _SchemaOps(*others)):
        with pytest.raises(RuntimeError) as err:
            cls(**_RAW, **kw)._emit(_live(ops), tag=1)
        assert f"{flag} refused on the live route" in str(err.value)
        assert floor in str(err.value)
        assert ops.calls == []


@pytest.mark.parametrize("kw, flag, floor", _GATED)
def test_live_runs_on_an_engine_that_lists_the_option(
    kw: dict, flag: str, floor: str,
) -> None:
    ops = _SchemaOps(flag)
    with warnings.catch_warnings():
        warnings.simplefilter("error", LadrunoRCBuildWarning)
        LadrunoRCConcrete(**_RAW, **kw)._emit(_live(ops), tag=1)
    assert len(ops.calls) == 1 and flag in ops.calls[0]


def test_live_warns_when_the_option_list_cannot_be_read() -> None:
    ops = _NewerSchemaOps()
    with pytest.warns(LadrunoRCBuildWarning, match="-crackedNu needs fork build"):
        LadrunoRCConcrete(  # type: ignore[arg-type]
            **_RAW, cracked_nu=0.0)._emit(_live(ops), tag=1)
    assert len(ops.calls) == 1


def test_live_runs_without_gated_options() -> None:
    ops = _Ops()
    LadrunoRCConcrete(**_RAW, tens_stiff="vc",  # type: ignore[arg-type]
                      tens_stiff_c=500.0)._emit(_live(ops), tag=1)
    assert len(ops.calls) == 1


@pytest.mark.parametrize("emitter_cls", [TclEmitter, PyEmitter])
def test_deck_emitters_warn_and_still_emit(emitter_cls: type) -> None:
    em = emitter_cls()
    with pytest.warns(LadrunoRCBuildWarning, match="-betaC -crackedNu") as rec:
        LadrunoRCConcrete(**_RAW, beta_c=189.0,  # type: ignore[arg-type]
                          cracked_nu=0.0)._emit(em, tag=1)
    line = em.lines()[-1]
    assert "-betaC" in line and "-crackedNu" in line
    # The text names the build that has them; it no longer says none does.
    text = str(rec[0].message)
    assert LADRUNO_RC_C2_MIN_BUILD in text and "no build" not in text


@pytest.mark.parametrize("emitter_cls", [TclEmitter, PyEmitter])
def test_deck_emitters_silent_without_gated_options(emitter_cls: type) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", LadrunoRCBuildWarning)
        LadrunoRCConcrete(**_RAW)._emit(  # type: ignore[arg-type]
            emitter_cls(), tag=1)
