"""``LadrunoSANISAND``'s two always-on flags, across every emit target.

The fork parser (``LadrunoSANISAND.cpp``, ``OPS_LadrunoSANISAND``)
classifies each remaining token one at a time and makes a positional
optional **after** a ``-flag`` a hard parse error, by design.  So the
deck order the emitter produces is load-bearing, not cosmetic:
``tag``, 18 doubles, the all-or-nothing 5-slot integration tail, then
``-Presidual`` and ``-Pmin``.

Both flags are emitted even at their defaults.  The fork's ``-Pmin``
default is ``1e-3 * P_atm`` — **ten times** vanilla
``ManzariDafalias``'s ``1e-4 * P_atm`` — so an implicit deck hides a
factor of ten between two commands that otherwise look identical, and
any A/B between the two materials that does not pin ``p_min`` in both
legs is moving two variables.
"""
from __future__ import annotations

from pathlib import Path

from apeGmsh.opensees import OpenSeesModel
from apeGmsh.opensees.apesees import apeSees

from tests.opensees.h5.test_h5_stages_reader import build_two_quad_fem


#: Gorini's calibrated set, from the fork's ADR 86 verification decks (kPa).
_LS_KW = dict(
    G0=264.32, nu=0.3129, e_init=0.6944, Mc=1.33090, c=0.71, lambda_c=0.027,
    e0=0.83, ksi=0.45, P_atm=101.0, m=0.005, h0=1.3, Ch=0.968, nb=3.5,
    A0=0.05, nd=5.75, z_max=12.5, cz=1100.0, rho=2.0,
)


def _bridge(**mat_kwargs: object) -> apeSees:
    ops = apeSees(build_two_quad_fem(), default_orientation=None)
    ops.model(ndm=2, ndf=2)
    sand = ops.nDMaterial.LadrunoSANISAND(**_LS_KW, **mat_kwargs)
    ops.element.FourNodeQuad(pg="Rock", thickness=1.0, material=sand)
    ops.element.FourNodeQuad(pg="Fill", thickness=1.0, material=sand)
    ops.fix(pg="Base", dofs=(1, 1))
    return ops


def _mat_line(deck: str) -> str:
    (line,) = [ln for ln in deck.splitlines() if "LadrunoSANISAND" in ln]
    return line


def test_tcl_defaults_emit_both_flags_after_the_positional_block(
    tmp_path: Path,
) -> None:
    out = tmp_path / "sand.tcl"
    _bridge().tcl(str(out), progress=False)
    assert _mat_line(out.read_text(encoding="utf-8")) == (
        "nDMaterial LadrunoSANISAND 1 "
        "264.32 0.3129 0.6944 1.3309 0.71 0.027 0.83 0.45 101.0 0.005 "
        "1.3 0.968 3.5 0.05 5.75 12.5 1100.0 2.0 "
        "-Presidual 0.0 -Pmin 0.101"
    )


def test_tcl_full_tail_keeps_the_flags_last(tmp_path: Path) -> None:
    out = tmp_path / "sand.tcl"
    _bridge(
        int_scheme=45, tan_type=1, jaco_type=0, tol_f=1e-8, tol_r=1e-9,
        p_residual=1.01, p_min=0.5,
    ).tcl(str(out), progress=False)
    line = _mat_line(out.read_text(encoding="utf-8"))
    assert line.endswith("2.0 45 1 0 1e-08 1e-09 -Presidual 1.01 -Pmin 0.5")
    # A positional after a flag is a hard parse error in the fork.
    assert line.index("45 1 0") < line.index("-Presidual")


def test_py_target_quotes_the_flags(tmp_path: Path) -> None:
    out = tmp_path / "sand.py"
    _bridge(p_residual=1.01).py(str(out), progress=False)
    line = _mat_line(out.read_text(encoding="utf-8"))
    assert line.endswith("2.0, '-Presidual', 1.01, '-Pmin', 0.101)")


def test_h5_round_trip_is_deck_identical(tmp_path: Path) -> None:
    tcl = tmp_path / "sand.tcl"
    _bridge(p_residual=1.01, p_min=0.5).tcl(str(tcl), progress=False)
    expected = _mat_line(tcl.read_text(encoding="utf-8"))

    h5 = tmp_path / "sand.h5"
    _bridge(p_residual=1.01, p_min=0.5).h5(str(h5))
    replayed = _mat_line(OpenSeesModel.from_h5(str(h5)).build("tcl"))

    # Byte-exact: the flags survive as flags (not stringified numbers),
    # keep their values, stay behind the positional block, and the
    # whole-valued doubles (P_atm=101.0, cz=1100.0, rho=2.0) come back
    # as floats rather than ints -- schema 2.22.0's `{key}_is_int` mask.
    assert replayed == expected
