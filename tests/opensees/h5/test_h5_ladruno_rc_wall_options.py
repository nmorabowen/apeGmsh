"""The validated wall set of ``LadrunoRCConcrete`` on every emission route.

One bridge model is written as a Tcl deck, an openseespy deck and an H5
archive, and the archive is replayed. Each route must carry the same
``nDMaterial`` tokens as the command an engineer writes by hand.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from apeGmsh.opensees import OpenSeesModel
from apeGmsh.opensees.apesees import apeSees
from apeGmsh.opensees.material.nd import LadrunoRCConcrete
from apeGmsh.opensees.section.plate import ShellLayer

from tests.opensees.h5.test_h5_stages_reader import build_two_quad_fem

pytestmark = pytest.mark.filterwarnings(
    "ignore::apeGmsh.opensees.material.nd.LadrunoRCBuildWarning"
)

_WALL = dict(beta=True, beta_c=170.0, lubliner_reduced=True, cracked_nu=0.0,
             crack_gate="damage", tangent="dual")
_WALL_TOKENS = ["-beta", "-lublinerReduced", "-dualTangent",
                "-betaC", 170.0, "-crackedNu", 0.0, "-crackGate", "damage"]

#: (extra keywords, hand-written option tokens)
_SETS = {
    "base": ({}, _WALL_TOKENS),
    "tens_stiff": (
        {"tens_stiff": "vc", "tens_stiff_c": 200.0},
        [*_WALL_TOKENS, "-tensStiff", "vc", "-tensStiffC", 200.0],
    ),
    "beta_floor": (
        {"beta_floor": 0.6}, [*_WALL_TOKENS, "-betaFloor", 0.6],
    ),
    # agg is left at its default, 16 mm: the fork still wants -agg.
    "crack_shear": (
        {"crack_shear_law": "vc", "crack_spacing": 150.0},
        [*_WALL_TOKENS,
         "-crackShearLaw", "vc", "-agg", 16.0, "-crackSpacing", 150.0],
    ),
}


def _bridge(extra: dict) -> tuple[apeSees, LadrunoRCConcrete]:
    ops = apeSees(build_two_quad_fem(), default_orientation=None)
    ops.model(ndm=3, ndf=6)
    conc = ops.nDMaterial.LadrunoRCConcrete(
        E=30000.0, nu=0.2, fc=30.0, ft=2.0, Gf=0.1, Gc=20.0, lch_ref=200.0,
        regularize=False, **_WALL, **extra)
    layer = ops.nDMaterial.PlateFiber(material=conc)
    sec = ops.section.LayeredShell(
        layers=(ShellLayer(material=layer, thickness=50.0),) * 4)
    for pg in ("Rock", "Fill"):
        ops.element.ASDShellQ4(pg=pg, section=sec, local_cs=(1.0, 0.0, 0.0))
    ops.fix(pg="Base", dofs=(1, 1, 1, 1, 1, 1))
    return ops, conc


def _options(tokens: list[object]) -> list[tuple[object, ...]]:
    """The options after the backbones, as sorted (flag, values...) groups."""
    groups: list[tuple[object, ...]] = []
    for tok in tokens:
        if isinstance(tok, str) and tok.startswith("-"):
            groups.append((tok,))
        elif groups:
            groups[-1] += (tok,)
    return sorted(groups, key=repr)


def _tcl_tokens(deck: str) -> list[object]:
    (line,) = [ln for ln in deck.splitlines()
               if ln.strip().startswith("nDMaterial LadrunoRCConcrete ")]
    out: list[object] = []
    for tok in line.split()[3:]:
        try:
            out.append(float(tok))
        except ValueError:
            out.append(tok)
    return out


def _py_tokens(deck: str) -> list[object]:
    (line,) = [ln.strip() for ln in deck.splitlines()
               if "LadrunoRCConcrete" in ln and "nDMaterial" in ln]
    call = ast.parse(line).body[0].value  # type: ignore[attr-defined]
    return [ast.literal_eval(a) for a in call.args][2:]


@pytest.mark.parametrize("name", _SETS)
def test_every_route_carries_the_hand_written_command(
    name: str, tmp_path: Path,
) -> None:
    extra, options = _SETS[name]
    ops, conc = _bridge(extra)
    expected = _options([
        "-Ce", *conc.Ce, "-Cs", *conc.Cs, "-Cd", *conc.Cd,
        "-Te", *conc.Te, "-Ts", *conc.Ts, "-Td", *conc.Td, *options])

    tcl, py = tmp_path / "m.tcl", tmp_path / "m.py"
    ops.tcl(str(tcl), progress=False)
    ops.py(str(py), progress=False)
    assert _options(_tcl_tokens(tcl.read_text(encoding="utf-8"))) == expected
    assert _options(_py_tokens(py.read_text(encoding="utf-8"))) == expected

    h5 = tmp_path / "m.h5"
    ops.h5(str(h5))
    replayed = OpenSeesModel.from_h5(str(h5)).build("tcl") or ""
    assert _options(_tcl_tokens(replayed)) == expected
