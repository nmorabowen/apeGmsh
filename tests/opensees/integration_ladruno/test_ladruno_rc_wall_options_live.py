"""Fork-only — apeGmsh builds the ``LadrunoRCConcrete`` of the wall models.

The same plane-stress point is built twice, once through the bridge and once
with the ``nDMaterial`` command written by hand, and both are driven along one
imposed strain path: cracking with shear, reversed shear, then crushing across
the open cracks. Every stress and every tangent must be identical. The path is
strong enough to tell: dropping any one option from the hand-written command
moves the answer (``test_the_path_sees_each_option``).

Strains are imposed on the three nodes of one ``tri31`` (uniform strain), so
the comparison does not depend on convergence. A spring beside it gives the
solver its one equation.
"""
from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest

from apeGmsh.opensees import apeSees
from apeGmsh.opensees.emitter.live import (
    LiveOpsEmitter,
    get_backend_info,
    get_ops,
)
from apeGmsh.opensees.material.nd import LadrunoRCConcrete, LadrunoRCFiniteStrain

from tests.opensees.fixtures.fem_stub import (
    FEMStub,
    _ElementGroupView,
    _ElementsStub,
    _NodesStub,
)

pytestmark = [pytest.mark.ladruno_fork, pytest.mark.live]

# MPa and mm.
_CONCRETE = dict(E=30000.0, nu=0.2, fc=30.0, ft=2.0, Gf=0.1, Gc=20.0,
                 lch_ref=200.0, regularize=False)

#: (eps_x, eps_y, gamma_xy) at pseudo-times 0, 1, 2, ...
_PATH = (
    (0.0, 0.0, 0.0),
    (1.0e-3, -1.0e-4, 1.0e-3),    # cracks inclined to x
    (8.0e-4, -3.0e-4, -3.0e-3),   # shear reversed
    (4.0e-3, -4.0e-3, 1.5e-3),    # crushing across the open cracks
    (5.0e-3, -6.0e-3, 0.0),
)
_STEPS = 25                       # per leg

_WALL = dict(beta=True, beta_c=189.0, lubliner_reduced=True, cracked_nu=0.0,
             crack_gate="damage", tangent="dual")
_WALL_COMMAND: dict[str, list[Any]] = {
    "-beta": [], "-betaC": [189.0], "-lublinerReduced": [],
    "-crackedNu": [0.0], "-crackGate": ["damage"], "-dualTangent": [],
}

#: name -> (keywords on top of ``_WALL``, options on top of ``_WALL_COMMAND``)
_SETS: dict[str, tuple[dict[str, Any], dict[str, list[Any]]]] = {
    "base": ({}, {}),
    "tens_stiff": (
        dict(tens_stiff="vc", tens_stiff_c=200.0),
        {"-tensStiff": ["vc"], "-tensStiffC": [200.0]},
    ),
    "beta_floor": (dict(beta_floor=0.6), {"-betaFloor": [0.6]}),
}


def _require(*flags: str) -> None:
    info = get_backend_info()
    missing = [f for f in flags
               if info.supports_option("LadrunoRCConcrete", f) is not True]
    if missing:
        pytest.skip(f"this engine does not list {' '.join(missing)}")


def _tri_fem() -> FEMStub:
    return FEMStub(
        nodes=_NodesStub(
            ids=[1, 2, 3],
            coords=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
            node_pgs={"Panel": [1, 2, 3]},
        ),
        elements=_ElementsStub(elem_pgs={
            "Panel": _ElementGroupView(ids=(1,), connectivity=((1, 2, 3),)),
        }),
    )


def _by_apegmsh(**keywords: Any) -> Any:
    """The point through the bridge; returns the live ``ops``."""
    ops = apeSees(cast("object", _tri_fem()))  # type: ignore[arg-type]
    ops.model(ndm=2, ndf=2)
    conc = ops.nDMaterial.LadrunoRCConcrete(**_CONCRETE, **_WALL, **keywords)
    ops.element.Tri31(pg="Panel", thickness=1.0, material=conc,
                      plane_type="PlaneStress")
    emitter = LiveOpsEmitter(wipe=True)
    ops.build().emit(emitter)
    return emitter.ops


def _by_hand(command: dict[str, list[Any]]) -> Any:
    """The same point with the material command written by hand."""
    # Only the backbone numbers are taken from apeGmsh.
    c = LadrunoRCConcrete.from_fc(**_CONCRETE)  # type: ignore[arg-type]
    ops = get_ops()
    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 2)
    for tag, x, y in ((1, 0.0, 0.0), (2, 1.0, 0.0), (3, 0.0, 1.0)):
        ops.node(tag, x, y)
    options = [tok for flag, values in command.items() for tok in (flag, *values)]
    ops.nDMaterial(
        "LadrunoRCConcrete", 1, 30000.0, 0.2,
        "-Ce", *c.Ce, "-Cs", *c.Cs, "-Cd", *c.Cd,
        "-Te", *c.Te, "-Ts", *c.Ts, "-Td", *c.Td, *options)
    ops.element("tri31", 1, 1, 2, 3, 1.0, "PlaneStress", 1)
    return ops


def _drive(ops: Any) -> tuple[np.ndarray, np.ndarray]:
    """Impose ``_PATH``; the stress and the tangent at every step."""
    (ele,) = ops.getEleTags()
    ops.node(98, 5.0, 5.0)
    ops.node(99, 6.0, 5.0)
    ops.fix(98, 1, 1)
    ops.fix(99, 0, 1)
    ops.uniaxialMaterial("Elastic", 99, 1.0)
    ops.element("Truss", 99, 98, 99, 1.0, 99)

    ops.fix(1, 1, 1)
    ops.fix(3, 1, 0)
    times = [float(k) for k in range(len(_PATH))]
    for tag, (node, dof, comp) in enumerate(((2, 1, 0), (3, 2, 1), (2, 2, 2)), 1):
        ops.timeSeries("Path", tag, "-time", *times,
                       "-values", *[p[comp] for p in _PATH], "-useLast")
        ops.pattern("Plain", tag, tag)
        ops.sp(node, dof, 1.0)
    ops.constraints("Transformation")
    ops.numberer("Plain")
    ops.system("FullGeneral")
    ops.test("NormUnbalance", 1.0e-6, 10, 0)
    ops.algorithm("Newton")
    ops.integrator("LoadControl", 1.0 / _STEPS)
    ops.analysis("Static", "-noWarnings")
    stress, tangent = [], []
    for _ in range(_STEPS * (len(_PATH) - 1)):
        assert ops.analyze(1) == 0
        stress.append(ops.eleResponse(ele, "material", "1", "stress"))
        tangent.append(ops.eleResponse(ele, "material", "1", "tangent"))
    assert ops.eleResponse(ele, "material", "1", "strain") == pytest.approx(
        list(_PATH[-1]), abs=1.0e-9)
    ops.wipe()
    return np.array(stress), np.array(tangent)


@pytest.mark.parametrize("name", _SETS)
def test_apegmsh_builds_the_hand_written_material(name: str) -> None:
    keywords, options = _SETS[name]
    command = {**_WALL_COMMAND, **options}
    _require(*command)
    stress, tangent = _drive(_by_apegmsh(**keywords))
    stress_hand, tangent_hand = _drive(_by_hand(command))
    assert np.array_equal(stress, stress_hand)
    assert np.array_equal(tangent, tangent_hand)

    # The path did crack, reverse and crush.
    sx, sy, txy = stress.T
    assert 1.0 < sx[:_STEPS].max() <= 2.0 and sx[_STEPS - 1] < 0.5
    assert txy[_STEPS - 1] > 1.0 and txy[2 * _STEPS - 1] < -5.0
    crushing = sy[2 * _STEPS:]
    assert crushing.min() < -15.0 and crushing[-1] > 0.5 * crushing.min()


#: What to change in the hand-written command to take one option away.
#: ``-lublinerReduced`` is not here: the fork parses it, but its compression
#: criterion already leaves the tensile stresses out, so it moves nothing.
_WITHOUT = {
    "-beta": ("base", {"-beta": None}),
    "-betaC": ("base", {"-betaC": None}),
    "-crackedNu": ("base", {"-crackedNu": None}),
    "-crackGate": ("base", {"-crackGate": None}),
    "-dualTangent": ("base", {"-dualTangent": None}),
    "-tensStiff": ("tens_stiff", {"-tensStiff": None, "-tensStiffC": None}),
    "-tensStiffC": ("tens_stiff", {"-tensStiffC": [500.0]}),
    "-betaFloor": ("beta_floor", {"-betaFloor": None}),
}


@pytest.mark.parametrize("flag", _WITHOUT)
def test_the_path_sees_each_option(flag: str) -> None:
    name, change = _WITHOUT[flag]
    full = {**_WALL_COMMAND, **_SETS[name][1]}
    _require(*full)
    changed = {f: v for f, v in {**full, **change}.items() if v is not None}
    stress, tangent = _drive(_by_hand(full))
    stress_2, tangent_2 = _drive(_by_hand(changed))
    moved = np.abs(stress - stress_2).max()
    if flag == "-dualTangent":    # same stresses, another tangent
        assert moved == 0.0
        assert np.abs(tangent - tangent_2).max() > 100.0
    else:
        assert moved > 0.1, f"max stress change {moved:g} MPa"


def test_finite_strain_twin_takes_the_same_options() -> None:
    # The parser refuses an unknown option, so a material that builds is proof.
    _require(*_WALL_COMMAND)
    emitter = LiveOpsEmitter(wipe=True)
    emitter.model(ndm=3, ndf=3)
    LadrunoRCFiniteStrain.from_fc(
        **_CONCRETE, **_WALL)._emit(emitter, 1)  # type: ignore[arg-type]
    emitter.ops.wipe()
