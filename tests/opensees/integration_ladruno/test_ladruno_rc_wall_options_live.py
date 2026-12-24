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
from apeGmsh.opensees.material.nd import (
    LADRUNO_RC_CRACK_SHEAR_MIN_BUILD,
    LadrunoRCConcrete,
    LadrunoRCFiniteStrain,
)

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
    # agg stays at apeGmsh's default (16 mm); the command needs it anyway.
    "crack_shear": (
        dict(crack_shear_law="vc", crack_spacing=150.0),
        {"-crackShearLaw": ["vc"], "-agg": [16.0], "-crackSpacing": [150.0]},
    ),
    "crack_shear_tens_stiff": (
        dict(crack_shear_law="vc", crack_spacing=150.0, agg=19.0,
             tens_stiff="vc", tens_stiff_c=200.0),
        {"-crackShearLaw": ["vc"], "-agg": [19.0], "-crackSpacing": [150.0],
         "-tensStiff": ["vc"], "-tensStiffC": [200.0]},
    ),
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
    "-crackShearLaw": ("crack_shear", {
        "-crackShearLaw": None, "-agg": None, "-crackSpacing": None}),
    "-agg": ("crack_shear", {"-agg": [32.0]}),
    "-crackSpacing": ("crack_shear", {"-crackSpacing": [300.0]}),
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


#: (keywords, command) that ``crack_shear_law="vc"`` refuses. ``None`` in the
#: command takes the option away.
_VC_REFUSED = {
    "no spacing": ({"crack_spacing": 0.0}, {"-crackSpacing": None}),
    "lch only": ({"crack_spacing": 0.0, "lch": 150.0},
                 {"-crackSpacing": None, "-lch": [150.0]}),
    "spacing in m": ({"crack_spacing": 0.15}, {"-crackSpacing": [0.15]}),
    "spacing too large": ({"crack_spacing": 5001.0}, {"-crackSpacing": [5001.0]}),
    "agg in m": ({"agg": 0.016}, {"-agg": [0.016]}),
    "implex": ({"implex": True}, {"-implex": []}),
    "strain gate": ({"crack_gate": "strain"}, {"-crackGate": ["strain"]}),
    "cyclic": ({"cyclic": True}, {"-cyclic": []}),
    "xcrack": ({"xcrack": True}, {"-xcrack": []}),
    "deg_kappa": ({"deg_kappa": 0.0}, {"-degKappa": [0.0]}),
    "deg_slip_ref": ({"deg_slip_ref": 0.02}, {"-degSlipRef": [0.02]}),
    "deg_min": ({"deg_min": 0.2}, {"-degMin": [0.2]}),
    "shear_retention": ({"shear_retention": "const"}, {"-shearRetention": ["const"]}),
    "shear_ret_factor": ({"shear_ret_factor": 0.3}, {"-shearRetFactor": [0.3]}),
}


@pytest.mark.parametrize("case", _VC_REFUSED)
def test_vc_refusals_agree_with_the_parser(case: str) -> None:
    keywords, change = _VC_REFUSED[case]
    vc_keywords, vc_options = _SETS["crack_shear"]
    full = {**_WALL_COMMAND, **vc_options}
    _require(*full)
    with pytest.raises(ValueError, match="crack_shear_law='vc'"):
        LadrunoRCConcrete.from_fc(  # type: ignore[arg-type]
            **_CONCRETE, **{**_WALL, **vc_keywords, **keywords})
    command = {f: v for f, v in {**full, **change}.items() if v is not None}
    with pytest.raises(Exception):  # noqa: B017 - openseespy's own error type
        _by_hand(command)


_BACKBONES = dict(E=30000.0, Ce=(0.0, 1e-3, 4e-3), Cs=(0.0, 30.0, 6.0),
                  Te=(0.0, 1e-4, 1e-3), Ts=(0.0, 3.0, 0.1))


@pytest.mark.parametrize("change, accepted", [
    ({}, True),
    ({"E": 4999.0}, False),
    ({"E": 30.0e9}, False),
    # The fork puts the first segment on E, and checks the curve it then has.
    ({"Ce": (0.0, 1.0e-4, 4.0e-3), "Cs": (0.0, 3.0, 4.5)}, False),
    ({"Ce": (0.0, 1.0e-2, 4.0e-2)}, False),                      # 300 MPa
    ({"Ts": (0.0, 3.0, 3.0)}, False),
    ({"Ts": (0.0, 2.0, 2.0)}, True),                             # 3, then 2 MPa
    ({"Te": (0.0, 2.0e-5, 1.0e-3), "Ts": (0.0, 3.0, 1.0)}, False),  # 0.6, then 1
    # Strains that repeat or go back.
    ({"Ce": (1.0e-4, 1.0e-4, 1.0e-4), "Cs": (3.0, 3.0, 30.0)}, False),
    ({"Te": (1.0e-3, 1.0e-4, 1.0e-3), "Ts": (3.0, 0.0, 30.0)}, False),
])
def test_vc_backbone_checks_agree_with_the_parser(
    change: dict[str, Any], accepted: bool,
) -> None:
    _require("-crackShearLaw")
    b = {**_BACKBONES, **change}

    def by_apegmsh() -> None:
        LadrunoRCConcrete(  # type: ignore[arg-type]
            **b, nu=0.2, crack_shear_law="vc", crack_spacing=150.0)

    def by_hand() -> None:
        ops = get_ops()
        ops.wipe()
        ops.model("basic", "-ndm", 2, "-ndf", 2)
        ops.nDMaterial(
            "LadrunoRCConcrete", 1, b["E"], 0.2, "-Ce", *b["Ce"],
            "-Cs", *b["Cs"], "-Te", *b["Te"], "-Ts", *b["Ts"],
            "-crackShearLaw", "vc", "-agg", 16.0, "-crackSpacing", 150.0)

    if accepted:
        by_apegmsh()
        by_hand()
        return
    with pytest.raises(ValueError, match="crack_shear_law='vc'"):
        by_apegmsh()
    with pytest.raises(Exception):  # noqa: B017 - openseespy's own error type
        by_hand()


def test_vc_without_agg_is_refused_by_the_parser() -> None:
    # Why apeGmsh emits -agg also at its default value.
    full = {**_WALL_COMMAND, **_SETS["crack_shear"][1]}
    _require(*full)
    with pytest.raises(Exception):  # noqa: B017 - openseespy's own error type
        _by_hand({f: v for f, v in full.items() if f != "-agg"})


def test_an_older_engine_gets_a_clear_message() -> None:
    # Runs on FORK_PIN while it predates the option.
    info = get_backend_info()
    if info.supports_option("LadrunoRCConcrete", "-crackShearLaw") is True:
        pytest.skip("this engine lists -crackShearLaw")
    with pytest.raises(RuntimeError, match=(
            f"-crackShearLaw needs fork build {LADRUNO_RC_CRACK_SHEAR_MIN_BUILD}")):
        _by_apegmsh(**_SETS["crack_shear"][0])
