"""Live oracle: a 3-D trapezoidal ``-beamUniform`` keeps its tail (#2550).

``Plain.beam_uniform(wy=(a, b), wz=(a, b), wx=(a, b), span=(aL, bL))`` emits
``eleLoad -beamUniform wy wz wx aL bL wyb wzb wxb`` on a 3-D model. The fork
reads all eight values into a ``Beam3dPartialUniformLoad``; each element then
decides whether it honours the tail (``wyb wzb wxb``). On fork build 79e0623,
``elasticBeamColumn`` read only the start values, and ``ElasticTimoshenkoBeam``
and ``dispBeamColumn`` dropped the whole load with a "load type unknown"
warning while ``analyze`` still returned 0. #2470's review measured 32.98
against 48. At ``FORK_PIN`` every 3-D element the bridge emits reads the tail.

Oracle: the reactions at **each** node of a fixed-fixed beam, forces and
moments, against the Euler-Bernoulli fixed-end forces of the trapezoid. Sums
alone would not do: with both nodes fixed, the resultant and its moment come
from the element's statics (``p0``) only, so an element that dropped the tail
from its fixed-end moments (``q0``) or from its section forces would still
balance (Opus review of #2561). The oracle lives in
``tests/opensees/unit/test_beam_uniform_3d_trapezoid.py`` (pinned there
against textbook fixed-end forces) and is computed by quadrature of the
influence functions, independently of OpenSees:

* elastic, Timoshenko (with a shear area large enough that ``phi`` ~ 1e-11),
  displacement-based and IMK elements: the exact fixed-end forces;
* force-based elements: the same beam with the compatibility integrals taken
  at the element's own Lobatto points, which is what a force-based element
  solves. Over the full span the integrand is a polynomial Lobatto-5
  integrates exactly, so this equals the exact answer there.

Two geometries: a beam along global X with ``vecxz = +Z`` (local = global),
and a skew beam with ``vecxz = (0, -1, 0)``, whose local triad the oracle
builds on its own from the documented ``geomTransf`` rule.

Fork-only: stock openseespy has no 3-D partial/trapezoid ``-beamUniform``
(the live emitter gates it).

The Tcl deck (#3180): classic ``OpenSees.exe`` drops the end values of a
full-span 3-D trapezoid, so the deck writes it as two half-span loads. The
``test_tcl_*`` cases run the deck through the executable in
``APEGMSH_OPENSEES_BIN`` and hold it to the same oracle, and to the closed
form of a cantilever; they skip where that directory holds no executable.
"""
from __future__ import annotations

import os
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from apeGmsh.opensees import apeSees
from apeGmsh.opensees.emitter import live
from apeGmsh.opensees.emitter.tcl import TclEmitter
from tests.opensees.fixtures.fem_stub import (
    FEMStub,
    _ElementGroupView,
    _ElementsStub,
    _NodesStub,
)
from tests.opensees.unit.test_beam_uniform_3d_trapezoid import (
    LOBATTO_5,
    fixed_end_reactions_global,
    local_triad,
)

pytestmark = [pytest.mark.live, pytest.mark.ladruno_fork]

_A, _E, _G, _J, _IY, _IZ = 0.01, 200e9, 80e9, 1e-4, 2e-4, 1e-4
# ElasticTimoshenkoBeam: phi = 12 E I / (G Av L^2) ~ 1e-11 with this area.
_AV_RIGID = 1e9 * _A

# (wy, wz, wx) as (start, end) pairs in local axes.
_W: dict[str, tuple[float, float]] = {
    "wy": (2.0, 10.0), "wz": (-4.0, -8.0), "wx": (1.0, 3.0),
}

# name -> (node j coordinates, vecxz); node i is at the origin.
_GEOMETRY: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "x_axis": ((4.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "skew": ((2.0, 1.0, 2.0), (0.0, -1.0, 0.0)),
}

_SPANS = {"full": (0.0, 1.0), "partial": (0.25, 0.75)}


def _beam_fem(xj: tuple[float, float, float]) -> FEMStub:
    nodes = _NodesStub(
        ids=[1, 2], coords=[(0.0, 0.0, 0.0), xj],
        node_pgs={"Ends": [1, 2], "Base": [1]},
    )
    elements = _ElementsStub(
        elem_pgs={"Beams": _ElementGroupView(ids=(1,), connectivity=((1, 2),))},
    )
    return FEMStub(nodes=nodes, elements=elements)


def _elastic(ops: apeSees, transf: Any) -> None:
    ops.element.elasticBeamColumn(
        pg="Beams", transf=transf, A=_A, E=_E, Iz=_IZ, Iy=_IY, G=_G, J=_J,
    )


def _timoshenko(ops: apeSees, transf: Any) -> None:
    ops.element.ElasticTimoshenkoBeam(
        pg="Beams", transf=transf, E=_E, G=_G, A=_A, Iz=_IZ, Iy=_IY, J=_J,
        Avy=_AV_RIGID, Avz=_AV_RIGID,
    )


def _integration(ops: apeSees) -> Any:
    sec = ops.section.Elastic(E=_E, A=_A, Iz=_IZ, Iy=_IY, G=_G, J=_J)
    return ops.beamIntegration.Lobatto(section=sec, n_ip=5)


def _disp(ops: apeSees, transf: Any) -> None:
    ops.element.dispBeamColumn(
        pg="Beams", transf=transf, integration=_integration(ops))


def _force(ops: apeSees, transf: Any) -> None:
    ops.element.forceBeamColumn(
        pg="Beams", transf=transf, integration=_integration(ops))


def _ladruno_disp(ops: apeSees, transf: Any) -> None:
    ops.element.LadrunoDispBeamColumn(
        pg="Beams", transf=transf, integration=_integration(ops))


def _ladruno_force(ops: apeSees, transf: Any) -> None:
    ops.element.LadrunoForceBeamColumn(
        pg="Beams", transf=transf, integration=_integration(ops))


def _ladruno_imk(ops: apeSees, transf: Any) -> None:
    ops.element.LadrunoIMKBeam(
        pg="Beams", transf=transf, A=_A, E=_E, Iz=_IZ, G=_G, Jx=_J, Iy=_IY,
        ends="none",
    )


# kind -> (builder, quadrature the oracle uses: None = exact integrals).
_ELEMENTS: dict[str, tuple[Callable[[apeSees, Any], None], Any]] = {
    "elasticBeamColumn": (_elastic, None),
    "ElasticTimoshenkoBeam": (_timoshenko, None),
    "dispBeamColumn": (_disp, None),
    "forceBeamColumn": (_force, LOBATTO_5),
    "LadrunoDispBeamColumn": (_ladruno_disp, None),
    "LadrunoForceBeamColumn": (_ladruno_force, LOBATTO_5),
    "LadrunoIMKBeam": (_ladruno_imk, None),
}


def _fixed_fixed(kind: str, geometry: str, a_l: float, b_l: float) -> apeSees:
    """The fixed-fixed beam under ``_W``, with its analysis chain."""
    xj, vecxz = _GEOMETRY[geometry]
    ops = apeSees(cast(Any, _beam_fem(xj)))
    ops.model(ndm=3, ndf=6)
    transf = ops.geomTransf.Linear(vecxz=vecxz)
    _ELEMENTS[kind][0](ops, transf)
    ops.fix(pg="Ends", dofs=(1, 1, 1, 1, 1, 1))
    with ops.pattern.Plain(series=ops.timeSeries.Linear()) as p:
        p.beam_uniform(pg="Beams", span=(a_l, b_l), **_W)
    _static_chain(ops)
    return ops


def _static_chain(ops: apeSees) -> None:
    ops.constraints.Plain()
    ops.numberer.Plain()
    ops.system.UmfPack()
    ops.test.NormDispIncr(tol=1e-12, max_iter=10)
    ops.algorithm.Newton()
    ops.integrator.LoadControl(dlam=1.0)
    ops.analysis.Static()


def _reactions(kind: str, geometry: str, a_l: float, b_l: float) -> np.ndarray:
    """Live reactions, rows ``(node i, node j)``, columns ``Fx Fy Fz Mx My Mz``."""
    ops = _fixed_fixed(kind, geometry, a_l, b_l)
    emitter = live.LiveOpsEmitter(wipe=True)
    try:
        ops.build().emit(emitter)
        assert emitter.analyze(steps=1) == 0
        o = emitter.ops
        o.reactions()
        out = np.array([o.nodeReaction(1), o.nodeReaction(2)], dtype=float)
    finally:
        live.LiveOpsEmitter(wipe=True)
    return out


@pytest.mark.parametrize("geometry", sorted(_GEOMETRY))
@pytest.mark.parametrize("span", sorted(_SPANS))
@pytest.mark.parametrize("kind", sorted(_ELEMENTS))
def test_3d_trapezoid_reactions_match_fixed_end_forces(
    kind: str, span: str, geometry: str,
) -> None:
    a_l, b_l = _SPANS[span]
    xj, vecxz = _GEOMETRY[geometry]
    length = float(np.linalg.norm(xj))
    expected = fixed_end_reactions_global(
        length, local_triad(xj, vecxz), _W, a_l, b_l,
        quadrature=_ELEMENTS[kind][1],
    )
    got = _reactions(kind, geometry, a_l, b_l)
    _assert_reactions(got, expected, f"{kind} ({span}, {geometry})")


def _assert_reactions(got: np.ndarray, expected: np.ndarray, case: str) -> None:
    for cols, what in ((slice(0, 3), "forces"), (slice(3, 6), "moments")):
        scale = float(np.max(np.abs(expected[:, cols])))
        np.testing.assert_allclose(
            got[:, cols], expected[:, cols], rtol=0.0, atol=1e-8 * scale,
            err_msg=f"{case}: node i/j reaction {what} "
            "differ from the trapezoid's fixed-end forces; the element "
            "dropped or misread the -beamUniform tail",
        )


# ---------------------------------------------------------------------------
# The Tcl deck through the classic executable (#3180)
# ---------------------------------------------------------------------------


def _tcl_results(ops: apeSees, deck: Path, *queries: str) -> list[np.ndarray]:
    """Solve the bridge's Tcl deck with the executable in
    ``APEGMSH_OPENSEES_BIN``; one array per Tcl query command."""
    bin_dir = Path(os.environ.get("APEGMSH_OPENSEES_BIN") or "")
    exe = next((bin_dir / n for n in ("OpenSees.exe", "OpenSees")
                if (bin_dir / n).is_file()), None)
    if not os.environ.get("APEGMSH_OPENSEES_BIN") or exe is None:
        pytest.skip("APEGMSH_OPENSEES_BIN unset or holds no OpenSees executable")
    emitter = TclEmitter()
    ops.build().emit(emitter)
    emitter.analyze(steps=1)
    deck.write_text("\n".join([
        *emitter.lines(), "reactions",
        *(f'puts "ORACLE [{q}]"' for q in queries),
    ]) + "\n", encoding="utf-8")
    env = dict(os.environ)
    tcl = bin_dir.parent / "lib" / "tcl8.6"
    if tcl.is_dir():
        env["TCL_LIBRARY"] = str(tcl)
    run = subprocess.run(
        [str(exe), str(deck)], cwd=deck.parent, env=env,
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
    out = run.stdout + run.stderr
    found = [ln.removeprefix("ORACLE ") for ln in out.splitlines()
             if ln.startswith("ORACLE ")]
    assert len(found) == len(queries), out[-3000:]
    return [np.array(v.split(), dtype=float) for v in found]


def test_tcl_full_span_trapezoid_on_a_cantilever(tmp_path: Path) -> None:
    """``wy = (-10, -20)`` over 10 m: the deck gave a base shear of 100."""
    length, w_a, w_b, e_mod = 10.0, -10.0, -20.0, 2e8
    ops = apeSees(cast(Any, _beam_fem((length, 0.0, 0.0))))
    ops.model(ndm=3, ndf=6)
    ops.element.elasticBeamColumn(
        pg="Beams", transf=ops.geomTransf.Linear(vecxz=(0.0, 0.0, 1.0)),
        A=_A, E=e_mod, Iz=_IZ, Iy=_IY, G=_G, J=_J)
    ops.fix(pg="Base", dofs=(1, 1, 1, 1, 1, 1))
    with ops.pattern.Plain(series=ops.timeSeries.Linear()) as p:
        p.beam_uniform(pg="Beams", wy=(w_a, w_b))
    _static_chain(ops)
    reaction, tip = _tcl_results(
        ops, tmp_path / "m.tcl", "nodeReaction 1", "nodeDisp 2")
    dw, ei = w_b - w_a, e_mod * _IZ
    shear = -(w_a + w_b) * length / 2                          # 150
    moment = -(w_a / 2 + dw / 3) * length**2                   # 833.333
    uy = (w_a / 8 + 11 * dw / 120) * length**4 / ei            # -1.083333
    assert (shear, moment, uy) == pytest.approx((150.0, 2500 / 3, -13 / 12))
    np.testing.assert_allclose(
        reaction, [0.0, shear, 0.0, 0.0, 0.0, moment], rtol=1e-9, atol=1e-6)
    assert tip[1] == pytest.approx(uy, rel=1e-9)


@pytest.mark.parametrize("geometry", sorted(_GEOMETRY))
@pytest.mark.parametrize("kind", sorted(_ELEMENTS))
def test_tcl_full_span_trapezoid_matches_fixed_end_forces(
    kind: str, geometry: str, tmp_path: Path,
) -> None:
    """Every 3-D beam the bridge emits sums the two half-span loads."""
    xj, vecxz = _GEOMETRY[geometry]
    expected = fixed_end_reactions_global(
        float(np.linalg.norm(xj)), local_triad(xj, vecxz), _W, 0.0, 1.0,
        quadrature=None)
    got = _tcl_results(
        _fixed_fixed(kind, geometry, 0.0, 1.0), tmp_path / "m.tcl",
        "nodeReaction 1", "nodeReaction 2")
    _assert_reactions(np.array(got), expected, f"Tcl deck, {kind} ({geometry})")
