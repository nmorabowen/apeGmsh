"""Fork-only — ``LadrunoRCConcrete`` C2 options run through the whole bridge.

``-crackedNu``, ``-betaC`` and the ``vc`` tension-stiffening default of 200
(it was 500) came with fork PR #877 (``LADRUNO_RC_C2_MIN_BUILD``). One
``LadrunoBrick`` is pulled in z past the cracking strain with each option, to
show that mesh, emit and analysis run with it. The effect of the options is
checked in ``test_ladruno_rc_wall_options_live.py``: this pull cannot show it,
because the material reads its principal tensile strain in the x-y plane.

Skipped on an engine that does not list ``-crackedNu``.
"""
from __future__ import annotations

from typing import cast

import pytest

from apeGmsh.opensees import apeSees
from apeGmsh.opensees.emitter.live import LiveOpsEmitter, get_backend_info

from tests.opensees.fixtures.fem_stub import (
    FEMStub,
    _ElementGroupView,
    _ElementsStub,
    _NodesStub,
)

pytestmark = [pytest.mark.ladruno_fork, pytest.mark.live]

E, FC = 30e9, 30e6
FT = 0.1 * FC          # matches _laws.default_ft(fc), from_fc's own default
EPS_CR = FT / E
U_MAX = 6.0 * EPS_CR
N_STEPS = 30
CUBE = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
        (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]


def _cube_fem() -> FEMStub:
    return FEMStub(
        nodes=_NodesStub(
            ids=list(range(1, 9)),
            coords=[tuple(float(c) for c in p) for p in CUBE],
            node_pgs={"Bottom": [1, 2, 3, 4], "Top": [5, 6, 7, 8],
                      "X0": [1, 4, 5, 8], "Y0": [1, 2, 5, 6],
                      "Body": list(range(1, 9))},
        ),
        elements=_ElementsStub(elem_pgs={
            "Body": _ElementGroupView(ids=(1,), connectivity=(tuple(range(1, 9)),)),
        }),
    )


def _pull(**flags: object) -> float:
    """Build an 8-node cube of ``LadrunoBrick`` + ``LadrunoRCConcrete``,
    pull it in z past the cracking strain, and return the free-face
    lateral displacement (node 2, x=1 face; x=0 face is fixed).
    """
    ops = apeSees(cast("object", _cube_fem()))  # type: ignore[arg-type]
    ops.model(ndm=3, ndf=3)
    conc = ops.nDMaterial.LadrunoRCConcrete(
        E=E, nu=0.2, fc=FC, ft=FT, **flags,
    )
    ops.element.LadrunoBrick(pg="Body", material=conc)
    ops.fix(pg="Bottom", dofs=(0, 0, 1))
    ops.fix(pg="X0", dofs=(1, 0, 0))
    ops.fix(pg="Y0", dofs=(0, 1, 0))
    with ops.pattern.Plain(series=ops.timeSeries.Linear()) as p:
        p.sp(pg="Top", dof=3, value=U_MAX)
    ops.constraints.Transformation()
    ops.numberer.Plain()
    ops.system.UmfPack()
    ops.test.NormDispIncr(tol=1e-10, max_iter=50)
    ops.algorithm.Newton()
    ops.integrator.LoadControl(dlam=1.0 / N_STEPS)
    ops.analysis.Static()
    emitter = LiveOpsEmitter(wipe=True)
    ops.build().emit(emitter)
    for _ in range(N_STEPS):
        assert emitter.analyze(steps=1) == 0
    live = emitter.ops
    return float(live.nodeDisp(2, 1))


def test_tens_stiff_c_runs_on_any_fork_build() -> None:
    # -tensStiffC predates C2 (ADR 19 Phase 3a), so no build gate applies.
    assert _pull(tens_stiff="vc", tens_stiff_c=500.0) < 0.0


@pytest.mark.parametrize("flags", [{"cracked_nu": 0.0}, {"beta_c": 189.0}])
def test_c2_flags_are_accepted_and_run(flags: dict) -> None:
    info = get_backend_info()
    if info.supports_option("LadrunoRCConcrete", "-crackedNu") is not True:
        pytest.skip("this engine does not list -crackedNu (fork PR #877)")
    assert _pull(**flags) < 0.0   # free face still contracts under the axial pull
