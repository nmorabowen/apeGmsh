"""Live: ``ASDConcrete3D(crack_planes=...)`` reaches the parser.

An ignored flag would be the silent failure, so assert the effect. One
``stdBrick`` is cracked by a z pull past its tensile peak, then pulled in x
with the z opening held. Isotropic damage softens every direction, so the x
pull peaks far below ``ft``; with ``-crackPlanes`` the damage is stored per
normal, the x plane is fresh, and the x pull reaches ``ft``.

Each run is a fresh process (#2044): stock OpenSees keeps the first
ASDConcrete3D hardening law per material tag for the life of the process,
``wipe`` included (fixed only in the Ladruno fork), so an in-process run
would hand its SI-unit law to the next tag-1 ASDConcrete3D test.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest

import apeGmsh
from apeGmsh.opensees import apeSees

openseespy = pytest.importorskip("openseespy.opensees")

from apeGmsh.opensees.emitter.live import LiveOpsEmitter  # noqa: E402

from tests.opensees.fixtures.fem_stub import (  # noqa: E402
    FEMStub,
    _ElementGroupView,
    _ElementsStub,
    _NodesStub,
)

CUBE = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
        (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
FT = 3e6
ROOT = Path(__file__).resolve().parents[3]


def _peak_sxx_after_z_crack(
    crack_planes: tuple[int, int, float] | None,
) -> tuple[float, bool]:
    """Peak x stress of the second stage, and whether every step converged.

    ``FullGeneral``, not ``UmfPack``: stock openseespy's UmfPack fails
    ``setSize`` when stage 2's sp pattern changes the domain, so stage 2
    never ran there (both cases returned a zero peak)."""
    fem = FEMStub(
        nodes=_NodesStub(
            ids=list(range(1, 9)),
            coords=[tuple(float(c) for c in p) for p in CUBE],
            node_pgs={"Bottom": [1, 2, 3, 4], "Top": [5, 6, 7, 8],
                      "X0": [1, 4, 5, 8], "Y0": [1, 2, 5, 6]},
        ),
        elements=_ElementsStub(elem_pgs={
            "Body": _ElementGroupView(ids=(1,), connectivity=(tuple(range(1, 9)),)),
        }),
    )
    ops = apeSees(cast("object", fem))  # type: ignore[arg-type]
    ops.model(ndm=3, ndf=3)
    conc = ops.nDMaterial.ASDConcrete3D(
        E=30e9, v=0.2, fc=30e6, ft=FT, Gf=150.0, lch_ref=1.0,
        crack_planes=crack_planes,
    )
    ops.element.stdBrick(pg="Body", material=conc)
    ops.fix(pg="Bottom", dofs=(0, 0, 1))
    ops.fix(pg="X0", dofs=(1, 0, 0))
    ops.fix(pg="Y0", dofs=(0, 1, 0))
    with ops.pattern.Plain(series=ops.timeSeries.Linear()) as p:
        p.sp(pg="Top", dof=3, value=3e-4)
    ops.constraints.Transformation()
    ops.numberer.Plain()
    ops.system.FullGeneral()
    ops.test.NormDispIncr(tol=1e-12, max_iter=50)
    ops.algorithm.Newton()
    ops.integrator.LoadControl(dlam=1.0 / 30)
    ops.analysis.Static()
    emitter = LiveOpsEmitter(wipe=True)
    ops.build().emit(emitter)
    for _ in range(30):
        assert emitter.analyze(steps=1) == 0
    live = emitter.ops
    (tag,) = live.getEleTags()
    # Second stage, raw: hold the z opening, pull the x = 1 face.
    live.loadConst("-time", 0.0)
    live.timeSeries("Linear", 99)
    live.pattern("Plain", 99, 99)
    for n in (2, 3, 6, 7):
        live.sp(n, 1, 3e-4)
    peak = 0.0
    for _ in range(30):
        if live.analyze(1) != 0:
            return peak, False
        peak = max(peak, float(live.eleResponse(tag, "material", "1", "stress")[0]))
    return peak, True


def _fresh(crack_planes: tuple[int, int, float] | None) -> tuple[float, bool]:
    """Run :func:`_peak_sxx_after_z_crack` in a fresh process (#2044)."""
    src = str(Path(apeGmsh.__file__).resolve().parents[1])
    env = dict(os.environ, LADRUNO_OPENSEES_QUIET="1")
    env["PYTHONPATH"] = os.pathsep.join(
        [src, str(ROOT), *filter(None, [os.environ.get("PYTHONPATH")])],
    )
    code = (
        "import json\n"
        "from tests.opensees.live.test_asdconcrete_crack_planes_live import "
        "_peak_sxx_after_z_crack as run\n"
        f"print('RESULT', json.dumps(run({crack_planes!r})))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, env=env,
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    (line,) = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    peak, converged = json.loads(line[len("RESULT "):])
    return float(peak), bool(converged)


@pytest.mark.live
def test_crack_planes_keep_the_orthogonal_direction_undamaged() -> None:
    iso, iso_converged = _fresh(None)
    planes, converged = _fresh((4, 4, 45.0))
    assert iso_converged and converged   # both stage-2 pulls ran to the end
    assert iso < 0.1 * FT            # isotropic: the z crack softened x too
    assert planes > 0.9 * FT         # crack planes: x opens on a fresh plane
