"""Fork-only: a voxel FEMData solved through apeSees on the Ladruno fork (ADR 0139 gate).

A 1 x 1 x 12 voxel column, fixed on its bed, ``nu = 0``, loaded axially by
``P/4`` on each of its four top nodes, is in uniform stress, which the
trilinear brick represents exactly: the top settles by ``P L / (E A)``. The
solve uses the prototype's route, ``system Pardiso -matrixType spd`` and
``numberer Plain``.
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")

from apeGmsh.opensees import apeSees
from apeGmsh.opensees.emitter.live import LiveOpsEmitter
from apeGmsh.mesh.voxel import voxelize_occupancy

pytestmark = [pytest.mark.ladruno_fork, pytest.mark.ladruno_mkl, pytest.mark.live]

E, P, H, N = 3500.0, 10.0, 1.5, 12


def test_voxel_column_settles_by_PL_over_EA() -> None:
    vm = voxelize_occupancy(np.ones((1, 1, N), bool), H, top=(H,))
    ops = apeSees(vm.fem, _artifacts=False)
    ops.model(ndm=3, ndf=3)
    mat = ops.nDMaterial.ElasticIsotropic(E=E, nu=0.0)
    ops.element.stdBrick(pg="mat_1", material=mat)
    ops.fix(pg="bed", dofs=(1, 1, 1))
    top = [int(n) for n in vm.fem.nodes.select(pg=f"top_{H:g}").ids]
    top = [n for n in top if vm.fem.nodes.coords[n - 1, 2] == N * H]
    assert len(top) == 4
    ts = ops.timeSeries.Constant()
    with ops.pattern.Plain(series=ts) as p:
        for n in top:
            p.load(node=n, forces=(0.0, 0.0, -P / 4))
    ops.constraints.Plain()
    ops.numberer.Plain()
    ops.system.Pardiso(matrix_type="spd")
    ops.test.NormDispIncr(tol=1e-10, max_iter=5)
    ops.algorithm.Linear()
    ops.integrator.LoadControl(dlam=1.0)
    ops.analysis.Static()
    em = LiveOpsEmitter(wipe=True)
    ops.build().emit(em)
    assert em.analyze(steps=1) == 0
    uz = np.array([em.ops.nodeDisp(n, 3) for n in top])
    np.testing.assert_allclose(uz, -P * N * H / (E * H * H), rtol=1e-10)
