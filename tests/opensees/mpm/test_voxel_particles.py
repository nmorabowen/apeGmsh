"""A voxel mesh's MPM particle set (ADR 0139 D3 on ADR 0134 D1/D2).

The voxel producer writes no particle file of its own: the deck emitter does,
from the voxel FEMData, as for any mesh. With the grid on the voxel lattice
(``VoxelMesh.mpm_grid``) and ``ppc=1``, the lattice seeder puts one particle at
each voxel centre, of the voxel's volume and half-length ``h/2``, and the
fork's validator passes on the file.
"""
from __future__ import annotations

from pathlib import Path
from types import ModuleType

import h5py
import numpy as np
import pytest

pytest.importorskip("scipy")

from apeGmsh.opensees import apeSees
from apeGmsh.mesh.voxel import voxelize_occupancy


def test_one_particle_per_voxel_centre(tmp_path: Path, contracts: ModuleType) -> None:
    occ = np.zeros((4, 3, 5), bool)
    occ[:, :, :2] = True
    occ[1:3, 1, 2:] = True                    # a neck on a base
    vm = voxelize_occupancy(occ, 0.5, origin=(2.0, -1.0, 0.0), units="N_mm_s")
    ops = apeSees(vm.fem, _artifacts=False)
    ops.model(ndm=3, ndf=3)
    ops.nDMaterial.ElasticIsotropic(E=3500.0, nu=0.35, name="pla")
    ops.timeSeries.Linear(name="ramp")
    ops.mpm.grid(**vm.mpm_grid(pad=2))
    ops.mpm.body("mat_1", material="pla", density=1.24e-9, ppc=1, name="part")
    ops.mpm.gravity(0.0, 0.0, -9810.0)
    ops.mpm.timeSeries("ramp")
    ops.mpm.analyze(10, 1.0e-6)
    ops.fix(pg="mat_1", dofs=[1, 1, 1])
    ops.tcl(str(tmp_path / "part.tcl"))
    pset = tmp_path / "part.particles.h5"
    assert contracts.validate_particle_set(str(pset)) == []
    with h5py.File(pset, "r") as f:
        pos = f["PARTICLES/POSITION"][...]
        vol = f["PARTICLES/VOLUME"][...]
        half = f["PARTICLES/GIMP_HALF_LENGTH"][...]
    centres = vm.centres()
    assert len(pos) == len(centres) == int(occ.sum())
    key = lambda a: np.lexsort(np.round(a, 9).T[::-1])
    np.testing.assert_allclose(pos[key(pos)], centres[key(centres)], atol=1e-12)
    np.testing.assert_allclose(vol, 0.5 ** 3)
    np.testing.assert_allclose(half, 0.25)
