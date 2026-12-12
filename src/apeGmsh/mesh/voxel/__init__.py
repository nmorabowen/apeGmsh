"""Voxel meshes: a triangle surface or an occupancy grid to a hex8 FEMData (ADR 0139).

>>> from apeGmsh.mesh.voxel import voxelize
>>> vm = voxelize("figure.stl", h_xy=1.5, h_z=1.5, layer_height=0.25)
>>> vm.report.summary()
>>> fem = vm.fem                      # groups: bed, top_3, band_<k>, mat_1

The grid is uniform (``h_xy`` in plan, ``h_z`` in height), its origin on the
bed (``z = 0``). Octree refinement is ADR 0140 (proposed), not this module.
"""
from __future__ import annotations

from ._build import VoxelMesh, VoxelReport, voxelize, voxelize_occupancy
from ._surface import read_stl, weld

__all__ = ["VoxelMesh", "VoxelReport", "read_stl", "voxelize", "voxelize_occupancy", "weld"]
