### ADDED — `FEMData.from_arrays`, the `apeGmsh.mesh.voxel` producer and a dolfinx XDMF exporter (ADR 0139)

**`FEMData.from_arrays(nodes, {"hex8": conn}, groups=, node_groups=, materials=)`**
builds a FEMData from plain arrays, with no gmsh. Element groups,
node-only groups (dimension 0, for example a support set) and one
`mat_<label>` group per material label become physical groups. The snapshot
round-trips through `to_h5`/`from_h5` with the same `snapshot_id`, and the
`apeSees` bridge reads it like any other. Per-node `ndf` stays inferred by the
bridge (ADR 0048).

**`apeGmsh.mesh.voxel`** turns a triangle surface (an STL path, a triangle array, or
points and faces) or a ready occupancy grid into a hex8 FEMData:

- The grid is uniform: `h_xy` in plan, and `h_z` in height, a whole number of
  `layer_height`. The origin is on the bed, `z = 0`.
- A voxel is solid when the winding number at its centre is positive. Columns
  whose `+z` ray crosses an open part of the surface are decided by the
  generalized winding number. Overlapping shells fill as their union.
- The largest 6-connected component is kept, and `VoxelReport` says what was
  dropped.
- The groups are `bed`, `top_<depth>`, `band_<k>` and `mat_<label>`.

`VoxelMesh.mpm_grid()` puts the MPM background grid on the voxels. With
`ppc=1`, the deck emitter then writes one particle at each voxel centre, through
ADR 0134. It needs the new `[voxel]` extra (scipy).

**`apeGmsh.interop.xdmf.write_xdmf`** writes the XDMF + HDF5 pair that dolfinx's
`XDMFFile` reads: a `mesh` grid, cell meshtags from element groups, and facet
meshtags from node groups. Reading it in dolfinx is still to be checked
(workstream D).

On the Bride 1/9 STL at 1.5 mm, `voxelize(..., method="ray")` reproduces the
`fe_voxel.py` prototype exactly on the Ladruno fork: 21,824 elements, tip
5.4836 mm/N, waist σ_zz p99 4.862 MPa/N. The default method removes 7 streak
columns that the prototype's ray filled to the top of the grid: 21,715
elements, waist p99 4.715.

ADRs 0140 (octree voxels, hanging nodes tied by exact equations) and 0141 (an
apeGmshViewer plugin hook through ADR 0137 tools) are proposed drafts. No code
lands with them.
