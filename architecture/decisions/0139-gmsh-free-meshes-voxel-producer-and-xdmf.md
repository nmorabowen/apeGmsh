# ADR 0139 — Meshes without gmsh: `FEMData.from_arrays`, the uniform voxel producer, and the dolfinx XDMF exporter

**Status:** Proposed (2026-12-11). The maintainer accepts it by merging the PR that lands it.

**Owner:** nmora

**Program:** the print-physics program of apeBambu
(`apeBambu/docs/PRINT_PHYSICS_PROGRAM.md`), workstream B, phase 0 (B1, B2 uniform grid,
the B2 exporters, and B4). apeBambu depends on apeGmsh; apeGmsh never knows a printer
exists. Everything in this ADR is general: voxel meshes, a constructor from arrays and a
FEniCSx exporter serve structural work as well.

**Builds on** [ADR 0048](0048-infer-per-node-ndf-from-elements.md) (per-node `ndf` is inferred by the
bridge), [ADR 0083](0083-results-viewer-section-planes.md) (section planes),
[ADR 0112](0112-files-are-the-model-and-a-read-only-app.md) (the viewer opens files),
[ADR 0134](0134-mpm-particles.md) (the MPM particle set). **Changes no schema:** a
`from_arrays` snapshot is written by the existing neutral-zone writer, and a node-only group
is a dimension-0 physical group, which the zone already holds.

**Companions:** [ADR 0140](0140-octree-voxels-and-hanging-node-ties.md) (octree refinement,
proposed) and [ADR 0141](0141-viewer-plugin-hook.md) (the viewer plugin hook, proposed).

## Context

Every FEMData today comes from gmsh (`from_gmsh`, `from_msh`) or from a results file
(`from_h5`, `from_native_h5`, `from_mpco_model`, `from_ladruno_model`). A producer that
builds a mesh itself has no public way in. The tests build one through private composites
(`tests/opensees/mpm/_meshes.py::make_fem`).

The print-physics program needs such a producer. FDM figure prints fail at necks. A
linear-elastic voxel hex model of the figure on the Ladruno fork ranks the failure-prone
necks correctly (the prototype `fe_voxel.py` in apeBambu's scratch folder). The figure
STLs are dirty: overlapping shells and a few open edges. The mesh has to reach the
OpenSees bridge, FEniCSx (thermal, workstream D) and the fork's MPM engine. apeGmshViewer
must be able to open the results.

## Decision

### D1 — `FEMData.from_arrays`: the one public constructor for non-gmsh meshes

```python
fem = FEMData.from_arrays(nodes, {"hex8": conn}, *, node_ids=None, groups=None,
                          node_groups=None, materials=None, units=None, model_name="")
```

- **Ids.** Node ids are `node_ids` when given, else `1..N` in row order. Element ids run
  `1..E` across the `elements` mapping, in its order. Connectivity holds node ids in gmsh
  node order. `elements` is keyed by the apeGmsh type alias (`hex8`, `tet4`, `quad4`, ...).
  Coordinates of 2-D nodes are padded with `z = 0`.
- **Groups become physical groups**, the solver-facing sets that `select(pg=)`,
  `ops.element.*(pg=)` and `ops.fix(pg=)` resolve:
  - `groups`: name → element ids. The group takes the elements' dimension; a group that
    spans two dimensions is refused.
  - `node_groups`: name → node ids. Each is a **dimension-0 group**, a set of nodes with no
    elements, as a gmsh point group is. This is how a support set such as `bed` travels.
  - `materials`: one label per element. Each distinct label `m` becomes the element group
    `mat_<m>`. A label holds only letters, digits and `_.+-`.
- **No `ndf` argument.** The program's plan proposed `ndf=3`. Per-node `ndf` is inferred
  by the bridge from the elements on each node (ADR 0048), as `from_gmsh` and `from_msh`
  leave it. A second channel would let the two disagree. `ops.model(ndm=3, ndf=3)` states
  it for a solid model.
- **Refusals by name:** an unknown type alias, a connectivity row of the wrong width or
  with a non-integer or unknown node id, non-finite coordinates, duplicate node ids, a
  group name used twice or empty, an element id outside `1..E`, a materials array of the
  wrong length.
- **Round trip.** `to_h5` then `from_h5` returns the same `snapshot_id`, groups and
  coordinates (`tests/mesh/test_from_arrays.py`).

### D2 — `apeGmsh.mesh.voxel`: a uniform voxel grid, filled by winding number

```python
vm = voxelize("figure.stl", h_xy=1.5, h_z=1.5, layer_height=0.25)  # or (T,3,3) / (P, F)
vm = voxelize_occupancy(occupancy, h_xy, h_z, materials=labels, origin=...)
vm.fem, vm.report, vm.ijk, vm.centres(), vm.mpm_grid()
```

- **Input.** A binary or ASCII STL path, a `(T, 3, 3)` triangle array, or welded
  `(points, faces)`. STL vertices are welded (`weld`, quantised at `1e-4`) and collapsed
  triangles dropped. The file is only read. The second route, `voxelize_occupancy`, takes a
  ready `(nx, ny, nz)` bool grid and an optional label grid. apeBambu feeds it with G-code
  extrusions rasterised on its side; the G-code reader stays in apeBambu.
- **Grid.** `h_xy` in plan, `h_z` in height (default `h_xy`). When `layer_height` is given,
  `h_z` must be a whole number of layers. The surface is shifted in z so its lowest point
  is on the bed, `z = 0`, where the grid starts (`snap_to_bed=True`, the shift is
  reported). The plan origin is the surface's minimum x and y unless `origin_xy` is given.
  Voxel `(i, j, k)` spans `origin + (i, j, k)·(h_xy, h_xy, h_z)`.
- **Fill.** A voxel is solid when the winding number at its centre is positive.
  - Along each vertical column of centres, the crossings of the `+z` ray are found once
    and accumulated from below. This is the prototype's method. Overlapping shells add
    their windings, so their union is solid.
  - On a closed surface, that count equals the generalized winding number (Jacobson et al.
    2013). Where the column's crossings do not sum to zero, the column crosses an open part
    of the surface, and the ray's answer depends on its direction. Those columns only are
    decided by the generalized winding number itself, solid above `1/2`. It is summed
    exactly for near triangles and by the cluster dipole term for far ones (Barill et al.
    2018), on a 64³ cluster grid. On the Bride its error against the exact sum is at most
    0.034, and every decision matches the exact one.
  - `method="ray"` decides open columns by the ray too. It reproduces the prototype.
  - Ray x and y carry a fixed sub-`1e-6` cell offset, so a mesh with round coordinates does
    not put a ray through a shared edge, where both triangles would count it.
- **Cleanup.** Only the largest **6-connected** component is kept. An edge or corner
  contact would be a hinge in the hex model. `VoxelReport` gives the filled count, the
  components, the dropped voxels, their volume, the sizes of the largest dropped
  components, the open-surface centres and the time. The labelling uses
  `scipy.ndimage.label`; scipy joins a new `voxel` extra (`pip install apeGmsh[voxel]`).
- **Where it lives.** `apeGmsh.mesh.voxel`, a sub-package of `mesh`: it produces meshes, and a
  new top-level package would need a LOC-ratchet pin, which is a maintainer gate
  (`tests/test_loc_ratchet_escapes.py`).
- **Mesh.** One `hex8` element per kept voxel, in `(i, j, k)` order; nodes are the
  distinct grid points of their corners. Element `e` is voxel `vm.ijk[e - 1]`.
- **Groups**, through D1:

  | Group | Kind | Holds |
  |---|---|---|
  | `bed` | nodes | the nodes on the lowest grid level |
  | `top_<d>` | nodes | the nodes within `d` of the top, at least one layer (`top=(3.0,)` by default) |
  | `band_<k>` | elements | band `k` counted from the bed, `band_height` tall (a whole number of `h_z`; default one layer), for staged birth |
  | `mat_<m>` | elements | the elements labelled `m` (`material=1` on the STL route; the label grid on the occupancy route) |

### D3 — The MPM particle set: through ADR 0134, not a second writer

The program asked for "the ADR-232a particle set (voxel centres → MPM particles)". What
is settled is ADR 0134 (Accepted): the deck emitter writes the particle set beside the
deck (D1), seeding runs in the bridge from FEMData by lattice (D2), and material tags are
resolved at emit (D6). A voxel mesh is a `hex8` FEMData, which lattice seeding supports.
So the voxel producer writes no particle file of its own. It gives the grid that puts
the lattice on the voxels:

```python
ops.mpm.grid(**vm.mpm_grid(pad=2))          # cells = voxels, padded
ops.mpm.body("mat_1", material="pla", density=rho, ppc=1)
ops.tcl("part.tcl")                         # writes part.particles.h5
```

With `ppc=1`, each voxel centre is one particle of the voxel's volume and half-length
`h/2`. The fork's vendored validator passes on the file
(`tests/opensees/mpm/test_voxel_particles.py`).

**Open questions for the program (flagged, not guessed):**

- **Q1 — one cell size.** The fork's v1 MPM grid has one `h` (contract 1.2), so
  `mpm_grid` refuses `h_xy != h_z`. A print with `h_z` = one layer and a larger `h_xy`
  needs a per-axis cell size in the engine.
- **Q2 — a set without a deck.** ADR 0134 has no producer outside the deck emitter. If
  apeBambu wants a particle set without an `apeSees` model (for example straight from
  G-code occupancy), that needs an amendment to ADR 0134 D1 and D6: who allocates the
  material tag then.
- **Q3 — bodies per material.** One `mpm.body` per `mat_<m>` group is the natural mapping,
  but ADR 0134's interface rule keeps a point claimed by two bodies only on their shared
  interface. Voxel centres never sit on an interface, so this holds; a later octree mesh
  (ADR 0140) needs a check.

### D4 — XDMF + meshtags for dolfinx: `apeGmsh.interop.xdmf.write_xdmf`

```python
write_xdmf(fem, "part", cell_tags={"material": {"mat_1": 1, "mat_2": 2}},
           facet_tags={"facets": {"bed": 1}})      # part.xdmf + part.h5
```

- The layout is the one `dolfinx.io.XDMFFile.write_mesh` and `write_meshtags` write. It
  is an XDMF 3 document whose mesh grid is named `mesh`, and an HDF5 file beside it with
  `/Mesh/mesh/{geometry,topology}` and, per meshtags `t`, `/MeshTags/t/{topology,Values}`
  (int32 values). Each meshtags grid includes the mesh geometry by `xpointer`.
- The mesh must have one cell type of the top dimension: `hex8`, `tet4`, `quad4` or
  `tri3` (lower-dimension elements are ignored). Node order is gmsh's, which is XDMF's and
  VTK's for these first-order cells.
- **Cell meshtags** come from element groups, one value per group. Groups of one meshtags
  must not overlap. **Facet meshtags** come from node groups: every boundary face whose
  nodes all lie in the group. Untagged entities are left out, as dolfinx expects.
- **Not yet verified in dolfinx.** No FEniCSx environment exists on this machine
  (workstream D installs one). The test checks the layout dolfinx writes, by name, path,
  shape and dtype. Workstream D's first step is to read the Bride file with
  `read_mesh` / `read_meshtags` and report back. A mismatch is fixed here.

### D5 — Viewer (B4): what the plan asked for already ships

The plan asked for a stage/time slider over staged results and a z clip plane.
apeGmshViewer has both:

- The phase panel (`apeGmshViewer/src/panels/phase.ts`, V4b) is the results scrubber. It
  has a stage picker, a step slider, a time readout, play/pause and step ±1. Elements
  inactive in the shown stage are hidden (`inactiveElements`, `renderer/visible.ts`), so
  a staged print shows the part as built up to that stage.
- Section planes (ADR 0083, `panels/planes.ts`, `renderer/clip.ts`) add a Z plane with an
  offset slider over the mesh's extent, applied to every drawn material and to picking.
  With the flip toggle, this shows "the part up to height z".

So this phase changes no viewer code. One gap is left for the phase that produces staged
print results (it waits on the fork's element activation, workstream C1). A print with one
stage per layer band has tens to hundreds of stages, and the stage picker is a list. A
**slider across stages** (stage index as the scrubber's axis, step within the stage
second) is the viewer change then. It is a small amendment to the phase panel, decided
with real staged files in hand.

### D6 — The gate (recorded 2026-12-11)

The Bride 1/9 STL (`Undead_Bride_standing_88pct.stl`, 1,655,368 triangles after the weld)
was voxelised at 1.5 mm and solved through `apeSees` on the Ladruno fork (build `0d99913`):
`stdBrick`, `ElasticIsotropic(E=3500, nu=0.35)`, bed fixed, 1 N in x spread over `top_3`,
`system Pardiso -matrixType spd`, `numberer Plain`.

| | elements | DOF | tip (mm/N) | waist σ_zz p99 at z = 113.8 (MPa/N) |
|---|---|---|---|---|
| prototype `fe_voxel.py` | 21,824 | 101,385 | 5.4836 | 4.862 |
| `voxelize(..., method="ray")` | **21,824** | **101,385** | **5.4836** | **4.862** |
| `voxelize(...)` (default) | 21,715 | 100,635 | 5.2612 | 4.715 |

`method="ray"` reproduces the prototype exactly. The default differs on purpose. The Bride
has 7 columns that cross an open part of the surface. On each of them the `+z` ray finds a
net entry and no exit, so the prototype fills the column from that point **up to the top
of the grid**: 7 vertical streaks, which also carried the top load. The generalized winding
number removes them. The waist stays the worst band either way, and its p99 moves 3 %.
The column check (`tests/opensees/integration_ladruno/test_voxel_column_live.py`) solves a
voxel column with ν = 0 on the fork and matches `PL/(EA)` to 1e-10.

## Consequences

- Any producer can build a FEMData without gmsh and without private composites. The MPM
  tests' `make_fem` can move onto `from_arrays` later; this ADR does not touch it.
- `apeGmsh.mesh.voxel` needs scipy (`[voxel]` extra). It is imported only with `apeGmsh.mesh.voxel`,
  so `import apeGmsh` does not grow.
- A voxel model in apeGmshViewer is an ordinary model: `vm.fem.to_h5(...)` or the bridge's
  `model.h5`, and results through `.ladruno`.
- The plan's B2 adaptive octree, B3 surface route and B5 plugin hook are not here. ADRs
  0140 and 0141 draft the first and the last.

## Alternatives rejected

- **A voxel-specific FEMData subclass.** The bridge, the H5 writer and the viewer would
  each need to know it. A plain FEMData with named groups needs nothing new.
- **Ray parity only** (the prototype). It is direction-dependent on open surfaces and
  streaks to the top of the grid, as D6 shows on the Bride.
- **The generalized winding number at every voxel centre.** The `+z` ray already gives the
  exact answer on columns whose crossings close; only open columns need the solid-angle
  sum. On the Bride that is 826 of 188,328 centres.
- **libigl or Open3D as dependencies.** The fill needs about 150 lines of numpy. libigl's
  `fast_winding_number` stays an option in apeBambu's geometry core, which needs it for
  other measures.
- **meshio for XDMF.** It is not a dependency today. Its XDMF writer does not write
  dolfinx's meshtags grids, so a hand-written writer would still be needed for those.
- **A particle-set writer in `apeGmsh.mesh.voxel`.** ADR 0134 D1, D2 and D6 put the writer in
  the deck emitter and the material tags in the bridge (D3).
- **Viewer code in this phase.** The slider and the clip plane exist (D5). Changing the
  phase panel before there are staged print files to try it on would be guesswork.

## References

- apeBambu `docs/PRINT_PHYSICS_PROGRAM.md` §2, §3.B; the prototype `fe_voxel.py`.
- The fork's `Ladruno_implementation/232a_mpm_contracts.md` (Contract 1).
- A. Jacobson, L. Kavan, O. Sorkine-Hornung, "Robust inside-outside segmentation using
  generalized winding numbers", ACM TOG 32(4), 2013.
- G. Barill, N. Dickson, R. Schmidt, D. Levin, A. Jacobson, "Fast winding numbers for soups
  and clouds", ACM TOG 37(4), 2018.
- Code: `src/apeGmsh/mesh/_from_arrays.py`, `src/apeGmsh/mesh/voxel/`,
  `src/apeGmsh/interop/xdmf.py`.
