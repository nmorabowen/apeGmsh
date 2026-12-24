# ADR 0140 — Octree voxel meshes: 2:1 balanced refinement, hanging nodes tied by exact equations

**Status:** Proposed (2026-12-11). A draft for the print-physics program's phase 4. No code
lands with it. The maintainer accepts it, amended or not, before the implementation starts.

**Owner:** nmora

**Program:** apeBambu `docs/PRINT_PHYSICS_PROGRAM.md`, workstream B2 (adaptive octree) and
the fork's C4 (hanging-node ties, patch test). Phase 4's gate: 0.5 mm at the necks within
about 1 M DOF, the waist p99 converged, the same ranking.

**Builds on** [ADR 0139](0139-gmsh-free-meshes-voxel-producer-and-xdmf.md) (the uniform voxel
producer and `FEMData.from_arrays`).

## Context

A uniform voxel mesh spends its elements evenly. On the Bride 1/9, 1.5 mm gives 21,824
hexes. 0.5 mm everywhere would be about 27 times as many, roughly 1.8 M DOF, while the
stress that ranks a print lives in a few necks and thin walls. apeBambu's geometry core
flags those (per-loop sections, thickness). The mesh should be fine there and coarse in
bulk.

An octree does that with hexes. Where a fine cell meets a coarse one, the fine side has
nodes that the coarse side lacks: hanging nodes. Left free, they open a crack. They must be
constrained to the coarse face they sit on.

The program's plan names the fork's `LadrunoTie` (a non-conforming surface tie) for this.
That is one option; this ADR weighs it against exact equations.

## Decision (proposed)

### D1 — The tree

- Cells are voxels of the ADR 0139 grid at level 0 (the coarsest, `h0_xy`, `h0_z`), split
  into 8 at each level. Level `L` has spacing `h0 / 2^L`.
- **Layer heights bound the split in z.** `h_z` at every level must stay a whole number of
  layer heights. A level whose `h_z` would drop below one layer splits in x and y only
  (a 4-way split). This keeps a voxel boundary on every layer boundary that staged birth
  (`band_<k>`) needs.
- **Refinement input** is a per-cell target level, given as a level grid, a callable
  `level(x, y, z)`, or named regions (boxes, or a cell mask from apeBambu's neck and
  thin-wall flags). apeGmsh knows no neck criterion; it only refines where asked.
- **2:1 balance** across faces and edges: neighbouring leaves differ by at most one level.
  This bounds the hanging-node cases to two (D2).
- **Fill and cleanup** are ADR 0139's, at the finest level a cell reaches: a leaf is solid
  when its centre's winding number is. The 6-connected cleanup runs on the leaves'
  face-adjacency graph.
- **Groups** are ADR 0139's (`bed`, `top_<d>`, `band_<k>`, `mat_<m>`). A `band_<k>` is
  defined by z, so a coarse leaf that spans two bands belongs to the lower one. Bands
  finer than the coarsest `h_z` therefore need the region to be refined to them. The
  producer refuses a band height it cannot honour.

### D2 — Hanging nodes: exact equation constraints (recommended)

On a 2:1 face between trilinear hexes, a hanging node is either

- at the **centre of a coarse face**, where the coarse field is the mean of its 4 corners;
  or
- at the **midpoint of a coarse edge**, where the coarse field is the mean of its 2 ends.

The weights are exact and known in advance. With every hanging node tied by them, the fine
face's bilinear field equals the coarse face's along the whole interface. The mesh is then
compatible, and it passes the patch test by construction.

So each hanging node becomes one `InterpolationRecord(slave_node, master_nodes, weights)`
with weights `1/4` or `1/2`. These are the records `g.constraints.tie` already produces. A
gmsh-free snapshot takes them through `FEMData.with_constraint`. The bridge emits them on
its existing exact route, `equationConstraint` (`enforce="equation"`), per translational
DOF.

- A hanging node constrained to nodes that are themselves hanging is impossible under 2:1
  balance on faces and edges. The producer asserts it.
- **Constraint handler.** Exact equations need `Transformation`, `Lagrange` or `Penalty`.
  `Transformation` keeps the reduced system SPD, so `system Pardiso -matrixType spd` still
  applies. The fork workstream (C4) confirms that this handler works with Pardiso and
  `equationConstraint` at a million DOF, and how much it costs.

### D3 — `LadrunoTie`: kept for non-nested meshes, not used for the octree

`LadrunoTie` ties two surfaces whose meshes do not match: a mortar or a projection, solved
by penalty or multipliers. It is the right tool where the two sides are unrelated, for
example a gmsh tet region tied to a voxel region (the program's B3 surface route meeting a
voxel bulk). For a nested octree it adds a surface search and, under penalty, a stiffness
choice, for weights that D2 writes down exactly. The fork's C4 patch test should run both,
on the same 2:1 interface. If `LadrunoTie` reproduces D2 to round-off and costs no more, the
choice can be revisited.

### D4 — What does not follow the octree

- **MPM (ADR 0134).** Lattice seeding uses one grid cell size, and the fork's v1 grid has
  one `h`. An octree mesh can be seeded on the finest lattice (`ppc = 2^(Lmax - L)` per
  coarse cell), but the particles are then uniform. Adaptive particles are the fork's
  business, outside this ADR.
- **dolfinx (ADR 0139 D4).** dolfinx has no hanging-node meshes. FEniCSx (thermal) uses the
  uniform mesh, or a conforming tet mesh from the surface route. `write_xdmf` refuses a mesh
  that carries hanging-node constraints, by name.

## Open questions

- **Q1 — z refinement and layers.** Is a 4-way split (x and y only) below one layer good
  enough at thin vertical walls? Or should `h_z` be refined to one layer everywhere near
  the necks, so the octree is in plan only?
- **Q2 — the target-level source.** apeBambu's flags are per surface loop and per z band.
  Which form apeBambu hands over (a mask on the level-0 grid, or boxes) is agreed with
  workstream A before code.
- **Q3 — result transfer for the viewer.** A leaf result is per element, as on any mesh.
  Nothing new is needed in apeGmshViewer. A hanging node shows the constrained value.

## Alternatives rejected

- **Transition elements** (pyramids and tets that close every 2:1 face). They give a
  conforming mesh with no constraints, but they mix element types, worsen element quality,
  and need a pyramid element on the fork for the solve.
- **Free hanging nodes.** The mesh cracks at every level change.
- **Uniform refinement.** About 27 times the elements for 3 times the resolution, almost all
  of them in the bulk.

## References

- ADR 0139 (uniform producer); `src/apeGmsh/_kernel/records/_constraints.py`
  (`InterpolationRecord`); `FEMData.with_constraint`.
- The fork's `LadrunoTie` and its `LadrunoMortarKernel`; program item C4 (patch test).
- C. Burstedde, L. Wilcox, O. Ghattas, "p4est: scalable algorithms for parallel adaptive mesh
  refinement on forests of octrees", SIAM J. Sci. Comput. 33(3), 2011 (2:1 balance).
