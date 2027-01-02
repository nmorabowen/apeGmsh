# ADR 0146 — AEM in apeGmsh, the model side: block graph, dual-mesher, and Mode A as the main route

**Status:** Accepted (2026-12-21). The owner decided the four questions under "Owner decisions"; merging
the PR that adds this file (`human-gate`) is the acceptance. The pointer in ADR 0142 lands with it.

**Owner:** nmora

**Supersedes in [ADR 0142](0142-aem-blocks-and-interfaces.md):** the Mode-F trigger
in D1; the member rule in D8; the Mode-F conditions in D7 as a gate for Mode A; the model-side part of
Slice 6.

**Keeps from ADR 0142:** D2's no-`gmsh` rule, warning codes and rebar rules; D3 to D6; every
amendment to the results side.

**Fork companions:** ADR 310 (Stage 1), `aem_contracts_v1_minor4.md`.

## Context

The results side of AEM is on `main` and specified. The model side is not:

- **It was designed for Mode F.** D1 writes `.aem.h5` "whenever the model declares Mode-F AEM bodies",
  and D8 admits only members named after Mode F's `aem` sub-commands. On 2026-12-15 the owner made
  Mode A (Domain nodes and elements) the long-term home and froze Mode F as the reference.
- **No slice owns the mesher.** `dual_mesh.py` and `io_h5.py` exist only on `feat/aem-dual-mesh`.
- **`.aem.h5` has two jobs.** Mode F reads the whole model from it. Mode A takes its model from the
  deck, and `LadrunoRecorder -aemModel` reads only the block shapes. The recorder checks that every
  block tag is present, but not that the geometry matches.
- **3D is half specified.** Contract 1 covers 3D blocks, but `FACE_SEGMENTS` is 2D only, and
  `NUM_SPRINGS` is one number where a 3D face needs two.

The fork does not block this work: `FORK_PIN` (`ladruno-v20261216`) contains the Mode A elements and
Contract 2 minor 4. It predates the fork's PR nmorabowen/OpenSees#1338, so explicit Mode A needs a later pin.

**Note, 2027-01-02:** the pin is now `ladruno-v20270102` (`9589ac474`). It contains #1338 and the `-principal`
option (fork #1489), so the nightly fork lane runs the tests of that option.

### Open findings in the fork that this ADR refers to

A review of the fork's AEM code on 2026-12-21 left five open findings. This ADR uses their labels:

| Label | Finding |
|---|---|
| P1 | The estimated critical time step ignores mass carried by neighbouring elements |
| P2 | Friction on a closed crack has no slip memory |
| P3 | The compression curve does not start at slope E |
| P4 | Shear cracking depends on the grid's orientation and has no fracture energy |
| P5 | Grids several blocks deep are about twice too flexible in shear |

### What the prototype mesher does today

Measured on 2026-12-21 with `feat/aem-dual-mesh` and the fork at `e38af516d`. A 2 × 1 elastic strip is
pulled along its length. The table gives effective modulus / E at 16 cells through the depth.

| Cells | Shear spring G, ν = 0 | Shear spring 2G, ν = 0 | G, ν = 0.2 | 2G, ν = 0.2 |
|---|---|---|---|---|
| regular quads | 1.000 | 1.000 | 1.000 | 1.000 |
| jittered quads | 0.968 | 1.009 | – | – |
| right triangles | 0.858 | 0.998 | – | – |
| Delaunay triangles | 0.845 | 1.006 | 0.796 | 0.969 |
| Voronoi cells | 0.916 | 1.011 | 0.895 | 0.984 |

**On irregular cells the block model is too soft in plain tension, and refining does not help**: at 8
cells deep the values are nearly the same. The main cause is P5, the factor of two in the shear
spring. A regular grid hides it, because there the shear springs do no work in uniaxial tension.

Other findings:

- A concave cell is accepted silently, although contact assumes convex blocks. So is a sliver of
  area 5e-8.
- Overlapping blocks are reported only as islands. So are two blocks 1e-5 apart, which stay unbonded; in a
  larger mesh, where both have other neighbours, nothing would warn.
- On a Delaunay base, 16 blocks are fixed where only 8 have a face on the support, because one shared
  corner is enough.
- One matrix material covers the whole model, every surface cell becomes a block, and higher-order
  cells silently lose their curved edges.
- Speed is fine: 90,000 quads in 3.7 s.

## Decision

```text
 FEMData + AEM declarations (regions, materials, rebar, supports, FE boundary)
                              │
                              ▼
               D2 dual-mesher (numpy, no gmsh)
                              │
                              ▼
               D1 BLOCK GRAPH (in memory, 2D and 3D)
                    │                      │
                    ▼                      ▼
        D3 Mode A in the deck      D4 <stem>.aem.h5 (Contract 1)
                    │                 │              │
                    ▼                 ▼              ▼
                OpenSees ◄── recorder shapes    Mode F reference
                    │
                    ▼
        <stem>.ladruno (Contract 2) ──► results.aem, viewer
```

### D1 — The block graph is the one description of an AEM model

It is an immutable, in-memory structure of arrays. Every writer reads it, and nothing else describes
the model. It is not a file format. It is rebuilt from `FEMData` and the declarations, so
`model.h5` still reproduces the model.

| Part | Fields |
|---|---|
| Blocks | node tag, source cell id, region, centroid, vertices, faces, thickness (2D), density, volume, mass, principal inertia and axes, fixity |
| Interfaces | element tag, block pair, face polygon (a segment in 2D), normal and in-plane axes, length `L`, spring counts, material, conforming or clipped |
| Rebar crossings | interface, bar id, point, axis, area, material |
| FE boundary | FE node tag, block |

Rules that every graph satisfies, checked once when it is built:

1. **Tags.** The bridge allocates block node tags and interface element tags (charter P4), above every
   tag already used. The same tags go to the deck, to Contract 1 and so to the results.
2. **Order.** Blocks and interfaces are sorted, so the same input gives the same graph.
3. **Geometry.** Blocks are convex with positive volume. Block volumes add up to the region's volume.
4. **Interfaces.** The normal points from the first block to the second, and `L` is the centroid
   distance along that normal.
5. **Traceability.** Every block keeps its source cell id.

**Corner nodes.** Mesh nodes used only by AEM cells must not reach the deck. Today a node with no
element is still emitted, which would leave free, massless nodes in the model. The interior nodes of a
`LadrunoMembrane` panel already get this exclusion, so there is a pattern to follow.

### D2 — The dual-mesher: what it accepts and what it guarantees

Gmsh, or any `FEMData` producer, still makes the cells. The mesher turns cells into blocks.

**Cells.** 2D `tri3` and `quad4` first, then 3D `hex8`, then `tet4`. Higher-order cells are refused by
name until someone decides how to treat curved edges. Hex faces that are not flat are refused or
split, never silently flattened.

**Region.** A model declares which groups become blocks. Other cells stay finite elements. A cell
cannot be both.

**Warning:** facing edges that are close but not bonded, naming both cells and the gap.

**Irregular cells are allowed before P5 is fixed, with a warning.** Until then, any mesh that is not a
regular quad or hex grid gets one warning that the elastic response is too soft: up to about 20% on
Delaunay triangles and 10% on Voronoi cells, measured at ν = 0.2. The warning goes away when P5 lands
and G2 becomes a gate.

**Refusals, each naming the cell:** concave cell; overlapping cells; sliver, by a shape measure with
one documented threshold. The mesher does not repair cells.

**Quality report.** The graph carries the angle between each centroid line and its face normal, the
block size ratio, and the smallest estimated time step. The table above shows a mesh
property becoming a physics error, so the user should see these before a run.

**Materials.** Each region has a matrix material. An interface between two materials needs an
explicit rule for that pair; without one it is refused.

**Supports.** A block is fixed when a **face** lies on the support, not when a corner touches it.
Fixing a block holds its centroid, so the clamp sits half a block inside the real support. The report
states this offset.

**Non-conforming faces and rebar.** ADR 0142 D2 stands. In 3D, face overlap is polygon clipping, and a
bar crossing is a line–polygon intersection.

**Voronoi cells.** Not in these slices; the owner decides after P4, since both concern crack direction.
They reduce crack-path bias, but they need a cell producer of their own, and the table shows they do not
remove the shear-spring error. The graph already allows polygons, so nothing here blocks them.

### D3 — Mode A is the main route

- An AEM region emits block nodes, `LadrunoAEMInterface2D`/`3D` elements, mass and fixity through the
  existing `node`, `element` and `bc` verbs, plus a non-symmetric system.
- It follows the normal element rules, so Tcl, Python and live runs all work. ADR 0142's deck-only
  rule applies only to Mode F.
- The recorder line always carries `-aemModel`, in 2D too.
- Partitioned runs are refused by name until they are tested.
- Mode F is an explicit reference export, never chosen automatically.

**Registry.** ADR 0142 D8 already admits the `aem` family. This ADR lets it hold one more kind of
member, the AEM region declaration, and adds no registry entry.

**Who owns mass.** Exactly one owner per block:

| Block | Mass comes from |
|---|---|
| 2D | `mass` on the block node |
| 3D, before S1-2a | `mass` on the block node, principal inertia |
| 3D, from S1-2a | `LadrunoRigidBody -blockNode` only; the deck emits no `mass` |

An FE element may not share a block node. P1 showed the estimated time step going 7.9 times
over the limit when a neighbouring element carries the mass.

### D4 — Contract 1 describes the graph, and the recorder checks it

These are fork changes, so they land in the fork first (ADR 0142's rule).

1. **3D faces.** When `NDM = 3`, interfaces carry a face polygon in CSR form, in-plane axes, and two
   spring counts. `FACE_SEGMENTS` stays for 2D.
2. **Agreement check.** With `-aemModel`, the recorder compares block centroids with node coordinates,
   and block pairs with element nodes. A mismatch refuses the run and names the first bad tag. This is
   stronger than a hash, because it checks what OpenSees really built.
3. **Trigger.** The deck emitter writes `<deck stem>.aem.h5` whenever the model has an AEM region. D1's
   stem, overwrite and "together or not at all" rules stand.
4. **Material parameters are provisional.** P4 may add a shear fracture energy and P5 a
   shear-stiffness choice. Neither is frozen until both are decided.

Item 1 adds required data to version 1. `main` has never written a Contract 1 file, but the fork ships
a reader, so the fork decides whether the version number changes.

### D5 — Where FE meets AEM

The user names the boundary once, as a group shared by an AEM region and an FE region.

- **First: a rigid weld.** Each FE node on the boundary is tied to a block with
  `LadrunoKinematicCoupling`.
- **Later: the flexible interface** from ADR 310 S1-4, behind the same declaration.

**One problem must be solved first.** An FE node at the corner of two blocks touches both. Tying it to
both locks the blocks together, and tying it to one makes the weld lopsided. The hybrid test in the
fork avoids this, because one block covers the whole boundary. The slice starts with a tension patch
test across the boundary, and that result chooses the rule.

`g.constraints.kinematic_coupling` cannot be reused as it is: its master is a mesh node, while a block
node exists only once the graph is built.

## Acceptance gates

| Gate | Test |
|---|---|
| G1 | Volume, mass, centroid and inertia match the region to round-off, in 2D and 3D |
| G2 | Elastic strip: effective modulus within 3% of E on every accepted cell type, ν = 0 and 0.2 |
| G3 | Concave, overlapping and sliver cells are refused by name; a near-miss gap is warned |
| G4 | Every bar keeps its full area across each cut, including along mesh lines and through vertices |
| G5 | Supports fix only blocks with a face on the support |
| G6 | Deck, `.aem.h5` and `.ladruno` carry the same tags; a tampered file is refused by the recorder |
| G7 | No node in the deck is free and massless |
| G8 | Mode A and Mode F agree on one small 2D model built from the same graph |
| G9 | 100,000 2D blocks with rebar in under 10 s |

G2 cannot pass on irregular cells until P5 is fixed. At ν = 0.2 with 2G, Delaunay gives 0.969, just
outside 3%, so the threshold needs a second look when P5 is settled.

## Slices

One PR each, base apeGmsh `main` unless noted. The owner merges.

| Slice | Scope | Needs |
|---|---|---|
| **M0** | This ADR | owner |
| **M1** | Block graph and 2D mesher, ported from the prototype: G1, G3, G4, G5, G9 | M0 |
| **M2** | Mode A emission in 2D and `.aem.h5`: G7, tag half of G6. Response catalog rows | M1 |
| **M3** | Mode F reference export: G8 | M2 |
| **F1** (fork) | Contract 1 3D faces and the recorder check: rest of G6 | M0 |
| **M4** | 3D mesher for `hex8` and Mode A emission: G1 to G7 in 3D | M2, F1 |
| **M4b** | `tet4` blocks: G1 to G7 on tetrahedra | M4 |
| **M5** | FE boundary, rigid weld | M2, P1 |
| **S1-2b** | Mass ownership for 3D blocks (ADR 310) | M4, S1-2a |

G2 is reported from M2 and becomes a gate when P5 lands. None of these slices waits for P2 or P3.
ADR 0142's Slice 4 (viewer picking) is independent.

## Owner decisions (2026-12-21)

1. **Mode A is the main route.** Mode F is a reference export only.
2. **Irregular cells are allowed before P5 is fixed,** with the warning in D2, so M1 does not wait.
3. **`hex8` is the first 3D cell,** because frames and walls mesh well with it. `tet4` follows.
4. **Voronoi is decided after P4.**

## Alternatives rejected

- **Port the prototype as it is.** It is 2D only, has one material, and passes its own classes straight
  to the writers.
- **Make `.aem.h5` the model for Mode A as well.** The deck would then hide its nodes and elements, and
  loads, constraints and FE coupling could not refer to them.
- **Let the mesher repair bad cells.** Silent geometry changes are the kind of error this ADR is meant
  to stop.

## Consequences

- One graph replaces two parallel descriptions, so the deck and the file cannot drift by construction,
  and the recorder check catches a hand-edited file.
- apeGmsh gains a mesher to maintain, with its own physics gates.
- `feat/aem-dual-mesh` becomes a source to port from, and can be archived after M4.

## Not decided here

The shear-spring rule (P5), shear cracking (P4), contact between blocks (ADR 310 S1-3), and converting
finite elements to blocks during a run (Stage 2).

## Amendment 1 (2026-12-23) — P5: shear stiffness

**The mesher chooses between G and 2G, face by face.** A rigid block in a sheared grid turns by half the
shear angle, so each face sees half of it and its springs need 2G. In a single row nothing makes the
blocks turn, and G is right. The engine sees two blocks at a time and cannot tell which case it is in.
A user switch would be wrong for a frame, where one-block columns meet a deeper joint.

**Rule.** A face uses 2G if either of its two blocks has two bonded faces more than 45° apart, measured
between their normals whatever the sign. Otherwise it uses G. Faces bonded without shared mesh nodes
count. The design note first asked for a face at more than 45° to *this* one. That leaves the
diagonals of right triangles at G inside a wall, and E 14% low at ν = 0. The rule above contains it and adds
those faces.

**Exactly 45° does not count,** and the code asks for 45.1°. A strip of right triangles has faces exactly
45° apart, so without the tenth, rounding in the mesh coordinates would choose.

**How it travels.** `BlockGraph.interface_grid` holds the choice. The element line carries `-gridShear`, and
`INTERFACES/FLAGS` in Contract 1 adds 4 to the existing 2. `-G` stays the material's G and the engine
doubles it (fork PR nmorabowen/OpenSees#1430). Dowels do not change. It is neither a user option nor a
number to tune. `Blocks.time_step()` counts 2G on the same faces.

**An older fork build refuses it.** It rejects the option by name in a deck and live, and the bits in the
model file. It never runs with half the stiffness. A single row of blocks still runs on such a build.

**G2 is now a gate:** E within 3% at ν = 0 and 6% at ν = 0.2. The `AEM.IRREGULAR_CELLS` warning of D2 is
gone. Measured on the engine as modulus / its material's, on patches of 14 × 14 cells (Voronoi 16 × 16):

| Cells | E_x, E_y at ν = 0 | E_x, E_y at ν = 0.2 | G_xy at ν = 0.2 |
|---|---|---|---|
| squares | 1.000, 1.000 | 1.000, 1.000 | 1.000 |
| distorted quads | 1.019, 1.002 | 1.008, 0.992 | 1.036 |
| right triangles | 1.010, 1.010 | 0.976, 0.976 | 1.068 |
| irregular triangles | 1.028, 1.015 | 0.990, 0.977 | 1.089 |
| equilateral triangles | 1.000, 1.000 | 0.952, 0.951 | 1.092 |
| Voronoi polygons (rule only; the mesher takes no polygons) | 1.009, 1.003 | 0.982, 0.977 | 1.062 |

A squat wall 8 blocks wide and as high sways 0.980 of Timoshenko.

**Known limits, accepted:**

- **A strip one cell wide made of equilateral triangles is about 3.2 times too stiff in shear.** Its
  faces are 60° apart, so it gets 2G: its shear flexibility is 0.3125 of the exact one. G would give 0.625,
  so no choice between the two is right. A strip of squares, which gets G, has 0.833.
- **Courses offset by half a block are too stiff along the course.** The bed joints slip when the wall
  stretches: E_x / E = 1 + 2 G a² / (4 E h²) for blocks of length a and height h, which is 1.25 at ν = 0
  for a = h and 2.0 for a = 2h. With G it is 1.125 and 1.5, so this is not a P5 error.
- **After the crossing faces open,** a grid becomes a set of rows, and 2G is too stiff there.
- **The safe step is 0.62 to 0.80 of the exact limit** `2 / w_max` in the walls measured with three courses
  or more, and 0.94 in a single row.

## Amendment 2 (2026-12-25) — P4: cracking in shear

**`Concrete(principal=True)` turns on the fork's principal-tension criterion (`-principal`, fork PR
nmorabowen/OpenSees#1489). It is off by default,** by owner decision of 2026-12-24. `GfII` comes with it: the
fracture energy in shear, `Gf` when it is left out.

**What it changes.** Without it a face knows only its own tension and shear, and cracks on the straight line
between `ft` and `tau0`. In uniform shear the answer then depends on how the blocks lie. With it a face also
uses the stress of its two blocks, and cracks when their principal tension reaches `ft`. First crack
in uniform shear, blocks of 0.10 m, `ft` = 2.5 MPa, exact answer 2.50 MPa:

| Blocks | `tau0` | Without | `principal=True` |
|---|---|---|---|
| aligned with the load | 3 MPa | 3.00 MPa | 2.50 MPa |
| aligned with the load | 6 MPa | 6.00 MPa | 2.50 MPa |
| at 45° | 3 and 6 MPa | 2.50 MPa | 2.50 MPa |

**Why it is off.** In a shear panel with the values the bridge writes (`tau0` = 3 MPa, residual shear 0.25,
`GfII` = `Gf`), the option changes the peak by −6 to +11 %: 24 pairs of runs, over two block sizes, three
layouts and four ways to load and join the panel. The panels give no reason to turn it on by default. No physical
test has been compared yet, so this is one model against another.

**A warning takes the place of a default.** `AEMShearStrengthWarning` comes once per material when the option is
off and `tau0` is above 1.5 `ft`. It gives the two ways out: `tau0` near `ft`, or `principal=True` where a web in
shear governs.

**How it travels.** The element line ends its concrete options with `-gfII GfII` and `-principal Vi Vj`, the
volumes (area times thickness) of the blocks of nodes i and j. In Contract 1, `INTERFACES/FLAGS` adds 8 with the
dataset `INTERFACES/GF_II`, and 16 for `-principal`. A model that uses neither writes the same deck and
file as before. A build from before either option refuses it by name.

**`AEM.SNAP_BACK` is now the fork's limit,** for both laws and face by face. The bridge knew only tension,
`2 E Gf / ft²`. Since nmorabowen/OpenSees#1473 the fork takes the least over every mix of tension and shear
that can crack the face, so a deck could pass here and be refused there. The concrete of the
examples snaps back from 0.96 m in tension alone, but from 0.67 m in a grid and 0.33 m in a single row. The bridge
uses the fork's formula, sampling and margin of 1e-9, and a live test puts faces on both sides of it.

**Known limits, accepted:**

- **The block stress is that of the last step,** and zero in the first. Apply the load in several steps.
- **Parallel builds refuse `-principal`,** because a block on a partition boundary would miss faces. The bridge
  already refuses partitioned AEM models.
- **`FORK_PIN` does not have the option yet,** so the nightly fork lane skips its tests. (No longer true since
  2027-01-02: see the note under Context.)
