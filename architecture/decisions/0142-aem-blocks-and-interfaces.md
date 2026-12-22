# ADR 0142 — AEM in apeGmsh: the block-interface set beside the deck, AEM results in `.ladruno`, and a unified three.js viewer layer

**Status:** Accepted (2026-12-14; ratified by the owner on #3368). Merging the PR that flips this Status (`human-gate`) is the acceptance. The pointers in ADRs 0112, 0023, 0113, and 0138 land with it (ADR 0121 D5).

**Owner:** nmora

**Program:** Applied Element Method (AEM) across the Ladruno OpenSees fork (`applied_element_method`, Mode-A `LadrunoAEMInterface2D`/`3D` and Mode-F `LadrunoAEMPattern`/`3D`) and `apeGmsh` (`feat/aem-dual-mesh`). The fork's executable spec `Ladruno_scripts/ladruno_recorder_tests/ladruno_format.py` and `tests/aem_contracts.py` define both file contracts field by field.

**Amends** [ADR 0112](0112-files-are-the-model-and-a-read-only-app.md) D1 (one more artifact, D1 here). **Departs** from ADR 0112 D2's per-zone version keys and from ADRs 0023 and 0113 for that artifact's integer version key (D1). **Will amend** [ADR 0138](0138-apegmshviewer-selection.md) D1 when AEM block and interface picking lands (D5, Slice 4). **Builds on** ADRs 0114, 0116, 0121, 0122, 0127, 0130, 0131, 0132, 0134, 0137, 0138 and the charter's P3, P4 and P9. **Supersedes** nothing.

## Context

The Ladruno fork has added a dual-mode Applied Element Method (AEM) capability for progressive-collapse and discrete-cracking analysis of reinforced-concrete and masonry structures in 2D and 3D $SE(3)$:

- **Mode A (implicit/hybrid FE elements):** `LadrunoAEMInterface2D` (`ELE_TAG_LadrunoAEMInterface2D = 33027`) and `LadrunoAEMInterface3D` (`ELE_TAG_LadrunoAEMInterface3D = 33028`) — standard 2-node OpenSees elements joining rigid-block centroid nodes via distributed face and rebar springs.
- **Mode F (explicit collapse engine):** `LadrunoAEMPattern` (`PATTERN_TAG_LadrunoAEM = 33028`) and `LadrunoAEMPattern3D` (`PATTERN_TAG_LadrunoAEM3D = 33029`) — `LoadPattern`-hosted explicit engines driven by the `aem …` command family with Velocity-Verlet (2D) / 5-stage symplectic McLachlan–Reich Lie-Verlet on $T^*SE(3)$ (3D), exact 2D/3D SAT contact manifolds, and continuous crushed-hinge barriers.

Like MPM ([ADR 0134](0134-mpm-particles.md)), the work splits cleanly along the charter boundary:

- `apeGmsh` owns geometry, dual-mesh extraction from `FEMData`, rebar intersection, deck emission, reading results, and three.js visualization;
- the fork owns the rigid-body/spring mechanics, contact solver, and file formats.

Two fork-owned HDF5 contracts cross the boundary:

- **Contract 1, the AEM model file (`<deck stem>.aem.h5`)** (`apeGmsh` → fork). Carries rigid-block centroids, exact shoelace/polyhedral mass and inertia, local vertices, fixities, contact properties, dual interface face segments/quads, spring counts, concrete fracture parameters (including Ibrahimbegovic §8.4 $G_f$ and physical separation jump $w_{\text{sep}}$), and rebar spring geometry/materials. Read by `aem model -file {path}`.
- **Contract 2, AEM results inside `.ladruno`** (fork → `apeGmsh`). Additive groups inside `MODEL_STAGE[*]`: `MODEL/AEM_BLOCKS`, `MODEL/AEM_INTERFACES`, `RESULTS/ON_AEM_BLOCKS`, and `RESULTS/ON_AEM_INTERFACES`. `FORMAT_VERSION` stays `1` and `FORMAT_MINOR_VERSION` becomes `3` (with planned additive minor `4` for rich collapse diagnostics in D6).

A working prototype already lives on `feat/aem-dual-mesh` (rebased onto `origin/main` at `fe5936820`; conflicts resolved in `316285b0e`), proving 2D and 3D end-to-end runs. However, that prototype sits *beside* the library rather than *in* it: it uses a parallel `Results.from_aem` / `AEMResults2D` API, duplicates HDF5 open/SWMR helpers, bypasses `Results.energy()`, puts viewer state inside `ResultsStage.aem` with a `standaloneAem` bypass, ignores `s.deform.scale`, draws fixed theme colors instead of the contour ramp, clashes with `main`'s Cracks card, and emits scripts from string templates rather than `apeSees`.

This ADR aligns AEM with `apeGmsh`'s architecture by following [ADR 0134](0134-mpm-particles.md) (MPM particles), [ADR 0137](0137-apegmshviewer-large-models-and-tool-hosting.md) (viewer tool hosting), and [ADR 0138](0138-apegmshviewer-selection.md) (viewer selection) step by step.

## Decision

### D1 — The deck emitter writes the AEM model file beside the deck it emits

Mirroring ADR 0134 D1, there is one rule for stem, folder, deck path, overwrites, and pairing:

- **Who writes it.** Every deck emitter of `apeSees` (`tcl(path)`, `py(path)`, and any other deck emitter) writes `<deck stem>.aem.h5` **next to the deck it emits**, in the same call, whenever the model declares Mode-F AEM bodies. Emitting `ops.tcl("runs/portal.tcl")` writes `runs/portal.aem.h5`.
- **What the deck says.** Each deck emitter generates the `aem model -file …` line anchored to the deck's own folder so the deck and `.aem.h5` move together regardless of working directory:
  - Tcl: `aem model -file [file join [file dirname [info script]] {portal.aem.h5}]`
  - Python: `os.path.join(os.path.dirname(os.path.abspath(__file__)), "portal.aem.h5")`
- **Not an archive row.** The `-file` line depends on the deck's stem and stays out of `/opensees/commands` and `model_hash`. The archive stores the AEM declarations as `command()` rows (D2, D8), so replay reproduces the model content under a fresh `SET_ID`.
- **Stem rule.** The file's stem is the deck's stem, and it pairs with `model.h5` only when the deck stem equals the model stem (`portal.h5` + `portal.aem.h5` + `portal.ladruno`). Pairing is by stem only; a `.aem.h5` at another stem opens without a model under the existing "no model is open" banner.
- **Overwrites: a rule of its own.** Like `.particles.h5`, `src/apeGmsh/_artifact_policy.py` does not govern Contract 1 because it lacks `/meta` zone keys. The emitter overwrites an existing `<deck stem>.aem.h5` **only** when that file carries `FORMAT == "ladruno-aem-model"` and `GENERATOR == "apeGmsh"`. Any other file at that path refuses the emit by name, and **no deck is written** when the `.aem.h5` is refused ("together or not at all").
- **Serial only, deck-only for Mode F.** Mode-F `aem` is serial in v1; partitioned or per-rank emits (`per_rank=True`) and the live path refuse models declaring Mode-F AEM bodies by name (ADR 0121 D2). Mode-A elements (`LadrunoAEMInterface2D`/`3D`) are ordinary OpenSees elements and follow the standard element rules, including the non-symmetric solver allow-list.
- **Provenance and `SET_ID`.** Contract 1 carries a `PROVENANCE` group (`session_id`, `apegmsh_version`, `apegmsh_commit`, `fem_hash`, `model_hash` taken from in-memory lineage at emit) and a root `SET_ID` (uuid4). The fork copies `SET_ID` into Contract 2 (`MODEL/AEM_BLOCKS@SOURCE_SET_ID`, D6).
- **2D thickness rule (explicit contract rule).** For `NDM = 2`, Contract 1 carries per-block `BLOCKS/THICKNESS > 0` alongside root `PLANE_STRAIN_THICKNESS` (the model's nominal thickness). Every dual interface `(bi, bj)` and block-to-block contact pair uses the conservative shared-section width $T_{ij} = \min(t_i, t_j)$ identically in both Mode A (`LadrunoAEMInterface2D` element thickness) and Mode F (`LadrunoAEMPattern::addInterface` and `ContactEngine2D`); block-to-ground contact uses $t_i$. Three-dimensional (`NDM = 3`) models carry full polyhedral face areas and omit 2D thickness.
- **ADR 0112 amendment.** Adds one row to ADR 0112 D1's artifact table: "AEM block-interface model, at deck emit, `<deck stem>.aem.h5`, new".
- **Version-key exception.** Recorded explicitly as in ADR 0134 D1: Contract 1 departs from ADR 0112 D2's per-zone version keys and from ADRs 0023 and 0113's semver floors. It carries an **integer** `FORMAT_VERSION` owned by the fork; `apeGmsh` gates on the exact integer `(1,)` with no floor, shim ledger, or schema corpus.
- **Viewer pairing (`apeGmshViewer/src/main/pairing.ts`).**
  - `SUFFIXES` matches `.aem.h5` case-insensitively and **before** `.h5`, so `portal.aem.h5` is never misclassified as a model with stem `portal.aem`.
  - `Kind` gains `"aem"`, and `OpenSet` / `Candidates` gain an `aem: string | null` slot.
  - `classify`'s refusal message lists `<stem>.aem.h5`.
  - `<stem>.aem.h5` pairs by stem with `<stem>.ladruno` and `<stem>.h5` and can be previewed before a run using the same block/interface layer (D5).

### D2 — Dual-mesh extraction runs on `FEMData` alone (charter P3 and P9)

Dual-mesh extraction (converting continuum FE cells into rigid AEM blocks, shared/clipped dual interface faces, and rebar face crossings) runs purely on `FEMData` in numpy/Python with **no `gmsh` import**:

- **Supported cell families & 2D thickness.** 2D `tri3` and `quad4` in v1 (exact shoelace centroid, area, mass, $I_z$, outward normals, group-to-block projection, per-block thickness with D1's $T_{ij} = \min(t_i, t_j)$ interface rule across both Mode A and Mode F); 3D `tet4` and `hex8` follow under the same API once the 3D dual-mesher lands. Unsupported cell families are refused loudly by name.
- **Non-conforming boundaries.** `bond_nonconforming: bool = True` clips collinear hanging-node / T-junction boundary edges; exact full-overlap duplicate-node coincident faces emit `AEM.DUPLICATE_NODE_BOND` (`UserWarning`) so accidental bonding across an intentional pre-crack is never silent, and `bond_nonconforming=False` bonds only topologically shared facets.
- **Rebar intersections.** Rebar polylines deduplicate per `(bar_id, face)` by Euclidean proximity (`pt_tol = 1e-7 * max(max_face_len, 1.0)`) so hairpins, U-bars, and stirrups keep every distinct crossing while collinear segmented joints never double-count area; vertex hits resolve deterministically; `AEM.REBAR_NO_HIT` aggregates per `bar_id`; `AEM.ISLAND_BLOCK` and `AEM.NON_MANIFOLD_EDGE` report topology anomalies.
- **Units and materials.** No free unit strings and no raw untyped material dicts in the bridge API: units come from `apeGmsh.units` (`UNIT_SYSTEM`, `UNIT_LENGTH`, `UNIT_FORCE`, `UNIT_TIME`), and materials are declared by label and resolved at emit (charter P4).
- **Reproducible from `model.h5`.** The archive holds the neutral `FEMData` mesh and the bridge's AEM declarations as `command()` rows, so re-emitting from `model.h5` reproduces the `.aem.h5` content under a new `SET_ID`.

### D3 — AEM results are `.ladruno` AEM groups, read through `Results.from_ladruno` at `FORMAT_MINOR_VERSION >= 3`

ADRs 0122 and 0131 stand: `apeGmsh` reads one canonical results format with no parallel results handle and no native AEM writer.

- `LADRUNO_SUPPORTED_FORMAT_VERSIONS` stays `(1,)` in Python and TypeScript. `FORMAT_MINOR_VERSION_AEM = 3` admits the current AEM groups (`MODEL/AEM_BLOCKS`, `MODEL/AEM_INTERFACES`, `RESULTS/ON_AEM_BLOCKS`, `RESULTS/ON_AEM_INTERFACES`); planned minor `4` adds the rich collapse diagnostics of D6.
- **Unified reader (`src/apeGmsh/results/readers/_ladruno_aem.py`).** Mirrors `_ladruno_particles.py`:
  - opens files through `_ladruno_open.open_ladruno` (zero duplicated SWMR/attribute plumbing);
  - probes every optional HDF5 child with `name in group`, never `.get(...)`, and extends `tests/test_results_mpco_get_hazard.py` (or a sibling AST guard) to scan `_ladruno_aem.py`;
  - accepts the fork's attribute encodings (1-element arrays, fixed-length `NULLTERM` strings, absent empty strings) and int64 ids within `±(2**53 - 1)`;
  - reads outputs lazily by hyperslab (`STEP` and output index, never keyed by `TIME`);
  - lets `Results.from_ladruno` open pure-AEM `.ladruno` files (`EMPTY_PARTITION = 1`, zero-length `MODEL/NODES`) without requiring `model_h5=`;
  - refuses part files (`<stem>.part-<N>.ladruno`) carrying AEM groups by name (serial v1 driver).
- **Rotation convention (explicit contract rule).** In 3D (`SPATIAL_DIM = 3`), `RESULTS/ON_AEM_BLOCKS/DISPLACEMENT[:, :, 3:6]` stores the total spatial rotation vector $\boldsymbol{\theta} = \operatorname{Log}(\mathbf{R}) \in \mathbb{R}^3$ measured from each block's initial reference pose $\mathbf{q}_0 = \mathbf{I}$ (`LOCAL_VERTICES` in initial world orientation). Readers and viewers reconstruct $\mathbf{R} = \exp([\boldsymbol{\theta}]_\times)$ per frame and **must never linearly interpolate $\operatorname{Log}(\mathbf{R})$ across frames** (branch cut at $\|\boldsymbol{\theta}\| = \pi$).
- **Retirement of parallel prototype API.** `Results.from_aem`, `LadrunoReader.read_aem`, and `AEMResults2D` are retired in Slice 2, keeping a thin deprecation shim (emitting `DeprecationWarning` and delegating to `Results.from_ladruno(...).aem`) for one release.
- **Evidence fixtures.** Slice 2 vendors fork-generated 2D and 3D `.ladruno` fixtures under `tests/fixtures/aem/fork_<sha>/` (with recorded fork SHA and `ladruno_format.validate()` proof), eliminating synthetic-only test coverage.

### D4 — AEM result ontology (`results.aem` and `Results.energy()`)

AEM blocks and dual interfaces are neither FE nodes nor FE elements: blocks carry 3-DOF (2D) or 6-DOF $SE(3)$ (3D) rigid poses with arbitrary polygon/polyhedron local vertices, and interfaces sit on dual pairs `(bi, bj)` that crack, crush, and separate.

- **Result levels (`src/apeGmsh/results/readers/_protocol.py`).** Add two enum members:
  - `ResultLevel.AEM_BLOCKS = "aem_blocks"`
  - `ResultLevel.AEM_INTERFACES = "aem_interfaces"`
- **Slabs (`src/apeGmsh/results/_slabs.py`).** Add dense hyperslab-backed `AemBlockSlab(component, values, block_ids, steps, time)` and `AemInterfaceSlab(component, values, interface_ids, block_pairs, steps, time)` with `.output(k)` and `.item()` (ADR 0115 D3).
- **Composite (`src/apeGmsh/results/_aem.py`, attached on `Results` as `results.aem`).** Dimension-neutral across 2D and 3D; does not mix in `_SelectionMixin`:
  - `results.aem.stages()`, `results.aem.blocks.registry()`, `results.aem.interfaces.registry()`;
  - `results.aem.blocks.get(component=..., ids=..., time=..., step=..., stage=...)` — reads stored fields (`DISPLACEMENT`, `VELOCITY`, and minor-4 `ACTIVE`) plus derived scalars (`|u|`, `ux`/`uy`/`uz`, `|rot|`, `|v|`, exact rigid-body `KE` $= \frac{1}{2}m\|\mathbf{v}\|^2 + \frac{1}{2}\boldsymbol{\omega}^T\mathbf{I}_s\boldsymbol{\omega}$, and `is_debris` — detached debris, `True` iff the block has at least one touching interface and all of them are separated);
  - `results.aem.interfaces.get(component=..., ids=..., time=..., step=..., stage=...)` — reads `DAMAGE`, `SEPARATED`, and minor-4 `CRACK_WIDTH`, `FORCE`, `STATE_CODE`;
  - `results.aem.deformed_vertices(step)` (exact 2D rotation or 3D Rodrigues $\exp([\boldsymbol{\theta}]_\times)$) and `results.aem.debris_counts()`.
- **Unified energy balance (`Results.energy()` and `results.plot.energy`).**
  - On minor-4 files carrying `RESULTS/ON_DOMAIN/energyBalance` (D6), `Results.energy()` and `results.plot.energy` read the canonical `KE / IE / DW / ULW / RES / ERR` channel directly with zero special casing.
  - On minor-3 files carrying `RESULTS/ON_AEM_BLOCKS/ENERGY` (`kinetic,internal,gravityWork,contactWork`) **and** `ENERGY_BALANCE` (`dampingWork,removedEnergy,initialKE,residual`), `Results.energy()` maps them column-by-column onto the canonical `EnergyBalanceRecorder` schema (preserving AEM-specific terms as extra columns), retiring the parallel `energy_history()` method:
    - `KE` = `ENERGY[:, 0]` (`kinetic`);
    - `IE` = `ENERGY[:, 1] + ENERGY[:, 3]` (`internal + contactWork`);
    - `DW` = `ENERGY_BALANCE[:, 0]` (`dampingWork`);
    - `ULW` = `ENERGY[:, 2] + ENERGY_BALANCE[:, 2]` (`gravityWork + initialKE`);
    - `RES` = `ULW - (KE + IE + DW + removed_energy)` $= -\text{\texttt{ENERGY\_BALANCE[:, 3]}}$ (`-residual`, matching `EnergyBalanceRecorder`'s `ULW - (KE + IE + DW)` sign convention);
    - `ERR` = `100.0 * RES / E_ref` where `E_ref` is the running maximum of `|KE| + |IE| + |DW| + |ULW|` (`0.0` when `E_ref == 0`);
    - preserved extra columns: `contact_work` (`ENERGY[:, 3]`), `removed_energy` (`ENERGY_BALANCE[:, 1]`), `initial_ke` (`ENERGY_BALANCE[:, 2]`).
  - **Minor-3 closure limitation.** In minor 3, the fork's `removedEnergy` counts the removed block's kinetic energy only (excluding stored elastic energy of removed interfaces/blocks). Minor-3 `RES`/`ERR` therefore closes only on runs with `removed_energy == 0`; runs that call `aem removeBlock` do **not** close `ERR` until minor 4 fixes `removedEnergy_` and emits `RESULTS/ON_DOMAIN/energyBalance` (D6). Older minor-3 files lacking `ENERGY_BALANCE` raise `ValueError` on `Results.energy()` (use `results.aem.energy()` for the raw 4-column table).

### D5 — Unified three.js viewer layer in `apeGmshViewer`

ADRs 0112 D8, 0116, 0137, and 0138 govern the viewer. Frozen Qt/PyVista desktop viewers receive nothing.

- **Top-level state slice (`s.aem`).** Replace the prototype's `ResultsStage.aem`, `visibility.showAemInterfaces`, effects-side `Map` cache, and `standaloneAem` bypass in `withPhase` with a dedicated `s.aem` state slice and typed events (mirroring `s.particles`), integrating AEM stages cleanly into `state/playback.ts` and the phase axis.
- **Block contouring & scale chrome.** Draw 2D extruded polygons and 3D polyhedra in `renderer/aem.ts` using persistent pre-allocated GPU buffers updated in place per step (ADR 0137 D7). Colour blocks by any block scalar (`|u|`, component, rotation, `|v|`, `KE`, or `is_debris` detached-debris highlight) through the shared contour ramp (`sampleCmap`, `NO_DATA_RGB`), legend, and scale chrome (`panels/particleScale.ts` pattern), rather than fixed theme colors.
- **Deformation scale honoured (fixes V9).** Honour `s.deform.scale` on pure-AEM stages (default `1.0`, user-adjustable) because pre-collapse AEM displacements are small and require amplification during elastic/cracking stages. Block translations and interface offsets scale linearly, and 3D rotations apply `scale` **before** the exponential — $\mathbf{R}(\text{scale}) = \exp([\text{scale} \cdot \boldsymbol{\theta}]_\times)$ — matching D3's $\operatorname{Log}(\mathbf{R})$ contract and never scaling the rotation matrix itself.
- **Unified Cracks card (fixes V10).** Retire the prototype's separate `Cracks / Interfaces` toggle. Extend `panels/cracks.ts` (`#cracks`) so the single Cracks card serves smeared-crack Gauss discs, layered-shell crack traces, **and** AEM interface crack ribbons/quads, with a field selector (`damage`, and minor-4 `crackWidth` / `stateCode`), threshold keep-rule, and shared colormap ramp.
- **Picking and tools (Slice 4; amends ADR 0138 D1).**
  - Add two target kinds to ADR 0138 D1 when Slice 4 lands: `aemBlock` (address: block `id`) and `aemInterface` (address: interface `id`, carrying `(bi, bj)`), rendered into the existing 24-bit ID-image pass (ADR 0138 D5).
  - Picking an `aemBlock` feeds `u`/`v`/rotation/`KE` history into `tools/history.ts`; picking an `aemInterface` feeds `damage` (and minor-4 `crackWidth`/force) history into `tools/history.ts`.
  - Surface energy balance closure (`Results.energy()` schema, noting the minor-3 removed-energy caveat from D4), active contact count, and `is_debris` (detached debris) count through ADR 0137 light tools/readouts (no longer fetched and discarded).
- **Evidence gates.** Each viewer slice adds a measured row to `apeGmshViewer/MEASUREMENTS.md` (1k and 10k blocks, 2D and 3D: time to first frame, scrub FPS, memory) and attaches `apegmsh-viewers-visual-check` reference and candidate stills for owner sign-off (ADR 0112 D7).

### D6 — Planned Contract 2 Minor-4 Additions (Fork PR first, Slice 5)

Minor `3` animates a collapse (`DISPLACEMENT`, `VELOCITY`, `ENERGY`, `ENERGY_BALANCE`, `ACTIVE_CONTACTS`, `DAMAGE`, `SEPARATED`, `FACE_QUADS`). Turning "it animates" into "it explains the collapse" requires one additive fork PR bumping `FORMAT_MINOR_VERSION` from `3` to `4` (keeping `FORMAT_VERSION = 1`):

- **Provenance and units:** `MODEL/AEM_BLOCKS@SOURCE_SET_ID` (copied from Contract 1 `SET_ID`), plus `UNIT_SYSTEM`, `UNIT_LENGTH`, `UNIT_FORCE`, `UNIT_TIME`.
- **Blocks:** `RESULTS/ON_AEM_BLOCKS/ACTIVE` `(T, nb)` `uint8` (`1 = active`, `0 = removed` via `aem removeBlock`), so removed blocks are hidden/distinguished cleanly without rebuilding the model.
- **Interfaces:**
  - `CRACK_WIDTH` `(T, ni)` `float64` (max normal crack opening per interface, matching Mode-A `crackWidth`);
  - `FORCE` `(T, ni, 3)` in 2D / `(T, ni, 6)` in 3D `float64` (resultant normal, shear, and moment on face);
  - `STATE_CODE` `(T, ni)` `uint8` (`0=intact, 1=cracked, 2=cut, 3=crushed, 4=separated`) for categorical legend swatches.
- **Rebars (`MODEL/AEM_REBARS` + `RESULTS/ON_AEM_REBARS`):** bar anchor points, directions, areas, and per-step `STRAIN`, `STRESS`, `STATE_CODE` (`0=elastic, 1=yielded, 2=ruptured`) — drawn via the Springs card `ArrowLayer` (`renderer/springs.ts`).
- **Contacts (`RESULTS/ON_AEM_CONTACTS`):** ragged CSR `(OFFSETS, POINTS, FORCE)` for active contact force glyphs via `ArrowLayer`.
- **Domain energy (`RESULTS/ON_DOMAIN/energyBalance`):** canonical `KE / IE / DW / ULW / RES / ERR` (plus contact work and removed energy) so `Results.energy()` and `results.plot.energy` consume AEM runs natively.

Minor-3 readers remain supported alongside minor 4 (absent minor-4 datasets simply hide the corresponding fields/glyphs).

### D7 — Bridge primitives, Mode-A catalog, and fork pin (`ADR 0121 D4`)

- **Mode-A response catalog.** `LadrunoAEMInterface2D` (`33027`) and `LadrunoAEMInterface3D` (`33028`) gain rows in `src/apeGmsh/opensees/_response_catalog.py` for `force`, `damage`, `separated`, `crackWidth` (and `rotation` in 3D). This has no Mode-F dependency and may ship as an independent small PR.
- **Mode-F `apeSees` primitives.** Added only when both hold:
  1. the fork's AEM PR has merged into `ladruno`;
  2. `FORK_PIN` names a fork release containing it, with all four keys bumped together.
- Each fork-only member carries the `ladruno_fork` marker, a stock refusal naming the fork, a warrant-row test, and a row in `docs/concepts/backend-capabilities.md`. Members remain Inventory until their warrant-row tests pass (not skip) in the nightly `live-fork` lane.
- Mode-F is deck-only (D1); paths in emitted Tcl are brace-quoted.

### D8 — Exactly two registry entries (`ADR 0121 D4`)

When accepted, this ADR admits **exactly** these two census entries, and no others:

```python
ADMITTED["primitive families"]["aem"] = "0142"
ADMITTED["emitter verb families"]["aem"] = "0142"
```

Following [ADR 0127](0127-modal-basis-primitive-family.md) and [ADR 0134](0134-mpm-particles.md) D8:

- **Base class:** `apeGmsh.opensees._internal.types.AEM(Primitive)`.
- **Allocator kind:** `aem` row in `apesees._KIND_BY_FAMILY` (checked by `tests/opensees/contract/test_verbs_lock.py`).
- **Family line:** `Family("aem", AEM, …:ALL_AEM)` in `tests/families.py`.
- **Verb family:** `"aem"` in `emitter/verbs.py::FAMILIES`.
- **Parity test:** command-line parity test across emitters, matching MPM's chain-M parity pattern.

Members are bridge declarations emitting `command()` rows stored in `model.h5` (ADR 0114). The bridge slice (Slice 6) may add members named after the fork's `aem` sub-commands only; any additional registry entry requires a new ADR.

## Implementation Order (One PR per Slice, Base `main`)

| Slice | Scope | Fork dependency |
|---|---|---|
| **1 — ADR 0142** | Ratify this ADR only (`human-gate` PR on an ADR-only branch from `main`). The rebased prototype on `feat/aem-dual-mesh` (`316285b0e`) stays unmerged as the porting source for Slices 2–4 so the retired parallel API never enters `main`. | None |
| **2 — Python reader** | Add `_ladruno_aem.py`, `_aem.py`, `AemBlockSlab`/`AemInterfaceSlab`, `ResultLevel.AEM_BLOCKS`/`AEM_INTERFACES`; open AEM files via `Results.from_ladruno` → `results.aem` and route energy through `Results.energy()`; deprecate `from_aem`/`AEMResults2D` with a 1-release shim; vendor fork fixtures with SHA, extend get-hazard AST guard, add docs page, `changelog.d` fragment, and skill update. | None (uses minor 3) |
| **3 — Viewer: contour & crack map** | Move viewer state to `s.aem` slice (no `standaloneAem` bypass); colour blocks via contour ramp/legend/scale chrome; honour `s.deform.scale` (including $\exp([\text{scale}\cdot\boldsymbol{\theta}]_\times)$); fold AEM interfaces into unified Cracks card (`panels/cracks.ts`); add `MEASUREMENTS.md` row and visual-check stills. | None (uses minor 3) |
| **4 — Viewer: picking & tools** | Amend ADR 0138 D1 for `aemBlock` and `aemInterface` targets (24-bit ID-image pass); wire `tools/history.ts`, energy balance tool, and `is_debris` (detached debris) highlighting/counts. | None (uses minor 3) |
| **5 — Contract 2 minor 4** | Fork PR first (per-interface crack width, force, state code; rebar state; contact forces; `ACTIVE` mask; complete `removedEnergy_` + `ON_DOMAIN/energyBalance`; `SOURCE_SET_ID`); then `apeGmsh` reader bump + Springs-card `ArrowLayer` glyphs + categorical crack-state swatches. | Fork PR → `ladruno` |
| **6 — Bridge & catalog** | Ship Mode-A `_response_catalog.py` rows (independent small PR); add `apeSees` `aem` primitives (D7/D8) retiring the prototype `emit_mode_f_script` helper (including its `model_h5_path` alias), `apeGmsh.units`, provenance overwrite rule, `.aem.h5` pairing in `pairing.ts`, paired FE + AEM phase-axis synchronization (see 2026-12-14 amendment), and `FORK_PIN` bump. | Fork release pin |

Slices 2–4 need nothing from the fork and can execute immediately after Slice 1 ratification.

## Consequences

- `Results.from_ladruno` becomes the sole entry point for FE, MPM, and AEM runs; `Results.energy()` and `results.plot.energy` close collapse energy balances uniformly across solvers.
- Mode-F decks write a sibling `<deck stem>.aem.h5` file governed by D1's explicit provenance overwrite rule, paired by stem in `apeGmshViewer`.
- `apeGmshViewer` has one Cracks card, one contour ramp/legend/scale pipeline, one deformation scale, one selection architecture, and one tool host across FE, MPM, and AEM.
- The fork owns Contract 1 and Contract 2; contract extensions (such as minor 4 in Slice 5) land in the fork first, matching ADR 0122 D4 and ADR 0134.
- `apeGmsh`'s frozen Qt/PyVista desktop viewers remain untouched.

## Alternatives Rejected

- **Keeping the parallel `Results.from_aem` / `AEMResults2D` API and `ResultsStage.aem` viewer bypass.** Splits users and maintenance across two HDF5 open paths, two energy schemas, two crack UI controls, and a phase-axis bypass that breaks stage-aware playback.
- **Storing AEM blocks/interfaces in `model.h5` as a new `/aem` zone.** Couples the fork's C++ reader to `apeGmsh`'s per-zone semver layout and ADR 0112's no-int64 policy, and bloats `model.h5` for every FE-only run (same rejection as ADR 0134).
- **Bumping `.ladruno` `FORMAT_VERSION` to 2.** Would make new fork files unreadable by existing `apeGmsh` installations that gate on `(1,)`; additive minor bumps (`3`, then `4`) preserve compatibility.
- **Emitting Mode-F blocks/interfaces as raw Tcl/Python script commands instead of Contract 1 HDF5.** Unusable for multi-thousand-block 3D meshes and duplicates mesh validation across emitters.
- **Allowing Mode-F live execution or free unit strings.** Contradicts ADR 0121 D2 (emission is the official path) and `apeGmsh.units` consistency guarantees.
- **Interpolating 3D `Log(R)` linearly between steps in the viewer.** Breaks at $\|\boldsymbol{\theta}\| = \pi$ branch cuts; frames reconstruct $\mathbf{R} = \exp([\boldsymbol{\theta}]_\times)$ directly.

## References

- Fork contracts & implementation (`nmorabowen/OpenSees`, branch `applied_element_method`):
  - `Ladruno_scripts/ladruno_recorder_tests/ladruno_format.py` (`FORMAT_MINOR_VERSION_AEM = 3`, `_validate_aem`);
  - `tests/aem_contracts.py` (Contract 1 & Contract 2 executable validator);
  - `SRC/domain/pattern/ladrunoAEM/LadrunoAEMIO.{h,cpp}`;
  - `SRC/element/ladrunoAEM/LadrunoAEMInterface{2D,3D}.{h,cpp}`;
  - `SRC/domain/pattern/ladrunoAEM/LadrunoAEMPattern{,3D}.{h,cpp}`.
- `apeGmsh` ADRs:
  - [ADR 0112](0112-files-are-the-model-and-a-read-only-app.md);
  - [ADR 0114](0114-the-archive-is-the-program.md);
  - [ADR 0116](0116-render-technologies.md);
  - [ADR 0121](0121-charter-v2-b-with-amendments.md);
  - [ADR 0122](0122-ladruno-canonical-results-format.md);
  - [ADR 0127](0127-modal-basis-primitive-family.md);
  - [ADR 0130](0130-states-quantities-and-the-user-results-file.md);
  - [ADR 0131](0131-all-in-ladruno.md);
  - [ADR 0132](0132-workspace-file-and-variants-manifest.md);
  - [ADR 0134](0134-mpm-particles.md) (primary structural template);
  - [ADR 0137](0137-apegmshviewer-large-models-and-tool-hosting.md);
  - [ADR 0138](0138-apegmshviewer-selection.md);
  - ADRs 0023 and 0113 (semver floors excepted by D1).
- `apeGmsh` code:
  - `src/apeGmsh/results/readers/_ladruno_particles.py`, `_ladruno_open.py`, `_protocol.py`;
  - `src/apeGmsh/results/_particles.py`, `_slabs.py`, `Results.py`;
  - `src/apeGmsh/opensees/_response_catalog.py`;
  - `apeGmshViewer/src/main/pairing.ts`;
  - `apeGmshViewer/src/panels/cracks.ts`, `panels/particleScale.ts`;
  - `apeGmshViewer/src/renderer/particles.ts`, `renderer/springs.ts`;
  - `apeGmshViewer/src/tools/history.ts`.

## Amendment — 2026-12-14 (Slice 3)

D5's top-level state slice (`s.aem`) integrates **standalone** AEM stages into `state/playback.ts` and `#phase` in Slice 3. Paired FE + AEM phase-axis synchronization (stepping a `.ladruno` stage that carries both FE nodal/element results and AEM blocks/interfaces on a single unified phase axis) moves to **Slice 6**, when paired `.aem.h5` / hybrid FE + AEM fixtures exist to verify it end to end. All other D5 requirements (plain-data `s.aem` slice, persistent GPU buffers, contour ramp and `#aem-scale`, scale-before-exponential deformation, and unified `#cracks` card) remain unchanged in Slice 3.

## Amendment — 2026-12-15 (Slice 5 — Widened Contract 2 Minor 4)

Following the owner's 2026-12-15 roadmap decisions (AEM goes Domain-native; Mode F is frozen at minor `3` as the pure-AEM collapse oracle and fast path; Contract 2 minor `4` is widened before it is built and is written **only** by `LadrunoRecorder`), **D1, D3, D4, D6, and the Slice 5 scope** are amended additively below. No accepted text above is altered. The fork-side executable contract companion is `Ladruno_implementation/aem_contracts_v1_minor4.md` (with `Ladruno_scripts/ladruno_recorder_tests/ladruno_format.py` and `tests/aem_contracts.py` as its executable validators).

### A1 — Domain-native home, Mode F freeze at minor `3`, and `LadrunoRecorder` as the sole minor-4 writer

- AEM's long-term architecture is **Domain-native**: blocks are Domain `Node`s, interfaces and contact are `Element`s, and the OpenSees `Analysis` owns every DOF.
- **Mode F (`LadrunoAEMPattern` / `LadrunoAEMPattern3D` / `LadrunoAEMIO::AEMWriter`) stays at Contract 2 minor `3`.** It keeps writing exactly what it writes today, plus the R4-9 `removedEnergy_` bug fix (A4) and Contract 1 `<i4`/`SET_ID` input reading (A2). Mode F receives no minor-4 output writer and no hybrid, adaptive-conversion, or FDEM features. Mode F `sendSelf` remains deferred.
- **Contract 2 minor `4` is written exclusively by `LadrunoRecorder`** for Domain-native (Mode A) and mixed FE+AEM runs. Pure FE runs without `-active` keep `FORMAT_MINOR_VERSION = 1` and remain byte-identical. Parity compares Mode F minor `3` with Mode A minor `4` through the readers.

### A2 — Shared `int32` Domain node-tag identity (required; reconciles Contract 1 and Contract 2)

- **One ID space.** A block's ID **is** its OpenSees Domain `Node` tag in the `int32` space shared with `MODEL/NODES/ID` (`<i4`, strictly increasing, `0 <= id <= 2^31 - 1`). An interface's ID **is** its Domain `Element` tag (`<i4`, strictly increasing, `0 <= id <= 2^31 - 1`). In `LadrunoRecorder`, both hold **by construction** from the Domain's `Node`s and `LadrunoAEMInterface2D`/`3D` `Element`s.
- **Contract 1 reconciliation (`<deck stem>.aem.h5`, `FORMAT_VERSION = 1`).** Neither `ladruno` nor `apeGmsh main` has shipped Contract 1 yet, so Contract 1 is reconciled at `FORMAT_VERSION = 1` before first ship:
  - `BLOCKS/ID`: `<i4` `(nb,)` (Domain node tags, strictly increasing, `0 <= id <= 2^31 - 1`; replaces `<i8`).
  - `INTERFACES/BLOCK_PAIRS`: `<i4` `(ni, 2)` (0-based positional indices `[bi, bj]` into `BLOCKS`, `0 <= bi, bj < nb`, `bi != bj`; replaces `<i8`).
  - `INTERFACES/ID` *(optional)*: `<i4` `(ni,)` (Domain element tags, strictly increasing, `>= 0`; defaults to `0..ni-1` when absent).
  - `INTERFACES/REBARS/IFACE_IDX`: `<i4` `(nr,)` (0-based index into `INTERFACES`; replaces `<i8`).
  - `BLOCKS/VERTEX_OFFSETS` stays `<i8` `(nb + 1,)` (CSR offset within `±(2^53 - 1)`).
  - Root attribute `SET_ID` (canonical 36-char lowercase uuid4) replaces the prototype's `MODEL_ID` so D1, D6, Contract 1, and MPM Contract 1 agree on one name; optional root `UNIT_SYSTEM` and `PROVENANCE` group (`apegmsh_version`, `apegmsh_commit`, `session_id`, optional `fem_hash`, `model_hash`) are formalized.
- **Contract 2 minor `4` (`INFO/FORMAT_VERSION = 1`, `INFO/FORMAT_MINOR_VERSION = 4`).**
  - `MODEL/AEM_BLOCKS/ID` (`<i4`, `(nb,)`), `MODEL/AEM_INTERFACES/ID` (`<i4`, `(ni,)`), and `MODEL/AEM_INTERFACES/BLOCK_PAIRS` (`<i4`, `(ni, 2)`) are strictly `int32`. `BLOCK_PAIRS` is pinned at the contract level as **0-based positional indices** `[0, nb)` into `MODEL/AEM_BLOCKS` (resolving Round 8 A4; Domain node tags are `AEM_BLOCKS/ID[bi]` and `AEM_BLOCKS/ID[bj]`). `VERTEX_OFFSETS` and CSR `OFFSETS` stay `<i8`.
  - **Shared node-tag invariant (`C2-AEM-NODETAG`):** on every minor-4 stage with non-empty `MODEL/NODES/ID` (`EMPTY_PARTITION` absent or `0`), every tag in `MODEL/AEM_BLOCKS/ID` MUST exist in `MODEL/NODES/ID`. Readers and `apeGmshViewer` identify rigid-block centroid nodes by membership in `MODEL/AEM_BLOCKS/ID` so a Mode-A block is never double-drawn as both an FE point and a rigid block. `LadrunoAEMInterface2D`/`3D` elements are emitted in `MODEL/AEM_INTERFACES` (not duplicated as 2-node FE lines in `MODEL/ELEMENTS`).
  - **Backward compatibility:** Mode-F minor `3` files remain valid and readable with `<i8` IDs/pairs. Readers gate ID/pair dtypes strictly on `FORMAT_MINOR_VERSION` (minor `3` expects `<i8`; minor `>= 4` expects `<i4`).

### A3 — `ACTIVE` masks on blocks and FE elements ("topology superset + masks", required)

A minor-4 stage is a **static topology superset plus per-step `ACTIVE` masks**: deactivating an FE element (`Element::deactivate`) or activating/deactivating a pre-allocated block flips masks in place inside the open `MODEL_STAGE[k]` without changing `MODEL/*` or splitting stages. **Both `ACTIVE` datasets MUST be stored with `shuffle` + `deflate` compression** (`level >= 1`, default `1`; both are h5wasm-safe filters) whenever `nCols > 0`, so large mostly-constant masks compress cleanly.

- **AEM blocks (`RESULTS/ON_AEM_BLOCKS/ACTIVE`, required on minor `>= 4` AEM stages):**
  - Dataset `<u1` `(T, nb)`, chunk `(1, nb)`, **`shuffle + deflate` required**, values strictly in `{0, 1}` (`1` = active, `0` = deactivated/unborn).
  - Physical separation (`SEPARATED == 1`) is **not** deactivation: detached debris blocks remain `ACTIVE == 1`. In Mode A, a block is active (`1`) by default and flips to `0` when all its incident AEM elements are deactivated (`!Element::isActive()`), or (in Stage 1/2) from its dedicated block element's `isActive()`.
  - Inactive blocks (`0`) are hidden in `apeGmshViewer`, excluded from block contour bounds, and excluded from derived `is_debris` (`ACTIVE == 0` ⇒ `is_debris = False`).
- **FE elements (`RESULTS/ON_ELEMENTS/ACTIVE`, required on minor `>= 4` FE/mixed stages with deactivation or conversion):**
  - Group `MODEL_STAGE[k]/RESULTS/ON_ELEMENTS/ACTIVE` with attribute `PARTITION_REDUCTION = "NONE"` and datasets:
    - `ID`: `<i4` `(nElem,)` — strictly increasing FE element tags, exact set bijection with all element tags in `MODEL/ELEMENTS/*` (rectangular `CONNECTIVITY[:, 0]` and CSR `ID[:]`);
    - `STEP`: `<i4` `(T,)` — strictly increasing, matching the stage's recorded steps;
    - `TIME`: `<f8` `(T,)` — finite;
    - `DATA`: `<u1` `(T, nElem)` — **`shuffle + deflate` required**, values strictly in `{0, 1}` (`1` = active, `0` = deactivated/converted via `Element::isActive()`).
  - Forbidden when `MODEL/ELEMENTS` is empty (`EMPTY_PARTITION = 1` or pure Mode-A stage with no FE elements). Optional on FE-only stages with no deactivation (when absent, all FE elements are implicitly active). `LadrunoRecorder` emits it when opted in (`-active`, stamping `FORMAT_MINOR_VERSION = 4` so existing FE-only files without `-active` stay byte-identical at minor `1`) and automatically on mixed FE+AEM stages carrying FE elements.
  - Because `ON_ELEMENTS/ACTIVE` is a group holding `{DATA, STEP, TIME}` datasets (and no `COLUMN_MAP`, paralleling `ON_ELEMENTS/LOCAL_AXES`), SWMR `committed_steps(stage)` includes it automatically while Gauss/layer bucket indexers skip it and the activity reader consumes it.

### A4 — Finalized D6 minor-4 datasets, provenance, and complete energy closure

- **Block geometry, provenance, and units on `MODEL/AEM_BLOCKS` (minor `>= 4`):**
  - Required non-empty string attributes `UNIT_LENGTH`, `UNIT_FORCE`, `UNIT_TIME`, and `GEOMETRY_SOURCE` (`"contract1"` or `"synthesized"`, `C2-AEM-GEOM`); optional `UNIT_SYSTEM` (absent when unset) and `SOURCE_SET_ID` (canonical lowercase uuid4 copied from Contract 1 `SET_ID` when `recorder ladruno ... -aemModel <path.aem.h5>` is supplied; absent otherwise).
  - When `-aemModel` is supplied, `LadrunoRecorder` stamps `GEOMETRY_SOURCE = "contract1"` and populates exact `LOCAL_VERTICES`, `VERTEX_OFFSETS`, and 2D `THICKNESS` matched by `<i4` Domain node tag. **In 3D (`SPATIAL_DIM = 3`), `LadrunoRecorder` refuses to emit minor-4 AEM output without `-aemModel`** (no fabricated axis-aligned boxes for rotated/non-box polyhedra). In 2D without `-aemModel`, `LadrunoRecorder` synthesizes a deterministic convex polygon from incident interface faces and stamps `GEOMETRY_SOURCE = "synthesized"`, which both Python and TypeScript readers surface as a notice. `MASS`/`INERTIA` come from `Node::getMass()` (requiring `> 0` when `KIND == "transient"` and `>= 0` when `KIND == "static"`).
  - **3D block rotation source (`Y1`, stopgap until Stage 1 ADR 58):** until one Element owns each 3D block node's SO(3) state (ADR 58 / `LadrunoRigidBody` P2), `LadrunoRecorder` reads a 3D block's committed versor from its **lowest-tag active incident `LadrunoAEMInterface3D`** (verifying all active incident copies agree to round-off, and writing `ACTIVE == 0` when no active incident interface remains).
- **Per-interface diagnostics (`RESULTS/ON_AEM_INTERFACES`, required on minor `>= 4` when `ON_AEM_INTERFACES` is present):**
  - `CRACK_WIDTH`: `<f8` `(T, ni)`, finite, `>= 0.0` (units `UNIT_LENGTH`). Equal to `0.0` if the interface or either incident block is inactive, else `max_s max(0.0, dun_s)` over matrix springs via the shared 2D/3D kernel helper (identical to Mode-A `crackWidth`).
  - `FORCE`: `<f8` `(T, ni, 3)` in 2D (`@COMPONENTS = "N,V,M"`) or `(T, ni, 6)` in 3D (`@COMPONENTS = "N,V1,V2,T,M1,M2"`), finite. Resultant of all active matrix + rebar springs in the deformed mid-plane frame acting from `bi` onto `bj` (axial tension `N > 0`, moments about the interface midpoint; identically `0.0` when `SEPARATED == 1` or inactive).
  - `STATE_CODE`: `<u1` `(T, ni)` in `{0=intact, 1=cracked, 2=cut, 3=crushed, 4=separated}` with highest-severity precedence `4 > 3 > 2 > 1 > 0` and hard cross-check `(STATE_CODE == 4) == (SEPARATED == 1)`.
- **Rebars (`MODEL/AEM_REBARS` + `RESULTS/ON_AEM_REBARS`, optional paired group in minor `>= 4`, present iff `nr >= 1`, requires `AEM_INTERFACES`):**
  - `MODEL/AEM_REBARS`: `ID` `<i4` `(nr,)` strictly increasing `>= 0`; `IFACE_INDEX` `<i4` `(nr,)` in `[0, ni)`; `ANCHOR0` `<f8` `(nr, ndm)` finite; `AXIS0` `<f8` `(nr, ndm)` unit vectors (`|‖axis‖ - 1| <= 1e-5`); `AREA` `<f8` `(nr,)` finite `> 0`.
  - `RESULTS/ON_AEM_REBARS`: `@PARTITION_REDUCTION = "NONE"`, `STEP` `<i4` `(T,)`, `TIME` `<f8` `(T,)`, `STRAIN` `<f8` `(T, nr)`, `STRESS` `<f8` `(T, nr)` (tension positive), `STATE_CODE` `<u1` `(T, nr)` in `{0=elastic, 1=yielded, 2=ruptured}`.
- **Active contact forces (`RESULTS/ON_AEM_CONTACTS`, optional in minor `>= 4`; populated once Stage 1 Domain contact lands):**
  - `@PARTITION_REDUCTION = "NONE"`, `STEP` `<i4` `(T,)`, `TIME` `<f8` `(T,)`, `OFFSETS` `<i8` `(T + 1,)` (`OFFSETS[0] == 0`, non-decreasing, `OFFSETS[T] == C`, `diff(OFFSETS) == ON_AEM_BLOCKS/ACTIVE_CONTACTS`), `POINTS` `<f8` `(C, ndm)` finite, `FORCE` `<f8` `(C, ndm)` finite (`@COMPONENTS = "Fx,Fy"` in 2D / `"Fx,Fy,Fz"` in 3D, world contact force acting on `PAIR_IDS[c, 0]` from `PAIR_IDS[c, 1]` or rigid ground), `PAIR_IDS` `<i4` `(C, 2)` (`col 0` in `AEM_BLOCKS/ID`, `col 1` in `AEM_BLOCKS/ID ∪ {-1}` with `-1` = rigid ground, `col 0 != col 1`).
  - SWMR write order mirrors MPM `ON_PARTICLES`: append `POINTS`/`FORCE`/`PAIR_IDS`, flush, then append `OFFSETS`/`STEP`/`TIME`; readers cap committed outputs `T'` across all minor-4 groups and enforce `OFFSETS[T'] <= min(len(POINTS), len(FORCE), len(PAIR_IDS))` (closing Round 10 N10 for minor 4).
- **Complete `removedEnergy_` (Mode F R4-9 bug fix) and canonical `RESULTS/ON_DOMAIN/energyBalance` (minor `>= 4`):**
  - **Mode F R4-9 bug fix (stays at minor `3`):** on `removeBlock(bid)`, the removed block's instantaneous kinetic energy $K_b$ is booked into `removedEnergy_`. On `removeInterface(iid)` (and every incident interface cut by `removeBlock`), the interface's instantaneous recoverable elastic strain energy $U_i$ (active matrix + rebar springs) is reclassified from `internalEnergy_` to `removedEnergy_` (`internalEnergy_ -= U_i; removedEnergy_ += U_i;`), keeping `KE + IE + DW + removed_energy` exact invariant across removal. Proven by a fork test asserting `RES` continuity to round-off across both `removeInterface` and `removeBlock`.
  - **Canonical `RESULTS/ON_DOMAIN/energyBalance` (written by `LadrunoRecorder`'s existing `EnergyBalanceSource` + `StreamingSink`; required on `KIND == "transient"` minor-4 AEM stages and optional on `KIND == "static"` stages):** `ID` `<i4` `(1, 1) = [[0]]`, `STEP` `<i4` `(T,)`, `TIME` `<f8` `(T,)`, `DATA` `<f8` `(T, 1, nComp)`, `@DISPLAY_NAME = "Energy Balance"`, `@DIMENSION = "F*L"`, `@PARTITION_REDUCTION = "NONE"`, `@COMPONENTS` starting with `"KE,IE,DW,ULW,RES,ERR"` plus optional named channels (`contact_work`, `removed_energy`, `initial_ke`, and reserved Stage-2 `conversion_loss`). Every sink entering `RES = ULW - (KE + IE + DW + removed_energy + conversion_loss)` is present as a named column in the same table (resolving Round 7 N1), and `Results.energy()` / `results.plot.energy` consume it directly.

### A5 — Reserved Stage-2 seams (optional, empty/absent until Stage 2)

1. **`RESULTS/ON_DOMAIN/CONVERSIONS` (CSR conversion event log, optional, absent/empty until Stage 2):** `@PARTITION_REDUCTION = "NONE"`, `EVENT_STEP` `<i4` `(E,)` non-decreasing, `EVENT_TIME` `<f8` `(E,)` finite, `DIRECTION` `<u1` `(E,)` (`0 = FE_TO_AEM`, the only Stage-2 direction), `FE_OFFSETS` `<i8` `(E + 1,)` / `FE_ELEMENT_IDS` `<i4` `(nFE,)` (tags in `MODEL/ELEMENTS`), `BLOCK_OFFSETS` `<i8` `(E + 1,)` / `BLOCK_IDS` `<i4` `(nBlk,)` (node tags in `MODEL/AEM_BLOCKS/ID`), `IFACE_OFFSETS` `<i8` `(E + 1,)` / `IFACE_IDS` `<i4` `(nIfc,)` (tags in `MODEL/AEM_INTERFACES/ID`), and `ENERGY_DELTA` `<f8` `(E,)` (signed `F*L`, **positive = mechanical energy removed by the conversion**, $\Delta E_{\text{conv}} = E_{\text{mech, before}} - E_{\text{mech, after}}$, so `RES` remains strictly the unexplained remainder).
2. **Conversion energy column:** optional `"conversion_loss"` column in `RESULTS/ON_DOMAIN/energyBalance@COMPONENTS` (**positive = mechanical energy removed by conversion**), equal to the cumulative sum of `CONVERSIONS/ENERGY_DELTA` and entering `RES = ULW - (KE + IE + DW + removed_energy + conversion_loss)`.
3. **Single-writer mixed-stage ownership rule:** at most one SWMR writer owns any `.ladruno` file and any `MODEL_STAGE[k]` within it. `LadrunoAEMIO::AEMWriter` writes pure Mode-F minor-3 stages only; **`LadrunoRecorder` is the sole writer for all minor-4 (Domain-native Mode A and mixed FE+AEM) stages.** Two SWMR writers never open or append to the same `.ladruno` file.

### A6 — Slice 5 execution order

1. **Design review (this amendment + fork `Ladruno_implementation/aem_contracts_v1_minor4.md`)** reviewed before any code lands.
2. **Fork PR (base `ladruno`, from `applied_element_method`):**
   - `Ladruno_implementation/aem_contracts_v1_minor4.md`, `ladruno_format.py` (`FORMAT_MINOR_VERSION_AEM_V4 = 4`, `_validate_aem` minor-4 rules, `_validate_element_active`, `_validate_conversions`, `shuffle+deflate` check on `ACTIVE` masks), and `tests/aem_contracts.py` + `tests/test_aem_contracts.py` (Contract 1 `<i4`/`SET_ID` reconciliation, minor-4 synthetic writer, malformed-fixture coverage for every rule code);
   - shared 2D/3D kernel helpers in `LadrunoAEMKernel{2D,3D}.h` (`computeInterfaceCrackWidth`, `computeInterfaceResultantForce`, `computeInterfaceStateCode`, `interfaceElasticEnergy`, rebar state helpers);
   - **`LadrunoRecorder` minor-4 writer (the centre of the PR):** emits `MODEL/AEM_BLOCKS` (`ID` = Domain node tag `<i4`, `-aemModel` exact geometry or deterministic fallback), `MODEL/AEM_INTERFACES` (`ID` = Domain element tag `<i4`), `MODEL/AEM_REBARS`, `RESULTS/ON_AEM_BLOCKS` (with `shuffle+deflate` `ACTIVE`), `RESULTS/ON_AEM_INTERFACES` (`DAMAGE`, `SEPARATED`, `CRACK_WIDTH`, `FORCE`, `STATE_CODE`), `RESULTS/ON_AEM_REBARS`, `RESULTS/ON_ELEMENTS/ACTIVE` (`shuffle+deflate`, `-active` opt-in / mixed stages), and canonical `RESULTS/ON_DOMAIN/energyBalance` via `EnergyBalanceSource`/`StreamingSink` — bumping `FORMAT_MINOR_VERSION` to `4` only when AEM or `-active` is present (FE-only runs without `-active` stay byte-identical at minor `1`);
   - **Mode F minimal scope (stays at minor `3`):** Contract 1 `<i4`/`SET_ID` reader update in `LadrunoAEMIO::readAEMModel2D` + the R4-9 `removedEnergy_` bug fix in `LadrunoAEMPattern{,3D}` verified by a round-off `RES`-continuity test across `removeInterface` and `removeBlock`.
3. **`apeGmsh` Slice 5 PR (base `main`):** Python reader (`_ladruno_aem.py`, `_aem.py`, `_ladruno.py`) and `apeGmshViewer` TypeScript reader (`ladrunoAem.ts`, `ladruno.ts`, `ladrunoElements.ts`) minor-4 support (including `ON_ELEMENTS/ACTIVE` and `ON_AEM_BLOCKS/ACTIVE` hiding, `ON_DOMAIN/energyBalance` direct path, `CRACK_WIDTH` and categorical `STATE_CODE` swatches on `#cracks`, Springs-card `ArrowLayer` glyphs for rebars and contacts, Mode-A minor-4 fork fixtures + Mode-F minor-3 parity checks, appended `MEASUREMENTS.md` rows, and `apegmsh-viewers-visual-check` stills).

## Pointer (2026-12-21): ADR 0146

[ADR 0146](0146-aem-model-side.md) (Accepted 2026-12-21) specifies the model side and supersedes four
clauses here. **D1:** `<deck stem>.aem.h5` is written whenever the model has an AEM region, not only for
Mode F. **D7:** the Mode-F conditions no longer gate Mode A authoring. **D8:** the `aem` family also
holds the AEM region declaration; there is still no new registry entry. **Slice 6:** its model-side part
moves to ADR 0146's slices. The decision text above is unchanged.
