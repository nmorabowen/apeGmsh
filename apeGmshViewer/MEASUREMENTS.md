# apeGmshViewer measurements

The ledger ADR 0112 D5 asks for: the same numbers, on the maintainer's models,
one row per measured model and commit. The data-server decision and the kill
criteria are read from here, not from estimates.

Add a row with `npm run measure -- <model.h5>` (it prints the row and a
`detail:` line). Never edit an old row; a re-measure is a new row.

## Machine

| Item | Value |
|---|---|
| OS | Windows 11 Pro 10.0.26200 |
| GPU | AMD Radeon 860M (integrated), through ANGLE on Direct3D 11 |
| Display | 60 Hz; `requestAnimationFrame` is vsync-locked, so **60 fps is the ceiling** of the orbit column |
| Window | 1600 x 1000 (canvas 1584 x 961 at device pixel ratio 1) |
| Stack | Electron 44.5.1, three.js r186, h5wasm 0.10.3, Node 24.19 for the scripts |

## Method

- **first frame**: from `npm run measure` starting the Electron binary to the
  first frame painted with the mesh. It includes Electron start-up (about
  0.4 to 1.4 s of it; the `detail:` line splits it out), the HDF5 read in the
  main process, the copy to the renderer and the mesh build.
- **median fps (orbit)**: one full turn about the vertical (Z) axis through the
  fitted centre over 6 s, the camera moved and the scene rendered every
  animation frame; the median of
  1000 / frame interval. It is capped by vsync, so it answers "is it
  interactive", not "how much headroom". **render CPU** is the median CPU time
  of one `renderer.render` call (CPU only, no GPU time).
- **uncapped orbit** (`npm run measure -- <model.h5> --uncapped`): the same
  orbit with Chromium's `disable-frame-rate-limit` and `disable-gpu-vsync`
  switches, so frames are paced by the CPU + GPU pipeline, not the display.
  The fps is the mean over the 6 s orbit (frames / duration); uncapped frame
  intervals are below the timer resolution, so a median would be quantised.
  The other columns are not comparable in this mode, so it prints its own row.
- **memory**: working set of the main and renderer processes after the orbit
  and the click (`app.getAppMetrics()`), in MB. The GPU process, about 85 to
  215 MB, is reported in the `detail:` line and not in the column.
- **inspector fill**: a scripted click. The script projects the middle of a
  chosen element (a beam-column if the model has one, else an element whose
  chain resolves) to the screen and goes through the same pick path as a mouse
  click, then times until the inspector is painted. "(picked a neighbour)"
  means the ray hit a different element in front of the chosen one; the time
  is still click → chain painted. Of each fill, pick plus state plus DOM take
  2 to 11 ms; the rest is waiting for the next painted frame.

### Plane-count sweep (ADR 0143 S0)

`npm run measure -- <model.h5> --uncapped --planes-sweep` adds, after the usual
measure sequence, an orbit of the loaded model at 0, 6, 12, 24, 32, 48, 64 and
96 clipping planes, and prints one row per count. It is the probe behind the
claim that `MAX_ACTIVE_PLANES` (state/clip.ts) can rise past 6; run it with
`--uncapped` so frames are paced by the GPU, not the display.

- **Planes** keep every fragment (the worst case: each fragment runs every
  plane test), at varied normals, each a hair inside the model's reference box.
  They are set on `renderer.clippingPlanes` directly, bypassing the store,
  which refuses a 7th active plane; the cap itself is not changed.
- **Frame** is `renderNow` plus a 1-pixel `gl.readPixels`, the GPU sync
  (`gl.finish()` does not block in Chromium; a run with it read about 0 ms).
  150 frames per count after 10 warm-up frames, one turn about the vertical
  axis.
- **Columns**: `first frame (ms)` is the first render after the count changes
  (every material recompiles); `median` and `p90 frame (ms)`; `shader` is `ok`
  or the program's link error at that count.
- The header line gives the GPU string (`WEBGL_debug_renderer_info`),
  `MAX_FRAGMENT_UNIFORM_VECTORS` and the canvas size. The ledger row for the
  AMD 860M is the maintainer's to add; the sweep's numbers are the GPU's, so a
  row from another machine is a different row.

## Rows

| date | commit | model | size (MB) | nodes | elements | first frame (ms) | median fps (orbit) | render CPU (ms) | memory MB main+renderer | inspector fill (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-10-03 | 14ac06c0 | `fixtures/shoebuckle.h5` | 0.18 | 124 | 123 | 2121 | 59.9 | 0.20 | 223 (128 + 94) | 71.3 |
| 2026-10-03 | 14ac06c0 | maintainer: `ladruno_4D6-24_coarse.model.h5` | 3.46 | 4254 | 5076 (+2028 OpenSees-only) | 2323 | 59.9 | 0.50 | 231 (135 + 96) | 56.1 (picked a neighbour) |
| 2026-10-03 | 14ac06c0 | maintainer: `footing_analysis_composed.h5` | 0.50 | 1218 | 575 | 2106 | 59.9 | 0.30 | 213 (129 + 84) | 38.3 |
| 2026-10-03 | 14ac06c0 | scale probe: `stress_box.h5` | 26.17 | 40093 | 220889 | 3298 | 59.9 | 0.30 | 412 (213 + 199) | 51.1 (picked a neighbour) |
| 2026-10-03 | f030ba33 | maintainer: `sanramon_1A` `model.h5` | 26.00 | 13893 | 16840 | 3821 | 59.9 | 0.30 | 276 (152 + 124) | 47.2 (picked a neighbour) |
| 2026-10-03 | be94cc88 | maintainer: `sanramon_1A` `model.h5`, from `sanramon_1A_h5.py` | 26.00 | 13893 | 16840 | 15189 (machine loaded) | 59.9 | 0.30 | 223 (109 + 115) | 204.1 (picked a neighbour) |

Notes on the rows:

- `ladruno_4D6-24_coarse.model.h5` is the largest maintainer model the
  program's auditor found
  (`C:\Users\nmora\Documents\gitAPE\ladruno-concrete-validation\runs\01_3d_embedded_rebar\sheikh_uzumeri\`):
  1600 `LadrunoBrick` hexes, 928 quads, 2192 rebar line cells and 2028
  `CorotTruss` rebar elements that have no mesh cell. Schema 2.33.0 / 2.21.0.
  The clicked element was a `CorotTruss`, whose chain is element →
  `uniaxialMaterial Steel02` (named `rebar_long` in `/opensees/names`).
- `footing_analysis_composed.h5` (`C:\Users\nmora\Github\apeGmsh\`) is schema
  2.26.0 / 2.19.0, older than that day's reader window (ADR 0113 has since replaced the window with a floor): it opened with a warning banner.
  Its elements are `BezierTri6`, which the syntax table does not know, so the
  inspector reports the chain as not decoded, by type name.
- `sanramon_1A` `model.h5` is the maintainer's San Ramon building. Source:
  `sanramon_1A_h5.py`, which builds it from the maintainer's
  `Documents\gitAPE\Epistemic Uncertanty` project at apeGmsh `32d6a85b`; the
  file is read in place from a session scratchpad and is not committed. 3510 `line2`
  cells, of which 736 are `elasticBeamColumn` columns (`Columns_Set`), 12 841
  `quad4` `ASDShellQ4` shells on 6 `ElasticMembranePlateSection`s named in
  `/opensees/names`, and 489 `point1`. The measured click hit one of the 2774
  `line2` cells that are in no physical group and have no OpenSees element, so
  its inspector says "no row in element_meta"; the stills select a column and
  a shell directly.
- `stress_box.h5` is not a maintainer model. It is a scale probe: two
  tet-meshed blocks, 220 889 tets written by `fem.to_h5` (no `/opensees`
  zone), 7.6 times the largest maintainer file. It is not committed.
- The capped orbit is pinned at the 60 Hz vsync cap on every model; the
  uncapped rows below give the throughput behind it.
- `be94cc88` is the Z-up turntable navigation (#1289); the scripted orbit
  now goes through the turntable code a right-drag uses. Its rows were taken
  while the machine was loaded by other work: Electron took about 10 s to
  start (about 1 s before), which inflates the first frame and the paint
  share of the inspector fill (pick plus state plus DOM stayed at 11 ms). The
  orbit stayed at the 60 fps cap.

### Uncapped orbit (GPU throughput)

| date | commit | model | size (MB) | elements | orbit frames | orbit ms | mean fps (uncapped) |
|---|---|---|---|---|---|---|---|
| 2026-10-03 | efa99699 | `fixtures/shoebuckle.h5` | 0.18 | 123 | 10346 | 6000 | 1724 |
| 2026-10-03 | efa99699 | maintainer: `ladruno_4D6-24_coarse.model.h5` | 3.46 | 5076 (+2028 OpenSees-only) | 4383 | 6009 | 729 |
| 2026-10-03 | efa99699 | maintainer: `footing_analysis_composed.h5` | 0.50 | 575 | 7921 | 6002 | 1320 |
| 2026-10-03 | efa99699 | scale probe: `stress_box.h5` | 26.17 | 220889 | 3866 | 6017 | 643 |
| 2026-10-03 | f030ba33 | maintainer: `sanramon_1A` `model.h5` | 26.00 | 16840 | 4736 | 6004 | 789 |
| 2026-10-03 | be94cc88 | maintainer: `sanramon_1A` `model.h5`, from `sanramon_1A_h5.py` | 26.00 | 16840 | 4179 | 6005 | 696 |

The `be94cc88` row is the median of five runs on the loaded machine (618 to
770 fps). Interleaved with the code before the navigation change on the same
load, the uncapped orbit read 755 and 868 fps at `c69723af` against 744 and
696 at `be94cc88`: the runs overlap, and the change adds no draw work (the
same buffers; one quaternion product per frame).

The scale probe draws 18 718 boundary triangles and still renders 643 frames
a second end to end on the integrated GPU, about 21 times the 30 fps
threshold. (`efa99699` is a merge of `origin/main`; the app code is the same as
at `14ac06c0` except for this measure mode and the decoder fixes, which do not
touch rendering.)

## Kill-criteria verdict (P0)

**(1) Interactive frame rate on a model of the size the maintainer uses.**
Threshold: a median orbit of at least 30 fps, **maintainer-confirmed
(2026-10-03)**. **Pass.** Every measured model orbits at the 60 fps cap,
including the largest maintainer model (3.46 MB, 4254 nodes, about 7100
elements) and a scale probe 7.6 times larger (26 MB, 220 889 tets). Without
the vsync cap the same orbits run at 643 to 1724 fps (mean), so the margin is
measured, not inferred from CPU time. The read
in the main process took 0.1 to 0.4 s on all of them, so nothing here asks for
a data server (D5).

**(2) The inspector is filled from the file alone.** **Pass, with the
interpretation listed below.** No Python and no apeGmsh code ran: the app
reads the file with h5wasm and resolves the chain in TypeScript. Of the four
links of the beam chain, the last one (section → material) is read directly
from an HDF5 path. The other three (element → geomTransf, element →
beamIntegration, beamIntegration → section) are bare tags inside positional
OpenSees arguments. The app finds them with a table of OpenSees command syntax
(`src/chain/signatures.ts`: 16 element types, 6 integration rules), which is
OpenSees knowledge, not apeGmsh semantics, and never decodes apeGmsh replay
tokens. The table is the price; the gaps section says what in the file would
remove it.

**A beam chain on a maintainer model: `sanramon_1A` model.h5.** The archived
maintainer files the auditor found had no beam-columns, so the maintainer's
San Ramon building was rebuilt on `main` (`32d6a85b`). Its columns are
`elasticBeamColumn` with inline properties (no section), so the beam chain is
element → geomTransf, with A, E, G, J, Iy, Iz shown as positional args; its
`ASDShellQ4` shells resolve element → `ElasticMembranePlateSection`, a section
with no material (E, nu, h, rho are its own params). Both resolve with no
unresolved link (`screenshots/sanramon_1A.beam.png`, `sanramon_1A.shell.png`).
The full beam → integration → section → material chain is shown on the fixture
(`examples/shoebuckle_arch.py` on `32d6a85b`).

## Inspector fields and their HDF5 sources

For the V0 architects (#1287). **read** means the value is copied from the
path. **interpreted** means the app needed OpenSees syntax to know which value
to follow. `{alias}` is a gmsh alias (`line2`), `{type}` an OpenSees type
token, `i` a neutral-zone row and `r` an element_meta row.

### Element

| Field | HDF5 source | How |
|---|---|---|
| FEM id | `/elements/{alias}/ids[i]` | read |
| cell type | `/elements/{alias}` (group name); the drawn shape comes from its `@code` (gmsh's type numbering) | read |
| nodes | `/elements/{alias}/connectivity[i]`; for an OpenSees-only element, `/opensees/element_meta/{type}/inline_connectivity[r]` | read |
| physical groups | `/physical_groups/element_side/*/element_ids` (membership) | read |
| row in element_meta | `/opensees/element_meta/*/fem_eids[r]` equal to the FEM id | read (a join on the id) |
| OpenSees type | `/opensees/element_meta/{type}` (group name) | read |
| OpenSees tag | `/opensees/element_meta/{type}/ids[r]` | read |
| args | `/opensees/element_meta/{type}/args[r]`, with `args_str[r]` where a slot is a string; trailing NaN padding to the type's widest row is dropped | read |
| link: transfTag → geomTransf | `args[r][k]` matched to `/opensees/transforms/*@tag`; `k` from the element's OpenSees syntax (`dispBeamColumn`/`forceBeamColumn`: slot 0, new-style 2-tag form only, the old `numIntgrPts secTag transfTag` form is refused; `elasticBeamColumn`: slot 1, 3 or 6) | **interpreted** |
| link: integrationTag → beamIntegration | `args[r][1]` matched to `/opensees/beam_integration/*@tag` (`dispBeamColumn`, `forceBeamColumn`) | **interpreted** |
| inline section properties (`elasticBeamColumn` without a section) | `args[r][0..2]` (2-D: A E Iz) or `args[r][0..5]` (3-D: A E G J Iy Iz) | read, but positional: the inspector shows them in `args` unnamed; naming them would need the same syntax table |
| link: matTag / secTag (other elements) | `args[r][k]` matched to `/opensees/materials/{uniaxial,nd}/*@tag` or `/opensees/sections/*@tag` (`Truss`, `CorotTruss`: slot 1; bricks and tets: slot 0; shells (`ASDShellQ4`, `ShellMITC4`, `ShellDKGQ`, `ShellNLDKGQ`): slot 0; `quad`: slot 2; `SSPquad`: slot 0; `elasticBeamColumn` section form: slot 0) | **interpreted** |

### geomTransf, beamIntegration, section, material (each object)

| Field | HDF5 source | How |
|---|---|---|
| name | `/opensees/names` row whose `kind` is the object's family (`geomTransf`, `beamIntegration`, `section`, `uniaxialMaterial`, `nDMaterial`) and whose `tag` matches; else the object's group name, which the writer sets to `{type}_{tag}` | read |
| type | `{object}@type` | read |
| tag | `{object}@tag` | read |
| params | `{object}@params[j]`, with `{object}@params_str[j]` where a slot is a string | read, but positional: the file has no parameter names, so the inspector shows `[0] 2e11 · [1] 3.75e8 ...`, not `E`, `fy` |
| other attributes | `{object}@{attr}` (for example a transform's orientation attributes and `__deviation__`) | read |
| tables | every dataset under the object (`patches`, `fibers`, `layers`, `per_element_vecxz`, `per_element_emitted_tag`): a plain array as its values (`[1, 0, 0]`; a zero-width one, such as a 2-D transform's `per_element_vecxz` of shape (1, 0), as "empty"), a compound table as row count and columns. Rows are shown in file order and joined to no element: elements reach a transform through the transfTag slot (#1295) | read |
| link: secTag → section (beamIntegration) | `{integration}@params[0]` matched to `/opensees/sections/*@tag` (`Legendre`, `Lobatto`, `Radau`, `NewtonCotes`, `Trapezoidal`, `CompositeSimpson`) | **interpreted** |
| link: section → material (Fiber) | `/opensees/sections/{name}/{patches,fibers,layers}[j].material_ref`, an HDF5 path | read |
| section with no material (`ElasticMembranePlateSection`, `Elastic`, `ElasticShear`) | none: the constants (for `ElasticMembranePlateSection`: E, nu, h, rho) are the section's own `@params`; the chain ends at the section. Which section types reference no material is part of the syntax table | **interpreted** (that the chain ends here) |

## Gaps found (evidence for V0 and V2)

1. **Cross-references are bare tags in positional arguments.** Element →
   transform, element → integration and integration → section need the
   syntax table above. The Fiber section's `material_ref` shows the read-only
   alternative already in the schema: an HDF5 path. Path attributes such as
   `transf_ref`, `integration_ref` and `section_ref` would make every link of
   the beam chain a read.
2. **Parameters have no names in the file.** Materials, sections,
   transforms and integrations store `params` / `params_str` arrays. The
   inspector can show `[1] 375000000` but not `sy = 375 MPa`.
   `architecture/h5-schema.md` (`/opensees/materials`) still documents named
   attributes (`fy=420e6, E=200e9, ...`); the files written today do not
   carry them, so that section lags the writer.
3. **Embedded rebar cells are not linked to their OpenSees elements.** In
   `ladruno_4D6-24_coarse.model.h5` the 2192 rebar `line2` cells have no row in
   `element_meta` (`fem_eids` has no match), and the 2028 `CorotTruss` rows
   carry `fem_eids = -1` with `inline_connectivity`. Clicking a rebar cell
   says "no row in element_meta"; the truss and its material are reachable
   only through the OpenSees-only overlay, which the picker prefers when the
   two coincide.
4. **`/meta/ndm` is the mesh dimension, not the OpenSees ndm.** The 2-D
   fixture (`ops.model(ndm=2, ndf=3)`) has `/meta/ndm = 1`, and the 3-D
   `sanramon_1A` building (ndf 6) has `/meta/ndm = 2`.
5. **`/opensees/transforms/{name}` differs from the schema document.** The
   fixture's `Linear_1` has `per_element_vecxz` of shape (1, 0) and
   `per_element_emitted_tag` of shape (1,), not one row per element as the
   document describes, plus an undocumented `__deviation__` attribute.
6. **Names exist only when the user registered one.** Without `name=`, every
   object is shown by its writer group name (`Fiber_1`, `ASDSteel1D_1`).

## Headless capture (ADR 0112, "Open questions")

**Works on this machine.** `npm run capture` opens a hidden `BrowserWindow`
(`show: false`), selects the scripted target and calls
`webContents.capturePage()`; the stills in `screenshots/` were made that way
(`--pick=ASDShellQ4` for `sanramon_1A.shell.png`; each still is under 0.6 MB).
Two limits: the hidden window is clamped to the screen height, so a tall chain
needs the second still (`<out>.chain-end.png`, inspector scrolled to the end);
and the run needs a desktop session, since Electron still creates a GPU
context.

## Geometry sibling size (ADR 0112 D2a, V2b #1305, V0 amendment 4)

Every session run now writes `<stem>.geometry.h5` beside `model.h5`. The
amendment asks for its size on the measured models; if the sibling were
larger than `model.h5` on the largest model, Q2 (when geometry is captured)
would be reopened. Rows were produced on 2026-10-04 with the V2b branch
(the PR for #1305) by rebuilding each model with `APEGMSH_ARTIFACT_DIR` set,
so the session's unconditional `end()` wrote the neutral `<name>.h5` and the
sibling; `model.h5` is the bridge's composed file (`ops.h5`, neutral +
`/opensees`), the one the rows above measure. Sizes in MB.

| model | `model.h5` (composed) | neutral `<name>.h5` | `<name>.geometry.h5` | sibling / model.h5 | entities (0/1/2/3-D) | triangles | curve points | memberships | `@source` |
|---|---|---|---|---|---|---|---|---|---|
| `fixtures/shoebuckle.h5` (`examples/shoebuckle_arch.py`) | 0.19 | 0.15 | 0.02 | 0.11 | 8 (5/3/0/0) | 0 | 96 | 15 | `temp_mesh` (the example meshes with `dim=1`; no surfaces) |
| maintainer: `sanramon_1A` | 27.27 | 17.68 | 1.47 | 0.054 | 1430 (489/776/165/0) | 25 682 | 24 832 | 719 | `mesh` |
| maintainer: `ladruno_4D6-24_coarse` (`su_4D6-24_coarse`, `build_fem` only) | 3.46 (row above) | 3.01 | 0.32 | 0.09 | 603 | 1 856 | 7 680 | 230 | `mesh` |

- The sibling is 5 to 11 % of `model.h5` on every model, and 5.4 % on the
  largest (San Ramon 1A). **Q2 stays closed.**
- The San Ramon file is 25 682 triangles for 12 841 shell quads (two per
  quad), 24 832 curve points (776 curves x 32 samples) and 719 label /
  physical-group memberships; `@status = ok`. A first capture lost 13 slabs
  (`partial`, 4 008 triangles): their elements use the nodes of the column
  lines *embedded* in them, which a per-surface
  `getNodes(includeBoundary=True)` does not return. The writer reads the
  model's node table once instead; `tests/test_geometry_artifact.py` holds
  the case.
- Capture cost at `generate()` exit is below the build noise: San Ramon
  1A builds in 6.7 s with the capture and both writes included.

## Results sizes (V4)

ADR 0112 D5 leaves the results-size strategy (read lazily in-process, or a
thin local data server that imports only a reader) to measured results sizes.
These rows are that input (V4a, #1707). They time the smallest real read
path, `src/reader/results.ts`; no UI and no store are built on it. The
layout read is `architecture/h5-schema.md`, "`results.h5`: the native results
file" (V4s, #1709), results zone 1.1.0, floor 1.0.0.

### Machine (not the P0 machine above)

| Item | Value |
|---|---|
| OS | Windows 11 IoT Enterprise LTSC 10.0.26100 |
| CPU, RAM | Intel Core i7-13700KF, 64 GB |
| GPU | NVIDIA GeForce RTX 3070, through ANGLE on Direct3D 11 |
| Disk | the files sit on a Samsung 980 PRO NVMe SSD |
| Stack | Electron 44.5.1, h5wasm 0.10.3 (HDF5 2.0.0), Node 24 |

### Method

`npm run build`, then one fresh Electron process per run:

```
node_modules/.bin/electron . --mode=measure-results --file=<x.results.h5> --out=<json> --commit=<sha>
```

It prints the row and a `detail:` line (`src/main/main.ts`, the
`measure-results` block). All reads are in the main process, by hyperslab
(`Dataset.slice`); the datasets are contiguous, as `NativeWriter` writes them.

- **open+index**: `openResults`: the version gate, every stage's `time`,
  every `_ids` and `_element_index`, and the shape and dtype of every
  component. No component data is read.
- **nodal step**: `displacement_x/y/z` at the middle step, 3 hyperslabs of
  `(1, N)`. **cold** is the first read of that step in the process; **warm**
  is the median of 21 repeats. The OS file cache was not flushed (the files
  had just been written or read), so cold means a cold HDF5 and h5wasm, not a
  cold disk.
- **element step**: the first stress component of the gauss group at the
  middle step, one `(1, E, G)` hyperslab.
- **node history**: `displacement_x` of the middle node over all steps, one
  `(T, 1)` hyperslab: a strided read, one value per row of a contiguous
  `(T, N)` dataset.
- **transfer main→renderer**: bytes of one nodal step (3 float64 arrays) and
  the mean, over the scrub, of the `ipcRenderer.invoke` round trip minus the
  read time in main (structured clone both ways). The `detail:` line has the
  same for one gauss step.
- **apply**: per step in the renderer, mean over the scrub: the displacement
  magnitude mapped through jet into a `Float32Array(3N)` colour buffer
  (colour), then `bufferSubData` of the whole buffer, a points draw of N
  vertices and `gl.finish()` (upload/draw). That is the WebGL work three.js
  r186 does for a `needsUpdate` colour attribute, as raw WebGL2 calls: the
  renderer is a blank hidden page, because the app page would start its own
  flow on the file, and three.js is bundled inside that page.
- **scrub**: steps 0 to 99 end to end (invoke, read, transfer, colour, upload,
  draw, finish), one after the other; steps per second.
- **peak memory**: the largest working set of the main and renderer
  processes (`app.getAppMetrics()`), sampled every 20 ms over the whole run.
- **eager whole-history**: the float64 bytes every component of the stage
  would take in memory if it were loaded at once.

### Measured files

None of the ledger's model files is on this machine (`ladruno_4D6-24_coarse`
and `stress_box.h5` were on the maintainer's other machine), so the meshes are
rebuilt to the same size. Every file is written by apeGmsh's own
`NativeWriter` (`src/apeGmsh/results/writers/_native.py`) with
`source_type = "domain_capture"`, `/model` embedded and one partition, by
the repository's `scripts/make_viewer_results_fixtures.py` (then at
`apeGmshViewer/fixtures/make_results_fixtures.py.txt`; same code) on `9a6d3239`. **The values are
synthetic: no solve ran.** They are closed forms of the ids and the step
(the generator's docstring), fed to the writer; `domain_capture` here does
not mean a capture ran. The read path does not look at the values, and a
solve writes the same dtypes and shapes. The files are not committed
(`out/results/`, git-ignored).

- **(a)** `a_maintainer_100`: the maintainer-sized model. A unit square of
  13 x 13 structured triangles extruded in 21 layers: 4 312 nodes and 7 098
  6-node wedges (the ledger's largest maintainer model is 4 254 nodes and
  7 104 elements). 100 steps; `displacement_x/y/z` and 6 stress components at
  6 Gauss points.
- **(b)** `b_stress_box_100`: the scale probe. Two touching tet-meshed blocks,
  as `stress_box.h5` was; the unstructured mesher gave 217 820 tets and
  40 843 nodes (the ledger's probe had 220 889 tets and 40 093 nodes, 1.4 %
  more tets). 100 steps; 3 nodal and 6 stress components at 1 Gauss point.
- **(c)** `c_maintainer_5000`: the (a) mesh over 5 000 steps (a ground-motion
  history at dt = 0.01 s); 3 nodal components and `stress_xx` only, at 6
  Gauss points (6 stress components would have been a 10 GB file).

### Rows

Two cold runs of each file, one after the other, at `9a6d3239`.

| date | commit | file | size (MB) | nodes | elements | steps | fields | open+index (ms) | nodal step cold / warm (ms) | element step cold / warm (ms) | node history (ms) | transfer main→renderer | apply colour + upload/draw (ms) | scrub (steps/s) | peak memory MB main+renderer | eager whole-history (MB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-10-12 | 9a6d3239 | (a) `a_maintainer_100` (synthetic, real NativeWriter), run 1 | 206.1 | 4312 | 7098 | 100 | 3 nodal + 6 x 6-pt gauss | 25.1 | 2.87 / 0.96 | 0.77 / 0.37 | 1.3 | 101 KB in 0.77 ms | 0.08 + 0.03 | 609.0 | 234 (134 + 102) | 204.8 |
| 2026-10-12 | 9a6d3239 | (a) `a_maintainer_100` (synthetic, real NativeWriter), run 2 | 206.1 | 4312 | 7098 | 100 | 3 nodal + 6 x 6-pt gauss | 26.9 | 2.92 / 0.93 | 0.61 / 0.42 | 1.8 | 101 KB in 0.72 ms | 0.09 + 0.03 | 584.1 | 234 (134 + 102) | 204.8 |
| 2026-10-12 | 9a6d3239 | (b) `b_stress_box_100` (synthetic, real NativeWriter), run 1 | 1118.4 | 40843 | 217820 | 100 | 3 nodal + 6 x 1-pt gauss | 21.2 | 2.05 / 0.82 | 1.16 / 0.70 | 3.9 | 957 KB in 1.82 ms | 0.53 + 0.05 | 274.9 | 393 (198 + 200) | 1090.6 |
| 2026-10-12 | 9a6d3239 | (b) `b_stress_box_100` (synthetic, real NativeWriter), run 2 | 1118.4 | 40843 | 217820 | 100 | 3 nodal + 6 x 1-pt gauss | 24.3 | 2.62 / 1.09 | 1.42 / 0.92 | 3.8 | 957 KB in 1.60 ms | 0.49 + 0.06 | 313.1 | 386 (196 + 201) | 1090.6 |
| 2026-10-12 | 9a6d3239 | (c) `c_maintainer_5000` (synthetic, real NativeWriter), run 1 | 2119.4 | 4312 | 7098 | 5000 | 3 nodal + 1 x 6-pt gauss | 22.8 | 3.15 / 0.99 | 0.75 / 0.36 | 36.8 | 101 KB in 0.40 ms | 0.06 + 0.02 | 989.1 | 239 (134 + 106) | 2118.1 |
| 2026-10-12 | 9a6d3239 | (c) `c_maintainer_5000` (synthetic, real NativeWriter), run 2 | 2119.4 | 4312 | 7098 | 5000 | 3 nodal + 1 x 6-pt gauss | 20.6 | 2.55 / 0.68 | 0.72 / 0.35 | 38.9 | 101 KB in 0.51 ms | 0.10 + 0.02 | 808.4 | 244 (134 + 111) | 2118.1 |

`detail:` lines, run 1 / run 2:

- (a): element step 42 588 values; node history warm 0.69 / 1.01 ms; scrub
  round trip 1.53 / 1.58 ms, of which read in main 0.76 / 0.87 ms; one gauss
  step (333 KB) transfers in 0.86 / 0.60 ms. Eager: nodal 9.9 MB + gauss
  195.0 MB.
- (b): element step 217 820 values; history warm 1.86 / 2.10 ms; round trip
  3.05 / 2.64 ms, read in main 1.23 / 1.04 ms; one gauss step (1 702 KB) in
  3.30 / 2.59 ms. Eager: nodal 93.5 MB + gauss 997.1 MB.
- (c): element step 42 588 values; history warm 36.50 / 36.69 ms; round trip
  0.93 / 1.12 ms, read in main 0.53 / 0.61 ms; one gauss step (333 KB) in
  0.52 / 0.65 ms. Eager: nodal 493.5 MB + gauss 1 624.6 MB.

**Repeatability (the card's 20 % rule), first two runs.** Within 20 % between
the two runs: open+index, the nodal cold read, the node history of (b) and
(c), the transfer, the scrub rate (largest gap: (c), 989 against 808 steps/s,
18 %), peak memory and every size. **Outside 20 %**: the warm nodal read of
(b) and (c) (0.82 / 1.09 and 0.99 / 0.68 ms), the element reads of (a) and
(b) (cold 0.77 / 0.61; warm 0.70 / 0.92 ms) and the 100-step history of (a)
(1.3 / 1.8 ms). Each of those is a single read under 2 ms, where one OS
scheduling slice is a third of the value; the apply columns are means of 100
steps for the same reason (the renderer's clock is coarsened to 0.1 ms). The
re-measure below shows the scrub rate of (c) does **not** repeat within 20 %
once the machine's load varies.

### Re-measure of (a) and (c), with the machine's load (review round 1, #1717)

The reviewer re-ran (c) four times while other sessions held the CPU at 87
to 100 %. They got a scrub of 475 to 561 steps/s and a 5 000-step history of
55 to 60 ms, against 808 to 989 steps/s and 37 to 39 ms above; peak memory
matched. These are four more cold runs of each, interleaved (a, c, a, c, …),
at `967f565a`, which changes only the version gate, so the read path is the
same. **CPU** is the machine's total processor time
(`\Processor(_Total)\% Processor Time`): the mean of 3 s just before the run,
and the mean and maximum of the run's first 5 s. Other sessions were running
on the machine throughout. The values are synthetic, written by the real
`NativeWriter`.

| run | file | CPU before / during mean / during max | open+index (ms) | nodal step cold / warm (ms) | element step cold / warm (ms) | node history (ms) | transfer | apply (ms) | scrub (steps/s) | peak MB main+renderer |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | (a) (synthetic, real NativeWriter) | 57 / 52 / 74 % | 24.9 | 3.05 / 0.76 | 0.88 / 0.43 | 1.4 | 101 KB in 0.55 ms | 0.08 + 0.03 | 726.7 | 234 (135 + 102) |
| 1 | (c) (synthetic, real NativeWriter) | 43 / 46 / 60 % | 23.7 | 3.06 / 0.84 | 0.58 / 0.27 | 38.4 | 101 KB in 0.46 ms | 0.10 + 0.01 | 792.4 | 237 (135 + 104) |
| 2 | (a) | 46 / 56 / 66 % | 26.5 | 2.81 / 0.85 | 0.61 / 0.43 | 2.1 | 101 KB in 0.58 ms | 0.10 + 0.02 | 704.7 | 234 (134 + 103) |
| 2 | (c) | 78 / 55 / 68 % | 26.4 | 2.81 / 0.92 | 0.80 / 0.45 | 46.3 | 101 KB in 0.52 ms | 0.07 + 0.02 | 825.1 | 239 (136 + 104) |
| 3 | (a) | 47 / 42 / 51 % | 22.4 | 3.01 / 0.73 | 0.64 / 0.30 | 1.3 | 101 KB in 0.68 ms | 0.09 + 0.03 | 670.2 | 234 (133 + 102) |
| 3 | (c) | 49 / 50 / 58 % | 20.3 | 1.91 / 0.90 | 1.24 / 0.36 | 43.6 | 101 KB in 0.85 ms | 0.11 + 0.03 | 536.2 | 240 (137 + 104) |
| 4 | (a) | 41 / 43 / 59 % | 29.2 | 3.04 / 0.86 | 1.50 / 0.41 | 1.7 | 101 KB in 0.55 ms | 0.08 + 0.02 | 766.9 | 234 (134 + 102) |
| 4 | (c) | 40 / 48 / 56 % | 22.8 | 2.52 / 1.04 | 0.85 / 0.39 | 40.3 | 101 KB in 0.43 ms | 0.07 + 0.02 | 885.0 | 237 (134 + 103) |

Ranges over every run of each file, including the two at `9a6d3239` and,
for (c), the reviewer's four. The **conservative** value is the worst of the
range, and it is what the evidence table uses:

| file | scrub (steps/s): range, conservative | node history (ms): range, conservative | within 20 %? |
|---|---|---|---|
| (a) | 584 to 767; **584** | 1.3 to 2.1; **2.1** | scrub: no (31 %) across both rounds, yes (14 %) within this round; history: no (sub-2 ms reads) |
| (c) | 475 to 989 (this round 536 to 885; reviewer 475 to 561); **475** | 37 to 60 (this round 38 to 46; reviewer 55 to 60); **60** | no: both move with the machine's load |

**The "(c) scrubs faster than (a)" reading is retracted.** The first rows put
(c) at 808 to 989 steps/s against 584 to 609 for (a), at the same per-step
payload (101 KB, 3 components of 4 312 nodes). In this round (a) runs 670 to
767 and (c) 536 to 885: the ranges overlap, and the (c) spread is about as
wide as the gap was. The per-step read is a hyperslab of one row, so it does
not depend on how many steps the dataset has. The scrub rate measures the
machine's load as much as the read path, and nothing here shows that (a) and
(c) differ. Peak memory, the transfer bytes and the open time do repeat, at
every load seen.

### MPCO data point (raw HDF5 open and one dataset, no MPCO reader)

`--mode=measure-results --file=<x.mpco> --dataset=<path>` opens the file with
h5wasm and reads one dataset; it decodes nothing.

| file | size (MB) | open (ms), run 1 / 2 | dataset | read (ms), run 1 / 2 | bytes |
|---|---|---|---|---|---|
| `STKO_to_python/src/STKO_to_python/examples/New/results_nodes.mpco` (the card's file) | 36.5 | 4.3 / 4.8: **refused** | none | n/a | n/a |
| `STKO_to_python/stko_results_examples/elasticFrame/QuadFrame_results/results.part-0.mpco` | 7.3 | 3.8 / 3.8 | `/MODEL_STAGE[1]/RESULTS/ON_NODES/DISPLACEMENT/DATA/STEP_0`, (347, 3) float64 | 4.9 / 5.0 | 8 328 |

- The card's 37 MB file is **truncated** on this machine: HDF5 reads
  `eof = 38 273 024` against a stored end of `41 135 603` and refuses the
  superblock. h5py refuses it too, so the file is damaged, not the reader.
  The intact QuadFrame partition (one of two) stands in.
- **Finding:** h5wasm does not throw when HDF5 refuses a file. It returns a
  `File` whose `file_id` is `-1`, and the next call fails with an unrelated
  message. `results.ts` and the MPCO probe check the id and refuse by name
  (`test/results/results.test.ts`, "a truncated file is refused at open").
  `reader/read.ts`, the model reader, does not check it.

### Evidence for the two options (ADR 0112 D5)

What the rows say about each option. This is not a recommendation; the
maintainer decides. Every number comes from the **synthetic files written by
the real `NativeWriter`** above; no solve ran. Where runs differ by more than
20 %, the table gives the conservative (worst) value, with the range in
brackets.

| Question | In-process lazy read (main reads with h5wasm, IPC to the renderer), as measured (synthetic, real NativeWriter) | Thin local data server (a separate process that imports a reader) |
|---|---|---|
| Time to open the largest file | 20 to 29 ms for every file, 206 MB to 2.1 GB: the index reads no component data | not measured: the same index read, plus the server's start-up and a connection |
| One step on screen (read, transfer, colour, upload, draw) | conservative scrub, end to end: (a) **584** steps/s [584 to 767], 1.7 ms per step; (b) **275** [275 to 313], 3.6 ms; (c) **475** [475 to 989, under 40 to 100 % CPU load from other work], 2.1 ms. The read in main is 0.5 to 1.2 ms of a step | the same read, plus one more hop for the same bytes (101 KB for (a) and (c), 957 KB for (b) per nodal step; the measured main→renderer hop costs 0.4 to 1.8 ms for those sizes) |
| A node's history | 100 steps: (a) **2.1** ms [1.3 to 2.1], (b) **3.9** ms [3.8 to 3.9]; 5 000 steps: (c) **60** ms [37 to 60, under load]. A strided read of a contiguous `(T, N)` dataset; chunked datasets in the writer would change it | the same read, in another process |
| Memory | peak 234 to 393 MB, main plus renderer, on files of 206 MB to 2.1 GB: memory follows the step, not the file | the reader's memory moves out of the app's processes |
| Eager whole-history load, for comparison | 205 MB (a), 1.09 GB (b), 2.1 GB (c), against those peaks | the same bytes, in the server's process |
| What only a server adds | none measured | a reader the app cannot run: Python decoders (the MPCO layout, `.ladruno`, derived results such as von Mises, computed on read). Raw HDF5 is not one: h5wasm opened an MPCO file and read a dataset in 4 + 5 ms |
| Failure modes seen | h5wasm's silent open failure (above), refused by `results.ts` | not measured |

### D5 revisit trigger (V4b, #1728)

The maintainer ruled for the in-process lazy read (#1283, 2026-10-11), and
V4b builds on it. Reopen ADR 0112 D5, with the row that shows it, when a
**real** results file (a solve, not a synthetic one):

- scrubs below **30 steps/s** end to end (the "scrub" column above, measured
  with `--mode=measure-results`), or
- peaks above **2 GB** of memory, main plus renderer, while it is open.

Add that file's row to "Rows" above first, with its machine.

### Contour scrub (V4c1, #1756)

The end-to-end scrub with a nodal contour on, in the app's own window: the
model (`<stem>.h5`, written by `scripts/make_viewer_results_fixtures.py
--measure` from the same FEMData, so it pairs by `fem_hash`) with its
results beside it, coloured by `displacement` magnitude over the
whole-history range. Each step is `setResultStep`, the read in main, the IPC,
the step range, the vertex colours of the 2 860 drawn triangles, the upload
and a draw ended by `gl.finish()`; the scrub visits every step once. The
history scan (every step of the three components, read in chunks in main)
runs first and is timed apart. The CPU column is the whole machine's load
(`os.cpus()` ticks): over 1 s idle before the run, and over the scrub.
Same machine as "Results sizes (V4)" above. Runs 1 to 3 are at `fd13d8dd`
(vertex nodes matched by position); runs 4 to 6 at `db36d1eb` (vertex nodes
from `mesh/build.ts`, the code under review), which are the ones to quote.

```powershell
$env:PYTHONPATH = "src"
& C:\Users\nmb\venv\opensees_venv\Scripts\python.exe scripts/make_viewer_results_fixtures.py --measure apeGmshViewer/out/results --only a --only c
cd apeGmshViewer
npm run measure -- out/results/a_maintainer_100.h5     # prints the contour row after the P0 row
npm run measure -- out/results/c_maintainer_5000.h5
```

| run | file | steps | CPU before / during | history scan (ms) | scrub (steps/s) | step median / max (ms) | peak MB main+renderer |
|---|---|---|---|---|---|---|---|
| 1 | (a) | 100 | 32 / 42 % | 39 | 320.1 | 2.90 / 5.7 | 296 (148 + 148) |
| 1 | (c) | 5 000 | 32 / 43 % | 490 | 383.0 | 2.40 / 7.1 | 382 (170 + 213) |
| 2 | (a) | 100 | 46 / 49 % | 52 | 325.8 | 2.80 / 6.0 | 297 (146 + 151) |
| 2 | (c) | 5 000 | 40 / 44 % | 486 | 380.8 | 2.40 / 7.2 | 371 (158 + 214) |
| 3 | (a) | 100 | 48 / 60 % | 49 | 272.6 | 3.50 / 5.8 | 298 (151 + 148) |
| 3 | (c) | 5 000 | 40 / 46 % | 486 | 361.4 | 2.50 / 8.4 | 380 (169 + 211) |
| 4 | (a) | 100 | 59 / 67 % | 52 | 246.0 | 3.80 / 8.3 | 306 (150 + 156) |
| 4 | (c) | 5 000 | 62 / 68 % | 600 | 270.6 | 3.50 / 11.3 | 380 (166 + 215) |
| 5 | (a) | 100 | 54 / 59 % | 53 | 266.6 | 3.60 / 6.2 | 305 (148 + 156) |
| 5 | (c) | 5 000 | 69 / 66 % | 494 | 272.7 | 3.30 / 11.7 | 398 (163 + 235) |
| 6 | (a) | 100 | 59 / 71 % | 57 | 256.8 | 3.80 / 6.6 | 302 (148 + 154) |
| 6 | (c) | 5 000 | 61 / 63 % | 488 | 306.6 | 3.10 / 10.3 | 392 (170 + 222) |
| R | (a) | 100 | n/a / 91 % | n/a | 103 | n/a / 188 | 310 |

Row R is the reviewer's re-measure of (a) at `07e6fd03` (#1761 round 1), at 91 % CPU; the
reviewer reported the scrub, the worst step and the peak, not the other columns.

Ranges and the conservative (worst) value of each, which is the one to quote.
The worst (a) values are the reviewer's run R at 91 % CPU; the worst (c) values
are from runs 4 to 6, under a busier machine (54 to 71 % CPU against 42 to 60 %
for runs 1 to 3). The scrub follows the machine's load more than the code:

| file | scrub (steps/s): range over runs 1 to 6, **worst** | step max (ms), worst | history scan (ms), worst | peak MB, worst | CPU during |
|---|---|---|---|---|---|
| (a) | 103 to 326, **103** | 188 | 57 | 310 | 42 to 91 % |
| (c) | 271 to 383, **271** | 11.7 | 600 | 398 | 43 to 68 % |

- **The D5 revisit trigger does not fire**: the worst scrub, 103 steps/s
  at 91 % CPU, is three times the 30 steps/s floor (one step took 188 ms
  there, so a loaded machine shows single stalls), and the worst peak, 398 MB, is a fifth
  of 2 GB. These are synthetic files, not a solve (the trigger names a real
  file).
- With contours on, the worst scrub is below V4a's worst for the same files
  ((a) 103 against 584, (c) 271 against 475 steps/s): the step range, the
  per-vertex colours and a finished draw (`gl.finish()`, which V4a's
  raw-WebGL apply did not wait for) are now inside each step. Both are
  measured on a loaded machine, and the ranges say how much that moves them.
- The history scan of (c), 5 000 steps of three components (517 MB of
  values), takes 0.5 to 0.6 s, reading about 4 MB per chunk. The peak, 296 to
  398 MB, is above V4a's 234 to 240 MB: this window also holds the model,
  its mesh and its panels, which V4a's blank measuring page did not.

### Deformed contour scrub (V4d, #1765)

The contour scrub above, run again in the same window with the deformed
shape on at true scale: each step also waits for the displacement of every
vertex (through the vertex node ids), the new positions of the drawn faces,
segments and (runs 4 to 6) outline edges written in place, their normals and
bounds, and a finished draw (`gl.finish()`). `npm run measure` prints this
row after the contour row; the commands are the ones above. The files'
synthetic displacement is huge (`id + 0.001 k`), which costs nothing extra.
The history-scan column is not re-timed in the deformed pass (it reads 1 ms
there), so it is left out. Runs 1 to 3 are at `8f440c5d`, with the outline
edges hidden on the deformed mesh; runs 4 to 6 at `5b51405f`, where the edges
follow their nodes (the code under review, the ones to quote). Same machine,
with the contour-only row of the same run beside each:

| run | file | steps | CPU before / during | scrub (steps/s), contour → **deformed** | step median / max (ms), deformed | peak MB main+renderer, deformed |
|---|---|---|---|---|---|---|
| 1 | (a) | 100 | 41 / 40 % | 325.1 → **235.8** | 3.80 / 17.7 | 315 (154 + 161) |
| 1 | (c) | 5 000 | 41 / 40 % | 350.5 → **260.8** | 3.60 / 9.8 | 454 (235 + 218) |
| 2 | (a) | 100 | 33 / 42 % | 286.5 → **240.8** | 3.90 / 7.3 | 321 (154 + 167) |
| 2 | (c) | 5 000 | 42 / 48 % | 368.7 → **247.1** | 3.70 / 10.0 | 400 (169 + 231) |
| 3 | (a) | 100 | 47 / 46 % | 325.2 → **224.4** | 4.20 / 8.4 | 321 (152 + 169) |
| 3 | (c) | 5 000 | 40 / 52 % | 360.9 → **257.2** | 3.60 / 11.4 | 385 (160 + 225) |
| 4 | (a) | 100 | 33 / 33 % | 340.3 → **240.9** | 3.90 / 6.8 | 317 (159 + 159) |
| 4 | (c) | 5 000 | 30 / 40 % | 401.4 → **245.8** | 3.80 / 10.8 | 443 (230 + 213) |
| 5 | (a) | 100 | 37 / 47 % | 344.0 → **221.8** | 4.30 / 8.0 | 319 (157 + 162) |
| 5 | (c) | 5 000 | 34 / 39 % | 403.2 → **247.3** | 3.80 / 10.8 | 393 (157 + 236) |
| 6 | (a) | 100 | 34 / 44 % | 342.6 → **222.6** | 4.30 / 7.7 | 310 (152 + 158) |
| 6 | (c) | 5 000 | 37 / 45 % | 393.8 → **238.2** | 3.90 / 11.5 | 409 (196 + 213) |
| R | (a) | 100 | n/a / 47 % | n/a → **209.3** | n/a / 9.0 | 326 |

Row R is the reviewer's re-measure of (a) at `fca86de6` (#1820 round 1), at
47 % CPU; the reviewer reported the scrub, the worst step and the peak, not
the other columns. It is the worst (a) value, and the one quoted.

Worst over runs 4 to 6 and R (the code under review), and over every run:

| file | deformed scrub (steps/s): runs 4 to 6 and R, **worst** (every run) | step max (ms), worst | peak MB, worst | CPU during |
|---|---|---|---|---|
| (a) | 209 to 241, **209** (209) | 9.0 (17.7) | 326 (326) | 33 to 47 % |
| (c) | 238 to 247, **238** (238) | 11.5 (11.5) | 443 (454) | 39 to 45 % |

- **The D5 revisit trigger does not fire**: the worst deformed scrub, 209
  steps/s (the reviewer's run), is seven times the 30 steps/s floor, and
  the worst peak, 454 MB, under a quarter of 2 GB. The machine was at 33 to
  52 % CPU (V4c1's reviewer run fell to a third of the author's at 91 %).
- The deformed shape costs about 1 ms a step on these files (median 2.5 to
  3.3 ms → 3.6 to 4.3 ms): the per-vertex displacement, the positions of
  2 860 triangles, their normals and the outline edges, and the legend's
  "step loading" line.

### Element contour scrub (V4c2a, #1833)

The contour scrub above with an **element** field on: the first drawable
element field of a verified file (`stress` · `xx`), `element_mean` (the
mean of each element's 6 Gauss points, flat per cell; the runs printed it
under its first name, `gauss_cell_averaged`, renamed before review because
that is Qt's name for another presentation), over the
whole-history range. Each step reads the nodal components and the one Gauss
component in main (one hyperslab per group), sends both over IPC, reduces
the Gauss block per element, joins it to the drawn cells by FEM id (the join
is cached per results read), measures the step range, colours every drawn
primitive and finishes a draw (`gl.finish()`). The second row runs it again
with the deformed shape on at true scale. `npm run measure` prints both rows
after the nodal ones when the results file is verified and has an element
field.

The file is the (a) mesh again, written **stamped** (`element_index_space =
"fem"`) by the real NativeWriter, 100 steps, `displacement_x/y/z` and
`stress_xx`, `stress_yy` at 6 Gauss points of 7 098 wedges (76 MB):

```powershell
$env:PYTHONPATH = "src"
& C:\Users\nmb\venv\opensees_venv\Scripts\python.exe scripts/make_viewer_results_fixtures.py --elements-measure apeGmshViewer/out/elements
cd apeGmshViewer; npm run measure -- out/elements/e_solid_100.h5
```

Same machine as the V4c1 and V4d rows, at `b8f69556`. The history scan is
timed in the first pass only (the deformed pass finds it done: 1 ms).

| run | field | CPU before / during | history scan (ms) | scrub (steps/s) | step median / max (ms) | peak MB main+renderer |
|---|---|---|---|---|---|---|
| 1 | element stress xx, element_mean | 31 / 34 % | 66 | 253.2 | 3.70 / 6.3 | 360 (164 + 196) |
| 1 | the same, deformed ×1 | 27 / 26 % | n/a | 201.1 | 4.70 / 7.8 | 360 (157 + 204) |
| 2 | element stress xx, element_mean | 20 / 23 % | 66 | 275.6 | 3.40 / 6.5 | 350 (166 + 185) |
| 2 | the same, deformed ×1 | 19 / 33 % | n/a | 184.5 | 4.90 / 9.5 | 355 (158 + 197) |
| 3 | element stress xx, element_mean | 20 / 27 % | 65 | 274.2 | 3.40 / 5.9 | 351 (170 + 181) |
| 3 | the same, deformed ×1 | 24 / 29 % | n/a | 192.1 | 4.90 / 8.2 | 357 (166 + 191) |
| R | element stress xx, element_mean | 39 / 53 % | n/a | 241.2 | n/a / 6.9 | 358 |
| R | the same, deformed ×1 | 28 / 34 % | n/a | 192.6 | n/a / 9.5 | 356 |

Row R is the reviewer's re-measure at the head under review, `ee8440b3`
(#1860), on the same file (e_solid_100: 7 098 wedges x 6 Gauss points, 100
steps), at 39 / 53 % CPU (element pass) and 28 / 34 % (deformed pass); the reviewer reported the scrub, the worst step,
the peak and the CPU load, not the other columns.

Worst over every row (runs 1 to 3 and R): element scrub **241** steps/s
(R; worst step 6.9 ms, R), deformed element scrub **185** steps/s (run 2;
worst step 9.5 ms, run 2 and R), peak **360 MB** (run 1), at 23 to 53 % CPU
during the scrub. The nodal rows of the same
runs read 339 (nodal) and 230 (nodal, deformed) steps/s.

- **The D5 revisit trigger does not fire**: the worst element scrub, 185
  steps/s deformed, is six times the 30 steps/s floor, and the peak, 360 MB,
  under a fifth of 2 GB.
- An element field costs about 1 ms a step over the nodal contour on this
  file (median 2.8 → 3.4 to 3.7 ms): the Gauss block (7 098 × 6 values) over
  IPC, its per-element mean, and the per-cell colours.

### Element contour scrub carried to the nodes (V4c2b, #1875)

The element scrub above, in each node-located draw mode: `cell_averaged`
(on this 6-point file, `element_mean_averaged`: each element's mean averaged
at the nodes), `gauss_node` (the 6 Gauss points extrapolated to the 6 wedge
corners by the pseudo-inverse of the linear wedge shape functions, averaged
at the nodes) and `gauss_node_discrete` (the same, not averaged). Each step
also carries the Gauss block through the field's plan (built once per join
and mode), measures the step range on the values drawn, and colours every
drawn vertex from its own element's corner. The history scan carries every
step through the same plan in main. `npm run measure` prints the three rows
after the V4c2a element rows.

Same file and command as the V4c2a rows (e_solid_100: 7 098 wedges x 6 Gauss
points, 100 steps), same machine, at `04d1bfa4` plus the measure fix below.

| run | field | CPU before / during | history scan (ms) | scrub (steps/s) | step median / max (ms) | peak MB main+renderer |
|---|---|---|---|---|---|---|
| 1 | element stress xx, element_mean_averaged | 47 / 52 % | (9, see below) | 185.8 | 4.90 / 18.8 | 354 (154 + 200) |
| 1 | element stress xx, gauss_node | 51 / 37 % | (9) | 180.6 | 5.00 / 15.1 | 377 (181 + 196) |
| 1 | element stress xx, gauss_node_discrete | 32 / 39 % | (7) | 192.7 | 4.70 / 12.6 | 375 (171 + 204) |
| 2 | element stress xx, element_mean_averaged | 24 / 21 % | 69 | 250.2 | 3.70 / 9.3 | 368 (161 + 207) |
| 2 | element stress xx, gauss_node | 22 / 32 % | 110 | 212.5 | 4.40 / 11.1 | 352 (157 + 195) |
| 2 | element stress xx, gauss_node_discrete | 18 / 35 % | 90 | 211.6 | 4.20 / 17.3 | 361 (169 + 192) |
| 3 | element stress xx, element_mean_averaged | 36 / 38 % | 114 | 214.3 | 4.60 / 11.4 | 358 (165 + 193) |
| 3 | element stress xx, gauss_node | 27 / 25 % | 111 | 234.2 | 4.00 / 9.5 | 374 (165 + 210) |
| 3 | element stress xx, gauss_node_discrete | 23 / 38 % | 88 | 215.0 | 4.40 / 10.5 | 357 (158 + 199) |
| 4 | element stress xx, element_mean_averaged | 30 / 45 % | 91 | 201.7 | 4.70 / 11.0 | 363 (167 + 196) |
| 4 | element stress xx, gauss_node | 43 / 36 % | 136 | 197.9 | 4.80 / 10.3 | 372 (168 + 204) |
| 4 | element stress xx, gauss_node_discrete | 29 / 39 % | 109 | 199.2 | 4.80 / 10.1 | 354 (167 + 187) |

Run 1's history-scan column is not a measurement: its wait accepted the
scan of the mode measured before (the keys differ only in the mode), so it
timed nothing. The measure now waits for the scan whose key is the one on
screen (`renderer/app.ts` `measureContour`), and runs 2 to 4 time the real
scan (88 to 136 ms, against 65 to 67 ms for the element mean). Run 1's
scrub columns are unaffected (the scrub starts after the wait).

Worst over every row: node-located scrub **180.6** steps/s (run 1,
`gauss_node`), worst step **18.8 ms** (run 1, `element_mean_averaged`), peak
**377 MB** (run 1), at 21 to 52 % CPU during the scrub. The V4c2a rows of
the same runs read 232 to 282 (element_mean) and 170 to 190 (deformed)
steps/s.

- **The D5 revisit trigger does not fire**: the worst node-located scrub,
  181 steps/s, is six times the 30 steps/s floor, and the peak, 377 MB, under
  a fifth of 2 GB.
- Carrying the field to the nodes costs about 0.5 to 1 ms a step over the
  element mean on this file (median 3.3 to 4.3 → 3.7 to 5.0 ms): one
  (6 x 6) matrix product per element, the nodal average, and per-vertex
  colours instead of per-cell ones.

### Section planes in the deformed scrub (V4e1, #1834)

The deformed contour scrub above, run once more in the same window with
**six section planes cutting** (ADR 0083 C-LIMIT's maximum): one per face of
the reference box, each 20 % of its extent inside it (normals ±X, ±Y, ±Z),
so every plane cuts. Every drawn material carries the six planes, so each
fragment is tested against all six; the planes are put on the materials
before every render (a scene traversal), and the step is otherwise the
deformed step above. `npm run measure` runs it last, after the element
rows; main prints no row for it, so it is read from the result JSON
(`clip`) the run writes under the temp directory. The history scan is
already done (1 ms), so it is left out.

The file is (a), `a_maintainer_100` (4 312 nodes, 2 860 drawn triangles,
100 steps), written by `scripts/make_viewer_results_fixtures.py --measure
apeGmshViewer/out/results --only a`, at `5235c5e8`. **Another machine** than
the rows above: Windows 11 IoT Enterprise LTSC 2024, NVIDIA GeForce RTX 3070
through ANGLE on Direct3D 11, the same 1600 x 1000 window. The two other
scrubs of the same run are beside it:

| run | CPU before / during (planes) | scrub (steps/s): contour, deformed, **deformed + 6 planes** | step median / max (ms), 6 planes | peak MB main+renderer, 6 planes |
|---|---|---|---|---|
| 1 | 16 / 34 % | 266.6, 142.6, **191.2** | 4.80 / 17.4 | 309 (147 + 162) |
| 2 | 18 / 18 % | 272.1, 192.4, **136.2** | 4.80 / 32.8 | 319 (150 + 169) |
| 3 | 18 / 23 % | 268.9, 188.5, **176.1** | 4.50 / 20.4 | 310 (147 + 163) |

Worst over the three runs: **136** steps/s with six planes (run 2; worst
step 32.8 ms), against 143 steps/s for the deformed scrub without planes
(run 1), peak 319 MB, at 18 to 34 % CPU.

- **The D5 revisit trigger does not fire**: the worst scrub with six planes
  cutting, 136 steps/s, is four times the 30 steps/s floor, and the peak,
  319 MB, under a sixth of 2 GB.
- The planes cost nothing measurable here: the median step is 4.5 to 4.8 ms
  with them and 4.6 to 4.8 ms without, and the scrub's spread between runs
  (143 to 192 steps/s without planes) is larger than any difference. The
  worst single steps (17 to 43 ms, with and without planes) are isolated
  outliers; the medians do not move.

### Section planes and their gizmos in the deformed scrub (V4e2, #1903)

The V4e1 scrub above, run again with the six planes' **gizmos drawn** (shown
by default; `measureContour` now also refuses to run unless six gizmos are
drawn). Each gizmo is a translucent quad, its outline, and an arrow drawn
over the model: four objects per plane, placed by their transforms (a scrub
step moves no gizmo, because the planes and the reference box do not change).
The clip stamping skips the gizmo subtree. The row is read from the result
JSON (`clip`), as before.

The file is (a), `a_maintainer_100` (4 312 nodes, 2 860 drawn triangles, 100
steps), regenerated by `scripts/make_viewer_results_fixtures.py --measure
apeGmshViewer/out/results --only a`, at `218de6bf`. The machine is the V4e1
one: Windows 11 IoT Enterprise LTSC 2024, NVIDIA GeForce RTX 3070 through
ANGLE on Direct3D 11, canvas 1584 x 961. The two other scrubs of the same
run are beside it:

| run | CPU before / during (planes) | scrub (steps/s): contour, deformed, **deformed + 6 planes + 6 gizmos** | step median / max (ms), planes + gizmos | peak MB main+renderer, planes + gizmos |
|---|---|---|---|---|
| 1 | 29 / 39 % | 316.3, 226.8, **186.9** | 4.90 / 16.7 | 330 (148 + 181) |
| 2 | 25 / 30 % | 331.1, 225.1, **207.2** | 4.60 / 10.2 | 335 (150 + 185) |
| 3 | 28 / 37 % | 327.3, 223.5, **196.7** | 4.60 / 22.4 | 334 (146 + 188) |

Worst over the three runs: **187** steps/s with six planes and six gizmos
(run 1), against 224 steps/s for the deformed scrub without planes (run 3),
peak 335 MB, at 30 to 39 % CPU.

- **The D5 revisit trigger does not fire**: 187 steps/s is six times the
  30 steps/s floor, and the peak, 335 MB, is under a sixth of 2 GB.
- The planes with their gizmos cost about 0.5 ms a step at the median (4.6 to
  4.9 ms, against about 4.1 ms for the deformed scrub alone in these runs).
  That is the V4e1 cost (4.5 to 4.8 ms) within the spread between runs, so the
  gizmos add nothing measurable.

### Six capped section planes in the deformed scrub (V4e3, #1904)

The V4e2 scrub above, run once more with the six planes **capped** ("Contour
on cut face" on): at every step each plane's cap is sliced again from the
7 098 wedges (deformed, carrying the step's contour) and trimmed by the five
other planes, then recoloured and uploaded. The `clip` row of the same run
turns the caps off, so it stays comparable with the V4e1 and V4e2 rows. The
measured file's displacement is synthetic (the node id plus a ramp, thousands
of model lengths), so at true scale the deformed solid leaves every plane and
nothing is cut; the capped scrub deforms it at **×1e-6**, where the six planes
cut it. `measureContour` refuses to run unless six caps show, every step's
caps show that step (`capsSettled`), and the scrub made exactly 6 slices per
step (594 over 99 steps: one per plane per step, none per intermediate state
change). The row is read from the result JSON (`caps`); main prints no row
for it.

The file is (a), `a_maintainer_100` (4 312 nodes, 7 098 wedges, 100 steps),
regenerated by `scripts/make_viewer_results_fixtures.py --measure
apeGmshViewer/out/results --only a`, at `4eb42888` (runs 1 and 2) and
`50d108ac` (run 3: the same `src/`, merged with V4e2's review head). The
machine is the V4e1 and V4e2 one: Windows 11 IoT Enterprise LTSC 2024, NVIDIA
GeForce RTX 3070 through ANGLE on Direct3D 11, canvas 1584 x 961. Each cap
pass draws 2 100 cap triangles.

| run | CPU before / during (caps) | scrub (steps/s): contour, deformed, deformed + 6 planes, **deformed ×1e-6 + 6 capped planes** | step median / max (ms), capped | peak MB main+renderer, capped |
|---|---|---|---|---|
| 1 | 52 / 48 % | 326.9, 208.6, 204.3, **88.6** | 10.6 / 18.2 | 457 (154 + 303) |
| 2 | 31 / 35 % | 343.6, 239.2, 202.9, **99.1** | 9.6 / 16.6 | 452 (156 + 296) |
| 3 | 27 / 34 % | 298.6, 223.8, 197.3, **92.3** | 10.0 / 17.2 | 398 (154 + 243) |

Worst over the three runs: **88.6** steps/s with six capped planes (run 1;
worst step 18.2 ms), peak 457 MB.

- **The D5 revisit trigger does not fire**: 88.6 steps/s is three times the
  30 steps/s floor, and the peak, 457 MB, under a quarter of 2 GB.
- The caps cost about 5 to 6 ms a step at the median (9.6 to 10.6 ms, against
  4.5 to 4.7 ms for the same scrub uncapped). In Node, on this file, the cap
  pass is 1.3 ms of inputs (the drawn cells, the node table deformed, the
  corner values) and 2.5 ms for the six slices; the rest is the cap meshes'
  colours and upload. A first version, which allocated a point per corner of
  every cell (cut or not), a material per cap per step, and computed the
  displacement again while the step's range was still on its way, ran the
  capped scrub at 52 to 63 steps/s; those three are gone.
- The renderer's peak grows by 60 to 140 MB over the uncapped scrub: each
  step makes six new cap geometries (the previous ones disposed), and the
  garbage they leave is collected late.

### The `.ladruno` read beside the native file (V4L-c, #2129)

ADR 0122 makes the fork-written `.ladruno` the canonical results file. The
fork writes its datasets chunked and deflated; `NativeWriter` writes
contiguous ones. This row measures what that costs the viewer.
`npm run measure -- <stem>.h5` with a `<stem>.ladruno` beside the model
prints one row per results file of the set. The `.ladruno` is always
measured. `<stem>.results.h5` of the same run is measured too when it exists.
Main does the timing after the orbit, through the readers the app uses
(`reader/ladruno.ts`, `reader/results.ts`), and closes the renderer's handle
on the file first:

- **index**: open to a full index (`openLadruno` / `openResults`). No
  component data is read.
- **one step**: the translational displacement components (`DISPLACEMENT/Ux,
  Uy, Uz`; `displacement_x, y, z`) at the middle step. **cold** is the first
  read in the process; **warm** is the median of 21 repeats. The OS file cache
  was not flushed, so cold means a cold HDF5, not a cold disk.
- **layout**: the chunk shape and filters of the displacement dataset that
  the step reads.

The run is a real one. A 1 m elastic cube (E = 30 GPa, nu = 0.2) was meshed
with 15 x 15 x 15 transfinite `stdBrick`s (4 096 nodes, 3 375 elements),
fixed at the base and loaded on the top face. It ran 500 LoadControl steps
on the fork build the opensees venv imports (`79e0623670`). That build is
older than `FORK_PIN` (`ladruno-v20261017`, `100eb9ae`), so these rows do not
show the chunk layout a pin build writes. The bridge emitted
the model live. A `recorder ladruno -N displacement` wrote `block.ladruno`,
and `DomainCapture` wrote `block.results.h5` from the same steps. `ops.h5`
saved `block.h5`, and `stamp_provenance` stamped the `.ladruno`, so it pairs
with the model by `model_hash`. The files are not committed. The machine is
the V4e1 to V4e3 one: Windows 11 IoT Enterprise LTSC 2024, Intel Core
i7-13700KF, NVIDIA GeForce RTX 3070, Samsung 980 PRO NVMe SSD. Three runs, one
after the other, on 2026-10-19, with the code of V4L-c (#2129).

| run | file | size (MB) | steps | nodes | layout | index (ms) | one step cold / warm (ms) |
|---|---|---|---|---|---|---|---|
| 1 | `block.ladruno` | 24.78 | 500 | 4096 | chunks [2, 4096, 3], shuffle, deflate | 1.8 | 1.85 / 1.69 |
| 1 | `block.results.h5` | 48.36 | 500 | 4096 | contiguous | 3.2 | 0.52 / 0.34 |
| 2 | `block.ladruno` | 24.78 | 500 | 4096 | chunks [2, 4096, 3], shuffle, deflate | 3.9 | 4.05 / 4.03 |
| 2 | `block.results.h5` | 48.36 | 500 | 4096 | contiguous | 7.6 | 1.01 / 0.70 |
| 3 | `block.ladruno` | 24.78 | 500 | 4096 | chunks [2, 4096, 3], shuffle, deflate | 4.1 | 4.28 / 3.89 |
| 3 | `block.results.h5` | 48.36 | 500 | 4096 | contiguous | 7.8 | 1.24 / 0.70 |

Runs 2 and 3 took about twice run 1's time on both files: other sessions
held the machine. The ratios between the two files repeat across the three
runs:

- **One warm step costs the `.ladruno` 4.97 to 5.76 times the native read**
  (1.69, 4.03 and 3.89 ms against 0.34, 0.70 and 0.70 ms). **One cold step
  costs it 3.45 to 4.01 times** (1.85, 4.05 and 4.28 ms against 0.52, 1.01 and
  1.24 ms). The reader slices each component
  out of the one `(T, N, 3)` `DATA` on its own (`[step, :, col]`). Each of the
  three slices therefore inflates the same 2-step chunk, about 196 KB of
  float64. A single slice of all three columns would inflate that chunk once.
  This row does not measure that change.
- **The `.ladruno` index takes about half the native one's time** (1.8 to
  4.1 ms against 3.2 to 7.8 ms). These runs do not show why.
- **The `.ladruno` is half the size on disk** (24.8 MB against 48.4 MB for the
  same 6.1 M float64 values).
- Runs 1 and 3 also printed the contour scrub rows for the `.ladruno`: 203.0
  and 115.3 steps/s plain, 158.5 and 90.4 steps/s deformed. Every rate is
  above the 30 steps/s floor of the D5 revisit trigger.

### One `.ladruno` step in one hyperslab (#2202)

`LadrunoFile.readNodalStep` now reads columns `c0..c1` of each `DATA` the
step needs in one slice, `[step, :, c0:c1]`, and splits the columns in
memory (`reader/ladrunoNodal.ts`). Before, it sliced `[step, :, col]` once per
component, so the three displacement components inflated the same 2-step
chunk three times. The values are bit-identical (`test/results/ladruno.test.ts`).

The method is V4L-c's: `npm run measure -- block.h5`, the same columns, the
same machine. The V4L-c files were not kept, so the run was rebuilt from the
recipe in the V4L-c section: the same cube, mesh, 500 LoadControl steps,
recorder and `DomainCapture`, on the same fork build (`79e0623670`). It
wrote the same layout (`DATA` (500, 4096, 3) float64, chunks [2, 4096, 3],
shuffle, deflate). Only the load differs, so the `.ladruno` is 24.72 MB, not
24.78. The **before** rows run the reader at the head of #2205, the code
V4L-c measured, and they reproduce V4L-c run 1 (1.84 / 1.68 ms against
1.85 / 1.69). The **after** rows run #2202. The six runs alternated on the
same files, in the order after 1, before 1, after 2, before 2, after 3,
before 3, on 2026-10-19.

| run | reader | file | index (ms) | one step cold / warm (ms) | scrub plain / deformed (steps/s) |
|---|---|---|---|---|---|
| 1 | after (#2202) | `block.ladruno` | 4.1 | 0.78 / 0.63 | 178.0 / 129.3 |
| 1 | after (#2202) | `block.results.h5` | 13.9 | 1.24 / 0.41 | |
| 1 | before (#2205) | `block.ladruno` | 1.8 | 1.84 / 1.68 | 204.4 / 163.0 |
| 1 | before (#2205) | `block.results.h5` | 3.9 | 0.51 / 0.31 | |
| 2 | after (#2202) | `block.ladruno` | 1.9 | 0.73 / 0.62 | 265.0 / 186.5 |
| 2 | after (#2202) | `block.results.h5` | 4.4 | 0.75 / 0.36 | |
| 2 | before (#2205) | `block.ladruno` | 1.8 | 1.82 / 1.81 | 204.8 / 155.4 |
| 2 | before (#2205) | `block.results.h5` | 4.7 | 0.56 / 0.38 | |
| 3 | after (#2202) | `block.ladruno` | 1.9 | 0.76 / 0.65 | 243.5 / 184.7 |
| 3 | after (#2202) | `block.results.h5` | 4.1 | 0.61 / 0.36 | |
| 3 | before (#2205) | `block.ladruno` | 1.9 | 2.78 / 1.80 | 194.5 / 150.9 |
| 3 | before (#2205) | `block.results.h5` | 4.2 | 0.55 / 0.36 | |

Other sessions held the machine during after 1 (93 to 97 % CPU before and
during its scrub, against 25 to 49 % in the other runs), so its native read
and its scrub rates read high and low.

- **One warm `.ladruno` step drops from 1.68 to 1.81 ms to 0.62 to 0.65 ms**,
  2.7 to 2.9 times less run by run. One cold step drops from 1.82 to 2.78 ms to 0.73 to
  0.78 ms. The native read does not change (its reader is not touched).
- **One warm step now costs the `.ladruno` 1.54 to 1.81 times the native
  read** (0.63, 0.62 and 0.65 ms against 0.41, 0.36 and 0.36 ms), down from
  4.76 to 5.42 times in the before rows. These runs do not split what
  remains between the one inflate per step and the rest of the read.
- **The plain scrub rises from 194.5 to 204.8 steps/s to 243.5 to 265.0**
  in runs 2 and 3, and the deformed one from 150.9 to 163.0 to 184.7 to
  186.5. A scrub step is more than the read (the contour and the render), so
  it gains less than the read.

### The `.ladruno` history scan in one hyperslab per `DATA` (#2270)

`LadrunoFile.readNodalRows`, the read the contour's history scan makes in
main, now reads columns `c0..c1` of each `DATA` over the chunk's steps in one
slice, `[k0:k1, :, c0:c1]`, through #2202's `readColumnsBySlab`. Before, it
sliced `[k0:k1, :, col]` once per component, so the magnitude scan of the
three displacement components inflated every 2-step chunk of the history
three times. The values are bit-identical (`test/results/ladruno.test.ts`).
A one-component scan reads the same one column as before.

The method is #2202's: `npm run measure -- block.h5`, the same machine, and
the **history scan (ms)** column of the `.ladruno` contour row (the
`DISPLACEMENT` magnitude over the whole-history range, timed from the
dispatch to the scan's `done`, in 20 ms polls). The files are **kept**, not
rebuilt: #2202's rebuild of the V4L-c run (`block.ladruno`, 24.72 MB,
`DATA` (500, 4096, 3) float64, chunks [2, 4096, 3], shuffle, deflate),
copied unchanged. The scan reads 40 steps a chunk (main's 4 MB budget). The
**before** rows run the reader at `6ae712a6` (main, with #2202), the
**after** rows this change; nothing else differs. The six runs alternated,
after 1, before 1, after 2, before 2, after 3, before 3, on 2026-10-20.

| run | reader | history scan (ms) | CPU before / during | scrub plain / deformed (steps/s) |
|---|---|---|---|---|
| 1 | after (#2270) | 423 | 33 / 25 % | 158.4 / 109.9 |
| 1 | before (`6ae712a6`) | 1093 | 7 / 14 % | 166.0 / 113.9 |
| 2 | after (#2270) | 444 | 8 / 16 % | 160.5 / 113.6 |
| 2 | before (`6ae712a6`) | 998 | 6 / 16 % | 161.9 / 108.1 |
| 3 | after (#2270) | 436 | 11 / 19 % | 167.5 / 116.4 |
| 3 | before (`6ae712a6`) | 988 | 25 / 24 % | 159.9 / 113.2 |

The reads alone, in Node, on the same file: the scan's 13 `readNodalRows`
calls of three components, seven fresh opens each, the readers alternated
before, after, before. Before: medians 429 and 433 ms (425 to 575). After:
median 157 ms (154 to 167).

- **The history scan drops from 988 to 1093 ms to 423 to 444 ms**, 2.3 to
  2.6 times less run by run. The reads alone drop from about 430 ms to
  157 ms, 2.7 times less: each chunk is inflated once, not three times.
- **The scrub does not change** (158.4 to 167.5 steps/s after, 159.9 to
  166.0 before): its step read is `readNodalStep`, which #2202 already
  changed.
- #2202's runs on these files printed a history scan of 509 to 528 ms (874
  under load) for the same `readNodalRows` that the before rows here run at
  988 to 1093 ms. These runs do not explain the gap; the comparison above
  is between readers alternated in one session.

### A partitioned `.ladruno` set read once per part (#2297): no timed row

`LadrunoPartSet.readNodalRows` now reads each part once for every requested
component, and scatters each part's columns into the set's node index in
memory. Before, it read each part once per component. That is the
partitioned case of #2202 and #2270: N components of one `DATA` on P parts
were N x P slices of it, and are now P. The values are bit-identical to the
per-component stitch (`test/results/ladrunoParts.test.ts`, "#2297").

This section has no timed row, because no partitioned measure set exists.
The kept measure files, `block.h5` and `block.ladruno`, are single files.
The only `.part-N.ladruno` set is the committed fixture
`fixtures/ladruno_parts2d.part-{0,1}.ladruno`: 3 nodes and 2 steps, too
small to time. The evidence is the slice count instead. On that set,
`test/results/ladrunoParts.test.ts` counts the slices of each `DATA` for a
four-component read. The count is 2 for its 2 parts and 3 for a scratch
3-part copy. With the per-component loop restored, the count is 4 for
`DISPLACEMENT`'s two components on 2 parts. A timed row needs a partitioned
run as large as V4L-c's `block.ladruno`.

## MPM particles: the points layer (ADR 0134 D5, M2-S4 #2983)

The row ADR 0134 D5 asks for, at 10⁵ and 10⁶ particles: the time to the first
frame, the rate of a scrub through the outputs, and the memory. ADR 0112's
data server is considered only if these numbers demand it.

### Machine (not the P0 machine above)

| Item | Value |
|---|---|
| OS | Windows 11 IoT Enterprise LTSC 2024 10.0.26100 |
| CPU / RAM | Intel Core i7-13700KF, 64 GB |
| GPU | NVIDIA GeForce RTX 3070 |
| Window | 1280 x 800 page (`PARTICLE_WINDOW`, src/main/modes/measure.ts), hidden, 60 Hz vsync |
| Stack | Electron 44.5.1, three.js r186, h5wasm 0.10.3, Node 24.14 |

### Method

- **Files.** `node scripts/mpmScale.ts <particles> 10 <out.ladruno>` grows the
  fork's fixture `tests/fixtures/mpm/particles_v1m2.ladruno` to a 2-D block of
  N particles, 10 outputs, every particle in every output (S = 10 N rows),
  POSITION and `STATE_eqPlasticStrain` (NaN on one particle in four) float64,
  chunked one output per chunk as the fork writes them. The script reads the
  file back through reader/ladruno.ts before it keeps it. 10⁵: 32.8 MB;
  10⁶: 328.1 MB.
- **Run.** `npm run measure -- <file.ladruno>` (src/main/modes/measure.ts
  `particleRun`): the page opens the file as a human's window would, with no
  model, coloured by POSITION/y.
- **first frame**: from the launcher starting Electron to the first particle
  frame on screen (two animation frames after the effects pushed it). It
  includes Electron start-up, the index read, one output's hyperslab read in
  main, the IPC copy and the buffer fill.
- **scrub**: `setParticleOutput` to the next output, wait until its frame is
  read and pushed (**read**), then until it is on screen (**on screen**), for
  6 s, cycling the 10 outputs. The rate is outputs on screen per second; it is
  capped at 30 by the two-animation-frame wait at 60 Hz.
- **memory**: working sets (main + renderer) and the GPU process, at the first
  frame and after the scrub (`app.getAppMetrics`).

### Rows

Commit e0771b95a (the slice branch). The 10⁵ file measured twice (the first
run cold, after the file was written), the 10⁶ file twice.

| date | file | size (MB) | particles | outputs | colour | first frame (ms) | scrub (outputs/s) | median output read / on screen (ms) | memory MB main+renderer at first frame | after scrub |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-11-14 | mpm_1e5.ladruno | 32.8 | 100,000 | 10 | POSITION/1 | 1020 | 29.9 (180 in 6011 ms) | 22.4 / 33.3 | 270 (159 + 111), GPU 101 | 343 (210 + 133), GPU 103 |
| 2026-11-14 | mpm_1e5.ladruno | 32.8 | 100,000 | 10 | POSITION/1 | 489 | 29.9 (180 in 6011 ms) | 22.6 / 33.3 | 272 (159 + 113), GPU 101 | 344 (206 + 138), GPU 103 |
| 2026-11-14 | mpm_1e6.ladruno | 328.1 | 1,000,000 | 10 | POSITION/1 | 872 | 3.5 (22 in 6277 ms) | 275.9 / 283.5 | 545 (334 + 210), GPU 132 | 533 (305 + 228), GPU 135 |
| 2026-11-14 | mpm_1e6.ladruno | 328.1 | 1,000,000 | 10 | POSITION/1 | 866 | 3.5 (21 in 6043 ms) | 277.2 / 283.6 | 552 (342 + 210), GPU 133 | 536 (308 + 229), GPU 133 |

### Reading

- **10⁵ is interactive.** The scrub runs at the 30 outputs/s ceiling of the
  wait; an output is read and pushed in about 22 ms.
- **10⁶ scrubs at 3.5 outputs/s, and the read is the cost.** Of the 283 ms
  an output takes, 276 ms is before the frame is pushed and about 7 ms is
  drawing it. Timed alone in Node (`ResultsHost.readParticleOutput` on the
  same file), the main-process read is 197 to 217 ms for POSITION, and 405
  to 420 ms with a second field, because each field's `readOutput` reads and
  checks the output's `ID` slab again (the int64 ids read as BigInt, each
  safe-checked, then looked up in the registry). The rest is the IPC copy of
  16 MB and the buffer fill.
- **Memory stays at one output.** 10x the particles costs about 2x the
  renderer working set (111 to 210 MB) and the scrub does not grow it: the
  layer reuses its buffers, and no history is held.
- **No data server yet.** The 10⁶ cost is the id path of the reader, which
  can read the ids once per output for all fields asked and convert them
  without BigInt; that is a reader change, measured again before ADR 0112's
  data server is weighed.

## Profiler (`npm run profile`)

`npm run measure` answers "is it interactive" with one row per model.
`npm run profile -- <model.h5>` answers "where does the time go": it drives a
real window through named scenarios and names the functions that cost most.
Each run writes `result.json` (machine-readable, `version: 1`) and a ranked
`summary.md`, by default into `out/profile/<stem>-<time>/`.

### Why a separate command, not more `measure` rows

`measure` runs inside the app: its scenarios are code in
`src/renderer/app.ts` and `src/main/main.ts`, and a new scenario is a change
to both (and to `launch.mjs`, which refuses any flag it does not know). The
profiler runs outside the app instead. It starts the ordinary `view` mode with
`--remote-debugging-port` and `--inspect`, and drives it over the DevTools
protocol, as a user would: real mouse events through
`Input.dispatchMouseEvent`, real clicks on the legend and the scrubber. So it
measures the shipped code paths, needs no hook in the viewer, and does not
change viewer behaviour. The two commands share the PNG reader
(`test/spec/png.ts`) and nothing else; `measure` stays the ledger of rows
above.

### How it runs

1. It starts Electron in `view` mode with no file, on a scratch
   `--user-data-dir` that it deletes at the end, so the owner's profile and
   localStorage are untouched. Window occlusion and background throttling
   are switched off, so a covered window still paints.
2. It arms a one-shot breakpoint on the first statement of `Store.dispatch`
   in `dist/renderer.js`. At the first dispatch it installs the probe
   (`scripts/profile/probe.ts`) with the store as `this`, removes the
   breakpoint and disables the debugger. The probe wraps each subscriber for
   the length of one dispatch and times it, counts events by type, and
   records the `requestAnimationFrame` intervals and long tasks.
3. It opens the file with a second start on the same profile (`--file=`):
   the app's own single-instance path for "Open with". Load is timed from
   that hand-over to the first frame painted with the mesh.
4. Each scenario runs between `Profiler.start` and `Profiler.stop` on both
   the renderer and the main process (200 us sampling; 1 ms for load). The
   profiles are mapped to `src/` through `dist/*.map`. The tool's own page
   code is named `agv-probe` and taken out of every number.
5. Each scenario then proves that it did something. The store must show the
   change (the step it walked to, the field it picked, the scan of that
   field). A visual scenario must also change at least 0.05% of the
   viewport's pixels. Otherwise the scenario is `no-effect`, and the run
   exits 1.

| scenario | what it does |
|---|---|
| `load` | the file handed over, to the first painted frame of the mesh |
| `orbit` | right-drag over the canvas, 120 mouse moves; per op is per move |
| `store-event-mesh` | 40 `hover` events on and off: the cheapest real store change, and the cost of every subscriber per event |
| `enter-results` | a click on the results phase, to the first step shown |
| `contour-on` | a click on **contour**, to the whole-history scan of the picked field done and painted |
| `scrub` | clicks on step +1 on the longest stage, each to its step painted |
| `switch-contour`, `switch-contour-element` | the legend's field picker to another nodal field, then to an element (Gauss) field, each to its own scan done |
| `toggle-deformed` | clicks on **deformed**, on and off; if the shape is below a pixel at true scale, the scale is raised first (×10 steps) and stated |
| `play` | **play** on the longest stage, up to 10 s, with every frame on screen recorded and judged for flicker |
| `drag-slider` | a real mouse drag of the step slider from 10% to 90% of its track, recorded the same way; it must end near the pointer's step |
| `orbit-contour` | the orbit again, with results, contour and deformed shape on |
| `hover` | mouse moves over the canvas with a line diagram on; skipped, with the reason, on a stage with no line stations, where hover does nothing |
| `store-event-results` | the store event again, with results and contour on |

A scenario that cannot run on a model is `skipped` with its reason (one
step, one nodal field, no element field, no line stations, no results).

### Reading the result

- **status**: `ok`; `slow`, which means it finished over its budget and the
  time shown is the true time (never a timeout); `skipped`; `no-effect`; or
  `failed`. A wait ends only at `--hard-cap` (default 1800 s), and it reads
  the state once more first, so a job that finished is never reported as
  unfinished (#2669 item 4). `failed` names what the wait last saw. A
  contour the legend refuses ("Refused:", "Nothing to colour:", or "Not
  drawn:" for 30 s) ends its wait at once and is `skipped`, quoting the
  legend. It is never `ok`: the no-data grey changes pixels, so pixels alone
  would pass it. If
  the app exits mid-run, the scenario in flight and every later one are
  `failed`, and `result.json` is still written, marked as cut short; a call
  that never settles fails the run instead of exiting 0.
- **per op**: the median of the repetitions (`--reps`, default 5, always odd
  so a toggle ends changed).
- **renderer busy / main busy**: sampled time that was not idle, in ms.
  **GC %** is the renderer's garbage collection as a share of busy time.
- **machine %**: the whole machine's busy share over the scenario (from
  `os.cpus()`). Above 70% the summary marks the scenario noisy; treat its
  times as upper bounds, and compare runs, never one run.
- **subscribers**: the median ms of each subscriber per event, named
  `file:function:line` where the function is defined. A subscriber that
  costs tens of ms here costs that on every hover, camera move and step.
- `--keep-profiles` also writes each scenario's `.cpuprofile`, for the
  DevTools Performance panel.

Limits: the JS profile has no GPU time (fps is the only GPU-side number); the
page clock is quantised to 0.1 ms, so sub-0.1 ms subscribers read 0; the
window appears on the desktop, and a real mouse over it adds events; and
`view` mode takes a single-instance lock per profile, which the scratch
profile keeps private to the run.

### First findings (2026-11-02, commit 9f15eede)

Machine: i7-13700KF (24 logical cores), RTX 3070 through ANGLE on Direct3D 11,
canvas 1584 x 961 at 1x. Other sessions were loading the machine, so each
model ran at least twice at different loads. The two runs bracket each
number below: the first run at about 100% busy, the second at 30 to 70%.
`frame_04b` (24 cells) has no scenario above 60 ms per operation; nothing
there is worth fixing. `tims_c3b` (#2670) was not run.

| # | bottleneck | where | measured | proposed fix |
|---|---|---|---|---|
| 1 | The model read is quadratic in a group's children. `has()` re-lists `g.keys()` on every probe, and `group()` / `dataset()` call it for each child, so `readSidePartitioned` and `readLoads` are O(n²). | `src/reader/read.ts:1189` (`has`), via `group` (`:1038`) from `readSidePartitioned` (`:433`) and `readLoads` (`:368`); main process | Building load **150 to 196 s**. Main is busy 130 to 167 s, of which `has` is 119 to 155 s inclusive (`readSidePartitioned` 68 to 82 s, `readLoads` 60 to 82 s). Slab: `readLoads` 0.4 to 0.7 s. | List each group's keys once (a `Set` per group, or open the children while iterating `keys()`). Keep the "is it listed" probe, not `get()`, because of the broken-link hazard of #424. |
| 2 | The loads panel recomputes on every store event: `loadsSignature` calls `loadsSummaryOf` for any change, including a hover or camera move. | `src/panels/loads.ts:262` → `src/state/loads.ts:1218`; renderer, subscriber `loads.ts:render:30` | **34 ms per event** on the slab (33.8 to 34.3, all runs) and **87 to 108 ms** on the building. One 120-move orbit spends 10.7 to 25.5 s of renderer time in it on the building (p95 frame 100 to 250 ms), with GC up to 48% under load. | Memoize the summary on the state slices it reads, and return at once when they are the same references. A fix is in flight on another branch; measure it with `--scenarios=store-event-mesh,orbit`. |
| 3 | The provenance lookups at load are quadratic: one linear search per record. | `src/reader/provenance.ts:220` (`sourceOf`: `records.path.indexOf`) via `provenanceEntries` (`src/state/load.ts:376`); `src/state/selectors.ts:939` (`sourceFor`: `s.provenance.find`) via `sourcesOf` (`:997`) | Building: `sourceOf` 6.2 to 6.4 s; `sourceFor` 3.2 to 3.9 s self (6.5 to 8.1 s inclusive). | Build a path → row map and a key → entry map once per zone. |
| 4 | The windows frame renders for 4 to 6 s at load with no window open. | `src/panels/windows/frame.ts:92` (`render`, self time) | Building: 4.2 to 5.9 s self, in one call. | Cause not proven. It fits a forced synchronous layout at the `host.scrollTop` read just after the sources panel adds its rows. Confirm with a trace (`--keep-profiles` and DevTools) before fixing; skipping the work when there is no card is the likely fix. |
| 5 | The deformed toggle on a large mesh. | `src/renderer/viewport.ts:205` (subscriber) → `redeform` / `writePositions` (`src/renderer/deform.ts:164`); and finding 2 | Building: **200 to 1033 ms per toggle**: loads panel 92 to 225 ms, viewport 46 to 55 ms. Slab: 65 to 83 ms. | Finding 2 first; then reuse the position buffer instead of rewriting every vertex. |
| 6 | Hover with a line diagram recomputes the element join on every hover. | `joinLadrunoElements` (`src/state/spanLoads.ts:48`), called from `src/renderer/lineDiagram.ts:316` | Slab: **37.7 ms per hover event**: loads panel 32.7 ms, viewport subscriber 12 ms. The join is 330 to 395 ms over 33 events, about 10 to 12 ms each. | Cache the join per `(decls, results pairing)`, as `effects.ts:501` could share. |
| 7 | Entering results and turning the contour on are slow on a large mesh. | the legend (`src/panels/legend.ts:94`) and phase (`src/panels/phase.ts:53`) renders, plus finding 2 | Building: enter results 1.3 to 3.4 s, contour on 0.84 to 2.0 s. The worst legend render is 277 to 406 ms, phase 308 to 311 ms. | After finding 2, re-profile; then render only the legend rows that changed. |

One finding is about data, not speed. The slab's `.ladruno` element field is
refused ("INFO/PROVENANCE has no @element_index_space = "fem""), so
`switch-contour-element` is skipped there. Before the profiler waited for the
picked field's own scan, it passed that scenario on the previous field's
finished scan. The stricter check is why it is reported as skipped now.

### Baseline, 2026-11-18 (commit 1668bcfc)

Ryzen AI 7 PRO 350, 1584x961 canvas, model files on a local disk. Other work
ran on the machine, so a range brackets the runs and the load is stated.
Times are median ms per operation; `npm run profile -- <model.h5> --reps=5`.

| model | cells / nodes | steps | load | enter results | contour on | deformed toggle | step change | steps drawn in `play` |
|---|---|---|---|---|---|---|---|---|
| `shear_connection_tet` | 12.5k / 4.3k | 10 | 510 to 587 | 76 to 95 | 111 to 125 | 29 to 49 | 66 | 6 to 10 of 10 |
| `yoo_slab_N56_75` | 24.4k / 11.2k | 4 | 2304 to 2445 | 333 to 529 | 302 to 443 | 63 to 233 | 231 to 362 | 2 of 4 |
| `tims_c3b` (653 MB `.ladruno`, machine 75 to 100% busy) | 27.0k / 54.3k | 51 | 1384 | 651 | 941 | 61 | 274 | **2 of 51** |
| `yoo_building_SLE_T2` (machine 77 to 100% busy) | 128.9k / 76.8k | 1 per stage | 228557 | 4686 | 2063 | 721 | no stage to walk | no stage to walk |

- **Playback starves on `tims_c3b`.** The timer asks for a step every 100 ms
  and each request replaces the one before, so 49 of 51 steps were never
  drawn (0.3 steps/s; p95 frame 133 ms).
- **The cost of a step is in the renderer.** On `tims_c3b` the step walk is
  4660 ms busy in the renderer and 547 ms in main over 20 steps, about 27 ms
  of read per step. `loadsSummaryOf` (#2836) is 71% of the renderer's time
  there and 77% during `play`.
- **The flicker is in the panels, not the 3-D view.** `play` counts 17 of 21
  recorded frames as flicker in the Contour card on `shear_connection_tet`
  and none in the viewport. The kept frames show the "step N loading" line
  entering the Deformed and Contour cards and moving every card below.
- **The slider cannot be dragged.** The phase bar replaces the slider on each
  step: 2 replacements per drag, and every model's drag stops at the first
  step or two (`tims_c3b`: step 3 where the pointer asked for about 45).
  `drag-slider` reports `no-effect` until this is fixed.
- **#2670 did not reproduce here.** `stress/sigma_xx` scanned 51 of 51 steps
  in 714 ms in `switch-contour-element`, against about 600 s in the issue.
  The scenario takes the picker's default Gauss mode, so the issue's exact
  case still has to be repeated before it is closed.
- **The building's load is 201 s of main-process time**, mostly HDF5 name
  reads (#2835, not re-attributed by function here).

`play` and `drag-slider` record each composited frame through the DevTools
screencast (at most 960 px wide) and call a frame a flicker when it differs
from both neighbours while they are close to each other
(`scripts/profile/frames.ts`). The screencast drops frames under load, so a
count is a lower bound; the first flicker frames are kept under `flicker/`.

### After #3041 and #3042 (2026-11-18)

The same command with both PRs merged in. The machine load differs between the
runs (the percentages are its busy share), so compare orders of magnitude.

| model | scenario | before | after |
|---|---|---|---|
| `tims_c3b` | step change | 274 ms (95%) | 83 ms (93%) |
| `tims_c3b` | enter results | 651 ms (100%) | 192 ms (97%) |
| `tims_c3b` | contour on | 941 ms (98%) | 556 ms (97%) |
| `tims_c3b` | steps drawn in `play` | 2 of 51 | every step asked (42), ending on step 50 |
| `tims_c3b` | `play-x4` | no control | 1.7 s for the stage, 13 steps drawn |
| `tims_c3b` | flicker frames, every region | not counted on this model | 0 |
| `yoo_slab_N56_75` | step change | 231 to 362 ms (34 to 90%) | 56 ms (70%) |
| `yoo_building_SLE_T2` | enter results | 4686 ms (99%) | 1220 ms (46%) |
| `yoo_building_SLE_T2` | contour on | 2063 ms (94%) | 493 ms (52%) |
| `yoo_building_SLE_T2` | deformed toggle | 721 ms (98%) | 224 ms (43%) |
| `yoo_building_SLE_T2` | load | 228557 ms (77%) | 216197 ms (74%); #2835 is separate |

These runs predate the last #3042 commit, which stops a deformed-shape change
from rebuilding the legend (163 ms of the building's 224 ms toggle).

### Frame times read before this note

Until this change the profiler took frame intervals from the
`requestAnimationFrame` timestamp, which stays on the vsync grid while the page
thread is late, so fps and p95 frame times above can read better than the truth.
Scenario times, steps drawn, flicker counts and CPU profiles do not use it. The
probe now uses the time the callback ran. `src/renderer/harness/measure.ts`
(`npm run measure`) still uses the timestamp for its orbit.

## Load memory after the load fixes (#3056, ADR 0137)

ADR 0137 states its supported size, about 130k cells with up to 8 light tiles on
a 24 GB machine, from one load of `yoo_building_SLE_T2`. That load peaked at
5,289 MB of page private memory over 128,923 cells, about 42 KB per cell. Its
build predated #3047, #3048 and #3049. This section re-measures load time and
peak memory with all three on `main`, to check whether 42 KB per cell holds.

### Machine and method

- Commit `e997c10b` (`main` with #3047, #3048 and #3049). Ryzen AI 7 PRO 350,
  Radeon 860M, 23.6 GB RAM, commit limit 95.6 GB, canvas 1584 x 961 at 1x.
- `npm run profile -- <model.h5> --scenarios=load,enter-results,contour-on --reps=1`
  (`--scenarios=load` for the meshes without results). One run per model.
- A PowerShell sampler beside it, every 1.0 to 1.9 s (slower when the machine
  is busy). It finds the app by process tree: the root `electron.exe` whose
  command line holds the checkout's path, and every descendant by parent PID,
  so other sessions' Electron processes are not counted. Each sample has the
  private bytes and working set of each process (page = the renderer, main,
  GPU, the rest), and the machine's available RAM, commit charge, commit limit
  and CPU.
- **Gate.** A launch waited until mean CPU over 10 s was at or under 55%, no
  other apeGmshViewer process was running, and enough memory was free for the
  model. Other sessions loaded the machine throughout: over about 25 h of
  polling every 3 min, available RAM never rose above 3.3 GB and was mostly
  0.5 to 1.7 GB, and commit headroom was 6 to 15 GB. The memory gate was
  therefore set from the models' measured cost: 2.0 to 3.0 GB available for
  the two maintainer models, 2.5 GB available and 8 GB commit headroom for the
  synthetics. The gate holds only at the moment of launch, so each row gives
  the CPU at the gate and during the run.

### Rows

| model | cells | nodes | load (ms) | page private peak (MB) | whole app private peak (MB) | page KB per cell | CPU at gate / during | available RAM at gate → lowest (MB) |
|---|---|---|---|---|---|---|---|---|
| `yoo_slab_N56_75` (shells, `.ladruno` results, 4 steps) | 24,424 | 11,245 | 3,691 | 244 | 817 | 10.2 | 28% / 84 to 100% | 3,319 → 1,298 |
| `tims_c3b` (Bezier tri6, `.ladruno`, 51 steps) | 26,970 | 54,279 | 913 | 211 | 689 | 8.0 | 43% / 10 to 80% | 2,875 → 2,585 |
| synthetic quad plate `synth_quad_386` | 151,321 | 150,544 | 1,833 | 342 | 848 | 2.3 | 12% / 13 to 57% | 2,692 → 2,602 |
| synthetic tet box `synth_tet_0.27` | 268,445 | 44,670 | 2,874 | 334 | 789 | 1.3 | 9% / 15 to 57% | 3,102 → 1,463 |
| synthetic quad plate `synth_quad_547` | 301,401 | 300,304 | 3,148 | 535 | 1,145 | 1.8 | 12% / 18 to 57% | 2,925 → 1,636 |
| `yoo_building_SLE_T2` | 128,923 | 76,753 | not measured | not measured | not measured | | the gate never opened | |

- **load** is the profiler's `load` scenario: the file handed to the waiting
  window, to the first painted frame of the mesh. The slab's 3.7 s ran at 84
  to 100% CPU; its 2026-11-18 baseline was 2.3 to 2.4 s.
- **whole app** is the sum over the process tree: page, main (144 to 223 MB),
  GPU (267 to 419 MB) and the utility processes (12 MB).
- On the slab and `tims_c3b`, `enter-results` and `contour-on` did not raise
  the page above its load peak.
- The synthetics are meshes written by `FEMData.to_h5` from a gmsh box or a
  transfinite plate, with no `/opensees` zone and no results. They are not
  committed. The quad plates draw every cell; the tet box draws only its
  20,164 boundary triangles.

### What the page memory depends on

- **42 KB per cell does not hold on any of these five models.** The page
  peaked at 1.3 to 10.2 KB per cell, the whole app at 3.0 to 34 KB per cell.
  The highest per-cell figures are on the smallest models, where the fixed
  cost dominates.
- **A fixed cost, then a small cost per drawn cell.** The two quad plates give
  1.29 KB per added cell (193 MB over 150,080 cells) on a base of about
  152 MB. Over that base the slab costs 3.9 KB per cell and `tims_c3b`
  2.2 KB: results, the OpenSees zone and the panels add per-cell cost, in
  single KB, not tens of KB.
- **Cells that are not drawn cost little.** The tet box has 1.8 times the
  151k plate's cells and 0.3 times its nodes, and the same page peak: about
  0.7 KB per volume cell over the base.
- **Estimate for warnings (#3057):** page peak ≈ 250 MB + 10 KB per cell,
  whole app ≈ page + 650 MB. It bounds every measured row with margin (488 MB
  for the slab, 3.2 GB for the 301k plate). It rests on these five models and
  on no building with a full OpenSees zone, so it should warn, not refuse.
- **Error.** One run per model. The peaks are sampled, so a spike shorter
  than one interval (1 to 2 s) can be missed. The loads took 0.9 to 3.7 s and
  gave 3 to 8 samples each, so read every peak as a lower bound. The times ran
  on a busy machine (see the CPU column).

### Electron's `process.getSystemMemoryInfo()` on Windows

It reports commit headroom, under the swap names. These are the values on this
machine (Electron 44.5.1), read beside the OS counters, in KB:

| `getSystemMemoryInfo()` | value | OS counter | value |
|---|---|---|---|
| `total` | 24,794,800 | `Win32_OperatingSystem.TotalVisibleMemorySize` | 24,794,800 |
| `free` | 425,740 | perf `AvailableBytes` (available RAM, standby included) | 427,292 |
| `swapTotal` | 100,292,272 | `TotalVirtualMemorySize` (= perf `CommitLimit`) | 100,292,272 |
| `swapFree` | 9,621,592 | `FreeVirtualMemory` (commit limit minus commit charge) | 9,556,000 |

`free` is available RAM, not free RAM (`FreePhysicalMemory` read 393,288).
`swapTotal` is the commit limit and `swapFree` the commit still available, not
the paging file (`SizeStoredInPagingFiles` read 75,497,472). The small gaps
come from the two reads being taken a moment apart. On Windows, then, ADR 0137 D4's
commit headroom is `swapFree` and its available RAM is `free`. On Linux and
macOS the same fields mean swap.

### Not measured

- **`yoo_building_SLE_T2`.** Its first gate was 9 GB available, from the old
  5.3 GB peak. The coordinator relaxed it to 3 GB available and 10 GB commit
  headroom, with a watchdog that would stop only this run's processes if the
  page passed 7 GB, commit headroom fell under 2 GB or available RAM under
  1 GB. In 5 h of polling under that gate, none of 54 polls met it: available
  RAM peaked at 2.66 GB and was mostly 0.5 to 1.7 GB, so a load would likely
  have run into the 1 GB floor.
  No launch was made.
- **Building loads under memory pressure, and the hang.** Not run, for the
  same reason. The slab ran with available RAM falling to 1.3 GB and CPU at 84
  to 100% and did not hang, which is mild pressure only.

### Reading for ADR 0137

The supported size ADR 0137 states cannot change on this evidence, because the
model it rests on was not re-measured. What has changed is the per-cell figure
behind it. Three meshes above 130k cells (151k, 268k and 301k) loaded in 1.8 to
3.1 s, with at most 535 MB in the page and 1.15 GB in the whole app, against the
5.3 GB page the building took before the fixes. Once the building is
re-measured, the stated size can be set from it and from these rows.

## The loader process, model opens (#3058, first slice, ADR 0137 D2)

The first slice of #3058 moves `model:open` (the model, `/provenance`, `/meta/lineage` and the
`/sequence` element tags), `geometry:open`, `compare:model` and the `source:goto` provenance read
into an Electron utility process (`src/main/loader/`). `results:open`, `results:scan`, step reads,
particles and the `.user.h5` reads stay in main until the second slice.

### Machine and method

- Same machine as above (Ryzen AI 7 PRO 350, 23.6 GB RAM). Before: `main` at `58be85a0`. After:
  that commit plus this slice. Available RAM at each launch 1.9 to 3.0 GB, CPU 10 to 40%.
- **Main stall.** The build's `dist/main.mjs` run under a small Electron entry that enables
  `perf_hooks.monitorEventLoopDelay` (5 ms resolution) and a 20 ms interval timer before it imports
  main; a stall is an interval that fired more than 50 ms late. The app ran
  `--mode=describe --file=<model>`, which opens the set, draws it, writes `describe.json` and quits
  (about 1.5 s on `tims_c3b`, 2.5 s on the slab). Stalls in the first 250 ms are Electron's start,
  present in both builds, and are left out of the column.
- **Load and main busy.** `npm run profile -- <model> --scenarios=load --reps=1`: the profiler's
  load time (file handed to the window, to the first painted frame) and the main process's CPU-busy
  time during it.

### Rows

| model | build | runs | longest main stall during the load (ms) | load (ms) | main busy in the load (ms) |
|---|---|---|---|---|---|
| `tims_c3b` (26,970 cells, 11.4 MB) | before | 3 | 125, 141, 135 | 756 | 265 |
| `tims_c3b` | after | 3 (stall), 2 (load) | 53, 72, 59 | 720, 765 | 159, 134 |
| `yoo_slab_N56_75` (24,424 cells, 25.8 MB) | before | 2 | 843, 779 | 1,634 | 1,033 |
| `yoo_slab_N56_75` | after | 2 | 97, 100 | 1,678 | 258 |

- **The model read leaves main.** The before builds stall once during the load, for the time the
  model read takes (about 130 ms on `tims_c3b`, about 800 ms on the slab). After, that stall is gone;
  what remains (50 to 100 ms) is the results file's open and index, which this slice leaves in main.
- **The hop costs no measurable load time.** Load time is within one run's noise of the before
  build on both models (720 to 765 ms against 756; 1,678 against 1,634). The model crosses one more
  structured clone (loader to main) before the IPC to the page.
- **The loader starts with the window.** Started on the first open instead, the first `tims_c3b`
  load took 866 ms, about 100 ms more: the process start and h5wasm's module compile. Starting it
  with the window moves that cost off the first open.
- **The loader's memory.** After a `tims_c3b` open in view mode, the loader process held 93 MB
  private (122 MB working set), one reading. h5wasm's heap grows to the largest read and does not
  shrink, so the figure follows the largest model opened; main's own h5wasm heap no longer grows for
  model reads. The whole app's peak was not re-measured for this slice.
- **Error.** One to three runs per row on a shared machine; read the load column as equal within
  noise, not as a speed-up or a slow-down. The stall is a lower bound when a stall overlaps the
  timer's 20 ms period.

## The loader process, results reads (#3058, second slice, ADR 0137 D2 and D3)

The second slice moves both results hosts (the window set's and the compare set's) into the
loader process: `results:open`, `results:scan` and `results:scanCancel`, `results:readStep`,
`results:hingeHistory`, `particles:*` and `compare:readStep`. ADR 0137 D3 kept step reads in main
until this slice measured the hop. The `.user.h5` reads and the measure mode's own read row stay
in main.

### Machine and method

- Same machine as above. Before: `main` at `5c0f5b5a` (#3123). After: that commit plus this slice.
  Each launch waited for 10 s of mean CPU at or under 55% and 2.0 GB available RAM; the slab's
  3.0 GB gate never opened, so these rows are `tims_c3b` only.
- **The hop.** A Node script (not committed) opened `tims_c3b.ladruno` in a `ResultsHost` in its
  own process, read every step of its 51-step stage three times, then did the same through
  `Loader.results("window")` over a forked loader (`serialization: "advanced"`, the structured
  clone Electron's port also uses). One step is 1.74 MB of nodal arrays.
- **The app.** `npm run profile -- tims_c3b.h5 --scenarios=load,enter-results,contour-on,scrub,play --reps=1`
  on each build, and the main stall wrapper of the first slice (`--mode=describe`, three runs).

### Rows

| measure (`tims_c3b`) | before | after |
|---|---|---|
| step read, in-process vs through the loader, median / p95 (ms) | 9.1 / 12.9 | 12.3 / 15.4 |
| scrub, per step change, click to drawn (ms) | 48.1 | 51.6 |
| scrub, main busy (ms) | 119 | 48 |
| play at x1: steps drawn, steps/s | 51 of 51, 9.6 | 51 of 51, 9.5 |
| play, main busy (ms) | 673 | 177 |
| contour-on (opens the scan), per op (ms) / main busy (ms) | 403 / 337 | 267 / 37 |
| enter-results, per op (ms) / main busy (ms) | 142 / 80 | 99 / 29 |
| load, per op (ms) / main busy (ms) | 853 / 174 | 871 / 66 |

- **Step reads stay in the loader (D3).** The hop costs about 3 ms on a 1.7 MB step (1.8 ms per
  MB, the copy ADR 0137 D10 measured), and a step change costs 3.5 ms more end to end, inside one
  run's noise. Playback still draws every step at the same rate. In exchange the main process no
  longer reads HDF5 for a step: its busy time while scrubbing or playing falls by 60 to 75%.
- **Scans leave main.** Turning the contour on runs the history scan; main's busy time in it falls
  from 337 to 37 ms.
- **The describe stall rows did not separate the builds this time.** On `tims_c3b` both builds now
  stall only in Electron's first 250 ms, besides one 146 ms and one 65 ms stall in two of the three
  before runs. The results open of a 51-step file is short here; a model with a larger index is
  where the difference shows, and none was measured.
- **Error.** One profile run per build, three stall runs; read the per-op times as equal within
  noise, and the main-busy column as the effect.

## One step read for the viewport and a tool (ADR 0137 D5, H3, #3059)

The tool-host spike measured a second reader of each step costing the viewport 1.17x, and a
4-entry cache in main bringing it to 0.98x. H3 builds that cache in the results host (now in the
loader process, #3058): the last four step answers, keyed by the file's on-disk signature and
identity, the stage, the step and each optional part of the request. A tool's step range (Step
readout's "At step k" line) reads through it.

### Method

- `tims_c3b` (26,970 cells, 51 steps), branch at `5a451258` (main `0fdff512` plus H3), dev build.
- `npm run profile -- tims_c3b.h5 --scenarios=load,enter-results,scrub --reps=12`, with and without
  the new `--tool=step`, which opens the Step readout tool window once the model is drawn. With it,
  every step the scrub walks is read twice: by the viewport, and by the tool's step range. Runs
  alternated, each after at least 2.0 GB of RAM was available.
- Checked apart: with the model window brought to the front (as the profiler does), the tool window
  stays `visible` and reads each step (its range line follows the step).

### Rows

| run | tool window | scrub, per step (ms), 50 steps | machine CPU during |
|---|---|---|---|
| 1 | none | 54.7 | 82% |
| 2 | none | 48.2 | 66% |
| 3 | none | 42.7 | 47% |
| 4 | Step readout | 44.0 | 54% |
| 5 | Step readout | 44.8 | 45% |

- **The second reader costs the viewport nothing measurable.** With the tool, 44.0 and 44.8 ms per
  step; without, 42.7 to 54.7 ms, falling with the machine's load. Against the run with the closest
  load (42.7 ms at 47%), the tool's runs are 1.03x and 1.05x, inside the spread of the runs without
  it. The spike's uncached second reader cost 1.17x.
- **Error.** One run per row on a shared machine, CPU 45 to 82% during the runs; read the per-step
  times as equal within noise, not as a ranking.

## AEM rigid-block contour & unified cracks (ADR 0142 Slice 3)

Contract 2 minor-3 AEM blocks (`MODEL/AEM_BLOCKS`, `RESULTS/ON_AEM_BLOCKS`) and dual interfaces
(`MODEL/AEM_INTERFACES`, `RESULTS/ON_AEM_INTERFACES`) read lazily through the loader process
(`aem:index`, `aem:readModel`, `aem:readOutput`) and rendered in place into persistent stage GPU
buffers (`src/renderer/aem.ts`, `AemLayer`, ADR 0137 D7) with shared contour colouring, `#aem-scale`,
and unified Cracks overlay (`src/panels/cracks.ts`).

### Method

- Machine: Windows 11, Electron 44.5.1, three.js r186, h5wasm 0.10.3, Node 24.
- Reproducible generator and capture/benchmark runner committed in `apeGmshViewer/scripts/`:
  - `node scripts/aemScale.ts <2d|3d> <blocks> <outputs> <out.ladruno>` — generates Contract 2 minor-3 `.ladruno` files on a near-square/near-cubic grid (`32 × 32` partly filled for 2D 1k, `100 × 100` for 2D 10k, `10 × 10 × 10` for 3D 1k, `22 × 21 × 22` partly filled for 3D 10k) and validates them via `openLadruno`.
  - `node scripts/aemCapture.mjs bench` — builds all four 30-output benchmark files (`2d`/`3d` × `1000`/`10000` blocks) into a temp directory, launches fresh Electron windows (`--mode=view --disable-frame-rate-limit --disable-gpu-vsync`), times spawn to first painted AEM frame (`#aem-scale` and `#phase` visible + 2 `requestAnimationFrame`s), scrubs continuously across all 30 outputs for 3 s (contouring `|u|` with unified Cracks enabled), samples process-tree working set, and cleans up.
  - `node scripts/aemCapture.mjs stills` — captures the six visual-check stills under `apeGmshViewer/screenshots/aem/` (`aem_{2d,3d}_v1m3.{dark,plain_cracks,light_ghost}.png`) from the vendored Ladruno fork fixtures.

### Rows

| date | model | size (MB) | blocks | interfaces | first frame (ms) | scrub (steps/s) | scrub (ms/step) | memory MB (main+loader+renderer / GPU) |
|---|---|---|---|---|---|---|---|---|
| 2026-12-14 | `aem_2d_1k.ladruno` | 2.12 | 1,000 | 1,936 | 475 | 47.3 | 21.1 | 436.4 / 112.2 |
| 2026-12-14 | `aem_2d_10k.ladruno` | 21.13 | 10,000 | 19,800 | 528 | 43.5 | 23.0 | 514.8 / 146.0 |
| 2026-12-14 | `aem_3d_1k.ladruno` | 4.04 | 1,000 | 2,700 | 463 | 47.1 | 21.2 | 451.5 / 115.7 |
| 2026-12-14 | `aem_3d_10k.ladruno` | 40.75 | 10,000 | 28,599 | 566 | 41.2 | 24.3 | 542.5 / 156.9 |

- **Interactive scrubbing up to 10k 3D blocks.** Persistent pre-allocated GPU buffers update 120,000
  block triangles, 120,000 outline edges, and 28,599 interface overlays in place (with full per-block
  Rodrigues $\mathrm{SO}(3)$ rotation, scalar evaluation, WebGL2 `flatShading` derivative normals,
  and HDF5 hyperslab IPC) at 41.2 steps/s (24.3 ms/step), staying well above 30 fps end to end.
- **No history in memory.** Only the active output hyperslab and static stage geometry stay resident
  in `AemFeed`; working set grows modestly from 452 MB (1k 3D) to 543 MB (10k 3D) across main,
  loader, and renderer combined.


## AEM Contract 2 minor 4 (ADR 0142 Slice 5)

Widened Contract 2 minor-4 AEM reader and viewer support (`src/reader/ladrunoAem.ts`,
`src/state/aem.ts`, `src/renderer/aem.ts`, `src/renderer/springs.ts`, `src/panels/cracks.ts`,
`src/panels/springs.ts`, `src/renderer/visible.ts`): `<i4` Domain node-tag block IDs,
`ACTIVE` hiding on both AEM blocks and FE elements (`ON_ELEMENTS/ACTIVE`), unified `#cracks`
`crack_width` and 5-state categorical `state_code` modes, `#springs` `ArrowLayer` glyphs for
`ON_AEM_REBARS` and `ON_AEM_CONTACTS`, `ON_DOMAIN/energyBalance`, synthesized-geometry notice
(`GEOMETRY_SOURCE="synthesized"`), and live SWMR `1 -> 4` reopen detection. Full minor-3
backward compatibility preserved.

### Method

- Machine: Windows 11, Electron 44.5.1, three.js r186, h5wasm 0.10.3, Node 24.
- Fixtures: genuine Ladruno fork minor-4 outputs under `tests/fixtures/aem/fork_9b0265edc_v1m4/`
  (produced by fork PR #1306 commit `9b0265edc` and validated by `aem_contracts.validate_aem_results`).
- `node scripts/aemCapture.mjs bench-v4` — launches fresh Electron windows (`--mode=view --disable-frame-rate-limit --disable-gpu-vsync`), times spawn to first painted AEM frame, scrubs continuously for 3 s, and samples process-tree working set.
- `node scripts/aemCapture.mjs stills-v4` — captures the three visual-check stills under `apeGmshViewer/screenshots/aem/` (`aem_2d_v1m4.state_code_rebars.png`, `aem_3d_v1m4.deactivated.png`, `aem_2d_v1m4_synth.notice.png`).

### Rows

| date | model | size (MB) | blocks | interfaces | first frame (ms) | scrub (steps/s) | scrub (ms/step) | memory MB (main+loader+renderer / GPU) |
|---|---|---|---|---|---|---|---|---|
| 2026-12-15 | `aem_2d_v1m4.ladruno` | 0.15 | 4 | 3 | 1145 | 36.8 | 27.2 | 430.4 / 107.1 |
| 2026-12-15 | `aem_2d_v1m4_transient.ladruno` | 0.20 | 3 | 2 | 1179 | 35.8 | 27.9 | 523.4 / 138.8 |
| 2026-12-15 | `aem_3d_v1m4.ladruno` | 0.14 | 3 | 2 | 999 | 34.9 | 28.7 | 541.9 / 139.1 |
