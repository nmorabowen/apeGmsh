# apeGmshViewer

A read-only desktop app that opens a `model.h5` and shows the model: the mesh
coloured by physical group, and, for a clicked element, its definition chain
(element → geomTransf → beamIntegration → section → materials) with the HDF5
path behind every value. This is the P0 spike of
[ADR 0112](../architecture/decisions/0112-files-are-the-model-and-a-read-only-app.md).

The app reads files only. It never imports apeGmsh, never runs Python and
starts no process other than its own Electron binary (ADR 0112 D4) and, for
go-to-source, the user's editor (D3). What it knows about a model comes from
the file and from [`architecture/h5-schema.md`](../architecture/h5-schema.md).

## Install (Windows)

apeGmsh writes `model.h5` (and `<stem>.geometry.h5`) on every run, but it
does not install the viewer: until you install it once, "Open with" does not
list apeGmshViewer and double-clicking a `.h5` does nothing for it. You need
Node 22.18 or newer and this repository checked out. Build the installer from
this directory, then run the `.exe` it writes:

```powershell
cd apeGmshViewer
npm ci
npm run dist        # writes out/installer/apeGmshViewer Setup <version>.exe
& ".\out\installer\apeGmshViewer Setup 0.1.0.exe"
```

To try it without installing, `npm start -- path\to\model.h5` runs it from the
checkout (see [Commands](#commands)); "Open with" lists it only once the
installer has run.

The installer is per-user: it installs under `%LOCALAPPDATA%\Programs` and
adds apeGmshViewer to the **"Open with"** list of `.h5` files under `HKCU`, so
it needs no admin rights. It does not make itself the default `.h5` program,
because other tools open `.h5` too. To open every `.h5` with it on
double-click, choose it once in "Open with", then "Always". It is not
code-signed, so SmartScreen may ask once ("More info", then "Run anyway").
Uninstall it from Windows Settings, Apps; the uninstaller removes the `.h5`
registry entries the installer wrote (`packaging/installer.nsh`).

Then:

- **Open** a `.h5` file: "Open with", apeGmshViewer, or a double-click once it
  is your `.h5` program. A second open goes to the window already running.
- **Drag and drop** a file onto the window.
- **The set.** Opening `<stem>.h5` also opens `<stem>.geometry.h5` and a
  results file, `<stem>.ladruno` or `<stem>.results.h5`, when they exist
  beside it. Opening the geometry or results file finds its model the same
  way. A set reads one results file: when both sit beside the model, the
  one you opened wins, and otherwise the `.ladruno` (ADR 0122 D1); the
  banner names the file that was not opened. A `<stem>.part-<N>.ladruno` is
  refused (partitioned runs are ADR 0122 slice 8).
- **Watching.** Each run rewrites the files (ADR 0112 D1). The app reloads a
  file once its writer has stopped for 300 ms, and picks up a sibling that
  appears or vanishes.
- **Go to source** opens the user's editor at a line. It uses
  `$APEGMSH_EDITOR` when set, a command template with `{file}` and `{line}`
  (for example `code -g {file}:{line}`, or
  `"C:\Program Files\Notepad++\notepad++.exe" -n{line} {file}`). Otherwise
  it uses VS Code (`code -g file:line`) when `code` is on PATH, and otherwise
  the OS text editor, without the line (Notepad on Windows). It never uses
  the OS default opener, because on Windows that runs a `.py` file.
- **Material tester** (ADR 0135 and its Amendment 1). In the Materials &
  sections window, **Test** on a uniaxial material opens a form under its row:
  a monotonic, cyclic or pasted strain history, or stress control (target
  stresses; the fork's driver finds each step's strain, and a target beyond the
  material's peak stops the run there, saying why), then **Run**. The Ladruno
  fork's `OpenSees.exe` runs the declared material with its dependencies, and
  the window draws the response with the fork's build id. Up to six runs are
  kept: a material's runs overlay (the newest in the accent, older ones dashed),
  a second plot shows the imposed history, the tangent or the work done (the
  app's trapezoidal integral, labelled so) against the step, and **CSV** saves
  a run's full arrays where you choose in a save dialog. Under the protocol,
  each numeric argument of the material can be changed for the test only (a
  slot holding a dependency's tag is locked); the model is never changed, and
  the changed values show as text to copy into the script. **Test** on an nD
  material (S5) adds the view (3D or plane stress) and the loading: uniaxial
  stress, triaxial at a confining pressure p, uniaxial strain (oedometer) or
  simple shear. One strain component is driven and the others are held by the
  fork's `ndTest mixed` (WP-248); the plot shows the driven component's strain and
  stress, and the tangent is the fork's with the held components condensed out.
  Stress control stays uniaxial. A material using `-autoRegularization` is
  regularized to an element of length 1 here, since the tester has no element,
  and the window says so. The executable comes
  from `$APEGMSH_OPENSEES` (a full path), or else from the default install,
  never from a model; without one, a run says so and the rest of the app is
  unaffected. nD runs need a fork build with `model testNDMaterial`.
- **Results.** A `<stem>.results.h5` opens like the model: "Open with", a
  drop, `npm start -- x.results.h5`, or beside an opened model. It is drawn
  on the model only when its `/meta/lineage/model_hash` equals the model's
  (else its `fem_hash`, which matches the mesh only): never by name or path.
  A results file of another model, or one with no model open, is not drawn,
  and the banner says why (the file's own embedded `/model` is not drawn
  yet). A paired file adds **results** to the phase bar, with the time
  scrubber: the results stage, the step slider, the time, play/pause and
  step -1/+1, and **pin ref**, which pins the step shown as the reference:
  the deformed shape and every contour (displacement, strain, stress, a
  derived scalar) then show the change from it, matched by node and element
  id. A node or element the reference stage does not have (added after it)
  counts from zero, the colours span the step shown, and the button names the
  reference; a click unpins it. Steps are read one at a time in the main process, when shown;
  the file is closed after half a second without a read (so a writer can
  replace it), and a file that changed is re-read before any step is shown;
  the newest request wins. The viewport draws the undeformed mesh unless
  the deformed shape is on.
- **`.ladruno` results** (a Ladruno fork recorder's file) pair the same way,
  by the `model_hash` and `fem_hash` that
  `stamp_provenance(path, model_h5)` writes into its `INFO/PROVENANCE`
  (ADR 0122 D3). An unstamped file, or one still being written, is not
  drawn, and the banner says so and names the stamp. The stamp's
  `stage_names` name the stages when it counts as many as the file has (else
  the file's own names, with a warning), and its `element_index_space =
  "fem"` marks the element rows as FEM ids. Nodal components keep the file's
  names (`DISPLACEMENT/Ux`), and contour like any other. A file re-stamped
  while open is re-read, never shown under the old stamp.
- **Display.** The Display card in the left rail holds what is drawn: mesh
  edges and surfaces, frame extrusion and joint offsets, and the contour
  colormap. A control that does not apply is greyed, with the reason in its
  tooltip. Every left-rail card starts collapsed; a click on its title opens it.
  **show** on the Nodes row draws a filled circle at every drawn node, following
  the deformed shape, hidden groups and section cuts. They turn on at a size
  chosen for the model (a share of the median element edge at the fit view,
  3 to 10 px); the slider sets your own, which stays until **auto** is pressed.
  **show** on the Gauss row does the same for the Gauss points and beam
  stations of the results stage shown: each point is its element's corners
  weighted by the corner shape functions at the point's natural coordinates
  (linear corners, so a curved element's points sit on its straight-sided
  counterpart), and moves by the same weights of the corners' displacements.
  A group the file gives no usable coordinates or verified element ids for is
  counted in a note, never guessed.
- **Cracks.** On a results stage that records a smeared-crack material's
  `material.crackPattern` (ASDConcrete3D), the **Cracks** card draws a disc
  in each crack plane at every Gauss point. The disc's normal is the crack
  vector, and its colour is the opening, from **min opening** to the largest
  opening on screen. A crack smaller than **min opening** is not drawn.
  **size** scales the discs (1 is 0.4 x the Gauss spacing across). Seen
  edge-on, a disc is the segment Python's `results.plot.cracks` draws. The
  discs follow the deformed shape and the section planes. Inside a solid they
  show through lowered surface opacity, hidden faces or a section cut. The
  nine components are read as the `.ladruno` names them (`<result>/C1x`) or
  as a `.results.h5` does (`crack_c1_x`).
- **Banner.** The banner is one line, a count of each kind of message; a
  click opens the full list.
- **Deformed shape.** On a results stage, **deformed** in the Deformed card moves
  every drawn node to `x + scale · u`, with `u` the file's nodal
  `displacement_x`, `_y` and `_z` at the step shown (rotations are not
  used). The scale defaults to **1** (true scale); any other scale is
  stated in the card. **reference ghost** draws the undeformed mesh behind
  it at 0.3 opacity. Beams and trusses stay straight chords between their
  displaced end nodes. It composes with contours (the deformed mesh is
  coloured), stage activation and the time scrubber, and a click picks what
  is drawn where you click. A drawn node with no displacement (not in
  `_ids`, or NaN) is drawn undeformed and marked with a grey square, and
  the banner says how many there are: it is never moved by a displacement
  of 0. The deformed shape is refused, with the reason, when an axis was
  refused as a partial write, when the components name no axis (`[k]`),
  or when `displacement_z` is missing from a model that is not declared
  2-D (`/meta/ndm` 2, neutral 2.34.0 on): it is never drawn from the
  surviving axes. The outline edges follow their own nodes, like the
  faces; the ghost keeps the undeformed ones.
- **Nodal contours.** On a results stage, **contour** on the Contour card (under
  Line diagram; Physical groups keeps colouring by group or role) colours
  the mesh by a nodal field at the step shown: pick the field and its
  component (`x`, `y`, `z` as the file names them, the **magnitude** for a
  translational vector such as displacement, velocity, acceleration or
  reaction force, `[k]` for an unnamed component). The colour range is the
  field's **whole history** on that stage by default: main reads every step
  in the background, and until it is done the range is the step's own, with
  "range: this step (history scan n%)" on the scale. A contour draws its
  scale in the viewport whether or not its card is open: horizontal, top
  left, with a button for vertical; drag it anywhere, and it comes back where
  you left it on the next launch. The range is set on the scale: **this step**
  and **fixed** (your min and max) are the other modes, and the scale always
  says which is in use. The colormap, in the Display card, defaults to **jet**
  (or turbo, viridis, plasma, inferno, magma, coolwarm, RdBu_r, RdBu, bwr,
  seismic, BrBG or Spectral); its menu shows each map as its ramp. **levels**
  beside it bands the contour into 2 to 64 bands of equal width, each one
  colour (the lowest band the map's first colour, the highest its last), with
  a tick on the band edges; 0 is the continuous ramp. **new from current**
  copies the map shown into an editor: its name, its stops (a position from 0
  to 1 and a colour each; the end stops stay at 0 and 1), add stop, reverse.
  The model draws the map as you edit it. **save** keeps it under **Yours** in
  this profile's maps (localStorage, never a file), where **edit** reopens
  it. A map you made is carried by the view itself, so it stays drawn after
  you delete it from the list; a render spec names built-in maps only, so a
  snapshot of the view says so and names jet. A
  node the field does not record (not in its `_ids`, or NaN) is **no data**,
  in the grey the legend names: every face or line that touches it is drawn
  in it, never as zero and never blended from its neighbours. The file
  stores no units, so the legend shows none. A component whose value columns
  disagree with `_ids` (a partial write) is not read, and the banner says so;
  a re-read that no longer has the picked component clears the pick, with a
  notice.
- **Stage activation.** On a results stage of a staged model, the elements
  that stage does not have are hidden: those a later stage activates
  (`s.activate`) and those it or an earlier stage removed
  (`s.remove_element`), as the model's `/sequence` element rows say. The
  results stage pairs with a `/sequence` stage by name. No match (a `mode_1`
  stage), two matches, an unnamed results stage, or a model with no
  `/sequence` draws every element under a banner that names the state; a
  model with no stages draws every element without one. Results paired by
  `fem_hash` only are not tied to the model's program, so they are drawn whole
  under an `unbound` banner; `/sequence` element rows the app cannot apply
  without guessing are `refused`, also with a banner.
- **Model-definition windows.** The **Windows** menu at the bottom of the
  window opens Stages, Analysis, Patterns & series, Recorders, and Materials &
  sections. Each lists what the file declares, with the HDF5 path of every
  row; a material or section row selects it in the inspector.
- **Section planes.** The **Section planes** panel at the top of the right
  rail cuts the model with up to six planes (ADR 0083, slice 1). **Add
  plane** makes one normal to X, Y, Z or the current view, through the
  model's centre. A plane keeps the side its normal points to; **flip** keeps
  the other, and the box beside its name turns it on or off. Activating a
  seventh is refused with a notice; more than six can exist, inactive. The
  chips set the normal to X, Y or Z, and **Custom** shows three fields, a
  normal normalised on entry (a zero one is refused). The slider spans the
  undeformed model along the normal; the number beside it is the offset
  itself, never clamped, for a deformed shape that leaves that range.
  **Apply cuts** turns every cut off without losing the planes. Planes are
  world-space: they cut whatever is drawn (faces, edges, lines, the contour,
  the deformed shape, the ghost, the markers, the selection), so the deformed
  shape moves through them while scrubbing; the legend and the panels are
  never cut. A cut through a solid is **capped** (V4e3, ADR 0083 slice 3):
  each active plane fills the solid's cut face, sliced from the drawn
  volumetric cells (tet, hex, wedge, pyramid), deformed as drawn, and
  trimmed by the other planes. With a contour on, the cap carries it, with
  the legend's colormap, range and no-data grey (a cell-located field per
  cell); without one, it is a flat fill. The cap is sliced again when a
  drag ends (a gizmo or the slider) and on a step change; mid-drag it is
  hidden. **Contour on cut face** in the footer turns the caps off (the cut
  is hollow again). A mesh with no volumetric cell (shells, beams, 2-D) gets
  no cap, and the panel says so. Each plane has a **gizmo** (V4e2, ADR 0083 slice 2): a translucent
  quad over the model's cross-section and an arrow pointing at the kept side.
  Drag the quad (or the arrow's shaft) with the left button to move the plane
  along its normal; drag the arrow's tip to turn it, about the quad's centre.
  A left click on a gizmo still picks the model under it, the gizmo is never
  cut, and a legend or panel over a gizmo takes the press. Shift, the middle
  and the right button are navigation's, over a gizmo too. **Show plane
  gizmos** in the footer hides them all; each row's **gizmo** button hides its
  own. A click on cut-away
  geometry is a miss: the face the click hits first counts, so a click
  through the hole onto geometry behind it also misses (ADR 0083 open
  question 3). `F` frames the whole shape, cut or not. Planes last for the
  window session (the app has no session store yet); they survive re-reads.

## Open a file from the command line

`scripts/cli.mjs` is the `apegmsh-viewer` command. It runs this checkout, from
any folder, so it needs no installer (Linux has none). Install it once:

```sh
cd apeGmshViewer
npm ci
npm link            # or: ln -s "$PWD/scripts/cli.mjs" ~/.local/bin/apegmsh-viewer
```

Then, from any folder:

```sh
apegmsh-viewer model.h5          # the rest of its set opens with it
apegmsh-viewer run/frame.ladruno
apegmsh-viewer model.h5 &        # keep the prompt
```

It bundles the app first (about 0.1 s), so it follows the checkout. A second
call opens its file in the window already running and returns. A missing file,
a folder, a second file or a flag is refused with exit 2. For agents'
`--render`, `--describe`, `--present` and `--snapshot`, use the installed
executable or `scripts/launch.mjs`.

## Commands

Run from this directory with Node 22.18 or newer (TypeScript runs natively
through Node's type stripping; nothing is compiled for the tests).

| Command | Does |
|---|---|
| `npm ci` | install the exact pinned dependencies from `package-lock.json` |
| `npm run typecheck` | `tsc` over `src/` and `test/` |
| `npm test` | reader, chain resolution, mesh and navigation tests, on the fixture and on synthetic files |
| `node scripts/mutate.ts --count 8 --since origin/main` | whether the tests catch bugs: it breaks the source one place at a time, your changed lines first, and names each bug no test noticed. It edits `src/` in place, so commit first. `viewer-mutation.yml` runs it every night; `test/planted.json` holds the known bugs the tests must always catch |
| `npm start -- <model.h5>` | open the app on a file; without a file, drop one on the window |
| `apegmsh-viewer <model.h5>` | the same from any folder (see [above](#open-a-file-from-the-command-line)) |
| `npm run measure -- <model.h5> [--uncapped]` | print one [MEASUREMENTS.md](MEASUREMENTS.md) row; `--uncapped` lifts the vsync cap and prints the throughput row; with a `<stem>.results.h5` beside the model, also the contour scrub row (V4c1) and the same scrub with the deformed shape on (V4d); the deformed scrub with six section planes cutting and their gizmos drawn (V4e1, V4e2) goes to the result JSON as `clip`, and the same scrub with the six planes capped (V4e3) as `caps` (no row is printed for either); with a `<stem>.ladruno` beside the model, also the `.ladruno` read row: index time and one-step read time with the dataset's chunks and filters, and the same for `<stem>.results.h5` of the same run when it exists (V4L-c) |
| `npm run capture -- <model.h5> <out.png> [--pick=<OpenSees type>]` | write a still from a hidden window, with a beam selected (or an element of the `--pick` type); a second still `<out>.chain-end.png` when the chain is taller than the window; `<out>.framed.png`, `<out>.groups.png` and `<out>.role.png`; one `<out>.window-<kind>.png` per model-definition window; and, when the model has a `<stem>.results.h5` beside it, one `<out>.results-<i>-<stage>.png` per results stage at its last step, then the contour stills `<out>.contour-<n>-<what>.png` (the scan running, its first and last step, one component, and 1280 px), then the deformed-shape stills `<out>.deform-<n>-<what>.png` (scale 1 and 10 with the ghost, with a contour, two staged views, and 1280 px), then the element-contour stills, then the section-plane stills `<out>.clip-<n>-<what>.png` (before, one plane cutting a solid hollow, a corner cut, flip, an offset, Custom, six planes, a 7th refused, a click that misses cut-away geometry and the same click with the cuts off, the deformed contoured model cut at two steps, and 1280 px), then the plane-gizmo stills `<out>.gizmo-<n>-<what>.png` (one plane, three planes, mid-drag, rotated, and a legend over a gizmo taking the press), and the cut-face stills `<out>.caps-<n>-<what>.png`, taken before the section-plane stills (a flat-fill cap, the cap carrying the contour, two planes trimming each other's caps, a deformed step, and the caps off; on a mesh with no volumetric cell, one still of the panel saying it gets no cap), then, on a stage that records a crack pattern, the crack stills `<out>.cracks-<n>-<what>.png` (every crack, iso; the side view, edge-on, faces hidden; a minimum opening; and deformed), and, on a model that declares beam hinges, the hinge stills `<out>.hinges-<n>-<what>.png` (the markers on the model; then, when a stage records `hingeSummary`, by rotation, by moment/capacity, and at the middle step) |
| `npm run profile -- <model.h5> [--scenarios=a,b] [--reps=5] [--out=<dir>]` | drive a real window over the DevTools protocol through named scenarios (load, orbit, store events, results, contour, scrub, field switches, deformed, frame-by-frame play and slider drag, hover) and write `result.json` and a ranked `summary.md`: per scenario its time, fps, renderer and main CPU profiles with the top functions by self and inclusive time, the GC share and the machine's load, and the cost of one store event per subscriber. A scenario that changed nothing fails the run. Method and findings: [MEASUREMENTS.md](MEASUREMENTS.md#profiler-npm-run-profile) |
| `node scripts/replayBug.ts <file.apebug.json> [--model=<model.h5>] [--results=<results>] [--png=<out.png>]` | replay a saved bug in Node and say what goes wrong (see [When something looks wrong](#when-something-looks-wrong)); exit code 0 when nothing is found, 1 when something is, 2 when it cannot be replayed, 3 for leads only |
| `npm run dist` | build the Windows installer into `out/installer/` (see [Install](#install-windows)) |

## Layout

| Path | Holds |
|---|---|
| `src/reader/` | `read.ts` turns one file into a `ModelFile` through h5wasm; `node.ts` opens it from disk; `geometry.ts` reads the `/geometry` sibling and pairs it by `session_id`; `provenance.ts` reads `/provenance` and finds a declaration's source line |
| `src/chain/` | `resolve.ts` builds the definition chain; `signatures.ts` is the only table of OpenSees syntax the app uses |
| `src/mesh/build.ts` | flat render buffers coloured by physical group (pure, tested in Node) |
| `src/state/store.ts` | the single state store and its reducer (ADR 0112 D6); `results.ts` pairs a results file with the model by hash, and `activation.ts` derives a results stage's active elements from `/sequence` |
| `src/main/` | the Electron main process (file reads, measurement, capture) and the preload bridge; `pairing.ts` (the set of a stem), `session.ts` (the open set), `watch.ts` (watch the set), `source.ts` (go to source), `zones.ts` (reads `/geometry`, `/provenance`, the model's `/meta/lineage` and its `/sequence` element tags for the renderer) and `results.ts` (the open results file: its index, then one step at a time) |
| `src/panels/windows/` | the model-definition windows: `registry.ts` (one view per `WindowKind`), `frame.ts` (the Windows menu and the open windows, driven by `openWindow` / `closeWindow`) and one pure `(state) → DOM` view per kind, `<kind>.ts` |
| `src/renderer/` | the three.js viewport, the panels and the page; `navigation.ts` is the Z-up turntable camera, and `bindings.ts` is the only table of mouse and key bindings (left-click selects, right-drag orbits about the point under the cursor, middle-drag or shift + right-drag pans, the wheel zooms to the cursor, `F` fits) |
| `scripts/` | `build.mjs` (esbuild bundles), `launch.mjs` (starts Electron in a mode), `replayBug.ts` (replays a saved bug) and `profile.ts` (`npm run profile`; its pure half, `profile/analyze.ts`, is tested in `test/profile/`) |
| `fixtures/` | a small committed `model.h5` with beams; its README names the command that made it |
| `screenshots/` | stills for the maintainer to approve |

## When something looks wrong

Press **Save bug** in the header (or Ctrl+Shift+B, which works with no model open too) and choose where the
`.apebug.json` goes. It holds which files were open, what you did since the model was opened, the errors the window
caught, and a picture of the window. It names your files and groups, and the picture shows the model: the app sends it
nowhere, so think before you pass it on.

`node scripts/replayBug.ts <file>` does the same things again without a window and reports what goes wrong. It
prints what was done, what it found (a sentence per layer, then where), the leads, what it compared, and what it cannot
see (the GPU, the real window, the panels). A lead is a layer that looks wrong and is not proven to be, such as hinges that
stay when the shape moves: look there first. Finding nothing does not say the window was right: look at the picture
(`--png=`). Run it on the commit that saved the bug; it warns when the checkout is another. When the files are somewhere
else, name them with `--model=` and `--results=`. A fixed bug can be kept as a test: see `test/replay/bugs/README.md`.

## How the app reads a model

- Every inspector value names its source as an HDF5 path, with `@attr` for an
  attribute and `[i]` for a row or slot.
- Values marked **interpreted** needed OpenSees command syntax to find: the
  file stores element and beamIntegration arguments positionally, with
  cross-references as bare tags. `src/chain/signatures.ts` holds that syntax
  for the types it knows. Any other type is reported as unresolved by name.
- Section → material links are read directly: a Fiber section's patches,
  fibers and layers name their material by HDF5 path (`material_ref`).
- Schema versions follow ADR 0113, with one floor per zone (`ZONE_FLOOR` in
  `src/reader/read.ts`: neutral 2.10, opensees 2.12, geometry 1.0, provenance
  1.0, sequence 1.0), equal to Python's `reader_floor(zone)`
  (`tests/test_app_floor_drift.py`). A file from the floor to the app's version
  opens with no banner. A newer minor of the same major opens with one banner.
  A file below the floor, or of another major, is refused with a sentence
  naming the floor. The root `/sequence` zone (1.0, V3a) is read when a file
  carries it and is otherwise "not in this file", never an error.
- The app's version of each zone (`NEUTRAL_TARGET`, `OPENSEES_TARGET`,
  `GEOMETRY_TARGET`, `PROVENANCE_TARGET`, `SEQUENCE_TARGET` in
  `src/reader/read.ts`; `RESULTS_TARGET` in `src/reader/results.ts`) equals
  main's Python writer version for that zone, major and minor
  (`tests/test_app_target_drift.py`, which fails when a target is behind or
  ahead). So a PR that bumps a writer's schema version also bumps the app's
  target, in the same PR: read the zone's history entry for the new version in
  `architecture/h5-schema.md` first, then either read the new data or say,
  above the target constant, why the app does not need it. Never bump blind.
  The `/assembly` zone is the one Python zone the app does not read; the test
  lists it by name with the reason.
- The model-definition data: `/opensees/decls` and `/opensees/decl_params`
  (each declaration's parameters by field name, references as
  `{"$decl": key}`), the analysis chain, time series, patterns, recorders, fix
  records and `/opensees/stages/stage_NNN`, all into the one store. A
  malformed `decl_params` row (an unknown `$` tag, a reference to an undeclared
  key, a row out of range) refuses the file with its path, as Python's reader
  does.
- Colour: each element takes the colour of the smallest element-side physical
  group that contains it. Elements in no group are grey; OpenSees elements with
  no mesh cell (embedded rebar trusses) are drawn from their inline
  connectivity in near-white.
