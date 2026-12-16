# apeGmshViewer — what the desktop app shows

apeGmshViewer is the installed desktop app the human uses to look at a
run. This page says what it opens and what it draws, so you can tell the
human where to look and read what they report back. It is not for checking
a solve yourself: that is `fem.assess()` / `results.assess()`
(`references/assess.md`). The app's agent commands (`--render`,
`--describe`, `--present`, `--snapshot`) are in `references/results.md`
§5, "apeGmshViewer from the command line"; the `.user.h5` you write from
Python is in its §4, "Combinations and the user file".

Never start the app to look for yourself. Its window belongs to the human.

## 0. What a model must declare for the app to show it

apeGmshViewer is **the** viewer: every Qt and PyVista viewer
(`g.model.viewer()`, `show_web`, `export_animation`, `.session()`) is being
retired (maintainer ruling 2026-12-16), and the model-authoring viewer goes
with no replacement: apeGmsh is code first. Do not point anyone at them.
The launchers open the app instead and return at once: `results.viewer()`
on the run's `.ladruno`, `fem.viewer()` and `g.mesh.viewer()` on the
snapshot written to a temporary `model.h5`, and
`python -m apeGmsh.viewers <model.h5 | run.ladruno>`. The app is
Windows-only today.

The app reads files, so nothing shows until the script writes it. Most of
the app's features need a declaration made **while building the model**;
adding it after the run means re-running. Before you finish a model script,
walk this table against what the human wants to see.

| To see | The script must |
|---|---|
| anything | reach `g.end()` (or leave the `with` block) with a `model_name` or `save_to=`; or call `g.save()` / `fem.to_h5()`. A session with no `model_name` and no script file (a notebook, `-c`) writes nothing and warns once; a partitioned run or an MPI rank other than 0 writes nothing unless `save_to=` is given |
| colour by physical group, the group legend, hide by group | declare physical groups **and** mesh |
| colour by structural role | a `role` on the physical-group record; no public `g.physical` call sets it yet, so the legend offers none today |
| loads, supports | `g.loads` (neutral `/loads`) and/or `apeSees` patterns and `fix` |
| the inspector chain, declaration names, patterns, stages, λ(t), hide/isolate by declaration | `apeSees(fem).h5(<the same model.h5>)`, which adds the `/opensees` zone. **`g.save()` alone does not write it** (its docstring says solver enrichment is a separate step) |
| any result | `<stem>.ladruno` beside `<stem>.h5`, carrying the ADR 0122 provenance stamp (`model_hash`, `fem_hash`, `stage_names`). The live route (`ops.run`) and the MPCO converter stamp it; a hand-run deck must call `stamp_provenance(ladruno_path, model_h5)` |
| nodal contour, deformed shape, node history, vectors | `ops.recorder.Ladruno(file=..., nodal_responses=("displacement",))`, i.e. `recorder ladruno -N displacement` (or the field you want) |
| Gauss / element contours, principal glyphs, von Mises | `elem_responses=("stresses",)` / `("strains",)` with every tensor component, and the `element_index_space = "fem"` stamp (written by `stamp_provenance` only when every result row is an element the archive pairs with its FEM id) |
| beam line diagrams | `-E section.force`, `section.deformation`, `localForce` or `basicForce`, plus the geomTransf in `/opensees` (so `.h5(...)` again) |
| reactions | `nodal_responses=("reactionForce",)`, plus supports in `/opensees` |
| zero-length spring forces (and `g.constraints.interface()` springs) | `-E force` |
| clip planes, caps | a mesh (caps need volume cells) |
| levels and grid lines (read into the app's state; the Building card and overlay are still to come) | `g.building.levels(...)` / `g.building.grid_lines(...)` before `get_fem_data()`, written as the `/building` zone (`references/fem-broker.md`, "`fem.building`") |
| the pre-mesh geometry layer | nothing extra: `<stem>.geometry.h5` is written at `end()`; it draws but cannot be picked |

The usual miss, in one line: the script calls `g.save()` or leaves the
`with` block, runs the analysis, and the app shows a mesh with no
inspector, no patterns and no λ(t), because `apeSees(fem).h5(...)` was
never called on the same `model.h5`. Recorder tokens and the emit contract:
`references/opensees-bridge.md`.

## 1. Opening a set

A run leaves its files side by side under one stem, and opening any one of
them opens the whole set:

```text
<stem>.h5              the model
<stem>.geometry.h5     the /geometry sibling
<stem>.ladruno         results (a partitioned run: <stem>.part-<N>.ladruno)
<stem>.results.h5      native results
<stem>.user.h5         combinations, user results, modes, spectra, entities
<stem>.workspace.h5    named sets, plot and view definitions (§9)
```

- **One results file per set.** When both a `.ladruno` and a
  `.results.h5` sit beside the model, the one the human opened wins if it
  is one of them; otherwise the `.ladruno`. The other is never read, and
  the banner names it. Opening any part of a partitioned run opens the
  whole part set, and an incomplete part set is refused by name.
- **Names compare case-insensitively** on Windows and macOS. Any other
  suffix is refused with the list of the six above.
- **The set is watched.** A rewritten file reloads once it has stopped
  changing. A sibling that appears or vanishes reopens the set. The
  `.user.h5` appearing, being replaced or being deleted re-reads it, and so
  does a rewrite of the model or the results, because its staleness depends
  on them. The `.workspace.h5` is read again the same way, and again after
  every model read (its verdicts are judged against that model).
- **A study of variants** opens from its `<study>.variants.json`; to switch, compare and show a difference, see `variants.md`.

### One `--render` call over a study

A spec that names `files.variants` covers the whole study in one call. A
shot names the row it draws with `"variant": {"index": <i>, "label": "<label>"}`,
both as the manifest has them (never a path); a shot without it draws the
spec's `files.model` set:

```json
{"spec": "apegmsh-view/1",
 "files": {"model": "plate_uncracked.h5", "variants": "study.variants.json"},
 "shots": [
   {"name": "uncracked", "variant": {"index": 0, "label": "Uncracked"}, "stage": 0, "contour": {"field": "DISPLACEMENT", "component": "y", "range": {"min": 0, "max": 0.18}}},
   {"name": "cracked",   "variant": {"index": 1, "label": "Cracked"},   "stage": 0, "contour": {"field": "DISPLACEMENT", "component": "y", "range": {"min": 0, "max": 0.18}}}]}
```

- The manifest is read again for every shot that names a row, so a rewrite
  between two shots counts. A label that differs from the row's (case
  included), an index the manifest lacks, a refused row, or a row whose file
  now resolves outside the study's folder refuses that shot: no PNG, and
  `manifest.json` gives the reason. The run exits 1 and the other shots
  still render.
- `variant` needs `files.variants`, and a shot's `compare` cannot be its
  own `variant`. Both are refused before any shot.
- A spec that names any row reads no `.user.h5`, so none of its shots may
  show a User Combination or a user result. The spec is refused if one does.
- Set a fixed `range` when the stills will be compared, so the colours mean
  the same value in each.

### What the app will open

The app opens only files a person or the app itself chose, never a path the
page asks for:

- a file the human dropped on the window;
- the file a double-click or a command line names, including a second
  `apeGmshViewer run.h5` while a window is open;
- the files of an offer you sent with `--present`, once the human clicks it
  (and the set that offer left, through its Back).

Every read of geometry, results or the `.user.h5` is confined to the files
of the set on screen. A path outside it is refused with a reason that
names the door and the path; nothing opens.

**Go to source** opens your script at the line that declared something,
in `$APEGMSH_EDITOR` (a template with `{file}` and `{line}`, such as
`code -g {file}:{line}`), else VS Code's `code`, else the OS text editor.
It opens only a source file the model's `/provenance` names. A row that
names another machine (a path starting `\\` or `//`) is never looked up and
never handed to an editor; go-to-source on it answers with the reason. On
Linux, when neither `$APEGMSH_EDITOR` nor `code` is found and the app falls
back to `xdg-open`, only a regular `.py`, `.pyw`, `.pyi`, `.pyx` or `.tcl`
file opens; with either one, any local file `/provenance` names opens.

## 2. The `.user.h5`

The app reads the set's `.user.h5` after the first frame, never before.
While it reads, the phase bar says **reading user file**; a file it cannot
open says **user file refused** (tooltip: why); a file that reads with
warnings says **user file: N warnings**. The app reads the file and does
not write it.

Refusal has three levels, as in Python: a bad `/meta` refuses the file; a
malformed zone refuses that zone and the others still read; a bad row
refuses alone, with its reason, and the rest of the zone stands.

**Staleness** is judged against the set's own files, never against what a
request names:

- against the model: the `fem_hash` and `model_hash` in the file against
  the model's `/meta/lineage`;
- against the results: the stored `results_hash` against a fingerprint of
  the results file on disk;
- each mode row: its lambda against the recorded LAMBDA of that mode.

Whatever cannot be compared is stale. A stale item is listed and says why
in its tooltip; it is never drawn as current.

## 3. The phase bar

The bar holds the phases (geometry, mesh, …) and then one button per state
family:

| Button | From | A click |
|---|---|---|
| **Stages** | the results file's stages | opens the first stage that records a step |
| **Modes** | the results file's mode shapes | opens the first mode; the modal table shows beside it |
| **Spectra** | `/spectra` of the `.user.h5` | nothing: listed only |
| **User Combinations** | `/combinations` of the `.user.h5`, then the model's `/opensees/combinations` | shows the first combination as a contour |

Each button shows its count, then ` · N stale` (or ` · stale` when every
member is), then ` · N refused` (or ` · refused` for a whole zone). The
tooltip names every member and every reason. A family with nothing to draw
is a disabled button that still lists. The bar shows even beside a single
phase when the `.user.h5` has something to say.

On a stage or a mode the bar is also the time scrubber: a picker listing
that family only, step −1 / play / step +1, a slider, and a readout such as
`step 3/5 · t = 0.6` (`mode shape` on a mode).

## 4. Modes and spectra

While a mode is on screen, the **modal table** card lists the
`/modes` rows of the `.user.h5`: mode, period, effective mass ratio and
cumulative ratio per component (percent), and a verdict, **current** or
**stale**, with the reason in the row's tooltip. The row of the mode on
screen is marked; a row matches only when its mode number and its lambda
both match the recorded mode. A mode with no row is shown without one,
not refused.

**Spectra** are listed in the button's tooltip, one line per case:
direction, scale, number of modes, damping (or "damping per mode"), and the
results it holds. A case draws through a User Combination that has a
`spectrum` term over it.

## 5. User Combinations

A click on User Combinations shows the first combination as a contour over
the model, and switches the colouring to contour. A picker in the bar then
chooses another. A combination is one state, so there is no scrubber; the
colour range is the combination's own values unless you fix it.

- It needs a mesh, and a nodal field and component picked in the Contour
  card.
- The readout beside the picker gives the rule and the sign:
  `linear · signed`, `srss · unsigned: contour only`, `sign unknown`, with
  ` · stale` when a source of it is stale.
- **An unsigned combination is refused as a deformed shape** (a modal rule,
  an envelope, or a `linear` over one): it lost the signs a shape needs.
  The refusal gives that reason. A signed one is not drawn deformed either: the
  app draws the deformed shape of a results step only.
- A row from the model's `/opensees/combinations` says `from model.h5` in
  the tooltip.

**Writing one in the app** (ADR 0130 A4). The `+` beside the families
opens the **New combination** panel in the right rail: a name, a rule
(and its envelope, fraction or damping), and terms, each a source address
(`kind`, `source`, `step`, `mode`) and a factor. While you type, the draft
is checked by the readers' rules beside the file's rows (a duplicate, a
cycle, a padded name or a missing fraction is refused with its reason),
then evaluated by the app's evaluator for one nodal component of the
`/spectra` cases it reaches, and the panel shows the range. A draft of
stage or mode terms stands but is not evaluated in the app (it combines
`/spectra` cases only); Python's `Results` evaluates it. Only a draft that
stands can be saved.

- **Save** adds a generation `g<N+1>` to `/combinations` of the set's
  `<stem>.user.h5`: the rows in force plus the new one. The app copies the
  file to `<stem>.user.h5.<host>-<pid>-<random>.partial`, adds to the copy,
  reads it back, and replaces the original only if `/meta@revision` has not
  moved; it never opens the live file for writing. A killed save leaves the
  old file byte-identical, and the next open sweeps the dead partial. No
  other zone changes.
- **Revert last save** undoes the save made last in this window, once: it
  puts `@current` back to the generation that was in force when that save
  was made, by the same copy-then-replace. It is offered only right after
  such a save, and refused (`stale`) when the file changed since. A window
  opened later has nothing to revert. Earlier generations stay in the file.
- Saving needs free disk space of at least the file's size (a second copy
  sits beside it while it runs), and refuses with a message otherwise.
- **Another program holding the file** (a Python session) blocks the
  replace: the panel names the file. Close it there and save again.
- The app adds to a `.user.h5` and never creates one: write it with Python
  first (`references/results.md` §4). Only the human's window saves.

## 6. The User Results group

The Contour card's field picker lists **Results** (what the recorder
wrote, by source), then **User Results** (the `/results` entries of the
`.user.h5`). Each row gives the entry's target (nodal, element, entity,
whole model), whether it is per state or state-free, and whether it is
stale.

A **state-free nodal** user result (footfall's `footfall`, for one) is
picked there, with one of its columns, and drawn as a contour over the
model at whatever phase is on screen: it belongs to no stage. Its values
are joined by node id, and a node the file leaves out or holds as `NaN`
is drawn as no data. The colour range is its own values unless you fix
it. It is a contour only: the Deformed card is refused while it is shown,
and it is never subtracted across variants or drawn over a User
Combination. A stale entry (A6: another `fem_hash`, or a re-run for an
`@basis="results"` entry) can be picked; the contour is refused with that
reason, and its values are never read. A per-state user result, or one on
elements, entities or the whole model, is listed only; its tooltip says
why.

A `--render` shot names one with `"source": "user"`, the entry as `field`
and the column as `component`, and no `stage`, `step`, `combination`
or `deform` (the spec refuses each):
`{"name": "ratio", "contour": {"field": "footfall", "component": "footfall_ratio", "source": "user"}}`.
The manifest's contour says `"source": "user"` and names the entry and its
basis. A shot that also
sets `compare` draws the compare variant's own user result instead (next
paragraph).

**The compare set's own user results.** With a variant open as the compare
set, the Variants panel also lists that variant's own `.user.h5` (never the
window set's file, even when an entry has the same name), with each entry's
staleness judged against the compare variant's own model and results. An
empty `/combinations` zone and a missing file are said as such. **Draw**
colours the window's mesh by a state-free nodal entry of the compare file,
by node id, and only when the two models are one mesh (the same
`fem_hash`); otherwise it is refused with the reason, and nothing is
interpolated. The legend names it `<variant>: <entry>`. It is a contour
only, it replaces Show difference (and the other way round), and Close on
the compare row ends it. The Draw is in the window, and a `--render` shot
names one too: `"source": "user"` plus `compare`, where `compare` is the
variant's label, `contour.field` its entry and `contour.component` its
column, never the legend's `<variant>: <entry>` string:
`{"name": "ratio_b", "compare": "Cracked", "contour": {"field": "footfall", "component": "footfall_ratio", "source": "user"}}`.
The shot takes no `stage`, `step`, `combination` or `deform`, and `compare`
cannot be the shot's own `variant`. The manifest's contour says
`"source": "user"` with `user.compare: {variant, entry}`; `user.name` is then
the legend string, which can equal a window entry's name, so tell the two
apart by `compare`. The shot is refused, with what the file offers, when the
variant is not in the manifest, the compare set does not open or is not read
in time, the entry or column is missing, or the entry is stale.

## 7. Entities

The `/entities` of the `.user.h5` draw where they are, with no switch:

- a **section cut** as its bounding polygon, or as its plane where it
  crosses the model's box, with a tick toward the kept side and a marker at
  the point its moments are about;
- a **storey** as the plan outline (convex hull) of its nodes at its
  level, faintly filled, with a marker at its reference point;
- a **point set** as a marker at each point.

They draw only while the zone reads and is current and the model is on
screen (not on the geometry phase). Refused rows never draw. A storey
naming a node the model does not hold is not drawn; the reason is a warning
in the developer console (DevTools), not in the window.

## 8. Loads & SPs, Reactions, Vectors, Principal, Springs and supports

On the Loads & SPs, Reactions, Vectors, Principal and Springs cards every arrow is sized on screen: the
head is twice as long as it is wide and
`head` pixels long (12 by default; 10 on Principal, where a Gauss point carries up to six arrows), and a shaft stays between 15 and 80
pixels times the card's `scale`. Zooming rebuilds nothing. **thin out** (on
by default) draws one arrow, the largest, where several would overlap;
zoom in to see the rest.

**Loads & SPs** shows when the model has loads, off the geometry phase.
**3D loads** (off by default) draws them; **F**, **M** (double-headed),
**elem** (beam and surface element loads) and **SP** (non-zero prescribed
displacements and rotations) filter the kinds. **scale by λ(t)** scales
each pattern by its time series at the step on screen, and **support
holds** adds the support-reaction hold patterns. The colour menu offers one
colour, by load type, or by magnitude (jet). Each pattern is a row; a
click toggles it, and **active stage** resets to the stage's patterns.

**Reactions** shows when the step on screen records reaction forces or
moments. **3D reactions** (off by default) draws them: forces as arrows
pointing at the supports with a 45° tick across the tail, moments as half
circles about their axes (right-hand rule). **F** and **M** appear only for
a kind the step records. The menu picks the resultant, the X, Y, Z
components, or one axis (Z only when it is recorded). It draws at the
supports; **all nodes** adds the reactions recorded elsewhere (a free
node's residual, a constrained node's constraint force).

**Vectors** shows when the stage on screen records a nodal vector field:
each nodal field with two or more axes, such as `DISPLACEMENT`, `VELOCITY`
and `ACCELERATION` in a `.ladruno`. **3D vectors** (off by default) draws
the picked field as arrows that start at the nodes and point along the
vector, and they follow the deformed shape. A rotational field
(`ROTATION`, `ANGULAR_VELOCITY`, `moment`) draws a half circle about each
node's axis (right-hand rule). A 2-D model's lone `Rz` is not offered: the
fork's schema allows it to hold a pore pressure. The menu picks the
resultant, the X, Y, Z components, or one axis (Z only when the field
records it). An axis the field does not record falls back to the
resultant. Lengths are relative to the step's largest vector, so the card
shows direction and relative size, not a value. Vectors under 1e-6 of
the largest are not drawn. An `apegmsh-view/1` spec has no key for the
card, so `--render` cannot draw it.

**Principal** shows when the stage on screen records a stress or strain
tensor at the Gauss points of a `.ladruno` whose element ids are verified
(a group needs its xx, yy and xy components). **3D principal** (off by
default) draws, at each Gauss point, an arrow along each principal
direction: the length follows |p|, the colour is the signed value on a
diverging map over −max..max of the step (RdBu_r by default: compression
blue, tension red). A direction is an axis, not a sense: **axis** (the
default) draws a head each way from the point, **arrow** one head along
the sign-canonical direction, as the Qt diagram does. **p1**, **p2**,
**p3** pick the principal values (p1 ≥ p2 ≥ p3); the menu picks the field
(`stress`, `strain`). The arrows follow the deformed shape, and **thin
out** hides a point's arrows together. The tensor is Python's
`principal_frame`'s: a strain's shear is read as engineering and halved,
and a zz the element does not record is taken as 0 (plane stress for a
stress, plane strain for a strain); the card says both. Principal values
under 1e-6 of the largest are not drawn, so a 2-D element's zz draws
nothing. A field the card cannot draw is listed as "(not drawn)", with its
reasons. Like the Vectors card it shows direction and relative size, not
values, and `--render` cannot draw it.

**Springs** shows when the stage on screen is one `.ladruno` that records
the `force` of zero-length springs: 2-node elements whose two nodes
coincide, such as `zeroLength` and the springs `g.constraints.interface()`
emits (record `-E force`). **3D spring forces** (off by default) draws one
arrow per spring, its tip on the spring, along the force node j applies to
the spring: tension-positive, as the Qt diagram's basic force, so a spring
stretched along +x draws +x. The force is read in the global frame, so a
skewed (`-orient`) or an interface spring draws exactly; at a spring's
ground node the Reactions card draws the opposite arrow. The menu picks the
resultant, the X, Y, Z components, or one axis. Forces under 1e-6 of the
step's largest are not drawn; a failed read says why on the card. Lengths
are relative, as on Vectors. Per-direction arrows (`basicForce`), rotational
springs and a partitioned `.ladruno` set are not drawn yet, and `--render`
cannot draw the card.

**Supports**: the **BC** switch in the Display card (off by default) draws
the restraints from the model alone: an arrow into the node per restrained
translation, a half circle per restrained rotation.

## 9. Named sets — the Sets panel and `<stem>.workspace.h5` (ADR 0132)

The **Sets** panel in the right rail keeps what the human makes in the
window in the set's `<stem>.workspace.h5`, beside the model. The app
writes two things, and only from the human's window: this file, and a User
Combination into the `.user.h5` (§5). The agent modes (`--render`,
`--describe`, capture) read both and never save.

- **Naming a set.** Pick **Nodes** or **Elements**, click the model
  (Shift+click adds), type a name and **Save set**. Nodes: each click
  takes the node of the clicked element nearest the click. Elements: the
  OpenSees tags of the selected cells; a cell with no
  `/opensees/element_meta` row is left out, with a note. Main takes each
  member's coordinates (a node's position, an element's centroid) and the
  model's `fem_hash` / `model_hash` from the model file itself. A name
  the file already holds is refused: rename or delete that set first.
- **Rename** and **Delete** act on one row; every other row is copied
  verbatim, refused rows included.
- **Verdicts**, each with its reason, judged against the model on screen
  exactly as Python's `WorkspaceFile.verdicts()` judges them:
  `current` (every identity hash equal), `moved` (the hashes changed and
  every member sits where it was; the next save records the new hashes),
  `partial · k of n` (a plot that reads it refuses until the human clicks
  **Accept the survivors**, which keeps the k, in order, with the model's
  hashes) and `lost · 0 of n` (pick it again, or delete it). A row that
  refuses alone is listed with its reason. Stored plots and views are
  listed by name; drawing a plot is a later slice.
- **Saving is atomic.** The app reads the old file whole and closes it,
  writes a new file beside it as `<stem>.workspace.h5.<host>-<pid>-<random>.partial`,
  reads that back, and replaces the old file in one rename only if no one
  else changed it meanwhile (`revision-moved` otherwise: save again). A
  save that dies leaves the old file whole. An edit made on an earlier
  read of the file (another writer saved since, or another set opened
  meanwhile) is refused with reason `stale`, and the panel reads the
  file again.
- **Another program holding the file** (a Python session with it open)
  blocks the replace on Windows. The panel then says so, naming the file:
  close it there and save again. Nothing was replaced, and the app does
  not retry on its own.
- **An unreadable file** (not HDF5, a truncated one included, or no
  version key; the same files Python's `write_workspace` moves aside) is
  never written over:
  the save moves it aside to `<stem>.workspace.h5.unreadable-<UTC time>`
  first, and the banner names that file once, until closed.
- **A newer file** (workspace 1.1 and up, written by a later apeGmsh) is
  shown read-only with a banner; nothing writes over it.

The page never names the file: main writes the window set's own
`<stem>.workspace.h5`. To make sets from a script instead, or read the
human's, see `references/results.md`, "What the user makes".

