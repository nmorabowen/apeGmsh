# ADR 0145 — apeGmshViewer render contract: one derivation per value, frames follow the scene, oracles that agents cannot skip

**Status:** Accepted (2026-12-16; approved by the owner), with Amendment 1 (2026-12-22). Merging the PR that carries this Status is the acceptance.
The open questions of the review take their stated defaults: reads are declared as dotted paths; S1 may land with a
shrink-only `KNOWN` ledger linked to issues; growing an exemption, a `skip` or a size pin needs a maintainer label; a
small seed set runs per PR and a wide one nightly. Whether stills may wait on "rendered digest = current" instead of
ADR 0128's two painted frames is settled in S11.

**Owner:** nmora

**Builds on** [ADR 0112](0112-files-are-the-model-and-a-read-only-app.md) D6 (one store, one-way flow) and
[ADR 0137](0137-apegmshviewer-large-models-and-tool-hosting.md) D7 (a step updates buffers in place) and D15 (per-view
state). **Carries over** the principles of ADR 0056 and the lessons of ADR 0084 and ADR 0098 Amendment 4 from the Qt
viewer, which ADR 0144 retires. **Uses** ADR 0128 D4 (a still waits for painted frames) and ADR 0144 D7 (the required
Windows `app-capture` lane). **Leaves alone** ADR 0141: plugins stay sandboxed tools, and nothing here reaches a
`ToolContext`. **Supersedes** nothing.

**Evidence:** [`internal_docs/spike_viewer_render_contract.md`](../../internal_docs/spike_viewer_render_contract.md).
**Review:** an independent design brief and two adversarial reviews (feasibility; efficacy with a back-test against 18
real fixes), summarised in "Review record" below.

## Context

The maintainer's complaint (2026-12-16): every new viewer feature breaks something already there. Hinges and links do
not follow the deformed shape; animation frames stick. The evidence file surveys all 286 commits that touched
`apeGmshViewer/src` in 75 days (about four a day, most by agents) and classifies about 90 fixes. Leaving out reader and
UI fixes, most share one shape: **a derived value computed, remembered or described in more than one place.**

- **Missed join (9 fixes, 6 of them deformation).** A feature placed glyphs from its own idea of node positions and
  did not deform, or did not deform link nodes (6bf6933a2, 8701e9236, 92bce2c73, 541969881-V9). Deformed positions are
  computed on six paths today.
- **Stale incremental (9).** A hand-written cache key is a second, partial description of what a build reads
  (7f6210428, 343e6b433, ee3ff5b94). Layer keys disagree on the same input; `hinges.ts:102` keys on
  `hidden.length` while its builder filters by membership, a live bug.
- **Missed frame (4).** Each frame request is guarded by a writer comparing against the last value *it wrote*. A second
  writer of the same property makes the guard see no change: the reference ghost stayed on screen for two months
  (336ed3c10 → 6bf6933a2).
- **Drift (7), effect memory (5 fixes in two days), unrepresented failure (3), races (5).** Two copies of one rule
  disagreed (620066df5); an effect remembered a derivation outside the store with no key (f28d49f41); a failed read
  showed "loading" forever (934579112); the older of two requests won (38d5582f7).

Every one of those fixes added a test, and the class came back. The tests guard instances. The first test that guards
a concern, `test/contract/layers.test.ts` (6bf6933a2), caught the link-node bug on its first run, and still misses the
hinge key, because its own move list is hand-written: it swaps hidden groups as two events, so no layer ever sees a
same-length swap.

The Qt viewer had the same disease, and three of its lessons bind here. A rebuild from state per step measured 405 ms
against 33 ms (ADR 0098 A4), so the runtime stays incremental and a rebuild is only an oracle. Prose rules did not hold
("a rule without a failing test is a suggestion", ADR 0056). Structural lints stopped their own pattern but not
interactions; behavioural oracles on real classes did (ADR 0084). The authors are agents who read little prose and make
red tests green, so **every rule here is a check that fails with a message naming the fix.**

## Decision

**D1. One `SceneInputs` per viewport.** Once per state change, each viewport derives one `SceneInputs` and hands it to
everything that draws or picks. Nothing else computes these values.

| Field | Holds | Computed today in |
|---|---|---|
| `drawn` | the visible-element maps after the hidden set, isolation and element activity | `applyVisibility` and every `elementMaskOf` caller |
| `positions` | one `FullPositions` and the derived points: every node (drawn or not), Gauss and station points | 6 paths (evidence §2) |
| `held` | the step, displacement, line-diagram, combination, difference and user-result data being drawn | pull closures (`viewport.ts:179-187`) and module holders (`contour.ts:414,514`) |
| `theme`, `planes`, `view` | the active theme, the section planes, the camera pose and view direction | a 14-call and an 11-call fan-out; the camera outside the store |

Every field is an immutable object replaced when its inputs change; its identity is its version. Over-invalidation is
allowed (a field may be replaced with an equal value); a missed replacement is not. Intent stays in the store, owned
where it is: ADR 0056's Rejected C (no central storage of intent) stands; what becomes single is the *computation* of
derived values, as 0056 itself prescribed. A second 3-D view (ADR 0137 D15) gets its own `SceneInputs`.

The kernels that compute these (`deformedPositions`, `vertexDisplacements`, `collapseZeroLength`, `visibleMaps`,
`elementMaskOf`, `buildNodeCoordsMap`) move to `src/state/kernels/`, and a dependency-cruiser allow-list pins their
importers. The list may only shrink.

**D2. Keys are generated from declared reads.** A layer is a `LayerSpec`:

```ts
interface LayerSpec<O extends THREE.Object3D = THREE.Object3D> {
  name: string;
  reads: { structure: StatePath[]; cursor: StatePath[] }; // store paths, as data, never a function
  uses: (keyof SceneInputs)[];
  deforms: true | { exempt: ExemptProperty };              // see D8
  build(s: State, x: SceneInputs): O;                      // runs when a structure read changed
  update(root: O, s: State, x: SceneInputs): void;         // runs when only a cursor read changed
}
```

The registry keys each layer on the `===` identity of its declared reads and inputs (the rule of
`state/memo.ts::memoSelector`). No layer holds a key. In tests both `State` and `SceneInputs` are recording proxies: a
layer, memo slot or job that reads a path it did not declare fails, naming the path. The structure/cursor split is ADR
0098 A4.2's: a scrub runs `update`, never `build`.

**No mutable module-level state** in `src/renderer` or `src/state`: a memo is either a `WeakMap` keyed by object
identity, or a per-viewport slot that declares its reads like a layer. Today's module holders and `let` memos
(`caps.ts:123,223`, `contour.ts:119,414,514,789,809,846`, `lineDiagram3D.ts:274`) go, and a lint keeps them gone.

**D3. A layer registry owns the scene.** `src/renderer/layers/registry.ts` lists every object that draws. The viewport
adds, syncs, clips, themes and disposes through it; the hand fan-outs and per-layer fields go. The objects
`viewport.ts` draws itself (surfaces, lines, edges, frame extrusion, shell slab, node and Gauss points, the ghost, the
missing-displacement markers) and the line diagram and caps become layers. The registry is internal to the model
window; the `tool-isolation` rule and its reverse keep it out of ADR 0141's `ToolContext`.

**D4. A frame is drawn iff the scene differs from the last scene rendered.** A digest walks the registered roots:
`visible`, attribute and texture versions, `material.version`, draw range, instance count, uniform values and plane
constants. After every state change the scheduler compares it with the digest of the last rendered frame and requests a
frame only if they differ. Syncs stop returning `changed` and stop calling `requestRender`. This is immune to any
number of writers, costs nothing for the events that draw nothing (most of the 246 reducer cases), and needs no
per-feature care.

Writers are of two kinds. *State-driven* writers run in the sync pass, and each property has one of them.
*Frame-driven* writers run inside `renderNow` and are listed (the ghost composite's pass, `clip.beforeRender`'s first
stamp, the gizmo and building-mark layout, the line diagram's camera flush, the halo pulse); the digest is taken after
them and excludes what they own. Camera navigation requests its own frames and is outside this decision.

**D5. Async work is a `Job`.** `src/effects/job.ts` gives every async derivation a key from declared reads, latest-wins,
a retry policy and a one-entry cache. The store holds `{ key, status: loading | ready | failed(reason) }`; large values
stay in the job and are served only for the store's current key, so A → B → A equals a fresh run at A. `Store.dispatch`
isolates listeners: one throw is reported loudly and never stops the listeners after it (it does today). The scope
includes the main process, the loader client and the tool ports, not only `effects.ts`.

**D6. One rule, one module.** A rule two places need (an effect and a layer, a panel and an overlay, the reader and the
drawing) lives in one module with an allow-listed importer set. Where two consumers must agree on an observable (a
panel's count and the arrows drawn), a consumer-agreement test compares them.

**D7. Oracles, each shipped with the mutation it must catch.**

| Oracle | Checks | Independent of the implementation? | Lane |
|---|---|---|---|
| O1 path independence | after any move sequence settles, the live scene equals a scene built fresh: a new store, new effects and fresh module instances replayed to the final state | no | Ubuntu, every PR |
| O2 no silent change | after every dispatch, the scene snapshot differs from the last rendered one only if a frame is pending, and no frame is requested if nothing changed | no | Ubuntu |
| O3 one writer | property interceptors attribute every write in a sync pass to one layer | no | Ubuntu |
| O4 declared reads | the recording proxies of D2 | no | Ubuntu |
| O5 mechanics and metamorphic rules | points on nodes at x + s·u for every node; s = 0 draws the undeformed scene; zero-length stays zero-length; isolate(G) draws exactly G's active elements; hide all then show all equals never hidden; a plane at infinity equals no plane; every colour mode colours every drawable kind | yes | Ubuntu |
| O6 reference goldens | apeGmsh's Python `Results` computes deformed node positions, drawn element sets, hinge sites and local frames per fixture step; `SceneInputs` matches within tolerance | yes | Ubuntu (goldens committed, regenerated by a script) |
| O7 incremental cost | per gesture (scrub, scale, hide, theme), a count spy of `build` and `update` and of buffer allocations: a same-stage step makes zero `build` calls | no | Ubuntu |
| O8 pixels | a seeded walk captured, then its final state opened fresh and captured, within ADR 0128's floor; pick at a drawn primitive's pixel returns that primitive; ADR 0144 goldens | partly | Windows `app-capture` |

**Moves come from the event union.** `test/contract/moves.ts` is a `Record<Event["type"], MoveGen | { skip: reason }>`
that `tsc` checks for exhaustiveness. A generator must change the state in most draws, and the table includes atomic
compound moves (isolate, swap), re-reads of the same file and injected read failures. A `skip` is allowed only for an
event that, applied to every fixture, changes no `SceneInputs` field and no layer key; a test proves it. Each
registered layer must change its output under at least one move on one fixture for each declared read. "Settled" means
no job loading, every `resultStep` ready or failed, and no drag; a layer that holds its last output on purpose (hinges
until the step arrives, caps during a drag) declares the hold, and the fresh build gets the same held data.

**D8. New features fail closed; ratchets only shrink.** A drawing class not in the registry fails (today's C1). An
exemption names an executable property, not prose: `staysUndeformed` asserts the output at s equals the output at 0,
`drawsNothing` asserts an empty scene. The exempt list, the `skip` table, the `KNOWN` ledger of known-failing cases
(each linked to an issue), the kernel allow-lists, the count of `requestRender(` call sites and of hand-rolled
latest-wins counters, and `size-baseline.json` may only shrink. Growing one needs a maintainer-applied label, checked by
`land_pr.py`. The viewer change guide gets an apeGmshViewer renderer section that says one thing: a drawing feature is a
`LayerSpec`, and `test/contract` is its specification.

## Slices

One PR per row, at most about ten files. The oracles land before the refactors they protect, and each lands red on the
commit that had its bug before it lands green. No renderer-wide freeze: migrations go one layer per PR alongside
feature work.

| Slice | Content | Size |
|---|---|---|
| S0 | `moves.ts` exhaustive table with atomic swaps and seeded walks; the hinge `hidden.length` case goes red, then is fixed; `Store.dispatch` listener isolation; the CapLayer exemption corrected | S |
| S1 | a `ViewportHost` seam (renderer, halo, rAF, resize and DOM injected) so a `Viewport` runs in Node through `onState`; `test/contract/scene.test.ts` with O1–O3 and the `KNOWN` ledger (evidence §4.2, §4.3); measured runtime and the per-PR seed count set from it | M |
| S2 | `SceneInputs`, the kernel modules and their allow-list at today's importers; the module holders and `let` memos removed | M |
| S3–S5 | Principal, Cracks and Gauss; the line diagram (it leaves the exempt list); the caps: each reads `SceneInputs` | S–M each |
| S6 | the registry, `LayerSpec` for the eight overlays, the reads probe (O4), the fan-outs deleted | M–L |
| S7a, S7b | the digest scheduler with a gate: a ghost-on frame on `stress_box`, GPU time included, measured before and after; then syncs return `void` and the guarded `requestRender` calls go | M |
| S8a–c | the inline objects as layers: ghost and markers; nodes and Gauss; surfaces, lines, edges, slab and frames | L, three PRs |
| S9 | `job.ts`, then one PR per effect (the element join first), then the main process and loader client; O7 and the quiescence check | M each |
| S10 | O5 metamorphic rules and O6 Python reference goldens | M |
| S11 | O8 on `app-capture`, after ADR 0144 merges | S |
| S12 | the renderer section of the viewer change guide | S |

Every slice lowers `viewport.ts`'s size pin.

## Consequences

- A new overlay is a `LayerSpec`: it gets deformation, clipping, theme, frames, disposal and its key from the
  registry. Forgetting a read, a join or a frame is a red test with a message, not a review finding.
- Frames follow the scene digest: an event that changes nothing visible costs nothing; a scrub still costs one frame per
  step, including the ghost composite while it is on. The digest walk itself must stay under 1 ms at 130k cells
  (S7a's gate).
- O1 with real reads is slower than today's contract test. S1 measures it and sets the per-PR seed count; a wider walk
  runs nightly.
- About fourteen PRs. Until S6 and S8 finish, two patterns coexist; the shrink-only ratchets make the registry the only
  place with room to grow.

## Not established

- **Panels.** The banner and cards have the stale-slice class too (3e26f99b5). A panel contract is a later ADR.
- **Camera and framing** (81393ee64) get their own tests, not this contract.
- **Probe coverage.** Declared reads are verified only on the paths the tests run. A rare branch can still read an
  undeclared path. Random walks and the sensitivity rule narrow this; they do not close it.
- **O8's tolerance over translucent surfaces.** Blended triangles differ frame to frame (`deform.ts:337-341`); the walk
  avoids ghost-over-translucent states or uses `spec/verdict.ts`'s stated tolerance, to be settled in S11.

## Alternatives considered

- **Contract tests only** (continue 6bf6933a2). Cheap, but the six position paths, the hand keys and the guarded frames
  stay, and the tests cover only the moves someone listed: evidence §1.1 again. `viewport.ts` cannot grow.
- **A frame per store event** (this ADR's first draft). Closes the missed-frame class, but pays the ghost composite on
  hundreds of events that draw nothing. The digest closes the same class for free.
- **A runtime reactive graph** (signals, MobX). Kills stale keys and missed frames by construction, but rewrites every
  layer and effect at once while four PRs a day land, hides dependencies from a diff, and adds proxy cost on hot paths.
  The test-time probe gives the guarantee where it matters with no runtime cost.
- **Rebuild from state at runtime.** Rejected by measurement (ADR 0098 A4) and by ADR 0137 D7; kept as O1.
- **Per-feature pixel goldens.** Agents regenerate goldens blindly. O8 compares a path with itself fresh instead.
- **AST lints only** (the Qt approach). Used here only where the pattern is syntactic (imports, module state, call-site
  counts).

## Review record

Three independent reads of the first draft (2026-12-16), each given the evidence and the code, not the author's
reasoning.

- **Independent design** (written without seeing the draft). Same diagnosis; it contributed the scene digest (D4), the
  exhaustive move table (D7), the `Job` primitive (D5), the structure/cursor split and the slice order. It disagreed
  with the evidence file in two places this text adopts: F3 is about guards comparing with the last value written, not
  the last frame rendered; and large values belong outside the store, their key and status inside it.
- **Feasibility review: approve with changes.** Blockers: the reads proxy did not see `State`, module holders, pull
  closures or the camera (now D1 `held`/`view`, D2); no headless viewport exists, because the constructor builds a
  `WebGLRenderer` and touches the DOM (now S1's `ViewportHost` seam). Majors: frame-per-event cost figures predate the
  ghost composite and are CPU only (now D4 and S7a's gate); per-frame writers make "one writer" false without a split
  (now D4's two kinds); a hand catalogue against 246 reducer cases recreates the exemption problem (now the proven
  `skip`); the slice order would write the fuzzer twice and freeze open PRs #3396 and #3399 (now one layer per PR).
- **Efficacy review: approve with changes.** It back-tested the first draft on 18 real fixes: 5 caught, 5 only if
  something more was specified, 8 not caught. Blocker: the fresh side shared module memos and effect-damaged state, so
  path independence could not see them (now D2's no-module-state rule and O1's fresh store, effects and modules). Majors:
  layers could read `State` around their declared reads (D2); exemptions were prose and already stale (D8 executable
  properties); trivial generators could satisfy discovery (D7 sensitivity rule); three of four oracles compared the
  code with itself (O5, O6 added; O8 picks); no performance guard (O7). After these changes it estimates 7–8 of 18
  caught outright; the rest are reducer meaning, main-process races (now in D5's scope), camera and panels.

## Amendment 1 (2026-12-22): "Save this bug", a session as a file that replays

The oracles above look at what a generator or a table reaches. A bug a person meets is reached by neither, and a
description of it is not something an agent can run. So the human's window saves one: a button beside the Search pill,
Ctrl+Shift+B, and a Spotlight command, which also work with no model open.

**What it records.** `Store.dispatch` has one observer, told of every event and of who sent it (`user`, or `app` for
the effects and the column feeds, which get the store through `asApp`, and for what the viewport's layers report). `src/state/bugLog.ts` keeps the person's gestures
whole and everything else as time, type and a short key, by a total table (`EVENT_KIND`), so a new event is
given its kind or does not compile. A run of `cameraMoved` is its last pose: it is all the store hears of the mouse. The
log begins again when another model is opened, with the settings that outlive one. At its cap it first folds the older
drags and playback into where they ended, so minutes of playback do not push out the setup, then lets the oldest go;
it counts both.

**What it writes.** `<model>-<date>-<time>.apebug.json`: the log, a few facts of the final state, the page's last errors,
the open set's paths with size and mtime, the build, and the window's picture. The page sends its part as text; main adds
the files, the build and the picture, and writes where its save dialog says, as ADR 0135 D7's CSV is written
(`src/main/saveBug.ts`). It holds the names of the user's files and groups, so it stays where it is saved and the app sends it nowhere. This is a new
file the user asks for, not the script, the CAD or `model.h5`, so ADR 0095 INV-2 and ADR 0112 stand as they are. No agent
mode saves one.

**The replay.** `node scripts/replayBug.ts <file>` runs the gestures twice on a headless `Viewport`, one at a time and as
recorded (gaps capped at 20 ms, and a read asked first answered last, which is how an older read used to win), and
reports a throw, a run that never settles, a missed frame (O2), two ends that differ and an end whose state is not the
session's. Then it asks two questions of the settled end:

- *Is it what a new viewport draws (O1)?* A second `Viewport` is built over the same store, blobs and effects, given the
  camera, and settled. The state is the same by construction, so a layer that kept something from the path differs. Nothing
  rebuilds the state from a list of what to set: such a list blames a sound app for what it forgets.
- *Does each layer move with the shape?* A layer wrong every time passes any comparison. The deformed shape is turned on
  and its scale changed: a layer that stays, with no exemption in `test/contract/layerContracts.ts`, on nodes that move, is
  a finding. One drawn on no node (a hinge, along its member) is a lead: where to look first, not a proof. A replay with
  only leads says so in its last line, by layer, and has an exit code of its own: it never says "nothing found".

Each run's viewport is built over the state the log began at, so what an earlier model left (a section plane, the
extrusion, an opacity) is there with no event to say so, as it was in the window. A finding is a sentence per layer (what
differs and by how much), then where.

A file the session's run wrote again is read again at the same place. Its earlier content is gone, so what only that
could explain is a warning. A run stops after three throws of one kind and says how much it left out. A bug fixed is kept
as a file in `test/replay/bugs/`, which the suite replays, with seeded walks over the fixture pairs that must find nothing.

**Its limits.** It sees the scene handed to three.js, not the GPU, the window, a tool window or anything drawn in HTML; it
opens no user file, variant or offer. The session's own scene is not in the file, so "nothing found" says what was
compared and points to the picture. What is wrong alike in every run (a value, a colour, a layer that never shows) and a
wrong value in the state itself (a contour range left from another step) are not seen, but for the movement above. A log
cut at its cap, or a gesture today's app refuses, is reported as found, never passed over. A file that changed since, and
a checkout that is not the build that saved the bug, are warnings.
