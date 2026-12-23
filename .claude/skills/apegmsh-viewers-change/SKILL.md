---
name: apegmsh-viewers-change
description: >
  Checklist for CHANGING apeGmsh's viewer code: src/apeGmsh/viewers/ (results
  session/panes/slots, mesh/model viewers, web/trame viewer,
  backends/, diagrams/, scene/, session/, overlays/, ui/), tests/viewers/ and
  viewer_bench/, and the Electron app (apeGmshViewer/): what it draws
  (src/renderer/), its async reads (src/effects/) and its main process
  (src/main/). Use before touching dispatcher/pumps/reconciler, a
  diagram kind, a dock/pane/window, key bindings, a VTK/pyvista call, a viewer
  test, an apeGmshViewer layer, overlay or async read, or an IPC door. Every
  item points to the ADR, test, PR or archive entry that explains it.
  Not for USING the viewers from a model script (that is apegmsh-helper).
---

# Changing viewer code: checklist

Read this before changing anything under `src/apeGmsh/viewers/`, `tests/viewers/` or
`viewer_bench/`. Under `apeGmshViewer/`, read the renderer and effects section before changing
`src/renderer/`, `src/effects/` or `src/state/`, and the doors section before changing `src/main/`.
- Each item names a file and a phrase to grep for. Read that entry when the item applies.
- **[guard]** items are enforced by an AST test in `tests/viewers/`, run by CI's `suite` lane.
- Out of scope: using the viewers (`apegmsh-helper`), and proving a change looks right
  (`.claude/skills/apegmsh-viewers-visual-check/`).

## Before you start

- [ ] Read the ADR that owns the surface (index: `decisions/README.md` under
      `architecture/`): render seam 0042; pick 0045/0047; state and events 0056; concurrent
      geometries 0058; cascade freeze 0084; design system to legend 0087–0090; stills 0094;
      results session 0098.
- [ ] The results viewer is where fixing one thing breaks another. Before touching pumps, the
      dispatcher, batches or session restore, read
      `internal_docs/results_viewer_adversarial_review.md` › "Fixing X breaks Y".
- [ ] pytest imports the worktree (`pythonpath = ["src"]`), but a script or `python -m` imports
      the editable main checkout. Set `PYTHONPATH=<worktree>/src`; `python -m apeGmsh doctor`
      checks for this.

## State, events, rendering (ADR 0056 / 0084)

- [ ] **[guard]** UI code does not render, flip actor flags or import a backend. It calls
      owner mutators and fires dispatcher events. Enforced by `test_viewer_state_contract.py`
      (G-RENDER / G-ARTIFACT / G-IMPORT). Budgets ratchet both ways; raise one only with an
      ADR 0056 reason.
- [ ] **[guard]** Nothing outside a diagram reads its `_actors`. It has been empty since
      ADR 0042 R-B, so the read is a silent no-op. Enforced by G-ACTORS in the same file; it
      bit in #593 and again in #620.
- [ ] Don't guard the always-present dispatcher with `getattr` or `is not None`. See ADR 0084
      › "existence checks against the always-present dispatcher".
- [ ] Pumps must fail loudly, through `_failures.py` (ADR 0084 › "Pumps are loud"). The
      autouse `pump_failures` fixture fails the test. `except Exception: pass` hides errors;
      see `viewer_bench/README.md` › "Side trap found on the way".
- [ ] Batching several geometries? First read ADR 0084 › "multi-geometry batching call site".
- [ ] A new diagram kind lives in `diagrams/` and registers (`test_diagram_kind_registry.py`),
      overrides `sync_substrate_points` and `set_visible` (`test_deform_follow_contract.py`;
      the base `set_visible` walks the dead `_actors`), and imports no vtk
      (tests/test_diagrams_pure_no_pyvista.py (deleted in V5)).
- [ ] **Fixed one instance of a pattern? Grep for its siblings before pushing.** Every viewer
      guard incident was a sibling site the first fix missed: #593→#620, #1122→#1123,
      #743→#782, #781→#878, #374→184b5734.

## Qt / VTK lifecycle

- [ ] Create the QApplication before any QWidget. This bit twice (b6af330a, then #246); its
      test went with the legacy `ResultsViewer` (X3-d, #1734), so read commit b6af330a.
- [ ] **[guard]** Every `QApplication(...)` call is preceded, in the same function, by
      `prepare_qt_environment()`. G-QAPP-ENV in `test_viewer_recurrence_guards.py`: #743 guarded
      three sites and #782 found the fourth.
- [ ] Whatever opens a GL context or interactor closes it on dispose or close. See ADR 0098
      › "Amendment 1 caution 1 in a new place". The teardown test must assert that the
      *product* closed it, not the fixture (06f82f9a).
- [ ] The pane host is never the central widget. See `viewer_bench/README.md`
      › "Fixed by ADR 0098 Amendment 3".
- [ ] Navigation docks (outline, browser) are construction-time; never `restoreDockWidget` them.
      See `test_dock_invariant.py` › "returned 3+ times", which scans only the mesh and model
      viewers. Session pane docks call it by design (viewers/session/_host.py (deleted in V5), ADR 0098 A3.3).
- [ ] A key the window documents as global is a `QShortcut` with `ApplicationShortcut`, because
      `add_key_event` only fires while the viewport has focus. Tab needs an `eventFilter`.
      See `internal_docs/viewer_lessons.md` › "Key bindings in a VTK-hosted window". The digit
      keys are guarded by `test_dim_filter_keys.py`.
- [ ] **[guard]** `test_viewer_recurrence_guards.py` holds patterns a fix removed at one site
      while a sibling survived. G-VTK-REMOVED: no method a supported VTK removed (`vtk>=9.2`
      is unbounded; add a `REMOVED_VTK_API` row for the next one). G-GHOST-BIT: the hidden
      bit is 0x20, so import `HIDDENCELL`. G-HASH: no builtin `hash()`; use `zlib.crc32`.
- [ ] **[guard]** Style follows ADR 0087: no literal colours, no shouted labels, no dangling
      QSS. See `test_viewer_style_contract.py`.

## Tests

- [ ] Prefer headless tests. `RecordingBackend` asserts on the emitted layers;
      `frames_match_or_skip` compares pixels (never `array_equal`). Both are in
      tests/viewers/conftest.py (deleted in V5).
- [ ] A test that opens a real window is `@pytest.mark.qt` and runs one file per process:
      `pytest -m qt tests/viewers/<file>`. A command-line `-m` replaces addopts, so repeat
      `and not qt`; see `.github/workflows/tests.yml` › "`not qt` must be repeated".
- [ ] Test the widget a person uses, not only the session IR (bb0f3388, "gates for the class
      of defect the bench keeps finding"): `test_inspector_picker_law.py` asserts on the Add
      button. A dropped capability is a row in the #1199 parity tables (the parsing guard
      `test_session_capability_parity.py` retired with the legacy viewer, X3-d #1734).
- [ ] Added a new open or load door? Add it to `DOORS`; see
      `test_every_door_opens.py` › "A new door must be".
- [ ] Break each new test once: revert the fix and watch it fail. 03666479 is
      "mutation-proven".
- [ ] Viewer test traps (`caplog`, `importorskip`, `timeout=`, GL exhaustion, offscreen at
      import) are in `internal_docs/viewer_lessons.md`.

## apeGmshViewer renderer and effects (the render contract, ADR 0145)

The decision is `architecture/decisions/0145-apegmshviewer-render-contract.md`.
`apeGmshViewer/test/contract/` is the specification:
each file's header says what it holds, and where the ADR differs, the code and those tests win.
Paths below are under `apeGmshViewer/`. Run `npm run typecheck`, `npm run lint` and `npm test`.

- [ ] Fixed a real bug? Add it to `apeGmshViewer/test/planted.json` (the text to break and what breaks it):
      the nightly `viewer-mutation.yml` then proves the tests still catch it. A planted bug whose
      text moved is rewritten against the new code, never deleted.

A bug report comes as `.apebug.json` (Amendment 1): replay it first, with `node scripts/replayBug.ts <file>`. It names
the user's files, so it is never committed; `apeGmshViewer/test/replay/bugs/README.md` says how to keep one as a test on a fixture.
"Nothing found" covers only what its last lines name: look at the picture (`--png=`) too. "Nothing proven" (exit code 3) names the layers to look at first.
A new event needs a row in `EVENT_KIND` (`src/state/bugLog.ts`): a gesture that is replayed, or an answer that is not. One a drag or playback sends many of, setting its value whole, also goes in `CONTINUOUS`.

### Something drawn is a `LayerSpec`

- [ ] Add it to `LAYER_SPECS` in `src/renderer/layers/registry.ts`; the file header is the
      contract. The viewport makes, syncs and disposes it from there. A frame comes from the scene
      digest (`src/renderer/sceneDigest.ts`), so `sync` asks for none.
- [ ] Declare every read (`reads`, `uses`, `viewport`), and only what the layer reads, down to the
      field: a whole slice re-syncs on fields it ignores (#3439). Derived values (the drawn set,
      the positions) come from `SceneInputs` (`src/renderer/sceneInputs.ts`), never a derivation
      of your own.
- [ ] `cursor` names the reads that update in place; everything else builds. `CURSORS` in
      `registry.ts` is the list of what may be one (the step and its data, the positions, the
      marker size, ...): a new cursor path joins it, or `LayerSet` throws. An update makes no new
      buffer, sets `needsUpdate`, and bumps no version when no value changed (#3431, #3439).
- [ ] One writer per property: a second one is the stale-ghost bug (#3437, #3440). O3 in
      `test/contract/scene.test.ts` sees only `Object3D.visible` and buffers' `needsUpdate`.
      For material properties, uniforms, draw ranges and instance counts no test counts writers:
      O1 and O2 compare what is drawn (`sceneSnapshot.ts`), so hold "one writer" by review.
- [ ] A sync that throws hides its layer and names it in the banner by its `label`; the others go on (#3471).
      For that to recover, `sync` with no mesh drops everything the layer holds, its keys too, and hides its root,
      and with one it writes `root.visible`. `test/contract/layerFailure.test.ts` makes every layer throw.
- [ ] A `card` is switched on by `{ type: card, on: true }` (the contract tests and
      `gestureCost.ts` dispatch just that).
- [ ] Add the layer's name to the list in `test/contract/geometryPhase.test.ts`, with a setup that
      draws it: a layer that ignores the geometry phase can pass every other test (#3439).
- [ ] A new state slice the layer draws from joins `replayOf` and `reached` in
      `test/contract/o1.ts`, so the fresh run reaches it.
- [ ] A fixture really shows it, in the state where it draws. A rule no walked fixture reaches is
      untested: add the fixture, or sync the layer in that state (`test/contract/geometryPhase.test.ts`;
      #3437, #3439).
- [ ] It passes, and is covered by: `layers.test.ts` (a `CONTRACTS` entry in `layerContracts.ts`: coverage, fresh equals
      incremental, follows the deformed shape), `layerReads.test.ts` (undeclared and unused reads),
      `scene.test.ts` (O1 to O3), `incremental.test.ts` (no build or allocation on a scrub),
      `missedFrame.test.ts` (its own case, below), and O1 gestures of its own through `o1.ts`.
      A new store event gets a generator or a reasoned skip in `moves.ts`.

### An async read is a `Job`

- [ ] Use `src/effects/job.ts`, not a counter, an in-flight set or a remembered last key. `reads`
      lists what `key` and `run` read, and the key is read from the store alone (#3434).
- [ ] Wire it. A status kept in `s.jobs` adds the name to `JobName`
      (`src/state/types/jobs.ts`); a spec with its own `slot` adds it to the `JobSpec.name` union
      in `job.ts`. In `src/effects.ts`: construct it, subscribe its `sync` after the jobs it
      depends on, and dispose it in `dispose()`.
- [ ] Every request settles, ready or failed, and a failure carries its reason.
- [ ] Test path dependence through the real effects over a reader whose answers the test holds,
      each against a fresh run: A -> B -> A; A, closed, A; B begun and never landed; a file that
      changed during its read (`test/contract/resultsOpen.test.ts`,
      `test/contract/changedDuringRead.test.ts`; #3434, and the review on #3435).
- [ ] No dispatch inside a store listener: the outcome lands after an `await`. A stale re-read is
      the job's request, so a later subscriber sees the store's state (#3434).

### Proving it

- [ ] Every claim has a test that goes red when its line is deleted. Delete the line, run, record
      the red in the PR, restore. Look hardest at `needsUpdate`, a declared read and a key field
      (#3431, #3437).
- [ ] A missed-frame case where your change is the ONLY writer and its values really change.
      Another writer's change in the same pass, or gestures that bring back the same values, keep
      the suite green with the upload deleted (`test/contract/missedFrame.test.ts`; #3431, #3437).
- [ ] Test visibility rules directly (geometry phase, results stage, hide, isolate, and the
      switches): A -> B -> A and fresh-equals-live cannot catch a wrong constant, because both
      sides share it (#3439, #3440).

### Speed

- [ ] From `apeGmshViewer/`: `node scripts/gestureCost.ts --base=<checkout of the base commit>`,
      with `npm ci` run in `<checkout>/apeGmshViewer`. It A/Bs scrub, play, orbit and scale and exits 1 on a
      slowdown past its noise band. Run it by hand and quote the table in the PR.
- [ ] It switches on every card of each tree's own `LAYER_SPECS`: a change that adds a card needs
      the same setup on both sides (#3439).
- [ ] It cannot see the GPU, garbage collection, a small per-vertex cost or a real model's size
      (`--model=` and `--results=` print one, ungated). The script's header lists the limits (#3431).

### Ratchets only go down

- [ ] `apeGmshViewer/scripts/adr0145-baseline.json` (its `comment` says what each entry counts): lower a count
      or delete a name when you beat it. Raising a count, or a new name in `moduleState.let`, `mutable`
      or `memo`, in `layerExemptions`, `allocates` or `orderByHistory`, needs the maintainer's
      `ratchet-ok` label (`land_pr.py` check 13). `moduleState.weak` is not gated; review checks its key.
- [ ] `layerExemptions` names what `CONTRACTS` (`layerContracts.ts`) and `NOT_A_MESH_OVERLAY` (`layers.test.ts`)
      exempt, and `allocates` the cases of `ALLOCATES` (`incremental.test.ts`). Why an entry stands is
      said there, and the tests fail when the two differ (`layerContracts.ts` does not load, so the
      replay of a saved bug fails too), so change both. `orderByHistory` is `ORDER_BY_HISTORY` itself (`sceneSnapshot.ts` reads it).
- [ ] A new ratchet in that file joins `RATCHET_COUNTS` or `RATCHET_NAMES` in `land_pr.py`. `main`'s copy of the
      script does not know the key yet, so the PR that adds it needs `ratchet-ok`.
- [ ] Moving a module that holds listed state reads as a new name (`<file>:<name>`); so does renaming an
      exempt layer or class, or renumbering a drawing a name ends in (`LineSegments#2`). A revert of
      a PR that lowered a ratchet raises it: it needs `ratchet-ok` as well as `fixes-red-main`.
- [ ] A skip hard-coded inside a rule of a contract test is in no list, so nothing gates it: review looks for it.
- [ ] `land_pr.py` reads only that file. `KNOWN`'s length is held to its `known`, so only swapping
      an entry is ungated. Also ungated, though they should only shrink (ask the maintainer
      before adding to one): `NOT_MOVED` (`layerReads.test.ts`), the baselines in
      `effects.test.ts`, the skips in `moves.ts`,
      `apeGmshViewer/scripts/size-baseline.json` and
      `apeGmshViewer/scripts/deadcode-baseline.json`.

## apeGmshViewer doors (the Electron app, `apeGmshViewer/src/main/`)

The page is not trusted to name a path (owner ruling "option A", #2753). Read the
`main.ts` comments at `ungestured`, `windowSet`, `confined` and `fromCurrentPage` first.

- [ ] **A new IPC door that reads or opens a file is confined.** Compare the asked path with
      what main chose, by `samePath` (case-folded where the file system folds), and refuse
      before any read, so the set stays as it is. The doors today come in two kinds:
      - **read the path main holds**, never the asked string: `setFile` (the `results:*` and
        `geometry:open` doors; the window set's file, from `windowSet()`), `confined`
        (`user:read`, `user:readCase`; the set's `.user.h5`, and the model and results its
        staleness is judged against) and `setSources` (`source:goto`; the model's
        `/provenance` as main reads it now);
      - **approve the page's string, then read that string**: `model:open` and
        `viewer:requestOpen` through `ungestured` (the latest drop or a path main sent the
        page), `viewer:offerOpen` through `offerRows` (an offered set's files).

      Prefer the first kind for a new door. A path the model names is tested with
      `isRemotePath` before any `fs` call (`test/main/remoteRows.test.ts` wraps `node:fs` to
      prove it).
- [ ] **Gesture records live in main.** `dropped` is the latest path the preload's `gestured()`
      reported over the synchronous `viewer:dropped` (a File the page made has no path and
      reports nothing); the next drop replaces it, and an open does not spend it. `offerRows`
      mirrors the page's offer list (`PAGE_OFFERS` equals `state/reduce.ts` `MAX_OFFERS`, held
      by `setDoors.test.ts`), and a page load keeps only the rows of batches still waiting
      (`pageLoading`). Record a new gesture in main; never take it from the page.
- [ ] **Check the sender of a page message that arms main state.** Today `viewer:offersReady`
      is the one door that does: it counts only when `fromCurrentPage(e)`, that is, `e.sender`
      is the window's `webContents` and `e.processId` and `e.frameId` are the main frame
      `did-navigate` committed (`pageFrame`). A late message from a page being replaced
      re-arms nothing (VU15, #2776). `viewer:dropped` and `viewer:subscribe` take no such
      check; a new door that arms state uses `fromCurrentPage`.
- [ ] **A reload is a `did-start-navigation` too.** `did-start-loading` fires only when the page
      goes from idle to loading, so a reload while it still loads starts none. Per-page state
      in main is cleared in `pageLoading`, which runs on `did-start-loading` and on a
      `did-start-navigation` with `isMainFrame && !isSameDocument`. New per-page state is
      cleared there.
- [ ] **Error paths log with `shown()`, never `JSON.stringify` of a renderer value.** An IPC
      value can be a BigInt or a cycle; `JSON.stringify` throws, and the door rejects instead
      of answering `ok: false` with the reason. `shown` (bounded `util.inspect`, never throws)
      is in `main.ts` and `source.ts`. A file door resolves with the reason; it never rejects
      (VU11, #2750).
- [ ] **Test a door with the harness in `apeGmshViewer/test/main/`.** `electronStub.ts` stands in
      for `electron`. It is a strict proxy, so a new top-level Electron use fails by name until
      the stub has it; `ready()` makes a recording window, and `commitFrame`, `pageEvent` and
      `pageEvents` deliver its page events. A driver (`setDoorsDriver.ts`, `userDoorsDriver.ts`)
      loads `main.ts` in a child Node process, with `registerHooks` resolving `electron` to the
      stub, because main reads its mode from argv and watches its set; it prints one JSON line
      the test parses. `preload.test.ts` loads the preload against the same stub. Every path a
      refusal test refuses is a readable file, so the door would read it without the check
      (`setDoors.test.ts` header). Run `npm test` in `apeGmshViewer/`.
- [ ] **A door onto a second set reads it as a slot of its own.** There are six compare doors.
      VU10's (`variants:compare`, `compare:readStep`, `compare:close`) take a manifest row by
      index and label (`Study.row`, which resolves and confines it again at open time), never
      touch `windowSet`, `dropped` or `followModel`, read through their own `ResultsHost`, and
      are emptied in `pageLoading`. VU19's (`compare:model`, `compare:userRead`,
      `compare:userReadResult`) take no row and no path: `exactKeys` refuses any key but
      `name` and `component` (the last door's only), each reads the set in `study.compare`
      (confined again by `study.confine`), its answer names the slot it read (`slotOf`), and
      every one refuses with no compare slot. The compare `.user.h5` is judged against the
      compare set's own model and results, and nothing is written (INV-6). The tests are the
      pattern: `test/main/variantDoors.test.ts` (VU10, main's side),
      `test/main/compareDoors.test.ts` (VU19, main's side, against Python's golden) and
      `test/variants/doors.test.ts` (the spec, compiler, `Study` and preload around them).
- [ ] **The one write door is `workspace:save`** (VU9a, #2803; `main/workspace.ts`). It takes
      one edit with closed keys (`parseEdit`: a `path`, or any key the op does not name, is
      `bad-request` before any read) and writes only `windowSet()`'s `<stem>.workspace.h5`;
      `cannotWrite` refuses every mode but view. The owner's HG9 rules are code there: read
      the target whole and close it (a Node or h5wasm handle on the target blocks the replace
      on Windows, `EPERM`), map a blocked replace to `heldRefusal` (never a retry), and never
      move a held readable file aside (an unreadable one, a truncated HDF5 file included, is
      renamed aside as Python's writer does). Every edit carries `expect`, the `token` of the
      read it was made on (the bytes' sha256, or `absent`); main refuses `stale` when the
      window set's file is not those bytes, so a set switch or another writer never takes an
      edit made on the old read (#2890 review). A new write follows `saveWorkspace`'s order (partial created
      `"x"` through `reader/h5open.ts` `createH5`, verify, fsync, revision check, replace) and
      its tests: `test/main/workspaceSave.test.ts` kills a child mid-save
      (`workspaceKillDriver.ts`) and injects `EPERM` through `WorkspaceDisk`, because a real
      hold blocks only on Windows and CI's `app-tests` runs on Linux.
- [ ] **The second write door is `combinations:save`** (VU9b, #2693; `main/combinations.ts`):
      ADR 0130 A4 into the window set's `.user.h5`, which can be gigabytes. It copies the file
      to its own partial and appends there (`reader/h5open.ts` `appendH5` opens only a
      `.partial` for writing: `a` on the live file corrupts it when killed, the probe on
      #2693). Before the replace it closes the app's own `openH5` handles on the file
      (`closeHandlesOn`; one blocks the rename on Windows as `held`), and it checks free
      space before the copy. The save token is the path and `/meta@revision`, never a
      whole-file digest. `test/main/combinationsSave.test.ts` holds one test per HG9 rule, the
      kill at each step (`combinationsDriver.ts`) and a zone digest of every root group.
- [ ] **h5wasm 0.10.3 write traps.** A dtype's width comes from its letter, not its digits:
      `"<f8"` writes **f4** (use `"<d"`), `"<i4"` is i4 by luck of `i`. An empty array needs
      an explicit dtype (it guesses integer). `"x"` on an existing name returns a negative
      `file_id` instead of throwing (`createH5` throws). Prove a new layout with h5py reading
      it back (`apeGmshViewer/test/fixtures/vu9a/README.md` has the round trip).

## Before the PR

- [ ] Run the visual-check guide, and attach its reference and candidate stills to the PR.
- [ ] Add one `changelog.d/<slug>.md` fragment; never edit `CHANGELOG.md` (`internal_docs/changelog_workflow.md`).
- [ ] A bench finding is a claim about code, so re-check it against the code. See
      `viewer_bench/README.md` › "This entry was wrong for a while".

Found a new trap? Add it to `internal_docs/viewer_lessons.md` and one pointer line here. If
its shape can be detected mechanically, write an AST guard test in `tests/viewers/` instead.
