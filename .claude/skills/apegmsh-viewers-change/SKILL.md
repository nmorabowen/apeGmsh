---
name: apegmsh-viewers-change
description: >
  Checklist for CHANGING apeGmshViewer, apeGmsh's only viewer: the
  TypeScript/three.js/Electron app in apeGmshViewer/ (src/reader, src/state,
  src/renderer, src/panels, src/main IPC doors and agent modes, src/spec view
  specs, src/tools), its tests (apeGmshViewer/test, the *.e2e.ts scripts,
  tests/app_capture) and the Python shim apeGmsh.agent_view. Use before
  touching a reader, the store or a selector, a panel, a layer, a key
  binding, an IPC door, the --render spec, a ratchet baseline, or the
  app-tests / app-capture lanes. Every item points to the ADR, test header or
  source comment that explains it. Not for USING the viewer from a model
  script (that is the apegmsh skill).
---

# Changing apeGmshViewer: checklist

Read this before changing anything under `apeGmshViewer/` or
`src/apeGmsh/agent_view.py`. The Qt and PyVista viewers this guide used to
cover were deleted at V5 (ADR 0144); nothing under the old Python viewer
package is a place to add a feature.

- Each item names a file and a phrase to grep for. Read that entry when the item applies.
- A path that starts `src/`, `test/` or `scripts/` without `apeGmshViewer/` is inside `apeGmshViewer/`.
- **[guard]** items are enforced by a test or lint that CI runs (`app-tests`,
  `static-gates` or `app-capture`).
- Out of scope: using the viewer (the `apegmsh` skill), the Python results stack
  (`.claude/skills/apegmsh-viewer-results/`), and proving a change looks right
  (`.claude/skills/apegmsh-viewers-visual-check/`).

## Before you start

- [ ] Read the ADR that owns the surface (index: `decisions/README.md` under
      `architecture/`): the app itself 0112 (D4 wall, D5 stack, D6 one store, D7
      one window); agent views and `--render` 0128; model size and tool hosting
      0137; selection 0138; the plugin hook 0141; results formats 0122 and 0131;
      the user results file 0130; the workspace file and variants 0132; the
      retirement and its rulings 0144. The Python viewer ADRs (0042–0098) are
      superseded history: never cite them as a rule for the app.
- [ ] Read `apeGmshViewer/README.md`: "Commands", "Layout" and "How the app
      reads a model". It is the user-facing contract of every feature, so a
      behaviour change updates it in the same PR.
- [ ] Node 22.18 or newer. In `apeGmshViewer/`: `npm ci`, then `npm run
      typecheck`, `npm test` and `npm run lint`. TypeScript runs through Node's
      type stripping; nothing is compiled for the tests.
- [ ] The remediation plan `internal_docs/plan_apegmshviewer_remediation_2026-12.md`
      set the layer boundaries and ratchets below; read its section 2
      ("Principles") before moving code between layers.

## The wall and the layers

- [ ] **[guard]** The app never imports apeGmsh, never runs Python, never
      spawns a process but its own Electron binary, the material tester's
      `OpenSees.exe` (ADR 0135) and the user's editor for go-to-source (ADR 0112
      D3, D4). `scripts/check_app_wall.py` (W1–W3, `static-gates`) has no
      waivers. The only change that crosses the wall is a schema change, and it
      bumps the zone version.
- [ ] **[guard]** A panel (`src/panels/<a>`) imports only `src/state/store`,
      `src/state/selectors`, `src/state/types`, `src/ui/` and its own
      directory; `src/ui/` imports only itself and `src/state/types`. Panels
      read selectors and dispatch events; no panel talks to another (ADR 0112
      D6). W4 in `check_app_wall.py` and `npm run lint`
      (`apeGmshViewer/.dependency-cruiser.cjs`) hold the same rule over the same
      graph.
- [ ] **[guard]** The reader and the state layers import no value from each
      other (`READER_TO_STATE` and `STATE_TO_READER` are empty in the
      dependency-cruiser config); shared vocabulary lives in `src/schema/`.
      Every HDF5 read runs in the loader process (`src/main/loader/`); in
      `src/main/` only the two writers bind h5wasm (`H5_IN_MAIN`). Growing any
      allow-list is a maintainer gate.
- [ ] **[guard]** An h5wasm `File` is opened only through `reader/h5open.ts`
      (W5, lesson #2260).
- [ ] **[guard]** Every colour and font comes from `src/theme/tokens.ts`;
      `test/tokens.test.ts` greps the rest of `src/` for colour literals and
      checks the contrast ratios.
- [ ] **[guard]** Ratchets that only fall: the file-size ratchet
      (`apeGmshViewer/scripts/size-baseline.json`, `apeGmshViewer/test/sizeRatchet.test.ts`) and the
      dead-code ratchet (`apeGmshViewer/scripts/deadcode-baseline.json`,
      `apeGmshViewer/test/deadcode.test.ts`). Lower a baseline in any PR that removes code;
      raising one is a maintainer gate (PROGRAM.md section 4). Split a file
      before it passes the limit, never raise the limit.
- [ ] Mouse and key bindings live in one table, `src/renderer/bindings.ts`. A
      new gesture is a row there, never a listener in a panel.
- [ ] **Fixed one instance of a pattern? Grep for its siblings before
      pushing.** The Qt viewers' guard incidents were all sibling sites a
      first fix missed (#593→#620, #743→#782), and the app's reader and
      door rules exist for the same reason (W5, the confinement rules below).

## Reading a file

- [ ] The app reads what the schema says, and refuses what it cannot read
      **by name**: a banner row naming the file and the reason, never a blank
      viewport (`apeGmshViewer/test/failclosed.test.ts`). A missing optional
      group hides its feature, as `architecture/viewer-integration.md`
      "Optional reads" says.
- [ ] Pair results with their model by the provenance stamp's hashes, never
      by name (`src/main/pairing.ts`; ADR 0122 D3, ADR 0133). Python's
      `stamp_provenance` is the other half, and
      `tests/test_app_ladruno_pairing_oracle.py` checks the two agree.
- [ ] Read a value as Python reads it. Where the two languages differ (string
      stripping, NUL bytes, reductions), pin the Python behaviour with a
      golden from Python and say so in the test (VR5-u1, u3: #3357, #3361).
- [ ] Measure before claiming a size or speed: `npm run measure` writes the
      `apeGmshViewer/MEASUREMENTS.md` row, and `npm run profile` the scenario
      profile (ADR 0112 D5, "what gets measured gets managed").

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

## Agent views: `--render` and `apeGmsh.agent_view`

- [ ] The spec (`apegmsh-view/1`) is compiled and validated only in the app
      (`src/spec/`); the Python shim writes it and returns the manifest, and
      never checks it (ADR 0128 INV-2). A new view field is a spec change in
      the app, its `--describe` output and the skill paragraph, in one PR.
- [ ] Exit codes are a contract (`src/main/main.ts`, `--mode=render`): 0 every
      shot drawn, 1 a shot refused or the run failed, 2 the spec or `--out`
      refused with no window and no PNG. `agent_view.render_stills` maps them
      to `AgentViewError`.
- [ ] Quote values from the manifest, never from the pixels (ADR 0128 D3).
      The manifest's ranges and extrema are what `tests/app_capture` checks
      against the fixture's arrays.
- [ ] An agent mode never writes outside its `--out` folder and never changes
      the human's open window (ADR 0128 INV-1, as narrowed by ADR 0132).

## The two CI lanes

- [ ] **`app-tests`** (ubuntu): `npm ci`, `npm run typecheck`, `npm test`,
      `npm run lint`, then the pairing oracle with
      `APEGMSH_APP_ORACLE_REQUIRED=1`. It runs when `apeGmshViewer/` or a file
      its tests read changes; `land_pr.py` check 6 requires it then
      (`APP_PATHS`, #2864). The app cannot draw WebGL2 under xvfb (#2649,
      #2656), so nothing in this lane takes a picture.
- [ ] **`app-capture`** (windows-latest, #3379, required since 2026-12-16):
      builds the win-unpacked app from source and runs
      `pytest -m app_capture tests/app_capture` with
      `APEGMSH_APP_CAPTURE_REQUIRED=1`, so a skip fails. It compares the stills
      with goldens and the manifests with the fixture. `land_pr.py` check 6
      requires it on any PR inside `CAPTURE_PATHS`. A changed picture means
      new goldens from CI's frames, never from your GPU: the visual-check
      guide, section 4.
- [ ] The `*.e2e.ts` scripts under `apeGmshViewer/test/` start Electron and are
      not part of `npm test`. Run the ones near your change on Windows after
      `node scripts/build.mjs` (each header names its command), and say in the
      PR which you ran.
- [ ] A test that starts Electron or writes a temp folder cleans up after
      itself (`test/tmpdir.ts`; VR5-t4, #3343: 295k leaked `agv-*` folders).

## Before the PR

- [ ] Run `npm run typecheck`, `npm test` and `npm run lint` in `apeGmshViewer/`, and
      `python scripts/check_app_wall.py` from the repository root.
- [ ] Run the visual-check guide, and attach its stills to the PR. A screen the
      maintainer has not seen does not land (ADR 0112 D7, "The owner approves
      every screen").
- [ ] Add one `changelog.d/<slug>.md` fragment; never edit `CHANGELOG.md`
      (`internal_docs/changelog_workflow.md`).
- [ ] A review or bench finding is a claim about code, so re-check it against
      the code before acting on it.

Found a new trap? Add one line here pointing at the test or comment that holds
it. If its shape can be detected mechanically, make it a rule in
`scripts/check_app_wall.py`, the dependency-cruiser config or a test under
`apeGmshViewer/test/` instead.
