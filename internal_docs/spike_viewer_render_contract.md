# Spike: why apeGmshViewer features break each other (evidence for ADR 0145)

Date: 2026-12-16. Read-only survey of `origin/main` at `de8539229` plus branch commit `6bf6933a2` (PR #3400).
Three parts: the regression history (§1), the renderer as it is (§2), and what the project already decided or
learned (§3). §4 lists the live defects found on the way. Line numbers are `apeGmshViewer/src` at `6bf6933a2`.

## 1. Regression history

All 286 commits touching `apeGmshViewer/src` (2026-10-03 to 2026-12-16), their squashed `fix(...)` bullets, and the
107 `changelog.d` FIXED fragments that name the viewer. About 90 fixes were classified. Every fix added a test.

| Class | Count | Examples |
|---|---|---|
| F1 missed join: a feature skipped a cross-cutting concern (deform, pick, visibility, contour mode) | 9 (6 deformation) | 6bf6933a2 overlays on link nodes undeformed; 8701e9236 slab geometry nodes; 92bce2c73 zeroLength stubs; 541969881-V9 AEM ignored scale; 1db183841 contour bands skipped plain lines; ed2a44a36 ray cast took hidden beams |
| F2 stale incremental: a hand-built key or change check missed an input | 9 (+3 over-invalidation) | 7f6210428 loads key lacked the pairing; 343e6b433 and ee3ff5b94 line-diagram keys; 620066df5 effects and viewport keyed one slot differently; b20f00d26 shader program cache key; 3e26f99b5 banner slices |
| F3 missed or early frame | 4 (+1 listener isolation) | 6bf6933a2 ghost; f382bb3f5 and 1496d7aa4 stale captured frame; fc8a7b9a1 a throwing effect starved the viewport listener |
| F4 ordering and races | 5 (+1 slot ownership) | 38d5582f7 the older of two opens won; 0a0c0f40e a queued read never settled; b878ee556 late message from a replaced page; 743d8cafb two owners of the contour slot |
| Duplicate-logic drift: two copies of one rule disagreed | 7 | 4353f487b, c76c13f68, d7c23db0e, a5456bd87, 847886488, 58b361dba, 0a878e2d3 (λ(t), eleLoad decode, range list, panel count vs arrows) |
| Effect memory outside the store | 5 fixes in 2 days | f28d49f41, 9b8374b6b, fc8a7b9a1, a37d95917, 934579112 (the element join) |
| Unrepresented failure ("loading" forever) | 3 | 934579112, 1d993884d, d7c23db0e |
| Data/reader (not architecture) | ~24 | — |
| UI, perf, harness, render quality, IPC | ~24 | — |

What the history says:

1. **Every fix added a test; the class came back.** The tests guard instances, not concerns.
   `test/contract/layers.test.ts` (6bf6933a2) is the first that holds every layer to one rule.
2. **Fixes cause the next regression.** 92bce2c73 collapsed zero-length segments in the viewport only, so effects and
   the line-diagram layer keyed one cache slot differently (620066df5). 7e067381d (instanced arrows) broke comb bars
   the same day (b20f00d26). 81393ee64 broke plan-view framing inside its own PR.
3. **The ghost bug was latent for two months** (`onGeometry`'s ghost write dates from 336ed3c10, 2026-10-13). Frames
   are requested from OR-ed `changed` flags, so a second writer of a property makes the checking writer see no change.
4. **One mirroring test hid a bug:** e3a8c8411's fixtures encoded the same transpose as the code.

The shared shape behind F1, F2, F3, drift and effect memory: **a derived value computed, remembered or described in
more than one place.** F1 is a feature deriving node positions its own way; F2 is a hand-written key, a second and
partial description of what a build reads; F3 is two writers of one flag; drift is two copies of one rule; effect
memory is a derivation cached outside the store with no key.

## 2. The renderer today

**Order.** `Effects` subscribes about 25 listeners before `Viewport` (`app.ts:68,71`); effects never dispatch from a
listener (follow-ups go through `queueMicrotask`). `Viewport.onState` → `onScene` (`viewport.ts:673-739`): clip fan-out,
gizmos, caps, `onGeometry`; then either the mesh path (`setMesh`→`rebuild`, which returns early) or
`rebuild`/`applyVisibility` → `syncNodes` → `setHighlight` → `recolour` → `redeform` → `syncGauss` →
`syncLineDiagram` → `syncLoads` → `syncEntities`. Async step data re-enters as a `resultStep: ready` dispatch and pull
sources (`setStepSource`, `setDisplacementSource`, `app.ts:74-79`); particles and AEM are pushed by direct calls.

**Frames.** `requestRender` keeps one pending rAF (`:1931`). The loop is on demand. 18 call sites each guard the request
with their own `changed` test. A frame costs 0.2–0.5 ms CPU up to a 220,889-tet probe (MEASUREMENTS.md); the ghost adds
a depth pass, a 2×-supersampled ghost pass and a framebuffer copy, nested inside an `onBeforeRender` (`deform.ts:391-427`).

**Deformed positions are computed on six paths:** `redeform` (`:1001-1066`), `rebuild` (`:1500`), `syncGauss` with its own
key (`:810-823`), every overlay from `this.full` (via `overlayInputs` since 6bf6933a2, except Principal and Cracks, which
call `deformedPositions` themselves), the line diagram (`lineDiagram.ts:331-386`), and the caps from raw step rows
(`caps.ts:305-328`, skipping geometry-node placement).

**Hand fan-outs:** clip planes to 11 layers (`:690-705`, plus `clip.beforeRender` stamping every material each frame),
theme to 14 (`:344-389`), dispose and `scene.add` lists (`:188-284`).

**Layer keys disagree on the same inputs.** Hidden set: joined, by identity, by length (`hinges.ts:102`), or absent
(Supports). Theme: in some keys, not others. Phase: `stage:step`, `stage`, or drawn-step identity.

**Writers per quantity** (more than one each): ghost group visibility (`rebuild`, `redeform`), ghost children
(`applyVisibility`, `redeform`), edges visibility (`redeform`, `applyVisibility`), node points (`syncNodes`, `rebuild`,
`redeform`), selection highlight (`setHighlight` from four callers, `applyDim`, halo, picker).

## 3. What the project already decided

- **ADR 0112 D6**: one store, one-way flow; views render from state. The new ADR stands on it.
- **ADR 0137 D7**: "Step changes update existing GPU buffers. They do not rebuild the scene." D15: a second 3-D view
  needs per-view state, so any render context must be per viewport. Support target ~130k cells; step click-to-drawn
  41–47 ms on 54k nodes; orbit p95 16.9 ms.
- **ADR 0098 Amendment 4** (Qt): a pure `realize()` from state measured 405 ms per scrub against 33 ms and was replaced by
  keyed in-place updates. **A rebuild from state is a test oracle, never the runtime path.**
- **ADR 0056** (Qt, superseded by 0144): one owner per intent field; "derived state is never stored authoritatively —
  it is recomputed and pushed"; "the dispatcher is the only caller of `render()`". Its Rejected C (a unified
  registry *storing* scale/visibility) argued for local intent storage; a single *computation* of derived values,
  handed out read-only, is what 0056 itself prescribed.
- **ADR 0084** (Qt): AST guards alone did not stop the cycles; what worked was a render-count spy, headless sequences on
  real classes, and loud pumps. It already recorded a stale reference-ghost bug in the Qt viewer.
- **ADR 0128**: "the same events give the same frame twice (pixel diff)"; a still waits for two painted frames.
- **ADR 0138 D3/D8/A-D5**: selection, visibility and sets kept apart; the highlight indexes drawn geometry; the ID image
  is a cache that must key on what is drawn.
- **ADR 0141** (Proposed): plugins are sandboxed tools seeing `ToolContext`, not scene layers. A layer registry stays
  internal and must not leak into `ToolContext`.
- **ADR 0144** (open PR #3388): `app-capture` (Windows, real GPU, goldens) becomes required; Ubuntu `app-tests` has no
  WebGL2 under xvfb.
- **Deleted Qt guards** that worked: the diagram-kind registry (found real drift on landing), recurrence guards
  (G-HASH red on landing), `test_deform_follow_contract.py` (structural; the behaviour lived in a separate test).
  What failed: prose rules ("a rule without a failing test is a suggestion", 0056 Rejected D) and fakes
  (§2.2 of `results_viewer_adversarial_review.md`: fake actors green-passed a real bug).

## 4. Live defects found on the way (not fixed here)

1. **Hinge markers go stale on an isolate or swap that keeps the hidden count.** `hinges.ts:102` keys on
   `s.visibility.hidden.length`; `buildHinges3D` filters by membership (`state/hinges.ts:330-337`). Verified by reading.
2. **Two full rebuilds per scrub on models with element deactivation** (suspected): `syncStep` nulls the step before the
   viewport runs, and `applyVisibility` (`viewport.ts:1667`) masks with `stepSource()?.elementActive`, so deactivated
   elements reappear, then disappear on `ready`.
3. **Caps deform on their own path** (`caps.ts:319-328`) and can disagree with the drawn faces at geometry nodes.
4. **The ghost composite re-renders the scene inside `onBeforeRender`** and toggles `.visible` on blended objects
   during that pass (`deform.ts:412-414`): fragile, not a confirmed bug.
5. Supports key lacks the hidden set (the builder ignores it today); Principal and Cracks keys lack the theme (harmless
   today).
