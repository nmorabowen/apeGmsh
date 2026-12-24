# Plan: bring apeGmshViewer back in line (chain V, links VR0–VR5)

**Status:** Accepted, 2026-12-03. The maintainer took the proposed answer to every decision in §6 ("Accept defaults, file"); the record is §6.1. VR0 and VR1 are filed as slice issues on #1283.
**Chain:** V (#1283), as product work under PROGRAM.md §11: it uses T's landing machinery (hub locks, Opus review, the landing token) and is not a close criterion.
**Source:** the assessment of 2026-12-03 on `main` a7fe1c8f5, summarised in §1. Every claim there was read on both sides or measured with a command named in §7.

## 1. What the assessment found

The app is sound in design: one store, an exhaustive reducer, typed IPC in `main/ipc.ts`, a loader process, and dependency-cruiser enforcing the panel wall. `npm run typecheck` and `npm run lint` are clean, and every `src/` file but one is reachable from the six build entries. The problems are drift:

**Duplicates whose copies already disagree (bugs):**

| # | What | Where | How they differ |
|---|---|---|---|
| R1 | Time-series λ(t) | `src/state/loads.ts::evaluatePatternSeriesFactor` and `src/state/spanLoads.ts::resolvePatternTimeSeries` | loads ignores `factor` on archived `time`/`values` tables, ignores `t_start` on `Linear`, returns 0 past a `Path`'s end (spanLoads honours `use_last`), lacks the `Sine` alias, and never applies the pattern's `-factor` |
| R2 | eleLoad `-beamUniform` decode | `src/state/loads.ts::parseOpsPatternElementLoads` and `src/state/spanLoads.ts::extractElementLoadRows` | only spanLoads detects the 3-D 8-value Tcl/C++ order, so loads draws such a trapezoid with wrong values; they also differ on 1-value 3-D rows, non-numeric tokens and the `-range` cap |
| R3 | `inactiveElements` | `src/state/loads.ts` and `src/state/selectors.ts::inactiveElements` | loads skips the fem_hash "unbound" guard, so it can hide elements the viewport still draws; stages are matched by name three ways |
| R4 | Contour column feeds | `src/renderer/contour.ts::CombinationFeed`, `UserResultFeed`, `VariantRunner` | near-copies; a synchronous fetch throw is handled in one and escapes in another |
| R5 | `.part-N.ladruno` name rule | `src/reader/ladruno.ts::PART_FILE`, `src/reader/ladrunoParts.ts::PART_NAME`, `src/main/pairing.ts::PART_FILE` | only the first is case-sensitive, so `X.PART-0.LADRUNO` passes `openLadruno`'s part guard while pairing treats it as a part |

**Lower-risk duplicates:** `H5T_*` constants in 10 reader files and six "one-element attribute" helpers; `toFloat64`/`checkStep`/component aliases in `reader/ladruno.ts` and `reader/results.ts`; `shown()` ×4 and the partial-write save path ×2 in `src/main/`; panel DOM helpers (`button`, `refEl`, card styles) and about 9 number formatters; binary search ×8, `signedArea2D` ×2, `rectLoop`/`circleLoop` ×2.

**Dead code:** `src/chain/resolve.ts::resolveChain` and its `Resolver` (about 250 lines, unused by the app since #1313; `src/state/decls.ts` holds byte-identical copies of its `fmt` and `FAMILY_DIR`); `src/combination/userSource.ts` (reached only by tests); 30 more exports used only by tests; 7 exports referenced nowhere; about 845 exports used only inside their own file.

**Architecture drift:**

| # | Finding | Baseline |
|---|---|---|
| A1 | `src/effects.ts::Bridge` is a hand-written second copy of `main/ipc.ts::PreloadApi`; `LoaderReply.value` is `unknown`; about 40 IPC handlers validate input by hand | 1 copy |
| A2 | h5wasm is imported in the window-owning main process outside `main/loader/` (`main.ts`, `combinations.ts`, `workspace.ts`, `zones.ts`, `modes/measure.ts`), which the ADR 0137 D2 rule does not catch | 5 files; 19 value edges `main/` (non-loader) → `reader/` |
| A3 | reader and state import each other's values; panels reach the reader one hop through `selectors.ts` re-exports; the reducer imports 13 selector functions | reader→state 7 edges, state→reader 7 |
| A4 | Bridge calls outside `effects.ts` (`renderer/app.ts` user-file feed, `renderer/contour.ts` feeds) | 2 files |
| A5 | Eight files over 2,000 lines, each mixing 5–10 jobs: `reader/ladruno.ts` 2730, `state/loads.ts` 2694, `state/selectors.ts` 2286, `effects.ts` 2200, `renderer/viewport.ts` 2188, `state/lineDiagram.ts` 2104, `state/spotlight.ts` 2082, `reader/read.ts` 2070 | 8 |
| A6 | Ad hoc module-global single-slot memos (`state/loads.ts`, `state/lineDiagram.ts`, `state/extrapolation.ts`, `renderer/contour.ts`, `renderer/caps.ts`) shared across windows; most selectors unmemoised | — |
| A7 | No direct tests for `main/modes/measure.ts`, `main/modes/render.ts`, `panels/windows/materialTest.ts`, `tools/window.ts` | 4 modules |

Already filed, folded in rather than refiled: #2359 (`state/contour.ts::columnOf` `Map` caps at 2^24), #2362 (the 2^24 tracking issue), #2846 (extrapolation SIGSEGV flake), #2733 (e2e CI lane).

## 2. Principles

1. **Correctness before structure.** The disagreeing duplicates (R1–R5) are fixed first, while the code is still where reviewers know it. Moving code that is about to change doubles the review.
2. **Prove before you cut.** No split lands without a move proof, and no rule tightens without a ratchet that can only shrink. `scripts/verify_move.py` reads Python only, so VR0 builds the TypeScript equivalent first.
3. **One hub at a time.** A split holds `freeze:<file>` with an expiry; a semantic slice holds `lock:<file>`. Disjoint Owned files per link, at most 6 slices per link (apegmsh-program §2).
4. **Fix by unifying, not by picking a copy.** Where two copies disagree, the oracle is the Python side (`src/apeGmsh/opensees/time_series/`, `src/apeGmsh/results/_beam_diagrams.py`) and OpenSees semantics, never "whichever the viewer used more".
5. **No user-visible change without D7.** Anything that changes a pixel or a printed number (formatter unification, load arrows after R1/R2) carries owner stills.

## 3. Links

Orchestrator: Opus @ medium (PROGRAM.md §2, V from V2 on). Workers pinned as usual: `prog-mechanic` for moves, deletions and ratchets; `prog-builder-opus` for semantic slices, reviewed by `prog-reviewer-opus`.

### VR0 — Proof tooling and ratchets (mechanical; gates VR2–VR5)

| Slice | Class | What | Owned (indicative; derive on dispatch) |
|---|---|---|---|
| VR0-a | mechanical | `apeGmshViewer/scripts/verify_move.mjs`: the TypeScript analogue of `scripts/verify_move.py`. Multiset of normalised top-level declaration bodies (TS compiler AST, positions and comments stripped) keyed by name, base vs head; self-test that plants a changed body and a dropped export and proves it fails | `apeGmshViewer/scripts/verify_move.mjs`, `apeGmshViewer/test/verifyMove.test.ts` |
| VR0-b | mechanical | `npm run deadcode`: the unused-export and unreachable-file scan, with a shrink-only baseline (test-only exports 31, zero-reference exports 7, unreachable files 1). It runs as a `node --test` file, so the existing `app-tests` lane picks it up with no workflow change | `apeGmshViewer/scripts/deadcode.mjs`, `apeGmshViewer/scripts/deadcode-baseline.json`, `apeGmshViewer/test/deadcode.test.ts` |
| VR0-c | mechanical | dependency-cruiser rules with shrink-only allow-lists pinned at today's edges: no reader→state and no state→reader value imports (7 each), h5wasm and `reader/` values from `src/main/` only in `main/loader/` (5 files / 19 edges), panels may not reach `reader/` transitively. Plus a file-size ratchet: no new `src/` file over 2,000 lines, the 8 existing ones may only shrink | `apeGmshViewer/.dependency-cruiser.cjs`, `apeGmshViewer/test/lint.test.ts`, `apeGmshViewer/test/sizeRatchet.test.ts`, `apeGmshViewer/scripts/size-baseline.json` |

Gate: none. VR0-a gates VR4; VR0-b gates VR2; VR0-c gates VR3.

### VR1 — The disagreeing duplicates (semantic; starts in parallel with VR0)

`state/loads.ts` and `state/spanLoads.ts` are shared by VR1-a/b/c, so those three run **in sequence** under `lock:apeGmshViewer/src/state/loads.ts` and `lock:apeGmshViewer/src/state/spanLoads.ts`. VR1-d runs beside them.

| Slice | What | Oracle and damage cases (card lists them all) |
|---|---|---|
| VR1-a | One evaluator `src/state/timeSeries.ts`; `loads.ts` and `spanLoads.ts` call it and lose their copies | Python `time_series` primitives and OpenSees: `Constant`, `Linear` with and without `t_start`, `Path` with `dt`/`time`, `prepend_zero`, `use_last`, archived tables × `factor`, `Trig`/`Sine` with the `t_finish` alias and `zero_shift`, the pattern `-factor`, a missing or unknown series (refuse by name, not `1`) |
| VR1-b | One eleLoad decoder `src/state/eleLoad.ts` returning a rich row; arrows and `BeamSpanSegmentLoad` project from it | `-ele`/`-range`/`-type` walk; 2-D and 3-D value counts; the 3-D 8-value Tcl/C++ order; non-numeric token (refuse the row by name); the `-range` cap stated once. Golden: the line-diagram oracle fixtures (#2471) where available |
| VR1-c | `inactiveElements` / `activationNow` move from `selectors.ts` to `state/activation.ts` (selectors re-exports them; `loads.ts` cannot import selectors, which imports loads); `loads.ts` calls them; one stage-by-name matcher. Queued behind PR #3155 (selectors.ts) | a pairing proved by fem_hash only (unbound: nothing hidden); a stage named twice; no stages |
| VR1-d | One part-file rule, **case-sensitive** like the fork schema and the Python reader (maintainer ruling on #3163), defined in `src/reader/ladruno.ts` and used by `reader/ladrunoParts.ts` and `main/pairing.ts` (defining it in `ladrunoParts.ts` would form an import cycle) | upper-case `.PART-0.LADRUNO` is not a part anywhere (the `pairing.test.ts` case that accepted it flips), a stem containing `.part-`, a non-numeric index |

R4 (contour feeds) moves to VR3-d, because it is the same code as A4 and PR #3155 has `renderer/contour.ts` open.

Done when: the five rows of the R-table have one implementation each, every damage case has a test that fails on the old copy (the PR body says which), and D7 stills show the load arrows on the R1/R2 fixtures.

### VR2 — Dead code (gate: VR0-b)

| Slice | Class | What |
|---|---|---|
| VR2-a | semantic | Delete `chain/resolve.ts::Resolver`, `resolveChain`, `walk`, and its private `fmt`/`FAMILY_DIR` (keep `formatTable`, `MESH_ONLY_FIELD` and the types, or move them to `state/decls.ts`). The four tests that call `resolveChain` (`decoders`, `failclosed`, `fixture`, `store`) are re-pointed at `state/decls.ts`, not dropped: the reviewer checks that every assertion still has a home |
| VR2-b | mechanical | The 7 zero-reference exports; `combination/userSource.ts` **only if D3 says delete** |
| VR2-c | mechanical | Test-only exports that are leftovers (not deliberate hooks such as `getLineDiagram3DBuildCount`): each one deleted with its test, or kept with a `// test hook` marker the scan honours |

Done when `npm run deadcode` reports 0 unreachable files and 0 zero-reference exports, and the baseline file is lowered in the same PR.

### VR3 — Boundaries (semantic; gate: VR0-c)

| Slice | What | Lock |
|---|---|---|
| VR3-a | `effects.ts::Bridge` becomes `Pick<PreloadApi, …>`; `LoaderReply` is typed per op from `LoaderOps`, removing the casts in `main/loader/client.ts` | `effects.ts` |
| VR3-b | One request-guard table in `main/ipc.ts`, applied by `handle()`; the inline checks in `main/main.ts` handlers go | `main/main.ts` |
| VR3-c | HDF5 reads leave the main thread: `.user.h5`, `/meta/lineage` and the measure-mode read become `LoaderOps`. Writes per D2. The VR0-c allow-list drops to 0 | `main/main.ts` (after VR3-b) |
| VR3-d | Bridge calls only in effects: a generic `ColumnFeed` replaces the three contour feeds (R4), and the user-file feed moves out of `renderer/app.ts`. **Queued behind PR #3155** | `renderer/contour.ts`, `renderer/app.ts` |
| VR3-e | Untangle reader↔state: shared constants (`units`, `SIDE_CHANNEL_DECL_VERBS`, `LINE_STATION_COMPONENTS`, `PARTICLES_UNREAD`) move to a neutral `src/schema/`; section-profile geometry leaves `reader/read.ts` for `src/mesh/`; `selectors.ts` stops re-exporting reader values. Both VR0-c allow-lists drop to 0 | `reader/read.ts`, `state/selectors.ts` |

### VR4 — Splits (mechanical pure moves; gates: VR0-a, plus VR1/VR3 for the hub concerned)

One hub per slice, under `freeze:<file>` announced on the board with an expiry of 3 days. Proof: `verify_move.mjs` identical, typecheck, `npm test`, lint, size ratchet lowered in the same PR. Order (lowest risk and highest payoff first):

1. `state/loads.ts` → `state/loads/{timeSeries-callers,parse,summary,geometry}.ts`, `state/reactions.ts`, `state/supports.ts` (after VR1)
2. `effects.ts` → `effects/{bridge,open,results,lineDiagram,particles,workspace,materialTest,user}.ts`, `Effects` as composer (after VR3-a/d)
3. `state/selectors.ts` → `state/selectors/{inspector,contour,deform,timeline,sources,windows,combination,variants}.ts`, `selectors.ts` kept as the panel barrel; the 13 functions the reducer uses move to `state/derive/` (after #3155 and VR3-e)
4. `reader/ladruno.ts` → `ladrunoSprings`, `ladrunoHinges`, `ladrunoModes`, `ladrunoLineStations`, `ladrunoProvenance` (after VR1-d)
5. `reader/read.ts` → `reader/tables.ts`, `reader/transforms.ts` (the geometry already left in VR3-e)
6. `state/spotlight.ts`, `state/lineDiagram.ts`, `renderer/viewport.ts`, then `main/main.ts` → `main/handlers/*.ts` + `main/watchdog.ts`

Kill rule (PROGRAM.md §8): a split that needs more than 2 fixes within 7 days is reverted.

### VR5 — Consolidation and caching (last)

| Slice | Class | What |
|---|---|---|
| VR5-a | semantic | `reader/h5util.ts`: the `H5T_*` constants, `isGroup`/`has` (with the #2835 listing cache, which `reader/geometry.ts` lacks), `oneValue`, `toFloat64`, `checkStep`, and the NUL/space trim rules **named**, since some differences mirror different Python readers |
| VR5-b | semantic | `main/partialWrite.ts`: `shown`, held codes, partial name + unlink; decide whether `release(file)` before rename applies to both saves |
| VR5-c | semantic, D7 | `ui/dom.ts` (`button`, card, ref link) and `ui/format.ts` (named formatters per intent, not one formatter); stills for every panel whose numbers change |
| VR5-g | semantic | Found by VR1-d: a fourth copy of the part-file rule, `state/reduce/user.ts::SET_SUFFIX`, moves onto VR1-d's rule; two file-name stem comparisons that treat case differently on Windows get one rule |
| VR5-d | mechanical | Small maths into `src/mesh/` (binary search, `signedArea2D`, rect/circle loops, typed-array concat) |
| VR5-e | semantic | `memoSelector(inputs, fn)` generalising `state/loads.ts::LOADS_SUMMARY_INPUTS`; renderer memos move onto instances |
| VR5-f | mechanical | Un-export the in-file-only symbols, one directory per PR, when no lock or freeze is open there; tests for A7's four modules |

## 4. Order and parallelism

```
week 1   VR0-a ─┬─ VR0-b ─┬─ VR0-c          VR1-a → VR1-b → VR1-c   ∥   VR1-d
week 2          │  VR2-a, VR2-b, VR2-c      VR3-a → VR3-b → VR3-c   ∥   VR3-e
week 3          └─ VR4.1 (loads) → VR4.2 (effects)                  VR3-d (after #3155)
week 4+            VR4.3 … VR4.6, one hub at a time                 VR5-a … VR5-f
```

At most two VR orchestrator sessions at once (one on VR0/VR2/VR4, one on VR1/VR3), within the program WIP cap (PROGRAM.md §3).

**In flight to respect:** PR #3155 (colormaps) has `renderer/contour.ts`, `state/contour.ts`, `state/selectors.ts`, `state/reduce.ts` and `state/spotlight.ts` open; VR3-d and the selectors/spotlight splits wait for it. PR #3151 (CLI) touches `package.json` and so does VR0-a: whichever lands second rebases.

## 5. KPIs (measured by VR0 tooling; reported in each handoff)

| KPI | Baseline (a7fe1c8f5) | Target |
|---|---|---|
| Disagreeing duplicates (R-table) | 5 | 0 |
| `src/` files over 2,000 lines | 8 | 0 |
| reader→state / state→reader value edges | 7 / 7 | 0 / 0 |
| `src/main/` files outside `loader/` importing h5wasm | 5 | 0 (or only D2's write paths) |
| Unreachable files / zero-reference exports / leftover test-only exports | 1 / 7 / 31 | 0 / 0 / hooks only |
| Bridge copies of the IPC API | 1 | 0 |
| `src/` TypeScript lines | 82,380 | no net growth |

## 6. Decisions for the maintainer

- **D1. Oracle for R1/R2.** Where the two viewer copies disagree, the Python time-series primitives and OpenSees semantics decide (§2.4). Confirm, or name another oracle.
- **D2. ADR 0137 D2 scope.** Does "main reads a model only through the loader" cover `.user.h5` reads and the combination/workspace **writes**? If yes, VR3-c moves both into the loader and ADR 0137 gets a one-paragraph amendment; if reads only, writes stay in main on the allow-list.
- **D3. `combination/userSource.ts`.** Delete it, or is it the planned path for combining user results (VU4 #2742)?
- **D4. Link name and orchestration.** "VR" under chain V, Opus @ medium, filed as slice issues on #1283 with this plan as the source.
  One deviation to confirm: the skill asks for disjoint Owned files within a link. VR1-a/b/c share `state/loads.ts` and `state/spanLoads.ts`, and VR3-b/c share `main/main.ts`. The plan runs each group **in sequence under one lock** instead of splitting them into more links. The alternative is to file VR1-b, VR1-c and VR3-c as links of their own.
- **D5. Size ratchet.** The program's "files over 2,000 lines" KPI counts Python. Should VR0-c's TypeScript ratchet report into the same KPI row at triage, or stay a viewer-only gate?

### 6.1 Decisions taken (maintainer, 2026-12-03)

- **D1.** The oracle for R1/R2 is the Python time-series primitives and OpenSees semantics.
- **D2.** Reads only. VR3-c moves `.user.h5`, `/meta/lineage` and measure-mode **reads** into the loader. The combination and workspace **writes** stay in main, on VR0-c's allow-list, and ADR 0137 is not amended.
- **D3.** Keep `combination/userSource.ts` for now. VR2-b leaves it alone; the dead-code baseline carries it as the one unreachable file until a user-result combination link uses or deletes it.
- **D4.** Links named VR under chain V (#1283), orchestrator Opus @ medium. Slices that share a file run in sequence under one lock.
- **D5.** The TypeScript size ratchet is a viewer-only gate. It does not feed the program's Python "files over 2,000 lines" KPI.

## 7. How the baselines were measured

- Reachability and edges: `npx depcruise --config .dependency-cruiser.cjs src scripts test --output-type json`, then a walk from the six `scripts/build.mjs` entry points and a count of non-type-only edges between directories.
- Exports: the TypeScript language service's `findReferences` on every exported declaration in `src/`, bucketed by where the references are (same file, other `src/`, `scripts/`, `test/`).
- Divergences: each R-row was read on both sides; R1, R2 and R5 were re-checked by hand on a7fe1c8f5.
