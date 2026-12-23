# Plan: implementing ADR 0145 (the apeGmshViewer render contract)

Date: 2026-12-16. Orchestrated from one Claude Code session; each slice is one agent in its own git worktree, opening
one PR against `main`. The decisions and slice contents are in
[ADR 0145](../architecture/decisions/0145-apegmshviewer-render-contract.md); this file says who builds what, in which
order, and how each PR is checked before it lands.

## Prerequisites

1. Land #3400 (overlay deformation, ghost redraw, `test/contract/layers.test.ts`): S0 builds on that test.
2. Land #3401 (this ADR and plan).

## Models and effort

| Model | Used for | Why |
|---|---|---|
| Opus, high | slices that set an interface or change the viewport's core (S1, S2, S6, S7a, S8a, S8c, S9a) | the decisions every later slice copies; a wrong seam costs every slice after it |
| Sonnet, high | well-specified slices with a known pattern and a named oracle (S0, S3–S5, S8b, S10) | the ADR and the previous slice give the pattern; the oracle proves the result |
| Sonnet, medium | mechanical follow-ups (S7b, S9 effect ports, S11, S12) | delete-and-replace under an oracle that already exists |
| Haiku, low | the ratchet audit after every landing | counts only: no judgment |
| Opus, high (fresh context) | the review of every semantic slice | an independent read; Fable is not used (2026-10-30 ruling) |

## Lanes and waves

Slices that touch `viewport.ts` run one at a time (lane A). The other lanes own other files and run beside it.

| Wave | Lane A (viewport core) | Lane B (tests, store) | Lane C (effects) | Lane D (independent oracles) |
|---|---|---|---|---|
| 1 | **S1** headless `ViewportHost` seam + O1–O3 (Opus high) | **S0** move table, hinge key red → fixed, `Store.dispatch` isolation, CapLayer exemption (Sonnet high) | **S9a** `job.ts` + the element join as the first job (Opus high) | — |
| 2 | **S2** `SceneInputs`, kernels, allow-list, module memos removed (Opus high) | — | **S9b…** one PR per effect: step read, displacement, scans, hinge history, particles, AEM (Sonnet medium) | — |
| 3 | **S3** Principal, Cracks, Gauss → **S4** line diagram → **S5** caps (Sonnet high, in order) | — | S9 continues; then main process and loader client (Sonnet medium) | **S10** O5 metamorphic rules + O6 Python goldens (Sonnet high) |
| 4 | **S6** registry, `LayerSpec`, reads probe O4, fan-outs deleted (Opus high) | — | — | — |
| 5 | **S7a** digest scheduler + perf gate (Opus high) → **S7b** guards deleted (Sonnet medium) | — | — | — |
| 6 | **S8a** ghost and markers (Opus high) → **S8b** nodes and Gauss (Sonnet high) → **S8c** surfaces, lines, edges, slab, frames (Opus high) | — | — | — |
| 7 | — | **S12** guide section (Sonnet medium) | — | **S11** O8 on `app-capture`, after ADR 0144 merges (Sonnet medium) |

S1 needs S0's move table to run its oracles; it builds the seam in parallel and rebases its oracle on S0 once S0 lands.
S10 compares `SceneInputs` and starts after S2. Wave 1 runs three agents at once; waves 2–3 run two or three.

## The brief every builder gets

- the slice row from ADR 0145 and this plan, its owned files, and the ADR's decision text it implements;
- the rule: **land the oracle red on the commit that had the bug, then green**, and show both runs in the PR body;
- the gates to pass before opening the PR: `npm run typecheck`, `npm run lint`, `npm test` in `apeGmshViewer/`, the
  size and dead-code ratchets (never raised), and one `changelog.d/<slug>.md` fragment;
- work in its own worktree, `--base main`, never merge.

## How each PR is checked before it lands

1. **Review:** a fresh Opus reviewer (high) reads the diff against the ADR text: declared reads complete, no module
   state, no new `requestRender` guard, the mutation proof real. At most five findings; the builder fixes them.
2. **The orchestrator verifies firsthand:** runs the slice's oracle and the full `npm test`, re-runs the mutation
   (reverts the fix, sees red), and for viewer-visible slices opens the dev app on the Rumipamba `nl_px_fib` model and
   on a fixture.
3. **Ratchet audit** (Haiku low): `requestRender(` call sites, module-level `let` in `src/renderer` and `src/state`, the
   allow-list sizes, the exempt and `skip` lists, `viewport.ts` lines. Each number must be at or below the last
   landing's.
4. **Land** with `land_pr.py` from `main`'s copy, then re-run the other open slices' tests on the new `main` (two green
   PRs can merge red when they share a literal).

## Stop rules

- An oracle that cannot be made to fail on its bug's commit is not landed: the slice is redesigned.
- S7a lands only if a ghost-on frame on `stress_box`, GPU time included, and the digest walk at 130k cells stay within
  the ADR's budget (walk under 1 ms).
- Two failed review rounds on one slice: the slice goes back to the maintainer with the reviewer's findings.
- A slice that needs a ratchet raised stops and asks for the maintainer label.

## Cost and pace

About 20 PRs (14 slices, S9 split per effect). Wave 1 is the slowest to design; after S2 the pattern is set and most
slices are Sonnet. Feature work continues throughout: no slice freezes the renderer, and a feature PR that adds a layer
after S6 does it as a `LayerSpec`.
