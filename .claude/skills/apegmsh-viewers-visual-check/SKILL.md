---
name: apegmsh-viewers-visual-check
description: >
  Procedure for VISUALLY verifying a change to apeGmshViewer (the viewport,
  layers, legends, panels, windows, agent stills) before claiming it works
  or opening a viewer PR: reference and candidate stills from the app's
  capture and --render modes, inspecting them for clipping, overlap, stale
  state and contrast, the app-capture goldens and how to refresh them from
  CI's Windows frames, live windows started and stopped by PID, and the
  capture traps of this repo. A green test suite is not a picture. Not for
  end users rendering their own results (that is the apegmsh skill).
---

# Visual check for a viewer change

Read this before you claim a change to apeGmshViewer works, or before you open a
viewer PR. A green suite is not a picture:
- #620's contours stayed undeformed under a green CI (Qt era, the same class of
  bug the app's deform layer must not repeat);
- a dead Add button sat "under 2333 green tests" (bb0f3388);
- a capture can return a stale frame, which is why an app still waits for the
  page to settle (#2696; `apeGmshViewer/test/spec/render.e2e.ts`, INV-4).

Look at the pixels. For checking the code itself, see
`.claude/skills/apegmsh-viewers-change/`.

## 0. Environment

- Windows. The app cannot draw WebGL2 under xvfb (#2649, #2656), so there is no
  Linux or macOS still, locally or in CI (ADR 0144 D2).
- Node 22.18 or newer; in `apeGmshViewer/`, `npm ci` then `node scripts/build.mjs`.
- **Run this checkout's app, never the installed one.** The per-user install is
  whatever build was installed last. Point `$APEGMSH_VIEWER` at a build of your
  worktree (`npx electron-builder --win --dir --publish never` writes
  `out/installer/win-unpacked/apeGmshViewer.exe`), or use `npm start` /
  `npm run capture` from the checkout. The app-capture conftest refuses the
  install for this reason: a stale one was picked up and hung.
- Python probes import the editable install (the main checkout): set
  `PYTHONPATH=<worktree>/src` for the candidate and a clean `origin/main`
  worktree's `src` for the reference (AGENTS.md, "Build and test").
- One fixture for both: `Results.demo(path="<dir>")` writes `demo_model.h5` and
  `demo_results.ladruno`; `apeGmshViewer/fixtures/` holds a small committed
  `model.h5` with beams; `tests/app_capture/conftest.py` builds the X2 plate.

## 1. Stills: the primary oracle

Two doors draw a still with no visible window:

- **`npm run capture -- <model.h5> <out.png> [--pick=<type>]`** writes the
  feature series the README lists under "Commands" (selection, groups, role,
  model-definition windows, results stages, contours, deformed shapes, section
  planes, caps, cracks, hinges). Use it for the human's view: panels and chrome
  included.
- **`--render <spec.json> --out <dir>`**, from Python through
  `apeGmsh.agent_view.render_stills(spec, out)`, draws the shots of an
  `apegmsh-view/1` spec and writes `manifest.json`. Use it for a picture you
  want pinned by values: the manifest carries the range, the extrema and the
  deform scale.

Then:

- **Compare.** Open the reference and candidate PNGs (Read tool) side by side.
  To compare in code, block-average and compare per channel as
  `tests/app_capture/test_app_golden_stills.py` does (its `tolerance.json`).
  Diff in **RGB**, never RGBA: PIL's `getbbox` on an RGBA difference sees only
  the alpha channel and calls two differently coloured stills identical.
- **Skip is not pass.** Off the lane, a missing app skips the app-capture tests
  and a pixel miss skips with the measured difference. Read the `-rs` output;
  `APEGMSH_APP_CAPTURE_REQUIRED=1` turns every skip into a failure.
- **Quote the manifest, not the pixels**, when you state a value (ADR 0128 D3).

## 2. Inspect

- **Clipping and overlap.** The legend against the viewport edge and the cube;
  cards in the left rail at the narrowest window; banner rows that wrap.
- **Stale state.** A layer at the reference configuration while the mesh
  deforms; a hidden group that comes back; a legend with nothing coloured
  behind it; a result drawn on a model it does not pair with.
- **Empty frame.** Assert the image is not flat (`std() > 0`), and check the
  mesh did not vanish when a layer was hidden.
- **Refusals.** A file the app cannot read shows a banner row naming it and the
  reason, never a blank viewport.
- **Contrast.** Colours come from `src/theme/tokens.ts`; check the chips and
  labels you added against the viewport background (`test/tokens.test.ts`
  reports the ratios for the palette).
- **Invariant review.** Hand the stills to the `viewer-ui-designer` agent
  (`.claude/agents/`). It reviews stills; it cannot capture them.

## 3. A live window, and what only a live window shows

- `npm start -- <model.h5>` opens the app on a file from the checkout. Drag,
  pick, scrub and orbit by hand, then capture the window with a screenshot tool.
- `npm run profile -- <model.h5> --scenarios=...` drives a real window over the
  DevTools protocol through named scenarios and fails a scenario that changed
  nothing; the README's "Commands" row names them. Use it for interaction and
  speed claims.
- The harness modules in `apeGmshViewer/src/renderer/harness/` are what the
  capture and e2e scripts drive the page with; reuse them rather than writing a
  second driver.

## 4. The app-capture goldens

- `tests/app_capture/goldens/` holds the downsampled frames of CI's
  `windows-latest` renderer, not a developer's GPU. A local GPU draws the plate
  within a few levels, which is why a local miss skips.
- **Refresh them only from CI.** The `app-capture` job uploads every frame it
  drew as the `app-capture-frames` artifact. Download it
  (`gh run download <run id> -n app-capture-frames`), copy the frames whose
  picture you meant to change into `goldens/`, and commit them with
  `git add -f` (the repository ignores `*.png`). Say in the PR which run they
  came from.
- **Never widen `tolerance.json` to absorb a miss.** First check that the miss
  is the same picture; `test_goldens_tell_the_views_apart` proves the tolerance
  rejects one view drawn as another, and it must stay green.
- A new still verb or view gets a golden and a manifest check in the same PR,
  so the lane pins it from its first day.

## 5. A process you launched: stop it by PID

```python
p = subprocess.Popen([os.environ["APEGMSH_VIEWER"], "model.h5"])
...                                   # look, capture
p.terminate(); p.wait(timeout=15)     # else: taskkill /PID <pid> /T /F, then confirm it is gone
```

- Stop only the processes you started, by their PID. Never a pattern or window
  title filter: a reviewer's filter `taskkill` once closed every windowed
  process on the machine.
- `agent_view.render_stills` kills its own process tree on timeout; do not wrap
  it in a second killer.
- Every e2e script and capture writes under its own temp or `--out` folder;
  delete what you made (VR5-t4, #3343).

## 6. Report

- Attach the reference and candidate stills to the PR. Don't commit them,
  except new goldens (section 4) and the maintainer's approval stills under
  `apeGmshViewer/screenshots/`, where the owner approves every screen (ADR 0112
  D7).
- Say what you inspected and what you didn't. "Not verified" is acceptable;
  "looks fine" with no still is not.
