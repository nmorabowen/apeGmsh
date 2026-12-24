### apeGmshViewer: `npm run measure -- <model.h5> --uncapped --planes-sweep` (ADR 0143 S0)

The measure harness gains a plane-count sweep: an orbit of the loaded model at 0, 6, 12, 24, 32, 48, 64 and 96 keep-all clipping planes, one row per count (first-frame, median and p90 frame ms, with a 1-pixel `readPixels` as the GPU sync), plus the GPU string and `MAX_FRAGMENT_UNIFORM_VECTORS`. It is the evidence behind raising `MAX_ACTIVE_PLANES`, made re-runnable on the ledger machine. The cap itself and the app's behaviour are unchanged.
