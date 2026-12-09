### TESTS — apeGmshViewer: the watchdog's wiring in main.ts is pinned by tests (VR5-u4, #3350)

`test/main/watchdog.test.ts` now fails if main.ts arms the watchdog only in measure mode, ignores `--hang-ms`, or hands the render handlers a `markEnding` that does not mark the watchdog's run as ending. The "gone window" test's last assertion watches a page that answers, so it can fail. Tests only; no behaviour change.
