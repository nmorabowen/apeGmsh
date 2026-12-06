### CHANGED — apeGmshViewer: the headless watchdog leaves main.ts for main/watchdog.ts (VR4-h, #3253)

The run's end on failure and the one-second page question that catches a hung
renderer move out of `src/main/main.ts` into `src/main/watchdog.ts`, as a
factory `main.ts` builds once (`createWatchdog`) and arms for every mode but
view (`armWatchdog`). The messages, the once-only end, the late-tick tolerance
and the `--hang-ms` default (60000) are unchanged; `test/main/watchdog.test.ts`
now holds them on fake timers and a fake window.
