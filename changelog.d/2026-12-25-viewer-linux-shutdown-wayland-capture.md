### FIXED — apeGmshViewer: clean POSIX signal shutdown and Linux Wayland hidden-window capture

On Linux, stopping `apeGmshViewer` via `timeout` or `pkill -f` sent `SIGTERM` to Electron's zygote and GPU child
processes alongside the browser process, causing Chromium's GPU recovery loop to abort with `SIGTRAP` (`GPU process
isn't usable. Goodbye.`). Separately, hidden capture and render windows (`show: false`) under Ozone/Wayland stalled
indefinitely on the second `capturePage()` call in `settledCapture()` without triggering the renderer watchdog, and
had their height clamped to the display workarea.

- `scripts/launch.mjs` now isolates Electron in its own POSIX process group and forwards `SIGTERM`, `SIGINT`, and
  `SIGHUP` to Electron's main browser PID alone, so both `kill $P` on `apegmsh-viewer` and `timeout` shut Electron
  down cleanly without orphans or `SIGTRAP` core dumps. Windows behavior is unchanged.
- `src/main/main.ts` enables `webPreferences.offscreen` and applies `setContentSize(width, height)` for hidden
  `capture` and agent (`render`/`describe`) windows on Linux, unblocking native Wayland stills at their exact
  requested size with hardware WebGL2.
- `src/main/modes/render.ts` bounds each `capturePage()` call in `settledCapture()` by `--hang-ms` (default 60 s) so
  a compositor-side stall fails loudly instead of hanging past the renderer watchdog.
