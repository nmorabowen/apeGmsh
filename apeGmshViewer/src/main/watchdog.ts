// VA2h (#2665): no mode but view can hang. Electron answers an uncaught error
// in main with a modal dialog, and a crashed or hung renderer leaves the
// hidden window's process alive, so a caller waiting on the exit code would
// wait forever. Every other mode ends in the watchdog's `end`: the reason on
// stderr, exit 1. A render also leaves its `--out` true to INV-6
// (`abandonRender`), and a capture writes the reason to `<out>.error.txt`.
//
// Electron's `unresponsive` needs input the renderer leaves unanswered, which
// a hidden window never gets, so main also asks each window's page a trivial
// question every second; no answer for `--hang-ms` (default 60 s) ends the run.
// A page that is merely slow still answers between its tasks.
//
// Moved out of ./main.ts as a factory (VR4-h, #3253): main.ts builds one
// watchdog from its module state and passes it the exit; this module imports
// no reader and no h5wasm (.dependency-cruiser.cjs `main-reads-in-loader`).

import type { App } from "electron";
import { writeFileSync } from "node:fs";

/** Main's error text: a stack when there is one. */
export const errText = (err: unknown) => (err instanceof Error ? (err.stack ?? err.message) : String(err));

/** How often main asks each page its question. */
const TICK_MS = 1000;

/** What the watchdog needs of a window: whether it is gone, and a way to ask its page a question. */
export interface WatchedWindow {
  isDestroyed(): boolean;
  webContents: { executeJavaScript(code: string): Promise<unknown> };
}

export interface WatchdogHost {
  /** The run's mode (./args.ts `mode`), named in every failure line. */
  mode: string;
  /** The run's `--out`, if any; a capture writes `<out>.error.txt`. */
  out: string | undefined;
  /** How long a page may leave main's question unanswered (`--hang-ms`). */
  hangMs: number;
  /** Where the run stopped (./modes/render.ts); it may throw before the job is known. */
  whereStopped: () => string;
  /** Leave a render's `--out` true to INV-6 (./modes/render.ts). */
  abandonRender: (reason: string) => void;
  /** Where a failure line goes (main.ts: stderr). */
  writeErr: (line: string) => void;
  /** Destroy the windows and exit 1; called once, out of the failing callback. */
  exit: () => void;
}

export interface Watchdog {
  /** The run ends: the reason on stderr, where it stopped, a render's `--out` left true to INV-6, exit 1. Only the first call counts. */
  end(reason: string): void;
  /** Ask the window's page a trivial question every second until the window is gone or the run ends. */
  watch(w: WatchedWindow): void;
  /** Whether the run is ending. */
  isEnding(): boolean;
  /** Mark the run as ending, so a late event changes nothing (./modes/render.ts). */
  markEnding(): void;
}

export function createWatchdog(host: WatchdogHost): Watchdog {
  const { mode, out, hangMs, whereStopped, abandonRender, writeErr, exit } = host;
  /** Set once the run is ending, so a late event (a renderer killed by the exit itself) changes nothing. */
  let ending = false;

  function end(reason: string): void {
    if (ending) return;
    ending = true;
    let where = "";
    try {
      where = whereStopped();
    } catch {
      // Before the job is known: nothing was drawn.
    }
    const full = where ? `${reason}; ${where}` : reason;
    const line = `apeGmshViewer: ${mode} failed: ${full}\n`;
    writeErr(line);
    try {
      if (mode === "render") abandonRender(full);
      if (mode === "capture" && out) writeFileSync(`${out}.error.txt`, line);
    } catch (err) {
      writeErr(`apeGmshViewer: ${mode}: the failure could not be recorded in --out: ${errText(err)}\n`);
    }
    // Out of the failing callback, and the windows gone first: one run that exited from inside it ended in an access violation, not 1.
    setImmediate(exit);
  }

  /**
   * Ask the page a trivial question every second; a page that leaves one
   * question unanswered for hangMs is hung. The wait is timed from when the
   * question was sent, and a tick that itself fires late (main was busy, so the
   * answer may sit unread in main's queue) gives no verdict: it restarts the
   * wait, so main's own stall is never blamed on the renderer (#2708 review).
   */
  function watch(w: WatchedWindow): void {
    let asking = false;
    let sentAt = 0;
    let lastTick = Date.now();
    const timer = setInterval(() => {
      const now = Date.now();
      const late = now - lastTick > 2 * TICK_MS;
      lastTick = now;
      if (w.isDestroyed() || ending) {
        clearInterval(timer);
        return;
      }
      if (late) {
        if (asking) sentAt = now;
        return;
      }
      if (asking) {
        if (now - sentAt > hangMs) {
          clearInterval(timer);
          end(`the renderer stopped responding: its page left main's question unanswered for ${hangMs} ms (--hang-ms)`);
        }
        return;
      }
      asking = true;
      sentAt = now;
      w.webContents.executeJavaScript("0").then(
        () => {
          asking = false;
        },
        () => {
          asking = false;
        },
      );
    }, TICK_MS);
  }

  return {
    end,
    watch,
    isEnding: () => ending,
    markEnding: () => {
      ending = true;
    },
  };
}

/** A headless run's hooks: every failure main can see ends the run through the watchdog, and every window is watched. */
export function armWatchdog(watchdog: Watchdog, app: App): void {
  // A listener of its own also stops Electron's default handler, which is the modal.
  process.on("uncaughtException", (err) => watchdog.end(`an uncaught error in the main process: ${errText(err)}`));
  process.on("unhandledRejection", (err) => watchdog.end(`an unhandled rejection in the main process: ${errText(err)}`));
  app.on("render-process-gone", (_e, _contents, details) => watchdog.end(`the renderer process is gone (${details.reason}, exit code ${details.exitCode})`));
  app.on("browser-window-created", (_e, w) => {
    w.on("unresponsive", () => watchdog.end("the renderer stopped responding (Electron's unresponsive)"));
    watchdog.watch(w);
  });
}
