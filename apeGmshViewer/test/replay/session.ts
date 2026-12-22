// A session for the replay's tests: gestures made on a fixture in the window's wiring (effects/bugReport.ts records them),
// saved through main's door (main/saveBug.ts) with the dialog stood in for.

import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after } from "node:test";
import { fileURLToPath } from "node:url";
import { followBugSaves, recordBugs } from "../../src/effects/bugReport.ts";
import { saveBug } from "../../src/main/saveBug.ts";
import { asApp } from "../../src/state/store.ts";
import type { Event, State } from "../../src/state/types.ts";
import { tick, until } from "../contour/harness.ts";
import { drawnBy, settle, viewportOver } from "../contract/headless.ts";
import { appOver } from "./replay.ts";

export const fixture = (n: string) => fileURLToPath(new URL(`../../fixtures/${n}`, import.meta.url));
/** Where the sessions are saved; gone after the test file. */
export const dir = mkdtempSync(join(tmpdir(), "apebug-"));
after(() => rmSync(dir, { recursive: true, force: true }));

/** The files a session has open. */
export interface FileSet {
  model: string | null;
  results: string | null;
  particles?: string;
}
/** A gesture, or several made in one tick, or something done beside the window (a file written again); settled after each. */
export type Doing = Event | readonly Event[] | ((h: ReturnType<typeof appOver>) => void | Promise<void>);

/** `doing` on `files` (gestures, or a walk that looks at the state before each): what was drawn at the end, and the file saved. */
export async function session(name: string, files: FileSet, doing: readonly Doing[] | ((state: () => State) => Iterable<Doing>)) {
  const h = appOver(files.particles, false);
  const report = recordBugs(h.store, new EventTarget());
  const v = viewportOver(h);
  const out = join(dir, `${name}.apebug.json`);
  const shown = { geometry: null, particles: null, ...files };
  const off = followBugSaves(
    asApp(h.store),
    (text, suggested) =>
      saveBug(text, suggested, {
        cannotWrite: null,
        set: { user: null, workspace: null, ...shown, model: h.store.get().artifacts.model?.path ?? null, results: h.store.get().artifacts.results?.path ?? null },
        app: { version: "0.0.0", commit: null },
        picture: async () => new Uint8Array([1, 2, 3]),
        choose: async () => out,
      }),
    report,
  );
  const quiet = async (what: string) => {
    await settle(h, v.viewport, what, () => v.frames.flush());
    await tick();
    v.frames.flush();
  };
  try {
    h.effects.openSet(shown);
    await quiet("the files");
    await until(() => (files.results === null || h.store.get().results !== null) && (files.model === null || h.store.get().mesh !== null), "the files");
    for (const d of typeof doing === "function" ? doing(() => h.store.get()) : doing) {
      if (typeof d === "function") await d(h);
      else for (const e of Array.isArray(d) ? d : [d]) h.store.dispatch(e as Event);
      await quiet("a gesture");
    }
    const scene = drawnBy(v.viewport), state = h.store.get();
    h.store.dispatch({ type: "saveBug" });
    await until(() => h.store.get().bug?.status !== "saving", "the save");
    assert.deepEqual(h.store.get().bug, { status: "saved", note: out });
    return { file: out, scene, state };
  } finally {
    off();
    v.dispose();
    h.effects.dispose();
    h.host.close();
  }
}
