// "Save this bug" (ADR 0145 Amendment 1), main's side: the one file written is an `.apebug.json`, where the person
// says in the save dialog, as a material test's CSV is (ADR 0135 D7, materialTest.ts `saveCsv`).
//
// The page sends its part (the log, the state's facts, its errors) as text and a suggested name, never a path. Main
// adds the open set's files with their size and mtime, the version and the picture: from its own window set and window,
// so a page cannot use this door to ask about a file it names.

import { stat, writeFile } from "node:fs/promises";
import { isAbsolute } from "node:path";
import { BUG_FORMAT, BUG_VERSION, type BugFile, type BugFileRef, type BugPage } from "../state/bugLog.ts";
import type { OpenSet } from "./pairing.ts";

/** The largest report the page may send (the log is capped at `BUG_LOG_CAPS`). */
export const MAX_BUG_BYTES = 64 * 1024 * 1024;
const BUG_NAME = /^[A-Za-z0-9_-]{1,100}\.apebug\.json$/;

export type SaveBugAnswer = { ok: true; path: string } | { ok: false; cancelled?: true; error: string };

export interface SaveBugDeps {
  /** why this run writes nothing, or null in the human's window */
  cannotWrite: string | null;
  set: OpenSet | null;
  app: BugFile["app"];
  /** the window as PNG bytes; a page whose GPU process is gone may never answer, so it is waited for `pictureMs` (5 s) */
  picture(): Promise<Uint8Array>;
  pictureMs?: number;
  /** main's save dialog: the path, or null when it is cancelled */
  choose(suggested: string): Promise<string | null>;
  write?(path: string, text: string): Promise<void>;
}

const say = (e: unknown): string => (e instanceof Error ? e.message : String(e));
const isRecord = (v: unknown): v is Record<string, unknown> => v !== null && typeof v === "object" && !Array.isArray(v);

/** The page's part of the report, or why it is not one. */
function pageOf(text: unknown): BugPage | string {
  if (typeof text !== "string" || text.length === 0) return "there is no bug report to save";
  if (Buffer.byteLength(text, "utf8") > MAX_BUG_BYTES) return `the bug report is larger than ${MAX_BUG_BYTES / (1024 * 1024)} MB`;
  let v: unknown;
  try {
    v = JSON.parse(text);
  } catch (e) {
    return `the bug report is not JSON: ${say(e)}`;
  }
  if (!isRecord(v) || !isRecord(v["log"]) || !isRecord(v["facts"]) || !Array.isArray(v["errors"])) return "the bug report has no log, facts or errors";
  // These three and nothing else: a page never states the files, the version or the picture.
  return { log: v["log"], facts: v["facts"], errors: v["errors"] } as unknown as BugPage;
}

async function fileOf(path: string): Promise<BugFileRef> {
  try {
    const s = await stat(path);
    return { path, size: s.size, mtimeMs: s.mtimeMs };
  } catch {
    return { path, size: null, mtimeMs: null };
  }
}

/** Save a bug report. A malformed request is refused before any dialog opens. */
export async function saveBug(text: unknown, name: unknown, deps: SaveBugDeps): Promise<SaveBugAnswer> {
  if (deps.cannotWrite !== null) return { ok: false, error: deps.cannotWrite };
  const page = pageOf(text);
  if (typeof page === "string") return { ok: false, error: page };
  // The window and the files as they are when the person asked, before the dialog.
  const savedAt = new Date().toISOString();
  let picture: string | null = null, pictureError: string | null = null;
  const ms = deps.pictureMs ?? 5000;
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    const late = new Promise<never>((_, no) => (timer = setTimeout(() => no(new Error(`the window gave no picture in ${ms} ms`)), ms)));
    picture = Buffer.from(await Promise.race([deps.picture(), late])).toString("base64");
  } catch (e) {
    pictureError = say(e);
  } finally {
    clearTimeout(timer);
  }
  const files: BugFile["files"] = {};
  for (const [kind, path] of Object.entries(deps.set ?? {}) as [keyof OpenSet, string | null][]) if (path !== null) files[kind] = await fileOf(path);
  const path = await deps.choose(typeof name === "string" && BUG_NAME.test(name) ? name : "viewer.apebug.json");
  if (path === null) return { ok: false, cancelled: true, error: "cancelled" };
  if (!isAbsolute(path)) return { ok: false, error: `the save dialog returned a path that is not absolute: ${path}` };
  const report: BugFile = { format: BUG_FORMAT, version: BUG_VERSION, savedAt, app: deps.app, files, ...page, picture, pictureError };
  try {
    await (deps.write ?? ((p, t) => writeFile(p, t, "utf8")))(path, JSON.stringify(report));
  } catch (e) {
    return { ok: false, error: say(e) };
  }
  return { ok: true, path };
}
