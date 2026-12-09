// The combination door (ADR 0130 A4, A7.3; HG9 on #2693): `combinations:save`,
// the app's one write into the set's `<stem>.user.h5`.
//
// As the workspace door (./workspace.ts), the page never names a path: the door
// writes the window's set's own user file (`target()`, main.ts `pairedUser`).
// It takes one edit with closed keys (`{op: "add", row, expect}` or
// `{op: "revert", expect}`), so a `path`, or any key the op does not name, is
// refused before anything is read. Only the human's window writes: every agent
// mode reads, none saves (ADR 0128 INV-1).
//
// A save is ADR 0130 A4: copy the file to this writer's own partial, open the
// partial in `a` mode, add `g<N+1>` (or, for a revert, point `@current` back),
// set `@current` and `/meta@revision`, reopen and verify, refuse if the
// on-disk revision moved, and replace the original. The append-mode probe
// (#2693, comment 6770969917) proved `a` on the live file corrupts it when the
// writer is killed, so the owner's five build rules hold here (HG9, comment
// 6776817023):
//   1. Never open the live `.user.h5` for writing. It is copied (read-only), and
//      only the partial is opened for writing (reader/h5open.ts `appendH5`
//      refuses any other name).
//   2. The app closes its own `.user.h5` handles before the replace and reads
//      the file again after it (`release`; reader/h5open.ts `closeHandlesOn`).
//   3. A holder outside the app blocks the replace: a typed refusal, `held`,
//      naming the file. No retry, no rename-aside.
//   4. This writer's dead `<stem>.user.h5.<host>-<pid>-<random>.partial` files
//      are swept on open (`user:read`, main.ts) and on save; a live pid's, or
//      another host's, is left alone (./partialWrite.ts `sweepDeadPartials`).
//   5. Free disk space of at least the file's size is checked before the copy.
// A save is bound to the read it was made on: `expect` is that read's token
// (`combinationToken`, over the path main resolved and `/meta@revision`).
// The descriptor written is checked by the readers' rules first (`resolve`, as
// Python's writer `_check_combinations`): a refused row never reaches disk.
// Every refusal replaces nothing: the old file is whole and this writer's
// partial is gone.
//
// No Electron import (main.ts passes `ipcMain` in), so the tests run in Node.

import { randomBytes } from "node:crypto";
import { closeSync, constants as fsConstants, fsyncSync, openSync, readdirSync, readSync, renameSync, statfsSync, statSync, unlinkSync, writeSync } from "node:fs";
import { basename, dirname, join, resolve } from "node:path";
import * as h5wasm from "h5wasm/node";
import { combinationHeldRefusal } from "../combination/author.ts";
import { appendH5, closeHandlesOn } from "../reader/h5open.ts";
import { modelCombinationRows, readForWrite, readRevision, readUserSet, UserWriteRefused, type UserH5, type UserWriteBase } from "../reader/userFile.ts";
import { resolve as resolveRows, type Combination } from "../reader/userRules.ts";
import type { CombinationEdit, CombinationSaveIn, UserCombinationIn, UserReadIn } from "../state/types/user.ts";
import { hostToken, inspectAt, isHeld, PartialWrite, pidAlive, sweepDeadPartials } from "./partialWrite.ts";
import { tokenOf } from "./workspace.ts";

export { combinationHeldRefusal };

/** The disk as a save sees it; the tests pass one that fails where they choose. */
export interface CombinationDisk {
  isFile(path: string): boolean;
  /** open `path` for reading and close it at once; throws as the OS refuses (a holder that shares nothing: EBUSY / EPERM) */
  probe(path: string): void;
  size(path: string): number;
  /** free bytes this process may write in `dir` */
  free(dir: string): number;
  /** copy `from` to `to`, creating `to` exclusively; `chunk` runs after each block written (a test kills the writer there) */
  copy(from: string, to: string, chunk: () => void): void;
  /** replace `to` with `from` in one rename */
  rename(from: string, to: string): void;
  unlink(path: string): void;
  fsync(path: string): void;
  list(dir: string): string[];
}

/** One copy block: a multi-GB file is copied in steps, so a kill lands inside the copy (the crash test). */
export const COPY_BLOCK = 8 * 1024 * 1024;

export const nodeCombinationDisk: CombinationDisk = {
  isFile: (path) => {
    try {
      return statSync(path).isFile();
    } catch {
      return false;
    }
  },
  probe: (path) => closeSync(openSync(path, "r")),
  size: (path) => statSync(path).size,
  free: (dir) => {
    const s = statfsSync(dir);
    return Number(s.bavail) * Number(s.bsize);
  },
  copy: (from, to, chunk) => {
    // The live file is only ever read (rule 1); the copy is this writer's own, created exclusively.
    const src = openSync(from, "r");
    let dst: number | null = null;
    try {
      dst = openSync(to, fsConstants.O_WRONLY | fsConstants.O_CREAT | fsConstants.O_EXCL);
      const buf = Buffer.allocUnsafe(COPY_BLOCK);
      for (;;) {
        const n = readSync(src, buf, 0, COPY_BLOCK, null);
        if (n === 0) break;
        let off = 0;
        while (off < n) off += writeSync(dst, buf, off, n - off);
        chunk();
      }
    } finally {
      if (dst !== null) closeSync(dst);
      closeSync(src);
    }
  },
  rename: (from, to) => renameSync(from, to),
  unlink: (path) => unlinkSync(path),
  // Windows refuses fsync on a read-only handle.
  fsync: (path) => {
    const fd = openSync(path, "r+");
    try {
      fsyncSync(fd);
    } finally {
      closeSync(fd);
    }
  },
  list: (dir) => readdirSync(dir),
};

/** What h5wasm gives the append (`h5wasm/node`, after `await h5wasm.ready`). */
interface H5WriteNode {
  path: string;
  attrs: Record<string, unknown>;
  keys(): string[];
  get(name: string): unknown;
  create_group(name: string): unknown;
  create_dataset(args: { name: string; data: unknown; shape: number[]; dtype: string }): unknown;
  create_attribute(name: string, data: unknown, shape: number[] | null, dtype: string): unknown;
  delete_attribute(name: string): number;
}
interface H5WriteFile extends H5WriteNode {
  file_id: bigint | number;
  flush(): unknown;
  close(): unknown;
}
/** What this module needs of h5wasm: the readers' interface, and an appending File. */
export type CombinationH5 = UserH5 & { File: new (filename: string, mode: "r" | "a") => never };

export interface CombinationDeps {
  h5: CombinationH5;
  ready: Promise<unknown>;
  disk: CombinationDisk;
  /** this machine's name as a partial carries it (./partialWrite.ts `hostToken`) */
  host: string;
  pid: number;
  alive(pid: number): boolean;
  /** 8 hex digits for a partial's name */
  token(): string;
  /** `/meta@writer`, e.g. "apeGmshViewer 0.0.1" */
  writer: string;
  /**
   * close this app's own handles on `file` before the replace (rule 2), main's and the loader
   * process's (VR3-c: the `.user.h5` is read there); the count it closed. A rejection refuses the
   * save: nothing is replaced while a handle may still hold the file.
   */
  release(file: string): number | Promise<number>;
  /** a directory listing for A6's staleness read after the save */
  listDir(dir: string): readonly string[];
  /**
   * The last save this window made (one per app session, never on disk): the
   * token it answered with, the generation it put in force, and the generation
   * that was `@current` when it was read. A revert undoes that save and nothing
   * else, once (A7.3); a revert, or a fresh session, leaves nothing to revert.
   */
  session: { last: { token: string; generation: number; target: number | null } | null };
  /** a test's hook between the steps of a save (`copying`, `copied`, `appending`, `appended`, `verified`, `before-replace`); never set in the app */
  step?(name: string): void;
}

/**
 * The deps of the app's combination door: h5wasm bound here, the writer's own module (VR3-c:
 * main.ts imports no h5wasm). `elsewhere` closes the loader process's handles on the file
 * (main.ts: `Loader.release`); this process's own are closed here.
 */
export function nodeCombinationDeps(writer: string, listDir: (dir: string) => readonly string[], elsewhere: (file: string) => Promise<number>): CombinationDeps {
  return {
    h5: h5wasm as unknown as CombinationH5,
    ready: h5wasm.ready,
    disk: nodeCombinationDisk,
    host: hostToken(),
    pid: process.pid,
    alive: pidAlive,
    token: () => randomBytes(4).toString("hex"),
    writer,
    release: async (file) => closeHandlesOn(file) + (await elsewhere(file)),
    listDir,
    session: { last: null },
  };
}

/** The set's user file, as main resolves it, and the model and results its rows and staleness are judged with; or why there is none. */
export type CombinationTarget = { user: string; model: string | null; results: string | null } | { reason: string };

/** The token a `user:read` hands the page and a save expects back: the path main resolved and the file's `/meta@revision`. */
export function combinationToken(file: string, revision: number): string {
  return tokenOf(file, `revision ${revision}`);
}

const shown = inspectAt(4);

const ROW_KEYS = ["damping", "envelope", "fraction", "name", "rule", "terms"];
const TERM_KEYS = ["factor", "kind", "mode", "source", "step"];
const EDIT_KEYS: Record<CombinationEdit["op"], readonly string[]> = { add: ["expect", "op", "row"], revert: ["expect", "op", "target"] };
const closed = (o: unknown, want: readonly string[]): o is Record<string, unknown> => {
  if (typeof o !== "object" || o === null || Array.isArray(o)) return false;
  const keys = Object.keys(o).sort();
  return keys.length === want.length && keys.every((k, i) => k === want[i]);
};
const numOrNull = (x: unknown) => x === null || typeof x === "number";

/** The edit the page sent, or why it is refused. Closed keys at every level: a `path` (or any key the op does not name) refuses. */
export function parseCombinationEdit(raw: unknown): CombinationEdit | string {
  const form = "combinations:save takes one edit, { op: add, row, expect } or { op: revert, target, expect }, and never a path or a file";
  const op = (raw as { op?: unknown } | null)?.op;
  if (typeof op !== "string" || !Object.hasOwn(EDIT_KEYS, op)) return `${form}; refused ${shown(raw)}`;
  if (!closed(raw, EDIT_KEYS[op as CombinationEdit["op"]])) return `${form}; ${op} takes { ${EDIT_KEYS[op as CombinationEdit["op"]].join(", ")} }; refused ${shown(raw)}`;
  if (typeof raw["expect"] !== "string") return `${form}; expect is the token of the read the edit was made on; refused ${shown(raw)}`;
  if (op === "revert") {
    const target = raw["target"];
    if (typeof target !== "number" || !Number.isInteger(target) || target < 0) return `${form}; a revert's target is the generation it goes back to, g<N> with N >= 0; refused ${shown(raw)}`;
    return { op: "revert", target, expect: raw["expect"] };
  }
  const row = raw["row"];
  if (!closed(row, ROW_KEYS)) return `${form}; a row is { ${ROW_KEYS.join(", ")} }; refused ${shown(raw)}`;
  const terms = row["terms"];
  const typed =
    typeof row["name"] === "string" &&
    typeof row["rule"] === "string" &&
    typeof row["envelope"] === "string" &&
    numOrNull(row["fraction"]) &&
    numOrNull(row["damping"]) &&
    Array.isArray(terms) &&
    terms.every((t) => closed(t, TERM_KEYS) && typeof t["kind"] === "string" && typeof t["source"] === "string" && [t["step"], t["mode"], t["factor"]].every((v) => typeof v === "number"));
  if (!typed) return `${form}; a row holds a name, a rule, an envelope, a fraction and a damping (a number or null), and terms of { ${TERM_KEYS.join(", ")} }; refused ${shown(raw)}`;
  const r = row as unknown as UserCombinationIn;
  return {
    op: "add",
    expect: raw["expect"],
    row: { name: r.name, rule: r.rule, envelope: r.envelope, fraction: r.fraction, damping: r.damping, terms: r.terms.map((t) => ({ kind: t.kind, source: t.source, step: t.step, mode: t.mode, factor: t.factor })) },
  };
}

/** A refusal of this save, with the schema's word. */
class SaveRefused extends Error {
  readonly reason: string;
  readonly detail: string;
  constructor(reason: string, detail: string) {
    super(`${reason}: ${detail}`);
    this.reason = reason;
    this.detail = detail;
  }
}

/** What a save writes: the rows of the new generation (an add), or the generation `@current` goes back to (a revert). */
type Plan = { op: "add"; generation: number; rows: Combination[]; name: string } | { op: "revert"; generation: number; rows: Combination[] };

/**
 * The plan of `edit` on `base`, or a refusal: a row the readers refuse never reaches disk. A revert
 * undoes the save this session made last (`last`), once, and only while the file is as that save left it.
 */
function planOf(edit: CombinationEdit, base: UserWriteBase, modelRows: Combination[], file: string, last: CombinationDeps["session"]["last"]): Plan {
  if (edit.op === "revert") {
    if (last === null) {
      throw new SaveRefused("nothing-to-revert", `${file}: a revert undoes the save made last in this window, once (ADR 0130 A7.3), and there is none to undo (none was made in this session, or it was reverted already)`);
    }
    if (combinationToken(file, base.revision) !== last.token || base.current !== last.generation || edit.expect !== last.token) {
      throw new SaveRefused("stale", `${file} changed since the save this window made (its revision or @current moved), so that save is not undone: it is read again. Nothing was replaced.`);
    }
    if (last.target === null || edit.target !== last.target) {
      throw new SaveRefused("nothing-to-revert", `${file}: the save this window made ${last.target === null ? "created /combinations, so there is no generation before it" : `was made on g${last.target}, not g${edit.target}`}`);
    }
    if (base.also === null) throw new SaveRefused("nothing-to-revert", `${file}: /combinations no longer holds g${edit.target}`);
    return { op: "revert", generation: base.also.generation, rows: base.also.rows };
  }
  const row: Combination = { ...edit.row, terms: edit.row.terms.map((t) => ({ ...t })) };
  const rows = [...base.rows, row];
  const judged = resolveRows(rows, modelRows);
  const mine = judged.refused.filter((r) => r.origin === "user");
  if (mine.length) {
    // The new row's own refusal first: it is the one the human is writing.
    const lines = [...mine].sort((a, b) => Number(b.row === rows.length - 1) - Number(a.row === rows.length - 1)).map((r) => `${JSON.stringify(r.name)}: ${r.reason}: ${r.detail}`);
    throw new SaveRefused("refused", `the readers refuse ${lines.join("; ")}; nothing was written`);
  }
  const next = base.held.length ? base.held[base.held.length - 1]! + 1 : 0;
  return { op: "add", generation: next, rows, name: row.name };
}

/** Write the plan into the partial (opened `a`, never the live file), with `@current` and `/meta@revision`. */
function appendPlan(deps: CombinationDeps, partial: string, plan: Plan, base: UserWriteBase): void {
  const f = appendH5(deps.h5 as unknown as Parameters<typeof appendH5<H5WriteFile>>[0], partial);
  try {
    const meta = f.get("meta") as H5WriteNode;
    let zone: H5WriteNode;
    if (base.current === null) {
      // A first save creates the zone and stamps its version, as Python's writer does.
      f.create_group("combinations");
      zone = f.get("combinations") as H5WriteNode;
      meta.create_attribute("combinations_schema_version", "1.0.0", null, "S");
    } else {
      zone = f.get("combinations") as H5WriteNode;
    }
    if (plan.op === "add") writeGeneration(zone, `g${plan.generation}`, plan.rows);
    deps.step?.("appending");
    setAttr(zone, "current", plan.generation, "<i4");
    setAttr(meta, "revision", base.revision + 1, "<i4");
    setAttr(meta, "writer", deps.writer, "S");
    f.flush();
  } finally {
    f.close();
  }
}

function setAttr(node: H5WriteNode, name: string, value: unknown, dtype: string): void {
  if (Object.hasOwn(node.attrs, name) && node.delete_attribute(name) !== 0) throw new Error(`${node.path}@${name} cannot be replaced`);
  node.create_attribute(name, value, null, dtype);
}

/** One `g<N>`, in Python's `write_generation` layout: text columns vlen UTF-8, `i4` and `f8` columns, NaN for none. */
function writeGeneration(zone: H5WriteNode, link: string, rows: readonly Combination[]): void {
  zone.create_group(link);
  const g = zone.get(link) as H5WriteNode;
  const terms = rows.flatMap((r) => r.terms);
  const text = (node: H5WriteNode, name: string, data: string[]) => node.create_dataset({ name, data, shape: [data.length], dtype: "S" });
  // "<d", not "<f8": h5wasm 0.10.3 reads the width of a float dtype from its letter, and "<f8" writes f4 (reader/workspace.ts).
  const f8 = (node: H5WriteNode, name: string, data: number[]) => node.create_dataset({ name, data: Float64Array.from(data), shape: [data.length], dtype: "<d" });
  const i4 = (node: H5WriteNode, name: string, data: number[]) => node.create_dataset({ name, data: Int32Array.from(data), shape: [data.length], dtype: "<i4" });
  text(g, "name", rows.map((r) => r.name));
  text(g, "rule", rows.map((r) => r.rule));
  text(g, "envelope", rows.map((r) => r.envelope));
  f8(g, "fraction", rows.map((r) => (r.fraction === null ? Number.NaN : r.fraction)));
  f8(g, "damping", rows.map((r) => (r.damping === null ? Number.NaN : r.damping)));
  const offsets = [0];
  for (const r of rows) offsets.push(offsets[offsets.length - 1]! + r.terms.length);
  i4(g, "term_offsets", offsets);
  g.create_group("terms");
  const t = g.get("terms") as H5WriteNode;
  text(t, "kind", terms.map((x) => x.kind));
  text(t, "source", terms.map((x) => x.source));
  i4(t, "step", terms.map((x) => x.step));
  i4(t, "mode", terms.map((x) => x.mode));
  f8(t, "factor", terms.map((x) => x.factor));
}

/** Bit for bit, so a NaN or a signed zero compares as stored. */
const sameNumber = (a: number | null, b: number | null): boolean => {
  if (a === null || b === null) return a === b;
  const x = new Float64Array([a, b]);
  const u = new Uint32Array(x.buffer);
  return u[0] === u[2] && u[1] === u[3];
};
const sameRows = (a: readonly Combination[], b: readonly Combination[]): boolean =>
  a.length === b.length &&
  a.every((r, i) => {
    const s = b[i]!;
    return (
      r.name === s.name &&
      r.rule === s.rule &&
      r.envelope === s.envelope &&
      sameNumber(r.fraction, s.fraction) &&
      sameNumber(r.damping, s.damping) &&
      r.terms.length === s.terms.length &&
      r.terms.every((t, j) => {
        const u = s.terms[j]!;
        return t.kind === u.kind && t.source === u.source && t.step === u.step && t.mode === u.mode && sameNumber(t.factor, u.factor);
      })
    );
  });

/** Read the partial back through the reader: the revision, `@current`, every row bit for bit, and every other zone still there. */
function verifyPartial(deps: CombinationDeps, partial: string, plan: Plan, base: UserWriteBase): void {
  let back: UserWriteBase;
  try {
    back = readForWrite(deps.h5, partial);
  } catch (err) {
    throw new SaveRefused("partial-mismatch", `${partial} does not read back: ${err instanceof Error ? err.message : String(err)}`);
  }
  if (back.revision !== base.revision + 1) throw new SaveRefused("partial-mismatch", `${partial}: /meta@revision reads ${back.revision}, not ${base.revision + 1}`);
  if (back.current !== plan.generation) throw new SaveRefused("partial-mismatch", `${partial}: @current reads g${back.current}, not g${plan.generation}`);
  if (!sameRows(back.rows, plan.rows)) throw new SaveRefused("partial-mismatch", `${partial}: the rows of g${plan.generation} did not read back`);
  const zones = new Set([...base.zones, "combinations"]);
  if (back.zones.length !== zones.size || back.zones.some((z) => !zones.has(z))) throw new SaveRefused("partial-mismatch", `${partial}: its zones read ${back.zones.join(", ")}, not ${[...zones].sort().join(", ")}`);
}

/** Save `raw` into the set's `.user.h5` by A4, or a refusal that replaced nothing. */
export async function saveCombination(deps: CombinationDeps, target: CombinationTarget, raw: unknown): Promise<CombinationSaveIn> {
  const edit = parseCombinationEdit(raw);
  if (typeof edit === "string") return { ok: false, reason: "bad-request", detail: edit, file: null, held: false };
  if ("reason" in target) return { ok: false, reason: "unpaired", detail: `nothing to save into: ${target.reason}`, file: null, held: false };
  const file = target.user;
  if (!deps.disk.isFile(file)) {
    return { ok: false, reason: "no-user-file", detail: `${file} does not exist. The app adds to a user file and never creates one: write it with Python (apeGmsh.results.user.write_user_file)`, file, held: false };
  }
  await deps.ready;
  sweepDeadPartials(deps, file);
  const pw = new PartialWrite(file, deps.disk);
  try {
    // Rule 3: a holder that shares nothing (a share-mode-None handle) refuses even a read. It is the typed
    // refusal naming the file, never the HDF5 library's error from the open below.
    deps.disk.probe(file);
    let base: UserWriteBase;
    try {
      base = readForWrite(deps.h5, file, edit.op === "revert" ? edit.target : null);
    } catch (err) {
      if (err instanceof UserWriteRefused) throw new SaveRefused(err.reason, err.detail);
      throw err;
    }
    if (combinationToken(file, base.revision) !== edit.expect) {
      throw new SaveRefused("stale", `${file} is not the file the edit was made on (another set is open now, or another writer saved since it was read); it is read again: check it and save again. Nothing was replaced.`);
    }
    let modelRows: Combination[] = [];
    if (target.model !== null && deps.disk.isFile(target.model)) {
      try {
        modelRows = modelCombinationRows(deps.h5, target.model);
      } catch (err) {
        if (err instanceof UserWriteRefused) throw new SaveRefused("refused", `${err.detail}; the rows cannot be judged against it, so nothing was written`);
        throw err;
      }
    }
    const plan = planOf(edit, base, modelRows, file, deps.session.last);
    // Rule 5: the copy needs a second file's worth of disk.
    const size = deps.disk.size(file);
    const free = deps.disk.free(dirname(file));
    if (free < size) {
      throw new SaveRefused("no-space", `saving needs a copy of ${file} (${size} bytes) beside it, and the disk has ${free} bytes free. Free some space and save again. Nothing was written.`);
    }
    const partial = pw.name(deps);
    let first = true;
    deps.disk.copy(file, partial, () => {
      if (first) deps.step?.("copying");
      first = false;
    });
    deps.step?.("copied");
    appendPlan(deps, partial, plan, base);
    deps.step?.("appended");
    verifyPartial(deps, partial, plan, base);
    deps.disk.fsync(partial);
    deps.step?.("verified");
    // Rule 2: this app's own handles on the file never block, nor outlive, the replace. VR3-c: the
    // release waits on the loader process, so it comes before the revision check below: from that
    // check to the replace nothing yields, and a second save of this window cannot land in between.
    await deps.release(file);
    // The second of two writers refuses here: the revision on disk must still be the one this save read.
    let now: number | string;
    try {
      now = readRevision(deps.h5, file);
    } catch (err) {
      now = `unreadable (${err instanceof Error ? err.message : String(err)})`;
    }
    if (now !== base.revision) throw new SaveRefused("revision-moved", `${file} changed while this save ran (revision ${base.revision} is now ${now}); nothing was replaced. Save again.`);
    deps.step?.("before-replace");
    pw.replace();
    // The save this session can undo, once: an add, with the generation that was in force when it was read. A revert leaves none.
    deps.session.last = plan.op === "add" ? { token: combinationToken(file, base.revision + 1), generation: plan.generation, target: base.current } : null;
  } catch (err) {
    pw.discard();
    if (err instanceof SaveRefused) return { ok: false, reason: err.reason, detail: err.detail, file, held: false };
    // Rule 3: an outside holder blocks the replace (Windows: EPERM); the typed refusal names the file, at once.
    if (isHeld(err)) return combinationHeldRefusal(file);
    return { ok: false, reason: "failed", detail: `the save of ${file} failed; nothing was replaced: ${err instanceof Error ? err.message : String(err)}`, file, held: false };
  }
  sweepDeadPartials(deps, file);
  // The file read again, as main reads it for the page, with its new token.
  const read = readUserSet(deps.h5, file, target.model, target.results, deps.listDir);
  const answer: UserReadIn = read.ok ? { ...read, token: combinationToken(file, read.user.revision) } : read;
  const revision = read.ok ? read.user.revision : -1;
  const generation = read.ok && read.user.combinations.ok ? (read.user.combinations.value.generation ?? -1) : -1;
  return { ok: true, op: edit.op, file, generation, revision, read: answer };
}

/**
 * VR3-c (#3188 review): the combination saves in flight, by file. The `.user.h5` is read in the
 * loader process, so a read main sent there after a save's `release` could hold the file when
 * the save replaces it, and the user's own save would be refused `held`. main.ts's `.user.h5`
 * read doors wait here (`settled`) for every save of the same file to settle first, then read
 * the revision it put in place. A read of another file never waits.
 *
 * VR5-u2 (#3240): a file is keyed by what it is, not how it is spelled: its real path (every link,
 * junction, `..` and 8.3 short name resolved, `realpath` = fs.realpathSync.native in main.ts),
 * case-folded where the file system folds (`fold` = pairing.ts FOLD_CASE), as reader/variants.ts
 * resolves a row. So a relative and an absolute spelling, or one through a junction, of the
 * `.user.h5` being saved wait. Python's oracle is Results.py `_same_file` (`os.path.samefile`).
 */
export class SaveGate {
  private readonly inflight = new Set<{ key: string; done: Promise<unknown> }>();
  private readonly fs: { realpath(path: string): string; fold: boolean };

  constructor(fs: { realpath(path: string): string; fold: boolean }) {
    this.fs = fs;
  }

  /**
   * The identity `file` is gated under. A path that does not exist yet (a first save) has no real
   * path, so `realpath` throws: its deepest existing folder is resolved and the rest joined on
   * (variants.ts `resolveLoose`, Python's non-strict `Path.resolve()`), never a throw out of `run`
   * or `settled`, and two spellings of the same new file still match. An empty path names no file:
   * it matches only itself (resolving it would name the working folder).
   */
  private key(file: string): string {
    if (file === "") return "";
    const loose = (p: string): string => {
      try {
        return this.fs.realpath(p);
      } catch {
        const up = dirname(p);
        return up === p ? p : join(loose(up), basename(p));
      }
    };
    const real = resolve(loose(file));
    return this.fs.fold ? real.toLowerCase() : real;
  }

  /** Run `save` of `file`; it counts as in flight from now until it settles. */
  run<T>(file: string, save: () => Promise<T>): Promise<T> {
    const key = this.key(file);
    const done = save();
    const entry = { key, done };
    this.inflight.add(entry);
    done.then(
      () => this.inflight.delete(entry),
      () => this.inflight.delete(entry),
    );
    return done;
  }

  /** Resolves once no save of `file` is in flight (one that starts meanwhile is waited for too); at once when none is. */
  async settled(file: string): Promise<void> {
    const key = this.key(file);
    for (;;) {
      const mine = [...this.inflight].filter((e) => e.key === key).map((e) => e.done);
      if (mine.length === 0) return;
      await Promise.allSettled(mine);
    }
  }
}

/** What main.ts gives the door: the window's set's user file now, why this mode may not write (null in the human's window), and the gate its read doors wait at. */
export interface CombinationDoors {
  target(): CombinationTarget;
  cannotWrite(): string | null;
  deps: CombinationDeps;
  gate: SaveGate;
}

/** Register `combinations:save` on `ipc` (main.ts passes `ipcMain`). */
export function registerCombinations(ipc: { handle(channel: string, fn: (event: unknown, ...args: unknown[]) => unknown): void }, doors: CombinationDoors): void {
  ipc.handle("combinations:save", async (_e, ...args): Promise<CombinationSaveIn> => {
    if (args.length !== 1) return { ok: false, reason: "bad-request", detail: `combinations:save takes one edit and never a path; refused ${shown(args)}`, file: null, held: false };
    const why = doors.cannotWrite();
    if (why !== null) return { ok: false, reason: "read-only", detail: why, file: null, held: false };
    const target = doors.target();
    const save = () => saveCombination(doors.deps, target, args[0]);
    return "reason" in target ? save() : doors.gate.run(target.user, save);
  });
}

/** Rule 4 on open: the sweep `user:read` runs in the human's window before it reads the file. */
export function sweepOnOpen(deps: Pick<CombinationDeps, "host" | "alive" | "disk">, file: string): void {
  sweepDeadPartials(deps, file);
}
