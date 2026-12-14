// File pairing (ADR 0112 D1): a run leaves its artifacts side by side under
// one stem, and opening any one of them opens the set.
//
//   <stem>.h5            the model (neutral + /opensees)
//   <stem>.geometry.h5   the /geometry sibling (V0 Q1)
//   <stem>.results.h5    results (native)
//   <stem>.ladruno       results (fork-written; ADR 0122 D1, the canonical one)
//   <stem>.user.h5       user results: combinations, user fields, modes, spectra
//                        (ADR 0130; read on request by reader/userFile.ts, never
//                        on the first frame)
//   <stem>.workspace.h5  what the user makes: named sets, plot and view
//                        definitions (ADR 0132 D1; read on request by
//                        ./workspace.ts, the one file the app writes)
//   <stem>.particles.h5  the MPM particle set the deck emitter seeded beside
//                        the deck (ADR 0134 D1, the fork's contract §1; read by
//                        reader/particleSet.ts). It is never a model or a results
//                        file: a set it opens alone has no model, and the
//                        particles read without one
//
// A set has one results slot (#2127; the T ruling of 2026-10-16): when both
// results files sit beside the model, the file the user opened wins if it is
// one of them; otherwise the `.ladruno` does. The other one is never read;
// `unopenedSibling` names it so the banner can say so.
//
// A partitioned run (ADR 0122 slice 8, #2188) leaves `<stem>.part-<N>.ladruno`
// beside the model. Opening any part opens the set under the stem; the results
// slot keeps the opened part's path, and main reads the whole part set from it
// (reader/ladrunoParts.ts, which refuses an incomplete set by name). Opened from
// the model, the slot is `<stem>.ladruno`, else the part set (part 0, or the
// lowest-indexed part when part 0 is missing, so the set reader names it), else
// `<stem>.results.h5`.
//
// The suffixes are matched case-insensitively, except the part suffix: a part
// file is named by schema/partFile.ts `partFileOf`, the fork schema's rule,
// which is case-sensitive (#3163), so `<stem>.PART-0.LADRUNO` is a `.ladruno`
// of the stem `<stem>.PART-0`, never a part. The opened file keeps its own
// spelling in the set; the siblings are probed under the conventional
// (lower-case) suffixes the writers use. Paths compare case-insensitively
// where the file system does (Windows, macOS): `samePath`. A part's stem does
// not: `partSlot` finds the parts through reader/ladrunoParts.ts `partsOfStem`,
// as the set reader does, which compares stems exactly on every platform (owner
// ruling on #3171), so the slot and the set read are the same parts; a stem
// typed in another case than the disk's is refused by the set reader, naming
// the spelling on disk, never folded to recover.
//
// Pure apart from the `exists` probe and the directory `list` (default: the
// disk's), which a caller can pass in, so the rules are tested without a disk.
// No Electron import: the tests run in Node.

import { readdirSync } from "node:fs";
import { basename, dirname, isAbsolute, join, resolve } from "node:path";
import { partFileName, partFileOf } from "../schema/partFile.ts";
import { partsOfOtherCase, partsOfStem } from "../reader/ladrunoParts.ts";

export type Kind = "model" | "geometry" | "results" | "user" | "workspace" | "particles";

/** The artifacts of one stem. `null` means absent on disk. */
export interface OpenSet {
  model: string | null;
  geometry: string | null;
  results: string | null;
  user: string | null;
  /** ADR 0132 D1: the `<stem>.workspace.h5` beside the model, or null */
  workspace: string | null;
  /** ADR 0134 D1: the `<stem>.particles.h5` (Contract 1, the seeded set), or null */
  particles: string | null;
}

/** The one path each kind can have for a stem, present or not. */
export type Candidates = Record<Kind, string>;

// Longest suffix first: `.geometry.h5`, `.results.h5`, `.user.h5`, `.workspace.h5` and
// `.particles.h5` must win over `.h5`, so `case1.particles.h5` is never a model of stem `case1.particles`.
const SUFFIXES: readonly (readonly [string, Kind])[] = [
  [".particles.h5", "particles"],
  [".geometry.h5", "geometry"],
  [".results.h5", "results"],
  [".user.h5", "user"],
  [".workspace.h5", "workspace"],
  [".ladruno", "results"],
  [".h5", "model"],
];

/** Whether this platform's file systems compare names case-insensitively. */
export const FOLD_CASE = process.platform === "win32" || process.platform === "darwin";

/** The same file name, folding case where the file system does. */
export function samePath(a: string | null, b: string | null, fold: boolean = FOLD_CASE): boolean {
  if (a === null || b === null) return a === b;
  return fold ? a.toLowerCase() === b.toLowerCase() : a === b;
}

/** The stem (with its directory) and index of a part file's path, or null when it is not one (schema/partFile.ts `partFileOf`). */
function partPath(path: string): { stem: string; index: number } | null {
  const cut = Math.max(path.lastIndexOf("/"), path.lastIndexOf("\\")) + 1;
  const part = partFileOf(path.slice(cut));
  return part ? { stem: path.slice(0, cut) + part.stem, index: part.index } : null;
}

/** The path's kind and stem; throws on a file the app does not open. A part file is the results of its stem. */
export function classify(path: string): { kind: Kind; stem: string } {
  const low = path.toLowerCase();
  const part = partPath(path);
  if (part) return { kind: "results", stem: part.stem };
  for (const [suffix, kind] of SUFFIXES) {
    if (low.endsWith(suffix) && low.length > suffix.length) {
      return { kind, stem: path.slice(0, path.length - suffix.length) };
    }
  }
  throw new Error(`apeGmshViewer opens <stem>.h5, <stem>.geometry.h5, <stem>.ladruno, <stem>.results.h5, <stem>.user.h5, <stem>.workspace.h5 or <stem>.particles.h5; got ${path}`);
}

/** The kind of the opened file, for each Candidates `candidates` made. */
const openedKind = new WeakMap<Candidates, Kind>();

/**
   * The paths of the set `opened` belongs to: the conventional name for each
   * kind, except the opened file's own kind, which keeps the opened spelling.
   */
export function candidates(opened: string): Candidates {
  const { kind, stem } = classify(opened);
  const c: Candidates = { model: `${stem}.h5`, geometry: `${stem}.geometry.h5`, results: `${stem}.results.h5`, user: `${stem}.user.h5`, workspace: `${stem}.workspace.h5`, particles: `${stem}.particles.h5` };
  c[kind] = opened;
  // The results slot's rule needs to know whether the results were opened;
  // kept beside the object, so `Object.values(c)` (watch.ts) stays the paths.
  openedKind.set(c, kind);
  return c;
}

/** The names in a directory; none when it cannot be read. The default `list` of the functions below. */
export function listDir(dir: string): string[] {
  try {
    return readdirSync(dir);
  } catch {
    return [];
  }
}

/**
 * The path that stands for the stem's part set in the results slot: part 0
 * when it exists, else the lowest-indexed part the directory holds (so a set
 * that lost part 0 is still opened, and the set reader refuses it, naming
 * index 0), else the part-0 name (absent).
 *
 * The stem compares exactly (#3171). With no part under this spelling, a disk
 * that folds case still opens another case's parts under it: that path (the
 * stem as given) goes in the slot, and the set reader refuses it naming the
 * spelling on disk (reader/ladrunoParts.ts `partSiblings`), so the set never
 * drops out without a word. A case-sensitive disk holds no such file.
 */
function partSlot(stem: string, exists: (p: string) => boolean, list: (dir: string) => readonly string[]): string {
  const part0 = partFileName(stem, 0);
  if (exists(part0)) return part0;
  const dir = dirname(stem);
  const base = basename(stem);
  const names = list(dir);
  let best: { index: number; path: string } | null = null;
  for (const { index, name } of partsOfStem(names, base)) {
    const p = join(dir, name);
    if (exists(p) && (best === null || index < best.index)) best = { index, path: p };
  }
  if (best !== null) return best.path;
  for (const { index } of partsOfOtherCase(names, base)) {
    const p = partFileName(stem, index);
    if (exists(p) && (best === null || index < best.index)) best = { index, path: p };
  }
  return best?.path ?? part0;
}

/** The stem's results files other than `results`, in slot order: `.ladruno`, the part set, `.results.h5`. */
function otherResults(results: string, exists: (p: string) => boolean, list: (dir: string) => readonly string[]): string[] {
  // A part file stands for its whole set: the set's other parts are not "other results".
  const own = partPath(results) ? 1 : /\.ladruno$/i.test(results) ? 0 : /\.results\.h5$/i.test(results) ? 2 : -1;
  if (own < 0) throw new Error(`not a results file: ${results}`);
  const { stem } = classify(results);
  return [`${stem}.ladruno`, own === 1 ? "" : partSlot(stem, exists, list), `${stem}.results.h5`].filter((_, i) => i !== own);
}

/**
 * The set as the disk holds it now: each candidate that exists, and one
 * results file. An opened results file wins while it exists; otherwise the
 * `.ladruno` (ADR 0122 D1), else the part set (`partSlot`), else the `.results.h5`.
 */
export function stemSet(c: Candidates, exists: (p: string) => boolean, list: (dir: string) => readonly string[] = listDir): OpenSet {
  const kind = openedKind.get(c);
  if (kind === undefined) throw new Error("stemSet needs the Candidates that candidates() made");
  const has = (p: string) => (exists(p) ? p : null);
  // Opened from the model or geometry, `c.results` is `<stem>.results.h5`, so the others are the `.ladruno` and the part set.
  const first = (ps: string[]) => ps.map(has).find((p) => p !== null) ?? null;
  const others = otherResults(c.results, exists, list);
  const results = kind === "results" ? first([c.results, ...others]) : first([...others, c.results]);
  return { model: has(c.model), geometry: has(c.geometry), results, user: has(c.user), workspace: has(c.workspace), particles: has(c.particles) };
}

/**
 * The stem's first other results file when it exists beside `results`: the set
 * reads one results file (or one part set), so this one is not opened (the banner names it).
 */
export function unopenedSibling(results: string, exists: (p: string) => boolean, list: (dir: string) => readonly string[] = listDir): string | null {
  // A file read as results under another name (a fixture, `--mode=measure-results`) has no stem pair.
  if (!/\.(ladruno|results\.h5)$/i.test(results)) return null;
  return otherResults(results, exists, list).find((p) => exists(p)) ?? null;
}

/** The set that opening `path` opens. The opened file must exist. */
export function pairSet(path: string, exists: (p: string) => boolean, list: (dir: string) => readonly string[] = listDir): OpenSet {
  if (!isAbsolute(path)) throw new Error(`pairSet needs an absolute path; got ${path}`);
  const c = candidates(path);
  if (!exists(path)) throw new Error(`no such file: ${path}`);
  return stemSet(c, exists, list);
}

export function sameSet(a: OpenSet | null, b: OpenSet | null, fold: boolean = FOLD_CASE): boolean {
  if (a === null || b === null) return a === b;
  return (
    samePath(a.model, b.model, fold) &&
    samePath(a.geometry, b.geometry, fold) &&
    samePath(a.results, b.results, fold) &&
    samePath(a.user, b.user, fold) &&
    samePath(a.workspace, b.workspace, fold) &&
    samePath(a.particles, b.particles, fold)
  );
}

/** Whether `path` is one of the set's files. */
export function inSet(set: OpenSet, path: string, fold: boolean = FOLD_CASE): boolean {
  return [set.model, set.geometry, set.results, set.user, set.workspace, set.particles].some((p) => samePath(p, path, fold));
}

/**
 * The file a launch asks for. `--file=<path>` (scripts/launch.mjs) wins;
 * otherwise the first positional argument after `skip` leading entries (the
 * executable, and the app path when Electron runs unpackaged). Chromium
 * switches that Electron appends to a second instance's argv start with `--`
 * and are ignored. A relative path resolves against `cwd`.
 */
export function fileFromArgv(argv: readonly string[], skip: number, cwd: string): string | null {
  const flag = argv.find((a) => a.startsWith("--file="));
  if (flag) return resolve(cwd, flag.slice("--file=".length));
  const positional = argv.slice(skip).filter((a) => !a.startsWith("--"));
  if (positional.length > 1) {
    process.stderr.write(`apeGmshViewer: opening ${positional[0]}; ignoring ${positional.slice(1).join(", ")}\n`);
  }
  return positional[0] ? resolve(cwd, positional[0]) : null;
}
