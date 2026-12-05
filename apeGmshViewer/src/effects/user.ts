// The effects of the set's `.user.h5` (ADR 0130), out of ../effects.ts (VR3-d,
// #3189; the plan's VR4.2 split names this file): the user-file feed that
// renderer/app.ts ran, and the bridge calls of the User Combination and
// user-result reads, the draft check and the combination save. Every call
// here goes to main's doors (main/ipc.ts `PreloadApi`); this module imports
// nothing from ../effects.ts, which wires it.

import { evaluateDraft } from "../combination/author.ts";
import { CombinationRefused, evaluate, type CombinationTable, type Source } from "../combination/evaluate.ts";
import type { PreloadApi } from "../main/ipc.ts";
import type { UserColumnRead } from "../reader/userFile.ts";
import { spectrumSource, type CaseQuantityName, type CaseRead, type SpectraStaleness } from "../reader/userSpectra.ts";
import { combinedColumn, type CombinedColumn } from "../state/contour.ts";
import { userEventOf, userPathOf, userReadable } from "../state/reduce.ts";
import { draftJudgedOf, spectrumCasesOf } from "../state/selectors.ts";
import type { Store } from "../state/store.ts";
import type { CombinationDraft, CombinationEdit, CombinationSaveIn, DraftCheck, State, UserReadIn } from "../state/types.ts";

/** One `.user.h5` read: the file and the set's model and results files its staleness is judged against (A6). */
export interface UserTarget {
  path: string;
  model: string | null;
  results: string | null;
  /** main named the file in the set (`OpenSet.user`); otherwise `path` is where one would be, and may hold nothing */
  known: boolean;
}

/**
 * VU9b (ADR 0130 A3; #2693): the check of a draft User Combination before it is
 * offered for save. The readers' rules judge it beside the file's rows
 * (selectors `draftJudgedOf`); then VU4's evaluator evaluates it for the first
 * nodal quantity of the `/spectra` cases it reaches, read through main's
 * `user:readCase` (combination/author.ts `evaluateDraft`). A stale `/spectra`
 * is read for the check, and the preview says so. Null when there is no draft
 * to check (no user file read). A bridge with no `readUserCase` throws.
 */
export async function checkCombinationDraft(bridge: Partial<Pick<PreloadApi, "readUserCase">>, s: State, draft: CombinationDraft): Promise<DraftCheck | null> {
  const j = draftJudgedOf(s, draft);
  if (j === null) return null;
  if (!j.ok) return { key: j.key, status: "refused", reason: j.reason, detail: j.detail };
  let inner: Source | null = null;
  if (j.cases.length) {
    if (j.quantity === null) return { key: j.key, status: "ok", preview: null, note: `not evaluated here: the /spectra cases it reaches (${j.cases.join(", ")}) hold no nodal result` };
    if (typeof bridge.readUserCase !== "function") throw new Error("this build's bridge has no readUserCase (main's user:readCase)");
    const reads = new Map<string, CaseRead>();
    for (const name of j.cases) reads.set(name, await bridge.readUserCase({ path: j.path, case: name, target: "nodes", label: j.quantity.label }));
    inner = spectrumSource(reads, j.quantity, j.staleness, true);
  }
  const v = evaluateDraft(j.table, j.name, inner);
  if (v.ok === "not-here") return { key: j.key, status: "ok", preview: null, note: v.note };
  if (!v.ok) return { key: j.key, status: "refused", reason: v.refused.reason, detail: v.refused.detail };
  const values = v.combined.field.values;
  let min = Infinity;
  let max = -Infinity;
  for (const x of values) {
    if (!Number.isFinite(x)) continue;
    if (x < min) min = x;
    if (x > max) max = x;
  }
  const q = j.quantity!;
  return {
    key: j.key,
    status: "ok",
    preview: { label: `${q.label}/${q.component}`, nodes: v.combined.field.keys.length, range: min <= max ? { min, max } : null, signed: v.combined.signed },
    note: j.staleness.stale ? `/spectra is stale (${j.staleness.reason || "no reason given"}): the value is shown, and the file lists the combination as stale` : null,
  };
}

/** VU9b: carry one combination edit to main's door. A bridge with no `combinationsSave` throws: this build's preload has it. */
export function saveCombinationEdit(bridge: Partial<Pick<PreloadApi, "combinationsSave">>, edit: CombinationEdit): Promise<CombinationSaveIn> {
  if (typeof bridge.combinationsSave !== "function") throw new Error("this build's bridge has no combinationsSave (main's combinations:save)");
  return bridge.combinationsSave(edit);
}

/**
 * VU16: the column of user result `name`'s `component` in the `.user.h5` at
 * `path`, through main's `user:readResult` (which refuses a stale entry with
 * A6's reason). A bridge with no `readUserResult` throws: this build's
 * preload always has it, so its absence is a broken build, never "no result".
 */
export function userResultColumn(bridge: Partial<Pick<PreloadApi, "readUserResult">>, req: { path: string; name: string; component: string }): Promise<UserColumnRead> {
  if (typeof bridge.readUserResult !== "function") throw new Error("this build's bridge has no readUserResult (main's user:readResult)");
  return bridge.readUserResult(req);
}

/** What `userCombinationColumn` answers: the contour column, or the evaluator's refusal. */
export type CombinationColumnRead = { ok: true; column: CombinedColumn } | { ok: false; refusal: CombinationRefused };

/**
 * VU7b-1 (#2740): User Combination `name` of `table` for one nodal quantity of
 * the `/spectra` cases in the `.user.h5` at `path`, as a contour column. Every
 * case the combination reaches is read first (`readUserCase`), then VU4's
 * evaluator combines them (combination/evaluate.ts; no rule is evaluated
 * here). `staleness` is `/spectra`'s A6 verdict from `user:read`; a stale zone
 * refuses unless `allowStale`. A refusal answers `ok: false`; a bridge with no
 * `readUserCase`, or a field that is no nodal contour, throws.
 */
export async function userCombinationColumn(
  bridge: Partial<Pick<PreloadApi, "readUserCase">>,
  req: { path: string; table: CombinationTable; name: string; quantity: CaseQuantityName; staleness: SpectraStaleness; allowStale?: boolean },
): Promise<CombinationColumnRead> {
  if (typeof bridge.readUserCase !== "function") throw new Error("this build's bridge has no readUserCase (main's user:readCase)");
  try {
    const reads = new Map<string, CaseRead>();
    for (const name of spectrumCasesOf(req.table, req.name)) {
      reads.set(name, await bridge.readUserCase({ path: req.path, case: name, target: "nodes", label: req.quantity.label }));
    }
    const combined = evaluate(req.table, req.name, spectrumSource(reads, req.quantity, req.staleness, req.allowStale ?? false));
    return { ok: true, column: combinedColumn(combined) };
  } catch (err) {
    if (err instanceof CombinationRefused) return { ok: false, refusal: err };
    throw err;
  }
}

/** The doors the user-file feed calls: main's `user:read`, and the open-set and file-change feeds. */
export type UserDoors = Partial<Pick<PreloadApi, "readUser" | "onOpen" | "onFileChanged">>;

/**
 * ADR 0130: the set's `.user.h5`, read into the store through main's
 * `user:read`. `read` serves every mode (a render or a capture reads the file
 * before its shots); `follow` is view mode's feed (renderer/app.ts ran it
 * until VR3-d).
 */
export class UserFileFeed {
  /** Counts `user:read` requests: an answer that is not the latest request's is dropped. */
  private seq = 0;
  private readonly store: Store;
  private readonly door: UserDoors;

  constructor(store: Store, door: UserDoors) {
    this.store = store;
    this.door = door;
  }

  /**
   * Read the set's `.user.h5` into the store; resolves once the answer is
   * there. No file there closes it (`userEventOf`); an answer the app cannot
   * take (an unknown target, a malformed reply, a bridge with no door) is a
   * refusal with the reason, never a partial listing. The read is announced
   * (`userOpened`, the "reading" badge) only for a file the set has: main
   * named it, or it was read before. A look where no file is known says
   * nothing until a file answers (#2737 delta review, item 2).
   */
  async read(t: UserTarget): Promise<void> {
    const seq = ++this.seq;
    const announced = t.known || this.store.get().user?.path === t.path;
    if (announced) this.store.dispatch({ type: "userOpened", path: t.path });
    let read: UserReadIn;
    try {
      if (typeof this.door.readUser !== "function") throw new Error("this build's bridge has no readUser (main's user:read)");
      read = await this.door.readUser(t);
    } catch (err) {
      read = { ok: false, error: `user:read failed: ${err instanceof Error ? err.message : String(err)}` };
    }
    if (seq !== this.seq) return;
    const event = userEventOf(t.path, read);
    if (!announced) {
      if (event.type === "userClosed") return;
      this.store.dispatch({ type: "userOpened", path: t.path });
    }
    try {
      this.store.dispatch(event);
    } catch (err) {
      this.store.dispatch({ type: "userRead", path: t.path, read: { ok: false, error: `the app cannot take user:read's answer: ${err instanceof Error ? err.message : String(err)}` } });
    }
  }

  /**
   * View mode: each open set's `.user.h5` (main's `user` slot, else
   * `<stem>.user.h5`, which may appear later), read once the model's first
   * read has landed, so the first frame never waits on it; and again whenever
   * the user file, the model or the results change, because A6's staleness
   * depends on all three (#2729). The file appearing, being replaced or being
   * deleted arrives as `fileChanged` of its path, never as a reopen. Returns
   * the unsubscribes. A bridge with no `onOpen` or `onFileChanged` fails
   * closed: this build's preload has both.
   */
  follow(): (() => void)[] {
    const b = this.door;
    if (typeof b.onOpen !== "function" || typeof b.onFileChanged !== "function") throw new Error("followUser: this build's bridge has no onOpen or onFileChanged");
    let target: UserTarget | null = null;
    let pending = false;
    const go = () => {
      if (!pending || !target || !userReadable(this.store.get(), target.model)) return;
      pending = false;
      void this.read(target);
    };
    return [
      this.store.subscribe(go),
      b.onOpen((set) => {
        const path = set.user ?? userPathOf(set);
        const moved = path !== target?.path;
        target = path === null ? null : { path, model: set.model, results: set.results, known: set.user !== null && set.user !== undefined };
        if (target === null) {
          this.seq++;
          pending = false;
          this.store.dispatch({ type: "userClosed" });
          return;
        }
        // Another set's user file: the last one's families leave at once, and an answer still on its way for it is dropped
        // (#2737 review, F1). Only the read itself waits for the model's first read; the same file again keeps waiting as before.
        if (moved) {
          this.seq++;
          this.store.dispatch(target.known ? { type: "userOpened", path: target.path } : { type: "userClosed" });
        }
        pending = true;
        go();
      }),
      b.onFileChanged((path) => {
        if (!target || ![target.path, target.model, target.results].includes(path)) return;
        pending = true;
        go();
      }),
    ];
  }
}
