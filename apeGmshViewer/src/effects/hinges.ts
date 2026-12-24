// The Hinges card's history, as a Job (ADR 0145 D5, S9f): one element's `hingeSummary` over
// the results stage shown, read from main. What the job replaced in effects.ts:
// `syncHingeHistory`, `fetchHingeHistory`, the `hingeSeq` latest-wins counter, the
// `hingeKey`/`hingeResults` remembered last read, and the two `queueMicrotask`s that cleared
// the plot and started the read (so a burst of picks asked main for every element it passed).
//
// The history is small, so it lands in the state's `hinges.history`, where the card reads
// it; the job's status (key, loading | ready | failed, the reason) is `jobs.hingeHistory`,
// carried by the job's own events (`slot`) so that `begin` and `clear` empty the plot with
// the status: the store never holds a history for a request that is not the one shown.
//
// Rules that changed with the port, each toward "A -> B -> A equals a fresh run at A":
// - a read that failed says why for its key (`hingeViewOf` reads the status), and is forgotten
//   with the key; it used to be a `hinges.notice` that stood until a step read replaced it;
// - a read that never started (replaced in the tick it was asked) never asks main;
// - the model read again drops the history and its status together (the reducer), so the
//   history is delivered again; it used to be left empty until another element was shown.

import { hingeHistoryWanted } from "../state/selectors/hinges.ts";
import type { Event, HingeHistory, State } from "../state/types.ts";
import type { Bridge } from "./bridge.ts";
import { Refusal, type JobSpec } from "./job.ts";

/** The read wanted: the key is the file, the stage and the element, or null when nothing can be read (the card is off, no results step, no hinged element, or the ids do not join: the card says which). */
function wanted(s: State) {
  const w = hingeHistoryWanted(s);
  return w && !("refused" in w) ? w : null;
}

/** The hinge-history job over the bridge's reader. */
export function hingeHistoryJob(bridge: Bridge): JobSpec<HingeHistory> {
  /** The request main echoes: what an answer answers. */
  let asked = 0;
  /** The read out, stopped when its key stops being wanted. */
  let active: { key: string; cancelled: boolean } | null = null;
  const status = (key: string, st: "loading" | "ready" | "failed", reason?: string): Event => ({ type: "jobStatus", job: "hingeHistory", status: { key, status: st, ...(reason !== undefined ? { reason } : {}) } });
  return {
    name: "hingeHistory",
    // `hingeHistoryWanted`'s reads (the card, the phase, the file, the element picked or chosen, and how the file's ids join the model) and the run's: probed in test/contract/hingeHistory.test.ts.
    reads: ["phase.at", "hinges.on", "hinges.element", "selection.decls", "selection.picks", "results", "decls", "artifacts", "lineage", "definitions"],
    // The key names the file, the stage and the element; only the file read again (a new `results`) is the same key on other data.
    invalidatedBy: ["results"],
    key: (s) => wanted(s)?.key ?? null,
    run: (s, key) => {
      const w = wanted(s);
      if (w?.key !== key) throw new Refusal("the hinge history asked for is no longer the one shown");
      if (typeof bridge.readHingeHistory !== "function") throw new Refusal("this build has no hinge history read");
      const me = { key, cancelled: false };
      active = me;
      const seq = ++asked;
      return (async (): Promise<HingeHistory> => {
        // Past the listener, as the read always started: a burst of picks in one tick asks main for the last one only.
        await undefined;
        if (me.cancelled) throw new Refusal("the hinge history read was stopped");
        const res = await bridge.readHingeHistory!({ path: w.path, stage: w.stageId, element: w.element, seq }).catch((err: unknown) => ({ ok: false as const, seq, error: err instanceof Error ? err.message : String(err) }));
        if (active === me) active = null;
        if (me.cancelled) throw new Refusal("the hinge history read was stopped");
        // Main's guard refuses with seq -1 (main/ipc.ts): its reason, not a mismatched echo.
        if (!res.ok) throw new Refusal(res.error);
        if (res.seq !== seq) throw new Refusal(`main answered request ${res.seq} to request ${seq}`);
        return { stage: w.stage, element: w.element, time: Array.from(res.time), values: Array.from(res.values) };
      })();
    },
    // One try: a read main refused is the key's `failed` status; the file indexed again or another key asks afresh.
    attempts: 1,
    what: "the hinge history read threw",
    slot: (s) => s.jobs.hingeHistory ?? null,
    begin: (key) => [{ type: "setHinges", history: null }, status(key, "loading")],
    deliver: (key, o) => (o.ok ? [{ type: "setHinges", history: o.value }, status(key, "ready")] : [{ type: "setHinges", history: null }, status(key, "failed", o.reason)]),
    // Nothing wanted any more (the card off, another stage): the plot and the status go.
    clear: (s) => [...(s.hinges.history !== null ? [{ type: "setHinges", history: null } as const] : []), { type: "jobStatus", job: "hingeHistory", status: null }],
    abandon: (key) => {
      if (active?.key !== key) return;
      active.cancelled = true;
      active = null;
    },
  };
}
