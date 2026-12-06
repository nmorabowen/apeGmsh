// Split from state/selectors.ts (VR4-f): a pure move; the barrel re-exports every name.
import { type DeclSource, type State } from "../types.ts";
import { baseName } from "./base.ts";

// -- V4b: results pairing, the time axis and stage activation ---------------------

/**
 * Whether the phase bar carries the results scrubber (results are on the axis).
 * Then it takes its own row under the header, and the banner moves below it
 * (panels/phase.ts, panels/banner.ts): the scrubber is too wide to sit beside
 * the header without covering it.
 */
export const scrubberRow = (s: State): boolean => s.phase.axis.some((k) => k.kind === "results");
/** The scrubber row's top (the header row is 14 px to about 50 px), and the banner's top below it. */
export const SCRUBBER_TOP_PX = 58;
export const BANNER_BELOW_SCRUBBER_PX = 106;

/** What the time scrubber shows:the results stage on screen, its step and time, or null off the results phases. */
export interface Timeline {
  /** the results stages, in reader order, with the index `setPhase` names */
  stages: { index: number; label: string }[];
  stage: number;
  step: number;
  steps: number;
  time: number;
  kind: "static" | "transient" | "mode";
  /** the current step's fetch: `loading`, `ready`, `failed: <why>` */
  fetch: string;
}

export function timelineOf(s: State): Timeline | null {
  const at = s.phase.at;
  if (at?.kind !== "results" || !s.results) return null;
  const st = s.results.stages[at.stage];
  if (!st) return null;
  const r = s.resultStep;
  const fetch = !r ? "loading" : r.status === "failed" ? `failed: ${r.error ?? "unknown error"}` : r.status;
  return {
    stages: s.results.stages.map((x, i) => ({ index: i, label: x.name === "" ? `${x.id} (unnamed)` : x.name })),
    stage: at.stage,
    step: at.step,
    steps: st.time.length,
    time: st.time[at.step]!,
    kind: st.kind,
    fetch,
  };
}


/**
 * The jump to a recorded source. A source with no digest (a pseudo-file, or a
 * file the writer could not read) opens only when main found its path on
 * disk; otherwise it is "source not recorded" and the button is off. There is
 * no edit check: with no digest there is nothing to compare.
 */
export function jumpOf(src: DeclSource): { ok: true; source: DeclSource; label: string } | { ok: false; reason: string } {
  if (!src.recorded) return { ok: false, reason: `source not recorded (${src.file})` };
  return { ok: true, source: src, label: `${baseName(src.file)}:${src.line}` };
}
