// The results step pinned as the reference (the phase bar's pin): what the keys and the labels say of it.
//
// With a reference pinned, the step job (effects/step.ts) reads it beside the step shown and hands every consumer
// the difference (effects/reference.ts), so the deformed shape, the contours and their step ranges all show the
// change from it. Every key made from the step's data names the reference, so a range or a displacement measured
// on the values as stored is never taken for the relative ones, nor one relative to another reference.

import type { State } from "./types.ts";

/** `|ref <stage id>@<step>` with a reference pinned, "" without: appended to every key of the step's data. */
export function referenceKeyOf(s: Pick<State, "reference">): string {
  const r = s.reference;
  return r ? `|ref ${r.stageId}@${r.step}` : "";
}

/** The reference as the legend and the phase bar name it (`Construction 3, step 12`), or null with none pinned. */
export function referenceLabelOf(s: Pick<State, "reference" | "results">): string | null {
  const r = s.reference;
  if (!r) return null;
  const st = s.results?.stages[r.stage];
  return `${st ? st.name || st.id : r.stageId}, step ${r.step + 1}`;
}
