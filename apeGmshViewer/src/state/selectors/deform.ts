// Split from state/selectors.ts (VR4-f): a pure move; the barrel re-exports every name.
import { type BlobRef, type State } from "../types.ts";
import { displacementAxes } from "../deform.ts";
import { resultsPairing } from "../activation.ts";
import { combinationDeform, combinationSign } from "./internal.ts";

// -- V4d: the deformed shape ----------------------------------------------------

/** What the deformed shape draws, besides its state: the datasets, the scale, the ghost, and the keys of the step shown. */
export interface DeformDraw {
  /** the x, y and z displacement datasets; z null in a 2-D model */
  datasets: readonly [string, string, string | null];
  /** a sentence about the axes (the 2-D case), or null */
  note: string | null;
  scale: number;
  ghost: boolean;
  stageName: string;
  /** the stage's `_ids` blob */
  nodeIds: BlobRef;
  /**
   * `disp` names the displacement of the step shown: the results read
   * (V4c1's count: a re-read at the same path may hold other values), the
   * file, the stage, the step, the mesh and the datasets. `count` adds what
   * is drawn (the hidden set), which the missing-node count depends on.
   */
  keys: { disp: string; count: string };
}

export type DeformView =
  | { state: "off" }
  /** on, and there is nothing to deform by (no results step, no displacement): the mesh is drawn undeformed */
  | { state: "unavailable"; reason: string }
  /** on, and the displacement cannot be used (a refused axis, unnamed components, no z in a model not declared 2-D) */
  | { state: "refused"; reason: string }
  /** the drawn nodes are not counted yet for the step shown */
  | ({ state: "loading" } & DeformDraw)
  /** every drawn node has a displacement */
  | ({ state: "ready"; drawn: number } & DeformDraw)
  /** `missing` drawn nodes have none: drawn undeformed and marked, and the banner says how many */
  | ({ state: "partial"; drawn: number; missing: number } & DeformDraw);

/**
 * Whether the stage shown can be deformed: the displacement to use, or why
 * not (`unavailable` / `refused`). The legend disables the toggle with the
 * reason; `deformView` adds the user's toggle and the effects' count.
 */
export function deformOf(s: State): { ok: true; draw: DeformDraw } | { ok: false; state: "unavailable" | "refused"; reason: string } {
  // VU10: a difference of two variants is a contour only; it is never offered as a shape, nor is either variant's under it.
  if (s.variants.difference) return { ok: false, state: "refused", reason: "the difference of two variants is shown as a contour only, never as a deformed shape" };
  // VU19: so is a compare user result, and nothing of the window set's is offered as a shape under it.
  if (s.visibility.colourBy === "contour" && s.variants.shown !== null) {
    return { ok: false, state: "refused", reason: "a compare variant's user result is shown as a contour only, never as a deformed shape" };
  }
  if (s.phase.at?.kind === "combination") return combinationDeform(s, s.phase.at.name);
  // VU16: a user result is a contour only; it is never offered as a shape, nor is a results step's under it.
  if (s.visibility.colourBy === "contour" && s.contour.source === "user") {
    return { ok: false, state: "refused", reason: "a user result is shown as a contour only, never as a deformed shape" };
  }
  const p = resultsPairing(s);
  if (!s.results || p.state !== "paired") return { ok: false, state: "unavailable", reason: "no results file pairs with this model, so there is no displacement" };
  const at = s.phase.at;
  if (at?.kind !== "results") return { ok: false, state: "unavailable", reason: "the deformed shape shows a results step: choose results in the phase bar" };
  const st = s.results.stages[at.stage];
  if (!st) return { ok: false, state: "unavailable", reason: `results stage ${at.stage} is not in the file` };
  if (!s.mesh) return { ok: false, state: "unavailable", reason: "no mesh is loaded" };
  const axes = displacementAxes(st, s.ndm);
  if (!axes.ok) return { ok: false, state: axes.kind === "absent" ? "unavailable" : "refused", reason: axes.reason };
  if (!st.nodeIds) return { ok: false, state: "unavailable", reason: `the node ids of stage ${st.name || st.id} are not loaded` };
  const disp = `read ${s.contour.reads}|${s.results.path}|${st.id}|${at.step}|mesh ${s.mesh.vertexNodes.tri.id}|${axes.datasets.join(",")}`;
  return {
    ok: true,
    draw: {
      datasets: axes.datasets,
      note: axes.note,
      scale: s.deform.scale,
      ghost: s.deform.ghost,
      stageName: st.name || st.id,
      nodeIds: st.nodeIds,
      keys: { disp, count: `${disp}|hidden ${s.visibility.hidden.join(",")}` },
    },
  };
}

/** What the deformed shape draws, or why it does not (V4d). */
export function deformView(s: State): DeformView {
  const v = deformShapeView(s);
  if (v.state === "off" || v.state === "unavailable" || (v.state === "refused" && !deformOf(s).ok)) return v;
  // #3412: the read of the step shown failed, so no count is coming (the job waits for a step that is read). Over a
  // count too, whose key does not name everything a read asks for. The slot names its step: an older step's failure is not this one's.
  const at = s.phase.at;
  const read = s.resultStep;
  if (at?.kind === "results" && read?.status === "failed" && read.stage === at.stage && read.step === at.step) {
    return { state: "refused", reason: read.error ?? "the results step could not be read" };
  }
  return v;
}

/**
 * `deformView` without the step read's outcome, for the layers: they go by the positions they are handed, which a
 * failed read leaves at the base mesh (positions.ts asks `deformView`), and so do not read `resultStep`.
 */
export function deformShapeView(s: State): DeformView {
  if (!s.deform.on) return { state: "off" };
  const d = deformOf(s);
  if (!d.ok) return { state: d.state, reason: d.reason };
  const m = s.deform.measured;
  if (!m || m.key !== d.draw.keys.count) return { state: "loading", ...d.draw };
  // ADR 0145 D5: the displacement of the step shown could not be made; the mesh is drawn undeformed and the banner says why.
  if (m.error !== undefined) return { state: "refused", reason: m.error };
  return m.missing > 0 ? { state: "partial", drawn: m.drawn, missing: m.missing, ...d.draw } : { state: "ready", drawn: m.drawn, ...d.draw };
}

/** The banner's line for a deformed shape that leaves drawn nodes undeformed, or that cannot be drawn; null otherwise. */
export function deformNotice(s: State): string | null {
  const v = deformView(s);
  if (v.state === "partial") {
    return (
      `Deformed shape: ${v.missing.toLocaleString()} of ${v.drawn.toLocaleString()} drawn nodes have no displacement at this step ` +
      "(not recorded, or NaN): they are drawn undeformed and marked, never moved by a displacement of 0."
    );
  }
  if (v.state === "refused") return `Deformed shape not drawn: ${v.reason}.`;
  return null;
}

// VR5-k (#3277): moved from combination.ts, which must not import internal.ts (internal.ts imports it).
/**
 * The User Combination shown, as the phase bar states it: its rule, whether it
 * is stale (A6), and its sign from the descriptors (A3; null with why, when the
 * table cannot say). Null off a combination.
 */
export function combinationShownOf(s: State): { name: string; rule: string; stale: boolean; signed: boolean | null; why: string | null } | null {
  const at = s.phase.at;
  if (at?.kind !== "combination" || s.user?.status !== "ready") return null;
  const c = s.user.info.combinations;
  const item = c?.ok ? c.items.find((x) => x.name === at.name) : undefined;
  if (!item) return null;
  const sign = combinationSign(s, at.name);
  return { name: at.name, rule: item.rule, stale: item.stale, signed: sign.signed, why: combinationDeform(s, at.name).reason };
}
