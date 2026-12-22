// VR5-k (#3277): the selectors that only other selectors call. The barrel
// (state/selectors.ts) does not star-export this file, so a panel cannot import
// these names. Moved unchanged from timeline.ts, combination.ts and variants.ts;
// combinationSign is exported now, for deform.ts's combinationShownOf. quoted
// lives in base.ts: combination.ts and variants.ts call it, and this file
// imports both, so here it would close an import cycle.
import { type Clim, climOf, componentName } from "../contour.ts";
import { type ContourState, type DeclSource, type State } from "../types.ts";
import { CombinationRefused, isSigned, unsignedShapeRefusal } from "../../combination/evaluate.ts";
import { type ContourView, baseName, quoted } from "./base.ts";
import { combinationFieldsOf, combinationRequestOf, combinationTableOf } from "./combination.ts";
import { compareMeshOf, compareUserName, compareUserPickOf, compareUserRequestOf, differencePlanOf, userResultPickOf, userResultRequestOf } from "./variants.ts";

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

// -- VU7b-2: the User Combination shown (ADR 0130 D1, D4, A3) ---------------------

/** Whether combination `name` is signed, from the descriptors (A3), or null with why the table cannot say. */
export function combinationSign(s: State, name: string): { signed: boolean } | { signed: null; why: string } {
  const table = combinationTableOf(s);
  if (!table) return { signed: null, why: `User Combination ${quoted(name)} is not in the user file` };
  try {
    return { signed: isSigned(table, name) };
  } catch (err) {
    if (err instanceof CombinationRefused) return { signed: null, why: err.message };
    throw err;
  }
}

/** A combination's colour range: the user's when fixed, else its own values (one state: there is no history to scan). */
function combinationClim(c: ContourState, range: { min: number; max: number } | null): Clim {
  if (c.range === "fixed") return climOf(c, null, null, "");
  return { min: range?.min ?? null, max: range?.max ?? null, mode: c.range, label: "range: this combination (one state, no history)" };
}

/** `contourView` on a User Combination. */
export function combinationContour(s: State, name: string): ContourView {
  if (!s.mesh) return { state: "unavailable", reason: "no mesh is loaded" };
  const f = combinationFieldsOf(s, name);
  if (!f.ok) return { state: "unavailable", reason: f.reason };
  const c = s.contour;
  if (c.source !== "nodal" || c.field === null || c.component === null) return { state: "unavailable", reason: "pick a field" };
  const hit = f.fields.find((x) => x.name === c.field)?.components.find((x) => x.key === c.component);
  if (!hit) return { state: "unavailable", reason: `User Combination ${quoted(name)} has no ${c.field} ${componentName(c.component)}` };
  const want = combinationRequestOf(s)!;
  const r = s.combination;
  if (!r || r.key !== want.key || r.status === "loading") return { state: "unavailable", reason: `User Combination ${quoted(name)} is being evaluated` };
  if (r.status === "refused") return { state: "refused", code: "combination", reason: `User Combination ${quoted(name)} is refused (${r.reason}): ${r.detail}` };
  if (r.status === "failed") return { state: "refused", code: "combination", reason: `User Combination ${quoted(name)} could not be evaluated: ${r.error}` };
  return { state: "combination", name, field: c.field, component: hit, key: r.key, clim: combinationClim(c, r.range), cmap: c.cmap, signed: r.signed };
}

/**
 * `deformOf` on a User Combination. An unsigned one (a modal rule, an
 * envelope, or a `linear` over one) is refused with the reason: it has lost
 * the signs a shape needs (ADR 0130 D4, A3). A signed one is not drawn yet,
 * because the deformed shape reads a results step's displacement.
 */
export function combinationDeform(s: State, name: string): { ok: false; state: "unavailable" | "refused"; reason: string } {
  const sign = combinationSign(s, name);
  if (sign.signed === null) return { ok: false, state: "unavailable", reason: sign.why };
  const refusal = unsignedShapeRefusal(name, combinationTableOf(s)!.row(name, name).rule, sign.signed);
  if (refusal !== null) return { ok: false, state: "refused", reason: refusal };
  return { ok: false, state: "unavailable", reason: `User Combination ${quoted(name)} is signed; this app draws the deformed shape of a results step only` };
}

// -- VU16, VU10: a user result, a compare user result and a difference as a contour --

/** `contourView` on a user result: what its read gave, or why it draws nothing. */
export function userResultContour(s: State): ContourView {
  if (!s.mesh) return { state: "unavailable", reason: "no mesh is loaded" };
  const c = s.contour;
  if (c.field === null || c.component === null) return { state: "unavailable", reason: "pick a field" };
  const label = `user result ${quoted(c.field)}`;
  if (s.user?.status === "reading") return { state: "unavailable", reason: `${label}: ${baseName(s.user.path)} is being read` };
  const p = userResultPickOf(s, c.field);
  if (!p.ok) return { state: "refused", code: "user", reason: p.reason };
  if (p.entry.stale.stale) return { state: "refused", code: "user", reason: `${label} is stale (A6): ${p.entry.stale.reason || "no reason given"}` };
  if (!p.entry.components.includes(c.component)) {
    return { state: "refused", code: "user", reason: `${label} has no component ${quoted(c.component)}; its components are ${p.entry.components.join(", ")}` };
  }
  const want = userResultRequestOf(s)!;
  const r = s.userResult;
  if (!r || r.key !== want.key || r.status === "loading") return { state: "unavailable", reason: `${label} is being read` };
  if (r.status === "refused") return { state: "refused", code: "user", reason: `${label} is refused: ${r.detail}` };
  if (r.status === "failed") return { state: "refused", code: "user", reason: `${label} could not be read: ${r.error}` };
  // One state: the user's range when fixed, else the column's own (there is no history to scan).
  const clim: Clim =
    c.range === "fixed" ? climOf(c, null, null, "") : { min: r.range?.min ?? null, max: r.range?.max ?? null, mode: c.range, label: "range: this user result (one state, no history)" };
  return {
    state: "user",
    name: c.field,
    field: c.field,
    compare: null,
    component: { key: c.component, label: c.component, datasets: [c.component], magnitude: false },
    key: r.key,
    read: r.read,
    basis: p.entry.basis,
    clim,
    cmap: c.cmap,
    nodes: r.nodes,
    finite: r.finite,
  };
}

/** `contourView` on a compare user result: what its read gave, or why it draws nothing. */
export function compareUserContour(s: State, pick: { name: string; component: string }): ContourView {
  if (!s.mesh) return { state: "unavailable", reason: "no mesh is loaded" };
  const cmp = s.variants.compare;
  if (cmp?.status === "opening") return { state: "unavailable", reason: `the compare variant ${quoted(cmp.label)} is being opened` };
  const label = `user result ${quoted(pick.name)} of the compare variant ${quoted(cmp?.label ?? "")}`;
  const mesh = compareMeshOf(s);
  if (!mesh.ok) return mesh.reading ? { state: "unavailable", reason: mesh.reason } : { state: "refused", code: "user", reason: `${label} is not drawn: ${mesh.reason}` };
  if (s.variants.compareUser?.status === "reading") return { state: "unavailable", reason: `the user file of the compare variant ${quoted(cmp!.label)} is being read` };
  const p = compareUserPickOf(s, pick.name);
  if (!p.ok) return { state: "refused", code: "user", reason: p.reason };
  if (p.entry.stale.stale) return { state: "refused", code: "user", reason: `${label} is stale (A6, against its own model and results): ${p.entry.stale.reason || "no reason given"}` };
  if (!p.entry.components.includes(pick.component)) {
    return { state: "refused", code: "user", reason: `${label} has no component ${quoted(pick.component)}; its components are ${p.entry.components.join(", ")}` };
  }
  const want = compareUserRequestOf(s)!;
  const r = s.variants.shownRead;
  if (!r || r.key !== want.key || r.status === "loading") return { state: "unavailable", reason: `${label} is being read` };
  if (r.status === "refused") return { state: "refused", code: "user", reason: `${label} is refused: ${r.detail}` };
  if (r.status === "failed") return { state: "refused", code: "user", reason: `${label} could not be read: ${r.error}` };
  const c = s.contour;
  const clim: Clim =
    c.range === "fixed" ? climOf(c, null, null, "") : { min: r.range?.min ?? null, max: r.range?.max ?? null, mode: c.range, label: "range: this user result (one state, no history)" };
  // The legend and the manifest name the compare variant with the entry: it is not the window set's file.
  // VF2-d (#2956): the variant and the entry also stand apart, since the display string can equal a window entry's name.
  const shownName = compareUserName(p.label, pick.name);
  return {
    state: "user",
    name: shownName,
    field: shownName,
    compare: { variant: p.label, entry: pick.name },
    component: { key: pick.component, label: pick.component, datasets: [pick.component], magnitude: false },
    key: r.key,
    read: r.read,
    basis: p.entry.basis,
    clim,
    cmap: c.cmap,
    nodes: r.nodes,
    finite: r.finite,
  };
}

/** `contourView` with the difference on: what its read gave, or why it draws nothing. */
export function differenceContour(s: State): ContourView {
  if (!s.mesh) return { state: "unavailable", reason: "no mesh is loaded" };
  const cmp = s.variants.compare;
  if (cmp?.status === "opening") return { state: "unavailable", reason: `the compare variant ${quoted(cmp.label)} is being opened` };
  const p = differencePlanOf(s)!;
  if (!p.ok) return { state: "refused", code: "difference", reason: `the difference is refused: ${p.reason}` };
  const r = s.variants.read;
  if (!r || r.key !== p.key || r.status === "loading") return { state: "unavailable", reason: `the difference ${p.window} − ${p.compare} is being read` };
  if (r.status === "refused") return { state: "refused", code: "difference", reason: `the difference is refused: ${r.reason}` };
  const c = s.contour;
  const clim: Clim =
    c.range === "fixed" ? climOf(c, null, null, "") : { min: r.range?.min ?? null, max: r.range?.max ?? null, mode: c.range, label: "range: this difference (the step shown)" };
  return { state: "difference", window: p.window, compare: p.compare, field: p.field, component: p.component, stageName: p.stageName, key: p.key, clim, cmap: c.cmap, nodes: r.nodes, missing: r.missing };
}

/**
 * #3412: why the read of the results step shown failed, when that is final; null otherwise (no failure, or another
 * step's). A file that changed on disk (`fileChanged`) is read again and its step asked again, so while that read is
 * due or out the step is still on its way and what is drawn is held. `resultsLoaded` drops the old file's failure.
 */
export function stepReadFailure(s: State): string | null {
  const at = s.phase.at;
  const read = s.resultStep;
  if (at?.kind !== "results" || read?.status !== "failed" || read.stage !== at.stage || read.step !== at.step) return null;
  const file = s.artifacts.results;
  if (file && (file.stale || file.reading === true)) return null;
  return read.error ?? "the results step could not be read";
}
