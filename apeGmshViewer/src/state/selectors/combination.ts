// Split from state/selectors.ts (VR4-f): a pure move; the barrel re-exports every name.
import { type Clim, type NodalField, climOf, componentName, nodalFields } from "../contour.ts";
import { type CombinationDraft, type CombineState, type ContourState, type StaleMark, type State, type UserRefusalIn } from "../types.ts";
import { CombinationRefused, CombinationTable, isSigned, unsignedShapeRefusal } from "../../combination/evaluate.ts";
import { REASONS } from "../../schema/combinations.ts";
import { type Refusal as RuleRefusal } from "../../reader/userRules.ts";
import { indexOf } from "../search.ts";
import { judgeDraft } from "../../combination/author.ts";
import { type ContourView, baseName } from "./base.ts";

// -- VU7b-1: a User Combination over the /spectra cases (ADR 0130 D4, D5) --------

/**
 * The `/spectra` cases combination `name` reads, directly or through the
 * combinations it names, in the order first met: the cases to fetch
 * (`user:readCase`) before the evaluator runs, since its `Source` is
 * synchronous. A name the table does not hold, or refused, throws the
 * evaluator's `CombinationRefused` (`unresolved`, `refused`).
 */
export function spectrumCasesOf(table: CombinationTable, name: string): string[] {
  const cases: string[] = [];
  const seen = new Set<string>();
  const stack = [name];
  while (stack.length > 0) {
    const current = stack.pop()!;
    if (seen.has(current)) continue;
    seen.add(current);
    for (const t of table.row(current, name).terms) {
      if (t.kind === "combination") stack.push(t.source);
      else if ((t.kind === "spectrum" || t.kind === "reference") && !cases.includes(t.source)) cases.push(t.source);
    }
  }
  return cases;
}

// -- VU7b-2: the User Combination shown (ADR 0130 D1, D4, A3) ---------------------

export const quoted = (name: string): string => JSON.stringify(name);

/** A refused row as the evaluator's table takes it; a reason or origin the reader never gives is a bug, and raises. */
function ruleRefusal(r: UserRefusalIn): RuleRefusal {
  if (!(REASONS as readonly string[]).includes(r.reason)) throw new RangeError(`combinationTableOf: refusal reason ${quoted(r.reason)} of ${quoted(r.name)} is not one of ${REASONS.join(", ")}`);
  if (r.origin !== "user" && r.origin !== "model") throw new RangeError(`combinationTableOf: refusal origin ${quoted(r.origin)} of ${quoted(r.name)} is not user or model`);
  return { name: r.name, reason: r.reason as RuleRefusal["reason"], detail: r.detail, origin: r.origin, row: r.row };
}

let tableMemo: { of: object; table: CombinationTable } | null = null;

/** The user file's combination rows as VU4's evaluator takes them, or null when it holds none (or `/combinations` is refused). */
export function combinationTableOf(s: State): CombinationTable | null {
  const t = s.user?.status === "ready" ? s.user.info.table : null;
  if (!t) return null;
  if (tableMemo?.of !== t) tableMemo = { of: t, table: new CombinationTable({ rows: t.rows, modelRows: t.modelRows, refused: t.refused.map(ruleRefusal) }) };
  return tableMemo.table;
}

/**
 * What a combination can colour by: the `ON_NODES` columns of the `/spectra`
 * cases it reaches (`DISPLACEMENT/Ux`, grouped as a `.ladruno` stage's are),
 * each component alone. A combination is evaluated per component (D4), so no
 * magnitude is offered: the CQC of a magnitude is not the magnitude of the
 * CQCs. When there is nothing, the reason says why; a combination of stage or
 * mode terms only is read from the results file, which this app does not
 * combine.
 */
export function combinationFieldsOf(s: State, name: string, over: CombinationTable | null = null): { ok: true; fields: NodalField[]; cases: string[] } | { ok: false; reason: string } {
  const u = s.user;
  if (u?.status !== "ready") return { ok: false, reason: "the user file is not read" };
  const file = baseName(u.path);
  // VU9b: a draft is judged over the table it would make (`over`), not the file's.
  const table = over ?? combinationTableOf(s);
  if (!table) return { ok: false, reason: `${file} holds no /combinations row` };
  let cases: string[];
  try {
    cases = spectrumCasesOf(table, name);
  } catch (err) {
    if (err instanceof CombinationRefused) return { ok: false, reason: err.message };
    throw err;
  }
  if (!cases.length) {
    return {
      ok: false,
      reason:
        `User Combination ${quoted(name)} reaches no /spectra case: its stage and mode terms are read from the results file, ` +
        "and this app combines /spectra cases only (Python's Results also combines stages and modes)",
    };
  }
  const sp = u.info.spectra;
  if (sp === null) return { ok: false, reason: `${file} holds no /spectra, so no case ${cases.map(quoted).join(", ")}` };
  if (!sp.ok) return { ok: false, reason: `/spectra of ${file} is refused: ${sp.reason}` };
  const names: string[] = [];
  for (const c of cases) {
    const found = sp.items.find((x) => x.name === c);
    for (const q of found?.nodal ?? []) for (const comp of q.components) if (!names.includes(`${q.label}/${comp}`)) names.push(`${q.label}/${comp}`);
  }
  if (!names.length) return { ok: false, reason: `the /spectra cases ${quoted(name)} reaches (${cases.map(quoted).join(", ")}) hold no nodal result` };
  const fields = nodalFields(names)
    .map((f) => ({
      name: f.name,
      components: f.components.filter((c) => !c.magnitude),
      magnitudeRefused: f.components.some((c) => c.magnitude)
        ? "a combination is evaluated per component (ADR 0130 D4): the combination of a magnitude is not the magnitude of the combinations"
        : null,
    }))
    .filter((f) => f.components.length > 0);
  return { ok: true, fields, cases };
}

/**
 * What the app reads for the combination shown, or null when nothing is to be
 * read (not a combination, not colouring by contour, nothing picked that the
 * combination offers). `quantity` is the picked column as the case spells it;
 * a result's label never holds a `/` (reader/userSpectra.ts refuses one), so
 * the component key splits at its first. `key` names the read: the user file,
 * the combination, the column, and whether `/spectra` is stale (A6).
 */
export function combinationRequestOf(s: State): { key: string; path: string; name: string; quantity: { label: string; component: string }; staleness: StaleMark } | null {
  const at = s.phase.at;
  const u = s.user;
  const c = s.contour;
  if (at?.kind !== "combination" || s.visibility.colourBy !== "contour" || u?.status !== "ready" || c.source !== "nodal" || c.field === null || c.component === null) return null;
  const f = combinationFieldsOf(s, at.name);
  if (!f.ok || !f.fields.some((x) => x.name === c.field && x.components.some((y) => y.key === c.component))) return null;
  const sp = u.info.spectra;
  if (!sp?.ok) return null;
  const slash = c.component.indexOf("/");
  const quantity = { label: c.component.slice(0, slash), component: c.component.slice(slash + 1) };
  return { key: JSON.stringify([u.path, at.name, c.component, sp.stale.stale]), path: u.path, name: at.name, quantity, staleness: sp.stale };
}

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

// -- VU9b: authoring a User Combination (ADR 0130 A3, A4; HG9 on #2693) ----------------------

/** The key of a draft's check: the user file, the read's token and the draft. Null with no file read. */
export function draftKeyOf(s: State, draft: CombinationDraft): string | null {
  const u = s.user;
  if (u?.status !== "ready") return null;
  return JSON.stringify([u.path, u.token ?? null, draft]);
}

/** VU9b: an empty draft, a linear combination of one stage term at the last step. */
export const EMPTY_DRAFT: CombinationDraft = { name: "", rule: "linear", envelope: "", fraction: null, damping: null, terms: [{ kind: "stage", source: "", step: -1, mode: 0, factor: 1 }] };

/**
 * VU9b: the sources a term of each kind can name in this set, for the panel's
 * suggestions: the results stages (their stamped names, else `stage_<i>`), the
 * mode hosts, the `/spectra` cases and the combinations in force. A source the
 * set does not have can still be typed; the readers and the evaluator judge it.
 */
export function draftSourcesOf(s: State): Record<string, string[]> {
  const stages = (s.results?.stages ?? []).map((st, i) => ({ name: st.programName || `stage_${i}`, mode: st.kind === "mode" }));
  const u = s.user?.status === "ready" ? s.user.info : null;
  const cases = u?.spectra?.ok ? u.spectra.items.map((c) => c.name) : [];
  const combos = u?.table ? [...u.table.rows, ...u.table.modelRows].map((r) => r.name) : [];
  return { stage: stages.filter((x) => !x.mode).map((x) => x.name), mode: stages.filter((x) => x.mode).map((x) => x.name), spectrum: cases, reference: cases, combination: combos };
}

/** VU9b: the panel's entry in the phase bar, or null when there is no user file to add to (the app never creates one). */
export function combineEntryOf(s: State): { title: string } | null {
  const u = s.user;
  if (u?.status !== "ready") return null;
  const c = u.info.combinations;
  if (c !== null && !c.ok) return null;
  return { title: `Write a User Combination and save it into ${baseName(u.path)} (ADR 0130 A4: a copy of the file, then a replace)` };
}

/**
 * The draft judged by the readers' rules beside the file's rows (combination/
 * author.ts `judgeDraft`), and what VU4's evaluator reads for it: the `/spectra`
 * cases it reaches and the first nodal quantity they hold (null when none).
 * Null with no draft to judge. The rows on screen are the ones that stand; main
 * judges again against every stored row before it writes.
 */
export function draftJudgedOf(
  s: State,
  draft: CombinationDraft,
): { ok: true; key: string; path: string; table: CombinationTable; name: string; cases: string[]; quantity: { label: string; component: string } | null; staleness: StaleMark } | { ok: false; key: string; reason: string; detail: string } | null {
  const key = draftKeyOf(s, draft);
  const u = s.user;
  if (key === null || u?.status !== "ready") return null;
  const t = u.info.table;
  const c = u.info.combinations;
  if (c !== null && !c.ok) return { ok: false, key, reason: "refused", detail: `/combinations of ${baseName(u.path)} is refused (${c.reason}), so nothing is added to it` };
  const j = judgeDraft(t?.rows ?? [], t?.modelRows ?? [], draft);
  if (!j.ok) return { ok: false, key, reason: j.reason, detail: j.detail };
  let cases: string[];
  try {
    cases = spectrumCasesOf(j.table, j.name);
  } catch (err) {
    if (err instanceof CombinationRefused) return { ok: false, key, reason: err.reason, detail: err.detail };
    throw err;
  }
  const f = cases.length ? combinationFieldsOf(s, j.name, j.table) : null;
  const comp = f?.ok ? f.fields[0]?.components[0]?.key ?? null : null;
  const slash = comp === null ? -1 : comp.indexOf("/");
  const quantity = comp === null || slash < 0 ? null : { label: comp.slice(0, slash), component: comp.slice(slash + 1) };
  const sp = u.info.spectra;
  const staleness = sp === null ? { stale: false, reason: "" } : sp.stale;
  return { ok: true, key, path: u.path, table: j.table, name: j.name, cases, quantity, staleness };
}

/** Why the panel may not ask main for `op` now, or null. The save token is the read's: a save is never made on another. */
export function combineCannotSave(s: State, c: CombineState, op: "add" | "revert"): string | null {
  const u = s.user;
  if (u?.status !== "ready") return u === null ? "the set has no .user.h5 (write one with Python first)" : "the user file is not read";
  if ((u.token ?? null) === null) return "this window does not save: only the human's window writes the user file";
  if (c.saving !== null) return "a save is running";
  if (op === "add") {
    const key = draftKeyOf(s, c.draft);
    if (c.check === null || c.check.key !== key || c.check.status === "checking") return "the draft is being checked";
    if (c.check.status === "refused") return `the draft is refused (${c.check.reason}): ${c.check.detail}`;
    return null;
  }
  // A7.3, one revert: it undoes the save made last in this window, while the file is as that save left it.
  const last = c.last;
  if (last === null || last.file !== u.path) return "Revert undoes a save made in this window, and none was made on this file";
  if (last.op === "revert") return "the last save was reverted already: the app gives one revert";
  if (last.target === null) return "the last save created /combinations: there is no generation before it";
  const g = u.info.generations ?? null;
  if (u.token !== last.token || g?.current !== last.generation) return "the file changed since the last save made here, so that save is not undone";
  return null;
}

/** Whether combination `name` is signed, from the descriptors (A3), or null with why the table cannot say. */
function combinationSign(s: State, name: string): { signed: boolean } | { signed: null; why: string } {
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
