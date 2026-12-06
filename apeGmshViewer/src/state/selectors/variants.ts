// Split from state/selectors.ts (VR4-f): a pure move; the barrel re-exports every name.
import { type BlobRef, type State, type UserResult } from "../types.ts";
import { type Clim, type FieldComponent, climOf, componentName, componentOf } from "../contour.ts";
import { resultsPairing } from "../activation.ts";
import { type ContourView, baseName } from "./base.ts";
import { quoted } from "./combination.ts";

// -- VU16: a state-free user result as a contour (ADR 0130 D7) ---------------------

/**
 * Whether user result `name` of the set's `.user.h5` can be drawn as a
 * contour: its entry, or why not. Only a state-free `ON_NODES` entry the file
 * lists (a refused one never) can; staleness (A6) is judged by the caller, so a
 * stale entry is picked and refused with its reason, never silently dropped.
 */
export function userResultPickOf(s: State, name: string): { ok: true; entry: UserResult } | { ok: false; reason: string } {
  const u = s.user;
  if (u === null) return { ok: false, reason: "the set has no .user.h5" };
  if (u.status === "reading") return { ok: false, reason: `${baseName(u.path)} is being read` };
  if (u.status === "failed") return { ok: false, reason: `the user file is refused: ${u.error}` };
  const file = baseName(u.path);
  const r = u.info.results;
  if (r === null) return { ok: false, reason: `${file} holds no /results entry, so it has no user result ${quoted(name)}` };
  if (!r.ok) return { ok: false, reason: `/results of ${file} is refused: ${r.reason}` };
  const entry = r.items.find((x) => x.name === name);
  if (!entry) {
    const why = r.refused.find((x) => x.name === name);
    return { ok: false, reason: why ? `user result ${quoted(name)} is refused: ${why.reason} (${why.detail})` : `${file} lists no user result ${quoted(name)}` };
  }
  if (entry.target !== "nodes") return { ok: false, reason: `user result ${quoted(name)} is on ${entry.target}; this app draws a user result on nodes only` };
  if (entry.perState) return { ok: false, reason: `user result ${quoted(name)} is per state; this app draws a state-free one only` };
  return { ok: true, entry };
}

/**
 * What the app reads for the user result picked, or null when nothing is to
 * be read: not colouring by a user result, a difference or a User Combination
 * shown instead, a pick the file cannot give, or a stale entry (A6: refused,
 * never read). `key` names the read: the user file, the entry, the component.
 */
export function userResultRequestOf(s: State): { key: string; path: string; name: string; component: string } | null {
  const c = s.contour;
  if (s.visibility.colourBy !== "contour" || c.source !== "user" || c.field === null || c.component === null) return null;
  // VU19: a compare user result drawn is read by its own door; the window's file is not read under it.
  if (s.variants.difference || s.variants.shown !== null || s.phase.at?.kind === "combination") return null;
  const p = userResultPickOf(s, c.field);
  if (!p.ok || p.entry.stale.stale || !p.entry.components.includes(c.component)) return null;
  const path = s.user!.path;
  return { key: JSON.stringify([path, c.field, c.component]), path, name: c.field, component: c.component };
}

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

// -- VU10: the difference of two variants (ADR 0132 D9.5) -------------------------

/** What the difference shown reads, or why there is none to read (a refusal); null when no difference is asked for. */
export type DifferencePlan =
  | {
      ok: true;
      /** names the read: both results files and reads, the compare row, the stage, the step and the dataset */
      key: string;
      window: string;
      compare: string;
      /** the compare row (the runner asks main for its step by row; never by path) */
      row: { index: number; label: string };
      stageId: string;
      stageName: string;
      step: number;
      field: string;
      component: FieldComponent;
      /** the one dataset subtracted (a component, never a magnitude) */
      dataset: string;
      /** the window stage's `_ids` blob */
      nodeIds: BlobRef;
    }
  | { ok: false; reason: string };

/** Two times are one step's when they agree to 1e-12 of their size. */
const sameTime = (a: number, b: number): boolean => Math.abs(a - b) <= 1e-12 * Math.max(1, Math.abs(a), Math.abs(b));

/**
 * VU10: the difference the state asks for. It is the window variant minus the
 * compare variant, at the stage and step shown, of one nodal component, joined
 * by node id. It is refused, with the reason, on a User Combination (a
 * combination across variants is refused: ADR 0130 A7, ADR 0132 D8), when the
 * two results do not state one mesh (`fem_hash`), when the compare set has no
 * such stage, step time or dataset, and for an element field or a magnitude.
 */
export function differencePlanOf(s: State): DifferencePlan | null {
  const v = s.variants;
  if (!v.difference || s.visibility.colourBy !== "contour") return null;
  const c = v.compare;
  if (c?.status !== "open") return { ok: false, reason: "no compare set is open" };
  const at = s.phase.at;
  if (at?.kind === "combination") {
    return { ok: false, reason: `a User Combination is of the window variant's own states, so a combination across variants is refused: ${quoted(at.name)} is not subtracted from ${quoted(c.label)}` };
  }
  // VU16: so is a user result, of the window variant's own .user.h5.
  if (s.contour.source === "user") return { ok: false, reason: "a user result is of the window variant's own file, so it is not subtracted across variants" };
  if (!s.results || resultsPairing(s).state !== "paired") return { ok: false, reason: "no results file pairs with this model, so there is nothing to subtract from" };
  if (at?.kind !== "results") return { ok: false, reason: "a difference is of a results step: choose results in the phase bar" };
  const st = s.results.stages[at.stage];
  if (!st) return { ok: false, reason: `results stage ${at.stage} is not in the file` };
  const mine = s.results.lineage?.femHash ?? null;
  if (mine === null || c.femHash === null || mine !== c.femHash) {
    return { ok: false, reason: `the two variants' results do not state one mesh (fem_hash ${mine ?? "not stamped"} and ${c.femHash ?? "not stamped"}), so their nodes are not subtracted` };
  }
  const label = st.name || st.id;
  const other = c.stages.find((x) => x.id === st.id);
  if (!other) return { ok: false, reason: `the compare variant ${quoted(c.label)} has no stage ${quoted(st.id)}` };
  // W4d #2843: the two stages are one program stage by their program names; a display name is a label only.
  if (other.programName !== st.programName) {
    return { ok: false, reason: `stage ${quoted(st.id)} is program stage ${quoted(st.programName)} here and ${quoted(other.programName)} in ${quoted(c.label)}` };
  }
  const k = at.step;
  const t = st.time[k];
  const u = other.time[k];
  if (t === undefined || u === undefined) return { ok: false, reason: `the compare variant ${quoted(c.label)} has no step ${k} of stage ${quoted(label)}` };
  if (!sameTime(t, u)) return { ok: false, reason: `step ${k} of stage ${quoted(label)} is at time ${t} here and ${u} in ${quoted(c.label)}` };
  const pick = s.contour;
  if (pick.source !== "nodal") return { ok: false, reason: "a difference is of a nodal component; an element field is not subtracted" };
  if (pick.field === null || pick.component === null) return { ok: false, reason: "pick a field" };
  const hit = componentOf(st, pick.field, pick.component);
  if (!hit) return { ok: false, reason: `stage ${label} has no ${pick.field} ${componentName(pick.component)}` };
  if (hit.component.magnitude || hit.component.datasets.length !== 1) return { ok: false, reason: "a difference is of one component; a magnitude is not subtracted" };
  const dataset = hit.component.datasets[0]!;
  if (!other.nodal.includes(dataset)) return { ok: false, reason: `the compare variant ${quoted(c.label)} records no ${dataset} in stage ${quoted(label)}` };
  if (!st.nodeIds) return { ok: false, reason: `the node ids of stage ${label} are not loaded` };
  const study = v.study;
  const windowRow = study?.rows.find((r) => r.index === study.active);
  const window = windowRow?.label ?? baseName(s.artifacts.model?.path ?? s.results.path);
  return {
    ok: true,
    key: JSON.stringify([s.results.path, pick.reads, c.results, c.index, st.id, k, dataset]),
    window,
    compare: c.label,
    row: { index: c.index, label: c.label },
    stageId: st.id,
    stageName: label,
    step: k,
    field: pick.field,
    component: hit.component,
    dataset,
    nodeIds: st.nodeIds,
  };
}

/**
 * VU10: the study's row labelled `label`, as a spec's `compare` names it
 * (spec/compile.ts `VariantOf`), and whether it is the compare set already;
 * refused when no study is open, no passing row has the label, or it is the
 * window set (INV-6).
 */
export function variantRowOf(s: State, label: string): { ok: true; row: { index: number; label: string }; open: boolean } | { ok: false; reason: string } {
  const study = s.variants.study;
  if (!study) return { ok: false, reason: `no variants manifest is open, so there is no variant ${quoted(label)}` };
  const row = study.rows.find((r) => r.label === label);
  if (!row) {
    const refused = study.refused.find((r) => r.label === label);
    return { ok: false, reason: refused ? `variant ${quoted(label)} is refused (${refused.code}: ${refused.reason})` : `the manifest has no variant ${quoted(label)}; its variants are ${study.rows.map((r) => quoted(r.label)).join(", ") || "none"}` };
  }
  if (study.active === row.index) return { ok: false, reason: `variant ${quoted(label)} is the window set; a compare set is another variant` };
  const c = s.variants.compare;
  return { ok: true, row: { index: row.index, label: row.label }, open: c !== null && c.status !== "failed" && c.index === row.index && c.label === row.label };
}

// -- VU19: the compare set's user results (ADR 0132 D9.5) ----------------------------

/**
 * The compare set's user result `name`, as the compare set's own `.user.h5`
 * lists it with A6's verdict against the compare set's own model and results
 * (main's `compare:userRead`), or why there is none. Only a state-free
 * `ON_NODES` entry can be drawn; staleness is judged by the caller, so a stale
 * entry is picked and refused with its reason, never silently dropped.
 */
export function compareUserPickOf(s: State, name: string): { ok: true; entry: UserResult; label: string } | { ok: false; reason: string } {
  const c = s.variants.compare;
  if (c?.status !== "open") return { ok: false, reason: "no compare set is open" };
  const u = s.variants.compareUser;
  const of = `the compare variant ${quoted(c.label)}`;
  if (u === null || u.status === "reading") return { ok: false, reason: `the user file of ${of} is being read` };
  if (u.status === "none") return { ok: false, reason: `${of} has no .user.h5 (${baseName(u.path)})` };
  if (u.status === "failed") return { ok: false, reason: `the user file of ${of} is refused: ${u.error}` };
  const file = baseName(u.path);
  const r = u.info.results;
  if (r === null) return { ok: false, reason: `${file} of ${of} holds no /results entry, so it has no user result ${quoted(name)}` };
  if (!r.ok) return { ok: false, reason: `/results of ${file} of ${of} is refused: ${r.reason}` };
  const entry = r.items.find((x) => x.name === name);
  if (!entry) {
    const why = r.refused.find((x) => x.name === name);
    // VF2-d (#2956): a spec names the entry, so an unknown one lists the entries the file offers.
    const offers = r.items.map((x) => quoted(x.name)).join(", ") || "none";
    return { ok: false, reason: why ? `user result ${quoted(name)} of ${of} is refused: ${why.reason} (${why.detail})` : `${file} of ${of} lists no user result ${quoted(name)}; its user results are ${offers}` };
  }
  if (entry.target !== "nodes") return { ok: false, reason: `user result ${quoted(name)} of ${of} is on ${entry.target}; this app draws a user result on nodes only` };
  if (entry.perState) return { ok: false, reason: `user result ${quoted(name)} of ${of} is per state; this app draws a state-free one only` };
  return { ok: true, entry, label: c.label };
}

/**
 * Whether the compare set's values can be placed on the window's mesh: only
 * when the compare set's model (main's `compare:model`) and the window's model
 * state one mesh by `fem_hash`, so a node id names one node on both. Two meshes
 * that do not pair are refused with the reason, never interpolated.
 */
export function compareMeshOf(s: State): { ok: true } | { ok: false; reading: boolean; reason: string } {
  const c = s.variants.compare;
  if (c?.status !== "open") return { ok: false, reading: false, reason: "no compare set is open" };
  const m = s.variants.compareModel;
  if (m === null || m.status === "reading") return { ok: false, reading: true, reason: `the model of the compare variant ${quoted(c.label)} is being read` };
  if (m.status === "failed") return { ok: false, reading: false, reason: `the model of the compare variant ${quoted(c.label)} is refused: ${m.reason}` };
  const mine = s.lineage?.femHash ?? null;
  if (mine === null) return { ok: false, reading: false, reason: `the window's model stamps no fem_hash, so the nodes of ${quoted(c.label)} cannot be placed on it` };
  if (mine !== m.femHash) {
    return { ok: false, reading: false, reason: `the two variants' models are not one mesh (fem_hash ${mine} here, ${m.femHash} in ${quoted(c.label)}), so its values are not placed on this mesh; nodes are never interpolated` };
  }
  return { ok: true };
}

/**
 * What the app reads for the compare user result shown, or null when nothing
 * is to be read: not colouring by a contour, nothing picked, the difference on,
 * the two meshes not one, a pick the file cannot give, or a stale entry (A6 by
 * its own verdict: refused, never read). `key` names the read: the compare row,
 * its user file, the entry and the component.
 */
export function compareUserRequestOf(s: State): { key: string; name: string; component: string } | null {
  const v = s.variants;
  const pick = v.shown;
  if (s.visibility.colourBy !== "contour" || pick === null || v.difference) return null;
  if (!compareMeshOf(s).ok) return null;
  const p = compareUserPickOf(s, pick.name);
  if (!p.ok || p.entry.stale.stale || !p.entry.components.includes(pick.component)) return null;
  const c = v.compare as Extract<NonNullable<typeof v.compare>, { status: "open" }>;
  const u = v.compareUser as Extract<NonNullable<typeof v.compareUser>, { status: "ready" }>;
  return { key: JSON.stringify(["compare", c.index, c.label, u.path, pick.name, pick.component]), name: pick.name, component: pick.component };
}

/**
 * The display string of compare variant `variant`'s user result `entry`, as
 * the legend, the banner, a still's scale and the manifest's `user.name` show
 * it. It can equal a window entry of that literal name, so it is never read
 * back as a name: the manifest states `user.compare` apart (VF2-d, #2956).
 */
export function compareUserName(variant: string, entry: string): string {
  return `${variant}: ${entry}`;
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
