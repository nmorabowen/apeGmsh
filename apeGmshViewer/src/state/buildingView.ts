// The building view (ADR 0143 D3, D6; S3): what the Building card chooses
// and the cut it makes. Pure: state/reduce.ts calls `reduceBuildingView` for
// the card's events and `clipForBuilding` when a model loads.
//
// A view is a story (a band between two levels), a plan (a slab about a
// level), an elevation (a slab about a grid line) or a story on a grid line
// (a box, the band ∩ the slab). The card's clicks compose with the view shown
// by the design brief's §3.5.4 table (`composeView`); keys and Spotlight (S5)
// send the same `chooseBuildingView` event. The reducer builds the view's one
// cut over the registration's reference planes (state/clip.ts builders) and
// checks it before it stores it: a part the registration does not have, a
// view past the plane budget, or a kernel with an unknown or duplicated
// reference is refused with a notice, and the view shown stays.
//
// Amendment 2's slab depth: a plan's t is a quarter of the smaller story
// height next to its level; an elevation's a quarter of the spacing to the
// nearest parallel line of its family; 1 % of the model's diagonal when there
// is neither. A nudge (Depth, Offset, Other side) belongs to its slab: it is
// kept while the view keeps the same level's or grid line's slab, and goes
// back to the default when the slab changes.

import type { BuildingGridLine } from "../model/types.ts";
import { activeCount, bandCut, boxCut, gridPlane, kernelProblem, levelPlane, MAX_ACTIVE_PLANES, slabCut } from "./clip.ts";
import type { BuildingState } from "./types/building.ts";
import type { BuildingPart, BuildingView, ClipState, Cut, Event, ReferencePlane } from "./types.ts";

export type BuildingViewEvent = Extract<Event, { type: "chooseBuildingView" | "clearBuildingView" | "setBuildingDepth" | "setBuildingOffset" | "setBuildingOtherSide" | "setShowGrid" }>;

type Ready = Extract<BuildingState, { status: "ready" }>;

/** The parts of a view, without its nudge. */
export interface ViewParts {
  story: number | null;
  plan: string | null;
  grid: string | null;
}

/** The fraction of a story height (a plan) or a line spacing (an elevation) the default slab half-thickness is (Amendment 2). */
export const DEPTH_FRACTION = 0.25;
/** The default half-thickness as a fraction of the model's diagonal, for a slab with no neighbour to measure (Amendment 2). */
export const DEPTH_DIAGONAL_FRACTION = 0.01;

const parts = (story: number | null, plan: string | null, grid: string | null): ViewParts | null =>
  story === null && plan === null && grid === null ? null : { story, plan, grid };

/**
 * The design brief's §3.5.4 table: the view after a click on `part` with
 * `cur` shown. Clicking the selected part again removes it (once from a
 * single view, once per part from a box); a plan never combines.
 */
export function composeView(cur: ViewParts | null, part: BuildingPart): ViewParts | null {
  const story = cur?.story ?? null, plan = cur?.plan ?? null, grid = cur?.grid ?? null;
  switch (part.kind) {
    case "story":
      // story i again: none, or a box's elevation; another story replaces it, a plan, or boxes an elevation.
      return story === part.index ? parts(null, null, grid) : parts(part.index, null, grid);
    case "plan":
      return plan === part.level ? null : parts(null, part.level, null);
    case "grid":
      // g again: none, or a box's story; another line replaces it, a plan, or boxes a story.
      return grid === part.name ? parts(story, null, null) : parts(story, null, part.name);
    default: {
      const unknown: never = part;
      throw new Error(`composeView: unknown part ${JSON.stringify(unknown)}`);
    }
  }
}

/** The registration's reference planes: each level (normal up), then each grid line (normal up × (p1 − p0)). */
export function buildingReferences(b: Ready): ReferencePlane[] {
  const reg = b.registration;
  return [
    ...reg.levels.map((l) => levelPlane(l.name, l.elevation)),
    ...reg.grids.map((g) => gridPlane(g.name, [g.p0[0], g.p0[1], 0], [g.p1[0], g.p1[1], 0])),
  ];
}

const refOf = (refs: readonly ReferencePlane[], id: string): ReferencePlane => {
  const r = refs.find((x) => x.id === id);
  if (!r) throw new Error(`building view: no reference plane ${JSON.stringify(id)}`);
  return r;
};

/** The cut of `view` over `refs` (the registration's). Its id names the view: `story:3`, `plan:L2`, `elevation:C`, `box:3:C`. */
export function cutOfView(view: BuildingView, b: Ready, refs: readonly ReferencePlane[]): Cut {
  const slab = (id: string, ref: string) => {
    if (view.depth === null) throw new Error(`building view ${id}: a slab with no depth`);
    return slabCut(id, refOf(refs, ref), view.depth, view.offset);
  };
  const band = (i: number) => {
    const st = b.stories[i - 1];
    if (!st) throw new Error(`building view: no story ${i}`);
    return bandCut(`story:${i}`, refOf(refs, `level:${st.bottom.name}`), refOf(refs, `level:${st.top.name}`), b.registration.tol);
  };
  if (view.plan !== null) return slab(`plan:${view.plan}`, `level:${view.plan}`);
  if (view.story !== null && view.grid !== null) return boxCut(`box:${view.story}:${view.grid}`, band(view.story), slab(`elevation:${view.grid}`, `grid:${view.grid}`));
  if (view.story !== null) return band(view.story);
  if (view.grid !== null) return slab(`elevation:${view.grid}`, `grid:${view.grid}`);
  throw new Error("building view: a view with no part");
}

/** Why `p` is not a part of the registration, or null. */
function partProblem(b: Ready, p: ViewParts): string | null {
  if (p.story !== null && !(Number.isInteger(p.story) && p.story >= 1 && p.story <= b.stories.length)) {
    return b.stories.length ? `There is no story ${String(p.story)}: the registration has stories 1 to ${b.stories.length}.` : `There is no story ${String(p.story)}: the registration has fewer than two levels.`;
  }
  if (p.plan !== null && !b.registration.levels.some((l) => l.name === p.plan)) return `There is no level ${JSON.stringify(p.plan)} in the registration.`;
  if (p.grid !== null && !b.registration.grids.some((g) => g.name === p.grid)) return `There is no grid line ${JSON.stringify(p.grid)} in the registration.`;
  if (p.plan !== null && (p.story !== null || p.grid !== null)) return "A plan does not combine with a story or a grid line.";
  return null;
}

/** The line's normal and offset (`gridPlane`'s), in plan. */
function lineNormal(g: BuildingGridLine): { n: [number, number]; o: number } {
  const dx = g.p1[0] - g.p0[0], dy = g.p1[1] - g.p0[1];
  const m = Math.hypot(dx, dy);
  const n: [number, number] = [-dy / m, dx / m];
  return { n, o: n[0] * g.p0[0] + n[1] * g.p0[1] };
}

/** Two plan directions are parallel when their unit normals agree to this (about 0.08 degrees). */
const PARALLEL = 1 - 1e-6;

/**
 * Amendment 2's default half-thickness of the slab about `p.plan` or
 * `p.grid`; null for a view with no slab, and for a slab that needs the
 * model's diagonal when there is none (`diag` null).
 */
export function defaultDepth(b: Ready, p: ViewParts, diag: number | null): number | null {
  const fallback = diag !== null && diag > 0 ? DEPTH_DIAGONAL_FRACTION * diag : null;
  if (p.plan !== null) {
    const lv = b.registration.levels;
    const k = lv.findIndex((l) => l.name === p.plan);
    const heights = [k > 0 ? lv[k]!.elevation - lv[k - 1]!.elevation : Infinity, k + 1 < lv.length ? lv[k + 1]!.elevation - lv[k]!.elevation : Infinity];
    const h = Math.min(...heights);
    return Number.isFinite(h) ? DEPTH_FRACTION * h : fallback;
  }
  if (p.grid !== null) {
    const line = b.registration.grids.find((g) => g.name === p.grid)!;
    const a = lineNormal(line);
    let s = Infinity;
    for (const g of b.registration.grids) {
      if (g === line || g.family !== line.family) continue;
      const m = lineNormal(g);
      const c = a.n[0] * m.n[0] + a.n[1] * m.n[1];
      if (Math.abs(c) < PARALLEL) continue;
      const d = Math.abs(a.o - Math.sign(c) * m.o);
      if (d > b.registration.tol) s = Math.min(s, d);
    }
    return Number.isFinite(s) ? DEPTH_FRACTION * s : fallback;
  }
  return null;
}

const refuse = (c: ClipState, notice: string): ClipState => (c.notice === notice ? c : { ...c, notice });

/** `c` showing `view`: its references and its cut, checked against the budget and the kernel; a refusal keeps `c` and says why. */
function show(c: ClipState, view: BuildingView | null, b: Ready): ClipState {
  if (view === null) return { ...c, view: null, cuts: [], notice: null };
  const refs = c.references.length ? c.references : buildingReferences(b);
  const cut = cutOfView(view, b, refs);
  const next: ClipState = { ...c, references: refs, view, cuts: [cut], notice: null };
  if (activeCount(next) > MAX_ACTIVE_PLANES) {
    const users = c.planes.filter((p) => p.active).length;
    return refuse(c, `This building view cuts with ${cut.planes.length} planes and ${users} section planes are cutting, past the ${MAX_ACTIVE_PLANES} the renderer guarantees: deactivate a section plane first.`);
  }
  const problem = kernelProblem(next);
  if (problem) return refuse(c, `The building view was refused: ${problem}.`);
  return next;
}

/**
 * The clip slice after a Building card event. `building` is the model's
 * registration; `diag` the model's diagonal (the default slab depth's
 * fallback), null with no mesh. Refusals keep the view and set the notice.
 */
export function reduceBuildingView(c: ClipState, e: BuildingViewEvent, building: BuildingState, diag: number | null): ClipState {
  switch (e.type) {
    case "setShowGrid":
      if (typeof e.on !== "boolean") throw new RangeError(`setShowGrid: ${JSON.stringify(e.on)}`);
      return c.showGrid === e.on ? c : { ...c, showGrid: e.on };
    case "clearBuildingView":
      return c.view === null ? c : { ...c, view: null, cuts: [], notice: null };
    case "chooseBuildingView": {
      if (building.status !== "ready") return refuse(c, "This model has no building registration: there is no story, plan or elevation to show.");
      const part = e.part;
      const asked: ViewParts = part.kind === "story" ? { story: part.index, plan: null, grid: null } : part.kind === "plan" ? { story: null, plan: part.level, grid: null } : { story: null, plan: null, grid: part.name };
      const bad = partProblem(building, asked);
      if (bad) return refuse(c, bad);
      const next = composeView(c.view, part);
      if (next === null) return show(c, null, building);
      const v = c.view;
      // A nudge belongs to its slab: kept while the same level's or line's slab stays.
      const sameSlab = v !== null && v.depth !== null && ((next.plan !== null && next.plan === v.plan) || (next.grid !== null && next.grid === v.grid));
      let depth: number | null = null;
      if (next.plan !== null || next.grid !== null) {
        depth = sameSlab ? v.depth : defaultDepth(building, next, diag);
        if (depth === null) return refuse(c, "The slab has no neighbour to size it by and no model is drawn: open the model first.");
      }
      return show(c, { ...next, depth, offset: sameSlab ? v.offset : 0, otherSide: sameSlab && next.grid !== null ? v.otherSide : false }, building);
    }
    case "setBuildingDepth": {
      const v = c.view;
      if (v === null || v.depth === null || building.status !== "ready") return refuse(c, "Only a plan or an elevation has a depth to set.");
      if (typeof e.depth !== "number" || !Number.isFinite(e.depth) || !(e.depth > 0)) return refuse(c, `A slab's depth must be a positive finite number; ${String(e.depth)} is not.`);
      return v.depth === e.depth ? c : show(c, { ...v, depth: e.depth }, building);
    }
    case "setBuildingOffset": {
      const v = c.view;
      if (v === null || v.depth === null || building.status !== "ready") return refuse(c, "Only a plan or an elevation has an offset to set.");
      if (typeof e.offset !== "number" || !Number.isFinite(e.offset)) return refuse(c, `A slab's offset must be a finite number; ${String(e.offset)} is not.`);
      return v.offset === e.offset ? c : show(c, { ...v, offset: e.offset }, building);
    }
    case "setBuildingOtherSide": {
      if (typeof e.on !== "boolean") throw new RangeError(`setBuildingOtherSide: ${JSON.stringify(e.on)}`);
      const v = c.view;
      if (v === null || v.grid === null) return refuse(c, "Only an elevation has another side.");
      return v.otherSide === e.on ? c : { ...c, view: { ...v, otherSide: e.on }, notice: null };
    }
    default: {
      const unknown: never = e;
      throw new Error(`reduceBuildingView: unknown event ${JSON.stringify(unknown)}`);
    }
  }
}

/**
 * The clip slice for a model just loaded with `building`: the registration's
 * reference planes, and the view shown kept (`keepView`, a re-read of the
 * same model) when the new registration still has its parts and the budget
 * still holds it, else the full model. The user's section planes stand.
 */
export function clipForBuilding(c: ClipState, building: BuildingState, keepView: boolean): ClipState {
  const out = loadedClip(c, building, keepView);
  // Nothing changed (a re-read of the same registration, or no registration before and after): the slice itself, as before S3.
  const key = (x: ClipState) => JSON.stringify([x.references, x.view, x.cuts, x.notice]);
  return key(out) === key(c) ? c : out;
}

function loadedClip(c: ClipState, building: BuildingState, keepView: boolean): ClipState {
  const refs = building.status === "ready" ? buildingReferences(building) : [];
  const base: ClipState = { ...c, references: refs, view: null, cuts: [] };
  const v = c.view;
  const problem = kernelProblem(base);
  // Never stored: a registration whose planes collide is shown as none, and says so.
  if (problem) return { ...base, references: [], notice: `The building registration's planes were not loaded: ${problem}.` };
  if (!keepView || v === null || building.status !== "ready") return base;
  const gone = partProblem(building, v);
  if (gone) return { ...base, notice: `The building view was cleared: ${gone}` };
  // A refusal (the budget, the kernel) shows the full model and says why.
  return show(base, v, building);
}

/** The where-you-are line (design brief §3.5.2): "Full model", "Story 3 · L2 → L3", "Plan L2", "Grid C, elevation", "Story 3 · Grid C, elevation". */
export function whereLine(view: BuildingView | null, building: BuildingState): string {
  if (view === null) return "Full model";
  if (view.plan !== null) return `Plan ${view.plan}`;
  const grid = view.grid === null ? null : `Grid ${view.grid}, elevation`;
  if (view.story === null) return grid!;
  if (grid !== null) return `Story ${view.story} · ${grid}`;
  const st = building.status === "ready" ? building.stories[view.story - 1] : undefined;
  return st ? `Story ${view.story} · ${st.bottom.name} → ${st.top.name}` : `Story ${view.story}`;
}
