// Section planes (V4e1, #1834): the store's side of ADR 0083 Part 1. The
// plane records, their reducer (refusals are notices, never a changed
// plane), and the pure geometry the renderer and the pick filter share: the
// half-space each active plane keeps, whether a point is cut away, and the
// range the offset slider maps.
//
// A plane keeps the half-space its normal points into: `p` survives when
// `n·p - offset >= 0`; a flipped plane keeps the other half. Every active
// plane cuts (the kept region is the intersection of the kept halves), as
// ADR 0083's mapper clip planes do and three.js does by default.
//
// The Qt controller this mirrors is src/apeGmsh/viewers/core/_clip_planes.py
// (read-only context; nothing of it is imported). One deliberate difference:
// a zero normal is refused here, where Qt falls back to +X.
//
// V4e2 (#1903, ADR 0083 S2): the gizmo's own events. Its translate drag is
// `setClipOffset`, one per move; its rotate is `setClipPose`, one event that
// sets the normal and the offset together (Qt `set_pose`), so a rotate never
// shows a frame with the new normal and the old offset. Since ADR 0143 S1b
// the footer reads "Show traces" and the row's eye is "edit" (see above).
//
// V4e3 (#1904, ADR 0083 S3): the footer's "Contour on cut face" toggle,
// `setCutFace` (on by default): renderer/caps.ts fills each cut through a
// solid with a cap.
//
// ADR 0143 S1 (D3, the plane kernel): every cut comes from one source of
// planes. A reference plane has a source (`user`, `level`, `grid`); a cut
// (halfspace, band, slab, box) is a list of reference planes, each moved by
// an offset and keeping one side; the half-spaces of every active cut are the
// one list renderer/clip.ts stamps, the pick filter tests and the caps slice.
// A section plane is the `user` reference of its own halfspace cut, so its
// record (and every persisted form of it) is unchanged. Building cuts are a
// collection of their own (`cuts`, over `references`). The cap stays one
// budget over both: a building cut's planes take from the same
// MAX_ACTIVE_PLANES, never a user plane's slot (D4).
//
// ADR 0143 S3: the level and grid planes and the band, slab and box builders
// below are the Building card's (state/buildingView.ts builds a view's cut
// with them). `kernelProblem` is the kernel's check, run by every reducer that
// writes `references` or `cuts`: a state it refuses is never stored, so
// `halfSpacesOf`, which the renderer calls every frame, never meets an
// unknown or a duplicated reference.
//
// ADR 0143 S1b (D5, Amendment 2): a plane's `gizmo` flag is its "edit" state
// in the Section planes card, and it is exclusive: the reducer keeps at most
// one plane in edit. A new plane enters edit; turning one on turns the others
// off. The field keeps its name, so no persisted form changes.
//
// The three.js form of one kept half-space was called `Cut` before the
// kernel; it is `HalfSpace` now, because `Cut` is the ADR's word for the
// object a user or a building view makes, and a cut is several half-spaces.

import type { ClipPlane, ClipState, Cut, CutPlane, Event, ReferencePlane } from "./types.ts";

export type Vec3 = readonly [number, number, number];

/** The most planes that may cut at once: the WebGL/OpenGL guaranteed minimum of user clip distances (ADR 0083 C-LIMIT). */
export const MAX_ACTIVE_PLANES = 6;

export const initialClip: ClipState = { planes: [], references: [], cuts: [], view: null, showGrid: false, applyCuts: true, showGizmos: true, cutFace: true, seq: 0, notice: null };

/** The clip events, the reducer's own slice of the event union. */
export type ClipEvent = Extract<Event, { type: "addClipPlane" | "removeClipPlane" | "setClipActive" | "setClipFlipped" | "setClipOffset" | "setClipNormal" | "setApplyCuts" | "setClipPose" | "setShowGizmos" | "setClipGizmo" | "setCutFace" }>;

export const LIMIT_NOTICE = `${MAX_ACTIVE_PLANES} section planes are cutting already, the most the renderer guarantees: deactivate one first.`;

/** The refusal at the budget: LIMIT_NOTICE while only section planes cut, else one that names the building view's share (D4: one budget). */
function limitNotice(c: ClipState): string {
  const building = buildingPlaneCount(c);
  if (building === 0) return LIMIT_NOTICE;
  return `${MAX_ACTIVE_PLANES} planes are cutting already, ${building} of them the building view's, the most the renderer guarantees: deactivate a section plane or clear the building view first.`;
}

/** `v` as a unit vector; null when it has no direction (zero, too short to normalise, or not three finite numbers). */
export function unitNormal(v: readonly number[]): Vec3 | null {
  if (v.length !== 3 || !v.every((x) => typeof x === "number" && Number.isFinite(x))) return null;
  const [x, y, z] = v as [number, number, number];
  const m = Math.hypot(x, y, z);
  if (!(m > 1e-12) || !Number.isFinite(m)) return null;
  return [x / m, y / m, z / m];
}

const dot = (a: readonly number[], b: readonly number[]): number => a[0]! * b[0]! + a[1]! * b[1]! + a[2]! * b[2]!;

/** The planes of every building cut: they cut while listed, so each counts against the budget. */
const buildingPlaneCount = (c: ClipState): number => c.cuts.reduce((n, k) => n + k.planes.length, 0);

/** The planes that count against MAX_ACTIVE_PLANES: the active section planes and every building cut's planes (D4, one budget). */
export const activeCount = (c: ClipState): number => c.planes.filter((p) => p.active).length + buildingPlaneCount(c);


/** The orientation chip a normal lights: an axis when it is exactly +X, +Y or +Z, else custom. */
export function orientationOf(normal: Vec3): "x" | "y" | "z" | "custom" {
  const [x, y, z] = normal;
  if (x === 1 && y === 0 && z === 0) return "x";
  if (x === 0 && y === 1 && z === 0) return "y";
  if (x === 0 && y === 0 && z === 1) return "z";
  return "custom";
}

/** One half-space a cut keeps: a point `p` survives when `n·p + constant >= 0` (three.js `Plane` form). */
export interface HalfSpace {
  normal: Vec3;
  constant: number;
}

// ---- the plane kernel (ADR 0143 D3) ----------------------------------------------

/** A section plane as a reference plane: the `user` source, the same normal and offset. */
export function userReference(p: ClipPlane): ReferencePlane {
  return { id: p.id, source: "user", name: p.id, normal: p.normal, offset: p.offset };
}

/** A section plane as a cut: a halfspace of its own reference, flipped to keep the other side. */
export function userCut(p: ClipPlane): Cut {
  return { id: p.id, kind: "halfspace", planes: [{ ref: p.id, offset: 0, side: p.flipped ? -1 : 1 }] };
}

/** The half-space one plane of a cut keeps: `side · (n·x - (ref.offset + offset)) >= 0`. */
function halfSpaceOf(ref: ReferencePlane, cp: CutPlane): HalfSpace {
  // A zero offset adds nothing: `-0 + 0` would turn a section plane's -0 into +0.
  const at = cp.offset === 0 ? ref.offset : ref.offset + cp.offset;
  if (cp.side === 1) return { normal: ref.normal, constant: -at };
  if (cp.side === -1) return { normal: [-ref.normal[0], -ref.normal[1], -ref.normal[2]], constant: at };
  throw new RangeError(`halfSpaceOf: side ${JSON.stringify(cp.side)} is neither 1 nor -1`);
}

/** The half-spaces of one cut, its references looked up by id; an unknown reference raises (never a silently skipped plane). */
function cutHalfSpaces(cut: Cut, refs: ReadonlyMap<string, ReferencePlane>): HalfSpace[] {
  return cut.planes.map((cp) => {
    const ref = refs.get(cp.ref);
    if (!ref) throw new Error(`cut ${JSON.stringify(cut.id)}: no reference plane ${JSON.stringify(cp.ref)}`);
    return halfSpaceOf(ref, cp);
  });
}

/** The cuts that cut now, while "Apply cuts" is on: each active section plane's halfspace, then every building cut. */
export function activeCuts(c: ClipState): Cut[] {
  return c.applyCuts ? [...c.planes.filter((p) => p.active).map(userCut), ...c.cuts] : [];
}

/** The reference planes by id: the section planes (`user`) and the building ones. */
function referencesOf(c: ClipState): Map<string, ReferencePlane> {
  const refs = new Map<string, ReferencePlane>();
  for (const r of [...c.planes.map(userReference), ...c.references]) {
    if (refs.has(r.id)) throw new Error(`clip: two reference planes are ${JSON.stringify(r.id)}`);
    refs.set(r.id, r);
  }
  return refs;
}

/** The half-spaces that cut now, the list the renderer stamps (in order: section planes, then building cuts); none with "Apply cuts" off. */
export function halfSpacesOf(c: ClipState): HalfSpace[] {
  const cuts = activeCuts(c);
  if (!cuts.length) return [];
  const refs = referencesOf(c);
  return cuts.flatMap((k) => cutHalfSpaces(k, refs));
}

/**
 * `halfSpacesOf` split by who caps them (renderer/caps.ts): the section
 * planes' half-spaces are capped, the building cuts' are not (ADR 0143
 * Amendment 2: caps on building cuts are off), and every one trims the caps.
 * `capped` then `uncapped` is `halfSpacesOf` in order.
 */
export function capHalfSpacesOf(c: ClipState): { capped: HalfSpace[]; uncapped: HalfSpace[] } {
  if (!c.applyCuts) return { capped: [], uncapped: [] };
  const refs = referencesOf(c);
  return {
    capped: c.planes.filter((p) => p.active).flatMap((p) => cutHalfSpaces(userCut(p), refs)),
    uncapped: c.cuts.flatMap((k) => cutHalfSpaces(k, refs)),
  };
}

/**
 * Why `c`'s kernel cannot be stamped, or null when it can: two reference
 * planes with one id, or a cut plane naming no reference. The reducers that
 * write `references` or `cuts` refuse a state with a problem (S3 review: the
 * render path must never be where a bad event is found).
 */
export function kernelProblem(c: ClipState): string | null {
  const ids = new Set<string>();
  for (const r of [...c.planes.map(userReference), ...c.references]) {
    if (ids.has(r.id)) return `two reference planes are ${JSON.stringify(r.id)}`;
    ids.add(r.id);
  }
  for (const k of c.cuts) {
    for (const cp of k.planes) if (!ids.has(cp.ref)) return `cut ${JSON.stringify(k.id)} names no reference plane ${JSON.stringify(cp.ref)}`;
  }
  return null;
}

// ---- building planes and cuts (ADR 0143 D3; S3 builds them for the Building card) ----

const finite = (x: unknown): x is number => typeof x === "number" && Number.isFinite(x);

/** A level as a reference plane: normal `up`, through the point at `elevation` along it (D2: `up` defaults to +z). */
export function levelPlane(name: string, elevation: number, up: readonly number[] = [0, 0, 1]): ReferencePlane {
  const n = unitNormal(up);
  if (!n) throw new RangeError(`level ${JSON.stringify(name)}: up ${JSON.stringify(up)} has no direction`);
  if (!finite(elevation)) throw new RangeError(`level ${JSON.stringify(name)}: elevation ${String(elevation)} is not a finite number`);
  return { id: `level:${name}`, source: "level", name, normal: n, offset: elevation };
}

/** A grid line (the plan segment p0 → p1, at any angle) as a reference plane: normal `up × (p1 − p0)`, through p0. */
export function gridPlane(name: string, p0: Vec3, p1: Vec3, up: readonly number[] = [0, 0, 1]): ReferencePlane {
  const u = unitNormal(up);
  if (!u) throw new RangeError(`grid ${JSON.stringify(name)}: up ${JSON.stringify(up)} has no direction`);
  const d = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
  const n = unitNormal([u[1] * d[2]! - u[2] * d[1]!, u[2] * d[0]! - u[0] * d[2]!, u[0] * d[1]! - u[1] * d[0]!]);
  if (!n) throw new RangeError(`grid ${JSON.stringify(name)}: ${JSON.stringify(p0)} → ${JSON.stringify(p1)} spans no plan direction`);
  return { id: `grid:${name}`, source: "grid", name, normal: n, offset: dot(n, p0) };
}

const sameNormal = (a: ReferencePlane, b: ReferencePlane): boolean => a.normal.every((x, k) => x === b.normal[k]);

/**
 * A story band: what lies above `lower` and up to `upper`, both planes raised
 * by `tol` (design brief §3.2, `building.py`'s free-body rule): the story
 * holds the slab and beams in its top level's plane, not those in its bottom
 * level's. `lower` lies below `upper` on the same `up`.
 */
export function bandCut(id: string, lower: ReferencePlane, upper: ReferencePlane, tol: number): Cut {
  if (lower.source !== "level" || upper.source !== "level") throw new RangeError(`band ${JSON.stringify(id)}: a band is two levels, not ${lower.source} and ${upper.source}`);
  if (!sameNormal(lower, upper)) throw new RangeError(`band ${JSON.stringify(id)}: ${lower.id} and ${upper.id} have different up directions`);
  if (!(lower.offset < upper.offset)) throw new RangeError(`band ${JSON.stringify(id)}: ${lower.id} (${lower.offset}) is not below ${upper.id} (${upper.offset})`);
  if (!finite(tol) || !(tol > 0)) throw new RangeError(`band ${JSON.stringify(id)}: tolerance ${String(tol)} is not a positive finite number`);
  return { id, kind: "band", planes: [{ ref: lower.id, offset: tol, side: 1 }, { ref: upper.id, offset: tol, side: -1 }] };
}

/**
 * A slab: what lies within `t` of a level (a plan) or a grid line (an
 * elevation), its centre moved `offset` along the normal (the nudge row):
 * `ref.offset + offset - t <= n·x <= ref.offset + offset + t`.
 */
export function slabCut(id: string, ref: ReferencePlane, t: number, offset = 0): Cut {
  if (ref.source !== "level" && ref.source !== "grid") throw new RangeError(`slab ${JSON.stringify(id)}: a slab is about a level or a grid line, not a ${ref.source} plane`);
  if (!finite(t) || !(t > 0)) throw new RangeError(`slab ${JSON.stringify(id)}: thickness ${String(t)} is not a positive finite number`);
  if (!finite(offset)) throw new RangeError(`slab ${JSON.stringify(id)}: offset ${String(offset)} is not a finite number`);
  return { id, kind: "slab", planes: [{ ref: ref.id, offset: offset - t, side: 1 }, { ref: ref.id, offset: offset + t, side: -1 }] };
}

/** A box: a band intersected with one or two slabs (story 3 on grid C), up to six planes; the band's planes first. */
export function boxCut(id: string, band: Cut, ...slabs: Cut[]): Cut {
  if (band.kind !== "band") throw new RangeError(`box ${JSON.stringify(id)}: its first cut must be a band, not a ${band.kind}`);
  if (slabs.length < 1 || slabs.length > 2) throw new RangeError(`box ${JSON.stringify(id)}: a box takes one or two slabs, not ${slabs.length}`);
  for (const k of slabs) if (k.kind !== "slab") throw new RangeError(`box ${JSON.stringify(id)}: ${JSON.stringify(k.id)} is a ${k.kind}, not a slab`);
  return { id, kind: "box", planes: [...band.planes, ...slabs.flatMap((k) => k.planes)] };
}

/**
 * Whether `p` is on the discarded side of any cut (ADR 0083 C-PICK): a
 * signed distance below `-tol`. `tol` keeps a hit that lands on the cut face
 * from being rejected by floating-point noise.
 */
export function isClipped(cuts: readonly HalfSpace[], p: readonly number[], tol = 0): boolean {
  for (const c of cuts) if (dot(c.normal, p) + c.constant < -tol) return true;
  return false;
}

/** An axis-aligned box. */
export interface Box {
  lo: Vec3;
  hi: Vec3;
}

/** The box of every xyz triple in `arrays`; null when there is none. */
export function boxOf(...arrays: readonly Float32Array[]): Box | null {
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (const a of arrays) {
    for (let i = 0; i + 2 < a.length; i += 3) {
      for (let k = 0; k < 3; k++) {
        const v = a[i + k]!;
        if (v < lo[k]!) lo[k] = v;
        if (v > hi[k]!) hi[k] = v;
      }
    }
  }
  if (!(lo[0]! <= hi[0]!)) return null;
  return { lo: lo as unknown as Vec3, hi: hi as unknown as Vec3 };
}

/**
 * The offsets a plane of this normal sweeps across `box` (the offset
 * slider's range, ADR 0083 Part 4): the box's centre along the normal, plus
 * and minus its half-extent projected on it. A box flat along the normal
 * gets a tiny span, so the slider still moves.
 */
export function offsetRange(normal: Vec3, box: Box): { min: number; max: number } {
  const c = [0, 1, 2].map((k) => (box.lo[k]! + box.hi[k]!) / 2);
  const h = [0, 1, 2].map((k) => (box.hi[k]! - box.lo[k]!) / 2);
  const mid = dot(normal, c);
  const half = Math.abs(normal[0]) * h[0]! + Math.abs(normal[1]) * h[1]! + Math.abs(normal[2]) * h[2]!;
  const span = Math.max(half, 1e-9 * Math.max(1, Math.abs(mid)));
  return { min: mid - span, max: mid + span };
}

function planeOf(c: ClipState, id: string, who: string): ClipPlane {
  const p = c.planes.find((q) => q.id === id);
  if (!p) throw new Error(`${who}: no section plane ${JSON.stringify(id)}`);
  return p;
}

const refuse = (c: ClipState, notice: string): ClipState => (c.notice === notice ? c : { ...c, notice });
const accept = (c: ClipState, planes: readonly ClipPlane[], extra: Partial<ClipState> = {}): ClipState => ({ ...c, ...extra, planes, notice: null });
const replace = (c: ClipState, id: string, patch: Partial<ClipPlane>): ClipState => accept(c, c.planes.map((p) => (p.id === id ? { ...p, ...patch } : p)));

/**
 * The clip slice's reducer. `center` is the reference mesh centre (the
 * loader's bounds of every node, undeformed): a new plane passes through it,
 * and a new normal keeps the plane through the point of the old plane
 * nearest it. Refusals (a plane past the budget, which building cuts share,
 * a zero or non-finite normal, a non-finite offset) leave every plane as it was and set the notice; an
 * unknown plane id is a programming error and raises.
 */
export function reduceClip(c: ClipState, e: ClipEvent, center: Vec3): ClipState {
  switch (e.type) {
    case "addClipPlane": {
      const n = unitNormal(e.normal);
      if (!n) return refuse(c, `A section plane needs a direction: ${JSON.stringify(e.normal)} has none.`);
      const active = activeCount(c) < MAX_ACTIVE_PLANES;
      const notice = limitNotice(c);
      const seq = c.seq + 1;
      const plane: ClipPlane = { id: `plane-${seq}`, normal: n, offset: dot(n, center), flipped: false, active, gizmo: true };
      // Created inactive past the limit: the plane exists, ready to swap in for one of the six (the Qt behaviour).
      // ADR 0143 S1b: a new plane enters edit, the one plane in edit.
      const next = accept(c, [...c.planes.map((p) => (p.gizmo ? { ...p, gizmo: false } : p)), plane], { seq });
      return active ? next : { ...next, notice };
    }
    case "removeClipPlane":
      planeOf(c, e.id, "removeClipPlane");
      return accept(c, c.planes.filter((p) => p.id !== e.id));
    case "setClipActive": {
      if (typeof e.active !== "boolean") throw new RangeError(`setClipActive: ${JSON.stringify(e.active)}`);
      const p = planeOf(c, e.id, "setClipActive");
      if (p.active === e.active) return c;
      if (e.active && activeCount(c) >= MAX_ACTIVE_PLANES) return refuse(c, limitNotice(c));
      return replace(c, e.id, { active: e.active });
    }
    case "setClipFlipped": {
      if (typeof e.flipped !== "boolean") throw new RangeError(`setClipFlipped: ${JSON.stringify(e.flipped)}`);
      const p = planeOf(c, e.id, "setClipFlipped");
      return p.flipped === e.flipped ? c : replace(c, e.id, { flipped: e.flipped });
    }
    case "setClipOffset": {
      const p = planeOf(c, e.id, "setClipOffset");
      if (typeof e.offset !== "number" || !Number.isFinite(e.offset)) return refuse(c, `A section plane offset must be a finite number; ${String(e.offset)} is not.`);
      return p.offset === e.offset && c.notice === null ? c : replace(c, e.id, { offset: e.offset });
    }
    case "setClipNormal": {
      const p = planeOf(c, e.id, "setClipNormal");
      const n = unitNormal(e.normal);
      if (!n) return refuse(c, `A section plane needs a direction: ${JSON.stringify(e.normal)} has none.`);
      // The point of the old plane nearest the centre stays on the new one (Qt `set_pose`).
      const d = dot(p.normal, center) - p.offset;
      const keep = [0, 1, 2].map((k) => center[k]! - d * p.normal[k]!);
      return replace(c, e.id, { normal: n, offset: dot(n, keep) });
    }
    case "setApplyCuts":
      if (typeof e.on !== "boolean") throw new RangeError(`setApplyCuts: ${JSON.stringify(e.on)}`);
      return c.applyCuts === e.on ? c : { ...c, applyCuts: e.on, notice: null };
    case "setClipPose": {
      const p = planeOf(c, e.id, "setClipPose");
      const raw = e.normal;
      const n = unitNormal(raw);
      if (!n) return refuse(c, `A section plane needs a direction: ${JSON.stringify(raw)} has none.`);
      if (typeof e.offset !== "number" || !Number.isFinite(e.offset)) return refuse(c, `A section plane offset must be a finite number; ${String(e.offset)} is not.`);
      // `normal · p = offset` scaled to the unit normal: the same plane, whatever length the normal came in.
      const offset = e.offset / Math.hypot(raw[0]!, raw[1]!, raw[2]!);
      if (!Number.isFinite(offset)) return refuse(c, `A section plane offset must be a finite number; ${String(offset)} is not.`);
      const same = p.normal.every((x, k) => x === n[k]) && p.offset === offset;
      return same && c.notice === null ? c : replace(c, e.id, { normal: n, offset });
    }
    case "setShowGizmos":
      if (typeof e.on !== "boolean") throw new RangeError(`setShowGizmos: ${JSON.stringify(e.on)}`);
      return c.showGizmos === e.on ? c : { ...c, showGizmos: e.on, notice: null };
    case "setCutFace":
      if (typeof e.on !== "boolean") throw new RangeError(`setCutFace: ${JSON.stringify(e.on)}`);
      return c.cutFace === e.on ? c : { ...c, cutFace: e.on, notice: null };
    case "setClipGizmo": {
      if (typeof e.visible !== "boolean") throw new RangeError(`setClipGizmo: ${JSON.stringify(e.visible)}`);
      const p = planeOf(c, e.id, "setClipGizmo");
      if (p.gizmo === e.visible) return c;
      // ADR 0143 S1b: edit is exclusive: turning it on for one plane turns it off for every other.
      if (!e.visible) return replace(c, e.id, { gizmo: false });
      return accept(c, c.planes.map((q) => (q.id === e.id ? { ...q, gizmo: true } : q.gizmo ? { ...q, gizmo: false } : q)));
    }
    default: {
      const unknown: never = e;
      throw new Error(`reduceClip: unknown event ${JSON.stringify(unknown)}`);
    }
  }
}
