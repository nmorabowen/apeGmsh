// The building view's camera (ADR 0143 D6, S3; design brief §4.2, §4.3).
//
// `buildingShot` is pure: the pose and projection a building view looks
// from, given the model's box and the free canvas. A story keeps the
// projection and heading and fits the band's box; a plan looks straight down
// in orthographic, e1 right and e2 up; an elevation (and a box) looks along
// the grid line's normal n = up × (p1 − p0) from its −n side, so p0 is on the
// left (Other side: from +n, p1 on the left). Plan and elevation fit their
// slab's box with an 8 % margin; a plan fits the grid lines' runs too, as far
// as PLAN_GRID_REACH of the box's plan diagonal past it, and keeps
// PLAN_LABEL_ROOM px past that for the bubbles (S4, review of #3396).
//
// `CameraTween` moves the camera there over 220 ms with a cubic ease-out:
// the target and distance interpolate linearly, the orientation slerps. It is
// instant when the viewport says so (the capture and measure harness, agent
// renders) and under `prefers-reduced-motion`, so a still never catches a
// frame in flight. Anything else that moves the camera mid-tween (a drag, a
// wheel, a `setCamera`) wins: the tween sees a pose it did not set and stops.

import * as THREE from "three";
import type { State } from "../state/store.ts";
import type { BuildingState, BuildingView, CameraPose, Vec3 } from "../state/types.ts";
import type { Box } from "../state/clip.ts";
import type { ProjectionMode } from "./navigation.ts";
import { OVERLAY } from "./buildingOverlay.ts";
import { fitDistance } from "./selection.ts";

type Ready = Extract<BuildingState, { status: "ready" }>;

/** The plan and elevation frame's margin (§4.2): the frame is 8 % larger than the slab's box. */
export const FRAME_MARGIN = 1.08;
/**
 * ADR 0143 S4 (review of #3396): the room a plan keeps outside the slab's box on every side, CSS px, so a grid
 * line ending at the box's edge has its bubble tangent 10 px past it (22 px across) and 8 px clear of the cards
 * or the canvas's edge (§3.4.2): 10 + 22 + 8 = 40.
 */
export const PLAN_LABEL_ROOM = OVERLAY.overshoot + 2 * OVERLAY.bubbleR + OVERLAY.inset;
/**
 * ADR 0143 S4 (ruling on #3396): how far past the slab's box a plan follows the grid lines, as a fraction of the
 * box's plan diagonal on each side. A line's run is clipped to the box grown by this much, so a 510 m line or one
 * 200 m away cannot shrink the model to a speck or push it into a corner; a line running past it slides its bubbles.
 */
export const PLAN_GRID_REACH = 0.08;
/** The tween's length (Amendment 2). */
export const TWEEN_MS = 220;

/** Where a building view looks from: the pose, and the projection it needs (null: keep the one shown). */
interface BuildingShot {
  pose: CameraPose;
  projection: ProjectionMode | null;
}

/**
 * The camera's frame (CSS px, the rail's kept width already taken off: its
 * centre is the view's centre) and the vertical field; `free`, when given, is
 * the canvas the chrome leaves (gizmo.ts `freeRectOf`, canvas px), where an
 * orthographic shot is fitted and centred (S3 review F2).
 */
export interface ShotFrame {
  fovDeg: number;
  width: number;
  height: number;
  free?: { left: number; top: number; right: number; bottom: number };
}

const v3 = (a: THREE.Vector3): Vec3 => [a.x, a.y, a.z];

/** The free rectangle, or the whole frame without one. */
const freeOf = (frame: ShotFrame) => frame.free ?? { left: 0, top: 0, right: frame.width, bottom: frame.height };

/**
 * The orthographic distance that fits a `w` × `h` (world) rectangle in the free canvas, less `room` px on every
 * side, with the margin: world per px = margin · max(w / (free width − 2 room), h / (free height − 2 room)), and
 * halfH is that times half the canvas height. Without a free rectangle and with no room this is
 * halfH = max(h / 2, w / 2 / aspect) · margin.
 */
export function orthoFitDistance(w: number, h: number, frame: ShotFrame, room: number): number {
  const f = freeOf(frame);
  const perPx = FRAME_MARGIN * Math.max(w / Math.max(1, f.right - f.left - 2 * room), h / Math.max(1, f.bottom - f.top - 2 * room));
  const halfH = (perPx * Math.max(1, frame.height)) / 2;
  return Math.max(halfH, 1e-9) / Math.tan(THREE.MathUtils.degToRad(frame.fovDeg / 2));
}

/** An orthographic shot of a `w` × `h` rectangle centred at `centre`, looking along `look` with `up`, fitted and centred in the free canvas. */
function orthoShot(centre: THREE.Vector3, look: THREE.Vector3, up: THREE.Vector3, w: number, h: number, frame: ShotFrame, room: number): BuildingShot {
  const dist = orthoFitDistance(w, h, frame, room);
  const f = freeOf(frame);
  const perPx = (2 * dist * Math.tan(THREE.MathUtils.degToRad(frame.fovDeg / 2))) / Math.max(1, frame.height);
  // The view's centre is the frame's; the model's centre goes to the free rectangle's (screen y runs down).
  const dx = (f.left + f.right) / 2 - frame.width / 2, dy = (f.top + f.bottom) / 2 - frame.height / 2;
  const right = look.clone().cross(up).normalize(), upv = right.clone().cross(look).normalize();
  const target = centre.clone().addScaledVector(right, -dx * perPx).addScaledVector(upv, dy * perPx);
  return { pose: { eye: v3(target.clone().addScaledVector(look, -dist)), target: v3(target), up: v3(up) }, projection: "orthographic" };
}

/** The plan direction of grid line `name` (unit, p0 → p1), its unit normal n = up × d, and p0. */
export function lineFrame(b: Ready, name: string): { d: THREE.Vector3; n: THREE.Vector3; p0: THREE.Vector3; p1: THREE.Vector3 } {
  const g = b.registration.grids.find((x) => x.name === name);
  if (!g) throw new Error(`building camera: no grid line ${JSON.stringify(name)}`);
  const p0 = new THREE.Vector3(g.p0[0], g.p0[1], 0), p1 = new THREE.Vector3(g.p1[0], g.p1[1], 0);
  const d = p1.clone().sub(p0).normalize();
  return { d, n: new THREE.Vector3(-d.y, d.x, 0), p0, p1 };
}

/** The z range a view shows: its story band, else the model's box. */
function zRange(b: Ready, view: BuildingView, box: Box): [number, number] {
  if (view.story === null) return [box.lo[2], box.hi[2]];
  const st = b.stories[view.story - 1];
  if (!st) throw new Error(`building camera: no story ${view.story}`);
  return [st.bottom.elevation, st.top.elevation];
}

/** The part of the run p0 → p1 inside the rectangle lo … hi (Liang–Barsky): its two ends, or none. */
function clipRun(p0: readonly number[], p1: readonly number[], lo: readonly number[], hi: readonly number[]): [number, number][] {
  let t0 = 0, t1 = 1;
  for (let k = 0; k < 2; k++) {
    const d = p1[k]! - p0[k]!;
    for (const [q, s] of [[p0[k]! - lo[k]!, -d], [hi[k]! - p0[k]!, d]] as const) {
      if (s === 0) {
        if (q < 0) return [];
      } else {
        const t = q / s;
        if (s < 0) t0 = Math.max(t0, t);
        else t1 = Math.min(t1, t);
      }
    }
  }
  if (t0 > t1) return [];
  const at = (t: number): [number, number] => [p0[0]! + t * (p1[0]! - p0[0]!), p0[1]! + t * (p1[1]! - p0[1]!)];
  return [at(t0), at(t1)];
}

/** The box's eight corners. */
const corners = (box: Box): THREE.Vector3[] => {
  const out: THREE.Vector3[] = [];
  for (const x of [box.lo[0], box.hi[0]]) for (const y of [box.lo[1], box.hi[1]]) for (const z of [box.lo[2], box.hi[2]]) out.push(new THREE.Vector3(x, y, z));
  return out;
};

/**
 * The camera of `view` (§4.2). `current` is the pose shown (a story keeps
 * its look direction and up), `box` the reference model's box.
 */
export function buildingShot(view: BuildingView, b: Ready, box: Box, frame: ShotFrame, current: CameraPose): BuildingShot {
  const z = new THREE.Vector3(0, 0, 1);
  if (view.plan !== null) {
    const level = b.registration.levels.find((l) => l.name === view.plan);
    if (!level) throw new Error(`building camera: no level ${JSON.stringify(view.plan)}`);
    // The slab's box with every grid line's run clipped to the box grown by PLAN_GRID_REACH of its plan diagonal
    // (a line may run past the model, and its bubbles stand past its ends), and PLAN_LABEL_ROOM past that
    // (S4, ruling on #3396).
    const g = PLAN_GRID_REACH * Math.hypot(box.hi[0] - box.lo[0], box.hi[1] - box.lo[1]);
    const lo: [number, number] = [box.lo[0] - g, box.lo[1] - g], hi: [number, number] = [box.hi[0] + g, box.hi[1] + g];
    let x0 = box.lo[0], x1 = box.hi[0], y0 = box.lo[1], y1 = box.hi[1];
    for (const ln of b.registration.grids) {
      for (const p of clipRun(ln.p0, ln.p1, lo, hi)) {
        x0 = Math.min(x0, p[0]), x1 = Math.max(x1, p[0]), y0 = Math.min(y0, p[1]), y1 = Math.max(y1, p[1]);
      }
    }
    const centre = new THREE.Vector3((x0 + x1) / 2, (y0 + y1) / 2, level.elevation + view.offset);
    return orthoShot(centre, z.clone().negate(), new THREE.Vector3(0, 1, 0), x1 - x0, y1 - y0, frame, PLAN_LABEL_ROOM);
  }
  const [z0, z1] = zRange(b, view, box);
  if (view.grid !== null) {
    const { d, n, p0 } = lineFrame(b, view.grid);
    // The extent along the line: the model's box projected on d.
    const along = corners(box).map((c) => c.dot(d));
    const a0 = Math.min(...along), a1 = Math.max(...along);
    const o = n.dot(p0) + view.offset;
    const centre = new THREE.Vector3().addScaledVector(n, o).addScaledVector(d, (a0 + a1) / 2).addScaledVector(z, (z0 + z1) / 2);
    // The camera on the −n side looks along +n, so right = n × up = d (p0 on the left); Other side mirrors it.
    const look = n.clone().multiplyScalar(view.otherSide ? -1 : 1);
    return orthoShot(centre, look, z, a1 - a0, z1 - z0, frame, 0);
  }
  // A story: the band's box, fitted about its centre at the heading shown.
  const lo = new THREE.Vector3(box.lo[0], box.lo[1], z0), hi = new THREE.Vector3(box.hi[0], box.hi[1], z1);
  const target = lo.clone().add(hi).multiplyScalar(0.5);
  const r = hi.distanceTo(lo) / 2;
  const look = new THREE.Vector3(...current.target).sub(new THREE.Vector3(...current.eye)).normalize();
  const dist = fitDistance(r, frame.fovDeg, frame.width, frame.height);
  return { pose: { eye: v3(target.clone().addScaledVector(look, -dist)), target: v3(target), up: current.up }, projection: null };
}

/** The orientation of a pose (the camera looks down its −z, up its +y). */
function orientationOfPose(p: CameraPose): THREE.Quaternion {
  const m = new THREE.Matrix4().lookAt(new THREE.Vector3(...p.eye), new THREE.Vector3(...p.target), new THREE.Vector3(...p.up));
  return new THREE.Quaternion().setFromRotationMatrix(m);
}

/** The pose a fraction `t` (eased already) of the way from `a` to `b`: target and distance linear, orientation slerped. */
export function posesBetween(a: CameraPose, b: CameraPose, t: number): CameraPose {
  const ta = new THREE.Vector3(...a.target), tb = new THREE.Vector3(...b.target);
  const da = ta.distanceTo(new THREE.Vector3(...a.eye)), db = tb.distanceTo(new THREE.Vector3(...b.eye));
  const q = orientationOfPose(a).slerp(orientationOfPose(b), t);
  const target = ta.lerp(tb, t);
  const forward = new THREE.Vector3(0, 0, -1).applyQuaternion(q);
  const up = new THREE.Vector3(0, 1, 0).applyQuaternion(q).normalize();
  return { eye: v3(target.clone().addScaledVector(forward, -(da + (db - da) * t))), target: v3(target), up: v3(up) };
}

/** The cubic ease-out (§4.3). */
export const easeOut = (t: number): number => 1 - Math.pow(1 - Math.min(Math.max(t, 0), 1), 3);

const samePose = (a: CameraPose, b: CameraPose, tol: number): boolean =>
  [0, 1, 2].every((i) => Math.abs(a.eye[i]! - b.eye[i]!) <= tol && Math.abs(a.target[i]! - b.target[i]!) <= tol);

/** What the tween moves: the viewport's camera, read and placed. */
interface TweenHost {
  /** the pose shown now */
  pose: () => CameraPose;
  /** put the camera at `pose` */
  place: (pose: CameraPose) => void;
  /** the scene's radius: the tolerance a pose someone else set is told apart by */
  radius: () => number;
  /** whether to move at once (the harness, an agent render) */
  instant: () => boolean;
  now?: () => number;
  frame?: (fn: () => void) => void;
}

/** What the building camera needs of the viewport. */
interface BuildingCameraHost {
  pose: () => CameraPose;
  place: (pose: CameraPose) => void;
  projection: () => ProjectionMode;
  setProjection: (mode: ProjectionMode) => void;
  /** the reference (undeformed) model's box; null with no mesh */
  box: () => Box | null;
  /** the free canvas and the field */
  frame: () => ShotFrame;
  now?: () => number;
  requestFrame?: (fn: () => void) => void;
}

const reducedMotion = (): boolean => typeof matchMedia === "function" && matchMedia("(prefers-reduced-motion: reduce)").matches;

/** The 220 ms move to a building view's pose (§4.3). */
export class CameraTween {
  private readonly host: TweenHost;
  private run = 0;
  private moving = false;
  constructor(host: TweenHost) {
    this.host = host;
  }

  /** Move to `to`: at once in the harness and under reduced motion, else over TWEEN_MS from the pose shown. */
  to(to: CameraPose): void {
    const run = ++this.run;
    const h = this.host;
    this.moving = false;
    if (h.instant() || reducedMotion()) return h.place(to);
    const now = h.now ?? (() => performance.now());
    const frame = h.frame ?? ((fn: () => void) => void requestAnimationFrame(fn));
    const from = h.pose();
    const t0 = now();
    let last: CameraPose = from;
    this.moving = true;
    const step = () => {
      if (run !== this.run) return;
      // Someone else moved the camera since the last step (a drag, a wheel, a setCamera): theirs wins.
      if (!samePose(h.pose(), last, 1e-6 * Math.max(h.radius(), 1e-9))) return void (this.moving = false);
      const t = Math.min((now() - t0) / TWEEN_MS, 1);
      last = t >= 1 ? to : posesBetween(from, to, easeOut(t));
      h.place(last);
      last = h.pose();
      if (t < 1) frame(step);
      else this.moving = false;
    };
    step();
  }

  /** A tween is in flight: the pose shown is not where the camera is going. */
  get running(): boolean {
    return this.moving;
  }

  /** Stop a tween in flight. */
  stop(): void {
    this.run++;
    this.moving = false;
  }
}

/**
 * The building view's camera (§4.2): a choice moves the camera to the view's
 * shot, the projection switched on the first frame; entering from the full
 * model saves the pose and projection, and clearing the view puts them back.
 * A nudge (depth, offset) keeps the camera, and so does a load: another model
 * opens framed, and a re-read keeps the camera with the view.
 */
export class BuildingCamera {
  /** move at once: the capture and measure harness and agent renders set it (§4.3) */
  instant = false;
  private readonly host: BuildingCameraHost;
  private readonly tween: CameraTween;
  private returnTo: { pose: CameraPose; projection: ProjectionMode } | null = null;
  /** where a ✕'s return tween is going, while it runs: a view chosen before it lands returns there, not to a pose in flight */
  private returning: { pose: CameraPose; projection: ProjectionMode } | null = null;
  private radius = 1;

  constructor(host: BuildingCameraHost) {
    this.host = host;
    this.tween = new CameraTween({
      pose: host.pose,
      place: host.place,
      radius: () => this.radius,
      instant: () => this.instant,
      ...(host.now ? { now: host.now } : {}),
      ...(host.requestFrame ? { frame: host.requestFrame } : {}),
    });
  }

  /** The pose and projection a cleared view returns to, or null with no view entered from the full model. */
  get saved(): { pose: CameraPose; projection: ProjectionMode } | null {
    return this.returnTo;
  }

  /** Follow the store's building view. */
  sync(s: State, prev: State | null): void {
    const v = s.clip.view, pv = prev?.clip.view ?? null;
    if (!prev || v === pv) return;
    this.radius = s.mesh?.radius ?? 1;
    if (s.mesh !== prev.mesh || s.building !== prev.building) {
      // Another model (or a re-read that lost the view's part) opens framed: the pose is the load's,
      // but the projection is the one the view was entered from (S3 review F5).
      if (v === null) {
        const back = this.returnTo ?? (this.tween.running ? this.returning : null);
        this.returnTo = this.returning = null;
        if (back && back.projection !== this.host.projection()) this.host.setProjection(back.projection);
      }
      return;
    }
    if (v && pv && v.story === pv.story && v.plan === pv.plan && v.grid === pv.grid && v.otherSide === pv.otherSide) return;
    const h = this.host;
    if (v === null) {
      const back = this.returnTo;
      this.returnTo = null;
      if (!back) return;
      if (back.projection !== h.projection()) h.setProjection(back.projection);
      this.returning = back;
      this.tween.to(back.pose);
      return;
    }
    const box = h.box();
    if (s.building.status !== "ready" || !box) return;
    // Entering from the full model saves the pose to return to: the pose shown, or, when a ✕'s return is
    // still in flight (a quick re-choice; Back, which clears then chooses in one tick), where it was going
    // (S3 review F1).
    if (pv === null) this.returnTo = (this.tween.running ? this.returning : null) ?? { pose: h.pose(), projection: h.projection() };
    this.returning = null;
    const shot = buildingShot(v, s.building, box, h.frame(), h.pose());
    if (shot.projection && shot.projection !== h.projection()) h.setProjection(shot.projection);
    this.tween.to(shot.pose);
  }

  /** A move is in flight (the overlay freezes its kept labels until it lands, §3.4.4 rule 6). */
  get moving(): boolean {
    return this.tween.running;
  }

  /** Stop a move in flight (an asked-for camera wins). */
  stop(): void {
    this.tween.stop();
  }
}
