// The building view's camera (ADR 0143 D6, S3; design brief §4.2, §4.3).
//
// `buildingShot` is pure: the pose and projection a building view looks
// from, given the model's box and the free canvas. A story keeps the
// projection and heading and fits the band's box; a plan looks straight down
// in orthographic, e1 right and e2 up; an elevation (and a box) looks along
// the grid line's normal n = up × (p1 − p0) from its −n side, so p0 is on the
// left (Other side: from +n, p1 on the left). Plan and elevation fit their
// slab's box with an 8 % margin.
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
import { fitDistance } from "./selection.ts";

type Ready = Extract<BuildingState, { status: "ready" }>;

/** The plan and elevation frame's margin (§4.2): the frame is 8 % larger than the slab's box. */
export const FRAME_MARGIN = 1.08;
/** The tween's length (Amendment 2). */
export const TWEEN_MS = 220;

/** Where a building view looks from: the pose, and the projection it needs (null: keep the one shown). */
export interface BuildingShot {
  pose: CameraPose;
  projection: ProjectionMode | null;
}

/** The free canvas the frame fits (CSS px, the rail's kept width already taken off) and the vertical field. */
export interface ShotFrame {
  fovDeg: number;
  width: number;
  height: number;
}

const v3 = (a: THREE.Vector3): Vec3 => [a.x, a.y, a.z];

/** The orthographic distance that fits a `w` × `h` (world) rectangle, centred, in the free canvas with the margin. */
export function orthoFitDistance(w: number, h: number, frame: ShotFrame): number {
  const aspect = Math.max(1, frame.width) / Math.max(1, frame.height);
  const halfH = Math.max(h / 2, w / 2 / aspect) * FRAME_MARGIN;
  return Math.max(halfH, 1e-9) / Math.tan(THREE.MathUtils.degToRad(frame.fovDeg / 2));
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
    const target = new THREE.Vector3((box.lo[0] + box.hi[0]) / 2, (box.lo[1] + box.hi[1]) / 2, level.elevation + view.offset);
    const dist = orthoFitDistance(box.hi[0] - box.lo[0], box.hi[1] - box.lo[1], frame);
    return { pose: { eye: v3(target.clone().addScaledVector(z, dist)), target: v3(target), up: [0, 1, 0] }, projection: "orthographic" };
  }
  const [z0, z1] = zRange(b, view, box);
  if (view.grid !== null) {
    const { d, n, p0 } = lineFrame(b, view.grid);
    // The extent along the line: the model's box projected on d.
    const along = corners(box).map((c) => c.dot(d));
    const a0 = Math.min(...along), a1 = Math.max(...along);
    const o = n.dot(p0) + view.offset;
    const target = new THREE.Vector3().addScaledVector(n, o).addScaledVector(d, (a0 + a1) / 2).addScaledVector(z, (z0 + z1) / 2);
    const dist = orthoFitDistance(a1 - a0, z1 - z0, frame);
    // The camera on the −n side looks along +n, so right = n × up = d (p0 on the left); Other side mirrors it.
    const look = n.clone().multiplyScalar(view.otherSide ? -1 : 1);
    return { pose: { eye: v3(target.clone().addScaledVector(look, -dist)), target: v3(target), up: [0, 0, 1] }, projection: "orthographic" };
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
export interface TweenHost {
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
export interface BuildingCameraHost {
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
  constructor(host: TweenHost) {
    this.host = host;
  }

  /** Move to `to`: at once in the harness and under reduced motion, else over TWEEN_MS from the pose shown. */
  to(to: CameraPose): void {
    const run = ++this.run;
    const h = this.host;
    if (h.instant() || reducedMotion()) return h.place(to);
    const now = h.now ?? (() => performance.now());
    const frame = h.frame ?? ((fn: () => void) => void requestAnimationFrame(fn));
    const from = h.pose();
    const t0 = now();
    let last: CameraPose = from;
    const step = () => {
      if (run !== this.run) return;
      // Someone else moved the camera since the last step (a drag, a wheel, a setCamera): theirs wins.
      if (!samePose(h.pose(), last, 1e-6 * Math.max(h.radius(), 1e-9))) return;
      const t = Math.min((now() - t0) / TWEEN_MS, 1);
      last = t >= 1 ? to : posesBetween(from, to, easeOut(t));
      h.place(last);
      last = h.pose();
      if (t < 1) frame(step);
    };
    step();
  }

  /** Stop a tween in flight. */
  stop(): void {
    this.run++;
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
      if (v === null) this.returnTo = null;
      return;
    }
    if (v && pv && v.story === pv.story && v.plan === pv.plan && v.grid === pv.grid && v.otherSide === pv.otherSide) return;
    const h = this.host;
    if (v === null) {
      const back = this.returnTo;
      this.returnTo = null;
      if (!back) return;
      if (back.projection !== h.projection()) h.setProjection(back.projection);
      this.tween.to(back.pose);
      return;
    }
    const box = h.box();
    if (s.building.status !== "ready" || !box) return;
    if (pv === null) this.returnTo = { pose: h.pose(), projection: h.projection() };
    const shot = buildingShot(v, s.building, box, h.frame(), h.pose());
    if (shot.projection && shot.projection !== h.projection()) h.setProjection(shot.projection);
    this.tween.to(shot.pose);
  }

  /** Stop a move in flight (an asked-for camera wins). */
  stop(): void {
    this.tween.stop();
  }
}
