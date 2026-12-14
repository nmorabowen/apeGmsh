// Camera navigation: a Z-up turntable that orbits about the point under the
// cursor, pans by grabbing that point, and zooms toward it. What each mouse
// button does comes from bindings.ts.
//
// three's OrbitControls orbits about `target` and re-aims the camera at it
// (lookAt), so a pivot off the screen centre would snap the view. It also
// takes its orbit axis from `camera.up` once, in its constructor; the old
// viewport set `up` to Z after that, so the model orbited about Y and
// tumbled. Here the camera's orientation is held as a heading (yaw about
// world Z, tilt from looking straight down), so it has no roll by
// construction, and an orbit rotates position and orientation together about
// the pivot, which keeps the pivot on the same pixel.

import * as THREE from "three";
import type { CameraPose, NamedView } from "../state/types.ts";
import { bindingFor, buttonOf, CLICK_SLOP_PX, keyAction, selectionUndoKey, selectModeOf, type DragAction, type SelectMode } from "./bindings.ts";

export const Z_UP: Readonly<THREE.Vector3> = new THREE.Vector3(0, 0, 1);
export const DEFAULT_FOV_DEG = 35;
export const ISO_FORWARD: Readonly<THREE.Vector3> = new THREE.Vector3(-1.0, 1.3, -0.9);

export const PROJECTION_MODES = ["perspective", "orthographic"] as const;
export type ProjectionMode = (typeof PROJECTION_MODES)[number];
export type ViewCamera = THREE.PerspectiveCamera | THREE.OrthographicCamera;

/** Camera orientation with no roll: yaw about world Z, tilt in [0, pi] from looking straight down. */
export interface Heading {
  yaw: number;
  tilt: number;
}

const X_AXIS = new THREE.Vector3(1, 0, 0);

/** The quaternion of a heading: Rz(yaw) * Rx(tilt). Heading {0, 0} looks down -Z with +Y up the screen. */
export function orientationOf(h: Heading): THREE.Quaternion {
  const qz = new THREE.Quaternion().setFromAxisAngle(Z_UP, h.yaw);
  return qz.multiply(new THREE.Quaternion().setFromAxisAngle(X_AXIS, h.tilt));
}

/** The heading whose view direction is `forward` (any length). Straight down or up gives yaw 0. */
export function headingOf(forward: THREE.Vector3): Heading {
  const f = forward.clone().normalize();
  const tilt = Math.acos(THREE.MathUtils.clamp(-f.z, -1, 1));
  const horizontal = Math.hypot(f.x, f.y);
  return { yaw: horizontal < 1e-12 ? 0 : Math.atan2(-f.x, f.y), tilt };
}

/** VA1: the named views that turn to a fixed heading (and then fit the scene). */
export type HeadingView = Exclude<NamedView, "fit" | "fit-selection" | "home">;

/**
 * VA1 (ADR 0128 D1): the heading of each fixed named view. `+x` is the view
 * from the +X side (the ViewCube's RIGHT face, looking along -X with Z up),
 * `-y` the FRONT face, `top` looks down -Z with +Y up the screen (the plan a
 * planar model opens on) and `bottom` looks up +Z with -Y up the screen.
 * `iso` looks along `ISO_FORWARD`: the one isometric heading, which a 3-D
 * model also opens on and the home view returns to (renderer/viewport.ts `fit`).
 */
export const VIEW_HEADINGS: Readonly<Record<HeadingView, Heading>> = {
  iso: headingOf(ISO_FORWARD.clone()),
  "+x": { yaw: Math.PI / 2, tilt: Math.PI / 2 },
  "-x": { yaw: -Math.PI / 2, tilt: Math.PI / 2 },
  "+y": { yaw: Math.PI, tilt: Math.PI / 2 },
  "-y": { yaw: 0, tilt: Math.PI / 2 },
  top: { yaw: 0, tilt: 0 },
  bottom: { yaw: 0, tilt: Math.PI },
};

/**
 * VA1: the heading of a look-at whose view direction is `forward` and unit
 * screen up `up` (no roll: state/reduce.ts `canonicalPose` refuses an up that
 * rolls). Heading {yaw, tilt} looks along Rz(yaw)(0, sin t, -cos t) with up
 * Rz(yaw)(0, cos t, sin t), so the yaw is read from whichever horizontal part
 * is the larger: the forward's (sin t) away from the vertical, the up's
 * (|cos t|) near it, where the forward's is tiny and, far from the origin,
 * mostly rounding of target - eye. Straight down or up, only `up` sets it.
 */
export function headingOfPose(forward: THREE.Vector3, up: THREE.Vector3): Heading {
  const f = forward.clone().normalize();
  const fh = Math.hypot(f.x, f.y);
  const tilt = Math.atan2(fh, -f.z);
  if (fh >= Math.hypot(up.x, up.y)) return { yaw: Math.atan2(-f.x, f.y), tilt };
  return { yaw: tilt <= Math.PI / 2 ? Math.atan2(-up.x, up.y) : Math.atan2(up.x, -up.y), tilt };
}

/** VA1: put `camera` at `pose` (eye, and the no-roll orientation that looks at the target); returns its heading. */
export function placePose(camera: THREE.Camera, pose: CameraPose): Heading {
  const eye = new THREE.Vector3(...pose.eye);
  const h = headingOfPose(new THREE.Vector3(...pose.target).sub(eye), new THREE.Vector3(...pose.up));
  camera.position.copy(eye);
  applyHeading(camera, h);
  return h;
}

/**
 * VA1: the pose `camera` shows, as a look-at: a target on the view axis at
 * the depth of `pivot` (at least `minDepth`), and the screen up. With the
 * orthographic projection the eye is put `orthoDistance` before that target
 * on the same axis, the perspective view of the same frame, so `placePose`
 * of the result, with `orthoDistance = |eye - target|`, shows the same frame.
 */
export function poseOf(camera: THREE.Camera, pivot: THREE.Vector3, minDepth: number, projection: ProjectionMode, orthoDistance: number): CameraPose {
  const forward = new THREE.Vector3(0, 0, -1).applyQuaternion(camera.quaternion);
  const up = new THREE.Vector3(0, 1, 0).applyQuaternion(camera.quaternion).normalize();
  const target = camera.position.clone().addScaledVector(forward, Math.max(depthOf(camera, pivot), minDepth));
  const eye = projection === "orthographic" ? target.clone().addScaledVector(forward, -orthoDistance) : camera.position.clone();
  return { eye: [eye.x, eye.y, eye.z], target: [target.x, target.y, target.z], up: [up.x, up.y, up.z] };
}

/** Point the camera along a heading. */
export function applyHeading(camera: THREE.Camera, h: Heading): void {
  camera.quaternion.copy(orientationOf(h));
  camera.updateMatrixWorld();
}

/**
 * Turn `camera` about `pivot` from heading `from` to `to` (tilt clamped to
 * [0, pi]). Position and orientation turn together, so `pivot` keeps its
 * distance and screen pixel. Returns the clamped heading.
 */
export function snapAbout(camera: THREE.Camera, from: Heading, to: Heading, pivot: THREE.Vector3): Heading {
  const next = { yaw: to.yaw, tilt: THREE.MathUtils.clamp(to.tilt, 0, Math.PI) };
  const before = orientationOf(from);
  const after = orientationOf(next);
  const turn = after.clone().multiply(before.invert());
  camera.position.sub(pivot).applyQuaternion(turn).add(pivot);
  camera.quaternion.copy(after);
  camera.updateMatrixWorld();
  return next;
}

/**
 * Turntable orbit about `pivot`: yaw about the world Z axis through it, tilt
 * about the camera's (horizontal) right axis through it, tilt clamped to
 * [0, pi]. Position and orientation turn together, so the pivot keeps its
 * pixel. The camera must already be at `heading`. Returns the new heading.
 */
export function orbitAbout(camera: THREE.Camera, heading: Heading, pivot: THREE.Vector3, dYaw: number, dTilt: number): Heading {
  return snapAbout(camera, heading, { yaw: heading.yaw + dYaw, tilt: heading.tilt + dTilt }, pivot);
}

/** Distance from the camera to `point` along the view direction. */
export function depthOf(camera: THREE.Camera, point: THREE.Vector3): number {
  const forward = new THREE.Vector3(0, 0, -1).applyQuaternion(camera.quaternion);
  return point.clone().sub(camera.position).dot(forward);
}

/**
 * Set an orthographic camera's frustum from the reference distance `orthoDistance`
 * and vertical field `fovDeg`, with the same view offset as the perspective camera.
 */
export function syncOrthoFrustum(
  ortho: THREE.OrthographicCamera,
  orthoDistance: number,
  fullWidth: number,
  fullHeight: number,
  offsetX = 0,
  viewWidth = fullWidth,
  viewHeight = fullHeight,
  fovDeg = DEFAULT_FOV_DEG,
): void {
  const halfH = Math.max(orthoDistance, 1e-6) * Math.tan(THREE.MathUtils.degToRad(fovDeg / 2));
  const halfW = halfH * (Math.max(1, fullWidth) / Math.max(1, fullHeight));
  ortho.left = -halfW;
  ortho.right = halfW;
  ortho.top = halfH;
  ortho.bottom = -halfH;
  ortho.setViewOffset(fullWidth, fullHeight, offsetX, 0, viewWidth, viewHeight);
  ortho.updateProjectionMatrix();
}

/**
 * Grab-pan: move the camera in its view plane so a point at `depth` follows
 * the cursor by (dxPx, dyPx) screen pixels (y down). `viewHeightPx` is the
 * canvas height the vertical field of view spans.
 */
export function panBy(camera: ViewCamera, depth: number, dxPx: number, dyPx: number, viewHeightPx: number): void {
  const perPx = (camera as THREE.OrthographicCamera).isOrthographicCamera
    ? ((camera as THREE.OrthographicCamera).top - (camera as THREE.OrthographicCamera).bottom) / (camera.zoom * viewHeightPx)
    : (2 * depth * Math.tan(THREE.MathUtils.degToRad((camera as THREE.PerspectiveCamera).fov / 2))) / (camera.zoom * viewHeightPx);
  const right = new THREE.Vector3(1, 0, 0).applyQuaternion(camera.quaternion);
  const up = new THREE.Vector3(0, 1, 0).applyQuaternion(camera.quaternion);
  camera.position.addScaledVector(right, -dxPx * perPx).addScaledVector(up, dyPx * perPx);
  camera.updateMatrixWorld();
}

/**
 * Move the camera along the line to `point`, keeping `keep` of the distance
 * (below 1 zooms in, above 1 out). `point` keeps its pixel because it stays
 * on the same view ray and the orientation does not change.
 */
export function zoomToward(camera: THREE.Camera, point: THREE.Vector3, keep: number): void {
  camera.position.sub(point).multiplyScalar(keep).add(point);
  camera.updateMatrixWorld();
}

/** Zoom limits, as fractions of the model's bounding radius: the camera never comes closer to the zoom point than ZOOM_MIN, nor farther than ZOOM_MAX. */
export const ZOOM_MIN = 1e-3;
export const ZOOM_MAX = 40;

/**
 * The `keep` factor a wheel step may apply from `distance` (camera to the zoom
 * point), clamped so the new distance stays in [ZOOM_MIN, ZOOM_MAX] * radius.
 * A camera already outside the band can only move back into it.
 */
export function clampZoom(distance: number, keep: number, radius: number): number {
  const lo = ZOOM_MIN * radius, hi = ZOOM_MAX * radius;
  if (distance <= 0) return 1;
  const next = THREE.MathUtils.clamp(distance * keep, lo, hi);
  // Outside the band, allow only the direction that re-enters it.
  if (distance < lo && keep < 1) return 1;
  if (distance > hi && keep > 1) return 1;
  return next / distance;
}

/** The nearest point where the ray hits `targets`, or null on a miss. */
export function nearestHit(raycaster: THREE.Raycaster, targets: readonly THREE.Object3D[]): THREE.Vector3 | null {
  const hit = raycaster.intersectObjects(targets as THREE.Object3D[], false)[0];
  return hit ? hit.point.clone() : null;
}

/** The orbit pivot: the mesh point under the cursor, else the model's bounding-box centre. */
export function pivotFor(hit: THREE.Vector3 | null, bboxCenter: THREE.Vector3): THREE.Vector3 {
  return hit ? hit.clone() : bboxCenter.clone();
}

/** Near and far planes that enclose the bounding sphere from where the camera stands. */
export function clipPlanes(camera: ViewCamera, center: THREE.Vector3, radius: number): void {
  const d = camera.position.distanceTo(center);
  if ((camera as THREE.OrthographicCamera).isOrthographicCamera) {
    camera.near = d - 2.5 * radius;
    camera.far = d + 2.5 * radius;
  } else {
    camera.near = Math.max(d - 1.1 * radius, 1e-4 * radius);
    camera.far = d + 1.1 * radius;
  }
  camera.updateProjectionMatrix();
}

/** The subset of a DOM event target the navigator listens on (a canvas, or `window` for keys). */
export interface ListenTarget {
  addEventListener(type: string, listener: (e: Event) => void, options?: AddEventListenerOptions | boolean): void;
  removeEventListener(type: string, listener: (e: Event) => void, options?: EventListenerOptions | boolean): void;
}

/** What the navigator needs from the viewport. */
export interface NavHost {
  readonly camera: ViewCamera;
  /** the canvas: pointer and wheel events, pointer capture, its height for drag rates */
  readonly element: ListenTarget & {
    readonly clientHeight: number;
    setPointerCapture(id: number): void;
    hasPointerCapture(id: number): boolean;
    releasePointerCapture(id: number): void;
  };
  /** where key events arrive (the window) */
  readonly keys: ListenTarget;
  /** The model's bounding box centre and radius, or null when no model is loaded. */
  bounds(): { center: THREE.Vector3; radius: number } | null;
  /** The mesh point under a client-space point, or null on a miss. */
  hitAt(clientX: number, clientY: number): THREE.Vector3 | null;
  /** The world ray through a client-space point. */
  rayAt(clientX: number, clientY: number): THREE.Ray;
  select(clientX: number, clientY: number, mode?: SelectMode): void;
  /** ADR 0138 D7: a box drag from the press to the pointer now (client pixels); `boxEnd` applies it, `boxCancel` drops it. */
  box?(ax: number, ay: number, bx: number, by: number, mode: SelectMode): void;
  boxEnd?(ax: number, ay: number, bx: number, by: number, mode: SelectMode): void;
  boxCancel?(): void;
  /** ADR 0138 D2: the keys that choose the active kind */
  setKind?(kind: "element" | "node"): void;
  /** ADR 0138 D6: Ctrl+Z and Ctrl+Y (or Ctrl+Shift+Z) on the selection's own undo */
  undoSelection?(): void;
  redoSelection?(): void;
  /** Frame the whole model, keeping the heading. */
  fit(): void;
  clearSelection?(): void;
  toggleEdges?(): void;
  changed(): void;
}

/** Wheel: one 100 px notch keeps 1/1.15 of the distance (zoom in) or 1.15 of it (out). */
const WHEEL_STEP = 1.15;

interface Drag {
  id: number;
  action: DragAction | null;
  click: boolean;
  mode: SelectMode;
  /** a box drag that passed the click slop */
  boxing: boolean;
  x0: number;
  y0: number;
  x: number;
  y: number;
  pivot: THREE.Vector3;
  depth: number;
}

export class Navigator {
  heading: Heading = { yaw: 0, tilt: 0 };
  /** The centre the last fit framed; scripted orbits and ViewCube snaps turn about it. */
  readonly target = new THREE.Vector3();
  /** Reference distance that sets the orthographic frustum height (`halfH = orthoDistance * tan(fov/2)`). */
  orthoDistance = 10;
  private readonly host: NavHost;
  private drag: Drag | null = null;
  private readonly off: (() => void)[] = [];

  constructor(host: NavHost) {
    this.host = host;
    const on = <E>(target: ListenTarget, type: string, fn: (e: E) => void, options?: AddEventListenerOptions) => {
      const listener = fn as unknown as (e: Event) => void;
      target.addEventListener(type, listener, options);
      this.off.push(() => target.removeEventListener(type, listener, options));
    };
    const el = host.element;
    on<PointerEvent>(el, "pointerdown", (e) => this.onDown(e));
    on<PointerEvent>(el, "pointermove", (e) => this.onMove(e));
    on<PointerEvent>(el, "pointerup", (e) => this.onUp(e));
    on<PointerEvent>(el, "pointercancel", () => this.endDrag());
    // The press ends without a pointerup when the capture is lost (a window
    // switch, a release the OS swallowed): the drag state must not outlive it.
    on<PointerEvent>(el, "lostpointercapture", () => this.endDrag());
    on<Event>(el, "contextmenu", (e) => e.preventDefault());
    on<WheelEvent>(el, "wheel", (e) => this.onWheel(e), { passive: false });
    on<KeyboardEvent>(host.keys, "keydown", (e) => this.onKey(e));
  }

  /** True while a button is held (for tests). */
  get dragging(): boolean {
    return this.drag !== null;
  }

  /** Remove every listener this navigator added. */
  dispose(): void {
    for (const f of this.off.splice(0)) f();
    this.drag = null;
  }

  /** Set the heading directly (fit on load). */
  setHeading(h: Heading): void {
    this.heading = { ...h };
    applyHeading(this.host.camera, this.heading);
  }

  /** Snap the camera to heading `to` about `pivot` (defaults to `this.target`), keeping the distance. */
  snapTo(to: Heading, pivot: THREE.Vector3 = this.target): void {
    this.heading = snapAbout(this.host.camera, this.heading, to, pivot);
    this.updated();
  }

  /** VA1: put the camera at an explicit pose; its target becomes the pivot, and |eye - target| the orthographic frustum distance. */
  place(pose: CameraPose): void {
    this.heading = placePose(this.host.camera, pose);
    this.target.set(...pose.target);
    this.orthoDistance = this.target.distanceTo(this.host.camera.position);
    this.updated();
  }

  /** Orbit about a pivot (also the scripted orbit of `npm run measure`). */
  orbit(pivot: THREE.Vector3, dYaw: number, dTilt: number): void {
    this.heading = orbitAbout(this.host.camera, this.heading, pivot, dYaw, dTilt);
    this.updated();
  }

  /** Recompute the clip planes and redraw. */
  updated(): void {
    const b = this.host.bounds();
    if (b) clipPlanes(this.host.camera, b.center, b.radius);
    this.host.changed();
  }

  private endDrag(): void {
    if (this.drag?.boxing) this.host.boxCancel?.();
    this.drag = null;
  }

  private onDown(e: PointerEvent): void {
    const button = buttonOf(e.button);
    const b = this.host.bounds();
    if (!button || !b || this.drag) return;
    const binding = bindingFor(button, e.shiftKey);
    const anchor = pivotFor(binding.drag === "orbit" || binding.drag === "pan" ? this.host.hitAt(e.clientX, e.clientY) : null, b.center);
    this.drag = {
      id: e.pointerId,
      action: binding.drag,
      click: binding.click === "select",
      mode: selectModeOf(e),
      boxing: false,
      x0: e.clientX, y0: e.clientY, x: e.clientX, y: e.clientY,
      pivot: anchor,
      depth: Math.max(depthOf(this.host.camera, anchor), 1e-3 * b.radius),
    };
    // Capture every press, a click-only one too: the release then reaches
    // this element wherever the pointer went, so no press is left pending.
    this.host.element.setPointerCapture(e.pointerId);
  }

  private onMove(e: PointerEvent): void {
    const d = this.drag;
    if (!d || e.pointerId !== d.id || !d.action) return;
    const dx = e.clientX - d.x, dy = e.clientY - d.y;
    if (dx === 0 && dy === 0) return;
    d.x = e.clientX;
    d.y = e.clientY;
    if (d.action === "box") {
      // ADR 0138 D7: past the click slop the press is a box; the host draws it and counts what it takes.
      if (!d.boxing && Math.hypot(e.clientX - d.x0, e.clientY - d.y0) <= CLICK_SLOP_PX) return;
      d.boxing = true;
      this.host.box?.(d.x0, d.y0, e.clientX, e.clientY, d.mode);
      return;
    }
    const h = this.host.element.clientHeight || 1;
    if (d.action === "orbit") {
      // A drag across the canvas height turns a full circle (OrbitControls' rate).
      this.orbit(d.pivot, (-2 * Math.PI * dx) / h, (-2 * Math.PI * dy) / h);
    } else {
      const before = this.host.camera.position.clone();
      panBy(this.host.camera, d.depth, dx, dy, h);
      this.target.add(this.host.camera.position).sub(before);
      this.updated();
    }
  }

  private onUp(e: PointerEvent): void {
    const d = this.drag;
    if (!d || e.pointerId !== d.id) return;
    this.drag = null;
    if (this.host.element.hasPointerCapture(e.pointerId)) this.host.element.releasePointerCapture(e.pointerId);
    if (d.boxing) {
      this.host.boxEnd?.(d.x0, d.y0, e.clientX, e.clientY, d.mode);
      return;
    }
    if (d.click && Math.hypot(e.clientX - d.x0, e.clientY - d.y0) <= CLICK_SLOP_PX) {
      this.host.select(e.clientX, e.clientY, d.mode);
    }
  }

  private onWheel(e: WheelEvent): void {
    e.preventDefault();
    const b = this.host.bounds();
    if (!b || e.deltaY === 0) return;
    const px = e.deltaMode === 1 ? e.deltaY * 33 : e.deltaMode === 2 ? e.deltaY * 800 : e.deltaY;
    const keep = Math.pow(WHEEL_STEP, THREE.MathUtils.clamp(px, -300, 300) / 100);
    // On a miss, zoom toward the cursor ray at the depth of the model's centre.
    let point = this.host.hitAt(e.clientX, e.clientY);
    if (!point) {
      const ray = this.host.rayAt(e.clientX, e.clientY);
      const depth = depthOf(this.host.camera, b.center);
      const forward = new THREE.Vector3(0, 0, -1).applyQuaternion(this.host.camera.quaternion);
      const along = depth > 1e-3 * b.radius ? depth / ray.direction.dot(forward) : b.radius;
      point = ray.at(along, new THREE.Vector3());
    }
    const isOrtho = (this.host.camera as THREE.OrthographicCamera).isOrthographicCamera === true;
    const refDist = isOrtho ? this.orthoDistance : this.host.camera.position.distanceTo(point);
    const limited = clampZoom(refDist, keep, b.radius);
    if (limited === 1) return;
    zoomToward(this.host.camera, point, limited);
    this.orthoDistance *= limited;
    this.updated();
  }

  private onKey(e: KeyboardEvent): void {
    const t = e.target as HTMLElement | null;
    // A field keeps its own keys, Ctrl+Z among them.
    if (t && (t.isContentEditable || t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.tagName === "SELECT")) return;
    const undo = selectionUndoKey(e);
    if (undo) {
      e.preventDefault?.();
      if (undo === "undo") this.host.undoSelection?.();
      else this.host.redoSelection?.();
      return;
    }
    if (e.ctrlKey || e.altKey || e.metaKey || e.repeat) return;
    const action = keyAction(e.key);
    if (action === "clearSelection" && this.drag?.boxing) {
      // Esc during a box drops it; the selection stays as it was.
      this.host.boxCancel?.();
      this.drag = null;
      return;
    }
    if (action === "fit" && this.host.bounds()) this.host.fit();
    else if (action === "clearSelection") this.host.clearSelection?.();
    else if (action === "kindElement") this.host.setKind?.("element");
    else if (action === "kindNode") this.host.setKind?.("node");
    else if (action === "toggleEdges") this.host.toggleEdges?.();
  }
}
