// The capture harness: the cut-visual stills of ADR 0143 S1b (D5; the design
// brief's §5 "S1b — user plane visuals"), which replace V4e2's gizmo stills.

import * as THREE from "three";
import { handleHit, handleDistance, HIT, type HandleLayout } from "../gizmo.ts";
import { zoomToward } from "../navigation.ts";
import { painted, until, type HarnessContext } from "./context.ts";
import { addAt, removePlanes } from "./planes.ts";
import { pointerAt, screenOf } from "./pointer.ts";

/**
 * The S1b stills, by a fixed rule, on the undeformed model coloured by group
 * from the iso camera, once per theme (the light ones `.light`; a DPR other
 * than 1 adds `.dpr<n>`): one Z plane at 55 %, first with "Show traces" off
 * and edit off (`cut-0-no-trace`, criterion 1's reference), then at rest
 * (`cut-1-rest`); hovered on its trace (`cut-1-hover`); in edit
 * (`cut-2-edit`), then zoomed in and out 4× and seen side-on
 * (`cut-2-edit-side`, the normal across the view: the unforeshortened 48 px
 * arrow); a real press on the shaft moved and held (`cut-3-mid-drag`,
 * flipped with the caps off so the cut opens to the camera, beside
 * `cut-3-before-drag` at the same pose: the fill's alpha is their
 * difference); a
 * real press on the knob moved and released (`cut-4-rotated`); flipped
 * (`cut-4-flipped`); from the top (`cut-5-face-on`); unchecked
 * (`cut-6-inactive`); a click inside the trace away from the handles, which
 * picks (`cut-7-press-interior`); and the caps with no contour
 * (`cut-8-caps`). Every gesture goes through the canvas's own listeners.
 */
export async function captureCuts(ctx: HarnessContext, settle: (ms?: number) => Promise<unknown>, width: number, height: number) {
  const { store, viewport, bridge } = ctx;
  if (!store.get().mesh) return;
  if (typeof bridge.captureResize === "function") await bridge.captureResize(width, height);
  const canvas = viewport.renderer.domElement;
  const dpr = window.devicePixelRatio;
  for (const theme of ["dark", "light"] as const) {
    removePlanes(ctx);
    store.dispatch({ type: "setTheme", theme });
    store.dispatch({ type: "setApplyCuts", on: true });
    store.dispatch({ type: "setShowGizmos", on: true });
    store.dispatch({ type: "setCutFace", on: true });
    store.dispatch({ type: "setDeform", on: false });
    store.dispatch({ type: "setColourBy", by: "group" });
    store.dispatch({ type: "clearSelection" });
    const iso = async () => {
      store.dispatch({ type: "setCamera", to: "iso" });
      store.dispatch({ type: "frameSelection" });
      await settle(150);
      viewport.renderNow();
      await painted();
    };
    await iso();
    const suffix = (theme === "light" ? ".light" : "") + (dpr !== 1 ? `.dpr${dpr}` : "");
    const still = async (name: string) => {
      await settle(200);
      viewport.renderNow();
      await painted();
      await painted();
      await bridge.captureStill(name + suffix);
    };
    const plane = (id: string) => store.get().clip.planes.find((p) => p.id === id)!;
    const layout = (id: string): HandleLayout => {
      viewport.renderNow();
      return viewport.gizmos.layoutOf(id, viewport.gizmoView())!;
    };
    const rect = () => canvas.getBoundingClientRect();
    const client = (p: readonly [number, number]) => ({ x: rect().left + p[0], y: rect().top + p[1] });
    const drawn = () => viewport.gizmoCount;
    const handles = () => viewport.gizmos.handleCount;
    // A function, not the getter: each read is after a gesture the type checker cannot see.
    const mode = (): string | null => viewport.gizmoInput.mode;

    const z = addAt(ctx, [0, 0, 1], 0.55);
    if (!plane(z).gizmo) throw new Error("capture: a new plane is not in edit");
    store.dispatch({ type: "setClipGizmo", id: z, visible: false });
    store.dispatch({ type: "setShowGizmos", on: false });
    viewport.renderNow();
    if (drawn() !== 0) throw new Error(`capture: ${drawn()} traces with "Show traces" off and edit off`);
    await still("cut-0-no-trace");
    store.dispatch({ type: "setShowGizmos", on: true });
    viewport.renderNow();
    if (drawn() !== 1 || handles() !== 0) throw new Error(`capture: at rest ${drawn()} traces and ${handles()} handles, not 1 and 0`);
    await still("cut-1-rest");

    // Hover: the pointer on the trace (a side's midpoint) shows the handles; away from them they go after the grace.
    const l0 = layout(z);
    const [a, b] = [l0.tracePx[0]!, l0.tracePx[1]!];
    pointerAt(ctx, "pointermove", client([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]), canvas);
    await until("capture: the hovered trace to show its handles", () => (viewport.renderNow(), handles() === 1), 3000);
    await still("cut-1-hover");
    pointerAt(ctx, "pointermove", client([4, 4]), canvas);
    await until("capture: the handles to go after the grace", () => (viewport.renderNow(), handles() === 0), 3000);

    // Edit: the handles stay; the same pixel sizes zoomed in and out 4x, and side-on.
    store.dispatch({ type: "setClipGizmo", id: z, visible: true });
    await still("cut-2-edit");
    const target = new THREE.Vector3(...layout(z).anchor);
    const pose = store.get().camera.pose;
    for (const [name, keep] of [["cut-2-edit-zoom-in", 0.25], ["cut-2-edit-zoom-out", 4]] as const) {
      zoomToward(viewport.camera, target, keep);
      viewport.nav.updated();
      await still(name);
      store.dispatch({ type: "setCamera", to: pose! });
      viewport.renderNow();
    }
    store.dispatch({ type: "setCamera", to: "-y" });
    store.dispatch({ type: "frameSelection" });
    await still("cut-2-edit-side");
    await iso();

    // Mid-drag: a real press on the shaft, moved along the arrow on screen, still held. Flipped and
    // without caps, the camera looks into the cut, where the fill lies over the same pixels as before the press.
    store.dispatch({ type: "setCutFace", on: false });
    store.dispatch({ type: "setClipFlipped", id: z, flipped: true });
    await still("cut-3-before-drag");
    const l = layout(z);
    const press = client([l.anchorPx[0] + 0.4 * (l.length - 12) * l.dirPx[0], l.anchorPx[1] + 0.4 * (l.length - 12) * l.dirPx[1]]);
    if (handleHit(l, [press.x - rect().left, press.y - rect().top]) !== "arrow") throw new Error("capture: the shaft press point is not on the shaft");
    const off0 = plane(z).offset;
    pointerAt(ctx, "pointerdown", press, canvas);
    if (mode() !== "translate") throw new Error(`capture: the press on the shaft is ${mode()}, not a translate`);
    for (const t of [4, 8, 12]) pointerAt(ctx, "pointermove", { x: press.x + t * l.dirPx[0], y: press.y + t * l.dirPx[1] }, canvas);
    // Flipped, the arrow points down the stored normal: along it the offset falls.
    if (!(plane(z).offset < off0)) throw new Error(`capture: the drag along the arrow moved the plane from ${off0} to ${plane(z).offset}`);
    if (!viewport.gizmoInput.dragging) throw new Error("capture: the drag ended before its still");
    await still("cut-3-mid-drag");
    pointerAt(ctx, "pointerup", { x: press.x + 12 * l.dirPx[0], y: press.y + 12 * l.dirPx[1] }, canvas);
    store.dispatch({ type: "setClipFlipped", id: z, flipped: false });
    store.dispatch({ type: "setCutFace", on: true });

    // Rotated: a real press on the knob, moved to tilt the normal toward the camera, released.
    const r = layout(z);
    pointerAt(ctx, "pointerdown", client(r.knobPx), canvas);
    if (mode() !== "rotate") throw new Error(`capture: the press on the knob is ${mode()}, not a rotate`);
    const back = new THREE.Vector3(0, 0, 1).applyQuaternion(viewport.camera.quaternion);
    const n0 = new THREE.Vector3(...plane(z).normal);
    const tilt = back.clone().sub(n0.clone().multiplyScalar(back.dot(n0))).normalize();
    const want = n0.clone().multiplyScalar(Math.cos(Math.PI / 6)).addScaledVector(tilt, Math.sin(Math.PI / 6));
    let last = client(r.knobPx);
    for (const t of [0.33, 0.66, 1]) {
      const d = n0.clone().lerp(want, t).normalize();
      last = screenOf(ctx, [r.anchor[0] + r.knobRadius * d.x, r.anchor[1] + r.knobRadius * d.y, r.anchor[2] + r.knobRadius * d.z]);
      pointerAt(ctx, "pointermove", last, canvas);
    }
    pointerAt(ctx, "pointerup", last, canvas);
    const p = plane(z);
    const onPlane = p.normal[0] * r.anchor[0] + p.normal[1] * r.anchor[1] + p.normal[2] * r.anchor[2] - p.offset;
    if (Math.abs(onPlane) > 1e-6 * (store.get().mesh!.radius || 1)) throw new Error(`capture: the rotated plane is ${onPlane} off its anchor`);
    if (!(p.normal[2] < 0.99)) throw new Error(`capture: the knob drag did not tilt the normal (${p.normal.join(", ")})`);
    await still("cut-4-rotated");
    store.dispatch({ type: "setClipPose", id: z, normal: [0, 0, 1], offset: r.anchor[2] });
    store.dispatch({ type: "setClipFlipped", id: z, flipped: true });
    await still("cut-4-flipped");
    store.dispatch({ type: "setClipFlipped", id: z, flipped: false });

    // Face-on: looking down the normal, the arrow is the glyph.
    store.dispatch({ type: "setCamera", to: "top" });
    store.dispatch({ type: "frameSelection" });
    await settle(150);
    if (!layout(z).faceOn) throw new Error(`capture: from the top the arrow is ${layout(z).length} px, not the face-on glyph`);
    await still("cut-5-face-on");
    await iso();

    // Inactive: unchecked, edit off: the dashed idle trace, the model uncut.
    store.dispatch({ type: "setClipGizmo", id: z, visible: false });
    store.dispatch({ type: "setClipActive", id: z, active: false });
    if (viewport.clipCount !== 0) throw new Error(`capture: ${viewport.clipCount} planes cut with the only plane unchecked`);
    await still("cut-6-inactive");
    store.dispatch({ type: "setClipActive", id: z, active: true });

    // A click inside the trace, away from the handles (in edit): the model's pick, and the plane does not move.
    store.dispatch({ type: "setClipGizmo", id: z, visible: true });
    const li = layout(z);
    const corner = li.tracePx[0]!;
    const inside: [number, number] = [li.anchorPx[0] + 0.5 * (corner[0] - li.anchorPx[0]), li.anchorPx[1] + 0.5 * (corner[1] - li.anchorPx[1])];
    if (handleHit(li, inside) !== null || handleDistance(li, inside) <= HIT.stay) throw new Error("capture: the interior press point is on or near a handle");
    const before = JSON.stringify(plane(z));
    pointerAt(ctx, "pointerdown", client(inside), canvas);
    if (viewport.gizmoInput.dragging) throw new Error("capture: a press inside the trace was taken as a gizmo press");
    pointerAt(ctx, "pointerup", client(inside), canvas);
    await until("capture: the interior click to select an element", () => store.get().selection.decls.length > 0, 3000);
    if (JSON.stringify(plane(z)) !== before) throw new Error("capture: the interior click moved the plane");
    await still("cut-7-press-interior");
    store.dispatch({ type: "clearSelection" });

    // The caps, no contour: the theme's capFill bounded by the capEdge outline (flipped, so the cap faces the iso camera).
    store.dispatch({ type: "setClipGizmo", id: z, visible: false });
    store.dispatch({ type: "setClipFlipped", id: z, flipped: true });
    await until("capture: the caps to settle", () => viewport.capsSettled(), 5000);
    if (store.get().mesh!.counts.solidCells > 0 && viewport.capCount < 1) throw new Error("capture: no cap on a solid cut");
    await still("cut-8-caps");
    pointerAt(ctx, "pointermove", client([4, 4]), canvas);
    removePlanes(ctx);
  }
  store.dispatch({ type: "setTheme", theme: "dark" });
  store.dispatch({ type: "frameSelection" });
}
