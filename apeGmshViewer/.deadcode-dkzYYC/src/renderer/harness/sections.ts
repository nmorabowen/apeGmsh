// The capture harness (VH1, #2865): the section-plane stills (D7): cut-face caps and clip planes (the plane visuals: ./cuts.ts).

import * as THREE from "three";
import { contourFieldsOf, contourView, deformOf } from "../../state/selectors.ts";
import { zoomToward } from "../navigation.ts";
import { painted, until, type HarnessContext } from "./context.ts";
import { addAt, placeAt, removePlanes } from "./planes.ts";
import { clipMissTarget, marker, pointerAt, screenOf } from "./pointer.ts";
import { contourShown, deformShown } from "./shown.ts";
import { capsStillProblem } from "./verdicts.ts";
import { pickStageDefault } from "./reset.ts";

/**
 * The V4e3 cut-face stills (D7), by a fixed rule. On a model with volumetric
 * cells, on the results stage with the most steps whose deformed shape can be
 * drawn: one Z plane keeping the lower 40 % (the cut V4e1's clip-2 showed
 * hollow), its cap a flat fill (coloured by group); the same cap carrying the
 * contour; an X plane at 30 % added, the two caps trimming each other; the
 * deformed (scale 10) contoured model at the last step, cut by a Y plane at 50
 * % and an X plane at 45 % (V4e1's clip-12, now filled); and "Contour on cut
 * face" off, the same cut hollow again. On a model with no volumetric cell
 * (a shell, a frame): one Z plane at 50 % and the planes panel saying the
 * mesh gets no cap. Each still waits until the caps show what the state asks
 * for and checks their count. `<out>.caps-<n>-<what>.png`.
 */
export async function captureCaps(ctx: HarnessContext, settle: (ms?: number) => Promise<unknown>, width: number, height: number) {
  const { store, viewport, bridge } = ctx;
  const s0 = store.get();
  if (!s0.mesh) return;
  if (typeof bridge.captureResize === "function") await bridge.captureResize(width, height);
  removePlanes(ctx);
  store.dispatch({ type: "setApplyCuts", on: true });
  store.dispatch({ type: "setCutFace", on: true });
  store.dispatch({ type: "setShowGizmos", on: true });
  store.dispatch({ type: "setDeform", on: false });
  store.dispatch({ type: "setColourBy", by: "group" });
  store.dispatch({ type: "clearSelection" });
  const still = async (name: string, caps: number) => {
    const ok = () => deformShown(ctx) && (store.get().visibility.colourBy !== "contour" || contourShown(ctx)) && viewport.capsSettled() && viewport.capCount === caps;
    await until(() => {
      const v = contourView(store.get());
      return capsStillProblem(name, {
        caps: viewport.capCount,
        want: caps,
        settled: viewport.capsSettled(),
        deformShown: deformShown(ctx),
        contourWanted: store.get().visibility.colourBy === "contour",
        contourShown: contourShown(ctx),
        contour: "reason" in v ? `${v.state}: ${v.reason}` : v.state,
      });
    }, ok);
    await settle(150);
    viewport.renderNow();
    await painted();
    await painted();
    await bridge.captureStill(name);
  };
  if (s0.mesh.counts.solidCells === 0) {
    store.dispatch({ type: "frameSelection" });
    addAt(ctx, [0, 0, 1], 0.5);
    const note = document.querySelector("#planes .planes-capnote");
    if (!note?.textContent) throw new Error("capture: the planes panel does not say this mesh gets no cap");
    await still("caps-0-no-volumetric-cells", 0);
    removePlanes(ctx);
    return;
  }
  const stages = s0.results?.stages ?? [];
  let best = -1;
  stages.forEach((st, i) => {
    store.dispatch({ type: "setPhase", at: { kind: "results", stage: i, step: 0 } });
    if (deformOf(store.get()).ok && (best < 0 || st.time.length >= stages[best]!.time.length)) best = i;
  });
  if (best < 0) return;
  const last = stages[best]!.time.length - 1;
  store.dispatch({ type: "setPhase", at: { kind: "results", stage: best, step: 0 } });
  if (last > 0) store.dispatch({ type: "setResultStep", step: last });
  store.dispatch({ type: "frameSelection" });
  const z = addAt(ctx, [0, 0, 1], 0.4);
  store.dispatch({ type: "setClipFlipped", id: z, flipped: true });
  await still("caps-1-flat-fill", 1);
  store.dispatch({ type: "setColourBy", by: "contour" });
  pickStageDefault(store);
  await still("caps-2-contour", 1);
  addAt(ctx, [1, 0, 0], 0.3);
  await still("caps-3-two-planes-trimmed", 2);
  removePlanes(ctx);
  store.dispatch({ type: "setDeform", on: true });
  store.dispatch({ type: "setReferenceGhost", on: true });
  store.dispatch({ type: "setDeformScale", scale: 10 });
  addAt(ctx, [0, 1, 0], 0.5);
  addAt(ctx, [1, 0, 0], 0.45);
  await still(`caps-4-deformed-contour-step${last + 1}`, 2);
  store.dispatch({ type: "setCutFace", on: false });
  await still("caps-5-cut-face-off", 0);
  store.dispatch({ type: "setCutFace", on: true });
  // #1924: every solid cell hidden, the panel saying why there is no cap.
  store.dispatch({ type: "setHidden", decls: Object.values(store.get().decls).filter((d) => d.kind === "physical_group").map((d) => d.path), hidden: true });
  await still("caps-6-all-cells-hidden", 0);
  if (!document.querySelector("#planes .planes-capnote")?.textContent?.includes("every volumetric cell is hidden")) throw new Error("capture: the planes panel does not say every solid cell is hidden");
  store.dispatch({ type: "showAll" });
  removePlanes(ctx);
  store.dispatch({ type: "setDeform", on: false });
  store.dispatch({ type: "setColourBy", by: "group" });
}

/**
 * The V4e1 section-plane stills (D7), by a fixed rule so no flag is needed:
 * on the results stage with the most steps (the last of a tie) whose
 * deformed shape can be drawn, at its last step, coloured by group,
 * undeformed: the model before any plane; one Z plane, flipped to keep the
 * lower 40 %, so the solid shows hollow from above (no caps until V4e3); an
 * X plane at 30 % added (a corner cut); the Z plane flipped back; its offset moved to
 * 75 %; the panel with the X plane's Custom normal fields open on (1, 1, 0);
 * six planes, each 10 % inside a face of the box; a 7th refused with its
 * notice. Then a click that misses cut-away geometry: a plane along the view
 * cuts away the nearer half (on a planar model shown in plan, which lies in
 * that plane, the first axis plane through the centre that cuts something
 * away), and a scripted click on an element of that half is a miss (the ring
 * marks where it clicked); the same click with "Apply cuts" off selects it.
 * Then the deformed (scale 10, ghost on), contoured
 * model cut by a Y plane (the half nearer the camera gone) and an X plane at
 * 45 %, at the first and the last step of the scrub (the shear carries more
 * of it through the X plane), and that last still at 1280 px. Plane offsets
 * avoid the mesh's own face planes, where a cut coincides with a face.
 * `<out>.clip-<n>-<what>.png`.
 */
export async function captureClip(ctx: HarnessContext, settle: (ms?: number) => Promise<unknown>, width: number, height: number) {
  const { store, viewport, bridge } = ctx;
  const s0 = store.get();
  if (!s0.results || !s0.mesh || !s0.phase.axis.some((k) => k.kind === "results")) return;
  const stages = s0.results.stages;
  const usable = (i: number) => {
    store.dispatch({ type: "setPhase", at: { kind: "results", stage: i, step: 0 } });
    return deformOf(store.get()).ok;
  };
  let best = -1;
  stages.forEach((st, i) => {
    if (usable(i) && (best < 0 || st.time.length >= stages[best]!.time.length)) best = i;
  });
  if (best < 0) return;
  if (typeof bridge.captureResize === "function") await bridge.captureResize(width, height);
  const last = stages[best]!.time.length - 1;
  removePlanes(ctx);
  store.dispatch({ type: "setApplyCuts", on: true });
  // V4e3: these are the V4e1 stills, caps off (the hollow cut they show is what the caps fill: captureCaps).
  store.dispatch({ type: "setCutFace", on: false });
  store.dispatch({ type: "setDeform", on: false });
  store.dispatch({ type: "setColourBy", by: "group" });
  store.dispatch({ type: "clearSelection" });
  store.dispatch({ type: "setPhase", at: { kind: "results", stage: best, step: 0 } });
  if (last > 0) store.dispatch({ type: "setResultStep", step: last });
  store.dispatch({ type: "frameSelection" });
  const still = async (name: string) => {
    await until(`capture ${name}: the step to show`, () => deformShown(ctx) && (store.get().visibility.colourBy !== "contour" || contourShown(ctx)));
    await settle(150);
    viewport.renderNow();
    await painted();
    await painted();
    await bridge.captureStill(name);
  };
  await still("clip-1-before");
  const z = addAt(ctx, [0, 0, 1], 0.4);
  store.dispatch({ type: "setClipFlipped", id: z, flipped: true });
  await still("clip-2-z-plane-hollow");
  const x = addAt(ctx, [1, 0, 0], 0.3);
  await still("clip-3-corner-two-planes");
  store.dispatch({ type: "setClipFlipped", id: z, flipped: false });
  await still("clip-4-z-flipped-back");
  placeAt(ctx, z, 0.75);
  await still("clip-5-z-offset-75");
  store.dispatch({ type: "setClipNormal", id: x, normal: [1, 1, 0] });
  await still("clip-6-panel-custom-normal");
  removePlanes(ctx);
  for (const n of [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]] as const) addAt(ctx, n, 0.1);
  await still("clip-7-six-planes");
  store.dispatch({ type: "addClipPlane", normal: [1, 0, 1] });
  if (store.get().clip.notice === null) throw new Error("capture: a 7th plane was not refused");
  await still("clip-8-seventh-refused");

  // The pick that misses cut-away geometry. The view normal through the centre cuts away the near half of a
  // body; a planar model shown in plan lies in that plane, where nothing is cut away (#2707), so the axis
  // normals through the centre are tried next, until one cuts away something a click can reach.
  let target: ReturnType<typeof clipMissTarget> = null;
  const normals: [number, number, number][] = [[...viewport.viewNormal()] as [number, number, number], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
  for (const normal of normals) {
    removePlanes(ctx);
    store.dispatch({ type: "addClipPlane", normal });
    target = clipMissTarget(ctx);
    if (target) break;
  }
  if (!target) throw new Error("capture: no element of the cut-away half answers a click with the cuts off");
  const marker = document.createElement("div");
  marker.style.cssText =
    `position: fixed; left: ${target.x - 9}px; top: ${target.y - 9}px; width: 18px; height: 18px; border-radius: 50%;` +
    "border: 3px solid var(--accent); pointer-events: none; z-index: 10;";
  const label = document.createElement("div");
  label.style.cssText = `position: fixed; left: ${target.x + 16}px; top: ${target.y - 10}px; padding: 2px 6px; border-radius: 5px; font: 600 12px var(--font); color: var(--text); background: var(--panel); border: 1px solid var(--line); pointer-events: none; z-index: 10;`;
  document.body.append(marker, label);
  const click = () => {
    const pick = viewport.pickAt(target.x, target.y);
    store.dispatch(pick ? { type: "select", pick } : { type: "clearSelection" });
    return pick;
  };
  const miss = click();
  if (miss) throw new Error(`capture: the click on cut-away geometry picked ${miss.decl}`);
  label.textContent = "click: miss (the face hit first is cut away; no pick-through)";
  await still("clip-9-pick-miss-cut-away");
  store.dispatch({ type: "setApplyCuts", on: false });
  const hit = click();
  if (hit?.decl !== target.decl) throw new Error(`capture: with the cuts off the click picked ${hit?.decl ?? "nothing"}, not ${target.decl}`);
  label.textContent = "the same click, Apply cuts off: picked";
  await settle(900);
  await still("clip-10-pick-cuts-off");
  marker.remove();
  label.remove();
  store.dispatch({ type: "clearSelection" });
  store.dispatch({ type: "setApplyCuts", on: true });
  removePlanes(ctx);

  // The deformed, contoured (and stage-activated) model cut while scrubbing.
  store.dispatch({ type: "setPhase", at: { kind: "results", stage: best, step: 0 } });
  store.dispatch({ type: "setDeform", on: true });
  store.dispatch({ type: "setReferenceGhost", on: true });
  store.dispatch({ type: "setDeformScale", scale: 10 });
  store.dispatch({ type: "setColourBy", by: "contour" });
  pickNodalContour(store);
  addAt(ctx, [0, 1, 0], 0.5);
  addAt(ctx, [1, 0, 0], 0.45);
  await still("clip-11-deformed-contour-step1");
  if (last > 0) store.dispatch({ type: "setResultStep", step: last });
  await still(`clip-12-deformed-contour-step${last + 1}`);
  if (typeof bridge.captureResize === "function") {
    await bridge.captureResize(1280, height);
    await settle();
    store.dispatch({ type: "frameSelection" });
    await still(`clip-13-deformed-contour-step${last + 1}.1280`);
  }
  removePlanes(ctx);
  store.dispatch({ type: "setDeform", on: false });
  store.dispatch({ type: "setColourBy", by: "group" });
  store.dispatch({ type: "setCutFace", on: true });
}

/**
 * #3079: colour by the first nodal field of the stage on screen (its first component), not by the pick the
 * sequence before left. captureElements leaves its element field, which an unverified file refuses, and a refused
 * contour never shows a step, so a still that waits for one fails. False when the stage has no nodal field.
 */
export function pickNodalContour(store: HarnessContext["store"]): boolean {
  const nf = contourFieldsOf(store.get())?.fields[0];
  if (!nf?.components[0]) return false;
  store.dispatch({ type: "setContourField", source: "nodal", field: nf.name, component: nf.components[0].key });
  return true;
}
