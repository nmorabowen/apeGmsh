// #3412 through the real (headless) Viewport: the mesh, the contoured section cap and the planes panel's sentence
// after a results step read that failed for good, and after one that is asked again because the file changed.

import assert from "node:assert/strict";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import type { SceneInputs } from "../../src/renderer/sceneInputs.ts";
import { contourFieldsOf, contourView, cutFaceNote, deformView } from "../../src/state/selectors.ts";
import { opened, until } from "../contour/harness.ts";
import { settle, viewportOver } from "./headless.ts";

type H = Awaited<ReturnType<typeof opened>>;


/** A contoured cap (displacement_x, the step's range) over the deformed column at stage 2 step 2, drawn by the real Viewport. */
async function contouredCapRig() {
  const h = await opened();
  const v = viewportOver(h);
  const D = (e: Parameters<typeof h.store.dispatch>[0]) => h.store.dispatch(e);
  D({ type: "setDeformScale", scale: 40 });
  D({ type: "addClipPlane", normal: [1, 0, 0] });
  D({ type: "setClipOffset", id: h.store.get().clip.planes.at(-1)!.id, offset: 0.5 });
  D({ type: "setColourBy", by: "contour" });
  D({ type: "setContourField", field: "displacement", component: "displacement_x" });
  D({ type: "setContourRange", range: "step" });
  D({ type: "setPhase", at: { kind: "results", stage: 2, step: 2 } });
  D({ type: "setDeform", on: true });
  await settle(h, v.viewport, "stage 2 step 2");
  await until(() => v.viewport.capsSettled() && v.viewport.capCount === 1, "the contoured cap");
  const x = () => (v.viewport as unknown as { x: SceneInputs }).x;
  assert.notEqual(x().positions!.key, "base", "precondition: the mesh is deformed");
  return { h, v, x };
}

/** Make every read of a step answer `answers` in turn, the last one repeated; `null` is the real reader. */
function readingSteps(h: H, answers: readonly ({ error: string; changed?: true } | null)[]) {
  const real = h.host.readStep.bind(h.host);
  type Req = Parameters<typeof real>[0];
  let n = 0;
  h.host.readStep = ((req: Req) => {
    const a = answers[Math.min(n++, answers.length - 1)];
    return a ? { ok: false, seq: req.seq, ...a } : real(req);
  }) as unknown as typeof real;
  return () => (h.host.readStep = real);
}

/** Every distinct deformed-shape state and mesh shape (`base` or `deformed`) from here on. */
function watching(rig: Awaited<ReturnType<typeof contouredCapRig>>) {
  const seen = new Set<string>();
  const off = rig.h.store.subscribe((s) => void seen.add(`${deformView(s).state} ${rig.x().positions?.key === "base" ? "base" : "deformed"}`));
  return { seen, off };
}

test("#3412: a contoured cap after a failed step read goes with the mesh, says why, and settles", async () => {
  const rig = await contouredCapRig();
  const { h, v, x } = rig;
  const restore = readingSteps(h, [{ error: "the step is truncated" }]);
  h.store.dispatch({ type: "setResultStep", step: 0 });
  await until(() => h.store.get().resultStep?.status === "failed", "the step read to fail");
  await until(() => v.viewport.capsSettled(), "the caps to settle");
  assert.equal(x().positions!.key, "base");
  assert.equal(v.viewport.capCount, 0, "no cap of the step left over the undeformed mesh");
  const why = "No cap: the results step could not be read: the step is truncated";
  assert.equal(cutFaceNote(h.store.get()), why);
  restore();
  h.store.dispatch({ type: "setResultStep", step: 1 });
  await until(() => v.viewport.capsSettled() && v.viewport.capCount === 1, "the next step's cap");
  assert.equal(cutFaceNote(h.store.get()), null);
  v.dispose();
  h.effects.dispose();
});

test("#3412: a read refused because the file changed is asked again: the shape and its cap are held, never refused", async () => {
  const rig = await contouredCapRig();
  const { h, v } = rig;
  const w = watching(rig);
  readingSteps(h, [{ error: "changed on disk", changed: true }, null]);
  h.store.dispatch({ type: "setResultStep", step: 0 });
  await until(() => h.store.get().resultStep?.status === "ready" && deformView(h.store.get()).state === "ready" && v.viewport.capsSettled(), "the file and its step read again");
  w.off();
  assert.equal(v.viewport.capCount, 1);
  assert.deepEqual([...w.seen].filter((x) => x.startsWith("refused") || x.endsWith("base")), [], JSON.stringify([...w.seen]));
  v.dispose();
  h.effects.dispose();
});

test("#3412: the file read again and its step refused for good: refused with that reason, never loading", async () => {
  const rig = await contouredCapRig();
  const { h, v, x } = rig;
  readingSteps(h, [{ error: "changed on disk", changed: true }, { error: "the step is truncated" }]);
  h.store.dispatch({ type: "setResultStep", step: 0 });
  await until(() => deformView(h.store.get()).state === "refused" && v.viewport.capsSettled(), "the refusal");
  assert.deepEqual(deformView(h.store.get()), { state: "refused", reason: "the step is truncated" });
  assert.equal(x().positions!.key, "base");
  assert.equal(v.viewport.capCount, 0);
  v.dispose();
  h.effects.dispose();
});

test("#3412: the file read again fails: nothing stays loading", async () => {
  const rig = await contouredCapRig();
  const { h, v } = rig;
  readingSteps(h, [{ error: "changed on disk", changed: true }]);
  h.host.open = (async () => ({ ok: false, error: "the file is gone" })) as unknown as typeof h.host.open;
  h.store.dispatch({ type: "setResultStep", step: 0 });
  await until(() => h.store.get().artifacts.results?.status === "failed" && v.viewport.capsSettled(), "the failed re-read");
  const d = deformView(h.store.get());
  assert.equal(d.state, "unavailable", JSON.stringify(d));
  v.dispose();
  h.effects.dispose();
});

test("#3412: an element contour's cap after a failed step read is gone, and the panel says why", async () => {
  const at = (n: string) => fileURLToPath(new URL(`../../fixtures/${n}`, import.meta.url));
  const h = await opened(at("elem_solid.h5"), at("elem_solid.results.h5"));
  const v = viewportOver(h);
  const field = contourFieldsOf({ ...h.store.get(), phase: { ...h.store.get().phase, at: { kind: "results", stage: 0, step: 0 } } })!.elements[0]!;
  h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 0, step: 0 } });
  h.store.dispatch({ type: "addClipPlane", normal: [1, 0, 0] });
  h.store.dispatch({ type: "setColourBy", by: "contour" });
  h.store.dispatch({ type: "setContourField", field: field.name, component: field.components[0]!.key, source: "element" });
  h.store.dispatch({ type: "setContourRange", range: "step" });
  await settle(h, v.viewport, "the element contour");
  await until(() => v.viewport.capsSettled() && v.viewport.capCount === 1, "the element contour's cap");
  assert.equal(contourView(h.store.get()).state, "element", "precondition");
  readingSteps(h, [{ error: "the step is truncated" }]);
  h.store.dispatch({ type: "setResultStep", step: 1 });
  await until(() => h.store.get().resultStep?.status === "failed" && v.viewport.capsSettled(), "the step read to fail");
  assert.equal(contourView(h.store.get()).state, "element", "precondition: still an element contour");
  assert.equal(v.viewport.capCount, 0);
  assert.equal(cutFaceNote(h.store.get()), "No cap: the results step could not be read: the step is truncated");
  v.dispose();
  h.effects.dispose();
});
