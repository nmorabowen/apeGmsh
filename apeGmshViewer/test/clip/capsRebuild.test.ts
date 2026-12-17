// ADR 0145 S5 (D2): the caps slice again when one of the objects they read is replaced, and only then. They hold no key
// of their own, so each object they read is a term of `capReads`, and each term is load-bearing: this table replaces
// one input at a time (an equal copy, or a changed value), and the layer must slice again; with none replaced it must
// not. A term deleted from `capReads` turns its row red. (Not covered here: what a term means, which test/clip/caps.test.ts
// and test/contract hold over real moves; the planes' and the hidden set's rows run on the whole.)

import assert from "node:assert/strict";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { CapLayer } from "../../src/renderer/caps.ts";
import type { SceneInputs } from "../../src/renderer/sceneInputs.ts";
import { contourKeysOf } from "../../src/state/contour.ts";
import type { State } from "../../src/state/types.ts";
import { contourView } from "../../src/state/selectors.ts";
import { opened, until } from "../contour/harness.ts";
import { capsOver } from "../sceneFeed.ts";

type Replace = (s: State, x: SceneInputs) => [State, SceneInputs];

/** `s` with the contour `c`, its step measured under the key `c` gives (a view with no range for its key waits, and a wait keeps what was drawn). */
function withRange(s: State, c: State["contour"]): State {
  const key = contourKeysOf({ ...s, contour: c })!.step;
  return { ...s, contour: { ...c, stepRange: { ...s.contour.stepRange!, key } } };
}

/** The terms of the slice, one input each: how to replace just that input. */
const CASES: [string, Replace][] = [
  // A plane moved: what the planes cut is the half-spaces, so an equal copy is not a term (the test below).
  ["the planes", (s, x) => [s, { ...x, planes: { ...x.planes, planes: x.planes.planes.map((p) => ({ ...p, offset: p.offset + 0.1 })) } }]],
  ["the mesh", (s, x) => [{ ...s, mesh: { ...s.mesh! } }, x]],
  ["the declarations", (s, x) => [{ ...s, decls: { ...s.decls } }, x]],
  ["the blocks", (s, x) => [{ ...s, blocks: { ...s.blocks } }, x]],
  ["the drawn set", (s, x) => [s, { ...x, drawn: { ...x.drawn! } }]],
  ["the positions", (s, x) => [s, { ...x, points: { ...x.points! } }]],
  ["the step's data", (s, x) => [s, { ...x, held: { ...x.held, step: { ...x.held.step! } } }]],
  ["the contour's read count", (s, x) => [withRange(s, { ...s.contour, reads: s.contour.reads + 1 }), x]],
  ["the contour's step key", (s, x) => [withRange(s, { ...s.contour, component: "displacement_y" }), x]],
];

test("S5: the caps slice again when an object they read is replaced, and not otherwise", async () => {
  const h = await opened();
  try {
    h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 2, step: 1 } });
    // Undeformed: a replaced read count would name a displacement that is not here, and the caps would wait for it (as they should).
    h.store.dispatch({ type: "setColourBy", by: "contour" });
    h.store.dispatch({ type: "setContourField", field: "displacement", component: "displacement_x" });
    h.store.dispatch({ type: "setContourRange", range: "step" });
    h.store.dispatch({ type: "addClipPlane", normal: [1, 0, 0] });
    h.store.dispatch({ type: "setClipOffset", id: h.store.get().clip.planes.at(-1)!.id, offset: 0.5 });
    await until(() => {
      const v = contourView(h.store.get());
      const st = h.effects.currentStep();
      return v.state === "ready" && v.stepMeasured && st?.step === 1 && h.store.get().resultStep?.status === "ready";
    }, "the step shown");
    const feed = capsOver(h);
    const s = h.store.get();
    const x = feed.x();
    const failures: string[] = [];
    for (const [what, replace] of CASES) {
      const caps = new CapLayer();
      caps.sync(s, h.blobs, x, false);
      assert.equal(caps.count, 1, "the first sync draws the cap");
      const first = caps.slices;
      caps.sync(s, h.blobs, x, false);
      if (caps.slices !== first) failures.push(`${what}: a second sync with every input the same sliced again`);
      const [s2, x2] = replace(s, x);
      caps.sync(s2, h.blobs, x2, false);
      if (caps.slices === first) failures.push(`${what}: replaced, and the caps kept what they drew`);
      caps.dispose();
    }
    assert.deepEqual(failures, [], failures.join("\n"));
  } finally {
    h.effects.dispose();
    h.host.close();
  }
});

test("S5: a flat fill follows neither the step's data nor a recolour: it is sliced once for the planes", async () => {
  const h = await opened();
  try {
    h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 2, step: 1 } });
    h.store.dispatch({ type: "addClipPlane", normal: [1, 0, 0] });
    h.store.dispatch({ type: "setClipOffset", id: h.store.get().clip.planes.at(-1)!.id, offset: 0.5 });
    await until(() => h.effects.currentStep()?.step === 1, "the step shown");
    const s = h.store.get();
    const x = capsOver(h).x();
    const caps = new CapLayer();
    caps.sync(s, h.blobs, x, false);
    assert.equal(caps.count, 1);
    const first = caps.slices;
    const step = x.held.step!;
    caps.sync(s, h.blobs, { ...x, held: { ...x.held, step: { ...step } } }, false);
    assert.equal(caps.slices, first, "the step's data is not read by a flat fill with no deformed shape");
    caps.dispose();
  } finally {
    h.effects.dispose();
    h.host.close();
  }
});

test("S5: an element field's caps slice again for the step's data too", async () => {
  const fx = (name: string) => fileURLToPath(new URL(`../../fixtures/${name}`, import.meta.url));
  const h = await opened(fx("extrap_solid.h5"), fx("extrap_solid.results.h5"));
  try {
    h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 0, step: 0 } });
    h.store.dispatch({ type: "setColourBy", by: "contour" });
    h.store.dispatch({ type: "setContourRange", range: "step" });
    h.store.dispatch({ type: "setContourField", field: "stress", component: "stress_xx", source: "element" });
    h.store.dispatch({ type: "setContourGauss", mode: "cell" });
    h.store.dispatch({ type: "addClipPlane", normal: [0.31, 0.47, 0.83] });
    await until(() => {
      const v = contourView(h.store.get());
      const st = h.effects.currentStep();
      return v.state === "element" && v.stepMeasured && st?.step === 0 && st.element === "stress_xx";
    }, "the element field's step");
    const s = h.store.get();
    const x = capsOver(h).x();
    const caps = new CapLayer();
    caps.sync(s, h.blobs, x, false);
    assert.equal(caps.count, 1);
    const first = caps.slices;
    caps.sync(s, h.blobs, x, false);
    assert.equal(caps.slices, first, "nothing replaced: not sliced again");
    caps.sync(s, h.blobs, { ...x, held: { ...x.held, step: { ...x.held.step! } } }, false);
    assert.equal(caps.slices, first + 1, "the step's data replaced: sliced again");
    caps.dispose();
  } finally {
    h.effects.dispose();
    h.host.close();
  }
});

test("S5: an event that replaces the clip state and moves no plane costs no slice, and hides no cap that waits", async () => {
  const h = await opened();
  try {
    h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 2, step: 1 } });
    h.store.dispatch({ type: "setColourBy", by: "contour" });
    h.store.dispatch({ type: "setContourField", field: "displacement", component: "displacement_x" });
    h.store.dispatch({ type: "setContourRange", range: "step" });
    h.store.dispatch({ type: "addClipPlane", normal: [1, 0, 0] });
    const id = h.store.get().clip.planes.at(-1)!.id;
    h.store.dispatch({ type: "setClipOffset", id, offset: 0.5 });
    await until(() => {
      const v = contourView(h.store.get());
      return v.state === "ready" && v.stepMeasured && h.effects.currentStep()?.step === 1 && h.store.get().resultStep?.status === "ready";
    }, "the step shown");
    const feed = capsOver(h);
    const caps = new CapLayer();
    feed.sync(caps);
    assert.equal(caps.count, 1, "the cap is drawn");
    const first = caps.slices;
    const events = [
      { type: "setClipGizmo", id, visible: false },
      { type: "setShowGizmos", on: false },
      { type: "setShowGrid", on: true },
      // No building view here: refused, the clip state is replaced by one with a notice.
      { type: "setBuildingOtherSide", on: true },
      // A refused clip event writes the notice, too.
      { type: "setClipNormal", id, normal: [0, 0, 0] },
    ] as const;
    for (const e of events) {
      const before = h.store.get().clip;
      h.store.dispatch(e);
      assert.notEqual(h.store.get().clip, before, `${e.type} replaces the clip state (else this row proves nothing)`);
      feed.sync(caps);
      assert.equal(caps.slices, first, `${e.type}: moved no plane, so sliced no cap`);
      assert.equal(caps.count, 1);
    }
    // While the next step is on its way the caps are kept: such an event hides none.
    h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 2, step: 2 } });
    h.store.dispatch({ type: "setShowGizmos", on: true });
    feed.sync(caps);
    assert.equal(caps.root.visible, true, "the caps wait for the step on their own planes, and stay on screen");
    assert.equal(caps.slices, first, "no slice while it waits");
    caps.dispose();
  } finally {
    h.effects.dispose();
    h.host.close();
  }
});
