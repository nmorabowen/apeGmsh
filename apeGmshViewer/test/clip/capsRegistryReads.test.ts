// The caps under the layer registry (ADR 0145 S6, review of PR 3423): a state slice the caps' contour reads, replaced
// with no SceneInputs field replaced, must sync the caps again. `contourView` reads `s.variants.shown` whenever the
// surfaces are coloured by the contour, so a compare user result shown or hidden (`showCompareUser`, which replaces only
// `variants`) changes what the caps colour. Were `variants` not a declared read of the caps, the registry would skip
// that sync and the caps would stay in the colours of the state before (and `capsSettled` false, so a harness waiting
// on it times out). The registry runs here with the caps alone; a fresh CapLayer synced on the same state is the oracle.

import assert from "node:assert/strict";
import { test } from "node:test";
import { CapLayer } from "../../src/renderer/caps.ts";
import type { StepValues } from "../../src/renderer/contour.ts";
import { LAYER_SPECS, LayerSet, type LayerContext } from "../../src/renderer/layers/registry.ts";
import { nextSceneInputs, type HeldSources, type SceneInputs } from "../../src/renderer/sceneInputs.ts";
import { contourView } from "../../src/state/selectors.ts";
import type { State } from "../../src/state/types.ts";
import { opened, until } from "../contour/harness.ts";

test("the registry syncs the caps again when only the compare user result shown is replaced", async () => {
  const h = await opened();
  h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 2, step: 1 } });
  h.store.dispatch({ type: "setColourBy", by: "contour" });
  h.store.dispatch({ type: "setContourField", field: "displacement", component: "displacement_x" });
  h.store.dispatch({ type: "addClipPlane", normal: [0, 0, -1] });
  h.store.dispatch({ type: "setClipOffset", id: h.store.get().clip.planes.at(-1)!.id, offset: -2.2 });
  await until(() => {
    const s = h.store.get();
    const v = contourView(s);
    const st = h.effects.currentStep();
    return v.state === "ready" && v.stepMeasured && st?.stage === 2 && st.step === 1 && s.resultStep?.status === "ready";
  }, "step shown");
  const src: HeldSources = {
    step: () => h.effects.currentStep() as unknown as StepValues | null,
    displacement: () => h.effects.currentDisplacement(),
    lineDiagram: () => null,
    combination: () => null,
    userResult: () => null,
    difference: () => null,
    stations: () => h.effects.stationsOfStep(),
  };
  const c: LayerContext = { blobs: h.blobs, dragging: false, report: () => {} };
  const set = new LayerSet({ caps: LAYER_SPECS.caps });
  const s0 = h.store.get();
  const x0 = nextSceneInputs(null, s0, h.blobs, src);
  set.sync(s0, x0, c);
  assert.ok(set.layers.caps.count > 0 && set.layers.caps.settledFor(s0, x0), "the caps are drawn and settled at the nodal contour");
  // What showCompareUser does to the state ({ ...s, variants }): no fixture here has a compare set to read one from.
  const s1 = { ...s0, variants: { ...s0.variants, shown: { name: "u", component: "c" } } } as State;
  const x1: SceneInputs = nextSceneInputs(x0, s1, h.blobs, src);
  assert.notEqual(contourView(s1).state, contourView(s0).state, "the contour shown changed");
  set.sync(s1, x1, c);
  const fresh = new CapLayer();
  fresh.sync(s1, h.blobs, x1, false);
  assert.equal(fresh.settledFor(s1, x1), true, "a fresh cap layer settles on the new state");
  assert.equal(set.layers.caps.settledFor(s1, x1), true, "the registry's caps show the new state, as the fresh ones do");
  assert.equal(set.layers.caps.count, fresh.count);
  assert.equal(set.layers.caps.note, fresh.note);
  fresh.dispose();
  set.dispose();
});
