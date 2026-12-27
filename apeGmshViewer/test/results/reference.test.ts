// A results step pinned as the reference (the phase bar's pin): the step shown is read minus it, by node and by
// element id, so the deformed shape and every contour show the change from it.
//
// The oracles are the fixtures' closed forms (test/contour/harness.ts `closedForm`, test/contour/elements.test.ts
// `cellValue`), never the code under test: contour_staged's displacement at a node is a function of its
// coordinates, the stage and the step; elem_staged's stress at an element of its id, the step and the stage.

import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import { test } from "node:test";
import { relativeGauss, relativeNodal } from "../../src/effects/reference.ts";
import { BlobStore } from "../../src/state/blobs.ts";
import { contourKeysOf, rangeKindOf, rangeOptionsOf } from "../../src/state/contour.ts";
import { referenceKeyOf } from "../../src/state/reference.ts";
import { contourView, deformOf, referenceLabelOf } from "../../src/state/selectors.ts";
import { reduce } from "../../src/state/store.ts";
import type { ResultsStage } from "../../src/state/types.ts";
import { closedForm, opened, STAGED, STAGES, until } from "../contour/harness.ts";

const STAGED_ELEMENTS = fileURLToPath(new URL("../../fixtures/elem_staged.results.h5", import.meta.url));
const close = (a: number, b: number) => Math.abs(a - b) <= 1e-12 * Math.max(1, Math.abs(b));

type H = Awaited<ReturnType<typeof opened>>;

/** Show `stage`/`k` and wait until its step data (and the range of the contour shown) landed. */
async function show(h: H, stage: number, k: number): Promise<void> {
  h.store.dispatch({ type: "setPhase", at: { kind: "results", stage, step: 0 } });
  if (k) h.store.dispatch({ type: "setResultStep", step: k });
  await until(() => {
    const st = h.effects.currentStep();
    const v = contourView(h.store.get());
    return st?.stage === stage && st.step === k && (v.state !== "ready" && v.state !== "element" ? true : v.stepMeasured);
  }, `step ${k} of stage ${stage}`);
}

test("pinned: the nodal values are the step minus the reference, by node id; unpinned, as stored again", async () => {
  const h = await opened();
  h.store.dispatch({ type: "setColourBy", by: "contour" });
  h.store.dispatch({ type: "setContourRange", range: "step" });
  // The reference: the last step of stage `base`.
  const rs = 0, rk = STAGES[rs].T - 1;
  await show(h, rs, rk);
  h.store.dispatch({ type: "setReference", at: { stage: rs, step: rk } });
  assert.equal(referenceLabelOf(h.store.get()), "base, step 3");
  const ss = 2, sk = 1;
  await show(h, ss, sk);
  const s = h.store.get();
  const st = s.results!.stages[ss]!;
  const ids = h.blobs.get(st.nodeIds!) as Float64Array;
  const xyz = h.blobs.get(s.mesh!.nodes!.xyz) as Float64Array;
  const row = new Map<number, number>();
  (h.blobs.get(s.mesh!.nodes!.ids) as Float64Array).forEach((id, j) => row.set(id, j));
  const data = h.effects.currentStep()!;
  const comps = ["displacement_x", "displacement_y", "displacement_z"];
  let checked = 0;
  ids.forEach((id, i) => {
    const j = row.get(id)!;
    const x = xyz[3 * j]!, z = xyz[3 * j + 2]!;
    const now = closedForm(x, z, ss, sk, STAGES[ss].T), ref = closedForm(x, z, rs, rk, STAGES[rs].T);
    comps.forEach((c, a) => assert.ok(close(data.nodal[c]![i]!, now[a]! - ref[a]!), `node ${id} ${c}: ${data.nodal[c]![i]} is not ${now[a]! - ref[a]!}`));
    checked++;
  });
  assert.ok(checked > 0);
  // The keys name the reference, so no range or displacement measured as stored is reused.
  assert.ok(contourKeysOf(s)!.step.endsWith(referenceKeyOf(s)) && referenceKeyOf(s) !== "");
  const d = deformOf(s);
  assert.ok(d.ok && d.draw.keys.disp.includes("|ref "));
  // Unpinned: the values as stored, by the same closed form.
  h.store.dispatch({ type: "setReference", at: null });
  await until(() => h.effects.currentStep() !== data && h.effects.currentStep()?.step === sk, "the step read as stored");
  const plain = h.effects.currentStep()!;
  const j0 = row.get(ids[0]!)!;
  assert.ok(close(plain.nodal["displacement_x"]![0]!, closedForm(xyz[3 * j0]!, xyz[3 * j0 + 2]!, ss, sk, STAGES[ss].T)[0]));
});

test("pinned: an element field is the step minus the reference, by element id", async () => {
  const h = await opened(STAGED, STAGED_ELEMENTS);
  h.store.dispatch({ type: "setColourBy", by: "contour" });
  h.store.dispatch({ type: "setContourRange", range: "step" });
  h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 0, step: 0 } });
  h.store.dispatch({ type: "setContourField", field: "stress", component: "stress_xx", source: "element" });
  // The reference: step 1 of stage 0 (base: Top is not active yet, so its elements are not recorded there).
  await show(h, 0, 1);
  h.store.dispatch({ type: "setReference", at: { stage: 0, step: 1 } });
  const refSt = h.store.get().results!.stages[0]!;
  const refIds = new Set<number>();
  for (const g of refSt.gauss) for (const id of h.blobs.get(g.elementIds!) as Float64Array) refIds.add(id);
  const last = h.store.get().results!.stages.length - 1;
  const ss = h.store.get().results!.stages.findIndex((x, i) => i > 0 && x.gauss.length > 0 && i <= last);
  await show(h, ss, 1);
  const st = h.store.get().results!.stages[ss]!;
  const data = h.effects.currentStep()!;
  assert.equal(data.element, "stress_xx");
  // cellValue (test/contour/elements.test.ts): eid + 0.05 (G - 1) + 0.25 (c + 1)(k + 1), plus the stage index.
  const value = (eid: number, G: number, k: number, stage: number) => eid + 0.05 * (G - 1) + 0.25 * (k + 1) + stage;
  let kept = 0, relative = 0;
  for (const g of st.gauss) {
    const v = data.gauss[g.id];
    if (!v) continue;
    const ids = h.blobs.get(g.elementIds!) as Float64Array;
    ids.forEach((eid, e) => {
      for (let p = 0; p < g.nGauss; p++) {
        const got = v[e * g.nGauss + p]!;
        const now = value(eid, g.nGauss, 1, ss);
        if (refIds.has(eid)) {
          relative++;
          assert.ok(close(got, now - value(eid, g.nGauss, 1, 0)), `element ${eid}: ${got}`);
        } else {
          kept++;
          assert.ok(close(got, now), `element ${eid}, not at the reference: ${got} is not ${now}`);
        }
      }
    });
  }
  assert.ok(relative > 0, "some elements are relative to the reference");
  assert.equal(kept, 0, "every element of the fixture is recorded at the reference");
});

test("a node or element the reference stage lacks (added after it) keeps its value; NaN stays NaN", () => {
  const blobs = new BlobStore();
  const stage = (nodes: number[], elements: number[]) =>
    ({ id: "s", name: "s", nodeIds: blobs.put("n", Float64Array.from(nodes)), gauss: [{ id: "g", nGauss: 2, nElements: elements.length, elementIds: blobs.put("e", Float64Array.from(elements)) }] }) as unknown as ResultsStage;
  // Now: nodes 1, 2, 3 (node 2 added after the reference); the reference lists them as 3, 1.
  const st = stage([1, 2, 3], [10, 20]), ref = stage([3, 1], [20]);
  const nodal = relativeNodal({ u: Float64Array.of(1, 2, NaN) }, st, { u: Float64Array.of(0.5, 0.25) }, ref, blobs);
  assert.deepEqual([...nodal["u"]!], [0.75, 2, NaN]);
  // Element 10 was added after the reference; element 20 has two Gauss points at both.
  const gauss = relativeGauss({ g: Float64Array.of(1, 2, 3, 4) }, st, { g: Float64Array.of(1, 1) }, ref, blobs);
  assert.deepEqual([...gauss["g"]!], [1, 2, 2, 3]);
  // A component the reference does not record stays as stored; a Gauss count that differs is refused.
  assert.deepEqual([...relativeNodal({ v: Float64Array.of(1, 2, 3) }, st, { u: Float64Array.of(0, 0) }, ref, blobs)["v"]!], [1, 2, 3]);
  const other = { ...ref, gauss: [{ ...ref.gauss[0]!, nGauss: 1 }] } as ResultsStage;
  assert.throws(() => relativeGauss({ g: Float64Array.of(1, 2, 3, 4) }, st, { g: Float64Array.of(1) }, other, blobs), /2 Gauss points per element here and 1/);
});

test("the reference: pinned on the axis only, kept by a re-read of the same stage, dropped when its stage goes", async () => {
  const h = await opened();
  let s = h.store.get();
  assert.throws(() => reduce(s, { type: "setReference", at: { stage: 0, step: 99 } }), RangeError);
  assert.throws(() => reduce(s, { type: "setReference", at: { stage: 9, step: 0 } }), /not on the phase axis/);
  s = reduce(s, { type: "setReference", at: { stage: 1, step: 1 } });
  assert.deepEqual(s.reference, { stage: 1, stageId: s.results!.stages[1]!.id, step: 1 });
  assert.equal(reduce(s, { type: "setReference", at: { stage: 1, step: 1 } }), s, "the same pin is no change");
  // A re-read that keeps the stage keeps the pin; one where index 1 is another stage drops it.
  const info = s.results!;
  assert.deepEqual(reduce(s, { type: "resultsLoaded", info, sizeBytes: 0, readMs: 0, warnings: [] }).reference, s.reference);
  const other = { ...info, stages: info.stages.map((x, i) => (i === 1 ? { ...x, id: "elsewhere" } : x)) };
  assert.equal(reduce(s, { type: "resultsLoaded", info: other, sizeBytes: 0, readMs: 0, warnings: [] }).reference, null);
  assert.equal(reduce(s, { type: "fileClosed", artifact: "results" }).reference, null);
  // The colours span the step: no history is scanned relative to the pin.
  s = reduce(s, { type: "setContourRange", range: "history" });
  assert.equal(rangeKindOf(s), "relative");
  assert.deepEqual(
    rangeOptionsOf("relative", "history").map((o) => [o.label, o.range, o.on]),
    [
      ["this step", "step", true],
      ["fixed", "fixed", false],
    ],
  );
});
