// ADR 0145 S5 (D1 "nothing else computes these values", the spike's "caps deform on their own path"): the section caps
// are the slice of the solid moved exactly as the mesh is moved. The expectation is independent of the layer: the
// cap's triangles are sliced again here from the solid table, every node of which is put at x + s u of the displacement
// the viewport's own positions were drawn with (`SceneInputs.positions.disp`), never from the step's raw rows.
//
// The state that tells the two apart is the one a scrub passes through on every step: the step's data is here, the
// displacement made from it is not yet. The mesh keeps the shape it shows (a scrub never flashes another step's);
// a cap that deforms by the step's rows draws a shape the mesh is not in.

import assert from "node:assert/strict";
import { after, test } from "node:test";
import type { DisplacementData } from "../../src/effects.ts";
import { solidTable } from "../../src/renderer/caps.ts";
import type { SceneInputs } from "../../src/renderer/sceneInputs.ts";
import type { Viewport } from "../../src/renderer/viewport.ts";
import { halfSpacesOf } from "../../src/state/clip.ts";
import { contourView } from "../../src/state/selectors.ts";
import { sliceSolids } from "../../src/state/slice.ts";
import { opened, until } from "../contour/harness.ts";
import { settle, viewportOver, type Opened } from "./headless.ts";

const inputsOf = (v: Viewport): SceneInputs => (v as unknown as { x: SceneInputs }).x;

/** The cut of the viewport's plane through the solid table, the nodes moved as the mesh is drawn (SceneInputs.positions). */
function wantedCap(h: Opened, v: Viewport) {
  const s = h.store.get();
  const t = solidTable(s, h.blobs);
  assert.ok(!("none" in t), "the fixture has solid cells");
  const { disp, scale } = inputsOf(v).positions!;
  const nodal = disp?.nodal;
  const xyz = Float64Array.from(t.xyz);
  if (nodal && scale !== undefined) {
    for (let n = 0; n < t.ids.length; n++) {
      const r = nodal.column.get(t.ids[n]!);
      if (r === undefined) continue;
      xyz[3 * n] = xyz[3 * n]! + scale * nodal.rows[0][r]!;
      xyz[3 * n + 1] = xyz[3 * n + 1]! + scale * nodal.rows[1][r]!;
      xyz[3 * n + 2] = xyz[3 * n + 2]! + scale * (nodal.rows[2] ? nodal.rows[2][r]! : 0);
    }
  }
  return { base: sliceSolids(t.solids, t.xyz, null, halfSpacesOf(s.clip)[0]!), want: sliceSolids(t.solids, xyz, null, halfSpacesOf(s.clip)[0]!) };
}

function sameSlice(got: { positions: ArrayLike<number> }, want: { positions: ArrayLike<number> }, what: string): void {
  assert.equal(got.positions.length, want.positions.length, `${what}: the same number of cap vertices`);
  for (let i = 0; i < want.positions.length; i++) {
    if (Math.abs(got.positions[i]! - want.positions[i]!) > 1e-9) assert.fail(`${what}: cap vertex coordinate ${i} is ${got.positions[i]}, the solid moved as the mesh is moved gives ${want.positions[i]}`);
  }
}

const rigs: (() => void)[] = [];
after(() => rigs.forEach((f) => f()));

test("S5: the caps are the slice of the solid moved as the mesh is, also while the step's displacement is on its way", async () => {
  const h = await opened();
  const v = viewportOver(h);
  rigs.push(() => {
    v.dispose();
    h.effects.dispose();
    h.host.close();
  });
  const vp = v.viewport;
  h.store.dispatch({ type: "setDeform", on: true });
  h.store.dispatch({ type: "setDeformScale", scale: 40 });
  // A contour on: its values are read from the step's data, so the arrival of the data alone changes what the caps read,
  // and the wait for the displacement is all that holds them (a flat fill reads neither and never reaches it).
  h.store.dispatch({ type: "setColourBy", by: "contour" });
  h.store.dispatch({ type: "setContourField", field: "displacement", component: "displacement_x" });
  h.store.dispatch({ type: "setContourRange", range: "step" });
  h.store.dispatch({ type: "addClipPlane", normal: [1, 0, 0] });
  h.store.dispatch({ type: "setClipOffset", id: h.store.get().clip.planes.at(-1)!.id, offset: 0.5 });
  h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 2, step: 1 } });
  await settle(h, vp, "step 1");
  const first = wantedCap(h, vp);
  assert.equal(vp.capCount, 1, "the plane cuts the column: one cap");
  assert.ok(first.want && first.base);
  sameSlice(vp.caps.drawn[0]!.slice, first.want, "settled at step 1");
  const shown = h.effects.currentDisplacement() as DisplacementData;
  const slicedAtShown = vp.caps.slices;

  // The displacement of the next step does not arrive: the viewport is handed the one it has.
  vp.setDisplacementSource(() => shown);
  h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 2, step: 3 } });
  await until(() => {
    const st = h.effects.currentStep();
    const c = contourView(h.store.get());
    return st?.stage === 2 && st.step === 3 && h.store.get().resultStep?.status === "ready" && c.state === "ready" && c.stepMeasured;
  }, "the step's data");
  await until(() => h.effects.currentDisplacement()?.key !== shown.key, "the effects' displacement of the next step");
  vp.setStepSource(() => h.effects.currentStep());
  assert.equal(inputsOf(vp).positions!.disp, shown, "the mesh still shows step 1's shape");
  const lag = wantedCap(h, vp);
  assert.ok(lag.want);
  assert.equal(vp.capCount, 1, "a cap is still drawn: it waits for the shape, it does not vanish");
  sameSlice(vp.caps.drawn[0]!.slice, lag.want, "the displacement is on its way");
  // The step's data and range are here and the shape is not: the caps wait for it, and say they are not what is asked for.
  assert.equal(vp.caps.slices, slicedAtShown, "no slice while the displacement of the step is on its way (the data is here, the shape is the last one's)");
  assert.equal(vp.capsSettled(), false, "the caps are not settled while the displacement is on its way");

  // It arrives: mesh and cap move together.
  vp.setDisplacementSource(() => h.effects.currentDisplacement());
  await settle(h, vp, "step 3");
  const last = wantedCap(h, vp);
  assert.ok(last.want);
  assert.notEqual(inputsOf(vp).positions!.disp, shown);
  sameSlice(vp.caps.drawn[0]!.slice, last.want, "settled at step 3");
  // The two steps' caps differ, so the comparison above could tell them apart.
  assert.ok(Math.abs(first.want.area - last.want.area) > 1e-6, `the step 1 and step 3 caps are the same (${first.want.area}, ${last.want.area}): the oracle would be vacuous`);
});
