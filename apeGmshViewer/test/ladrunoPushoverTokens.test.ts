// The OZIEL pushover's recorder tokens, on a small fork run that records exactly them
// (tests/fixtures/ladruno/layered_shell_imk.ladruno: a 2 x 2 wall of layered ASDShellQ4, ASDConcrete3D -implex layers
// and PlateRebar ASDSteel1D, plus one LadrunoIMKBeam column whose base hinge yields). The fork writes a layered shell's
// layer responses as `material.fiber.<token>` (its shell keyword swap), not `section.fiber.<token>`: the layer read and
// the Cracks card key on the bucket's structure and the `crackPattern` suffix, so both spellings read the same. Pinned
// here so a reader change cannot drop the run's results without a red test.

import assert from "node:assert/strict";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import * as h5wasm from "h5wasm/node";
import { openLadruno } from "../src/reader/ladruno.ts";
import type { ResultsH5 } from "../src/reader/results.ts";
import { crackSlotsOf } from "../src/state/cracks.ts";

await h5wasm.ready;
const H5 = h5wasm as unknown as ResultsH5;
const FILE = fileURLToPath(new URL("../../tests/fixtures/ladruno/layered_shell_imk.ladruno", import.meta.url));
const G = "203-ASDShellQ4[201:0:0]";

test("the pushover's shell resultants, layer responses and IMK hinges read; only basicDeformation and localForce stay unread", () => {
  const f = openLadruno(H5, FILE);
  try {
    const st = f.stage(f.index.stages[0]!.id);
    const gauss = new Map(st.gauss.map((g) => [g.id, g]));
    assert.deepEqual(gauss.get(`section.force/${G}`)!.components.map((c) => c.split("/")[1]), ["Fxx", "Fyy", "Fxy", "Mxx", "Myy", "Mxy", "Vxz", "Vyz"]);
    assert.deepEqual(gauss.get(`section.deformation/${G}`)!.components.map((c) => c.split("/")[1]), ["epsXX", "epsYY", "epsXY", "kappaXX", "kappaYY", "kappaXY", "gammaXZ", "gammaYZ"]);
    const layers = new Map((st.layers ?? []).map((l) => [l.id.split("/")[0]!, l]));
    // Concrete answers damage and the crack tokens (layers 0, 2, 4); every layer answers stress, strain and implexError.
    for (const [token, n] of [["crackPattern", 3], ["crackWidth", 3], ["damage", 3], ["stress", 5], ["strain", 5], ["implexError", 5]] as const) {
      const l = layers.get(`material.fiber.${token}`);
      assert.ok(l, `material.fiber.${token} reads as a layer group`);
      assert.equal(l.nLayers, n, `material.fiber.${token}: responding layers`);
      assert.deepEqual(l.refused, []);
      for (const v of ["+face", "-face", "max"]) assert.ok(gauss.has(`material.fiber.${token}/${G}@${v}`), `${token} has its ${v} contour`);
    }
    assert.deepEqual(layers.get("material.fiber.damage")!.components, ["material.fiber.damage/d+", "material.fiber.damage/d-"]);
    const slots = crackSlotsOf(layers.get("material.fiber.crackPattern")!.components);
    assert.ok(slots && "slots" in slots && slots.slots.length === 9, "the Cracks card finds all nine crack-vector components");
    assert.equal(f.hingeCount(st.id), 1, "the IMK column's hinges read from hingeRotation + hingeMoment");
    assert.deepEqual(st.unread.filter((u) => !["ON_ELEMENTS/hingeRotation", "ON_ELEMENTS/hingeMoment"].includes(u)), ["ON_ELEMENTS/basicDeformation", "ON_ELEMENTS/localForce"]);
  } finally {
    f.close();
  }
});

test("the base hinge of the IMK column yields at the Steel01 capacity, its last step a plastic rotation", () => {
  const f = openLadruno(H5, FILE);
  try {
    const stage = f.index.stages[0]!.id;
    const last = f.readHingeStep(stage, f.stage(stage).nSteps - 1);
    assert.deepEqual(Array.from(last.elementIds), [100]);
    assert.ok(Math.abs(Math.abs(last.values[1]!) - 50.3) < 0.05, `|Mz_i| ${last.values[1]} past Fy = 50`);
    assert.ok(Math.abs(last.values[0]!) > 0.01, `thetaZ_i ${last.values[0]}`);
  } finally {
    f.close();
  }
});
