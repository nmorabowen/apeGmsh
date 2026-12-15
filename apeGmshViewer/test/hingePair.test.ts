// Hinges recorded as `hingeRotation` + `hingeMoment` and no `hingeSummary` (reader/ladruno.ts `hingeBuckets`,
// reader/ladrunoHinges.ts `hingePairColumnsOf`): how the OZIEL pushover records its LadrunoIMKBeam hinges.
//
// The fixtures are the same fork runs as test/hinges.test.ts (tests/fixtures/ladruno/make_viewer_hinge_fixtures.py):
// `ladruno_hinges<n>d.pair.ladruno` is a second recorder of that run, so its oracle is the same live
// `eleResponse(tag, "hingeSummary")`. Only the IMK beam answers both tokens. The force and displacement beams answer
// `hingeRotation` and not `hingeMoment`, so the file holds their half pairs: real buckets the reader must leave out by
// name, never read as hinges without moments.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { after, test } from "node:test";
import { fileURLToPath } from "node:url";
import * as h5wasm from "h5wasm/node";
import { HINGE_COLUMNS, hingePairColumnsOf, openLadruno } from "../src/reader/ladruno.ts";
import type { ResultsH5 } from "../src/reader/results.ts";
import { opened, until } from "./contour/harness.ts";

await h5wasm.ready;
const H5 = h5wasm as unknown as ResultsH5;
const fixture = (name: string) => fileURLToPath(new URL(`../fixtures/${name}`, import.meta.url));

interface Oracle {
  elements: Record<string, number>;
  steps: number;
  hingeSummary: Record<string, number[][]>;
}
const oracle = (dim: string) => JSON.parse(readFileSync(fixture(`ladruno_hinges${dim}.oracle.json`), "utf8")) as Oracle;
const close = (a: number, b: number, what: string, tol = 1e-12) => assert.ok(Math.abs(a - b) <= tol * Math.max(1, Math.abs(b)), `${what}: ${a}, expected ${b}`);

// The half pairs of each file: beams that answer hingeRotation and not hingeMoment.
const HALF: Record<string, string[]> = {
  "3d": ["33014-LadrunoDispBeamColumn3d[1000:1:0]", "33025-LadrunoForceBeamColumn3d[1000:1:0]"],
  "2d": ["33024-LadrunoForceBeamColumn2d[1000:1:0]"],
};

for (const [dim, width] of [["3d", 8], ["2d", 4]] as const) {
  const o = oracle(dim);
  const imk = o.elements["imk"]!;

  test(`${dim}: the pair reads as OpenSees' hingeSummary, every step, by column name`, () => {
    const f = openLadruno(H5, fixture(`ladruno_hinges${dim}.pair.ladruno`));
    try {
      const stage = f.index.stages[0]!.id;
      const warnings: string[] = [];
      assert.equal(f.hingeCount(stage, warnings), 1, "the IMK beam alone answers the pair");
      assert.deepEqual(
        warnings,
        HALF[dim]!.map((key) => `hingeRotation bucket "${key}" is left out: the file records no hingeMoment bucket of the same name, so its hinges have no moments`),
        "a half pair is left out by name",
      );
      assert.deepEqual(f.hingeTokens(stage).sort(), ["hingeMoment", "hingeRotation"]);
      const live = o.hingeSummary[String(imk)]!;
      for (let k = 0; k < o.steps; k++) {
        const step = f.readHingeStep(stage, k);
        assert.deepEqual(Array.from(step.elementIds), [imk]);
        for (let c = 0; c < width; c++) close(step.values[c]!, live[k]![c]!, `step ${k} ${HINGE_COLUMNS[c]}`);
        for (let c = width; c < 8; c++) assert.ok(Number.isNaN(step.values[c]!), "a 2-D file has no weak-axis column");
      }
      const hist = f.readHingeHistory(stage, imk);
      live.forEach((row, k) => row.forEach((v, c) => close(hist.values[k * 8 + c]!, v, `history step ${k} column ${c}`)));
      assert.ok(f.readHingeStep(stage, o.steps - 1).range!.moment > 0, "the colour range is scanned over both buckets");
      assert.throws(() => f.readHingeHistory(stage, 99999), /records no hingeSummary \(nor hingeRotation with hingeMoment\)/);
    } finally {
      f.close();
    }
  });
}

test("the pair's labels place each value in its hingeSummary column (3-D and 2-D)", () => {
  const p3 = hingePairColumnsOf(["thetaZP_1", "thetaZP_2", "thetaYP_1", "thetaYP_2"], ["Mz_1", "Mz_2", "My_1", "My_2"])!;
  assert.deepEqual(Array.from(p3.rotation), [0, -1, 1, -1, 2, -1, 3, -1]);
  assert.deepEqual(Array.from(p3.moment), [-1, 0, -1, 1, -1, 2, -1, 3]);
  const p2 = hingePairColumnsOf(["theta1P", "theta2P"], ["M_1", "M_2"])!;
  assert.deepEqual(Array.from(p2.rotation), [0, -1, 1, -1, -1, -1, -1, -1]);
  assert.deepEqual(Array.from(p2.moment), [-1, 0, -1, 1, -1, -1, -1, -1]);
});

test("a pair that is not the hinge columns is refused, never read in part", () => {
  assert.equal(hingePairColumnsOf(["thetaZP_1", "thetaZP_2"], ["Mz_1"]), null, "no end-j moment");
  assert.equal(hingePairColumnsOf(["thetaZP_1", "thetaZP_2", "theta1P"], ["Mz_1", "Mz_2"]), null, "a column named twice");
  assert.equal(hingePairColumnsOf(["thetaZP_1", "thetaZP_2"], ["Mz_1", "Mz_2", "N_1"]), null, "a label that is not a hinge column");
  assert.equal(hingePairColumnsOf(["Mz_1", "Mz_2"], ["thetaZP_1", "thetaZP_2"]), null, "the buckets swapped");
});

test("through the app: the Hinges switch reads the pair, and neither token is listed unread", async () => {
  const h = await opened(fixture("ladruno_hinges3d.h5"), fixture("ladruno_hinges3d.pair.ladruno"));
  after(() => {
    h.effects.dispose();
    h.host.close();
  });
  const o = oracle("3d");
  const last = o.steps - 1;
  h.store.dispatch({ type: "setHinges", on: true });
  h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 0, step: last } });
  const here = () => {
    const d = h.effects.currentStep();
    return d && d.stage === 0 && d.step === last && d.hinges !== undefined ? d : null;
  };
  await until(() => here() !== null, `step ${last}`);
  const step = here()!;
  assert.deepEqual(Array.from(step.hinges!.elementIds), [o.elements["imk"]]);
  close(step.hinges!.values[1]!, o.hingeSummary[String(o.elements["imk"])]![last]![1]!, "Mz_i at the last step");
  const stage = h.store.get().results!.stages[0]!;
  assert.equal(stage.hinges, 1);
  for (const t of ["hingeRotation", "hingeMoment"]) assert.ok(!stage.unread.includes(`ON_ELEMENTS/${t}`), `${t} is read, so not listed unread`);
});
