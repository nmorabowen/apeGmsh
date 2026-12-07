// VR4-i (#3284): LadrunoFile's line-station family (availableLineStations,
// readLineStations, readLineStationStep and their helpers) left the class for
// reader/ladrunoLineStations.ts. The file keeps a delegate per public method and
// hands the family a context of its own reads, built per read. Pinned here, on
// committed fixtures:
// - every delegate forwards its stage, component, step and options, and its answer;
// - the context's public reads (stage, readLocalAxes, readLineStations) and its
//   bucket parse answer through the file's own methods, as the class bodies did;
// - the context's index is the file's (a mode-stage refusal names the file).
// test/results/ladruno.test.ts pins the values themselves.

import assert from "node:assert/strict";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import * as h5wasm from "h5wasm/node";
import { LadrunoError, openLadruno, type LadrunoFile } from "../../src/reader/ladruno.ts";
import type { ResultsH5 } from "../../src/reader/results.ts";

await h5wasm.ready;
const H5 = h5wasm as unknown as ResultsH5;
const fixture = (name: string) => fileURLToPath(new URL(`../../fixtures/${name}`, import.meta.url));
// Two stages, each with the six 3-D beam components.
const FRAME3D = fixture("ladruno_frame3d.ladruno");
// One stage: four 3-D beams (5..8), 20 steps, with end nodes and frames.
const HINGES3D = fixture("ladruno_hinges3d.ladruno");
const MODES = fixture("ladruno_modes.ladruno");
const BEAM_3D = ["N", "Vy", "Vz", "T", "My", "Mz"];

type Fn = (...a: unknown[]) => unknown;

function withFile(path: string, body: (f: LadrunoFile) => void): void {
  const f = openLadruno(H5, path);
  try {
    body(f);
  } finally {
    f.close();
  }
}

/** Replace `f[name]` on the instance with a recorder that logs each call's arguments and answers as the file's own method. */
function record(f: LadrunoFile, name: string): unknown[][] {
  const calls: unknown[][] = [];
  const own = (f as unknown as Record<string, Fn>)[name]!.bind(f);
  Object.assign(f, { [name]: (...a: unknown[]) => (calls.push(a), own(...a)) });
  return calls;
}

/** A planted bucket parse: every line-station bucket reads as unreadable, so each read warns by the planted reason. */
const plantUnreadableBuckets = (f: LadrunoFile) => Object.assign(f, { parseBucketBlocks: () => ({ reason: "planted unreadable bucket" }) });

test("VR4-i: availableLineStations and lineStationComponents forward the stage and the warnings sink, through the file's own reads", () => {
  withFile(FRAME3D, (f) => {
    const stages = record(f, "stage");
    const dims = record(f, "inferSpatialDim");
    assert.deepEqual(f.availableLineStations("stage_1"), BEAM_3D);
    assert.deepEqual(stages, [["stage_1"]]);
    assert.equal(dims.length, 1);
    stages.length = 0;
    assert.deepEqual(f.lineStationComponents("stage_1"), BEAM_3D);
    assert.deepEqual(stages, [["stage_1"]]);

    plantUnreadableBuckets(f);
    const listed: string[] = [];
    assert.deepEqual(f.availableLineStations("stage_1", listed), []);
    assert.ok(listed.length > 0);
    for (const m of listed) assert.match(m, /planted unreadable bucket/);
    const aliased: string[] = [];
    assert.deepEqual(f.lineStationComponents("stage_1", aliased), []);
    assert.deepEqual(aliased, listed);
  });
});

test("VR4-i: readLineStations forwards the stage, the component and every option, and reads the frames through the file", () => {
  withFile(HINGES3D, (f) => {
    const s = f.stage("stage_0");
    const all = f.readLineStations("stage_0", "bending_moment_z");
    assert.equal(all.component, "Mz");
    assert.equal(all.nSteps, s.nSteps);
    assert.deepEqual([...new Set(all.elementIndex)].sort(), [5, 6, 7, 8]);

    const stages = record(f, "stage");
    const axes = record(f, "readLocalAxes");
    const e = 6;
    const k = 7;
    const sink: string[] = [];
    const one = f.readLineStations("stage_0", "Mz", { elementIds: [e], step: k, warningsOut: sink });
    assert.deepEqual(stages[0], ["stage_0"]);
    assert.equal(one.component, "Mz");
    assert.equal(one.nSteps, 1);
    assert.deepEqual([...one.elementIndex], [e, e]);
    assert.deepEqual([...one.time], [s.time[k]]);
    const cols = [...all.elementIndex.keys()].filter((c) => all.elementIndex[c] === e);
    assert.deepEqual([...one.values], cols.map((c) => all.values[k * all.nStationsTotal + c]));
    assert.deepEqual(axes, [["stage_0", { step: k, warningsOut: sink }]]);
    assert.equal((axes[0]![1] as { warningsOut: string[] }).warningsOut, sink);

    const range = f.readLineStations("stage_0", "Mz", { stepRange: [2, 5] });
    assert.equal(range.nSteps, 3);
    assert.deepEqual([...range.time], [...s.time.slice(2, 5)]);

    plantUnreadableBuckets(f);
    const warned: string[] = [];
    assert.equal(f.readLineStations("stage_0", "Mz", { warningsOut: warned }).nStationsTotal, 0);
    assert.ok(warned.length > 0);
    for (const m of warned) assert.match(m, /planted unreadable bucket/);
  });
});

test("VR4-i: readLineStationStep forwards the step and its options, and its slab reads answer through the file's readLineStations", () => {
  withFile(HINGES3D, (f) => {
    const s = f.stage("stage_0");
    const slabs = record(f, "readLineStations");
    const sink: string[] = [];
    const st = f.readLineStationStep("stage_0", "Mz", 4, { elementIds: [7], warningsOut: sink });
    assert.deepEqual(slabs, [
      ["stage_0", "Mz", { elementIds: [7], warningsOut: sink, step: 4 }],
      ["stage_0", "Vy", { elementIds: [7], step: 4 }],
    ]);
    assert.equal(st.component, "Mz");
    assert.equal(st.time, s.time[4]);
    assert.deepEqual([...new Set(st.elementIndex)], [7]);
    assert.equal(st.companionStep?.component, "Vy");
    assert.deepEqual([...new Set(st.companionStep!.elementIndex)], [7]);

    slabs.length = 0;
    const alone = f.readLineStationStep("stage_0", "Mz", 4, { skipCompanion: true });
    assert.equal(slabs.length, 1);
    assert.equal("companionStep" in alone, false);
  });
});

test("VR4-i: readLineStationStep forwards its own stage and component, not the first stage's or a fixed one", () => {
  // Two stages: a delegate that read stages[0] or a fixed component would be told apart here.
  withFile(FRAME3D, (f) => {
    assert.deepEqual(f.index.stages.map((s) => s.id).slice(0, 2), ["stage_0", "stage_1"]);
    const slabs = record(f, "readLineStations");
    const k = 2;
    const st = f.readLineStationStep("stage_1", "Vy", k);
    assert.deepEqual(slabs.map((a) => a.slice(0, 2)), [["stage_1", "Vy"], ["stage_1", "Mz"]]);
    assert.equal((slabs[0]![2] as { step: number }).step, k);
    assert.equal(st.component, "Vy");
    assert.equal(st.time, f.stage("stage_1").time[k]);
  });
});

test("VR4-i: the family reads the file's index, so a mode stage is refused by the file's name", () => {
  withFile(MODES, (f) => {
    const mode = f.index.stages.find((s) => s.kind === "mode");
    assert.ok(mode);
    assert.deepEqual(f.availableLineStations(mode.id), []);
    assert.throws(
      () => f.readLineStations(mode.id, "N"),
      (e: unknown) => e instanceof LadrunoError && e.message.startsWith(`${f.index.path}: stage ${mode.id} is a mode stage`),
    );
  });
});
