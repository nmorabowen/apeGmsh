// Contract 2 AEM reader + ResultsHost tests (ADR 0142 D3/D5):
// reads the vendored Ladruno fork 2D and 3D minor-3 fixtures via `openLadruno`
// and `ResultsHost` (`aemIndex`, `readAemModel`, `readAemOutput`), verifies
// C2-AEM-MINOR refusal on minor < 3 files, and checks unread-bucket tagging.

import assert from "node:assert/strict";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import * as h5wasm from "h5wasm/node";
import { ResultsHost } from "../src/main/results.ts";
import { createH5, type H5Creatable } from "../src/reader/h5open.ts";
import { openLadruno } from "../src/reader/ladruno.ts";
import type { ResultsH5 } from "../src/reader/results.ts";
import { AEM_UNREAD } from "../src/schema/results.ts";
import { tempDir } from "./tmpdir.ts";

await h5wasm.ready;
const H5 = h5wasm as unknown as ResultsH5;

const forkFixture = (name: string) => fileURLToPath(new URL(`../../tests/fixtures/aem/fork_906e74fd7/${name}`, import.meta.url));
const viewerFixture = (name: string) => fileURLToPath(new URL(`../fixtures/${name}`, import.meta.url));

test("openLadruno + ResultsHost read 2D minor-3 fork fixture lazily (model + single output hyperslab)", async () => {
  const path = forkFixture("aem_2d_v1m3.ladruno");
  const rf = openLadruno(H5, path);
  try {
    assert.ok(rf.aem, "minor-3 file exposes rf.aem");
    assert.equal(rf.aem.stages.length, 1);
    const meta = rf.aem.stages[0]!;
    assert.equal(meta.ndm, 2);
    assert.ok(meta.numBlocks > 0, "positive block count");
    assert.ok(meta.hasInterfaces && meta.numInterfaces > 0, "2D fixture carries interfaces");
    assert.ok(meta.nOutputs > 0, "committed outputs present");
    assert.equal(meta.steps.length, meta.nOutputs);
    assert.equal(meta.time.length, meta.nOutputs);

    // Stage unread list records ON_AEM_BLOCKS with AEM_UNREAD and suppresses ON_AEM_INTERFACES.
    const st = rf.index.stages[0]!;
    assert.ok(st.unread.some((u: string) => u.startsWith("ON_AEM_BLOCKS") && u.includes(AEM_UNREAD)), st.unread.join("; "));
    assert.ok(!st.unread.some((u: string) => u.startsWith("ON_AEM_INTERFACES")), "ON_AEM_INTERFACES is not an unknown bucket");

    const model = rf.aem.readModel(meta.stageId);
    assert.equal(model.ndm, 2);
    assert.equal(model.blockIds.length, meta.numBlocks);
    assert.equal(model.centroid0.length, meta.numBlocks * 2);
    assert.equal(model.mass.length, meta.numBlocks);
    assert.equal(model.inertia.length, meta.numBlocks);
    assert.ok(model.thickness !== null && model.thickness.length === meta.numBlocks, "2D has thickness");
    assert.ok(model.interfaces, "2D model has interfaces");
    assert.equal(model.interfaces.ids.length, meta.numInterfaces);
    assert.ok(model.interfaces.faceSegments !== null && model.interfaces.faceSegments.length === meta.numInterfaces * 4);
    assert.equal(model.interfaces.faceQuads, null);
    for (let m = 0; m < meta.numInterfaces; m++) {
      const bi = model.interfaces.blockPairs[m * 2]!;
      const bj = model.interfaces.blockPairs[m * 2 + 1]!;
      assert.ok(bi >= 0 && bi < meta.numBlocks && bj >= 0 && bj < meta.numBlocks, `C2-AEM-BLOCK-PAIRS [${bi}, ${bj}]`);
    }

    const outLast = rf.aem.readOutput(meta.stageId, meta.nOutputs - 1);
    assert.equal(outLast.displacement.length, meta.numBlocks * 3);
    assert.equal(outLast.velocity.length, meta.numBlocks * 3);
    assert.equal(outLast.energy.length, 4);
    assert.ok(outLast.interfaces !== null && outLast.interfaces.damage.length === meta.numInterfaces);
    assert.equal(outLast.interfaces.separated.length, meta.numInterfaces);
  } finally {
    rf.close();
  }

  // Round-trip through ResultsHost (the loader worker door).
  const host = new ResultsHost(H5, h5wasm.ready);
  try {
    const opened = await host.open(path);
    assert.equal(opened.ok, true);
    const idx = await host.aemIndex(path);
    assert.equal(idx.ok, true);
    if (!idx.ok) return;
    assert.equal(idx.stages.length, 1);
    const st = idx.stages[0]!;
    assert.equal(st.ndm, 2);
    assert.ok(st.fields.some((f) => f.id === "|u|") && st.fields.some((f) => f.id === "KE") && st.fields.some((f) => f.id === "is_debris"));

    const mRes = await host.readAemModel({ path, stage: st.id });
    assert.equal(mRes.ok, true);
    const oRes = await host.readAemOutput({ path, stage: st.id, output: 0, seq: 7 });
    assert.equal(oRes.ok, true);
    if (oRes.ok) {
      assert.equal(oRes.seq, 7);
      assert.equal(oRes.output, 0);
      assert.equal(oRes.displacement.length, st.numBlocks * 3);
    }
  } finally {
    host.close();
  }
});

test("openLadruno + ResultsHost read 3D minor-3 fork fixture lazily (no thickness, 3x inertia, faceQuads)", async () => {
  const path = forkFixture("aem_3d_v1m3.ladruno");
  const rf = openLadruno(H5, path);
  try {
    assert.ok(rf.aem, "3D minor-3 file exposes rf.aem");
    assert.equal(rf.aem.stages.length, 1);
    const meta = rf.aem.stages[0]!;
    assert.equal(meta.ndm, 3);
    assert.ok(meta.numBlocks > 0);
    assert.ok(meta.hasInterfaces && meta.numInterfaces > 0);

    const model = rf.aem.readModel(meta.stageId);
    assert.equal(model.ndm, 3);
    assert.equal(model.centroid0.length, meta.numBlocks * 3);
    assert.equal(model.inertia.length, meta.numBlocks * 3);
    assert.equal(model.thickness, null, "3D blocks have no 2D thickness dataset");
    assert.ok(model.interfaces && model.interfaces.faceQuads !== null && model.interfaces.faceQuads.length === meta.numInterfaces * 12);
    assert.equal(model.interfaces.faceSegments, null);

    const out0 = rf.aem.readOutput(meta.stageId, 0);
    assert.equal(out0.displacement.length, meta.numBlocks * 6);
    assert.equal(out0.velocity.length, meta.numBlocks * 6);
  } finally {
    rf.close();
  }
});

test("C2-AEM-MINOR: minor < 3 .ladruno files expose rf.aem === null and ResultsHost refuses aemIndex", async () => {
  const path = viewerFixture("ladruno_cracks3d.ladruno");
  const rf = openLadruno(H5, path);
  try {
    assert.equal(rf.aem, null);
  } finally {
    rf.close();
  }
  const host = new ResultsHost(H5, h5wasm.ready);
  try {
    const opened = await host.open(path);
    assert.equal(opened.ok, true);
    const idx = await host.aemIndex(path);
    assert.equal(idx.ok, false);
    if (!idx.ok) assert.match(idx.error, /C2-AEM-MINOR|below 3|no AEM/);
  } finally {
    host.close();
  }
});

test("V6 & N10: interfaces-without-blocks refused loudly (C2-AEM-PAIR), 2D missing THICKNESS & duplicate block IDs refused", () => {
  const dir = tempDir("agv-aem-bad-");

  // 1. Interfaces present without AEM_BLOCKS -> refused in rf.aem.refused, warnings, and stage unread (never silent).
  const ifcOnly = join(dir, "ifc_only.ladruno");
  const f1 = createH5(h5wasm as unknown as H5Creatable<h5wasm.File>, ifcOnly);
  try {
    const info = f1.create_group("INFO");
    info.create_attribute("GENERATOR", "Ladruno");
    info.create_attribute("FORMAT_VERSION", 1, [], "<i");
    info.create_attribute("FORMAT_MINOR_VERSION", 3, [], "<i");
    info.create_attribute("SPATIAL_DIM", 2, [], "<i");
    const st = f1.create_group("MODEL_STAGE[0]");
    st.create_attribute("KIND", "transient");
    const mi = st.create_group("MODEL").create_group("AEM_INTERFACES");
    mi.create_dataset({ name: "ID", data: new BigInt64Array([1n]), shape: [1], dtype: "<q" });
    const ri = st.create_group("RESULTS").create_group("ON_AEM_INTERFACES");
    ri.create_dataset({ name: "STEP", data: new Int32Array([0]), shape: [1], dtype: "<i" });
    ri.create_dataset({ name: "TIME", data: new Float64Array([0]), shape: [1], dtype: "<d" });
    ri.create_dataset({ name: "DAMAGE", data: new Float64Array([0]), shape: [1, 1], dtype: "<d" });
    ri.create_dataset({ name: "SEPARATED", data: new Uint8Array([0]), shape: [1, 1], dtype: "<B" });
  } finally {
    f1.close();
  }
  const rf1 = openLadruno(H5, ifcOnly);
  try {
    assert.ok(rf1.aem, "file with AEM interfaces only still runs AEM validation");
    assert.equal(rf1.aem.stages.length, 0);
    assert.equal(rf1.aem.refused.length, 1);
    assert.match(rf1.aem.refused[0]!.reason, /C2-AEM-PAIR/);
    assert.ok(rf1.index.warnings.some((w) => w.includes("C2-AEM-PAIR")), rf1.index.warnings.join("; "));
    assert.ok(rf1.index.stages[0]!.unread.some((u) => u.includes("C2-AEM-PAIR")), rf1.index.stages[0]!.unread.join("; "));
  } finally {
    rf1.close();
  }

  // 2. 2D blocks with duplicate IDs (and missing THICKNESS) refused on readModel (N10).
  const dup2d = join(dir, "dup_2d.ladruno");
  const f2 = createH5(h5wasm as unknown as H5Creatable<h5wasm.File>, dup2d);
  try {
    const info = f2.create_group("INFO");
    info.create_attribute("GENERATOR", "Ladruno");
    info.create_attribute("FORMAT_VERSION", 1, [], "<i");
    info.create_attribute("FORMAT_MINOR_VERSION", 3, [], "<i");
    info.create_attribute("SPATIAL_DIM", 2, [], "<i");
    const st = f2.create_group("MODEL_STAGE[0]");
    st.create_attribute("KIND", "transient");
    const mb = st.create_group("MODEL").create_group("AEM_BLOCKS");
    mb.create_dataset({ name: "ID", data: new BigInt64Array([5n, 5n]), shape: [2], dtype: "<q" });
    mb.create_dataset({ name: "CENTROID0", data: new Float64Array([0, 0, 1, 0]), shape: [2, 2], dtype: "<d" });
    mb.create_dataset({ name: "MASS", data: new Float64Array([1, 1]), shape: [2], dtype: "<d" });
    mb.create_dataset({ name: "INERTIA", data: new Float64Array([1, 1]), shape: [2], dtype: "<d" });
    mb.create_dataset({ name: "THICKNESS", data: new Float64Array([0.5, 0.5]), shape: [2], dtype: "<d" });
    mb.create_dataset({ name: "VERTEX_OFFSETS", data: new BigInt64Array([0n, 3n, 6n]), shape: [3], dtype: "<q" });
    mb.create_dataset({ name: "LOCAL_VERTICES", data: new Float64Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]), shape: [6, 2], dtype: "<d" });
    const rb = st.create_group("RESULTS").create_group("ON_AEM_BLOCKS");
    rb.create_dataset({ name: "STEP", data: new Int32Array([0]), shape: [1], dtype: "<i" });
    rb.create_dataset({ name: "TIME", data: new Float64Array([0]), shape: [1], dtype: "<d" });
    rb.create_dataset({ name: "DISPLACEMENT", data: new Float64Array(6), shape: [1, 2, 3], dtype: "<d" });
    rb.create_dataset({ name: "VELOCITY", data: new Float64Array(6), shape: [1, 2, 3], dtype: "<d" });
  } finally {
    f2.close();
  }
  const rf2 = openLadruno(H5, dup2d);
  try {
    assert.ok(rf2.aem && rf2.aem.stages.length === 1);
    assert.throws(() => rf2.aem!.readModel(rf2.aem!.stages[0]!.stageId), /C2-AEM-UNIQUE-IDS/);
  } finally {
    rf2.close();
  }
});
