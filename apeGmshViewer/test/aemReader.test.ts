// Contract 2 AEM reader + ResultsHost tests (ADR 0142 D3/D5):
// reads the vendored Ladruno fork 2D and 3D minor-3 fixtures via `openLadruno`
// and `ResultsHost` (`aemIndex`, `readAemModel`, `readAemOutput`), verifies
// C2-AEM-MINOR refusal on minor < 3 files, and checks unread-bucket tagging.

import assert from "node:assert/strict";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import * as h5wasm from "h5wasm/node";
import { ResultsHost } from "../src/main/results.ts";
import { openLadruno } from "../src/reader/ladruno.ts";
import type { ResultsH5 } from "../src/reader/results.ts";
import { AEM_UNREAD } from "../src/schema/results.ts";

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
