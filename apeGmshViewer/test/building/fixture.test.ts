// ADR 0143 S3 on the committed fixture (fixtures/building_grid.h5, written by
// scripts/make_viewer_results_fixtures.py --building): the store reads the
// registration's reference planes, a story cuts the model by its band, Back
// (`viewMemoOf` / `restoreView`) and the harness reset carry the view and its
// cut, a building cut alone draws no cap (Amendment 2), and a re-read of
// the same file keeps the view.

import assert from "node:assert/strict";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { restoreView, viewMemoOf } from "../../src/spec/snapshot.ts";
import { capReads } from "../../src/renderer/caps.ts";
import { capsOver } from "../sceneFeed.ts";
import { capHalfSpacesOf, halfSpacesOf, isClipped } from "../../src/state/clip.ts";
import type { HarnessContext } from "../../src/renderer/harness/context.ts";
import { resetView } from "../../src/renderer/harness/reset.ts";
import { harness } from "../contour/harness.ts";

const GRID = fileURLToPath(new URL("../../fixtures/building_grid.h5", import.meta.url));

async function openGrid() {
  const h = harness();
  if (!(await h.effects.open(GRID))) throw new Error(`building_grid did not load: ${h.store.get().artifacts.model?.error}`);
  return h;
}

test("building_grid: 12 levels, three families, every level and line a reference plane; story 3 keeps L2 < z <= L3", async () => {
  const h = await openGrid();
  try {
    const s = h.store.get();
    assert.equal(s.building.status, "ready");
    if (s.building.status !== "ready") return;
    assert.equal(s.building.registration.levels.length, 12);
    assert.deepEqual(s.building.families.map((f) => f.name), ["Letters", "Numbers", "Skew"]);
    assert.equal(s.clip.references.length, 12 + s.building.registration.grids.length);
    h.store.dispatch({ type: "chooseBuildingView", part: { kind: "story", index: 3 } });
    const c = h.store.get().clip;
    assert.equal(c.notice, null);
    assert.deepEqual(c.cuts.map((k) => k.id), ["story:3"]);
    // Criterion 3: L2 (8.5) and L3 (12): the L2 slab is cut away, the L3 slab kept.
    const hs = halfSpacesOf(c);
    assert.equal(isClipped(hs, [5, 5, 8.5]), true, "L2's floor is below the band");
    assert.equal(isClipped(hs, [5, 5, 12]), false, "L3's slab is the story's");
    assert.equal(isClipped(hs, [5, 5, 12.01]), true);
  } finally {
    h.effects.dispose();
  }
});

test("Back carries the building view and its cut; the harness reset clears it; a re-read keeps it", async () => {
  const h = await openGrid();
  try {
    const d = h.store.dispatch.bind(h.store);
    d({ type: "addClipPlane", normal: [1, 0, 0] });
    d({ type: "chooseBuildingView", part: { kind: "story", index: 3 } });
    d({ type: "chooseBuildingView", part: { kind: "grid", name: "C" } });
    d({ type: "setBuildingDepth", depth: 0.6 });
    d({ type: "setBuildingOffset", offset: 0.25 });
    d({ type: "setBuildingOtherSide", on: true });
    d({ type: "setShowGrid", on: true });
    const before = h.store.get().clip;
    assert.equal(before.cuts[0]?.id, "box:3:C");
    const memo = viewMemoOf(h.store.get(), null, GRID);
    // Elsewhere: another view, the planes gone.
    d({ type: "chooseBuildingView", part: { kind: "plan", level: "L5" } });
    d({ type: "setShowGrid", on: false });
    for (const p of h.store.get().clip.planes) d({ type: "removeClipPlane", id: p.id });
    restoreView(h.store, memo);
    const after = h.store.get().clip;
    assert.deepEqual(after.view, before.view);
    assert.deepEqual(after.cuts, before.cuts);
    assert.deepEqual(halfSpacesOf(after), halfSpacesOf(before), "the same half-spaces cut");
    assert.equal(after.showGrid, true);
    // A re-read of the same file keeps the view (and the slice).
    if (!(await h.effects.open(GRID))) throw new Error("re-read failed");
    assert.deepEqual(h.store.get().clip.view, before.view);
    // The capture harness's reset: no building view, Show grid off.
    const ctx = { store: h.store, blobs: h.blobs, effects: h.effects, bridge: {}, viewport: {}, baseline: { model: GRID, camera: { eye: [100, -100, 80], target: [30, 20, 20], up: [0, 0, 1] }, width: 1600, height: 1000 } } as unknown as HarnessContext;
    await resetView(ctx);
    assert.equal(h.store.get().clip.view, null);
    assert.deepEqual(h.store.get().clip.cuts, []);
    assert.equal(h.store.get().clip.showGrid, false);
  } finally {
    h.effects.dispose();
  }
});

test("Amendment 2: a building cut alone draws no cap (it only trims); a section plane beside it is capped", async () => {
  const h = await openGrid();
  try {
    const d = h.store.dispatch.bind(h.store);
    assert.equal(h.store.get().clip.cutFace, true, "cut faces on, as the app starts");
    d({ type: "chooseBuildingView", part: { kind: "story", index: 3 } });
    assert.equal(halfSpacesOf(h.store.get().clip).length, 2, "the story's band cuts");
    const inputs = capsOver(h);
    assert.equal(capReads(h.store.get(), inputs.x()), null, "no cap for the building cut");
    d({ type: "addClipPlane", normal: [1, 0, 0] });
    assert.ok(capReads(h.store.get(), inputs.x()), "the section plane is capped");
    const { capped, uncapped } = capHalfSpacesOf(h.store.get().clip);
    assert.equal(capped.length, 1, "the plane is capped");
    assert.equal(uncapped.length, 2, "the band's two half-spaces trim the plane's cap");
  } finally {
    h.effects.dispose();
  }
});
