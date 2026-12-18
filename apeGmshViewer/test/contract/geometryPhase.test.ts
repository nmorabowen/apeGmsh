// ADR 0145 S8a and S8b: the layers that were viewport-drawn hide on the geometry phase, as the mesh does (the viewport hid
// them through the `content` group's visibility; each layer owns that write now). No walked fixture opens on a geometry
// phase, so the write is held here at the layer's own sync: with the state a layer draws in (the deformed shape, its
// ghost, the node markers, contour_nodata's stage erect, whose nodes with no displacement the markers mark), the root is
// visible; the same state on the geometry phase, it is not. Nodes, the reference ghost and the missing-displacement markers.

import assert from "node:assert/strict";
import { after, test } from "node:test";
import { fileURLToPath } from "node:url";
import type { SceneInputs } from "../../src/renderer/sceneInputs.ts";
import type { Event, State } from "../../src/state/types.ts";
import { opened, withThemeTarget } from "../contour/harness.ts";
import { settle, viewportOver } from "./headless.ts";

const fixture = (n: string) => fileURLToPath(new URL(`../../fixtures/${n}`, import.meta.url));
const closers: (() => void)[] = [];
after(() => closers.forEach((close) => close()));

test("the node markers, the reference ghost and the missing-displacement markers are hidden on the geometry phase", async () => {
  const h = withThemeTarget(await opened(fixture("contour_nodata.h5"), fixture("contour_nodata.results.h5")));
  const v = viewportOver(h);
  closers.push(() => {
    v.dispose();
    h.effects.dispose();
    h.host.close();
  });
  const setup: Event[] = [{ type: "setDeform", on: true }, { type: "setReferenceGhost", on: true }, { type: "setNodes", on: true }, { type: "setPhase", at: { kind: "results", stage: 1, step: 0 } }];
  for (const e of setup) h.store.dispatch(e);
  await settle(h, v.viewport, "the setup", () => v.frames.flush());
  v.frames.flush();
  const s = h.store.get();
  const x = (v.viewport as unknown as { x: SceneInputs }).x;
  const ctx = { blobs: h.blobs, dragging: false, report: () => {} };
  const geometry: State = { ...s, phase: { ...s.phase, at: { kind: "geometry" } } };
  const layers = v.viewport.layers.layers;
  for (const name of ["nodes", "ghost", "missingMarkers"] as const) {
    const layer = layers[name];
    const spec = v.viewport.layers.specs[name] as { sync: (l: unknown, s: State, x: SceneInputs, c: typeof ctx) => void };
    spec.sync(layer, s, x, ctx);
    assert.ok(layer.root.visible && layer.root.children.length > 0, `${name} draws in the state the walk sets up`);
    spec.sync(layer, geometry, x, ctx);
    assert.equal(layer.root.visible, false, `${name} is hidden on the geometry phase`);
    spec.sync(layer, s, x, ctx);
    assert.ok(layer.root.visible, `${name} is shown again off the geometry phase`);
  }
});
