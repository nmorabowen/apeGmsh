// #3419: a section plane beyond the model's box has an empty trace; the gizmo must hide the line, not throw, and draw
// it again when the plane comes back inside.

import assert from "node:assert/strict";
import { after, test } from "node:test";
import { LineSegments2 } from "three/examples/jsm/lines/LineSegments2.js";
import { opened } from "../contour/harness.ts";
import { settle, viewportOver } from "../contract/headless.ts";

/** The plane gizmos' trace lines that are visible (the handles of a plane in edit show apart from them). */
const traces = (root: { children: readonly unknown[] }): number => root.children.filter((o) => o instanceof LineSegments2 && o.visible).length;

const rigs: (() => void)[] = [];
after(() => rigs.forEach((f) => f()));

test("#3419: an offset outside the model hides the plane's trace, and an offset inside draws it again", async () => {
  const h = await opened();
  const v = viewportOver(h);
  rigs.push(() => {
    v.dispose();
    h.effects.dispose();
    h.host.close();
  });
  const vp = v.viewport;
  h.store.dispatch({ type: "addClipPlane", normal: [1, 0, 0] });
  const id = h.store.get().clip.planes.at(-1)!.id;
  const at = async (offset: number) => {
    h.store.dispatch({ type: "setClipOffset", id, offset });
    await settle(h, vp, `offset ${offset}`);
  };
  await at(0.5);
  assert.equal(traces(vp.gizmos.root), 1, "inside the model: the trace is drawn");
  for (const offset of [100, -0.2, 2.05, 2.3]) {
    await at(offset);
    assert.equal(traces(vp.gizmos.root), 0, `offset ${offset} (outside): no trace is drawn`);
    await at(0.5);
    assert.equal(traces(vp.gizmos.root), 1, `back inside after ${offset}: the trace is drawn again`);
  }
});
