// ADR 0145 D4 (S7a), O2 unmasked: no silent change where one writer alone changes the scene. O2's walk
// (scene.test.ts) turns every card, the ghost and a section plane on, and its fixtures draw faces, so a change the
// scene digest missed is masked there by another writer's change in the same pass. Here the scenes are line-only
// models with no card on: a deform-scale drag, a step and a section plane moved are each the only writer, so
// a digest field left out (the interleaved buffers' version the deformed lines are written through, the planes
// the viewport digests as extras) is a change drawn by no frame. Each look while the gesture settles asks:
// the drawn scene (its snapshot, and the section planes, which the snapshot leaves out) differs from the last
// one rendered ⇒ a frame is on its way.

import assert from "node:assert/strict";
import { after, test } from "node:test";
import { fileURLToPath } from "node:url";
import type { Event } from "../../src/state/types.ts";
import { opened, tick, withThemeTarget } from "../contour/harness.ts";
import { drawnBy, sceneOf, settle, viewportOver } from "./headless.ts";
import { digest } from "./sceneSnapshot.ts";

const fixture = (n: string) => fileURLToPath(new URL(`../../fixtures/${n}`, import.meta.url));
const closers: (() => void)[] = [];
after(() => closers.forEach((close) => close()));

/** Line-only models (beams and hinges, no faces): the deformed lines are the only drawing a step or a scale moves. */
const LINE_ONLY: [string, string][] = [
  ["ladruno_hinges2d.h5", "ladruno_hinges2d.ladruno"],
  ["line_oracle_cantilever3d.h5", "line_oracle_cantilever3d.ladruno"],
];

async function rig(model: string, results: string) {
  const h = withThemeTarget(await opened(fixture(model), fixture(results)));
  const v = viewportOver(h);
  closers.push(() => {
    v.dispose();
    h.effects.dispose();
    h.host.close();
  });
  const planes = () => (v.viewport as unknown as { clip: { planes: { normal: { x: number; y: number; z: number }; constant: number }[] } }).clip.planes.map((p) => `${p.normal.x},${p.normal.y},${p.normal.z},${p.constant}`).join(";");
  const now = () => `${digest(drawnBy(v.viewport))}|${planes()}`;
  let drawn = "";
  v.renderer.onRender = (s) => {
    if (s === sceneOf(v.viewport)) drawn = now();
  };
  const setup: Event[] = [
    { type: "setDeform", on: true },
    { type: "addClipPlane", normal: [1, 0, 0] },
    // Traces off: a plane at rest draws no trace, so its move asks for no gizmo frame, and the planes the viewport
    // digests are the only writer of a plane moved.
    { type: "setShowGizmos", on: false },
    { type: "setPhase", at: { kind: "results", stage: 0, step: 0 } },
  ];
  for (const e of setup) h.store.dispatch(e);
  await settle(h, v.viewport, "the setup", () => v.frames.flush());
  await tick();
  v.frames.flush();
  /** Dispatch `e` and settle it, looking after every store event and poll: the silent changes, by when they were seen. */
  const gesture = async (e: Event): Promise<string[]> => {
    const silent: string[] = [];
    let changed = 0;
    const look = (when: string) => {
      const scene = now();
      if (scene !== drawn) {
        changed++;
        if (!v.frames.pending) silent.push(`${e.type}: the scene changed at ${when} with no frame on its way`);
      }
      v.frames.flush();
    };
    const off = h.store.subscribe(() => look("a store event"));
    h.store.dispatch(e);
    await settle(h, v.viewport, e.type, () => look("a settle poll"));
    for (let i = 0; i < 3; i++) {
      await tick();
      look("a tick");
    }
    off();
    if (!changed) silent.push(`${e.type}: vacuous, the scene never changed`);
    return silent;
  };
  return { h, gesture };
}

for (const [model, results] of LINE_ONLY) {
  test(`O2 unmasked, ${results}: a deform-scale drag, a step and a section plane moved, each the only writer, draw their frames`, async () => {
    const { h, gesture } = await rig(model, results);
    const scale = h.store.get().deform.scale;
    const silent = [
      ...(await gesture({ type: "setDeformScale", scale: scale * 1.5 })),
      ...(await gesture({ type: "setResultStep", step: 1 })),
      ...(await gesture({ type: "setClipOffset", id: "plane-1", offset: 0.25 })),
    ];
    assert.deepEqual(silent, [], silent.join("\n"));
  });
}
