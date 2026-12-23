// ADR 0145 S4, #3408: the card's range and the diagram are of the same beams. The Effects (the card's `stepRange` and
// its drawn-beam summary) and the layer (the colours and the ribbon) each decide which beams are drawn; both follow the
// elements the step deactivates, as SceneInputs.drawn does. With range "this step", the colour bar of the card is the
// range the layer colours over.

import assert from "node:assert/strict";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import * as THREE from "three";
import { LineDiagramLayer } from "../../src/renderer/lineDiagram.ts";
import { getLineDiagram3DBuildCount, lineDiagramKeysOf, resetLineDiagram3DBuildCount } from "../../src/state/lineDiagram.ts";
import type { State } from "../../src/state/types.ts";
import { opened, until } from "../contour/harness.ts";
import { over } from "../sceneFeed.ts";

const MODEL = fileURLToPath(new URL("../../fixtures/ladruno_frame3d.h5", import.meta.url));
const RESULTS = fileURLToPath(new URL("../../fixtures/ladruno_frame3d.ladruno", import.meta.url));

type H = Awaited<ReturnType<typeof opened>>;
type Answer = Awaited<ReturnType<H["host"]["readStep"]>>;

/** The ids (femId and meta tags) of the elements of the group named `group`, and of every element. */
function idsOf(s: State, group: string | null): Float64Array {
  const out = new Set<number>();
  for (const d of Object.values(s.decls)) {
    const el = d.element;
    if (!el || (group !== null && !el.groups.some((g) => g.endsWith(`/${group}`)))) continue;
    if (el.femId != null) out.add(el.femId);
    for (const m of el.metas ?? []) out.add(m.tag);
  }
  return Float64Array.from([...out].sort((a, b) => a - b));
}

/** Every step read answered with the step's `ON_ELEMENTS/ACTIVE` mask deactivating `dead` (none: every element on). */
function deactivating(h: H, dead: () => ReadonlySet<number>): void {
  const real = h.host.readStep.bind(h.host);
  const all = idsOf(h.store.get(), null);
  h.host.readStep = (async (req: Parameters<H["host"]["readStep"]>[0]) => {
    const off = dead();
    return { ...((await real({ ...req })) as Answer), elementActive: { ids: all, active: Uint8Array.from(all, (id) => (off.has(id) ? 0 : 1)) } } as Answer;
  }) as unknown as H["host"]["readStep"];
}

const climOf = (l: LineDiagramLayer): readonly [number, number] | null => (l as unknown as { lastClim: readonly [number, number] | null }).lastClim;

async function ready(h: H, step: number): Promise<void> {
  h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 0, step } });
  await until(() => {
    const k = lineDiagramKeysOf(h.store.get());
    const ld = h.store.get().lineDiagram;
    return k !== null && h.effects.currentLineDiagram()?.key === k.step && ld.stepRange?.key === k.step && ld.drawnBeams.length > 0;
  }, `the line diagram's step ${step}`);
}

for (const deformOn of [false, true]) {
  test(`#3408 (S4): the card's range and beams are those the layer draws, when the step deactivates elements (deformed shape ${deformOn ? "on" : "off"})`, async () => {
    const h = await opened(MODEL, RESULTS);
    try {
      let off: ReadonlySet<number> = new Set();
      deactivating(h, () => off);
      h.store.dispatch({ type: "setLineDiagram", on: true });
      // The range of this step: the colours span the beams drawn at it (the history range spans the whole run's).
      h.store.dispatch({ type: "setLineDiagramRange", range: "step" });
      if (deformOn) h.store.dispatch({ type: "setDeform", on: true });
      const layer = new LineDiagramLayer(new THREE.PerspectiveCamera());
      const scene = over(h.effects);
      const draw = () => {
        const s = h.store.get();
        layer.sync(s, h.blobs, scene(s, h.blobs));
      };
      await ready(h, 2);
      if (deformOn) await until(() => h.effects.currentDisplacement() !== null, "the displacement");
      draw();
      const all = h.store.get().lineDiagram;
      assert.equal(all.drawnBeams.length, 10);
      assert.deepEqual([all.stepRange!.min, all.stepRange!.max], climOf(layer), "every element on: the card's range is the layer's");

      // Every Girder deactivated by the step: the read of step 1 and then step 2 again carries the mask.
      off = new Set(idsOf(h.store.get(), "Girder"));
      assert.ok(off.size > 0 && off.size < 10 + 4);
      await ready(h, 1);
      await ready(h, 2);
      if (deformOn) await until(() => h.effects.currentDisplacement()?.key === deformKey(h), "the displacement of step 2");
      draw();
      const s = h.store.get();
      const drawnBeams = (layer as unknown as { lastBeams: readonly unknown[] }).lastBeams.length;
      assert.ok(drawnBeams > 0 && drawnBeams < 10, `the layer draws the beams that stay: ${drawnBeams}`);
      assert.equal(s.lineDiagram.drawnBeams.length, drawnBeams, "the card counts the beams the layer draws");
      assert.deepEqual([s.lineDiagram.stepRange!.min, s.lineDiagram.stepRange!.max], climOf(layer), "the card's range is the range the layer colours over");
      layer.dispose();
    } finally {
      h.effects.dispose();
    }
  });
}

const deformKey = (h: H): string | null => {
  const s = h.store.get();
  return s.deform.on ? (h.effects.currentDisplacement()?.key ?? null) : null;
};

test("#3408 (S4): a step that deactivates elements builds the line diagram once per step across Effects and the layer", async () => {
  for (const deformOn of [false, true]) {
    const h = await opened(MODEL, RESULTS);
    try {
      let off: ReadonlySet<number> = new Set();
      deactivating(h, () => off);
      off = new Set(idsOf(h.store.get(), "Girder"));
      const layer = new LineDiagramLayer(new THREE.PerspectiveCamera());
      const scene = over(h.effects);
      const unsub = h.store.subscribe((s) => layer.sync(s, h.blobs, scene(s, h.blobs)));
      const label = `deform ${deformOn}`;
      const done = (): boolean => {
        const cur = h.store.get();
        const k = lineDiagramKeysOf(cur);
        if (!k || h.effects.currentLineDiagram()?.key !== k.step || cur.lineDiagram.stepRange?.key !== k.step) return false;
        return layer.root.visible && cur.lineDiagram.drawnBeams.length > 0 && (!deformOn || h.effects.currentDisplacement() !== null);
      };
      const quiet = async () => {
        for (let i = 0; i < 10; i++) await new Promise((r) => setTimeout(r, 5));
      };
      h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 0, step: 0 } });
      if (deformOn) h.store.dispatch({ type: "setDeform", on: true });
      h.store.dispatch({ type: "setLineDiagram", on: true });
      await until(done, `${label}: step 0 drawn`);
      await quiet();
      const perStep: number[] = [];
      for (const step of [1, 2, 1, 0]) {
        resetLineDiagram3DBuildCount(h.store.get().decls);
        h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 0, step } });
        await until(done, `${label}: step ${step} drawn`);
        await quiet();
        perStep.push(getLineDiagram3DBuildCount(h.store.get().decls));
      }
      assert.deepEqual(perStep, [1, 1, 1, 1], `${label}: builds per step over the scrub 1, 2, 1, 0 with the Girders deactivated`);
      unsub();
      layer.dispose();
    } finally {
      h.effects.dispose();
    }
  }
});
