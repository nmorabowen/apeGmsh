// ADR 0145 S4 (D2): the line diagram rebuilds when one of the objects it read is replaced, and only then. It holds no
// key of its own, so each object it reads is a clause of its `reads` list, and each clause is load-bearing: this table
// replaces one input at a time (an equal copy, or a changed value), and the layer must draw again; with none replaced
// it must not. A clause deleted from the list turns its row red. (Not covered here: the card's controls and the
// drawn set, whose rows `test/contract/layers.test.ts` C3 and `drawnLayers.test.ts` hold over real moves.)

import assert from "node:assert/strict";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import * as THREE from "three";
import { LineDiagramLayer } from "../../src/renderer/lineDiagram.ts";
import type { SceneInputs } from "../../src/renderer/sceneInputs.ts";
import { lineDiagramKeysOf } from "../../src/state/lineDiagram.ts";
import type { State } from "../../src/state/types.ts";
import { opened, until } from "../contour/harness.ts";
import { over } from "../sceneFeed.ts";

const MODEL = fileURLToPath(new URL("../../fixtures/ladruno_frame3d.h5", import.meta.url));
const RESULTS = fileURLToPath(new URL("../../fixtures/ladruno_frame3d.ladruno", import.meta.url));

type Replace = (s: State, x: SceneInputs) => [State, SceneInputs];

/** Input -> how to replace just that input. */
const CASES: [string, Replace][] = [
  ["the step's data", (s, x) => [s, { ...x, held: { ...x.held, lineDiagram: { key: x.held.lineDiagram!.key, step: { ...x.held.lineDiagram!.step } } } }]],
  ["the results", (s, x) => [{ ...s, results: { ...s.results! } }, x]],
  ["the mesh", (s, x) => [{ ...s, mesh: { ...s.mesh! } }, x]],
  ["the declarations", (s, x) => [{ ...s, decls: { ...s.decls } }, x]],
  ["the definitions", (s, x) => [{ ...s, definitions: s.definitions ? { ...s.definitions } : ({} as State["definitions"]) }, x]],
  ["the sequence", (s, x) => [{ ...s, sequence: { ...s.sequence } }, x]],
  ["the theme", (s, x) => [{ ...s, theme: "light" }, { ...x, theme: "light" }]],
  ["the drawn set", (s, x) => [s, { ...x, drawn: { ...x.drawn! } }]],
  ["the positions", (s, x) => [s, { ...x, positions: { ...x.positions! } }]],
  ["the selection", (s, x) => [{ ...s, selection: { ...s.selection, decls: [s.mesh!.elements[0]!] } }, x]],
  ["the range of the colours", (s, x) => [{ ...s, lineDiagram: { ...s.lineDiagram, range: "fixed", fixed: { min: -2, max: 5 } } }, x]],
];

test("S4: the line diagram rebuilds when an object it read is replaced, and not otherwise", async () => {
  const h = await opened(MODEL, RESULTS);
  try {
    h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 0, step: 2 } });
    h.store.dispatch({ type: "setLineDiagram", on: true });
    await until(() => {
      const k = lineDiagramKeysOf(h.store.get());
      return k !== null && h.effects.currentLineDiagram()?.key === k.step && h.store.get().lineDiagram.stepRange?.key === k.step;
    }, "the line diagram's step");
    const s = h.store.get();
    const x = over(h.effects)(s, h.blobs);
    const failures: string[] = [];
    for (const [what, replace] of CASES) {
      const layer = new LineDiagramLayer(new THREE.PerspectiveCamera());
      assert.equal(layer.sync(s, h.blobs, x), true, "the first sync draws");
      // What the layer drew: its profile's vertex buffer and that buffer's write count (ADR 0145 S7a writes in place).
      const drawn = () => {
        const a = layer.profileLines.geometry.getAttribute("position") as THREE.BufferAttribute;
        return `${a.id}:${a.version}`;
      };
      const before = drawn();
      if (layer.sync(s, h.blobs, x)) failures.push(`${what}: a second sync with every input the same drew again`);
      if (drawn() !== before) failures.push(`${what}: a second sync with every input the same wrote the buffers`);
      const [s2, x2] = replace(s, x);
      layer.sync(s2, h.blobs, x2);
      if (drawn() === before) failures.push(`${what}: replaced, and the layer kept what it drew`);
      layer.dispose();
    }
    assert.deepEqual(failures, [], failures.join("\n"));
  } finally {
    h.effects.dispose();
  }
});
