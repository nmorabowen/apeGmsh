// ADR 0145 S8a, O1 on the reference ghost and the missing-displacement markers (renderer/ghost.ts), on a real
// `Viewport` in Node (test/contract/headless.ts): each gesture that changes what they draw is taken from a state A to
// a state B and back, and
// - at B the live scene equals the scene of a fresh run (a new store, effects and viewport) that sets B's switches first
//   and its phase last (`replayOf`: so a layer first built in B's theme, not built in A's and switched);
// - back at A the live scene equals the scene drawn at A before the gesture (A -> B -> A), and A's fresh scene.
// scene.test.ts walks the ghost too, but none of its fixtures draws a node with no displacement, and its replays carry
// neither the frame extrusion nor the offsets: here contour_nodata's stage erect draws the markers, and ladruno_frame3d
// extrudes its frames and draws their offsets under the ghost.

import assert from "node:assert/strict";
import { after, test } from "node:test";
import type { Event } from "../../src/state/types.ts";
import { flip, o1 as run, type Gestures } from "./o1.ts";

const closers: (() => void)[] = [];
after(() => closers.forEach((close) => close()));

/** O1 over `gestures` from the state `setup` makes; the failures, each naming the gesture, the side and the object. */
const o1 = (model: string, results: string, setup: readonly Event[], gestures: Gestures, drawsAtA: readonly string[]) => run(closers, model, results, setup, gestures, drawsAtA);

const deformed: Event[] = [{ type: "setDeform", on: true }, { type: "setReferenceGhost", on: true }];

test("O1, contour_nodata on stage erect: the ghost and the missing-displacement markers, A -> B -> A and B fresh", async () => {
  const erect: Event = { type: "setPhase", at: { kind: "results", stage: 1, step: 0 } };
  const failures = await o1("contour_nodata.h5", "contour_nodata.results.h5", [...deformed, erect], (s) => {
    const top = Object.keys(s.decls).find((p) => p.endsWith("/physical_group/Top"))!;
    const other = s.theme === "dark" ? "light" : "dark";
    return [
      flip("reference ghost off", { type: "setReferenceGhost", on: false }, { type: "setReferenceGhost", on: true }),
      flip("deformed shape off", { type: "setDeform", on: false }, { type: "setDeform", on: true }),
      flip("a step", { type: "setPhase", at: { kind: "results", stage: 1, step: 1 } }, erect),
      flip("scale x2", { type: "setDeformScale", scale: 2 * s.deform.scale }, { type: "setDeformScale", scale: s.deform.scale }),
      flip("Top hidden", { type: "setHidden", hidden: true, decls: [top] }, { type: "setHidden", hidden: false, decls: [top] }),
      flip("stage base", { type: "setPhase", at: { kind: "results", stage: 0, step: 0 } }, erect),
      flip(`theme ${other}`, { type: "setTheme", theme: other }, { type: "setTheme", theme: s.theme }),
      flip("surfaces 0.35", { type: "setOpacity", value: 0.35 }, { type: "setOpacity", value: s.visibility.opacity }),
      flip("surfaces off", { type: "setOpacity", value: 0 }, { type: "setOpacity", value: s.visibility.opacity }),
      flip("edges off", { type: "setEdges", on: false }, { type: "setEdges", on: true }),
    ];
  }, ["ghost.root", "missingMarkers.root"]);
  assert.deepEqual(failures, [], failures.join("\n"));
});

test("O1, ladruno_frame3d: the ghost of extruded frames and their offsets, A -> B -> A and B fresh", async () => {
  const results: Event = { type: "setPhase", at: { kind: "results", stage: 0, step: 1 } };
  const failures = await o1("ladruno_frame3d.h5", "ladruno_frame3d.ladruno", [...deformed, results], (s) => [
    flip("frames extruded", { type: "toggleExtrudeFrames", on: !s.visibility.extrudeFrames }, { type: "toggleExtrudeFrames", on: s.visibility.extrudeFrames }),
    flip("offsets shown", { type: "toggleShowOffsets", on: !s.visibility.showOffsets }, { type: "toggleShowOffsets", on: s.visibility.showOffsets }),
    flip("a step", { type: "setPhase", at: { kind: "results", stage: 0, step: 2 } }, results),
    flip("reference ghost off", { type: "setReferenceGhost", on: false }, { type: "setReferenceGhost", on: true }),
  ], ["ghost.root"]);
  assert.deepEqual(failures, [], failures.join("\n"));
});
