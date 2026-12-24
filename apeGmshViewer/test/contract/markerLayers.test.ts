// ADR 0145 S8b, O1 on the node markers (renderer/nodeLayer.ts) and the Gauss point and station markers (renderer/gauss.ts),
// on a real `Viewport` in Node (test/contract/headless.ts, shared with deformLayers.test.ts through ./o1.ts): each gesture
// that changes what they draw is taken from a state A to a state B and back; at B the live scene equals a fresh run's, and
// back at A it equals the scene drawn at A before the gesture. The gestures are the ones the markers answer to: their
// switch and their size, a step, a deform-scale drag, the stage, the hidden set and isolation, the theme and the deformed
// shape. scene.test.ts walks both layers too, but its replays carry neither marker size, and a walk that never changes
// a size cannot see a size kept from the wrong side of a switch.

import assert from "node:assert/strict";
import { after, test } from "node:test";
import type { Event } from "../../src/state/types.ts";
import { flip, o1 as run, type Gestures } from "./o1.ts";

const closers: (() => void)[] = [];
after(() => closers.forEach((close) => close()));

const o1 = (model: string, results: string, setup: readonly Event[], gestures: Gestures, drawsAtA: readonly string[]) => run(closers, model, results, setup, gestures, drawsAtA);

const erect: Event = { type: "setPhase", at: { kind: "results", stage: 1, step: 0 } };

test("O1, contour_nodata on stage erect: the node markers, A -> B -> A and B fresh", async () => {
  const failures = await o1("contour_nodata.h5", "contour_nodata.results.h5", [{ type: "setDeform", on: true }, { type: "setNodes", on: true }, { type: "setNodeSize", size: 6 }, erect], (s) => {
    const top = Object.keys(s.decls).find((p) => p.endsWith("/physical_group/Top"))!;
    const other = s.theme === "dark" ? "light" : "dark";
    return [
      flip("node size 11", { type: "setNodeSize", size: 11 }, { type: "setNodeSize", size: 6 }),
      flip("node markers off", { type: "setNodes", on: false }, { type: "setNodes", on: true }),
      { what: "node markers off, a step, on", to: [{ type: "setNodes", on: false }, { type: "setPhase", at: { kind: "results", stage: 1, step: 1 } }, { type: "setNodes", on: true }], back: [erect] },
      { what: "node markers off, the theme, on", to: [{ type: "setNodes", on: false }, { type: "setTheme", theme: other }, { type: "setNodes", on: true }], back: [{ type: "setTheme", theme: s.theme }] },
      flip("a step", { type: "setPhase", at: { kind: "results", stage: 1, step: 1 } }, erect),
      flip("scale x2", { type: "setDeformScale", scale: 2 * s.deform.scale }, { type: "setDeformScale", scale: s.deform.scale }),
      flip("deformed shape off", { type: "setDeform", on: false }, { type: "setDeform", on: true }),
      flip("stage base", { type: "setPhase", at: { kind: "results", stage: 0, step: 0 } }, erect),
      flip("Top hidden", { type: "setHidden", hidden: true, decls: [top] }, { type: "setHidden", hidden: false, decls: [top] }),
      flip("an element isolated", { type: "isolate", decls: ["mesh/element/638"] }, { type: "showAll" }),
      flip(`theme ${other}`, { type: "setTheme", theme: other }, { type: "setTheme", theme: s.theme }),
      flip("surfaces off", { type: "setOpacity", value: 0 }, { type: "setOpacity", value: s.visibility.opacity }),
    ];
  }, ["nodes.root"]);
  assert.deepEqual(failures, [], failures.join("\n"));
});

test("O1, ladruno_frame3d: the node markers of frames, extruded and with offsets, A -> B -> A and B fresh", async () => {
  const results: Event = { type: "setPhase", at: { kind: "results", stage: 0, step: 1 } };
  const failures = await o1("ladruno_frame3d.h5", "ladruno_frame3d.ladruno", [{ type: "setDeform", on: true }, { type: "setNodes", on: true }, { type: "setNodeSize", size: 7 }, results], (s) => [
    flip("node size 12", { type: "setNodeSize", size: 12 }, { type: "setNodeSize", size: 7 }),
    flip("node markers off", { type: "setNodes", on: false }, { type: "setNodes", on: true }),
    flip("frames extruded", { type: "toggleExtrudeFrames", on: !s.visibility.extrudeFrames }, { type: "toggleExtrudeFrames", on: s.visibility.extrudeFrames }),
    flip("offsets shown", { type: "toggleShowOffsets", on: !s.visibility.showOffsets }, { type: "toggleShowOffsets", on: s.visibility.showOffsets }),
    flip("a step", { type: "setPhase", at: { kind: "results", stage: 0, step: 2 } }, results),
    flip("scale x2", { type: "setDeformScale", scale: 2 * s.deform.scale }, { type: "setDeformScale", scale: s.deform.scale }),
    flip("deformed shape off", { type: "setDeform", on: false }, { type: "setDeform", on: true }),
    flip("the mesh phase", { type: "setPhase", at: { kind: "mesh" } }, results),
  ], ["nodes.root"]);
  assert.deepEqual(failures, [], failures.join("\n"));
});

test("O1, ladruno_quad2d: the Gauss points, A -> B -> A and B fresh", async () => {
  const results: Event = { type: "setPhase", at: { kind: "results", stage: 0, step: 1 } };
  const failures = await o1("ladruno_quad2d.h5", "ladruno_quad2d.ladruno", [{ type: "setDeform", on: true }, { type: "setGaussPoints", on: true }, { type: "setGaussSize", size: 6 }, results], (s) => {
    const other = s.theme === "dark" ? "light" : "dark";
    const group = Object.keys(s.decls).find((p) => s.decls[p]!.kind === "physical_group")!;
    return [
      flip("Gauss size 11", { type: "setGaussSize", size: 11 }, { type: "setGaussSize", size: 6 }),
      flip("Gauss points off", { type: "setGaussPoints", on: false }, { type: "setGaussPoints", on: true }),
      { what: "Gauss points off, a step, on", to: [{ type: "setGaussPoints", on: false }, { type: "setPhase", at: { kind: "results", stage: 0, step: 0 } }, { type: "setGaussPoints", on: true }], back: [results] },
      flip("a step", { type: "setPhase", at: { kind: "results", stage: 0, step: 0 } }, results),
      flip("scale x2", { type: "setDeformScale", scale: 2 * s.deform.scale }, { type: "setDeformScale", scale: s.deform.scale }),
      flip("deformed shape off", { type: "setDeform", on: false }, { type: "setDeform", on: true }),
      flip("a group hidden", { type: "setHidden", hidden: true, decls: [group] }, { type: "setHidden", hidden: false, decls: [group] }),
      flip(`theme ${other}`, { type: "setTheme", theme: other }, { type: "setTheme", theme: s.theme }),
    ];
  }, ["gauss.root"]);
  assert.deepEqual(failures, [], failures.join("\n"));
});

test("O1, ladruno_frame3d: the beam stations (Gauss markers on frames), A -> B -> A and B fresh", async () => {
  const results: Event = { type: "setPhase", at: { kind: "results", stage: 0, step: 1 } };
  const failures = await o1("ladruno_frame3d.h5", "ladruno_frame3d.ladruno", [{ type: "setDeform", on: true }, { type: "setGaussPoints", on: true }, { type: "setGaussSize", size: 6 }, results], (s) => {
    const other = s.theme === "dark" ? "light" : "dark";
    return [
      flip("station size 11", { type: "setGaussSize", size: 11 }, { type: "setGaussSize", size: 6 }),
      flip("stations off", { type: "setGaussPoints", on: false }, { type: "setGaussPoints", on: true }),
      flip("a step", { type: "setPhase", at: { kind: "results", stage: 0, step: 2 } }, results),
      flip("scale x2", { type: "setDeformScale", scale: 2 * s.deform.scale }, { type: "setDeformScale", scale: s.deform.scale }),
      flip("deformed shape off", { type: "setDeform", on: false }, { type: "setDeform", on: true }),
      flip(`theme ${other}`, { type: "setTheme", theme: other }, { type: "setTheme", theme: s.theme }),
    ];
  }, ["gauss.root"]);
  assert.deepEqual(failures, [], failures.join("\n"));
});
