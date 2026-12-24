// ADR 0143 S1 probe: the plane kernel changes nothing a user can see. One
// scene is built through the section-plane events a person sends (add, move,
// pose, flip, deactivate, a 7th past the limit, Apply cuts off and on), and
// at each checkpoint the planes the renderer stamps (renderer/clip.ts
// `SectionClip.planes`: normals, constants, order) are compared with a golden
// captured from the code before the refactor (main at 5cbe40237), number by
// number with `Object.is`, so even a zero's sign counts.
//
// The test imports only what existed before the kernel (the reducer and
// SectionClip), so the same file runs against the old code and the new.

import assert from "node:assert/strict";
import { test } from "node:test";
import { SectionClip } from "../../src/renderer/clip.ts";
import { initialState, reduce } from "../../src/state/reduce.ts";
import type { Event, MeshInfo, State } from "../../src/state/types.ts";

const withCenter = (center: [number, number, number]): State => ({ ...initialState, mesh: { center } as unknown as MeshInfo });

/** The planes SectionClip stamps after following `s`, as [nx, ny, nz, constant] rows. */
function stamped(s: State): number[][] {
  const clip = new SectionClip();
  clip.sync(s.clip);
  return clip.planes.map((p) => [p.normal.x, p.normal.y, p.normal.z, p.constant]);
}

/** The scene, in steps; each step's events then the golden stamped list after them. */
const STEPS: [string, Event[], number[][]][] = [
  ["three planes through the centre", [
    { type: "addClipPlane", normal: [0, 0, 1] },
    { type: "addClipPlane", normal: [1, 2, 2] },
    { type: "addClipPlane", normal: [-1, 0, 0] },
  ], [[0, 0, 1, -3], [0.3333333333333333, 0.6666666666666666, 0.6666666666666666, -3.6666666666666665], [-1, 0, 0, 1]]],
  ["moved, flipped, posed, renormalled", [
    { type: "setClipOffset", id: "plane-1", offset: 4.25 },
    { type: "setClipFlipped", id: "plane-2", flipped: true },
    { type: "setClipPose", id: "plane-3", normal: [0, 3, 4], offset: 10 },
    { type: "setClipNormal", id: "plane-1", normal: [1, 1, 0] },
  ], [[0.7071067811865475, 0.7071067811865475, 0, -2.1213203435596424], [-0.3333333333333333, -0.6666666666666666, -0.6666666666666666, 3.6666666666666665], [0, 0.6, 0.8, -2]]],
  ["a zero offset, flipped and not", [
    { type: "addClipPlane", normal: [0, 1, 0] },
    { type: "setClipOffset", id: "plane-4", offset: -0 },
    { type: "addClipPlane", normal: [0, 1, 0] },
    { type: "setClipOffset", id: "plane-5", offset: -0 },
    { type: "setClipFlipped", id: "plane-5", flipped: true },
  ], [[0.7071067811865475, 0.7071067811865475, 0, -2.1213203435596424], [-0.3333333333333333, -0.6666666666666666, -0.6666666666666666, 3.6666666666666665], [0, 0.6, 0.8, -2], [0, 1, 0, 0], [-0, -1, -0, -0]]],
  ["six cut, a 7th past the limit stays inactive", [
    { type: "addClipPlane", normal: [1, 0, 0] },
    { type: "addClipPlane", normal: [0, 0, -1] },
    { type: "setClipActive", id: "plane-7", active: true },
  ], [[0.7071067811865475, 0.7071067811865475, 0, -2.1213203435596424], [-0.3333333333333333, -0.6666666666666666, -0.6666666666666666, 3.6666666666666665], [0, 0.6, 0.8, -2], [0, 1, 0, 0], [-0, -1, -0, -0], [1, 0, 0, -1]]],
  ["one deactivated, the 7th swapped in", [
    { type: "setClipActive", id: "plane-2", active: false },
    { type: "setClipActive", id: "plane-7", active: true },
  ], [[0.7071067811865475, 0.7071067811865475, 0, -2.1213203435596424], [0, 0.6, 0.8, -2], [0, 1, 0, 0], [-0, -1, -0, -0], [1, 0, 0, -1], [0, 0, -1, 3]]],
  ["Apply cuts off", [{ type: "setApplyCuts", on: false }], []],
  ["Apply cuts on, one removed", [
    { type: "setApplyCuts", on: true },
    { type: "removeClipPlane", id: "plane-4" },
  ], [[0.7071067811865475, 0.7071067811865475, 0, -2.1213203435596424], [0, 0.6, 0.8, -2], [-0, -1, -0, -0], [1, 0, 0, -1], [0, 0, -1, 3]]],
];

test("ADR 0143 S1 probe: the stamped plane list of an event-built scene is the pre-kernel one, sign of zero included", () => {
  let s = withCenter([1, 2, 3]);
  for (const [what, events, golden] of STEPS) {
    s = events.reduce(reduce, s);
    const got = stamped(s);
    assert.equal(got.length, golden.length, `${what}: ${JSON.stringify(got)}`);
    got.forEach((row, i) => row.forEach((x, k) => {
      assert.ok(Object.is(x, golden[i]![k]), `${what}: plane ${i} component ${k} is ${Object.is(x, -0) ? "-0" : x}, the golden ${Object.is(golden[i]![k], -0) ? "-0" : golden[i]![k]}`);
    }));
  }
});
