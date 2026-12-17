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
import { fileURLToPath } from "node:url";
import type { Event, State } from "../../src/state/types.ts";
import { opened, withThemeTarget } from "../contour/harness.ts";
import { drawnBy, freshHere, movedState, settle, viewportOver } from "./headless.ts";
import { differences } from "./sceneSnapshot.ts";

const fixture = (n: string) => fileURLToPath(new URL(`../../fixtures/${n}`, import.meta.url));
const closers: (() => void)[] = [];
after(() => closers.forEach((close) => close()));

/** A gesture: the events that take A to B, and those that take B back to A. */
interface Gesture {
  what: string;
  to: Event[];
  back: Event[];
}

/** The gestures of a fixture whose state A is `s`. */
type Gestures = (s: State) => Gesture[];

const flip = (what: string, to: Event, back: Event): Gesture => ({ what, to: [to], back: [back] });

/** The events that take a just-opened set straight to `s`, as far as the gestures here change it: the switches, then the phase. */
const replayOf = (s: State): Event[] => [
  { type: "setTheme", theme: s.theme },
  { type: "setOpacity", value: s.visibility.opacity },
  { type: "setEdges", on: s.visibility.edges },
  { type: "toggleExtrudeFrames", on: s.visibility.extrudeFrames },
  { type: "toggleShowOffsets", on: s.visibility.showOffsets },
  ...(s.visibility.hidden.length ? [{ type: "setHidden", hidden: true, decls: [...s.visibility.hidden] } as Event] : []),
  { type: "setDeformScale", scale: s.deform.scale },
  { type: "setDeform", on: s.deform.on },
  { type: "setReferenceGhost", on: s.deform.ghost },
  { type: "setPhase", at: s.phase.at! },
];

/** O1 over `gestures` from the state `setup` makes; the failures, each naming the gesture, the side and the object. */
async function o1(model: string, results: string, setup: readonly Event[], gestures: Gestures, drawsAtA: readonly string[]): Promise<string[]> {
  const h = withThemeTarget(await opened(fixture(model), fixture(results)));
  const v = viewportOver(h);
  closers.push(() => {
    v.dispose();
    h.effects.dispose();
    h.host.close();
  });
  const failures: string[] = [];
  const at = async (events: readonly Event[], what: string) => {
    for (const e of events) h.store.dispatch(e);
    await settle(h, v.viewport, what, () => v.frames.flush());
    v.frames.flush();
    return drawnBy(v.viewport);
  };
  const fresh = async (live: ReturnType<typeof drawnBy>, where: string) => {
    const f = await freshHere(fixture(model), fixture(results), replayOf(h.store.get()));
    assert.deepEqual(f.state, movedState(h.store.get()), `${where}: the replay reaches the live state`);
    for (const d of differences(live, f.scene)) failures.push(`${where}, against a fresh run: ${d.at}: ${d.what}`);
  };
  const a = await at(setup, "the setup");
  // Not vacuous: A draws what the gestures are about.
  for (const root of drawsAtA) assert.ok(Object.keys(a).some((k) => k.includes(`/${root}#`)), `A draws ${root}`);
  await fresh(a, "A");
  for (const g of gestures(h.store.get())) {
    const b = await at(g.to, g.what);
    await fresh(b, `B (${g.what})`);
    const back = await at(g.back, `back from ${g.what}`);
    for (const d of differences(back, a)) failures.push(`A -> ${g.what} -> A: ${d.at}: ${d.what}`);
  }
  return failures;
}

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
