// ADR 0145 D7, O1 (path independence) over a list of gestures, on a real `Viewport` in Node (test/contract/headless.ts):
// each gesture that changes what a layer draws is taken from a state A to a state B and back, and
// - at B the live scene equals the scene of a fresh run (a new store, effects and viewport) that sets B's switches first
//   and its phase last (`replayOf`: so a layer first built in B's theme, not built in A's and switched);
// - back at A the live scene equals the scene drawn at A before the gesture (A -> B -> A), and A's fresh scene.
// Shared by deformLayers.test.ts (the ghost and the markers, S8a), markerLayers.test.ts (the node and Gauss markers, S8b)
// and surfaceLayers.test.ts (the faces, their edges and the selection highlight, S8c).

import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import type { Event, State } from "../../src/state/types.ts";
import { opened, withThemeTarget } from "../contour/harness.ts";
import { drawnBy, freshHere, movedState, settle, viewportOver } from "./headless.ts";
import { differences } from "./sceneSnapshot.ts";

export const fixture = (n: string) => fileURLToPath(new URL(`../../fixtures/${n}`, import.meta.url));

/** A gesture: the events that take A to B, and those that take B back to A. */
export interface Gesture {
  what: string;
  to: Event[];
  back: Event[];
}

/** The gestures of a fixture whose state A is `s`. */
export type Gestures = (s: State) => Gesture[];

export const flip = (what: string, to: Event, back: Event): Gesture => ({ what, to: [to], back: [back] });

/** What `replayOf` replays beside movedState's slices: the selection, what colours the mesh, the stage drawn and the section planes. */
const reached = (s: State): unknown => ({
  selection: [s.selection.decls, s.selection.nodes],
  colourBy: s.visibility.colourBy,
  contour: s.visibility.colourBy === "contour" ? [s.contour.source, s.contour.field, s.contour.component, s.contour.cmap] : null,
  stage: s.stage,
  lineDiagram: s.lineDiagram.on,
  planes: s.clip.planes.map((p) => [p.normal, p.offset]),
});

/** The events that take a just-opened set straight to `s`, as far as the gestures here change it: the switches, then the phase. */
export const replayOf = (s: State): Event[] => [
  { type: "setTheme", theme: s.theme },
  // ADR 0145 S8c: what colours the mesh (the contour's field and colormap first), the stage drawn, the section planes and the selection.
  ...(s.visibility.colourBy === "contour" ? [{ type: "setContourField", source: s.contour.source, field: s.contour.field!, component: s.contour.component! } as Event, { type: "setContourCmap", cmap: s.contour.cmap } as Event] : []),
  { type: "setColourBy", by: s.visibility.colourBy },
  { type: "selectStage", index: s.stage },
  ...s.clip.planes.flatMap((p, i): Event[] => [{ type: "addClipPlane", normal: p.normal }, { type: "setClipOffset", id: `plane-${i + 1}`, offset: p.offset }]),
  ...(s.selection.decls.length ? [{ type: "selectDecls", decls: [...s.selection.decls] } as Event] : []),
  ...(s.selection.nodes.length ? [{ type: "selectNodes", tags: [...s.selection.nodes], mode: "replace" } as Event] : []),
  { type: "setOpacity", value: s.visibility.opacity },
  { type: "setEdges", on: s.visibility.edges },
  { type: "toggleExtrudeFrames", on: s.visibility.extrudeFrames },
  { type: "toggleShowOffsets", on: s.visibility.showOffsets },
  ...(s.visibility.hidden.length ? [{ type: "setHidden", hidden: true, decls: [...s.visibility.hidden] } as Event] : []),
  { type: "setLineDiagram", on: s.lineDiagram.on },
  { type: "setNodes", on: s.nodes.on },
  ...(s.nodes.size === null ? [] : [{ type: "setNodeSize", size: s.nodes.size, auto: s.nodes.auto } as Event]),
  { type: "setGaussPoints", on: s.gaussPoints.on },
  ...(s.gaussPoints.size === null ? [] : [{ type: "setGaussSize", size: s.gaussPoints.size, auto: s.gaussPoints.auto } as Event]),
  { type: "setDeformScale", scale: s.deform.scale },
  { type: "setDeform", on: s.deform.on },
  { type: "setReferenceGhost", on: s.deform.ghost },
  { type: "setMissingMarkers", on: s.deform.markers },
  { type: "setPhase", at: s.phase.at! },
];

/**
 * O1 over `gestures` from the state `setup` makes; the failures, each naming the gesture, the side and the object.
 * `closers` collects what the caller closes after its tests; `drawsAtA` names the layer roots A must draw (not vacuous).
 */
export async function o1(closers: (() => void)[], model: string, results: string, setup: readonly Event[], gestures: Gestures, drawsAtA: readonly string[]): Promise<string[]> {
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
    const f = await freshHere(fixture(model), fixture(results), replayOf(h.store.get()), reached);
    assert.deepEqual(f.state, movedState(h.store.get()), `${where}: the replay reaches the live state`);
    assert.deepEqual(f.reached, reached(h.store.get()), `${where}: the replay reaches the live selection, colours, stage, line diagram and planes`);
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
