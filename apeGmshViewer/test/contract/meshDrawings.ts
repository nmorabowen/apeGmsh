// What the oracles of the mesh's drawings share (ADR 0145 S8c): the faces, their edges and the highlight
// (surfaceLayers.test.ts), the lines, the extruded frames and the offsets (lineLayers.test.ts). The gestures each is
// taken through, a viewport over a fixture, and a CPU stand-in for the click's element ID image.

import * as THREE from "three";
import { CLICK_LINE_PX, type PickSource } from "../../src/renderer/picking.ts";
import { fieldsOf } from "../../src/state/contour.ts";
import type { Event, State } from "../../src/state/types.ts";
import { opened, withThemeTarget } from "../contour/harness.ts";
import { settle, viewportOver } from "./headless.ts";
import { fixture, flip, type Gesture } from "./o1.ts";

export const groupsOf = (s: State): string[] => Object.values(s.decls).filter((d) => d.kind === "physical_group").map((d) => d.path);
export const elementsOf = (s: State): string[] => (s.mesh?.elements ?? []).filter((p) => p in s.decls);

/** The gestures every fixture of the mesh takes from A (deformed, coloured by group, nothing selected) and back. */
export function surfaceGestures(s: State, step: (k: number) => Event): Gesture[] {
  const groups = groupsOf(s), elements = elementsOf(s);
  const other = s.theme === "dark" ? "light" : "dark";
  const nodes = s.artifacts.model!.counts.nodes;
  const field = s.results?.stages[0] ? fieldsOf(s.results.stages[0])[0] : undefined;
  const out: Gesture[] = [
    flip("a step", step(1), step(0)),
    flip("scale x2", { type: "setDeformScale", scale: 2 * s.deform.scale }, { type: "setDeformScale", scale: s.deform.scale }),
    flip("deformed shape off", { type: "setDeform", on: false }, { type: "setDeform", on: true }),
    flip(`theme ${other}`, { type: "setTheme", theme: other }, { type: "setTheme", theme: s.theme }),
    flip("surfaces 0.35", { type: "setOpacity", value: 0.35 }, { type: "setOpacity", value: s.visibility.opacity }),
    flip("surfaces off", { type: "setOpacity", value: 0 }, { type: "setOpacity", value: s.visibility.opacity }),
    flip("edges off", { type: "setEdges", on: false }, { type: "setEdges", on: true }),
    flip("frames extruded", { type: "toggleExtrudeFrames", on: !s.visibility.extrudeFrames }, { type: "toggleExtrudeFrames", on: s.visibility.extrudeFrames }),
    flip("offsets shown", { type: "toggleShowOffsets", on: !s.visibility.showOffsets }, { type: "toggleShowOffsets", on: s.visibility.showOffsets }),
    flip("coloured by role", { type: "setColourBy", by: "role" }, { type: "setColourBy", by: s.visibility.colourBy }),
    flip("a section plane", { type: "addClipPlane", normal: [1, 0, 0] }, { type: "removeClipPlane", id: "plane-1" }),
    // The selection dims every drawing of the mesh, and the highlight draws it.
    { what: "two elements selected", to: [{ type: "selectDecls", decls: elements.slice(0, 2) }], back: [{ type: "clearSelection", kind: "element" }] },
    { what: "nodes selected", to: [{ type: "selectNodes", tags: [1, Math.min(nodes, 3)], mode: "replace" }], back: [{ type: "clearSelection", kind: "node" }] },
    selectThenHide(elements),
    // The extruded frames fade under the line diagram.
    flip("the line diagram shown", { type: "setLineDiagram", on: true }, { type: "setLineDiagram", on: false }),
  ];
  if (groups.length >= 2) {
    out.push(flip(`${groups[0]} hidden`, { type: "setHidden", hidden: true, decls: [groups[0]!] }, { type: "setHidden", hidden: false, decls: [groups[0]!] }));
    out.push(flip(`${groups[1]} isolated`, { type: "isolate", decls: [groups[1]!] }, { type: "showAll" }));
  }
  // A results stage draws the elements active in it (the stage's activation).
  if ((s.results?.stages.length ?? 0) > 1) out.push(flip("results stage 1", { type: "setPhase", at: { kind: "results", stage: 1, step: 0 } }, step(0)));
  if (field) {
    const contour: Event[] = [{ type: "setContourField", field: field.name, component: field.components[0]!.key }, { type: "setColourBy", by: "contour" }];
    out.push({ what: "coloured by the contour", to: contour, back: [{ type: "setColourBy", by: s.visibility.colourBy }] });
    out.push({ what: "the contour at another step", to: [...contour, step(1)], back: [step(0), { type: "setColourBy", by: s.visibility.colourBy }] });
    out.push({ what: "the contour's colormap", to: [...contour, { type: "setContourCmap", cmap: s.contour.cmap === "jet" ? "viridis" : "jet" }], back: [{ type: "setContourCmap", cmap: s.contour.cmap }, { type: "setColourBy", by: s.visibility.colourBy }] });
  }
  return out;
}

/** A selection, then one of its elements hidden under it: the highlight follows the drawn set, not the one it was made on. */
export const selectThenHide = (elements: readonly string[]): Gesture => ({
  what: "two elements selected, then one of them hidden",
  to: [{ type: "selectDecls", decls: elements.slice(0, 2) }, { type: "setHidden", hidden: true, decls: [elements[0]!] }],
  back: [{ type: "setHidden", hidden: false, decls: [elements[0]!] }, { type: "clearSelection", kind: "element" }],
});

export const results0: Event = { type: "setPhase", at: { kind: "results", stage: 0, step: 0 } };
export const stepOf = (k: number): Event => ({ type: "setPhase", at: { kind: "results", stage: 0, step: k } });

/** A viewport over `model` (deformed, first step) and a `go` that dispatches events and settles them. */
export async function viewportOn(closers: (() => void)[], model: string, results: string) {
  const h = withThemeTarget(await opened(fixture(model), fixture(results)));
  const v = viewportOver(h);
  closers.push(() => {
    v.dispose();
    h.effects.dispose();
    h.host.close();
  });
  const go = async (events: readonly Event[]) => {
    for (const e of events) h.store.dispatch(e);
    await settle(h, v.viewport, "a gesture", () => v.frames.flush());
    v.frames.flush();
  };
  await go([{ type: "setDeform", on: true }, results0]);
  return { h, v, go, highlight: (v.viewport as unknown as { highlight: { root: THREE.Group } }).highlight.root };
}

/**
 * A CPU stand-in for the click's element ID image (picking.ts `ClickPicker`, which needs WebGL): the element of the
 * line of the pick source within CLICK_LINE_PX of the click, else of its nearest triangle under the click, read from the
 * same source the image is drawn from, and drawn again only when the picker's key is replaced (as the image is).
 */
export class CpuClickPicker {
  sources = 0;
  private key: readonly unknown[] = [];
  private src: PickSource | null = null;
  private readonly raycaster = new THREE.Raycaster();

  elementAt(camera: THREE.Camera, key: readonly unknown[], source: () => PickSource | null, x: number, y: number, cssWidth: number): { element: number; x: number; y: number } | null {
    if (key.length !== this.key.length || key.some((k, i) => k !== this.key[i])) {
      this.key = key;
      this.src = source();
      this.sources++;
    }
    if (!this.src) return null;
    const cssHeight = 600; // test/contract/headless.ts's canvas
    const line = this.lineAt(camera, x, y, cssWidth, cssHeight);
    if (line !== null) return { element: line, x, y };
    this.raycaster.setFromCamera(new THREE.Vector2((x / cssWidth) * 2 - 1, -(y / cssHeight) * 2 + 1), camera);
    const ray = this.raycaster.ray;
    const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3(), at = new THREE.Vector3();
    let best: { element: number; d: number } | null = null;
    for (const f of [this.src.faces, this.src.frameFaces]) {
      if (!f) continue;
      const p = f.positions;
      for (let t = 0; t < p.count / 3; t++) {
        a.fromBufferAttribute(p, 3 * t);
        b.fromBufferAttribute(p, 3 * t + 1);
        c.fromBufferAttribute(p, 3 * t + 2);
        if (!ray.intersectTriangle(a, b, c, false, at)) continue;
        const d = at.distanceTo(ray.origin);
        if (!best || d < best.d) best = { element: f.element[t]!, d };
      }
    }
    return best && { element: best.element, x, y };
  }

  private lineAt(camera: THREE.Camera, x: number, y: number, w: number, h: number): number | null {
    const lines = this.src!.lines;
    if (!lines) return null;
    const px = (o: number) => {
      const p = new THREE.Vector3().fromArray(lines.positions, o).project(camera);
      return new THREE.Vector2(((p.x + 1) / 2) * w, ((1 - p.y) / 2) * h);
    };
    const at = new THREE.Vector2(x, y);
    let best: { element: number; d: number } | null = null;
    lines.element.forEach((element, i) => {
      const a = px(6 * i), ab = px(6 * i + 3).sub(a), len = ab.lengthSq();
      const t = len ? Math.min(1, Math.max(0, at.clone().sub(a).dot(ab) / len)) : 0;
      const d = at.distanceTo(a.addScaledVector(ab, t));
      if (d <= CLICK_LINE_PX && (!best || d < best.d)) best = { element, d };
    });
    return (best as { element: number } | null)?.element ?? null;
  }

  dispose(): void {}
}
