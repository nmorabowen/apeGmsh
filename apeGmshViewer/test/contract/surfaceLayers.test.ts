// ADR 0145 S8c: the faces (with their slab), their outline edges and the selection highlight are registry layers
// (renderer/surfaces.ts, renderer/highlight.ts). They were drawn inline by viewport.ts, the faces and edges in its
// `content` group and the highlight in its `highlight` group; what those groups gave them is held here:
// - O1 (path independence) on a real `Viewport` in Node (./o1.ts): each gesture the brief names that changes what these
//   layers draw (a step, a scale, a stage, an isolate, a group hidden, the opacity, the edges, the theme, the frames
//   extruded and their offsets, a selection, what colours the mesh and the contour's step, a section plane) is taken
//   from A to B and back, B against a fresh run and A -> B -> A against A;
// - the picking: a click picks the element and the node under it, through the faces the surfaces layer draws, before
//   and after the deformed shape moves them, a rebuild and the opacity (the click's ID image needs WebGL: a CPU
//   stand-in reads the same pick source the image is drawn from);
// - the slab's in-place write (no contract fixture carries a shell thickness): a deformed shape moves it in place, and
//   uploads it.
// The geometry phase is test/contract/geometryPhase.test.ts's, the one-writer and missed-frame oracles are scene.test.ts
// (O3) and missedFrame.test.ts's, the reads O4 (layerReads.test.ts) and the cost O7 (incremental.test.ts).

import assert from "node:assert/strict";
import { after, test } from "node:test";
import * as THREE from "three";
import type { PickSource } from "../../src/renderer/picking.ts";
import type { SceneInputs } from "../../src/renderer/sceneInputs.ts";
import { DIM, DIM_EDGE_OPACITY } from "../../src/renderer/meshColours.ts";
import { SurfacesLayer } from "../../src/renderer/surfaces.ts";
import { markedNodePx } from "../../src/renderer/viewportPick.ts";
import { BlobStore } from "../../src/state/blobs.ts";
import { fieldsOf } from "../../src/state/contour.ts";
import { initialState } from "../../src/state/store.ts";
import type { Event, MeshInfo, State } from "../../src/state/types.ts";
import { opened, withThemeTarget } from "../contour/harness.ts";
import { settle, viewportOver } from "./headless.ts";
import { thick } from "./shellThickness.ts";
import { fixture, flip, o1 as run, type Gesture, type Gestures } from "./o1.ts";

const closers: (() => void)[] = [];
after(() => closers.forEach((close) => close()));
const o1 = (model: string, results: string, setup: readonly Event[], gestures: Gestures, drawsAtA: readonly string[]) => run(closers, model, results, setup, gestures, drawsAtA);

const groupsOf = (s: State): string[] => Object.values(s.decls).filter((d) => d.kind === "physical_group").map((d) => d.path);
const elementsOf = (s: State): string[] => (s.mesh?.elements ?? []).filter((p) => p in s.decls);

/** The gestures every surface fixture takes from A (deformed, coloured by group, nothing selected) and back. */
function surfaceGestures(s: State, step: (k: number) => Event): Gesture[] {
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
const selectThenHide = (elements: readonly string[]): Gesture => ({
  what: "two elements selected, then one of them hidden",
  to: [{ type: "selectDecls", decls: elements.slice(0, 2) }, { type: "setHidden", hidden: true, decls: [elements[0]!] }],
  back: [{ type: "setHidden", hidden: false, decls: [elements[0]!] }, { type: "clearSelection", kind: "element" }],
});

const results0: Event = { type: "setPhase", at: { kind: "results", stage: 0, step: 0 } };
const stepOf = (k: number): Event => ({ type: "setPhase", at: { kind: "results", stage: 0, step: k } });

for (const [model, results] of [
  ["contour_staged.h5", "contour_staged.results.h5"],
  ["ladruno_quad2d.h5", "ladruno_quad2d.ladruno"],
  ["ladruno_shells3d.h5", "ladruno_shells3d.ladruno"],
] as const) {
  test(`O1, ${results}: the faces and their edges, A -> B -> A and B fresh`, async () => {
    const failures = await o1(model, results, [{ type: "setDeform", on: true }, results0], (s) => surfaceGestures(s, stepOf), ["surfaces.root", "edges.root"]);
    assert.deepEqual(failures, [], failures.join("\n"));
  });
}

// The shell slab: ladruno_shells3d given a thickness as it loads (./shellThickness.ts), its frames extruded at A.
test("O1, ladruno_shells3d with a shell thickness: the faces, the slab and its rims, A -> B -> A and B fresh", async () => {
  const shim = thick(200);
  try {
    const failures = await o1("ladruno_shells3d.h5", "ladruno_shells3d.ladruno", [{ type: "setDeform", on: true }, { type: "toggleExtrudeFrames", on: true }, results0], (s) => {
      assert.ok(s.mesh?.shellThickness, "the model loaded with a shell thickness");
      return surfaceGestures(s, stepOf);
    }, ["surfaces.root", "edges.root"]);
    assert.deepEqual(failures, [], failures.join("\n"));
  } finally {
    shim.off();
  }
});

test("the shell slab and its rims: drawn while the frames are extruded, hidden with the faces and the edges, and dimmed with the selection", async () => {
  const shim = thick(200);
  try {
    const r = await viewportOn("ladruno_shells3d.h5", "ladruno_shells3d.ladruno");
    await r.go([{ type: "toggleExtrudeFrames", on: true }]);
    const root = (r.v.viewport as unknown as { surfaces: SurfacesLayer }).surfaces.root;
    const slab = () => root.children.find((o) => o.name === "shellSlab") as THREE.Mesh;
    const rims = () => root.children.find((o) => o.name === "shellSlabEdges") as THREE.LineSegments;
    assert.ok(slab() && rims(), "the slab and its rims are drawn");
    const dims = () => ({ slab: (slab().material as THREE.MeshStandardMaterial).color.r, rims: (rims().material as THREE.LineBasicMaterial).opacity });
    const lit = dims();
    assert.equal(lit.slab, 1, "nothing selected: the slab is lit");
    await r.go([{ type: "selectDecls", decls: elementsOf(r.h.store.get()).slice(0, 1) }]);
    assert.deepEqual(dims(), { slab: DIM, rims: DIM_EDGE_OPACITY }, "an element selected: the slab and its rims dim");
    await r.go([{ type: "clearSelection", kind: "element" }, { type: "selectNodes", tags: [1], mode: "replace" }]);
    assert.deepEqual(dims(), { slab: DIM, rims: DIM_EDGE_OPACITY }, "a node selected: the slab and its rims dim");
    await r.go([{ type: "clearSelection", kind: "node" }]);
    assert.deepEqual(dims(), lit, "the selection cleared: lit again");
    await r.go([{ type: "setEdges", on: false }]);
    assert.deepEqual([slab().visible, rims().visible], [true, false], "edges off: the rims hide, the slab stays");
    await r.go([{ type: "setEdges", on: true }, { type: "setOpacity", value: 0 }]);
    assert.deepEqual([slab().visible, rims().visible], [false, false], "surfaces off: the slab and its rims hide");
    await r.go([{ type: "setOpacity", value: 1 }, { type: "toggleExtrudeFrames", on: false }]);
    assert.equal(slab(), undefined, "the frames not extruded: no slab");
  } finally {
    shim.off();
  }
});

test("O1, contour_staged: the selection highlight (elements and nodes selected), A -> B -> A and B fresh", async () => {
  const failures = await o1(
    "contour_staged.h5",
    "contour_staged.results.h5",
    [{ type: "setDeform", on: true }, results0, { type: "selectNodes", tags: [1, 2], mode: "replace" }],
    (s) => {
      const groups = groupsOf(s);
      const other = s.theme === "dark" ? "light" : "dark";
      const decls = elementsOf(s).slice(0, 2);
      return [
        // Selected after the setup's nodes: the element kind stays the one a click acts on, and outlines the elements.
        { what: "two elements selected", to: [{ type: "selectDecls", decls }], back: [{ type: "clearSelection", kind: "element" }] },
        { what: "two elements selected, then a step", to: [{ type: "selectDecls", decls }, stepOf(1)], back: [results0, { type: "clearSelection", kind: "element" }] },
        flip("a step", stepOf(1), results0),
        flip("scale x2", { type: "setDeformScale", scale: 2 * s.deform.scale }, { type: "setDeformScale", scale: s.deform.scale }),
        flip(`theme ${other}`, { type: "setTheme", theme: other }, { type: "setTheme", theme: s.theme }),
        flip("surfaces 0.35", { type: "setOpacity", value: 0.35 }, { type: "setOpacity", value: s.visibility.opacity }),
        flip("edges off", { type: "setEdges", on: false }, { type: "setEdges", on: true }),
        flip("offsets shown", { type: "toggleShowOffsets", on: !s.visibility.showOffsets }, { type: "toggleShowOffsets", on: s.visibility.showOffsets }),
        flip(`${groups[0]} hidden`, { type: "setHidden", hidden: true, decls: [groups[0]!] }, { type: "setHidden", hidden: false, decls: [groups[0]!] }),
        flip(`${groups[1]} isolated`, { type: "isolate", decls: [groups[1]!] }, { type: "showAll" }),
        selectThenHide(elementsOf(s)),
        flip("another node selected", { type: "selectNodes", tags: [5], mode: "replace" }, { type: "selectNodes", tags: [1, 2], mode: "replace" }),
      ];
    },
    ["highlight.root", "surfaces.root"],
  );
  assert.deepEqual(failures, [], failures.join("\n"));
});

// ---------------------------------------------------------------------------
// The visibility rules: O1 compares a live path with a fresh one, and a rule both get wrong alike passes it. Each rule is
// held here against what it must draw.

test("the visibility rules: the opacity, the edges switch, a hidden group, an isolate, a stage and the selection's dim", async () => {
  const h = withThemeTarget(await opened(fixture("contour_staged.h5"), fixture("contour_staged.results.h5")));
  const v = viewportOver(h);
  closers.push(() => {
    v.dispose();
    h.effects.dispose();
    h.host.close();
  });
  const vp = v.viewport as unknown as { surfaces: SurfacesLayer; edges: { root: THREE.Group }; highlight: { root: THREE.Group }; caps: { material: THREE.MeshStandardMaterial } };
  const go = async (events: readonly Event[]) => {
    for (const e of events) h.store.dispatch(e);
    await settle(h, v.viewport, "a gesture", () => v.frames.flush());
    v.frames.flush();
  };
  await go([{ type: "setDeform", on: true }, results0]);
  const faces = () => vp.surfaces.faces!;
  const edges = () => vp.edges.root.children[0] as THREE.LineSegments;
  const count = () => faces().geometry.getAttribute("position").count;
  const shown = () => ({ faces: faces().visible, edges: edges().visible });
  assert.deepEqual(shown(), { faces: true, edges: true }, "opacity 1, edges on: both drawn");
  const all = count();
  await go([{ type: "setOpacity", value: 0.35 }]);
  assert.deepEqual(shown(), { faces: true, edges: true }, "opacity 0.35: both drawn");
  assert.ok((faces().material as THREE.Material).transparent, "opacity 0.35: the faces blend");
  await go([{ type: "setOpacity", value: 0 }]);
  assert.deepEqual(shown(), { faces: false, edges: false }, "opacity 0: the faces and their edges are hidden");
  await go([{ type: "setOpacity", value: 1 }, { type: "setEdges", on: false }]);
  assert.deepEqual(shown(), { faces: true, edges: false }, "edges off: the faces only");
  await go([{ type: "setEdges", on: true }]);
  const groups = groupsOf(h.store.get());
  await go([{ type: "setHidden", hidden: true, decls: [groups[0]!] }]);
  const hidden = count();
  assert.ok(hidden < all, `${groups[0]} hidden: fewer faces (${hidden} of ${all})`);
  await go([{ type: "setHidden", hidden: false, decls: [groups[0]!] }, { type: "isolate", decls: [groups[0]!] }]);
  const isolated = count();
  assert.ok(isolated < all && isolated + hidden === all, `${groups[0]} isolated: its faces only (${isolated}, ${hidden} hidden, of ${all})`);
  await go([{ type: "showAll" }]);
  assert.equal(count(), all, "all shown again");
  // Stage 0 activates fewer elements than stage 1 (contour_staged's staged construction).
  await go([{ type: "setPhase", at: { kind: "results", stage: 1, step: 0 } }]);
  assert.ok(count() > all, `results stage 1: the elements it activates drawn too (${count()}, ${all} at stage 0)`);
  await go([results0]);
  assert.equal(count(), all, "results stage 0 again");
  const s = h.store.get();
  // The selection dims every drawing of the mesh (meshColours.ts `selectionDims`): an element or a node selected alike.
  const dims = () => ({ faces: (faces().material as THREE.MeshStandardMaterial).color.r, edges: (edges().material as THREE.LineBasicMaterial).opacity, caps: vp.caps.material.color.r });
  const lit = dims();
  assert.equal(lit.faces, 1, "nothing selected: the faces are lit");
  await go([{ type: "selectDecls", decls: elementsOf(s).slice(0, 1) }]);
  assert.deepEqual(dims(), { faces: DIM, edges: DIM_EDGE_OPACITY, caps: DIM }, "an element selected: the faces, the edges and the caps dim");
  assert.ok(vp.highlight.root.children.length > 0, "an element selected: the highlight draws it");
  await go([{ type: "clearSelection", kind: "element" }]);
  assert.deepEqual(dims(), lit, "the selection cleared: lit again");
  await go([{ type: "selectNodes", tags: [1], mode: "replace" }]);
  assert.deepEqual(dims(), { faces: DIM, edges: DIM_EDGE_OPACITY, caps: DIM }, "a node selected: the faces, the edges and the caps dim");
  // A rebuild under the node selection keeps the dim (the rebuild dimmed for elements only).
  await go([{ type: "setHidden", hidden: true, decls: [groups[0]!] }]);
  assert.deepEqual(dims(), { faces: DIM, edges: DIM_EDGE_OPACITY, caps: DIM }, "a node selected, a group hidden: still dimmed");
});

// ---------------------------------------------------------------------------
// The highlight's constants: O1 compares two runs of the same code, so a constant both get wrong alike passes it.

/** A viewport over `model` (deformed, first step) and a `go` that dispatches events and settles them. */
async function viewportOn(model: string, results: string) {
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

/** Each highlight object: its kind, draw order, depth test and (for thick lines) width, (for the fill) opacity, (for points) size. */
const looks = (root: THREE.Group) =>
  root.children.map((o) => {
    const m = (o as THREE.Mesh).material as THREE.Material & { linewidth?: number; size?: number };
    return {
      kind: o instanceof THREE.Points ? "points" : o instanceof THREE.Mesh && !("isLineSegments2" in o) ? "fill" : "lines",
      order: o.renderOrder,
      depthTest: m.depthTest,
      ...(o instanceof THREE.Points ? { size: m.size } : o instanceof THREE.Mesh && !("isLineSegments2" in o) ? { opacity: m.opacity } : { width: m.linewidth }),
    };
  });

test("the selection highlight draws over the model: the fill at order 9, the lines at 10, the nodes at 11, none depth-tested; the element kind faint while the node kind is active", async () => {
  const solid = await viewportOn("contour_staged.h5", "contour_staged.results.h5");
  await solid.go([{ type: "selectDecls", decls: elementsOf(solid.h.store.get()).slice(0, 2) }, { type: "selectNodes", tags: [1], mode: "replace" }]);
  assert.deepEqual(looks(solid.highlight), [
    { kind: "lines", order: 10, depthTest: false, width: 6 },
    { kind: "fill", order: 9, depthTest: false, opacity: 0.6 },
    { kind: "points", order: 11, depthTest: false, size: 14 },
  ], "element kind active: the outline, the fill and the node");
  await solid.go([{ type: "setWorkspaceKind", kind: "nodes" }]);
  assert.deepEqual(looks(solid.highlight), [
    { kind: "fill", order: 9, depthTest: false, opacity: 0.2 },
    { kind: "points", order: 11, depthTest: false, size: 14 },
  ], "node kind active: no outline, the fill faint");
  // The segments: a frame model's beams.
  const frame = await viewportOn("ladruno_frame3d.h5", "ladruno_frame3d.ladruno");
  await frame.go([{ type: "selectDecls", decls: elementsOf(frame.h.store.get()).slice(0, 2) }]);
  assert.deepEqual(looks(frame.highlight).filter((l) => l.kind === "lines"), [{ kind: "lines", order: 10, depthTest: false, width: 9 }], "element kind active: the segments 9 px");
  await frame.go([{ type: "setWorkspaceKind", kind: "nodes" }]);
  assert.deepEqual(looks(frame.highlight).filter((l) => l.kind === "lines"), [{ kind: "lines", order: 10, depthTest: false, width: 4 }], "node kind active: the segments faint, 4 px");
});

test("the selected nodes' marker follows the node markers' size, as the hover mark does, resized in place", async () => {
  const r = await viewportOn("ladruno_quad2d.h5", "ladruno_quad2d.ladruno");
  await r.go([{ type: "setNodeSize", size: 10 }, { type: "selectNodes", tags: [1, 2], mode: "replace" }]);
  const points = r.highlight.children.find((o) => o instanceof THREE.Points) as THREE.Points;
  assert.equal((points.material as THREE.PointsMaterial).size, markedNodePx(10), "node size 10: the selected nodes are 22 px");
  assert.equal(markedNodePx(10), 22);
  await r.go([{ type: "setNodeSize", size: 12 }]);
  assert.equal(r.highlight.children.find((o) => o instanceof THREE.Points), points, "resized in place, not rebuilt");
  assert.equal((points.material as THREE.PointsMaterial).size, 26, "node size 12: 26 px, with no step");
  await r.go([{ type: "setNodeSize", size: 3 }]);
  assert.equal((points.material as THREE.PointsMaterial).size, 14, "node size 3: the 14 px floor");
});

// ---------------------------------------------------------------------------
// Picking through the layers.

/**
 * A CPU stand-in for the click's element ID image (picking.ts `ClickPicker`, which needs WebGL): the element of the
 * nearest triangle of the pick source under the click, read from the same source the image is drawn from, and drawn
 * again only when the picker's key is replaced (as the image is).
 */
class CpuClickPicker {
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

  dispose(): void {}
}

test("picking: a click picks the element and the node under it through the faces the surfaces layer draws, before and after they move, a rebuild and the opacity", async () => {
  const h = withThemeTarget(await opened(fixture("ladruno_quad2d.h5"), fixture("ladruno_quad2d.ladruno")));
  const v = viewportOver(h);
  closers.push(() => {
    v.dispose();
    h.effects.dispose();
    h.host.close();
  });
  const vp = v.viewport;
  const cpu = new CpuClickPicker();
  (vp as unknown as { picker: { clickPicker: unknown } }).picker.clickPicker = cpu;
  const go = async (events: readonly Event[], what: string) => {
    for (const e of events) h.store.dispatch(e);
    await settle(h, vp, what, () => v.frames.flush());
    v.frames.flush();
    // A render places the camera and the scene (the headless renderer draws nothing).
    vp.camera.updateMatrixWorld();
  };
  await go([{ type: "setDeform", on: true }, stepOf(1)], "the setup");
  const s0 = h.store.get();
  const elements = elementsOf(s0);
  assert.ok(elements.length >= 3, "a mesh of several elements");
  /** A click at the middle of `decl` (where it is drawn now) picks it, and its node is one of the element's. */
  const picks = (decl: string, where: string): void => {
    const p = vp.screenPointOf(decl);
    assert.ok(p, `${where}: ${decl} is drawn`);
    assert.ok(vp.pointAt(p.x, p.y), `${where}: the orbit pivot finds the faces under ${decl}`);
    assert.equal(vp.pickAt(p.x, p.y)?.decl, decl, `${where}: the click on ${decl} picks it`);
    const node = vp.nodeAt(p.x, p.y);
    const nodes = vp.pickOf(decl, null).nodes ?? [];
    assert.ok(node !== null && nodes.includes(node), `${where}: the click on ${decl} picks one of its nodes (${node} of ${nodes.join(", ")})`);
  };
  const [e0, e1, e2] = elements as [string, string, string];
  picks(e0, "deformed");
  picks(e1, "deformed");
  const sources = cpu.sources;
  await go([{ type: "setDeformScale", scale: 3 * s0.deform.scale }], "scale x3");
  picks(e0, "scale x3");
  assert.ok(cpu.sources > sources, "the moved faces drew the ID image again");
  await go([{ type: "setHidden", hidden: true, decls: [e1] }], "an element hidden");
  picks(e0, "an element hidden (the faces rebuilt)");
  picks(e2, "an element hidden (the faces rebuilt)");
  const p1 = vp.screenPointOf(e0)!;
  await go([{ type: "setOpacity", value: 0 }], "surfaces off");
  assert.equal(vp.pickAt(p1.x, p1.y), null, "surfaces off: the faces are not picked");
  await go([{ type: "setOpacity", value: 1 }, { type: "setDeform", on: false }], "surfaces on, undeformed");
  picks(e0, "undeformed");
  picks(e2, "undeformed");
});

// ---------------------------------------------------------------------------
// The slab (no contract fixture carries a shell thickness).

/** A unit square of two shell triangles at z = 0, 0.2 thick, on nodes 1-4: the slab's smallest drawing. */
function shellSquare() {
  const blobs = new BlobStore();
  const tri = new Float32Array([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0]);
  const edge = new Float32Array([0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0]);
  const info = {
    elements: ["mesh/element/1"],
    legend: [{ decl: null, name: "g", color: [0.5, 0.5, 0.5], elements: 1, cue: null, slot: null }],
    lineGroup: blobs.put("lineGroup", new Int32Array(0)),
    triGroup: blobs.put("triGroup", Int32Array.from([0, 0])),
    lineElement: blobs.put("lineElement", new Int32Array(0)),
    triElement: blobs.put("triElement", Int32Array.from([0, 0])),
    edgePositions: blobs.put("edgePositions", edge),
    vertexNodes: {
      line: blobs.put("vnLine", new Float64Array(0)),
      tri: blobs.put("vnTri", Float64Array.from([1, 2, 3, 1, 3, 4])),
      edge: blobs.put("vnEdge", Float64Array.from([1, 2, 2, 3, 3, 4, 4, 1])),
    },
    shellThickness: { tri: blobs.put("thick", Float32Array.from([0.2, 0.2])), count: 2 },
  } as unknown as MeshInfo;
  const drawn = { lineMap: new Int32Array(0), triMap: Int32Array.from([0, 1]), edgeMask: null };
  const at = (dz: number) => ({ line: new Float32Array(0), tri: tri.map((v, i) => (i % 3 === 2 ? v + dz * (tri[i - 2]! + 1) : v)), edge, key: `dz${dz}`, disp: null });
  const s: State = { ...initialState, mesh: info, visibility: { ...initialState.visibility, extrudeFrames: true, colourBy: "group" } };
  return { blobs, s, scene: (dz: number) => ({ drawn, positions: at(dz), shades: null, theme: "dark" }) as unknown as SceneInputs };
}

test("the slab is built with the faces while the frames are extruded, and a deformed shape moves it and its rims in place, uploaded", () => {
  const { blobs, s, scene } = shellSquare();
  const layer = new SurfacesLayer();
  const x0 = scene(0);
  layer.sync(s, blobs, x0);
  const slab = layer.root.children.find((o) => o.name === "shellSlab") as THREE.Mesh | undefined;
  const rims = layer.root.children.find((o) => o.name === "shellSlabEdges") as THREE.LineSegments | undefined;
  assert.ok(slab && rims, "the slab and its rims are drawn");
  const sp = slab.geometry.getAttribute("position") as THREE.BufferAttribute, rp = rims.geometry.getAttribute("position") as THREE.BufferAttribute;
  const before = { s: Float32Array.from(sp.array), r: Float32Array.from(rp.array), sv: sp.version, rv: rp.version };
  // A deformed shape: the same drawn set, other positions (an update: the same buffers written).
  layer.sync(s, blobs, scene(0.5));
  assert.equal(layer.root.children.find((o) => o.name === "shellSlab"), slab, "moved, not rebuilt");
  assert.equal(slab.geometry.getAttribute("position"), sp, "the same buffer");
  assert.notDeepEqual(Float32Array.from(sp.array), before.s, "the slab moved");
  assert.notDeepEqual(Float32Array.from(rp.array), before.r, "its rims moved");
  assert.ok(sp.version > before.sv, "the slab's move is uploaded");
  assert.ok(rp.version > before.rv, "its rims' move is uploaded");
  // The rims show with the edges switch, the slab with the opacity.
  layer.sync({ ...s, visibility: { ...s.visibility, edges: false } }, blobs, scene(0.5));
  assert.equal(rims.visible, false, "the edges off hide the rims");
  layer.sync({ ...s, visibility: { ...s.visibility, opacity: 0 } }, blobs, scene(0.5));
  assert.equal(slab.visible, false, "the surfaces off hide the slab");
  // The frames not extruded: no slab.
  layer.sync({ ...s, visibility: { ...s.visibility, extrudeFrames: false } }, blobs, scene(0.5));
  assert.equal(layer.root.children.some((o) => o.name === "shellSlab"), false, "no slab while the frames are not extruded");
  layer.dispose();
});
