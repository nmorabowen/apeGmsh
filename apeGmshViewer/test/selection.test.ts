// The selection halo's pure parts (R1 follow-up on #1308), against closed
// forms: the pulse envelope, the bounds `F` frames, and the fit distance.

import assert from "node:assert/strict";
import { test } from "node:test";
import * as THREE from "three";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import { LineSegments2 } from "three/addons/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/addons/lines/LineSegmentsGeometry.js";
import { mountLegend, SURFACE_OPACITY_PRESETS } from "../src/panels/legend.ts";
import { edgesShown, type FullPositions } from "../src/renderer/deform.ts";
import { elementOutlineCorners, fitDistance, HALO_COLOUR, HALO_LAYER, HALO_PX, highlightObjects, hitElement, maskSize, nearestNodeOf, nodeVertexPositions, pulseAt, PULSE_MS, PULSE_SCALE, SelectionHalo, SELECTION_COLOUR, selectedPrims, selectionBounds } from "../src/renderer/selection.ts";
import type { SceneInputs } from "../src/renderer/sceneInputs.ts";
import { EdgesLayer, SurfacesLayer } from "../src/renderer/surfaces.ts";
import { Viewport } from "../src/renderer/viewport.ts";
import { BlobStore } from "../src/state/blobs.ts";
import { initialState, reduce, Store } from "../src/state/store.ts";
import type { Event, MeshInfo, Pick, State } from "../src/state/types.ts";
import { DARK, OFFICE } from "../src/theme/tokens.ts";

test("the selection core is the office accent #E69F00 and the halo is white (#1308 round 3, item 3)", () => {
  // The maintainer's decision names both colours; the token module is the only place they live.
  assert.equal(OFFICE.accent, "#E69F00");
  assert.equal(DARK.selection, OFFICE.accent);
  assert.equal(SELECTION_COLOUR, 0xe69f00, "the core (outline and fill) is the office accent");
  assert.equal(HALO_COLOUR, 0xffffff, "the halo stays white");
  assert.equal(DARK.halo.toUpperCase(), "#FFFFFF");
});

test("every highlight object sits on HALO_LAYER (the mask pass) and on the default layer (the frame), without depth test", () => {
  // One segment, a quad's fill over the faces' own position buffer, and one node.
  const faces = new THREE.BufferAttribute(new Float32Array([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0]), 3);
  const made: number[] = [];
  const line = (pos: Float32Array, width: number) => {
    made.push(width);
    return new THREE.LineSegments(new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(pos, 3)), new THREE.LineBasicMaterial());
  };
  const points = (pos: Float32Array) => new THREE.Points(new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(pos, 3)), new THREE.PointsMaterial());
  const objs = highlightObjects(faces, Uint32Array.from([0, 1, 2, 3, 4, 5]), new Float32Array([0, 0, 0, 1, 0, 0]), new Float32Array([0, 0, 0, 0, 1, 0]), new Float32Array([0, 0, 0]), line, points);
  assert.equal(objs.length, 4, "segments, element outlines, fill, nodes");
  assert.deepEqual(made, [9, 6], "thick segments, thinner outlines");
  for (const o of objs) {
    assert.ok(o.layers.isEnabled(HALO_LAYER), `${o.type} on the halo layer`);
    assert.ok(o.layers.isEnabled(0), `${o.type} still on the default layer`);
    assert.equal(((o as THREE.Mesh).material as THREE.Material).depthTest, false, `${o.type} draws over everything`);
  }
  const fill = objs.find((o) => o instanceof THREE.Mesh) as THREE.Mesh;
  assert.equal(fill.geometry.getAttribute("position"), faces, "the fill shares the faces' buffer, so it moves with the deformed shape");
  assert.deepEqual(highlightObjects(null, new Uint32Array(0), new Float32Array(0), new Float32Array(0), new Float32Array(0), line, points), []);
});

test("ADR 0138 D8: the selected primitives are what is drawn of the selected elements, as indices over the drawn order", () => {
  // Elements 0 and 1; element 1 owns segment 1 and triangles 1 and 2; triangle 2 is hidden (not in triMap).
  const drawn = { lineMap: Int32Array.from([0, 1]), triMap: Int32Array.from([0, 1]) };
  const lineElement = Int32Array.from([0, 1]), triElement = Int32Array.from([0, 1, 1]);
  const prims = selectedPrims(drawn, lineElement, triElement, Uint8Array.from([0, 1]));
  assert.deepEqual([...prims.triIndex], [3, 4, 5], "drawn triangle 1: vertices 3 to 5 of the faces' buffer");
  assert.deepEqual([...prims.segments], [1]);
  assert.equal(selectedPrims(drawn, lineElement, triElement, Uint8Array.from([0, 0])).triIndex.length, 0);
});

test("each selected element's outline is the edges only one of its triangles has, keyed by node tags", () => {
  // Element 0: a quad of two triangles on nodes 1-2-3-4 (diagonal 1-3). Element 1: one triangle, not selected.
  const triNodes = Float64Array.from([1, 2, 3, 1, 3, 4, 3, 2, 5]);
  const map = Int32Array.from([0, 1, 2]), el = Int32Array.from([0, 0, 1]);
  const quad = elementOutlineCorners(map, el, Uint8Array.from([1, 0]), triNodes);
  assert.equal(quad.length / 2, 4, "the quad's four sides, not its diagonal");
  const sides = [...Array(quad.length / 2).keys()].map((i) => [triNodes[quad[2 * i]!]!, triNodes[quad[2 * i + 1]!]!].sort().join("-")).sort();
  assert.deepEqual(sides, ["1-2", "1-4", "2-3", "3-4"], "each side as a pair of drawn corners, by their node tags");
  assert.equal(elementOutlineCorners(map, el, Uint8Array.from([1, 1]), triNodes).length / 2, 7, "each element outlined on its own");
  // 130,000 one-triangle elements, all selected: one small map per element.
  const n = 130000, nodes = new Float64Array(3 * n);
  for (let i = 0; i < 3 * n; i++) nodes[i] = i;
  const t = performance.now();
  const out = elementOutlineCorners(Int32Array.from({ length: n }, (_, i) => i), Int32Array.from({ length: n }, (_, i) => i), new Uint8Array(n).fill(1), nodes);
  assert.equal(out.length, 6 * n);
  assert.ok(performance.now() - t < 1500, `took ${(performance.now() - t).toFixed(0)} ms`);
});

test("ADR 0138 D2: a click picks the hit primitive's vertex nearest the hit, where it is drawn", () => {
  const vertexNodes = { line: Float64Array.from([7, 8]), tri: Float64Array.from([1, 2, 3]) };
  // The triangle drawn displaced by +100 in y (the deformed shape): the nearest drawn corner wins, not the undeformed one.
  const pos = { line: new Float32Array([0, 0, 0, 2, 0, 0]), tri: new Float32Array([0, 100, 0, 1, 100, 0, 0, 101, 0]) };
  assert.equal(nearestNodeOf({ kind: "tri", index: 0 }, [0.9, 100.1, 0], vertexNodes, pos), 2);
  assert.equal(nearestNodeOf({ kind: "line", index: 0 }, [0.4, 0, 0], vertexNodes, pos), 7);
  assert.deepEqual([...nodeVertexPositions([3, 8, 99], vertexNodes, { lineMap: Int32Array.from([0]), triMap: Int32Array.from([0]) }, pos)], [2, 0, 0, 0, 101, 0], "first drawn vertex of each; node 99 is not drawn");
});

test("the mask target is one texel per device pixel, and never under 1 x 1", () => {
  assert.deepEqual(maskSize(1584, 961, 1), { w: 1584, h: 961 });
  assert.deepEqual(maskSize(1584, 961, 2), { w: 3168, h: 1922 });
  assert.deepEqual(maskSize(1001, 601, 1.25), { w: 1251, h: 751 }, "a fractional ratio rounds to whole texels");
  // A hidden or unsized canvas: the GPU refuses a 0-texel target.
  assert.deepEqual(maskSize(0, 0, 2), { w: 1, h: 1 });
  assert.deepEqual(maskSize(300, 0, 1), { w: 300, h: 1 });
});

/** A `SelectionHalo` on a renderer that records: `at` resizes, renders through the real `render`, and reads the mask target and the ring pass's texel step. */
function haloProbe(): { halo: SelectionHalo; at: (width: number, height: number, pixelRatio: number) => { size: [number, number]; texel: [number, number] } } {
  const targets: THREE.WebGLRenderTarget[] = [];
  const drawn: THREE.Scene[] = [];
  const renderer = {
    autoClear: true,
    setRenderTarget: (t: THREE.WebGLRenderTarget | null) => void (t && targets.push(t)),
    setClearColor: () => {},
    clear: () => {},
    render: (scene: THREE.Scene) => void drawn.push(scene),
  };
  const halo = new SelectionHalo(renderer as unknown as THREE.WebGLRenderer);
  const at = (width: number, height: number, pixelRatio: number) => {
    halo.resize(width, height, pixelRatio);
    halo.render(new THREE.Scene(), new THREE.PerspectiveCamera());
    const mask = targets.at(-1)!;
    const quad = drawn.at(-1)!.children[0] as THREE.Mesh<THREE.PlaneGeometry, THREE.ShaderMaterial>;
    const texel = quad.material.uniforms["texel"]!.value as THREE.Vector2;
    assert.equal(quad.material.uniforms["tMask"]!.value, mask.texture, "the ring pass reads the mask just rendered");
    return { size: [mask.width, mask.height] as [number, number], texel: [texel.x, texel.y] as [number, number] };
  };
  return { halo, at };
}

test("SelectionHalo sizes its mask by maskSize: the canvas in device pixels, on the first render and after a resize", () => {
  const { halo, at } = haloProbe();
  assert.equal(halo.allocated, false, "no mask before the first render");
  assert.deepEqual(at(1584, 961, 2), { size: [3168, 1922], texel: [1 / 3168, 1 / 1922] }, "CSS pixels times the device pixel ratio");
  assert.equal(halo.radiusPx, HALO_PX * 2);
  // The same halo on a 1x screen, then unsized: the target follows, and never reaches 0 texels.
  assert.deepEqual(at(800, 600, 1), { size: [800, 600], texel: [1 / 800, 1 / 600] });
  assert.deepEqual(at(0, 0, 2), { size: [1, 1], texel: [1, 1] });
  halo.dispose();
  assert.equal(halo.allocated, false);
});

const close = (a: number, b: number, tol: number, what: string) => assert.ok(Math.abs(a - b) <= tol, `${what}: ${a} vs ${b}`);

test("halo: a fixed width of a few device pixels, and the pulse swells to PULSE_SCALE and settles", () => {
  assert.equal(HALO_PX, 3);
  assert.equal(pulseAt(0), 1, "at the select, the resting width");
  close(pulseAt(PULSE_MS / 2), PULSE_SCALE, 1e-12, "the middle of the pulse");
  close(pulseAt(PULSE_MS - 1e-9), 1, 1e-6, "the end of the pulse");
  assert.equal(pulseAt(PULSE_MS), 1);
  assert.equal(pulseAt(PULSE_MS * 10), 1);
  assert.equal(pulseAt(Infinity), 1, "no pulse running");
  assert.equal(pulseAt(NaN), 1);
  for (let t = 0; t < PULSE_MS; t += 25) assert.ok(pulseAt(t) >= 1 && pulseAt(t) <= PULSE_SCALE, `t=${t}`);
});

test("selection bounds: the box of the selected primitives, half its diagonal as the radius", () => {
  // Two segments and one triangle; only the triangle and the first segment are selected.
  const lp = new Float32Array([0, 0, 0, 1, 0, 0, 100, 100, 100, 101, 101, 101]);
  const tp = new Float32Array([0, 0, 0, 2, 0, 0, 0, 3, 0]);
  const b = selectionBounds(lp, tp, [0], [0], 1e-3)!;
  assert.deepEqual(b.center, [1, 1.5, 0]);
  close(b.radius, Math.hypot(2, 3, 0) / 2, 1e-12, "radius");
  // Only the far segment: a different box.
  assert.deepEqual(selectionBounds(lp, tp, [1], [], 1e-3)!.center, [100.5, 100.5, 100.5]);
  // Nothing drawn for the selection: null. A degenerate selection keeps the floor radius.
  assert.equal(selectionBounds(lp, tp, [], [], 1e-3), null);
  assert.equal(selectionBounds(new Float32Array([5, 5, 5, 5, 5, 5]), tp, [0], [], 0.25)!.radius, 0.25);
});

test("fit distance: the sphere touches the narrower half-angle of the view, with 8 % of margin", () => {
  const fov = 35;
  const half = (fov / 2) * (Math.PI / 180);
  // A wide free area: the vertical half-angle is the narrower one.
  close(fitDistance(10, fov, 1600, 900), (10 / Math.sin(half)) * 1.08, 1e-9, "wide");
  // A tall, narrow free area: the horizontal half-angle limits.
  const halfH = Math.atan(Math.tan(half) * (300 / 900));
  close(fitDistance(10, fov, 300, 900), (10 / Math.sin(halfH)) * 1.08, 1e-9, "narrow");
  // Framing a selection ten times smaller brings the camera ten times closer.
  close(fitDistance(1, fov, 1600, 900) * 10, fitDistance(10, fov, 1600, 900), 1e-9, "linear in the radius");
});

const proto = Viewport.prototype as unknown as {
  selectAt(this: unknown, x: number, y: number, mode?: "replace" | "add" | "remove"): void;
  pointAt(this: unknown, x: number, y: number): THREE.Vector3 | null;
  aim(this: unknown, x: number, y: number): void;
  wireInput(this: unknown): { nav: { dispose(): void } };
};

test("ADR 0138 D6 selectAt: a click replaces (a miss clears), Shift adds (a miss keeps), Ctrl removes, even through a group", () => {
  const decls = Object.assign(Object.create(null), {
    "mesh/element/1": { path: "mesh/element/1", kind: "element", element: { groups: [] } },
    "mesh/element/2": { path: "mesh/element/2", kind: "element", element: { groups: [] } },
  });
  let state: State = { ...initialState, decls };
  const events: Event[] = [];
  let nextPick: Pick | null = null;
  const receiver = {
    pickAt: () => nextPick,
    store: {
      get: () => state,
      dispatch: (e: Event) => {
        events.push(e);
        state = reduce(state, e);
      },
    },
  };
  nextPick = { decl: "mesh/element/1", at: [0, 0, 0], nodes: [1, 2] };
  proto.selectAt.call(receiver, 10, 10, "replace");
  assert.deepEqual(state.selection.decls, ["mesh/element/1"]);
  nextPick = { decl: "mesh/element/2", at: [1, 0, 0], nodes: [2, 3] };
  proto.selectAt.call(receiver, 20, 20, "add");
  proto.selectAt.call(receiver, 20, 20, "add");
  assert.deepEqual(state.selection.decls, ["mesh/element/1", "mesh/element/2"], "Shift adds, and a second Shift+click keeps it");
  nextPick = null;
  const countBeforeMiss = events.length;
  proto.selectAt.call(receiver, 50, 50, "add");
  proto.selectAt.call(receiver, 50, 50, "remove");
  assert.equal(events.length, countBeforeMiss, "a modified click on a miss dispatches nothing");
  nextPick = { decl: "mesh/element/1", at: [0, 0, 0], nodes: [1, 2] };
  proto.selectAt.call(receiver, 10, 10, "remove");
  assert.deepEqual(state.selection.decls, ["mesh/element/2"], "Ctrl removes");
  nextPick = null;
  proto.selectAt.call(receiver, 50, 50, "replace");
  assert.deepEqual(state.selection.decls, []);
});

test("surfaces & edges layers & hitElement: opacity 1 / 0.35 / 0 controls faces.visible and edges.visible, and opacity 0 lets clicks pick 1-D beams behind slabs", () => {
  const blobs = new BlobStore();
  // A 2x2 slab face at z = 1 in front of a 1-D beam along y = 1 at z = 0, viewed from z = 10 looking down -Z.
  const slabPos = new Float32Array([0, 0, 1, 2, 0, 1, 2, 2, 1, 0, 0, 1, 2, 2, 1, 0, 2, 1]);
  const edgePos = new Float32Array([0, 0, 1, 2, 0, 1, 2, 0, 1, 2, 2, 1]);
  const full = { line: new Float32Array([0, 1, 0, 2, 1, 0]), tri: slabPos, edge: edgePos, key: "base", disp: null } satisfies FullPositions;
  assert.equal(edgesShown(true, full, 1), true);
  assert.equal(edgesShown(true, full, 0.35), true);
  assert.equal(edgesShown(true, full, 0), false, "edges are hidden when surface opacity is 0");
  assert.equal(edgesShown(false, full, 1), false);

  const meshOf = (counts: Record<string, number>) =>
    ({
      counts,
      linePositions: { id: "lp", dtype: "f32", shape: [1, 6] },
      triPositions: { id: "tp", dtype: "f32", shape: [2, 9] },
      legend: [{ decl: null, name: "g", color: [0.5, 0.5, 0.5], elements: 2, cue: null, slot: null }],
      lineGroup: blobs.put("lineGroup", Int32Array.from([0])),
      triGroup: blobs.put("triGroup", Int32Array.from([0, 0])),
      edgePositions: blobs.put("edgePositions", edgePos),
    }) as unknown as MeshInfo;
  const mesh = meshOf({ nodes: 6, cells: 2, lineCells: 1, surfaceCells: 1, solidCells: 0, opsOnly: 0 });
  const drawn = { lineMap: Int32Array.from([0]), triMap: Int32Array.from([0, 1]), edgeMask: null };
  const x = { drawn, positions: full, shades: null, theme: "dark" } as unknown as SceneInputs;
  // ADR 0145 S8c: the faces and their edges are the surfaces and edges layers', synced from the state and SceneInputs.
  const surfaces = new SurfacesLayer(), edgesLayer = new EdgesLayer();
  const show = (s: State) => {
    surfaces.sync(s, blobs, x);
    edgesLayer.sync(s, blobs, x);
    for (const r of [surfaces.root, edgesLayer.root]) r.updateMatrixWorld(true);
    return { faces: surfaces.faces!, edges: edgesLayer.root.children[0]! };
  };
  const lg = new LineSegmentsGeometry();
  lg.setPositions(new Float32Array([0, 1, 0, 2, 1, 0]));
  const lm = new LineMaterial({ linewidth: 3, worldUnits: false });
  lm.resolution.set(800, 800);
  const lines = new LineSegments2(lg, lm);
  const camera = new THREE.OrthographicCamera(-4, 4, 4, -4, 0.1, 100);
  camera.position.set(1, 1, 10);
  camera.lookAt(1, 1, 0);
  camera.updateMatrixWorld();
  lines.updateMatrixWorld();
  const receiver = {
    surfaces,
    lines: { lines },
    extrudedFrames: { faces: null },
    drawn,
    camera,
    raycaster: new THREE.Raycaster(),
    renderer: { domElement: { getBoundingClientRect: () => ({ left: 0, top: 0, width: 800, height: 800 }) } },
    aim: proto.aim,
    requestRender: () => {},
  };

  let s: State = { ...initialState, mesh };
  // Preset "solid" (opacity 1, edges on):
  let { faces, edges } = show(s);
  assert.equal(faces.visible, true);
  assert.equal(edges.visible, true);
  assert.equal((faces.material as THREE.MeshStandardMaterial).opacity, 1);
  assert.equal((faces.material as THREE.MeshStandardMaterial).transparent, false);
  assert.equal((faces.material as THREE.MeshStandardMaterial).depthWrite, true);

  // Preset "ghost" (opacity 0.35):
  s = reduce(s, { type: "setOpacity", value: 0.35 });
  ({ faces, edges } = show(s));
  assert.equal(faces.visible, true);
  assert.equal(edges.visible, true);
  close((faces.material as THREE.MeshStandardMaterial).opacity, 0.35, 1e-6, "ghost opacity");
  assert.equal((faces.material as THREE.MeshStandardMaterial).transparent, true);
  assert.equal((faces.material as THREE.MeshStandardMaterial).depthWrite, false);

  // Click on the slab at (0.5, 0.2, 1), away from the beam at y = 1:
  // When opacity > 0, the slab is hit; when opacity === 0 ("off"), faces.visible is false so the slab is neither hit nor picked.
  const slabScreen = new THREE.Vector3(0.5, 0.2, 1).project(camera);
  const sx = ((slabScreen.x + 1) / 2) * 800, sy = ((1 - slabScreen.y) / 2) * 800;
  proto.aim.call(receiver, sx, sy);
  assert.equal(
    hitElement(receiver.raycaster, lines, faces, receiver.drawn, ["mesh/element/beam", "mesh/element/slab"], Int32Array.from([0]), Int32Array.from([1, 1]), 2)?.element,
    1,
    "at opacity 0.35, clicking the slab picks the slab",
  );
  assert.ok(proto.pointAt.call(receiver, sx, sy) !== null, "pointAt hits the visible slab");

  // Preset "off" (opacity 0): faces.visible and edges.visible both become false!
  s = reduce(s, { type: "setOpacity", value: 0 });
  ({ faces, edges } = show(s));
  assert.equal(faces.visible, false, "faces.visible is false at opacity 0");
  assert.equal(edges.visible, false, "edges.visible is false at opacity 0");
  proto.aim.call(receiver, sx, sy);
  assert.equal(
    hitElement(receiver.raycaster, lines, faces, receiver.drawn, ["mesh/element/beam", "mesh/element/slab"], Int32Array.from([0]), Int32Array.from([1, 1]), 2),
    null,
    "at opacity 0, the hidden slab does not intercept the raycaster",
  );
  assert.equal(proto.pointAt.call(receiver, sx, sy), null, "pointAt ignores hidden faces");

  // Clicking on the 1-D beam at (1, 1, 0) with faces off picks the beam directly:
  receiver.raycaster.params.Line2 = { threshold: 7 };
  const beamScreen = new THREE.Vector3(1, 1, 0).project(camera);
  const bx = ((beamScreen.x + 1) / 2) * 800, by = ((1 - beamScreen.y) / 2) * 800;
  proto.aim.call(receiver, bx, by);
  assert.equal(
    hitElement(receiver.raycaster, lines, faces, receiver.drawn, ["mesh/element/beam", "mesh/element/slab"], Int32Array.from([0]), Int32Array.from([1, 1]), 2)?.element,
    0,
    "at opacity 0, clicking the 1-D beam picks the beam",
  );

  // Mixed solid + 1-D model (solidCells > 0 && lineCells > 0): preset "solid" (opacity = 1) must be truly opaque (opacity 1, not clamped to 0.35),
  // while "ghost" (0.35) is translucent and "off" (0) hides surfaces.
  let sMixed: State = { ...initialState, mesh: meshOf({ lineCells: 1, faceCells: 0, solidCells: 1, opsOnly: 0, points: 0 }) };
  ({ faces, edges } = show(sMixed));
  assert.equal(faces.visible, true);
  assert.equal((faces.material as THREE.MeshStandardMaterial).opacity, 1, "solid preset on solid+line mesh is truly opaque (1)");
  assert.equal((faces.material as THREE.MeshStandardMaterial).transparent, false);
  assert.equal((faces.material as THREE.MeshStandardMaterial).depthWrite, true);

  sMixed = reduce(sMixed, { type: "setOpacity", value: 0.35 });
  ({ faces, edges } = show(sMixed));
  close((faces.material as THREE.MeshStandardMaterial).opacity, 0.35, 1e-6, "ghost preset on solid+line mesh is 0.35");
  assert.equal((faces.material as THREE.MeshStandardMaterial).transparent, true);
  assert.equal((faces.material as THREE.MeshStandardMaterial).depthWrite, false);

  sMixed = reduce(sMixed, { type: "setOpacity", value: 0 });
  ({ faces, edges } = show(sMixed));
  assert.equal(faces.visible, false, "off preset on solid+line mesh hides faces");
  assert.equal(edges.visible, false, "off preset on solid+line mesh hides edges");
  surfaces.dispose();
  edgesLayer.dispose();
});

class FakeLegendEl {
  children: FakeLegendEl[] = [];
  className = "";
  id = "";
  title = "";
  hidden = false;
  disabled = false;
  value = "";
  type = "";
  step = "";
  min = "";
  label = "";
  selected = false;
  style: Record<string, string> = {};
  private text = "";
  private listeners = new Map<string, (() => void)[]>();
  readonly tagName: string;
  constructor(tagName: string) {
    this.tagName = tagName;
  }
  get textContent(): string {
    return this.text + this.children.map((c) => c.textContent).join("");
  }
  set textContent(t: string) {
    this.text = t;
    this.children = [];
  }
  append(...xs: (FakeLegendEl | string)[]): void {
    for (const x of xs) {
      if (typeof x === "string") {
        const n = new FakeLegendEl("#text");
        n.text = x;
        this.children.push(n);
      } else this.children.push(x);
    }
  }
  replaceChildren(...xs: FakeLegendEl[]): void {
    this.children = [];
    this.append(...xs);
  }
  addEventListener(t: string, fn: () => void): void {
    (this.listeners.get(t) ?? this.listeners.set(t, []).get(t)!).push(fn);
  }
  removeEventListener(t: string, fn: () => void): void {
    const l = this.listeners.get(t) ?? [];
    this.listeners.set(t, l.filter((f) => f !== fn));
  }
  click(): void {
    for (const f of this.listeners.get("click") ?? []) f();
  }
  has(cls: string): boolean {
    return this.className.split(" ").includes(cls);
  }
  all(pred: (e: FakeLegendEl) => boolean): FakeLegendEl[] {
    const out: FakeLegendEl[] = [];
    for (const c of this.children) {
      if (pred(c)) out.push(c);
      out.push(...c.all(pred));
    }
    return out;
  }
}

test("mountLegend: exposes .legend-mesh only when 2-D/3-D cells exist, and disables/unhighlights edges when surface opacity is 0", () => {
  assert.deepEqual(SURFACE_OPACITY_PRESETS.map((p) => [p.label, p.opacity]), [
    ["solid", 1],
    ["ghost", 0.35],
    ["off", 0],
  ]);
  const legendRoot = new FakeLegendEl("DIV");
  legendRoot.id = "legend";
  // The mesh row lives on the Display card, which the legend panel fills.
  const displayRoot = new FakeLegendEl("DIV");
  const others: Record<string, FakeLegendEl> = { legend: legendRoot, display: displayRoot, deform: new FakeLegendEl("DIV"), "viewport-scale": new FakeLegendEl("DIV"), contour: new FakeLegendEl("DIV") };
  const prevDoc = (globalThis as { document?: unknown }).document;
  (globalThis as { document?: unknown }).document = {
    getElementById: (id: string) => others[id] ?? null,
    createElement: (t: string) => new FakeLegendEl(t.toUpperCase()),
  };
  // 1-D-only mesh (faceCells = 0, solidCells = 0): .legend-mesh is omitted.
  const store1d = new Store();
  (store1d as unknown as { state: State }).state = {
    ...store1d.get(),
    mesh: { legend: [], counts: { lineCells: 2, faceCells: 0, solidCells: 0, opsOnly: 0, points: 0 } } as unknown as MeshInfo,
  };
  const unmount1d = mountLegend(store1d);
  assert.equal(displayRoot.all((e) => e.has("legend-mesh")).length, 0, "1-D-only model has no .legend-mesh row");
  unmount1d();

  // Mesh with 2-D/3-D cells: .legend-mesh appears.
  const store = new Store();
  (store as unknown as { state: State }).state = {
    ...store.get(),
    mesh: { legend: [], counts: { lineCells: 1, faceCells: 2, solidCells: 0, opsOnly: 0, points: 0 } } as unknown as MeshInfo,
  };
  const unmount = mountLegend(store);
  try {
    const btn = (cls: string) => displayRoot.all((e) => e.has(cls))[0]!;
    assert.equal(displayRoot.all((e) => e.has("legend-mesh")).length, 1);
    assert.ok(btn("mesh-edges").has("on"), "edges starts on");
    assert.equal(btn("mesh-edges").disabled, false);
    assert.ok(btn("mesh-opacity-solid").has("on"), "solid (1) starts on");
    assert.ok(!btn("mesh-opacity-ghost").has("on"));
    assert.ok(!btn("mesh-opacity-off").has("on"));

    btn("mesh-edges").click();
    assert.equal(store.get().visibility.edges, false);
    assert.ok(!btn("mesh-edges").has("on"), "edges button updates on setEdges");
    btn("mesh-edges").click();
    assert.equal(store.get().visibility.edges, true);
    assert.ok(btn("mesh-edges").has("on"));

    btn("mesh-opacity-ghost").click();
    assert.equal(store.get().visibility.opacity, 0.35);
    assert.ok(btn("mesh-opacity-ghost").has("on"));
    assert.ok(!btn("mesh-opacity-solid").has("on"));
    assert.ok(btn("mesh-edges").has("on"), "edges stays on in ghost mode");
    assert.equal(btn("mesh-edges").disabled, false);

    btn("mesh-opacity-off").click();
    assert.equal(store.get().visibility.opacity, 0);
    assert.ok(btn("mesh-opacity-off").has("on"));
    assert.ok(!btn("mesh-opacity-ghost").has("on"));
    assert.ok(!btn("mesh-edges").has("on"), "edges is not shown as .on while surfaces are off");
    assert.equal(btn("mesh-edges").disabled, true, "edges button is disabled while surfaces are off");

    btn("mesh-opacity-solid").click();
    assert.equal(store.get().visibility.opacity, 1);
    assert.ok(btn("mesh-opacity-solid").has("on"));
    assert.ok(btn("mesh-edges").has("on"), "edges is shown as .on again when surfaces return");
    assert.equal(btn("mesh-edges").disabled, false);

    // Keyboard shortcut E (Viewport.wireInput toggleEdges) toggles edges while surfaces are on,
    // and is a no-op while surfaces are off (opacity === 0) or on a 1-D-only mesh.
    const prevWin = (globalThis as { window?: unknown }).window;
    const winTarget = new EventTarget();
    (globalThis as { window?: unknown }).window = winTarget;
    const canvas = Object.assign(new EventTarget(), {
      clientHeight: 600,
      style: { cursor: "" },
      setPointerCapture: () => {},
      hasPointerCapture: () => false,
      releasePointerCapture: () => {},
    });
    const navReceiver = {
      renderer: { domElement: canvas },
      // The viewport's host (renderer/viewportHost.ts): the navigator's key target.
      page: { keys: winTarget },
      camera: new THREE.PerspectiveCamera(),
      gizmos: { root: { visible: false } },
      store,
      geometryInfo: null,
      aim: () => {},
      pointAt: () => null,
      selectAt: () => {},
      settleCaps: () => {},
      requestRender: () => {},
    };
    const { nav } = proto.wireInput.call(navReceiver);
    try {
      const pressE = () =>
        winTarget.dispatchEvent(Object.assign(new globalThis.Event("keydown"), { key: "e", ctrlKey: false, altKey: false, metaKey: false, repeat: false }));
      pressE();
      assert.equal(store.get().visibility.edges, false, "E toggles edges when surfaces are on");
      pressE();
      assert.equal(store.get().visibility.edges, true);
      btn("mesh-opacity-off").click();
      assert.equal(store.get().visibility.opacity, 0);
      pressE();
      assert.equal(store.get().visibility.edges, true, "E is a no-op while surface opacity is 0 (off)");
    } finally {
      nav.dispose();
      (globalThis as { window?: unknown }).window = prevWin;
    }
  } finally {
    unmount();
    (globalThis as { document?: unknown }).document = prevDoc;
  }
});

