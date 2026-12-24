// Who frees which position buffer on the GPU when a drawing over the faces goes away.
//
// The pick image drew from the faces' own position attribute. Disposing it made three delete the faces' GPU buffer: the
// faces kept drawing the deleted one, at the old scale, while every later move went to a new buffer (2026-12-17). The
// pick image and the selection's fill (highlight.ts, #3440) have attributes of their own, so dropping them must free their
// buffers, also where three never drew the faces themselves (the geometry phase). The oracle is three's own bookkeeping
// (WebGLAttributes, WebGLGeometries) over a GL that records what is created and deleted.
import assert from "node:assert/strict";
import { after, test } from "node:test";
import * as THREE from "three";
import { WebGLAttributes } from "three/src/renderers/webgl/WebGLAttributes.js";
import { WebGLGeometries } from "three/src/renderers/webgl/WebGLGeometries.js";
import { HighlightLayer } from "../src/renderer/highlight.ts";
import { ClickPicker, type PickSource } from "../src/renderer/picking.ts";
import { openGeometry } from "../src/main/loader/zones.ts";
import { opened } from "./contour/harness.ts";
import { settle, viewportOver } from "./contract/headless.ts";
import { elementsOf, viewportOn } from "./contract/meshDrawings.ts";
import { fixture } from "./contract/o1.ts";

const closers: (() => void)[] = [];
after(() => closers.forEach((close) => close()));

/** three's GPU bookkeeping: `draw` is what a frame does to a geometry's buffers, `live` counts the buffers not deleted. */
function gpu() {
  const deleted: object[] = [];
  let created = 0;
  const gl = { ARRAY_BUFFER: 1, FLOAT: 2, UNSIGNED_INT: 3, createBuffer: () => ({ id: created++ }), bindBuffer() {}, bufferData() {}, bufferSubData() {}, deleteBuffer: (b: object) => void deleted.push(b) };
  const attributes = new (WebGLAttributes as unknown as new (gl: unknown) => { get(a: unknown): { buffer: object } | undefined; update(a: unknown, t: number): void })(gl);
  const geometries = new (WebGLGeometries as unknown as new (...a: unknown[]) => { get(o: unknown, g: THREE.BufferGeometry): void; update(g: THREE.BufferGeometry): void })(
    gl,
    attributes,
    { memory: { geometries: 0 } },
    { releaseStatesOfGeometry() {} },
  );
  const draw = (o: THREE.Object3D) => {
    const g = (o as THREE.Mesh).geometry;
    if (!g) return;
    geometries.get(o, g);
    geometries.update(g);
    if (g.index) attributes.update(g.index, 1);
  };
  return { draw, deleted, bufferOf: (a: unknown) => attributes.get(a)?.buffer, live: () => created - deleted.length };
}

/** `gpu` with `faces` drawn: `kept` asserts that their buffer is still theirs. */
function gpuWith(faces: THREE.Mesh) {
  const g = gpu();
  g.draw(faces);
  const positions = faces.geometry.getAttribute("position") as THREE.BufferAttribute;
  const buffer = g.bufferOf(positions)!;
  const kept = (what: string) => {
    assert.ok(!g.deleted.includes(buffer), `${what}: the faces' buffer is not deleted`);
    assert.equal(g.bufferOf(positions), buffer, `${what}: a move still reaches the buffer the faces draw from`);
  };
  return { ...g, positions, kept };
}

/** A click picker whose renderer does to the GPU what `draw` does, and shows `drawn` each object of each image. */
const pickerOver = (draw: (o: THREE.Object3D) => void, drawn: (o: THREE.Object3D) => void) =>
  new ClickPicker({
    getPixelRatio: () => 1,
    getDrawingBufferSize: (v: THREE.Vector2) => v.set(8, 8),
    getClearColor: (c: THREE.Color) => c,
    getClearAlpha: () => 1,
    getRenderTarget: () => null,
    setRenderTarget() {},
    setClearColor() {},
    clear() {},
    render: (scene: THREE.Scene) => scene.traverse((o) => {
      drawn(o);
      draw(o);
    }),
    readRenderTargetPixels() {},
  } as unknown as THREE.WebGLRenderer);

/** The position array an object draws from. */
const arrayOf = (o: THREE.Object3D) => (o as THREE.Mesh).geometry?.getAttribute("position")?.array;

test("clearing a selection frees the highlight's fill and leaves the faces' buffer to the faces", async () => {
  const { h, v, go } = await viewportOn(closers, "contour_staged.h5", "contour_staged.results.h5");
  const { surfaces, highlight } = v.viewport.layers.layers;
  assert.ok(highlight instanceof HighlightLayer, "the viewport's own highlight layer");
  const { draw, positions, deleted, kept, bufferOf, live } = gpuWith(surfaces.faces!);
  const before = live();
  const decls = elementsOf(h.store.get()).slice(0, 2);
  for (let cycle = 1; cycle <= 20; cycle++) {
    await go([{ type: "selectDecls", decls }]);
    highlight.root.traverse(draw);
    const fill = highlight.root.children.find((o) => o instanceof THREE.Mesh && !("isLineSegments2" in o)) as THREE.Mesh;
    const own = fill.geometry.getAttribute("position");
    assert.notEqual(own, positions, "the fill has positions of its own");
    const buffer = bufferOf(own);
    assert.ok(buffer && !deleted.includes(buffer), "the fill is on the GPU");
    await go([{ type: "clearSelection", kind: "element" }]);
    assert.equal(highlight.root.children.length, 0, "nothing is highlighted");
    assert.ok(deleted.includes(buffer), `selection ${cycle} cleared: the fill's positions are freed`);
    assert.equal(live(), before, `selection ${cycle} cleared: no buffer is left behind`);
    kept(`selection ${cycle} cleared`);
  }
});

test("dropping a pick image leaves the faces' buffer to the faces", () => {
  const { draw, positions, kept, live } = gpuWith(new THREE.Mesh(new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(new Float32Array(18), 3))));
  let drawn = 0;
  const part = { positions, element: Int32Array.from([0, 1]) };
  const source = (): PickSource => ({ elements: 2, faces: part, frameFaces: null, lines: null, nodes: null, planes: [] });
  const picker = pickerOver(draw, (o) => void (arrayOf(o) === positions.array && drawn++));
  const camera = new THREE.PerspectiveCamera();
  picker.elementAt(camera, [1], source, 4, 4, 8);
  picker.elementAt(camera, [2], source, 4, 4, 8);
  assert.equal(drawn, 2, "each image draws the faces' positions");
  kept("what is drawn changed, so the first image was dropped");
  picker.dispose();
  kept("picker disposed");
  assert.equal(live(), 1, "only the faces' buffer is left");
});

test("a pick image over faces the screen never draws (the geometry phase) leaves no buffer behind", async () => {
  // No fixture pairs a model with a geometry file, so the geometry read here takes the model's session.
  let session: string | null = null;
  const h = await opened(fixture("elem_solid.h5"), fixture("elem_solid.results.h5"), {
    bridge: {
      openGeometry: async (path) => {
        const res = await openGeometry(path);
        return res.ok && res.geometry ? { ...res, geometry: { ...res.geometry, sessionId: session } } : res;
      },
    },
  });
  const v = viewportOver(h);
  closers.push(() => {
    v.dispose();
    h.effects.dispose();
    h.host.close();
  });
  session = h.store.get().artifacts.model!.sessionId;
  assert.ok(session && (await h.effects.openGeometry(fixture("zones.geometry.h5"))), "the geometry is read");
  const { draw, live } = gpu();
  const onScreen = new Set<unknown>();
  v.renderer.onRender = (scene) => scene.traverseVisible((o) => {
    onScreen.add(arrayOf(o));
    draw(o);
  });
  h.store.dispatch({ type: "setPhase", at: { kind: "geometry" } });
  await settle(h, v.viewport, "the geometry phase", () => v.frames.flush());
  let picked = 0;
  const facesArray = () => arrayOf(v.viewport.layers.layers.surfaces.faces!);
  const picker = pickerOver(draw, (o) => void (arrayOf(o) === facesArray() && picked++));
  (v.viewport as unknown as { picker: { clickPicker: ClickPicker } }).picker.clickPicker = picker;
  const element = elementsOf(h.store.get())[0]!;
  const before = live();
  for (let i = 1; i <= 20; i++) {
    v.viewport.pickAt(400, 300);
    assert.equal(picked, i, "the pick image draws the faces");
    assert.ok(!onScreen.has(facesArray()), "the screen does not");
    h.store.dispatch({ type: "setHidden", hidden: i % 2 === 1, decls: [element] });
    v.frames.flush();
  }
  picker.dispose();
  assert.equal(live(), before, "20 picks, the faces rebuilt after each: no buffer is left behind");
});
