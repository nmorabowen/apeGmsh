// Who frees which position buffer on the GPU when a drawing over the faces goes away.
//
// The pick image draws from the faces' own position attribute. Disposing it made three delete the faces' GPU buffer: the
// faces kept drawing the deleted one, at the old scale, while every later move went to a new buffer (2026-12-17). The
// selection's fill has positions of its own (highlight.ts, #3440), so clearing it must free them: borrowed, they would
// stay on the GPU after every selection. The oracle is three's own bookkeeping (WebGLAttributes, WebGLGeometries) over a
// GL that records what is created and deleted.
import assert from "node:assert/strict";
import { after, test } from "node:test";
import * as THREE from "three";
import { WebGLAttributes } from "three/src/renderers/webgl/WebGLAttributes.js";
import { WebGLGeometries } from "three/src/renderers/webgl/WebGLGeometries.js";
import { HighlightLayer } from "../src/renderer/highlight.ts";
import { ClickPicker, type PickSource } from "../src/renderer/picking.ts";
import { elementsOf, viewportOn } from "./contract/meshDrawings.ts";

const closers: (() => void)[] = [];
after(() => closers.forEach((close) => close()));

/** three's GPU bookkeeping, with `faces` uploaded; `draw` is what a frame does to a geometry's buffers, `live` the buffers not deleted. */
function gpu(faces = new THREE.Mesh(new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(new Float32Array(18), 3)))) {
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
  draw(faces);
  const positions = faces.geometry.getAttribute("position") as THREE.BufferAttribute;
  const buffer = attributes.get(positions)!.buffer;
  const kept = (what: string) => {
    assert.ok(!deleted.includes(buffer), `${what}: the faces' buffer is not deleted`);
    assert.equal(attributes.get(positions)?.buffer, buffer, `${what}: a move still reaches the buffer the faces draw from`);
  };
  return { draw, positions, deleted, kept, bufferOf: (a: unknown) => attributes.get(a)?.buffer, live: () => created - deleted.length };
}

test("clearing a selection frees the highlight's fill and leaves the faces' buffer to the faces", async () => {
  const { h, v, go } = await viewportOn(closers, "contour_staged.h5", "contour_staged.results.h5");
  const { surfaces, highlight } = v.viewport.layers.layers;
  assert.ok(highlight instanceof HighlightLayer, "the viewport's own highlight layer");
  const { draw, positions, deleted, kept, bufferOf, live } = gpu(surfaces.faces!);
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
  const { draw, positions, kept } = gpu();
  let drawn = 0;
  const renderer = {
    getPixelRatio: () => 1,
    getDrawingBufferSize: (v: THREE.Vector2) => v.set(8, 8),
    getClearColor: (c: THREE.Color) => c,
    getClearAlpha: () => 1,
    getRenderTarget: () => null,
    setRenderTarget() {},
    setClearColor() {},
    clear() {},
    render: (scene: THREE.Scene) => scene.traverse((o) => {
      if ((o as THREE.Mesh).geometry?.getAttribute("position") === positions) drawn++;
      draw(o);
    }),
    readRenderTargetPixels() {},
  } as unknown as THREE.WebGLRenderer;
  const part = { positions, element: Int32Array.from([0, 1]) };
  const source = (): PickSource => ({ elements: 2, faces: part, frameFaces: null, lines: null, nodes: null, planes: [] });
  const picker = new ClickPicker(renderer);
  const camera = new THREE.PerspectiveCamera();
  picker.elementAt(camera, [1], source, 4, 4, 8);
  picker.elementAt(camera, [2], source, 4, 4, 8);
  assert.equal(drawn, 2, "each image draws from the faces' buffer");
  kept("what is drawn changed, so the first image was dropped");
  picker.dispose();
  kept("picker disposed");
});
