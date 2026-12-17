// The faces follow the deformed shape after a selection is cleared and after a pick image is dropped (2026-12-17).
//
// Both draw from the faces' own position attribute. Disposing them made three delete the faces' GPU buffer: the
// faces kept drawing the deleted one, at the old scale, while every later move went to a new buffer. The oracle is
// three's own bookkeeping (WebGLAttributes, WebGLGeometries) over a GL that records what is created and deleted.
import assert from "node:assert/strict";
import { test } from "node:test";
import * as THREE from "three";
import { WebGLAttributes } from "three/src/renderers/webgl/WebGLAttributes.js";
import { WebGLGeometries } from "three/src/renderers/webgl/WebGLGeometries.js";
import { ClickPicker, type PickSource } from "../src/renderer/picking.ts";
import { highlightObjects } from "../src/renderer/selection.ts";

/** three's GPU bookkeeping, with the faces uploaded; `draw` is what a frame does to a geometry's buffers. */
function gpu() {
  const deleted: object[] = [];
  const gl = { ARRAY_BUFFER: 1, FLOAT: 2, UNSIGNED_INT: 3, createBuffer: () => ({}), bindBuffer() {}, bufferData() {}, bufferSubData() {}, deleteBuffer: (b: object) => void deleted.push(b) };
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
  const faces = new THREE.Mesh(new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(new Float32Array(18), 3)));
  draw(faces);
  const positions = faces.geometry.getAttribute("position") as THREE.BufferAttribute;
  const buffer = attributes.get(positions)!.buffer;
  const kept = (what: string) => {
    assert.ok(!deleted.includes(buffer), `${what}: the faces' buffer is not deleted`);
    assert.equal(attributes.get(positions)?.buffer, buffer, `${what}: a move still reaches the buffer the faces draw from`);
  };
  return { draw, faces, positions, deleted, kept };
}

test("clearing a selection leaves the faces' buffer to the faces", () => {
  const { draw, positions, deleted, kept, faces } = gpu();
  const none = new Float32Array(0);
  const unused = () => assert.fail("no line and no point is selected");
  const [fill] = highlightObjects(positions, Uint32Array.from([0, 1, 2]), none, none, none, unused, unused);
  assert.equal((fill as THREE.Mesh).geometry.getAttribute("position"), positions, "the fill draws from the faces' buffer");
  draw(fill!);
  (fill as THREE.Mesh).geometry.dispose();
  assert.equal(deleted.length, 1, "the fill's own index goes");
  kept("selection cleared");
  // The owner still frees it.
  faces.geometry.dispose();
  assert.equal(deleted.length, 2, "the faces' dispose deletes their buffer");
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
