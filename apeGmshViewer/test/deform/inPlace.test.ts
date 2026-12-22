// ADR 0145 S7a: the in-place writers skip a write whose values are all the same (no version bump, so the scene digest
// asks for no frame), and they find a difference anywhere: `regather` (deform.ts) and `sameFloats` (vertexBuffers.ts)
// probe a sparse sample first and fall back to the full compare, so a change only where the probe does not look is
// still written and its version bumped (review of #3431).

import assert from "node:assert/strict";
import { test } from "node:test";
import * as THREE from "three";
import { writePositions } from "../../src/renderer/deform.ts";
import { sameFloats, writeVertices } from "../../src/renderer/vertexBuffers.ts";

const N = 1000;
/** The probe's stride over `n` values or primitives (vertexBuffers.ts, deform.ts: about 64 probes). */
const probe = (n: number) => Math.max(1, n >> 6);

function faces(tri: Float32Array) {
  const geometry = new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(new Float32Array(tri.length), 3));
  const mesh = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial());
  const map = Int32Array.from({ length: tri.length / 9 }, (_, i) => i);
  const write = (t: Float32Array) => writePositions(mesh, null, { line: new Float32Array(0), tri: t, edge: new Float32Array(0) }, { lineMap: new Int32Array(0), triMap: map });
  write(tri);
  return { attribute: geometry.getAttribute("position") as THREE.BufferAttribute, write };
}

test("writePositions: a change only off the probe is written and bumps the version; the same values (two NaNs, 0 and -0) do not", () => {
  const tri = new Float32Array(N * 9).map((_, i) => i * 0.001);
  const { attribute, write } = faces(tri);
  const step = probe(N);
  // Every primitive the probe reads (0, step, 2 step, ...) stays; one float of one primitive between them moves.
  const off = tri.slice();
  off[(step + 1) * 9 + 4]! += 1;
  let version = attribute.version;
  write(off);
  assert.ok(attribute.version > version, "a change off the probe bumps the version");
  assert.equal(attribute.array[(step + 1) * 9 + 4], off[(step + 1) * 9 + 4], "and is written");
  // A primitive that becomes NaN off the probe is a change too.
  const nan = off.slice();
  nan[(2 * step + 3) * 9] = NaN;
  version = attribute.version;
  write(nan);
  assert.ok(attribute.version > version, "a NaN written off the probe bumps the version");
  // The same floats again: NaN where NaN was, -0 for 0 (the same float to the GPU): no write, no version bump.
  const same = nan.slice();
  same[0] = -0;
  version = attribute.version;
  write(same);
  assert.equal(attribute.version, version, "the same values bump nothing");
});

test("writeVertices and sameFloats: a change only off the probe is written; the same values are not", () => {
  const values = new Float32Array(3000).map((_, i) => i);
  const geometry = new THREE.BufferGeometry();
  writeVertices(geometry, { position: values });
  const attribute = geometry.getAttribute("position") as THREE.BufferAttribute;
  const off = values.slice();
  off[probe(values.length) + 1]! += 1;
  assert.equal(sameFloats(values, off), false, "sameFloats finds the change off the probe");
  let version = attribute.version;
  writeVertices(geometry, { position: off });
  assert.ok(attribute.version > version, "writeVertices bumps the version for it");
  assert.equal(attribute.array[probe(values.length) + 1], off[probe(values.length) + 1], "and writes it");
  version = attribute.version;
  writeVertices(geometry, { position: off.slice() });
  assert.equal(attribute.version, version, "the same values bump nothing");
  const a = new Float32Array([NaN, 0, 1]), b = new Float32Array([NaN, -0, 1]);
  assert.equal(sameFloats(a, b), true, "two NaNs, and 0 and -0, are the same floats");
});
