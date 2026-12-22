// ADR 0145 S7a: a layer's update in place. A scrub, a playback or a deform-scale drag moves a drawing's vertices, rarely
// how many there are; writing them into the buffers the GPU already holds keeps a cursor update from allocating
// (O7, test/contract/incremental.test.ts). A buffer is reused only at its exact size, so an attribute always holds the
// vertices drawn and nothing else.

import * as THREE from "three";

/** Release the GPU objects under `root` and empty it. */
export function clearGroup(root: THREE.Group): void {
  root.traverse((o) => {
    const m = o as THREE.Mesh;
    m.geometry?.dispose();
    const mat = m.material as THREE.Material | THREE.Material[] | undefined;
    if (Array.isArray(mat)) mat.forEach((x) => x.dispose());
    else mat?.dispose();
  });
  root.clear();
}

/**
 * `head` holds `values` at its start, float for float (two NaNs are the same float). A sparse probe first: values that
 * changed differ nearly everywhere, so it finds one at once; only when every probe matches does the full compare decide.
 */
export function sameFloats(head: Float32Array, values: Float32Array): boolean {
  const n = values.length;
  const same = (i: number): boolean => {
    const a = head[i]!, b = values[i]!;
    return a === b || (a !== a && b !== b);
  };
  const probe = Math.max(1, n >> 6);
  for (let i = 0; i < n; i += probe) if (!same(i)) return false;
  for (let i = 0; i < n; i++) if (!same(i)) return false;
  return true;
}

/**
 * Draw `values` (each a vertex attribute of 3 components, all of one vertex count) with `geometry`: written into its
 * attributes when each has that size, else into new ones (the geometry's old GPU buffers freed); an attribute whose values
 * are unchanged is left as it is. When anything was written its bounds are cleared, so the next pick or cull measures
 * the vertices drawn now.
 */
export function writeVertices(geometry: THREE.BufferGeometry, values: Readonly<Record<string, Float32Array>>): void {
  const entries = Object.entries(values);
  const count = entries.length ? entries[0]![1].length / 3 : 0;
  for (const [name, v] of entries) {
    if (v.length !== count * 3) throw new Error(`writeVertices: ${name} holds ${v.length / 3} vertices, not ${count}`);
  }
  const fits = entries.every(([name, v]) => {
    const a = geometry.getAttribute(name) as THREE.BufferAttribute | undefined;
    return a !== undefined && a.itemSize === 3 && a.array.length === v.length;
  });
  if (!fits) {
    // Frees the GPU buffers of the attributes it replaces; the geometry uploads its new ones on its next draw.
    geometry.dispose();
    for (const [name, v] of entries) geometry.setAttribute(name, new THREE.BufferAttribute(new Float32Array(v.length), 3));
  }
  let written = false;
  for (const [name, v] of entries) {
    const a = geometry.getAttribute(name) as THREE.BufferAttribute;
    const array = a.array as Float32Array;
    // An attribute whose values are the same is not uploaded again, and its version stays (ADR 0145 D4: no frame).
    if (fits && sameFloats(array, v)) continue;
    array.set(v);
    a.needsUpdate = true;
    written = true;
  }
  if (!written) return;
  geometry.boundingSphere = null;
  geometry.boundingBox = null;
}

/**
 * `geometry`'s bounding sphere from its `positions` (3 per vertex): what `computeBoundingSphere` measures, without a
 * method call per vertex (a million Gauss points, moved every step). Its rule, so its floats: the box's centre, and the
 * farthest vertex from it.
 */
export function boundPoints(geometry: THREE.BufferGeometry, positions: Float32Array): void {
  let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
  for (let i = 0; i < positions.length; i += 3) {
    const x = positions[i]!, y = positions[i + 1]!, z = positions[i + 2]!;
    x0 = Math.min(x0, x);
    y0 = Math.min(y0, y);
    z0 = Math.min(z0, z);
    x1 = Math.max(x1, x);
    y1 = Math.max(y1, y);
    z1 = Math.max(z1, z);
  }
  const sphere = (geometry.boundingSphere ??= new THREE.Sphere());
  const { x, y, z } = sphere.center.set((x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5);
  let far = 0;
  for (let i = 0; i < positions.length; i += 3) {
    const dx = x - positions[i]!, dy = y - positions[i + 1]!, dz = z - positions[i + 2]!;
    far = Math.max(far, dx * dx + dy * dy + dz * dz);
  }
  sphere.radius = Math.sqrt(far);
}

/**
 * A face material's opacity. Only a change of `transparent` recompiles it (three's OPAQUE define), so only then is it
 * marked for update: a material version bumped on every pass would be a frame on every pass (ADR 0145 D4).
 */
export function setOpacity(m: THREE.MeshStandardMaterial, opacity: number): void {
  if (m.transparent !== opacity < 1) m.needsUpdate = true;
  m.transparent = opacity < 1;
  m.opacity = opacity;
  m.depthWrite = opacity >= 1;
}
