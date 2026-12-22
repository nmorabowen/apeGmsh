// ADR 0145 D4, O2: what tells a missed frame on a headless viewport (headless.ts). `changed()` asks whether the drawn
// scene (its snapshot, and the section planes, which the snapshot leaves out) differs from the last one rendered: with no
// frame on its way, that is a silent change. Each render asks too whether a drawn buffer's values changed since the last
// one while its version did not (three uploads a buffer only then): `stale` names those. Shared by missedFrame.test.ts
// and the replay of a saved bug (test/replay/replay.ts).

import type * as THREE from "three";
import { drawnBy, sceneOf, type viewportOver } from "./headless.ts";
import { digest } from "./sceneSnapshot.ts";

/** A hash of a buffer's bytes (FNV-1a over its 32-bit words). */
function bytes(a: ArrayLike<number> & { buffer: ArrayBufferLike; byteOffset: number; byteLength: number }): number {
  const u = new Uint32Array(a.buffer, a.byteOffset, a.byteLength >> 2);
  let h = 0x811c9dc5;
  for (let i = 0; i < u.length; i++) h = Math.imul(h ^ u[i]!, 0x01000193) >>> 0;
  return h;
}

/**
 * The stale uploads of a render: every buffer a drawn object draws from whose bytes changed since the last render
 * while its version did not (three would draw its old upload).
 */
function staleUploads(scene: THREE.Object3D, seen: WeakMap<object, { version: number; bytes: number }>): string[] {
  const stale: string[] = [];
  const check = (name: string, owner: object, version: number, array: Parameters<typeof bytes>[0]) => {
    const now = { version, bytes: bytes(array) };
    const was = seen.get(owner);
    if (was && was.version === now.version && was.bytes !== now.bytes) stale.push(`${name}: values changed, version ${version} unchanged`);
    seen.set(owner, now);
  };
  const attribute = (name: string, a: THREE.BufferAttribute | THREE.InterleavedBufferAttribute) => {
    const ia = a as THREE.InterleavedBufferAttribute;
    if (ia.isInterleavedBufferAttribute) check(name, ia.data, ia.data.version, ia.data.array as Float32Array);
    else check(name, a, (a as THREE.BufferAttribute).version, (a as THREE.BufferAttribute).array as Float32Array);
  };
  const walk = (o: THREE.Object3D, path: string) => {
    if (!o.visible) return;
    const at = `${path}/${o.name || o.type}`;
    const g = (o as THREE.Mesh).geometry as THREE.BufferGeometry | undefined;
    if (g?.isBufferGeometry) for (const [n, a] of Object.entries(g.attributes)) attribute(`${at}.${n}`, a);
    const im = o as THREE.InstancedMesh;
    if (im.isInstancedMesh) {
      attribute(`${at}.instanceMatrix`, im.instanceMatrix);
      if (im.instanceColor) attribute(`${at}.instanceColor`, im.instanceColor);
    }
    for (const c of o.children) walk(c, at);
  };
  walk(scene, "");
  return stale;
}

/** The section planes `v` cuts what it draws with, as one string. */
export const planesOf = (v: ReturnType<typeof viewportOver>): string => (v.viewport as unknown as { clip: { planes: { normal: { x: number; y: number; z: number }; constant: number }[] } }).clip.planes.map((p) => `${p.normal.x},${p.normal.y},${p.normal.z},${p.constant}`).join(";");

/** Watch `v`'s renders from now on. */
export function watchFrames(v: ReturnType<typeof viewportOver>): { changed(): boolean; stale: string[] } {
  const now = () => `${digest(drawnBy(v.viewport))}|${planesOf(v)}`;
  let drawn = now();
  const uploads = new WeakMap<object, { version: number; bytes: number }>();
  const stale: string[] = [];
  v.renderer.onRender = (s) => {
    if (s !== sceneOf(v.viewport)) return;
    drawn = now();
    stale.push(...staleUploads(s, uploads));
  };
  return { changed: () => now() !== drawn, stale };
}
