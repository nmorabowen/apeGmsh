// What a viewport's scene draws, read from its scene graph alone (ADR 0145 S1,
// O1 and O2): every object whose whole parent chain is visible, with its
// placement, its material's look and the values of every attribute it draws.
// Objects that are not drawn are left out, so a hidden object's stale buffers
// are not a difference; the cameras (and the light they carry) are left out,
// as the camera is outside the contract (ADR 0145, "Not established").
//
// Left out on purpose: the clipping planes each material holds (stamped every
// frame by clip.beforeRender, a frame-driven writer, ADR 0145 D4) and the
// gizmo HUD scene (drawn in its own pass).
//
// A snapshot is a plain object, so it crosses a worker boundary
// (test/contract/freshScene.ts) as it is.

import * as THREE from "three";

export interface Drawable {
  /** type, placement, draw range, instance count and material look, as one string */
  meta: string;
  /** every drawn attribute's values, by name */
  values: Record<string, number[]>;
}

/** Every drawn object, keyed by its path of names (or types) and its index among drawn siblings of that name. */
export type SceneSnapshot = Record<string, Drawable>;

type Attr = THREE.BufferAttribute | THREE.InterleavedBufferAttribute;

const isInstanced = (a: Attr): boolean =>
  (a as THREE.InstancedBufferAttribute).isInstancedBufferAttribute === true ||
  ((a as THREE.InterleavedBufferAttribute).isInterleavedBufferAttribute === true && (a as THREE.InterleavedBufferAttribute).data instanceof THREE.InstancedInterleavedBuffer);

function values(a: Attr | THREE.BufferAttribute, from: number, to: number): number[] {
  const out: number[] = [];
  for (let i = from; i < to; i++) for (let c = 0; c < a.itemSize; c++) out.push(a.getComponent(i, c));
  return out;
}

const MATERIAL_KEYS = ["visible", "opacity", "transparent", "side", "depthTest", "depthWrite", "vertexColors", "size", "sizeAttenuation", "linewidth", "wireframe", "colorWrite"] as const;

function look(v: unknown): string {
  if (v === null || v === undefined) return String(v);
  if (typeof v === "number" || typeof v === "boolean" || typeof v === "string") return String(v);
  if (v instanceof THREE.Color) return `#${v.getHexString()}`;
  if (v instanceof THREE.Vector2 || v instanceof THREE.Vector3 || v instanceof THREE.Vector4) return `(${v.toArray().join(",")})`;
  if (v instanceof THREE.Matrix3 || v instanceof THREE.Matrix4) return `[${v.elements.join(",")}]`;
  if (v instanceof THREE.Texture) {
    const img = v.image as { width?: number; height?: number; data?: ArrayLike<number> } | null;
    const data = img?.data ? Array.from(img.data).join(",") : "";
    return `tex(${img?.width}x${img?.height}:${data})`;
  }
  if (Array.isArray(v)) return `[${v.map(look).join(",")}]`;
  return typeof v;
}

function materialLook(m: THREE.Material): string {
  const r = m as unknown as Record<string, unknown>;
  const parts = [m.type];
  if (r["color"] instanceof THREE.Color) parts.push(`color=${look(r["color"])}`);
  if (r["emissive"] instanceof THREE.Color) parts.push(`emissive=${look(r["emissive"])}`);
  for (const k of MATERIAL_KEYS) if (k in r) parts.push(`${k}=${look(r[k])}`);
  if (r["map"]) parts.push(`map=${look(r["map"])}`);
  const uniforms = (m as THREE.ShaderMaterial).uniforms;
  if (uniforms) for (const k of Object.keys(uniforms).sort()) parts.push(`u.${k}=${look(uniforms[k]!.value)}`);
  // A patched built-in material's own uniforms (renderer/loads.ts `instanced`, renderer/nodes.ts), where it keeps them.
  for (const where of ["uniforms", "nodeUniforms"] as const) {
    const patch = m.userData[where] as Record<string, { value: unknown }> | undefined;
    if (patch) for (const k of Object.keys(patch).sort()) parts.push(`${where}.${k}=${look(patch[k]!.value)}`);
  }
  return parts.join(" ");
}

const IDENTITY = new THREE.Matrix4();

function drawable(o: THREE.Object3D): Drawable {
  o.updateMatrix();
  const meta: string[] = [o.type, `order=${o.renderOrder}`];
  if (!o.matrix.equals(IDENTITY)) meta.push(`matrix=${look(o.matrix)}`);
  if (o instanceof THREE.Light) meta.push(`light=${look(o.color)}*${o.intensity}`);
  const mat = (o as THREE.Mesh).material as THREE.Material | THREE.Material[] | undefined;
  if (mat) meta.push(...(Array.isArray(mat) ? mat : [mat]).map(materialLook));
  const out: Record<string, number[]> = {};
  const g = (o as THREE.Mesh).geometry as THREE.BufferGeometry | undefined;
  if (g?.attributes) {
    const inst = (g as THREE.InstancedBufferGeometry).isInstancedBufferGeometry ? (g as THREE.InstancedBufferGeometry).instanceCount : null;
    const range = g.drawRange;
    meta.push(`range=${range.start}+${range.count}`, `instances=${inst}`);
    if (g.index) {
      const n = g.index.count;
      out["(index)"] = values(g.index, Math.min(range.start, n), Math.min(n, range.start + range.count));
    }
    for (const [name, a] of Object.entries(g.attributes) as [string, Attr][]) {
      let from = 0, to = a.count;
      if (isInstanced(a)) to = Math.min(a.count, inst ?? a.count);
      else if (!g.index && (inst === null || inst === Infinity)) {
        from = Math.min(range.start, a.count);
        to = Math.min(a.count, range.start + range.count);
      }
      out[name] = values(a, from, to);
    }
  }
  if (o instanceof THREE.InstancedMesh) {
    meta.push(`count=${o.count}`);
    out["(instanceMatrix)"] = values(o.instanceMatrix, 0, o.count);
    if (o.instanceColor) out["(instanceColor)"] = values(o.instanceColor, 0, o.count);
  }
  return { meta: meta.join(" | "), values: out };
}

/** What `root` draws now; an object `names` holds is labelled by its name there (a viewport field), any other by its name or type. */
export function snapshot(root: THREE.Object3D, names: ReadonlyMap<object, string> = new Map()): SceneSnapshot {
  const out: SceneSnapshot = {};
  const walk = (o: THREE.Object3D, path: string) => {
    if (!o.visible || o instanceof THREE.Camera) return;
    out[path] = drawable(o);
    const seen = new Map<string, number>();
    for (const c of o.children) {
      if (!c.visible) continue;
      const label = names.get(c) ?? (c.name || c.type);
      const i = seen.get(label) ?? 0;
      seen.set(label, i + 1);
      walk(c, `${path}/${label}#${i}`);
    }
  };
  walk(root, root.name || root.type);
  return out;
}

/** A digest of a snapshot: equal snapshots give equal digests (exact values: any write that changes a value changes it). */
export function digest(s: SceneSnapshot): string {
  let h = 0x811c9dc5;
  const mix = (x: number) => {
    h ^= x;
    h = Math.imul(h, 0x01000193) >>> 0;
  };
  const f = new Float64Array(1), u = new Uint32Array(f.buffer);
  const str = (t: string) => {
    for (let i = 0; i < t.length; i++) mix(t.charCodeAt(i));
  };
  for (const k of Object.keys(s).sort()) {
    str(k);
    str(s[k]!.meta);
    for (const [name, v] of Object.entries(s[k]!.values)) {
      str(name);
      for (const x of v) {
        f[0] = x;
        mix(u[0]!);
        mix(u[1]!);
      }
    }
  }
  return `${Object.keys(s).length}:${h.toString(16)}`;
}

/** One difference between two snapshots: where (an object, or an object's attribute) and what. */
export interface Difference {
  at: string;
  what: string;
}

/**
 * The differences between two snapshots, at most `limit`: an object drawn on
 * one side only, a different look, or a value off by more than float32
 * rounding (relative 1e-6).
 */
export function differences(live: SceneSnapshot, fresh: SceneSnapshot, limit = 8): Difference[] {
  const out: Difference[] = [];
  const add = (at: string, what: string) => out.length < limit && out.push({ at, what });
  for (const k of Object.keys(live)) if (!(k in fresh)) add(k, "drawn live, not fresh");
  for (const k of Object.keys(fresh)) if (!(k in live)) add(k, "drawn fresh, not live");
  for (const [k, a] of Object.entries(live)) {
    const b = fresh[k];
    if (!b) continue;
    if (a.meta !== b.meta) add(k, `looks ${a.meta.slice(0, 300)} live, ${b.meta.slice(0, 300)} fresh`);
    for (const n of new Set([...Object.keys(a.values), ...Object.keys(b.values)])) {
      const va = a.values[n], vb = b.values[n];
      if (!va || !vb) add(`${k}:${n}`, "drawn on one side only");
      else if (va.length !== vb.length) add(`${k}:${n}`, `${va.length} values live, ${vb.length} fresh`);
      else {
        for (let i = 0; i < va.length; i++) {
          const x = va[i]!, y = vb[i]!;
          if (!(Object.is(x, y) || Math.abs(x - y) <= 1e-6 * Math.max(1, Math.abs(y)))) {
            add(`${k}:${n}`, `[${i}] is ${x} live, ${y} fresh`);
            break;
          }
        }
      }
    }
  }
  return out;
}
