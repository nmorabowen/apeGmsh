// ADR 0145 D4: the scene digest. A frame is drawn iff the scene differs from the last scene drawn, and "differs" is
// this digest: a walk of every drawn object (each whose parent chain is visible) that mixes what the GPU draws from,
// by identity and version, never by value: an object's placement and render order, its geometry's identity, draw range,
// instance count and every attribute's identity and version (a buffer written in place bumps its version through
// `needsUpdate`), and each material's identity, version, look (colour, opacity, the flags), map and uniform values,
// including the uniforms a material's own shader patch holds in `userData.uniforms` or `userData.nodeUniforms`.
//
// Hidden subtrees and cameras are left out: a hidden object's stale buffers draw nothing, and the camera is outside the
// decision (ADR 0145 D4: navigation asks for its own frames). So is a subtree marked `userData.frameDriven`: what a
// frame-driven writer owns (D4: the gizmo handles laid out each frame, the ghost composite's triangles), whose
// state-driven changes ask for their own frames. The cost is per object and per attribute, not per vertex,
// so a scene of any cell count digests in a fraction of a millisecond.
//
// The viewport asks for a frame through `FrameScheduler`: after a pass of state-driven writes (a store event, a source
// set by the effects), iff the digest differs from the scene last drawn. Frame-driven writers (the navigator, a gizmo
// hover, the halo's pulse, the caps' slide fade) still ask for their own frames.
//
// A uniform value of a kind the walk does not know is never skipped: it mixes a fresh number, so the digest differs on
// every pass and a frame is asked for each time (the old behaviour, never a missed frame), and the kind is reported once
// per viewport.

import * as THREE from "three";

/** A uniform value of a kind the walk does not know: a fresh number to mix (the digest then differs on every pass). */
type Unknown = (kind: string) => number;

const LOOK_NUMBERS = ["opacity", "side", "size", "linewidth", "alphaTest", "blending", "dashSize", "gapSize"] as const;
const LOOK_FLAGS = ["visible", "transparent", "depthTest", "depthWrite", "vertexColors", "colorWrite", "wireframe", "sizeAttenuation"] as const;

/**
 * One digest walk's state: two 32-bit FNV-style lanes (a collision needs both to collide), and the viewport's ids for
 * interleaved buffers (three gives them a uuid only, and a 36-character string per attribute per walk is the walk's cost).
 */
class Walk {
  private a = 0;
  private b = 0;
  private readonly f = new Float64Array(1);
  private readonly u = new Uint32Array(this.f.buffer);
  private readonly buffers = new WeakMap<THREE.InterleavedBuffer, number>();
  private nextBuffer = 0;
  private readonly unknown: Unknown;

  constructor(unknown: Unknown) {
    this.unknown = unknown;
  }

  /** The digest of what `root` draws now, and of `extra`. */
  of(root: THREE.Object3D, extra: readonly unknown[]): string {
    this.a = 0x811c9dc5;
    this.b = 0x01000193;
    this.object(root);
    for (const x of extra) this.value(x);
    return `${this.a.toString(16)}.${this.b.toString(16)}`;
  }

  private int(x: number): void {
    this.a = Math.imul(this.a ^ x, 0x01000193) >>> 0;
    this.b = Math.imul(this.b ^ x, 0x5bd1e995) >>> 0;
  }

  private num(x: number): void {
    // A small integer (an id, a count, a flag) is its own bits; any other number its two float halves.
    if ((x | 0) === x && !Object.is(x, -0)) return this.int(x);
    this.f[0] = x;
    this.int(this.u[0]! ^ 0x9e3779b9);
    this.int(this.u[1]!);
  }

  private str(s: string): void {
    this.int(s.length);
    for (let i = 0; i < s.length; i++) this.int(s.charCodeAt(i));
  }

  private value(v: unknown): void {
    if (typeof v === "number") return this.num(v);
    if (typeof v === "boolean") return this.int(v ? 1 : 2);
    if (typeof v === "string") return this.str(v);
    if (v === null || v === undefined) return this.int(3);
    const o = v as Record<string, unknown>;
    if (o["isColor"] === true) {
      const c = v as THREE.Color;
      this.num(c.r);
      this.num(c.g);
      return this.num(c.b);
    }
    if (o["isVector3"] === true) {
      const c = v as THREE.Vector3;
      this.num(c.x);
      this.num(c.y);
      return this.num(c.z);
    }
    if (o["isQuaternion"] === true || o["isVector4"] === true) {
      const c = v as THREE.Vector4;
      this.num(c.x);
      this.num(c.y);
      this.num(c.z);
      return this.num(c.w);
    }
    if (o["isVector2"] === true) {
      const c = v as THREE.Vector2;
      this.num(c.x);
      return this.num(c.y);
    }
    if (o["isMatrix3"] === true || o["isMatrix4"] === true) {
      for (const x of (v as THREE.Matrix4).elements) this.num(x);
      return;
    }
    if (o["isTexture"] === true) {
      const t = v as THREE.Texture;
      this.int(t.id);
      return this.int(t.version);
    }
    if (v instanceof THREE.Plane) {
      this.value(v.normal);
      return this.num(v.constant);
    }
    if (Array.isArray(v) || ArrayBuffer.isView(v)) {
      const a = v as ArrayLike<unknown>;
      this.int(a.length);
      for (let i = 0; i < a.length; i++) this.value(a[i]);
      return;
    }
    this.int(this.unknown((v as object).constructor?.name ?? typeof v));
  }

  /** A uniform map's values in its keys' order (a key added or removed moves every value after it). */
  private uniforms(u: unknown): void {
    if (u === null || typeof u !== "object") return;
    const map = u as Record<string, { value?: unknown } | undefined>;
    let n = 0;
    for (const k in map) {
      this.value(map[k]?.value);
      n++;
    }
    this.int(n);
  }

  private material(mat: THREE.Material): void {
    this.int((mat as unknown as { id: number }).id);
    this.int(mat.version);
    const r = mat as unknown as Record<string, unknown>;
    for (const k of LOOK_NUMBERS) {
      const x = r[k];
      if (typeof x === "number") this.num(x);
      else if (x !== undefined) this.value(x);
      else this.int(4);
    }
    for (const k of LOOK_FLAGS) {
      const x = r[k];
      if (typeof x === "boolean") this.int(x ? 1 : 2);
      else if (x !== undefined) this.value(x);
      else this.int(4);
    }
    const color = r["color"], emissive = r["emissive"];
    if (color !== undefined) this.value(color);
    if (emissive !== undefined) this.value(emissive);
    this.value(r["map"] ?? null);
    this.uniforms((mat as THREE.ShaderMaterial).uniforms);
    this.uniforms(mat.userData["uniforms"]);
    this.uniforms(mat.userData["nodeUniforms"]);
  }

  /** An attribute by identity and version; its name is its place in the geometry's attribute order. */
  private attribute(a: THREE.BufferAttribute | THREE.InterleavedBufferAttribute): void {
    if ((a as THREE.InterleavedBufferAttribute).isInterleavedBufferAttribute) {
      const ia = a as THREE.InterleavedBufferAttribute;
      let id = this.buffers.get(ia.data);
      if (id === undefined) this.buffers.set(ia.data, (id = ++this.nextBuffer));
      this.int(id);
      this.int(ia.data.version);
      this.int(ia.offset);
      return this.int(ia.itemSize);
    }
    const ba = a as THREE.BufferAttribute;
    this.int(ba.id);
    this.int(ba.version);
  }

  private geometry(g: THREE.BufferGeometry): void {
    this.int(g.id);
    this.num(g.drawRange.start);
    this.num(g.drawRange.count);
    this.int(g.groups.length);
    for (const gr of g.groups) {
      this.num(gr.start);
      this.num(gr.count);
      this.num(gr.materialIndex ?? 0);
    }
    const inst = (g as THREE.InstancedBufferGeometry).instanceCount;
    if (inst !== undefined) this.num(inst);
    if (g.index) this.attribute(g.index);
    let n = 0;
    for (const name in g.attributes) {
      this.attribute(g.attributes[name]!);
      n++;
    }
    this.int(n);
  }

  private object(o: THREE.Object3D): void {
    // A frame-driven writer's own objects (laid out in renderNow, each asking for its own frames) are not the scene's state.
    if (!o.visible || (o as THREE.Camera).isCamera || o.userData["frameDriven"] === true) return;
    this.int(o.id);
    this.int(o.renderOrder);
    this.int(o.layers.mask);
    const scene = o as THREE.Scene;
    if (scene.isScene) {
      this.value(scene.background);
      this.value(scene.fog ? (scene.fog as THREE.Fog).color : null);
    }
    if (o.matrixAutoUpdate) {
      const p = o.position, q = o.quaternion, s = o.scale;
      this.num(p.x);
      this.num(p.y);
      this.num(p.z);
      this.num(q.x);
      this.num(q.y);
      this.num(q.z);
      this.num(q.w);
      this.num(s.x);
      this.num(s.y);
      this.num(s.z);
    } else this.value(o.matrix);
    const light = o as THREE.Light;
    if (light.isLight) {
      this.value(light.color);
      this.num(light.intensity);
      if ((o as THREE.HemisphereLight).isHemisphereLight) this.value((o as THREE.HemisphereLight).groundColor);
    }
    const g = (o as THREE.Mesh).geometry as THREE.BufferGeometry | undefined;
    if (g?.isBufferGeometry) this.geometry(g);
    const mat = (o as THREE.Mesh).material as THREE.Material | THREE.Material[] | undefined;
    if (Array.isArray(mat)) for (const x of mat) this.material(x);
    else if (mat) this.material(mat);
    const im = o as THREE.InstancedMesh;
    if (im.isInstancedMesh) {
      this.int(im.count);
      this.attribute(im.instanceMatrix);
      if (im.instanceColor) this.attribute(im.instanceColor);
    }
    const children = o.children;
    this.int(children.length);
    for (let i = 0; i < children.length; i++) this.object(children[i]!);
  }
}

/** One viewport's digests: the kinds of value it reported as unknown, once each, and the count it salts them with. */
export class SceneDigest {
  private readonly reported = new Set<string>();
  private salt = 0;
  private readonly walk = new Walk((kind) => {
    if (!this.reported.has(kind)) {
      this.reported.add(kind);
      console.warn(`sceneDigest: a value of kind ${kind} is not digested; every pass asks for a frame while it is drawn`);
    }
    return ++this.salt;
  });

  /** The digest of what `root` draws now, and of `extra` (state drawn outside the scene graph: the theme's clear colour, the section planes). */
  of(root: THREE.Object3D, extra: readonly unknown[] = []): string {
    return this.walk.of(root, extra);
  }
}

/**
 * ADR 0145 D4: the one decision of whether state-driven writes need a frame. `pass` runs writes (nested passes are one
 * pass), then asks for a frame iff the scene's digest differs from the digest of the scene last drawn.
 *
 * That digest is known without a walk when the frame drawn was the scheduler's own: the digest it asked for the frame
 * with is the scene the frame drew (frame-driven writers own only what the walk leaves out). Any other frame (one asked
 * for outside a pass: navigation, a hover, the halo's pulse, a frame-driven writer; or a pass's writes while a frame
 * was already on its way) leaves it unknown, and the next pass walks the scene it starts from.
 */
export class FrameScheduler {
  /** The digest of the scene last drawn; null when unknown; "" before any frame (every scene differs from it). */
  private known: string | null = "";
  /** `known` is the digest of the scene the frame on its way will draw (the scheduler asked for it, and nothing since). */
  private exact = false;
  private depth = 0;
  private readonly digest: () => string;
  private readonly pending: () => boolean;
  private readonly request: () => void;

  /** `digest`: the scene's now; `pending`: a frame is already on its way; `request`: ask for one. */
  constructor(digest: () => string, pending: () => boolean, request: () => void) {
    this.digest = digest;
    this.pending = pending;
    this.request = request;
  }

  pass<T>(writes: () => T): T {
    // Each `exact = false` below while a frame is pending is defensive: a pass's writes made while the scheduler's own
    // frame is on its way leave that frame drawing more than the digest it asked with, so the next pass walks its start.
    // No test drives a pass under the scheduler's own pending frame through the viewport (scheduler.test.ts holds the
    // unit case where a pass writes under a pending frame).
    if (this.depth === 0) {
      if (this.pending()) this.exact = false;
      else if (this.known === null) this.known = this.digest();
    }
    this.depth++;
    try {
      return writes();
    } finally {
      this.depth--;
      if (this.depth === 0) {
        if (this.pending()) this.exact = false;
        else {
          const now = this.digest();
          if (now !== this.known) {
            this.known = now;
            this.request();
            this.exact = true;
          }
        }
      }
    }
  }

  /** A frame was asked for outside a pass: what it draws is not the digest the scheduler holds. */
  external(): void {
    this.exact = false;
  }

  /** A frame was drawn: the digest held stays the scene drawn only if the frame was the scheduler's own. */
  drawn(): void {
    if (!this.exact) this.known = null;
    this.exact = false;
  }
}
