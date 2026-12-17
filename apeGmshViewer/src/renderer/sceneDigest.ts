// ADR 0145 D4: the scene digest. A frame is drawn iff the scene differs from the last scene drawn, and "differs" is
// this digest: a walk of every drawn object (each whose parent chain is visible) that mixes what the GPU draws from,
// by identity and version, never by value: an object's placement and render order, its geometry's identity, draw range,
// instance count and every attribute's identity and version (a buffer written in place bumps its version through
// `needsUpdate`), and each material's identity, version, look (colour, opacity, the flags), map and uniform values,
// including the uniforms a material's own shader patch holds in `userData.uniforms` or `userData.nodeUniforms`.
//
// Hidden subtrees and cameras are left out: a hidden object's stale buffers draw nothing, and the camera is outside the
// decision (ADR 0145 D4: navigation asks for its own frames). The cost is per object and per attribute, not per vertex,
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

/** Two 32-bit FNV-style lanes: a collision needs both to collide. */
class Mix {
  private a = 0x811c9dc5;
  private b = 0x01000193;
  private readonly f = new Float64Array(1);
  private readonly u = new Uint32Array(this.f.buffer);

  int(x: number): void {
    this.a = Math.imul(this.a ^ x, 0x01000193) >>> 0;
    this.b = Math.imul(this.b ^ x, 0x5bd1e995) >>> 0;
  }
  num(x: number): void {
    this.f[0] = x;
    this.int(this.u[0]!);
    this.int(this.u[1]!);
  }
  str(s: string): void {
    this.int(s.length);
    for (let i = 0; i < s.length; i++) this.int(s.charCodeAt(i));
  }
  get value(): string {
    return `${this.a.toString(16)}.${this.b.toString(16)}`;
  }
}

/** A uniform value of a kind `value` does not know: a fresh number to mix (the digest then differs on every pass). */
type Unknown = (kind: string) => number;

function value(m: Mix, v: unknown, unknown: Unknown): void {
  if (typeof v === "number") return m.num(v);
  if (typeof v === "boolean") return m.int(v ? 1 : 2);
  if (typeof v === "string") return m.str(v);
  if (v === null || v === undefined) return m.int(3);
  if (v instanceof THREE.Color) {
    m.num(v.r);
    m.num(v.g);
    return m.num(v.b);
  }
  if (v instanceof THREE.Vector2 || v instanceof THREE.Vector3 || v instanceof THREE.Vector4 || v instanceof THREE.Quaternion) {
    for (const x of v.toArray()) m.num(x);
    return;
  }
  if (v instanceof THREE.Matrix3 || v instanceof THREE.Matrix4) {
    for (const x of v.elements) m.num(x);
    return;
  }
  if (v instanceof THREE.Texture) {
    m.int(v.id);
    return m.int(v.version);
  }
  if (v instanceof THREE.Plane) {
    value(m, v.normal, unknown);
    return m.num(v.constant);
  }
  if (Array.isArray(v) || ArrayBuffer.isView(v)) {
    const a = v as ArrayLike<unknown>;
    m.int(a.length);
    for (let i = 0; i < a.length; i++) value(m, a[i], unknown);
    return;
  }
  m.int(unknown((v as object).constructor?.name ?? typeof v));
}

function uniforms(m: Mix, u: unknown, unknown: Unknown): void {
  if (u === null || typeof u !== "object") return;
  for (const [k, entry] of Object.entries(u as Record<string, { value?: unknown }>)) {
    m.str(k);
    value(m, entry?.value, unknown);
  }
}

const LOOK = ["visible", "opacity", "transparent", "side", "depthTest", "depthWrite", "vertexColors", "colorWrite", "wireframe", "size", "sizeAttenuation", "linewidth", "alphaTest", "blending", "dashSize", "gapSize"] as const;

function material(m: Mix, mat: THREE.Material, unknown: Unknown): void {
  m.int((mat as unknown as { id: number }).id);
  m.int(mat.version);
  const r = mat as unknown as Record<string, unknown>;
  for (const k of LOOK) if (k in r) value(m, r[k], unknown);
  if (r["color"] instanceof THREE.Color) value(m, r["color"], unknown);
  if (r["emissive"] instanceof THREE.Color) value(m, r["emissive"], unknown);
  value(m, r["map"] ?? null, unknown);
  uniforms(m, (mat as THREE.ShaderMaterial).uniforms, unknown);
  uniforms(m, mat.userData["uniforms"], unknown);
  uniforms(m, mat.userData["nodeUniforms"], unknown);
}

function attribute(m: Mix, name: string, a: THREE.BufferAttribute | THREE.InterleavedBufferAttribute): void {
  m.str(name);
  if ((a as THREE.InterleavedBufferAttribute).isInterleavedBufferAttribute) {
    const ia = a as THREE.InterleavedBufferAttribute;
    m.str(ia.data.uuid);
    m.int(ia.data.version);
    m.int(ia.offset);
    return m.int(ia.itemSize);
  }
  const ba = a as THREE.BufferAttribute;
  m.int(ba.id);
  m.int(ba.version);
}

function geometry(m: Mix, g: THREE.BufferGeometry): void {
  m.int(g.id);
  m.num(g.drawRange.start);
  m.num(g.drawRange.count);
  m.int(g.groups.length);
  for (const gr of g.groups) {
    m.num(gr.start);
    m.num(gr.count);
    m.num(gr.materialIndex ?? 0);
  }
  const inst = (g as THREE.InstancedBufferGeometry).instanceCount;
  if (inst !== undefined) m.num(inst);
  if (g.index) attribute(m, "(index)", g.index);
  for (const name in g.attributes) attribute(m, name, g.attributes[name]!);
}

function object(m: Mix, o: THREE.Object3D, unknown: Unknown): void {
  if (!o.visible || (o as THREE.Camera).isCamera) return;
  m.int(o.id);
  m.int(o.renderOrder);
  m.int(o.layers.mask);
  const scene = o as THREE.Scene;
  if (scene.isScene) {
    value(m, scene.background, unknown);
    value(m, scene.fog ? (scene.fog as THREE.Fog).color : null, unknown);
  }
  if (o.matrixAutoUpdate) {
    value(m, o.position, unknown);
    value(m, o.quaternion, unknown);
    value(m, o.scale, unknown);
  } else value(m, o.matrix, unknown);
  const light = o as THREE.Light;
  if (light.isLight) {
    value(m, light.color, unknown);
    m.num(light.intensity);
    if ((o as THREE.HemisphereLight).isHemisphereLight) value(m, (o as THREE.HemisphereLight).groundColor, unknown);
  }
  const g = (o as THREE.Mesh).geometry as THREE.BufferGeometry | undefined;
  if (g?.isBufferGeometry) geometry(m, g);
  const mat = (o as THREE.Mesh).material as THREE.Material | THREE.Material[] | undefined;
  if (mat) for (const x of Array.isArray(mat) ? mat : [mat]) material(m, x, unknown);
  const im = o as THREE.InstancedMesh;
  if (im.isInstancedMesh) {
    m.int(im.count);
    attribute(m, "(instanceMatrix)", im.instanceMatrix);
    if (im.instanceColor) attribute(m, "(instanceColor)", im.instanceColor);
  }
  m.int(o.children.length);
  for (const c of o.children) object(m, c, unknown);
}

/** One viewport's digests: the kinds of value it reported as unknown, once each, and the count it salts them with. */
export class SceneDigest {
  private readonly reported = new Set<string>();
  private salt = 0;
  private readonly unknown: Unknown = (kind) => {
    if (!this.reported.has(kind)) {
      this.reported.add(kind);
      console.warn(`sceneDigest: a value of kind ${kind} is not digested; every pass asks for a frame while it is drawn`);
    }
    return ++this.salt;
  };

  /** The digest of what `root` draws now, and of `extra` (state drawn outside the scene graph: the theme's clear colour, the section planes). */
  of(root: THREE.Object3D, extra: readonly unknown[] = []): string {
    const m = new Mix();
    object(m, root, this.unknown);
    for (const x of extra) value(m, x, this.unknown);
    return m.value;
  }
}

/**
 * ADR 0145 D4: the one decision of whether state-driven writes need a frame. `pass` runs writes (nested passes are one
 * pass), then asks for a frame iff the scene's digest differs from the one it had when the last frame was drawn. That
 * digest is taken lazily, at the start of the first pass after the frame (`drawn`): a frame-driven writer between the
 * frame and the pass asks for its own frame, so the scene then is the scene drawn.
 */
export class FrameScheduler {
  /** The digest of the scene as last drawn; null when a frame was drawn and it is not taken yet; "" before any frame. */
  private known: string | null = "";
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
    if (this.depth === 0 && this.known === null && !this.pending()) this.known = this.digest();
    this.depth++;
    try {
      return writes();
    } finally {
      this.depth--;
      if (this.depth === 0 && !this.pending()) {
        const now = this.digest();
        if (now !== this.known) {
          this.known = now;
          this.request();
        }
      }
    }
  }

  /** A frame was drawn: the next pass measures the scene it starts from. */
  drawn(): void {
    this.known = null;
  }
}
