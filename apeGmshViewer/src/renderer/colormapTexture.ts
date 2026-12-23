// The contour's colormap as a 1-D texture, sampled per fragment (VF-a, #2939;
// #2924 item 1). A vertex colour attribute makes the GPU interpolate RGB
// inside each primitive, so a coarse element shows hues off the ramp: under
// jet, blue at one corner and red at the opposite one blend through purple,
// which jet never shows. Here a vertex carries where its value falls on the
// ramp (a texture coordinate, `rampU`); the GPU interpolates that scalar and
// each fragment looks its colour up in the ramp, so every pixel is a ramp
// colour (state/stillLayers' scale bar already samples per pixel).
//
// - The texture is RAMP_TEXELS ramp samples (state/contour.ts `sampleCmap`
//   at i / (RAMP_TEXELS - 1), linearised: three.js shades in linear and
//   writes sRGB) plus one no-data texel (`NO_DATA_RGB`), filtered NEAREST
//   with no mipmaps: a fragment shows exactly one texel, never a blend of the
//   ramp with the no-data grey, and never a colour between two samples.
// - A vertex coordinate sits on a texel's centre: t in [0, 1] at ramp texel
//   round(t * (RAMP_TEXELS - 1)), no data on the last texel. A primitive with
//   a no-data vertex is no data whole (`primitiveColours`' rule), so its
//   three coordinates are equal and it shows the grey everywhere.

import * as THREE from "three";
import type { LineSegments2 } from "three/addons/lines/LineSegments2.js";
import { NO_DATA_RGB, rampT, sampleCmap } from "../state/contour.ts";
import type { RampId } from "../state/types/contour.ts";

/** sRGB (0..1) to linear, per channel (the sRGB transfer function); renderer/contour.ts re-exports it. */
export const toLinear = (c: number): number => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);

/** `rgb` (3 per vertex) from sRGB to linear, in place: a colour is converted where it changes, since a glyph's vertices share one. */
export function toLinearAll(rgb: Float32Array): Float32Array {
  for (let c = 0; c < 3; c++) {
    let from = NaN, to = NaN;
    for (let i = c; i < rgb.length; i += 3) {
      const v = rgb[i]!;
      if (v !== from) [from, to] = [v, toLinear(v)];
      rgb[i] = to;
    }
  }
  return rgb;
}

/** Ramp samples in the texture (the last texel after them is no data): 1 / 2046 of the range apart, below a screen's 8-bit step. */
export const RAMP_TEXELS = 2047;
/** The texture's width: the ramp samples, then the no-data texel. */
export const TEXTURE_WIDTH = RAMP_TEXELS + 1;

/** The texture coordinate of ramp position `t` (clamped to [0, 1]): the centre of its nearest ramp texel. */
export function rampU(t: number): number {
  const x = Math.min(1, Math.max(0, t));
  return (Math.round(x * (RAMP_TEXELS - 1)) + 0.5) / TEXTURE_WIDTH;
}

/** The texture coordinate of no data: the centre of the last texel. */
export const NO_DATA_U = (RAMP_TEXELS + 0.5) / TEXTURE_WIDTH;

/**
 * Per-vertex ramp coordinates of the drawn primitives (`map`: original
 * primitive indices, `perPrim` vertices each), by state/contour.ts
 * `primitiveColours`' rule: a primitive with any no-data vertex, or every
 * primitive when the range has no finite end, is no data whole. Returns the
 * coordinates and how many drawn primitives are no data.
 */
export function primitiveRamp(
  values: Float64Array,
  map: Int32Array,
  perPrim: number,
  clim: { min: number | null; max: number | null },
): { u: Float32Array; noData: number } {
  const u = new Float32Array(map.length * perPrim);
  let noData = 0;
  const ok = clim.min !== null && clim.max !== null;
  for (let d = 0; d < map.length; d++) {
    const o = map[d]! * perPrim;
    let missing = !ok;
    for (let v = 0; v < perPrim && !missing; v++) if (Number.isNaN(values[o + v]!)) missing = true;
    if (missing) noData++;
    for (let v = 0; v < perPrim; v++) u[d * perPrim + v] = missing ? NO_DATA_U : rampU(rampT(values[o + v]!, clim.min!, clim.max!));
  }
  return { u, noData };
}

/** `n` vertices, every one no data. */
export function noDataRamp(n: number): Float32Array {
  return new Float32Array(n).fill(NO_DATA_U);
}

/** The texture's texels (RGBA, linear, 0..1): the ramp samples, then the no-data colour. */
export function rampTexels(cmap: RampId): Float32Array {
  const data = new Float32Array(TEXTURE_WIDTH * 4);
  for (let i = 0; i < RAMP_TEXELS; i++) {
    const c = sampleCmap(cmap, i / (RAMP_TEXELS - 1));
    data.set([toLinear(c[0]), toLinear(c[1]), toLinear(c[2]), 1], 4 * i);
  }
  data.set([toLinear(NO_DATA_RGB[0]), toLinear(NO_DATA_RGB[1]), toLinear(NO_DATA_RGB[2]), 1], 4 * RAMP_TEXELS);
  return data;
}

/**
 * The linear colour a fragment at texture coordinate `u` shows: what the
 * GPU's NEAREST lookup returns (texel floor(u * width), clamped to the edge).
 * The tests read the drawn colours through it. The lookup itself runs on the
 * GPU, set by the sampler state `colormapTexture` gives the texture; this
 * mirrors that state only, so it refuses a texture filtered, mipmapped or
 * wrapped any other way.
 */
// test hook: GPU mirror of the NEAREST, clamp-to-edge sampler colormapTexture sets
export function shownAt(texture: THREE.DataTexture, u: number): [number, number, number] {
  if (texture.magFilter !== THREE.NearestFilter || texture.minFilter !== THREE.NearestFilter || texture.generateMipmaps || texture.wrapS !== THREE.ClampToEdgeWrapping) {
    throw new Error(`colormapTexture: shownAt mirrors a NEAREST, clamp-to-edge lookup with no mipmaps; ${JSON.stringify(texture.name)} is sampled another way`);
  }
  const data = texture.image.data as Float32Array;
  const w = texture.image.width;
  const i = Math.min(w - 1, Math.max(0, Math.floor(u * w)));
  return [data[4 * i]!, data[4 * i + 1]!, data[4 * i + 2]!];
}

const textures = new Map<RampId, THREE.DataTexture>();
/**
 * Textures kept: editing a custom colormap or its levels makes a new ramp id
 * per change, so the oldest beyond this are disposed. three.js uploads a
 * disposed texture again if a material still draws it.
 */
export const MAX_TEXTURES = 32;

/**
 * The ramp's texture, one per ramp id for the process (a few kB each,
 * shared by every surface that draws the contour: faces, frame fill, caps).
 */
export function colormapTexture(cmap: RampId): THREE.DataTexture {
  const held = textures.get(cmap);
  if (held) {
    // Most recently used last, so eviction takes the stalest.
    textures.delete(cmap);
    textures.set(cmap, held);
    return held;
  }
  while (textures.size >= MAX_TEXTURES) {
    const [oldest, t] = textures.entries().next().value!;
    textures.delete(oldest);
    t.dispose();
  }
  const t = new THREE.DataTexture(rampTexels(cmap), TEXTURE_WIDTH, 1, THREE.RGBAFormat, THREE.FloatType);
  t.name = `colormap ${cmap}`;
  t.colorSpace = THREE.NoColorSpace; // the texels are linear already
  t.magFilter = THREE.NearestFilter;
  t.minFilter = THREE.NearestFilter;
  t.generateMipmaps = false;
  t.wrapS = THREE.ClampToEdgeWrapping;
  t.wrapT = THREE.ClampToEdgeWrapping;
  t.needsUpdate = true;
  textures.set(cmap, t);
  return t;
}

// Plain line elements (frame extrusion off, #3195) sample the same texture.
// LineMaterial draws a segment as an instanced quad whose colour comes from
// `instanceColorStart`/`instanceColorEnd`, interpolated in RGB, so a beam
// spanning two bands blended between them. `setLineRamp` gives the segment
// its two ramp coordinates instead (`instanceRampStart`/`instanceRampEnd`, the
// colours' layout) and patches the material's shader to interpolate that
// scalar and look the ramp up per fragment, as the surfaces do. The patch
// edits LineMaterial's own shader text; an anchor three no longer has throws.

const patched = (src: string, anchor: string, add: string): string => {
  if (src.split(anchor).length !== 2) throw new Error(`colormapTexture: LineMaterial's shader has no single "${anchor}"; the contour lines cannot sample the ramp`);
  return src.replace(anchor, `${anchor}\n${add}`);
};

/**
 * Colour a contour's plain lines from the ramp `cmap` per fragment: `u` is
 * (start, end) per drawn segment, in place on a second call (a scrub, a new
 * map or levels: the texture is the ramp id's own, never the last one's).
 */
export function setLineRamp(lines: LineSegments2, u: Float32Array, cmap: RampId): void {
  const m = lines.material;
  if (m.vertexColors) throw new Error("colormapTexture: a contour line also has vertex colours");
  if (!m.uniforms.rampMap) {
    m.vertexShader = patched(
      patched(m.vertexShader, "attribute vec3 instanceColorEnd;", "attribute float instanceRampStart;\nattribute float instanceRampEnd;\nvarying float vRampU;"),
      "void main() {",
      "vRampU = ( position.y < 0.5 ) ? instanceRampStart : instanceRampEnd;",
    );
    m.fragmentShader = patched(
      patched(m.fragmentShader, "uniform vec3 diffuse;", "uniform sampler2D rampMap;\nvarying float vRampU;"),
      "#include <color_fragment>",
      "diffuseColor.rgb *= texture2D( rampMap, vec2( vRampU, 0.5 ) ).rgb;",
    );
    m.uniforms.rampMap = { value: null };
    m.needsUpdate = true;
  }
  m.uniforms.rampMap.value = colormapTexture(cmap);
  const g = lines.geometry;
  const segments = g.getAttribute("instanceStart").count;
  if (u.length !== 2 * segments) throw new Error(`colormapTexture: ${u.length} line ramp coordinates for ${segments} segments`);
  const held = g.getAttribute("instanceRampStart") as THREE.InterleavedBufferAttribute | undefined;
  if (held) {
    (held.data.array as Float32Array).set(u);
    held.data.needsUpdate = true;
    return;
  }
  const b = new THREE.InstancedInterleavedBuffer(Float32Array.from(u), 2, 1); // a copy: a scrub writes into it
  g.setAttribute("instanceRampStart", new THREE.InterleavedBufferAttribute(b, 1, 0));
  g.setAttribute("instanceRampEnd", new THREE.InterleavedBufferAttribute(b, 1, 1));
}

/** A `uv` attribute from per-vertex ramp coordinates (v at the texture's one row). */
export function rampUv(u: Float32Array): Float32Array {
  const uv = new Float32Array(2 * u.length);
  for (let i = 0; i < u.length; i++) {
    uv[2 * i] = u[i]!;
    uv[2 * i + 1] = 0.5;
  }
  return uv;
}
