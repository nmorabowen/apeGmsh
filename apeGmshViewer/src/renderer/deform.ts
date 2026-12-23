// The viewport's side of the deformed shape (V4d, #1765): the positions of
// every primitive at the step shown (state/deform.ts computes them from the
// effects' per-vertex displacement), written in place into the drawn faces
// and lines so raycasting, lighting and picking all see the deformed mesh;
// the reference ghost (the undeformed mesh, faint, Qt `add_reference_ghost`);
// and the markers on drawn nodes that have no displacement.
//
// Beams and trusses stay straight chords between their displaced end nodes
// (one segment per pair of nodes, as mesh/build.ts draws them; the Qt
// deformed geometry does the same): nothing here curves a line.

import * as THREE from "three";
import type { LineSegments2 } from "three/addons/lines/LineSegments2.js";
import type { DisplacementData } from "../effects.ts";
import type { BlobStore } from "../state/blobs.ts";
import { GHOST_OPACITY, missingMarkers } from "../state/deform.ts";
import type { MeshInfo } from "../state/types.ts";
import { OFFICE, themeTokens, toHexNumber, type ThemeMode } from "../theme/tokens.ts";
import { selectionBounds, type Focus, type Prims } from "./selection.ts";

/** Every primitive's positions (6 floats per segment, 9 per triangle, 6 per outline edge; original order), and what they show. */
export interface FullPositions {
  line: Float32Array;
  tri: Float32Array;
  /** the outline edges, moved through their own node ids (MeshInfo.vertexNodes.edge), like the faces */
  edge: Float32Array;
  clearLine?: Float32Array;
  frameTri?: Float32Array;
  frameEdge?: Float32Array;
  offsetLine?: Float32Array;
  offsetJoint?: Float32Array;
  /** `base` for the undeformed mesh, else `<displacement key>|scale <s>` */
  key: string;
  /** the displacement drawn (its `missing` flags mark nodes drawn undeformed); null for the base */
  disp: DisplacementData | null;
  /** the scale the displacement was drawn at (absent for the base) */
  scale?: number;
}

/** What every overlay builder reads to place itself on the model (state/loadArrows.ts `BuildLoads3DOptions`). */
interface OverlayInputs {
  drawnLinePositions?: Float32Array;
  drawnTriPositions?: Float32Array;
  deformedNodeCoords?: ReadonlyMap<number, readonly [number, number, number]>;
}

/** Per mesh: the rows of its node table no drawn vertex places (no step changes them), and where they are on the last positions asked for. */
const undrawnNodesCache = new WeakMap<MeshInfo, { rows: Int32Array; full: FullPositions | null; at: ReadonlyMap<number, readonly [number, number, number]> }>();

/**
 * The nodes no line or triangle carries (a link's or a constraint's node, a
 * solid's interior node, a node of an element drawn some other way), each at
 * x + s u of its own displacement. So is the second node of a zero-length
 * segment: the segment draws collapsed on its first node (#3138), which says
 * nothing of where the second is (a column's base over its fixed ground). A
 * node with no displacement stays undeformed. Computed once per positions.
 */
function undrawnNodeCoords(full: FullPositions, info: MeshInfo, blobs: BlobStore): ReadonlyMap<number, readonly [number, number, number]> | undefined {
  const n = full.disp?.nodal;
  if (!n || full.scale === undefined || !info.nodes || !blobs.has(info.nodes.ids) || !blobs.has(info.nodes.xyz)) return undefined;
  const ids = blobs.get(info.nodes.ids) as Float64Array;
  let cached = undrawnNodesCache.get(info);
  if (!cached) {
    const onVertex = new Set<number>();
    for (const ref of [info.vertexNodes.line, info.vertexNodes.tri]) if (blobs.has(ref)) for (const id of blobs.get(ref) as Float64Array) onVertex.add(id);
    const collapsed = new Set<number>();
    if (blobs.has(info.vertexNodes.line)) {
      const line = blobs.f32(info.linePositions), at = blobs.get(info.vertexNodes.line) as Float64Array;
      for (let o = 0; o < line.length; o += 6) if (line[o] === line[o + 3] && line[o + 1] === line[o + 4] && line[o + 2] === line[o + 5]) collapsed.add(at[o / 3 + 1]!);
    }
    const rows: number[] = [];
    ids.forEach((id, i) => (!onVertex.has(id) || collapsed.has(id)) && rows.push(i));
    undrawnNodesCache.set(info, (cached = { rows: Int32Array.from(rows), full: null, at: new Map() }));
  }
  if (cached.full === full) return cached.at;
  const xyz = blobs.get(info.nodes.xyz) as Float64Array;
  const s = full.scale;
  const out = new Map<number, readonly [number, number, number]>();
  for (const i of cached.rows) {
    const id = ids[i]!;
    const r = n.column.get(id);
    const ux = r === undefined ? NaN : n.rows[0][r]!, uy = r === undefined ? NaN : n.rows[1][r]!, uz = r === undefined ? NaN : n.rows[2] ? n.rows[2][r]! : 0;
    const k = Number.isFinite(ux) && Number.isFinite(uy) && Number.isFinite(uz) ? s : 0;
    out.set(id, k ? [xyz[3 * i]! + k * ux, xyz[3 * i + 1]! + k * uy, xyz[3 * i + 2]! + k * uz] : [xyz[3 * i]!, xyz[3 * i + 1]!, xyz[3 * i + 2]!]);
  }
  cached.full = full;
  cached.at = out;
  return out;
}

/**
 * The one way an overlay learns where the model is drawn: the drawn segments
 * and triangles, and every node no primitive places at its own deformed
 * position. Every layer that places something on a node or a chord builds from
 * this (test/contract/layers.test.ts C4 holds each to it).
 */
export function overlayInputs(full: FullPositions | null, info: MeshInfo | null, blobs: BlobStore): OverlayInputs {
  if (!full) return {};
  const nodes = info ? undrawnNodeCoords(full, info, blobs) : undefined;
  return { drawnLinePositions: full.line, drawnTriPositions: full.tri, ...(nodes ? { deformedNodeCoords: nodes } : {}) };
}

/** The undeformed positions, from the mesh blobs (never written to). */
export function basePositions(info: MeshInfo, blobs: BlobStore): FullPositions {
  const fe = info.frameExtrusion;
  return {
    line: blobs.f32(info.linePositions),
    tri: blobs.f32(info.triPositions),
    edge: blobs.f32(info.edgePositions),
    ...(fe
      ? {
          clearLine: blobs.f32(fe.clearLinePositions),
          frameTri: blobs.f32(fe.triPositions),
          frameEdge: blobs.f32(fe.edgePositions),
          offsetLine: blobs.f32(fe.offsetLinePositions),
          offsetJoint: blobs.f32(fe.offsetJointPositions),
        }
      : {}),
    key: "base",
    disp: null,
  };
}

/**
 * The positions everything drawn over the mesh reads: the selection outline,
 * `F` framing and the screen point of a declaration. They are the drawn ones,
 * deformed while the deformed shape shows, so the outline and the frame sit
 * where the mesh is drawn.
 */
export function drawnPositions(full: FullPositions | null, info: MeshInfo, blobs: BlobStore): FullPositions {
  return full ?? basePositions(info, blobs);
}

/**
 * What `F` frames. With a selection: the bounds of its primitives where they
 * are drawn (the effects' `focus`, measured on the undeformed blobs, is the
 * fallback when nothing of it is drawn). With nothing selected: the whole
 * model, which is `null` (the mesh's own bounds) when undeformed, and the
 * bounds of the drawn deformed primitives while the deformed shape shows, so
 * a large scale never frames the shape out of view.
 */
export function frameFocus(
  full: FullPositions | null,
  info: MeshInfo,
  blobs: BlobStore,
  drawn: { lineMap: Int32Array; triMap: Int32Array } | null,
  selected: readonly Prims[] | null,
  fallback: Focus | null,
): Focus | null {
  const pos = drawnPositions(full, info, blobs);
  const min = 1e-3 * info.radius;
  if (selected && selected.length) {
    return selectionBounds(pos.line, pos.tri, selected.flatMap((p) => p.lines), selected.flatMap((p) => p.tris), min) ?? fallback;
  }
  if (pos.key === "base" || !drawn) return null;
  return selectionBounds(pos.line, pos.tri, Array.from(drawn.lineMap), Array.from(drawn.triMap), min);
}

/** Whether the outline edges are drawn: the user's toggle, while surfaces are shown (opacity > 0). */
export const edgesShown = (edgesOn: boolean, full: FullPositions | null, opacity = 1): boolean => edgesOn && full !== null && opacity > 0;

/** The drawn primitives' coordinates (`map`: original indices) copied out of `src`, `stride` floats each, into `dst` (a new array when absent). */
export function gatherInto(src: Float32Array, map: Int32Array, stride: number, dst: Float32Array = new Float32Array(map.length * stride)): Float32Array {
  if (dst.length !== map.length * stride) throw new RangeError(`gatherInto: ${dst.length} floats for ${map.length} primitives of ${stride}`);
  for (let d = 0; d < map.length; d++) {
    const o = map[d]! * stride;
    for (let k = 0; k < stride; k++) dst[d * stride + k] = src[o + k]!;
  }
  return dst;
}

/**
 * `gatherInto` an existing `dst`, reporting whether any float changed: an unchanged buffer is not uploaded again, and
 * its version stays, so the scene digest asks for no frame (ADR 0145 D4). A sparse probe of the primitives first: a
 * changed step differs nearly everywhere, so the probe finds it and the gather is the whole cost (a model's fixed base
 * keeps a long unchanged run a front-to-back scan would read first); only when every probe matches does a full
 * compare decide. Two NaNs are the same float.
 */
function regather(src: Float32Array, map: Int32Array, stride: number, dst: Float32Array): boolean {
  if (dst.length !== map.length * stride) throw new RangeError(`regather: ${dst.length} floats for ${map.length} primitives of ${stride}`);
  const n = map.length;
  const differs = (d: number): boolean => {
    const o = map[d]! * stride, at = d * stride;
    for (let k = 0; k < stride; k++) {
      const v = src[o + k]!, w = dst[at + k]!;
      if (v !== w && (v === v || w === w)) return true;
    }
    return false;
  };
  const probe = Math.max(1, n >> 6);
  let changed = false;
  for (let d = 0; d < n && !changed; d += probe) changed = differs(d);
  for (let d = 0; d < n && !changed; d++) changed = differs(d);
  if (changed) gatherInto(src, map, stride, dst);
  return changed;
}

/**
 * Write the drawn primitives' positions into the faces and lines in place,
 * then refresh what reads them: the face normals (lighting), and both
 * objects' bounding box and sphere, which the raycaster tests before any
 * triangle or segment (stale bounds would pick against the old shape).
 */
export function writePositions(
  faces: THREE.Mesh | null,
  lines: LineSegments2 | null,
  full: Pick<FullPositions, "line" | "tri" | "edge">,
  drawn: { lineMap: Int32Array; triMap: Int32Array },
  edges: { object: THREE.LineSegments; map: Int32Array } | null = null,
): void {
  if (edges) {
    // The outline edges, 6 floats each, through the same original-index map the viewport drew them with.
    const a = edges.object.geometry.getAttribute("position") as THREE.BufferAttribute;
    if (regather(full.edge, edges.map, 6, a.array as Float32Array)) {
      a.needsUpdate = true;
      edges.object.geometry.computeBoundingSphere();
    }
  }
  if (faces) {
    const a = faces.geometry.getAttribute("position") as THREE.BufferAttribute;
    if (regather(full.tri, drawn.triMap, 9, a.array as Float32Array)) {
      a.needsUpdate = true;
      faces.geometry.computeVertexNormals();
      faces.geometry.computeBoundingBox();
      faces.geometry.computeBoundingSphere();
    }
  }
  if (lines) {
    // LineSegmentsGeometry keeps the positions as one interleaved buffer, 6 floats per segment (start xyz, end xyz).
    const a = lines.geometry.getAttribute("instanceStart") as THREE.InterleavedBufferAttribute;
    if (regather(full.line, drawn.lineMap, 6, a.data.array as Float32Array)) {
      a.data.needsUpdate = true;
      lines.geometry.computeBoundingBox();
      lines.geometry.computeBoundingSphere();
    }
  }
}

/** The colour of a marker's core: the contour's no-data grey (state/contour.ts `NO_DATA_RGB`), ringed in the text colour (the legend chip repeats both). */
export const MISSING_CORE = toHexNumber(OFFICE.muted);
/** Marker sizes in CSS pixels: the white ring, then the grey core over it. */
export const MISSING_PX = [13, 8] as const;

/**
 * Where the markers of the drawn nodes that have no displacement go (each node
 * once, 3 floats each): where those nodes sit (undeformed). Empty when every
 * drawn node has a displacement, and on the undeformed shape.
 */
export function missingMarkerPoints(full: FullPositions, info: MeshInfo, blobs: BlobStore, drawn: { lineMap: Int32Array; triMap: Int32Array }): number[] {
  const disp = full.disp;
  if (!disp || (disp.line.count === 0 && disp.tri.count === 0)) return [];
  const seen = new Set<number>();
  return [
    ...missingMarkers(full.line, blobs.get(info.vertexNodes.line) as Float64Array, disp.line.missing, drawn.lineMap, 2, seen),
    ...missingMarkers(full.tri, blobs.get(info.vertexNodes.tri) as Float64Array, disp.tri.missing, drawn.triMap, 3, seen),
  ];
}

/** The plain lines: every drawn segment but the extruded ones while the frames are extruded (`extrude`). */
export function plainLineMap(info: MeshInfo, blobs: BlobStore, drawn: { lineMap: Int32Array }, extrude: boolean): Int32Array {
  const fe = extrude ? info.frameExtrusion : undefined;
  if (!fe) return drawn.lineMap;
  const extruded = blobs.get(fe.extrudedSegmentMask) as Uint8Array;
  return drawn.lineMap.filter((seg) => extruded[seg] === 0);
}

/** The extruded frames' triangles and outline edges of the drawn segments; null for a mesh with no frame sections. */
export function frameMaps(info: MeshInfo, blobs: BlobStore, drawn: { lineMap: Int32Array }): { triMap: Int32Array; edgeMap: Int32Array } | null {
  const fe = info.frameExtrusion;
  if (!fe) return null;
  const shown = new Set<number>(drawn.lineMap);
  const of = (segs: Int32Array) => Int32Array.from(segs.reduce<number[]>((acc, seg, i) => (shown.has(seg) ? (acc.push(i), acc) : acc), []));
  return { triMap: of(blobs.i32(fe.triSegments)), edgeMap: of(blobs.i32(fe.edgeSegments)) };
}

/**
 * The maps from what is drawn to the mesh's primitives that every drawing of the mesh shares (ADR 0145 D6: the faces
 * and their outline edges, renderer/surfaces.ts; the extruded frames, renderer/extrudedFrames.ts; the plain lines,
 * renderer/lines.ts; and the reference ghost of them all):
 * - `edgeMap`: the outline edges of the drawn faces (null when no face is drawn);
 * - `lineMap`: the plain lines (`plainLineMap`);
 * - `frameTriMap`, `frameEdgeMap`: the extruded frames' triangles and edges (`frameMaps`; null unless the frames are
 *   extruded, and the edges also null when no triangle of them is drawn).
 */
export function drawnMaps(
  info: MeshInfo,
  blobs: BlobStore,
  drawn: { lineMap: Int32Array; triMap: Int32Array; edgeMask: Uint8Array | null },
  extrude: boolean,
): { edgeMap: Int32Array | null; lineMap: Int32Array; frameTriMap: Int32Array | null; frameEdgeMap: Int32Array | null } {
  let edgeMap: Int32Array | null = null;
  if (drawn.triMap.length) {
    const mask = drawn.edgeMask;
    edgeMap = mask ? Int32Array.from(mask.reduce<number[]>((acc, v, i) => (v ? (acc.push(i), acc) : acc), [])) : Int32Array.from({ length: blobs.f32(info.edgePositions).length / 6 }, (_, i) => i);
  }
  const frames = extrude ? frameMaps(info, blobs, drawn) : null;
  return {
    edgeMap,
    lineMap: plainLineMap(info, blobs, drawn, extrude),
    frameTriMap: frames && frames.triMap,
    frameEdgeMap: frames && frames.triMap.length ? frames.edgeMap : null,
  };
}

/** The camera layer of the ghost's surfaces (selection.ts HALO_LAYER is another); the main pass never draws them. */
const GHOST_LAYER = 2;
/** The ghost target's size over the drawing buffer's: with no MSAA there, this is its anti-aliasing. */
const GHOST_SUPERSAMPLE = 2;

/** Where the composite draws in the transparent pass: over the opaque mesh's blended edges (renderOrder 0), or ahead of every blended part of a translucent mesh. */
const COMPOSITE_OVER = 0.5;
const COMPOSITE_UNDER = -2;

/**
 * Whether the scene shows a translucent surface, the case where the ghost
 * composites under the mesh (owner rulings on #2664): a visible mesh of
 * triangles, not the ghost's own, whose material blends at an opacity below 1.
 * That is the user's surface opacity below 1, and also the 3-D frames the line
 * diagram draws at 0.25 under an opacity of 1. Fat lines and outline edges are
 * not surfaces, and neither is what draws after both triangles (renderOrder from
 * COMPOSITE_OVER up: the plane gizmos and the selection fill).
 */
export function translucentSurfaces(scene: THREE.Object3D): boolean {
  let found = false;
  scene.traverseVisible((o) => {
    // Only what draws before the over triangle: the plane gizmos (renderOrder 1) and the selection fill (9) draw after both, as on main.
    if (found || o.type !== "Mesh" || o.renderOrder >= COMPOSITE_OVER || o.layers.isEnabled(GHOST_LAYER) || o.name.startsWith("ghost composite")) return;
    const mat = (o as THREE.Mesh).material as THREE.Material | THREE.Material[];
    found = (Array.isArray(mat) ? mat : [mat]).some((x) => x.visible && x.transparent && x.opacity < 1);
  });
  return found;
}

/** The ghost's surfaces write sRGB themselves: three writes linear into a render target, and the blending must stay in the space the canvas blends in. */
function encodeSrgb(m: THREE.Material): void {
  m.onBeforeCompile = (p) => {
    p.fragmentShader = p.fragmentShader.replace("#include <colorspace_fragment>", "gl_FragColor = sRGBTransferOETF( gl_FragColor );");
  };
}

/**
 * Pixel-stable (#2664): a blended triangle in the 4x MSAA canvas gives other
 * pixels from frame to frame with nothing changed (D3D11 on an RTX 3070: up to
 * 1200 px and 8 levels against depth already there, 1 or 2 levels in about one
 * frame in 40 against none). With no MSAA it does not. So the ghost's surfaces are
 * drawn into their own target, with no MSAA, tested against the depth of the
 * opaque scene drawn there first, and this full-screen triangle lays the result
 * over the canvas, covering every sample of every pixel the ghost reaches.
 *
 * It blends in its own shader, not in the canvas (#2715). The canvas's blend was
 * still not reproducible where the ghost lies over a pixel whose samples differ
 * (the mesh's silhouette and its edge lines): about 200 px, 1 level, in an app
 * shot after a model shot, which one depending on timing, with the same GL work
 * and the same target. Blending over cleared samples only was stable; over the
 * mesh's samples it was not. So the triangle copies the canvas as it is (resolved)
 * just before it draws, blends the ghost over that copy, and writes the result
 * with no blending, one value to every sample of the pixel; it discards where the
 * ghost is empty, so those pixels keep their own samples. The blend is the same
 * sum (premultiplied over), now taken once per pixel on the resolved colour: a
 * pixel may round 1 level apart from the canvas's per-sample blend.
 *
 * It goes after the mesh's own blended outline edges (renderOrder 0), which differed
 * in about 1 frame in 100 when they blended over it (5 levels; 0 of 12,000 frames
 * this way), and before the gizmos and the selection (renderOrder 1 and up).
 *
 * Over translucent surfaces (`translucentSurfaces`) it goes first, under them
 * (owner rulings on #2664: that look stays). The pass sorts before any object
 * draws, so there are two triangles, one at each place, and each frame the first
 * one (which draws the target) decides which of the two draws; the other draws
 * nothing (an empty draw range). No pixel identity is claimed there:
 * the mesh's own blended triangles are in the canvas, and blended triangles there
 * differ from frame to frame, so a view spec refuses a ghost shot over them
 * (spec/verdict.ts). The app-chrome capture race is apart (#2696).
 */
function ghostComposite(): THREE.Mesh[] {
  const target = new THREE.WebGLRenderTarget(1, 1, { samples: 0, depthBuffer: true, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter });
  // What the canvas holds under the composite, copied (resolved) just before it draws.
  let below = new THREE.FramebufferTexture(1, 1);
  const m = new THREE.ShaderMaterial({
    uniforms: { ghost: { value: target.texture }, below: { value: below } },
    vertexShader: "varying vec2 vUv; void main() { vUv = 0.5 * position.xy + 0.5; gl_Position = vec4(position.xy, 0.0, 1.0); }",
    // The target holds what blending over nothing leaves: colour already multiplied by alpha. The blend is
    // this shader's, written to every sample alike; a pixel the ghost does not reach is left as it is.
    fragmentShader:
      "uniform sampler2D ghost; uniform sampler2D below; varying vec2 vUv; void main() {" +
      " vec4 g = texture2D(ghost, vUv); if (g == vec4(0.0)) discard;" +
      " gl_FragColor = g + texelFetch(below, ivec2(gl_FragCoord.xy), 0) * (1.0 - g.a); }",
    transparent: true,
    depthTest: false,
    depthWrite: false,
    toneMapped: false,
    blending: THREE.NoBlending,
  });
  m.addEventListener("dispose", () => {
    target.dispose();
    below.dispose();
  });
  const triangle = (name: string, renderOrder: number): THREE.Mesh => {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]), 3));
    const t = new THREE.Mesh(g, m);
    t.name = name;
    t.renderOrder = renderOrder;
    t.frustumCulled = false;
    t.userData["clipExempt"] = true;
    // ADR 0145 D4: its draw range and `below` are written as it draws, each frame: outside the scene digest.
    t.userData["frameDriven"] = true;
    return t;
  };
  const quad = triangle("ghost composite under", COMPOSITE_UNDER);
  const over = triangle("ghost composite", COMPOSITE_OVER);
  let under = false;
  const size = new THREE.Vector2();
  /** Copy the canvas as it is now into `below`, for the triangle that draws (the other one draws nothing). */
  const copyBelow = (renderer: THREE.WebGLRenderer, draws: boolean): void => {
    if (!draws) return;
    if (below.image.width !== size.x || below.image.height !== size.y) {
      below.dispose();
      below = new THREE.FramebufferTexture(size.x, size.y);
      m.uniforms["below"]!.value = below;
    }
    renderer.copyFramebufferToTexture(below);
  };
  over.onBeforeRender = (renderer) => {
    over.geometry.setDrawRange(0, under ? 0 : Infinity);
    copyBelow(renderer, !under);
  };
  const clearColor = new THREE.Color();
  quad.onBeforeRender = (renderer, scene, camera) => {
    under = translucentSurfaces(scene);
    quad.geometry.setDrawRange(0, under ? Infinity : 0);
    renderer.getDrawingBufferSize(size);
    target.setSize(size.x * GHOST_SUPERSAMPLE, size.y * GHOST_SUPERSAMPLE);
    const back = renderer.getRenderTarget(), autoClear = renderer.autoClear, mask = camera.layers.mask, clearAlpha = renderer.getClearAlpha();
    renderer.getClearColor(clearColor);
    const buffers = renderer.state.buffers;
    renderer.setRenderTarget(target);
    renderer.setClearColor(0, 0);
    buffers.color.setMask(true);
    buffers.depth.setMask(true);
    renderer.clear();
    renderer.autoClear = false;
    // The depth of what is opaque: the ghost was never tested against what blends after it. The lights join the ghost's layer on the way.
    const blended: THREE.Object3D[] = [quad, over];
    scene.traverseVisible((o) => {
      if ((o as THREE.Light).isLight) o.layers.enable(GHOST_LAYER);
      const mat = (o as THREE.Mesh).material as THREE.Material | THREE.Material[] | undefined;
      if (mat && (Array.isArray(mat) ? mat : [mat]).some((x) => x.transparent)) blended.push(o);
    });
    for (const o of blended) o.visible = false;
    buffers.color.setMask(false);
    buffers.color.setLocked(true);
    renderer.render(scene, camera);
    buffers.color.setLocked(false);
    buffers.color.setMask(true);
    for (const o of blended) o.visible = true;
    camera.layers.set(GHOST_LAYER);
    renderer.render(scene, camera);
    camera.layers.mask = mask;
    renderer.autoClear = autoClear;
    renderer.setClearColor(clearColor, clearAlpha);
    renderer.setRenderTarget(back);
    copyBelow(renderer, under);
  };
  return [quad, over];
}

/**
 * The reference ghost: the drawn primitives undeformed, faces and lines in
 * one neutral colour at the Qt ghost opacity (no depth write). The surfaces go
 * through `ghostComposite`, over what blends in the deformed mesh; 1-D lines
 * blend in the canvas ahead of it, where lines draw the same pixels every time.
 */
export function ghostObjects(
  info: MeshInfo,
  blobs: BlobStore,
  drawn: { lineMap: Int32Array; triMap: Int32Array },
  edgeMap: Int32Array | null,
  mode: ThemeMode = "dark",
  frameTriMap: Int32Array | null = null,
  frameEdgeMap: Int32Array | null = null,
  drawnLineMap: Int32Array | null = null,
  showOffsets = false,
): THREE.Object3D[] {
  // Always the mesh blobs: the ghost is the undeformed mesh, whatever is drawn.
  const base = basePositions(info, blobs);
  const surfEdges = edgeMap ? gatherInto(base.edge, edgeMap, 6) : null;
  const fEdges = frameEdgeMap && base.frameEdge ? gatherInto(base.frameEdge, frameEdgeMap, 6) : null;
  const edges =
    surfEdges && fEdges
      ? (() => {
          const out = new Float32Array(surfEdges.length + fEdges.length);
          out.set(surfEdges, 0);
          out.set(fEdges, surfEdges.length);
          return out;
        })()
      : (surfEdges ?? fEdges);
  const t = themeTokens(mode);
  const out: THREE.Object3D[] = [];
  if (edges?.length) {
    // The undeformed outline edges, as the Qt ghost keeps its wireframe.
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(edges, 3));
    // One target pixel wide is 1 / GHOST_SUPERSAMPLE of a canvas pixel, so the opacity makes up what the width lost.
    const e = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: toHexNumber(t.geometryCurve), transparent: true, opacity: GHOST_OPACITY * GHOST_SUPERSAMPLE, depthWrite: false }));
    encodeSrgb(e.material);
    e.name = "ghost edges";
    e.renderOrder = -1;
    e.layers.set(GHOST_LAYER);
    out.push(e);
  }
  const surfTri = gatherInto(base.tri, drawn.triMap, 9);
  const fTri = frameTriMap && base.frameTri ? gatherInto(base.frameTri, frameTriMap, 9) : null;
  const tri =
    surfTri.length && fTri?.length
      ? (() => {
          const out = new Float32Array(surfTri.length + fTri.length);
          out.set(surfTri, 0);
          out.set(fTri, surfTri.length);
          return out;
        })()
      : surfTri.length
        ? surfTri
        : (fTri ?? surfTri);
  if (tri.length) {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(tri, 3));
    g.computeVertexNormals();
    const m = new THREE.MeshStandardMaterial({
      color: toHexNumber(t.geometrySurface), side: THREE.DoubleSide, flatShading: true,
      transparent: true, opacity: GHOST_OPACITY, depthWrite: false,
    });
    encodeSrgb(m);
    const mesh = new THREE.Mesh(g, m);
    mesh.name = "ghost faces";
    mesh.renderOrder = -1;
    mesh.layers.set(GHOST_LAYER);
    out.push(mesh);
  }
  if (out.length) out.push(...ghostComposite());
  const lineSrc = showOffsets && base.clearLine ? base.clearLine : base.line;
  const line = gatherInto(lineSrc, drawnLineMap ?? drawn.lineMap, 6);
  if (line.length) {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(line, 3));
    const l = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: toHexNumber(t.geometryCurve), transparent: true, opacity: GHOST_OPACITY, depthWrite: false }));
    l.name = "ghost lines";
    l.renderOrder = -1;
    out.push(l);
  }
  return out;
}

/**
 * Sync the reference ghost's 2-D/3-D surfaces and outline edges with the user's
 * surface opacity (`off` hides ghost surfaces and edges) and edges toggle
 * (`edges` off hides ghost outline edges), while keeping 1-D ghost lines shown.
 */
export function applyGhostVisibility(ghost: THREE.Group, edgesOn: boolean, full: FullPositions | null, opacity = 1): void {
  const showEdges = edgesShown(edgesOn, full, opacity);
  const showFaces = opacity > 0;
  for (const o of ghost.children) {
    if (o.name === "ghost edges") o.visible = showEdges;
    else if (o.name.startsWith("ghost composite")) o.visible = showFaces;
    else if (o.name === "ghost faces" || o instanceof THREE.Mesh) o.visible = showFaces;
  }
}
