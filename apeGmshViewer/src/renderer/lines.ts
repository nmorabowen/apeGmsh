// ADR 0145 S8c (part 2): the mesh's segments, as registry layers (layers/registry.ts `lines` and `offsets`), and the thick
// lines they are drawn with. viewport.ts drew them inline, in one group with the extruded frames, rebuilt together and
// written from five methods. Each layer owns its root and every property under it, so each has one state-driven writer,
// its sync (ADR 0145 D4). What they read is their spec's: a step, a scale or the deformed shape switched replaces
// SceneInputs.positions alone, an update that writes the buffers they have.
//
// - `lines`: the drawn segments as thick lines, but the extruded ones while the frames are extruded
//   (renderer/extrudedFrames.ts draws those). At their clear ends while the offsets are shown.
// - `offsets`: the rigid offsets of the drawn segments, while they are shown: a thick line per offset and a point per
//   joint.
//
// Both hide on the geometry phase, as the faces do, and dim with the selection (meshColours.ts). The surface opacity
// never hides them.

import * as THREE from "three";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import { LineSegments2 } from "three/addons/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/addons/lines/LineSegmentsGeometry.js";
import type { BlobStore } from "../state/blobs.ts";
import type { MeshInfo, State } from "../state/types.ts";
import { themeTokens, toHexNumber, type ThemeMode } from "../theme/tokens.ts";
import { setLineRamp } from "./colormapTexture.ts";
import { gatherInto, plainLineMap, writePositions, type FullPositions } from "./deform.ts";
import { colours, colourSource, DIM, selectionDims } from "./meshColours.ts";
import type { SceneDrawn, SceneInputs, SceneShades } from "./sceneInputs.ts";
import { clearGroup, writeVertices } from "./vertexBuffers.ts";

/** Widths (CSS px) of the plain lines and the offset lines, and the size of the offset joints. */
const LINE_PX = 3;
const OFFSET_PX = 4;
const JOINT_PX = 6;

/**
 * Segments (`pos`: 6 floats each) as lines `width` CSS px wide on a canvas of `size`, in `colour`: a colour per vertex, one
 * for all, or none (white: what a ramp or the selection's dim multiplies).
 */
export function thickLines(pos: Float32Array, colour: Float32Array | number | null, width: number, size: THREE.Vector2): LineSegments2 {
  const g = new LineSegmentsGeometry();
  g.setPositions(pos);
  const perVertex = colour instanceof Float32Array;
  if (perVertex) g.setColors(colour);
  const m = new LineMaterial({ linewidth: width, vertexColors: perVertex, worldUnits: false });
  if (typeof colour === "number") m.color.setHex(colour);
  m.resolution.copy(size);
  return new LineSegments2(g, m);
}

/** The canvas size of every thick line under `root` (the viewport's resize): a uniform of their material, not state a sync reads. */
export function setLineSize(root: THREE.Object3D, size: THREE.Vector2): void {
  root.traverse((o) => {
    const m = (o as LineSegments2).material;
    if (m instanceof LineMaterial) m.resolution.copy(size);
  });
}

/** Where the drawn segments run: between their clear ends while the offsets are shown, else node to node. */
const segmentPositions = (s: State, full: FullPositions): Float32Array => (s.visibility.showOffsets && full.clearLine ? full.clearLine : full.line);

/** Where each drawn segment sits in `lineMap`: what a per-drawn-segment value is read by. */
export function drawnIndex(info: MeshInfo, lineMap: Int32Array): Int32Array {
  const at = new Int32Array(info.linePositions.shape[0]!);
  lineMap.forEach((seg, d) => (at[seg] = d));
  return at;
}

/** The (start, end) ramp coordinates of the plain lines (`map`), from those of the drawn segments (`lineU`, on `drawn.lineMap`). */
function plainLineU(info: MeshInfo, drawn: SceneDrawn, map: Int32Array, lineU: Float32Array): Float32Array {
  if (map.length === drawn.lineMap.length) return lineU;
  const at = drawnIndex(info, drawn.lineMap);
  const out = new Float32Array(2 * map.length);
  map.forEach((seg, i) => out.set(lineU.subarray(2 * at[seg]!, 2 * at[seg]! + 2), 2 * i));
  return out;
}

export class LinesLayer {
  readonly root = new THREE.Group();
  private built: { from: readonly unknown[]; lines: LineSegments2 | null; map: Int32Array } | null = null;
  /** the positions (SceneInputs.positions: its identity is its version) the lines were last written with */
  private movedTo: FullPositions | null = null;
  /** the contour's colours the lines were last written with; null while not coloured by the contour */
  private shaded: SceneShades | null = null;
  private readonly size = new THREE.Vector2(1, 1);

  constructor() {
    this.root.visible = false;
  }

  /** The drawn plain lines (what the picking reads), or null with none. */
  get lines(): LineSegments2 | null {
    return this.built?.lines ?? null;
  }

  /** The segments `lines` draws, in order (original indices); null with nothing built. */
  get map(): Int32Array | null {
    return this.built?.map ?? null;
  }

  /** What the contour colours of the lines show (SceneShades.key); null while they are not coloured by the contour. */
  get contourShown(): string | null {
    return this.shaded?.key ?? null;
  }

  setSize(size: THREE.Vector2): void {
    this.size.copy(size);
    setLineSize(this.root, size);
  }

  /**
   * Built from the drawn set, the theme, what colours the lines, and the extrusion and offsets switches; kept while
   * those are. A step, a scale or the deformed shape moves them in place; a contour step writes their ramp coordinates
   * in place.
   */
  sync(s: State, blobs: BlobStore, x: SceneInputs): void {
    const info = s.mesh, drawn = x.drawn, full = x.positions;
    if (!info || !drawn || !full) {
      this.clear();
      this.root.visible = false;
      return;
    }
    const from = [info, drawn, x.theme, s.visibility.colourBy, s.visibility.extrudeFrames, s.visibility.showOffsets];
    if (!this.built || from.some((v, i) => v !== this.built!.from[i])) this.build(s, blobs, x, from, info, drawn, full);
    else {
      const { lines, map } = this.built;
      if (this.movedTo !== full) {
        this.movedTo = full;
        writePositions(null, lines, { ...full, line: segmentPositions(s, full) }, { ...drawn, lineMap: map });
      }
      if (this.shaded && x.shades !== this.shaded) {
        this.shaded = x.shades!;
        // #3195: from (start, end) ramp coordinates per segment.
        if (lines) setLineRamp(lines, plainLineU(info, drawn, map, this.shaded.colours.lineU), this.shaded.colours.cmap);
      }
    }
    const { lines } = this.built!;
    if (lines) lines.material.color.setScalar(selectionDims(s) ? DIM : 1);
    this.root.visible = s.phase.at?.kind !== "geometry";
  }

  private build(s: State, blobs: BlobStore, x: SceneInputs, from: readonly unknown[], info: MeshInfo, drawn: SceneDrawn, full: FullPositions): void {
    this.clear();
    const shades = s.visibility.colourBy === "contour" ? x.shades : null;
    const map = plainLineMap(info, blobs, drawn, s.visibility.extrudeFrames);
    let lines: LineSegments2 | null = null;
    if (map.length) {
      // The positions are a copy (the deformed ones when the deformed shape shows): they are written in place later.
      const pos = gatherInto(segmentPositions(s, full), map, 6);
      if (shades) {
        lines = thickLines(pos, null, LINE_PX, this.size);
        setLineRamp(lines, plainLineU(info, drawn, map, shades.colours.lineU), shades.colours.cmap);
      } else {
        const src = colourSource(s, info, blobs);
        lines = thickLines(pos, colours(src.legend, src.line, map, 2, x.theme), LINE_PX, this.size);
      }
      lines.name = "lines";
      this.root.add(lines);
    }
    this.built = { from, lines, map };
    this.movedTo = full;
    this.shaded = shades;
  }

  private clear(): void {
    clearGroup(this.root);
    this.built = null;
    this.movedTo = null;
    this.shaded = null;
  }

  dispose(): void {
    this.clear();
  }
}

/**
 * Colour the offsets or their joints for `theme`, times the selection's dim `k`. They are white on the dark theme, which
 * does not show on the light theme's paper: there they take its warning ink. `warn` itself is under 3:1 on that paper and
 * is the selection's colour, and `interp` is close to a group's red as a deuteranope sees them.
 */
function setOffsetColour(color: THREE.Color, theme: ThemeMode, k: number): void {
  if (theme === "light") color.setHex(toHexNumber(themeTokens(theme).interpText));
  else color.setScalar(1);
  color.multiplyScalar(k);
}

/** The rigid offsets of the drawn segments (`fe.offsetLine*`), and their joints. */
export class OffsetsLayer {
  readonly root = new THREE.Group();
  private built: {
    from: readonly unknown[];
    lines: { object: LineSegments2; map: Int32Array } | null;
    joints: { object: THREE.Points; map: Int32Array } | null;
  } | null = null;
  /** the positions the offsets were last written with */
  private movedTo: FullPositions | null = null;
  private readonly size = new THREE.Vector2(1, 1);

  constructor() {
    this.root.visible = false;
  }

  setSize(size: THREE.Vector2): void {
    this.size.copy(size);
    setLineSize(this.root, size);
  }

  /**
   * Built from the drawn set while the offsets are shown; moved in place by a step, a scale or the deformed shape. Built
   * again too with what rebuilds the lines (the theme, the colouring, the extrusion), though it needs none of it: three
   * draws opaque objects of one render order in the order their materials were made, and the offsets draw after the lines
   * they share end points with.
   */
  sync(s: State, blobs: BlobStore, x: SceneInputs): void {
    const info = s.mesh, drawn = x.drawn, full = x.positions;
    if (!info || !drawn || !full || !s.visibility.showOffsets) {
      this.clear();
      this.root.visible = false;
      return;
    }
    const from = [info, drawn, x.theme, s.visibility.colourBy, s.visibility.extrudeFrames];
    if (!this.built || from.some((v, i) => v !== this.built!.from[i])) this.build(blobs, from, info, drawn, full);
    else if (this.movedTo !== full) {
      this.movedTo = full;
      const { lines, joints } = this.built;
      if (lines) writePositions(null, lines.object, { ...full, line: full.offsetLine! }, { ...drawn, lineMap: lines.map });
      if (joints) writeVertices(joints.object.geometry, { position: gatherInto(full.offsetJoint!, joints.map, 3) });
    }
    const k = selectionDims(s) ? DIM : 1;
    const { lines, joints } = this.built!;
    if (lines) setOffsetColour(lines.object.material.color, x.theme, k);
    if (joints) setOffsetColour((joints.object.material as THREE.PointsMaterial).color, x.theme, k);
    // Shown only with something in it: the switch on a model with no offsets draws nothing, so it asks for no frame (D4).
    this.root.visible = this.root.children.length > 0 && s.phase.at?.kind !== "geometry";
  }

  private build(blobs: BlobStore, from: readonly unknown[], info: MeshInfo, drawn: SceneDrawn, full: FullPositions): void {
    this.clear();
    this.built = { from, lines: null, joints: null };
    this.movedTo = full;
    const fe = info.frameExtrusion;
    if (!fe) return;
    const shown = new Set<number>(drawn.lineMap);
    /** The offsets (or joints) of the drawn segments. */
    const of = (segs: Int32Array) => Int32Array.from(Array.from(segs.keys()).filter((i) => shown.has(segs[i]!)));
    const lineMap = of(blobs.i32(fe.offsetLineSegments));
    if (full.offsetLine && lineMap.length) {
      const object = thickLines(gatherInto(full.offsetLine, lineMap, 6), null, OFFSET_PX, this.size);
      object.name = "offsetLines";
      this.root.add(object);
      this.built.lines = { object, map: lineMap };
    }
    const jointMap = of(blobs.i32(fe.offsetJointSegments));
    if (full.offsetJoint && jointMap.length) {
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(gatherInto(full.offsetJoint, jointMap, 3), 3));
      const object = new THREE.Points(g, new THREE.PointsMaterial({ size: JOINT_PX, sizeAttenuation: false }));
      object.name = "offsetJoints";
      this.root.add(object);
      this.built.joints = { object, map: jointMap };
    }
  }

  private clear(): void {
    clearGroup(this.root);
    this.built = null;
    this.movedTo = null;
  }

  dispose(): void {
    this.clear();
  }
}
