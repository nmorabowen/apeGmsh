// ADR 0145 S8c: the selection highlight as a registry layer (layers/registry.ts `highlight`): the selected elements'
// drawn segments as thick lines, their faces' outline, their faces filled in the selection colour, and the selected
// nodes as points, all over everything (selection.ts `highlightObjects`), where they are drawn (deformed while the
// deformed shape shows).
//
// It is a layer of its own, not part of the surfaces layer. viewport.ts filled the selected faces through the faces' own
// position buffer and dimmed every other drawing's material from the same method, so the highlight wrote what other
// drawings owned. Here the fill holds its own positions (the selected triangles only, gathered from
// SceneInputs.positions as the faces gather theirs), and each drawing dims its own material from the same rule
// (meshColours.ts `selectionDims`): every property under this root has one writer, this layer's sync, and nothing
// outside it (ADR 0145 D4). A step, a scale or the deformed shape replaces SceneInputs.positions alone: an update that
// writes the buffers it has. The halo's ring and pulse are the viewport's, frame-driven (D4), around what this draws.

import * as THREE from "three";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import { LineSegments2 } from "three/addons/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/addons/lines/LineSegmentsGeometry.js";
import type { BlobStore } from "../state/blobs.ts";
import { selectedElementsOf } from "../state/selectors.ts";
import type { DeclPath, MeshInfo, State } from "../state/types.ts";
import { themeTokens, toHexNumber } from "../theme/tokens.ts";
import { gatherInto, type FullPositions } from "./deform.ts";
import { makeNodePoints, setNodeSize } from "./nodes.ts";
import type { SceneDrawn, SceneInputs } from "./sceneInputs.ts";
import { elementOutlineCorners, highlightObjects, nodeVertexPositions, SELECTION_COLOUR, selectedPrims } from "./selection.ts";
import { sameFloats } from "./vertexBuffers.ts";
import { markedNodePx } from "./viewportPick.ts";

/** What each drawn part was built from, so an update rewrites its positions in place. */
interface Parts {
  /** the selected drawn segments (original indices), drawn as thick lines */
  segments: { lines: LineSegments2; map: Int32Array } | null;
  /** the selected faces' outline: pairs of original triangle vertices (`3 t + k`) */
  outline: { lines: LineSegments2; corners: Int32Array } | null;
  /** the selected drawn triangles (original indices), filled */
  fill: { position: THREE.BufferAttribute; map: Int32Array } | null;
  /** the selected nodes, as points */
  nodes: { points: THREE.Points; tags: readonly number[] } | null;
}

/** Write `values` into a thick line's positions (6 floats a segment) when they differ: uploaded only then. */
function writeLines(lines: LineSegments2, values: Float32Array): void {
  const a = lines.geometry.getAttribute("instanceStart") as THREE.InterleavedBufferAttribute;
  const array = a.data.array as Float32Array;
  if (sameFloats(array, values)) return;
  array.set(values);
  a.data.needsUpdate = true;
  lines.geometry.computeBoundingBox();
  lines.geometry.computeBoundingSphere();
}

/** Write `values` into `a` when they differ: uploaded only then. */
function writeAttribute(a: THREE.BufferAttribute, values: Float32Array): boolean {
  const array = a.array as Float32Array;
  if (sameFloats(array, values)) return false;
  array.set(values);
  a.needsUpdate = true;
  return true;
}

/** The positions of `corners` (original triangle vertices) in `tri` (9 floats a triangle). */
function cornerPositions(tri: Float32Array, corners: Int32Array): Float32Array {
  const out = new Float32Array(3 * corners.length);
  corners.forEach((v, i) => out.set(tri.subarray(3 * v, 3 * v + 3), 3 * i));
  return out;
}

export class HighlightLayer {
  readonly root = new THREE.Group();
  private built: { from: readonly unknown[]; parts: Parts } | null = null;
  /** the positions the parts were last written with */
  private movedTo: FullPositions | null = null;
  /** the canvas size the thick lines are drawn at (CSS px; the viewport's `setSize`) */
  private readonly resolution = new THREE.Vector2(1, 1);
  /** the element index of each declaration path, per mesh */
  private index: { info: MeshInfo; byPath: Map<DeclPath, number> } | null = null;

  constructor() {
    this.root.visible = false;
  }

  /** Whether anything is highlighted: the halo rings it. */
  get shows(): boolean {
    return this.root.children.length > 0;
  }

  /** The thick lines' resolution (the viewport's resize): a uniform of their material, not state the sync reads. */
  setSize(width: number, height: number): void {
    this.resolution.set(width, height);
    this.root.traverse((o) => {
      const m = (o as LineSegments2).material;
      if (m instanceof LineMaterial) m.resolution.copy(this.resolution);
    });
  }

  /**
   * Built from the selection (its elements, nodes and active kind), the drawn set, the theme and the offsets switch
   * (which positions the segments take); kept while those are. A step, a scale or the deformed shape moves every part
   * in place, and the node markers' size resizes the selected nodes in place. Hidden on the geometry phase, as the mesh is.
   */
  sync(s: State, blobs: BlobStore, x: SceneInputs): void {
    const info = s.mesh, drawn = x.drawn, full = x.positions;
    const from = [info, drawn, x.theme, s.selection.decls, s.decls, s.selection.nodes, s.selection.active, s.visibility.showOffsets];
    if (!info || !drawn || !full) {
      this.clear();
      this.root.visible = false;
      return;
    }
    if (!this.built || from.some((v, i) => v !== this.built!.from[i])) this.build(s, blobs, x, from, info, drawn, full);
    else if (this.movedTo !== full) this.move(s, blobs, info, drawn, full);
    // The selected nodes' size follows the node markers' (a cursor read: resized in place, never rebuilt, O7 R5).
    const nodes = this.built!.parts.nodes, px = markedNodePx(s.nodes.size);
    if (nodes && (nodes.points.material as THREE.PointsMaterial).size !== px) setNodeSize(nodes.points, px);
    this.root.visible = s.phase.at?.kind !== "geometry";
  }

  private byPath(info: MeshInfo): Map<DeclPath, number> {
    if (this.index?.info !== info) this.index = { info, byPath: new Map(info.elements.map((p, i) => [p, i])) };
    return this.index.byPath;
  }

  private build(s: State, blobs: BlobStore, x: SceneInputs, from: readonly unknown[], info: MeshInfo, drawn: SceneDrawn, full: FullPositions): void {
    this.clear();
    this.built = { from, parts: { segments: null, outline: null, fill: null, nodes: null } };
    this.movedTo = full;
    const selected = selectedElementsOf(s);
    const tags = s.selection.nodes;
    if (selected.length === 0 && tags.length === 0) return;
    // ADR 0138 D8: an index over what is drawn.
    const byPath = this.byPath(info);
    const mask = new Uint8Array(info.elements.length);
    for (const path of selected) {
      const e = byPath.get(path);
      if (e !== undefined) mask[e] = 1;
    }
    const triElement = blobs.i32(info.triElement);
    const prims = selectedPrims(drawn, blobs.i32(info.lineElement), triElement, mask);
    const vertexNodes = { line: blobs.get(info.vertexNodes.line) as Float64Array, tri: blobs.get(info.vertexNodes.tri) as Float64Array };
    const linePos = s.visibility.showOffsets && full.clearLine ? full.clearLine : full.line;
    const fillMap = Int32Array.from({ length: prims.triIndex.length / 3 }, (_, i) => drawn.triMap[prims.triIndex[3 * i]! / 3]!);
    const fill = fillMap.length ? new THREE.BufferAttribute(gatherInto(full.tri, fillMap, 9), 3) : null;
    const corners = Int32Array.from(elementOutlineCorners(drawn.triMap, triElement, mask, vertexNodes.tri), (v) => 3 * drawn.triMap[Math.floor(v / 3)]! + (v % 3));
    const rim = toHexNumber(themeTokens(x.theme).bg0);
    const made: LineSegments2[] = [];
    let points: THREE.Points | null = null;
    const objects = highlightObjects(
      fill,
      Uint32Array.from({ length: 3 * fillMap.length }, (_, i) => i),
      gatherInto(linePos, prims.segments, 6),
      cornerPositions(full.tri, corners),
      tags.length ? nodeVertexPositions(tags, vertexNodes, drawn, full) : new Float32Array(0),
      (p, width) => {
        const g = new LineSegmentsGeometry();
        g.setPositions(p);
        const m = new LineMaterial({ linewidth: width, vertexColors: false, color: SELECTION_COLOUR, worldUnits: false });
        m.resolution.copy(this.resolution);
        const l = new LineSegments2(g, m);
        made.push(l);
        return l;
      },
      (p) => (points = makeNodePoints(p, markedNodePx(s.nodes.size), SELECTION_COLOUR, rim)),
      s.selection.active !== "element",
    );
    for (const o of objects) this.root.add(o);
    // highlightObjects makes the segments' lines first, then the outline's (only while the element kind is active).
    const parts = this.built.parts;
    let next = 0;
    if (prims.segments.length) parts.segments = { lines: made[next++]!, map: prims.segments };
    if (corners.length && s.selection.active === "element") parts.outline = { lines: made[next++]!, corners };
    if (fill) parts.fill = { position: fill, map: fillMap };
    if (points) parts.nodes = { points, tags };
  }

  /** Every part's positions at `full`, written in place (uploaded only where a vertex moved). */
  private move(s: State, blobs: BlobStore, info: MeshInfo, drawn: SceneDrawn, full: FullPositions): void {
    this.movedTo = full;
    const { segments, outline, fill, nodes } = this.built!.parts;
    if (segments) writeLines(segments.lines, gatherInto(s.visibility.showOffsets && full.clearLine ? full.clearLine : full.line, segments.map, 6));
    if (outline) writeLines(outline.lines, cornerPositions(full.tri, outline.corners));
    if (fill && writeAttribute(fill.position, gatherInto(full.tri, fill.map, 9))) {
      const g = (this.root.children.find((o) => (o as THREE.Mesh).geometry?.getAttribute("position") === fill.position) as THREE.Mesh).geometry;
      g.computeBoundingSphere();
    }
    if (nodes) {
      const vertexNodes = { line: blobs.get(info.vertexNodes.line) as Float64Array, tri: blobs.get(info.vertexNodes.tri) as Float64Array };
      const a = nodes.points.geometry.getAttribute("position") as THREE.BufferAttribute;
      if (writeAttribute(a, nodeVertexPositions(nodes.tags, vertexNodes, drawn, full))) nodes.points.geometry.computeBoundingSphere();
    }
  }

  private clear(): void {
    this.root.traverse((o) => {
      const m = o as THREE.Mesh;
      m.geometry?.dispose();
      const mat = m.material as THREE.Material | THREE.Material[] | undefined;
      if (Array.isArray(mat)) mat.forEach((x) => x.dispose());
      else mat?.dispose();
    });
    this.root.clear();
    this.built = null;
    this.movedTo = null;
  }

  dispose(): void {
    this.clear();
  }
}
