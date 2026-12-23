// ADR 0145 S8c (part 2): the frames drawn as solids along their sections, as a registry layer (layers/registry.ts
// `extrudedFrames`): their faces and the outline edges of those, while the frames are extruded. viewport.ts drew them
// inline, in one group with the lines. The layer owns its root and every property under it, so each has one state-driven
// writer, its sync (ADR 0145 D4). A step, a scale or the deformed shape switched replaces SceneInputs.positions alone, an
// update that writes the buffers it has; a contour step replaces SceneInputs.shades, an update that writes the faces'
// ramp coordinates in place.
//
// Hidden on the geometry phase, as the faces are, and dimmed with the selection (meshColours.ts).

import * as THREE from "three";
import type { BlobStore } from "../state/blobs.ts";
import { roleColouring } from "../state/roles.ts";
import type { MeshInfo, State } from "../state/types.ts";
import { colormapTexture, rampUv } from "./colormapTexture.ts";
import { edgesShown, frameMaps, gatherInto, writePositions, type FullPositions } from "./deform.ts";
import { drawnIndex } from "./lines.ts";
import { colours, DIM, DIM_EDGE_OPACITY, edgeColour, edgeOpacity, selectionDims } from "./meshColours.ts";
import type { SceneDrawn, SceneInputs, SceneShades } from "./sceneInputs.ts";
import { setRamp } from "./surfaces.ts";
import { clearGroup, setOpacity } from "./vertexBuffers.ts";

/** The most opaque the frames are drawn while the line diagram is on: the diagram reads through them. */
const UNDER_DIAGRAM = 0.25;

/**
 * The ramp coordinates of the drawn frame triangles (`triMap`, 3 each) from those of the drawn segments (`lineU`:
 * start and end, on `drawn.lineMap`): each corner takes its segment's end, so the fill samples the colormap per
 * fragment (VF-a).
 */
function frameU(info: MeshInfo, blobs: BlobStore, drawn: SceneDrawn, triMap: Int32Array, lineU: Float32Array): Float32Array {
  const fe = info.frameExtrusion!;
  const at = drawnIndex(info, drawn.lineMap);
  const lineNodes = blobs.get(info.vertexNodes.line) as Float64Array;
  const triSegs = blobs.i32(fe.triSegments);
  const triNodes = blobs.get(fe.triNodes) as Float64Array;
  // triMap holds the triangles of drawn segments only (deform.ts `frameMaps`), so each has its place in lineU.
  const out = new Float32Array(triMap.length * 3);
  for (let i = 0; i < triMap.length; i++) {
    const t = triMap[i]!, seg = triSegs[t]!, d = at[seg]!, start = lineNodes[2 * seg]!;
    for (let v = 0; v < 3; v++) out[3 * i + v] = lineU[2 * d + (triNodes[3 * t + v] === start ? 0 : 1)]!;
  }
  return out;
}

/** What is drawn: the faces and the triangles they are (original indices), and their outline edges alike. */
interface Drawn {
  readonly faces: THREE.Mesh;
  readonly triMap: Int32Array;
  readonly edges: { object: THREE.LineSegments; map: Int32Array } | null;
}

export class ExtrudedFramesLayer {
  readonly root = new THREE.Group();
  private built: { from: readonly unknown[]; drawn: Drawn | null } | null = null;
  /** the positions (SceneInputs.positions: its identity is its version) the frames were last written with */
  private movedTo: FullPositions | null = null;
  /** the contour's colours the faces were last written with; null while not coloured by the contour */
  private shaded: SceneShades | null = null;

  constructor() {
    this.root.visible = false;
  }

  /** The drawn frame faces (what the picking reads), or null with none. */
  get faces(): THREE.Mesh | null {
    return this.built?.drawn?.faces ?? null;
  }

  /** The frame triangles `faces` draws, in order (original indices), or null with none. */
  get triMap(): Int32Array | null {
    return this.built?.drawn?.triMap ?? null;
  }

  /** What the contour colours of the frames show (SceneShades.key); null while they are not coloured by the contour. */
  get contourShown(): string | null {
    return this.shaded?.key ?? null;
  }

  /**
   * Built from the drawn set, the theme, what colours the frames and the extrusion switch; kept while those are. A step,
   * a scale or the deformed shape moves them in place; a contour step writes their ramp coordinates in place. The
   * opacity (at most UNDER_DIAGRAM while the line diagram is on), the edges switch and the selection's dim are written
   * on every sync.
   */
  sync(s: State, blobs: BlobStore, x: SceneInputs): void {
    const info = s.mesh, drawn = x.drawn, full = x.positions;
    if (!info || !drawn || !full) {
      this.clear();
      this.root.visible = false;
      return;
    }
    const from = [info, drawn, x.theme, s.visibility.colourBy, s.visibility.extrudeFrames];
    if (!this.built || from.some((v, i) => v !== this.built!.from[i])) this.build(s, blobs, x, from, info, drawn, full);
    else {
      const d = this.built.drawn;
      if (this.movedTo !== full) {
        this.movedTo = full;
        if (d) writePositions(d.faces, null, { ...full, tri: full.frameTri!, edge: full.frameEdge! }, { ...drawn, triMap: d.triMap }, d.edges);
      }
      if (this.shaded && x.shades !== this.shaded) {
        this.shaded = x.shades!;
        if (d) setRamp(d.faces, frameU(info, blobs, drawn, d.triMap, this.shaded.colours.lineU), this.shaded.colours);
      }
    }
    // Every read is made whatever is drawn, as the spec declares them (O4).
    const opacity = s.lineDiagram.on ? Math.min(s.visibility.opacity, UNDER_DIAGRAM) : s.visibility.opacity;
    const outlined = edgesShown(s.visibility.edges, full, s.visibility.opacity), dim = selectionDims(s);
    const d = this.built!.drawn;
    if (d) {
      const m = d.faces.material as THREE.MeshStandardMaterial;
      d.faces.visible = opacity > 0;
      setOpacity(m, opacity);
      m.color.setScalar(dim ? DIM : 1);
      if (d.edges) {
        d.edges.object.visible = outlined;
        (d.edges.object.material as THREE.LineBasicMaterial).opacity = dim ? DIM_EDGE_OPACITY : edgeOpacity(x.theme);
      }
    }
    this.root.visible = s.phase.at?.kind !== "geometry";
  }

  private build(s: State, blobs: BlobStore, x: SceneInputs, from: readonly unknown[], info: MeshInfo, drawn: SceneDrawn, full: FullPositions): void {
    this.clear();
    const { colourBy, extrudeFrames } = s.visibility;
    const shades = colourBy === "contour" ? x.shades : null;
    this.built = { from, drawn: null };
    this.movedTo = full;
    this.shaded = shades;
    const maps = extrudeFrames ? frameMaps(info, blobs, drawn) : null;
    if (!maps || !maps.triMap.length || !full.frameTri || !full.frameEdge) return;
    const fe = info.frameExtrusion!, { triMap, edgeMap } = maps;
    const g = new THREE.BufferGeometry();
    // The positions are a copy (the deformed ones when the deformed shape shows): they are written in place later.
    g.setAttribute("position", new THREE.BufferAttribute(gatherInto(full.frameTri, triMap, 9), 3));
    if (shades) g.setAttribute("uv", new THREE.BufferAttribute(rampUv(frameU(info, blobs, drawn, triMap, shades.colours.lineU)), 2));
    else {
      const role = colourBy === "role" ? roleColouring(s)! : null;
      const legend = role ? role.legend : info.legend;
      const row = role ? Int32Array.from(blobs.i32(fe.triElement), (e) => role.byElement[e]!) : blobs.i32(fe.triGroup);
      g.setAttribute("color", new THREE.BufferAttribute(colours(legend, row, triMap, 3, x.theme), 3));
    }
    g.computeVertexNormals();
    const faces = new THREE.Mesh(
      g,
      new THREE.MeshStandardMaterial({
        vertexColors: !shades,
        map: shades ? colormapTexture(shades.colours.cmap) : null,
        side: THREE.DoubleSide,
        flatShading: true,
        roughness: 0.72,
        metalness: 0.05,
        polygonOffset: true,
        polygonOffsetFactor: 1,
        polygonOffsetUnits: 1,
      }),
    );
    faces.name = "frameFaces";
    this.root.add(faces);
    let edges: Drawn["edges"] = null;
    if (edgeMap.length) {
      const eg = new THREE.BufferGeometry();
      eg.setAttribute("position", new THREE.BufferAttribute(gatherInto(full.frameEdge, edgeMap, 6), 3));
      const object = new THREE.LineSegments(eg, new THREE.LineBasicMaterial({ color: edgeColour(colourBy, x.theme), transparent: true, opacity: edgeOpacity(x.theme) }));
      object.name = "frameEdges";
      this.root.add(object);
      edges = { object, map: edgeMap };
    }
    this.built.drawn = { faces, triMap, edges };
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
