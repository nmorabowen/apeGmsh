// ADR 0145 S8c: the mesh's faces and their outline edges, as registry layers (layers/registry.ts `surfaces` and `edges`).
// viewport.ts drew them inline, in one group with the lines, and wrote their visibility from two methods in one pass
// (edges: `applyVisibility` and `redeform`, #3406). Each layer owns its root and every property under it, so each has
// one state-driven writer, its sync (ADR 0145 D4). What they read is their spec's: a step, a scale or the deformed
// shape switched replaces SceneInputs.positions alone, an update that writes the buffers they have; a contour step
// replaces SceneInputs.shades, an update that writes their ramp coordinates in place.
//
// - `surfaces`: the drawn faces and, while the frames are extruded, the thickness slab of the shell and membrane faces
//   with its rims (renderer/shellSlab.ts). The slab is the faces drawn thick: its positions and colours are the faces'
//   own, corner by corner, so it is built, moved and coloured with them. The faces stay drawn inside it, where the
//   picking (viewportPick.ts) reads them.
// - `edges`: the outline edges of the drawn faces.
//
// Both hide on the geometry phase (they lived in the viewport's `content` group, which hid there) and dim with the
// selection (meshColours.ts: the viewport's `applyDim` wrote it for them). The section planes are stamped on every
// material of the scene before each frame (clip.ts), wherever it sits.

import * as THREE from "three";
import type { BlobStore } from "../state/blobs.ts";
import type { MeshInfo, State } from "../state/types.ts";
import { colormapTexture, rampUv } from "./colormapTexture.ts";
import type { ContourShades } from "./contour.ts";
import { drawnMaps, edgesShown, gatherInto, writePositions, type FullPositions } from "./deform.ts";
import { colours, colourSource, DIM, DIM_EDGE_OPACITY, edgeColour, edgeOpacity, selectionDims } from "./meshColours.ts";
import type { SceneDrawn, SceneInputs, SceneShades } from "./sceneInputs.ts";
import { cornerNormals, slabAttribute, slabLinePositions, slabPositions, slabTopology, type SlabTopology } from "./shellSlab.ts";
import { setOpacity } from "./vertexBuffers.ts";

/** Release the GPU objects under `root` and empty it. */
function clearGroup(root: THREE.Group): void {
  root.traverse((o) => {
    const m = o as THREE.Mesh;
    m.geometry?.dispose();
    const mat = m.material as THREE.Material | THREE.Material[] | undefined;
    if (Array.isArray(mat)) mat.forEach((x) => x.dispose());
    else mat?.dispose();
  });
  root.clear();
}

/** A contour surface's ramp coordinates, written in place, and its material's colormap (VF-a). */
export function setRamp(mesh: THREE.Mesh, u: Float32Array, c: ContourShades): void {
  const a = mesh.geometry.getAttribute("uv") as THREE.BufferAttribute | undefined;
  if (!a || a.count !== u.length) throw new Error(`surfaces: a contour surface has ${a?.count ?? "no"} ramp coordinates for ${u.length} vertices`);
  (a.array as Float32Array).set(rampUv(u));
  a.needsUpdate = true;
  (mesh.material as THREE.MeshStandardMaterial).map = colormapTexture(c.cmap);
}

/** The thickness slab of the drawn shell and membrane faces, and its rims (null with none). */
interface Slab {
  readonly mesh: THREE.Mesh;
  readonly rims: THREE.LineSegments | null;
  readonly topo: SlabTopology;
}

/** What the surfaces were built from: a change of any rebuilds them. */
type Built = readonly [MeshInfo, SceneDrawn, SceneInputs["theme"], State["visibility"]["colourBy"], boolean];

export class SurfacesLayer {
  readonly root = new THREE.Group();
  private built: { from: Built; faces: THREE.Mesh | null; slab: Slab | null } | null = null;
  /** the positions (SceneInputs.positions: its identity is its version) the faces were last written with */
  private movedTo: FullPositions | null = null;
  /** the contour's colours the faces were last written with; null while not coloured by the contour */
  private shaded: SceneShades | null = null;

  constructor() {
    this.root.visible = false;
  }

  /** The drawn faces (what the picking reads), or null with none. */
  get faces(): THREE.Mesh | null {
    return this.built?.faces ?? null;
  }

  /** What the contour colours of the faces show (SceneShades.key); null while they are not coloured by the contour. */
  get contourShown(): string | null {
    return this.shaded?.key ?? null;
  }

  /**
   * Built from the drawn set, the theme, what colours the faces and the extrusion switch; kept while those are. A step,
   * a scale or the deformed shape moves them in place; a contour step writes their ramp coordinates in place. The
   * opacity, the edges switch (the slab's rims) and the selection's dim are written on every sync.
   */
  sync(s: State, blobs: BlobStore, x: SceneInputs): void {
    const info = s.mesh, drawn = x.drawn, full = x.positions;
    if (!info || !drawn || !full) {
      this.clear();
      this.root.visible = false;
      return;
    }
    const from: Built = [info, drawn, x.theme, s.visibility.colourBy, s.visibility.extrudeFrames];
    if (!this.built || from.some((v, i) => v !== this.built!.from[i])) this.build(s, blobs, x, from, info, drawn, full);
    else {
      if (this.movedTo !== full) this.move(drawn, full);
      if (this.shaded && x.shades !== this.shaded) this.recolour(x.shades!);
    }
    const { faces, slab } = this.built!;
    const opacity = s.visibility.opacity, k = selectionDims(s) ? DIM : 1;
    // The slab's rims show with the edges switch. Read on every sync, as the edges layer reads it: no contract fixture
    // carries a shell thickness, so the slab is built only in its own tests (test/shellExtrusion.test.ts).
    const rimsShown = edgesShown(s.visibility.edges, full, opacity);
    // A surface shown at `opacity`: hidden at 0, blended below 1 (the faces and the slab alike).
    for (const mesh of [faces, slab?.mesh]) {
      if (!mesh) continue;
      mesh.visible = opacity > 0;
      setOpacity(mesh.material as THREE.MeshStandardMaterial, opacity);
      (mesh.material as THREE.MeshStandardMaterial).color.setScalar(k);
    }
    if (slab?.rims) {
      slab.rims.visible = rimsShown;
      (slab.rims.material as THREE.LineBasicMaterial).opacity = k === 1 ? edgeOpacity(x.theme) : DIM_EDGE_OPACITY;
    }
    this.root.visible = s.phase.at?.kind !== "geometry";
  }

  private build(s: State, blobs: BlobStore, x: SceneInputs, from: Built, info: MeshInfo, drawn: SceneDrawn, full: FullPositions): void {
    this.clear();
    // V4c1: a contour colours from the step on screen (no data until its data is here: SceneInputs.shades). VF-a: the
    // faces sample the colormap per fragment from per-vertex ramp coordinates (a `uv` attribute and the colormap texture
    // as `map`); the group and role colours stay vertex colours.
    const shades = s.visibility.colourBy === "contour" ? x.shades : null;
    let faces: THREE.Mesh | null = null, slab: Slab | null = null;
    // The positions drawn are the deformed ones when the deformed shape shows, copied out: they are written in place later.
    const tri = gatherInto(full.tri, drawn.triMap, 9);
    if (tri.length) {
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(tri, 3));
      if (shades) g.setAttribute("uv", new THREE.BufferAttribute(rampUv(shades.colours.triU), 2));
      else {
        const src = colourSource(s, info, blobs);
        g.setAttribute("color", new THREE.BufferAttribute(colours(src.legend, src.tri, drawn.triMap, 3, x.theme), 3));
      }
      g.computeVertexNormals();
      const m = new THREE.MeshStandardMaterial({
        vertexColors: !shades,
        map: shades ? colormapTexture(shades.colours.cmap) : null,
        side: THREE.DoubleSide,
        flatShading: true,
        roughness: 0.75,
        metalness: 0.0,
        polygonOffset: true,
        polygonOffsetFactor: 1,
        polygonOffsetUnits: 1,
      });
      faces = new THREE.Mesh(g, m);
      faces.name = "faces";
      this.root.add(faces);
      if (s.visibility.extrudeFrames && info.shellThickness) slab = this.buildSlab(s, blobs, x, info, drawn, faces);
    }
    this.built = { from, faces, slab };
    this.movedTo = full;
    this.shaded = shades;
  }

  /**
   * The thickness slab of the drawn shell and membrane faces, from the faces as drawn (deformed while the deformed shape
   * shows). Its colours are the faces' own, copied corner by corner, so a contour, a group or a role colouring reads the
   * same on the slab. The mid-surface faces stay drawn inside it.
   */
  private buildSlab(s: State, blobs: BlobStore, x: SceneInputs, info: MeshInfo, drawn: SceneDrawn, faces: THREE.Mesh): Slab | null {
    const fg = faces.geometry;
    const pos = fg.getAttribute("position").array as Float32Array;
    const vn = blobs.get(info.vertexNodes.tri) as Float64Array;
    // The outline edges drawn on the faces, by their node tags: the slab draws them on its top and bottom faces.
    const edgeNodes = blobs.get(info.vertexNodes.edge) as Float64Array;
    const edgeMap = drawnMaps(info, blobs, drawn, false).edgeMap ?? new Int32Array(0);
    const outlineTags = new Float64Array(2 * edgeMap.length);
    edgeMap.forEach((e, i) => {
      outlineTags[2 * i] = edgeNodes[2 * e]!;
      outlineTags[2 * i + 1] = edgeNodes[2 * e + 1]!;
    });
    const thick = blobs.f32(info.shellThickness!.tri);
    const cornerTags = new Float64Array(3 * drawn.triMap.length);
    const drawnThick = new Float32Array(drawn.triMap.length);
    drawn.triMap.forEach((t, d) => {
      drawnThick[d] = thick[t]!;
      for (let k = 0; k < 3; k++) cornerTags[3 * d + k] = vn[3 * t + k]!;
    });
    const topo = slabTopology(pos, cornerTags, drawnThick, outlineTags);
    if (!topo) return null;
    const g = new THREE.BufferGeometry();
    const normals = cornerNormals(topo, pos);
    g.setAttribute("position", new THREE.BufferAttribute(slabPositions(topo, pos, undefined, normals), 3));
    const uv = fg.getAttribute("uv");
    const colour = fg.getAttribute("color");
    if (uv) g.setAttribute("uv", new THREE.BufferAttribute(slabAttribute(topo, uv.array as Float32Array, 2), 2));
    if (colour) g.setAttribute("color", new THREE.BufferAttribute(slabAttribute(topo, colour.array as Float32Array, 3), 3));
    g.computeVertexNormals();
    const fm = faces.material as THREE.MeshStandardMaterial;
    // No polygon offset: the mid-surface faces (offset back) never show through a face of the slab.
    const mesh = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ vertexColors: fm.vertexColors, map: fm.map, side: THREE.DoubleSide, flatShading: true, roughness: 0.75, metalness: 0.0 }));
    mesh.name = "shellSlab";
    this.root.add(mesh);
    let rims: THREE.LineSegments | null = null;
    if (topo.lineSrc.length) {
      const eg = new THREE.BufferGeometry();
      eg.setAttribute("position", new THREE.BufferAttribute(slabLinePositions(topo, pos, undefined, normals), 3));
      rims = new THREE.LineSegments(eg, new THREE.LineBasicMaterial({ color: edgeColour(s.visibility.colourBy, x.theme), transparent: true, opacity: edgeOpacity(x.theme) }));
      rims.name = "shellSlabEdges";
      this.root.add(rims);
    }
    return { mesh, rims, topo };
  }

  /** The faces, then the slab and its rims from them, written in place at `full` (uploaded only where a vertex moved). */
  private move(drawn: SceneDrawn, full: FullPositions): void {
    this.movedTo = full;
    const { faces, slab } = this.built!;
    if (!faces) return;
    const a = faces.geometry.getAttribute("position") as THREE.BufferAttribute;
    const version = a.version;
    writePositions(faces, null, full, drawn);
    if (!slab || a.version === version) return;
    const pos = a.array as Float32Array;
    const normals = cornerNormals(slab.topo, pos);
    const sa = slab.mesh.geometry.getAttribute("position") as THREE.BufferAttribute;
    slabPositions(slab.topo, pos, sa.array as Float32Array, normals);
    sa.needsUpdate = true;
    slab.mesh.geometry.computeVertexNormals();
    slab.mesh.geometry.computeBoundingBox();
    slab.mesh.geometry.computeBoundingSphere();
    if (slab.rims) {
      const ra = slab.rims.geometry.getAttribute("position") as THREE.BufferAttribute;
      slabLinePositions(slab.topo, pos, ra.array as Float32Array, normals);
      ra.needsUpdate = true;
      slab.rims.geometry.computeBoundingSphere();
    }
  }

  /** The faces' and the slab's ramp coordinates for `shades`, in place (a contour step: no rebuild). */
  private recolour(shades: SceneShades): void {
    const { faces, slab } = this.built!;
    if (faces) setRamp(faces, shades.colours.triU, shades.colours);
    if (slab) setRamp(slab.mesh, slabAttribute(slab.topo, shades.colours.triU, 1), shades.colours);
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

/** The outline edges of the drawn faces. */
export class EdgesLayer {
  readonly root = new THREE.Group();
  private built: { from: readonly unknown[]; edges: THREE.LineSegments | null; map: Int32Array | null } | null = null;
  /** the positions the edges were last written with */
  private movedTo: FullPositions | null = null;

  constructor() {
    this.root.visible = false;
  }

  /**
   * Built from the drawn set and the theme (and whether the model is coloured by role, which draws them in the role
   * edge colour); kept while those are. A step, a scale or the deformed shape moves them in place. Shown while the edges
   * switch is on and the surfaces are (opacity above 0); dimmed with the selection.
   */
  sync(s: State, blobs: BlobStore, x: SceneInputs): void {
    const info = s.mesh, drawn = x.drawn, full = x.positions;
    if (!info || !drawn || !full) {
      this.clear();
      this.root.visible = false;
      return;
    }
    const byRole = s.visibility.colourBy === "role";
    const from = [info, drawn, x.theme, byRole];
    if (!this.built || from.some((v, i) => v !== this.built!.from[i])) {
      this.clear();
      // The drawn edges are a copy of the drawn (possibly deformed) positions, moved in place with the faces (V4d).
      const map = drawnMaps(info, blobs, drawn, false).edgeMap;
      const edge = map ? gatherInto(full.edge, map, 6) : new Float32Array(0);
      let edges: THREE.LineSegments | null = null;
      if (edge.length) {
        const g = new THREE.BufferGeometry();
        g.setAttribute("position", new THREE.BufferAttribute(edge, 3));
        edges = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: edgeColour(s.visibility.colourBy, x.theme), transparent: true, opacity: edgeOpacity(x.theme) }));
        edges.name = "edges";
        this.root.add(edges);
      }
      this.built = { from, edges, map };
      this.movedTo = full;
    } else if (this.movedTo !== full) {
      this.movedTo = full;
      const { edges, map } = this.built;
      if (edges && map) writePositions(null, null, full, drawn, { object: edges, map });
    }
    const { edges } = this.built!;
    if (edges) {
      edges.visible = edgesShown(s.visibility.edges, full, s.visibility.opacity);
      (edges.material as THREE.LineBasicMaterial).opacity = selectionDims(s) ? DIM_EDGE_OPACITY : edgeOpacity(x.theme);
    }
    this.root.visible = s.phase.at?.kind !== "geometry";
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
