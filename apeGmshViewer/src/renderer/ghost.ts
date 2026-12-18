// ADR 0145 S8a: the deformed shape's two drawings that viewport.ts drew inline, as registry layers
// (layers/registry.ts `ghost` and `missingMarkers`): the reference ghost (the undeformed mesh, faint, behind the
// deformed one) and the markers of the drawn nodes that have no displacement at the step shown. Each layer owns its
// root and every property under it, so each property has one state-driven writer, the layer's sync (ADR 0145 D4; the
// ghost's visibility had two, #3406). What they read is their spec's: a step, a scale or the deformed shape switched
// replaces SceneInputs.positions alone, an update in place.
//
// The ghost composite's per-frame pass (deform.ts `ghostComposite`: the triangle that draws, and its copy of the canvas,
// written as it draws) stays a frame-driven writer outside the scene digest (`userData.frameDriven`, D4).

import * as THREE from "three";
import type { BlobStore } from "../state/blobs.ts";
import type { State } from "../state/types.ts";
import { themeTokens, toHexNumber } from "../theme/tokens.ts";
import { applyGhostVisibility, drawnMaps, ghostObjects, MISSING_CORE, MISSING_PX, missingMarkerPoints } from "./deform.ts";
import type { SceneInputs } from "./sceneInputs.ts";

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

/** The reference ghost of what is drawn (deform.ts `ghostObjects`). */
export class GhostLayer {
  readonly root = new THREE.Group();
  /** what the ghost's objects were built from (the mesh, the drawn set, the extrusion and offsets switches, the theme); null with none built */
  private builtFrom: readonly unknown[] | null = null;

  constructor() {
    this.root.visible = false;
  }

  /**
   * Built while the user asks for the ghost (`deform.ghost`), from the maps the viewport draws by (`drawnMaps`); shown
   * while the deformed shape is drawn (the positions are not the base), off the geometry phase. Its surfaces and
   * outline edges follow the surface opacity and the edges switch (`applyGhostVisibility`). The objects are kept while
   * what they were built from is: a step, a scale, an opacity or the edges switch changes only what is shown.
   */
  sync(s: State, blobs: BlobStore, x: SceneInputs): void {
    const info = s.mesh, drawn = x.drawn, onGeometry = s.phase.at?.kind === "geometry";
    const from = [info, drawn, s.visibility.extrudeFrames, s.visibility.showOffsets, x.theme];
    if (!s.deform.ghost || !info || !drawn) this.clear();
    else if (!this.builtFrom || from.some((v, i) => v !== this.builtFrom![i])) {
      this.clear();
      const m = drawnMaps(info, blobs, drawn, s.visibility.extrudeFrames);
      for (const o of ghostObjects(info, blobs, drawn, m.edgeMap, x.theme, m.frameTriMap, m.frameEdgeMap, m.lineMap, s.visibility.showOffsets)) this.root.add(o);
      this.builtFrom = from;
    }
    const full = x.positions;
    this.root.visible = this.root.children.length > 0 && full !== null && full.key !== "base" && !onGeometry;
    applyGhostVisibility(this.root, s.visibility.edges, full, s.visibility.opacity);
  }

  private clear(): void {
    clearGroup(this.root);
    this.builtFrom = null;
  }

  dispose(): void {
    this.clear();
  }
}

/**
 * The markers of the drawn nodes with no displacement at the step shown (deform.ts `missingMarkerPoints`): a ring in
 * the theme's text colour and a grey core over it, drawn over everything at a fixed pixel size. Both draw one buffer,
 * written in place while it holds them (a step never allocates), and grown when a step marks more nodes.
 */
export class MissingMarkersLayer {
  readonly root = new THREE.Group();
  private points: { ring: THREE.Points; core: THREE.Points } | null = null;

  constructor() {
    this.root.visible = false;
  }

  sync(s: State, blobs: BlobStore, x: SceneInputs): void {
    const onGeometry = s.phase.at?.kind === "geometry";
    // The user turned them off (the Deformed card's markers): nothing is placed, the count stays stated.
    if (!s.deform.markers) {
      this.root.visible = false;
      return;
    }
    const pts = s.mesh && x.drawn && x.positions ? missingMarkerPoints(x.positions, s.mesh, blobs, x.drawn) : [];
    const n = pts.length / 3;
    const ring = toHexNumber(themeTokens(x.theme).text);
    if (n > 0) {
      const p = this.points && (this.points.ring.geometry.getAttribute("position") as THREE.BufferAttribute).count >= n ? this.points : this.make(n);
      const a = p.ring.geometry.getAttribute("position") as THREE.BufferAttribute;
      const at = a.array as Float32Array;
      // Written (and uploaded again) only when a marker moved: the same markers draw no new frame (ADR 0145 D4).
      if (pts.some((v, i) => at[i] !== Math.fround(v))) {
        at.set(pts);
        a.needsUpdate = true;
      }
      p.ring.geometry.setDrawRange(0, n);
      (p.ring.material as THREE.PointsMaterial).color.setHex(ring);
    }
    this.root.visible = n > 0 && !onGeometry;
  }

  /** Points for `n` markers, the ones before released. */
  private make(n: number): { ring: THREE.Points; core: THREE.Points } {
    clearGroup(this.root);
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(3 * n), 3));
    const points = (colour: number, i: number): THREE.Points => {
      const p = new THREE.Points(g, new THREE.PointsMaterial({ color: colour, size: MISSING_PX[i]!, sizeAttenuation: false, depthTest: false }));
      p.renderOrder = 20 + i;
      // The buffer holds more than the markers drawn after a step marked fewer: its bounds are not theirs.
      p.frustumCulled = false;
      this.root.add(p);
      return p;
    };
    const ring = points(0, 0), core = points(MISSING_CORE, 1);
    return (this.points = { ring, core });
  }

  dispose(): void {
    clearGroup(this.root);
    this.points = null;
  }
}
