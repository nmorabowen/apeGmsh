// The Gauss point and beam station markers (`s.gaussPoints`): one round point per point the results stage places
// (state/gaussPoints.ts), at the elements the mesh shows, following the deformed shape. Everything it reads of the
// scene is the viewport's SceneInputs (ADR 0145 S3): the elements shown (`x.drawn.shown`), the beam stations the step
// carries (`x.held.stations`) and where the points are on the deformed shape (`x.points`); it derives none of them.

import * as THREE from "three";
import { dropUnplaced, gaussBasePositions, gaussLayoutOf, type GaussLayout } from "../state/gaussPoints.ts";
import type { BlobStore } from "../state/blobs.ts";
import type { State } from "../state/types.ts";
import { themeTokens, toHexNumber, type ThemeMode } from "../theme/tokens.ts";
import { GAUSS_ORDER, makeNodePoints, setNodeSize } from "./nodes.ts";
import type { SceneInputs, ScenePoints } from "./sceneInputs.ts";
import { boundPoints } from "./vertexBuffers.ts";
import { NODE_SIZE_FALLBACK } from "./viewportPick.ts";

/** What a sync placed, for the Display row: the stage, the points drawn, the groups refused and the notes. */
interface GaussMeasured {
  readonly stage: string;
  readonly count: number;
  readonly refused: GaussLayout["refused"];
  readonly notes: GaussLayout["notes"];
}

export class GaussLayer {
  readonly root = new THREE.Group();
  private points: THREE.Points | null = null;
  /** The layout and its undeformed positions, placed once per stage, drawn set, model, stations and theme. */
  private placed: { deps: unknown[]; layout: GaussLayout | null; base: Float32Array | null } | null = null;
  /** the points (SceneInputs.points: its identity is its version) the markers were last moved to */
  private movedTo: ScenePoints | null = null;

  /** `measured` is set when the points were placed anew. */
  sync(s: State, blobs: BlobStore, x: SceneInputs, theme: ThemeMode, measured: (m: GaussMeasured) => void): void {
    const at = s.phase.at;
    const info = s.mesh;
    if (!(s.gaussPoints.on && at?.kind === "results" && info !== null)) {
      if (this.points) this.points.visible = false;
      this.root.visible = false;
      if (info === null) {
        this.dispose();
        this.placed = null;
      }
      return;
    }
    const { drawn, points: scene } = x;
    if (!drawn || !scene) throw new Error("GaussLayer.sync: a mesh with no SceneInputs.drawn or points");
    const stations = x.held.stations;
    const deps = [s.results, at.stage, info, s.decls, s.sequence, drawn, stations?.key ?? null, theme];
    if (!this.placed || this.placed.deps.length !== deps.length || this.placed.deps.some((d, i) => d !== deps[i])) {
      this.dispose();
      let layout = info.nodes ? gaussLayoutOf(s, blobs, stations, drawn.shown) : null;
      let base = layout && info.nodes ? gaussBasePositions(layout, blobs.get(info.nodes.ids) as Float64Array, blobs.get(info.nodes.xyz) as Float64Array) : null;
      if (layout && base) ({ layout, base } = dropUnplaced(layout, base));
      this.placed = { deps, layout, base };
      this.movedTo = null;
      if (layout && base && layout.count) {
        const t = themeTokens(theme);
        this.points = makeNodePoints(base.slice(), s.gaussPoints.size ?? NODE_SIZE_FALLBACK, toHexNumber(t.accent), toHexNumber(t.bg0));
        this.points.renderOrder = GAUSS_ORDER;
        this.root.add(this.points);
      }
      // The Display row states what was placed and why the rest was not.
      if (layout) measured({ stage: s.results?.stages[at.stage]?.id ?? "", count: layout.count, refused: layout.refused, notes: layout.notes });
    }
    this.root.visible = true;
    const { layout, base } = this.placed;
    if (this.points && layout && base) {
      if (this.movedTo !== scene) {
        this.movedTo = scene;
        const a = this.points.geometry.getAttribute("position") as THREE.BufferAttribute;
        const at = a.array as Float32Array;
        scene.placeInto(layout, base, at);
        a.needsUpdate = true;
        boundPoints(this.points.geometry, at);
      }
      const size = s.gaussPoints.size ?? NODE_SIZE_FALLBACK;
      if (!this.points.visible || (this.points.material as THREE.PointsMaterial).size !== size) {
        this.points.visible = true;
        setNodeSize(this.points, size);
      }
    }
  }

  dispose(): void {
    if (!this.points) return;
    this.root.remove(this.points);
    this.points.geometry.dispose();
    (this.points.material as THREE.Material).dispose();
    this.points = null;
  }
}
