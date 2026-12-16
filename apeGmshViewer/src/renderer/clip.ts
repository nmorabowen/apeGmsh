// The viewport's side of the section planes (V4e1, #1834, ADR 0083 Parts 3
// and 5): three.js clipping planes built from the store's clip slice, put on
// every drawn material, and the pick filter. Since ADR 0143 S1 the planes are
// the half-spaces of every active cut (state/clip.ts `halfSpacesOf`): the
// section planes' and any building cut's, in one array, one budget.
//
// One array of `THREE.Plane` is shared by every material in the scene. It is
// stamped on before every render (`beforeRender`), over the whole scene, not
// when the planes change: an object created after a plane exists (a stage
// change, a re-read, the ghost toggled, a new selection outline, a contour
// rebuild) is cut from its first frame, with no creation site to remember
// (ADR 0083 C-REBUILD and C-SUBSTRATE, which needed a stamp at every creation
// site in the Qt viewer). The planes move in place, so a plane change costs no
// re-stamp; three.js recompiles a material's program only when the number of
// planes changes. HTML chrome (the legend, the panels) is not in the scene and
// is never cut; the halo's ring pass is its own scene, so it rings only what
// the cut kept (its mask is the outline, cut).
//
// three.js does not cut raycasts, so a pick is filtered here: a hit on the
// discarded side of any active plane is a miss (C-PICK). Picking through the
// hole onto geometry behind it is not attempted (ADR 0083 open question 3).

import * as THREE from "three";
import type { BlobStore } from "../state/blobs.ts";
import { boxOf, capHalfSpacesOf, halfSpacesOf, isClipped, type Box, type HalfSpace } from "../state/clip.ts";
import type { ClipState, MeshInfo } from "../state/types.ts";
import { basePositions, type FullPositions } from "./deform.ts";

/** The clip planes of the viewport, shared by every drawn material. */
export class SectionClip {
  /** The one array every drawn material's `clippingPlanes` is (moved in place on a plane change). */
  readonly planes: THREE.Plane[] = [];
  /**
   * ADR 0143 S4 (review of #3396): the section planes alone, without any
   * building cut's half-spaces: the array a building view's own datums (the
   * overlay's grid and level lines, renderer/buildingOverlay.ts) are cut by,
   * so the view's cut never removes them and a user's plane still does.
   */
  readonly userPlanes: THREE.Plane[] = [];
  private cuts: HalfSpace[] = [];
  private userCuts: HalfSpace[] = [];
  private key = "";

  /** Follow the store's clip slice; true when the cut changed (the viewport renders again). */
  sync(clip: ClipState): boolean {
    const cuts = halfSpacesOf(clip);
    const userCuts = capHalfSpacesOf(clip).capped;
    const key = JSON.stringify([cuts, userCuts]);
    if (key === this.key) return false;
    this.key = key;
    this.cuts = cuts;
    this.userCuts = userCuts;
    place(this.planes, cuts);
    place(this.userPlanes, userCuts);
    return true;
  }

  /** How many planes cut now. */
  get count(): number {
    return this.cuts.length;
  }

  /**
   * Put the planes on every material under `root`, every frame: what was
   * created since the last frame is cut from its first one. Returns the
   * number of materials it newly stamped. V4e2: a subtree whose root carries
   * `userData.clipExempt` (the plane gizmos, renderer/gizmo.ts) is skipped
   * whole, so no plane ever cuts it. ADR 0143 S4: a subtree whose root carries
   * `userData.clipUserPlanes` (a building view's datums) gets `userPlanes`, so
   * only the section planes cut it.
   */
  beforeRender(root: THREE.Object3D): number {
    let stamped = 0;
    const visit = (o: THREE.Object3D, planes: THREE.Plane[]) => {
      if (o.userData["clipExempt"] === true) return;
      if (o.userData["clipUserPlanes"] === true) planes = this.userPlanes;
      const m = (o as THREE.Mesh).material as THREE.Material | THREE.Material[] | undefined;
      if (m) {
        for (const x of Array.isArray(m) ? m : [m]) {
          if (x.clippingPlanes === planes) continue;
          x.clippingPlanes = planes;
          stamped++;
        }
      }
      for (const c of o.children) visit(c, planes);
    };
    visit(root, this.planes);
    return stamped;
  }

  /** Whether a world point is on the discarded side of a plane that cuts now (`tol`: the on-plane band). */
  clipped(p: THREE.Vector3, tol: number): boolean {
    return this.cuts.length > 0 && isClipped(this.cuts, [p.x, p.y, p.z], tol);
  }

  /** Whether a world point is on the discarded side of a section plane that cuts now, the building cuts aside (`userPlanes`). */
  userClipped(p: THREE.Vector3, tol: number): boolean {
    return this.userCuts.length > 0 && isClipped(this.userCuts, [p.x, p.y, p.z], tol);
  }
}

/** Move `planes` in place onto `cuts` (one THREE.Plane each; the array the materials hold stays the same object). */
function place(planes: THREE.Plane[], cuts: readonly HalfSpace[]): void {
  planes.length = cuts.length;
  cuts.forEach((c, i) => {
    const p = planes[i] ?? new THREE.Plane();
    p.normal.set(c.normal[0], c.normal[1], c.normal[2]);
    p.constant = c.constant;
    planes[i] = p;
  });
}

/**
 * The box the offset slider maps (ADR 0083 Part 4): the reference mesh, the
 * undeformed positions, whatever `full` (the viewport's drawn positions,
 * deformed while the deformed shape shows) draws now. The slider must not
 * jump as the shape deforms or the scale changes; the numeric field beside
 * it is unclamped for the geometry the deformation pushes outside this box.
 */
export function sliderBox(full: FullPositions | null, info: MeshInfo, blobs: BlobStore): Box | null {
  void full; // taken, and ignored, so the choice is explicit where the drawn positions are at hand (test/clip)
  if (BOXES.has(info)) return BOXES.get(info)!;
  const base = basePositions(info, blobs);
  const box = boxOf(base.line, base.tri);
  BOXES.set(info, box);
  return box;
}

/** The reference box per mesh read (a MeshInfo is never mutated; a re-read is a new one). */
const BOXES = new WeakMap<MeshInfo, Box | null>();
