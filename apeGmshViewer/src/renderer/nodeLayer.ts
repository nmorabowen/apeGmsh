// ADR 0145 S8b: the node markers (`s.nodes`) as a registry layer (layers/registry.ts `nodes`): one round point per node
// of what the mesh draws, at the drawn (deformed while it shows) positions. They were built, shown, resized and moved
// inline in viewport.ts, in the same group as the surfaces, by four writers of their own. The layer owns its root and
// every property under it, so each has one state-driven writer, its sync (ADR 0145 D4); what it reads is its spec's:
// a step, a scale or the deformed shape switched replaces SceneInputs.positions alone, an update in place that writes
// the buffer it has. The hover mark that pointer-picks a node (viewportPick.ts) is not this layer: it follows the pointer.

import * as THREE from "three";
import type { BlobStore } from "../state/blobs.ts";
import type { State } from "../state/types.ts";
import { themeTokens, toHexNumber } from "../theme/tokens.ts";
import { makeNodePoints, NODE_ORDER, nodePositions, setNodeSize, uniqueNodeVertices, writeNodePositions, type NodeVertices } from "./nodes.ts";
import type { SceneInputs } from "./sceneInputs.ts";
import type { FullPositions } from "./deform.ts";
import { NODE_SIZE_FALLBACK } from "./viewportPick.ts";

export class NodesLayer {
  readonly root = new THREE.Group();
  /** the markers, with what they were built from (the mesh, the drawn set, the theme) and the vertices they follow; null with none built */
  private built: { from: readonly unknown[]; points: THREE.Points; vertices: NodeVertices } | null = null;
  /** the positions (SceneInputs.positions: its identity is its version) the markers were last moved to */
  private movedTo: FullPositions | null = null;

  constructor() {
    this.root.visible = false;
  }

  /**
   * Built while the markers are on (off, they cost nothing) from the drawn set, and kept while what they were built from
   * is. A step, a scale or the deformed shape moves them in place; the size and the switch only resize and show or hide
   * them. They are hidden on the geometry phase, as the mesh is.
   */
  sync(s: State, blobs: BlobStore, x: SceneInputs): void {
    const info = s.mesh, drawn = x.drawn, full = x.positions;
    const from = [info, drawn, x.theme];
    if (this.built && this.built.from.some((v, i) => v !== from[i])) this.clear();
    if (!s.nodes.on || !info || !drawn || !full) {
      this.root.visible = false;
      return;
    }
    const size = s.nodes.size ?? NODE_SIZE_FALLBACK;
    if (!this.built) {
      const vertices = uniqueNodeVertices(blobs.get(info.vertexNodes.line) as Float64Array, blobs.get(info.vertexNodes.tri) as Float64Array, drawn.lineMap, drawn.triMap);
      const t = themeTokens(x.theme);
      const points = makeNodePoints(nodePositions(vertices, full.line, full.tri), size, toHexNumber(t.text), toHexNumber(t.bg0));
      points.name = "nodePoints";
      points.renderOrder = NODE_ORDER;
      this.root.add(points);
      this.built = { from, points, vertices };
      this.movedTo = full;
    } else {
      const { points, vertices } = this.built;
      if (this.movedTo !== full) {
        this.movedTo = full;
        const a = points.geometry.getAttribute("position") as THREE.BufferAttribute;
        // Uploaded only when a marker moved: the same markers draw no new frame (ADR 0145 D4).
        if (writeNodePositions(vertices, full.line, full.tri, a.array as Float32Array)) {
          a.needsUpdate = true;
          points.geometry.computeBoundingSphere();
        }
      }
      if ((points.material as THREE.PointsMaterial).size !== size) setNodeSize(points, size);
    }
    this.root.visible = s.phase.at?.kind !== "geometry";
  }

  private clear(): void {
    if (this.built) {
      this.root.remove(this.built.points);
      this.built.points.geometry.dispose();
      (this.built.points.material as THREE.Material).dispose();
    }
    this.built = null;
    this.movedTo = null;
  }

  dispose(): void {
    this.clear();
  }
}
