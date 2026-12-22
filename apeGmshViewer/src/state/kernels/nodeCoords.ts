// The node-coordinates kernel (ADR 0145 D1): every node at its undeformed position, then the drawn vertices and the
// undrawn nodes at their drawn (deformed while the deformed shape shows) positions. Pure. Its importers are pinned by
// the `kernel-importers` rule of .dependency-cruiser.cjs.

import type { BlobStore } from "../blobs.ts";
import type { State } from "../types.ts";

/** Where the model is drawn now (renderer/deform.ts `overlayInputs`, from the viewport's SceneInputs.positions). */
export interface NodeCoordsOptions {
  /** Optional deformed node coordinates (`nodeId -> [x, y, z]`) when `s.deform.on` is active. */
  readonly deformedNodeCoords?: ReadonlyMap<number, readonly [number, number, number]>;
  /** Optional drawn line segment positions (6 floats per segment, deformed when `s.deform.on` is active). */
  readonly drawnLinePositions?: Float32Array;
  /** Optional drawn triangle positions (9 floats per triangle, deformed when `s.deform.on` is active). */
  readonly drawnTriPositions?: Float32Array;
}

/** Every node's coordinates as the overlays place on them: `opts` carries the drawn (possibly deformed) positions. */
export function buildNodeCoordsMap(
  s: State,
  blobs: BlobStore,
  opts?: NodeCoordsOptions,
): Map<number, [number, number, number]> {
  const out = new Map<number, [number, number, number]>();
  const mesh = s.mesh;
  if (!mesh) return out;

  if (mesh.nodes && blobs.has(mesh.nodes.ids) && blobs.has(mesh.nodes.xyz)) {
    const ids = blobs.get(mesh.nodes.ids) as Float64Array;
    const xyz = blobs.get(mesh.nodes.xyz) as Float64Array;
    for (let i = 0; i < ids.length; i++) {
      const id = ids[i]!;
      out.set(id, [xyz[i * 3]!, xyz[i * 3 + 1]!, xyz[i * 3 + 2]!]);
    }
  }

  // Also index drawn vertex nodes (covers synthetic test meshes without `mesh.nodes` and deformed vertex positions)
  const linePos = opts?.drawnLinePositions ?? (blobs.has(mesh.linePositions) ? blobs.f32(mesh.linePositions) : null);
  if (linePos && blobs.has(mesh.vertexNodes.line)) {
    const vNodes = blobs.get(mesh.vertexNodes.line) as Float64Array;
    const nVerts = Math.min(vNodes.length, Math.floor(linePos.length / 3));
    for (let i = 0; i < nVerts; i++) {
      const nid = vNodes[i]!;
      if (opts?.drawnLinePositions || !out.has(nid)) {
        out.set(nid, [linePos[i * 3]!, linePos[i * 3 + 1]!, linePos[i * 3 + 2]!]);
      }
    }
  }
  const triPos = opts?.drawnTriPositions ?? (blobs.has(mesh.triPositions) ? blobs.f32(mesh.triPositions) : null);
  if (triPos && blobs.has(mesh.vertexNodes.tri)) {
    const vNodes = blobs.get(mesh.vertexNodes.tri) as Float64Array;
    const nVerts = Math.min(vNodes.length, Math.floor(triPos.length / 3));
    for (let i = 0; i < nVerts; i++) {
      const nid = vNodes[i]!;
      if (opts?.drawnTriPositions || !out.has(nid)) {
        out.set(nid, [triPos[i * 3]!, triPos[i * 3 + 1]!, triPos[i * 3 + 2]!]);
      }
    }
  }

  if (opts?.deformedNodeCoords) {
    for (const [nid, xyz] of opts.deformedNodeCoords) {
      out.set(nid, [xyz[0], xyz[1], xyz[2]]);
    }
  }
  return out;
}
