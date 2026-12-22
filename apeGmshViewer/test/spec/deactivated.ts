// The step `step` with every element of `dead` (fem ids) deactivated, and what the mesh draws for it
// (SceneInputs.drawn, the viewport's own derivation): its elements' fem ids and their nodes.
import { nextSceneInputs, noHeldSources } from "../../src/renderer/sceneInputs.ts";
import type { StepValues } from "../../src/renderer/contour.ts";
import type { BlobStore } from "../../src/state/blobs.ts";
import { meshFemIds } from "../../src/state/contour.ts";
import type { State } from "../../src/state/types.ts";

export function deactivated(s: State, blobs: BlobStore, step: StepValues, dead: (femId: number) => boolean) {
  const mesh = s.mesh!;
  const femIds = meshFemIds(mesh.elements, s.decls);
  const ids = Float64Array.from(femIds).sort();
  const off: StepValues = { ...step, elementActive: { ids, active: Uint8Array.from(ids, (id) => (dead(id) ? 0 : 1)) } };
  const drawn = nextSceneInputs(null, s, blobs, { ...noHeldSources(), step: () => off }).drawn!;
  const nodes = new Set<number>();
  const elements = new Set<number>();
  for (const [map, per, vertices, owner] of [
    [drawn.lineMap, 2, blobs.get(mesh.vertexNodes.line), blobs.i32(mesh.lineElement)],
    [drawn.triMap, 3, blobs.get(mesh.vertexNodes.tri), blobs.i32(mesh.triElement)],
  ] as const) {
    for (const p of map) {
      elements.add(femIds[owner[p]!]!);
      for (let v = 0; v < per; v++) nodes.add(vertices[p * per + v]!);
    }
  }
  return { step: off, nodes, elements };
}
