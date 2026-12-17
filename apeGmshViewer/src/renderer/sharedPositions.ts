// A geometry over another object's position buffer: the selection's fill and the pick image draw the mesh's faces
// from the faces' own attribute, so they follow the deformed shape without a copy.
//
// three deletes the GPU buffer of every attribute a disposed geometry holds (WebGLGeometries `onGeometryDispose`),
// whoever else draws from it. The faces' vertex array then keeps the deleted buffer, and the next
// `needsUpdate` fills a new one the faces never read: they stay at the old scale or step while the lines, the caps
// and the picks move. So a borrower lets go of the attribute before three sees the dispose.

import * as THREE from "three";

/** A geometry that draws from `positions`, which another geometry owns: disposing it leaves that buffer alone. */
export function borrowPositions(positions: THREE.BufferAttribute): THREE.BufferGeometry {
  const g = new THREE.BufferGeometry().setAttribute("position", positions);
  // Listeners run in order of registration, and three adds its own at the first draw: this one is first.
  g.addEventListener("dispose", () => void g.deleteAttribute("position"));
  return g;
}
