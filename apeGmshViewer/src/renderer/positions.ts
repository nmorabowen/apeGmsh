// ADR 0145 D1 (S2): the deformed positions the state asks for, from the effects' displacement. Only the viewport's
// SceneInputs derivation (./sceneInputs.ts) computes them; everything else reads SceneInputs.positions. The
// dependency-cruiser rule `positions-importers` pins this module's importers (basePositions, the undeformed mesh,
// stays in ./deform.ts).

import type { DisplacementData } from "../effects.ts";
import type { BlobStore } from "../state/blobs.ts";
import { collapseZeroLength, deformedPositions } from "../state/kernels/deform.ts";
import { deformView } from "../state/selectors.ts";
import type { MeshInfo, State } from "../state/types.ts";
import { basePositions, type FullPositions } from "./deform.ts";

/**
 * The positions the state asks for: deformed by the effects' displacement of
 * the step shown when it is here, the undeformed mesh when the deformed
 * shape is off or cannot be drawn, or `null` to keep what is drawn (the
 * step's displacement is still on its way: a scrub never flashes the base).
 */
export function positionsFor(s: State, info: MeshInfo, blobs: BlobStore, disp: DisplacementData | null, current: FullPositions | null): FullPositions | null {
  const v = deformView(s);
  if (v.state !== "loading" && v.state !== "ready" && v.state !== "partial") return current?.key === "base" ? current : basePositions(info, blobs);
  if (!disp || disp.key !== v.keys.disp) return current;
  const key = `${disp.key}|scale ${v.scale}`;
  if (current?.key === key) return current;
  return deformFull(basePositions(info, blobs), disp, v.scale, key);
}

/**
 * The deformed positions of every segment, triangle and outline edge: each
 * vertex moved by the displacement of its own node (the effects computed it
 * per vertex through the vertex node ids), never by a node found at its
 * position, so coincident nodes move apart.
 */
export function deformFull(base: FullPositions, disp: DisplacementData, scale: number, key: string): FullPositions {
  return {
    // #3138: a zero-length segment (a zeroLength spring) stays zero-length, as it draws undeformed.
    line: collapseZeroLength(base.line, deformedPositions(base.line, disp.line.d, scale)),
    tri: deformedPositions(base.tri, disp.tri.d, scale),
    edge: deformedPositions(base.edge, disp.edge.d, scale),
    ...(base.clearLine ? { clearLine: collapseZeroLength(base.clearLine, deformedPositions(base.clearLine, disp.line.d, scale)) } : {}),
    ...(base.frameTri && disp.frameTri ? { frameTri: deformedPositions(base.frameTri, disp.frameTri.d, scale) } : {}),
    ...(base.frameEdge && disp.frameEdge ? { frameEdge: deformedPositions(base.frameEdge, disp.frameEdge.d, scale) } : {}),
    ...(base.offsetLine && disp.offsetLine ? { offsetLine: deformedPositions(base.offsetLine, disp.offsetLine.d, scale) } : {}),
    ...(base.offsetJoint && disp.offsetJoint ? { offsetJoint: deformedPositions(base.offsetJoint, disp.offsetJoint.d, scale) } : {}),
    key,
    disp,
    scale,
  };
}
