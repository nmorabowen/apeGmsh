// Beam local-axis resolution (`vecxz`, `geomTransf`, joint offsets) for the
// line-diagram builders. Split from `lineDiagram.ts` (VR4-d); never imports it.

import { ELEMENT_SYNTAX } from "../chain/signatures.ts";
import type { Param } from "../model/types.ts";
import type { Decl, DeclPath } from "./types.ts";

// -- local axes & orientation math --------------------------------------------

const VERTICAL_COS_THRESHOLD = 0.99;

/**
 * Default OpenSees-style `vecxz` reference vector for a unit beam chord `xLocal`
 * (`src/apeGmsh/viewers/diagrams/_beam_geometry.py::default_vecxz`):
 * - non-vertical (`|dot(xLocal, +Z)| <= 0.99`): `[0, 0, 1]`
 * - vertical (`|dot(xLocal, +Z)| > 0.99`): `[1, 0, 0]`
 */
export function defaultVecxz(xLocal: readonly [number, number, number]): [number, number, number] {
  return Math.abs(xLocal[2]) > VERTICAL_COS_THRESHOLD ? [1, 0, 0] : [0, 0, 1];
}

/**
 * Compute right-handed local axes `(xLocal, yLocal, zLocal)` from unit chord
 * `xLocal` and reference vector `vecxz` via Gram-Schmidt orthogonalization
 * (`src/apeGmsh/viewers/diagrams/_beam_geometry.py::compute_beam_local_axes`).
 *
 * `zLocal = normalize(vecxz - (vecxz . xLocal) xLocal)`
 * `yLocal = normalize(zLocal x xLocal)`
 *
 * Returns `null` when the frame is degenerate (`vecxz` parallel to the chord,
 * zero or non-finite). The caller decides whether a substitute frame is
 * acceptable: a 3-D bending frame is never guessed (#2473).
 */
export function beamLocalAxes(
  xLocal: readonly [number, number, number],
  vecxz: readonly [number, number, number],
): {
  xLocal: [number, number, number];
  yLocal: [number, number, number];
  zLocal: [number, number, number];
} | null {
  const [xx, xy, xz] = xLocal;
  const [vx, vy, vz] = vecxz;
  const dot = vx * xx + vy * xy + vz * xz;
  const zx = vx - dot * xx;
  const zy = vy - dot * xy;
  const zz = vz - dot * xz;
  const zNorm = Math.hypot(zx, zy, zz);
  if (!Number.isFinite(zNorm) || zNorm < 1e-6) return null;
  const zLocal: [number, number, number] = [zx / zNorm, zy / zNorm, zz / zNorm];
  // yLocal = zLocal x xLocal
  const yx = zLocal[1] * xz - zLocal[2] * xy;
  const yy = zLocal[2] * xx - zLocal[0] * xz;
  const yz = zLocal[0] * xy - zLocal[1] * xx;
  const yNorm = Math.hypot(yx, yy, yz) || 1;
  const yLocal: [number, number, number] = [yx / yNorm, yy / yNorm, yz / yNorm];
  return { xLocal: [xx, xy, xz], yLocal, zLocal };
}

/**
 * Screen-plane extrusion direction perpendicular to `xLocal` and `cameraViewDir`:
 * `d = normalize(xLocal x cameraViewDir)`.
 */
export function screenExtrusionDirection(
  xLocal: readonly [number, number, number],
  cameraViewDir: readonly [number, number, number] = [0, 0, -1],
): [number, number, number] {
  const [xx, xy, xz] = xLocal;
  const [vx, vy, vz] = cameraViewDir;
  let px = xy * vz - xz * vy;
  let py = xz * vx - xx * vz;
  let pz = xx * vy - xy * vx;
  let norm = Math.hypot(px, py, pz);
  if (!Number.isFinite(norm) || norm < 1e-6) {
    const fb = defaultVecxz(xLocal);
    px = xy * fb[2] - xz * fb[1];
    py = xz * fb[0] - xx * fb[2];
    pz = xx * fb[1] - xy * fb[0];
    norm = Math.hypot(px, py, pz) || 1;
  }
  return [px / norm, py / norm, pz / norm];
}

// -- model.h5 transform vecxz extraction from State.decls ---------------------

const BRACKET_TRIPLE_RE = /\[\s*([^\[\],;\s]+)\s*,\s*([^\[\],;\s]+)\s*,\s*([^\[\],;\s]+)\s*\]/g;
const BRACKET_NUMS_RE = /[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?/g;

/**
 * Extract `(emittedTag, vecxz)` pairs from a `geomTransf` `Decl` in `State.decls`
 * (`decl.vecxz`, or `per_element_vecxz` and `per_element_emitted_tag` fields, or 3-D `params`).
 * Returns `[]` for a 2-D transform (`per_element_vecxz` is `"empty (no values)"`).
 */
export function declTransformVecxz(decl: Decl): { tag: number; vecxz: [number, number, number] }[] {
  if (decl.kind !== "geomTransf") return [];
  if (decl.vecxz !== undefined) {
    return decl.vecxz.map((p) => ({
      tag: p.tag,
      vecxz: [p.vecxz[0], p.vecxz[1], p.vecxz[2]],
    }));
  }
  const vecField = decl.fields.find((f) => f.label === "per_element_vecxz");
  if (vecField !== undefined) {
    if (vecField.value.startsWith("empty")) return [];
    const triples: [number, number, number][] = [];
    for (const m of vecField.value.matchAll(BRACKET_TRIPLE_RE)) {
      const vx = Number(m[1]);
      const vy = Number(m[2]);
      const vz = Number(m[3]);
      if (Number.isFinite(vx) && Number.isFinite(vy) && Number.isFinite(vz)) {
        triples.push([vx, vy, vz]);
      }
    }
    if (triples.length === 0) return [];
    const tagField = decl.fields.find((f) => f.label === "per_element_emitted_tag");
    const tags: number[] = [];
    if (tagField && !tagField.value.startsWith("empty")) {
      for (const m of tagField.value.matchAll(BRACKET_NUMS_RE)) {
        const t = Number(m[0]);
        if (Number.isInteger(t)) tags.push(t);
      }
    }
    if (tags.length === 0 && decl.tag !== null) tags.push(decl.tag);
    const n = Math.min(triples.length, tags.length);
    const out: { tag: number; vecxz: [number, number, number] }[] = [];
    for (let i = 0; i < n; i++) {
      out.push({ tag: tags[i]!, vecxz: triples[i]! });
    }
    return out;
  }
  if (
    (decl.params.length === 3 ||
      decl.params.length === 9 ||
      (decl.params.length === 10 && decl.params[3] === "-jntOffset")) &&
    typeof decl.params[0] === "number" &&
    typeof decl.params[1] === "number" &&
    typeof decl.params[2] === "number" &&
    Number.isFinite(decl.params[0]) &&
    Number.isFinite(decl.params[1]) &&
    Number.isFinite(decl.params[2]) &&
    decl.tag !== null
  ) {
    return [{ tag: decl.tag, vecxz: [decl.params[0], decl.params[1], decl.params[2]] }];
  }
  return [];
}

/**
 * Extract candidate `geomTransf` integer tags from an element declaration's
 * `metas`: when `ELEMENT_SYNTAX[m.type]` decodes the element, only the decoded
 * `geomTransf` slot is returned (preventing `secTag` or `matTag` from colliding
 * with a transform tag). An element type not in `ELEMENT_SYNTAX`, or one whose
 * args the decoder refuses, yields no candidate: any integer arg (a node tag, a
 * material tag) could equal a transform tag, so none is guessed (#2473).
 */
function candidateElementTransfTags(elementDecl: Decl): number[] {
  const out: number[] = [];
  for (const m of elementDecl.element?.metas ?? []) {
    const decoder = ELEMENT_SYNTAX[m.type];
    if (decoder) {
      const dec = decoder(m.args as Param[]);
      if (!("reason" in dec)) {
        for (const s of dec.slots) {
          if (s.family === "geomTransf") {
            const tag = m.args[s.slot];
            if (typeof tag === "number" && Number.isInteger(tag)) out.push(tag);
          }
        }
      }
    }
  }
  return out;
}

/**
 * Resolve a 1-D element declaration's `vecxz` `(3,)` from `State.decls` (via its
 * `transfTag` reference or emitted transform tag). Returns `null` when the
 * element has no 3-D transform `vecxz`.
 */
export function elementTransformVecxzFromState(
  decls: Readonly<Record<DeclPath, Decl>>,
  elementDecl: Decl,
  explicitByTag?: ReadonlyMap<number, readonly [number, number, number]>,
): [number, number, number] | null {
  const transfTags = candidateElementTransfTags(elementDecl);
  const transfPath = elementDecl.refs?.["transfTag"];
  if (transfPath) {
    const transfDecl = decls[transfPath];
    if (transfDecl) {
      const pairs = declTransformVecxz(transfDecl);
      if (pairs.length === 1) return pairs[0]!.vecxz;
      if (pairs.length > 1) {
        for (const tag of transfTags) {
          const byArg = pairs.find((p) => p.tag === tag);
          if (byArg) return byArg.vecxz;
        }
        if (transfDecl.tag !== null) {
          const hit = pairs.find((p) => p.tag === transfDecl.tag);
          if (hit) return hit.vecxz;
        }
      }
    }
  }
  if (explicitByTag) {
    for (const tag of transfTags) {
      const v = explicitByTag.get(tag);
      if (v) return [v[0], v[1], v[2]];
    }
    const transfPathDecl = transfPath ? decls[transfPath] : undefined;
    if (transfPathDecl?.tag !== null && transfPathDecl?.tag !== undefined) {
      const v = explicitByTag.get(transfPathDecl.tag);
      if (v) return [v[0], v[1], v[2]];
    }
  }
  if (!transfPath && transfTags.length > 0) {
    // Fan-out `geomTransf` models carry no `refs.transfTag` (#2142): match the
    // decoded transform tag across every transform, but only when exactly one
    // vecxz answers. Two transforms that claim the tag with different vecxz are
    // ambiguous, and the beam is left unframed (#2473).
    let found: [number, number, number] | null = null;
    for (const d of Object.values(decls)) {
      if (d.kind !== "geomTransf") continue;
      for (const p of declTransformVecxz(d)) {
        if (!transfTags.includes(p.tag)) continue;
        if (found && (found[0] !== p.vecxz[0] || found[1] !== p.vecxz[1] || found[2] !== p.vecxz[2])) return null;
        found = p.vecxz;
      }
    }
    return found;
  }
  return null;
}

export interface ElementJointOffset {
  readonly dI: readonly [number, number, number];
  readonly dJ: readonly [number, number, number];
}

/** Collect emitted `transfTag -> (dI, dJ)` joint offsets across all `geomTransf` declarations. */
export function collectTransformJntOffsets(
  decls: Readonly<Record<DeclPath, Decl>>,
): Map<number, ElementJointOffset> {
  const out = new Map<number, ElementJointOffset>();
  for (const d of Object.values(decls)) {
    if (d.kind !== "geomTransf" || !d.jntOffset) continue;
    for (const row of d.jntOffset) {
      out.set(row.tag, {
        dI: [row.dI[0], row.dI[1], row.dI[2]],
        dJ: [row.dJ[0], row.dJ[1], row.dJ[2]],
      });
    }
  }
  return out;
}

/**
 * Resolve the effective global joint-offset vectors `(dI, dJ)` for a 1-D
 * OpenSees element meta row given its nodal endpoints `pI` and `pJ`.
 * Combines `geomTransf -jntOffset` with `LadrunoIMKBeam -endZones dI dJ`.
 */
export function resolveElementJointOffset(
  metaType: string,
  args: readonly Param[],
  pI: readonly [number, number, number],
  pJ: readonly [number, number, number],
  jntByTransfTag: ReadonlyMap<number, ElementJointOffset>,
): ElementJointOffset | null {
  let dIx = 0, dIy = 0, dIz = 0;
  let dJx = 0, dJy = 0, dJz = 0;
  let any = false;

  const dec = ELEMENT_SYNTAX[metaType]?.(args as Param[]);
  if (dec && "slots" in dec) {
    const tSlot = dec.slots.find((s) => s.family === "geomTransf");
    const tTag = tSlot ? args[tSlot.slot] : undefined;
    if (typeof tTag === "number" && Number.isInteger(tTag)) {
      const jnt = jntByTransfTag.get(tTag);
      if (jnt) {
        dIx += jnt.dI[0];
        dIy += jnt.dI[1];
        dIz += jnt.dI[2];
        dJx += jnt.dJ[0];
        dJy += jnt.dJ[1];
        dJz += jnt.dJ[2];
        any = true;
      }
    }
  }

  if (
    metaType === "LadrunoIMKBeam" ||
    metaType === "LadrunoDispBeamColumn" ||
    metaType === "LadrunoForceBeamColumn"
  ) {
    let ezI = 0;
    let ezJ = 0;
    const ezIdx = args.indexOf("-endZones");
    if (
      ezIdx >= 0 &&
      typeof args[ezIdx + 1] === "number" &&
      typeof args[ezIdx + 2] === "number" &&
      Number.isFinite(args[ezIdx + 1]) &&
      Number.isFinite(args[ezIdx + 2])
    ) {
      ezI = args[ezIdx + 1] as number;
      ezJ = args[ezIdx + 2] as number;
    } else {
      const iIdx = args.indexOf("-endZoneI");
      const jIdx = args.indexOf("-endZoneJ");
      if (iIdx >= 0 && typeof args[iIdx + 1] === "number" && Number.isFinite(args[iIdx + 1])) {
        ezI = args[iIdx + 1] as number;
      }
      if (jIdx >= 0 && typeof args[jIdx + 1] === "number" && Number.isFinite(args[jIdx + 1])) {
        ezJ = args[jIdx + 1] as number;
      }
    }
    if (ezI > 0 || ezJ > 0) {
      const vx = pJ[0] + dJx - (pI[0] + dIx);
      const vy = pJ[1] + dJy - (pI[1] + dIy);
      const vz = pJ[2] + dJz - (pI[2] + dIz);
      const L = Math.hypot(vx, vy, vz);
      if (L > 1e-12 && ezI + ezJ < L) {
        const ux = vx / L, uy = vy / L, uz = vz / L;
        dIx += ezI * ux;
        dIy += ezI * uy;
        dIz += ezI * uz;
        dJx -= ezJ * ux;
        dJy -= ezJ * uy;
        dJz -= ezJ * uz;
        any = true;
      }
    }
  }

  if (!any) return null;
  if (Math.hypot(dIx, dIy, dIz) <= 1e-12 && Math.hypot(dJx, dJy, dJz) <= 1e-12) return null;
  return { dI: [dIx, dIy, dIz], dJ: [dJx, dJy, dJz] };
}

