// The Cracks card's layered shells (renderer/cracks.ts `CracksLayer`): `section.fiber.crackPattern` on a LayeredShell
// section records, at each Gauss point and responding (concrete) layer, up to three crack-opening vectors in the
// shell's material frame (e1, e2 in plane, e3 the normal; ASDConcrete3D `getCrackPattern`, via PlateFromPlaneStress).
// Each crack is drawn as a short tick on a face of the shell, along its trace t = e3 x n (n the crack normal in world
// axes), centred at the Gauss point: the first prototype of CRACK_PLOTS_SPEC.md §3.2.
//
// Faces: the outermost concrete layer on each side (layer 0 is on the -e3 side, the last on the +e3 side). The face
// shown red is the one facing the positive global axis the shell's normal is most along (a slab's top, a wall's
// +x or +y side), blue the other (CRACK_PLOTS_SPEC.md §2.3 `want_last`, §3.4 `FACE_COLORS`), so the colour means the
// same side of every panel, whatever its local frame.
//
// The frame is the file's own (`MODEL/LOCAL_AXES`, nmorabowen/OpenSees#1133). An element without one is never drawn
// with a guessed frame: it is counted and named. Pure: tested without a window.

import { CRACK_FACE, hexToRgb } from "../theme/tokens.ts";
import { crackSlotsOf } from "./cracks.ts";
import type { LayerGroup } from "./types.ts";

/** Which faces the ticks are drawn on. */
export type ShellFace = "both" | "plus" | "minus";

/** sRGB 0..1: the face toward the positive axis and the other (theme/tokens.ts `CRACK_FACE`, CRACK_PLOTS_SPEC.md §3.4). */
export const FACE_RGB = { plus: hexToRgb(CRACK_FACE.plus), minus: hexToRgb(CRACK_FACE.minus) } as const;

/** One layer group of the field: its nine crack components, slot-major. */
export interface ShellCrackGroup {
  id: string;
  slots: string[];
}

/** The stage's layered-shell crack field: the groups drawn, the components every one shares, and why a group is not drawn. */
export interface ShellCrackField {
  groups: ShellCrackGroup[];
  components: string[];
  refused: string[];
}

/** The shell crack field of a stage's layer groups; null when no group records a crack pattern. */
export function shellCrackFieldOf(layers: readonly LayerGroup[]): ShellCrackField | null {
  const out: ShellCrackField = { groups: [], components: [], refused: [] };
  for (const g of layers) {
    if (g.refused.length) {
      if (/crack/i.test(g.refused[0]!.component)) out.refused.push(`${g.id}: ${g.refused[0]!.reason}`);
      continue;
    }
    const r = crackSlotsOf(g.components);
    if (r === null) continue;
    if ("partial" in r) {
      out.refused.push(`${g.id}: ${r.partial}`);
      continue;
    }
    if (out.groups.length && r.slots.join(",") !== out.components.join(",")) {
      out.refused.push(`${g.id}: names its crack components ${r.slots[0]}... where ${out.groups[0]!.id} names them ${out.components[0]}...`);
      continue;
    }
    if (!g.elementIds || !g.quaternions || !g.recorded) {
      out.refused.push(`${g.id}: its element rows are not verified as the model's (the file's index space is not stamped)`);
      continue;
    }
    // The crack vectors are in the shell's frame: with none recorded they cannot be placed (never a guessed frame).
    const why = "the file records no frame for them (MODEL/LOCAL_AXES; the fork writes shell frames from nmorabowen/OpenSees#1133)";
    if ((g.unframed ?? 0) >= g.nElements) {
      out.refused.push(`${g.id}: ${why}`);
      continue;
    }
    if ((g.unframed ?? 0) > 0) out.refused.push(`${g.unframed} of the ${g.nElements} elements of ${g.id}: ${why}`);
    out.groups.push({ id: g.id, slots: r.slots });
    if (!out.components.length) out.components = [...r.slots];
  }
  return out.groups.length || out.refused.length ? out : null;
}

/** The rows of the rotation a scalar-first unit quaternion (global to local) stands for: e1, e2, e3 in world axes. */
export function frameRows(w: number, x: number, y: number, z: number): [number[], number[], number[]] {
  // The rotation matrix of the quaternion, row by row (row 2 is reader/ladrunoLocalAxes.ts `quaternionToZRec`).
  return [
    [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
  ];
}

/** Which point is which: each placed Gauss point's group (index into the field's groups), element row and Gauss point. */
export interface ShellPointIndex {
  group: Int32Array;
  element: Int32Array;
  gauss: Int32Array;
}

/** One group's step and frames, as the builder reads them. */
export interface ShellTickGroup {
  /** (E, G, layers read, 9) */
  values: Float64Array;
  /** the responding layers read, in `values` order (main reads the first and the last) */
  layers: readonly number[];
  nLayers: number;
  nGauss: number;
  /** 4 per element */
  quaternions: Float64Array;
  recorded: Uint8Array;
  /** per element; null when not placed */
  thickness: Float64Array | null;
}

export interface ShellTickOptions {
  face: ShellFace;
  /** an opening below this is not drawn (>= 0) */
  minOpening: number;
  /** half a tick's length, in world units */
  halfLength: number;
  /** the hair a tick sits off its face, so it is drawn over it */
  eps: number;
}

export interface ShellTicks {
  /** 2 vertices per tick, 3 floats each */
  positions: Float32Array;
  /** sRGB 0..1, 3 per vertex */
  colours: Float32Array;
  ticks: number;
  /** the Gauss points with a tick */
  points: number;
  /** the Gauss points of elements with no recorded frame (never drawn) */
  unframed: number;
  maxOpening: number;
}

/** What the shells' frames say of each element, which no step changes: computed once per stage (renderer/cracks.ts), never per step. */
export interface ShellFrames {
  /** per group: the frame rows e1, e2, e3 (`frameRows`), 9 per element */
  readonly rows: readonly Float64Array[];
  /** per group and element: 1 when the +e3 (last) layer faces the positive side of the axis the normal is most along */
  readonly lastIsPlus: readonly Uint8Array[];
}

/** The frames of the groups' elements. */
export function shellFramesOf(groups: readonly Pick<ShellTickGroup, "quaternions">[]): ShellFrames {
  const rows: Float64Array[] = [], lastIsPlus: Uint8Array[] = [];
  for (const { quaternions: q } of groups) {
    const nE = q.length / 4;
    const r = new Float64Array(9 * nE), plus = new Uint8Array(nE);
    for (let e = 0; e < nE; e++) {
      const [e1, e2, e3] = frameRows(q[4 * e]!, q[4 * e + 1]!, q[4 * e + 2]!, q[4 * e + 3]!);
      r.set(e1, 9 * e);
      r.set(e2, 9 * e + 3);
      r.set(e3, 9 * e + 6);
      // The global axis the normal is most along; the +e3 layer faces its positive side when e3 points that way.
      const k = [0, 1, 2].reduce((a, b) => (Math.abs(e3[b]!) > Math.abs(e3[a]!) ? b : a), 0);
      plus[e] = e3[k]! > 0 ? 1 : 0;
    }
    rows.push(r);
    lastIsPlus.push(plus);
  }
  return { rows, lastIsPlus };
}

/**
 * The points with a crack recorded on a layer read, in order: the ones a step can draw a tick at, so the only ones it
 * need place (most of a building is not cracked).
 */
export function crackedPoints(points: ShellPointIndex, groups: readonly Pick<ShellTickGroup, "values" | "layers" | "nGauss">[]): Int32Array {
  const n = points.group.length;
  const out = new Int32Array(n);
  let m = 0;
  for (let i = 0; i < n; i++) {
    const g = groups[points.group[i]!]!;
    const width = 9 * g.layers.length, v = g.values;
    for (let k = (points.element[i]! * g.nGauss + points.gauss[i]!) * width, end = k + width; k < end; k++) {
      if (v[k] === 0) continue;
      out[m++] = i;
      break;
    }
  }
  return out.slice(0, m);
}

/** `a`'s values in an array twice as long. */
function doubled(a: Float32Array): Float32Array<ArrayBuffer> {
  const out = new Float32Array(2 * a.length);
  out.set(a);
  return out;
}

/**
 * The ticks of one step: at each placed Gauss point (`base`, deformed or not), on each face asked, one tick per crack
 * with an opening > 0 and >= `minOpening`, along its trace, `halfLength` each way, offset along e3 to its face: t/2 + eps
 * off the mid-surface, where the outer layer is (the face of the slab renderer/shellSlab.ts draws when the shells are
 * extruded); eps alone when the section's thickness is not known. Drawn at the face whether or not the slab is, a
 * tick on the far face stays behind the mid-surface, never through it.
 *
 * With `pick` (`crackedPoints`) only those points are looked at and `base` holds theirs alone, in that order; `frames`
 * are the groups' (`shellFramesOf`), when the caller keeps them.
 */
export function buildShellTicks(
  base: Float32Array,
  points: ShellPointIndex,
  groups: readonly ShellTickGroup[],
  opts: ShellTickOptions,
  frames: ShellFrames = shellFramesOf(groups),
  pick: Int32Array | null = null,
): ShellTicks {
  const n = pick ? pick.length : points.group.length;
  // Room for two ticks a point, doubled when a step has more; trimmed to what was drawn.
  let pos = new Float32Array(12 * n), col = new Float32Array(12 * n);
  let at0 = 0, hits = 0, unframed = 0, maxOpening = 0;
  const h = opts.halfLength;
  for (let o = 0; o < n; o++) {
    const i = pick ? pick[o]! : o;
    const px = base[3 * o]!, py = base[3 * o + 1]!, pz = base[3 * o + 2]!;
    if (!Number.isFinite(px) || !Number.isFinite(py) || !Number.isFinite(pz)) continue;
    const gi = points.group[i]!, e = points.element[i]!;
    const g = groups[gi]!;
    if (!g.recorded[e]) {
      unframed++;
      continue;
    }
    const f = frames.rows[gi]!, r = 9 * e;
    const e3x = f[r + 6]!, e3y = f[r + 7]!, e3z = f[r + 8]!;
    const lastIsPlus = frames.lastIsPlus[gi]![e] === 1;
    const nRead = g.layers.length;
    const lastAt = nRead - 1;
    const half = g.thickness ? g.thickness[e]! / 2 : 0;
    const first = at0;
    // The two faces, plus then minus: which read layer each is, and its side along e3 (+1 for the +e3 layer).
    for (let face = 0; face < 2; face++) {
      if (face === 0 ? opts.face === "minus" : opts.face === "plus" || !(nRead > 1 || opts.face === "minus")) continue;
      const onLast = (face === 0) === lastIsPlus;
      const rgb = face === 0 ? FACE_RGB.plus : FACE_RGB.minus;
      const lift = (onLast ? 1 : -1) * (half + opts.eps);
      const cx = px + lift * e3x, cy = py + lift * e3y, cz = pz + lift * e3z;
      const at = ((e * g.nGauss + points.gauss[i]!) * nRead + (onLast ? lastAt : 0)) * 9;
      for (let j = 0; j < 3; j++) {
        const a = g.values[at + 3 * j]!, b = g.values[at + 3 * j + 1]!, c = g.values[at + 3 * j + 2]!;
        if (a === 0 && b === 0 && c === 0) continue;
        const open = Math.hypot(a, b, c);
        if (!(open > 0) || open < opts.minOpening) continue;
        // The crack normal in world axes, then its trace on the shell surface.
        const nx = (a * f[r]! + b * f[r + 3]! + c * e3x) / open;
        const ny = (a * f[r + 1]! + b * f[r + 4]! + c * e3y) / open;
        const nz = (a * f[r + 2]! + b * f[r + 5]! + c * e3z) / open;
        let tx = e3y * nz - e3z * ny, ty = e3z * nx - e3x * nz, tz = e3x * ny - e3y * nx;
        const tl = Math.hypot(tx, ty, tz);
        if (!(tl > 1e-9)) continue;
        tx /= tl;
        ty /= tl;
        tz /= tl;
        if (at0 === pos.length) [pos, col] = [doubled(pos), doubled(col)];
        pos[at0] = cx - h * tx;
        pos[at0 + 1] = cy - h * ty;
        pos[at0 + 2] = cz - h * tz;
        pos[at0 + 3] = cx + h * tx;
        pos[at0 + 4] = cy + h * ty;
        pos[at0 + 5] = cz + h * tz;
        for (let k = 0; k < 6; k++) col[at0 + k] = rgb[k % 3]!;
        at0 += 6;
        maxOpening = Math.max(maxOpening, open);
      }
    }
    if (at0 > first) hits++;
  }
  return { positions: pos.slice(0, at0), colours: col.slice(0, at0), ticks: at0 / 6, points: hits, unframed, maxOpening };
}
