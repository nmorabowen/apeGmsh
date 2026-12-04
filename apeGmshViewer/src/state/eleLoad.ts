// One decoder for OpenSees `eleLoad` rows (VR1-b, #3161).
//
// The load arrows (`state/loads.ts`) and the span diagrams
// (`state/spanLoads.ts`) both read `/opensees/patterns/<P>/element_loads`:
// one row per `eleLoad` call, its tokens as strings, right-padded with ""
// (`architecture/h5-schema.md`, "`element_loads`: 2-D token table"). Both
// project from the row this module decodes, so they cannot disagree on what
// a row means.
//
// The oracle is OpenSees itself (maintainer decision D1, chain #1283), as the
// Python emitter writes it (`_beam_uniform_args`, opensees/pattern/pattern.py)
// and `_beam_diagrams.py::parse_ele_load_beam_uniform` reads it:
//
// - `-beamUniform` values, OpenSees `OPS_ElementalLoad` (openseespy and the
//   interpreter Tcl) and the classic `TclCommand_addElementalLoad`:
//     2-D: wy | wy wx | wy wx aL | wy wx aL bL | wya wxa aL bL wyb wxb
//     3-D: wy wz | wy wz wx | wy wz wx aL | wy wz wx aL bL | wya wza wxa aL bL wyb wzb wxb
//   A missing `bL` is 1, and a missing end value equals the start value. The
//   8-value 3-D row has one order: OpenSees reads no other (fork probe,
//   PR body). A 3-D row with 1 value is refused by OpenSees, and so here.
//   2-D with 5 values and 3-D with 6 or 7 are refused: the classic Tcl
//   interpreter reads a missing end value as the start value, openseespy as 0.
//   More values than OpenSees reads are refused, never truncated.
// - `-beamPoint`: 2-D `Py xL [Px]`, 3-D `Py Pz xL [Px]`, `0 <= xL <= 1`.
// - Any other type is returned with its values, for a caller to draw or name.
//
// Every refusal carries a reason a notice can show: a row is never dropped,
// and a non-numeric value refuses the row instead of being skipped.

import { ELEMENT_SYNTAX } from "../chain/signatures.ts";
import type { Param } from "../model/types.ts";
import type { Decl, Table } from "./types.ts";

/** The most element tags one `-range a b` may name; a wider range is refused, not expanded. */
export const ELE_LOAD_RANGE_CAP = 100_000;

/** A `-beamUniform` load on `[aL, bL]` (fractions of the length), in the element's local axes. */
export interface EleLoadSegment {
  readonly aL: number;
  readonly bL: number;
  readonly wya: number;
  readonly wyb: number;
  readonly wza: number;
  readonly wzb: number;
  readonly wxa: number;
  readonly wxb: number;
}

/** One decoded `eleLoad` row. `type` is the `-type` token without its leading `-`. */
export type EleLoadRow =
  | {
      readonly kind: "beamUniform";
      readonly eleTags: readonly number[];
      readonly type: "beamUniform";
      /** The token layout OpenSees read the values in, e.g. `"wy wz wx aL bL"`. */
      readonly layout: string;
      readonly values: readonly number[];
      readonly segment: EleLoadSegment;
      /** `true` for the trapezoid forms (2-D 6 values, 3-D 8 values), which carry their own end values. */
      readonly trapezoid: boolean;
    }
  | {
      readonly kind: "beamPoint";
      readonly eleTags: readonly number[];
      readonly type: "beamPoint";
      readonly layout: string;
      readonly values: readonly number[];
      readonly Py: number;
      readonly Pz: number;
      readonly Px: number;
      readonly xL: number;
    }
  | {
      readonly kind: "other";
      readonly eleTags: readonly number[];
      readonly type: string;
      readonly values: readonly number[];
    }
  | {
      readonly kind: "refused";
      readonly eleTags: readonly number[];
      /** The `-type` token without its `-`, or `null` when the row failed before it. */
      readonly type: string | null;
      readonly reason: string;
    };

/** A row's tokens as strings, without the "" padding and null cells. */
function cleanTokens(tokens: readonly unknown[]): string[] {
  const out: string[] = [];
  for (const t of tokens) {
    if (t === null || t === undefined) continue;
    const s = String(t).trim();
    if (s !== "") out.push(s);
  }
  return out;
}

/**
 * The `eleLoad` rows of an `element_loads` table, each its tokens without the
 * "" padding. Handles flat rows and h5wasm's nested 2-D string dataset rows.
 */
export function eleLoadTokenRows(table: Table | undefined | null): string[][] {
  if (!table || table.rows.length === 0) return [];
  const out: string[][] = [];
  for (const row of table.rows) {
    if (!Array.isArray(row) || row.length === 0) continue;
    if (row.every((cell) => Array.isArray(cell))) {
      for (const sub of row) {
        const toks = cleanTokens(sub as readonly unknown[]);
        if (toks.length > 0) out.push(toks);
      }
    } else {
      const toks = cleanTokens(row);
      if (toks.length > 0) out.push(toks);
    }
  }
  return out;
}

/** 2-D `-beamUniform` layouts by value count; `null` where OpenSees refuses or its interpreters disagree. */
const BEAM_UNIFORM_2D: readonly (string | null)[] = [null, "wy", "wy wx", "wy wx aL", "wy wx aL bL", null, "wya wxa aL bL wyb wxb"];
/** 3-D `-beamUniform` layouts by value count. */
const BEAM_UNIFORM_3D: readonly (string | null)[] = [
  null,
  null,
  "wy wz",
  "wy wz wx",
  "wy wz wx aL",
  "wy wz wx aL bL",
  null,
  null,
  "wya wza wxa aL bL wyb wzb wxb",
];

function beamUniformRefusal(ndm: 2 | 3, n: number): string {
  if (ndm === 3 && n === 1) return "3-D beamUniform with 1 value (OpenSees needs wy wz)";
  const max = ndm === 2 ? 6 : 8;
  if (n > max) return `${ndm}-D beamUniform with ${n} values (OpenSees reads ${max} and ignores the rest)`;
  if (n === 0) return `${ndm}-D beamUniform with no value`;
  // 2-D 5, 3-D 6 and 7: OpenSees.exe takes a missing end value as the start value, openseespy as 0.
  return `${ndm}-D beamUniform with ${n} values (OpenSees.exe and openseespy read its missing end values differently)`;
}

function decodeBeamUniform(eleTags: readonly number[], v: readonly number[], ndm: 2 | 3): EleLoadRow {
  const n = v.length;
  const layout = (ndm === 2 ? BEAM_UNIFORM_2D : BEAM_UNIFORM_3D)[n] ?? null;
  if (layout === null) return { kind: "refused", eleTags, type: "beamUniform", reason: beamUniformRefusal(ndm, n) };
  // The layout's named values, with OpenSees' defaults: aL = 0, bL = 1, an end value = its start value.
  const names = layout.split(" ");
  const get = (aliases: readonly string[], fallback: number): number => {
    for (const a of aliases) {
      const k = names.indexOf(a);
      if (k >= 0) return v[k]!;
    }
    return fallback;
  };
  const wya = get(["wy", "wya"], 0);
  const wza = get(["wz", "wza"], 0);
  const wxa = get(["wx", "wxa"], 0);
  const aL = get(["aL"], 0);
  const bL = get(["bL"], 1);
  const segment: EleLoadSegment = { aL, bL, wya, wza, wxa, wyb: get(["wyb"], wya), wzb: get(["wzb"], wza), wxb: get(["wxb"], wxa) };
  if (!(0 <= aL && aL < bL && bL <= 1)) {
    return { kind: "refused", eleTags, type: "beamUniform", reason: `beamUniform span aL=${aL}, bL=${bL} (OpenSees needs 0 <= aL < bL <= 1)` };
  }
  return { kind: "beamUniform", eleTags, type: "beamUniform", layout, values: v, segment, trapezoid: layout.includes("wyb") };
}

function decodeBeamPoint(eleTags: readonly number[], v: readonly number[], ndm: 2 | 3): EleLoadRow {
  const n = v.length;
  const ok = ndm === 2 ? n === 2 || n === 3 : n === 3 || n === 4;
  if (!ok) {
    const want = ndm === 2 ? "Py xL [Px]" : "Py Pz xL [Px]";
    return { kind: "refused", eleTags, type: "beamPoint", reason: `${ndm}-D beamPoint with ${n} values (OpenSees reads ${want})` };
  }
  const [Py, Pz, xL, Px] = ndm === 2 ? [v[0]!, 0, v[1]!, v[2] ?? 0] : [v[0]!, v[1]!, v[2]!, v[3] ?? 0];
  if (!(xL >= 0 && xL <= 1)) {
    return { kind: "refused", eleTags, type: "beamPoint", reason: `beamPoint at xL=${xL} (OpenSees needs 0 <= xL <= 1)` };
  }
  const layout = ndm === 2 ? (n === 2 ? "Py xL" : "Py xL Px") : n === 3 ? "Py Pz xL" : "Py Pz xL Px";
  return { kind: "beamPoint", eleTags, type: "beamPoint", layout, values: v, Py, Pz, Px, xL };
}

/**
 * Decode one `eleLoad` row (`-ele t1 t2 ... | -range a b`, then `-type <kind> <values>`)
 * in a model of `ndm` dimensions. Never throws: a row the viewer cannot read
 * comes back `refused`, with the element tags it named and the reason.
 */
export function decodeEleLoadRow(tokens: readonly unknown[], ndm: number): EleLoadRow {
  const toks = cleanTokens(tokens);
  const eleTags: number[] = [];
  const refuse = (reason: string, type: string | null = null): EleLoadRow => ({ kind: "refused", eleTags, type, reason });
  if (ndm !== 2 && ndm !== 3) return refuse(`eleLoad in a model of ndm ${ndm} (needs 2 or 3)`);
  if (toks.length === 0) return refuse("empty eleLoad row");

  let i = 0;
  let type: string | null = null;
  while (i < toks.length) {
    const tok = toks[i]!;
    if (tok === "-ele") {
      i++;
      const first = i;
      // Tags run to the next flag, as `_beam_diagrams.py` reads them (an OpenSees tag is never negative).
      while (i < toks.length && !toks[i]!.startsWith("-")) {
        const tag = Number(toks[i]);
        if (!Number.isInteger(tag)) return refuse(`eleLoad -ele tag '${toks[i]!}' is not an integer`);
        eleTags.push(tag);
        i++;
      }
      if (i === first) return refuse("eleLoad -ele names no element");
    } else if (tok === "-range" || tok === "-eleRange") {
      const a = Number(toks[i + 1]);
      const b = Number(toks[i + 2]);
      if (i + 2 >= toks.length || !Number.isInteger(a) || !Number.isInteger(b)) {
        return refuse(`eleLoad ${tok} needs two integer tags`);
      }
      if (a > b) return refuse(`eleLoad ${tok} ${a} ${b} names no element (start > end)`);
      if (b - a + 1 > ELE_LOAD_RANGE_CAP) {
        return refuse(`eleLoad ${tok} ${a} ${b} names ${b - a + 1} elements (over the viewer's cap of ${ELE_LOAD_RANGE_CAP})`);
      }
      for (let t = a; t <= b; t++) eleTags.push(t);
      i += 3;
    } else if (tok === "-type") {
      if (i + 1 >= toks.length) return refuse("eleLoad -type names no load type");
      type = toks[i + 1]!.replace(/^-/, "");
      i += 2;
      break;
    } else {
      return refuse(`eleLoad token '${tok}' before -type`);
    }
  }
  if (type === null) return refuse("eleLoad row without -type");
  if (eleTags.length === 0) return refuse("eleLoad row names no element", type);

  const values: number[] = [];
  for (; i < toks.length; i++) {
    const v = Number(toks[i]);
    if (!Number.isFinite(v)) return refuse(`${type} value '${toks[i]!}' is not a number`, type);
    values.push(v);
  }

  if (type === "beamUniform") return decodeBeamUniform(eleTags, values, ndm);
  if (type === "beamPoint") return decodeBeamPoint(eleTags, values, ndm);
  return { kind: "other", eleTags, type, values };
}

/**
 * Whether an element takes a beam `eleLoad` (`-beamUniform`, `-beamPoint`):
 * a beam-column, which names a `geomTransf` (by reference, or in its OpenSees
 * arguments). One rule for the arrows and the span diagrams.
 */
export function isBeamElementDecl(d: Decl): boolean {
  if (d.kind !== "element") return false;
  if (d.refs["transfTag"] !== undefined) return true;
  for (const m of d.element?.metas ?? []) {
    const decoder = ELEMENT_SYNTAX[m.type];
    if (!decoder) continue;
    const dec = decoder(m.args as Param[]);
    if (!("reason" in dec) && dec.slots.some((s) => s.family === "geomTransf")) return true;
  }
  return false;
}
