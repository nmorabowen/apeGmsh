// INFO/PROVENANCE (schema §7b.1) reading, moved out of reader/ladruno.ts unchanged (VR4-c, #3215).

import type { UnitSystemId } from "../state/types.ts";
import { H5T_CSET_UTF8, H5T_STRING } from "./h5util.ts";
import type { LAttr, LadrunoLineage } from "./ladrunoTypes.ts";

/**
 * The consumer-owned attributes of schema §7b.1, in its order, then
 * `stage_display_names` (W4c #2823): the names a `stage_names=` rename shows
 * in place of the program's. Binding never comes from them.
 */
export const PROVENANCE_ATTRS = ["model_hash", "fem_hash", "stage_names", "element_index_space", "unsupported", "writer", "units", "stage_display_names"] as const;
export type ProvenanceAttr = (typeof PROVENANCE_ATTRS)[number];
export const PROVENANCE_JSON_LISTS = new Set<ProvenanceAttr>(["stage_names", "unsupported", "stage_display_names"]);

/** One attribute of INFO/PROVENANCE as the file holds it. */
export type ProvenanceFact =
  | { state: "present"; value: string }
  | { state: "absent" }
  /** not a scalar variable-length UTF-8 string, or (stage_names, unsupported, stage_display_names) not a JSON array of strings */
  | { state: "malformed"; reason: string };

export type LadrunoProvenance =
  /** the file has no INFO/PROVENANCE group (the fork creates it empty at open) */
  | { state: "absent"; reason: string }
  | {
      state: "present";
      attrs: Record<ProvenanceAttr, ProvenanceFact>;
      /** `stage_names` decoded, or null when it is not present and well formed */
      stageNames: string[] | null;
      /** `stage_display_names` decoded (shown in place of `stage_names`, never matched), or null when it is not present and well formed */
      stageDisplayNames: string[] | null;
      /** `unsupported` decoded, or null when it is not present and well formed */
      unsupported: string[] | null;
      /** `units` decoded when it is a valid `UnitSystemId`, else null */
      units: UnitSystemId | null;
      /** other attribute names in the group: UPPERCASE ones are the fork's (§7b.1 rule 4), lowercase ones unknown */
      other: string[];
    };

/** One §7b.1 attribute: present only as a scalar, variable-length UTF-8 string. */
export function provenanceFact(attr: LAttr | undefined, name: string): ProvenanceFact {
  if (attr === undefined) return { state: "absent" };
  const m = attr.metadata;
  const scalar = Array.isArray(m.shape) && m.shape.length === 0;
  // The HDF5 class first, then the shape: h5wasm returns a shape-(1,) string as an array, so the
  // value's JS type is checked last, once a scalar string is all it can be.
  if (m.type !== H5T_STRING) return { state: "malformed", reason: `@${name} is not a string (HDF5 class ${m.type})` };
  if (!scalar) return { state: "malformed", reason: `@${name} is a string array of shape (${(m.shape ?? []).join(", ")}), not a scalar` };
  if (m.vlen !== true) return { state: "malformed", reason: `@${name} is a fixed-length string, not the variable-length UTF-8 string §7b.1 specifies` };
  if (m.cset !== H5T_CSET_UTF8) return { state: "malformed", reason: `@${name} is an ASCII-charset string, not the variable-length UTF-8 string §7b.1 specifies` };
  if (typeof attr.value !== "string") return { state: "malformed", reason: `@${name} read as ${Object.prototype.toString.call(attr.value)}, not a string` };
  return { state: "present", value: attr.value };
}

/**
 * Lineage from a well-formed `fem_hash`, with `model_hash` when that is present and well
 * formed; otherwise why not. An absent `model_hash` is a stamp against a bare FEMData
 * archive, paired by `fem_hash` alone (ADR 0133 D2); a malformed one is never read as absent.
 */
export function lineageOf(p: LadrunoProvenance): { lineage: LadrunoLineage | null; reason: string | null } {
  if (p.state === "absent") return { lineage: null, reason: p.reason };
  const m = p.attrs.model_hash;
  const f = p.attrs.fem_hash;
  if (f.state === "present" && m.state === "present") return { lineage: { modelHash: m.value, femHash: f.value }, reason: null };
  if (f.state === "present" && m.state === "absent") return { lineage: { modelHash: null, femHash: f.value }, reason: null };
  const why = (key: string, x: ProvenanceFact) => (x.state === "absent" ? `INFO/PROVENANCE has no @${key}` : x.state === "malformed" ? x.reason : null);
  const reasons = [why("model_hash", m), why("fem_hash", f)].filter((r): r is string => r !== null);
  return { lineage: null, reason: `${reasons.join("; ")}: the file is not stamped for pairing (schema §7b.1)` };
}

export function jsonStringList(text: string): string[] | null {
  let v: unknown;
  try {
    v = JSON.parse(text);
  } catch {
    return null;
  }
  return Array.isArray(v) && v.every((x) => typeof x === "string") ? (v as string[]) : null;
}
