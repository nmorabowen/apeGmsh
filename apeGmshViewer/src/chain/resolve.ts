// The shapes of an element's definition chain (element -> geomTransf ->
// beamIntegration -> section -> materials) and two pieces of its text.
//
// The chain itself is built by the store: src/state/decls.ts follows the
// links, src/state/selectors.ts::chainOf assembles the nodes. Each field
// carries the HDF5 path it came from and whether the app had to interpret
// the file to get it (see signatures.ts). A link that cannot be resolved is
// reported in `problems`, by name; the chain never drops a link silently.

import type { OpsFamily, Param, Table } from "../model/types.ts";

export interface Field {
  label: string;
  value: string;
  /** HDF5 path (and `@attr` or `[index]`) the value came from. */
  source: string;
  /** true when the value needed OpenSees syntax knowledge, not just a read. */
  interpreted: boolean;
  note?: string;
}

export type Role = "element" | OpsFamily;

export interface ChainNode {
  role: Role;
  /** user alias from /opensees/names, else the HDF5 group name */
  name: string;
  nameSource: string;
  type: string;
  path: string;
  /** how the parent reached this node */
  via: Field | null;
  fields: Field[];
  children: ChainNode[];
}

export interface Chain {
  root: ChainNode;
  /** unresolved links, each naming what is missing */
  problems: string[];
}

/** What a pick refers to: a neutral-zone cell, or an OpenSees-only row. */
export type ElementRef =
  | { kind: "fem"; blockIndex: number; row: number }
  | { kind: "ops"; metaIndex: number; row: number };

/** The inspector row of a mesh cell with no OpenSees element. */
export const MESH_ONLY_FIELD: Field = {
  label: "OpenSees element",
  value: "none (mesh only, not emitted)",
  source: "/opensees/element_meta/*/fem_eids",
  interpreted: false,
};

// formatTable's cell text. state/decls.ts::fmt is the same rule; it cannot be
// imported here, because decls.ts imports this module (depcruise no-circular).
function fmt(p: Param | unknown): string {
  if (typeof p === "number") return Number.isNaN(p) ? "NaN" : String(p);
  if (typeof p === "string") return p;
  return JSON.stringify(p);
}

/** Rows of a plain array the inspector prints in full before it summarises. */
const TABLE_ROWS_SHOWN = 8;

/**
 * An object's dataset as the inspector shows it. A plain numeric array (the
 * reader names its columns `value` or `[j]`) prints its values: one bracket
 * per row (`[1, 0, 0]`), or one list for a 1-D array (`[3, 4]`); a compound table prints its row count and column
 * names. A dataset with no values (a 2-D transform's `per_element_vecxz`,
 * shape (1, 0) by design) is "empty". Rows are listed in file order and
 * joined to nothing: elements reach a transform through its tag (#1295).
 */
export function formatTable(t: Table): string {
  if (t.rows.length === 0 || t.columns.length === 0) return "empty (no values)";
  const positional = t.columns.every((c, j) => (t.columns.length === 1 ? c === "value" : c === `[${j}]`));
  if (!positional) return `${t.rows.length} rows (${t.columns.join(", ")})`;
  const row = (r: unknown[]) => (r.length === 1 ? fmt(r[0]) : `[${r.map(fmt).join(", ")}]`);
  const shown = t.rows.slice(0, TABLE_ROWS_SHOWN).map(row);
  const flat = t.columns.length === 1 ? `[${shown.join(", ")}]` : shown.join("; ");
  const more = t.rows.length - shown.length;
  return more > 0 ? `${flat} ... (+${more} rows)` : flat;
}
