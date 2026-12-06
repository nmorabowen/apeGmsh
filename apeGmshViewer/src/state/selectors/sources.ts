// Split from state/selectors.ts (VR4-f): a pure move; the barrel re-exports every name.
import { type DeclPath, type DeclRecord, type DeclSource, type DeclValue, type DefObject, type Definitions, type Origin, type State } from "../types.ts";
import { PROVENANCE_ORIGIN_FROM } from "../../schema/provenance.ts";
import { type Param } from "../../model/types.ts";
import { indexOf } from "../search.ts";
import { jumpOf } from "./timeline.ts";

/** The listing's entries by key, built once per listing: `sourcesOf` asks for every record, so a search each is quadratic (#2837). */
const provenanceIndex = new WeakMap<State["provenance"], ReadonlyMap<DeclPath, State["provenance"][number]>>();

function provenanceEntryOf(entries: State["provenance"], key: DeclPath): State["provenance"][number] | undefined {
  let index = provenanceIndex.get(entries);
  if (!index) provenanceIndex.set(entries, index = new Map(entries.map((p) => [p.key, p])));
  return index.get(key);
}

/**
 * Where go-to-source would jump for `decl`, or why it cannot. An unnamed
 * object's path (`#k`) is never joined: the app numbers unnamed objects in
 * the reader's listing order and /provenance in declaration order, so one
 * `#k` can name two different objects.
 */
export function sourceFor(s: State, decl: DeclPath): { ok: true; source: DeclSource; label: string } | { ok: false; reason: string } {
  const d = s.decls[decl];
  if (!d) {
    // A /provenance record with no declaration in the app (a series, a
    // pattern, a synthesised object): the listing's go-to-source.
    const r = provenanceEntryOf(s.provenance, decl);
    if (!r) return { ok: false, reason: `${decl} is not a declaration of the loaded model` };
    if (!r.source) return { ok: false, reason: `${decl} has no source frame in /provenance` };
    return jumpOf(r.source);
  }
  if (d.provenance) return jumpOf(d.provenance);
  const zone = s.artifacts.model?.zones["provenance"];
  if (!zone || zone.status === "absent") return { ok: false, reason: "the model file has no /provenance zone (written before apeGmsh recorded sources)" };
  if (zone.status === "refused") return { ok: false, reason: `the /provenance zone was refused: ${zone.reason}` };
  if (zone.status === "malformed") return { ok: false, reason: `the /provenance zone is malformed: ${zone.reason}` };
  if (d.kind === "element") {
    return { ok: false, reason: "an element has no provenance key yet: /provenance records the declaration, and the file does not join it to its elements" };
  }
  if (decl.includes("/#")) {
    return { ok: false, reason: "an unnamed declaration is not joined to /provenance (the app's #k is the reader's listing order, not the declaration order); give it a name= to reach its source" };
  }
  return { ok: false, reason: `no /provenance record for ${decl}` };
}

/**
 * The declaration an OpenSees object of the chain was read from, by its HDF5
 * group (a chain node names its group, not its decl path). Objects have one
 * group each; elements share their block's and are never looked up here.
 */
export function declOfH5(s: State, h5: string): DeclPath | null {
  for (const d of Object.values(s.decls)) if (d.tag !== null && d.h5 === h5) return d.path;
  return null;
}

/** One row of the sources listing (panels/sources.ts). */
export interface SourceRow {
  key: DeclPath;
  origin: Origin;
  /** `<verb>` of a synthesised key (`support` in `support:<stage>/hold`); null for the user's own declarations */
  verb: string | null;
  /**
   * The key cut after each `/`, the only places it may wrap: joined they are
   * the key; the first is the zone prefix (`opensees/`).
   */
  segments: string[];
  /** `file:line` of the go-to-source target, or null when the record has no frame */
  label: string | null;
  /** the button's tooltip: the absolute file, the line and the function; or the reason it is off */
  title: string;
  /** why go-to-source is off for this row (shown on a second line), or null when it can jump */
  off: string | null;
}

/** `a/b:c/d` -> [`a/`, `b:c/`, `d`]: the pieces between which a path may wrap. */
export function pathSegments(key: string): string[] {
  return key.match(/[^/]*\/|[^/]+$/g) ?? [];
}

/**
 * The sources listing: every /provenance record of the model, in capture
 * order. Synthesised objects are listed by default, marked by `origin`
 * (maintainer ruling on #1378); there is no filter that hides them.
 */
export function sourcesOf(s: State): SourceRow[] {
  return s.provenance.map((p) => {
    const where = sourceFor(s, p.key);
    const name = p.key.split("/").slice(2).join("/");
    const colon = name.indexOf(":");
    return {
      key: p.key,
      origin: p.origin,
      verb: p.origin === "synthesised" && colon > 0 ? name.slice(0, colon) : null,
      segments: pathSegments(p.key),
      label: where.ok ? where.label : null,
      title: where.ok ? `open ${where.source.file}:${where.source.line} (${where.source.function}) in the editor` : where.reason,
      off: where.ok ? null : where.reason,
    };
  });
}

/**
 * The sources panel's header: the record count, how many are synthesised,
 * and a notice when the records carry no `origin` column (a file below
 * 1.1.0), so none is marked: the app does not guess one from the key. The
 * notice follows the column, not the version: a 1.0.x file that carries the
 * column is read as written and needs none. `null` when there is nothing to
 * list: no model, no /provenance, or no record (the panel hides).
 */
export function sourcesHeaderOf(s: State): { count: number; synthesised: number; notice: string | null } | null {
  if (s.provenance.length === 0) return null;
  const zone = s.artifacts.model?.zones["provenance"];
  const version = zone?.status === "ready" ? zone.version.split(".").slice(0, 2).join(".") : "?";
  const { major, minor } = PROVENANCE_ORIGIN_FROM;
  return {
    count: s.provenance.length,
    synthesised: s.provenance.filter((p) => p.origin === "synthesised").length,
    notice: s.provenanceOrigin ? null : `provenance ${version}: synthesised records are not marked (origin is recorded from ${major}.${minor})`,
  };
}

/** The latest go-to-source answer for `decl`, when it failed. */
export function sourceFailure(s: State, decl: DeclPath): string | null {
  const l = s.source.last;
  return l && l.decl === decl && !l.ok ? (l.reason ?? "go-to-source failed") : null;
}

/** The load failure to show instead of the model, or null. */
export function failureOf(s: State): string | null {
  const a = s.artifacts.model;
  return a && a.status === "failed" ? `${a.path}: ${a.error ?? "failed"}` : null;
}

// ---- model-definition windows (V3c0) ----------------------------------------

/** One value, short: a `$decl` ref as `-> key`, a `$struct` as `Class{...}`, an `$opaque` as its class. */
export function shortValue(v: DeclValue | Param[] | undefined): string {
  if (v === undefined) return "";
  if (v === null) return "null";
  if (Array.isArray(v)) {
    const head = (v as DeclValue[]).slice(0, 6).map(shortValue).join(", ");
    return v.length > 6 ? `[${head}, ... ${v.length}]` : `[${head}]`;
  }
  if (typeof v === "object") {
    if (typeof v["$decl"] === "string") return `-> ${v["$decl"]}`;
    if (typeof v["$struct"] === "string") return `${v["$struct"]}{...}`;
    if (typeof v["$opaque"] === "string") return v["$opaque"];
    return `{${Object.keys(v).join(", ")}}`;
  }
  return String(v);
}

/** A declaration's parameters by field name (its first owner), `field=value` each. */
export function namedParams(d: DeclRecord | null): string {
  const p = d?.params[0];
  if (!p) return "";
  return Object.entries(p.params).map(([k, v]) => `${k}=${shortValue(v)}`).join(" · ");
}

/**
 * The declaration of each recorder group, from `rows/<store>`: "one per
 * group, in index order" (h5-schema.md), the index being the trailing `_<i>`
 * of the group name. No join (an empty map) when the counts differ.
 */
export function recorderDecls(defs: Definitions, recorders: readonly DefObject[], store: string): Map<string, DeclRecord> {
  const out = new Map<string, DeclRecord>();
  const rows = defs.decls?.rows[store];
  if (!defs.decls || !rows || rows.length !== recorders.length) return out;
  const idx = recorders.map((r) => Number(/_(\d+)$/.exec(r.groupName)?.[1] ?? Number.NaN));
  if (idx.some((i) => !Number.isInteger(i))) return out;
  const order = recorders.map((r, i) => ({ r, i: idx[i]! })).sort((a, b) => a.i - b.i);
  order.forEach(({ r }, k) => {
    const d = defs.decls!.records[rows[k]!];
    if (d) out.set(r.path, d);
  });
  return out;
}
