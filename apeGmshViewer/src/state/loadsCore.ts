// Shared core of the loads selectors: the units and palette, the load-table parsers and
// notices, and the memoised pattern resolution. `loads.ts` (the summary and the barrel)
// and the glyph builders (`loadArrows.ts`, `reactions.ts`, `supports.ts`) read it;
// nothing here imports any of them, which keeps the module graph acyclic.

import { DARK_MAIN, hexToRgb, LIGHT_MAIN, themeTokens, type ThemeMode } from "../theme/tokens.ts";
import { resolveActiveStage } from "./activation.ts";
import { declOfTag } from "./declTags.ts";
import { decodeEleLoadRow, eleLoadTokenRows, isBeamElementDecl, type EleLoadRow } from "./eleLoad.ts";
import { elementTransformVecxzFromState } from "./lineDiagram.ts";
import { memoSelector } from "./memo.ts";
import { evaluatePatternFactor, resolvePatternSeries, type SeriesFactor } from "./timeSeries.ts";
import type { DeclPath, Definitions, DefObject, State, Table } from "./types.ts";
import { resolveFieldUnits } from "./units.ts";

export interface ResolvedUnits {
  readonly factor: number;
  readonly unit: string | null;
  readonly note: string;
}

export interface LoadsUnitLabels {
  readonly force: ResolvedUnits;
  readonly moment: ResolvedUnits;
  readonly beamLoad: ResolvedUnits;
  readonly surfacePressure: ResolvedUnits;
  readonly displacement: ResolvedUnits;
  readonly rotation: ResolvedUnits;
  readonly acceleration: ResolvedUnits;
}

export interface LoadPatternCounts {
  readonly nodalForces: number;
  readonly nodalMoments: number;
  readonly elementLoads: number;
  readonly sps: number;
  readonly spHolds: number;
  readonly total: number;
}

export interface LoadPatternEntry {
  /** Unique pattern key: HDF5 path (`/opensees/patterns/Plain_1`) or `neutral:<case>` */
  readonly id: string;
  readonly zone: "opensees" | "neutral";
  readonly title: string;
  readonly stage: string;
  /** -1 for global/neutral, or 0-based stage index */
  readonly stageIndex: number;
  readonly type: string;
  readonly tag: number | null;
  readonly role: string | null;
  readonly synth: boolean;
  /** Evaluated pattern factor λ(t) at current step time (1 when nominal or off results; 0 when refused, and `seriesRefusal` names why). */
  readonly seriesFactor: number;
  /**
   * Why λ(t) could not be evaluated at the step shown (state/timeSeries.ts), or `null` when it was. A
   * refused pattern's `seriesFactor` is 0 and its loads are not drawn; this tells it from a real λ = 0.
   */
  readonly seriesRefusal: string | null;
  readonly seriesLabel: string | null;
  readonly active: boolean;
  readonly counts: LoadPatternCounts;
}

export interface LoadsPeaks {
  readonly nodalForce: number;
  readonly nodalMoment: number;
  readonly beamUniform: number;
  readonly beamPoint: number;
  readonly surfacePressure: number;
  readonly spTranslation: number;
  readonly spRotation: number;
  readonly baseExcitation: number;
}

export interface LoadsSummary {
  readonly hasLoads: boolean;
  readonly patterns: readonly LoadPatternEntry[];
  readonly activePatterns: readonly LoadPatternEntry[];
  readonly activeStageIndex: number | null;
  readonly activeStageLabel: string;
  readonly time: number | null;
  readonly units: LoadsUnitLabels;
  readonly counts: {
    readonly nodalForces: number;
    readonly nodalMoments: number;
    readonly elementLoads: number;
    readonly beamUniform: number;
    readonly beamPoint: number;
    readonly surfacePressure: number;
    readonly sps: number;
    readonly spTranslations: number;
    readonly spRotations: number;
    readonly baseExcitations: number;
    readonly total: number;
  };
  readonly peaks: LoadsPeaks;
  readonly skippedUnorientedBeams: number;
  readonly notice: string | null;
}

export function loadsColourPalette(mode: ThemeMode = "dark"): {
  readonly force: [number, number, number];
  readonly moment: [number, number, number];
  readonly nodalForce: [number, number, number];
  readonly nodalMoment: [number, number, number];
  readonly elementLoad: [number, number, number];
  readonly sp: [number, number, number];
  readonly mono: [number, number, number];
  readonly reaction: [number, number, number];
} {
  const t = themeTokens(mode);
  const ring = mode === "light" ? LIGHT_MAIN : DARK_MAIN;
  const force = hexToRgb(t.warn);
  const moment = hexToRgb(ring[5]!);
  return {
    force,
    moment,
    nodalForce: force,
    nodalMoment: moment,
    elementLoad: hexToRgb(t.ok),
    sp: hexToRgb(ring[4]!),
    mono: hexToRgb(t.text),
    reaction: hexToRgb(ring[7]!),
  };
}

/**
 * Resolve unit conversion factors and display labels for all structural load
 * and prescribed-SP categories using `s.contour.{declaredUnits, sourceUnits, targetUnits}`.
 */
export function loadsUnitsOf(s: State): LoadsUnitLabels {
  const c = s.contour;
  const native = c.declaredUnits ?? c.sourceUnits;
  const effectiveTarget = c.targetUnits === "as_stored" && native !== null ? native : c.targetUnits;
  const res = (field: string, source: "nodal" | "element"): ResolvedUnits =>
    resolveFieldUnits(field, source, c.sourceUnits, effectiveTarget, undefined, c.declaredUnits);
  return {
    force: res("reaction_force", "nodal"),
    moment: res("reaction_moment", "nodal"),
    beamLoad: res("membrane_force", "element"),
    surfacePressure: res("pressure", "element"),
    displacement: res("displacement", "nodal"),
    rotation: res("rotation", "nodal"),
    acceleration: res("acceleration", "nodal"),
  };
}

// ---- Stage & Pattern Resolution ---------------------------------------------

function removedSpStageMapUpTo(s: State, maxStage: number | null): Map<string, number> {
  const out = new Map<string, number>();
  for (const st of s.definitions?.stages ?? []) {
    if (maxStage !== null && st.index > maxStage) continue;
    const tbl = st.removeSp;
    if (!tbl) continue;
    const nCol = tbl.columns.indexOf("node_tag") >= 0 ? tbl.columns.indexOf("node_tag") : tbl.columns.indexOf("target") >= 0 ? tbl.columns.indexOf("target") : 0;
    const dCol = tbl.columns.indexOf("dof") >= 0 ? tbl.columns.indexOf("dof") : 1;
    for (const row of tbl.rows) {
      const node = Number(row[nCol]);
      const dof = Number(row[dCol]);
      if (Number.isInteger(node) && Number.isInteger(dof)) {
        const key = `${node}:${dof}`;
        const prev = out.get(key);
        if (prev === undefined || st.index > prev) {
          out.set(key, st.index);
        }
      }
    }
  }
  return out;
}

// ---- Table Row Parsers ------------------------------------------------------

interface ParsedNodalLoad {
  readonly nodeId: number;
  readonly force: [number, number, number];
  readonly moment: [number, number, number];
}

interface ParsedSp {
  readonly nodeId: number;
  readonly dof: number;
  readonly value: number;
  readonly isHold: boolean;
}

interface ParsedElementLoad {
  readonly elementIds: readonly number[];
  readonly idSpace: "ops_tag" | "fem";
  readonly pgName: string | null;
  readonly kind: "beamUniform" | "beamPoint" | "surfacePressure" | "bodyForce";
  /** For `beamUniform`: `[wy, wz, wx]` in local frame unless `globalDirection` is set. */
  readonly wy: number;
  readonly wz: number;
  readonly wx: number;
  /** Relative position `x/L` in `[0, 1]` for `beamPoint`. */
  readonly xL: number;
  /** Surface pressure scalar (positive along face normal). */
  readonly pressure: number;
  /** Global load vector `[qx, qy, qz]`: neutral `beamUniform` (the resolver writes magnitude × direction) and body forces. */
  readonly globalVector: readonly [number, number, number] | null;
  /** Neutral trapezoid: the global vector at `span[1]` (`wx_end/wy_end/wz_end`); `null` when uniform. */
  readonly globalVectorEnd: readonly [number, number, number] | null;
  /** OpenSees trapezoid: the LOCAL load `[wy, wz, wx]` at `span[1]`; absent or `null` when uniform. */
  readonly localEnd?: readonly [number, number, number] | null;
  /** Loaded part of the beam as `[aL, bL]` in `x/L`; `[0, 1]` for a full span. */
  readonly span: readonly [number, number];
}

function finiteOrZero(v: unknown): number {
  const n = typeof v === "number" ? v : Number(v);
  return Number.isFinite(n) ? n : 0;
}

export function resolveTargetNodes(
  s: State,
  targetKind: string,
  targetRaw: unknown,
): number[] {
  if (targetKind === "node" || targetKind === "") {
    const n = Number(targetRaw);
    return Number.isInteger(n) ? [n] : [];
  }
  const name = String(targetRaw ?? "");
  const fromNeutral = s.neutralLoads?.nodeGroups?.[name];
  if (fromNeutral && fromNeutral.length > 0) return [...fromNeutral];
  return [];
}

function parseOpsPatternNodalLoads(s: State, table: Table | undefined, is2D: boolean): ParsedNodalLoad[] {
  if (!table || table.rows.length === 0) return [];
  const out: ParsedNodalLoad[] = [];
  const cols = table.columns;
  const nodeTagIdx = cols.indexOf("node_tag") >= 0 ? cols.indexOf("node_tag") : cols.indexOf("node_id");
  const targetKindIdx = cols.indexOf("target_kind");
  const targetIdx = cols.indexOf("target");
  const forcesIdx = cols.indexOf("forces") >= 0 ? cols.indexOf("forces") : cols.length - 1;

  for (const row of table.rows) {
    const rawForces = row[forcesIdx];
    const fArr = Array.isArray(rawForces) ? rawForces.map(finiteOrZero) : [];
    if (fArr.length === 0) continue;

    let force: [number, number, number];
    let moment: [number, number, number];
    if (is2D && fArr.length <= 3) {
      force = [fArr[0] ?? 0, fArr[1] ?? 0, 0];
      moment = [0, 0, fArr[2] ?? 0];
    } else {
      force = [fArr[0] ?? 0, fArr[1] ?? 0, fArr[2] ?? 0];
      moment = [fArr[3] ?? 0, fArr[4] ?? 0, fArr[5] ?? 0];
    }
    const fMag = Math.hypot(force[0], force[1], force[2]);
    const mMag = Math.hypot(moment[0], moment[1], moment[2]);
    if (fMag === 0 && mMag === 0) continue;

    const nodes =
      nodeTagIdx >= 0
        ? [Number(row[nodeTagIdx])].filter(Number.isInteger)
        : resolveTargetNodes(
            s,
            targetKindIdx >= 0 ? String(row[targetKindIdx] ?? "node") : "node",
            targetIdx >= 0 ? row[targetIdx] : row[0],
          );
    for (const nodeId of nodes) {
      out.push({ nodeId, force, moment });
    }
  }
  return out;
}

function parseNeutralNodalLoads(s: State, table: Table | undefined): ParsedNodalLoad[] {
  if (!table || table.rows.length === 0) return [];
  const out: ParsedNodalLoad[] = [];
  const cols = table.columns;
  const nodeIdIdx = cols.indexOf("node_id");
  const targetKindIdx = cols.indexOf("target_kind");
  const targetIdx = cols.indexOf("target");
  const forceIdx = cols.indexOf("force_xyz");
  const momentIdx = cols.indexOf("moment_xyz");
  const fxIdx = cols.indexOf("fx");
  const fyIdx = cols.indexOf("fy");
  const fzIdx = cols.indexOf("fz");
  const mxIdx = cols.indexOf("mx");
  const myIdx = cols.indexOf("my");
  const mzIdx = cols.indexOf("mz");
  const payloadIdx = cols.indexOf("payload");

  for (const row of table.rows) {
    let nodeId = nodeIdIdx >= 0 ? Number(row[nodeIdIdx]) : Number.NaN;
    let fRaw: unknown = forceIdx >= 0 ? row[forceIdx] : null;
    let mRaw: unknown = momentIdx >= 0 ? row[momentIdx] : null;

    if (payloadIdx >= 0 && row[payloadIdx] !== undefined) {
      const p = typeof row[payloadIdx] === "string" ? JSON.parse(row[payloadIdx] as string) : row[payloadIdx];
      if (p && typeof p === "object" && !Array.isArray(p)) {
        const rec = p as Record<string, unknown>;
        if (!Number.isInteger(nodeId) && rec["node_id"] !== undefined) nodeId = Number(rec["node_id"]);
        if (!fRaw) fRaw = rec["force_xyz"] ?? rec["force"] ?? rec["values"];
        if (!mRaw) mRaw = rec["moment_xyz"] ?? rec["moment"];
      }
    }

    if (!fRaw && (fxIdx >= 0 || fyIdx >= 0 || fzIdx >= 0)) {
      fRaw = [
        fxIdx >= 0 ? row[fxIdx] : 0,
        fyIdx >= 0 ? row[fyIdx] : 0,
        fzIdx >= 0 ? row[fzIdx] : 0,
      ];
    }
    if (!mRaw && (mxIdx >= 0 || myIdx >= 0 || mzIdx >= 0)) {
      mRaw = [
        mxIdx >= 0 ? row[mxIdx] : 0,
        myIdx >= 0 ? row[myIdx] : 0,
        mzIdx >= 0 ? row[mzIdx] : 0,
      ];
    }

    const fArr = Array.isArray(fRaw) ? fRaw.map(finiteOrZero) : [0, 0, 0];
    const mArr = Array.isArray(mRaw) ? mRaw.map(finiteOrZero) : [0, 0, 0];
    const force: [number, number, number] = [fArr[0] ?? 0, fArr[1] ?? 0, fArr[2] ?? 0];
    const moment: [number, number, number] = [mArr[0] ?? 0, mArr[1] ?? 0, mArr[2] ?? 0];
    if (Math.hypot(force[0], force[1], force[2]) === 0 && Math.hypot(moment[0], moment[1], moment[2]) === 0) {
      continue;
    }

    const nodes = Number.isInteger(nodeId)
      ? [nodeId]
      : resolveTargetNodes(
          s,
          targetKindIdx >= 0 ? String(row[targetKindIdx] ?? "node") : "node",
          targetIdx >= 0 ? row[targetIdx] : row[0],
        );
    for (const nid of nodes) {
      out.push({ nodeId: nid, force, moment });
    }
  }
  return out;
}

function parsePatternSps(
  s: State,
  table: Table | undefined,
  removedSpStage: ReadonlyMap<string, number>,
  patternStageIndex: number,
  isHold: boolean,
): ParsedSp[] {
  if (!table || table.rows.length === 0) return [];
  const out: ParsedSp[] = [];
  const cols = table.columns;
  const nodeIdIdx = cols.indexOf("node_id") >= 0 ? cols.indexOf("node_id") : cols.indexOf("node_tag");
  const targetKindIdx = cols.indexOf("target_kind");
  const targetIdx = cols.indexOf("target");
  const dofIdx = cols.indexOf("dof") >= 0 ? cols.indexOf("dof") : 1;
  const valIdx = cols.indexOf("value");
  const homoIdx = cols.indexOf("is_homogeneous");
  const payloadIdx = cols.indexOf("payload");

  for (const row of table.rows) {
    let nodeId = nodeIdIdx >= 0 ? Number(row[nodeIdIdx]) : Number.NaN;
    let dof = dofIdx >= 0 && dofIdx < row.length ? Number(row[dofIdx]) : Number.NaN;
    let value = valIdx >= 0 ? Number(row[valIdx]) : isHold ? 1 : Number.NaN;
    let isHomo = homoIdx >= 0 ? Boolean(Number(row[homoIdx])) : false;

    if (payloadIdx >= 0 && row[payloadIdx] !== undefined) {
      const p = typeof row[payloadIdx] === "string" ? JSON.parse(row[payloadIdx] as string) : row[payloadIdx];
      if (p && typeof p === "object" && !Array.isArray(p)) {
        const rec = p as Record<string, unknown>;
        if (!Number.isInteger(nodeId) && rec["node_id"] !== undefined) nodeId = Number(rec["node_id"]);
        if (!Number.isInteger(dof) && rec["dof"] !== undefined) dof = Number(rec["dof"]);
        if (!Number.isFinite(value) && rec["value"] !== undefined) value = Number(rec["value"]);
        if (rec["is_homogeneous"] !== undefined) isHomo = Boolean(Number(rec["is_homogeneous"]));
      }
    }

    if (isHold && !Number.isFinite(value)) value = 1;
    if (isHomo || !Number.isInteger(dof) || dof < 1) continue;
    if (!isHold && (!Number.isFinite(value) || Math.abs(value) === 0)) continue;

    const nodes = Number.isInteger(nodeId)
      ? [nodeId]
      : resolveTargetNodes(
          s,
          targetKindIdx >= 0 ? String(row[targetKindIdx] ?? "node") : "node",
          targetIdx >= 0 ? row[targetIdx] : row[0],
        );
    for (const nid of nodes) {
      const removedAt = removedSpStage.get(`${nid}:${dof}`);
      // Per compose.py stage slot ordering, stage k's remove_sp runs at slot 5
      // BEFORE stage k's hold_patterns (slot 6) and load_patterns (slot 11).
      if (removedAt !== undefined && patternStageIndex < removedAt) continue;
      out.push({ nodeId: nid, dof, value, isHold });
    }
  }
  return out;
}

/**
 * The arrow for one decoded `eleLoad` row (`state/eleLoad.ts` decodes it, for the
 * span diagrams too): a load to draw, the reason it is not drawn (a notice), or
 * `null` for a zero load.
 */
function arrowOfEleLoad(row: EleLoadRow): ParsedElementLoad | string | null {
  const base = { elementIds: row.eleTags, idSpace: "ops_tag" as const, pgName: null, globalVector: null, globalVectorEnd: null };
  if (row.kind === "refused") return row.reason;
  if (row.kind === "beamUniform") {
    const g = row.segment;
    // [wy, wz, wx] at aL, and at bL for a trapezoid.
    const a: [number, number, number] = [g.wya, g.wza, g.wxa];
    const b: [number, number, number] | null = row.trapezoid ? [g.wyb, g.wzb, g.wxb] : null;
    if (Math.hypot(...a) === 0 && (b === null || Math.hypot(...b) === 0)) return null;
    return { ...base, kind: "beamUniform", wy: a[0], wz: a[1], wx: a[2], xL: 0.5, pressure: 0, localEnd: b, span: [g.aL, g.bL] };
  }
  if (row.kind === "beamPoint") {
    if (row.Py === 0 && row.Pz === 0 && row.Px === 0) return null;
    return { ...base, kind: "beamPoint", wy: row.Py, wz: row.Pz, wx: row.Px, xL: row.xL, pressure: 0, span: [0, 1] };
  }
  const params = row.values;
  if (row.type === "surfaceLoad" || row.type === "surfacePressure" || row.type === "surface_pressure") {
    // The bridge writes a bare `-surfaceLoad`: the pressure is a parameter of the
    // SurfaceLoad element, not of this row, so the row has nothing to draw.
    if (params.length === 0) return "surfaceLoad (its pressure is on the SurfaceLoad element)";
    const p = params[0]!;
    if (p === 0) return null;
    return { ...base, kind: "surfacePressure", wy: 0, wz: 0, wx: 0, xL: 0.5, pressure: p, span: [0, 1] };
  }
  if (row.type === "brickW" || row.type === "selfWeight") {
    const v: [number, number, number] = [params[0] ?? 0, params[1] ?? 0, params[2] ?? 0];
    if (v[0] === 0 && v[1] === 0 && v[2] === 0) return null;
    return { ...base, kind: "bodyForce", wy: 0, wz: 0, wx: 0, xL: 0.5, pressure: 0, globalVector: v, span: [0, 1] };
  }
  return row.type || "untyped";
}

/** An OpenSees pattern's element loads: the drawn ones, and the rest counted by reason (each reaches a notice). */
function parseOpsPatternElementLoads(table: Table | undefined, is2D: boolean): NeutralElementLoads {
  const loads: ParsedElementLoad[] = [];
  const undrawn = new Map<string, number>();
  for (const tokens of eleLoadTokenRows(table)) {
    const parsed = arrowOfEleLoad(decodeEleLoadRow(tokens, is2D ? 2 : 3));
    if (typeof parsed === "string") undrawn.set(parsed, (undrawn.get(parsed) ?? 0) + 1);
    else if (parsed) loads.push(parsed);
  }
  return { loads, undrawn };
}

/** A neutral case's element loads the viewer draws, and the ones it cannot, counted by kind. */
interface NeutralElementLoads {
  readonly loads: ParsedElementLoad[];
  /** `kind -> count` of records not drawn; each one reaches the user as a notice, never a silent drop. */
  readonly undrawn: Map<string, number>;
}

function vec3Of(rec: Record<string, unknown>, x: string, y: string, z: string): [number, number, number] {
  return [finiteOrZero(rec[x]), finiteOrZero(rec[y]), finiteOrZero(rec[z])];
}

/**
 * `/loads/element/<case>` as `_write_element_loads` writes it: one row per
 * `ElementLoadRecord`, `element_id` (a FEM id), `load_type` and the record's
 * `params` as `params_json`. The keys are the resolver's (`_load_resolver.py`):
 *
 * - `beamUniform`: `wx/wy/wz` are GLOBAL (magnitude × direction; the bridge
 *   projects them onto the local axes at emit time), plus `wx_end/wy_end/wz_end`
 *   and `aL/bL` for a trapezoid or a partial span;
 * - `surfacePressure`: `p` with `normal: true` is a pressure, positive INTO the
 *   face (the nodal form is `f = -p·A·n`); `normal: false` is a traction or an
 *   in-plane shear the record cannot tell apart, so it is not drawn;
 * - `bodyForce` (`g`/`density` or `bf`), and any other kind, is not drawn.
 *
 * `load_type` is read before any parameter, so no key of one kind (the
 * pressure's `direction`) can turn a record into another kind.
 */
function parseNeutralElementLoads(table: Table | undefined): NeutralElementLoads {
  const loads: ParsedElementLoad[] = [];
  const undrawn = new Map<string, number>();
  if (!table || table.rows.length === 0) return { loads, undrawn };
  const skip = (kind: string): void => {
    undrawn.set(kind, (undrawn.get(kind) ?? 0) + 1);
  };
  const cols = table.columns;
  const eidIdx = cols.indexOf("element_id");
  const ltIdx = cols.indexOf("load_type");
  const pjIdx = cols.indexOf("params_json");

  for (const row of table.rows) {
    const loadType = ltIdx >= 0 ? String(row[ltIdx] ?? "") : "";
    const eid = eidIdx >= 0 ? Number(row[eidIdx]) : Number.NaN;
    let params: Record<string, unknown> | null = null;
    const raw = pjIdx >= 0 ? row[pjIdx] : undefined;
    if (typeof raw === "string") {
      try {
        const parsed: unknown = JSON.parse(raw);
        if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) params = parsed as Record<string, unknown>;
      } catch {
        params = null;
      }
    }
    if (!Number.isInteger(eid) || params === null) {
      skip(loadType || "unreadable row");
      continue;
    }
    const base = { elementIds: [eid], idSpace: "fem" as const, pgName: null, wy: 0, wz: 0, wx: 0, xL: 0.5 };

    if (loadType === "beamUniform") {
      const q1 = vec3Of(params, "wx", "wy", "wz");
      const trapezoid = params["aL"] !== undefined || params["wx_end"] !== undefined;
      const q2 = trapezoid ? vec3Of(params, "wx_end", "wy_end", "wz_end") : null;
      const aL = trapezoid ? finiteOrZero(params["aL"]) : 0;
      const bL = trapezoid && params["bL"] !== undefined ? finiteOrZero(params["bL"]) : 1;
      if (!(aL >= 0 && aL < bL && bL <= 1)) {
        skip("beamUniform with an invalid aL/bL");
        continue;
      }
      if (Math.hypot(...q1) === 0 && (q2 === null || Math.hypot(...q2) === 0)) continue;
      loads.push({ ...base, kind: "beamUniform", pressure: 0, globalVector: q1, globalVectorEnd: q2, span: [aL, bL] });
    } else if (loadType === "surfacePressure") {
      if (params["normal"] !== true) {
        skip("surface traction/shear");
        continue;
      }
      const p = finiteOrZero(params["p"]);
      if (p === 0) continue;
      // Positive p pushes into the face: drawn along -n, as the resolver applies it.
      loads.push({ ...base, kind: "surfacePressure", pressure: -p, globalVector: null, globalVectorEnd: null, span: [0, 1] });
    } else {
      skip(loadType || "untyped");
    }
  }
  return { loads, undrawn };
}

/**
 * An `eleLoad` beam load (`-beamUniform`, `-beamPoint`) on an element that is no
 * beam-column: OpenSees has no beam to put it on, so it is not drawn but named.
 * The span diagrams refuse the same element by the same rule (`isBeamElementDecl`).
 */
export function isNonBeamTarget(s: State, el: ParsedElementLoad, path: DeclPath): boolean {
  if (el.idSpace !== "ops_tag" || (el.kind !== "beamUniform" && el.kind !== "beamPoint")) return false;
  const d = s.decls[path];
  return d !== undefined && !isBeamElementDecl(d);
}

/** Nodes of an element decl, from its inline nodes or its block's `npe` (no blob read). */
export function nodesPerElement(s: State, path: DeclPath): number {
  const e = s.decls[path]?.element;
  if (!e) return 0;
  if (e.inlineNodes.length > 0) return e.inlineNodes.length;
  return e.cell ? (s.blocks[e.cell.block]?.npe ?? 0) : 0;
}

export function skippedBeamNotice(n: number): string | null {
  return n > 0
    ? `${n} 3-D beam${n === 1 ? "" : "s"} skipped in 3-D loads: missing geomTransf vecxz (transverse beam loads require a valid non-parallel vecxz; never guessed in 3-D).`
    : null;
}

export function joinNotices(...parts: (string | null)[]): string | null {
  const kept = parts.filter((p): p is string => p !== null);
  return kept.length > 0 ? kept.join(" ") : null;
}

/** The notice for neutral element loads the viewer does not draw, over the active cases; `null` when none. */
export function undrawnNotice(patterns: readonly ResolvedPatternData[], extra: readonly string[] = []): string | null {
  const parts: string[] = [];
  for (const p of patterns) {
    for (const [kind, n] of p.undrawn) parts.push(`${n} ${kind} in ${p.entry.title}`);
  }
  parts.push(...extra);
  return parts.length > 0
    ? `Element loads not drawn (only beamUniform, beamPoint and surfacePressure are): ${parts.join(", ")}.`
    : null;
}

// ---- Pattern / Case Summary Selector (`loadsSummaryOf`) ---------------------

interface ResolvedPatternData {
  readonly entry: LoadPatternEntry;
  readonly nodalLoads: readonly ParsedNodalLoad[];
  readonly elementLoads: readonly ParsedElementLoad[];
  readonly sps: readonly ParsedSp[];
  /** For UniformExcitation: 1-based global direction (1=X, 2=Y, 3=Z) */
  readonly excitationDirection: number | null;
  /** Neutral element loads not drawn, `kind -> count` (empty for OpenSees patterns). */
  readonly undrawn: ReadonlyMap<string, number>;
}

/** A pattern as parsed from the model: all but its series factor, which `factorAt` gives for a time. */
interface ParsedPattern extends ResolvedPatternData {
  readonly factorAt: (time: number | null) => SeriesFactor;
}

/** The notice for active patterns whose λ(t) the viewer refused at the step shown; `null` when none. */
export function seriesNotice(patterns: readonly ResolvedPatternData[]): string | null {
  const parts = patterns.filter((p) => p.entry.seriesRefusal !== null).map((p) => `${p.entry.title}: ${p.entry.seriesRefusal}`);
  return parts.length > 0 ? `Loads not drawn, λ(t) not evaluated: ${parts.join("; ")}.` : null;
}

/** Parsing the load tables is the summary's cost, and nothing it reads changes with the step. */
const parsedPatterns = memoSelector(
  (s: State, activeStageIndex: number | null) => [s.definitions, s.neutralLoads, s.decls, s.blocks, s.ndm, s.loads, activeStageIndex] as const,
  (_key, s, activeStageIndex): readonly ParsedPattern[] => parsePatterns(s, activeStageIndex),
);

export function collectResolvedPatterns(s: State): {
  /** The parsed patterns: the same array while nothing parsing reads changes (state/loads.ts's summary keys on it). */
  readonly parsed: readonly ResolvedPatternData[];
  readonly patterns: readonly ResolvedPatternData[];
  readonly activeStageIndex: number | null;
  readonly activeStageLabel: string;
  readonly time: number | null;
  readonly units: LoadsUnitLabels;
} {
  const units = loadsUnitsOf(s);
  const { index: activeStageIndex, label: activeStageLabel, time } = resolveActiveStage(s);
  const parsed = parsedPatterns(s, activeStageIndex);
  const patterns = parsed.map((p): ResolvedPatternData => {
    const res = p.factorAt(time);
    const seriesFactor = res.ok ? res.factor : 0;
    const seriesRefusal = res.ok ? null : res.reason;
    return seriesFactor === p.entry.seriesFactor && seriesRefusal === p.entry.seriesRefusal ? p : { ...p, entry: { ...p.entry, seriesFactor, seriesRefusal } };
  });
  return { parsed, patterns, activeStageIndex, activeStageLabel, time, units };
}

/** The load patterns and neutral cases of the model, as the stage shown activates them. */
function parsePatterns(s: State, activeStageIndex: number | null): readonly ParsedPattern[] {
  // No stage picked shows the global patterns, before any stage's remove_sp.
  const removedSpStage = removedSpStageMapUpTo(s, activeStageIndex ?? -1);
  const is2D = s.ndm.ndm === 2;
  const defs = s.definitions;
  const selected = s.loads.selectedPatterns ? new Set(s.loads.selectedPatterns) : null;

  const scaleBySeries = s.loads.scaleBySeries;
  const out: ParsedPattern[] = [];

  const addOpsPattern = (pat: DefObject, stageLabel: string, stageIndex: number) => {
    const d = defs ? declOfTag(defs, "pattern", pat.tag) : null;
    const title = d ? d.name || d.key.split("/").slice(2).join("/") || d.key : pat.groupName;

    const roleAttr = pat.attrs["role"];
    const role = typeof roleAttr === "string" ? roleAttr : null;
    const synth = d?.synth ?? role === "support_reaction";

    const nodalLoads = parseOpsPatternNodalLoads(s, pat.tables["loads"], is2D);
    const { loads: elementLoads, undrawn } = parseOpsPatternElementLoads(pat.tables["element_loads"], is2D);
    let undrawnCount = 0;
    for (const n of undrawn.values()) undrawnCount += n;
    const spsRegular = parsePatternSps(s, pat.tables["sps"], removedSpStage, stageIndex, false);
    const spsHolds = parsePatternSps(s, pat.tables["sp_holds"], removedSpStage, stageIndex, true);
    const sps = s.loads.includeSupportReactions ? [...spsRegular, ...spsHolds] : spsRegular;

    let excitationDirection: number | null = null;
    if (pat.type === "UniformExcitation") {
      const dirAttr = pat.attrs["direction"] ?? pat.params[0];
      const dirNum = Number(dirAttr);
      if (Number.isInteger(dirNum) && dirNum >= 1 && dirNum <= 6) {
        excitationDirection = dirNum;
      }
    }

    let nodalForcesCount = 0;
    let nodalMomentsCount = 0;
    for (const nl of nodalLoads) {
      if (Math.hypot(nl.force[0], nl.force[1], nl.force[2]) > 0) nodalForcesCount++;
      if (Math.hypot(nl.moment[0], nl.moment[1], nl.moment[2]) > 0) nodalMomentsCount++;
    }
    const spCount = spsRegular.length + (excitationDirection !== null ? 1 : 0);
    const spHoldsCount = spsHolds.length;
    const elemCount = elementLoads.length + undrawnCount;
    const total = nodalForcesCount + nodalMomentsCount + elemCount + spCount + (s.loads.includeSupportReactions ? spHoldsCount : 0);

    const isSupportReaction = role === "support_reaction" || (nodalForcesCount === 0 && nodalMomentsCount === 0 && elemCount === 0 && spCount === 0 && spHoldsCount > 0);
    const series = defs ? resolvePatternSeries(defs, pat) : null;
    const seriesLabel = defs && series?.ok ? declOfTag(defs, "timeSeries", series.series.tag)?.name || series.series.groupName : null;
    // Off a results step (t null), or with series scaling off, the loads are drawn nominal (1x).
    const factorAt = (t: number | null): SeriesFactor => {
      if (!scaleBySeries || t === null) return { ok: true, factor: 1 };
      return defs ? evaluatePatternFactor(defs, pat, t) : { ok: false, reason: "the model has no /opensees definitions" };
    };

    let active: boolean;
    if (selected !== null) {
      active = selected.has(pat.path);
    } else {
      // Stages accumulate (no change kind removes a pattern), so stage k shows the
      // global patterns and those of stages 0..k. With no stage picked only the
      // global patterns are on: every stage at once is no state the model is in.
      const inStage = activeStageIndex === null ? stageIndex === -1 : stageIndex <= activeStageIndex;
      const allowedRole = !isSupportReaction || s.loads.includeSupportReactions;
      active = inStage && allowedRole && total > 0;
    }

    out.push({
      entry: {
        id: pat.path,
        zone: "opensees",
        title,
        stage: stageLabel,
        stageIndex,
        type: pat.type,
        tag: pat.tag,
        role,
        synth,
        seriesFactor: 1,
        seriesRefusal: null,
        seriesLabel,
        active,
        counts: {
          nodalForces: nodalForcesCount,
          nodalMoments: nodalMomentsCount,
          elementLoads: elemCount,
          sps: spCount,
          spHolds: spHoldsCount,
          total,
        },
      },
      nodalLoads,
      elementLoads,
      sps,
      excitationDirection,
      undrawn,
      factorAt,
    });
  };

  if (defs) {
    for (const p of defs.patterns) addOpsPattern(p, "global", -1);
    for (const st of defs.stages) {
      const stLabel = `stage ${st.index} · ${st.name}`;
      for (const p of st.patterns) addOpsPattern(p, stLabel, st.index);
    }
  }

  // Neutral `/loads/{nodal,element,sp}/{case}`. The bridge turns these cases into
  // the OpenSees patterns above under its own names (`Plain_<tag>`), so no name
  // match can pair them: with any OpenSees pattern present the neutral cases
  // start off, or every load would be counted twice.
  const hasOps = out.length > 0;
  const nl = s.neutralLoads;
  if (nl) {
    const cases = new Set<string>([
      ...Object.keys(nl.nodal),
      ...Object.keys(nl.element),
      ...Object.keys(nl.sp),
    ]);
    for (const caseName of [...cases].sort()) {
      const id = `neutral:${caseName}`;
      const nodalLoads = parseNeutralNodalLoads(s, nl.nodal[caseName]);
      const { loads: elementLoads, undrawn } = parseNeutralElementLoads(nl.element[caseName]);
      let undrawnCount = 0;
      for (const n of undrawn.values()) undrawnCount += n;
      const sps = parsePatternSps(s, nl.sp[caseName], removedSpStage, -1, false);
      let nodalForcesCount = 0;
      let nodalMomentsCount = 0;
      for (const n of nodalLoads) {
        if (Math.hypot(n.force[0], n.force[1], n.force[2]) > 0) nodalForcesCount++;
        if (Math.hypot(n.moment[0], n.moment[1], n.moment[2]) > 0) nodalMomentsCount++;
      }
      const total = nodalForcesCount + nodalMomentsCount + elementLoads.length + undrawnCount + sps.length;
      if (total === 0) continue;

      const active = selected !== null ? selected.has(id) : !hasOps;
      out.push({
        entry: {
          id,
          zone: "neutral",
          title: caseName,
          stage: "neutral",
          stageIndex: -1,
          type: "Neutral",
          tag: null,
          role: null,
          synth: false,
          seriesFactor: 1,
          seriesRefusal: null,
          seriesLabel: null,
          active,
          counts: {
            nodalForces: nodalForcesCount,
            nodalMoments: nodalMomentsCount,
            elementLoads: elementLoads.length + undrawnCount,
            sps: sps.length,
            spHolds: 0,
            total,
          },
        },
        nodalLoads,
        elementLoads,
        sps,
        excitationDirection: null,
        undrawn,
        // A neutral case carries no timeSeries: it is drawn as declared.
        factorAt: () => ({ ok: true, factor: 1 }),
      });
    }
  }

  return out;
}
