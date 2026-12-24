// Pure Contract 2 AEM state reducer, selectors, 2D/3D rigid-block geometry,
// exact Rodrigues SO(3) transforms (scale applied before exponential, ADR 0142 D5),
// block scalar evaluation (|u|, components, |rot|, |v|, exact rigid-body KE,
// non-vacuous is_debris), contour-ramp block colouring, and colormap-driven
// interface crack/separation overlays.
//
// Pure: no three.js, no DOM, no reader value imports (runs directly in Node tests).

import { AEM_REBAR_STATE_COLORS, AEM_STATE_CODE_COLORS, hexToRgb, themeTokens, type ThemeMode } from "../theme/tokens.ts";
import { fmtValue, NO_DATA_RGB, rampParts, rampT, sampleCmap } from "./contour.ts";
import { ANCHOR, ARROW, ARROW_STRIDE, BAR, loadsColourPalette, thinningLevels } from "./loads.ts";
import type { AemBlockField, AemCrackField, AemFieldInfo, AemStageInfo, AemState, ContourCmap, State } from "./types.ts";
import type { AemEvent } from "./types/events/aem.ts";

/** Categorical 5-state swatches for minor-4 `ON_AEM_INTERFACES/STATE_CODE` (ADR 0142 Slice 5). */
export const AEM_STATE_CODE_SWATCHES: readonly { readonly code: number; readonly label: string; readonly hex: string }[] = [
  { code: 0, label: "intact", hex: AEM_STATE_CODE_COLORS[0] },
  { code: 1, label: "cracked", hex: AEM_STATE_CODE_COLORS[1] },
  { code: 2, label: "cut", hex: AEM_STATE_CODE_COLORS[2] },
  { code: 3, label: "crushed", hex: AEM_STATE_CODE_COLORS[3] },
  { code: 4, label: "separated", hex: AEM_STATE_CODE_COLORS[4] },
];

/** Categorical 3-state swatches for minor-4 `ON_AEM_REBARS/STATE_CODE` (elastic/yielded/ruptured). */
const AEM_REBAR_SWATCHES: readonly [number, number, number][] = [
  hexToRgb(AEM_REBAR_STATE_COLORS[0]), // 0: elastic
  hexToRgb(AEM_REBAR_STATE_COLORS[1]), // 1: yielded
  hexToRgb(AEM_REBAR_STATE_COLORS[2]), // 2: ruptured
];

// -- Block field catalogue & reducer (ADR 0142 D4/D5) -------------------------

const FIELDS_2D: readonly AemFieldInfo[] = [
  { id: "|u|", label: "Displacement |u|", dimension: "L" },
  { id: "ux", label: "Displacement ux", dimension: "L" },
  { id: "uy", label: "Displacement uy", dimension: "L" },
  { id: "rz", label: "Rotation rz", dimension: "rad" },
  { id: "|v|", label: "Velocity |v|", dimension: "L/t" },
  { id: "vx", label: "Velocity vx", dimension: "L/t" },
  { id: "vy", label: "Velocity vy", dimension: "L/t" },
  { id: "KE", label: "Kinetic energy KE", dimension: "F*L" },
  { id: "is_debris", label: "Detached debris", dimension: "" },
];

const FIELDS_3D: readonly AemFieldInfo[] = [
  { id: "|u|", label: "Displacement |u|", dimension: "L" },
  { id: "ux", label: "Displacement ux", dimension: "L" },
  { id: "uy", label: "Displacement uy", dimension: "L" },
  { id: "uz", label: "Displacement uz", dimension: "L" },
  { id: "|rot|", label: "Rotation |rot|", dimension: "rad" },
  { id: "rx", label: "Rotation rx", dimension: "rad" },
  { id: "ry", label: "Rotation ry", dimension: "rad" },
  { id: "rz", label: "Rotation rz", dimension: "rad" },
  { id: "|v|", label: "Velocity |v|", dimension: "L/t" },
  { id: "vx", label: "Velocity vx", dimension: "L/t" },
  { id: "vy", label: "Velocity vy", dimension: "L/t" },
  { id: "vz", label: "Velocity vz", dimension: "L/t" },
  { id: "KE", label: "Kinetic energy KE", dimension: "F*L" },
  { id: "is_debris", label: "Detached debris", dimension: "" },
];

/** Selectable block scalar fields for a 2D or 3D AEM stage. */
export function aemFieldsForDim(ndm: 2 | 3): AemFieldInfo[] {
  return (ndm === 3 ? FIELDS_3D : FIELDS_2D).map((f) => ({ ...f }));
}

/** Default block contour scalar on open: displacement magnitude `|u|`. */
function defaultAemColour(st: AemStageInfo | undefined): AemBlockField | null {
  return st ? "|u|" : null;
}

function fieldOffered(st: AemStageInfo | undefined, colour: AemBlockField): boolean {
  return st !== undefined && st.fields.some((f) => f.id === colour);
}

const lastOutput = (st: AemStageInfo | undefined): number => Math.max(0, (st?.nOutputs ?? 0) - 1);

function settle(a: AemState, stages: AemStageInfo[], keepId: string | null): Pick<AemState, "stage" | "output" | "colour"> {
  const at = keepId === null ? -1 : stages.findIndex((x) => x.id === keepId);
  const stage = at >= 0 ? at : 0;
  const st = stages[stage];
  const output = at >= 0 && a.output < (st?.nOutputs ?? 0) ? a.output : lastOutput(st);
  const colour = a.colour !== null && fieldOffered(st, a.colour) ? a.colour : defaultAemColour(st);
  return { stage, output, colour };
}

/** Pure reducer for the `s.aem` slice (state/reduce.ts delegates here). */
export function reduceAem(a: AemState | null, e: AemEvent): AemState | null {
  switch (e.type) {
    case "aemOpened": {
      if (a && a.path === e.path) return { ...a, status: "loading", error: null };
      return {
        path: e.path,
        status: "loading",
        error: null,
        stages: [],
        unread: [],
        stage: 0,
        output: 0,
        colour: "|u|",
        on: a?.on ?? true,
        initialized: false,
        lastCounts: null,
        frame: null,
      };
    }
    case "aemLoaded": {
      if (!a || a.path !== e.path) throw new Error(`aemLoaded: ${e.path} is not the AEM file being read (${a ? a.path : "none"})`);
      for (const st of e.stages) {
        const n = st.nOutputs;
        if (!Number.isInteger(n) || n < 0 || st.steps.length !== n || st.time.length !== n) {
          throw new RangeError(`aemLoaded: stage ${st.id} says ${n} outputs and carries ${st.steps.length} steps, ${st.time.length} times`);
        }
      }
      const keepId = a.status === "ready" || a.stages.length > 0 ? (a.stages[a.stage]?.id ?? null) : null;
      return { ...a, status: "ready", error: null, stages: e.stages, unread: e.unread, initialized: true, ...settle(a, e.stages, keepId), frame: null };
    }
    case "aemFailed":
      if (!a || a.path !== e.path) throw new Error(`aemFailed: ${e.path} is not the AEM file being read (${a ? a.path : "none"})`);
      return { ...a, status: "failed", error: e.error, stages: [], unread: [], lastCounts: null, frame: null };
    case "aemClosed":
      return null;
    case "setAemStage": {
      if (!a || a.status !== "ready") throw new Error("setAemStage: no AEM stages are read");
      if (!Number.isInteger(e.stage) || e.stage < 0 || e.stage >= a.stages.length) {
        throw new RangeError(`setAemStage: ${e.stage} is not an AEM stage (0..${a.stages.length - 1})`);
      }
      if (e.stage === a.stage) return a;
      const st = a.stages[e.stage]!;
      const colour = a.colour !== null && fieldOffered(st, a.colour) ? a.colour : defaultAemColour(st);
      return { ...a, stage: e.stage, output: lastOutput(st), colour, lastCounts: null, frame: null };
    }
    case "setAemOutput": {
      if (!a || a.status !== "ready") throw new Error("setAemOutput: no AEM stages are read");
      const n = a.stages[a.stage]?.nOutputs ?? 0;
      if (!Number.isInteger(e.output) || e.output < 0 || e.output >= n) {
        throw new RangeError(`setAemOutput: output ${e.output} is outside the stage's ${n} outputs`);
      }
      return e.output === a.output ? a : { ...a, output: e.output };
    }
    case "setAemColour": {
      if (!a || a.status !== "ready") throw new Error("setAemColour: no AEM stages are read");
      if (e.colour !== null && !fieldOffered(a.stages[a.stage], e.colour)) {
        const st = a.stages[a.stage];
        throw new RangeError(`setAemColour: ${JSON.stringify(e.colour)} is not offered on this AEM stage (${st ? st.fields.map((f) => f.id).join(", ") : "none"})`);
      }
      return e.colour === a.colour ? a : { ...a, colour: e.colour };
    }
    case "setAemOn":
      if (typeof e.on !== "boolean") throw new TypeError(`setAemOn: on is ${JSON.stringify(e.on)}`);
      if (!a) throw new Error("setAemOn: no AEM file is open");
      return e.on === a.on ? a : { ...a, on: e.on };
    case "aemFrame": {
      // Nothing wanted any more (the blocks off): no frame is reported, none is left "loading" (ADR 0145 D5).
      if (e.frame === null) return a && a.frame !== null ? { ...a, frame: null } : a;
      if (!a || a.status !== "ready" || e.frame.stage !== a.stage || e.frame.output !== a.output) return a;
      const f = e.frame;
      if (!Number.isInteger(f.blocks) || f.blocks < 0 || !Number.isInteger(f.noValue) || f.noValue < 0 || f.noValue > f.blocks) {
        throw new RangeError(`aemFrame: ${f.noValue} without a value of ${f.blocks} blocks`);
      }
      const lastCounts =
        f.status === "ready"
          ? { intact: f.intactInterfaces, cracked: f.crackedInterfaces, separated: f.separatedInterfaces }
          : a.lastCounts;
      return { ...a, frame: f, lastCounts };
    }
    default: {
      const unknown: never = e;
      throw new Error(`reduceAem: unknown event ${JSON.stringify(unknown)}`);
    }
  }
}

// -- Selectors for scale chrome, Cracks card, Deformed card & banner ----------

/** Colour scale descriptor for `#aem-scale` (mirrors `ParticleScale`). */
export interface AemScale {
  readonly title: string;
  readonly tooltip: string;
  readonly cmap: ContourCmap;
  readonly ticks: string[];
  readonly range: string;
  readonly noValue: string | null;
}

const fmtShort = (x: number): string => (x === 0 ? "0" : Math.abs(x) >= 1e4 || Math.abs(x) < 1e-3 ? x.toExponential(3) : String(Number(x.toPrecision(4))));
const baseName = (p: string): string => p.split(/[\\/]/).pop() ?? p;

/** Active AEM stage descriptor, or null when no AEM stage is ready. */
export function activeAemStage(s: Pick<State, "aem">): AemStageInfo | null {
  const a = s.aem;
  if (!a || a.status !== "ready") return null;
  return a.stages[a.stage] ?? null;
}

/** Whether the active AEM stage carries interfaces for the unified Cracks card (`panels/cracks.ts`). */
export interface AemCrackSummary {
  readonly stageName: string;
  readonly ndm: 2 | 3;
  readonly numInterfaces: number;
  readonly intact: number;
  readonly cracked: number;
  readonly separated: number;
  readonly hasCrackWidth: boolean;
  readonly hasStateCode: boolean;
  readonly maxCrackWidth: number | null;
  readonly stateCounts: readonly [number, number, number, number, number] | null;
  readonly unitLength: string | null;
}

export function aemCracksOf(s: Pick<State, "aem">): AemCrackSummary | null {
  const st = activeAemStage(s);
  if (!st || !st.hasInterfaces || st.numInterfaces === 0) return null;
  const f = s.aem?.frame;
  const cached = s.aem?.lastCounts ?? null;
  const intact = f?.status === "ready" ? f.intactInterfaces : (cached?.intact ?? st.numInterfaces);
  const cracked = f?.status === "ready" ? f.crackedInterfaces : (cached?.cracked ?? 0);
  const separated = f?.status === "ready" ? f.separatedInterfaces : (cached?.separated ?? 0);
  return {
    stageName: st.name,
    ndm: st.ndm,
    numInterfaces: st.numInterfaces,
    intact,
    cracked,
    separated,
    hasCrackWidth: st.hasCrackWidth === true,
    hasStateCode: st.hasStateCode === true,
    maxCrackWidth: f?.status === "ready" ? (f.maxCrackWidth ?? null) : null,
    stateCounts: f?.status === "ready" ? (f.stateCounts ?? null) : null,
    unitLength: st.unitLength ?? null,
  };
}

/** Whether the active AEM stage carries minor-4 rebars or active contacts for the Springs card (`panels/springs.ts`). */
export interface AemSpringsSummary {
  readonly numRebars: number;
  readonly yieldedRebars: number;
  readonly rupturedRebars: number;
  readonly hasContacts: boolean;
  readonly activeContacts: number;
  readonly unitForce: string | null;
}

export function aemSpringsOf(s: Pick<State, "aem">): AemSpringsSummary | null {
  const st = activeAemStage(s);
  if (!st) return null;
  const numRebars = st.numRebars ?? 0;
  const hasContacts = st.hasContacts === true;
  if (numRebars === 0 && !hasContacts) return null;
  const f = s.aem?.frame;
  return {
    numRebars,
    yieldedRebars: f?.status === "ready" ? (f.yieldedRebars ?? 0) : 0,
    rupturedRebars: f?.status === "ready" ? (f.rupturedRebars ?? 0) : 0,
    hasContacts,
    activeContacts: f?.status === "ready" ? f.activeContacts : 0,
    unitForce: st.unitForce ?? null,
  };
}

/** Colour scale chrome data for the AEM block contour, or null when plain/hidden. */
export function aemScaleOf(s: Pick<State, "aem" | "contour">): AemScale | null {
  const a = s.aem;
  const st = activeAemStage(s);
  if (!a || !st || !a.on || st.nOutputs === 0 || a.colour === null) return null;
  const f = a.frame;
  if (!f || f.status !== "ready") return null;
  const field = st.fields.find((x) => x.id === a.colour);
  if (!field) return null;
  const cmap = s.contour.cmap;
  const { levels } = rampParts(cmap);
  let ticks: string[];
  if (f.range === null) {
    ticks = ["no finite value"];
  } else if (f.range.min === f.range.max) {
    ticks = [fmtValue(f.range.min), "(constant)"];
  } else {
    const frac = levels >= 2 && levels <= 8 ? Array.from({ length: levels + 1 }, (_, k) => k / levels) : [0, 0.25, 0.5, 0.75, 1];
    ticks = frac.map((t) => fmtValue(f.range!.min + (f.range!.max - f.range!.min) * t));
  }
  const rangeText =
    f.range === null
      ? `step ${st.steps[a.output] ?? a.output} · no finite value`
      : `step ${st.steps[a.output] ?? a.output} (t = ${fmtShort(st.time[a.output] ?? 0)}) · ${fmtValue(f.range.min)} .. ${fmtValue(f.range.max)}`;
  return {
    title: `AEM · ${field.label}`,
    tooltip: `${st.ndm}D AEM rigid blocks coloured by ${field.label} (${a.colour})`,
    cmap,
    ticks,
    range: rangeText,
    noValue: f.noValue > 0 ? `${f.noValue.toLocaleString()} of ${f.blocks.toLocaleString()} no value` : null,
  };
}

/** Banner notice lines for `s.aem` (mirrors `particleNotices`). */
export function aemNotices(s: Pick<State, "aem">): string[] {
  const a = s.aem;
  if (a === null) return [];
  const name = baseName(a.path);
  const out: string[] = [];
  if (a.status === "failed") return [`AEM not drawn: ${name}: ${a.error ?? "the read failed"}.`];
  if (a.status === "loading" && a.stages.length === 0) return [];
  for (const u of a.unread) out.push(`AEM of ${u.stage} not drawn: ${u.reason}.`);
  const st = a.stages[a.stage];
  if (!st) return out;
  // Round 14 Y2: surface a clear notice when block geometry was synthesized without -aemModel.
  if (st.geometrySource === "synthesized") {
    out.push(`AEM (${st.name}): block outlines are synthesized from interface faces (pass -aemModel for exact Contract 1 geometry).`);
  }
  if (st.torn) out.push(`AEM of ${st.name}: ${st.nOutputs} output${st.nOutputs === 1 ? "" : "s"} read; ${st.torn}.`);
  if (st.nOutputs === 0) {
    out.push(`AEM of ${st.name}: no output was committed, so none is drawn.`);
    return out;
  }
  const f = a.frame;
  if (f?.status === "failed") {
    out.push(`AEM output ${a.output} of ${st.name} not drawn: ${f.error ?? "the read failed"}.`);
    return out;
  }
  if (!a.on) return out;
  const where = `output ${a.output + 1} of ${st.nOutputs} (step ${st.steps[a.output]}, t = ${fmtShort(st.time[a.output]!)})`;
  if (f?.status !== "ready") {
    out.push(`AEM (${st.ndm}D): ${where}, ${st.numBlocks.toLocaleString()} blocks.`);
    return out;
  }
  const col = a.colour === null ? "plain colour" : f.range ? `${a.colour}: ${fmtShort(f.range.min)} to ${fmtShort(f.range.max)}` : `${a.colour}: no finite value`;
  const blkText =
    f.activeBlocks !== undefined && f.activeBlocks < f.blocks
      ? `${f.activeBlocks.toLocaleString()}/${f.blocks.toLocaleString()} active blocks`
      : `${f.blocks.toLocaleString()} blocks`;
  const ifcNote = st.hasInterfaces ? ` · interfaces ${f.intactInterfaces} intact, ${f.crackedInterfaces} cracked, ${f.separatedInterfaces} separated` : "";
  const debNote = f.debrisBlocks > 0 ? ` · ${f.debrisBlocks} debris` : "";
  const conNote = f.activeContacts > 0 ? ` · ${f.activeContacts} contacts` : "";
  const ebNote = f.domainEnergy ? ` · energy ERR ${fmtShort(f.domainEnergy.err)}%` : "";
  out.push(`AEM (${st.ndm}D): ${where}, ${blkText} (${col})${ifcNote}${debNote}${conNote}${ebNote}.`);
  return out;
}

// -- Pure geometry, kinematics, scalar & overlay builders ---------------------

/** Static Contract 2 AEM model arrays (structural match to `LadrunoAemModel`). */
export interface AemModelData {
  readonly ndm: 2 | 3;
  readonly formatMinorVersion?: number;
  readonly geometrySource?: "contract1" | "synthesized" | null;
  readonly blockIds: Float64Array;
  readonly centroid0: Float64Array;
  readonly mass: Float64Array;
  readonly inertia: Float64Array;
  readonly vertexOffsets: Float64Array;
  readonly localVertices: Float64Array;
  readonly thickness: Float64Array | null;
  readonly interfaces: {
    readonly ids: Float64Array;
    readonly blockPairs: Float64Array;
    readonly faceSegments: Float64Array | null;
    readonly faceQuads: Float64Array | null;
    readonly numSprings: Float64Array;
  } | null;
  readonly rebars?: {
    readonly ids: Float64Array;
    readonly ifaceIndex: Float64Array;
    readonly anchor0: Float64Array;
    readonly axis0: Float64Array;
    readonly area: Float64Array;
  } | null;
}

/** Single-frame Contract 2 AEM output arrays (structural match to `LadrunoAemOutput`). */
export interface AemStepData {
  readonly output: number;
  readonly step: number;
  readonly time: number;
  readonly displacement: Float64Array;
  readonly velocity: Float64Array;
  readonly active?: Uint8Array | null;
  readonly energy: Float64Array;
  readonly domainEnergy?: {
    readonly components: string[];
    readonly values: Float64Array;
  } | null;
  readonly activeContacts: number;
  readonly interfaces: {
    readonly damage: Float64Array;
    readonly separated: Uint8Array;
    readonly crackWidth?: Float64Array | null;
    readonly force?: Float64Array | null;
    readonly stateCode?: Uint8Array | null;
  } | null;
  readonly rebars?: {
    readonly strain: Float64Array;
    readonly stress: Float64Array;
    readonly stateCode: Uint8Array;
  } | null;
  readonly contacts?: {
    readonly points: Float64Array;
    readonly force: Float64Array;
    readonly pairIds: Float64Array;
  } | null;
}

type AemInterfaceStatus = "intact" | "cracked" | "separated";

/** Pre-counted buffer sizes, per-block triangle spans, and undeformed bounds. */
export interface AemBlockLayout {
  readonly numBlocks: number;
  readonly numTriangles: number;
  readonly numEdges: number;
  /** Per-block triangle index offsets into `capIndices` (length `numBlocks + 1`, in triples * 3). */
  readonly capOffsets: Uint32Array;
  /** Local vertex index triples `(i0, i1, i2)` per block (2D cap tris or 3D surface tris). */
  readonly capIndices: Uint32Array;
  /** Per-block rendered triangle start offsets (length `numBlocks + 1`, in triangle count). */
  readonly blockTriStarts: Uint32Array;
  /** For `ndm === 3`: per-block edge index offsets into `edgeIndices` (length `numBlocks + 1`). */
  readonly edgeOffsets?: Uint32Array;
  /** For `ndm === 3`: local vertex index pairs `(i0, i1)` for unique polyhedral outline edges. */
  readonly edgeIndices?: Uint32Array;
  readonly center: readonly [number, number, number];
  readonly radius: number;
}

/** Pre-allocated buffers reused across frames by `AemLayer` (zero per-frame allocations). */
export interface AemInterfaceOverlayBuffers {
  readonly linePositions: Float32Array;
  readonly lineColors: Float32Array;
  readonly ribbonPositions: Float32Array;
  readonly ribbonColors: Float32Array;
}

interface AemInterfaceOverlay {
  readonly linePositions: Float32Array;
  readonly lineColors: Float32Array;
  readonly lineVertexCount: number;
  readonly ribbonPositions: Float32Array;
  readonly ribbonColors: Float32Array;
  readonly ribbonVertexCount: number;
  readonly counts: {
    readonly intact: number;
    readonly cracked: number;
    readonly separated: number;
  };
  readonly stateCounts: readonly [number, number, number, number, number] | null;
  readonly maxCrackWidth: number | null;
}

interface AemCrackOverlayOptions {
  readonly cmap: ContourCmap;
  readonly minDamage: number;
  readonly theme: ThemeMode;
  readonly field?: AemCrackField;
  readonly minOpening?: number;
}

const AEM_CRACK_DAMAGE_EPS = 1e-6;

const toLinear = (c: number): number => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);

/** Classify one interface from its damage and separation flag. */
export function classifyAemInterface(damage: number, separated: number): AemInterfaceStatus {
  if (separated !== 0) return "separated";
  if (Number.isFinite(damage) && damage > AEM_CRACK_DAMAGE_EPS) return "cracked";
  return "intact";
}

/** Transform one 2D block-local point `(vx, vy)` via `x0 + scale * u + R(scale * rz) @ v_local`. */
function transformLocalPoint2D(
  x0: number,
  y0: number,
  ux: number,
  uy: number,
  rz: number,
  vx: number,
  vy: number,
  scale = 1.0,
): [number, number] {
  const th = scale * rz;
  const c = Math.cos(th);
  const s = Math.sin(th);
  const cx = x0 + scale * ux;
  const cy = y0 + scale * uy;
  return [cx + c * vx - s * vy, cy + s * vx + c * vy];
}

/** Exact 3x3 Rodrigues SO(3) rotation matrix `ExpSO3(rx, ry, rz)` row-major into `out[off..off+8]`. */
function writeRodriguesMatrix(rx: number, ry: number, rz: number, out: Float64Array, off: number): void {
  const th2 = rx * rx + ry * ry + rz * rz;
  let a: number;
  let b: number;
  if (th2 < 1e-12) {
    const th4 = th2 * th2;
    a = 1 - th2 / 6 + th4 / 120;
    b = 0.5 - th2 / 24 + th4 / 720;
  } else {
    const th = Math.sqrt(th2);
    const sh = Math.sin(0.5 * th);
    a = Math.sin(th) / th;
    b = (2 * sh * sh) / th2;
  }
  out[off] = 1 - b * (ry * ry + rz * rz);
  out[off + 1] = b * rx * ry - a * rz;
  out[off + 2] = b * rx * rz + a * ry;
  out[off + 3] = b * rx * ry + a * rz;
  out[off + 4] = 1 - b * (rx * rx + rz * rz);
  out[off + 5] = b * ry * rz - a * rx;
  out[off + 6] = b * rx * rz - a * ry;
  out[off + 7] = b * ry * rz + a * rx;
  out[off + 8] = 1 - b * (rx * rx + ry * ry);
}

/**
 * Detached-debris boolean mask `(nb,)` (`1` = detached, `0` = attached or isolated):
 * `1` iff the block has at least one touching interface and ALL of its touching
 * interfaces are separated (ADR 0142 D4). Uses 0-based positional `BLOCK_PAIRS`.
 */
export function computeAemDebrisMask(model: AemModelData, step: AemStepData | null): Uint8Array {
  const nb = model.blockIds.length;
  const out = new Uint8Array(nb);
  const ifc = model.interfaces;
  const sep = step?.interfaces?.separated ?? null;
  if (!ifc || !sep || ifc.ids.length === 0) return out;
  const touched = new Uint8Array(nb);
  const intact = new Uint8Array(nb);
  const ni = ifc.ids.length;
  for (let m = 0; m < ni; m++) {
    const bi = Math.trunc(ifc.blockPairs[m * 2]!);
    const bj = Math.trunc(ifc.blockPairs[m * 2 + 1]!);
    const isSep = sep[m]! !== 0;
    if (bi >= 0 && bi < nb) {
      touched[bi] = 1;
      if (!isSep) intact[bi] = 1;
    }
    if (bj >= 0 && bj < nb) {
      touched[bj] = 1;
      if (!isSep) intact[bj] = 1;
    }
  }
  const active = step?.active ?? null;
  for (let e = 0; e < nb; e++) {
    if (active && active[e] === 0) continue;
    if (touched[e] === 1 && intact[e] === 0) out[e] = 1;
  }
  return out;
}

/**
 * Compute per-block scalar `(nb,)` for contouring (ADR 0142 D4/D5):
 * - `|u|`, `ux`, `uy`, `uz`, `|rot|`, `rx`, `ry`, `rz`, `|v|`, `vx`, `vy`, `vz`
 * - `KE`: exact spatial rigid-body kinetic energy (3D uses `w_body = R^T w_sp`, `R = ExpSO3(rotvec)`)
 * - `is_debris`: `1.0` for detached debris blocks, `0.0` otherwise (never vacuous for isolated blocks)
 */
export function computeAemBlockScalar(model: AemModelData, step: AemStepData | null, field: AemBlockField): Float64Array {
  const nb = model.blockIds.length;
  const out = new Float64Array(nb);
  if (!step) return out;
  const ndm = model.ndm;
  const ndof = ndm === 2 ? 3 : 6;
  const disp = step.displacement;
  const vel = step.velocity;

  const active = step.active ?? null;
  if (field === "is_debris") {
    const mask = computeAemDebrisMask(model, step);
    for (let e = 0; e < nb; e++) out[e] = active && active[e] === 0 ? NaN : mask[e]!;
    return out;
  }

  if (field === "KE") {
    const rot = new Float64Array(9);
    for (let e = 0; e < nb; e++) {
      if (active && active[e] === 0) {
        out[e] = NaN;
        continue;
      }
      const m = model.mass[e]!;
      const off = e * ndof;
      if (ndm === 2) {
        const vx = vel[off]!, vy = vel[off + 1]!, wz = vel[off + 2]!;
        const iz = model.inertia[e]!;
        out[e] = 0.5 * m * (vx * vx + vy * vy) + 0.5 * iz * wz * wz;
      } else {
        const vx = vel[off]!, vy = vel[off + 1]!, vz = vel[off + 2]!;
        const wx = vel[off + 3]!, wy = vel[off + 4]!, wz = vel[off + 5]!;
        writeRodriguesMatrix(disp[off + 3]!, disp[off + 4]!, disp[off + 5]!, rot, 0);
        // w_body = R^T * w_spatial
        const wbx = rot[0]! * wx + rot[3]! * wy + rot[6]! * wz;
        const wby = rot[1]! * wx + rot[4]! * wy + rot[7]! * wz;
        const wbz = rot[2]! * wx + rot[5]! * wy + rot[8]! * wz;
        const ixx = model.inertia[e * 3]!, iyy = model.inertia[e * 3 + 1]!, izz = model.inertia[e * 3 + 2]!;
        out[e] = 0.5 * m * (vx * vx + vy * vy + vz * vz) + 0.5 * (ixx * wbx * wbx + iyy * wby * wby + izz * wbz * wbz);
      }
    }
    return out;
  }

  for (let e = 0; e < nb; e++) {
    if (active && active[e] === 0) {
      out[e] = NaN;
      continue;
    }
    const off = e * ndof;
    switch (field) {
      case "|u|":
        out[e] = ndm === 2 ? Math.hypot(disp[off]!, disp[off + 1]!) : Math.hypot(disp[off]!, disp[off + 1]!, disp[off + 2]!);
        break;
      case "ux": out[e] = disp[off]!; break;
      case "uy": out[e] = disp[off + 1]!; break;
      case "uz": out[e] = ndm === 3 ? disp[off + 2]! : 0; break;
      case "|rot|":
        out[e] = ndm === 2 ? Math.abs(disp[off + 2]!) : Math.hypot(disp[off + 3]!, disp[off + 4]!, disp[off + 5]!);
        break;
      case "rx": out[e] = ndm === 3 ? disp[off + 3]! : 0; break;
      case "ry": out[e] = ndm === 3 ? disp[off + 4]! : 0; break;
      case "rz": out[e] = ndm === 2 ? disp[off + 2]! : disp[off + 5]!; break;
      case "|v|":
        out[e] = ndm === 2 ? Math.hypot(vel[off]!, vel[off + 1]!) : Math.hypot(vel[off]!, vel[off + 1]!, vel[off + 2]!);
        break;
      case "vx": out[e] = vel[off]!; break;
      case "vy": out[e] = vel[off + 1]!; break;
      case "vz": out[e] = ndm === 3 ? vel[off + 2]! : 0; break;
    }
  }
  return out;
}

/** Finite min/max and non-finite count for a per-block scalar array (excluding inactive blocks). */
export function aemScalarRange(
  values: Float64Array,
  field?: AemBlockField,
  active?: Uint8Array | null,
): { range: { min: number; max: number } | null; noValue: number } {
  if (field === "is_debris") return { range: { min: 0, max: 1 }, noValue: 0 };
  let min = Infinity;
  let max = -Infinity;
  let noValue = 0;
  for (let i = 0; i < values.length; i++) {
    if (active && active[i] === 0) continue;
    const v = values[i]!;
    if (!Number.isFinite(v)) {
      noValue++;
      continue;
    }
    if (v < min) min = v;
    if (v > max) max = v;
  }
  return { range: min <= max ? { min, max } : null, noValue };
}

/**
 * Fill per-triangle-vertex linear RGB colours `(numTriangles * 9)` in place via
 * the shared contour colormap (`sampleCmap`, `NO_DATA_RGB`), or plain colour when
 * `scalar === null`. Returns the number of blocks with no finite value.
 */
export function fillAemBlockColors(
  layout: AemBlockLayout,
  scalar: Float64Array | null,
  range: { min: number; max: number } | null,
  cmap: ContourCmap,
  plainLinear: readonly [number, number, number],
  out: Float32Array,
): number {
  const nb = layout.numBlocks;
  const noneR = toLinear(NO_DATA_RGB[0]);
  const noneG = toLinear(NO_DATA_RGB[1]);
  const noneB = toLinear(NO_DATA_RGB[2]);
  let noValue = 0;

  for (let e = 0; e < nb; e++) {
    let r: number;
    let g: number;
    let b: number;
    if (scalar === null) {
      r = plainLinear[0];
      g = plainLinear[1];
      b = plainLinear[2];
    } else {
      const v = scalar[e]!;
      if (!Number.isFinite(v) || range === null) {
        r = noneR;
        g = noneG;
        b = noneB;
        noValue++;
      } else {
        const s = sampleCmap(cmap, rampT(v, range.min, range.max));
        r = toLinear(s[0]);
        g = toLinear(s[1]);
        b = toLinear(s[2]);
      }
    }
    const t0 = layout.blockTriStarts[e]!;
    const t1 = layout.blockTriStarts[e + 1]!;
    for (let t = t0; t < t1; t++) {
      const base = t * 9;
      out[base] = r; out[base + 1] = g; out[base + 2] = b;
      out[base + 3] = r; out[base + 4] = g; out[base + 5] = b;
      out[base + 6] = r; out[base + 7] = g; out[base + 8] = b;
    }
  }
  return noValue;
}

/** Ear-clipping triangulation of a simple 2D polygon (convex or concave). */
function triangulatePolygon2D(localVertices: Float64Array, vStart: number, k: number): number[] {
  if (k < 3) return [];
  if (k === 3) return [0, 1, 2];

  const vx = (i: number): number => localVertices[(vStart + i) * 2]!;
  const vy = (i: number): number => localVertices[(vStart + i) * 2 + 1]!;

  let area2 = 0;
  for (let i = 0; i < k; i++) {
    const j = (i + 1) % k;
    area2 += vx(i) * vy(j) - vx(j) * vy(i);
  }
  const orient = area2 >= 0 ? 1 : -1;
  const eps = 1e-12 * Math.max(Math.abs(area2), 1);

  const cross2 = (a: number, b: number, c: number): number =>
    orient * ((vx(b) - vx(a)) * (vy(c) - vy(a)) - (vy(b) - vy(a)) * (vx(c) - vx(a)));

  const pointInTri = (p: number, a: number, b: number, c: number): boolean =>
    cross2(a, b, p) >= -eps && cross2(b, c, p) >= -eps && cross2(c, a, p) >= -eps;

  const ring: number[] = [];
  for (let i = 0; i < k; i++) ring.push(i);

  const out: number[] = [];
  let guard = k * k + 8;
  while (ring.length > 3 && guard-- > 0) {
    const n = ring.length;
    let earPos = -1;
    for (let step = 0; step < n; step++) {
      const i = (step + 1) % n;
      const prev = ring[(i + n - 1) % n]!;
      const curr = ring[i]!;
      const next = ring[(i + 1) % n]!;
      if (cross2(prev, curr, next) <= eps) continue;
      let containsOther = false;
      for (let j = 0; j < n; j++) {
        const cand = ring[j]!;
        if (cand === prev || cand === curr || cand === next) continue;
        if (pointInTri(cand, prev, curr, next)) {
          containsOther = true;
          break;
        }
      }
      if (!containsOther) {
        earPos = i;
        break;
      }
    }
    if (earPos < 0) {
      let bestCross = -Infinity;
      earPos = 0;
      for (let i = 0; i < n; i++) {
        const prev = ring[(i + n - 1) % n]!;
        const curr = ring[i]!;
        const next = ring[(i + 1) % n]!;
        const cVal = cross2(prev, curr, next);
        if (cVal > bestCross) {
          bestCross = cVal;
          earPos = i;
        }
      }
    }
    const prev = ring[(earPos + n - 1) % n]!;
    const curr = ring[earPos]!;
    const next = ring[(earPos + 1) % n]!;
    if (orient > 0) out.push(prev, curr, next);
    else out.push(prev, next, curr);
    ring.splice(earPos, 1);
  }
  if (ring.length === 3) {
    if (orient > 0) out.push(ring[0]!, ring[1]!, ring[2]!);
    else out.push(ring[0]!, ring[2]!, ring[1]!);
  }
  return out;
}

const HEX_TRIS: readonly number[] = [
  0, 3, 2, 0, 2, 1,
  4, 5, 6, 4, 6, 7,
  0, 1, 5, 0, 5, 4,
  2, 3, 7, 2, 7, 6,
  1, 2, 6, 1, 6, 5,
  3, 0, 4, 3, 4, 7,
];

const HEX_EDGES: readonly number[] = [
  0, 1, 1, 2, 2, 3, 3, 0,
  4, 5, 5, 6, 6, 7, 7, 4,
  0, 4, 1, 5, 2, 6, 3, 7,
];

const TET_FACES: readonly (readonly [number, number, number, number])[] = [
  [0, 1, 2, 3],
  [0, 1, 3, 2],
  [0, 2, 3, 1],
  [1, 2, 3, 0],
];

const TET_EDGES: readonly number[] = [0, 1, 0, 2, 0, 3, 1, 2, 1, 3, 2, 3];

interface HullFace {
  a: number;
  b: number;
  c: number;
  nx: number;
  ny: number;
  nz: number;
  d: number;
}

function buildPolyhedron3D(localVertices: Float64Array, vStart: number, k: number): { tris: number[]; edges: number[] } {
  if (k < 4) return { tris: [], edges: [] };
  const vx = (i: number): number => localVertices[(vStart + i) * 3]!;
  const vy = (i: number): number => localVertices[(vStart + i) * 3 + 1]!;
  const vz = (i: number): number => localVertices[(vStart + i) * 3 + 2]!;

  if (k === 4) {
    const tris: number[] = [];
    for (const [a, b, c, opp] of TET_FACES) {
      const abx = vx(b) - vx(a), aby = vy(b) - vy(a), abz = vz(b) - vz(a);
      const acx = vx(c) - vx(a), acy = vy(c) - vy(a), acz = vz(c) - vz(a);
      const nx = aby * acz - abz * acy;
      const ny = abz * acx - abx * acz;
      const nz = abx * acy - aby * acx;
      const dot = nx * (vx(opp) - vx(a)) + ny * (vy(opp) - vy(a)) + nz * (vz(opp) - vz(a));
      if (dot > 0) tris.push(a, c, b);
      else tris.push(a, b, c);
    }
    return { tris, edges: Array.from(TET_EDGES) };
  }

  if (k === 8) {
    let mx = 0, my = 0, mz = 0;
    for (let i = 0; i < 8; i++) {
      mx += vx(i); my += vy(i); mz += vz(i);
    }
    mx /= 8; my /= 8; mz /= 8;
    let posCount = 0;
    let negCount = 0;
    for (let t = 0; t < HEX_TRIS.length; t += 3) {
      const a = HEX_TRIS[t]!, b = HEX_TRIS[t + 1]!, c = HEX_TRIS[t + 2]!;
      const abx = vx(b) - vx(a), aby = vy(b) - vy(a), abz = vz(b) - vz(a);
      const acx = vx(c) - vx(a), acy = vy(c) - vy(a), acz = vz(c) - vz(a);
      const nx = aby * acz - abz * acy;
      const ny = abz * acx - abx * acz;
      const nz = abx * acy - aby * acx;
      const dot = nx * ((vx(a) + vx(b) + vx(c)) / 3 - mx) + ny * ((vy(a) + vy(b) + vy(c)) / 3 - my) + nz * ((vz(a) + vz(b) + vz(c)) / 3 - mz);
      if (dot > 0) posCount++;
      else if (dot < 0) negCount++;
    }
    if (posCount === 12) return { tris: Array.from(HEX_TRIS), edges: Array.from(HEX_EDGES) };
    if (negCount === 12) {
      const flipped: number[] = [];
      for (let t = 0; t < HEX_TRIS.length; t += 3) flipped.push(HEX_TRIS[t]!, HEX_TRIS[t + 2]!, HEX_TRIS[t + 1]!);
      return { tris: flipped, edges: Array.from(HEX_EDGES) };
    }
  }

  const i0 = 0;
  let i1 = -1;
  let maxDist2 = -1;
  for (let i = 1; i < k; i++) {
    const dx = vx(i) - vx(i0), dy = vy(i) - vy(i0), dz = vz(i) - vz(i0);
    const d2 = dx * dx + dy * dy + dz * dz;
    if (d2 > maxDist2) { maxDist2 = d2; i1 = i; }
  }
  if (i1 < 0 || maxDist2 <= 0) return { tris: [], edges: [] };
  const scale = Math.sqrt(maxDist2);

  const e01x = vx(i1) - vx(i0), e01y = vy(i1) - vy(i0), e01z = vz(i1) - vz(i0);
  let i2 = -1;
  let maxArea2 = -1;
  for (let i = 0; i < k; i++) {
    if (i === i0 || i === i1) continue;
    const dx = vx(i) - vx(i0), dy = vy(i) - vy(i0), dz = vz(i) - vz(i0);
    const cx = e01y * dz - e01z * dy, cy = e01z * dx - e01x * dz, cz = e01x * dy - e01y * dx;
    const a2 = cx * cx + cy * cy + cz * cz;
    if (a2 > maxArea2) { maxArea2 = a2; i2 = i; }
  }
  if (i2 < 0 || maxArea2 <= 1e-24 * scale * scale * scale * scale) return { tris: [], edges: [] };

  const e02x = vx(i2) - vx(i0), e02y = vy(i2) - vy(i0), e02z = vz(i2) - vz(i0);
  const pnx = e01y * e02z - e01z * e02y, pny = e01z * e02x - e01x * e02z, pnz = e01x * e02y - e01y * e02x;
  const pnLen = Math.hypot(pnx, pny, pnz);
  if (pnLen <= 1e-12 * scale * scale) return { tris: [], edges: [] };

  let i3 = -1;
  let maxVol = -1;
  for (let i = 0; i < k; i++) {
    if (i === i0 || i === i1 || i === i2) continue;
    const h = Math.abs((pnx * (vx(i) - vx(i0)) + pny * (vy(i) - vy(i0)) + pnz * (vz(i) - vz(i0))) / pnLen);
    if (h > maxVol) { maxVol = h; i3 = i; }
  }
  if (i3 < 0 || maxVol <= 1e-10 * scale) return { tris: [], edges: [] };

  const cx = 0.25 * (vx(i0) + vx(i1) + vx(i2) + vx(i3));
  const cy = 0.25 * (vy(i0) + vy(i1) + vy(i2) + vy(i3));
  const cz = 0.25 * (vz(i0) + vz(i1) + vz(i2) + vz(i3));

  const makeFace = (a: number, b: number, c: number): HullFace | null => {
    const abx = vx(b) - vx(a), aby = vy(b) - vy(a), abz = vz(b) - vz(a);
    const acx = vx(c) - vx(a), acy = vy(c) - vy(a), acz = vz(c) - vz(a);
    let nx = aby * acz - abz * acy, ny = abz * acx - abx * acz, nz = abx * acy - aby * acx;
    const len = Math.hypot(nx, ny, nz);
    if (len <= 1e-12 * scale * scale) return null;
    nx /= len; ny /= len; nz /= len;
    const dot = nx * (vx(a) - cx) + ny * (vy(a) - cy) + nz * (vz(a) - cz);
    if (dot < 0) return { a, b: c, c: b, nx: -nx, ny: -ny, nz: -nz, d: -(nx * vx(a) + ny * vy(a) + nz * vz(a)) };
    return { a, b, c, nx, ny, nz, d: nx * vx(a) + ny * vy(a) + nz * vz(a) };
  };

  const faces: HullFace[] = [];
  for (const [a, b, c] of [[i0, i1, i2], [i0, i1, i3], [i0, i2, i3], [i1, i2, i3]] as const) {
    const f = makeFace(a, b, c);
    if (f) faces.push(f);
  }

  const eps = 1e-9 * scale;
  const edgeKey = (u: number, w: number): number => u * k + w;
  for (let p = 0; p < k; p++) {
    if (p === i0 || p === i1 || p === i2 || p === i3) continue;
    const px = vx(p), py = vy(p), pz = vz(p);
    const visible: boolean[] = new Array(faces.length).fill(false);
    let anyVis = false;
    for (let fi = 0; fi < faces.length; fi++) {
      const f = faces[fi]!;
      if (f.nx * px + f.ny * py + f.nz * pz - f.d > eps) { visible[fi] = true; anyVis = true; }
    }
    if (!anyVis) continue;
    const visEdges = new Set<number>();
    const visEdgePairs: [number, number][] = [];
    for (let fi = 0; fi < faces.length; fi++) {
      if (!visible[fi]) continue;
      const f = faces[fi]!;
      for (const pair of [[f.a, f.b], [f.b, f.c], [f.c, f.a]] as [number, number][]) {
        visEdges.add(edgeKey(pair[0], pair[1]));
        visEdgePairs.push(pair);
      }
    }
    let write = 0;
    for (let fi = 0; fi < faces.length; fi++) if (!visible[fi]) faces[write++] = faces[fi]!;
    faces.length = write;
    for (const [u, w] of visEdgePairs) {
      if (visEdges.has(edgeKey(w, u))) continue;
      const nf = makeFace(u, w, p);
      if (nf) faces.push(nf);
    }
  }

  const tris: number[] = [];
  const edgeNormals = new Map<number, [number, number, number][]>();
  for (const f of faces) {
    tris.push(f.a, f.b, f.c);
    for (const [u, w] of [[f.a, f.b], [f.b, f.c], [f.c, f.a]] as [number, number][]) {
      const lo = u < w ? u : w;
      const hi = u < w ? w : u;
      const key = lo * k + hi;
      let list = edgeNormals.get(key);
      if (!list) { list = []; edgeNormals.set(key, list); }
      list.push([f.nx, f.ny, f.nz]);
    }
  }
  const edges: number[] = [];
  for (const [key, norms] of edgeNormals) {
    const lo = Math.floor(key / k);
    const hi = key - lo * k;
    if (norms.length < 2) { edges.push(lo, hi); continue; }
    const n0 = norms[0]!, n1 = norms[1]!;
    if (n0[0] * n1[0] + n0[1] * n1[1] + n0[2] * n1[2] < 1 - 1e-4) edges.push(lo, hi);
  }
  return { tris, edges };
}

/** Pre-count triangle & edge layouts, per-block triangle spans, and undeformed bounding sphere. */
export function buildAemBlockLayout(model: AemModelData): AemBlockLayout {
  const nb = model.blockIds.length;
  let numTriangles = 0;
  let numEdges = 0;
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

  const capOffsets = new Uint32Array(nb + 1);
  const blockTriStarts = new Uint32Array(nb + 1);
  const allCapIndices: number[] = [];

  if (model.ndm === 3) {
    const edgeOffsets = new Uint32Array(nb + 1);
    const allEdgeIndices: number[] = [];
    for (let e = 0; e < nb; e++) {
      capOffsets[e] = allCapIndices.length;
      edgeOffsets[e] = allEdgeIndices.length;
      blockTriStarts[e] = numTriangles;
      const v0 = Math.trunc(model.vertexOffsets[e]!);
      const v1 = Math.trunc(model.vertexOffsets[e + 1]!);
      const k = v1 - v0;
      if (k < 4) continue;
      const { tris, edges } = buildPolyhedron3D(model.localVertices, v0, k);
      for (let t = 0; t < tris.length; t++) allCapIndices.push(tris[t]!);
      for (let ei = 0; ei < edges.length; ei++) allEdgeIndices.push(edges[ei]!);
      numTriangles += tris.length / 3;
      numEdges += edges.length / 2;

      const cx = model.centroid0[e * 3]!, cy = model.centroid0[e * 3 + 1]!, cz = model.centroid0[e * 3 + 2]!;
      for (let j = v0; j < v1; j++) {
        const wx = cx + model.localVertices[j * 3]!;
        const wy = cy + model.localVertices[j * 3 + 1]!;
        const wz = cz + model.localVertices[j * 3 + 2]!;
        if (wx < minX) minX = wx; if (wx > maxX) maxX = wx;
        if (wy < minY) minY = wy; if (wy > maxY) maxY = wy;
        if (wz < minZ) minZ = wz; if (wz > maxZ) maxZ = wz;
      }
    }
    capOffsets[nb] = allCapIndices.length;
    edgeOffsets[nb] = allEdgeIndices.length;
    blockTriStarts[nb] = numTriangles;
    const capIndices = new Uint32Array(allCapIndices);
    const edgeIndices = new Uint32Array(allEdgeIndices);
    if (!Number.isFinite(minX)) {
      return { numBlocks: nb, numTriangles: 0, numEdges: 0, capOffsets, capIndices, blockTriStarts, edgeOffsets, edgeIndices, center: [0, 0, 0], radius: 1 };
    }
    const cx = 0.5 * (minX + maxX), cy = 0.5 * (minY + maxY), cz = 0.5 * (minZ + maxZ);
    const radius = Math.max(Math.hypot(maxX - cx, maxY - cy, maxZ - cz), 1e-6);
    return { numBlocks: nb, numTriangles, numEdges, capOffsets, capIndices, blockTriStarts, edgeOffsets, edgeIndices, center: [cx, cy, cz], radius };
  }

  for (let e = 0; e < nb; e++) {
    capOffsets[e] = allCapIndices.length;
    blockTriStarts[e] = numTriangles;
    const v0 = Math.trunc(model.vertexOffsets[e]!);
    const v1 = Math.trunc(model.vertexOffsets[e + 1]!);
    const k = v1 - v0;
    if (k < 3) continue;
    const tris = triangulatePolygon2D(model.localVertices, v0, k);
    for (let t = 0; t < tris.length; t++) allCapIndices.push(tris[t]!);
    numTriangles += 2 * (tris.length / 3) + 2 * k;
    numEdges += 3 * k;

    const cx = model.centroid0[e * 2]!, cy = model.centroid0[e * 2 + 1]!;
    const hz = 0.5 * (model.thickness?.[e] ?? 1.0);
    if (-hz < minZ) minZ = -hz;
    if (hz > maxZ) maxZ = hz;
    for (let j = v0; j < v1; j++) {
      const wx = cx + model.localVertices[j * 2]!;
      const wy = cy + model.localVertices[j * 2 + 1]!;
      if (wx < minX) minX = wx; if (wx > maxX) maxX = wx;
      if (wy < minY) minY = wy; if (wy > maxY) maxY = wy;
    }
  }
  capOffsets[nb] = allCapIndices.length;
  blockTriStarts[nb] = numTriangles;
  const capIndices = new Uint32Array(allCapIndices);
  if (!Number.isFinite(minX)) {
    return { numBlocks: nb, numTriangles: 0, numEdges: 0, capOffsets, capIndices, blockTriStarts, center: [0, 0, 0], radius: 1 };
  }
  const cx = 0.5 * (minX + maxX), cy = 0.5 * (minY + maxY), cz = 0.5 * (minZ + maxZ);
  const radius = Math.max(Math.hypot(maxX - cx, maxY - cy, maxZ - cz), 1e-6);
  return { numBlocks: nb, numTriangles, numEdges, capOffsets, capIndices, blockTriStarts, center: [cx, cy, cz], radius };
}

/**
 * Write rigid-block triangle and outline-edge positions at `scale`, applying
 * `scale` before the Rodrigues exponential in 3D (`R(scale) = exp([scale * theta]_x)`, ADR 0142 D5).
 */
export function computeAemBlockPositions(
  model: AemModelData,
  displacement: Float64Array | null,
  scale = 1.0,
  layout: AemBlockLayout = buildAemBlockLayout(model),
  outTris?: Float32Array,
  outEdges?: Float32Array,
  active?: Uint8Array | null,
): { triangles: Float32Array; edges: Float32Array } {
  const triangles = outTris && outTris.length === layout.numTriangles * 9 ? outTris : new Float32Array(layout.numTriangles * 9);
  const edges = outEdges && outEdges.length === layout.numEdges * 6 ? outEdges : new Float32Array(layout.numEdges * 6);
  const nb = model.blockIds.length;

  let triOff = 0;
  let edgeOff = 0;
  let wxBuf = new Float64Array(16);
  let wyBuf = new Float64Array(16);
  let wzBuf = new Float64Array(16);

  const pushTri = (ax: number, ay: number, az: number, bx: number, by: number, bz: number, cx: number, cy: number, cz: number): void => {
    triangles[triOff++] = ax; triangles[triOff++] = ay; triangles[triOff++] = az;
    triangles[triOff++] = bx; triangles[triOff++] = by; triangles[triOff++] = bz;
    triangles[triOff++] = cx; triangles[triOff++] = cy; triangles[triOff++] = cz;
  };
  const pushEdge = (ax: number, ay: number, az: number, bx: number, by: number, bz: number): void => {
    edges[edgeOff++] = ax; edges[edgeOff++] = ay; edges[edgeOff++] = az;
    edges[edgeOff++] = bx; edges[edgeOff++] = by; edges[edgeOff++] = bz;
  };
  const zeroSpan = (nTri: number, nEdg: number): void => {
    triangles.fill(0, triOff, triOff + nTri * 9);
    triOff += nTri * 9;
    edges.fill(0, edgeOff, edgeOff + nEdg * 6);
    edgeOff += nEdg * 6;
  };

  if (model.ndm === 3) {
    const edgeOffsets = layout.edgeOffsets;
    const edgeIndices = layout.edgeIndices;
    const rot = new Float64Array(9);
    for (let e = 0; e < nb; e++) {
      const v0 = Math.trunc(model.vertexOffsets[e]!);
      const v1 = Math.trunc(model.vertexOffsets[e + 1]!);
      const k = v1 - v0;
      if (k < 4) continue;
      const triStart = layout.capOffsets[e]!;
      const triEnd = layout.capOffsets[e + 1]!;
      const eStart = edgeOffsets ? edgeOffsets[e]! : 0;
      const eEnd = edgeOffsets ? edgeOffsets[e + 1]! : 0;
      if (active && active[e] === 0) {
        zeroSpan((triEnd - triStart) / 3, (eEnd - eStart) / 2);
        continue;
      }
      if (k > wxBuf.length) { wxBuf = new Float64Array(k); wyBuf = new Float64Array(k); wzBuf = new Float64Array(k); }

      const ux = displacement ? scale * displacement[e * 6]! : 0;
      const uy = displacement ? scale * displacement[e * 6 + 1]! : 0;
      const uz = displacement ? scale * displacement[e * 6 + 2]! : 0;
      const rx = displacement ? scale * displacement[e * 6 + 3]! : 0;
      const ry = displacement ? scale * displacement[e * 6 + 4]! : 0;
      const rz = displacement ? scale * displacement[e * 6 + 5]! : 0;

      writeRodriguesMatrix(rx, ry, rz, rot, 0);
      const r00 = rot[0]!, r01 = rot[1]!, r02 = rot[2]!;
      const r10 = rot[3]!, r11 = rot[4]!, r12 = rot[5]!;
      const r20 = rot[6]!, r21 = rot[7]!, r22 = rot[8]!;
      const cx = model.centroid0[e * 3]! + ux;
      const cy = model.centroid0[e * 3 + 1]! + uy;
      const cz = model.centroid0[e * 3 + 2]! + uz;

      for (let j = 0; j < k; j++) {
        const lx = model.localVertices[(v0 + j) * 3]!;
        const ly = model.localVertices[(v0 + j) * 3 + 1]!;
        const lz = model.localVertices[(v0 + j) * 3 + 2]!;
        wxBuf[j] = cx + r00 * lx + r01 * ly + r02 * lz;
        wyBuf[j] = cy + r10 * lx + r11 * ly + r12 * lz;
        wzBuf[j] = cz + r20 * lx + r21 * ly + r22 * lz;
      }
      for (let t = triStart; t < triEnd; t += 3) {
        const i0 = layout.capIndices[t]!, i1 = layout.capIndices[t + 1]!, i2 = layout.capIndices[t + 2]!;
        pushTri(wxBuf[i0]!, wyBuf[i0]!, wzBuf[i0]!, wxBuf[i1]!, wyBuf[i1]!, wzBuf[i1]!, wxBuf[i2]!, wyBuf[i2]!, wzBuf[i2]!);
      }
      if (edgeOffsets && edgeIndices) {
        for (let ei = eStart; ei < eEnd; ei += 2) {
          const i0 = edgeIndices[ei]!, i1 = edgeIndices[ei + 1]!;
          pushEdge(wxBuf[i0]!, wyBuf[i0]!, wzBuf[i0]!, wxBuf[i1]!, wyBuf[i1]!, wzBuf[i1]!);
        }
      }
    }
    return { triangles, edges };
  }

  for (let e = 0; e < nb; e++) {
    const v0 = Math.trunc(model.vertexOffsets[e]!);
    const v1 = Math.trunc(model.vertexOffsets[e + 1]!);
    const k = v1 - v0;
    if (k < 3) continue;
    const capStart = layout.capOffsets[e]!;
    const capEnd = layout.capOffsets[e + 1]!;
    if (active && active[e] === 0) {
      zeroSpan(2 * ((capEnd - capStart) / 3) + 2 * k, 3 * k);
      continue;
    }
    if (k > wxBuf.length) { wxBuf = new Float64Array(k); wyBuf = new Float64Array(k); }

    const ux = displacement ? scale * displacement[e * 3]! : 0;
    const uy = displacement ? scale * displacement[e * 3 + 1]! : 0;
    const th = displacement ? scale * displacement[e * 3 + 2]! : 0;
    const c = Math.cos(th), s = Math.sin(th);
    const cx = model.centroid0[e * 2]! + ux;
    const cy = model.centroid0[e * 2 + 1]! + uy;
    const hz = 0.5 * (model.thickness?.[e] ?? 1.0);

    for (let j = 0; j < k; j++) {
      const vx = model.localVertices[(v0 + j) * 2]!;
      const vy = model.localVertices[(v0 + j) * 2 + 1]!;
      wxBuf[j] = cx + c * vx - s * vy;
      wyBuf[j] = cy + s * vx + c * vy;
    }

    for (let t = capStart; t < capEnd; t += 3) {
      const i0 = layout.capIndices[t]!, i1 = layout.capIndices[t + 1]!, i2 = layout.capIndices[t + 2]!;
      pushTri(wxBuf[i0]!, wyBuf[i0]!, hz, wxBuf[i1]!, wyBuf[i1]!, hz, wxBuf[i2]!, wyBuf[i2]!, hz);
      pushTri(wxBuf[i0]!, wyBuf[i0]!, -hz, wxBuf[i2]!, wyBuf[i2]!, -hz, wxBuf[i1]!, wyBuf[i1]!, -hz);
    }

    for (let j = 0; j < k; j++) {
      const jNext = (j + 1) % k;
      const ax = wxBuf[j]!, ay = wyBuf[j]!, bx = wxBuf[jNext]!, by = wyBuf[jNext]!;
      pushTri(ax, ay, -hz, bx, by, -hz, bx, by, hz);
      pushTri(ax, ay, -hz, bx, by, hz, ax, ay, hz);
      pushEdge(ax, ay, hz, bx, by, hz);
      pushEdge(ax, ay, -hz, bx, by, -hz);
      pushEdge(ax, ay, -hz, ax, ay, hz);
    }
  }
  return { triangles, edges };
}

/**
 * Build colormap-driven interface crack/separation overlay geometry (ADR 0142 D5):
 * - Uses shared `sampleCmap(opts.cmap, t)` for cracked and separated interfaces.
 * - Filters out unseparated interfaces below `opts.minDamage`.
 * - Intact interfaces draw subtle theme `ok` lines only when `opts.minDamage <= 0`.
 */
export function computeAemInterfaceOverlay(
  model: AemModelData,
  step: AemStepData | null,
  scale = 1.0,
  opts: AemCrackOverlayOptions = { cmap: "turbo", minDamage: 0, theme: "dark" },
  outBuffers?: AemInterfaceOverlayBuffers,
): AemInterfaceOverlay {
  const ifc = model.interfaces;
  const emptyOverlay = (): AemInterfaceOverlay => ({
    linePositions: outBuffers?.linePositions ?? new Float32Array(0),
    lineColors: outBuffers?.lineColors ?? new Float32Array(0),
    lineVertexCount: 0,
    ribbonPositions: outBuffers?.ribbonPositions ?? new Float32Array(0),
    ribbonColors: outBuffers?.ribbonColors ?? new Float32Array(0),
    ribbonVertexCount: 0,
    counts: { intact: 0, cracked: 0, separated: 0 },
    stateCounts: null,
    maxCrackWidth: null,
  });
  if (!ifc || ifc.ids.length === 0) return emptyOverlay();

  const is3D = model.ndm === 3;
  if (is3D) {
    if (!ifc.faceQuads || ifc.faceQuads.length < ifc.ids.length * 12) return emptyOverlay();
  } else {
    if (!ifc.faceSegments || ifc.faceSegments.length < ifc.ids.length * 4) return emptyOverlay();
  }

  const ni = ifc.ids.length;
  const nb = model.blockIds.length;
  const disp = step?.displacement ?? null;
  const active = step?.active ?? null;
  const dmgArr = step?.interfaces?.damage ?? null;
  const sepArr = step?.interfaces?.separated ?? null;
  const cwArr = step?.interfaces?.crackWidth ?? null;
  const scArr = step?.interfaces?.stateCode ?? null;
  const wantField: AemCrackField =
    opts.field === "crack_width" && cwArr
      ? "crack_width"
      : opts.field === "state_code" && scArr
        ? "state_code"
        : "damage";
  const minDmg = Math.max(0, Math.min(1, Number.isFinite(opts.minDamage) ? opts.minDamage : 0));
  const minOpen = Math.max(0, Number.isFinite(opts.minOpening ?? 0) ? (opts.minOpening ?? 0) : 0);
  const okSrgb = hexToRgb(themeTokens(opts.theme).ok);
  const okLin: [number, number, number] = [toLinear(okSrgb[0]), toLinear(okSrgb[1]), toLinear(okSrgb[2])];
  const stateSwatchesLin: [number, number, number][] = AEM_STATE_CODE_SWATCHES.map((sw, idx) => {
    if (idx === 0) return okLin;
    const rgb = hexToRgb(sw.hex);
    return [toLinear(rgb[0]), toLinear(rgb[1]), toLinear(rgb[2])];
  });

  const ifaceActive = (m: number): boolean => {
    if (!active) return true;
    const bi = Math.trunc(ifc.blockPairs[m * 2]!);
    const bj = Math.trunc(ifc.blockPairs[m * 2 + 1]!);
    if (bi >= 0 && bi < nb && active[bi] === 0) return false;
    if (bj >= 0 && bj < nb && active[bj] === 0) return false;
    return true;
  };

  let intact = 0, cracked = 0, separated = 0;
  let drawIntact = 0, drawCracked = 0, drawSeparated = 0;
  const scCounts: [number, number, number, number, number] | null = scArr ? [0, 0, 0, 0, 0] : null;
  let maxCw = 0;
  for (let m = 0; m < ni; m++) {
    if (!ifaceActive(m)) continue;
    const dmg = dmgArr ? dmgArr[m]! : 0;
    const sep = sepArr ? sepArr[m]! : 0;
    const cw = cwArr ? Math.max(0, cwArr[m]!) : 0;
    if (cwArr && Number.isFinite(cw) && cw > maxCw) maxCw = cw;
    const sc = scArr ? Math.min(4, Math.max(0, scArr[m]!)) : null;
    if (scCounts && sc !== null) scCounts[sc] = scCounts[sc]! + 1;
    const st = classifyAemInterface(dmg, sep);
    if (st === "separated") {
      separated++;
      drawSeparated++;
    } else if (st === "cracked") {
      cracked++;
      const pass =
        wantField === "crack_width"
          ? cw >= minOpen
          : wantField === "state_code"
            ? true
            : dmg >= minDmg;
      if (pass) drawCracked++;
    } else {
      intact++;
      const pass =
        wantField === "crack_width"
          ? minOpen <= 0
          : wantField === "state_code"
            ? minDmg <= 0
            : minDmg <= 0;
      if (pass) drawIntact++;
    }
  }

  const nSegs = is3D ? (drawIntact + drawCracked) * 4 + drawSeparated * 8 : drawIntact * 2 + (drawCracked + drawSeparated) * 4;
  const nRibbonTris = drawCracked * 2 + drawSeparated * 4;
  const lineFloats = nSegs * 6;
  const ribbonFloats = nRibbonTris * 9;

  const linePositions = outBuffers && outBuffers.linePositions.length >= lineFloats ? outBuffers.linePositions : new Float32Array(lineFloats);
  const lineColors = outBuffers && outBuffers.lineColors.length >= lineFloats ? outBuffers.lineColors : new Float32Array(lineFloats);
  const ribbonPositions = outBuffers && outBuffers.ribbonPositions.length >= ribbonFloats ? outBuffers.ribbonPositions : new Float32Array(ribbonFloats);
  const ribbonColors = outBuffers && outBuffers.ribbonColors.length >= ribbonFloats ? outBuffers.ribbonColors : new Float32Array(ribbonFloats);

  let lPos = 0, lCol = 0, rPos = 0, rCol = 0;
  const pushLine = (ax: number, ay: number, az: number, bx: number, by: number, bz: number, r: number, g: number, b: number): void => {
    linePositions[lPos++] = ax; linePositions[lPos++] = ay; linePositions[lPos++] = az;
    linePositions[lPos++] = bx; linePositions[lPos++] = by; linePositions[lPos++] = bz;
    lineColors[lCol++] = r; lineColors[lCol++] = g; lineColors[lCol++] = b;
    lineColors[lCol++] = r; lineColors[lCol++] = g; lineColors[lCol++] = b;
  };

  const colorOf = (m: number, dmg: number, sep: number, st: AemInterfaceStatus): [number, number, number] => {
    if (wantField === "state_code" && scArr) {
      const code = Math.min(4, Math.max(0, scArr[m]!));
      return stateSwatchesLin[code]!;
    }
    if (st === "intact") return okLin;
    if (wantField === "crack_width" && cwArr) {
      const cw = Math.max(0, Number.isFinite(cwArr[m]!) ? cwArr[m]! : 0);
      const hi = Math.max(maxCw, minOpen + 1e-12);
      const s = sampleCmap(opts.cmap, rampT(cw, minOpen, hi));
      return [toLinear(s[0]), toLinear(s[1]), toLinear(s[2])];
    }
    const val = sep !== 0 ? 1.0 : Math.max(0, Math.min(1, Number.isFinite(dmg) ? dmg : 0));
    const s = sampleCmap(opts.cmap, rampT(val, minDmg, 1.0));
    return [toLinear(s[0]), toLinear(s[1]), toLinear(s[2])];
  };

  if (is3D) {
    const faceQuads = ifc.faceQuads!;
    const rot = new Float64Array(9);
    const quadA = new Float64Array(12);
    const quadB = new Float64Array(12);
    const transformQuad3D = (b: number, base: number, out: Float64Array): void => {
      if (b < 0 || b >= nb || !disp) {
        for (let k = 0; k < 12; k++) out[k] = faceQuads[base + k]!;
        return;
      }
      const cx0 = model.centroid0[b * 3]!, cy0 = model.centroid0[b * 3 + 1]!, cz0 = model.centroid0[b * 3 + 2]!;
      const ux = scale * disp[b * 6]!, uy = scale * disp[b * 6 + 1]!, uz = scale * disp[b * 6 + 2]!;
      writeRodriguesMatrix(scale * disp[b * 6 + 3]!, scale * disp[b * 6 + 4]!, scale * disp[b * 6 + 5]!, rot, 0);
      const r00 = rot[0]!, r01 = rot[1]!, r02 = rot[2]!;
      const r10 = rot[3]!, r11 = rot[4]!, r12 = rot[5]!;
      const r20 = rot[6]!, r21 = rot[7]!, r22 = rot[8]!;
      for (let c = 0; c < 4; c++) {
        const lx = faceQuads[base + c * 3]! - cx0;
        const ly = faceQuads[base + c * 3 + 1]! - cy0;
        const lz = faceQuads[base + c * 3 + 2]! - cz0;
        out[c * 3] = cx0 + ux + r00 * lx + r01 * ly + r02 * lz;
        out[c * 3 + 1] = cy0 + uy + r10 * lx + r11 * ly + r12 * lz;
        out[c * 3 + 2] = cz0 + uz + r20 * lx + r21 * ly + r22 * lz;
      }
    };
    const pushQuadEdges = (q: Float64Array, r: number, g: number, b: number): void => {
      for (let c = 0; c < 4; c++) {
        const cn = (c + 1) % 4;
        pushLine(q[c * 3]!, q[c * 3 + 1]!, q[c * 3 + 2]!, q[cn * 3]!, q[cn * 3 + 1]!, q[cn * 3 + 2]!, r, g, b);
      }
    };
    const pushQuadFill = (q: Float64Array, r: number, g: number, b: number): void => {
      ribbonPositions[rPos++] = q[0]!; ribbonPositions[rPos++] = q[1]!; ribbonPositions[rPos++] = q[2]!;
      ribbonPositions[rPos++] = q[3]!; ribbonPositions[rPos++] = q[4]!; ribbonPositions[rPos++] = q[5]!;
      ribbonPositions[rPos++] = q[6]!; ribbonPositions[rPos++] = q[7]!; ribbonPositions[rPos++] = q[8]!;
      ribbonPositions[rPos++] = q[0]!; ribbonPositions[rPos++] = q[1]!; ribbonPositions[rPos++] = q[2]!;
      ribbonPositions[rPos++] = q[6]!; ribbonPositions[rPos++] = q[7]!; ribbonPositions[rPos++] = q[8]!;
      ribbonPositions[rPos++] = q[9]!; ribbonPositions[rPos++] = q[10]!; ribbonPositions[rPos++] = q[11]!;
      for (let v = 0; v < 6; v++) { ribbonColors[rCol++] = r; ribbonColors[rCol++] = g; ribbonColors[rCol++] = b; }
    };

    for (let m = 0; m < ni; m++) {
      if (!ifaceActive(m)) continue;
      const dmg = dmgArr ? dmgArr[m]! : 0;
      const sep = sepArr ? sepArr[m]! : 0;
      const cw = cwArr ? Math.max(0, cwArr[m]!) : 0;
      const status = classifyAemInterface(dmg, sep);
      if (status === "intact") {
        if (wantField === "crack_width" ? minOpen > 0 : minDmg > 0) continue;
      } else if (status === "cracked") {
        if (wantField === "crack_width" ? cw < minOpen : wantField === "damage" && dmg < minDmg) continue;
      }
      const bi = Math.trunc(ifc.blockPairs[m * 2]!);
      const bj = Math.trunc(ifc.blockPairs[m * 2 + 1]!);
      const base = m * 12;
      transformQuad3D(bi, base, quadA);
      const [r, g, b] = colorOf(m, dmg, sep, status);
      if (status === "intact") {
        pushQuadEdges(quadA, r, g, b);
      } else if (status === "cracked") {
        pushQuadEdges(quadA, r, g, b);
        pushQuadFill(quadA, r, g, b);
      } else {
        transformQuad3D(bj, base, quadB);
        pushQuadEdges(quadA, r, g, b);
        pushQuadEdges(quadB, r, g, b);
        pushQuadFill(quadA, r, g, b);
        pushQuadFill(quadB, r, g, b);
      }
    }
    return {
      linePositions,
      lineColors,
      lineVertexCount: lPos / 3,
      ribbonPositions,
      ribbonColors,
      ribbonVertexCount: rPos / 3,
      counts: { intact, cracked, separated },
      stateCounts: scCounts,
      maxCrackWidth: cwArr ? maxCw : null,
    };
  }

  const faceSegments = ifc.faceSegments!;
  const pushRibbonQuad = (x0: number, y0: number, x1: number, y1: number, hz: number, r: number, g: number, b: number): void => {
    ribbonPositions[rPos++] = x0; ribbonPositions[rPos++] = y0; ribbonPositions[rPos++] = -hz;
    ribbonPositions[rPos++] = x1; ribbonPositions[rPos++] = y1; ribbonPositions[rPos++] = -hz;
    ribbonPositions[rPos++] = x1; ribbonPositions[rPos++] = y1; ribbonPositions[rPos++] = hz;
    ribbonPositions[rPos++] = x0; ribbonPositions[rPos++] = y0; ribbonPositions[rPos++] = -hz;
    ribbonPositions[rPos++] = x1; ribbonPositions[rPos++] = y1; ribbonPositions[rPos++] = hz;
    ribbonPositions[rPos++] = x0; ribbonPositions[rPos++] = y0; ribbonPositions[rPos++] = hz;
    for (let v = 0; v < 6; v++) { ribbonColors[rCol++] = r; ribbonColors[rCol++] = g; ribbonColors[rCol++] = b; }
  };

  for (let m = 0; m < ni; m++) {
    if (!ifaceActive(m)) continue;
    const dmg = dmgArr ? dmgArr[m]! : 0;
    const sep = sepArr ? sepArr[m]! : 0;
    const cw = cwArr ? Math.max(0, cwArr[m]!) : 0;
    const status = classifyAemInterface(dmg, sep);
    if (status === "intact") {
      if (wantField === "crack_width" ? minOpen > 0 : minDmg > 0) continue;
    } else if (status === "cracked") {
      if (wantField === "crack_width" ? cw < minOpen : wantField === "damage" && dmg < minDmg) continue;
    }
    const bi = Math.trunc(ifc.blockPairs[m * 2]!);
    const bj = Math.trunc(ifc.blockPairs[m * 2 + 1]!);
    const px0 = faceSegments[m * 4]!, py0 = faceSegments[m * 4 + 1]!, px1 = faceSegments[m * 4 + 2]!, py1 = faceSegments[m * 4 + 3]!;
    const ti = bi >= 0 && bi < nb ? (model.thickness?.[bi] ?? 1.0) : 1.0;
    const tj = bj >= 0 && bj < nb ? (model.thickness?.[bj] ?? 1.0) : 1.0;
    const thk = Math.min(ti, tj);
    const hz = 0.5 * thk;
    const zLine = hz + Math.max(1e-3 * thk, 1e-4);

    const moveWith = (b: number, px: number, py: number): [number, number] => {
      if (b < 0 || b >= nb || !disp) return [px, py];
      const cx0 = model.centroid0[b * 2]!, cy0 = model.centroid0[b * 2 + 1]!;
      return transformLocalPoint2D(cx0, cy0, disp[b * 3]!, disp[b * 3 + 1]!, disp[b * 3 + 2]!, px - cx0, py - cy0, scale);
    };
    const [ax0, ay0] = moveWith(bi, px0, py0);
    const [ax1, ay1] = moveWith(bi, px1, py1);
    const [bx0, by0] = moveWith(bj, px0, py0);
    const [bx1, by1] = moveWith(bj, px1, py1);
    const [r, g, b] = colorOf(m, dmg, sep, status);

    if (status === "intact") {
      const mx0 = 0.5 * (ax0 + bx0), my0 = 0.5 * (ay0 + by0), mx1 = 0.5 * (ax1 + bx1), my1 = 0.5 * (ay1 + by1);
      pushLine(mx0, my0, zLine, mx1, my1, zLine, r, g, b);
      pushLine(mx0, my0, -zLine, mx1, my1, -zLine, r, g, b);
    } else if (status === "cracked") {
      pushLine(ax0, ay0, zLine, ax1, ay1, zLine, r, g, b);
      pushLine(ax0, ay0, -zLine, ax1, ay1, -zLine, r, g, b);
      pushLine(bx0, by0, zLine, bx1, by1, zLine, r, g, b);
      pushLine(bx0, by0, -zLine, bx1, by1, -zLine, r, g, b);
      pushRibbonQuad(0.5 * (ax0 + bx0), 0.5 * (ay0 + by0), 0.5 * (ax1 + bx1), 0.5 * (ay1 + by1), hz, r, g, b);
    } else {
      pushLine(ax0, ay0, zLine, ax1, ay1, zLine, r, g, b);
      pushLine(ax0, ay0, -zLine, ax1, ay1, -zLine, r, g, b);
      pushLine(bx0, by0, zLine, bx1, by1, zLine, r, g, b);
      pushLine(bx0, by0, -zLine, bx1, by1, -zLine, r, g, b);
      pushRibbonQuad(ax0, ay0, ax1, ay1, hz, r, g, b);
      pushRibbonQuad(bx0, by0, bx1, by1, hz, r, g, b);
    }
  }
  return {
    linePositions,
    lineColors,
    lineVertexCount: lPos / 3,
    ribbonPositions,
    ribbonColors,
    ribbonVertexCount: rPos / 3,
    counts: { intact, cracked, separated },
    stateCounts: scCounts,
    maxCrackWidth: cwArr ? maxCw : null,
  };
}

/**
 * Build Springs-card `ArrowLayer` records (`ARROW_STRIDE` floats per glyph) for
 * minor-4 AEM rebars (`MODEL/AEM_REBARS` + `ON_AEM_REBARS`) and active contact
 * forces (`ON_AEM_CONTACTS`) (ADR 0142 Slice 5).
 */
export function buildAemSpringsArrows3D(
  model: AemModelData,
  step: AemStepData | null,
  deformScale: number,
  radius: number,
  opts: { scale: number; colorBy: "mono" | "magnitude"; theme: ThemeMode },
): { arrows: Float32Array; rebarCount: number; contactCount: number } {
  if (!step) return { arrows: new Float32Array(0), rebarCount: 0, contactCount: 0 };
  const safeRadius = radius > 0 && Number.isFinite(radius) ? radius : 1;
  const baseLen = Math.max(safeRadius * 0.22, 1e-4) * opts.scale;
  const palette = loadsColourPalette(opts.theme);
  const ndm = model.ndm;
  const nb = model.blockIds.length;
  const disp = step.displacement;
  const active = step.active ?? null;
  let maxThk2D = 1.0;
  if (ndm === 2 && model.thickness && model.thickness.length > 0) {
    maxThk2D = 0;
    for (let b = 0; b < model.thickness.length; b++) {
      const t = model.thickness[b]!;
      if (Number.isFinite(t) && t > maxThk2D) maxThk2D = t;
    }
    if (maxThk2D <= 0) maxThk2D = 1.0;
  }

  type ArrowRec = {
    anchor: [number, number, number];
    dir: [number, number, number];
    len: number;
    rgb: readonly [number, number, number];
    heads: number;
    priority: number;
    anchorMode: number;
  };
  const recs: ArrowRec[] = [];

  // 1. Rebar glyphs from MODEL/AEM_REBARS + ON_AEM_REBARS
  let rebarCount = 0;
  const mReb = model.rebars ?? null;
  const sReb = step.rebars ?? null;
  const ifc = model.interfaces;
  if (mReb && sReb && mReb.ids.length > 0) {
    const nr = mReb.ids.length;
    let maxStress = 0;
    for (let r = 0; r < nr; r++) {
      const a = Math.abs(sReb.stress[r]!);
      if (Number.isFinite(a) && a > maxStress) maxStress = a;
    }
    const rot = new Float64Array(9);
    for (let r = 0; r < nr; r++) {
      const ifcIdx = Math.trunc(mReb.ifaceIndex[r]!);
      let bi = -1, bj = -1;
      if (ifc && ifcIdx >= 0 && ifcIdx < ifc.ids.length) {
        bi = Math.trunc(ifc.blockPairs[ifcIdx * 2]!);
        bj = Math.trunc(ifc.blockPairs[ifcIdx * 2 + 1]!);
      }
      if (active && ((bi >= 0 && bi < nb && active[bi] === 0) || (bj >= 0 && bj < nb && active[bj] === 0))) continue;

      let px = mReb.anchor0[r * ndm]!, py = mReb.anchor0[r * ndm + 1]!;
      let pz: number;
      if (ndm === 3) {
        pz = mReb.anchor0[r * 3 + 2]!;
      } else {
        const ti = bi >= 0 && bi < nb ? (model.thickness?.[bi] ?? maxThk2D) : maxThk2D;
        const tj = bj >= 0 && bj < nb ? (model.thickness?.[bj] ?? maxThk2D) : maxThk2D;
        const thk = Math.max(ti, tj);
        pz = 0.5 * thk + Math.max(0.05 * thk, 1e-3);
      }
      let dx = mReb.axis0[r * ndm]!, dy = mReb.axis0[r * ndm + 1]!, dz = ndm === 3 ? mReb.axis0[r * 3 + 2]! : 0;

      // Move anchor and axis with the reference host block bi when deformed
      if (bi >= 0 && bi < nb && deformScale !== 0) {
        if (ndm === 2) {
          const cx0 = model.centroid0[bi * 2]!, cy0 = model.centroid0[bi * 2 + 1]!;
          const th = deformScale * disp[bi * 3 + 2]!;
          const c = Math.cos(th), s = Math.sin(th);
          const lx = px - cx0, ly = py - cy0;
          px = cx0 + deformScale * disp[bi * 3]! + c * lx - s * ly;
          py = cy0 + deformScale * disp[bi * 3 + 1]! + s * lx + c * ly;
          const ndx = c * dx - s * dy, ndy = s * dx + c * dy;
          dx = ndx; dy = ndy;
        } else {
          const cx0 = model.centroid0[bi * 3]!, cy0 = model.centroid0[bi * 3 + 1]!, cz0 = model.centroid0[bi * 3 + 2]!;
          writeRodriguesMatrix(deformScale * disp[bi * 6 + 3]!, deformScale * disp[bi * 6 + 4]!, deformScale * disp[bi * 6 + 5]!, rot, 0);
          const lx = px - cx0, ly = py - cy0, lz = pz - cz0;
          px = cx0 + deformScale * disp[bi * 6]! + rot[0]! * lx + rot[1]! * ly + rot[2]! * lz;
          py = cy0 + deformScale * disp[bi * 6 + 1]! + rot[3]! * lx + rot[4]! * ly + rot[5]! * lz;
          pz = cz0 + deformScale * disp[bi * 6 + 2]! + rot[6]! * lx + rot[7]! * ly + rot[8]! * lz;
          const ndx = rot[0]! * dx + rot[1]! * dy + rot[2]! * dz;
          const ndy = rot[3]! * dx + rot[4]! * dy + rot[5]! * dz;
          const ndz = rot[6]! * dx + rot[7]! * dy + rot[8]! * dz;
          dx = ndx; dy = ndy; dz = ndz;
        }
      }
      const dLen = Math.hypot(dx, dy, dz);
      if (dLen <= 1e-12) continue;
      dx /= dLen; dy /= dLen; dz /= dLen;
      const stress = sReb.stress[r]!;
      const ratio = maxStress > 1e-30 && Number.isFinite(stress) ? Math.abs(stress) / maxStress : 0.5;
      const sc = Math.min(2, Math.max(0, sReb.stateCode[r]!));
      const rgb: readonly [number, number, number] =
        opts.colorBy === "magnitude" ? sampleCmap("jet", ratio) : AEM_REBAR_SWATCHES[sc]!;
      const sign = Number.isFinite(stress) && stress < 0 ? -1 : 1;
      recs.push({
        anchor: [px, py, pz],
        dir: [sign * dx, sign * dy, sign * dz],
        len: baseLen * (0.35 + 0.65 * ratio),
        rgb,
        heads: 2,
        priority: 0.5 + 0.5 * ratio,
        anchorMode: ANCHOR.tail,
      });
      rebarCount++;
    }
  }

  // 2. Active contact force arrows from ON_AEM_CONTACTS
  let contactCount = 0;
  const con = step.contacts ?? null;
  if (con && con.points.length >= ndm) {
    const nc = Math.floor(con.points.length / ndm);
    let maxF = 0;
    for (let c = 0; c < nc; c++) {
      const fx = con.force[c * ndm]!, fy = con.force[c * ndm + 1]!, fz = ndm === 3 ? con.force[c * 3 + 2]! : 0;
      const m = Math.hypot(fx, fy, fz);
      if (Number.isFinite(m) && m > maxF) maxF = m;
    }
    const zContact2D = 0.5 * maxThk2D + Math.max(0.05 * maxThk2D, 1e-3);
    for (let c = 0; c < nc; c++) {
      const px = con.points[c * ndm]!, py = con.points[c * ndm + 1]!, pz = ndm === 3 ? con.points[c * 3 + 2]! : zContact2D;
      const fx = con.force[c * ndm]!, fy = con.force[c * ndm + 1]!, fz = ndm === 3 ? con.force[c * 3 + 2]! : 0;
      const mag = Math.hypot(fx, fy, fz);
      if (!Number.isFinite(mag) || mag <= 1e-30) continue;
      const ratio = maxF > 1e-30 ? mag / maxF : 1;
      const rgb: readonly [number, number, number] = opts.colorBy === "magnitude" ? sampleCmap("jet", ratio) : palette.mono;
      recs.push({
        anchor: [px, py, pz],
        dir: [fx / mag, fy / mag, fz / mag],
        len: baseLen * (0.35 + 0.65 * ratio),
        rgb,
        heads: 1,
        priority: ratio,
        anchorMode: ANCHOR.tip,
      });
      contactCount++;
    }
  }

  if (recs.length === 0) return { arrows: new Float32Array(0), rebarCount: 0, contactCount: 0 };
  const arrows = new Float32Array(recs.length * ARROW_STRIDE);
  for (let i = 0; i < recs.length; i++) {
    const it = recs[i]!;
    const o = i * ARROW_STRIDE;
    arrows.set(it.anchor, o + ARROW.tip);
    arrows.set(it.dir, o + ARROW.dir);
    arrows[o + ARROW.len] = it.len;
    arrows.set(it.rgb, o + ARROW.rgb);
    arrows[o + ARROW.heads] = it.heads;
    arrows[o + ARROW.bar] = BAR.none;
    arrows[o + ARROW.priority] = it.priority;
    arrows[o + ARROW.anchor] = it.anchorMode;
  }
  thinningLevels(arrows, safeRadius);
  return { arrows, rebarCount, contactCount };
}
