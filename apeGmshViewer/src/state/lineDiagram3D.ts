// 3-D quad-strip, profile and riser builder for beam line diagrams, with its
// one-entry build cache. Split from `lineDiagram.ts` (VR4-d); never imports it.

import type { LadrunoLineStationStep } from "../reader/ladruno.ts";
import { quaternionToZRec, type LineStationComponent } from "../schema/lineStation.ts";
import { DARK, hexToRgb, themeTokens, type ThemeMode } from "../theme/tokens.ts";
import {
  beamLocalAxes,
  collectTransformJntOffsets,
  defaultVecxz,
  elementTransformVecxzFromState,
  resolveElementJointOffset,
  screenExtrusionDirection,
} from "./beamAxes.ts";
import { rampT, sampleCmap } from "./contour.ts";
import { effectiveFlipSign, localAxisForComponent, requires3dFrame } from "./lineDiagramFields.ts";
import {
  isBeamForceComponent,
  reconstructSpanDiagramsForStep,
  type BeamClosureCheckOptions,
  type LadrunoElementJoin,
} from "./spanLoads.ts";
import type {
  DeclPath,
  Decl,
  Definitions,
  LineDiagramCmap,
  LineDiagramPlane,
  ResultsStage,
  SequenceZone,
} from "./types.ts";

// -- 3-D Quad-Strip, Profile & Riser Builder ----------------------------------

export type ZRecSource = "step_local_axes" | "model_local_axes" | "model_transform" | "default_vecxz" | "screen";

export interface BeamDiagramSpan3D {
  decl: DeclPath;
  elementId: number;
  segmentIndex: number;
  /** Last drawn segment index for this element (equals `segmentIndex` for 2-node elements; `> segmentIndex` for multi-segment 1-D elements). */
  endSegmentIndex?: number;
  /** Start node tag (`iNode`, at `xi = -1`), when resolved from `lineNodes` / `inlineNodes`. */
  nodeStart?: number;
  /** End node tag (`jNode`, at `xi = +1`), when resolved from `lineNodes` / `inlineNodes`. */
  nodeEnd?: number;
  pStart: [number, number, number];
  pEnd: [number, number, number];
  /** its undeformed (clear) length, never the drawn chord's */
  length: number;
  xLocal: [number, number, number];
  extrudeDir: [number, number, number];
  zRecSource: ZRecSource;
  /** Expanded station natural coordinates in [-1, +1] (at least 2 stations). */
  xi: Float64Array;
  /** Raw physical values at `xi`. */
  values: Float64Array;
  /** Whether the span curve was reconstructed analytically (`"exact"`) or station-interpolated (`"interpolated"`). */
  spanMode?: "exact" | "interpolated";
  /** Fallback reason when `spanMode === "interpolated"` (`null` when `"exact"`). */
  spanReason?: string | null;
}

export interface DiagramLabelAnchor {
  decl: DeclPath;
  elementId: number;
  value: number;
  position: [number, number, number];
}

export interface LineDiagram3DGeometry {
  component: LineStationComponent;
  /** 9 floats per triangle (3 xyz vertices). */
  triPositions: Float32Array;
  /** 3 floats per triangle (raw physical scalar per vertex). */
  triValues: Float32Array;
  /** 3 floats per triangle (normalized [0, 1] ramp position per vertex). */
  triUVs: Float32Array;
  /** 9 floats per triangle (3 sRGB floats per vertex). */
  triColors: Float32Array;
  /** Index into `beams` for each triangle. */
  triBeamIndex: Int32Array;
  /** 6 floats per top-profile line segment. */
  profilePositions: Float32Array;
  /** 2 floats per top-profile line segment (raw physical scalar at segment endpoints). */
  profileValues: Float32Array;
  /** Index into `beams` for each top-profile line segment. */
  profileBeamIndex: Int32Array;
  /** 6 floats per station riser tick segment (chord -> profile). */
  riserPositions: Float32Array;
  /** 2 floats per station riser tick segment (raw physical scalar at both endpoints). */
  riserValues: Float32Array;
  /** Index into `beams` for each station riser tick segment. */
  riserBeamIndex: Int32Array;
  /** Per-beam metadata and local axes for hover needle and inspection. */
  beams: BeamDiagramSpan3D[];
  /** Peak/station label anchors for `showLabels`. */
  labelAnchors: DiagramLabelAnchor[];
  /** Maximum absolute station value across drawn beams (`0` when empty). */
  peakAbsValue: number;
  /** Auto-scale factor (`0.15 * L_char / v_peak`). */
  autoScale: number;
  /** Effective world scale (`autoScale * userScale`). */
  effectiveScale: number;
  /** Colour limits used for vertex colouring. */
  clim: [number, number];
  /** Count of 3-D beams refused by the fail-closed local-frame gate. */
  skippedUnorientedBeams: number;
  /** Count of beams refused because element connectivity (iNode, jNode) contradicts cell corner nodes. */
  skippedOrientationMismatchBeams: number;
  /** `DeclPath`s of 3-D beams refused by the fail-closed local-frame gate. */
  skippedBeamDecls: DeclPath[];
  /** User-facing notice when beams were skipped or nothing could be drawn. */
  notice: string | null;
  /** Count of drawn beams whose span curve was reconstructed analytically (`spanMode === "exact"`). */
  exactSpanCount: number;
  /** Count of drawn beams using station interpolation (`spanMode === "interpolated"`). */
  interpolatedSpanCount: number;
  /** Distinct non-empty fallback reasons across station-interpolated beams. */
  spanReasons: readonly string[];
}

export interface BuildLineDiagram3DOptions {
  /** Current state (or minimal subset: `decls`, `mesh`, `visibility`, `ndm`). */
  decls: Readonly<Record<DeclPath, Decl>>;
  /** Optional `/opensees` model definitions used for exact span-load reconstruction (`E2b`). */
  definitions?: Definitions | null;
  /** Optional `/sequence` zone used for staged load activation during exact span-load reconstruction (`E2b`). */
  sequence?: SequenceZone | null;
  /** Optional active results stage metadata used to match stage index for exact span-load reconstruction (`E2b`). */
  resultsStage?: Pick<ResultsStage, "id" | "name" | "kind"> | null;
  /** Optional fallback stage index into `definitions.stages` when `resultsStage` is omitted. */
  stageIndex?: number;
  /** Optional step pseudo-time `t` for evaluating time series (defaults to `stepData.time`). */
  stepTime?: number;
  /** Optional map of line-station steps by component (`Vy`/`Vz` companion shear for `Mz`/`My`). */
  stepByComponent?: Readonly<Partial<Record<LineStationComponent, LadrunoLineStationStep>>>;
  /** Optional closure tolerance overrides for exact span-load reconstruction (`E2b`). */
  closureTolerance?: BeamClosureCheckOptions;
  /** Optional number of sample stations per sub-interval for exact span-load reconstruction (`E2b`). */
  samplesPerSegment?: number;
  /** `MeshInfo.elements` (decl path per drawn primitive). */
  meshElements: readonly DeclPath[];
  /** `lineElement` blob (`Int32Array` index into `meshElements` per drawn line segment). */
  lineElement: Int32Array;
  /** Current drawn line segment positions (`Float32Array`, 6 floats per segment — deformed when `deform.on` is true). */
  drawnLinePositions: Float32Array;
  /**
   * The same segments undeformed: a beam's length, for its span loads and its chart, is read here, never on the drawn
   * shape, whose exaggerated displacement stretches it. Required while `deformed`; else `drawnLinePositions` is it.
   */
  baseLinePositions?: Float32Array;
  /** Optional node tags per drawn line segment (2 per segment, `MeshInfo.vertexNodes.line`), used for the P0-2 element vs. cell orientation check. */
  lineNodes?: ArrayLike<number>;
  /** Optional OpenSees element connectivity `[iNode, jNode]` by `.ladruno` element ID, used for the P0-2 orientation check when `Decl.element.inlineNodes` is empty. */
  elementNodesById?: ReadonlyMap<number, readonly [number, number]>;
  /** Optional indices of visible line segments (from `state/kernels/visible.ts`); if omitted, all segments in `lineElement` are considered. */
  visibleLineMap?: Int32Array;
  /** `.ladruno` single-step line-station data. */
  stepData: LadrunoLineStationStep;
  /** Element-ID join from `.ladruno` IDs to `DeclPath`. */
  join: Extract<LadrunoElementJoin, { ok: true }>;
  /** Optional per-step `RESULTS/ON_ELEMENTS/LOCAL_AXES` `z_rec` map (`elementId -> [zx, zy, zz]`). */
  stepLocalAxesZRec?: ReadonlyMap<number, readonly [number, number, number]>;
  /** Optional `MODEL/LOCAL_AXES` `z_rec` map (`elementId -> [zx, zy, zz]`). */
  modelLocalAxesZRec?: ReadonlyMap<number, readonly [number, number, number]>;
  /** Optional `model.h5` transform `vecxz` map by emitted tag (`tag -> [vx, vy, vz]`). */
  modelTransformVecxzByTag?: ReadonlyMap<number, readonly [number, number, number]>;
  /** Spatial dimension (`2` or `3`; `null` is treated fail-closed as 3-D). */
  ndm: 2 | 3 | null;
  /** Optional characteristic length (`2 * mesh.radius` in the 3-D layer; defaults to median beam length). */
  charLength?: number;
  /** Whether `drawnLinePositions` is a deformed baseline (`s.deform.on === true`). */
  deformed?: boolean;
  /** Diagram display options. */
  scale?: number;
  flipSign?: boolean | null;
  cmap?: LineDiagramCmap;
  plane?: LineDiagramPlane;
  cameraViewDir?: readonly [number, number, number];
  clim?: readonly [number, number] | null;
  theme?: ThemeMode;
}

/**
 * Deterministic digest of `visibleLineMap` so cache keys in `Effects.syncLineDiagram`,
 * `LineDiagramLayer.sync`, and `buildLineDiagram3D` reflect `hidden`, `isolate`, and
 * stage element activation (`elementMaskOf`).
 */
export function visibleLineDigest(visibleLineMap: Int32Array | undefined, totalSegments?: number): string {
  if (!visibleLineMap) return totalSegments !== undefined ? `all:${totalSegments}` : "all";
  const n = visibleLineMap.length;
  if (totalSegments !== undefined && n === totalSegments) {
    let identity = true;
    for (let i = 0; i < n; i++) {
      if (visibleLineMap[i] !== i) {
        identity = false;
        break;
      }
    }
    if (identity) return `all:${totalSegments}`;
  }
  let h1 = 0x811c9dc5;
  let h2 = 0x01000193;
  for (let i = 0; i < n; i++) {
    const v = visibleLineMap[i]! | 0;
    h1 = Math.imul(h1 ^ v, 0x01000193);
    h2 = Math.imul(h2 ^ (v + i), 0x811c9dc5);
  }
  return `${n}:${(h1 >>> 0).toString(16)}:${(h2 >>> 0).toString(16)}`;
}

function arrayDigest(arr: ArrayLike<number> | undefined | null): string {
  if (!arr) return "null";
  const n = arr.length;
  let h1 = 0x811c9dc5 ^ n;
  let h2 = 0x01000193 ^ n;
  if (ArrayBuffer.isView(arr) && arr.byteLength >= 4) {
    const u32 = new Uint32Array(arr.buffer, arr.byteOffset, Math.floor(arr.byteLength / 4));
    const step = u32.length > 16384 ? Math.floor(u32.length / 8192) : 1;
    for (let i = 0; i < u32.length; i += step) {
      const v = u32[i]! | 0;
      h1 = Math.imul(h1 ^ v, 0x01000193);
      h2 = Math.imul(h2 ^ (v + i), 0x811c9dc5);
    }
  } else {
    for (let i = 0; i < n; i++) {
      const v = Number(arr[i]) || 0;
      const bits = Math.imul((v * 1e6) | 0, 2654435761);
      h1 = Math.imul(h1 ^ bits, 0x01000193);
      h2 = Math.imul(h2 ^ (bits + i), 0x811c9dc5);
    }
  }
  return `${n}:${(h1 >>> 0).toString(16)}:${(h2 >>> 0).toString(16)}`;
}

/** Each object's token: 128 random bits, so no two live objects share one (odds 2^-128 a pair) and no module counter is needed (ADR 0145 D2). */
const objIds = new WeakMap<object, string>();

/** The identities of `objs` as a string: the same objects give the same digest, any other object another one. */
export function stateObjectDigest(...objs: readonly (object | null | undefined)[]): string {
  return objs
    .map((o) => {
      if (!o) return "0";
      let id = objIds.get(o);
      if (id === undefined) objIds.set(o, (id = Array.from(crypto.getRandomValues(new Uint32Array(4)), (x) => x.toString(36)).join(".")));
      return id;
    })
    .join(":");
}

function sameStepByComponent(
  a: Readonly<Partial<Record<LineStationComponent, LadrunoLineStationStep>>> | undefined,
  b: Readonly<Partial<Record<LineStationComponent, LadrunoLineStationStep>>> | undefined,
): boolean {
  if (a === b) return true;
  if (!a || !b) return false;
  const ka = Object.keys(a) as LineStationComponent[];
  const kb = Object.keys(b) as LineStationComponent[];
  return ka.length === kb.length && ka.every((k) => a[k] === b[k]);
}

interface LineDiagram3DCacheEntry {
  key: string;
  decls: Readonly<Record<DeclPath, Decl>>;
  definitions: Definitions | null;
  sequence: SequenceZone | null;
  stepLocalAxesZRec: ReadonlyMap<number, readonly [number, number, number]> | undefined;
  modelLocalAxesZRec: ReadonlyMap<number, readonly [number, number, number]> | undefined;
  modelTransformVecxzByTag: ReadonlyMap<number, readonly [number, number, number]> | undefined;
  elementNodesById: ReadonlyMap<number, readonly [number, number]> | undefined;
  stepByComponent: Readonly<Partial<Record<LineStationComponent, LadrunoLineStationStep>>> | undefined;
  autoClim: boolean;
  geom: LineDiagram3DGeometry;
}

// One slot per declarations, shared on purpose: Effects.syncLineDiagram and LineDiagramLayer.sync pass the same options
// for a step, drawn positions included, so one builds and the other hits (#3315; e2b_perf Perf 1, Perf 5). Keyed by the
// declarations the entry is built on (ADR 0145 D2: never a module slot every viewport and every fresh run shares).
const builds = new WeakMap<Readonly<Record<DeclPath, Decl>>, { last: LineDiagram3DCacheEntry | null; count: number }>();

/** The number of non-cached `buildLineDiagram3D` geometry builds executed on `decls`. */
// test hook: reads the count that buildLineDiagram3D increments at `slot.count++` (non-cached build path)
export function getLineDiagram3DBuildCount(decls: Readonly<Record<DeclPath, Decl>>): number {
  return builds.get(decls)?.count ?? 0;
}

/** Reset the `buildLineDiagram3D` build count and memoization cache of `decls` (for tests). */
// test hook: zeroes the count that buildLineDiagram3D increments at `slot.count++`, and clears its cache
export function resetLineDiagram3DBuildCount(decls: Readonly<Record<DeclPath, Decl>>): void {
  builds.delete(decls);
}

export const SIGN_POS_RGB: readonly [number, number, number] = hexToRgb(DARK.ok);
export const SIGN_NEG_RGB: readonly [number, number, number] = hexToRgb(DARK.warn);
export const SIGN_ZERO_RGB: readonly [number, number, number] = hexToRgb(DARK.muted);

/** Two-colour CSS gradient for the `"sign"` ramp (`themeTokens(mode).warn` on the negative half, `themeTokens(mode).ok` on the positive half). */
export function signRampCss(mode: ThemeMode = "dark", range?: { min: number; max: number }): string {
  const t = themeTokens(mode);
  // With a range, the colours change where the value is zero (0% or 100% when the whole range has one sign).
  const zero = range && range.min < range.max ? Math.max(0, Math.min(100, (-range.min / (range.max - range.min)) * 100)) : 50;
  return `linear-gradient(to right, ${t.warn} 0%, ${t.warn} ${zero}%, ${t.ok} ${zero}%, ${t.ok} 100%)`;
}

export function colorForValue(
  v: number,
  cmap: LineDiagramCmap,
  cmin: number,
  cmax: number,
  signHint = 0,
  mode: ThemeMode = "dark",
): [number, number, number] {
  if (cmap === "sign") {
    const s = v !== 0 ? Math.sign(v) : signHint;
    if (mode === "dark") {
      if (s > 0) return [SIGN_POS_RGB[0], SIGN_POS_RGB[1], SIGN_POS_RGB[2]];
      if (s < 0) return [SIGN_NEG_RGB[0], SIGN_NEG_RGB[1], SIGN_NEG_RGB[2]];
      return [SIGN_ZERO_RGB[0], SIGN_ZERO_RGB[1], SIGN_ZERO_RGB[2]];
    }
    const t = themeTokens(mode);
    if (s > 0) return hexToRgb(t.ok);
    if (s < 0) return hexToRgb(t.warn);
    return hexToRgb(t.muted);
  }
  return sampleCmap(cmap, rampT(v, cmin, cmax));
}

function medianOf(values: readonly number[]): number {
  if (values.length === 0) return 1;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 !== 0 ? sorted[mid]! : 0.5 * (sorted[mid - 1]! + sorted[mid]!);
}

/**
 * Build the 3-D quad-strip triangles (splitting across zero crossings), top
 * profile segments, and station riser segments for a `.ladruno` line-station step.
 */
export function buildLineDiagram3D(opts: BuildLineDiagram3DOptions): LineDiagram3DGeometry {
  const component = opts.stepData.component;
  const userScale = opts.scale ?? 1;
  const flipSign = effectiveFlipSign(component, opts.flipSign);
  const signMult = flipSign ? -1 : 1;
  const cmap = opts.cmap ?? "sign";
  const plane = opts.plane ?? "local";
  const theme = opts.theme ?? "dark";
  const axisChoice = localAxisForComponent(component);
  const needs3dFrame = requires3dFrame(component);
  const is2D = opts.ndm === 2;
  if (opts.deformed && !opts.baseLinePositions) throw new RangeError("a deformed line diagram needs baseLinePositions: a beam's length is its undeformed one");
  const baseLine = opts.baseLinePositions ?? opts.drawnLinePositions;

  const viewDirKey =
    plane === "screen" && opts.cameraViewDir
      ? `${opts.cameraViewDir[0].toFixed(5)},${opts.cameraViewDir[1].toFixed(5)},${opts.cameraViewDir[2].toFixed(5)}`
      : "local";
  const cacheKey = [
    component,
    opts.stepTime ?? opts.stepData.time,
    opts.resultsStage?.id ?? "",
    opts.stageIndex ?? -1,
    opts.ndm ?? "null",
    opts.charLength ?? "auto",
    Boolean(opts.deformed),
    userScale,
    flipSign,
    cmap,
    plane,
    viewDirKey,
    theme,
    opts.samplesPerSegment ?? 16,
    opts.closureTolerance?.rtol ?? "def",
    opts.closureTolerance?.atol ?? "def",
    opts.join.space,
    opts.join.byDeclPath.size,
    opts.meshElements.length,
    visibleLineDigest(opts.visibleLineMap, opts.lineElement.length),
    arrayDigest(opts.lineElement),
    arrayDigest(opts.drawnLinePositions),
    arrayDigest(opts.baseLinePositions),
    arrayDigest(opts.lineNodes),
    arrayDigest(opts.stepData.elementIndex),
    arrayDigest(opts.stepData.stationNaturalCoord),
    arrayDigest(opts.stepData.values),
    arrayDigest(opts.stepData.localAxesZRec),
    arrayDigest(opts.stepData.localAxesQuaternion),
    opts.stepData.localAxesSources ? opts.stepData.localAxesSources.join(",") : "null",
    arrayDigest(opts.stepData.elementNodes),
    opts.stepData.companionStep?.component ?? "null",
    arrayDigest(opts.stepData.companionStep?.elementIndex),
    arrayDigest(opts.stepData.companionStep?.stationNaturalCoord),
    arrayDigest(opts.stepData.companionStep?.values),
  ].join("|");

  let slot = builds.get(opts.decls);
  if (!slot) builds.set(opts.decls, (slot = { last: null, count: 0 }));
  const cached = slot.last;
  if (
    cached &&
    cached.key === cacheKey &&
    cached.decls === opts.decls &&
    cached.definitions === (opts.definitions ?? null) &&
    cached.sequence === (opts.sequence ?? null) &&
    cached.stepLocalAxesZRec === opts.stepLocalAxesZRec &&
    cached.modelLocalAxesZRec === opts.modelLocalAxesZRec &&
    cached.modelTransformVecxzByTag === opts.modelTransformVecxzByTag &&
    cached.elementNodesById === opts.elementNodesById &&
    sameStepByComponent(cached.stepByComponent, opts.stepByComponent)
  ) {
    const climMatches =
      opts.clim == null
        ? cached.autoClim
        : opts.clim[0] === cached.geom.clim[0] && opts.clim[1] === cached.geom.clim[1];
    if (climMatches) {
      return cached.geom;
    }
  }

  slot.count++;

  // Group station rows in `stepData` by element ID.
  const stationsByEid = new Map<
    number,
    {
      xi: number[];
      values: number[];
      zRec: [number, number, number] | null;
      zRecSource: "step_local_axes" | "model_local_axes" | null;
      nodes: [number, number] | null;
    }
  >();
  const { elementIndex, stationNaturalCoord, values, localAxesZRec, localAxesQuaternion, localAxesSources, elementNodes } = opts.stepData;
  for (let i = 0; i < elementIndex.length; i++) {
    const eid = elementIndex[i]!;
    const xi = stationNaturalCoord[i]!;
    const val = values[i]!;
    let entry = stationsByEid.get(eid);
    if (!entry) {
      let zRec: [number, number, number] | null = null;
      if (localAxesZRec) {
        const zx = localAxesZRec[i * 3]!;
        const zy = localAxesZRec[i * 3 + 1]!;
        const zz = localAxesZRec[i * 3 + 2]!;
        if (Number.isFinite(zx) && Number.isFinite(zy) && Number.isFinite(zz)) {
          zRec = [zx, zy, zz];
        }
      }
      if (!zRec && localAxesQuaternion) {
        const z = quaternionToZRec(
          localAxesQuaternion[i * 4]!,
          localAxesQuaternion[i * 4 + 1]!,
          localAxesQuaternion[i * 4 + 2]!,
          localAxesQuaternion[i * 4 + 3]!,
        );
        if (Number.isFinite(z[0])) zRec = z;
      }
      const zRecSource = zRec ? (localAxesSources?.[i] ?? "model_local_axes") : null;
      let nodes: [number, number] | null = null;
      if (elementNodes && i * 2 + 1 < elementNodes.length) {
        const ni = elementNodes[i * 2]!;
        const nj = elementNodes[i * 2 + 1]!;
        if (Number.isFinite(ni) && Number.isFinite(nj)) {
          nodes = [ni, nj];
        }
      }
      entry = { xi: [], values: [], zRec, zRecSource, nodes };
      stationsByEid.set(eid, entry);
    }
    entry.xi.push(xi);
    entry.values.push(val);
  }

  // All .ladruno element IDs that join any 1-D beam in the model mesh (`opts.lineElement`),
  // regardless of current group/element visibility (`opts.visibleLineMap`).
  const allLineEids = new Set<number>();
  for (let segIdx = 0; segIdx < opts.lineElement.length; segIdx++) {
    const elemIdx = opts.lineElement[segIdx]!;
    const decl = opts.meshElements[elemIdx];
    if (!decl) continue;
    const eid = opts.join.byDeclPath.get(decl);
    if (eid !== undefined) allLineEids.add(eid);
  }
  let unjoinedRows = 0;
  for (let i = 0; i < elementIndex.length; i++) {
    if (!allLineEids.has(elementIndex[i]!)) unjoinedRows++;
  }

  // Map DeclPath -> first and last drawn line segment index (supporting multi-segment 1-D elements).
  const nSegs = opts.visibleLineMap ? opts.visibleLineMap.length : opts.lineElement.length;
  const candidateSegments: { segIdx: number; endSegIdx: number; decl: DeclPath; eid: number }[] = [];
  const byDeclCand = new Map<DeclPath, { segIdx: number; endSegIdx: number; decl: DeclPath; eid: number }>();
  for (let k = 0; k < nSegs; k++) {
    const segIdx = opts.visibleLineMap ? opts.visibleLineMap[k]! : k;
    const elemIdx = opts.lineElement[segIdx]!;
    const decl = opts.meshElements[elemIdx];
    if (!decl) continue;
    const existing = byDeclCand.get(decl);
    if (existing) {
      existing.endSegIdx = segIdx;
      continue;
    }
    const eid = opts.join.byDeclPath.get(decl);
    if (eid === undefined || !stationsByEid.has(eid)) continue;
    const cand = { segIdx, endSegIdx: segIdx, decl, eid };
    byDeclCand.set(decl, cand);
    candidateSegments.push(cand);
  }

  const beams: BeamDiagramSpan3D[] = [];
  const skippedBeamDecls: DeclPath[] = [];
  let skippedNonFiniteBeams = 0;
  let skippedZeroLengthBeams = 0;
  let skippedOrientationBeams = 0;
  const lengths: number[] = [];
  const elementLengths = new Map<number, number>();
  let maxAbsVal = 0;
  let minVal = Infinity;
  let maxVal = -Infinity;

  const jntByTransfTag = collectTransformJntOffsets(opts.decls);

  for (const { segIdx, endSegIdx, decl, eid } of candidateSegments) {
    const st = stationsByEid.get(eid)!;
    const badStation =
      st.values.length === 0 ||
      st.xi.length !== st.values.length ||
      st.values.some((v) => !Number.isFinite(v)) ||
      st.xi.some((x) => !Number.isFinite(x) || x < -1 - 1e-9 || x > 1 + 1e-9);
    if (badStation) {
      skippedNonFiniteBeams++;
      continue;
    }

    const oStart = segIdx * 6;
    const oEnd = endSegIdx * 6;
    let pStart: [number, number, number] = [
      opts.drawnLinePositions[oStart]!,
      opts.drawnLinePositions[oStart + 1]!,
      opts.drawnLinePositions[oStart + 2]!,
    ];
    let pEnd: [number, number, number] = [
      opts.drawnLinePositions[oEnd + 3]!,
      opts.drawnLinePositions[oEnd + 4]!,
      opts.drawnLinePositions[oEnd + 5]!,
    ];
    let bStart: [number, number, number] = [baseLine[oStart]!, baseLine[oStart + 1]!, baseLine[oStart + 2]!];
    let bEnd: [number, number, number] = [baseLine[oEnd + 3]!, baseLine[oEnd + 4]!, baseLine[oEnd + 5]!];

    // P0-2: Cross-check element connectivity (iNode, jNode) against cell corner nodes (nStart, nEnd).
    const declObj = opts.decls[decl];
    const inlineNodes = declObj?.element?.inlineNodes;
    const elemNodes: readonly [number, number] | null =
      opts.elementNodesById?.get(eid) ??
      st.nodes ??
      (inlineNodes && inlineNodes.length >= 2
        ? [inlineNodes[0]!, inlineNodes[inlineNodes.length - 1]!]
        : null);
    let nodeStart: number | undefined;
    let nodeEnd: number | undefined;
    if (opts.lineNodes && endSegIdx * 2 + 1 < opts.lineNodes.length) {
      const nStart = opts.lineNodes[segIdx * 2]!;
      const nEnd = opts.lineNodes[endSegIdx * 2 + 1]!;
      nodeStart = nStart;
      nodeEnd = nEnd;
      if (elemNodes) {
        const [iNode, jNode] = elemNodes;
        if (iNode === nStart && jNode === nEnd && iNode !== jNode) {
          // Forward orientation: cell corner order matches element (iNode -> jNode).
        } else if (iNode === nEnd && jNode === nStart && iNode !== jNode) {
          // Reversed orientation: flip pStart <-> pEnd so xi = -1 sits at iNode and xLocal runs iNode -> jNode.
          [pStart, pEnd] = [pEnd, pStart];
          [bStart, bEnd] = [bEnd, bStart];
          nodeStart = iNode;
          nodeEnd = jNode;
        } else {
          skippedOrientationBeams++;
          continue;
        }
      }
    } else if (elemNodes) {
      [nodeStart, nodeEnd] = elemNodes;
    }

    // Shift span endpoints to flexible clear span [pIPrime, pJPrime] when element has rigid joint offsets
    const meta0 = declObj?.element?.metas[0];
    if (meta0) {
      const jnt = resolveElementJointOffset(meta0.type, meta0.args, pStart, pEnd, jntByTransfTag);
      if (jnt) {
        pStart = [pStart[0] + jnt.dI[0], pStart[1] + jnt.dI[1], pStart[2] + jnt.dI[2]];
        pEnd = [pEnd[0] + jnt.dJ[0], pEnd[1] + jnt.dJ[1], pEnd[2] + jnt.dJ[2]];
      }
      // An end zone runs along the element: the undeformed one's is its own.
      const base = resolveElementJointOffset(meta0.type, meta0.args, bStart, bEnd, jntByTransfTag);
      if (base) {
        bStart = [bStart[0] + base.dI[0], bStart[1] + base.dI[1], bStart[2] + base.dI[2]];
        bEnd = [bEnd[0] + base.dJ[0], bEnd[1] + base.dJ[1], bEnd[2] + base.dJ[2]];
      }
    }

    const dx = pEnd[0] - pStart[0];
    const dy = pEnd[1] - pStart[1];
    const dz = pEnd[2] - pStart[2];
    const chord = Math.hypot(dx, dy, dz);
    const length = Math.hypot(bEnd[0] - bStart[0], bEnd[1] - bStart[1], bEnd[2] - bStart[2]);
    if (!Number.isFinite(chord) || chord < 1e-12 || !Number.isFinite(length) || length < 1e-12) {
      skippedZeroLengthBeams++;
      continue;
    }
    const xLocal: [number, number, number] = [dx / chord, dy / chord, dz / chord];

    let extrudeDir: [number, number, number];
    let zRecSource: ZRecSource;

    if (plane === "screen") {
      extrudeDir = screenExtrusionDirection(xLocal, opts.cameraViewDir);
      zRecSource = "screen";
    } else {
      // Priority 1: per-step RESULTS/ON_ELEMENTS/LOCAL_AXES (via opts.stepLocalAxesZRec or stepData with source "step_local_axes")
      // Priority 2: MODEL/LOCAL_AXES/<class>/FRAME (via opts.modelLocalAxesZRec or stepData with source "model_local_axes")
      // Priority 3: model.h5 /opensees/transforms/<name>/per_element_vecxz + per_element_emitted_tag
      // Priority 4: defaultVecxz(xLocal) in 2-D or for axial/torsion (N, T, eps, theta)
      let zRec: readonly [number, number, number] | null = null;
      let source: ZRecSource | null = null;

      const stepZ = opts.stepLocalAxesZRec?.get(eid) ?? (st.zRecSource === "step_local_axes" ? st.zRec : null);
      if (stepZ && Number.isFinite(stepZ[0]) && Number.isFinite(stepZ[1]) && Number.isFinite(stepZ[2])) {
        zRec = stepZ;
        source = "step_local_axes";
      } else {
        const modelZ = opts.modelLocalAxesZRec?.get(eid) ?? st.zRec;
        if (modelZ && Number.isFinite(modelZ[0]) && Number.isFinite(modelZ[1]) && Number.isFinite(modelZ[2])) {
          zRec = modelZ;
          source = "model_local_axes";
        } else {
          const transfZ = declObj ? elementTransformVecxzFromState(opts.decls, declObj, opts.modelTransformVecxzByTag) : null;
          if (transfZ) {
            zRec = transfZ;
            source = "model_transform";
          } else if (is2D || !needs3dFrame) {
            zRec = defaultVecxz(xLocal);
            source = "default_vecxz";
          }
        }
      }

      if (!zRec || !source) {
        // Fail-closed on 3-D shear/moment/curvature when no local frame is recorded.
        skippedBeamDecls.push(decl);
        continue;
      }

      let axes = beamLocalAxes(xLocal, zRec);
      if (!axes && (is2D || !needs3dFrame)) {
        // A degenerate frame (vecxz parallel to the chord) is replaced by the
        // default only where no 3-D bending frame is needed (#2473).
        axes = beamLocalAxes(xLocal, defaultVecxz(xLocal));
        source = "default_vecxz";
      }
      if (!axes) {
        // Fail-closed: a degenerate recorded frame in 3-D is never guessed.
        skippedBeamDecls.push(decl);
        continue;
      }
      if (axisChoice === "y") {
        extrudeDir = axes.yLocal;
      } else if (component === "My" || component === "kappaY") {
        // Right-hand rule about +yLocal = zLocal x xLocal puts tension on +zLocal for My > 0
        // and on -zLocal for My < 0 (opposite to Mz about +zLocal = xLocal x yLocal).
        // Using -zLocal as the unflipped (compression-side) baseline makes flipSign=true
        // (signMult = -1) extrude on the tension side (+My * zLocal), matching Mz.
        extrudeDir = [-axes.zLocal[0], -axes.zLocal[1], -axes.zLocal[2]];
      } else {
        extrudeDir = axes.zLocal;
      }
      zRecSource = source;
    }

    // Sort stations by ascending xi; expand single-station (xi = 0) to [-1, +1].
    const pairs = st.xi.map((xi, idx) => ({ xi, v: st.values[idx]! })).sort((a, b) => a.xi - b.xi);
    let xiArr: Float64Array;
    let valArr: Float64Array;
    if (pairs.length === 1) {
      xiArr = new Float64Array([-1, 1]);
      valArr = new Float64Array([pairs[0]!.v, pairs[0]!.v]);
    } else {
      xiArr = Float64Array.from(pairs.map((p) => p.xi));
      valArr = Float64Array.from(pairs.map((p) => p.v));
    }

    lengths.push(length);
    elementLengths.set(eid, length);
    beams.push({
      decl,
      elementId: eid,
      segmentIndex: segIdx,
      endSegmentIndex: endSegIdx,
      ...(nodeStart !== undefined ? { nodeStart } : {}),
      ...(nodeEnd !== undefined ? { nodeEnd } : {}),
      pStart,
      pEnd,
      length,
      xLocal,
      extrudeDir,
      zRecSource,
      xi: xiArr,
      values: valArr,
    });
  }

  // E2b: Exact span-load reconstruction from `/opensees/patterns/*/loads/elements`
  // when `component` is a force/moment (`N`, `Vy`, `Vz`, `T`, `My`, `Mz`).
  let exactSpanCount = 0;
  let interpolatedSpanCount = 0;
  const spanReasonSet = new Set<string>();
  if (beams.length > 0) {
    if (isBeamForceComponent(component) && opts.definitions) {
      const stepByComp: Partial<Record<LineStationComponent, LadrunoLineStationStep>> = {
        ...opts.stepByComponent,
        [component]: opts.stepData,
      };
      if (opts.stepData.companionStep && !stepByComp[opts.stepData.companionStep.component]) {
        stepByComp[opts.stepData.companionStep.component] = opts.stepData.companionStep;
      }
      const reconstructions = reconstructSpanDiagramsForStep({
        component,
        stepByComponent: stepByComp,
        elementLengths,
        join: opts.join,
        decls: opts.decls,
        definitions: opts.definitions,
        sequence: opts.sequence ?? null,
        ndm: opts.ndm,
        resultsStage: opts.resultsStage ?? null,
        stageIndex: opts.stageIndex,
        time: opts.stepTime ?? opts.stepData.time,
        nSub: opts.samplesPerSegment,
        closureTolerance: opts.closureTolerance,
      });
      for (const b of beams) {
        const rec = reconstructions.get(b.elementId);
        if (rec && rec.mode === "exact") {
          b.xi = rec.xi;
          b.values = rec.values;
          b.spanMode = "exact";
          b.spanReason = null;
          exactSpanCount++;
        } else {
          const reason = rec && rec.mode === "interpolated" ? rec.reason : "end stations do not span [-1, +1]";
          b.spanMode = "interpolated";
          b.spanReason = reason;
          interpolatedSpanCount++;
          if (reason) spanReasonSet.add(reason);
        }
      }
    } else {
      for (const b of beams) {
        b.spanMode = "interpolated";
        const reason = !isBeamForceComponent(component)
          ? `section deformation (${component}) uses recorded stations`
          : b.xi.length > 2 && b.xi.some((x) => Math.abs(x) < 1 - 1e-3)
            ? "interior Gauss stations recorded"
            : "no /opensees load definitions";
        b.spanReason = reason;
        interpolatedSpanCount++;
        spanReasonSet.add(reason);
      }
    }
  }

  for (const b of beams) {
    for (let i = 0; i < b.values.length; i++) {
      const v = b.values[i]!;
      const av = Math.abs(v);
      if (av > maxAbsVal) maxAbsVal = av;
      if (v < minVal) minVal = v;
      if (v > maxVal) maxVal = v;
    }
  }

  const clim: [number, number] = opts.clim
    ? [opts.clim[0], opts.clim[1]]
    : minVal <= maxVal
      ? [minVal, maxVal]
      : [-1, 1];
  const rawClimPeak = opts.clim ? Math.max(Math.abs(opts.clim[0]), Math.abs(opts.clim[1])) : maxAbsVal;
  const peakRef = rawClimPeak > 0 ? rawClimPeak : maxAbsVal;
  const lChar = opts.charLength ?? medianOf(lengths);
  const autoScale = peakRef > 1e-30 ? (0.15 * lChar) / peakRef : opts.charLength !== undefined ? 0 : 1;
  const effectiveScale = autoScale * userScale;

  const triPos: number[] = [];
  const triVal: number[] = [];
  const triUV: number[] = [];
  const triCol: number[] = [];
  const triBeam: number[] = [];
  const profilePos: number[] = [];
  const profileVal: number[] = [];
  const profileBeam: number[] = [];
  const riserPos: number[] = [];
  const riserVal: number[] = [];
  const riserBeam: number[] = [];
  const labelAnchors: DiagramLabelAnchor[] = [];

  const pushTri = (
    beamIdx: number,
    a: readonly [number, number, number],
    b: readonly [number, number, number],
    c: readonly [number, number, number],
    va: number,
    vb: number,
    vc: number,
    signHint = 0,
  ) => {
    triPos.push(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]);
    triVal.push(va, vb, vc);
    triUV.push(rampT(va, clim[0], clim[1]), rampT(vb, clim[0], clim[1]), rampT(vc, clim[0], clim[1]));
    const ca = colorForValue(va, cmap, clim[0], clim[1], signHint, theme);
    const cb = colorForValue(vb, cmap, clim[0], clim[1], signHint, theme);
    const cc = colorForValue(vc, cmap, clim[0], clim[1], signHint, theme);
    triCol.push(ca[0], ca[1], ca[2], cb[0], cb[1], cb[2], cc[0], cc[1], cc[2]);
    triBeam.push(beamIdx);
  };

  beams.forEach((beam, beamIdx) => {
    const nSt = beam.xi.length;
    const basePts: [number, number, number][] = [];
    const topPts: [number, number, number][] = [];
    const chord = [beam.pEnd[0] - beam.pStart[0], beam.pEnd[1] - beam.pStart[1], beam.pEnd[2] - beam.pStart[2]] as const;

    let peakIdx = 0;
    let peakAbs = -1;

    for (let s = 0; s < nSt; s++) {
      const u = (beam.xi[s]! + 1) * 0.5;
      const bx = beam.pStart[0] + u * chord[0];
      const by = beam.pStart[1] + u * chord[1];
      const bz = beam.pStart[2] + u * chord[2];
      const vRaw = beam.values[s]!;
      const offset = signMult * vRaw * effectiveScale;
      const tx = bx + offset * beam.extrudeDir[0];
      const ty = by + offset * beam.extrudeDir[1];
      const tz = bz + offset * beam.extrudeDir[2];
      basePts.push([bx, by, bz]);
      topPts.push([tx, ty, tz]);

      // Station riser tick: base -> top
      riserPos.push(bx, by, bz, tx, ty, tz);
      riserVal.push(vRaw, vRaw);
      riserBeam.push(beamIdx);

      const av = Math.abs(vRaw);
      if (av > peakAbs) {
        peakAbs = av;
        peakIdx = s;
      }
    }

    labelAnchors.push({
      decl: beam.decl,
      elementId: beam.elementId,
      value: beam.values[peakIdx]!,
      position: topPts[peakIdx]!,
    });

    for (let s = 0; s + 1 < nSt; s++) {
      const p1Base = basePts[s]!;
      const p2Base = basePts[s + 1]!;
      const p1Top = topPts[s]!;
      const p2Top = topPts[s + 1]!;
      const v1Raw = beam.values[s]!;
      const v2Raw = beam.values[s + 1]!;

      // Top profile segment
      profilePos.push(p1Top[0], p1Top[1], p1Top[2], p2Top[0], p2Top[1], p2Top[2]);
      profileVal.push(v1Raw, v2Raw);
      profileBeam.push(beamIdx);

      if (v1Raw * v2Raw < 0) {
        // Zero crossing between station s and station s + 1: split at pZero on the chord into two non-degenerate triangles.
        const t = Math.abs(v1Raw) / (Math.abs(v1Raw) + Math.abs(v2Raw));
        const pZero: [number, number, number] = [
          p1Base[0] + t * (p2Base[0] - p1Base[0]),
          p1Base[1] + t * (p2Base[1] - p1Base[1]),
          p1Base[2] + t * (p2Base[2] - p1Base[2]),
        ];
        pushTri(beamIdx, p1Base, pZero, p1Top, v1Raw, 0, v1Raw, Math.sign(v1Raw));
        pushTri(beamIdx, pZero, p2Base, p2Top, 0, v2Raw, v2Raw, Math.sign(v2Raw));
      } else {
        const signHint = Math.sign(v1Raw || v2Raw);
        pushTri(beamIdx, p1Base, p2Base, p2Top, v1Raw, v2Raw, v2Raw, signHint);
        pushTri(beamIdx, p1Base, p2Top, p1Top, v1Raw, v2Raw, v1Raw, signHint);
      }
    }
  });

  const skippedCount = skippedBeamDecls.length;
  const reasons: string[] = [];
  if (skippedCount > 0) {
    reasons.push(
      `${skippedCount} 3-D beam${skippedCount === 1 ? "" : "s"} skipped: ${component} in local plane requires LOCAL_AXES or geomTransf vecxz that is unambiguous and not parallel to the beam (never guessed in 3-D).`,
    );
  }
  if (skippedOrientationBeams > 0) {
    reasons.push(
      `${skippedOrientationBeams} beam${skippedOrientationBeams === 1 ? "" : "s"} skipped: element connectivity (iNode, jNode) contradicts mesh cell corner nodes.`,
    );
  }
  if (skippedNonFiniteBeams > 0) {
    reasons.push(
      `${skippedNonFiniteBeams} beam${skippedNonFiniteBeams === 1 ? "" : "s"} skipped: non-finite station value or natural coordinate xi outside [-1, 1].`,
    );
  }
  if (skippedZeroLengthBeams > 0) {
    reasons.push(
      `${skippedZeroLengthBeams} beam${skippedZeroLengthBeams === 1 ? "" : "s"} skipped: zero or non-finite chord length.`,
    );
  }
  const totalRows = elementIndex.length;
  if (unjoinedRows > 0) {
    if (unjoinedRows === totalRows) {
      reasons.push(
        `No line-station row joins a drawn 1-D beam (${unjoinedRows} of ${totalRows} station row${totalRows === 1 ? "" : "s"} unjoined).`,
      );
    } else {
      reasons.push(
        `${unjoinedRows} of ${totalRows} station row${totalRows === 1 ? "" : "s"} unjoined (no matching 1-D beam in mesh).`,
      );
    }
  } else if (beams.length === 0 && reasons.length === 0) {
    reasons.push("No line-station row joins a drawn 1-D beam.");
  }
  if (
    opts.deformed &&
    beams.some((b) => b.zRecSource !== "step_local_axes" && b.zRecSource !== "screen")
  ) {
    reasons.push(
      "Deformed baseline uses reference local frame (no per-step RESULTS/ON_ELEMENTS/LOCAL_AXES recorded).",
    );
  }
  const notice = reasons.length > 0 ? reasons.join(" ") : null;

  const geom: LineDiagram3DGeometry = {
    component,
    triPositions: new Float32Array(triPos),
    triValues: new Float32Array(triVal),
    triUVs: new Float32Array(triUV),
    triColors: new Float32Array(triCol),
    triBeamIndex: new Int32Array(triBeam),
    profilePositions: new Float32Array(profilePos),
    profileValues: new Float32Array(profileVal),
    profileBeamIndex: new Int32Array(profileBeam),
    riserPositions: new Float32Array(riserPos),
    riserValues: new Float32Array(riserVal),
    riserBeamIndex: new Int32Array(riserBeam),
    beams,
    labelAnchors,
    peakAbsValue: maxAbsVal,
    autoScale,
    effectiveScale,
    clim,
    skippedUnorientedBeams: skippedCount,
    skippedOrientationMismatchBeams: skippedOrientationBeams,
    skippedBeamDecls,
    notice,
    exactSpanCount,
    interpolatedSpanCount,
    spanReasons: [...spanReasonSet],
  };

  slot.last = {
    key: cacheKey,
    decls: opts.decls,
    definitions: opts.definitions ?? null,
    sequence: opts.sequence ?? null,
    stepLocalAxesZRec: opts.stepLocalAxesZRec,
    modelLocalAxesZRec: opts.modelLocalAxesZRec,
    modelTransformVecxzByTag: opts.modelTransformVecxzByTag,
    elementNodesById: opts.elementNodesById,
    stepByComponent: opts.stepByComponent,
    autoClim: opts.clim == null,
    geom,
  };

  return geom;
}

