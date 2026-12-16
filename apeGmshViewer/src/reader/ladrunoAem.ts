// Read Contract 2 `.ladruno` (FORMAT_VERSION = 1, FORMAT_MINOR_VERSION >= 3)
// AEM rigid-block, dual-interface, rebar, and active-contact datasets lazily
// via h5wasm (ADR 0142 D3 & 2026-12-15 Slice 5 minor-4 amendment).
//
// Minor 3 (frozen Mode F):
//   MODEL/AEM_BLOCKS/{ID(<i8), CENTROID0, MASS, INERTIA, VERTEX_OFFSETS, LOCAL_VERTICES, [THICKNESS]}
//   MODEL/AEM_INTERFACES/{ID(<i8), BLOCK_PAIRS(<i8), [FACE_SEGMENTS|FACE_QUADS], NUM_SPRINGS}
//   RESULTS/ON_AEM_BLOCKS/{STEP, TIME, DISPLACEMENT, VELOCITY, [ENERGY], [ENERGY_BALANCE], [ACTIVE_CONTACTS]}
//   RESULTS/ON_AEM_INTERFACES/{STEP, TIME, DAMAGE, SEPARATED}
//
// Minor >= 4 (Domain-native Mode A / mixed FE+AEM written by LadrunoRecorder):
//   MODEL/AEM_BLOCKS/{ID(<i4 Domain node tags ⊆ MODEL/NODES/ID), @UNIT_LENGTH/FORCE/TIME, @GEOMETRY_SOURCE, ...}
//   MODEL/AEM_INTERFACES/{ID(<i4 Domain elem tags), BLOCK_PAIRS(<i4 0-based), ...}
//   MODEL/AEM_REBARS/{ID(<i4), IFACE_INDEX(<i4), ANCHOR0, AXIS0, AREA} (optional)
//   RESULTS/ON_AEM_BLOCKS/{STEP, TIME, DISPLACEMENT, VELOCITY, ACTIVE(<u1), [ACTIVE_CONTACTS]} (no ENERGY/ENERGY_BALANCE)
//   RESULTS/ON_AEM_INTERFACES/{STEP, TIME, DAMAGE, SEPARATED, CRACK_WIDTH, FORCE, STATE_CODE}
//   RESULTS/ON_AEM_REBARS/{STEP, TIME, STRAIN, STRESS, STATE_CODE} (optional, paired with MODEL/AEM_REBARS)
//   RESULTS/ON_AEM_CONTACTS/{STEP, TIME, OFFSETS(<i8), POINTS, FORCE, PAIR_IDS(<i4)} (optional CSR)
//   RESULTS/ON_DOMAIN/energyBalance (canonical energy table, optional on static stages)
//
// Browser-safe: no Node imports, no value imports from src/state/.

import { H5T_FLOAT, H5T_INTEGER, isDataset, isGroup, oneValue, toFloat64, trimNulAndSpace } from "./h5util.ts";
import type { LDataset, LGroup } from "./ladrunoTypes.ts";

/** Minimum `INFO@FORMAT_MINOR_VERSION` carrying Contract 2 AEM groups (ADR 0142 D3). */
export const LADRUNO_AEM_MINOR = 3;
/** Widened Domain-native / mixed FE+AEM Contract 2 minor version (ADR 0142 Slice 5). */
const LADRUNO_AEM_MINOR_V4 = 4;

const MAX_SAFE = Number.MAX_SAFE_INTEGER;

export interface AemCtors {
  Group: new (...a: never[]) => unknown;
  Dataset: new (...a: never[]) => unknown;
}

/** Plain metadata indexed per AEM stage at open (never holds step arrays). */
export interface AemStageMeta {
  stageId: string;
  group: string;
  formatMinorVersion: number;
  ndm: 2 | 3;
  numBlocks: number;
  numInterfaces: number;
  hasInterfaces: boolean;
  hasActiveMask: boolean;
  hasCrackWidth: boolean;
  hasForce: boolean;
  hasStateCode: boolean;
  numRebars: number;
  hasContacts: boolean;
  hasDomainEnergy: boolean;
  /** `"contract1"` or `"synthesized"` on minor >= 4; null on minor 3. */
  geometrySource: "contract1" | "synthesized" | null;
  unitLength: string | null;
  unitForce: string | null;
  unitTime: string | null;
  unitSystem: string | null;
  sourceSetId: string | null;
  nOutputs: number;
  steps: number[];
  time: number[];
  torn: string | null;
}

/** Static Contract 2 AEM block, interface, and rebar geometry read from `MODEL/AEM_*`. */
export interface LadrunoAemModel {
  ndm: 2 | 3;
  formatMinorVersion: number;
  geometrySource: "contract1" | "synthesized" | null;
  /** (nb,) block IDs (int64 on minor 3, int32 Domain node tags on minor >= 4) */
  blockIds: Float64Array;
  /** (nb * ndm,) initial block centroids */
  centroid0: Float64Array;
  /** (nb,) block mass */
  mass: Float64Array;
  /** (nb,) Iz in 2D, or (nb * 3,) principal [Ixx, Iyy, Izz] in 3D */
  inertia: Float64Array;
  /** (nb + 1,) CSR offsets into `localVertices` */
  vertexOffsets: Float64Array;
  /** (nVerts * ndm,) block-local vertices */
  localVertices: Float64Array;
  /** (nb,) out-of-plane thickness in 2D; null in 3D */
  thickness: Float64Array | null;
  /** Optional interface geometry from `MODEL/AEM_INTERFACES` */
  interfaces: {
    ids: Float64Array;
    /** (ni * 2,) 0-based `[bi, bj]` block positions into `AEM_BLOCKS` */
    blockPairs: Float64Array;
    /** (ni * 4,) `[x0, y0, x1, y1]` in 2D; null in 3D */
    faceSegments: Float64Array | null;
    /** (ni * 12,) 4 CCW world corners `[p0..p3]` in 3D; null when absent */
    faceQuads: Float64Array | null;
    numSprings: Float64Array;
  } | null;
  /** Optional minor-4 reinforcement-bar geometry from `MODEL/AEM_REBARS` */
  rebars: {
    ids: Float64Array;
    /** (nr,) 0-based host interface indices into `AEM_INTERFACES` */
    ifaceIndex: Float64Array;
    /** (nr * ndm,) initial rebar anchor points */
    anchor0: Float64Array;
    /** (nr * ndm,) initial unit bar direction vectors */
    axis0: Float64Array;
    /** (nr,) cross-sectional bar areas */
    area: Float64Array;
  } | null;
}

/** One lazily read output frame from `RESULTS/ON_AEM_*` (and optional `ON_DOMAIN/energyBalance`). */
export interface LadrunoAemOutput {
  output: number;
  step: number;
  time: number;
  /** (nb * ndof,) per-block displacement */
  displacement: Float64Array;
  /** (nb * ndof,) per-block velocity */
  velocity: Float64Array;
  /** (nb,) `1` = active, `0` = deactivated/unborn on minor >= 4; null on minor 3 */
  active: Uint8Array | null;
  /** (4,) minor-3 `[kinetic, internal, gravityWork, contactWork]` (zeros on minor >= 4) */
  energy: Float64Array;
  /** Canonical `RESULTS/ON_DOMAIN/energyBalance` row on minor >= 4 when present; null otherwise */
  domainEnergy: {
    components: string[];
    values: Float64Array;
  } | null;
  /** active contact count at this output */
  activeContacts: number;
  interfaces: {
    /** (ni,) interface damage in `[0, 1]` */
    damage: Float64Array;
    /** (ni,) `0` = intact/cracked, `1` = separated */
    separated: Uint8Array;
    /** (ni,) max crack opening width in `UNIT_LENGTH` (minor >= 4; null on minor 3) */
    crackWidth: Float64Array | null;
    /** (ni * (3|6),) deformed mid-plane resultant force `[N,V,M]` or `[N,V1,V2,T,M1,M2]` (minor >= 4) */
    force: Float64Array | null;
    /** (ni,) `0=intact, 1=cracked, 2=cut, 3=crushed, 4=separated` (minor >= 4) */
    stateCode: Uint8Array | null;
  } | null;
  /** Optional minor-4 rebar state at this output */
  rebars: {
    strain: Float64Array;
    stress: Float64Array;
    /** (nr,) `0=elastic, 1=yielded, 2=ruptured` */
    stateCode: Uint8Array;
  } | null;
  /** Optional minor-4 CSR active contact forces sliced for this output */
  contacts: {
    /** (c * ndm,) world contact points */
    points: Float64Array;
    /** (c * ndm,) world contact force acting on `pairIds[c*2]` */
    force: Float64Array;
    /** (c * 2,) `[blockIdI, blockIdJ_or_-1]` */
    pairIds: Float64Array;
  } | null;
}

function optGroup(h5: AemCtors, parent: LGroup, name: string): LGroup | null {
  if (!parent.keys().includes(name)) return null;
  const x = parent.get(name);
  return isGroup(h5, x) ? (x as LGroup) : null;
}

function reqDataset(h5: AemCtors, parent: LGroup, name: string): LDataset {
  if (!parent.keys().includes(name)) throw new Error(`${parent.path}/${name}: missing dataset`);
  const x = parent.get(name);
  if (!isDataset(h5, x)) throw new Error(`${parent.path}/${name}: expected a dataset`);
  return x as LDataset;
}

function optDataset(h5: AemCtors, parent: LGroup, name: string): LDataset | null {
  if (!parent.keys().includes(name)) return null;
  const x = parent.get(name);
  return isDataset(h5, x) ? (x as LDataset) : null;
}

function optAttrStr(parent: LGroup, name: string): string | null {
  const a = parent.attrs[name];
  if (!a) return null;
  const v = oneValue(a.value);
  if (typeof v !== "string") return null;
  const t = trimNulAndSpace(v);
  return t.length > 0 ? t : null;
}

function optAttrInt(parent: LGroup, name: string): number | null {
  const a = parent.attrs[name];
  if (!a) return null;
  const v = oneValue(a.value);
  if (typeof v === "bigint") return Number(v);
  if (typeof v === "number" && Number.isInteger(v)) return v;
  return null;
}

function readInts(ds: LDataset, expectWidth?: 4 | 8): Float64Array {
  if (ds.metadata.type !== H5T_INTEGER) throw new Error(`${ds.path}: expected integer dataset (C2-AEM-DTYPE)`);
  const v = ds.value;
  if (expectWidth === 4 && !(v instanceof Int32Array)) {
    throw new Error(`${ds.path}: minor >= 4 requires <i4 (Int32Array), got ${Object.prototype.toString.call(v)} (C2-AEM-DTYPE)`);
  }
  if (expectWidth === 8 && !(v instanceof BigInt64Array)) {
    throw new Error(`${ds.path}: minor 3 requires <i8 (BigInt64Array), got ${Object.prototype.toString.call(v)} (C2-AEM-DTYPE)`);
  }
  if (v instanceof BigInt64Array || v instanceof BigUint64Array) {
    const out = new Float64Array(v.length);
    for (let i = 0; i < v.length; i++) {
      const bi = v[i]!;
      const n = Number(bi);
      if (Math.abs(n) > MAX_SAFE) throw new Error(`${ds.path}[${i}]: int64 ${bi.toString()} exceeds safe integer range`);
      out[i] = n;
    }
    return out;
  }
  if (v instanceof Int32Array || v instanceof Uint32Array || v instanceof Int16Array || v instanceof Uint16Array || v instanceof Int8Array || v instanceof Uint8Array) {
    return Float64Array.from(v);
  }
  throw new Error(`${ds.path}: unsupported integer array ${Object.prototype.toString.call(v)}`);
}

class AemDtypeError extends Error {
  constructor(_kind: "dtype", message: string) {
    super(message);
  }
}

function readFloats(ds: LDataset): Float64Array {
  if (ds.metadata.type !== H5T_FLOAT) throw new Error(`${ds.path}: expected float dataset`);
  return toFloat64(ds.value, ds.path, AemDtypeError);
}

function sliceFloatRow(ds: LDataset, row: number, expectedCols: number): Float64Array {
  const shape = ds.shape;
  if (!shape || shape.length < 2) throw new Error(`${ds.path}: expected rank >= 2 dataset`);
  const ranges: ([number, number] | [])[] = [[row, row + 1]];
  for (let d = 1; d < shape.length; d++) ranges.push([]);
  const raw = ds.slice(ranges);
  const arr = toFloat64(raw, `${ds.path}[${row}]`, AemDtypeError);
  if (arr.length !== expectedCols) throw new Error(`${ds.path}[${row}]: expected ${expectedCols} values, got ${arr.length}`);
  return arr;
}

function sliceUint8Row(ds: LDataset, row: number, expectedCols: number, clampBool = false): Uint8Array {
  const raw = ds.slice([[row, row + 1], []]);
  let out: Uint8Array;
  if (raw instanceof Uint8Array) out = raw;
  else if (raw instanceof Int8Array || raw instanceof Uint16Array || raw instanceof Int32Array || raw instanceof Uint32Array) {
    out = Uint8Array.from(raw, (x) => (clampBool ? (x ? 1 : 0) : x & 0xff));
  } else {
    throw new Error(`${ds.path}[${row}]: expected uint8 array, got ${Object.prototype.toString.call(raw)}`);
  }
  if (out.length !== expectedCols) throw new Error(`${ds.path}[${row}]: expected ${expectedCols} values, got ${out.length}`);
  return out;
}

function sliceIntScalar(ds: LDataset, row: number): number {
  const raw = ds.slice([[row, row + 1]]);
  if (raw instanceof BigInt64Array || raw instanceof BigUint64Array) return Number(raw[0]!);
  if (raw instanceof Int32Array || raw instanceof Uint32Array || raw instanceof Int16Array || raw instanceof Uint16Array || raw instanceof Int8Array || raw instanceof Uint8Array) {
    return Number(raw[0]!);
  }
  throw new Error(`${ds.path}[${row}]: expected integer scalar`);
}

function sliceIntRange(ds: LDataset, start: number, end: number): Float64Array {
  if (end <= start) return new Float64Array(0);
  const shape = ds.shape;
  const ranges: ([number, number] | [])[] = [[start, end]];
  for (let d = 1; d < (shape?.length ?? 1); d++) ranges.push([]);
  const raw = ds.slice(ranges);
  if (raw instanceof BigInt64Array || raw instanceof BigUint64Array) return Float64Array.from(raw, Number);
  if (raw instanceof Int32Array || raw instanceof Uint32Array || raw instanceof Int16Array || raw instanceof Uint16Array || raw instanceof Int8Array || raw instanceof Uint8Array) {
    return Float64Array.from(raw);
  }
  throw new Error(`${ds.path}[${start}:${end}]: expected integer array`);
}

function sliceFloatRange(ds: LDataset, start: number, end: number): Float64Array {
  if (end <= start) return new Float64Array(0);
  const shape = ds.shape;
  const ranges: ([number, number] | [])[] = [[start, end]];
  for (let d = 1; d < (shape?.length ?? 1); d++) ranges.push([]);
  return toFloat64(ds.slice(ranges), `${ds.path}[${start}:${end}]`, AemDtypeError);
}

/** Whether `stageGroup` carries any Contract 2 AEM model or result group. */
export function aemEvidence(stageGroup: LGroup, h5: AemCtors): boolean {
  try {
    const model = optGroup(h5, stageGroup, "MODEL");
    if (model && (model.keys().includes("AEM_BLOCKS") || model.keys().includes("AEM_INTERFACES") || model.keys().includes("AEM_REBARS"))) return true;
    const res = optGroup(h5, stageGroup, "RESULTS");
    if (res && (res.keys().includes("ON_AEM_BLOCKS") || res.keys().includes("ON_AEM_INTERFACES") || res.keys().includes("ON_AEM_REBARS") || res.keys().includes("ON_AEM_CONTACTS"))) {
      return true;
    }
    return false;
  } catch {
    return false;
  }
}

interface InternalAemStage {
  meta: AemStageMeta;
  stageGroup: LGroup;
  modelBlocks: LGroup;
  modelIfaces: LGroup | null;
  modelRebars: LGroup | null;
  resBlocks: LGroup;
  resIfaces: LGroup | null;
  resRebars: LGroup | null;
  resContacts: LGroup | null;
  domainEnergy: LGroup | null;
  domainEnergyComponents: string[];
  modelCache: LadrunoAemModel | null;
}

/**
 * Indexes all Contract 2 minor >= 3 AEM stages of one `.ladruno` file at open
 * and reads static geometry (`readModel`) and single frames (`readOutput`) lazily.
 */
export class LadrunoAem {
  readonly stages: AemStageMeta[] = [];
  readonly refused: { stageId: string; group: string; reason: string }[] = [];
  private readonly h5: AemCtors;
  private readonly formatMinorVersion: number;
  private readonly byId = new Map<string, InternalAemStage>();

  constructor(
    h5: AemCtors,
    stageGroups: readonly { id: string; group: LGroup }[],
    spatialDim: number | null,
    formatMinorVersion = LADRUNO_AEM_MINOR,
  ) {
    this.h5 = h5;
    this.formatMinorVersion = formatMinorVersion;
    const isV4 = formatMinorVersion >= LADRUNO_AEM_MINOR_V4;
    const idWidth: 4 | 8 = isV4 ? 4 : 8;

    for (const s of stageGroups) {
      const model = optGroup(h5, s.group, "MODEL");
      const res = optGroup(h5, s.group, "RESULTS");
      const hasMb = model !== null && model.keys().includes("AEM_BLOCKS");
      const hasRb = res !== null && res.keys().includes("ON_AEM_BLOCKS");
      const hasMi = model !== null && model.keys().includes("AEM_INTERFACES");
      const hasRi = res !== null && res.keys().includes("ON_AEM_INTERFACES");
      const hasMr = model !== null && model.keys().includes("AEM_REBARS");
      const hasRr = res !== null && res.keys().includes("ON_AEM_REBARS");
      const hasRc = res !== null && res.keys().includes("ON_AEM_CONTACTS");
      if (!hasMb && !hasRb && !hasMi && !hasRi && !hasMr && !hasRr && !hasRc) continue;

      try {
        if (hasMb !== hasRb) {
          throw new Error(`C2-AEM-PAIR: MODEL/AEM_BLOCKS (${hasMb}) and RESULTS/ON_AEM_BLOCKS (${hasRb}) must appear together`);
        }
        if (hasMi !== hasRi) {
          throw new Error(`C2-AEM-PAIR: MODEL/AEM_INTERFACES (${hasMi}) and RESULTS/ON_AEM_INTERFACES (${hasRi}) must appear together`);
        }
        if (hasMr !== hasRr) {
          throw new Error(`C2-AEM-PAIR: MODEL/AEM_REBARS (${hasMr}) and RESULTS/ON_AEM_REBARS (${hasRr}) must appear together`);
        }
        if (!hasMb) {
          throw new Error("C2-AEM-PAIR: AEM_INTERFACES/REBARS/CONTACTS present without matching MODEL/AEM_BLOCKS and RESULTS/ON_AEM_BLOCKS");
        }
        if (hasMr && !hasMi) {
          throw new Error("C2-AEM-PAIR: MODEL/AEM_REBARS requires MODEL/AEM_INTERFACES");
        }
        if (!model || !res) continue;

        const mb = optGroup(h5, model, "AEM_BLOCKS");
        const rb = optGroup(h5, res, "ON_AEM_BLOCKS");
        if (!mb || !rb) throw new Error("C2-AEM-PAIR: AEM_BLOCKS or ON_AEM_BLOCKS is not a group");

        if (!isV4 && (hasMr || hasRc || rb.keys().includes("ACTIVE"))) {
          throw new Error(`C2-AEM-MINOR: minor-4 AEM groups require FORMAT_MINOR_VERSION >= 4 (got ${formatMinorVersion})`);
        }

        const mi = hasMi ? optGroup(h5, model, "AEM_INTERFACES") : null;
        const ri = hasRi ? optGroup(h5, res, "ON_AEM_INTERFACES") : null;
        const mr = hasMr ? optGroup(h5, model, "AEM_REBARS") : null;
        const rr = hasRr ? optGroup(h5, res, "ON_AEM_REBARS") : null;
        const rc = hasRc ? optGroup(h5, res, "ON_AEM_CONTACTS") : null;

        const ndm: 2 | 3 = spatialDim === 3 ? 3 : spatialDim === 2 ? 2 : (() => {
          const c0 = reqDataset(h5, mb, "CENTROID0");
          if (c0.shape?.[1] === 3) return 3 as const;
          if (c0.shape?.[1] === 2) return 2 as const;
          throw new Error(`C2-AEM-NDM: INFO@SPATIAL_DIM is ${spatialDim} and CENTROID0 width is ${c0.shape?.[1]}`);
        })();
        const ndof = ndm === 2 ? 3 : 6;

        let geometrySource: "contract1" | "synthesized" | null = null;
        const unitLength = optAttrStr(mb, "UNIT_LENGTH");
        const unitForce = optAttrStr(mb, "UNIT_FORCE");
        const unitTime = optAttrStr(mb, "UNIT_TIME");
        const unitSystem = optAttrStr(mb, "UNIT_SYSTEM");
        const sourceSetId = optAttrStr(mb, "SOURCE_SET_ID");
        if (isV4) {
          if (!unitLength || !unitForce || !unitTime) {
            throw new Error("C2-AEM-ATTR: minor-4 MODEL/AEM_BLOCKS requires non-empty UNIT_LENGTH, UNIT_FORCE, UNIT_TIME");
          }
          const gs = optAttrStr(mb, "GEOMETRY_SOURCE");
          if (gs !== "contract1" && gs !== "synthesized") {
            throw new Error(`C2-AEM-GEOM: minor-4 MODEL/AEM_BLOCKS@GEOMETRY_SOURCE must be "contract1" or "synthesized", got ${JSON.stringify(gs)}`);
          }
          geometrySource = gs;
        }

        const idsDs = reqDataset(h5, mb, "ID");
        const blockIdsCheck = readInts(idsDs, idWidth);
        const nb = blockIdsCheck.length;
        if (isV4 && nb > 0) {
          for (let i = 0; i < nb; i++) {
            const id = blockIdsCheck[i]!;
            if (id < 0 || (i > 0 && id <= blockIdsCheck[i - 1]!)) {
              throw new Error(`C2-AEM-ID: minor-4 MODEL/AEM_BLOCKS/ID must be >= 0 and strictly increasing`);
            }
          }
          // C2-AEM-NODETAG: block IDs must exist in MODEL/NODES/ID when non-empty.
          const emptyPart = optAttrInt(s.group, "EMPTY_PARTITION") ?? 0;
          const nodesGrp = optGroup(h5, model, "NODES");
          const nodeIdsDs = nodesGrp ? optDataset(h5, nodesGrp, "ID") : null;
          if (emptyPart === 0 && nodeIdsDs && (nodeIdsDs.shape?.[0] ?? 0) > 0) {
            const nodeIds = readInts(nodeIdsDs);
            const nodeSet = new Set<number>();
            for (let i = 0; i < nodeIds.length; i++) nodeSet.add(nodeIds[i]!);
            for (let i = 0; i < nb; i++) {
              if (!nodeSet.has(blockIdsCheck[i]!)) {
                throw new Error(`C2-AEM-NODETAG: block ID ${blockIdsCheck[i]} is not in MODEL/NODES/ID`);
              }
            }
          }
        }

        const dispDs = reqDataset(h5, rb, "DISPLACEMENT");
        const velDs = reqDataset(h5, rb, "VELOCITY");
        const stepDs = reqDataset(h5, rb, "STEP");
        const timeDs = reqDataset(h5, rb, "TIME");
        if (!dispDs.shape || dispDs.shape.length !== 3 || dispDs.shape[1] !== nb || dispDs.shape[2] !== ndof) {
          throw new Error(`DISPLACEMENT shape ${JSON.stringify(dispDs.shape)} != (T, ${nb}, ${ndof})`);
        }
        if (!velDs.shape || velDs.shape.length !== 3 || velDs.shape[1] !== nb || velDs.shape[2] !== ndof) {
          throw new Error(`VELOCITY shape ${JSON.stringify(velDs.shape)} != (T, ${nb}, ${ndof})`);
        }

        const lengths: number[] = [
          stepDs.shape?.[0] ?? 0,
          timeDs.shape?.[0] ?? 0,
          dispDs.shape[0]!,
          velDs.shape[0]!,
        ];

        const activeDs = optDataset(h5, rb, "ACTIVE");
        if (isV4) {
          if (rb.keys().includes("ENERGY") || rb.keys().includes("ENERGY_BALANCE")) {
            throw new Error("C2-AEM-ENERGY: minor-4 ON_AEM_BLOCKS must not carry ENERGY or ENERGY_BALANCE; use ON_DOMAIN/energyBalance");
          }
          if (!activeDs || activeDs.shape?.length !== 2 || activeDs.shape[1] !== nb) {
            throw new Error(`C2-AEM-ACTIVE: minor-4 ON_AEM_BLOCKS/ACTIVE missing or width != ${nb}`);
          }
          lengths.push(activeDs.shape[0]!);
        } else {
          const energyDs = optDataset(h5, rb, "ENERGY");
          if (energyDs?.shape?.[0] !== undefined) lengths.push(energyDs.shape[0]);
          const ebDs = optDataset(h5, rb, "ENERGY_BALANCE");
          if (ebDs?.shape?.[0] !== undefined) lengths.push(ebDs.shape[0]);
        }
        const contactsCountDs = optDataset(h5, rb, "ACTIVE_CONTACTS");
        if (contactsCountDs?.shape?.[0] !== undefined) lengths.push(contactsCountDs.shape[0]);

        let ni = 0;
        let hasCrackWidth = false;
        let hasForce = false;
        let hasStateCode = false;
        if (mi && ri) {
          const iIds = readInts(reqDataset(h5, mi, "ID"), idWidth);
          ni = iIds.length;
          readInts(reqDataset(h5, mi, "BLOCK_PAIRS"), idWidth);
          const dmgDs = reqDataset(h5, ri, "DAMAGE");
          const sepDs = reqDataset(h5, ri, "SEPARATED");
          if (dmgDs.shape?.[1] !== ni || sepDs.shape?.[1] !== ni) {
            throw new Error(`DAMAGE/SEPARATED width must match ni=${ni}`);
          }
          if (dmgDs.shape?.[0] !== undefined) lengths.push(dmgDs.shape[0]);
          if (sepDs.shape?.[0] !== undefined) lengths.push(sepDs.shape[0]);

          const cwDs = optDataset(h5, ri, "CRACK_WIDTH");
          const frcDs = optDataset(h5, ri, "FORCE");
          const scDs = optDataset(h5, ri, "STATE_CODE");
          if (isV4) {
            const nFcomp = ndm === 2 ? 3 : 6;
            if (!cwDs || cwDs.shape?.[1] !== ni) throw new Error(`C2-AEM-SHAPE: minor-4 CRACK_WIDTH missing or width != ${ni}`);
            if (!frcDs || frcDs.shape?.[1] !== ni || frcDs.shape?.[2] !== nFcomp) {
              throw new Error(`C2-AEM-SHAPE: minor-4 FORCE missing or trailing shape != (${ni}, ${nFcomp})`);
            }
            if (!scDs || scDs.shape?.[1] !== ni) throw new Error(`C2-AEM-SHAPE: minor-4 STATE_CODE missing or width != ${ni}`);
          }
          if (cwDs?.shape?.[0] !== undefined) { hasCrackWidth = true; lengths.push(cwDs.shape[0]); }
          if (frcDs?.shape?.[0] !== undefined) { hasForce = true; lengths.push(frcDs.shape[0]); }
          if (scDs?.shape?.[0] !== undefined) { hasStateCode = true; lengths.push(scDs.shape[0]); }
        }

        let nr = 0;
        if (mr && rr) {
          const rIds = readInts(reqDataset(h5, mr, "ID"), 4);
          nr = rIds.length;
          const rIdx = readInts(reqDataset(h5, mr, "IFACE_INDEX"), 4);
          if (rIdx.length !== nr) throw new Error(`C2-AEM-REBAR: IFACE_INDEX length != ${nr}`);
          const epsDs = reqDataset(h5, rr, "STRAIN");
          const sigDs = reqDataset(h5, rr, "STRESS");
          const rscDs = reqDataset(h5, rr, "STATE_CODE");
          if (epsDs.shape?.[1] !== nr || sigDs.shape?.[1] !== nr || rscDs.shape?.[1] !== nr) {
            throw new Error(`C2-AEM-REBAR: ON_AEM_REBARS width != ${nr}`);
          }
          lengths.push(epsDs.shape[0]!, sigDs.shape[0]!, rscDs.shape[0]!);
        }

        if (rc) {
          const cStep = reqDataset(h5, rc, "STEP");
          const cTime = reqDataset(h5, rc, "TIME");
          const cOff = reqDataset(h5, rc, "OFFSETS");
          const cPts = reqDataset(h5, rc, "POINTS");
          const cFrc = reqDataset(h5, rc, "FORCE");
          const cPid = reqDataset(h5, rc, "PAIR_IDS");
          const maxRows = Math.min(cStep.shape?.[0] ?? 0, cTime.shape?.[0] ?? 0, Math.max(0, (cOff.shape?.[0] ?? 0) - 1));
          const cap = Math.min(cPts.shape?.[0] ?? 0, cFrc.shape?.[0] ?? 0, cPid.shape?.[0] ?? 0);
          const offs = maxRows > 0 ? sliceIntRange(cOff, 0, maxRows + 1) : new Float64Array(1);
          let committedC = maxRows;
          while (committedC > 0 && offs[committedC]! > cap) committedC--;
          lengths.push(committedC);
        }

        // Canonical minor-4 domain energy balance (optional on static stages).
        const onDomain = optGroup(h5, res, "ON_DOMAIN");
        const domEnergy = onDomain ? optGroup(h5, onDomain, "energyBalance") : null;
        let domainEnergyComponents: string[] = [];
        if (domEnergy) {
          const compStr = optAttrStr(domEnergy, "COMPONENTS");
          domainEnergyComponents = compStr ? compStr.split(",").map((c) => c.trim()).filter(Boolean) : [];
          const edata = optDataset(h5, domEnergy, "DATA");
          if (edata?.shape?.[0] !== undefined) lengths.push(edata.shape[0]);
        }

        const nOutputs = lengths.length > 0 ? Math.min(...lengths) : 0;
        const maxLen = lengths.length > 0 ? Math.max(...lengths) : 0;
        const torn = maxLen > nOutputs ? `truncated to ${nOutputs} committed output(s) (longest dataset held ${maxLen})` : null;

        const allSteps = readInts(stepDs);
        const allTimes = readFloats(timeDs);
        const steps = Array.from(allSteps.subarray(0, nOutputs));
        const time = Array.from(allTimes.subarray(0, nOutputs));

        const meta: AemStageMeta = {
          stageId: s.id,
          group: s.group.path,
          formatMinorVersion,
          ndm,
          numBlocks: nb,
          numInterfaces: ni,
          hasInterfaces: mi !== null && ri !== null,
          hasActiveMask: activeDs !== null,
          hasCrackWidth,
          hasForce,
          hasStateCode,
          numRebars: nr,
          hasContacts: rc !== null,
          hasDomainEnergy: domEnergy !== null,
          geometrySource,
          unitLength,
          unitForce,
          unitTime,
          unitSystem,
          sourceSetId,
          nOutputs,
          steps,
          time,
          torn,
        };
        this.stages.push(meta);
        this.byId.set(s.id, {
          meta,
          stageGroup: s.group,
          modelBlocks: mb,
          modelIfaces: mi,
          modelRebars: mr,
          resBlocks: rb,
          resIfaces: ri,
          resRebars: rr,
          resContacts: rc,
          domainEnergy: domEnergy,
          domainEnergyComponents,
          modelCache: null,
        });
      } catch (err) {
        this.refused.push({
          stageId: s.id,
          group: s.group.path,
          reason: err instanceof Error ? err.message : String(err),
        });
      }
    }
  }

  private stage(stageId: string): InternalAemStage {
    const st = this.byId.get(stageId);
    if (!st) throw new Error(`AEM stage ${JSON.stringify(stageId)} not found (available: ${this.stages.map((s) => s.stageId).join(", ") || "none"})`);
    return st;
  }

  /** Read (and cache) the static block, interface, and rebar geometry of `stageId`. */
  readModel(stageId: string): LadrunoAemModel {
    const st = this.stage(stageId);
    if (st.modelCache) return st.modelCache;
    const { h5 } = this;
    const { ndm, numBlocks: nb, formatMinorVersion, geometrySource } = st.meta;
    const idWidth: 4 | 8 = formatMinorVersion >= LADRUNO_AEM_MINOR_V4 ? 4 : 8;
    const mb = st.modelBlocks;

    const blockIds = readInts(reqDataset(h5, mb, "ID"), idWidth);
    const centroid0 = readFloats(reqDataset(h5, mb, "CENTROID0"));
    const mass = readFloats(reqDataset(h5, mb, "MASS"));
    const inertia = readFloats(reqDataset(h5, mb, "INERTIA"));
    const vertexOffsets = readInts(reqDataset(h5, mb, "VERTEX_OFFSETS"));
    const localVertices = readFloats(reqDataset(h5, mb, "LOCAL_VERTICES"));
    const thickness = ndm === 2 ? readFloats(reqDataset(h5, mb, "THICKNESS")) : null;

    if (blockIds.length !== nb || centroid0.length !== nb * ndm || mass.length !== nb) {
      throw new Error(`${mb.path}: block array length mismatch for nb=${nb}, ndm=${ndm}`);
    }
    if (thickness !== null && thickness.length !== nb) {
      throw new Error(`${mb.path}/THICKNESS: expected ${nb} values, got ${thickness.length} (C2-AEM-THICKNESS)`);
    }
    const seenBlockIds = new Set<number>();
    for (let i = 0; i < nb; i++) {
      const id = blockIds[i]!;
      if (seenBlockIds.has(id)) throw new Error(`${mb.path}/ID: duplicate block id ${id} (C2-AEM-UNIQUE-IDS)`);
      seenBlockIds.add(id);
    }
    const expectedInertia = ndm === 2 ? nb : nb * 3;
    if (inertia.length !== expectedInertia) {
      throw new Error(`${mb.path}/INERTIA: expected ${expectedInertia} values, got ${inertia.length}`);
    }

    let interfaces: LadrunoAemModel["interfaces"] = null;
    if (st.modelIfaces) {
      const mi = st.modelIfaces;
      const ids = readInts(reqDataset(h5, mi, "ID"), idWidth);
      const ni = ids.length;
      const seenIfaceIds = new Set<number>();
      for (let i = 0; i < ni; i++) {
        const id = ids[i]!;
        if (seenIfaceIds.has(id)) throw new Error(`${mi.path}/ID: duplicate interface id ${id} (C2-AEM-UNIQUE-IDS)`);
        seenIfaceIds.add(id);
      }
      const blockPairs = readInts(reqDataset(h5, mi, "BLOCK_PAIRS"), idWidth);
      if (blockPairs.length !== ni * 2) {
        throw new Error(`${mi.path}/BLOCK_PAIRS: expected ${ni * 2} values, got ${blockPairs.length}`);
      }
      for (let i = 0; i < blockPairs.length; i++) {
        const idx = blockPairs[i]!;
        if (!Number.isInteger(idx) || idx < 0 || idx >= nb) {
          throw new Error(`${mi.path}/BLOCK_PAIRS[${i}]: out-of-range block position ${idx} for nb=${nb} (C2-AEM-BLOCK-PAIRS)`);
        }
      }
      const numSprings = readInts(reqDataset(h5, mi, "NUM_SPRINGS"));
      const fsDs = ndm === 2 ? optDataset(h5, mi, "FACE_SEGMENTS") : null;
      const fqDs = ndm === 3 ? optDataset(h5, mi, "FACE_QUADS") : null;
      interfaces = {
        ids,
        blockPairs,
        faceSegments: fsDs ? readFloats(fsDs) : null,
        faceQuads: fqDs ? readFloats(fqDs) : null,
        numSprings,
      };
    }

    let rebars: LadrunoAemModel["rebars"] = null;
    if (st.modelRebars) {
      const mr = st.modelRebars;
      const ids = readInts(reqDataset(h5, mr, "ID"), 4);
      const ifaceIndex = readInts(reqDataset(h5, mr, "IFACE_INDEX"), 4);
      const anchor0 = readFloats(reqDataset(h5, mr, "ANCHOR0"));
      const axis0 = readFloats(reqDataset(h5, mr, "AXIS0"));
      const area = readFloats(reqDataset(h5, mr, "AREA"));
      rebars = { ids, ifaceIndex, anchor0, axis0, area };
    }

    const out: LadrunoAemModel = {
      ndm,
      formatMinorVersion,
      geometrySource,
      blockIds,
      centroid0,
      mass,
      inertia,
      vertexOffsets,
      localVertices,
      thickness,
      interfaces,
      rebars,
    };
    st.modelCache = out;
    return out;
  }

  /** Read one output frame lazily by hyperslab (`output` in `0 .. nOutputs - 1`). */
  readOutput(stageId: string, output: number): LadrunoAemOutput {
    const st = this.stage(stageId);
    const { ndm, numBlocks: nb, numInterfaces: ni, numRebars: nr, nOutputs } = st.meta;
    if (!Number.isInteger(output) || output < 0 || output >= nOutputs) {
      throw new RangeError(`AEM readOutput(${stageId}, ${output}): outside 0..${nOutputs - 1}`);
    }
    const ndof = ndm === 2 ? 3 : 6;
    const rb = st.resBlocks;
    const disp = sliceFloatRow(reqDataset(this.h5, rb, "DISPLACEMENT"), output, nb * ndof);
    const vel = sliceFloatRow(reqDataset(this.h5, rb, "VELOCITY"), output, nb * ndof);
    const actDs = optDataset(this.h5, rb, "ACTIVE");
    const active = actDs ? sliceUint8Row(actDs, output, nb, true) : null;
    const energyDs = optDataset(this.h5, rb, "ENERGY");
    const energy = energyDs ? sliceFloatRow(energyDs, output, 4) : new Float64Array(4);
    const contactsCountDs = optDataset(this.h5, rb, "ACTIVE_CONTACTS");
    const activeContacts = contactsCountDs ? sliceIntScalar(contactsCountDs, output) : 0;

    let domainEnergy: LadrunoAemOutput["domainEnergy"] = null;
    if (st.domainEnergy && st.domainEnergyComponents.length > 0) {
      const edata = optDataset(this.h5, st.domainEnergy, "DATA");
      if (edata) {
        domainEnergy = {
          components: [...st.domainEnergyComponents],
          values: sliceFloatRow(edata, output, st.domainEnergyComponents.length),
        };
      }
    }

    let interfaces: LadrunoAemOutput["interfaces"] = null;
    if (st.resIfaces && ni > 0) {
      const dmg = sliceFloatRow(reqDataset(this.h5, st.resIfaces, "DAMAGE"), output, ni);
      const sep = sliceUint8Row(reqDataset(this.h5, st.resIfaces, "SEPARATED"), output, ni, true);
      const cwDs = optDataset(this.h5, st.resIfaces, "CRACK_WIDTH");
      const frcDs = optDataset(this.h5, st.resIfaces, "FORCE");
      const scDs = optDataset(this.h5, st.resIfaces, "STATE_CODE");
      const nFcomp = ndm === 2 ? 3 : 6;
      interfaces = {
        damage: dmg,
        separated: sep,
        crackWidth: cwDs ? sliceFloatRow(cwDs, output, ni) : null,
        force: frcDs ? sliceFloatRow(frcDs, output, ni * nFcomp) : null,
        stateCode: scDs ? sliceUint8Row(scDs, output, ni, false) : null,
      };
    }

    let rebars: LadrunoAemOutput["rebars"] = null;
    if (st.resRebars && nr > 0) {
      rebars = {
        strain: sliceFloatRow(reqDataset(this.h5, st.resRebars, "STRAIN"), output, nr),
        stress: sliceFloatRow(reqDataset(this.h5, st.resRebars, "STRESS"), output, nr),
        stateCode: sliceUint8Row(reqDataset(this.h5, st.resRebars, "STATE_CODE"), output, nr, false),
      };
    }

    let contacts: LadrunoAemOutput["contacts"] = null;
    if (st.resContacts) {
      const cOff = reqDataset(this.h5, st.resContacts, "OFFSETS");
      const pair = sliceIntRange(cOff, output, output + 2);
      const c0 = Math.trunc(pair[0] ?? 0);
      const c1 = Math.trunc(pair[1] ?? c0);
      contacts = {
        points: sliceFloatRange(reqDataset(this.h5, st.resContacts, "POINTS"), c0, c1),
        force: sliceFloatRange(reqDataset(this.h5, st.resContacts, "FORCE"), c0, c1),
        pairIds: sliceIntRange(reqDataset(this.h5, st.resContacts, "PAIR_IDS"), c0, c1),
      };
    }

    return {
      output,
      step: st.meta.steps[output]!,
      time: st.meta.time[output]!,
      displacement: disp,
      velocity: vel,
      active,
      energy,
      domainEnergy,
      activeContacts,
      interfaces,
      rebars,
      contacts,
    };
  }
}
