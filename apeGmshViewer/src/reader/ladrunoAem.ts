// Read Contract 2 `.ladruno` (FORMAT_VERSION = 1, FORMAT_MINOR_VERSION >= 3)
// AEM rigid-block and dual-interface datasets lazily via h5wasm (ADR 0142 D3).
//
// Layout (Ladruno `LadrunoAEMIO` / `tests/aem_contracts.py` Contract 2):
//   MODEL_STAGE[<k>]/MODEL/AEM_BLOCKS/
//     ID              (nb,)         <i8
//     CENTROID0       (nb, ndm)     <f8
//     MASS            (nb,)         <f8
//     INERTIA         (nb,) in 2D / (nb, 3) in 3D <f8
//     VERTEX_OFFSETS  (nb + 1,)     <i8
//     LOCAL_VERTICES  (nVerts, ndm) <f8
//     THICKNESS       (nb,)         <f8   (2D only; absent when ndm === 3)
//   MODEL_STAGE[<k>]/MODEL/AEM_INTERFACES/ (optional)
//     ID              (ni,)         <i8
//     BLOCK_PAIRS     (ni, 2)       <i8   (0-based block index positions into AEM_BLOCKS)
//     FACE_SEGMENTS   (ni, 4)       <f8   (2D: [x0, y0, x1, y1]; absent in 3D)
//     FACE_QUADS      (ni, 12)      <f8   (3D optional: 4 CCW world corners [p0..p3])
//     NUM_SPRINGS     (ni,)         <i4
//   MODEL_STAGE[<k>]/RESULTS/ON_AEM_BLOCKS/
//     STEP            (T,)          <i4 | <i8
//     TIME            (T,)          <f8
//     DISPLACEMENT    (T, nb, ndof) <f8   (2D: ux,uy,rz; 3D: ux,uy,uz,rx,ry,rz)
//     VELOCITY        (T, nb, ndof) <f8   (2D: vx,vy,wz; 3D: vx,vy,vz,wx,wy,wz)
//     ENERGY          (T, 4)        <f8   (kinetic, internal, gravityWork, contactWork)
//     ACTIVE_CONTACTS (T,)          <i4
//   MODEL_STAGE[<k>]/RESULTS/ON_AEM_INTERFACES/ (optional)
//     STEP            (T,)          <i4 | <i8
//     TIME            (T,)          <f8
//     DAMAGE          (T, ni)       <f8
//     SEPARATED       (T, ni)       <u1
//
// Browser-safe: no Node imports, no value imports from src/state/.

import { H5T_FLOAT, H5T_INTEGER, isDataset, isGroup, toFloat64 } from "./h5util.ts";
import type { LDataset, LGroup } from "./ladrunoTypes.ts";

/** Minimum `INFO@FORMAT_MINOR_VERSION` carrying Contract 2 AEM groups (ADR 0142 D3). */
export const LADRUNO_AEM_MINOR = 3;

const MAX_SAFE = Number.MAX_SAFE_INTEGER;

export interface AemCtors {
  Group: new (...a: never[]) => unknown;
  Dataset: new (...a: never[]) => unknown;
}

/** Plain metadata indexed per AEM stage at open (never holds step arrays). */
export interface AemStageMeta {
  stageId: string;
  group: string;
  ndm: 2 | 3;
  numBlocks: number;
  numInterfaces: number;
  hasInterfaces: boolean;
  nOutputs: number;
  steps: number[];
  time: number[];
  torn: string | null;
}

/** Static Contract 2 AEM block and interface geometry read from `MODEL/AEM_*`. */
export interface LadrunoAemModel {
  ndm: 2 | 3;
  /** (nb,) block IDs */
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
}

/** One lazily read output frame from `RESULTS/ON_AEM_*`. */
export interface LadrunoAemOutput {
  output: number;
  step: number;
  time: number;
  /** (nb * ndof,) per-block displacement */
  displacement: Float64Array;
  /** (nb * ndof,) per-block velocity */
  velocity: Float64Array;
  /** (4,) `[kinetic, internal, gravityWork, contactWork]` */
  energy: Float64Array;
  /** active contact count at this output */
  activeContacts: number;
  interfaces: {
    /** (ni,) interface damage in `[0, 1]` */
    damage: Float64Array;
    /** (ni,) `0` = intact/cracked, `1` = separated */
    separated: Uint8Array;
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

function readInts(ds: LDataset): Float64Array {
  if (ds.metadata.type !== H5T_INTEGER) throw new Error(`${ds.path}: expected integer dataset`);
  const v = ds.value;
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

function sliceUint8Row(ds: LDataset, row: number, expectedCols: number): Uint8Array {
  const raw = ds.slice([[row, row + 1], []]);
  let out: Uint8Array;
  if (raw instanceof Uint8Array) out = raw;
  else if (raw instanceof Int8Array || raw instanceof Uint16Array || raw instanceof Int32Array || raw instanceof Uint32Array) {
    out = Uint8Array.from(raw, (x) => (x ? 1 : 0));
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

/** Whether `stageGroup` carries any Contract 2 AEM model or result group (`MODEL/AEM_BLOCKS` or `RESULTS/ON_AEM_BLOCKS`). */
export function aemEvidence(stageGroup: LGroup, h5: AemCtors): boolean {
  try {
    const model = optGroup(h5, stageGroup, "MODEL");
    if (model && (model.keys().includes("AEM_BLOCKS") || model.keys().includes("AEM_INTERFACES"))) return true;
    const res = optGroup(h5, stageGroup, "RESULTS");
    if (res && (res.keys().includes("ON_AEM_BLOCKS") || res.keys().includes("ON_AEM_INTERFACES"))) return true;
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
  resBlocks: LGroup;
  resIfaces: LGroup | null;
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
  private readonly byId = new Map<string, InternalAemStage>();

  constructor(h5: AemCtors, stageGroups: readonly { id: string; group: LGroup }[], spatialDim: number | null) {
    this.h5 = h5;
    for (const s of stageGroups) {
      const model = optGroup(h5, s.group, "MODEL");
      const res = optGroup(h5, s.group, "RESULTS");
      const hasMb = model !== null && model.keys().includes("AEM_BLOCKS");
      const hasRb = res !== null && res.keys().includes("ON_AEM_BLOCKS");
      const hasMi = model !== null && model.keys().includes("AEM_INTERFACES");
      const hasRi = res !== null && res.keys().includes("ON_AEM_INTERFACES");
      if (!hasMb && !hasRb && !hasMi && !hasRi) continue;

      try {
        // C2-AEM-PAIR: MODEL/AEM_BLOCKS and RESULTS/ON_AEM_BLOCKS must appear together.
        if (hasMb !== hasRb) {
          throw new Error(`C2-AEM-PAIR: MODEL/AEM_BLOCKS (${hasMb}) and RESULTS/ON_AEM_BLOCKS (${hasRb}) must appear together`);
        }
        if (hasMi !== hasRi) {
          throw new Error(`C2-AEM-PAIR: MODEL/AEM_INTERFACES (${hasMi}) and RESULTS/ON_AEM_INTERFACES (${hasRi}) must appear together`);
        }
        if (!hasMb) {
          throw new Error("C2-AEM-PAIR: AEM_INTERFACES / ON_AEM_INTERFACES present without matching MODEL/AEM_BLOCKS and RESULTS/ON_AEM_BLOCKS");
        }
        if (!model || !res) continue;

        const mb = optGroup(h5, model, "AEM_BLOCKS");
        const rb = optGroup(h5, res, "ON_AEM_BLOCKS");
        if (!mb || !rb) throw new Error("C2-AEM-PAIR: AEM_BLOCKS or ON_AEM_BLOCKS is not a group");

        const mi = hasMi ? optGroup(h5, model, "AEM_INTERFACES") : null;
        const ri = hasRi ? optGroup(h5, res, "ON_AEM_INTERFACES") : null;

        const ndm: 2 | 3 = spatialDim === 3 ? 3 : spatialDim === 2 ? 2 : (() => {
          const c0 = reqDataset(h5, mb, "CENTROID0");
          if (c0.shape?.[1] === 3) return 3 as const;
          if (c0.shape?.[1] === 2) return 2 as const;
          throw new Error(`C2-AEM-NDM: INFO@SPATIAL_DIM is ${spatialDim} and CENTROID0 width is ${c0.shape?.[1]}`);
        })();
        const ndof = ndm === 2 ? 3 : 6;

        const idsDs = reqDataset(h5, mb, "ID");
        const nb = idsDs.shape?.[0] ?? 0;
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
        const energyDs = optDataset(h5, rb, "ENERGY");
        if (energyDs?.shape?.[0] !== undefined) lengths.push(energyDs.shape[0]);
        const contactsDs = optDataset(h5, rb, "ACTIVE_CONTACTS");
        if (contactsDs?.shape?.[0] !== undefined) lengths.push(contactsDs.shape[0]);

        let ni = 0;
        if (mi && ri) {
          const iIdsDs = reqDataset(h5, mi, "ID");
          ni = iIdsDs.shape?.[0] ?? 0;
          const dmgDs = reqDataset(h5, ri, "DAMAGE");
          const sepDs = reqDataset(h5, ri, "SEPARATED");
          if (dmgDs.shape?.[1] !== ni || sepDs.shape?.[1] !== ni) {
            throw new Error(`DAMAGE/SEPARATED width must match ni=${ni}`);
          }
          if (dmgDs.shape?.[0] !== undefined) lengths.push(dmgDs.shape[0]);
          if (sepDs.shape?.[0] !== undefined) lengths.push(sepDs.shape[0]);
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
          ndm,
          numBlocks: nb,
          numInterfaces: ni,
          hasInterfaces: mi !== null && ri !== null,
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
          resBlocks: rb,
          resIfaces: ri,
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

  /** Read (and cache) the static block and interface geometry of `stageId`. */
  readModel(stageId: string): LadrunoAemModel {
    const st = this.stage(stageId);
    if (st.modelCache) return st.modelCache;
    const { h5 } = this;
    const { ndm, numBlocks: nb } = st.meta;
    const mb = st.modelBlocks;

    const blockIds = readInts(reqDataset(h5, mb, "ID"));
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
      const ids = readInts(reqDataset(h5, mi, "ID"));
      const ni = ids.length;
      const seenIfaceIds = new Set<number>();
      for (let i = 0; i < ni; i++) {
        const id = ids[i]!;
        if (seenIfaceIds.has(id)) throw new Error(`${mi.path}/ID: duplicate interface id ${id} (C2-AEM-UNIQUE-IDS)`);
        seenIfaceIds.add(id);
      }
      const blockPairs = readInts(reqDataset(h5, mi, "BLOCK_PAIRS"));
      if (blockPairs.length !== ni * 2) {
        throw new Error(`${mi.path}/BLOCK_PAIRS: expected ${ni * 2} values, got ${blockPairs.length}`);
      }
      // C2-AEM-BLOCK-PAIRS: 0-based block index positions into MODEL/AEM_BLOCKS.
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

    const out: LadrunoAemModel = {
      ndm,
      blockIds,
      centroid0,
      mass,
      inertia,
      vertexOffsets,
      localVertices,
      thickness,
      interfaces,
    };
    st.modelCache = out;
    return out;
  }

  /** Read one output frame lazily by hyperslab (`output` in `0 .. nOutputs - 1`). */
  readOutput(stageId: string, output: number): LadrunoAemOutput {
    const st = this.stage(stageId);
    const { ndm, numBlocks: nb, numInterfaces: ni, nOutputs } = st.meta;
    if (!Number.isInteger(output) || output < 0 || output >= nOutputs) {
      throw new RangeError(`AEM readOutput(${stageId}, ${output}): outside 0..${nOutputs - 1}`);
    }
    const ndof = ndm === 2 ? 3 : 6;
    const rb = st.resBlocks;
    const disp = sliceFloatRow(reqDataset(this.h5, rb, "DISPLACEMENT"), output, nb * ndof);
    const vel = sliceFloatRow(reqDataset(this.h5, rb, "VELOCITY"), output, nb * ndof);
    const energyDs = optDataset(this.h5, rb, "ENERGY");
    const energy = energyDs ? sliceFloatRow(energyDs, output, 4) : new Float64Array(4);
    const contactsDs = optDataset(this.h5, rb, "ACTIVE_CONTACTS");
    const activeContacts = contactsDs ? sliceIntScalar(contactsDs, output) : 0;

    let interfaces: LadrunoAemOutput["interfaces"] = null;
    if (st.resIfaces && ni > 0) {
      const dmg = sliceFloatRow(reqDataset(this.h5, st.resIfaces, "DAMAGE"), output, ni);
      const sep = sliceUint8Row(reqDataset(this.h5, st.resIfaces, "SEPARATED"), output, ni);
      interfaces = { damage: dmg, separated: sep };
    }

    return {
      output,
      step: st.meta.steps[output]!,
      time: st.meta.time[output]!,
      displacement: disp,
      velocity: vel,
      energy,
      activeContacts,
      interfaces,
    };
  }
}
