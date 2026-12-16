// reader/ladrunoParticles.ts (through reader/ladruno.ts) against the fork's MPM fixtures
// (ADR 0134 D3; chain M, M2-S3 #2982).
//
// The oracle is the fixture as h5py reads it (tests/fixtures/mpm/, byte-identical to the
// fork at the commit its README records), and the fork's contract
// `Ladruno_implementation/232a_mpm_contracts.md` §2 and §4: one transient particle stage,
// outputs at steps 0, 10 and 20, 12 particles in two bodies (soil 0..7, block 8..11),
// particle 11 removed after output 1, and `STATE_eqPlasticStrain` NaN on the block.
//
// The torn-tail and chunk cases are files this test writes with h5wasm into a temp
// folder: a fixture copy whose datasets are resized as a killed writer leaves them
// (§2.5 crash rule), and a rewrite of the particle stage with contiguous datasets,
// 5-row chunks and variable-length string attributes (§0 "Storage", "Attribute
// encodings"): the reads must not depend on the chunk shape or the string encoding.

import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { copyFileSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, test } from "node:test";
import { fileURLToPath } from "node:url";
import * as h5wasm from "h5wasm/node";
import { H5BusyError, H5ReadError, lookup3, openH5ByRule, readRows, repairCopy, superblockFlags, superblockIo, type H5ReadModule, type H5RowsDataset, type H5RuleOpenable } from "../../src/reader/h5open.ts";
import { LadrunoError, LadrunoMissingError, openLadruno, type LadrunoFile } from "../../src/reader/ladruno.ts";
import { C2_BASES, committedOutputs, findRow, RESERVED, type LadrunoParticles, type ParticleStage, type PCtors, type PGroup } from "../../src/reader/ladrunoParticles.ts";
import type { ResultsH5 } from "../../src/reader/results.ts";
import { metaOf } from "../../src/main/results.ts";
import { pairingNotice, pairResults, particlesOnly, PARTICLES_UNREAD } from "../../src/state/results.ts";

await h5wasm.ready;
const H5 = h5wasm as unknown as ResultsH5;
const repo = (rel: string) => fileURLToPath(new URL(`../../../${rel}`, import.meta.url));
const ALL = repo("tests/fixtures/mpm/particles_v1m2.ladruno");
const MIXED = repo("tests/fixtures/mpm/particles_mixed_v1m2.ladruno");
const tmp = mkdtempSync(join(tmpdir(), "ladruno-particles-"));
// The repair tests count repair folders under tmpdir(): this file's own root, so another test file's repair is not counted.
for (const name of ["TEMP", "TMP", "TMPDIR"]) process.env[name] = tmp;
after(() => rmSync(tmp, { recursive: true, force: true }));

function withFile<T>(path: string, body: (f: LadrunoFile, p: LadrunoParticles) => T, opts: { part?: boolean } = {}): T {
  const f = openLadruno(H5, path, opts);
  try {
    assert.ok(f.particles, `${path}: particles are read at minor 2`);
    return body(f, f.particles);
  } finally {
    f.close();
  }
}

const IDS_FULL = Array.from({ length: 12 }, (_, i) => i);
const POSITION_2 = [
  [0.625, 0.625], [0.875, 0.625], [1.125, 0.625], [1.375, 0.625],
  [0.625, 0.875], [0.875, 0.875], [1.125, 0.875], [1.375, 0.875],
  [1.125, 1.12498038], [1.375, 1.12498038], [1.125, 1.37498038],
];

/** The fixture's particle stage as h5py reads it, whatever the file it sits in. */
function assertFixtureStage(s: ParticleStage, p: LadrunoParticles): void {
  assert.equal(s.kind, "transient");
  assert.equal(s.mode, "explicit");
  assert.equal(s.epoch, 0);
  assert.equal(s.patternTag, 1);
  assert.equal(s.sourceSetId, "3f6c1d2e-8a4b-4c5d-9e7f-0a1b2c3d4e5f");
  assert.equal(s.ndm, 2);
  assert.equal(s.thickness, 1);
  assert.deepEqual(s.units, { length: "m", force: "kN", time: "s", system: "kN_m_s" });
  assert.deepEqual(s.grid, { origin: [0, 0], cellSize: [0.5, 0.5], numCells: [4, 4], basis: "gimp" });
  assert.deepEqual(s.bodies, [{ id: 0, name: "soil" }, { id: 1, name: "block" }]);
  assert.deepEqual(Array.from(s.registry.ids), IDS_FULL);
  assert.deepEqual(Array.from(s.registry.bodyIds), [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1]);
  assert.deepEqual(Array.from(s.registry.materialTags), [2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1]);
  assert.deepEqual(Array.from(s.registry.mass), [...Array(8).fill(0.125), ...Array(4).fill(0.490625)]);
  assert.equal(s.nOutputs, 3);
  assert.deepEqual(Array.from(s.steps), [0, 10, 20]);
  assert.deepEqual(Array.from(s.time), [0, 0.001, 0.002]);
  assert.deepEqual(Array.from(s.offsets), [0, 12, 24, 35]);
  assert.deepEqual(s.fields.map((f) => f.name).sort(), ["DEFORMATION_GRADIENT", "POSITION", "STATE_eqPlasticStrain", "STRAIN", "STRESS", "VELOCITY", "VOLUME"]);
  assert.deepEqual(s.refusedFields, []);
  assert.equal(s.torn, null);
  const fg = s.fields.find((f) => f.name === "DEFORMATION_GRADIENT")!;
  assert.equal(fg.dimension, "", "an absent DIMENSION reads as \"\" (the fork does not write an empty string)");
  assert.deepEqual(fg.components, ["F11", "F12", "F21", "F22"]);
  const pos = s.fields.find((f) => f.name === "POSITION")!;
  assert.deepEqual({ displayName: pos.displayName, components: pos.components, dimension: pos.dimension, dataType: pos.dataType, dtype: pos.dtype }, { displayName: "Position", components: ["x", "y"], dimension: "L", dataType: 1, dtype: "f64" });

  // ids per output: particle 11 is gone after output 1
  assert.deepEqual(Array.from(p.outputIds(s.stageId, 0)), IDS_FULL);
  assert.deepEqual(Array.from(p.outputIds(s.stageId, 1)), IDS_FULL);
  assert.deepEqual(Array.from(p.outputIds(s.stageId, 2)), IDS_FULL.slice(0, 11));

  const out2 = p.readOutput(s.stageId, 2, "POSITION");
  assert.equal(out2.nComp, 2);
  assert.equal(out2.step, 20);
  assert.equal(out2.time, 0.002);
  assert.deepEqual(Array.from(out2.rows), IDS_FULL.slice(0, 11), "each id's registry row");
  assert.deepEqual(Array.from(out2.values), POSITION_2.flat());

  // STATE_eqPlasticStrain: 0, 1e-4, 2e-4 on the soil, NaN on the block (whose material does not answer)
  for (const [k, soil] of [[0, 0], [1, 0.0001], [2, 0.0002]] as const) {
    const o = p.readOutput(s.stageId, k, "STATE_eqPlasticStrain");
    assert.equal(o.nComp, 1);
    o.ids.forEach((id, i) => {
      const v = o.values[i]!;
      if (s.registry.bodyIds[o.rows[i]!] === 1) assert.ok(Number.isNaN(v), `output ${k} particle ${id} (block): NaN, read ${v}`);
      else assert.equal(v, soil, `output ${k} particle ${id} (soil)`);
    });
    assert.equal(o.ids.length, k === 2 ? 11 : 12);
  }
  const st = p.readOutput(s.stageId, 0, "STRESS");
  assert.deepEqual(Array.from(st.values.subarray(0, 3)), [-3.67875, -7.3575, 0]);
  assert.deepEqual(Array.from(st.values.subarray(33, 36)), [0, 0, 0]);
}

test("particles_v1m2 (all particles): the one particle stage reads as the fixture holds it", () => {
  withFile(ALL, (f, p) => {
    assert.deepEqual(p.refused, []);
    assert.equal(p.stages.length, 1);
    const s = p.stages[0]!;
    assert.equal(s.stageId, "stage_0", "the id reader/ladruno.ts gives MODEL_STAGE[1], the file's only stage");
    assert.equal(s.group, "/MODEL_STAGE[1]");
    assert.equal(f.stage(s.stageId).name, "MODEL_STAGE[1]");
    assertFixtureStage(s, p);
    assert.deepEqual(f.index.warnings, []);
  });
});

test("particles_mixed_v1m2: the FE stage reads as before, and the particle stage reads as the fixture holds it", () => {
  withFile(MIXED, (f, p) => {
    assert.equal(p.stages.length, 1, "the FE stage holds no particles");
    const s = p.stages[0]!;
    assert.equal(s.stageId, "stage_1");
    assert.equal(s.group, "/MODEL_STAGE[1]");
    assertFixtureStage(s, p);
    const fe = f.stage("stage_0");
    assert.ok(!fe.unread.some((u) => /PARTICLES/.test(u)), "the FE stage lists no particle bucket");
    assert.ok((fe.nodes?.components.length ?? 0) > 0, "the FE stage still reads its nodal results");
  });
});

test("a read outside the stage, the outputs or the fields says why", () => {
  withFile(ALL, (_f, p) => {
    assert.throws(() => p.outputIds("stage_0", 3), /output 3 is outside stage stage_0 \(3 outputs\)/);
    assert.throws(() => p.readOutput("stage_0", 0, "PRESSURE"), /records no particle field "PRESSURE"/);
    assert.throws(() => p.stage("stage_9"), /stage stage_9 holds no particles/);
  });
});

// -- a part file -----------------------------------------------------------------

test("a part file that holds particles is refused by name (C2-PART)", () => {
  const part = join(tmp, "run.part-0.ladruno");
  copyFileSync(ALL, part);
  const w = new h5wasm.File(part, "a");
  try {
    const info = w.get("INFO") as h5wasm.Group;
    for (const [k, v] of [["PARTITIONED", 1], ["NUM_PARTITIONS", 2]] as const) {
      info.delete_attribute(k);
      info.create_attribute(k, new Int32Array([v]), [1]);
    }
  } finally {
    w.close();
  }
  assert.throws(
    () => openLadruno(H5, part, { part: true }),
    (e: unknown) => e instanceof LadrunoError && e.kind === "unsupported" && /run\.part-0\.ladruno is one part of a partitioned run and \/MODEL_STAGE\[1\] holds particles.*C2-PART/.test(e.message),
  );
  assert.throws(() => openLadruno(H5, part), /is part 0 of the partitioned set/, "opened alone, the name refuses it first, as for any part");
});

// -- the crash rule (§2.5) -------------------------------------------------------

/** A copy of the all-particle fixture whose ON_PARTICLES datasets are resized to `rows` (a killed writer's file). */
function tornCopy(name: string, rows: Record<string, number>): string {
  const path = join(tmp, name);
  copyFileSync(ALL, path);
  const w = new h5wasm.File(path, "a");
  try {
    for (const [ds, n] of Object.entries(rows)) {
      const d = w.get(`MODEL_STAGE[1]/RESULTS/ON_PARTICLES/${ds}`) as h5wasm.Dataset;
      assert.ok(d, ds);
      const shape = d.shape!;
      d.resize([n, ...shape.slice(1)]);
    }
  } finally {
    w.close();
  }
  return path;
}

test("a torn tail: the output being written (ID and part of DATA appended, OFFSETS not yet) is not read; every committed one is", () => {
  // Output 2 in flight: its 11 ids written, POSITION's rows half written, STEP written, TIME and OFFSETS not yet.
  const path = tornCopy("torn_inflight.ladruno", { OFFSETS: 3, STEP: 3, TIME: 2, "POSITION/DATA": 30 });
  withFile(path, (f, p) => {
    const s = p.stage("stage_0");
    assert.equal(s.nOutputs, 2);
    assert.deepEqual(Array.from(s.offsets), [0, 12, 24]);
    assert.deepEqual(Array.from(s.steps), [0, 10]);
    assert.match(s.torn!, /STEP holds 3, TIME 2 and OFFSETS 3 entries, so 2 outputs are committed/);
    assert.match(s.torn!, /rows past 24 .*ID: 35.*are a partial output and are not read/);
    assert.deepEqual(Array.from(p.outputIds("stage_0", 1)), IDS_FULL);
    assert.deepEqual(Array.from(p.readOutput("stage_0", 1, "STATE_eqPlasticStrain").values.subarray(0, 8)), Array(8).fill(0.0001));
    assert.throws(() => p.readOutput("stage_0", 2, "POSITION"), /output 2 is outside stage stage_0 \(2 outputs; a torn tail/);
    assert.ok(f.index.warnings.some((w) => /ON_PARTICLES: 2 outputs read; a torn tail/.test(w)), "the index warns");
  });
});

test("a torn tail: ID longer than a field's DATA, with STEP, TIME and OFFSETS already written, drops that output by OFFSETS[k+1] against each length", () => {
  const path = tornCopy("torn_data.ladruno", { "STRESS/DATA": 30 });
  withFile(path, (_f, p) => {
    const s = p.stage("stage_0");
    assert.equal(s.nOutputs, 2, "OFFSETS[3] = 35 exceeds STRESS's 30 rows");
    assert.match(s.torn!, /STRESS\/DATA holds 30 rows, short of output 2's end 35, so 1 committed output is dropped/);
    assert.deepEqual(Array.from(p.readOutput("stage_0", 1, "POSITION").ids), IDS_FULL);
  });
  const shortId = tornCopy("torn_id.ladruno", { ID: 30 });
  withFile(shortId, (_f, p) => {
    assert.equal(p.stage("stage_0").nOutputs, 2, "OFFSETS[3] = 35 exceeds ID's 30 rows");
  });
});

test("a run killed before its first output commits reads as a stage with no outputs, not a refusal", () => {
  const path = tornCopy("torn_none.ladruno", { OFFSETS: 1, STEP: 0, TIME: 0 });
  withFile(path, (_f, p) => {
    const s = p.stage("stage_0");
    assert.equal(s.nOutputs, 0);
    assert.deepEqual(Array.from(s.offsets), [0]);
    assert.deepEqual(Array.from(s.registry.ids), IDS_FULL, "the registry still reads");
    assert.throws(() => p.outputIds("stage_0", 0), /outside stage stage_0 \(0 outputs/);
  });
});

test("a decreasing OFFSETS refuses the particle stage by name (C2-OFF), and the file still opens", () => {
  const path = join(tmp, "bad_offsets.ladruno");
  copyFileSync(ALL, path);
  const w = new h5wasm.File(path, "a");
  try {
    (w.get("MODEL_STAGE[1]/RESULTS/ON_PARTICLES/OFFSETS") as h5wasm.Dataset).write_slice([[1, 2]], new BigInt64Array([30n]));
  } finally {
    w.close();
  }
  const f = openLadruno(H5, path);
  try {
    assert.equal(f.particles!.stages.length, 0);
    assert.equal(f.particles!.refused.length, 1);
    assert.match(f.particles!.refused[0]!.reason, /OFFSETS decreases at 2 \(C2-OFF\)/);
    assert.ok(f.index.warnings.some((x) => /MODEL_STAGE\[1\]: its particles are refused and not read: .*C2-OFF/.test(x)));
    assert.throws(() => f.particles!.stage("stage_0"), /stage stage_0's particles are refused/);
  } finally {
    f.close();
  }
});

// -- chunk shape and string encoding (§0) ------------------------------------------

/** h5wasm's `.value` of an attribute as one JS value (a 1-element array unwrapped, NULs trimmed). */
function attrValue(a: h5wasm.Attribute): unknown {
  const v = a.value as unknown;
  const one = Array.isArray(v) || (ArrayBuffer.isView(v) && !(v instanceof DataView)) ? ((v as ArrayLike<unknown>).length === 1 ? (v as ArrayLike<unknown>)[0] : v) : v;
  return typeof one === "string" ? one.replace(/\0+$/, "") : one;
}

/** Copy a group's attributes, strings as scalar variable-length (h5py's encoding), numbers as they are. */
function copyAttrs(from: h5wasm.Group | h5wasm.Dataset, to: h5wasm.Group | h5wasm.Dataset): void {
  for (const [k, a] of Object.entries(from.attrs)) {
    const v = attrValue(a);
    if (typeof v === "string") to.create_attribute(k, v);
    else to.create_attribute(k, a.value as never, a.shape, a.dtype as never);
  }
}

/**
 * The fixture's particle stage rewritten into a fresh file, with `chunks` rows per chunk
 * (null: contiguous). `skip` leaves out the links with these paths (relative to the stage),
 * and `dtype` writes a dataset (same relative path) with another dtype: the review's repros.
 */
function rewritten(name: string, chunks: number | null, opts: { skip?: string[]; dtype?: Record<string, string>; stages?: number; noLastOnParticles?: boolean; latest?: boolean } = {}): string {
  const path = join(tmp, name);
  const src = new h5wasm.File(ALL, "r");
  // `latest`: a version-3 superblock, the one whose consistency flags the reader rule reads.
  const out = opts.latest ? new h5wasm.File(path, "w", { libver: "latest" }) : new h5wasm.File(path, "w");
  try {
    const info = out.create_group("INFO");
    copyAttrs(src.get("INFO") as h5wasm.Group, info);
    // `stages` copies of the fixture's particle stage, MODEL_STAGE[0] .. [stages - 1].
    const n = opts.stages ?? 1;
    for (let k = 0; k < n; k++) writeStage(out.create_group(`MODEL_STAGE[${k}]`), k === n - 1);
  } finally {
    out.close();
    src.close();
  }
  return path;

  function writeStage(stage: h5wasm.Group, last: boolean): void {
    copyAttrs(src.get("MODEL_STAGE[1]") as h5wasm.Group, stage);
    const rel = (path: string) => path.replace(/^\/MODEL_STAGE\[1\]\//, "");
    const copyTree = (from: h5wasm.Group, to: h5wasm.Group) => {
      copyAttrs(from, to);
      for (const k of from.keys()) {
        const item = from.get(k);
        const at = rel(`${from.path}/${k}`);
        if (opts.skip?.includes(at)) continue;
        const retyped = opts.dtype?.[at];
        if (item instanceof h5wasm.Group) copyTree(item, to.create_group(k));
        else if (item instanceof h5wasm.Dataset) {
          const shape = item.shape!;
          const strings = item.metadata.type === 3;
          const value = item.value as unknown;
          const data = strings
            ? (value as string[]).map((x) => x.replace(/\0+$/, ""))
            : retyped === "<Q"
              ? BigUint64Array.from(value as BigInt64Array, (x) => BigInt.asUintN(64, x))
              : (value as never);
          const ds = to.create_dataset({
            name: k,
            data: data as never,
            shape,
            ...(strings ? {} : { dtype: (retyped ?? item.dtype) as never }),
            ...(chunks === null || strings || shape[0] === 0 ? {} : { chunks: [Math.min(chunks, shape[0]!), ...shape.slice(1)], maxshape: [null, ...shape.slice(1)] }),
          });
          copyAttrs(item, ds);
        }
      }
    };
    const model = stage.create_group("MODEL");
    copyTree(src.get("MODEL_STAGE[1]/MODEL/PARTICLES") as h5wasm.Group, model.create_group("PARTICLES"));
    const results = stage.create_group("RESULTS");
    // `noLastOnParticles`: the last stage was killed after MODEL/PARTICLES, before RESULTS/ON_PARTICLES.
    if (last && opts.noLastOnParticles) return;
    copyTree(src.get("MODEL_STAGE[1]/RESULTS/ON_PARTICLES") as h5wasm.Group, results.create_group("ON_PARTICLES"));
  }
}

for (const [label, chunks] of [["contiguous datasets", null], ["5-row chunks", 5]] as const) {
  test(`${label} and variable-length string attributes read the same particles (the reader does not depend on the chunk shape)`, () => {
    const path = rewritten(`rewritten_${chunks ?? "contiguous"}.ladruno`, chunks);
    const check = new h5wasm.File(path, "r");
    try {
      const pos = check.get("MODEL_STAGE[0]/RESULTS/ON_PARTICLES/POSITION/DATA") as h5wasm.Dataset;
      assert.deepEqual(pos.metadata.chunks, chunks === null ? null : [5, 2], "the file has the layout this case names");
      assert.equal((check.get("MODEL_STAGE[0]") as h5wasm.Group).attrs["KIND"]!.metadata.vlen, true, "strings are variable-length here");
    } finally {
      check.close();
    }
    withFile(path, (_f, p) => {
      assert.deepEqual(p.refused, []);
      const s = p.stage("stage_0");
      assert.equal(s.group, "/MODEL_STAGE[0]");
      assertFixtureStage(s, p);
    });
  });
}

// -- #2985 review: findings 2, 3 and 4 ---------------------------------------------

/** The review's refused stage: the file still opens, the refusal is said, and nothing claims the particles read. */
function assertRefusedStage(path: string, code: RegExp): void {
  const f = openLadruno(H5, path);
  try {
    assert.equal(f.particles!.stages.length, 0);
    assert.equal(f.particles!.refused.length, 1);
    assert.match(f.particles!.refused[0]!.reason, code);
    const unread = f.index.stages[0]!.unread;
    assert.ok(!unread.includes(PARTICLES_UNREAD), "a refused stage never lists its particles as read");
    assert.ok(unread.some((u) => /^ON_PARTICLES \(particles refused, not read: /.test(u)), unread.join("\n"));
    assert.ok(f.index.warnings.some((w) => /its particles are refused and not read/.test(w)), "the index warns");
    const meta = metaOf(f);
    assert.equal(particlesOnly(meta), false);
    assert.deepEqual(pairResults(null, meta), { state: "noModel" }, "the banner does not say the particles read");
    assert.doesNotMatch(pairingNotice(pairResults(null, meta), "x.ladruno")!, /particles only/);
  } finally {
    f.close();
  }
}

test("finding 2: an all-particle file whose POSITION is missing refuses its stage (C2-POS), and the banner does not claim the particles read", () => {
  assertRefusedStage(rewritten("no_position.ladruno", null, { skip: ["RESULTS/ON_PARTICLES/POSITION"] }), /has no POSITION field \(C2-POS\)/);
});

test("finding 3: a registry ID stored as uint64 is refused (C2-REG), never read as int64", () => {
  assertRefusedStage(rewritten("uint64_registry.ladruno", null, { dtype: { "MODEL/PARTICLES/ID": "<Q" } }), /MODEL\/PARTICLES\/ID is not int64 .*unsigned.*\(C2-REG\)/);
});

test("finding 3: ON_PARTICLES@PARTITION_REDUCTION other than NONE is refused (C2-RED)", () => {
  const path = join(tmp, "reduction.ladruno");
  copyFileSync(ALL, path);
  const w = new h5wasm.File(path, "a");
  try {
    const on = w.get("MODEL_STAGE[1]/RESULTS/ON_PARTICLES") as h5wasm.Group;
    on.delete_attribute("PARTITION_REDUCTION");
    on.create_attribute("PARTITION_REDUCTION", "SUM");
  } finally {
    w.close();
  }
  assertRefusedStage(path, /ON_PARTICLES@PARTITION_REDUCTION = "SUM"; expected "NONE".*\(C2-RED\)/);
});

test("finding 3: a STEP that does not strictly increase is refused (C2-AXES)", () => {
  const path = join(tmp, "step.ladruno");
  copyFileSync(ALL, path);
  const w = new h5wasm.File(path, "a");
  try {
    (w.get("MODEL_STAGE[1]/RESULTS/ON_PARTICLES/STEP") as h5wasm.Dataset).write_slice([[2, 3]], new Int32Array([10]));
  } finally {
    w.close();
  }
  assertRefusedStage(path, /STEP is not strictly increasing at output 2 \(10, then 10\) \(C2-AXES\)/);
});

test("finding 4: an OFFSETS entry extended but not yet filled (0, below the one before it) is the output in flight; the committed outputs read", () => {
  // The writer appended output 3's DATA, ID, STEP and TIME, then extended OFFSETS, and was killed before it wrote the entry.
  const path = tornCopy("torn_offsets.ladruno", { OFFSETS: 5, STEP: 4, TIME: 4 });
  withFile(path, (f, p) => {
    const s = p.stage("stage_0");
    assert.equal(s.nOutputs, 3, "the three committed outputs");
    assert.deepEqual(Array.from(s.offsets), [0, 12, 24, 35]);
    assert.match(s.torn!, /OFFSETS\[4\] = 0 is below the entry before it, so it is the output being written and is not counted/);
    assert.deepEqual(Array.from(p.outputIds("stage_0", 2)), IDS_FULL.slice(0, 11));
    assert.ok(f.index.warnings.some((w) => /ON_PARTICLES: 3 outputs read; a torn tail/.test(w)));
  });
});

test("the fork's edge case: when every output so far is empty, a torn OFFSETS entry equals the one before it and reads as one more empty output", () => {
  const empty: Record<string, number> = { ID: 0, OFFSETS: 3, STEP: 2, TIME: 2 };
  for (const field of ["POSITION", "VELOCITY", "STRESS", "STRAIN", "VOLUME", "DEFORMATION_GRADIENT", "STATE_eqPlasticStrain"]) empty[`${field}/DATA`] = 0;
  const path = tornCopy("all_empty.ladruno", empty);
  const w = new h5wasm.File(path, "a");
  try {
    (w.get("MODEL_STAGE[1]/RESULTS/ON_PARTICLES/OFFSETS") as h5wasm.Dataset).write_slice([[1, 3]], new BigInt64Array([0n, 0n]));
  } finally {
    w.close();
  }
  withFile(path, (_f, p) => {
    assert.deepEqual(p.refused, []);
    const s = p.stage("stage_0");
    assert.equal(s.nOutputs, 2, "the committed empty output and the torn one, read as one more empty output");
    assert.deepEqual(Array.from(s.offsets), [0, 0, 0]);
    assert.equal(s.torn, null);
    for (const k of [0, 1]) {
      assert.equal(p.outputIds("stage_0", k).length, 0);
      const o = p.readOutput("stage_0", k, "POSITION");
      assert.equal(o.ids.length, 0);
      assert.equal(o.values.length, 0);
    }
  });
});

// -- §2.5's crash rule, step by step (the fork's final text, fork commit 7b949e58d) --------

/** A fixture copy whose OFFSETS rows `[from, from + values.length)` are `values` (after the resizes `rows` names). */
function offsetsCopy(name: string, rows: Record<string, number>, from: number, values: bigint[]): string {
  const path = tornCopy(name, rows);
  const w = new h5wasm.File(path, "a");
  try {
    (w.get("MODEL_STAGE[1]/RESULTS/ON_PARTICLES/OFFSETS") as h5wasm.Dataset).write_slice([[from, from + values.length]], new BigInt64Array(values));
  } finally {
    w.close();
  }
  return path;
}

test("crash rule step 1: OFFSETS[0] other than 0 refuses the stage (C2-OFF)", () => {
  assertRefusedStage(offsetsCopy("step1.ladruno", {}, 0, [5n]), /OFFSETS\[0\] = 5; expected 0 \(C2-OFF\)/);
});

test("crash rule step 3: a decrease before the torn last entry still refuses the stage, though step 2 dropped that entry", () => {
  // OFFSETS [0, 30, 24, 0]: step 2 drops the torn last entry, and [0, 30, 24] still decreases.
  assertRefusedStage(offsetsCopy("step3.ladruno", {}, 1, [30n, 24n, 0n]), /OFFSETS decreases at 2 \(C2-OFF\)/);
});

test("crash rule: T' is bounded by a short STEP as by a short TIME", () => {
  withFile(tornCopy("short_step.ladruno", { STEP: 2 }), (_f, p) => {
    const s = p.stage("stage_0");
    assert.equal(s.nOutputs, 2);
    assert.match(s.torn!, /STEP holds 2, TIME 3 and OFFSETS 4 entries, so 2 outputs are committed/);
  });
  withFile(tornCopy("short_time.ladruno", { TIME: 1 }), (_f, p) => {
    const s = p.stage("stage_0");
    assert.equal(s.nOutputs, 1);
    assert.match(s.torn!, /STEP holds 3, TIME 1 and OFFSETS 4 entries, so 1 output is committed/);
  });
});

// -- #2985 / #2987 review follow-ups (M2-S4 #2983) -------------------------------------

/** A fixture copy resized as `rows` names, then edited in place by `edit` (h5wasm, append mode). */
function editedCopy(name: string, edit: (w: h5wasm.File) => void, rows: Record<string, number> = {}): string {
  const path = tornCopy(name, rows);
  const w = new h5wasm.File(path, "a");
  try {
    edit(w);
  } finally {
    w.close();
  }
  return path;
}

/** A copy of `src` edited in place by `edit` (h5wasm, append mode). */
function editedCopyOf(src: string, name: string, edit: (w: h5wasm.File) => void): string {
  const path = join(tmp, name);
  copyFileSync(src, path);
  const w = new h5wasm.File(path, "a");
  try {
    edit(w);
  } finally {
    w.close();
  }
  return path;
}

const ON = "MODEL_STAGE[1]/RESULTS/ON_PARTICLES";

test("#2985 follow-up: a refused field's DATA still bounds the committed outputs, as the fork's committed_outputs reads it", () => {
  // STRESS loses its TYPE (refused, C2-ATTR) and was cut short at 30 rows, below output 2's end 35.
  const path = editedCopy("refused_short.ladruno", (w) => (w.get(`${ON}/STRESS`) as h5wasm.Group).delete_attribute("TYPE"), { "STRESS/DATA": 30 });
  withFile(path, (_f, p) => {
    const s = p.stage("stage_0");
    assert.ok(s.refusedFields.some((x) => x.field === "STRESS" && /has no @TYPE \(C2-ATTR\)/.test(x.reason)), "STRESS is refused");
    assert.equal(s.nOutputs, 2, "OFFSETS[3] = 35 exceeds the refused STRESS's 30 rows");
    assert.match(s.torn!, /STRESS\/DATA holds 30 rows, short of output 2's end 35, so 1 committed output is dropped/);
  });
});

test("#2987 follow-up: a field group with no TYPE, or with PARTITION_REDUCTION other than NONE, is refused by name; the stage's other fields read", () => {
  const noType = editedCopy("no_type.ladruno", (w) => (w.get(`${ON}/VELOCITY`) as h5wasm.Group).delete_attribute("TYPE"));
  const sum = editedCopy("field_sum.ladruno", (w) => {
    const g = w.get(`${ON}/VOLUME`) as h5wasm.Group;
    g.delete_attribute("PARTITION_REDUCTION");
    g.create_attribute("PARTITION_REDUCTION", "SUM");
  });
  for (const [path, field, why] of [
    [noType, "VELOCITY", /VELOCITY has no @TYPE \(C2-ATTR\)/],
    [sum, "VOLUME", /VOLUME@PARTITION_REDUCTION = "SUM"; expected "NONE" \(C2-RED\)/],
  ] as const) {
    withFile(path, (f, p) => {
      const s = p.stage("stage_0");
      assert.deepEqual(s.refusedFields.map((x) => x.field), [field]);
      assert.match(s.refusedFields[0]!.reason, why);
      assert.ok(!s.fields.some((x) => x.name === field), `${field} is not offered`);
      assert.throws(() => p.readOutput("stage_0", 0, field), new RegExp(`${field} is refused`));
      assert.equal(s.nOutputs, 3, "the other fields read every output");
      assert.ok(f.index.warnings.some((x) => new RegExp(`ON_PARTICLES/${field}: refused and not read`).test(x)), "the index warns");
    });
  }
});

test("#2987 follow-up: registry columns of unequal length refuse the stage by name (C2-REG), as the fork's merged contract and the Python reader do", () => {
  assertRefusedStage(
    editedCopy("short_mass.ladruno", (w) => (w.get("MODEL_STAGE[1]/MODEL/PARTICLES/MASS") as h5wasm.Dataset).resize([11])),
    /^stage stage_0 \(\/MODEL_STAGE\[1\]\/MODEL\/PARTICLES\): the registry columns differ in length \(ID 12, BODY_ID 12, MATERIAL_TAG 12, MASS 11\) \(C2-REG\)$/,
  );
  assertRefusedStage(
    editedCopy("short_body.ladruno", (w) => (w.get("MODEL_STAGE[1]/MODEL/PARTICLES/BODY_ID") as h5wasm.Dataset).resize([11])),
    /^stage stage_0 \(\/MODEL_STAGE\[1\]\/MODEL\/PARTICLES\): the registry columns differ in length \(ID 12, BODY_ID 11, MATERIAL_TAG 12, MASS 12\) \(C2-REG\)$/,
  );
});

test("#2991 (ruling 2026-11-15, replacing #2983's): the LAST stage whose registry columns differ and that holds no output was torn while it opened; a plain open skips it by name, and the other stage reads", () => {
  // Two copies of the fixture's particle stage; the second one's MASS is short and nothing of ON_PARTICLES was appended.
  // 232a §2.5 at a1d4c7260 (crash rule step 0, and the reader rule): skipped after step 1 or 3, refused after step 2.
  const path = rewritten("short_registry_no_output.ladruno", 5, { stages: 2 });
  const w = new h5wasm.File(path, "a");
  try {
    (w.get("MODEL_STAGE[1]/MODEL/PARTICLES/MASS") as h5wasm.Dataset).resize([7]);
    const on = "MODEL_STAGE[1]/RESULTS/ON_PARTICLES";
    for (const ds of ["STEP", "TIME", "OFFSETS", "ID"]) (w.get(`${on}/${ds}`) as h5wasm.Dataset).resize([0]);
    for (const g of (w.get(on) as h5wasm.Group).keys()) {
      const d = w.get(`${on}/${g}/DATA`);
      if (d instanceof h5wasm.Dataset) d.resize([0, d.shape![1]!]);
    }
  } finally {
    w.close();
  }
  const f = openLadruno(H5, path);
  try {
    const p = f.particles!;
    assert.equal(f.opened.step, 1);
    assert.deepEqual(p.stages.map((s) => s.stageId), ["stage_0"], "the other stage reads");
    assertFixtureStage(p.stages[0]!, p);
    assert.deepEqual(p.refused, []);
    assert.equal(p.skipped.length, 1);
    assert.equal(p.skipped[0]!.stageId, "stage_1");
    assert.equal(p.skipped[0]!.reason, "torn while it was laid out (the last stage of a killed run), it holds no output (232a §2.5): stage stage_1 (/MODEL_STAGE[1]/MODEL/PARTICLES): the registry columns differ in length (ID 12, BODY_ID 12, MATERIAL_TAG 12, MASS 7) (C2-REG)");
    assert.throws(() => p.stage("stage_1"), /stage stage_1's particles are skipped: torn while it was laid out/);
    assert.ok(f.index.warnings.some((x) => /MODEL_STAGE\[1\]: its particles are skipped: torn while it was laid out/.test(x)), "the index warns");
    const unread = f.stage("stage_1").unread;
    assert.ok(!unread.includes(PARTICLES_UNREAD), "a skipped stage never lists its particles as read");
    assert.ok(unread.includes("ON_PARTICLES (skipped, torn while laid out: no output)"), unread.join("\n"));
    assert.equal(particlesOnly(metaOf(f)), false);
  } finally {
    f.close();
  }
});

test("#2987 follow-up: outputIds checks each output's ids as readOutput does: sorted and unique within the output, and in the registry (C2-ID)", () => {
  // Output 0 holds ids 0..11 at rows 0..11: repeat id 0 at row 1, then name id 99, which the registry lacks.
  const repeated = editedCopy("ids_repeat.ladruno", (w) => (w.get(`${ON}/ID`) as h5wasm.Dataset).write_slice([[1, 2]], new BigInt64Array([0n])));
  withFile(repeated, (_f, p) => {
    assert.throws(() => p.outputIds("stage_0", 0), /output 0's ids are not strictly increasing at row 1 \(C2-ID\)/);
    assert.throws(() => p.readOutput("stage_0", 0, "POSITION"), /output 0's ids are not strictly increasing at row 1 \(C2-ID\)/);
    assert.deepEqual(Array.from(p.outputIds("stage_0", 1)), IDS_FULL, "the other outputs still read");
  });
  const stranger = editedCopy("ids_stranger.ladruno", (w) => (w.get(`${ON}/ID`) as h5wasm.Dataset).write_slice([[11, 12]], new BigInt64Array([99n])));
  withFile(stranger, (_f, p) => {
    assert.throws(() => p.outputIds("stage_0", 0), /particle 99 is not in the stage registry \(C2-ID\)/);
    assert.throws(() => p.readOutput("stage_0", 0, "POSITION"), /particle 99 is not in the stage registry \(C2-ID\)/);
  });
});

// -- UNIT_SYSTEM against UNIT_LENGTH / UNIT_FORCE / UNIT_TIME (#2991; the Python reader refuses alike) ----

for (const [system, ok] of [["kN_m_s", true], ["N_mm_s", false], ["tf_m_s", false], ["not_an_apegmsh_id", true]] as const) {
  test(`UNIT_SYSTEM ${system}: ${ok ? "reads" : "disagrees with UNIT_FORCE / UNIT_LENGTH / UNIT_TIME (kN, m, s) and is refused (C2-UNIT)"}`, () => {
    const path = editedCopy(`units_${system}.ladruno`, (w) => {
      const g = w.get("MODEL_STAGE[1]/MODEL/PARTICLES") as h5wasm.Group;
      g.delete_attribute("UNIT_SYSTEM");
      g.create_attribute("UNIT_SYSTEM", system);
    });
    if (ok) withFile(path, (_f, p) => assert.equal(p.stage("stage_0").units.system, system));
    else assertRefusedStage(path, /@UNIT_SYSTEM = "[^"]+" means UNIT_FORCE .*, but the stage says UNIT_FORCE "kN".*the two disagree.*\(C2-UNIT\)/);
  });
}

// -- #3272: a text attribute keeps Python `_text`'s trim, rstrip("\x00"): NUL padding off, spaces kept ----
// The values are what Python's `ParticleStage(...).info.source_set_id` returns for these same files (the PR
// body holds the probe); a space-trimming rule reads "src-1" and fails.
for (const [value, fixed, python] of [[" src-1 ", false, " src-1 "], ["src-1 \0", true, "src-1 "]] as const) {
  test(`#3272: SOURCE_SET_ID ${JSON.stringify(value)}${fixed ? " (fixed-length)" : ""} reads as ${JSON.stringify(python)}, as Python's`, () => {
    const path = editedCopy(`source_set_${fixed ? "fixed" : "vlen"}.ladruno`, (w) => {
      const g = w.get("MODEL_STAGE[1]/MODEL/PARTICLES") as h5wasm.Group;
      if (Object.keys(g.attrs).includes("SOURCE_SET_ID")) g.delete_attribute("SOURCE_SET_ID");
      if (fixed) g.create_attribute("SOURCE_SET_ID", value, null, `S${Buffer.byteLength(value)}`);
      else g.create_attribute("SOURCE_SET_ID", value);
    });
    withFile(path, (_f, p) => assert.equal(p.stage("stage_0").sourceSetId, python));
  });
}

// -- a killed run (M2-S7 #2991): the reader rule's open and the stage rule, 232a §2.5 at a1d4c7260 -------

/** The fork's killed run, made with its hdf5_crash_replay.py at f0b9a1df6 (tests/fixtures/mpm/README.md). */
const KILLED = repo("tests/fixtures/mpm/particles_killed_swmr_replay.h5");
const TORN_LAST = repo("tests/fixtures/mpm/particles_torn_last_stage_v1m2.ladruno");
/** Two particle stages, the last killed after MODEL/PARTICLES and before RESULTS/ON_PARTICLES (version-3 superblock, closed). */
const HALF_LAST = rewritten("half_last_stage.ladruno", 5, { stages: 2, noLastOnParticles: true, latest: true });
const TORN_EARLY = repo("tests/fixtures/mpm/particles_torn_early_stage_v1m2.ladruno");
const ON0 = "MODEL_STAGE[0]/RESULTS/ON_PARTICLES";
/** What the fork's `committed_outputs` counts on KILLED (tests/results/test_ladruno_open.py checks it, and Python's SWMR-read). */
const REPLAY_COMMITTED = 4;
const REPLAY_IDS = [3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610];
const REPLAY_FIELDS = [["POSITION", 2], ["VELOCITY", 2], ["STRESS", 3], ["VOLUME", 1]] as const;
const RULE_H5 = h5wasm as unknown as H5RuleOpenable<h5wasm.File>;
/** The flags of the file at `path`, as the reader rule reads them: `superblockFlags` on the head `openH5ByRule` reads. */
const flagsOf = (path: string): number | null => superblockFlags(superblockIo.readHead(path));

const sha = (path: string) => createHash("sha256").update(readFileSync(path)).digest("hex");
const repairDirs = () => readdirSync(tmpdir()).filter((x) => x.startsWith("apegmsh-ladruno-repair-")).length;

/** A copy of `src` with superblock flags `flags` and a fresh lookup3 (the repair's own arithmetic, checked against HDF5's below). */
function flaggedCopy(src: string, flags: number, name: string): string {
  const path = join(tmp, name);
  copyFileSync(src, path);
  const b = readFileSync(path);
  b[11] = flags;
  b.writeUInt32LE(lookup3(b.subarray(0, 44)), 44);
  writeFileSync(path, b);
  return path;
}

/** The committed rows of KILLED's stage as one h5wasm file reads them. */
function replayRows(f: h5wasm.File, n: number): Record<string, ArrayBufferView> {
  const ds = (p: string) => f.get(`${ON0}/${p}`) as h5wasm.Dataset;
  const offs = ds("OFFSETS").slice([[0, n + 1]]) as BigInt64Array;
  const end = Number(offs[n]);
  const out: Record<string, ArrayBufferView> = { OFFSETS: offs, STEP: ds("STEP").slice([[0, n]]) as Int32Array, TIME: ds("TIME").slice([[0, n]]) as Float64Array, ID: ds("ID").slice([[0, end]]) as BigInt64Array };
  for (const [name] of REPLAY_FIELDS) out[name] = ds(`${name}/DATA`).slice([[0, end]]) as Float64Array;
  return out;
}

function assertReplayClosedForm(rows: Record<string, ArrayBufferView>): void {
  const offs = rows.OFFSETS as BigInt64Array;
  for (let k = 0; k < REPLAY_COMMITTED; k++) {
    const [a, b] = [Number(offs[k]), Number(offs[k + 1])];
    assert.deepEqual(Array.from((rows.ID as BigInt64Array).subarray(a, b), Number), REPLAY_IDS);
    assert.equal((rows.STEP as Int32Array)[k], k + 1);
    assert.equal((rows.TIME as Float64Array)[k], (k + 1) * 1e-6);
    for (const [name, nc] of REPLAY_FIELDS) {
      const v = (rows[name] as Float64Array).subarray(a * nc, b * nc);
      v.forEach((x, j) => assert.equal(x, k * 1000 + Math.floor(j / nc) * 10 + (j % nc) + 0.5, `${name} output ${k}`));
    }
  }
}

test("lookup3 is Bob Jenkins' hashlittle (lookup3.c's own vectors) and HDF5's superblock checksum", () => {
  const enc = (s: string) => new TextEncoder().encode(s);
  assert.equal(lookup3(new Uint8Array(0)), 0xdeadbeef);
  assert.equal(lookup3(enc("Four score and seven years ago")), 0x17770551);
  assert.equal(lookup3(enc("Four score and seven years ago"), 1), 0xcd628161);
  for (const p of [KILLED, TORN_LAST]) {
    const sb = readFileSync(p).subarray(0, 48);
    assert.equal(lookup3(sb.subarray(0, 44)), sb.readUInt32LE(44), p);
  }
  assert.equal(flagsOf(KILLED), 0x05);
  assert.equal(flagsOf(TORN_LAST), 0x00);
  assert.equal(flagsOf(ALL), null, "a version-0 superblock has no flags");
  assert.equal(flagsOf(HALF_LAST), 0x00, "h5wasm's libver latest writes a version-3 superblock");
  const sb = readFileSync(HALF_LAST).subarray(0, 48);
  assert.equal(lookup3(sb.subarray(0, 44)), sb.readUInt32LE(44), "and its checksum is lookup3's");
});

test("the h5wasm question (#2991): h5wasm opens the fork's killed run SWMR-read, and a repaired copy reads the same committed outputs and byte-identical rows", () => {
  const before = sha(KILLED);
  const plain = new h5wasm.File(KILLED, "r");
  assert.ok(Number(plain.file_id) < 0, "a plain open refuses flags 0x05, as h5py's does");
  // (1) SWMR-read: h5wasm 0.10.3 (HDF5 2.0.0) has the mode "Sr" (H5F_ACC_SWMR_READ).
  const swmr = new h5wasm.File(KILLED, "Sr");
  let swmrRows: Record<string, ArrayBufferView>;
  try {
    assert.ok(Number(swmr.file_id) >= 0, "h5wasm opens a flags-0x05 file SWMR-read");
    const on = swmr.get(ON0) as unknown as PGroup;
    assert.equal((swmr.get(`${ON0}/STEP`) as h5wasm.Dataset).shape![0], REPLAY_COMMITTED + 1, "a partial fifth output is on disk");
    assert.equal(committedOutputs(on, h5wasm as unknown as PCtors), REPLAY_COMMITTED);
    swmrRows = replayRows(swmr, REPLAY_COMMITTED);
  } finally {
    swmr.close();
  }
  assertReplayClosedForm(swmrRows);
  // (2) the repair on a copy, opened plainly.
  const copy = join(tmp, "killed_repaired.h5");
  repairCopy(KILLED, copy);
  assert.equal(flagsOf(copy), 0x00);
  const rep = new h5wasm.File(copy, "r");
  try {
    assert.ok(Number(rep.file_id) >= 0);
    assert.equal(committedOutputs(rep.get(ON0) as unknown as PGroup, h5wasm as unknown as PCtors), REPLAY_COMMITTED);
    const repRows = replayRows(rep, REPLAY_COMMITTED);
    for (const k of Object.keys(swmrRows)) {
      const [x, y] = [swmrRows[k]!, repRows[k]!];
      assert.deepEqual(Buffer.from(x.buffer, x.byteOffset, x.byteLength), Buffer.from(y.buffer, y.byteOffset, y.byteLength), `${k} byte-identical`);
    }
  } finally {
    rep.close();
  }
  assert.equal(sha(KILLED), before, "the user's file is untouched");
});

test("openH5ByRule: the killed run opens by step 2 (SWMR-read), and the file is untouched", () => {
  const before = sha(KILLED);
  const o = openH5ByRule(RULE_H5, KILLED);
  try {
    assert.deepEqual({ step: o.step, flags: o.flags, repaired: o.repaired }, { step: 2, flags: 0x05, repaired: false });
    assert.equal(committedOutputs(o.file.get(ON0) as unknown as PGroup, h5wasm as unknown as PCtors), REPLAY_COMMITTED);
  } finally {
    o.file.close();
  }
  assert.equal(sha(KILLED), before);
});

test("openH5ByRule: a version-0 superblock has no flags, and opens plainly by step 1 (the rule reports what superblockFlags reads)", () => {
  const before = sha(ALL);
  assert.equal(flagsOf(ALL), null);
  const o = openH5ByRule(RULE_H5, ALL);
  try {
    assert.deepEqual({ step: o.step, flags: o.flags, repaired: o.repaired }, { step: 1, flags: null, repaired: false });
    assert.equal(o.file.filename, ALL);
  } finally {
    o.file.close();
  }
  assert.equal(sha(ALL), before);
});

test("openH5ByRule: when SWMR-read refuses a flags-0x05 file, a repaired copy reads it, still as step 2, and the copy goes at close", () => {
  // An h5wasm whose "Sr" refuses (a negative id), as a build without SWMR-read would.
  const noSwmr = {
    FS: h5wasm.FS,
    File: function (path: string, mode: "r" | "Sr") {
      return mode === "Sr" ? { file_id: -1n, close: () => undefined } : new h5wasm.File(path, mode);
    },
  } as unknown as H5RuleOpenable<h5wasm.File>;
  const before = sha(KILLED);
  const dirs = repairDirs();
  const o = openH5ByRule(noSwmr, KILLED);
  try {
    assert.deepEqual({ step: o.step, repaired: o.repaired }, { step: 2, repaired: true });
    assert.notEqual(o.file.filename, KILLED);
    assert.equal(repairDirs(), dirs + 1);
    assert.equal(committedOutputs(o.file.get(ON0) as unknown as PGroup, h5wasm as unknown as PCtors), REPLAY_COMMITTED);
    assertReplayClosedForm(replayRows(o.file, REPLAY_COMMITTED));
  } finally {
    o.file.close();
  }
  assert.equal(repairDirs(), dirs, "the repaired copy is removed when the handle closes");
  assert.equal(sha(KILLED), before);
});

test("openH5ByRule: flags 0x01 (killed in a layout) opens a repaired copy by step 3; the copy goes at close, the file is untouched", () => {
  const path = flaggedCopy(TORN_LAST, 0x01, "layout_killed.ladruno");
  const before = sha(path);
  assert.ok(Number(new h5wasm.File(path, "r").file_id) < 0, "a plain open refuses flags 0x01");
  assert.ok(Number(new h5wasm.File(path, "Sr").file_id) < 0, "so does an SWMR-read open");
  const dirs = repairDirs();
  const o = openH5ByRule(RULE_H5, path);
  try {
    assert.deepEqual({ step: o.step, flags: o.flags, repaired: o.repaired }, { step: 3, flags: 0x01, repaired: true });
    assert.equal(flagsOf(o.file.filename), 0x00);
  } finally {
    o.file.close();
  }
  assert.equal(repairDirs(), dirs);
  assert.equal(sha(path), before);
});

test("a live writer's lock (the raw superblock read refused) is H5BusyError; nothing is copied or repaired", () => {
  const path = flaggedCopy(TORN_LAST, 0x01, "busy.ladruno");
  const before = sha(path);
  const dirs = repairDirs();
  const real = superblockIo.readHead;
  for (const code of ["EBUSY", "EACCES"]) {
    superblockIo.readHead = () => {
      throw Object.assign(new Error(`${code}: resource busy or locked`), { code });
    };
    try {
      assert.throws(() => openH5ByRule(RULE_H5, path), (e: unknown) => e instanceof H5BusyError && /a live writer holds it.*Nothing was copied or repaired/.test(e.message));
      assert.throws(() => openLadruno(H5, path), H5BusyError, "the .ladruno reader surfaces it as is");
      assert.throws(() => repairCopy(path, join(tmp, "never.ladruno")), H5BusyError);
    } finally {
      superblockIo.readHead = real;
    }
  }
  assert.equal(repairDirs(), dirs);
  assert.equal(sha(path), before);
});

/** The stage rule's outcome on one torn-stage file: the step, and each particle stage read (its outputs), skipped or refused. */
function stageRule(path: string): { step: number; stages: string[]; warnings: string[] } {
  const before = sha(path);
  const f = openLadruno(H5, path);
  try {
    const p = f.particles!;
    const rows = [
      ...p.stages.map((s) => [s.stageId, `read ${s.nOutputs}`] as const),
      ...p.skipped.map((s) => [s.stageId, "skipped"] as const),
      ...p.refused.map((s) => [s.stageId, `refused${/corruption/.test(s.reason) ? " (corruption)" : ""}`] as const),
    ].sort();
    return { step: f.opened.step, stages: rows.map(([id, what]) => `${id} ${what}`), warnings: f.index.warnings };
  } finally {
    f.close();
    assert.equal(sha(path), before, "the user's file is untouched");
  }
}

for (const [src, label] of [[TORN_LAST, "registry torn (crash rule step 0)"], [HALF_LAST, "no ON_PARTICLES yet (C2-PAIR)"]] as const) {
  for (const [flags, step, last] of [[0x00, 1, "skipped"], [0x05, 2, "refused (corruption)"], [0x01, 3, "skipped"]] as const) {
    test(`a last stage torn while laid out, ${label}: opened by step ${step}, it is ${last}; the whole stage reads its 3 outputs`, () => {
      const path = flaggedCopy(src, flags, `rule_${step}_${src.split(/[\\/]/).pop()}`);
      const r = stageRule(path);
      assert.equal(r.step, step);
      assert.deepEqual(r.stages, ["stage_0 read 3", `stage_1 ${last}`]);
      if (step !== 1) assert.ok(r.warnings.some((w) => new RegExp(`reader rule's step ${step}`).test(w)), r.warnings.join("\n"));
    });
  }
}

// -- HDF5-level damage (#3008 review F1-F3): the same byte flips, through both readers ---------------
//
// particles_two_stages_v1m2.ladruno (both stages whole) with one B-tree node's signature flipped, at the
// offsets tests/results/test_ladruno_particles.py flips too; each case expects the same outcome there.

const TWO = repo("tests/fixtures/mpm/particles_two_stages_v1m2.ladruno");
/** [label, byte offset, signature there, the damaged stage (1 = the last), whether that stage's index still commits outputs] */
const DAMAGE = [
  ["MODEL_STAGE[2]'s link B-tree (TREE)", 66699, "TREE", 2, false],
  ["MODEL_STAGE[2]'s symbol-table node (SNOD)", 83851, "SNOD", 2, false],
  ["MODEL_STAGE[2] OFFSETS' chunk index", 95043, "TREE", 2, false],
  ["MODEL_STAGE[2] STRESS/DATA's chunk index", 113531, "TREE", 2, true],
  ["MODEL_STAGE[1]'s link B-tree (TREE)", 2795, "TREE", 1, false],
  ["MODEL_STAGE[1] OFFSETS' chunk index", 33187, "TREE", 1, false],
  ["MODEL_STAGE[1] STRESS/DATA's chunk index", 51675, "TREE", 1, true],
] as const;

/** A copy of TWO with the byte at `off` flipped (after checking the signature there), then flags `flags`. */
function damagedCopy(off: number, sig: string, flags: number, name: string): string {
  const b = readFileSync(TWO);
  assert.equal(b.subarray(off, off + 4).toString("latin1"), sig, `${sig} at ${off}`);
  b[off]! ^= 0x20;
  const flipped = join(tmp, `${name}.flipped`);
  writeFileSync(flipped, b);
  return flaggedCopy(flipped, flags, name);
}

for (const [label, off, sig, damaged, holdsOutputs] of DAMAGE) {
  for (const [flags, step] of [[0x00, 1], [0x05, 2], [0x01, 3]] as const) {
    // The damaged stage fails. Holding no countable output it is torn: skipped as the last stage after
    // step 1 or 3, refused after step 2; with outputs, or before another stage, refused.
    const fate = holdsOutputs ? "refused" : damaged === 1 || step === 2 ? "refused (corruption)" : "skipped";
    test(`damage, ${label}, opened by step ${step}: that stage is ${fate}, the other reads 3 outputs`, () => {
      const r = stageRule(damagedCopy(off, sig, flags, `damage_${off}_${step}.ladruno`));
      assert.equal(r.step, step);
      assert.deepEqual(r.stages, damaged === 1 ? [`stage_0 ${fate}`, "stage_1 read 3"] : ["stage_0 read 3", `stage_1 ${fate}`]);
    });
  }
}

/**
 * The damage sweep (tests/fixtures/mpm/damage_sweep.py, the same rule): the first byte XOR 0x20 of every
 * HDF5 object signature; 256 zero bytes at every 4 KiB boundary after the superblock; 1 KiB of zeros at
 * 1536 + 3072 k; the file cut every 2 KiB from 65536 (through the second stage's layout). Each at flags
 * 0x00, 0x05 and 0x01 with a new lookup3. Built here, never committed.
 */
const SWEEP_SIGNATURES = ["TREE", "SNOD", "HEAP", "OHDR", "OCHK", "GCOL", "FRHP", "FHDB", "FHIB", "FSHD", "FSSE", "BTHD", "BTIN", "BTLF", "EAHD", "EAIB", "EADB", "EASB", "FAHD", "FADB"];
function* damageSweep(raw: Buffer): Generator<[string, Buffer]> {
  const flips: number[] = [];
  for (const sig of SWEEP_SIGNATURES) {
    for (let at = raw.indexOf(sig, 0, "latin1"); at >= 0; at = raw.indexOf(sig, at + 1, "latin1")) flips.push(at);
  }
  const sites: [string, "flip" | "zero" | "zk" | "cut", number][] = [...new Set(flips)].sort((a, b) => a - b).map((at) => [`flip${at}`, "flip", at]);
  for (let k = 1; k <= Math.floor(raw.length / 4096); k++) sites.push([`zero${k * 4096}`, "zero", k * 4096]);
  for (let off = 1536; off < raw.length; off += 3072) sites.push([`zk${off}`, "zk", off]);
  for (let n = 65536; n < raw.length; n += 2048) sites.push([`cut${n}`, "cut", n]);
  // Attribute messages: a byte at each of these names, and 8 bytes before it (damage_sweep.py ATTRIBUTE_NAMES).
  const attr = new Set<number>();
  for (const name of ["KIND", "PARTICLE_EPOCH", "UNIT_SYSTEM", "COMPONENTS", "PARTITION_REDUCTION"]) {
    for (let at = raw.indexOf(name, 0, "latin1"); at >= 0; at = raw.indexOf(name, at + name.length, "latin1")) for (const rel of [0, -8]) attr.add(at + rel);
  }
  for (const at of [...attr].sort((a, b) => a - b)) sites.push([`attr${at}`, "flip", at]);
  for (const [label, kind, at] of sites) {
    for (const flags of [0x00, 0x05, 0x01]) {
      let b = Buffer.from(raw);
      if (kind === "flip") b[at]! ^= 0x20;
      else if (kind === "zero") b.fill(0, at, Math.min(at + 256, b.length));
      else if (kind === "zk") b.fill(0, at, Math.min(at + 1024, b.length));
      else b = b.subarray(0, at);
      b[11] = flags;
      b.writeUInt32LE(lookup3(b.subarray(0, 44)), 44);
      yield [`${label}_${flags.toString(16).padStart(2, "0")}`, b];
    }
  }
}

/**
 * Where the readers knowingly differ on the sweep's attribute-message damage, each counted and checked
 * by its reason (232a §2.5 does not decide either; Python stays the stricter one where it can be):
 * - a field attribute that does not read (COMPONENTS, PARTITION_REDUCTION): the viewer refuses that
 *   field alone and reads the stage (the per-field refusal of #2987); Python refuses the whole stage;
 * - a stage `KIND` that does not read: the viewer refuses the file (schema §2a, the #3008 review: a
 *   schema refusal is never taken for a torn stage); Python's ParticleFile does not read `KIND`.
 */
const KNOWN_FIELD_ONLY = 144;
const KNOWN_KIND_REFUSAL = 18;

test("the damage sweep: openLadruno gives the Python reader's recorded outcome on every damaged file, but for the named differences", () => {
  const expected = JSON.parse(readFileSync(repo("tests/fixtures/mpm/damage_sweep_expected.json"), "utf8")) as Record<string, string[]>;
  const dir = mkdtempSync(join(tmp, "sweep-"));
  const wrong: string[] = [];
  const known = { fieldOnly: 0, kind: 0 };
  let n = 0;
  for (const [name, bytes] of damageSweep(readFileSync(TWO))) {
    n++;
    // HDF5 itself does not return on a "hang" case (the recorder found it with a timeout): never opened.
    if (JSON.stringify(expected[name]) === JSON.stringify(["hang"])) continue;
    const path = join(dir, `${name}.ladruno`);
    writeFileSync(path, bytes);
    let got: string[];
    let fieldRefused = new Set<string>();
    let kindRefused = false;
    try {
      const f = openLadruno(H5, path);
      try {
        const p = f.particles!;
        const at = (g: string) => g.replace(/^\//, "");
        const rows = [
          ...p.stages.map((s) => `${at(s.group)} read ${s.nOutputs}`),
          ...p.skipped.map((s) => `${at(s.group)} skipped`),
          ...p.refused.map((s) => `${at(s.group)} refused${/corruption/.test(s.reason) ? " (corruption)" : ""}`),
        ].sort();
        got = [`step ${f.opened.step}`, ...rows];
        fieldRefused = new Set(p.stages.filter((s) => s.refusedFields.length > 0).map((s) => at(s.group)));
      } finally {
        f.close();
      }
    } catch (e) {
      // A refusal of the whole file is one outcome; a bug (a TypeError or the like) is not.
      if (!(e instanceof Error) || (e.constructor !== Error && !(e instanceof LadrunoError))) throw e;
      got = ["file-error"];
      kindRefused = e instanceof LadrunoError && e.kind === "layout" && /@KIND = .*expected static, transient or eigen \(schema §2a\)/.test(e.message);
    }
    rmSync(path);
    const want = expected[name]!;
    if (JSON.stringify(got) === JSON.stringify(want)) continue;
    // The stage Python refuses for a field attribute is read here, with that field refused alone.
    const fieldOnly = got.length === want.length && got[0] === want[0] && want.every((w, i) => {
      if (w === got[i]) return true;
      const stage = w.split(" ")[0]!;
      return w === `${stage} refused` && /^MODEL_STAGE\[\d+\] read \d+$/.test(got[i]!) && got[i]!.startsWith(`${stage} `) && fieldRefused.has(stage);
    });
    if (fieldOnly) known.fieldOnly++;
    else if (kindRefused && name.startsWith("attr")) known.kind++;
    else wrong.push(`${name}: Python ${JSON.stringify(want)}, TS ${JSON.stringify(got)}`);
  }
  assert.equal(n, Object.keys(expected).length, "the viewer builds the cases the Python recorder built");
  assert.ok(n >= 750, `${n} cases`);
  assert.deepEqual(wrong, []);
  assert.deepEqual(known, { fieldOnly: KNOWN_FIELD_ONLY, kind: KNOWN_KIND_REFUSAL }, "the named differences, counted");
});

// #3008 review, round 4: the stage rule's catch takes a read failure or a missing object, never a schema
// refusal. A clean, closed file (flags 0x00) whose stage has a bad KIND (schema §2a) refuses as before
// (LadrunoError "layout"), in the first stage and in the last, FE stage or particle stage alike.
for (const [label, src, stage] of [
  ["the mixed file's FE stage (the first)", MIXED, "MODEL_STAGE[0]"],
  ["the two-stage file's first particle stage", TWO, "MODEL_STAGE[1]"],
  ["the two-stage file's last particle stage", TWO, "MODEL_STAGE[2]"],
] as const) {
  test(`a clean file with a bad KIND in ${label} is refused, never read as a torn stage (the catch does not swallow a layout LadrunoError)`, () => {
    const path = editedCopyOf(src, `bad_kind_${label.replace(/\W+/g, "_")}.ladruno`, (w) => {
      const g = w.get(stage) as h5wasm.Group;
      g.delete_attribute("KIND");
      g.create_attribute("KIND", "bogus");
    });
    assert.equal(flagsOf(path) ?? 0, 0x00, "a clean, closed file");
    assert.throws(
      () => openLadruno(H5, path),
      (e: unknown) => e instanceof LadrunoError && !(e instanceof LadrunoMissingError) && e.kind === "layout" && /@KIND = "bogus"; expected static, transient or eigen \(schema §2a\)/.test(e.message),
    );
  });
}

test("a missing group or dataset is a LadrunoMissingError: still a layout LadrunoError to every caller", () => {
  const e = new LadrunoMissingError("missing group /X");
  assert.ok(e instanceof LadrunoError);
  assert.equal(e.kind, "layout");
});

for (const cut of [90112, 98304, 106496, 114688, 122880]) {
  test(`the canonical layout kill: the file cut at ${cut} bytes inside the last stage's layout, flags 0x01, opens by step 3; the first stage reads, the torn last stage is skipped (#3008 review)`, () => {
    const b = readFileSync(TWO).subarray(0, cut);
    b[11] = 0x01;
    b.writeUInt32LE(lookup3(b.subarray(0, 44)), 44);
    const path = join(tmp, `layout_kill_${cut}.ladruno`);
    writeFileSync(path, b);
    const r = stageRule(path);
    assert.equal(r.step, 3);
    assert.deepEqual(r.stages, ["stage_0 read 3", "stage_1 skipped"]);
  });
}

test("a stored end-of-allocation past the file's end at flags 0x00 opens SWMR-read (step 2), as h5py's \"truncated file\" does; both stages read", () => {
  const path = join(tmp, "eoa_past_end.ladruno");
  copyFileSync(TWO, path);
  const b = readFileSync(path);
  b.writeBigUInt64LE(BigInt(b.length + 4096), 28);
  b.writeUInt32LE(lookup3(b.subarray(0, 44)), 44);
  writeFileSync(path, b);
  assert.ok(Number(new h5wasm.File(path, "r").file_id) < 0, "a plain open refuses it");
  const r = stageRule(path);
  assert.equal(r.step, 2);
  assert.deepEqual(r.stages, ["stage_0 read 3", "stage_1 read 3"]);
});

test("a refused HDF5 read is an error, never the buffer h5wasm hands back as data (readRows)", () => {
  const path = damagedCopy(113531, "TREE", 0x00, "garbage.ladruno");
  const f = new h5wasm.File(path, "r");
  try {
    const ds = f.get("MODEL_STAGE[2]/RESULTS/ON_PARTICLES/STRESS/DATA") as h5wasm.Dataset;
    assert.throws(() => ds.slice([[0, 1]]), H5ReadError, "#3010: h5wasm's own slice is checked too, once any file was opened through h5open");
    assert.throws(() => readRows(h5wasm.Module as unknown as H5ReadModule, ds as unknown as H5RowsDataset, 0, 1), H5ReadError);
    const ok = f.get("MODEL_STAGE[1]/RESULTS/ON_PARTICLES/STRESS/DATA") as h5wasm.Dataset;
    assert.deepEqual(Array.from(readRows(h5wasm.Module as unknown as H5ReadModule, ok as unknown as H5RowsDataset, 0, 1) as Float64Array), [-3.67875, -7.3575, 0]);
  } finally {
    f.close();
  }
});

for (const [flags, step] of [[0x00, 1], [0x05, 2], [0x01, 3]] as const) {
  test(`an earlier stage torn while laid out is corruption after step ${step}: refused, and the last stage reads`, () => {
    const r = stageRule(flaggedCopy(TORN_EARLY, flags, `early_${step}.ladruno`));
    assert.equal(r.step, step);
    assert.deepEqual(r.stages, ["stage_0 refused (corruption)", "stage_1 read 3"]);
  });
}

// -- GRID/BASIS: the Contract-2 set (232a §2.4, amendment 232i; #3013) -----------------------
//
// The oracle is the fork's checker at `ladruno-v20261118`: `ladruno_format.py` holds
// `C2_BASES = ("gimp", "linear", "bspline2", "bspline3")` and refuses any other value as
// C2-GRID. The B-spline files are `particles_v1m2.ladruno` with only BASIS rewritten
// (tests/fixtures/mpm/make_basis_fixtures.py); the Python reader's test_ladruno_particles.py
// reads the same files and refuses the same values.

/** A copy of the fixture with GRID/BASIS rewritten (variable-length here, fixed-length in the fixtures). */
function basisCopy(value: string): string {
  return editedCopyOf(ALL, `basis_${value}.ladruno`, (w) => {
    const g = w.get("MODEL_STAGE[1]/MODEL/PARTICLES/GRID") as h5wasm.Group;
    g.delete_attribute("BASIS");
    g.create_attribute("BASIS", value);
  });
}

test("the Contract-2 basis set is the fork's C2_BASES", () => {
  assert.deepEqual([...C2_BASES], ["gimp", "linear", "bspline2", "bspline3"]);
});

for (const basis of ["bspline2", "bspline3"] as const) {
  test(`particles_${basis}_v1m2.ladruno reads, reports BASIS ${basis}, and its values are the fixture's`, () => {
    withFile(repo(`tests/fixtures/mpm/particles_${basis}_v1m2.ladruno`), (_f, p) => {
      assert.equal(p.stages.length, 1);
      assert.deepEqual(p.refused, []);
      const s = p.stages[0]!;
      assert.deepEqual(s.grid, { origin: [0, 0], cellSize: [0.5, 0.5], numCells: [4, 4], basis });
      assert.deepEqual(Array.from(p.readOutput(s.stageId, 2, "POSITION").values), POSITION_2.flat());
    });
  });
}

for (const basis of ["linear", "bspline2", "bspline3"] as const) {
  test(`BASIS ${basis} reads on an edited copy (variable-length string)`, () => {
    withFile(basisCopy(basis), (_f, p) => assert.equal(p.stages[0]!.grid.basis, basis));
  });
}

for (const basis of ["bspline4", "bspline", "BSPLINE2", "quadratic"]) {
  test(`BASIS ${basis} is outside Contract 2: the stage is refused by name (C2-GRID)`, () => {
    assertRefusedStage(basisCopy(basis), new RegExp(`@BASIS = "${basis}"; expected gimp \\| linear \\| bspline2 \\| bspline3 \\(C2-GRID\\)`));
  });
}

// -- the §2.6 field catalogue, and PORE_PRESSURE (fork WP-232l, P12; #3121) ----------------------
//
// The oracle is the fork's checker at the pin `ladruno-v20261123b` (`3eb195bbc`), vendored in
// tests/fixtures/mpm/fork_3eb195bbc/: its `PARTICLE_FIELDS` refuses a reserved field whose COMPONENTS
// differ from the catalogue's (C2-CAT, an empty one too) and checks no other name. The fixture
// particles_pore_pressure_v1m2.ladruno is particles_v1m2 with a PORE_PRESSURE group in the writer's
// encoding (tests/fixtures/mpm/make_pore_pressure_fixture.py), values 9.81 * (2 - y) of each row's
// position. The Python reader's test_ladruno_particles.py makes the same cases; there the stage is
// refused, here the field alone (the per-field refusal of #2987), and a refused POSITION refuses the stage.

const PORE = repo("tests/fixtures/mpm/particles_pore_pressure_v1m2.ladruno");
const FIXTURE_FIELDS = ["DEFORMATION_GRADIENT", "POSITION", "STATE_eqPlasticStrain", "STRAIN", "STRESS", "VELOCITY", "VOLUME"];
const S_ROWS = 35;

/** The pin's `PARTICLE_FIELDS`, read from the vendored checker's source. */
function pinCatalogue(): Record<string, Record<2 | 3, string | null>> {
  const src = readFileSync(repo("tests/fixtures/mpm/fork_3eb195bbc/ladruno_format.py"), "utf8");
  const block = /^PARTICLE_FIELDS = \{([\s\S]*?)^\}/m.exec(src);
  assert.ok(block, "the vendored checker defines PARTICLE_FIELDS");
  const v = (s: string) => (s === "None" ? null : s.slice(1, -1));
  const out: Record<string, Record<2 | 3, string | null>> = {};
  for (const m of block[1]!.matchAll(/"([A-Z0-9_]+)":\s*\(("[^"]*"|None),\s*("[^"]*"|None)\)/g)) out[m[1]!] = { 2: v(m[2]!), 3: v(m[3]!) };
  return out;
}

/** Add `ON_PARTICLES/<field>` with these COMPONENTS (variable-length: "" is writable) and DATA. */
function putField(on: h5wasm.Group, field: string, comps: string, data: Float64Array | Float32Array, ncol: number): void {
  const g = on.create_group(field);
  g.create_attribute("DISPLAY_NAME", field);
  g.create_attribute("COMPONENTS", comps);
  g.create_attribute("TYPE", new Int32Array([0]), [1]);
  g.create_attribute("DATA_TYPE", new Int32Array([0]), [1]);
  g.create_attribute("PARTITION_REDUCTION", "NONE");
  // A Float64Array is written as float64 when no dtype is named; "<f4" names float32.
  g.create_dataset({ name: "DATA", data, shape: [S_ROWS, ncol], ...(data instanceof Float32Array ? { dtype: "<f4" } : {}) });
}

/**
 * The fixture's stage (rewritten, so stage_0) with `field` written fresh. `dim3` makes it 3-D as the Python
 * test's `_as_3d` does: SPATIAL_DIM 3, a 3-D grid, no thickness, POSITION alone with z = 0.25.
 */
function fieldCopy(name: string, field: string, comps: string, data: Float64Array | Float32Array, ncol: number, dim3 = false): string {
  const skip = (dim3 ? FIXTURE_FIELDS : [field]).map((f) => `RESULTS/ON_PARTICLES/${f}`);
  const path = rewritten(name, null, { skip });
  const pos = (() => {
    const src = new h5wasm.File(ALL, "r");
    try {
      return (src.get(`${ON}/POSITION/DATA`) as h5wasm.Dataset).value as Float64Array;
    } finally {
      src.close();
    }
  })();
  const w = new h5wasm.File(path, "a");
  try {
    const on = w.get("MODEL_STAGE[0]/RESULTS/ON_PARTICLES") as h5wasm.Group;
    if (dim3) {
      const info = w.get("INFO") as h5wasm.Group;
      info.delete_attribute("SPATIAL_DIM");
      info.create_attribute("SPATIAL_DIM", new Int32Array([3]), [1]);
      const grid = w.get("MODEL_STAGE[0]/MODEL/PARTICLES/GRID") as h5wasm.Group;
      for (const [k, v] of [["ORIGIN", new Float64Array([0, 0, 0])], ["CELL_SIZE", new Float64Array([0.5, 0.5, 0.5])], ["NUM_CELLS", new Int32Array([4, 4, 4])]] as const) {
        grid.delete_attribute(k);
        grid.create_attribute(k, v, [3]);
      }
      (w.get("MODEL_STAGE[0]/MODEL/PARTICLES") as h5wasm.Group).delete_attribute("PLANE_STRAIN_THICKNESS");
      const xyz = new Float64Array(S_ROWS * 3);
      for (let i = 0; i < S_ROWS; i++) xyz.set([pos[2 * i]!, pos[2 * i + 1]!, 0.25], 3 * i);
      if (field !== "POSITION") putField(on, "POSITION", "x,y,z", xyz, 3);
    }
    putField(on, field, comps, data, ncol);
  } finally {
    w.close();
  }
  return path;
}

const zeros = (ncol: number) => new Float64Array(S_ROWS * ncol);

test("the catalogue is the pin's PARTICLE_FIELDS (ladruno_format.py at 3eb195bbc), PORE_PRESSURE and ACCELERATION included", () => {
  const pin = pinCatalogue();
  assert.equal(Object.keys(pin).length, 10);
  assert.deepEqual(RESERVED, pin);
  assert.deepEqual(RESERVED["PORE_PRESSURE"], { 2: "p", 3: "p" });
});

test("particles_pore_pressure_v1m2.ladruno: PORE_PRESSURE reads as stored (9.81 (2 - y)), with the writer's attributes", () => {
  withFile(PORE, (_f, p) => {
    assert.equal(p.stages.length, 1);
    const s = p.stages[0]!;
    assert.deepEqual(s.refusedFields, []);
    const f = s.fields.find((x) => x.name === "PORE_PRESSURE")!;
    assert.deepEqual(
      { displayName: f.displayName, components: f.components, dimension: f.dimension, description: f.description, dataType: f.dataType, dtype: f.dtype },
      { displayName: "Pore pressure (compression positive)", components: ["p"], dimension: "F/L^2", description: "", dataType: 0, dtype: "f64" },
    );
    for (let k = 0; k < s.nOutputs; k++) {
      const pp = p.readOutput(s.stageId, k, "PORE_PRESSURE");
      const pos = p.readOutput(s.stageId, k, "POSITION");
      assert.equal(pp.nComp, 1);
      assert.deepEqual(Array.from(pp.ids), Array.from(pos.ids));
      assert.deepEqual(Array.from(pp.values), Array.from(pos.ids, (_id, i) => 9.81 * (2 - pos.values[2 * i + 1]!)));
      const y = Array.from(pos.ids, (_id, i) => pos.values[2 * i + 1]!);
      const base = y.indexOf(Math.min(...y));
      const top = y.indexOf(Math.max(...y));
      assert.ok(pp.values[base]! > pp.values[top]! && pp.values[top]! > 0, "compression positive, growing with depth");
    }
  });
});

for (const dim3 of [false, true]) {
  for (const dtype of ["f64", "f32"] as const) {
    test(`PORE_PRESSURE with COMPONENTS p reads in ${dim3 ? 3 : 2}-D, ${dtype}`, () => {
      const raw = Array.from({ length: S_ROWS }, (_, i) => i / 7);
      const values = dtype === "f64" ? Float64Array.from(raw) : Float32Array.from(raw);
      withFile(fieldCopy(`pore_${dim3 ? 3 : 2}d_${dtype}.ladruno`, "PORE_PRESSURE", "p", values, 1, dim3), (_f, p) => {
        const s = p.stage("stage_0");
        assert.equal(s.ndm, dim3 ? 3 : 2);
        assert.ok(!s.refusedFields.some((x) => x.field === "PORE_PRESSURE"), JSON.stringify(s.refusedFields));
        assert.equal(s.fields.find((x) => x.name === "PORE_PRESSURE")!.dtype, dtype);
        const got = [0, 1, 2].flatMap((k) => Array.from(p.readOutput("stage_0", k, "PORE_PRESSURE").values));
        assert.deepEqual(got, Array.from(values));
      });
    });
    for (const comps of ["pw", "p,q", ""]) {
      if (dtype === "f32") continue;
      test(`PORE_PRESSURE with COMPONENTS ${JSON.stringify(comps)} in ${dim3 ? 3 : 2}-D is refused by name (C2-CAT); the stage reads`, () => {
        const ncol = Math.max(1, comps.split(",").length);
        withFile(fieldCopy(`pore_bad_${dim3 ? 3 : 2}d_${comps.length}_${ncol}.ladruno`, "PORE_PRESSURE", comps, zeros(ncol), ncol, dim3), (_f, p) => {
          const s = p.stage("stage_0");
          const why = s.refusedFields.find((x) => x.field === "PORE_PRESSURE");
          assert.ok(why, "PORE_PRESSURE is refused");
          assert.match(why.reason, new RegExp(`PORE_PRESSURE@COMPONENTS = ${JSON.stringify(comps)}; the reserved PORE_PRESSURE is "p" \\(C2-CAT\\)`));
          assert.ok(!s.fields.some((x) => x.name === "PORE_PRESSURE"));
          assert.equal(s.nOutputs, 3);
        });
      });
    }
  }
}

test("COMPONENTS p over a two-column DATA is refused (C2-DATA), as before", () => {
  withFile(fieldCopy("pore_two_columns.ladruno", "PORE_PRESSURE", "p", zeros(2), 2), (_f, p) => {
    const why = p.stage("stage_0").refusedFields.find((x) => x.field === "PORE_PRESSURE");
    assert.match(why!.reason, /PORE_PRESSURE\/DATA has shape \(35, 2\); expected \(S, 1\).*\(C2-DATA\)/);
  });
});

test("NaN in PORE_PRESSURE reads as stored (C2-FINITE stays the validator's check)", () => {
  const values = Float64Array.from({ length: S_ROWS }, (_, i) => (i === 3 ? NaN : i));
  withFile(fieldCopy("pore_nan.ladruno", "PORE_PRESSURE", "p", values, 1), (_f, p) => {
    const got = [0, 1, 2].flatMap((k) => Array.from(p.readOutput("stage_0", k, "PORE_PRESSURE").values));
    assert.deepEqual(got, Array.from(values));
  });
});

test("a file without PORE_PRESSURE reads (the field is optional)", () => {
  withFile(ALL, (_f, p) => {
    assert.ok(!p.stages[0]!.fields.some((x) => x.name === "PORE_PRESSURE"));
    assert.deepEqual(p.stages[0]!.refusedFields, []);
  });
});

for (const [dim3, comps, ok] of [[false, "Ax,Ay", true], [true, "Ax,Ay,Az", true], [false, "Ax,Ay,Az", false], [true, "Ax,Ay", false], [false, "ax,ay", false]] as const) {
  test(`ACCELERATION with COMPONENTS ${comps} in ${dim3 ? 3 : 2}-D ${ok ? "reads" : "is refused (C2-CAT)"}`, () => {
    const ncol = comps.split(",").length;
    withFile(fieldCopy(`acc_${dim3 ? 3 : 2}d_${ncol}_${ok}.ladruno`, "ACCELERATION", comps, zeros(ncol), ncol, dim3), (_f, p) => {
      const s = p.stage("stage_0");
      const why = s.refusedFields.find((x) => x.field === "ACCELERATION");
      if (ok) assert.equal(why, undefined, why?.reason);
      else assert.match(why!.reason, /ACCELERATION@COMPONENTS = .*; the reserved ACCELERATION is .*\(C2-CAT\)/);
    });
  });
}

test("STRESS33 in a 3-D stage is refused (C2-CAT)", () => {
  withFile(fieldCopy("stress33_3d.ladruno", "STRESS33", "sigma33", zeros(1), 1, true), (_f, p) => {
    const why = p.stage("stage_0").refusedFields.find((x) => x.field === "STRESS33");
    assert.match(why!.reason, /the reserved STRESS33 is refused in 3-D \(C2-CAT\)/);
  });
});

for (const field of Object.keys(pinCatalogue())) {
  test(`the reserved ${field} with COMPONENTS q is refused by name (C2-CAT)`, () => {
    const path = fieldCopy(`cat_${field}.ladruno`, field, "q", zeros(1), 1);
    const want = new RegExp(`${field}@COMPONENTS = "q"; the reserved ${field} is .*\\(C2-CAT\\)`);
    if (field === "POSITION") {
      assertRefusedStage(path, want);
      return;
    }
    withFile(path, (_f, p) => {
      const why = p.stage("stage_0").refusedFields.find((x) => x.field === field);
      assert.match(why!.reason, want);
    });
  });
}

for (const [field, comps] of [["PORE_PRESSURE_X", "pw"], ["PORE_PRESSURE_X", "p,q"], ["HEAT", "T"]] as const) {
  test(`the unreserved ${field} with COMPONENTS ${comps} reads as the file spells it`, () => {
    const ncol = comps.split(",").length;
    const values = Float64Array.from({ length: S_ROWS * ncol }, (_, i) => i);
    withFile(fieldCopy(`free_${field}_${ncol}.ladruno`, field, comps, values, ncol), (_f, p) => {
      const s = p.stage("stage_0");
      assert.deepEqual(s.refusedFields, []);
      assert.deepEqual(s.fields.find((x) => x.name === field)!.components, comps.split(","));
      const got = [0, 1, 2].flatMap((k) => Array.from(p.readOutput("stage_0", k, field).values));
      assert.deepEqual(got, Array.from(values));
    });
  });
}

// ADR 0134 Amendment 5: a pick reads one particle's row per output, never an output's arrays.
test("rowOf, readRow, readHistory: a particle's row per output, its values there, and NaN where it is absent", () => {
  withFile(ALL, (_f, p) => {
    const s = p.stages[0]!;
    // output k is rows offsets[k]..offsets[k+1] = [0,12), [12,24), [24,35); particle 11 is gone at output 2
    assert.equal(p.rowOf(s.stageId, 0, 5), 5);
    assert.equal(p.rowOf(s.stageId, 1, 11), 23);
    assert.equal(p.rowOf(s.stageId, 2, 10), 34);
    assert.equal(p.rowOf(s.stageId, 2, 11), -1, "absent from the output");
    assert.equal(p.rowOf(s.stageId, 0, 99), -1, "not in the registry");
    assert.deepEqual(Array.from(p.readRow(s.stageId, "POSITION", 34)), POSITION_2[10]);
    const h = p.readHistory(s.stageId, [10, 11], "POSITION");
    assert.equal(h.nComp, 2);
    for (let k = 0; k < 3; k++) {
      const o = p.readOutput(s.stageId, k, "POSITION");
      for (const [i, id] of [10, 11].entries()) {
        const j = Array.from(o.ids).indexOf(id);
        const got = Array.from(h.values[i]!.subarray(2 * k, 2 * k + 2));
        if (j < 0) assert.ok(got.every(Number.isNaN), `output ${k} particle ${id}: NaN where absent, read ${got}`);
        else assert.deepEqual(got, Array.from(o.values.subarray(2 * j, 2 * j + 2)), `output ${k} particle ${id}`);
      }
    }
    assert.throws(() => p.readHistory(s.stageId, [1], "PRESSURE"), /records no particle field "PRESSURE"/);
    assert.throws(() => p.readRow(s.stageId, "POSITION", 35), /row 35 is outside stage stage_0's 35 committed rows/);
  });
});

test("findRow: the guess when it holds, else a binary search; -1 when the id is not among the rows", () => {
  const col = [2, 3, 5, 8, 13, 21, 34];
  let reads = 0;
  const at = (r: number) => {
    reads++;
    return col[r]!;
  };
  assert.equal(findRow(at, 0, 7, 3, 8), 3);
  assert.equal(reads, 1, "a guess that holds costs one read");
  for (const [i, id] of col.entries()) assert.equal(findRow(at, 0, 7, 0, id), i, `id ${id} from a wrong guess`);
  assert.equal(findRow(at, 0, 7, 9, 21), 5, "a guess past the rows is searched, not read");
  assert.equal(findRow(at, 0, 7, 2, 4), -1);
  assert.equal(findRow(at, 2, 5, 2, 2), -1, "rows outside [a, b) are not this output's");
  assert.equal(findRow(at, 3, 3, 3, 8), -1, "an empty output");
});

// ADR 0134 Amendment 6: the global series of 232a §2.5a, RESULTS/ON_DOMAIN/<name> (minor 5).
function putSeries(dom: h5wasm.Group, name: string, comps: string, data: Float64Array, rows: number, dimension: string | null, opts: { shape?: number[] } = {}): void {
  const g = dom.create_group(name);
  g.create_attribute("DISPLAY_NAME", `${name} display`);
  g.create_attribute("COMPONENTS", comps);
  if (dimension !== null) g.create_attribute("DIMENSION", dimension);
  g.create_attribute("TYPE", new Int32Array([0]), [1]);
  g.create_attribute("DATA_TYPE", new Int32Array([0]), [1]);
  g.create_attribute("PARTITION_REDUCTION", "NONE");
  g.create_dataset({ name: "ID", data: new Int32Array([0]), shape: [1, 1] });
  g.create_dataset({ name: "DATA", data, shape: opts.shape ?? [rows, 1, comps.split(",").length] });
  g.create_dataset({ name: "STEP", data: Int32Array.from({ length: rows }, (_, k) => 10 * k), shape: [rows] });
  g.create_dataset({ name: "TIME", data: Float64Array.from({ length: rows }, (_, k) => 0.5 * k), shape: [rows] });
}

test("ON_DOMAIN series: listed with their components and dimension (absent ≡ dimensionless), read whole; a broken one is refused alone", () => {
  const path = editedCopyOf(ALL, "domain_series.ladruno", (w) => {
    const res = w.get("MODEL_STAGE[1]/RESULTS") as h5wasm.Group;
    const dom = res.create_group("ON_DOMAIN");
    putSeries(dom, "kineticEnergy", "KE", new Float64Array([3, 2, 1]), 3, "F*L");
    putSeries(dom, "contactCounts", "nRows,nPair", new Float64Array([1, 4, 2, 5, 3, 6]), 3, null);
    putSeries(dom, "flat", "a,b", new Float64Array([1, 2, 3, 4, 5, 6]), 3, null, { shape: [3, 2] });
  });
  withFile(path, (_f, p) => {
    const s = p.stages[0]!;
    assert.deepEqual(s.series.map((x) => [x.name, x.components, x.dimension, x.rows]), [["contactCounts", ["nRows", "nPair"], "", 3], ["kineticEnergy", ["KE"], "F*L", 3]]);
    assert.deepEqual(s.refusedSeries.map((x) => x.series), ["flat"]);
    assert.match(s.refusedSeries[0]!.reason, /expected \(T, 1, 2\)/);
    const r = p.readSeries(s.stageId, "contactCounts");
    assert.equal(r.nComp, 2);
    assert.deepEqual(Array.from(r.values), [1, 4, 2, 5, 3, 6]);
    assert.deepEqual(Array.from(r.time), [0, 0.5, 1]);
    assert.deepEqual(Array.from(r.steps), [0, 10, 20]);
    assert.throws(() => p.readSeries(s.stageId, "flat"), /series flat is refused/);
    assert.throws(() => p.readSeries(s.stageId, "momentum"), /records no global series "momentum"/);
  });
  withFile(ALL, (_f, p) => assert.deepEqual(p.stages[0]!.series, [], "a minor-2 file has no series"));
});
