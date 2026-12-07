// #3133: `/opensees/decls/tags`, indexed (src/model/tagRuns.ts). The oracle is
// the scan it replaces, `tags.find((t) => t.kind === kind && tag >= t.first &&
// tag < t.first + t.count)`, asked the same questions of the same tables,
// including malformed ones whose runs overlap.

import assert from "node:assert/strict";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import * as h5wasm from "h5wasm/node";
import { elementsOfDecl, runOfTag } from "../src/model/tagRuns.ts";
import type { DeclTagRun } from "../src/model/types.ts";
import { NEUTRAL_TARGET, OPENSEES_TARGET, readModel, SchemaError, type H5Module } from "../src/reader/read.ts";

const scan = (tags: readonly DeclTagRun[], kind: string, tag: number) => tags.find((t) => t.kind === kind && tag >= t.first && tag < t.first + t.count);

/** A deterministic generator, so a failure names a reproducible table. */
function rng(seed: number): () => number {
  let x = seed >>> 0 || 1;
  return () => {
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    return (x >>> 0) / 2 ** 32;
  };
}

function table(seed: number, overlapping: boolean): DeclTagRun[] {
  const r = rng(seed);
  const kinds = ["element", "uniaxialMaterial", "node", "pattern"];
  const next = new Map(kinds.map((k) => [k, 1]));
  const tags: DeclTagRun[] = [];
  for (let i = 0; i < 200; i++) {
    const kind = kinds[Math.floor(r() * kinds.length)]!;
    const count = Math.floor(r() * 6);
    // A well-formed allocator hands out disjoint runs in any order; an overlapping table reuses tags.
    const first = overlapping ? 1 + Math.floor(r() * 60) : next.get(kind)! + Math.floor(r() * 3);
    if (!overlapping) next.set(kind, first + count);
    tags.push({ kind, first, count, decl: Math.floor(r() * 40) });
  }
  // Listed in no particular order, as a file may list them.
  return overlapping ? tags : tags.sort(() => r() - 0.5);
}

test("#3133: runOfTag answers as the scan does, on well-formed and overlapping tables", () => {
  for (let seed = 1; seed <= 40; seed++) {
    for (const overlapping of [false, true]) {
      const tags = table(seed, overlapping);
      for (const kind of ["element", "uniaxialMaterial", "node", "pattern", "section"]) {
        for (let tag = -2; tag < 400; tag++) {
          assert.equal(runOfTag(tags, kind, tag), scan(tags, kind, tag), `seed ${seed}${overlapping ? " (overlapping)" : ""}: ${kind} ${tag}`);
        }
      }
    }
  }
});

test("#3133: elementsOfDecl sums a declaration's element runs, and nothing of other kinds", () => {
  const tags: DeclTagRun[] = [
    { kind: "element", first: 1, count: 10, decl: 3 },
    { kind: "uniaxialMaterial", first: 1, count: 99, decl: 3 },
    { kind: "element", first: 40, count: 5, decl: 3 },
    { kind: "element", first: 11, count: 7, decl: 4 },
  ];
  assert.equal(elementsOfDecl(tags, 3), 15);
  assert.equal(elementsOfDecl(tags, 4), 7);
  assert.equal(elementsOfDecl(tags, 5), 0);
});

test("#3133: 40 000 single-tag runs answer 40 000 questions without a scan per question", () => {
  const n = 20_000;
  const tags: DeclTagRun[] = [];
  for (let i = 0; i < n; i++) tags.push({ kind: "element", first: 1 + i, count: 1, decl: i }, { kind: "uniaxialMaterial", first: 1 + i, count: 1, decl: n + i });
  const t0 = performance.now();
  for (let i = 0; i < n; i++) {
    assert.equal(runOfTag(tags, "uniaxialMaterial", 1 + i)!.decl, n + i);
    assert.equal(elementsOfDecl(tags, i), 1);
  }
  const ms = performance.now() - t0;
  // An index answers in tens of ms; the scan took seconds here (20k x 40k). The bound leaves room for a slow runner.
  assert.ok(ms < 2_000, `${ms.toFixed(0)} ms for ${n} lookups`);
});

// #3319: the reader refuses a `decls/tags` run, or a `decl_params/*_ref` index
// run, whose `first` is not a finite integer or whose `count` is not a finite
// non-negative integer, naming the dataset and row; before, the value reached
// runOfTag's search and the run arithmetic. The oracle is the Python writer
// (src/apeGmsh/opensees/emitter/_h5_decls.py): it writes both columns as int64,
// `tags` from the runs `set_declarations` holds to an int `first` and an int
// `count >= 1`, each `*_ref` with `first = len(keys so far)` and `count = len(refs)`.

await h5wasm.ready;
const dir = mkdtempSync(join(tmpdir(), "agv-tagruns-"));
interface Runs {
  first: BigInt64Array | Float64Array;
  count: BigInt64Array | Float64Array;
}
const ints = (...v: number[]) => new BigInt64Array(v.map(BigInt));
const floats = (...v: number[]) => new Float64Array(v);

/**
 * A model whose `/opensees` holds one element declaration, one tag run per row
 * of `tags` and one decl_params row per row of `sectionRef` (every row naming
 * that declaration; the other two `*_ref` columns empty).
 */
function modelWith(name: string, tags: Runs, sectionRef: Runs): string {
  const nT = tags.first.length, nP = sectionRef.first.length;
  const rep = <T>(v: T, n: number): T[] => Array.from({ length: n }, () => v);
  const path = join(dir, name);
  const f = new h5wasm.File(path, "w");
  const meta = f.create_group("meta");
  meta.create_attribute("neutral_schema_version", `${NEUTRAL_TARGET.major}.${NEUTRAL_TARGET.minor}.0`);
  meta.create_attribute("opensees_schema_version", `${OPENSEES_TARGET.major}.${OPENSEES_TARGET.minor}.0`);
  const nodes = f.create_group("nodes");
  nodes.create_dataset({ name: "ids", data: ints(1, 2) });
  nodes.create_dataset({ name: "coords", data: floats(0, 0, 0, 1, 0, 0), shape: [2, 3] });
  const ops = f.create_group("opensees");
  const d = ops.create_group("decls");
  d.create_dataset({ name: "key", data: ["e1"] });
  d.create_dataset({ name: "family", data: ["element"] });
  d.create_dataset({ name: "name", data: ["beam"] });
  d.create_dataset({ name: "synth", data: new Int8Array([0]) });
  d.create_group("rows");
  const t = d.create_group("tags");
  t.create_dataset({ name: "kind", data: rep("element", nT) });
  t.create_dataset({ name: "first", data: tags.first });
  t.create_dataset({ name: "count", data: tags.count });
  t.create_dataset({ name: "decl", data: ints(...rep(0, nT)) });
  const p = ops.create_group("decl_params");
  p.create_dataset({ name: "decl", data: ints(...rep(0, nP)) });
  p.create_dataset({ name: "type", data: rep("Beam", nP) });
  p.create_dataset({ name: "params", data: rep("{}", nP) });
  p.create_dataset({ name: "params_names", data: rep("", nP) });
  for (const col of ["transf_ref", "integration_ref", "section_ref"]) {
    const run = col === "section_ref" ? sectionRef : { first: ints(...rep(0, nP)), count: ints(...rep(0, nP)) };
    const r = p.create_group(col);
    r.create_dataset({ name: "first", data: run.first });
    r.create_dataset({ name: "count", data: run.count });
    r.create_dataset({ name: "key", data: ["e1"] });
  }
  f.close();
  return path;
}

const readDecls = (p: string) => readModel(h5wasm as unknown as H5Module, p, 0).opensees!.definitions.decls!;
const good: Runs = { first: ints(1), count: ints(2) };
const noRef: Runs = { first: ints(0), count: ints(0) };

test("#3319: the fixture with well-formed runs reads, so each refusal below is its one bad cell", () => {
  const decls = readDecls(modelWith("good.h5", good, { first: ints(0), count: ints(1) }));
  assert.deepEqual(decls.tags, [{ kind: "element", first: 1, count: 2, decl: 0 }]);
  assert.equal(decls.records[0]!.params.length, 1);
  // A negative `first` is a tag (an int), not an index: the tag table reads it.
  assert.deepEqual(readDecls(modelWith("negative_first.h5", { first: ints(-3), count: ints(1) }, noRef)).tags[0]!.first, -3);
});

const refusals: [string, Runs, Runs, string][] = [
  ["tags first = 1.5", { first: floats(1.5), count: ints(2) }, noRef, "/opensees/decls/tags/first[0] is 1.5, not an integer"],
  ["tags first = NaN", { first: floats(NaN), count: ints(2) }, noRef, "/opensees/decls/tags/first[0] is NaN, not an integer"],
  ["tags first = Infinity", { first: floats(Infinity), count: ints(2) }, noRef, "/opensees/decls/tags/first[0] is Infinity, not an integer"],
  ["tags count = -1", { first: ints(1), count: ints(-1) }, noRef, "/opensees/decls/tags/count[0] is -1, not a non-negative integer"],
  ["tags count = 0.5", { first: ints(1), count: floats(0.5) }, noRef, "/opensees/decls/tags/count[0] is 0.5, not a non-negative integer"],
  ["tags count = NaN", { first: ints(1), count: floats(NaN) }, noRef, "/opensees/decls/tags/count[0] is NaN, not a non-negative integer"],
  ["section_ref first = 0.5", good, { first: floats(0.5), count: ints(0) }, "/opensees/decl_params/section_ref/first[0] is 0.5, not an integer"],
  ["section_ref first = NaN", good, { first: floats(NaN), count: ints(0) }, "/opensees/decl_params/section_ref/first[0] is NaN, not an integer"],
  ["section_ref count = -1", good, { first: ints(1), count: ints(-1) }, "/opensees/decl_params/section_ref/count[0] is -1, not a non-negative integer"],
  // Two rows, the bad cell in row 1 behind a good row 0: a check of the wrong row reads these files silently.
  ["tags row 1 first = 1.5", { first: floats(1, 1.5), count: ints(2, 2) }, noRef, "/opensees/decls/tags/first[1] is 1.5, not an integer"],
  ["tags row 1 count = -1", { first: ints(1, 5), count: ints(2, -1) }, noRef, "/opensees/decls/tags/count[1] is -1, not a non-negative integer"],
  ["section_ref row 1 first = 0.5", good, { first: floats(0, 0.5), count: ints(1, 0) }, "/opensees/decl_params/section_ref/first[1] is 0.5, not an integer"],
  ["section_ref row 1 count = -1", good, { first: ints(0, 1), count: ints(1, -1) }, "/opensees/decl_params/section_ref/count[1] is -1, not a non-negative integer"],
];
for (const [label, tags, sectionRef, message] of refusals) {
  test(`#3319: ${label} is refused, naming the dataset and row`, () => {
    const p = modelWith(`${label.replace(/[^a-z0-9]+/gi, "_")}.h5`, tags, sectionRef);
    assert.throws(() => readDecls(p), (e: unknown) => e instanceof SchemaError && e.message === message);
  });
}
