// VR3-c (#3188): main reads the `.user.h5`, a model's /meta/lineage and the measure harness's
// files only through the loader process (ADR 0137 D2; plan D2: the reads move, the writes stay).
//
// Oracles:
//   - parity: each new op, answered by a real loader process (src/main/loader/process.ts forked
//     as a plain Node child, as the door tests fork it), equals the reader run in this process,
//     as main ran it before: the same index, the same refusal text;
//   - the damage case of the card: a `.user.h5` replaced by a combination save while the loader
//     holds it open. The save releases the loader's handle (`Loader.release`, main/combinations.ts
//     rule 2) and lands, and the next read through the loader sees the new revision. Reverted
//     (the release reaching only this process), Windows refuses the replace (`held`), and on any
//     platform the loader still holds the handle afterwards: both fail the first test below;
//   - a truncated or non-HDF5 file is an `ok: false` answer naming the file, and the loader that
//     answered it serves the next read: no crash.

import assert from "node:assert/strict";
import { fork } from "node:child_process";
import { copyFileSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, test } from "node:test";
import { fileURLToPath } from "node:url";
import * as h5wasm from "h5wasm/node";
import { combinationToken, nodeCombinationDeps, saveCombination, type CombinationH5 } from "../../src/main/combinations.ts";
import { Loader, type LoaderChild } from "../../src/main/loader/client.ts";
import type { LoaderMessage } from "../../src/main/loader/protocol.ts";
import { listDir } from "../../src/main/pairing.ts";
import { openLineage } from "../../src/main/zones.ts";
import { readRevision, readUserResultColumn, readUserSet, type UserH5 } from "../../src/reader/userFile.ts";
import { tree, writeTree } from "../zones/tree.ts";

await h5wasm.ready;
const H5 = h5wasm as unknown as CombinationH5;
const UH5 = h5wasm as unknown as UserH5;
const PROCESS = fileURLToPath(new URL("../../src/main/loader/process.ts", import.meta.url));
const HOLDING = fileURLToPath(new URL("./holdingLoader.ts", import.meta.url));
const VU9B = (p: string) => fileURLToPath(new URL(`../fixtures/vu9b/${p}`, import.meta.url));
const VU16 = (p: string) => fileURLToPath(new URL(`../fixtures/vu16/${p}`, import.meta.url));
const SANRAMON = fileURLToPath(new URL("../fixtures/vu7b/sanramon_case.user.h5", import.meta.url));
const FIX = (p: string) => fileURLToPath(new URL(`../../fixtures/${p}`, import.meta.url));

const root = mkdtempSync(join(tmpdir(), "vr3c-loader-"));
const children: { kill(): boolean }[] = [];
after(() => {
  for (const c of children) c.kill();
  rmSync(root, { recursive: true, force: true });
});

/** A loader whose process is `entry` forked as a Node child, as test/main/electronStub.ts forks it; and how many it started. */
function loaderOf(entry: string, args: string[] = []): { loader: Loader; forks: () => number } {
  let n = 0;
  const spawn = (): LoaderChild => {
    n++;
    const child = fork(entry, args, { serialization: "advanced", execArgv: [], stdio: ["ignore", "inherit", "inherit", "ipc"] });
    children.push(child);
    return {
      postMessage: (m) => void child.send(m),
      onMessage: (fn) => void child.on("message", (m) => fn(m as LoaderMessage)),
      onExit: (fn) => void child.once("exit", (code) => fn(code ?? -1)),
    };
  };
  return { loader: new Loader(spawn), forks: () => n };
}

let n = 0;
/** A folder holding a copy of the plate and Python's user file of it (the VU9b save fixtures). */
function folder() {
  const dir = join(root, `f${n++}`);
  mkdirSync(dir);
  copyFileSync(VU9B("plate.h5"), join(dir, "plate.h5"));
  copyFileSync(VU9B("plate.user.h5"), join(dir, "plate.user.h5"));
  const file = join(dir, "plate.user.h5");
  return { dir, file, model: join(dir, "plate.h5"), target: { user: file, model: join(dir, "plate.h5"), results: null } };
}

const ROW = { name: "SRSS Ex modes 1-2", rule: "srss", envelope: "", fraction: null, damping: null, terms: [1, 2].map((k) => ({ kind: "spectrum", source: "Ex (synthetic)", step: -1, mode: k, factor: 1 })) };
const addEdit = (file: string, name: string) => ({ op: "add", row: { ...ROW, name }, expect: combinationToken(file, readRevision(UH5, file)) });

/** The revision and combination names of a read through the loader, which must have answered `ok: true`. */
function seen(read: Awaited<ReturnType<Loader["userSet"]>>): { revision: number; names: string[] } {
  assert.ok(read.ok, JSON.stringify(read));
  const c = read.user.combinations;
  assert.ok(c.ok, JSON.stringify(c));
  return { revision: read.user.revision, names: c.value.rows.map((r) => r.name) };
}

// ---------------------------------------------------------------------------
// The card's damage case: a save while the loader holds the `.user.h5` open.

test("a combination save releases the loader's handle on the .user.h5, lands, and the next read through the loader sees the new revision", async () => {
  const f = folder();
  const { loader } = loaderOf(HOLDING, [`--hold=${f.file}`]);
  const before = seen(await loader.userSet(f.file, f.model, null));
  const deps = nodeCombinationDeps(H5, h5wasm.ready, "apeGmshViewer test", listDir, (p) => loader.release(p));
  const r = await saveCombination(deps, f.target, addEdit(f.file, "saved over a held handle"));
  assert.ok(r.ok, `the save must land: ${JSON.stringify(r)}`);
  const now = seen(await loader.userSet(f.file, f.model, null));
  assert.equal(now.revision, before.revision + 1, "the loader reads the file the save put in place");
  assert.ok(now.names.includes("saved over a held handle"), JSON.stringify(now.names));
  assert.equal(await loader.release(f.file), 0, "the save closed the loader's handle; it holds none now");
});

test("Windows: a save whose release does not reach the loader is refused held while the loader holds the file (why the release op exists)", { skip: process.platform !== "win32" && "only Windows refuses to replace a file another process holds open" }, async () => {
  const f = folder();
  const { loader } = loaderOf(HOLDING, [`--hold=${f.file}`]);
  seen(await loader.userSet(f.file, f.model, null));
  const here = nodeCombinationDeps(H5, h5wasm.ready, "apeGmshViewer test", listDir, async () => 0);
  const r = await saveCombination(here, f.target, addEdit(f.file, "never lands"));
  assert.ok(!r.ok && r.reason === "held", JSON.stringify(r));
  const deps = nodeCombinationDeps(H5, h5wasm.ready, "apeGmshViewer test", listDir, (p) => loader.release(p));
  const again = await saveCombination(deps, f.target, addEdit(f.file, "lands"));
  assert.ok(again.ok, JSON.stringify(again));
});

test("a read through the loader racing saves sees the old or the new revision, never a torn file", async () => {
  const f = folder();
  const { loader } = loaderOf(PROCESS);
  const start = seen(await loader.userSet(f.file, f.model, null)).revision;
  const deps = nodeCombinationDeps(H5, h5wasm.ready, "apeGmshViewer test", listDir, (p) => loader.release(p));
  const reads: Promise<Awaited<ReturnType<Loader["userSet"]>>>[] = [];
  for (let i = 0; i < 4; i++) {
    reads.push(loader.userSet(f.file, f.model, null));
    const r = await saveCombination(deps, f.target, addEdit(f.file, `race ${i}`));
    // A read the loader serves between the release and the replace may hold the file at that instant: `held`, nothing replaced.
    assert.ok(r.ok || r.reason === "held", JSON.stringify(r));
    reads.push(loader.userSet(f.file, f.model, null));
  }
  const end = readRevision(UH5, f.file);
  for (const read of await Promise.all(reads)) {
    const s = seen(read);
    assert.ok(s.revision >= start && s.revision <= end, `revision ${s.revision} outside ${start}..${end}`);
  }
});

// ---------------------------------------------------------------------------
// Parity: each op answers as the reader answered in main.

test("userSet, userResult and userCase answer through the loader as the readers answer in this process", async () => {
  const { loader, forks } = loaderOf(PROCESS);
  const clone = <T>(v: T): T => structuredClone(v);
  const model = VU16("w3_bay.h5");
  const user = VU16("w3_bay.user.h5");
  assert.deepEqual(await loader.userSet(user, model, null), clone(readUserSet(UH5, user, model, null, listDir)));
  const col = await loader.userResult(user, model, null, "footfall", "footfall_ratio");
  assert.equal(col.ok, true, JSON.stringify(col));
  assert.deepEqual(col, clone(readUserResultColumn(UH5, user, model, null, listDir, "footfall", "footfall_ratio")));
  // A result the file does not hold: the reader's refusal, by name.
  assert.deepEqual(await loader.userResult(SANRAMON, null, null, "footfall", "footfall_ratio"), clone(readUserResultColumn(UH5, SANRAMON, null, null, listDir, "footfall", "footfall_ratio")));
  const kase = await loader.userCase(SANRAMON, "NEC-15 Ex (synthetic nodal)", "nodes", "DISPLACEMENT");
  assert.equal(kase.ok, true, JSON.stringify(kase));
  const missingCase = await loader.userCase(SANRAMON, "no such case", "nodes", "DISPLACEMENT");
  assert.equal(missingCase.ok, false);
  assert.equal(forks(), 1, "one loader served every read");
});

test("no .user.h5 beside the set answers as before: the reader's 'no such file', never a crash", async () => {
  const { loader } = loaderOf(PROCESS);
  const missing = join(root, "absent", "s.user.h5");
  const read = await loader.userSet(missing, null, null);
  assert.deepEqual(read, readUserSet(UH5, missing, null, null, listDir));
  assert.deepEqual(read, { ok: false, error: `no such file: ${missing}` });
  const kase = await loader.userCase(missing, "Ex", "nodes", "DISPLACEMENT");
  assert.deepEqual(kase, { ok: false, reason: "refused", detail: `${missing}: no such file: ${missing}` });
});

test("a truncated or non-HDF5 file is ok: false naming the file, and the same loader serves the next read", async () => {
  const { loader, forks } = loaderOf(PROCESS);
  const dir = join(root, "bad");
  mkdirSync(dir);
  const text = join(dir, "s.user.h5");
  writeFileSync(text, "this is not an HDF5 file\n");
  const cut = join(dir, "t.user.h5");
  writeFileSync(cut, (await import("node:fs")).readFileSync(SANRAMON).subarray(0, 512));
  for (const path of [text, cut]) {
    const read = await loader.userSet(path, null, null);
    assert.equal(read.ok, false);
    assert.ok(!read.ok && read.error.includes(path), `the refusal names ${path}: ${JSON.stringify(read)}`);
    const kase = await loader.userCase(path, "Ex", "nodes", "DISPLACEMENT");
    assert.ok(!kase.ok && kase.detail.includes(path), JSON.stringify(kase));
    const col = await loader.userResult(path, null, null, "footfall", "footfall_ratio");
    assert.ok(!col.ok && col.detail.includes(path), JSON.stringify(col));
    const lin = await loader.lineage(path);
    assert.equal(lin.ok, false);
  }
  assert.equal(seen(await loader.userSet(SANRAMON, null, null)).revision >= 0, true);
  assert.equal(forks(), 1, "no read crashed the loader");
});

test("lineage answers as openLineage in this process: stamped, a group without the hashes, and no /meta at all", async () => {
  const { loader } = loaderOf(PROCESS);
  const dir = join(root, "lineage");
  mkdirSync(dir);
  const noMeta = join(dir, "nometa.h5");
  writeTree(h5wasm, noMeta, tree({ attrs: { note: "no /meta" }, other: tree({ attrs: { a: "b" } }) }));
  const noLineage = join(dir, "nolineage.h5");
  writeTree(h5wasm, noLineage, tree({ meta: tree({ attrs: { kind: "model" } }) }));
  const noHash = join(dir, "nohash.h5");
  writeTree(h5wasm, noHash, tree({ meta: tree({ lineage: tree({ attrs: { results_hash: "abc" } }) }) }));
  for (const path of [FIX("bridge_provenance.h5"), noMeta, noLineage, noHash]) assert.deepEqual(await loader.lineage(path), await openLineage(path), path);
  assert.deepEqual(await loader.lineage(noMeta), { ok: true, lineage: null });
  assert.deepEqual(await loader.lineage(noLineage), { ok: true, lineage: null });
  assert.deepEqual(await loader.lineage(noHash), { ok: true, lineage: { femHash: null, modelHash: null, resultsHash: "abc" } });
});

// ---------------------------------------------------------------------------
// The measure harness's reads, timed in the loader (main/modes/measure.ts prints them).

test("the measure reads answer from the loader: a read row, a native results scrub, an .mpco dataset, and an unreadable file's open error", async () => {
  const { loader } = loaderOf(PROCESS);
  const row = await loader.measureReadRow(FIX("contour_staged.results.h5"), "native");
  assert.ok(!("skip" in row), JSON.stringify(row));
  assert.equal(row.file, FIX("contour_staged.results.h5"));
  assert.deepEqual(row.components, ["displacement_x", "displacement_y", "displacement_z"]);
  assert.ok(row.indexMs >= 0 && row.stepColdMs >= 0 && row.stepWarmMs >= 0 && row.layout.length > 0, JSON.stringify(row));

  const results = FIX("elem_solid.results.h5");
  const read = await loader.measureResults(results);
  assert.equal(read.file, results);
  assert.ok(read.steps > 0 && read.nodes > 0 && read.elements > 0, JSON.stringify(read));
  const step = await loader.measureStep(results, "nodal", 0);
  assert.equal(step.values.length, read.nodalStep.components.length);
  assert.ok(step.values.every((v) => v instanceof Float64Array && v.length === read.nodes));
  const gauss = await loader.measureStep(results, "gauss", read.mid);
  assert.equal(gauss.values.length, 1);
  assert.equal(await loader.measureClose(results), true);
  await assert.rejects(loader.measureStep(results, "nodal", 0), /is not the file measureResults holds open/);
  assert.equal(await loader.measureClose(results), false, "nothing is held after the close");

  const mpco = await loader.measureMpco(FIX("contour_staged.h5"), "nodes/ids");
  assert.ok("dataset" in mpco, JSON.stringify(mpco));
  assert.equal(mpco.bytes > 0, true);
  const bad = join(root, "bad.mpco");
  writeFileSync(bad, "not HDF5");
  const refused = await loader.measureMpco(bad, "nodes/ids");
  assert.ok("openError" in refused && refused.file === bad, JSON.stringify(refused));
  await assert.rejects(loader.measureReadRow(bad, "native"), (err: Error) => err.message.length > 0);
});
