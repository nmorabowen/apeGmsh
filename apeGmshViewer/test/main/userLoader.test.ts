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
//   - a read main posts while this window saves the same file (review finding 2): main.ts's user
//     doors wait on the save (`SaveGate`), so the save lands and the read sees its revision.
//     Without the gate the read reaches the loader inside the save window and either reads the old
//     revision or holds the file as the save replaces it (`held` on Windows): the driver test fails;
//   - a truncated or non-HDF5 file is an `ok: false` answer naming the file, and the loader that
//     answered it serves the next read: no crash.

import assert from "node:assert/strict";
import { execFileSync, fork } from "node:child_process";
import { copyFileSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, test } from "node:test";
import { fileURLToPath } from "node:url";
import * as h5wasm from "h5wasm/node";
import { combinationToken, nodeCombinationDeps, saveCombination, SaveGate, type CombinationH5 } from "../../src/main/combinations.ts";
import { Loader, type LoaderChild } from "../../src/main/loader/client.ts";
import type { LoaderMessage } from "../../src/main/loader/protocol.ts";
import { listDir } from "../../src/main/pairing.ts";
import { openLineage } from "../../src/main/loader/zones.ts";
import { readRevision, readUserResultColumn, readUserSet, type UserH5 } from "../../src/reader/userFile.ts";
import { tree, writeTree } from "../zones/tree.ts";

await h5wasm.ready;
const H5 = h5wasm as unknown as CombinationH5;
const UH5 = h5wasm as unknown as UserH5;
const PROCESS = fileURLToPath(new URL("../../src/main/loader/process.ts", import.meta.url));
const HOLDING = fileURLToPath(new URL("./holdingLoader.ts", import.meta.url));
const DRIVER = fileURLToPath(new URL("./saveReadDriver.ts", import.meta.url));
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
  const deps = nodeCombinationDeps("apeGmshViewer test", listDir, (p) => loader.release(p));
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
  const here = nodeCombinationDeps("apeGmshViewer test", listDir, async () => 0);
  const r = await saveCombination(here, f.target, addEdit(f.file, "never lands"));
  assert.ok(!r.ok && r.reason === "held", JSON.stringify(r));
  const deps = nodeCombinationDeps("apeGmshViewer test", listDir, (p) => loader.release(p));
  const again = await saveCombination(deps, f.target, addEdit(f.file, "lands"));
  assert.ok(again.ok, JSON.stringify(again));
});

test("reads through the gate racing saves: every save lands, a read posted before a save sees the old revision, one posted during it the new", async () => {
  const f = folder();
  const { loader } = loaderOf(PROCESS);
  let revision = seen(await loader.userSet(f.file, f.model, null)).revision;
  const deps = nodeCombinationDeps("apeGmshViewer test", listDir, (p) => loader.release(p));
  const gate = new SaveGate();
  // main.ts's user doors: wait for this window's save of the same file, then read in the loader.
  const read = () => gate.settled(f.file).then(() => loader.userSet(f.file, f.model, null));
  for (let i = 0; i < 4; i++) {
    // Posted to the loader before the save starts: the loader answers it before the release (one queue).
    const before = loader.userSet(f.file, f.model, null);
    const saving = gate.run(f.file, () => saveCombination(deps, f.target, addEdit(f.file, `race ${i}`)));
    const during = [read()];
    await new Promise((res) => setTimeout(res, 0));
    during.push(read());
    const r = await saving;
    assert.ok(r.ok, `save ${i} must land, never held by this window's own read: ${JSON.stringify(r)}`);
    assert.equal(seen(await before).revision, revision);
    revision++;
    for (const d of during) assert.equal(seen(await d).revision, revision, `round ${i}: a read posted inside the save window reads the save's revision`);
  }
});

test("SaveGate: a read of another file never waits; one of the file being saved waits for the save, failed or not; the path compares as the file system does", async () => {
  const gate = new SaveGate();
  const a = join(root, "gate", "a.user.h5");
  const b = join(root, "gate", "b.user.h5");
  let finish!: (v: string) => void;
  let fail!: (e: Error) => void;
  const saving = gate.run(a, () => new Promise<string>((res) => (finish = res)));
  const failing = gate.run(a, () => new Promise<string>((_res, rej) => (fail = rej)));
  let aSettled = false;
  const waitA = gate.settled(process.platform === "win32" ? a.toUpperCase() : a).then(() => (aSettled = true));
  // b is not being saved: it settles at once, while a's saves hang.
  await gate.settled(b);
  await new Promise((res) => setTimeout(res, 10));
  assert.equal(aSettled, false, "a read of the file being saved waits");
  finish("landed");
  assert.equal(await saving, "landed");
  await new Promise((res) => setTimeout(res, 10));
  assert.equal(aSettled, false, "it waits for every save of that file in flight");
  fail(new Error("refused"));
  await assert.rejects(failing, /refused/);
  await waitA;
  assert.equal(aSettled, true);
  await gate.settled(a);
});

test("main.ts's user:read posted inside a combinations:save window waits for the save, which lands, and reads its revision (review finding 2)", () => {
  const f = folder();
  const stdout = execFileSync(process.execPath, [DRIVER, `--file=${f.model}`, "--rounds=4"], { encoding: "utf8", stdio: ["ignore", "pipe", "pipe"], timeout: 120_000 });
  const line = stdout.split(/\r?\n/).find((l) => l.startsWith("SAVE_READ "));
  assert.ok(line, `the driver printed no answer:\n${stdout}`);
  type Read = { ok: boolean; revision: number | null; names: string[] | null; postedWhileSaving?: boolean };
  const out = JSON.parse(line.slice("SAVE_READ ".length)) as { before: Read; rounds: { name: string; saved: { ok: boolean; reason?: string; detail?: string; revision?: number }; reads: Read[]; after: Read }[] };
  assert.ok(out.before.ok && out.before.revision !== null, JSON.stringify(out.before));
  let revision = out.before.revision;
  for (const r of out.rounds) {
    revision++;
    assert.ok(r.saved.ok, `${r.name}: the save lands, never held by a read of this window: ${JSON.stringify(r.saved)}`);
    assert.equal(r.saved.revision, revision);
    assert.ok(r.reads.some((x) => x.postedWhileSaving), `${r.name}: a read was posted inside the save window`);
    for (const x of r.reads) {
      assert.ok(x.ok, JSON.stringify(x));
      assert.equal(x.revision, revision, `${r.name}: a read posted ${x.postedWhileSaving ? "inside" : "after"} the save window reads the save's revision`);
      assert.ok(x.names?.includes(r.name), JSON.stringify(x.names));
    }
    assert.equal(r.after.revision, revision);
  }
  assert.equal(readRevision(UH5, f.file), revision);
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
