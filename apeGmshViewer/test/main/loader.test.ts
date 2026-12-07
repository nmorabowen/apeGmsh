// ADR 0137 D2 (#3058): main opens a model, its zones and a /geometry sibling in the loader
// process, never on the thread that owns the windows.
//
// Two oracles. The client (src/main/loader/client.ts) against a stand-in process: answers
// matched by id, the reader's message passed on unchanged, and a stopped process failing only
// its own reads, with the next read starting a new one. Then main.ts itself, run in a child
// Node process with `electron` stubbed (./loaderDriver.ts), whose `utilityProcess.fork` forks
// the real src/main/loader/process.ts: `model:open` answers as it did in-process (the same
// model with its typed arrays, the same three zones, the same refusal text as `openModel`
// throws), and a loader killed between or during reads costs one refused read, never the app.
// That main imports no model reader at all is `npm run lint`'s rule `model-read-in-loader`
// (test/lint.test.ts plants a violation).

import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { copyFileSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, test } from "node:test";
import { fileURLToPath } from "node:url";
import { openModel } from "../../src/reader/node.ts";
import { Loader, type LoaderChild } from "../../src/main/loader/client.ts";
import type { LoaderMessage, LoaderOps, LoaderReply, LoaderRequest } from "../../src/main/loader/protocol.ts";
import type { StepAnswer, StepRequest } from "../../src/main/results.ts";

const FIX = fileURLToPath(new URL("../../fixtures/", import.meta.url));
const DRIVER = fileURLToPath(new URL("./loaderDriver.ts", import.meta.url));

/**
 * A stand-in process: it records what it is sent and answers or exits when the test says. A request
 * `refuse` names makes its `postMessage` throw, as a port that cannot take it would.
 */
function standIn(refuse: (m: LoaderRequest) => boolean = () => false) {
  const spawned: { sent: LoaderRequest[]; reply(m: LoaderReply): void; event(m: LoaderMessage): void; exit(code: number): void }[] = [];
  const spawn = (): LoaderChild => {
    let onMessage: (m: LoaderMessage) => void = () => undefined;
    let onExit: (code: number) => void = () => undefined;
    const c = { sent: [] as LoaderRequest[], reply: (m: LoaderReply) => onMessage(m), event: (m: LoaderMessage) => onMessage(m), exit: (code: number) => onExit(code) };
    spawned.push(c);
    const postMessage = (m: LoaderRequest) => {
      if (refuse(m)) throw new Error("the stand-in's port refused the request");
      c.sent.push(m);
    };
    return { postMessage, onMessage: (fn) => (onMessage = fn), onExit: (fn) => (onExit = fn) };
  };
  return { spawned, loader: new Loader(spawn) };
}

test("the client starts the process on the first read, keeps it, and matches answers to reads by id", async () => {
  const { spawned, loader } = standIn();
  assert.equal(spawned.length, 0, "no process before a read");
  const a = loader.modelCounts("a.h5");
  const b = loader.geometry("b.geometry.h5");
  assert.equal(spawned.length, 1, "one process for both reads");
  assert.deepEqual(spawned[0]!.sent.map((r) => [r.op, "path" in r ? r.path : null]), [["modelCounts", "a.h5"], ["geometry", "b.geometry.h5"]]);
  const [ra, rb] = spawned[0]!.sent;
  spawned[0]!.reply({ id: rb!.id, ok: true, value: { ok: true, geometry: null, sizeBytes: 1, readMs: 0 } });
  spawned[0]!.reply({ id: ra!.id, ok: true, value: { nodes: 15, elements: 24 } });
  assert.deepEqual(await a, { nodes: 15, elements: 24 });
  assert.deepEqual(await b, { ok: true, geometry: null, sizeBytes: 1, readMs: 0 });
  assert.equal(loader.waiting(), 0);
});

test("a reader's failure rejects with the reader's own message", async () => {
  const { spawned, loader } = standIn();
  const a = loader.model("a.h5");
  spawned[0]!.reply({ id: spawned[0]!.sent[0]!.id, ok: false, error: "the /mesh zone was written by a newer apeGmsh (v9)" });
  await assert.rejects(a, { message: "the /mesh zone was written by a newer apeGmsh (v9)" });
});

test("a process that exits fails only its unanswered reads, and the next read starts a new one", async () => {
  const { spawned, loader } = standIn();
  const model = loader.model("a.h5");
  const geometry = loader.geometry("a.geometry.h5");
  const provenance = loader.provenance("a.h5");
  spawned[0]!.exit(3221225477);
  await assert.rejects(model, { message: "the loader process stopped (exit code 3221225477) before it finished reading" });
  assert.deepEqual(await geometry, { ok: false, error: "the loader process stopped (exit code 3221225477) before it finished reading" }, "geometry answers ok: false, as a reader error does");
  assert.equal((await provenance).ok, false);
  const next = loader.modelCounts("a.h5");
  assert.equal(spawned.length, 2, "the next read starts a new process");
  spawned[1]!.reply({ id: spawned[1]!.sent[0]!.id, ok: true, value: { nodes: 1, elements: 1 } });
  assert.deepEqual(await next, { nodes: 1, elements: 1 });
  // A late answer from the stopped process reaches nobody.
  spawned[0]!.reply({ id: spawned[0]!.sent[0]!.id, ok: true, value: { nodes: 9, elements: 9 } });
  assert.equal(loader.waiting(), 0);
});

test("VR3-a: a reply is typed by the op it answers, and a reply to no waiting read reaches nobody", async () => {
  // The typecheck is the oracle here: a reply's value is its op's (protocol.ts `LoaderReply<V>`).
  const counts: LoaderReply<LoaderOps["modelCounts"]> = { id: 1, ok: true, value: { nodes: 1, elements: 1 } };
  // @ts-expect-error a /geometry answer is not what modelCounts answers
  const geometryAsCounts: LoaderReply<LoaderOps["modelCounts"]> = { id: 1, ok: true, value: { ok: true, geometry: null, sizeBytes: 1, readMs: 0 } };
  // @ts-expect-error a value no op or results call answers
  const late: LoaderReply = { id: 1, ok: true, value: "late" };
  void [counts, geometryAsCounts, late];

  const { spawned, loader } = standIn();
  const a = loader.modelCounts("a.h5");
  const b = loader.geometry("b.geometry.h5");
  const [ra, rb] = spawned[0]!.sent;
  spawned[0]!.reply({ id: ra!.id, ok: true, value: { nodes: 15, elements: 24 } });
  const answered: { nodes: number; elements: number } = await a;
  assert.deepEqual(answered, { nodes: 15, elements: 24 });
  // Op A's reply again, and a reply to an id no read holds: the waiting /geometry read takes neither.
  spawned[0]!.reply({ id: ra!.id, ok: true, value: { nodes: 1, elements: 1 } });
  spawned[0]!.reply({ id: rb!.id + 100, ok: true, value: { nodes: 1, elements: 1 } });
  spawned[0]!.reply({ id: rb!.id + 101, ok: false, error: "not this read's" });
  assert.equal(loader.waiting(), 1, "the /geometry read still waits for its own reply");
  spawned[0]!.reply({ id: rb!.id, ok: true, value: { ok: true, geometry: null, sizeBytes: 2, readMs: 0 } });
  assert.deepEqual(await b, { ok: true, geometry: null, sizeBytes: 2, readMs: 0 });
  assert.equal(loader.waiting(), 0);
});

test("VR3-a: a stopped loader answers every op and every results call as before, with why", async () => {
  const { spawned, loader } = standIn();
  const host = loader.results("window");
  const rejecting = [loader.model("m.h5"), loader.modelCounts("m.h5"), loader.cells("m.h5")];
  const geometry = loader.geometry("m.geometry.h5");
  const provenance = loader.provenance("m.h5");
  const particleSet = loader.particleSet("m.particles.h5");
  const open = host.open("r.ladruno");
  const step = host.readStep({ path: "r.ladruno", stage: "s", step: 0, seq: 1 });
  const hinge = host.readHingeHistory({ path: "r.ladruno", stage: "s", element: 7, seq: 2 });
  const node = host.readNodeHistory({ path: "r.ladruno", stage: "s", node: 3, component: "displacement_x" });
  const range = host.stepRange({ path: "r.ladruno", stage: "s", step: 0, component: "displacement_x" });
  const stepCounts = host.stepCounts();
  const scan = host.scan({ path: "r.ladruno", stage: "s", components: ["x"], magnitude: false, scanId: 3 }, () => undefined);
  const index = host.particleIndex("r.ladruno");
  const output = host.readParticleOutput({ path: "r.ladruno", stage: "s", output: 0, field: null, seq: 4 });
  host.cancelScan(3);
  await new Promise((r) => setImmediate(r));
  assert.equal(spawned.length, 1);
  assert.equal(loader.waiting(), 16, "every read, the cancel included, was sent to the one process");
  spawned[0]!.exit(5);
  const error = "the loader process stopped (exit code 5) before it finished reading";
  // The model reads reject with the reader-style message, as before; main's doors answer it as `ok: false`.
  for (const p of rejecting) await assert.rejects(p, { message: error });
  for (const p of [geometry, provenance, particleSet, open, node, range, index]) assert.deepEqual(await p, { ok: false, error });
  assert.deepEqual(await step, { ok: false, seq: 1, error });
  assert.deepEqual(await hinge, { ok: false, seq: 2, error });
  assert.deepEqual(await output, { ok: false, seq: 4, error });
  assert.deepEqual(await scan, { ok: false, scanId: 3, error });
  assert.equal(await stepCounts, null);
  assert.equal(loader.waiting(), 0);
});

test("VR3-c: a stopped loader answers each new op with why: the user reads and lineage as ok: false, the release and measure reads reject", async () => {
  const { spawned, loader } = standIn();
  const userSet = loader.userSet("s.user.h5", "s.h5", null);
  const userResult = loader.userResult("s.user.h5", "s.h5", null, "footfall", "footfall_ratio");
  const userCase = loader.userCase("s.user.h5", "Ex", "nodes", "DISPLACEMENT");
  const lineage = loader.lineage("s.h5");
  const release = loader.release("s.user.h5");
  const rejecting = [loader.measureReadRow("r.ladruno", "ladruno"), loader.measureMpco("r.mpco", "d"), loader.measureResults("r.results.h5"), loader.measureStep("r.results.h5", "nodal", 0)];
  const close = loader.measureClose("r.results.h5");
  assert.equal(spawned.length, 1);
  assert.deepEqual(
    spawned[0]!.sent.map((r) => (r.op === "results" ? null : [r.op, r.path, r.args])),
    [
      ["userSet", "s.user.h5", ["s.h5", null]],
      ["userResult", "s.user.h5", ["s.h5", null, "footfall", "footfall_ratio"]],
      ["userCase", "s.user.h5", ["Ex", "nodes", "DISPLACEMENT"]],
      ["lineage", "s.h5", []],
      ["release", "s.user.h5", []],
      ["measureReadRow", "r.ladruno", ["ladruno"]],
      ["measureMpco", "r.mpco", ["d"]],
      ["measureResults", "r.results.h5", []],
      ["measureStep", "r.results.h5", ["nodal", 0]],
      ["measureClose", "r.results.h5", []],
    ],
    "each op carries its path and its arguments",
  );
  spawned[0]!.exit(9);
  const error = "the loader process stopped (exit code 9) before it finished reading";
  assert.deepEqual(await userSet, { ok: false, error: `s.user.h5: ${error}` });
  assert.deepEqual(await userResult, { ok: false, reason: "refused", detail: `s.user.h5: ${error}` });
  assert.deepEqual(await userCase, { ok: false, reason: "refused", detail: `s.user.h5: ${error}` });
  assert.deepEqual(await lineage, { ok: false, error });
  // A release that may not have closed the loader's handle refuses the save (main/combinations.ts), never answers 0.
  await assert.rejects(release, { message: error });
  for (const p of rejecting) await assert.rejects(p, { message: error });
  assert.equal(await close, false);
  assert.equal(loader.waiting(), 0);
  // The next read starts a new process.
  const next = loader.userSet("s.user.h5", null, null);
  assert.equal(spawned.length, 2);
  spawned[1]!.reply({ id: spawned[1]!.sent[0]!.id, ok: false, error: "loader: not this one" });
  assert.deepEqual(await next, { ok: false, error: "s.user.h5: loader: not this one" });
});

test("VR3-c: a release with no loader running answers 0 and starts none (nothing holds the file there)", async () => {
  const { spawned, loader } = standIn();
  assert.equal(await loader.release("s.user.h5"), 0);
  assert.equal(spawned.length, 0);
});

// ---------------------------------------------------------------------------
// main.ts, with the real loader process.

const root = mkdtempSync(join(tmpdir(), "agv-loader-"));
after(() => rmSync(root, { recursive: true, force: true }));

function run(which: "good" | "unreadable", dir: string): Record<string, unknown> {
  const stdout = execFileSync(process.execPath, [DRIVER, `--case=${which}`, "--mode=describe", `--file=${join(dir, "s.h5")}`, `--out=${join(dir, "out")}`], {
    encoding: "utf8",
    stdio: ["ignore", "pipe", "pipe"],
    timeout: 60_000,
  });
  const line = stdout.split(/\r?\n/).find((l) => l.startsWith("LOADER "));
  assert.ok(line, `the driver printed no answer:\n${stdout}`);
  return JSON.parse(line.slice("LOADER ".length)) as Record<string, unknown>;
}

type Seen = { ok: boolean; error?: string; nodeIds: string | null; nodes: number | null; blocks: number | null; zones: (boolean | undefined)[] | null };

test("model:open and geometry:open answer through the loader process as they did in-process", async () => {
  const dir = join(root, "good");
  mkdirSync(dir);
  copyFileSync(join(FIX, "bridge_provenance.h5"), join(dir, "s.h5"));
  copyFileSync(join(FIX, "zones.geometry.h5"), join(dir, "s.geometry.h5"));
  const inProcess = await openModel(join(dir, "s.h5"));
  const got = run("good", dir);

  const open = got["open"] as Seen;
  assert.equal(open.ok, true, open.error);
  assert.equal(got["forksAfterOpen"], 1, "model:open forked the loader");
  assert.match(String(got["entry"]), /[\\/]src[\\/]main[\\/]loader[\\/]process\.ts$/);
  assert.equal(open.nodeIds, inProcess.nodeIds.constructor.name, "typed arrays cross the process boundary as typed arrays");
  assert.equal(open.nodes, inProcess.nodeIds.length);
  assert.equal(open.blocks, inProcess.blocks.length);
  assert.deepEqual(open.zones, [true, true, true], "provenance, lineage and stage elements ride with the model");

  const g = got["geometry"] as { ok: boolean; error?: string; drawn: boolean };
  assert.equal(g.ok, true, g.error);
  assert.equal(g.drawn, true, "the /geometry sibling is read");
  assert.equal(got["forksAfterGeometry"], 1, "the loader is kept between reads");
});

test("a loader killed between reads or during one costs that read only: the next read starts another", () => {
  const got = run("good", join(root, "good"));
  assert.equal((got["afterStop"] as Seen).ok, true, (got["afterStop"] as Seen).error);
  assert.equal(got["forksAfterStop"], 2, "the read after the kill forked a new loader");
  const during = got["stoppedDuring"] as Seen;
  assert.equal(during.ok, false, "a read whose loader died is refused");
  assert.match(during.error ?? "", /^the loader process stopped \(exit code -?\d+\) before it finished reading$/);
  assert.equal((got["afterStoppedDuring"] as Seen).ok, true, (got["afterStoppedDuring"] as Seen).error);
  assert.equal(got["forksAtEnd"], 3);
});

test("an unreadable model is refused with the same message openModel throws in-process", async () => {
  const dir = join(root, "unreadable");
  mkdirSync(dir);
  writeFileSync(join(dir, "s.h5"), "this is not an HDF5 file\n");
  const expected = await openModel(join(dir, "s.h5")).then(
    () => assert.fail("precondition: openModel must refuse the file"),
    (err: unknown) => (err instanceof Error ? err.message : String(err)),
  );
  const open = run("unreadable", dir)["open"] as Seen;
  assert.equal(open.ok, false);
  assert.equal(open.error, expected);
});

test("warm() starts the process before the first read, once", async () => {
  const { spawned, loader } = standIn();
  loader.warm();
  loader.warm();
  assert.equal(spawned.length, 1);
  const a = loader.modelCounts("a.h5");
  assert.equal(spawned.length, 1, "the read uses the warm process");
  spawned[0]!.reply({ id: spawned[0]!.sent[0]!.id, ok: true, value: { nodes: 2, elements: 1 } });
  assert.deepEqual(await a, { nodes: 2, elements: 1 });
});

// ---------------------------------------------------------------------------
// The results hosts in the loader (#3058, second slice).

test("a stopped loader's results files are opened again before the next read of them", async () => {
  const { spawned, loader } = standIn();
  const host = loader.results("window");
  const open = host.open("r.ladruno");
  // The stand-in refuses the open: the replay below depends on the open having been asked, not on its answer.
  spawned[0]!.reply({ id: spawned[0]!.sent[0]!.id, ok: true, value: { ok: false, error: "stand-in" } });
  assert.deepEqual(await open, { ok: false, error: "stand-in" });
  spawned[0]!.exit(1);
  const step = host.readStep({ path: "r.ladruno", stage: "s", step: 3, seq: 9 });
  await new Promise((r) => setImmediate(r));
  assert.equal(spawned.length, 2, "the read started a new process");
  const sent = () => spawned[1]!.sent.map((r) => ("call" in r ? `${r.host}:${r.call}` : r.op));
  assert.deepEqual(sent(), ["window:open"], "the open is sent first, and the read waits for it");
  spawned[1]!.reply({ id: spawned[1]!.sent[0]!.id, ok: true, value: { ok: false, error: "stand-in" } });
  await new Promise((r) => setImmediate(r));
  assert.deepEqual(sent(), ["window:open", "window:readStep"]);
  spawned[1]!.reply({ id: spawned[1]!.sent[1]!.id, ok: true, value: { ok: true, seq: 9, stage: "s", step: 3, nodal: {}, gauss: {} } });
  assert.deepEqual(await step, { ok: true, seq: 9, stage: "s", step: 3, nodal: {}, gauss: {} });
});

test("#3202: a read queued behind a replay settles with why when the replaying process stops too", { timeout: 5_000 }, async () => {
  const { spawned, loader } = standIn();
  const host = loader.results("window");
  const open = host.open("r.ladruno");
  spawned[0]!.exit(1);
  assert.equal((await open).ok, false);
  const step = host.readStep({ path: "r.ladruno", stage: "s", step: 3, seq: 9 });
  await new Promise((r) => setImmediate(r));
  assert.equal(spawned.length, 2, "the read started a new process");
  const sent = () => spawned[1]!.sent.map((r) => ("call" in r ? `${r.host}:${r.call}` : r.op));
  assert.deepEqual(sent(), ["window:open"], "the read waits for the replay");
  spawned[1]!.exit(2);
  assert.deepEqual(await step, { ok: false, seq: 9, error: "the loader process stopped (exit code 2) before it finished reading" });
  assert.equal(loader.waiting(), 0);
  // The replay's `done` settles after the exit: give a post that would follow it the tick it needs.
  await new Promise((r) => setImmediate(r));
  assert.deepEqual(sent(), ["window:open"], "the read is never posted to the stopped process");
});

test("#3202: a read whose post throws settles with why and stops waiting, posted at once or queued behind a replay", { timeout: 5_000 }, async () => {
  const { spawned, loader } = standIn((m) => "call" in m && m.call === "readStep");
  const host = loader.results("window");
  const error = "the stand-in's port refused the request";
  // Posted at once: no replay runs.
  assert.deepEqual(await host.readStep({ path: "r.ladruno", stage: "s", step: 1, seq: 1 }), { ok: false, seq: 1, error });
  assert.equal(loader.waiting(), 0, "a read whose post threw waits for nothing");
  // Queued behind a replay: the new process re-opens r.ladruno, then the read's post throws.
  void host.open("r.ladruno");
  spawned[0]!.exit(1);
  const step = host.readStep({ path: "r.ladruno", stage: "s", step: 2, seq: 2 });
  await new Promise((r) => setImmediate(r));
  assert.equal(spawned.length, 2);
  spawned[1]!.reply({ id: spawned[1]!.sent[0]!.id, ok: true, value: { ok: false, error: "stand-in" } });
  assert.deepEqual(await step, { ok: false, seq: 2, error });
  assert.equal(loader.waiting(), 0);
});

test("#3202: a request's answer type is its own op's or call's, so a mismatched op does not typecheck", () => {
  // The typecheck is the oracle: `send` answers what the ask it posts answers, its op's or its call's.
  // Never called; `Loader["send"]` is the private method's own type.
  const typeOnly = (send: Loader["send"], child: LoaderChild, req: StepRequest) => {
    const step: Promise<StepAnswer> = send(child, { call: "readStep", args: [req] }, "window");
    const counts: Promise<LoaderOps["modelCounts"]> = send(child, { op: "modelCounts", path: "a.h5", args: [] });
    // @ts-expect-error an open's answer is not what a step read answers
    const openAsStep: Promise<StepAnswer> = send(child, { call: "open", args: ["r.ladruno"] }, "window");
    // @ts-expect-error a /geometry answer is not what modelCounts answers
    const geometryAsCounts: Promise<LoaderOps["modelCounts"]> = send(child, { op: "geometry", path: "a.geometry.h5", args: [] });
    return [step, counts, openAsStep, geometryAsCounts];
  };
  void typeOnly;
});

test("a closed host is not opened again in a new process, and the other host is", () => {
  const { spawned, loader } = standIn();
  void loader.results("window").open("w.ladruno");
  const compare = loader.results("compare");
  void compare.open("c.ladruno");
  compare.close();
  spawned[0]!.exit(1);
  loader.warm();
  const opens = spawned[1]!.sent.map((r) => ("call" in r ? [r.host, r.call, r.args[0]] : null));
  assert.deepEqual(opens, [["window", "open", "w.ladruno"]]);
});

test("a results read whose loader stopped answers ok: false with why, never rejects", async () => {
  const { spawned, loader } = standIn();
  const host = loader.results("compare");
  const step = host.readStep({ path: "c", stage: "s", step: 0, seq: 4 });
  const scan = host.scan({ path: "c", stage: "s", components: ["x"], magnitude: false, scanId: 5 }, () => undefined);
  const open = host.open("c");
  await new Promise((r) => setImmediate(r));
  spawned[0]!.exit(7);
  const msg = "the loader process stopped (exit code 7) before it finished reading";
  assert.deepEqual(await step, { ok: false, seq: 4, error: msg });
  assert.deepEqual(await scan, { ok: false, scanId: 5, error: msg });
  assert.deepEqual(await open, { ok: false, error: msg });
});

test("a scan's progress reaches its own listener, by host and scan id", async () => {
  const { spawned, loader } = standIn();
  const seen: string[] = [];
  const w = loader.results("window").scan({ path: "w", stage: "s", components: ["x"], magnitude: false, scanId: 1 }, (p) => seen.push(`w${p.done}`));
  const c = loader.results("compare").scan({ path: "c", stage: "s", components: ["x"], magnitude: false, scanId: 1 }, (p) => seen.push(`c${p.done}`));
  await new Promise((r) => setImmediate(r));
  const child = spawned[0]!;
  const fire = (host: "window" | "compare", done: number) => child.event({ event: "scanProgress", host, progress: { scanId: 1, done, total: 9 } });
  fire("window", 2);
  fire("compare", 5);
  fire("window", 4);
  assert.deepEqual(seen, ["w2", "c5", "w4"]);
  for (const r of child.sent) child.reply({ id: r.id, ok: true, value: { ok: true, scanId: 1, min: 0, max: 1, steps: 9, ms: 0 } });
  await Promise.all([w, c]);
  fire("window", 6);
  assert.deepEqual(seen, ["w2", "c5", "w4"], "a finished scan hears nothing more");
});

test("the results doors answer through the loader: open, step, progress, a cancel and a step read mid-scan, a stop mid-scan", () => {
  const dir = join(root, "results");
  mkdirSync(dir);
  copyFileSync(join(FIX, "contour_staged.h5"), join(dir, "s.h5"));
  copyFileSync(join(FIX, "contour_staged.results.h5"), join(dir, "s.results.h5"));
  const stdout = execFileSync(process.execPath, [DRIVER, "--case=results", "--mode=capture", `--file=${join(dir, "s.h5")}`, `--out=${join(dir, "out.png")}`], {
    encoding: "utf8",
    stdio: ["ignore", "pipe", "pipe"],
    timeout: 90_000,
  });
  const line = stdout.split(/\r?\n/).find((l) => l.startsWith("LOADER "));
  assert.ok(line, `the driver printed no answer:\n${stdout}`);
  type Said = { ok: boolean; error?: string; stages?: number; nodal?: string[]; cancelled?: boolean };
  const got = JSON.parse(line.slice("LOADER ".length)) as Record<string, unknown>;
  const said = (k: string) => got[k] as Said;
  assert.equal(said("open").ok, true, said("open").error);
  assert.equal(said("open").stages, 3);
  assert.equal(said("step").ok, true, said("step").error);
  assert.deepEqual(said("step").nodal, ["displacement_x", "displacement_y", "displacement_z"]);
  assert.deepEqual(said("cancelled"), { ok: false, error: "cancelled", cancelled: true }, "the cancel reached the running scan");
  const progress = got["progress"] as { scanId: number; done: number; total: number }[];
  assert.ok(progress.length >= 1 && progress.every((p) => p.scanId === 7 && p.total === 4), JSON.stringify(progress));
  assert.equal(said("stepDuringScan").ok, true, "a step read is served while a scan runs");
  assert.equal(said("stoppedScan").ok, false);
  assert.match(said("stoppedScan").error ?? "", /^the loader process stopped \(exit code -?\d+\) before it finished reading$/);
  assert.equal(said("stepAfterStop").ok, true, `the file is opened again in the new loader: ${said("stepAfterStop").error}`);
  assert.equal(got["newForks"], 1);
});

test("the first open starts the process and sends that one open, not a replay of it too", () => {
  const { spawned, loader } = standIn();
  void loader.results("window").open("r.ladruno");
  assert.equal(spawned.length, 1);
  assert.deepEqual(spawned[0]!.sent.map((r) => ("call" in r ? `${r.host}:${r.call}` : r.op)), ["window:open"]);
});

// ---------------------------------------------------------------------------
// ADR 0137 D4 stage 1 (#3057): main's memory status for a model load, with an injected reading.

type Status = { path: string; phase: string; cells: number | null; estimateMB: number | null; availableMB: number; commitHeadroomMB: number | null; reasons: string[] };

function runMemory(dir: string, freeMb: number, commitMb: number): { open: Seen; memory: Status[] } {
  const stdout = execFileSync(process.execPath, [DRIVER, "--case=memory", "--mode=view", `--file=${join(dir, "s.h5")}`, `--free-mb=${freeMb}`, `--commit-mb=${commitMb}`], {
    encoding: "utf8",
    stdio: ["ignore", "pipe", "pipe"],
    timeout: 60_000,
  });
  const line = stdout.split(/\r?\n/).find((l) => l.startsWith("LOADER "));
  assert.ok(line, `the driver printed no answer:\n${stdout}`);
  return JSON.parse(line.slice("LOADER ".length)) as { open: Seen; memory: Status[] };
}

test("view mode: a model opened with little memory sends the page its memory status before and after the read, and still opens", async () => {
  const dir = join(root, "memory");
  mkdirSync(dir);
  copyFileSync(join(FIX, "bridge_provenance.h5"), join(dir, "s.h5"));
  const model = await openModel(join(dir, "s.h5"));
  const cells = model.blocks.reduce((n, b) => n + b.ids.length, 0);
  const got = runMemory(dir, 1500, 3000);
  assert.equal(got.open.ok, true, `the warning never refuses: ${got.open.error}`);
  const phases = got.memory.map((m) => m.phase);
  assert.equal(phases[0], "before");
  assert.equal(phases.at(-1), "after");
  for (const m of got.memory) {
    assert.equal(m.path, join(dir, "s.h5"));
    assert.equal(m.cells, cells, "the cell count from the dataset shapes is the model's");
    assert.equal(m.availableMB, 1500);
    // Electron reports commit headroom only on Windows (src/main/memory.ts).
    assert.equal(m.commitHeadroomMB, process.platform === "win32" ? 3000 : null);
    assert.deepEqual(m.reasons, ["1.5 GB of RAM is available, under 2.0 GB"]);
  }
});

test("view mode: a model opened with memory to spare sends a status with no reason", () => {
  const got = runMemory(join(root, "memory"), 16_000, 60_000);
  assert.equal(got.open.ok, true);
  assert.ok(got.memory.length >= 2);
  assert.ok(got.memory.every((m) => m.reasons.length === 0), JSON.stringify(got.memory));
});

test("an agent mode (describe) sends no memory status: a still never carries the warning", () => {
  const got = run("good", join(root, "good"));
  assert.equal(got["memorySent"], 0);
});

// ---------------------------------------------------------------------------
// Review finding 9 (2026-11-24): a request the loader does not serve is answered, never left hanging.

test("the loader answers an unknown call, an unknown op or a bad host with why; a message with no id gets nothing", async () => {
  const { fork } = await import("node:child_process");
  const entry = fileURLToPath(new URL("../../src/main/loader/process.ts", import.meta.url));
  const child = fork(entry, [], { serialization: "advanced", execArgv: [], stdio: ["ignore", "inherit", "inherit", "ipc"] });
  const replies: unknown[] = [];
  child.on("message", (m) => replies.push(m));
  try {
    child.send({ id: 1, op: "results", host: "window", call: "deleteEverything", args: [] });
    child.send({ id: 2, op: "formatDisk", path: "C:/x" });
    child.send({ id: 3, op: "results", host: "elsewhere", call: "close", args: [] });
    child.send({ op: "results", host: "window", call: "close", args: [] });
    child.send({ id: 4, op: "results", host: "window", call: "stepCounts", args: [] });
    const t = Date.now();
    while (replies.length < 4 && Date.now() - t < 20_000) await new Promise((r) => setTimeout(r, 20));
    await new Promise((r) => setTimeout(r, 200));
    assert.deepEqual(replies, [
      { id: 1, ok: false, error: 'loader: the loader has no results call "deleteEverything"' },
      { id: 2, ok: false, error: 'loader: the loader has no op "formatDisk"' },
      { id: 3, ok: false, error: 'loader: no results host "elsewhere"' },
      { id: 4, ok: true, value: { hits: 0, reads: 0 } },
    ]);
  } finally {
    child.kill();
  }
});
