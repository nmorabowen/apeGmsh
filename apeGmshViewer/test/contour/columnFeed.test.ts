// VR3-d (#3189, plan R4): one ColumnFeed serves the User Combination, the user
// result and the variants' difference (renderer/contour.ts), and the bridge is
// called only in the effects (effects.ts), which now hold the user-file feed
// that renderer/app.ts ran. The three feeds were near-copies that disagreed: a
// fetch that threw at once was a failed read in the user-result feed and
// escaped `check()` in the combination feed and the difference.
//
// The oracles are the feed's own rule, stated per damage case of the card, on
// the committed fixtures the feeds' own tests use (vu7b: a `.user.h5` with
// User Combinations; vu16: the plate's footfall user result; vu10: the
// Uncracked/Cracked variant pair): a fetch that throws at once and one that
// rejects are the same failed read of every feed; of two reads in flight only
// the latest is applied, whatever order they answer in; an answer for a step,
// or a file, no longer shown is dropped; a missing door is the named error it
// was. The user-file feed's late answer for another set is dropped (#2737 F1).

import assert from "node:assert/strict";
import { readdirSync } from "node:fs";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import * as h5wasm from "h5wasm/node";
import { Effects, userCombinationColumn, type Bridge } from "../../src/effects.ts";
import { compareStagesOf, ResultsHost } from "../../src/main/results.ts";
import type { ResultsH5 } from "../../src/reader/results.ts";
import { readUserFile, readUserResultColumn, readUserSet, type UserH5 } from "../../src/reader/userFile.ts";
import { readCaseValues } from "../../src/reader/userSpectra.ts";
import { CombinationFeed, differenceHeld, UserResultFeed, userResultHeld, VariantRunner, type CombinationFetch, type StepValues, type UserResultFetch, type VariantDoor } from "../../src/renderer/contour.ts";
import { BlobStore } from "../../src/state/blobs.ts";
import { initialState, reduce, userEventOf } from "../../src/state/reduce.ts";
import { combinationRequestOf, differencePlanOf, userResultRequestOf } from "../../src/state/selectors.ts";
import { Store } from "../../src/state/store.ts";
import type { CompareIn, Event, MeshInfo, State, VariantsIn } from "../../src/state/types.ts";
import { harness, until } from "./harness.ts";

await h5wasm.ready;
const H5 = h5wasm as unknown as UserH5;
const fixture = (p: string) => fileURLToPath(new URL(`../fixtures/${p}`, import.meta.url));
const list = (d: string) => readdirSync(d);
const why = (e: unknown) => (e instanceof Error ? e.message : String(e));
/** The module holders, read through a call (a direct read after the test empties one narrows it to null). */
const heldUser = () => userResultHeld.current;
const heldDifference = () => differenceHeld.current;

/** A gate a fetch waits on, opened by the test. */
function gate(): { wait: Promise<void>; open: () => void } {
  let open!: () => void;
  const wait = new Promise<void>((r) => (open = r));
  return { wait, open };
}

/** A store over `reduce`, starting from `s` (as test/state/combination.test.ts builds it). */
function storeOf(s: State): Store {
  let state = s;
  const listeners: ((n: State, p: State) => void)[] = [];
  return {
    get: () => state,
    dispatch: (e: Event) => {
      const prev = state;
      const next = reduce(prev, e);
      if (next === prev) return;
      state = next;
      for (const l of listeners) l(next, prev);
    },
    subscribe: (l: (n: State, p: State) => void) => {
      listeners.push(l);
      return () => listeners.splice(listeners.indexOf(l), 1);
    },
  } as unknown as Store;
}

// ---- the User Combination: vu7b's `.user.h5` -------------------------------------

const USER = fixture("vu7b/sanramon_case.user.h5");

/** The fixture read as the app reads it, over an empty mesh, showing combination `name` as a contour. */
function combinationState(name = "CQC Ex"): State {
  const read = readUserSet(H5, USER, null, null, list);
  assert.ok(read.ok, read.ok ? "" : read.error);
  const current = { ...read, staleness: { ...read.staleness, combinations: [], zones: { ...read.staleness.zones, spectra: { stale: false, reason: "" } } } };
  const blobs = new BlobStore();
  const mesh = { vertexNodes: { tri: blobs.put("tri", new Float64Array()), line: blobs.put("line", new Float64Array()) } } as unknown as MeshInfo;
  let s = reduce(reduce({ ...initialState, mesh }, { type: "userOpened", path: USER }), userEventOf(USER, current));
  s = reduce(reduce(s, { type: "setPhase", at: { kind: "combination", name } }), { type: "setColourBy", by: "contour" });
  assert.notEqual(combinationRequestOf(s), null, "precondition: the state asks for a combination column");
  return s;
}

/** main's `user:readCase` on the fixture, without Electron (test/state/combination.test.ts). */
const readCase: CombinationFetch = (req) =>
  userCombinationColumn({ readUserCase: async (r) => readCaseValues(H5, r.path, readUserFile(H5, r.path, null).spectra, r.case, r.target, r.label) }, req);

// ---- the user result: vu16's plate ----------------------------------------------

const PLATE = fixture("vu16/plate.h5");
const PLATE_USER = fixture("vu16/plate.user.h5");
const RATIO = "footfall_ratio";

/** The plate opened, its user file read, and footfall's `component` picked in the Contour card. */
async function plate(component = RATIO) {
  const h = harness();
  if (!(await h.effects.open(PLATE))) throw new Error(`plate did not load: ${h.store.get().artifacts.model?.error}`);
  h.store.dispatch({ type: "userOpened", path: PLATE_USER });
  h.store.dispatch(userEventOf(PLATE_USER, readUserSet(H5, PLATE_USER, PLATE, null, list)));
  h.store.dispatch({ type: "setColourBy", by: "contour" });
  h.store.dispatch({ type: "setContourField", field: "footfall", component, source: "user" });
  assert.notEqual(userResultRequestOf(h.store.get()), null, "precondition: the state asks for a user-result column");
  return h;
}

/** main's `user:readResult` on the plate, without Electron (test/state/userResult.test.ts). */
const readResult: UserResultFetch = async (req) => readUserResultColumn(H5, req.path, PLATE, null, list, req.name, req.component);

// ---- the difference: vu10's variant pair -----------------------------------------

const VU10 = (p: string) => fixture(`vu10/${p}`);
const UNCRACKED = { model: VU10("plate_uncracked.h5"), results: VU10("plate_uncracked.ladruno") };
const CRACKED = VU10("cracked/plate_cracked.ladruno");
const LAST = 2;
const STUDY: VariantsIn = {
  manifest: VU10("study.variants.json"),
  version: "1.0.0",
  newer: null,
  rows: [
    { index: 0, label: "Uncracked", path: "plate_uncracked.h5", params: { "Ie/Ig": 1 } },
    { index: 1, label: "Cracked", path: "cracked/plate_cracked.h5", params: { "Ie/Ig": 0.35 } },
  ],
  refused: [],
  active: 0,
  compare: null,
};

/**
 * The window set open, the compare set open behind a VariantDoor over a second
 * results host (test/variants/difference.test.ts), the contour on Uy at the
 * last step and the difference on. `readStep` stands in for main's
 * `compare:readStep` (default: the host's answer); `frozen`, while set, is the
 * window step the runner sees (as the effects hold one until the next step is
 * read). The runner is driven by `check()` alone once the compare set is open.
 */
async function difference(readStep?: (real: VariantDoor["readCompareStep"]) => VariantDoor["readCompareStep"]) {
  const h = harness();
  if (!(await h.effects.open(UNCRACKED.model))) throw new Error("the window model did not load");
  if (!(await h.effects.openResults(UNCRACKED.results))) throw new Error("the window results did not load");
  const host = new ResultsHost(h5wasm as unknown as ResultsH5, h5wasm.ready, { idleMs: 50 });
  const real: VariantDoor["readCompareStep"] = async (req) => {
    const r = host.readStep({ ...req, path: CRACKED });
    return r.ok ? { ok: true, seq: r.seq, nodal: r.nodal } : { ok: false, seq: r.seq, error: r.error };
  };
  const door: VariantDoor = {
    variantsSwitch: async () => ({ ok: false, reason: "not in this test" }),
    variantsCompare: async (index, label) => {
      const a = await host.open(CRACKED);
      if (!a.ok) return { ok: false, reason: a.error };
      const compare: CompareIn = { index, label, results: CRACKED, femHash: a.meta.lineage?.femHash ?? null, stages: compareStagesOf(a.meta) };
      return { ok: true, compare, nodeIds: a.nodeIds };
    },
    compareClose: async () => host.close(),
    readCompareStep: readStep ? readStep(real) : real,
    compareModel: async () => ({ ok: false, slot: null, reason: "not in this test" }),
    compareUserRead: async () => ({ slot: null, path: null, read: { ok: false, error: "not in this test" } }),
    compareUserReadResult: async () => ({ slot: null, read: { ok: false, reason: "refused", detail: "not in this test" } }),
  };
  const view = { frozen: null as StepValues | null };
  const runner = new VariantRunner(h.store, h.blobs, door, () => view.frozen ?? h.effects.currentStep());
  const off = runner.start();
  h.store.dispatch({ type: "variantsRead", study: STUDY });
  h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 0, step: 0 } });
  h.store.dispatch({ type: "setResultStep", step: LAST });
  h.store.dispatch({ type: "setColourBy", by: "contour" });
  h.store.dispatch({ type: "setContourField", field: "DISPLACEMENT", component: "DISPLACEMENT/Uy" });
  h.store.dispatch({ type: "variantCompare", row: { index: 1, label: "Cracked" } });
  await until(() => h.store.get().variants.compare?.status === "open", "the compare set");
  await until(() => h.effects.currentStep()?.step === LAST, "the window's last step");
  // The runner answers check() alone from here, so each test says when a read starts.
  off();
  await Promise.all(runner.check());
  differenceHeld.current = null;
  h.store.dispatch({ type: "setDifference", on: true });
  const key = () => {
    const p = differencePlanOf(h.store.get());
    if (!p?.ok) throw new Error(`the difference is refused: ${p ? p.reason : "off"}`);
    return p.key;
  };
  return { h, runner, view, key };
}

// ---- a fetch that throws, at once or later ----------------------------------------

test("a fetch that throws at once is the failed read of every feed, never an escape from check()", async () => {
  const boom = () => {
    throw new Error("this build's bridge has no door");
  };
  // The User Combination: before VR3-d, check() threw here and the read stayed `loading`.
  const store = storeOf(combinationState());
  const feed = new CombinationFeed(store, boom);
  let started: Promise<void> | null = null;
  assert.doesNotThrow(() => (started = feed.check()), "check() starts a read and never throws the fetch's error");
  await started;
  assert.deepEqual(store.get().combination, { key: combinationRequestOf(store.get())!.key, status: "failed", error: "this build's bridge has no door" });
  assert.equal(feed.held, null, "nothing is held");
  // The user result.
  const u = await plate();
  await new UserResultFeed(u.store, boom).check();
  assert.deepEqual(u.store.get().userResult, { key: userResultRequestOf(u.store.get())!.key, status: "failed", error: "this build's bridge has no door" });
  // The difference: before VR3-d, readCompareStep's throw escaped check().
  const d = await difference(() => boom);
  let running: Promise<void>[] = [];
  assert.doesNotThrow(() => (running = d.runner.check()), "check() starts a read and never throws the door's error");
  await Promise.all(running);
  assert.deepEqual(d.h.store.get().variants.read, { key: d.key(), status: "refused", reason: "this build's bridge has no door" });
  assert.equal(differenceHeld.current, null);
});

test("a fetch that rejects is the same failed read, and no rejection is left unhandled", async () => {
  const unhandled: unknown[] = [];
  const onUnhandled = (e: unknown) => unhandled.push(e);
  process.on("unhandledRejection", onUnhandled);
  try {
    const reject = async () => {
      throw new Error("the door rejected");
    };
    // Each feed follows its store (start), as the app runs it: the read check() starts is never awaited there.
    const store = storeOf(combinationState());
    const offC = new CombinationFeed(store, reject).start();
    await until(() => store.get().combination?.status === "failed", "the combination's failed read");
    assert.deepEqual(store.get().combination, { key: combinationRequestOf(store.get())!.key, status: "failed", error: "the door rejected" });
    offC();
    const u = await plate();
    const offU = new UserResultFeed(u.store, reject).start();
    await until(() => u.store.get().userResult?.status === "failed", "the user result's failed read");
    assert.deepEqual(u.store.get().userResult, { key: userResultRequestOf(u.store.get())!.key, status: "failed", error: "the door rejected" });
    offU();
    const d = await difference(() => reject);
    const offD = d.runner.start();
    await until(() => d.h.store.get().variants.read?.status === "refused", "the difference's refusal");
    assert.deepEqual(d.h.store.get().variants.read, { key: d.key(), status: "refused", reason: "the door rejected" });
    offD();
    await new Promise((r) => setTimeout(r, 10));
    assert.deepEqual(unhandled.map(why), [], "no rejection escaped a feed");
  } finally {
    process.off("unhandledRejection", onUnhandled);
  }
});

// ---- two reads in flight, a step change, a reload ---------------------------------

test("two reads in flight answering out of order: only the latest asked is applied and held", async () => {
  const u = await plate(RATIO);
  const gates = new Map([RATIO, "footfall_ap"].map((c) => [c, gate()]));
  const feed = new UserResultFeed(u.store, async (req) => {
    await gates.get(req.component)!.wait;
    return readResult(req);
  });
  userResultHeld.current = null;
  const first = feed.check()!;
  u.store.dispatch({ type: "setContourField", field: "footfall", component: "footfall_ap", source: "user" });
  const latest = userResultRequestOf(u.store.get())!.key;
  const second = feed.check()!;
  gates.get("footfall_ap")!.open();
  await second;
  gates.get(RATIO)!.open();
  await first;
  const r = u.store.get().userResult;
  assert.ok(r?.status === "ready" && r.key === latest, JSON.stringify(r));
  const held = heldUser();
  assert.equal(held?.key, latest, "the earlier read, answering last, did not replace the latest column");
  const want = readUserResultColumn(H5, PLATE_USER, PLATE, null, list, "footfall", "footfall_ap");
  assert.ok(want.ok);
  assert.deepEqual([...held!.values], [...want.value.values], "the column is the latest read's, value for value");
});

test("a step change while the difference's read is pending drops its answer; the new step's is applied", async () => {
  const g = gate();
  const d = await difference((real) => async (req) => {
    if (req.step === LAST) await g.wait;
    return real(req);
  });
  const stale = d.key();
  const pending = d.runner.check();
  assert.equal(d.h.store.get().variants.read?.status, "loading");
  // Another step: the effects still hold the last one until they read it, so the runner sees no window step for it.
  d.view.frozen = d.h.effects.currentStep();
  d.h.store.dispatch({ type: "setResultStep", step: LAST - 1 });
  await Promise.all(d.runner.check());
  g.open();
  await Promise.all(pending);
  assert.equal(heldDifference(), null, "the answer for the step left was dropped, never held under its old key");
  assert.deepEqual(d.h.store.get().variants.read, { key: stale, status: "loading" }, "the store never took it either");
  // The window's step arrives: the difference of the new step is read and held.
  d.view.frozen = null;
  await until(() => d.h.effects.currentStep()?.step === LAST - 1, "the window's new step");
  await Promise.all(d.runner.check());
  const fresh = d.key();
  assert.notEqual(fresh, stale);
  const r = d.h.store.get().variants.read;
  assert.ok(r?.status === "ready" && r.key === fresh, JSON.stringify(r));
  assert.equal(heldDifference()?.key, fresh);
});

test("a re-read of the user file while the combination's read is in flight drops its answer", async () => {
  const g = gate();
  const store = storeOf(combinationState());
  const feed = new CombinationFeed(store, async (req) => {
    await g.wait;
    return readCase(req);
  });
  const pending = feed.check()!;
  assert.equal(store.get().combination?.status, "loading");
  // The file is read again (a reload, or a change on disk): nothing is asked until it is.
  store.dispatch({ type: "userOpened", path: USER });
  assert.equal(combinationRequestOf(store.get()), null);
  assert.equal(feed.check(), null);
  g.open();
  await pending;
  assert.equal(feed.held, null, "the answer for the file before the re-read is dropped");
  assert.equal(store.get().combination, null);
});

// ---- names, and missing doors -------------------------------------------------------

test("an answer the reader refuses by name is the feed's refusal, with the name", async () => {
  const u = await plate();
  // The state cannot pick an unknown component (the reducer refuses it); the door's refusal by name reaches the legend as it is.
  await new UserResultFeed(u.store, (req) => readResult({ ...req, component: "x" })).check();
  const r = u.store.get().userResult;
  assert.ok(r?.status === "refused", JSON.stringify(r));
  assert.equal(r.detail, "user result 'footfall' has no component 'x'; its components are footfall_ap, footfall_ratio, footfall_fdom");
});

/** A bridge with the page doors only, plus `extra`. */
function bridgeWith(extra: Partial<Bridge>): Bridge {
  return {
    config: async () => ({ mode: "view", file: null, t0: 0, appReadyMs: 0, configMs: 0, pick: null }),
    openModel: async () => ({ ok: false, error: "not in this test" }),
    pathForFile: () => "",
    metrics: async () => ({ mainMB: 0, rendererMB: 0, gpuProcessMB: 0, gpuDevices: [] }),
    measureDone: async () => undefined,
    captureStill: async () => null,
    captureDone: async () => undefined,
    fail: async () => undefined,
    ...extra,
  };
}

test("the variant doors absent (an older preload): the same named error app.ts raised", async () => {
  const effects = new Effects(new Store(), new BlobStore(), bridgeWith({}));
  const named = "apeGmshViewer: the preload has no variant doors (variants, onVariants, variantsSwitch, variantsCompare, readCompareStep, compareClose)";
  assert.throws(() => effects.variantDoor(), { message: named });
  await assert.rejects(effects.followStudy(), { message: named });
});

test("the user-file feed in the effects: a missing door is named, and a late answer for the set before is dropped (#2737 F1)", async () => {
  // No `user:read` door: the read is a failed one with the reason, never a throw.
  const bareStore = new Store();
  const bare = new Effects(bareStore, new BlobStore(), bridgeWith({}));
  await bare.user.read({ path: USER, model: null, results: null, known: true });
  assert.deepEqual(bareStore.get().user, { status: "failed", path: USER, error: "user:read failed: this build's bridge has no readUser (main's user:read)" });
  assert.throws(() => bare.followUser(), /^Error: followUser: this build's bridge has no onOpen or onFileChanged$/);
  // Two sets in turn; the first set's file answers last.
  const gates = new Map([USER, PLATE_USER].map((p) => [p, gate()]));
  let open!: Parameters<NonNullable<Bridge["onOpen"]>>[0];
  const set = (user: string) => ({ model: null, geometry: null, results: null, user, workspace: null, particles: null });
  const store = new Store();
  const effects = new Effects(store, new BlobStore(), bridgeWith({
    onOpen: (cb) => ((open = cb), () => undefined),
    onFileChanged: () => () => undefined,
    readUser: async (req) => {
      await gates.get(req.path)!.wait;
      return readUserSet(H5, req.path, req.model, req.results, list);
    },
  }));
  effects.followUser();
  open(set(USER));
  assert.deepEqual(store.get().user, { status: "reading", path: USER });
  open(set(PLATE_USER));
  assert.deepEqual(store.get().user, { status: "reading", path: PLATE_USER });
  gates.get(PLATE_USER)!.open();
  await until(() => store.get().user?.status === "ready", "the second set's user file");
  gates.get(USER)!.open();
  await new Promise((r) => setTimeout(r, 10));
  const user = store.get().user;
  assert.ok(user?.status === "ready" && user.path === PLATE_USER, `the first set's late answer replaced the second's: ${JSON.stringify(user?.path)}`);
  effects.dispose();
});
