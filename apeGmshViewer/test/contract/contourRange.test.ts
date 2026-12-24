// ADR 0145 D5 (S9d): the contour's step range and history scan are Jobs
// (src/effects/contour.ts). The properties test/contract/effects.test.ts holds for the
// element join and stepRead.test.ts for the step read, on the range and the scan,
// through the real Effects over a reader whose answers the test holds:
//
// (a) path independence: after A -> B -> A settles (field, component, step, stage,
//     units, the colour-map and range controls, the Gauss topology), the range's and
//     the scan's state equals a fresh store and fresh effects that went straight to A;
// (b) latest wins: under every completion order of 2-3 held scans (and held step
//     reads, which the range is measured on), only the latest request lands;
// (c) a persistent failure ends `failed` with its reason and nothing is left
//     "running" at quiescence;
// (d) A fails once, B is asked and never lands, then A equals a fresh run at A;
// (e) declared reads: both specs' key and run read only the store paths they declare,
//     and each `invalidatedBy` path is a replacement that asks afresh;
// (f) no unrelated gesture measures or scans again; a scan that finished is not run
//     again for a field picked, left and picked again.
//
// The ratchets are in effects.test.ts. The oracles are the state and what the
// effects serve; nothing here reads a private field of the effects.

import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import { test } from "node:test";
import type { Bridge } from "../../src/effects.ts";
import { contourView } from "../../src/state/selectors.ts";
import type { BlobRef, Event, State } from "../../src/state/types.ts";
import { harness, opened, tick, until } from "../contour/harness.ts";

const fx = (name: string) => fileURLToPath(new URL(`../../fixtures/${name}`, import.meta.url));
const STAGED = [fx("contour_staged.h5"), fx("contour_staged.results.h5")] as const;
const SOLID = [fx("elem_solid.h5"), fx("elem_solid.results.h5")] as const;
const QUAD = [fx("ladruno_quad2d.h5"), fx("ladruno_quad2d.ladruno")] as const;

type H = ReturnType<typeof harness>;
type ScanReq = Parameters<H["host"]["scan"]>[0];
type ScanAnswer = Awaited<ReturnType<H["host"]["scan"]>>;
type StepReq = Parameters<H["host"]["readStep"]>[0];
type StepAnswer = Awaited<ReturnType<H["host"]["readStep"]>>;

const dispatchAll = (h: H, es: readonly Event[]) => es.forEach((e) => h.store.dispatch(e));
const nodal = (comp: string): Event => ({ type: "setContourField", field: "displacement", component: comp, source: "nodal" });
const elem = (comp: string, field = "stress"): Event => ({ type: "setContourField", field, component: comp, source: "element" });
const at = (stage: number, step: number): Event => ({ type: "setPhase", at: { kind: "results", stage, step } });
const goto = (step: number): Event => ({ type: "setResultStep", step });
const range = (r: "step" | "history"): Event => ({ type: "setContourRange", range: r });

async function flush() {
  for (let i = 0; i < 8; i++) await tick();
}

/** The files opened in a fresh store and fresh effects, at results stage 0 step 0, coloured by contour at the step's range (the store starts at the history). */
async function open(files: readonly [string, string], events: readonly Event[] = []): Promise<H> {
  const h = await opened(...files);
  dispatchAll(h, [at(0, 0), { type: "setColourBy", by: "contour" }, range("step"), ...events]);
  return h;
}

/** Whether something the contour waits on is still out: a step read, the step's range, or the scan of a history range. */
function busy(h: H): boolean {
  const s = h.store.get();
  if (s.resultStep?.status === "loading") return true;
  const v = contourView(s);
  if (v.state !== "ready" && v.state !== "element") return false;
  if (s.phase.at?.kind === "results" && s.resultStep?.status === "ready" && !v.stepMeasured && v.stepFailed === null) return true;
  return s.contour.range === "history" && !(s.contour.scan?.key === v.keys.scan && s.contour.scan.status !== "running");
}

/** Quiescence: nothing loading, nothing running for the view shown, and every queued landing landed. */
async function quiesce(h: H): Promise<void> {
  for (let round = 0; round < 3; round++) {
    await until(() => !busy(h), "the contour's range and scan to settle").catch((e: Error) => {
      const s = h.store.get();
      throw new Error(`${e.message}: step ${JSON.stringify(s.resultStep)}, range ${JSON.stringify(s.contour.stepRange)}, scan ${JSON.stringify(s.contour.scan)}`);
    });
    await flush();
  }
}

/** What the range and the scan say, as the legend and the caps read them. */
function observed(s: State) {
  const v = contourView(s);
  const m = v.state === "ready" || v.state === "element" ? { stepMeasured: v.stepMeasured, stepFailed: v.stepFailed, clim: { min: v.clim.min, max: v.clim.max } } : null;
  return { state: v.state, view: m, stepRange: s.contour.stepRange, scan: s.contour.scan, resultStep: s.resultStep };
}

/** `walk` on fresh effects, then straight to its last state on other fresh effects; both settled. */
async function pathVsFresh(files: readonly [string, string], pre: readonly Event[], walk: (h: H) => Promise<void>, fresh: (h: H) => Promise<void> | void) {
  const a = await open(files, pre);
  const b = await open(files, pre);
  try {
    await walk(a);
    await quiesce(a);
    await fresh(b);
    await quiesce(b);
    return { path: observed(a.store.get()), fresh: observed(b.store.get()) };
  } finally {
    a.effects.dispose();
    b.effects.dispose();
  }
}

/** Hold every scan main is asked for: the test answers each when it chooses (really, or with a failure). */
function holdingScans(h: H) {
  const real = h.host.scan.bind(h.host);
  const held: { req: ScanReq; answer: (a?: ScanAnswer) => void }[] = [];
  h.host.scan = ((req: ScanReq, progress: never, opts: never) => new Promise<ScanAnswer>((resolve) => held.push({ req, answer: (a) => resolve(a ?? real(req, progress, opts)) }))) as typeof h.host.scan;
  return held;
}

/** Every scan answered at once from the real reader unless `fault.now` says how it fails. */
function faultingScans(h: H) {
  const fault: { now: ((req: ScanReq) => ScanAnswer | Promise<ScanAnswer>) | null } = { now: null };
  const real = h.host.scan.bind(h.host);
  h.host.scan = ((req: ScanReq, progress: never, opts: never) => (fault.now ? (fault.now(req) as Promise<ScanAnswer>) : real(req, progress, opts))) as typeof h.host.scan;
  return fault;
}

/** Hold every step read. */
function holdingSteps(h: H) {
  const real = h.host.readStep.bind(h.host);
  const held: { req: StepReq; answer: (a?: StepAnswer) => void }[] = [];
  h.host.readStep = ((req: StepReq) => new Promise<StepAnswer>((resolve) => held.push({ req, answer: (a) => resolve(a ?? real(req)) }))) as unknown as typeof h.host.readStep;
  return held;
}

/** Every ordering of `xs`. */
function permutations<T>(xs: readonly T[]): T[][] {
  if (xs.length <= 1) return [[...xs]];
  return xs.flatMap((x, i) => permutations([...xs.slice(0, i), ...xs.slice(i + 1)]).map((p) => [x, ...p]));
}

/** The records of `contour.stepRange` and `contour.scan` the store held, in order. */
function recorded(h: H) {
  const seen = { ranges: [] as NonNullable<State["contour"]["stepRange"]>[], scans: [] as NonNullable<State["contour"]["scan"]>[] };
  h.store.subscribe((s, prev) => {
    if (s.contour.stepRange !== prev.contour.stepRange && s.contour.stepRange) seen.ranges.push(s.contour.stepRange);
    if (s.contour.scan !== prev.contour.scan && s.contour.scan) seen.scans.push(s.contour.scan);
  });
  return seen;
}

// ---- (a) path independence ------------------------------------------------------------------

test("(a) nodal displacement_x -> displacement_y -> displacement_x equals a fresh run at x, in the step range and in the history", async () => {
  for (const r of ["step", "history"] as const) {
    const res = await pathVsFresh(
      STAGED,
      [nodal("displacement_x"), range(r)],
      async (h) => {
        await quiesce(h);
        h.store.dispatch(nodal("displacement_y"));
        await quiesce(h);
        h.store.dispatch(nodal("displacement_x"));
      },
      () => undefined,
    );
    assert.equal(res.fresh.view?.stepMeasured, true, `the fresh run measures the step (${r})`);
    if (r === "history") assert.equal(res.fresh.scan?.status, "done");
    assert.deepEqual(res.path, res.fresh, r);
  }
});

test("(a) step 0 -> 2 -> 0 equals a fresh run at step 0, in the step range and in the history", async () => {
  for (const r of ["step", "history"] as const) {
    const res = await pathVsFresh(
      STAGED,
      [nodal("displacement_x"), range(r)],
      async (h) => {
        await quiesce(h);
        h.store.dispatch(goto(2));
        await quiesce(h);
        h.store.dispatch(goto(0));
      },
      () => undefined,
    );
    assert.equal(res.fresh.view?.stepMeasured, true);
    assert.deepEqual(res.path, res.fresh, r);
  }
});

test("(a) stage 0 -> stage 1 -> stage 0 equals a fresh run at stage 0 (the one entry holds stage 1), in the step range and in the history", async () => {
  for (const r of ["step", "history"] as const) {
    const res = await pathVsFresh(
      STAGED,
      [nodal("displacement_x"), range(r)],
      async (h) => {
        await quiesce(h);
        h.store.dispatch(at(1, 1));
        await quiesce(h);
        h.store.dispatch(at(0, 0));
      },
      () => undefined,
    );
    assert.equal(res.fresh.view?.stepMeasured, true);
    assert.deepEqual(res.path, res.fresh, r);
  }
});

test("(a) the colour map, the levels, the units and the range mode: A -> B -> A equals a fresh run at A, and measures nothing again", async () => {
  const res = await pathVsFresh(
    STAGED,
    [nodal("displacement_x"), range("step")],
    async (h) => {
      await quiesce(h);
      const seen = recorded(h);
      // B: another colour map, banded, other units, the history range, then a fixed range; A again: step range, the first colours.
      dispatchAll(h, [{ type: "setContourCmap", cmap: "jet" }, { type: "setContourLevels", levels: 6 }, { type: "setContourUnits", source: "kN_m_s", target: "tf_m_s" }]);
      await quiesce(h);
      assert.equal(seen.ranges.length, 0, "a colour map, levels and units are no new measure of the step");
      dispatchAll(h, [range("history")]);
      await quiesce(h);
      dispatchAll(h, [{ type: "setContourRange", range: "fixed", fixed: { min: -1, max: 1 } }]);
      await quiesce(h);
      dispatchAll(h, [range("step"), { type: "setContourCmap", cmap: "viridis" }, { type: "setContourLevels", levels: 0 }, { type: "setContourUnits", source: null, target: "as_stored" }]);
    },
    () => undefined,
  );
  assert.equal(res.fresh.view?.stepMeasured, true);
  assert.equal(res.fresh.scan, null, "a fresh store at the step range has no scan");
  assert.deepEqual(res.path, res.fresh);
});

test("(a) element stress_xx -> stress_yy -> stress_xx, and the Gauss topology cell -> node -> cell, equal a fresh run at A", async () => {
  const comp = await pathVsFresh(
    SOLID,
    [elem("stress_xx"), range("history")],
    async (h) => {
      await quiesce(h);
      h.store.dispatch(elem("stress_yy"));
      await quiesce(h);
      h.store.dispatch(elem("stress_xx"));
    },
    () => undefined,
  );
  assert.equal(comp.fresh.state, "element");
  assert.equal(comp.fresh.view?.stepMeasured, true);
  assert.equal(comp.fresh.scan?.status, "done");
  assert.deepEqual(comp.path, comp.fresh, "component");
  const topo = await pathVsFresh(
    SOLID,
    [elem("stress_xx"), range("history")],
    async (h) => {
      await quiesce(h);
      h.store.dispatch({ type: "setContourGauss", mode: "node" });
      await quiesce(h);
      h.store.dispatch({ type: "setContourGauss", mode: "cell" });
    },
    () => undefined,
  );
  assert.equal(topo.fresh.state, "element");
  assert.deepEqual(topo.path, topo.fresh, "topology");
});

test("(a) a derived scalar's history (scanned here, step by step): von_mises_stress -> von_mises_strain -> von_mises_stress equals a fresh run", async () => {
  const res = await pathVsFresh(
    QUAD,
    [{ type: "setPhase", at: { kind: "results", stage: 0, step: 1 } }, elem("von_mises_stress"), range("history")],
    async (h) => {
      await quiesce(h);
      h.store.dispatch(elem("von_mises_strain", "strain"));
      await quiesce(h);
      h.store.dispatch(elem("von_mises_stress"));
    },
    () => undefined,
  );
  assert.equal(res.fresh.state, "element");
  assert.equal(res.fresh.scan?.status, "done");
  assert.deepEqual(res.path, res.fresh);
});

// ---- (b) latest wins ------------------------------------------------------------------------

for (const comps of [
  ["displacement_x", "displacement_y"],
  ["displacement_x", "displacement_y", "displacement_z"],
  ["displacement_x", "displacement_y", "displacement_x"],
]) {
  const latest = comps.at(-1)!;
  for (const order of permutations(comps.map((_, i) => i))) {
    test(`(b) latest wins: history scans asked ${comps.map((c) => c.slice(-1)).join(" -> ")}, answered in order ${order.join(",")}`, async () => {
      const h = await open(STAGED, [range("history")]);
      try {
        const held = holdingScans(h);
        const seen = recorded(h);
        for (const c of comps) {
          h.store.dispatch(nodal(c));
          await flush();
        }
        // A scan asked again after another is cancelled in main, so it runs afresh: one scan per ask.
        assert.equal(held.length, comps.length, `one scan per ask: ${JSON.stringify(held.map((x) => x.req.components))}`);
        for (const i of order) {
          held[i]?.answer();
          await flush();
        }
        await quiesce(h);
        const s = h.store.get();
        const key = (contourView(s) as { keys: { scan: string } }).keys.scan;
        assert.equal(s.contour.scan?.key, key);
        assert.equal(s.contour.scan?.status, "done");
        assert.deepEqual(
          seen.scans.filter((x) => x.status === "done").map((x) => x.key),
          [key],
          `only the latest request lands: ${JSON.stringify(seen.scans)}`,
        );
        const fresh = await open(STAGED, [range("history"), nodal(latest)]);
        try {
          await quiesce(fresh);
          assert.deepEqual(observed(s), observed(fresh.store.get()));
        } finally {
          fresh.effects.dispose();
        }
      } finally {
        h.effects.dispose();
      }
    });
  }
}

// Stage 2 has four steps; the walk starts at its step 0 and never asks for it again (a step read before is served from the one entry).
for (const steps of [
  [1, 2],
  [1, 2, 3],
  [1, 2, 1],
]) {
  const latest = steps.at(-1)!;
  const distinct = new Set(steps).size;
  for (const order of permutations(Array.from({ length: distinct }, (_, i) => i))) {
    test(`(b) latest wins: step ranges asked ${steps.join(" -> ")}, step reads answered in order ${order.join(",")}`, async () => {
      const h = await open(STAGED, [nodal("displacement_x"), at(2, 0)]);
      try {
        await quiesce(h);
        const held = holdingSteps(h);
        const seen = recorded(h);
        for (const k of steps) {
          h.store.dispatch(goto(k));
          await flush();
        }
        assert.equal(held.length, distinct, `one read per distinct step: ${JSON.stringify(held.map((x) => x.req.step))}`);
        for (const i of order) {
          held[i]?.answer();
          await flush();
        }
        await quiesce(h);
        const s = h.store.get();
        assert.equal(s.resultStep?.step, latest);
        const key = (contourView(s) as { keys: { step: string } }).keys.step;
        assert.equal(s.contour.stepRange?.key, key);
        assert.equal(s.contour.stepRange?.error, null);
        assert.deepEqual(
          [...new Set(seen.ranges.map((r) => r.key))],
          [key],
          `only the latest step is ever measured: ${JSON.stringify(seen.ranges)}`,
        );
      } finally {
        h.effects.dispose();
      }
    });
  }
}

test("(b) a scan asked, then not wanted, is cancelled in main and never lands: no scan is left running", async () => {
  for (const [what, off] of [
    ["the range mode left", range("step")],
    ["the contour left", { type: "setColourBy", by: "group" } as Event],
  ] as const) {
    const h = await open(STAGED, [nodal("displacement_x")]);
    try {
      await quiesce(h);
      const held = holdingScans(h);
      h.store.dispatch(range("history"));
      await flush();
      assert.equal(held.length, 1);
      assert.equal(h.store.get().contour.scan?.status, "running");
      const id = held[0]!.req.scanId;
      h.store.dispatch(off);
      await flush();
      assert.ok(h.calls.cancels.includes(id), `${what}: main is told to stop the scan`);
      assert.notEqual(h.store.get().contour.scan?.status, "running", `${what}: no stale running scan for a view no longer shown`);
      held[0]!.answer();
      await flush();
      assert.notEqual(h.store.get().contour.scan?.status, "done", `${what}: the stopped scan never lands`);
      // Back: asked afresh, as a fresh run would.
      dispatchAll(h, [{ type: "setColourBy", by: "contour" }, range("history")]);
      await flush();
      assert.equal(held.length, 2, `${what}: the scan is asked again`);
      held[1]!.answer();
      await quiesce(h);
      assert.equal(h.store.get().contour.scan?.status, "done");
    } finally {
      h.effects.dispose();
    }
  }
});

test("(b) disposing the effects cancels the scan running in main", async () => {
  const h = await open(STAGED, [nodal("displacement_x")]);
  const held = holdingScans(h);
  h.store.dispatch(range("history"));
  await flush();
  assert.equal(held.length, 1);
  h.effects.dispose();
  assert.ok(h.calls.cancels.includes(held[0]!.req.scanId), "main is told to stop the scan of a closed window");
});

test("(b) a burst of picks in one tick asks main for the last scan only: no scan is started for an intermediate field", async () => {
  const h = await open(STAGED, [nodal("displacement_x"), range("history")]);
  try {
    await quiesce(h);
    const asked = h.calls.scans.length;
    const cancelled = h.calls.cancels.length;
    for (const c of ["y", "z", "x", "y", "z", "x"]) h.store.dispatch(nodal(`displacement_${c}`));
    await quiesce(h);
    assert.equal(h.calls.scans.length, asked, "x was scanned already, and every other pick was left before main was asked");
    assert.equal(h.calls.cancels.length, cancelled, "nothing to cancel in main");
    assert.equal(h.store.get().contour.scan?.status, "done");
  } finally {
    h.effects.dispose();
  }
});

test("(b) a progress report for another scan id (the line diagram's) never becomes the contour's running record; its own does", async () => {
  const h = await open(STAGED, [nodal("displacement_x")]);
  try {
    const seen: { req: ScanReq; progress: (p: { scanId: number; done: number; total: number }) => void }[] = [];
    h.host.scan = ((req: ScanReq, progress: never, opts: never) => {
      seen.push({ req, progress });
      void opts;
      return new Promise<ScanAnswer>(() => undefined);
    }) as typeof h.host.scan;
    h.store.dispatch(range("history"));
    await flush();
    assert.equal(seen.length, 1);
    const { req, progress } = seen[0]!;
    // The progress callbacks the bridge hands main are the effects'; the harness fans one report out to all of them.
    progress({ scanId: req.scanId + 1, done: 2, total: 3 });
    assert.equal(h.store.get().contour.scan?.done, 0, "another scan's report is not this one's");
    progress({ scanId: req.scanId, done: 1, total: 3 });
    assert.equal(h.store.get().contour.scan?.done, 1, "its own report is");
  } finally {
    h.effects.dispose();
  }
});

test("(c) a scan main answers `changed` fails and marks the results file changed, so it is read again", async (t) => {
  t.mock.method(console, "error", () => undefined);
  const h = await open(STAGED, [nodal("displacement_x")]);
  try {
    const events: string[] = [];
    const dispatch = h.store.dispatch.bind(h.store);
    h.store.dispatch = ((e: Event) => (events.push(e.type), dispatch(e))) as typeof h.store.dispatch;
    const fault = faultingScans(h);
    // Once: the file is then read again, and the scan of the new read is the real one.
    fault.now = (req) => {
      fault.now = null;
      return Promise.resolve({ ok: false, scanId: req.scanId, error: "the file changed", changed: true } as unknown as ScanAnswer);
    };
    h.store.dispatch(range("history"));
    await until(() => events.includes("fileChanged"), "the file marked changed");
    await flush();
    assert.ok(events.includes("fileChanged"), `the file is marked changed: ${events.join(",")}`);
  } finally {
    h.effects.dispose();
  }
});

// ---- (c) a persistent failure ---------------------------------------------------------------

test("(c) a scan main refuses ends failed with its reason, never running, and asked again later it is tried again", async (t) => {
  t.mock.method(console, "error", () => undefined);
  const h = await open(STAGED, [nodal("displacement_x")]);
  try {
    const fault = faultingScans(h);
    fault.now = (req) => Promise.resolve({ ok: false, scanId: req.scanId, error: "truncated history" } as ScanAnswer);
    h.store.dispatch(range("history"));
    await until(() => h.store.get().contour.scan?.status === "failed", "the failed scan");
    await flush();
    const s = h.store.get();
    assert.deepEqual({ status: s.contour.scan?.status, error: s.contour.scan?.error }, { status: "failed", error: "truncated history" });
    // The failure holds for its key: unrelated events do not scan again.
    const asked = h.calls.scans.length;
    for (const c of ["jet", "viridis"] as const) {
      h.store.dispatch({ type: "setContourCmap", cmap: c });
      await flush();
    }
    assert.equal(h.calls.scans.length, asked, "not scanned again while its failure is shown");
    // The same key asked again (another component and back) is tried again, as a fresh run would be.
    fault.now = null;
    h.store.dispatch(nodal("displacement_y"));
    await quiesce(h);
    h.store.dispatch(nodal("displacement_x"));
    await quiesce(h);
    assert.equal(h.store.get().contour.scan?.status, "done");
  } finally {
    h.effects.dispose();
  }
});

test("(c) a scan that throws, one answered for another scan, and a build with no scan are failed scans with a reason, never running", async (t) => {
  t.mock.method(console, "error", () => undefined);
  const h = await open(STAGED, [nodal("displacement_x")]);
  try {
    const fault = faultingScans(h);
    const failedWith = async (c: string) => {
      h.store.dispatch(nodal(c));
      await until(() => h.store.get().contour.scan?.status === "failed", `the failed scan of ${c}`);
      await flush();
      assert.notEqual(h.store.get().contour.scan?.status, "running");
      return h.store.get().contour.scan?.error ?? "";
    };
    fault.now = () => Promise.reject(new RangeError("ipc channel closed"));
    h.store.dispatch(range("history"));
    await until(() => h.store.get().contour.scan?.status === "failed", "the failed scan of x");
    await flush();
    assert.equal(h.store.get().contour.scan?.error, "ipc channel closed");
    const real = h.host.scan.bind(h.host);
    fault.now = (req) => Promise.resolve({ ok: true, scanId: req.scanId + 1000, min: 0, max: 1, steps: 3 } as ScanAnswer) as Promise<ScanAnswer> & ReturnType<typeof real>;
    assert.match(await failedWith("displacement_y"), /answered scan/);
    const bridge = (h.effects as unknown as { bridge: Partial<Bridge> }).bridge;
    fault.now = null;
    delete bridge.scanResults;
    assert.equal(await failedWith("displacement_z"), "this build has no history scan");
  } finally {
    h.effects.dispose();
  }
});

test("(c) a history scan that cannot start fails once for its key, with the reason; a step range that throws fails for its key", async (t) => {
  t.mock.method(console, "error", () => undefined);
  const h = await open(SOLID, [elem("stress_xx")]);
  try {
    await quiesce(h);
    const ids = new Set(h.store.get().results!.stages.flatMap((st) => st.gauss.flatMap((g) => (g.elementIds ? [g.elementIds.id] : []))));
    const real = h.blobs.get.bind(h.blobs);
    const fault = { armed: true, reads: 0 };
    h.blobs.get = (ref: BlobRef) => {
      if (fault.armed && ids.has(ref.id)) {
        fault.reads++;
        throw new RangeError("plan ids evicted");
      }
      return real(ref);
    };
    // The node plan is built again for a topology not in its one slot: the history of `node` cannot start.
    h.store.dispatch({ type: "setContourGauss", mode: "node_discrete" });
    await quiesce(h);
    h.store.dispatch(range("history"));
    h.store.dispatch({ type: "setContourGauss", mode: "node" });
    await until(() => h.store.get().contour.scan?.status === "failed", "the scan that could not start");
    await flush();
    const s = h.store.get();
    assert.equal(s.contour.scan?.status, "failed");
    assert.match(s.contour.scan?.error ?? "", /^the history scan could not start \(RangeError: plan ids evicted\)$/);
    assert.match(s.contour.stepRange?.error ?? "", /^RangeError: plan ids evicted$/, "and the step range of the same topology failed for its key");
    const reads = fault.reads;
    for (const c of ["jet", "viridis"] as const) {
      h.store.dispatch({ type: "setContourCmap", cmap: c });
      await flush();
    }
    assert.equal(fault.reads, reads, "neither is tried again while its failure is shown");
    fault.armed = false;
  } finally {
    h.effects.dispose();
  }
});

// ---- (d) A fails, B never lands, A again --------------------------------------------------------

test("(d) a step range that failed once, then another step asked and never answered, then the first again, equals a fresh run", async (t) => {
  t.mock.method(console, "error", () => undefined);
  const a = await open(SOLID, [elem("stress_xx")]);
  const b = await open(SOLID, [elem("stress_xx"), { type: "setContourGauss", mode: "node" }]);
  try {
    await quiesce(a);
    const ids = new Set(a.store.get().results!.stages.flatMap((st) => st.gauss.flatMap((g) => (g.elementIds ? [g.elementIds.id] : []))));
    const real = a.blobs.get.bind(a.blobs);
    const fault = { armed: false };
    a.blobs.get = (ref: BlobRef) => {
      if (fault.armed && ids.has(ref.id)) throw new RangeError("plan ids evicted");
      return real(ref);
    };
    // The node plan is built again (one slot), and throws: A fails.
    a.store.dispatch({ type: "setContourGauss", mode: "node_discrete" });
    await quiesce(a);
    fault.armed = true;
    a.store.dispatch({ type: "setContourGauss", mode: "node" });
    await until(() => a.store.get().contour.stepRange?.error != null, "A failed");
    // B: the next step, whose read never answers. The fault clears; A again.
    holdingSteps(a);
    a.store.dispatch(goto(1));
    await flush();
    fault.armed = false;
    a.store.dispatch(goto(0));
    await quiesce(a);
    await quiesce(b);
    assert.equal(observed(b.store.get()).view?.stepMeasured, true, "the fresh run measures A");
    assert.deepEqual(observed(a.store.get()), observed(b.store.get()));
  } finally {
    a.effects.dispose();
    b.effects.dispose();
  }
});

test("(d) a scan that failed once, then another scan asked and never answered, then the first again, equals a fresh run", async (t) => {
  t.mock.method(console, "error", () => undefined);
  const a = await open(STAGED, [nodal("displacement_x")]);
  const b = await open(STAGED, [nodal("displacement_x"), range("history")]);
  try {
    await quiesce(b);
    const fault = faultingScans(a);
    fault.now = (req) => Promise.resolve({ ok: false, scanId: req.scanId, error: "transient read fault" } as ScanAnswer);
    a.store.dispatch(range("history"));
    await until(() => a.store.get().contour.scan?.status === "failed", "A failed");
    const held = holdingScans(a);
    fault.now = null;
    a.store.dispatch(nodal("displacement_y"));
    await flush();
    assert.equal(held.length, 1, "B is asked and held");
    a.store.dispatch(nodal("displacement_x"));
    await flush();
    for (const x of held) x.answer();
    await quiesce(a);
    assert.equal(a.store.get().contour.scan?.status, "done", "A is tried again");
    assert.deepEqual(observed(a.store.get()), observed(b.store.get()));
  } finally {
    a.effects.dispose();
    b.effects.dispose();
  }
});

// ---- (e) declared reads ---------------------------------------------------------------------

/** A recording view of `s`: every property read is a dotted path. Typed arrays and other non-plain objects are not wrapped. */
function recording(s: State): { state: State; paths: Set<string> } {
  const paths = new Set<string>();
  const proxies = new WeakMap<object, object>();
  const wrap = (v: unknown, path: string): unknown => {
    if (v === null || typeof v !== "object" || ArrayBuffer.isView(v)) return v;
    const proto = Object.getPrototypeOf(v);
    if (proto !== Object.prototype && proto !== Array.prototype && proto !== null) return v;
    const had = proxies.get(v);
    if (had) return had;
    const p = new Proxy(v, {
      get(target, prop, receiver) {
        const value = Reflect.get(target, prop, receiver);
        if (typeof prop === "symbol") {
          paths.add(`${path}.*`);
          return value;
        }
        const here = path === "" ? prop : `${path}.${/^\d+$/.test(prop) ? "#" : prop}`;
        paths.add(here);
        return typeof value === "function" ? value : wrap(value, here);
      },
      has(target, prop) {
        paths.add(`${path}.*`);
        return Reflect.has(target, prop);
      },
      ownKeys(target) {
        paths.add(`${path}.*`);
        return Reflect.ownKeys(target);
      },
    });
    proxies.set(v, p);
    return p;
  };
  return { state: wrap(s, "") as State, paths };
}

/** A path is declared when a declared read is it or holds it, or when it is a step on the way to one. */
const undeclared = (paths: Set<string>, declared: readonly string[]) => [...paths].filter((p) => !declared.some((d) => p === d || p.startsWith(`${d}.`) || (d.startsWith(`${p}.`) && !p.endsWith(".*"))));

test("(e) the range job's key and run read only the store paths its spec declares", async () => {
  const { contourRangeJob } = await import("../../src/effects/contour.ts");
  for (const [files, pick, note] of [
    [STAGED, nodal("displacement_x"), "nodal"],
    [SOLID, elem("stress_xx"), "element, per cell"],
    [SOLID, elem("stress_xx"), "element, node"],
    [QUAD, elem("von_mises_stress"), "derived"],
  ] as const) {
    const h = await open(files, [pick, ...(note === "element, node" ? ([{ type: "setContourGauss", mode: "node" }] as Event[]) : [])]);
    try {
      await quiesce(h);
      const spec = contourRangeJob(h.blobs, () => h.effects.currentStep());
      const { state, paths } = recording(h.store.get());
      const key = spec.key(state);
      assert.ok(key, `${note}: a step to measure is shown`);
      const v = await spec.run(state, key);
      assert.ok(v.min !== null && v.max !== null, note);
      assert.deepEqual(undeclared(paths, spec.reads), [], `${note}: the range reads store paths its spec does not declare: add them to contourRangeJob's reads`);
      for (const p of spec.invalidatedBy ?? []) assert.ok(spec.reads.includes(p), `${p} invalidates the kept value, so it is a declared read`);
    } finally {
      h.effects.dispose();
    }
  }
});

test("(e) the scan job's key and run read only the store paths its spec declares", async () => {
  const { contourScanJob } = await import("../../src/effects/contour.ts");
  for (const [files, pick, note] of [
    [STAGED, nodal("displacement_x"), "nodal"],
    [SOLID, elem("stress_xx"), "element, per cell"],
    [SOLID, elem("stress_xx"), "element, node"],
    [QUAD, elem("von_mises_stress"), "derived"],
  ] as const) {
    const h = await open(files, [pick, ...(note === "element, node" ? ([{ type: "setContourGauss", mode: "node" }] as Event[]) : []), range("history")]);
    try {
      await quiesce(h);
      let id = 1000;
      const bridge = (h.effects as unknown as { bridge: Bridge }).bridge;
      const { spec } = contourScanJob(h.store, h.blobs, bridge, () => ++id);
      const { state, paths } = recording(h.store.get());
      const key = spec.key(state);
      assert.ok(key, `${note}: a history scan is wanted`);
      const v = await spec.run(state, key);
      assert.ok(v.total > 0, note);
      assert.deepEqual(undeclared(paths, spec.reads), [], `${note}: the scan reads store paths its spec does not declare: add them to contourScanJob's reads`);
      for (const p of spec.invalidatedBy ?? []) assert.ok(spec.reads.includes(p), `${p} invalidates the kept value, so it is a declared read`);
    } finally {
      h.effects.dispose();
    }
  }
});

test("(e) the keys follow the declared reads only: no measure and no scan for what neither key names (hide, colours, units, node size)", async () => {
  const h = await open(SOLID, [elem("stress_xx"), range("history")]);
  try {
    await quiesce(h);
    const seen = recorded(h);
    const scans = h.calls.scans.length;
    const decl = Object.keys(h.store.get().decls)[0]!;
    dispatchAll(h, [
      { type: "setHidden", decls: [decl], hidden: true },
      { type: "setContourCmap", cmap: "jet" },
      { type: "setContourLevels", levels: 5 },
      { type: "setContourUnits", source: "kN_m_s", target: "tf_m_s" },
      { type: "setNodeSize", size: 3, auto: false },
      { type: "setHidden", decls: [decl], hidden: false },
    ]);
    await flush();
    assert.deepEqual(seen.ranges, [], "the step is not measured again");
    assert.deepEqual(seen.scans, [], "the history is not scanned again");
    assert.equal(h.calls.scans.length, scans);
  } finally {
    h.effects.dispose();
  }
});

// ---- invalidatedBy --------------------------------------------------------------------------

/** After `generation` is raised the reader answers with every nodal row doubled: the file was rewritten. */
function rewritable(h: H) {
  const gen = { n: 0 };
  const realStep = h.host.readStep.bind(h.host);
  h.host.readStep = (async (req: StepReq) => {
    const a = (await realStep(req)) as StepAnswer;
    if (gen.n === 0 || !a.ok) return a;
    return { ...a, nodal: Object.fromEntries(Object.entries(a.nodal).map(([k, v]) => [k, v.map((x: number) => x * 2)])) } as StepAnswer;
  }) as unknown as typeof h.host.readStep;
  const realScan = h.host.scan.bind(h.host);
  h.host.scan = ((req: ScanReq, progress: never, opts: never) =>
    realScan(req, progress, opts).then((a) => (gen.n === 0 || !a.ok ? a : { ...a, min: (a.min ?? 0) * 2, max: (a.max ?? 0) * 2 }))) as typeof h.host.scan;
  return gen;
}

test("(e) invalidatedBy results: the results file read again measures the same step key on its new data, and scans it again", async () => {
  const h = await open(STAGED, [nodal("displacement_x"), range("history")]);
  try {
    const gen = rewritable(h);
    await quiesce(h);
    const before = observed(h.store.get());
    assert.ok(before.stepRange && before.stepRange.min !== null && before.scan?.status === "done");
    const scans = h.calls.scans.length;
    gen.n = 1;
    assert.ok(await h.effects.openResults(STAGED[1]));
    h.store.dispatch(at(0, 0));
    await quiesce(h);
    const after = observed(h.store.get());
    assert.equal(after.stepRange?.key, before.stepRange.key, "the same step key");
    assert.equal(after.stepRange?.max, before.stepRange.max! * 2, "the range is of the new read's rows, not the old one's");
    assert.equal(h.calls.scans.length, scans + 1, "the history is scanned again for the file read again");
    assert.equal(after.scan?.max, before.scan!.max! * 2, "the scan is the new read's");
  } finally {
    h.effects.dispose();
  }
});

test("(f) a scan that finished is not run again for a field picked, left and picked again; the file read again scans afresh", async () => {
  const h = await open(STAGED, [nodal("displacement_x")]);
  try {
    // The store starts at the history range: opening the file scanned its default field once, before the step range was set.
    const opening = h.calls.scans.length;
    h.store.dispatch(range("history"));
    await quiesce(h);
    h.store.dispatch(nodal("displacement_y"));
    await quiesce(h);
    const asked = h.calls.scans.length;
    assert.equal(asked - opening, 2, "x and y");
    h.store.dispatch(nodal("displacement_x"));
    await quiesce(h);
    assert.equal(h.calls.scans.length, asked, "x was scanned already, in this file");
    assert.equal(h.store.get().contour.scan?.status, "done");
    assert.ok(await h.effects.openResults(STAGED[1]));
    h.store.dispatch(at(0, 0));
    await quiesce(h);
    assert.equal(h.calls.scans.length, asked + 1, "the file read again forgets the scans of the old one");
  } finally {
    h.effects.dispose();
  }
});
