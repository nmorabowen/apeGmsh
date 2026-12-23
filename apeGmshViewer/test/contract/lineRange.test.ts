// ADR 0145 D5 (S9e): the line diagram's step range and history scan are Jobs
// (src/effects/lineDiagram.ts). The properties contourRange.test.ts holds for the
// contour, on the line diagram, through the real Effects over a reader whose answers the
// test holds:
//
// (a) path independence: after A -> B -> A settles (component, step, stage, range mode,
//     the beams drawn, the deformed shape, how the diagram is drawn), the range's and the
//     scan's state equals a fresh store and fresh effects that went straight to A;
// (b) latest wins: under every completion order of 2-3 held scans (and held step reads,
//     which the range is measured on), only the latest request lands; a burst of picks in
//     one tick asks main for the last scan only;
// (c) a persistent failure ends `failed` with its reason and nothing is left "running" at
//     quiescence; a request that stops being wanted leaves no stale status;
// (d) A fails once, B is asked and never lands, then A equals a fresh run at A;
// (e) declared reads: both specs' key and run read only the store paths they declare, and
//     each `invalidatedBy` path is a replacement that asks afresh;
// (f) no unrelated gesture measures or scans again;
// (g) the contour's scan and the line diagram's, running together, never cross progress.
//
// The ratchets are in effects.test.ts. The oracles are the state and what the effects
// serve; the probe of (e) reads the two specs the effects built, nothing else is private.

import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import { test } from "node:test";
import * as THREE from "three";
import type { Bridge } from "../../src/effects.ts";
import { LineDiagramLayer } from "../../src/renderer/lineDiagram.ts";
import type { JobSpec } from "../../src/effects/job.ts";
import { getLineDiagram3DBuildCount, resetLineDiagram3DBuildCount } from "../../src/state/lineDiagram.ts";
import { deformView, lineDiagramClimOf, lineDiagramKeysOf } from "../../src/state/selectors.ts";
import type { BlobRef, Event, State } from "../../src/state/types.ts";
import { opened, tick, until } from "../contour/harness.ts";
import { over } from "../sceneFeed.ts";

const fx = (name: string) => fileURLToPath(new URL(`../../fixtures/${name}`, import.meta.url));
const FRAME = [fx("ladruno_frame3d.h5"), fx("ladruno_frame3d.ladruno")] as const;
// One stage of 20 steps: enough distinct steps to hold three step reads at once.
const LONG = [fx("ladruno_hinges3d.h5"), fx("ladruno_hinges3d.ladruno")] as const;
const GIRDER = "mesh/physical_group/Girder";

type H = Awaited<ReturnType<typeof opened>>;
type ScanReq = Parameters<H["host"]["scan"]>[0];
type ScanAnswer = Awaited<ReturnType<H["host"]["scan"]>>;
type StepReq = Parameters<H["host"]["readStep"]>[0];
type StepAnswer = Awaited<ReturnType<H["host"]["readStep"]>>;
type Comp = "N" | "Vy" | "Vz" | "T" | "My" | "Mz";

const dispatchAll = (h: H, es: readonly Event[]) => es.forEach((e) => h.store.dispatch(e));
const comp = (c: Comp): Event => ({ type: "setLineDiagramComponent", component: c });
const at = (stage: number, step: number): Event => ({ type: "setPhase", at: { kind: "results", stage, step } });
const goto = (step: number): Event => ({ type: "setResultStep", step });
const range = (r: "step" | "history"): Event => ({ type: "setLineDiagramRange", range: r });
const hide = (hidden: boolean): Event => ({ type: "setHidden", decls: [GIRDER], hidden });

async function flush() {
  for (let i = 0; i < 8; i++) await tick();
}

/** The files opened in a fresh store and fresh effects, at results stage 0 step 0 with the line diagram on at the step range. */
async function open(files: readonly [string, string], events: readonly Event[] = []): Promise<H> {
  const h = await opened(...files);
  dispatchAll(h, [at(0, 0), { type: "setLineDiagram", on: true }, comp("Mz"), range("step"), ...events]);
  return h;
}

/** Whether something the diagram waits on is still out: a step read, the displacement, or the scan of a history range. */
function busy(h: H): boolean {
  const s = h.store.get();
  if (s.resultStep?.status === "loading") return true;
  if (s.deform.on && deformView(s).state === "loading") return true;
  const k = lineDiagramKeysOf(s);
  const ld = s.lineDiagram;
  return ld.on && k !== null && ld.range === "history" && !(ld.scan?.key === k.scan && ld.scan.status !== "running");
}

/** What the card, the colour bar and the layer read of the range and the scan. The measure's context carries random object ids of its run: only its shape is compared. */
function observed(s: State) {
  const ld = s.lineDiagram;
  const { context, ...stepRange } = ld.stepRange ?? { key: "", min: null, max: null, context: undefined };
  return {
    component: ld.component,
    stepRange: ld.stepRange ? stepRange : null,
    measuredOnContext: typeof context === "string" && lineDiagramKeysOf(s) !== null && context.startsWith(`${lineDiagramKeysOf(s)!.step}|`),
    scan: ld.scan,
    notice: ld.notice,
    drawnBeams: ld.drawnBeams,
    clim: lineDiagramClimOf(s),
    resultStep: s.resultStep,
  };
}

/** Quiescence: nothing loading, nothing running for the view shown, and every queued landing landed (and the range measured again for a colour range its own answer moved). */
async function quiesce(h: H): Promise<void> {
  for (let round = 0; round < 3; round++) {
    await until(() => !busy(h), "the line diagram's range and scan to settle").catch((e: Error) => {
      const s = h.store.get();
      throw new Error(`${e.message}: step ${JSON.stringify(s.resultStep)}, range ${JSON.stringify(s.lineDiagram.stepRange)}, scan ${JSON.stringify(s.lineDiagram.scan)}`);
    });
    await flush();
  }
}

/** `walk` on fresh effects, then straight to its last state on other fresh effects; both settled. */
async function pathVsFresh(files: readonly [string, string], pre: readonly Event[], walk: (h: H) => Promise<void>, fresh: (h: H) => Promise<void> | void = () => undefined) {
  const a = await open(files, pre);
  const b = await open(files, pre);
  try {
    await quiesce(a);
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
  const held: { req: ScanReq; progress: (p: { scanId: number; done: number; total: number }) => void; answer: (a?: ScanAnswer) => void }[] = [];
  h.host.scan = ((req: ScanReq, progress: never, opts: never) =>
    new Promise<ScanAnswer>((resolve) => held.push({ req, progress, answer: (a) => resolve(a ?? real(req, progress, opts)) }))) as typeof h.host.scan;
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

/** The records of `lineDiagram.stepRange` and `lineDiagram.scan` the store held, in order. */
function recorded(h: H) {
  const seen = { ranges: [] as NonNullable<State["lineDiagram"]["stepRange"]>[], scans: [] as NonNullable<State["lineDiagram"]["scan"]>[] };
  h.store.subscribe((s, prev) => {
    if (s.lineDiagram.stepRange !== prev.lineDiagram.stepRange && s.lineDiagram.stepRange) seen.ranges.push(s.lineDiagram.stepRange);
    if (s.lineDiagram.scan !== prev.lineDiagram.scan && s.lineDiagram.scan) seen.scans.push(s.lineDiagram.scan);
  });
  return seen;
}

/** The ids of the blobs a fault makes throw when read: the line vertices' node tags, which only the measure reads. */
function faultOnLineNodes(h: H) {
  const ref = h.store.get().mesh!.vertexNodes.line;
  const real = h.blobs.get.bind(h.blobs);
  const fault = { armed: false, reads: 0 };
  h.blobs.get = (r: BlobRef) => {
    if (fault.armed && r.id === ref.id) {
      fault.reads++;
      throw new RangeError("line nodes evicted");
    }
    return real(r);
  };
  return fault;
}

// ---- (a) path independence ------------------------------------------------------------------

test("(a) the component Mz -> My -> Mz equals a fresh run at Mz, in the step range and in the history", async () => {
  for (const r of ["step", "history"] as const) {
    const res = await pathVsFresh(FRAME, [range(r)], async (h) => {
      h.store.dispatch(comp("My"));
      await quiesce(h);
      h.store.dispatch(comp("Mz"));
    });
    assert.equal(res.fresh.stepRange?.error, undefined, "the fresh run measures the step");
    assert.ok(res.fresh.stepRange && res.fresh.stepRange.min !== null, `the fresh run measures the step (${r})`);
    assert.equal(res.fresh.measuredOnContext, true);
    if (r === "history") assert.equal(res.fresh.scan?.status, "done");
    assert.deepEqual(res.path, res.fresh, r);
  }
});

test("(a) step 0 -> 2 -> 0 equals a fresh run at step 0, in the step range and in the history", async () => {
  for (const r of ["step", "history"] as const) {
    const res = await pathVsFresh(FRAME, [range(r)], async (h) => {
      h.store.dispatch(goto(2));
      await quiesce(h);
      h.store.dispatch(goto(0));
    });
    assert.ok(res.fresh.stepRange && res.fresh.stepRange.min !== null);
    assert.deepEqual(res.path, res.fresh, r);
  }
});

test("(a) stage 0 -> stage 1 -> stage 0 equals a fresh run at stage 0 (the one entry holds stage 1), in the step range and in the history", async () => {
  for (const r of ["step", "history"] as const) {
    const res = await pathVsFresh(FRAME, [range(r)], async (h) => {
      h.store.dispatch(at(1, 1));
      await quiesce(h);
      h.store.dispatch(at(0, 0));
    });
    assert.ok(res.fresh.stepRange && res.fresh.stepRange.min !== null);
    assert.deepEqual(res.path, res.fresh, r);
  }
});

test("(a) the range mode step -> history -> fixed -> step equals a fresh run at the step range, and measures the step once", async () => {
  const res = await pathVsFresh(FRAME, [range("step")], async (h) => {
    const seen = recorded(h);
    dispatchAll(h, [range("history")]);
    await quiesce(h);
    dispatchAll(h, [{ type: "setLineDiagramRange", range: "fixed", fixed: { min: -1, max: 1 } }]);
    await quiesce(h);
    dispatchAll(h, [range("step")]);
    await quiesce(h);
    // The history's colour range widens the step's by the scan: measured again on it (the build is of that range), never more than the range moved.
    assert.ok(seen.ranges.length <= 4, `the range modes ask the step's range a few times, not on every event: ${seen.ranges.length}`);
  });
  assert.equal(res.fresh.scan, null, "a fresh store at the step range has no scan");
  assert.deepEqual(res.path, res.fresh);
});

test("(a) the beams drawn: Girder hidden -> shown -> hidden, and shown -> hidden -> shown, equal a fresh run", async () => {
  for (const first of [false, true]) {
    const res = await pathVsFresh(FRAME, [hide(first)], async (h) => {
      h.store.dispatch(hide(!first));
      await quiesce(h);
      h.store.dispatch(hide(first));
    });
    assert.ok(res.fresh.stepRange && res.fresh.stepRange.min !== null);
    assert.equal(res.fresh.drawnBeams.length, first ? 6 : 10, `the beams the viewport draws, Girder ${first ? "hidden" : "shown"}`);
    assert.deepEqual(res.path, res.fresh, `Girder first ${first ? "hidden" : "shown"}`);
  }
});

test("(a) the deformed shape off -> on -> off, and on -> off -> on, equal a fresh run", async () => {
  for (const first of [false, true]) {
    const res = await pathVsFresh(
      FRAME,
      [{ type: "setDeform", on: first }],
      async (h) => {
        h.store.dispatch({ type: "setDeform", on: !first });
        await quiesce(h);
        h.store.dispatch({ type: "setDeform", on: first });
      },
    );
    assert.ok(res.fresh.stepRange && res.fresh.stepRange.min !== null, `the fresh run measures the step (deform ${first})`);
    assert.deepEqual(res.path, res.fresh, `deform first ${first}`);
  }
});

test("(a) how the diagram is drawn: the plane, the scale, the sign and the colour map A -> B -> A equal a fresh run", async () => {
  const res = await pathVsFresh(FRAME, [], async (h) => {
    dispatchAll(h, [{ type: "setLineDiagramPlane", plane: "screen" }, { type: "setLineDiagramScale", scale: 2.5 }, { type: "setLineDiagramFlipSign", flipSign: true }, { type: "setLineDiagramCmap", cmap: "viridis" }]);
    await quiesce(h);
    dispatchAll(h, [{ type: "setLineDiagramPlane", plane: "local" }, { type: "setLineDiagramScale", scale: 1 }, { type: "setLineDiagramFlipSign", flipSign: null }, { type: "setLineDiagramCmap", cmap: "sign" }]);
  });
  assert.ok(res.fresh.stepRange && res.fresh.stepRange.min !== null);
  assert.deepEqual(res.path, res.fresh);
});

test("(a) the plane local -> screen -> local, and a fresh run on the screen plane, agree: the beams are extruded along the view, not along their axes", async () => {
  const toScreen: Event = { type: "setLineDiagramPlane", plane: "screen" };
  const local = await pathVsFresh(FRAME, [], async (h) => {
    h.store.dispatch(toScreen);
    await quiesce(h);
    h.store.dispatch({ type: "setLineDiagramPlane", plane: "local" });
  });
  assert.deepEqual(local.path, local.fresh, "local");
  // The walk starts on the local plane and ends on the screen's; the fresh run is on the screen's from the start.
  const a = await open(FRAME, []);
  const b = await open(FRAME, [toScreen]);
  let screen: { path: ReturnType<typeof observed>; fresh: ReturnType<typeof observed> };
  try {
    await quiesce(a);
    a.store.dispatch(toScreen);
    await quiesce(a);
    await quiesce(b);
    screen = { path: observed(a.store.get()), fresh: observed(b.store.get()) };
  } finally {
    a.effects.dispose();
    b.effects.dispose();
  }
  assert.deepEqual(screen.path, screen.fresh, "screen");
  assert.notDeepEqual(
    screen.fresh.drawnBeams.map((b) => b.extrudeDir),
    local.fresh.drawnBeams.map((b) => b.extrudeDir),
    "the plane is a different drawing: the card's beams are of the plane shown",
  );
});

test("(a) the deformed shape's scale 1 -> 3 equals a fresh run at scale 3: the beams are those drawn on the positions at that scale", async () => {
  const on: Event = { type: "setDeform", on: true };
  const scale = (n: number): Event => ({ type: "setDeformScale", scale: n });
  const a = await open(FRAME, [on, scale(1)]);
  const b = await open(FRAME, [on, scale(3)]);
  const plain = await open(FRAME, []);
  try {
    await quiesce(a);
    a.store.dispatch(scale(3));
    await quiesce(a);
    await quiesce(b);
    await quiesce(plain);
    const path = observed(a.store.get());
    const fresh = observed(b.store.get());
    assert.ok(fresh.stepRange && fresh.stepRange.min !== null);
    assert.notDeepEqual(fresh.drawnBeams.map((x) => x.pEnd), observed(plain.store.get()).drawnBeams.map((x) => x.pEnd), "the beams are drawn on the deformed positions");
    assert.deepEqual(path, fresh);
  } finally {
    a.effects.dispose();
    b.effects.dispose();
    plain.effects.dispose();
  }
});

// ---- (b) latest wins ------------------------------------------------------------------------

for (const comps of [["Mz", "My"], ["Mz", "My", "Vy"], ["Mz", "My", "Mz"]] as const) {
  const latest = comps.at(-1)!;
  for (const order of permutations(comps.map((_, i) => i))) {
    test(`(b) latest wins: history scans asked ${comps.join(" -> ")}, answered in order ${order.join(",")}`, async () => {
      const h = await open(FRAME, [range("history"), comp(comps[0]!)]);
      try {
        await quiesce(h);
        const held = holdingScans(h);
        const seen = recorded(h);
        // Mz was scanned when opened; a pick back to it is served from the finished scans, so ask every scan not yet made.
        for (const c of comps.slice(1)) {
          h.store.dispatch(comp(c));
          await flush();
        }
        const asked = comps.slice(1).filter((c, i, all) => c !== comps[0] && all.indexOf(c) === i).length;
        assert.equal(held.length, asked, `one scan per component asked for the first time: ${JSON.stringify(held.map((x) => x.req.components))}`);
        for (const i of order.filter((i) => i < held.length)) {
          held[i]?.answer();
          await flush();
        }
        await quiesce(h);
        const s = h.store.get();
        const key = lineDiagramKeysOf(s)!.scan;
        assert.equal(s.lineDiagram.scan?.key, key);
        assert.equal(s.lineDiagram.scan?.status, "done");
        assert.ok(seen.scans.filter((x) => x.status === "done").every((x) => x.key === key), `only the latest request lands: ${JSON.stringify(seen.scans)}`);
        const fresh = await open(FRAME, [range("history"), comp(latest)]);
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

// Stage 0 of the long fixture has 20 steps; the walk starts at its step 0 and never asks for it again (a step read before is served from the one entry).
for (const steps of [[1, 2], [1, 2, 3], [1, 2, 1]]) {
  const latest = steps.at(-1)!;
  const distinct = new Set(steps).size;
  for (const order of permutations(Array.from({ length: distinct }, (_, i) => i))) {
    test(`(b) latest wins: step ranges asked ${steps.join(" -> ")}, step reads answered in order ${order.join(",")}`, async () => {
      const h = await open(LONG, []);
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
        const key = lineDiagramKeysOf(s)!.step;
        assert.equal(s.lineDiagram.stepRange?.key, key);
        assert.equal(s.lineDiagram.stepRange?.error, undefined);
        assert.deepEqual([...new Set(seen.ranges.map((r) => r.key))], [key], `only the latest step is ever measured: ${JSON.stringify(seen.ranges)}`);
      } finally {
        h.effects.dispose();
      }
    });
  }
}

test("(b) a scan asked, then not wanted, is cancelled in main and never lands: no scan is left running", async () => {
  for (const [what, off] of [
    ["the range mode left", range("step")],
    ["the diagram turned off", { type: "setLineDiagram", on: false } as Event],
  ] as const) {
    const h = await open(FRAME, []);
    try {
      await quiesce(h);
      const held = holdingScans(h);
      h.store.dispatch(comp("My"));
      h.store.dispatch(range("history"));
      await flush();
      assert.equal(held.length, 1);
      assert.equal(h.store.get().lineDiagram.scan?.status, "running");
      const id = held[0]!.req.scanId;
      h.store.dispatch(off);
      await flush();
      assert.ok(h.calls.cancels.includes(id), `${what}: main is told to stop the scan`);
      assert.notEqual(h.store.get().lineDiagram.scan?.status, "running", `${what}: no stale running scan for a view no longer shown`);
      held[0]!.answer();
      await flush();
      assert.notEqual(h.store.get().lineDiagram.scan?.status, "done", `${what}: the stopped scan never lands`);
      // Back: asked afresh, as a fresh run would.
      dispatchAll(h, [{ type: "setLineDiagram", on: true }, range("history")]);
      await flush();
      assert.equal(held.length, 2, `${what}: the scan is asked again`);
      held[1]!.answer();
      await quiesce(h);
      assert.equal(h.store.get().lineDiagram.scan?.status, "done");
    } finally {
      h.effects.dispose();
    }
  }
});

test("(b) disposing the effects cancels the scan running in main", async () => {
  const h = await open(FRAME, []);
  const held = holdingScans(h);
  h.store.dispatch(comp("My"));
  h.store.dispatch(range("history"));
  await flush();
  assert.equal(held.length, 1);
  h.effects.dispose();
  assert.ok(h.calls.cancels.includes(held[0]!.req.scanId), "main is told to stop the scan of a closed window");
});

test("(b) a burst of picks in one tick asks main for the last scan only: no scan is started for an intermediate component", async () => {
  const h = await open(FRAME, [range("history")]);
  try {
    await quiesce(h);
    // Mz was scanned: a burst that ends there asks for nothing, and cancels nothing.
    let asked = h.calls.scans.length;
    let cancelled = h.calls.cancels.length;
    for (const c of ["My", "Vy", "Mz", "My", "Vy", "Mz"] as const) h.store.dispatch(comp(c));
    await quiesce(h);
    assert.equal(h.calls.scans.length, asked, "Mz was scanned already, and every other pick was left before main was asked");
    assert.equal(h.calls.cancels.length, cancelled, "nothing to cancel in main");
    assert.equal(h.store.get().lineDiagram.scan?.status, "done");
    // A burst that ends on a component not scanned yet asks for that one only.
    asked = h.calls.scans.length;
    cancelled = h.calls.cancels.length;
    for (const c of ["My", "Vy", "N", "Mz", "T"] as const) h.store.dispatch(comp(c));
    await quiesce(h);
    assert.deepEqual(h.calls.scans.slice(asked).map((x) => x.components), [["T"]], "one scan, of the last pick");
    assert.equal(h.calls.cancels.length, cancelled, "nothing to cancel in main");
    assert.equal(h.store.get().lineDiagram.scan?.status, "done");
  } finally {
    h.effects.dispose();
  }
});

test("(b) a burst of range-affecting events in one tick measures the step once, for the last of them", async () => {
  const h = await open(FRAME, []);
  try {
    await quiesce(h);
    const seen = recorded(h);
    dispatchAll(h, [hide(true), hide(false), hide(true), hide(false), hide(true)]);
    await quiesce(h);
    assert.equal(seen.ranges.length, 1, `one measure for a burst: ${JSON.stringify(seen.ranges)}`);
    assert.equal(h.store.get().lineDiagram.drawnBeams.length, 6, "of the last state: Girder hidden");
  } finally {
    h.effects.dispose();
  }
});

test("(b) a scan that finished is not run again for a component picked, left and picked again; the file read again scans afresh", async () => {
  const h = await open(FRAME, [range("history")]);
  try {
    await quiesce(h);
    const opening = h.calls.scans.length;
    h.store.dispatch(comp("My"));
    await quiesce(h);
    const asked = h.calls.scans.length;
    assert.equal(asked - opening, 1, "My");
    h.store.dispatch(comp("Mz"));
    await quiesce(h);
    assert.equal(h.calls.scans.length, asked, "Mz was scanned already, in this file");
    assert.equal(h.store.get().lineDiagram.scan?.status, "done");
    assert.ok(await h.effects.openResults(FRAME[1]));
    h.store.dispatch(at(0, 0));
    await quiesce(h);
    assert.equal(h.calls.scans.length, asked + 1, "the file read again forgets the scans of the old one");
  } finally {
    h.effects.dispose();
  }
});

// ---- (c) a persistent failure ---------------------------------------------------------------

test("(c) a scan main refuses ends failed with its reason, never running, and asked again later it is tried again", async (t) => {
  t.mock.method(console, "error", () => undefined);
  const h = await open(FRAME, []);
  try {
    await quiesce(h);
    const fault = faultingScans(h);
    fault.now = (req) => Promise.resolve({ ok: false, scanId: req.scanId, error: "truncated history" } as ScanAnswer);
    h.store.dispatch(comp("My"));
    h.store.dispatch(range("history"));
    await until(() => h.store.get().lineDiagram.scan?.status === "failed", "the failed scan");
    await flush();
    const s = h.store.get();
    assert.deepEqual({ status: s.lineDiagram.scan?.status, error: s.lineDiagram.scan?.error }, { status: "failed", error: "truncated history" });
    // The failure holds for its key: unrelated events do not scan again.
    const asked = h.calls.scans.length;
    for (const c of ["jet", "viridis"] as const) {
      h.store.dispatch({ type: "setContourCmap", cmap: c });
      await flush();
    }
    assert.equal(h.calls.scans.length, asked, "not scanned again while its failure is shown");
    // The same key asked again (another component and back) is tried again, as a fresh run would be.
    fault.now = null;
    h.store.dispatch(comp("Vy"));
    await quiesce(h);
    h.store.dispatch(comp("My"));
    await quiesce(h);
    assert.equal(h.store.get().lineDiagram.scan?.status, "done");
  } finally {
    h.effects.dispose();
  }
});

test("(c) a scan that throws, one answered for another scan, and a build with no scan are failed scans with a reason, never running", async (t) => {
  t.mock.method(console, "error", () => undefined);
  const h = await open(FRAME, []);
  try {
    await quiesce(h);
    const fault = faultingScans(h);
    const failedWith = async (c: Comp) => {
      h.store.dispatch(comp(c));
      await until(() => h.store.get().lineDiagram.scan?.status === "failed", `the failed scan of ${c}`);
      await flush();
      assert.notEqual(h.store.get().lineDiagram.scan?.status, "running");
      return h.store.get().lineDiagram.scan?.error ?? "";
    };
    fault.now = () => Promise.reject(new RangeError("ipc channel closed"));
    h.store.dispatch(comp("My"));
    h.store.dispatch(range("history"));
    await until(() => h.store.get().lineDiagram.scan?.status === "failed", "the failed scan of My");
    await flush();
    assert.equal(h.store.get().lineDiagram.scan?.error, "ipc channel closed");
    fault.now = (req) => Promise.resolve({ ok: true, scanId: req.scanId + 1000, min: 0, max: 1, steps: 3 } as ScanAnswer);
    assert.match(await failedWith("Vy"), /answered scan/);
    const bridge = (h.effects as unknown as { bridge: Partial<Bridge> }).bridge;
    fault.now = null;
    delete bridge.scanResults;
    assert.equal(await failedWith("T"), "this build has no history scan");
  } finally {
    h.effects.dispose();
  }
});

test("(c) a scan main answers `changed` fails and marks the results file changed, so it is read again", async (t) => {
  t.mock.method(console, "error", () => undefined);
  const h = await open(FRAME, []);
  try {
    await quiesce(h);
    const events: string[] = [];
    const dispatch = h.store.dispatch.bind(h.store);
    h.store.dispatch = ((e: Event) => (events.push(e.type), dispatch(e))) as typeof h.store.dispatch;
    const fault = faultingScans(h);
    // Once: the file is then read again, and the scan of the new read is the real one.
    fault.now = (req) => {
      fault.now = null;
      return Promise.resolve({ ok: false, scanId: req.scanId, error: "the file changed", changed: true } as unknown as ScanAnswer);
    };
    h.store.dispatch(comp("My"));
    h.store.dispatch(range("history"));
    await until(() => events.includes("fileChanged"), "the file marked changed");
    assert.ok(events.includes("fileChanged"), `the file is marked changed: ${events.join(",")}`);
  } finally {
    h.effects.dispose();
  }
});

test("(c) a step range that throws ends failed for its key, with the reason in the card, never loading; it is tried again for the file read again", async (t) => {
  t.mock.method(console, "error", () => undefined);
  const h = await open(FRAME, []);
  try {
    await quiesce(h);
    const fault = faultOnLineNodes(h);
    fault.armed = true;
    h.store.dispatch(goto(1));
    await until(() => h.store.get().lineDiagram.stepRange?.error !== undefined, "the failed range");
    await flush();
    const s = h.store.get();
    assert.match(s.lineDiagram.stepRange?.error ?? "", /^RangeError: line nodes evicted$/);
    assert.equal(s.lineDiagram.stepRange?.min, null);
    assert.match(s.lineDiagram.notice ?? "", /could not be measured \(RangeError: line nodes evicted\)/);
    assert.deepEqual(s.lineDiagram.drawnBeams, [], "no beams are claimed for a step that was not measured");
    // The failure holds for its key: an event the key does not name measures nothing again.
    const reads = fault.reads;
    for (const c of ["jet", "viridis"] as const) {
      h.store.dispatch({ type: "setContourCmap", cmap: c });
      await flush();
    }
    assert.equal(fault.reads, reads, "not tried again while its failure is shown");
    // The file read again asks afresh.
    fault.armed = false;
    assert.ok(await h.effects.openResults(FRAME[1]));
    h.store.dispatch(at(0, 1));
    await quiesce(h);
    assert.equal(h.store.get().lineDiagram.stepRange?.error, undefined);
    assert.ok(h.store.get().lineDiagram.drawnBeams.length > 0);
  } finally {
    h.effects.dispose();
  }
});

test("(c) a step the reader gave no stations for is a measured step with the reader's notice, not a failure", async () => {
  const h = await open(FRAME, []);
  try {
    await quiesce(h);
    const real = h.host.readStep.bind(h.host);
    h.host.readStep = (async (req: StepReq) => {
      const a = (await real(req)) as StepAnswer;
      return a.ok ? ({ ...a, lineDiagram: null, lineDiagramError: "no stations at this step" } as StepAnswer) : a;
    }) as unknown as typeof h.host.readStep;
    h.store.dispatch(goto(2));
    await until(() => h.store.get().lineDiagram.stepRange?.max === null && h.store.get().lineDiagram.stepRange?.key === lineDiagramKeysOf(h.store.get())?.step, "the step's notice");
    assert.equal(h.store.get().lineDiagram.stepRange?.error, undefined);
    assert.match(h.store.get().lineDiagram.notice ?? "", /no stations at this step/);
  } finally {
    h.effects.dispose();
  }
});

// ---- (d) A fails, B never lands, A again --------------------------------------------------------

test("(d) a step range that failed once, then another step asked and never answered, then the first again, equals a fresh run", async (t) => {
  t.mock.method(console, "error", () => undefined);
  const a = await open(FRAME, []);
  const b = await open(FRAME, []);
  try {
    await quiesce(a);
    const fault = faultOnLineNodes(a);
    fault.armed = true;
    // A: step 1, whose measure throws.
    a.store.dispatch(goto(1));
    await until(() => a.store.get().lineDiagram.stepRange?.error !== undefined, "A failed");
    // B: step 2, whose read never answers. The fault clears; A again.
    holdingSteps(a);
    a.store.dispatch(goto(2));
    await flush();
    fault.armed = false;
    a.store.dispatch(goto(1));
    await quiesce(a);
    b.store.dispatch(goto(1));
    await quiesce(b);
    assert.ok(observed(b.store.get()).stepRange?.min !== null, "the fresh run measures A");
    assert.deepEqual(observed(a.store.get()), observed(b.store.get()));
  } finally {
    a.effects.dispose();
    b.effects.dispose();
  }
});

test("(d) a scan that failed once, then another scan asked and never answered, then the first again, equals a fresh run", async (t) => {
  t.mock.method(console, "error", () => undefined);
  const a = await open(FRAME, [comp("My")]);
  const b = await open(FRAME, [comp("My"), range("history")]);
  try {
    await quiesce(b);
    const fault = faultingScans(a);
    fault.now = (req) => Promise.resolve({ ok: false, scanId: req.scanId, error: "transient read fault" } as ScanAnswer);
    a.store.dispatch(range("history"));
    await until(() => a.store.get().lineDiagram.scan?.status === "failed", "A failed");
    const held = holdingScans(a);
    fault.now = null;
    a.store.dispatch(comp("Vy"));
    await flush();
    assert.equal(held.length, 1, "B is asked and held");
    a.store.dispatch(comp("My"));
    await flush();
    for (const x of held) x.answer();
    await quiesce(a);
    assert.equal(a.store.get().lineDiagram.scan?.status, "done", "A is tried again");
    assert.deepEqual(observed(a.store.get()), observed(b.store.get()));
  } finally {
    a.effects.dispose();
    b.effects.dispose();
  }
});

test("(d) A -> B (a step read that never lands) -> A, with no failure, measures and scans nothing again: the one entry and the status serve A", async () => {
  const h = await open(FRAME, [range("history")]);
  try {
    await quiesce(h);
    const before = observed(h.store.get());
    const scans = h.calls.scans.length;
    holdingSteps(h);
    h.store.dispatch(goto(2));
    await flush();
    h.store.dispatch(goto(0));
    await quiesce(h);
    assert.equal(h.calls.scans.length, scans, "the history of the component was scanned already");
    assert.deepEqual(observed(h.store.get()), before);
  } finally {
    h.effects.dispose();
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

/** The two specs the effects built (the probe reads exactly the wiring the app runs). */
const specsOf = (h: H) => {
  const e = h.effects as unknown as { lineRange: { spec: JobSpec<unknown> }; lineScan: { spec: JobSpec<unknown> } };
  return { range: e.lineRange.spec, scan: e.lineScan.spec };
};

test("(e) the range job's key and run read only the store paths its spec declares, and every state the key distinguishes is probed", async () => {
  for (const [events, note] of [
    [[], "local plane"],
    [[{ type: "setLineDiagramPlane", plane: "screen" }], "screen plane"],
    [[hide(true)], "a group hidden"],
    [[{ type: "setLineDiagramRange", range: "history" }], "history range"],
    [[{ type: "setLineDiagramRange", range: "fixed", fixed: { min: -2, max: 2 } }], "fixed range"],
    [[{ type: "setDeform", on: true }], "deformed"],
  ] as const) {
    const h = await open(FRAME, events as readonly Event[]);
    try {
      await quiesce(h);
      if (note === "deformed") await until(() => h.effects.currentDisplacement() !== null, "the displacement");
      const { range: spec } = specsOf(h);
      const { state, paths } = recording(h.store.get());
      const key = spec.key(state);
      assert.ok(key, `${note}: a step to measure is shown`);
      const v = (await spec.run(state, key)) as { min: number | null };
      assert.ok(v.min !== null, note);
      assert.deepEqual(undeclared(paths, spec.reads), [], `${note}: the range reads store paths its spec does not declare: add them to lineRangeJob's reads`);
      for (const p of spec.invalidatedBy ?? []) assert.ok(spec.reads.includes(p), `${p} invalidates the kept value, so it is a declared read`);
    } finally {
      h.effects.dispose();
    }
  }
});

test("(e) the scan job's key and run read only the store paths its spec declares", async () => {
  const h = await open(FRAME, [range("history")]);
  try {
    await quiesce(h);
    const { scan: spec } = specsOf(h);
    const { state, paths } = recording(h.store.get());
    const key = spec.key(state);
    assert.ok(key, "a history scan is wanted");
    // `run` starts a scan in main (the id source and the bridge are the job's own): its reads are what the probe sees.
    const v = (await spec.run(state, key)) as { total: number };
    assert.ok(v.total > 0);
    assert.deepEqual(undeclared(paths, spec.reads), [], "the scan reads store paths its spec does not declare: add them to lineScanJob's reads");
    for (const p of spec.invalidatedBy ?? []) assert.ok(spec.reads.includes(p), `${p} invalidates the kept value, so it is a declared read`);
  } finally {
    h.effects.dispose();
  }
});

test("(e) the keys follow the declared reads only: no measure and no scan for what neither key names (colours, units, node size, the contour)", async () => {
  const h = await open(FRAME, [range("history")]);
  try {
    await quiesce(h);
    const seen = recorded(h);
    const scans = h.calls.scans.length;
    dispatchAll(h, [
      { type: "setContourCmap", cmap: "jet" },
      { type: "setContourLevels", levels: 5 },
      { type: "setContourUnits", source: "kN_m_s", target: "tf_m_s" },
      { type: "setNodeSize", size: 3, auto: false },
      { type: "setLineDiagramFill", fill: false },
    ]);
    await flush();
    assert.deepEqual(seen.ranges, [], "the step is not measured again");
    assert.deepEqual(seen.scans, [], "the history is not scanned again");
    assert.equal(h.calls.scans.length, scans);
  } finally {
    h.effects.dispose();
  }
});

test("(e) the scale, the sign and the colour map are in the range's key: each is a new measure of the step, on the same build the layer reuses", async () => {
  const h = await open(FRAME, []);
  try {
    await quiesce(h);
    const seen = recorded(h);
    for (const [e, what] of [
      [{ type: "setLineDiagramScale", scale: 3 }, "the scale"],
      [{ type: "setLineDiagramFlipSign", flipSign: false }, "the sign"],
      [{ type: "setLineDiagramCmap", cmap: "viridis" }, "the colour map"],
    ] as const) {
      const n = seen.ranges.length;
      h.store.dispatch(e);
      await quiesce(h);
      assert.equal(seen.ranges.length, n + 1, `${what}: the step is measured once more`);
    }
  } finally {
    h.effects.dispose();
  }
});

// The reason the scale, the sign and the colour map are in the range's key: `run` passes them to the build, so the layer's call is this build's cache hit.
/** The layer's and the range's builds over `events`' drawing: `fn` counts. */
async function withLayer(events: readonly Event[], fn: (c: { h: H; builds: () => number; quiet: () => Promise<void> }) => Promise<void>): Promise<void> {
  const h = await open(FRAME, events);
  const layer = new LineDiagramLayer(new THREE.PerspectiveCamera());
  const scene = over(h.effects);
  const unsub = h.store.subscribe((s) => layer.sync(s, h.blobs, scene(s, h.blobs)));
  const builds = () => getLineDiagram3DBuildCount(h.store.get().decls);
  const drawn = (): boolean => {
    const s = h.store.get();
    const k = lineDiagramKeysOf(s);
    return k !== null && h.effects.currentLineDiagram()?.key === k.step && s.lineDiagram.stepRange?.context?.startsWith(`${k.step}|`) === true && layer.root.visible && s.lineDiagram.drawnBeams.length > 0;
  };
  const quiet = async () => {
    await until(drawn, "the diagram drawn");
    for (let i = 0; i < 10; i++) await tick();
  };
  try {
    h.store.dispatch(at(0, 0));
    await quiet();
    await fn({ h, builds, quiet });
  } finally {
    unsub();
    layer.dispose();
    h.effects.dispose();
  }
}

test("(e) the layer's build is the range's: one build per scale, sign and colour map change", async () => {
  await withLayer([], async ({ h, builds, quiet }) => {
    for (const [e, what] of [
      [{ type: "setLineDiagramScale", scale: 2 }, "the scale"],
      [{ type: "setLineDiagramFlipSign", flipSign: false }, "the sign"],
      [{ type: "setLineDiagramCmap", cmap: "viridis" }, "the colour map"],
    ] as const) {
      resetLineDiagram3DBuildCount(h.store.get().decls);
      h.store.dispatch(e);
      await quiet();
      assert.equal(builds(), 1, `${what}: one build across the range and the layer`);
    }
  });
});

test("(e) the layer's build is the range's: a scrub builds once per step at a scale that is not 1, a sign and a colour map that are not the default", async () => {
  // Mz flips by default, so unflipped is the drawing that is not the default.
  const drawing: Event[] = [{ type: "setLineDiagramScale", scale: 2 }, { type: "setLineDiagramFlipSign", flipSign: false }, { type: "setLineDiagramCmap", cmap: "viridis" }];
  await withLayer(drawing, async ({ h, builds, quiet }) => {
    const perStep: number[] = [];
    for (const step of [1, 2, 1, 0]) {
      resetLineDiagram3DBuildCount(h.store.get().decls);
      h.store.dispatch(at(0, step));
      await quiet();
      perStep.push(builds());
    }
    assert.deepEqual(perStep, [1, 1, 1, 1], "builds per step over the scrub 1, 2, 1, 0");
  });
});

// ---- invalidatedBy --------------------------------------------------------------------------

/** After `generation` is raised the reader answers with every station value doubled: the file was rewritten. */
function rewritable(h: H) {
  const gen = { n: 0 };
  const realStep = h.host.readStep.bind(h.host);
  h.host.readStep = (async (req: StepReq) => {
    const a = (await realStep(req)) as StepAnswer;
    const ld = (a as { lineDiagram?: { values: Float64Array } | null }).lineDiagram;
    if (gen.n === 0 || !a.ok || !ld) return a;
    return { ...a, lineDiagram: { ...ld, values: ld.values.map((x: number) => x * 2) } } as StepAnswer;
  }) as unknown as typeof h.host.readStep;
  const realScan = h.host.scan.bind(h.host);
  h.host.scan = ((req: ScanReq, progress: never, opts: never) =>
    realScan(req, progress, opts).then((a) => (gen.n === 0 || !a.ok ? a : { ...a, min: (a.min ?? 0) * 2, max: (a.max ?? 0) * 2 }))) as typeof h.host.scan;
  return gen;
}

test("(e) invalidatedBy results: the results file read again measures the same step key on its new data, and scans it again", async () => {
  const h = await open(FRAME, [range("history")]);
  try {
    const gen = rewritable(h);
    await quiesce(h);
    const before = observed(h.store.get());
    assert.ok(before.stepRange && before.stepRange.min !== null && before.scan?.status === "done");
    const scans = h.calls.scans.length;
    gen.n = 1;
    assert.ok(await h.effects.openResults(FRAME[1]));
    h.store.dispatch(at(0, 0));
    await quiesce(h);
    const after = observed(h.store.get());
    assert.equal(after.stepRange?.key, before.stepRange.key, "the same step key");
    assert.equal(after.stepRange?.max, before.stepRange.max! * 2, "the range is of the new read's stations, not the old one's");
    assert.equal(h.calls.scans.length, scans + 1, "the history is scanned again for the file read again");
    assert.equal(after.scan?.max, before.scan!.max! * 2, "the scan is the new read's");
  } finally {
    h.effects.dispose();
  }
});

test("(e) invalidatedBy results, in the step range: the file read again measures the same step key on its new data", async () => {
  const h = await open(FRAME, []);
  try {
    const gen = rewritable(h);
    await quiesce(h);
    const before = observed(h.store.get());
    assert.ok(before.stepRange && before.stepRange.min !== null && before.scan === null);
    // The range kept in the store survives the file read again (the reader's answer is what changed), so the key alone would call it measured.
    gen.n = 1;
    assert.ok(await h.effects.openResults(FRAME[1]));
    h.store.dispatch(at(0, 0));
    await quiesce(h);
    const after = observed(h.store.get());
    assert.equal(after.stepRange?.key, before.stepRange.key, "the same step key");
    assert.equal(after.stepRange?.max, before.stepRange.max! * 2, "the range is of the new read's stations, not the old one's");
  } finally {
    h.effects.dispose();
  }
});

test("(e) a request replaced mid-flight by the file read again is cancelled in main, and the new read's scan is the one that lands", async () => {
  const h = await open(FRAME, []);
  try {
    await quiesce(h);
    const held = holdingScans(h);
    h.store.dispatch(comp("My"));
    h.store.dispatch(range("history"));
    await flush();
    assert.equal(held.length, 1);
    assert.ok(await h.effects.openResults(FRAME[1]));
    h.store.dispatch(at(0, 0));
    await flush();
    assert.ok(h.calls.cancels.includes(held[0]!.req.scanId), "the scan of the file read before is cancelled in main");
    assert.equal(held.length, 2, "and asked again of the file read now");
    held[0]!.answer();
    held[1]!.answer();
    await quiesce(h);
    assert.equal(h.store.get().lineDiagram.scan?.status, "done");
  } finally {
    h.effects.dispose();
  }
});

// ---- (g) the contour's scan and the line diagram's -------------------------------------------

test("(g) the contour's scan and the line diagram's, running together, never cross progress, and never share an id", async () => {
  const h = await open(FRAME, []);
  try {
    await quiesce(h);
    const held = holdingScans(h);
    // Both histories on, for fields not scanned yet.
    dispatchAll(h, [
      { type: "setContourField", field: "DISPLACEMENT", component: "DISPLACEMENT/Uy", source: "nodal" },
      { type: "setContourRange", range: "history" },
      { type: "setColourBy", by: "contour" },
      comp("My"),
      range("history"),
    ]);
    await flush();
    const contour = held.find((x) => x.req.source !== "line");
    const line = held.find((x) => x.req.source === "line");
    assert.ok(contour && line, `both scans are asked: ${JSON.stringify(held.map((x) => [x.req.source, x.req.scanId]))}`);
    assert.notEqual(contour.req.scanId, line.req.scanId, "two scans, two ids");
    const get = () => h.store.get();
    // The bridge fans every report out to every listener; each scan takes its own.
    const report = (id: number, done: number, total: number) => (contour.progress as (p: { scanId: number; done: number; total: number }) => void)({ scanId: id, done, total });
    report(line.req.scanId, 2, 7);
    assert.equal(get().lineDiagram.scan?.done, 2, "the line diagram's report is the line diagram's");
    assert.equal(get().contour.scan?.done, 0, "and not the contour's");
    report(contour.req.scanId, 1, 5);
    assert.equal(get().contour.scan?.done, 1, "the contour's report is the contour's");
    assert.equal(get().lineDiagram.scan?.done, 2, "and not the line diagram's");
    report(line.req.scanId + contour.req.scanId + 99, 4, 4);
    assert.deepEqual([get().contour.scan?.done, get().lineDiagram.scan?.done], [1, 2], "a report for neither is no one's");
    for (const x of held) x.answer();
    await quiesce(h);
    assert.equal(get().lineDiagram.scan?.status, "done");
    assert.equal(get().contour.scan?.status, "done");
  } finally {
    h.effects.dispose();
  }
});

test("(g) every scan one window asks has its own id, across both jobs and across a file read again", async () => {
  const h = await open(FRAME, [range("history")]);
  try {
    await quiesce(h);
    dispatchAll(h, [{ type: "setContourRange", range: "history" }, { type: "setColourBy", by: "contour" }]);
    for (const c of ["My", "Vy", "T", "N", "Mz"] as const) {
      h.store.dispatch(comp(c));
      h.store.dispatch({ type: "setContourField", field: "DISPLACEMENT", component: `DISPLACEMENT/U${c === "My" ? "y" : c === "Vy" ? "z" : "x"}`, source: "nodal" });
      await quiesce(h);
    }
    assert.ok(await h.effects.openResults(FRAME[1]));
    h.store.dispatch(at(0, 0));
    await quiesce(h);
    const ids = h.calls.scans.map((x) => x.scanId);
    assert.ok(ids.length >= 6, `scans were asked: ${ids.length}`);
    assert.equal(new Set(ids).size, ids.length, `no id is used twice: ${ids}`);
  } finally {
    h.effects.dispose();
  }
});
