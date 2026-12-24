// ADR 0145 D5 (S9c): the displacement of the step shown, and the count of drawn
// nodes without one, are a Job (src/effects/deform.ts). The properties
// test/contract/effects.test.ts holds for the element join and stepRead.test.ts
// for the step, on the deformed shape, through the real Effects over a reader
// whose answers the test holds:
//
// (a) path independence: after A -> B -> A settles (steps, stages, the hidden set, the
//     scale, the toggle), the deformed shape's state (`deform.measured`, `deformView`, the
//     banner and the displacement `currentDisplacement()` serves) equals a fresh store
//     and fresh effects that went straight to A; so does A -> B (asked, never landed) -> A
//     after a transient failure at A;
// (b) latest wins: under every completion order of 2-3 held step reads, only the
//     latest request's count lands;
// (c) a persistent failure ends `refused` with its reason, never `loading`, and the banner
//     says why; a transient one is tried again at once. A failed read of the step shown is a
//     refusal too, with the read's reason, and only of that step (#3412);
// (d) the drawn set is the scene's: a step that deactivates elements counts only the nodes
//     of the elements drawn (#3408), as `SceneInputs.drawn` says;
// (e) declared reads: the job's key and run read only the store paths its spec declares, and
//     each `invalidatedBy` read drops the kept value when replaced.
//
// The ratchets (the effects' `queueMicrotask(` and `*Seq`/`*Token`) are in effects.test.ts.
// The oracles are the state and what the effects serve; nothing here reads a private field.

import assert from "node:assert/strict";
import { test } from "node:test";
import { missingDrawnNodes } from "../../src/state/deform.ts";
import { nextSceneInputs, noHeldSources } from "../../src/renderer/sceneInputs.ts";
import { deformNotice, deformView } from "../../src/state/selectors.ts";
import type { Event, State } from "../../src/state/types.ts";
import { NODATA, NODATA_RESULTS, opened, STAGED, STAGED_RESULTS, tick, until } from "../contour/harness.ts";

type H = Awaited<ReturnType<typeof opened>>;
type Req = Parameters<H["host"]["readStep"]>[0];
type Answer = Awaited<ReturnType<H["host"]["readStep"]>>;

const at = (h: H, stage: number, step: number) => h.store.dispatch({ type: "setPhase", at: { kind: "results", stage, step } });
const goto = (h: H, step: number) => h.store.dispatch({ type: "setResultStep", step });
const deformOn = (h: H) => h.store.dispatch({ type: "setDeform", on: true });

async function flush() {
  for (let i = 0; i < 6; i++) await tick();
}

/** Quiescence: the step read settled, the displacement counted (or refused), and every queued landing landed. */
async function quiesce(h: H) {
  await until(() => {
    const s = h.store.get();
    const v = deformView(s);
    return s.resultStep !== null && s.resultStep.status !== "loading" && v.state !== "loading";
  }, "the step read and the displacement to settle");
  await flush();
}

/** The deformed shape's observable state: the slot, what the selectors say of it, the banner and the displacement served. */
function observed(h: H) {
  const s = h.store.get();
  const v = deformView(s);
  const d = h.effects.currentDisplacement();
  return {
    measured: s.deform.measured,
    view: { state: v.state, reason: "reason" in v ? v.reason : null, drawn: "drawn" in v ? v.drawn : null, missing: "missing" in v ? v.missing : null, scale: "scale" in v ? v.scale : null },
    notice: deformNotice(s),
    disp: d && { key: d.key, line: [...d.line.d], lineMissing: [...d.line.missing], tri: [...d.tri.d], triMissing: [...d.tri.missing], edge: [...d.edge.d] },
  };
}

/** Never answers: a step asked and never landed. */
const never = () => new Promise<Answer>(() => undefined);

/** Every step read answered at once from the real reader (`real`) unless `now` says how it goes. */
function reading(h: H) {
  const ctl: { now: ((req: Req) => Answer | Promise<Answer>) | null; real: (req: Req) => Answer | Promise<Answer> } = { now: null, real: h.host.readStep.bind(h.host) };
  h.host.readStep = (req: Req) => (ctl.now ? (ctl.now(req) as Answer) : (ctl.real(req) as Answer));
  return ctl;
}

/** Hold every step read: the test answers each when it chooses. */
function holding(h: H) {
  const real = h.host.readStep.bind(h.host);
  const held: { req: Req; answer: () => void }[] = [];
  h.host.readStep = (req: Req) => new Promise<Answer>((resolve) => held.push({ req, answer: () => resolve(real(req)) })) as unknown as Answer;
  return held;
}

/** `walk` on fresh effects, then straight to its last state on other fresh effects; both settled. */
async function pathVsFresh(walk: (h: H) => Promise<void>, fresh: (h: H) => void, files: readonly [string, string] = [STAGED, STAGED_RESULTS]) {
  const a = await opened(...files);
  const b = await opened(...files);
  try {
    deformOn(a);
    deformOn(b);
    await walk(a);
    await quiesce(a);
    fresh(b);
    await quiesce(b);
    return { path: observed(a), fresh: observed(b) };
  } finally {
    a.effects.dispose();
    b.effects.dispose();
  }
}

/** Make reading the stage's node ids fail as `now` says (a blob evicted, say). */
function nodeIdsFault(h: H) {
  const fault: { now: (() => void) | null } = { now: null };
  const ids = new Set((h.store.get().results?.stages ?? []).flatMap((st) => (st.nodeIds ? [st.nodeIds.id] : [])));
  const real = h.blobs.get.bind(h.blobs);
  h.blobs.get = ((ref: Parameters<typeof real>[0]) => {
    if (fault.now && ids.has(ref.id)) fault.now();
    return real(ref);
  }) as typeof real;
  return fault;
}

const evicted = () => {
  throw new RangeError("node ids evicted");
};

// ---- (a) path independence ------------------------------------------------------------------

test("(a) step 0 -> 2 -> 0 equals a fresh run at step 0", async () => {
  const r = await pathVsFresh(
    async (h) => {
      at(h, 0, 0);
      await quiesce(h);
      goto(h, 2);
      await quiesce(h);
      goto(h, 0);
    },
    (h) => at(h, 0, 0),
  );
  assert.equal(r.fresh.view.state, "ready");
  assert.ok(r.fresh.disp);
  assert.deepEqual(r.path, r.fresh);
});

test("(a) stage 0 step 1 -> stage 2 step 3 -> stage 0 step 1 equals a fresh run (the one entry holds stage 2)", async () => {
  const r = await pathVsFresh(
    async (h) => {
      at(h, 0, 1);
      await quiesce(h);
      at(h, 2, 3);
      await quiesce(h);
      at(h, 0, 1);
    },
    (h) => at(h, 0, 1),
  );
  assert.ok(r.fresh.disp);
  assert.deepEqual(r.path, r.fresh);
});

test("(a) the hidden set: Top hidden -> shown equals a fresh run, and the count follows what is drawn", async () => {
  const files = [NODATA, NODATA_RESULTS] as const;
  let topGroup = "";
  const r = await pathVsFresh(
    async (h) => {
      topGroup = Object.keys(h.store.get().decls).find((p) => p.endsWith("/physical_group/Top"))!;
      at(h, 1, 1);
      await quiesce(h);
      assert.equal(observed(h).view.state, "partial", "Top's nodes have no displacement");
      h.store.dispatch({ type: "setHidden", decls: [topGroup], hidden: true });
      await quiesce(h);
      assert.equal(observed(h).view.state, "ready", "hidden, they are not drawn nodes");
      h.store.dispatch({ type: "setHidden", decls: [topGroup], hidden: false });
    },
    (h) => at(h, 1, 1),
    files,
  );
  assert.equal(r.fresh.view.state, "partial");
  assert.deepEqual(r.path, r.fresh);
});

test("(a) scale 2 -> 5 -> 2 and the toggle off -> on equal a fresh run; the displacement is not made again for them", async () => {
  const r = await pathVsFresh(
    async (h) => {
      at(h, 0, 1);
      await quiesce(h);
      const first = h.effects.currentDisplacement();
      h.store.dispatch({ type: "setDeformScale", scale: 5 });
      await quiesce(h);
      assert.equal(h.effects.currentDisplacement(), first, "the scale is applied at draw time: the displacement is the same");
      h.store.dispatch({ type: "setDeformScale", scale: 2 });
      h.store.dispatch({ type: "setDeform", on: false });
      await quiesce(h);
      h.store.dispatch({ type: "setDeform", on: true });
      await quiesce(h);
      assert.equal(h.effects.currentDisplacement(), first, "off and on again: the one entry still serves it");
    },
    (h) => {
      at(h, 0, 1);
      h.store.dispatch({ type: "setDeformScale", scale: 2 });
    },
  );
  assert.deepEqual(r.path, r.fresh);
});

test("(a) A fails (a persistent fault) -> the fault clears -> B asked and never landed -> A equals a fresh run at A", async (t) => {
  t.mock.method(console, "error", () => undefined);
  const r = await pathVsFresh(
    async (h) => {
      const fault = nodeIdsFault(h);
      const ctl = reading(h);
      fault.now = evicted;
      at(h, 0, 1);
      await until(() => h.store.get().deform.measured?.error !== undefined, "the displacement to fail");
      fault.now = null;
      // B is asked and never lands: the failure at A must not outlive it.
      ctl.now = never;
      goto(h, 2);
      await flush();
      ctl.now = null;
      goto(h, 1);
    },
    (h) => at(h, 0, 1),
  );
  assert.equal(r.fresh.view.state, "ready");
  assert.equal(r.path.measured?.error, undefined, "no failure left from the fault that cleared");
  assert.deepEqual(r.path, r.fresh);
});

test("(a) the displacement is served in the pass the step lands, before its count lands: no frame waits on the landing", async () => {
  const h = await opened(STAGED, STAGED_RESULTS);
  try {
    deformOn(h);
    const seen: { state: string; served: boolean }[] = [];
    // Subscribed after the effects' listeners: it sees the pass the step landed in, once the job has run.
    h.store.subscribe((s, prev) => {
      if (s.resultStep?.status === "ready" && prev.resultStep?.status !== "ready") seen.push({ state: deformView(s).state, served: h.effects.currentDisplacement() !== null });
    });
    at(h, 0, 1);
    await quiesce(h);
    assert.deepEqual(seen, [{ state: "loading", served: true }], "the count is still to land, and the displacement is already here");
    assert.equal(deformView(h.store.get()).state, "ready");
  } finally {
    h.effects.dispose();
  }
});

// ---- (b) latest wins ------------------------------------------------------------------------

/** Every ordering of `xs`. */
function permutations<T>(xs: readonly T[]): T[][] {
  if (xs.length <= 1) return [[...xs]];
  return xs.flatMap((x, i) => permutations([...xs.slice(0, i), ...xs.slice(i + 1)]).map((p) => [x, ...p]));
}

for (const steps of [
  [1, 2],
  [1, 2, 3],
  [1, 2, 1],
]) {
  const latest = steps.at(-1)!;
  const distinct = new Set(steps).size;
  for (const order of permutations(Array.from({ length: distinct }, (_, i) => i))) {
    test(`(b) latest wins: asked steps ${steps.join(" -> ")}, reads answered in order ${order.join(",")}`, async () => {
      const h = await opened(STAGED, STAGED_RESULTS);
      try {
        deformOn(h);
        const held = holding(h);
        const landed: string[] = [];
        h.store.subscribe((s, prev) => {
          if (s.deform.measured !== prev.deform.measured && s.deform.measured) landed.push(s.deform.measured.key);
        });
        at(h, 2, steps[0]!);
        await flush();
        for (const k of steps.slice(1)) {
          goto(h, k);
          await flush();
        }
        assert.equal(held.length, distinct, "one step read per distinct step");
        for (const i of order) {
          held[i]?.answer();
          await flush();
        }
        await quiesce(h);
        const s = h.store.get();
        const v = deformView(s);
        assert.equal(v.state, "ready");
        assert.ok(v.state === "ready");
        assert.match(v.keys.count, new RegExp(`\\|stage_2\\|${latest}\\|`), "the count is for the latest step");
        assert.deepEqual(landed, [v.keys.count], `only the latest request's count lands: ${JSON.stringify(landed)}`);
        assert.equal(h.effects.currentDisplacement()?.key, v.keys.disp);
      } finally {
        h.effects.dispose();
      }
    });
  }
}

// ---- (c) failures ---------------------------------------------------------------------------

test("(c) a persistent failure ends refused with its reason, never loading, and the banner says why", async (t) => {
  t.mock.method(console, "error", () => undefined);
  const h = await opened(STAGED, STAGED_RESULTS);
  try {
    deformOn(h);
    const fault = nodeIdsFault(h);
    fault.now = evicted;
    at(h, 0, 1);
    await quiesce(h);
    const s = h.store.get();
    const v = deformView(s);
    assert.equal(v.state, "refused", `not "loading": ${JSON.stringify(v.state)}`);
    assert.ok(v.state === "refused");
    assert.equal(v.reason, "RangeError: node ids evicted");
    assert.equal(deformNotice(s), "Deformed shape not drawn: RangeError: node ids evicted.");
    assert.equal(h.effects.currentDisplacement(), null, "no displacement for a key that failed");
    // The same key asked again (the toggle off and on, after the fault clears) is tried again, as a fresh run would be.
    fault.now = null;
    h.store.dispatch({ type: "setDeform", on: false });
    await flush();
    h.store.dispatch({ type: "setDeform", on: true });
    await quiesce(h);
    assert.equal(deformView(h.store.get()).state, "ready");
  } finally {
    h.effects.dispose();
  }
});

test("(c) a step read without the displacement refuses with that reason; a transient fault is tried again at once", async (t) => {
  t.mock.method(console, "error", () => undefined);
  const h = await opened(STAGED, STAGED_RESULTS);
  try {
    deformOn(h);
    const ctl = reading(h);
    ctl.now = async (req) => {
      const a = (await ctl.real({ ...req })) as Answer & { nodal?: Record<string, unknown> };
      if (a.ok) delete a.nodal?.["displacement_y"];
      return a;
    };
    at(h, 0, 1);
    await quiesce(h);
    const v = deformView(h.store.get());
    assert.ok(v.state === "refused");
    assert.equal(v.reason, "the step data has no displacement_y");
    ctl.now = null;
    const fault = nodeIdsFault(h);
    let n = 0;
    fault.now = () => {
      if (n++ === 0) evicted();
    };
    goto(h, 2);
    await quiesce(h);
    assert.equal(deformView(h.store.get()).state, "ready", "one throw is retried, not a refusal");
    assert.equal(h.store.get().deform.measured?.error, undefined);
  } finally {
    h.effects.dispose();
  }
});

// ---- (c) a failed read of the step shown (#3412) --------------------------------------------

/** Answer the read of step `bad` with a refusal; every other step is read. */
function failingStep(h: H, bad: number) {
  const ctl = reading(h);
  ctl.now = (req) => (req.step === bad ? ({ ok: false, seq: req.seq, error: "the step is truncated" } as Answer) : ctl.real(req));
  return ctl;
}

const stepFailed = (h: H) => until(() => h.store.get().resultStep?.status === "failed", "the step read to fail");

test("(c) a failed step read refuses the deformed shape with the read's reason, never loading; another step then works", async () => {
  const h = await opened(STAGED, STAGED_RESULTS);
  try {
    deformOn(h);
    failingStep(h, 1);
    at(h, 0, 1);
    await stepFailed(h);
    await flush();
    const s = h.store.get();
    assert.deepEqual(deformView(s), { state: "refused", reason: "the step is truncated" });
    assert.equal(deformNotice(s), "Deformed shape not drawn: the step is truncated.");
    assert.equal(h.effects.currentDisplacement(), null);
    goto(h, 2);
    await quiesce(h);
    assert.equal(deformView(h.store.get()).state, "ready");
    assert.equal(deformNotice(h.store.get()), null);
  } finally {
    h.effects.dispose();
  }
});

test("(c) a failed step read of a step already counted refuses it: a count of an earlier read does not stand", async () => {
  const h = await opened(STAGED, STAGED_RESULTS);
  try {
    deformOn(h);
    at(h, 0, 1);
    await quiesce(h);
    assert.equal(deformView(h.store.get()).state, "ready");
    // The same step read again (something else asked of it) and refused: the count's key does not name what is read.
    h.store.dispatch({ type: "resultStep", status: { stage: 0, step: 1, status: "failed", error: "the step is truncated", key: "another read of step 1" } });
    assert.deepEqual(deformView(h.store.get()), { state: "refused", reason: "the step is truncated" });
  } finally {
    h.effects.dispose();
  }
});

test("(c) a step still loading after an older step's failed read is loading, with no notice", async () => {
  const h = await opened(STAGED, STAGED_RESULTS);
  try {
    deformOn(h);
    const ctl = failingStep(h, 1);
    at(h, 0, 1);
    await stepFailed(h);
    ctl.now = never;
    goto(h, 2);
    await flush();
    const s = h.store.get();
    assert.equal(s.resultStep?.status, "loading");
    assert.equal(deformView(s).state, "loading");
    assert.equal(deformNotice(s), null);
  } finally {
    h.effects.dispose();
  }
});

test("(a) step A's read fails -> B -> A with the fault cleared equals a fresh run at A", async () => {
  const r = await pathVsFresh(
    async (h) => {
      const ctl = failingStep(h, 1);
      at(h, 0, 1);
      await stepFailed(h);
      ctl.now = null;
      goto(h, 2);
      await quiesce(h);
      goto(h, 1);
    },
    (h) => at(h, 0, 1),
  );
  assert.equal(r.fresh.view.state, "ready");
  assert.deepEqual(r.path, r.fresh);
});

// ---- (d) the drawn set is the scene's (#3408) -----------------------------------------------

test("(d) a step that deactivates elements counts the nodes of the elements drawn, as SceneInputs.drawn does", async () => {
  const h = await opened(STAGED, STAGED_RESULTS);
  try {
    deformOn(h);
    const s0 = h.store.get();
    // The femIds and tags of every element, every other one deactivated by the step.
    const ids: number[] = [];
    for (const d of Object.values(s0.decls)) {
      const el = d.element;
      if (el?.femId != null) ids.push(el.femId);
      for (const m of el?.metas ?? []) ids.push(m.tag);
    }
    const all = Float64Array.from([...new Set(ids)].sort((a, b) => a - b));
    assert.ok(all.length > 1);
    const ctl = reading(h);
    const withActivity = (active: (i: number) => number) => {
      ctl.now = async (req) => ({ ...((await ctl.real({ ...req })) as Answer), elementActive: { ids: all, active: Uint8Array.from(all, (_, i) => active(i)) } }) as Answer;
    };
    const drawnOf = (s: State) => {
      const scene = nextSceneInputs(null, s, h.blobs, { ...noHeldSources(), step: () => h.effects.currentStep() });
      const d = h.effects.currentDisplacement()!;
      const mesh = s.mesh!;
      return missingDrawnNodes(h.blobs.get(mesh.vertexNodes.line) as Float64Array, h.blobs.get(mesh.vertexNodes.tri) as Float64Array, d.line.missing, d.tri.missing, scene.drawn!.lineMap, scene.drawn!.triMap).drawn;
    };
    // Every element active: the baseline count.
    withActivity(() => 1);
    at(h, 2, 1);
    await quiesce(h);
    const full = deformView(h.store.get());
    assert.ok(full.state === "ready" || full.state === "partial");
    const fullDrawn = "drawn" in full ? full.drawn : -1;
    assert.equal(fullDrawn, drawnOf(h.store.get()));
    // Half of the elements deactivated by the step.
    withActivity((i) => i % 2);
    goto(h, 2);
    await quiesce(h);
    const half = deformView(h.store.get());
    assert.ok(half.state === "ready" || half.state === "partial");
    const halfDrawn = "drawn" in half ? half.drawn : -1;
    assert.ok(halfDrawn < fullDrawn, `fewer nodes are drawn: ${halfDrawn} of ${fullDrawn}`);
    assert.equal(halfDrawn, drawnOf(h.store.get()), "the count agrees with what the scene draws");
    // Every element deactivated: nothing is drawn, so no node is counted.
    withActivity(() => 0);
    goto(h, 3);
    await quiesce(h);
    const none = deformView(h.store.get());
    assert.ok(none.state === "ready" && none.drawn === 0, JSON.stringify(none.state));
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

test("(e) the deform job's key and run read only the store paths its spec declares", async () => {
  const { deformJob } = await import("../../src/effects/deform.ts");
  for (const [files, hide] of [
    [[STAGED, STAGED_RESULTS], false],
    [[NODATA, NODATA_RESULTS], true],
  ] as const) {
    const h = await opened(...files);
    try {
      deformOn(h);
      at(h, 1, 1);
      if (hide) {
        // A hidden physical group, and an element picked off: both rules of what is drawn.
        const top = Object.keys(h.store.get().decls).find((p) => p.endsWith("/physical_group/Top"))!;
        h.store.dispatch({ type: "setHidden", decls: [top], hidden: true });
      }
      await quiesce(h);
      const spec = deformJob(h.blobs, () => h.effects.currentStep());
      const { state, paths } = recording(h.store.get());
      const key = spec.key(state);
      assert.ok(key, "a deformed step is shown");
      const v = await spec.run(state, key);
      assert.ok(v.disp.tri.d.length > 0);
      const declared = spec.reads;
      // A path is declared when a declared read is it or holds it, or when it is a step on the way to one.
      const undeclared = [...paths].filter((p) => !declared.some((d) => p === d || p.startsWith(`${d}.`) || (d.startsWith(`${p}.`) && !p.endsWith(".*"))));
      assert.deepEqual(undeclared, [], "the deform job reads store paths its spec does not declare: add them to deformJob's reads");
      for (const p of spec.invalidatedBy ?? []) assert.ok(declared.includes(p), `${p} invalidates the kept value, so it is a declared read`);
    } finally {
      h.effects.dispose();
    }
  }
});

test("(e) the key follows the declared reads only: a node size or a contour unit does not make the displacement again", async () => {
  const h = await opened(STAGED, STAGED_RESULTS);
  try {
    deformOn(h);
    at(h, 0, 1);
    await quiesce(h);
    const first = h.effects.currentDisplacement();
    assert.ok(first);
    const measured = h.store.get().deform.measured;
    h.store.dispatch({ type: "setNodeSize", size: 3, auto: false });
    h.store.dispatch({ type: "setContourUnits", unit: "kN" } as never);
    await flush();
    assert.equal(h.effects.currentDisplacement(), first);
    assert.equal(h.store.get().deform.measured, measured, "no new count");
  } finally {
    h.effects.dispose();
  }
});

test("(e) a hide keeps the displacement object and counts the nodes again", async () => {
  const h = await opened(NODATA, NODATA_RESULTS);
  try {
    deformOn(h);
    at(h, 1, 1);
    await quiesce(h);
    const first = h.effects.currentDisplacement();
    const measured = h.store.get().deform.measured;
    assert.ok(first && measured);
    const top = Object.keys(h.store.get().decls).find((p) => p.endsWith("/physical_group/Top"))!;
    h.store.dispatch({ type: "setHidden", decls: [top], hidden: true });
    await quiesce(h);
    const second = h.effects.currentDisplacement();
    assert.equal(second, first, "the same step, mesh and keys: the displacement is not made again");
    assert.notEqual(h.store.get().deform.measured, measured);
    assert.notEqual(h.store.get().deform.measured?.key, measured.key, "the count is for the hidden set");
    assert.equal(deformView(h.store.get()).state, "ready");
  } finally {
    h.effects.dispose();
  }
});

// Each `invalidatedBy` read, replaced while the key holds, drops the kept value and counts the drawn nodes again (a new
// `deform.measured`); only another mesh makes the displacement itself again. The model read again with the same mesh blobs
// is the one way to replace them without changing the key (a real re-read mints new blobs).
for (const path of ["decls", "sequence", "stageElements", "definitions", "mesh"] as const) {
  test(`(e) invalidatedBy ${path}: the read replaced with the same key counts again`, async () => {
    const h = await opened(STAGED, STAGED_RESULTS);
    try {
      deformOn(h);
      const events: Event[] = [];
      const dispatch = h.store.dispatch.bind(h.store);
      h.store.dispatch = (e: Event) => (events.push(e), dispatch(e));
      assert.ok(await h.effects.open(STAGED));
      const loaded = events.filter((e) => e.type === "fileLoaded" && e.artifact === "model").at(-1);
      assert.ok(loaded && loaded.type === "fileLoaded" && loaded.artifact === "model");
      at(h, 0, 1);
      await quiesce(h);
      const first = h.effects.currentDisplacement();
      const measured = h.store.get().deform.measured;
      const key = deformView(h.store.get());
      assert.ok(first && measured);
      const load = loaded.load as unknown as Record<string, unknown>;
      const old = load[path] as object;
      // The same blobs, the read replaced by an equal copy.
      const copy = Array.isArray(old) ? [...old] : { ...old };
      dispatch({ type: "fileLoaded", artifact: "model", load: { ...load, [path]: copy } } as unknown as Event);
      await quiesce(h);
      const after = deformView(h.store.get());
      assert.deepEqual("keys" in after && after.keys, "keys" in key && key.keys, "the key did not change");
      assert.notEqual(h.store.get().deform.measured, measured, `${path} replaced: the drawn nodes are counted again`);
      if (path === "mesh") assert.notEqual(h.effects.currentDisplacement(), first, "another mesh: the displacement is made again");
      else assert.equal(h.effects.currentDisplacement(), first, "the same mesh and step: the displacement is kept");
      assert.equal(deformView(h.store.get()).state, "ready");
    } finally {
      h.effects.dispose();
    }
  });
}

// ---- (c) a failed read leaves the other reasons alone (#3412) -------------------------------

test("(c) with the deformed shape off, a failed step read is off and says nothing", async () => {
  const h = await opened(STAGED, STAGED_RESULTS);
  try {
    failingStep(h, 1);
    at(h, 0, 1);
    await stepFailed(h);
    assert.deepEqual(deformView(h.store.get()), { state: "off" });
    assert.equal(deformNotice(h.store.get()), null);
  } finally {
    h.effects.dispose();
  }
});

test("(c) a user result, a difference and a compare result refuse with their own reason over a failed read's", async () => {
  const h = await opened(STAGED, STAGED_RESULTS);
  try {
    deformOn(h);
    failingStep(h, 1);
    at(h, 0, 1);
    await stepFailed(h);
    const s = h.store.get();
    const reason = (x: State) => {
      const v = deformView(x);
      assert.ok(v.state === "refused", v.state);
      return v.reason;
    };
    assert.equal(reason(s), "the step is truncated");
    const contour = { ...s, visibility: { ...s.visibility, colourBy: "contour" as const } };
    assert.match(reason({ ...contour, contour: { ...s.contour, source: "user" as const } }), /^a user result is shown as a contour only/);
    assert.match(reason({ ...contour, variants: { ...s.variants, shown: { name: "footfall", component: "ratio" } } }), /^a compare variant's user result is shown/);
    assert.match(reason({ ...s, variants: { ...s.variants, difference: {} as never } }), /^the difference of two variants is shown/);
  } finally {
    h.effects.dispose();
  }
});
