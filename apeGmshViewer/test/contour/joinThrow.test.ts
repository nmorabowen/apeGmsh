// VR5-j4 (#3329, with the card amendment): a throw inside the element join
// never escapes the store listener. A first throw for a key is retried; a
// second in a row fails closed with one refused verdict, which stands while the
// key holds. ADR 0145 D5 (S9a) moved the join onto effects/job.ts: the retry
// runs at once instead of on the next event, and a key asked again (F -> nodal
// -> F) is tried again, as a fresh run at F would be.
//
// `Effects.syncJoin` reads the groups' element-id blobs, joins them to the
// model's cells and checks the extrapolation. Any of these can throw (the
// `TypeError` for a non-f64 id blob is the one in the source). Before the
// fix the throw left `Store.dispatch` from inside the Effects' listener, so
// a listener subscribed after the Effects (the Viewport, src/renderer/app.ts)
// did not run, and with nothing landed the next state-changing dispatch tried
// and threw again (Fable's review of #3327, item 2). The view sat on "the
// element rows are being joined to the mesh".
//
// The oracle is the state and store-side counts: a listener subscribed after
// the Effects runs once for every dispatch that changed the state, the
// verdicts that land are counted, and the faulted blob reads are counted.
// There is no counter in src.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { test } from "node:test";
import { contourView, elementJoinKey } from "../../src/state/selectors.ts";
import type { Blob } from "../../src/state/blobs.ts";
import type { BlobRef, ModelLoad, State } from "../../src/state/types.ts";
import { harness, tick, until } from "./harness.ts";

const fx = (name: string) => fileURLToPath(new URL(`../../fixtures/${name}`, import.meta.url));
// VR5-j7: the still-naming rule for a refused element contour, read from the harness source (not imported: it is renderer code).
const HARNESS = readFileSync(new URL("../../src/renderer/harness/results.ts", import.meta.url), "utf8");
const STILL_RULE = /v\.state === "refused" \? `elements-1-refused-\$\{v\.code\}`/;
const SOLID = fx("elem_solid.h5");
const SOLID_RESULTS = fx("elem_solid.results.h5");

type H = ReturnType<typeof harness>;

/** The element-id blob ids of the stage's Gauss groups. */
function idBlobs(s: State): Set<string> {
  const at = s.phase.at as { kind: "results"; stage: number };
  const st = s.results!.stages[at.stage]!;
  return new Set(st.gauss.flatMap((g) => (g.elementIds ? [g.elementIds.id] : [])));
}

/**
 * Open the solid at stage 0, colour by contour, and subscribe a listener after
 * the Effects, as the Viewport is. `fault(ref, real)` decides what reading one
 * of this read's element-id blobs does: return a blob, or throw. A re-read
 * makes new blobs, which read normally.
 *
 * Every dispatch (the test's and the Effects' own) goes through a wrapper that
 * counts the ones that changed the state, and records a throw out of the store
 * instead of letting it escape: main's behaviour is measured, not crashed on.
 *
 * `load` is the model load the effects dispatched, kept so a test can land the
 * same model again with other `decls` (VR5-j5, #3330).
 */
async function solid(fault: (ref: BlobRef, real: (r: BlobRef) => Blob) => Blob) {
  const h = harness();
  let load: ModelLoad | null = null;
  const loading = h.store.dispatch.bind(h.store);
  h.store.dispatch = (e) => {
    if (e.type === "fileLoaded" && e.artifact === "model") load = e.load as ModelLoad;
    if (e.type === "setLoaded" && e.model) load = e.model;
    loading(e);
  };
  if (!(await h.effects.open(SOLID))) throw new Error(`model ${SOLID} did not load`);
  if (!(await h.effects.openResults(SOLID_RESULTS))) throw new Error(`results ${SOLID_RESULTS} did not load`);
  assert.ok(load, "the model's load was dispatched");
  const real = h.blobs.get.bind(h.blobs);
  h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 0, step: 0 } });
  const ids = idBlobs(h.store.get());
  assert.ok(ids.size > 0, "the fixture's element field has verified element ids");
  const n = { changed: 0, later: 0, verdicts: 0, faulted: 0, thrown: [] as unknown[] };
  h.blobs.get = (ref: BlobRef) => {
    if (!ids.has(ref.id)) return real(ref);
    n.faulted++;
    return fault(ref, real);
  };
  const dispatch = h.store.dispatch.bind(h.store);
  h.store.dispatch = (e) => {
    const before = h.store.get();
    try {
      dispatch(e);
    } catch (err) {
      n.thrown.push(err);
    }
    if (h.store.get() !== before) n.changed++;
  };
  h.store.subscribe((next, prev) => {
    n.later++;
    if (next.contour.join !== null && next.contour.join !== prev.contour.join) n.verdicts++;
  });
  h.store.dispatch({ type: "setColourBy", by: "contour" });
  return { h, n, load: load as unknown as ModelLoad };
}

const settle = async () => {
  for (let i = 0; i < 5; i++) await tick();
};

const viewOf = (h: H) => contourView(h.store.get()) as { state: string; code?: string; reason?: string };

const pickF = (h: H) => h.store.dispatch({ type: "setContourField", field: "stress", component: "stress_xx", source: "element" });
const pickNodal = (h: H) => h.store.dispatch({ type: "setContourField", field: "displacement", component: "displacement_x", source: "nodal" });

/** Five state-changing dispatches while the element field stays picked, each in its own event turn. */
const FIVE = [
  { type: "setContourGauss", mode: "cell_averaged" },
  { type: "setContourGauss", mode: "cell" },
  { type: "setContourField", field: "stress", component: "stress_yy", source: "element" },
  { type: "setContourField", field: "stress", component: "stress_xx", source: "element" },
  { type: "setContourGauss", mode: "cell_averaged" },
] as const;

/** A thrown value that cannot be made a string: `String(x)` throws (no `toString`, no `Symbol.toPrimitive`). */
const UNPRINTABLE: unknown = Object.create(null);

/** The `console.error` calls an effect made for `where` (the first argument names it), with the value logged. */
const logged = (calls: readonly { arguments: unknown[] }[], where: RegExp) => calls.filter((c) => typeof c.arguments[0] === "string" && where.test(c.arguments[0])).map((c) => c.arguments[1]);

const FAULTS: { name: string; reason: RegExp; fault: (ref: BlobRef) => Blob }[] = [
  { name: "a non-f64 id blob, the TypeError in syncJoin", reason: /\(TypeError: element contour: .* is not f64\)/, fault: (ref) => new Float32Array(ref.shape[0] ?? 0) },
  {
    name: "an error thrown while the ids are read",
    reason: /\(RangeError: id blob evicted\)/,
    fault: () => {
      throw new RangeError("id blob evicted");
    },
  },
  {
    name: "a thrown value String() cannot print",
    reason: /\(unknown error\)/,
    fault: () => {
      throw UNPRINTABLE;
    },
  },
];

for (const { name, reason, fault } of FAULTS) {
  test(`VR5-j4: a persistent throw in the join (${name}) lands one refused verdict, and a later listener runs on every dispatch`, async (t) => {
    const log = t.mock.method(console, "error", () => undefined);
    const { h, n } = await solid(fault);
    const ran = () => `the later listener ran ${n.later} times for ${n.changed} state changes; ${n.thrown.length} throw(s) left the store`;
    try {
      pickF(h);
      await settle();
      for (const e of FIVE) {
        h.store.dispatch(e);
        await settle();
      }
      assert.equal(n.thrown.length, 0, ran());
      assert.equal(n.later, n.changed, ran());
      assert.equal(n.verdicts, 1, "exactly one verdict lands for the key");
      assert.equal(n.faulted, 2, "tried twice (one blob per group, one group), then not again while the refusal is shown");
      const s = h.store.get();
      const j = s.contour.join;
      assert.ok(j && !j.ok, "the verdict is a refusal");
      assert.equal(j.key, elementJoinKey(s));
      assert.equal(j.code, "join-failed", "a thrown join is not an unknown id (VR5-j7)");
      assert.match(j.reason, reason, `the reason names the error: ${j.reason}`);
      const v = viewOf(h);
      assert.equal(v.state, "refused", `the view refuses, not "being joined": ${v.state} ${JSON.stringify(v.reason ?? "")}`);
      assert.match(v.reason!, reason);
      // VR5-j7: the agent still, named by harness/results.ts `captureElements` from the view's code.
      assert.ok(STILL_RULE.test(HARNESS), "captureElements names a refused still `elements-1-refused-${v.code}`");
      assert.equal(`elements-1-refused-${v.code}`, "elements-1-refused-join-failed");
      // Both throws are logged with the value thrown (an Error keeps its stack).
      const values = logged(log.mock.calls, /join to the mesh threw/);
      assert.equal(values.length, 2, "each throw is logged once");
      for (const x of values) {
        if (x instanceof Error) assert.ok(x.stack, "the stack reaches the log");
        else assert.equal(x, UNPRINTABLE);
      }
    } finally {
      h.effects.dispose();
    }
  });
}

test("VR5-j4, ADR 0145 D5: a refusal stands while the key holds; F -> nodal -> F tries F again, as a fresh run would, and a re-read joins", async (t) => {
  t.mock.method(console, "error", () => undefined);
  const { h, n } = await solid(() => {
    throw new RangeError("id blob evicted");
  });
  try {
    pickF(h);
    await until(() => h.store.get().contour.join !== null, "the refusal");
    const refused = h.store.get().contour.join;
    const key = elementJoinKey(h.store.get());
    assert.ok(refused && !refused.ok);
    assert.equal(n.faulted, 2);
    // The same key asked again is a new request: tried twice, and the persisting fault refuses it again.
    pickNodal(h);
    assert.equal(h.store.get().contour.join, null, "leaving the element field drops its verdict");
    pickF(h);
    assert.equal(elementJoinKey(h.store.get()), key);
    await until(() => viewOf(h).state === "refused", "the refusal shown again");
    assert.equal(n.faulted, 4, "F asked again is tried again (twice), as a fresh run at F");
    assert.equal(n.verdicts, 2);
    assert.match((h.store.get().contour.join as { reason: string }).reason, /RangeError: id blob evicted/);
    // A re-read changes the key (its blobs read normally here): the join is tried, and joins.
    assert.ok(await h.effects.openResults(SOLID_RESULTS));
    h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 0, step: 0 } });
    await until(() => h.store.get().contour.join?.ok === true && viewOf(h).state === "element", "F joined on the re-read");
    assert.notEqual(elementJoinKey(h.store.get()), key);
    assert.deepEqual(n.thrown, []);
    assert.equal(n.later, n.changed);
  } finally {
    h.effects.dispose();
  }
});

test("VR5-j4, ADR 0145 D5: a single transient throw is retried at once and lands no refusal; no later event is needed", async (t) => {
  t.mock.method(console, "error", () => undefined);
  let fail = true;
  const { h, n } = await solid((ref, real) => {
    if (fail) {
      fail = false;
      throw new Error("transient read fault");
    }
    return real(ref);
  });
  try {
    pickF(h);
    // Within the pick's own listener: the try that threw and the retry, which read the ids normally.
    assert.equal(n.faulted, 2, "the pick tried the join, it threw, and the retry ran at once");
    assert.equal(h.store.get().contour.join, null, "the verdict lands after the listener, never inside it");
    await until(() => h.store.get().contour.join?.ok === true && viewOf(h).state === "element", "F joined after the fault");
    await settle();
    assert.equal(n.verdicts, 1, "the only verdict that landed is the join: the first throw queued nothing");
    assert.deepEqual(n.thrown, []);
    assert.equal(n.later, n.changed);
  } finally {
    h.effects.dispose();
  }
});

test("VR5-j4: a join that succeeds resets the count: throw, join, throw refuses nothing", async (t) => {
  t.mock.method(console, "error", () => undefined);
  // Armed, the next read of an id blob throws once and disarms.
  let armed = false;
  const { h, n, load } = await solid((ref, real) => {
    if (armed) {
      armed = false;
      throw new RangeError("one read fault");
    }
    return real(ref);
  });
  let refusals = 0;
  h.store.subscribe((next, prev) => {
    if (next.contour.join !== prev.contour.join && next.contour.join?.ok === false) refusals++;
  });
  try {
    armed = true;
    pickF(h);
    assert.equal(armed, false, "the pick's join threw");
    const key = elementJoinKey(h.store.get());
    h.store.dispatch({ type: "setContourGauss", mode: "cell_averaged" });
    await until(() => h.store.get().contour.join?.ok === true, "F joined after the first throw");
    // The same key, joined again: one throw, which must count as the first. VR5-j5 (#3330) keeps
    // the verdict, so F -> nodal -> F alone would land it without joining; the model landed again
    // with new `decls` (same mesh, so the same key) is what makes the join run again.
    pickNodal(h);
    const decls = h.store.get().decls;
    h.store.dispatch({ type: "fileLoaded", artifact: "model", load: { ...load, decls: { ...load.decls } } });
    assert.notEqual(h.store.get().decls, decls, "the model's decls are a new object");
    armed = true;
    pickF(h);
    assert.equal(armed, false, "the re-pick's join threw");
    assert.equal(elementJoinKey(h.store.get()), key);
    assert.equal(h.store.get().contour.join, null);
    h.store.dispatch({ type: "setContourGauss", mode: "cell" });
    await until(() => h.store.get().contour.join?.ok === true && viewOf(h).state === "element", "F joined after the second throw");
    await settle();
    assert.equal(refusals, 0, "a throw after a join that succeeded is a first throw again: no refusal");
    assert.equal(n.verdicts, 2);
    assert.equal(n.thrown.length, 0);
  } finally {
    h.effects.dispose();
  }
});

test("VR5-j4: a history scan whose start throws fails once for its key, and a later listener runs on every dispatch", async (t) => {
  const log = t.mock.method(console, "error", () => undefined);
  // Armed after the join, every read of an id blob throws: `planFor` (the node topology's plan) cannot be built.
  let armed = false;
  const { h, n } = await solid((ref, real) => {
    if (armed) throw new RangeError("plan ids evicted");
    return real(ref);
  });
  let failures = 0;
  h.store.subscribe((next, prev) => {
    if (next.contour.scan !== prev.contour.scan && next.contour.scan?.status === "failed") failures++;
  });
  const ran = () => `the later listener ran ${n.later} times for ${n.changed} state changes; ${n.thrown.length} throw(s) left the store`;
  try {
    pickF(h);
    await until(() => h.store.get().contour.join?.ok === true && viewOf(h).state === "element", "F joined");
    await settle();
    armed = true;
    h.store.dispatch({ type: "setContourGauss", mode: "node" });
    await settle();
    h.store.dispatch({ type: "setContourRange", range: "history" });
    await settle();
    assert.equal(viewOf(h).state, "element", `the node view is drawable: ${JSON.stringify(viewOf(h).reason ?? "")}`);
    const tries = n.faulted;
    for (let i = 0; i < 10; i++) {
      h.store.dispatch({ type: "setDeformScale", scale: 2 + i });
      await settle();
    }
    assert.equal(n.thrown.length, 0, ran());
    assert.equal(n.later, n.changed, ran());
    assert.equal(n.faulted, tries, "the scan is not tried again while its failure is shown");
    const scan = h.store.get().contour.scan;
    assert.ok(scan && scan.status === "failed", `the scan failed: ${JSON.stringify(scan)}`);
    assert.match(scan.error ?? "", /could not start \(RangeError: plan ids evicted\)/);
    assert.equal(failures, 1, "one failure lands for the key");
    assert.ok(logged(log.mock.calls, /history scan could not start/).length >= 1, "the scan start's throw is logged");
    assert.ok(logged(log.mock.calls, /step range threw/).length >= 1, "the step range's throw is logged");
  } finally {
    h.effects.dispose();
  }
});
