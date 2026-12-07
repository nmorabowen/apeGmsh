// VR5-j4 (#3329): a throw inside the element join fails closed, once per key,
// and never escapes the store listener.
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
// The oracle is the state and two store-side counts: a listener subscribed
// after the Effects runs once for every dispatch that changed the state,
// exactly one refused verdict lands for the key, and its reason names the
// error. There is no counter in src.

import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import { test } from "node:test";
import { contourView, elementJoinKey } from "../../src/state/selectors.ts";
import type { Blob } from "../../src/state/blobs.ts";
import type { BlobRef, State } from "../../src/state/types.ts";
import { opened, tick, until } from "./harness.ts";

const fx = (name: string) => fileURLToPath(new URL(`../../fixtures/${name}`, import.meta.url));
const SOLID = fx("elem_solid.h5");
const SOLID_RESULTS = fx("elem_solid.results.h5");

type H = Awaited<ReturnType<typeof opened>>;

/** The element-id blob ids of the stage's Gauss groups. */
function idBlobs(s: State): Set<string> {
  const at = s.phase.at as { kind: "results"; stage: number };
  const st = s.results!.stages[at.stage]!;
  return new Set(st.gauss.flatMap((g) => (g.elementIds ? [g.elementIds.id] : [])));
}

/**
 * Open the solid at stage 0, colour by contour, and subscribe a listener after
 * the Effects, as the Viewport is. `fault(ref, real)` decides what reading an
 * element-id blob does: return a blob, or throw.
 *
 * Every dispatch (the test's and the Effects' own) goes through a wrapper that
 * counts the ones that changed the state, and records a throw out of the store
 * instead of letting it escape: main's behaviour is measured, not crashed on.
 */
async function solid(fault: (ref: BlobRef, real: (r: BlobRef) => Blob) => Blob) {
  const h = await opened(SOLID, SOLID_RESULTS);
  const real = h.blobs.get.bind(h.blobs);
  h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 0, step: 0 } });
  const ids = idBlobs(h.store.get());
  assert.ok(ids.size > 0, "the fixture's element field has verified element ids");
  h.blobs.get = (ref: BlobRef) => (ids.has(ref.id) ? fault(ref, real) : real(ref));
  const n = { changed: 0, later: 0, verdicts: 0, thrown: [] as unknown[] };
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
  return { h, n };
}

const settle = async () => {
  for (let i = 0; i < 5; i++) await tick();
};

const viewOf = (h: H) => contourView(h.store.get()) as { state: string; code?: string; reason?: string };

const pickF = (h: H) => h.store.dispatch({ type: "setContourField", field: "stress", component: "stress_xx", source: "element" });

/** Five state-changing dispatches while the element field stays picked, each in its own event turn. */
const FIVE = [
  { type: "setContourGauss", mode: "cell_averaged" },
  { type: "setContourGauss", mode: "cell" },
  { type: "setContourField", field: "stress", component: "stress_yy", source: "element" },
  { type: "setContourField", field: "stress", component: "stress_xx", source: "element" },
  { type: "setContourGauss", mode: "cell_averaged" },
] as const;

const FAULTS: { name: string; error: string; fault: (ref: BlobRef) => Blob }[] = [
  { name: "a non-f64 id blob, the TypeError in syncJoin", error: "TypeError", fault: (ref) => new Float32Array(ref.shape[0] ?? 0) },
  {
    name: "an error thrown while the ids are read",
    error: "RangeError",
    fault: () => {
      throw new RangeError("id blob evicted");
    },
  },
];

for (const { name, error, fault } of FAULTS) {
  test(`VR5-j4: a persistent throw in the join (${name}) lands one refused verdict, and a later listener runs on every dispatch`, async () => {
    const { h, n } = await solid(fault);
    const ran = () => `the later listener ran ${n.later} times for ${n.changed} state changes; ${n.thrown.length} throw(s) left the store`;
    try {
      pickF(h);
      await settle();
      for (const e of FIVE) {
        h.store.dispatch(e);
        await settle();
      }
      assert.deepEqual(n.thrown.map(String), [], ran());
      assert.equal(n.later, n.changed, ran());
      assert.equal(n.verdicts, 1, "exactly one verdict lands for the key");
      const s = h.store.get();
      const j = s.contour.join;
      assert.ok(j && !j.ok, "the verdict is a refusal");
      assert.equal(j.key, elementJoinKey(s));
      assert.equal(j.code, "unknown-id");
      assert.match(j.reason, new RegExp(`${error}: `), `the reason names the error: ${j.reason}`);
      const v = viewOf(h);
      assert.equal(v.state, "refused", `the view refuses, not "being joined": ${v.state} ${JSON.stringify(v.reason ?? "")}`);
      assert.match(v.reason!, new RegExp(error));
    } finally {
      h.effects.dispose();
    }
  });
}

test("VR5-j4: a single transient throw refuses the key once; picking the field again joins it", async () => {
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
    await until(() => h.store.get().contour.join !== null, "a verdict");
    const key = elementJoinKey(h.store.get());
    const j = h.store.get().contour.join;
    assert.ok(j && !j.ok);
    assert.match(j.reason, /Error: transient read fault/);
    // Held: a dispatch that keeps the key does not try again.
    h.store.dispatch({ type: "setContourGauss", mode: "cell_averaged" });
    await settle();
    assert.equal(n.verdicts, 1);
    assert.equal(h.store.get().contour.join, j);
    // F -> nodal -> F: the state dropped the refusal, so the field is joined again (VR5-j2), and the fault is gone.
    h.store.dispatch({ type: "setContourField", field: "displacement", component: "displacement_x", source: "nodal" });
    pickF(h);
    assert.equal(elementJoinKey(h.store.get()), key);
    await until(() => h.store.get().contour.join?.ok === true && viewOf(h).state === "element", "F joined after the fault");
    assert.equal(n.verdicts, 2);
    assert.deepEqual(n.thrown, []);
    assert.equal(n.later, n.changed);
  } finally {
    h.effects.dispose();
  }
});
