// VR5-j2 (#3326): an element field's join to the mesh is made again whenever
// the state no longer holds it, and only then.
//
// The reducer clears `contour.join` when the pick leaves an element field
// (state/reduce.ts `setContourField`), so picking the same field again must
// join again. Before the fix, `Effects.syncJoin` remembered the last key it
// had joined and skipped that key for good: element F -> nodal -> F left the
// view on "the element rows are being joined to the mesh" (found by #3314,
// repeated by the Fable review of #3325).
//
// The oracle is the state itself: a join is held when `contour.join.key`
// equals `elementJoinKey(s)`, and a join that lands is a new verdict object in
// `contour.join`, counted by a store listener. There is no counter in src.

import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import { test } from "node:test";
import { contourView, elementJoinKey } from "../../src/state/selectors.ts";
import type { GaussGroup, State } from "../../src/state/types.ts";
import { opened, tick, until } from "./harness.ts";

const fx = (name: string) => fileURLToPath(new URL(`../../fixtures/${name}`, import.meta.url));
const SOLID = fx("elem_solid.h5");
const SOLID_RESULTS = fx("elem_solid.results.h5");

type H = Awaited<ReturnType<typeof opened>>;

const held = (s: State) => {
  const key = elementJoinKey(s);
  return key !== null && s.contour.join?.key === key;
};

/** Open the solid at stage 0, colour by contour, and count the join verdicts that land. */
async function solid(): Promise<{ h: H; landed: () => number }> {
  const h = await opened(SOLID, SOLID_RESULTS);
  let n = 0;
  h.store.subscribe((next, prev) => {
    if (next.contour.join !== null && next.contour.join !== prev.contour.join) n++;
  });
  h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 0, step: 0 } });
  h.store.dispatch({ type: "setColourBy", by: "contour" });
  return { h, landed: () => n };
}

const pick = (h: H, field: string, component: string, source: "element" | "nodal") =>
  h.store.dispatch({ type: "setContourField", field, component, source });

/** Wait until the element field shown is joined and drawn, not "being joined". */
async function joined(h: H, what: string): Promise<void> {
  try {
    await until(() => held(h.store.get()) && contourView(h.store.get()).state === "element", what);
  } catch (e) {
    const v = contourView(h.store.get()) as { state: string; reason?: string };
    throw new Error(`${(e as Error).message}: the view reads ${v.state} ${JSON.stringify(v.reason ?? "")}`);
  }
}

/** Let any queued join verdict land. */
const settle = async () => {
  for (let i = 0; i < 5; i++) await tick();
};

test("VR5-j2: element F -> nodal -> F joins again; the view does not stay on 'being joined'", async () => {
  const { h, landed } = await solid();
  try {
    pick(h, "stress", "stress_xx", "element");
    await joined(h, "F joined");
    const key = elementJoinKey(h.store.get());
    assert.equal(landed(), 1);
    pick(h, "displacement", "displacement_x", "nodal");
    await until(() => contourView(h.store.get()).state === "ready", "the nodal view");
    assert.equal(h.store.get().contour.join, null, "leaving the element field drops its join");
    pick(h, "stress", "stress_xx", "element");
    assert.equal(elementJoinKey(h.store.get()), key, "the same field, read and mesh: the same key");
    await joined(h, "F joined again");
    assert.equal(landed(), 2);
  } finally {
    h.effects.dispose();
  }
});

test("VR5-j2: F -> nodal -> F within one event turn is held by the join already in flight, made once", async () => {
  const { h, landed } = await solid();
  try {
    // The verdict is queued, then the pick leaves and comes back before it lands: it is still F's.
    pick(h, "stress", "stress_xx", "element");
    pick(h, "displacement", "displacement_x", "nodal");
    pick(h, "stress", "stress_xx", "element");
    await joined(h, "F joined");
    await settle();
    assert.equal(landed(), 1);
    // A verdict that lands while another pick is shown is dropped; F picked later joins again.
    pick(h, "displacement", "displacement_x", "nodal");
    pick(h, "stress", "stress_xx", "element");
    pick(h, "displacement", "displacement_x", "nodal");
    await settle();
    assert.equal(h.store.get().contour.join, null);
    pick(h, "stress", "stress_xx", "element");
    await joined(h, "F joined after a dropped verdict");
  } finally {
    h.effects.dispose();
  }
});

test("VR5-j2: F -> F' -> F joins each field, and F again", async () => {
  const { h, landed } = await solid();
  try {
    // The fixture has one element field; F' is the same rows under another field name (`strain`), read in
    // by a results load, so both fields share the file, stage, mesh and groups and differ only by name.
    const info = h.store.get().results!;
    const twin = (g: GaussGroup): GaussGroup => ({ ...g, components: [...g.components, ...g.components.map((c) => c.replace(/^stress/, "strain"))] });
    h.store.dispatch({ type: "fileOpened", artifact: "results", path: info.path });
    h.store.dispatch({ type: "resultsLoaded", info: { ...info, stages: info.stages.map((st) => ({ ...st, gauss: st.gauss.map(twin) })) }, sizeBytes: 0, readMs: 0, warnings: [] });
    h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 0, step: 0 } });
    const keyOf = () => elementJoinKey(h.store.get());
    pick(h, "stress", "stress_xx", "element");
    await until(() => held(h.store.get()), "F joined");
    const kF = keyOf();
    pick(h, "strain", "strain_xx", "element");
    await until(() => held(h.store.get()), "F' joined");
    assert.notEqual(keyOf(), kF);
    pick(h, "stress", "stress_xx", "element");
    await until(() => held(h.store.get()), "F joined again");
    assert.equal(keyOf(), kF);
    assert.equal(landed(), 3);
  } finally {
    h.effects.dispose();
  }
});

test("VR5-j2: a re-read of F joins again on the new read, and F -> nodal -> F after it still joins", async () => {
  const { h, landed } = await solid();
  try {
    pick(h, "stress", "stress_xx", "element");
    await joined(h, "F joined");
    const k1 = elementJoinKey(h.store.get());
    assert.ok(await h.effects.openResults(SOLID_RESULTS));
    h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 0, step: 0 } });
    await joined(h, "F joined on the re-read");
    const k2 = elementJoinKey(h.store.get());
    assert.notEqual(k2, k1, "the key carries the read count");
    assert.equal(landed(), 2);
    pick(h, "displacement", "displacement_x", "nodal");
    await until(() => contourView(h.store.get()).state === "ready", "the nodal view");
    pick(h, "stress", "stress_xx", "element");
    await joined(h, "F joined again after the re-read");
    assert.equal(elementJoinKey(h.store.get()), k2);
    assert.equal(landed(), 3);
  } finally {
    h.effects.dispose();
  }
});

test("VR5-j2: a repeat event while the join is held, or while it is in flight, never joins again", async () => {
  const { h, landed } = await solid();
  try {
    // In flight: events in the same turn as the pick see no join yet, and must not queue a second one.
    pick(h, "stress", "stress_xx", "element");
    h.store.dispatch({ type: "setContourGauss", mode: "cell_averaged" });
    h.store.dispatch({ type: "setContourGauss", mode: "cell" });
    await joined(h, "F joined");
    await settle();
    assert.equal(landed(), 1);
    // Held: every later event that keeps the key keeps the verdict object.
    const verdict = h.store.get().contour.join;
    h.store.dispatch({ type: "setContourGauss", mode: "node" });
    await until(() => contourView(h.store.get()).state === "element", "node mode");
    h.store.dispatch({ type: "setContourGauss", mode: "cell" });
    h.store.dispatch({ type: "setContourField", field: "stress", component: "stress_yy", source: "element" });
    h.store.dispatch({ type: "setResultStep", step: 1 });
    await until(() => h.effects.currentStep()?.step === 1, "step 1");
    await settle();
    assert.equal(h.store.get().contour.join, verdict, "the held verdict is kept");
    assert.equal(landed(), 1);
  } finally {
    h.effects.dispose();
  }
});

// VR5-j3 (#3328): a key is marked in flight only once its verdict is made, so a
// throw while making it leaves nothing in flight. The fault is the one the Fable
// review of #3327 used: the connectivity blob read by `cellLookup`, under
// `extrapolationVerdict`, throws once, and only when `syncJoin` asks for it. The
// mutant that marks the key before `joinElements` leaves the view on "being
// joined" for good; this test then times out waiting for the join.
test("VR5-j3: a throw while F is joined leaves no key in flight; the next event joins F", async () => {
  const { h, landed } = await solid();
  const conn = new Set(h.store.get().blocks.map((b) => b.connectivity.id));
  const get = h.blobs.get.bind(h.blobs);
  let armed = false;
  let fired = 0;
  h.blobs.get = (ref) => {
    if (armed && conn.has(ref.id) && (new Error().stack ?? "").includes("syncJoin")) {
      armed = false;
      fired++;
      throw new Error("VR5-j3 planted fault");
    }
    return get(ref);
  };
  try {
    armed = true;
    // Whether the throw leaves the store listener (as at #3327) or `syncJoin` catches it (VR5-j4, #3329), the
    // only thing allowed out of the pick is the planted fault.
    try {
      pick(h, "stress", "stress_xx", "element");
    } catch (e) {
      assert.match((e as Error).message, /VR5-j3 planted fault/);
    }
    assert.equal(fired, 1, "the fault fired once, inside syncJoin");
    assert.equal(landed(), 0, "the faulted join queued no verdict");
    assert.equal(held(h.store.get()), false);
    // The next state-changing event, in the same turn and with the same key, joins again and the verdict
    // lands. (Later events, such as the scan landing, would also join; the one join that lands is counted.)
    const key = elementJoinKey(h.store.get());
    h.store.dispatch({ type: "setContourField", field: "stress", component: "stress_yy", source: "element" });
    assert.equal(elementJoinKey(h.store.get()), key, "the component change keeps the key");
    await joined(h, "F joined on the next event");
    await settle();
    assert.equal(landed(), 1);
    assert.equal(fired, 1);
  } finally {
    h.effects.dispose();
  }
});
