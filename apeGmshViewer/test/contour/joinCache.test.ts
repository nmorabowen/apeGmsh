// VR5-j5 (#3330): the element join's verdict is kept for its key, with the
// `decls` and `blocks` it was made from, so element F -> nodal -> F lands it
// again instead of joining again.
//
// Since VR5-j2 (#3326) each return to F re-ran `joinElements`,
// `extrapolationVerdict` and `cellLookup` synchronously, about 0.75 s per 1M
// hexes (Fable's review of #3327, item 3). The key (selectors
// `elementJoinKey`) names the read, the file, the stage, the field, the mesh
// and the groups' element-id blobs, but not `s.decls` or `s.blocks`, which the
// join reads: a verdict is reused only when both are the same objects.
//
// The oracle counts the joins made through a spy on the BlobStore: every join
// reads each group's element-id blob once from inside `Effects.syncJoin`,
// before anything else, and a reused verdict reads none. There is no counter
// in src.

import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import { test } from "node:test";
import { contourView, elementJoinKey } from "../../src/state/selectors.ts";
import type { ModelLoad, State } from "../../src/state/types.ts";
import { harness, STAGED, tick, until } from "./harness.ts";

const fx = (name: string) => fileURLToPath(new URL(`../../fixtures/${name}`, import.meta.url));
const SOLID = fx("elem_solid.h5");
const SOLID_RESULTS = fx("elem_solid.results.h5");
const STAGED_ELEMENTS = fx("elem_staged.results.h5");

type H = ReturnType<typeof harness>;

/** The element-id blob ids of every stage's Gauss groups. */
const idBlobs = (s: State) => new Set((s.results?.stages ?? []).flatMap((st) => st.gauss.flatMap((g) => (g.elementIds ? [g.elementIds.id] : []))));

/** The number of groups of the element field `field` at the stage shown: the id blobs one join reads. */
function groupsOf(s: State, field: string): number {
  const at = s.phase.at as { kind: "results"; stage: number };
  return s.results!.stages[at.stage]!.gauss.filter((g) => g.components.some((c) => c.startsWith(`${field}_`))).length;
}

/**
 * Open `model` and `results` through the effects, keeping the model load the
 * effects dispatched (to re-dispatch it with other `decls` or `blocks`), then go
 * to results stage 0 and colour by contour. `joins()` counts the joins made: the
 * element-id blob reads from inside `syncJoin`, over the groups one join reads.
 */
async function open(model: string, results: string, field: string) {
  const h = harness();
  let load: ModelLoad | null = null;
  const dispatch = h.store.dispatch.bind(h.store);
  h.store.dispatch = (e) => {
    if (e.type === "fileLoaded" && e.artifact === "model") load = e.load as ModelLoad;
    if (e.type === "setLoaded" && e.model) load = e.model;
    dispatch(e);
  };
  if (!(await h.effects.open(model))) throw new Error(`model ${model} did not load`);
  if (!(await h.effects.openResults(results))) throw new Error(`results ${results} did not load`);
  assert.ok(load, "the model's load was dispatched");
  const real = h.blobs.get.bind(h.blobs);
  let reads = 0;
  h.blobs.get = (ref) => {
    if (idBlobs(h.store.get()).has(ref.id) && (new Error().stack ?? "").includes("syncJoin")) reads++;
    return real(ref);
  };
  let landed = 0;
  const verdicts: unknown[] = [];
  h.store.subscribe((next, prev) => {
    if (next.contour.join !== null && next.contour.join !== prev.contour.join) {
      landed++;
      verdicts.push(next.contour.join);
    }
  });
  dispatch({ type: "setPhase", at: { kind: "results", stage: 0, step: 0 } });
  dispatch({ type: "setColourBy", by: "contour" });
  const g = groupsOf(h.store.get(), field);
  assert.ok(g > 0, `stage 0 has element field ${field}`);
  const joins = () => {
    assert.equal(reads % g, 0, `${reads} id-blob reads are whole joins of ${g} group(s)`);
    return reads / g;
  };
  return { h, load: load as unknown as ModelLoad, joins, landed: () => landed, verdicts };
}

const held = (s: State) => {
  const key = elementJoinKey(s);
  return key !== null && s.contour.join?.key === key;
};

async function joined(h: H, what: string): Promise<void> {
  await until(() => held(h.store.get()) && contourView(h.store.get()).state === "element", what);
}

const settle = async () => {
  for (let i = 0; i < 5; i++) await tick();
};

const pickF = (h: H) => h.store.dispatch({ type: "setContourField", field: "stress", component: "stress_xx", source: "element" });
const pickNodal = (h: H) => h.store.dispatch({ type: "setContourField", field: "displacement", component: "displacement_x", source: "nodal" });

test("VR5-j5: element F -> nodal -> F joins once in total; the verdict made is landed again", async () => {
  const { h, joins, landed, verdicts } = await open(SOLID, SOLID_RESULTS, "stress");
  try {
    pickF(h);
    await joined(h, "F joined");
    const key = elementJoinKey(h.store.get());
    assert.equal(joins(), 1);
    for (let i = 0; i < 3; i++) {
      pickNodal(h);
      await until(() => contourView(h.store.get()).state === "ready", "the nodal view");
      assert.equal(h.store.get().contour.join, null, "leaving the element field drops its verdict");
      pickF(h);
      assert.equal(elementJoinKey(h.store.get()), key);
      await joined(h, `F shown again (${i + 1})`);
    }
    await settle();
    assert.equal(joins(), 1, "returning to F never joins again");
    assert.equal(landed(), 4, "the verdict lands on each return");
    for (const v of verdicts) assert.equal(v, verdicts[0], "the same verdict object each time");
  } finally {
    h.effects.dispose();
  }
});

for (const { what, change } of [
  { what: "decls", change: (load: ModelLoad) => ({ ...load, decls: { ...load.decls } }) },
  { what: "blocks", change: (load: ModelLoad) => ({ ...load, blocks: [...load.blocks] }) },
]) {
  test(`VR5-j5: new ${what} with the key held join again; the verdict is not reused`, async () => {
    const { h, load, joins } = await open(SOLID, SOLID_RESULTS, "stress");
    try {
      pickF(h);
      await joined(h, "F joined");
      const key = elementJoinKey(h.store.get());
      pickNodal(h);
      // A re-read of the model's path with the same mesh: the key holds, only the ${what} object is new.
      const before = h.store.get();
      h.store.dispatch({ type: "fileLoaded", artifact: "model", load: change(load) });
      const after = h.store.get();
      assert.equal(after.decls === before.decls, what !== "decls", "decls replaced only when asked");
      assert.equal(after.blocks === before.blocks, what !== "blocks", "blocks replaced only when asked");
      pickF(h);
      assert.equal(elementJoinKey(h.store.get()), key, "the key does not change");
      await joined(h, `F joined on the new ${what}`);
      await settle();
      assert.equal(joins(), 2, `the new ${what} are joined`);
      // And that verdict is kept in turn.
      pickNodal(h);
      pickF(h);
      await joined(h, "F shown again");
      await settle();
      assert.equal(joins(), 2);
    } finally {
      h.effects.dispose();
    }
  });
}

test("VR5-j5: a re-read joins again, and is then kept for its own key", async () => {
  const { h, joins } = await open(SOLID, SOLID_RESULTS, "stress");
  try {
    pickF(h);
    await joined(h, "F joined");
    const k1 = elementJoinKey(h.store.get());
    assert.ok(await h.effects.openResults(SOLID_RESULTS));
    h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 0, step: 0 } });
    await joined(h, "F joined on the re-read");
    assert.notEqual(elementJoinKey(h.store.get()), k1);
    assert.equal(joins(), 2, "the re-read is joined");
    pickNodal(h);
    pickF(h);
    await joined(h, "F shown again after the re-read");
    await settle();
    assert.equal(joins(), 2);
  } finally {
    h.effects.dispose();
  }
});

test("VR5-j5: a stage change joins again; one entry is kept, so the stage left is joined again on return", async () => {
  const { h, joins } = await open(STAGED, STAGED_ELEMENTS, "stress");
  try {
    pickF(h);
    await joined(h, "F joined at stage 0");
    const k0 = elementJoinKey(h.store.get());
    const once = joins();
    assert.equal(once, 1);
    h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 1, step: 0 } });
    await joined(h, "F joined at stage 1");
    const k1 = elementJoinKey(h.store.get());
    assert.notEqual(k1, k0, "the key names the stage");
    assert.equal(joins(), 2, "stage 1 is joined");
    // Back to stage 0: the one entry holds stage 1's verdict, so stage 0 is joined again, never stage 1's reused.
    h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 0, step: 0 } });
    await joined(h, "F joined at stage 0 again");
    assert.equal(elementJoinKey(h.store.get()), k0);
    assert.equal(h.store.get().contour.join?.key, k0);
    assert.equal(joins(), 3);
  } finally {
    h.effects.dispose();
  }
});

test("VR5-j5: a model change drops the kept verdict: new decls, then the first load again, joins again", async () => {
  // Fable's review of #3339, item 1: the entry must not outlive its model. It is dropped on the first state whose
  // decls or blocks are other objects, which is what frees a closed or replaced model; here that is seen without
  // gc, as a join made when the first load's objects come back.
  const { h, load, joins } = await open(SOLID, SOLID_RESULTS, "stress");
  try {
    pickF(h);
    await joined(h, "F joined");
    const key = elementJoinKey(h.store.get());
    const first = h.store.get().decls;
    pickNodal(h);
    h.store.dispatch({ type: "fileLoaded", artifact: "model", load: { ...load, decls: { ...load.decls } } });
    assert.notEqual(h.store.get().decls, first, "new decls landed");
    h.store.dispatch({ type: "fileLoaded", artifact: "model", load });
    assert.equal(h.store.get().decls, first, "the first load's decls are back");
    assert.equal(h.store.get().blocks, load.blocks, "and its blocks");
    pickF(h);
    assert.equal(elementJoinKey(h.store.get()), key, "the key does not change");
    await joined(h, "F joined on the first load again");
    await settle();
    assert.equal(joins(), 2, "the verdict kept from before the model change is not reused");
  } finally {
    h.effects.dispose();
  }
});

test("VR5-j5: a verdict served from the entry ends another key's refusal: stage 0 -> stage 1 (refused) -> stage 0 -> stage 1 joins", async (t) => {
  // Fable's review of #3339, item 2. Before the entry, returning to stage 0 joined it again, and that join ended
  // stage 1's run of throws (VR5-j4, #3336), so stage 1 was tried again. Served from the entry, it must do the same.
  t.mock.method(console, "error", () => undefined);
  const { h, joins } = await open(STAGED, STAGED_ELEMENTS, "stress");
  const s1 = new Set(h.store.get().results!.stages[1]!.gauss.flatMap((g) => (g.elementIds ? [g.elementIds.id] : [])));
  const spied = h.blobs.get;
  const n = { armed: 0, thrown: 0 };
  h.blobs.get = (ref) => {
    if (n.armed > 0 && s1.has(ref.id) && (new Error().stack ?? "").includes("syncJoin")) {
      n.armed--;
      n.thrown++;
      throw new RangeError("stage 1 read fault");
    }
    return spied(ref);
  };
  const go = (stage: number) => h.store.dispatch({ type: "setPhase", at: { kind: "results", stage, step: 0 } });
  try {
    pickF(h);
    await joined(h, "F joined at stage 0");
    await settle();
    const k0 = elementJoinKey(h.store.get());
    assert.equal(joins(), 1);
    n.armed = 2;
    go(1);
    const k1 = elementJoinKey(h.store.get());
    assert.notEqual(k1, k0, "the key names the stage");
    await until(() => h.store.get().contour.join?.key === k1, "stage 1's verdict");
    assert.equal(h.store.get().contour.join?.ok, false, "stage 1 is refused after two throws");
    assert.equal(n.thrown, 2);
    await settle();
    // The fault is gone. Stage 0 is served from the entry.
    go(0);
    await joined(h, "stage 0 shown again");
    await settle();
    assert.equal(h.store.get().contour.join?.ok, true);
    assert.equal(joins(), 1, "stage 0 is served from the entry, not joined");
    go(1);
    assert.equal(elementJoinKey(h.store.get()), k1);
    await until(() => h.store.get().contour.join?.key === k1, "a verdict for stage 1");
    await settle();
    assert.equal(h.store.get().contour.join?.ok, true, "stage 1 is tried again and joins");
    assert.equal(joins(), 2, "stage 1 joined once");
  } finally {
    h.effects.dispose();
  }
});
