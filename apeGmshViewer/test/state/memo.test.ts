// VR5-e (#3295): the state selectors' one single-slot memo, its damage cases, the
// reads every declaring selector is held to, and activationNow's slot per variant.

import assert from "node:assert/strict";
import { dirname, join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { withNodes } from "../../src/effects.ts";
import { openModel } from "../../src/reader/node.ts";
import { BlobStore } from "../../src/state/blobs.ts";
import { loadModel } from "../../src/state/load.ts";
import { memoSelector } from "../../src/state/memo.ts";
import * as selectors from "../../src/state/selectors.ts";
import { activationNow, inactiveElements, loadsSummaryOf } from "../../src/state/selectors.ts";
import { initialState, reduce, type State } from "../../src/state/store.ts";
import { stagedState } from "../results/staged.ts";

/** A selector of `x` keyed on `inputs`, and how many times its `fn` ran. */
function counted<A extends readonly unknown[], K extends readonly unknown[]>(inputs: (...args: A) => K) {
  const runs = { n: 0 };
  const sel = memoSelector(inputs, (key: K, ..._args: A) => {
    runs.n++;
    return { key };
  });
  return { sel, runs };
}

test("the same key returns the last value; a changed element recomputes", () => {
  const { sel, runs } = counted((a: unknown, b: unknown) => [a, b]);
  const o = {};
  const v = sel(o, 1);
  assert.equal(sel(o, 1), v);
  assert.equal(runs.n, 1);
  assert.notEqual(sel({}, 1), v, "a new object is another key: elements are compared with ===");
  assert.equal(runs.n, 2);
});

test("a key whose length changes recomputes, though the shorter key is a prefix of the longer", () => {
  const { sel, runs } = counted((xs: readonly number[]) => xs);
  sel([1, 2]);
  sel([1, 2, 3]);
  sel([1, 2]);
  assert.equal(runs.n, 3, "the .every copies this replaces read [1, 2, 3] against [1, 2] as a hit");
});

test("NaN in a key recomputes on every call (=== , never Object.is)", () => {
  const { sel, runs } = counted((x: number) => [x]);
  sel(Number.NaN);
  sel(Number.NaN);
  sel(Number.NaN);
  assert.equal(runs.n, 3);
});

test("a throw inside fn writes no slot: the last value stays, and the next call retries", () => {
  let fail = false;
  let runs = 0;
  const sel = memoSelector(
    (x: number) => [x],
    ([x]) => {
      runs++;
      if (fail) throw new Error("boom");
      return { x };
    },
  );
  const one = sel(1);
  fail = true;
  assert.throws(() => sel(2), /boom/);
  assert.equal(sel(1), one, "the slot still holds key 1");
  assert.throws(() => sel(2), /boom/, "key 2 was never written, so it recomputes");
  fail = false;
  assert.deepEqual(sel(2), { x: 2 });
  assert.equal(runs, 4);
});

test("reset() forgets the slot: the next call recomputes", () => {
  const { sel, runs } = counted((x: number) => [x]);
  const v = sel(1);
  sel.reset();
  assert.notEqual(sel(1), v);
  assert.equal(runs.n, 2);
});

test("each memoSelector call is its own slot", () => {
  const a = counted((x: number) => [x]);
  const b = counted((x: number) => [x]);
  a.sel(1);
  b.sel(2);
  a.sel(1);
  b.sel(2);
  assert.deepEqual([a.runs.n, b.runs.n], [1, 1]);
});

test("opts carry the selector's name and reads; without opts it declares none", () => {
  const named = memoSelector((s: State) => [s.loads], () => 0, { name: "probeSelector", reads: ["loads"] });
  assert.equal(named.name, "probeSelector");
  assert.deepEqual(named.reads, ["loads"]);
  assert.equal(memoSelector((x: number) => [x], () => 0).reads, undefined);
});

// -- reads: every selector that declares them is held to them -------------------------

const fixtures = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "fixtures");
const model = await openModel(join(fixtures, "definitions.h5"));
const blobs = new BlobStore();
const loaded: State = reduce(initialState, { type: "fileLoaded", artifact: "model", load: withNodes(loadModel(model, blobs), model, blobs) });

/** The State parts `entry` reads of `s` that `reads` does not declare (a copy of the model's tables, so no memo answers). */
function undeclared(reads: readonly (keyof State)[], entry: (s: State) => unknown, s: State): string[] {
  const read = new Set<string>();
  const fresh: State = { ...s, definitions: structuredClone(s.definitions), loads: { ...s.loads } };
  entry(
    new Proxy(fresh, {
      get(t, k, r) {
        if (typeof k === "string") read.add(k);
        return Reflect.get(t, k, r);
      },
    }),
  );
  const allowed = new Set<string>(reads);
  return [...read].filter((k) => !allowed.has(k)).sort();
}

/** A state that exercises each selector the barrel exports with declared reads, and what it must show. */
const PROBES: Record<string, { state: State; check: (v: unknown) => void }> = {
  loadsSummaryOf: { state: loaded, check: (v) => assert.ok((v as ReturnType<typeof loadsSummaryOf>).hasLoads, "the fixture has loads") },
};

/** The selectors barrel's exports that declare their reads. */
const declaring = Object.entries(selectors).flatMap(([name, v]) =>
  typeof v === "function" && "reads" in v && v.reads !== undefined ? [{ name, reads: v.reads as readonly (keyof State)[], entry: v as (s: State) => unknown }] : [],
);

test("every selector the barrel exports with declared reads reads only those parts of the State", () => {
  assert.deepEqual(declaring.map((d) => d.name).sort(), Object.keys(PROBES).sort(), "each declaring selector has a probe here, and each probe a declaring selector");
  for (const { name, reads, entry } of declaring) {
    const p = PROBES[name]!;
    const extra = undeclared(reads, (s) => p.check(entry(s)), p.state);
    assert.deepEqual(extra, [], `${name} reads ${extra.join(", ")}, which its reads do not declare`);
  }
});

test("the probe names a State part a selector reads but does not declare", () => {
  const reads: readonly (keyof State)[] = ["loads"];
  assert.deepEqual(
    undeclared(reads, (s) => [s.loads, s.ndm], loaded),
    ["ndm"],
  );
});

// -- activationNow / inactiveElements: one slot per `selected` variant ---------------

/**
 * The staged fixture on results stage 0 (a `filtered` activation), with `sequence` and `mesh` behind
 * counting proxies: on the results phase only the memoised `fn`s read inside them (activationOf reads
 * the sequence's tables, the inactive mask the mesh's elements), so a call that reads them computed.
 */
async function countedStage() {
  const base = await stagedState();
  const at = reduce(base, { type: "setPhase", at: { kind: "results", stage: 0, step: 0 } });
  const reads = { sequence: 0, mesh: 0 };
  const s: State = {
    ...at,
    sequence: new Proxy(at.sequence, { get: (t, k, r) => (reads.sequence++, Reflect.get(t, k, r)) }),
    mesh: new Proxy(at.mesh!, { get: (t, k, r) => (reads.mesh++, Reflect.get(t, k, r)) }),
  };
  return { s, reads };
}

test("VR5-e: activationNow(s) and activationNow(s, true) alternating compute once each, and each variant keeps its value", async () => {
  const { s, reads } = await countedStage();
  const computed: boolean[] = [];
  const values: unknown[] = [];
  for (const selected of [false, true, false, true, false, true]) {
    const before = reads.sequence;
    const a = activationNow(s, selected);
    computed.push(reads.sequence > before);
    values.push(a);
  }
  assert.equal((values[0] as { activation: { state: string } }).activation.state, "filtered");
  assert.deepEqual(computed, [true, true, false, false, false, false], "one fn run per variant, then hits");
  assert.equal(values[2], values[0], "the viewport's variant returns its own value again");
  assert.equal(values[3], values[1], "the overlay's variant returns its own value again");
  assert.notEqual(values[1], values[0], "the two variants hold two slots");
  assert.deepEqual(values[1], values[0], "on a results phase the variants agree");
});

test("VR5-e: inactiveElements(s) and inactiveElements(s, true) alternating build the mask once each", async () => {
  const { s, reads } = await countedStage();
  const computed: boolean[] = [];
  const masks: unknown[] = [];
  for (const selected of [false, true, false, true, false, true]) {
    const before = reads.mesh;
    masks.push(inactiveElements(s, selected));
    computed.push(reads.mesh > before);
  }
  assert.ok(masks[0], "stage 0 hides elements");
  assert.deepEqual(computed, [true, true, false, false, false, false], "one fn run per variant, then hits");
  assert.equal(masks[2], masks[0]);
  assert.equal(masks[3], masks[1]);
});
