// VR5-t (#3301; plan row A7): direct tests for panels/windows/materialTest.ts, the material
// tester's form under a materials-window row (ADR 0135 Amendment 1). Nothing imported it
// directly: test/materialTest/* cover the state and main halves. `testButton` and `testerEl`
// run here on a fake DOM (the FakeEl pattern of mount.test.ts) over a State from
// fixtures/materials_tester.h5 (seven uniaxial materials and one nD), and the tests judge the
// elements they return and the events a click hands to `act`.
//
// Planted mutations that turn each test red (each reverted before the push):
//   testerEl null unless the form is this path ... drop the `f.decl !== path` test
//   the button toggles ........................... swap `open ? null : materialTestFormFor(path)`
//   the fields of each kind ...................... drop the `values` branch's `input(...)`; add `peak` to the cyclic branch
//   nD has no stress kind ........................ drop the `nd ? KINDS.filter(...)` filter
//   Run disabled with the error as its title ..... `run.disabled = false`
//   Run dispatches the protocol and overrides .... send `overrides: []` in `materialTestRequested`
//   the fold follows MATERIAL_TEST_SLOTS_SHOWN ... `slots.length <= MATERIAL_TEST_SLOTS_SHOWN` -> `<`
//   Clear runs only past one run ................. `mine.length > 1` -> `mine.length > 0`

import assert from "node:assert/strict";
import { dirname, join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { testButton, testerEl } from "../../src/panels/windows/materialTest.ts";
import { openModel } from "../../src/reader/node.ts";
import { BlobStore } from "../../src/state/blobs.ts";
import { loadModel } from "../../src/state/load.ts";
import { initialState, reduce } from "../../src/state/reduce.ts";
import { materialTestFormFor, materialTestSlotsOf } from "../../src/state/selectors.ts";
import type { Event, State } from "../../src/state/store.ts";
import { MATERIAL_TEST_SLOTS_SHOWN, type DeclPath, type MaterialTestForm } from "../../src/state/types.ts";

// ---- a fake DOM: what materialTest.ts and ui/dom.ts touch ----

type Listener = (ev: { stopPropagation(): void }) => void;

class FakeEl {
  children: FakeEl[] = [];
  className = "";
  title = "";
  disabled = false;
  value = "";
  type = "";
  selected = false;
  spellcheck = true;
  dataset: Record<string, string> = {};
  private text = "";
  private listeners = new Map<string, Listener[]>();
  readonly tagName: string;
  constructor(tagName: string) {
    this.tagName = tagName;
  }
  get textContent(): string {
    return this.text + this.children.map((c) => c.textContent).join("");
  }
  set textContent(t: string) {
    this.text = t;
    this.children = [];
  }
  append(...xs: (FakeEl | string)[]): void {
    for (const x of xs) {
      if (typeof x === "string") {
        const n = new FakeEl("#text");
        n.text = x;
        this.children.push(n);
      } else this.children.push(x);
    }
  }
  addEventListener(type: string, fn: Listener): void {
    this.listeners.set(type, [...(this.listeners.get(type) ?? []), fn]);
  }
  /** A click as the browser delivers it; false when something stopped it reaching the row under the tester. */
  click(): { stopped: boolean } {
    let stopped = false;
    for (const f of this.listeners.get("click") ?? []) f({ stopPropagation: () => void (stopped = true) });
    return { stopped };
  }
  has(cls: string): boolean {
    return this.className.split(" ").includes(cls);
  }
  all(pred: (e: FakeEl) => boolean): FakeEl[] {
    const out: FakeEl[] = [];
    for (const c of this.children) {
      if (pred(c)) out.push(c);
      out.push(...c.all(pred));
    }
    return out;
  }
}

(globalThis as { document?: unknown }).document = { createElement: (t: string) => new FakeEl(t.toUpperCase()) };

// ---- the model: seven uniaxial materials and one nD ----

const fixtures = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "fixtures");
const loaded = reduce(initialState, { type: "fileLoaded", artifact: "model", load: loadModel(await openModel(join(fixtures, "materials_tester.h5")), new BlobStore()) });
const STEEL = "opensees/uniaxialMaterial/steel";
const CONCRETE = "opensees/uniaxialMaterial/concrete";
const SOLID = "opensees/nDMaterial/solid";

const withForm = (s: State, form: MaterialTestForm | null): State => reduce(s, { type: "materialTestFormSet", form });
const open = (path: DeclPath, patch: Partial<MaterialTestForm> = {}, s: State = loaded): State => withForm(s, { ...materialTestFormFor(path), ...patch });

/** The tester under `path` in `s`, and the events its controls dispatched. */
function tester(s: State, path: DeclPath) {
  const events: Event[] = [];
  const box = testerEl(s, path, s.decls[path]!.type, (e) => void events.push(e)) as unknown as FakeEl | null;
  return { box, events };
}

/** The protocol fields the form shows (not the parameter grid's), by focus key. */
const fieldKeys = (box: FakeEl): string[] => box.all((e) => (e.tagName === "INPUT" || e.tagName === "TEXTAREA") && e.dataset["focusKey"] !== undefined && !e.dataset["focusKey"].startsWith("mt-o-")).map((e) => e.dataset["focusKey"]!);
const kindsOf = (box: FakeEl): string[] => box.all((e) => e.has("mt-kind"))[0]!.children.map((o) => (o as unknown as { value: string }).value);
const runButton = (box: FakeEl): FakeEl => box.all((e) => e.has("mt-run-button"))[0]!;
const slotGrid = (box: FakeEl): FakeEl | undefined => box.all((e) => e.has("mt-slots"))[0];
const slotsHead = (box: FakeEl): FakeEl | undefined => box.all((e) => e.has("mt-slots-head"))[0];

/** A state whose material `STEEL` is a `type` with `n` numeric arguments: the slot count the fold is judged by. */
function withSlots(n: number): State {
  const d = loaded.decls[STEEL]!;
  return { ...loaded, decls: { ...loaded.decls, [STEEL]: { ...d, type: "ASDConcrete1D", params: Array.from({ length: n }, (_, i) => i + 1) } } };
}

test("testerEl is null unless the open form's decl is this path", () => {
  assert.equal(tester(loaded, STEEL).box, null, "no form open");
  assert.equal(tester(open(CONCRETE), STEEL).box, null, "the form of another material is open");
  const mine = tester(open(STEEL), STEEL).box;
  assert.notEqual(mine, null);
  assert.equal(mine!.dataset["materialTest"], STEEL);
  assert.equal(tester(withForm(open(STEEL), null), STEEL).box, null, "a closed form draws nothing");
});

test("testButton opens the form of its row when closed, and closes it when open; a click never reaches the row under it", () => {
  const events: Event[] = [];
  const closed = testButton(loaded, STEEL, (e) => void events.push(e)) as unknown as FakeEl;
  assert.equal(closed.has("on"), false);
  assert.match(closed.title, /^run this material on the installed Ladruno fork/);
  assert.equal(closed.textContent, "Test");
  assert.equal(closed.click().stopped, true);
  assert.deepEqual(events, [{ type: "materialTestFormSet", form: materialTestFormFor(STEEL) }]);

  events.length = 0;
  const shown = testButton(open(STEEL), STEEL, (e) => void events.push(e)) as unknown as FakeEl;
  assert.equal(shown.has("on"), true);
  assert.equal(shown.title, "close the material tester");
  shown.click();
  assert.deepEqual(events, [{ type: "materialTestFormSet", form: null }]);

  const other = testButton(open(CONCRETE), STEEL, () => undefined) as unknown as FakeEl;
  assert.equal(other.has("on"), false, "the form open is another row's");
});

test("a uniaxial form shows the fields of its kind: monotonic, cyclic, values, stress", () => {
  const keys = (kind: MaterialTestForm["kind"]) => fieldKeys(tester(open(STEEL, { kind }), STEEL).box!);
  assert.deepEqual(keys("monotonic"), ["mt-peak", "mt-steps"]);
  assert.deepEqual(keys("cyclic"), ["mt-amplitudes", "mt-stepsPerRamp"]);
  assert.deepEqual(keys("values"), ["mt-values"]);
  assert.deepEqual(keys("stress"), ["mt-targets", "mt-stepsPerRamp"]);
  assert.deepEqual(kindsOf(tester(open(STEEL), STEEL).box!), ["monotonic", "cyclic", "values", "stress"]);
});

test("an nD row offers the view and the loading mode, and no stress kind", () => {
  const box = tester(open(SOLID), SOLID).box!;
  assert.deepEqual(kindsOf(box), ["monotonic", "cyclic", "values"], "the stress-control kind is the uniaxial tester's");
  assert.equal(box.all((e) => e.has("mt-view")).length, 1);
  assert.equal(box.all((e) => e.has("mt-mode")).length, 1);
  assert.equal(tester(open(STEEL), STEEL).box!.all((e) => e.has("mt-view")).length, 0, "a uniaxial row has neither");
});

test("Run is disabled with the protocol error as its title, and its click dispatches nothing", () => {
  const { box, events } = tester(open(STEEL, { kind: "monotonic", steps: "2.5" }), STEEL);
  const run = runButton(box!);
  assert.equal(run.disabled, true);
  assert.equal(run.title, "steps must be a whole number of at least 1");
  run.click();
  assert.deepEqual(events, []);
});

test("Run, enabled, dispatches materialTestRequested with the protocol and the parameter overrides", () => {
  const f = materialTestFormFor(STEEL);
  const plain = tester(open(STEEL, { kind: "monotonic" }), STEEL);
  const run = runButton(plain.box!);
  assert.equal(run.disabled, false);
  assert.match(run.title, /^run the fork's uniaxial tester/);
  run.click();
  assert.deepEqual(plain.events, [{ type: "materialTestRequested", decl: STEEL, protocol: { kind: "monotonic", peak: Number(f.peak), steps: Number(f.steps) }, overrides: [] }]);

  const slot = materialTestSlotsOf(loaded, STEEL)[0]!;
  const typed = tester(open(STEEL, { kind: "monotonic", overrides: { [String(slot.slot)]: "400" } }), STEEL);
  runButton(typed.box!).click();
  assert.deepEqual(typed.events, [
    { type: "materialTestRequested", decl: STEEL, protocol: { kind: "monotonic", peak: Number(f.peak), steps: Number(f.steps) }, overrides: [{ slot: slot.slot, label: slot.label, declared: slot.value, value: 400 }] },
  ]);
});

test("the parameter grid folds past MATERIAL_TEST_SLOTS_SHOWN slots: shown at the limit, folded one over", () => {
  assert.equal(MATERIAL_TEST_SLOTS_SHOWN, 12, "the limit these cases straddle");
  const at = tester(open(STEEL, {}, withSlots(MATERIAL_TEST_SLOTS_SHOWN)), STEEL).box!;
  assert.equal(slotGrid(at)?.children.length, MATERIAL_TEST_SLOTS_SHOWN, "at the limit, every slot is a field");
  const over = tester(open(STEEL, {}, withSlots(MATERIAL_TEST_SLOTS_SHOWN + 1)), STEEL).box!;
  assert.equal(slotGrid(over), undefined, "one over, the grid is folded");
  assert.match(slotsHead(over)!.textContent, /parameters \(13;/, "its head still says how many there are");
});

test("the fold's head toggles the grid through the form's showSlots, whatever the default was", () => {
  const folded = tester(open(STEEL, {}, withSlots(40)), STEEL);
  slotsHead(folded.box!)!.click();
  assert.equal((folded.events[0] as { form: MaterialTestForm }).form.showSlots, true);
  const unfolded = tester(open(STEEL, { showSlots: true }, withSlots(40)), STEEL);
  assert.equal(slotGrid(unfolded.box!)?.children.length, 40);
  const shown = tester(open(STEEL), STEEL);
  assert.equal(slotGrid(shown.box!)?.children.length, 6, "Steel02 has 6 slots, under the limit");
  slotsHead(shown.box!)!.click();
  assert.equal((shown.events[0] as { form: MaterialTestForm }).form.showSlots, false);
});

/** `s` with the finished-in-error runs of `paths`, oldest first (a failed run needs no curve, so no canvas). */
function withRuns(s: State, paths: DeclPath[]): State {
  let next = s;
  for (const decl of paths) {
    next = reduce(next, { type: "materialTestRequested", decl, protocol: { kind: "monotonic", peak: 0.01, steps: 10 } });
    const id = next.materialTest.runs[next.materialTest.runs.length - 1]!.id;
    next = reduce(next, { type: "materialTestFinished", id, build: null, curves: null, points: null, error: "no fork here" });
  }
  return next;
}

test("Clear runs appears only with more than one run of this material, and clears every run", () => {
  const clear = (s: State) => tester(s, STEEL).box!.all((e) => e.has("window-test") && e.textContent === "Clear runs")[0];
  assert.equal(clear(open(STEEL, {}, withRuns(loaded, []))), undefined, "no run");
  assert.equal(clear(open(STEEL, {}, withRuns(loaded, [STEEL]))), undefined, "one run");
  assert.equal(clear(open(STEEL, {}, withRuns(loaded, [STEEL, CONCRETE]))), undefined, "one run of this material, one of another");
  const two = tester(open(STEEL, {}, withRuns(loaded, [STEEL, STEEL])), STEEL);
  const b = two.box!.all((e) => e.has("window-test") && e.textContent === "Clear runs")[0];
  assert.ok(b, "two runs of this material");
  b.click();
  assert.deepEqual(two.events, [{ type: "materialTestCleared" }]);
});
