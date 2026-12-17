// VR5-j8 (#3338, Fable's re-review of #3336): a contour step range whose
// measure throws is a failure for its step key, not "step N loading" forever.
//
// `Effects.syncContour` measures the range of the step shown. VR5-j4 caught a
// throw there and logged it, but landed nothing: `contourView` kept
// `stepMeasured` false, so the legend said "step 1 loading", the caps waited,
// and the view verdict waited until the render mode's 30 s timeout. Now the
// throw lands on `contourStepRange` as `error`, the view carries it as
// `stepFailed`, the legend states it with the reason, the caps report it, and
// the verdict refuses with it. Another key (a step, a field, a re-read) is
// measured again and clears it.
//
// The throw is real: armed after the join, every read of the stage's element-id
// blobs throws, so `planFor` (the node topology's plan) cannot be built while the
// step range is measured. The oracle is the store's state, the legend's lines,
// the caps' inputs, and the render mode's own waiter run on a virtual clock.
//
// Fable's review of #3341 added four: the caps slice again when the same key
// later measures (the slice key names the failure); the planes panel's note
// (`cutFaceNote`) states it; the Contour card's heading, which a collapsed card
// keeps, states it; and the failure is keyed like the step key, so the next key
// reads "loading" at once, before it is measured.

import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import { test } from "node:test";
import { contourLines, mountLegend } from "../../src/panels/legend.ts";
import { capInputs, CapLayer } from "../../src/renderer/caps.ts";
import { compileShot } from "../../src/spec/compile.ts";
import { describeSet } from "../../src/spec/describe.ts";
import { shownView } from "../../src/spec/snapshot.ts";
import { validateSpec } from "../../src/spec/spec.ts";
import { viewVerdict } from "../../src/spec/verdict.ts";
import { contourKeysOf } from "../../src/state/contour.ts";
import { ALL_SOLIDS_HIDDEN, contourView, cutFaceNote, NO_NODE_TABLE } from "../../src/state/selectors.ts";
import type { BlobRef, State } from "../../src/state/types.ts";
import { harness, tick, until } from "./harness.ts";

const fx = (name: string) => fileURLToPath(new URL(`../../fixtures/${name}`, import.meta.url));
const SOLID = fx("elem_solid.h5");
const SOLID_RESULTS = fx("elem_solid.results.h5");
const EVICTED = /^RangeError: plan ids evicted$/;
const REASON = "the contour's step range could not be measured: RangeError: plan ids evicted";
/** What the caps and the planes panel say: no cap, and why. */
const NO_CAP = `No cap: ${REASON}`;

type H = ReturnType<typeof harness>;
type ElementView = Extract<ReturnType<typeof contourView>, { state: "element" }>;

const settle = async () => {
  for (let i = 0; i < 5; i++) await tick();
};

/** The element-id blob ids of the stage's Gauss groups. */
function idBlobs(s: State): Set<string> {
  const at = s.phase.at as { kind: "results"; stage: number };
  return new Set(s.results!.stages[at.stage]!.gauss.flatMap((g) => (g.elementIds ? [g.elementIds.id] : [])));
}

/**
 * The solid at stage 0, step 0, coloured by element field stress_xx (per cell)
 * at the step's range, joined and measured. `fault.armed` makes every read of
 * this read's element-id blobs throw; `fault.reads` counts the faulted reads.
 */
async function solid() {
  const h = harness();
  if (!(await h.effects.open(SOLID))) throw new Error(`model ${SOLID} did not load`);
  if (!(await h.effects.openResults(SOLID_RESULTS))) throw new Error(`results ${SOLID_RESULTS} did not load`);
  h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 0, step: 0 } });
  const ids = idBlobs(h.store.get());
  assert.ok(ids.size > 0, "the fixture's element field has verified element ids");
  const fault = { armed: false, reads: 0 };
  const real = h.blobs.get.bind(h.blobs);
  h.blobs.get = (ref: BlobRef) => {
    if (fault.armed && ids.has(ref.id)) {
      fault.reads++;
      throw new RangeError("plan ids evicted");
    }
    return real(ref);
  };
  h.store.dispatch({ type: "setColourBy", by: "contour" });
  h.store.dispatch({ type: "setContourRange", range: "step" });
  h.store.dispatch({ type: "setContourField", field: "stress", component: "stress_xx", source: "element" });
  await until(() => measured(h) !== null, "stress_xx joined and measured per cell");
  return { h, fault };
}

/** The element view when its step is measured, else null. */
function measured(h: H): ElementView | null {
  const v = contourView(h.store.get());
  return v.state === "element" && v.stepMeasured ? v : null;
}

/** The element view when its step range failed, else null. */
function failed(h: H): ElementView | null {
  const v = contourView(h.store.get());
  return v.state === "element" && typeof (v as { stepFailed?: unknown }).stepFailed === "string" ? v : null;
}

/**
 * Keyed like the step key: synchronously after the dispatch that makes a new step key, before anything is fetched
 * or measured, the stored record is still the last key's failure, and the view must not carry it: the step is
 * loading, and the render mode waits.
 */
function loadingNow(h: H, what: string): void {
  const s = h.store.get();
  const r = s.contour.stepRange;
  assert.ok(r !== null && r.key !== contourKeysOf(s)!.step && r.error !== null, `${what}: precondition, the stored record is the last key's failure`);
  const v = contourView(s);
  assert.equal(v.state, "element", `${what}: ${JSON.stringify(v)}`);
  if (v.state !== "element") return;
  assert.equal(v.stepFailed, null, `${what}: the last key's failure is not this key's`);
  assert.equal(v.stepMeasured, false, `${what}: not measured yet`);
  const l = contourLines(s, v);
  assert.deepEqual([l.state, l.loading], ["step 2 loading", true], `${what}: the legend says the step is loading`);
  assert.equal(verdictNow(h).kind, "waiting", `${what}: the render mode waits, it does not refuse`);
}

/** Arm the fault and move to the node topology (a new step key): its plan reads the ids, and throws. */
async function failNode(h: H, fault: { armed: boolean; reads: number }): Promise<void> {
  // `planFor` keeps one plan in module scope (state/extrapolation.ts `planSlot`), and another test's node plan can sit
  // under the same join key: measure the other node topology first, so the node plan is built again, and throws.
  h.store.dispatch({ type: "setContourGauss", mode: "node_discrete" });
  await until(() => measured(h) !== null && contourKeysOf(h.store.get())!.step.includes("@node_discrete|"), "node_discrete measured");
  fault.armed = true;
  h.store.dispatch({ type: "setContourGauss", mode: "node" });
  await settle();
}

/** The render mode's shot of the node-topology stress_xx at stage 0, compiled on the state. */
function shotOf(h: H) {
  const v = validateSpec({
    spec: "apegmsh-view/1",
    files: { model: "m.h5" },
    shots: [{ name: "s", stage: 0, contour: { field: "stress", component: "stress_xx", source: "element", range: "step", gauss: "node" } }],
  });
  if (!v.ok) throw new Error(`${v.key}: ${v.reason}`);
  const shot = v.spec.shots[0]!;
  const c = compileShot(shot, describeSet(h.store.get(), []));
  if (!c.ok) throw new Error(`the shot does not compile: ${c.reason}`);
  return { shot, plan: c.plan };
}

/** The verdict the render mode polls, on the state as it is now (the contour not yet on screen). */
function verdictNow(h: H) {
  const { shot, plan } = shotOf(h);
  return viewVerdict(h.store.get(), shot, plan, { contour: false, deform: true });
}

/** The render mode's waiter on a virtual clock: what it returns, and the virtual ms it took. */
async function waited(h: H, onScreen: boolean): Promise<{ result: string | null; ms: number }> {
  const c = shotOf(h);
  const shot = c.shot;
  let t = 0;
  const result = await shownView(
    { store: h.store, onScreen: () => ({ contour: onScreen, deform: true }), sleep: async (ms) => void (t += ms), now: () => t },
    shot,
    c.plan,
  );
  assert.equal(viewVerdict(h.store.get(), shot, c.plan, { contour: onScreen, deform: true }).kind, result === null ? "shown" : "refused");
  return { result, ms: t };
}

test("VR5-j8: a step range that throws is a failure for its key: the legend says why, the caps and the render waiter stop", async (t) => {
  const log = t.mock.method(console, "error", () => undefined);
  const { h, fault } = await solid();
  try {
    await failNode(h, fault);
    assert.ok(fault.reads > 0, "the node plan read the ids, and the read threw");
    assert.ok(
      log.mock.calls.some((c) => typeof c.arguments[0] === "string" && /step range threw/.test(c.arguments[0])),
      "the throw is still logged (VR5-j4)",
    );
    const s = h.store.get();
    const key = contourKeysOf(s)!.step;
    assert.match(key, /@node\|/, "the node topology names its own step key");
    // The record: the failure, for the step key on screen, with no range.
    const r = s.contour.stepRange as { key: string; min: number | null; max: number | null; error?: string | null } | null;
    assert.ok(r, "a record lands for the step key: the measure is not left pending");
    assert.equal(r.key, key, "the record is the failed step key's, not the last measured one's (the measure is not left pending)");
    assert.deepEqual([r.min, r.max], [null, null]);
    assert.match(r.error ?? "", EVICTED);
    // The view: not measured, failed with why.
    const v = failed(h);
    assert.ok(v, `the view carries the failure: ${JSON.stringify(contourView(s))}`);
    assert.equal(v.stepMeasured, false);
    assert.match(v.stepFailed!, EVICTED);
    assert.deepEqual([v.clim.min, v.clim.max], [null, null], "no range is made up for a failed step");
    // The legend: the failure and its reason, as a note, never "step 1 loading".
    const l = contourLines(s, v);
    assert.equal(l.state, "step 1: its range could not be measured (RangeError: plan ids evicted)");
    assert.equal(l.loading, false);
    // The caps: they report the failure instead of waiting for a range that never comes.
    assert.deepEqual(capInputs(s, h.blobs, h.effects.currentStep()), { none: NO_CAP });
    // The planes panel prints `cutFaceNote` under "Contour on cut face" (panels/planes.ts): the same sentence. Only
    // while coloured by contour, and after the mesh's own reasons (a mesh with no node table says that first).
    assert.equal(cutFaceNote(s), NO_CAP, "the planes panel says why there is no cap");
    assert.equal(cutFaceNote({ ...s, visibility: { ...s.visibility, colourBy: "group" } }), null, "not while coloured by group");
    assert.equal(cutFaceNote({ ...s, mesh: { ...s.mesh!, nodes: undefined } }), NO_NODE_TABLE, "the mesh's own reason first");
    // Every solid hidden: the failure is said before ALL_SOLIDS_HIDDEN, as `capInputs` says it (#3341 re-review note 4).
    const hidden: State = { ...s, visibility: { ...s.visibility, hidden: Object.keys(s.decls) } };
    assert.equal(cutFaceNote({ ...hidden, visibility: { ...hidden.visibility, colourBy: "group" } }), ALL_SOLIDS_HIDDEN, "precondition: every solid is hidden");
    assert.equal(cutFaceNote(hidden), NO_CAP, "the failure first, before every solid hidden");
    assert.deepEqual(capInputs(hidden, h.blobs, h.effects.currentStep()), { none: NO_CAP }, "the caps say the same first");
    // The render mode's waiter: refused at once with the reason (before, the 30 s timeout with no reason).
    const w = await waited(h, false);
    assert.deepEqual(w, { result: REASON, ms: 0 });
    // The failure holds for its key: unrelated events do not measure it again.
    const reads = fault.reads;
    for (let i = 0; i < 5; i++) {
      h.store.dispatch({ type: "setContourCmap", cmap: i % 2 ? "jet" : "viridis" });
      await settle();
    }
    assert.equal(fault.reads, reads, "not measured again while its failure is shown");
    assert.equal(h.store.get().contour.stepRange, s.contour.stepRange);
  } finally {
    h.effects.dispose();
  }
});

test("VR5-j8: another step, another field, or a re-read measures again and clears the failure", async (t) => {
  t.mock.method(console, "error", () => undefined);
  const { h, fault } = await solid();
  const T = h.store.get().results!.stages[0]!.time.length;
  assert.ok(T >= 2, `stage 0 has at least two steps (${T})`);
  // The node plan is memoised in one slot per topology (state/extrapolation.ts `planFor`), so a fresh failure
  // moves to the other node topology with the fault armed: its plan is built again, and throws.
  const failAt = async (mode: "node" | "node_discrete") => {
    fault.armed = true;
    h.store.dispatch({ type: "setContourGauss", mode });
    await until(() => failed(h) !== null, `the ${mode} step range failed`);
    fault.armed = false;
    return contourKeysOf(h.store.get())!.step;
  };
  try {
    // Another test can leave a node plan in that one slot under this join key (#3341 re-review note 1): measure the
    // other node topology first, as `failNode` does, so the first failure builds the node plan again, and throws.
    h.store.dispatch({ type: "setContourGauss", mode: "node_discrete" });
    await until(() => measured(h) !== null && contourKeysOf(h.store.get())!.step.includes("@node_discrete|"), "node_discrete measured");
    // Another step.
    const k0 = await failAt("node");
    h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 0, step: 1 } });
    loadingNow(h, "another step");
    await until(() => measured(h) !== null && h.effects.currentStep()?.step === 1, "step 1 measured");
    const v1 = measured(h)!;
    assert.notEqual(contourKeysOf(h.store.get())!.step, k0);
    assert.equal(v1.stepFailed, null, "another step is not failed");
    assert.equal(contourLines(h.store.get(), v1).state, null);
    assert.deepEqual(await waited(h, true), { result: null, ms: 0 }, "the measured step is shown");
    // Another field (a component: the join is the field's, so it is kept).
    const k1 = await failAt("node_discrete");
    h.store.dispatch({ type: "setContourField", field: "stress", component: "stress_yy", source: "element" });
    loadingNow(h, "another field");
    await until(() => measured(h) !== null && h.effects.currentStep()?.element === "stress_yy", "stress_yy measured");
    assert.notEqual(contourKeysOf(h.store.get())!.step, k1);
    assert.equal(measured(h)!.stepFailed, null, "another field is not failed");
    // A re-read: the same step key, its failure dropped, measured again on the new read's blobs.
    const k2 = await failAt("node");
    assert.ok(await h.effects.openResults(SOLID_RESULTS));
    assert.equal(h.store.get().contour.stepRange, null, "the re-read drops the failure");
    h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 0, step: 1 } });
    await until(() => measured(h) !== null && h.effects.currentStep()?.element === "stress_yy", "stress_yy measured on the re-read");
    assert.equal(contourKeysOf(h.store.get())!.step, k2, "the re-read keeps the step key");
    assert.equal(measured(h)!.stepFailed, null, "the re-read is not failed");
  } finally {
    h.effects.dispose();
  }
});

test("VR5-j8: the reducer keeps no range with a failure, drops another key's, and refuses an error that is not a string", async (t) => {
  t.mock.method(console, "error", () => undefined);
  const { h } = await solid();
  try {
    const key = contourKeysOf(h.store.get())!.step;
    const before = h.store.get().contour.stepRange;
    h.store.dispatch({ type: "contourStepRange", key: "another|step", min: null, max: null, error: "late" });
    assert.equal(h.store.get().contour.stepRange, before, "a late failure for another key is dropped");
    assert.throws(() => h.store.dispatch({ type: "contourStepRange", key, min: 0, max: 1, error: 42 as never }), RangeError);
    h.store.dispatch({ type: "contourStepRange", key, min: 0, max: 1, error: "boom" });
    assert.deepEqual(h.store.get().contour.stepRange, { key, min: null, max: null, error: "boom" }, "a failure carries no range");
    h.store.dispatch({ type: "contourStepRange", key, min: 0, max: 1, error: "" });
    assert.deepEqual(h.store.get().contour.stepRange, { key, min: null, max: null, error: "unknown error" }, "an empty reason is still a failure");
    h.store.dispatch({ type: "contourStepRange", key, min: 0, max: 1 });
    assert.deepEqual(h.store.get().contour.stepRange, { key, min: 0, max: 1, error: null }, "no error is a measured range");
  } finally {
    h.effects.dispose();
  }
});

test("VR5-j8 (#3341 review 1): the caps slice again when the same step key later measures, and the note clears", async (t) => {
  t.mock.method(console, "error", () => undefined);
  const { h, fault } = await solid();
  // The viewport's own cap layer, following the store, with one plane through the solid.
  h.store.dispatch({ type: "addClipPlane", normal: [1, 0, 0] });
  const caps = new CapLayer();
  const sync = () => caps.sync(h.store.get(), h.blobs, h.effects.currentStep(), false);
  const off = h.store.subscribe(sync);
  try {
    sync();
    assert.equal(caps.count, 1, "precondition: the measured per-cell step has its cap");
    assert.equal(caps.note, null);
    await failNode(h, fault);
    await until(() => failed(h) !== null, "the node step range failed");
    const k = contourKeysOf(h.store.get())!.step;
    assert.equal(caps.count, 0, "a failed step has no cap");
    assert.equal(caps.note, NO_CAP, "the caps say why");
    assert.equal(cutFaceNote(h.store.get()), NO_CAP, "and so does the planes panel");
    // The fault clears, and the same step key is measured again: another step, then back. The other step is read
    // before going back (ADR 0145 D5 S9b: the step job keeps the last step that landed, and one asked again before another
    // replaced it is served from it, as the same data: the failed range is not measured again for data it already measured).
    fault.armed = false;
    h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 0, step: 1 } });
    await until(() => h.effects.currentStep()?.step === 1, "the other step read");
    h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 0, step: 0 } });
    await until(() => measured(h) !== null && h.effects.currentStep()?.step === 0, "the same key measured on the refetched step");
    await settle();
    assert.equal(contourKeysOf(h.store.get())!.step, k, "the same step key as the failure's");
    const fresh = new CapLayer();
    fresh.sync(h.store.get(), h.blobs, h.effects.currentStep(), false);
    assert.equal(fresh.count, 1, "a fresh layer draws the cap");
    assert.equal(caps.count, 1, "the layer that showed the failure draws it again (its slice key named the failure)");
    assert.equal(caps.note, null, "and its note is cleared");
    assert.equal(cutFaceNote(h.store.get()), null, "the planes panel no longer says it");
    assert.ok(caps.settledFor(h.store.get()), "settled on the measured step");
  } finally {
    off();
    h.effects.dispose();
  }
});

test("VR5-j8 (#3341 re-review note 3): a nodal (ready) step that fails drops its cap and says why, and its recovery slices again", async (t) => {
  t.mock.method(console, "error", () => undefined);
  const h = harness();
  if (!(await h.effects.open(SOLID))) throw new Error(`model ${SOLID} did not load`);
  if (!(await h.effects.openResults(SOLID_RESULTS))) throw new Error(`results ${SOLID_RESULTS} did not load`);
  h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 0, step: 0 } });
  h.store.dispatch({ type: "setColourBy", by: "contour" });
  h.store.dispatch({ type: "setContourRange", range: "step" });
  h.store.dispatch({ type: "setContourField", field: "displacement", component: "displacement_x", source: "nodal" });
  const ready = () => {
    const v = contourView(h.store.get());
    return v.state === "ready" ? v : null;
  };
  await until(() => ready()?.stepMeasured === true && h.effects.currentStep()?.step === 0, "displacement_x measured");
  h.store.dispatch({ type: "addClipPlane", normal: [1, 0, 0] });
  const caps = new CapLayer();
  const sync = () => caps.sync(h.store.get(), h.blobs, h.effects.currentStep(), false);
  const off = h.store.subscribe(sync);
  try {
    sync();
    assert.equal(caps.count, 1, "precondition: the measured nodal step has its cap");
    assert.equal(caps.note, null);
    // No real fault reaches a nodal measure, so the failure is dispatched as the effects land one, on the measured key.
    const key = contourKeysOf(h.store.get())!.step;
    h.store.dispatch({ type: "contourStepRange", key, min: null, max: null, error: "RangeError: plan ids evicted" });
    await settle();
    assert.equal(ready()?.stepFailed, "RangeError: plan ids evicted", "the ready view carries the failure");
    assert.equal(caps.count, 0, "the failed nodal step has no cap (its slice key names the failure)");
    assert.equal(caps.note, NO_CAP, "the caps say why");
    assert.equal(cutFaceNote(h.store.get()), NO_CAP, "and so does the planes panel");
    // The same key measured again: sliced again, the note cleared.
    h.store.dispatch({ type: "contourStepRange", key, min: 0, max: 1 });
    await settle();
    assert.equal(caps.count, 1, "the same key measured: the cap is back");
    assert.equal(caps.note, null);
  } finally {
    off();
    h.effects.dispose();
  }
});

/** Enough of the DOM for mountLegend (as test/legend/rangeButtons.test.ts's). */
class FakeEl {
  tagName: string;
  id = "";
  className = "";
  title = "";
  value = "";
  type = "";
  step = "";
  min = "";
  label = "";
  hidden = false;
  disabled = false;
  selected = false;
  open = false;
  dataset: Record<string, string | undefined> = {};
  style: Record<string, string> = {};
  children: (FakeEl | string)[] = [];
  listeners = new Map<string, ((ev?: unknown) => void)[]>();
  constructor(tag: string) {
    this.tagName = tag.toUpperCase();
  }
  append(...xs: (FakeEl | string)[]) {
    this.children.push(...xs);
  }
  replaceChildren(...xs: (FakeEl | string)[]) {
    this.children = [...xs];
  }
  remove() {}
  setCustomValidity() {}
  addEventListener(type: string, fn: (ev?: unknown) => void) {
    this.listeners.set(type, [...(this.listeners.get(type) ?? []), fn]);
  }
  removeEventListener(type: string, fn: (ev?: unknown) => void) {
    this.listeners.set(type, (this.listeners.get(type) ?? []).filter((f) => f !== fn));
  }
  get textContent(): string {
    return this.children.map((c) => (typeof c === "string" ? c : c.textContent)).join("");
  }
  set textContent(v: string) {
    this.children = [v];
  }
  all(pred: (e: FakeEl) => boolean): FakeEl[] {
    const out: FakeEl[] = pred(this) ? [this] : [];
    for (const c of this.children) if (typeof c !== "string") out.push(...c.all(pred));
    return out;
  }
}

test("VR5-j8 (#3341 review 3): the Contour card's heading, which a collapsed card keeps, says the step range failed", async (t) => {
  t.mock.method(console, "error", () => undefined);
  const { h, fault } = await solid();
  const els = new Map(["legend", "display", "deform", "viewport-scale", "contour"].map((id) => [id, new FakeEl(id === "viewport-scale" ? "div" : "aside")]));
  const prevDoc = (globalThis as { document?: unknown }).document;
  (globalThis as { document?: unknown }).document = {
    title: "",
    documentElement: { dataset: { theme: "dark" } },
    createElement: (tag: string) => new FakeEl(tag),
    getElementById: (id: string) => els.get(id) ?? null,
  };
  let unmount: (() => void) | null = null;
  try {
    unmount = mountLegend(h.store);
    const card = els.get("contour")!;
    // renderer/style.css: a collapsed card hides every child but its first, the h3.
    const heading = () => {
      const first = card.children[0];
      assert.ok(first instanceof FakeEl && first.tagName === "H3", "the card's first child is its heading");
      return first.textContent;
    };
    const body = () => card.children.slice(1).map((c) => (typeof c === "string" ? c : c.textContent)).join("\n");
    assert.equal(heading(), "Contour", "a measured step: the heading names the card only");
    await failNode(h, fault);
    await until(() => failed(h) !== null, "the node step range failed");
    assert.equal(heading(), "Contourstep 1: range failed", "the heading says the step range failed");
    assert.equal(card.all((e) => e.className === "step-pending refused-field").length, 1, "once, as a refusal");
    assert.ok(body().includes("step 1: its range could not be measured (RangeError: plan ids evicted)"), "the body note gives why");
    // Measured again (another step): the heading names the card only.
    fault.armed = false;
    h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 0, step: 1 } });
    // Synchronously, before step 2 is measured: loading, not failed (the heading states the failed state only).
    assert.equal(heading(), "Contourstep 2 loading", "a step not yet measured is loading in the heading, not failed");
    await until(() => measured(h) !== null && h.effects.currentStep()?.step === 1, "step 2 measured");
    assert.equal(heading(), "Contour", "the failure leaves the heading with its key");
  } finally {
    unmount?.();
    (globalThis as { document?: unknown }).document = prevDoc;
    h.effects.dispose();
  }
});
