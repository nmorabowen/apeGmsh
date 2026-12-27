// The markers of drawn nodes with no displacement can be turned off: a stage
// that records only part of the model (contour_nodata's Top is never recorded)
// covers the rest in squares. Off hides the squares and nothing else: the
// nodes stay undeformed, and the card and the banner still count them.
import assert from "node:assert/strict";
import { after, test } from "node:test";
import { deformLines, mountLegend } from "../../src/panels/legend.ts";
import { viewShotOf } from "../../src/spec/snapshot.ts";
import { deformView, noticesOf } from "../../src/state/selectors.ts";
import type { Event } from "../../src/state/types.ts";
import { drawnBy, settle, viewportOver } from "../contract/headless.ts";
import { flip, o1 } from "../contract/o1.ts";
import { NODATA, NODATA_RESULTS, opened, until, withThemeTarget } from "../contour/harness.ts";

const closers: (() => void)[] = [];
after(() => closers.forEach((close) => close()));
const erect: Event = { type: "setPhase", at: { kind: "results", stage: 1, step: 1 } };

/** contour_nodata, stage erect, deformed: Top's own nodes are drawn and have no displacement. */
async function partial() {
  const h = await opened(NODATA, NODATA_RESULTS);
  h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 1, step: 1 } });
  h.store.dispatch({ type: "setDeform", on: true });
  await until(() => {
    const v = deformView(h.store.get());
    return v.state === "partial" && h.effects.currentDisplacement()?.key === v.keys.disp;
  }, "the partial deformed shape");
  return h;
}

test("markers off: the squares go, on: they come back as they were, and each equals a fresh run (O1)", async () => {
  const failures = await o1(
    closers,
    "contour_nodata.h5",
    "contour_nodata.results.h5",
    [{ type: "setDeform", on: true }, erect],
    () => [
      flip("missing markers off", { type: "setMissingMarkers", on: false }, { type: "setMissingMarkers", on: true }),
      { what: "missing markers off, a step, on", to: [{ type: "setMissingMarkers", on: false }, { type: "setPhase", at: { kind: "results", stage: 1, step: 0 } }, { type: "setMissingMarkers", on: true }], back: [erect] },
    ],
    ["missingMarkers.root"],
  );
  assert.deepEqual(failures, [], failures.join("\n"));
  // Off draws no marker at all (the O1 above proves only that off and on each match a fresh run).
  const h = withThemeTarget(await opened(NODATA, NODATA_RESULTS));
  const v = viewportOver(h);
  closers.push(() => {
    v.dispose();
    h.effects.dispose();
    h.host.close();
  });
  const drawn = async (events: readonly Event[]) => {
    for (const e of events) h.store.dispatch(e);
    await settle(h, v.viewport, "the markers", () => v.frames.flush());
    v.frames.flush();
    return Object.keys(drawnBy(v.viewport)).filter((k) => k.includes("/missingMarkers.root#"));
  };
  assert.ok((await drawn([{ type: "setDeform", on: true }, erect])).length > 0, "on: the markers are drawn");
  assert.deepEqual(await drawn([{ type: "setMissingMarkers", on: false }]), [], "off: none is drawn");
  assert.ok((await drawn([{ type: "setMissingMarkers", on: true }])).length > 0, "on again");
});

test("markers off: the count stays in the card and the banner, and a snapshot names what it cannot carry", async () => {
  const h = await partial();
  try {
    const pose = { eye: [5, -4, 3], target: [0, 0, 0], up: [0, 0, 1] } as const;
    const told = () => {
      const s = h.store.get();
      return { card: deformLines(s).partial!, banner: noticesOf(s).find((n) => n.startsWith("Deformed shape:"))!, outside: viewShotOf(s, pose as never).outside.filter((x) => /markers/.test(x)) };
    };
    const on = told();
    h.store.dispatch({ type: "setMissingMarkers", on: false });
    const off = told();
    assert.equal(off.card, on.card.replace("drawn undeformed, marked", "drawn undeformed, markers off"));
    assert.notEqual(off.card, on.card);
    assert.equal(off.banner, on.banner.replace("undeformed and marked,", "undeformed (their markers are off),"));
    assert.notEqual(off.banner, on.banner);
    assert.deepEqual([on.outside.length, off.outside.length], [0, 1]);
    assert.throws(() => h.store.dispatch({ type: "setMissingMarkers", on: "no" as never }), /setMissingMarkers/);
  } finally {
    h.effects.dispose();
    h.host.close();
  }
});

/** Enough of the DOM for mountLegend (as test/legend/rangeButtons.test.ts's). */
class FakeEl {
  tagName: string;
  className = "";
  hidden = false;
  dataset: Record<string, string | undefined> = {};
  style: Record<string, string> = {};
  children: (FakeEl | string)[] = [];
  listeners = new Map<string, (() => void)[]>();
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
  addEventListener(type: string, fn: () => void) {
    this.listeners.set(type, [...(this.listeners.get(type) ?? []), fn]);
  }
  removeEventListener(type: string, fn: () => void) {
    this.listeners.set(type, (this.listeners.get(type) ?? []).filter((f) => f !== fn));
  }
  click() {
    for (const fn of this.listeners.get("click") ?? []) fn();
  }
  set textContent(v: string) {
    this.children = [v];
  }
  all(pred: (e: FakeEl) => boolean): FakeEl[] {
    return [...(pred(this) ? [this] : []), ...this.children.flatMap((c) => (typeof c === "string" ? [] : c.all(pred)))];
  }
}

test("the Deformed card's markers button turns them off and on again", async () => {
  const h = await partial();
  const els = new Map(["legend", "display", "deform", "viewport-scale", "contour"].map((id) => [id, new FakeEl("div")]));
  const g = globalThis as { document?: unknown };
  const prevDoc = g.document;
  g.document = { title: "", documentElement: { dataset: { theme: "dark" } }, createElement: (t: string) => new FakeEl(t), getElementById: (id: string) => els.get(id) ?? null };
  let unmount: (() => void) | null = null;
  try {
    unmount = mountLegend(h.store);
    const button = () => els.get("deform")!.all((e) => e.tagName === "BUTTON" && e.className.startsWith("deform-markers"));
    assert.deepEqual(button().map((b) => b.className), ["deform-markers on"]);
    button()[0]!.click();
    assert.equal(h.store.get().deform.markers, false);
    assert.deepEqual(button().map((b) => b.className), ["deform-markers"], "the way back stays in the card");
    button()[0]!.click();
    assert.equal(h.store.get().deform.markers, true);
  } finally {
    unmount?.();
    g.document = prevDoc;
    h.effects.dispose();
    h.host.close();
  }
});
