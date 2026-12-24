// #3467: a step whose shell cracks fail to build draws none, and the Cracks card says why. The layer kept what it drew
// before: the last step's cracks stood on the new step with no message. The failure is planted in the values the step
// hands the layer, so any reason a build throws for is covered, and the viewport, the store and the card are the app's.

import assert from "node:assert/strict";
import { after, test } from "node:test";
import { fileURLToPath } from "node:url";
import { renderCracks } from "../../src/panels/cracks.ts";
import type { StepValues } from "../../src/renderer/contour.ts";
import type { Event } from "../../src/state/types.ts";
import { opened } from "../contour/harness.ts";
import { settle, viewportOver } from "./headless.ts";

const fixture = (name: string) => fileURLToPath(new URL(`../../fixtures/${name}`, import.meta.url));
const h = await opened(fixture("ladruno_shells3d.h5"), fixture("ladruno_shells3d.ladruno"));
const v = viewportOver(h);
after(() => {
  v.dispose();
  h.effects.dispose();
  h.host.close();
});

const go = async (what: string, ...events: Event[]) => {
  for (const e of events) h.store.dispatch(e);
  await settle(h, v.viewport, what);
};
const step = (k: number): Event => ({ type: "setResultStep", step: k });
const drawn = () => {
  const { root } = v.viewport.cracks;
  return root.visible && root.children.some((c) => c.visible);
};
/** The card's text, from a stand-in for the elements it makes (as test/shellCracks.test.ts). */
const card = (): string => {
  class El {
    kids: (El | string)[] = [];
    dataset = {};
    style = {};
    append(...xs: (El | string)[]) {
      this.kids.push(...xs);
    }
    addEventListener() {}
    set textContent(v: string) {
      this.kids = [v];
    }
    text(): string {
      return this.kids.map((k) => (typeof k === "string" ? k : k.text())).join(" ");
    }
  }
  const g = globalThis as { document?: unknown }, was = g.document;
  g.document = { documentElement: { dataset: { theme: "dark" } }, createElement: () => new El() };
  try {
    return (renderCracks(h.store.get()) as unknown as El).text();
  } finally {
    g.document = was;
  }
};

for (const style of ["lines", "ticks"] as const) {
  test(`a step whose crack ${style} fail to build draws none and the card says why; the next step draws its own`, async () => {
    await go("the setup", { type: "setPhase", at: { kind: "results", stage: 0, step: 3 } }, { type: "setCracks", on: true, style });
    assert.ok(drawn(), "step 3 draws cracks");
    assert.doesNotMatch(card(), /not drawn/);

    const step4 = (s: StepValues | null) =>
      s && s.step === 4 && s.layers
        ? { ...s, layers: Object.fromEntries(Object.entries(s.layers).map(([id, l]) => [id, { ...l, get values(): Float64Array { throw new RangeError("planted"); } }])) }
        : s;
    v.viewport.setStepSource(() => step4(h.effects.currentStep() as unknown as StepValues | null) as unknown as StepValues | null);
    await go("step 4", step(4));
    assert.equal(drawn(), false, "step 3's cracks are not left on step 4");
    assert.match(card(), /not drawn: this step's shell cracks \(planted\)/);

    await go("a larger size", { type: "setCracks", scale: 2 });
    assert.equal(drawn(), false);
    assert.match(card(), /planted/);

    await go("step 5", step(5));
    assert.ok(drawn(), "step 5 draws its own");
    assert.doesNotMatch(card(), /not drawn/);

    await go("step 4 again, cracks off", step(4), { type: "setCracks", on: false, scale: 1 });
    assert.equal(h.store.get().cracks.notice, null, "nothing to draw is no failure");
    v.viewport.setStepSource(() => h.effects.currentStep() as unknown as StepValues | null);
  });
}
