// UI panel tests for ADR 0142 Slice 3:
// - Unified Cracks card (`panels/cracks.ts`) on AEM stages (V10 fix)
// - `#aem-scale` (`panels/aemScale.ts`)
// - `#display`, `#deform`, `#contour` (`panels/legend.ts`) on standalone AEM
// - `#phase` (`panels/phase.ts`) AEM stage & output scrubber

import assert from "node:assert/strict";
import { test } from "node:test";
import { mountAemScale } from "../src/panels/aemScale.ts";
import { renderCracks } from "../src/panels/cracks.ts";
import { deformLines, mountLegend } from "../src/panels/legend.ts";
import { mountPhase } from "../src/panels/phase.ts";
import { aemFieldsForDim } from "../src/state/aem.ts";
import { Store } from "../src/state/store.ts";
import type { AemStageInfo, Event } from "../src/state/types.ts";

class DomEl {
  tag: string;
  id = "";
  className = "";
  title = "";
  value = "";
  type = "";
  step = "";
  min = "";
  max = "";
  hidden = false;
  disabled = false;
  selected = false;
  open = false;
  label = "";
  dataset: Record<string, string | undefined> = {};
  style: Record<string, unknown> = {
    setProperty() {},
    removeProperty() {},
  };
  children: (DomEl | string)[] = [];
  parent: DomEl | null = null;
  listeners = new Map<string, (() => void)[]>();
  classList = {
    add: (c: string) => {
      if (!this.className.split(" ").includes(c)) this.className = `${this.className} ${c}`.trim();
    },
    remove: (c: string) => {
      this.className = this.className
        .split(" ")
        .filter((x) => x !== c)
        .join(" ");
    },
  };
  invalid = "";

  constructor(tag = "div") {
    this.tag = tag;
  }
  append(...xs: (DomEl | string)[]) {
    for (const x of xs) if (typeof x !== "string") x.parent = this;
    this.children.push(...xs);
  }
  replaceChildren(...xs: (DomEl | string)[]) {
    for (const x of xs) if (typeof x !== "string") x.parent = this;
    this.children = [...xs];
  }
  remove() {
    if (this.parent) this.parent.children = this.parent.children.filter((c) => c !== this);
    this.parent = null;
  }
  setAttribute() {}
  setCustomValidity(m: string) {
    this.invalid = m;
  }
  addEventListener(ev: string, fn: () => void) {
    const arr = this.listeners.get(ev) ?? [];
    arr.push(fn);
    this.listeners.set(ev, arr);
  }
  removeEventListener(ev: string, fn: () => void) {
    const arr = this.listeners.get(ev);
    if (arr) this.listeners.set(ev, arr.filter((f) => f !== fn));
  }
  trigger(ev: string) {
    for (const fn of this.listeners.get(ev) ?? []) fn();
  }
  get textContent(): string {
    return this.children.map((c) => (typeof c === "string" ? c : c.textContent)).join("");
  }
  set textContent(v: string) {
    this.children = [v];
  }
  getBoundingClientRect() {
    return { height: 32, width: 400, top: 0, left: 0, right: 400, bottom: 32 };
  }
  querySelector(sel: string): DomEl | null {
    const cls = sel.startsWith(".") ? sel.slice(1) : sel;
    return this.all((e) => e.className.split(" ").includes(cls))[0] ?? null;
  }
  all(pred: (e: DomEl) => boolean): DomEl[] {
    return [...(pred(this) ? [this] : []), ...this.children.flatMap((c) => (typeof c === "string" ? [] : c.all(pred)))];
  }
}

function makeAemStore(): Store {
  const store = new Store();
  const stage: AemStageInfo = {
    id: "MODEL_STAGE[0]",
    name: "collapse_3d",
    ndm: 3,
    numBlocks: 24,
    numInterfaces: 40,
    hasInterfaces: true,
    nOutputs: 5,
    steps: [0, 10, 20, 30, 40],
    time: [0, 0.1, 0.2, 0.3, 0.4],
    fields: aemFieldsForDim(3),
    torn: null,
  };
  store.dispatch({ type: "aemOpened", path: "/tmp/collapse_3d.ladruno" });
  store.dispatch({ type: "aemLoaded", path: "/tmp/collapse_3d.ladruno", stages: [stage], unread: [] });
  store.dispatch({
    type: "aemFrame",
    frame: {
      stage: 0,
      output: 4,
      status: "ready",
      error: null,
      blocks: 24,
      noValue: 0,
      range: { min: 0, max: 0.45 },
      intactInterfaces: 28,
      crackedInterfaces: 7,
      separatedInterfaces: 5,
      debrisBlocks: 2,
      activeContacts: 3,
    },
  });
  return store;
}

function withFakeDoc<T>(ids: string[], fn: (els: Record<string, DomEl>) => T): T {
  const prevDoc = (globalThis as { document?: unknown }).document;
  const els: Record<string, DomEl> = {};
  for (const id of ids) {
    const e = new DomEl();
    e.id = id;
    els[id] = e;
  }
  const root = new DomEl("html");
  root.dataset["theme"] = "dark";
  (globalThis as { document?: unknown }).document = {
    documentElement: root,
    body: new DomEl("body"),
    getElementById: (id: string) => els[id] ?? null,
    createElement: (tag: string) => new DomEl(tag),
    createElementNS: (_ns: string, tag: string) => new DomEl(tag),
  };
  try {
    return fn(els);
  } finally {
    (globalThis as { document?: unknown }).document = prevDoc;
  }
}

test("unified Cracks card renders AEM cracks toggle, damage field, colormap, min-dmg threshold, and counts (V10)", () => {
  const store = makeAemStore();
  withFakeDoc([], () => {
    const events: Event[] = [];
    const box = renderCracks(store.get(), (e) => events.push(e)) as unknown as DomEl | null;
    assert.ok(box, "unified Cracks card renders for an AEM stage with interfaces");

    const toggle = box.all((e) => e.className.includes("cracks-toggle"))[0]!;
    assert.equal(toggle.textContent, "AEM cracks");
    toggle.trigger("click");

    const fieldSel = box.all((e) => e.className.includes("cracks-field"))[0]!;
    assert.ok(fieldSel.textContent.includes("damage"));

    const cmapSel = box.all((e) => e.className.includes("cracks-cmap"))[0]!;
    cmapSel.value = "viridis";
    cmapSel.trigger("change");

    const minIn = box.all((e) => e.className.includes("cracks-min-damage"))[0]!;
    minIn.value = "0.25";
    minIn.trigger("change");

    const counts = box.all((e) => e.className.includes("aem-cracks-counts"))[0]!;
    assert.match(counts.textContent, /28 intact · 7 cracked · 5 separated/);

    assert.deepEqual(events, [
      { type: "setCracks", on: false },
      { type: "setCracks", cmap: "viridis" },
      { type: "setCracks", minDamage: 0.25 },
    ]);
  });
});

test("#aem-scale shows title, ticks, and range when contoured and hides when switched to plain", () => {
  const store = makeAemStore();
  withFakeDoc(["aem-scale"], (els) => {
    const dispose = mountAemScale(store);
    try {
      const scale = els["aem-scale"]!;
      assert.equal(scale.hidden, false);
      assert.match(scale.textContent, /AEM · Displacement \|u\|/);
      assert.match(scale.textContent, /0\.45/);

      store.dispatch({ type: "setAemColour", colour: null });
      assert.equal(scale.hidden, true, "hides scale when switched to plain concrete tint");
    } finally {
      dispose();
    }
  });
});

test("#display, #deform, and #contour unhide on standalone AEM and dispatch setAemColour / setDeformScale", () => {
  const store = makeAemStore();
  const lines = deformLines(store.get());
  assert.equal(lines.available, true);
  assert.ok(lines.notes.some((n) => n.text.includes("Rodrigues SO(3)")));

  withFakeDoc(["legend", "display", "deform", "viewport-scale", "contour"], (els) => {
    const dispose = mountLegend(store);
    try {
      assert.equal(els["legend"]!.hidden, true, "Physical groups stays hidden with no FE mesh");
      assert.equal(els["display"]!.hidden, false, "#display shows Blocks + Contour colormap");
      assert.equal(els["deform"]!.hidden, false, "#deform unhides for AEM");
      assert.equal(els["contour"]!.hidden, false, "#contour unhides for AEM");

      const fieldSel = els["contour"]!.all((e) => e.className.includes("aem-contour-field"))[0]!;
      fieldSel.value = "KE";
      fieldSel.trigger("change");
      assert.equal(store.get().aem?.colour, "KE");

      const scaleInput = els["deform"]!.all((e) => e.className === "deform-scale")[0]!;
      scaleInput.value = "5";
      scaleInput.trigger("change");
      assert.equal(store.get().deform.scale, 5);

      // V3: scrubbing steps + loading/ready frames must NOT rebuild #display or #contour <select>!
      const fieldSelAfter = els["contour"]!.all((e) => e.className.includes("aem-contour-field"))[0]!;
      const displayChildBefore = els["display"]!.children[0]!;
      store.dispatch({ type: "setAemOutput", output: 2 });
      store.dispatch({
        type: "aemFrame",
        frame: {
          stage: 0,
          output: 2,
          status: "loading",
          error: null,
          blocks: 0,
          noValue: 0,
          range: null,
          intactInterfaces: 0,
          crackedInterfaces: 0,
          separatedInterfaces: 0,
          debrisBlocks: 0,
          activeContacts: 0,
        },
      });
      store.dispatch({
        type: "aemFrame",
        frame: {
          stage: 0,
          output: 2,
          status: "ready",
          error: null,
          blocks: 24,
          noValue: 0,
          range: { min: 0, max: 0.2 },
          intactInterfaces: 35,
          crackedInterfaces: 3,
          separatedInterfaces: 2,
          debrisBlocks: 5,
          activeContacts: 1,
        },
      });
      assert.strictEqual(els["contour"]!.all((e) => e.className.includes("aem-contour-field"))[0], fieldSelAfter, "V3: <select> survives step scrub without rebuild");
      assert.strictEqual(els["display"]!.children[0], displayChildBefore, "V3: #display is not rebuilt on step scrub");
      assert.match(els["contour"]!.textContent, /5 debris/, "V3: debris count updates in place");
    } finally {
      dispose();
    }
  });
});

test("#phase unhides AEM stage scrubber and steps outputs via setAemOutput", () => {
  const store = makeAemStore();
  withFakeDoc(["phase"], (els) => {
    const dispose = mountPhase(store);
    try {
      const bar = els["phase"]!;
      assert.equal(bar.hidden, false);
      assert.match(bar.textContent, /step 5\/5/);

      const back = bar.all((e) => e.className.includes("step-back"))[0]!;
      back.trigger("click");
      assert.equal(store.get().aem?.output, 3);
      assert.match(bar.textContent, /step 4\/5/);
    } finally {
      dispose();
    }
  });
});
