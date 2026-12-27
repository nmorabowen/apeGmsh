// Spotlight (`Ctrl+K` / `Cmd+K`), the pure Search Engine (`state/search.ts`),
// the Search window (`panels/windows/search.ts`), and the exhaustive EventType
// ledger (`SPOTLIGHT_EVENT_LEDGER`).

import assert from "node:assert/strict";
import { readdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import * as h5wasm from "h5wasm/node";
import { openModel } from "../src/reader/node.ts";
import { focusOf } from "../src/renderer/selection.ts";
import { elementMaskOf, visibleMaps } from "../src/state/kernels/visible.ts";
import { BlobStore } from "../src/state/blobs.ts";
import { loadModel } from "../src/state/load.ts";
import {
  clauseLabel,
  contourView,
  elementsOfDecl,
  hiddenElementsOf,
  indexOf,
  inspectedBatchOf,
  inspectedGroupsOf,
  parseSearchText,
  rangeKindOf,
  rangeOptionsOf,
  runSearchTerms,
  searchResultsOf,
  selectedElementsOf,
  SPOTLIGHT_EVENT_LEDGER,
  spotlightViewOf,
} from "../src/state/selectors.ts";
import { FIXED_NOTHING_TO_START, spotlightViewOf as spotlightViewWith } from "../src/state/spotlight.ts";
import { customCmapId } from "../src/state/contour.ts";
import { initialState, reduce, Store, type State } from "../src/state/store.ts";
import type { EventType } from "../src/state/types.ts";
import { harness, opened } from "./contour/harness.ts";
import { readUserResultColumn, readUserSet, type UserH5 } from "../src/reader/userFile.ts";
import { UserResultFeed } from "../src/renderer/contour.ts";
import { userEventOf } from "../src/state/reduce.ts";

await h5wasm.ready;
const H5 = h5wasm as unknown as UserH5;

const fixtures = join(dirname(fileURLToPath(import.meta.url)), "..", "fixtures");
const shoeModel = await openModel(join(fixtures, "shoebuckle.h5"));
const shoeBlobs = new BlobStore();
const shoeLoad = loadModel(shoeModel, shoeBlobs);
const loaded: State = reduce(initialState, { type: "fileLoaded", artifact: "model", load: shoeLoad });

const defModel = await openModel(join(fixtures, "definitions.h5"));
const defBlobs = new BlobStore();
const defLoad = loadModel(defModel, defBlobs);
const defLoaded: State = reduce(initialState, { type: "fileLoaded", artifact: "model", load: defLoad });

// ---- 1. Exhaustive Event Ledger (`SPOTLIGHT_EVENT_LEDGER`) ------------------

test("SPOTLIGHT_EVENT_LEDGER classifies every EventType with a non-empty command/description or reason", () => {
  const entries = Object.entries(SPOTLIGHT_EVENT_LEDGER) as [EventType, (typeof SPOTLIGHT_EVENT_LEDGER)[EventType]][];
  assert.equal(entries.length, 181, "all 181 store events (#3471 added layerFailures; ADR 0145 Amendment 1 added saveBug and bugStatus; ADR 0138 added selectNodes, the selection undo and redo, selectSet, setSelectThrough and setSelectLasso, the Hinges card setHinges, VU9a added the seven workspace events, VU19 the four compare-door events, M2-S4 the ten particle events, ADR 0134 Amendment 5 the seven particle pick events, ADR 0142 D5 the nine AEM events, the Cracks card setCracks, the material tester form materialTestFormSet, and its overlay and CSV events materialTestRemoved, materialTestSaveRequested and materialTestSaved, and ADR 0137 D4 the memory warning memoryStatus, and ADR 0137 H1 openTool, toolStatus, toolsPaused and setPlaying, and #3133 setMaterialsFilter and showMoreMaterials, and setContourLevels, the contour's levels, and ADR 0143 S3 the six Building card events, and ADR 0145 D5 jobStatus, and S9h particleSetNamed, and the missing-displacement markers setMissingMarkers) are classified in SPOTLIGHT_EVENT_LEDGER");
  const exposedCommands = new Set<string>();
  for (const [eventType, entry] of entries) {
    if (entry.kind === "expose") {
      assert.ok(entry.command.trim().length > 0, `${eventType}: expose entry must name a command`);
      assert.ok(entry.description.trim().length > 0, `${eventType}: expose entry must have a description`);
      exposedCommands.add(entry.command);
    } else {
      assert.ok(entry.reason.trim().length > 0, `${eventType}: ${entry.kind} entry must state a reason`);
    }
  }
  assert.ok(exposedCommands.size >= 30, "at least 30 distinct user commands are exposed");
});

// ---- 2. Pure Search Engine (`src/state/search.ts`) --------------------------

test("indexOf caches ModelIndex per `s.decls` via WeakMap and rebuilds only when `s.decls` changes", () => {
  const idx1 = indexOf(loaded);
  const idx2 = indexOf(loaded);
  assert.equal(idx1, idx2, "WeakMap returns the exact same ModelIndex instance for the same s.decls");
  const toggled = reduce(loaded, { type: "setEdges", on: false });
  assert.equal(indexOf(toggled), idx1, "non-decls state transitions reuse the cached ModelIndex");
  assert.ok(idx1.types.includes("dispBeamColumn"));
  assert.ok(idx1.types.includes("line2"));
  assert.ok(idx1.facets.groups.includes("Arch"));
  assert.ok(idx1.facets.groups.includes("LeftColumn"));
  assert.ok(idx1.facets.groups.includes("RightColumn"));
});

test("parseSearchText and runSearchTerms evaluate boolean AND / &, OR / |, NOT / ! and facets", () => {
  // 1. Physical group query: matches group + label + 79 elements
  const archRes = runSearchTerms(loaded, parseSearchText("group:Arch"));
  assert.equal(archRes.elementCount, 79, "Arch has 79 elements");
  assert.ok(archRes.matched.some((d) => d.path === "mesh/physical_group/Arch"));

  // 2. Boolean AND (`and` and `&`): beams in Arch
  const archBeamsAnd = runSearchTerms(loaded, parseSearchText("group:Arch and type:dispBeamColumn and kind:element"));
  const archBeamsAmp = runSearchTerms(loaded, parseSearchText("group:Arch & type:dispBeamColumn & kind:element"));
  assert.equal(archBeamsAnd.total, 79);
  assert.equal(archBeamsAmp.total, 79);

  // 3. Boolean OR (`or` and `|`): LeftColumn or RightColumn elements
  const colsOr = runSearchTerms(loaded, parseSearchText("kind:element and group:LeftColumn or kind:element and group:RightColumn"));
  assert.equal(colsOr.elementCount, 44, "22 LeftColumn + 22 RightColumn = 44 elements");
  const colsPipe = runSearchTerms(loaded, parseSearchText("group:LeftColumn | group:RightColumn"));
  assert.equal(colsPipe.elementCount, 44);

  // 4. Boolean NOT (`not`, `!`, `-`): elements not in Arch
  const notArch = runSearchTerms(loaded, parseSearchText("kind:element and not group:Arch"));
  assert.equal(notArch.total, 44, "123 total elements - 79 Arch elements = 44 column elements");
  const bangArch = runSearchTerms(loaded, parseSearchText("kind:element !group:Arch"));
  assert.equal(bangArch.total, 44);

  // 5. Transitive `uses:` (elements using the model's uniaxialMaterial, Fiber section, or beamIntegration)
  const matDecl = Object.values(loaded.decls).find((d) => d.kind === "uniaxialMaterial")!;
  const usesMat = runSearchTerms(loaded, parseSearchText(`kind:element and uses:${matDecl.type}`));
  assert.equal(usesMat.elementCount, 123, `every beam element transitively uses ${matDecl.type} through its Fiber section`);
  const intDecl = Object.values(loaded.decls).find((d) => d.kind === "beamIntegration")!;
  const usesInt = runSearchTerms(loaded, parseSearchText(`kind:element and uses:${intDecl.type}`));
  assert.equal(usesInt.elementCount, 123);

  // 6. ID ranges (`1..10`) and `@tag`
  const idRange = runSearchTerms(loaded, parseSearchText("kind:element and id:1..10"));
  assert.equal(idRange.total, 10);

  // 7. Parameter numeric comparisons (`E>1e10`, `E<1e5`) on definitions.h5
  const highE = runSearchTerms(defLoaded, parseSearchText("E>1e8"));
  assert.ok(highE.total >= 1, "matches material/elements with E > 1e8");
  const impossibleE = runSearchTerms(defLoaded, parseSearchText("E>1e30"));
  assert.equal(impossibleE.total, 0);

  // 8. Visibility facet (`visibility:hidden` vs `visibility:visible`)
  const withHidden = reduce(loaded, { type: "setHidden", decls: ["mesh/physical_group/Arch"], hidden: true });
  const hiddenOnly = runSearchTerms(withHidden, parseSearchText("kind:element and visibility:hidden"));
  assert.equal(hiddenOnly.total, 79);
  const visibleOnly = runSearchTerms(withHidden, parseSearchText("kind:element and visibility:visible"));
  assert.equal(visibleOnly.total, 44);
});

test("elementsOfDecl, selectedElementsOf, focusOf, and elementMaskOf work across groups, materials, and element batches", () => {
  // Selecting a physical group expands to its 79 elements for 3D highlight and camera framing
  const sGroup = reduce(loaded, { type: "selectDecls", decls: ["mesh/physical_group/Arch"] });
  assert.equal(selectedElementsOf(sGroup).length, 79);
  const focusGroup = focusOf(sGroup, shoeBlobs);
  assert.ok(focusGroup !== null && focusGroup.radius > 0, "focusOf computes bounding sphere for a selected physical group");

  // Selecting a uniaxialMaterial expands to all elements transitively using it
  const matPath = Object.keys(loaded.decls).find((p) => p.startsWith("opensees/uniaxialMaterial/"))!;
  assert.equal(elementsOfDecl(loaded, matPath).length, 123);

  // Isolating a physical group (Arch) when a superset physical group (Frame) exists
  const isolatedArchGroup = reduce(loaded, { type: "isolate", decls: ["mesh/physical_group/Arch"] });
  const hiddenByGroup = hiddenElementsOf(isolatedArchGroup);
  assert.equal(hiddenByGroup.size, 44, "isolating Arch hides only the 44 column elements, not Arch's 79 elements despite Frame being hidden");
  assert.equal(
    elementMaskOf(isolatedArchGroup, isolatedArchGroup.mesh!, shoeBlobs),
    null,
    "elementMaskOf is null when only physical_group declarations are hidden",
  );
  const maps = visibleMaps(
    isolatedArchGroup.mesh!.legend,
    isolatedArchGroup.visibility.hidden,
    shoeBlobs.i32(isolatedArchGroup.mesh!.lineGroup),
    shoeBlobs.i32(isolatedArchGroup.mesh!.triGroup),
    elementMaskOf(isolatedArchGroup, isolatedArchGroup.mesh!, shoeBlobs),
  );
  assert.equal(maps.lineMap.length, 79, "all 79 Arch line segments remain visible after isolating Arch");

  // Isolating a subset of elements (e.g. first 5 elements of Arch) hides all other elements in elementMaskOf
  const archElems = elementsOfDecl(loaded, "mesh/physical_group/Arch").slice(0, 5);
  const isolated = reduce(loaded, { type: "isolate", decls: [...archElems] });
  const hiddenSet = hiddenElementsOf(isolated);
  assert.equal(hiddenSet.size, 123 - 5, "all non-isolated elements are in hiddenElementsOf");
  const mask = elementMaskOf(isolated, isolated.mesh!, shoeBlobs);
  assert.ok(mask !== null, "elementMaskOf returns an active mask when individual elements are hidden");
  const visibleCount = mask.mask.reduce((acc, v) => acc + (v === 0 ? 1 : 0), 0);
  assert.equal(visibleCount, 5, "only the 5 isolated elements remain visible in elementMaskOf");
});

test("inspector selectors: inspectedGroupsOf and inspectedBatchOf summarize group and batch selections", () => {
  const sGroup = reduce(loaded, { type: "selectDecls", decls: ["mesh/physical_group/Arch"] });
  const groups = inspectedGroupsOf(sGroup);
  assert.equal(groups.length, 1);
  assert.equal(groups[0]!.name, "Arch");
  assert.equal(groups[0]!.count, 79);

  // Selecting 10 elements triggers inspectedBatchOf (> MAX_INSPECTED_CHAINS = 4)
  const tenElems = elementsOfDecl(loaded, "mesh/physical_group/Arch").slice(0, 10);
  const sBatch = reduce(loaded, { type: "selectDecls", decls: tenElems });
  const batch = inspectedBatchOf(sBatch);
  assert.ok(batch !== null);
  assert.equal(batch.count, 10);
  assert.equal(batch.elementCount, 10);
});

// ---- 3. Spotlight Selector & Drill-Down (`src/state/spotlight.ts`) ----------

test("spotlightViewOf: root commands, boolean queries, batch actions, drill-down modes, and Search window handoff", () => {
  // 1. Open Spotlight at root
  let s = reduce(loaded, { type: "openSpotlight" });
  assert.equal(s.spotlight.open, true);
  let view = spotlightViewOf(s);
  assert.equal(view.mode, "root");
  assert.ok(view.items.some((i) => i.id === "cmd:open-search-window"));
  assert.ok(view.items.some((i) => i.id === "cmd:set-opacity"));

  // 2. Query "set opacity" ranks the Set Surface Opacity drill-down command first
  s = reduce(s, { type: "setSpotlightQuery", query: "set opacity" });
  view = spotlightViewOf(s);
  assert.equal(view.items[0]!.id, "cmd:set-opacity");
  assert.deepEqual(view.items[0]!.events, [{ type: "setSpotlightMode", mode: "opacity" }]);

  // 3. Drill into "opacity" mode and type a custom percentage "35%"
  s = reduce(s, { type: "setSpotlightMode", mode: "opacity" });
  s = reduce(s, { type: "setSpotlightQuery", query: "35%" });
  view = spotlightViewOf(s);
  assert.equal(view.mode, "opacity");
  assert.equal(view.items[0]!.id, "val:opacity-custom");
  const afterOpacity = reduce(s, view.items[0]!.events[0]!);
  assert.ok(Math.abs(afterOpacity.visibility.opacity - 0.35) < 1e-6);

  // 4. Boolean query in Spotlight ("group:Arch and dispBeamColumn") surfaces batch select & batch actions
  s = reduce(loaded, { type: "openSpotlight", mode: "root", query: "group:Arch and dispBeamColumn" });
  view = spotlightViewOf(s);
  assert.equal(view.items[0]!.id, "batch:select-matched");
  assert.match(view.items[0]!.title, /Select 79 Matching Elements/);
  assert.deepEqual(view.items[0]!.shiftEvents, [
    { type: "addSpotlightClause", clause: { join: "and", negate: false, field: "group", op: ":", value: "Arch" } },
    { type: "addSpotlightClause", clause: { join: "and", negate: false, field: "any", op: ":", value: "dispBeamColumn" } },
    { type: "setSpotlightMode", mode: "selectionActions" },
  ]);

  // 5. Shift+Enter drills into `selectionActions` (Select & Frame, Add, Hide, Show, Isolate) and preserves query clauses
  for (const ev of view.items[0]!.shiftEvents!) s = reduce(s, ev);
  const actionView = spotlightViewOf(s);
  assert.deepEqual(
    actionView.items.map((i) => i.id),
    ["act:select", "act:select-add", "act:hide", "act:show", "act:isolate"],
  );
  // Typing "hide" or "turn off" in selectionActions filters to act:hide while keeping the 79 matched elements
  const hideView = spotlightViewOf(reduce(s, { type: "setSpotlightQuery", query: "hide" }));
  assert.equal(hideView.items[0]!.id, "act:hide");
  assert.match(hideView.items[0]!.title, /79 matched elements/);
  const turnOffView = spotlightViewOf(reduce(s, { type: "setSpotlightQuery", query: "turn off" }));
  assert.equal(turnOffView.items[0]!.id, "act:hide");
  const isolateEvent = actionView.items.find((i) => i.id === "act:isolate")!.events[0]!;
  const afterIsolate = reduce(s, isolateEvent);
  assert.equal(hiddenElementsOf(afterIsolate).size, 44, "isolating the 79 Arch beams hides the 44 column elements");

  // 6. Filter chips in Spotlight (`addSpotlightClause`, `removeSpotlightClause`) and handoff to Search window
  s = reduce(loaded, { type: "openSpotlight" });
  s = reduce(s, { type: "addSpotlightClause", clause: { join: "and", negate: false, field: "group", op: ":", value: "Arch" } });
  s = reduce(s, { type: "setSpotlightQuery", query: "dispBeamColumn" });
  view = spotlightViewOf(s);
  assert.equal(view.clauses.length, 1);
  assert.equal(clauseLabel(view.clauses[0]!), "group:Arch");
  const openSearchItem = view.items.find((i) => i.id === "batch:open-in-search")!;
  for (const ev of openSearchItem.events) s = reduce(s, ev);
  assert.ok(s.windows.open.includes("search"), "Search window is opened");
  assert.equal(s.search.text, "dispBeamColumn", "Spotlight query transferred to Search window");
  assert.equal(s.search.clauses.length, 1, "Spotlight filter chip transferred to Search window");
  assert.equal(searchResultsOf(s).elementCount, 79);
});

// ---- 4. DOM Integration (`mountSpotlight`, `mountWindows`, `mountInspector`) -

class FakeEl {
  children: FakeEl[] = [];
  parent: FakeEl | null = null;
  className = "";
  id = "";
  title = "";
  hidden = false;
  disabled = false;
  type = "";
  value = "";
  placeholder = "";
  autocomplete = "";
  spellcheck = false;
  checked = false;
  selectionStart: number | null = null;
  selectionEnd: number | null = null;
  dataset: Record<string, string> = {};
  style: Record<string, string> = { cssText: "" };
  attrs: Record<string, string> = {};
  scrollTop = 0;
  scrollLeft = 0;
  private text = "";
  private listeners = new Map<string, ((e?: unknown) => void)[]>();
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
  classList = {
    toggle: (c: string, on: boolean) => {
      const set = new Set(this.className.split(" ").filter(Boolean));
      if (on) set.add(c);
      else set.delete(c);
      this.className = [...set].join(" ");
    },
  };
  setAttribute(k: string, v: string): void {
    this.attrs[k] = v;
  }
  append(...xs: (FakeEl | string)[]): void {
    for (const x of xs) {
      let n: FakeEl;
      if (typeof x === "string") {
        n = new FakeEl("#text");
        n.text = x;
      } else n = x;
      n.parent = this;
      this.children.push(n);
    }
  }
  replaceChildren(...xs: FakeEl[]): void {
    this.children = [];
    this.scrollTop = 0;
    this.append(...xs);
  }
  remove(): void {
    if (this.parent) this.parent.children = this.parent.children.filter((c) => c !== this);
  }
  addEventListener(type: string, fn: (e?: unknown) => void): void {
    const list = this.listeners.get(type) ?? [];
    list.push(fn);
    this.listeners.set(type, list);
  }
  removeEventListener(type: string, fn: (e?: unknown) => void): void {
    const list = this.listeners.get(type) ?? [];
    this.listeners.set(
      type,
      list.filter((f) => f !== fn),
    );
  }
  dispatch(type: string, ev: unknown = {}): void {
    for (const f of [...(this.listeners.get(type) ?? [])]) f(ev);
  }
  click(ev: unknown = {}): void {
    this.dispatch("click", ev);
  }
  focus(): void {
    fakeDoc.activeElement = this;
  }
  select(): void {}
  setSelectionRange(a: number, b: number): void {
    this.selectionStart = a;
    this.selectionEnd = b;
  }
  scrollIntoView(): void {}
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
  closest(sel: string): FakeEl | null {
    if (sel === "[data-window]") {
      for (let e: FakeEl | null = this; e; e = e.parent) if (e.dataset["window"] !== undefined) return e;
      return null;
    }
    if (sel === "[data-focus-key]") {
      for (let e: FakeEl | null = this; e; e = e.parent) if (e.dataset["focusKey"] !== undefined) return e;
      return null;
    }
    return null;
  }
  querySelectorAll(sel: string): FakeEl[] {
    if (sel === "[data-window] .stage-timeline") return this.all((e) => e.has("stage-timeline") && e.parent?.closest("[data-window]") !== null);
    return [];
  }
  querySelector(sel: string): FakeEl | null {
    if (sel === ".stage-timeline") return this.all((e) => e.has("stage-timeline"))[0] ?? null;
    const m = /^\[data-focus-key="(.+)"\]$/.exec(sel);
    if (m) return this.all((e) => e.dataset["focusKey"] === m[1]!)[0] ?? null;
    return null;
  }
}

const fakeBody = new FakeEl("BODY");
const fakeInspector = new FakeEl("ASIDE");
fakeInspector.id = "inspector";
fakeBody.append(fakeInspector);
const fakeDoc = {
  body: fakeBody,
  activeElement: null as FakeEl | null,
  createElement: (t: string) => new FakeEl(t.toUpperCase()),
  getElementById: (id: string) => (fakeBody.id === id ? fakeBody : fakeBody.all((e) => e.id === id)[0] ?? null),
};
const fakeWin = new FakeEl("WINDOW");

// VR5-k (#3277): the Search window's own view (panels/windows/search.ts), not a test-only copy of its rows.
test("the Search window lists the matches of its query and counts their elements", async () => {
  const prevDoc = (globalThis as { document?: unknown }).document;
  (globalThis as { document?: unknown }).document = fakeDoc;
  try {
    const { view } = await import("../src/panels/windows/search.ts");
    const s = reduce(loaded, { type: "setSearchText", text: "group:Arch" });
    const root = view(s, () => {}) as unknown as FakeEl;
    assert.ok(root.all((e) => e.has("window-row")).length > 0);
    const count = root.all((e) => e.has("search-count"));
    assert.equal(count.length, 1);
    assert.match(count[0]!.textContent, / · 79 elements$/);
  } finally {
    (globalThis as { document?: unknown }).document = prevDoc;
  }
});

test("DOM: mountSpotlight handles Ctrl+K, query input, Tab filter chips, Shift+Enter actions, and Enter execution", async () => {
  const prevDoc = (globalThis as { document?: unknown }).document;
  const prevWin = (globalThis as { window?: unknown }).window;
  (globalThis as { document?: unknown }).document = fakeDoc;
  (globalThis as { window?: unknown }).window = fakeWin;
  try {
    const { mountSpotlight } = await import("../src/panels/spotlight.ts");
    const { mountWindows } = await import("../src/panels/windows/frame.ts");
    const { mountInspector } = await import("../src/panels/inspector.ts");

    const store = new Store();
    store.dispatch({ type: "fileLoaded", artifact: "model", load: shoeLoad });

    const unSpot = mountSpotlight(store);
    const unWin = mountWindows(store);
    const unInsp = mountInspector(store);
    try {
      const spotRoot = fakeDoc.getElementById("spotlight")!;
      assert.equal(spotRoot.hidden, true, "Spotlight starts hidden");

      // 1. Press Ctrl+K on window to open Spotlight
      let prevented = false;
      fakeWin.dispatch("keydown", {
        key: "k",
        ctrlKey: true,
        metaKey: false,
        altKey: false,
        shiftKey: false,
        preventDefault: () => {
          prevented = true;
        },
      });
      assert.equal(prevented, true);
      assert.equal(store.get().spotlight.open, true);
      assert.equal(spotRoot.hidden, false);

      // 2. Type "group:Arch and dispBeamColumn" into the Spotlight input
      const input = spotRoot.all((e) => e.has("spotlight-input"))[0]!;
      input.value = "group:Arch and dispBeamColumn";
      input.dispatch("input");
      assert.equal(store.get().spotlight.query, "group:Arch and dispBeamColumn");
      const rows = spotRoot.all((e) => e.has("spotlight-row"));
      assert.ok(rows.length >= 2);
      assert.equal(rows[0]!.dataset["itemId"], "batch:select-matched");

      // 3. Press Enter on the first item (`batch:select-matched`) -> selects 79 elements and closes Spotlight
      fakeWin.dispatch("keydown", {
        key: "Enter",
        ctrlKey: false,
        metaKey: false,
        altKey: false,
        shiftKey: false,
        preventDefault: () => {},
      });
      assert.equal(store.get().spotlight.open, false);
      assert.equal(store.get().selection.decls.length, 79, "all 79 Arch beam elements are selected");
      assert.equal(fakeInspector.hidden, false, "Inspector shows the batch selection card");
      assert.match(fakeInspector.textContent, /Batch selection/);
      assert.match(fakeInspector.textContent, /79 selected/);

      // 4. Open Search window via mountWindows and verify query & batch buttons
      store.dispatch({ type: "openWindow", window: "search" });
      store.dispatch({ type: "setSearchText", text: "group:LeftColumn" });
      const winHost = fakeDoc.getElementById("windows")!;
      assert.match(winHost.textContent, /22 elements/, "Search window shows 22 elements for LeftColumn");
    } finally {
      unInsp();
      unWin();
      unSpot();
    }
  } finally {
    (globalThis as { document?: unknown }).document = prevDoc;
    (globalThis as { window?: unknown }).window = prevWin;
  }
});

test("spotlightViewOf exposes contour, unit, deform, and step drill-downs when paired results are on the phase axis", () => {
  const lineage = { modelHash: "a1b2c3d4e5f60000", femHash: "f6e5d4c3b2a10000", resultsHash: "1122334455667788" };
  let s = reduce(initialState, { type: "fileLoaded", artifact: "model", load: { ...shoeLoad, lineage } });
  s = reduce(s, { type: "fileOpened", artifact: "results", path: "shoe.results.h5" });
  s = reduce(s, {
    type: "resultsLoaded",
    info: {
      path: "shoe.results.h5",
      version: "1.1.0",
      sourceType: "domain_capture",
      lineage,
      partial: null,
      stages: [
        {
          id: "stage_000",
          name: "gravity",
          programName: "gravity",
          kind: "static",
          time: [0, 0.5, 1.0],
          nodal: ["displacement_x", "displacement_y", "displacement_z"],
          refusedNodal: [],
          gauss: [],
          unread: [],
        },
      ],
      unavailableZones: [],
      openseesVersion: null,
      programDecl: null,
    },
    sizeBytes: 1024,
    readMs: 2,
    warnings: [],
  });
  s = reduce(s, { type: "setPhase", at: { kind: "results", stage: 0, step: 0 } });
  s = reduce(s, { type: "openSpotlight" });

  // Root view with paired results includes contourUnits ("Set Display Units…"), contourField, step, and deformScale commands
  const rootView = spotlightViewOf(reduce(s, { type: "setSpotlightQuery", query: "contour units" }));
  const cmdUnits = rootView.items.find((i) => i.id === "cmd:contour-units");
  assert.ok(cmdUnits);
  assert.equal(cmdUnits.title, "Set Display Units… (as stored)");

  // Drill into contourUnits (undeclared file: declaredUnits === null) -> includes both target and source unit options
  const unitsState = reduce(s, { type: "setSpotlightMode", mode: "contourUnits" });
  const unitsView = spotlightViewOf(unitsState);
  const tfItem = unitsView.items.find((i) => i.id === "val:unit-target-tf_m_s");
  assert.ok(tfItem, "contourUnits drill-down lists tf_m_s display unit option");
  assert.ok(
    unitsView.items.some((i) => i.id.startsWith("val:unit-source-")),
    "contourUnits drill-down lists Native File Units when declaredUnits === null",
  );
  for (const ev of tfItem.action.events) s = reduce(s, ev);
  assert.equal(s.contour.targetUnits, "tf_m_s");

  // When declaredUnits !== null, Native File Units (val:unit-source-*) are omitted from contourUnits drill-down
  const sDeclared: typeof s = {
    ...s,
    contour: { ...s.contour, declaredUnits: "kN_m_s", sourceUnits: "kN_m_s" },
    spotlight: { ...s.spotlight, open: true, mode: "contourUnits", query: "" },
  };
  const declaredView = spotlightViewOf(sDeclared);
  assert.equal(
    declaredView.items.some((i) => i.id.startsWith("val:unit-source-")),
    false,
    "Native File Units items are omitted when declaredUnits !== null",
  );
});

test("English natural-language search, 'search' command ranking, 'set' options, and Tab / Shift+Enter workflows", async () => {
  // 1. Conversational English query: "select beams and elements that are controlled by displacement"
  const nlTerms = parseSearchText("select beams and elements that are controlled by displacement");
  assert.deepEqual(
    nlTerms.map((t) => ({ join: t.join, negate: t.negate, value: t.value })),
    [
      { join: "and", negate: false, value: "beams" },
      { join: "and", negate: false, value: "elements" },
      { join: "and", negate: false, value: "displacement" },
    ],
  );
  const nlRes = runSearchTerms(loaded, nlTerms);
  assert.equal(nlRes.total, 123, "matches all 123 dispBeamColumn beam elements in shoebuckle.h5");
  assert.equal(nlRes.elementCount, 123);

  // 2. English synonyms & field aliases ("select columns", "elements that are not in Arch", "section:Fiber")
  const colRes = runSearchTerms(loaded, parseSearchText("select columns"));
  assert.equal(colRes.elementCount, 44, "22 LeftColumn + 22 RightColumn = 44 column elements");
  const notArchEn = runSearchTerms(loaded, parseSearchText("elements that are not in Arch"));
  assert.equal(notArchEn.total, 44, "123 - 79 = 44 elements not in Arch");
  const secAlias = runSearchTerms(loaded, parseSearchText("section:Fiber"));
  assert.equal(secAlias.elementCount, 123);

  // 3. Typing "search" or "search Arch" ranks cmd:open-search-window at #1
  let s = reduce(loaded, { type: "openSpotlight", query: "search" });
  let view = spotlightViewOf(s);
  assert.equal(view.items[0]!.id, "cmd:open-search-window");

  s = reduce(loaded, { type: "openSpotlight", query: "search Arch" });
  view = spotlightViewOf(s);
  assert.equal(view.items[0]!.id, "cmd:open-search-window");
  for (const ev of view.items[0]!.events) s = reduce(s, ev);
  assert.ok(s.windows.open.includes("search"));
  assert.equal(s.search.text, "Arch");

  // 4. Typing "set" shows viewer property commands (opacity, colourBy, edges, planes, etc.)
  s = reduce(loaded, { type: "openSpotlight", query: "set" });
  view = spotlightViewOf(s);
  const cmdIds = view.items.map((i) => i.id);
  assert.ok(cmdIds.includes("cmd:set-opacity"));
  assert.ok(cmdIds.includes("cmd:set-colour-by"));
  assert.ok(cmdIds.includes("cmd:toggle-edges"));
  assert.ok(cmdIds.includes("cmd:planes"));

  // 5. DOM workflow: Tab at activeIndex=0 to pin chips with 'or', then Shift+Enter -> "hide" -> Enter to hide
  const prevDoc = (globalThis as { document?: unknown }).document;
  const prevWin = (globalThis as { window?: unknown }).window;
  (globalThis as { document?: unknown }).document = fakeDoc;
  (globalThis as { window?: unknown }).window = fakeWin;
  try {
    const { mountSpotlight } = await import("../src/panels/spotlight.ts");
    const store = new Store();
    store.dispatch({ type: "fileLoaded", artifact: "model", load: shoeLoad });
    const unSpot = mountSpotlight(store);
    try {
      const spotRoot = fakeDoc.getElementById("spotlight")!;
      store.dispatch({ type: "openSpotlight" });
      const input = spotRoot.all((e) => e.has("spotlight-input"))[0]!;

      // Type "LeftColumn" and press Tab right away at activeIndex = 0 (batch:select-matched)
      input.value = "LeftColumn";
      input.dispatch("input");
      fakeWin.dispatch("keydown", { key: "Tab", preventDefault: () => {} });
      assert.equal(store.get().spotlight.clauses.length, 1);
      assert.equal(store.get().spotlight.query, "");

      // Type "or RightColumn" and press Tab at activeIndex = 0 -> pins with join: "or"
      input.value = "or RightColumn";
      input.dispatch("input");
      fakeWin.dispatch("keydown", { key: "Tab", preventDefault: () => {} });
      assert.equal(store.get().spotlight.clauses.length, 2);
      assert.equal(store.get().spotlight.clauses[1]!.join, "or");
      assert.equal(store.get().spotlight.clauses[1]!.value, "RightColumn");

      // Press Shift+Enter to enter selectionActions on the 44 matched column elements
      fakeWin.dispatch("keydown", {
        key: "Enter",
        shiftKey: true,
        ctrlKey: false,
        metaKey: false,
        altKey: false,
        preventDefault: () => {},
      });
      assert.equal(store.get().spotlight.mode, "selectionActions");

      // Type "hide" and press Enter -> hides the 44 column elements and closes Spotlight
      input.value = "hide";
      input.dispatch("input");
      fakeWin.dispatch("keydown", {
        key: "Enter",
        shiftKey: false,
        ctrlKey: false,
        metaKey: false,
        altKey: false,
        preventDefault: () => {},
      });
      assert.equal(store.get().spotlight.open, false);
      assert.equal(store.get().spotlight.clauses.length, 0, "closeSpotlight resets clauses to []");
      assert.equal(hiddenElementsOf(store.get()).size, 44, "the 44 column elements are hidden");
    } finally {
      unSpot();
    }
  } finally {
    (globalThis as { document?: unknown }).document = prevDoc;
    (globalThis as { window?: unknown }).window = prevWin;
  }
});

test("edge cases: quoted field values, param operator preservation, pinned-clause 'search' handoff, and no scattered-subsequence command noise", () => {
  // 1. Quoted field values (`group:"LeftColumn"`, `name="Arch"`) unquote RHS cleanly
  const quotedGroup = runSearchTerms(loaded, parseSearchText('group:"LeftColumn"'));
  assert.equal(quotedGroup.elementCount, 22, 'group:"LeftColumn" unquotes RHS and matches 22 elements');
  const quotedEq = runSearchTerms(loaded, parseSearchText('group="RightColumn"'));
  assert.equal(quotedEq.elementCount, 22, 'group="RightColumn" unquotes RHS and matches 22 elements');

  // 2. Parameter operator inside value (`{ field: "param", op: ":", value: "E > 1e8" }` and negative comparison `E > -1e5`)
  const paramInlineOp = runSearchTerms(defLoaded, [{ join: "and", negate: false, field: "param", op: ":", value: "E > 1e8" }]);
  assert.ok(paramInlineOp.total >= 1, "param clause with inline '>' operator evaluates '>' instead of ':' equality");
  const paramImpossibleInline = runSearchTerms(defLoaded, [{ join: "and", negate: false, field: "param", op: ":", value: "E > 1e30" }]);
  assert.equal(paramImpossibleInline.total, 0);
  const paramNegative = runSearchTerms(defLoaded, parseSearchText("E>-1e5"));
  assert.ok(paramNegative.total >= 1, "negative numeric threshold in param comparison is parsed and evaluated");

  // 3. Batch title formats param clauses via clauseLabel (`E > 1e8`, never `param:1e8`)
  const sParam = reduce(defLoaded, { type: "openSpotlight", query: "E>1e8" });
  const vParam = spotlightViewOf(sParam);
  const batchSelect = vParam.items.find((i) => i.id === "batch:select-matched");
  assert.ok(batchSelect, "batch:select-matched is present for E>1e8");
  assert.match(batchSelect.title, /E > 1e8/, "batch title includes parameter key and operator");

  // 4. Typing "search" after pinning filter chips still ranks cmd:open-search-window at #1 and transfers chips
  let sPinned = reduce(loaded, { type: "openSpotlight" });
  sPinned = reduce(sPinned, {
    type: "addSpotlightClause",
    clause: { join: "and", negate: false, field: "group", op: ":", value: "LeftColumn" },
  });
  sPinned = reduce(sPinned, { type: "setSpotlightQuery", query: "search" });
  const vPinned = spotlightViewOf(sPinned);
  assert.equal(vPinned.items[0]!.id, "cmd:open-search-window", "typing 'search' with pinned clauses still ranks Open Search Window at #1");
  for (const ev of vPinned.items[0]!.events) sPinned = reduce(sPinned, ev);
  assert.ok(sPinned.windows.open.includes("search"));
  assert.equal(sPinned.search.clauses.length, 1);
  assert.equal(sPinned.search.clauses[0]!.value, "LeftColumn");

  // 5. Declaration queries like "LeftColumn" do not match unrelated commands via scattered character subsequences
  const vLeftCol = spotlightViewOf(reduce(loaded, { type: "openSpotlight", query: "LeftColumn" }));
  assert.deepEqual(
    vLeftCol.items.filter((i) => i.category === "command").map((i) => i.id),
    [],
    "no unrelated commands match 'LeftColumn'",
  );

  // 6. Natural union of disjoint groups when combined with 'and' ("select LeftColumn and RightColumn")
  const bothCols = runSearchTerms(loaded, parseSearchText("select LeftColumn and RightColumn"));
  assert.equal(bothCols.elementCount, 44, "'select LeftColumn and RightColumn' unions disjoint group selectors (22 + 22 = 44)");

  // 7. Sub-token matching across underscores ("Left_Column" matches "LeftColumn")
  const subTok = runSearchTerms(loaded, parseSearchText("Left_Column"));
  assert.equal(subTok.elementCount, 22, "'Left_Column' sub-token matches LeftColumn");

  // 8. Bare "select" lists physical groups with tabClause, and "?" / "help" opens the Help guide
  const vBareSelect = spotlightViewOf(reduce(loaded, { type: "openSpotlight", query: "select" }));
  assert.ok(vBareSelect.items.length > 0 && vBareSelect.items[0]!.tabClause !== undefined, "bare 'select' lists pinnable physical groups first");
  const vHelp = spotlightViewOf(reduce(loaded, { type: "openSpotlight", query: "?" }));
  assert.equal(vHelp.items[0]!.id, "cmd:help", "'?' ranks Help & Examples at #1");
  const sHelpMode = reduce(loaded, { type: "openSpotlight", mode: "help" });
  assert.ok(spotlightViewOf(sHelpMode).items.length >= 5, "help mode lists step-by-step interactive examples");
});

test("Show Nodes: Enter and Alt+Enter both toggle the markers, as every display toggle does", () => {
  const item = spotlightViewOf(reduce(loaded, { type: "openSpotlight", query: "nodes" })).items.find((i) => i.id === "cmd:toggle-nodes");
  assert.ok(item, "the nodes command is offered on a loaded model");
  for (const events of [item.events, item.altEvents ?? []]) {
    const next = events.reduce((st, e) => reduce(st, e), loaded);
    assert.equal(next.nodes.on, true, "both turn the markers on from off");
  }
});

test("VA6d (#2766): the contour-field palette lists a derived scalar from the picker's catalog, and picking it sets the same contour", async () => {
  const fx = (name: string) => fileURLToPath(new URL(`../fixtures/${name}`, import.meta.url));
  const h = await opened(fx("elem_mixed.h5"), fx("elem_mixed.results.h5"));
  try {
    let s = reduce(h.store.get(), { type: "setPhase", at: { kind: "results", stage: 0, step: 1 } });
    s = reduce(s, { type: "openSpotlight" });
    s = reduce(s, { type: "setSpotlightMode", mode: "contourField" });
    const items = spotlightViewOf(s).items.filter((i) => i.id.startsWith("val:cfield-elem-stress-"));
    assert.deepEqual(
      items.map((i) => i.id),
      ["stress_xx", "stress_xy", "stress_yy", "von_mises_stress"].map((k) => `val:cfield-elem-stress-${k}`),
    );
    const vm = items.at(-1)!;
    assert.equal(vm.title, "stress · von_mises_stress");
    assert.equal(vm.detail, "Element Gauss contour, derived from stress_xx, stress_yy, stress_xy");
    const next = vm.action.events.reduce((st, e) => reduce(st, e), s);
    assert.deepEqual([next.contour.source, next.contour.field, next.contour.component], ["element", "stress", "von_mises_stress"]);
  } finally {
    h.effects.dispose();
    h.host.close();
  }
});

test("the colormap entry names a custom map by its name, never by its id", async () => {
  const h = await opened();
  try {
    const entryOf = (s: State) => spotlightViewOf(reduce(s, { type: "openSpotlight", mode: "root", query: "contour colormap" })).items.find((i) => i.id === "cmd:contour-cmap");
    const s = h.store.get();
    assert.equal(entryOf(s)?.title, "Set Contour Colormap… (currently jet)");
    const custom = reduce(s, { type: "setContourCmap", cmap: customCmapId("greys", [[0, 0, 0, 0], [1, 1, 1, 1]]) });
    assert.equal(entryOf(custom)?.title, "Set Contour Colormap… (currently greys)");
  } finally {
    h.effects.dispose();
    h.host.close();
  }
});

test("VF2-d (#2956): the palette offers the one range rule the legend offers, for every contour kind and range mode, fixed with or without a stored range", () => {
  // The oracle is the one rule (state/contour.ts rangeOptionsOf, re-exported through selectors.ts), which
  // panels/legend.ts now reads too, at the kind of each view the scale draws. The fixture holds no results,
  // user file or compare set, so contourView (selectors.ts) draws none of these; each State is pinned to its
  // view by the branch contourView takes, read from what it refuses with, and the view to its range kind.
  const base: State = reduce(loaded, { type: "setColourBy", by: "contour" });
  const footfall = { name: "footfall", component: "footfall_ratio" };
  const combination = { ...base.phase, at: { kind: "combination" as const, name: "ULS" } };
  const KIND = { ready: "steps", element: "steps", user: "user", combination: "combination", difference: "difference" } as const;
  const kinds: readonly [string, keyof typeof KIND, State, RegExp][] = [
    ["a nodal Results field", "ready", { ...base, contour: { ...base.contour, source: "nodal" } }, /^unavailable: no results file pairs/],
    ["an element Results field", "element", { ...base, contour: { ...base.contour, source: "element" } }, /^unavailable: no results file pairs/],
    ["a user result", "user", { ...base, contour: { ...base.contour, source: "user", field: "footfall", component: "footfall_ratio" } }, /^refused user: /],
    ["a compare user result", "user", { ...base, variants: { ...base.variants, shown: footfall } }, /^refused user: .*compare variant/],
    ["a User Combination", "combination", { ...base, phase: combination }, /^unavailable: the user file is not read/],
    // The branch order: a compare user result is shown over a combination phase, and the difference over both.
    ["a compare user result over a combination", "user", { ...base, phase: combination, variants: { ...base.variants, shown: footfall } }, /^refused user: .*compare variant/],
    ["the difference", "difference", { ...base, variants: { ...base.variants, difference: true } }, /^refused difference: /],
    ["the difference over a compare user result and a combination", "difference", { ...base, phase: combination, variants: { ...base.variants, shown: footfall, difference: true } }, /^refused difference: /],
  ];
  for (const [what, view, k, branch] of kinds) {
    for (const range of ["history", "step", "fixed"] as const) {
      for (const stored of [{ min: -1, max: 2 }, null]) {
        const at = `${what} at ${range}, ${stored ? "a stored fixed range" : "no stored fixed range"}`;
        const s: State = { ...k, contour: { ...k.contour, range, fixed: stored }, spotlight: { ...k.spotlight, open: true, mode: "contourRange", query: "" } };
        const v = contourView(s);
        const reached = v.state === "refused" ? `refused ${v.code}: ${v.reason}` : v.state === "unavailable" ? `unavailable: ${v.reason}` : v.state;
        assert.match(reached, branch, `${what}: contourView takes another branch`);
        // The rule's kind is the view's: the legend reads rangeKindOf(s) for the view it draws.
        assert.equal(rangeKindOf(s), KIND[view], `${at}: range kind`);
        const items = spotlightViewOf(s).items;
        const rule = rangeOptionsOf(KIND[view], range);
        // "fixed" is listed whether or not a range is stored, as the legend's scale lists it.
        assert.deepEqual(
          items.map((i) => [i.title, i.active === true]),
          rule.map((b) => [`Range: ${b.label}`, b.on]),
          at,
        );
        for (const [i, b] of rule.entries()) {
          // The rule's tooltip, where it has one: it names what the one range is ("this user result's own range").
          if (b.title !== null) assert.equal(items[i]!.detail, b.title, `${at}: ${b.label} tooltip`);
          // Picking a range does what the legend's button does: the own range leaves a fixed range, and otherwise dispatches nothing;
          // "fixed" starts from the stored range, and with none and no range shown (nothing is drawn here) changes nothing.
          const events = items[i]!.action.events;
          const next = events.reduce(reduce, s);
          if (b.range === "fixed") {
            if (stored) assert.deepEqual([next.contour.range, next.contour.fixed], ["fixed", stored], `${at}: picking fixed`);
            else {
              assert.ok(!events.some((e) => e.type === "setContourRange"), `${at}: picking fixed with nothing to start from sets no range`);
              // #2957 review item 3: the hint says the pick changes nothing and names the way to a fixed range: a typed
              // `min max` in this list, which stores one, so the legend's min and max boxes then appear (legend.ts).
              assert.equal(items[i]!.detail, FIXED_NOTHING_TO_START, `${at}: fixed hint`);
              const typed = spotlightViewOf({ ...s, spotlight: { ...s.spotlight, query: "-1 2" } }).items.find((x) => x.id === "val:range-fixed-custom");
              assert.ok(typed, `${at}: a typed min max is offered`);
              assert.deepEqual(typed.action.events.reduce(reduce, s).contour.fixed, { min: -1, max: 2 }, `${at}: the typed range is stored`);
            }
          } else if (b.own && range !== "fixed") assert.ok(!events.some((e) => e.type === "setContourRange"), `${at}: picking ${b.label} sets no range`);
          else assert.equal(next.contour.range, b.range, `${at}: picking ${b.label}`);
        }
        // The root entry names the mode as the list does.
        const entry = spotlightViewOf({ ...s, spotlight: { ...s.spotlight, mode: "root", query: "contour range" } }).items.find((i) => i.id === "cmd:contour-range");
        if (entry) assert.equal(entry.title, `Set Contour Range… (currently ${rule.find((b) => b.on)!.label})`, `${at}: entry`);
      }
    }
  }
  // state/spotlight.ts cannot read the range shown (selectors.ts imports it), so its range list refuses without the hand-in.
  const s: State = { ...base, spotlight: { ...base.spotlight, open: true, mode: "contourRange", query: "" } };
  assert.throws(() => spotlightViewWith(s), /needs the range a fixed range starts from/);
});

test("VF2 (#2949): a user result drawn with no results file (VU16) offers the contour range entry, as the legend does", async (t) => {
  const entryOf = (s: State) => spotlightViewOf(reduce(s, { type: "openSpotlight", mode: "root", query: "contour range" })).items.find((i) => i.id === "cmd:contour-range");
  // The plate (test/fixtures/vu16) has no results file; its .user.h5 is read and its footfall ratio drawn, as the legend's test draws it.
  const vu16 = (name: string) => fileURLToPath(new URL(`./fixtures/vu16/${name}`, import.meta.url));
  const plate = vu16("plate.h5");
  const plateUser = vu16("plate.user.h5");
  const h = harness();
  t.after(() => h.host.close());
  assert.ok(await h.effects.open(plate), `plate did not load: ${h.store.get().artifacts.model?.error}`);
  const list = (d: string) => readdirSync(d);
  h.store.dispatch({ type: "userOpened", path: plateUser });
  h.store.dispatch(userEventOf(plateUser, readUserSet(H5, plateUser, plate, null, list)));
  const feed = new UserResultFeed(h.store, async (req) => readUserResultColumn(H5, req.path, plate, null, list, req.name, req.component));
  h.store.dispatch({ type: "setColourBy", by: "contour" });
  h.store.dispatch({ type: "setContourField", field: "footfall", component: "footfall_ratio", source: "user" });
  await feed.check();
  const drawn = h.store.get();
  assert.equal(contourView(drawn).state, "user", "the user result draws");
  assert.ok(!drawn.phase.axis.some((k) => k.kind === "results"), "with no results step");
  for (const range of ["history", "step", "fixed"] as const) {
    const entry = entryOf({ ...drawn, contour: { ...drawn.contour, range, fixed: { min: -1, max: 2 } } });
    assert.ok(entry, `a drawn user result at ${range}: the entry is offered`);
    assert.equal(entry.title, `Set Contour Range… (currently ${rangeOptionsOf("user", range).find((b) => b.on)!.label})`);
    assert.equal(entry.action.nextMode, "contourRange");
  }
  assert.equal(entryOf({ ...drawn, visibility: { ...drawn.visibility, colourBy: loaded.visibility.colourBy } }), undefined, "contours off: no entry");

  // VF2-d (#2956): with no stored fixed range the list still offers "fixed", and picking it starts from the range shown:
  // the user result's own min and max (the column's, test/state/userResult.test.ts against W3's golden), as the legend's button does.
  const v = contourView(drawn);
  assert.ok(v.state === "user" && v.clim.min !== null && v.clim.max !== null && v.clim.min < v.clim.max, "a finite range is shown");
  assert.equal(drawn.contour.fixed, null, "precondition: no fixed range is stored");
  const list2 = spotlightViewOf(reduce(drawn, { type: "openSpotlight", mode: "contourRange", query: "" }));
  const fixed = list2.items.find((i) => i.title === "Range: fixed");
  assert.ok(fixed, "fixed is offered with no stored range");
  assert.equal(fixed.detail, `Fixed range, starting from the range shown [${v.clim.min}, ${v.clim.max}]`);
  const after = fixed.action.events.reduce(reduce, drawn);
  assert.deepEqual([after.contour.range, after.contour.fixed], ["fixed", { min: v.clim.min, max: v.clim.max }]);

  // shoebuckle.h5 alone has no .user.h5: the user branch refuses, the legend draws no range buttons, and the palette offers no entry.
  const contours = reduce(loaded, { type: "setColourBy", by: "contour" });
  const refused: State = { ...contours, contour: { ...contours.contour, source: "user", field: "footfall", component: "footfall_ratio" } };
  assert.equal(contourView(refused).state, "refused");
  assert.equal(entryOf(refused), undefined, "a refused user result: no entry");
  assert.equal(entryOf({ ...contours, contour: { ...contours.contour, source: "nodal" } }), undefined, "a Results field with no results step: no entry");
});
