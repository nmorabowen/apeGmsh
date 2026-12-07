// VR5-t (#3301; plan row A7): direct tests for tools/window.ts, the tool window's page. It has
// load-time effects (it reads `window.toolHost` and `#tool`, adds a `message` listener and calls
// `bridge.ready()`), and nothing imported it: test/tools/* cover host, tiles and links.
//
// Each scenario installs a fake `window`, `document` and `requestAnimationFrame`, then imports
// the page with its own `?case=` query, so the module runs its load-time code afresh. The tools
// are the real registry's (`step`: a few elements, no canvas, so the fake DOM carries it). The
// oracle is what the page leaves in the fake DOM and what it asks of the bridge and the port.
//
// Planted mutations that turn each test red (each reverted before the push):
//   ready() once at load ......... delete the trailing `bridge.ready()`
//   unknown tool / no port ....... drop the `!TOOLS[meta.tool]` branch; or drop `!port` from the guard
//   known tool: title, one tile .. change the title template; call `addTile(firstTool)` twice
//   { addTile } .................. delete the `typeof data?.addTile === "string"` branch
//   context + theme .............. make `next.theme !== theme` always true; or push to the first tile only
//   late tile gets the context .. delete `if (ctx) scheduler.push(ctx);` in addTile (src/tools/window.ts:75)
//   more than LIVE_TILES ......... `set.paused()` -> `[]` in the tabs, or `LIVE_TILES` 8 -> 9 in tiles.ts

import assert from "node:assert/strict";
import { test } from "node:test";
import { LIVE_TILES } from "../../src/tools/tiles.ts";
import type { ToolContext } from "../../src/tools/contract.ts";
import { cssVariables } from "../../src/theme/tokens.ts";

// ---- a fake DOM: what window.ts, the tile host and the step tool touch ----

class FakeEl {
  children: FakeEl[] = [];
  parent: FakeEl | null = null;
  className = "";
  title = "";
  hidden = false;
  disabled = false;
  value = "";
  clientWidth = 800;
  clientHeight = 600;
  style: Record<string, string> = {};
  private text = "";
  private listeners = new Map<string, ((e: unknown) => void)[]>();
  readonly tagName: string;
  readonly ownerDocument: unknown;
  constructor(tagName: string, doc: unknown) {
    this.tagName = tagName;
    this.ownerDocument = doc;
  }
  get textContent(): string {
    return this.text + this.children.map((c) => c.textContent).join("");
  }
  set textContent(t: string) {
    this.text = t;
    this.children.forEach((c) => (c.parent = null));
    this.children = [];
  }
  get options(): FakeEl[] {
    return this.children;
  }
  selectedIndex = 0;
  append(...xs: (FakeEl | string)[]): void {
    for (const x of xs) {
      if (typeof x === "string") continue;
      x.parent = this;
      this.children.push(x);
    }
  }
  replaceChildren(...xs: FakeEl[]): void {
    this.children.forEach((c) => (c.parent = null));
    this.children = [];
    this.append(...xs);
  }
  remove(): void {
    if (this.parent) this.parent.children = this.parent.children.filter((c) => c !== this);
    this.parent = null;
  }
  addEventListener(type: string, fn: (e: unknown) => void): void {
    this.listeners.set(type, [...(this.listeners.get(type) ?? []), fn]);
  }
  removeEventListener(): void {}
  click(): void {
    for (const f of this.listeners.get("click") ?? []) f({});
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
  querySelectorAll(sel: string): FakeEl[] {
    if (!sel.startsWith(".")) throw new Error(`fake querySelectorAll: ${sel}`);
    return this.all((e) => e.has(sel.slice(1)));
  }
}

/** The tile frames in the area, and the tool lines drawn into them. */
const framesOf = (root: FakeEl): FakeEl[] => root.all((e) => e.has("tile"));
const modelLines = (root: FakeEl): string[] => root.all((e) => e.has("tool-model")).map((e) => e.textContent);

interface Port {
  posted: unknown[];
  onmessage: ((m: { data: unknown }) => void) | null;
  postMessage(m: unknown): void;
}

/** Install the fakes, import the page as case `name`, and hand back what a test inspects and drives. */
async function load(name: string) {
  const doc: Record<string, unknown> = {};
  const make = (tag: string) => new FakeEl(tag.toUpperCase(), doc);
  const root = make("div");
  const properties: [string, string][] = [];
  const messageListeners: ((ev: unknown) => void)[] = [];
  const frames: (() => void)[] = [];
  const bridge = { readyCalls: 0, ready() { bridge.readyCalls++; }, request: () => new Promise(() => undefined) };
  Object.assign(doc, {
    title: "apeGmshViewer",
    visibilityState: "visible",
    createElement: make,
    getElementById: (id: string) => (id === "tool" ? root : null),
    documentElement: { style: { setProperty: (k: string, v: string) => void properties.push([k, v]) } },
    addEventListener: () => undefined,
  });
  Object.assign(globalThis, {
    document: doc,
    window: { toolHost: bridge, addEventListener: (t: string, fn: (ev: unknown) => void) => void (t === "message" && messageListeners.push(fn)) },
    addEventListener: () => undefined,
    requestAnimationFrame: (fn: () => void) => void frames.push(fn),
  });
  await import(`../../src/tools/window.ts?case=${name}`);
  const port: Port = { posted: [], onmessage: null, postMessage: (m) => void port.posted.push(m) };
  return {
    root,
    doc,
    bridge,
    port,
    properties,
    listeners: messageListeners,
    /** The preload's window message: the port, and which window and tool it is for. */
    deliver: (tool: string, windowId = "w3", ports: Port[] = [port]) => messageListeners[0]!({ data: { toolPort: { window: windowId, tool } }, ports }),
    /** Run the animation frames asked so far (and those they ask). */
    flush: () => {
      for (let n = 0; frames.length && n < 100; n++) frames.splice(0).forEach((f) => f());
    },
    /** The model window's message on the port. */
    send: (data: unknown) => port.onmessage!({ data }),
  };
}

const context = (model: string | null, theme: ToolContext["theme"] = "dark"): ToolContext => ({ model, step: null, targets: { elements: 0, nodes: 0, decls: [], nodeTags: [] }, params: {}, theme });

test("the page tells the bridge it is ready once when it loads, and listens for the preload's message once", async () => {
  const p = await load("ready");
  assert.equal(p.bridge.readyCalls, 1);
  assert.equal(p.listeners.length, 1);
  assert.equal(p.root.children.length, 0, "no tool is mounted before a port arrives");
});

test("a message naming an unknown tool shows `No tool named \"x\"` in #tool and mounts nothing", async () => {
  const p = await load("unknown");
  p.deliver("x");
  assert.equal(p.root.textContent, 'No tool named "x"');
  assert.equal(framesOf(p.root).length, 0);
  assert.equal(p.doc["title"], "apeGmshViewer", "the title is left alone");
});

test("a message without a port, or without a tool port envelope, is ignored", async () => {
  const p = await load("ignored");
  p.deliver("step", "w3", []);
  p.listeners[0]!({ data: { somethingElse: 1 }, ports: [p.port] });
  p.listeners[0]!({ data: null, ports: [p.port] });
  assert.equal(p.root.children.length, 0);
  assert.equal(p.root.textContent, "");
  assert.equal(p.doc["title"], "apeGmshViewer");
  assert.equal(p.port.onmessage, null, "the port was never taken up");
});

test("a known tool sets the title `Tool window N - apeGmshViewer` and mounts one tile", async () => {
  const p = await load("known");
  p.deliver("step", "w3");
  assert.equal(p.doc["title"], "Tool window 3 - apeGmshViewer");
  assert.equal(framesOf(p.root).length, 1);
  assert.equal(framesOf(p.root)[0]!.all((e) => e.has("tile-title"))[0]!.textContent, "Step readout");
  assert.equal(framesOf(p.root)[0]!.hidden, false, "the one tile is live, so it is laid out");
  assert.equal(typeof p.port.onmessage, "function", "the page listens on the port");
});

test("{ addTile } on the port mounts another tile of that tool, and an unknown name adds none", async () => {
  const p = await load("addtile");
  p.deliver("step");
  p.send({ addTile: "step" });
  assert.equal(framesOf(p.root).length, 2);
  p.send({ addTile: "no-such-tool" });
  assert.equal(framesOf(p.root).length, 2);
});

test("a context message reaches every tile, once per frame, the newest context winning", async () => {
  const p = await load("context");
  p.deliver("step");
  p.send({ addTile: "step" });
  p.send({ context: context("a.h5") });
  p.send({ context: context("b.h5") });
  p.flush();
  assert.deepEqual(modelLines(p.root), ["b.h5", "b.h5"], "the newest context, in both tiles");
});

test("a tile added after the context arrived draws that context, without waiting for another", async () => {
  const p = await load("late");
  p.deliver("step");
  p.send({ context: context("a.h5") });
  p.flush();
  assert.deepEqual(modelLines(p.root), ["a.h5"]);
  p.send({ addTile: "step" });
  p.flush();
  assert.equal(framesOf(p.root).length, 2);
  assert.deepEqual(modelLines(p.root), ["a.h5", "a.h5"], "the late tile drew the context it was never sent");
});

test("the theme's CSS variables are set when a context changes the theme, and only then", async () => {
  const p = await load("theme");
  p.deliver("step");
  p.send({ context: context("a.h5", "dark") });
  assert.deepEqual(Object.fromEntries(p.properties), cssVariables("dark"));
  const n = p.properties.length;
  p.send({ context: context("b.h5", "dark") });
  assert.equal(p.properties.length, n, "the same theme again sets nothing");
  p.send({ context: context("c.h5", "light") });
  assert.equal(p.properties.length, 2 * n);
  assert.deepEqual(Object.fromEntries(p.properties.slice(n)), cssVariables("light"));
  p.send({ nothing: true });
  assert.equal(p.properties.length, 2 * n, "a message with no context changes nothing");
});

test("past LIVE_TILES tiles the extras are paused tabs, and a paused tile draws no context", async () => {
  const p = await load("live");
  p.deliver("step");
  for (let i = 0; i < LIVE_TILES; i++) p.send({ addTile: "step" }); // LIVE_TILES + 1 in all
  assert.equal(framesOf(p.root).length, LIVE_TILES + 1);
  const tabs = p.root.all((e) => e.has("tiles-tab"));
  assert.deepEqual(tabs.map((t) => t.textContent), ["Step readout (paused)"]);
  assert.equal(framesOf(p.root).filter((f) => f.hidden).length, 1, "the paused tile is not laid out");
  p.send({ context: context("m.h5") });
  p.flush();
  assert.equal(modelLines(p.root).filter((t) => t === "m.h5").length, LIVE_TILES, "only the live tiles drew it");
});
