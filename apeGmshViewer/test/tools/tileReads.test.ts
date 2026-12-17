// ADR 0145 D5 (S9k): the tool tiles' reads. A tile has no Store (a tool window holds a `ToolContext` snapshot and a `ToolHost`),
// so its reads are not a Job; the properties a Job holds are pinned here on what each tile does by hand:
//
// (a) A -> B -> A asks A again (a key asked is not kept for one that was left);
// (b) latest wins under 2 and 3 held requests, in every completion order: the line shows the newest key's answer;
// (c) a request that rejects settles its tile with the reason (it was left "Reading node ..." forever); the failure stands for its key:
//     the same context again asks nothing, so a broken door is not hammered at every frame; a rejection of an older key is dropped;
// (d) a burst of contexts of one key asks once.

import assert from "node:assert/strict";
import { test } from "node:test";
import { historyTool } from "../../src/tools/history.ts";
import { stepTool } from "../../src/tools/step.ts";
import type { ToolAnswer, ToolContext, ToolDefinition, ToolHost, ToolRequest } from "../../src/tools/contract.ts";

/** Just enough of the DOM for a tile: elements that nest, hold text, and listen. */
class El {
  children: El[] = [];
  className = "";
  textContent = "";
  hidden = false;
  title = "";
  disabled = false;
  value = "";
  readonly ownerDocument: FakeDoc;
  constructor(doc: FakeDoc) {
    this.ownerDocument = doc;
  }
  get options(): El[] {
    return this.children;
  }
  append(...c: El[]): void {
    this.children.push(...c);
  }
  replaceChildren(...c: El[]): void {
    this.children = c;
  }
  addEventListener(): void {}
}
class FakeDoc {
  createElement(): El {
    return new El(this);
  }
}

function mount(tool: ToolDefinition) {
  const doc = new FakeDoc();
  const root = new El(doc);
  const asked: { q: ToolRequest; answer: (a: ToolAnswer) => void; reject: (e: unknown) => void }[] = [];
  const host: ToolHost = {
    root: root as unknown as HTMLElement,
    send: () => undefined,
    request: (q) => new Promise<ToolAnswer>((resolve, reject) => asked.push({ q, answer: resolve, reject })),
  };
  const handle = tool.mount(host);
  const line = (cls: string) => root.children.find((c) => c.className === cls)!;
  return { asked, handle, line };
}

const context = (step: number, node = 7): ToolContext => ({
  model: "m.h5",
  step: { stage: "s0", stageName: "Gravity", step, steps: 9, playing: false, components: ["Ux", "Uy"] },
  targets: { elements: 0, nodes: 1, decls: [], nodeTags: [node] },
  params: {},
  theme: "dark",
});
const range = (step: number, min: number, max: number): ToolAnswer => ({ ok: true, kind: "stepRange", stage: "s0", step, component: "Ux", min, max, nodes: 3 });
const settled = () => new Promise((r) => setTimeout(r, 0));

test("(a) A -> B -> A asks A again, and the line shows A's answer", async () => {
  const t = mount(stepTool);
  t.handle.update(context(1));
  t.handle.update(context(2));
  t.handle.update(context(1));
  assert.deepEqual(t.asked.map((r) => (r.q as { step: number }).step), [1, 2, 1], "A was left for B, so A is asked afresh");
  t.asked[2]!.answer(range(1, 0.5, 1.5));
  await settled();
  assert.match(t.line("tool-range").textContent, /At step 2: Ux from .* over 3 nodes/);
});

test("(b) under every completion order of 2 and 3 held requests, the line shows the newest key's answer", async () => {
  const orders = (n: number): number[][] => (n === 1 ? [[0]] : orders(n - 1).flatMap((o) => Array.from({ length: n }, (_, i) => [...o.slice(0, i), n - 1, ...o.slice(i)])));
  for (const n of [2, 3]) {
    for (const order of orders(n)) {
      const t = mount(stepTool);
      for (let i = 0; i < n; i++) t.handle.update(context(i));
      for (const i of order) {
        t.asked[i]!.answer(range(i, i, i + 1));
        await settled();
      }
      assert.match(t.line("tool-range").textContent, new RegExp(`At step ${n}:`), `order ${order.join("")}: the line is the newest step's`);
    }
  }
});

test("(c) a request that rejects settles the line with its reason; a rejection of an older key is dropped", async () => {
  const t = mount(stepTool);
  t.handle.update(context(1));
  t.asked[0]!.answer(range(1, 0, 1));
  await settled();
  const before = t.line("tool-range").textContent;
  assert.match(before, /At step 2:/);
  t.handle.update(context(2));
  t.asked[1]!.reject(new Error("the door is closed"));
  await settled();
  assert.match(t.line("tool-range").textContent, /Could not read Ux at step 3: the door is closed/, "the line does not keep the last step's text");
  t.handle.update(context(3));
  t.handle.update(context(4));
  t.asked[2]!.reject(new Error("stale failure"));
  await settled();
  assert.doesNotMatch(t.line("tool-range").textContent, /stale failure/, "a rejection of a key that was left is dropped");
});

test("(c) a failure stands for its key: the same context again asks nothing", async () => {
  const t = mount(stepTool);
  t.handle.update(context(1));
  t.asked[0]!.reject("not an Error");
  await settled();
  for (let i = 0; i < 5; i++) t.handle.update(context(1));
  assert.equal(t.asked.length, 1, "a broken door is not asked at every frame");
  assert.match(t.line("tool-range").textContent, /Could not read Ux at step 2: not an Error/);
});

test("(d) a burst of contexts of one key asks once", () => {
  const t = mount(stepTool);
  for (let i = 0; i < 6; i++) t.handle.update(context(1));
  assert.equal(t.asked.length, 1);
});

test("history: a request that rejects settles the tile with its reason, and is not left reading", async () => {
  const t = mount(historyTool);
  t.handle.update(context(1, 7));
  assert.match(t.line("tool-history-note").textContent, /Reading node 7's Ux/);
  t.asked[0]!.reject(new Error("the broker is gone"));
  await settled();
  assert.match(t.line("tool-history-note").textContent, /Could not read node 7's Ux: the broker is gone/);
  for (let i = 0; i < 4; i++) t.handle.update(context(1, 7));
  assert.equal(t.asked.length, 1, "the failure stands for its key");
});

test("history: latest wins and A -> B -> A asks A again; an older key's rejection is dropped", async () => {
  const t = mount(historyTool);
  t.handle.update(context(1, 7));
  t.handle.update(context(1, 8));
  t.handle.update(context(1, 7));
  assert.deepEqual(t.asked.map((r) => (r.q as { node: number }).node), [7, 8, 7]);
  t.asked[1]!.reject(new Error("second"));
  await settled();
  assert.match(t.line("tool-history-note").textContent, /Reading node 7's Ux/, "the rejection of the key that was left does not reach the tile of the newest key");
  t.asked[2]!.reject(new Error("third"));
  await settled();
  assert.match(t.line("tool-history-note").textContent, /third/);
});
