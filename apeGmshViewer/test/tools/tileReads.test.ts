// The tool tiles' reads (src/tools/history.ts, step.ts), through the real `ToolBroker` over reads the test answers by hand
// (the late success case hands the tile its answers itself, since the broker already marks an older one `superseded`):
//
// - a request that rejects settles its tile and says why (Node history stayed on "Reading node ..." for good);
// - a key left and asked again after a failure is read again;
// - only the newest request's answer is taken: after A -> B -> A, the first A's late rejection or success does not
//   overwrite the second's, in either order of arrival.

import assert from "node:assert/strict";
import { test } from "node:test";
import { ToolBroker } from "../../src/main/toolBroker.ts";
import { historyTool } from "../../src/tools/history.ts";
import { stepTool } from "../../src/tools/step.ts";
import type { ToolAnswer, ToolContext, ToolDefinition, ToolHost, ToolRequest } from "../../src/tools/contract.ts";

/** Just enough of the DOM for a tile and its plot: elements that nest, hold text and listen. */
class El {
  children: El[] = [];
  className = "";
  textContent = "";
  hidden = false;
  title = "";
  disabled = false;
  value = "";
  width = 0;
  height = 0;
  readonly dataset: Record<string, string> = {};
  get ownerDocument() {
    return doc;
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
const doc = { createElement: () => new El() };
// The history chart builds its canvas from the global document; with no ResizeObserver it is never drawn.
(globalThis as unknown as { document: typeof doc }).document = doc;

function mount(tool: ToolDefinition, request?: ToolHost["request"]) {
  const root = new El();
  /** the results file the model window has open: the broker reads it for each new request */
  const open = { path: "old.h5" };
  const reads: { path: string; q: ToolRequest; answer(): void; fail(why: string): void }[] = [];
  const broker = new ToolBroker(
    (path, q) =>
      new Promise<ToolAnswer>((resolve, reject) =>
        reads.push({
          path,
          q,
          answer: () =>
            resolve(
              q.kind === "nodeHistory"
                ? { ok: true, ...q, values: Float64Array.of(1, 2) }
                : { ok: true, ...q, min: path === "old.h5" ? 111 : 222, max: 333, nodes: 3 },
            ),
          fail: (why) => reject(new Error(why)),
        }),
      ),
  );
  let seq = 0;
  const sender = {};
  const host: ToolHost = { root: root as unknown as HTMLElement, send: () => undefined, request: request ?? ((q) => broker.request(sender, open.path, q, ++seq, 1)) };
  const handle = tool.mount(host);
  const line = (cls: string) => root.children.find((c) => c.className === cls)!;
  return { reads, open, handle, line };
}

/** Step `step` shown with node `node` picked; null: nothing shown, or nothing picked. */
const context = (step: number | null, node: number | null = 7): ToolContext => ({
  model: "m.h5",
  step: step === null ? null : { stage: "s0", stageName: "Gravity", step, steps: 9, playing: false, components: ["Ux"], reading: 1 },
  targets: { elements: 0, nodes: node === null ? 0 : 1, decls: [], nodeTags: node === null ? [] : [node] },
  params: {},
  theme: "dark",
});
const settled = () => new Promise((r) => setTimeout(r, 0));
const note = (t: ReturnType<typeof mount>) => t.line("tool-history-note").textContent;
const range = (t: ReturnType<typeof mount>) => t.line("tool-range").textContent;

test("history: a rejected request settles the tile and says why", async () => {
  const t = mount(historyTool);
  t.handle.update(context(0));
  assert.match(note(t), /Reading node 7's Ux/);
  t.reads[0]!.fail("truncated file");
  await settled();
  assert.equal(note(t), "Could not read node 7's Ux: truncated file");
  t.handle.update(context(0));
  assert.equal(t.reads.length, 1, "the same context again asks nothing");
});

test("step: a rejected request settles the line and says why", async () => {
  const t = mount(stepTool);
  t.handle.update(context(1));
  t.reads[0]!.fail("truncated file");
  await settled();
  assert.equal(range(t), "Could not read Ux at step 2: truncated file");
  t.handle.update(context(1));
  assert.equal(t.reads.length, 1, "the same context again asks nothing");
});

test("history: a node unpicked and picked again after a failure is read again", async () => {
  for (const gone of [context(0, null), context(null)]) {
    const t = mount(historyTool);
    t.handle.update(context(0));
    t.reads[0]!.fail("truncated file");
    await settled();
    t.handle.update(gone);
    t.handle.update(context(0));
    assert.equal(t.reads.length, 2);
    t.reads[1]!.answer();
    await settled();
    assert.match(note(t), /Node 7, 9 steps/);
  }
});

test("step: the same step shown again after a failure and no results is read again", async () => {
  const t = mount(stepTool);
  t.handle.update(context(1));
  t.reads[0]!.fail("truncated file");
  await settled();
  t.handle.update(context(null));
  t.handle.update(context(1));
  assert.equal(t.reads.length, 2);
  t.reads[1]!.answer();
  await settled();
  assert.match(range(t), /At step 2: Ux from /);
});

/** A asked over old.h5, then (the results now new.h5) B, then A again: reads[0] is the old A, reads[2] the new one. */
function aba(tool: ToolDefinition) {
  const t = mount(tool);
  const a = tool === historyTool ? context(0, 7) : context(1);
  const b = tool === historyTool ? context(0, 8) : context(2);
  t.handle.update(a);
  t.open.path = "new.h5";
  t.handle.update(b);
  t.handle.update(a);
  assert.deepEqual(t.reads.map((r) => r.path), ["old.h5", "new.h5", "new.h5"]);
  return t;
}

for (const [name, tool, text, good] of [
  ["history", historyTool, note, /Node 7, 9 steps/],
  ["step", stepTool, range, /At step 2: Ux from 222/],
] as const) {
  test(`${name}: A -> B -> A, the new A answers and then the old A rejects: the answer stands`, async () => {
    const t = aba(tool);
    t.reads[2]!.answer();
    await settled();
    t.reads[0]!.fail("old.h5: truncated file");
    await settled();
    assert.match(text(t), good);
  });

  test(`${name}: A -> B -> A, the old A rejects and then the new A answers: no error is left`, async () => {
    const t = aba(tool);
    t.reads[0]!.fail("old.h5: truncated file");
    await settled();
    assert.doesNotMatch(text(t), /truncated/, "the old request's failure is not the new one's");
    t.reads[2]!.answer();
    await settled();
    assert.match(text(t), good);
  });

  test(`${name}: A -> B -> A, the old A succeeds late: it does not overwrite the newer answer`, async () => {
    // Without the broker, which already answers an older request `superseded`: the tile does not rest on that.
    const asked: { q: ToolRequest; answer(a: ToolAnswer): void }[] = [];
    const t = mount(tool, (q) => new Promise((answer) => asked.push({ q, answer })));
    const [a, other] = tool === historyTool ? [context(0, 7), context(0, 8)] : [context(1), context(2)];
    for (const c of [a, other, a]) t.handle.update(c);
    asked[2]!.answer({ ok: false, error: "new.h5: truncated file" });
    await settled();
    const newer = text(t);
    assert.match(newer, /new\.h5: truncated file/);
    const q = asked[0]!.q;
    asked[0]!.answer(q.kind === "nodeHistory" ? { ok: true, ...q, values: Float64Array.of(1, 2) } : { ok: true, ...q, min: 111, max: 333, nodes: 3 });
    await settled();
    assert.equal(text(t), newer);
  });

  test(`${name}: an answer that arrives after its key was left is dropped`, async () => {
    const t = mount(tool);
    const a = tool === historyTool ? context(0) : context(1);
    t.handle.update(a);
    t.handle.update(context(null));
    t.reads[0]!.answer();
    await settled();
    if (tool === stepTool) assert.equal(text(t), "", "no range line with no results shown");
    t.handle.update(a);
    assert.doesNotMatch(text(t), good, "the key is read again; the answer of the request that was left is not it");
    assert.equal(t.reads.length, 2);
  });
}
