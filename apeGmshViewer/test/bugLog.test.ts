// "Save this bug", the recorder (ADR 0145 Amendment 1, src/state/bugLog.ts): what it keeps of each dispatch, and what it admits to have lost.

import assert from "node:assert/strict";
import { test } from "node:test";
import { followBugSaves, recordBugs } from "../src/effects/bugReport.ts";
import { mountSaveBug } from "../src/panels/saveBug.ts";
import { BUG_LOG_CAPS, BugLog, bugNameOf, EVENT_KIND } from "../src/state/bugLog.ts";
import { buildRootCommands } from "../src/state/spotlightCommands.ts";
import { SPOTLIGHT_EVENT_LEDGER } from "../src/state/spotlightLedger.ts";
import { asApp, initialState, Store } from "../src/state/store.ts";
import type { Event } from "../src/state/types.ts";

function recorded(caps = BUG_LOG_CAPS) {
  let clock = 1000;
  const store = new Store();
  const log = new BugLog(() => clock, caps);
  store.observe(log.observe);
  const at = (ms: number, e: Event, by: Store = store) => {
    clock = 1000 + ms;
    by.dispatch(e);
  };
  return { store, own: asApp(store), log: () => log.snapshot(store.get()), at };
}
const pose = (x: number) => ({ eye: [x, 0, 0], target: [0, 0, 0], up: [0, 0, 1] }) as const;

test("every event is a gesture or an answer, and what Spotlight's ledger calls the system's is an answer, but for the camera's pose", () => {
  const types = Object.keys(EVENT_KIND).sort();
  assert.deepEqual(types, Object.keys(SPOTLIGHT_EVENT_LEDGER).sort());
  const apart = types.filter((t) => (EVENT_KIND[t as Event["type"]] === "answer") !== (SPOTLIGHT_EVENT_LEDGER[t as Event["type"]].kind === "system"));
  // cameraMoved is all the store hears of a mouse orbit, so it is replayed as the person's.
  assert.deepEqual(apart, ["cameraMoved"]);
});

test("a gesture is kept whole; an answer, and an action the effects send, as time, type and a short key", () => {
  const { own, log, at } = recorded();
  at(5, { type: "setNodeSize", size: 4 });
  at(9, { type: "setNodeSize", size: 7, auto: true }, own);
  at(12, { type: "fileFailed", artifact: "results", path: "C:\\client\\job\\a.results.h5", error: "x".repeat(5000) }, own);
  const l = log();
  assert.deepEqual(l.actions, [{ n: 0, t: 5, e: { type: "setNodeSize", size: 4 } }]);
  assert.deepEqual(l.answers.map((x) => [x.n, x.t, x.type]), [[1, 9, "setNodeSize"], [2, 12, "fileFailed"]]);
  assert.equal(l.answers[0]!.key, "size=7");
  assert.ok(l.answers[1]!.key.length <= 160 && l.answers[1]!.key.startsWith("artifact=results path=a.results.h5"), l.answers[1]!.key);
});

test("a run of camera poses or hovers is its last; a gesture that changed nothing, or was refused, says so", () => {
  const { store, log, at } = recorded();
  for (let i = 1; i <= 4; i++) at(i, { type: "cameraMoved", pose: pose(i) });
  at(5, { type: "setTheme", theme: "light" });
  at(6, { type: "cameraMoved", pose: pose(9) });
  at(7, { type: "setTheme", theme: "light" });
  assert.throws(() => at(8, { type: "openWindow", window: "nope" } as unknown as Event), RangeError);
  assert.deepEqual(log().actions.map(({ n, e, of, noop }) => [n, e.type, of ?? 1, noop ?? false]), [
    [3, "cameraMoved", 4, false],
    [4, "setTheme", 1, false],
    [5, "cameraMoved", 1, false],
    [6, "setTheme", 1, true],
    [7, "openWindow", 1, true],
  ]);
  assert.deepEqual((log().actions[0]!.e as { pose: unknown }).pose, pose(4));
  assert.equal(store.get().theme, "light");
});

test("past a cap the oldest go, counted: gestures, answers, and the names they list", () => {
  const { own, log, at } = recorded({ actions: 3, answers: 2, names: 10 });
  for (let i = 0; i < 5; i++) at(i, { type: "setOpacity", value: i / 10 });
  for (let i = 0; i < 3; i++) at(10 + i, { type: "toolsPaused", paused: i % 2 === 0 }, own);
  assert.deepEqual(log().dropped, { actions: 2, answers: 1 });
  assert.deepEqual(log().actions.map((a) => (a.e as { value: number }).value), [0.2, 0.3, 0.4]);
  at(20, { type: "selectNodes", tags: [1, 2, 3, 4, 5, 6], mode: "replace" });
  at(21, { type: "selectNodes", tags: [1, 2, 3, 4, 5, 6], mode: "add" });
  assert.deepEqual(log().dropped.actions, 6, "twelve names are over ten: the first selection went too");
  assert.equal(log().actions.length, 1);
});

test("the log begins again when another model is opened, with the settings that outlive the last one; the same model read again keeps it", () => {
  const { own, log, at } = recorded();
  at(1, { type: "setTheme", theme: "light" });
  at(2, { type: "fileOpened", artifact: "model", path: "a.h5" }, own);
  at(3, { type: "setTheme", theme: "dark" });
  at(4, { type: "setTheme", theme: "light" });
  at(5, { type: "fileOpened", artifact: "model", path: "a.h5" }, own);
  assert.deepEqual([log().actions.length, log().answers.length, log().start.theme], [2, 2, "light"]);
  at(50, { type: "fileOpened", artifact: "model", path: "b.h5" }, own);
  at(53, { type: "setTheme", theme: "dark" });
  assert.deepEqual(log().actions, [{ n: 1, t: 3, e: { type: "setTheme", theme: "dark" } }]);
  assert.deepEqual(log().start, { theme: "light" }, "and only what is not at its default");
});

test("a recorder that fails never throws into the dispatch, and the file says it failed", () => {
  const store = new Store();
  let fail = false;
  const log = new BugLog(() => {
    if (fail) throw new Error("planted");
    return 0;
  });
  store.observe(log.observe);
  fail = true;
  store.dispatch({ type: "setTheme", theme: "light" });
  assert.equal(store.get().theme, "light");
  assert.equal(log.snapshot(store.get()).broken, "setTheme: planted");
});

test("the name is the model's, the date and the time, in the characters main accepts", () => {
  const at = new Date(2026, 1, 3, 4, 5, 6);
  assert.equal(bugNameOf(initialState, at), "no-model-20260203-040506.apebug.json");
  const s = new Store();
  s.dispatch({ type: "fileOpened", artifact: "model", path: "C:\\x\\Torre ñ (v2).model.h5" });
  assert.equal(bugNameOf(s.get(), at), "Torre_v2_model-20260203-040506.apebug.json");
});

test("saveBug asks the door once with the log, the facts and the page's errors; each answer ends in the state, and nothing happens where no save is wired", async () => {
  const store = new Store();
  const page = new EventTarget();
  const report = recordBugs(store, page);
  store.dispatch({ type: "saveBug" });
  assert.equal(store.get().bug, null, "a window that saves none");

  const asked: [string, string][] = [];
  let answer: () => Promise<Awaited<ReturnType<Parameters<typeof followBugSaves>[1]>>> = async () => ({ ok: true, path: "C:\\x\\a.apebug.json" });
  const off = followBugSaves(asApp(store), (text, name) => (asked.push([text, name]), answer()), report);
  const save = async () => {
    store.dispatch({ type: "saveBug" });
    store.dispatch({ type: "saveBug" });
    assert.equal(store.get().bug?.status, "saving");
    await new Promise((r) => setTimeout(r, 0));
    return store.get().bug;
  };
  for (let i = 0; i < 25; i++) page.dispatchEvent(Object.assign(new globalThis.Event("error"), { message: `boom ${i}`, error: new Error(`boom ${i}`) }));
  page.dispatchEvent(Object.assign(new globalThis.Event("unhandledrejection"), { reason: "y".repeat(9000) }));
  assert.deepEqual(await save(), { status: "saved", note: "C:\\x\\a.apebug.json" });
  assert.equal(asked.length, 1, "one save at a time");
  const sent = JSON.parse(asked[0]![0]);
  assert.deepEqual(Object.keys(sent).sort(), ["errors", "facts", "log"]);
  assert.equal(sent.errors.length, 20, "the last errors only");
  assert.equal(sent.errors.at(-1).message.length, 1000);
  assert.ok(sent.errors[0].stack.includes("boom 6"), sent.errors[0].stack);

  answer = async () => ({ ok: false, cancelled: true, error: "cancelled" });
  assert.deepEqual(await save(), { status: "ready", note: null }, "a cancelled dialog says nothing");
  answer = async () => ({ ok: false, error: "the disk is full" });
  assert.deepEqual(await save(), { status: "failed", note: "the disk is full" });
  answer = async () => Promise.reject(new Error("the door is gone"));
  assert.deepEqual(await save(), { status: "failed", note: "Error: the door is gone" });
  off();
});

/** An element of a page: what the panel sets on one, and its listeners. */
class FakeEl extends EventTarget {
  className = "";
  textContent = "";
  title = "";
  hidden = false;
  disabled = false;
  children: FakeEl[] = [];
  classList = { toggle: () => {} };
  setAttribute() {}
  remove() {}
  append(...els: FakeEl[]) {
    this.children.push(...els);
  }
}

test("the button, Ctrl+Shift+B and Spotlight each ask for a save, also after a model failed to open; the note says where it went, or why not", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const g = globalThis as { document?: unknown; window?: unknown };
  const was = { document: g.document, window: g.window };
  const header = new FakeEl(), body = new FakeEl(), window = new EventTarget();
  g.document = { getElementById: () => header, createElement: () => new FakeEl(), body };
  g.window = window;
  t.after(() => Object.assign(g, was));
  const store = new Store();
  const command = () => buildRootCommands(store.get()).find((c) => c.item.id === "cmd:save-bug");
  assert.equal(command(), undefined, "no command where the window saves none");
  const ready = () => store.dispatch({ type: "bugStatus", status: { status: "ready", note: null } });
  ready();
  store.dispatch({ type: "fileOpened", artifact: "model", path: "a.h5" });
  store.dispatch({ type: "fileFailed", artifact: "model", path: "a.h5", error: "planted" });
  store.dispatch({ type: "fileClosed", artifact: "model" });
  assert.ok(command(), "a failed or closed model leaves the save as it was");
  const unmount = mountSaveBug(store);
  const [button] = header.children, [note] = body.children;
  assert.ok(note!.hidden && !button!.disabled);

  const key = (k: string, mods: object) => {
    const e = Object.assign(new globalThis.Event("keydown", { cancelable: true }), { key: k, ctrlKey: false, metaKey: false, shiftKey: false, altKey: false, repeat: false, ...mods });
    window.dispatchEvent(e);
    return e.defaultPrevented;
  };
  assert.deepEqual([key("b", {}), key("b", { ctrlKey: true }), key("K", { ctrlKey: true, shiftKey: true }), store.get().bug?.status], [false, false, false, "ready"]);
  assert.ok(key("B", { ctrlKey: true, shiftKey: true }));
  assert.equal(store.get().bug?.status, "saving");
  assert.ok(button!.disabled, "one save at a time");
  store.dispatch({ type: "bugStatus", status: { status: "saved", note: "C:\\x\\a.apebug.json" } });
  assert.deepEqual([note!.hidden, note!.textContent], [false, "Bug saved to C:\\x\\a.apebug.json"]);
  t.mock.timers.tick(8000);
  assert.ok(note!.hidden, "and goes by itself");
  button!.dispatchEvent(new globalThis.Event("click"));
  assert.equal(store.get().bug?.status, "saving");
  store.dispatch({ type: "bugStatus", status: { status: "failed", note: "the disk is full" } });
  t.mock.timers.tick(60_000);
  assert.deepEqual([note!.hidden, note!.textContent], [false, "The bug was not saved: the disk is full"], "a failure stays until it is clicked");
  note!.dispatchEvent(new globalThis.Event("click"));
  assert.ok(note!.hidden);
  for (const e of command()!.item.events ?? []) store.dispatch(e);
  assert.equal(store.get().bug?.status, "saving");
  unmount();
});
