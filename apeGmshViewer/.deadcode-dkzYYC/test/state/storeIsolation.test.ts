// Store.dispatch isolates its listeners (ADR 0145 D5): one that throws does not stop the ones after it, and the
// error is still thrown once they have all run, so a failure stays loud.

import assert from "node:assert/strict";
import { test } from "node:test";
import { Store, type State } from "../../src/state/store.ts";

test("a listener that throws does not stop the listeners after it, and dispatch still throws", () => {
  const store = new Store();
  const seen: State[] = [];
  store.subscribe(() => {
    throw new Error("first listener broke");
  });
  store.subscribe((s) => seen.push(s));
  assert.throws(() => store.dispatch({ type: "setDeformScale", scale: 3 }), /first listener broke/);
  assert.equal(seen.length, 1, "the second listener ran");
  assert.equal(seen[0]!.deform.scale, 3);
  assert.equal(store.get().deform.scale, 3, "the state is the new one");
});

test("listeners before and after a throwing one all run; several throws arrive together as an AggregateError", () => {
  const store = new Store();
  const ran: string[] = [];
  store.subscribe(() => ran.push("a"));
  store.subscribe(() => {
    ran.push("b");
    throw new Error("b broke");
  });
  store.subscribe(() => ran.push("c"));
  store.subscribe(() => {
    ran.push("d");
    throw new Error("d broke");
  });
  store.subscribe(() => ran.push("e"));
  assert.throws(
    () => store.dispatch({ type: "setDeformScale", scale: 4 }),
    (e: unknown) => {
      assert.ok(e instanceof AggregateError);
      assert.deepEqual((e.errors as Error[]).map((x) => x.message), ["b broke", "d broke"]);
      return true;
    },
  );
  assert.deepEqual(ran, ["a", "b", "c", "d", "e"]);
});

test("a single throw is rethrown as itself, and a dispatch that changes nothing runs no listener", () => {
  const store = new Store();
  const boom = new Error("boom");
  let calls = 0;
  store.subscribe(() => {
    calls++;
    throw boom;
  });
  assert.throws(() => store.dispatch({ type: "setDeformScale", scale: 5 }), (e) => e === boom);
  assert.equal(calls, 1);
  store.dispatch({ type: "setDeformScale", scale: 5 });
  assert.equal(calls, 1, "no change, no notification");
});

test("an unsubscribed listener is not called, and a throwing one stays subscribed for the next dispatch", () => {
  const store = new Store();
  let a = 0, b = 0;
  const off = store.subscribe(() => a++);
  store.subscribe(() => {
    b++;
    throw new Error("b");
  });
  assert.throws(() => store.dispatch({ type: "setDeformScale", scale: 2 }));
  off();
  assert.throws(() => store.dispatch({ type: "setDeformScale", scale: 6 }));
  assert.deepEqual([a, b], [1, 2]);
});
