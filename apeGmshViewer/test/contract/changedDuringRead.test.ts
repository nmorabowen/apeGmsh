// ADR 0145 D5 (S9j): a file that changed on disk while it was being read is read again, once, at the end of that read
// (R1 geometry, R1b a set, R2 the results asked again over a changed file), and the re-read is the job's request, made
// past the notification: a subscriber registered after the effects ends on the store's state (R3).

import assert from "node:assert/strict";
import { test } from "node:test";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import * as h5wasm from "h5wasm/node";
import { Effects, type Bridge } from "../../src/effects.ts";
import { ResultsHost } from "../../src/main/results.ts";
import type { ResultsH5 } from "../../src/reader/results.ts";
import { readGeometry } from "../../src/reader/geometry.ts";
import { openModel } from "../../src/reader/node.ts";
import { BlobStore } from "../../src/state/blobs.ts";
import { Store } from "../../src/state/store.ts";
import type { State } from "../../src/state/types.ts";
import { harness, STAGED_RESULTS, tick } from "../contour/harness.ts";

const fixtures = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "fixtures");
const MODEL = join(fixtures, "zones.h5");
const GEOMETRY = join(fixtures, "zones.geometry.h5");
await h5wasm.ready;
const h5 = h5wasm as unknown as Parameters<typeof readGeometry>[0];
const geometry = readGeometry(h5, GEOMETRY)!;
const model = await openModel(MODEL);
const flush = async () => { for (let i = 0; i < 10; i++) await tick(); };

test("R1 geometry: a change during a successful read is read again (it was, on the next event)", async () => {
  const held: (() => void)[] = [];
  let reads = 0;
  const bridge = {
    openModel: async () => ({ ok: false, error: "no model" }),
    openGeometry: (_p: string) => { reads++; return new Promise((res) => held.push(() => res({ ok: true, geometry, sizeBytes: 1, readMs: 1 }))); },
  } as unknown as Bridge;
  const store = new Store();
  const effects = new Effects(store, new BlobStore(), bridge);
  try {
    const p = effects.openGeometry(GEOMETRY);
    await tick(); // main is asked past the tick of the open (S9k: a burst of opens asks for the last only)
    store.dispatch({ type: "fileChanged", path: GEOMETRY });
    held[0]!();
    assert.equal(await p, true);
    await flush();
    store.dispatch({ type: "setPlaying", on: true });
    await flush();
    assert.equal(reads, 2, "the change that arrived during the read is read");
  } finally { effects.dispose(); }
});

test("R1b set: geometry changed during its read, the model lands after: the pair reloads", async () => {
  const gHeld: (() => void)[] = [];
  const mHeld: (() => void)[] = [];
  let gReads = 0;
  const bridge = {
    openModel: () => new Promise((res) => mHeld.push(() => res({ ok: true, model, provenance: { ok: true, zone: null } }))),
    openGeometry: () => { gReads++; return new Promise((res) => gHeld.push(() => res({ ok: true, geometry, sizeBytes: 1, readMs: 1 }))); },
  } as unknown as Bridge;
  const store = new Store();
  const effects = new Effects(store, new BlobStore(), bridge, { setWindowMs: 5 });
  try {
    effects.openSet({ model: MODEL, geometry: GEOMETRY, results: null });
    await tick();
    store.dispatch({ type: "fileChanged", path: GEOMETRY });
    gHeld[0]!();
    await flush();
    mHeld[0]!();
    await flush();
    await new Promise((r) => setTimeout(r, 40));
    gHeld[1]?.();
    mHeld[1]?.();
    await flush();
    assert.equal(gReads, 2, "the geometry changed during its read is read again");
  } finally { effects.dispose(); }
});

test("R2 results: a change during the read, then the same path opened again: the changed file is read", async () => {
  const host = new ResultsHost(h5wasm as unknown as ResultsH5, h5wasm.ready, { idleMs: 50 });
  const held: (() => void)[] = [];
  let reads = 0;
  const h = harness({ bridge: { openResults: async (p: string) => { reads++; await new Promise<void>((r) => held.push(r)); return host.open(p); } } });
  try {
    const p1 = h.effects.openResults(STAGED_RESULTS);
    await tick();
    h.store.dispatch({ type: "fileChanged", path: STAGED_RESULTS });
    const p2 = h.effects.openResults(STAGED_RESULTS);
    await tick();
    held[0]!();
    await flush();
    held[1]?.();
    await Promise.all([p1, p2]);
    await flush();
    held[2]?.();
    await flush();
    const a = h.store.get().artifacts.results!;
    assert.equal(reads, 2, "the open that joined the read out asks no read of its own; the change is read once more");
    assert.deepEqual({ status: a.status, stale: a.stale, reading: a.reading ?? false }, { status: "ready", stale: false, reading: false });
  } finally { h.effects.dispose(); host.close(); }
});

test("R3 a listener subscribed after the effects ends on the store's state when a change during the read is re-read", async () => {
  const host = new ResultsHost(h5wasm as unknown as ResultsH5, h5wasm.ready, { idleMs: 50 });
  const held: (() => void)[] = [];
  const h = harness({ bridge: { openResults: async (p: string) => { await new Promise<void>((r) => held.push(r)); return host.open(p); } } });
  let last: State | null = null;
  const seen: string[] = [];
  h.store.subscribe((s) => { last = s; const a = s.artifacts.results; seen.push(`${a?.status}/${a?.reading}/${a?.stale}`); });
  try {
    const p = h.effects.openResults(STAGED_RESULTS);
    await tick();
    h.store.dispatch({ type: "fileChanged", path: STAGED_RESULTS });
    held[0]!();
    await p;
    for (let i = 0; i < 4; i++) await tick();
    assert.equal(last, h.store.get(), "the late listener's last state is the store's");
    held[1]?.();
    for (let i = 0; i < 6; i++) await tick();
  } finally { h.effects.dispose(); host.close(); }
});
