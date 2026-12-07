// VR5-e (#3295): the state selectors' one single-slot memo, its damage cases, the
// reads every declaring slot is held to (exported or not, #3307), and activationNow's
// one slot for both variants.

import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { dirname, join, posix } from "node:path";
import { test } from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";
import { withNodes } from "../../src/effects.ts";
import { openModel } from "../../src/reader/node.ts";
import { BlobStore } from "../../src/state/blobs.ts";
import { loadModel } from "../../src/state/load.ts";
import { collectResolvedPatterns } from "../../src/state/loadsCore.ts";
import { memoSelector } from "../../src/state/memo.ts";
import * as selectors from "../../src/state/selectors.ts";
import { activationNow, inactiveElements, loadsSummaryOf } from "../../src/state/selectors.ts";
import { initialState, reduce, type State } from "../../src/state/store.ts";
import { stagedState } from "../results/staged.ts";

/** src/'s TypeScript files (relative, forward slashes) and their text. */
const srcDir = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "src");
const srcText = new Map(
  readdirSync(srcDir, { recursive: true, encoding: "utf8" })
    .map((f) => f.replaceAll("\\", "/"))
    .filter((f) => f.endsWith(".ts"))
    .sort()
    .map((f) => [f, readFileSync(join(srcDir, f), "utf8")] as const),
);

/**
 * Every src file that names memo.ts in a module specifier (a static import under any binding, a
 * re-export, a dynamic import), loaded here: each slot is built before the snapshot below however its
 * call is spelled, so a call site the scan further down misses shows as one slot too many (#3307 review).
 */
const memoImporters = [...srcText].filter(([f, t]) => f !== "state/memo.ts" && /["'][^"'\n]*\/memo\.ts["']/.test(t)).map(([f]) => f);
for (const f of memoImporters) await import(pathToFileURL(join(srcDir, f)).href);

/** The slots the src modules built on import, exported or not: taken before any test below builds its own. */
const fromSrc = memoSelector.built();

/** A selector of `x` keyed on `inputs`, and how many times its `fn` ran. */
function counted<A extends readonly unknown[], K extends readonly unknown[]>(inputs: (...args: A) => K) {
  const runs = { n: 0 };
  const sel = memoSelector(inputs, (key: K, ..._args: A) => {
    runs.n++;
    return { key };
  });
  return { sel, runs };
}

test("the same key returns the last value; a changed element recomputes", () => {
  const { sel, runs } = counted((a: unknown, b: unknown) => [a, b]);
  const o = {};
  const v = sel(o, 1);
  assert.equal(sel(o, 1), v);
  assert.equal(runs.n, 1);
  assert.notEqual(sel({}, 1), v, "a new object is another key: elements are compared with ===");
  assert.equal(runs.n, 2);
});

test("a key whose length changes recomputes, though the shorter key is a prefix of the longer", () => {
  const { sel, runs } = counted((xs: readonly number[]) => xs);
  sel([1, 2]);
  sel([1, 2, 3]);
  sel([1, 2]);
  assert.equal(runs.n, 3, "the .every copies this replaces read [1, 2, 3] against [1, 2] as a hit");
});

test("NaN in a key recomputes on every call (=== , never Object.is)", () => {
  const { sel, runs } = counted((x: number) => [x]);
  sel(Number.NaN);
  sel(Number.NaN);
  sel(Number.NaN);
  assert.equal(runs.n, 3);
});

test("a throw inside fn writes no slot: the last value stays, and the next call retries", () => {
  let fail = false;
  let runs = 0;
  const sel = memoSelector(
    (x: number) => [x],
    ([x]) => {
      runs++;
      if (fail) throw new Error("boom");
      return { x };
    },
  );
  const one = sel(1);
  fail = true;
  assert.throws(() => sel(2), /boom/);
  assert.equal(sel(1), one, "the slot still holds key 1");
  assert.throws(() => sel(2), /boom/, "key 2 was never written, so it recomputes");
  fail = false;
  assert.deepEqual(sel(2), { x: 2 });
  assert.equal(runs, 4);
});

test("reset() forgets the slot: the next call recomputes", () => {
  const { sel, runs } = counted((x: number) => [x]);
  const v = sel(1);
  sel.reset();
  assert.notEqual(sel(1), v);
  assert.equal(runs.n, 2);
});

test("each memoSelector call is its own slot", () => {
  const a = counted((x: number) => [x]);
  const b = counted((x: number) => [x]);
  a.sel(1);
  b.sel(2);
  a.sel(1);
  b.sel(2);
  assert.deepEqual([a.runs.n, b.runs.n], [1, 1]);
});

test("opts carry the selector's name and reads; without opts it declares none", () => {
  const named = memoSelector((s: State) => [s.loads], () => 0, { name: "probeSelector", reads: ["loads"] });
  assert.equal(named.name, "probeSelector");
  assert.deepEqual(named.reads, ["loads"]);
  assert.equal(memoSelector((x: number) => [x], () => 0).reads, undefined);
});

// -- reads: every slot that declares them is held to them, exported or not (#3307) ----

const fixtures = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "fixtures");
const model = await openModel(join(fixtures, "definitions.h5"));
const blobs = new BlobStore();
const loaded: State = reduce(initialState, { type: "fileLoaded", artifact: "model", load: withNodes(loadModel(model, blobs), model, blobs) });

/** The State parts `entry` reads of `s` that `reads` does not declare (a copy of the model's tables, so no memo answers). */
function undeclared(reads: readonly (keyof State)[], entry: (s: State) => unknown, s: State): string[] {
  const read = new Set<string>();
  const fresh: State = { ...s, definitions: structuredClone(s.definitions), loads: { ...s.loads } };
  entry(
    new Proxy(fresh, {
      get(t, k, r) {
        if (typeof k === "string") read.add(k);
        return Reflect.get(t, k, r);
      },
    }),
  );
  const allowed = new Set<string>(reads);
  return [...read].filter((k) => !allowed.has(k)).sort();
}

/**
 * Every `memoSelector(` call site under src/ outside memo.ts, as `<file>:<n>` (its n-th call in the file):
 * the grep list the registry must match. A call this spelling misses (`memoSelector<...>(`, an alias) still
 * built its slot above, so the count below fails closed.
 */
const callSites = [...srcText]
  .filter(([f]) => f !== "state/memo.ts")
  .flatMap(([f, t]) => (t.match(/\bmemoSelector\(/g) ?? []).map((_, i) => `${f}:${i + 1}`));

/** A slot that declares reads: called with the probe's State, and what the result must show (so the probe reached the slot's computation). */
type Probe = { state: State; run: (slot: (...args: never[]) => unknown, s: State) => unknown; check: (v: unknown) => void };

/** One probe per slot that declares reads, keyed by the slot's name. */
const PROBES: Record<string, Probe> = {
  loadsSummaryOf: {
    state: loaded,
    run: (slot, s) => (slot as unknown as (s: State, r: ReturnType<typeof collectResolvedPatterns>) => unknown)(s, collectResolvedPatterns(s)),
    check: (v) => assert.ok((v as ReturnType<typeof loadsSummaryOf>).hasLoads, "the fixture has loads"),
  },
};

/** The registered slots that declare their reads. */
const declaring = fromSrc.flatMap((slot) => (slot.reads !== undefined ? [{ name: slot.name, reads: slot.reads, slot }] : []));

/** `import { memoSelector } from "<specifier>"`: the one import form the token rule below accepts, if the specifier resolves to memo.ts. */
const memoImport = /\bimport\s*\{\s*memoSelector\s*\}\s*from\s*(["'])([^"'\n]*)\1/g;

/**
 * Every `memoSelector` token under src/ outside memo.ts that is neither inside the one import of memo.ts
 * nor directly followed by `(`, as `<file>:<line>: <text>`. That closes the indirections the scans above
 * cannot see (#3313 review): a binding re-exported or copied (`export { memoSelector }`,
 * `const memo = memoSelector`), an alias, type arguments, and a specifier other than memo.ts
 * (`./memo.js`, a backtick dynamic import). A token in a comment is held to the same rule.
 */
function strayTokens(f: string, t: string): string[] {
  const imports = [...t.matchAll(memoImport)]
    .filter((m) => posix.normalize(posix.join(posix.dirname(f), m[2]!)) === "state/memo.ts")
    .map((m) => [m.index, m.index + m[0].length] as const);
  return [...t.matchAll(/\bmemoSelector\b/g)]
    .filter((m) => t[m.index + m[0].length] !== "(" && !imports.some(([a, b]) => a <= m.index && m.index < b))
    .map((m) => {
      const line = t.slice(0, m.index).split("\n").length;
      return `${f}:${line}: ${t.split("\n")[line - 1]!.trim()}`;
    });
}

test("outside memo.ts, every memoSelector token under src/ is the one import of memo.ts or a call", () => {
  const stray = [...srcText].filter(([f]) => f !== "state/memo.ts").flatMap(([f, t]) => strayTokens(f, t));
  assert.deepEqual(stray, [], `memoSelector tokens that neither import memo.ts nor call it, so the call-site count can miss their slots:\n${stray.join("\n")}`);
});

test("the token rule refuses each indirection the scans above miss, and passes the import and the call", () => {
  const ok = 'import { memoSelector } from "../memo.ts";\nconst a = memoSelector(\n  (s) => [s],\n);\n';
  assert.deepEqual(strayTokens("state/selectors/x.ts", ok), []);
  for (const bad of [
    "export const stateMemo = memoSelector;",
    "export { memoSelector };",
    'import { memoSelector } from "./memo.js";',
    'import { memoSelector } from "./other/memo.ts";',
    "const { memoSelector } = await import(`./memo.ts`);",
    'import { memoSelector as memo } from "./memo.ts";',
    "const s = memoSelector<[number], readonly [number], number>((x: number) => [x], ([x]) => x);",
    "// the slot memoSelector builds",
  ]) {
    assert.equal(strayTokens("state/x.ts", bad).length, 1, `refused: ${bad}`);
  }
});

test("the registry holds one slot per memoSelector call site under src/, exported or not", () => {
  // A memo.ts rename would leave the importer scan empty, and the load above would build no slot.
  assert.ok(memoImporters.length > 0, "the scan finds the src modules that import memo.ts");
  // A module that re-exports memo.ts would let its importers build slots without naming memo.ts, so none is loaded above.
  const reexporters = memoImporters.filter((f) => /\bexport\b[^;]*\bfrom\s*["'][^"'\n]*\/memo\.ts["']/.test(srcText.get(f)!));
  assert.deepEqual(reexporters, [], "a src module re-exports memo.ts: its importers escape the load above");
  assert.ok(callSites.length > 0, "the scan finds the call sites");
  assert.equal(fromSrc.length, callSites.length, `the src modules loaded here built ${fromSrc.length} slots on import; src/ has ${callSites.length} call sites: ${callSites.join(", ")}`);
});

test("every slot that declares reads, exported or not, reads only those parts of the State", () => {
  assert.equal(new Set(declaring.map((d) => d.name)).size, declaring.length, `two declaring slots share a name: ${declaring.map((d) => d.name).join(", ")}`);
  for (const name of Object.keys(PROBES)) assert.ok(declaring.some((d) => d.name === name), `the probe ${name} names no slot that declares reads`);
  for (const { name, reads, slot } of declaring) {
    for (const other of fromSrc) other.reset();
    const p = PROBES[name];
    if (!p) {
      // No probe: called with the fixture State alone, its key's reads still show which parts it lacks.
      const extra = undeclared(reads, (s) => {
        try {
          (slot as unknown as (s: State) => unknown)(s);
        } catch {
          // the parts read before the throw are what is reported
        }
      }, loaded);
      assert.fail(`${name} declares reads [${reads.join(", ")}] and has no probe in memo.test.ts; called with the fixture State alone it reads ${extra.join(", ") || "nothing"}${extra.length ? ", which its reads do not declare" : ""}`);
    }
    const extra = undeclared(reads, (s) => p.check(p.run(slot, s)), p.state);
    assert.deepEqual(extra, [], `${name} reads ${extra.join(", ")}, which its reads do not declare`);
  }
});

/** A state that exercises each selector the barrel exports with declared reads, called with the State alone, and what it must show. */
const BARREL_PROBES: Record<string, { state: State; check: (v: unknown) => void }> = {
  loadsSummaryOf: { state: loaded, check: (v) => assert.ok((v as ReturnType<typeof loadsSummaryOf>).hasLoads, "the fixture has loads") },
};

/** The selectors barrel's exports that declare their reads. */
const exported = Object.entries(selectors).flatMap(([name, v]) =>
  typeof v === "function" && "reads" in v && v.reads !== undefined ? [{ name, reads: v.reads as readonly (keyof State)[], entry: v as (s: State) => unknown }] : [],
);

test("every selector the barrel exports with reads, the public wrapper itself, reads only those parts of the State", () => {
  assert.deepEqual(exported.map((d) => d.name).sort(), Object.keys(BARREL_PROBES).sort(), "each declaring export has a probe here, and each probe a declaring export");
  for (const { name, reads, entry } of exported) {
    for (const slot of fromSrc) slot.reset();
    const p = BARREL_PROBES[name]!;
    const extra = undeclared(reads, (s) => p.check(entry(s)), p.state);
    assert.deepEqual(extra, [], `${name} reads ${extra.join(", ")}, which its reads do not declare`);
  }
});

test("a selector the barrel exports with reads carries a registered slot's reads, so the registry walk covers its slot", () => {
  for (const { name, reads } of exported) assert.ok(declaring.some((d) => d.reads === reads), `${name} declares reads no registered slot carries`);
});

test("the probe names a State part a selector reads but does not declare", () => {
  const reads: readonly (keyof State)[] = ["loads"];
  assert.deepEqual(
    undeclared(reads, (s) => [s.loads, s.ndm], loaded),
    ["ndm"],
  );
});

// -- activationNow / inactiveElements: one slot both `selected` variants share --------

/**
 * The staged fixture on results stage 0 (a `filtered` activation), with `sequence` and `mesh` behind
 * counting proxies: on the results phase only the memoised `fn`s read inside them (activationOf reads
 * the sequence's tables, the inactive mask the mesh's elements), so a call that reads them computed.
 */
async function countedStage() {
  const base = await stagedState();
  const at = reduce(base, { type: "setPhase", at: { kind: "results", stage: 0, step: 0 } });
  const reads = { sequence: 0, mesh: 0 };
  const s: State = {
    ...at,
    sequence: new Proxy(at.sequence, { get: (t, k, r) => (reads.sequence++, Reflect.get(t, k, r)) }),
    mesh: new Proxy(at.mesh!, { get: (t, k, r) => (reads.mesh++, Reflect.get(t, k, r)) }),
  };
  return { s, reads };
}

test("VR5-e: on a results phase activationNow(s) and activationNow(s, true) alternating compute once, and both return the one object", async () => {
  const { s, reads } = await countedStage();
  const computed: boolean[] = [];
  const values: unknown[] = [];
  for (const selected of [false, true, false, true, false, true]) {
    const before = reads.sequence;
    values.push(activationNow(s, selected));
    computed.push(reads.sequence > before);
  }
  assert.equal((values[0] as { activation: { state: string } }).activation.state, "filtered");
  assert.deepEqual(computed, [true, false, false, false, false, false], "one fn run in all: the variants share one slot");
  for (const [i, v] of values.entries()) assert.equal(v, values[0], `call ${i} returns the identical object`);
});

test("VR5-e: on a results phase inactiveElements(s) and inactiveElements(s, true) alternating build the mask once, and both return the one object", async () => {
  const { s, reads } = await countedStage();
  const computed: boolean[] = [];
  const masks: unknown[] = [];
  for (const selected of [false, true, false, true, false, true]) {
    const before = reads.mesh;
    masks.push(inactiveElements(s, selected));
    computed.push(reads.mesh > before);
  }
  assert.ok(masks[0], "stage 0 hides elements");
  assert.deepEqual(computed, [true, false, false, false, false, false], "one fn run in all: the variants share one slot");
  for (const [i, m] of masks.entries()) assert.equal(m, masks[0], `call ${i} returns the identical object`);
});
