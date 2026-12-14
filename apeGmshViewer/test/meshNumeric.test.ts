// VR5-d2 (#3297): the one sorted-array search in src/mesh/numeric.ts, which the
// eight hand-rolled binary searches became. The oracle is a linear scan over
// random sorted arrays (repeats, empty, NaN, ±0, ±Infinity), and the two loop
// shapes the copies had, kept here verbatim, asked of arbitrary predicates:
// partitionPoint must probe as they did, so a caller gets its old answer even
// on an input no order sorts.

import assert from "node:assert/strict";
import { test } from "node:test";
import { indexOfSorted, lowerBound, partitionPoint, upperBound } from "../src/mesh/numeric.ts";
import { runOfTag } from "../src/model/tagRuns.ts";
import type { DeclTagRun } from "../src/model/types.ts";
import { ParticleContractError, registryRows } from "../src/reader/ladrunoParticles.ts";
import { evaluateTimeSeries } from "../src/state/timeSeries.ts";
import type { DefObject } from "../src/state/types.ts";

/** A deterministic generator, so a failure names a reproducible array. */
function rng(seed: number): () => number {
  let x = seed >>> 0 || 1;
  return () => {
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    return (x >>> 0) / 2 ** 32;
  };
}

const SPECIAL = [Number.NaN, 0, -0, Infinity, -Infinity];

/** A sorted typed array as the readers build one (`Float64Array#sort`: NaN last, -0 before 0), with repeats. */
function sortedArray(r: () => number, n: number): Float64Array {
  return Float64Array.from({ length: n }, () => (r() < 0.1 ? SPECIAL[Math.floor(r() * SPECIAL.length)]! : Math.floor(r() * 12) - 3)).sort();
}

const probesOf = (a: ArrayLike<number>): number[] => [...Array.from(a), ...SPECIAL, -10, 20, 0.5, 2.5];

// The scans: the first index where the predicate fails, or the length.
const scanLower = (a: ArrayLike<number>, v: number): number => {
  let i = 0;
  while (i < a.length && a[i]! < v) i++;
  return i;
};
const scanUpper = (a: ArrayLike<number>, v: number): number => {
  let i = 0;
  while (i < a.length && a[i]! <= v) i++;
  return i;
};

test("#3297: lowerBound, upperBound and indexOfSorted answer as a linear scan, on sorted arrays with repeats, NaN and ±0", () => {
  for (let seed = 1; seed <= 400; seed++) {
    const r = rng(seed);
    const a = sortedArray(r, seed % 20 === 0 ? seed % 40 === 0 ? 0 : 1 : Math.floor(r() * 30));
    for (const v of probesOf(a)) {
      const at = `seed ${seed}: [${Array.from(a).join(", ")}] at ${Object.is(v, -0) ? "-0" : v}`;
      assert.equal(lowerBound(a, v), scanLower(a, v), `lowerBound ${at}`);
      assert.equal(upperBound(a, v), scanUpper(a, v), `upperBound ${at}`);
      // indexOf compares with ===, as indexOfSorted does, and returns the first match.
      assert.equal(indexOfSorted(a, v), Array.prototype.indexOf.call(a, v), `indexOfSorted ${at}`);
    }
  }
  // A plain number[] is searched the same way (timeSeries' -time vector).
  assert.equal(lowerBound([0, 1, 1, 2], 1), 1);
  assert.equal(upperBound([0, 1, 1, 2], 1), 3);
});

test("#3297: partitionPoint finds the boundary of every prefix predicate, probing only inside [0, n)", () => {
  for (let n = 0; n <= 40; n++) {
    for (let k = 0; k <= n; k++) {
      const probed: number[] = [];
      const got = partitionPoint(n, (i) => {
        probed.push(i);
        return i < k;
      });
      assert.equal(got, k, `n ${n}, boundary ${k}`);
      assert.ok(probed.every((i) => Number.isInteger(i) && i >= 0 && i < n), `n ${n}, boundary ${k}: probed ${probed.join(", ")}`);
      assert.ok(probed.length <= Math.ceil(Math.log2(n + 1)), `n ${n}: ${probed.length} probes`);
    }
  }
});

test("#3297: the midpoint stays non-negative past 2^30 (>>> 1; four of the copies used >> 1)", () => {
  for (const k of [2 ** 30 + 7, 2 ** 31 - 3, 2 ** 31]) {
    const probed: number[] = [];
    const got = partitionPoint(2 ** 31, (i) => {
      probed.push(i);
      // `>> 1` wraps the midpoint negative here and never ends: refuse rather than hang the run.
      if (probed.length > 40) throw new Error(`no answer after 40 probes: ${probed.slice(-4).join(", ")}`);
      return i < k;
    });
    assert.equal(got, k);
    assert.ok(probed.every((i) => i >= 0 && i < 2 ** 31), `probed ${probed.join(", ")}`);
  }
});

// The two loop shapes the copies had, verbatim but for `>> 1`, over a predicate.
/** field.ts::search, ladrunoParticles.ts::registryRows, workspace.ts::lowerBound/upperBound, timeSeries.ts (half-open). */
function halfOpenBefore(n: number, before: (i: number) => boolean): number {
  let lo = 0;
  let hi = n;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (before(mid)) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}
/** tagRuns.ts::runOfTag (closed): the last index the predicate holds at, or -1. */
function closedLast(n: number, holds: (i: number) => boolean): number {
  let lo = 0, hi = n - 1, i = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (holds(mid)) {
      i = mid;
      lo = mid + 1;
    } else hi = mid - 1;
  }
  return i;
}

test("#3297: on any predicate, sorted or not, partitionPoint is the half-open loop, and counted from the end it is runOfTag's closed loop", () => {
  for (let seed = 1; seed <= 2000; seed++) {
    const r = rng(seed);
    const n = Math.floor(r() * 33);
    const bits = Array.from({ length: n }, () => r() < 0.5); // no order: what a NaN in the data makes of a comparison
    const p = (i: number) => bits[i]!;
    assert.equal(partitionPoint(n, p), halfOpenBefore(n, p), `seed ${seed}: half-open`);
    assert.equal(n - 1 - partitionPoint(n, (j) => !p(n - 1 - j)), closedLast(n, p), `seed ${seed}: closed`);
  }
});

test("#3297: the exact-find copies (ladrunoChecks holds, ladrunoLocalAxes rowOf) answer as indexOfSorted on the ascending, repeat-free arrays every caller passes", () => {
  // Their closed loop: the index of a match, or -1.
  const closedFind = (a: Float64Array, n: number): number => {
    let [lo, hi] = [0, a.length - 1];
    while (lo <= hi) {
      const mid = (lo + hi) >>> 1;
      if (a[mid] === n) return mid;
      if (a[mid]! < n) lo = mid + 1;
      else hi = mid - 1;
    }
    return -1;
  };
  for (let seed = 1; seed <= 400; seed++) {
    const r = rng(seed);
    // sortedUniqueIds' shape: sorted, each repeat dropped by !==, so NaNs stay (at the end) and -0 absorbs 0.
    const s = sortedArray(r, Math.floor(r() * 30));
    const a = s.filter((v, i) => i === 0 || v !== s[i - 1]);
    for (const v of probesOf(a)) assert.equal(indexOfSorted(a, v), closedFind(a, v), `seed ${seed}: [${Array.from(a).join(", ")}] at ${v}`);
  }
});

test("#3297 damage cases: empty, out of range, repeats, NaN and ±0", () => {
  const none = new Float64Array(0);
  assert.equal(lowerBound(none, 1), 0);
  assert.equal(upperBound(none, 1), 0);
  assert.equal(indexOfSorted(none, 1), -1);
  assert.equal(partitionPoint(0, () => assert.fail("no probe of an empty range")), 0);

  const a = Float64Array.of(1, 2, 2, 2, 5);
  assert.deepEqual([lowerBound(a, 0), upperBound(a, 0), indexOfSorted(a, 0)], [0, 0, -1], "below the first");
  assert.deepEqual([lowerBound(a, 9), upperBound(a, 9), indexOfSorted(a, 9)], [5, 5, -1], "above the last");
  assert.deepEqual([lowerBound(a, 2), upperBound(a, 2), indexOfSorted(a, 2)], [1, 4, 1], "repeats: the first equal, one past the last");
  assert.deepEqual([lowerBound(a, 3), upperBound(a, 3), indexOfSorted(a, 3)], [4, 4, -1], "between two values");

  // NaN: no comparison holds, so a NaN probe is below everything and found nowhere; NaN elements sort last.
  assert.deepEqual([lowerBound(a, Number.NaN), upperBound(a, Number.NaN), indexOfSorted(a, Number.NaN)], [0, 0, -1]);
  const tail = Float64Array.of(1, 2, Number.NaN, Number.NaN);
  assert.deepEqual([lowerBound(tail, 3), upperBound(tail, 2), indexOfSorted(tail, 2), indexOfSorted(tail, Number.NaN)], [2, 2, 1, -1]);

  // ±0 compare equal (===, <), as the copies compared them.
  const zeros = Float64Array.of(-1, -0, 0, 1);
  assert.deepEqual([lowerBound(zeros, 0), upperBound(zeros, -0), indexOfSorted(zeros, 0), indexOfSorted(zeros, -0)], [1, 3, 1, 1]);
  assert.equal(indexOfSorted(Float64Array.of(0), -0), 0);
});

test("#3297 damage cases: runOfTag keeps undefined on no run, the first-listed of overlapping runs, and its old answer on a NaN `first`", () => {
  const run = (kind: string, first: number, count: number, decl: number): DeclTagRun => ({ kind, first, count, decl });
  assert.equal(runOfTag([], "node", 1), undefined, "an empty table");
  const tags = [run("node", 10, 5, 0), run("node", 12, 5, 1), run("element", 1, 3, 2)];
  assert.equal(runOfTag(tags, "node", 13), tags[0], "of overlapping runs, the one listed first");
  assert.equal(runOfTag(tags, "node", 16), tags[1]);
  assert.equal(runOfTag(tags, "node", 9), undefined, "below the first run");
  assert.equal(runOfTag(tags, "node", 17), undefined, "past the last run");
  assert.equal(runOfTag(tags, "node", Number.NaN), undefined, "a NaN tag");
  assert.equal(runOfTag(tags, "material", 1), undefined, "a kind with no runs");
  // A malformed table (a float `first` column holding NaN) sorts in no order. The closed-interval search
  // this replaced found run 0 for tag 15 here; a front-first partitionPoint finds nothing. Pinned (#3297).
  const nanFirst = [run("node", 14, 4, 0), run("element", -Infinity, 1, 0), run("element", 37, 4, 0), run("node", Number.NaN, 2, 0), run("node", 26, 4, 0), run("node", 13, 4, 0)];
  assert.equal(runOfTag(nanFirst, "node", 15), nanFirst[0]);
});

test("#3297 damage cases: a Path time on a point takes the first point with it; an absent particle id is still refused C2-ID", () => {
  const path = (params: (string | number)[]): DefObject => ({ path: "/opensees/time_series/Path_1", groupName: "Path_1", type: "Path", tag: 1, params, attrs: {}, tables: {} });
  const step = path(["-values", 0, 0, 1, 1, "-time", 0, 1, 1, 2]);
  assert.deepEqual(evaluateTimeSeries(step, 1), { ok: true, factor: 0 }, "at the repeated time: the first point (OpenSees)");
  assert.deepEqual(evaluateTimeSeries(step, 1.5), { ok: true, factor: 1 });
  assert.deepEqual(evaluateTimeSeries(path(["-values", 3, 7, "-time", 1, 2]), 1), { ok: true, factor: 3 }, "at the first point");

  const registry = Float64Array.of(4, 7, 9);
  assert.deepEqual(Array.from(registryRows(registry, Float64Array.of(9, 4, 7), "w")), [2, 0, 1]);
  for (const id of [8, 1, 10, Number.NaN]) {
    assert.throws(
      () => registryRows(registry, Float64Array.of(id), "w"),
      (e: unknown) => e instanceof ParticleContractError && e.code === "C2-ID" && e.message === `w: particle ${id} is not in the stage registry (C2-ID)`,
    );
  }
});
