// What one step costs the Vectors card, whose glyphs are one per node (#3459): counts of the work a large model pays per
// glyph, never a clock, and the kernel they rest on (`thinningLevels`) held to its definition, level by level.

import assert from "node:assert/strict";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import * as THREE from "three";
import { toLinear } from "../../src/renderer/colormapTexture.ts";
import { LAYER_SPECS } from "../../src/renderer/layers/registry.ts";
import { ARROW, ARROW_STRIDE, THIN_LEVELS, thinningLevels } from "../../src/state/loads.ts";
import { opened, withThemeTarget } from "../contour/harness.ts";
import { settle, viewportOver } from "./headless.ts";
import { rngOf } from "./moves.ts";

const fixture = (name: string) => fileURLToPath(new URL(`../../fixtures/${name}`, import.meta.url));

/** Records at `at` (3 per arrow) with the priorities `w`. */
function recordsOf(at: readonly number[], w: readonly number[]): Float32Array {
  const a = new Float32Array(w.length * ARROW_STRIDE);
  w.forEach((p, i) => {
    a.set(at.slice(3 * i, 3 * i + 3), i * ARROW_STRIDE);
    a[i * ARROW_STRIDE + ARROW.priority] = p;
  });
  return a;
}
const levelsOf = (a: Float32Array): number[] => Array.from({ length: a.length / ARROW_STRIDE }, (_, i) => a[i * ARROW_STRIDE + ARROW.level]!);

/** The definition: at each level, in priority order (ties in record order), an arrow stays when no arrow already kept there is closer than the level's distance. */
function byDefinition(a: Float32Array, radius: number): number[] {
  const n = a.length / ARROW_STRIDE, level = new Array<number>(n).fill(0);
  let alive = [...level.keys()].sort((i, j) => a[j * ARROW_STRIDE + ARROW.priority]! - a[i * ARROW_STRIDE + ARROW.priority]!);
  for (let k = 1; k <= THIN_LEVELS; k++) {
    const d = radius * 2 ** (k - THIN_LEVELS), kept: number[] = [];
    for (const i of alive) {
      const dist2 = (j: number) => [0, 1, 2].reduce((s, c) => s + (a[i * ARROW_STRIDE + c]! - a[j * ARROW_STRIDE + c]!) ** 2, 0);
      if (kept.some((j) => dist2(j) < d * d)) continue;
      kept.push(i);
      level[i] = k;
    }
    alive = kept;
  }
  return level;
}

test("thinningLevels is its definition: a grid with ties, a cloud, a line, coincident arrows, one far out, and priorities of 0, -0 and below", () => {
  const r = rngOf(3);
  const grid = Array.from({ length: 24 * 24 }, (_, i) => [(i % 24) / 24, Math.floor(i / 24) / 24, 0]).flat();
  const cloud = Array.from({ length: 3 * 400 }, () => 2 * r() - 1);
  const line = Array.from({ length: 300 }, (_, i) => [((i * 37) % 300) / 300, -0.5, 0.25]).flat();
  const cases: [string, number[], (i: number) => number][] = [
    ["grid", grid, (i) => ((i * 7) % 5) / 5],
    ["grid, one priority", grid, () => 1],
    ["cloud", cloud, () => r()],
    ["line", line, (i) => i / 300],
    ["coincident", [...grid.slice(0, 90), ...grid.slice(0, 90), 40, -40, 40], () => r()],
    ["priorities below 0", cloud, (i) => (i % 5) - 3],
    ["0 and -0", cloud, (i) => (i % 2 ? -0 : 0)],
  ];
  const seen = new Set<number>();
  for (const [what, at, w] of cases) {
    const a = recordsOf(at, Array.from({ length: at.length / 3 }, (_, i) => w(i))), want = byDefinition(a, 1);
    thinningLevels(a, 1);
    assert.deepEqual(levelsOf(a), want, what);
    for (const l of want) seen.add(l);
  }
  assert.ok(seen.size > THIN_LEVELS / 2, `the cases reach ${[...seen].sort((x, y) => x - y)}`);
});

test("#3459: the levels that keep every arrow are found at the cost of one, not one pass each", () => {
  // A mesh: nodes 1/16 of the radius apart, so levels 1 to 8 keep them all.
  const side = 24, n = side * side;
  const a = recordsOf(Array.from({ length: n }, (_, i) => [(i % side) / 16, Math.floor(i / side) / 16, 0]).flat(), new Array<number>(n).fill(1));
  let reads = 0;
  const counted = new Proxy(a, {
    get(t, k) {
      if (typeof k === "string" && Number(k) % ARROW_STRIDE === ARROW.tip) reads++;
      return Reflect.get(t, k, t) as unknown;
    },
  });
  thinningLevels(counted, 1);
  assert.equal(Math.min(...levelsOf(a)), 8);
  // 13.6 reads of each: the extent, one pass that keeps them all and the thinning above it. A pass for each of the eight reads 23.1.
  assert.ok(reads < 16 * n, `${(reads / n).toFixed(1)} reads of each arrow's place`);
});

test("#3459: a step writes the vectors' records without an array per glyph, and never collects the drawn nodes again", async () => {
  const h = withThemeTarget(await opened(fixture("contour_staged.h5"), fixture("contour_staged.results.h5")));
  const v = viewportOver(h);
  const spec = LAYER_SPECS.vectors as { sync: (...a: unknown[]) => void }, sync = spec.sync;
  const own = { push: Array.prototype.push, add: Set.prototype.add };
  let pushed = 0, added = 0, syncs = 0;
  spec.sync = (...a) => {
    syncs++;
    Array.prototype.push = function (this: unknown[], ...x: unknown[]) {
      pushed++;
      return own.push.apply(this, x);
    };
    Set.prototype.add = function (this: Set<unknown>, x: unknown) {
      added++;
      return own.add.call(this, x);
    };
    try {
      sync(...a);
    } finally {
      Array.prototype.push = own.push;
      Set.prototype.add = own.add;
    }
  };
  try {
    for (const e of [{ type: "setPhase", at: { kind: "results", stage: 0, step: 0 } }, { type: "setDeform", on: true }, { type: "setVectors", on: true, colorBy: "magnitude" }] as const) h.store.dispatch(e);
    await settle(h, v.viewport, "the setup");
    const steps = h.store.get().results!.stages[0]!.time.length;
    assert.ok(steps >= 2);
    const glyphs = () => (v.viewport.vectors.lines.geometry as THREE.InstancedBufferGeometry).instanceCount;
    pushed = added = syncs = 0;
    for (let step = 1; step < steps; step++) {
      h.store.dispatch({ type: "setResultStep", step });
      await settle(h, v.viewport, `step ${step}`);
    }
    assert.ok(syncs >= steps - 1 && glyphs() > 100, `${syncs} syncs, ${glyphs()} glyphs`);
    assert.ok(pushed < glyphs(), `${pushed} pushes in ${syncs} syncs of ${glyphs()} glyphs`);
    assert.equal(added, 0, "nodes put in a set");
    // Each glyph's colour is its record's, converted: the colours vary, so a run's shared conversion cannot stand for them all.
    const g = v.viewport.vectors.lines.geometry, colour = g.getAttribute("color"), records = (g.getAttribute("aTip") as THREE.InterleavedBufferAttribute).data.array;
    const seen = new Set<number>();
    for (let i = 0; i < glyphs(); i++)
      for (let c = 0; c < 3; c++) {
        assert.equal(colour.getComponent(i, c), Math.fround(toLinear(records[i * ARROW_STRIDE + ARROW.rgb + c]!)), `glyph ${i}, channel ${c}`);
        seen.add(colour.getComponent(i, c));
      }
    assert.ok(seen.size > 3);
  } finally {
    spec.sync = sync;
    v.dispose();
    h.effects.dispose();
    h.host.close();
  }
});
