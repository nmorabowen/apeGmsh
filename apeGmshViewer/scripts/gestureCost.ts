// ADR 0145 S7a's performance gate: what the viewport costs per gesture (scrub, play, orbit, a deform-scale drag), on a
// real `Viewport` in Node (test/contract/headless.ts: no WebGL, so it is the CPU of the sync pass and of `renderNow`,
// not the GPU's). It drives the same viewport the app runs, over the committed fixtures, and compares with the
// committed baseline (scripts/gesture-baseline.json): a gesture slower than its baseline by more than the noise band
// fails.
//
//   node scripts/gestureCost.ts                 measure and print, compare with the baseline (exit 1 when slower)
//   node scripts/gestureCost.ts --write         measure (5 runs) and write the baseline (a maintainer step: it is the gate)
//   node scripts/gestureCost.ts --runs=<n>      passes to take the median over (default 3)
//   node scripts/gestureCost.ts --model=<model.h5> --results=<results>   one more set, printed only (a real model)
//
// What is timed: the viewport's own work, `onState` (every sync pass, with its digest) plus `renderNow`, summed over a
// gesture; the reads of the step (the loader's) are not the viewport's and are left out. Each gesture is repeated
// `REPS` times and the fastest kept (the least disturbed by other load); over `--runs` whole passes, the median. A cost is normalised by the time of a fixed CPU workload measured in the same run
// (`calibrate`), so a faster or slower machine moves both: the gate compares normalised costs.

import { readFileSync, writeFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import * as THREE from "three";
import { LAYER_SPECS } from "../src/renderer/layers/registry.ts";
import { SceneDigest } from "../src/renderer/sceneDigest.ts";
import type { Event } from "../src/state/types.ts";
import { opened, tick, withThemeTarget } from "../test/contour/harness.ts";
import { sceneOf, settle, viewportOver } from "../test/contract/headless.ts";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const BASELINE = join(root, "scripts", "gesture-baseline.json");
const fixture = (n: string) => join(root, "fixtures", n);

/** The largest committed sets with results, one per kind of model (frames and hinges, shells, solids). */
const FIXTURES: [string, string][] = [
  ["ladruno_hinges3d.h5", "ladruno_hinges3d.ladruno"],
  ["ladruno_shells3d.h5", "ladruno_shells3d.ladruno"],
  ["contour_staged.h5", "contour_staged.results.h5"],
];
const GESTURES = ["scrub", "play", "orbit", "scale"] as const;
type Gesture = (typeof GESTURES)[number];
const REPS = 15;

/** Every registered card on, the deformed shape and its ghost, a section plane: the scene each gesture runs over. */
const SETUP: Event[] = [
  ...Object.values(LAYER_SPECS).flatMap((spec): Event[] => (spec.card ? [{ type: spec.card, on: true } as Event] : [])),
  { type: "setDeform", on: true },
  { type: "setReferenceGhost", on: true },
  { type: "addClipPlane", normal: [1, 0, 0] },
  { type: "setClipOffset", id: "plane-1", offset: 0.5 },
  { type: "setPhase", at: { kind: "results", stage: 0, step: 0 } },
];

/** A fixed CPU workload (ms, the fastest of 7): float math and allocation, as a sync pass does. */
function calibrate(): number {
  const runs: number[] = [];
  for (let r = 0; r < 7; r++) {
    const t = performance.now();
    let acc = 0;
    const a = new Float32Array(1 << 16);
    for (let k = 0; k < 60; k++) {
      for (let i = 0; i < a.length; i++) a[i] = Math.sin(i * 0.001 + k) * 0.5 + (a[i]! * 0.25);
      const m = new Map<number, number>();
      for (let i = 0; i < 2000; i++) m.set(i, a[i]!);
      for (const v of m.values()) acc += v;
    }
    if (acc === Infinity) throw new Error("unreachable");
    runs.push(performance.now() - t);
  }
  return Math.min(...runs);
}

const median = (xs: number[]): number => {
  const s = [...xs].sort((a, b) => a - b);
  return s.length % 2 ? s[(s.length - 1) / 2]! : (s[s.length / 2 - 1]! + s[s.length / 2]!) / 2;
};

interface Measured {
  /** the fastest viewport ms per gesture over the reps: the least disturbed by the machine's other load */
  ms: Record<Gesture, number>;
  /** one walk of the scene digest over the set-up scene, the fastest of 20 (ADR 0145: under 1 ms at 130k cells) */
  digestMs: number;
  /** the scene's objects and the mesh's elements, for the digest's scale */
  objects: number;
  cells: number;
}

async function measureSet(model: string, results: string): Promise<Measured> {
  const h = withThemeTarget(await opened(model, results));
  const v = viewportOver(h);
  const vp = v.viewport as unknown as { onState(s: unknown, p: unknown): void; renderNow(): void };
  let spent = 0;
  const onState = vp.onState.bind(v.viewport);
  vp.onState = (s, p) => {
    const t = performance.now();
    try {
      onState(s, p);
    } finally {
      spent += performance.now() - t;
    }
  };
  const renderNow = vp.renderNow.bind(v.viewport);
  vp.renderNow = () => {
    const t = performance.now();
    try {
      renderNow();
    } finally {
      spent += performance.now() - t;
    }
  };
  try {
    for (const e of SETUP) h.store.dispatch(e);
    await settle(h, v.viewport, "the setup", () => v.frames.flush());
    v.frames.flush();
    const s0 = h.store.get();
    const steps = s0.results!.stages[0]!.time.length;
    const scale0 = s0.deform.scale;
    const pivot = new THREE.Vector3(...(s0.mesh!.center as [number, number, number]));
    let step = 0;
    /** Run `go` to its settled end with the frames drawn; the viewport ms it cost. */
    const timed = async (what: string, go: () => void): Promise<number> => {
      spent = 0;
      go();
      v.frames.flush();
      await settle(h, v.viewport, what, () => v.frames.flush());
      await tick();
      v.frames.flush();
      return spent;
    };
    const runs: Record<Gesture, number[]> = { scrub: [], play: [], orbit: [], scale: [] };
    for (let rep = 0; rep < REPS + 2; rep++) {
      const keep = rep >= 2; // two warm-up rounds
      const scrub = await timed("scrub", () => h.store.dispatch({ type: "setResultStep", step: (step = (step + 1) % steps) }));
      let play = 0;
      for (let k = 0; k < Math.min(steps, 6); k++) play += await timed("play", () => h.store.dispatch({ type: "setResultStep", step: (step = (step + 1) % steps) }));
      const orbit = await timed("orbit", () => {
        for (let i = 0; i < 60; i++) {
          v.viewport.nav.orbit(pivot, 0.01, 0.001);
          v.frames.flush();
        }
      });
      let scale = 0;
      for (const k of [1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.3, 1.0]) scale += await timed("scale", () => h.store.dispatch({ type: "setDeformScale", scale: scale0 * k }));
      if (keep) {
        runs.scrub.push(scrub);
        runs.play.push(play);
        runs.orbit.push(orbit);
        runs.scale.push(scale);
      }
    }
    const scene = sceneOf(v.viewport);
    const digests = new SceneDigest();
    const walks: number[] = [];
    for (let i = 0; i < 20; i++) {
      const t = performance.now();
      digests.of(scene);
      walks.push(performance.now() - t);
    }
    let objects = 0;
    scene.traverse(() => void objects++);
    return {
      ms: { scrub: Math.min(...runs.scrub), play: Math.min(...runs.play), orbit: Math.min(...runs.orbit), scale: Math.min(...runs.scale) },
      digestMs: Math.min(...walks),
      objects,
      cells: h.store.get().mesh?.elements.length ?? 0,
    };
  } finally {
    v.dispose();
    h.effects.dispose();
    h.host.close();
  }
}

interface Baseline {
  comment: string;
  commit: string;
  /** the allowed slowdown, relative: a gesture fails when its normalised cost exceeds the baseline's by more */
  noise: number;
  calibrationMs: number;
  /** per set and gesture: viewport ms / calibration ms */
  cost: Record<string, Record<Gesture, number>>;
}

const argv = process.argv.slice(2);
const flag = (n: string) => argv.find((a) => a.startsWith(`--${n}=`))?.slice(n.length + 3);
const write = argv.includes("--write");
/** Whole passes over every set: the median of each normalised cost is kept (one process's JIT and GC vary). */
const RUNS = Number(flag("runs") ?? (write ? 5 : 3));
const calib0 = calibrate();
const sets: [string, string, string][] = FIXTURES.map(([m, r]) => [r, fixture(m), fixture(r)]);
const extraModel = flag("model"), extraResults = flag("results");
if (extraModel && extraResults) sets.push([`(extra) ${extraResults.split(/[\\/]/).pop()}`, extraModel, extraResults]);
const passes: Record<string, Record<Gesture, number[]>> = {};
// One untimed pass first: the process's first pass over the sets is slower (the JIT), whichever set comes first.
for (const [, m, r] of sets) await measureSet(m, r);
for (let run = 0; run < RUNS; run++) {
  for (const [name, m, r] of sets) {
    const got = await measureSet(m, r);
    const calib = calibrate();
    const row = (passes[name] ??= { scrub: [], play: [], orbit: [], scale: [] });
    for (const g of GESTURES) row[g].push(got.ms[g] / calib);
    console.log(`run ${run + 1}, ${name}: ${GESTURES.map((g) => `${g} ${got.ms[g].toFixed(2)} ms (${(got.ms[g] / calib).toFixed(3)})`).join(", ")}; calibration ${calib.toFixed(2)} ms; digest ${got.digestMs.toFixed(3)} ms over ${got.objects} objects, ${got.cells} cells`);
  }
}
const cost: Baseline["cost"] = Object.fromEntries(Object.entries(passes).map(([name, row]) => [name, Object.fromEntries(GESTURES.map((g) => [g, median(row[g])])) as Record<Gesture, number>]));
for (const [name, row] of Object.entries(passes)) {
  console.log(`${name}, spread over ${RUNS} runs (max / min): ${GESTURES.map((g) => `${g} ${(Math.max(...row[g]) / Math.min(...row[g])).toFixed(2)}`).join(", ")}`);
}

if (write) {
  const prior = JSON.parse(readFileSync(BASELINE, "utf8")) as Baseline;
  const out: Baseline = { ...prior, calibrationMs: calib0, cost: Object.fromEntries(Object.entries(cost).filter(([k]) => !k.startsWith("(extra)"))) };
  writeFileSync(BASELINE, `${JSON.stringify(out, null, 2)}\n`);
  console.log(`wrote ${BASELINE}`);
} else {
  const b = JSON.parse(readFileSync(BASELINE, "utf8")) as Baseline;
  const slower: string[] = [];
  for (const [name, row] of Object.entries(b.cost)) {
    const now = cost[name];
    if (!now) throw new Error(`gestureCost: the baseline names ${name}, which this run did not measure`);
    for (const g of GESTURES) {
      const ratio = now[g] / row[g];
      const line = `${name} ${g}: ${ratio.toFixed(3)} x the baseline (allowed ${(1 + b.noise).toFixed(2)})`;
      console.log(line);
      if (ratio > 1 + b.noise) slower.push(line);
    }
  }
  if (slower.length) {
    console.error(`slower than the baseline (${b.commit}) beyond its noise band:\n${slower.join("\n")}`);
    process.exit(1);
  }
}
