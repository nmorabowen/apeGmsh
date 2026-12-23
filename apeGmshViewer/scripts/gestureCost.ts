// ADR 0145 S7a's performance gate: what the viewport costs per gesture (scrub, play, orbit, a deform-scale drag), as an
// interleaved A/B of two trees in one process. The base tree (a checkout of the base commit's apeGmshViewer, with its
// own node_modules) and this tree each drive a real `Viewport` in Node (test/contract/headless.ts: no WebGL, so it is the
// CPU of the sync pass and of `renderNow`, not the GPU's) over the same fixture files, and the gestures alternate
// between the two: base then head, head then base, ... So both sides see the same machine load, JIT and GC, and the
// gate compares them, not a number measured at another time.
//
//   node scripts/gestureCost.ts --base=<tree>             the A/B over the committed fixtures; exit 1 when a gesture of
//                                                         this tree is slower than the base's beyond the noise band
//   node scripts/gestureCost.ts --base=<tree> --pairs=<n> pairs per gesture (default 15, at least 5)
//   node scripts/gestureCost.ts --base=<tree> --fixture=<results file name>   one gated fixture only
//   node scripts/gestureCost.ts --base=<tree> --model=<model.h5> --results=<results>
//                                                         one more set, A/B'd and printed, not gated (a real model)
//
// `<tree>` is the base's apeGmshViewer directory, or the repository checkout holding it; `npm ci` must have run there.
//
// What is timed: the viewport's own work, `onState` (every sync pass) plus `renderNow`, summed over a gesture; the
// reads of the step (the loader's) are not the viewport's and are left out. A sample is the fastest of `BLOCK` runs of
// the gesture in a row (the least disturbed of them); a pair is one sample of each tree, in alternating order. The
// gate reads, per set and gesture, the median of the pairs' ratios (head / base) and prints their spread (min, max). Each
// set runs two rounds, the base's viewport opened first in one and the head's in the other (see `round`), pooled.
// The digest walk (ADR 0145: under 1 ms at 130k cells) is printed for a tree that has `src/renderer/sceneDigest.ts`.
//
// A slice that gives a layer a card makes head and base run different setups: the setup below switches on every card of
// each tree's own LAYER_SPECS, so a head layer with a card draws in head and not in base. Compare such a slice with a setup
// both trees share (a local `{ type: <card>, on: true }` for the base too), as S8b's review did for the node markers.
//
// What it cannot see: the GPU (headless, no WebGL); garbage collection and allocation the fastest of a block leaves
// out; a per-vertex cost under 10% of a gesture's per-vertex work (a planted 20x scan in deform `regather` read
// 1.03 on contour_dense and contour_staged alike, every round: the ratio does not grow with the mesh, so a larger set
// would not catch it; a steady shift of the medians and pair ranges is the sign); and what only a real model's size
// shows (`--model=` prints one, ungated).

import { existsSync } from "node:fs";
import { join, dirname, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import type { Event } from "../src/state/types.ts";

/** The allowed slowdown: a gesture fails when the median of its pairs' ratios exceeds 1 + NOISE (see the A/A runs). */
const NOISE = 0.1;
const GESTURES = ["scrub", "play", "orbit", "scale"] as const;
type Gesture = (typeof GESTURES)[number];
/** runs of a gesture in a row per sample, and warm-up rounds per tree before the pairs */
const BLOCK = 5;
const WARMUP = 2;

const head = join(dirname(fileURLToPath(import.meta.url)), "..");
const fixture = (n: string) => join(head, "fixtures", n);
/** The largest committed sets with results, one per kind of model (frames and hinges, shells, solids). */
const FIXTURES: [string, string][] = [
  ["ladruno_hinges3d.h5", "ladruno_hinges3d.ladruno"],
  ["ladruno_shells3d.h5", "ladruno_shells3d.ladruno"],
  ["contour_staged.h5", "contour_staged.results.h5"],
  // Thousands of tets (5875 tets, 1669 nodes; the stat counts 2254 drawn cells): the per-vertex work dominates here.
  ["contour_dense.h5", "contour_dense.results.h5"],
];

/** What the bench uses of a tree; its modules are the tree's own (its three, its Viewport). */
interface Tree {
  readonly label: string;
  readonly LAYER_SPECS: typeof import("../src/renderer/layers/registry.ts").LAYER_SPECS;
  readonly harness: typeof import("../test/contour/harness.ts");
  readonly headless: typeof import("../test/contract/headless.ts");
  /** null in a tree before ADR 0145 S7a, which has no digest */
  readonly SceneDigest: typeof import("../src/renderer/sceneDigest.ts").SceneDigest | null;
}

async function loadTree(label: string, dir: string): Promise<Tree> {
  const at = existsSync(join(dir, "src", "renderer", "viewport.ts")) ? dir : join(dir, "apeGmshViewer");
  if (!existsSync(join(at, "src", "renderer", "viewport.ts"))) throw new Error(`gestureCost: ${dir} holds no apeGmshViewer tree (no src/renderer/viewport.ts)`);
  if (!existsSync(join(at, "node_modules", "three"))) throw new Error(`gestureCost: ${at} has no node_modules/three: run npm ci there`);
  const mod = (p: string) => import(pathToFileURL(join(at, p)).href);
  const digest = join("src", "renderer", "sceneDigest.ts");
  return {
    label,
    LAYER_SPECS: (await mod("src/renderer/layers/registry.ts")).LAYER_SPECS,
    harness: await mod("test/contour/harness.ts"),
    headless: await mod("test/contract/headless.ts"),
    SceneDigest: existsSync(join(at, digest)) ? (await mod(digest)).SceneDigest : null,
  };
}

const median = (xs: readonly number[]): number => {
  const s = [...xs].sort((a, b) => a - b);
  return s.length % 2 ? s[(s.length - 1) / 2]! : (s[s.length / 2 - 1]! + s[s.length / 2]!) / 2;
};

/** One tree's viewport over one set, set up with every card on, the deformed shape and its ghost, a section plane. */
interface Bench {
  /** the viewport ms of one run of `g` */
  run(g: Gesture): Promise<number>;
  /** the fastest of 20 digest walks over the set-up scene (ms), or null without a digest */
  digestMs(): number | null;
  readonly objects: number;
  readonly cells: number;
  close(): void;
}

async function benchOf(t: Tree, model: string, results: string): Promise<Bench> {
  const h = t.harness.withThemeTarget(await t.harness.opened(model, results));
  const v = t.headless.viewportOver(h);
  const vp = v.viewport as unknown as { onState(s: unknown, p: unknown): void; renderNow(): void };
  let spent = 0;
  for (const k of ["onState", "renderNow"] as const) {
    const own = (vp[k] as (...a: unknown[]) => void).bind(v.viewport);
    (vp as unknown as Record<string, unknown>)[k] = (...a: unknown[]) => {
      const t0 = performance.now();
      try {
        own(...a);
      } finally {
        spent += performance.now() - t0;
      }
    };
  }
  const setup: Event[] = [
    ...Object.values(t.LAYER_SPECS).flatMap((spec): Event[] => (spec.card ? [{ type: spec.card, on: true } as Event] : [])),
    { type: "setDeform", on: true },
    { type: "setReferenceGhost", on: true },
    { type: "addClipPlane", normal: [1, 0, 0] },
    { type: "setClipOffset", id: "plane-1", offset: 0.5 },
    { type: "setPhase", at: { kind: "results", stage: 0, step: 0 } },
  ];
  for (const e of setup) h.store.dispatch(e);
  await t.headless.settle(h, v.viewport, `${t.label}: the setup`, () => v.frames.flush());
  v.frames.flush();
  const s0 = h.store.get();
  const steps = s0.results!.stages[0]!.time.length;
  const scale0 = s0.deform.scale;
  const scene = t.headless.sceneOf(v.viewport);
  // The tree's own three's Vector3 (the scene's position is one): each tree loads its own three.
  const pivot = scene.position.clone().set(...(s0.mesh!.center as [number, number, number]));
  let step = 0;
  /** Run `go` to its settled end with the frames drawn; the viewport ms it cost. */
  const timed = async (what: string, go: () => void): Promise<number> => {
    spent = 0;
    go();
    v.frames.flush();
    await t.headless.settle(h, v.viewport, `${t.label}: ${what}`, () => v.frames.flush());
    await t.harness.tick();
    v.frames.flush();
    return spent;
  };
  const next = () => h.store.dispatch({ type: "setResultStep", step: (step = (step + 1) % steps) });
  const gestures: Record<Gesture, () => Promise<number>> = {
    scrub: () => timed("scrub", next),
    play: async () => {
      let ms = 0;
      for (let k = 0; k < Math.min(steps, 6); k++) ms += await timed("play", next);
      return ms;
    },
    orbit: () =>
      timed("orbit", () => {
        for (let i = 0; i < 60; i++) {
          v.viewport.nav.orbit(pivot, 0.01, 0.001);
          v.frames.flush();
        }
      }),
    scale: async () => {
      let ms = 0;
      for (const k of [1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.3, 1.0]) ms += await timed("scale", () => h.store.dispatch({ type: "setDeformScale", scale: scale0 * k }));
      return ms;
    },
  };
  let objects = 0;
  scene.traverse(() => void objects++);
  return {
    run: (g) => gestures[g](),
    digestMs: () => {
      if (!t.SceneDigest) return null;
      const d = new t.SceneDigest();
      let best = Infinity;
      for (let i = 0; i < 20; i++) {
        const t0 = performance.now();
        d.of(scene);
        best = Math.min(best, performance.now() - t0);
      }
      return best;
    },
    objects,
    cells: s0.mesh?.elements.length ?? 0,
    close: () => {
      v.dispose();
      h.effects.dispose();
      h.host.close();
    },
  };
}

/** The fastest of BLOCK runs of `g` in a row. */
async function sample(b: Bench, g: Gesture): Promise<number> {
  let best = Infinity;
  for (let i = 0; i < BLOCK; i++) best = Math.min(best, await b.run(g));
  return best;
}

interface Row {
  base: number[];
  head: number[];
  ratio: number[];
}

/**
 * One round over one set: per gesture, `pairs` samples of each tree, the order alternating from pair to pair. `headFirst`
 * opens the head's viewport first: two viewports alive in one process are not alike (an A/A round measured the one opened
 * second up to 17% slower in every pair), so the rounds swap which one that is.
 */
async function round(base: Tree, here: Tree, model: string, results: string, pairs: number, headFirst: boolean): Promise<{ rows: Record<Gesture, Row>; info: string }> {
  let a: Bench, b: Bench;
  if (headFirst) {
    b = await benchOf(here, model, results);
    a = await benchOf(base, model, results);
  } else {
    a = await benchOf(base, model, results);
    b = await benchOf(here, model, results);
  }
  try {
    for (let w = 0; w < WARMUP; w++) for (const g of GESTURES) for (const x of w % 2 ? [b, a] : [a, b]) await x.run(g);
    const rows = Object.fromEntries(GESTURES.map((g) => [g, { base: [], head: [], ratio: [] }])) as unknown as Record<Gesture, Row>;
    for (let p = 0; p < pairs; p++) {
      for (const g of GESTURES) {
        const first = p % 2 ? b : a;
        const one = await sample(first, g);
        const two = await sample(first === a ? b : a, g);
        const [ms0, ms1] = first === a ? [one, two] : [two, one];
        rows[g].base.push(ms0);
        rows[g].head.push(ms1);
        rows[g].ratio.push(ms1 / ms0);
      }
    }
    const fmt = (ms: number | null) => (ms === null ? "n/a" : `${ms.toFixed(3)} ms`);
    const info = `digest walk: base ${fmt(a.digestMs())}, head ${fmt(b.digestMs())}, over ${b.objects} objects, ${b.cells} cells`;
    return { rows, info };
  } finally {
    a.close();
    b.close();
  }
}

const argv = process.argv.slice(2);
const flag = (n: string) => argv.find((x) => x.startsWith(`--${n}=`))?.slice(n.length + 3);
const baseDir = flag("base");
if (!baseDir) throw new Error("gestureCost: --base=<the base commit's apeGmshViewer tree> is required (the gate is an A/B against it)");
const PAIRS = Number(flag("pairs") ?? 15);
if (!Number.isInteger(PAIRS) || PAIRS < 5) throw new Error(`gestureCost: --pairs must be an integer of at least 5, not ${flag("pairs")}`);
const base = await loadTree("base", resolve(baseDir));
const here = await loadTree("head", head);
if (resolve(baseDir) === head) console.log("(base and head are the same tree: an A/A run, which measures the noise band)");

const only = flag("fixture");
if (only !== undefined && !FIXTURES.some(([, r]) => r === only)) throw new Error(`gestureCost: --fixture=${only} names no gated fixture (${FIXTURES.map(([, r]) => r).join(", ")})`);
const sets: [string, string, string, boolean][] = FIXTURES.filter(([, r]) => only === undefined || r === only).map(([m, r]) => [r, fixture(m), fixture(r), true]);
const extraModel = flag("model"), extraResults = flag("results");
if (extraModel && extraResults) sets.push([`(extra) ${extraResults.split(/[\\/]/).pop()}`, extraModel, extraResults, false]);
else if (extraModel || extraResults) throw new Error("gestureCost: --model and --results go together");

const slower: string[] = [];
for (const [name, m, r, gated] of sets) {
  // Two rounds, the base's viewport opened first and then the head's: the pairs of both are pooled.
  const one = await round(base, here, m, r, PAIRS, false);
  const two = await round(base, here, m, r, PAIRS, true);
  console.log(`${name} (2 rounds of ${PAIRS} pairs; ${two.info})`);
  for (const g of GESTURES) {
    const row: Row = { base: [...one.rows[g].base, ...two.rows[g].base], head: [...one.rows[g].head, ...two.rows[g].head], ratio: [...one.rows[g].ratio, ...two.rows[g].ratio] };
    const ratio = median(row.ratio);
    const rounds = `rounds ${median(one.rows[g].ratio).toFixed(3)}, ${median(two.rows[g].ratio).toFixed(3)}`;
    const line = `  ${g}: base ${median(row.base).toFixed(2)} ms, head ${median(row.head).toFixed(2)} ms; head / base ${ratio.toFixed(3)} (pairs ${Math.min(...row.ratio).toFixed(2)} to ${Math.max(...row.ratio).toFixed(2)}; ${rounds})${gated ? "" : ", not gated"}`;
    console.log(line);
    if (gated && ratio > 1 + NOISE) slower.push(`${name} ${g}: head / base ${ratio.toFixed(3)} (allowed ${(1 + NOISE).toFixed(2)})`);
  }
}
if (slower.length) {
  console.error(`slower than the base beyond the noise band:\n${slower.join("\n")}`);
  process.exit(1);
}
