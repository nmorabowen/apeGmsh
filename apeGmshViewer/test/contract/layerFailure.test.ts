// #3471: a layer whose sync throws is hidden, the others still draw the step, the banner says which one and why, and the
// layer comes back whole at the next update that works. Every layer of `LAYER_SPECS` is made to throw, on every fixture
// that draws it: before it does anything, part-way through its reads (so its own keys may be ahead of what it drew), and
// after it is done. What must be drawn is what the same viewport drew at that step before anything was planted. A new
// layer is covered without being listed here, and fails the last test until some fixture below draws it.

import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, isAbsolute, join } from "node:path";
import { after, test } from "node:test";
import { LAYER_SPECS, type LayerContext, type LayerSpec } from "../../src/renderer/layers/registry.ts";
import type { SceneInputs } from "../../src/renderer/sceneInputs.ts";
import { viewVerdict } from "../../src/spec/verdict.ts";
import { layerFailureLine, refusalsOf } from "../../src/state/selectors.ts";
import type { Event, State } from "../../src/state/types.ts";
import { opened, withThemeTarget } from "../contour/harness.ts";
import { makeReactionSet } from "../spec/reactions.ts";
import { drawnBy, settle, viewportOver } from "./headless.ts";
import { CONTRACTS, type LayerName } from "./layerContracts.ts";
import { fixture } from "./o1.ts";
import { differences, type SceneSnapshot } from "./sceneSnapshot.ts";

const SPECS = Object.entries(LAYER_SPECS) as [LayerName, LayerSpec][];
const closers: (() => void)[] = [];
after(() => closers.forEach((close) => close()));

/** A storey and a point set for the .user.h5's /entities, which no fixture carries. */
const USER = {
  status: "ready",
  info: { entities: { ok: true, cuts: [], storeys: [], pointSets: [{ row: 0, name: "p", xyz: [[0, 0, 0], [1, 1, 1]], hostElement: [-1, -1] }], refused: [], stale: { stale: false, reason: "" } } },
} as unknown as State["user"];

const path = (name: string) => (isAbsolute(name) ? name : fixture(name));

async function rig(model: string, results: string, setup: readonly Event[]) {
  const h = withThemeTarget(await opened(path(model), path(results)));
  const v = viewportOver(h);
  closers.push(() => {
    v.dispose();
    h.effects.dispose();
    h.host.close();
  });
  const heard: string[] = [];
  v.host.layerFailed = (label) => void heard.push(label);
  const go = async (what: string, events: readonly Event[]) => {
    for (const e of events) h.store.dispatch(e);
    await settle(h, v.viewport, what, () => v.frames.flush());
    v.frames.flush();
  };
  const on = SPECS.flatMap(([name, spec]): Event[] => {
    const c = CONTRACTS[name];
    return [...(spec.card ? [{ type: spec.card, on: true } as Event] : []), ...("on" in c && c.on && name !== "extrudedFrames" ? c.on : [])];
  });
  const elements = h.store.get().mesh!.elements.filter((p) => p in h.store.get().decls);
  await go("the setup", [...on, { type: "setDeform", on: true }, { type: "selectDecls", decls: elements.slice(0, 2) }, ...setup]);
  // Last, so its points are built after the highlight they tie with, as the registry builds them.
  (h.store as unknown as { state: State }).state = { ...h.store.get(), user: USER };
  await go("the user file", [{ type: "hover", at: elements[0]! }]);
  return { h, v, go, heard };
}

const tmp = mkdtempSync(join(tmpdir(), "agv-layer-failure-"));
after(() => rmSync(tmp, { recursive: true, force: true }));
// contour_staged with reaction forces at its held nodes: no committed fixture draws reactions.
const reactions = await makeReactionSet(join(tmp, "set"));

const under = (name: string) => (path: string) => path.includes(`/${name}.root#0`);
/** `scene` without what the layer `name` draws (its place in the draw order goes unread: only what both sides draw is ordered). */
const without = (scene: SceneSnapshot, name: string): SceneSnapshot => Object.fromEntries(Object.entries(scene).filter(([path]) => !under(name)(path)));
const apart = (live: SceneSnapshot, want: SceneSnapshot) => differences(live, want).map((d) => `${d.at}: ${d.what}`);

/** `spec.sync` replaced while `run` runs; the sync of a closed model goes through, as it does for a layer whose data is what throws. */
async function planted(spec: LayerSpec, sync: (real: LayerSpec["sync"]) => LayerSpec["sync"], run: () => Promise<void>): Promise<void> {
  const it = spec as { sync: LayerSpec["sync"] }, real = it.sync, own = sync(real.bind(spec));
  it.sync = (l, s, x, c) => (s.mesh ? own : real)(l, s, x, c);
  try {
    await run();
  } finally {
    it.sync = real;
  }
}

/** `real` calling `at(n)` before its n-th read of the state, SceneInputs or a blob. */
const reading = (real: LayerSpec["sync"], at: (n: number) => void): LayerSpec["sync"] => (l, s, x, c) => {
  let n = 0;
  const watch = <T extends object>(o: T): T =>
    new Proxy(o, {
      get: (t, k) => {
        at(++n);
        const v = Reflect.get(t, k) as unknown;
        return typeof v === "function" ? (v as (...a: unknown[]) => unknown).bind(t) : v;
      },
    });
  real(l, watch<State>(s), watch<SceneInputs>(x), { ...c, blobs: watch<LayerContext["blobs"]>(c.blobs) });
};

const boom = () => {
  throw new RangeError("planted");
};
const thrown = new Set<LayerName>();
const STEP = (stage: number, step: number): Event => ({ type: "setPhase", at: { kind: "results", stage, step } });
const CONTOUR: Event = { type: "setColourBy", by: "contour" };

/** [model, results, the stage whose steps are walked, what is set beside every layer's switch]. */
const FIXTURES: [string, string, number, Event[]][] = [
  ["ladruno_hinges3d.h5", "ladruno_hinges3d.ladruno", 0, []],
  ["ladruno_springs3d.h5", "ladruno_springs3d.ladruno", 0, []],
  ["ladruno_cracks3d.h5", "ladruno_cracks3d.ladruno", 0, [{ type: "setNodes", on: false }]],
  ["ladruno_shells3d.h5", "ladruno_shells3d.ladruno", 0, [{ type: "setOpacity", value: 0.4 }]],
  ["deform_2d.h5", "deform_2d.ladruno", 0, [{ type: "toggleExtrudeFrames", on: true }, { type: "setOpacity", value: 0.4 }]],
  ["contour_staged.h5", "contour_staged.results.h5", 0, [CONTOUR]],
  ["ladruno_quad2d.h5", "ladruno_quad2d.ladruno", 0, []],
  [reactions.model, reactions.results, 0, []],
  ["contour_nodata.h5", "contour_nodata.results.h5", 1, []],
];

for (const [model, results, stage, setup] of FIXTURES) {
  test(`${basename(results)}: each layer that draws is made to throw: it alone is not drawn, the banner says so, and it comes back`, async () => {
    const { h, v, go, heard } = await rig(model, results, [...setup, STEP(stage, 0)]);
    const steps = h.store.get().results!.stages[stage]!.time.length;
    // The start, where it fails, and where it comes back: another step and deform scale each, as far as the fixture has steps.
    const at = (k: number, scale: number): Event[] => [{ type: "setDeformScale", scale }, STEP(stage, k % steps)];
    const START = at(0, 5), FAIL = at(1, 3), BACK = at(2, 7);
    await go("the start", START);
    const start = drawnBy(v.viewport);
    await go("the step", FAIL);
    const failStep = drawnBy(v.viewport);
    await go("the next", BACK);
    const next = drawnBy(v.viewport);
    await go("the start again", START);

    const failures: string[] = [];
    for (const [name, spec] of SPECS) {
      const draws = Object.keys(failStep).filter(under(name)).length > 1 && Object.keys(start).some(under(name));
      if (!draws) continue;
      let last = 0;
      await planted(spec, (real) => reading(real, (n) => void (last = n)), () => go("the reads counted", FAIL));
      await go("back at the start", START);
      if (last === 0) continue; // nothing it reads moves with the step
      thrown.add(name);
      const ways: [string, (real: LayerSpec["sync"]) => LayerSpec["sync"]][] = [
        ["at once", () => boom],
        ["when done", (real) => (l, s, x, c) => {
          real(l, s, x, c);
          boom();
        }],
        ...[0.3, 0.6, 1].map((f): [string, (real: LayerSpec["sync"]) => LayerSpec["sync"]] => {
          const k = Math.max(1, Math.round(f * last));
          return [`at read ${k} of ${last}`, (real) => reading(real, (n) => void (n >= k && boom()))];
        }),
      ];
      for (const [how, sync] of ways) {
        const what = `${name}, thrown ${how}`;
        const check = (ok: boolean, said: string) => void (ok || failures.push(`${what}: ${said}`));
        heard.length = 0;
        await planted(spec, sync, async () => {
          await go(what, FAIL);
          const live = drawnBy(v.viewport), s = h.store.get();
          check(!Object.keys(live).some(under(name)), "it is still drawn");
          const others = apart(without(live, name), without(failStep, name));
          check(others.length === 0, `the other layers are not the step's: ${others.join("; ")}`);
          const failure = { layer: spec.label, why: "planted" };
          check(JSON.stringify(s.layerFailures) === JSON.stringify([failure]), `the store says ${JSON.stringify(s.layerFailures)}`);
          check(refusalsOf(s).includes(layerFailureLine(failure)), "the banner does not say it");
          check(heard.length > 0 && heard.every((l) => l === spec.label), `the host heard ${JSON.stringify(heard)}`);
          // The line diagram reads the hover: it is tried again.
          const calls = heard.length;
          await go("a hover", [{ type: "hover", at: s.selection.decls[0]! }, { type: "hover", at: null }]);
          check(name === "lineDiagram" || heard.length === calls, "it is tried again though nothing it reads changed");
        });
        const whole = async (where: string, events: Event[], want: SceneSnapshot) => {
          await go(`${what}, and ${where}`, events);
          const back = apart(drawnBy(v.viewport), want);
          check(back.length === 0, `it did not come back whole ${where}: ${back.join("; ")}`);
          check(h.store.get().layerFailures.length === 0, `the store still says it is not drawn ${where}`);
        };
        await whole("on to the next step", BACK, next);
        await go("the start again", START);
        // Another scale of the same step and back: its own keys may say it still draws this.
        await planted(spec, sync, () => go(what, [{ type: "setDeformScale", scale: 3 }]));
        await whole("back to the scale it drew", [{ type: "setDeformScale", scale: 5 }], start);
      }
    }
    assert.deepEqual(failures, [], failures.join("\n"));
  });
}

test("every registered layer was made to throw on some fixture", () => {
  assert.deepEqual(SPECS.map(([name]) => name).filter((name) => !thrown.has(name)), []);
});

test("a still is refused while a layer is not drawn", async () => {
  const { h } = await rig("ladruno_hinges3d.h5", "ladruno_hinges3d.ladruno", [STEP(0, 0)]);
  const shot = { name: "s" } as Parameters<typeof viewVerdict>[1], plan = { stage: null } as Parameters<typeof viewVerdict>[2];
  assert.equal(viewVerdict(h.store.get(), shot, plan, { contour: true, deform: true, failures: [] }).kind, "shown");
  const failure = { layer: "hinges", why: "planted" };
  assert.deepEqual(viewVerdict(h.store.get(), shot, plan, { contour: true, deform: true, failures: [failure] }), { kind: "refused", reason: layerFailureLine(failure) });
});
