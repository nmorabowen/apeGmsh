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
import { takeShots, type RenderDeps } from "../../src/renderer/agentRender.ts";
import { describeSet } from "../../src/spec/describe.ts";
import { validateSpec } from "../../src/spec/spec.ts";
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
  // Every kind of element at once, on its last stage: a storey added, a shore removed, the wall cracked.
  ["office_building.h5", "office_building.ladruno", 2, []],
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
        ...[0.3, 0.6, 0.9].map((f): [string, (real: LayerSpec["sync"]) => LayerSpec["sync"]] => {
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

/** The layers drawn at every look and every dispatch while `run` runs, and every failure the store named meanwhile (`none` for none). */
async function watched(r: Awaited<ReturnType<typeof rig>>, events: readonly Event[]) {
  const layers = r.v.viewport.layers.layers as unknown as Record<LayerName, { root: { visible: boolean } }>;
  const visible = () => SPECS.map(([name]) => name).filter((name) => layers[name].root.visible);
  let kept = visible();
  const named = new Set<string>();
  const look = () => {
    const now = visible();
    kept = kept.filter((name) => now.includes(name));
    named.add(r.h.store.get().layerFailures.map((f) => f.layer).join() || "none");
  };
  const stop = r.h.store.subscribe(look);
  for (const e of events) r.h.store.dispatch(e);
  await settle(r.h, r.v.viewport, "a step watched", () => {
    r.v.frames.flush();
    look();
  });
  stop();
  return { kept, named: [...named] };
}

for (const [model, results, setup] of [
  ["ladruno_cracks3d.h5", "ladruno_cracks3d.ladruno", []],
  ["ladruno_springs3d.h5", "ladruno_springs3d.ladruno", []],
  ["ladruno_hinges3d.h5", "ladruno_hinges3d.ladruno", []],
  ["contour_staged.h5", "contour_staged.results.h5", [CONTOUR]],
] as [string, string, Event[]][]) {
  test(`${model}: a layer that throws at every step stays named while the next step is read, and the others stay on screen`, async () => {
    const r = await rig(model, results, [...setup, STEP(0, 0)]);
    const steps = r.h.store.get().results!.stages[0]!.time.length;
    const healthy = [await watched(r, [STEP(0, 1)]), await watched(r, [STEP(0, 2 % steps)])];
    await r.go("the start", [STEP(0, 0)]);
    const wrong: string[] = [];
    let tried = 0;
    for (const [name, spec] of SPECS) {
      const l = r.v.viewport.layers.layers[name] as { root: { visible: boolean } };
      if (!l.root.visible) continue;
      tried++;
      // It throws when it has drawn something, and not while it waits with nothing on screen.
      const sync = (real: LayerSpec["sync"]): LayerSpec["sync"] => (layer, s, x, c) => {
        real(layer, s, x, c);
        if (layer.root.visible) boom();
      };
      const lost = (was: { kept: LayerName[] }, now: { kept: LayerName[] }) => was.kept.filter((n) => n !== name && !now.kept.includes(n)).join();
      await planted(spec, sync, async () => {
        await r.go("it fails", [STEP(0, 1)]);
        const at2 = await watched(r, [STEP(0, 2 % steps)]);
        if (lost(healthy[1]!, at2)) wrong.push(`${name} failing: ${lost(healthy[1]!, at2)} left the screen`);
        if (at2.named.join("; ") !== spec.label) wrong.push(`${name} failing: the store said ${at2.named.join("; ")}`);
      });
      await r.go("back", [STEP(0, 0)]);
      await planted(spec, sync, () => r.go("it fails", [{ type: "setDeformScale", scale: 3 }]));
      const back = await watched(r, [STEP(0, 1)]);
      if (lost(healthy[0]!, back)) wrong.push(`${name} coming back: ${lost(healthy[0]!, back)} left the screen`);
      if (r.h.store.get().layerFailures.length || !l.root.visible) wrong.push(`${name} did not come back`);
      await r.go("the start", [STEP(0, 0), { type: "setDeformScale", scale: 5 }]);
    }
    assert.ok(tried > 5, `${tried} layers drew`);
    assert.deepEqual(wrong, []);
  });
}

test("two layers fail together: each is named, and one comes back while the other stays out", async () => {
  const { h, v, go } = await rig("ladruno_hinges3d.h5", "ladruno_hinges3d.ladruno", [STEP(0, 0)]);
  const { vectors, hinges } = LAYER_SPECS as unknown as Record<"vectors" | "hinges", LayerSpec>;
  const said = () => h.store.get().layerFailures.map((f) => f.layer);
  await planted(vectors, () => boom, async () => {
    await planted(hinges, () => boom, () => go("both fail", [STEP(0, 1)]));
    assert.deepEqual(said(), ["vectors", "hinges"]);
    await go("the hinges come back", [STEP(0, 2)]);
    assert.deepEqual([said(), v.viewport.hinges.root.visible, v.viewport.vectors.root.visible], [["vectors"], true, false]);
  });
  await go("the vectors come back", [STEP(0, 1)]);
  assert.deepEqual([said(), v.viewport.hinges.root.visible, v.viewport.vectors.root.visible], [[], true, true]);
});

test("a layer that cannot even forget what it drew is hidden and named", async () => {
  const { h, v, go } = await rig("ladruno_hinges3d.h5", "ladruno_hinges3d.ladruno", [STEP(0, 0)]);
  const it = LAYER_SPECS.hinges as { sync: LayerSpec["sync"] }, real = it.sync;
  it.sync = boom;
  try {
    await go("it fails", [STEP(0, 1)]);
  } finally {
    it.sync = real;
  }
  assert.deepEqual([v.viewport.hinges.root.visible, h.store.get().layerFailures], [false, [{ layer: "hinges", why: "planted" }]]);
  await go("the next step", [STEP(0, 2)]);
  assert.deepEqual([v.viewport.hinges.root.visible, h.store.get().layerFailures], [true, []]);
});

test("the line diagram's redraw on a camera move is under the same guard: the frame is drawn without it", async () => {
  const { h, v, go } = await rig("ladruno_hinges3d.h5", "ladruno_hinges3d.ladruno", [STEP(0, 0), { type: "setLineDiagramPlane", plane: "screen" }]);
  const diagram = v.viewport.lineDiagram as unknown as { root: { visible: boolean }; syncHoverNeedle?: () => void; onCameraChange(): boolean };
  assert.ok(diagram.root.visible);
  diagram.syncHoverNeedle = boom;
  const turn = () => {
    v.viewport.camera.rotateY(0.3);
    v.viewport.camera.updateMatrixWorld();
    return diagram.onCameraChange();
  };
  assert.ok(turn());
  const before = v.renderer.renders;
  v.viewport.renderNow();
  assert.ok(v.renderer.renders > before, "the frame was drawn");
  await go("the report", []);
  assert.deepEqual([diagram.root.visible, h.store.get().layerFailures], [false, [{ layer: "line diagram", why: "planted" }]]);
  delete diagram.syncHoverNeedle;
  await go("the next step", [STEP(0, 1)]);
  assert.deepEqual([diagram.root.visible, h.store.get().layerFailures], [true, []]);
});

test("every registered layer was made to throw on some fixture", () => {
  assert.deepEqual(SPECS.map(([name]) => name).filter((name) => !thrown.has(name)), []);
});

test("a still is refused for the layer that fails at its step, and the stills of the next steps are drawn", async () => {
  const { h, v } = await rig("contour_staged.h5", "contour_staged.results.h5", [CONTOUR, STEP(0, 0)]);
  const stage = h.store.get().results!.stages.findIndex((st) => st.name === "unprop");
  const shot = (step: number) => ({ name: `s${step}`, stage: "unprop", step, contour: { field: "displacement", component: "displacement_z" }, deform: { scale: 5 } });
  const spec = validateSpec({ spec: "apegmsh-view/1", files: { model: "m.h5" }, size: [800, 600], shots: [0, 1, 2, 3].map(shot) });
  if (!spec.ok) throw new Error(spec.reason);
  const deps = {
    store: h.store,
    blobs: h.blobs,
    effects: h.effects,
    viewport: v.viewport,
    bridge: { renderCapture: async (name: string) => ({ path: name, width: 800, height: 600 }) },
    layout: { apply: () => {}, inLayout: () => [] },
    columns: () => ({ combination: null, userResult: null, difference: null }),
  } as unknown as RenderDeps;
  const frame = globalThis.requestAnimationFrame;
  globalThis.requestAnimationFrame = ((cb: FrameRequestCallback) => setTimeout(() => cb(0), 0)) as unknown as typeof requestAnimationFrame;
  const atStep1 = (real: LayerSpec["sync"]): LayerSpec["sync"] => (l, s, x, c) => {
    real(l, s, x, c);
    if (x.held.step?.stage === stage && x.held.step.step === 1) boom();
  };
  try {
    await planted(LAYER_SPECS.surfaces as unknown as LayerSpec, atStep1, async () => {
      const shots = await takeShots(deps, spec.spec, describeSet(h.store.get(), []), null);
      assert.deepEqual(shots.map((r) => r.entry.status), ["ok", "refused", "ok", "ok"], shots.map((r) => r.entry.reason).join("; "));
      assert.match(shots[1]!.entry.reason!, /surfaces \(planted\)/);
    });
  } finally {
    globalThis.requestAnimationFrame = frame;
  }
});

test("a still is refused while a layer is not drawn", async () => {
  const { h } = await rig("ladruno_hinges3d.h5", "ladruno_hinges3d.ladruno", [STEP(0, 0)]);
  const shot = { name: "s" } as Parameters<typeof viewVerdict>[1], plan = { stage: null } as Parameters<typeof viewVerdict>[2];
  assert.equal(viewVerdict(h.store.get(), shot, plan, { contour: true, deform: true, failures: [] }).kind, "shown");
  const failure = { layer: "hinges", why: "planted" };
  assert.deepEqual(viewVerdict(h.store.get(), shot, plan, { contour: true, deform: true, failures: [failure] }), { kind: "refused", reason: layerFailureLine(failure) });
});
