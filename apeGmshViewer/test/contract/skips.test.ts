// ADR 0145 D7: "a `skip` is allowed only for an event that, applied to every fixture, changes no SceneInputs field;
// a test proves it." The proof, for the skips test/contract/moves.ts files under "UI only" (and any skip whose reason
// says its proof lands here): on every fixture, a real viewport (test/contract/headless.ts) is brought to a drawn
// state, each such event is applied and settled, and every field of the viewport's SceneInputs must be the same
// object (===) as before. An event whose reason names the camera may change `view` alone (the camera is outside the
// scene digest, D4) and nothing else.
//
// Not proven here, by category: "effects answer" (the answer to a read: replays carry it), "file lifecycle" (the
// file set changes), and the provisional "viewport-drawn" and "not a mesh-overlay layer" skips, which do change
// SceneInputs (theme, planes, drawn) and join as layers in S3-S8. A new UI skip with no sample here fails.

import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, test } from "node:test";
import { fileURLToPath } from "node:url";
import type { SceneInputs } from "../../src/renderer/sceneInputs.ts";
import type { Viewport } from "../../src/renderer/viewport.ts";
import type { DeclPath, Event, State } from "../../src/state/types.ts";
import { materialTestFormFor } from "../../src/state/selectors.ts";
import { opened, tick } from "../contour/harness.ts";
import { makeReactionSet } from "../spec/reactions.ts";
import { settle, viewportOver } from "./headless.ts";
import { MOVES, type MoveSkip } from "./moves.ts";

const fixture = (name: string) => fileURLToPath(new URL(`../../fixtures/${name}`, import.meta.url));

/** scene.test.ts's fixtures: every overlay draws on one of them. */
const FIXTURES: [string, string][] = [
  ["ladruno_hinges3d.h5", "ladruno_hinges3d.ladruno"],
  ["ladruno_springs3d.h5", "ladruno_springs3d.ladruno"],
  ["ladruno_cracks3d.h5", "ladruno_cracks3d.ladruno"],
  ["ladruno_quad2d.h5", "ladruno_quad2d.ladruno"],
  ["ladruno_frame3d.h5", "ladruno_frame3d.ladruno"],
  ["ladruno_shells3d.h5", "ladruno_shells3d.ladruno"],
  ["contour_staged.h5", "contour_staged.results.h5"],
  ["office_building.h5", "office_building.ladruno"],
].map(([m, r]) => [fixture(m!), fixture(r!)] as [string, string]);
const tmp = mkdtempSync(join(tmpdir(), "agv-skips-"));
const reactionSet = await makeReactionSet(join(tmp, "set"));
FIXTURES.push([reactionSet.model, reactionSet.results]);
after(() => rmSync(tmp, { recursive: true, force: true }));

/** The skips this file proves: every "UI only" one, and any whose reason says its proof is here. */
const proven = (reason: string): boolean => reason.startsWith("UI only: ") || /skip proof lands with SceneInputs/.test(reason);
/** May change SceneInputs.view (the camera at rest), and nothing else. */
const movesCamera = (reason: string): boolean => /camera/.test(reason);

const SKIPS = (Object.entries(MOVES) as [Event["type"], unknown][]).filter((e): e is [Event["type"], MoveSkip] => typeof e[1] === "object");

const elementOf = (s: State): DeclPath => s.mesh!.elements[0]!;
const clause = { join: "and", negate: false, field: "any", op: ":", value: "element" } as const;

/** An open, writable workspace file with one plot (test/state/workspace.test.ts READY's shape): what a save needs. */
const WORKSPACE: Event = {
  type: "workspaceRead",
  read: { status: "ready", file: "C:/runs/skips.workspace.h5", token: "t", version: "1.0.0", revision: 1, writer: "apeGmsh", saveId: "s", readOnly: null, sets: [], plots: [{ table: "plots", row: 0, name: "drift", grammar: "apegmsh-plot/1", body: "{}" }], views: [], refused: [], broken: [] },
};

const READ = (WORKSPACE as Extract<Event, { type: "workspaceRead" }>).read;
/** An aside banner open (the save in flight answered with the unreadable file set aside): what its dismissal needs. */
function asideOpen(s: State): Event[] {
  const w = s.workspace;
  const out: Event[] = w.read?.status === "ready" ? [] : [WORKSPACE];
  if (w.saving === null) out.push({ type: "workspaceSave", edit: { op: "delete", table: "plots", name: "drift" } });
  out.push({ type: "workspaceSaved", seq: w.saving ?? w.seq + 1, answer: { ok: true, read: READ!, aside: "C:/runs/skips.workspace.h5.unreadable" } });
  return out;
}

const PROTOCOL = { kind: "monotonic", peak: 0.01, steps: 2 } as const;
const blobRef = { id: "1:skips", path: "skips", dtype: "f64", shape: [1] } as const;
/** A kept material-test run: a failed request (a decl the tester refuses). */
const failedRun: Event = { type: "materialTestRequested", decl: "nope", protocol: PROTOCOL };
/**
 * A ready material-test run of the model's first uniaxial material, its answer given here (the harness bridge runs no
 * tester, and its late refusal is dropped: the run is no longer going); null for a model with none.
 */
function readyRun(s: State): Event[] | null {
  const id = s.materialTest.nextId;
  const decl = Object.values(s.decls).find((d) => d.kind === "uniaxialMaterial" && d.tag !== null)?.path;
  if (!decl) return null;
  return [
    { type: "materialTestRequested", decl, protocol: PROTOCOL },
    { type: "materialTestFinished", id, build: "skips", curves: { strain: blobRef, stress: blobRef, tangent: blobRef }, points: null, error: null },
  ];
}

/**
 * One concrete event per proven skip, made for the state it is applied to (store.test.ts EVERY has the shapes);
 * `first`, events the sample needs applied before SceneInputs is read (an open workspace for a save). Every sample
 * must change the state (Store.dispatch drops one the reducer returns the state for, which would prove nothing); null
 * where the fixture cannot make it act (no uniaxial material to test), and each must act on some fixture (`acted`).
 */
const SAMPLES: Partial<Record<Event["type"], (s: State) => Event | { first: Event[]; event: Event } | null>> = {
  memoryStatus: () => ({ type: "memoryStatus", status: { path: "/m.h5", phase: "before", cells: 1000, estimateMB: 910, availableMB: 1500, commitHeadroomMB: 4000, reasons: ["1.5 GB of RAM is available, under 2.0 GB"] } }),
  layerFailures: () => ({ type: "layerFailures", failures: [{ layer: "hinges", why: "planted" }] }),
  setWorkspaceKind: (s) => ({ type: "setWorkspaceKind", kind: s.selection.active === "node" ? "elements" : "nodes" }),
  setSelectThrough: (s) => ({ type: "setSelectThrough", on: !s.selection.through }),
  setSelectLasso: (s) => ({ type: "setSelectLasso", on: !s.selection.lasso }),
  inspectorPin: (s) => ({ type: "inspectorPin", decl: elementOf(s) }),
  inspectorUnpin: (s) => ({ type: "inspectorUnpin", decl: elementOf(s) }),
  saveBug: () => ({ first: [{ type: "bugStatus", status: { status: "ready", note: null } }], event: { type: "saveBug" } }),
  requestSource: (s) => ({ type: "requestSource", decl: elementOf(s) }),
  frameSelection: () => ({ type: "frameSelection" }),
  workspaceSave: () => ({ first: [WORKSPACE], event: { type: "workspaceSave", edit: { op: "delete", table: "plots", name: "drift" } } }),
  workspacePreview: () => ({ type: "workspacePreview", preview: { kind: "nodes", ids: [1], notes: [] } }),
  dismissWorkspaceAside: (s) => ({ first: asideOpen(s), event: { type: "dismissWorkspaceAside" } }),
  openWindow: () => ({ type: "openWindow", window: "search" }),
  closeWindow: () => ({ type: "closeWindow", window: "search" }),
  openSpotlight: () => ({ type: "openSpotlight" }),
  closeSpotlight: () => ({ type: "closeSpotlight" }),
  setSpotlightMode: () => ({ type: "setSpotlightMode", mode: "phase" }),
  setSpotlightQuery: () => ({ type: "setSpotlightQuery", query: "beam" }),
  addSpotlightClause: () => ({ type: "addSpotlightClause", clause }),
  removeSpotlightClause: (s) => ({ type: "removeSpotlightClause", id: s.spotlight.clauses[0]?.id ?? "none" }),
  clearSpotlightClauses: () => ({ first: [{ type: "addSpotlightClause", clause }], event: { type: "clearSpotlightClauses" } }),
  setSearchText: () => ({ type: "setSearchText", text: "beam" }),
  addSearchClause: () => ({ type: "addSearchClause", clause }),
  removeSearchClause: (s) => ({ type: "removeSearchClause", id: s.search.clauses[0]?.id ?? "none" }),
  clearSearch: () => ({ type: "clearSearch" }),
  setMaterialsFilter: () => ({ type: "setMaterialsFilter", text: "steel" }),
  showMoreMaterials: () => ({ type: "showMoreMaterials", kind: "uniaxialMaterial" }),
  offerReceived: () => ({ type: "offerReceived", offers: [{ name: "a", caption: null, ignored: null, payload: null }], at: 1 }),
  offerAssessed: (s) => ({ type: "offerAssessed", id: s.offers.list[0]?.id ?? 1, refused: "refused by the skip proof", opens: [] }),
  setCamera: () => ({ type: "setCamera", to: "top" }),
  cameraMoved: () => ({ type: "cameraMoved", pose: { eye: [10, -10, 10], target: [0, 0, 0], up: [0, 0, 1] } }),
  materialTestRequested: () => ({ type: "materialTestRequested", decl: "nope", protocol: { kind: "monotonic", peak: 0.01, steps: 2 } }),
  materialTestFormSet: (s) => ({ type: "materialTestFormSet", form: s.materialTest.form === null ? materialTestFormFor(elementOf(s)) : null }),
  materialTestCleared: () => ({ type: "materialTestCleared" }),
  materialTestRemoved: (s) => ({ first: [failedRun], event: { type: "materialTestRemoved", id: s.materialTest.nextId } }),
  materialTestSaveRequested: (s) => {
    const first = readyRun(s);
    return first && { first, event: { type: "materialTestSaveRequested", id: s.materialTest.nextId } };
  },
  openTool: () => ({ type: "openTool", tool: "step" }),
  toolStatus: () => ({ type: "toolStatus", status: { window: "w1", title: "Tool window 1", status: "stopped", reason: "its renderer crashed" } }),
  toolsPaused: (s) => ({ type: "toolsPaused", paused: !s.tools.paused }),
  setPlaying: (s) => ({ type: "setPlaying", on: !s.playing }),
  // ADR 0145 S9a: a job's status for a key no layer asked for (the store holds key and status, never the value).
  jobStatus: () => ({ type: "jobStatus", job: "elementJoin", status: { key: "skip-proof", status: "failed", reason: "planted by the skip proof" } }),
};

/** Every overlay card on, the deformed shape on, at the last step: the drawn state each event is applied to. */
function setupOf(s: State): Event[] {
  const steps = s.results!.stages[0]!.time.length;
  return [
    ...(["setHinges", "setSprings", "setCracks", "setPrincipal", "setVectors", "setReactions", "setLoads", "setSupports"] as const).map((type) => ({ type, on: true }) as Event),
    { type: "setDeform", on: true },
    { type: "setPhase", at: { kind: "results", stage: 0, step: steps - 1 } },
  ];
}

const inputsOf = (v: Viewport): SceneInputs => (v as unknown as { x: SceneInputs }).x;

/** the proven skips whose sample changed the state on some fixture, and the fixture tests that ran to the end */
const acted = new Set<Event["type"]>();
let ran = 0;

test("every proven skip has a sample event, and every sample is a proven skip", () => {
  const want = SKIPS.filter(([, m]) => proven(m.skip)).map(([t]) => t).sort();
  assert.deepEqual(Object.keys(SAMPLES).sort(), want, "a proven skip (UI only) needs a sample here; a sample of anything else is not a skip this file proves");
});

for (const [model, results] of FIXTURES) {
  const name = results.split(/[\\/]/).pop()!;
  test(`${name}: each UI-only skip leaves every SceneInputs field the same object (the camera ones: all but view)`, async () => {
    // A main whose workspace save is still on its way: the save stays in flight, so a prelude can answer it.
    const h = await opened(model, results, { bridge: { workspaceSave: () => new Promise(() => {}) } });
    const v = viewportOver(h);
    try {
      for (const e of setupOf(h.store.get())) h.store.dispatch(e);
      await settle(h, v.viewport, "the setup");
      v.frames.flush();
      const failures: string[] = [];
      for (const [type, { skip }] of SKIPS.filter(([, m]) => proven(m.skip))) {
        const sample = SAMPLES[type]!(h.store.get());
        if (sample === null) continue;
        const { first, event: e } = "first" in sample ? sample : { first: [], event: sample };
        for (const f of first) h.store.dispatch(f);
        if (first.length) await settle(h, v.viewport, `${type}'s prelude`);
        const before = inputsOf(v.viewport);
        const was = h.store.get();
        try {
          h.store.dispatch(e);
        } catch (err) {
          failures.push(`${type}: the reducer refused the sample (${(err as Error).message}): fix the sample`);
          continue;
        }
        // Store.dispatch drops an event the reducer returns the state for: such a sample proves nothing.
        if (h.store.get() === was) {
          failures.push(`${type}: the sample is a no-op here (the reducer returned the same state): give it a prelude that makes it act`);
          continue;
        }
        acted.add(type);
        await settle(h, v.viewport, type);
        // The effects' follow-ups (queued microtasks), then the frames they asked for (the camera write-back).
        await tick();
        v.frames.flush();
        await tick();
        const after = inputsOf(v.viewport);
        const may = movesCamera(skip) ? new Set(["view"]) : new Set<string>();
        for (const k of Object.keys(after) as (keyof SceneInputs)[]) {
          if (after[k] !== before[k] && !may.has(k)) failures.push(`${type} changed SceneInputs.${k}: its skip ("${skip}") is false; give it a generator in moves.ts`);
        }
      }
      assert.deepEqual(failures, [], failures.join("\n"));
      ran++;
    } finally {
      v.dispose();
      h.effects.dispose();
      h.host.close();
    }
  });
}

test("every proven skip's sample acted (changed the state) on at least one fixture", (t) => {
  if (ran !== FIXTURES.length) return t.skip("the fixture tests did not all pass (or a name filter ran some)");
  const idle = SKIPS.filter(([type, m]) => proven(m.skip) && !acted.has(type)).map(([type]) => type);
  assert.deepEqual(idle, [], "these samples changed no state on any fixture: they prove nothing");
});

test("the proof has teeth: an event that hides a group changes SceneInputs.drawn, and a scale change its positions", async () => {
  const [model, results] = FIXTURES[0]!;
  const h = await opened(model, results);
  const v = viewportOver(h);
  try {
    for (const e of setupOf(h.store.get())) h.store.dispatch(e);
    await settle(h, v.viewport, "the setup");
    const x0 = inputsOf(v.viewport);
    const group = Object.values(h.store.get().decls).find((d) => d.kind === "physical_group")!.path;
    h.store.dispatch({ type: "setHidden", hidden: true, decls: [group] });
    await settle(h, v.viewport, "hide");
    const x1 = inputsOf(v.viewport);
    assert.notEqual(x1.drawn, x0.drawn);
    assert.equal(x1.positions, x0.positions, "hiding moves no vertex");
    h.store.dispatch({ type: "setDeformScale", scale: 2 * h.store.get().deform.scale });
    await settle(h, v.viewport, "scale");
    const x2 = inputsOf(v.viewport);
    assert.notEqual(x2.positions, x1.positions);
    assert.equal(x2.drawn, x1.drawn, "a scale draws the same elements");
  } finally {
    v.dispose();
    h.effects.dispose();
    h.host.close();
  }
});
