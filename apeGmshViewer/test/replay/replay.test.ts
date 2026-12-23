// "Save this bug" end to end (ADR 0145 Amendment 1): a session on a fixture, recorded as the window records it
// (effects/bugReport.ts), saved through main's door (main/saveBug.ts) with the dialog stood in for, and replayed
// (replay.ts). A sound app has nothing found; a planted race and a planted layer that ignores its positions are named.

import assert from "node:assert/strict";
import { copyFileSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import * as h5wasm from "h5wasm/node";
import { recordBugs } from "../../src/effects/bugReport.ts";
import type { StepAnswer } from "../../src/main/results.ts";
import type { BugFile } from "../../src/state/bugLog.ts";
import type { Event } from "../../src/state/types.ts";
import { basePositions } from "../../src/renderer/deform.ts";
import { LAYER_SPECS, type LayerSpec } from "../../src/renderer/layers/registry.ts";
import { harness, until, withThemeTarget } from "../contour/harness.ts";
import { differences } from "../contract/sceneSnapshot.ts";
import { otherBuild, readBug, replayBug, replayFile, type ReplayOptions, verdict } from "./replay.ts";
import { dir, type Doing, fixture, session } from "./session.ts";

const FRAMES = { model: fixture("ladruno_hinges3d.h5"), results: fixture("ladruno_hinges3d.ladruno") };
const RESULTS: Event = { type: "setPhase", at: { kind: "results", stage: 0, step: 0 } };
const step = (n: number): Event => ({ type: "setResultStep", step: n });
/** Shown deformed, coloured, scrubbed in a burst, hinges and nodes on, something selected and hidden, the other theme, a cut, a pose. */
const VARIED: Doing[] = [
  { type: "setDeform", on: true },
  RESULTS,
  { type: "setContourField", source: "nodal", field: "DISPLACEMENT", component: "DISPLACEMENT/Ux" },
  { type: "setColourBy", by: "contour" },
  [step(1), step(2), step(3), step(4)],
  { type: "setDeformScale", scale: 3 },
  { type: "setHinges", on: true },
  { type: "setNodes", on: true },
  { type: "setTheme", theme: "light" },
  { type: "selectNodes", tags: [1, 2], mode: "replace" },
  { type: "addClipPlane", normal: [1, 0, 0] },
  [step(3), step(2)],
  { type: "cameraMoved", pose: { eye: [20, -30, 25], target: [0, 0, 5], up: [0, 0, 1] } },
  { type: "openWindow", window: "search" },
  { type: "setResultStep", step: 5 },
];

const replayed = (file: string, opts?: ReplayOptions) => replayFile(file, { settleMs: 20_000, ...opts });

test("a session of varied gestures, saved and replayed, ends in the same state and scene, and nothing is found", async () => {
  const s = await session("varied", FRAMES, VARIED);
  const bug = readBug(s.file);
  assert.equal(bug.picture, "AQID");
  assert.ok(bug.log.actions.length >= VARIED.length, "the gestures are in the log");
  assert.equal(bug.files.model?.path, FRAMES.model);
  // The effects chose the marker sizes in the session, as they do in the replay: no gesture says so.
  assert.ok(bug.log.answers.some((x) => x.type === "setNodeSize"), "the effect's own setNodeSize is in the timeline");
  assert.ok(!bug.log.actions.some((a) => a.e.type === "setNodeSize"), "and is not replayed a second time");
  const r = await replayed(s.file);
  assert.deepEqual(r.findings, []);
  assert.deepEqual(differences(r.scene, s.scene).map((d) => `${d.at}: ${d.what}`), [], "the replay draws what the session drew");
  assert.ok(r.timeline.some((l) => l.includes("> ") && l.includes("setDeformScale")), "the timeline has the gestures");
});

/**
 * An old-style race in the step's door: a read asked for while another is out waits for that one and passes its data on
 * as its own, so the older step wins, and only in a burst (one step at a time is always right).
 */
const olderStepWins: ReplayOptions["plant"] = (rig) => {
  const bridge = (rig.effects as unknown as { bridge: { readResultsStep(r: { step: number; seq: number }): Promise<StepAnswer> } }).bridge;
  const read = bridge.readResultsStep.bind(bridge);
  let out: Promise<StepAnswer> | null = null;
  bridge.readResultsStep = (r) => {
    if (out) return out.then((a) => (a.ok ? { ...a, seq: r.seq, step: r.step } : a));
    const mine = read(r).then(async (a) => {
      await new Promise((ok) => setTimeout(ok, 60));
      out = null;
      return a;
    });
    out = mine;
    return mine;
  };
};

/** The hinge layer keeps the positions it was built at: its reads name no positions and no step. */
const hingesIgnorePositions: ReplayOptions["plant"] = (rig) => {
  const reads = (rig.v.viewport as unknown as { layers: { reads: Record<string, { from: string; keys: string[] }[]> } }).layers.reads;
  reads["hinges"] = reads["hinges"]!.filter((r) => r.from !== "scene" && !["phase", "resultStep"].includes(r.keys[0]!));
};

test("a planted race (an older step's read wins) is found, by the burst alone; a layer planted to ignore its positions is found against a new viewport", async () => {
  const deformed: Doing[] = [{ type: "setDeform", on: true }, { type: "setHinges", on: true }, RESULTS];
  const burst = await session("burst", FRAMES, [...deformed, [step(3), step(9)]]);
  assert.deepEqual((await replayed(burst.file)).findings, [], "sound without the plant");
  const raced = (await replayed(burst.file, { plant: olderStepWins })).findings;
  assert.ok(raced.some((f) => /^hinges, at the recorded pace and one gesture at a time: 6 of 6 points are elsewhere, by up to /.test(f) && f.includes("(the end of the recorded run against the settled one's)")), `the two runs' ends differ: ${raced.join("\n")}`);
  assert.ok(!raced.some((f) => f.includes("(settled run") || f.includes("(the end of the settled run against the session's)")), "one gesture at a time ends where the session did");

  const single = await session("single", FRAMES, [...deformed, step(3), step(9)]);
  assert.deepEqual((await replayed(single.file)).findings, [], "sound without the plant");
  const stale = (await replayed(single.file, { plant: hingesIgnorePositions })).findings;
  assert.ok(stale.some((f) => /^hinges, after these gestures and in a new view: /.test(f) && f.includes("(the end of the settled run against a new viewport over the same state)")), `the hinge layer is named: ${stale.join("\n")}`);
});

/** `layer` drawn at the undeformed positions, whatever the shape: in every run, and in a new viewport too. */
async function undeformed(layer: "hinges" | "springs" | "lines", run: () => Promise<void>): Promise<void> {
  const spec = LAYER_SPECS[layer] as { sync: LayerSpec["sync"] }, real = spec.sync;
  spec.sync = (l, s, x, c) => real(l, s, { ...x, positions: s.mesh && basePositions(s.mesh, c.blobs) }, c);
  try {
    await run();
  } finally {
    spec.sync = real;
  }
}

test("hinges and springs that never deform, wrong alike in every run, are found by moving the shape; a stale layer with a line diagram in the session, against a new viewport", async () => {
  // The shape is off in one session and on in the other: the probe turns it on.
  const springs = { model: fixture("ladruno_springs3d.h5"), results: join(dir, "moving.ladruno") };
  // The fixture's springs stand over held grounds, where a layer that never moves is a lead: here the grounds move too, so it is a finding.
  copyFileSync(fixture("ladruno_springs3d.ladruno"), springs.results);
  await h5wasm.ready;
  const f = new h5wasm.File(springs.results, "a");
  const u = f.get("MODEL_STAGE[1]/RESULTS/ON_NODES/DISPLACEMENT/DATA") as h5wasm.Dataset;
  u.write_slice([], Float64Array.from(u.value as Float64Array, (v) => v + 0.03));
  f.close();
  const s = await session("undeformed-springs", springs, [RESULTS, { type: "setSprings", on: true }]);
  const h = await session("undeformed-hinges", FRAMES, [{ type: "setDeform", on: true }, RESULTS, { type: "setHinges", on: true }, { type: "setLineDiagram", on: true }, { type: "setLineDiagramScale", scale: 2 }, step(9), { type: "setDeformScale", scale: 5 }]);
  // The springs' own segments draw collapsed: left undeformed while both their nodes move, they are a finding too.
  await undeformed("lines", async () => {
    assert.deepEqual((await replayed(s.file)).findings.map((f) => f.split("\n")[0]), ["lines: did not move when the scale of the deformed shape changed, though the nodes under them did"]);
  });
  for (const [layer, { file }] of [["springs", s], ["hinges", h]] as const) {
    const sound = await replayed(file);
    assert.deepEqual([sound.findings, sound.leads], [[], []], "sound without the plant");
    await undeformed(layer, async () => {
      const r = await replayed(file);
      if (layer === "springs") {
        assert.deepEqual([r.findings.map((f) => f.split("\n")[0]), r.leads], [["springs: did not move when the scale of the deformed shape changed, though the nodes under them did"], []]);
        assert.equal(verdict(r).code, 1);
        return;
      }
      // A hinge is drawn along its member, not at its node: a lead, and the last line sends the reader to the hinges.
      assert.deepEqual([r.findings, r.leads.map((l) => l.layer)], [[], ["hinges"]]);
      assert.match(r.leads[0]!.what, /^did not move when the scale of the deformed shape changed, while .*lines.* did\. No node is under them/);
      assert.match(verdict(r).says, /^Nothing proven; 1 lead above: look at the hinges first\.\n/);
      assert.equal(verdict(r).code, 3);
    });
  }
  const stale = (await replayed(h.file, { plant: hingesIgnorePositions })).findings;
  assert.ok(stale.some((f) => f.includes("against a new viewport") && f.includes("hinges.root")), stale.join("\n"));
});

/** A saved bug, changed by `edit`, written beside the others. */
function edited(from: string, name: string, edit: (b: BugFile) => void): string {
  const bug = readBug(from);
  edit(bug);
  const out = join(dir, `${name}.apebug.json`);
  writeFileSync(out, JSON.stringify(bug));
  return out;
}

test("a replay that cannot be the session says so: a cut log, a recorder that failed, an event gone or refused, a file changed or missing", async () => {
  const model = join(dir, "changed.h5");
  copyFileSync(FRAMES.model, model);
  const { file } = await session("honest", { ...FRAMES, model }, [{ type: "setDeform", on: true }, RESULTS]);
  const found = async (name: string, edit: (b: BugFile) => void) => (await replayed(edited(file, name, edit))).findings;

  assert.match((await found("cut", (b) => (b.log.dropped.actions = 3))).join("\n"), /NOT THE WHOLE SESSION: the log let go of its 3 oldest gestures/);
  assert.match((await found("broken", (b) => (b.log.broken = "select: planted"))).join("\n"), /NOT THE WHOLE SESSION: the recorder failed in the window \(select: planted\)/);
  const gone = await found("gone", (b) => ((b.log.actions.find((a) => a.e.type === "setDeform")!.e as { type: string }).type = "setSomethingOld"));
  assert.match(gone.join("\n"), /today's app has no event "setSomethingOld"/);
  assert.ok(gone.some((f) => f.startsWith("deform.on is true in the session, false in the replay") && f.includes("against the session's")), "and the state it set is missed at the end");
  assert.match((await found("refused", (b) => (b.log.actions.push({ n: 9998, t: 9998, e: { type: "setTheme", theme: "dark" } })))).join("\n"), /changed something in the session, and nothing here/);
  assert.match((await found("throws", (b) => b.log.actions.push({ n: 9999, t: 9999, e: { type: "setContourField", source: "nodal", field: "gone", component: "gone" } }))).join("\n"), /the app threw on setContourField: setContourField: gone/);

  assert.match((await replayed(edited(file, "folded", (b) => (b.log.folded = 7)))).warnings.join("\n"), /the log folded 7 of its older drags and steps into where they ended/);
  const bug = readBug(file);
  assert.equal(otherBuild({ ...bug, app: { version: "1", commit: "abc" } }, "abc"), null);
  assert.match(otherBuild({ ...bug, app: { version: "1", commit: "abc" } }, "abd")!, /saved by the build abc, and this is abd/);
  assert.match(otherBuild({ ...bug, app: { version: "1", commit: "abc-dirty" } }, "abc-dirty")!, /saved by the build abc-dirty/);

  // The model rewritten since: a warning, with the size and the date. Not there: no replay, and which option names another.
  writeFileSync(model, Buffer.concat([readFileSync(model), Buffer.alloc(8)]));
  const r = await replayed(file);
  assert.match(r.warnings.join("\n"), /the model file changed\.h5 changed since the bug was saved: \d+ bytes then, \d+ now; written .* then, .* now/);
  rmSync(model);
  await assert.rejects(replayed(file), /the model file is not there: .*changed\.h5 \(give it with --model=<path>\)/);
  assert.deepEqual((await replayed(file, { model: FRAMES.model })).findings, [], "another file given in its place");
  assert.throws(() => readBug(edited(file, "other", (b) => ((b as { version: number }).version = 2))), /version 2 of the format; this replay reads version 1/);
});

test("a session that failed to open its results replays to the same failure", async () => {
  const results = join(dir, "broken.results.h5");
  writeFileSync(results, "not HDF5");
  const h = withThemeTarget(harness());
  const report = recordBugs(h.store, new EventTarget());
  h.effects.openSet({ model: FRAMES.model, results, geometry: null });
  await until(() => h.store.get().artifacts.results?.status === "failed" && h.store.get().artifacts.model?.status === "ready", "the failed open");
  h.store.dispatch({ type: "setTheme", theme: "light" });
  const bug = { ...JSON.parse(report().text), files: { model: { path: FRAMES.model, size: null, mtimeMs: null }, results: { path: results, size: null, mtimeMs: null } } } as BugFile;
  h.effects.dispose();
  h.host.close();
  assert.equal(bug.facts.files.results?.status, "failed");
  assert.deepEqual((await replayBug(bug, dir, { settleMs: 20_000 })).findings, []);
});

// The bugs kept as regressions: bugs/README.md says how to add one.
const BUGS = fileURLToPath(new URL("bugs/", import.meta.url));
for (const name of readdirSync(BUGS).filter((n) => n.endsWith(".apebug.json"))) {
  test(`the saved bug ${name} replays with nothing found`, async () => {
    const { findings, leads, warnings, timeline } = await replayed(join(BUGS, name));
    assert.ok(timeline.some((l) => l.includes("  > ")), "it has gestures to replay");
    assert.deepEqual([findings, leads], [[], []]);
    assert.deepEqual(warnings, [], "its fixtures are the ones it was saved on");
  });
}
