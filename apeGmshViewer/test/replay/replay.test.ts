// "Save this bug" end to end (ADR 0145 Amendment 1): a session on a fixture, recorded as the window records it
// (effects/bugReport.ts), saved through main's door (main/saveBug.ts) with the dialog stood in for, and replayed
// (replay.ts). A sound app has nothing found; a planted race and a planted layer that ignores its positions are named.

import assert from "node:assert/strict";
import { copyFileSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, test } from "node:test";
import { fileURLToPath } from "node:url";
import { followBugSaves, recordBugs } from "../../src/effects/bugReport.ts";
import type { StepAnswer } from "../../src/main/results.ts";
import { saveBug } from "../../src/main/saveBug.ts";
import type { BugFile } from "../../src/state/bugLog.ts";
import { asApp } from "../../src/state/store.ts";
import type { Event } from "../../src/state/types.ts";
import { harness, tick, until, withThemeTarget } from "../contour/harness.ts";
import { drawnBy, settle, viewportOver } from "../contract/headless.ts";
import { differences } from "../contract/sceneSnapshot.ts";
import { readBug, replayBug, replayFile, type ReplayOptions } from "./replay.ts";

const fixture = (n: string) => fileURLToPath(new URL(`../../fixtures/${n}`, import.meta.url));
const dir = mkdtempSync(join(tmpdir(), "apebug-"));
after(() => rmSync(dir, { recursive: true, force: true }));

/** A gesture, or several made in one tick; settled after each unless `burst`. */
type Doing = Event | Event[];

/** A session in the window's wiring: what it drew at its end, and the file it saved. */
async function session(name: string, model: string, results: string, doing: readonly Doing[]) {
  const h = withThemeTarget(harness());
  const page = new EventTarget();
  const report = recordBugs(h.store, page);
  const v = viewportOver(h);
  const out = join(dir, `${name}.apebug.json`);
  const off = followBugSaves(
    asApp(h.store),
    (text, suggested) =>
      saveBug(text, suggested, {
        cannotWrite: null,
        set: { model, results, geometry: null, user: null, workspace: null, particles: null },
        app: { version: "0.0.0", commit: null },
        picture: async () => new Uint8Array([1, 2, 3]),
        choose: async () => out,
      }),
    report,
  );
  try {
    h.effects.openSet({ model, results, geometry: null });
    await settle(h, v.viewport, "the files", () => v.frames.flush());
    await until(() => h.store.get().results !== null, "the results");
    for (const d of doing) {
      for (const e of Array.isArray(d) ? d : [d]) h.store.dispatch(e);
      await settle(h, v.viewport, "a gesture", () => v.frames.flush());
      await tick();
      v.frames.flush();
    }
    const scene = drawnBy(v.viewport), state = h.store.get();
    h.store.dispatch({ type: "saveBug" });
    await until(() => h.store.get().bug?.status !== "saving", "the save");
    assert.deepEqual(h.store.get().bug, { status: "saved", note: out });
    return { file: out, scene, state };
  } finally {
    off();
    v.dispose();
    h.effects.dispose();
    h.host.close();
  }
}

const FRAMES = [fixture("ladruno_hinges3d.h5"), fixture("ladruno_hinges3d.ladruno")] as const;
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
  const s = await session("varied", ...FRAMES, VARIED);
  const bug = readBug(s.file);
  assert.equal(bug.picture, "AQID");
  assert.ok(bug.log.actions.length >= VARIED.length, "the gestures are in the log");
  assert.equal(bug.files.model?.path, FRAMES[0]);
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

test("a planted race (an older step's read wins) is found, by the burst alone; a layer planted to ignore its positions is found against the fresh run", async () => {
  const deformed: Doing[] = [{ type: "setDeform", on: true }, { type: "setHinges", on: true }, RESULTS];
  const burst = await session("burst", ...FRAMES, [...deformed, [step(3), step(9)]]);
  assert.deepEqual((await replayed(burst.file)).findings, [], "sound without the plant");
  const raced = (await replayed(burst.file, { plant: olderStepWins })).findings;
  assert.ok(raced.some((f) => f.startsWith("the end of the recorded run against the settled one's: ")), `the two runs' ends differ: ${raced.join("\n")}`);
  assert.ok(!raced.some((f) => f.startsWith("settled run") || f.startsWith("the end of the settled run against the session's")), "one gesture at a time ends where the session did");

  const single = await session("single", ...FRAMES, [...deformed, step(3), step(9)]);
  assert.deepEqual((await replayed(single.file)).findings, [], "sound without the plant");
  const stale = (await replayed(single.file, { plant: hingesIgnorePositions })).findings;
  assert.ok(stale.some((f) => f.startsWith("the end of the settled run against a fresh run taken straight there: ") && f.includes("inge")), `the hinge layer is named: ${stale.join("\n")}`);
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
  copyFileSync(FRAMES[0], model);
  const { file } = await session("honest", model, FRAMES[1], [{ type: "setDeform", on: true }, RESULTS]);
  const found = async (name: string, edit: (b: BugFile) => void) => (await replayed(edited(file, name, edit))).findings;

  assert.match((await found("cut", (b) => (b.log.dropped.actions = 3))).join("\n"), /NOT THE WHOLE SESSION: the log let go of its 3 oldest gestures/);
  assert.match((await found("broken", (b) => (b.log.broken = "select: planted"))).join("\n"), /NOT THE WHOLE SESSION: the recorder failed in the window \(select: planted\)/);
  const gone = await found("gone", (b) => ((b.log.actions.find((a) => a.e.type === "setDeform")!.e as { type: string }).type = "setSomethingOld"));
  assert.match(gone.join("\n"), /today's app has no event "setSomethingOld"/);
  assert.ok(gone.some((f) => f.startsWith("the end of the settled run against the session's") && f.includes("deform.on")), "and the state it set is missed at the end");
  assert.match((await found("refused", (b) => (b.log.actions.push({ n: 9998, t: 9998, e: { type: "setTheme", theme: "dark" } })))).join("\n"), /changed something in the session, and nothing here/);
  assert.match((await found("throws", (b) => b.log.actions.push({ n: 9999, t: 9999, e: { type: "setContourField", source: "nodal", field: "gone", component: "gone" } }))).join("\n"), /threw: setContourField: gone/);

  // The model rewritten since: a warning, with the size and the date. Not there: no replay, and which option names another.
  writeFileSync(model, Buffer.concat([readFileSync(model), Buffer.alloc(8)]));
  const r = await replayed(file);
  assert.match(r.warnings.join("\n"), /the model file changed\.h5 changed since the bug was saved: \d+ bytes then, \d+ now; written .* then, .* now/);
  rmSync(model);
  await assert.rejects(replayed(file), /the model file is not there: .*changed\.h5 \(give it with --model=<path>\)/);
  assert.deepEqual((await replayed(file, { model: FRAMES[0] })).findings, [], "another file given in its place");
  assert.throws(() => readBug(edited(file, "other", (b) => ((b as { version: number }).version = 2))), /version 2 of the format; this replay reads version 1/);
});

test("a session that failed to open its results replays to the same failure", async () => {
  const results = join(dir, "broken.results.h5");
  writeFileSync(results, "not HDF5");
  const h = withThemeTarget(harness());
  const report = recordBugs(h.store, new EventTarget());
  h.effects.openSet({ model: FRAMES[0], results, geometry: null });
  await until(() => h.store.get().artifacts.results?.status === "failed" && h.store.get().artifacts.model?.status === "ready", "the failed open");
  h.store.dispatch({ type: "setTheme", theme: "light" });
  const bug = { ...JSON.parse(report().text), files: { model: { path: FRAMES[0], size: null, mtimeMs: null }, results: { path: results, size: null, mtimeMs: null } } } as BugFile;
  h.effects.dispose();
  h.host.close();
  assert.equal(bug.facts.files.results?.status, "failed");
  assert.deepEqual((await replayBug(bug, dir, { settleMs: 20_000 })).findings, []);
});

// The bugs kept as regressions: bugs/README.md says how to add one.
const BUGS = fileURLToPath(new URL("bugs/", import.meta.url));
for (const name of readdirSync(BUGS).filter((n) => n.endsWith(".apebug.json"))) {
  test(`the saved bug ${name} replays with nothing found`, async () => {
    const { findings, warnings, timeline } = await replayed(join(BUGS, name));
    assert.ok(timeline.some((l) => l.includes("  > ")), "it has gestures to replay");
    assert.deepEqual(findings, []);
    assert.deepEqual(warnings, [], "its fixtures are the ones it was saved on, and its end is compared with a fresh run");
  });
}
