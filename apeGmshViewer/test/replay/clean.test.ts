// What the replay of a saved bug (replay.ts) says of a sound app: nothing. Sessions of single gestures an earlier replay
// blamed the app for, a model opened after another, files written again, and a seeded random walk on every fixture pair
// (test/contract/moves.ts), each recorded, saved, replayed and compared.

import assert from "node:assert/strict";
import { copyFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import type { Event } from "../../src/state/types.ts";
import { seedFor, walk } from "../contract/moves.ts";
import { readBug, replayBug, replayFile } from "./replay.ts";
import { dir, type Doing, type FileSet, fixture, session } from "./session.ts";

const pair = (stem: string, results = `${stem}.ladruno`): FileSet => ({ model: fixture(`${stem}.h5`), results: fixture(results) });
const repo = (n: string) => fileURLToPath(new URL(`../../../tests/fixtures/${n}`, import.meta.url));
const HINGES = pair("ladruno_hinges3d"), SPRINGS = pair("ladruno_springs3d"), SOLID = pair("contour_staged", "contour_staged.results.h5");
const RESULTS: Event = { type: "setPhase", at: { kind: "results", stage: 0, step: 0 } };
const UX: Event[] = [{ type: "setContourField", source: "nodal", field: "DISPLACEMENT", component: "DISPLACEMENT/Ux" }, { type: "setColourBy", by: "contour" }];
const CUT: Event[] = [{ type: "addClipPlane", normal: [1, 0, 0] }, { type: "setClipOffset", id: "plane-1", offset: 0.5 }];
const DEFORMED: Event = { type: "setDeform", on: true };
const step = (n: number): Event => ({ type: "setResultStep", step: n });

const SESSIONS: Record<string, [FileSet, Doing[]]> = {
  "the cut face off": [SOLID, [RESULTS, ...CUT, { type: "setCutFace", on: false }]],
  "a contour of an element field at the nodes": [pair("elem_mixed", "elem_mixed.results.h5"), [RESULTS, { type: "setContourField", source: "element", field: "stress", component: "stress_xx" }, { type: "setContourGauss", mode: "node" }, { type: "setColourBy", by: "contour" }]],
  "a plane's eye off": [SOLID, [RESULTS, ...CUT, { type: "setClipActive", id: "plane-1", active: false }]],
  "a plane's eye off and on, beside another": [SOLID, [RESULTS, ...CUT, { type: "addClipPlane", normal: [0, 1, 0] }, { type: "setClipActive", id: "plane-1", active: false }, { type: "setClipActive", id: "plane-1", active: true }]],
  "a plane's handle hidden": [SOLID, [RESULTS, ...CUT, { type: "setClipGizmo", id: "plane-1", visible: false }]],
  "two planes, the first removed": [SOLID, [RESULTS, ...CUT, { type: "addClipPlane", normal: [0, 1, 0] }, { type: "removeClipPlane", id: "plane-1" }]],
  "particles off": [{ model: null, results: repo("mpm/particles_v1m2.ladruno") }, [{ type: "setParticleOutput", output: 1 }, { type: "setParticlesOn", on: false }]],
  "the particles' grid on": [{ model: null, results: repo("mpm/particles_v1m2.ladruno") }, [{ type: "setParticleOutput", output: 1 }, { type: "setParticleGrid", on: true }]],
  "rigid blocks in the light theme": [{ model: null, results: repo("aem/fork_9b0265edc_v1m4/aem_2d_v1m4.ladruno") }, [{ type: "setAemOutput", output: 1 }, { type: "setTheme", theme: "light" }]],
  "a building's story": [{ model: fixture("building_grid.h5"), results: null }, [{ type: "chooseBuildingView", part: { kind: "story", index: 0 } }]],
  "a model coloured by contour, then another opened": [HINGES, [RESULTS, ...UX, { type: "setWorkspaceKind", kind: "nodes" }, (h) => h.effects.openSet({ ...SPRINGS, geometry: null }), RESULTS, { type: "setSprings", on: true }]],
  "a plane, the extrusion, an opacity and a hidden handle kept from an earlier model": [HINGES, [RESULTS, ...CUT, { type: "setClipGizmo", id: "plane-1", visible: false }, { type: "toggleExtrudeFrames", on: true }, { type: "setOpacity", value: 0.4 }, { type: "setTheme", theme: "light" }, (h) => h.effects.openSet({ ...SOLID, geometry: null }), RESULTS]],
  "a plane kept from an earlier model, the later one opened and nothing else": [SOLID, [...CUT, (h) => h.effects.openSet({ ...HINGES, geometry: null })]],
  "two planes alike, the cuts off": [pair("extrap_tet", "extrap_tet.results.h5"), [RESULTS, { type: "setApplyCuts", on: false }, { type: "addClipPlane", normal: [0, 0, 1] }, { type: "addClipPlane", normal: [0, 0, 1] }]],
  "a line diagram's scale, then hinges and springs deformed": [HINGES, [DEFORMED, RESULTS, { type: "setHinges", on: true }, { type: "setLineDiagram", on: true }, { type: "setLineDiagramScale", scale: 2 }, { type: "setSupports", on: true }, step(9), { type: "setDeformScale", scale: 7 }]],
  "a selection dropped under a line diagram": [HINGES, [RESULTS, { type: "setLineDiagram", on: true }, { type: "setLineDiagramScale", scale: 2 }, { type: "selectNodes", tags: [1, 2], mode: "replace" }, { type: "selectNodes", tags: [], mode: "replace" }]],
  "a card on and off": [SPRINGS, [RESULTS, DEFORMED, { type: "setSprings", on: true }, { type: "setNodes", on: true }, { type: "setSprings", on: false }]],
};
test("a sound app: one gesture and another", { concurrency: 4 }, async (t) => {
  await Promise.all(
    Object.entries(SESSIONS).map(([what, [files, doing]]) =>
      t.test(what, async () => {
        const r = await replayFile((await session(what.replace(/\W+/g, "-"), files, doing)).file, { settleMs: 20_000 });
        assert.deepEqual([r.findings, r.leads, r.warnings], [[], [], []]);
        assert.ok(r.compared.some((c) => c.includes("a new viewport")), "its end is compared with a new viewport's");
      }),
    ),
  );
});

test("a diagram that faces the camera, in a log that holds no pose: the new viewport looks from where the live one does", async () => {
  const bug = readBug((await session("faces", HINGES, [RESULTS, { type: "setLineDiagram", on: true }, { type: "setLineDiagramPlane", plane: "screen" }])).file);
  bug.log.actions = bug.log.actions.filter((a) => a.e.type !== "cameraMoved");
  assert.deepEqual((await replayBug(bug, dir, { settleMs: 20_000 })).findings, []);
});

test("files written again during the session are read again at the same place; what only the earlier ones explain is a warning", async () => {
  const model = join(dir, "again.h5"), results = join(dir, "again.ladruno");
  const written = (path: string, from: string): Doing => (h) => {
    copyFileSync(from, path);
    h.store.dispatch({ type: "fileChanged", path }, "app");
  };
  copyFileSync(HINGES.model!, model);
  copyFileSync(HINGES.results!, results);
  const s = await session("again", { model, results }, [
    RESULTS,
    step(8),
    (h) => h.store.dispatch({ type: "setHidden", hidden: true, decls: [h.store.get().mesh!.elements[0]!] }),
    { type: "selectNodes", tags: [1, 2], mode: "replace" },
    written(model, HINGES.model!),
    written(results, HINGES.results!),
    step(5),
  ]);
  assert.deepEqual([s.state.visibility.hidden, s.state.selection.nodes], [[], []], "a read model drops what was hidden and selected");
  const opts = { settleMs: 20_000 };
  assert.deepEqual((await replayFile(s.file, opts)).findings, []);

  // The earlier run had 100 steps: five of the gestures ask for one the file no longer has.
  const bug = readBug(s.file);
  const i = bug.log.actions.findIndex((a) => a.e.type === "setResultStep"), { n, t } = bug.log.actions[i]!;
  bug.log.actions.splice(i, 0, ...[1, 2, 3, 4, 5].map((k) => ({ n: n - 1 + k / 10, t, e: step(90 + k) })));
  const shorter = await replayBug(bug, dir, opts);
  assert.deepEqual(shorter.findings, []);
  assert.match(shorter.warnings.join("\n"), /the app threw on setResultStep: setResultStep: step 91 .*the earlier ones are gone/);
  assert.match(shorter.warnings.join("\n"), /2 more gestures \(setResultStep\) threw like that/);

  // The same gestures with no file written again: the run stops, and says how much it did not do.
  bug.log.answers = bug.log.answers.filter((x) => x.n < n);
  const stopped = await replayBug(bug, dir, opts);
  assert.equal(stopped.findings.filter((f) => f.startsWith("the app threw on setResultStep: ") && f.includes("(settled run, ")).length, 3);
  assert.match(stopped.findings.join("\n"), /stopped here: 3 gestures \(setResultStep\) threw; the \d+ that followed were not replayed/);
  assert.deepEqual(stopped.compared, []);
});

/** Every fixture pair: a results file and the model of its name (but the cut one, which does not open). */
const names = readdirSync(fixture(""));
const PAIRS = names.filter((r) => /\.(results\.h5|ladruno)$/.test(r) && !r.includes(".short.")).flatMap((r) => names.filter((m) => m === `${r.split(".")[0]}.h5`).map((m): [string, string] => [m, r]));
test(`a sound app: a seeded walk on each of the ${PAIRS.length} fixture pairs`, { concurrency: 4 }, async (t) => {
  assert.ok(PAIRS.length >= 25, String(PAIRS.length));
  await Promise.all(
    PAIRS.map(([model, results]) =>
      t.test(results, async () => {
        const ran: string[] = [];
        const s = await session(`walk-${results}`, { model: fixture(model), results: fixture(results) }, function* (state) {
          yield RESULTS;
          for (const m of walk(seedFor(2, results), 8, state)) {
            ran.push(m.what);
            yield m.events;
          }
        });
        const r = await replayFile(s.file, { settleMs: 20_000 });
        assert.deepEqual(r.findings, [], ran.join(" -> "));
      }),
    ),
  );
});
