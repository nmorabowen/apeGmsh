// A deck built with plain `ops` on an apeGmsh mesh (ADR 0133 Amendment 1): the model is a bare
// FEMData archive (no `/opensees`), the deck tags every element with its mesh id and adds a coupling
// beam the mesh does not have. `fixtures/rawdeck.{h5,ladruno}`, written by
// `tests/fixtures/ladruno/make_viewer_rawdeck_fixture.py` from a real fork run and stamped by the
// node proof. The OZIEL pushover in small: its shells, cracks and hinges must all show.

import assert from "node:assert/strict";
import { after, test } from "node:test";
import { fileURLToPath } from "node:url";
import { CracksLayer } from "../src/renderer/cracks.ts";
import { inactiveElements, resultsPairing } from "../src/state/activation.ts";
import { buildHinges3D, FILE_HINGE_INSET, fileHingeDecl, fileHingeSitesOf, hingeSitesIn, hingeSitesOf } from "../src/state/hinges.ts";
import { contourView, hingeHistoryWanted, hingeJoinOf, hingeViewOf } from "../src/state/selectors.ts";
import { opened, until } from "./contour/harness.ts";

const fixture = (name: string) => fileURLToPath(new URL(`../fixtures/${name}`, import.meta.url));
const h = await opened(fixture("rawdeck.h5"), fixture("rawdeck.ladruno"));
after(() => {
  h.effects.dispose();
  h.host.close();
});
const COUPLING = 21;
const last = h.store.get().results!.stages[0]!.time.length - 1;

async function atLast() {
  h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 0, step: last } });
  await until(() => {
    const d = h.effects.currentStep();
    return !!d && d.stage === 0 && d.step === last && (!h.store.get().hinges.on || d.hinges !== undefined);
  }, `step ${last}`);
  return h.effects.currentStep()!;
}

test("the file pairs by fem_hash and its element rows are FEM ids: the node proof's stamp", () => {
  const s = h.store.get();
  assert.deepEqual(resultsPairing(s), { state: "paired", by: "fem_hash" });
  assert.equal(s.results!.stages[0]!.elementIndexSpace, "fem");
  const join = hingeJoinOf(s);
  assert.ok(join.ok && join.space === "fem");
  assert.equal(join.byLadrunoId.get(COUPLING), undefined, "the coupling beam is no model element: its rows join nothing");
});

test("shell resultants and per-layer damage contour on the mesh", async () => {
  await atLast();
  h.store.dispatch({ type: "setColourBy", by: "contour" });
  for (const [field, component] of [
    ["section.force", "section.force/Mxx"],
    ["material.fiber.damage@max", "material.fiber.damage@max/d+"],
  ] as const) {
    h.store.dispatch({ type: "setContourField", field, component, source: "element" });
    await until(() => contourView(h.store.get()).state === "element", `the ${component} contour`);
  }
  h.store.dispatch({ type: "setColourBy", by: "group" });
});

test("the Cracks card reads the wall's crack pattern", async () => {
  const d = await atLast();
  h.store.dispatch({ type: "setCracks", on: true, minOpening: 0, style: "ticks" });
  await until(() => !!h.effects.currentStep()?.layers, "the layer step");
  const layer = new CracksLayer();
  try {
    assert.equal(layer.sync(h.store.get(), h.blobs, null, h.effects.currentStep() ?? d), true);
    assert.ok(layer.drawnShell.ticks > 0, JSON.stringify(layer.drawnShell));
  } finally {
    layer.dispose();
    h.store.dispatch({ type: "setCracks", on: false, style: "lines" });
  }
});

test("hinges come from the file: the column's base and both ends of the coupling beam, placed and coloured", async () => {
  h.store.dispatch({ type: "setHinges", on: true });
  const d = await atLast();
  const s = h.store.get();
  assert.equal(hingeSitesOf(s.decls).sites.length, 0, "the model declares none");
  const sites = hingeSitesIn(s);
  assert.equal(sites.fromFile, true);
  assert.deepEqual(
    sites.sites.map((x) => [x.decl, x.end, x.z !== null, x.y !== null]),
    [
      ["mesh/element/1", "i", true, false],
      [fileHingeDecl(COUPLING), "i", true, false],
      [fileHingeDecl(COUPLING), "j", true, false],
    ],
    "the upper column line has no hinge material: its rotations are zero, so it has no hinge",
  );
  const join = hingeJoinOf(s);
  const g = buildHinges3D(s, h.blobs, d.hinges!, join.ok ? (p) => join.byDeclPath.get(p) : null);
  assert.deepEqual([g.count, g.unplaced, g.noValue], [3, 0, 0]);
  const [x, y, z] = Array.from(g.positions.subarray(0, 3));
  assert.deepEqual([x, y], [3, 0]);
  assert.ok(Math.abs(z! - FILE_HINGE_INSET * 1.0) < 1e-6, `the column hinge is drawn ${FILE_HINGE_INSET} of its 1 m line above its base node: z = ${z}`);
  h.store.dispatch({ type: "setHinges", element: fileHingeDecl(COUPLING), end: "j" });
  assert.deepEqual(hingeHistoryWanted(h.store.get()), { path: s.results!.path, stage: 0, stageId: s.results!.stages[0]!.id, element: COUPLING });
  await until(() => hingeViewOf(h.store.get()).chart !== null, "the coupling beam's curve");
  const v = hingeViewOf(h.store.get());
  assert.equal(v.count, 3);
  assert.ok(v.notes.some((n) => n.startsWith("The model declares no hinges") && n.includes("does not say where along the element")), v.notes.join(" | "));
  assert.equal(v.siteText, `hinge at end j, position not recorded (drawn at xi = ${1 - FILE_HINGE_INSET})`);
  assert.ok(v.notes.some((n) => n.includes("declares no hinge material")), "no capacity without the material");
  h.store.dispatch({ type: "setHinges", on: false, element: null, end: "i" });
});

test("fileHingeSitesOf: an element with no nodes or no rotating end is left out; a model cell keeps its declaration", () => {
  const s = h.store.get();
  const out = fileHingeSitesOf(s.decls, {
    ids: [1, 7, 8, 99],
    nodes: [5, 11, Number.NaN, Number.NaN, 1, 2, 3, 4],
    types: ["LadrunoIMKBeam", "LadrunoIMKBeam", "LadrunoIMKBeam", "LadrunoIMKBeam"],
    live: [1 | 8, 3, 0, 4],
  });
  assert.deepEqual(
    out.sites.map((x) => [x.decl, x.end, x.xi, x.z !== null, x.y !== null, x.nodes]),
    [
      ["mesh/element/1", "i", FILE_HINGE_INSET, true, false, [5, 11]],
      ["mesh/element/1", "j", 1 - FILE_HINGE_INSET, false, true, [5, 11]],
      [fileHingeDecl(99), "i", FILE_HINGE_INSET, false, true, [3, 4]],
    ],
  );
});

test("on a results step the mesh cells the run did not have are not drawn; on the mesh phase every cell is", async () => {
  await atLast();
  const s = h.store.get();
  const listed = new Set(s.results!.stages[0]!.modelElements);
  assert.deepEqual([...listed].sort((a, b) => a - b), [1, 2, 3, 4, 5, 6, COUPLING], "the run's own MODEL/ELEMENTS");
  const m = inactiveElements(s)!;
  assert.ok(m, "a mask on the results step");
  s.mesh!.elements.forEach((p, i) => {
    const id = s.decls[p]!.element!.femId!;
    assert.equal(m.mask[i], listed.has(id) ? 0 : 1, `${p}: masked iff the run does not list it`);
  });
  assert.ok(m.hidden > 0 && m.hidden === m.inactive);
  h.store.dispatch({ type: "setPhase", at: { kind: "mesh" } });
  assert.equal(inactiveElements(h.store.get()), null, "off the results phases every cell is drawn");
});
