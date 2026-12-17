// 3-D structural loading & prescribed-SP visualization tests:
// - OpenSees `/opensees/patterns` (global + staged) and neutral `/loads/{nodal,element,sp}`
// - Nodal forces (F), nodal moments (M), beam uniform/point combs, surface pressure arrows, and non-zero SPs (u0, theta0)
// - Stage activation, `remove_sp`, `role="support_reaction"` filtering, and `timeSeries` scaling λ(t)
// - Fail-closed 3-D beam `vecxz` checks and `baseUnits` unit conversion (`loadsUnitsOf`)
// - `LoadsLayer` (Three.js), `mountLoads` / `renderLoads` (`#loads` panel), and Patterns window `"show in 3D"` toggle

import assert from "node:assert/strict";
import { dirname, join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import * as THREE from "three";
import { withNodes } from "../src/effects.ts";
import { renderLoads } from "../src/panels/loads.ts";
import { view as patternsView } from "../src/panels/windows/patterns.ts";
import { openModel } from "../src/reader/node.ts";
import { ArrowLayer, LoadsLayer, screenArrow, SHAFT_MAX_PX, SHAFT_MIN_PX, SIZING_EXPR, SPACING_PER_HEAD } from "../src/renderer/loads.ts";
import { compiledShader } from "./compiledShader.ts";
import { BlobStore } from "../src/state/blobs.ts";
import { shownRuleOf } from "../src/state/kernels/visible.ts";
import { drew, synced } from "./sceneFeed.ts";
import { sampleCmap } from "../src/state/contour.ts";
import { loadModel } from "../src/state/load.ts";
import { ARROW, ARROW_STRIDE, COMB_STRIDE, expandArrows, loadsColourPalette, THIN_LEVELS, thinningLevels } from "../src/state/loads.ts";
import {
  activationNow,
  buildLoads3D,
  evaluatePatternSeriesFactor,
  inactiveElements,
  loadsSummaryOf,
  loadsUnitsOf,
  resultsPairing,
  spotlightViewOf,
} from "../src/state/selectors.ts";
import { SceneDigest } from "../src/renderer/sceneDigest.ts";
import { resolveStageSpanLoads } from "../src/state/spanLoads.ts";
import { initialState, reduce, type State } from "../src/state/store.ts";
import type { DefObject, Event, NeutralLoads, Table } from "../src/state/types.ts";

/** `buildLoads3D` with every element the state shows (the viewport hands it SceneInputs.drawn.shown). */
const loads3D = (s: State, b: BlobStore) => buildLoads3D(s, b, { shown: shownRuleOf(s) });

/** The geometry with its arrows drawn at their nominal size (`expandArrows`), a head 0.3 of the reference arrow long. */
const nominal3D = (s: State, b: BlobStore) => {
  const g = loads3D(s, b);
  return { ...g, ...expandArrows(g, g.refLen * 0.3) };
};

const fixtures = join(dirname(fileURLToPath(import.meta.url)), "..", "fixtures");

const shoeModel = await openModel(join(fixtures, "shoebuckle.h5"));
const shoeBlobs = new BlobStore();
const shoeLoad = withNodes(loadModel(shoeModel, shoeBlobs), shoeModel, shoeBlobs);
const shoeState: State = reduce(initialState, { type: "fileLoaded", artifact: "model", load: shoeLoad });

const defModel = await openModel(join(fixtures, "definitions.h5"));
const defBlobs = new BlobStore();
const defLoad = withNodes(loadModel(defModel, defBlobs), defModel, defBlobs);
const defState: State = reduce(initialState, { type: "fileLoaded", artifact: "model", load: defLoad });

test("mesh.nodes (withNodes) feeds buildLoads3D, which builds 3-D force arrows on shoebuckle.h5 and definitions.h5", () => {
  assert.ok(shoeState.mesh?.nodes, "mesh.nodes is populated by withNodes, as the app loads a model");
  assert.ok(shoeBlobs.has(shoeState.mesh!.nodes!.ids));
  assert.ok(shoeBlobs.has(shoeState.mesh!.nodes!.xyz));

  const shoeSummary = loadsSummaryOf(shoeState);
  assert.equal(shoeSummary.hasLoads, true);
  assert.ok(shoeSummary.counts.nodalForces > 0, "shoebuckle.h5 has nodal forces");

  const sOn = reduce(shoeState, { type: "setLoads", on: true });
  const geom = nominal3D(sOn, shoeBlobs);
  assert.ok(geom.nodalForceArrows > 0, "builds nodal force arrows on shoebuckle.h5");
  assert.ok(geom.linePositions.length > 0 && geom.linePositions.every(Number.isFinite));
  assert.ok(geom.conePositions.length > 0 && geom.conePositions.every(Number.isFinite));
  assert.ok(geom.maxForceMag > 0);
});

test("stage activation on definitions.h5: no stage shows the global pattern only, stage 0 adds gravity, stage 1 adds push; the neutral case stays off (#2385 F3)", () => {
  const defWithSeq: State = {
    ...defState,
    sequence: {
      status: "ready",
      version: "1.0.0",
      attrs: { staged: 1 },
      stages: {
        path: "/sequence/stages",
        columns: ["order", "name", "source"],
        rows: [
          [0, "gravity", "/opensees/stages/stage_000"],
          [1, "push", "/opensees/stages/stage_001"],
        ],
      },
      changes: { path: "/sequence/changes", columns: ["stage", "op", "what", "name", "count", "source"], rows: [] },
    },
  };

  // No stage selected: the global pattern only. Every stage at once, plus the neutral
  // case the bridge turned into #1, would count the same loads twice.
  const meshSummary = loadsSummaryOf(defWithSeq);
  assert.equal(meshSummary.hasLoads, true);
  assert.equal(meshSummary.activeStageLabel, "global patterns");
  assert.deepEqual(
    meshSummary.patterns.map((p) => [p.title, p.stageIndex, p.active]),
    [
      ["#1", -1, true],
      ["gravity", 0, false],
      ["push", 1, false],
      ["Pressure", -1, false],
    ],
  );

  // Select stage 0 (`gravity`): global (#1) and stage 0 (gravity) are active; push and the neutral case are not
  const stage0State = reduce(defWithSeq, { type: "selectStage", index: 0 });
  const sum0 = loadsSummaryOf(stage0State);
  assert.deepEqual(
    sum0.patterns.map((p) => [p.title, p.active]),
    [
      ["#1", true],
      ["gravity", true],
      ["push", false],
      ["Pressure", false],
    ],
  );

  // Select stage 1 (`push`): global (#1), stage 0 (gravity) and stage 1 (push) are active; the neutral case stays off
  const stage1State = reduce(defWithSeq, { type: "selectStage", index: 1 });
  const sum1 = loadsSummaryOf(stage1State);
  assert.deepEqual(
    sum1.patterns.map((p) => [p.title, p.active]),
    [
      ["#1", true],
      ["gravity", true],
      ["push", true],
      ["Pressure", false],
    ],
  );
});

test("nodal forces (F), nodal moments (M with double cones), non-zero SPs, support_reaction filtering, and stage remove_sp", () => {
  const n0 = Number(shoeModel.nodeIds[0]!);
  const n1 = Number(shoeModel.nodeIds[1]!);
  const n2 = Number(shoeModel.nodeIds[2]!);

  const loadsTable: Table = {
    path: "/opensees/patterns/Plain_1/loads",
    columns: ["node_id", "ndf", "forces", "target_kind", "target"],
    // Row 0: 6-DOF with both force [0, 0, -100] and moment [0, 50, 0]
    // Row 1: 3-DOF padded with NaN [25, 0, 0, NaN, NaN, NaN]
    rows: [
      [n0, 6, [0, 0, -100, 0, 50, 0], "node", String(n0)],
      [n1, 3, [25, 0, 0, Number.NaN, Number.NaN, Number.NaN], "node", String(n1)],
    ],
  };
  const spsTable: Table = {
    path: "/opensees/patterns/Plain_1/sps",
    columns: ["node_id", "dof", "value", "target_kind", "target"],
    // Row 0: homogeneous fixity (value = 0) -> must be ignored
    // Row 1: prescribed displacement u_x = 0.02 -> must be drawn
    // Row 2: prescribed displacement u_z = -0.01 on n2 -> removed in stage 1 by remove_sp
    rows: [
      [n0, 1, 0, "node", String(n0)],
      [n1, 1, 0.02, "node", String(n1)],
      [n2, 3, -0.01, "node", String(n2)],
    ],
  };
  const holdPat: DefObject = {
    groupName: "Plain_99",
    path: "/opensees/patterns/Plain_99",
    type: "Plain",
    tag: 99,
    params: [1],
    attrs: { role: "support_reaction" },
    tables: {
      sp_holds: {
        path: "/opensees/patterns/Plain_99/sp_holds",
        columns: ["col_0", "col_1"],
        rows: [[n0, 2]],
      },
    },
  };

  const customDefs: NonNullable<State["definitions"]> = {
    ...shoeState.definitions!,
    patterns: [
      {
        groupName: "Plain_1",
        path: "/opensees/patterns/Plain_1",
        type: "Plain",
        tag: 1,
        params: [1],
        attrs: {},
        tables: { loads: loadsTable, sps: spsTable },
      },
      holdPat,
    ],
    stages: [
      {
        index: 0,
        name: "stage_0",
        path: "/opensees/stages/stage_000",
        attrs: {},
        analysis: null,
        patterns: [],
        recorders: [],
        bcs: { fix: null, mass: null },
        removeSp: null,
        other: [],
      },
      {
        index: 1,
        name: "stage_1",
        path: "/opensees/stages/stage_001",
        attrs: {},
        analysis: null,
        patterns: [],
        recorders: [],
        bcs: { fix: null, mass: null },
        removeSp: {
          path: "/opensees/stages/stage_001/remove_sp",
          columns: ["col_0", "col_1"],
          rows: [[n2, 3]],
        },
        other: ["remove_sp"],
      },
    ],
  };

  let s: State = {
    ...shoeState,
    definitions: customDefs,
    neutralLoads: null,
    sequence: {
      status: "ready",
      version: "1.0.0",
      attrs: { staged: 1 },
      stages: {
        path: "/sequence/stages",
        columns: ["order", "name", "source"],
        rows: [
          [0, "stage_0", "/opensees/stages/stage_000"],
          [1, "stage_1", "/opensees/stages/stage_001"],
        ],
      },
      changes: { path: "/sequence/changes", columns: ["stage", "op", "what", "name", "count", "source"], rows: [] },
    },
  };
  s = reduce(s, { type: "setLoads", on: true });

  // On stage 0 (before stage 1 remove_sp): both non-zero SP vectors are active
  const sStage0 = reduce(s, { type: "selectStage", index: 0 });
  const geomStage0 = nominal3D(sStage0, shoeBlobs);
  assert.equal(geomStage0.nodalForceArrows, 2, "2 nodal force vectors");
  assert.equal(geomStage0.nodalMomentArrows, 1, "1 nodal moment vector");
  assert.equal(geomStage0.spArrows, 2, "2 non-zero SP vectors on stage 0 (homogeneous 0 skipped, support_reaction excluded)");
  assert.equal(geomStage0.maxForceMag, 100);
  assert.equal(geomStage0.maxMomentMag, 50);
  assert.equal(geomStage0.maxSpMag, 0.02);

  // On stage 1: remove_sp removes [n2, 3], leaving only 1 SP arrow
  const sStage1 = reduce(s, { type: "selectStage", index: 1 });
  const geomStage1 = nominal3D(sStage1, shoeBlobs);
  assert.equal(geomStage1.spArrows, 1, "stage 1 remove_sp removes the [n2, 3] SP constraint");

  // Enabling includeSupportReactions adds the sp_holds arrow from holdPat
  const sWithHolds = reduce(sStage1, { type: "setLoads", includeSupportReactions: true });
  const geomHolds = nominal3D(sWithHolds, shoeBlobs);
  assert.equal(geomHolds.spArrows, 2, "includeSupportReactions=true adds the sp_holds entry");
});

test("distributed element loads: beamUniform (2D and 3D with vecxz vs fail-closed missing vecxz), beamPoint, and surfacePressure", () => {
  const firstElemPath = shoeState.mesh!.elements[0]!;
  const firstElemDecl = shoeState.decls[firstElemPath]!;
  const firstOpsTag = firstElemDecl.element!.metas[0]!.tag;

  const elemLoadsTable: Table = {
    path: "/opensees/patterns/Plain_1/element_loads",
    columns: ["col_0", "col_1", "col_2", "col_3", "col_4", "col_5", "col_6"],
    // As `_write_pattern_ele_loads` writes them (h5-schema.md): string tokens, ""-padded.
    // Row 0: -beamUniform wy=-10, wx=0 on element firstOpsTag
    // Row 1: -beamPoint Py=-25, xL=0.5, Px=0 on element firstOpsTag
    rows: [
      ["-ele", `${firstOpsTag}`, "-type", "-beamUniform", "-10.0", "0.0", ""],
      ["-ele", `${firstOpsTag}`, "-type", "-beamPoint", "-25.0", "0.5", "0.0"],
    ],
  };

  const s2d: State = reduce(
    {
      ...shoeState,
      ndm: { ndm: 2, source: "test" },
      neutralLoads: null,
      definitions: {
        ...shoeState.definitions!,
        stages: [],
        patterns: [
          {
            groupName: "Plain_1",
            path: "/opensees/patterns/Plain_1",
            type: "Plain",
            tag: 1,
            params: [1],
            attrs: {},
            tables: { element_loads: elemLoadsTable },
          },
        ],
      },
    },
    { type: "setLoads", on: true },
  );

  const geom2d = nominal3D(s2d, shoeBlobs);
  assert.ok(geom2d.elementLoadArrows >= 5, "beamUniform (5 station arrows) + beamPoint (1 arrow)");
  assert.equal(geom2d.notice, null);
  assert.equal(geom2d.maxElementLoadMag, 25);

  // In 3-D (ndm=3), if an element lacks a geomTransf vecxz, buildLoads3D refuses that beam's local load with an explicit notice
  const s3dNoVecxz: State = {
    ...s2d,
    ndm: { ndm: 3, source: "test" },
  };
  const geom3dRefused = nominal3D(s3dNoVecxz, shoeBlobs);
  assert.equal(geom3dRefused.elementLoadArrows, 0, "3-D beam without vecxz is refused, never drawn with a guessed frame");
  assert.match(geom3dRefused.notice ?? "", /missing geomTransf vecxz/);

  // In 3-D (ndm=3) WITH a valid non-parallel geomTransf vecxz, buildLoads3D draws the beam loads cleanly
  const s3dWithVecxz: State = {
    ...s3dNoVecxz,
    decls: {
      ...s3dNoVecxz.decls,
      "opensees/geomTransf/1": {
        path: "opensees/geomTransf/1",
        kind: "geomTransf",
        name: "gt1",
        nameSource: "test",
        type: "Linear",
        tag: 1,
        h5: "/opensees/geomTransf/Linear_1",
        params: [0, 0, 1],
        refs: {},
        links: {},
        fields: [{ label: "vecxz", value: "[0, 0, 1]", source: "test", interpreted: false }],
        problems: [],
      },
      [firstElemPath]: {
        ...firstElemDecl,
        refs: { ...firstElemDecl.refs, transfTag: "opensees/geomTransf/1" },
      },
    },
  };
  const geom3dValid = nominal3D(s3dWithVecxz, shoeBlobs);
  assert.equal(geom3dValid.elementLoadArrows, 6, "3-D beam with valid vecxz draws 5 uniform comb arrows + 1 point load arrow");
  assert.equal(geom3dValid.notice, null);
});

// `fixtures/loads3d.h5` is written by apeGmsh's own resolver and `to_h5`
// (`fixtures/make_loads_fixtures.py`), so these cases read the writer's real
// layout: `element_id/load_type/params_json`, `node_id/force_xyz`, `node_id/dof/value`.
const l3Model = await openModel(join(fixtures, "loads3d.h5"));
const l3Blobs = new BlobStore();
const l3State: State = reduce(
  reduce(initialState, { type: "fileLoaded", artifact: "model", load: withNodes(loadModel(l3Model, l3Blobs), l3Model, l3Blobs) }),
  { type: "setLoads", on: true },
);
const onlyCase = (name: string): State => reduce(l3State, { type: "setLoads", selectedPatterns: [`neutral:${name}`] });

/** Every drawn vertex lying on the element's chord sits at x/L in [lo, hi]. */
function assertTipsWithin(g: { linePositions: Float32Array; conePositions: Float32Array }, decl: Parameters<typeof elementNodeCoords>[0], lo: number, hi: number): void {
  const nodes = elementNodeCoords(decl);
  const [a, b] = [nodes[0]!, nodes[nodes.length - 1]!];
  const L = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
  const us: number[] = [];
  for (const buf of [g.linePositions, g.conePositions]) {
    for (let i = 0; i < buf.length; i += 3) {
      const r = [buf[i]! - a[0], buf[i + 1]! - a[1], buf[i + 2]! - a[2]];
      const u = (r[0]! * (b[0] - a[0]) + r[1]! * (b[1] - a[1]) + r[2]! * (b[2] - a[2])) / (L * L);
      const off = Math.hypot(r[0]! - u * (b[0] - a[0]), r[1]! - u * (b[1] - a[1]), r[2]! - u * (b[2] - a[2]));
      if (off < 1e-6 * L) us.push(u);
    }
  }
  assert.ok(us.length > 0, "the arrows touch the element");
  assert.ok(Math.min(...us) > lo - 1e-6 && Math.max(...us) < hi + 1e-6, `tips in [${lo}, ${hi}], got [${Math.min(...us)}, ${Math.max(...us)}]`);
}

/** `s` with a geomTransf (vecxz (0, 0, 1)) on shoebuckle's first element. */
function withVecxz(s: State): State {
  const path = s.mesh!.elements[0]!;
  const d = s.decls[path]!;
  return {
    ...s,
    decls: {
      ...s.decls,
      "opensees/geomTransf/1": {
        path: "opensees/geomTransf/1",
        kind: "geomTransf",
        name: "gt1",
        nameSource: "test",
        type: "Linear",
        tag: 1,
        h5: "/opensees/geomTransf/Linear_1",
        params: [0, 0, 1],
        refs: {},
        links: {},
        fields: [{ label: "vecxz", value: "[0, 0, 1]", source: "test", interpreted: false }],
        problems: [],
      },
      [path]: { ...d, refs: { ...d.refs, transfTag: "opensees/geomTransf/1" } },
    },
  };
}

/** Node coordinates of an element decl, in connectivity order, from the model's node table. */
function elementNodeCoords(d: { element?: { femId: number | null; inlineNodes?: readonly number[] | null } | null }): [number, number, number][] {
  const femId = d.element!.femId;
  let ids: number[] = [...(d.element!.inlineNodes ?? [])];
  if (ids.length === 0) {
    for (const blk of shoeModel.blocks) {
      const row = Array.from(blk.ids).indexOf(femId!);
      if (row >= 0) ids = Array.from(blk.connectivity.subarray(row * blk.npe, (row + 1) * blk.npe));
    }
  }
  const tags = Array.from(shoeModel.nodeIds);
  return ids.map((id) => {
    const k = tags.indexOf(id);
    return [shoeModel.nodeCoords[3 * k]!, shoeModel.nodeCoords[3 * k + 1]!, shoeModel.nodeCoords[3 * k + 2]!];
  });
}

/** Unit directions of the drawn line segments (arrow shafts and comb profile bars), rounded, with their x range. */
function segmentDirs(lp: Float32Array): Map<string, { n: number; xMin: number; xMax: number }> {
  const out = new Map<string, { n: number; xMin: number; xMax: number }>();
  for (let i = 0; i < lp.length; i += 6) {
    const d = [lp[i + 3]! - lp[i]!, lp[i + 4]! - lp[i + 1]!, lp[i + 5]! - lp[i + 2]!];
    const n = Math.hypot(d[0]!, d[1]!, d[2]!) || 1;
    const key = d.map((v) => (Math.abs(v / n) < 1e-6 ? 0 : Math.round((v / n) * 100) / 100)).join(",");
    const cur = out.get(key) ?? { n: 0, xMin: Infinity, xMax: -Infinity };
    out.set(key, { n: cur.n + 1, xMin: Math.min(cur.xMin, lp[i]!), xMax: Math.max(cur.xMax, lp[i]!) });
  }
  return out;
}

test("neutral beamUniform wx/wy/wz are GLOBAL: gravity on the X girder points -Z, wind on the Z column points +X (#2385 F1)", () => {
  const dead = nominal3D(reduce(onlyCase("dead"), { type: "setLoads", showElementLoads: true }), l3Blobs);
  const deadDirs = segmentDirs(dead.linePositions);
  assert.ok((deadDirs.get("0,0,-1")?.n ?? 0) >= 5, "the girder's comb arrows point -Z");
  assert.equal(deadDirs.has("0,-1,0"), false, "nothing is drawn along -Y (the local [wy,wz,wx] decode drew wz=-10 there)");
  assert.deepEqual([...deadDirs.keys()].sort(), ["0,0,-1", "1,0,0"], "only -Z arrows and the +X profile bar along the girder");
  assert.equal(dead.notice, null, "a global neutral load needs no vecxz");

  const wind = nominal3D(onlyCase("wind"), l3Blobs);
  const windDirs = segmentDirs(wind.linePositions);
  assert.ok((windDirs.get("1,0,0")?.n ?? 0) >= 5, "the column's comb arrows point +X, across the column");
  assert.deepEqual([...windDirs.keys()].sort(), ["0,0,1", "1,0,0"], "only +X arrows and the +Z profile bar along the column");
  assert.equal(loadsSummaryOf(onlyCase("wind")).peaks.beamUniform, 5);
});

test("neutral beamUniform trapezoid: wx_end/aL/bL are drawn over [aL, bL] with the end magnitude (#2385 F1)", () => {
  const s = onlyCase("trap");
  assert.equal(loadsSummaryOf(s).peaks.beamUniform, 20, "the peak is the trapezoid's larger end, 20");
  const arrows = segmentDirs(nominal3D(s, l3Blobs).linePositions).get("0,0,-1");
  assert.ok(arrows && arrows.n > 0, "the trapezoid points -Z");
  // The resolver gives every girder element the span x/L in [0.25, 0.75]: no tick sits on the girder's ends.
  assert.ok(arrows.xMin > 1e-6 && arrows.xMax < 4 - 1e-6, `ticks inside the span, got x in [${arrows.xMin}, ${arrows.xMax}]`);
});

test("neutral surfacePressure is typed by load_type (p=7 into the slab, not a beamUniform of 1), bodyForce gets a notice (#2385 F2)", () => {
  const tri = l3Model.blocks.find((b) => b.alias === "tri3");
  assert.ok(tri);
  const nTri = tri.ids.length;
  const dead = onlyCase("dead");
  const sum = loadsSummaryOf(dead);
  assert.equal(sum.counts.surfacePressure, nTri, "one surfacePressure per slab triangle");
  assert.equal(sum.peaks.surfacePressure, 7);
  assert.equal(sum.peaks.beamUniform, 10, "the pressure's direction key no longer turns it into a unit beamUniform");
  assert.equal(sum.counts.beamUniform + sum.counts.surfacePressure, sum.counts.elementLoads);
  assert.equal(nominal3D(dead, l3Blobs).surfacePressureCount, nTri);

  const self = onlyCase("self");
  const selfSum = loadsSummaryOf(self);
  assert.equal(selfSum.patterns.find((p) => p.id === "neutral:self")!.counts.elementLoads, nTri, "the case is listed with its records");
  assert.match(selfSum.notice ?? "", new RegExp(`${nTri} bodyForce in self`));
  const selfGeom = nominal3D(self, l3Blobs);
  assert.equal(selfGeom.elementLoadArrows, 0);
  assert.match(selfGeom.notice ?? "", /bodyForce in self/, "the drawing says what it left out");

  // A traction (normal: false) is not a pressure: it is named, not drawn along the face normal.
  const traction = onlyCase("wind_slab");
  assert.match(loadsSummaryOf(traction).notice ?? "", new RegExp(`${nTri} surface traction/shear in wind_slab`));
  const tractionGeom = nominal3D(traction, l3Blobs);
  assert.equal(tractionGeom.elementLoadArrows, 0);
  assert.equal(tractionGeom.surfacePressureCount, 0);
});

test("neutral nodal force and prescribed SP from the writer's node_id/force_xyz and node_id/dof/value columns", () => {
  const s = onlyCase("point");
  const sum = loadsSummaryOf(s);
  assert.equal(sum.counts.nodalForces, 1);
  assert.equal(sum.peaks.nodalForce, 3);
  assert.equal(sum.counts.sps, 1);
  assert.equal(sum.counts.spTranslations, 1);
  assert.equal(sum.peaks.spTranslation, 0.005);
  const g = nominal3D(s, l3Blobs);
  assert.equal(g.nodalForceArrows, 1);
  assert.equal(g.spArrows, 1);
});

test("no double counting: with an OpenSees pattern present the neutral cases start off; shoebuckle peaks at 625 on node 102 (#2385 F3)", () => {
  const sum = loadsSummaryOf(shoeState);
  assert.deepEqual(
    sum.patterns.map((p) => [p.id, p.active]),
    [
      ["/opensees/patterns/Plain_1", true],
      ["neutral:Pressure", false],
    ],
  );
  assert.equal(sum.counts.nodalForces, 124, "Plain_1's 124 forces, not 248");
  assert.ok(Math.abs(sum.peaks.nodalForce - 625) < 1e-9, `peak ${sum.peaks.nodalForce}, not 1250`);

  // The 625 is node 102's force in the archive, and no node carries more.
  const t = shoeModel.loads!.nodal["Pressure"]!;
  const fOf = (r: readonly unknown[]): number => Math.hypot(...(r[t.columns.indexOf("force_xyz")] as number[]));
  const row102 = t.rows.find((r) => r[t.columns.indexOf("node_id")] === 102);
  assert.ok(row102);
  assert.ok(Math.abs(fOf(row102) - 625) < 1e-9);
  assert.ok(t.rows.every((r) => fOf(r) <= 625 + 1e-9));

  // Picking the neutral case alone still shows it.
  const neutralOnly = loadsSummaryOf(reduce(shoeState, { type: "setLoads", selectedPatterns: ["neutral:Pressure"] }));
  assert.equal(neutralOnly.counts.nodalForces, 124);
});

/**
 * One OpenSees pattern holding `element_loads` rows as `_write_pattern_ele_loads`
 * writes them: the record's args as strings (`repr` of the numbers), padded with "".
 */
function opsElementLoadsState(base: State, ndm: 2 | 3, args: readonly (string | number)[][]): State {
  const width = Math.max(...args.map((a) => a.length));
  const rows = args.map((a) => [...a.map((v) => (typeof v === "string" ? v : Number.isInteger(v) ? `${v}` : String(v))), ...Array(width - a.length).fill("")]);
  return reduce(
    {
      ...base,
      ndm: { ndm, source: "test" },
      neutralLoads: null,
      definitions: {
        ...base.definitions!,
        stages: [],
        patterns: [
          {
            groupName: "Plain_1",
            path: "/opensees/patterns/Plain_1",
            type: "Plain",
            tag: 1,
            params: [1],
            attrs: {},
            tables: { element_loads: { path: "/opensees/patterns/Plain_1/element_loads", columns: rows[0]!.map((_, i) => `col_${i}`), rows } },
          },
        ],
      },
    },
    { type: "setLoads", on: true },
  );
}

test("W4d #2843: the loads overlay hides an inactive element's load by the results stage's program name, never its display name", () => {
  const tag = shoeState.decls[shoeState.mesh!.elements[0]!]!.element!.metas[0]!.tag;
  const OWNED = "/opensees/stages/stage_001/owned_element_ids";
  const loaded = opsElementLoadsState(shoeState, 2, [["-ele", tag, "-type", "-beamUniform", "-10.0", "0.0"]]);
  // /sequence: the element is activated by stage "b", so it is inactive at stage "a".
  const staged: State = {
    ...loaded,
    sequence: {
      status: "ready",
      version: "1.0.0",
      attrs: { staged: 1 },
      stages: { path: "/sequence/stages", columns: ["order", "name", "source"], rows: [[0, "a", "/opensees/stages/stage_000"], [1, "b", "/opensees/stages/stage_001"]] },
      changes: { path: "/sequence/changes", columns: ["stage", "op", "what", "name", "count", "source"], rows: [[1, "activate", "element", "", 1, OWNED]] },
    },
    stageElements: { status: "ready", sets: { [OWNED]: [tag] } },
  };
  const onResults = (name: string, programName: string): State => ({
    ...staged,
    results: {
      path: "staged.ladruno",
      version: "1.0.0",
      sourceType: "ladruno",
      lineage: null,
      partial: null,
      stages: [{ id: "stage_0", name, programName, kind: "static", time: [1], nodal: [], refusedNodal: [], gauss: [], unread: [] }],
      unavailableZones: [],
      openseesVersion: null,
      programDecl: null,
    },
    phase: { axis: [{ kind: "mesh" }, { kind: "results", stage: 0, step: 0 }], at: { kind: "results", stage: 0, step: 0 } },
  });
  assert.equal(nominal3D(staged, shoeBlobs).maxElementLoadMag, 10, "precondition: the load is drawn off the results phases");
  // Shown as "Base load", program stage "a": the element is inactive, so its load is not drawn.
  // Matched on the display name, "Base load" pairs with no /sequence stage and the load would be drawn.
  assert.equal(nominal3D(onResults("Base load", "a"), shoeBlobs).maxElementLoadMag, 0);
  assert.equal(nominal3D(onResults("Base load", "b"), shoeBlobs).maxElementLoadMag, 10, "active at stage b");
  // Shown as "a" but program stage "b": active, never the display name's stage.
  assert.equal(nominal3D(onResults("a", "b"), shoeBlobs).maxElementLoadMag, 10);
});

test("OpenSees-pattern beamUniform: the emitter's aL/bL and end values are decoded, not read as wz/wx (#2385 review 2)", () => {
  const decl = shoeState.decls[shoeState.mesh!.elements[0]!]!;
  const tag = decl.element!.metas[0]!.tag;
  // `_beam_uniform_args`, 2-D trapezoid: wy wx aL bL wy_b wx_b
  const s2 = opsElementLoadsState(shoeState, 2, [["-ele", tag, "-type", "-beamUniform", "-10.0", "0.0", "0.25", "0.75", "-20.0", "0.0"]]);
  const sum2 = loadsSummaryOf(s2);
  assert.equal(sum2.counts.beamUniform, 1);
  assert.equal(sum2.peaks.beamUniform, 20, "the larger end, not |(-10, aL read as wx)|");
  assert.equal(sum2.notice, null);
  const g2 = nominal3D(s2, shoeBlobs);
  assert.equal(g2.maxElementLoadMag, 20);

  // The ticks sit on the element over x/L in [0.25, 0.75] only.
  assertTipsWithin(g2, decl, 0.25, 0.75);

  // 3-D trapezoid: wy wz wx aL bL wy_b wz_b wx_b
  const s3 = opsElementLoadsState(shoeState, 3, [["-ele", tag, "-type", "-beamUniform", "-10.0", "-4.0", "1.0", "0.1", "0.9", "-20.0", "-8.0", "2.0"]]);
  assert.ok(Math.abs(loadsSummaryOf(s3).peaks.beamUniform - Math.hypot(20, 8, 2)) < 1e-9);

  // 3-D partial span (wy wz wx aL bL) on a beam with a vecxz: drawn over [0.2, 0.8] only.
  const s3span = withVecxz(opsElementLoadsState(shoeState, 3, [["-ele", tag, "-type", "-beamUniform", "-10.0", "0.0", "0.0", "0.2", "0.8"]]));
  const g3 = nominal3D(s3span, shoeBlobs);
  assert.equal(g3.notice, null);
  assertTipsWithin(g3, decl, 0.2, 0.8);

  // A transverse load only at the trapezoid's end still needs the vecxz, and says so without one.
  const endOnly = opsElementLoadsState(shoeState, 3, [["-ele", tag, "-type", "-beamUniform", "0.0", "0.0", "1.0", "0.0", "1.0", "-5.0", "0.0", "1.0"]]);
  assert.match(loadsSummaryOf(endOnly).notice ?? "", /missing geomTransf vecxz/);

  // A count OpenSees' two interpreters read differently is named, not guessed (state/eleLoad.ts).
  const bad = opsElementLoadsState(shoeState, 2, [["-ele", tag, "-type", "-beamUniform", "-10.0", "0.0", "0.25", "0.75", "-20.0"]]);
  assert.match(loadsSummaryOf(bad).notice ?? "", /2-D beamUniform with 5 values \(OpenSees\.exe and openseespy read its missing end values differently\)/);
});

test("OpenSees-pattern element loads the drawing cannot place are named: selfWeight on a beam, an element not in the mesh, an unknown -type (#2385 review 3)", () => {
  const tag = shoeState.decls[shoeState.mesh!.elements[0]!]!.element!.metas[0]!.tag;
  // The bridge's row for `p.self_weight(...)` on beams.
  const sw = opsElementLoadsState(shoeState, 2, [["-ele", tag, "-type", "-selfWeight", "0.0", "-1.0", "0.0"]]);
  assert.match(loadsSummaryOf(sw).notice ?? "", /1 bodyForce on a line element in Plain_1/);
  assert.equal(nominal3D(sw, shoeBlobs).linePositions.length, 0);

  const missing = opsElementLoadsState(shoeState, 2, [["-ele", 987654321, "-type", "-beamUniform", "-10.0", "0.0"]]);
  assert.match(loadsSummaryOf(missing).notice ?? "", /1 element load on no element in the mesh in Plain_1/);

  const unknown = opsElementLoadsState(shoeState, 2, [["-ele", tag, "-type", "-beamThermal", "1.0", "2.0"]]);
  const uSum = loadsSummaryOf(unknown);
  assert.match(uSum.notice ?? "", /1 beamThermal in Plain_1/);
  assert.equal(uSum.patterns[0]!.counts.elementLoads, 1);
});

test("VR1-b #3161: the arrows decode eleLoad rows as OpenSees does, and name every row they refuse", () => {
  const decl = shoeState.decls[shoeState.mesh!.elements[0]!]!;
  const tag = decl.element!.metas[0]!.tag;
  const one = (ndm: 2 | 3, ...rest: (string | number)[]) => opsElementLoadsState(shoeState, ndm, [["-ele", tag, "-type", ...rest]]);
  const drawn = (s: State, peak: number, what: string) => {
    const sum = loadsSummaryOf(s);
    assert.equal(sum.counts.beamUniform, 1, `${what}: ${sum.notice}`);
    assert.ok(Math.abs(sum.peaks.beamUniform - peak) < 1e-9, `${what}: peak ${sum.peaks.beamUniform}, not ${peak}`);
    assert.equal(sum.notice, null, what);
  };
  const named = (s: State, re: RegExp, what: string) => {
    const sum = loadsSummaryOf(s);
    assert.equal(sum.counts.beamUniform + sum.counts.beamPoint, 0, `${what} is not drawn`);
    assert.match(sum.notice ?? "", re, what);
  };

  // 2-D with 1, 2, 3 and 4 values: wy | wy wx | wy wx aL | wy wx aL bL.
  drawn(one(2, "-beamUniform", "-10.0"), 10, "2-D wy");
  drawn(one(2, "-beamUniform", "-10.0", "2.0"), Math.hypot(10, 2), "2-D wy wx");
  drawn(one(2, "-beamUniform", "-10.0", "2.0", "0.5"), Math.hypot(10, 2), "2-D wy wx aL");
  drawn(one(2, "-beamUniform", "-10.0", "2.0", "0.25", "0.75"), Math.hypot(10, 2), "2-D wy wx aL bL");
  // 3-D with 2, 3, 4, 5 and 8 values.
  drawn(withVecxz(one(3, "-beamUniform", "-10.0", "-4.0")), Math.hypot(10, 4), "3-D wy wz");
  drawn(withVecxz(one(3, "-beamUniform", "-10.0", "-4.0", "1.0")), Math.hypot(10, 4, 1), "3-D wy wz wx");
  drawn(withVecxz(one(3, "-beamUniform", "-10.0", "-4.0", "1.0", "0.1", "0.9")), Math.hypot(10, 4, 1), "3-D wy wz wx aL bL");
  drawn(withVecxz(one(3, "-beamUniform", "-10.0", "-4.0", "1.0", "0.5")), Math.hypot(10, 4, 1), "3-D wy wz wx aL");
  drawn(withVecxz(one(3, "-beamUniform", "-2.0", "-3.0", "0.5", "0.1", "0.9", "-6.0", "-9.0", "1.5")), Math.hypot(6, 9, 1.5), "3-D 8 values");

  // OpenSees reads 8 values in one order: the old "Tcl/C++ order" row has aL=0.9, bL=-6 there.
  named(one(3, "-beamUniform", "-2.0", "-9.0", "0.1", "0.9", "-6.0", "-3.0", "0.5", "1.5"), /1 beamUniform span aL=0\.9, bL=-6 \(OpenSees needs 0 <= aL < bL <= 1\) in Plain_1/, "Tcl-order row");
  // OpenSees refuses a 3-D row with only wy.
  named(one(3, "-beamUniform", "-10.0"), /1 3-D beamUniform with 1 value \(OpenSees needs wy wz\) in Plain_1/, "3-D wy only");
  // A non-numeric token refuses the row; it was dropped before, and -10 drawn.
  named(one(2, "-beamUniform", "-10.0", "abc"), /1 beamUniform value 'abc' is not a number in Plain_1/, "non-numeric");
  // -range a > b, and a range over the cap.
  named(opsElementLoadsState(shoeState, 2, [["-range", 5, 3, "-type", "-beamUniform", "-10.0"]]), /eleLoad -range 5 3 names no element \(start > end\)/, "a > b");
  named(opsElementLoadsState(shoeState, 2, [["-range", 1, 200000, "-type", "-beamUniform", "-10.0"]]), /eleLoad -range 1 200000 names 200000 elements \(over the viewer's cap of 100000\)/, "wide range");
  // -beamPoint outside the span is refused as OpenSees refuses it (it was clamped to the end before).
  named(one(2, "-beamPoint", "-25.0", "1.5"), /beamPoint at xL=1\.5/, "beamPoint xL > 1");
  named(one(3, "-beamPoint", "-25.0", "0.5"), /3-D beamPoint with 2 values/, "3-D beamPoint without Pz");

  // A beam load on an element that is no beam-column: skipped, with a notice, as the diagrams skip it.
  const path = shoeState.mesh!.elements[0]!;
  const truss = (s: State): State => ({
    ...s,
    decls: { ...s.decls, [path]: { ...decl, type: "Truss", refs: {}, element: { ...decl.element!, metas: [{ ...decl.element!.metas[0]!, type: "Truss", args: [1.0, 1] }] } } },
  });
  const onTruss = truss(one(2, "-beamUniform", "-10.0"));
  assert.match(loadsSummaryOf(onTruss).notice ?? "", /1 beamUniform on an element that is not a beam-column in Plain_1/);
  assert.equal(nominal3D(onTruss, shoeBlobs).maxElementLoadMag, 0, "no arrow on the truss");
  assert.equal(nominal3D(one(2, "-beamUniform", "-10.0"), shoeBlobs).maxElementLoadMag, 10, "the same row on the beam is drawn");
});

test("VR5-i #3181: the panel counts and peaks only the element loads the arrows draw on at least one target", () => {
  const els = shoeState.mesh!.elements;
  const [p0, p1] = [els[0]!, els[1]!];
  const tagOf = (p: string) => shoeState.decls[p]!.element!.metas[0]!.tag;
  const retyped = (s: State, path: string, type: string): State => {
    const d = s.decls[path]!;
    return { ...s, decls: { ...s.decls, [path]: { ...d, type, refs: {}, element: { ...d.element!, metas: [{ ...d.element!.metas[0]!, type, args: [1.0, 1] }] } } } };
  };
  const rows = (ndm: 2 | 3, ...r: (string | number)[][]) => opsElementLoadsState(shoeState, ndm, r);
  // The panel and the arrows agree: a kind counts exactly when an arrow of it is drawn.
  const panel = (s: State, what: string) => {
    const sum = loadsSummaryOf(s);
    const drawn = nominal3D(s, shoeBlobs).maxElementLoadMag;
    assert.equal(sum.counts.beamUniform > 0, drawn > 0, `${what}: count ${sum.counts.beamUniform}, arrow ${drawn}`);
    return sum;
  };

  // A beamUniform on a truss: no arrow, so no count and no peak (main gave 1 and 10).
  const onTruss = panel(retyped(rows(2, ["-ele", tagOf(p0), "-type", "-beamUniform", "-10.0"]), p0, "Truss"), "truss");
  assert.equal(onTruss.counts.beamUniform, 0);
  assert.equal(onTruss.peaks.beamUniform, 0);
  assert.match(onTruss.notice ?? "", /1 beamUniform on an element that is not a beam-column in Plain_1/, "named, not dropped");
  assert.equal(onTruss.counts.elementLoads, 1, "the pattern still lists its row");

  // A beamUniform on no element in the mesh: the same.
  const missing = panel(rows(2, ["-ele", 987654321, "-type", "-beamUniform", "-10.0"]), "missing");
  assert.deepEqual([missing.counts.beamUniform, missing.peaks.beamUniform], [0, 0]);
  assert.match(missing.notice ?? "", /1 element load on no element in the mesh in Plain_1/);

  // A LadrunoMembrane pressure is the bridge's `-beamUniform 0.0 q 0.0` on a membrane, which names no geomTransf.
  const membrane = panel(retyped(rows(3, ["-ele", tagOf(p0), "-type", "-beamUniform", "0.0", "-5.0", "0.0"]), p0, "LadrunoMembrane"), "membrane");
  assert.deepEqual([membrane.counts.beamUniform, membrane.peaks.beamUniform], [0, 0]);
  assert.match(membrane.notice ?? "", /1 beamUniform on an element that is not a beam-column in Plain_1/);

  // A row on a truss and a beam draws on the beam, so it counts once with its own peak; a skipped row beside it adds nothing.
  const mixed = panel(
    retyped(rows(2, ["-ele", tagOf(p0), tagOf(p1), "-type", "-beamUniform", "-10.0"], ["-ele", 987654321, "-type", "-beamUniform", "-50.0"]), p0, "Truss"),
    "mixed",
  );
  assert.deepEqual([mixed.counts.beamUniform, mixed.peaks.beamUniform], [1, 10]);
  assert.equal(mixed.counts.elementLoads, 2);

  // A beamPoint is held to the same rule.
  const point = loadsSummaryOf(retyped(rows(2, ["-ele", tagOf(p0), "-type", "-beamPoint", "-25.0", "0.5"]), p0, "Truss"));
  assert.deepEqual([point.counts.beamPoint, point.peaks.beamPoint], [0, 0]);
  assert.deepEqual([loadsSummaryOf(rows(2, ["-ele", tagOf(p0), "-type", "-beamPoint", "-25.0", "0.5"])).counts.beamPoint], [1]);

  // A pressure on resolved elements still counts, one per element, as the arrows draw it.
  const nTri = l3Model.blocks.find((b) => b.alias === "tri3")!.ids.length;
  const dead = onlyCase("dead");
  assert.equal(loadsSummaryOf(dead).counts.surfacePressure, nTri);
  assert.equal(loadsSummaryOf(dead).peaks.surfacePressure, 7);
  assert.equal(nominal3D(dead, l3Blobs).surfacePressureCount, nTri);
});

test("VR5-u6 #3352: an OpenSees -surfacePressure counts only where the arrows draw it, on a face; on a line element or no element it is named", () => {
  // loads3d.h5 holds line2 (fem ids 2..) and tri3 (fem ids 14..) elements; the eleLoad tag falls back to the fem id.
  const lineId = l3Model.blocks.find((b) => b.alias === "line2")!.ids[0]!;
  const triId = l3Model.blocks.find((b) => b.alias === "tri3")!.ids[0]!;
  // loads3d.h5 has no /opensees: borrow shoebuckle's definitions for their time series; the patterns are replaced.
  const rows = (...r: (string | number)[][]) => opsElementLoadsState({ ...l3State, definitions: shoeState.definitions }, 3, r);
  // The panel and the arrows agree: the kind counts exactly when a pressure arrow is drawn.
  const panel = (s: State, what: string) => {
    const sum = loadsSummaryOf(s);
    const drawn = nominal3D(s, l3Blobs).surfacePressureCount;
    assert.equal(sum.counts.surfacePressure, drawn, `${what}: count ${sum.counts.surfacePressure}, arrows ${drawn}`);
    return sum;
  };

  // On a shell (tris present): counted, peak set, no notice (unchanged).
  const shell = panel(rows(["-ele", triId, "-type", "-surfacePressure", "5.0"]), "shell");
  assert.deepEqual([shell.counts.surfacePressure, shell.peaks.surfacePressure, shell.notice], [1, 5, null]);

  // On a tag absent from the mesh: count 0, peak unset, named.
  const missing = panel(rows(["-ele", 987654321, "-type", "-surfacePressure", "5.0"]), "missing");
  assert.deepEqual([missing.counts.surfacePressure, missing.peaks.surfacePressure], [0, 0]);
  assert.match(missing.notice ?? "", /1 element load on no element in the mesh in Plain_1/);

  // On a 2-node line element: the arrows place nothing, so no count and no peak (main gave 1 and 5), and named.
  const onLine = panel(rows(["-ele", lineId, "-type", "-surfacePressure", "5.0"]), "line");
  assert.deepEqual([onLine.counts.surfacePressure, onLine.peaks.surfacePressure], [0, 0]);
  assert.match(onLine.notice ?? "", /1 surfacePressure on a line element in Plain_1/);
  assert.equal(onLine.counts.elementLoads, 1, "the pattern still lists its row");

  // A pattern mixing a line-element and a shell pressure: the shell's counts, with its own peak; the line one is named.
  const mixed = panel(rows(["-ele", lineId, "-type", "-surfacePressure", "9.0"], ["-ele", triId, "-type", "-surfacePressure", "5.0"]), "mixed");
  assert.deepEqual([mixed.counts.surfacePressure, mixed.peaks.surfacePressure], [1, 5]);
  assert.match(mixed.notice ?? "", /1 surfacePressure on a line element in Plain_1/);

  // One row on a line element and a shell draws on the shell: counted once, the line target named.
  const both = panel(rows(["-ele", lineId, triId, "-type", "-surfacePressure", "5.0"]), "both");
  assert.deepEqual([both.counts.surfacePressure, both.peaks.surfacePressure], [1, 5]);
  assert.match(both.notice ?? "", /1 surfacePressure on a line element in Plain_1/);
});

test("OpenSees-pattern bare -surfaceLoad (the bridge's form) is listed with a notice, not dropped (#2385 review 2)", () => {
  const tag = shoeState.decls[shoeState.mesh!.elements[0]!]!.element!.metas[0]!.tag;
  const s = opsElementLoadsState(shoeState, 3, [["-ele", tag, "-type", "-surfaceLoad"]]);
  const sum = loadsSummaryOf(s);
  const pat = sum.patterns.find((p) => p.id === "/opensees/patterns/Plain_1")!;
  assert.equal(pat.counts.elementLoads, 1);
  assert.equal(pat.active, true);
  assert.match(sum.notice ?? "", /1 surfaceLoad \(its pressure is on the SurfaceLoad element\) in Plain_1/);
  assert.match(nominal3D(s, shoeBlobs).notice ?? "", /surfaceLoad/);
});

test("timeSeries scaling λ(t): Constant, Linear, Path, Trig, and scaleBySeries on results steps", () => {
  // defState has Linear timeSeries with factor=1. Let's attach results at t = 0.25 and t = 0.75
  const lineage = { modelHash: "a1", femHash: "b2", resultsHash: "c3" };
  let s: State = {
    ...defState,
    lineage,
    results: {
      path: "defs.results.h5",
      version: "1.1.0",
      sourceType: "domain_capture",
      lineage,
      partial: null,
      stages: [
        {
          id: "stage_000",
          name: "gravity",
          programName: "gravity",
          kind: "static",
          time: [0.25, 0.75],
          nodal: ["displacement_x"],
          refusedNodal: [],
          gauss: [],
          unread: [],
        },
      ],
      unavailableZones: [],
      openseesVersion: null,
      programDecl: null,
    },
    phase: {
      axis: [{ kind: "mesh" }, { kind: "results", stage: 0, step: 0 }],
      at: { kind: "results", stage: 0, step: 0 },
    },
  };
  s = reduce(s, {
    type: "setLoads",
    on: true,
    scaleBySeries: false,
    selectedPatterns: ["/opensees/patterns/Plain_1"],
  });
  const geomNominal = nominal3D(s, defBlobs);

  s = reduce(s, { type: "setLoads", scaleBySeries: true });
  const geomAt025 = nominal3D(s, defBlobs);
  assert.ok(
    Math.abs(geomAt025.maxForceMag - 0.25 * geomNominal.maxForceMag) < 1e-6,
    `at t=0.25, Linear(factor=1) scales maxForceMag by 0.25 (${geomAt025.maxForceMag} vs ${geomNominal.maxForceMag})`,
  );

  const sStep1 = reduce(s, { type: "setResultStep", step: 1 });
  const geomAt075 = nominal3D(sStep1, defBlobs);
  assert.ok(
    Math.abs(geomAt075.maxForceMag - 0.75 * geomNominal.maxForceMag) < 1e-6,
    `at t=0.75, Linear(factor=1) scales maxForceMag by 0.75`,
  );

  // Direct evaluatePatternSeriesFactor checks for Constant and Trig
  const pat = defState.definitions!.patterns[0]!;
  assert.equal(evaluatePatternSeriesFactor(defState.definitions, pat, 0.4), 0.4);
  assert.equal(evaluatePatternSeriesFactor(defState.definitions, pat, null), 1);
});

const close = (a: number, b: number): void => assert.ok(Math.abs(a - b) <= 1e-9 * Math.max(1, Math.abs(b)), `${a} != ${b}`);

/** definitions.h5 on a results step at t = 0.25, Plain_1 selected, λ scaling on, with its pattern and series replaced by `edit`. */
function seriesScaledState(edit: (pat: DefObject, ts: DefObject[]) => { pat: DefObject; ts: DefObject[] }, scaleBySeries = true): State {
  const defs = defState.definitions!;
  const i = defs.patterns.findIndex((p) => p.path === "/opensees/patterns/Plain_1");
  const { pat, ts } = edit(defs.patterns[i]!, defs.timeSeries);
  const lineage = { modelHash: "a1", femHash: "b2", resultsHash: "c3" };
  const s: State = {
    ...defState,
    definitions: { ...defs, timeSeries: ts, patterns: defs.patterns.map((p, k) => (k === i ? pat : p)) },
    lineage,
    results: {
      path: "defs.results.h5",
      version: "1.1.0",
      sourceType: "domain_capture",
      lineage,
      partial: null,
      stages: [{ id: "stage_000", name: "gravity", programName: "gravity", kind: "static", time: [0.25], nodal: ["displacement_x"], refusedNodal: [], gauss: [], unread: [] }],
      unavailableZones: [],
      openseesVersion: null,
      programDecl: null,
    },
    phase: { axis: [{ kind: "mesh" }, { kind: "results", stage: 0, step: 0 }], at: { kind: "results", stage: 0, step: 0 } },
  };
  return reduce(s, { type: "setLoads", on: true, scaleBySeries, selectedPatterns: ["/opensees/patterns/Plain_1"] });
}

test("VR1-a #3160: arrows take λ(t) from state/timeSeries.ts: series(t) × the pattern's -fact, applied once", () => {
  const same = (pat: DefObject, ts: DefObject[]) => ({ pat, ts });
  const nominal = nominal3D(seriesScaledState(same, false), defBlobs).maxForceMag;
  assert.ok(nominal > 0);
  // definitions.h5's Plain_1 runs on Linear (factor 1): λ(0.25) = 0.25 (LinearSeries.cpp:112-115).
  close(nominal3D(seriesScaledState(same), defBlobs).maxForceMag, 0.25 * nominal);
  // `pattern Plain 1 tsTag -fact 2` (LoadPattern.cpp:76, 405-411): 0.25 * 2, once, and the panel's λ says the same.
  const withFact = seriesScaledState((pat, ts) => ({ pat: { ...pat, params: [...pat.params, "-fact", 2] }, ts }));
  close(nominal3D(withFact, defBlobs).maxForceMag, 0.5 * nominal);
  assert.equal(loadsSummaryOf(withFact).patterns.find((p) => p.id === "/opensees/patterns/Plain_1")!.seriesFactor, 0.5);
});

test("VR1-a #3160: a λ(t) the evaluator refuses draws no loads and names the cause; it is never a silent 1", () => {
  // The series_ref names a series that is not in /opensees/time_series (an unknown series).
  const dangling = seriesScaledState((pat, ts) => ({ pat: { ...pat, attrs: { ...pat.attrs, series_ref: "/opensees/time_series/Path_99" } }, ts }));
  const geom = nominal3D(dangling, defBlobs);
  assert.equal(geom.maxForceMag, 0);
  assert.equal(geom.nodalForceArrows, 0);
  assert.match(geom.notice ?? "", /λ\(t\) not evaluated: .*Path_99/);
  const sum = loadsSummaryOf(dangling);
  assert.match(sum.notice ?? "", /λ\(t\) not evaluated: .*Path_99/);
  assert.equal(sum.patterns.find((p) => p.id === "/opensees/patterns/Plain_1")!.seriesFactor, 0);
  // The exported wrapper keeps its signature and throws the same cause instead of returning 1.
  const pat = dangling.definitions!.patterns.find((p) => p.path === "/opensees/patterns/Plain_1")!;
  assert.throws(() => evaluatePatternSeriesFactor(dangling.definitions, pat, 0.25), /Path_99/);
  assert.throws(() => evaluatePatternSeriesFactor(dangling.definitions, defState.definitions!.patterns[0]!, Number.NaN), /non-finite/);
  // Off a results step the loads are nominal (time null), as before.
  assert.equal(evaluatePatternSeriesFactor(dangling.definitions, pat, null), 1);
  // With λ scaling off nothing is evaluated, so nothing is refused.
  assert.doesNotMatch(nominal3D(seriesScaledState((p, ts) => ({ pat: { ...p, attrs: { ...p.attrs, series_ref: "/opensees/time_series/Path_99" } }, ts }), false), defBlobs).notice ?? "", /λ/);
});

test("VR1-a #3160 review: a step-load Path -time draws its arrows, and LoadPatternEntry.seriesRefusal tells a refusal from a real λ = 0", () => {
  const nominal = nominal3D(seriesScaledState((pat, ts) => ({ pat, ts }), false), defBlobs).maxForceMag;
  // Plain_1 re-pointed at `Path -values 0 0 1 1 -time 0 j j 1`, read at the state's step time t = 0.25.
  const onStep = (j: number) =>
    seriesScaledState((pat, ts) => {
      const path: DefObject = { path: "/opensees/time_series/Path_7", groupName: "Path_7", type: "Path", tag: 7, params: ["-values", 0, 0, 1, 1, "-time", 0, j, j, 1], attrs: {}, tables: {} };
      return { pat: { ...pat, attrs: { ...pat.attrs, series_ref: path.path } }, ts: [...ts, path] };
    });
  const entryOf = (s: State) => loadsSummaryOf(s).patterns.find((p) => p.id === "/opensees/patterns/Plain_1")!;
  // Past the jump (j = 0.2): λ = 1 (path_factor and OpenSees agree), so the arrows are drawn at full size.
  const after = onStep(0.2);
  close(nominal3D(after, defBlobs).maxForceMag, nominal);
  assert.deepEqual([entryOf(after).seriesFactor, entryOf(after).seriesRefusal], [1, null]);
  // At the jump (j = 0.25): OpenSees reads the first point, λ = 0 (numpy would read 1; PathTimeSeries.cpp:375-381).
  // A real λ = 0: no arrows, no refusal, no notice.
  const atJump = onStep(0.25);
  assert.equal(nominal3D(atJump, defBlobs).maxForceMag, 0);
  assert.deepEqual([entryOf(atJump).seriesFactor, entryOf(atJump).seriesRefusal], [0, null]);
  assert.doesNotMatch(loadsSummaryOf(atJump).notice ?? "", /λ/);
  // A refused λ is also drawn as 0, but its entry carries the cause.
  const refusedState = seriesScaledState((pat, ts) => ({ pat: { ...pat, attrs: { ...pat.attrs, series_ref: "/opensees/time_series/Path_99" } }, ts }));
  const refusedEntry = entryOf(refusedState);
  assert.equal(refusedEntry.seriesFactor, 0);
  assert.match(refusedEntry.seriesRefusal ?? "", /Path_99/);
  // Nominal and neutral entries are never refused.
  assert.equal(entryOf(seriesScaledState((pat, ts) => ({ pat, ts }), false)).seriesRefusal, null);
});

test("unit awareness: loadsUnitsOf and buildLoads3D convert load magnitudes via baseUnits, and Spotlight exposes cmd:contour-units & cmd:toggle-loads on mesh", () => {
  let s = reduce(shoeState, { type: "setLoads", on: true });
  const geomRaw = nominal3D(s, shoeBlobs);
  assert.equal(geomRaw.units.force.unit, null);

  // Convert from N_m_s to kN_m_s -> force scales by 1e-3
  s = reduce(s, { type: "setContourUnits", source: "N_m_s", target: "kN_m_s" });
  const u = loadsUnitsOf(s);
  assert.equal(u.force.unit, "kN");
  assert.equal(u.moment.unit, "kN·m");
  assert.equal(u.beamLoad.unit, "kN/m");
  assert.equal(u.surfacePressure.unit, "kPa");
  assert.equal(u.displacement.unit, "m");
  assert.ok(Math.abs(u.force.factor - 1e-3) < 1e-12);

  const geomKn = nominal3D(s, shoeBlobs);
  assert.ok(Math.abs(geomKn.maxForceMag - geomRaw.maxForceMag * 1e-3) < 1e-6);

  // Spotlight exposes both cmd:toggle-loads and cmd:contour-units on a mesh-only model (without results)
  const spot = spotlightViewOf(reduce(shoeState, { type: "openSpotlight", query: "loads" }));
  assert.ok(spot.items.some((i) => i.id === "cmd:toggle-loads"), "Spotlight exposes cmd:toggle-loads when mesh is loaded");
  const spotUnits = spotlightViewOf(reduce(shoeState, { type: "openSpotlight", query: "units" }));
  assert.ok(spotUnits.items.some((i) => i.id === "cmd:contour-units"), "Spotlight exposes cmd:contour-units when mesh is loaded");
});

test("LoadsLayer (Three.js), renderLoads (#loads panel), and Patterns window 'show in 3D' button", () => {
  const layer = new LoadsLayer();
  const sync = synced(layer);
  assert.equal(layer.root.visible, false);

  const sOn = reduce(shoeState, { type: "setLoads", on: true });
  const changed = sync(sOn, shoeBlobs);
  assert.equal(changed, true);
  assert.equal(layer.root.visible, true);
  assert.equal(layer.lines.visible, true);
  assert.equal(layer.cones.visible, true);
  assert.equal(sync(sOn, shoeBlobs), false, "idempotent sync on unchanged state returns false");

  layer.setTheme("light");
  assert.equal(sync(sOn, shoeBlobs), true, "theme change triggers re-sync");
  layer.dispose();

  // DOM test for renderLoads and patternsView
  const prevDoc = (globalThis as { document?: unknown }).document;
  class MinimalEl {
    tagName: string;
    className = "";
    title = "";
    value = "";
    type = "";
    step = "";
    min = "";
    disabled = false;
    selected = false;
    dataset: Record<string, string> = {};
    style: Record<string, string> = {};
    children: (MinimalEl | string)[] = [];
    listeners = new Map<string, ((ev?: unknown) => void)[]>();
    constructor(tag: string) {
      this.tagName = tag.toUpperCase();
    }
    append(...xs: (MinimalEl | string)[]) {
      this.children.push(...xs);
    }
    setAttribute(k: string, v: string) {
      this.dataset[k] = v;
    }
    addEventListener(type: string, fn: (ev?: unknown) => void) {
      const list = this.listeners.get(type) ?? [];
      list.push(fn);
      this.listeners.set(type, list);
    }
    removeEventListener() {}
    click() {
      for (const fn of this.listeners.get("click") ?? []) fn({ stopPropagation() {} });
    }
    get textContent(): string {
      return this.children.map((c) => (typeof c === "string" ? c : c.textContent)).join("");
    }
    set textContent(v: string) {
      this.children = [v];
    }
    all(pred: (e: MinimalEl) => boolean): MinimalEl[] {
      const out: MinimalEl[] = pred(this) ? [this] : [];
      for (const c of this.children) if (typeof c !== "string") out.push(...c.all(pred));
      return out;
    }
  }
  (globalThis as { document?: unknown }).document = {
    documentElement: { dataset: { theme: "dark" } },
    createElement: (t: string) => new MinimalEl(t),
    createElementNS: (_ns: string, t: string) => new MinimalEl(t),
  };
  try {
    // 1. Model with no loads -> renderLoads returns null (auto-hidden)
    const sEmptyLoads: State = {
      ...shoeState,
      definitions: { ...shoeState.definitions!, patterns: [], stages: [] },
      neutralLoads: null,
    };
    assert.equal(renderLoads(sEmptyLoads), null, "renderLoads returns null when model has no loads");

    // 2. Model with loads -> renders #loads panel with toggle buttons, unit selects, and pattern rows
    const events: Event[] = [];
    const panelDom = renderLoads(defState, (e) => events.push(e)) as unknown as MinimalEl;
    assert.ok(panelDom !== null);
    const toggleBtn = panelDom.all((e) => e.className.includes("loads-toggle"))[0]!;
    toggleBtn.click();
    assert.deepEqual(events[0], { type: "setLoads", on: true });

    // 3. Patterns window "show in 3D" button toggles pattern in 3-D
    const winEvents: Event[] = [];
    const winDom = patternsView(defState, (e) => winEvents.push(e)) as unknown as MinimalEl;
    const btns3d = winDom.all((e) => e.className.startsWith("window-pattern-3d"));
    assert.equal(btns3d.length, 3, "one 'show in 3D' button per pattern card in definitions.h5");
    btns3d[1]!.click();
    assert.deepEqual(winEvents[0], {
      type: "setLoads",
      on: true,
      selectedPatterns: ["/opensees/stages/stage_000/patterns/Plain_2"],
    });

    // 4. All 7 load kinds display converted peak magnitudes and unit symbols in #loads panel
    const n0 = Number(shoeModel.nodeIds[0]!);
    const n1 = Number(shoeModel.nodeIds[1]!);
    const firstElemPath = shoeState.mesh!.elements[0]!;
    const firstElemDecl = shoeState.decls[firstElemPath]!;
    const firstOpsTag = firstElemDecl.element!.metas[0]!.tag;

    let sAll7: State = {
      ...shoeState,
      ndm: { ndm: 2, source: "test" },
      definitions: {
        ...shoeState.definitions!,
        stages: [],
        patterns: [
          {
            groupName: "Plain_All",
            path: "/opensees/patterns/Plain_All",
            type: "Plain",
            tag: 1,
            params: [1],
            attrs: {},
            tables: {
              loads: {
                path: "/opensees/patterns/Plain_All/loads",
                columns: ["node_id", "ndf", "forces"],
                rows: [[n0, 3, [3000, 4000, 2000]]], // |F| = 5000 N = 5 kN, |M| = 2000 N·m = 2 kN·m
              },
              element_loads: {
                path: "/opensees/patterns/Plain_All/element_loads",
                columns: ["col_0", "col_1", "col_2", "col_3", "col_4", "col_5", "col_6"],
                rows: [
                  ["-ele", `${firstOpsTag}`, "-type", "-beamUniform", "-8000.0", "0.0", ""], // |q| = 8000 N/m = 8 kN/m
                  ["-ele", `${firstOpsTag}`, "-type", "-beamPoint", "-15000.0", "0.5", "0.0"], // |P| = 15000 N = 15 kN
                  ["-ele", `${firstOpsTag}`, "-type", "-surfaceLoad", "-25000.0", "", ""], // on a beam: no arrow, named (VR5-u6)
                ],
              },
              sps: {
                path: "/opensees/patterns/Plain_All/sps",
                columns: ["node_id", "dof", "value"],
                rows: [
                  [n0, 1, 0.012], // u0 = 0.012 m = 12 mm
                  [n1, 3, 0.005], // theta0 = 0.005 rad
                ],
              },
            },
          },
          {
            groupName: "UniformExcitation_2",
            path: "/opensees/patterns/UniformExcitation_2",
            type: "UniformExcitation",
            tag: 2,
            params: [1],
            attrs: { direction: 1 },
            tables: {},
          },
        ],
      },
      neutralLoads: null,
    };
    sAll7 = reduce(sAll7, { type: "setLoads", on: true });
    sAll7 = reduce(sAll7, { type: "setContourUnits", source: "N_m_s", target: "kN_m_s" });

    const sum7 = loadsSummaryOf(sAll7);
    assert.ok(Math.abs(sum7.peaks.nodalForce - 5) < 1e-9, "peak nodalForce = 5 kN");
    assert.ok(Math.abs(sum7.peaks.nodalMoment - 2) < 1e-9, "peak nodalMoment = 2 kN·m");
    assert.ok(Math.abs(sum7.peaks.beamUniform - 8) < 1e-9, "peak beamUniform = 8 kN/m");
    assert.ok(Math.abs(sum7.peaks.beamPoint - 15) < 1e-9, "peak beamPoint = 15 kN");
    // A pressure on a line element draws no arrow, so it has no count and no peak (it pinned 25 kPa before VR5-u6).
    assert.deepEqual([sum7.counts.surfacePressure, sum7.peaks.surfacePressure], [0, 0]);
    assert.match(sum7.notice ?? "", /1 surfacePressure on a line element in Plain_All/);
    assert.ok(Math.abs(sum7.peaks.spTranslation - 0.012) < 1e-9, "peak spTranslation = 0.012 m");
    assert.ok(Math.abs(sum7.peaks.spRotation - 0.005) < 1e-9, "peak spRotation = 0.005 rad");
    assert.ok(Math.abs(sum7.peaks.baseExcitation - 1) < 1e-9, "peak baseExcitation = 1 m/s²");

    const dom7 = renderLoads(sAll7) as unknown as MinimalEl;
    const text7 = dom7.textContent;
    assert.equal(dom7.all((e) => e.className.includes("loads-units")).length, 0, "#loads has no duplicate unit dropdowns");
    const unitNoteEl = dom7.all((e) => e.className.includes("loads-unit-note"))[0]!;
    assert.equal(
      unitNoteEl.textContent,
      "F [kN] · M [kN·m] · q [kN/m] · p [kPa] · u₀ [m] · θ₀ [rad] · a_g [m/s²]",
      "renders compact symbol key without trailing Units: ... prose",
    );
    assert.equal(unitNoteEl.title, "Units: kN-m-tonne-s (converted from N-m-kg-s).");
    assert.match(text7, /max 5 kN/, "renders converted nodal force peak with kN");
    assert.match(text7, /max 2 kN·m/, "renders converted nodal moment peak with kN·m");
    assert.match(text7, /max 8 kN\/m/, "renders converted beamUniform peak with kN/m");
    assert.match(text7, /max 15 kN/, "renders converted beamPoint peak with kN");
    assert.doesNotMatch(text7, /Surface pressure/, "no surfacePressure kind row for the beam's pressure");
    assert.match(text7, /1 surfacePressure on a line element in Plain_All/, "the notice names it instead");
    assert.match(text7, /max 0\.012 m/, "renders converted spTranslation peak with m");
    assert.match(text7, /max 0\.005 rad/, "renders converted spRotation peak with rad");
    assert.match(text7, /max 1 m\/s²/, "renders converted baseExcitation peak with m/s²");
    // The surfacePressure peak in kPa, on the slab of loads3d.h5 where the arrows draw it: p = 7 Pa.
    const slabText = (renderLoads(reduce(onlyCase("dead"), { type: "setContourUnits", source: "N_m_s", target: "kN_m_s" })) as unknown as MinimalEl).textContent;
    assert.match(slabText, /Surface pressure \[kPa\]\d* · max 0\.007 kPa/, "renders converted surfacePressure peak with kPa");

    // 5. VR5-u6 #3352: the notice names a skipped load whether the overlay is on or off.
    const notices = (s: State) => (renderLoads(s) as unknown as MinimalEl).all((e) => e.className.includes("loads-notice"));
    const kindRows = (s: State) => (renderLoads(s) as unknown as MinimalEl).all((e) => e.className.includes("loads-kind-row"));
    const beamPath = shoeState.mesh!.elements[0]!;
    const onTrussOn = opsElementLoadsState(
      { ...shoeState, decls: { ...shoeState.decls, [beamPath]: { ...firstElemDecl, type: "Truss", refs: {}, element: { ...firstElemDecl.element!, metas: [{ ...firstElemDecl.element!.metas[0]!, type: "Truss", args: [1.0, 1] }] } } } },
      2,
      [["-ele", firstOpsTag, "-type", "-beamUniform", "-10.0"]],
    );
    const onTrussOff = reduce(onTrussOn, { type: "setLoads", on: false });
    assert.equal(onTrussOff.loads.on, false);
    // Overlay off, one truss-only beamUniform row: no kind row, and the notice names it.
    assert.equal(kindRows(onTrussOff).length, 0, "the skipped row has no kind row");
    assert.equal(notices(onTrussOff).length, 1, "overlay off: the notice is shown");
    assert.match(notices(onTrussOff)[0]!.textContent, /1 beamUniform on an element that is not a beam-column in Plain_1/);
    // Overlay on, same row: the notice shows once.
    assert.equal(notices(onTrussOn).length, 1, "overlay on: the notice is shown once");
    // Overlay off, nothing skipped: no notice row.
    const onBeamOff = reduce(opsElementLoadsState(shoeState, 2, [["-ele", firstOpsTag, "-type", "-beamUniform", "-10.0"]]), { type: "setLoads", on: false });
    assert.equal(loadsSummaryOf(onBeamOff).notice, null);
    assert.equal(kindRows(onBeamOff).length, 1, "the drawn row has its kind row");
    assert.equal(notices(onBeamOff).length, 0, "nothing skipped: no notice row");
  } finally {
    (globalThis as { document?: unknown }).document = prevDoc;
  }
});

test("stage-ordered remove_sp: stage 1 remove_sp removes earlier stage SP but preserves new SP/sp_holds added in stage 1", () => {
  const n0 = Number(shoeModel.nodeIds[0]!);
  const sWithStagedReplace: State = reduce(
    {
      ...shoeState,
      neutralLoads: null,
      sequence: {
        status: "ready",
        version: "1.0.0",
        attrs: { staged: 1 },
        stages: {
          path: "/sequence/stages",
          columns: ["order", "name", "source"],
          rows: [
            [0, "stage_0", "/opensees/stages/stage_000"],
            [1, "stage_1", "/opensees/stages/stage_001"],
          ],
        },
        changes: { path: "/sequence/changes", columns: ["stage", "op", "what", "name", "count", "source"], rows: [] },
      },
      definitions: {
        ...shoeState.definitions!,
        patterns: [
          {
            groupName: "Plain_Global",
            path: "/opensees/patterns/Plain_Global",
            type: "Plain",
            tag: 1,
            params: [1],
            attrs: {},
            tables: {
              sps: {
                path: "/opensees/patterns/Plain_Global/sps",
                columns: ["node_id", "dof", "value"],
                rows: [[n0, 2, -0.01]],
              },
            },
          },
        ],
        stages: [
          {
            index: 0,
            name: "stage_0",
            path: "/opensees/stages/stage_000",
            attrs: {},
            analysis: null,
            patterns: [],
            recorders: [],
            bcs: { fix: null, mass: null },
            removeSp: null,
            other: [],
          },
          {
            index: 1,
            name: "stage_1",
            path: "/opensees/stages/stage_001",
            attrs: {},
            analysis: null,
            patterns: [
              {
                groupName: "Plain_Stage1",
                path: "/opensees/stages/stage_001/patterns/Plain_Stage1",
                type: "Plain",
                tag: 2,
                params: [1],
                attrs: {},
                tables: {
                  sps: {
                    path: "/opensees/stages/stage_001/patterns/Plain_Stage1/sps",
                    columns: ["node_id", "dof", "value"],
                    rows: [[n0, 2, 0.035]],
                  },
                },
              },
            ],
            recorders: [],
            bcs: { fix: null, mass: null },
            removeSp: {
              path: "/opensees/stages/stage_001/remove_sp",
              columns: ["node_tag", "dof"],
              rows: [[n0, 2]],
            },
            other: ["remove_sp"],
          },
        ],
      },
    },
    { type: "setLoads", on: true },
  );

  // No stage picked: the global pattern only, before any stage's remove_sp, so its SP is drawn.
  const sum0 = loadsSummaryOf(sWithStagedReplace);
  assert.equal(sum0.counts.sps, 1, "the global SP is drawn: stage 1's remove_sp has not run yet");
  assert.ok(Math.abs(sum0.peaks.spTranslation - 0.01) < 1e-9);

  // On stage 1: Plain_Global's SP (-0.01 on [n0, 2]) was removed by stage 1's remove_sp,
  // while stage 1's own Plain_Stage1 SP (+0.035 on [n0, 2]) added after remove_sp remains active!
  const sStage1 = reduce(sWithStagedReplace, { type: "selectStage", index: 1 });
  const sum1 = loadsSummaryOf(sStage1);
  assert.equal(sum1.counts.sps, 1, "stage 1 pattern SP remains active while global SP is removed");
  assert.ok(Math.abs(sum1.peaks.spTranslation - 0.035) < 1e-9, "active SP value is 0.035 (not 0.025 or 0)");
  const geom1 = nominal3D(sStage1, shoeBlobs);
  assert.equal(geom1.spArrows, 1);
  assert.ok(Math.abs(geom1.maxSpTranslationMag - 0.035) < 1e-9);

  // W4d #2843: a results stage shown as "Base load" (a .ladruno display name) whose program
  // name is stage_1 draws stage 1's loads, matched by the program name, and is labelled by
  // its display name. Matched on `name`, it would match no stage and draw the global SP.
  const onResults = (name: string, programName: string): State => ({
    ...sWithStagedReplace,
    results: {
      path: "staged.ladruno",
      version: "1.0.0",
      sourceType: "ladruno",
      lineage: null,
      partial: null,
      stages: [{ id: "stage_0", name, programName, kind: "static", time: [1], nodal: [], refusedNodal: [], gauss: [], unread: [] }],
      unavailableZones: [],
      openseesVersion: null,
      programDecl: null,
    },
    phase: { axis: [{ kind: "mesh" }, { kind: "results", stage: 0, step: 0 }], at: { kind: "results", stage: 0, step: 0 } },
  });
  const sumR = loadsSummaryOf(onResults("Base load", "stage_1"));
  assert.equal(sumR.activeStageIndex, 1, "matched to /opensees stage 1 by the program name");
  assert.equal(sumR.activeStageLabel, "stage 1 · Base load");
  assert.ok(Math.abs(sumR.peaks.spTranslation - 0.035) < 1e-9, "stage 1's SP, as on the stage-1 phase");
  // A display name never matches: shown as "stage_1", program stage "other", it matches no stage.
  const sumN = loadsSummaryOf(onResults("stage_1", "other"));
  assert.equal(sumN.activeStageIndex, null);
  assert.ok(Math.abs(sumN.peaks.spTranslation - 0.01) < 1e-9, "the global SP only, as with no stage picked");
});

test("3-D beam with nearly-parallel vecxz (||vecxz - (vecxz · xLocal) xLocal|| < 1e-6) fails closed with notice", () => {
  const firstElemPath = shoeState.mesh!.elements[0]!;
  const firstElemDecl = shoeState.decls[firstElemPath]!;
  const firstOpsTag = firstElemDecl.element!.metas[0]!.tag;

  // Compute exact xLocal of firstElemPath from its linePositions blob
  const linePos = shoeBlobs.f32(shoeState.mesh!.linePositions);
  const dx = linePos[3]! - linePos[0]!;
  const dy = linePos[4]! - linePos[1]!;
  const dz = linePos[5]! - linePos[2]!;
  const L = Math.hypot(dx, dy, dz);
  const xLocal: [number, number, number] = [dx / L, dy / L, dz / L];

  const sParallelVecxz: State = reduce(
    {
      ...shoeState,
      ndm: { ndm: 3, source: "test" },
      neutralLoads: null,
      definitions: {
        ...shoeState.definitions!,
        stages: [],
        patterns: [
          {
            groupName: "Plain_1",
            path: "/opensees/patterns/Plain_1",
            type: "Plain",
            tag: 1,
            params: [1],
            attrs: {},
            tables: {
              element_loads: {
                path: "/opensees/patterns/Plain_1/element_loads",
                columns: ["col_0", "col_1", "col_2", "col_3", "col_4", "col_5", "col_6"],
                rows: [["-ele", `${firstOpsTag}`, "-type", "-beamUniform", "-10.0", "0.0", ""]],
              },
            },
          },
        ],
      },
      decls: {
        ...shoeState.decls,
        "opensees/geomTransf/1": {
          path: "opensees/geomTransf/1",
          kind: "geomTransf",
          name: "gt1",
          nameSource: "test",
          type: "Linear",
          tag: 1,
          h5: "/opensees/geomTransf/Linear_1",
          params: [...xLocal],
          refs: {},
          links: {},
          fields: [{ label: "vecxz", value: JSON.stringify(xLocal), source: "test", interpreted: false }],
          problems: [],
        },
        [firstElemPath]: {
          ...firstElemDecl,
          refs: { ...firstElemDecl.refs, transfTag: "opensees/geomTransf/1" },
        },
      },
    },
    { type: "setLoads", on: true },
  );

  const geom = nominal3D(sParallelVecxz, shoeBlobs);
  assert.equal(geom.elementLoadArrows, 0, "parallel vecxz is refused fail-closed");
  assert.equal(geom.skippedUnorientedBeams, 1);
  assert.match(geom.notice ?? "", /missing geomTransf vecxz/);
});



test("one record per arrow: tip, unit direction, nominal length, colour, one or two heads, an SP bar flag, and a thinning level", () => {
  assert.equal(initialState.loads.headSize, 12, "the head is 12 px by default");
  assert.equal(initialState.loads.thin, true);
  const s = reduce(defState, { type: "setLoads", on: true });
  const g = loads3D(s, defBlobs);
  const n = g.arrows.length / ARROW_STRIDE;
  assert.ok(n > 0 && Number.isInteger(n));
  for (let i = 0; i < n; i++) {
    const r = Array.from(g.arrows.subarray(i * ARROW_STRIDE, (i + 1) * ARROW_STRIDE));
    assert.ok(r.every(Number.isFinite), `record ${i} is finite`);
    assert.ok(Math.abs(Math.hypot(r[ARROW.dir]!, r[ARROW.dir + 1]!, r[ARROW.dir + 2]!) - 1) < 1e-5, "unit direction");
    assert.ok(r[ARROW.len]! > 0 && r[ARROW.len]! <= g.refLen * (1 + 1e-6), "nominal length within the reference arrow");
    assert.ok([1, 2].includes(r[ARROW.heads]!) && [0, 1].includes(r[ARROW.bar]!));
    assert.ok(Number.isInteger(r[ARROW.level]!) && r[ARROW.level]! >= 0 && r[ARROW.level]! <= THIN_LEVELS);
  }
  assert.equal(g.combs.length % COMB_STRIDE, 0);
});

test("the arrow colour: one colour for every load by default, the load type's colour, or jet over the magnitude", () => {
  assert.equal(initialState.loads.colorBy, "mono");
  const on = reduce(defState, { type: "setLoads", on: true });
  const pal = loadsColourPalette("dark");
  const key = (rgb: readonly number[]) => rgb.map((v) => v.toFixed(4)).join(",");
  const colours = (g: ReturnType<typeof buildLoads3D>) => {
    const out = new Set<string>();
    for (let o = 0; o < g.arrows.length; o += ARROW_STRIDE) out.add(key(Array.from(g.arrows.subarray(o + ARROW.rgb, o + ARROW.rgb + 3))));
    return out;
  };
  assert.deepEqual([...colours(loads3D(on, defBlobs))], [key(pal.mono)], "monochrome: every arrow is the theme's text colour");
  const byType = colours(loads3D(reduce(on, { type: "setLoads", colorBy: "type" }), defBlobs));
  assert.ok(byType.size >= 1 && !byType.has(key(pal.mono)));
  for (const c of byType) assert.ok([pal.force, pal.moment, pal.elementLoad, pal.sp].some((p) => key(p) === c), `by type: ${c} is a load type's colour`);
  assert.ok(colours(loads3D(reduce(on, { type: "setLoads", colorBy: "magnitude" }), defBlobs)).has(key(sampleCmap("jet", 1))), "by magnitude: each kind's peak is jet's top colour");
});

test("thinning: level k keeps, by priority, the arrows with no stronger kept arrow within radius·2^(k−12); an arrow's level is the last level that kept it", () => {
  // Three arrows on a model of radius 1: a close pair near x = 0.3 and one far away.
  const rec = (x: number, priority: number) => [x, 0, 0, 0, -1, 0, 0.2, 1, 1, 1, 1, 0, priority, 0, 0];
  const a = new Float32Array([...rec(0, 0.4), ...rec(0.3, 0.5), ...rec(0.3001, 0.9)]);
  thinningLevels(a, 1);
  const level = (i: number) => a[i * ARROW_STRIDE + ARROW.level]!;
  assert.ok(level(1) < level(2), `the weaker of the close pair drops first (${level(1)} < ${level(2)})`);
  assert.equal(level(1), 0, "the close pair (1e-4 apart) shares even the finest cell (2^-11): the weaker one shows only fully zoomed in");
  assert.equal(level(0), 10, "the far arrow (0.3 away) shares a cell from level 11 (cell 0.5) on");
  assert.equal(level(2), THIN_LEVELS, "the strongest arrow survives every level");
  // On a real model, at each level k with d = radius·2^(k−12): the arrows kept are at least d apart, and
  // every arrow dropped at k has a kept arrow of at least its priority within d (a distance, not a grid).
  const g = loads3D(reduce(defState, { type: "setLoads", on: true }), defBlobs);
  const n = g.arrows.length / ARROW_STRIDE;
  const at = (i: number, f: number) => g.arrows[i * ARROW_STRIDE + f]!;
  const dist = (i: number, j: number) => Math.hypot(at(i, 0) - at(j, 0), at(i, 1) - at(j, 1), at(i, 2) - at(j, 2));
  for (let k = 1; k <= THIN_LEVELS; k++) {
    const d = g.radius * 2 ** (k - THIN_LEVELS);
    const kept = [...Array(n).keys()].filter((i) => at(i, ARROW.level) >= k);
    for (let x = 0; x < kept.length; x++) for (let y = x + 1; y < kept.length; y++) assert.ok(dist(kept[x]!, kept[y]!) >= d * (1 - 1e-6), `level ${k}: two kept arrows ${dist(kept[x]!, kept[y]!)} apart, under ${d}`);
    for (let i = 0; i < n; i++) {
      if (at(i, ARROW.level) !== k - 1) continue;
      assert.ok(kept.some((j) => dist(i, j) < d && at(j, ARROW.priority) >= at(i, ARROW.priority)), `level ${k}: arrow ${i} dropped with no stronger arrow within ${d}`);
    }
  }
  // Evenness along a curve: on a quarter circle of 2000 equal arrows, the gaps kept at a level differ by at most 2:1
  // (a grid keeps runs and holes where the curve crosses cell corners).
  const N = 2000;
  const ring = new Float32Array(N * ARROW_STRIDE);
  for (let i = 0; i < N; i++) ring.set([Math.cos((Math.PI / 2) * (i / (N - 1))), Math.sin((Math.PI / 2) * (i / (N - 1))), 0, 0, -1, 0, 0.2, 1, 1, 1, 1, 0, 1, 0], i * ARROW_STRIDE);
  thinningLevels(ring, 1);
  for (const k of [6, 7, 8]) {
    const angles = [...Array(N).keys()].filter((i) => ring[i * ARROW_STRIDE + ARROW.level]! >= k).map((i) => i / (N - 1));
    const gaps = angles.slice(1).map((v, j) => v - angles[j]!);
    assert.ok(gaps.length >= 3, `level ${k}: ${gaps.length} gaps`);
    assert.ok(Math.max(...gaps) <= 2 * Math.min(...gaps) + 1e-9, `level ${k}: gaps from ${Math.min(...gaps)} to ${Math.max(...gaps)}`);
  }
});

test("on screen: a head of headSize px, a shaft clamped to [15, 80] px, and the thinning level shown rises as the view zooms out", () => {
  const u = { headPx: 12, minPx: SHAFT_MIN_PX, maxPx: SHAFT_MAX_PX, radius: 10, thin: true };
  // 1 mm per pixel: a 1 m arrow is capped at 80 px, a 1 mm one raised to 15 px; the head is 12 px either way.
  const wpp = 0.001;
  assert.deepEqual([screenArrow(1, 0, wpp, u).L / wpp, screenArrow(1, 0, wpp, u).H / wpp].map((v) => Math.round(v)), [80, 12]);
  assert.equal(Math.round(screenArrow(0.001, 0, wpp, u).L / wpp), 15);
  assert.equal(Math.round(screenArrow(0.03, 0, wpp, u).L / wpp), 30, "inside the band the shaft keeps its nominal length");
  // Zoomed in, every level shows; zoomed out to the whole model in a few pixels, only the top level.
  assert.equal(screenArrow(1, 0, 1e-6, u).shown, true);
  assert.equal(screenArrow(1, THIN_LEVELS - 1, 10, u).shown, false);
  assert.equal(screenArrow(1, THIN_LEVELS, 10, u).shown, true);
  assert.equal(screenArrow(1, 0, 10, { ...u, thin: false }).shown, true, "thinning off shows everything");
  let last = -1;
  for (const w of [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1]) {
    const need = [...Array(THIN_LEVELS + 1).keys()].find((k) => screenArrow(1, k, w, u).shown)!;
    assert.ok(need >= last, `the level needed never falls as the view zooms out (${w}: ${need})`);
    last = need;
  }
});

test("LoadsLayer: one instance per arrow and per comb bar; head size and thinning are uniforms, so changing them rebuilds nothing", () => {
  const layer = new LoadsLayer();
  const sync = synced(layer);
  const on = reduce(defState, { type: "setLoads", on: true });
  assert.equal(sync(on, defBlobs), true);
  const g = loads3D(on, defBlobs);
  const heads = layer.cones.geometry as THREE.InstancedBufferGeometry;
  assert.equal(heads.instanceCount, g.arrows.length / ARROW_STRIDE);
  assert.equal((layer.lines.geometry as THREE.InstancedBufferGeometry).instanceCount, g.arrows.length / ARROW_STRIDE);
  assert.equal(layer.uniforms.uHeadPx.value, 12);
  const digest = new SceneDigest();
  const before = digest.of(layer.root);
  const bigger = reduce(on, { type: "setLoads", headSize: 20, thin: false });
  assert.equal(sync(bigger, defBlobs), true, "a new head size redraws");
  assert.notEqual(digest.of(layer.root), before, "and the scene digest sees it (ADR 0145 D4: the uniforms are the frame's only change)");
  assert.equal(layer.cones.geometry, heads, "and keeps the instance buffers");
  assert.deepEqual([layer.uniforms.uHeadPx.value, layer.uniforms.uThin.value], [20, 0]);
  assert.equal(sync(bigger, defBlobs), false);
  // ADR 0145 S7a: the records are written into the buffers the layer holds while they fit.
  const colours = () => layer.cones.geometry.getAttribute("color") as THREE.BufferAttribute;
  const was = colours(), version = was.version;
  sync(reduce(bigger, { type: "setLoads", colorBy: "type" }), defBlobs);
  assert.ok(colours() !== was || colours().version > version, "a new colour mode rewrites the records");
  layer.dispose();
});

test("ADR 0145 S7a: an arrow list that shrinks to a prefix of the last one changes only the instance count, and the scene digest sees it", () => {
  // The records left are the head of the buffer already written: no buffer is rewritten (no version bump), so the
  // instance count is the frame's only change (review of #3431).
  class Arrows extends ArrowLayer {
    put(records: Float32Array): boolean {
      return drew(this.root, () => this.upload(records, new Float32Array(0), 1));
    }
  }
  const layer = new Arrows();
  const records = new Float32Array(3 * ARROW_STRIDE).map((_, i) => (i % 7) + 0.5);
  layer.put(records);
  const scene = new THREE.Scene().add(layer.root);
  const digest = new SceneDigest();
  const geometry = layer.cones.geometry as THREE.InstancedBufferGeometry;
  const version = (geometry.getAttribute("aTip") as THREE.InterleavedBufferAttribute).data.version;
  const before = digest.of(scene);
  layer.put(records.slice(0, 2 * ARROW_STRIDE));
  assert.equal(layer.cones.geometry, geometry, "the same geometry");
  assert.equal((geometry.getAttribute("aTip") as THREE.InterleavedBufferAttribute).data.version, version, "no buffer rewritten");
  assert.equal(geometry.instanceCount, 2);
  assert.notEqual(digest.of(scene), before, "the digest sees 3 instances become 2");
  layer.dispose();
});

test("the sizing is written once: the arrow shader embeds each SIZING_EXPR verbatim, and screenArrow evaluates the same strings", () => {
  // The shader as three compiles it: the layer's own patch on three's shader for a line (and for the heads, a basic mesh).
  const layer = new LoadsLayer();
  const sync = synced(layer);
  const compiled = compiledShader(layer.lines);
  const glsl = compiled.vertexShader;
  assert.equal(compiledShader(layer.cones).vertexShader, glsl, "the heads compile the shafts' source");
  for (const [name, expr] of Object.entries(SIZING_EXPR)) {
    assert.ok(glsl.includes(expr), `the shader embeds the ${name} expression`);
    // GLSL has no int-to-float promotion: a bare integer literal is valid JavaScript but a shader compile error.
    assert.doesNotMatch(expr, /(?<![\w.])\d+(?![\d.])/, `${name}: every number literal is a float (12.0, not 12)`);
  }
  // The patch declares the sizing before main() and replaces three's projection with the arrow body: neither chunk survives, and each lands once.
  assert.doesNotMatch(glsl, /#include <project_vertex>/, "the arrow body replaces three's projection");
  assert.match(glsl, /#include <common>\nattribute vec3 aTip;[\s\S]*\nuniform float uHeadPx;[\s\S]*void main\(\) \{[\s\S]*\nvec4 mvAt = /, "attributes and sizing before main(), the body inside it");
  assert.equal(glsl.split(`float shaftLength(float len, float wpp) {\n  return ${SIZING_EXPR.shaft};\n}`).length, 2, "shaftLength is SIZING_EXPR.shaft, declared once");
  // screenArrow's order is the shader's: L from the shaft expression, H from L, then the level the zoom needs, hidden below it when thinning.
  for (const line of [
    "float L = shaftLength( aLen, wpp );",
    `float H = ${SIZING_EXPR.head};`,
    `float need = ${SIZING_EXPR.need};`,
    "( uThin > 0.5 && aLevel < need )",
    "gl_Position = hidden ? vec4( 2.0, 2.0, 2.0, 1.0 ) : projectionMatrix * mvPosition;",
  ]) {
    assert.equal(glsl.split(line).length, 2, `the compiled shader holds, once: ${line}`);
  }
  // The comb bars end at their arrows' drawn tails by the same shaft expression.
  const comb = compiledShader(layer.combs).vertexShader;
  assert.ok(comb.includes(SIZING_EXPR.shaft) && comb.includes("float L = shaftLength( len, worldPerPixel( mvTip ) );"));
  // The program gets the layer's own uniform objects, and the spacing screenArrow assumes: SPACING_PER_HEAD head lengths.
  for (const o of [layer.lines, layer.cones, layer.combs]) {
    const u = compiledShader(o).uniforms;
    for (const [k, v] of Object.entries(layer.uniforms)) assert.equal(u[k], v, `uniform ${k}`);
  }
  sync(reduce(reduce(defState, { type: "setLoads", on: true }), { type: "setLoads", headSize: 20 }), defBlobs);
  assert.equal(layer.uniforms.uSpacingPx.value, 20 * SPACING_PER_HEAD);
  layer.dispose();
  // The twin is the expressions: a shaft at 1 px per mm, under, inside and over the [15, 80] px band.
  const u = { headPx: 10, minPx: 15, maxPx: 80, radius: 1, thin: true };
  assert.deepEqual([0.005, 0.04, 2].map((len) => Math.round(screenArrow(len, 0, 0.001, u).L / 0.001)), [15, 40, 80]);
});

test("VR5-i #3256: the arrow shader's worldPerPixel is the world height of one pixel, against a perspective and an orthographic camera", () => {
  // The compiled shader's own function, run in JavaScript: GLSL's m[col][row] is three's column-major elements[col * 4 + row].
  const layer = new LoadsLayer();
  const sync = synced(layer);
  const glsl = compiledShader(layer.lines).vertexShader;
  layer.dispose();
  const m = /\nfloat worldPerPixel\(vec4 mv\) \{\n([\s\S]*?)\n\}\n/.exec(glsl);
  assert.ok(m, "the arrow shader declares worldPerPixel(vec4 mv)");
  assert.equal(glsl.split("float wpp = worldPerPixel( mvAt );").length, 2, "the arrows size by it, once");
  const body = m[1]!.replace(/projectionMatrix\[(\d)\]\[(\d)\]/g, "P[$1 * 4 + $2]").replace(/\bfloat\s+/g, "let ");
  const wpp = new Function("P", "mv", "uViewportH", body) as (P: number[], mv: { z: number }, h: number) => number;
  const H = 800;
  // Perspective: the view is 2·d·tan(fov/2) high at depth d, over H pixels.
  const persp = new THREE.PerspectiveCamera(50, 1.5, 0.1, 1000);
  for (const d of [0.5, 10, 300]) {
    const want = (2 * d * Math.tan(THREE.MathUtils.degToRad(50) / 2)) / H;
    const got = wpp(persp.projectionMatrix.elements, { z: -d }, H);
    assert.ok(Math.abs(got / want - 1) < 1e-12, `perspective at depth ${d}: ${got}, not ${want}`);
  }
  // Orthographic: (top - bottom) / zoom high at every depth.
  const ortho = new THREE.OrthographicCamera(-6, 6, 4, -4, 0.1, 1000);
  ortho.zoom = 2;
  ortho.updateProjectionMatrix();
  for (const d of [0.5, 300]) {
    const got = wpp(ortho.projectionMatrix.elements, { z: -d }, H);
    assert.ok(Math.abs(got / (8 / 2 / H) - 1) < 1e-12, `orthographic at depth ${d}: ${got}, not ${8 / 2 / H}`);
  }
});

test("each glyph shader compiles to its own program: the comb bars and the arrows have distinct three.js cache keys", () => {
  // three caches a program by customProgramCacheKey(), by default onBeforeCompile.toString(): the same text for
  // every material instanced() patches, so the comb bars were drawn by the arrows' program (their tails never met).
  const layer = new LoadsLayer();
  const sync = synced(layer);
  const key = (o: { material: THREE.Material | THREE.Material[] }) => (o.material as THREE.Material).customProgramCacheKey();
  assert.notEqual(key(layer.lines), key(layer.combs), "shafts and comb bars: two programs");
  assert.equal(key(layer.lines), key(layer.cones), "shafts and heads share the custom key (one shader source); three still keys the double-sided heads apart");
  layer.dispose();
});

// -- VR1-c #3162: the loads overlay hides what the viewport hides -----------------
//
// One `inactiveElements` and one stage-by-name rule (state/activation.ts): the
// overlay hides an element's load exactly when the viewport does not draw the
// element, and a stage name is refused the same way by activation, the overlay's
// pattern stage and the span loads. The oracle is the viewport's own selector
// (selectors.inactiveElements, which state/kernels/visible.ts draws through).

const vr1cTag = shoeState.decls[shoeState.mesh!.elements[0]!]!.element!.metas[0]!.tag;

/** A -10 beamUniform load on the first element, which the /sequence stage `owner` of `names` activates (null: no change rows). */
function vr1cStaged(names: readonly string[], owner: number | null, staged = 1): State {
  const loaded = opsElementLoadsState(shoeState, 2, [["-ele", vr1cTag, "-type", "-beamUniform", "-10.0", "0.0"]]);
  const src = (i: number) => `/opensees/stages/stage_${String(i).padStart(3, "0")}`;
  const owned = owner === null ? null : `${src(owner)}/owned_element_ids`;
  return {
    ...loaded,
    sequence: {
      status: "ready",
      version: "1.0.0",
      attrs: { staged },
      stages: { path: "/sequence/stages", columns: ["order", "name", "source"], rows: names.map((n, i) => [i, n, src(i)]) },
      changes: { path: "/sequence/changes", columns: ["stage", "op", "what", "name", "count", "source"], rows: owned ? [[owner, "activate", "element", "", 1, owned]] : [] },
    },
    stageElements: owned ? { status: "ready", sets: { [owned]: [vr1cTag] } } : { status: "none" },
  };
}

/** `s` on its one results stage (program name `programName`); `fem` pairs the results with the model by fem_hash only. */
function vr1cOnResults(s: State, programName: string, fem = false): State {
  const lineage = { femHash: "f".repeat(64), modelHash: null, resultsHash: null };
  return {
    ...s,
    lineage: fem ? lineage : s.lineage,
    results: {
      path: fem ? "staged.results.h5" : "staged.ladruno",
      version: "1.0.0",
      sourceType: fem ? "native" : "ladruno",
      lineage: fem ? lineage : null,
      partial: null,
      stages: [{ id: "stage_0", name: programName, programName, kind: "static", time: [1], nodal: [], refusedNodal: [], gauss: [], unread: [] }],
      unavailableZones: [],
      openseesVersion: null,
      programDecl: null,
    },
    phase: { axis: [{ kind: "mesh" }, { kind: "results", stage: 0, step: 0 }], at: { kind: "results", stage: 0, step: 0 } },
  };
}

const vr1cStageDef = (index: number, name: string) => ({
  index,
  path: `/opensees/stages/stage_${String(index).padStart(3, "0")}`,
  name,
  attrs: { name },
  analysis: null,
  patterns: [],
  recorders: [],
  bcs: { fix: null, mass: null },
  other: [],
});

/** The element load's drawn size: 10 drawn, 0 hidden. */
const vr1cDrawn = (s: State) => nominal3D(s, shoeBlobs).maxElementLoadMag;

test("VR1-c: results paired by fem_hash only (unbound) hide no element load, as the viewport draws the element", () => {
  const s = vr1cStaged(["a", "b"], 1);
  // Precondition, not vacuous: proved by program name, stage "a" lacks the element and both hide it.
  const proved = vr1cOnResults(s, "a");
  assert.equal(activationNow(proved)!.activation.state, "filtered");
  assert.equal(inactiveElements(proved)!.hidden, 1, "the viewport hides the element");
  assert.equal(vr1cDrawn(proved), 0, "and the overlay hides its load");
  // The same mesh, paired by fem_hash only: no /sequence stage is joined, so nothing is hidden.
  const fem = vr1cOnResults(s, "a", true);
  assert.deepEqual(resultsPairing(fem), { state: "paired", by: "fem_hash" });
  assert.equal(activationNow(fem)!.activation.state, "unbound");
  assert.equal(inactiveElements(fem), null, "the viewport draws the element");
  assert.equal(vr1cDrawn(fem), 10, "so the overlay draws its load (the copy in loads.ts skipped the unbound guard and hid it)");
});

test("VR1-c: a stage name that appears twice is refused the same way by activation, the loads overlay and the span loads", () => {
  // /sequence names "a" twice: activation is ambiguous; neither the viewport nor the overlay hides anything.
  const dup = vr1cOnResults(vr1cStaged(["a", "a"], 1), "a");
  assert.equal(activationNow(dup)!.activation.state, "ambiguous");
  assert.equal(inactiveElements(dup), null);
  assert.equal(vr1cDrawn(dup), 10, "the overlay no longer hides by the first \"a\"");
  const seqSum = loadsSummaryOf(dup);
  assert.equal(seqSum.activeStageIndex, null, "no /sequence stage's patterns are picked");
  assert.match(seqSum.activeStageLabel, /refused: 2 \/sequence stages are named "a"/);
  // /opensees/stages names "a" twice: the overlay's pattern stage and the span loads both refuse it by name.
  const definitions = { ...dup.definitions!, stages: [vr1cStageDef(0, "a"), vr1cStageDef(1, "a")] };
  const defSum = loadsSummaryOf({ ...dup, definitions });
  assert.equal(defSum.activeStageIndex, null, "never the first stage named \"a\"");
  assert.match(defSum.activeStageLabel, /refused: 2 \/opensees stages are named "a"/);
  const span = resolveStageSpanLoads({ definitions, ndm: 2, resultsStage: dup.results!.stages[0]!, time: 1 });
  assert.equal(span.ok, false);
  if (!span.ok) assert.match(span.reason, /2 \/opensees stages are named "a" \(rows 0, 1\), so the results stage pairs with none of them/);
  // A stage picked in the stage list whose name appears twice: the same rule, nothing hidden.
  const picked: State = { ...vr1cStaged(["a", "a"], 1), stage: 0 };
  assert.equal(activationNow(picked, true)!.activation.state, "ambiguous");
  assert.equal(vr1cDrawn(picked), 10);
});

test("VR1-c: an empty stage name pairs with no stage, never the unnamed first one", () => {
  const t = vr1cOnResults(vr1cStaged(["", "b"], 1), "");
  assert.equal(activationNow(t)!.activation.state, "ambiguous");
  assert.equal(inactiveElements(t), null);
  assert.equal(vr1cDrawn(t), 10);
  const definitions = { ...t.definitions!, stages: [vr1cStageDef(0, ""), vr1cStageDef(1, "b")] };
  const span = resolveStageSpanLoads({ definitions, ndm: 2, resultsStage: t.results!.stages[0]!, time: 1 });
  assert.equal(span.ok, false, "the span loads refuse it too, never the stage at its position");
  if (!span.ok) assert.match(span.reason, /has no name, so it pairs with no \/opensees stage/);
});

test("VR1-c: no stages, or one stage, hides nothing", () => {
  const none = vr1cOnResults(vr1cStaged([], null, 0), "a");
  assert.deepEqual(activationNow(none)!.activation, { state: "unstaged" });
  assert.equal(inactiveElements(none), null);
  assert.equal(vr1cDrawn(none), 10);
  // One stage, which activates the element: it exists at that stage.
  const one = vr1cOnResults(vr1cStaged(["a"], 0), "a");
  assert.equal(activationNow(one)!.activation.state, "filtered");
  assert.equal(inactiveElements(one)!.hidden, 0);
  assert.equal(vr1cDrawn(one), 10);
});

test("VR1-c: a reload with the same fem_hash and a new stage list is read afresh, never from the memo", () => {
  const before = vr1cOnResults(vr1cStaged(["a", "b"], 1), "a");
  assert.equal(vr1cDrawn(before), 0);
  // The model re-read: only `sequence` is new (the same stageElements, definitions, mesh and lineage); the stages
  // are now ordered b, a, so stage "a" is order 1, which activates the element. The memo must key on s.sequence.
  const reloaded: State = { ...before, sequence: vr1cStaged(["b", "a"], 1).sequence };
  assert.equal(reloaded.stageElements, before.stageElements);
  assert.equal(reloaded.definitions, before.definitions);
  assert.notEqual(reloaded.sequence, before.sequence);
  assert.equal(inactiveElements(reloaded)!.hidden, 0);
  assert.equal(vr1cDrawn(reloaded), 10);
  assert.equal(vr1cDrawn(before), 0, "and the first stage list again hides it");
});

test("VR1-c: the loads layer redraws when a results re-read re-pairs the same file by model_hash or by fem_hash only (#3201 review)", () => {
  // Element 0 (-10, activated at stage "b") and element 1 (-3, never staged); the results are on stage "a".
  const tag1 = shoeState.decls[shoeState.mesh!.elements[1]!]!.element!.metas[0]!.tag;
  const staged = vr1cStaged(["a", "b"], 1);
  const loaded = opsElementLoadsState(shoeState, 2, [
    ["-ele", vr1cTag, "-type", "-beamUniform", "-10.0", "0.0"],
    ["-ele", tag1, "-type", "-beamUniform", "-3.0", "0.0"],
  ]);
  const byFem = vr1cOnResults({ ...loaded, sequence: staged.sequence, stageElements: staged.stageElements }, "a", true);
  const lineage = { femHash: "f".repeat(64), modelHash: "m".repeat(64), resultsHash: null };
  const byModel: State = { ...byFem, lineage, results: { ...byFem.results!, lineage } };
  // Preconditions: only the pairing differs, and it changes what the overlay must draw.
  assert.deepEqual(resultsPairing(byModel), { state: "paired", by: "model_hash" });
  assert.deepEqual(resultsPairing(byFem), { state: "paired", by: "fem_hash" });
  assert.equal(inactiveElements(byModel, true)!.hidden, 1);
  assert.equal(inactiveElements(byFem, true), null);
  assert.equal(nominal3D(byModel, shoeBlobs).maxElementLoadMag, 3);
  assert.equal(nominal3D(byFem, shoeBlobs).maxElementLoadMag, 10);
  const combs = (st: State) => loads3D(st, shoeBlobs).combs.length / COMB_STRIDE;
  assert.notEqual(combs(byModel), combs(byFem));
  const drawn = (l: LoadsLayer) => (l.combs.geometry as THREE.InstancedBufferGeometry).instanceCount;
  for (const [first, second] of [
    [byModel, byFem],
    [byFem, byModel],
  ] as const) {
    const layer = new LoadsLayer();
    const sync = synced(layer);
    assert.equal(sync(first, shoeBlobs), true);
    assert.equal(drawn(layer), combs(first));
    assert.equal(sync(second, shoeBlobs), true, "the re-paired state is rebuilt, never kept from the cache");
    assert.equal(drawn(layer), combs(second));
    layer.dispose();
  }
});

test("VR1-c: on a stage picked in the stage list the overlay hides the loads of elements not yet active (the selected variant); the viewport draws them", () => {
  const picked: State = { ...vr1cStaged(["a", "b"], 1), stage: 0 };
  assert.equal(activationNow(picked), null, "off the results phases the viewport has no activation");
  assert.equal(inactiveElements(picked), null);
  assert.equal(activationNow(picked, true)!.activation.state, "filtered");
  assert.equal(vr1cDrawn(picked), 0);
  assert.equal(vr1cDrawn({ ...picked, stage: 1 }), 10, "active at stage b");
});
