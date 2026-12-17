// Pure AEM state reducer, geometry/kinematics oracles (ADR 0142 D4/D5, V9 fix),
// block contour colouring, colormap interface crack overlay, and GPU AemLayer
// persistent buffer reuse + disposal tests.

import assert from "node:assert/strict";
import { test } from "node:test";
import * as THREE from "three";
import { AemLayer, aemLookFor, type AemFrame } from "../src/renderer/aem.ts";
import { toLinear } from "../src/renderer/colormapTexture.ts";
import {
  aemCracksOf,
  aemFieldsForDim,
  aemNotices,
  aemScalarRange,
  aemScaleOf,
  buildAemBlockLayout,
  computeAemBlockPositions,
  computeAemBlockScalar,
  computeAemDebrisMask,
  computeAemInterfaceOverlay,
  fillAemBlockColors,
  type AemModelData,
  type AemStepData,
} from "../src/state/aem.ts";
import { NO_DATA_RGB, sampleCmap } from "../src/state/contour.ts";
import { initialState, reduce } from "../src/state/store.ts";
import type { AemStageInfo } from "../src/state/types.ts";

const lin = (c: readonly number[]) => c.map((x) => toLinear(x));
const close = (a: number, b: number, tol = 1e-6, msg = "") =>
  assert.ok(Math.abs(a - b) <= tol, `${msg}: ${a} vs ${b} (diff ${Math.abs(a - b)})`);

/** Two unit cubes (side 2) side-by-side in 3D, plus an isolated third cube. */
function make3DModel(): AemModelData {
  // Unit cube local vertices [-1,1]^3 in standard hex ordering
  const cube = [
    -1, -1, -1, 1, -1, -1, 1, 1, -1, -1, 1, -1,
    -1, -1, 1, 1, -1, 1, 1, 1, 1, -1, 1, 1,
  ];
  const localVertices = new Float64Array([...cube, ...cube, ...cube]);
  return {
    ndm: 3,
    blockIds: new Float64Array([10, 20, 30]),
    centroid0: new Float64Array([0, 0, 0, 2, 0, 0, 6, 0, 0]),
    mass: new Float64Array([2, 3, 4]),
    // Block 0 has anisotropic inertia (1, 10, 100) to test R^T vs R in spatial KE!
    inertia: new Float64Array([1, 10, 100, 5, 5, 5, 2, 2, 2]),
    vertexOffsets: new Float64Array([0, 8, 16, 24]),
    localVertices,
    thickness: null,
    interfaces: {
      ids: new Float64Array([100, 101]),
      // Interface 0 connects block 0 and block 1; interface 1 connects block 1 and block 0
      // Block 2 is isolated (0 touching interfaces -> never vacuous debris!)
      blockPairs: new Float64Array([0, 1, 0, 1]),
      faceSegments: null,
      faceQuads: new Float64Array([
        1, -1, -1, 1, 1, -1, 1, 1, 1, 1, -1, 1,
        1, -1, -1, 1, 1, -1, 1, 1, 1, 1, -1, 1,
      ]),
      numSprings: new Float64Array([4, 4]),
    },
  };
}

function make2DModel(): AemModelData {
  // Two 2x2 squares at (0,0) and (2,0)
  const sq = [-1, -1, 1, -1, 1, 1, -1, 1];
  return {
    ndm: 2,
    blockIds: new Float64Array([1, 2]),
    centroid0: new Float64Array([0, 0, 2, 0]),
    mass: new Float64Array([10, 10]),
    inertia: new Float64Array([4, 4]),
    vertexOffsets: new Float64Array([0, 4, 8]),
    localVertices: new Float64Array([...sq, ...sq]),
    thickness: new Float64Array([0.5, 0.5]),
    interfaces: {
      ids: new Float64Array([1]),
      blockPairs: new Float64Array([0, 1]),
      faceSegments: new Float64Array([1, -1, 1, 1]),
      faceQuads: null,
      numSprings: new Float64Array([3]),
    },
  };
}

test("V9 fix: 3D computeAemBlockPositions applies deform scale BEFORE Rodrigues exponential (preserves rigid edge lengths)", () => {
  const model = make3DModel();
  const layout = buildAemBlockLayout(model);
  const disp = new Float64Array(3 * 6);
  // Moderate finite rotation on block 0
  disp.set([0.1, -0.2, 0.3, 0.25, -0.15, 0.2], 0);

  for (const scale of [1, 5, 20]) {
    const { edges } = computeAemBlockPositions(model, disp, scale, layout);
    // Block 0 has 12 edges of exact length 2.0 in reference config; rigid SO(3) rotation preserves every length!
    for (let e = 0; e < 12; e++) {
      const base = e * 6;
      const len = Math.hypot(
        edges[base + 3]! - edges[base]!,
        edges[base + 4]! - edges[base + 1]!,
        edges[base + 5]! - edges[base + 2]!,
      );
      close(len, 2.0, 1e-5, `scale=${scale} edge=${e} rigid length`);
    }
  }
});

test("3D spatial KE uses w_body = R^T * w_spatial and catches transposed R on anisotropic inertia", () => {
  const model = make3DModel();
  const rx = 0.6, ry = 0.4, rz = 0.3;
  const wx = 1.0, wy = 2.0, wz = 3.0;
  const step: AemStepData = {
    output: 0,
    step: 1,
    time: 0.1,
    displacement: new Float64Array([0, 0, 0, rx, ry, rz, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
    velocity: new Float64Array([2, 0, 0, wx, wy, wz, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
    energy: new Float64Array([0, 0, 0, 0]),
    activeContacts: 0,
    interfaces: null,
  };
  const ke = computeAemBlockScalar(model, step, "KE");

  // Independent closed-form Rodrigues R = exp([theta]_x)
  const th = Math.hypot(rx, ry, rz);
  const kx = rx / th, ky = ry / th, kz = rz / th;
  const c = Math.cos(th), s = Math.sin(th), omc = 1 - c;
  const R = [
    c + kx * kx * omc, kx * ky * omc - kz * s, kx * kz * omc + ky * s,
    ky * kx * omc + kz * s, c + ky * ky * omc, ky * kz * omc - kx * s,
    kz * kx * omc - ky * s, kz * ky * omc + kx * s, c + kz * kz * omc,
  ];
  // w_body = R^T * w_spatial
  const wb = [
    R[0]! * wx + R[3]! * wy + R[6]! * wz,
    R[1]! * wx + R[4]! * wy + R[7]! * wz,
    R[2]! * wx + R[5]! * wy + R[8]! * wz,
  ];
  const expected = 0.5 * 2 * 4 + 0.5 * (1 * wb[0]! ** 2 + 10 * wb[1]! ** 2 + 100 * wb[2]! ** 2);
  // Transposed (wrong!) R * w_spatial
  const wWrong = [
    R[0]! * wx + R[1]! * wy + R[2]! * wz,
    R[3]! * wx + R[4]! * wy + R[5]! * wz,
    R[6]! * wx + R[7]! * wy + R[8]! * wz,
  ];
  const wrong = 0.5 * 2 * 4 + 0.5 * (1 * wWrong[0]! ** 2 + 10 * wWrong[1]! ** 2 + 100 * wWrong[2]! ** 2);
  assert.ok(Math.abs(expected - wrong) > 10, "anisotropic case cleanly separates R^T from R");
  close(ke[0]!, expected, 1e-11, "exact spatial KE");
});

test("is_debris is non-vacuous for isolated blocks and turns 1 only when ALL touching interfaces are separated", () => {
  const model = make3DModel();
  const baseStep = (sep: [number, number]): AemStepData => ({
    output: 0,
    step: 0,
    time: 0,
    displacement: new Float64Array(18),
    velocity: new Float64Array(18),
    energy: new Float64Array(4),
    activeContacts: 0,
    interfaces: { damage: new Float64Array([0.5, 1.0]), separated: new Uint8Array(sep) },
  });

  // One intact, one separated -> blocks 0 & 1 still attached; block 2 isolated -> 0 (not vacuous!)
  assert.deepEqual(Array.from(computeAemDebrisMask(model, baseStep([0, 1]))), [0, 0, 0]);
  // Both separated -> blocks 0 & 1 detached (1), isolated block 2 stays 0!
  assert.deepEqual(Array.from(computeAemDebrisMask(model, baseStep([1, 1]))), [1, 1, 0]);
  assert.deepEqual(Array.from(computeAemBlockScalar(model, baseStep([1, 1]), "is_debris")), [1, 1, 0]);
});

test("fillAemBlockColors uses shared contour ramp, NO_DATA_RGB for NaN, and plainLinear when scalar is null", () => {
  const model = make2DModel();
  const layout = buildAemBlockLayout(model);
  const out = new Float32Array(layout.numTriangles * 9);

  const scalar = new Float64Array([0, 10]);
  const r = aemScalarRange(scalar, "|u|");
  assert.deepEqual(r, { range: { min: 0, max: 10 }, noValue: 0 });
  assert.equal(fillAemBlockColors(layout, scalar, r.range, "turbo", [0.2, 0.3, 0.4], out), 0);

  const c0 = lin(sampleCmap("turbo", 0));
  const c1 = lin(sampleCmap("turbo", 1));
  const t0 = layout.blockTriStarts[0]! * 9;
  const t1 = layout.blockTriStarts[1]! * 9;
  for (let k = 0; k < 3; k++) {
    close(out[t0 + k]!, c0[k]!, 1e-5, `block 0 min rgb[${k}]`);
    close(out[t1 + k]!, c1[k]!, 1e-5, `block 1 max rgb[${k}]`);
  }

  // NaN block gets NO_DATA_RGB
  const withNan = new Float64Array([NaN, 5]);
  const rNan = aemScalarRange(withNan, "|u|");
  assert.equal(fillAemBlockColors(layout, withNan, rNan.range, "turbo", [0.2, 0.3, 0.4], out), 1);
  const noData = lin(NO_DATA_RGB);
  for (let k = 0; k < 3; k++) close(out[t0 + k]!, noData[k]!, 1e-5, `NaN rgb[${k}]`);

  // Plain tint when scalar === null
  assert.equal(fillAemBlockColors(layout, null, null, "turbo", [0.25, 0.5, 0.75], out), 0);
  close(out[t0]!, 0.25);
  close(out[t0 + 1]!, 0.5);
  close(out[t0 + 2]!, 0.75);
});

test("computeAemInterfaceOverlay honours cmap and minDamage threshold in 2D and 3D", () => {
  const m3 = make3DModel();
  const step: AemStepData = {
    output: 0,
    step: 1,
    time: 0.1,
    displacement: new Float64Array(18),
    velocity: new Float64Array(18),
    energy: new Float64Array(4),
    activeContacts: 0,
    // Interface 0: cracked (damage=0.3), Interface 1: separated (damage=1.0, sep=1)
    interfaces: { damage: new Float64Array([0.3, 1.0]), separated: new Uint8Array([0, 1]) },
  };
  const all = computeAemInterfaceOverlay(m3, step, 1.0, { cmap: "turbo", minDamage: 0, theme: "dark" });
  assert.deepEqual(all.counts, { intact: 0, cracked: 1, separated: 1 });
  assert.equal(all.ribbonVertexCount, (2 + 4) * 3, "cracked (2 tris) + separated (4 tris)");

  // Threshold 0.5 filters out the 0.3 cracked interface while keeping the separated one!
  const filtered = computeAemInterfaceOverlay(m3, step, 1.0, { cmap: "turbo", minDamage: 0.5, theme: "dark" });
  assert.deepEqual(filtered.counts, { intact: 0, cracked: 1, separated: 1 });
  assert.equal(filtered.ribbonVertexCount, 4 * 3, "only separated interface ribbons remain above minDamage=0.5");
});

test("s.aem reducer lifecycle, standalone auto-enable of deform & cracks, and selectors", () => {
  const st: AemStageInfo = {
    id: "MODEL_STAGE[0]",
    name: "MODEL_STAGE[0]",
    ndm: 3,
    numBlocks: 3,
    numInterfaces: 2,
    hasInterfaces: true,
    nOutputs: 4,
    steps: [0, 1, 2, 3],
    time: [0, 0.1, 0.2, 0.3],
    fields: aemFieldsForDim(3),
    torn: null,
  };
  let s = reduce(initialState, { type: "aemOpened", path: "/tmp/collapse.ladruno" });
  assert.equal(s.aem?.status, "loading");
  s = reduce(s, { type: "aemLoaded", path: "/tmp/collapse.ladruno", stages: [st], unread: [] });
  assert.equal(s.aem?.status, "ready");
  assert.equal(s.aem?.output, 3, "starts at last committed output");
  assert.equal(s.aem?.colour, "|u|");
  assert.equal(s.deform.on, true, "auto-enables deformed shape on standalone AEM load");
  assert.equal(s.cracks.on, true, "auto-enables unified cracks on standalone AEM load with interfaces");

  s = reduce(s, { type: "setAemOutput", output: 1 });
  assert.equal(s.aem?.output, 1);
  s = reduce(s, { type: "setAemColour", colour: "KE" });
  assert.equal(s.aem?.colour, "KE");
  assert.throws(() => reduce(s, { type: "setAemOutput", output: 99 }), RangeError);

  s = reduce(s, {
    type: "aemFrame",
    frame: {
      stage: 0,
      output: 1,
      status: "ready",
      error: null,
      blocks: 3,
      noValue: 0,
      range: { min: 0, max: 12.5 },
      intactInterfaces: 1,
      crackedInterfaces: 1,
      separatedInterfaces: 0,
      debrisBlocks: 0,
      activeContacts: 2,
    },
  });
  const sc = aemScaleOf(s);
  assert.ok(sc && sc.title.includes("Kinetic energy KE"));
  assert.deepEqual(aemCracksOf(s), {
    stageName: "MODEL_STAGE[0]",
    ndm: 3,
    numInterfaces: 2,
    intact: 1,
    cracked: 1,
    separated: 0,
    hasCrackWidth: false,
    hasStateCode: false,
    maxCrackWidth: null,
    stateCounts: null,
    unitLength: null,
  });
  assert.ok(aemNotices(s).some((n) => n.includes("3 blocks") && n.includes("2 contacts")));

  s = reduce(s, { type: "aemClosed" });
  assert.equal(s.aem, null);
});

test("V2/V4/V5: same-path re-read preserves user deform/cracks toggles, loading keeps last counts, minDamage is independent of minOpening", () => {
  const st: AemStageInfo = {
    id: "MODEL_STAGE[0]",
    name: "MODEL_STAGE[0]",
    ndm: 3,
    numBlocks: 3,
    numInterfaces: 16,
    hasInterfaces: true,
    nOutputs: 4,
    steps: [0, 1, 2, 3],
    time: [0, 0.1, 0.2, 0.3],
    fields: aemFieldsForDim(3),
    torn: null,
  };
  // First load of a new standalone AEM path turns deform on at scale=1 and cracks on.
  let s = reduce(initialState, { type: "setDeformScale", scale: 5 });
  s = reduce(s, { type: "aemOpened", path: "/tmp/a.ladruno" });
  s = reduce(s, { type: "aemLoaded", path: "/tmp/a.ladruno", stages: [st], unread: [] });
  assert.equal(s.deform.on, true);
  assert.equal(s.deform.scale, 1, "first standalone AEM load resets true scale 1.0");
  assert.equal(s.cracks.on, true);

  // User switches both off and changes scale; re-opening/re-loading the SAME path must NOT turn them back on (V2).
  s = reduce(s, { type: "setDeform", on: false });
  s = reduce(s, { type: "setDeformScale", scale: 4 });
  s = reduce(s, { type: "setCracks", on: false, minOpening: 2.0, minDamage: 0.35 });
  assert.equal(s.cracks.minOpening, 2.0);
  assert.equal(s.cracks.minDamage, 0.35);
  assert.throws(() => reduce(s, { type: "setCracks", minDamage: 1.5 }), RangeError);
  assert.throws(() => reduce(s, { type: "setCracks", minDamage: -0.1 }), RangeError);

  s = reduce(s, { type: "aemOpened", path: "/tmp/a.ladruno" });
  s = reduce(s, { type: "aemLoaded", path: "/tmp/a.ladruno", stages: [st], unread: [] });
  assert.equal(s.deform.on, false, "V2: re-read keeps deformed off");
  assert.equal(s.deform.scale, 4, "V2: re-read keeps user scale");
  assert.equal(s.cracks.on, false, "V2: re-read keeps cracks off");

  // Loading a NEW path resets to first-load defaults.
  s = reduce(s, { type: "aemOpened", path: "/tmp/b.ladruno" });
  s = reduce(s, { type: "aemLoaded", path: "/tmp/b.ladruno", stages: [st], unread: [] });
  assert.equal(s.deform.on, true);
  assert.equal(s.deform.scale, 1);
  assert.equal(s.cracks.on, true);

  // V4: ready counts are preserved while the next output is loading (never flashes all-intact).
  s = reduce(s, {
    type: "aemFrame",
    frame: {
      stage: 0,
      output: 3,
      status: "ready",
      error: null,
      blocks: 3,
      noValue: 0,
      range: { min: 0, max: 1 },
      intactInterfaces: 10,
      crackedInterfaces: 4,
      separatedInterfaces: 2,
      debrisBlocks: 1,
      activeContacts: 0,
    },
  });
  s = reduce(s, { type: "setAemOutput", output: 2 });
  s = reduce(s, {
    type: "aemFrame",
    frame: {
      stage: 0,
      output: 2,
      status: "loading",
      error: null,
      blocks: 0,
      noValue: 0,
      range: null,
      intactInterfaces: 0,
      crackedInterfaces: 0,
      separatedInterfaces: 0,
      debrisBlocks: 0,
      activeContacts: 0,
    },
  });
  assert.deepEqual(aemCracksOf(s), {
    stageName: "MODEL_STAGE[0]",
    ndm: 3,
    numInterfaces: 16,
    intact: 10,
    cracked: 4,
    separated: 2,
    hasCrackWidth: false,
    hasStateCode: false,
    maxCrackWidth: null,
    stateCounts: null,
    unitLength: null,
  });
});

test("AemLayer pre-allocates persistent GPU buffers once per stage and disposes cleanly on stage switch or null", () => {
  const model = make2DModel();
  const step: AemStepData = {
    output: 0,
    step: 0,
    time: 0,
    displacement: new Float64Array([0, 0, 0, 0.2, 0, 0.1]),
    velocity: new Float64Array(6),
    energy: new Float64Array(4),
    activeContacts: 0,
    interfaces: { damage: new Float64Array([0.6]), separated: new Uint8Array([0]) },
  };
  const makeFrame = (over: Partial<AemFrame> = {}): AemFrame => ({
    stageKey: "x.ladruno|1|MODEL_STAGE[0]",
    ndm: 2,
    model,
    step,
    deformOn: true,
    deformScale: 1,
    deformGhost: false,
    scalar: new Float64Array([0, 0.2]),
    range: { min: 0, max: 0.2 },
    cmap: "turbo",
    showCracks: true,
    crackCmap: "turbo",
    minDamage: 0,
    opacity: 1,
    showEdges: true,
    fit: false,
    ...over,
  });

  const layer = new AemLayer();
  const look = aemLookFor("dark");
  layer.show(makeFrame(), look);
  assert.equal(layer.blockCount, 2);
  const childrenBefore = [...layer.root.children];
  const disposed: string[] = [];
  for (const child of childrenBefore) {
    const obj = child as THREE.Mesh;
    obj.geometry.addEventListener("dispose", () => disposed.push(child.name));
  }

  // Same stageKey scrub with scale + ghost + different cmap -> zero reallocations / disposals!
  layer.show(makeFrame({ deformScale: 5, deformGhost: true, cmap: "viridis" }), look);
  assert.deepEqual(layer.root.children, childrenBefore);
  assert.deepEqual(disposed, []);
  const ghost = layer.root.children.find((c) => c.name === "aem reference ghost")!;
  assert.equal(ghost.visible, true);

  // Stage key change disposes all previous geometries before allocating new ones.
  layer.show(makeFrame({ stageKey: "x.ladruno|2|MODEL_STAGE[0]" }), look);
  assert.equal(disposed.length, childrenBefore.length);

  // show(null) clears the root completely.
  layer.show(null, look);
  assert.equal(layer.root.children.length, 0);
  assert.equal(layer.bounds(), null);
});
