// ADR 0142 Slice 5 — Contract 2 minor-4 apeGmshViewer reader, ACTIVE hiding,
// unified Cracks (crack_width + state_code swatches), Springs ArrowLayer glyphs
// (rebars + contacts), Round 14 Y2 synthesized notice, and live SWMR 1 -> 4 reopen.

import assert from "node:assert/strict";
import { copyFileSync, mkdtempSync, rmSync, utimesSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import * as h5wasm from "h5wasm/node";
import { ResultsHost } from "../src/main/results.ts";
import { renderCracks } from "../src/panels/cracks.ts";
import { renderSprings } from "../src/panels/springs.ts";
import { openLadruno } from "../src/reader/ladruno.ts";
import type { ResultsH5 } from "../src/reader/results.ts";
import { elementMaskOf } from "../src/state/kernels/visible.ts";
import {
  AEM_STATE_CODE_SWATCHES,
  aemFieldsForDim,
  aemNotices,
  aemScalarRange,
  buildAemBlockLayout,
  buildAemSpringsArrows3D,
  computeAemBlockPositions,
  computeAemBlockScalar,
  computeAemDebrisMask,
  computeAemInterfaceOverlay,
  type AemModelData,
  type AemStepData,
} from "../src/state/aem.ts";
import { BlobStore } from "../src/state/blobs.ts";
import { ARROW_STRIDE } from "../src/state/loads.ts";
import { initialState, reduce } from "../src/state/reduce.ts";
import type { AemStageInfo, Event, MeshInfo, State } from "../src/state/types.ts";

const VIEWER_DIR = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const V4_DIR = resolve(VIEWER_DIR, "..", "tests", "fixtures", "aem", "fork_9b0265edc_v1m4");

class FakeEl {
  tagName: string;
  className = "";
  textContent = "";
  title = "";
  type = "";
  value = "";
  min = "";
  max = "";
  step = "";
  selected = false;
  style: Record<string, string> = {};
  children: FakeEl[] = [];
  listeners = new Map<string, ((ev: unknown) => void)[]>();
  constructor(tag: string) {
    this.tagName = tag.toUpperCase();
  }
  append(...nodes: (FakeEl | string)[]): void {
    for (const n of nodes) {
      if (typeof n === "string") this.textContent += n;
      else this.children.push(n);
    }
  }
  addEventListener(type: string, fn: (ev: unknown) => void): void {
    const list = this.listeners.get(type) ?? [];
    list.push(fn);
    this.listeners.set(type, list);
  }
  removeEventListener(type: string, fn: (ev: unknown) => void): void {
    const list = this.listeners.get(type);
    if (!list) return;
    const i = list.indexOf(fn);
    if (i >= 0) list.splice(i, 1);
  }
  setCustomValidity(_msg: string): void {}
  dispatch(type: string): void {
    for (const fn of this.listeners.get(type) ?? []) fn({ target: this });
  }
  findAll(pred: (e: FakeEl) => boolean): FakeEl[] {
    const out: FakeEl[] = [];
    const walk = (n: FakeEl) => {
      if (pred(n)) out.push(n);
      for (const c of n.children) walk(c);
    };
    walk(this);
    return out;
  }
}

function withFakeDom<T>(fn: () => T): T {
  const prev = (globalThis as { document?: unknown }).document;
  (globalThis as { document?: unknown }).document = {
    createElement: (tag: string) => new FakeEl(tag),
    documentElement: { dataset: { theme: "dark" } },
  };
  try {
    return fn();
  } finally {
    if (prev === undefined) delete (globalThis as { document?: unknown }).document;
    else (globalThis as { document?: unknown }).document = prev;
  }
}

test("fork 2D minor-4 RC cantilever: <i4 IDs, D6 diagnostics, rebars, and contract1 geometry", async () => {
  await h5wasm.ready;
  const h5 = h5wasm as unknown as ResultsH5;
  const p = join(V4_DIR, "aem_2d_v1m4.ladruno");

  const rf = openLadruno(h5, p);
  try {
    assert.equal(rf.index.formatMinorVersion, 4);
    assert.ok(rf.aem, "minor-4 AEM file exposes rf.aem");
    assert.equal(rf.aem.refused.length, 0, `unexpected refusals: ${JSON.stringify(rf.aem.refused)}`);
    assert.equal(rf.aem.stages.length, 1);

    const meta = rf.aem.stages[0]!;
    assert.equal(meta.formatMinorVersion, 4);
    assert.equal(meta.ndm, 2);
    assert.equal(meta.numBlocks, 4);
    assert.equal(meta.numInterfaces, 3);
    assert.equal(meta.numRebars, 6);
    assert.equal(meta.hasActiveMask, true);
    assert.equal(meta.hasCrackWidth, true);
    assert.equal(meta.hasForce, true);
    assert.equal(meta.hasStateCode, true);
    assert.equal(meta.geometrySource, "contract1");
    assert.equal(meta.unitLength, "m");
    assert.equal(meta.unitForce, "N");
    assert.equal(meta.unitTime, "s");
    assert.ok(meta.sourceSetId && meta.sourceSetId.length === 36);

    const model = rf.aem.readModel(meta.stageId);
    assert.deepEqual([...model.blockIds], [101, 102, 103, 104]);
    assert.ok(model.interfaces);
    assert.deepEqual([...model.interfaces.ids], [501, 502, 503]);
    assert.ok(model.rebars);
    assert.equal(model.rebars.ids.length, 6);

    const last = rf.aem.readOutput(meta.stageId, meta.nOutputs - 1);
    assert.ok(last.active);
    assert.deepEqual([...last.active], [1, 1, 1, 1]);
    assert.ok(last.interfaces?.crackWidth);
    assert.ok(last.interfaces.crackWidth[0]! > 1e-3);
    assert.ok(last.interfaces.force && last.interfaces.force.length === 9);
    assert.ok(last.interfaces.stateCode);
    assert.deepEqual([...last.interfaces.stateCode], [1, 1, 0]);
    assert.ok(last.rebars);
    assert.equal(last.rebars.stateCode[0], 1, "top support rebar yielded");
    assert.ok(last.rebars.stress[0]! > 4e8);
  } finally {
    rf.close();
  }
});

test("Round 14 Y2: fork 2D synthesized geometry surfaces banner notice", async () => {
  await h5wasm.ready;
  const h5 = h5wasm as unknown as ResultsH5;
  const p = join(V4_DIR, "aem_2d_v1m4_synth.ladruno");
  const host = new ResultsHost(h5, h5wasm.ready);
  try {
    const openAns = await host.open(p);
    assert.equal(openAns.ok, true);
    const ix = host.aemIndex(p);
    assert.equal(ix.ok, true);
    if (!ix.ok) return;
    assert.equal(ix.stages[0]!.geometrySource, "synthesized");

    let s = reduce(initialState, { type: "aemOpened", path: p });
    s = reduce(s, { type: "aemLoaded", path: p, stages: ix.stages, unread: ix.unread });
    const notices = aemNotices(s);
    assert.ok(
      notices.some((n) => n.includes("synthesized") && n.includes("-aemModel")),
      `expected synthesized geometry notice, got: ${JSON.stringify(notices)}`,
    );
  } finally {
    host.close();
  }
});

test("fork 2D transient minor-4 reads canonical ON_DOMAIN/energyBalance", async () => {
  await h5wasm.ready;
  const h5 = h5wasm as unknown as ResultsH5;
  const p = join(V4_DIR, "aem_2d_v1m4_transient.ladruno");
  const rf = openLadruno(h5, p);
  try {
    assert.ok(rf.aem);
    const meta = rf.aem.stages[0]!;
    assert.equal(meta.hasDomainEnergy, true);
    const out = rf.aem.readOutput(meta.stageId, meta.nOutputs - 1);
    assert.ok(out.domainEnergy);
    assert.deepEqual(out.domainEnergy.components.slice(0, 6), ["KE", "IE", "DW", "ULW", "RES", "ERR"]);
    assert.ok(out.domainEnergy.values[0]! >= 0);
  } finally {
    rf.close();
  }
});

test("fork 3D minor-4 live deactivation: ACTIVE=0 collapses block geometry and excludes from scalar range & debris", async () => {
  await h5wasm.ready;
  const h5 = h5wasm as unknown as ResultsH5;
  const p = join(V4_DIR, "aem_3d_v1m4.ladruno");
  const rf = openLadruno(h5, p);
  try {
    assert.ok(rf.aem);
    const meta = rf.aem.stages[0]!;
    assert.equal(meta.ndm, 3);
    assert.equal(meta.numBlocks, 3);
    const model = rf.aem.readModel(meta.stageId);
    const layout = buildAemBlockLayout(model);

    // Step 0: all active [1, 1, 1]
    const out0 = rf.aem.readOutput(meta.stageId, 0);
    assert.deepEqual([...out0.active!], [1, 1, 1]);
    // Last step: block 2 (tag 103) deactivated [1, 1, 0]
    const outLast = rf.aem.readOutput(meta.stageId, meta.nOutputs - 1);
    assert.deepEqual([...outLast.active!], [1, 1, 0]);

    const geom0 = computeAemBlockPositions(model, out0.displacement, 1.0, layout, undefined, undefined, out0.active);
    const geomLast = computeAemBlockPositions(model, outLast.displacement, 1.0, layout, undefined, undefined, outLast.active);

    const b2Start = layout.blockTriStarts[2]! * 9;
    const b2End = layout.blockTriStarts[3]! * 9;
    const b1Start = layout.blockTriStarts[1]! * 9;
    const b1End = layout.blockTriStarts[2]! * 9;
    // Block 2 had non-zero vertices at step 0, and collapses to all-zero when ACTIVE=0
    assert.ok(geom0.triangles.subarray(b2Start, b2End).some((v) => v !== 0));
    assert.ok(geomLast.triangles.subarray(b2Start, b2End).every((v) => v === 0));
    // Active block 1 stays non-zero
    assert.ok(geomLast.triangles.subarray(b1Start, b1End).some((v) => v !== 0));

    // Scalar & range exclude inactive block without counting it as noValue
    const scalar = computeAemBlockScalar(model, outLast, "|u|");
    assert.ok(Number.isNaN(scalar[2]!));
    const r = aemScalarRange(scalar, "|u|", outLast.active);
    assert.equal(r.noValue, 0);
    assert.ok(r.range !== null);

    // Inactive block is never debris even if its touching interface is separated
    const fakeSepStep: AemStepData = {
      ...outLast,
      interfaces: {
        damage: new Float64Array([0, 1]),
        separated: new Uint8Array([0, 1]),
        crackWidth: outLast.interfaces?.crackWidth ?? null,
        force: outLast.interfaces?.force ?? null,
        stateCode: new Uint8Array([0, 4]),
      },
    };
    const debris = computeAemDebrisMask(model, fakeSepStep);
    assert.equal(debris[2], 0, "inactive block must never be marked as debris");
  } finally {
    rf.close();
  }
});

test("fork mixed FE + AEM minor-4: ON_ELEMENTS/ACTIVE 1 -> 0 -> 1 drives elementMaskOf hiding", async () => {
  await h5wasm.ready;
  const h5 = h5wasm as unknown as ResultsH5;
  const p = join(V4_DIR, "mixed_fe_aem_v1m4.ladruno");
  const host = new ResultsHost(h5, h5wasm.ready);
  try {
    const openAns = await host.open(p);
    assert.equal(openAns.ok, true);
    if (!openAns.ok) return;
    const sid = openAns.meta.stages[0]!.id;

    const s0 = host.readStep({ path: p, stage: sid, step: 0, seq: 1 });
    const s1 = host.readStep({ path: p, stage: sid, step: 1, seq: 2 });
    const s2 = host.readStep({ path: p, stage: sid, step: 2, seq: 3 });
    assert.equal(s0.ok && s1.ok && s2.ok, true);
    if (!s0.ok || !s1.ok || !s2.ok) return;

    assert.deepEqual([...s0.elementActive!.ids], [1, 2]);
    assert.deepEqual([...s0.elementActive!.active], [1, 1]);
    assert.deepEqual([...s1.elementActive!.active], [1, 0]);
    assert.deepEqual([...s2.elementActive!.active], [1, 1]);

    // Verify elementMaskOf masks FE element 2 at step 1 and unmasks at step 0 & step 2
    const blobs = new BlobStore();
    const lineEl = blobs.put("le", new Int32Array([0, 1]), [2]);
    const triEl = blobs.put("te", new Int32Array(0), [0]);
    const dummyRef = blobs.put("d", new Float32Array(0), [0]);
    const mesh: MeshInfo = {
      linePositions: dummyRef,
      triPositions: dummyRef,
      edgePositions: dummyRef,
      lineElement: lineEl,
      triElement: triEl,
      lineGroup: lineEl,
      triGroup: triEl,
      elements: ["mesh/element/1", "mesh/element/2"],
      legend: [],
      adjacency: [],
      center: [0, 0, 0],
      radius: 1,
      counts: { lineCells: 2, faceCells: 0, solidCells: 0, opsOnly: 0, points: 0 },
      warnings: [],
      vertexNodes: { line: dummyRef, tri: dummyRef, edge: dummyRef },
    };
    const st: State = {
      ...initialState,
      decls: {
        "mesh/element/1": {
          path: "mesh/element/1", kind: "element", type: "line2", name: "1", nameSource: "id", h5: "", tag: 1,
          params: [], refs: {}, links: {}, problems: [], fields: [],
          element: { femId: 1, cell: null, inlineNodes: [], groups: [], metas: [{ type: "elasticBeamColumn", tag: 1, h5: "", row: 0, args: [] }] },
        },
        "mesh/element/2": {
          path: "mesh/element/2", kind: "element", type: "line2", name: "2", nameSource: "id", h5: "", tag: 2,
          params: [], refs: {}, links: {}, problems: [], fields: [],
          element: { femId: 2, cell: null, inlineNodes: [], groups: [], metas: [{ type: "elasticBeamColumn", tag: 2, h5: "", row: 1, args: [] }] },
        },
      },
    };
    assert.equal(elementMaskOf(st, mesh, blobs, s0.elementActive), null);
    const m1 = elementMaskOf(st, mesh, blobs, s1.elementActive);
    assert.ok(m1);
    assert.deepEqual([...m1.mask], [0, 1]);
    assert.equal(elementMaskOf(st, mesh, blobs, s2.elementActive), null);
  } finally {
    host.close();
  }
});

test("Round 14 live SWMR reopen: file opened at minor 1 detects in-place minor 1 -> 4 upgrade on reopen", async () => {
  await h5wasm.ready;
  const h5 = h5wasm as unknown as ResultsH5;
  const dir = mkdtempSync(join(tmpdir(), "agv-swmr-1to4-"));
  const liveFile = join(dir, "live.ladruno");
  const minor1Src = join(VIEWER_DIR, "fixtures", "ladruno_truss2d.ladruno");
  const minor4Src = join(V4_DIR, "aem_2d_v1m4.ladruno");
  const host = new ResultsHost(h5, h5wasm.ready);
  try {
    // 1. Open as minor-1 pure-FE file
    copyFileSync(minor1Src, liveFile);
    const open1 = await host.open(liveFile);
    assert.equal(open1.ok, true);
    const aem1 = host.aemIndex(liveFile);
    assert.equal(aem1.ok, false, "minor 1 file has no AEM stages");

    // 2. Simulate live SWMR writer upgrading INFO/FORMAT_MINOR_VERSION 1 -> 4 on disk
    host.close();
    copyFileSync(minor4Src, liveFile);
    const future = new Date(Date.now() + 2000);
    utimesSync(liveFile, future, future);

    // 3. Subsequent read detects changed file and demands re-index
    const probe = host.aemIndex(liveFile);
    assert.equal(probe.ok, false);
    assert.equal("changed" in probe && probe.changed, true);

    // 4. Re-opening re-reads INFO/FORMAT_MINOR_VERSION = 4 and discovers the AEM stage
    const open4 = await host.open(liveFile);
    assert.equal(open4.ok, true);
    const aem4 = host.aemIndex(liveFile);
    assert.equal(aem4.ok, true);
    if (aem4.ok) {
      assert.equal(aem4.stages.length, 1);
      assert.equal(aem4.stages[0]!.formatMinorVersion, 4);
      assert.equal(aem4.stages[0]!.numBlocks, 4);
    }
  } finally {
    host.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test("unified #cracks (crack_width + state_code swatches) and #springs (rebar & contact ArrowLayer glyphs)", () => {
  const model: AemModelData = {
    ndm: 2,
    formatMinorVersion: 4,
    geometrySource: "contract1",
    blockIds: new Float64Array([101, 102, 103]),
    centroid0: new Float64Array([0.25, 0.2, 0.75, 0.2, 1.25, 0.2]),
    mass: new Float64Array([10, 10, 10]),
    inertia: new Float64Array([1, 1, 1]),
    vertexOffsets: new Float64Array([0, 4, 8, 12]),
    localVertices: new Float64Array([
      -0.25, -0.2, 0.25, -0.2, 0.25, 0.2, -0.25, 0.2,
      -0.25, -0.2, 0.25, -0.2, 0.25, 0.2, -0.25, 0.2,
      -0.25, -0.2, 0.25, -0.2, 0.25, 0.2, -0.25, 0.2,
    ]),
    thickness: new Float64Array([0.2, 0.2, 0.2]),
    interfaces: {
      ids: new Float64Array([501, 502]),
      blockPairs: new Float64Array([0, 1, 1, 2]),
      faceSegments: new Float64Array([0.5, 0.0, 0.5, 0.4, 1.0, 0.0, 1.0, 0.4]),
      faceQuads: null,
      numSprings: new Float64Array([6, 6]),
    },
    rebars: {
      ids: new Float64Array([1, 2]),
      ifaceIndex: new Float64Array([0, 1]),
      anchor0: new Float64Array([0.5, 0.35, 1.0, 0.05]),
      axis0: new Float64Array([1.0, 0.0, 1.0, 0.0]),
      area: new Float64Array([2e-4, 2e-4]),
    },
  };
  const step: AemStepData = {
    output: 1,
    step: 2,
    time: 0.2,
    displacement: new Float64Array([0, 0, 0, 0.001, -0.002, -0.004, 0.002, -0.006, -0.008]),
    velocity: new Float64Array(9),
    active: new Uint8Array([1, 1, 1]),
    energy: new Float64Array(4),
    activeContacts: 1,
    interfaces: {
      damage: new Float64Array([0.4, 1.0]),
      separated: new Uint8Array([0, 1]),
      crackWidth: new Float64Array([0.0015, 0.004]),
      force: new Float64Array([1000, -200, 50, 0, 0, 0]),
      stateCode: new Uint8Array([1, 4]),
    },
    rebars: {
      strain: new Float64Array([0.005, 0.001]),
      stress: new Float64Array([4.3e8, 2.0e8]),
      stateCode: new Uint8Array([1, 0]),
    },
    contacts: {
      points: new Float64Array([1.25, 0.0]),
      force: new Float64Array([0.0, 150.0]),
      pairIds: new Float64Array([103, -1]),
    },
  };

  // Overlay in state_code & crack_width modes
  const ovSc = computeAemInterfaceOverlay(model, step, 1.0, { cmap: "turbo", minDamage: 0, field: "state_code", theme: "dark" });
  assert.deepEqual(ovSc.stateCounts, [0, 1, 0, 0, 1]);
  assert.equal(ovSc.maxCrackWidth, 0.004);
  assert.ok(ovSc.ribbonVertexCount > 0);

  const ovCw = computeAemInterfaceOverlay(model, step, 1.0, { cmap: "turbo", minDamage: 0, minOpening: 0.002, field: "crack_width", theme: "dark" });
  // Interface 0 (cw=0.0015 < 0.002) is filtered out; interface 1 (separated) stays drawn
  assert.equal(ovCw.ribbonVertexCount, 12);

  // Springs ArrowLayer builder emits 2 rebar arrows + 1 contact force arrow,
  // elevated onto the front +z face of 2D extruded blocks so they are never occluded.
  const built = buildAemSpringsArrows3D(model, step, 1.0, 1.0, { scale: 1, colorBy: "mono", theme: "dark" });
  assert.equal(built.rebarCount, 2);
  assert.equal(built.contactCount, 1);
  assert.equal(built.arrows.length, 3 * ARROW_STRIDE);
  for (let i = 0; i < 3; i++) {
    assert.ok(built.arrows[i * ARROW_STRIDE + 2]! > 0.5 * 0.2, `2D arrow ${i} must sit proud of +z block face`);
  }

  // Panels: #cracks offers crack_width + state_code swatches; #springs unhides without FE mesh
  const stage: AemStageInfo = {
    id: "stage_0",
    name: "MODEL_STAGE[0]",
    formatMinorVersion: 4,
    ndm: 2,
    numBlocks: 3,
    numInterfaces: 2,
    hasInterfaces: true,
    hasActiveMask: true,
    hasCrackWidth: true,
    hasForce: true,
    hasStateCode: true,
    numRebars: 2,
    hasContacts: true,
    geometrySource: "contract1",
    unitLength: "m",
    unitForce: "N",
    nOutputs: 2,
    steps: [1, 2],
    time: [0.1, 0.2],
    fields: aemFieldsForDim(2),
    torn: null,
  };
  let s = reduce(initialState, { type: "aemOpened", path: "/tmp/rc.ladruno" });
  s = reduce(s, { type: "aemLoaded", path: "/tmp/rc.ladruno", stages: [stage], unread: [] });
  s = reduce(s, {
    type: "aemFrame",
    frame: {
      stage: 0, output: 1, status: "ready", error: null, blocks: 3, activeBlocks: 3, noValue: 0,
      range: { min: 0, max: 0.006 }, intactInterfaces: 0, crackedInterfaces: 1, separatedInterfaces: 1,
      stateCounts: [0, 1, 0, 0, 1], maxCrackWidth: 0.004, debrisBlocks: 1, activeContacts: 1,
      numRebars: 2, yieldedRebars: 1, rupturedRebars: 0,
    },
  });
  s = reduce(s, { type: "setCracks", aemField: "state_code" });

  withFakeDom(() => {
    const events: Event[] = [];
    const cr = renderCracks(s, (e) => events.push(e)) as unknown as FakeEl | null;
    assert.ok(cr);
    const opts = cr.findAll((e) => e.tagName === "OPTION" && ["damage", "crack_width", "state_code"].includes(e.value));
    assert.deepEqual(opts.map((o) => o.value), ["damage", "crack_width", "state_code"]);
    const swatches = cr.findAll((e) => e.className.includes("cracks-state-chip"));
    assert.equal(swatches.length, AEM_STATE_CODE_SWATCHES.length);

    const sp = renderSprings(s, (e) => events.push(e)) as unknown as FakeEl | null;
    assert.ok(sp, "#springs unhides for standalone AEM with rebars/contacts");
    assert.ok(sp.findAll((e) => e.className.includes("springs-aem-row")).length === 1);
  });
});
