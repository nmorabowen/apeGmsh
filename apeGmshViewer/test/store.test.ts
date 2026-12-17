// The D6 store: the reducer is pure (no mutation, plain data only), the
// event union is exhaustive, and the chain the selector derives from the
// state equals, field for field, the goldens the retired V1 resolver gave on
// the fixture and on the synthetic fail-closed models.

import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { fileURLToPath } from "node:url";
import { test } from "node:test";
import type { Chain, ChainNode, ElementRef } from "../src/chain/resolve.ts";
import { buildMesh } from "../src/mesh/build.ts";
import type { ElementMeta, ModelFile, OpsObject, Param } from "../src/model/types.ts";
import { openModel } from "../src/reader/node.ts";
import { emptyDefinitions } from "../src/reader/read.ts";
import { BlobStore } from "../src/state/blobs.ts";
import { cellPath, opsRowPath } from "../src/state/decls.ts";
import { loadModel } from "../src/state/load.ts";
import { chainOf, failureOf, inspected, refusalsOf } from "../src/state/selectors.ts";
import { initialState, reduce, Store, type Event, type State } from "../src/state/store.ts";
import type { EventType, ModelLoad, Pick } from "../src/state/types.ts";
import { blobRefsOf, Effects, parseRefusal, type Bridge, type OpenSet } from "../src/effects.ts";
import type { Focus } from "../src/renderer/selection.ts";

const FIXTURE = fileURLToPath(new URL("../fixtures/shoebuckle.h5", import.meta.url));

// ---- plain-data check -------------------------------------------------------

/** Fails on anything that is not a record, array, string, number, boolean or null. */
export function assertPlain(v: unknown, at = "state"): void {
  if (v === null || typeof v === "string" || typeof v === "number" || typeof v === "boolean") return;
  if (typeof v !== "object") throw new Error(`${at}: ${typeof v} is not plain data`);
  if (ArrayBuffer.isView(v) || v instanceof ArrayBuffer) throw new Error(`${at}: a ${v.constructor.name} is in the state`);
  if (v instanceof Map || v instanceof Set) throw new Error(`${at}: a ${v.constructor.name} is in the state`);
  if (Array.isArray(v)) {
    v.forEach((x, i) => assertPlain(x, `${at}[${i}]`));
    return;
  }
  const proto = Object.getPrototypeOf(v);
  if (proto !== Object.prototype && proto !== null) throw new Error(`${at}: a ${proto.constructor?.name} instance is in the state`);
  for (const [k, x] of Object.entries(v)) assertPlain(x, `${at}.${k}`);
}

function deepFreeze<T>(v: T): T {
  if (v && typeof v === "object" && !Object.isFrozen(v)) {
    Object.freeze(v);
    for (const x of Object.values(v as object)) deepFreeze(x);
  }
  return v;
}

test("the plain-data check itself catches a planted TypedArray, Map and class instance", () => {
  assert.throws(() => assertPlain({ a: new Float32Array(2) }), /Float32Array/);
  assert.throws(() => assertPlain({ a: { b: new Map() } }), /Map/);
  assert.throws(() => assertPlain({ a: new ArrayBuffer(8) }), /ArrayBuffer/);
  assert.throws(() => assertPlain({ a: new Set() }), /Set/);
  assert.throws(() => assertPlain({ a: new (class Foo {})() }), /Foo/);
  assertPlain({ a: [1, "x", null, { b: true }] });
});

test("a planted impure reducer is caught by the frozen input", () => {
  const impure = (s: State): State => {
    (s.selection as { decls: string[] }).decls.push("x");
    return s;
  };
  assert.throws(() => impure(deepFreeze(structuredClone(initialState))), TypeError);
});

// ---- the loaded fixture -----------------------------------------------------

const model = await openModel(FIXTURE);
const blobs = new BlobStore();
const load: ModelLoad = loadModel(model, blobs);
const loaded: State = reduce(initialState, { type: "fileLoaded", artifact: "model", load });
const archRef = (): { kind: "fem"; blockIndex: number; row: number } => {
  const blockIndex = model.blocks.findIndex((b) => b.alias === "line2");
  const arch = model.physicalGroups.find((g) => g.name === "Arch")!;
  const row = Array.from(model.blocks[blockIndex]!.ids).indexOf(arch.elementIds[10]!);
  return { kind: "fem", blockIndex, row };
};
const archPath = cellPath(model.blocks[archRef().blockIndex]!.ids[archRef().row]!);
const pick = (decl: string): Pick => ({ decl, at: null, nodes: null });
/** The node tags of a cell, as the viewport reads them from the connectivity blob. */
function nodesOf(m: ModelFile, r: ElementRef): number[] | null {
  if (r.kind !== "fem") return null;
  const b = m.blocks[r.blockIndex]!;
  return Array.from(b.connectivity.subarray(r.row * b.npe, (r.row + 1) * b.npe));
}

test("the loaded state is plain data, and every array of the file is a blob the store holds", () => {
  assertPlain(loaded);
  const refs = blobRefsOf(loaded);
  assert.ok(refs.length >= 7, "mesh blobs");
  for (const r of refs) assert.ok(blobs.has(r), r.id);
  assert.equal(loaded.mesh!.linePositions.shape[0], loaded.mesh!.elements.length);
  assert.equal(loaded.mesh!.elements.length, 2 * 22 + 79, "one segment per beam element");
});

test("decision 15: an element holds a range into the connectivity blob, never a node copy", () => {
  const d = loaded.decls[archPath]!;
  assert.ok(!("nodes" in d.element!), "no per-element node array");
  assert.deepEqual(d.element!.inlineNodes, []);
  const block = loaded.blocks[d.element!.cell!.block]!;
  assert.equal(block.alias, "line2");
  assert.ok(blobs.has(block.connectivity));
  const conn = blobs.get(block.connectivity);
  const r = archRef();
  assert.deepEqual(Array.from(conn.subarray(r.row * block.npe, (r.row + 1) * block.npe)), nodesOf(model, r));
  // The shared empties are one object each, not one per element.
  const other = loaded.decls[loaded.mesh!.elements[0]!]!;
  assert.equal(d.links, other.links);
  assert.equal(d.problems, other.problems);
  assert.equal(d.fields, other.fields);
});

/** One sample of every event type; the Record type makes a missing type a compile error. */
const EVERY: Record<EventType, Event> = {
  fileOpened: { type: "fileOpened", artifact: "geometry", path: "x.geometry.h5" },
  fileLoaded: { type: "fileLoaded", artifact: "model", load },
  setLoaded: { type: "setLoaded", model: load, geometry: null },
  fileFailed: { type: "fileFailed", artifact: "results", path: "x.results.h5", error: "no reader" },
  fileClosed: { type: "fileClosed", artifact: "results" },
  fileChanged: { type: "fileChanged", path: model.path },
  openTool: { type: "openTool", tool: "step" },
  toolStatus: { type: "toolStatus", status: { window: "w1", title: "Tool window 1", status: "stopped", reason: "its renderer crashed" } },
  toolsPaused: { type: "toolsPaused", paused: true },
  setPlaying: { type: "setPlaying", on: true },
  memoryStatus: { type: "memoryStatus", status: { path: "/m.h5", phase: "before", cells: 1000, estimateMB: 910, availableMB: 1500, commitHeadroomMB: 4000, reasons: ["1.5 GB of RAM is available, under 2.0 GB"] } },
  zoneRefused: { type: "zoneRefused", artifact: "model", zone: "neutral", version: "1.9.0", accepted: "2.10 and any later 2.x", newer: false, reason: "major 2 only" },
  select: { type: "select", pick: pick(archPath) },
  selectAdd: { type: "selectAdd", pick: pick(loaded.mesh!.elements[0]!) },
  clearSelection: { type: "clearSelection" },
  hover: { type: "hover", at: archPath },
  setHidden: { type: "setHidden", decls: ["mesh/physical_group/Arch"], hidden: true },
  isolate: { type: "isolate", decls: ["mesh/physical_group/Arch"] },
  showAll: { type: "showAll" },
  setEdges: { type: "setEdges", on: false },
  setOpacity: { type: "setOpacity", value: 0.5 },
  setColourBy: { type: "setColourBy", by: "role" },
  setPhase: { type: "setPhase", at: { kind: "mesh" } },
  setResultStep: { type: "setResultStep", step: 3 },
  inspectorPin: { type: "inspectorPin", decl: archPath },
  inspectorUnpin: { type: "inspectorUnpin", decl: archPath },
  openWindow: { type: "openWindow", window: "stages" },
  closeWindow: { type: "closeWindow", window: "stages" },
  requestSource: { type: "requestSource", decl: archPath },
  sourceResult: { type: "sourceResult", decl: archPath, ok: false, reason: "missing: x.py" },
  frameSelection: { type: "frameSelection" },
  selectStage: { type: "selectStage", index: null },
  resultsLoaded: {
    type: "resultsLoaded",
    info: { path: "x.results.h5", version: "1.1.0", sourceType: "domain_capture", lineage: null, partial: null, stages: [], unavailableZones: [], openseesVersion: null, programDecl: null },
    sizeBytes: 0,
    readMs: 0,
    warnings: [],
  },
  resultStep: { type: "resultStep", status: { stage: 0, step: 0, status: "loading", error: null } },
  setContourField: { type: "setContourField", field: "displacement", component: "displacement_x" },
  setContourRange: { type: "setContourRange", range: "fixed", fixed: { min: 0, max: 1 } },
  setContourCmap: { type: "setContourCmap", cmap: "viridis" },
  setContourLevels: { type: "setContourLevels", levels: 10 },
  setContourUnits: { type: "setContourUnits", source: "kN_m_s", target: "tf_m_s" },
  contourStepRange: { type: "contourStepRange", key: "x", min: 0, max: 1 },
  contourScan: { type: "contourScan", scan: { key: "x", status: "running", done: 1, total: 2, min: null, max: null, error: null } },
  setDeform: { type: "setDeform", on: true },
  addClipPlane: { type: "addClipPlane", normal: [0, 0, 1] },
  removeClipPlane: { type: "removeClipPlane", id: "plane-1" },
  setClipActive: { type: "setClipActive", id: "plane-1", active: false },
  setClipFlipped: { type: "setClipFlipped", id: "plane-1", flipped: true },
  setClipOffset: { type: "setClipOffset", id: "plane-1", offset: 2 },
  setClipNormal: { type: "setClipNormal", id: "plane-1", normal: [1, 1, 0] },
  setApplyCuts: { type: "setApplyCuts", on: false },
  setClipPose: { type: "setClipPose", id: "plane-1", normal: [0, 1, 0], offset: 1 },
  setShowGizmos: { type: "setShowGizmos", on: false },
  setClipGizmo: { type: "setClipGizmo", id: "plane-1", visible: false },
  setCutFace: { type: "setCutFace", on: false },
  chooseBuildingView: { type: "chooseBuildingView", part: { kind: "story", index: 1 } },
  clearBuildingView: { type: "clearBuildingView" },
  setBuildingDepth: { type: "setBuildingDepth", depth: 0.5 },
  setBuildingOffset: { type: "setBuildingOffset", offset: 0 },
  setBuildingOtherSide: { type: "setBuildingOtherSide", on: true },
  setShowGrid: { type: "setShowGrid", on: true },
  setDeformScale: { type: "setDeformScale", scale: 10 },
  setReferenceGhost: { type: "setReferenceGhost", on: true },
  setMissingMarkers: { type: "setMissingMarkers", on: false },
  deformMeasured: { type: "deformMeasured", key: "x", drawn: 3, missing: 1 },
  setContourGauss: { type: "setContourGauss", mode: "node" },
  contourElementJoin: { type: "contourElementJoin", verdict: { key: "x", ok: true, rows: 1, extrapolation: { corners: null, matrix: null } } },
  jobStatus: { type: "jobStatus", job: "elementJoin", status: { key: "x", status: "failed", reason: "RangeError: evicted" } },
  setLineDiagram: { type: "setLineDiagram", on: true },
  setLineDiagramComponent: { type: "setLineDiagramComponent", component: "Mz" },
  setLineDiagramScale: { type: "setLineDiagramScale", scale: 2 },
  setLineDiagramPlane: { type: "setLineDiagramPlane", plane: "screen" },
  setLineDiagramCmap: { type: "setLineDiagramCmap", cmap: "sign" },
  setLineDiagramFill: { type: "setLineDiagramFill", fill: false },
  setLineDiagramFlipSign: { type: "setLineDiagramFlipSign", flipSign: false },
  setLineDiagramRange: { type: "setLineDiagramRange", range: "fixed", fixed: { min: -10, max: 10 } },
  lineDiagramStepRange: { type: "lineDiagramStepRange", key: "x", min: -5, max: 5 },
  lineDiagramScan: { type: "lineDiagramScan", scan: { key: "x", status: "done", done: 3, total: 3, min: -12, max: 12, error: null } },
  selectDecls: { type: "selectDecls", decls: [archPath], add: false },
  openSpotlight: { type: "openSpotlight", mode: "root" },
  closeSpotlight: { type: "closeSpotlight" },
  setSpotlightMode: { type: "setSpotlightMode", mode: "opacity" },
  setSpotlightQuery: { type: "setSpotlightQuery", query: "Arch" },
  addSpotlightClause: { type: "addSpotlightClause", clause: { join: "and", negate: false, field: "group", op: ":", value: "Arch" } },
  removeSpotlightClause: { type: "removeSpotlightClause", id: "sp-1" },
  clearSpotlightClauses: { type: "clearSpotlightClauses" },
  setSearchText: { type: "setSearchText", text: "type:forceBeamColumn" },
  addSearchClause: { type: "addSearchClause", clause: { join: "and", negate: false, field: "group", op: ":", value: "Arch" } },
  removeSearchClause: { type: "removeSearchClause", id: "q-1" },
  clearSearch: { type: "clearSearch" },
  setMaterialsFilter: { type: "setMaterialsFilter", text: "spring" },
  showMoreMaterials: { type: "showMoreMaterials", kind: "uniaxialMaterial" },
  setReactions: { type: "setReactions", on: true, component: "xyz" },
  setVectors: { type: "setVectors", on: true, component: "xyz" },
  setPrincipal: { type: "setPrincipal", on: true, show: [true, false, true], head: "arrow" },
  setCracks: { type: "setCracks", on: true, minOpening: 1e-4 },
  setSprings: { type: "setSprings", on: true, component: "x" },
  setHinges: { type: "setHinges", on: true, colorBy: "moment" },
  setSupports: { type: "setSupports", on: true },
  setLoads: { type: "setLoads", on: true, scale: 1.5 },
  toggleExtrudeFrames: { type: "toggleExtrudeFrames" },
  toggleShowOffsets: { type: "toggleShowOffsets" },
  setNodes: { type: "setNodes", on: true },
  setNodeSize: { type: "setNodeSize", size: 6 },
  setGaussPoints: { type: "setGaussPoints", on: true },
  setGaussSize: { type: "setGaussSize", size: 4 },
  gaussMeasured: { type: "gaussMeasured", stage: "s", count: 2, refused: [], notes: [] },
  setCamera: { type: "setCamera", to: "iso" },
  cameraMoved: { type: "cameraMoved", pose: { eye: [10, -10, 10], target: [0, 0, 0], up: [0, 0, 1] } },
  setTheme: { type: "setTheme", theme: "light" },
  offerReceived: { type: "offerReceived", offers: [{ name: "a", caption: null, ignored: null, payload: null }], at: 1 },
  offerAssessed: { type: "offerAssessed", id: 1, refused: null, opens: [] },
  applyOffer: { type: "applyOffer", id: 1 },
  backOffer: { type: "backOffer" },
  offerApplied: { type: "offerApplied", id: 1, memo: null },
  offerRefused: { type: "offerRefused", id: 1, reason: "no" },
  offerBackDone: { type: "offerBackDone", notice: null },
  materialTestRequested: { type: "materialTestRequested", decl: "nope", protocol: { kind: "monotonic", peak: 0.01, steps: 2 } },
  materialTestFinished: { type: "materialTestFinished", id: 1, build: null, curves: null, points: null, error: "no" },
  materialTestCleared: { type: "materialTestCleared" },
  materialTestFormSet: { type: "materialTestFormSet", form: null },
  materialTestRemoved: { type: "materialTestRemoved", id: 1 },
  materialTestSaveRequested: { type: "materialTestSaveRequested", id: 1 },
  saveBug: { type: "saveBug" },
  layerFailures: { type: "layerFailures", failures: [{ layer: "hinges", why: "planted" }] },
  bugStatus: { type: "bugStatus", status: { status: "failed", note: "no" } },
  materialTestSaved: { type: "materialTestSaved", id: 1, notice: "saved" },
  userOpened: { type: "userOpened", path: "x.user.h5" },
  userRead: { type: "userRead", path: "x.user.h5", read: { ok: false, error: "no such file: x.user.h5" } },
  userClosed: { type: "userClosed" },
  combinationRead: { type: "combinationRead", read: { key: "[]", status: "loading" } },
  userResultRead: { type: "userResultRead", read: { key: "[]", status: "loading" } },
  variantsRead: { type: "variantsRead", study: null },
  variantSwitch: { type: "variantSwitch", index: 0, label: "A" },
  variantSwitched: { type: "variantSwitched", reason: null },
  variantCompare: { type: "variantCompare", row: null },
  compareOpened: { type: "compareOpened", result: { index: 1, label: "B", reason: "refused" } },
  setDifference: { type: "setDifference", on: false },
  differenceRead: { type: "differenceRead", read: { key: "[]", status: "loading" } },
  compareModelRead: { type: "compareModelRead", answer: { ok: false, slot: { index: 1, label: "B" }, reason: "refused" } },
  compareUserRead: { type: "compareUserRead", answer: { slot: { index: 1, label: "B" }, path: null, read: { ok: false, error: "refused" } } },
  showCompareUser: { type: "showCompareUser", pick: null },
  compareUserResultRead: { type: "compareUserResultRead", read: { key: "[]", status: "loading" } },
  workspaceReading: { type: "workspaceReading" },
  workspaceRead: { type: "workspaceRead", read: { status: "absent", file: "x.workspace.h5", token: "absent" } },
  setWorkspaceKind: { type: "setWorkspaceKind", kind: "elements" },
  selectNodes: { type: "selectNodes", tags: [1], mode: "replace" },
  undoSelection: { type: "undoSelection" },
  selectSet: { type: "selectSet", row: 0, mode: "replace" },
  setSelectThrough: { type: "setSelectThrough", on: true },
  setSelectLasso: { type: "setSelectLasso", on: true },
  redoSelection: { type: "redoSelection" },
  workspaceSave: { type: "workspaceSave", edit: { op: "create", name: "roof" } },
  workspaceSaved: { type: "workspaceSaved", seq: 1, answer: { ok: false, reason: "held", detail: "held", file: "x.workspace.h5", held: true } },
  workspacePreview: { type: "workspacePreview", preview: { kind: "nodes", ids: [1], notes: [] } },
  dismissWorkspaceAside: { type: "dismissWorkspaceAside" },
  particlesOpened: { type: "particlesOpened", source: "set", path: "x.particles.h5" },
  particlesLoaded: { type: "particlesLoaded", source: "set", path: "x.particles.h5", stages: [], unread: [] },
  particlesFailed: { type: "particlesFailed", path: "x.particles.h5", error: "refused" },
  particlesClosed: { type: "particlesClosed" },
  particleSetNamed: { type: "particleSetNamed", path: "x.particles.h5" },
  setParticleStage: { type: "setParticleStage", stage: 0 },
  setParticleOutput: { type: "setParticleOutput", output: 0 },
  setParticleColour: { type: "setParticleColour", colour: null },
  setParticleGrid: { type: "setParticleGrid", on: true },
  setParticlesOn: { type: "setParticlesOn", on: false },
  particleFrame: { type: "particleFrame", frame: { stage: 0, output: 0, status: "loading", error: null, count: 0, noValue: 0, range: null } },
  setParticleByBody: { type: "setParticleByBody", on: true },
  setParticleBodyShown: { type: "setParticleBodyShown", body: 1, shown: false },
  pickParticles: { type: "pickParticles", ids: [1], mode: "replace" },
  setParticleHistory: { type: "setParticleHistory", history: null },
  setParticleHistoryRelative: { type: "setParticleHistoryRelative", on: true },
  particlePick: { type: "particlePick", pick: { stage: 0, output: 0, ids: [], status: "loading", error: null, rows: [] } },
  particleHistory: { type: "particleHistory", history: { stage: 0, field: "POSITION", ids: [], status: "loading", error: null, nComp: 2, values: [] } },
  aemOpened: { type: "aemOpened", path: "x.ladruno" },
  aemLoaded: { type: "aemLoaded", path: "x.ladruno", stages: [], unread: [] },
  aemFailed: { type: "aemFailed", path: "x.ladruno", error: "refused" },
  aemClosed: { type: "aemClosed" },
  setAemStage: { type: "setAemStage", stage: 0 },
  setAemOutput: { type: "setAemOutput", output: 0 },
  setAemColour: { type: "setAemColour", colour: null },
  setAemOn: { type: "setAemOn", on: false },
  aemFrame: {
    type: "aemFrame",
    frame: {
      stage: 0,
      output: 0,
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
  },
};

test("reducer purity: every event leaves a frozen state untouched and returns plain data", () => {
  const frozen = deepFreeze(structuredClone(loaded));
  for (const e of Object.values(EVERY)) {
    let next: State;
    try {
      next = reduce(frozen, e);
    } catch (err) {
      // setResultStep refuses without a results axis: that is a thrown Error, not a mutation.
      assert.ok(err instanceof Error && !(err instanceof TypeError), `${e.type}: ${err}`);
      continue;
    }
    assertPlain(next, e.type);
  }
  assert.equal(
    Object.keys(EVERY).length,
    181,
    "decision 17's 20 events plus setHinges, selectAdd, fileClosed, requestSource, sourceResult, setLoaded (V2f), frameSelection, setColourBy, selectStage (V4f), resultsLoaded and resultStep (V4b), the five contour events (V4c1), setContourUnits (baseUnits), the four deformed-shape events (V4d), setContourGauss and contourElementJoin (V4c2a), the seven section-plane events (V4e1), the three gizmo events (V4e2: setClipPose, setShowGizmos, setClipGizmo), setCutFace (V4e3), the ten line-diagram events, the 12 Spotlight/Search/selectDecls events, setLoads, setReactions (the Reactions card), setVectors (the Vectors card), setSprings (the Springs card), setSupports (the Display card's BC), toggleExtrudeFrames, toggleShowOffsets, setCamera, cameraMoved and setTheme (VA1), and the seven offer events (VA5), setNodes and setNodeSize (node markers), and setGaussPoints, setGaussSize and gaussMeasured (Gauss markers), and userOpened, userRead and userClosed (ADR 0130, the .user.h5), and combinationRead (VU7b-2, the User Combination shown), and userResultRead (VU16, the user result picked), and setPrincipal (the Principal card), and setCracks (the Cracks card), and the seven variant events (VU10: variantsRead, variantSwitch, variantSwitched, variantCompare, compareOpened, setDifference, differenceRead), and the four compare-door events (VU19: compareModelRead, compareUserRead, showCompareUser, compareUserResultRead), and the seven workspace events (VU9a: workspaceReading, workspaceRead, setWorkspaceKind, workspaceSave, workspaceSaved, workspacePreview, dismissWorkspaceAside), and the ten particle events (M2-S4: particlesOpened, particlesLoaded, particlesFailed, particlesClosed, setParticleStage, setParticleOutput, setParticleColour, setParticleGrid, setParticlesOn, particleFrame), and the seven particle pick events (ADR 0134 Amendment 5: setParticleByBody, setParticleBodyShown, pickParticles, setParticleHistory, setParticleHistoryRelative, particlePick, particleHistory), and the nine AEM events (ADR 0142 D5: aemOpened, aemLoaded, aemFailed, aemClosed, setAemStage, setAemOutput, setAemColour, setAemOn, aemFrame), and undoSelection and redoSelection (ADR 0138 D6, the selection's own undo), and selectSet (ADR 0138 D12), and setSelectThrough and setSelectLasso (ADR 0138 D7), and materialTestFormSet (ADR 0135 Amendment 1, the tester form), and materialTestRemoved, materialTestSaveRequested and materialTestSaved (A2: overlays and the CSV save), and memoryStatus (ADR 0137 D4, the memory warning), and openTool, toolStatus, toolsPaused and setPlaying (ADR 0137 H1, the tool windows), and setMaterialsFilter and showMoreMaterials (#3133, a Materials group of many rows), and setContourLevels (the contour's levels), and the six Building card events (ADR 0143 S3: chooseBuildingView, clearBuildingView, setBuildingDepth, setBuildingOffset, setBuildingOtherSide, setShowGrid), and jobStatus (ADR 0145 D5, an async job's key and status), and particleSetNamed (ADR 0145 S9h, the set's particle file), and saveBug and bugStatus (ADR 0145 Amendment 1), and layerFailures (#3471, the layers that could not be drawn), and setMissingMarkers (the missing-displacement markers)",
  );
});

// ---- V4f: stage selection -------------------------------------------------------

/** A /sequence zone with the given (order, name, source) stage rows. */
const seqOf = (rows: [number, string, string][]): State["sequence"] => ({
  status: "ready",
  version: "1.0.0",
  attrs: { staged: 1 },
  stages: { path: "/sequence/stages", columns: ["order", "name", "source"], rows },
  changes: { path: "/sequence/changes", columns: ["stage", "op", "what", "name", "count", "source"], rows: [] },
});
const TWO: [number, string, string][] = [[0, "gravity", "/opensees/stages/stage_000"], [1, "", "/opensees/stages/stage_001"]];
const withSeq = (rows: [number, string, string][]): ModelLoad => ({ ...load, sequence: seqOf(rows) });
const staged2 = reduce(initialState, { type: "fileLoaded", artifact: "model", load: withSeq(TWO) });

test("selectStage selects a /sequence/stages row by index (an unnamed stage too) and null clears it", () => {
  assert.equal(staged2.stage, null, "a first load selects no stage");
  const s1 = reduce(staged2, { type: "selectStage", index: 1 });
  assert.equal(s1.stage, 1, "the unnamed stage selects by its index");
  assertPlain(s1);
  assert.equal(reduce(s1, { type: "selectStage", index: 1 }), s1, "the same stage again is a no-op");
  assert.equal(reduce(s1, { type: "selectStage", index: null }).stage, null);
  assert.equal(reduce(staged2, { type: "selectStage", index: null }), staged2, "clearing nothing is a no-op");
});

test("selectStage fails closed on an index that is not a stage row, and on a model with no /sequence", () => {
  for (const index of [2, -1, 0.5, Number.NaN]) {
    assert.throws(() => reduce(staged2, { type: "selectStage", index }), (e: unknown) => e instanceof RangeError && /is not a \/sequence\/stages row \(the loaded model has 2\)/.test((e as Error).message), String(index));
  }
  assert.throws(() => reduce(loaded, { type: "selectStage", index: 0 }), /the loaded model has 0/);
});

test("reload seams: fileChanged keeps the stage; a re-read keeps it only while that row names the same stage", () => {
  const sel = reduce(staged2, { type: "selectStage", index: 1 });
  const changed = reduce(sel, { type: "fileChanged", path: load.info.path });
  assert.equal(changed.stage, 1, "fileChanged only marks the file stale; the sequence shown is unchanged");
  const reread = (s: State, rows: [number, string, string][]) => reduce(s, { type: "fileLoaded", artifact: "model", load: withSeq(rows) });
  assert.equal(reread(changed, TWO).stage, 1, "the same stage at that index: kept");
  assert.equal(reread(changed, [TWO[0]!]).stage, null, "the stage index no longer exists: cleared, never a dangling index");
  assert.equal(reread(changed, [TWO[0]!, [1, "push", "/opensees/stages/stage_001"]]).stage, null, "another stage at that index: cleared");
  const gone = reduce(changed, { type: "fileLoaded", artifact: "model", load: { ...load, sequence: { status: "absent" } } });
  assert.equal(gone.stage, null, "the re-read has no /sequence: cleared");
  // Another file, a failed read and a close all clear it.
  const other = reduce(sel, { type: "fileLoaded", artifact: "model", load: { ...withSeq(TWO), info: { ...load.info, path: "other.h5" } } });
  assert.equal(other.stage, null);
  assert.equal(reduce(sel, { type: "fileFailed", artifact: "model", path: load.info.path, error: "x" }).stage, null);
  assert.equal(reduce(sel, { type: "fileClosed", artifact: "model" }).stage, null);
});

test("frameSelection counts a view request; without a mesh it is a no-op", () => {
  assert.equal(reduce(initialState, EVERY.frameSelection), initialState);
  const s = reduce(loaded, EVERY.frameSelection);
  assert.equal(s.view.frameSeq, loaded.view.frameSeq + 1);
  assert.equal(reduce(s, EVERY.frameSelection).view.frameSeq, s.view.frameSeq + 1);
});

test("the frame effect hands the viewport the selection's bounds, or null for the whole model", async () => {
  const { store, effects } = harness(blobs);
  const framed: (Focus | null)[] = [];
  effects.setFrameTarget({ frameTo: (f) => framed.push(f) });
  store.dispatch({ type: "fileLoaded", artifact: "model", load });
  store.dispatch({ type: "frameSelection" });
  assert.deepEqual([...framed], [null], "nothing selected: the whole model");
  store.dispatch({ type: "select", pick: pick(archPath) });
  store.dispatch({ type: "frameSelection" });
  assert.equal(framed.length, 2);
  // The arch element is one segment: its bounds are the segment's box, with the model-relative floor.
  const r = archRef();
  const nodes = nodesOf(model, r)!;
  const xyz = (id: number) => {
    const i = Array.from(model.nodeIds).indexOf(id);
    return [model.nodeCoords[3 * i]!, model.nodeCoords[3 * i + 1]!, model.nodeCoords[3 * i + 2]!];
  };
  const a = xyz(nodes[0]!), b = xyz(nodes[1]!);
  const f = framed[1]!;
  for (let k = 0; k < 3; k++) assert.ok(Math.abs(f.center[k]! - (a[k]! + b[k]!) / 2) < 1e-5, `center[${k}]`);
  assert.ok(Math.abs(f.radius - Math.hypot(a[0]! - b[0]!, a[1]! - b[1]!, a[2]! - b[2]!) / 2) < 1e-5, "radius");
  assert.notDeepEqual(f.center, loaded.mesh!.center, "not the model's centre");
  store.dispatch({ type: "clearSelection" });
  store.dispatch({ type: "frameSelection" });
  assert.equal(framed[2], null);
  // No target attached: loud, never silent.
  effects.setFrameTarget(null);
  assert.throws(() => store.dispatch({ type: "frameSelection" }), /no frame target/);
});

test("an event the union does not know raises at run time", () => {
  assert.throws(() => reduce(loaded, { type: "nope" } as unknown as Event), /unknown event/);
});

test("select, selectAdd (add and toggle-remove), clearSelection, pins; an undeclared path is refused", () => {
  let s = reduce(loaded, EVERY.select);
  assert.deepEqual(s.selection.decls, [archPath]);
  s = reduce(s, EVERY.selectAdd);
  const secondPath = loaded.mesh!.elements[0]!;
  assert.deepEqual(s.selection.decls, [archPath, secondPath]);
  assert.equal(s.selection.picks.length, 2);
  // Toggling the first element removes it from both decls and picks, keeping the second.
  const toggled = reduce(s, { type: "selectAdd", pick: pick(archPath) });
  assert.deepEqual(toggled.selection.decls, [secondPath]);
  assert.deepEqual(toggled.selection.picks.map((p) => p.decl), [secondPath]);
  // Toggling the remaining element leaves an empty selection.
  const emptied = reduce(toggled, EVERY.selectAdd);
  assert.deepEqual(emptied.selection, { active: "element", decls: [], picks: [], nodes: [], through: false, lasso: false });
  assert.throws(() => reduce(s, { type: "select", pick: pick("mesh/element/999999") }), /not a declaration/);
  assert.throws(() => reduce(s, { type: "selectAdd", pick: pick("mesh/element/999999") }), /not a declaration/);
  s = reduce(s, EVERY.inspectorPin);
  assert.deepEqual(s.inspector.pinned, [archPath]);
  assert.equal(inspected(s).length, 2, "the pinned chain and the other selected one");
  s = reduce(s, EVERY.clearSelection);
  assert.deepEqual(s.selection.decls, []);
  assert.equal(inspected(s).length, 1, "the pin survives the clear");
  s = reduce(s, EVERY.inspectorUnpin);
  assert.deepEqual(s.inspector.pinned, []);
});

test("visibility: hide, isolate, showAll, edges, opacity clamped, NaN refused", () => {
  let s = reduce(loaded, EVERY.setHidden);
  assert.deepEqual(s.visibility.hidden, ["mesh/physical_group/Arch"]);
  s = reduce(s, { type: "setHidden", decls: ["mesh/physical_group/Arch"], hidden: false });
  assert.deepEqual(s.visibility.hidden, []);
  s = reduce(s, EVERY.isolate);
  assert.deepEqual(s.visibility.hidden.sort(), ["mesh/physical_group/Base", "mesh/physical_group/Frame", "mesh/physical_group/LeftColumn", "mesh/physical_group/RightColumn"]);
  s = reduce(s, EVERY.showAll);
  assert.deepEqual(s.visibility.hidden, []);
  assert.equal(reduce(s, EVERY.setEdges).visibility.edges, false);
  assert.equal(reduce(s, { type: "setOpacity", value: 7 }).visibility.opacity, 1);
  assert.throws(() => reduce(s, { type: "setOpacity", value: NaN }), RangeError);
  assert.equal(loaded.visibility.colourBy, "group");
  const byRole = reduce(loaded, EVERY.setColourBy);
  assert.equal(byRole.visibility.colourBy, "role");
  assert.equal(reduce(byRole, EVERY.setColourBy), byRole, "the same mode again is a no-op");
  assert.throws(() => reduce(loaded, { type: "setColourBy", by: "size" as never }), RangeError);

  // A new model with both 3-D solids and 1-D lines starts at ghost opacity (0.35) so embedded rebar is visible;
  // a model without that mix resets to opaque (1); a same-path re-read preserves the user's chosen opacity.
  const mixedLoad: ModelLoad = {
    ...load,
    info: { ...load.info, path: "reinforced.h5" },
    mesh: { ...load.mesh, counts: { ...load.mesh.counts, solidCells: 4, lineCells: 8 } },
  };
  const sMixed = reduce(loaded, { type: "fileLoaded", artifact: "model", load: mixedLoad });
  assert.equal(sMixed.visibility.opacity, 0.35, "new solid+line model defaults to ghost (0.35)");
  const sUserSolid = reduce(sMixed, { type: "setOpacity", value: 1 });
  const sReread = reduce(sUserSolid, { type: "setLoaded", model: mixedLoad, geometry: null });
  assert.equal(sReread.visibility.opacity, 1, "same-path re-read preserves the user's opacity");
  const sBackToLineOnly = reduce(sMixed, { type: "fileLoaded", artifact: "model", load });
  assert.equal(sBackToLineOnly.visibility.opacity, 1, "switching to a non-solid+line model resets opacity to 1");
});

test("phase: the mesh is on the axis after a load; a key off the axis is refused", () => {
  assert.deepEqual(loaded.phase, { axis: [{ kind: "mesh" }], at: { kind: "mesh" } });
  assert.throws(() => reduce(loaded, { type: "setPhase", at: { kind: "stage", index: 0 } }), /not on the phase axis/);
  assert.throws(() => reduce(loaded, EVERY.setResultStep), /no results/);
});

test("files: opened siblings, a stale model after fileChanged, a refused zone, a failure", () => {
  let s = reduce(loaded, EVERY.fileOpened);
  assert.equal(s.artifacts.geometry?.status, "opened");
  s = reduce(s, EVERY.fileChanged);
  assert.equal(s.artifacts.model?.stale, true);
  s = reduce(s, { type: "fileOpened", artifact: "model", path: model.path });
  assert.equal(s.artifacts.model?.stale, false, "re-opening the same path clears stale and keeps what was read");
  assert.equal(s.mesh, loaded.mesh);
  s = reduce(s, EVERY.zoneRefused);
  assert.deepEqual(refusalsOf(s), [
    "model file written by an older apeGmsh: its neutral zone is version 1.9.0, this app reads 2.10 and any later 2.x (major 2 only)",
  ]);
  const newer = reduce(s, { ...EVERY.zoneRefused, version: "3.0.0", newer: true } as Event);
  assert.match(refusalsOf(newer)[0]!, /^model file written by a newer apeGmsh: its neutral zone is version 3.0.0, this app reads 2.10 and any later 2.x/);
  assert.throws(() => reduce(initialState, EVERY.zoneRefused), /before fileOpened/);
  const failed = reduce(s, { type: "fileFailed", artifact: "model", path: model.path, error: "boom" });
  assert.equal(failed.mesh, null);
  assert.deepEqual(Object.keys(failed.decls), []);
  assert.equal(failed.artifacts.model?.status, "failed");
  assert.equal(failed.artifacts.geometry?.status, "opened", "the siblings survive the model's failure");
  assert.equal(reduce(loaded, EVERY.fileFailed).artifacts.results?.error, "no reader");
});

// VR5-u7 (#3275): a results file the results host refused is a refused line, its reason verbatim, until a read answers.
test("VR5-u7: a refused results file is one refused line with its reason, after the zone lines, until a read answers", () => {
  const R = "x.results.h5";
  const line = (reason: string) => `results file ${R} was not read: ${reason}`;
  const openedR = reduce(loaded, { type: "fileOpened", artifact: "results", path: R });
  assert.deepEqual(refusalsOf(openedR), [], "opened (loading): no line");
  const failed = reduce(openedR, { type: "fileFailed", artifact: "results", path: R, error: "no reader" });
  assert.deepEqual(refusalsOf(failed), [line("no reader")], "the reason, verbatim");
  // ArtifactInfo.error is `string | null`; a failure with no reason says so, never "null".
  const noReason: State = { ...failed, artifacts: { ...failed.artifacts, results: { ...failed.artifacts.results!, error: null } } };
  assert.deepEqual(refusalsOf(noReason), [line("no reason was given")]);
  // A fileChanged marks it stale: the line stays until the retry answers.
  const stale = reduce(failed, { type: "fileChanged", path: R });
  assert.equal(stale.artifacts.results?.stale, true);
  assert.deepEqual(refusalsOf(stale), [line("no reader")], "failed and stale: the line stays");
  const retrying = reduce(stale, { type: "fileOpened", artifact: "results", path: R });
  // The same-path fileOpened keeps status "failed" and clears the error (reduce.ts), so the line stays without its reason.
  assert.deepEqual(refusalsOf(retrying), [line("no reason was given")], "the retry has not answered: the line stays");
  const ready = reduce(retrying, EVERY.resultsLoaded);
  assert.equal(ready.artifacts.results?.status, "ready");
  assert.deepEqual(refusalsOf(ready), [], "re-read ready: the line goes");
  const refailed = reduce(retrying, { type: "fileFailed", artifact: "results", path: R, error: "still no reader" });
  assert.deepEqual(refusalsOf(refailed), [line("still no reader")], "the retry's own reason");
  // A model zone refusal with it: the zone line first, as today.
  assert.deepEqual(refusalsOf(reduce(failed, EVERY.zoneRefused)), [
    "model file written by an older apeGmsh: its neutral zone is version 1.9.0, this app reads 2.10 and any later 2.x (major 2 only)",
    line("no reader"),
  ]);
  // A failed model keeps its own surface (failureOf), word for word, and adds no line here.
  const modelFailed = reduce(loaded, { type: "fileFailed", artifact: "model", path: model.path, error: "boom" });
  assert.deepEqual(refusalsOf(modelFailed), []);
  assert.equal(failureOf(modelFailed), `${model.path}: boom`);
  const bothFailed = reduce(reduce(modelFailed, { type: "fileOpened", artifact: "results", path: R }), { type: "fileFailed", artifact: "results", path: R, error: "no reader" });
  assert.equal(failureOf(bothFailed), `${model.path}: boom`);
  assert.deepEqual(refusalsOf(bothFailed), [line("no reader")], "only the results artifact's line");
  // A failed geometry sibling is not this line's: the card scopes it to the results artifact.
  assert.deepEqual(refusalsOf(reduce(loaded, { type: "fileFailed", artifact: "geometry", path: "x.geometry.h5", error: "bad" })), []);
});

test("fileClosed drops a sibling, or the model with its derivations; a mid-read fileChanged survives fileLoaded", () => {
  let s = reduce(loaded, { type: "fileOpened", artifact: "results", path: "x.results.h5" });
  s = reduce(s, EVERY.fileClosed);
  assert.equal(s.artifacts.results, null);
  assert.equal(reduce(s, EVERY.fileClosed), s, "closing nothing is a no-op");
  const closed = reduce(s, { type: "fileClosed", artifact: "model" });
  assert.equal(closed.artifacts.model, null);
  assert.equal(closed.mesh, null);
  assert.deepEqual(closed.blocks, []);
  // fileOpened, then fileChanged while the read runs, then fileLoaded: still stale.
  let t = reduce(initialState, { type: "fileOpened", artifact: "model", path: model.path });
  t = reduce(t, EVERY.fileChanged);
  t = reduce(t, EVERY.fileLoaded);
  assert.equal(t.artifacts.model?.stale, true);
  assert.equal(reduce(initialState, EVERY.fileLoaded).artifacts.model?.stale, false);
});

test("a group or alias named like an Object.prototype member is just a name", () => {
  const m = structuredClone(model);
  m.physicalGroups.push({ name: "constructor", dim: 1, tag: 99, path: "/physical_groups/element_side/constructor", elementIds: new Float64Array([m.blocks[0]!.ids[0]!]) });
  m.labels.push({ name: "__proto__", dim: 1, tag: 98, path: "/labels/__proto__", elementIds: new Float64Array([]) });
  m.opensees!.names.push({ name: "toString", kind: "geomTransf", tag: 1 });
  const s = reduce(initialState, { type: "fileLoaded", artifact: "model", load: loadModel(m, new BlobStore()) });
  assert.deepEqual(s.names["constructor"], ["mesh/physical_group/constructor"]);
  assert.deepEqual(s.names["__proto__"], ["mesh/label/__proto__"]);
  assert.deepEqual(s.names["toString"], ["opensees/geomTransf/toString"]);
  assert.equal(s.names["hasOwnProperty"], undefined);
  assert.equal(s.decls["constructor"], undefined);
  assert.equal(Object.getPrototypeOf(s.names), null);
  assert.equal(Object.getPrototypeOf(s.decls), null);
});

// ---- effects sequencing ------------------------------------------------------

function deferred<T>() {
  let resolve!: (v: T) => void;
  const promise = new Promise<T>((r) => (resolve = r));
  return { promise, resolve };
}

/** A bridge whose reads resolve when the test says; `window` is stubbed for attach(). */
function harness(blobStore = new BlobStore()) {
  const reads: { path: string; d: ReturnType<typeof deferred<{ ok: true; model: ModelFile } | { ok: false; error: string }>> }[] = [];
  const bridge = {
    openModel: (path: string) => {
      const d = deferred<{ ok: true; model: ModelFile } | { ok: false; error: string }>();
      reads.push({ path, d });
      return d.promise;
    },
  } as unknown as Bridge;
  const store = new Store();
  const effects = new Effects(store, blobStore, bridge);
  const modelAt = (path: string): ModelFile => ({ ...model, path });
  return { reads, store, effects, modelAt };
}

const tick = () => new Promise((r) => setTimeout(r, 0));

test("effects: open(A) then open(B); A resolving last does not replace B (latest wins)", async () => {
  const { reads, store, effects, modelAt } = harness();
  const pa = effects.open("A.h5");
  const pb = effects.open("B.h5");
  assert.equal(reads.length, 2);
  reads[1]!.d.resolve({ ok: true, model: modelAt("B.h5") });
  assert.equal(await pb, true);
  assert.equal(store.get().artifacts.model?.path, "B.h5");
  const meshB = store.get().mesh;
  reads[0]!.d.resolve({ ok: true, model: modelAt("A.h5") });
  assert.equal(await pa, false, "a stale read reports that it did not land");
  assert.equal(store.get().artifacts.model?.path, "B.h5");
  assert.equal(store.get().mesh, meshB);
});

test("effects: a fileChanged that arrives during a read is read once more afterwards", async () => {
  const { reads, store, effects, modelAt } = harness();
  const p = effects.open("A.h5");
  store.dispatch({ type: "fileChanged", path: "A.h5" });
  assert.equal(reads.length, 1, "the change is queued, not read while a read runs");
  reads[0]!.d.resolve({ ok: true, model: modelAt("A.h5") });
  assert.equal(await p, true);
  await tick();
  assert.equal(reads.length, 2, "one re-read after the first lands");
  assert.equal(store.get().artifacts.model?.status, "ready");
  reads[1]!.d.resolve({ ok: true, model: modelAt("A.h5") });
  await tick();
  await tick();
  assert.equal(reads.length, 2, "and only one");
  assert.equal(store.get().artifacts.model?.stale, false);
});

test("effects: a fileChanged during a read that fails is retried, at most MAX_RETRIES times in a row", async () => {
  const { reads, store, effects, modelAt } = harness();
  const fail = { ok: false as const, error: "/nodes is missing" };
  const p = effects.open("A.h5");
  store.dispatch({ type: "fileChanged", path: "A.h5" });
  reads[0]!.d.resolve(fail);
  assert.equal(await p, false);
  await tick();
  assert.equal(reads.length, 2, "the failed read is retried once, since the file changed under it");
  // A broken file that keeps changing: the retries stop after MAX_RETRIES.
  for (let k = 2; k <= Effects.MAX_RETRIES + 1; k++) {
    store.dispatch({ type: "fileChanged", path: "A.h5" });
    reads[k - 1]!.d.resolve(fail);
    await tick();
    await tick();
  }
  assert.equal(reads.length, Effects.MAX_RETRIES + 1, "MAX_RETRIES re-reads after the first, then no more");
  assert.equal(store.get().artifacts.model?.status, "failed");
  // A change after the retries ran out starts a fresh count; a success resets it.
  store.dispatch({ type: "fileChanged", path: "A.h5" });
  await tick();
  assert.equal(reads.length, Effects.MAX_RETRIES + 2);
  reads[reads.length - 1]!.d.resolve({ ok: true, model: modelAt("A.h5") });
  await tick();
  await tick();
  assert.equal(store.get().artifacts.model?.status, "ready");
  assert.equal(store.get().artifacts.model?.stale, false);
  assert.equal(reads.length, Effects.MAX_RETRIES + 2, "a landed read ends the sequence");
});

test("effects: an open set with results: null closes the results artifact", async () => {
  const { reads, store, effects, modelAt } = harness();
  store.dispatch({ type: "fileOpened", artifact: "results", path: "old.results.h5" });
  effects.openSet({ model: "A.h5", geometry: "A.geometry.h5", results: null } satisfies OpenSet);
  assert.equal(store.get().artifacts.results, null);
  assert.equal(store.get().artifacts.geometry?.path, "A.geometry.h5");
  reads[0]!.d.resolve({ ok: true, model: modelAt("A.h5") });
  await tick();
  assert.equal(store.get().artifacts.model?.status, "ready");
  effects.openSet({ model: null, geometry: null, results: null });
  assert.equal(store.get().artifacts.model, null);
  assert.equal(store.get().mesh, null);
});

test("effects: a refused read records the zone and the failure; the failure is never silent", async () => {
  const { reads, store, effects } = harness();
  const p = effects.open("old.h5");
  reads[0]!.d.resolve({ ok: false, error: "neutral_schema_version 3.0.0: this app reads major 2 only" });
  assert.equal(await p, false);
  assert.match(refusalsOf(store.get())[0]!, /a newer apeGmsh.*3\.0\.0.*2\.10 and any later 2\.x/);
  assert.equal(store.get().artifacts.model?.status, "failed");
});

test("windows open once and close", () => {
  let s = reduce(loaded, EVERY.openWindow);
  assert.equal(reduce(s, EVERY.openWindow), s);
  assert.deepEqual(s.windows.open, ["stages"]);
  s = reduce(s, EVERY.closeWindow);
  assert.deepEqual(s.windows.open, []);
});

test("the Store notifies on a change only, and unsubscribe stops it", () => {
  const store = new Store();
  const seen: string[] = [];
  const off = store.subscribe((s, prev) => seen.push(`${prev.mesh === null}->${s.mesh === null}`));
  store.dispatch({ type: "clearSelection" }); // no change: no notification
  store.dispatch({ type: "fileLoaded", artifact: "model", load });
  assert.deepEqual(seen, ["true->false"]);
  off();
  store.dispatch({ type: "clearSelection" });
  store.dispatch({ type: "select", pick: pick(archPath) });
  assert.equal(seen.length, 1);
});

test("the reader's refusal message parses into a zone, a version, the accepted range (floor through the major) and older/newer", () => {
  assert.deepEqual(parseRefusal("neutral_schema_version 3.0.0: this app reads major 2 only"), {
    zone: "neutral", version: "3.0.0", accepted: "2.10 and any later 2.x", newer: true, reason: "this app reads major 2 only",
  });
  assert.deepEqual(parseRefusal("neutral_schema_version 1.4.0: this app reads major 2 only"), {
    zone: "neutral", version: "1.4.0", accepted: "2.10 and any later 2.x", newer: false, reason: "this app reads major 2 only",
  });
  const old = parseRefusal("neutral_schema_version 2.9.0: layouts before 2.10 are not supported");
  assert.equal(old?.accepted, "2.10 and any later 2.x", "the floor through the major, never the 2.32-2.33 warn window");
  assert.doesNotMatch(old!.accepted, /2\.3[23]/);
  assert.equal(old?.newer, false);
  // The opensees floor is 2.12, the first era whose files open (ADR 0113 D3, #1303).
  assert.equal(parseRefusal("opensees_schema_version 3.1.0: this app reads major 2 only")?.accepted, "2.12 and any later 2.x");
  assert.equal(parseRefusal("/nodes is missing"), null);
});

test("the accepted range comes from the reader's one floor table", async () => {
  const { ZONE_FLOOR, NEUTRAL_TARGET } = await import("../src/reader/read.ts");
  const r = parseRefusal("neutral_schema_version 1.0.0: this app reads major 2 only")!;
  assert.equal(r.accepted, `${NEUTRAL_TARGET.major}.${ZONE_FLOOR.neutral} and any later ${NEUTRAL_TARGET.major}.x`);
});

// ---- declaration paths and names -------------------------------------------

test("declaration paths: tag-free keys; names index the registered aliases, labels and groups", () => {
  const paths = Object.keys(loaded.decls);
  assert.ok(paths.includes(archPath));
  assert.ok(paths.includes("mesh/physical_group/Arch"));
  const objects = paths.filter((p) => p.startsWith("opensees/") && !p.startsWith("opensees/element/"));
  // The fixture registers no names: every object is `opensees/<family>/#k`.
  for (const p of objects) assert.match(p, /^opensees\/(uniaxialMaterial|nDMaterial|section|geomTransf|beamIntegration)\/#\d+$/);
  for (const p of objects) assert.doesNotMatch(p, /_\d+$/, "no {type}_{tag} group name as a key");
  // The fixture carries "Arch" both as a label and as a physical group: one name, two declarations.
  assert.deepEqual(loaded.names["Arch"], ["mesh/physical_group/Arch", "mesh/label/Arch"]);
  assert.equal(loaded.decls["mesh/label/Arch"]!.kind, "label");
  assert.deepEqual(loaded.decls["mesh/physical_group/Arch"]!.group?.count, 79);
  assert.equal(Object.keys(loaded.overrides).length, 0);
});

test("a registered name keys the object and lands in the names index", () => {
  const m = structuredClone(model);
  m.opensees!.names.push({ name: "deck", kind: "section", tag: 1 });
  const s = reduce(initialState, { type: "fileLoaded", artifact: "model", load: loadModel(m, new BlobStore()) });
  assert.ok("opensees/section/deck" in s.decls);
  assert.deepEqual(s.names["deck"], ["opensees/section/deck"]);
  assert.equal(s.decls["opensees/section/deck"]!.nameSource, "/opensees/names");
  assert.equal(chainOf(s, archPath)!.root.children[1]!.children[0]!.name, "deck");
});

// ---- golden: the selector's chain == the retired V1 resolver's ---------------
//
// Until VR2-a (#3182) a second engine, the V1 resolver in src/chain/resolve.ts,
// was held against chainOf here field for field. It was deleted as dead code;
// its answers stay as goldens. Each digest is sha256(stable(flat(chain))) of
// the V1 resolver's chain at c76c13f68, where chainOf agreed with it on every
// case below and on all 123 fixture elements.

/** The chain depth-first, each node with its depth. */
function walkChain(n: ChainNode, depth = 0, out: { node: ChainNode; depth: number }[] = []) {
  out.push({ node: n, depth });
  for (const c of n.children) walkChain(c, depth + 1, out);
  return out;
}

function flat(c: Chain) {
  const node = (n: ChainNode) => ({
    role: n.role, name: n.name, nameSource: n.nameSource, type: n.type, path: n.path,
    via: n.via, fields: n.fields,
  });
  return { nodes: walkChain(c.root).map(({ node: n, depth }) => ({ depth, ...node(n) })), problems: [...c.problems].sort() };
}

/** JSON with sorted keys and undefined members dropped: the digest's input. */
function stable(v: unknown): string {
  if (Array.isArray(v)) return `[${v.map(stable).join(",")}]`;
  if (v !== null && typeof v === "object") {
    const o = v as Record<string, unknown>;
    return `{${Object.keys(o).sort().filter((k) => o[k] !== undefined).map((k) => `${JSON.stringify(k)}:${stable(o[k])}`).join(",")}}`;
  }
  return JSON.stringify(v);
}
const digest = (v: unknown): string => createHash("sha256").update(stable(v)).digest("hex");

function pathOf(m: ModelFile, r: ElementRef): string {
  return r.kind === "fem" ? cellPath(m.blocks[r.blockIndex]!.ids[r.row]!) : opsRowPath(m.opensees!.elementMeta[r.metaIndex]!.type, r.row);
}

test("golden: on the fixture, every drawn element's chain from the state equals the V1 resolver's", () => {
  const mesh = buildMesh(model);
  const refs = [...mesh.lineRefs, ...mesh.triRefs];
  assert.equal(refs.length, 123);
  const got = refs.map((r) => flat(chainOf(loaded, pathOf(model, r), nodesOf(model, r))!));
  assert.equal(digest(got), "3f2025aae553a7af99e7925f48c152d62a6e23a3a2ec146b7fad27edd5ee356c");
});

test("without a pick (a pinned element) the nodes row names the source and the count", () => {
  const c = chainOf(loaded, archPath)!;
  const nodes = c.root.fields.find((f) => f.label === "nodes")!;
  assert.equal(nodes.value, "2 node tags (select the element to list them)");
  assert.match(nodes.source, /^\/elements\/line2\/connectivity\[\d+\]$/);
  const s = reduce(loaded, { type: "select", pick: { decl: archPath, at: null, nodes: nodesOf(model, archRef()) } });
  assert.equal(inspected(s)[0]!.chain.root.fields.find((f) => f.label === "nodes")!.value, nodesOf(model, archRef())!.join(", "));
});

// Synthetic models (the failclosed and decoders test helpers), including the
// fail-closed cases: each problem text is the one the V1 resolver gave.
function obj(family: OpsObject["family"], dir: string, type: string, tag: number, params: Param[] = [], tables: OpsObject["tables"] = {}): OpsObject {
  const groupName = `${type}_${tag}`;
  return { family, path: `${dir}/${groupName}`, groupName, type, tag, params, attrs: {}, tables };
}
function meta(type: string, args: Param[], femEid = 1): ElementMeta {
  return { type, path: `/opensees/element_meta/${type}`, ids: new Float64Array([7]), femEids: new Float64Array([femEid]), args: [args], inlineConnectivity: femEid < 0 ? [[1, 2]] : null };
}
function synthetic(objects: OpsObject[], elementMeta: ElementMeta[], opensees = true): ModelFile {
  return {
    path: "synthetic.h5", sizeBytes: 0, neutralVersion: "2.33.0", meta: {},
    nodeIds: new Float64Array([1, 2]), nodeCoords: new Float64Array([0, 0, 0, 1, 0, 0]),
    blocks: [{ alias: "line2", code: 1, dim: 1, npe: 2, ids: new Float64Array([1]), connectivity: new Float64Array([1, 2]) }],
    physicalGroups: [{ name: "G", dim: 1, tag: 1, path: "/physical_groups/element_side/G", elementIds: new Float64Array([1]) }],
    labels: [],
    opensees: opensees ? { version: "2.21.0", objects, elementMeta, names: [], definitions: emptyDefinitions() } : null,
    sequence: { status: "absent" },
    building: { status: "absent" },
    warnings: [], readMs: 0,
  };
}
const T = "/opensees/transforms", BI = "/opensees/beam_integration", S = "/opensees/sections", U = "/opensees/materials/uniaxial", ND = "/opensees/materials/nd";
const fiber = (matPath: string) => obj("section", S, "Fiber", 1, [], { patches: { path: `${S}/Fiber_1/patches`, columns: ["kind", "material_ref"], rows: [["rect", matPath]] } });
const complete = () => [obj("geomTransf", T, "Linear", 1), obj("beamIntegration", BI, "Lobatto", 1, [1, 5]), fiber(`${U}/Steel02_1`), obj("uniaxialMaterial", U, "Steel02", 1, [420e6, 2e11, 0.01])];

/** A chain's expected shape ([depth, role, type, via label] depth-first), sorted problems, and full-chain digest. */
interface Golden {
  shape: [number, string, string, string | null][];
  problems: string[];
  digest: string;
}
const fem: ElementRef = { kind: "fem", blockIndex: 0, row: 0 };
const EM = "/opensees/element_meta";
const beam: Golden["shape"] = [
  [0, "element", "forceBeamColumn", null],
  [1, "geomTransf", "Linear", "transfTag"],
  [1, "beamIntegration", "Lobatto", "integrationTag"],
  [2, "section", "Fiber", "secTag"],
  [3, "uniaxialMaterial", "Steel02", "material_ref"],
];
const noTransf = beam.filter((n) => n[1] !== "geomTransf");

const CASES: [string, ModelFile, ElementRef, Golden][] = [
  ["complete", synthetic(complete(), [meta("forceBeamColumn", [1, 1])]), fem,
    { shape: beam, problems: [], digest: "089f855fc4a5ec170d5a1264ab9bc8def480154f23c9bbe74d7491e54819dfa1" }],
  ["unknown element type", synthetic(complete(), [meta("FooBeam", [1, 1])]), fem,
    {
      shape: [[0, "element", "FooBeam", null]],
      problems: [`${EM}/FooBeam[0]: FooBeam args not decoded: element type FooBeam is not in the syntax table`],
      digest: "94b9be4429a5b4b88546811c09f8fc21f3e26f102eb403b1fdc4b385e068a2ab",
    }],
  ["tag matches none", synthetic(complete(), [meta("forceBeamColumn", [9, 1])]), fem,
    {
      shape: noTransf,
      problems: [`${EM}/forceBeamColumn[0]: transfTag 9 matches 0 objects in ${T}`],
      digest: "1663713c879e6d28069ad4b0a563c1597a378f8ad6f62535e3c7387f6431ff6b",
    }],
  ["tag matches two", synthetic([...complete(), obj("geomTransf", T, "PDelta", 1)], [meta("forceBeamColumn", [1, 1])]), fem,
    {
      shape: noTransf,
      problems: [`${EM}/forceBeamColumn[0]: transfTag 1 matches 2 objects in ${T}`],
      digest: "15de46ce4b5bf37227b7b60177e0931a7ad6d510793182ff51f6e190317ed025",
    }],
  ["unknown integration", synthetic([complete()[0]!, obj("beamIntegration", BI, "UserHinge", 1, [1, 2, 3]), complete()[2]!, complete()[3]!], [meta("forceBeamColumn", [1, 1])]), fem,
    {
      shape: [[0, "element", "forceBeamColumn", null], [1, "geomTransf", "Linear", "transfTag"], [1, "beamIntegration", "UserHinge", "integrationTag"]],
      problems: [`${BI}/UserHinge_1: beamIntegration UserHinge args not decoded: beamIntegration type UserHinge is not in the syntax table`],
      digest: "5a6bd1da7dc1196ea19fffb367d007a7e961d5ab60eff3d927bdf7fe9a718e34",
    }],
  ["dangling material_ref", synthetic([complete()[0]!, complete()[1]!, fiber(`${U}/Missing_9`), complete()[3]!], [meta("forceBeamColumn", [1, 1])]), fem,
    {
      shape: beam.slice(0, 4),
      problems: [`${S}/Fiber_1: material_ref ${U}/Missing_9 does not exist in the file`],
      digest: "cd9dc1274ed9ff959bd93d0b7664a357c2b068c0db392b4af3eb7bc1c51381cf",
    }],
  ["no element_meta row", synthetic(complete(), []), fem,
    { shape: [[0, "element", "(mesh only)", null]], problems: [], digest: "aac11da06b33dd4ed9282b0c1d0f3de16a16cfab7f971f8e0906af134c1a6f03" }],
  ["no /opensees zone", synthetic([], [], false), fem,
    {
      shape: [[0, "element", "(no OpenSees type)", null]],
      problems: ["the file has no /opensees zone: there is no definition chain"],
      digest: "8735481a03c2cec2a63d5c031c90d5e9b1df66232a3b81c98173db92bb75c379",
    }],
  ["old-style beam refused", synthetic(complete(), [meta("forceBeamColumn", [5, 1, 1])]), fem,
    {
      shape: [[0, "element", "forceBeamColumn", null]],
      problems: [`${EM}/forceBeamColumn[0]: forceBeamColumn args not decoded: 3 leading numeric args; only the 2-tag form 'transfTag integrationTag' is decoded (old-style syntax is not)`],
      digest: "742bf4f2c49a001663498964d3d8787cfae9d2d8f5c4f8c286f3904754ad99f7",
    }],
  ["missing slot", synthetic(complete(), [meta("forceBeamColumn", [1, NaN])]), fem,
    {
      shape: [[0, "element", "forceBeamColumn", null]],
      problems: [`${EM}/forceBeamColumn[0]: forceBeamColumn args not decoded: 1 leading numeric args; only the 2-tag form 'transfTag integrationTag' is decoded (old-style syntax is not)`],
      digest: "658629012219e6558278f320af11db4f2a46fa7b5d0724fada6302ea1e0903c2",
    }],
  ["section without materials", synthetic([obj("geomTransf", T, "Linear", 4), obj("section", S, "ElasticMembranePlateSection", 9, [1, 2, 3, 4])], [meta("ASDShellQ4", [9, "-corotational"])]), fem,
    {
      shape: [[0, "element", "ASDShellQ4", null], [1, "section", "ElasticMembranePlateSection", "secTag"]],
      problems: [],
      digest: "c459c162fa1a18d4756568c4a08eee5561454350a60df54d6fb1d451e697e45e",
    }],
  ["section links not decoded", synthetic([obj("section", S, "Aggregator", 9)], [meta("ASDShellQ4", [9])]), fem,
    {
      shape: [[0, "element", "ASDShellQ4", null], [1, "section", "Aggregator", "secTag"]],
      problems: [`${S}/Aggregator_9: section Aggregator args not decoded: Aggregator has no slots`],
      digest: "665b4977f2b8e81b5bd02abf9095c0c59e6d1c89ad2877e581616efe5d07ab38",
    }],
  ["solid matTag", synthetic([obj("nDMaterial", ND, "ElasticIsotropic", 3)], [meta("LadrunoBrick", [3, "-formulation", "bbar"])]), fem,
    {
      shape: [[0, "element", "LadrunoBrick", null], [1, "nDMaterial", "ElasticIsotropic", "matTag"]],
      problems: [],
      digest: "f48118088cc8082e048c7807d914578bf40af638aec18d9de9f17c57992b7743",
    }],
  ["OpenSees-only truss row", synthetic([obj("uniaxialMaterial", U, "Elastic", 1)], [meta("CorotTruss", [2.8e-4, 1], -1)]), { kind: "ops", metaIndex: 0, row: 0 },
    {
      shape: [[0, "element", "CorotTruss", null], [1, "uniaxialMaterial", "Elastic", "matTag"]],
      problems: [],
      digest: "9e582deb156f5d34ee041d48017c3c324b3653546c4b64600a44dc5befe6d2af",
    }],
];

for (const [name, m, ref, want] of CASES) {
  test(`golden (synthetic): ${name}`, () => {
    const s = reduce(initialState, { type: "fileLoaded", artifact: "model", load: loadModel(m, new BlobStore()) });
    const got = flat(chainOf(s, pathOf(m, ref), nodesOf(m, ref))!);
    assert.deepEqual(got.nodes.map((n) => [n.depth, n.role, n.type, n.via?.label ?? null]), want.shape);
    assert.deepEqual(got.problems, want.problems);
    assert.equal(digest(got), want.digest);
  });
}

test("a group has no chain; an unknown path has none; a cycle is reported, never looped", () => {
  assert.equal(chainOf(loaded, "mesh/physical_group/Arch"), null);
  assert.equal(chainOf(loaded, "nowhere/x/y"), null);
  // Plant a cycle: a section whose material_ref names the section itself.
  const m = synthetic([obj("geomTransf", T, "Linear", 1), obj("beamIntegration", BI, "Lobatto", 1, [1, 5]), fiber(`${S}/Fiber_1`)], [meta("forceBeamColumn", [1, 1])]);
  const s = reduce(initialState, { type: "fileLoaded", artifact: "model", load: loadModel(m, new BlobStore()) });
  const c = chainOf(s, cellPath(1))!;
  assert.ok(c.problems.some((p) => /closes a cycle/.test(p)), c.problems.join(" | "));
});

test("the legend carries a generated colour per group and the two synthetic rows", () => {
  const legend = loaded.mesh!.legend;
  assert.deepEqual(legend.map((e) => [e.name, e.elements, e.decl]), [
    ["Arch", 79, "mesh/physical_group/Arch"],
    ["LeftColumn", 22, "mesh/physical_group/LeftColumn"],
    ["RightColumn", 22, "mesh/physical_group/RightColumn"],
  ]);
  const hues = new Set(legend.map((e) => e.color.join(",")));
  assert.equal(hues.size, 3, "three distinct colours");
  const groups = blobs.i32(loaded.mesh!.lineGroup);
  assert.equal(groups.length, loaded.mesh!.elements.length);
  for (const g of groups) assert.ok(g >= 0 && g < legend.length);
});

test("loadModel reads model.meta.units and reduce auto-selects contour units when declared", () => {
  const mDeclared: ModelFile = { ...synthetic(complete(), [meta("forceBeamColumn", [1, 1])]), meta: { units: "kN_m_s" } };
  const sDeclared = reduce(initialState, { type: "fileLoaded", artifact: "model", load: loadModel(mDeclared, new BlobStore()) });
  assert.equal(sDeclared.units, "kN_m_s");
  assert.equal(sDeclared.contour.declaredUnits, "kN_m_s");
  assert.equal(sDeclared.contour.sourceUnits, "kN_m_s");
  assert.equal(sDeclared.contour.targetUnits, "kN_m_s");

  const mUndeclared: ModelFile = { ...synthetic(complete(), [meta("forceBeamColumn", [1, 1])]), meta: {} };
  const sUndeclared = reduce(initialState, { type: "fileLoaded", artifact: "model", load: loadModel(mUndeclared, new BlobStore()) });
  assert.equal(sUndeclared.units, null);
  assert.equal(sUndeclared.contour.declaredUnits, null);
  assert.equal(sUndeclared.contour.sourceUnits, null);
  assert.equal(sUndeclared.contour.targetUnits, "as_stored");
});

