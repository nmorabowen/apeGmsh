// The moves of the render contract (ADR 0145 D7): what a user, or the effects on a user's behalf, can do to the
// store, as data. `MOVES` has one entry per `Event["type"]`, and tsc refuses a table that misses one: a new event
// is either given a generator here or named as one that draws nothing, with the reason. `layers.test.ts` (C3) and,
// later, the scene oracles (O1-O3) replay these moves and compare the live scene with a fresh one.
//
// A generator reads the state it is about to move and returns concrete events, or null when it does not apply on
// this fixture (no groups, one step). It changes the state in most draws: it never proposes the value already
// there. `atomic` is the deterministic part (isolate, swap: one dispatch that rewrites the whole hidden list);
// `walk` is the seeded random part. Both are lazy, so each draw sees the state the previous move left.

import type { DeclPath, Event, State } from "../../src/state/types.ts";

/** A seeded generator in [0, 1) (mulberry32). */
export type Rng = () => number;

export function rngOf(seed: number): Rng {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const int = (r: Rng, n: number): number => Math.min(n - 1, Math.floor(r() * n));
const pick = <T>(r: Rng, a: readonly T[]): T => a[int(r, a.length)]!;
/** Up to `k` distinct members of `a`, in a seeded order. */
function sample<T>(r: Rng, a: readonly T[], k: number): T[] {
  const left = [...a];
  const out: T[] = [];
  while (out.length < k && left.length > 0) out.push(left.splice(int(r, left.length), 1)[0]!);
  return out;
}

/** What a move does to the store, and whether the caller waits for the reads it starts before it compares. */
export interface Move {
  what: string;
  events: Event[];
  /** false: more moves follow before anything settles (playback skipping steps whose reads have not landed) */
  wait: boolean;
}

export interface MoveCtx {
  /** the state the move starts from */
  state: State;
  rng: Rng;
}

/** Concrete events for a state, or null when the move does not apply to it. */
export type MoveGen = (c: MoveCtx) => Move | null;

const move = (what: string, ...events: Event[]): Move => ({ what, events, wait: true });
const ev = (e: Record<string, unknown>): Event => e as unknown as Event;

// ---------------------------------------------------------------------------
// The state a generator moves.

const groupsOf = (s: State): DeclPath[] => Object.values(s.decls).filter((d) => d.kind === "physical_group").map((d) => d.path);
const elementsOf = (s: State): readonly DeclPath[] => s.mesh?.elements ?? [];
const stagesOf = (s: State): number[] => s.results?.stages.map((g) => g.time.length) ?? [];

/** The results step shown, or null off the results phases. */
const shown = (s: State): { stage: number; step: number } | null => {
  const at = s.phase.at;
  return at?.kind === "results" ? { stage: at.stage, step: at.step } : null;
};
const at = (stage: number, step: number): Event => ({ type: "setPhase", at: { kind: "results", stage, step } });

/** The elements drawn while the hidden list is the complement of an isolate: null when it is not one. */
function isolatedElements(s: State): DeclPath[] | null {
  const all = elementsOf(s);
  const hidden = new Set(s.visibility.hidden);
  if (hidden.size === 0 || ![...hidden].every((h) => all.includes(h))) return null;
  const kept = all.filter((e) => !hidden.has(e));
  return kept.length > 0 ? kept : null;
}

// ---------------------------------------------------------------------------
// The compound moves. Each is one dispatch (or, for a skip, a burst of them) that the reducer applies whole.

export const ATOMIC = {
  /** Playback skips: three steps requested before the first read lands, so each is replaced before it settles. */
  playbackSkip(c: MoveCtx): Move | null {
    const at0 = shown(c.state);
    const n = stagesOf(c.state);
    if (!at0 || (n[at0.stage] ?? 0) < 4) return null;
    const steps = sample(c.rng, [...Array(n[at0.stage]!).keys()].filter((k) => k !== at0.step), 3);
    if (steps.length < 3) return null;
    return move(`skip ${steps.join(" → ")} (stage ${at0.stage})`, ...steps.map((k) => at(at0.stage, k)));
  },
  /** The hidden list becomes everything but one colour group, in one event. */
  isolateGroup(c: MoveCtx): Move | null {
    const groups = groupsOf(c.state);
    const kept = new Set(isolatedGroups(c.state));
    const options = groups.filter((g) => !(kept.size === 1 && kept.has(g)));
    if (options.length === 0 || groups.length < 2) return null;
    const g = pick(c.rng, options);
    return move(`isolate ${g}`, { type: "isolate", decls: [g] });
  },
  /** The hidden list becomes everything but `k` elements, in one event (k elements are kept, the rest hidden). */
  isolateElements(c: MoveCtx): Move | null {
    const all = elementsOf(c.state);
    if (all.length < 2) return null;
    const k = 1 + int(c.rng, Math.min(3, all.length - 1));
    const keep = sample(c.rng, all, k);
    return move(`isolate ${keep.length} element(s) ${keep.join(",")}`, { type: "isolate", decls: keep });
  },
  /**
   * Hidden set A becomes hidden set B of the same size, in one event: the isolate that exchanges one drawn element
   * for one hidden one. `hidden.length` is the same before and after; its members are not.
   */
  swapHidden(c: MoveCtx): Move | null {
    const all = elementsOf(c.state);
    if (all.length < 3) return null;
    const kept = isolatedElements(c.state);
    if (!kept || kept.length >= all.length) return ATOMIC.isolateElements(c);
    const out = pick(c.rng, kept);
    const inn = pick(c.rng, all.filter((e) => !kept.includes(e)));
    const next = kept.map((e) => (e === out ? inn : e));
    return move(`swap hidden: draw ${inn} instead of ${out}`, { type: "isolate", decls: next });
  },
} satisfies Record<string, MoveGen>;

/** The groups that are drawn while the hidden list is the complement of an isolate of groups (else none). */
function isolatedGroups(s: State): DeclPath[] {
  const groups = groupsOf(s);
  const hidden = new Set(s.visibility.hidden);
  if (hidden.size === 0 || ![...hidden].every((h) => groups.includes(h))) return [];
  return groups.filter((g) => !hidden.has(g));
}

/**
 * A fixed script of the atomic moves: every step in order (a playback), the group isolates, then isolates of single
 * elements one after another (each a same-size swap of the one before), exchanges of one member, and show all.
 */
export function* atomic(state: () => State): Generator<Move> {
  const rng = rngOf(0xa70);
  const ctx = (): MoveCtx => ({ state: state(), rng });
  const s0 = ctx().state;
  const n = stagesOf(s0);
  const first = shown(s0);
  for (let k = 0; k < (n[first?.stage ?? 0] ?? 0); k++) yield move(`step ${k}`, at(first?.stage ?? 0, k));
  const sk = ATOMIC.playbackSkip(ctx());
  if (sk) yield sk;
  const groups = groupsOf(s0);
  if (groups.length >= 2) for (const g of groups.slice(0, 3)) yield move(`isolate ${g}`, { type: "isolate", decls: [g] });
  const all = elementsOf(s0);
  if (all.length >= 3) {
    // Single elements one after another: hidden has the same size each time, and different members.
    for (const e of all.slice(0, 5)) yield move(`isolate ${e}`, { type: "isolate", decls: [e] });
    for (let i = 0; i < 4; i++) {
      const m = ATOMIC.swapHidden(ctx());
      if (m) yield m;
    }
    for (const e of all.slice(0, 3)) yield move(`hide ${e}`, { type: "setHidden", hidden: true, decls: [e] });
    yield move("show all", { type: "showAll" });
  }
}

// ---------------------------------------------------------------------------
// The parameters an overlay card sets, one event each.

type Choices = Record<string, readonly unknown[]>;

/** One card control changed to a value it does not hold: the card turned on again when it is off, now and then off. */
function tweak(type: string, card: object, choices: Choices): MoveGen {
  return (c) => {
    const cur = card as Record<string, unknown>;
    if (cur.on === false) return move(`${type} on`, ev({ type, on: true }));
    if (c.rng() < 0.08) return move(`${type} off`, ev({ type, on: false }));
    const keys = Object.keys(choices).filter((k) => choices[k]!.some((v) => JSON.stringify(v) !== JSON.stringify(cur[k])));
    if (keys.length === 0) return null;
    const key = pick(c.rng, keys);
    const value = pick(c.rng, choices[key]!.filter((v) => JSON.stringify(v) !== JSON.stringify(cur[key])));
    return move(`${type} ${key}=${JSON.stringify(value)}`, ev({ type, [key]: value }));
  };
}

const SCALES = [0.5, 1, 2, 3];
const COMPONENTS = ["resultant", "xyz", "x", "y", "z"];
const COLOR_BY = ["mono", "type", "magnitude"];

const moves = {
  setPhase: (c) => {
    const here = shown(c.state);
    const n = stagesOf(c.state);
    if (n.length === 0) return null;
    const r = c.rng();
    // Next step in the stage (playback), a jump, another stage, or a skip burst.
    if (here && r < 0.4 && here.step + 1 < (n[here.stage] ?? 0)) return move(`step ${here.step + 1}`, at(here.stage, here.step + 1));
    if (r < 0.55) {
      const sk = ATOMIC.playbackSkip(c);
      if (sk) return sk;
    }
    const stage = r < 0.7 && n.length > 1 ? int(c.rng, n.length) : (here?.stage ?? 0);
    const options = [...Array(n[stage] ?? 0).keys()].filter((k) => !(here && here.stage === stage && here.step === k));
    if (options.length === 0) return null;
    const k = pick(c.rng, options);
    return move(`step ${stage}/${k}`, at(stage, k));
  },
  setResultStep: (c) => {
    const here = shown(c.state);
    const n = here ? (stagesOf(c.state)[here.stage] ?? 0) : 0;
    const options = [...Array(n).keys()].filter((k) => k !== here?.step);
    return here && options.length > 0 ? move("setResultStep", { type: "setResultStep", step: pick(c.rng, options) }) : null;
  },
  setDeform: (c) => move(`deformed shape ${c.state.deform.on ? "off" : "on"}`, { type: "setDeform", on: !c.state.deform.on }),
  setDeformScale: (c) => {
    const cur = c.state.deform.scale;
    const next = cur * pick(c.rng, [0.5, 2, 3]);
    return move(`scale ${next}`, { type: "setDeformScale", scale: Math.min(100, Math.max(0.01, next)) === cur ? cur * 2 : Math.min(100, Math.max(0.01, next)) });
  },
  setHidden: (c) => {
    // A group, or elements (a hinge site, a spring, a crack disc is the element's).
    const hidden = new Set(c.state.visibility.hidden);
    const pool = c.rng() < 0.5 ? groupsOf(c.state) : [...elementsOf(c.state)];
    if (pool.length === 0) return null;
    const some = sample(c.rng, pool, 1 + int(c.rng, 2));
    const hide = some.some((d) => !hidden.has(d)) && c.rng() < 0.6;
    return move(`${hide ? "hide" : "show"} ${some.join(",")}`, { type: "setHidden", hidden: hide, decls: some });
  },
  isolate: (c) => {
    const r = c.rng();
    return (r < 0.3 ? ATOMIC.isolateGroup(c) : r < 0.55 ? ATOMIC.isolateElements(c) : ATOMIC.swapHidden(c)) ?? ATOMIC.isolateElements(c);
  },
  showAll: (c) => (c.state.visibility.hidden.length > 0 ? move("show all", { type: "showAll" }) : null),

  setSupports: (c) => tweak("setSupports", c.state.supports, { scale: SCALES })(c),
  setPrincipal: (c) =>
    tweak("setPrincipal", c.state.principal, {
      scale: SCALES,
      thin: [true, false],
      head: ["axis", "arrow"],
      show: [[true, true, true], [true, false, false], [false, false, true]],
    })(c),
  setCracks: (c) => tweak("setCracks", c.state.cracks, { minOpening: [0, 1e-6, 1e-3], scale: SCALES, face: ["both", "plus", "minus"], style: ["lines", "ticks"] })(c),
  setReactions: (c) =>
    tweak("setReactions", c.state.reactions, { scale: SCALES, component: COMPONENTS, allNodes: [true, false], forces: [true, false], moments: [true, false], thin: [true, false] })(c),
  setSprings: (c) => tweak("setSprings", c.state.springs, { scale: SCALES, colorBy: ["mono", "magnitude"], component: COMPONENTS, thin: [true, false] })(c),
  setHinges: (c) => tweak("setHinges", c.state.hinges, { colorBy: ["rotation", "moment", "capacity"], size: [8, 14, 22], end: ["i", "j"] })(c),
  setVectors: (c) => tweak("setVectors", c.state.vectors, { scale: SCALES, colorBy: COLOR_BY, component: COMPONENTS, thin: [true, false] })(c),
  setLoads: (c) =>
    tweak("setLoads", c.state.loads, {
      scale: SCALES,
      showNodalForces: [true, false],
      showNodalMoments: [true, false],
      showElementLoads: [true, false],
      showSp: [true, false],
      scaleBySeries: [true, false],
      colorBy: COLOR_BY,
    })(c),
} satisfies Partial<Record<Event["type"], MoveGen>>;

// ---------------------------------------------------------------------------
// The table. A `skip` names why no layer can see the event; the walk never draws it.

/** No state a mesh-overlay layer or the scene reads changes (a panel's own state, a window, a query). */
const UI = "UI only: ";
/** The answer to a read, a scan or a request the effects made: a user move cannot produce it alone, replays carry it. */
const ANSWER = "effects answer: ";
/** The file set itself changes; the fixtures are fixed here, and S1's re-read moves open them again. */
const FILES = "file lifecycle: ";
/** Drawn by the viewport itself, which no registered mesh-overlay layer reads; joins when that drawing is a layer (ADR 0145 S6, S8). */
const VIEWPORT = "viewport-drawn, no registered layer reads it (joins in S6/S8): ";
/** Drawn by a layer outside C3's eight overlays (line diagram, caps, AEM, particles); joins when it does (S4, S5, S1). */
const OTHER = "not a mesh-overlay layer (joins with its own slice): ";

export type MoveSkip = { skip: string };

export const MOVES: Record<Event["type"], MoveGen | MoveSkip> = {
  // model.ts
  fileOpened: { skip: FILES + "opens an artifact" },
  setLoaded: { skip: FILES + "re-reads the model and its geometry together" },
  fileLoaded: { skip: FILES + "an artifact finished loading" },
  fileFailed: { skip: FILES + "an artifact failed to load" },
  fileClosed: { skip: FILES + "closes an artifact" },
  fileChanged: { skip: FILES + "a file changed on disk; the effects re-read it" },
  memoryStatus: { skip: UI + "main's memory reading, shown in the banner" },
  zoneRefused: { skip: FILES + "a refused zone, shown in the banner" },
  select: { skip: VIEWPORT + "the selection highlight (selection.ts)" },
  selectAdd: { skip: VIEWPORT + "the selection highlight (selection.ts)" },
  selectDecls: { skip: VIEWPORT + "the selection highlight (selection.ts)" },
  clearSelection: { skip: VIEWPORT + "the selection highlight (selection.ts)" },
  setWorkspaceKind: { skip: UI + "the sets panel's Nodes / Elements toggle" },
  selectNodes: { skip: VIEWPORT + "the selection highlight (selection.ts)" },
  undoSelection: { skip: VIEWPORT + "the selection highlight (selection.ts)" },
  redoSelection: { skip: VIEWPORT + "the selection highlight (selection.ts)" },
  setSelectThrough: { skip: UI + "a selection mode, no scene state" },
  setSelectLasso: { skip: UI + "a selection mode, no scene state" },
  selectSet: { skip: VIEWPORT + "the selection highlight (selection.ts)" },
  hover: { skip: VIEWPORT + "the hover halo" },
  setHidden: moves.setHidden,
  isolate: moves.isolate,
  showAll: moves.showAll,
  setEdges: { skip: VIEWPORT + "edge lines" },
  setOpacity: { skip: VIEWPORT + "surface opacity" },
  setColourBy: { skip: VIEWPORT + "surface colour mode" },
  toggleExtrudeFrames: { skip: VIEWPORT + "frame extrusion" },
  toggleShowOffsets: { skip: VIEWPORT + "frame offsets" },
  setNodes: { skip: VIEWPORT + "node markers" },
  setNodeSize: { skip: VIEWPORT + "node marker size" },
  setGaussPoints: { skip: VIEWPORT + "Gauss point markers" },
  setGaussSize: { skip: VIEWPORT + "Gauss marker size" },
  gaussMeasured: { skip: ANSWER + "the viewport's count of the Gauss markers it placed" },
  setPhase: moves.setPhase,
  inspectorPin: { skip: UI + "the inspector's pins" },
  inspectorUnpin: { skip: UI + "the inspector's pins" },
  requestSource: { skip: UI + "go to source, answered by the effects" },
  sourceResult: { skip: ANSWER + "go to source" },
  frameSelection: { skip: UI + "moves the camera, which is outside the scene digest (ADR 0145 D4)" },
  setTheme: { skip: VIEWPORT + "the theme re-colours every layer; joins with SceneInputs.theme (S2)" },
  selectStage: { skip: UI + "a stage card selection (the phase is set by setPhase)" },

  // results.ts
  setResultStep: moves.setResultStep,
  resultsLoaded: { skip: FILES + "a results file was read" },
  resultStep: { skip: ANSWER + "the effects' status of the step read" },
  particlesOpened: { skip: OTHER + "particles" },
  particlesLoaded: { skip: OTHER + "particles" },
  particlesFailed: { skip: OTHER + "particles" },
  particlesClosed: { skip: OTHER + "particles" },
  setParticleStage: { skip: OTHER + "particles" },
  setParticleOutput: { skip: OTHER + "particles" },
  setParticleColour: { skip: OTHER + "particles" },
  setParticleGrid: { skip: OTHER + "particles" },
  setParticlesOn: { skip: OTHER + "particles" },
  particleFrame: { skip: OTHER + "particles" },
  setParticleByBody: { skip: OTHER + "particles" },
  setParticleBodyShown: { skip: OTHER + "particles" },
  pickParticles: { skip: OTHER + "particles" },
  setParticleHistory: { skip: OTHER + "particles" },
  setParticleHistoryRelative: { skip: OTHER + "particles" },
  particlePick: { skip: OTHER + "particles" },
  particleHistory: { skip: OTHER + "particles" },

  // user.ts
  userOpened: { skip: FILES + "the set's .user.h5" },
  userRead: { skip: ANSWER + "the .user.h5 read" },
  userClosed: { skip: FILES + "the set's .user.h5" },
  combinationRead: { skip: ANSWER + "a user combination's read" },
  userResultRead: { skip: ANSWER + "a user result's read" },

  // variants.ts
  variantsRead: { skip: ANSWER + "main's variants study" },
  variantSwitch: { skip: FILES + "opens another variant as the window set" },
  variantSwitched: { skip: ANSWER + "main's answer to a variant switch" },
  variantCompare: { skip: FILES + "opens another variant as the compare set" },
  compareOpened: { skip: ANSWER + "main's answer to a compare" },
  setDifference: { skip: VIEWPORT + "the contour shows the difference of two variants" },
  differenceRead: { skip: ANSWER + "the difference's read" },
  compareModelRead: { skip: ANSWER + "the compare model's read" },
  compareUserRead: { skip: ANSWER + "the compare user read" },
  showCompareUser: { skip: VIEWPORT + "the contour shows a compare user result" },
  compareUserResultRead: { skip: ANSWER + "a compare user result's read" },

  // workspace.ts
  workspaceReading: { skip: ANSWER + "the sets panel's read" },
  workspaceRead: { skip: ANSWER + "the sets panel's read" },
  workspaceSave: { skip: UI + "a sets panel edit, carried to main" },
  workspaceSaved: { skip: ANSWER + "main's answer to a sets panel edit" },
  workspacePreview: { skip: UI + "a sets panel preview" },
  dismissWorkspaceAside: { skip: UI + "a banner" },

  // contour.ts
  setContourField: { skip: VIEWPORT + "the contour colours the surfaces" },
  setContourGauss: { skip: VIEWPORT + "the contour colours the surfaces" },
  contourElementJoin: { skip: ANSWER + "the effects' join of the contour's element rows" },
  setContourRange: { skip: VIEWPORT + "the contour range" },
  setContourCmap: { skip: VIEWPORT + "the contour colormap" },
  setContourLevels: { skip: VIEWPORT + "the contour bands" },
  setContourUnits: { skip: VIEWPORT + "the contour's unit conversion" },
  contourStepRange: { skip: ANSWER + "the effects' range of the step shown" },
  contourScan: { skip: ANSWER + "the effects' history scan" },

  // deform.ts
  setDeform: moves.setDeform,
  setDeformScale: moves.setDeformScale,
  setReferenceGhost: { skip: VIEWPORT + "the undeformed reference ghost" },
  deformMeasured: { skip: ANSWER + "the effects' count of nodes with no displacement" },

  // clip.ts
  addClipPlane: { skip: VIEWPORT + "section planes (clip.ts, caps.ts)" },
  removeClipPlane: { skip: VIEWPORT + "section planes (clip.ts, caps.ts)" },
  setClipActive: { skip: VIEWPORT + "section planes (clip.ts, caps.ts)" },
  setClipFlipped: { skip: VIEWPORT + "section planes (clip.ts, caps.ts)" },
  setClipOffset: { skip: VIEWPORT + "section planes (clip.ts, caps.ts)" },
  setClipNormal: { skip: VIEWPORT + "section planes (clip.ts, caps.ts)" },
  setApplyCuts: { skip: VIEWPORT + "section planes (clip.ts, caps.ts)" },
  setClipPose: { skip: VIEWPORT + "section planes (clip.ts, caps.ts)" },
  setShowGizmos: { skip: VIEWPORT + "plane traces (gizmo.ts)" },
  setClipGizmo: { skip: VIEWPORT + "plane traces (gizmo.ts)" },
  setCutFace: { skip: OTHER + "cut-face caps (CapLayer, joins in S5)" },
  chooseBuildingView: { skip: VIEWPORT + "a building view is section planes (building.ts)" },
  clearBuildingView: { skip: VIEWPORT + "a building view is section planes (building.ts)" },
  setBuildingDepth: { skip: VIEWPORT + "a building view is section planes (building.ts)" },
  setBuildingOffset: { skip: VIEWPORT + "a building view is section planes (building.ts)" },
  setBuildingOtherSide: { skip: UI + "the elevation camera side" },
  setShowGrid: { skip: OTHER + "building marks, a camera-space overlay" },

  // lineDiagram.ts
  setLineDiagram: { skip: OTHER + "the line diagram (LineDiagramLayer, joins in S4)" },
  setLineDiagramComponent: { skip: OTHER + "the line diagram (LineDiagramLayer, joins in S4)" },
  setLineDiagramScale: { skip: OTHER + "the line diagram (LineDiagramLayer, joins in S4)" },
  setLineDiagramPlane: { skip: OTHER + "the line diagram (LineDiagramLayer, joins in S4)" },
  setLineDiagramCmap: { skip: OTHER + "the line diagram (LineDiagramLayer, joins in S4)" },
  setLineDiagramFill: { skip: OTHER + "the line diagram (LineDiagramLayer, joins in S4)" },
  setLineDiagramFlipSign: { skip: OTHER + "the line diagram (LineDiagramLayer, joins in S4)" },
  setLineDiagramRange: { skip: OTHER + "the line diagram (LineDiagramLayer, joins in S4)" },
  lineDiagramStepRange: { skip: ANSWER + "the effects' range of the line diagram's step" },
  lineDiagramScan: { skip: ANSWER + "the effects' line diagram history scan" },

  // overlays.ts
  setSupports: moves.setSupports,
  setPrincipal: moves.setPrincipal,
  setCracks: moves.setCracks,
  setReactions: moves.setReactions,
  setHinges: moves.setHinges,
  setSprings: moves.setSprings,
  setVectors: moves.setVectors,
  setLoads: moves.setLoads,

  // windows.ts
  openWindow: { skip: UI + "windows" },
  closeWindow: { skip: UI + "windows" },
  openSpotlight: { skip: UI + "Spotlight" },
  closeSpotlight: { skip: UI + "Spotlight" },
  setSpotlightMode: { skip: UI + "Spotlight" },
  setSpotlightQuery: { skip: UI + "Spotlight" },
  addSpotlightClause: { skip: UI + "Spotlight" },
  removeSpotlightClause: { skip: UI + "Spotlight" },
  clearSpotlightClauses: { skip: UI + "Spotlight" },
  setSearchText: { skip: UI + "the Search window" },
  addSearchClause: { skip: UI + "the Search window" },
  removeSearchClause: { skip: UI + "the Search window" },
  clearSearch: { skip: UI + "the Search window" },
  setMaterialsFilter: { skip: UI + "the Materials window" },
  showMoreMaterials: { skip: UI + "the Materials window" },

  // offers.ts
  offerReceived: { skip: UI + "the offers list (ADR 0128 D5)" },
  offerAssessed: { skip: UI + "the offers list (ADR 0128 D5)" },
  applyOffer: { skip: FILES + "applies an offer's view; the runner dispatches the moves it holds" },
  backOffer: { skip: FILES + "puts the view before an offer back" },
  offerApplied: { skip: ANSWER + "the offer runner" },
  offerRefused: { skip: ANSWER + "the offer runner" },
  offerBackDone: { skip: ANSWER + "the offer runner" },

  // camera.ts
  setCamera: { skip: UI + "moves the camera, which is outside the scene digest (ADR 0145 D4)" },
  cameraMoved: { skip: UI + "the camera pose, outside the scene digest (ADR 0145 D4)" },

  // materialTest.ts
  materialTestRequested: { skip: UI + "the material tester" },
  materialTestFinished: { skip: ANSWER + "the material tester" },
  materialTestFormSet: { skip: UI + "the material tester" },
  materialTestCleared: { skip: UI + "the material tester" },
  materialTestRemoved: { skip: UI + "the material tester" },
  materialTestSaveRequested: { skip: UI + "the material tester" },
  materialTestSaved: { skip: ANSWER + "the material tester" },

  // tools.ts
  openTool: { skip: UI + "tool windows (ADR 0141)" },
  toolStatus: { skip: UI + "tool windows (ADR 0141)" },
  toolsPaused: { skip: UI + "tool windows (ADR 0141)" },
  setPlaying: { skip: UI + "the step bar's play state, which the moves replace by setPhase" },

  // aem.ts
  aemOpened: { skip: OTHER + "AEM frames" },
  aemLoaded: { skip: OTHER + "AEM frames" },
  aemFailed: { skip: OTHER + "AEM frames" },
  aemClosed: { skip: OTHER + "AEM frames" },
  setAemStage: { skip: OTHER + "AEM frames" },
  setAemOutput: { skip: OTHER + "AEM frames" },
  setAemColour: { skip: OTHER + "AEM frames" },
  setAemOn: { skip: OTHER + "AEM frames" },
  aemFrame: { skip: OTHER + "AEM frames" },
};

/** The generators a walk draws from, by event type. */
export const GENERATORS: [Event["type"], MoveGen][] = (Object.entries(MOVES) as [Event["type"], MoveGen | MoveSkip][])
  .filter((e): e is [Event["type"], MoveGen] => typeof e[1] === "function");

/**
 * A seeded random walk of `n` moves over the generators that are not skipped. Lazy: `state` is read when each move
 * is drawn, so the caller applies a move before asking for the next. A generator that does not apply is redrawn.
 */
export function* walk(seed: number, n: number, state: () => State): Generator<Move> {
  const rng = rngOf(seed);
  for (let i = 0; i < n; i++) {
    for (let tries = 0; tries < 40; tries++) {
      const [, gen] = pick(rng, GENERATORS);
      const m = gen({ state: state(), rng });
      if (m) {
        yield m;
        break;
      }
    }
  }
}
