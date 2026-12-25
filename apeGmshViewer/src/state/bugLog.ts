// "Save this bug" (ADR 0145 Amendment 1): the log of what was done since the model was opened, and the
// `.apebug.json` it is saved in. `BugLog` hears every dispatch (store.ts `observe`) and keeps
// - the person's gestures, whole: a replay (test/replay/) dispatches them again;
// - the rest, what the effects and the viewport report and the actions the effects send on their own, as time, type
//   and a short key only: a timeline to read. Payloads are never kept (a model, a step), and a replay's own effects
//   and viewport send those again.
// The log starts again when another model is opened. At its cap it folds the older drags and playback to where they ended
// (`folded`), then lets the oldest go (`dropped`), so a replay of such a log says so.

import { initialState } from "./reduce/initial.ts";
import type { Origin } from "./store.ts";
import type { Event, EventType, State } from "./types.ts";

export const BUG_FORMAT = "apegmsh-viewer-bug";
export const BUG_VERSION = 1;

type Kind = "action" | "answer";
const action = "action", answer = "answer";
/**
 * What an event is: something asked for (`action`: replayed when the person asked) or something reported (`answer`:
 * the effects', the viewport's or main's, never replayed). Total, so a new event is given one here or tsc refuses it.
 */
export const EVENT_KIND: Readonly<Record<EventType, Kind>> = {
  // files and jobs
  fileOpened: answer, setLoaded: answer, fileLoaded: answer, fileFailed: answer, fileClosed: answer, fileChanged: answer,
  memoryStatus: answer, layerFailures: answer, zoneRefused: answer, jobStatus: answer, requestSource: action, sourceResult: answer,
  // the selection, what is drawn, the phase
  select: action, selectAdd: action, selectDecls: action, clearSelection: action, selectNodes: action, selectSet: action,
  undoSelection: action, redoSelection: action, setSelectThrough: action, setSelectLasso: action, setWorkspaceKind: action,
  hover: action, setHidden: action, isolate: action, showAll: action, setEdges: action, setOpacity: action, setColourBy: action,
  toggleExtrudeFrames: action, toggleShowOffsets: action, setNodes: action, setNodeSize: action, setGaussPoints: action,
  setGaussSize: action, gaussMeasured: answer, setPhase: action, selectStage: action, inspectorPin: action, inspectorUnpin: action,
  frameSelection: action, setTheme: action,
  // the camera: `cameraMoved` is all the store hears of a mouse orbit, pan or zoom, so it is the person's pose
  setCamera: action, cameraMoved: action,
  // results, contour, deformed shape, line diagram
  setResultStep: action, resultsLoaded: answer, resultStep: answer, setPlaying: action,
  setContourField: action, setContourGauss: action, contourElementJoin: answer, setContourRange: action, setContourCmap: action,
  setContourLevels: action, setContourUnits: action, contourStepRange: answer, contourScan: answer,
  setDeform: action, setDeformScale: action, setReferenceGhost: action, setMissingMarkers: action, deformMeasured: answer,
  setLineDiagram: action, setLineDiagramComponent: action, setLineDiagramScale: action, setLineDiagramPlane: action,
  setLineDiagramCmap: action, setLineDiagramFill: action, setLineDiagramFlipSign: action, setLineDiagramRange: action,
  lineDiagramStepRange: answer, lineDiagramScan: answer,
  // section planes and the building view
  addClipPlane: action, removeClipPlane: action, setClipActive: action, setClipFlipped: action, setClipOffset: action,
  setClipNormal: action, setApplyCuts: action, setClipPose: action, setShowGizmos: action, setClipGizmo: action, setCutFace: action,
  chooseBuildingView: action, clearBuildingView: action, setBuildingDepth: action, setBuildingOffset: action,
  setBuildingOtherSide: action, setShowGrid: action,
  // the overlay cards
  setSupports: action, setPrincipal: action, setCracks: action, setReactions: action, setHinges: action, setSprings: action,
  setVectors: action, setLoads: action,
  // particles and AEM
  particleSetNamed: answer, particlesOpened: answer, particlesLoaded: answer, particlesFailed: answer, particlesClosed: answer,
  particleFrame: answer, particlePick: answer, particleHistory: answer, setParticleStage: action, setParticleOutput: action,
  setParticleColour: action, setParticleGrid: action, setParticlesOn: action, setParticleByBody: action,
  setParticleBodyShown: action, pickParticles: action, setParticleHistory: action, setParticleHistoryRelative: action,
  aemOpened: answer, aemLoaded: answer, aemFailed: answer, aemClosed: answer, aemFrame: answer, setAemStage: action,
  setAemOutput: action, setAemColour: action, setAemOn: action,
  // the user file, the variants, the workspace
  userOpened: answer, userRead: answer, userClosed: answer, combinationRead: answer, userResultRead: answer,
  variantsRead: answer, variantSwitch: action, variantSwitched: answer, variantCompare: action, compareOpened: answer,
  setDifference: action, differenceRead: answer, compareModelRead: answer, compareUserRead: answer, showCompareUser: action,
  compareUserResultRead: answer, workspaceReading: answer, workspaceRead: answer, workspaceSave: action, workspaceSaved: answer,
  workspacePreview: answer, dismissWorkspaceAside: action,
  // windows, Spotlight, search
  openWindow: action, closeWindow: action, openSpotlight: action, closeSpotlight: action, setSpotlightMode: action,
  setSpotlightQuery: action, addSpotlightClause: action, removeSpotlightClause: action, clearSpotlightClauses: action,
  setSearchText: action, addSearchClause: action, removeSearchClause: action, clearSearch: action, setMaterialsFilter: action,
  showMoreMaterials: action,
  // offers, tools, the material tester, this report
  offerReceived: answer, offerAssessed: answer, applyOffer: action, backOffer: action, offerApplied: answer, offerRefused: answer,
  offerBackDone: answer, openTool: action, toolStatus: answer, toolsPaused: answer,
  materialTestRequested: action, materialTestFinished: answer, materialTestFormSet: action, materialTestCleared: action,
  materialTestRemoved: action, materialTestSaveRequested: action, materialTestSaved: answer, saveBug: action, bugStatus: answer,
};

/** A gesture, to be dispatched again. */
export interface BugAction {
  /** its place among all the dispatches of the log */
  n: number;
  /** ms since the log began */
  t: number;
  e: Event;
  /** it changed nothing (a no-op, or the reducer refused it) */
  noop?: true;
  /** the ones of its type (and plane) this one, the last of a run, stands for */
  of?: number;
}

/** Something reported, or done by the app on its own: to be read, never dispatched again. */
export interface BugAnswer {
  n: number;
  t: number;
  type: EventType;
  key: string;
}

/** The slices that outlive the model they were set on, so a session on a second model may not start at the defaults; and how the selection picks (`selectionKept`). */
const KEPT = ["theme", "visibility", "deform", "clip", "contour", "lineDiagram", "nodes", "gaussPoints", "supports", "principal", "cracks", "reactions", "vectors", "springs", "hinges", "loads", "windows"] as const satisfies readonly (keyof State)[];

interface BugLogData {
  /** the kept slices that were not at their defaults when the log began */
  start: Partial<Pick<State, (typeof KEPT)[number] | "selection">>;
  actions: BugAction[];
  answers: BugAnswer[];
  /** the oldest entries let go at the cap; a replay of a log with dropped actions is not the session */
  dropped: { actions: number; answers: number };
  /** the gestures folded at the cap into a later one of their run (`CONTINUOUS`): the setup stays, how the time passed is gone */
  folded: number;
  /** why the recorder missed an event, the first time it did; null when it never did */
  broken: string | null;
}

/** How much the log holds: gestures, answers, and the names (declarations, node tags) the gestures list between them. */
export const BUG_LOG_CAPS = { actions: 5000, answers: 5000, names: 1_000_000 };
/** A run of these is one gesture: only where the pointer or the camera ended matters. */
const RUNS: ReadonlySet<EventType> = new Set(["hover", "cameraMoved"]);
/** What a drag or playback sends many of, each setting its value whole: in a run of these the last of each kind (and plane) says where it ended. */
const CONTINUOUS: ReadonlySet<EventType> = new Set([...RUNS, "setResultStep", "setAemOutput", "setParticleOutput", "setDeformScale", "setLineDiagramScale", "setOpacity", "setNodeSize", "setGaussSize", "setClipOffset", "setClipPose", "setBuildingDepth", "setBuildingOffset"]);
/** The answers a replay waits by: they stay when the timeline is cut. */
const FILE_ANSWERS: ReadonlySet<EventType> = new Set(["fileOpened", "setLoaded", "fileLoaded", "fileFailed", "resultsLoaded", "particlesLoaded", "particlesFailed", "aemLoaded", "aemFailed"]);

/** `s.selection` as a session on another model meets it: what is picked goes with the model, how it is picked stays. */
const selectionKept = (s: State): State["selection"] => ({ ...initialState.selection, active: s.selection.active, through: s.selection.through, lasso: s.selection.lasso });

const namesIn = (e: Event): number => Object.values(e).reduce<number>((n, v) => n + (Array.isArray(v) ? v.length : 0), 0);

const KEY_CHARS = 160;
const KEY_FIELDS = ["artifact", "path", "job", "key", "status", "stage", "step", "output", "id", "index", "decl", "size", "scale", "on", "to", "count", "drawn", "missing", "done", "total", "min", "max", "ok", "error", "reason", "layer", "why"];
/** The folders of an absolute path, alone or as a part of a key (`<path>|<stage>|<step>`). */
const FOLDERS = /(?<=^|\|)(?:[A-Za-z]:|)[\\/][^|]*[\\/]/g;
/** An event told in a few words: the scalars of `KEY_FIELDS` it holds, and those one level down (a job's status). */
function keyOf(e: Event): string {
  const out: string[] = [];
  const take = (o: object) => {
    for (const k of KEY_FIELDS) {
      const v = (o as Record<string, unknown>)[k];
      if (typeof v === "string" || typeof v === "number" || typeof v === "boolean") out.push(`${k}=${String(v).replace(FOLDERS, "")}`);
    }
  };
  take(e);
  for (const v of Object.values(e)) if (v !== null && typeof v === "object" && !Array.isArray(v)) take(v);
  if (e.type === "layerFailures") for (const f of e.failures) take(f);
  return out.join(" ").slice(0, KEY_CHARS);
}

/** Whether `e` opens another model than the one shown (or, with no model, other results). */
function opensAnother(s: State, e: Event): boolean {
  if (e.type !== "fileOpened" || s.artifacts[e.artifact]?.path === e.path) return false;
  return e.artifact === "model" || (e.artifact === "results" && s.artifacts.model === null);
}

export class BugLog {
  private readonly now: () => number;
  private readonly caps: typeof BUG_LOG_CAPS;
  private data!: BugLogData;
  private began = 0;
  private count = 0;
  private names = 0;
  /** the last gesture and the state it met, until the next dispatch tells whether it changed anything */
  private last: { action: BugAction; met: State } | null = null;

  constructor(now: () => number, caps = BUG_LOG_CAPS) {
    this.now = now;
    this.caps = caps;
    this.begin(initialState);
  }

  private begin(s: State): void {
    const start: BugLogData["start"] = Object.fromEntries(KEPT.filter((k) => s[k] !== initialState[k]).map((k) => [k, s[k]]));
    const { active, through, lasso } = initialState.selection;
    if (s.selection.active !== active || s.selection.through !== through || s.selection.lasso !== lasso) start.selection = selectionKept(s);
    this.data = { start, actions: [], answers: [], dropped: { actions: 0, answers: 0 }, folded: 0, broken: null };
    this.began = this.now();
    this.count = this.names = 0;
    this.last = null;
  }

  /** store.ts `observe`. It never throws into a dispatch: a failure is kept, and the file tells it. */
  readonly observe = (e: Event, origin: Origin, s: State): void => {
    try {
      this.settle(s);
      if (opensAnother(s, e)) this.begin(s);
      const n = this.count++, t = Math.round(this.now() - this.began);
      if (EVENT_KIND[e.type] === action && origin === "user") this.add({ n, t, e }, s);
      else {
        this.data.answers.push({ n, t, type: e.type, key: keyOf(e) });
        if (this.data.answers.length > this.caps.answers) {
          this.data.answers.splice(Math.max(0, this.data.answers.findIndex((x) => !FILE_ANSWERS.has(x.type))), 1);
          this.data.dropped.answers++;
        }
      }
    } catch (err) {
      this.data.broken ??= `${String(e?.type)}: ${err instanceof Error ? err.message : String(err)}`;
    }
  };

  /** `s` is the state now: the last gesture changed nothing when it is the one that gesture met. */
  private settle(s: State): void {
    if (this.last?.met === s) this.last.action.noop = true;
    this.last = null;
  }

  private add(a: BugAction, s: State): void {
    const { actions, dropped } = this.data;
    const before = actions.at(-1);
    if (before && RUNS.has(a.e.type) && before.e.type === a.e.type) {
      actions.pop();
      a.of = (before.of ?? 1) + 1;
    }
    actions.push(a);
    this.last = { action: a, met: s };
    this.names += namesIn(a.e);
    if (actions.length > this.caps.actions) this.fold();
    while (actions.length > this.caps.actions || (this.names > this.caps.names && actions.length > 1)) {
      this.names -= namesIn(actions.shift()!.e);
      dropped.actions++;
    }
  }

  /** The older half of the log, its runs of `CONTINUOUS` gestures folded to the last of each kind (and plane). */
  private fold(): void {
    const { actions } = this.data;
    const kept: BugAction[] = [], run = new Map<string, BugAction>();
    for (const a of actions.splice(0, actions.length >> 1).reverse()) {
      if (!CONTINUOUS.has(a.e.type)) run.clear();
      const kind = `${a.e.type}|${"id" in a.e ? a.e.id : ""}`;
      const later = run.get(kind);
      if (later === undefined) {
        kept.push(a);
        if (CONTINUOUS.has(a.e.type)) run.set(kind, a);
      } else {
        later.of = (later.of ?? 1) + (a.of ?? 1);
        this.names -= namesIn(a.e);
        this.data.folded++;
      }
    }
    actions.unshift(...kept.reverse());
  }

  /** The log as it stands; `s` is the state now. */
  snapshot(s: State): BugLogData {
    this.settle(s);
    return this.data;
  }
}

/** What the state says, small enough to read and to compare a replay's end with. */
export function bugFactsOf(s: State) {
  const file = (a: State["artifacts"]["model"]) => a && { status: a.status, error: a.error };
  const cards = { nodes: s.nodes.on, gaussPoints: s.gaussPoints.on, lineDiagram: s.lineDiagram.on, supports: s.supports.on, principal: s.principal.on, cracks: s.cracks.on, reactions: s.reactions.on, vectors: s.vectors.on, springs: s.springs.on, hinges: s.hinges.on, loads: s.loads.on };
  return {
    files: { model: file(s.artifacts.model), geometry: file(s.artifacts.geometry), results: file(s.artifacts.results) },
    phase: s.phase.at,
    stage: s.stage,
    theme: s.theme,
    visibility: { ...s.visibility, hidden: s.visibility.hidden.length },
    deform: { on: s.deform.on, scale: s.deform.scale, ghost: s.deform.ghost },
    contour: { source: s.contour.source, field: s.contour.field, component: s.contour.component, range: s.contour.range, cmap: s.contour.cmap, levels: s.contour.levels },
    clip: { planes: s.clip.planes.map(({ normal, offset, flipped, active }) => ({ normal, offset, flipped, active })), applyCuts: s.clip.applyCuts, building: s.clip.view },
    cards,
    selection: { elements: s.selection.decls.length, nodes: s.selection.nodes.length },
    camera: s.camera.pose,
  };
}

/** An uncaught error or rejection of the page. */
export interface PageError {
  /** ms since the page opened */
  t: number;
  message: string;
  stack: string | null;
}

/** What the page sends main to save; main adds what only it knows (main/saveBug.ts). */
export interface BugPage {
  log: BugLogData;
  facts: ReturnType<typeof bugFactsOf>;
  errors: PageError[];
}

/** A file of the open set as main found it when the bug was saved; null size and mtime when it could not be read. */
export interface BugFileRef {
  path: string;
  size: number | null;
  mtimeMs: number | null;
}

/** The saved file. It names the user's files and groups: it stays where the user puts it, and is never sent anywhere. */
export interface BugFile extends BugPage {
  format: typeof BUG_FORMAT;
  version: typeof BUG_VERSION;
  savedAt: string;
  app: { version: string; commit: string | null };
  files: Partial<Record<"model" | "geometry" | "results" | "user" | "workspace" | "particles", BugFileRef>>;
  /** the window as PNG, base64; null with why when it could not be taken */
  picture: string | null;
  pictureError: string | null;
}

/** `<model stem>-<yyyymmdd-hhmmss>.apebug.json`, in the characters main accepts (main/saveBug.ts). */
export function bugNameOf(s: State, at: Date): string {
  const path = (s.artifacts.model ?? s.artifacts.results)?.path ?? "no-model";
  const stem = path.split(/[\\/]/).pop()!.replace(/\.[^.]*$/, "").replace(/[^A-Za-z0-9_-]+/g, "_").slice(0, 80);
  const two = (n: number) => String(n).padStart(2, "0");
  return `${stem}-${at.getFullYear()}${two(at.getMonth() + 1)}${two(at.getDate())}-${two(at.getHours())}${two(at.getMinutes())}${two(at.getSeconds())}.apebug.json`;
}
