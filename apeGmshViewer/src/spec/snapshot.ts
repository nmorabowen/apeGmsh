// The live side of the view spec (ADR 0128 D5, D6): an offer applied in the
// human's window, and the view read back as a spec. No DOM and no Electron;
// the window (renderer/app.ts) hands in the camera and the paint, and the
// tests run it in Node on the fixtures.
//
// INV-2: an offer applies the plan of the one compiler (./compile.ts), so a
// still and an applied view come from the same events. Before them it puts
// back what a still never changes because a new window never has it (the
// opacity, the edges, the loads a human turned on): `freshViewEvents`, without
// which the human would not see the view the agent's still showed.
//
// INV-3: `snapshotOf` reads the store's state back into a spec, and that spec
// compiles to the same plan. Right after an offer was applied it returns that
// offer's own words (its name, its "last", its "iso"); once the human has
// moved anything, it returns the view as it is, named "view".
//
// INV-5: nothing here runs on the arrival of an offer but the assessment,
// which only lists. The view moves on a click: `applyOffer` or `backOffer`,
// which only panels/offers.ts dispatches.
//
// What the spec cannot say (a line diagram on, a set opacity, a hidden group
// outside an isolate) is never silently dropped from a snapshot: `outside`
// names it, and goes into the manifest entry beside the closed key set (D1).

import type { ResolvedFiles } from "./files.ts";
import { defaultOpacity } from "../state/reduce.ts";
import type { BlobStore } from "../state/blobs.ts";
import { cmapLabel, isBuiltinCmap, MAGNITUDE, specCmapOf } from "../state/contour.ts";
import { hiddenByIsolate, hiddenElementsOf, elementsOfDecl } from "../state/search.ts";
import { compareUserPickOf, compareUserRequestOf, deformView } from "../state/selectors.ts";
import type { Store } from "../state/store.ts";
import type { BuildingView, CameraPose, DeclPath, Event, Offer, OfferIn, State, Vec3, ViewMemo } from "../state/types.ts";
import type { ThemeMode } from "../theme/tokens.ts";
import { compileShot, type CombinationFields, type Compiled, type ShotPlan } from "./compile.ts";
import { describeSet, SPEC_MAGNITUDE, type SetDescription } from "./describe.ts";
import { manifestEntry, manifestOf, type EntryInput, type Manifest, type ManifestEntry } from "./manifest.ts";
import { APP_LAYERS, SPEC_VERSION, validateSpec, type SpecShot, type ViewSpec } from "./spec.ts";
import { viewVerdict, type OnScreen } from "./verdict.ts";

/** The longest spec `--present` takes: more shots than the list holds would drop its own first shots unseen (D5). */
export const MAX_PRESENT_SHOTS = 8;

/** The spec's side of an offer: opaque to the store and the panels (Offer.payload). */
export interface OfferPayload {
  /** the set, as the present process resolved it by ADR 0112's pairing rules */
  files: { model: string; geometry: string | null; results: string | null };
  /** D8: the theme the spec names; null leaves the human's alone */
  theme: ThemeMode | null;
  shot: SpecShot;
  /** whether paths compare ignoring case (main's file system, main/pairing.ts FOLD_CASE) */
  fold: boolean;
}

type Presented = { ok: true; offers: OfferIn[] } | { ok: false; key: string; reason: string };

const IGNORED = "A still's chrome, layers and background are not applied to this window.";

/**
 * An offer's shot, compiled as D4 compiles it (INV-2). VU15 (#2776): the
 * offer path has no User Combination resolver yet (VU7b-2 gave one to the
 * render mode only), so an offer of a combination contour is refused for that
 * reason, which is the true one, and not as if the set had no user file. It
 * is the compiler's resolver, so a shot the compiler refuses first (an
 * element contour of a combination) keeps that reason.
 */
const NO_COMBINATION_OFFERS: CombinationFields = () => ({ ok: false, reason: "combination offers are not supported yet" });

function compileOffer(shot: SpecShot, d: SetDescription): Compiled {
  return compileShot(shot, d, NO_COMBINATION_OFFERS);
}

/** D9: whether a shot carries a still-only key this window will not apply. */
function stillOnly(shot: SpecShot): boolean {
  return shot.chrome !== "app" || shot.background !== "theme" || APP_LAYERS.some((k) => shot.layers[k] === false);
}

/**
 * The offers of one parsed spec document, or the whole spec refused (D2): the
 * present process runs this before it reaches the window, so the window only
 * ever hears valid specs. One offer per shot, since a name and a caption
 * belong to a shot. `resolve` is ./files.ts `resolveSpecFiles` bound to the
 * spec's folder; it comes in so this module stays free of `node:path`.
 */
export function offersOfDocument(raw: unknown, resolve: (spec: ViewSpec) => ResolvedFiles, fold: boolean): Presented {
  const v = validateSpec(raw);
  if (!v.ok) return v;
  if (v.spec.shots.length > MAX_PRESENT_SHOTS) {
    return { ok: false, key: "shots", reason: `holds ${v.spec.shots.length} shots; the window lists at most ${MAX_PRESENT_SHOTS} offers, so the first would be dropped unseen` };
  }
  const f = resolve(v.spec);
  if (!f.ok) return f;
  // D8: the validator fills in the batch default; an offer needs to know whether the spec named a theme at all.
  const named = (raw as { theme?: unknown }).theme !== undefined;
  const files = { model: f.set.model, geometry: f.set.geometry, results: f.set.results };
  return {
    ok: true,
    offers: v.spec.shots.map((shot) => {
      const payload: OfferPayload = { files, theme: named ? v.spec.theme : null, shot, fold };
      return { name: shot.name, caption: shot.caption, ignored: stillOnly(shot) ? IGNORED : null, payload };
    }),
  };
}

/** What a spec file comes to: its offers, or rows that say it is refused, and why. Never a throw (see `presentDocument`). */
export interface PresentedDocument {
  offers: OfferIn[];
  refused: { key: string; reason: string } | null;
}

/** The rows a refused spec leaves in the list: one per shot whose name can be read, else one saying no name could be. */
function refusedRows(raw: unknown, reason: string): OfferIn[] {
  const shots = (raw as { shots?: unknown } | null)?.shots;
  const named = (Array.isArray(shots) ? (shots as { name?: unknown; caption?: unknown }[]) : []).filter((x) => typeof x?.name === "string" && x.name !== "");
  const row = (name: string, caption: unknown): OfferIn => ({ name, caption: typeof caption === "string" ? caption : null, ignored: null, payload: null, refused: reason });
  return named.length ? named.slice(0, MAX_PRESENT_SHOTS).map((x) => row(x.name as string, x.caption)) : [row("unreadable spec", null)];
}

/**
 * A spec file, read and judged where nothing may raise: this runs in the
 * human's window, where an uncaught error is a modal, and the file can change
 * between the sender's check and this read. `resolve` throws on a file the app
 * does not open (main/pairing.ts `classify`); that is a refusal like any other.
 */
export function presentDocument(read: () => string, resolve: (spec: ViewSpec) => ResolvedFiles, fold: boolean): PresentedDocument {
  let raw: unknown = null;
  const refuse = (key: string, reason: string): PresentedDocument => ({ offers: refusedRows(raw, `${key}: ${reason}`), refused: { key, reason } });
  try {
    raw = JSON.parse(read());
  } catch (err) {
    return refuse("spec", `not a readable JSON document: ${err instanceof Error ? err.message : String(err)}`);
  }
  try {
    const p = offersOfDocument(raw, resolve, fold);
    return p.ok ? { offers: p.offers, refused: null } : refuse(p.key, p.reason);
  } catch (err) {
    return refuse("files", err instanceof Error ? err.message : String(err));
  }
}

/** The modes the ADR's spellings name (D4, D5, D6). */
const AGENT_FLAGS = ["present", "snapshot", "render", "describe"] as const;

/**
 * The ADR's command lines as the app's own: `--present spec.json`,
 * `--snapshot --out d`, `--render spec.json --out d`, `--describe f --out d`
 * become `--mode=...` arguments. Null: the arguments ask for no agent mode.
 * `refused`: they ask for one, and cannot be carried out. An agent's request
 * never falls into view mode (a stray `--spec` or `--out` with no mode is refused too).
 */
export function agentArgsOf(args: readonly string[]): { argv: string[] } | { refused: string } | null {
  const flagOf = (a: string) => AGENT_FLAGS.find((f) => a === `--${f}` || a.startsWith(`--${f}=`));
  const hits = args.filter((a) => flagOf(a));
  const mode = args.find((a) => a.startsWith("--mode="));
  const valueOf = (name: string): string | null | undefined => {
    const i = args.findIndex((a) => a === `--${name}` || a.startsWith(`--${name}=`));
    if (i < 0) return undefined;
    if (args[i]!.startsWith(`--${name}=`)) return args[i]!.slice(name.length + 3) || null;
    const next = args[i + 1];
    return next !== undefined && !next.startsWith("--") ? next : null;
  };
  if (hits.length === 0) {
    if ((mode === undefined || mode === "--mode=view") && args.some((a) => a === "--spec" || a.startsWith("--spec=") || a === "--out" || a.startsWith("--out="))) {
      return { refused: `${args.find((a) => a.startsWith("--spec") || a.startsWith("--out"))} names no agent mode; the modes are ${AGENT_FLAGS.map((f) => `--${f}`).join(", ")}` };
    }
    return null;
  }
  if (hits.length > 1) return { refused: `only one of ${hits.join(", ")} can be asked for` };
  if (mode !== undefined) return { refused: `${hits[0]} and ${mode} name two modes` };
  const flag = flagOf(hits[0]!)!;
  const value = valueOf(flag);
  const out = valueOf("out");
  const argv = [`--mode=${flag}`];
  if (flag === "snapshot") {
    if (value) return { refused: "--snapshot takes no value; it names its folder with --out" };
  } else {
    if (!value) return { refused: `--${flag} needs ${flag === "describe" ? "a file" : "a spec file"}` };
    argv.push(flag === "describe" ? `--file=${value}` : `--spec=${value}`);
  }
  if (flag === "present") {
    if (out !== undefined) return { refused: "--present writes nothing, so it takes no --out" };
    return { argv };
  }
  if (!out) return { refused: `--${flag} needs --out <folder>` };
  argv.push(`--out=${out}`);
  return { argv };
}

/** The offer's spec side; anything else in the list is a bug, and says so. */
function payloadOf(o: Offer): OfferPayload {
  const p = o.payload as OfferPayload | null;
  if (!p || typeof p !== "object" || !p.files || !p.shot) throw new Error(`offer ${o.id} (${o.name}) carries no spec`);
  return p;
}

const same = (a: string | null, b: string | null, fold: boolean): boolean => {
  if (a === null || b === null) return a === b;
  return fold ? a.toLowerCase() === b.toLowerCase() : a === b;
};

/** D5: the files of an offer outside the open set; a click opens them first. */
function opensOf(s: State, p: OfferPayload): string[] {
  const out: string[] = [];
  if (!same(s.artifacts.model?.path ?? null, p.files.model, p.fold)) out.push(p.files.model);
  if (p.files.results !== null && !same(s.artifacts.results?.path ?? null, p.files.results, p.fold)) out.push(p.files.results);
  return out;
}

const describe = (s: State): SetDescription => describeSet(s, []);

// ---- the view a human's panels can change and a new window does not have ------

/** What a window that just opened this set shows, for everything the plan's base events do not set. */
function freshViewEvents(s: State): Event[] {
  const declared = s.contour.declaredUnits;
  return [
    { type: "setEdges", on: true },
    ...(s.mesh ? [{ type: "setOpacity", value: defaultOpacity(s.mesh) } as const] : []),
    { type: "toggleExtrudeFrames", on: false },
    { type: "toggleShowOffsets", on: Boolean(s.mesh?.frameExtrusion?.hasJointOffsets) },
    { type: "setLoads", on: false },
    { type: "setApplyCuts", on: true },
    { type: "setCutFace", on: true },
    // ADR 0143 S3: a new window shows the full model; apegmsh-view/1 has no building view.
    { type: "clearBuildingView" },
    { type: "setContourUnits", source: declared, target: declared ?? "as_stored" },
  ];
}

/** Everything an offer changes, for Back. */
export function viewMemoOf(s: State, pose: CameraPose | null, model: string): ViewMemo {
  const c = s.contour;
  return {
    files: { model, results: s.artifacts.results?.path ?? null },
    at: s.phase.at,
    picks: s.selection.picks,
    visibility: s.visibility,
    contour: { source: c.source, field: c.field, component: c.component, gauss: c.gauss, range: c.range, fixed: c.fixed, cmap: c.cmap, levels: c.levels, sourceUnits: c.sourceUnits, targetUnits: c.targetUnits },
    deform: { on: s.deform.on, scale: s.deform.scale, ghost: s.deform.ghost, markers: s.deform.markers },
    clip: { planes: s.clip.planes, applyCuts: s.clip.applyCuts, showGizmos: s.clip.showGizmos, cutFace: s.clip.cutFace, view: s.clip.view, showGrid: s.clip.showGrid },
    lineDiagram: s.lineDiagram.on,
    loads: s.loads.on,
    camera: pose,
    theme: s.theme,
    compareUser: compareUserMemoOf(s),
  };
}

/** VF (#2943): the compare user result drawn with the compare set it was drawn from, or null. */
function compareUserMemoOf(s: State): ViewMemo["compareUser"] {
  const { shown, compare } = s.variants;
  if (shown === null) return null;
  // The variants reducer draws one only on an open compare set and ends it with that set: one without is a broken state.
  if (compare?.status !== "open") throw new Error(`viewMemoOf: the compare user result ${shown.name} ${shown.component} is drawn with no open compare set`);
  return { set: { index: compare.index, label: compare.label }, pick: shown };
}

/** The shot's section planes through the store; each plane's id is the one the reducer gave it (INV-2: the render mode and an offer share this). */
export function applyClip(store: Store, plan: ShotPlan): void {
  for (const p of store.get().clip.planes) store.dispatch({ type: "removeClipPlane", id: p.id });
  for (const c of plan.clip) {
    const n = store.get().clip.planes.length;
    store.dispatch({ type: "addClipPlane", normal: c.normal });
    const planes = store.get().clip.planes;
    // A plane the reducer refused adds nothing: its notice stays set, and the verdict refuses the offer with it.
    if (planes.length !== n + 1) return;
    const id = planes.at(-1)!.id;
    // D1: the plane is normal . x = offset with the normal as given; the state keeps it as a unit normal.
    store.dispatch({ type: "setClipOffset", id, offset: c.offset / Math.hypot(...c.normal) });
    if (c.flip) store.dispatch({ type: "setClipFlipped", id, flipped: true });
    // ADR 0143 S1b: a new plane enters edit, and edit shows its handles whatever "Show traces" says. A shot is
    // not a human editing a plane: no handle in an agent's still or an offered view.
    store.dispatch({ type: "setClipGizmo", id, visible: false });
  }
}

/**
 * ADR 0143 S3: put a building view back through the Building card's events: the full model, then its story and
 * its plan or grid line (composed as clicks compose them), then its nudge. The memo was this window's, so every part
 * is one its registration has; a refusal leaves the notice set, as any refused event does.
 */
function restoreBuildingView(store: Store, view: BuildingView | null): void {
  const d = (e: Event) => store.dispatch(e);
  d({ type: "clearBuildingView" });
  if (view === null) return;
  if (view.story !== null) d({ type: "chooseBuildingView", part: { kind: "story", index: view.story } });
  if (view.plan !== null) d({ type: "chooseBuildingView", part: { kind: "plan", level: view.plan } });
  if (view.grid !== null) d({ type: "chooseBuildingView", part: { kind: "grid", name: view.grid } });
  if (view.depth !== null) d({ type: "setBuildingDepth", depth: view.depth });
  if (view.depth !== null) d({ type: "setBuildingOffset", offset: view.offset });
  if (view.grid !== null) d({ type: "setBuildingOtherSide", on: view.otherSide });
}

/** Put the view of `memo` back, through the same events a human's panels send. The set must be the memo's. */
export function restoreView(store: Store, memo: ViewMemo): void {
  const d = (e: Event) => store.dispatch(e);
  const { contour: c, visibility: v, clip } = memo;
  d({ type: "clearSelection" });
  if (memo.at) {
    if (memo.at.kind === "results") {
      d({ type: "setPhase", at: { ...memo.at, step: 0 } });
      if (memo.at.step > 0) d({ type: "setResultStep", step: memo.at.step });
    } else d({ type: "setPhase", at: memo.at });
  }
  d({ type: "showAll" });
  if (v.hidden.length) d({ type: "setHidden", decls: v.hidden, hidden: true });
  d({ type: "setEdges", on: v.edges });
  d({ type: "setOpacity", value: v.opacity });
  d({ type: "toggleExtrudeFrames", on: v.extrudeFrames });
  d({ type: "toggleShowOffsets", on: v.showOffsets });
  // The pick only where the phase shown has it: a pick is checked against the stage shown.
  if (c.field !== null && c.component !== null) d({ type: "setContourField", field: c.field, component: c.component, source: c.source });
  d({ type: "setContourGauss", mode: c.gauss });
  d(c.range === "fixed" && c.fixed ? { type: "setContourRange", range: "fixed", fixed: c.fixed } : { type: "setContourRange", range: c.range === "fixed" ? "history" : c.range });
  d({ type: "setContourCmap", cmap: c.cmap });
  d({ type: "setContourLevels", levels: c.levels });
  d({ type: "setContourUnits", source: c.sourceUnits, target: c.targetUnits });
  d({ type: "setColourBy", by: v.colourBy });
  d({ type: "setDeform", on: memo.deform.on });
  d({ type: "setDeformScale", scale: memo.deform.scale });
  d({ type: "setReferenceGhost", on: memo.deform.ghost });
  d({ type: "setMissingMarkers", on: memo.deform.markers });
  // ADR 0143 S3: the building view goes first, so the memo's planes never meet the budget with the view shown now.
  d({ type: "clearBuildingView" });
  for (const p of store.get().clip.planes) d({ type: "removeClipPlane", id: p.id });
  const edited: string[] = [];
  for (const p of clip.planes) {
    d({ type: "addClipPlane", normal: p.normal });
    const id = store.get().clip.planes.at(-1)!.id;
    d({ type: "setClipOffset", id, offset: p.offset });
    if (p.flipped) d({ type: "setClipFlipped", id, flipped: true });
    // Each add puts its plane in edit (ADR 0143 S1b, exclusive): out of it here, and the memo's plane back in after the loop.
    d({ type: "setClipGizmo", id, visible: false });
    if (p.gizmo) edited.push(id);
    if (!p.active) d({ type: "setClipActive", id, active: false });
  }
  for (const id of edited) d({ type: "setClipGizmo", id, visible: true });
  restoreBuildingView(store, clip.view);
  d({ type: "setShowGrid", on: clip.showGrid });
  d({ type: "setApplyCuts", on: clip.applyCuts });
  d({ type: "setShowGizmos", on: clip.showGizmos });
  d({ type: "setCutFace", on: clip.cutFace });
  d({ type: "setLineDiagram", on: memo.lineDiagram });
  d({ type: "setLoads", on: memo.loads });
  d({ type: "setTheme", theme: memo.theme });
  memo.picks.forEach((pick, i) => d({ type: i === 0 ? "select" : "selectAdd", pick }));
  if (memo.camera) d({ type: "setCamera", to: memo.camera });
  // VF (#2943): the compare user result the memo drew, or none. The contour pick above ends one
  // (reduce.ts `withoutCompareUser`), so it is drawn again here, and only on the compare set it was
  // drawn from: an offer can open another (`compare: <label>`), whose file may hold the same name.
  // Last, so that a refusal reaches putBack's notice once the rest of the view is back.
  const m = memo.compareUser;
  if (m === null) {
    d({ type: "showCompareUser", pick: null });
    return;
  }
  const set = store.get().variants.compare;
  if (set?.status !== "open" || set.index !== m.set.index || set.label !== m.set.label) {
    // Nothing of another set stays drawn in its place.
    d({ type: "showCompareUser", pick: null });
    const now = set === null ? "no compare set is open" : `the compare set is now ${set.label} (row ${set.index}, ${set.status})`;
    throw new Error(`the compare user result ${m.set.label}: ${m.pick.name} ${m.pick.component} is not drawn again: ${now}`);
  }
  d({ type: "showCompareUser", pick: m.pick });
}

// ---- the view read back as a spec (D1, D6) -------------------------------------

/** The closed-key document of a validated spec: `validateSpec(toDocument(s))` gives `s` back. */
export function toDocument(spec: ViewSpec): Record<string, unknown> {
  return {
    spec: spec.spec,
    files: spec.files.results === null ? { model: spec.files.model } : { model: spec.files.model, results: spec.files.results },
    size: spec.size,
    theme: spec.theme,
    shots: spec.shots.map(shotDocument),
  };
}

function shotDocument(s: SpecShot): Record<string, unknown> {
  const c = s.contour;
  return {
    name: s.name,
    ...(s.caption === null ? {} : { caption: s.caption }),
    ...(s.stage === null ? {} : { stage: s.stage, step: s.step }),
    camera: s.camera,
    colour_by: s.colour_by,
    ...(c === null
      ? {}
      : {
          contour: {
            field: c.field,
            component: c.component,
            ...(c.source === null ? {} : { source: c.source }),
            range: c.range.mode === "fixed" ? { min: c.range.min, max: c.range.max } : c.range.mode,
            cmap: c.cmap,
            gauss: c.gauss,
          },
        }),
    // G3: a scale left to the auto scale is left out, as the spec says it (spec.ts reads a written null as no number).
    ...(s.deform === null ? {} : { deform: s.deform.scale === null ? { ghost: s.deform.ghost } : s.deform }),
    ...(s.clip.length ? { clip: s.clip } : {}),
    ...(s.isolate.length ? { isolate: s.isolate } : {}),
    chrome: s.chrome,
    layers: s.layers,
    background: s.background,
  };
}

/** D9: a snapshot writes the window as it is. */
const WINDOW_LAYERS: Record<string, boolean> = Object.fromEntries(APP_LAYERS.map((k) => [k, true]));

/**
 * The stage as a spec names it: its program name (W4d #2843: it survives a
 * display rename) when that names this one stage by either of a stage's names
 * (compile.ts `stageOf` resolves both), else its index.
 */
function stageName(s: State, index: number): string | number {
  const stages = s.results?.stages ?? [];
  const name = stages[index]?.programName;
  return name && stages.every((x, i) => i === index || (x.programName !== name && x.name !== name)) ? name : index;
}

function groupPaths(s: State): DeclPath[] {
  return Object.values(s.decls).filter((d) => d.kind === "physical_group").map((d) => d.path);
}

/** The current view as a shot; `outside` names what a v1 spec cannot say about it. */
export function viewShotOf(s: State, pose: CameraPose): { shot: SpecShot; outside: string[] } {
  const outside: string[] = [];
  const at = s.phase.at;
  const results = at?.kind === "results" ? at : null;
  if (at && at.kind !== "results" && at.kind !== "mesh") outside.push(`the ${at.kind} phase is shown; the spec names the mesh or a results stage`);

  const colourBy = s.visibility.colourBy;
  const c = s.contour;
  const drawsContour = colourBy === "contour" && results !== null && c.field !== null && c.component !== null;
  if (colourBy === "contour" && !drawsContour) outside.push("colouring by contour with no contour drawn");
  const contour: SpecShot["contour"] = drawsContour
    ? {
        field: c.field!,
        component: c.component === MAGNITUDE ? SPEC_MAGNITUDE : c.component!,
        source: c.source,
        range: c.range === "fixed" && c.fixed ? { mode: "fixed", min: c.fixed.min, max: c.fixed.max } : { mode: c.range === "fixed" ? "history" : c.range },
        cmap: specCmapOf(c.cmap),
        gauss: c.gauss,
      }
    : null;
  // apegmsh-view/1 names a built-in colormap and draws it continuous.
  if (drawsContour && !isBuiltinCmap(c.cmap)) outside.push(`the contour colormap is the custom ${cmapLabel(c.cmap)}; the spec names jet`);
  if (drawsContour && c.levels > 0) outside.push(`the contour is drawn in ${c.levels} levels`);

  // Maintainer ruling on #2651: v1 refuses the reference ghost, so a snapshot cannot carry it.
  if (s.deform.on && s.deform.ghost) outside.push("the reference ghost is on; apegmsh-view/1 does not draw it");
  if (!s.deform.markers && deformView(s).state === "partial") outside.push("the markers on nodes with no displacement are off; apegmsh-view/1 draws them");
  if (s.deform.on && !results) outside.push("the deformed shape is on, with no results step to draw");
  const deform: SpecShot["deform"] = s.deform.on && results ? { scale: s.deform.scale, ghost: false } : null;

  const hidden = new Set(s.visibility.hidden);
  // An isolate leaves drawn exactly what is: of the groups drawn whole.
  const off = hiddenElementsOf(s);
  const kept = hidden.size > 0 ? groupPaths(s).filter((p) => !hidden.has(p) && !elementsOfDecl(s, p).some((e) => off.has(e))) : [];
  const would = kept.length > 0 ? hiddenElementsOf({ ...s, visibility: { ...s.visibility, hidden: hiddenByIsolate(s, kept) } }) : null;
  const isolates = would !== null && would.size === off.size && [...would].every((p) => off.has(p));
  if (hidden.size > 0 && !isolates) outside.push(`${hidden.size} hidden declarations that are not an isolate of physical groups`);

  const cuts = s.clip.applyCuts ? s.clip.planes.filter((p) => p.active) : [];
  if (!s.clip.applyCuts && s.clip.planes.length) outside.push("section planes with Apply cuts off");
  if (s.clip.applyCuts && cuts.length !== s.clip.planes.length) outside.push(`${s.clip.planes.length - cuts.length} inactive section planes`);
  if (!s.clip.cutFace) outside.push("the contour on the cut face is off");
  // ADR 0143 S1: a building cut has no key in apegmsh-view/1 (S5 adds them); say so rather than drop it.
  if (s.clip.cuts.length) outside.push(`${s.clip.cuts.length} building cuts; apegmsh-view/1 has no key for them`);

  if (!s.visibility.edges) outside.push("the mesh edges are off");
  if (s.mesh && s.visibility.opacity !== defaultOpacity(s.mesh)) outside.push(`the opacity is ${s.visibility.opacity}`);
  if (s.visibility.extrudeFrames) outside.push("the frames are drawn extruded");
  if (s.visibility.showOffsets !== Boolean(s.mesh?.frameExtrusion?.hasJointOffsets)) outside.push(`the joint offsets are ${s.visibility.showOffsets ? "shown" : "hidden"}`);
  if (s.lineDiagram.on) outside.push("a line diagram is on");
  if (s.loads.on) outside.push("the loads are on");
  if (c.targetUnits !== (c.declaredUnits ?? "as_stored")) outside.push(`the contour is displayed in ${c.targetUnits}`);

  const shot: SpecShot = {
    name: "view",
    caption: null,
    stage: results ? stageName(s, results.stage) : null,
    step: results ? results.step : "last",
    camera: { eye: pose.eye, target: pose.target, up: pose.up },
    colour_by: drawsContour ? "contour" : colourBy === "contour" ? "group" : colourBy,
    contour,
    deform,
    clip: cuts.map((p) => ({ normal: p.normal, offset: p.offset, flip: p.flipped })),
    isolate: isolates ? kept : [],
    chrome: "app",
    layers: WINDOW_LAYERS,
    background: "theme",
  };
  return { shot, outside };
}

/** How far two section planes of one view may differ: rounding, once scaled to a unit normal. */
const PLANE_TOLERANCE = 1e-9;

/** A plane scaled to a unit normal (D1: normal . x = offset). */
function unitPlane(c: { normal: Vec3; offset: number; flip: boolean }): { normal: number[]; offset: number; flip: boolean } {
  const m = Math.hypot(...c.normal);
  return { normal: c.normal.map((x) => x / m), offset: c.offset / m, flip: c.flip };
}

/** What an isolate of `decls` hides. */
type Hides = (decls: readonly string[]) => readonly string[];

/** A plan's view without its planes: an isolate as what it hides, so one that hides nothing is no isolate. */
function planKey(p: ShotPlan, hides: Hides): string {
  return JSON.stringify({
    phase: p.phase,
    events: p.events.flatMap((e): unknown[] => {
      if (e.type !== "isolate") return [e];
      const hidden = [...hides(e.decls)].sort();
      return hidden.length ? [{ type: e.type, hidden }] : [];
    }),
    contour: p.contour,
    compareUser: p.compareUser,
    deform: p.deform,
  });
}

/** Two shots of one set draw one view (INV-2), the camera aside. `hides`: the model's `hiddenByIsolate`; without it, the other groups. */
export function sameView(a: SpecShot, b: SpecShot, d: SetDescription, hides?: Hides): boolean {
  const pa = compileShot(a, d);
  const pb = compileShot(b, d);
  if (!pa.ok || !pb.ok) return false;
  const of: Hides = hides ?? ((decls) => d.groups.map((g) => g.path).filter((g) => !decls.includes(g)));
  if (planKey(pa.plan, of) !== planKey(pb.plan, of) || pa.plan.clip.length !== pb.plan.clip.length) return false;
  return pa.plan.clip.every((c, i) => {
    const u = unitPlane(c);
    const v = unitPlane(pb.plan.clip[i]!);
    return u.flip === v.flip && u.normal.every((x, k) => Math.abs(x - v.normal[k]!) <= PLANE_TOLERANCE) && Math.abs(u.offset - v.offset) <= PLANE_TOLERANCE * Math.max(1, Math.abs(u.offset));
  });
}

/** INV-3's float tolerance on a camera: relative to the eye-to-target distance. */
export function samePoseWithin(a: CameraPose, b: CameraPose, tol = 1e-6): boolean {
  const dist = Math.hypot(a.eye[0] - a.target[0], a.eye[1] - a.target[1], a.eye[2] - a.target[2]);
  const close = (u: Vec3, v: Vec3, scale: number) => u.every((x, i) => Math.abs(x - v[i]!) <= tol * scale);
  return close(a.eye, b.eye, dist) && close(a.target, b.target, dist) && close(a.up, b.up, 1);
}

/** An offer the human applied: its words, and the camera it left, for the snapshot taken before anything moves. */
interface AppliedView {
  files: OfferPayload["files"];
  fold: boolean;
  shot: SpecShot;
  pose: CameraPose;
  /** G3 (VA6c, #2765): the auto scale the click drew a `deform` with no scale at; null when the offer named its scale or drew no shape */
  autoScale: number | null;
}

/** The applied shot as drawn: a deform it left to the auto scale, at the scale the click drew (G3). */
function drawnShot(applied: AppliedView): SpecShot {
  const d = applied.shot.deform;
  if (d === null || d.scale !== null) return applied.shot;
  if (applied.autoScale === null) throw new Error(`snapshot: applied offer ${applied.shot.name} left the deform scale to the auto scale, and no auto scale was drawn`);
  return { ...applied.shot, deform: { ...d, scale: applied.autoScale } };
}

interface Snapshot {
  /** the closed spec document, `view.json` */
  view: Record<string, unknown>;
  /** the same spec, validated: what the manifest entry states */
  spec: ViewSpec;
  /** D6: the decl paths the inspector shows */
  selection: DeclPath[];
  /** what the spec cannot say about this view; [] when it says all of it */
  outside: string[];
  camera: CameraPose;
}

type SnapshotResult = { ok: true; snapshot: Snapshot } | { ok: false; reason: string };

/** D6: the view as a spec. Pure: it changes nothing, and the window's theme and size go in as they are. */
export function snapshotOf(s: State, pose: CameraPose | null, size: [number, number], applied: AppliedView | null): SnapshotResult {
  const model = s.artifacts.model?.path ?? null;
  if (model === null || s.artifacts.model?.status !== "ready") return { ok: false, reason: "the window has no model open, so it has no view to read back" };
  if (pose === null) return { ok: false, reason: "the window has not framed a view yet" };
  const results = s.artifacts.results?.path ?? null;
  const { shot: derived, outside } = viewShotOf(s, pose);
  let shot = derived;
  if (
    applied &&
    outside.length === 0 &&
    same(applied.files.model, model, applied.fold) &&
    same(applied.files.results, results, applied.fold) &&
    samePoseWithin(applied.pose, pose) &&
    // G3: the window draws an auto-scaled deform at the number; the offer's words leave it out, and the manifest recomputes it.
    sameView(drawnShot(applied), derived, describe(s), (decls) => hiddenByIsolate(s, decls as DeclPath[]))
  ) {
    shot = { ...applied.shot, chrome: "app", layers: WINDOW_LAYERS, background: "theme" };
  }
  const spec: ViewSpec = { spec: SPEC_VERSION, files: { model, results }, size, theme: s.theme, shots: [shot] };
  const doc = toDocument(spec);
  // A snapshot is a spec an agent can render: one the validator refuses is a bug here, and says so.
  const v = validateSpec(doc);
  if (!v.ok) return { ok: false, reason: `the view does not read back as a spec: ${v.key}: ${v.reason}` };
  return { ok: true, snapshot: { view: doc, spec: v.spec, selection: [...s.selection.decls], outside, camera: pose } };
}

/** The file names a snapshot writes into its `--out` (D6); `manifest.json` last, so its presence means done. */
export const SNAPSHOT_VIEW = "view.json";
export const SNAPSHOT_PNG = "view.png";

interface SnapshotInput {
  image: [number, number];
  fov: number | null;
  layout: ManifestEntry["layout"];
  blobs: BlobStore;
  step: EntryInput["step"];
  /**
   * The user-result column on screen (the UserResultFeed's `held`), or null.
   * Required, not optional: a snapshot of a user-result view is stated from
   * the column the window drew, and a caller that forgets it fails to compile
   * rather than refusing every such snapshot (#3410 review).
   */
  userResult: NonNullable<EntryInput["userResult"]> | null;
}

/**
 * D6: the snapshot's manifest, through the one D3 entry (./manifest.ts), plus
 * the selection and what the spec cannot say, which the closed spec has no key
 * for. Throws when the entry cannot state the view (INV-6: then no still stands).
 */
export function snapshotManifest(s: State, snap: Snapshot, input: SnapshotInput): Manifest {
  const shot = snap.spec.shots[0]!;
  const entry = manifestEntry(s, { shot, png: SNAPSHOT_PNG, image: input.image, camera: { ...snap.camera, fov: input.fov }, layout: input.layout, blobs: input.blobs, step: input.step, userResult: input.userResult });
  return manifestOf(snap.spec, [{ entry: { ...entry, selection: snap.selection, outside: snap.outside } as ManifestEntry, ms: 0, shownMs: null }]);
}

// ---- the offer runner: carries out the human's clicks --------------------------

/** Wait at most this long for a view, or a set, to reach the screen. */
const SHOW_MS = 30000;
/** A view that stays `unavailable` or `refused` this long, with nothing still loading, is the app's answer. */
const SETTLED_MS = 1500;

/** What a wait for a view reads (the render mode and the offer runner each hand in their own viewport's). */
export interface ShownDeps {
  store: Store;
  onScreen(s: State): OnScreen;
  sleep(ms: number): Promise<unknown>;
  now(): number;
}

/**
 * VF2-d (#2956): draw the compare variant's user result a plan names. The
 * reducer takes `showCompareUser` only once the compare set is open and its
 * `.user.h5` read, which follow the plan's `variantCompare` from main, so this
 * waits for them (and for the compare model, whose mesh check decides whether
 * there is a read at all), refuses an entry or a component the file does not
 * offer with what it offers, dispatches the pick, and waits for its read to
 * answer. Null once the pick is drawn or refused by the view itself (a stale
 * entry, two meshes): ./verdict.ts then gives the app's own sentence.
 */
async function drawCompareUser(deps: ShownDeps, want: NonNullable<ShotPlan["compareUser"]>, t0: number): Promise<string | null> {
  const what = `user result ${JSON.stringify(want.entry)} of the compare variant ${JSON.stringify(want.variant)}`;
  const late = () => deps.now() - t0 >= SHOW_MS;
  for (;;) {
    const v = deps.store.get().variants;
    const c = v.compare;
    if (c === null) return `${what} is not drawn: no compare set is open${v.notice ? ` (${v.notice})` : ""}`;
    if (c.label !== want.variant) return `${what} is not drawn: the compare set is ${JSON.stringify(c.label)}`;
    if (c.status === "failed") return `${what} is not drawn: the compare set did not open: ${c.reason}`;
    const read = (x: { status: string } | null) => x !== null && x.status !== "reading";
    if (c.status === "open" && read(v.compareModel) && read(v.compareUser)) break;
    if (late()) return `${what} is not drawn: the compare set, its model and its user file were not read within ${SHOW_MS / 1000} s`;
    await deps.sleep(20);
  }
  const p = compareUserPickOf(deps.store.get(), want.entry);
  if (!p.ok) return `${what} cannot be drawn: ${p.reason}`;
  if (!p.entry.components.includes(want.component)) {
    return `${what} has no component ${JSON.stringify(want.component)}; its components are ${p.entry.components.map((x) => JSON.stringify(x)).join(", ") || "none"}`;
  }
  deps.store.dispatch({ type: "showCompareUser", pick: { name: want.entry, component: want.component } });
  for (;;) {
    const s = deps.store.get();
    const req = compareUserRequestOf(s);
    // No read is asked for: the view refuses the pick (two meshes, a stale entry), and the verdict says why.
    if (req === null) return null;
    const r = s.variants.shownRead;
    if ((r !== null && r.key === req.key && r.status !== "loading") || late()) return null;
    await deps.sleep(20);
  }
}

/**
 * Wait until the shot's view is on screen; null when it is, else the reason
 * it is refused (./verdict.ts). A contour or deformed shape the app answers
 * with `unavailable` or `refused` is refused with that reason once it has
 * held, with nothing loading, for SETTLED_MS: a stage's node ids and an element
 * join arrive after the step, and say `unavailable` until then.
 */
export async function shownView(deps: ShownDeps, shot: SpecShot, plan: ShotPlan): Promise<string | null> {
  const t0 = deps.now();
  if (plan.compareUser !== null) {
    const refused = await drawCompareUser(deps, plan.compareUser, t0);
    if (refused !== null) return refused;
  }
  let lastWhy: string | null = null;
  let since = t0;
  for (;;) {
    const s = deps.store.get();
    const now = deps.now();
    const v = viewVerdict(s, shot, plan, deps.onScreen(s));
    if (v.kind === "shown") return null;
    if (v.kind === "refused") return v.reason;
    if (v.why !== lastWhy) {
      lastWhy = v.why;
      since = now;
    }
    if (v.why !== null && !v.loading && now - since >= SETTLED_MS) return v.why;
    if (now - t0 >= SHOW_MS) return v.why ?? `the view did not reach the screen within ${SHOW_MS / 1000} s`;
    await deps.sleep(20);
  }
}

interface RunnerDeps {
  store: Store;
  /** open the set of `path` for an offer; `needs` are the files it must find. Refused with the reason, never with a dialog (main's `viewer:offerOpen`). */
  open(path: string, needs: readonly string[]): Promise<{ ok: boolean; reason?: string } | unknown>;
  /** what the viewport shows now, for the verdict */
  onScreen(s: State): OnScreen;
  /** the camera the viewport shows, once the last request has been applied */
  pose(): CameraPose | null;
  /** two painted frames */
  settle(): Promise<void>;
  /**
   * G3 (VA6c, #2765): the auto deform scale of the step on screen, or why it
   * cannot be computed (renderer/agentRender.ts `autoScaleOf`, the render
   * mode's own). A window that hands in none refuses an offer that leaves the
   * deform scale out, with that reason: it never draws one at another scale.
   */
  autoScale?(s: State): { ok: true; scale: number } | { ok: false; reason: string };
  sleep?(ms: number): Promise<unknown>;
  now?(): number;
}

export class OfferRunner {
  private readonly deps: RunnerDeps;
  private readonly sleep: (ms: number) => Promise<unknown>;
  private readonly now: () => number;
  private seen = 0;
  private applied: (AppliedView | null)[] = [];
  private idle: Promise<void> = Promise.resolve();
  private assessKey: unknown[] = [];
  private readonly wait: ShownDeps;

  constructor(deps: RunnerDeps) {
    this.deps = deps;
    this.sleep = deps.sleep ?? ((ms) => new Promise((r) => setTimeout(r, ms)));
    this.now = deps.now ?? (() => performance.now());
    this.wait = { store: deps.store, onScreen: deps.onScreen, sleep: this.sleep, now: this.now };
  }

  /** Follow the store; the returned function stops. */
  start(): () => void {
    const { store } = this.deps;
    const off = store.subscribe(() => queueMicrotask(() => this.tick()));
    this.tick();
    return off;
  }

  /** `--present` reached the window: it lists, and nothing else happens (INV-5). */
  receive(offers: readonly OfferIn[], at: number = Date.now()): void {
    this.deps.store.dispatch({ type: "offerReceived", offers, at });
  }

  /** Resolves when the click being carried out has finished. */
  whenIdle(): Promise<void> {
    return this.idle;
  }

  /** D6: the current view; never changes the window (INV-5). */
  snapshot(size: [number, number]): SnapshotResult {
    return snapshotOf(this.deps.store.get(), this.deps.pose(), size, this.applied.at(-1) ?? null);
  }

  private tick(): void {
    this.assess();
    const r = this.deps.store.get().offers.request;
    if (r && r.seq > this.seen) {
      this.seen = r.seq;
      this.idle = r.kind === "apply" ? this.apply(r.id) : this.back();
    }
  }

  /** Judge the listed offers against the open set (D5): only ever lists. */
  private assess(): void {
    const { store } = this.deps;
    const s = store.get();
    const key = [s.offers.list, s.artifacts.model, s.artifacts.results, s.results, s.decls];
    if (key.every((k, i) => k === this.assessKey[i])) return;
    this.assessKey = key;
    // Being read: the answer comes when the read lands.
    if (s.artifacts.model?.status === "opened" || s.artifacts.results?.status === "opened") return;
    let d: SetDescription | null = null;
    for (const o of s.offers.list) {
      // It arrived refused, or the drawn view refused it: there is nothing to judge again (and no spec behind an unreadable one).
      if (o.viewRefused) continue;
      const p = payloadOf(o);
      const opens = opensOf(s, p);
      let refused: string | null = null;
      // Files outside the open set cannot be judged until they are open: the click finds out.
      if (opens.length === 0) {
        d ??= describe(s);
        const c = compileOffer(p.shot, d);
        refused = c.ok ? null : c.reason;
      }
      store.dispatch({ type: "offerAssessed", id: o.id, refused, opens });
    }
  }

  private async apply(id: number): Promise<void> {
    const { store } = this.deps;
    const before = store.get();
    const offer = before.offers.list.find((o) => o.id === id);
    if (!offer) {
      // The cap dropped it between the click and now: the click ends, and the view stays.
      store.dispatch({ type: "offerRefused", id, reason: `offer ${id} has left the list` });
      return;
    }
    const p = payloadOf(offer);
    const model = before.artifacts.model?.status === "ready" ? before.artifacts.model.path : null;
    const memo = model === null ? null : viewMemoOf(before, this.deps.pose(), model);
    const refuse = async (reason: string) => {
      const failed = memo ? await this.putBack(memo) : null;
      store.dispatch({ type: "offerRefused", id, reason: failed ? `${reason} (${failed})` : reason });
    };
    try {
      if (opensOf(before, p).length) {
        const failed = await this.openSet(p.files.results ?? p.files.model, p.files.model, p.files.results, p.fold);
        if (failed) return await refuse(failed);
      }
      const c = compileOffer(p.shot, describe(store.get()));
      if (!c.ok) return await refuse(c.reason);
      if (p.theme) store.dispatch({ type: "setTheme", theme: p.theme });
      for (const e of freshViewEvents(store.get())) store.dispatch(e);
      for (const e of c.plan.events) store.dispatch(e);
      applyClip(store, c.plan);
      const why = await shownView(this.wait, p.shot, c.plan);
      if (why !== null) return await refuse(why);
      // G3 (VA6c, #2765), as the render mode does (INV-2): a deform with no scale is drawn at the auto scale
      // of its step, computed once the step's displacement is on screen, then waited for again.
      let autoScale: number | null = null;
      if (c.plan.deform !== null && c.plan.deform.scale === null) {
        const auto = this.deps.autoScale
          ? this.deps.autoScale(store.get())
          : { ok: false as const, reason: "this window cannot read the step's displacement, so it cannot draw the auto deform scale" };
        if (!auto.ok) return await refuse(auto.reason);
        store.dispatch({ type: "setDeformScale", scale: auto.scale });
        const again = await shownView(this.wait, p.shot, c.plan);
        if (again !== null) return await refuse(again);
        autoScale = auto.scale;
      }
      store.dispatch({ type: "setCamera", to: "home" });
      store.dispatch({ type: "setCamera", to: c.plan.camera });
      await this.deps.settle();
      const pose = this.deps.pose();
      this.applied.push(pose ? { files: p.files, fold: p.fold, shot: p.shot, pose, autoScale } : null);
      store.dispatch({ type: "offerApplied", id, memo });
    } catch (err) {
      await refuse(`the app refused the view: ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  private async back(): Promise<void> {
    const { store } = this.deps;
    const top = store.get().offers.back[0];
    if (!top) throw new Error("backOffer: no applied offer to go back from");
    this.applied.pop();
    const notice = await this.putBack(top.memo);
    store.dispatch({ type: "offerBackDone", notice: notice ? `Back could not restore the view: ${notice}` : null });
  }

  /** The view of `memo`, its set opened first when another is open now; null when it is back, else why not. */
  private async putBack(memo: ViewMemo): Promise<string | null> {
    const { store } = this.deps;
    try {
      const s = store.get();
      if (s.artifacts.model?.path !== memo.files.model || (s.artifacts.results?.path ?? null) !== memo.files.results) {
        const failed = await this.openSet(memo.files.results ?? memo.files.model, memo.files.model, memo.files.results, false);
        if (failed) return failed;
      }
      restoreView(store, memo);
      await this.deps.settle();
      return null;
    } catch (err) {
      return err instanceof Error ? err.message : String(err);
    }
  }

  /** Ask main to open a set and wait for it; null when it is read, else why not. */
  private async openSet(path: string, model: string, results: string | null, fold: boolean): Promise<string | null> {
    const { store } = this.deps;
    const answer = (await this.deps.open(path, results === null ? [model] : [model, results])) as { ok?: boolean; reason?: string } | undefined;
    if (answer && answer.ok === false) return answer.reason ?? `${path} did not open`;
    const t0 = this.now();
    for (;;) {
      const a = store.get().artifacts;
      if (same(a.model?.path ?? null, model, fold) && a.model?.status === "failed") return `the model ${model} did not open: ${a.model.error ?? "unknown error"}`;
      if (results !== null && same(a.results?.path ?? null, results, fold) && a.results?.status === "failed") return `the results ${results} did not open: ${a.results.error ?? "unknown error"}`;
      const modelIn = same(a.model?.path ?? null, model, fold) && a.model?.status === "ready";
      const resultsIn = results === null || (same(a.results?.path ?? null, results, fold) && a.results?.status === "ready");
      if (modelIn && resultsIn) return null;
      if (this.now() - t0 >= SHOW_MS) return `${path} did not open within ${SHOW_MS / 1000} s`;
      await this.sleep(20);
    }
  }

}
