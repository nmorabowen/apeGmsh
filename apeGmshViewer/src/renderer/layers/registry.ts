// ADR 0145 D2 and D3 (S6): the layer registry. Every layer the viewport syncs from the store is declared here once, as
// a `LayerSpec`: what it draws, the store paths and SceneInputs fields it reads (as data, never a function), and how
// it is made and synced. The viewport makes, adds, syncs and disposes its layers through `LayerSet`, and nothing else:
// a theme, a section plane or a new step is state a layer reads, not an event forwarded to it.
//
// - The registry keys each layer on its declared reads: the value at each store path, SceneInputs path and viewport
//   input, compared with `===` (state/memo.ts's rule). A sync runs only when one of them was replaced, so a read the
//   spec does not declare is a stale layer. test/contract/layerReads.test.ts (O4) syncs every registered layer
//   through recording proxies and fails on a read it does not declare, and on a declaration it never reads.
// - ADR 0145 S7a: the registry decides how: a layer builds when a structure read was replaced, updates in place when
//   only its `cursor` reads were (the step on screen and its data, the deformed positions: what a scrub, a playback or
//   a deform-scale drag moves, ADR 0098 A4.2), and is skipped otherwise. `LayerSet.tally` counts each, and O7
//   (test/contract/incremental.test.ts) holds every gesture to it: a scrub builds nothing, and an update allocates no
//   buffer. Frames are not asked for here: the viewport's scheduler draws when the scene digest changed (D4).
// - A layer may still hold a key of its own (most do, finer than the registry's); the registry's key only decides
//   whether its sync runs at all.
// - Not here: the layers drawn from a frame the effects push (AEM blocks and arrows, MPM particles: `showAem`,
//   `showParticles`), the section-plane gizmos and the building marks (viewport chrome, laid out per frame), and the
//   /geometry sibling, which viewport.ts draws itself.
// - A layer whose sync throws draws nothing, and the others go on (#3471): `LayerSet` hides it, makes it forget what it
//   drew, says which and why (`failures`: the store's `layerFailures`, the banner's line) and builds it again when
//   something it reads is replaced. So with no mesh a sync drops all it holds and hides its root, and with one it writes
//   `root.visible` (test/contract/layerFailure.test.ts makes every layer throw).
//   Every material in the scene is cut by the section planes in `SectionClip.beforeRender`, so no layer is told them.

import type * as THREE from "three";
import type { BlobStore } from "../../state/blobs.ts";
import { deformView } from "../../state/selectors.ts";
import type { Event, LayerFailure, State } from "../../state/types.ts";
import { CapLayer } from "../caps.ts";
import { CracksLayer } from "../cracks.ts";
import { EntitiesLayer } from "../entities.ts";
import { ExtrudedFramesLayer } from "../extrudedFrames.ts";
import { GaussLayer } from "../gauss.ts";
import { GhostLayer, MissingMarkersLayer } from "../ghost.ts";
import { HighlightLayer } from "../highlight.ts";
import { HingesLayer } from "../hinges.ts";
import { LineDiagramLayer } from "../lineDiagram.ts";
import { LinesLayer, OffsetsLayer } from "../lines.ts";
import { LoadsLayer, PrincipalLayer, ReactionsLayer, SupportsLayer, VectorsLayer } from "../loads.ts";
import { NodesLayer } from "../nodeLayer.ts";
import type { SceneInputs } from "../sceneInputs.ts";
import { SpringsLayer } from "../springs.ts";
import { EdgesLayer, SurfacesLayer } from "../surfaces.ts";

/** A store path, dotted (`hinges`, `contour.sourceUnits`). Deeper paths read primitives, so a change elsewhere in the object is not a change of key. */
type StatePath = string;
/** A SceneInputs field, or one of the held data (`held.step`): the held record is replaced when any of them is. */
type ScenePath = Exclude<keyof SceneInputs, "held"> | `held.${keyof SceneInputs["held"]}`;

/** What a layer reads of the viewport itself, outside the store. */
interface ViewportInputs {
  /** a section plane is held by a gizmo drag or a panel slider */
  readonly dragging: boolean;
}

/** What a sync is handed beside the state and SceneInputs. */
export interface LayerContext extends ViewportInputs {
  readonly blobs: BlobStore;
  /** Dispatch `e` once the sync pass is over (what the layer measured, for its card), unless `due` says the store no longer needs it. */
  report(e: Event, due?: (s: State) => boolean): void;
}

/** What every layer is: a root the viewport adds to its scene, and its GPU objects released at the end. */
export interface Drawing {
  readonly root: THREE.Object3D;
  dispose(): void;
}

export interface LayerSpec<L extends Drawing = Drawing> {
  /** what the user calls it, for the line that says it is not drawn */
  readonly label: string;
  /** the store event of the layer's card (its switch and its controls), or null for a layer with none of its own */
  readonly card: Event["type"] | null;
  /** every store path `sync` reads */
  readonly reads: readonly StatePath[];
  /** every SceneInputs path `sync` reads */
  readonly uses: readonly ScenePath[];
  /** every viewport input `sync` reads */
  readonly viewport: readonly (keyof ViewportInputs)[];
  /**
   * What a scrub, a playback or a deform-scale drag replaces of the declared reads: a declared path (`positions`), or a
   * path under one (`phase.at.step` under `phase`: the rest of `phase` stays structure). When only these changed since
   * the last sync, the sync is an update in place (no new buffer), else a build. `LayerSet` refuses an entry that is
   * neither a declared path nor under one, and one outside the cursor's domain (`CURSORS`).
   */
  readonly cursor: readonly (StatePath | ScenePath)[];
  make(): L;
  /** Follow `s`, `x` and `c`, reading only what the spec declares. It returns nothing: the frame is the scheduler's (D4). */
  sync(layer: L, s: State, x: SceneInputs, c: LayerContext): void;
}

const spec = <L extends Drawing>(s: LayerSpec<L>): LayerSpec<L> => s;

/** The arrow cards' units: the step's values are drawn in the contour's units. */
const UNITS = ["contour.sourceUnits", "contour.targetUnits", "contour.declaredUnits"] as const;
/** Whether the results file pairs with the model (state/selectors `resultsPairing`): its lineage against the model's. */
const PAIRING = ["artifacts.model", "lineage", "results"] as const;
/** The model's declarations and program (the joins of the step's rows to the elements, the load patterns, the BCs). */
const MODEL = ["decls", "blocks", "definitions"] as const;
/**
 * The selection's dim (meshColours.ts `selectionDims`): the selected declarations and nodes, and the elements each
 * declaration holds. Never the whole `selection`, whose select-through switch and active kind dim nothing.
 */
const DIMS = ["selection.decls", "selection.nodes", "decls"] as const;
/**
 * The step within the results stage: what a scrub moves of `phase.at` (its kind and stage stay structure). The layers
 * read `phase.at`, never the axis, which a step change replaces with an equal array.
 */
const STEP = "phase.at.step";

/**
 * The cursor's domain (ADR 0145 D2): what a scrub, a playback or a deform-scale drag replaces. The step on screen, the
 * step's data the store holds for it, the deformed positions and points, the deform scale, and the line diagram's
 * fields that follow the step. A layer's cursor names only these: anything else (the mesh, a card's own slice, the
 * whole deform slice, which turns deform on) is structure, and `LayerSet` refuses it as a cursor read, naming it.
 */
const CURSORS: ReadonlySet<string> = new Set([
  STEP,
  "resultStep",
  "held.step",
  "held.stations",
  "held.lineDiagram",
  "deform.scale",
  "deform.measured",
  "positions",
  "points",
  // ADR 0145 S8c: the contour's colours of the drawn set, replaced by a scrub (sceneInputs.ts `SceneShades`).
  "shades",
  // ADR 0145 S8c: the node markers' size, which the selected nodes' marker follows in place (highlight.ts): a resize
  // updates the highlight, never rebuilds it (O7 R5).
  "nodes.size",
  // ADR 0145 S8c: the line diagram's switch, which fades the extruded frames in place (extrudedFrames.ts): its card
  // updates them, never rebuilds them (O7 R5). It is structure to the diagram itself.
  "lineDiagram.on",
  "lineDiagram.stepRange",
  "lineDiagram.drawnBeams",
  "lineDiagram.chains",
  "lineDiagram.notice",
]);

/** The registry: every layer the viewport syncs from the store, in the order they are added to the scene and synced. */
export const LAYER_SPECS = {
  // The mesh's own drawings first, in the order they draw over each other where they tie: three orders objects of one
  // render order by when they (blended) or their materials (opaque) were made. So those of one pass are made here in this
  // order, and each is built again by whatever builds one before it (test/contract/drawOrder.test.ts).
  // ADR 0145 S8c: the frames drawn as solids, and their outline edges (renderer/extrudedFrames.ts). Built from the drawn
  // set, the theme, what colours them and the extrusion switch; a step, a scale or the deformed shape moves them in
  // place, a contour step writes their ramp coordinates in place. Faint while the line diagram is on.
  extrudedFrames: spec({
    label: "extruded frames",
    card: null,
    reads: ["mesh", "phase.at.kind", "visibility.colourBy", "visibility.extrudeFrames", "visibility.opacity", "visibility.edges", "lineDiagram.on", ...DIMS],
    uses: ["drawn", "positions", "shades", "theme"],
    viewport: [],
    cursor: ["positions", "shades", "lineDiagram.on"],
    make: () => new ExtrudedFramesLayer(),
    sync: (l, s, x, c) => l.sync(s, c.blobs, x),
  }),
  // ADR 0145 S8c: the drawn segments as thick lines, but the extruded ones (renderer/lines.ts).
  lines: spec({
    label: "lines",
    card: null,
    reads: ["mesh", "phase.at.kind", "visibility.colourBy", "visibility.extrudeFrames", "visibility.showOffsets", ...DIMS],
    uses: ["drawn", "positions", "shades", "theme"],
    viewport: [],
    cursor: ["positions", "shades"],
    make: () => new LinesLayer(),
    sync: (l, s, x, c) => l.sync(s, c.blobs, x),
  }),
  // ADR 0145 S8c: the rigid offsets of the drawn segments and their joints, while shown (renderer/lines.ts). Built again
  // whenever the lines are, so they stay drawn after them.
  offsets: spec({
    label: "rigid offsets",
    card: null,
    reads: ["mesh", "phase.at.kind", "visibility.colourBy", "visibility.extrudeFrames", "visibility.showOffsets", ...DIMS],
    uses: ["drawn", "positions", "theme"],
    viewport: [],
    cursor: ["positions"],
    make: () => new OffsetsLayer(),
    sync: (l, s, x, c) => l.sync(s, c.blobs, x),
  }),
  // ADR 0145 S8c: the drawn faces and their thickness slab (renderer/surfaces.ts). Built from the drawn set, the theme,
  // what colours them and the extrusion switch; a step, a scale or the deformed shape moves them in place, a contour
  // step writes their ramp coordinates in place.
  surfaces: spec({
    label: "surfaces",
    card: null,
    reads: ["mesh", "phase.at.kind", "visibility.colourBy", "visibility.extrudeFrames", "visibility.opacity", "visibility.edges", ...DIMS],
    uses: ["drawn", "positions", "shades", "theme"],
    viewport: [],
    cursor: ["positions", "shades"],
    make: () => new SurfacesLayer(),
    sync: (l, s, x, c) => l.sync(s, c.blobs, x),
  }),
  // ADR 0145 S8c: the outline edges of the drawn faces (renderer/surfaces.ts): their only writer, #3406.
  edges: spec({
    label: "edges",
    card: null,
    reads: ["mesh", "phase.at.kind", "visibility.colourBy", "visibility.extrudeFrames", "visibility.edges", "visibility.opacity", ...DIMS],
    uses: ["drawn", "positions", "theme"],
    viewport: [],
    cursor: ["positions"],
    make: () => new EdgesLayer(),
    sync: (l, s, x, c) => l.sync(s, c.blobs, x),
  }),
  // ADR 0145 S8c: the selection highlight (renderer/highlight.ts): its own buffers, never the faces'.
  highlight: spec({
    label: "selection highlight",
    card: null,
    reads: ["mesh", "phase.at.kind", "selection.decls", "selection.nodes", "selection.active", "decls", "visibility.showOffsets", "nodes.size"],
    uses: ["drawn", "positions", "theme"],
    viewport: [],
    cursor: ["positions", "nodes.size"],
    make: () => new HighlightLayer(),
    sync: (l, s, x, c) => l.sync(s, c.blobs, x),
  }),
  lineDiagram: spec({
    label: "line diagram",
    card: "setLineDiagram",
    reads: ["lineDiagram", "mesh", "phase.at", ...PAIRING, "decls", "definitions", "sequence", "selection.decls", "deform.on", "deform.scale", "deform.ghost", "deform.measured", "resultStep", "hover", "contour.reads", "contour.source", "ndm", "variants.difference", "variants.shown", "visibility.colourBy", "visibility.hidden"],
    uses: ["held.lineDiagram", "drawn", "positions", "theme"],
    viewport: [],
    cursor: [STEP, "resultStep", "lineDiagram.stepRange", "lineDiagram.drawnBeams", "lineDiagram.chains", "lineDiagram.notice", "deform.scale", "deform.measured", "held.lineDiagram", "positions"],
    make: () => new LineDiagramLayer(),
    sync: (l, s, x, c) => l.sync(s, c.blobs, x),
  }),
  loads: spec({
    label: "loads",
    card: "setLoads",
    reads: ["loads", "mesh", "phase.at", "stage", ...UNITS, ...PAIRING, ...MODEL, "ndm", "neutralLoads", "sequence", "stageElements"],
    uses: ["drawn", "positions", "points", "theme"],
    viewport: [],
    cursor: [STEP, "positions", "points"],
    make: () => new LoadsLayer(),
    sync: (l, s, x, c) => {
      l.setTheme(x.theme);
      l.sync(s, c.blobs, x);
    },
  }),
  reactions: spec({
    label: "reactions",
    card: "setReactions",
    reads: ["reactions", "mesh", "phase.at", "results", "resultStep", ...UNITS, "definitions", "neutralLoads"],
    uses: ["positions", "held.step", "theme"],
    viewport: [],
    cursor: [STEP, "resultStep", "positions", "held.step"],
    make: () => new ReactionsLayer(),
    sync: (l, s, x, c) => {
      l.setTheme(x.theme);
      l.sync(s, c.blobs, x.positions, x.held.step);
    },
  }),
  vectors: spec({
    label: "vectors",
    card: "setVectors",
    reads: ["vectors", "mesh", "phase.at", "results", "resultStep"],
    uses: ["positions", "held.step", "theme"],
    viewport: [],
    cursor: [STEP, "resultStep", "positions", "held.step"],
    make: () => new VectorsLayer(),
    sync: (l, s, x, c) => {
      l.setTheme(x.theme);
      l.sync(s, c.blobs, x.positions, x.held.step);
    },
  }),
  principal: spec({
    label: "principal directions",
    card: "setPrincipal",
    reads: ["principal", "mesh", "phase.at", "results", "resultStep", "decls", "blocks"],
    uses: ["drawn", "positions", "points", "held.step"],
    viewport: [],
    cursor: [STEP, "resultStep", "positions", "points", "held.step"],
    make: () => new PrincipalLayer(),
    // Coloured by its own colormap: the theme draws nothing of it.
    sync: (l, s, x, c) => l.sync(s, c.blobs, x),
  }),
  cracks: spec({
    label: "cracks",
    card: "setCracks",
    reads: ["cracks", "mesh", "phase.at", "results", "resultStep", "decls", "blocks"],
    uses: ["drawn", "points", "held.step"],
    viewport: [],
    cursor: [STEP, "resultStep", "points", "held.step"],
    make: () => new CracksLayer(),
    sync: (l, s, x, c) => {
      l.sync(s, c.blobs, x);
      // The card says why the step's shell cracks are not drawn.
      const notice = l.notice;
      if (notice !== s.cracks.notice) c.report({ type: "setCracks", notice }, (now) => now.cracks.notice !== notice);
    },
  }),
  springs: spec({
    label: "springs",
    card: "setSprings",
    reads: ["springs", "mesh", "phase.at", "resultStep", ...UNITS, ...PAIRING, "decls", "definitions"],
    uses: ["drawn", "positions", "held.step", "theme"],
    viewport: [],
    cursor: [STEP, "resultStep", "positions", "held.step"],
    make: () => new SpringsLayer(),
    sync: (l, s, x, c) => {
      l.setTheme(x.theme);
      l.sync(s, c.blobs, x);
      // The card says how many springs no element could be found for (drawn anyway).
      const unjoined = l.unjoined;
      if (unjoined !== s.springs.unjoined) c.report({ type: "setSprings", unjoined }, (now) => now.springs.unjoined !== unjoined);
    },
  }),
  hinges: spec({
    label: "hinges",
    card: "setHinges",
    reads: ["hinges", "mesh", "phase.at", "resultStep", ...PAIRING, ...MODEL],
    uses: ["positions", "held.step", "drawn", "theme"],
    viewport: [],
    cursor: [STEP, "resultStep", "positions", "held.step"],
    make: () => new HingesLayer(),
    sync: (l, s, x, c) => {
      l.setTheme(x.theme);
      l.sync(s, c.blobs, x.positions, x.held.step, x.drawn);
    },
  }),
  supports: spec({
    label: "supports",
    card: "setSupports",
    reads: ["supports", "mesh", "phase.at", "stage", "results", "definitions", "ndm", "neutralLoads", "sequence"],
    uses: ["positions", "theme"],
    viewport: [],
    cursor: [STEP, "positions"],
    make: () => new SupportsLayer(),
    sync: (l, s, x, c) => {
      l.setTheme(x.theme);
      l.sync(s, c.blobs, x.positions);
    },
  }),
  entities: spec({
    label: "cuts, storeys and point sets",
    card: null,
    reads: ["user", "mesh", "phase.at"],
    uses: ["theme"],
    viewport: [],
    cursor: [STEP],
    make: () => new EntitiesLayer(),
    sync: (l, s, x, c) => {
      l.setTheme(x.theme);
      l.sync(s, c.blobs);
    },
  }),
  gauss: spec({
    label: "Gauss points",
    card: "setGaussPoints",
    reads: ["gaussPoints.on", "gaussPoints.size", "phase.at", "mesh", ...PAIRING, ...MODEL, "sequence"],
    uses: ["drawn", "points", "held.stations", "theme"],
    viewport: [],
    cursor: [STEP, "points", "held.stations"],
    make: () => new GaussLayer(),
    sync: (l, s, x, c) => l.sync(s, c.blobs, x, x.theme, (m) => c.report({ type: "gaussMeasured", ...m })),
  }),
  caps: spec({
    label: "section caps",
    card: null,
    // The contour the caps colour by (`contourView`): every column it can show (a user result, a combination, a
    // variants difference or compare user result) is read on its own branch.
    reads: ["mesh", "phase.at", "contour", "deform.on", "deform.scale", "deform.ghost", "deform.measured", "resultStep", "visibility.colourBy", "visibility.hidden", "visibility.opacity", "ndm", "variants", "user", "userResult", "combination", ...PAIRING, ...MODEL, "selection.decls", "selection.nodes", "artifacts.results.stale", "artifacts.results.reading"],
    uses: ["planes", "drawn", "points", "positions", "held.step", "held.combination", "held.userResult", "held.difference", "theme"],
    viewport: ["dragging"],
    cursor: [STEP, "resultStep", "deform.scale", "deform.measured", "points", "positions", "held.step"],
    make: () => new CapLayer(),
    sync: (l, s, x, c) => l.sync(s, c.blobs, x, c.dragging),
  }),
  // ADR 0145 S8a: the reference ghost (renderer/ghost.ts). Its switch is a control of the deformed shape's legend row, not
  // a card of its own. Built from the drawn set and the switches that change what the viewport draws; a step, a scale
  // or the deformed shape switched only shows or hides it.
  ghost: spec({
    label: "reference ghost",
    card: null,
    reads: ["mesh", "deform.ghost", "phase.at.kind", "visibility.edges", "visibility.opacity", "visibility.extrudeFrames", "visibility.showOffsets"],
    uses: ["drawn", "positions", "theme"],
    viewport: [],
    cursor: ["positions"],
    make: () => new GhostLayer(),
    sync: (l, s, x, c) => l.sync(s, c.blobs, x),
  }),
  // ADR 0145 S8b: the node markers (renderer/nodeLayer.ts). Built while on from the drawn set; a step, a scale or the
  // deformed shape switched moves them in place, the size resizes them, the switch shows them.
  nodes: spec({
    label: "node markers",
    card: "setNodes",
    reads: ["nodes.on", "nodes.size", "mesh", "phase.at.kind"],
    uses: ["drawn", "positions", "theme"],
    viewport: [],
    cursor: ["positions"],
    make: () => new NodesLayer(),
    sync: (l, s, x, c) => l.sync(s, c.blobs, x),
  }),
  // ADR 0145 S8a: the markers of the drawn nodes with no displacement at the step shown (renderer/ghost.ts).
  missingMarkers: spec({
    label: "markers of nodes with no displacement",
    card: "setMissingMarkers",
    reads: ["mesh", "phase.at.kind", "deform.markers"],
    uses: ["drawn", "positions", "theme"],
    viewport: [],
    cursor: ["positions"],
    make: () => new MissingMarkersLayer(),
    sync: (l, s, x, c) => l.sync(s, c.blobs, x),
  }),
};

type Specs = Readonly<Record<string, LayerSpec>>;
/** The layers a set of specs makes, by name. */
type LayersOf<S extends Specs> = { readonly [K in keyof S]: ReturnType<S[K]["make"]> };
/** The viewport's layers, by name (`viewport.hinges`). */
export type Layers = LayersOf<typeof LAYER_SPECS>;

/** The sub-paths of a structure read that are cursor reads, as a tree: a key mapped to null is masked out whole. */
type Mask = ReadonlyMap<string, Mask | null>;

function maskOf(paths: readonly string[]): Mask {
  const root = new Map<string, Map<string, unknown> | null>();
  for (const p of paths) {
    const keys = p.split(".");
    let at = root;
    keys.forEach((k, i) => {
      if (i === keys.length - 1) at.set(k, null);
      else {
        let next = at.get(k);
        if (next === null) return; // a shorter mask already covers it
        if (next === undefined) at.set(k, (next = new Map()));
        at = next as Map<string, Map<string, unknown> | null>;
      }
    });
  }
  return root as unknown as Mask;
}

/** `a` and `b` are the same but for what `mask` masks: compared by identity, descending only along the mask's paths. */
function sameBut(a: unknown, b: unknown, mask: Mask): boolean {
  if (a === b) return true;
  if (mask.size === 0 || a === null || b === null || typeof a !== "object" || typeof b !== "object") return false;
  const ra = a as Record<string, unknown>, rb = b as Record<string, unknown>;
  const ka = Object.keys(ra);
  if (ka.length !== Object.keys(rb).length) return false;
  for (const k of ka) {
    if (!(k in rb)) return false;
    const sub = mask.get(k);
    if (sub === null) continue;
    if (sub === undefined ? ra[k] !== rb[k] : !sameBut(ra[k], rb[k], sub)) return false;
  }
  return true;
}

/**
 * One declared read, compiled once: where it reads (the store, SceneInputs or the viewport's inputs), its path's keys,
 * and whether it is a cursor read; a structure read with cursor reads under it carries their mask.
 */
interface Read {
  readonly from: "state" | "scene" | "viewport";
  readonly keys: readonly string[];
  readonly cursor: boolean;
  readonly mask: Mask | null;
}

/** `spec`'s reads compiled, in declaration order; a cursor entry that is neither a declared read nor under one is refused, naming it. */
function readsOf(name: string, spec: LayerSpec): Read[] {
  const under = (c: string, p: string) => c === p || c.startsWith(`${p}.`);
  const stray = spec.cursor.filter((c) => ![...spec.reads, ...spec.uses].some((p) => under(c, p)));
  if (stray.length) throw new Error(`LayerSet: ${name}'s cursor names ${stray.join(", ")}, which its reads and uses do not declare`);
  const structure = spec.cursor.filter((c) => !CURSORS.has(c));
  if (structure.length) throw new Error(`LayerSet: ${name}'s cursor names ${structure.join(", ")}, which is not a cursor read (the step and its data, the deformed positions, the deform scale): a change there builds`);
  const compile = (from: Read["from"], paths: readonly string[]): Read[] =>
    paths.flatMap((p): Read[] => {
      const cursor = spec.cursor.includes(p);
      const below = spec.cursor.filter((c) => c.startsWith(`${p}.`));
      const whole: Read = { from, keys: p.split("."), cursor, mask: cursor || !below.length ? null : maskOf(below.map((c) => c.slice(p.length + 1))) };
      // A cursor read under a structure read is read on its own too, so its own change is seen as a cursor change.
      return [whole, ...(cursor ? [] : below.map((c): Read => ({ from, keys: c.split("."), cursor: true, mask: null })))];
    });
  return [...compile("state", spec.reads), ...compile("scene", spec.uses), ...spec.viewport.map((k): Read => ({ from: "viewport", keys: [k], cursor: false, mask: null }))];
}

function valueAt(r: Read, s: State, x: SceneInputs, v: ViewportInputs): unknown {
  let o: unknown = r.from === "state" ? s : r.from === "scene" ? x : v;
  for (const k of r.keys) {
    if (o === null || typeof o !== "object") return undefined;
    o = (o as Record<string, unknown>)[k];
  }
  return o;
}

/** How the registry synced a layer: built (a structure read was replaced, or it never synced), or updated in place. */
type SyncKind = "build" | "update";

/** One viewport's layers: made once, synced on their declared reads, disposed together. */
/** Whether the step shown, or its displacement while the deformed shape shows, is still to come (a failed read is not). */
export function awaitsStep(s: State, held: Pick<SceneInputs["held"], "step" | "displacement">): boolean {
  const at = s.phase?.at;
  if (!s.mesh || at?.kind !== "results" || !s.results?.stages[at.stage] || s.artifacts.results?.status !== "ready") return false;
  const isShown = (r: { stage: number; step: number } | null) => r?.stage === at.stage && r.step === at.step;
  if (s.resultStep?.status === "failed" && isShown(s.resultStep)) return false;
  if (!isShown(held.step)) return true;
  const d = deformView(s);
  return d.state === "loading" || ((d.state === "ready" || d.state === "partial") && held.displacement?.key !== d.keys.disp);
}

export class LayerSet<S extends Specs = typeof LAYER_SPECS> {
  readonly specs: S;
  readonly layers: LayersOf<S>;
  /** How many times each layer was built and updated since it was made (O7 reads the counts per gesture). */
  readonly tally: { readonly [K in keyof S]: Record<SyncKind, number> };
  private readonly reads: { readonly [K in keyof S]: readonly Read[] };
  /** each layer's key at its last sync: the value at each of its reads */
  private readonly keys = new Map<keyof S, readonly unknown[]>();
  /** what the last sync of each layer that is failing threw */
  private readonly failing = new Map<keyof S, LayerFailure>();
  private readonly failed: (label: string, err: unknown) => void;
  private last: [State, SceneInputs, LayerContext] | null = null;

  /** `failed` hears each throw, once the layer is hidden; a set given none throws it, so it stops who synced. */
  constructor(specs: S, failed: (label: string, err: unknown) => void = (_, err) => { throw err; }) {
    this.specs = specs;
    this.failed = failed;
    this.reads = Object.fromEntries(Object.entries(specs).map(([name, s]) => [name, readsOf(name, s)])) as unknown as { [K in keyof S]: readonly Read[] };
    this.layers = Object.fromEntries(Object.entries(specs).map(([name, s]) => [name, s.make()])) as unknown as LayersOf<S>;
    this.tally = Object.fromEntries(Object.keys(specs).map((name) => [name, { build: 0, update: 0 }])) as unknown as { [K in keyof S]: Record<SyncKind, number> };
  }

  /** The roots, in the registry's order. */
  roots(): THREE.Object3D[] {
    return Object.values(this.layers).map((l) => (l as Drawing).root);
  }

  /** The layers that are not drawn because their last sync threw, in the registry's order. */
  get failures(): readonly LayerFailure[] {
    return Object.keys(this.specs).flatMap((name) => this.failing.get(name) ?? []);
  }

  /**
   * Sync every layer whose declared reads were replaced since its last sync: a build when a structure read was (or on
   * its first sync), an update in place when only cursor reads were. A layer that throws is hidden, and built again when
   * one of its reads is replaced; the ones after it are built again with it, as they draw in the order they were built.
   * Not while the step's data is on its way: a layer then keeps what it shows or draws nothing, so the one that failed
   * would pass for drawn, and one built again would have nothing to keep.
   */
  sync(s: State, x: SceneInputs, c: LayerContext): void {
    this.last = [s, x, c];
    const retry = this.failing.size > 0 && !awaitsStep(s, x.held);
    let recovered = false;
    for (const [name, spec] of Object.entries(this.specs) as [keyof S, LayerSpec][]) {
      const failing = this.failing.has(name);
      if (failing && !retry) continue;
      const reads = this.reads[name];
      const was = this.keys.get(name);
      const key = new Array<unknown>(reads.length);
      let build = !was, update = false;
      for (let i = 0; i < reads.length; i++) {
        const r = reads[i]!, v = valueAt(r, s, x, c);
        key[i] = v;
        if (!was || v === was[i]) continue;
        // A structure read replaced builds, unless all that differs under it is its cursor reads: those are read on
        // their own, and decide the update.
        if (r.cursor) update = true;
        else if (!r.mask || !sameBut(was[i], v, r.mask)) build = true;
      }
      const changed = build || update;
      const again = failing ? changed : recovered;
      if (!changed && !again) continue;
      this.keys.set(name, key);
      try {
        if (again) this.forget(name, s, x, c);
        spec.sync(this.layers[name] as Drawing, s, x, c);
      } catch (err) {
        this.fail(name, err, s, x, c);
        continue;
      }
      this.tally[name][build || again ? "build" : "update"]++;
      if (failing) {
        this.failing.delete(name);
        recovered = true;
      }
    }
  }

  /** Run what a layer draws outside its sync (the line diagram on a camera move): a throw fails the layer as its sync's would. */
  guard(name: keyof S, draw: () => void): void {
    try {
      draw();
    } catch (err) {
      if (!this.last) throw err;
      this.fail(name, err, ...this.last);
    }
  }

  /** Make a layer drop all it holds, its own keys too (a throw may have left them ahead of what it drew): the sync of a closed model. */
  private forget(name: keyof S, s: State, x: SceneInputs, c: LayerContext): void {
    this.specs[name]!.sync(this.layers[name] as Drawing, { ...s, mesh: null }, { ...x, drawn: null, positions: null, points: null, shades: null }, { ...c, report: () => {} });
  }

  private fail(name: keyof S, err: unknown, s: State, x: SceneInputs, c: LayerContext): void {
    const { label } = this.specs[name]!;
    this.failing.set(name, { layer: label, why: err instanceof Error ? err.message : String(err) });
    try {
      this.forget(name, s, x, c);
    } catch {
      // Hidden below all the same, and forgotten before its next sync.
    }
    (this.layers[name] as Drawing).root.visible = false;
    this.failed(label, err);
  }

  dispose(): void {
    for (const l of Object.values(this.layers)) (l as Drawing).dispose();
  }
}
