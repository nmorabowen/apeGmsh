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
//   objects viewport.ts still draws itself (surfaces, lines, edges, slab, frames, nodes, ghost, markers: ADR 0145 S8).
//   Every material in the scene is cut by the section planes in `SectionClip.beforeRender`, so no layer is told them.

import type * as THREE from "three";
import type { BlobStore } from "../../state/blobs.ts";
import type { Event, State } from "../../state/types.ts";
import { CapLayer } from "../caps.ts";
import { CracksLayer } from "../cracks.ts";
import { EntitiesLayer } from "../entities.ts";
import { GaussLayer } from "../gauss.ts";
import { HingesLayer } from "../hinges.ts";
import { LineDiagramLayer } from "../lineDiagram.ts";
import { LoadsLayer, PrincipalLayer, ReactionsLayer, SupportsLayer, VectorsLayer } from "../loads.ts";
import type { SceneInputs } from "../sceneInputs.ts";
import { SpringsLayer } from "../springs.ts";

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
   * neither a declared path nor under one.
   */
  readonly cursor: readonly (StatePath | ScenePath)[];
  make(): L;
  /** Follow `s`, `x` and `c`, reading only what the spec declares; true when the drawing changed. */
  sync(layer: L, s: State, x: SceneInputs, c: LayerContext): boolean;
}

const spec = <L extends Drawing>(s: LayerSpec<L>): LayerSpec<L> => s;

/** The arrow cards' units: the step's values are drawn in the contour's units. */
const UNITS = ["contour.sourceUnits", "contour.targetUnits", "contour.declaredUnits"] as const;
/** Whether the results file pairs with the model (state/selectors `resultsPairing`): its lineage against the model's. */
const PAIRING = ["artifacts.model", "lineage", "results"] as const;
/** The model's declarations and program (the joins of the step's rows to the elements, the load patterns, the BCs). */
const MODEL = ["decls", "blocks", "definitions"] as const;
/**
 * The step within the results stage: what a scrub moves of `phase.at` (its kind and stage stay structure). The layers
 * read `phase.at`, never the axis, which a step change replaces with an equal array.
 */
const STEP = "phase.at.step";

/** The registry: every layer the viewport syncs from the store, in the order they are added to the scene and synced. */
export const LAYER_SPECS = {
  lineDiagram: spec({
    card: "setLineDiagram",
    reads: ["lineDiagram", "mesh", "phase.at", ...PAIRING, "decls", "definitions", "sequence", "selection.decls", "deform", "hover", "contour.reads", "contour.source", "ndm", "variants.difference", "variants.shown", "visibility.colourBy", "visibility.hidden"],
    uses: ["held.lineDiagram", "drawn", "positions", "theme"],
    viewport: [],
    cursor: [STEP, "lineDiagram.stepRange", "lineDiagram.drawnBeams", "lineDiagram.chains", "lineDiagram.notice", "deform", "held.lineDiagram", "positions"],
    make: () => new LineDiagramLayer(),
    sync: (l, s, x, c) => l.sync(s, c.blobs, x),
  }),
  loads: spec({
    card: "setLoads",
    reads: ["loads", "mesh", "phase.at", "stage", ...UNITS, ...PAIRING, ...MODEL, "ndm", "neutralLoads", "sequence", "stageElements"],
    uses: ["drawn", "positions", "points", "theme"],
    viewport: [],
    cursor: [STEP, "positions", "points"],
    make: () => new LoadsLayer(),
    sync: (l, s, x, c) => {
      l.setTheme(x.theme);
      return l.sync(s, c.blobs, x);
    },
  }),
  reactions: spec({
    card: "setReactions",
    reads: ["reactions", "mesh", "phase.at", "results", "resultStep", ...UNITS, "definitions", "neutralLoads"],
    uses: ["positions", "held.step", "theme"],
    viewport: [],
    cursor: [STEP, "resultStep", "positions", "held.step"],
    make: () => new ReactionsLayer(),
    sync: (l, s, x, c) => {
      l.setTheme(x.theme);
      return l.sync(s, c.blobs, x.positions, x.held.step);
    },
  }),
  vectors: spec({
    card: "setVectors",
    reads: ["vectors", "mesh", "phase.at", "results", "resultStep"],
    uses: ["positions", "held.step", "theme"],
    viewport: [],
    cursor: [STEP, "resultStep", "positions", "held.step"],
    make: () => new VectorsLayer(),
    sync: (l, s, x, c) => {
      l.setTheme(x.theme);
      return l.sync(s, c.blobs, x.positions, x.held.step);
    },
  }),
  principal: spec({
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
    card: "setCracks",
    reads: ["cracks", "mesh", "phase.at", "results", "resultStep", "decls", "blocks"],
    uses: ["drawn", "points", "held.step"],
    viewport: [],
    cursor: [STEP, "resultStep", "points", "held.step"],
    make: () => new CracksLayer(),
    sync: (l, s, x, c) => l.sync(s, c.blobs, x),
  }),
  springs: spec({
    card: "setSprings",
    reads: ["springs", "mesh", "phase.at", "resultStep", ...UNITS, ...PAIRING, "decls", "definitions"],
    uses: ["drawn", "positions", "held.step", "theme"],
    viewport: [],
    cursor: [STEP, "resultStep", "positions", "held.step"],
    make: () => new SpringsLayer(),
    sync: (l, s, x, c) => {
      l.setTheme(x.theme);
      const changed = l.sync(s, c.blobs, x);
      // The card says how many springs no element could be found for (drawn anyway).
      const unjoined = l.unjoined;
      if (unjoined !== s.springs.unjoined) c.report({ type: "setSprings", unjoined }, (now) => now.springs.unjoined !== unjoined);
      return changed;
    },
  }),
  hinges: spec({
    card: "setHinges",
    reads: ["hinges", "mesh", "phase.at", "resultStep", ...PAIRING, ...MODEL],
    uses: ["positions", "held.step", "drawn", "theme"],
    viewport: [],
    cursor: [STEP, "resultStep", "positions", "held.step"],
    make: () => new HingesLayer(),
    sync: (l, s, x, c) => {
      l.setTheme(x.theme);
      return l.sync(s, c.blobs, x.positions, x.held.step, x.drawn);
    },
  }),
  supports: spec({
    card: "setSupports",
    reads: ["supports", "mesh", "phase.at", "stage", "results", "definitions", "ndm", "neutralLoads", "sequence"],
    uses: ["positions", "theme"],
    viewport: [],
    cursor: [STEP, "positions"],
    make: () => new SupportsLayer(),
    sync: (l, s, x, c) => {
      l.setTheme(x.theme);
      return l.sync(s, c.blobs, x.positions);
    },
  }),
  entities: spec({
    card: null,
    reads: ["user", "mesh", "phase.at"],
    uses: ["theme"],
    viewport: [],
    cursor: [STEP],
    make: () => new EntitiesLayer(),
    sync: (l, s, x, c) => {
      l.setTheme(x.theme);
      return l.sync(s, c.blobs);
    },
  }),
  gauss: spec({
    card: "setGaussPoints",
    reads: ["gaussPoints", "phase.at", "mesh", ...PAIRING, ...MODEL, "sequence"],
    uses: ["drawn", "points", "held.stations", "theme"],
    viewport: [],
    cursor: [STEP, "points", "held.stations"],
    make: () => new GaussLayer(),
    sync: (l, s, x, c) => l.sync(s, c.blobs, x, x.theme, (m) => c.report({ type: "gaussMeasured", ...m })),
  }),
  caps: spec({
    card: null,
    // The contour the caps colour by (`contourView`): every column it can show (a user result, a combination, a
    // variants difference or compare user result) is read on its own branch.
    reads: ["mesh", "phase.at", "contour", "deform", "visibility.colourBy", "visibility.hidden", "visibility.opacity", "ndm", "variants", "user", "userResult", "combination", ...PAIRING, ...MODEL],
    uses: ["planes", "drawn", "points", "positions", "held.step", "held.combination", "held.userResult", "held.difference", "theme"],
    viewport: ["dragging"],
    cursor: [STEP, "deform", "points", "positions", "held.step"],
    make: () => new CapLayer(),
    sync: (l, s, x, c) => l.sync(s, c.blobs, x, c.dragging),
  }),
};

type Specs = Readonly<Record<string, LayerSpec>>;
/** The layers a set of specs makes, by name. */
type LayersOf<S extends Specs> = { readonly [K in keyof S]: ReturnType<S[K]["make"]> };
/** The viewport's layers, by name (`viewport.hinges`). */
export type Layers = LayersOf<typeof LAYER_SPECS>;

/** The value at a dotted path; undefined past a missing step. */
function readPath(root: unknown, path: string): unknown {
  let v: unknown = root;
  for (const k of path.split(".")) {
    if (v === null || typeof v !== "object") return undefined;
    v = (v as Record<string, unknown>)[k];
  }
  return v;
}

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

/** A structure read: its path, and the cursor sub-paths its comparison leaves out (empty: compared by identity). */
interface Structure {
  readonly path: string;
  readonly mask: Mask;
}

/** A spec's declared reads, split: the structure reads (a change builds) and the cursor reads (a change updates in place). */
interface Split {
  readonly structure: { readonly state: readonly Structure[]; readonly scene: readonly Structure[]; readonly viewport: readonly (keyof ViewportInputs)[] };
  readonly cursor: { readonly state: readonly string[]; readonly scene: readonly string[] };
}

/** `spec`'s reads split by its `cursor`; a cursor entry that is neither a declared read nor under one is refused, naming it. */
function splitOf(name: string, spec: LayerSpec): Split {
  const under = (c: string, p: string) => c === p || c.startsWith(`${p}.`);
  const declared = (paths: readonly string[]) => spec.cursor.filter((c) => paths.some((p) => under(c, p)));
  const state = declared(spec.reads), scene = declared(spec.uses);
  const stray = spec.cursor.filter((c) => !state.includes(c) && !scene.includes(c));
  if (stray.length) throw new Error(`LayerSet: ${name}'s cursor names ${stray.join(", ")}, which its reads and uses do not declare`);
  const structure = (paths: readonly string[]): Structure[] =>
    paths
      .filter((p) => !spec.cursor.includes(p))
      .map((p) => ({ path: p, mask: maskOf(spec.cursor.filter((c) => c.startsWith(`${p}.`)).map((c) => c.slice(p.length + 1))) }));
  return { structure: { state: structure(spec.reads), scene: structure(spec.uses), viewport: spec.viewport }, cursor: { state, scene } };
}

/** A layer's key at a sync: the value at each structure read (compared under its mask) and at each cursor read. */
interface Key {
  readonly structure: readonly unknown[];
  readonly cursor: readonly unknown[];
}

function keyOf(split: Split, s: State, x: SceneInputs, v: ViewportInputs): Key {
  return {
    structure: [...split.structure.state.map((r) => readPath(s, r.path)), ...split.structure.scene.map((r) => readPath(x, r.path)), ...split.structure.viewport.map((k) => v[k])],
    cursor: [...split.cursor.state.map((p) => readPath(s, p)), ...split.cursor.scene.map((p) => readPath(x, p))],
  };
}

/** The structure reads of `split` are the same in `a` and `b`, each but for its cursor sub-paths. */
function sameStructure(split: Split, a: readonly unknown[], b: readonly unknown[]): boolean {
  const masks = [...split.structure.state, ...split.structure.scene].map((r) => r.mask);
  return a.length === b.length && a.every((v, i) => (i < masks.length ? sameBut(v, b[i], masks[i]!) : v === b[i]));
}

const sameKey = (a: readonly unknown[], b: readonly unknown[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);

/** How the registry synced a layer: built (a structure read was replaced, or it never synced), or updated in place. */
export type SyncKind = "build" | "update";

/** One viewport's layers: made once, synced on their declared reads, disposed together. */
export class LayerSet<S extends Specs = typeof LAYER_SPECS> {
  readonly specs: S;
  readonly layers: LayersOf<S>;
  /** How many times each layer was built and updated since it was made (O7 reads the counts per gesture). */
  readonly tally: { readonly [K in keyof S]: Record<SyncKind, number> };
  private readonly splits: { readonly [K in keyof S]: Split };
  /** each layer's key at its last sync */
  private readonly keys = new Map<keyof S, Key>();

  constructor(specs: S) {
    this.specs = specs;
    this.splits = Object.fromEntries(Object.entries(specs).map(([name, s]) => [name, splitOf(name, s)])) as unknown as { [K in keyof S]: Split };
    this.layers = Object.fromEntries(Object.entries(specs).map(([name, s]) => [name, s.make()])) as unknown as LayersOf<S>;
    this.tally = Object.fromEntries(Object.keys(specs).map((name) => [name, { build: 0, update: 0 }])) as unknown as { [K in keyof S]: Record<SyncKind, number> };
  }

  /** The roots, in the registry's order. */
  roots(): THREE.Object3D[] {
    return Object.values(this.layers).map((l) => (l as Drawing).root);
  }

  /**
   * Sync every layer whose declared reads were replaced since its last sync: a build when a structure read was (or on
   * its first sync), an update in place when only cursor reads were. True when a drawing changed.
   */
  sync(s: State, x: SceneInputs, c: LayerContext): boolean {
    let changed = false;
    for (const [name, spec] of Object.entries(this.specs) as [keyof S, LayerSpec][]) {
      const key = keyOf(this.splits[name], s, x, c);
      const was = this.keys.get(name);
      const split = this.splits[name];
      const kind: SyncKind | null = !was || !sameStructure(split, was.structure, key.structure) ? "build" : !sameKey(was.cursor, key.cursor) ? "update" : null;
      if (kind === null) continue;
      // Kept once the sync returns: a sync that threw runs again on the next pass, as it would have unkeyed.
      if (spec.sync(this.layers[name] as Drawing, s, x, c)) changed = true;
      this.keys.set(name, key);
      this.tally[name][kind]++;
    }
    return changed;
  }

  dispose(): void {
    for (const l of Object.values(this.layers)) (l as Drawing).dispose();
  }
}
