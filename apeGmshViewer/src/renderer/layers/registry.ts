// ADR 0145 D2 and D3 (S6): the layer registry. Every layer the viewport syncs from the store is declared here once, as
// a `LayerSpec`: what it draws, the store paths and SceneInputs fields it reads (as data, never a function), and how
// it is made and synced. The viewport makes, adds, syncs and disposes its layers through `LayerSet`, and nothing else:
// a theme, a section plane or a new step is state a layer reads, not an event forwarded to it.
//
// - The registry keys each layer on its declared reads: the value at each store path, SceneInputs path and viewport
//   input, compared with `===` (state/memo.ts's rule). A sync runs only when one of them was replaced, so a read the
//   spec does not declare is a stale layer. test/contract/layerReads.test.ts (O4) syncs every registered layer
//   through recording proxies and fails on a read it does not declare, and on a declaration it never reads.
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

/** The registry: every layer the viewport syncs from the store, in the order they are added to the scene and synced. */
export const LAYER_SPECS = {
  lineDiagram: spec({
    card: "setLineDiagram",
    reads: ["lineDiagram", "mesh", "phase", ...PAIRING, "decls", "definitions", "sequence", "selection.decls", "deform", "hover", "contour.reads", "contour.source", "ndm", "variants.difference", "variants.shown", "visibility.colourBy", "visibility.hidden"],
    uses: ["held.lineDiagram", "drawn", "positions", "theme"],
    viewport: [],
    make: () => new LineDiagramLayer(),
    sync: (l, s, x, c) => l.sync(s, c.blobs, x),
  }),
  loads: spec({
    card: "setLoads",
    reads: ["loads", "mesh", "phase", "stage", ...UNITS, ...PAIRING, ...MODEL, "ndm", "neutralLoads", "sequence", "stageElements"],
    uses: ["drawn", "positions", "points", "theme"],
    viewport: [],
    make: () => new LoadsLayer(),
    sync: (l, s, x, c) => {
      l.setTheme(x.theme);
      return l.sync(s, c.blobs, x);
    },
  }),
  reactions: spec({
    card: "setReactions",
    reads: ["reactions", "mesh", "phase", "results", "resultStep", ...UNITS, "definitions", "neutralLoads"],
    uses: ["positions", "held.step", "theme"],
    viewport: [],
    make: () => new ReactionsLayer(),
    sync: (l, s, x, c) => {
      l.setTheme(x.theme);
      return l.sync(s, c.blobs, x.positions, x.held.step);
    },
  }),
  vectors: spec({
    card: "setVectors",
    reads: ["vectors", "mesh", "phase", "results", "resultStep"],
    uses: ["positions", "held.step", "theme"],
    viewport: [],
    make: () => new VectorsLayer(),
    sync: (l, s, x, c) => {
      l.setTheme(x.theme);
      return l.sync(s, c.blobs, x.positions, x.held.step);
    },
  }),
  principal: spec({
    card: "setPrincipal",
    reads: ["principal", "mesh", "phase", "results", "resultStep", "decls", "blocks"],
    uses: ["drawn", "positions", "points", "held.step"],
    viewport: [],
    make: () => new PrincipalLayer(),
    // Coloured by its own colormap: the theme draws nothing of it.
    sync: (l, s, x, c) => l.sync(s, c.blobs, x),
  }),
  cracks: spec({
    card: "setCracks",
    reads: ["cracks", "mesh", "phase", "results", "resultStep", "decls", "blocks"],
    uses: ["drawn", "points", "held.step"],
    viewport: [],
    make: () => new CracksLayer(),
    sync: (l, s, x, c) => l.sync(s, c.blobs, x),
  }),
  springs: spec({
    card: "setSprings",
    reads: ["springs", "mesh", "phase", "resultStep", ...UNITS, ...PAIRING, "decls", "definitions"],
    uses: ["drawn", "positions", "held.step", "theme"],
    viewport: [],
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
    reads: ["hinges", "mesh", "phase", "resultStep", ...PAIRING, ...MODEL],
    uses: ["positions", "held.step", "drawn", "theme"],
    viewport: [],
    make: () => new HingesLayer(),
    sync: (l, s, x, c) => {
      l.setTheme(x.theme);
      return l.sync(s, c.blobs, x.positions, x.held.step, x.drawn);
    },
  }),
  supports: spec({
    card: "setSupports",
    reads: ["supports", "mesh", "phase", "stage", "results", "definitions", "ndm", "neutralLoads", "sequence"],
    uses: ["positions", "theme"],
    viewport: [],
    make: () => new SupportsLayer(),
    sync: (l, s, x, c) => {
      l.setTheme(x.theme);
      return l.sync(s, c.blobs, x.positions);
    },
  }),
  entities: spec({
    card: null,
    reads: ["user", "mesh", "phase"],
    uses: ["theme"],
    viewport: [],
    make: () => new EntitiesLayer(),
    sync: (l, s, x, c) => {
      l.setTheme(x.theme);
      return l.sync(s, c.blobs);
    },
  }),
  gauss: spec({
    card: "setGaussPoints",
    reads: ["gaussPoints", "phase", "mesh", ...PAIRING, ...MODEL, "sequence"],
    uses: ["drawn", "points", "held.stations", "theme"],
    viewport: [],
    make: () => new GaussLayer(),
    sync: (l, s, x, c) => l.sync(s, c.blobs, x, x.theme, (m) => c.report({ type: "gaussMeasured", ...m })),
  }),
  caps: spec({
    card: null,
    // The contour the caps colour by (`contourView`): every column it can show (a user result, a combination, a
    // variants difference or compare user result) is read on its own branch.
    reads: ["mesh", "phase", "contour", "deform", "visibility.colourBy", "visibility.hidden", "visibility.opacity", "ndm", "variants", "user", "userResult", "combination", ...PAIRING, ...MODEL],
    uses: ["planes", "drawn", "points", "positions", "held.step", "held.combination", "held.userResult", "held.difference", "theme"],
    viewport: ["dragging"],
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

/** A spec's key: the value at each declared read, in declaration order. */
function keyOf(spec: LayerSpec, s: State, x: SceneInputs, v: ViewportInputs): unknown[] {
  return [...spec.reads.map((p) => readPath(s, p)), ...spec.uses.map((p) => readPath(x, p)), ...spec.viewport.map((k) => v[k])];
}

const sameKey = (a: readonly unknown[], b: readonly unknown[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);

/** One viewport's layers: made once, synced on their declared reads, disposed together. */
export class LayerSet<S extends Specs = typeof LAYER_SPECS> {
  readonly specs: S;
  readonly layers: LayersOf<S>;
  /** each layer's key at its last sync */
  private readonly keys = new Map<keyof S, readonly unknown[]>();

  constructor(specs: S) {
    this.specs = specs;
    this.layers = Object.fromEntries(Object.entries(specs).map(([name, s]) => [name, s.make()])) as unknown as LayersOf<S>;
  }

  /** The roots, in the registry's order. */
  roots(): THREE.Object3D[] {
    return Object.values(this.layers).map((l) => (l as Drawing).root);
  }

  /** Sync every layer whose declared reads were replaced since its last sync; true when a drawing changed. */
  sync(s: State, x: SceneInputs, c: LayerContext): boolean {
    let changed = false;
    for (const [name, spec] of Object.entries(this.specs) as [keyof S, LayerSpec][]) {
      const key = keyOf(spec, s, x, c);
      const was = this.keys.get(name);
      if (was && sameKey(was, key)) continue;
      // Kept once the sync returns: a sync that threw runs again on the next pass, as it would have unkeyed.
      if (spec.sync(this.layers[name] as Drawing, s, x, c)) changed = true;
      this.keys.set(name, key);
    }
    return changed;
  }

  dispose(): void {
    for (const l of Object.values(this.layers)) (l as Drawing).dispose();
  }
}
