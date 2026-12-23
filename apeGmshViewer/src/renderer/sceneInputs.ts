// ADR 0145 D1: one `SceneInputs` per viewport. Once per state change the viewport derives it here and hands its
// fields to everything that draws or picks; nothing else computes them. Each field is an immutable object, replaced
// when what it is computed from changes and kept (the same object) otherwise, so its identity is its version: a
// consumer that drew from field F redraws iff F !== the F it drew from. Over-invalidation (a new object with an equal
// value) is allowed; a missed replacement is not. A second 3-D view derives its own.
//
// The kernels that compute the fields live in src/state/kernels/, and their importers are pinned
// (.dependency-cruiser.cjs `kernel-importers`): a layer that wants the drawn element set or the deformed positions
// reads them here, never from a derivation of its own (#3403: the hinge markers filtered the hidden list their own
// way and kept markers on hidden groups).

import type { DisplacementData } from "../effects.ts";
import type { LadrunoLineStationStep } from "../reader/ladruno.ts";
import type { BlobStore } from "../state/blobs.ts";
import { layoutSlots, placeGauss, slotDisplacements, type GaussLayout, type StationPoints } from "../state/gaussPoints.ts";
import { movedNodes } from "../state/kernels/deform.ts";
import { edgeMask, elementMaskOf, sameDrawn, shownRuleOf, visibleMaps, type Drawn } from "../state/kernels/visible.ts";
import type { ShownRule } from "../state/shownRule.ts";
import { contourView, inactiveElements } from "../state/selectors.ts";
import type { CameraPose, ClipState, DeclPath, MeshInfo, State } from "../state/types.ts";
import type { ThemeMode } from "../theme/tokens.ts";
import {
  combinationColours,
  contourColours,
  contourShownKey,
  differenceColours,
  elementColours,
  noDataShades,
  userResultColours,
  type CombinationColumnOf,
  type ContourShades,
  type DifferenceColumnOf,
  type HeldColumns,
  type StepValues,
  type UserResultColumnOf,
} from "./contour.ts";
import { basePositions, type FullPositions } from "./deform.ts";
import { positionsFor } from "./positions.ts";

/** The drawn primitives (renderer maps) and the elements they belong to: what the mesh draws after the hidden set, isolation and element activity. */
export interface SceneDrawn extends Drawn {
  /** every element at least one drawn line or triangle belongs to (an element with no primitive is never drawn) */
  readonly elements: ReadonlySet<DeclPath>;
  /**
   * The one rule of "is this element shown" (hidden set, stage activation, the step's element activity), for a layer
   * that places glyphs on elements: it also judges the elements that draw no primitive (a solid's interior elements
   * carry Gauss points). A new object only when it shows other elements.
   */
  readonly shown: ShownRule;
}

/**
 * Where a layer's own points (Gauss points, beam stations, crack-line vertices: a layout and its undeformed positions)
 * are as drawn: the layout's weights over the displacement `positions` was deformed by. Replaced with `positions`, so
 * a layer keys its placement on this object's identity.
 */
export interface ScenePoints {
  /** the positions these points follow */
  readonly positions: FullPositions;
  /** what placing a layout looked up and a step does not change: the next step's points take it over */
  readonly slots: Slots;
  /** `base` moved by the displacement and scale of `positions`, or `base` itself on the undeformed shape; cached per layout, never mutated */
  place(layout: GaussLayout, base: Float32Array): Float32Array;
  /** `place` written into `out`, a buffer of the layer's own, for the points of `pick` in its order (all when absent). Nothing is kept of it. */
  placeInto(layout: GaussLayout, base: Float32Array, out: Float32Array, pick?: Int32Array): void;
  /**
   * A node table (`ids`, and `xyz` 3 per node) as drawn: each node at x + s u of the displacement `positions` was drawn
   * with, a node with none where it is; `xyz` itself on the undeformed shape. Cached per table, never mutated: the caps'
   * cut meets nodes no drawn face carries (a solid's interior), so they are placed here and not from the step's rows.
   */
  nodes(ids: Float64Array, xyz: Float64Array): Float64Array;
}

/** The data the effects (and the column feeds) hold for the step shown, as the viewport draws it. */
interface SceneHeld extends HeldColumns {
  readonly step: StepValues | null;
  readonly displacement: DisplacementData | null;
  readonly lineDiagram: { key: string; step: LadrunoLineStationStep } | null;
  readonly stations: (StationPoints & { key: string }) | null;
}

/**
 * ADR 0145 S8c: what the contour colours the drawn primitives with, once for every drawing of the mesh (the faces, their
 * slab, the lines and the extruded frames each take their share): the step on screen once its data and range are here,
 * no data everywhere when nothing can be coloured (the legend says why). While the step's data is on its way the colours
 * shown are kept (a scrub never flashes no data); a drawn set with none yet is no data (`no-data:loading`).
 */
export interface SceneShades {
  /** what the colours show (contour.ts `contourShownKey`), or `no-data:loading` */
  readonly key: string;
  readonly colours: ContourShades;
  /** what they colour: the drawn set and the mesh they were computed for */
  readonly drawn: SceneDrawn;
  readonly info: MeshInfo;
}

export interface SceneInputs {
  /** null with no mesh */
  readonly drawn: SceneDrawn | null;
  /** every primitive's positions as drawn: deformed at the step and scale its key names, or the base; null with no mesh */
  readonly positions: FullPositions | null;
  /** the layers' own points on `positions`; null with no mesh */
  readonly points: ScenePoints | null;
  /** the contour's colours of `drawn`; null with no mesh or while the mesh is not coloured by the contour */
  readonly shades: SceneShades | null;
  readonly held: SceneHeld;
  readonly theme: ThemeMode;
  /** the section planes and cuts, as the store holds them (`s.clip`) */
  readonly planes: ClipState;
  /** the camera at rest (`s.camera.pose`); null until a scene is framed */
  readonly view: CameraPose | null;
}

/** Where the held data comes from: app.ts wires each to the effects or a feed (pull closures, read once per derivation). */
export interface HeldSources {
  step: () => StepValues | null;
  displacement: () => DisplacementData | null;
  lineDiagram: () => { key: string; step: LadrunoLineStationStep } | null;
  combination: () => CombinationColumnOf | null;
  userResult: () => UserResultColumnOf | null;
  difference: () => DifferenceColumnOf | null;
  stations: () => (StationPoints & { key: string }) | null;
}

/** The column feeds' part of the sources (app.ts wires the three feeds at once). */
export type ColumnSources = Pick<HeldSources, "combination" | "userResult" | "difference">;

export const noHeldSources = (): HeldSources => ({ step: () => null, displacement: () => null, lineDiagram: () => null, combination: () => null, userResult: () => null, difference: () => null, stations: () => null });

/** What each drawn set and positions object was derived from: the identity of its inputs (WeakMaps keyed by the object, never a module slot). */
const drawnKey = new WeakMap<SceneDrawn, readonly unknown[]>();
const positionsMesh = new WeakMap<FullPositions, MeshInfo>();

const sameKey = (a: readonly unknown[] | undefined, b: readonly unknown[]): boolean => a !== undefined && a.length === b.length && a.every((v, i) => v === b[i]);

function heldOf(prev: SceneHeld | null, src: HeldSources): SceneHeld {
  const next: SceneHeld = {
    step: src.step(),
    displacement: src.displacement(),
    lineDiagram: src.lineDiagram(),
    combination: src.combination(),
    userResult: src.userResult(),
    difference: src.difference(),
    stations: src.stations(),
  };
  // The line diagram's and the stations' answers are rebuilt per call: the same key and step are the same data.
  if (
    prev &&
    prev.step === next.step &&
    prev.displacement === next.displacement &&
    prev.combination === next.combination &&
    prev.userResult === next.userResult &&
    prev.difference === next.difference &&
    (prev.lineDiagram === next.lineDiagram || (prev.lineDiagram?.key === next.lineDiagram?.key && prev.lineDiagram?.step === next.lineDiagram?.step)) &&
    (prev.stations === next.stations || (prev.stations !== null && prev.stations.key === next.stations?.key))
  ) {
    return prev;
  }
  return Object.freeze(next);
}

/** The elements the drawn primitives belong to. */
function elementsOf(info: MeshInfo, blobs: BlobStore, lineMap: Int32Array, triMap: Int32Array): ReadonlySet<DeclPath> {
  const out = new Set<DeclPath>();
  const lineElement = blobs.i32(info.lineElement);
  const triElement = blobs.i32(info.triElement);
  for (const i of lineMap) out.add(info.elements[lineElement[i]!]!);
  for (const i of triMap) out.add(info.elements[triElement[i]!]!);
  return out;
}

function drawnOf(prev: SceneDrawn | null, s: State, info: MeshInfo, blobs: BlobStore, held: SceneHeld): SceneDrawn {
  const elementActive = held.step?.elementActive ?? null;
  // Everything elementMaskOf and visibleMaps read: the mesh (its legend and primitive maps), the hidden list, the
  // declarations the hidden list expands through, the stage activation shown and the step's element activity.
  const key = [info, s.visibility.hidden, s.decls, inactiveElements(s), elementActive];
  if (prev && sameKey(drawnKey.get(prev), key)) return prev;
  const maps = visibleMaps(info.legend, s.visibility.hidden, blobs.i32(info.lineGroup), blobs.i32(info.triGroup), elementMaskOf(s, info, blobs, elementActive));
  const shown = shownRuleOf(s, elementActive);
  // Isolating one 22-element group after another changes no count: compared element by element. The shown rule is
  // compared too: an interior element has no primitive, so hiding it changes no map.
  if (prev && drawnKey.get(prev)?.[0] === info && sameDrawn(maps, prev) && shown.sameAs(prev.shown)) {
    drawnKey.set(prev, key);
    return prev;
  }
  const nTri = info.triPositions.shape[0]!;
  const mask = maps.triMap.length === nTri ? null : edgeMask(blobs.f32(info.triPositions), blobs.f32(info.edgePositions), maps.triMap);
  const drawn: SceneDrawn = Object.freeze({ lineMap: maps.lineMap, triMap: maps.triMap, edgeMask: mask, elements: elementsOf(info, blobs, maps.lineMap, maps.triMap), shown });
  drawnKey.set(drawn, key);
  return drawn;
}

function positionsOf(prev: FullPositions | null, s: State, info: MeshInfo, blobs: BlobStore, held: SceneHeld): FullPositions {
  // What is drawn is held while the step's displacement is on its way (a scrub never flashes the base): positionsFor
  // keeps `current`, which is only ever this mesh's.
  const current = prev && positionsMesh.get(prev) === info ? prev : null;
  const next = positionsFor(s, info, blobs, held.displacement, current) ?? current ?? basePositions(info, blobs);
  positionsMesh.set(next, info);
  return next;
}

/** The contour's colours of the drawn primitives for `view` (null while the step's data or its range is not here). */
function contourOf(s: State, view: ReturnType<typeof contourView>, info: MeshInfo, blobs: BlobStore, held: SceneHeld, drawn: SceneDrawn): ContourShades | null {
  const { lineMap, triMap } = drawn;
  switch (view.state) {
    case "off":
      throw new Error("sceneInputs: contour colours while not colouring by contour");
    // V4c2a: a refused element field (an unverified file, disagreeing groups, rows that do not join) and a topology
    // not built yet are drawn as no data, never coloured "with a warning".
    case "unavailable":
    case "refused":
    case "not-yet":
      return noDataShades(lineMap, triMap, `no-data:${view.reason}`);
    case "element":
      return elementColours(s, view, info, blobs, held.step, lineMap, triMap);
    case "combination":
      return combinationColours(view, info, blobs, held.combination, lineMap, triMap);
    case "difference":
      return differenceColours(view, info, blobs, held.difference, lineMap, triMap);
    case "user":
      return userResultColours(view, info, blobs, held.userResult, lineMap, triMap);
    default:
      return contourColours(s, view, info, blobs, held.step, lineMap, triMap);
  }
}

/**
 * `prev` while it shows what the contour shows now (its key, on the same drawn set and mesh: computed once per key, as
 * the viewport's recolour skipped a pass with the key it had applied), else the colours of the step on screen; while
 * they are not here, `prev` on the same drawn set, else no data.
 */
function shadesOf(prev: SceneShades | null, s: State, info: MeshInfo, blobs: BlobStore, held: SceneHeld, drawn: SceneDrawn): SceneShades | null {
  if (s.visibility.colourBy !== "contour") return null;
  const view = contourView(s);
  const same = prev !== null && prev.drawn === drawn && prev.info === info;
  if (same && prev.key === contourShownKey(view)) return prev;
  const colours = contourOf(s, view, info, blobs, held, drawn);
  if (colours) return same && prev.key === colours.key ? prev : Object.freeze({ key: colours.key, colours, drawn, info });
  if (same) return prev;
  const key = "no-data:loading";
  return Object.freeze({ key, colours: noDataShades(drawn.lineMap, drawn.triMap, key), drawn, info });
}

/** Each layout's rows in the displacement's node table (state/gaussPoints.ts `layoutSlots`), and the table they are in: the same table step after step, so one lookup per layout. */
type Slots = WeakMap<GaussLayout, { column: ReadonlyMap<number, number>; slots: Int32Array }>;

/**
 * The layers' points on `positions`: each layout placed once per positions object, by its weights over the displacement's
 * node rows (a node it has none for stays put). `slots` holds what the step does not change, handed on by the viewport.
 */
export function scenePointsOf(positions: FullPositions, slots: Slots = new WeakMap()): ScenePoints {
  const placed = new WeakMap<GaussLayout, { base: Float32Array; at: Float32Array }>();
  const tables = new WeakMap<Float64Array, { ids: Float64Array; at: Float64Array }>();
  const deformed = positions.key !== "base";
  const nodal = deformed ? positions.disp?.nodal : undefined;
  // A shape that is not the base was made from a displacement and its node rows: without them the points cannot be placed on it, and returning them undeformed would draw a layer off the mesh.
  let u: Float64Array | null = null;
  const placeInto = (layout: GaussLayout, base: Float32Array, out: Float32Array, pick: Int32Array | null): Float32Array => {
    const n = nodal!;
    let at = slots.get(layout);
    if (!at || at.column !== n.column) slots.set(layout, (at = { column: n.column, slots: layoutSlots(layout, n.column) }));
    return placeGauss(layout, at.slots, (u ??= slotDisplacements(n.rows)), positions.scale ?? 0, base, out, pick);
  };
  const lacking = (what: string): Error => new Error(`scenePointsOf: ${what} on the shape ${JSON.stringify(positions.key)}, which has no nodal displacement rows to place by`);
  return Object.freeze({
    positions,
    slots,
    place(layout: GaussLayout, base: Float32Array): Float32Array {
      if (!nodal) {
        if (deformed) throw lacking("place");
        return base;
      }
      const hit = placed.get(layout);
      if (hit && hit.base === base) return hit.at;
      const at = placeInto(layout, base, new Float32Array(base.length), null);
      placed.set(layout, { base, at });
      return at;
    },
    placeInto(layout: GaussLayout, base: Float32Array, out: Float32Array, pick?: Int32Array): void {
      if (nodal) placeInto(layout, base, out, pick ?? null);
      else if (deformed) throw lacking("placeInto");
      else if (!pick) out.set(base);
      else for (let o = 0; o < pick.length; o++) for (let c = 0; c < 3; c++) out[3 * o + c] = base[3 * pick[o]! + c]!;
    },
    nodes(ids: Float64Array, xyz: Float64Array): Float64Array {
      if (!nodal) {
        if (deformed) throw lacking("nodes");
        return xyz;
      }
      const hit = tables.get(xyz);
      if (hit && hit.ids === ids) return hit.at;
      const at = movedNodes(ids, xyz, nodal.column, nodal.rows, positions.scale ?? 0);
      tables.set(xyz, { ids, at });
      return at;
    },
  });
}

/** The viewport's inputs for `s`: `prev`'s fields kept where their inputs did not change, and `prev` itself when none did. */
export function nextSceneInputs(prev: SceneInputs | null, s: State, blobs: BlobStore, src: HeldSources): SceneInputs {
  const held = heldOf(prev?.held ?? null, src);
  const info = s.mesh;
  const drawn = info ? drawnOf(prev?.drawn ?? null, s, info, blobs, held) : null;
  const positions = info ? positionsOf(prev?.positions ?? null, s, info, blobs, held) : null;
  const points = positions ? (prev?.points?.positions === positions ? prev.points : scenePointsOf(positions, prev?.points?.slots)) : null;
  const shades = info && drawn ? shadesOf(prev?.shades ?? null, s, info, blobs, held, drawn) : null;
  const next: SceneInputs = { drawn, positions, points, shades, held, theme: s.theme, planes: s.clip, view: s.camera.pose };
  if (prev && (Object.keys(next) as (keyof SceneInputs)[]).every((k) => next[k] === prev[k])) return prev;
  return Object.freeze(next);
}
