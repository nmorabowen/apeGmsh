// The viewport's side of the nodal contour (V4c1, #1756): the vertex
// colours of the drawn primitives for the step on screen. The values and the
// colours come from state/contour.ts (pure, tested in Node); this module
// picks the step data the effects fetched, checks it is the step the state
// shows, and converts the sRGB ramp to the linear colours three.js expects
// for a vertex colour attribute (it writes sRGB on output). VF-a (#2939): the
// surfaces take each vertex's ramp coordinate instead (`triU`, `lineU`) and
// sample the colormap texture per fragment (renderer/colormapTexture.ts), so
// a coarse element shows only ramp colours; the beams' lines still
// interpolate their vertex colours (`line`).

import type { CombinationTable } from "../combination/evaluate.ts";
import type { BlobStore } from "../state/blobs.ts";
import { cellVertexValues, columnOf, differenceColumn, elementCellValues, gaussCellValues, isNodeTopology, joinElements, meshFemIds, NO_DATA_RGB, primitiveColours, vertexValues, type CombinedColumn } from "../state/contour.ts";
import type { RampId } from "../state/types/contour.ts";
import { noDataRamp, primitiveRamp, toLinear } from "./colormapTexture.ts";
import { applyPlan, cornerVertexValues, planFor, vertexCorners, type NodeTopology } from "../state/extrapolation.ts";
import type { UserColumnRead } from "../reader/userFile.ts";
import { combinationRequestOf, combinationTableOf, compareUserRequestOf, differencePlanOf, userResultRequestOf, type ContourView } from "../state/selectors.ts";
import type { Store } from "../state/store.ts";
import type { HingeStepData } from "../state/hinges.ts";
import type { SpringStepData } from "../state/springs.ts";
import type { CombinationRead, CompareIn, CompareModelAnswer, CompareSlotIn, CompareUserAnswer, DifferenceRead, Event, MeshInfo, State, UserResultRead } from "../state/types.ts";

/** One step's nodal values, as the effects hold them (effects.ts `StepData`). */
export interface StepValues {
  stage: number;
  step: number;
  nodal: Record<string, Float64Array>;
  /** V4c2a: the element component fetched with the step (null: none), and its values by gauss group, (E * G,) */
  element?: string | null;
  gauss?: Record<string, Float64Array>;
  /** the Principal card's tensor components, by component then group */
  tensor?: Record<string, Record<string, Float64Array>>;
  /** the Cracks card's layered-shell values, by group: (E, G, layers, components) and the responding layers read */
  layers?: Record<string, { values: Float64Array; layers: number[] }>;
  /** The zero-length springs' force, fetched while the Springs card is on; null when its read failed */
  springs?: SpringStepData | null;
  /** The beams' `hingeSummary`, fetched while the Hinges card is on; null when its read failed */
  hinges?: HingeStepData | null;
  /** Contract 2 minor >= 4 per-step FE element ACTIVE mask (`1` = active, `0` = deactivated) */
  elementActive?: { readonly ids: Float64Array; readonly active: Uint8Array } | null;
}

export { toLinear };

function linearise(rgb: Float32Array): Float32Array {
  for (let i = 0; i < rgb.length; i++) rgb[i] = toLinear(rgb[i]!);
  return rgb;
}

/** Every drawn vertex in the no-data colour (nothing can be coloured: the legend says why). */
export function noDataColours(map: Int32Array, perPrim: number): Float32Array {
  const out = new Float32Array(map.length * perPrim * 3);
  const c = NO_DATA_RGB.map(toLinear);
  for (let i = 0; i < out.length; i += 3) out.set(c, i);
  return out;
}

/**
 * What a contour draws on the primitives on screen (VF-a, #2939). The faces
 * and the frame-extrusion fill sample the colormap per fragment from the ramp
 * coordinates (`triU`, `lineU`: renderer/colormapTexture.ts); the beams'
 * lines interpolate their vertex colours (`line`).
 */
export interface ContourShades {
  /** linear RGB per drawn line vertex (the beams) */
  line: Float32Array;
  /** the ramp coordinate per drawn line vertex (the frame-extrusion fill) */
  lineU: Float32Array;
  /** the ramp coordinate per drawn triangle vertex (the faces) */
  triU: Float32Array;
  /** linear RGB per drawn triangle vertex: the ramp at each vertex, made on first read (the faces draw `triU`) */
  readonly tri: Float32Array;
  /** the colormap the coordinates index */
  cmap: RampId;
  key: string;
}

/** The shades of per-vertex values (original primitive order) through a range and a colormap: one no-data rule for both. */
function shades(
  lineValues: Float64Array,
  triValues: Float64Array,
  lineMap: Int32Array,
  triMap: Int32Array,
  clim: { min: number | null; max: number | null },
  cmap: RampId,
  key: string,
): ContourShades {
  let tri: Float32Array | null = null;
  return {
    line: linearise(primitiveColours(lineValues, lineMap, 2, clim, cmap).rgb),
    lineU: primitiveRamp(lineValues, lineMap, 2, clim).u,
    triU: primitiveRamp(triValues, triMap, 3, clim).u,
    get tri() {
      return (tri ??= linearise(primitiveColours(triValues, triMap, 3, clim, cmap).rgb));
    },
    cmap,
    key,
  };
}

/** Every drawn primitive no data (the coordinates index the no-data texel, which every colormap's texture has). */
export function noDataShades(lineMap: Int32Array, triMap: Int32Array, key: string): ContourShades {
  let tri: Float32Array | null = null;
  return {
    line: noDataColours(lineMap, 2),
    lineU: noDataRamp(lineMap.length * 2),
    triU: noDataRamp(triMap.length * 3),
    get tri() {
      return (tri ??= noDataColours(triMap, 3));
    },
    cmap: "jet",
    key,
  };
}

// ADR 0145 D2: each memo of this module is a WeakMap keyed by the object it is computed from (built once per key
// change, VR5-e2: test/contour/memoSlots.test.ts), never a module slot every viewport and every fresh run shares.

/** The row of each node id, per node-id column. */
const nodeColumns = new WeakMap<Float64Array, Map<number, number>>();

/**
 * What a set of contour colours shows: the results read (a re-read at the
 * same path can hold other values), the step and component, the range and
 * the colormap. The viewport skips a recolour with the same key.
 */
export const contourKey = (view: Extract<ContourView, { state: "ready" }>): string => `read ${view.reads}|${view.keys.step}|${view.clim.min}|${view.clim.max}|${view.cmap}`;

/**
 * The linear vertex colours of the drawn lines and triangles for the step
 * on screen, and the key of that step; null when the step's data or its
 * measured range is not here yet (the viewport keeps what it shows).
 */
export function contourColours(
  s: State,
  view: Extract<ContourView, { state: "ready" }>,
  mesh: MeshInfo,
  blobs: BlobStore,
  step: StepValues | null,
  lineMap: Int32Array,
  triMap: Int32Array,
): ContourShades | null {
  const at = s.phase.at;
  if (at?.kind !== "results" || !step || step.stage !== at.stage || step.step !== at.step || !view.stepMeasured) return null;
  const rows = view.component.datasets.map((d) => step.nodal[d]);
  if (!rows.every((r): r is Float64Array => r instanceof Float64Array)) {
    throw new Error(`contour: the step data has no ${view.component.datasets.filter((d) => !(step.nodal[d] instanceof Float64Array)).join(", ")}`);
  }
  const ids = blobs.get(view.nodeIds);
  if (!(ids instanceof Float64Array)) throw new TypeError(`contour: ${view.nodeIds.id} is not f64`);
  let column = nodeColumns.get(ids);
  if (!column) nodeColumns.set(ids, (column = columnOf(ids)));
  const vn = mesh.vertexNodes;
  const lineNodes = blobs.get(vn.line) as Float64Array;
  const triNodes = blobs.get(vn.tri) as Float64Array;
  const clim = { min: view.clim.min, max: view.clim.max };
  const lineValues = vertexValues(lineNodes, column, rows, view.component.magnitude);
  const triValues = vertexValues(triNodes, column, rows, view.component.magnitude);
  return shades(lineValues, triValues, lineMap, triMap, clim, view.cmap, contourKey(view));
}

// -- V4c2a: element (Gauss) contours, flat per cell -------------------------------

/** What a set of element colours shows: the nodal key's parts, and the join the rows went through (it names the read, the mesh and the rows). */
export const elementContourKey = (view: Extract<ContourView, { state: "element" }>): string =>
  `read ${view.reads}|${view.keys.step}|${view.clim.min}|${view.clim.max}|${view.cmap}|${view.topology}|join ${view.joinKey}`;

/** The key of the colours a contour view shows once they are applied (nodal, element, or no data with its reason); null when off. */
export function contourShownKey(v: ContourView): string | null {
  switch (v.state) {
    case "ready":
      return contourKey(v);
    case "element":
      return elementContourKey(v);
    case "combination":
      return combinationContourKey(v);
    case "difference":
      return differenceContourKey(v);
    case "user":
      return userResultContourKey(v);
    case "unavailable":
    case "refused":
    case "not-yet":
      return `no-data:${v.reason}`;
    case "off":
      return null;
    default: {
      const unknown: never = v;
      throw new Error(`unknown contour view ${JSON.stringify(unknown)}`);
    }
  }
}

// -- VU7b-2: a User Combination's nodal value (ADR 0130 D4) -----------------------

/** What a set of combination colours shows: the read (the file, the combination, the column, A6), the range and the colormap. */
export const combinationContourKey = (view: Extract<ContourView, { state: "combination" }>): string =>
  `combination ${view.key}|${view.clim.min}|${view.clim.max}|${view.cmap}`;

/** One combination's value for one nodal quantity, under the key of the read (selectors `combinationRequestOf`). */
export interface CombinationColumnOf {
  key: string;
  column: CombinedColumn;
}

/**
 * The linear vertex colours of the drawn lines and triangles for the User
 * Combination on screen: each vertex takes its node's value (by node id,
 * state/contour.ts `vertexValues`), and a node the combination gives no value
 * is no data. Null while the column on hand is not the read the view names
 * (the viewport keeps what it shows).
 */
export function combinationColours(
  view: Extract<ContourView, { state: "combination" }>,
  mesh: MeshInfo,
  blobs: BlobStore,
  held: CombinationColumnOf | null,
  lineMap: Int32Array,
  triMap: Int32Array,
): ContourShades | null {
  if (!held || held.key !== view.key) return null;
  const column = columnOf(held.column.ids);
  const vn = mesh.vertexNodes;
  const clim = { min: view.clim.min, max: view.clim.max };
  const rows = [held.column.values];
  const lineValues = vertexValues(blobs.get(vn.line) as Float64Array, column, rows, false);
  const triValues = vertexValues(blobs.get(vn.tri) as Float64Array, column, rows, false);
  return shades(lineValues, triValues, lineMap, triMap, clim, view.cmap, combinationContourKey(view));
}

// -- VR3-d (R4): one column feed for the combination, the user results and the difference --

/** The read a feed reports while its fetch is on its way; every column read has it. */
type Loading = { key: string; status: "loading" };

/**
 * What one column feed is: the request the state asks it for, whether the store
 * holds that read, the read an answer is, and where the column is kept. The
 * rule of the feed is ColumnFeed's, once.
 */
export interface ColumnSpec<W extends { key: string }, A, R extends { key: string }, H> {
  /** the request the state asks for; null when it asks for none (a read still on its way then answers nothing) */
  want(s: State): W | null;
  /** the key of a request the state asks for while `want` cannot make it yet (the difference before the window's step is read), else null */
  waiting(s: State): string | null;
  /** whether the store holds the read of `key` */
  holds(s: State, key: string): boolean;
  /** a refusal of the request before any fetch (no loading is reported), or null */
  refuse(want: W): R | null;
  /** the answer as the read to report and the column to keep (null: none); a throw is the failed read */
  answer(want: W, answer: A, read: number): { read: R; column: H | null };
  /** what a fetch that throws, at once or later, or an answer that raises, reports */
  failed(key: string, error: string): R;
  /** the store event of one read */
  event(read: R | Loading): Event;
  /** where the column of the latest answer is kept (the viewport's SceneInputs.held and the manifest read it) */
  holder: ColumnHolder<H>;
}

/**
 * VR3-d (R4): one column feed. It fetches whenever the state asks for a read
 * it does not hold, reports each read (loading, then the answer, or what the
 * fetch raised: a throw at once and a rejection are the same failed read) and
 * keeps the column of the latest answer. An answer for a request no longer
 * wanted is dropped: another request, or none, was asked since. Each check
 * runs in a microtask, so a dispatch never happens inside another's
 * listeners. The fetch is the effects' (effects.ts); this module calls no
 * bridge.
 */
export class ColumnFeed<W extends { key: string }, A, R extends { key: string }, H> {
  private seq = 0;
  private asked: string | null = null;
  private queued = false;
  private readonly store: Store;
  private readonly spec: ColumnSpec<W, A, R, H>;
  private readonly fetch: (want: W, read: number) => Promise<A>;

  constructor(store: Store, spec: ColumnSpec<W, A, R, H>, fetch: (want: W, read: number) => Promise<A>) {
    this.store = store;
    this.spec = spec;
    this.fetch = fetch;
  }

  /** the column of the latest read that answered, under its key */
  get held(): H | null {
    return this.spec.holder.current;
  }

  /** where the column is kept: app.ts hands the user-result feed's to the VariantRunner */
  get holder(): ColumnHolder<H> {
    return this.spec.holder;
  }

  /** Follow the store; returns the unsubscribe. */
  start(): () => void {
    const off = this.store.subscribe(() => this.schedule());
    this.schedule();
    return off;
  }

  private schedule(): void {
    if (this.queued) return;
    this.queued = true;
    queueMicrotask(() => {
      this.queued = false;
      this.check();
    });
  }

  /** Start the read the state asks for, if it is not running or answered; exposed for the tests, which await it. */
  check(): Promise<void> | null {
    const s = this.store.get();
    const want = this.spec.want(s);
    if (want === null) {
      // A request the state asks for but cannot make yet keeps the read of its key, on its way or held;
      // anything else (another key, or nothing asked) drops it: a read still on its way answers nothing.
      if (this.asked !== null && this.spec.waiting(s) === this.asked) return null;
      if (this.asked !== null) this.seq++;
      this.asked = null;
      return null;
    }
    if (this.asked === want.key && this.spec.holds(s, want.key)) return null;
    const mine = ++this.seq;
    this.asked = want.key;
    const report = (read: R | Loading, column: H | null = null) => {
      if (mine !== this.seq) return;
      if (column !== null) this.spec.holder.current = column;
      this.store.dispatch(this.spec.event(read));
    };
    const refused = this.spec.refuse(want);
    if (refused !== null) {
      report(refused);
      return null;
    }
    report({ key: want.key, status: "loading" });
    // Through a promise, so a fetch that throws at once (a bridge with no door) is the failed read too, never an escape.
    return Promise.resolve()
      .then(() => this.fetch(want, mine))
      .then((a) => {
        const r = this.spec.answer(want, a, mine);
        report(r.read, r.column);
      })
      // What the fetch or the answer raised (a case that repeats a node id raises in Python too), or a read the
      // store refused to take (a refusal reason it does not know), is stated, never a blank view or a stuck `loading`.
      .catch((err: unknown) => report(this.spec.failed(want.key, err instanceof Error ? err.message : String(err))));
  }
}

/** Where a feed keeps the column of its latest answer: the feed's own, or one it shares with another feed of its window. */
interface ColumnHolder<H> {
  current: H | null;
}

/**
 * A ColumnFeed of one kind: `new Feed(store, fetch)`, a spec of its own per feed, the fetch called with the request
 * alone. `holder` is where it keeps its column: its own unless it is handed one (app.ts hands the user-result feed's
 * to the VariantRunner, whose compare user result is drawn as any user result).
 */
function columnFeedOf<W extends { key: string }, A, R extends { key: string }, H, F>(spec: (holder: ColumnHolder<H>) => ColumnSpec<W, A, R, H>, call: (fetch: F) => (want: W) => Promise<A>) {
  return class extends ColumnFeed<W, A, R, H> {
    constructor(store: Store, fetch: F, holder: ColumnHolder<H> = { current: null }) {
      super(store, spec(holder), call(fetch));
    }
  };
}

/** What the feed asks for one read: `userCombinationColumn`'s request (effects.ts), without the bridge. */
export interface CombinationFetch {
  (req: { path: string; table: CombinationTable; name: string; quantity: { label: string; component: string }; staleness: { stale: boolean; reason: string } }): Promise<
    { ok: true; column: CombinedColumn } | { ok: false; refusal: { reason: string; detail: string } }
  >;
}

type CombinationWant = NonNullable<ReturnType<typeof combinationRequestOf>> & { table: CombinationTable };

/**
 * VU7b-2: the feed of the User Combination shown (a ColumnFeed). It reads the
 * combination's column for the quantity picked whenever the state asks for one
 * it does not hold (selectors `combinationRequestOf`), holds the values
 * (`held`, read by the viewport and the manifest, as a results step's values
 * stay in the effects), and reports each read (`combinationRead`): loading,
 * then the value's range and sign, the evaluator's refusal, or what it raised.
 */
export const CombinationFeed = columnFeedOf(
  (holder): ColumnSpec<CombinationWant, Awaited<ReturnType<CombinationFetch>>, CombinationRead, CombinationColumnOf> => ({
    want(s) {
      const want = combinationRequestOf(s);
      if (want === null) return null;
      const table = combinationTableOf(s);
      if (table === null) throw new Error(`combination feed: ${want.name} is asked for, and the state holds no combination table`);
      return { ...want, table };
    },
    waiting: () => null,
    holds: (s, key) => s.combination?.key === key,
    refuse: () => null,
    answer({ key }, r) {
      if (!r.ok) return { read: { key, status: "refused", reason: r.refusal.reason, detail: r.refusal.detail }, column: null };
      const c = r.column;
      return { read: { key, status: "ready", label: c.label, range: c.range, nodes: c.ids.length, signed: c.signed }, column: { key, column: c } };
    },
    failed: (key, error) => ({ key, status: "failed", error }),
    event: (read) => ({ type: "combinationRead", read }),
    holder,
  }),
  (fetch: CombinationFetch) => (w) => fetch({ path: w.path, table: w.table, name: w.name, quantity: w.quantity, staleness: w.staleness }),
);
export type CombinationFeed = InstanceType<typeof CombinationFeed>;

// -- VU16: a state-free user result's nodal value (ADR 0130 D7) --------------------

/** What a set of user-result colours shows: the read (the file, the entry, the component, the feed's read), the range and the colormap. */
export const userResultContourKey = (view: Extract<ContourView, { state: "user" }>): string => `user ${view.key}|read ${view.read}|${view.clim.min}|${view.clim.max}|${view.cmap}`;

/** The user-result column on hand, under the key of its request and the feed's read (selectors `userResultRequestOf`). */
export interface UserResultColumnOf {
  key: string;
  read: number;
  /** FEM node ids, in the file's row order */
  ids: Float64Array;
  /** one value per id; NaN is no value (drawn as no data) */
  values: Float64Array;
}

/**
 * Whether the user-result column on hand (`UserResultFeed.held`, which the viewport holds as `SceneInputs.held.userResult`,
 * as a step's values stay in the effects) is the one the view names.
 */
export const userResultOnHand = (view: Extract<ContourView, { state: "user" }>, held: UserResultColumnOf | null): UserResultColumnOf | null =>
  held && held.key === view.key && held.read === view.read ? held : null;

/**
 * The linear vertex colours of the drawn lines and triangles for the user
 * result on screen: each vertex takes its node's value by node id
 * (state/contour.ts `vertexValues`), and a node the file gives no finite value
 * (absent from its `ID`, or NaN) is no data. Null while the column on hand is
 * not the read the view names (the viewport keeps what it shows).
 */
export function userResultColours(
  view: Extract<ContourView, { state: "user" }>,
  mesh: MeshInfo,
  blobs: BlobStore,
  onHand: UserResultColumnOf | null,
  lineMap: Int32Array,
  triMap: Int32Array,
): ContourShades | null {
  const held = userResultOnHand(view, onHand);
  if (!held) return null;
  const column = columnOf(held.ids);
  const vn = mesh.vertexNodes;
  const clim = { min: view.clim.min, max: view.clim.max };
  const rows = [held.values];
  const lineValues = vertexValues(blobs.get(vn.line) as Float64Array, column, rows, false);
  const triValues = vertexValues(blobs.get(vn.tri) as Float64Array, column, rows, false);
  return shades(lineValues, triValues, lineMap, triMap, clim, view.cmap, userResultContourKey(view));
}

/** What the feed asks main for one read (`user:readResult`, effects.ts `userResultColumn`). */
export interface UserResultFetch {
  (req: { path: string; name: string; component: string }): Promise<UserColumnRead>;
}

/**
 * VU16: the feed of the user result picked (a ColumnFeed). It reads the column
 * whenever the state asks for one it does not hold (selectors
 * `userResultRequestOf`), keeps the values in its holder (`held`), and reports
 * each read (`userResultRead`): loading, then the column's range, main's
 * refusal (a stale entry is refused there with A6's reason), or what the read
 * raised (a broken door, a malformed answer).
 */
export const UserResultFeed = columnFeedOf(
  (holder): ColumnSpec<NonNullable<ReturnType<typeof userResultRequestOf>>, UserColumnRead, UserResultRead, UserResultColumnOf> => ({
    want: userResultRequestOf,
    waiting: () => null,
    holds: (s, key) => s.userResult?.key === key,
    refuse: () => null,
    answer: ({ key }, r, read) => userColumnAnswer("user:readResult", key, read, r),
    failed: (key, error) => ({ key, status: "failed", error }),
    event: (read) => ({ type: "userResultRead", read }),
    holder,
  }),
  (fetch: UserResultFetch) => (w) => fetch({ path: w.path, name: w.name, component: w.component }),
);
export type UserResultFeed = InstanceType<typeof UserResultFeed>;

/**
 * A user-result column door's answer as a read under `key` and the feed's
 * read `mine`: its range and counts with the column, or the door's refusal.
 * Ids and values that are not two f64 columns of one length raise, so the
 * caller states a failed read, never a blank view.
 */
function userColumnAnswer(door: string, key: string, mine: number, r: UserColumnRead): { read: UserResultRead; column: UserResultColumnOf | null } {
  if (!r.ok) return { read: { key, status: "refused", reason: r.reason, detail: r.detail }, column: null };
  const { ids, values } = r.value;
  if (!(ids instanceof Float64Array) || !(values instanceof Float64Array) || ids.length !== values.length) {
    throw new Error(`${door} answered ids and values that are not two f64 columns of one length`);
  }
  let min = Infinity, max = -Infinity, finite = 0;
  for (const v of values) {
    if (!Number.isFinite(v)) continue;
    finite++;
    if (v < min) min = v;
    if (v > max) max = v;
  }
  return { read: { key, status: "ready", read: mine, range: finite ? { min, max } : null, nodes: ids.length, finite }, column: { key, read: mine, ids, values } };
}

// -- VU10: the difference of two variants (ADR 0132 D9.5) ---------------------------

/** What a set of difference colours shows: the read (both results, the compare row, the stage, the step, the dataset), the range and the colormap. */
export const differenceContourKey = (view: Extract<ContourView, { state: "difference" }>): string => `difference ${view.key}|${view.clim.min}|${view.clim.max}|${view.cmap}`;

/** The difference column on hand, under the key of its read (selectors `differencePlanOf`). */
export interface DifferenceColumnOf {
  key: string;
  ids: Float64Array;
  values: Float64Array;
}

/**
 * The linear vertex colours of the drawn lines and triangles for the
 * difference on screen: each vertex takes its node's value (by node id), and a
 * node either variant lacks is no data. Null while the column on hand is not
 * the read the view names (the viewport keeps what it shows).
 */
export function differenceColours(
  view: Extract<ContourView, { state: "difference" }>,
  mesh: MeshInfo,
  blobs: BlobStore,
  held: DifferenceColumnOf | null,
  lineMap: Int32Array,
  triMap: Int32Array,
): ContourShades | null {
  if (!held || held.key !== view.key) return null;
  const column = columnOf(held.ids);
  const vn = mesh.vertexNodes;
  const clim = { min: view.clim.min, max: view.clim.max };
  const lineValues = vertexValues(blobs.get(vn.line) as Float64Array, column, [held.values], false);
  const triValues = vertexValues(blobs.get(vn.tri) as Float64Array, column, [held.values], false);
  return shades(lineValues, triValues, lineMap, triMap, clim, view.cmap, differenceContourKey(view));
}

/** The column contours' values on hand, as the viewport holds them (`SceneInputs.held`): each feed's latest column. */
export interface HeldColumns {
  readonly combination: CombinationColumnOf | null;
  /** the user-result feed's column (or VU19's compare user result, kept in the same holder) */
  readonly userResult: UserResultColumnOf | null;
  /** VU10: the VariantRunner's difference column */
  readonly difference: DifferenceColumnOf | null;
}

/** Main's variant doors, as the preload exposes them (main.ts `variants:*`, `compare:*`): a row by index and label, never a path. */
export interface VariantDoor {
  variantsSwitch(index: number, label: string): Promise<{ ok: true } | { ok: false; reason: string }>;
  variantsCompare(index: number, label: string): Promise<{ ok: true; compare: CompareIn; nodeIds: Record<string, Float64Array> } | { ok: false; reason: string }>;
  compareClose(): Promise<unknown>;
  readCompareStep(req: { stage: string; step: number; seq: number }): Promise<{ ok: true; seq: number; nodal: Record<string, Float64Array> } | { ok: false; seq: number; error: string }>;
  /** VU19: the compare slot's model (`compare:model`); it names no file and no row */
  compareModel(): Promise<CompareModelAnswer>;
  /** VU19: the compare slot's `.user.h5` judged against its own model (`compare:userRead`) */
  compareUserRead(): Promise<CompareUserAnswer>;
  /** VU19: one component of a state-free ON_NODES user result of that file (`compare:userReadResult`) */
  compareUserReadResult(req: { name: string; component: string }): Promise<{ slot: CompareSlotIn | null; read: UserColumnRead }>;
}

/** The VU19 doors a variant door must have: this build's preload has them, so a missing one is a broken build, never "no user file". */
const COMPARE_DOORS = ["compareModel", "compareUserRead", "compareUserReadResult"] as const;

/**
 * VU10: the variants panel's side effects. A switch the state asks for goes
 * to main (`variants:switch`), which opens that row's set as the window set
 * and tells the page as any open does. A compare goes to main's compare door
 * (`variants:compare`), which reads the row's set into its own slot and never
 * adopts it; closing it empties the slot (`compare:close`). The difference
 * shown is read from main's compare host one step at a time, subtracted from
 * the window's step by node id (state/contour.ts `differenceColumn`), held
 * (`heldDifference`) and reported (`differenceRead`). An answer for a request no
 * longer wanted is dropped. Each check runs in a microtask, so a dispatch
 * never happens inside another's listeners.
 */
export class VariantRunner {
  private readonly store: Store;
  private readonly blobs: BlobStore;
  private readonly door: VariantDoor;
  private readonly windowStep: () => StepValues | null;
  private queued = false;
  private switchAsked: string | null = null;
  private compareAsked: string | null = null;
  /** the compare row main holds for this page, and its stages' node ids */
  private slot: { index: number; label: string; nodeIds: Record<string, Float64Array> } | null = null;
  /** VU19: the open compare slot whose model and user file this runner asked main for */
  private slotRead: string | null = null;
  /** VU10: the difference shown, a ColumnFeed (VR3-d) */
  private readonly difference: ColumnFeed<DifferenceWant, Awaited<ReturnType<VariantDoor["readCompareStep"]>>, DifferenceRead, DifferenceColumnOf>;
  /** VU10: the difference column the runner read last (`heldDifference`) */
  private readonly differenceHolder: ColumnHolder<DifferenceColumnOf> = { current: null };
  /** VU19: the compare user result shown, a ColumnFeed (VR3-d) */
  private readonly shown: ColumnFeed<CompareUserWant, Awaited<ReturnType<VariantDoor["compareUserReadResult"]>>, UserResultRead, UserResultColumnOf>;

  /**
   * `userResult` is where the compare user result is kept: the user-result feed's holder (app.ts), so the viewport
   * draws it as any user result. Required: a holder of the runner's own would keep a column nothing draws.
   */
  constructor(store: Store, blobs: BlobStore, door: VariantDoor, windowStep: () => StepValues | null, userResult: ColumnHolder<UserResultColumnOf>) {
    // Fail closed: a door without the compare doors is a broken build, never a compare set with no user file.
    const missing = COMPARE_DOORS.filter((k) => typeof (door as unknown as Record<string, unknown>)[k] !== "function");
    if (missing.length) throw new Error(`VariantRunner: the variant door has no ${missing.join(", ")} (VU19's compare doors)`);
    this.store = store;
    this.blobs = blobs;
    this.door = door;
    this.windowStep = windowStep;
    this.difference = new ColumnFeed(store, this.differenceSpec(), (w, read) => door.readCompareStep({ stage: w.stageId, step: w.step, seq: read }));
    this.shown = new ColumnFeed(store, compareUserSpec(userResult), (w) => door.compareUserReadResult({ name: w.name, component: w.component }));
  }

  /** VU10: the difference column the runner read last, under the key of its read (the viewport holds it as `SceneInputs.held.difference`) */
  get heldDifference(): DifferenceColumnOf | null {
    return this.differenceHolder.current;
  }

  /** Follow the store; returns the unsubscribe. */
  start(): () => void {
    const off = this.store.subscribe(() => this.schedule());
    this.schedule();
    return off;
  }

  private schedule(): void {
    if (this.queued) return;
    this.queued = true;
    queueMicrotask(() => {
      this.queued = false;
      this.check();
    });
  }

  /** Start what the state asks for; exposed for the tests, which await the reads it started. */
  check(): Promise<void>[] {
    const s = this.store.get();
    const running: Promise<void>[] = [];
    const sw = s.variants.switching;
    const swKey = sw ? `${sw.index}|${sw.label}` : null;
    if (sw && this.switchAsked !== swKey) {
      this.switchAsked = swKey;
      running.push(
        this.door.variantsSwitch(sw.index, sw.label).then(
          (r) => this.store.dispatch({ type: "variantSwitched", reason: r.ok ? null : r.reason }),
          (err: unknown) => this.store.dispatch({ type: "variantSwitched", reason: err instanceof Error ? err.message : String(err) }),
        ),
      );
    } else if (!sw) this.switchAsked = null;
    const c = s.variants.compare;
    if (c?.status === "opening" && this.compareAsked !== `${c.index}|${c.label}`) {
      const want = { index: c.index, label: c.label };
      this.compareAsked = `${c.index}|${c.label}`;
      this.slot = null;
      running.push(
        this.door.variantsCompare(want.index, want.label).then(
          (r) => {
            if (r.ok) this.slot = { ...want, nodeIds: r.nodeIds };
            this.store.dispatch({ type: "compareOpened", result: r.ok ? r.compare : { ...want, reason: r.reason } });
          },
          (err: unknown) => this.store.dispatch({ type: "compareOpened", result: { ...want, reason: err instanceof Error ? err.message : String(err) } }),
        ),
      );
    } else if (c === null && (this.slot !== null || this.compareAsked !== null)) {
      this.slot = null;
      this.compareAsked = null;
      this.differenceHolder.current = null;
      running.push(this.door.compareClose().then(() => undefined));
    }
    running.push(...this.compareReads(s));
    const d = this.difference.check();
    if (d) running.push(d);
    const u = this.shown.check();
    if (u) running.push(u);
    return running;
  }

  /**
   * VU19: once a compare set is open, its model and its `.user.h5` through the
   * compare doors, once per slot. An answer for a slot this runner no longer
   * reads is dropped here; main naming no slot (it closed it) is stated as a
   * refusal of the slot asked, and the reducer drops an answer for any slot but
   * the open one.
   */
  private compareReads(s: State): Promise<void>[] {
    const c = s.variants.compare;
    const key = c?.status === "open" ? `${c.index}|${c.label}` : null;
    if (key === null || c?.status !== "open") {
      this.slotRead = null;
      return [];
    }
    if (this.slotRead === key) return [];
    this.slotRead = key;
    const asked: CompareSlotIn = { index: c.index, label: c.label };
    const live = () => this.slotRead === key;
    const why = (err: unknown) => (err instanceof Error ? err.message : String(err));
    const model = Promise.resolve()
      .then(() => this.door.compareModel())
      .then(
        (a) => {
          if (live()) this.store.dispatch({ type: "compareModelRead", answer: a.slot === null ? { ok: false, slot: asked, reason: a.ok ? "compare:model named no slot" : a.reason } : a });
        },
        (err: unknown) => {
          if (live()) this.store.dispatch({ type: "compareModelRead", answer: { ok: false, slot: asked, reason: `compare:model failed: ${why(err)}` } });
        },
      );
    const user = Promise.resolve()
      .then(() => this.door.compareUserRead())
      .then(
        (a) => {
          if (live()) this.store.dispatch({ type: "compareUserRead", answer: a.slot === null ? { ...a, slot: asked, path: null } : a });
        },
        (err: unknown) => {
          if (live()) this.store.dispatch({ type: "compareUserRead", answer: { slot: asked, path: null, read: { ok: false, error: `compare:userRead failed: ${why(err)}` } } });
        },
      );
    return [model, user];
  }

  /**
   * VU10: the difference the state asks for (selectors `differencePlanOf`), at
   * the window's own step (the one the effects read for the phase shown) and
   * the compare slot's stage: none until both are here, so an answer still on
   * its way for another step is dropped. Main's compare step is subtracted from
   * the window's by node id (state/contour.ts `differenceColumn`), held
   * (`heldDifference`) and reported (`differenceRead`); what cannot be
   * subtracted is a refusal with the reason.
   */
  private differenceSpec(): ColumnSpec<DifferenceWant, Awaited<ReturnType<VariantDoor["readCompareStep"]>>, DifferenceRead, DifferenceColumnOf> {
    return {
      want: (s) => {
        const plan = differencePlanOf(s);
        if (plan === null || !plan.ok) return null;
        const at = s.phase.at;
        const step = this.windowStep();
        if (at?.kind !== "results" || !step || step.stage !== at.stage || step.step !== at.step || !(step.nodal[plan.dataset] instanceof Float64Array)) return null;
        const slot = this.slot;
        if (!slot || slot.index !== plan.row.index || slot.label !== plan.row.label) return null;
        const winIds = this.blobs.get(plan.nodeIds);
        if (!(winIds instanceof Float64Array)) throw new TypeError(`difference: ${plan.nodeIds.id} is not f64`);
        return { key: plan.key, stageId: plan.stageId, step: plan.step, dataset: plan.dataset, winIds, winValues: step.nodal[plan.dataset]!, cmpIds: slot.nodeIds[plan.stageId] };
      },
      // The plan stands but the window's step is being read again (a card turned on re-fetches it): the read of its key is kept.
      waiting: (s) => {
        const plan = differencePlanOf(s);
        return plan?.ok ? plan.key : null;
      },
      holds: (s, key) => s.variants.read?.key === key,
      refuse: (w) => (w.cmpIds instanceof Float64Array ? null : { key: w.key, status: "refused", reason: `main sent no node ids of stage ${w.stageId} of the compare set` }),
      answer: (w, r) => {
        if (!r.ok) return { read: { key: w.key, status: "refused", reason: `the compare variant's step could not be read: ${r.error}` }, column: null };
        const values = r.nodal[w.dataset];
        if (!(values instanceof Float64Array)) return { read: { key: w.key, status: "refused", reason: `the compare variant's step holds no ${w.dataset}` }, column: null };
        // A difference that cannot be taken raises; the feed states it as a refusal with the reason.
        const col = differenceColumn(w.winIds, w.winValues, w.cmpIds!, values);
        return { read: { key: w.key, status: "ready", range: col.range, nodes: col.ids.length, missing: col.missing }, column: { key: w.key, ids: col.ids, values: col.values } };
      },
      failed: (key, reason) => ({ key, status: "refused", reason }),
      event: (read) => ({ type: "differenceRead", read }),
      holder: this.differenceHolder,
    };
  }
}

/** The difference asked for: its key, the compare step to read, and the window's ids and values it is subtracted from. */
interface DifferenceWant {
  key: string;
  stageId: string;
  step: number;
  dataset: string;
  winIds: Float64Array;
  winValues: Float64Array;
  /** the compare slot's node ids of the stage; absent is refused before any read */
  cmpIds: Float64Array | undefined;
}

/** The compare user result asked for, and the slot open when it was asked: an answer main read from another slot is refused. */
type CompareUserWant = NonNullable<ReturnType<typeof compareUserRequestOf>> & { slot: CompareSlotIn };

/**
 * VU19: the compare user result shown, read through `compare:userReadResult`
 * whenever the state asks for one it does not hold (selectors
 * `compareUserRequestOf`), kept in the user-result feed's holder under its own key (the
 * viewport draws it as any user result, by node id on the window's mesh,
 * which the selector has checked is the compare set's mesh too), and reported
 * (`compareUserResultRead`). One main read from another slot is refused.
 */
const compareUserSpec = (holder: ColumnHolder<UserResultColumnOf>): ColumnSpec<CompareUserWant, Awaited<ReturnType<VariantDoor["compareUserReadResult"]>>, UserResultRead, UserResultColumnOf> => ({
  want(s) {
    const want = compareUserRequestOf(s);
    if (want === null) return null;
    const c = s.variants.compare as Extract<NonNullable<State["variants"]["compare"]>, { status: "open" }>;
    return { ...want, slot: { index: c.index, label: c.label } };
  },
  waiting: () => null,
  holds: (s, key) => s.variants.shownRead?.key === key,
  refuse: () => null,
  answer({ key, slot }, a, read) {
    if (a.slot === null || a.slot.index !== slot.index || a.slot.label !== slot.label) {
      const detail = a.slot === null ? (a.read.ok ? "main holds no compare set" : a.read.detail) : `main read the compare variant ${JSON.stringify(a.slot.label)}, not ${JSON.stringify(slot.label)}`;
      return { read: { key, status: "refused", reason: "refused", detail }, column: null };
    }
    return userColumnAnswer("compare:userReadResult", key, read, a.read);
  },
  failed: (key, error) => ({ key, status: "failed", error }),
  event: (read) => ({ type: "compareUserResultRead", read }),
  holder,
});

/** The element field's join, per declarations: the last join key asked for and its join (its two callers, the surfaces and the caps, ask for the same one on each event). */
const joins = new WeakMap<State["decls"], { key: string; at: Map<number, { group: number; row: number }> }>();

/**
 * The join of the element field on screen to the model's cells, by FEM id
 * (built once per join key). The state says it is ok (the effects checked it
 * for this key); a refused one here is a bug, never a guessed join. V4e3: the
 * cut face colours through the same join.
 */
export function elementJoinAt(s: State, view: Extract<ContourView, { state: "element" }>, blobs: BlobStore): ReadonlyMap<number, { group: number; row: number }> {
  const held = joins.get(s.decls);
  if (held?.key === view.joinKey) return held.at;
  const j = joinElements(
    s.decls,
    view.groups.map((g) => ({ id: g.id, eids: blobs.get(g.eids) as Float64Array })),
  );
  if (!j.ok) throw new Error(`element contour: the join ${view.joinKey} is refused (${j.reason}) while the state shows it`);
  joins.set(s.decls, { key: view.joinKey, at: j.at });
  return j.at;
}

/** Each drawn element's FEM id, per mesh element list, under the declarations it was read from. */
const femIds = new WeakMap<readonly string[], { decls: State["decls"]; ids: Float64Array }>();

/**
 * The linear vertex colours of the drawn lines and triangles for an element
 * field at the step on screen: each primitive in its element's value (the
 * cell's one Gauss value, or the mean of its Gauss values), joined to the
 * element by FEM id only. A drawn element no group has is no data. Null while
 * the step's data or its measured range is not here.
 */
export function elementColours(
  s: State,
  view: Extract<ContourView, { state: "element" }>,
  mesh: MeshInfo,
  blobs: BlobStore,
  step: StepValues | null,
  lineMap: Int32Array,
  triMap: Int32Array,
): ContourShades | null {
  const at = s.phase.at;
  if (at?.kind !== "results" || !step || step.stage !== at.stage || step.step !== at.step || !view.stepMeasured) return null;
  if (step.element !== view.component.key || !step.gauss) return null;
  const join = elementJoinAt(s, view, blobs);
  let fem = femIds.get(mesh.elements);
  if (fem?.decls !== s.decls) femIds.set(mesh.elements, (fem = { decls: s.decls, ids: meshFemIds(mesh.elements, s.decls) }));
  if (isNodeTopology(view.topology)) return nodeColours(s, { ...view, topology: view.topology }, mesh, blobs, step.gauss, join, fem.ids, lineMap, triMap);
  const perGroup = view.groups.map((g) => {
    const v = step.gauss![g.id];
    if (!(v instanceof Float64Array)) throw new Error(`element contour: the step data has no ${view.component.key} for group ${g.id}`);
    return gaussCellValues(v, g.nElements, g.nGauss);
  });
  const values = elementCellValues(fem.ids, join, perGroup);
  const clim = { min: view.clim.min, max: view.clim.max };
  return shades(cellVertexValues(values, blobs.i32(mesh.lineElement), 2), cellVertexValues(values, blobs.i32(mesh.triElement), 3), lineMap, triMap, clim, view.cmap, elementContourKey(view));
}

// -- V4c2b: element fields carried to the nodes -------------------------------------

/** Each drawn vertex's corner, per element join: the last field, topology and mesh asked for, and the FEM ids it was built on. */
const corners = new WeakMap<ReadonlyMap<number, { group: number; row: number }>, { key: string; femIds: Float64Array; line: Int32Array; tri: Int32Array }>();

/**
 * The linear vertex colours for a node-located topology (V4c2b): the step's
 * Gauss values carried through the field's plan (state/extrapolation.ts),
 * each vertex coloured by its own element's corner at its node (discrete) or
 * by that node's average (averaged); a vertex of an element with no data is
 * no data, whatever its neighbours hold.
 */
function nodeColours(
  s: State,
  view: Extract<ContourView, { state: "element" }> & { topology: NodeTopology },
  mesh: MeshInfo,
  blobs: BlobStore,
  gauss: Record<string, Float64Array>,
  join: ReadonlyMap<number, { group: number; row: number }>,
  fem: Float64Array,
  lineMap: Int32Array,
  triMap: Int32Array,
): ContourShades {
  const plan = planFor(view, s, blobs);
  const key = `${view.joinKey}|${view.topology}|${mesh.triElement.id}`;
  let corner = corners.get(join);
  if (corner?.key !== key || corner.femIds !== fem) {
    const vn = mesh.vertexNodes;
    corner = {
      key,
      femIds: fem,
      line: vertexCorners(plan, join, fem, blobs.i32(mesh.lineElement), blobs.get(vn.line) as Float64Array, 2),
      tri: vertexCorners(plan, join, fem, blobs.i32(mesh.triElement), blobs.get(vn.tri) as Float64Array, 3),
    };
    corners.set(join, corner);
  }
  const r = applyPlan(
    plan,
    view.groups.map((g) => {
      const v = gauss[g.id];
      if (!(v instanceof Float64Array)) throw new Error(`element contour: the step data has no ${view.component.key} for group ${g.id}`);
      return v;
    }),
  );
  const clim = { min: view.clim.min, max: view.clim.max };
  return shades(cornerVertexValues(plan, r, corner.line), cornerVertexValues(plan, r, corner.tri), lineMap, triMap, clim, view.cmap, elementContourKey(view));
}
