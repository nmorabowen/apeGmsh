// The moves of the render contract (ADR 0145 D7): what a user, or the effects on a user's behalf, can do to the
// store, as data. `MOVES` has one entry per `Event["type"]`, and tsc refuses a table that misses one: a new event
// is either given a generator here or named as one that draws nothing, with the reason. `layers.test.ts` (C3) and,
// later, the scene oracles (O1-O3) replay these moves and compare the live scene with a fresh one.
//
// A generator reads the state it is about to move and returns concrete events, or null when it does not apply on
// this fixture (no groups, one step). It changes the state in most draws: it never proposes the value already
// there. `atomic` is the deterministic part (isolate, swap: one dispatch that rewrites the whole hidden list);
// `walk` is the seeded random part. Both are lazy, so each draw sees the state the previous move left.

import { fieldsOf, gaussFields } from "../../src/state/contour.ts";
import { collectResolvedPatterns } from "../../src/state/loadsCore.ts";
import { principalFieldsOf } from "../../src/state/selectors.ts";
import { vectorFieldsOf } from "../../src/state/vectors.ts";
import type { DeclPath, Event, PhaseKey, State } from "../../src/state/types.ts";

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

/** What a move does to the store: one or more events, dispatched in order before anything is compared. */
export interface Move {
  what: string;
  events: Event[];
}

export interface MoveCtx {
  /** the state the move starts from */
  state: State;
  rng: Rng;
}

/** Concrete events for a state, or null when the move does not apply to it. */
export type MoveGen = (c: MoveCtx) => Move | null;

const move = (what: string, ...events: Event[]): Move => ({ what, events });

/** A seed per fixture: the same walk is not replayed on every fixture. */
export function seedFor(seed: number, fixture: string): number {
  let h = seed >>> 0;
  for (let i = 0; i < fixture.length; i++) h = Math.imul(h ^ fixture.charCodeAt(i), 0x01000193) >>> 0;
  return h;
}

// ---------------------------------------------------------------------------
// The state a generator moves.

const groupsOf = (s: State): DeclPath[] => Object.values(s.decls).filter((d) => d.kind === "physical_group").map((d) => d.path);
const elementsOf = (s: State): readonly DeclPath[] => s.mesh?.elements ?? [];
const stagesOf = (s: State): number[] => s.results?.stages.map((g) => g.time.length) ?? [];
const sequenceStages = (s: State): number => (s.sequence.status === "ready" ? s.sequence.stages.rows.length : 0);

/** The results step shown, or null off the results phases. */
const shown = (s: State): { stage: number; step: number } | null => {
  const at = s.phase.at;
  return at?.kind === "results" ? { stage: at.stage, step: at.step } : null;
};
const at = (stage: number, step: number): Event => ({ type: "setPhase", at: { kind: "results", stage, step } });

/** The phases that are not results steps: geometry, the mesh, a stage of the sequence (the layers branch on them). */
const otherPhases = (s: State): PhaseKey[] =>
  s.phase.axis.filter((k) => k.kind !== "results" && JSON.stringify(k) !== JSON.stringify(s.phase.at));
const phaseName = (k: PhaseKey): string => (k.kind === "stage" ? `stage ${k.index}` : k.kind);

/** The elements a pick can name: the mesh's, as declarations of the loaded model. */
const declaredElements = (s: State): DeclPath[] => elementsOf(s).filter((d) => d in s.decls);
const pickOf = (decl: DeclPath) => ({ decl, at: null, nodes: null });

/**
 * The contour fields the stage shown offers (stage 0 off the results phases): the first two components of each nodal
 * field and of each element field that can be drawn. An element pick is answered in two turns (the join of its rows,
 * then the step read again with the component), so a walk compares only once both have landed (#3426).
 */
function contourPicks(s: State): { source: "nodal" | "element"; field: string; component: string }[] {
  const st = s.results?.stages[shown(s)?.stage ?? 0];
  if (!st || s.phase.at?.kind === "combination") return [];
  return [
    ...fieldsOf(st).flatMap((f) => f.components.slice(0, 2).map((c) => ({ source: "nodal" as const, field: f.name, component: c.key }))),
    ...gaussFields(st.gauss)
      .filter((f) => f.refused === null)
      .flatMap((f) => f.components.slice(0, 2).map((c) => ({ source: "element" as const, field: f.name, component: c.key }))),
  ];
}

/**
 * A value digest of the slices of the state the moves target (not their identity: a reducer that rebuilds an equal
 * object is not a change), so a walk can tell whether a move moved anything.
 */
export function digest(s: State): string {
  return JSON.stringify([
    s.phase.at, s.stage, s.deform, s.visibility.hidden, s.visibility.opacity, s.clip.planes, s.clip.cutFace, s.clip.applyCuts, s.contour.sourceUnits, s.contour.targetUnits,
    s.hinges, s.springs, s.cracks, s.principal, s.vectors, s.reactions, s.loads, s.supports, lineDiagramControls(s),
    s.visibility.colourBy, s.contour.source, s.contour.field, s.contour.component, s.contour.gauss, s.contour.range, s.contour.cmap, s.contour.levels,
    s.selection.decls, s.selection.nodes, s.selection.active, s.hover, s.nodes.on, s.nodes.size, s.gaussPoints.on, s.gaussPoints.size,
  ]);
}

/** The elements drawn while the hidden list is the complement of an isolate: null when it is not one. */
function isolatedElements(s: State): DeclPath[] | null {
  const all = elementsOf(s);
  const hidden = new Set(s.visibility.hidden);
  if (hidden.size === 0 || ![...hidden].every((h) => all.includes(h))) return null;
  const kept = all.filter((e) => !hidden.has(e));
  return kept.length > 0 ? kept : null;
}

/** The groups that are drawn while the hidden list is the complement of an isolate of groups (else none). */
function isolatedGroups(s: State): DeclPath[] {
  const groups = groupsOf(s);
  const hidden = new Set(s.visibility.hidden);
  if (hidden.size === 0 || ![...hidden].every((h) => groups.includes(h) || s.decls[h]?.element?.groups.length === 0)) return [];
  return groups.filter((g) => !hidden.has(g));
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

// ---------------------------------------------------------------------------
// The controls an overlay card sets, one event each. Every control a layer's key reads is listed, typed against the
// event, so a misspelt key or a value the event refuses does not compile.

type EventOf<T extends Event["type"]> = Extract<Event, { type: T }>;
/** The controls of event T and the values a move may set them to. */
type Controls<T extends Event["type"]> = { [K in Exclude<keyof EventOf<T>, "type">]?: readonly Exclude<EventOf<T>[K], undefined>[] };

interface Card<T extends Event["type"] = Event["type"]> {
  type: T;
  /** the state the card's events change (to compare a value with the one held) */
  held: (s: State) => object;
  controls: (s: State) => Controls<T>;
}
const card = <T extends Event["type"]>(c: Card<T>): Card => c as unknown as Card;

const SCALES = [0.5, 1, 2, 3] as const;
const HEADS = [6, 12, 20] as const;
const COMPONENTS = ["resultant", "xyz", "x", "y", "z"] as const;
const COLOR_BY = ["mono", "type", "magnitude"] as const;
const CMAPS = ["turbo", "viridis", "jet"] as const;
const BOOL = [true, false] as const;

/** The pattern keys the loads card can pick, as the state resolves them. */
const patternsOf = (s: State): string[] => collectResolvedPatterns(s).parsed.map((p) => p.entry.id);

export const CARDS: Card[] = [
  card({ type: "setSupports", held: (s) => s.supports, controls: (): Controls<"setSupports"> => ({ scale: SCALES }) }),
  card({
    type: "setPrincipal",
    held: (s) => s.principal,
    controls: (s): Controls<"setPrincipal"> => ({ scale: SCALES, thin: BOOL, head: ["axis", "arrow"], show: [[true, true, true], [true, false, false], [false, false, true]], cmap: CMAPS, field: [null, ...principalFieldsOf(s).map((f) => f.name)], headSize: HEADS }),
  }),
  card({
    type: "setCracks",
    held: (s) => s.cracks,
    controls: (): Controls<"setCracks"> => ({ minOpening: [0, 1e-6, 1e-3], minDamage: [0, 0.2, 0.5], aemField: ["damage", "crack_width", "state_code"], cmap: CMAPS, scale: SCALES, face: ["both", "plus", "minus"], style: ["lines", "ticks"] }),
  }),
  card({
    type: "setReactions",
    held: (s) => s.reactions,
    controls: (): Controls<"setReactions"> => ({ scale: SCALES, headSize: HEADS, colorBy: COLOR_BY, thin: BOOL, component: COMPONENTS, allNodes: BOOL, forces: BOOL, moments: BOOL }),
  }),
  card({ type: "setSprings", held: (s) => s.springs, controls: (): Controls<"setSprings"> => ({ scale: SCALES, headSize: HEADS, colorBy: ["mono", "magnitude"], thin: BOOL, component: COMPONENTS }) }),
  card({
    type: "setHinges",
    held: (s) => s.hinges,
    controls: (s): Controls<"setHinges"> => ({ colorBy: ["rotation", "moment", "capacity"], size: [8, 14, 22], end: ["i", "j"], axis: ["z", "y"], element: [null, ...elementsOf(s).slice(0, 3)] }),
  }),
  card({
    type: "setVectors",
    held: (s) => s.vectors,
    controls: (s): Controls<"setVectors"> => ({ scale: SCALES, headSize: HEADS, colorBy: COLOR_BY, thin: BOOL, component: COMPONENTS, field: [null, ...vectorFieldsOf(s).map((f) => f.name)] }),
  }),
  card({
    type: "setLoads",
    held: (s) => s.loads,
    controls: (s): Controls<"setLoads"> => {
      const ids = patternsOf(s);
      return {
        scale: SCALES,
        headSize: HEADS,
        thin: BOOL,
        colorBy: COLOR_BY,
        showNodalForces: BOOL,
        showNodalMoments: BOOL,
        showElementLoads: BOOL,
        showSp: BOOL,
        includeSupportReactions: BOOL,
        scaleBySeries: BOOL,
        selectedPatterns: [[], null, ids.slice(0, 1), ids],
        togglePattern: ids.slice(0, 2),
      };
    },
  }),
];

/** What a control is set to now, to compare a candidate with (a toggle has no held value). */
const heldValue = (c: Card, s: State, key: string): unknown => (c.held(s) as Record<string, unknown>)[key];
const same = (a: unknown, b: unknown): boolean => JSON.stringify(a) === JSON.stringify(b);

/** The values of one control that differ from what the card holds. */
function candidates(c: Card, s: State, key: string): unknown[] {
  const values = ((c.controls(s) as Record<string, readonly unknown[]>)[key] ?? []).filter((v) => !same(v, heldValue(c, s, key)));
  return values;
}

function setControl(c: Card, key: string, value: unknown): Move {
  return move(`${c.type} ${key}=${JSON.stringify(value)}`, { type: c.type, [key]: value } as unknown as Event);
}

/** One control of a card changed to a value it does not hold; the card turned on when off, now and then off. */
function tweak(c: Card): MoveGen {
  return (m) => {
    const held = c.held(m.state) as { on: boolean };
    if (!held.on) return move(`${c.type} on`, { type: c.type, on: true } as unknown as Event);
    if (m.rng() < 0.05) return move(`${c.type} off`, { type: c.type, on: false } as unknown as Event);
    const keys = Object.keys(c.controls(m.state)).filter((k) => candidates(c, m.state, k).length > 0);
    if (keys.length === 0) return null;
    const key = pick(m.rng, keys);
    return setControl(c, key, pick(m.rng, candidates(c, m.state, key)));
  };
}
const cardOf = (type: Event["type"]): Card => CARDS.find((c) => c.type === type)!;

/**
 * Every control of every card, set to values it does not hold and then put back, so a toggle goes off and on again and a
 * card that drew nothing in between draws again: the sweep that proves each control a layer's key reads is read. A
 * control with no held value (a pattern toggle) is toggled twice with the same value.
 */
export function* controlSweep(state: () => State): Generator<Move> {
  for (const c of CARDS) {
    yield move(`${c.type} on`, { type: c.type, on: true } as unknown as Event);
    for (const key of Object.keys(c.controls(state()))) {
      const original = heldValue(c, state(), key);
      const options = candidates(c, state(), key).slice(0, 2);
      if (options.length === 0) continue;
      if (original === undefined) {
        yield setControl(c, key, options[0]);
        yield setControl(c, key, options[0]);
        continue;
      }
      for (const v of options) yield setControl(c, key, v);
      yield setControl(c, key, original);
    }
  }
}

/**
 * A fixed script of the atomic moves: every step in order (a playback), a skip, every phase that is not a results
 * step and every stage selection (the layers branch on them), the contour units, the group isolates, isolates of single
 * elements one after another (each a same-size swap of the one before), exchanges of one member, and show all.
 */
export function* atomic(state: () => State): Generator<Move> {
  const rng = rngOf(0xa70);
  const ctx = (): MoveCtx => ({ state: state(), rng });
  const s0 = ctx().state;
  const n = stagesOf(s0);
  const first = shown(s0) ?? { stage: 0, step: 0 };
  for (let k = 0; k < (n[first.stage] ?? 0); k++) yield move(`step ${k}`, at(first.stage, k));
  const sk = ATOMIC.playbackSkip(ctx());
  if (sk) yield sk;
  for (const k of otherPhases(s0)) {
    yield move(`phase ${phaseName(k)}`, { type: "setPhase", at: k });
    for (let i = 0; i < sequenceStages(s0); i++) yield move(`select stage ${i} (${phaseName(k)})`, { type: "selectStage", index: i });
    yield move("clear stage", { type: "selectStage", index: null });
  }
  yield move("back to the results", at(first.stage, 0));
  for (let i = 0; i < sequenceStages(s0); i++) yield move(`select stage ${i}`, { type: "selectStage", index: i });
  yield move("clear stage", { type: "selectStage", index: null });
  for (const [source, target] of [["kN_m_s", "tf_m_s"], [null, "as_stored"], ["tf_m_s", "kN_m_s"]] as const) {
    yield move(`units ${source} -> ${target}`, { type: "setContourUnits", source, target });
  }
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
  // The sweep runs where the layers draw most: the last step, everything shown, the deformed shape on.
  const last = Math.max(0, (n[first.stage] ?? 1) - 1);
  yield move("last step", at(first.stage, last));
  if (state().visibility.hidden.length > 0) yield move("show all", { type: "showAll" });
  if (!state().deform.on) yield move("deformed shape on", { type: "setDeform", on: true });
  // The marker switches (no card in CARDS): off, then on, so a declared read of the switch is turned whatever a seeded
  // walk draws (ADR 0145 D7).
  for (const type of ["setNodes", "setGaussPoints"] as const) {
    yield move(`${type} off`, { type, on: false });
    yield move(`${type} on`, { type, on: true });
  }
  yield* controlSweep(state);
  yield* lineDiagramSweep(state);
}

// ---------------------------------------------------------------------------
// The line diagram's controls: each is an event of its own (not one card event with a key), so each has a generator.

const LD_SCALES = [0.5, 1, 2, 3] as const;
const LD_CMAPS = ["sign", "turbo", "viridis"] as const;
const LD_FIXED = { min: -2, max: 5 } as const;
type LineDiagramState = State["lineDiagram"];

/** The controls of the line diagram the user sets (not the effects' answers: its range, scan and beams). */
function lineDiagramControls(s: State): object {
  const { on, component, scale, plane, cmap, fill, flipSign, range, fixed } = s.lineDiagram;
  return { on, component, scale, plane, cmap, fill, flipSign, range, fixed };
}

/** One control of the line diagram: the events that set it to a value it does not hold, and the one that sets it back to `held`. */
interface LineDiagramControl {
  name: string;
  type: Event["type"];
  options: (s: State) => Event[];
  back: (held: LineDiagramState) => Event;
}

const LINE_DIAGRAM_CONTROLS: readonly LineDiagramControl[] = [
  {
    name: "component",
    type: "setLineDiagramComponent",
    options: (s) => (s.results?.stages[shown(s)?.stage ?? 0]?.lineStations ?? []).filter((k) => k === "N" || k === "Vy" || k === "Vz" || k === "T" || k === "My" || k === "Mz").filter((k) => k !== s.lineDiagram.component).map((component) => ({ type: "setLineDiagramComponent", component })),
    back: (h) => ({ type: "setLineDiagramComponent", component: h.component ?? "Mz" }),
  },
  { name: "scale", type: "setLineDiagramScale", options: (s) => LD_SCALES.filter((scale) => scale !== s.lineDiagram.scale).map((scale) => ({ type: "setLineDiagramScale", scale })), back: (h) => ({ type: "setLineDiagramScale", scale: h.scale }) },
  { name: "plane", type: "setLineDiagramPlane", options: (s) => (["local", "screen"] as const).filter((plane) => plane !== s.lineDiagram.plane).map((plane) => ({ type: "setLineDiagramPlane", plane })), back: (h) => ({ type: "setLineDiagramPlane", plane: h.plane }) },
  { name: "cmap", type: "setLineDiagramCmap", options: (s) => LD_CMAPS.filter((cmap) => cmap !== s.lineDiagram.cmap).map((cmap) => ({ type: "setLineDiagramCmap", cmap })), back: (h) => ({ type: "setLineDiagramCmap", cmap: h.cmap }) },
  { name: "fill", type: "setLineDiagramFill", options: (s) => [{ type: "setLineDiagramFill", fill: !s.lineDiagram.fill }], back: (h) => ({ type: "setLineDiagramFill", fill: h.fill }) },
  { name: "flip sign", type: "setLineDiagramFlipSign", options: (s) => ([null, true, false] as const).filter((flipSign) => flipSign !== s.lineDiagram.flipSign).map((flipSign) => ({ type: "setLineDiagramFlipSign", flipSign })), back: (h) => ({ type: "setLineDiagramFlipSign", flipSign: h.flipSign }) },
  {
    name: "range",
    type: "setLineDiagramRange",
    options: (s) => [
      ...(["step", "history"] as const).filter((range) => range !== s.lineDiagram.range).map((range): Event => ({ type: "setLineDiagramRange", range })),
      ...(s.lineDiagram.range === "fixed" ? [] : [{ type: "setLineDiagramRange", range: "fixed", fixed: LD_FIXED } as Event]),
    ],
    back: (h) => ({ type: "setLineDiagramRange", range: h.range, ...(h.fixed ? { fixed: h.fixed } : {}) }),
  },
];

/** A generator for one of the line diagram's controls: a value it does not hold, else null. */
const lineDiagramControl = (type: Event["type"]): MoveGen => (c) => {
  const k = LINE_DIAGRAM_CONTROLS.find((x) => x.type === type)!;
  const options = k.options(c.state);
  return options.length === 0 ? null : move(`line diagram ${k.name}`, pick(c.rng, options));
};

/** The line diagram card on, now and then off. */
const lineDiagramOn: MoveGen = (c) => {
  if (!c.state.lineDiagram.on) return move("line diagram on", { type: "setLineDiagram", on: true });
  return c.rng() < 0.1 ? move("line diagram off", { type: "setLineDiagram", on: false }) : null;
};

/** Every control of the line diagram, set to two values it does not hold and put back: the sweep that proves each is read. */
export function* lineDiagramSweep(state: () => State): Generator<Move> {
  // Off first when a seeded walk left it on, so "on" turns the switch whatever the walk drew (ADR 0145 D7).
  if (state().lineDiagram.on) yield move("line diagram off", { type: "setLineDiagram", on: false });
  yield move("line diagram on", { type: "setLineDiagram", on: true });
  for (const k of LINE_DIAGRAM_CONTROLS) {
    const held = state().lineDiagram;
    const options = k.options(state()).slice(0, 2);
    for (const e of options) yield move(`line diagram ${k.name}`, e);
    if (options.length > 0) yield move(`line diagram ${k.name} back`, k.back(held));
  }
}

// ---------------------------------------------------------------------------
// The section planes and the cut face: what the caps read (SceneInputs.planes) beside the drawn set and the positions.

/** The directions a plane is added or turned to: the axes and one oblique. */
const PLANE_NORMALS = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.31, 0.47, 0.83]] as const;
/** The most planes a walk adds (the renderer guarantees six). */
const MAX_WALK_PLANES = 3;

/** A plane of the state, or null with none. */
const planeOf = (c: MoveCtx) => (c.state.clip.planes.length === 0 ? null : pick(c.rng, c.state.clip.planes));

/** An offset along `normal` through the model, other than `held`: the plane sweeps the mesh's bounding sphere. */
function offsetFor(c: MoveCtx, normal: readonly number[], held: number): number {
  const m = c.state.mesh;
  if (!m) return held + 1;
  const along = normal[0]! * m.center[0] + normal[1]! * m.center[1] + normal[2]! * m.center[2];
  const unit = Math.hypot(normal[0]!, normal[1]!, normal[2]!) || 1;
  for (let i = 0; i < 8; i++) {
    const offset = (along + (2 * c.rng() - 1) * m.radius * 0.8 * unit) / unit;
    if (offset !== held) return offset;
  }
  return held + 1;
}

const clipMoves = {
  addClipPlane: (c) => (c.state.clip.planes.length >= MAX_WALK_PLANES ? null : move("add plane", { type: "addClipPlane", normal: pick(c.rng, PLANE_NORMALS) })),
  removeClipPlane: (c) => {
    const p = planeOf(c);
    return p ? move(`remove ${p.id}`, { type: "removeClipPlane", id: p.id }) : null;
  },
  setClipActive: (c) => {
    const p = planeOf(c);
    return p ? move(`${p.id} ${p.active ? "off" : "on"}`, { type: "setClipActive", id: p.id, active: !p.active }) : null;
  },
  setClipFlipped: (c) => {
    const p = planeOf(c);
    return p ? move(`flip ${p.id}`, { type: "setClipFlipped", id: p.id, flipped: !p.flipped }) : null;
  },
  setClipOffset: (c) => {
    const p = planeOf(c);
    if (!p) return null;
    const offset = offsetFor(c, p.normal, p.offset);
    return move(`${p.id} offset ${offset.toFixed(3)}`, { type: "setClipOffset", id: p.id, offset });
  },
  setClipNormal: (c) => {
    const p = planeOf(c);
    if (!p) return null;
    const options = PLANE_NORMALS.filter((n) => !same(n, p.normal));
    const normal = pick(c.rng, options);
    return move(`${p.id} normal ${normal}`, { type: "setClipNormal", id: p.id, normal });
  },
  setClipPose: (c) => {
    const p = planeOf(c);
    if (!p) return null;
    const normal = pick(c.rng, PLANE_NORMALS.filter((n) => !same(n, p.normal)));
    return move(`${p.id} pose ${normal}`, { type: "setClipPose", id: p.id, normal, offset: offsetFor(c, normal, p.offset) });
  },
  setApplyCuts: (c) => move(`apply cuts ${c.state.clip.applyCuts ? "off" : "on"}`, { type: "setApplyCuts", on: !c.state.clip.applyCuts }),
  setCutFace: (c) => move(`cut face ${c.state.clip.cutFace ? "off" : "on"}`, { type: "setCutFace", on: !c.state.clip.cutFace }),
  // The events that replace the clip state and move no plane (ADR 0145 S5: the caps' cut is the half-spaces, not the state's identity).
  setShowGizmos: (c) => move(`gizmos ${c.state.clip.showGizmos ? "off" : "on"}`, { type: "setShowGizmos", on: !c.state.clip.showGizmos }),
  setClipGizmo: (c) => {
    const p = planeOf(c);
    return p ? move(`${p.id} gizmo ${p.gizmo ? "off" : "on"}`, { type: "setClipGizmo", id: p.id, visible: !p.gizmo }) : null;
  },
  setShowGrid: (c) => move(`grid ${c.state.clip.showGrid ? "off" : "on"}`, { type: "setShowGrid", on: !c.state.clip.showGrid }),
  // No fixture has a building view, so the reducer refuses: the notice is set and no plane moves.
  setBuildingOtherSide: (c) => move("other side (refused)", { type: "setBuildingOtherSide", on: true }),
  setOpacity: (c) => {
    const value = pick(c.rng, [0, 0.2, 1].filter((v) => v !== c.state.visibility.opacity));
    return move(`opacity ${value}`, { type: "setOpacity", value });
  },
} satisfies Partial<Record<Event["type"], MoveGen>>;

const moves = {
  ...clipMoves,
  setPhase: (c) => {
    const here = shown(c.state);
    const n = stagesOf(c.state);
    const r = c.rng();
    // Geometry, the mesh or a stage of the sequence: the phases a layer draws differently.
    const others = otherPhases(c.state);
    if (r < 0.15 && others.length > 0) {
      const k = pick(c.rng, others);
      return move(`phase ${phaseName(k)}`, { type: "setPhase", at: k });
    }
    if (n.length === 0) return null;
    // Next step in the stage (playback), a skip burst, a jump, or another stage.
    if (here && r < 0.5 && here.step + 1 < (n[here.stage] ?? 0)) return move(`step ${here.step + 1}`, at(here.stage, here.step + 1));
    if (r < 0.62) {
      const sk = ATOMIC.playbackSkip(c);
      if (sk) return sk;
    }
    const stage = r < 0.8 && n.length > 1 ? int(c.rng, n.length) : (here?.stage ?? 0);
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
  setReference: (c) => {
    const here = shown(c.state);
    if (c.state.reference !== null && (!here || int(c.rng, 2) === 0)) return move("unpin the reference", { type: "setReference", at: null });
    return here ? move(`pin ${here.stage}/${here.step}`, { type: "setReference", at: { stage: here.stage, step: here.step } }) : null;
  },
  selectStage: (c) => {
    const n = sequenceStages(c.state);
    if (n === 0) return null;
    const options = [null, ...Array(n).keys()].filter((k) => k !== c.state.stage);
    const index = pick(c.rng, options);
    return move(`select stage ${index}`, { type: "selectStage", index });
  },
  setContourUnits: (c) => {
    const ids = [null, "kN_m_s", "tf_m_s", "kgf_m_s"] as const;
    const targets = ["as_stored", "kN_m_s", "tf_m_s"] as const;
    const target = pick(c.rng, targets.filter((t) => t !== c.state.contour.targetUnits));
    const source = pick(c.rng, ids.filter((t) => t !== c.state.contour.sourceUnits));
    return move(`units ${source} -> ${target}`, { type: "setContourUnits", source, target });
  },
  setDeform: (c) => move(`deformed shape ${c.state.deform.on ? "off" : "on"}`, { type: "setDeform", on: !c.state.deform.on }),
  setDeformScale: (c) => {
    const cur = c.state.deform.scale;
    const clamp = (x: number) => Math.min(100, Math.max(0.01, x));
    const next = clamp(cur * pick(c.rng, [0.5, 2, 3]));
    return move(`scale ${next}`, { type: "setDeformScale", scale: next === cur ? clamp(cur / 2) : next });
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

  setSupports: tweak(cardOf("setSupports")),
  setPrincipal: tweak(cardOf("setPrincipal")),
  setCracks: tweak(cardOf("setCracks")),
  setReactions: tweak(cardOf("setReactions")),
  setHinges: tweak(cardOf("setHinges")),
  setSprings: tweak(cardOf("setSprings")),
  setVectors: tweak(cardOf("setVectors")),
  setLoads: tweak(cardOf("setLoads")),

  setLineDiagram: lineDiagramOn,

  // The node markers (a registered layer, renderer/nodeLayer.ts): on, now and then off; their size.
  setNodes: (c) => {
    if (!c.state.nodes.on) return move("node markers on", { type: "setNodes", on: true });
    return c.rng() < 0.1 ? move("node markers off", { type: "setNodes", on: false }) : null;
  },
  setNodeSize: (c) => {
    const size = pick(c.rng, [4, 8, 14].filter((v) => v !== c.state.nodes.size));
    return move(`node size ${size}`, { type: "setNodeSize", size });
  },
  // The Gauss point and station markers (a registered layer, renderer/gauss.ts): on, now and then off; their size.
  setGaussPoints: (c) => {
    if (!c.state.gaussPoints.on) return move("Gauss points on", { type: "setGaussPoints", on: true });
    return c.rng() < 0.1 ? move("Gauss points off", { type: "setGaussPoints", on: false }) : null;
  },
  setGaussSize: (c) => {
    const size = pick(c.rng, [4, 8, 14].filter((v) => v !== c.state.gaussPoints.size));
    return move(`Gauss size ${size}`, { type: "setGaussSize", size });
  },
  // The contour (the caps colour by it; the deformed shape and the line diagram read its source).
  setColourBy: (c) => {
    const by = pick(c.rng, (["group", "role", "contour"] as const).filter((b) => b !== c.state.visibility.colourBy));
    return move(`colour by ${by}`, { type: "setColourBy", by });
  },
  setContourField: (c) => {
    const options = contourPicks(c.state).filter((p) => !(p.source === c.state.contour.source && p.field === c.state.contour.field && p.component === c.state.contour.component));
    if (options.length === 0) return null;
    const p = pick(c.rng, options);
    return move(`contour ${p.source} ${p.field}/${p.component}`, { type: "setContourField", ...p });
  },
  setContourGauss: (c) => {
    const mode = pick(c.rng, (["cell", "cell_averaged", "node", "node_discrete"] as const).filter((m) => m !== c.state.contour.gauss));
    return move(`contour Gauss ${mode}`, { type: "setContourGauss", mode });
  },
  setContourRange: (c) => {
    const range = pick(c.rng, (["history", "step", "fixed"] as const).filter((r) => r !== c.state.contour.range));
    return move(`contour range ${range}`, range === "fixed" ? { type: "setContourRange", range, fixed: { min: 0, max: 1 } } : { type: "setContourRange", range });
  },
  setContourCmap: (c) => {
    const cmap = pick(c.rng, CMAPS.filter((m) => m !== c.state.contour.cmap));
    return move(`contour cmap ${cmap}`, { type: "setContourCmap", cmap });
  },
  setContourLevels: (c) => {
    const levels = pick(c.rng, [0, 5, 10].filter((l) => l !== c.state.contour.levels));
    return move(`contour levels ${levels}`, { type: "setContourLevels", levels });
  },
  // The theme (every layer re-colours; a walk needs the harness's theme target, contour/harness.ts withThemeTarget).
  setTheme: (c) => {
    const theme = c.state.theme === "dark" ? "light" : "dark";
    return move(`theme ${theme}`, { type: "setTheme", theme });
  },
  // The variants difference: only with a compare set open (no contract fixture has one; layerReads.test.ts opens vu10's).
  setDifference: (c) => {
    if (c.state.variants.compare?.status !== "open") return null;
    const on = !c.state.variants.difference;
    return move(`difference ${on ? "on" : "off"}`, { type: "setDifference", on });
  },
  setReferenceGhost: (c) => move(`reference ghost ${c.state.deform.ghost ? "off" : "on"}`, { type: "setReferenceGhost", on: !c.state.deform.ghost }),
  // The switches the reference ghost is built and shown by (ADR 0145 S8a), beside the opacity.
  setEdges: (c) => move(`edges ${c.state.visibility.edges ? "off" : "on"}`, { type: "setEdges", on: !c.state.visibility.edges }),
  toggleExtrudeFrames: (c) => move(`extrude frames ${c.state.visibility.extrudeFrames ? "off" : "on"}`, { type: "toggleExtrudeFrames", on: !c.state.visibility.extrudeFrames }),
  toggleShowOffsets: (c) => move(`frame offsets ${c.state.visibility.showOffsets ? "off" : "on"}`, { type: "toggleShowOffsets", on: !c.state.visibility.showOffsets }),

  // The selection and the hover (the line diagram draws the selected and hovered elements' diagrams).
  hover: (c) => {
    const decls = declaredElements(c.state);
    if (c.state.hover !== null && c.rng() < 0.3) return move("hover off", { type: "hover", at: null });
    return decls.length ? move("hover", { type: "hover", at: pickOf(pick(c.rng, decls)) }) : null;
  },
  select: (c) => {
    const decls = declaredElements(c.state);
    return decls.length ? move("select", { type: "select", pick: pickOf(pick(c.rng, decls)) }) : null;
  },
  selectAdd: (c) => {
    const decls = declaredElements(c.state);
    return decls.length ? move("select add", { type: "selectAdd", pick: pickOf(pick(c.rng, decls)) }) : null;
  },
  selectDecls: (c) => {
    const decls = declaredElements(c.state);
    return decls.length ? move("select elements", { type: "selectDecls", decls: sample(c.rng, decls, Math.min(decls.length, 1 + int(c.rng, 3))) }) : null;
  },
  clearSelection: (c) => (c.state.selection.decls.length || c.state.selection.nodes.length ? move("clear selection", { type: "clearSelection" }) : null),
  // ADR 0145 S8c: the node selection, drawn by the highlight layer and dimming every drawing of the mesh. Tags from 1 to
  // the model's node count (gmsh numbers its nodes from 1; a tag the mesh does not hold is drawn as nothing and still dims).
  selectNodes: (c) => {
    const n = c.state.artifacts.model?.counts.nodes ?? 0;
    if (!n) return null;
    const held = c.state.selection.nodes;
    if (held.length && c.rng() < 0.3) return move("unselect nodes", { type: "selectNodes", tags: [...held], mode: "remove" });
    const tags = Array.from({ length: 1 + int(c.rng, 3) }, () => 1 + int(c.rng, n));
    const mode = pick(c.rng, ["replace", "add", "toggle"] as const);
    return move(`select nodes (${mode})`, { type: "selectNodes", tags, mode });
  },
  undoSelection: () => move("undo selection", { type: "undoSelection" }),
  redoSelection: () => move("redo selection", { type: "redoSelection" }),

  setLineDiagramComponent: lineDiagramControl("setLineDiagramComponent"),
  setLineDiagramScale: lineDiagramControl("setLineDiagramScale"),
  setLineDiagramPlane: lineDiagramControl("setLineDiagramPlane"),
  setLineDiagramCmap: lineDiagramControl("setLineDiagramCmap"),
  setLineDiagramFill: lineDiagramControl("setLineDiagramFill"),
  setLineDiagramFlipSign: lineDiagramControl("setLineDiagramFlipSign"),
  setLineDiagramRange: lineDiagramControl("setLineDiagramRange"),
} satisfies Partial<Record<Event["type"], MoveGen>>;

// ---------------------------------------------------------------------------
// The table. A `skip` names why no layer can see the event; the walk never draws it.

/** No state a mesh-overlay layer or the scene reads changes (a panel's own state, a window, a query). */
const UI = "UI only: ";
/** The answer to a read, a scan or a request the effects made: a user move cannot produce it alone, replays carry it. */
const ANSWER = "effects answer: ";
/** The file set itself changes; the fixtures are fixed here, and S1's re-read moves open them again. */
const FILES = "file lifecycle: ";
/**
 * Drawn by the viewport itself (ADR 0145 S8): the event writes no path a registered layer declares, which
 * test/contract/layerReads.test.ts checks on a sample of each such event.
 */
export const VIEWPORT = "viewport-drawn, writes no path a registered layer reads (joins in S8): ";
/** A registered layer reads what it writes, but no fixture here can produce it; the reads are probed as states. */
const NO_FIXTURE = "no fixture here produces it: ";
/** Drawn by a layer outside C3's overlays (AEM, particles, building marks); joins when it does (S1). */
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
  layerFailures: { skip: UI + "the viewport's word on the layers it could not draw, shown in the banner" },
  zoneRefused: { skip: FILES + "a refused zone, shown in the banner" },
  select: moves.select,
  selectAdd: moves.selectAdd,
  selectDecls: moves.selectDecls,
  clearSelection: moves.clearSelection,
  setWorkspaceKind: { skip: UI + "the sets panel's Nodes / Elements toggle" },
  selectNodes: moves.selectNodes,
  undoSelection: moves.undoSelection,
  redoSelection: moves.redoSelection,
  setSelectThrough: { skip: UI + "a selection mode, no scene state" },
  setSelectLasso: { skip: UI + "a selection mode, no scene state" },
  selectSet: { skip: NO_FIXTURE + "a sets workspace row; it resolves to selectDecls or selectNodes, which are moves or a sampled skip" },
  hover: moves.hover,
  setHidden: moves.setHidden,
  isolate: moves.isolate,
  showAll: moves.showAll,
  setEdges: moves.setEdges,
  setOpacity: moves.setOpacity,
  setColourBy: moves.setColourBy,
  toggleExtrudeFrames: moves.toggleExtrudeFrames,
  toggleShowOffsets: moves.toggleShowOffsets,
  setNodes: moves.setNodes,
  setNodeSize: moves.setNodeSize,
  setGaussPoints: moves.setGaussPoints,
  setGaussSize: moves.setGaussSize,
  gaussMeasured: { skip: ANSWER + "the viewport's count of the Gauss markers it placed" },
  setPhase: moves.setPhase,
  inspectorPin: { skip: UI + "the inspector's pins" },
  inspectorUnpin: { skip: UI + "the inspector's pins" },
  requestSource: { skip: UI + "go to source, answered by the effects" },
  sourceResult: { skip: ANSWER + "go to source" },
  frameSelection: { skip: UI + "moves the camera, which is outside the scene digest (ADR 0145 D4)" },
  setTheme: moves.setTheme,
  selectStage: moves.selectStage,

  // results.ts
  setResultStep: moves.setResultStep,
  setReference: moves.setReference,
  resultsLoaded: { skip: FILES + "a results file was read" },
  resultStep: { skip: ANSWER + "the effects' status of the step read" },
  particleSetNamed: { skip: OTHER + "particles" },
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
  setDifference: moves.setDifference,
  differenceRead: { skip: ANSWER + "the difference's read" },
  compareModelRead: { skip: ANSWER + "the compare model's read" },
  compareUserRead: { skip: ANSWER + "the compare user read" },
  showCompareUser: { skip: NO_FIXTURE + "a compare user result needs a compare variant; layerReads.test.ts probes it as a state" },
  compareUserResultRead: { skip: ANSWER + "a compare user result's read" },

  // workspace.ts
  workspaceReading: { skip: ANSWER + "the sets panel's read" },
  workspaceRead: { skip: ANSWER + "the sets panel's read" },
  workspaceSave: { skip: UI + "a sets panel edit, carried to main" },
  workspaceSaved: { skip: ANSWER + "main's answer to a sets panel edit" },
  workspacePreview: { skip: UI + "a sets panel preview" },
  dismissWorkspaceAside: { skip: UI + "a banner" },

  // contour.ts
  setContourField: moves.setContourField,
  setContourGauss: moves.setContourGauss,
  contourElementJoin: { skip: ANSWER + "the effects' join of the contour's element rows" },
  jobStatus: { skip: ANSWER + "job status (ADR 0145 D5), changes no scene input; skip proof lands with SceneInputs in S2" },
  setContourRange: moves.setContourRange,
  setContourCmap: moves.setContourCmap,
  setContourLevels: moves.setContourLevels,
  setContourUnits: moves.setContourUnits,
  contourStepRange: { skip: ANSWER + "the effects' range of the step shown" },
  contourScan: { skip: ANSWER + "the effects' history scan" },

  // deform.ts
  setDeform: moves.setDeform,
  setDeformScale: moves.setDeformScale,
  setReferenceGhost: moves.setReferenceGhost,
  deformMeasured: { skip: ANSWER + "the effects' count of nodes with no displacement" },

  // clip.ts
  addClipPlane: moves.addClipPlane,
  removeClipPlane: moves.removeClipPlane,
  setClipActive: moves.setClipActive,
  setClipFlipped: moves.setClipFlipped,
  setClipOffset: moves.setClipOffset,
  setClipNormal: moves.setClipNormal,
  setApplyCuts: moves.setApplyCuts,
  setClipPose: moves.setClipPose,
  setShowGizmos: moves.setShowGizmos,
  setClipGizmo: moves.setClipGizmo,
  setCutFace: moves.setCutFace,
  chooseBuildingView: { skip: NO_FIXTURE + "a building view is section planes (building.ts); its cuts only trim the caps, and no fixture here has a building registration (test/building/fixture.test.ts holds the trim)" },
  clearBuildingView: { skip: NO_FIXTURE + "a building view is section planes (building.ts); its cuts only trim the caps, and no fixture here has a building registration (test/building/fixture.test.ts holds the trim)" },
  setBuildingDepth: { skip: NO_FIXTURE + "a building view is section planes (building.ts); its cuts only trim the caps, and no fixture here has a building registration (test/building/fixture.test.ts holds the trim)" },
  setBuildingOffset: { skip: NO_FIXTURE + "a building view is section planes (building.ts); its cuts only trim the caps, and no fixture here has a building registration (test/building/fixture.test.ts holds the trim)" },
  setBuildingOtherSide: moves.setBuildingOtherSide,
  setShowGrid: moves.setShowGrid,

  // lineDiagram.ts
  setLineDiagram: moves.setLineDiagram,
  setLineDiagramComponent: moves.setLineDiagramComponent,
  setLineDiagramScale: moves.setLineDiagramScale,
  setLineDiagramPlane: moves.setLineDiagramPlane,
  setLineDiagramCmap: moves.setLineDiagramCmap,
  setLineDiagramFill: moves.setLineDiagramFill,
  setLineDiagramFlipSign: moves.setLineDiagramFlipSign,
  setLineDiagramRange: moves.setLineDiagramRange,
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

  // bug.ts
  saveBug: { skip: UI + "the bug report" },
  bugStatus: { skip: ANSWER + "the bug report" },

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
