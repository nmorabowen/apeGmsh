// The particle reads, as Jobs (ADR 0145 D5, S9g and S9h): the index the set calls for (the results' particle
// stages, else the seeded set), the frame the state names (one output of one stage, coloured by a field or by
// body), the picked particles at the output shown, and their history of one field.
// What the jobs replaced in effects.ts and effects/particlePicks.ts: `fetchParticleFrame` with its
// `particleSeq` latest-wins counter, `particleKey` and `particleRead` (the remembered last key and read),
// `ParticlePickFeed` with its `pickKey`, `historyKey` and `historySeq`, and the three `queueMicrotask`s that
// started the reads (so a burst of scrubs or picks asked main for every output it passed). S9h: the index read
// (`syncParticles`, `readParticleIndex`, `particleToken`, `particleFor`, a `queueMicrotask` each way), and the two
// fields the index owned, `particleGen` and `particleSetData`, which are now what the index's landing holds.
//
// The index job reports to the state's own slot too (`s.particles`: loading, ready, failed, its key the source
// and path). Its landing (`ParticleIndexData.of`) is the read generation and the seeded set, read whole, for
// the stages the state holds: the three jobs ask it for `p.stages`, which every key names (`invalidatedBy`), so
// what they read from the effects is a function of the state. A landing is dropped when its index is read again
// or the particles close, and the last output read is kept for a landing, so a closed set's arrays go with it.
//
// Each job's status is the state's own slot, carried by the job's `key` field: `particles.frame` (the frame
// jobs's), `particles.pickInfo` and `particles.historyData`. `begin` puts the request there as loading,
// `deliver` its outcome, `clear` empties the slot when nothing is wanted, so the store never holds a status
// for a request that is not the one shown.
//
// The frame job's value is the frame the viewport draws, made from the read: a change of look (body colour,
// hidden bodies, picks, theme, colormap) is another key and so another run, which takes the output read last
// from `memo` (a synchronous run, no loading) and reads nothing. The read is replaced with the particle index
// (`particles.stages`: a file read again disposes the stage's buffers). The push to the viewport stays
// `Effects.syncParticleFrame`'s: it draws the job's value, never reads.
//
// The index job asks the state alone: the set's particle file is `particleSet`, named by the effects when a set is opened.
//
// Rules that changed with the port, each toward "A -> B -> A equals a fresh run at A":
// - a read that failed says why for its key (the slot's `error`), and is forgotten with the key;
// - a read replaced in the tick it was asked never asks main (a burst of scrubs asks for the last output only);
// - the index is read again only for the file it was read from: a seeded set is not read again when the results
//   are (its key names the results' object only for the results' own particles, `identity`);
// - a read of the index that fails is the particles' `failed` status with its reason, and stands while its key
//   holds; a read replaced in the tick it was asked never asks main;
// - the points turned off (or no output to draw) take the frame's slot with them: no stale "loading", and no
//   count of drawn particles for a layer that draws none; the picks and history slots go with the pick list.

import type { Store } from "../state/store.ts";
import { historyFieldOf } from "../state/particlePick.ts";
import type { Event, ParticleHistoryData, ParticlePickInfo, ParticleStageInfo, ParticlesState, State } from "../state/types.ts";
import type { ParticleFrame } from "../renderer/particles.ts";
import type { Bridge, FrameTarget } from "./bridge.ts";
import { Refusal, type JobSpec } from "./job.ts";
import { shownParticles, type ParticleLookAsked } from "./particlePicks.ts";

/** The seeded set, read whole. */
interface SetData {
  path: string;
  ids: Float64Array;
  positions: Float64Array;
  values: Record<string, Float64Array>;
}

/** What an index read left for the stages the state holds: the read generation, and the seeded set read whole (null for results' particles). */
interface ParticleLanding {
  readonly stages: ParticleStageInfo[];
  readonly gen: number;
  readonly setData: SetData | null;
}

/** The landing of the index the state holds, if the stages are the ones it landed. */
interface ParticleIndexData {
  of(stages: ParticleStageInfo[]): ParticleLanding | null;
}

/** What the jobs read from the effects beside the state: the landing of the index, the frame target. */
interface ParticleInputs {
  index: ParticleIndexData;
  target: () => FrameTarget | null;
}

/** The index the set calls for: the source and the path, as the index job's key and the state's own slot say them. */
const indexKey = (source: ParticlesState["source"], path: string): string => JSON.stringify([source, path]);
const indexOf = (key: string): { source: ParticlesState["source"]; path: string } => {
  const [source, path] = JSON.parse(key) as [ParticlesState["source"], string];
  return { source, path };
};

/** Whether the results are being read (opened, or stale and to be read again): the particles follow them once they are settled, and are left as they are till then. */
export function particleIndexWaits(s: State): boolean {
  const r = s.artifacts.results;
  return r !== null && r !== undefined && (r.status === "opened" || (r.status === "ready" && r.stale));
}

/** The index wanted: the results' particle stages, else the set's seeded set (`particleSet`), else none. */
export function particleIndexKey(s: State): string | null {
  const r = s.artifacts.results;
  if (r?.status === "ready" && s.results && s.results.stages.some((st) => st.unread.some((u) => u.startsWith("ON_PARTICLES")))) return indexKey("results", s.results.path);
  return s.particleSet !== null ? indexKey("set", s.particleSet) : null;
}

/** An index read as main answers it, with its generation (the stage buffers of a read again are others). */
export interface ParticleIndexRead {
  stages: ParticleStageInfo[];
  unread: ParticlesState["unread"];
  gen: number;
}

/** A failure of a file that changed under the read: it is told to the state (`fileChanged`) after the failure, so the file is indexed again. */
class ChangedRefusal extends Refusal {}

/** The index job, with the landing of what it read (the state's stages hold the ones it landed). */
export function particleIndexJob(store: Store, bridge: Bridge): { spec: JobSpec<ParticleIndexRead>; index: ParticleIndexData } {
  let generation = 0;
  let active: { key: string; cancelled: boolean } | null = null;
  /** What the state holds of the last index that landed: replaced when another is read, dropped when the particles close. */
  let landing: ParticleLanding | null = null;
  /** The seeded set of a read that has not landed: a read that does not is not kept (the job keeps the small read). */
  const seeded = new WeakMap<ParticleIndexRead, SetData>();
  /**
   * What a seeded set was read for: replaced when the slot leaves the set (the particles close, another index
   * begins), so asked again it is read again. Its arrays are not kept (a landing is dropped with its index), so
   * the job's kept value is never served for a slot that moved on: begin would not run and nothing would land.
   */
  let epoch = {};
  const spec: JobSpec<ParticleIndexRead> = {
    name: "particleIndex",
    // `particleIndexKey`'s reads, and the file indexed (the results' particles are read again with the results): probed in particleIndexSpec.test.ts.
    reads: ["artifacts.results", "results", "particleSet"],
    invalidatedBy: [],
    // The results' own particles are read again when the results are; a seeded set when the slot left it, never for the results.
    identity: (s, key) => (key === null ? null : indexOf(key).source === "results" ? s.results : epoch),
    key: particleIndexKey,
    run: (_s, key) => {
      const { source, path } = indexOf(key);
      const me = { key, cancelled: false };
      active = me;
      return (async (): Promise<ParticleIndexRead> => {
        // Past the listener, as the read always started: a burst in one tick asks main for the last index only.
        await undefined;
        if (me.cancelled) throw new Refusal("the particle index read was stopped");
        if (source === "results") {
          if (typeof bridge.particleIndex !== "function") throw new Refusal("this build's bridge has no particle reader (main's particles:index)");
          const res = await bridge.particleIndex(path).catch((err: unknown) => ({ ok: false as const, error: caught(err) }));
          if (active === me) active = null;
          if (me.cancelled) throw new Refusal("the particle index read was stopped");
          if (!res.ok) throw "changed" in res && res.changed ? new ChangedRefusal(res.error) : new Refusal(res.error);
          return { stages: res.stages, unread: res.unread, gen: ++generation };
        }
        if (typeof bridge.particleSet !== "function") throw new Refusal("this build's bridge has no particle-set reader (main's particles:set)");
        const res = await bridge.particleSet().catch((err: unknown) => ({ ok: false as const, error: caught(err) }));
        if (active === me) active = null;
        if (me.cancelled) throw new Refusal("the particle index read was stopped");
        if (!res.ok) throw new Refusal(res.error);
        const read: ParticleIndexRead = { stages: [res.stage], unread: [], gen: ++generation };
        seeded.set(read, { path: res.path, ids: res.ids, positions: res.positions, values: res.values });
        return read;
      })();
    },
    // One try: a file main refused is the particles' `failed` status; the file read again, or another key, asks afresh.
    attempts: 1,
    what: "the particle index read threw",
    slot: (s) => (s.particles ? { key: indexKey(s.particles.source, s.particles.path), status: s.particles.status, ...(s.particles.error !== null ? { reason: s.particles.error } : {}) } : null),
    begin: (key) => {
      // The index being read again is not the one the state holds: nothing is drawn from the last one.
      landing = null;
      const at = indexOf(key);
      // Another index replaces the slot: a seeded set kept by the job is no longer the one the state holds.
      if (at.source !== "set") epoch = {};
      return [{ type: "particlesOpened", ...at }];
    },
    deliver: (key, o) => {
      const { source, path } = indexOf(key);
      const p = store.get().particles;
      if (!p || p.source !== source || p.path !== path) return [];
      if (!o.ok) return [{ type: "particlesFailed", path, error: o.reason }, ...(o.cause instanceof ChangedRefusal ? ([{ type: "fileChanged", path }] as Event[]) : [])];
      landing = { stages: o.value.stages, gen: o.value.gen, setData: seeded.get(o.value) ?? null };
      seeded.delete(o.value);
      return [{ type: "particlesLoaded", source, path, stages: o.value.stages, unread: o.value.unread }];
    },
    clear: (s) => {
      landing = null;
      epoch = {};
      return s.particles ? [{ type: "particlesClosed" }] : [];
    },
    abandon: (key) => {
      if (active?.key !== key) return;
      active.cancelled = true;
      active = null;
    },
  };
  return { spec, index: { of: (stages) => (landing !== null && landing.stages === stages ? landing : null) } };
}

/** The ready stage the particles show, or null. */
function stageShown(s: State): { p: ParticlesState; st: ParticleStageInfo } | null {
  const p = s.particles;
  const st = p?.status === "ready" ? p.stages[p.stage] : undefined;
  return p && st ? { p, st } : null;
}

const colourKey = (c: { field: string; component: number } | null): string => (c ? `${c.field}/${c.component}` : "plain");

const lookOf = (s: State, p: ParticlesState): ParticleLookAsked => ({ byBody: p.byBody, hidden: p.hidden, picked: p.picked, theme: s.theme === "light" ? "light" : "dark" });

/** The frame wanted: the output of the stage, how it is coloured and looked at; null when nothing is drawn (the points off, a stage with no output). */
export function particleFrameKey(s: State): string | null {
  const w = stageShown(s);
  if (!w || !w.p.on || w.st.nOutputs === 0) return null;
  const { p, st } = w;
  return `${p.source}|${p.path}|${st.id}|${p.stage}|${p.output}|${colourKey(p.colour)}|${p.grid}|${s.contour.cmap}|${JSON.stringify(lookOf(s, p))}`;
}

/** The picked particles wanted: the output shown and the pick list; null with no pick. */
export function particlePickKey(s: State): string | null {
  const w = stageShown(s);
  return w && w.p.picked.length > 0 ? JSON.stringify([w.p.source, w.p.path, w.st.id, w.p.stage, w.p.output, w.p.picked]) : null;
}

/** The history wanted: the pick list and the field plotted (not the output shown); null with no pick or no field. */
export function particleHistoryKey(s: State): string | null {
  const w = stageShown(s);
  const field = w ? historyFieldOf(w.p) : null;
  return w && field !== null && w.p.picked.length > 0 ? JSON.stringify([w.p.source, w.p.path, w.st.id, w.p.stage, w.p.picked, field.field]) : null;
}

/** The frame the viewport draws, with what the state says of it. */
export interface ParticleFrameRead {
  /** `fit` is false: the effects decide it when they push (the first frame of a set with no mesh) */
  frame: ParticleFrame;
  count: number;
  noValue: number;
  range: { min: number; max: number } | null;
}

/** One output as read (before the hidden bodies are dropped), kept for the key it was read for. */
interface OutputRead {
  positions: Float64Array;
  values: Float64Array | null;
  nComp: number;
  ids: Float64Array;
  bodies: Int32Array | null;
}

const caught = (err: unknown): string => (err instanceof Error ? err.message : String(err));

/** A read of the status slot: a key reported with its status. */
function statusOf(info: { key?: string; status: "loading" | "ready" | "failed"; error: string | null } | null | undefined) {
  return info?.key === undefined ? null : { key: info.key, status: info.status, ...(info.error !== null ? { reason: info.error } : {}) };
}

/** The frame job over the bridge's output reader. */
export function particleFrameJob(store: Store, bridge: Bridge, inputs: ParticleInputs): JobSpec<ParticleFrameRead> {
  /** The request main echoes: what an answer answers. */
  let asked = 0;
  /** The read out, stopped when its key stops being wanted. */
  let active: { key: string; cancelled: boolean } | null = null;
  /** The output read last, for the index it was read from: a change of look draws it again, a file read again does not. It goes with its landing. */
  const memos = new WeakMap<ParticleLanding, { key: string; read: OutputRead }>();
  const info = (key: string, status: "loading" | "ready" | "failed", error: string | null, count = 0, noValue = 0, range: { min: number; max: number } | null = null): Event | null => {
    const w = stageShown(store.get());
    // The slot reports the key still wanted: a state that has moved on takes no report for the old one.
    if (!w || particleFrameKey(store.get()) !== key) return null;
    return { type: "particleFrame", frame: { key, stage: w.p.stage, output: w.p.output, status, error, count, noValue, range } };
  };
  const events = (e: Event | null): Event[] => (e ? [e] : []);
  return {
    name: "particleFrame",
    // `particleFrameKey`'s reads and the run's: probed in test (e) in test/contract/particles.test.ts.
    reads: ["particles.status", "particles.source", "particles.path", "particles.stage", "particles.output", "particles.on", "particles.colour", "particles.grid", "particles.byBody", "particles.hidden", "particles.picked", "particles.stages", "contour.cmap", "theme"],
    // The key names the output, its colour and look; only the index read again (the stages replaced) is the same key on other data.
    invalidatedBy: ["particles.stages"],
    key: particleFrameKey,
    run: (s, key) => {
      const w = stageShown(s);
      if (!w || particleFrameKey(s) !== key) throw new Refusal("the particle frame asked for is no longer the one shown");
      const { p, st } = w;
      const landing = inputs.index.of(p.stages);
      if (landing === null) throw new Refusal("the particle index shown is not the one read");
      const t = inputs.target();
      if (t !== null && typeof t.showParticles !== "function") throw new Refusal("the frame target draws no particles (renderer/viewport.ts showParticles)");
      const colour = p.colour;
      const look = lookOf(s, p);
      const readKey = `${p.source}|${p.path}|${st.id}|${p.output}|${colourKey(colour)}`;
      const build = (read: OutputRead): ParticleFrameRead => {
        const shown = shownParticles(st, read, colour, look);
        const frame: ParticleFrame = {
          stageKey: `${p.source}|${p.path}|${landing.gen}|${st.id}`,
          ndm: st.ndm,
          positions: shown.positions,
          ids: shown.ids,
          scalar: shown.scalar,
          rgb: shown.rgb,
          range: shown.range,
          cmap: s.contour.cmap,
          grid: p.grid ? st.grid : null,
          fit: false,
          picked: look.picked,
        };
        return { frame, count: shown.positions.length / st.ndm, noValue: shown.noValue, range: shown.range };
      };
      const memo = memos.get(landing);
      if (memo !== undefined && memo.key === readKey) return build(memo.read);
      if (p.source === "set") {
        // The seeded set is read whole: one output, never asked of main.
        const d = landing.setData;
        if (!d || d.path !== p.path) throw new Refusal(`the particle set ${p.path} is not read`);
        const b = d.values["BODY_ID"];
        let values: Float64Array | null = null;
        let nComp = 0;
        if (colour) {
          values = d.values[colour.field] ?? null;
          if (values === null) throw new Refusal(`the particle set has no ${colour.field}`);
          nComp = values.length / (d.ids.length || 1);
        }
        const read: OutputRead = { positions: d.positions, values, nComp, ids: d.ids, bodies: b ? Int32Array.from(b) : null };
        memos.set(landing, { key: readKey, read });
        return build(read);
      }
      if (typeof bridge.readParticleOutput !== "function") throw new Refusal("this build's bridge has no particle reader (main's particles:readOutput)");
      const me = { key, cancelled: false };
      active = me;
      const seq = ++asked;
      const path = p.path;
      return (async (): Promise<ParticleFrameRead> => {
        // Past the listener, as the read always started: a burst of scrubs in one tick asks main for the last output only.
        await undefined;
        if (me.cancelled) throw new Refusal("the particle read was stopped");
        const res = await bridge.readParticleOutput!({ path, stage: st.id, output: p.output, field: colour?.field ?? null, seq }).catch((err: unknown) => ({ ok: false as const, seq, error: caught(err) }));
        if (active === me) active = null;
        if (me.cancelled) throw new Refusal("the particle read was stopped");
        // Main's guard refuses with its own seq (main/ipc.ts): its reason, not a mismatched echo.
        if (!res.ok) {
          // The file is not the one indexed: it is re-indexed, then its particles are read again.
          if ("changed" in res && res.changed) store.dispatch({ type: "fileChanged", path });
          throw new Refusal(res.error);
        }
        if (res.seq !== seq) throw new Refusal(`main answered request ${res.seq} to request ${seq}`);
        const read: OutputRead = { positions: res.positions, values: res.values, nComp: res.nComp, ids: res.ids, bodies: res.bodies };
        memos.set(landing, { key: readKey, read });
        return build(read);
      })();
    },
    // One try: a read main refused is the key's `failed` status; the file indexed again or another key asks afresh.
    attempts: 1,
    what: "the particle frame read threw",
    slot: (s) => statusOf(s.particles?.frame),
    begin: (key) => events(info(key, "loading", null)),
    deliver: (key, o) => events(o.ok ? info(key, "ready", null, o.value.count, o.value.noValue, o.value.range) : info(key, "failed", o.reason)),
    clear: (s) => (s.particles?.frame ? [{ type: "particleFrame", frame: null }] : []),
    abandon: (key) => {
      if (active?.key !== key) return;
      active.cancelled = true;
      active = null;
    },
  };
}

/** The picked particles' rows from the seeded set, read whole: a pick is a lookup in it (one output, so no history). */
function setRows(d: SetData | null, path: string, st: ParticleStageInfo, ids: number[]): ParticlePickInfo["rows"] {
  if (!d || d.path !== path) throw new Refusal(`the particle set ${path} is not read`);
  const n = d.ids.length;
  return ids.map((id) => {
    const i = d.ids.indexOf(id);
    const fields: Record<string, number[]> = {};
    if (i >= 0) {
      for (const f of st.fields) {
        const v = d.values[f.name];
        if (!v) continue;
        const w = v.length / (n || 1);
        fields[f.name] = Array.from(v.subarray(i * w, (i + 1) * w));
      }
    }
    return { id, body: i >= 0 ? (d.values["BODY_ID"]?.[i] ?? -1) : -1, present: i >= 0, fields };
  });
}

/** The picked particles' job over the bridge's pick reader. */
export function particlePickJob(store: Store, bridge: Bridge, inputs: ParticleInputs): JobSpec<ParticlePickInfo["rows"]> {
  let active: { key: string; cancelled: boolean } | null = null;
  const info = (key: string, status: "loading" | "ready" | "failed", error: string | null, rows: ParticlePickInfo["rows"] = []): Event[] => {
    const w = stageShown(store.get());
    if (!w || particlePickKey(store.get()) !== key) return [];
    return [{ type: "particlePick", pick: { key, stage: w.p.stage, output: w.p.output, ids: [...w.p.picked], status, error, rows } }];
  };
  return {
    name: "particlePick",
    // `particlePickKey`'s reads: probed in test (e) in test/contract/particles.test.ts.
    reads: ["particles.status", "particles.source", "particles.path", "particles.stage", "particles.output", "particles.picked", "particles.stages"],
    invalidatedBy: ["particles.stages"],
    key: particlePickKey,
    run: (s, key) => {
      const w = stageShown(s);
      if (!w || particlePickKey(s) !== key) throw new Refusal("the picked particles asked for are no longer the ones shown");
      const { p, st } = w;
      const ids = [...p.picked];
      if (p.source === "set") return setRows(inputs.index.of(p.stages)?.setData ?? null, p.path, st, ids);
      if (typeof bridge.readParticlePick !== "function") throw new Refusal("this build's bridge has no particle pick (main's particles:pick)");
      const me = { key, cancelled: false };
      active = me;
      const path = p.path;
      return (async () => {
        await undefined;
        if (me.cancelled) throw new Refusal("the particle pick read was stopped");
        const res = await bridge.readParticlePick!({ path, stage: st.id, output: p.output, ids }).catch((err: unknown) => ({ ok: false as const, error: caught(err) }));
        if (active === me) active = null;
        if (me.cancelled) throw new Refusal("the particle pick read was stopped");
        if (!res.ok) throw new Refusal(res.error);
        return res.rows;
      })();
    },
    attempts: 1,
    what: "the picked particles read threw",
    slot: (s) => statusOf(s.particles?.pickInfo),
    begin: (key) => info(key, "loading", null),
    deliver: (key, o) => (o.ok ? info(key, "ready", null, o.value) : info(key, "failed", o.reason)),
    clear: (s) => (s.particles?.pickInfo ? [{ type: "particlePick", pick: null }] : []),
    abandon: (key) => {
      if (active?.key !== key) return;
      active.cancelled = true;
      active = null;
    },
  };
}

/** One field's history at the picked particles, as main reads it. */
export interface ParticleHistoryRead {
  nComp: number;
  values: number[][];
}

/** The history job over the bridge's history reader. */
export function particleHistoryJob(store: Store, bridge: Bridge, inputs: ParticleInputs): JobSpec<ParticleHistoryRead> {
  let asked = 0;
  let active: { key: string; cancelled: boolean } | null = null;
  const info = (key: string, status: "loading" | "ready" | "failed", error: string | null, read: ParticleHistoryRead = { nComp: 0, values: [] }): Event[] => {
    const w = stageShown(store.get());
    const field = w ? historyFieldOf(w.p) : null;
    if (!w || !field || particleHistoryKey(store.get()) !== key) return [];
    return [{ type: "particleHistory", history: { key, stage: w.p.stage, field: field.field, ids: [...w.p.picked], status, error, nComp: read.nComp, values: read.values } }];
  };
  return {
    name: "particleHistory",
    // `particleHistoryKey`'s reads (the field plotted is the history's, else the colour's, else POSITION's last component): probed in test (e) in test/contract/particles.test.ts.
    reads: ["particles.status", "particles.source", "particles.path", "particles.stage", "particles.picked", "particles.history", "particles.colour", "particles.stages"],
    invalidatedBy: ["particles.stages"],
    key: particleHistoryKey,
    run: (s, key) => {
      const w = stageShown(s);
      const field = w ? historyFieldOf(w.p) : null;
      if (!w || !field || particleHistoryKey(s) !== key) throw new Refusal("the particle history asked for is no longer the one shown");
      const { p, st } = w;
      const ids = [...p.picked];
      if (p.source === "set") {
        const rows = setRows(inputs.index.of(p.stages)?.setData ?? null, p.path, st, ids);
        const nComp = st.fields.find((f) => f.name === field.field)?.components.length ?? 0;
        return { nComp, values: rows.map((r) => r.fields[field.field] ?? new Array<number>(nComp).fill(NaN)) };
      }
      if (typeof bridge.readParticleHistory !== "function") throw new Refusal("this build's bridge has no particle history (main's particles:history)");
      const me = { key, cancelled: false };
      active = me;
      const seq = ++asked;
      const path = p.path;
      return (async (): Promise<ParticleHistoryRead> => {
        await undefined;
        if (me.cancelled) throw new Refusal("the particle history read was stopped");
        const res = await bridge.readParticleHistory!({ path, stage: st.id, ids, field: field.field, seq }).catch((err: unknown) => ({ ok: false as const, seq, error: caught(err) }));
        if (active === me) active = null;
        if (me.cancelled) throw new Refusal("the particle history read was stopped");
        // Main's guard refuses with its own seq (main/ipc.ts): its reason, not a mismatched echo.
        if (!res.ok) throw new Refusal(res.error);
        if (res.seq !== seq) throw new Refusal(`main answered request ${res.seq} to request ${seq}`);
        return { nComp: res.nComp, values: res.values.map((v) => Array.from(v)) };
      })();
    },
    attempts: 1,
    what: "the particle history read threw",
    slot: (s) => statusOf(s.particles?.historyData),
    begin: (key) => info(key, "loading", null),
    deliver: (key, o) => (o.ok ? info(key, "ready", null, o.value) : info(key, "failed", o.reason)),
    clear: (s) => (s.particles?.historyData ? [{ type: "particleHistory", history: null }] : []),
    abandon: (key) => {
      if (active?.key !== key) return;
      active.cancelled = true;
      active = null;
    },
  };
}
