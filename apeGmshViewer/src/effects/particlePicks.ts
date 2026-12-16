// ADR 0134 Amendment 5: the particle pick and history feed, separated from ../effects.ts like
// ./aem.ts. It reads the picked particles at the output shown (main's `particles:pick`) and their
// history of one field (main's `particles:history`), newest request wins, into the store.

import { componentOf, particleRange } from "../renderer/particles.ts";
import { bodyColour, historyFieldOf, shownRows, takeRows } from "../state/particlePick.ts";
import type { Store } from "../state/store.ts";
import type { ParticlePickInfo, ParticleStageInfo, State } from "../state/types.ts";
import type { Bridge } from "./bridge.ts";

/** What the feed reads from the effects: the particle read generation and the seeded set read whole. */
interface ParticlePickContext {
  gen: number;
  setData: { path: string; ids: Float64Array; values: Record<string, Float64Array> } | null;
}

export /** Amendment 5: what the particle frame shows besides the read (body colour, hidden bodies, picks, the theme the body colours are for). */
interface ParticleLookAsked {
  byBody: boolean;
  hidden: number[];
  picked: number[];
  theme: "dark" | "light";
}

/** The read particles the frame draws: a hidden body's are dropped (not drawn, not pickable), then coloured by body or by the field. */
export function shownParticles(
  st: ParticleStageInfo,
  read: { positions: Float64Array; values: Float64Array | null; nComp: number; ids: Float64Array; bodies: Int32Array | null },
  colour: { field: string; component: number } | null,
  look: ParticleLookAsked,
): { positions: Float64Array; ids: Float64Array; scalar: Float64Array | null; rgb: Float32Array | null; range: { min: number; max: number } | null; noValue: number } {
  const keep = shownRows(read.bodies, look.hidden);
  const positions = takeRows(read.positions, st.ndm, keep);
  const ids = takeRows(read.ids, 1, keep);
  if (!look.byBody) {
    const scalar = colour && read.values ? componentOf(takeRows(read.values, read.nComp, keep), read.nComp, colour.component) : null;
    const r = scalar ? particleRange(scalar) : { range: null, noValue: 0 };
    return { positions, ids, scalar, rgb: null, range: r.range, noValue: r.noValue };
  }
  if (read.bodies === null) throw new Error("these particles carry no body id, so they cannot be coloured by body");
  const bodies = takeRows(read.bodies, 1, keep);
  const rgb = new Float32Array(bodies.length * 3);
  const memo = new Map<number, [number, number, number]>();
  for (let i = 0; i < bodies.length; i++) {
    const b = bodies[i]!;
    let c = memo.get(b);
    if (c === undefined) memo.set(b, (c = bodyColour(st, b, look.theme)));
    rgb.set(c, i * 3);
  }
  return { positions, ids, scalar: null, rgb, range: null, noValue: 0 };
}

export class ParticlePickFeed {
  private pickKey: string | null = null;
  private historyKey: string | null = null;
  private historySeq = 0;
  private seriesKey: string | null = null;
  private seriesSeq = 0;

  private readonly store: Store;
  private readonly bridge: Bridge;
  private readonly ctx: () => ParticlePickContext;

  constructor(store: Store, bridge: Bridge, ctx: () => ParticlePickContext) {
    this.store = store;
    this.bridge = bridge;
    this.ctx = ctx;
  }

  /**
   * Amendment 5: read the picked particles at the output shown (body and every field's values,
   * main's `particles:pick`) and their history of the history field (main's `particles:history`)
   * whenever the stage, output, pick list or field changes; the newest request wins.
   */
  sync(s: State): void {
    const p = s.particles;
    const st = p?.status === "ready" ? p.stages[p.stage] : undefined;
    // Amendment 6: the global series the chart plots, read whole when the stage or series changes (no pick needed).
    if (!p || !st || p.series === null || p.source !== "results") this.seriesKey = null;
    else {
      const key = JSON.stringify([p.path, this.ctx().gen, st.id, p.series.name]);
      if (key !== this.seriesKey) {
        this.seriesKey = key;
        const req = { stage: p.stage, name: p.series.name };
        queueMicrotask(() => void this.fetchSeries(key, p.path, st, req));
      }
    }
    if (!p || !st || p.picked.length === 0) {
      this.pickKey = null;
      this.historyKey = null;
      return;
    }
    const pickKey = JSON.stringify([p.source, p.path, this.ctx().gen, st.id, p.output, p.picked]);
    if (pickKey !== this.pickKey) {
      this.pickKey = pickKey;
      const req = { stage: p.stage, output: p.output, ids: [...p.picked] };
      queueMicrotask(() => void this.fetchPick(pickKey, p.source, p.path, st, req));
    }
    const field = historyFieldOf(p);
    if (field === null) return;
    const histKey = JSON.stringify([p.source, p.path, this.ctx().gen, st.id, p.picked, field.field]);
    if (histKey === this.historyKey) return;
    this.historyKey = histKey;
    const req = { stage: p.stage, field: field.field, ids: [...p.picked] };
    queueMicrotask(() => void this.fetchHistory(histKey, p.source, p.path, st, req));
  }

  private async fetchPick(key: string, source: "results" | "set", path: string, st: ParticleStageInfo, req: { stage: number; output: number; ids: number[] }): Promise<void> {
    if (key !== this.pickKey) return;
    const report = (status: "loading" | "ready" | "failed", error: string | null, rows: ParticlePickInfo["rows"] = []) =>
      this.store.dispatch({ type: "particlePick", pick: { ...req, status, error, rows } });
    report("loading", null);
    try {
      let rows: ParticlePickInfo["rows"];
      if (source === "set") rows = this.setRows(path, st, req.ids);
      else {
        if (typeof this.bridge.readParticlePick !== "function") throw new Error("this build's bridge has no particle pick (main's particles:pick)");
        const res = await this.bridge.readParticlePick({ path, stage: st.id, output: req.output, ids: req.ids });
        if (key !== this.pickKey) return;
        if (!res.ok) return report("failed", res.error);
        rows = res.rows;
      }
      if (key === this.pickKey) report("ready", null, rows);
    } catch (err) {
      if (key === this.pickKey) report("failed", err instanceof Error ? err.message : String(err));
    }
  }

  /** The seeded set is read whole: a pick is a lookup in it (one output, so no history). */
  private setRows(path: string, st: ParticleStageInfo, ids: number[]): ParticlePickInfo["rows"] {
    const d = this.ctx().setData;
    if (!d || d.path !== path) throw new Error(`the particle set ${path} is not read`);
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

  private async fetchHistory(key: string, source: "results" | "set", path: string, st: ParticleStageInfo, req: { stage: number; field: string; ids: number[] }): Promise<void> {
    if (key !== this.historyKey) return;
    const report = (status: "loading" | "ready" | "failed", error: string | null, nComp = 0, values: number[][] = []) =>
      this.store.dispatch({ type: "particleHistory", history: { ...req, status, error, nComp, values } });
    report("loading", null);
    try {
      if (source === "set") {
        const rows = this.setRows(path, st, req.ids);
        const nComp = st.fields.find((f) => f.name === req.field)?.components.length ?? 0;
        return report("ready", null, nComp, rows.map((r) => r.fields[req.field] ?? new Array<number>(nComp).fill(NaN)));
      }
      if (typeof this.bridge.readParticleHistory !== "function") throw new Error("this build's bridge has no particle history (main's particles:history)");
      const seq = ++this.historySeq;
      const res = await this.bridge.readParticleHistory({ path, stage: st.id, ids: req.ids, field: req.field, seq });
      if (key !== this.historyKey) return;
      if (!res.ok) return report("failed", res.error);
      report("ready", null, res.nComp, res.values.map((v) => Array.from(v)));
    } catch (err) {
      if (key === this.historyKey) report("failed", err instanceof Error ? err.message : String(err));
    }
  }

  private async fetchSeries(key: string, path: string, st: ParticleStageInfo, req: { stage: number; name: string }): Promise<void> {
    if (key !== this.seriesKey) return;
    const report = (status: "loading" | "ready" | "failed", error: string | null, nComp = 0, time: number[] = [], values: number[] = []) =>
      this.store.dispatch({ type: "particleSeries", series: { ...req, status, error, nComp, time, values } });
    report("loading", null);
    try {
      if (typeof this.bridge.readParticleSeries !== "function") throw new Error("this build's bridge has no series reader (main's particles:series)");
      const seq = ++this.seriesSeq;
      const res = await this.bridge.readParticleSeries({ path, stage: st.id, name: req.name, seq });
      if (key !== this.seriesKey) return;
      if (!res.ok) return report("failed", res.error);
      report("ready", null, res.nComp, Array.from(res.time), Array.from(res.values));
    } catch (err) {
      if (key === this.seriesKey) report("failed", err instanceof Error ? err.message : String(err));
    }
  }
}
