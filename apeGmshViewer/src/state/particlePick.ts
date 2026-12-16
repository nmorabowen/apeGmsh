// Particle pick, history and body colour (ADR 0134 D5, Amendment 5): the pure part.
//
// A pick list is particle ids, not registry rows: a particle keeps its id across outputs
// (Contract 2 §2.4), so one list names the same particles at every output, and main finds
// each one's row per output (reader/ladrunoParticles.ts `rowOf`). Bodies are the registry's
// BODY_ID, named by MODEL/PARTICLES/BODIES; the viewer adds no body of its own.
//
// Pure: no three.js and no DOM.

import { slotColour } from "./palette.ts";
import type { ThemeMode } from "../theme/tokens.ts";
import type { ParticlesState, ParticleStageInfo } from "./types.ts";

/** The most particles one pick list holds (a few stations, not a selection of the cloud); main refuses more. */
export const PARTICLE_PICK_MAX = 16;

/** The pick list after a click: replace takes the new ids, add appends those not yet picked (the oldest drop past the cap), remove takes them out. */
export function pickList(picked: readonly number[], ids: readonly number[], mode: "replace" | "add" | "remove"): number[] {
  const uniq = (xs: readonly number[]) => xs.filter((x, i) => xs.indexOf(x) === i);
  if (mode === "remove") return picked.filter((x) => !ids.includes(x));
  const next = mode === "replace" ? uniq(ids) : uniq([...picked, ...ids]);
  return next.slice(Math.max(0, next.length - PARTICLE_PICK_MAX));
}

export const sameIds = (a: readonly number[], b: readonly number[]): boolean => a.length === b.length && a.every((x, i) => x === b[i]);

/** The field and component the history chart plots: the one chosen, else the colour's, else POSITION's last; null with no particles read. */
export function historyFieldOf(p: ParticlesState | null): { field: string; component: number } | null {
  if (!p || p.status !== "ready") return null;
  if (p.history !== null) return p.history;
  if (p.colour !== null) return p.colour;
  const st = p.stages[p.stage];
  const pos = st?.fields.find((f) => f.name === "POSITION");
  return st && pos ? { field: "POSITION", component: pos.components.length - 1 } : null;
}

/** A body's colour: the group palette's slot for its place in the stage's body list (sRGB, 0..1), so the same file gives the same colours. */
export function bodyColour(st: Pick<ParticleStageInfo, "bodies">, body: number, mode: ThemeMode = "dark"): [number, number, number] {
  const i = st.bodies.findIndex((b) => b.id === body);
  if (i < 0) throw new RangeError(`body ${body} is not a body of the stage (${st.bodies.map((b) => b.id).join(", ") || "none"})`);
  const c = slotColour(i % 16, mode).color;
  return [c[0], c[1], c[2]];
}

/** A body's label: its name, with its id when the name says nothing more. */
export function bodyLabel(st: Pick<ParticleStageInfo, "bodies">, body: number): string {
  const b = st.bodies.find((x) => x.id === body);
  if (!b) return `body ${body}`;
  return b.name === "" ? `body ${body}` : b.name;
}

/** The indices of the particles drawn: those whose body is not hidden (all of them when none is). */
export function shownRows(bodies: Int32Array | null, hidden: readonly number[]): Int32Array | null {
  if (hidden.length === 0 || bodies === null) return null;
  const out: number[] = [];
  for (let i = 0; i < bodies.length; i++) if (!hidden.includes(bodies[i]!)) out.push(i);
  return Int32Array.from(out);
}

/** Rows `keep` of row-major (n * w) values; `keep` null is every row. */
export function takeRows<T extends Float64Array | Int32Array>(values: T, w: number, keep: Int32Array | null): T {
  if (keep === null) return values;
  const out = new (values.constructor as { new (n: number): T })(keep.length * w);
  for (let i = 0; i < keep.length; i++) for (let c = 0; c < w; c++) out[i * w + c] = values[keep[i]! * w + c]!;
  return out;
}

/** The history chart's curves: per picked particle, one component's values against output time, dropping the outputs it is absent from; `relative` plots the change from its first. */
export function historyCurves(
  st: Pick<ParticleStageInfo, "time">,
  data: { ids: number[]; nComp: number; values: number[][] },
  component: number,
  relative = false,
): { id: number; xs: number[]; ys: number[] }[] {
  if (!Number.isInteger(component) || component < 0 || component >= data.nComp) throw new RangeError(`history: component ${component} of ${data.nComp}`);
  return data.ids.map((id, i) => {
    const v = data.values[i]!;
    const xs: number[] = [];
    const ys: number[] = [];
    for (let k = 0; k < st.time.length; k++) {
      const y = v[k * data.nComp + component]!;
      if (!Number.isFinite(y)) continue;
      xs.push(st.time[k]!);
      ys.push(y);
    }
    // Relative: the change from the particle's first output with a value (POSITION becomes displacement).
    const y0 = ys[0];
    return { id, xs, ys: relative && y0 !== undefined ? ys.map((y) => y - y0) : ys };
  });
}
