// The Particles card's view (ADR 0134 D5, Amendment 5): what panels/particles.ts draws, as plain
// data from the state. The card shows the stage, the output, the colour (a field component or the
// body), the bodies with their colour and a show box, the picked particles with their values at the
// output shown, and the picked particles' history of one field component against output time.
//
// Values are shown as the banner and the colour scale show them (state/results.ts
// `particleDisplay`: the header's Units choice converts when the stage declares a unit system).
//
// Pure: no three.js and no DOM.

import { bodyColour, bodyLabel, historyCurves, historyFieldOf } from "./particlePick.ts";
import { particleDisplay } from "./results.ts";
import type { ParticleFieldInfo, ParticleStageInfo, State } from "./types.ts";

/** A select's value for a colour or history choice: `FIELD/component`, `body` or `plain`. */
export const colourValue = (c: { field: string; component: number } | null, byBody = false): string => (byBody ? "body" : c === null ? "plain" : `${c.field}/${c.component}`);

/** The `FIELD/component` a select value names, or null for any other value. */
export function parseColourValue(v: string): { field: string; component: number } | null {
  const m = /^([A-Za-z][A-Za-z0-9_]*)\/([0-9]+)$/.exec(v);
  return m ? { field: m[1]!, component: Number(m[2]) } : null;
}

const fmtNum = (v: number): string => (!Number.isFinite(v) ? "no value" : v === 0 ? "0" : Math.abs(v) >= 1e4 || Math.abs(v) < 1e-3 ? v.toExponential(3) : Number(v.toPrecision(4)).toString());
const hex = (c: readonly number[]): string => `#${c.map((x) => Math.round(Math.max(0, Math.min(1, x)) * 255).toString(16).padStart(2, "0")).join("")}`;

export interface ParticleCurve {
  id: number;
  xs: number[];
  ys: number[];
  /** null: the chart's main curve; else its dash (ui/chart.ts `others`) */
  dash: number | null;
  /** the index in xs of the output shown, or undefined when the particle is absent there */
  mark: number | undefined;
}

export interface ParticleCard {
  stages: { index: number; label: string }[];
  stage: number;
  output: number;
  nOutputs: number;
  outputText: string;
  on: boolean;
  grid: boolean;
  /** the colour menu: by body, one plain colour, each field component */
  colours: { value: string; label: string }[];
  colour: string;
  bodies: { id: number; label: string; colour: string; shown: boolean }[];
  picks: { id: number; dash: number | null; text: string; values: { label: string; text: string }[] }[];
  pickNote: string | null;
  /** the history menu: each field component */
  histories: { value: string; label: string }[];
  history: string | null;
  /** the history is the change from each particle's first output */
  relative: boolean;
  curves: ParticleCurve[];
  xName: string;
  yName: string;
  historyNote: string | null;
}

/** Every field component of the stage, as menu entries. */
function componentEntries(st: ParticleStageInfo, units: (f: ParticleFieldInfo) => string): { value: string; label: string }[] {
  return st.fields.flatMap((f) => f.components.map((c, i) => ({ value: `${f.name}/${i}`, label: `${f.name} · ${c}${units(f) ? ` [${units(f)}]` : ""}` })));
}

/** The Particles card, or null when no particles are read. */
export function particleCardOf(s: Pick<State, "particles" | "contour" | "theme">): ParticleCard | null {
  const p = s.particles;
  if (!p || p.status !== "ready") return null;
  const st = p.stages[p.stage];
  if (!st) return null;
  const mode = s.theme === "light" ? "light" : "dark";
  const shown = (f: ParticleFieldInfo) => particleDisplay(f, st, s.contour);
  // A file that declares no units writes "unspecified" (the banner says so once); the card drops the bracket rather than repeat it.
  const unitOf = (f: ParticleFieldInfo) => (shown(f).unit.includes("unspecified") ? "" : shown(f).unit);
  const timeUnit = st.units.time === "unspecified" ? "" : st.units.time;
  const t = st.time[p.output];
  const outputText = st.nOutputs === 0 ? "no output committed" : `output ${p.output + 1} of ${st.nOutputs} · step ${st.steps[p.output]} · t = ${t === undefined ? "?" : fmtNum(t)}${timeUnit ? ` ${timeUnit}` : ""}`;
  const comps = componentEntries(st, unitOf);
  const dashOf = (i: number): number | null => (i === 0 ? null : i - 1);

  // The picks at the output shown.
  const info = p.pickInfo;
  const fresh = info !== null && info.stage === p.stage && info.output === p.output && info.ids.length === p.picked.length && info.ids.every((x, i) => x === p.picked[i]);
  const picks = p.picked.map((id, i) => {
    const row = fresh && info.status === "ready" ? info.rows.find((r) => r.id === id) : undefined;
    const values: { label: string; text: string }[] = [];
    let text = `particle ${id}`;
    if (row) {
      text = `particle ${id} · ${bodyLabel(st, row.body)}${row.present ? "" : " · absent from this output"}`;
      for (const f of st.fields) {
        const v = row.fields[f.name];
        if (!v) continue;
        const d = shown(f);
        const u = unitOf(f);
        values.push({ label: `${f.name}${u ? ` [${u}]` : ""}`, text: v.map((x, c) => `${f.components[c] ?? c} ${fmtNum(x * d.factor)}`).join(", ") });
      }
    }
    return { id, dash: dashOf(i), text, values };
  });
  const pickNote =
    p.picked.length === 0
      ? "Click a particle to pick it; Shift+click adds one, Ctrl+click takes one out."
      : !fresh || info.status === "loading"
        ? "Reading the picked particles…"
        : info.status === "failed"
          ? `The picked particles were not read: ${info.error ?? "the read failed"}.`
          : null;

  // The history of the picked particles.
  const want = historyFieldOf(p);
  const field = want ? st.fields.find((f) => f.name === want.field) : undefined;
  let curves: ParticleCurve[] = [];
  let historyNote: string | null = null;
  const h = p.historyData;
  if (p.picked.length === 0) historyNote = "Pick particles to plot their history.";
  else if (!want || !field) historyNote = "The stage records no field to plot.";
  else if (!h || h.stage !== p.stage || h.field !== want.field || h.ids.length !== p.picked.length || !h.ids.every((x, i) => x === p.picked[i]) || h.status === "loading") historyNote = `Reading ${want.field} over the stage's ${st.nOutputs} outputs…`;
  else if (h.status === "failed") historyNote = `The history was not read: ${h.error ?? "the read failed"}.`;
  else {
    const factor = shown(field).factor;
    curves = historyCurves(st, h, want.component, p.relative).map((c, i) => {
      // The output shown is marked where the particle is present at it.
      const tk = st.time[p.output];
      const k = c.xs.findIndex((x, j) => x === tk && j >= 0);
      return { id: c.id, xs: c.xs, ys: c.ys.map((y) => y * factor), dash: dashOf(i), mark: k >= 0 ? k : undefined };
    });
    if (st.nOutputs < 2) historyNote = "The stage has one output: a history needs two.";
    else if (curves.every((c) => c.xs.length === 0)) historyNote = `No picked particle has a value of ${want.field} at any output.`;
  }
  const comp = field && want ? (field.components[want.component] ?? String(want.component)) : "";
  const unit = field ? unitOf(field) : "";
  return {
    stages: p.stages.map((x, i) => ({ index: i, label: x.name })),
    stage: p.stage,
    output: p.output,
    nOutputs: st.nOutputs,
    outputText,
    on: p.on,
    grid: p.grid,
    colours: [{ value: "body", label: "by body" }, { value: "plain", label: "one colour" }, ...comps],
    colour: colourValue(p.colour, p.byBody),
    bodies: st.bodies.map((b) => ({ id: b.id, label: `${bodyLabel(st, b.id)} (body ${b.id})`, colour: hex(bodyColour(st, b.id, mode)), shown: !p.hidden.includes(b.id) })),
    picks,
    pickNote,
    histories: comps,
    history: want ? colourValue(want) : null,
    curves,
    relative: p.relative,
    xName: timeUnit ? `t [${timeUnit}]` : "t",
    yName: field && want ? `${p.relative ? "Δ " : ""}${want.field} · ${comp}${unit ? ` [${unit}]` : ""}` : "",
    historyNote,
  };
}
