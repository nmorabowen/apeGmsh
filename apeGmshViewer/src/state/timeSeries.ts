// The one evaluator of a load pattern's factor λ(t), for load arrows
// (state/loads.ts) and span diagrams (state/spanLoads.ts) alike (VR1-a #3160).
//
// Pure: no three.js and no DOM.
//
// The oracle is OpenSees, as the Python bridge emits for it (maintainer
// decision D1, chain #1283), never a viewer copy:
//
// - A series is evaluated from the command the deck ran, the group's `params`
//   (`H5Emitter._write_time_series`, src/apeGmsh/opensees/emitter/
//   _h5_write_model.py:599-612, writes those and nothing else). `/opensees/
//   decl_params` names the user's declaration; OpenSees never saw it.
// - The writer stores no `time` / `values` datasets under
//   `/opensees/time_series/{name}` (the same lines; architecture/h5-schema.md
//   "No pre-sampled `time` / `values` datasets on disk"), so a dataset there is
//   no stream this evaluator knows, and it refuses the series by name.
// - The load factor OpenSees applies is `series(t) * scaleFactor`, where
//   `scaleFactor` is the pattern's `-fact` / `-factor` (LoadPattern.cpp:76,
//   405-411). The Python `Plain` / `UniformExcitation` never emit it
//   (src/apeGmsh/opensees/pattern/pattern.py:835-836, 947-950), so it is 1 on
//   every bridge archive; a deck that carries it is still honoured, once.
//
// Every refusal names its cause. A caller never turns one into a silent 1.

import type { Param } from "../model/types.ts";
import type { Definitions, DefObject } from "./types.ts";

/** λ(t), or why it cannot be evaluated. */
export type SeriesFactor = { readonly ok: true; readonly factor: number } | { readonly ok: false; readonly reason: string };

/** A pattern's series, or why it has none the viewer can name. */
export type PatternSeries = { readonly ok: true; readonly series: DefObject } | { readonly ok: false; readonly reason: string };

const refuse = (reason: string): { ok: false; reason: string } => ({ ok: false, reason });
const value = (factor: number): { ok: true; factor: number } => ({ ok: true, factor });

const isFlag = (p: Param | undefined): p is string => typeof p === "string";
const finite = (p: Param | undefined): p is number => typeof p === "number" && Number.isFinite(p);

/**
 * The emitted args after the tag, read as OpenSees reads them: a flag, then
 * its number or its run of numbers. `scalars` take one number, `runs` take
 * every number up to the next string, `switches` take none (the bracketed
 * names are OpenSees spellings of the same flag). Any other token refuses.
 */
function readFlags(
  what: string,
  args: readonly Param[],
  spec: { scalars?: Readonly<Record<string, string>>; runs?: Readonly<Record<string, string>>; switches?: Readonly<Record<string, string>> },
): { ok: true; scalars: Map<string, number>; runs: Map<string, number[]>; switches: Set<string> } | { ok: false; reason: string } {
  const scalars = new Map<string, number>();
  const runs = new Map<string, number[]>();
  const switches = new Set<string>();
  let i = 0;
  while (i < args.length) {
    const tok = args[i]!;
    if (!isFlag(tok)) return refuse(`${what} has a stray number ${String(tok)} at argument ${i}`);
    const scalar = spec.scalars?.[tok];
    const run = spec.runs?.[tok];
    const sw = spec.switches?.[tok];
    if (scalar !== undefined) {
      const v = args[i + 1];
      if (!finite(v)) return refuse(`${what} flag ${tok} is not followed by a finite number`);
      if (scalars.has(scalar)) return refuse(`${what} gives ${tok} twice`);
      scalars.set(scalar, v);
      i += 2;
    } else if (run !== undefined) {
      const out: number[] = [];
      let j = i + 1;
      while (j < args.length && !isFlag(args[j])) {
        const v = args[j];
        if (!finite(v)) return refuse(`${what} flag ${tok} holds a non-finite number at argument ${j}`);
        out.push(v);
        j++;
      }
      if (runs.has(run)) return refuse(`${what} gives ${tok} twice`);
      runs.set(run, out);
      i = j;
    } else if (sw !== undefined) {
      switches.add(sw);
      i += 1;
    } else {
      return refuse(`${what} has argument '${tok}', which the viewer does not evaluate`);
    }
  }
  return { ok: true, scalars, runs, switches };
}

const FACTOR_ONLY = { scalars: { "-factor": "factor" } } as const;

/**
 * `timeSeries Path`, `dt=` route (PathSeries.cpp:371-393), as the Python
 * oracle `path_factor` reproduces it (src/apeGmsh/opensees/_internal/
 * stage_window.py:144-167): sample `k` at `start + k*dt` after a leading 0
 * under `-prependZero`; 0 before `start`; from the last sample's time on
 * (`incr2 >= size`, at that time too) 0, or the last value under `-useLast`.
 * No tolerance: the step time is the domain time OpenSees evaluated.
 */
function evalPathDt(time: number, values: readonly number[], dt: number, factor: number, start: number, useLast: boolean): SeriesFactor {
  if (time < start) return value(0);
  const incr = (time - start) / dt;
  const i1 = Math.floor(incr);
  if (i1 + 1 >= values.length) return value(useLast ? factor * values[values.length - 1]! : 0);
  const v1 = values[i1]!;
  const v2 = values[i1 + 1]!;
  return value(factor * (v1 + (v2 - v1) * (incr - i1)));
}

/**
 * `timeSeries Path`, `time=` route (PathTimeSeries.cpp:347-404), as
 * `path_factor`'s `np.interp(t, times, values, left=0, right=0)` does it
 * (stage_window.py:151-153): linear between the points, closed at both ends,
 * 0 outside them. The Python `Path` refuses `use_last` on this route
 * (time_series.py:301-311), so no tail value arises here.
 *
 * `times` may repeat a time (a step load, `time=(0, 1, 1, 2)`); the Python
 * `Path` accepts it. Off the repeated time numpy and OpenSees agree. AT it they
 * disagree: `np.interp` returns the value of the LAST point with that time,
 * while OpenSees, marching forward, stops its interval search at the first
 * `time2 >= t` (PathTimeSeries.cpp:375-381, `pseudoTime > time2`) and returns
 * the value of the FIRST such point. By D1 the viewer follows OpenSees, which
 * is what the analysis ran: `(0,0,1,1)` over `(0,1,1,2)` reads 0 at t=1
 * (numpy: 1). Times that decrease are refused.
 */
function interpolatePathSeries(time: number, times: readonly number[], values: readonly number[], factor: number): SeriesFactor {
  const n = times.length;
  for (let i = 1; i < n; i++) {
    if (times[i]! < times[i - 1]!) {
      return refuse(`Path -time decreases at point ${i} (${String(times[i - 1])}, ${String(times[i])})`);
    }
  }
  if (time < times[0]! || time > times[n - 1]!) return value(0);
  // k: the first point whose time is >= t (lower bound), so times[k-1] < t when k > 0.
  let lo = 0;
  let hi = n - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (times[mid]! < time) lo = mid + 1;
    else hi = mid;
  }
  const k = lo;
  // At a point's time, the first point with that time (OpenSees, not numpy: see above).
  if (times[k] === time) return value(factor * values[k]!);
  const t0 = times[k - 1]!;
  const v0 = values[k - 1]!;
  return value(factor * (v0 + ((values[k]! - v0) * (time - t0)) / (times[k]! - t0)));
}

function evalPath(ts: DefObject, time: number): SeriesFactor {
  const what = `Path timeSeries '${ts.groupName}'`;
  const fileFlag = ts.params.find((p) => p === "-filePath" || p === "-fileTime" || p === "-file");
  if (fileFlag !== undefined) return refuse(`${what} reads its samples from an external file (${String(fileFlag)}) the archive does not hold`);
  const r = readFlags(what, ts.params, {
    scalars: { "-dt": "dt", "-dT": "dt", "-factor": "factor", "-startTime": "start", "-tStart": "start" },
    runs: { "-values": "values", "-time": "time" },
    switches: { "-prependZero": "prependZero", "-useLast": "useLast" },
  });
  if (!r.ok) return r;
  const values = r.runs.get("values");
  if (!values || values.length === 0) return refuse(`${what} has no -values`);
  const factor = r.scalars.get("factor") ?? 1;
  const times = r.runs.get("time");
  const dt = r.scalars.get("dt");
  if (times !== undefined && dt !== undefined) return refuse(`${what} gives both -dt and -time (the Python Path refuses the pair, time_series.py:233-234)`);
  if (times !== undefined) {
    if (times.length !== values.length) {
      return refuse(`${what} has ${times.length} -time points and ${values.length} -values (OpenSees pairs them one-to-one, time_series.py:259-266)`);
    }
    // time_series.py:278-312: OpenSees drops these on the time= route (useLast on stock only), so the Python Path refuses them.
    const dropped = [r.scalars.has("start") && "-startTime", r.switches.has("prependZero") && "-prependZero", r.switches.has("useLast") && "-useLast"].filter(Boolean);
    if (dropped.length > 0) return refuse(`${what} combines -time with ${dropped.join(", ")}, which OpenSees drops on that route (time_series.py:278-312)`);
    return interpolatePathSeries(time, times, values, factor);
  }
  if (dt === undefined || !(dt > 0)) return refuse(`${what} has neither a positive -dt nor a -time vector`);
  const knots = r.switches.has("prependZero") ? [0, ...values] : values;
  return evalPathDt(time, knots, dt, factor, r.scalars.get("start") ?? 0, r.switches.has("useLast"));
}

/**
 * `timeSeries Trig|Sine tStart tFinish period [-factor f] [-shift|-phaseShift φ]
 * [-zeroShift z]` (TrigSeries.cpp:162-172; `Sine` is the same command,
 * OpenSeesTimeSeriesCommands.cpp:84-87): `f*sin(2π(t - tStart)/period + φ')
 * + z` on `[tStart, tFinish]`, 0 outside, with `φ' = φ - period/(2π)*asin(z/f)`.
 * The window is widened by 1e-12 of its span, and `t` clamped into it, so a
 * step time a rounding away from an end reads the end's value.
 */
function evalTrigSeries(ts: DefObject, time: number): SeriesFactor {
  const what = `${ts.type} timeSeries '${ts.groupName}'`;
  const [tStart, tFinish, period] = ts.params;
  if (!finite(tStart) || !finite(tFinish) || !finite(period)) {
    return refuse(`${what} does not start with the three numbers tStart tFinish period`);
  }
  const r = readFlags(what, ts.params.slice(3), {
    scalars: { "-factor": "factor", "-shift": "shift", "-phaseShift": "shift", "-zeroShift": "zeroShift" },
  });
  if (!r.ok) return r;
  if (!(period > 0) || !(tFinish > tStart)) return refuse(`${what} needs period > 0 and tFinish > tStart (time_series.py:360-369)`);
  const factor = r.scalars.get("factor") ?? 1;
  const zeroShift = r.scalars.get("zeroShift") ?? 0;
  const ratio = zeroShift / factor;
  if (!Number.isFinite(ratio) || Math.abs(ratio) > 1) {
    return refuse(`${what} has zeroShift/factor = ${String(zeroShift)}/${String(factor)}, outside asin's domain (TrigSeries.cpp:167)`);
  }
  const eps = 1e-12 * Math.max(1, tFinish - tStart);
  if (time < tStart - eps || time > tFinish + eps) return value(0);
  const t = Math.min(Math.max(time, tStart), tFinish);
  const phi = (r.scalars.get("shift") ?? 0) - (period / (2 * Math.PI)) * Math.asin(ratio);
  return value(factor * Math.sin((2 * Math.PI * (t - tStart)) / period + phi) + zeroShift);
}

/**
 * λ(t) of one `/opensees/time_series` member at step time `time`, from the
 * command OpenSees ran. `Linear` is `factor*t` and `Constant` is `factor`
 * (LinearSeries.cpp:112-115, ConstantSeries; time_series.py:144-185: neither
 * has a start time, so a `-tStart` there is refused, not guessed).
 */
export function evaluateTimeSeries(ts: DefObject, time: number): SeriesFactor {
  if (!Number.isFinite(time)) return refuse(`step time is non-finite (${String(time)})`);
  const datasets = Object.keys(ts.tables);
  if (datasets.length > 0) {
    return refuse(
      `timeSeries '${ts.groupName}' carries dataset(s) ${datasets.map((k) => `'${k}'`).join(", ")}, which the writer never stores there (h5-schema.md /opensees/time_series)`,
    );
  }
  switch (ts.type) {
    case "Constant":
    case "Linear": {
      // `timeSeries Linear tag f` (a lone number after the tag) is not a factor OpenSees honours: with two
      // args left the parser skips the tag, reads the tag as a flag and `f` as cFactor, and registers the
      // series under tag 0 (LinearSeries.cpp:58-79, ConstantSeries.cpp:58-80), so a pattern on `tag`
      // finds none. The bridge emits `-factor f` (h5-schema.md); the lone form is refused, never guessed.
      if (ts.params.length === 1 && !isFlag(ts.params[0])) {
        return refuse(
          `${ts.type} timeSeries '${ts.groupName}' has a lone number ${String(ts.params[0])} after its tag, which OpenSees does not read as a factor (it registers the series under tag 0, LinearSeries.cpp:58-79); write -factor`,
        );
      }
      const r = readFlags(`${ts.type} timeSeries '${ts.groupName}'`, ts.params, FACTOR_ONLY);
      if (!r.ok) return r;
      const factor = r.scalars.get("factor") ?? 1;
      return value(ts.type === "Constant" ? factor : factor * time);
    }
    case "Trig":
    case "Sine":
      return evalTrigSeries(ts, time);
    case "Path":
      return evalPath(ts, time);
    default:
      return refuse(`timeSeries '${ts.groupName}' has type '${ts.type}', which the viewer does not evaluate`);
  }
}

/** The OpenSees series tag in a pattern's args: `Plain tag tsTag`, `UniformExcitation tag dir -accel tsTag`. */
function seriesTagOfArgs(pat: DefObject): number | null {
  if (pat.type === "Plain") return finite(pat.params[0]) ? pat.params[0] : null;
  if (pat.type === "UniformExcitation") {
    const i = pat.params.indexOf("-accel");
    const v = i >= 0 ? pat.params[i + 1] : undefined;
    return finite(v) ? v : null;
  }
  return null;
}

/**
 * The `/opensees/time_series` member a pattern runs on: by the `series_ref` the
 * writer stores, which it resolves from the pattern's args
 * (`_pattern_series_ref`, _h5_write_model.py:659-680), else by the tag in the
 * args. A pattern with neither, or whose reference names no member, is
 * refused: OpenSees has no load pattern without a series.
 */
export function resolvePatternSeries(defs: Definitions, pat: DefObject): PatternSeries {
  const who = `pattern '${pat.groupName}'`;
  const ref = pat.attrs["series_ref"];
  if (ref !== undefined) {
    if (typeof ref !== "string" || ref === "") return refuse(`${who} has a series_ref that is not a path (${JSON.stringify(ref)})`);
    const series = defs.timeSeries.find((ts) => ts.path === ref);
    return series ? { ok: true, series } : refuse(`${who} has series_ref '${ref}', which names no /opensees/time_series member`);
  }
  const argTag = seriesTagOfArgs(pat);
  if (argTag !== null) {
    const series = defs.timeSeries.find((ts) => ts.tag === argTag);
    return series ? { ok: true, series } : refuse(`${who} names timeSeries tag ${argTag}, which is not in /opensees/time_series`);
  }
  return refuse(`${who} (type '${pat.type}') names no timeSeries`);
}

/** The pattern's `-fact` / `-factor` scale (LoadPattern.cpp:76), 1 when absent. */
function patternScale(pat: DefObject): SeriesFactor {
  let out: number | null = null;
  for (let i = 0; i < pat.params.length; i++) {
    const tok = pat.params[i];
    if (tok !== "-fact" && tok !== "-factor") continue;
    const v = pat.params[i + 1];
    if (!finite(v)) return refuse(`pattern '${pat.groupName}' flag ${tok} is not followed by a finite number`);
    if (out !== null) return refuse(`pattern '${pat.groupName}' gives its scale factor twice`);
    out = v;
  }
  return value(out ?? 1);
}

/**
 * The factor OpenSees applies to a pattern's loads at step time `time`:
 * `series(t) * scaleFactor` (LoadPattern::applyLoad, LoadPattern.cpp:405-411).
 */
export function evaluatePatternFactor(defs: Definitions, pat: DefObject, time: number): SeriesFactor {
  const res = resolvePatternSeries(defs, pat);
  if (!res.ok) return res;
  const scale = patternScale(pat);
  if (!scale.ok) return scale;
  const lam = evaluateTimeSeries(res.series, time);
  if (!lam.ok) return refuse(`pattern '${pat.groupName}' timeSeries cannot be evaluated at t=${String(time)}: ${lam.reason}`);
  return value(lam.factor * scale.factor);
}
