// state/timeSeries.ts: the one λ(t) evaluator behind load arrows (state/loads.ts)
// and span diagrams (state/spanLoads.ts), VR1-a #3160.
//
// Oracle (maintainer decision D1, chain #1283): the Python time-series primitives
// and OpenSees semantics, never a viewer copy. Each case cites the line it
// mirrors. Python paths are under src/apeGmsh/opensees/; OpenSees paths are the
// fork's SRC/domain/pattern/ (stock has the same getFactor bodies).
//
// Series args are written as the bridge emits them into /opensees/time_series
// (`params`, h5-schema.md "/opensees/time_series" table).

import assert from "node:assert/strict";
import { test } from "node:test";
import { evaluatePatternFactor, evaluateTimeSeries, resolvePatternSeries, type PatternSeries, type SeriesFactor } from "../src/state/timeSeries.ts";
import type { Definitions, DefObject } from "../src/state/types.ts";

type P = (string | number)[];

const series = (type: string, tag: number, params: P, tables: DefObject["tables"] = {}): DefObject => ({
  path: `/opensees/time_series/${type}_${tag}`,
  groupName: `${type}_${tag}`,
  type,
  tag,
  params,
  attrs: {},
  tables,
});

const pattern = (type: string, tag: number, params: P, attrs: DefObject["attrs"] = {}): DefObject => ({
  path: `/opensees/patterns/${type}_${tag}`,
  groupName: `${type}_${tag}`,
  type,
  tag,
  params,
  attrs,
  tables: {},
});

const defsOf = (ts: DefObject[], pats: DefObject[] = []): Definitions => ({
  decls: null,
  analysis: null,
  timeSeries: ts,
  patterns: pats,
  recorders: [],
  bcs: { fix: null, mass: null },
  stages: [],
  embeddedRebar: null,
  program: null,
});

const at = (ts: DefObject, t: number): number => {
  const r = evaluateTimeSeries(ts, t);
  assert.ok(r.ok, `${ts.groupName} at t=${t} refused: ${r.ok ? "" : r.reason}`);
  return r.factor;
};
const refused = (r: SeriesFactor | PatternSeries, re: RegExp): void => {
  assert.equal(r.ok, false, `expected a refusal matching ${re}`);
  if (!r.ok) assert.match(r.reason, re);
};
const close = (a: number, b: number, tol = 1e-12): void => assert.ok(Math.abs(a - b) <= tol * Math.max(1, Math.abs(b)), `${a} != ${b}`);

test("Constant with and without -factor: factor, or 1 (time_series.py:169-182; ConstantSeries getFactor = cFactor)", () => {
  assert.equal(at(series("Constant", 1, []), 0), 1);
  assert.equal(at(series("Constant", 1, []), 99), 1);
  assert.equal(at(series("Constant", 2, ["-factor", 2.5]), 0), 2.5);
  assert.equal(at(series("Constant", 2, ["-factor", 2.5]), 99), 2.5);
  // A lone number after the tag is not a factor: `timeSeries Linear 3 4.0` makes the parser read `3` as a flag and
  // 4.0 as cFactor, and registers the series under tag 0 (LinearSeries.cpp:58-79, ConstantSeries.cpp:58-80), so
  // `pattern Plain 1 3` finds no series (fork openseespy 79e0623670, probe in PR #3173). Refused by name.
  refused(evaluateTimeSeries(series("Constant", 3, [4]), 7), /lone number 4 after its tag/);
  refused(evaluateTimeSeries(series("Linear", 3, [4]), 0.5), /lone number 4 after its tag/);
});

test("Linear is factor*t and has no start time: a -tStart is refused before and after it (LinearSeries.cpp:112-115; time_series.py:144-158)", () => {
  assert.equal(at(series("Linear", 1, []), 0.4), 0.4);
  assert.equal(at(series("Linear", 1, ["-factor", 3]), 2), 6);
  // Neither LinearSeries (no tStart member) nor the Python Linear (one field, factor) knows a start time,
  // so a series that carries one is named, never evaluated as 0-then-ramp or as a plain ramp.
  const withStart = series("Linear", 2, ["-factor", 3, "-tStart", 1]);
  refused(evaluateTimeSeries(withStart, 0.5), /-tStart/);
  refused(evaluateTimeSeries(withStart, 2), /-tStart/);
});

test("Path -dt with -startTime: interpolated × factor, 0 before startTime (stage_window.py:144-167 path_factor; PathSeries.cpp:371-393)", () => {
  // Samples 10, 20, 30 at t = 1.0, 1.5, 2.0; factor 2.
  const p = series("Path", 1, ["-values", 10, 20, 30, "-dt", 0.5, "-factor", 2, "-startTime", 1]);
  assert.equal(at(p, 0.5), 0);
  assert.equal(at(p, 1.0), 20);
  assert.equal(at(p, 1.25), 30);
  assert.equal(at(p, 1.75), 50);
  // The last sample's time is already past the end: incr2 >= size (stage_window.py:38-40, PathSeries.cpp:383).
  assert.equal(at(p, 2.0), 0);
});

test("Path -prependZero puts a 0 sample first, at startTime (stage_window.py:157-158; PathSeries ctor)", () => {
  // Knots 0, 10, 20 at t = 1.0, 1.5, 2.0; factor 2.
  const p = series("Path", 1, ["-values", 10, 20, "-dt", 0.5, "-factor", 2, "-startTime", 1, "-prependZero"]);
  assert.equal(at(p, 1.0), 0);
  assert.equal(at(p, 1.25), 10);
  assert.equal(at(p, 1.75), 30);
});

test("Path -time: interpolated × factor, closed at both ends, 0 outside (stage_window.py:151-153 np.interp left=0 right=0; PathTimeSeries.cpp:347-404)", () => {
  const p = series("Path", 1, ["-values", 0, 1, 5, "-time", 0, 1, 3, "-factor", 1.5]);
  assert.equal(at(p, -0.1), 0);
  assert.equal(at(p, 0), 0);
  assert.equal(at(p, 0.5), 0.75);
  assert.equal(at(p, 2), 4.5);
  assert.equal(at(p, 3), 7.5);
  assert.equal(at(p, 3.0000001), 0);
});

test("Path -time with a repeated time (a step load) is evaluated: off the jump as path_factor, at it as OpenSees (PathTimeSeries.cpp:375-381)", () => {
  // The Python Path accepts non-decreasing times (time_series.py:253-276 checks only counts and lengths).
  // Off the jump, path_factor (np.interp, stage_window.py:151-153) and OpenSees agree: t = 0.5, 1.5, 2 -> 0, 1, 1.
  // AT the repeated time they disagree: np.interp reads the LAST point with that time (1), while OpenSees, marching
  // forward, stops at the first `time2 >= t` and reads the FIRST (0). D1: the viewer follows OpenSees, which the
  // analysis ran. Expected values below are the fork openseespy's getLoadFactor in a forward LoadControl march
  // (build 79e0623670, probe in PR #3173); path_factor's are given beside them where they differ.
  const step = series("Path", 1, ["-values", 0, 0, 1, 1, "-time", 0, 1, 1, 2]);
  assert.equal(at(step, 0.5), 0);
  assert.equal(at(step, 1), 0); // path_factor: 1
  assert.equal(at(step, 1.5), 1);
  assert.equal(at(step, 2), 1);
  assert.equal(at(step, 2.5), 0);
  const scaled = series("Path", 2, ["-values", 0, 0, 1, 1, "-time", 0, 1, 1, 2, "-factor", 2]);
  assert.deepEqual([0.5, 1, 1.5, 2].map((t) => at(scaled, t)), [0, 0, 2, 2]); // path_factor: 0, 2, 2, 2
  // Three points at one time: the first one's value (OpenSees 0; path_factor 1).
  const triple = series("Path", 3, ["-values", 0, 0, 5, 1, 1, "-time", 0, 1, 1, 1, 2]);
  assert.deepEqual([0.5, 1, 1.5].map((t) => at(triple, t)), [0, 0, 1]);
  // Repeated at the end: the first of them (OpenSees 2; path_factor 9), 0 past it.
  const end = series("Path", 4, ["-values", 0, 2, 9, "-time", 0, 1, 1]);
  assert.deepEqual([0.5, 1, 1.5].map((t) => at(end, t)), [1, 2, 0]);
  // Repeated at the start: the first of them (OpenSees 3; path_factor 7), 0 before it.
  const start = series("Path", 5, ["-values", 3, 7, 7, "-time", 1, 1, 2]);
  assert.deepEqual([0.5, 1, 1.5].map((t) => at(start, t)), [0, 3, 7]);
  // A time that goes back is no history OpenSees can search; it is refused by name.
  refused(evaluateTimeSeries(series("Path", 6, ["-values", 0, 1, 2, "-time", 0, 2, 1]), 0.5), /-time decreases at point 2/);
});

test("Path past its last point: last value × factor under -useLast, else 0 (stage_window.py:149-150, 171-185)", () => {
  const args: P = ["-values", 1, 4, "-dt", 1, "-factor", 2];
  assert.equal(at(series("Path", 1, args), 5), 0);
  assert.equal(at(series("Path", 2, [...args, "-useLast"]), 5), 8);
  assert.equal(at(series("Path", 2, [...args, "-useLast"]), 1), 8);
  // -useLast, -startTime and -prependZero are dropped by OpenSees on the -time route, so the Python Path refuses them there (time_series.py:278-312).
  refused(evaluateTimeSeries(series("Path", 3, ["-values", 1, 4, "-time", 0, 1, "-useLast"]), 5), /-useLast/);
  refused(evaluateTimeSeries(series("Path", 3, ["-values", 1, 4, "-time", 0, 1, "-prependZero"]), 0.5), /-prependZero/);
  refused(evaluateTimeSeries(series("Path", 3, ["-values", 1, 4, "-time", 0, 1, "-startTime", 2]), 0.5), /-startTime/);
});

test("archived time/values datasets under a series: refused by name, the writer never stores them (_h5_write_model.py:599-612; h5-schema.md)", () => {
  // Whether such `values` were already multiplied by `factor` cannot be asked of the writer: it writes only the
  // args, so the datasets are no stream of this schema, and evaluating them either way would be a guess.
  const withTables = series("Path", 1, ["-dt", 0.5, "-factor", 2], {
    values: { path: "/opensees/time_series/Path_1/values", columns: ["value"], rows: [[0], [1], [2]] },
    time: { path: "/opensees/time_series/Path_1/time", columns: ["time"], rows: [[0], [0.5], [1]] },
  });
  refused(evaluateTimeSeries(withTables, 0.75), /'values'.*never stores/);
});

test("time and values of different lengths: refused by name, no silent fallback (time_series.py:254-266)", () => {
  refused(evaluateTimeSeries(series("Path", 1, ["-values", 1, 2, 3, "-time", 0, 1]), 0.5), /2 -time points and 3 -values/);
  refused(evaluateTimeSeries(series("Path", 1, ["-values", 1, 2, "-dt", 0.5, "-time", 0, 1]), 0.5), /both -dt and -time/);
  refused(evaluateTimeSeries(series("Path", 1, ["-values", 1, 2]), 0.5), /neither a positive -dt nor a -time/);
  refused(evaluateTimeSeries(series("Path", 1, ["-filePath", "elcentro.txt", "-dt", 0.02]), 0.5), /external file \(-filePath\)/);
});

test("Trig and Sine, zero_shift, and t at the end points: TrigSeries.cpp:162-172, the window eps-clamped", () => {
  // f*sin(2π(t - t0)/T + φ) + z on [t0, t1]: t0 = 0, t1 = 4, T = 2, f = 10.
  const trig = series("Trig", 1, [0, 4, 2, "-factor", 10]);
  close(at(trig, 0.5), 10);
  assert.equal(at(trig, 5), 0);
  // `Sine` is the same command (OpenSeesTimeSeriesCommands.cpp:84-87).
  close(at(series("Sine", 2, [0, 4, 2, "-factor", 10]), 0.5), 10);
  // The args are positional (time_series.py:371-379: tStart tEnd period), so the t_end / t_finish spelling of a
  // declaration never reaches the evaluator; -phaseShift is OpenSees' other spelling of -shift (TrigSeries.cpp:85).
  close(at(series("Trig", 3, [0, 4, 2, "-factor", 10, "-phaseShift", 0.5]), 1), 10 * Math.sin(Math.PI + 0.5));
  close(at(series("Trig", 3, [0, 4, 2, "-factor", 10, "-shift", 0.5]), 1), 10 * Math.sin(Math.PI + 0.5));

  // zero_shift: φ' = φ - T/(2π)·asin(z/f) (TrigSeries.cpp:167). T = 1, f = 2, z = 1 -> φ' = -1/12.
  const zs = series("Trig", 4, [0, 1, 1, "-factor", 2, "-zeroShift", 1]);
  close(at(zs, 0), 2 * Math.sin(-1 / 12) + 1);
  close(at(zs, 0.25), 2 * Math.sin(Math.PI / 2 - 1 / 12) + 1);
  refused(evaluateTimeSeries(series("Trig", 5, [0, 2, 2, "-zeroShift", 2]), 0.5), /asin's domain/);

  // End points: [t0, t1] closed (TrigSeries.cpp:166); a step time a rounding outside reads the end's value.
  const win = series("Trig", 6, [1, 1.25, 1, "-factor", 2, "-shift", 0.5]);
  close(at(win, 1), 2 * Math.sin(0.5));
  close(at(win, 1 - 2 ** -52), 2 * Math.sin(0.5));
  close(at(win, 1.25), 2 * Math.sin(Math.PI / 2 + 0.5));
  close(at(win, 1.25 + 2 ** -50), 2 * Math.sin(Math.PI / 2 + 0.5));
  assert.equal(at(win, 1.25 + 1e-6), 0);
  assert.equal(at(win, 1 - 1e-6), 0);
});

test("pattern -fact × series is applied once (LoadPattern.cpp:76, 405-411)", () => {
  const lin = series("Linear", 1, ["-factor", 3]);
  // The bridge emits `pattern Plain tag tsTag` with no -fact (pattern.py:835-836): scale 1.
  close((evaluatePatternFactor(defsOf([lin]), pattern("Plain", 1, [1], { series_ref: lin.path }), 0.5) as { factor: number }).factor, 1.5);
  const plain = pattern("Plain", 1, [1, "-fact", 2], { series_ref: lin.path });
  const r = evaluatePatternFactor(defsOf([lin]), plain, 0.5);
  assert.deepEqual(r, { ok: true, factor: 3 });
  const ue = pattern("UniformExcitation", 2, [1, "-accel", 1, "-factor", 0.5], { series_ref: lin.path });
  assert.deepEqual(evaluatePatternFactor(defsOf([lin]), ue, 2), { ok: true, factor: 3 });
  refused(evaluatePatternFactor(defsOf([lin]), pattern("Plain", 1, [1, "-fact", 2, "-fact", 3]), 0.5), /scale factor twice/);
});

test("a pattern with no series, or an unknown series tag, is refused, never a silent 1 (pattern.py:328, 928: series is required)", () => {
  const lin = series("Linear", 1, []);
  const defs = defsOf([lin]);
  refused(resolvePatternSeries(defs, pattern("H5DRM", 3, ["drm.h5drm", 1])), /names no timeSeries/);
  refused(resolvePatternSeries(defs, pattern("Plain", 1, [])), /names no timeSeries/);
  refused(resolvePatternSeries(defs, pattern("Plain", 1, [7])), /timeSeries tag 7, which is not in/);
  refused(resolvePatternSeries(defs, pattern("Plain", 1, [1], { series_ref: "/opensees/time_series/Path_9" })), /names no \/opensees\/time_series member/);
  refused(resolvePatternSeries(defs, pattern("Plain", 1, [1], { series_ref: 3 })), /not a path/);
  // By the writer's series_ref, which it resolves from the args (_h5_write_model.py:659-680), else by the tag in the args.
  assert.equal((resolvePatternSeries(defs, pattern("Plain", 1, [7], { series_ref: lin.path })) as { series: DefObject }).series, lin);
  assert.equal((resolvePatternSeries(defs, pattern("Plain", 1, [1], { series_ref: lin.path })) as { series: DefObject }).series, lin);
  assert.equal((resolvePatternSeries(defs, pattern("Plain", 1, [1])) as { series: DefObject }).series, lin);
  assert.equal((resolvePatternSeries(defs, pattern("UniformExcitation", 2, [1, "-accel", 1])) as { series: DefObject }).series, lin);
  // A type the viewer does not evaluate is named, not read as 1.
  refused(evaluateTimeSeries(series("Pulse", 4, [0, 1, 0.5, 0.5]), 0.2), /type 'Pulse'/);
  refused(evaluateTimeSeries(series("Rectangular", 5, [0, 1]), 0.2), /type 'Rectangular'/);
});

test("a non-finite step time is refused, not evaluated to NaN", () => {
  for (const t of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
    refused(evaluateTimeSeries(series("Constant", 1, []), t), /non-finite/);
    refused(evaluateTimeSeries(series("Linear", 1, []), t), /non-finite/);
  }
});
