// V4c1 (#1756): the contour's pure parts (fields, labels, colormaps, ranges
// and what the legend says about them), the reducer's guards, and the seams:
// the history-scan cancel, a reload that loses the field, a partial write
// refused per component. VF-a (#2939): the viewport's contour surfaces (the
// faces, the frame-extrusion fill) sample the colormap per fragment.

import assert from "node:assert/strict";
import { copyFileSync, readdirSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { join, relative, sep } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import * as h5wasm from "h5wasm/node";
import * as THREE from "three";
import { ResultsHost } from "../../src/main/results.ts";
import { LadrunoError, openLadruno } from "../../src/reader/ladruno.ts";
import type { ResultsH5 } from "../../src/reader/results.ts";
import { mountHeader } from "../../src/panels/header.ts";
import { contourLines, mountLegend, rampCss } from "../../src/panels/legend.ts";
import { colormapTexture, NO_DATA_U, RAMP_TEXELS, shownAt, TEXTURE_WIDTH } from "../../src/renderer/colormapTexture.ts";
import { contourColours, contourKey, toLinear } from "../../src/renderer/contour.ts";
import { Viewport } from "../../src/renderer/viewport.ts";
import { noHeldSources, type SceneInputs } from "../../src/renderer/sceneInputs.ts";
import { SurfacesLayer } from "../../src/renderer/surfaces.ts";
import { CMAPS, CMAP_NAMES, climOf, columnOf, fieldsOf, gaussFields, LADRUNO_AXIS_MAP, MAGNITUDE, NO_DATA_RGB, nodalFields, primitiveColours, rampT, sampleCmap, vertexValues } from "../../src/state/contour.ts";
import { classifyFieldDimension, contourFieldsOf, contourView, noticesOf, resolveFieldUnits } from "../../src/state/selectors.ts";
import { Store } from "../../src/state/store.ts";
import type { ContourCmap, ContourScan, MeshInfo, State } from "../../src/state/types.ts";
import { opened, STAGED, STAGED_RESULTS, tick, until } from "./harness.ts";
import { tempDir } from "../tmpdir.ts";

const FRAME3D_MODEL = fileURLToPath(new URL("../../fixtures/ladruno_frame3d.h5", import.meta.url));
const FRAME3D_LADRUNO = fileURLToPath(new URL("../../fixtures/ladruno_frame3d.ladruno", import.meta.url));

// -- fields and labels ----------------------------------------------------------

test("nodal fields: axis components grouped by field, the magnitude for translational vectors only, names from the file", () => {
  const f = nodalFields(["rotation_z", "displacement_x", "displacement_y", "pore_pressure", "reaction_force_x", "reaction_force_z", "velocity_x"]);
  const shape = f.map((x) => [x.name, x.components.map((c) => `${c.label}=${c.datasets.join("+")}`)]);
  assert.deepEqual(shape, [
    ["rotation", ["z=rotation_z"]],
    ["displacement", ["magnitude=displacement_x+displacement_y", "x=displacement_x", "y=displacement_y"]],
    ["pore_pressure", ["pore_pressure=pore_pressure"]],
    ["reaction_force", ["magnitude=reaction_force_x+reaction_force_z", "x=reaction_force_x", "z=reaction_force_z"]],
    ["velocity", ["x=velocity_x"]],
  ]);
  // Each axis label names the dataset of that axis (an off-by-one would pair x with y's data).
  for (const fld of f) for (const c of fld.components) if (!c.magnitude && c.label.length === 1) assert.equal(c.key, `${fld.name}_${c.label}`);
  assert.equal(f[1]!.components[0]!.key, MAGNITUDE);
});

test("an unnamed component (a name ending in `_`) renders as [k], never as a guessed axis", () => {
  const f = nodalFields(["strain_x", "strain_", "strain_y"]);
  assert.deepEqual(f[0]!.components.map((c) => [c.label, c.key]), [["x", "strain_x"], ["y", "strain_y"], ["[2]", "strain_"]]);
});

// -- colormaps ------------------------------------------------------------------

test("jet is matplotlib's segment data at its breakpoints; diverging wavefield maps centre on white; the no-data colour is far from every ramp", () => {
  assert.deepEqual(CMAP_NAMES, [
    "jet", "turbo", "viridis", "plasma", "inferno", "magma",
    "coolwarm", "RdBu_r", "RdBu", "bwr", "seismic", "BrBG", "Spectral",
  ]);
  assert.deepEqual(Object.keys(CMAPS), [...CMAP_NAMES]);
  assert.deepEqual(sampleCmap("jet", 0), [0, 0, 0.5]);
  assert.deepEqual(sampleCmap("jet", 1), [0.5, 0, 0]);
  const mid = sampleCmap("jet", 0.5);
  // red (0.35 -> 0.66: 0 -> 1), green (0.375 -> 0.64: 1), blue (0.34 -> 0.65: 1 -> 0)
  assert.ok(Math.abs(mid[0] - 0.15 / 0.31) < 1e-12 && mid[1] === 1 && Math.abs(mid[2] - 0.15 / 0.31) < 1e-12, `jet(0.5) = ${mid}`);
  // Symmetric blue-white-red wavefield maps: negative is blue (b > r), zero is neutral white, positive is red (r > b).
  for (const wf of ["RdBu_r", "bwr", "seismic"] as const) {
    const lo = sampleCmap(wf, 0), zero = sampleCmap(wf, 0.5), hi = sampleCmap(wf, 1);
    assert.ok(lo[2] > lo[0] && hi[0] > hi[2], `${wf} endpoints: ${lo} -> ${hi}`);
    assert.ok(zero[0] > 0.95 && zero[1] > 0.95 && zero[2] > 0.95, `${wf}(0.5) = ${zero}`);
  }
  for (const [t0, t1] of [[0, 1], [0.25, 0.75], [0.5, 0.5], [1, 0]] as const) {
    const a = sampleCmap("RdBu", t0), b = sampleCmap("RdBu_r", t1);
    assert.ok(Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) < 1e-12, `RdBu(${t0}) vs RdBu_r(${t1})`);
  }
  for (const cmap of CMAP_NAMES) {
    const stops = CMAPS[cmap];
    assert.equal(stops[0]![0], 0, `${cmap} starts at 0`);
    assert.equal(stops.at(-1)![0], 1, `${cmap} ends at 1`);
    for (let i = 0; i < stops.length; i++) {
      const [t, r, g, b] = stops[i]!;
      if (i > 0) assert.ok(t > stops[i - 1]![0], `${cmap} stop ${i} strictly increases`);
      assert.ok(r >= 0 && r <= 1 && g >= 0 && g <= 1 && b >= 0 && b <= 1, `${cmap} stop ${i} in [0,1]`);
    }
    const grad = rampCss(cmap);
    assert.match(grad, /^linear-gradient\(to right, rgb\(\d+,\d+,\d+\) 0\.0%(?:, rgb\(\d+,\d+,\d+\) \d+\.\d%)+, rgb\(\d+,\d+,\d+\) 100\.0%\)$/);
    for (let i = 0; i <= 200; i++) {
      const c = sampleCmap(cmap, i / 200);
      const d = Math.hypot(c[0] - NO_DATA_RGB[0], c[1] - NO_DATA_RGB[1], c[2] - NO_DATA_RGB[2]);
      assert.ok(d > 0.15, `${cmap}(${i / 200}) is ${d.toFixed(3)} from the no-data colour`);
    }
  }
});

test("vertex values: a node not in _ids, and a NaN, are no data (NaN), never 0", () => {
  const column = new Map([[10, 0], [11, 1], [12, 2]]);
  const x = Float64Array.of(1, NaN, -3);
  const y = Float64Array.of(0, 2, 4);
  const nodes = Float64Array.of(10, 11, 12, 99, NaN);
  assert.deepEqual(Array.from(vertexValues(nodes, column, [x], false)), [1, NaN, -3, NaN, NaN]);
  assert.deepEqual(Array.from(vertexValues(nodes, column, [x, y], true)), [1, NaN, 5, NaN, NaN]);
  // A primitive with one missing vertex is no data whole; a range with no finite value colours nothing.
  const vals = Float64Array.of(0, 1, 2, 0, NaN, 2);
  const { rgb, noData } = primitiveColours(vals, Int32Array.of(0, 1), 3, { min: 0, max: 2 }, "jet");
  assert.equal(noData, 1);
  for (let v = 3; v < 6; v++) assert.deepEqual(Array.from(rgb.subarray(3 * v, 3 * v + 3)), NO_DATA_RGB.map(Math.fround));
  assert.deepEqual(Array.from(rgb.subarray(0, 3)), sampleCmap("jet", 0).map(Math.fround));
  assert.equal(primitiveColours(vals, Int32Array.of(0), 3, { min: null, max: null }, "jet").noData, 1);
});

// -- the range mode, and what the legend says --------------------------------------

test("the range mode is always stated: history (scanning, done, failed, another key's scan), this step, fixed", () => {
  const step = { min: 1, max: 2 };
  const scan = (p: Partial<ContourScan>): ContourScan => ({ key: "K", status: "running", done: 0, total: 4, min: null, max: null, error: null, ...p });
  const h = { range: "history" as const, fixed: null };
  const at = (c: Parameters<typeof climOf>[0], sc: ContourScan | null, key = "K") => {
    const r = climOf(c, step, sc, key);
    return [r.mode, r.min, r.max, r.label];
  };
  assert.deepEqual(at(h, null), ["step", 1, 2, "range: this step (history scan 0%)"]);
  assert.deepEqual(at(h, scan({ done: 1 })), ["step", 1, 2, "range: this step (history scan 25%)"]);
  assert.deepEqual(at(h, scan({ status: "done", done: 4, min: -1, max: 9 })), ["history", -1, 9, "range: whole history (4 steps)"]);
  assert.deepEqual(at(h, scan({ status: "failed", error: "boom" })), ["step", 1, 2, "range: this step (history scan failed: boom)"]);
  assert.deepEqual(at(h, scan({ status: "done", done: 4, min: -1, max: 9 }), "OTHER"), ["step", 1, 2, "range: this step (history scan 0%)"], "a scan of another key is not this one's");
  assert.deepEqual(at({ range: "step", fixed: null }, scan({ status: "done", min: -1, max: 9 })), ["step", 1, 2, "range: this step"]);
  assert.deepEqual(at({ range: "fixed", fixed: { min: -5, max: 5 } }, null), ["fixed", -5, 5, "range: fixed (user)"]);
});

test("the legend states the field, the component, the range mode, and a step still loading", async () => {
  const h = await opened();
  h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 2, step: 0 } });
  h.store.dispatch({ type: "setColourBy", by: "contour" });
  const v0 = contourView(h.store.get());
  assert.ok(v0.state === "ready");
  assert.equal(contourLines(h.store.get(), v0).state, "step 1 loading");
  await until(() => h.store.get().contour.scan?.status === "done", "the history scan");
  await until(() => (contourView(h.store.get()) as { stepMeasured?: boolean }).stepMeasured === true, "the step range");
  const v = contourView(h.store.get());
  assert.ok(v.state === "ready");
  const l = contourLines(h.store.get(), v);
  assert.deepEqual([l.title, l.range, l.state], ["displacement · magnitude", "range: whole history (4 steps)", null]);
  h.store.dispatch({ type: "setContourRange", range: "step" });
  assert.equal(contourLines(h.store.get(), contourView(h.store.get()) as Extract<ReturnType<typeof contourView>, { state: "ready" }>).range, "range: this step");
  h.effects.dispose();
});

// -- the reducer's guards ---------------------------------------------------------

test("the reducer refuses a pick the stage does not have, a bad fixed range, an unknown colormap, and drops stale ranges", async () => {
  const h = await opened();
  h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 2, step: 0 } });
  h.store.dispatch({ type: "setColourBy", by: "contour" });
  const s = h.store.get();
  assert.deepEqual([s.contour.field, s.contour.component], ["displacement", MAGNITUDE], "the default pick: the first field's magnitude");
  assert.throws(() => h.store.dispatch({ type: "setContourField", field: "displacement", component: "displacement_w" }), RangeError);
  assert.throws(() => h.store.dispatch({ type: "setContourField", field: "rotation", component: "rotation_z" }), RangeError);
  assert.throws(() => h.store.dispatch({ type: "setContourRange", range: "fixed", fixed: { min: 2, max: 1 } }), RangeError);
  assert.throws(() => h.store.dispatch({ type: "setContourRange", range: "fixed", fixed: { min: NaN, max: 1 } }), RangeError);
  assert.throws(() => h.store.dispatch({ type: "setContourCmap", cmap: "rainbow" as never }), RangeError);
  const before = h.store.get();
  h.store.dispatch({ type: "contourStepRange", key: "another|step", min: 0, max: 1 });
  h.store.dispatch({ type: "contourScan", scan: { key: "another", status: "done", done: 1, total: 1, min: 0, max: 1, error: null } });
  assert.equal(h.store.get().contour.stepRange, before.contour.stepRange);
  assert.equal(h.store.get().contour.scan?.key ?? null, before.contour.scan?.key ?? null);
  h.effects.dispose();
});

// -- seams ------------------------------------------------------------------------

test("a field change cancels the running history scan; its late answer never lands", async () => {
  const h = await opened(undefined, undefined, { scanOpts: { chunkSteps: 1, paceMs: 40 } });
  h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 2, step: 0 } });
  h.store.dispatch({ type: "setColourBy", by: "contour" });
  await until(() => h.calls.scans.length === 1 && h.host.runningScans().length === 1, "the first scan");
  const first = h.calls.scans[0]!.scanId;
  h.store.dispatch({ type: "setContourField", field: "displacement", component: "displacement_x" });
  await tick();
  assert.deepEqual(h.calls.cancels, [first], "the magnitude scan was cancelled in main");
  await until(() => h.store.get().contour.scan?.status === "done", "the displacement_x scan");
  assert.equal(h.host.runningScans().length, 0, "no scan left running");
  const sc = h.store.get().contour.scan!;
  assert.ok(sc.key.endsWith("|displacement|displacement_x"), sc.key);
  assert.equal(h.calls.scans.length, 2);
  assert.deepEqual(h.calls.scans[1]!.components, ["displacement_x"]);
  h.effects.dispose();
});

test("reload: a re-read cancels the scan; a re-read without the picked component clears the pick with a notice", async () => {
  const h = await opened(undefined, undefined, { scanOpts: { chunkSteps: 1, paceMs: 40 } });
  h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 2, step: 0 } });
  h.store.dispatch({ type: "setColourBy", by: "contour" });
  h.store.dispatch({ type: "setContourField", field: "displacement", component: "displacement_y" });
  await until(() => h.host.runningScans().length === 1, "a running scan");
  const running = h.calls.scans.at(-1)!.scanId;
  // The same file read again (a D1 re-run): the old scan stops; the ranges measured on it are forgotten.
  await h.effects.openResults(STAGED_RESULTS);
  assert.ok(h.calls.cancels.includes(running), "the scan was cancelled when the file was read again");
  // A re-read whose stage lost displacement_y: the pick is cleared, with a typed notice, and not re-picked on the next scrub.
  const s = h.store.get();
  const info = { ...s.results!, stages: s.results!.stages.map((st, i) => (i === 2 ? { ...st, nodal: st.nodal.filter((c) => c !== "displacement_y") } : st)) };
  h.store.dispatch({ type: "resultsLoaded", info, sizeBytes: 0, readMs: 0, warnings: [] });
  const after = h.store.get();
  assert.deepEqual([after.contour.field, after.contour.component, after.contour.scan, after.contour.stepRange], [null, null, null, null]);
  assert.match(after.contour.notice!, /has no displacement displacement_y in stage unprop: the contour pick was cleared/);
  assert.ok(noticesOf(after).includes(after.contour.notice!));
  h.store.dispatch({ type: "setResultStep", step: 1 });
  assert.equal(h.store.get().contour.field, null, "a scrub does not re-pick behind the notice");
  assert.equal(contourView(h.store.get()).state, "unavailable");
  h.store.dispatch({ type: "setContourField", field: "displacement", component: "displacement_x" });
  assert.equal(h.store.get().contour.notice, null);
  h.effects.dispose();
});

test("ResultsHost: a cancel stops a running scan, and so does opening the file again", async () => {
  const host = new ResultsHost(h5wasm as unknown as ResultsH5, h5wasm.ready, { idleMs: 50 });
  await host.open(STAGED_RESULTS);
  const req = { path: STAGED_RESULTS, stage: "stage_2", components: ["displacement_x"], magnitude: false, scanId: 7 };
  const a = host.scan(req, () => {}, { chunkSteps: 1, paceMs: 30 });
  host.cancelScan(7);
  assert.deepEqual(await a, { ok: false, scanId: 7, cancelled: true, error: "cancelled" });
  const b = host.scan({ ...req, scanId: 8 }, () => {}, { chunkSteps: 1, paceMs: 30 });
  await new Promise((r) => setTimeout(r, 5));
  await host.open(STAGED_RESULTS);
  assert.deepEqual(await b, { ok: false, scanId: 8, cancelled: true, error: "cancelled" });
  const c = await host.scan({ ...req, scanId: 9 }, () => {});
  assert.ok(c.ok && c.steps === 4);
  host.close();
});

test("a refused translational axis withdraws the magnitude: it is shown refused, never offered over the surviving axes, never scanned", async () => {
  // The review's reproducer: x and y are (2, 3), z is (2, 2) with 3 _ids, so z is refused.
  await h5wasm.ready;
  const path = join(tempDir("v4c1-"), "zrefused.results.h5");
  const f = new h5wasm.File(path, "w");
  f.create_attribute("results_schema_version", "1.0.0");
  const st = f.create_group("stages").create_group("stage_0");
  st.create_attribute("name", "pushover");
  st.create_attribute("kind", "static");
  st.create_dataset({ name: "time", data: new Float64Array([0, 1]) });
  const n = st.create_group("partitions").create_group("partition_0").create_group("nodes");
  n.create_dataset({ name: "_ids", data: new BigInt64Array([1n, 2n, 3n]) });
  n.create_dataset({ name: "displacement_x", data: new Float64Array([0, 1, 2, 3, 4, 5]), shape: [2, 3] });
  n.create_dataset({ name: "displacement_y", data: new Float64Array([0, 0, 0, 0, 0, 0]), shape: [2, 3] });
  n.create_dataset({ name: "displacement_z", data: new Float64Array([100, 100, 100, 100]), shape: [2, 2] });
  f.close();
  const host = new ResultsHost(h5wasm as unknown as ResultsH5, h5wasm.ready);
  const a = await host.open(path);
  assert.ok(a.ok, a.ok ? "" : a.error);
  const stage = a.meta.stages[0]!;
  assert.deepEqual(stage.nodal, ["displacement_x", "displacement_y"]);
  const [disp] = fieldsOf({ ...stage, refusedNodal: stage.refusedNodal });
  assert.deepEqual(disp!.components.map((c) => c.label), ["x", "y"], "no magnitude over x and y alone");
  assert.match(disp!.magnitudeRefused!, /^displacement_z not read \(.*has 2 value columns and _ids has 3 node ids/);
  assert.equal(nodalFields(stage.nodal).find((x) => x.name === "displacement")!.components[0]!.label, "magnitude", "without the refusal the axes would offer one");
  host.close();
  // In the app: the refused stage shown, colour by contour; the default pick is x, a magnitude pick is refused, and no scan reads a magnitude.
  const h = await opened();
  const s = h.store.get();
  const info = {
    ...s.results!,
    stages: s.results!.stages.map((x, i) => (i === 2 ? { ...x, nodal: x.nodal.filter((c) => c !== "displacement_z"), refusedNodal: [{ component: "displacement_z", reason: "a partial write" }] } : x)),
  };
  h.store.dispatch({ type: "resultsLoaded", info, sizeBytes: 0, readMs: 0, warnings: [] });
  h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 2, step: 0 } });
  h.store.dispatch({ type: "setColourBy", by: "contour" });
  assert.deepEqual([h.store.get().contour.field, h.store.get().contour.component], ["displacement", "displacement_x"]);
  assert.throws(() => h.store.dispatch({ type: "setContourField", field: "displacement", component: MAGNITUDE }), RangeError);
  assert.equal(contourFieldsOf(h.store.get())!.fields[0]!.magnitudeRefused, "displacement_z not read (a partial write)");
  await until(() => h.store.get().contour.scan?.status === "done", "the history scan");
  assert.ok(h.calls.scans.length > 0 && h.calls.scans.every((c) => !c.magnitude), JSON.stringify(h.calls.scans));
  h.effects.dispose();
});

test("a re-read always recolours: the colour key changes although the step, the component and the range do not", async () => {
  const h = await opened();
  const shown = () => {
    const v = contourView(h.store.get());
    return v.state === "ready" && v.stepMeasured && h.effects.currentStep()?.step === 3 ? v : null;
  };
  h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 2, step: 0 } });
  h.store.dispatch({ type: "setResultStep", step: 3 });
  h.store.dispatch({ type: "setColourBy", by: "contour" });
  // Path 1: a fixed range, unchanged across the re-read.
  h.store.dispatch({ type: "setContourRange", range: "fixed", fixed: { min: 0, max: 1 } });
  await until(() => shown() !== null, "the step, fixed range");
  const before = shown()!;
  await h.effects.openResults(STAGED_RESULTS);
  await until(() => shown() !== null, "the step after the re-read");
  const after = shown()!;
  assert.deepEqual([after.keys.step, after.clim.min, after.clim.max], [before.keys.step, before.clim.min, before.clim.max]);
  assert.notEqual(contourKey(after), contourKey(before), "fixed range: the re-read changes the key");
  // Path 2: history mode at the last step, where the step range equals the history range.
  h.store.dispatch({ type: "setContourRange", range: "history" });
  await until(() => h.store.get().contour.scan?.status === "done" && shown() !== null, "the history range");
  const hist = shown()!;
  const sr = h.store.get().contour.stepRange!;
  assert.deepEqual([hist.clim.mode, hist.clim.min, hist.clim.max], ["history", sr.min, sr.max], "the step range equals the history range here");
  await h.effects.openResults(STAGED_RESULTS);
  await until(() => h.store.get().contour.scan?.status === "done" && shown() !== null, "the history range after the re-read");
  const hist2 = shown()!;
  assert.deepEqual([hist2.keys.step, hist2.clim.min, hist2.clim.max], [hist.keys.step, hist.clim.min, hist.clim.max]);
  assert.notEqual(contourKey(hist2), contourKey(hist), "history range: the re-read changes the key");
  h.effects.dispose();
});

test("partial write: a component whose value columns disagree with _ids is refused alone, with a banner; the file still opens", async () => {
  await h5wasm.ready;
  const path = join(tempDir("v4c1-"), "partial.results.h5");
  const f = new h5wasm.File(path, "w");
  f.create_attribute("results_schema_version", "1.0.0");
  const st = f.create_group("stages").create_group("stage_0");
  st.create_attribute("name", "pushover");
  st.create_attribute("kind", "static");
  st.create_dataset({ name: "time", data: new Float64Array([0, 1]) });
  const n = st.create_group("partitions").create_group("partition_0").create_group("nodes");
  n.create_dataset({ name: "_ids", data: new BigInt64Array([1n, 2n, 3n]) });
  n.create_dataset({ name: "displacement_x", data: new Float64Array([0, 1, 2, 3, 4, 5]), shape: [2, 3] });
  n.create_dataset({ name: "displacement_y", data: new Float64Array([0, 1, 2, 3]), shape: [2, 2] });
  f.close();
  const host = new ResultsHost(h5wasm as unknown as ResultsH5, h5wasm.ready);
  const a = await host.open(path);
  assert.ok(a.ok, a.ok ? "" : a.error);
  const stage = a.meta.stages[0]!;
  assert.deepEqual(stage.nodal, ["displacement_x"]);
  assert.equal(stage.refusedNodal.length, 1);
  assert.equal(stage.refusedNodal[0]!.component, "displacement_y");
  assert.match(stage.refusedNodal[0]!.reason, /has 2 value columns and _ids has 3 node ids \(a partial write\)/);
  // The picker offers what was read and lists the refusal; the banner says it.
  assert.deepEqual(nodalFields(stage.nodal).map((x) => x.components.map((c) => c.label)), [["x"]]);
  const h = await opened();
  const s = h.store.get();
  const info = { ...s.results!, stages: s.results!.stages.map((x, i) => (i === 2 ? { ...x, refusedNodal: stage.refusedNodal } : x)) };
  h.store.dispatch({ type: "resultsLoaded", info, sizeBytes: 0, readMs: 0, warnings: [] });
  h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 2, step: 0 } });
  assert.deepEqual(contourFieldsOf(h.store.get())!.refused, stage.refusedNodal);
  assert.ok(noticesOf(h.store.get()).some((t) => t.startsWith("Nodal component displacement_y not read: ")));
  host.close();
  h.effects.dispose();
});

test("baseUnits: setContourUnits converts forces, moments, curvatures, and lengths and labels display units", () => {
  const rf = resolveFieldUnits("reaction_force", "nodal", "kN_m_s", "tf_m_s", "static");
  assert.equal(rf.unit, "tf");
  assert.ok(Math.abs(rf.factor - 1000 / 9806.65) < 1e-15);
  const wa = resolveFieldUnits("wood_armer_neg", "element", "kN_m_s", "tf_m_s", "static");
  assert.equal(wa.unit, "tf·m/m");
  assert.ok(Math.abs(wa.factor - 1000 / 9806.65) < 1e-15);
  const rm = resolveFieldUnits("rib_moment_pos", "element", "kN_m_s", "tf_m_s", "static");
  assert.equal(rm.unit, "tf·m");
  assert.ok(Math.abs(rm.factor - 1000 / 9806.65) < 1e-15);
  const dispMm = resolveFieldUnits("displacement", "nodal", "kN_m_s", "N_mm_s", "static");
  assert.equal(dispMm.unit, "mm");
  assert.equal(dispMm.factor, 1000);
  const modeDisp = resolveFieldUnits("displacement", "nodal", "kN_m_s", "N_mm_s", "mode");
  assert.equal(modeDisp.unit, null);
  assert.equal(modeDisp.factor, 1);

  // 1-D beam line-diagram canonical names & keys:
  const mzMm = resolveFieldUnits("bending_moment_z", "element", "kN_m_s", "N_mm_s", "static");
  assert.equal(mzMm.unit, "N·mm");
  assert.equal(mzMm.factor, 1e6);
  const myTf = resolveFieldUnits("bending_moment_y", "element", "kN_m_s", "tf_m_s", "static");
  assert.equal(myTf.unit, "tf·m");
  assert.ok(Math.abs(myTf.factor - 1000 / 9806.65) < 1e-15);
  const vyN = resolveFieldUnits("shear_y", "element", "kN_m_s", "N_mm_s", "static");
  assert.equal(vyN.unit, "N");
  assert.equal(vyN.factor, 1000);
  const kyMm = resolveFieldUnits("curvature_y", "element", "kN_m_s", "N_mm_s", "static");
  assert.equal(kyMm.unit, "1/mm");
  assert.ok(Math.abs(kyMm.factor - 1e-3) < 1e-15);
  const kzM = resolveFieldUnits("curvature_z", "element", "N_mm_s", "kN_m_s", "static");
  assert.equal(kzM.unit, "1/m");
  assert.equal(kzM.factor, 1000);
  const twistRate = resolveFieldUnits("torsional_strain", "element", "kN_m_s", "N_mm_s", "static");
  assert.equal(twistRate.unit, "1/mm");
  assert.ok(Math.abs(twistRate.factor - 1e-3) < 1e-15);
  assert.equal(classifyFieldDimension("axial_extension", "element").kind, "length");
  assert.equal(classifyFieldDimension("chord_rotation_z", "element").kind, "angle");
  assert.equal(classifyFieldDimension("axial_strain", "element").kind, "dimensionless");
  assert.equal(classifyFieldDimension("shear_strain_y", "element").kind, "dimensionless");
  assert.equal(classifyFieldDimension("N", "element").kind, "force");
  assert.equal(classifyFieldDimension("T", "element").kind, "moment");
});

test("global Units control in #header renders Native (when undeclared) & Units dropdowns, and #legend has no unit dropdowns", async () => {
  const h = await opened();
  const prevDoc = (globalThis as { document?: unknown }).document;
  class FakeDomEl {
    tagName: string;
    id = "";
    className = "";
    title = "";
    value = "";
    type = "";
    step = "";
    min = "";
    label = "";
    hidden = false;
    disabled = false;
    selected = false;
    dataset: Record<string, string | undefined> = {};
    style: Record<string, string> = {};
    children: (FakeDomEl | string)[] = [];
    parent: FakeDomEl | null = null;
    listeners = new Map<string, ((ev?: unknown) => void)[]>();
    constructor(tag: string) {
      this.tagName = tag.toUpperCase();
    }
    append(...xs: (FakeDomEl | string)[]) {
      for (const x of xs) {
        if (typeof x !== "string") x.parent = this;
        this.children.push(x);
      }
    }
    replaceChildren(...xs: (FakeDomEl | string)[]) {
      this.children = [];
      this.append(...xs);
    }
    remove() {
      if (this.parent) {
        this.parent.children = this.parent.children.filter((c) => c !== this);
      }
    }
    addEventListener(type: string, fn: (ev?: unknown) => void) {
      const arr = this.listeners.get(type) ?? [];
      arr.push(fn);
      this.listeners.set(type, arr);
    }
    removeEventListener(type: string, fn: (ev?: unknown) => void) {
      const arr = this.listeners.get(type) ?? [];
      this.listeners.set(
        type,
        arr.filter((f) => f !== fn),
      );
    }
    trigger(type: string) {
      for (const fn of this.listeners.get(type) ?? []) fn();
    }
    get textContent(): string {
      return this.children.map((c) => (typeof c === "string" ? c : c.textContent)).join("");
    }
    set textContent(v: string) {
      this.children = [v];
    }
    all(pred: (e: FakeDomEl) => boolean): FakeDomEl[] {
      const out: FakeDomEl[] = pred(this) ? [this] : [];
      for (const c of this.children) if (typeof c !== "string") out.push(...c.all(pred));
      return out;
    }
  }
  const headerEl = new FakeDomEl("header");
  const fileNameEl = new FakeDomEl("span");
  const fileStatsEl = new FakeDomEl("span");
  const legendEl = new FakeDomEl("aside");
  const displayEl = new FakeDomEl("aside");
  const deformEl = new FakeDomEl("aside");
  const scaleEl = new FakeDomEl("div");
  const contourEl = new FakeDomEl("aside");
  headerEl.append(fileNameEl, fileStatsEl);
  (globalThis as { document?: unknown }).document = {
    title: "",
    documentElement: { dataset: { theme: "dark" } },
    createElement: (t: string) => new FakeDomEl(t),
    getElementById: (id: string) => {
      if (id === "header") return headerEl;
      if (id === "file-name") return fileNameEl;
      if (id === "file-stats") return fileStatsEl;
      if (id === "legend") return legendEl;
      if (id === "display") return displayEl;
      if (id === "deform") return deformEl;
      if (id === "viewport-scale") return scaleEl;
      if (id === "contour") return contourEl;
      return null;
    },
  };
  let unHeader: (() => void) | null = null;
  let unLegend: (() => void) | null = null;
  try {
    h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 2, step: 1 } });
    h.store.dispatch({ type: "setColourBy", by: "contour" });
    await until(() => h.store.get().contour.scan?.status === "done", "contour scan");

    unHeader = mountHeader(h.store);
    unLegend = mountLegend(h.store);
    // The deformed shape's state rebuilds its own card, never the group rows (with deformed on, it changes on every step).
    const groupRow = legendEl.all((e) => e.className.startsWith("legend-row"))[0];
    assert.ok(groupRow, "the legend lists a group");
    h.store.dispatch({ type: "setDeform", on: true });
    assert.equal(legendEl.all((e) => e.className.startsWith("legend-row"))[0], groupRow);
    h.store.dispatch({ type: "setDeform", on: false });

    // 1. Undeclared file: #header shows both .header-units-source ("Native") and .header-units-target ("Units")
    assert.equal(headerEl.hidden, false);
    assert.equal(headerEl.all((e) => e.className === "header-units-source").length, 1);
    assert.equal(headerEl.all((e) => e.className === "header-units-target").length, 1);
    // #legend has NO .contour-units dropdowns, but keeps the contoured field's
    // own units note: the header's tooltip only ever describes displacement.
    assert.equal(legendEl.all((e) => e.className.includes("contour-units")).length, 0);
    // The scale keeps the contoured field's own units note, as its title's tooltip;
    // the card states neither: the header's tooltip only ever describes displacement.
    assert.ok(!legendEl.textContent.includes("Units:"));
    assert.equal(legendEl.all((e) => e.className === "contour-title").length, 0);
    assert.equal(scaleEl.all((e) => e.className === "vs-title")[0]!.title, "Units: not stored in the results file.");
    // The colour range is set on the scale in the viewport, not on the card.
    assert.equal(legendEl.all((e) => e.className.includes("contour-modes")).length, 0);
    assert.equal(scaleEl.all((e) => e.className.includes("contour-modes")).length, 1);
    // The field picker is on the Contour card, not on Physical groups.
    assert.equal(legendEl.all((e) => e.className.includes("contour-field")).length, 0);
    assert.equal(contourEl.all((e) => e.className.includes("contour-field")).length, 1);
    // The scale is the only colour bar.
    assert.equal(legendEl.all((e) => e.className.includes("contour-ramp")).length, 0);
    assert.equal(scaleEl.all((e) => e.className.includes("vs-ramp")).length, 1);
    // The Contour card carries no units note, title, range modes or colour bar either.
    for (const cls of ["contour-units", "contour-title", "contour-modes", "contour-ramp"]) assert.equal(contourEl.all((e) => e.className.includes(cls)).length, 0, cls);
    assert.ok(!contourEl.textContent.includes("Units:"));
    // A step in contour mode rebuilds the Contour card and the scale, never the group rows (a click on one stays).
    const rowOf = () => legendEl.all((e) => e.className.startsWith("legend-row"))[0];
    const row0 = rowOf();
    assert.ok(row0, "Physical groups lists its rows while a contour is on");
    h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 2, step: 0 } });
    assert.equal(rowOf(), row0, "the same row element after a step change");
    h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 2, step: 1 } });
    // A colormap set elsewhere than its own control (Spotlight, the agent) still reaches the Display card's control.
    const other = CMAP_NAMES.find((n) => n !== h.store.get().contour.cmap)!;
    h.store.dispatch({ type: "setContourCmap", cmap: other });
    const cmapShown = () => displayEl.all((e) => e.className === "cmap-name")[0]?.textContent;
    assert.equal(cmapShown(), other, "the Display card shows the colormap in use");
    // The switch: Physical groups has no contour button; off returns to the mode contour came from.
    assert.ok(!legendEl.all((e) => e.tagName === "BUTTON").some((b) => b.textContent === "contour"));
    const toggle = () => contourEl.all((e) => e.className.includes("contour-toggle"))[0]!;
    toggle().trigger("click");
    assert.equal(h.store.get().visibility.colourBy, "group");
    assert.equal(scaleEl.hidden, true, "no contour, no scale");
    assert.equal(contourEl.all((e) => e.className.includes("contour-field")).length, 0, "the field picker shows only while on");
    h.store.dispatch({ type: "setColourBy", by: "role" });
    toggle().trigger("click");
    assert.equal(h.store.get().visibility.colourBy, "contour");
    assert.equal(scaleEl.hidden, false, "contour on, scale shown");
    toggle().trigger("click");
    assert.equal(h.store.get().visibility.colourBy, "role", "off returns to by role, the mode it came from");
    assert.equal(contourEl.hidden, false, "the card stays while a mesh is loaded");
    h.store.dispatch({ type: "setColourBy", by: "contour" });
    // With no mesh there is nothing to colour: the card is hidden.
    const unEmpty = mountLegend(new Store());
    assert.equal(contourEl.hidden, true, "no mesh, no Contour card");
    unEmpty();
    unLegend();
    unLegend = mountLegend(h.store);
    // An element field picked while contoured goes the Contour card's own way, and until its rows are joined to the
    // mesh there are no values: the scale is hidden, then shown once they are.
    const mixed = (name: string) => fileURLToPath(new URL(`../../fixtures/${name}`, import.meta.url));
    assert.ok(await h.effects.open(mixed("elem_mixed.h5")));
    assert.ok(await h.effects.openResults(mixed("elem_mixed.results.h5")));
    h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 0, step: 0 } });
    h.store.dispatch({ type: "setColourBy", by: "contour" });
    h.store.dispatch({ type: "setContourField", field: "displacement", component: "|magnitude|" });
    await until(() => contourView(h.store.get()).state === "ready", "the nodal contour");
    assert.equal(scaleEl.hidden, false, "the nodal contour shows its scale");
    const row1 = rowOf();
    h.store.dispatch({ type: "setContourField", field: "stress", component: "stress_xx", source: "element" });
    assert.equal(contourView(h.store.get()).state, "unavailable", "the join is not pending: this case no longer tests the hide");
    assert.equal(rowOf(), row1, "the pick went the Contour card's own way");
    assert.equal(scaleEl.hidden, true, "no values joined yet, no scale");
    await until(() => contourView(h.store.get()).state === "element", "the element rows joined");
    assert.equal(scaleEl.hidden, false, "the scale shows once the rows are joined");
    assert.ok(await h.effects.open(STAGED));
    assert.ok(await h.effects.openResults(STAGED_RESULTS));
    h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 2, step: 1 } });
    h.store.dispatch({ type: "setContourField", field: "displacement", component: "|magnitude|" });

    // 2. Selecting source and target in #header dispatches setContourUnits and updates the scale's title & tooltip
    const srcSel = headerEl.all((e) => e.className === "header-units-source")[0]!;
    srcSel.value = "kN_m_s";
    srcSel.trigger("change");
    const dstSel = headerEl.all((e) => e.className === "header-units-target")[0]!;
    dstSel.value = "N_mm_s";
    dstSel.trigger("change");
    assert.equal(h.store.get().contour.sourceUnits, "kN_m_s");
    assert.equal(h.store.get().contour.targetUnits, "N_mm_s");
    const unitsWrap = headerEl.all((e) => e.className === "header-units")[0]!;
    assert.equal(unitsWrap.title, "Units: N-mm-tonne-s (converted from kN-m-tonne-s).");
    assert.match(scaleEl.all((e) => e.className === "vs-title")[0]!.textContent, /\[mm\]/);

    // Resetting Native select to "" resets sourceUnits to null when undeclared
    const srcSelAfter = headerEl.all((e) => e.className === "header-units-source")[0]!;
    srcSelAfter.value = "";
    srcSelAfter.trigger("change");
    assert.equal(h.store.get().contour.sourceUnits, null);

    // 3. Declared file: .header-units-source ("Native") is hidden; .header-units-target marks "(native)"
    const infoDeclared = { ...h.store.get().results!, units: "kN_m_s" as const };
    h.store.dispatch({ type: "resultsLoaded", info: infoDeclared, sizeBytes: 0, readMs: 0, warnings: [] });
    assert.equal(headerEl.all((e) => e.className === "header-units-source").length, 0);
    const dstDeclared = headerEl.all((e) => e.className === "header-units-target")[0]!;
    assert.ok(dstDeclared.textContent.includes("kN-m-tonne-s (kN, m, s) (native)"));

    // 4. Standalone results-only store (modelSummary(s) === null) mounted at boot (empty store) before loading an undeclared file
    unHeader();
    unHeader = null;
    const bootStore = new Store();
    unHeader = mountHeader(bootStore);
    assert.equal(headerEl.hidden, true, "#header starts hidden on empty store at boot");
    const infoUndeclared = { ...h.store.get().results!, units: null };
    bootStore.dispatch({ type: "fileOpened", artifact: "results", path: infoUndeclared.path });
    bootStore.dispatch({ type: "resultsLoaded", info: infoUndeclared, sizeBytes: 0, readMs: 0, warnings: [] });
    assert.equal(headerEl.hidden, false, "#header un-hides when undeclared results load after boot");
    assert.equal(headerEl.all((e) => e.className === "header-units-source").length, 1);
    assert.equal(headerEl.all((e) => e.className === "header-units-target").length, 1);
  } finally {
    unHeader?.();
    unLegend?.();
    (globalThis as { document?: unknown }).document = prevDoc;
    h.effects.dispose();
  }
});

test("declared vs undeclared units: declared files auto-select native units; undeclared files require source units", async () => {
  const h = await opened();
  // Undeclared file starts at as_stored with sourceUnits === null.
  assert.equal(h.store.get().contour.declaredUnits, null);
  assert.equal(h.store.get().contour.sourceUnits, null);
  assert.equal(h.store.get().contour.targetUnits, "as_stored");

  h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 2, step: 1 } });
  h.store.dispatch({ type: "setColourBy", by: "contour" });
  await until(() => h.store.get().contour.scan?.status === "done", "the initial history scan");

  // Selecting a target unit system on an undeclared file without sourceUnits prompts for source units.
  h.store.dispatch({ type: "setContourUnits", target: "N_mm_s" });
  assert.equal(h.store.get().contour.sourceUnits, null);
  assert.equal(h.store.get().contour.targetUnits, "N_mm_s");
  const vUndeclared = contourView(h.store.get());
  assert.equal(vUndeclared.state, "ready");
  if (vUndeclared.state === "ready") {
    const lines = contourLines(h.store.get(), vUndeclared);
    assert.equal(lines.title, "displacement · magnitude");
    assert.equal(lines.units, "Units: not declared in file — select the source unit system (from …) to convert.");
  }

  // Once the user specifies sourceUnits, conversion is applied immediately.
  h.store.dispatch({ type: "setContourUnits", source: "kN_m_s" });
  assert.equal(h.store.get().contour.sourceUnits, "kN_m_s");
  if (vUndeclared.state === "ready") {
    const lines = contourLines(h.store.get(), vUndeclared);
    assert.equal(lines.title, "displacement · magnitude [mm]");
    assert.equal(lines.units, "Units: N-mm-tonne-s (converted from kN-m-tonne-s).");
  }

  // When a results file carries declared units (`units: "kN_m_s"`), native units are auto-selected and sourceUnits is locked.
  const infoWithUnits = { ...h.store.get().results!, units: "kN_m_s" as const };
  h.store.dispatch({ type: "resultsLoaded", info: infoWithUnits, sizeBytes: 0, readMs: 0, warnings: [] });
  assert.equal(h.store.get().contour.declaredUnits, "kN_m_s");
  assert.equal(h.store.get().contour.sourceUnits, "kN_m_s");
  assert.equal(h.store.get().contour.targetUnits, "kN_m_s");

  await until(() => h.store.get().contour.scan?.status === "done", "the history scan after resultsLoaded");
  const vDeclared = contourView(h.store.get());
  assert.equal(vDeclared.state, "ready");
  if (vDeclared.state === "ready") {
    const lines = contourLines(h.store.get(), vDeclared);
    assert.equal(lines.title, "displacement · magnitude [m]");
    assert.equal(lines.units, "Units: kN-m-tonne-s (declared in file).");
  }

  // Converting a declared file needs only targetUnits; sourceUnits stays locked to declaredUnits.
  h.store.dispatch({ type: "setContourUnits", target: "N_mm_s", source: "kip_in_s" });
  assert.equal(h.store.get().contour.sourceUnits, "kN_m_s");
  assert.equal(h.store.get().contour.targetUnits, "N_mm_s");
  if (vDeclared.state === "ready") {
    const lines = contourLines(h.store.get(), vDeclared);
    assert.equal(lines.title, "displacement · magnitude [mm]");
    assert.equal(lines.units, "Units: N-mm-tonne-s (converted from declared kN-m-tonne-s).");
  }

  // Transitioning back to an undeclared results file resets declaredUnits/sourceUnits to null and targetUnits to as_stored.
  const infoUndeclared = { ...h.store.get().results!, units: null };
  h.store.dispatch({ type: "resultsLoaded", info: infoUndeclared, sizeBytes: 0, readMs: 0, warnings: [] });
  assert.equal(h.store.get().contour.declaredUnits, null);
  assert.equal(h.store.get().contour.sourceUnits, null);
  assert.equal(h.store.get().contour.targetUnits, "as_stored");

  // Re-load declared units, then open a different results path via fileOpened -> resets contour units to model's units (null).
  h.store.dispatch({ type: "resultsLoaded", info: infoWithUnits, sizeBytes: 0, readMs: 0, warnings: [] });
  assert.equal(h.store.get().contour.declaredUnits, "kN_m_s");
  h.store.dispatch({ type: "fileOpened", artifact: "results", path: "/another/file.ladruno" });
  assert.equal(h.store.get().contour.declaredUnits, null);
  assert.equal(h.store.get().contour.sourceUnits, null);
  assert.equal(h.store.get().contour.targetUnits, "as_stored");

  h.effects.dispose();
});

test("#2187: a .ladruno Gauss component <RESULT>/<label> is a component of the field <RESULT>; native names keep their fields", () => {
  const g = (id: string, components: string[], refused: { component: string; reason: string }[] = []) => ({
    id, components, refused, nElements: 1, nGauss: 4, localAxes: false, naturalCoords: null,
  });
  const fields = gaussFields([
    g("stress/31-FourNodeQuad[201:0:0]", ["stress/sigma11", "stress/sigma22", "stress/sigma12"]),
    g("strain/31-FourNodeQuad[201:0:0]", ["strain/eta11", "strain/eta22", "strain/eta12"]),
  ]);
  assert.deepEqual(fields.map((f) => [f.name, f.components.map((c) => [c.key, c.label]), f.refused]), [
    ["stress", [["stress/sigma11", "sigma11"], ["stress/sigma22", "sigma22"], ["stress/sigma12", "sigma12"]], null],
    ["strain", [["strain/eta11", "eta11"], ["strain/eta22", "eta22"], ["strain/eta12", "eta12"]], null],
  ]);
  // Two element classes of one result are one field; a refused bucket of it refuses the field, by its name.
  const two = gaussFields([
    g("stress/31-FourNodeQuad[201:0:0]", ["stress/sigma11"]),
    g("stress/33000-BezierTri6[1000:1:0]", [], [{ component: "stress/sigma11", reason: "the counts disagree" }]),
  ]);
  assert.equal(two.length, 1);
  assert.match(two[0]!.refused!, /group stress\/33000-BezierTri6\[1000:1:0\] refused stress\/sigma11 \(the counts disagree\)/);
  // Native names (no `/`) are split as before.
  assert.deepEqual(gaussFields([g("g0", ["stress_xx", "stress_yy", "von_mises"])]).map((f) => [f.name, f.components.map((c) => c.label)]), [
    ["stress", ["xx", "yy"]],
    ["von_mises", ["von_mises"]],
  ]);
});

// -- #2214: .ladruno ON_NODES labels are the fork schema's, never guessed -------

/**
 * Fork schema `Ladruno_implementation/ladruno_schema_v1.md` at ladruno d370ed8b
 * (fork PR #998): every ON_NODES group with axis labels, copied from the §7.1.1
 * table and the §7.1.2 "Translational groups" and "Rotational groups" tables.
 * `byNdm` holds the COMPONENTS strings for ndm 1, 2 and 3.
 */
const SCHEMA_7_1: readonly { section: string; family: "translational" | "rotational"; group: string; byNdm: readonly [string, string, string] }[] = [
  { section: "§7.1.1", family: "translational", group: "DISPLACEMENT", byNdm: ["Ux", "Ux,Uy", "Ux,Uy,Uz"] },
  { section: "§7.1.1", family: "rotational", group: "ROTATION", byNdm: ["Rx,Ry,Rz", "Rz", "Rx,Ry,Rz"] },
  { section: "§7.1.1", family: "translational", group: "MODES_OF_VIBRATION(U)", byNdm: ["Ux", "Ux,Uy", "Ux,Uy,Uz"] },
  { section: "§7.1.1", family: "rotational", group: "MODES_OF_VIBRATION(R)", byNdm: ["Rx,Ry,Rz", "Rz", "Rx,Ry,Rz"] },
  { section: "§7.1.2", family: "translational", group: "VELOCITY", byNdm: ["Vx", "Vx,Vy", "Vx,Vy,Vz"] },
  { section: "§7.1.2", family: "translational", group: "ACCELERATION", byNdm: ["Ax", "Ax,Ay", "Ax,Ay,Az"] },
  { section: "§7.1.2", family: "translational", group: "REACTION_FORCE", byNdm: ["RFx", "RFx,RFy", "RFx,RFy,RFz"] },
  { section: "§7.1.2", family: "translational", group: "REACTION_FORCE_INCLUDING_INERTIA", byNdm: ["RFx", "RFx,RFy", "RFx,RFy,RFz"] },
  { section: "§7.1.2", family: "translational", group: "RAYLEIGH_FORCE", byNdm: ["RFx", "RFx,RFy", "RFx,RFy,RFz"] },
  { section: "§7.1.2", family: "translational", group: "UNBALANCED_FORCE", byNdm: ["Fx", "Fx,Fy", "Fx,Fy,Fz"] },
  { section: "§7.1.2", family: "translational", group: "UNBALANCED_FORCE_INCLUDING_INERTIA", byNdm: ["Fx", "Fx,Fy", "Fx,Fy,Fz"] },
  { section: "§7.1.2", family: "translational", group: "CONSTRAINT_TIE_FORCE", byNdm: ["TFx", "TFx,TFy", "TFx,TFy,TFz"] },
  { section: "§7.1.2", family: "rotational", group: "ANGULAR_VELOCITY", byNdm: ["RVx,RVy,RVz", "RVz", "RVx,RVy,RVz"] },
  { section: "§7.1.2", family: "rotational", group: "ANGULAR_ACCELERATION", byNdm: ["RAx,RAy,RAz", "RAz", "RAx,RAy,RAz"] },
  { section: "§7.1.2", family: "rotational", group: "REACTION_MOMENT", byNdm: ["RMx,RMy,RMz", "RMz", "RMx,RMy,RMz"] },
  { section: "§7.1.2", family: "rotational", group: "REACTION_MOMENT_INCLUDING_INERTIA", byNdm: ["RMx,RMy,RMz", "RMz", "RMx,RMy,RMz"] },
  { section: "§7.1.2", family: "rotational", group: "RAYLEIGH_MOMENT", byNdm: ["RMx,RMy,RMz", "RMz", "RMx,RMy,RMz"] },
  { section: "§7.1.2", family: "rotational", group: "UNBALANCED_MOMENT", byNdm: ["Mx,My,Mz", "Mz", "Mx,My,Mz"] },
  { section: "§7.1.2", family: "rotational", group: "UNBALANCED_MOMENT_INCLUDING_INERTIA", byNdm: ["Mx,My,Mz", "Mz", "Mx,My,Mz"] },
];

test("#2214: LADRUNO_AXIS_MAP holds exactly the §7.1.1/§7.1.2 labels, each on the axis its last letter names", () => {
  const documented = new Set(SCHEMA_7_1.flatMap((r) => r.byNdm.flatMap((c) => c.split(","))));
  assert.deepEqual(Object.keys(LADRUNO_AXIS_MAP).sort(), [...documented].sort());
  for (const [label, axis] of Object.entries(LADRUNO_AXIS_MAP)) assert.equal(axis, label.at(-1), label);
  // No writer emits X/Y/Z (the #2140 guesses), so they are not axis labels.
  for (const guess of ["X", "Y", "Z"]) assert.ok(!Object.hasOwn(LADRUNO_AXIS_MAP, guess), guess);
});

test("#2214: every §7.1.1/§7.1.2 group at every ndm: translational groups get axes and a magnitude, a lone 2-D rotational z is drawn as itself", () => {
  for (const row of SCHEMA_7_1) {
    row.byNdm.forEach((csv, i) => {
      const labels = csv.split(",");
      const f = nodalFields(labels.map((l) => `${row.group}/${l}`));
      const where = `${row.section} ${row.group} ndm ${i + 1}`;
      assert.equal(f.length, 1, where);
      const axes = labels.map((l) => `${l.at(-1)}=${row.group}/${l}`);
      let want: string[];
      // The §7.1.1 u-p caveat, which §7.1.2 applies to every rotational group.
      if (row.family === "rotational" && labels.length === 1) want = [`${labels[0]}=${row.group}/${labels[0]}`];
      else if (row.family === "translational" && labels.length >= 2) want = [`magnitude=${labels.map((l) => `${row.group}/${l}`).join("+")}`, ...axes];
      else want = axes;
      assert.deepEqual(f[0]!.components.map((c) => `${c.label}=${c.datasets.join("+")}`), want, where);
    });
  }
});

test("#2214: scalars (p, d_*/d_q<g>) and labels outside the schema are drawn as themselves, never as an axis", () => {
  const f = nodalFields([
    "PRESSURE/p",
    "overlayPressure_7/p",
    "DISPLACEMENT_SENSITIVITY_1/d_Ux/d_q1",
    "DISPLACEMENT_SENSITIVITY_1/d_Uy/d_q1",
    "ROTATION_SENSITIVITY_1/d_Rz/d_q1",
    "VELOCITY/X",
    "VELOCITY/Y",
    "DISPLACEMENT/constructor",
  ]);
  assert.deepEqual(f.map((x) => [x.name, x.components.map((c) => `${c.label}=${c.key}`)]), [
    ["PRESSURE", ["p=PRESSURE/p"]],
    ["overlayPressure_7", ["p=overlayPressure_7/p"]],
    ["DISPLACEMENT_SENSITIVITY_1", ["d_Ux/d_q1=DISPLACEMENT_SENSITIVITY_1/d_Ux/d_q1", "d_Uy/d_q1=DISPLACEMENT_SENSITIVITY_1/d_Uy/d_q1"]],
    ["ROTATION_SENSITIVITY_1", ["d_Rz/d_q1=ROTATION_SENSITIVITY_1/d_Rz/d_q1"]],
    // VELOCITY is translational, but X/Y are not its axes: no magnitude of guessed axes.
    ["VELOCITY", ["X=VELOCITY/X", "Y=VELOCITY/Y"]],
    // An Object.prototype member is not a label of the map.
    ["DISPLACEMENT", ["constructor=DISPLACEMENT/constructor"]],
  ]);
});

test("#2214: a fixture copy whose DISPLACEMENT labels are X,Y contours X and Y as themselves, never as axes", async () => {
  await h5wasm.ready;
  const H5 = h5wasm as unknown as ResultsH5;
  const p = join(tempDir("agv-2214-"), "xy.ladruno");
  copyFileSync(fileURLToPath(new URL("../../fixtures/ladruno_truss2d.ladruno", import.meta.url)), p);
  const w = new h5wasm.File(p, "a");
  try {
    const disp = w.get("/MODEL_STAGE[1]/RESULTS/ON_NODES/DISPLACEMENT") as h5wasm.Group;
    disp.delete_attribute("COMPONENTS");
    disp.create_attribute("COMPONENTS", "X,Y");
  } finally {
    w.close();
  }
  const r = openLadruno(H5, p);
  try {
    const n = r.index.stages[0]!.nodes!;
    assert.deepEqual(n.components, ["DISPLACEMENT/X", "DISPLACEMENT/Y"]);
    const f = nodalFields(n.components, n.refused);
    assert.deepEqual(f.map((x) => [x.name, x.components.map((c) => `${c.label}=${c.key}`)]), [["DISPLACEMENT", ["X=DISPLACEMENT/X", "Y=DISPLACEMENT/Y"]]]);
    assert.ok(f[0]!.components.every((c) => !c.magnitude && !["x", "y", "z"].includes(c.label)));
  } finally {
    r.close();
  }
});

/**
 * Every committed `.ladruno` (the viewer's fixtures and the repo's
 * tests/fixtures/ladruno and tests/fixtures/simplex_gp) as the contour fields
 * it offers, per stage: `|` between stages, `-` for a stage with no ON_NODES,
 * `refused: part <k> of <stem>` for a part file, which the reader refuses (any
 * other open error fails the test). The rows of the fixtures on main at
 * c394ebce8 were recorded there, before #2214; the rest were added as their
 * fixtures landed (#2241 parts2d, simplex_gp tet/tri, #3014 crack_bricks).
 */
const CONTOUR_GOLDEN: Readonly<Record<string, string>> = {
  "deform_2d.ladruno": "DISPLACEMENT[magnitude x=Ux y=Uy]",
  "ladruno_frame3d.ladruno": "DISPLACEMENT[magnitude x=Ux y=Uy z=Uz] ROTATION[x=Rx y=Ry z=Rz] | DISPLACEMENT[magnitude x=Ux y=Uy z=Uz] ROTATION[x=Rx y=Ry z=Rz]",
  "ladruno_modes.ladruno": "DISPLACEMENT[magnitude x=Ux y=Uy] | MODES_OF_VIBRATION(U)[magnitude x=Ux y=Uy] MODES_OF_VIBRATION(R)[Rz=Rz] | MODES_OF_VIBRATION(U)[magnitude x=Ux y=Uy] MODES_OF_VIBRATION(R)[Rz=Rz]",
  "ladruno_parts2d.part-0.ladruno": "refused: part 0 of ladruno_parts2d",
  "ladruno_parts2d.part-1.ladruno": "refused: part 1 of ladruno_parts2d",
  "ladruno_parts2d.short.part-1.ladruno": "refused: part 1 of ladruno_parts2d.short",
  "ladruno_portal3d.ladruno": "DISPLACEMENT[magnitude x=Ux y=Uy z=Uz] ROTATION[x=Rx y=Ry z=Rz] | MODES_OF_VIBRATION(U)[magnitude x=Ux y=Uy z=Uz] MODES_OF_VIBRATION(R)[x=Rx y=Ry z=Rz] | MODES_OF_VIBRATION(U)[magnitude x=Ux y=Uy z=Uz] MODES_OF_VIBRATION(R)[x=Rx y=Ry z=Rz]",
  "ladruno_quad2d.ladruno": "DISPLACEMENT[magnitude x=Ux y=Uy]",
  "ladruno_hinges2d.ladruno": "DISPLACEMENT[magnitude x=Ux y=Uy]",
  "ladruno_hinges3d.ladruno": "DISPLACEMENT[magnitude x=Ux y=Uy z=Uz]",
  "ladruno_springs3d.ladruno": "DISPLACEMENT[magnitude x=Ux y=Uy z=Uz]",
  "ladruno_cracks3d.ladruno": "DISPLACEMENT[magnitude x=Ux y=Uy z=Uz]",
  "ladruno_shells3d.ladruno": "DISPLACEMENT[magnitude x=Ux y=Uy z=Uz] ROTATION[x=Rx y=Ry z=Rz]",
  "ladruno_shells3d.noframes.ladruno": "DISPLACEMENT[magnitude x=Ux y=Uy z=Uz] ROTATION[x=Rx y=Ry z=Rz]",
  "ladruno_shellparts.part-0.ladruno": "refused: part 0 of ladruno_shellparts",
  "ladruno_shellparts.part-1.ladruno": "refused: part 1 of ladruno_shellparts",
  "ladruno_truss2d.badstamp.ladruno": "DISPLACEMENT[magnitude x=Ux y=Uy]",
  "ladruno_truss2d.ladruno": "DISPLACEMENT[magnitude x=Ux y=Uy]",
  "ladruno_truss2d.stamped.ladruno": "DISPLACEMENT[magnitude x=Ux y=Uy]",
  "line_oracle_basic_only.ladruno": "DISPLACEMENT[magnitude x=Ux y=Uy z=Uz]",
  "line_oracle_cantilever3d.ladruno": "DISPLACEMENT[magnitude x=Ux y=Uy z=Uz]",
  "line_oracle_column3d.ladruno": "DISPLACEMENT[magnitude x=Ux y=Uy z=Uz]",
  "line_oracle_fbc_legendre.ladruno": "DISPLACEMENT[magnitude x=Ux y=Uy]",
  "line_oracle_fbc_lobatto.ladruno": "DISPLACEMENT[magnitude x=Ux y=Uy]",
  "line_oracle_ss_udl.ladruno": "DISPLACEMENT[magnitude x=Ux y=Uy]",
  "beam3d.ladruno": "DISPLACEMENT[magnitude x=Ux y=Uy z=Uz]",
  "bezier_tet10.ladruno": "DISPLACEMENT[magnitude x=Ux y=Uy z=Uz]",
  "bezier_tri6.ladruno": "DISPLACEMENT[magnitude x=Ux y=Uy]",
  "crack_bricks.ladruno": "DISPLACEMENT[magnitude x=Ux y=Uy z=Uz]",
  "energy.ladruno": "DISPLACEMENT[magnitude x=Ux y=Uy]",
  "fiberbeam.ladruno": "DISPLACEMENT[magnitude x=Ux y=Uy]",
  "node_envelope.ladruno": "-",
  "quad2d.ladruno": "DISPLACEMENT[magnitude x=Ux y=Uy]",
  "truss2d.ladruno": "DISPLACEMENT[magnitude x=Ux y=Uy]",
  "truss2d.part-0.ladruno": "refused: part 0 of truss2d",
  "truss2d.part-1.ladruno": "refused: part 1 of truss2d",
  "tet.ladruno": "-",
  "tri.ladruno": "-",
  // VU10 (#2694): the synthetic variant pair.
  "plate_uncracked.ladruno": "DISPLACEMENT[magnitude x=Ux y=Uy]",
  "plate_cracked.ladruno": "DISPLACEMENT[magnitude x=Ux y=Uy]",
  "plate_remeshed.ladruno": "DISPLACEMENT[magnitude x=Ux y=Uy]",
  // M2-S0 (#2979): the fork's MPM fixtures. A particle-only stage has no FE contour.
  "particles_v1m2.ladruno": "-",
  "particles_mixed_v1m2.ladruno": "DISPLACEMENT[magnitude x=Ux y=Uy] | -",
  // M2-S6 (#2990): the fork's torn file (a fourth output whose OFFSETS entry holds the fill).
  "particles_torn_v1m2.ladruno": "-",
  // M2-S7 (#2991): the torn-stage fixtures (two particle-only stages each).
  "particles_torn_last_stage_v1m2.ladruno": "- | -",
  "particles_torn_early_stage_v1m2.ladruno": "- | -",
  "particles_two_stages_v1m2.ladruno": "- | -",
  // #3013: the B-spline grid fixtures (particles_v1m2.ladruno with only GRID/BASIS rewritten).
  "particles_bspline2_v1m2.ladruno": "-",
  "particles_bspline3_v1m2.ladruno": "-",
  // #3121: the pore-pressure fixture (particle fields only; no nodal stage to contour).
  "particles_pore_pressure_v1m2.ladruno": "-",
  // M2-S8 (#3003): a recorder run of the release build, killed (flags 0x05); MODEL_STAGE[2]'s empty modes group is no mode stage.
  "killed_swmr.ladruno": "DISPLACEMENT[magnitude x=Ux y=Uy] | MODES_OF_VIBRATION(U)[magnitude x=Ux y=Uy] | MODES_OF_VIBRATION(U)[magnitude x=Ux y=Uy] | DISPLACEMENT[magnitude x=Ux y=Uy]",
  // ADR 0142 Slice 2 (#3370): AEM-only minor-3 fork fixtures (no nodal stage to contour).
  "aem_2d_v1m3.ladruno": "-",
  "aem_3d_v1m3.ladruno": "-",
  // ADR 0142 Slice 5 (#3373): Domain-native minor-4 fork fixtures (and Mode-F minor-3 parity twin).
  "aem_2d_v1m3_parity.ladruno": "-",
  "aem_2d_v1m4.ladruno": "DISPLACEMENT[magnitude x=Ux y=Uy]",
  "aem_2d_v1m4_synth.ladruno": "DISPLACEMENT[magnitude x=Ux y=Uy]",
  "aem_2d_v1m4_transient.ladruno": "DISPLACEMENT[magnitude x=Ux y=Uy]",
  "aem_3d_v1m4.ladruno": "DISPLACEMENT[magnitude x=Ux y=Uy z=Uz]",
  "mixed_fe_aem_v1m4.ladruno": "DISPLACEMENT[magnitude x=Ux y=Uy]",
};

/** The repository root, and the directories the golden below scans for `.ladruno` files. */
const REPO_ROOT = new URL("../../../", import.meta.url);
const CONTOUR_GOLDEN_DIRS: readonly URL[] = [
  new URL("apeGmshViewer/fixtures/", REPO_ROOT),
  new URL("tests/fixtures/ladruno/", REPO_ROOT),
  new URL("tests/fixtures/simplex_gp/", REPO_ROOT),
  new URL("apeGmshViewer/test/fixtures/vu10/", REPO_ROOT),
  new URL("apeGmshViewer/test/fixtures/vu10/cracked/", REPO_ROOT),
  new URL("apeGmshViewer/test/fixtures/compare_render/remeshed/", REPO_ROOT),
  new URL("tests/fixtures/mpm/", REPO_ROOT),
  new URL("tests/fixtures/ladruno_killed/", REPO_ROOT),
  new URL("tests/fixtures/aem/fork_906e74fd7/", REPO_ROOT),
  new URL("tests/fixtures/aem/fork_9b0265edc_v1m4/", REPO_ROOT),
];

/** `git ls-files '*.ladruno'` at the repo root (sorted, `/`-separated), or the reason git could not answer. */
function trackedLadruno(): { files: string[] } | { skip: string } {
  let out: string;
  try {
    out = execFileSync("git", ["ls-files", "-z", "--", "*.ladruno"], { cwd: fileURLToPath(REPO_ROOT), encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] });
  } catch (e) {
    return { skip: `git ls-files is unavailable here (${e instanceof Error ? e.message.split("\n")[0] : String(e)}); CI runs this check` };
  }
  return { files: out.split("\0").filter((x) => x.length > 0).sort() };
}

const TRACKED_LADRUNO = trackedLadruno();

test(
  "#2287: the contour golden scans every .ladruno git tracks (a fixture in a new directory needs a golden row)",
  "skip" in TRACKED_LADRUNO ? { skip: TRACKED_LADRUNO.skip } : {},
  () => {
    assert.ok("files" in TRACKED_LADRUNO);
    const root = fileURLToPath(REPO_ROOT);
    const scanned = CONTOUR_GOLDEN_DIRS.flatMap((dir) =>
      readdirSync(dir)
        .filter((x) => x.endsWith(".ladruno"))
        .map((name) => relative(root, fileURLToPath(new URL(name, dir))).split(sep).join("/")),
    ).sort();
    assert.deepEqual(scanned, TRACKED_LADRUNO.files, "add the new directory to CONTOUR_GOLDEN_DIRS and its files' rows to CONTOUR_GOLDEN");
  },
);

test("#2214: every committed .ladruno contours as before (magnitude and axis grouping unchanged)", async () => {
  await h5wasm.ready;
  const H5 = h5wasm as unknown as ResultsH5;
  const got: Record<string, string> = {};
  for (const dir of CONTOUR_GOLDEN_DIRS) {
    for (const name of readdirSync(dir).filter((x) => x.endsWith(".ladruno"))) {
      let r: ReturnType<typeof openLadruno>;
      try {
        r = openLadruno(H5, fileURLToPath(new URL(name, dir)));
      } catch (e) {
        // Only the reader's part-file refusal is an expected outcome; any other error fails the test.
        const part = e instanceof LadrunoError && e.kind === "unsupported" ? /is part (\d+) of the partitioned set (.+)\.part-<N>\.ladruno; this reader reads one file, not a part set$/.exec(e.message) : null;
        if (!part) throw e;
        got[name] = `refused: part ${part[1]} of ${part[2]!.split(/[\\/]/).pop()}`;
        continue;
      }
      try {
        got[name] = r.index.stages
          .map((s) =>
            s.nodes
              ? nodalFields(s.nodes.components, s.nodes.refused)
                  .map((f) => `${f.name}[${f.components.map((c) => (c.magnitude ? "magnitude" : `${c.label}=${c.key.slice(f.name.length + 1)}`)).join(" ")}]`)
                  .join(" ")
              : "-",
          )
          .join(" | ");
      } finally {
        r.close();
      }
    }
  }
  assert.deepEqual(got, CONTOUR_GOLDEN);
});

// -- VF-a (#2939): the surfaces sample the colormap per fragment ------------------------

/** The viewport's mesh-building methods on a minimal receiver: the class needs WebGL to construct, `rebuild` and `recolour` do not. */
interface ViewportBuild {
  rebuild(s: State, info: MeshInfo): void;
  recolour(s: State): void;
  faces: THREE.Mesh | null;
  frameFaces: THREE.Mesh | null;
  drawn: { triMap: Int32Array } | null;
}
function viewportOn(h: Awaited<ReturnType<typeof opened>>): ViewportBuild {
  const v = Object.create(Viewport.prototype) as Record<string, unknown>;
  Object.assign(v, {
    store: h.store,
    blobs: h.blobs,
    content: new THREE.Group(),
    // ADR 0145 S8c: the faces and their slab are the surfaces layer's, synced after the viewport's own passes below.
    surfaces: new SurfacesLayer(),
    shadesApplied: null,
    lineMaterials: [],
    host: { clientWidth: 800, clientHeight: 600 },
    activeTheme: "dark",
    // The viewport's held sources (SceneInputs.held): the step, no displacement, no combination.
    sources: { ...noHeldSources(), step: () => h.effects.currentStep() },
    full: null,
    drawn: null,
    requestRender: () => {},
  });
  // As Viewport.onScene: the viewport's own passes, then the registry's (here the surfaces layer alone).
  const own = Viewport.prototype as unknown as { rebuild(s: State, info: MeshInfo): void; recolour(): void };
  const layer = v as unknown as { surfaces: SurfacesLayer; x: SceneInputs };
  const syncSurfaces = (s: State) => layer.surfaces.sync(s, h.blobs, layer.x);
  Object.defineProperty(v, "faces", { get: () => layer.surfaces.faces });
  Object.assign(v, {
    rebuild(s: State, info: MeshInfo) {
      own.rebuild.call(v, s, info);
      syncSurfaces(s);
    },
    recolour(s: State) {
      own.recolour.call(v);
      syncSurfaces(s);
    },
  });
  // Viewport.onState derives SceneInputs first, on every store event (renderer/sceneInputs.ts).
  const derive = (v as unknown as { derive(s: State): void }).derive.bind(v);
  derive(h.store.get());
  h.store.subscribe((s) => derive(s));
  return v as unknown as ViewportBuild;
}

/** Where a texture coordinate sits on the ramp (the inverse of colormapTexture's `rampU` at a texel centre). */
const tOfU = (u: number): number => (u * TEXTURE_WIDTH - 0.5) / (RAMP_TEXELS - 1);

/** `got` is the ramp's colour (linear) at `t`, to one texel: the oracle is state/contour.ts `sampleCmap`, never the texture. */
function onRampAt(got: readonly number[], cmap: ContourCmap, t: number, what: string): void {
  const i = Math.round(Math.min(1, Math.max(0, t)) * (RAMP_TEXELS - 1));
  const near = [-1, 0, 1].map((k) => sampleCmap(cmap, Math.min(1, Math.max(0, (i + k) / (RAMP_TEXELS - 1)))).map(toLinear));
  const err = Math.min(...near.map((w) => Math.max(...w.map((x, c) => Math.abs(x - got[c]!)))));
  assert.ok(err < 1e-6, `${what}: ${got} is not ${cmap} at ${t} (${err})`);
}

/** Barycentric points inside a triangle: its centroid, an edge midpoint and an off-centre point. */
const BARY = [
  [1 / 3, 1 / 3, 1 / 3],
  [0.5, 0.5, 0],
  [0.2, 0.3, 0.5],
] as const;

/** Every fragment of a contoured mesh shows the ramp at its interpolated ramp position (three points per triangle). */
function fragmentsOnRamp(mesh: THREE.Mesh, cmap: ContourCmap, what: string): void {
  const m = mesh.material as THREE.MeshStandardMaterial;
  assert.equal(m.vertexColors, false, `${what}: no per-vertex RGB`);
  assert.equal(m.map, colormapTexture(cmap), `${what}: the contour's colormap texture`);
  const uv = mesh.geometry.getAttribute("uv");
  assert.ok(uv, `${what}: ramp coordinates`);
  assert.equal(uv.count, mesh.geometry.getAttribute("position").count, `${what}: one coordinate per vertex`);
  const map = m.map as THREE.DataTexture;
  for (let t = 0; t < uv.count / 3; t++) {
    const u = [0, 1, 2].map((k) => uv.getX(3 * t + k));
    for (const w of BARY) {
      const at = w[0] * u[0]! + w[1] * u[1]! + w[2] * u[2]!;
      onRampAt(shownAt(map, at), cmap, w[0] * tOfU(u[0]!) + w[1] * tOfU(u[1]!) + w[2] * tOfU(u[2]!), `${what} triangle ${t}`);
    }
  }
}

test("VF-a: the viewport's contour faces sample the colormap per fragment at the closed-form value, and a colormap change swaps the texture in place", async () => {
  const h = await opened();
  try {
    h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 2, step: 1 } });
    h.store.dispatch({ type: "setColourBy", by: "contour" });
    h.store.dispatch({ type: "setContourField", field: "displacement", component: "displacement_x" });
    h.store.dispatch({ type: "setContourRange", range: "step" });
    await until(() => {
      const v = contourView(h.store.get());
      const st = h.effects.currentStep();
      return v.state === "ready" && v.stepMeasured && st?.stage === 2 && st.step === 1;
    }, "the step shown, measured");
    let s = h.store.get();
    const vp = viewportOn(h);
    vp.rebuild(s, s.mesh!);
    const faces = vp.faces!;
    assert.ok(faces, "the model has faces");
    fragmentsOnRamp(faces, "jet", "faces");
    // The vertex positions on the ramp are the closed-form value through the contour's range (oracle.test.ts's oracle).
    const view = contourView(s);
    assert.ok(view.state === "ready");
    const uv = faces.geometry.getAttribute("uv");
    const step = h.effects.currentStep()!;
    const triNodes = h.blobs.get(s.mesh!.vertexNodes.tri) as Float64Array;
    const values = vertexValues(triNodes, columnOf(h.blobs.get(view.nodeIds) as Float64Array), view.component.datasets.map((d) => step.nodal[d]!), false);
    const triMap = vp.drawn!.triMap; // the stage's active cells
    assert.equal(uv.count, 3 * triMap.length, "one coordinate per drawn vertex");
    for (let d = 0; d < triMap.length; d++) {
      for (let k = 0; k < 3; k++) {
        const x = values[3 * triMap[d]! + k]!;
        const t = rampT(x, view.clim.min!, view.clim.max!);
        assert.ok(Math.abs(tOfU(uv.getX(3 * d + k)) - t) <= 0.5 / (RAMP_TEXELS - 1) + 1e-6, `drawn triangle ${d} vertex ${k}: the ramp position of ${x}`);
      }
    }
    // A colormap change recolours in place: the same mesh, its texture swapped.
    h.store.dispatch({ type: "setContourCmap", cmap: "viridis" });
    s = h.store.get();
    vp.recolour(s);
    assert.equal(vp.faces, faces, "no rebuild");
    fragmentsOnRamp(faces, "viridis", "faces after the colormap change");
  } finally {
    h.effects.dispose();
  }
});

test("VF-a: no data on the faces is the no-data texel on every fragment, never a blend with the ramp", async () => {
  const h = await opened();
  try {
    h.store.dispatch({ type: "setColourBy", by: "contour" });
    const s = h.store.get();
    assert.equal(contourView(s).state, "unavailable", "off the results phases the contour cannot colour");
    const vp = viewportOn(h);
    vp.rebuild(s, s.mesh!);
    const m = vp.faces!.material as THREE.MeshStandardMaterial;
    const uv = vp.faces!.geometry.getAttribute("uv");
    const grey = NO_DATA_RGB.map(toLinear);
    for (let i = 0; i < uv.count; i++) {
      assert.equal(uv.getX(i), Math.fround(NO_DATA_U), `vertex ${i}: the no-data texel`);
      assert.deepEqual(shownAt(m.map as THREE.DataTexture, uv.getX(i)).map((x) => Math.round(x * 1e6)), grey.map((x) => Math.round(x * 1e6)));
    }
  } finally {
    h.effects.dispose();
  }
});

test("VF-a: the frame-extrusion fill samples the colormap per fragment from its segment's line coordinates", async () => {
  const h = await opened(FRAME3D_MODEL, FRAME3D_LADRUNO);
  try {
    h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 0, step: 2 } });
    h.store.dispatch({ type: "setColourBy", by: "contour" });
    h.store.dispatch({ type: "toggleExtrudeFrames", on: true });
    await until(() => {
      const v = contourView(h.store.get());
      const st = h.effects.currentStep();
      return v.state === "ready" && v.stepMeasured && st?.stage === 0 && st.step === 2;
    }, "the step shown, measured");
    const s = h.store.get();
    assert.ok(s.mesh!.frameExtrusion?.hasExtrudableFrames, "the fixture extrudes its frames");
    const vp = viewportOn(h);
    vp.rebuild(s, s.mesh!);
    assert.ok(vp.frameFaces, "the extruded frames are drawn");
    fragmentsOnRamp(vp.frameFaces, "jet", "frame fill");
    // Every fill coordinate is one of its beams' end coordinates (the contour's line values), never a colour.
    const view = contourView(s);
    assert.ok(view.state === "ready");
    const drawn = Int32Array.from({ length: s.mesh!.linePositions.shape[0]! }, (_, i) => i);
    const cc = contourColours(s, view, s.mesh!, h.blobs, h.effects.currentStep(), drawn, new Int32Array(0))!;
    const ends = new Set(Array.from(cc.lineU));
    const uv = vp.frameFaces.geometry.getAttribute("uv");
    let spans = 0;
    for (let i = 0; i < uv.count; i++) assert.ok(ends.has(uv.getX(i)), `fill vertex ${i}: a beam-end coordinate`);
    for (let t = 0; t < uv.count / 3; t++) if (new Set([0, 1, 2].map((k) => uv.getX(3 * t + k))).size > 1) spans++;
    assert.ok(spans > 0, "some fill triangles span two beam ends: the per-fragment lookup is exercised");
    assert.ok(vp.faces, "and the slabs");
    fragmentsOnRamp(vp.faces, "jet", "slabs");
  } finally {
    h.effects.dispose();
  }
});
