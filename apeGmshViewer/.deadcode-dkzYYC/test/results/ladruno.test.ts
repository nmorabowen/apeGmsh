// reader/ladruno.ts against fork-written .ladruno fixtures (ADR 0122 slice 4a, #2126).
// fixtures/make_ladruno_fixtures.py says how each was made. The expected values are
// closed forms of the models, recomputed here, not values copied from the files:
//
// ladruno_truss2d*.ladruno: two trusses (EA = 1000, L = 1) in a line, a load of 10
//   at node 3, LoadControl 0.25 for 4 steps, so time[k] = 0.25 (k + 1) and
//   Ux(node j, t) = 10 (j - 1) t / 1000, Uy = 0. The `.stamped` copy carries the
//   §7b.1 stamp below; the `.badstamp` copy carries one in the wrong encodings.
// ladruno_modes.ladruno: two trusses (k = EA / L = 1000) along x, node 1 fixed,
//   unit masses in x at nodes 2 and 3: lambda = k (3 -/+ sqrt 5) / 2, with
//   Ux3 / Ux2 = 2 - lambda / k and unit mass-normalised shapes (m = 1).
//
// Each refusal (GENERATOR, FORMAT_VERSION, a part file, an unknown KIND, an
// inconsistent modal record) is a typed LadrunoError, and each degenerate nodal
// result (COMPONENTS empty or the wrong count, step axes that disagree) is refused
// by name in NodalInfo.refused while the rest of the file reads.

import assert from "node:assert/strict";
import { copyFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import * as h5wasm from "h5wasm/node";
import { ResultsHost } from "../../src/main/results.ts";
import { indexOfSorted } from "../../src/mesh/numeric.ts";
import { firstListing, LadrunoError, openLadruno, type LadrunoFile } from "../../src/reader/ladruno.ts";
import { uniqueNodeIds } from "../../src/reader/ladrunoChecks.ts";
import { resolveLocalAxes, sortedUniqueIds, stationLocalAxes } from "../../src/reader/ladrunoLocalAxes.ts";
import { readColumnsBySlab } from "../../src/reader/ladrunoNodal.ts";
import type { ResultsH5 } from "../../src/reader/results.ts";
import { pairResults } from "../../src/state/results.ts";
import { tempDir } from "../tmpdir.ts";

await h5wasm.ready;
const H5 = h5wasm as unknown as ResultsH5;
const fixture = (name: string) => fileURLToPath(new URL(`../../fixtures/${name}`, import.meta.url));
const TRUSS = fixture("ladruno_truss2d.ladruno");
const STAMPED = fixture("ladruno_truss2d.stamped.ladruno");
const BADSTAMP = fixture("ladruno_truss2d.badstamp.ladruno");
const MODES = fixture("ladruno_modes.ladruno");
const NATIVE = fixture("results_small.h5");
const DISP = "/MODEL_STAGE[1]/RESULTS/ON_NODES/DISPLACEMENT";

const close = (a: number, b: number, tol = 1e-9) => Math.abs(a - b) <= tol * Math.max(1, Math.abs(b));
const ux = (node: number, t: number) => (10 * (node - 1) * t) / 1000;

/** A scratch copy of a fixture under `name`, edited through h5wasm in read-write mode. */
function edited(from: string, edit: (f: h5wasm.File) => void, name = "edited.ladruno"): string {
  const p = join(tempDir("agv-ladruno-"), name);
  copyFileSync(from, p);
  const f = new h5wasm.File(p, "a");
  try {
    edit(f);
  } finally {
    f.close();
  }
  return p;
}

function setAttr(node: { attrs: Record<string, unknown>; delete_attribute(n: string): number; create_attribute(n: string, v: string | number): void }, key: string, value: string | number | null): void {
  if (Object.keys(node.attrs).includes(key)) node.delete_attribute(key);
  if (value !== null) node.create_attribute(key, value);
}

function refuses(path: string, kind: string, pattern: RegExp): void {
  assert.throws(
    () => openLadruno(H5, path),
    (e: unknown) => e instanceof LadrunoError && e.kind === kind && pattern.test(e.message),
  );
}

function withFile<T>(path: string, body: (r: LadrunoFile) => T): T {
  const r = openLadruno(H5, path);
  try {
    return body(r);
  } finally {
    r.close();
  }
}

// -- the gate ------------------------------------------------------------------

test("the gate refuses another GENERATOR, before any other read", () => {
  refuses(edited(TRUSS, (f) => setAttr(f.get("INFO") as h5wasm.Group, "GENERATOR", "MPCO")), "generator", /GENERATOR is "MPCO"/);
  // A broken stage behind a wrong GENERATOR: the gate speaks first.
  const both = edited(TRUSS, (f) => {
    setAttr(f.get("INFO") as h5wasm.Group, "GENERATOR", "STKO");
    setAttr(f.get("MODEL_STAGE[1]") as h5wasm.Group, "KIND", "dynamic");
  });
  refuses(both, "generator", /GENERATOR is "STKO"/);
  // A native results.h5 has no INFO group at all.
  refuses(NATIVE, "generator", /no INFO group/);
  refuses(edited(TRUSS, (f) => setAttr(f.get("INFO") as h5wasm.Group, "GENERATOR", null)), "generator", /no INFO@GENERATOR/);
});

test("the gate refuses a FORMAT_VERSION outside the supported set", () => {
  refuses(edited(TRUSS, (f) => setAttr(f.get("INFO") as h5wasm.Group, "FORMAT_VERSION", 2)), "format_version", /FORMAT_VERSION is "2"; this app reads 1/);
  refuses(edited(TRUSS, (f) => setAttr(f.get("INFO") as h5wasm.Group, "FORMAT_VERSION", 0)), "format_version", /FORMAT_VERSION is "0"/);
  refuses(edited(TRUSS, (f) => setAttr(f.get("INFO") as h5wasm.Group, "FORMAT_VERSION", "1")), "format_version", /FORMAT_VERSION is "1"/);
  refuses(edited(TRUSS, (f) => setAttr(f.get("INFO") as h5wasm.Group, "FORMAT_VERSION", null)), "format_version", /FORMAT_VERSION is absent/);
  // and a format_version refusal also precedes the stage checks
  const both = edited(TRUSS, (f) => {
    setAttr(f.get("INFO") as h5wasm.Group, "FORMAT_VERSION", 2);
    setAttr(f.get("MODEL_STAGE[1]") as h5wasm.Group, "KIND", "dynamic");
  });
  refuses(both, "format_version", /FORMAT_VERSION is "2"/);
});

test("a part file is refused by its name, and a file whose INFO says it is a part is refused too", () => {
  refuses(edited(TRUSS, () => {}, "run.part-0.ladruno"), "unsupported", /part 0 of the partitioned set run\.part-<N>\.ladruno/);
  refuses(edited(TRUSS, () => {}, "run.part-12.ladruno"), "unsupported", /part 12/);
  refuses(edited(TRUSS, (f) => setAttr(f.get("INFO") as h5wasm.Group, "PARTITIONED", 1)), "unsupported", /one part of a partitioned run/);
  refuses(edited(TRUSS, (f) => setAttr(f.get("INFO") as h5wasm.Group, "NUM_PARTITIONS", 2)), "unsupported", /NUM_PARTITIONS = 2/);
});

test("an unreadable file is an open error", () => {
  const p = join(tempDir("agv-ladruno-"), "junk.ladruno");
  copyFileSync(fileURLToPath(new URL("../../fixtures/README.md", import.meta.url)), p);
  refuses(p, "open", /could not open/);
});

// -- nodes ---------------------------------------------------------------------

test("the truss indexes one static stage, its time and its nodal components as the file spells them", () => {
  withFile(TRUSS, (r) => {
    const { index } = r;
    assert.equal(index.generator, "Ladruno");
    assert.equal(index.formatVersion, 1);
    assert.equal(index.formatMinorVersion, 0);
    assert.equal(index.spatialDim, 2);
    assert.deepEqual(index.warnings, []);
    assert.deepEqual(index.modes, []);
    assert.equal(index.stages.length, 1);
    const s = index.stages[0]!;
    assert.equal(s.id, "stage_0");
    assert.equal(s.name, "MODEL_STAGE[1]");
    assert.equal(s.kind, "static");
    assert.equal(index.fileKinds["stage_0"], "static");
    assert.equal(s.nSteps, 4);
    for (let k = 0; k < 4; k++) assert.ok(close(s.time[k]!, 0.25 * (k + 1)), `time[${k}]`);
    assert.deepEqual(Array.from(s.nodes!.ids), [1, 2, 3]);
    assert.deepEqual(s.nodes!.components, ["DISPLACEMENT/Ux", "DISPLACEMENT/Uy"]);
    assert.deepEqual(s.nodes!.refused, []);
    // the element result is listed, not skipped silently
    assert.deepEqual(s.unread, ["ON_ELEMENTS/basicForce"]);
    assert.deepEqual(s.gauss, []);
  });
});

test("one step by hyperslab, a row range, and one node's history match the closed form", () => {
  withFile(TRUSS, (r) => {
    for (let k = 0; k < 4; k++) {
      const t = 0.25 * (k + 1);
      const [x, y] = r.readNodalStep("stage_0", ["DISPLACEMENT/Ux", "DISPLACEMENT/Uy"], k);
      assert.equal(x!.length, 3);
      [1, 2, 3].forEach((node, j) => {
        assert.ok(close(x![j]!, ux(node, t)), `Ux node ${node} step ${k}: ${x![j]}`);
        assert.equal(y![j], 0);
      });
    }
    const [rows] = r.readNodalRows("stage_0", ["DISPLACEMENT/Ux"], 1, 3);
    assert.equal(rows!.length, 2 * 3);
    for (let k = 1; k < 3; k++) for (let j = 0; j < 3; j++) assert.ok(close(rows![(k - 1) * 3 + j]!, ux(j + 1, 0.25 * (k + 1))));
    const h = r.readNodeHistory("stage_0", "DISPLACEMENT/Ux", 3);
    assert.deepEqual(Array.from(h).map((v) => +v.toFixed(12)), [0.005, 0.01, 0.015, 0.02]);
  });
});

test("reads outside the index are argument errors", () => {
  withFile(TRUSS, (r) => {
    const arg = (fn: () => unknown, pattern: RegExp) =>
      assert.throws(fn, (e: unknown) => e instanceof LadrunoError && e.kind === "argument" && pattern.test(e.message));
    arg(() => r.readNodalStep("stage_0", ["DISPLACEMENT/Ux"], 4), /step 4 is outside/);
    arg(() => r.readNodalStep("stage_0", ["displacement_x"], 0), /no component "displacement_x"; it has DISPLACEMENT\/Ux, DISPLACEMENT\/Uy/);
    arg(() => r.readNodeHistory("stage_0", "DISPLACEMENT/Ux", 99), /records no node 99/);
    arg(() => r.readNodalRows("stage_0", ["DISPLACEMENT/Ux"], 2, 2), /not a range/);
    arg(() => r.stage("stage_9"), /no stage "stage_9"/);
  });
});

// -- seams: degenerate names and partial writes -------------------------------

test("a COMPONENTS count that disagrees with DATA, or an empty label, refuses that result by name", () => {
  const short = edited(TRUSS, (f) => setAttr(f.get(DISP) as h5wasm.Group, "COMPONENTS", "Ux"));
  withFile(short, (r) => {
    const n = r.index.stages[0]!.nodes!;
    assert.deepEqual(n.components, []);
    assert.equal(n.refused.length, 1);
    assert.equal(n.refused[0]!.component, "DISPLACEMENT");
    assert.match(n.refused[0]!.reason, /2 component columns and COMPONENTS names 1 \(Ux\)/);
    assert.throws(() => r.readNodalStep("stage_0", ["DISPLACEMENT/Ux"], 0), (e: unknown) => e instanceof LadrunoError && e.kind === "argument");
  });
  for (const labels of ["", "Ux,"]) {
    withFile(edited(TRUSS, (f) => setAttr(f.get(DISP) as h5wasm.Group, "COMPONENTS", labels)), (r) => {
      const n = r.index.stages[0]!.nodes!;
      assert.deepEqual(n.components, []);
      assert.match(n.refused[0]!.reason, /has an empty label/);
    });
  }
  withFile(edited(TRUSS, (f) => setAttr(f.get(DISP) as h5wasm.Group, "COMPONENTS", null)), (r) => {
    assert.match(r.index.stages[0]!.nodes!.refused[0]!.reason, /has no COMPONENTS attribute/);
  });
});

test("DATA's step axis against TIME and STEP (a recorder killed mid-run) refuses that result and says why", () => {
  for (const axis of ["TIME", "STEP"]) {
    const p = edited(TRUSS, (f) => (f.get(`${DISP}/${axis}`) as h5wasm.Dataset).resize([3]));
    withFile(p, (r) => {
      const n = r.index.stages[0]!.nodes!;
      assert.deepEqual(n.components, []);
      assert.equal(n.refused[0]!.component, "DISPLACEMENT");
      assert.match(n.refused[0]!.reason, new RegExp(`holds 4 steps, TIME ${axis === "TIME" ? 3 : 4} and STEP ${axis === "STEP" ? 3 : 4}: the step axes disagree`));
    });
  }
});

test("a second nodal result on another time axis is refused alone; the first still reads", () => {
  const p = edited(TRUSS, (f) => {
    const g = f.create_group("MODEL_STAGE[1]/RESULTS/ON_NODES/VELOCITY");
    g.create_attribute("COMPONENTS", "Vx,Vy");
    g.create_dataset({ name: "ID", data: new Int32Array([1, 2, 3]), shape: [3, 1] });
    g.create_dataset({ name: "DATA", data: new Float64Array(3 * 3 * 2), shape: [3, 3, 2] });
    g.create_dataset({ name: "TIME", data: new Float64Array([0.25, 0.5, 0.75]) });
    g.create_dataset({ name: "STEP", data: new Int32Array([0, 1, 2]) });
  });
  withFile(p, (r) => {
    const n = r.index.stages[0]!.nodes!;
    assert.deepEqual(n.components, ["DISPLACEMENT/Ux", "DISPLACEMENT/Uy"]);
    assert.equal(n.refused.length, 1);
    assert.equal(n.refused[0]!.component, "VELOCITY");
    assert.match(n.refused[0]!.reason, /TIME is not the stage's time/);
  });
});

/** The truss plus a second ON_NODES result VELOCITY on the stage's time axis, built by `fill`. */
function withVelocity(fill: (g: h5wasm.Group) => void): string {
  return edited(TRUSS, (f) => {
    const g = f.create_group("MODEL_STAGE[1]/RESULTS/ON_NODES/VELOCITY");
    g.create_attribute("COMPONENTS", "Vx,Vy");
    g.create_dataset({ name: "TIME", data: new Float64Array([0.25, 0.5, 0.75, 1.0]) });
    g.create_dataset({ name: "STEP", data: new Int32Array([0, 1, 2, 3]) });
    fill(g);
  });
}

/** The one refusal of VELOCITY, with DISPLACEMENT still read. */
function velocityRefused(p: string): string {
  return withFile(p, (r) => {
    const n = r.index.stages[0]!.nodes!;
    assert.deepEqual(n.components, ["DISPLACEMENT/Ux", "DISPLACEMENT/Uy"]);
    assert.equal(n.refused.length, 1, JSON.stringify(n.refused));
    assert.equal(n.refused[0]!.component, "VELOCITY");
    return n.refused[0]!.reason;
  });
}

test("a second result is refused alone when it records another node set, or node rows that disagree with its ID", () => {
  // same count, other ids
  const otherSet = withVelocity((g) => {
    g.create_dataset({ name: "ID", data: new Int32Array([1, 2, 4]), shape: [3, 1] });
    g.create_dataset({ name: "DATA", data: new Float64Array(4 * 3 * 2), shape: [4, 3, 2] });
  });
  assert.match(velocityRefused(otherSet), /VELOCITY\/ID is not the node set of .*DISPLACEMENT\/ID \(3 and 3 nodes\)/);
  // 2 ids, 3 node rows
  const rows = withVelocity((g) => {
    g.create_dataset({ name: "ID", data: new Int32Array([1, 2]), shape: [2, 1] });
    g.create_dataset({ name: "DATA", data: new Float64Array(4 * 3 * 2), shape: [4, 3, 2] });
  });
  assert.match(velocityRefused(rows), /VELOCITY\/DATA has 3 node rows and .*VELOCITY\/ID 2 node ids \(a partial write\)/);
  // the same file with matching rows reads both results: the refusals above are the seams, not the fixture
  const fine = withVelocity((g) => {
    g.create_dataset({ name: "ID", data: new Int32Array([1, 2, 3]), shape: [3, 1] });
    g.create_dataset({ name: "DATA", data: new Float64Array(4 * 3 * 2), shape: [4, 3, 2] });
  });
  withFile(fine, (r) => assert.deepEqual(r.index.stages[0]!.nodes!.components, ["DISPLACEMENT/Ux", "DISPLACEMENT/Uy", "VELOCITY/Vx", "VELOCITY/Vy"]));
});

test("a per-step DATA group (the superseded schema §7.0 layout) refuses that result by name", () => {
  const p = withVelocity((g) => {
    g.create_dataset({ name: "ID", data: new Int32Array([1, 2, 3]), shape: [3, 1] });
    g.create_group("DATA").create_dataset({ name: "STEP_0", data: new Float64Array(3 * 2), shape: [3, 2] });
  });
  assert.match(velocityRefused(p), /VELOCITY\/DATA is a group of per-step datasets/);
});

test("a COMPONENTS label repeated refuses that result by name", () => {
  withFile(edited(TRUSS, (f) => setAttr(f.get(DISP) as h5wasm.Group, "COMPONENTS", "Ux,Ux")), (r) => {
    const n = r.index.stages[0]!.nodes!;
    assert.deepEqual(n.components, []);
    assert.equal(n.refused[0]!.component, "DISPLACEMENT");
    assert.match(n.refused[0]!.reason, /COMPONENTS = "Ux,Ux" repeats a label/);
  });
});

test("#2299: a node ID list that holds an id twice refuses the whole file at open, naming the file, the dataset, the id and its rows", () => {
  const escaped = (s: string) => s.replace(/[\\^$.*+?()[\]{}|]/g, "\\$&");
  // DISPLACEMENT/ID 1, 2, 3 -> 1, 3, 3: unrefused, node 3's history reads row 2 and node 2's row 1 draws as node 3.
  const disp = edited(TRUSS, (f) => (f.get(`${DISP}/ID`) as h5wasm.Dataset).write_slice([[1, 2], [0, 1]], new Int32Array([3])));
  refuses(disp, "layout", new RegExp(`^${escaped(disp)}: ${escaped(DISP)}/ID lists node id\\(s\\) more than once \\(id 3 at rows 1, 2\\); .*PARTITION_REDUCTION=SUM`));
  // A second result with a repeated id refuses the file, not only that result.
  const vel = withVelocity((g) => {
    g.create_dataset({ name: "ID", data: new Int32Array([2, 1, 2]), shape: [3, 1] });
    g.create_dataset({ name: "DATA", data: new Float64Array(4 * 3 * 2), shape: [4, 3, 2] });
  });
  refuses(vel, "layout", /ON_NODES\/VELOCITY\/ID lists node id\(s\) more than once \(id 2 at rows 0, 2\)/);
  // A modal group's ID (read by the mode stages, not the host's results).
  const modal = edited(MODES, (f) => (f.get("/MODEL_STAGE[1]/RESULTS/ON_NODES/MODES_OF_VIBRATION(U)/ID") as h5wasm.Dataset).write_slice([[0, 1], [0, 1]], new Int32Array([2])));
  refuses(modal, "layout", /ON_NODES\/MODES_OF_VIBRATION\(U\)\/ID lists node id\(s\) more than once \(id 2 at rows 0, 1\)/);
  // The unedited files open: the refusals above are the edits, not the fixtures.
  for (const p of [TRUSS, MODES]) withFile(p, (r) => assert.ok(r.index.stages.length > 0));
});

test("#2299: uniqueNodeIds names repeats in file order, caps at 10, and passes 2^24 + 1 unique ids (past V8's Set limit)", () => {
  const err = (m: string) => new LadrunoError("layout", m);
  const message = (ids: number[]) => {
    try {
      uniqueNodeIds(Float64Array.from(ids), "f.ladruno", "/ID", err);
    } catch (e) {
      return (e as Error).message;
    }
    return "accepted";
  };
  assert.match(message([5, 1, 5, 1, 7, 1]), /^f\.ladruno: \/ID lists node id\(s\) more than once \(id 5 at rows 0, 2; id 1 at rows 1, 3, 5\); /);
  const twelve = Array.from({ length: 12 }, (_, i) => 100 - i);
  assert.match(message([...twelve, ...twelve]), /\(id 100 at rows 0, 12; .*; id 91 at rows 9, 21; and 2 more\)/);
  assert.equal(message([3, 1, 2]), "accepted");
  const big = new Float64Array(2 ** 24 + 1).map((_, i) => 2 ** 24 + 1 - i);
  const t0 = performance.now();
  assert.equal(uniqueNodeIds(big, "f.ladruno", "/ID", err), big, "the ids are returned as given");
  const ms = performance.now() - t0;
  assert.ok(ms < 5000, `2^24 + 1 unique ids took ${ms.toFixed(0)} ms`);
});

test("stages sort by their integer id; one with no ON_NODES has no nodal block", () => {
  const p = edited(TRUSS, (f) => {
    const ten = f.create_group("MODEL_STAGE[10]");
    ten.create_attribute("KIND", "static");
    ten.create_group("RESULTS");
    const two = f.create_group("MODEL_STAGE[2]");
    two.create_attribute("KIND", "transient");
  });
  withFile(p, (r) => {
    assert.deepEqual(r.index.stages.map((s) => s.name), ["MODEL_STAGE[1]", "MODEL_STAGE[2]", "MODEL_STAGE[10]"]);
    assert.deepEqual(r.index.stages.map((s) => s.id), ["stage_0", "stage_1", "stage_2"]);
    const [, two, ten] = r.index.stages;
    assert.equal(two!.kind, "transient");
    assert.equal(two!.nodes, null);
    assert.equal(two!.nSteps, 0);
    assert.equal(ten!.nodes, null);
    assert.throws(() => r.readNodeHistory("stage_2", "DISPLACEMENT/Ux", 1), (e: unknown) => e instanceof LadrunoError && e.kind === "argument");
  });
});

test("an unknown or absent stage KIND is refused, never read as static", () => {
  refuses(edited(TRUSS, (f) => setAttr(f.get("MODEL_STAGE[1]") as h5wasm.Group, "KIND", "dynamic")), "layout", /KIND = "dynamic"; expected static, transient or eigen/);
  refuses(edited(TRUSS, (f) => setAttr(f.get("MODEL_STAGE[1]") as h5wasm.Group, "KIND", null)), "layout", /KIND = null/);
  refuses(edited(TRUSS, (f) => f.create_group("MODEL_STAGE[x]")), "layout", /MODEL_STAGE\[x\]: a MODEL_STAGE whose id is not an integer/);
});

// -- modes ---------------------------------------------------------------------

const K = 1000;
const LAMBDAS = [(K * (3 - Math.sqrt(5))) / 2, (K * (3 + Math.sqrt(5))) / 2];

test("KIND=eigen is a static host stage; each recorded mode is its own stage of kind mode, after its host", () => {
  withFile(MODES, (r) => {
    const { index } = r;
    assert.deepEqual(index.warnings, []);
    assert.deepEqual(index.stages.map((s) => [s.id, s.name, s.kind, s.nSteps]), [
      ["stage_0", "MODEL_STAGE[1]", "static", 1],
      ["stage_0_mode_1", "mode_1", "mode", 1],
      ["stage_0_mode_2", "mode_2", "mode", 1],
    ]);
    assert.equal(index.fileKinds["stage_0"], "eigen");
    assert.deepEqual(index.stages[0]!.nodes!.components, ["DISPLACEMENT/Ux", "DISPLACEMENT/Uy"]);
    const mode = index.stages[1]!;
    assert.deepEqual(Array.from(mode.time), [0]);
    assert.deepEqual(Array.from(mode.nodes!.ids), [1, 2, 3]);
    assert.deepEqual(mode.nodes!.components, ["MODES_OF_VIBRATION(U)/Ux", "MODES_OF_VIBRATION(U)/Uy", "MODES_OF_VIBRATION(R)/Rz"]);
    assert.deepEqual(mode.nodes!.refused, []);
    assert.equal(r.mode("stage_0"), null);
    index.modes.forEach((m, i) => {
      assert.equal(m.stageId, `stage_0_mode_${i + 1}`);
      assert.equal(m.hostStageId, "stage_0");
      assert.equal(m.modeIndex, i + 1);
      assert.equal(m.stepKey, "STEP_0");
      assert.equal(m.modeKey, `MODE_${i}`);
      assert.ok(close(m.eigenvalue, LAMBDAS[i]!), `lambda ${i + 1}: ${m.eigenvalue}`);
      const omega = Math.sqrt(LAMBDAS[i]!);
      assert.ok(close(m.frequencyHz, omega / (2 * Math.PI)));
      assert.ok(close(m.periodS, (2 * Math.PI) / omega));
      assert.deepEqual(r.mode(m.stageId), m);
    });
  });
});

test("a mode shape reads as one step: Ux3 / Ux2 = 2 - lambda / k, unit mass-normalised, and no rotation", () => {
  withFile(MODES, (r) => {
    LAMBDAS.forEach((lam, i) => {
      const id = `stage_0_mode_${i + 1}`;
      const [x, y, rz] = r.readNodalStep(id, ["MODES_OF_VIBRATION(U)/Ux", "MODES_OF_VIBRATION(U)/Uy", "MODES_OF_VIBRATION(R)/Rz"], 0);
      assert.equal(x![0], 0);
      assert.ok(close(x![2]! / x![1]!, 2 - lam / K, 1e-9), `mode ${i + 1}: ${x![2]! / x![1]!}`);
      assert.ok(close(x![1]! ** 2 + x![2]! ** 2, 1, 1e-9));
      assert.deepEqual(Array.from(y!), [0, 0, 0]);
      assert.deepEqual(Array.from(rz!), [0, 0, 0]);
      const h = r.readNodeHistory(id, "MODES_OF_VIBRATION(U)/Ux", 3);
      assert.deepEqual(Array.from(h), [x![2]]);
      assert.deepEqual(r.readNodalRows(id, ["MODES_OF_VIBRATION(U)/Ux"], 0, 1)[0], x);
      assert.throws(() => r.readNodalStep(id, ["MODES_OF_VIBRATION(U)/Ux"], 1), (e: unknown) => e instanceof LadrunoError && e.kind === "argument");
    });
  });
});

const MODAL = "/MODEL_STAGE[1]/RESULTS/ON_NODES";

test("a modal group whose MODE shape disagrees with its COMPONENTS is refused in each mode stage; the other group reads", () => {
  withFile(edited(MODES, (f) => setAttr(f.get(`${MODAL}/MODES_OF_VIBRATION(R)`) as h5wasm.Group, "COMPONENTS", "Rz,Rx")), (r) => {
    for (const id of ["stage_0_mode_1", "stage_0_mode_2"]) {
      const n = r.stage(id).nodes!;
      assert.deepEqual(n.components, ["MODES_OF_VIBRATION(U)/Ux", "MODES_OF_VIBRATION(U)/Uy"]);
      assert.equal(n.refused.length, 1);
      assert.equal(n.refused[0]!.component, "MODES_OF_VIBRATION(R)");
      assert.match(n.refused[0]!.reason, /MODE_\d has shape \(3, 1\); ID has 3 nodes and COMPONENTS names 2 \(a partial write\)/);
    }
  });
});

test("an inconsistent modal record refuses the file: a mode without LAMBDA, or (R) disagreeing with (U)", () => {
  refuses(
    edited(MODES, (f) => (f.get(`${MODAL}/MODES_OF_VIBRATION(U)/DATA/STEP_0/MODE_0`) as h5wasm.Dataset).delete_attribute("LAMBDA")),
    "layout",
    /MODE_0 has no numeric LAMBDA attribute/,
  );
  refuses(
    edited(MODES, (f) => setAttr(f.get(`${MODAL}/MODES_OF_VIBRATION(R)/DATA/STEP_0/MODE_1`) as h5wasm.Dataset, "LAMBDA", 1.5)),
    "layout",
    /MODES_OF_VIBRATION\(R\) lists different modes or eigenvalues than .*MODES_OF_VIBRATION\(U\)/,
  );
});

// -- INFO/PROVENANCE -------------------------------------------------------------

const STAMP = {
  model_hash: "0123456789abcdef0123456789abcdef",
  fem_hash: "fedcba9876543210fedcba9876543210",
  stage_names: '["push"]',
  element_index_space: "fem",
  unsupported: "[]",
  writer: "apeGmsh fixture (make_ladruno_fixtures.py)",
};

test("an unstamped file has an empty PROVENANCE: every attribute absent, no lineage", () => {
  withFile(TRUSS, (r) => {
    const p = r.index.provenance;
    assert.equal(p.state, "present");
    if (p.state !== "present") return;
    for (const v of Object.values(p.attrs)) assert.deepEqual(v, { state: "absent" });
    assert.equal(p.stageNames, null);
    assert.equal(p.unsupported, null);
    assert.deepEqual(p.other, []);
    assert.equal(r.index.lineage, null);
    assert.match(r.index.lineageReason!, /no @model_hash; INFO\/PROVENANCE has no @fem_hash: the file is not stamped/);
  });
});

test("a §7b.1 stamp reads attribute by attribute, and gives the lineage", () => {
  withFile(STAMPED, (r) => {
    const p = r.index.provenance;
    assert.equal(p.state, "present");
    if (p.state !== "present") return;
    for (const [k, v] of Object.entries(STAMP)) assert.deepEqual(p.attrs[k as keyof typeof STAMP], { state: "present", value: v }, k);
    assert.deepEqual(p.stageNames, ["push"]);
    assert.deepEqual(p.unsupported, []);
    assert.deepEqual(r.index.lineage, { modelHash: STAMP.model_hash, femHash: STAMP.fem_hash });
    assert.equal(r.index.lineageReason, null);
  });
});

test("ADR 0133: a fem_hash-only stamp (a bare FEMData archive) gives a lineage with no model_hash, and pairs by fem_hash", async () => {
  const femOnly = edited(STAMPED, (f) => setAttr(f.get("INFO/PROVENANCE") as h5wasm.Group, "model_hash", null));
  withFile(femOnly, (r) => {
    const p = r.index.provenance;
    assert.equal(p.state, "present");
    if (p.state !== "present") return;
    assert.deepEqual(p.attrs.model_hash, { state: "absent" });
    assert.deepEqual(r.index.lineage, { modelHash: null, femHash: STAMP.fem_hash });
    assert.equal(r.index.lineageReason, null);
  });
  // The app's open answer carries it, and pairResults pairs it to the model.h5 of that mesh.
  const host = new ResultsHost(H5, h5wasm.ready);
  try {
    const opened = await host.open(femOnly);
    assert.ok(opened.ok, opened.ok ? "" : opened.error);
    assert.deepEqual(opened.meta.lineage, { femHash: STAMP.fem_hash, modelHash: null, resultsHash: null });
    const model = (lineage: { femHash: string | null; modelHash: string | null }) => ({ lineage: { ...lineage, resultsHash: null }, openseesVersion: null, programDecl: null });
    // a bare FEMData archive of the mesh, and a bridge archive of it: both pair by fem_hash
    assert.deepEqual(pairResults(model({ femHash: STAMP.fem_hash, modelHash: null }), opened.meta), { state: "paired", by: "fem_hash" });
    assert.deepEqual(pairResults(model({ femHash: STAMP.fem_hash, modelHash: STAMP.model_hash }), opened.meta), { state: "paired", by: "fem_hash" });
    // another mesh: a mismatch, never a pairing
    const other = pairResults(model({ femHash: "0".repeat(32), modelHash: null }), opened.meta);
    assert.equal(other.state, "mismatch");
  } finally {
    host.close();
  }
  // A malformed model_hash is never read as absent: no lineage.
  withFile(edited(femOnly, (f) => setAttr(f.get("INFO/PROVENANCE") as h5wasm.Group, "model_hash", "")), (r) => {
    assert.equal(r.index.lineage, null);
    assert.match(r.index.lineageReason!, /@model_hash is an empty string/);
  });
  // fem_hash is still required: model_hash alone pairs nothing.
  withFile(edited(STAMPED, (f) => setAttr(f.get("INFO/PROVENANCE") as h5wasm.Group, "fem_hash", null)), (r) => {
    assert.equal(r.index.lineage, null);
    assert.match(r.index.lineageReason!, /^INFO\/PROVENANCE has no @fem_hash/);
  });
});

test("a stamp in the wrong encodings is reported as such, never coerced, and gives no lineage", () => {
  withFile(BADSTAMP, (r) => {
    const p = r.index.provenance;
    assert.equal(p.state, "present");
    if (p.state !== "present") return;
    const reason = (k: keyof typeof STAMP) => {
      const f = p.attrs[k];
      assert.equal(f.state, "malformed", k);
      return f.state === "malformed" ? f.reason : "";
    };
    assert.match(reason("model_hash"), /fixed-length string/);
    assert.match(reason("fem_hash"), /ASCII-charset string/);
    assert.match(reason("stage_names"), /not a JSON array of strings/);
    assert.match(reason("unsupported"), /not a string/);
    assert.deepEqual(p.attrs.element_index_space, { state: "present", value: "fem" });
    // vlen UTF-8 at shape (1,): the shape is what is wrong, and the reason says so
    assert.match(reason("writer"), /string array of shape \(1\), not a scalar/);
    assert.equal(p.stageNames, null);
    assert.equal(r.index.lineage, null);
    assert.match(r.index.lineageReason!, /fixed-length string.*; .*ASCII-charset/);
  });
});

test("a value outside §7b.1, an unknown attribute, and a missing group are reported", () => {
  const p = edited(STAMPED, (f) => {
    const g = f.get("INFO/PROVENANCE") as h5wasm.Group;
    setAttr(g, "element_index_space", "ops");
    setAttr(g, "fem_hash", null);
    setAttr(g, "MODEL_HASH", "x");
  });
  withFile(edited(STAMPED, (f) => setAttr(f.get("INFO/PROVENANCE") as h5wasm.Group, "model_hash", "")), (r) => {
    const prov = r.index.provenance;
    assert.equal(prov.state, "present");
    if (prov.state !== "present") return;
    assert.deepEqual(prov.attrs.model_hash, { state: "malformed", reason: "@model_hash is an empty string" });
    assert.equal(r.index.lineage, null);
  });
  withFile(p, (r) => {
    const prov = r.index.provenance;
    assert.equal(prov.state, "present");
    if (prov.state !== "present") return;
    assert.equal(prov.attrs.element_index_space.state, "malformed");
    assert.deepEqual(prov.attrs.fem_hash, { state: "absent" });
    assert.deepEqual(prov.other, ["MODEL_HASH"]);
    assert.equal(r.index.lineage, null);
    assert.match(r.index.lineageReason!, /^INFO\/PROVENANCE has no @fem_hash/);
  });
  // h5wasm cannot delete a group, so the absent-group branch reads a minimal file built without one.
  const noGroup = join(tempDir("agv-ladruno-"), "noprov.ladruno");
  const w = new h5wasm.File(noGroup, "w");
  try {
    const info = w.create_group("INFO");
    info.create_attribute("GENERATOR", "Ladruno");
    info.create_attribute("FORMAT_VERSION", 1);
  } finally {
    w.close();
  }
  withFile(noGroup, (r) => {
    assert.equal(r.index.provenance.state, "absent");
    assert.deepEqual(r.index.stages, []);
    assert.equal(r.index.lineage, null);
    assert.match(r.index.lineageReason!, /no INFO\/PROVENANCE group/);
  });
});

test("INFO/PROVENANCE@units reads a known UnitSystemId into index.units and marks an unknown id malformed", () => {
  const withUnits = edited(STAMPED, (f) => {
    setAttr(f.get("INFO/PROVENANCE") as h5wasm.Group, "units", "N_mm_s");
  });
  withFile(withUnits, (r) => {
    assert.equal(r.index.units, "N_mm_s");
    const prov = r.index.provenance;
    assert.equal(prov.state, "present");
    if (prov.state === "present") {
      assert.deepEqual(prov.attrs.units, { state: "present", value: "N_mm_s" });
      assert.equal(prov.units, "N_mm_s");
    }
  });
  const badUnits = edited(STAMPED, (f) => {
    setAttr(f.get("INFO/PROVENANCE") as h5wasm.Group, "units", "slug_furlong_fortnight");
  });
  withFile(badUnits, (r) => {
    assert.equal(r.index.units, null);
    const prov = r.index.provenance;
    assert.equal(prov.state, "present");
    if (prov.state === "present") {
      assert.equal(prov.attrs.units.state, "malformed");
      assert.equal(prov.units, null);
    }
  });
});

// -- W4d #2843: display stage names (INFO/PROVENANCE@stage_display_names) ---------
//
// W4c's `stage_names=` rename stamps the shown names as stage_display_names beside
// the program's stage_names. The viewer labels a stage by its display name (`name`)
// and matches the model by its program name (`programName`). A display list that is
// malformed, miscounted, or has no stage_names to bind by shows the program names, and warns.

const stampedWith = (src: string, attrs: Record<string, string | null>) =>
  edited(src, (f) => {
    const g = f.get("INFO/PROVENANCE") as h5wasm.Group;
    for (const [k, v] of Object.entries(attrs)) setAttr(g, k, v);
  });

async function stagesOf(path: string): Promise<{ names: string[]; programs: string[]; warnings: string[] }> {
  const host = new ResultsHost(H5, h5wasm.ready);
  try {
    const a = await host.open(path);
    assert.ok(a.ok, JSON.stringify(a));
    if (!a.ok) return { names: [], programs: [], warnings: [] };
    return { names: a.meta.stages.map((s) => s.name), programs: a.meta.stages.map((s) => s.programName), warnings: a.warnings };
  } finally {
    host.close();
  }
}

const displayWarnings = (w: string[]) => w.filter((x) => /stage_display_names/.test(x));

test("W4d: a renamed .ladruno is labelled with its display names, and keeps its program names to match by", async () => {
  const p = stampedWith(STAMPED, { stage_display_names: '["Push over"]' });
  withFile(p, (r) => {
    const prov = r.index.provenance;
    assert.equal(prov.state, "present");
    if (prov.state !== "present") return;
    assert.deepEqual(prov.attrs.stage_display_names, { state: "present", value: '["Push over"]' });
    assert.deepEqual(prov.stageDisplayNames, ["Push over"]);
    assert.deepEqual(prov.stageNames, ["push"]);
    assert.deepEqual(prov.other, [], "a known attribute, not an unknown one");
  });
  const got = await stagesOf(p);
  assert.deepEqual(got.names, ["Push over"]);
  assert.deepEqual(got.programs, ["push"]);
  assert.deepEqual(displayWarnings(got.warnings), []);
  // Without display names, the program names are both.
  const plain = await stagesOf(STAMPED);
  assert.deepEqual(plain.names, ["push"]);
  assert.deepEqual(plain.programs, ["push"]);
});

test("W4d: display names rename the MODEL_STAGE groups only; a mode stage keeps its name, and its program name", async () => {
  const p = stampedWith(MODES, { stage_names: '["G"]', stage_display_names: '["Gravity"]' });
  const got = await stagesOf(p);
  assert.deepEqual(got.names, ["Gravity", "mode_1", "mode_2"]);
  assert.deepEqual(got.programs, ["G", "mode_1", "mode_2"]);
  assert.deepEqual(displayWarnings(got.warnings), []);
});

test("W4d: a malformed or miscounted display list shows the program names, and warns", async () => {
  for (const [bad, why] of [
    ['"Push over"', /@stage_display_names = .* is not a JSON array of strings; the program's stage names are shown$/],
    ["[1]", /@stage_display_names = .* is not a JSON array of strings; the program's stage names are shown$/],
    ['["a","b"]', /INFO\/PROVENANCE@stage_display_names names 2 stage\(s\), the file has 1 MODEL_STAGE group\(s\); the program's stage names are shown$/],
    // Review finding 3: an empty or whitespace-only display name is degenerate, never an "(unnamed)" stage.
    ['[""]', /INFO\/PROVENANCE@stage_display_names\[0\] = "" is empty or only whitespace; the program's stage names are shown$/],
    ['[" \\t"]', /INFO\/PROVENANCE@stage_display_names\[0\] = " \\t" is empty or only whitespace; the program's stage names are shown$/],
  ] as const) {
    const got = await stagesOf(stampedWith(STAMPED, { stage_display_names: bad }));
    assert.deepEqual(got.names, ["push"], bad);
    assert.deepEqual(got.programs, ["push"], bad);
    const w = displayWarnings(got.warnings);
    assert.equal(w.length, 1, w.join("\n"));
    assert.match(w[0]!, why);
  }
});

test("W4d: display names with no stage_names to bind by (absent, malformed or miscounted) rename nothing, and warn", async () => {
  for (const names of [null, "not json", '["a","b"]']) {
    const got = await stagesOf(stampedWith(STAMPED, { stage_names: names, stage_display_names: '["Push over"]' }));
    const own = (await stagesOf(TRUSS)).names;
    assert.deepEqual(got.names, own, String(names));
    assert.deepEqual(got.programs, own, String(names));
    const w = displayWarnings(got.warnings);
    assert.equal(w.length, 1, w.join("\n"));
    assert.match(w[0]!, /INFO\/PROVENANCE@stage_display_names has no INFO\/PROVENANCE@stage_names to bind the stages by; the file's own stage names are shown$/);
  }
});

// -- line stations & local axes ------------------------------------------------

test("TRUSS basicForce reads single-station axial force N across steps", () => {
  withFile(TRUSS, (r) => {
    assert.deepEqual(r.availableLineStations("stage_0"), ["N"]);
    const slab = r.readLineStations("stage_0", "N");
    assert.equal(slab.component, "N");
    assert.equal(slab.nSteps, 4);
    assert.equal(slab.nStationsTotal, 2);
    assert.deepEqual(Array.from(slab.elementIndex), [1, 2]);
    assert.deepEqual(Array.from(slab.stationNaturalCoord), [0, 0]);
    // EA = 1000, L = 1, F = 10 * t => N = 2.5, 5.0, 7.5, 10.0 in both trusses
    for (let k = 0; k < 4; k++) {
      const expected = 2.5 * (k + 1);
      assert.ok(close(slab.values[k * 2 + 0]!, expected));
      assert.ok(close(slab.values[k * 2 + 1]!, expected));
      const step = r.readLineStationStep("stage_0", "N", k);
      assert.ok(close(step.values[0]!, expected));
      assert.ok(close(step.values[1]!, expected));
    }
    const emptyVy = r.readLineStations("stage_0", "Vy");
    assert.equal(emptyVy.nStationsTotal, 0);
    assert.equal(emptyVy.values.length, 0);
  });
});

test("line station precedence (section.force > localForce > basicForce > axialForce), GP_PARAM, and 2D/3D localForce gate", () => {
  const p2d = edited(TRUSS, (f) => {
    const stage = f.get("MODEL_STAGE[1]") as h5wasm.Group;
    const elems = stage.get("RESULTS/ON_ELEMENTS") as h5wasm.Group;
    const timeArr = new Float64Array([0.25, 0.5, 0.75, 1.0]);
    const stepArr = new Int32Array([0, 1, 2, 3]);

    // Add localForce for element 1 & 2 (2D: N_1, V_1, M_1, N_2, V_2, M_2)
    const lf = elems.create_group("localForce");
    const lfBlock = lf.create_group("10-ElasticBeam2d[0]");
    lfBlock.create_dataset({ name: "ID", data: new Int32Array([1, 2]), shape: [2] });
    lfBlock.create_dataset({ name: "TIME", data: timeArr });
    lfBlock.create_dataset({ name: "STEP", data: stepArr });
    // Step 0..3: elem 1 has end_1=(N_1=-100, V_1=20, M_1=-50), end_2=(N_2=100, V_2=-20, M_2=80)
    // elem 2 has end_1=(N_1=-200, V_1=30, M_1=-60), end_2=(N_2=200, V_2=-30, M_2=90)
    const lfData = new Float64Array(4 * 2 * 6);
    for (let k = 0; k < 4; k++) {
      const s = k + 1;
      lfData.set([-100 * s, 20 * s, -50 * s, 100 * s, -20 * s, 80 * s], k * 12 + 0);
      lfData.set([-200 * s, 30 * s, -60 * s, 200 * s, -30 * s, 90 * s], k * 12 + 6);
    }
    lfBlock.create_dataset({ name: "DATA", data: lfData, shape: [4, 2, 6] });
    const lfMap = lfBlock.create_group("COLUMN_MAP");
    lfMap.create_attribute("COMP_NAMES", "N_1,V_1,M_1,N_2,V_2,M_2");
    lfMap.create_dataset({ name: "LEVELS", data: new Int32Array([0]), shape: [1] });
    lfMap.create_dataset({ name: "GAUSS_ID", data: new Int32Array([-1]), shape: [1] });

    // Add section.force for element 1 only (3 Gauss stations: xi = [-0.7746, 0, 0.7746])
    const sf = elems.create_group("section.force");
    const sfBlock = sf.create_group("20-ForceBeamColumn2d[0]");
    sfBlock.create_dataset({ name: "ID", data: new Int32Array([1]), shape: [1] });
    sfBlock.create_dataset({ name: "TIME", data: timeArr });
    sfBlock.create_dataset({ name: "STEP", data: stepArr });
    const sfData = new Float64Array(4 * 1 * 6);
    for (let k = 0; k < 4; k++) {
      const s = k + 1;
      // 3 stations x (P, Mz): (111*s, 11*s), (112*s, 12*s), (113*s, 13*s)
      sfData.set([111 * s, 11 * s, 112 * s, 12 * s, 113 * s, 13 * s], k * 6);
    }
    sfBlock.create_dataset({ name: "DATA", data: sfData, shape: [4, 1, 6] });
    const sfMap = sfBlock.create_group("COLUMN_MAP");
    sfMap.create_attribute("COMP_NAMES", "P,Mz\nP,Mz\nP,Mz");
    sfMap.create_dataset({ name: "LEVELS", data: new Int32Array([2, 2, 2]), shape: [3] });
    sfMap.create_dataset({ name: "GAUSS_ID", data: new Int32Array([0, 1, 2]), shape: [3] });

    const modelElements = stage.get("MODEL/ELEMENTS") as h5wasm.Group;
    const fbcModel = modelElements.create_group("20-ForceBeamColumn2d[0]");
    fbcModel.create_attribute("PARAM_DOMAIN", "[-1,1]");
    const quad = fbcModel.create_group("QUADRATURE");
    quad.create_dataset({ name: "GP_PARAM", data: new Float64Array([-0.7746, 0.0, 0.7746]), shape: [3, 1] });
  });

  withFile(p2d, (r) => {
    // 2D file exposes N, Vy, Mz (V_1/V_2 -> Vy, M_1/M_2 -> Mz; no Vz, My, T)
    assert.deepEqual(r.availableLineStations("stage_0"), ["N", "Vy", "Mz"]);
    const nSlab = r.readLineStations("stage_0", "N");
    // Element 1 comes from section.force (Rank 0, 3 stations); Element 2 comes from localForce (Rank 1, 2 stations)
    assert.deepEqual(Array.from(nSlab.elementIndex), [1, 1, 1, 2, 2]);
    assert.deepEqual(
      Array.from(nSlab.stationNaturalCoord).map((v: number) => +v.toFixed(4)),
      [-0.7746, 0, 0.7746, -1, 1],
    );
    const step0N = r.readLineStationStep("stage_0", "N", 0);
    // Element 1 stations: 111, 112, 113; Element 2 stations: end_1 (-1 * -200 = +200), end_2 (+1 * 200 = +200)
    assert.deepEqual(Array.from(step0N.values), [111, 112, 113, 200, 200]);

    const mzSlab = r.readLineStations("stage_0", "Mz");
    const step0Mz = r.readLineStationStep("stage_0", "Mz", 0);
    // Element 1 from section.force: [11, 12, 13]; Element 2 from localForce: end_1 (-1 * -60 = +60), end_2 (+1 * 90 = +90)
    assert.deepEqual(Array.from(mzSlab.elementIndex), [1, 1, 1, 2, 2]);
    assert.deepEqual(Array.from(step0Mz.values), [11, 12, 13, 60, 90]);

    // Vy is only in localForce, so both Element 1 and Element 2 fall back to Rank 1 localForce!
    const step0Vy = r.readLineStationStep("stage_0", "Vy", 0);
    // end_1: +1 * V_1, end_2: -1 * V_2 => elem 1: [20, 20], elem 2: [30, 30]
    assert.deepEqual(Array.from(step0Vy.elementIndex), [1, 1, 2, 2]);
    assert.deepEqual(Array.from(step0Vy.values), [20, 20, 30, 30]);
  });
});

test("readLocalAxes prioritises per-step RESULTS/ON_ELEMENTS/LOCAL_AXES over reference MODEL/LOCAL_AXES", () => {
  // 90 deg rotation around X axis: q = [w=cos(45)=sqrt(1/2), x=sin(45)=sqrt(1/2), y=0, z=0]
  // Row 2 of R(q) (LocalAxes.matrices in _slabs.py): [2(xz - yw), 2(yz + xw), 1 - 2(x^2 + y^2)] = [0, +1, 0]
  const s = Math.SQRT1_2;
  const p = edited(TRUSS, (f) => {
    const model = f.get("MODEL_STAGE[1]/MODEL") as h5wasm.Group;
    const la = model.create_group("LOCAL_AXES");
    const beam = la.create_group("ElasticBeam3d");
    beam.create_dataset({ name: "ID", data: new Int32Array([1, 2]), shape: [2] });
    // elem 1: identity q=[1,0,0,0] -> z_rec=[0,0,1]; elem 2: 90 deg about X -> z_rec=[0,+1,0]
    beam.create_dataset({
      name: "FRAME",
      data: new Float64Array([1, 0, 0, 0, s, s, 0, 0]),
      shape: [2, 4],
    });
  });

  withFile(p, (r) => {
    const axes = r.readLocalAxes("stage_0", { step: 0 });
    assert.deepEqual(Array.from(axes.elementIds), [1, 2]);
    assert.deepEqual(Array.from(axes.hasRecorded), [1, 1]);
    const expected = [0, 0, 1, 0, 1, 0];
    for (let i = 0; i < 6; i++) assert.ok(close(axes.zRec[i]!, expected[i]!, 1e-12));
  });

  // Add per-step RESULTS/ON_ELEMENTS/LOCAL_AXES and verify it takes priority
  const pStep = edited(p, (f) => {
    const elems = f.get("MODEL_STAGE[1]/RESULTS/ON_ELEMENTS") as h5wasm.Group;
    const la = elems.create_group("LOCAL_AXES");
    const block = la.create_group("CorotBeam3d[0]");
    block.create_dataset({ name: "ID", data: new Int32Array([1]), shape: [1] });
    // 4 steps x 1 elem x 3 components (z_x, z_y, z_z)
    const data = new Float64Array([
      1, 0, 0,
      0, 1, 0,
      0, 0, 1,
      -1, 0, 0,
    ]);
    block.create_dataset({ name: "DATA", data, shape: [4, 1, 3] });
  });

  withFile(pStep, (r) => {
    // F1a: calling readLocalAxes without options.step returns reference MODEL/LOCAL_AXES, not step 0 of RESULTS/ON_ELEMENTS/LOCAL_AXES!
    const axesRef = r.readLocalAxes("stage_0", { elementIds: [1] });
    assert.deepEqual(Array.from(axesRef.elementIds), [1]);
    assert.deepEqual(Array.from(axesRef.zRec), [0, 0, 1]);
    assert.deepEqual(axesRef.sources, ["model_local_axes"]);

    // All-step readLineStations (no step) also attaches reference MODEL/LOCAL_AXES
    const allStepSlab = r.readLineStations("stage_0", "N", { elementIds: [1] });
    assert.deepEqual(Array.from(allStepSlab.localAxesZRec!), [0, 0, 1]);
    assert.deepEqual(allStepSlab.localAxesSources, ["model_local_axes"]);

    // Passing step: 0 or step: 1 reads RESULTS/ON_ELEMENTS/LOCAL_AXES and marks provenance "step_local_axes"
    const axes0 = r.readLocalAxes("stage_0", { elementIds: [1], step: 0 });
    assert.deepEqual(Array.from(axes0.zRec), [1, 0, 0]);
    assert.deepEqual(axes0.sources, ["step_local_axes"]);

    const axes1 = r.readLocalAxes("stage_0", { elementIds: [1], step: 1 });
    assert.deepEqual(Array.from(axes1.elementIds), [1]);
    assert.deepEqual(Array.from(axes1.zRec), [0, 1, 0]);
    assert.deepEqual(axes1.sources, ["step_local_axes"]);

    const step1 = r.readLineStationStep("stage_0", "N", 1, { elementIds: [1] });
    assert.deepEqual(Array.from(step1.localAxesZRec!), [0, 1, 0]);
    assert.deepEqual(step1.localAxesSources, ["step_local_axes"]);
  });

  // Planar 3D model without INFO@SPATIAL_DIM (COORDINATES shape (3, 3) with z = 0)
  // must infer ndm = 3 from column width (matching Python _file_spatial_dim) and
  // refuse 2D localForce (V_1/M_1).
  const pPlanar3d = edited(TRUSS, (f) => {
    const info = f.get("INFO") as h5wasm.Group;
    setAttr(info, "SPATIAL_DIM", null);
    const nodesGrp = f.get("MODEL_STAGE[1]/MODEL/NODES") as h5wasm.Group & { delete(name: string): void };
    if (typeof nodesGrp.delete === "function") {
      nodesGrp.delete("COORDINATES");
      nodesGrp.create_dataset({
        name: "COORDINATES",
        data: new Float64Array([0, 0, 0, 1, 0, 0, 2, 0, 0]),
        shape: [3, 3],
      });
    } else {
      setAttr(info, "SPATIAL_DIM", 3);
    }
    const elems = f.get("MODEL_STAGE[1]/RESULTS/ON_ELEMENTS") as h5wasm.Group;
    const lf = elems.create_group("localForce");
    const lfBlock = lf.create_group("10-ElasticBeam2d[0]");
    lfBlock.create_dataset({ name: "ID", data: new Int32Array([1]), shape: [1] });
    lfBlock.create_dataset({ name: "TIME", data: new Float64Array([0.25, 0.5, 0.75, 1.0]) });
    lfBlock.create_dataset({ name: "STEP", data: new Int32Array([0, 1, 2, 3]) });
    lfBlock.create_dataset({ name: "DATA", data: new Float64Array(4 * 1 * 6), shape: [4, 1, 6] });
    const lfMap = lfBlock.create_group("COLUMN_MAP");
    lfMap.create_attribute("COMP_NAMES", "N_1,V_1,M_1,N_2,V_2,M_2");
    lfMap.create_dataset({ name: "LEVELS", data: new Int32Array([0]), shape: [1] });
    lfMap.create_dataset({ name: "GAUSS_ID", data: new Int32Array([-1]), shape: [1] });
  });
  withFile(pPlanar3d, (r) => {
    assert.equal(r.inferSpatialDim(), 3);
    const warnings: string[] = [];
    const avail = r.availableLineStations("stage_0", warnings);
    // V_1/M_1 are refused on a 3D file; only N (from basicForce/localForce) is available.
    assert.deepEqual(avail, ["N"]);
    assert.ok(warnings.some((w) => /2-D names/.test(w)));
  });
});

// #2321: MODEL/LOCAL_AXES lists each element's reference frame once. A repeat used to
// keep the last row written: the element took another row's frame, and the element
// whose row it was had none. The refusal fires on readLocalAxes (and on a line-station
// read, which attaches the frames), where the frames are collected; open does not
// read MODEL/LOCAL_AXES, so the file still opens.
const FRAME3D = fixture("ladruno_frame3d.ladruno");
const MODEL_LA = "/MODEL_STAGE[1]/MODEL/LOCAL_AXES";
const escapedRe = (s: string) => s.replace(/[\\^$.*+?()[\]{}|]/g, "\\$&");
const refusesAxes = (read: () => unknown, pattern: RegExp) =>
  assert.throws(read, (e: unknown) => e instanceof LadrunoError && e.kind === "layout" && pattern.test(e.message), "a repeated MODEL/LOCAL_AXES id is refused by name");

test("#2321: an id twice in one class's MODEL/LOCAL_AXES ID refuses readLocalAxes by name: the file, the dataset, the id and its rows", () => {
  // The #2316 reviewer's reproducer: ForceBeamColumn3d/ID 1, 2, 3, ... -> 1, 1, 3, ...
  const p = edited(FRAME3D, (f) => (f.get(`${MODEL_LA}/ForceBeamColumn3d/ID`) as h5wasm.Dataset).write_slice([[1, 2]], new Int32Array([1])));
  withFile(p, (r) => {
    const named = new RegExp(`^${escapedRe(p)}: ${escapedRe(MODEL_LA)} lists element id\\(s\\) more than once \\(id 1 at ${escapedRe(MODEL_LA)}/ForceBeamColumn3d/ID rows 0, 1\\); .*the local axes are not read$`);
    refusesAxes(() => r.readLocalAxes("stage_0"), named);
    refusesAxes(() => r.readLocalAxes("stage_0", { elementIds: [2], step: 0 }), named);
    refusesAxes(() => r.readLineStations("stage_0", "N"), named);
    // MODEL_STAGE[2] keeps its own MODEL/LOCAL_AXES, unedited: it still reads, all ten elements.
    assert.deepEqual(Array.from(r.readLocalAxes("stage_1").elementIds), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
  });
  // The unedited fixture reads all ten frames: the refusal is the edit.
  withFile(FRAME3D, (r) => assert.deepEqual(Array.from(r.readLocalAxes("stage_0").hasRecorded), new Array(10).fill(1)));
});

test("#2321: an id in two classes' MODEL/LOCAL_AXES groups, or in the flat ID and a class group, refuses readLocalAxes naming every dataset", () => {
  const frame = new Float64Array([1, 0, 0, 0]); // identity: z_local = global z
  const twoClasses = edited(FRAME3D, (f) => {
    const g = (f.get(MODEL_LA) as h5wasm.Group).create_group("ElasticBeam3d");
    g.create_dataset({ name: "ID", data: new Int32Array([5]), shape: [1] });
    g.create_dataset({ name: "FRAME", data: frame, shape: [1, 4] });
  });
  withFile(twoClasses, (r) =>
    refusesAxes(() => r.readLocalAxes("stage_0"), new RegExp(`^${escapedRe(twoClasses)}: .*\\(id 5 at ${escapedRe(MODEL_LA)}/ElasticBeam3d/ID row 0 and ${escapedRe(MODEL_LA)}/ForceBeamColumn3d/ID row 4\\); `)),
  );
  const flatAndClass = edited(FRAME3D, (f) => {
    const la = f.get(MODEL_LA) as h5wasm.Group;
    la.create_dataset({ name: "ID", data: new Int32Array([7]), shape: [1] });
    la.create_dataset({ name: "FRAME", data: frame, shape: [1, 4] });
  });
  withFile(flatAndClass, (r) =>
    refusesAxes(() => r.readLocalAxes("stage_0"), new RegExp(`\\(id 7 at ${escapedRe(MODEL_LA)}/ID row 0 and ${escapedRe(MODEL_LA)}/ForceBeamColumn3d/ID row 6\\); `)),
  );
  // A class group whose ids are disjoint reads beside the fixture's: the check refuses repeats, not a second class.
  const disjoint = edited(FRAME3D, (f) => {
    const g = (f.get(MODEL_LA) as h5wasm.Group).create_group("ElasticBeam3d");
    g.create_dataset({ name: "ID", data: new Int32Array([11]), shape: [1] });
    g.create_dataset({ name: "FRAME", data: frame, shape: [1, 4] });
  });
  withFile(disjoint, (r) => {
    const axes = r.readLocalAxes("stage_0");
    assert.deepEqual(Array.from(axes.elementIds), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
    assert.deepEqual(Array.from(axes.zRec.subarray(30, 33)), [0, 0, 1]);
  });
});

// #2336: a MODEL/LOCAL_AXES group whose frames cannot be paired with its ids used to be
// dropped with no word: its elements had no recorded frame (readLocalAxes leaves them
// out, a line-station read gives them NaN frames), so a diagram computed theirs from
// the model. That fallback stays (Python and MPCO recompute too, #2090), and now the
// read says so by name in warningsOut. An empty ID beside FRAME rows is refused. Each
// case adds a second class group, ElasticBeam3d, beside the fixture's ForceBeamColumn3d
// (elements 1..10), which reads as before.
const EB_LA = `${MODEL_LA}/ElasticBeam3d`;
const withClass = (ids: number[], frame: Float64Array, shape: number[]) =>
  edited(FRAME3D, (f) => {
    const g = (f.get(MODEL_LA) as h5wasm.Group).create_group("ElasticBeam3d");
    g.create_dataset({ name: "ID", data: Int32Array.from(ids), shape: [ids.length] });
    g.create_dataset({ name: "FRAME", data: frame, shape });
  });
const TEN = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];

test("#2336: a MODEL/LOCAL_AXES FRAME with more or fewer rows than its ID warns by name, and its elements fall back to no recorded frame", () => {
  for (const rows of [3, 1]) {
    const p = withClass([11, 12], Float64Array.from({ length: rows * 4 }, (_, i) => (i % 4 === 0 ? 1 : 0)), [rows, 4]);
    const named = new RegExp(`^${escapedRe(p)}: ${escapedRe(EB_LA)}/FRAME holds ${rows} row\\(s\\) for the 2 id\\(s\\) of ${escapedRe(EB_LA)}/ID; its frames are not read, so its elements have no recorded frame and a diagram computes theirs from the model`);
    withFile(p, (r) => {
      // At open: the index's line-station listing (main/results.ts metaOf) warns, from the shapes alone.
      const atOpen: string[] = [];
      assert.ok(r.availableLineStations("stage_0", atOpen).includes("N"));
      assert.equal(atOpen.length, 1);
      assert.match(atOpen[0]!, named);
      const warnings: string[] = [];
      const axes = r.readLocalAxes("stage_0", { warningsOut: warnings });
      assert.deepEqual(Array.from(axes.elementIds), TEN, "ForceBeamColumn3d reads; ElasticBeam3d does not");
      assert.deepEqual(warnings, atOpen, "open and the read say it in the same words");
      assert.equal(warnings.length, 1);
      assert.match(warnings[0]!, named);
      // Asked for by id, 11 and 12 read as unrecorded (hasRecorded 0, z NaN); 1 keeps its frame.
      const picked = r.readLocalAxes("stage_0", { elementIds: [11, 1, 12] });
      assert.deepEqual(Array.from(picked.hasRecorded), [0, 1, 0]);
      assert.ok(Number.isNaN(picked.zRec[0]!) && Number.isNaN(picked.zRec[6]!));
      // A line-station read warns through its own warningsOut.
      const lsWarnings: string[] = [];
      assert.ok(r.readLineStations("stage_0", "N", { warningsOut: lsWarnings }).nStationsTotal > 0);
      assert.ok(lsWarnings.some((w) => named.test(w)));
      // MODEL_STAGE[2] keeps its own MODEL/LOCAL_AXES, unedited: it reads all ten, silently.
      const quiet: string[] = [];
      assert.deepEqual(Array.from(r.readLocalAxes("stage_1", { warningsOut: quiet }).elementIds), TEN);
      assert.deepEqual(quiet, []);
    });
  }
  // The unedited fixture reads silently; its frame is a quarter turn about x, so z_local is global y.
  withFile(FRAME3D, (r) => {
    const warnings: string[] = [];
    const axes = r.readLocalAxes("stage_0", { warningsOut: warnings });
    assert.deepEqual(warnings, []);
    const atOpen: string[] = [];
    r.availableLineStations("stage_0", atOpen);
    assert.deepEqual(atOpen, []);
    assert.deepEqual(Array.from(axes.zRec.subarray(0, 3)).map((v) => +v.toFixed(12)), [0, 1, 0]);
  });
});

test("#2336: a MODEL/LOCAL_AXES FRAME whose rows are not 3, 4 or 9 wide warns by name", () => {
  const p = withClass([11, 12], new Float64Array(2 * 5), [2, 5]);
  withFile(p, (r) => {
    const warnings: string[] = [];
    assert.deepEqual(Array.from(r.readLocalAxes("stage_0", { warningsOut: warnings }).elementIds), TEN);
    const atOpen: string[] = [];
    r.availableLineStations("stage_0", atOpen);
    assert.deepEqual(atOpen, warnings, "open warns in the read's words");
    assert.equal(warnings.length, 1);
    assert.match(warnings[0]!, new RegExp(`^${escapedRe(p)}: ${escapedRe(EB_LA)}/FRAME holds rows 5 wide for the 2 id\\(s\\) of ${escapedRe(EB_LA)}/ID, not 3 \\(the local z axis\\), 4 \\(a quaternion\\) or 9 \\(a rotation matrix\\); `));
  });
});

test("#2336: an empty MODEL/LOCAL_AXES ID beside FRAME rows refuses readLocalAxes and a line-station read by name", () => {
  const p = withClass([], Float64Array.from([1, 0, 0, 0, 1, 0, 0, 0]), [2, 4]);
  const named = new RegExp(`^${escapedRe(p)}: ${escapedRe(EB_LA)}/ID is empty, but ${escapedRe(EB_LA)}/FRAME holds 2 row\\(s\\); .*belong to no element; the local axes are not read$`);
  withFile(p, (r) => {
    // Open lists the stage's line stations without a word: the read refuses the empty ID.
    const atOpen: string[] = [];
    assert.ok(r.availableLineStations("stage_0", atOpen).includes("N"));
    assert.deepEqual(atOpen, []);
    refusesAxes(() => r.readLocalAxes("stage_0"), named);
    refusesAxes(() => r.readLineStations("stage_0", "N"), named);
    assert.deepEqual(Array.from(r.readLocalAxes("stage_1").elementIds), TEN);
  });
  // An empty ID beside an empty FRAME holds no frame for anyone: it reads, silently, as nothing.
  const bothEmpty = withClass([], new Float64Array(0), [0, 4]);
  withFile(bothEmpty, (r) => {
    const warnings: string[] = [];
    assert.deepEqual(Array.from(r.readLocalAxes("stage_0", { warningsOut: warnings }).elementIds), TEN);
    assert.deepEqual(warnings, []);
  });
});

test("#2336: resolveLocalAxes takes the last row that decodes, in group order, and keeps no frame for an element it cannot decode", () => {
  const rows = (ids: number[], raw: number[], cols: number, source: "model_local_axes" | "step_local_axes") => ({ at: "x", ids: Float64Array.from(ids), raw: Float64Array.from(raw), cols, source });
  const nan = Number.NaN;
  const got = resolveLocalAxes([
    rows([3, 1], [1, 0, 0, 0, 0, 0, 0, 1], 4, "model_local_axes"),
    // the step: element 1 by its z alone (the reference quaternion goes), element 3 not finite (the reference stays), element 7 new
    rows([1, 3, 7], [1, 0, 0, nan, 0, 0, 0, 1, 0], 3, "step_local_axes"),
  ]);
  assert.deepEqual(Array.from(got.elementIds), [1, 3, 7]);
  assert.deepEqual(Array.from(got.quaternions), [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]);
  assert.deepEqual(Array.from(got.zRec), [1, 0, 0, 0, 0, 1, 0, 1, 0]);
  assert.deepEqual(got.sources, ["step_local_axes", "model_local_axes", "step_local_axes"]);
  const picked = resolveLocalAxes([rows([3, 1], [1, 0, 0, 0, 0, 0, 0, 1], 4, "model_local_axes")], [1, 5, 1]);
  assert.deepEqual(Array.from(picked.hasRecorded), [1, 0, 1]);
  assert.deepEqual(picked.sources, ["model_local_axes", null, "model_local_axes"]);
  assert.ok(Number.isNaN(picked.zRec[3]!));
});

test("#2336: resolveLocalAxes and stationLocalAxes take 2^24 + 1 framed elements, past V8's Map and Set cap", () => {
  // A stand-in for a file that size (half a gigabyte of frames): the reads' own resolve, on typed arrays.
  // A Map or Set of that many ids throws "RangeError: Map maximum size exceeded", as the reads before #2336 did.
  const n = 2 ** 24 + 1;
  const ids = new Float64Array(n);
  for (let i = 0; i < n; i++) ids[i] = n - i; // descending, so the resolve must sort
  const raw = new Float64Array(n * 3);
  for (let i = 0; i < n; i++) raw[i * 3 + 2] = 1;
  const got = resolveLocalAxes([{ at: "x", ids, raw, cols: 3, source: "model_local_axes" }]);
  assert.equal(got.elementIds.length, n);
  assert.equal(got.elementIds[0], 1);
  assert.equal(got.elementIds[n - 1], n);
  assert.equal(got.hasRecorded[n - 1], 1);
  const stations = stationLocalAxes(got, Float64Array.from([n, 1, n + 1]));
  assert.deepEqual(Array.from(stations.localAxesZRec!.subarray(0, 6)), [0, 0, 1, 0, 0, 1]);
  assert.ok(Number.isNaN(stations.localAxesZRec![6]!));
});

// #2348: the app reads a stage's line diagram one step at a time (main/results.ts
// readStep), and passes no warningsOut: a MODEL/LOCAL_AXES group a read does not take
// is said at open, once, by the stage's line-station listing (metaOf), so the step
// reads would only repeat it. Here it is, in the app's own open answer, once.
test("#2348: a MODEL/LOCAL_AXES group whose frames are not read reaches the app's open answer once, and its step line diagrams draw", async () => {
  const p = withClass([11, 12], Float64Array.from({ length: 12 }, (_, i) => (i % 4 === 0 ? 1 : 0)), [3, 4]);
  const named = new RegExp(`^${escapedRe(p)}: ${escapedRe(EB_LA)}/FRAME holds 3 row\\(s\\) for the 2 id\\(s\\) of ${escapedRe(EB_LA)}/ID; its frames are not read`);
  const host = new ResultsHost(H5, h5wasm.ready);
  try {
    const opened = await host.open(p);
    assert.ok(opened.ok, opened.ok ? "" : opened.error);
    assert.equal(opened.warnings.filter((w) => named.test(w)).length, 1, "said once, for the one stage whose MODEL/LOCAL_AXES holds it");
    const stage = opened.meta.stages[0]!;
    assert.ok(stage.lineStations?.includes("N"));
    for (const step of [0, stage.time.length - 1]) {
      const ans = host.readStep({ path: p, stage: stage.id, step, seq: step, lineDiagram: "N" });
      assert.ok(ans.ok && ans.lineDiagram, ans.ok ? "no line diagram" : ans.error);
      assert.ok(!("warnings" in ans), "a step answer carries no warnings: they were said at open");
      // ForceBeamColumn3d's elements 1..10 keep their recorded frames; the unread group frames none.
      const ids = [...new Set(Array.from(ans.lineDiagram.elementIndex))];
      assert.deepEqual(ids, TEN);
      assert.ok(ans.lineDiagram.localAxesSources!.every((s) => s === "model_local_axes"));
    }
  } finally {
    host.close();
  }
  // The unedited fixture opens with no LOCAL_AXES warning.
  const quiet = new ResultsHost(H5, h5wasm.ready);
  try {
    const opened = await quiet.open(FRAME3D);
    assert.ok(opened.ok);
    assert.deepEqual(opened.warnings.filter((w) => w.includes("LOCAL_AXES")), []);
  } finally {
    quiet.close();
  }
});

// #2348: readLineStations looks ids up (the elements asked for, those a section bucket
// serves, those an earlier bucket already took) in sorted typed arrays; the Sets it
// used throw "RangeError: Set maximum size exceeded" past 2^24 ids. A file that size is
// gigabytes, so this is the read's own lookup and precedence, on typed arrays.
test("#2348: firstListing takes each element once, from the first list that holds it", () => {
  const take = firstListing([Float64Array.from([3, 1]), Float64Array.from([1, 2, 2]), new Float64Array(0), Float64Array.from([5, 3])]);
  assert.deepEqual(take.map((t) => Array.from(t)), [[1, 1], [0, 1, 0], [], [1, 0]]);
  assert.deepEqual(firstListing([]), []);
});

test("#2348: readLineStations' id lookups and bucket precedence take 2^24 + 1 elements, past V8's Set cap", () => {
  const n = 2 ** 24 + 1;
  const ids = new Float64Array(n);
  for (let i = 0; i < n; i++) ids[i] = n - i; // descending, so the lookup must sort
  const sorted = sortedUniqueIds(ids);
  assert.equal(sorted.length, n);
  assert.equal(sorted[0], 1);
  assert.equal(indexOfSorted(sorted, n), n - 1);
  assert.equal(indexOfSorted(sorted, n + 1), -1);
  // Two buckets holding every element: the first takes them all, the second none.
  const [first, second] = firstListing([ids, ids]);
  assert.equal(first!.length, n);
  assert.ok(first!.every((t) => t === 1));
  assert.ok(second!.every((t) => t === 0));
});

/** Run `body` with Set and Map holding at most `cap` entries, as V8 caps them at 2^24: past it they throw its RangeError. */
function withCappedCollections<T>(cap: number, body: () => T): T {
  const [RealSet, RealMap] = [Set, Map];
  class CappedSet<V> extends RealSet<V> {
    override add(v: V) {
      if (this.size >= cap && !this.has(v)) throw new RangeError("Set maximum size exceeded");
      return super.add(v);
    }
  }
  class CappedMap<K, V> extends RealMap<K, V> {
    override set(k: K, v: V) {
      if (this.size >= cap && !this.has(k)) throw new RangeError("Map maximum size exceeded");
      return super.set(k, v);
    }
  }
  const g = globalThis as { Set: unknown; Map: unknown };
  [g.Set, g.Map] = [CappedSet, CappedMap];
  try {
    return body();
  } finally {
    [g.Set, g.Map] = [RealSet, RealMap];
  }
}

// #2348, at the read itself: portal3d with M more elements (ids 101..100+M), each in a
// second localForce bucket, the first S of them in a second section.force bucket too
// (DATA[k, j, c] = 1000 id + 10 k + c in both), read with Set and Map capped at CAP
// entries, below S and M. The read's own small Sets (component names, stations: 12
// at most here) fit. A Set of the elements asked for, of those a section bucket
// serves, or of those an earlier bucket took does not, as past 2^24 in V8.
test("#2348: readLineStations, with a filter and per step, builds no Set or Map sized by the element count", () => {
  const [M, S, CAP] = [300, 150, 100];
  const ON = "MODEL_STAGE[1]/RESULTS/ON_ELEMENTS";
  const added = Array.from({ length: M }, (_, j) => 101 + j);
  /** A copy of `token`'s portal3d bucket under a new key, holding `ids`. */
  const copyBucket = (f: h5wasm.File, token: string, ids: number[]) => {
    const src = f.get(`${ON}/${token}/74-ForceBeamColumn3d[1000:1:0]`) as h5wasm.Group;
    const b = (f.get(`${ON}/${token}`) as h5wasm.Group).create_group("74-ForceBeamColumn3d[1001:1:0]");
    for (const [k, a] of Object.entries(src.attrs)) b.create_attribute(k, a.value as never);
    b.create_dataset({ name: "ID", data: Int32Array.from(ids), shape: [ids.length, 1] });
    const n = ids.length;
    const data = new Float64Array(3 * n * 12);
    for (let k = 0; k < 3; k++) for (let j = 0; j < n; j++) for (let c = 0; c < 12; c++) data[(k * n + j) * 12 + c] = 1000 * ids[j]! + 10 * k + c;
    b.create_dataset({ name: "DATA", data, shape: [3, n, 12] });
    for (const name of ["TIME", "STEP"]) {
      const d = src.get(name) as h5wasm.Dataset;
      b.create_dataset({ name, data: d.value as never, shape: d.shape!, dtype: d.dtype });
    }
    const cm = src.get("COLUMN_MAP") as h5wasm.Group;
    const out = b.create_group("COLUMN_MAP");
    for (const [k, a] of Object.entries(cm.attrs)) out.create_attribute(k, a.value as never);
    for (const name of cm.keys()) {
      const d = cm.get(name) as h5wasm.Dataset;
      out.create_dataset({ name, data: d.value as never, shape: d.shape!, dtype: d.dtype });
    }
  };
  const p = edited(fixture("ladruno_portal3d.ladruno"), (f) => {
    copyBucket(f, "localForce", added);
    copyBucket(f, "section.force", added.slice(0, S));
  });
  withFile(p, (r) => {
    const all = r.readLineStations("stage_0", "N");
    // Rank 0 wins: 1..3 and 101..100+S read their three section stations (P at columns 0, 4, 8); the rest two localForce stations.
    assert.deepEqual([...new Set(Array.from(all.elementIndex))], [1, 2, 3, ...added.slice(0, S), ...added.slice(S)]);
    const rowOfStep = (e: number, k: number, n: number) => {
      const at = Array.from(all.elementIndex).indexOf(e);
      return Array.from(all.values.subarray(k * all.nStationsTotal + at, k * all.nStationsTotal + at + n));
    };
    for (let k = 0; k < 3; k++) {
      for (const e of [101, 100 + S]) assert.deepEqual(rowOfStep(e, k, 3), [0, 4, 8].map((c) => 1000 * e + 10 * k + c), "N at the three sections");
      for (const e of [101 + S, 100 + M]) assert.deepEqual(rowOfStep(e, k, 2), [-(1000 * e + 10 * k), 1000 * e + 10 * k + 6], "N at the two ends, signed as localForce is");
    }
    const picked = [100 + M, 2, 999999, ...added.slice(0, S + 50).reverse()];
    const free = r.readLineStations("stage_0", "N", { elementIds: picked });
    const freeStep = r.readLineStationStep("stage_0", "N", 2, { elementIds: picked });
    const freeAll = r.readLineStationStep("stage_0", "N", 1);
    withCappedCollections(CAP, () => {
      assert.deepEqual(r.readLineStations("stage_0", "N"), all);
      assert.deepEqual(r.readLineStations("stage_0", "N", { elementIds: picked }), free);
      assert.deepEqual(r.readLineStationStep("stage_0", "N", 2, { elementIds: picked }), freeStep);
      assert.deepEqual(r.readLineStationStep("stage_0", "N", 1), freeAll);
    });
    // The filter keeps the bucket order, rank 0 first: 2 and the section-served picks, then the localForce picks.
    assert.deepEqual([...new Set(Array.from(free.elementIndex))], [2, ...added.slice(0, S), ...added.slice(S, S + 50), 100 + M]);
    // The cap bites: a Set of the elements throws inside it.
    assert.throws(() => withCappedCollections(CAP, () => new Set(added)), RangeError);
  });
});

// #2451 ruled the layout: one class bucket {ID, DATA[steps, nE, w], STEP?, TIME?} (fork
// schema §7.0 in §7.2's buckets); §5's DATA/STEP_<k> and anything on LOCAL_AXES itself
// are refused by name.
// #2349: a per-step RESULTS/ON_ELEMENTS/LOCAL_AXES bucket (the fork at
// FORK_PIN does not write it) that could not be paired with its ids or the stage's
// steps used to be dropped with no word, so a step read drew the MODEL (reference)
// frame in its place. Every such bucket is now refused by name, with no fallback. The
// probe: scratch copies of portal3d (elements 1..3, 3 steps; MODEL z_local [1,0,0],
// [0,0,1], [1,0,0]) get a step bucket holding a quarter turn about x, z_local [0,1,0].
const PORTAL3D = fixture("ladruno_portal3d.ladruno");
const STEP_LA = "/MODEL_STAGE[1]/RESULTS/ON_ELEMENTS/LOCAL_AXES";
const PORTAL_BUCKET = `${STEP_LA}/74-ForceBeamColumn3d[1000:1:0]`;
const PORTAL_MODEL_Z = [1, 0, 0, 0, 0, 1, 1, 0, 0];
const QUARTER_X: Record<number, number[]> = { 3: [0, 1, 0], 4: [Math.SQRT1_2, Math.SQRT1_2, 0, 0], 9: [1, 0, 0, 0, 0, -1, 0, 1, 0] };
/** `DATA` of `shape` (steps, rows, width), each row the quarter turn in that width (zeros when the width has none). */
const quarterTurns = (shape: number[]) => {
  const w = shape[shape.length - 1] ?? 0;
  const n = shape.reduce((a, b) => a * b, 1);
  return Float64Array.from({ length: n }, (_, i) => QUARTER_X[w]?.[i % w] ?? 0);
};
/** A portal3d copy with the step bucket `edit` builds under RESULTS/ON_ELEMENTS/LOCAL_AXES. */
const withStepLa = (edit: (la: h5wasm.Group) => void) =>
  edited(PORTAL3D, (f) => edit((f.get("MODEL_STAGE[1]/RESULTS/ON_ELEMENTS") as h5wasm.Group).create_group("LOCAL_AXES")));
/** A bucket named `name` with ID `ids` and DATA of `shape`, either left out with null. */
const stepBucket = (la: h5wasm.Group, name: string, ids: number[] | null, shape: number[] | null) => {
  const b = la.create_group(name);
  if (ids) b.create_dataset({ name: "ID", data: Int32Array.from(ids), shape: [ids.length] });
  if (shape) b.create_dataset({ name: "DATA", data: quarterTurns(shape), shape });
};
/** STEP and TIME of `n` values each on the bucket `name` (either left out with null). */
const stepAxes = (la: h5wasm.Group, name: string, nStep: number | null, nTime: number | null) => {
  const b = la.get(name) as h5wasm.Group;
  if (nStep !== null) b.create_dataset({ name: "STEP", data: Int32Array.from({ length: nStep }, (_, i) => i), shape: [nStep] });
  if (nTime !== null) b.create_dataset({ name: "TIME", data: Float64Array.from({ length: nTime }, (_, i) => i + 1), shape: [nTime] });
};
/** Schema §5's per-step form under `g`: DATA as a group of STEP_<k> datasets, `steps` of them, 3 rows of quaternions. */
const schema5Data = (g: h5wasm.Group, steps: number) => {
  const d = g.create_group("DATA");
  for (let k = 0; k < steps; k++) d.create_dataset({ name: `STEP_${k}`, data: quarterTurns([3, 4]), shape: [3, 4] });
};
const zOf = (z: Float64Array | null) => Array.from(z ?? []).map((v) => +v.toFixed(12) + 0);
const refusesStep = (read: () => unknown, pattern: RegExp) =>
  assert.throws(read, (e: unknown) => e instanceof LadrunoError && e.kind === "layout" && pattern.test(e.message), "a malformed step LOCAL_AXES bucket is refused by name");

test("#2349: a well-formed step LOCAL_AXES bucket reads the stored step frame in each width, and a step-less read the MODEL frame (the control)", () => {
  for (const w of [3, 4, 9]) {
    const p = withStepLa((la) => stepBucket(la, "74-ForceBeamColumn3d[1000:1:0]", [1, 2, 3], [3, 3, w]));
    withFile(p, (r) => {
      for (const step of [0, 2]) {
        const warnings: string[] = [];
        const axes = r.readLocalAxes("stage_0", { step, warningsOut: warnings });
        assert.deepEqual(Array.from(axes.elementIds), [1, 2, 3]);
        assert.deepEqual(zOf(axes.zRec), [0, 1, 0, 0, 1, 0, 0, 1, 0], `width ${w}, step ${step}: the stored step frame`);
        assert.deepEqual(axes.sources, ["step_local_axes", "step_local_axes", "step_local_axes"]);
        assert.deepEqual(warnings, []);
        const ls = r.readLineStationStep("stage_0", "N", step);
        assert.ok(ls.elementIndex.length > 0);
        for (let i = 0; i < ls.elementIndex.length; i++) assert.deepEqual(zOf(ls.localAxesZRec!.subarray(i * 3, i * 3 + 3)), [0, 1, 0]);
        assert.ok(ls.localAxesSources!.every((s) => s === "step_local_axes"));
      }
      assert.deepEqual(zOf(r.readLocalAxes("stage_0").zRec), PORTAL_MODEL_Z, "a step-less read keeps the MODEL frame");
    });
  }
  // #2451's full layout: the class bucket with its STEP and TIME axes reads the same frames.
  const axed = withStepLa((la) => {
    stepBucket(la, "74-ForceBeamColumn3d[1000:1:0]", [1, 2, 3], [3, 3, 4]);
    stepAxes(la, "74-ForceBeamColumn3d[1000:1:0]", 3, 3);
  });
  withFile(axed, (r) => {
    for (const step of [0, 1, 2]) assert.deepEqual(zOf(r.readLocalAxes("stage_0", { step }).zRec), [0, 1, 0, 0, 1, 0, 0, 1, 0]);
  });
  // Empty ID beside empty DATA holds no frame for anyone: the step reads the MODEL frames, silently.
  const empty = withStepLa((la) => stepBucket(la, "74-ForceBeamColumn3d[1000:1:0]", [], [3, 0, 4]));
  withFile(empty, (r) => assert.deepEqual(zOf(r.readLocalAxes("stage_0", { step: 1 }).zRec), PORTAL_MODEL_Z));
  // The unedited fixture has no step bucket: a step read is the MODEL frame.
  withFile(PORTAL3D, (r) => assert.deepEqual(zOf(r.readLocalAxes("stage_0", { step: 1 }).zRec), PORTAL_MODEL_Z));
});

// Each malformed bucket refuses the step read and the line-station step read by name: the file, the bucket and the step.
{
  const B = "74-ForceBeamColumn3d[1000:1:0]";
  const cases: [string, (la: h5wasm.Group) => void, string, string][] = [
    ["fewer rows than ids", (la) => stepBucket(la, B, [1, 2, 3], [3, 2, 4]), PORTAL_BUCKET, "has DATA holding 2 row(s) per step for the 3 id(s) of its ID"],
    ["more rows than ids", (la) => stepBucket(la, B, [1, 2], [3, 3, 4]), PORTAL_BUCKET, "has DATA holding 3 row(s) per step for the 2 id(s) of its ID"],
    ["an empty ID beside rows", (la) => stepBucket(la, B, [], [3, 3, 4]), PORTAL_BUCKET, "has an empty ID, but its DATA holds 3 row(s) per step"],
    ["rows 5 wide", (la) => stepBucket(la, B, [1, 2, 3], [3, 3, 5]), PORTAL_BUCKET, "has DATA rows 5 wide, not 3 (the local z axis), 4 (a quaternion) or 9 (a rotation matrix)"],
    ["rows 2 wide", (la) => stepBucket(la, B, [1, 2, 3], [3, 3, 2]), PORTAL_BUCKET, "has DATA rows 2 wide"],
    ["rows 6 wide", (la) => stepBucket(la, B, [1, 2, 3], [3, 3, 6]), PORTAL_BUCKET, "has DATA rows 6 wide"],
    ["a step count that is not the stage's", (la) => stepBucket(la, B, [1, 2, 3], [2, 3, 4]), PORTAL_BUCKET, "has DATA for 2 step(s), but the stage has 3"],
    ["a DATA that is not 3-D", (la) => stepBucket(la, B, [1, 2, 3], [3, 12]), PORTAL_BUCKET, "has DATA of shape (3, 12), not (steps, elements, components)"],
    ["an ID and no DATA", (la) => stepBucket(la, B, [1, 2, 3], null), PORTAL_BUCKET, "holds an ID but no DATA"],
    ["a DATA and no ID", (la) => stepBucket(la, B, null, [3, 3, 4]), PORTAL_BUCKET, "holds a DATA but no ID"],
    // #2451: nothing on LOCAL_AXES itself; the flat form and §5's form are named.
    ["a flat DATA and no ID", (la) => la.create_dataset({ name: "DATA", data: quarterTurns([3, 3, 4]), shape: [3, 3, 4] }), STEP_LA, "holds DATA on itself (a flat layout this reader does not take; a step bucket is one <classTag>-<ClassName> group"],
    ["a flat ID and DATA", (la) => { la.create_dataset({ name: "ID", data: Int32Array.from([1, 2, 3]), shape: [3] }); la.create_dataset({ name: "DATA", data: quarterTurns([3, 3, 4]), shape: [3, 3, 4] }); }, STEP_LA, "holds DATA, ID on itself (a flat layout this reader does not take; a step bucket is"],
    ["schema §5's ID and DATA/STEP_<k> on LOCAL_AXES itself", (la) => { la.create_dataset({ name: "ID", data: Int32Array.from([1, 2, 3]), shape: [3] }); schema5Data(la, 3); }, STEP_LA, "holds DATA, ID on itself (the per-step DATA/STEP_<k> form schema §5 draws, which §7.0's chunked DATA superseded; a step bucket is"],
    ["a STEP on LOCAL_AXES itself beside a good bucket", (la) => { stepBucket(la, B, [1, 2, 3], [3, 3, 4]); la.create_dataset({ name: "STEP", data: Int32Array.from([0, 1, 2]), shape: [3] }); }, STEP_LA, "holds STEP on itself (a flat layout this reader does not take"],
    ["a STEP of 2 values", (la) => { stepBucket(la, B, [1, 2, 3], [3, 3, 4]); stepAxes(la, B, 2, null); }, PORTAL_BUCKET, "has STEP of shape (2), not (3), one value for each of its DATA's 3 step(s)"],
    ["a TIME of 4 values", (la) => { stepBucket(la, B, [1, 2, 3], [3, 3, 4]); stepAxes(la, B, 3, 4); }, PORTAL_BUCKET, "has TIME of shape (4), not (3), one value for each of its DATA's 3 step(s)"],
    ["a STEP of shape (3, 1)", (la) => { stepBucket(la, B, [1, 2, 3], [3, 3, 4]); (la.get(B) as h5wasm.Group).create_dataset({ name: "STEP", data: Int32Array.from([0, 1, 2]), shape: [3, 1] }); }, PORTAL_BUCKET, "has STEP of shape (3, 1), not (3)"],
    ["a TIME on LOCAL_AXES itself beside a good bucket", (la) => { stepBucket(la, B, [1, 2, 3], [3, 3, 4]); la.create_dataset({ name: "TIME", data: Float64Array.from([1, 2, 3]), shape: [3] }); }, STEP_LA, "holds TIME on itself (a flat layout this reader does not take"],
    ["§5's STEP_<k> datasets on LOCAL_AXES itself", (la) => { for (let k = 0; k < 3; k++) la.create_dataset({ name: `STEP_${k}`, data: quarterTurns([3, 4]), shape: [3, 4] }); }, STEP_LA, "holds STEP_0, STEP_1, STEP_2 on itself (the per-step DATA/STEP_<k> form schema §5 draws"],
    ["a FRAME on LOCAL_AXES itself", (la) => la.create_dataset({ name: "FRAME", data: quarterTurns([3, 4]), shape: [3, 4] }), STEP_LA, "holds FRAME on itself (a flat layout this reader does not take"],
    // The open-time id census does not count the flat ID (#2451 review): the file opens, and the step read names the layout.
    ["a flat ID and DATA beside a class bucket of the same ids", (la) => { stepBucket(la, B, [1, 2, 3], [3, 3, 4]); la.create_dataset({ name: "ID", data: Int32Array.from([1, 2, 3]), shape: [3] }); la.create_dataset({ name: "DATA", data: quarterTurns([3, 3, 4]), shape: [3, 3, 4] }); }, STEP_LA, "holds DATA, ID on itself (a flat layout this reader does not take"],
    ["a TIME that is a group", (la) => { stepBucket(la, B, [1, 2, 3], [3, 3, 4]); (la.get(B) as h5wasm.Group).create_group("TIME"); }, PORTAL_BUCKET, "holds a TIME that is not a dataset (a step bucket is"],
    ["an ID that is a group", (la) => { stepBucket(la, B, null, [3, 3, 4]); (la.get(B) as h5wasm.Group).create_group("ID"); }, PORTAL_BUCKET, "holds an ID that is not a dataset"],
    // §5's DATA as a group of per-step datasets, in a class bucket, is named as §5's form (#2451).
    ["a DATA that is a group of STEP_<k>", (la) => { stepBucket(la, B, [1, 2, 3], null); schema5Data(la.get(B) as h5wasm.Group, 3); }, PORTAL_BUCKET, "holds a DATA group, not a DATA dataset (the per-step DATA/STEP_<k> form schema §5 draws, which §7.0's chunked DATA superseded; a step bucket is"],
    ["neither an ID nor a DATA", (la) => { stepBucket(la, B, [1, 2, 3], [3, 3, 4]); la.create_group("COLUMN_MAP"); }, `${STEP_LA}/COLUMN_MAP`, "holds neither an ID nor a DATA (a step bucket is"],
  ];
  for (const [label, edit, at, what] of cases) {
    test(`#2349: a step LOCAL_AXES bucket with ${label} refuses the step read and the line-station step read by name`, () => {
      const p = withStepLa(edit);
      withFile(p, (r) => {
        for (const step of [0, 2]) {
          const named = new RegExp(`^${escapedRe(p)}: ${escapedRe(at)} ${escapedRe(what)}.*; a step's frame is read only as stored, .*so the local axes at step ${step} are not read$`);
          refusesStep(() => r.readLocalAxes("stage_0", { step }), named);
          refusesStep(() => r.readLocalAxes("stage_0", { step, elementIds: [1] }), named);
          refusesStep(() => r.readLineStationStep("stage_0", "N", step), named);
        }
        // A step-less read does not read the step buckets: the MODEL frames, as before.
        assert.deepEqual(zOf(r.readLocalAxes("stage_0").zRec), PORTAL_MODEL_Z, label);
      });
    });
  }
}

// A bucket of the right shape can still hold a row that is not a frame: an all-zero
// quaternion (HDF5's fill value for an unwritten chunk) or a NaN z. resolveLocalAxes
// keeps the last row that decodes, so that element took the MODEL frame. Here element 2
// at step 1 holds the bad row; steps 0 and 2 read the stored quarter turn.
for (const [label, w, bad] of [["an all-zero quaternion", 4, [0, 0, 0, 0]], ["a NaN z", 3, [Number.NaN, 1, 0]]] as const) {
  test(`#2349: a step LOCAL_AXES row holding ${label} refuses that step by name, naming the element and the row`, () => {
    const p = withStepLa((la) => {
      const b = la.create_group("74-ForceBeamColumn3d[1000:1:0]");
      b.create_dataset({ name: "ID", data: Int32Array.from([1, 2, 3]), shape: [3] });
      const data = quarterTurns([3, 3, w]);
      data.set(bad, (1 * 3 + 1) * w);
      b.create_dataset({ name: "DATA", data, shape: [3, 3, w] });
    });
    withFile(p, (r) => {
      const named = new RegExp(`^${escapedRe(p)}: ${escapedRe(PORTAL_BUCKET)} holds at step 1 a DATA row that is not a frame \\(element 2 at row 1: \\[${escapedRe(bad.join(", "))}\\]\\); .*the local axes at step 1 are not read$`);
      refusesStep(() => r.readLocalAxes("stage_0", { step: 1 }), named);
      refusesStep(() => r.readLocalAxes("stage_0", { step: 1, elementIds: [1] }), named);
      refusesStep(() => r.readLineStationStep("stage_0", "N", 1), named);
      for (const step of [0, 2]) assert.deepEqual(zOf(r.readLocalAxes("stage_0", { step }).zRec), [0, 1, 0, 0, 1, 0, 0, 1, 0]);
    });
  });
}

test("#2349: readLocalAxes refuses a step that is not an integer inside the stage, with or without a step bucket", () => {
  const p = withStepLa((la) => stepBucket(la, "74-ForceBeamColumn3d[1000:1:0]", [1, 2, 3], [3, 3, 4]));
  for (const path of [p, PORTAL3D]) {
    withFile(path, (r) => {
      for (const step of [-1, 3, 0.5, Number.NaN]) {
        assert.throws(
          () => r.readLocalAxes("stage_0", { step }),
          (e: unknown) => e instanceof LadrunoError && e.kind === "argument" && new RegExp(`^step ${step} is outside stage stage_0 \\(0\\.\\.2\\)$`).test(e.message),
          `step ${step}`,
        );
      }
      for (const step of [0, 1, 2]) assert.equal(r.readLocalAxes("stage_0", { step }).elementIds.length, 3);
    });
  }
});

test("F2/F3/F4/F6: sectionServed scoping, whole-element GAUSS_ID validation (1-based, out-of-bounds, negative), 2D section alias gating on 3D, and LOCAL_AXES shape guard", () => {
  const timeArr = new Float64Array([0.25, 0.5, 0.75, 1.0]);
  const stepArr = new Int32Array([0, 1, 2, 3]);

  // 1. F2 + F4: 3-D file with `section.deformation` (LEVELS=2, eps/kappaZ) + 2-D `localForce` (V_1/M_1)
  //    + `section.force` with 2-D shorthand `M,V,P` on a 3-D model:
  //    - 2-D shorthand `M`, `V` in `section.force` must NOT alias to `Mz`, `Vy` on `ndm === 3` (F4)
  //    - `section.deformation` (or `section.force` serving `P -> N`) must NOT mark `Mz` as sectionServed,
  //      so reading `Mz` must still trigger the 2-D `localForce` layout error gate (F2)!
  const pF2F4 = edited(TRUSS, (f) => {
    const info = f.get("INFO") as h5wasm.Group;
    setAttr(info, "SPATIAL_DIM", 3);
    const elems = f.get("MODEL_STAGE[1]/RESULTS/ON_ELEMENTS") as h5wasm.Group;

    // 2D localForce on a 3D model (invalid for element 1)
    const lf = elems.create_group("localForce");
    const lfBlock = lf.create_group("10-ElasticBeam2d[0]");
    lfBlock.create_dataset({ name: "ID", data: new Int32Array([1]), shape: [1] });
    lfBlock.create_dataset({ name: "TIME", data: timeArr });
    lfBlock.create_dataset({ name: "STEP", data: stepArr });
    lfBlock.create_dataset({ name: "DATA", data: new Float64Array(4 * 1 * 6), shape: [4, 1, 6] });
    const lfMap = lfBlock.create_group("COLUMN_MAP");
    lfMap.create_attribute("COMP_NAMES", "N_1,V_1,M_1,N_2,V_2,M_2");
    lfMap.create_dataset({ name: "LEVELS", data: new Int32Array([0]), shape: [1] });
    lfMap.create_dataset({ name: "GAUSS_ID", data: new Int32Array([-1]), shape: [1] });

    // section.deformation with 3D-valid eps,kappaZ and 2D-only gamma,alpha,kappa
    const sd = elems.create_group("section.deformation");
    const sdBlock = sd.create_group("20-ForceBeamColumn3d[0]");
    sdBlock.create_dataset({ name: "ID", data: new Int32Array([1]), shape: [1] });
    sdBlock.create_dataset({ name: "TIME", data: timeArr });
    sdBlock.create_dataset({ name: "STEP", data: stepArr });
    sdBlock.create_dataset({ name: "DATA", data: new Float64Array(4 * 1 * 4), shape: [4, 1, 4] });
    const sdMap = sdBlock.create_group("COLUMN_MAP");
    sdMap.create_attribute("COMP_NAMES", "eps,gamma,alpha,kappa");
    sdMap.create_dataset({ name: "LEVELS", data: new Int32Array([2]), shape: [1] });
    sdMap.create_dataset({ name: "GAUSS_ID", data: new Int32Array([0]), shape: [1] });

    // section.force with P and 2D-only V, M on a 3D model
    const sf = elems.create_group("section.force");
    const sfBlock = sf.create_group("20-ForceBeamColumn3d[0]");
    sfBlock.create_dataset({ name: "ID", data: new Int32Array([1]), shape: [1] });
    sfBlock.create_dataset({ name: "TIME", data: timeArr });
    sfBlock.create_dataset({ name: "STEP", data: stepArr });
    sfBlock.create_dataset({ name: "DATA", data: new Float64Array(4 * 1 * 3).fill(42), shape: [4, 1, 3] });
    const sfMap = sfBlock.create_group("COLUMN_MAP");
    sfMap.create_attribute("COMP_NAMES", "P,V,M");
    sfMap.create_dataset({ name: "LEVELS", data: new Int32Array([2]), shape: [1] });
    sfMap.create_dataset({ name: "GAUSS_ID", data: new Int32Array([0]), shape: [1] });
  });

  withFile(pF2F4, (r) => {
    // F4: On a 3-D model, 2-D shorthand aliases V, M, gamma, alpha, kappa are NOT exposed; only N (from P) and eps are available.
    const warnings: string[] = [];
    assert.deepEqual(r.availableLineStations("stage_0", warnings), ["N", "eps"]);
    // N is served by section.force (P -> N) for element 1 (42) and basicForce for element 2 (2.5).
    const nStep = r.readLineStationStep("stage_0", "N", 0);
    assert.deepEqual(Array.from(nStep.values), [42, 2.5]);
    // F2: Mz is NOT served by section.force (since M is refused on 3-D) nor by section.deformation,
    // so reading Mz must throw the 2-D localForce layout error instead of being suppressed by sectionServed!
    assert.throws(
      () => r.readLineStations("stage_0", "Mz"),
      (e: unknown) => e instanceof LadrunoError && e.kind === "layout" && /2-D names/.test(e.message),
    );
  });

  // 2. F3 + F6: 1-based GAUSS_ID [1, 2, 3], partially out-of-bounds GAUSS_ID [0, 1, 99],
  //    multiple negative GAUSS_ID [-1, -1, -1], and malformed LOCAL_AXES shape
  const pF3F6 = edited(TRUSS, (f) => {
    const stage = f.get("MODEL_STAGE[1]") as h5wasm.Group;
    const elems = stage.get("RESULTS/ON_ELEMENTS") as h5wasm.Group;
    const modelElements = stage.get("MODEL/ELEMENTS") as h5wasm.Group;

    // Element 1: 1-based GAUSS_ID = [1, 2, 3] with 3-row GP_PARAM = [-0.7746, 0, 0.7746]
    const sf = elems.create_group("section.force");
    const b1 = sf.create_group("20-ForceBeamColumn2d[0]");
    b1.create_dataset({ name: "ID", data: new Int32Array([1]), shape: [1] });
    b1.create_dataset({ name: "TIME", data: timeArr });
    b1.create_dataset({ name: "STEP", data: stepArr });
    b1.create_dataset({ name: "DATA", data: new Float64Array(4 * 1 * 3).fill(10), shape: [4, 1, 3] });
    const m1 = b1.create_group("COLUMN_MAP");
    m1.create_attribute("COMP_NAMES", "V\nV\nV");
    m1.create_dataset({ name: "LEVELS", data: new Int32Array([2, 2, 2]), shape: [3] });
    m1.create_dataset({ name: "GAUSS_ID", data: new Int32Array([1, 2, 3]), shape: [3] });
    const fbcModel1 = modelElements.create_group("20-ForceBeamColumn2d[0]");
    fbcModel1.create_attribute("PARAM_DOMAIN", "[-1,1]");
    fbcModel1.create_group("QUADRATURE").create_dataset({
      name: "GP_PARAM",
      data: new Float64Array([-0.7746, 0.0, 0.7746]),
      shape: [3, 1],
    });

    // Element 2: out-of-bounds GAUSS_ID = [0, 1, 99] with 3-row GP_PARAM = [-0.7746, 0, 0.7746] -> whole-element fallback [-1, 0, 1]
    const b2 = sf.create_group("21-DispBeamColumn2d[0]");
    b2.create_dataset({ name: "ID", data: new Int32Array([2]), shape: [1] });
    b2.create_dataset({ name: "TIME", data: timeArr });
    b2.create_dataset({ name: "STEP", data: stepArr });
    b2.create_dataset({ name: "DATA", data: new Float64Array(4 * 1 * 3).fill(20), shape: [4, 1, 3] });
    const m2 = b2.create_group("COLUMN_MAP");
    m2.create_attribute("COMP_NAMES", "M\nM\nM");
    m2.create_dataset({ name: "LEVELS", data: new Int32Array([2, 2, 2]), shape: [3] });
    m2.create_dataset({ name: "GAUSS_ID", data: new Int32Array([0, 1, 99]), shape: [3] });
    const fbcModel2 = modelElements.create_group("21-DispBeamColumn2d[0]");
    fbcModel2.create_attribute("PARAM_DOMAIN", "[-1,1]");
    fbcModel2.create_group("QUADRATURE").create_dataset({
      name: "GP_PARAM",
      data: new Float64Array([-0.7746, 0.0, 0.7746]),
      shape: [3, 1],
    });

    // Element 3: multiple single-GP blocks with GAUSS_ID = [-1, -1, -1] AND a 5-point QUADRATURE/GP_PARAM
    // (must not collide on key -1, and must NOT falsely treat [-1, -1, -1] as 0-based [0, 1, 2] into GP_PARAM!)
    const sd = elems.create_group("section.deformation");
    const b3 = sd.create_group("22-ElasticBeam2d[0]");
    b3.create_dataset({ name: "ID", data: new Int32Array([3]), shape: [1] });
    b3.create_dataset({ name: "TIME", data: timeArr });
    b3.create_dataset({ name: "STEP", data: stepArr });
    const d3 = new Float64Array(4 * 1 * 3);
    for (let k = 0; k < 4; k++) d3.set([1, 2, 3], k * 3);
    b3.create_dataset({ name: "DATA", data: d3, shape: [4, 1, 3] });
    const m3 = b3.create_group("COLUMN_MAP");
    m3.create_attribute("COMP_NAMES", "kappa\nkappa\nkappa");
    m3.create_dataset({ name: "LEVELS", data: new Int32Array([2, 2, 2]), shape: [3] });
    m3.create_dataset({ name: "GAUSS_ID", data: new Int32Array([-1, -1, -1]), shape: [3] });
    const fbcModel3 = modelElements.create_group("22-ElasticBeam2d[0]");
    fbcModel3.create_attribute("PARAM_DOMAIN", "[-1,1]");
    fbcModel3.create_group("QUADRATURE").create_dataset({
      name: "GP_PARAM",
      data: new Float64Array([-0.90618, -0.538469, 0.0, 0.538469, 0.90618]),
      shape: [5, 1],
    });

    // F6: Malformed MODEL/LOCAL_AXES with ID length 2 and FRAME length 5 (not divisible by 2)
    const la = (stage.get("MODEL") as h5wasm.Group).create_group("LOCAL_AXES");
    const badSub = la.create_group("BadBeam");
    badSub.create_dataset({ name: "ID", data: new Int32Array([1, 2]), shape: [2] });
    badSub.create_dataset({ name: "FRAME", data: new Float64Array([1, 0, 0, 0, 1]), shape: [5] });
  });

  withFile(pF3F6, (r) => {
    // 1-based GAUSS_ID [1, 2, 3] maps to GP_PARAM [-0.7746, 0, 0.7746]
    const vy = r.readLineStationStep("stage_0", "Vy", 0);
    assert.deepEqual(
      Array.from(vy.stationNaturalCoord).map((v) => +v.toFixed(4)),
      [-0.7746, 0, 0.7746],
    );
    // Out-of-bounds GAUSS_ID [0, 1, 99] falls back to [-1, 0, 1] for the ENTIRE element (never mixing [-0.7746, 0, 1])
    const mz = r.readLineStationStep("stage_0", "Mz", 0);
    assert.deepEqual(Array.from(mz.stationNaturalCoord), [-1, 0, 1]);
    // GAUSS_ID [-1, -1, -1] keeps all 3 stations in block order with values [1, 2, 3] at [-1, 0, 1], ignoring the 5-row GP_PARAM
    const kz = r.readLineStationStep("stage_0", "kappaZ", 0);
    assert.equal(kz.values.length, 3);
    assert.deepEqual(Array.from(kz.stationNaturalCoord), [-1, 0, 1]);
    assert.deepEqual(Array.from(kz.values), [1, 2, 3]);
    // Malformed MODEL/LOCAL_AXES is not read, and says so by name (#2336)
    const warnings: string[] = [];
    const axes = r.readLocalAxes("stage_0", { warningsOut: warnings });
    assert.equal(axes.elementIds.length, 0);
    assert.equal(warnings.length, 1);
    assert.match(warnings[0]!, /\/MODEL\/LOCAL_AXES\/BadBeam\/FRAME holds 5 value\(s\), not one whole row for each of the 2 id\(s\) of \S+\/BadBeam\/ID; its frames are not read/);
  });
});

test("#2187: COMP_NAMES has one rule for line stations and Gauss points: an empty label refuses the bucket, never dropped", () => {
  const withNames = (names: string) =>
    edited(TRUSS, (f) => {
      const lf = (f.get("MODEL_STAGE[1]/RESULTS/ON_ELEMENTS") as h5wasm.Group).create_group("localForce");
      const b = lf.create_group("10-ElasticBeam2d[0]");
      b.create_dataset({ name: "ID", data: new Int32Array([1]), shape: [1] });
      b.create_dataset({ name: "TIME", data: new Float64Array([0.25, 0.5, 0.75, 1.0]) });
      b.create_dataset({ name: "STEP", data: new Int32Array([0, 1, 2, 3]) });
      b.create_dataset({ name: "DATA", data: new Float64Array(4 * 6), shape: [4, 1, 6] });
      const cm = b.create_group("COLUMN_MAP");
      cm.create_attribute("COMP_NAMES", names);
      cm.create_dataset({ name: "LEVELS", data: new Int32Array([0]), shape: [1] });
      cm.create_dataset({ name: "GAUSS_ID", data: new Int32Array([-1]), shape: [1] });
    });
  withFile(withNames("N_1,V_1,M_1,N_2,V_2,M_2"), (r) => {
    const warnings: string[] = [];
    r.availableLineStations("stage_0", warnings);
    assert.deepEqual(warnings, []);
  });
  // Before #2187 the line-station parser dropped the trailing empty label and read the bucket.
  withFile(withNames("N_1,V_1,M_1,N_2,V_2,M_2,"), (r) => {
    const warnings: string[] = [];
    r.availableLineStations("stage_0", warnings);
    assert.match(warnings.join("\n"), /localForce bucket "10-ElasticBeam2d\[0\]" .* is unreadable: .*COMP_NAMES line "N_1,V_1,M_1,N_2,V_2,M_2," has an empty label/);
  });
});

// -- INFO@SPATIAL_DIM (#2205) ---------------------------------------------------

test("#2205: INFO@SPATIAL_DIM outside an integral 1, 2 or 3 is refused by name, as Python's SpatialDimInvalid; 1, 2, 3 read; absent infers", () => {
  type AttrData = Parameters<h5wasm.Group["create_attribute"]>[1];
  const withDim = (data: AttrData | null, shape: number[] | null = null) =>
    edited(TRUSS, (f) => {
      const info = f.get("INFO") as h5wasm.Group;
      if (Object.keys(info.attrs).includes("SPATIAL_DIM")) info.delete_attribute("SPATIAL_DIM");
      if (data !== null) info.create_attribute("SPATIAL_DIM", data, shape);
    });
  const escaped = (s: string) => s.replace(/[\\^$.*+?()[\]{}|]/g, "\\$&");
  // Python's SpatialDimInvalid cases (#2174, tests/results/readers/test_ladruno_reader.py
  // _SPATIAL_DIM_TABLE): 7, 0, -1, 2.9 (no truncation), 'abc', two values [3, 2].
  const refused: [AttrData, number[] | null, string][] = [
    [new Int32Array([7]), [1], "7"],
    [new Int32Array([0]), [1], "0"],
    [new Int32Array([-1]), [1], "-1"],
    [new Float64Array([2.9]), [1], "2.9"],
    ["abc", null, '"abc"'],
    [new Int32Array([3, 2]), [2], "[3, 2]"],
    // float() skips no U+FEFF (JS trim() does) and no U+001C; Python reads "２", the viewer refuses non-ASCII digits.
    ["\ufeff2", null, '"\ufeff2"'],
    ["\x1c2", null, '"\\u001c2"'],
    ["\uff12", null, '"\uff12"'],
  ];
  for (const [data, shape, shown] of refused) {
    const p = withDim(data, shape);
    refuses(p, "layout", new RegExp(`^${escaped(p)}: INFO@SPATIAL_DIM is ${escaped(shown)}; the spatial dimension must be an integral 1, 2 or 3$`));
  }
  // Python reads float(value) in {1, 2, 3}: an integer of any width, 2.0, a numeric string.
  const read: [AttrData, number[] | null, number][] = [
    [new Int32Array([1]), [1], 1],
    [new Int32Array([2]), [1], 2],
    [new Int32Array([3]), null, 3],
    [new BigInt64Array([3n]), [1], 3],
    [new Float64Array([2.0]), [1], 2],
    ["2", null, 2],
    [" 2 ", null, 2],
    // float() skips U+0085 and U+3000 (JS trim() skips no U+0085).
    ["\x852\x85", null, 2],
    ["\u30002", null, 2],
  ];
  for (const [data, shape, dim] of read) {
    withFile(withDim(data, shape), (r) => {
      assert.equal(r.index.spatialDim, dim);
      assert.equal(r.inferSpatialDim(), dim);
    });
  }
  // Absent, or present with no value: unknown in the index, then inferred from
  // MODEL/NODES/COORDINATES (the truss is 2-D), as Python falls through.
  for (const p of [withDim(null), withDim(new Int32Array([]), [0])]) {
    withFile(p, (r) => {
      assert.equal(r.index.spatialDim, null);
      assert.equal(r.inferSpatialDim(), 2);
    });
  }
});

// -- one step, one hyperslab per DATA (#2202) ------------------------------------
//
// Oracle: the per-component read readNodalStep made before #2202, kept here as a
// test-only reference. It opens the file on its own handle and slices one column
// per component; the reader's slab read must return the same bits.

/** Before #2202: `[step, :, col]` of the component's DATA (a mode's `[:, col]`), one slice per component. */
function perComponentStep(f: h5wasm.File, r: LadrunoFile, stageId: string, comp: string, step: number): Float64Array {
  return perComponentRows(f, r, stageId, comp, step, step + 1);
}

/** Before #2202 and #2270: `[k0:k1, :, col]` of the component's DATA (a mode's `[:, col]`), one slice per component. */
function perComponentRows(f: h5wasm.File, r: LadrunoFile, stageId: string, comp: string, k0: number, k1: number): Float64Array {
  const s = r.stage(stageId);
  const result = comp.slice(0, comp.lastIndexOf("/"));
  const col = s.nodes!.components.filter((c) => c.slice(0, c.lastIndexOf("/")) === result).indexOf(comp);
  assert.ok(col >= 0, `${comp} in ${stageId}`);
  const mode = r.mode(stageId);
  const ds = f.get(mode ? `${s.nodes!.path}/${result}/DATA/${mode.stepKey}/${mode.modeKey}` : `${s.nodes!.path}/${result}/DATA`) as h5wasm.Dataset;
  const v = mode ? ds.slice([[], [col, col + 1]]) : ds.slice([[k0, k1], [], [col, col + 1]]);
  if (v instanceof Float32Array) return Float64Array.from(v);
  assert.ok(v instanceof Float64Array, `${ds.path}: ${Object.prototype.toString.call(v)}`);
  return v;
}

function sameBits(a: Float64Array, b: Float64Array): boolean {
  return Buffer.from(a.buffer, a.byteOffset, a.byteLength).equals(Buffer.from(b.buffer, b.byteOffset, b.byteLength));
}

/** Every component of every stage at every step, read together in three selections and one twice, against the reference. */
function slabMatchesPerComponent(path: string): number {
  const r = openLadruno(H5, path, { part: /\.part-\d+\.ladruno$/.test(path) });
  const f = new h5wasm.File(path, "r");
  let checked = 0;
  try {
    for (const s of r.index.stages) {
      const comps = s.nodes?.components ?? [];
      if (comps.length === 0) continue;
      for (let k = 0; k < s.nSteps; k++) {
        const want = comps.map((c) => perComponentStep(f, r, s.id, c, k));
        // all of them, backwards, and all but the first (a slab that starts past column 0)
        for (const order of [comps, [...comps].reverse(), comps.slice(1)]) {
          const got = r.readNodalStep(s.id, order, k);
          order.forEach((c, i) => {
            assert.ok(sameBits(got[i]!, want[comps.indexOf(c)]!), `${path} ${s.id} step ${k} ${c}`);
            checked++;
          });
        }
        const twice = r.readNodalStep(s.id, [comps[0]!, comps[0]!], k);
        assert.notEqual(twice[0], twice[1], "a component asked for twice gets its own array");
        assert.ok(sameBits(twice[0]!, want[0]!) && sameBits(twice[1]!, want[0]!));
      }
    }
  } finally {
    f.close();
    r.close();
  }
  return checked;
}

/** The ranges a stage's history scan can ask for: the whole history, each single step, and an inner range. */
function rangesOf(nSteps: number): [number, number][] {
  const out: [number, number][] = [[0, nSteps]];
  for (let k = 0; k < nSteps; k++) out.push([k, k + 1]);
  if (nSteps >= 3) out.push([1, nSteps - 1]);
  return out;
}

/** readNodalRows over every range of every stage, in three selections and one twice, against the one-column reference (#2270). */
function rowsMatchPerComponent(path: string): number {
  const r = openLadruno(H5, path, { part: /\.part-\d+\.ladruno$/.test(path) });
  const f = new h5wasm.File(path, "r");
  let checked = 0;
  try {
    for (const s of r.index.stages) {
      const comps = s.nodes?.components ?? [];
      if (comps.length === 0) continue;
      for (const [k0, k1] of rangesOf(s.nSteps)) {
        const want = comps.map((c) => perComponentRows(f, r, s.id, c, k0, k1));
        for (const order of [comps, [...comps].reverse(), comps.slice(1)]) {
          const got = r.readNodalRows(s.id, order, k0, k1);
          order.forEach((c, i) => {
            assert.ok(sameBits(got[i]!, want[comps.indexOf(c)]!), `${path} ${s.id} steps ${k0}..${k1} ${c}`);
            checked++;
          });
        }
        const twice = r.readNodalRows(s.id, [comps[0]!, comps[0]!], k0, k1);
        assert.notEqual(twice[0], twice[1], "a component asked for twice gets its own array");
        assert.ok(sameBits(twice[0]!, want[0]!) && sameBits(twice[1]!, want[0]!));
      }
    }
  } finally {
    f.close();
    r.close();
  }
  return checked;
}

test("readNodalStep's slab read returns the per-component bits, for every component at every step of every committed .ladruno", () => {
  const dir = fileURLToPath(new URL("../../fixtures/", import.meta.url));
  const files = readdirSync(dir).filter((n) => n.endsWith(".ladruno")).sort();
  assert.ok(files.length >= 10, `committed .ladruno fixtures: ${files.join(", ")}`);
  for (const name of files) assert.ok(slabMatchesPerComponent(join(dir, name)) > 0, `${name} has nodal results`);
});

test("one step of six components in two DATA is two hyperslabs, not six", () => {
  const proto = h5wasm.Dataset.prototype;
  const slice = proto.slice;
  const seen: string[] = [];
  proto.slice = function (this: h5wasm.Dataset, ranges: Parameters<typeof slice>[0]) {
    seen.push(`${this.path} ${JSON.stringify(ranges)}`);
    return slice.call(this, ranges);
  };
  try {
    withFile(fixture("ladruno_frame3d.ladruno"), (r) => {
      const comps = ["DISPLACEMENT/Ux", "DISPLACEMENT/Uy", "DISPLACEMENT/Uz", "ROTATION/Rx", "ROTATION/Ry", "ROTATION/Rz"];
      seen.length = 0;
      assert.equal(r.readNodalStep("stage_0", comps, 1).length, 6);
      assert.deepEqual(seen, [`${DISP}/DATA [[1,2],[],[0,3]]`, "/MODEL_STAGE[1]/RESULTS/ON_NODES/ROTATION/DATA [[1,2],[],[0,3]]"]);
      seen.length = 0;
      r.readNodalStep("stage_0", ["DISPLACEMENT/Uz", "DISPLACEMENT/Uy"], 2);
      assert.deepEqual(seen, [`${DISP}/DATA [[2,3],[],[1,3]]`]);
    });
  } finally {
    proto.slice = slice;
  }
});

test("readNodalRows' slab read returns the per-component bits, for every component over every range of every committed .ladruno (#2270)", () => {
  const dir = fileURLToPath(new URL("../../fixtures/", import.meta.url));
  const files = readdirSync(dir).filter((n) => n.endsWith(".ladruno")).sort();
  assert.ok(files.length >= 10, `committed .ladruno fixtures: ${files.join(", ")}`);
  for (const name of files) assert.ok(rowsMatchPerComponent(join(dir, name)) > 0, `${name} has nodal results`);
});

test("a range of steps of six components in two DATA is two hyperslabs, not six (#2270)", () => {
  const proto = h5wasm.Dataset.prototype;
  const slice = proto.slice;
  const seen: string[] = [];
  proto.slice = function (this: h5wasm.Dataset, ranges: Parameters<typeof slice>[0]) {
    seen.push(`${this.path} ${JSON.stringify(ranges)}`);
    return slice.call(this, ranges);
  };
  try {
    withFile(fixture("ladruno_frame3d.ladruno"), (r) => {
      const comps = ["DISPLACEMENT/Ux", "DISPLACEMENT/Uy", "DISPLACEMENT/Uz", "ROTATION/Rx", "ROTATION/Ry", "ROTATION/Rz"];
      const T = r.index.stages[0]!.nSteps;
      seen.length = 0;
      assert.equal(r.readNodalRows("stage_0", comps, 0, T).length, 6);
      assert.deepEqual(seen, [`${DISP}/DATA [[0,${T}],[],[0,3]]`, `/MODEL_STAGE[1]/RESULTS/ON_NODES/ROTATION/DATA [[0,${T}],[],[0,3]]`]);
      seen.length = 0;
      r.readNodalRows("stage_0", ["DISPLACEMENT/Uz", "DISPLACEMENT/Uy"], 1, 3);
      assert.deepEqual(seen, [`${DISP}/DATA [[1,3],[],[1,3]]`]);
    });
  } finally {
    proto.slice = slice;
  }
});

test("a float32 DATA widens to the per-component bits through the slab read", () => {
  const p = edited(TRUSS, (f) => {
    const g = f.create_group("MODEL_STAGE[1]/RESULTS/ON_NODES/VELOCITY");
    g.create_attribute("COMPONENTS", "Vx,Vy,Vz");
    g.create_dataset({ name: "ID", data: new Int32Array([1, 2, 3]), shape: [3, 1] });
    // values float32 rounds (i / 3), so a double rounding or a wrong column shows
    g.create_dataset({ name: "DATA", data: Float32Array.from({ length: 4 * 3 * 3 }, (_, i) => i / 3), shape: [4, 3, 3], dtype: "<f4" });
    g.create_dataset({ name: "TIME", data: new Float64Array([0.25, 0.5, 0.75, 1.0]) });
    g.create_dataset({ name: "STEP", data: new Int32Array([0, 1, 2, 3]) });
  });
  withFile(p, (r) => {
    assert.deepEqual(r.index.stages[0]!.nodes!.components, ["DISPLACEMENT/Ux", "DISPLACEMENT/Uy", "VELOCITY/Vx", "VELOCITY/Vy", "VELOCITY/Vz"]);
    const [vz, vx] = r.readNodalStep("stage_0", ["VELOCITY/Vz", "VELOCITY/Vx"], 1);
    assert.deepEqual(Array.from(vx!), [9, 12, 15].map((i) => Math.fround(i / 3)));
    assert.deepEqual(Array.from(vz!), [11, 14, 17].map((i) => Math.fround(i / 3)));
  });
  assert.equal(slabMatchesPerComponent(p), 4 * (5 + 5 + 4));
  // the whole history, four single steps and 1..3: six ranges
  assert.equal(rowsMatchPerComponent(p), 6 * (5 + 5 + 4));
});

test("readColumnsBySlab reads each dataset once, over the asked columns only, and refuses a slab that is not whole rows", () => {
  const calls: string[] = [];
  // three rows of columns c0..c1; value = 10 * row + col
  const read = (first: { path: string }, c0: number, c1: number) => {
    calls.push(`${first.path}[${c0}:${c1}]`);
    const out: number[] = [];
    for (let row = 0; row < 3; row++) for (let c = c0; c < c1; c++) out.push(10 * row + c);
    return Float64Array.from(out);
  };
  const err = (m: string) => new LadrunoError("layout", m);
  const got = readColumnsBySlab([{ path: "A", col: 3 }, { path: "B", col: 0 }, { path: "A", col: 1 }], read, err);
  assert.deepEqual(calls, ["A[1:4]", "B[0:1]"]);
  assert.deepEqual(got.map((v) => Array.from(v)), [[3, 13, 23], [0, 10, 20], [1, 11, 21]]);
  assert.throws(
    () => readColumnsBySlab([{ path: "A", col: 0 }, { path: "A", col: 1 }], () => new Float64Array(3), err),
    (e: unknown) => e instanceof LadrunoError && e.kind === "layout" && /A: a read of columns 0\.\.2 returned 3 values/.test(e.message),
  );
});

// -- #2472: section station xi honours PARAM_DOMAIN; the linspace fallback warns -------------
//
// A scratch truss copy gets one force-based beam's section.force bucket (element 1,
// three stations of N) and, unless `gp` is null, its MODEL/ELEMENTS group with a
// three-point Gauss-Legendre GP_PARAM (xi = -sqrt(3/5), 0, sqrt(3/5)).

const LEGENDRE_3 = [-Math.sqrt(3 / 5), 0, Math.sqrt(3 / 5)];

function sectionBeam(opts: { gp: number[] | null; domain?: string | null; fixedDomain?: boolean; gaussIds?: number[] }): string {
  return edited(TRUSS, (f) => {
    const stage = f.get("MODEL_STAGE[1]") as h5wasm.Group;
    const sf = (stage.get("RESULTS/ON_ELEMENTS") as h5wasm.Group).create_group("section.force");
    const b = sf.create_group("20-ForceBeamColumn2d[0]");
    b.create_dataset({ name: "ID", data: new Int32Array([1]), shape: [1] });
    b.create_dataset({ name: "TIME", data: new Float64Array([0.25, 0.5, 0.75, 1.0]) });
    b.create_dataset({ name: "STEP", data: new Int32Array([0, 1, 2, 3]) });
    const data = new Float64Array(4 * 3);
    for (let k = 0; k < 4; k++) data.set([1, 2, 3], k * 3);
    b.create_dataset({ name: "DATA", data, shape: [4, 1, 3] });
    const m = b.create_group("COLUMN_MAP");
    m.create_attribute("COMP_NAMES", "P\nP\nP");
    m.create_dataset({ name: "LEVELS", data: new Int32Array([2, 2, 2]), shape: [3] });
    m.create_dataset({ name: "GAUSS_ID", data: new Int32Array(opts.gaussIds ?? [0, 1, 2]), shape: [3] });
    if (opts.gp === null) return;
    const g = (stage.get("MODEL/ELEMENTS") as h5wasm.Group).create_group("20-ForceBeamColumn2d[0]");
    const domain = opts.domain === undefined ? "[-1,1]" : opts.domain;
    // `fixedDomain`: a fixed-length string of exactly these bytes, as the fork writes it.
    if (domain !== null && opts.fixedDomain) (g as unknown as { create_attribute(n: string, v: string, shape: null, dtype: string): void }).create_attribute("PARAM_DOMAIN", domain, null, `S${Buffer.byteLength(domain)}`);
    else if (domain !== null) g.create_attribute("PARAM_DOMAIN", domain);
    g.create_group("QUADRATURE").create_dataset({ name: "GP_PARAM", data: new Float64Array(opts.gp), shape: [opts.gp.length, 1] });
  });
}

const refusedByName = (pattern: RegExp) => (e: unknown) => e instanceof LadrunoError && e.kind === "layout" && pattern.test(e.message);

test("#2472: Legendre GP_PARAM with PARAM_DOMAIN [-1,1] places the section stations at its points, with no warning", () => {
  withFile(sectionBeam({ gp: LEGENDRE_3 }), (r) => {
    const openWarnings: string[] = [];
    assert.deepEqual(r.availableLineStations("stage_0", openWarnings), ["N"]);
    assert.deepEqual(openWarnings, []);
    const warnings: string[] = [];
    const slab = r.readLineStations("stage_0", "N", { elementIds: [1], warningsOut: warnings });
    assert.deepEqual(Array.from(slab.stationNaturalCoord), LEGENDRE_3);
    assert.deepEqual(Array.from(slab.values.subarray(0, 3)), [1, 2, 3]);
    assert.deepEqual(warnings, []);
  });
});

test("#2472: Legendre GP_PARAM without PARAM_DOMAIN is refused by name, never drawn evenly spaced", () => {
  withFile(sectionBeam({ gp: LEGENDRE_3, domain: null }), (r) => {
    const named = /MODEL\/ELEMENTS\/20-ForceBeamColumn2d\[0\] carries QUADRATURE\/GP_PARAM but no PARAM_DOMAIN attribute/;
    assert.throws(() => r.readLineStations("stage_0", "N"), refusedByName(named));
    assert.throws(() => r.readLineStationStep("stage_0", "N", 0), refusedByName(named));
    // At open the bucket is left out, and says why.
    const openWarnings: string[] = [];
    assert.deepEqual(r.availableLineStations("stage_0", openWarnings), ["N"]); // the truss's basicForce still serves N
    assert.equal(openWarnings.length, 1);
    assert.match(openWarnings[0]!, named);
    assert.match(openWarnings[0]!, /line stations of section bucket "20-ForceBeamColumn2d\[0\]" are left out/);
  });
});

test("#2472: a PARAM_DOMAIN a line station does not read ([0,1], bary, anything else) is refused by name", () => {
  for (const domain of ["[0,1]", "bary", "unit"]) {
    withFile(sectionBeam({ gp: [0.1, 0.5, 0.9], domain }), (r) => {
      const named = new RegExp(`20-ForceBeamColumn2d\\[0\\]: PARAM_DOMAIN ${escapedRe(JSON.stringify(domain))} is not one a line station reads`);
      assert.throws(() => r.readLineStations("stage_0", "N"), refusedByName(named), domain);
    });
  }
});

// #3272: the line-station read takes PARAM_DOMAIN by Python's `_basis_attr` rule, `.strip()`, as the element
// and layer reads do (reader/h5util.ts `paramDomain`). The verdicts are Python's for the same h5py-written
// values (the PR body holds the probe).
test("#3272: PARAM_DOMAIN with whitespace at either end, or NUL padding, places the stations as Python does; blank is refused quoted", () => {
  const read: [string, boolean][] = [["[-1,1] ", false], [" [-1,1]", false], ["[-1,1]\t\n", false], ["[-1,1]  ", true], ["[-1,1]\0\0", true]];
  for (const [domain, fixedDomain] of read) {
    withFile(sectionBeam({ gp: LEGENDRE_3, domain, fixedDomain }), (r) => {
      const warnings: string[] = [];
      const slab = r.readLineStations("stage_0", "N", { elementIds: [1], warningsOut: warnings });
      assert.deepEqual(Array.from(slab.stationNaturalCoord), LEGENDRE_3, JSON.stringify(domain));
      assert.deepEqual(warnings, [], JSON.stringify(domain));
    });
  }
  // Python reads "bary " as bary, "" and " \t " as "": domains a line station does not read, refused with the trimmed value.
  for (const [domain, python] of [["bary ", "bary"], ["", ""], [" \t ", ""]] as const) {
    withFile(sectionBeam({ gp: [0.1, 0.5, 0.9], domain }), (r) => {
      const named = new RegExp(`20-ForceBeamColumn2d\\[0\\]: PARAM_DOMAIN ${escapedRe(JSON.stringify(python))} is not one a line station reads`);
      assert.throws(() => r.readLineStations("stage_0", "N"), refusedByName(named), JSON.stringify(domain));
    });
  }
});

test("#2472: a GP_PARAM row that is not a finite xi in [-1, 1] is refused by name", () => {
  for (const [bad, shown] of [[1.5, "1.5"], [-1.000001, "-1.000001"], [Number.NaN, "NaN"], [Number.POSITIVE_INFINITY, "Infinity"]] as const) {
    withFile(sectionBeam({ gp: [-1, bad, 1] }), (r) => {
      const named = new RegExp(`QUADRATURE/GP_PARAM\\[1\\] = ${escapedRe(shown)} is not a natural coordinate on the beam`);
      assert.throws(() => r.readLineStations("stage_0", "N"), refusedByName(named), shown);
    });
  }
});

test("#2472: GAUSS_IDs that do not index GP_PARAM fall back to evenly spaced stations, and warn by name", () => {
  withFile(sectionBeam({ gp: LEGENDRE_3, gaussIds: [0, 1, 99] }), (r) => {
    const named = /section\.force bucket "20-ForceBeamColumn2d\[0\]": its GAUSS_IDs \[0, 1, 99\] do not index the 3 row\(s\) of \S+\/QUADRATURE\/GP_PARAM, so its 3 section station\(s\) are drawn evenly spaced/;
    const warnings: string[] = [];
    const slab = r.readLineStations("stage_0", "N", { elementIds: [1], warningsOut: warnings });
    assert.deepEqual(Array.from(slab.stationNaturalCoord), [-1, 0, 1]);
    assert.equal(warnings.length, 1);
    assert.match(warnings[0]!, named);
    const openWarnings: string[] = [];
    r.availableLineStations("stage_0", openWarnings);
    assert.equal(openWarnings.length, 1);
    assert.match(openWarnings[0]!, named);
  });
});

test("#2472: GAUSS_IDs that repeat fall back to evenly spaced stations, and warn by name", () => {
  withFile(sectionBeam({ gp: LEGENDRE_3, gaussIds: [-1, -1, -1] }), (r) => {
    const warnings: string[] = [];
    const slab = r.readLineStations("stage_0", "N", { elementIds: [1], warningsOut: warnings });
    assert.deepEqual(Array.from(slab.stationNaturalCoord), [-1, 0, 1]);
    assert.equal(warnings.length, 1);
    assert.match(warnings[0]!, /section\.force bucket "20-ForceBeamColumn2d\[0\]": its GAUSS_IDs \[-1, -1, -1\] are not distinct non-negative integers, so its 3 section station\(s\) are drawn evenly spaced/);
  });
});

test("#2472: a section bucket whose element group has no GP_PARAM is drawn evenly spaced, and warns by name", () => {
  withFile(sectionBeam({ gp: null }), (r) => {
    const named = /section\.force bucket "20-ForceBeamColumn2d\[0\]": there is no QUADRATURE\/GP_PARAM on the "ForceBeamColumn2d" MODEL\/ELEMENTS group, so its 3 section station\(s\) are drawn evenly spaced/;
    const warnings: string[] = [];
    const slab = r.readLineStations("stage_0", "N", { elementIds: [1], warningsOut: warnings });
    assert.deepEqual(Array.from(slab.stationNaturalCoord), [-1, 0, 1]);
    assert.equal(warnings.length, 1);
    assert.match(warnings[0]!, named);
    const openWarnings: string[] = [];
    r.availableLineStations("stage_0", openWarnings);
    assert.equal(openWarnings.length, 1);
    assert.match(openWarnings[0]!, named);
  });
});

test("#2472: the committed beam fixtures read their stations from GP_PARAM, with no warning", () => {
  for (const [path, gp] of [[PORTAL3D, [-1, 0, 1]], [FRAME3D, [-1, 0, 1]]] as const) {
    withFile(path, (r) => {
      const openWarnings: string[] = [];
      const comps = r.availableLineStations("stage_0", openWarnings);
      assert.ok(comps.includes("N"), path);
      assert.deepEqual(openWarnings.filter((w) => /evenly spaced|PARAM_DOMAIN|GP_PARAM/.test(w)), [], path);
      const warnings: string[] = [];
      const slab = r.readLineStations("stage_0", "N", { elementIds: [1], warningsOut: warnings });
      assert.deepEqual(Array.from(slab.stationNaturalCoord), gp, path);
      assert.deepEqual(warnings.filter((w) => /evenly spaced|PARAM_DOMAIN|GP_PARAM/.test(w)), [], path);
    });
  }
});
