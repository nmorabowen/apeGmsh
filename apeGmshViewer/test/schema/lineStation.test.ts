// VR3-e (#3190): one copy of the line-station vocabulary answers for the reader
// and the state. Before, `normalizeLineStationComponent` and `quaternionToZRec`
// were defined twice (reader/ladruno.ts + reader/ladrunoLocalAxes.ts, and
// reader/results.ts) and `LINE_STATION_COMPONENTS` twice (reader/ladruno.ts and
// state/types/lineDiagram.ts). The table below is the closed-form answer; every
// old import path must hand back the same object as src/schema/lineStation.ts.

import { test } from "node:test";
import assert from "node:assert/strict";

import * as schema from "../../src/schema/lineStation.ts";
import * as ladruno from "../../src/reader/ladruno.ts";
import * as ladrunoLocalAxes from "../../src/reader/ladrunoLocalAxes.ts";
import * as readerResults from "../../src/reader/results.ts";
import * as stateLineDiagram from "../../src/state/lineDiagram.ts";
import * as stateTypes from "../../src/state/types.ts";

const CANONICAL = ["N", "Vy", "Vz", "T", "My", "Mz", "eps", "gammaY", "gammaZ", "theta", "kappaY", "kappaZ"] as const;

/** Every name the alias table knows, with its canonical component. */
const ALIASES: Readonly<Record<string, (typeof CANONICAL)[number]>> = {
  N: "N", axial_force: "N",
  Vy: "Vy", shear_y: "Vy",
  Vz: "Vz", shear_z: "Vz",
  T: "T", torsion: "T",
  My: "My", bending_moment_y: "My",
  Mz: "Mz", bending_moment_z: "Mz",
  eps: "eps", axial_strain: "eps",
  gammaY: "gammaY", shear_strain_y: "gammaY",
  gammaZ: "gammaZ", shear_strain_z: "gammaZ",
  theta: "theta", torsional_strain: "theta",
  kappaY: "kappaY", curvature_y: "kappaY",
  kappaZ: "kappaZ", curvature_z: "kappaZ",
};

test("LINE_STATION_COMPONENTS: the twelve canonical components in order, one array for the reader and the state", () => {
  assert.deepEqual([...schema.LINE_STATION_COMPONENTS], [...CANONICAL]);
  assert.equal(ladruno.LINE_STATION_COMPONENTS, schema.LINE_STATION_COMPONENTS);
  assert.equal(stateTypes.LINE_STATION_COMPONENTS, schema.LINE_STATION_COMPONENTS);
  assert.equal(stateLineDiagram.LINE_STATION_COMPONENTS, schema.LINE_STATION_COMPONENTS);
});

test("normalizeLineStationComponent: every alias, padded names, and unknown names; one function for every caller", () => {
  for (const f of [ladruno.normalizeLineStationComponent, readerResults.normalizeLineStationComponent, stateLineDiagram.normalizeLineStationComponent]) {
    assert.equal(f, schema.normalizeLineStationComponent);
  }
  const n = schema.normalizeLineStationComponent;
  for (const [raw, canon] of Object.entries(ALIASES)) {
    assert.equal(n(raw), canon, raw);
    assert.equal(n(`  ${raw}\t`), canon, `padded ${raw}`);
  }
  // Unknown: refused as null, never guessed (case matters, no near-miss).
  for (const raw of ["", " ", "mz", "MZ", "axial", "shear_force_y", "moment_z", "N_", "x"]) {
    assert.equal(n(raw), null, JSON.stringify(raw));
  }
});

test("normalizeLineStationComponent: every canonical name is its own alias in the table above", () => {
  // The ALIASES table is the golden for origin/main's answers (VR3-e); it must
  // carry each canonical name, so the loop above also checks canonical -> itself.
  for (const c of CANONICAL) assert.equal(ALIASES[c], c, c);
  assert.equal(Object.keys(ALIASES).length, 2 * CANONICAL.length);
});

test("normalizeLineStationComponent: an inherited key answers null, never a function or Object.prototype (#3198)", () => {
  const n = schema.normalizeLineStationComponent;
  // Every own name on Object.prototype ("constructor", "toString",
  // "hasOwnProperty", "__proto__", "valueOf", ...) is inherited by a plain-object
  // table; the four the card names are listed so the test cannot pass vacuously.
  const inherited = new Set(["constructor", "__proto__", "toString", "hasOwnProperty", ...Object.getOwnPropertyNames(Object.prototype)]);
  assert.ok(inherited.size >= 10, `only ${inherited.size} inherited names`);
  for (const raw of inherited) {
    assert.equal(n(raw), null, raw);
    assert.equal(n(` ${raw} `), null, `padded ${raw}`);
  }
});

test("quaternionToZRec: row 2 of R(q) for the identity, 180 degrees about each axis, a quarter turn, and non-unit q; NaN for a zero or non-finite q", () => {
  for (const f of [ladruno.quaternionToZRec, ladrunoLocalAxes.quaternionToZRec, readerResults.quaternionToZRec, stateLineDiagram.quaternionToZRec]) {
    assert.equal(f, schema.quaternionToZRec);
  }
  const q = schema.quaternionToZRec;
  const c = Math.SQRT1_2;
  const close = (got: readonly number[], want: readonly number[], what: string): void => {
    got.forEach((v, k) => assert.ok(Math.abs(v - want[k]!) < 1e-12, `${what}: [${got.join(", ")}] != [${want.join(", ")}]`));
  };
  close(q(1, 0, 0, 0), [0, 0, 1], "identity");
  close(q(0, 1, 0, 0), [0, 0, -1], "180 about x");
  close(q(0, 0, 1, 0), [0, 0, -1], "180 about y");
  close(q(0, 0, 0, 1), [0, 0, 1], "180 about z");
  close(q(c, c, 0, 0), [0, 1, 0], "90 about x");
  close(q(c, 0, c, 0), [-1, 0, 0], "90 about y");
  close(q(2, 0, 0, 0), [0, 0, 1], "non-unit identity");
  close(q(2 * c, 2 * c, 0, 0), [0, 1, 0], "non-unit 90 about x");
  close(q(-1, 0, 0, 0), [0, 0, 1], "-q is the same rotation");
  for (const bad of [[0, 0, 0, 0], [1e-16, 0, 0, 0], [Number.NaN, 0, 0, 0], [Number.POSITIVE_INFINITY, 0, 0, 0]] as [number, number, number, number][]) {
    assert.ok(q(...bad).every(Number.isNaN), `[${bad.join(", ")}] reads as no frame`);
  }
});
