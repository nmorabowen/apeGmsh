// VR1-b (#3161): one decoder for OpenSees `eleLoad` rows, `src/state/eleLoad.ts`.
//
// Oracle (maintainer decision D1, chain #1283): OpenSees itself. The goldens
// below are reactions from the fork's openseespy (build 79e062367), one
// elasticBeamColumn of L = 10 fixed at both ends, each row applied with
// `eleLoad('-ele', 1, '-type', '-beamUniform', *values)`. The reactions sum to
// minus the load's resultant, so they fix every value's slot:
//   R = -(wa + wb) / 2 * (bL - aL) * L, per local component.
// The probe script is quoted in the PR body. Its 3-D trapezoid rows are not
// goldens here: that build's ElasticBeam3d applies only the start values of a
// Beam3dPartialUniformLoad, which says nothing about the token order.

import assert from "node:assert/strict";
import { dirname, join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { withNodes } from "../src/effects.ts";
import { openModel } from "../src/reader/node.ts";
import { BlobStore } from "../src/state/blobs.ts";
import {
  decodeEleLoadRow,
  ELE_LOAD_RANGE_CAP,
  eleLoadTokenRows,
  isBeamElementDecl,
  type EleLoadRow,
  type EleLoadSegment,
} from "../src/state/eleLoad.ts";
import { loadModel } from "../src/state/load.ts";
import { loadsSummaryOf } from "../src/state/selectors.ts";
import { parseEleLoadRow } from "../src/state/spanLoads.ts";
import { initialState, reduce, type State } from "../src/state/store.ts";
import type { Decl } from "../src/state/types.ts";

const L = 10;
const row = (ndm: 2 | 3, ...values: (string | number)[]): EleLoadRow =>
  decodeEleLoadRow(["-ele", "1", "-type", "-beamUniform", ...values.map(String)], ndm);
const segmentOf = (r: EleLoadRow): EleLoadSegment => {
  assert.equal(r.kind, "beamUniform", r.kind === "refused" ? r.reason : r.kind);
  return (r as Extract<EleLoadRow, { kind: "beamUniform" }>).segment;
};
/** The reactions OpenSees reports for a segment on the fixed-fixed beam: `[Rx, Ry, Rz]`. */
const reactionsOf = (g: EleLoadSegment): [number, number, number] => {
  const len = (g.bL - g.aL) * L;
  return [(-(g.wxa + g.wxb) / 2) * len, (-(g.wya + g.wyb) / 2) * len, (-(g.wza + g.wzb) / 2) * len];
};
const near = (a: readonly number[], b: readonly number[]): boolean => a.every((v, i) => Math.abs(v - b[i]!) < 1e-9);

test("2-D -beamUniform with 1, 2, 3, 4 and 6 values decodes as OpenSees reads it (fork openseespy reactions)", () => {
  const golden: [number[], string, [number, number]][] = [
    [[-10], "wy", [0, 100]],
    [[-10, 1], "wy wx", [-10, 100]],
    [[-10, 1, 0.5], "wy wx aL", [-5, 50]],
    [[-10, 1, 0.25, 0.75], "wy wx aL bL", [-5, 50]],
    [[-10, 1, 0.2, 0.8, -20, 3], "wya wxa aL bL wyb wxb", [-12, 90]],
  ];
  for (const [values, layout, [rx, ry]] of golden) {
    const r = row(2, ...values);
    assert.equal(r.kind === "beamUniform" && r.layout, layout);
    const [Rx, Ry, Rz] = reactionsOf(segmentOf(r));
    assert.ok(near([Rx, Ry, Rz], [rx, ry, 0]), `${values}: (${Rx}, ${Ry}) vs OpenSees (${rx}, ${ry})`);
  }
  assert.equal((row(2, -10, 1, 0.2, 0.8, -20, 3) as { trapezoid: boolean }).trapezoid, true);
  assert.equal((row(2, -10, 1, 0.25, 0.75) as { trapezoid: boolean }).trapezoid, false);
});

test("3-D -beamUniform with 2, 3, 4, 5 and 8 values decodes as OpenSees reads it; 8 values have one order", () => {
  const golden: [number[], string, [number, number, number]][] = [
    [[-10, -4], "wy wz", [0, 100, 40]],
    [[-10, -4, 1], "wy wz wx", [-10, 100, 40]],
    [[-10, -4, 1, 0.5], "wy wz wx aL", [-5, 50, 20]],
    [[-10, -4, 1, 0.1, 0.9], "wy wz wx aL bL", [-8, 80, 32]],
  ];
  for (const [values, layout, R] of golden) {
    const r = row(3, ...values);
    assert.equal(r.kind === "beamUniform" && r.layout, layout);
    assert.ok(near(reactionsOf(segmentOf(r)), R), `${values}`);
  }
  // The emitter's and _beam_diagrams.py's 8-value order (h5-schema.md table).
  assert.deepEqual(segmentOf(row(3, -2, -3, 0.5, 0.1, 0.9, -6, -9, 1.5)), {
    aL: 0.1, bL: 0.9, wya: -2, wza: -3, wxa: 0.5, wyb: -6, wzb: -9, wxb: 1.5,
  });
  // The "Tcl/C++ order" spanLoads used to detect (Wya Wzb aL bL Wyb Wza Wxa Wxb) is no OpenSees order.
  // OpenSees read this row's slots canonically: wya=-2 wza=-9 wxa=0.1 aL=0.9 bL=-6, reactions (6.9, -138, -621).
  const tcl = [-2, -9, 0.1, 0.9, -6, -3, 0.5, 1.5];
  const asOpenSees = reactionsOf({ aL: tcl[3]!, bL: tcl[4]!, wya: tcl[0]!, wza: tcl[1]!, wxa: tcl[2]!, wyb: tcl[0]!, wzb: tcl[1]!, wxb: tcl[2]! });
  assert.ok(near(asOpenSees, [6.9, -138, -621]), `${asOpenSees}`);
  const r = row(3, ...tcl);
  assert.equal(r.kind, "refused");
  assert.match((r as { reason: string }).reason, /^beamUniform span aL=0\.9, bL=-6 \(OpenSees needs 0 <= aL < bL <= 1\)$/);
});

test("value counts OpenSees refuses, or its interpreters read differently, are refused by name", () => {
  const refused: [2 | 3, number[], RegExp][] = [
    // OpenSees refuses a 3-D row with only wy ("beamUniform want Wy Wz <Wx>").
    [3, [-10], /^3-D beamUniform with 1 value \(OpenSees needs wy wz\)$/],
    // Classic OpenSees.exe takes a missing end value as the start value, openseespy as 0 (probe: 2-D 5 values give Rx = -3, not -6).
    [2, [-10, 1, 0.2, 0.8, -20], /^2-D beamUniform with 5 values \(OpenSees\.exe and openseespy read its missing end values differently\)$/],
    [3, [-10, -4, 1, 0.1, 0.9, -20], /^3-D beamUniform with 6 values/],
    [3, [-10, -4, 1, 0.1, 0.9, -20, -8], /^3-D beamUniform with 7 values/],
    [2, [-10, 1, 0.2, 0.8, -20, 3, 7], /^2-D beamUniform with 7 values \(OpenSees reads 6 and ignores the rest\)$/],
    [3, [-2, -3, 0.5, 0.1, 0.9, -6, -9, 1.5, 4], /^3-D beamUniform with 9 values \(OpenSees reads 8/],
    [2, [], /^2-D beamUniform with no value$/],
    [2, [-10, 0, 0.8, 0.2], /^beamUniform span aL=0\.8, bL=0\.2/],
  ];
  for (const [ndm, values, re] of refused) {
    const r = row(ndm, ...values);
    assert.equal(r.kind, "refused", `${ndm}-D ${values}`);
    assert.match((r as { reason: string }).reason, re);
    assert.deepEqual(r.eleTags, [1], "a refused row still names its elements");
  }
});

test("a non-numeric value token refuses the row by name; it is never dropped", () => {
  for (const bad of ["abc", "nan", "NaN", "inf", "1,5"]) {
    const r = decodeEleLoadRow(["-ele", "3", "4", "-type", "-beamUniform", "-10.0", bad], 2);
    assert.equal(r.kind, "refused");
    assert.equal((r as { reason: string }).reason, `beamUniform value '${bad}' is not a number`);
    assert.deepEqual(r.eleTags, [3, 4]);
  }
  const other = decodeEleLoadRow(["-ele", "3", "-type", "-selfWeight", "0.0", "x", "0.0"], 3);
  assert.equal(other.kind, "refused");
  assert.equal((other as { reason: string }).reason, "selfWeight value 'x' is not a number");
});

test("targets: -ele lists, -range a b (one stated cap), and the degenerate forms are refused by name", () => {
  assert.deepEqual(decodeEleLoadRow(["-ele", "5", "6", "7", "-type", "-beamUniform", "-1"], 2).eleTags, [5, 6, 7]);
  assert.deepEqual(decodeEleLoadRow(["-range", "10", "12", "-type", "-beamUniform", "-1"], 2).eleTags, [10, 11, 12]);
  assert.deepEqual(decodeEleLoadRow(["-eleRange", "3", "4", "-type", "-beamUniform", "-1"], 2).eleTags, [3, 4]);
  assert.deepEqual(decodeEleLoadRow(["-range", "7", "7", "-type", "-beamUniform", "-1"], 2).eleTags, [7]);
  // h5wasm hands numbers too, and "" padding is dropped.
  assert.deepEqual(decodeEleLoadRow(["-ele", 9, "-type", "-beamUniform", "-1", "", ""], 2).eleTags, [9]);

  const reasonOf = (tokens: unknown[]): string => {
    const r = decodeEleLoadRow(tokens, 2);
    assert.equal(r.kind, "refused", JSON.stringify(tokens));
    return (r as { reason: string }).reason;
  };
  // OpenSees loops `for tag = a .. b`: a > b applies nothing, silently. The viewer names it.
  assert.equal(reasonOf(["-range", "5", "3", "-type", "-beamUniform", "-1"]), "eleLoad -range 5 3 names no element (start > end)");
  const wide = ["-range", "1", `${ELE_LOAD_RANGE_CAP + 1}`, "-type", "-beamUniform", "-1"];
  assert.equal(reasonOf(wide), `eleLoad -range 1 ${ELE_LOAD_RANGE_CAP + 1} names ${ELE_LOAD_RANGE_CAP + 1} elements (over the viewer's cap of 100000)`);
  assert.equal(decodeEleLoadRow(["-range", "1", `${ELE_LOAD_RANGE_CAP}`, "-type", "-beamUniform", "-1"], 2).eleTags.length, ELE_LOAD_RANGE_CAP);
  assert.equal(reasonOf(["-ele", "-type", "-beamUniform", "-1"]), "eleLoad -ele names no element");
  assert.equal(reasonOf(["-ele", "1.5", "-type", "-beamUniform", "-1"]), "eleLoad -ele tag '1.5' is not an integer");
  assert.equal(reasonOf(["-range", "1", "-type", "-beamUniform"]), "eleLoad -range needs two integer tags");
  assert.equal(reasonOf(["-type", "-beamUniform", "-1"]), "eleLoad row names no element");
  assert.equal(reasonOf(["-ele", "1", "-beamUniform", "-1"]), "eleLoad token '-beamUniform' before -type");
  assert.equal(reasonOf(["-ele", "1"]), "eleLoad row without -type");
  assert.equal(reasonOf(["-ele", "1", "-type"]), "eleLoad -type names no load type");
  assert.equal(reasonOf(["", ""]), "empty eleLoad row");
});

test("-beamPoint decodes per OpenSees (2-D Py xL [Px], 3-D Py Pz xL [Px]); other types come back with their values", () => {
  const p2 = decodeEleLoadRow(["-ele", "1", "-type", "-beamPoint", "-25", "0.5", "3"], 2);
  assert.deepEqual(p2.kind === "beamPoint" && [p2.Py, p2.Pz, p2.xL, p2.Px, p2.layout], [-25, 0, 0.5, 3, "Py xL Px"]);
  const p3 = decodeEleLoadRow(["-ele", "1", "-type", "-beamPoint", "-25", "-4", "0.25"], 3);
  assert.deepEqual(p3.kind === "beamPoint" && [p3.Py, p3.Pz, p3.xL, p3.Px, p3.layout], [-25, -4, 0.25, 0, "Py Pz xL"]);
  const reasonOf = (tokens: string[], ndm: 2 | 3): string => (decodeEleLoadRow(tokens, ndm) as { reason: string }).reason;
  assert.equal(reasonOf(["-ele", "1", "-type", "-beamPoint", "-25", "0.5"], 3), "3-D beamPoint with 2 values (OpenSees reads Py Pz xL [Px])");
  assert.equal(reasonOf(["-ele", "1", "-type", "-beamPoint", "-25", "1.5"], 2), "beamPoint at xL=1.5 (OpenSees needs 0 <= xL <= 1)");

  // OpenSees takes the type with or without its dash.
  assert.equal(decodeEleLoadRow(["-ele", "1", "-type", "beamUniform", "-1"], 2).kind, "beamUniform");
  const other = decodeEleLoadRow(["-ele", "1", "-type", "-beamThermal", "1", "2"], 2);
  assert.deepEqual(other, { kind: "other", eleTags: [1], type: "beamThermal", values: [1, 2] });
});

test("eleLoadTokenRows reads flat and h5wasm-nested rows and drops the \"\" padding", () => {
  const flat = { path: "/p", columns: ["a", "b"], rows: [["-ele", "1", "-type", "-beamUniform", "-10", ""]] };
  const nested = { path: "/p", columns: ["a"], rows: [[["-ele", "1", "-type", "-beamUniform", "-10", ""], ["", ""]]] };
  assert.deepEqual(eleLoadTokenRows(flat), [["-ele", "1", "-type", "-beamUniform", "-10"]]);
  assert.deepEqual(eleLoadTokenRows(nested), [["-ele", "1", "-type", "-beamUniform", "-10"]]);
  assert.deepEqual(eleLoadTokenRows(undefined), []);
});

// -- both callers, one rule ------------------------------------------------------

const fixtures = join(dirname(fileURLToPath(import.meta.url)), "..", "fixtures");
const shoeModel = await openModel(join(fixtures, "shoebuckle.h5"));
const shoeBlobs = new BlobStore();
const shoeState: State = reduce(initialState, { type: "fileLoaded", artifact: "model", load: withNodes(loadModel(shoeModel, shoeBlobs), shoeModel, shoeBlobs) });

function arrowsOf(ndm: 2 | 3, tokens: string[]): ReturnType<typeof loadsSummaryOf> {
  const width = tokens.length;
  return loadsSummaryOf(
    reduce(
      {
        ...shoeState,
        ndm: { ndm, source: "test" },
        neutralLoads: null,
        definitions: {
          ...shoeState.definitions!,
          stages: [],
          patterns: [
            {
              groupName: "Plain_1",
              path: "/opensees/patterns/Plain_1",
              type: "Plain",
              tag: 1,
              params: [1],
              attrs: {},
              tables: { element_loads: { path: "/opensees/patterns/Plain_1/element_loads", columns: Array.from({ length: width }, (_, i) => `c${i}`), rows: [tokens] } },
            },
          ],
        },
      },
      { type: "setLoads", on: true },
    ),
  );
}

test("the arrows and the span diagrams refuse the same rows with the same reason", () => {
  const tag = `${shoeState.decls[shoeState.mesh!.elements[0]!]!.element!.metas[0]!.tag}`;
  const cases: [2 | 3, string[]][] = [
    [3, ["-ele", tag, "-type", "-beamUniform", "-10.0"]],
    [3, ["-ele", tag, "-type", "-beamUniform", "-2.0", "-9.0", "0.1", "0.9", "-6.0", "-3.0", "0.5", "1.5"]],
    [2, ["-ele", tag, "-type", "-beamUniform", "-10.0", "abc"]],
    [2, ["-range", "5", "3", "-type", "-beamUniform", "-10.0"]],
    [2, ["-range", "1", "200000", "-type", "-beamUniform", "-10.0"]],
    [2, ["-ele", tag, "-type", "-beamUniform", "-10.0", "0.0", "0.2", "0.8", "-20.0"]],
    [2, ["-ele", tag, "-type", "-beamPoint", "-25.0", "1.5"]],
  ];
  for (const [ndm, tokens] of cases) {
    const diagram = parseEleLoadRow(tokens, ndm);
    assert.equal(diagram.kind, "unsupported_load", tokens.join(" "));
    const reason = (diagram as { reason: string }).reason;
    const arrows = arrowsOf(ndm, tokens);
    assert.equal(arrows.counts.beamUniform + arrows.counts.beamPoint, 0, tokens.join(" "));
    assert.ok((arrows.notice ?? "").includes(`1 ${reason} in Plain_1`), `${arrows.notice} lacks '${reason}'`);
  }
});

test("isBeamElementDecl: a beam-column names a geomTransf; a truss or a quad does not", () => {
  const beam = shoeState.decls[shoeState.mesh!.elements[0]!]!;
  assert.equal(isBeamElementDecl(beam), true, "dispBeamColumn with a transfTag reference");
  const bare: Decl = { ...beam, refs: {} };
  assert.equal(isBeamElementDecl(bare), true, "dispBeamColumn args still name the geomTransf slot");
  const truss: Decl = { ...beam, type: "Truss", refs: {}, element: { ...beam.element!, metas: [{ ...beam.element!.metas[0]!, type: "Truss", args: [1.0, 1] }] } };
  assert.equal(isBeamElementDecl(truss), false);
  const quad: Decl = { ...beam, type: "quad", refs: {}, element: { ...beam.element!, metas: [{ ...beam.element!.metas[0]!, type: "quad", args: [0.1, "PlaneStress", 1] }] } };
  assert.equal(isBeamElementDecl(quad), false);
  assert.equal(isBeamElementDecl({ ...beam, kind: "geomTransf" }), false);
});
