// VR3-e (#3190): each moved name has one definition, in src/schema/ or src/mesh/,
// and its old path hands back that same object, so no caller changed answer.
// The answers themselves stay pinned by the tests that already covered them
// (test/frameExtrusion*.test.ts, test/results/pairing.test.ts, the units tests);
// this file adds the refusals the card names.

import { test } from "node:test";
import assert from "node:assert/strict";

import * as schemaUnits from "../../src/schema/units.ts";
import * as stateUnits from "../../src/state/units.ts";
import * as schemaResults from "../../src/schema/results.ts";
import * as stateResults from "../../src/state/results.ts";
import * as schemaProvenance from "../../src/schema/provenance.ts";
import * as readerProvenance from "../../src/reader/provenance.ts";
import * as meshProfile from "../../src/mesh/sectionProfile.ts";
import * as meshEquivalent from "../../src/mesh/equivalentSection.ts";
import * as readerRead from "../../src/reader/read.ts";
import * as readerEquivalent from "../../src/reader/equivalentSection.ts";
import type { OpsObject } from "../../src/model/types.ts";

test("state/units.ts re-exports src/schema/units.ts name for name", () => {
  assert.deepEqual(Object.keys(stateUnits).sort(), Object.keys(schemaUnits).sort());
  for (const k of Object.keys(schemaUnits)) assert.equal((stateUnits as Record<string, unknown>)[k], (schemaUnits as Record<string, unknown>)[k], k);
});

test("a declared-units string the parser does not know is refused (null), a known id reads as itself", () => {
  const p = schemaUnits.parseDeclaredUnits;
  for (const id of schemaUnits.UNIT_SYSTEM_IDS) assert.equal(p(id), id);
  for (const raw of ["", " ", "kN-m-s", "KN_M_S", "kN_m_s ", "SI", 42, null, undefined, ["kN_m_s"]]) {
    assert.equal(p(raw), null, JSON.stringify(raw));
  }
});

test("state/results.ts re-exports the results-file vocabulary from src/schema/results.ts", () => {
  for (const k of Object.keys(schemaResults)) assert.equal((stateResults as Record<string, unknown>)[k], (schemaResults as Record<string, unknown>)[k], k);
  assert.deepEqual(Object.keys(schemaResults).sort(), [
    "PARTICLES_UNREAD",
    "SIDE_CHANNEL_DECL_FROM",
    "SIDE_CHANNEL_DECL_VERBS",
    "SIDE_CHANNEL_HASH_CAUSE",
    "SIDE_CHANNEL_LINE_FORWARD",
    "SIDE_CHANNEL_LINE_REVERSE",
  ]);
});

test("reader/provenance.ts re-exports the pure provenance lookup from src/schema/provenance.ts", () => {
  for (const k of Object.keys(schemaProvenance)) assert.equal((readerProvenance as Record<string, unknown>)[k], (schemaProvenance as Record<string, unknown>)[k], k);
});

test("reader/read.ts and reader/equivalentSection.ts re-export the section geometry from src/mesh/", () => {
  assert.equal(readerRead.sectionProfileOf, meshProfile.sectionProfileOf);
  assert.equal(readerRead.transformVecxzOf, meshProfile.transformVecxzOf);
  assert.equal(readerRead.transformJntOffsetOf, meshProfile.transformJntOffsetOf);
  assert.equal(readerEquivalent.equivalentRectProfile, meshEquivalent.equivalentRectProfile);
});

const section = (type: string, params: OpsObject["params"], tables: OpsObject["tables"] = {}): OpsObject =>
  ({ family: "section", type, tag: 1, name: "s", path: "/opensees/sections/s", params, tables }) as unknown as OpsObject;

test("a section with no profile, or a shape the geometry cannot draw exactly, has none (undefined / null)", () => {
  const of = meshProfile.sectionProfileOf;
  assert.equal(of({ ...section("Elastic", [1, 2, 3]), family: "geomTransf" } as OpsObject), undefined, "not a section");
  assert.equal(of(section("Aggregator", [])), undefined, "no tier knows it");
  assert.equal(of(section("Elastic", [200e9, -1, 3])), undefined, "a non-positive area");
  const patches = { path: "/p", columns: ["kind", "coords"], rows: [["rect", [0, 0, 1, 1]], ["bogus", [0, 0, 1, 1]]] };
  assert.equal(of(section("Fiber", [], { patches } as unknown as OpsObject["tables"])), undefined, "an unknown patch kind drops the whole profile");
  assert.equal(meshEquivalent.equivalentRectProfile(1, 0), null);
  assert.equal(meshEquivalent.equivalentRectProfile("1", 2), null);
  // A drawable one still draws: the 2-D equivalent rectangle keeps A and Iz.
  const rect = of(section("Elastic", [200e9, 0.12, 0.0016]))!;
  assert.equal(rect.source, "elastic");
  const [[a, b, c]] = rect.loops as [number, number][][];
  const h = c![0] - a![0], w = c![1] - b![1];
  assert.ok(Math.abs(h * w - 0.12) < 1e-12 && Math.abs((w * h ** 3) / 12 - 0.0016) < 1e-12);
});
