// combination/evaluate.ts against the ADR 0130 D4 conformance fixture (VU4).
//
// The oracle is tests/fixtures/user_results/conformance.json: its goldens are
// written by a reference in make_conformance.py that shares no code with
// either evaluator, and VU2's Python evaluator meets the same goldens
// (tests/results/user/test_user_conformance.py). This file reads the JSON only;
// it imports nothing of apeGmsh (app wall W1). Equal means: the same sign, the
// same badges, the same key names, keys and components, values to the file's
// `rtol` (1e-12) with NaN equal to NaN, and for a refusal the same reason.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { CombinationRefused, CombinationTable, evaluate, EVAL_REASONS, isSigned, makeCase, readState, SUPERPOSITION_BADGE, unsignedShapeRefusal, type Case, type Combined, type Source } from "../../src/combination/evaluate.ts";
import { makeField, type Field, type Key } from "../../src/combination/field.ts";
import { userResultSource } from "../../src/combination/userSource.ts";
import type { Combination, StateAddress } from "../../src/reader/userRules.ts";

const FIXTURE = fileURLToPath(new URL("../../../tests/fixtures/user_results/conformance.json", import.meta.url));

type Cell = number | null;
interface JsonField {
  key_names: string[];
  keys: Key[][];
  components: string[];
  values: Cell[][];
}
interface JsonTerm {
  kind: string;
  source: string;
  step: number;
  mode: number;
  factor: number;
}
interface JsonRow {
  name: string;
  rule: string;
  terms: JsonTerm[];
  envelope: string;
  fraction: number | null;
  damping: number | null;
}
interface JsonCase {
  mode: number[];
  lambda: number[];
  sa_period: number[];
  damping: Cell[];
  increments: JsonField[];
}
type Golden = { refused: string } | (JsonField & { signed: boolean; badges: string[] });
interface Doc {
  rtol: number;
  states: Record<string, JsonField>;
  other_states: Record<string, JsonField>;
  eigenvalues: Record<string, number>;
  cases: Record<string, JsonCase>;
  combinations: JsonRow[];
  model_combinations: JsonRow[];
  quantities: Record<string, { linear: boolean; scale: number; stored: Record<string, JsonField> }>;
  goldens: Record<string, Record<string, Golden>>;
  lone: Record<string, Record<string, Golden>>;
}
const DOC = JSON.parse(readFileSync(FIXTURE, "utf8")) as Doc;
const RTOL = DOC.rtol;

const nan = (v: Cell) => (v === null ? NaN : v);
const field = (f: JsonField, scale = 1): Field => makeField(f.key_names, f.keys, f.components, f.values.flat().map((v) => scale * nan(v)));
const rows = (rs: JsonRow[]): Combination[] => rs.map((c) => ({ ...c, terms: c.terms.map((t) => ({ ...t })) }));
const table = () => CombinationTable.resolve(rows(DOC.combinations), rows(DOC.model_combinations));
const addressText = (a: StateAddress) => `${a.kind}|${a.source}|${a.step}|${a.mode}`;
function address(text: string): StateAddress {
  const [kind, source, step, mode] = text.split("|") as [string, string, string, string];
  return { kind, source, step: Number(step), mode: Number(mode) };
}
const caseOf = (c: JsonCase): Case =>
  makeCase({ mode: c.mode, lam: c.lambda, saPeriod: c.sa_period, damping: c.damping.map(nan), increments: c.increments.map((f) => field(f)) });

/** The recorded quantity of the fixture: every state, case and eigenvalue (Python's `FixtureSource`). */
class FixtureSource implements Source {
  readonly linear = true;
  stored(): Field | null {
    return null;
  }
  field(a: StateAddress): Field {
    const key = addressText(a);
    const found = DOC.states[key] ?? DOC.other_states[key];
    if (found === undefined) throw new CombinationRefused("", "unresolved", `no state ${key}`);
    return field(found);
  }
  eigenvalue(a: StateAddress): number {
    const lam = DOC.eigenvalues[addressText(a)];
    if (lam === undefined) throw new CombinationRefused("", "unresolved", `no eigenvalue for ${addressText(a)}`);
    return lam;
  }
  case(name: string): Case {
    const c = DOC.cases[name];
    if (c === undefined) throw new CombinationRefused("", "unresolved", `no case ${name}`);
    return caseOf(c);
  }
}

/**
 * A nodal user result holding every state of the fixture, scaled, plus its
 * stored rows: Python's `_user_result`, dense on nodes 1-3 over ux and uy, so a
 * state that lacks a node or a label (W) holds NaN there.
 */
function userSource(quantity: string): Source {
  const q = DOC.quantities[quantity]!;
  const states: StateAddress[] = [];
  const fields: Field[] = [];
  const dense = (f: JsonField, scale: number): Field => {
    const out = new Array<number>(6).fill(NaN);
    f.keys.forEach((k, r) => f.components.forEach((label, c) => (out[(Number(k[0]) - 1) * 2 + ["ux", "uy"].indexOf(label)] = scale * nan(f.values[r]![c]!))));
    return makeField(["id"], [[1], [2], [3]], ["ux", "uy"], out);
  };
  for (const [a, f] of Object.entries(DOC.states)) {
    states.push(address(a));
    fields.push(dense(f, q.scale));
  }
  for (const [combo, f] of Object.entries(q.stored)) {
    states.push({ kind: "combination", source: combo, step: -1, mode: 0 });
    fields.push(dense(f, 1));
  }
  const recorded = { check: () => undefined, eigenvalue: (a: StateAddress) => new FixtureSource().eigenvalue(a) };
  return userResultSource({ name: quantity, linear: q.linear, states, fields }, recorded, quantity);
}

const sourceOf = (quantity: string): Source => (quantity === "recorded" ? new FixtureSource() : userSource(quantity));

function assertGolden(got: Combined, want: Exclude<Golden, { refused: string }>, what: string): void {
  assert.equal(got.signed, want.signed, `${what}: signed`);
  assert.deepEqual([...got.badges], want.badges, `${what}: badges`);
  assert.deepEqual([...got.field.components], want.components, `${what}: components`);
  assert.deepEqual([...got.field.keyNames], want.key_names, `${what}: key names`);
  assert.deepEqual(got.field.keys.map((k) => [...k]), want.keys, `${what}: keys`);
  const expected = want.values.flat().map(nan);
  assert.equal(got.field.values.length, expected.length, `${what}: value count`);
  expected.forEach((w, i) => {
    const g = got.field.values[i]!;
    if (Number.isNaN(w)) assert.ok(Number.isNaN(g), `${what}: value ${i} is ${g}, want NaN`);
    else assert.ok(Math.abs(g - w) <= RTOL * Math.abs(w), `${what}: value ${i} is ${g}, want ${w} to ${RTOL} relative`);
  });
}

function check(want: Golden, run: () => Combined, what: string): void {
  if ("refused" in want) {
    assert.throws(run, (err: unknown) => err instanceof CombinationRefused && err.reason === want.refused, `${what}: refused ${want.refused}`);
    return;
  }
  assertGolden(run(), want, what);
}

const GOLDENS = Object.entries(DOC.goldens).flatMap(([q, g]) => Object.entries(g).map(([n, want]) => [q, n, want] as const));
const LONE = Object.entries(DOC.lone).flatMap(([q, g]) => Object.entries(g).map(([a, want]) => [q, a, want] as const));

test("the fixture holds goldens for every quantity, both signs and refusals", () => {
  assert.deepEqual(Object.keys(DOC.goldens).sort(), ["m_xx", "recorded", "wood_armer_top"]);
  assert.ok(GOLDENS.length >= 50 && LONE.length >= 10, `${GOLDENS.length} goldens, ${LONE.length} lone`);
  const signed = new Set(GOLDENS.flatMap(([, , w]) => ("signed" in w ? [w.signed] : [])));
  assert.deepEqual([...signed].sort(), [false, true]);
  const reasons = new Set(GOLDENS.flatMap(([, , w]) => ("refused" in w ? [w.refused] : [])));
  for (const r of reasons) assert.ok((EVAL_REASONS as readonly string[]).includes(r), r);
  assert.deepEqual([...reasons].sort(), ["bad-param", "not-linear", "refused", "unresolved"]);
});

for (const [quantity, name, want] of GOLDENS) {
  test(`golden ${quantity} / ${JSON.stringify(name)}`, () => {
    check(want, () => evaluate(table(), name, sourceOf(quantity)), `${quantity} ${name}`);
  });
}

for (const [quantity, a, want] of LONE) {
  test(`lone ${quantity} / ${a}`, () => {
    check(want, () => readState(address(a), sourceOf(quantity)), `${quantity} ${a}`);
  });
}

test("sign is derived from the rule and the terms, as the goldens record it", () => {
  const t = table();
  for (const [quantity, name, want] of GOLDENS) {
    if (quantity === "recorded" && "signed" in want) assert.equal(isSigned(t, name), want.signed, name);
  }
  assert.equal(isSigned(t, "plus"), false, "linear over an unsigned term is unsigned");
});

// `unsignedShapeRefusal` is the refusal the app shows: state/selectors.ts
// `deformOf` returns its sentence (test/state/combination.test.ts reads it there).
test("an unsigned result is refused as a deformed shape, with the sentence the app shows; a signed one is not refused", () => {
  let unsigned = 0;
  const t = table();
  for (const [quantity, name, want] of GOLDENS) {
    if ("refused" in want) continue;
    const got = evaluate(t, name, sourceOf(quantity));
    const rule = t.row(name, name).rule;
    const why = unsignedShapeRefusal(name, rule, got.signed);
    if (got.signed) assert.equal(why, null, name);
    else {
      unsigned += 1;
      assert.equal(why, `User Combination ${JSON.stringify(name)} (${rule}) is unsigned, so it is shown as a contour only, never as a deformed shape (ADR 0130 D4, A3)`, name);
    }
  }
  assert.ok(unsigned >= 20, `${unsigned} unsigned goldens`);
  // A stored row keeps its descriptor's sign: an unsigned envelope stays a contour.
  const env = evaluate(t, "env_unit", sourceOf("wood_armer_top"));
  assert.equal(env.signed, false);
  assert.equal(
    unsignedShapeRefusal("env_unit", t.row("env_unit", "env_unit").rule, env.signed),
    'User Combination "env_unit" (envelope) is unsigned, so it is shown as a contour only, never as a deformed shape (ADR 0130 D4, A3)',
  );
});

test("the superposition badge is on a linear over a stage only", () => {
  const src = new FixtureSource();
  assert.deepEqual(evaluate(table(), "ULS", src).badges, [SUPERPOSITION_BADGE]);
  assert.deepEqual(evaluate(table(), "k_linear", src).badges, []);
  assert.deepEqual(evaluate(table(), "twice_ULS", src).badges, []);
});

// ---- hand values: literals, not the golden file ---------------------------------

const value = (name: string) => evaluate(table(), name, new FixtureSource()).field.values;

test("hand values", () => {
  // ULS = 1.2 D + 1.6 L at node 1: 1.2 + 0.8 and 2.4 - 1.6.
  const uls = value("ULS");
  assert.ok(Math.abs(uls[0]! - 2.0) < 1e-15 && Math.abs(uls[1]! - 0.8) < 1e-15);
  // srss of D and -2 L at node 2: sqrt(3² + 4²) and sqrt(4² + 0²).
  assert.deepEqual([...value("srss_list").slice(2, 4)], [5, 4]);
  // The join: W has no node 3 and no uy, so D + W is NaN there.
  const dw = value("D+W");
  assert.equal(dw[0], 11);
  assert.equal(dw[2], 23);
  assert.ok(Number.isNaN(dw[4]!) && [1, 3, 5].every((i) => Number.isNaN(dw[i]!)));
  // E's NaN at node 1, uy: nanmax would read 2.0 there.
  const env = value("env_max");
  assert.ok(Number.isNaN(env[1]!));
  assert.equal(env[0], 1);
});

test("a whole case scales by |factor|: -2 over Ex reads the golden of +2", () => {
  const t = CombinationTable.resolve([{ name: "neg", rule: "srss", terms: [{ kind: "spectrum", source: "Ex", step: -1, mode: 0, factor: -2 }], envelope: "", fraction: null, damping: null }]);
  const want = DOC.goldens["recorded"]!["Ex_srss"]!;
  assert.ok(!("refused" in want), "Ex_srss is a golden value");
  check(want, () => evaluate(t, "neg", new FixtureSource()), "neg");
});

test("a stored row wins over the rule for a user result", () => {
  assert.deepEqual([...evaluate(table(), "ULS", sourceOf("wood_armer_top")).field.values], [9, 8, 7, 6, 5, 4]);
});

// ---- refusals at the seams ---------------------------------------------------------

test("a state-free user result is never combined", () => {
  assert.throws(
    () => userResultSource({ name: "R", linear: true, states: null, fields: [] }, null, "x"),
    (err: unknown) => err instanceof CombinationRefused && err.reason === "state-free",
  );
});

test("a refused row, and a name no file holds, refuse on evaluation", () => {
  const t = CombinationTable.resolve([{ name: "bad", rule: "median", terms: [{ kind: "stage", source: "D", step: -1, mode: 0, factor: 1 }], envelope: "", fraction: null, damping: null }]);
  assert.throws(() => evaluate(t, "bad", new FixtureSource()), (err: unknown) => err instanceof CombinationRefused && err.reason === "refused");
  assert.throws(() => evaluate(t, "nobody", new FixtureSource()), (err: unknown) => err instanceof CombinationRefused && err.reason === "unresolved");
});

test("terms on different targets are refused", () => {
  class Mixed extends FixtureSource {
    override field(a: StateAddress): Field {
      return a.source === "L" ? makeField(["id", "sub"], [[1, 0]], ["ux"], [1]) : super.field(a);
    }
  }
  assert.throws(() => evaluate(table(), "ULS", new Mixed()), (err: unknown) => err instanceof CombinationRefused && err.reason === "bad-term");
});

test("entity terms join on kind and row, text by code point", () => {
  class Entities extends FixtureSource {
    override field(a: StateAddress): Field {
      if (a.source === "D") return makeField(["kind", "row"], [["cut", 0]], ["V"], [2]);
      return makeField(["kind", "row"], [["cut", 0], ["a_long_storey_kind", 3]], ["V"], [1, 5]);
    }
  }
  const got = evaluate(table(), "ULS", new Entities()).field;
  assert.deepEqual(got.keys, [["a_long_storey_kind", 3], ["cut", 0]]);
  assert.ok(Number.isNaN(got.values[0]!));
  assert.ok(Math.abs(got.values[1]! - (1.2 * 2 + 1.6 * 1)) < 1e-15);
});

// ---- review of #2742: hand literals, each value printed by the repo's Python evaluator ----
// (apeGmsh.results.user._evaluate with PYTHONPATH=<worktree>/src, on the same inputs).

/** A source over named stage fields and cases, with optional stored rows (linear). */
class Literal extends FixtureSource {
  readonly fields: Record<string, Field>;
  readonly cases: Record<string, Case>;
  readonly rows: Record<string, Field>;
  constructor(fields: Record<string, Field>, cases: Record<string, Case> = {}, rows: Record<string, Field> = {}) {
    super();
    this.fields = fields;
    this.cases = cases;
    this.rows = rows;
  }
  override stored(name?: string): Field | null {
    return (name !== undefined && this.rows[name]) || null;
  }
  override field(a: StateAddress): Field {
    const f = this.fields[a.source];
    if (f === undefined) throw new CombinationRefused("", "unresolved", a.source);
    return f;
  }
  override case(name: string): Case {
    const c = this.cases[name];
    if (c === undefined) throw new CombinationRefused("", "unresolved", name);
    return c;
  }
}
const stage = (source: string, factor = 1) => ({ kind: "stage", source, step: -1, mode: 0, factor });
const row = (name: string, rule: string, terms: Combination["terms"], extra: Partial<Combination> = {}): Combination => ({ name, rule, terms, envelope: "", fraction: null, damping: null, ...extra });
const ULS = [row("ULS", "linear", [stage("D", 1.2), stage("L", 1.6)])];
const close = (got: Float64Array, want: number[]) =>
  want.forEach((w, i) => (Number.isNaN(w) ? assert.ok(Number.isNaN(got[i]!), `${i}: ${got[i]}`) : assert.ok(Math.abs(got[i]! - w) <= 1e-12 * Math.abs(w), `${i}: ${got[i]} want ${w}`)));

test("text keys sort by code point, not UTF-16 unit: U+FB00 before U+1D538 (Python)", () => {
  const D = makeField(["kind", "row"], [["\u{1D538}", 0]], ["V"], [2]);
  const L = makeField(["kind", "row"], [["ﬀ", 0], ["\u{1D538}", 0]], ["V"], [1, 5]);
  const got = evaluate(CombinationTable.resolve(ULS), "ULS", new Literal({ D, L })).field;
  assert.deepEqual(got.keys, [["ﬀ", 0], ["\u{1D538}", 0]]);
  close(got.values, [NaN, 10.4]);
});

test("terms with identical unsorted rows keep the first term's order; reordered rows give the sorted union (Python)", () => {
  const ids = [[1], [3], [5], [2], [4]];
  const D = makeField(["id"], ids, ["ux"], [1, 3, 5, 2, 4]);
  const L = makeField(["id"], ids, ["ux"], [10, 30, 50, 20, 40]);
  const same = evaluate(CombinationTable.resolve(ULS), "ULS", new Literal({ D, L })).field;
  assert.deepEqual(same.keys, ids);
  close(same.values, [17.2, 51.6, 86.0, 34.4, 68.8]);
  const L2 = makeField(["id"], [[5], [4], [3], [2], [1]], ["ux"], [50, 40, 30, 20, 10]);
  const sorted = evaluate(CombinationTable.resolve(ULS), "ULS", new Literal({ D, L: L2 })).field;
  assert.deepEqual(sorted.keys, [[1], [2], [3], [4], [5]]);
  close(sorted.values, [17.2, 34.4, 51.6, 68.8, 86.0]);
});

test("a whole case with no damping for a mode, or a damping of 1, refuses bad-param, never NaN (Python)", () => {
  const increments = [1, 2].map((v) => makeField(["id"], [[1]], ["ux"], [v]));
  const t = CombinationTable.resolve([row("E", "cqc", [{ kind: "spectrum", source: "X", step: -1, mode: 0, factor: 1 }])]);
  for (const damping of [[0.05, NaN], [0.05, 1.0]]) {
    const X = makeCase({ mode: [1, 2], lam: [10, 40], saPeriod: [0, 0], damping, increments });
    assert.throws(() => evaluate(t, "E", new Literal({}, { X })), (err: unknown) => err instanceof CombinationRefused && err.reason === "bad-param", JSON.stringify(damping));
  }
});

test("directional takes |E| of negative terms: 3.3 and 4.6 (Python)", () => {
  const D = makeField(["id"], [[1], [2]], ["ux"], [-3, 2]);
  const L = makeField(["id"], [[1], [2]], ["ux"], [1, -4]);
  const t = CombinationTable.resolve([row("dir", "directional", [stage("D"), stage("L")], { fraction: 0.3 })]);
  const got = evaluate(t, "dir", new Literal({ D, L }));
  assert.equal(got.signed, false);
  close(got.field.values, [3.3, 4.6]);
});

test("a stored linear row over another linear combination stays signed (Python)", () => {
  const t = CombinationTable.resolve([...ULS, row("twice_ULS", "linear", [{ kind: "combination", source: "ULS", step: -1, mode: 0, factor: 2 }])]);
  const got = evaluate(t, "twice_ULS", new Literal({}, {}, { twice_ULS: makeField(["id"], [[1]], ["ux"], [7]) }));
  assert.equal(got.signed, true);
  assert.deepEqual([...got.field.values], [7]);
  assert.equal(unsignedShapeRefusal("twice_ULS", "linear", got.signed), null);
});

test("an unknown evaluation reason is a bug, not a refusal", () => {
  assert.throws(() => new CombinationRefused("x", "nope" as never, ""), RangeError);
});

test("a malformed field or case fails loudly at the seam", () => {
  assert.throws(() => makeField(["id"], [[1], [1]], ["ux"], [1, 2]), /repeats the row/);
  assert.throws(() => makeField(["id"], [[1]], ["ux", "ux"], [1, 2]), /repeats a label/);
  assert.throws(() => makeField(["id"], [[1]], ["ux"], [1, 2]), /values/);
  assert.throws(() => makeCase({ mode: [1], lam: [], saPeriod: [0], damping: [0.05], increments: [makeField(["id"], [[1]], ["ux"], [1])] }), RangeError);
});
