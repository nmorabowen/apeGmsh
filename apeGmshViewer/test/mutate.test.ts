// The nightly check that the tests catch bugs (scripts/mutate.ts): its own rules, and that every planted bug still
// fits the code it breaks.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { applied, bugsOf, changedLines, pick, plantedBug, report, testFiles, type Bug, type Outcome, type Planted } from "../scripts/mutate.ts";

const read = (file: string): string => readFileSync(new URL(`../${file}`, import.meta.url), "utf8");

test("every planted bug still fits the code it breaks, exactly once", () => {
  const planted = JSON.parse(read("test/planted.json")) as Planted[];
  assert.ok(planted.length > 0);
  for (const p of planted) {
    const source = read(p.file);
    assert.notEqual(applied(source, plantedBug(p, source)), source, p.name);
  }
  assert.throws(() => plantedBug({ name: "gone", file: "a.ts", from: "x", to: "" }, "y"), /matches nowhere/);
  assert.throws(() => plantedBug({ name: "twice", file: "a.ts", from: "x", to: "" }, "x x"), /more than once/);
});

test("this file is not one of the tests that may catch a bug: it fails on every planted one", () => {
  const files = testFiles();
  assert.ok(!files.includes("test/mutate.test.ts"));
  assert.ok(files.includes("test/contract/layers.test.ts") && files.length > 100, `${files.length} files`);
  assert.ok(files[0]!.startsWith("test/contract/"));
});

test("each kind of bug is made once, and never in a message or a guard that throws", () => {
  const made = (s: string): string[] => bugsOf("a.ts", s).map((b) => applied(s, b));
  assert.deepEqual(made("draw(x);"), [";"]);
  assert.deepEqual(made("mesh.visible = on;"), [";"]);
  assert.deepEqual(made("if (a) b = 1;"), ["if (false) b = 1;"]);
  assert.deepEqual(made("const c = a && b;"), ["const c = (a);"]);
  assert.deepEqual(made("const c = a - b;"), ["const c = a + b;"]);
  assert.deepEqual(made("const c = a * b;"), ["const c = a / b;"]);
  assert.deepEqual(made("const key = [a, b];"), ["const key = [b];", "const key = [a, ];"]);
  assert.deepEqual(made("const o = { ...a };"), ["const o = { ...{} };"]);
  for (const s of ["if (bad) throw new Error(`no ${a - b}`);", "geometry.dispose();", "console.log(a);", "const v = [1, 2, 3];"]) assert.deepEqual(made(s), [], s);
});

test("changed lines come first, at most two thirds, and one seed gives one choice", () => {
  const diff = "+++ b/src/a.ts\n@@ -1 +2,2 @@\n+x\n+y\n@@ -9,2 +11,0 @@\n+++ b/src/b.ts\n@@ -0,0 +5 @@\n+z\n";
  const changed = changedLines(diff);
  assert.deepEqual([...changed].map(([f, l]) => [f, [...l]]), [["src/a.ts", [2, 3]], ["src/b.ts", [5]]]);
  const bugs: Bug[] = Array.from({ length: 60 }, (_, i) => ({ file: i % 2 ? "src/a.ts" : "src/c.ts", line: (i % 5) + 1, what: "", start: i, end: i, text: "" }));
  const got = pick(bugs, changed, 9, 7);
  assert.deepEqual(got.map((g) => g.kind), [...Array(6).fill("changed"), ...Array(3).fill("sampled")]);
  assert.ok(got.every((g) => (g.kind === "changed") === (g.bug.file === "src/a.ts" && [2, 3].includes(g.bug.line))));
  assert.equal(new Set(got.map((g) => g.bug.start)).size, 9);
  assert.deepEqual(pick(bugs, changed, 9, 7), got);
  assert.notDeepEqual(pick(bugs, changed, 9, 8), got);
  assert.equal(pick(bugs, new Map(), 9, 7).length, 9, "nothing changed: all nine from everywhere");
});

test("the report counts every run and names what was missed", () => {
  const o = (kind: Outcome["kind"], verdict: Outcome["verdict"]): Outcome => ({ kind, verdict, name: "a call left out", file: "src/a.ts", line: 3, by: "", before: "a |\n b", after: ";" });
  const md = report([{ outcomes: [o("planted", "caught"), o("changed", "missed")], notRun: 2 }, { outcomes: [o("planted", "missed")], notRun: 0 }]);
  assert.match(md, /^3 bugs tried, 1 caught, 2 missed\.\n/);
  assert.match(md, /2 more were picked and not tried/);
  assert.match(md, /Known bugs the tests no longer catch[\s\S]*src\/a\.ts:3 \| a call left out \| `a \\\| b` \| `;`[\s\S]*Missed in code that changed lately/);
  assert.doesNotMatch(md, /Missed elsewhere/);
});
