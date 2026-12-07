// The dead-code ratchet (VR0-b): scripts/deadcode.mjs counts unreachable files,
// zero-reference exports, test-only exports, marked test hooks and single-file exports (inFileOnly,
// ratcheted from VR5-f3; inFileOnlyForwarded stays report-only) over src/, and scripts/deadcode-baseline.json
// pins the counts and the frozen name sets. Each count may fall, never rise, and no new name
// may appear. Lowering the baseline is allowed in any later PR that removes dead code; raising
// it is a maintainer gate (PROGRAM.md section 4).

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { cpSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

const app = fileURLToPath(new URL("..", import.meta.url));
const KINDS = ["unreachable", "zeroRef", "testOnly", "testHook", "inFileOnly"] as const;
type Kind = (typeof KINDS)[number];
type Scan = Record<Kind, string[]>;

function scan(root: string): Scan {
  const r = spawnSync(process.execPath, [join(app, "scripts", "deadcode.mjs"), "--root", root, "--json"], {
    encoding: "utf8",
    maxBuffer: 64 * 1024 * 1024,
  });
  assert.equal(r.status, 0, r.stderr);
  return JSON.parse(r.stdout) as Scan;
}

const baseline = JSON.parse(readFileSync(join(app, "scripts", "deadcode-baseline.json"), "utf8")) as {
  counts: Record<Kind, number>;
  names: Scan;
};

/** What the ratchet refuses: a count above its baseline, or a name the baseline does not hold. */
function violations(current: Scan): string[] {
  const out: string[] = [];
  for (const k of KINDS) {
    if (current[k].length > baseline.counts[k]) out.push(`${k}: ${current[k].length} > baseline ${baseline.counts[k]}`);
    for (const n of current[k]) if (!baseline.names[k].includes(n)) out.push(`${k}: new ${n}`);
  }
  return out;
}

test("the baseline's counts are the lengths of its name sets", () => {
  for (const k of KINDS) assert.equal(baseline.names[k].length, baseline.counts[k], k);
});

test("dead code does not exceed the baseline, and no new name appears", () => {
  const cur = scan(app);
  assert.deepEqual(violations(cur), [], "new dead code: delete it, or use it (raising the baseline is a maintainer gate)");
});

test("a planted unreachable file, zero-reference export and test-only export each fail the ratchet", () => {
  // Inside the app directory so the copy resolves node_modules by walking up; removed in finally.
  const dir = mkdtempSync(join(app, ".deadcode-"));
  try {
    for (const d of ["src", "test", "scripts"]) cpSync(join(app, d), join(dir, d), { recursive: true });
    cpSync(join(app, "tsconfig.json"), join(dir, "tsconfig.json"));
    mkdirSync(join(dir, "src", "planted"));
    writeFileSync(join(dir, "src", "planted", "orphan.ts"), "export const plantedZeroRef = 1;\n");
    writeFileSync(join(dir, "src", "planted", "viaTest.ts"), "export const plantedTestOnly = 2;\n");
    writeFileSync(
      join(dir, "test", "plantedUse.ts"),
      'import { plantedTestOnly } from "../src/planted/viaTest.ts";\nexport const used = plantedTestOnly;\n',
    );
    const cur = scan(dir);
    assert.ok(cur.unreachable.includes("src/planted/orphan.ts"), "unreachable file not reported");
    assert.ok(cur.zeroRef.includes("src/planted/orphan.ts:plantedZeroRef"), "zero-reference export not reported");
    assert.ok(cur.testOnly.includes("src/planted/viaTest.ts:plantedTestOnly"), "test-only export not reported");
    const v = violations(cur);
    for (const k of ["unreachable", "zeroRef", "testOnly"] as const) assert.ok(v.some((s) => s.startsWith(`${k}: `)), `the ratchet did not fail on ${k}: ${v.join("; ")}`);
    assert.ok(v.some((s) => s.includes(" > baseline ")), "a count above its baseline is not reported");
  } finally {
    rmSync(dir, { recursive: true, force: true, maxRetries: 5 });
  }
});

test("a marked test-only export lands in testHook, not testOnly; the marker does not hide a zero-reference export", () => {
  const dir = mkdtempSync(join(app, ".deadcode-"));
  try {
    for (const d of ["src", "test", "scripts"]) cpSync(join(app, d), join(dir, d), { recursive: true });
    cpSync(join(app, "tsconfig.json"), join(dir, "tsconfig.json"));
    mkdirSync(join(dir, "src", "planted"));
    writeFileSync(
      join(dir, "src", "planted", "hooks.ts"),
      [
        "/** Doc. */",
        "// test hook: the test needs this seam",
        "export const plantedHook = 1;",
        "// test hook",
        "export function plantedBareHook(): number { return 2; }",
        "// test hook: nothing uses it at all",
        "export const plantedMarkedZeroRef = 3;",
        "export const plantedUnmarked = 4;",
        "/**",
        " * // test hook: inside a doc block",
        " */",
        "export const plantedInJsdoc = 5;",
        "export const plantedPrev = 6; // test hook: trailing comment of the line above",
        "export const plantedTrailing = 7;",
        "",
      ].join("\n"),
    );
    writeFileSync(
      join(dir, "test", "plantedUse.ts"),
      'import { plantedHook, plantedBareHook, plantedUnmarked, plantedInJsdoc, plantedTrailing } from "../src/planted/hooks.ts";\nexport const used = [plantedHook, plantedBareHook(), plantedUnmarked, plantedInJsdoc, plantedTrailing];\n',
    );
    const cur = scan(dir);
    assert.ok(cur.testHook.includes("src/planted/hooks.ts:plantedHook"), "marked export not in testHook");
    assert.ok(cur.testHook.includes("src/planted/hooks.ts:plantedBareHook"), "bare marker not honoured");
    assert.ok(!cur.testOnly.includes("src/planted/hooks.ts:plantedHook"), "marked export still in testOnly");
    assert.ok(cur.testOnly.includes("src/planted/hooks.ts:plantedUnmarked"), "unmarked export left testOnly");
    assert.ok(cur.testOnly.includes("src/planted/hooks.ts:plantedInJsdoc"), "a test hook inside a JSDoc block was honoured");
    assert.ok(cur.testOnly.includes("src/planted/hooks.ts:plantedTrailing"), "a trailing comment on the line above was honoured");
    assert.ok(cur.zeroRef.includes("src/planted/hooks.ts:plantedMarkedZeroRef"), "the marker hid a zero-reference export");
    assert.ok(violations(cur).includes("testHook: new src/planted/hooks.ts:plantedHook"), "a new test hook does not fail the ratchet");
  } finally {
    rmSync(dir, { recursive: true, force: true, maxRetries: 5 });
  }
});

test("a re-export is not a use: the question passes through every barrel to its importers (#3214, #3220)", async (t) => {
  const dir = mkdtempSync(join(app, ".deadcode-"));
  try {
    for (const d of ["src", "test", "scripts"]) cpSync(join(app, d), join(dir, d), { recursive: true });
    cpSync(join(app, "tsconfig.json"), join(dir, "tsconfig.json"));
    const p = join(dir, "src", "planted");
    mkdirSync(p);
    writeFileSync(
      join(p, "leaf.ts"),
      [
        "export const plantedOnce = 1;",
        "export const plantedLocal = 2;",
        "export const plantedTwice = 3;",
        "export const plantedStar = 4;",
        "export const plantedForwardedOnly = 5;",
        "export const plantedSrcUsed = 6;",
        "export const plantedNamespace = 7;",
        "export const plantedBodyUse = 8;",
        "export const plantedShorthand = 9;",
        "",
      ].join("\n"),
    );
    // barrel one: named re-exports, and an import forwarded by a local `export { }`
    writeFileSync(
      join(p, "barrelA.ts"),
      [
        'export { plantedOnce, plantedTwice, plantedStar, plantedForwardedOnly, plantedSrcUsed, plantedNamespace } from "./leaf.ts";',
        'import { plantedLocal } from "./leaf.ts";',
        "export { plantedLocal };",
        "",
      ].join("\n"),
    );
    // barrel two forwards barrel one by name; barrelStar forwards it with `export *`
    writeFileSync(join(p, "barrelB.ts"), 'export { plantedTwice } from "./barrelA.ts";\n');
    writeFileSync(join(p, "barrelStar.ts"), 'export * from "./barrelA.ts";\n');
    // a barrel that forwards two imports and also uses them in its own body, once as a shorthand property
    writeFileSync(
      join(p, "barrelBody.ts"),
      [
        'import { plantedBodyUse, plantedShorthand } from "./leaf.ts";',
        "export { plantedBodyUse, plantedShorthand };",
        "export const plantedBodyHolder = plantedBodyUse + 1;",
        "export const plantedShorthandHolder = { plantedShorthand };",
        "",
      ].join("\n"),
    );
    writeFileSync(
      join(p, "user.ts"),
      [
        'import { plantedSrcUsed } from "./barrelStar.ts";',
        'import * as B from "./barrelA.ts";',
        "export const plantedUser = plantedSrcUsed + B.plantedNamespace;",
        "",
      ].join("\n"),
    );
    writeFileSync(
      join(dir, "test", "plantedUse.ts"),
      [
        'import { plantedOnce, plantedLocal } from "../src/planted/barrelA.ts";',
        'import { plantedTwice } from "../src/planted/barrelB.ts";',
        'import { plantedStar, plantedSrcUsed } from "../src/planted/barrelStar.ts";',
        "export const used = [plantedOnce, plantedLocal, plantedTwice, plantedStar, plantedSrcUsed];",
        "",
      ].join("\n"),
    );
    const cur = scan(dir);
    const leaf = (n: string) => `src/planted/leaf.ts:${n}`;
    const missing = (k: Kind, names: string[]) => names.filter((n) => !cur[k].includes(leaf(n)));
    await t.test("a test-only export re-exported once stays testOnly", () => {
      // plantedOnce: `export { x } from`; plantedLocal: `import { x }; export { x }`
      assert.deepEqual(missing("testOnly", ["plantedOnce", "plantedLocal"]), [], "a barrel hid these from testOnly");
    });
    await t.test("a test-only export re-exported through two barrels stays testOnly", () => {
      // plantedTwice: two named re-exports; plantedStar: a named re-export behind `export *`
      assert.deepEqual(missing("testOnly", ["plantedTwice", "plantedStar"]), [], "a barrel chain hid these from testOnly");
    });
    await t.test("an export only a barrel forwards stays zeroRef", () => {
      assert.deepEqual(missing("zeroRef", ["plantedForwardedOnly"]), [], "the barrel counted as a reference");
    });
    const reported = (names: string[]) => KINDS.flatMap((k) => names.filter((n) => cur[k].includes(leaf(n))).map((n) => `${k}: ${n}`));
    await t.test("an export src imports through a barrel is used", () => {
      assert.deepEqual(reported(["plantedSrcUsed"]), []);
    });
    await t.test("an export src reads as a namespace member through a barrel (B.x) is used", () => {
      assert.deepEqual(reported(["plantedNamespace"]), []);
    });
    await t.test("a forwarded import the barrel's own body uses is used", () => {
      assert.deepEqual(reported(["plantedBodyUse"]), []);
    });
    await t.test("a forwarded import the barrel's own body uses as a shorthand property is used", () => {
      assert.deepEqual(reported(["plantedShorthand"]), []);
    });
  } finally {
    rmSync(dir, { recursive: true, force: true, maxRetries: 5 });
  }
});

test("an export used only in its own file is inFileOnly; a test or src use, or a named barrel forward, changes that (VR5-f); a new one fails the ratchet (VR5-f3)", () => {
  const dir = mkdtempSync(join(app, ".deadcode-"));
  try {
    for (const d of ["src", "test", "scripts"]) cpSync(join(app, d), join(dir, d), { recursive: true });
    cpSync(join(app, "tsconfig.json"), join(dir, "tsconfig.json"));
    const p = join(dir, "src", "planted");
    mkdirSync(p);
    writeFileSync(
      join(p, "leaf.ts"),
      [
        "export const plantedSolo = 1;",
        "export const plantedTested = 2;",
        "export const plantedImported = 3;",
        "export const plantedForwarded = 4;",
        "export const plantedLocalForward = 5;",
        "export const plantedStarred = 6;",
        "export const plantedHolder = [plantedSolo, plantedTested, plantedImported, plantedForwarded, plantedLocalForward, plantedStarred];",
        "",
      ].join("\n"),
    );
    writeFileSync(
      join(p, "barrel.ts"),
      [
        'export { plantedForwarded } from "./leaf.ts";',
        'import { plantedLocalForward } from "./leaf.ts";',
        "export { plantedLocalForward };",
        'export * from "./leaf.ts";',
        "",
      ].join("\n"),
    );
    writeFileSync(join(p, "user.ts"), 'import { plantedImported } from "./leaf.ts";\nexport const plantedUser = plantedImported;\n');
    writeFileSync(join(dir, "test", "plantedUse.ts"), 'import { plantedTested } from "../src/planted/leaf.ts";\nexport const used = plantedTested;\n');
    const cur = scan(dir) as Scan & { inFileOnlyForwarded?: string[] };
    const leaf = (list: string[] | undefined) => (list ?? []).filter((n) => n.startsWith("src/planted/leaf.ts:")).map((n) => n.slice("src/planted/leaf.ts:".length));
    assert.deepEqual(leaf(cur.inFileOnly), ["plantedSolo", "plantedStarred"], "inFileOnly");
    assert.deepEqual(leaf(cur.inFileOnlyForwarded), ["plantedForwarded", "plantedLocalForward"], "inFileOnlyForwarded");
    // plantedTested is also used in its own file and by a test: public for the test, so in no list
    assert.ok(!leaf(cur.inFileOnly).includes("plantedTested") && !leaf(cur.inFileOnlyForwarded).includes("plantedTested"), "a test use is not inFileOnly");
    const v = violations(cur).filter((s) => s.startsWith("inFileOnly: ") && s.includes("src/planted/leaf.ts:"));
    assert.deepEqual(
      v,
      ["inFileOnly: new src/planted/leaf.ts:plantedSolo", "inFileOnly: new src/planted/leaf.ts:plantedStarred"],
      "inFileOnly is a ratchet; inFileOnlyForwarded is not",
    );
  } finally {
    rmSync(dir, { recursive: true, force: true, maxRetries: 5 });
  }
});
