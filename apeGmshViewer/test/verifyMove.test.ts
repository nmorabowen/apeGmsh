// scripts/verify_move.mjs proves a TypeScript move changed no declaration body.
// Each case plants files in a temporary git repo, commits the base, edits the
// worktree, and runs the script with --head WORKTREE.

import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

const script = fileURLToPath(new URL("../scripts/verify_move.mjs", import.meta.url));

function git(cwd: string, ...args: string[]): void {
  execFileSync("git", ["-c", "user.name=t", "-c", "user.email=t@t", ...args], { cwd, stdio: "ignore" });
}

function scenario(base: Record<string, string>, head: Record<string, string>): { status: number | null; out: string } {
  const dir = mkdtempSync(join(tmpdir(), "verifymove-"));
  try {
    git(dir, "init", "-q");
    mkdirSync(join(dir, "src"));
    for (const [f, t] of Object.entries(base)) writeFileSync(join(dir, "src", f), t);
    git(dir, "add", "-A");
    git(dir, "commit", "-q", "-m", "base");
    for (const f of Object.keys(base)) rmSync(join(dir, "src", f));
    for (const [f, t] of Object.entries(head)) writeFileSync(join(dir, "src", f), t);
    const r = spawnSync(process.execPath, [script, "--base", "HEAD", "--head", "WORKTREE", "src"], { cwd: dir, encoding: "utf8" });
    return { status: r.status, out: r.stdout + r.stderr };
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

const A = `import { x } from "./x.ts";\n// keep\nexport function f(n: number): number {\n  return n * 3 + 1; // trailing\n}\nexport const K = 5;\n`;

test("a function moved between files, with only its imports and comments changed, passes", () => {
  const r = scenario(
    { "a.ts": A + "export const g = 2;\n" },
    { "a.ts": "export const g = 2;\n", "b.ts": `import { y } from "./y.ts";\n/* moved */\nfunction f(n: number): number { return n*3+1; }\nconst K = 5;\n` },
  );
  assert.equal(r.status, 0, r.out);
});

test("one changed literal in a moved body fails and names the declaration", () => {
  const r = scenario(
    { "a.ts": A },
    { "b.ts": A.replace("n * 3", "n * 4") },
  );
  assert.equal(r.status, 1, r.out);
  assert.match(r.out, /changed: f /);
});

test("a dropped declaration fails and names it", () => {
  const r = scenario({ "a.ts": A }, { "a.ts": A.replace("export const K = 5;\n", "") });
  assert.equal(r.status, 1, r.out);
  assert.match(r.out, /removed: K /);
});

test("a changed class method fails and names Class.method, not the class", () => {
  const C = "export class C {\n  a = 1;\n  m(): number { return this.a + 1; }\n  n(): number { return 2; }\n}\n";
  const r = scenario({ "a.ts": C }, { "a.ts": C.replace("this.a + 1", "this.a + 2") });
  assert.equal(r.status, 1, r.out);
  assert.match(r.out, /changed: C\.m /);
  assert.doesNotMatch(r.out, /C\.n/);
  assert.doesNotMatch(r.out, /changed: C /);
});

test("a class method moved with its class passes; a header change fails", () => {
  const C = "export class C extends B {\n  m(): number { return 1; }\n}\n";
  assert.equal(scenario({ "a.ts": C }, { "z.ts": C }).status, 0);
  assert.equal(scenario({ "a.ts": C }, { "z.ts": C.replace("extends B", "extends D") }).status, 1);
});

test("types, interfaces and enums are compared", () => {
  const T = "export interface I { a: number }\nexport type U = 'a' | 'b';\nexport enum E { X, Y }\n";
  assert.equal(scenario({ "a.ts": T }, { "b.ts": T }).status, 0);
  assert.equal(scenario({ "a.ts": T }, { "b.ts": T.replace("'b'", "'c'") }).status, 1);
  assert.equal(scenario({ "a.ts": T }, { "b.ts": T.replace("Y", "Z") }).status, 1);
});

test("a duplicated declaration is not a match for one", () => {
  const r = scenario({ "a.ts": A }, { "a.ts": A, "b.ts": A });
  assert.equal(r.status, 1, r.out);
});

test("a file that does not parse exits 2", () => {
  const r = scenario({ "a.ts": A }, { "a.ts": "export function (((" });
  assert.equal(r.status, 2, r.out);
});
