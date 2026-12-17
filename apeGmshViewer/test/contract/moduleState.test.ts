// ADR 0145 D2: no mutable module-level state in src/renderer or src/state. A memo is a WeakMap keyed by object
// identity, or a slot an instance (one per viewport) owns; a module `let` is shared by every viewport and every
// fresh run in the process, so a stale one hides from O1 (test/contract/scene.test.ts). The `let` (and `var`)
// statements at the top level of those two trees are listed here and may only go: a new one fails, and one that
// is gone fails until it is deleted from the list. Read off the TypeScript syntax tree, not a regex.

import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join, relative } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

const ts = createRequire(import.meta.url)("typescript") as typeof import("typescript");
const app = fileURLToPath(new URL("../..", import.meta.url));

/**
 * The module-level `let`s left, as `<file>:<name>`. May only shrink (ADR 0145 D8): delete an entry when its `let`
 * goes. The memos of caps.ts, contour.ts and lineDiagram3D.ts are ADR 0145 D2's list; S2b removes them.
 */
const MODULE_LETS: readonly string[] = [
  "src/renderer/app.ts:combine",
  "src/renderer/caps.ts:tableMemo",
  "src/renderer/caps.ts:subsetMemo",
  "src/renderer/contour.ts:columnMemo",
  "src/renderer/contour.ts:joinMemo",
  "src/renderer/contour.ts:femMemo",
  "src/renderer/contour.ts:cornerMemo",
  "src/renderer/loads.ts:twin",
  "src/state/lineDiagram3D.ts:nextObjId",
  "src/state/lineDiagram3D.ts:lastLineDiagram3DCache",
  "src/state/lineDiagram3D.ts:lineDiagram3DBuildCount",
];

function* tsFiles(dir: string): Generator<string> {
  for (const e of readdirSync(dir, { withFileTypes: true })) {
    const p = join(dir, e.name);
    if (e.isDirectory()) yield* tsFiles(p);
    else if (e.name.endsWith(".ts")) yield p;
  }
}

/** Every top-level `let` or `var` binding of a source text, by name (a `const`, and a binding inside a function, are not). */
function moduleLets(file: string, text: string): string[] {
  const src = ts.createSourceFile(file, text, ts.ScriptTarget.Latest, false);
  const names: string[] = [];
  for (const st of src.statements) {
    if (!ts.isVariableStatement(st) || st.declarationList.flags & (ts.NodeFlags.Const | ts.NodeFlags.Using)) continue;
    for (const d of st.declarationList.declarations) names.push(d.name.getText(src));
  }
  return names;
}

function observed(): string[] {
  const out: string[] = [];
  for (const tree of ["src/renderer", "src/state"]) {
    for (const f of tsFiles(join(app, tree))) {
      const rel = relative(app, f).replace(/\\/g, "/");
      for (const name of moduleLets(f, readFileSync(f, "utf8"))) out.push(`${rel}:${name}`);
    }
  }
  return out;
}

test("module-level let in src/renderer and src/state only goes away (ADR 0145 D2)", () => {
  const now = observed();
  const added = now.filter((x) => !MODULE_LETS.includes(x));
  const gone = MODULE_LETS.filter((x) => !now.includes(x));
  assert.deepEqual(added, [], "new module-level state: a memo is a WeakMap keyed by object identity, or a slot one viewport owns (ADR 0145 D2)");
  assert.deepEqual(gone, [], "gone: delete these from MODULE_LETS");
});

test("the module-let scan sees a top-level let and var, and not a const or a let inside a function", () => {
  const text = "let a = 1;\nexport let b: number | null = null;\nvar c = 0;\nconst d = { e: 1 };\nfunction f() { let g = 2; return g; }\nlet h = 1, i = 2;\n";
  const names = moduleLets("probe.ts", text);
  assert.deepEqual(names, ["a", "b", "c", "h", "i"]);
});
