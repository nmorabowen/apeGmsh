// ADR 0145 D2: no mutable module-level state in src/renderer or src/state. A memo is a WeakMap keyed by object
// identity, or a slot an instance (one per viewport) owns; a module slot is shared by every viewport and every fresh
// run in the process, so a stale one hides from O1 (test/contract/scene.test.ts). The module-level state left is
// listed in scripts/adr0145-baseline.json (`moduleState`) and may only go: a new entry fails, and one that is gone
// fails until it is deleted from the list. Read off the TypeScript syntax tree, never a regex. The bindings it reads
// are a file's top-level variables (each name a destructuring binds, too) and the static fields of its top-level
// classes (as `<Class>.<field>`). Four kinds:
//
// - `let`: a top-level `let` or `var`; a static field re-assigned (`C.n++`); a `const` bound to an IIFE whose own
//   body declares a `let` or `var` (a closure counter that lives as long as the module).
// - `mutable`: a binding of a container that something mutates (a `new Map/Set/Array` or typed array, an array or
//   object literal not `as const`, any call's result such as `Object.create(null)` or a factory's, or any name a
//   destructuring `const` binds), or of any other `new` (an instance holds state of its own whatever its methods
//   are named). Mutated means: an assignment, `++`/`--` or `delete` through a property or element of it, a mutating
//   method on it (`set`, `add`, `push`, ... at any depth: `x.a.push()`), or `Object.assign`/`Object.defineProperty`
//   on it, in its own file (a local of the same name shadows it; `this` in a static member is its class) or in any
//   file of src/ or test/ that imports it, through a barrel's re-export too.
// - `weak`: the same, bound to a `new WeakMap/WeakSet`: D2's allowed memo, keyed by an object of the run. Growth
//   here is a visible diff that review checks for its key, not a maintainer-label gate as the other three are.
// - `memo`: a top-level `memoSelector(...)` slot (state/memo.ts: one key, one value, shared by every caller).
//
// What it cannot see, and review covers: a container mutated only through an alias (a holder handed to a
// constructor and written there was caught only because a test wrote it too); an IIFE's local container its
// returned closure writes (only a `let` or `var` at the top of its body is seen); a top-level IIFE statement bound to
// no name, and `export default` of a container; a class's static block's locals; a namespace import's class static
// (`H.C.cache.set()`).

import assert from "node:assert/strict";
import { readdirSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join, posix, relative } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { BASELINE, BASELINE_PATH, MODULE_STATE_KINDS } from "./baseline.ts";

const ts = createRequire(import.meta.url)("typescript") as typeof import("typescript");
const app = fileURLToPath(new URL("../..", import.meta.url));

/** The scanned trees (ADR 0145 D2's scope). */
const TREES = ["src/renderer", "src/state"];
/** The containers listed only when mutated; any other `new` is listed as it stands. */
const CONTAINERS = new Set(["Map", "Set", "WeakMap", "WeakSet", "Array", "Float32Array", "Float64Array", "Int8Array", "Int16Array", "Int32Array", "Uint8Array", "Uint8ClampedArray", "Uint16Array", "Uint32Array", "BigInt64Array", "BigUint64Array"]);
/** The containers keyed by object identity: an entry dies with its key, so a stale one cannot outlive the run that made it. */
const WEAK = new Set(["WeakMap", "WeakSet"]);
/** The methods that change the container they are called on. */
const MUTATORS = new Set(["set", "add", "delete", "clear", "push", "pop", "shift", "unshift", "splice", "sort", "reverse", "fill", "copyWithin"]);

type Kind = "let" | "mutable" | "weak" | "memo";
type Found = Record<Kind, string[]>;

function* tsFiles(dir: string): Generator<string> {
  for (const e of readdirSync(dir, { withFileTypes: true })) {
    const p = join(dir, e.name);
    if (e.isDirectory()) yield* tsFiles(p);
    else if (e.name.endsWith(".ts")) yield p;
  }
}

/** `e` without the wrappers that change no value: parentheses, `as`, `satisfies`, `!`. */
function bare(e: import("typescript").Expression): import("typescript").Expression {
  while (ts.isParenthesizedExpression(e) || ts.isAsExpression(e) || ts.isSatisfiesExpression(e) || ts.isNonNullExpression(e) || ts.isTypeAssertionExpression(e)) e = e.expression;
  return e;
}

const isStatic = (n: import("typescript").Node): boolean => ts.canHaveModifiers(n) && (ts.getModifiers(n) ?? []).some((m) => m.kind === ts.SyntaxKind.StaticKeyword);

/** The top-level class whose static member `this` names at `n` (a static method, accessor, field or block, through arrows); null for any other `this`. */
function staticClassOf(n: import("typescript").Node): string | null {
  for (let p = n.parent; !ts.isSourceFile(p); p = p.parent) {
    if (ts.isArrowFunction(p)) continue;
    if (ts.isFunctionLike(p) || ts.isPropertyDeclaration(p) || ts.isClassStaticBlockDeclaration(p)) {
      const c = p.parent;
      const top = ts.isClassDeclaration(c) && c.name && ts.isSourceFile(c.parent);
      return top && (ts.isClassStaticBlockDeclaration(p) || isStatic(p)) ? c.name!.text : null;
    }
  }
  return null;
}

/**
 * The binding a property/element chain starts at (`a` of `a.b[c].d`, or a top-level class through `this` in its
 * static members), with the chain's property names from the root out (null for a computed one); null for any other
 * expression. `id` is the identifier, null when the root is `this`.
 */
function rootOf(e: import("typescript").Expression): { name: string; id: import("typescript").Identifier | null; path: (string | null)[] } | null {
  const path: (string | null)[] = [];
  for (;;) {
    e = bare(e);
    if (ts.isPropertyAccessExpression(e)) {
      path.unshift(e.name.text);
      e = e.expression;
    } else if (ts.isElementAccessExpression(e)) {
      path.unshift(ts.isStringLiteral(e.argumentExpression) ? e.argumentExpression.text : null);
      e = e.expression;
    } else break;
  }
  if (ts.isIdentifier(e)) return { name: e.text, id: e, path };
  if (e.kind === ts.SyntaxKind.ThisKeyword) {
    const c = staticClassOf(e);
    return c === null ? null : { name: c, id: null, path };
  }
  return null;
}

/** The names a binding (an identifier or a destructuring pattern) declares. */
function boundNames(n: import("typescript").BindingName, out: Set<string>): void {
  if (ts.isIdentifier(n)) out.add(n.text);
  else for (const el of n.elements) if (!ts.isOmittedExpression(el)) boundNames(el.name, out);
}

/** The names a scope node (a block, a function, a `for`, a `catch`) declares directly. */
function declaredIn(scope: import("typescript").Node): Set<string> {
  const out = new Set<string>();
  const statements = ts.isBlock(scope) || ts.isModuleBlock(scope) || ts.isCaseClause(scope) || ts.isDefaultClause(scope) ? scope.statements : null;
  for (const st of statements ?? []) {
    if (ts.isVariableStatement(st)) for (const d of st.declarationList.declarations) boundNames(d.name, out);
    else if ((ts.isFunctionDeclaration(st) || ts.isClassDeclaration(st)) && st.name) out.add(st.name.text);
  }
  if (ts.isFunctionLike(scope)) for (const p of scope.parameters) boundNames(p.name, out);
  if ((ts.isFunctionExpression(scope) || ts.isClassExpression(scope)) && scope.name) out.add(scope.name.text);
  if ((ts.isForStatement(scope) || ts.isForOfStatement(scope) || ts.isForInStatement(scope)) && scope.initializer && ts.isVariableDeclarationList(scope.initializer)) {
    for (const d of scope.initializer.declarations) boundNames(d.name, out);
  }
  if (ts.isCatchClause(scope) && scope.variableDeclaration) boundNames(scope.variableDeclaration.name, out);
  return out;
}

/** Whether `id` names a binding of the module scope (no enclosing function, block or clause declares its name). */
function isModuleBinding(id: import("typescript").Identifier): boolean {
  for (let n: import("typescript").Node = id.parent; !ts.isSourceFile(n); n = n.parent) if (declaredIn(n).has(id.text)) return false;
  return true;
}

/** Every mutation site of a source file: the module-scope binding it starts at and the chain's property names. */
function mutationsOf(src: import("typescript").SourceFile): { name: string; path: (string | null)[] }[] {
  const out: { name: string; path: (string | null)[] }[] = [];
  const at = (e: import("typescript").Expression, through: boolean) => {
    const r = rootOf(e);
    // `x = 1` (a plain re-assignment) is not a mutation of what x holds; `x.p = 1` and `x[i] = 1` are.
    if (r && (through || r.path.length > 0) && (r.id === null || isModuleBinding(r.id))) out.push({ name: r.name, path: r.path });
  };
  const visit = (n: import("typescript").Node): void => {
    if (ts.isBinaryExpression(n) && n.operatorToken.kind >= ts.SyntaxKind.FirstAssignment && n.operatorToken.kind <= ts.SyntaxKind.LastAssignment) {
      if (!ts.isIdentifier(bare(n.left))) at(n.left, false);
    } else if ((ts.isPrefixUnaryExpression(n) || ts.isPostfixUnaryExpression(n)) && (n.operator === ts.SyntaxKind.PlusPlusToken || n.operator === ts.SyntaxKind.MinusMinusToken)) {
      if (!ts.isIdentifier(bare(n.operand))) at(n.operand, false);
    } else if (ts.isDeleteExpression(n)) {
      at(n.expression, false);
    } else if (ts.isCallExpression(n)) {
      const callee = bare(n.expression);
      if (ts.isPropertyAccessExpression(callee) && MUTATORS.has(callee.name.text)) at(callee.expression, true);
      const text = callee.getText(src);
      if ((text === "Object.assign" || text === "Object.defineProperty" || text === "Object.defineProperties" || text === "Reflect.set") && n.arguments[0]) at(n.arguments[0], true);
    }
    ts.forEachChild(n, visit);
  };
  visit(src);
  return out;
}

/** Whether a function's own body (not a nested function's) declares a `let` or `var` at its top: a closure counter once the call runs at load. */
function holdsLet(f: import("typescript").Expression): boolean {
  f = bare(f);
  if (!(ts.isFunctionExpression(f) || ts.isArrowFunction(f)) || !ts.isBlock(f.body)) return false;
  return f.body.statements.some((st) => ts.isVariableStatement(st) && !(st.declarationList.flags & (ts.NodeFlags.Const | ts.NodeFlags.Using)));
}

/**
 * How the scan lists a module-lifetime binding by what initialises it: as it stands (`always`), or only once
 * something mutates it; null for a value that holds no state of its own (a primitive, a function, a literal `as const`).
 */
function kindOf(initializer: import("typescript").Expression, src: import("typescript").SourceFile): { kind: Kind; always: boolean } | null {
  const init = bare(initializer);
  const asConst = ts.isAsExpression(initializer) && initializer.type.getText(src) === "const";
  if (ts.isCallExpression(init)) {
    if (bare(init.expression).getText(src) === "memoSelector") return { kind: "memo", always: true };
    // An IIFE whose body declares a `let`: the closure counter lives as long as the module does.
    if (holdsLet(init.expression)) return { kind: "let", always: true };
    // Any other call's result (`Object.create(null)`, a factory, an IIFE's container) is state once something writes it.
    return { kind: "mutable", always: false };
  }
  if (ts.isNewExpression(init)) {
    const c = init.expression.getText(src);
    if (WEAK.has(c)) return { kind: "weak", always: false };
    return { kind: "mutable", always: !CONTAINERS.has(c) };
  }
  if ((ts.isArrayLiteralExpression(init) || ts.isObjectLiteralExpression(init)) && !asConst) return { kind: "mutable", always: false };
  return null;
}

/**
 * The module-lifetime bindings of one file the scan lists if (candidates) or as (`always`) they stand: top-level
 * variables (each name of a destructuring too), and the static fields of top-level classes as `<Class>.<field>`.
 */
function declarationsOf(src: import("typescript").SourceFile): { name: string; kind: Kind; always: boolean }[] {
  const out: { name: string; kind: Kind; always: boolean }[] = [];
  for (const st of src.statements) {
    if (ts.isClassDeclaration(st) && st.name) {
      for (const m of st.members) {
        if (!ts.isPropertyDeclaration(m) || !isStatic(m)) continue;
        const name = `${st.name.text}.${m.name.getText(src)}`;
        // A static field is a module binding with a class in front: a container one by its initialiser, any other a `let` once re-assigned.
        out.push({ name, ...((m.initializer ? kindOf(m.initializer, src) : null) ?? { kind: "let", always: false }) });
      }
      continue;
    }
    if (!ts.isVariableStatement(st)) continue;
    const flags = st.declarationList.flags;
    for (const d of st.declarationList.declarations) {
      const names = new Set<string>();
      boundNames(d.name, names);
      if (!(flags & (ts.NodeFlags.Const | ts.NodeFlags.Using))) {
        for (const name of names) out.push({ name, kind: "let", always: true });
        continue;
      }
      // A destructured const's names hold whatever the pattern pulled out: state once something writes it.
      if (!ts.isIdentifier(d.name)) {
        for (const name of names) out.push({ name, kind: "mutable", always: false });
        continue;
      }
      const k = d.initializer ? kindOf(d.initializer, src) : null;
      if (k) out.push({ name: d.name.text, ...k });
    }
  }
  return out;
}

/** Resolve an import specifier of `from` to a file of the map (relative specifiers only; a bare package is never ours). */
function resolveSpec(from: string, spec: string, files: ReadonlyMap<string, unknown>): string | null {
  if (!spec.startsWith(".")) return null;
  const p = posix.join(posix.dirname(from), spec);
  for (const c of [p, `${p}.ts`, `${p}/index.ts`]) if (files.has(c)) return c;
  return null;
}

/**
 * The module-level state of `files` (absolute path to text) whose path is under one of `trees`, as `<rel>:<name>`
 * per kind, with the mutations of every file of the map (the scanned trees, and every importer).
 */
export function scanModuleState(files: ReadonlyMap<string, string>, root: string, trees: readonly string[]): Found {
  const srcs = new Map([...files].map(([p, t]) => [p, ts.createSourceFile(p, t, ts.ScriptTarget.Latest, true)]));
  const rel = (p: string) => (p.startsWith(`${root}/`) ? p.slice(root.length + 1) : p);
  const scanned = [...srcs.keys()].filter((p) => trees.some((t) => rel(p).startsWith(`${t}/`)));

  /** What `name` exported by `file` is, through re-exports: the file that declares it and its name there. */
  const origin = (file: string, name: string, seen = new Set<string>()): { file: string; name: string } | null => {
    if (seen.has(`${file}:${name}`)) return null;
    seen.add(`${file}:${name}`);
    const src = srcs.get(file);
    if (!src) return null;
    for (const st of src.statements) {
      if (ts.isVariableStatement(st) && st.modifiers?.some((m) => m.kind === ts.SyntaxKind.ExportKeyword)) {
        for (const d of st.declarationList.declarations) if (ts.isIdentifier(d.name) && d.name.text === name) return { file, name };
      }
      if (ts.isClassDeclaration(st) && st.name?.text === name && st.modifiers?.some((m) => m.kind === ts.SyntaxKind.ExportKeyword)) return { file, name };
      if (ts.isExportDeclaration(st) && !st.isTypeOnly) {
        const target = st.moduleSpecifier && ts.isStringLiteral(st.moduleSpecifier) ? resolveSpec(file, st.moduleSpecifier.text, srcs) : null;
        if (st.exportClause && ts.isNamedExports(st.exportClause)) {
          for (const el of st.exportClause.elements) {
            if (el.name.text !== name) continue;
            const local = (el.propertyName ?? el.name).getText(src);
            if (target) return origin(target, local, seen);
            return { file, name: local };
          }
        } else if (!st.exportClause && target) {
          const o = origin(target, name, seen);
          if (o) return o;
        }
      }
    }
    return null;
  };

  // Every mutation, attributed to the module-level binding it reaches: a file's own, or an import's origin.
  const mutated = new Set<string>();
  for (const [file, src] of srcs) {
    const named = new Map<string, { file: string; name: string }>();
    const spaces = new Map<string, string>();
    for (const st of src.statements) {
      if (!ts.isImportDeclaration(st) || !ts.isStringLiteral(st.moduleSpecifier) || st.importClause?.isTypeOnly) continue;
      const target = resolveSpec(file, st.moduleSpecifier.text, srcs);
      const b = st.importClause?.namedBindings;
      if (!target || !b) continue;
      if (ts.isNamespaceImport(b)) spaces.set(b.name.text, target);
      else for (const el of b.elements) if (!el.isTypeOnly) named.set(el.name.text, { file: target, name: (el.propertyName ?? el.name).getText(src) });
    }
    for (const m of mutationsOf(src)) {
      const space = spaces.get(m.name);
      const path = space !== undefined ? m.path.slice(1) : m.path;
      const head = space !== undefined ? (m.path[0] ?? null) : null;
      const o = space !== undefined ? (head === null ? null : origin(space, head)) : named.has(m.name) ? origin(named.get(m.name)!.file, named.get(m.name)!.name) : { file, name: m.name };
      if (!o) continue;
      mutated.add(`${o.file}:${o.name}`);
      // A class's static field, written through the class (`C.cache.set()`, `C.n++`) or `this` in a static member.
      if (path[0] != null) mutated.add(`${o.file}:${o.name}.${path[0]}`);
    }
  }

  const found: Found = { let: [], mutable: [], weak: [], memo: [] };
  for (const file of scanned) {
    for (const d of declarationsOf(srcs.get(file)!)) if (d.always || mutated.has(`${file}:${d.name}`)) found[d.kind].push(`${rel(file)}:${d.name}`);
  }
  return found;
}

/** Every .ts file of src/ and test/, by absolute path. */
function sources(): Map<string, string> {
  const out = new Map<string, string>();
  for (const tree of ["src", "test"]) for (const f of tsFiles(join(app, tree))) out.set(f.replace(/\\/g, "/"), readFileSync(f, "utf8"));
  return out;
}

const KINDS: readonly Kind[] = MODULE_STATE_KINDS;

test("module-level state in src/renderer and src/state only goes away: let, mutated containers and instances, WeakMaps, memoSelector slots (ADR 0145 D2, D8)", () => {
  const now = scanModuleState(sources(), app.replace(/\\/g, "/").replace(/\/$/, ""), TREES);
  if (process.env["APEGMSH_PRINT_MODULE_STATE"]) writeFileSync(process.env["APEGMSH_PRINT_MODULE_STATE"], JSON.stringify(now, null, 2));
  const none = Object.fromEntries(KINDS.map((k) => [k, []]));
  const added = Object.fromEntries(KINDS.map((k) => [k, now[k].filter((x) => !BASELINE.moduleState[k].includes(x))]));
  const gone = Object.fromEntries(KINDS.map((k) => [k, BASELINE.moduleState[k].filter((x) => !now[k].includes(x))]));
  const file = relative(app, BASELINE_PATH).replace(/\\/g, "/");
  assert.deepEqual(
    { added, gone },
    { added: none, gone: none },
    `added: new module-level state; a memo is a WeakMap keyed by object identity, or a slot one viewport owns (ADR 0145 D2). Listing a let, mutable or memo name in ${file} is a maintainer gate (D8); a weak name is a diff review checks for its key (an object of the run, never a string or number). gone: delete it from ${file}'s moduleState.`,
  );
});

// ---- the scan's own probes --------------------------------------------------------------

const R = "/r";
const scanOf = (files: Record<string, string>) => scanModuleState(new Map(Object.entries(files).map(([p, t]) => [`${R}/${p}`, t])), R, ["src/state"]);

test("the scan lists a top-level let and var, and no const or let inside a function", () => {
  const found = scanOf({ "src/state/a.ts": "let a = 1;\nexport let b: number | null = null;\nvar c = 0;\nconst d = { e: 1 };\nfunction f() { let g = 2; return g; }\nlet h = 1, i = 2;\n" });
  assert.deepEqual(found.let, ["a", "b", "c", "h", "i"].map((n) => `src/state/a.ts:${n}`));
  assert.deepEqual(found.mutable, [], "an object literal nothing mutates is no state");
});

test("the scan lists a const container only when something mutates it, and a memoSelector slot and any other instance always", () => {
  const found = scanOf({
    "src/state/a.ts": [
      "const m = new Map<number, number>();",
      "export function put(k: number) { m.set(k, k); }",
      "const lookup = new Set([1, 2]);",
      "export const has = (k: number) => lookup.has(k);",
      "const w = new WeakMap<object, number>();",
      "export function memo(o: object) { w.set(o, 1); }",
      "const list: number[] = [];",
      "export function grow() { list.push(1); }",
      "const nested = { a: { b: [] as number[] } };",
      "export function deep() { nested.a.b.push(1); }",
      "const counter = { n: 0 };",
      "export function tick() { counter.n++; }",
      "const table = [1, 2, 3] as const;",
      "export const first = () => table[0];",
      "const frozen = { a: 1 };",
      "export const read = () => frozen.a;",
      "const assigned = {};",
      "export function fill() { Object.assign(assigned, { x: 1 }); }",
      "const slot = memoSelector((x: number) => [x] as const, (_k, x) => x);",
      "const inst = new Cache();",
      "const parts = new Map<string, number>();",
      "export function shadow() { const parts = new Map<string, number>(); parts.set('a', 1); return parts; }",
      "const param = new Map<string, number>();",
      "export function byParam(param: Map<string, number>) { param.set('a', 1); }",
    ].join("\n"),
  });
  assert.deepEqual(found.mutable, ["m", "list", "nested", "counter", "assigned", "inst"].map((n) => `src/state/a.ts:${n}`));
  assert.deepEqual(found.weak, ["src/state/a.ts:w"], "a WeakMap is listed in its own kind");
  assert.deepEqual(found.memo, ["src/state/a.ts:slot"]);
});

// #3410 review: each of these was missed by the scan at 93944acf0.
test("the scan lists each name of a top-level destructured let, and a destructured const's name once something writes it", () => {
  const found = scanOf({
    "src/state/a.ts": [
      "let { a, b: [c] } = { a: 1, b: [2] };",
      "let [d, , ...e] = [1, 2, 3];",
      "const { f, g } = { f: new Map<string, number>(), g: new Map<string, number>() };",
      "export function put() { f.set('x', 1); }",
      "export function keep() { a = c; d = 0; }",
    ].join("\n"),
  });
  assert.deepEqual(found.let, ["a", "c", "d", "e"].map((n) => `src/state/a.ts:${n}`));
  assert.deepEqual(found.mutable, ["src/state/a.ts:f"], "g is never written");
});

test("the scan lists a top-level class's static field: a container written through the class, an importer or `this`, and a counter re-assigned", () => {
  const found = scanOf({
    "src/state/a.ts": [
      "export class C {",
      "  static cache = new Map<string, number>();",
      "  static weak = new WeakMap<object, number>();",
      "  static count = 0;",
      "  static #own = [] as number[];",
      "  static readonly table = new Map([[1, 1]]);",
      "  static fresh = new Map<string, number>();",
      "  static byImporter = { n: 0 };",
      "  local = new Map<string, number>();",
      "  static put(o: object) { this.weak.set(o, 1); this.#own.push(1); const f = () => this.count++; f(); }",
      "  grow() { this.local.set('a', 1); }",
      "}",
      "C.cache.set('a', 1);",
      "export function shadow(C: { fresh: Map<string, number> }) { C.fresh.set('b', 1); }",
    ].join("\n"),
    "test/b.test.ts": 'import { C as K } from "../src/state/a.ts";\nK.byImporter.n = 5;\n',
  });
  assert.deepEqual(found.mutable, ["C.cache", "C.#own", "C.byImporter"].map((n) => `src/state/a.ts:${n}`), "an unwritten static, a shadowed one and an instance field are no module state");
  assert.deepEqual(found.weak, ["src/state/a.ts:C.weak"]);
  assert.deepEqual(found.let, ["src/state/a.ts:C.count"]);
});

test("the scan lists an IIFE closure counter, and a call's result written by element assignment (`Object.create(null)`, a factory)", () => {
  const found = scanOf({
    "src/state/a.ts": [
      "export const next = (() => { let n = 0; return () => ++n; })();",
      "export const pure = (() => { const out: number[] = []; for (let i = 0; i < 3; i++) out.push(i); return out; })();",
      "const dict = Object.create(null) as Record<string, number>;",
      "export function put(k: string) { dict[k] = 1; }",
      "const made = makeTable();",
      "export function fill() { made.rows.push(1); }",
      "const read = Object.freeze({ a: 1 });",
      "export const get = () => read.a;",
    ].join("\n"),
  });
  assert.deepEqual(found.let, ["src/state/a.ts:next"]);
  assert.deepEqual(found.mutable, ["dict", "made"].map((n) => `src/state/a.ts:${n}`), "an IIFE that only builds a value, and a call's result nothing writes, are no state");
});

test("the scan sees a holder mutated by an importer: a named import, an alias, a namespace, and through a barrel", () => {
  const found = scanOf({
    "src/state/held.ts": "export const direct = { current: null as number | null };\nexport const aliased = { current: 0 };\nexport const spaced = { current: 0 };\nexport const barrelled = { current: 0 };\nexport const untouched = { current: 0 };\n",
    "src/state/barrel.ts": 'export { barrelled as viaBarrel } from "./held.ts";\nexport * from "./held.ts";\n',
    "test/user.test.ts": [
      'import { direct, aliased as renamed, untouched } from "../src/state/held.ts";',
      'import * as H from "../src/state/held.ts";',
      'import { viaBarrel } from "../src/state/barrel.ts";',
      "direct.current = 1;",
      "renamed.current = 2;",
      "H.spaced.current = 3;",
      "viaBarrel.current = 4;",
      "console.log(untouched.current);",
    ].join("\n"),
  });
  assert.deepEqual(found.mutable, ["direct", "aliased", "spaced", "barrelled"].map((n) => `src/state/held.ts:${n}`));
});

test("the baseline file is read fail closed: an unknown key or a wrong shape throws", async () => {
  const { readBaseline } = await import("./baseline.ts");
  const good = JSON.parse(readFileSync(BASELINE_PATH, "utf8")) as Record<string, unknown>;
  assert.doesNotThrow(() => readBaseline(JSON.stringify(good)));
  assert.throws(() => readBaseline(JSON.stringify({ ...good, plantedPin: 3 })), /unknown keys \[plantedPin\]/);
  assert.throws(() => readBaseline(JSON.stringify({ ...good, known: -1 })), /known is not a count/);
  assert.throws(() => readBaseline(JSON.stringify({ ...good, moduleState: { let: [], mutable: ["a", "a"], weak: [], memo: [] } })), /moduleState\.mutable repeats a name/);
  assert.throws(() => readBaseline(JSON.stringify({ ...good, moduleState: { let: [], mutable: [], memo: [] } })), /missing keys \[weak\]/);
  assert.throws(() => readBaseline(JSON.stringify({ ...good, idle: { "x.h5": 1.5 } })), /idle\.x\.h5 is not a count/);
});

// ---- what O1's in-process fresh run still shares with the live run -----------------------

test("two runs on one file share no plan: planFor's slot is keyed by the declarations, blocks and blobs it reads, never by strings alone (O1's fresh run)", async () => {
  const { opened, until } = await import("../contour/harness.ts");
  const { contourView } = await import("../../src/state/selectors.ts");
  const { planFor } = await import("../../src/state/extrapolation.ts");
  const fx = (name: string) => fileURLToPath(new URL(`../../fixtures/${name}`, import.meta.url));
  /** One run: the solid's node-averaged stress at stage 0 step 0, and the plan the app colours it through. */
  const run = async () => {
    const h = await opened(fx("elem_solid.h5"), fx("elem_solid.results.h5"));
    try {
      for (const e of [
        { type: "setPhase", at: { kind: "results", stage: 0, step: 0 } },
        { type: "setColourBy", by: "contour" },
        { type: "setContourField", field: "stress", component: "stress_xx", source: "element" },
        { type: "setContourGauss", mode: "node" },
      ] as const) {
        h.store.dispatch(e as Parameters<typeof h.store.dispatch>[0]);
      }
      await until(() => contourView(h.store.get()).state === "element", "the element view");
      const v = contourView(h.store.get());
      assert.equal(v.state, "element");
      return { v: v as Parameters<typeof planFor>[0], s: h.store.get(), blobs: h.blobs };
    } finally {
      h.effects.dispose();
    }
  };
  const live = await run();
  const livePlan = planFor(live.v, live.s, live.blobs);
  const fresh = await run();
  assert.equal(fresh.v.joinKey, live.v.joinKey, "precondition: both runs name the same join, so a key of strings alone is the same key");
  assert.notEqual(planFor(fresh.v, fresh.s, fresh.blobs), livePlan, "the fresh run builds its own plan, never the live run's");
  assert.equal(planFor(live.v, live.s, live.blobs), planFor(live.v, live.s, live.blobs), "one run still hits its slot");
});
