// Dead-code scan over src/ (VR0-b). Four counts, each with its names:
//   unreachable   src files not reachable from the entry points of scripts/build.mjs
//   zeroRef       exported declarations with no reference outside their declaration
//   testOnly      exported declarations referenced from test/ but from no other src file
//                 and not inside their own file
//   testHook      the same, but marked by a leading `// test hook` comment line (optionally
//                 `// test hook: <reason>`): a seam the tests need into production behaviour.
//                 The marker changes nothing for a zero-reference export or one src uses.
// Reachability uses `depcruise --output-type json` (type-only imports count, so a
// types-only module an entry point imports is reachable). References come from one
// pass of the TypeScript checker over every identifier of src/ and test/, which gives
// the same sets as the language service's findReferences on each exported declaration
// (checked on a7fe1c8f5) in about 5 s instead of about 60 s.
//
//   node scripts/deadcode.mjs [--root <app dir>] [--json]

import { spawnSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join, relative, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const ts = require("typescript");

const norm = (p) => p.replace(/\\/g, "/");

/** The entry points named in scripts/build.mjs, e.g. "src/main/main.ts". */
export function entryPoints(root) {
  const text = readFileSync(join(root, "scripts", "build.mjs"), "utf8");
  const out = new Set();
  for (const m of text.matchAll(/entryPoints:\s*\[([^\]]*)\]/g)) {
    for (const s of m[1].matchAll(/"([^"]+)"/g)) out.add(s[1]);
  }
  return [...out].sort();
}

export function unreachableFiles(root) {
  const entries = entryPoints(root);
  const bin = join(here, "..", "node_modules", "dependency-cruiser", "bin", "dependency-cruiser.mjs");
  const args = [bin, "--no-config", "--ts-pre-compilation-deps", "--ts-config", "tsconfig.json", "--output-type", "json", "src"];
  const r = spawnSync(process.execPath, args, { cwd: root, encoding: "utf8", maxBuffer: 256 * 1024 * 1024 });
  if (r.status !== 0 && !r.stdout) throw new Error(`depcruise failed: ${r.stderr}`);
  const mods = JSON.parse(r.stdout).modules;
  const deps = new Map(mods.map((m) => [norm(m.source), m.dependencies.map((d) => norm(d.resolved))]));
  for (const e of entries) if (!deps.has(e)) throw new Error(`entry point not in the module graph: ${e}`);
  const seen = new Set();
  const stack = [...entries];
  while (stack.length) {
    const f = stack.pop();
    if (seen.has(f)) continue;
    seen.add(f);
    for (const d of deps.get(f) ?? []) if (deps.has(d) && !seen.has(d)) stack.push(d);
  }
  return [...deps.keys()].filter((f) => !seen.has(f)).sort();
}

/** True when the statement holding `decl` has a leading comment line `// test hook` (or `// test hook: reason`). */
function hasTestHookMarker(decl, sf) {
  let stmt = decl;
  while (stmt.parent && !ts.isSourceFile(stmt.parent) && !ts.isModuleBlock(stmt.parent)) stmt = stmt.parent;
  const text = sf.text;
  for (const r of ts.getLeadingCommentRanges(text, stmt.getFullStart()) ?? []) {
    if (r.kind !== ts.SyntaxKind.SingleLineCommentTrivia) continue;
    if (/^\/\/\s*test hook(?::.*)?\s*$/.test(text.slice(r.pos, r.end))) return true;
  }
  return false;
}

export function exportReferences(root) {
  const cfg = ts.getParsedCommandLineOfConfigFile(join(root, "tsconfig.json"), {}, {
    ...ts.sys,
    onUnRecoverableConfigFileDiagnostic: (d) => {
      throw new Error(String(d.messageText));
    },
  });
  const program = ts.createProgram(cfg.fileNames, cfg.options);
  const checker = program.getTypeChecker();
  const rootN = norm(root);
  const rel = (f) => relative(rootN, norm(f)).replace(/\\/g, "/");
  const resolveSym = (sym) => {
    if (sym && sym.flags & ts.SymbolFlags.Alias) {
      try {
        return checker.getAliasedSymbol(sym);
      } catch {
        return sym;
      }
    }
    return sym;
  };
  // symbol -> files holding a reference to it (a declaration's own name excluded)
  const refs = new Map();
  const note = (sym, file) => {
    if (!sym) return;
    const key = sym.declarations?.[0] ?? sym;
    let set = refs.get(key);
    if (!set) refs.set(key, (set = new Set()));
    set.add(file);
  };
  for (const sf of program.getSourceFiles()) {
    const file = rel(sf.fileName);
    if (!file.startsWith("src/") && !file.startsWith("test/")) continue;
    const visit = (node) => {
      if (ts.isIdentifier(node)) {
        const parent = node.parent;
        const isDeclName =
          parent && ts.getNameOfDeclaration(parent) === node && !ts.isExportSpecifier(parent) && !ts.isImportSpecifier(parent);
        if (!isDeclName) {
          let sym = checker.getSymbolAtLocation(node);
          if (parent && ts.isShorthandPropertyAssignment(parent) && parent.name === node) {
            sym = checker.getShorthandAssignmentValueSymbol(parent) ?? sym;
          }
          note(resolveSym(sym), file);
        }
        // `const { x } = await import("./m.ts")` names the module's export x
        if (parent && ts.isBindingElement(parent) && ts.isObjectBindingPattern(parent.parent) && (parent.propertyName ?? parent.name) === node) {
          note(resolveSym(checker.getTypeAtLocation(parent.parent).getProperty(node.text)), file);
        }
      }
      ts.forEachChild(node, visit);
    };
    visit(sf);
  }
  const zeroRef = [];
  const testOnly = [];
  const testHook = [];
  for (const sf of program.getSourceFiles()) {
    const file = rel(sf.fileName);
    if (!file.startsWith("src/")) continue;
    const modSym = checker.getSymbolAtLocation(sf);
    if (!modSym) continue;
    for (const exp of checker.getExportsOfModule(modSym)) {
      const sym = resolveSym(exp);
      const decl = (sym.declarations ?? []).find((d) => d.getSourceFile() === sf);
      if (!decl || ts.isExportAssignment(decl)) continue; // a re-export of another module's declaration
      const files = refs.get(decl) ?? new Set();
      const inSame = files.has(file);
      const inSrc = [...files].some((f) => f !== file && f.startsWith("src/"));
      const inTest = [...files].some((f) => f.startsWith("test/"));
      const name = `${file}:${exp.getName()}`;
      if (!inSame && !inSrc && !inTest) zeroRef.push(name);
      else if (!inSame && !inSrc && inTest) (hasTestHookMarker(decl, sf) ? testHook : testOnly).push(name);
    }
  }
  return { zeroRef: zeroRef.sort(), testOnly: testOnly.sort(), testHook: testHook.sort() };
}

export function scan(root) {
  const { zeroRef, testOnly, testHook } = exportReferences(root);
  return { unreachable: unreachableFiles(root), zeroRef, testOnly, testHook };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const i = process.argv.indexOf("--root");
  const root = resolve(i >= 0 ? process.argv[i + 1] : join(here, ".."));
  const r = scan(root);
  if (process.argv.includes("--json")) {
    process.stdout.write(JSON.stringify(r, null, 2) + "\n");
  } else {
    for (const [k, v] of Object.entries(r)) {
      console.log(`${k}: ${v.length}`);
      for (const n of v) console.log(`  ${n}`);
    }
  }
}
