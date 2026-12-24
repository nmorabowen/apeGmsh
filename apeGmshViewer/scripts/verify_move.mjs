// verify_move: prove a TypeScript code move changed no declaration body.
// The analogue of scripts/verify_move.py (plan_apegmshviewer_remediation_2026-12 §3 VR0).
//
// Every top-level function, class, const/let/var, interface, type alias, enum and
// namespace under the given paths becomes a (name, normalised text) entry. The
// text is the declaration's leaf tokens joined by single spaces: comments,
// whitespace and positions are dropped, and the `export` / `default` / `declare`
// modifiers are dropped. A class entry covers its header and heritage; each of
// its members is a separate `Class.member` entry (`Class.get x` for accessors).
// The multiset of entries must be identical between base and head, so a
// declaration that moved between files still matches.
//
//   node scripts/verify_move.mjs --base origin/main --head WORKTREE src
//
// Paths are files or directories (recursed for .ts/.tsx/.mts/.cts, not .d.ts),
// relative to the current directory, and must cover both the source and the
// destination of the move. --head is a git revision or WORKTREE. Revisions are
// read with `git show`, never checked out. Exit 0 identical, 1 declarations
// added/removed/changed, 2 usage or parse error. --json prints JSON.
//
// What it cannot see (a green run is necessary, not sufficient):
//   * line endings are normalised to LF before parsing (a worktree under
//     autocrlf differs from `git show` inside template literals);
//   * import-time ordering: top-level statements that run on load (calls,
//     registrations, side-effect imports) are not compared, so a move can
//     reorder them;
//   * imports and re-exports (`import`, `export { x }`, `export * from`) are
//     ignored: a moved body whose names no longer resolve is tsc's job
//     (`npm run typecheck`), not this script's;
//   * module-relative meaning: `import.meta`, `__dirname`, `__filename` and
//     relative dynamic `import()` evaluate differently in another directory,
//     and the tokens are identical;
//   * declaration merging and shadowing: the same name moved into a file that
//     already declares it is compared as a multiset, not resolved;
//   * the `export` keyword is ignored, so a move that makes a declaration
//     private or public passes;
//   * declarations nested in function bodies are part of the enclosing body
//     (compared), and declarations under a top-level `if`/`try` are statements
//     (not compared).

import { execFileSync } from "node:child_process";
import { readdirSync, readFileSync, statSync } from "node:fs";
import { posix } from "node:path";
import { pathToFileURL } from "node:url";
import ts from "typescript";

const DROP_MODIFIERS = new Set([ts.SyntaxKind.ExportKeyword, ts.SyntaxKind.DefaultKeyword, ts.SyntaxKind.DeclareKeyword]);

function leaves(sf, node, skip, out, dropTop) {
  for (const child of node.getChildren(sf)) {
    if (child.kind >= ts.SyntaxKind.FirstJSDocNode && child.kind <= ts.SyntaxKind.LastJSDocNode) continue;
    if (skip.has(child)) { out.push("<member>"); continue; }
    if (dropTop && DROP_MODIFIERS.has(child.kind)) continue;
    if (child.kind === ts.SyntaxKind.SyntaxList && dropTop) { leaves(sf, child, skip, out, true); continue; }
    if (child.getChildCount(sf) === 0) out.push(child.getText(sf));
    else leaves(sf, child, skip, out, false);
  }
}

function norm(sf, node, skip = new Set(), dropTop = true) {
  const out = [];
  leaves(sf, node, skip, out, dropTop);
  return out.join(" ");
}

function memberName(sf, m) {
  const k = ts.SyntaxKind;
  if (m.kind === k.Constructor) return "constructor";
  if (m.kind === k.ClassStaticBlockDeclaration) return "static{}";
  const n = m.name ? m.name.getText(sf) : "?";
  if (m.kind === k.GetAccessor) return `get ${n}`;
  if (m.kind === k.SetAccessor) return `set ${n}`;
  return n;
}

export function entriesOf(text, fileName) {
  const sf = ts.createSourceFile(fileName, text.replace(/\r\n/g, "\n"), ts.ScriptTarget.Latest, true);
  const diags = sf.parseDiagnostics ?? [];
  if (diags.length) {
    const d = diags[0];
    const { line } = sf.getLineAndCharacterOfPosition(d.start);
    throw new Error(`${fileName}:${line + 1}: ${ts.flattenDiagnosticMessageText(d.messageText, "\n")}`);
  }
  const out = [];
  for (const st of sf.statements) {
    if (ts.isFunctionDeclaration(st)) {
      out.push([st.name ? st.name.getText(sf) : "default", norm(sf, st)]);
    } else if (ts.isClassDeclaration(st)) {
      const name = st.name ? st.name.getText(sf) : "default";
      out.push([name, norm(sf, st, new Set(st.members))]);
      for (const m of st.members) out.push([`${name}.${memberName(sf, m)}`, norm(sf, m, new Set(), false)]);
    } else if (ts.isVariableStatement(st)) {
      const flags = st.declarationList.flags;
      const kw = flags & ts.NodeFlags.Const ? "const" : flags & ts.NodeFlags.Let ? "let" : "var";
      for (const d of st.declarationList.declarations) {
        out.push([d.name.getText(sf), `${kw} ${norm(sf, d, new Set(), false)}`]);
      }
    } else if (
      ts.isInterfaceDeclaration(st) || ts.isTypeAliasDeclaration(st) ||
      ts.isEnumDeclaration(st) || ts.isModuleDeclaration(st)
    ) {
      out.push([st.name.getText(sf), norm(sf, st)]);
    }
  }
  return out;
}

const isSource = (p) => /\.(ts|tsx|mts|cts)$/.test(p) && !/\.d\.(ts|mts|cts)$/.test(p);

function git(args) {
  return execFileSync("git", args, { encoding: "utf8", maxBuffer: 1 << 28, stdio: ["ignore", "pipe", "pipe"] });
}

function listWorktree(path) {
  const st = statSync(path, { throwIfNoEntry: false });
  if (!st) return [];
  if (st.isFile()) return isSource(path) ? [path] : [];
  const out = [];
  for (const e of readdirSync(path, { withFileTypes: true })) {
    if (e.name === "node_modules" || e.name === ".git") continue;
    out.push(...listWorktree(posix.join(path.replaceAll("\\", "/"), e.name)));
  }
  return out;
}

function listRev(rev, path) {
  const p = path.replaceAll("\\", "/").replace(/\/+$/, "");
  return git(["ls-tree", "-r", "--name-only", rev, "--", p]).split("\n").filter(Boolean).filter(isSource);
}

function collect(rev, paths) {
  const all = [];
  for (const path of paths) {
    const files = rev === "WORKTREE" ? listWorktree(path) : listRev(rev, path);
    for (const f of files) {
      const text = rev === "WORKTREE" ? readFileSync(f, "utf8") : git(["show", `${rev}:./${f}`]);
      for (const [name, body] of entriesOf(text, f)) all.push({ name, body, file: f });
    }
  }
  return all;
}

export function compare(base, head) {
  const bag = (xs) => {
    const m = new Map();
    for (const x of xs) {
      const k = `${x.name}\u0001${x.body}`;
      if (!m.has(k)) m.set(k, []);
      m.get(k).push(x);
    }
    return m;
  };
  const b = bag(base), h = bag(head);
  const rem = [], add = [];
  for (const [k, xs] of b) { const n = xs.length - (h.get(k)?.length ?? 0); for (let i = 0; i < n; i++) rem.push(xs[i]); }
  for (const [k, xs] of h) { const n = xs.length - (b.get(k)?.length ?? 0); for (let i = 0; i < n; i++) add.push(xs[i]); }
  const changed = [], removed = [], added = [];
  const addByName = new Map();
  for (const x of add) {
    if (!addByName.has(x.name)) addByName.set(x.name, []);
    addByName.get(x.name).push(x);
  }
  for (const r of rem) {
    const cand = addByName.get(r.name);
    if (cand?.length) { const a = cand.shift(); changed.push({ name: r.name, from: r.file, to: a.file }); }
    else removed.push({ name: r.name, file: r.file });
  }
  for (const xs of addByName.values()) for (const a of xs) added.push({ name: a.name, file: a.file });
  return { added, removed, changed, ok: !added.length && !removed.length && !changed.length };
}

function main(argv) {
  let base = null, head = null, json = false;
  const paths = [];
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--base") base = argv[++i];
    else if (a === "--head") head = argv[++i];
    else if (a === "--json") json = true;
    else if (a.startsWith("--")) { console.error(`unknown option ${a}`); return 2; }
    else paths.push(a);
  }
  if (!base || !head || !paths.length) {
    console.error("usage: verify_move.mjs --base <rev> --head <rev|WORKTREE> [--json] <paths...>");
    return 2;
  }
  let r, nb, nh;
  try {
    const B = collect(base, paths), H = collect(head, paths);
    nb = B.length; nh = H.length;
    r = compare(B, H);
  } catch (e) {
    console.error(`verify_move: ${e.message}`);
    return 2;
  }
  if (json) { console.log(JSON.stringify(r, null, 2)); return r.ok ? 0 : 1; }
  for (const x of r.removed) console.log(`removed: ${x.name} (${x.file})`);
  for (const x of r.added) console.log(`added: ${x.name} (${x.file})`);
  for (const x of r.changed) console.log(`changed: ${x.name} (${x.from} -> ${x.to})`);
  console.log(r.ok ? `OK: ${nb} base declarations match ${nh} head declarations` : "FAIL: declarations differ");
  return r.ok ? 0 : 1;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  process.exitCode = main(process.argv.slice(2));
}
