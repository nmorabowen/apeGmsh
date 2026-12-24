// Do the tests catch a bug? This breaks the source one place at a time and runs the tests: a bug no test notices is a
// hole in the tests. The nightly workflow `viewer-mutation.yml` runs it; by hand, from a clean checkout:
//   node scripts/mutate.ts --planted                     the known bugs (test/planted.json): each must be caught
//   node scripts/mutate.ts --count 12 --since HEAD~5     generated bugs, those on lines changed since HEAD~5 first
//   node scripts/mutate.ts --report a.json b.json        one Markdown report of several runs
// It edits src/ in place and puts each file back, so it refuses a checkout whose src/ has uncommitted changes.

import { execFileSync, spawn, type ChildProcess } from "node:child_process";
import { globSync, readFileSync, writeFileSync } from "node:fs";
import { availableParallelism } from "node:os";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import ts from "typescript";

const ROOT = fileURLToPath(new URL("..", import.meta.url));
/** What draws and what decides it: the code the render contract covers. */
const SCOPE = ["src/renderer/**/*.ts", "src/effects/**/*.ts", "src/effects.ts", "src/state/**/*.ts"];
const OUT_OF_SCOPE = /\/harness\/|\.d\.ts$/;
/** Calls whose loss shows nothing wrong on screen: a survivor there says nothing. */
const QUIET_CALL = /^(console|performance)\.|\.(dispose|disconnect|removeEventListener)\(|^(unlisten|off)\b/;
const TEST_TIMEOUT_S = 600;

export interface Bug {
  file: string;
  line: number;
  what: string;
  start: number;
  end: number;
  text: string;
}
export interface Planted {
  name: string;
  file: string;
  from: string;
  to: string;
}
type Verdict = "caught" | "missed";
export interface Outcome {
  kind: "planted" | "changed" | "sampled";
  name: string;
  file: string;
  line: number;
  verdict: Verdict;
  by: string;
  before: string;
  after: string;
}
export interface Run {
  outcomes: Outcome[];
  notRun: number;
}

/** Every small bug the generator can make in one file. */
export function bugsOf(file: string, source: string): Bug[] {
  const sf = ts.createSourceFile(file, source, ts.ScriptTarget.Latest, true);
  const out: Bug[] = [];
  const put = (n: ts.Node, what: string, text: string, start = n.getStart(sf), end = n.getEnd()): void => {
    out.push({ file, line: sf.getLineAndCharacterOfPosition(n.getStart(sf)).line + 1, what, start, end, text });
  };
  const visit = (n: ts.Node): void => {
    // Messages and types draw nothing.
    if (ts.isThrowStatement(n) || ts.isTypeNode(n) || ts.isImportDeclaration(n) || ts.isInterfaceDeclaration(n)) return;
    if (ts.isExpressionStatement(n) && !QUIET_CALL.test(n.getText(sf))) {
      const e = n.expression;
      if (ts.isCallExpression(e) && e.expression.kind !== ts.SyntaxKind.SuperKeyword) put(n, "a call left out", ";");
      else if (ts.isBinaryExpression(e) && e.operatorToken.kind === ts.SyntaxKind.EqualsToken && ts.isPropertyAccessExpression(e.left)) put(n, "an assignment left out", ";");
    }
    if (ts.isIfStatement(n) && !ts.isThrowStatement(n.thenStatement) && !(ts.isBlock(n.thenStatement) && n.thenStatement.statements.some(ts.isThrowStatement))) {
      put(n.expression, "a condition that is never true", "false");
    }
    if (ts.isBinaryExpression(n)) {
      const k = n.operatorToken.kind;
      if (k === ts.SyntaxKind.AmpersandAmpersandToken || k === ts.SyntaxKind.BarBarToken) put(n, "the second half of a condition left out", `(${n.left.getText(sf)})`);
      if (k === ts.SyntaxKind.MinusToken) put(n.operatorToken, "minus became plus", "+");
      if (k === ts.SyntaxKind.AsteriskToken) put(n.operatorToken, "times became divided by", "/");
    }
    // A cache key or a `reads` list that forgets one entry: how a layer goes stale.
    if (ts.isArrayLiteralExpression(n) && n.elements.length > 1 && !n.elements.every((e) => ts.isNumericLiteral(e))) {
      n.elements.forEach((e, i) => {
        const next = n.elements[i + 1];
        put(e, "an entry of a list left out", "", e.getStart(sf), next ? next.getStart(sf) : e.getEnd());
      });
    }
    if (ts.isSpreadAssignment(n)) put(n, "a spread left out", "...{}");
    ts.forEachChild(n, visit);
  };
  visit(sf);
  return out;
}

export const applied = (source: string, b: Pick<Bug, "start" | "end" | "text">): string => source.slice(0, b.start) + b.text + source.slice(b.end);

/** Where a planted bug goes: its text must be in the file exactly once, or it no longer says what it breaks. */
export function plantedBug(p: Planted, source: string): Bug {
  const at = source.indexOf(p.from);
  if (at < 0 || source.indexOf(p.from, at + 1) >= 0) {
    throw new Error(`test/planted.json: "${p.name}" must match ${p.file} exactly once, and matches ${at < 0 ? "nowhere" : "more than once"}. The code moved: write the same bug against the new code (never delete it to go green).`);
  }
  return { file: p.file, line: source.slice(0, at).split("\n").length, what: p.name, start: at, end: at + p.from.length, text: p.to };
}

/** The lines each file gained in `git diff -U0`. */
export function changedLines(diff: string): Map<string, Set<number>> {
  const out = new Map<string, Set<number>>();
  let lines = new Set<number>();
  for (const l of diff.split("\n")) {
    const f = /^\+\+\+ b\/(.+?)\r?$/.exec(l);
    if (f) out.set(f[1]!, (lines = new Set()));
    const h = /^@@ -\S+ \+(\d+)(?:,(\d+))? @@/.exec(l);
    if (h) for (let i = 0; i < Number(h[2] ?? 1); i++) lines.add(Number(h[1]) + i);
  }
  return out;
}

/** The same shuffle for the same seed, so every shard of a night picks from one list (mulberry32). */
export function shuffled<T>(items: readonly T[], seed: number): T[] {
  let a = seed >>> 0;
  const rnd = (): number => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const out = [...items];
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(rnd() * (i + 1));
    [out[i], out[j]] = [out[j]!, out[i]!];
  }
  return out;
}

/** `count` bugs: changed lines first, at most two thirds of them, and the rest from everywhere. */
export function pick(bugs: readonly Bug[], changed: Map<string, Set<number>>, count: number, seed: number): { bug: Bug; kind: "changed" | "sampled" }[] {
  const mixed = shuffled(bugs, seed);
  const isNew = (b: Bug): boolean => changed.get(b.file)?.has(b.line) ?? false;
  const fresh = mixed.filter(isNew).slice(0, Math.ceil((2 * count) / 3));
  const rest = mixed.filter((b) => !isNew(b)).slice(0, count - fresh.length);
  return [...fresh.map((bug) => ({ bug, kind: "changed" as const })), ...rest.map((bug) => ({ bug, kind: "sampled" as const }))];
}

/** One Markdown report. Its first line states the result: the workflow reads it. */
export function report(runs: readonly Run[]): string {
  const all = runs.flatMap((r) => r.outcomes);
  const notRun = runs.reduce((n, r) => n + r.notRun, 0);
  const missed = all.filter((o) => o.verdict === "missed");
  const code = (s: string): string => "`" + s.replace(/\s+/g, " ").replace(/`/g, "'").replace(/\|/g, "\\|").slice(0, 110) + "`";
  const table = (rows: Outcome[]): string[] => [
    "| Where | The bug | The code | Became |",
    "|---|---|---|---|",
    ...rows.map((o) => `| ${o.file}:${o.line} | ${o.name} | ${code(o.before)} | ${o.after.trim() ? code(o.after) : "(nothing)"} |`),
  ];
  const out = [`${all.length} bugs tried, ${all.length - missed.length} caught, ${missed.length} missed.`];
  const byTypes = all.filter((o) => o.by === "typecheck").length;
  if (byTypes) out.push("", `${byTypes} of the caught were caught by the type check alone: no test noticed them, and they could not ship.`);
  if (notRun) out.push("", `${notRun} more were picked and not tried: the time ran out.`);
  const part = (kind: Outcome["kind"], title: string, say: string): void => {
    const rows = missed.filter((o) => o.kind === kind);
    if (rows.length) out.push("", `### ${title}`, "", say, "", ...table(rows));
  };
  part("planted", "Known bugs the tests no longer catch", "Each of these was a real bug or a planted one a test caught. That test lost its grip: fix the test.");
  part("changed", "Missed in code that changed lately", "Add the test that fails with the bug, or simplify the code if the bug changes nothing.");
  part("sampled", "Missed elsewhere", "A random sample of the older code. Some change nothing anyone can see.");
  return out.join("\n") + "\n";
}

const git = (...args: string[]): string => execFileSync("git", args, { cwd: ROOT, encoding: "utf8", maxBuffer: 1 << 28 });
const read = (file: string): string => readFileSync(ROOT + file, "utf8");

const live = new Set<ChildProcess>();
/** One command to its end: null when it passed, else why not. A test file runs without `--test`, whose child a kill would leave running. */
function run(args: string[]): Promise<string | null> {
  return new Promise((resolve) => {
    const child = spawn(process.execPath, args, { cwd: ROOT, stdio: ["ignore", "pipe", "ignore"] });
    live.add(child);
    let first: string | null = null;
    let tail = "";
    const timer = setTimeout(() => ((first ??= "it never ended"), child.kill("SIGKILL")), TEST_TIMEOUT_S * 1000);
    child.stdout.setEncoding("utf8").on("data", (d: string) => {
      const lines = (tail + d).split("\n");
      tail = lines.pop()!;
      for (const l of lines) if (!/# (TODO|SKIP)\b/.test(l)) first ??= /^\s*not ok \d+ - (.*)/.exec(l)?.[1]?.trim() ?? null;
      if (first !== null) child.kill("SIGKILL");
    });
    child.on("close", (code) => {
      clearTimeout(timer);
      live.delete(child);
      resolve(first ?? (code === 0 ? null : `exit ${code}`));
    });
  });
}

/** The tests that may catch a bug, the contract's first. Not this script's own: it fails on every planted bug, whose text is gone. */
export const testFiles = (): string[] =>
  globSync("test/**/*.test.ts", { cwd: ROOT }).map((f) => f.replaceAll("\\", "/")).filter((f) => f !== "test/mutate.test.ts").sort((a, b) => Number(b.startsWith("test/contract/")) - Number(a.startsWith("test/contract/")) || a.localeCompare(b));

/** The test files, those that caught a bug last at the front, and what one bug does to them. */
class Tests {
  private order = testFiles();

  /** The first test that fails, or null when all pass. Stops at the first failure. */
  async firstFailure(): Promise<{ file: string; test: string } | null> {
    const queue = [...this.order];
    let failed: { file: string; test: string } | null = null;
    const worker = async (): Promise<void> => {
      for (let f = queue.shift(); f && !failed; f = queue.shift()) {
        const why = await run(["--test-reporter=tap", f]);
        if (why !== null && !failed) {
          failed = { file: f, test: why };
          for (const c of live) c.kill("SIGKILL");
        }
      }
    };
    await Promise.all(Array.from({ length: Math.max(1, Math.min(availableParallelism() - 1, 12)) }, worker));
    const f = failed as { file: string; test: string } | null;
    if (f) this.order = [f.file, ...this.order.filter((x) => x !== f.file)];
    return f;
  }
}

const typecheck = (): Promise<string | null> => run(["node_modules/typescript/bin/tsc", "-p", "tsconfig.json"]);

/** What notices the bug: a test, or for a generated one no test notices, the type check. A known bug is the tests' to catch. */
async function tryBug(tests: Tests, b: Bug, kind: Outcome["kind"]): Promise<{ verdict: Verdict; by: string }> {
  const source = read(b.file);
  const restore = (): void => writeFileSync(ROOT + b.file, source);
  const stop = (): never => (restore(), process.exit(130));
  process.on("SIGINT", stop).on("SIGTERM", stop);
  try {
    writeFileSync(ROOT + b.file, applied(source, b));
    const f = await tests.firstFailure();
    if (f) return { verdict: "caught", by: `${f.file}: ${f.test}` };
    const types = kind === "planted" ? null : await typecheck();
    return types === null ? { verdict: "missed", by: "" } : { verdict: "caught", by: "typecheck" };
  } finally {
    restore();
    process.off("SIGINT", stop).off("SIGTERM", stop);
  }
}

async function main(): Promise<void> {
  const { values: v, positionals } = parseArgs({
    allowPositionals: true,
    options: {
      planted: { type: "boolean", default: false },
      count: { type: "string", default: "0" },
      since: { type: "string" },
      seed: { type: "string", default: "1" },
      shard: { type: "string", default: "1/1" },
      minutes: { type: "string", default: "60" },
      out: { type: "string" },
      report: { type: "boolean", default: false },
    },
  });
  if (v.report) return void process.stdout.write(report(positionals.map((p) => JSON.parse(readFileSync(p, "utf8")) as Run)));
  if (git("status", "--porcelain", "--", "src").trim()) throw new Error("src/ has uncommitted changes; this edits src/ in place, so commit them first");
  const deadline = Date.now() + Number(v.minutes) * 60_000;

  const work: { bug: Bug; kind: Outcome["kind"] }[] = [];
  if (v.planted) for (const p of JSON.parse(read("test/planted.json")) as Planted[]) work.push({ bug: plantedBug(p, read(p.file)), kind: "planted" });
  if (Number(v.count) > 0) {
    const files = globSync(SCOPE, { cwd: ROOT }).map((f) => f.replaceAll("\\", "/")).filter((f) => !OUT_OF_SCOPE.test(f)).sort();
    const changed = changedLines(v.since ? git("diff", "-U0", "--relative", "--no-color", "--no-ext-diff", "--merge-base", v.since, "HEAD", "--", "src") : "");
    work.push(...pick(files.flatMap((f) => bugsOf(f, read(f))), changed, Number(v.count), Number(v.seed)));
  }
  const [k, n] = v.shard.split("/").map(Number) as [number, number];
  const mine = work.filter((_, i) => i % n === k - 1);

  const tests = new Tests();
  // With a test or a type check that fails anyway, every bug would look caught.
  const before = await tests.firstFailure();
  if (before) throw new Error(`the tests fail without any bug: ${before.file}: ${before.test}`);
  if ((await typecheck()) !== null) throw new Error("the type check fails without any bug");

  const done: Run = { outcomes: [], notRun: mine.length };
  for (const { bug, kind } of mine) {
    if (Date.now() > deadline) break;
    const t = Date.now();
    const r = await tryBug(tests, bug, kind);
    const name = bug.what;
    done.outcomes.push({ kind, name, file: bug.file, line: bug.line, ...r, before: read(bug.file).slice(bug.start, bug.end), after: bug.text });
    done.notRun--;
    console.error(`${r.verdict.toUpperCase()} ${bug.file}:${bug.line} ${name} (${Math.round((Date.now() - t) / 1000)} s) ${r.by}`);
    if (v.out) writeFileSync(v.out, JSON.stringify(done));
  }
  if (v.out) writeFileSync(v.out, JSON.stringify(done));
  else process.stdout.write(report([done]));
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) await main();
