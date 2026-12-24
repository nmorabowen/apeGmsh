// VR3-b (#3186): one request-guard table, src/main/ipc.ts `REQUEST_GUARDS`, applied by `handle()`
// before a handler runs, so main.ts's handlers no longer re-check their arguments inline.
//
// The oracles:
// - main.ts itself, run in a child process with `electron` stubbed (./requestGuardDriver.ts) and
//   called with raw arguments: every refusal keeps its channel's answer (`error` or `reason`, `seq`
//   or `scanId` -1, `build: null`, `slot: null`) and its wording, which the driver's answers on the
//   commit before this one fixed (identical but for the two cases the PR body lists);
// - the table rows themselves, in process, for what main.ts cannot be driven into here (a tool
//   window's request, a guard that throws);
// - main.ts's source: no `handle(ipcMain, …)` body tests an argument's `typeof`;
// - the sandboxed preload's bundle: it imports ipc.ts too, and must still require only `electron`.

import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";
import ts from "typescript";
import { guarded, REQUEST_GUARDS, type Channel } from "../../src/main/ipc.ts";

const DRIVER = fileURLToPath(new URL("./requestGuardDriver.ts", import.meta.url));
const MAIN = fileURLToPath(new URL("../../src/main/main.ts", import.meta.url));
const APP = fileURLToPath(new URL("../../", import.meta.url));
/** The path the driver asks with (no set holds it). */
const P = "C:/nowhere/x.ladruno";

// The table has a row for every channel main answers, and nothing else (the `satisfies` in ipc.ts
// fails the typecheck first; this holds the same at the type level here).
type Rows = keyof typeof REQUEST_GUARDS;
const exhaustive: [Rows] extends [Channel] ? ([Channel] extends [Rows] ? true : false) : false = true;

type Answer = Record<string, unknown>;
const answers = (() => {
  const stdout = execFileSync(process.execPath, [DRIVER], { encoding: "utf8", stdio: ["ignore", "pipe", "pipe"], timeout: 60_000 });
  const line = stdout.split(/\r?\n/).find((l) => l.startsWith("REQUEST_GUARD "));
  assert.ok(line, `the driver printed no answers:\n${stdout}`);
  return JSON.parse(line.slice("REQUEST_GUARD ".length)) as Record<string, { resolved: Answer | null } | { rejected: string }>;
})();

/** The answer main gave, which must have resolved: a request never rejects for its shape. */
function resolved(name: string): Answer {
  const a = answers[name];
  assert.ok(a, `no answer for ${name}`);
  assert.ok("resolved" in a, `${name} rejected: ${"rejected" in a ? a.rejected : ""}`);
  assert.ok(a.resolved !== null, `${name} answered nothing`);
  return a.resolved;
}

test("the table is exhaustive: one row per channel, each a check with its refusal, or unchecked with who checks", () => {
  assert.equal(exhaustive, true);
  for (const [channel, row] of Object.entries(REQUEST_GUARDS)) {
    if ("unchecked" in row) assert.ok(row.unchecked.length > 0, `${channel} says who checks its arguments`);
    else assert.ok(typeof row.check === "function" && typeof row.refuse === "function", channel);
  }
});

test("a missing, null, number, object or BigInt path: the channel's refusal, worded with the channel name as before", () => {
  const got = { missing: "undefined", null: "null", number: "5", object: "{}", bigint: "5n" };
  for (const [door, word, key] of [
    ["model:open", "model:open", "error"],
    ["geometry:open", "geometry:open", "error"],
    ["results:open", "results:open", "error"],
    ["particles:index", "particles:index", "error"],
    ["viewer:requestOpen", "requestOpen", "reason"],
  ] as const) {
    for (const [k, shown] of Object.entries(got)) assert.deepEqual(resolved(`${door} ${k}`), { ok: false, [key]: `${word} needs a path; got ${shown}` }, `${door} ${k}`);
    // An empty path is a string: it keeps today's answer, the door's own refusal. So do extra trailing arguments (ignored).
    for (const k of ["empty", "extra args"]) {
      const a = resolved(`${door} ${k}`);
      assert.deepEqual(Object.keys(a), ["ok", key], `${door} ${k}`);
      assert.match(String(a[key]), new RegExp(`^${word} (opens|reads) only .*; refused ${k === "empty" ? "$" : P}`), `${door} ${k}`);
    }
  }
});

test("a malformed request object: the channel's refusal, with seq (or scanId) -1 where the answer echoes it", () => {
  const malformed: [string, string, Answer][] = [
    ["results:readStep", "results:readStep: malformed request ", { ok: false, seq: -1 }],
    ["results:hingeHistory", "results:hingeHistory: malformed request ", { ok: false, seq: -1 }],
    ["results:scan", "results:scan: malformed request ", { ok: false, scanId: -1 }],
    ["particles:readOutput", "particles:readOutput: malformed request ", { ok: false, seq: -1 }],
    ["compare:readStep", "compare:readStep takes { stage, step, seq } and never a path; got ", { ok: false, seq: -1 }],
  ];
  const cases: Record<string, string[]> = {
    "results:readStep": ["missing", "null", "string", "no seq", "seq string", "element number", "tensor numbers", "layers pick"],
    "results:hingeHistory": ["element string", "no seq"],
    "results:scan": ["null", "no scanId", "components string", "source other", "plan without element", "plan that fails"],
    "particles:readOutput": ["field number", "field missing", "seq string"],
    "compare:readStep": ["missing", "with a path", "seq string"],
  };
  for (const [channel, prefix, shape] of malformed) {
    for (const k of cases[channel]!) {
      const { error, ...rest } = resolved(`${channel} ${k}`);
      assert.deepEqual(rest, shape, `${channel} ${k}`);
      assert.ok(String(error).startsWith(prefix), `${channel} ${k}: ${String(error)}`);
    }
  }
  assert.equal(resolved("results:readStep missing").error, "results:readStep: malformed request undefined");
  assert.equal(resolved("results:readStep seq string").error, `results:readStep: malformed request { path: '${P}', stage: 's', step: 0, seq: '3' }`);
  assert.equal(resolved("particles:readOutput field number").error, `particles:readOutput: malformed request { path: '${P}', stage: 's', output: 0, field: 5, seq: 6 }`);
  // A well-formed request passes the guard with its extra trailing arguments ignored; the handler's own check (the set) answers, echoing seq.
  for (const [name, echo] of [["results:readStep extra args", { seq: 3 }], ["results:hingeHistory extra args", { seq: 4 }], ["results:scan extra args", { scanId: 5 }], ["particles:readOutput extra args", { seq: 6 }]] as const) {
    const { error, ...rest } = resolved(name);
    assert.deepEqual(rest, { ok: false, ...echo }, name);
    assert.match(String(error), /reads only the open set's results file, and no set is open; refused C:\/nowhere\/x\.ladruno$/, name);
  }
  assert.deepEqual(resolved("compare:readStep extra args"), { ok: false, seq: 7, error: "compare:readStep: no compare set is open" });
});

test("each refusal keeps its channel's answer shape: error vs reason, slot, read, build: null", () => {
  assert.deepEqual(resolved("materialTest:run seq string"), { ok: false, seq: -1, build: null, error: "materialTest:run: malformed request '1'" });
  assert.deepEqual(resolved("materialTest:run seq missing"), { ok: false, seq: -1, build: null, error: "materialTest:run: malformed request undefined" });
  assert.deepEqual(resolved("compare:model with a path"), { ok: false, slot: null, reason: `compare:model takes {} and never a path; got { path: '${P}' }` });
  assert.deepEqual(resolved("compare:model array"), { ok: false, slot: null, reason: "compare:model takes {} and never a path; got []" });
  assert.deepEqual(resolved("compare:model missing"), { ok: false, slot: null, reason: "compare:model takes {} and never a path; got undefined" });
  assert.deepEqual(resolved("compare:model extra args"), { ok: false, slot: null, reason: "compare:model: no compare set is open" });
  assert.deepEqual(resolved("compare:userRead null"), { slot: null, path: null, read: { ok: false, error: "compare:userRead takes {} and never a path; got null" } });
  assert.deepEqual(resolved("compare:userRead extra args"), { slot: null, path: null, read: { ok: false, error: "compare:userRead: no compare set is open" } });
  assert.deepEqual(resolved("compare:userReadResult name number"), { slot: null, read: { ok: false, reason: "refused", detail: "compare:userReadResult takes { name, component } as strings; got { name: 5, component: 'c' }" } });
  assert.deepEqual(resolved("compare:userReadResult no component"), { slot: null, read: { ok: false, reason: "refused", detail: "compare:userReadResult takes { name, component } and never a path; got { name: 'n' }" } });
  assert.deepEqual(resolved("user:read model missing"), { ok: false, error: `user:read needs { path, model, results }; got { path: '${P}', results: null }` });
  assert.deepEqual(resolved("user:read path number"), { ok: false, error: "user:read needs { path, model, results }; got { path: 5, model: null, results: null }" });
  assert.match(String(resolved("user:read extra args").error), /^user:read reads only the open set's user file/);
  for (const k of ["target other", "target number", "no label"]) {
    const a = resolved(`user:readCase ${k}`);
    assert.deepEqual({ ...a, detail: undefined }, { ok: false, reason: "refused", detail: undefined }, k);
    assert.match(String(a.detail), /^user:readCase needs \{ path, case, target: domain \| nodes, label \}; got /, k);
  }
  assert.deepEqual(resolved("user:readResult no component"), { ok: false, reason: "refused", detail: `user:readResult needs { path, name, component }; got { path: '${P}', name: 'n' }` });
  assert.deepEqual(resolved("viewer:offerOpen bigint"), { ok: false, reason: "offerOpen needs a path and the files it needs; got 5n, []" });
  assert.deepEqual(resolved("viewer:offerOpen empty needs"), { ok: false, reason: `offerOpen needs a path and the files it needs; got '${P}', []` });
  assert.deepEqual(resolved("viewer:offerOpen needs a string"), { ok: false, reason: `offerOpen needs a path and the files it needs; got '${P}', '${P}'` });
  assert.deepEqual(resolved("viewer:offerOpen missing"), { ok: false, reason: "offerOpen needs a path and the files it needs; got undefined, undefined" });
  // a need that is not a string is now refused by the guard, in the same shape (it was refused as an un-offered file)
  assert.deepEqual(resolved("viewer:offerOpen a need a number"), { ok: false, reason: `offerOpen needs a path and the files it needs; got '${P}', [ 5 ]` });
  assert.match(String(resolved("viewer:offerOpen extra args").reason), /^offerOpen opens only the files of a set main offered/);
  // a sparse list of needs is refused by the guard: the hole never reaches the handler's samePath (review of #3227)
  assert.deepEqual(resolved("viewer:offerOpen a sparse need"), { ok: false, reason: `offerOpen needs a path and the files it needs; got '${P}', [ <1 empty item> ]` });
  for (const k of ["sparse tensor", "sparse layer components"]) {
    const { error, ...rest } = resolved(`results:readStep ${k}`);
    assert.deepEqual(rest, { ok: false, seq: -1 }, k);
    assert.match(String(error), /^results:readStep: malformed request .*<1 empty item>/, k);
  }
  // a scan id that is not a number cancels nothing and answers nothing, as before
  for (const k of ["string", "missing"]) assert.deepEqual(answers[`results:scanCancel ${k}`], { resolved: null }, k);
});

test("a check that throws answers the channel's refusal and never rejects the invoke (it rejected before)", () => {
  const a = resolved("results:scan plan that throws");
  assert.equal(a.ok, false);
  assert.equal(a.scanId, -1);
  assert.match(String(a.error), /^results:scan: the request cannot be checked \(Cannot read properties of null.*\); got \{ path: /);
  // the same through `guarded`, with a row that throws whatever it is given
  const ran: unknown[][] = [];
  const throwing = {
    check: (): never => {
      throw new Error("boom");
    },
    refuse: (why: string) => ({ ok: false, reason: why }),
  };
  const g = guarded("x:y", throwing, (_e, ...args) => ran.push(args));
  assert.deepEqual(g({} as never, 5n), { ok: false, reason: "x:y: the request cannot be checked (boom); got 5n" });
  assert.equal(ran.length, 0, "the handler never runs");
});

test("tool:request (a tool window's): seq, an integer tile and the request are checked, NaN and 1.5 refused, as before", () => {
  const row = REQUEST_GUARDS["tool:request"];
  const ran: unknown[][] = [];
  const g = guarded("tool:request", row, (_e, ...args) => {
    ran.push(args);
    return "ran";
  });
  const q = { kind: "stepRange", stage: "s", step: 0, component: "c", reading: 1 };
  const ask = (...args: unknown[]) => g({} as never, ...args);
  assert.deepEqual(ask(q, "1", 0), { ok: false, error: "tool:request: malformed request number '1'" });
  assert.deepEqual(ask(q, 1, Number.NaN), { ok: false, error: "tool:request: malformed tile NaN" });
  assert.deepEqual(ask(q, 1, 1.5), { ok: false, error: "tool:request: malformed tile 1.5" });
  assert.deepEqual(ask(q, 1, "0"), { ok: false, error: "tool:request: malformed tile '0'" });
  assert.deepEqual(ask({ ...q, path: P }, 1, 0), { ok: false, error: "tool:request: a stepRange request takes kind, stage, step, component and reading; got component,kind,path,reading,stage,step" });
  // checkToolRequest JSON-encodes a BigInt and throws: refused, where the invoke used to reject
  assert.match(String((ask(5n, 1, 0) as Answer).error), /^tool:request: the request cannot be checked \(.*BigInt.*\); got 5n, 1, 0$/);
  assert.equal(ran.length, 0);
  // a good request reaches the handler with the checked request and no trailing argument
  assert.equal(ask(q, 1, 0, "extra"), "ran");
  assert.deepEqual(ran, [[q, 1, 0]]);
});

test("a sparse array never reaches a handler: offerOpen's needs and readStep's tensor and layer components are refused", () => {
  const ran: unknown[][] = [];
  const record = (_e: unknown, ...args: unknown[]) => ran.push(args);
  const offer = guarded("viewer:offerOpen", REQUEST_GUARDS["viewer:offerOpen"], record);
  assert.equal((offer({} as never, P, new Array(1)) as Answer).ok, false);
  const holed: unknown[] = [P, P];
  delete holed[0];
  assert.equal((offer({} as never, P, holed) as Answer).ok, false);
  const step = guarded("results:readStep", REQUEST_GUARDS["results:readStep"], record);
  assert.equal((step({} as never, { path: P, stage: "s", step: 0, seq: 1, tensor: new Array(1) }) as Answer).ok, false);
  assert.equal((step({} as never, { path: P, stage: "s", step: 0, seq: 1, layers: { components: new Array(2), pick: "faces" } }) as Answer).ok, false);
  assert.equal(ran.length, 0, "the handler never runs");
  // a dense list is handed over as a dense copy
  offer({} as never, P, [P]);
  assert.deepEqual(ran, [[P, [P]]]);
});

test("a handler receives exactly the checked arguments; an unchecked row hands the raw ones over", () => {
  const ran: unknown[][] = [];
  const record = (_e: unknown, ...args: unknown[]) => ran.push(args);
  guarded("model:open", REQUEST_GUARDS["model:open"], record)({} as never, P, "extra", 7);
  assert.deepEqual(ran.pop(), [P]);
  const step = { path: P, stage: "s", step: 0, seq: 1, extra: true };
  guarded("results:readStep", REQUEST_GUARDS["results:readStep"], record)({} as never, step);
  assert.equal((ran.pop() as unknown[])[0], step, "the request object itself, unchanged, as the inline check passed it on");
  assert.equal(guarded("app:fail", REQUEST_GUARDS["app:fail"], record), record);
});

test("no handle(ipcMain, …) body in main.ts tests an argument's typeof (the shape checks live in the table)", () => {
  const src = ts.createSourceFile(MAIN, readFileSync(MAIN, "utf8"), ts.ScriptTarget.Latest, true);
  const found: string[] = [];
  let handlers = 0;
  const visit = (n: ts.Node): void => {
    // handle(ipcMain, "<channel>")(fn)
    if (ts.isCallExpression(n) && ts.isCallExpression(n.expression) && ts.isIdentifier(n.expression.expression) && n.expression.expression.text === "handle") {
      const fn = n.arguments[0];
      const channel = n.expression.arguments[1]?.getText(src) ?? "?";
      if (fn && (ts.isArrowFunction(fn) || ts.isFunctionExpression(fn))) {
        handlers++;
        // every parameter but the event, and every local that is one renamed (`const r = req as …`)
        const args = new Set(fn.parameters.slice(1).map((p) => p.name.getText(src)));
        const scan = (m: ts.Node): void => {
          if (ts.isVariableDeclaration(m) && m.initializer) {
            const init = ts.isAsExpression(m.initializer) ? m.initializer.expression : m.initializer;
            if (ts.isIdentifier(init) && args.has(init.text)) args.add(m.name.getText(src));
          }
          if (ts.isTypeOfExpression(m)) {
            const root = m.expression.getText(src).split(/[.[(]/)[0]!;
            if (args.has(root)) found.push(`${channel}: ${m.getText(src)}`);
          }
          ts.forEachChild(m, scan);
        };
        scan(fn.body);
      }
    }
    ts.forEachChild(n, visit);
  };
  visit(src);
  assert.ok(handlers >= 30, `found ${handlers} handlers: the scan reads main.ts's handle calls`);
  assert.deepEqual(found, []);
});

test("the sandboxed preload, which imports ipc.ts, still requires only electron and carries none of the guard table", async () => {
  const r = await build({ entryPoints: ["src/main/preload.ts"], bundle: true, write: false, platform: "node", format: "cjs", target: "node22", external: ["electron"], absWorkingDir: APP, logLevel: "silent" });
  const text = r.outputFiles[0]!.text;
  assert.deepEqual([...new Set([...text.matchAll(/require\("([^"]+)"\)/g)].map((m) => m[1]))], ["electron"]);
  assert.doesNotMatch(text, /malformed request|cannot be checked/);
});
