// Loads main.ts in plain Node, with `electron` resolved to ./electronStub.ts, in view mode with no
// set open, and calls each handler whose arguments ipc.ts `REQUEST_GUARDS` checks with a fixed
// battery of raw arguments: missing, null, a number, an object, a BigInt where a path is expected;
// malformed request objects; extra trailing arguments; and a request whose check throws
// (test/main/requestGuard.test.ts, VR3-b #3186). It runs in a child process, because main.ts reads
// its mode from argv; it prints one JSON line and exits.
//
//   node test/main/requestGuardDriver.ts
//
// The same driver runs against an older main.ts unchanged, so its answers can be compared.

import { registerHooks } from "node:module";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const STUB = new URL("./electronStub.ts", import.meta.url).href;
registerHooks({
  resolve: (specifier, context, next) => (specifier === "electron" ? { url: STUB, shortCircuit: true } : next(specifier, context)),
});

const { handlers } = (await import(STUB)) as typeof import("./electronStub.ts");
await import(pathToFileURL(join(import.meta.dirname, "..", "..", "src", "main", "main.ts")).href);

/** A path no set holds: every door that reaches its own check refuses it, and nothing is read. */
const P = "C:/nowhere/x.ladruno";
const event = { sender: { isDestroyed: () => false, send: () => undefined } };
const out: Record<string, { resolved: unknown } | { rejected: string }> = {};

async function call(name: string, channel: string, ...args: unknown[]): Promise<void> {
  const handle = handlers.get(channel);
  if (!handle) throw new Error(`main.ts registered no ${channel}`);
  try {
    out[name] = { resolved: (await handle(event, ...args)) ?? null };
  } catch (err) {
    out[name] = { rejected: err instanceof Error ? err.message : String(err) };
  }
}

/** Where a string path is expected. */
const NOT_A_PATH: Record<string, unknown[]> = { missing: [], null: [null], number: [5], object: [{}], bigint: [5n] };
for (const door of ["model:open", "geometry:open", "results:open", "particles:index", "viewer:requestOpen"]) {
  for (const [k, args] of Object.entries(NOT_A_PATH)) await call(`${door} ${k}`, door, ...args);
  // an empty path is a string: it reaches the door's own check, as before
  await call(`${door} empty`, door, "");
  await call(`${door} extra args`, door, P, "extra", 7);
}

const step = { path: P, stage: "s", step: 0, seq: 3 };
const requests: [string, string, unknown[]][] = [
  ["results:readStep missing", "results:readStep", []],
  ["results:readStep null", "results:readStep", [null]],
  ["results:readStep string", "results:readStep", ["s"]],
  ["results:readStep no seq", "results:readStep", [{ path: P, stage: "s", step: 0 }]],
  ["results:readStep seq string", "results:readStep", [{ ...step, seq: "3" }]],
  ["results:readStep element number", "results:readStep", [{ ...step, element: 1 }]],
  ["results:readStep tensor numbers", "results:readStep", [{ ...step, tensor: [1] }]],
  ["results:readStep layers pick", "results:readStep", [{ ...step, layers: { components: ["a"], pick: "some" } }]],
  ["results:readStep extra args", "results:readStep", [step, "extra"]],
  ["results:hingeHistory element string", "results:hingeHistory", [{ path: P, stage: "s", element: "1", seq: 4 }]],
  ["results:hingeHistory no seq", "results:hingeHistory", [{ path: P, stage: "s", element: 1 }]],
  ["results:hingeHistory extra args", "results:hingeHistory", [{ path: P, stage: "s", element: 1, seq: 4 }, 9]],
  ["results:scan null", "results:scan", [null]],
  ["results:scan no scanId", "results:scan", [{ path: P, stage: "s", components: ["c"], magnitude: false }]],
  ["results:scan components string", "results:scan", [{ path: P, stage: "s", components: "c", magnitude: false, scanId: 5 }]],
  ["results:scan source other", "results:scan", [{ path: P, stage: "s", components: ["c"], magnitude: false, scanId: 5, source: "other" }]],
  ["results:scan plan without element", "results:scan", [{ path: P, stage: "s", components: ["c"], magnitude: false, scanId: 5, plan: {} }]],
  ["results:scan plan that fails", "results:scan", [{ path: P, stage: "s", components: ["c"], magnitude: false, scanId: 5, source: "element", plan: { topology: "x" } }]],
  // checkPlan reads a group's fields, so a null group throws inside the check
  [
    "results:scan plan that throws",
    "results:scan",
    [{ path: P, stage: "s", components: ["c"], magnitude: false, scanId: 5, source: "element", plan: { topology: "gauss_node", averaged: false, nodeIds: new Float64Array(1), cornerSlot: new Int32Array(0), groups: [null] } }],
  ],
  ["results:scan extra args", "results:scan", [{ path: P, stage: "s", components: ["c"], magnitude: false, scanId: 5 }, "extra"]],
  ["results:scanCancel string", "results:scanCancel", ["5"]],
  ["results:scanCancel missing", "results:scanCancel", []],
  ["particles:readOutput field number", "particles:readOutput", [{ path: P, stage: "s", output: 0, field: 5, seq: 6 }]],
  ["particles:readOutput field missing", "particles:readOutput", [{ path: P, stage: "s", output: 0, seq: 6 }]],
  ["particles:readOutput seq string", "particles:readOutput", [{ path: P, stage: "s", output: 0, field: null, seq: "6" }]],
  ["particles:readOutput extra args", "particles:readOutput", [{ path: P, stage: "s", output: 0, field: null, seq: 6 }, 1]],
  ["materialTest:run seq string", "materialTest:run", [{}, "1"]],
  ["materialTest:run seq missing", "materialTest:run", [{}]],
  ["compare:readStep missing", "compare:readStep", []],
  ["compare:readStep with a path", "compare:readStep", [{ stage: "s", step: 0, seq: 7, path: P }]],
  ["compare:readStep seq string", "compare:readStep", [{ stage: "s", step: 0, seq: "7" }]],
  ["compare:readStep extra args", "compare:readStep", [{ stage: "s", step: 0, seq: 7 }, P]],
  ["compare:model missing", "compare:model", []],
  ["compare:model with a path", "compare:model", [{ path: P }]],
  ["compare:model array", "compare:model", [[]]],
  ["compare:model extra args", "compare:model", [{}, P]],
  ["compare:userRead null", "compare:userRead", [null]],
  ["compare:userRead with a path", "compare:userRead", [{ path: P }]],
  ["compare:userRead extra args", "compare:userRead", [{}, P]],
  ["compare:userReadResult null", "compare:userReadResult", [null]],
  ["compare:userReadResult name number", "compare:userReadResult", [{ name: 5, component: "c" }]],
  ["compare:userReadResult no component", "compare:userReadResult", [{ name: "n" }]],
  ["compare:userReadResult extra args", "compare:userReadResult", [{ name: "n", component: "c" }, P]],
  ["user:read missing", "user:read", []],
  ["user:read model missing", "user:read", [{ path: P, results: null }]],
  ["user:read path number", "user:read", [{ path: 5, model: null, results: null }]],
  ["user:read extra args", "user:read", [{ path: P, model: null, results: null }, P]],
  ["user:readCase target other", "user:readCase", [{ path: P, case: "c", target: "other", label: "l" }]],
  ["user:readCase target number", "user:readCase", [{ path: P, case: "c", target: 5, label: "l" }]],
  ["user:readCase no label", "user:readCase", [{ path: P, case: "c", target: "nodes" }]],
  ["user:readCase extra args", "user:readCase", [{ path: P, case: "c", target: "nodes", label: "l" }, P]],
  ["user:readResult no component", "user:readResult", [{ path: P, name: "n" }]],
  ["user:readResult extra args", "user:readResult", [{ path: P, name: "n", component: "c" }, P]],
  ["viewer:offerOpen missing", "viewer:offerOpen", []],
  ["viewer:offerOpen bigint", "viewer:offerOpen", [5n, []]],
  ["viewer:offerOpen needs a string", "viewer:offerOpen", [P, P]],
  ["viewer:offerOpen empty needs", "viewer:offerOpen", [P, []]],
  ["viewer:offerOpen a need a number", "viewer:offerOpen", [P, [5]]],
  // a sparse list: `every` skips the hole, so a check by `every` alone would hand it to the handler
  ["viewer:offerOpen a sparse need", "viewer:offerOpen", [P, new Array(1)]],
  ["results:readStep sparse tensor", "results:readStep", [{ ...step, tensor: new Array(1) }]],
  ["results:readStep sparse layer components", "results:readStep", [{ ...step, layers: { components: new Array(1), pick: "all" } }]],
  ["viewer:offerOpen extra args", "viewer:offerOpen", [P, [P], "extra"]],
];
for (const [name, channel, args] of requests) await call(name, channel, ...args);

process.stdout.write(`REQUEST_GUARD ${JSON.stringify(out, (_k, v: unknown) => (typeof v === "bigint" ? `${v}n` : v))}\n`);
process.exit(0);
