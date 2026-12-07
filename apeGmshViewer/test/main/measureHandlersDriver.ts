// Loads main/modes/measure.ts in plain Node, with `electron` resolved to ./electronStub.ts, and
// calls the handlers `registerMeasure` and `registerParticleHarness` register
// (test/main/measureHandlers.test.ts, VR5-t #3301). args.ts reads argv when it loads, so each
// command line is one child process; the case names which scenario this one runs.
//
//   node test/main/measureHandlersDriver.ts --dir=<tmp> --case=<name> [--mode=.. --file=.. --out=.. --dataset=..]
//
// It counts `app.quit()` and `headlessEnd`, and prints one `MEASURE_HANDLERS {json}` line. The
// loader is a stand-in; `os.cpus` is a number the case sets, so the CPU door is deterministic.

import { existsSync, readFileSync } from "node:fs";
import { registerHooks, syncBuiltinESMExports } from "node:module";
import os from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const STUB = new URL("./electronStub.ts", import.meta.url).href;
registerHooks({
  resolve: (specifier, context, next) => (specifier === "electron" ? { url: STUB, shortCircuit: true } : next(specifier, context)),
});

const opt = (name: string) => process.argv.find((a) => a.startsWith(`--${name}=`))?.slice(name.length + 3);
const which = opt("case");
const dir = opt("dir");
if (!which || !dir) throw new Error("measureHandlersDriver needs --case= and --dir=");

// os.cpus: one core whose ticks the case moves (measure.ts imports the named export, kept live by syncBuiltinESMExports).
const ticks = { idle: 1000, user: 1000 };
(os as { cpus: unknown }).cpus = () => [{ times: { user: ticks.user, nice: 0, sys: 0, idle: ticks.idle, irq: 0 } }];
syncBuiltinESMExports();

const stub = (await import(STUB)) as typeof import("./electronStub.ts");
let quits = 0;
let closes = 0;
Object.assign(stub.app, { quit: () => void quits++, getAppMetrics: () => [] });

const measure = (await import(pathToFileURL(join(import.meta.dirname, "..", "..", "src", "main", "modes", "measure.ts")).href)) as typeof import("../../src/main/modes/measure.ts");
type MeasureLoader = import("../../src/main/modes/measure.ts").MeasureLoader;

const ended: string[] = [];
const readRows: string[] = [];
const refuse = (op: string) => () => Promise.reject(new Error(`measureHandlersDriver: ${op} is not part of case ${which}`));
const loader: MeasureLoader = {
  measureResults: refuse("measureResults"),
  measureClose: refuse("measureClose"),
  measureStep: refuse("measureStep"),
  measureReadRow: (p) => {
    readRows.push(p);
    return which === "done-ladruno-rejects" ? Promise.reject(new Error("the loader died")) : Promise.resolve({ skip: "nothing to time" });
  },
  measureMpco: (p, ds) => Promise.resolve({ kind: "mpco", file: p, sizeBytes: 1, openMs: 2, dataset: ds } as never),
};
const host = {
  headlessEnd: (r: string) => void ended.push(r),
  errText: (e: unknown) => (e instanceof Error ? e.message : String(e)),
  resultsHost: { close: () => void closes++ } as never,
  loader,
  preload: "preload.cjs",
};

async function call(channel: string, ...args: unknown[]): Promise<unknown> {
  const h = stub.handlers.get(channel);
  if (!h) throw new Error(`no handler for ${channel}`);
  return h({ sender: {} }, ...args);
}

const answer: Record<string, unknown> = {};
const row = (file: string) => ({ file, field: "UX", steps: 3, scanMs: 1, scrubStepsPerSec: 2, stepMs: { median: 1, max: 2 }, peakMB: { main: 1, renderer: 2 }, cpu: { before: 1, during: 2 } });
const outPath = opt("out") ?? "";
const settle = (p: Promise<unknown>) =>
  p.then(
    () => (answer["rejected"] = null),
    (e: unknown) => (answer["rejected"] = e instanceof Error ? e.message : String(e)),
  );

if (which === "unregistered") {
  // measureResultsMode before registerMeasure
  await settle(measure.measureResultsMode(join(dir, "m.mpco"), join(dir, "o.json")));
} else if (which.startsWith("done")) {
  measure.registerMeasure(host);
  const result = {
    contour: row("contour.h5"),
    deform: row("deform.h5"),
    elements: row("elements.h5"),
    elementsDeform: row("elementsDeform.h5"),
    elementsAveraged: null,
    elementsNode: row("elementsNode.h5"),
    elementsDiscrete: row("elementsDiscrete.h5"),
    skipped: ["no gauss fields", "no beam fields"],
  };
  await call("measure:done", result);
  answer["bytesEqual"] = existsSync(outPath) && readFileSync(outPath, "utf8") === JSON.stringify(result, null, 2);
} else if (which.startsWith("mpco")) {
  measure.registerMeasure(host);
  await settle(measure.measureResultsMode(opt("file")!, outPath));
  answer["written"] = existsSync(outPath) ? readFileSync(outPath, "utf8") : null;
} else if (which === "cpu") {
  measure.registerMeasure(host);
  answer["first"] = await call("measure:cpu");
  ticks.idle += 25; // 100 ticks pass, 25 of them idle
  ticks.user += 75;
  answer["second"] = await call("measure:cpu");
  answer["third"] = await call("measure:cpu");
} else if (which.startsWith("harness")) {
  measure.registerParticleHarness({ ...host, set: () => ({ model: "m.h5" }) as never });
  answer["particleRun"] = measure.particleRun;
  answer["job"] = await call("particles:harness");
} else {
  throw new Error(`unknown case ${which}`);
}

process.stdout.write(`MEASURE_HANDLERS ${JSON.stringify({ quits, closes, ended, readRows, ...answer })}\n`);
process.exit(0);
