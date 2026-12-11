// Loads main/modes/measure.ts in plain Node, with `electron` resolved to
// ./electronStub.ts, and runs `measureResultsMode` as main.ts runs it (a rejection
// goes to `headlessEnd`) over a stand-in loader, counting `app.quit()` calls
// (test/main/measureMode.test.ts, VR3-c #3188, review finding 1). `app.quit()`
// exits 0 whatever went wrong, so a failed run must never reach it.
//
//   node test/main/measureModeDriver.ts --case=<open|scrub>
//
//   open:  the loader cannot open the file (`measureResults` rejects);
//   scrub: the open lands, then the scrub fails (the stub window has no `loadURL`).

import { registerHooks } from "node:module";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const STUB = new URL("./electronStub.ts", import.meta.url).href;
registerHooks({
  resolve: (specifier, context, next) => (specifier === "electron" ? { url: STUB, shortCircuit: true } : next(specifier, context)),
});

const which = process.argv.find((a) => a.startsWith("--case="))?.slice("--case=".length);
if (which !== "open" && which !== "scrub") throw new Error("measureModeDriver needs --case=open|scrub");

const stub = (await import(STUB)) as typeof import("./electronStub.ts");
let quits = 0;
Object.assign(stub.app, { quit: () => void quits++, getAppMetrics: () => [] });

const { registerMeasure, measureResultsMode } = (await import(pathToFileURL(join(import.meta.dirname, "..", "..", "src", "main", "modes", "measure.ts")).href)) as typeof import("../../src/main/modes/measure.ts");
type MeasureLoader = import("../../src/main/modes/measure.ts").MeasureLoader;
type MeasureResults = import("../../src/main/loader/protocol.ts").MeasureResults;

const path = join(import.meta.dirname, "no-such.results.h5");
const ended: string[] = [];
const closed: string[] = [];
const refuse = (op: string) => () => Promise.reject(new Error(`measureModeDriver: ${op} is not part of case ${which}`));
const opened = { file: path, steps: 3, nodes: 2, elements: 1, mid: 1 } as unknown as MeasureResults;
const loader: MeasureLoader = {
  measureResults: (p) => (which === "open" ? Promise.reject(new Error(`${p}: file signature not found`)) : Promise.resolve(opened)),
  measureClose: async (p) => {
    closed.push(p);
    return true;
  },
  measureStep: refuse("measureStep"),
  measureReadRow: refuse("measureReadRow"),
  measureMpco: refuse("measureMpco"),
};
registerMeasure({ headlessEnd: (r) => void ended.push(r), errText: (e) => (e instanceof Error ? e.message : String(e)), resultsHost: { close: () => undefined } as never, loader, preload: "preload.cjs" });

// main.ts: `measureResultsMode(file!, out!).catch((err) => headlessEnd(errText(err)))`
let rejected: string | null = null;
await measureResultsMode(path, join(import.meta.dirname, "never-written.json")).catch((err: unknown) => {
  rejected = err instanceof Error ? err.message : String(err);
  ended.push(rejected);
});
process.stdout.write(`MEASURE_MODE ${JSON.stringify({ quits, rejected, ended, closed })}\n`);
process.exit(0);
