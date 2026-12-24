// ADR 0145 O1's fresh side, run in a worker thread so it has its own module
// instances (the module-level memos of caps.ts, contour.ts and
// lineDiagram3D.ts start empty): a new store and new effects open the set,
// replay the events handed over, settle, draw one frame, and post what the
// scene draws (test/contract/headless.ts `freshScene`).

import { parentPort, workerData } from "node:worker_threads";
import type { Event } from "../../src/state/types.ts";
import { freshHere } from "./headless.ts";

const { model, results, events } = workerData as { model: string; results: string; events: Event[] };
parentPort!.postMessage(await freshHere(model, results, events));
