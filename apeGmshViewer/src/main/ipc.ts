// The page↔main IPC contract (finding 5 of the 2026-11-24 viewer architecture review): one map of
// every channel, its request and its answer, which main (`handle`, `push`), the preload (`invoke`,
// `on`, `PreloadApi`) and the page (effects.ts `Bridge`, the doors in renderer/) all read. A renamed
// field or a changed answer then fails the typecheck on both sides instead of at run time.
//
// - `Invoke`: the page asks (`ipcRenderer.invoke`) and main answers (`ipcMain.handle`). A request is
//   the page's, and is never trusted: `handle` checks its arguments by the channel's row of
//   `REQUEST_GUARDS` before the handler runs, so a handler receives typed arguments, and a request of
//   the wrong shape gets the channel's refusal (VR3-b). What main answers is checked against `res`.
// - `Send`: the page tells main and waits for nothing (`ipcRenderer.send` / `sendSync`).
// - `Push`: main tells the page (`webContents.send`).
//
// Types from neutral modules (state/, reader/, model/, spec/, and main's own answer types), so main,
// the preload and the page import it without importing each other. The guard table's few value
// imports are main's; the sandboxed preload bundle leaves them out (test/main/requestGuard.test.ts
// holds it to `electron`). The tool windows' port envelopes are in src/tools/contract.ts.

import type { IpcMainEvent, IpcMainInvokeEvent, IpcRendererEvent } from "electron";
import { SPECTRA_FAMILIES, type CaseRead, type SpectrumTarget } from "../reader/userSpectra.ts";
import { checkPlan } from "../state/extrapolation.ts";
import { PARTICLE_PICK_MAX } from "../state/particlePick.ts";
import { inspectAt } from "./partialWrite.ts";
import { checkToolRequest } from "./toolBroker.ts";
import type { UserColumnRead } from "../reader/userFile.ts";
import type { SpecVariant, ViewSpec } from "../spec/spec.ts";
import type { ExtrapPlan } from "../state/extrapolation.ts";
import type {
  CombinationEdit,
  CombinationSaveIn,
  CompareIn,
  CompareModelAnswer,
  CompareSlotIn,
  CompareUserAnswer,
  LineStationComponent,
  MaterialTestJob,
  MemoryStatus,
  OfferIn,
  ToolStatus,
  UserReadIn,
  VariantsIn,
  WorkspaceEdit,
  WorkspaceIn,
  WorkspaceSaveIn,
} from "../state/types.ts";
import type { ToolAnswer } from "../tools/contract.ts";
import type { MaterialTestAnswer } from "./materialTest.ts";
import type { OpenSet } from "./pairing.ts";
import type { ModelOpened } from "./loader/protocol.ts";
import type {
  AemIndexAnswer,
  AemModelAnswer,
  AemOutputAnswer,
  HingeHistoryAnswer,
  ParticleIndexAnswer,
  ParticleOutputAnswer,
  ParticlePickAnswer,
  ParticleHistoryAnswer,
  ParticleSeriesAnswer,
  ParticleSetAnswer,
  ResultsOpenAnswer,
  ScanAnswer,
  ScanProgress,
  StepAnswer,
} from "./results.ts";
import type { SourceResult } from "./source.ts";
import type { Mode } from "./args.ts";
import type { GeometryAnswer } from "./zones.ts";

export type { OpenSet } from "./pairing.ts";

/** `app:config`: how the page starts. */
export interface AppConfig {
  mode: Mode | "refused";
  file: string | null;
  t0: number;
  appReadyMs: number;
  configMs: number;
  pick: string | null;
  /** V4b, capture mode: the results sibling of the captured model, or null */
  results?: string | null;
  /** ADR 0143 S0, measure mode: also run the plane-count sweep (`--planes-sweep=1`, harness/planeSweep.ts) */
  planesSweep?: boolean;
}

/** `model:open`: the model and its zones (loader/process.ts), or the reader's refusal. */
export type ModelOpenAnswer = ({ ok: true } & ModelOpened) | { ok: false; error: string };

/** ADR 0128 D4: the agent run's job (main/modes/render.ts `render:job`). */
export type RenderJob =
  | { mode: "render"; spec: ViewSpec; model: string; geometry: string | null; results: string | null }
  | { mode: "describe"; model: string | null; geometry: string | null; results: string | null };

/** VU18: main's answer to `render:variant`: the set the shot draws (the files to open), or why the row is refused. */
export type VariantAnswer = { ok: true; row: SpecVariant | null; set: { model: string; geometry: string | null; results: string | null } } | { ok: false; reason: string };

/** ADR 0134 D5: a measure or capture run of the particle layer, as main hands it (main/modes/measure.ts `particles:harness`). */
export interface ParticleHarnessJob {
  op: "measure" | "capture";
  set: OpenSet;
  /** the colour to show, or null for the default (POSITION's vertical component) */
  colour: { field: string; component: number } | null;
  /** the output to show, or null for the default (the last) */
  output: number | null;
  /** draw the grid's wire box (capture) */
  grid: boolean;
  /** Amendment 5 (capture): colour by body (`--colour=body`), the bodies hidden (`--hide=1,2`), the particles picked (`--particles=12,40`) and the history plotted (`--history=FIELD/c`) */
  byBody: boolean;
  hidden: number[];
  picked: number[];
  history: { field: string; component: number } | null;
  /** `--relative=1`: the history as the change from each particle's first output */
  relative: boolean;
  /** Amendment 6 (capture): `--series=NAME/c`, the global series plotted instead of the picks' history */
  series: { name: string; component: number } | null;
  /** when the launcher started the app (Date.now()), for the time to first frame */
  t0: number;
  /** how long the scrub of outputs runs (measure) */
  scrubMs: number;
}

/** A request that is refused or done, with why when refused. */
export type Done = { ok: true } | { ok: false; reason: string };

/** The step request the page sends `results:readStep` (main/results.ts `StepRequest`, as the page names it). */
export interface StepRequestIn {
  path: string;
  stage: string;
  step: number;
  seq: number;
  element?: string;
  lineDiagram?: LineStationComponent;
  tensor?: string[];
  layers?: { components: string[]; pick: "faces" | "all" };
  springs?: boolean;
  hinges?: boolean;
}

/** Every request the page makes of main, with its arguments and main's answer. */
export interface Invoke {
  "app:config": { req: []; res: AppConfig };
  "app:fail": { req: [message: string]; res: void };
  "model:open": { req: [path: string]; res: ModelOpenAnswer };
  "geometry:open": { req: [path: string]; res: GeometryAnswer };
  "results:open": { req: [path: string]; res: ResultsOpenAnswer };
  "results:readStep": { req: [req: StepRequestIn]; res: StepAnswer };
  "results:hingeHistory": { req: [req: { path: string; stage: string; element: number; seq: number }]; res: HingeHistoryAnswer };
  "results:scan": { req: [req: { path: string; stage: string; components: string[]; magnitude: boolean; scanId: number; source?: "element" | "line"; plan?: ExtrapPlan }]; res: ScanAnswer };
  "results:scanCancel": { req: [scanId: number]; res: void };
  "results:close": { req: []; res: void };
  "results:step": { req: [req: { kind: "nodal" | "gauss"; step: number }]; res: { values: Float64Array[]; readMs: number } };
  "particles:index": { req: [path: string]; res: ParticleIndexAnswer };
  "particles:readOutput": { req: [req: { path: string; stage: string; output: number; field: string | null; seq: number }]; res: ParticleOutputAnswer };
  "particles:pick": { req: [req: { path: string; stage: string; output: number; ids: number[] }]; res: ParticlePickAnswer };
  "particles:history": { req: [req: { path: string; stage: string; ids: number[]; field: string; seq: number }]; res: ParticleHistoryAnswer };
  "particles:series": { req: [req: { path: string; stage: string; name: string; seq: number }]; res: ParticleSeriesAnswer };
  "particles:set": { req: []; res: ParticleSetAnswer };
  "particles:harness": { req: []; res: ParticleHarnessJob | null };
  "particles:harnessStill": { req: []; res: string };
  "aem:index": { req: [path: string]; res: AemIndexAnswer };
  "aem:readModel": { req: [req: { path: string; stage: string }]; res: AemModelAnswer };
  "aem:readOutput": { req: [req: { path: string; stage: string; output: number; seq: number }]; res: AemOutputAnswer };
  "particles:harnessDone": { req: [result: unknown]; res: void };
  "source:goto": { req: [file: string, line: number]; res: SourceResult };
  "user:read": { req: [req: { path: string; model: string | null; results: string | null }]; res: UserReadIn };
  "user:readCase": { req: [req: { path: string; case: string; target: SpectrumTarget; label: string }]; res: CaseRead };
  "user:readResult": { req: [req: { path: string; name: string; component: string }]; res: UserColumnRead };
  "workspace:read": { req: []; res: WorkspaceIn };
  "workspace:save": { req: [edit: WorkspaceEdit]; res: WorkspaceSaveIn };
  "combinations:save": { req: [edit: CombinationEdit]; res: CombinationSaveIn };
  "variants:current": { req: []; res: VariantsIn | null };
  "variants:switch": { req: [index: number, label: string]; res: Done };
  "variants:compare": { req: [index: number, label: string]; res: { ok: true; compare: CompareIn; nodeIds: Record<string, Float64Array> } | { ok: false; reason: string } };
  "compare:readStep": { req: [req: { stage: string; step: number; seq: number }]; res: StepAnswer };
  "compare:close": { req: []; res: void };
  "compare:model": { req: [req: Record<string, never>]; res: CompareModelAnswer };
  "compare:userRead": { req: [req: Record<string, never>]; res: CompareUserAnswer };
  "compare:userReadResult": { req: [req: { name: string; component: string }]; res: { slot: CompareSlotIn | null; read: UserColumnRead } };
  "viewer:currentSet": { req: []; res: OpenSet | null };
  "viewer:requestOpen": { req: [path: string]; res: Done };
  "viewer:offerOpen": { req: [path: string, needs: readonly string[]]; res: Done };
  "viewer:snapshotReply": { req: [id: number, reply: unknown]; res: void };
  "render:job": { req: []; res: RenderJob };
  "render:variant": { req: [row: SpecVariant | null]; res: VariantAnswer };
  "render:png": { req: [name: string, png: Uint8Array]; res: { path: string } };
  "render:capture": { req: [name: string]; res: { path: string; width: number; height: number } };
  "render:done": { req: [result: unknown]; res: void };
  "capture:still": { req: [suffix: string]; res: string | null };
  "capture:done": { req: []; res: void };
  "capture:resize": { req: [width: number, height: number]; res: void };
  "measure:metrics": { req: []; res: { mainMB: number; rendererMB: number; gpuProcessMB: number; gpuDevices: unknown[] } };
  "measure:done": { req: [result: unknown]; res: void };
  "measure:cpu": { req: []; res: number };
  "measure:memory": { req: []; res: { main: number; renderer: number } };
  "materialTest:run": { req: [job: MaterialTestJob, seq: number]; res: MaterialTestAnswer };
  "materialTest:cancel": { req: []; res: void };
  "materialTest:saveCsv": { req: [text: string, name: string]; res: { ok: true; path: string } | { ok: false; cancelled?: true; error: string } };
  "tool:open": { req: [tool: string]; res: { ok: true } | { ok: false; reason: string } };
}

/** What the page tells main and waits for nothing on (`ipcRenderer.send` or `sendSync`). */
export interface Send {
  /** VU12: the path of a File the user dropped, sent synchronously so it is recorded before any open names it */
  "viewer:dropped": [path: string];
  "viewer:subscribe": [channel: PageFeed];
  "viewer:unsubscribe": [channel: PageFeed];
  "viewer:offersReady": [];
}

/** The two page feeds main reloads the page for until it subscribes (main.ts `deliver`). */
export type PageFeed = "open" | "fileChanged";

/** What main tells the page (`webContents.send`). */
export interface Push {
  "viewer:open": [set: OpenSet];
  "viewer:fileChanged": [path: string];
  "viewer:offers": [offers: OfferIn[]];
  "viewer:snapshot": [req: { id: number; image: [number, number] }];
  "viewer:variants": [study: VariantsIn | null];
  "results:scanProgress": [p: ScanProgress];
  "memory:status": [m: MemoryStatus];
  "tool:status": [s: ToolStatus];
  "tool:paused": [paused: boolean];
}

/** The tool windows' channels (src/main/toolPreload.ts); a tool's data answer is a `ToolAnswer`. */
export interface ToolInvoke {
  "tool:request": { req: [q: unknown, seq: number, tile: number]; res: ToolAnswer };
}

// ---------------------------------------------------------------------------
// Main's side.

/** What `handle` needs of Electron's `ipcMain`. */
export interface MainIpc {
  handle(channel: string, fn: (e: IpcMainInvokeEvent, ...args: unknown[]) => unknown): void;
  on(channel: string, fn: (e: IpcMainEvent, ...args: unknown[]) => void): unknown;
}

/** A channel main answers: the page's (`Invoke`) or a tool window's (`ToolInvoke`). */
export type Channel = keyof Invoke | keyof ToolInvoke;

/**
 * Answer `channel`: `handle(ipcMain, "results:open")((e, path) => …)`. The channel is settled
 * first, so the handler is checked against that channel's answer with its literals kept (an
 * early `return { ok: false, … }` stays `false`). The arguments are checked by the channel's row of
 * `REQUEST_GUARDS` before `fn` runs, so `fn` receives them typed (`Args`); a row that leaves them
 * to the handler (`unchecked`) hands them over as `unknown`.
 */
export function handle<C extends Channel>(ipc: MainIpc, channel: C) {
  return (fn: (e: IpcMainInvokeEvent, ...args: Args<C>) => Res<C> | Promise<Res<C>>): void => {
    ipc.handle(channel, guarded(channel, REQUEST_GUARDS[channel] as AnyGuard, fn as (e: IpcMainInvokeEvent, ...args: unknown[]) => unknown));
  };
}

/**
 * `fn` behind `guard`. A request the guard refuses is answered with the channel's refusal and never
 * reaches `fn`; a guard that throws answers the refusal too (with why), so a request never rejects
 * the invoke for its shape. Arguments past the ones a channel takes are ignored, as Electron hands them.
 */
export function guarded(channel: string, guard: AnyGuard, fn: (e: IpcMainInvokeEvent, ...args: unknown[]) => unknown): (e: IpcMainInvokeEvent, ...args: unknown[]) => unknown {
  if ("unchecked" in guard) return fn;
  return (e, ...args) => {
    let v: Verdict<unknown[]>;
    try {
      v = guard.check(args);
    } catch (err) {
      return guard.refuse(`${channel}: the request cannot be checked (${err instanceof Error ? err.message : String(err)}); got ${args.map(shown).join(", ")}`);
    }
    return "why" in v ? guard.refuse(v.why) : fn(e, ...v.args);
  };
}

/** A request as a log line, whatever the IPC carried (a BigInt, a cycle): never throws, unlike `JSON.stringify` (VU11, #2750). */
export function shown(req: unknown): string {
  return inspectAt(3)(req);
}

/** A guard's verdict: the arguments the handler takes, or the refusal's whole line. */
type Verdict<A extends unknown[]> = { args: A } | { why: string };

/**
 * How `handle` checks a channel's arguments: `check` answers the arguments the handler takes, or why
 * not, and `refuse` makes that why the channel's refusal, in the shape the page reads (`error` or
 * `reason`, the echoed `seq` as -1, …). `unchecked` leaves the arguments to the handler, and says
 * who checks them.
 */
type Guard<C extends Channel> = { check(args: readonly unknown[]): Verdict<unknown[]>; refuse(why: string): Res<C> } | { unchecked: string };
type AnyGuard = { check(args: readonly unknown[]): Verdict<unknown[]>; refuse(why: string): unknown } | { unchecked: string };

/** The arguments `fn` receives on `channel`: what its row's `check` answers, else `unknown`. */
type Args<C extends Channel> = (typeof REQUEST_GUARDS)[C] extends { check(args: readonly unknown[]): infer V } ? Extract<V, { args: unknown[] }>["args"] : unknown[];

const pass = <A extends unknown[]>(...args: A): { args: A } => ({ args });
const no = (why: string): { why: string } => ({ why });
/** A non-negative integer (an output index). */
const isCount = (v: unknown): v is number => typeof v === "number" && Number.isInteger(v) && v >= 0;
/** A particle pick list: 1 to PARTICLE_PICK_MAX safe integer ids. */
const particleIds = (v: unknown): v is number[] => Array.isArray(v) && v.length > 0 && v.length <= PARTICLE_PICK_MAX && v.every((x) => Number.isSafeInteger(x));
/** A request object's fields, to test before trusting: every one `unknown`. */
type Loose<T> = { [K in keyof T]?: unknown };
const isString = (x: unknown): x is string => typeof x === "string";
/** Every element a string. `Array.from` reads a hole as `undefined`, so a sparse array is refused (`every` skips holes). */
const allStrings = (a: readonly unknown[]): boolean => Array.from(a).every(isString);
const stringOrNull = (x: unknown): x is string | null => x === null || typeof x === "string";

/** One path argument: `<door> needs a path; got …` otherwise. */
const onePath = (door: string, path: unknown) => (isString(path) ? pass(path) : no(`${door} needs a path; got ${shown(path)}`));

/** A compare door's request: an object with exactly `keys` (a path, or any other key, is refused), or why not. */
function exactKeys(door: string, req: unknown, keys: readonly string[]): string | null {
  const got = req !== null && typeof req === "object" && !Array.isArray(req) ? Object.keys(req).sort() : null;
  if (got === null || got.join(",") !== [...keys].sort().join(",")) return `${door} takes ${keys.length ? `{ ${keys.join(", ")} }` : "{}"} and never a path; got ${shown(req)}`;
  return null;
}

/**
 * VR3-b: every channel's argument check, applied by `handle` before the handler runs. The table is
 * exhaustive (a channel added to `Invoke` or `ToolInvoke` without a row fails the typecheck), and
 * each refusal keeps the answer its channel gave when the handler checked inline. Checks that are
 * not about the arguments' shape (the sender, the gesture, the open set) stay in the handlers.
 *
 * Keep it a pure literal, with every call inside a row's `check` and none at load: the sandboxed
 * preload imports this module, and a call here would keep the table, and `node:util` with it, in
 * the preload's bundle (test/main/requestGuard.test.ts builds it and fails).
 */
export const REQUEST_GUARDS = {
  "app:config": { unchecked: "takes no argument" },
  "app:fail": { unchecked: "any value: main.ts shows String(message)" },
  "model:open": { check: ([path]) => onePath("model:open", path), refuse: (why) => ({ ok: false, error: why }) },
  "geometry:open": { check: ([path]) => onePath("geometry:open", path), refuse: (why) => ({ ok: false, error: why }) },
  "results:open": { check: ([path]) => onePath("results:open", path), refuse: (why) => ({ ok: false, error: why }) },
  "results:readStep": {
    check: ([req]) => {
      const r = req as Loose<StepRequestIn> | null;
      const layers = r?.layers as Loose<NonNullable<StepRequestIn["layers"]>> | null | undefined;
      if (
        !r ||
        typeof r.path !== "string" ||
        typeof r.stage !== "string" ||
        typeof r.step !== "number" ||
        typeof r.seq !== "number" ||
        (r.element !== undefined && typeof r.element !== "string") ||
        (r.lineDiagram !== undefined && typeof r.lineDiagram !== "string") ||
        (r.tensor !== undefined && !(Array.isArray(r.tensor) && allStrings(r.tensor))) ||
        (layers !== undefined &&
          !(typeof layers === "object" && layers !== null && Array.isArray(layers.components) && allStrings(layers.components) && (layers.pick === "faces" || layers.pick === "all")))
      ) {
        return no(`results:readStep: malformed request ${shown(req)}`);
      }
      return pass(r as StepRequestIn);
    },
    refuse: (why) => ({ ok: false, seq: -1, error: why }),
  },
  "results:hingeHistory": {
    check: ([req]) => {
      const r = req as Loose<Invoke["results:hingeHistory"]["req"][0]> | null;
      if (!r || typeof r.path !== "string" || typeof r.stage !== "string" || typeof r.element !== "number" || typeof r.seq !== "number") {
        return no(`results:hingeHistory: malformed request ${shown(req)}`);
      }
      return pass(r as Invoke["results:hingeHistory"]["req"][0]);
    },
    refuse: (why) => ({ ok: false, seq: -1, error: why }),
  },
  "results:scan": {
    check: ([req]) => {
      const r = req as Loose<Invoke["results:scan"]["req"][0]> | null;
      if (
        !r ||
        typeof r.path !== "string" ||
        typeof r.stage !== "string" ||
        !Array.isArray(r.components) ||
        typeof r.magnitude !== "boolean" ||
        typeof r.scanId !== "number" ||
        (r.source !== undefined && r.source !== "element" && r.source !== "line") ||
        // V4c2b: a plan only with an element scan, and only one that checks (state/extrapolation.ts `checkPlan`).
        (r.plan !== undefined && (r.source !== "element" || !checkPlan(r.plan)))
      ) {
        return no(`results:scan: malformed request ${shown(req)}`);
      }
      return pass(r as Invoke["results:scan"]["req"][0]);
    },
    refuse: (why) => ({ ok: false, scanId: -1, error: why }),
  },
  // A scan id that is not a number cancels nothing, and answers nothing, as before.
  "results:scanCancel": { check: ([scanId]) => (typeof scanId === "number" ? pass(scanId) : no("")), refuse: () => undefined },
  "results:close": { unchecked: "takes no argument" },
  "results:step": { unchecked: "checked by its handler in main/modes/measure.ts (a follow-up moves it here)" },
  "particles:index": { check: ([path]) => onePath("particles:index", path), refuse: (why) => ({ ok: false, error: why }) },
  "particles:readOutput": {
    check: ([req]) => {
      const r = req as Loose<Invoke["particles:readOutput"]["req"][0]> | null;
      if (!r || typeof r.path !== "string" || typeof r.stage !== "string" || typeof r.output !== "number" || typeof r.seq !== "number" || (r.field !== null && typeof r.field !== "string")) {
        return no(`particles:readOutput: malformed request ${shown(req)}`);
      }
      return pass(r as Invoke["particles:readOutput"]["req"][0]);
    },
    refuse: (why) => ({ ok: false, seq: -1, error: why }),
  },
  "particles:pick": {
    check: ([req]) => {
      const r = req as Loose<Invoke["particles:pick"]["req"][0]> | null;
      if (!r || typeof r.path !== "string" || typeof r.stage !== "string" || !isCount(r.output) || !particleIds(r.ids)) return no(`particles:pick: malformed request ${shown(req)}`);
      return pass(r as Invoke["particles:pick"]["req"][0]);
    },
    refuse: (why) => ({ ok: false, error: why }),
  },
  "particles:history": {
    check: ([req]) => {
      const r = req as Loose<Invoke["particles:history"]["req"][0]> | null;
      if (!r || typeof r.path !== "string" || typeof r.stage !== "string" || typeof r.field !== "string" || typeof r.seq !== "number" || !particleIds(r.ids)) {
        return no(`particles:history: malformed request ${shown(req)}`);
      }
      return pass(r as Invoke["particles:history"]["req"][0]);
    },
    refuse: (why) => ({ ok: false, seq: -1, error: why }),
  },
  "particles:series": {
    check: ([req]) => {
      const r = req as Loose<Invoke["particles:series"]["req"][0]> | null;
      if (!r || typeof r.path !== "string" || typeof r.stage !== "string" || typeof r.name !== "string" || typeof r.seq !== "number") {
        return no(`particles:series: malformed request ${shown(req)}`);
      }
      return pass(r as Invoke["particles:series"]["req"][0]);
    },
    refuse: (why) => ({ ok: false, seq: -1, error: why }),
  },
  "particles:set": { unchecked: "takes no argument" },
  "particles:harness": { unchecked: "takes no argument" },
  "particles:harnessStill": { unchecked: "takes no argument" },
  "aem:index": { check: ([path]) => onePath("aem:index", path), refuse: (why) => ({ ok: false, error: why }) },
  "aem:readModel": {
    check: ([req]) => {
      const r = req as Loose<Invoke["aem:readModel"]["req"][0]> | null;
      if (!r || typeof r.path !== "string" || typeof r.stage !== "string") return no(`aem:readModel: malformed request ${shown(req)}`);
      return pass(r as Invoke["aem:readModel"]["req"][0]);
    },
    refuse: (why) => ({ ok: false, error: why }),
  },
  "aem:readOutput": {
    check: ([req]) => {
      const r = req as Loose<Invoke["aem:readOutput"]["req"][0]> | null;
      if (!r || typeof r.path !== "string" || typeof r.stage !== "string" || typeof r.output !== "number" || typeof r.seq !== "number") {
        return no(`aem:readOutput: malformed request ${shown(req)}`);
      }
      return pass(r as Invoke["aem:readOutput"]["req"][0]);
    },
    refuse: (why) => ({ ok: false, seq: -1, error: why }),
  },
  "particles:harnessDone": { unchecked: "checked by its handler in main/modes/measure.ts (a follow-up moves it here)" },
  "source:goto": { unchecked: "checked by main/source.ts goToSource, which answers its own refusal" },
  "user:read": {
    check: ([req]) => {
      const r = req as Loose<Invoke["user:read"]["req"][0]> | null;
      if (!r || typeof r.path !== "string" || !stringOrNull(r.model) || !stringOrNull(r.results)) return no(`user:read needs { path, model, results }; got ${shown(req)}`);
      return pass(r as Invoke["user:read"]["req"][0]);
    },
    refuse: (why) => ({ ok: false, error: why }),
  },
  "user:readCase": {
    check: ([req]) => {
      const r = req as Loose<Invoke["user:readCase"]["req"][0]> | null;
      if (!r || typeof r.path !== "string" || typeof r.case !== "string" || typeof r.label !== "string" || typeof r.target !== "string" || !Object.hasOwn(SPECTRA_FAMILIES, r.target)) {
        return no(`user:readCase needs { path, case, target: ${Object.keys(SPECTRA_FAMILIES).join(" | ")}, label }; got ${shown(req)}`);
      }
      return pass(r as Invoke["user:readCase"]["req"][0]);
    },
    refuse: (why) => ({ ok: false, reason: "refused", detail: why }),
  },
  "user:readResult": {
    check: ([req]) => {
      const r = req as Loose<Invoke["user:readResult"]["req"][0]> | null;
      if (!r || typeof r.path !== "string" || typeof r.name !== "string" || typeof r.component !== "string") return no(`user:readResult needs { path, name, component }; got ${shown(req)}`);
      return pass(r as Invoke["user:readResult"]["req"][0]);
    },
    refuse: (why) => ({ ok: false, reason: "refused", detail: why }),
  },
  "workspace:read": { unchecked: "registered by main/workspace.ts through its own ipc parameter, and checked there" },
  "workspace:save": { unchecked: "registered by main/workspace.ts through its own ipc parameter, and checked there" },
  "combinations:save": { unchecked: "registered by main/combinations.ts through its own ipc parameter, and checked there" },
  "variants:current": { unchecked: "takes no argument" },
  "variants:switch": { unchecked: "index and label are checked by main/session.ts Study.row, which answers its own refusal" },
  "variants:compare": { unchecked: "index and label are checked by main/session.ts Study.row, which answers its own refusal" },
  "compare:readStep": {
    check: ([req]) => {
      const r = req as Loose<Invoke["compare:readStep"]["req"][0]> | null;
      const keys = r !== null && typeof r === "object" ? Object.keys(r).sort().join(",") : "";
      if (!r || keys !== "seq,stage,step" || typeof r.stage !== "string" || typeof r.step !== "number" || typeof r.seq !== "number") {
        return no(`compare:readStep takes { stage, step, seq } and never a path; got ${shown(req)}`);
      }
      return pass(r as Invoke["compare:readStep"]["req"][0]);
    },
    refuse: (why) => ({ ok: false, seq: -1, error: why }),
  },
  "compare:close": { unchecked: "takes no argument" },
  "compare:model": {
    check: ([req]) => {
      const bad = exactKeys("compare:model", req, []);
      return bad === null ? pass(req as Record<string, never>) : no(bad);
    },
    refuse: (why) => ({ ok: false, slot: null, reason: why }),
  },
  "compare:userRead": {
    check: ([req]) => {
      const bad = exactKeys("compare:userRead", req, []);
      return bad === null ? pass(req as Record<string, never>) : no(bad);
    },
    refuse: (why) => ({ slot: null, path: null, read: { ok: false, error: why } }),
  },
  "compare:userReadResult": {
    check: ([req]) => {
      const bad = exactKeys("compare:userReadResult", req, ["name", "component"]);
      if (bad !== null) return no(bad);
      const r = req as Loose<Invoke["compare:userReadResult"]["req"][0]>;
      if (typeof r.name !== "string" || typeof r.component !== "string") return no(`compare:userReadResult takes { name, component } as strings; got ${shown(req)}`);
      return pass(r as Invoke["compare:userReadResult"]["req"][0]);
    },
    refuse: (why) => ({ slot: null, read: { ok: false, reason: "refused", detail: why } }),
  },
  "viewer:currentSet": { unchecked: "takes no argument" },
  "viewer:requestOpen": { check: ([path]) => onePath("requestOpen", path), refuse: (why) => ({ ok: false, reason: why }) },
  "viewer:offerOpen": {
    // `needs` is passed on as a dense copy: a hole is read as `undefined` and refused, never handed to the handler.
    check: ([path, needs]) => {
      const list = Array.isArray(needs) ? Array.from(needs as unknown[]) : null;
      return typeof path === "string" && list !== null && list.length > 0 && list.every(isString)
        ? pass(path, list)
        : no(`offerOpen needs a path and the files it needs; got ${shown(path)}, ${shown(needs)}`);
    },
    refuse: (why) => ({ ok: false, reason: why }),
  },
  "viewer:snapshotReply": { unchecked: "checked by its handler in main/modes/reach.ts (a follow-up moves it here)" },
  "render:job": { unchecked: "takes no argument" },
  "render:variant": { unchecked: "checked by its handler in main/modes/render.ts (a follow-up moves it here)" },
  "render:png": { unchecked: "checked by its handler in main/modes/render.ts (a follow-up moves it here)" },
  "render:capture": { unchecked: "checked by its handler in main/modes/render.ts (a follow-up moves it here)" },
  "render:done": { unchecked: "checked by its handler in main/modes/render.ts (a follow-up moves it here)" },
  "capture:still": { unchecked: "checked by its handler in main/modes/render.ts (a follow-up moves it here)" },
  "capture:done": { unchecked: "takes no argument" },
  "capture:resize": { unchecked: "checked by its handler in main/modes/render.ts (a follow-up moves it here)" },
  "measure:metrics": { unchecked: "takes no argument" },
  "measure:done": { unchecked: "checked by its handler in main/modes/measure.ts (a follow-up moves it here)" },
  "measure:cpu": { unchecked: "takes no argument" },
  "measure:memory": { unchecked: "takes no argument" },
  "materialTest:run": {
    // The job is checked by main/materialTest.ts (MaterialTestRunner.run), which answers its own refusal.
    check: ([job, seq]) => (typeof seq === "number" ? pass(job, seq) : no(`materialTest:run: malformed request ${shown(seq)}`)),
    refuse: (why) => ({ ok: false, seq: -1, build: null, error: why }),
  },
  "materialTest:cancel": { unchecked: "takes no argument" },
  "materialTest:saveCsv": { unchecked: "checked by main/materialTest.ts saveCsv before any dialog opens" },
  "tool:open": { unchecked: "checked by main/toolWindows.ts ToolWindows.openTool, which answers its own refusal" },
  "tool:request": {
    check: ([q, seq, tile]) => {
      if (typeof seq !== "number") return no(`tool:request: malformed request number ${shown(seq)}`);
      if (typeof tile !== "number" || !Number.isInteger(tile)) return no(`tool:request: malformed tile ${shown(tile)}`);
      const c = checkToolRequest(q);
      return c.ok ? pass(c.q, seq, tile) : no(c.error);
    },
    refuse: (why) => ({ ok: false, error: why }),
  },
} satisfies { [C in Channel]: Guard<C> };

/** Hear `channel`. The arguments arrive as `unknown` (main checks them). */
export function listen<C extends keyof Send | "tool:ready">(ipc: MainIpc, channel: C, fn: (e: IpcMainEvent, ...args: unknown[]) => void): void {
  ipc.on(channel, fn);
}

type Res<C> = C extends keyof Invoke ? Invoke[C]["res"] : C extends keyof ToolInvoke ? ToolInvoke[C]["res"] : never;

/** What `push` needs of a page's `webContents`. */
export interface PushTarget {
  send(channel: string, ...args: unknown[]): void;
}

/** Tell a page on `channel`. */
export function push<C extends keyof Push>(to: PushTarget, channel: C, ...args: Push[C]): void {
  to.send(channel, ...args);
}

// ---------------------------------------------------------------------------
// The preload's side.

/** What the preload's helpers need of Electron's `ipcRenderer`. */
export interface RendererIpc {
  invoke(channel: string, ...args: unknown[]): Promise<unknown>;
  send(channel: string, ...args: unknown[]): void;
  sendSync(channel: string, ...args: unknown[]): unknown;
  on(channel: string, fn: (e: IpcRendererEvent, ...args: unknown[]) => void): unknown;
  removeListener(channel: string, fn: (e: IpcRendererEvent, ...args: unknown[]) => void): unknown;
}

/** Ask main on `channel`; the answer is the map's. */
export function invoke<C extends keyof Invoke>(ipc: RendererIpc, channel: C, ...args: Invoke[C]["req"]): Promise<Invoke[C]["res"]> {
  return ipc.invoke(channel, ...args) as Promise<Invoke[C]["res"]>;
}

/** Tell main on `channel`. */
export function tell<C extends keyof Send>(ipc: RendererIpc, channel: C, ...args: Send[C]): void {
  ipc.send(channel, ...args);
}

/** Hear main on `channel`; returns the unsubscribe. */
export function hear<C extends keyof Push>(ipc: RendererIpc, channel: C, cb: (...args: Push[C]) => void): () => void {
  // Main sends what the map says (main.ts `push`), so the arguments are this channel's.
  const handler = (_e: IpcRendererEvent, ...args: unknown[]) => cb(...(args as Push[C]));
  ipc.on(channel, handler);
  return () => {
    ipc.removeListener(channel, handler);
  };
}

/** A request of `channel`, as the preload exposes it. */
type Call<C extends keyof Invoke> = (...args: Invoke[C]["req"]) => Promise<Invoke[C]["res"]>;

/**
 * `window.viewer`, exactly as preload.ts exposes it (`satisfies PreloadApi`). The page's door types
 * (effects.ts `Bridge`, renderer/contour.ts `VariantDoor`, renderer/agentRender.ts `RenderBridge`,
 * …) take it without a cast. `openModel` answers the id of a bulk answer (#3130, ../bulk.ts); the
 * page takes the answer by it.
 */
export interface PreloadApi {
  config: Call<"app:config">;
  openModel(path: string): Promise<number>;
  pathForFile(f: File): string;
  metrics: Call<"measure:metrics">;
  measureDone: Call<"measure:done">;
  captureStill: Call<"capture:still">;
  captureDone: Call<"capture:done">;
  captureResize: Call<"capture:resize">;
  fail: Call<"app:fail">;
  resultsStep: Call<"results:step">;
  onOpen(cb: (set: OpenSet) => void): () => void;
  onFileChanged(cb: (path: string) => void): () => void;
  goToSource: Call<"source:goto">;
  requestOpen(f: File): Promise<Done>;
  openGeometry: Call<"geometry:open">;
  openResults: Call<"results:open">;
  readResultsStep: Call<"results:readStep">;
  readHingeHistory: Call<"results:hingeHistory">;
  scanResults: Call<"results:scan">;
  cancelResultsScan: Call<"results:scanCancel">;
  readUser: Call<"user:read">;
  readUserCase: Call<"user:readCase">;
  readUserResult: Call<"user:readResult">;
  openTool: Call<"tool:open">;
  onToolStatus(cb: (s: ToolStatus) => void): () => void;
  onToolsPaused(cb: (paused: boolean) => void): () => void;
  onMemoryStatus(cb: (m: MemoryStatus) => void): () => void;
  onScanProgress(cb: (p: ScanProgress) => void): () => void;
  measureCpu: Call<"measure:cpu">;
  measureMemory: Call<"measure:memory">;
  renderJob: Call<"render:job">;
  renderPng: Call<"render:png">;
  renderCapture: Call<"render:capture">;
  renderDone: Call<"render:done">;
  renderVariant: Call<"render:variant">;
  onOffers(cb: (offers: OfferIn[]) => void): () => void;
  onSnapshotRequest(cb: (req: { id: number; image: [number, number] }) => void): () => void;
  offerOpen: Call<"viewer:offerOpen">;
  variants: Call<"variants:current">;
  onVariants(cb: (study: VariantsIn | null) => void): () => void;
  variantsSwitch: Call<"variants:switch">;
  variantsCompare: Call<"variants:compare">;
  readCompareStep: Call<"compare:readStep">;
  compareClose: Call<"compare:close">;
  compareModel(): Promise<CompareModelAnswer>;
  compareUserRead(): Promise<CompareUserAnswer>;
  compareUserReadResult: Call<"compare:userReadResult">;
  snapshotReply: Call<"viewer:snapshotReply">;
  workspaceRead: Call<"workspace:read">;
  workspaceSave: Call<"workspace:save">;
  combinationsSave: Call<"combinations:save">;
  particleIndex: Call<"particles:index">;
  readParticleOutput: Call<"particles:readOutput">;
  readParticlePick: Call<"particles:pick">;
  readParticleHistory: Call<"particles:history">;
  readParticleSeries: Call<"particles:series">;
  particleSet: Call<"particles:set">;
  particleHarness: Call<"particles:harness">;
  particleHarnessStill: Call<"particles:harnessStill">;
  aemIndex: Call<"aem:index">;
  readAemModel: Call<"aem:readModel">;
  readAemOutput: Call<"aem:readOutput">;
  particleHarnessDone: Call<"particles:harnessDone">;
  materialTestRun: Call<"materialTest:run">;
  materialTestCancel: Call<"materialTest:cancel">;
  materialTestSaveCsv: Call<"materialTest:saveCsv">;
}
