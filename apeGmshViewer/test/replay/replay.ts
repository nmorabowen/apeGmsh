// The replay of a saved bug (ADR 0145 Amendment 1): an `.apebug.json` (src/state/bugLog.ts) run again on a real
// `Viewport` in Node (test/contract/headless.ts), for `scripts/replayBug.ts` and for a test.
//
// The person's gestures are dispatched twice, each time into a new store, effects and viewport:
//   settled   every read answered and every frame drawn between two gestures;
//   recorded  the gestures of one tick together, the gaps between the others as recorded but at most `GAP_MS`: a read is
//             still out when the next gesture comes, as in the window, and one asked first is answered last (`firstLast`).
// What is wrong is a finding: a throw, a run that never settles, a change drawn by no frame (O2, frameWatch.ts), two
// ends that differ, an end that a fresh run taken straight there does not draw (O1, o1.ts `replayOf`), a gesture today's
// app does not know or refuses, and a replay that does not end where the session did.
// What makes the replay less than the session (a file that changed since, a read that went another way) is a warning.

import { readFileSync, statSync } from "node:fs";
import { basename, dirname, isAbsolute, resolve } from "node:path";
import * as h5wasm from "h5wasm/node";
import type { Bridge } from "../../src/effects.ts";
import { openGeometry } from "../../src/main/loader/zones.ts";
import { readParticleSet } from "../../src/main/results.ts";
import type { ResultsH5 } from "../../src/reader/results.ts";
import { BUG_FORMAT, BUG_VERSION, type BugAction, type BugAnswer, bugFactsOf, type BugFile, BugLog, EVENT_KIND } from "../../src/state/bugLog.ts";
import { initialState, Store } from "../../src/state/store.ts";
import type { Event, EventType, State } from "../../src/state/types.ts";
import { harness, tick, withThemeTarget } from "../contour/harness.ts";
import { watchFrames } from "../contract/frameWatch.ts";
import { drawnBy, settled, viewportOver } from "../contract/headless.ts";
import { CARDS } from "../contract/moves.ts";
import { replayOf } from "../contract/o1.ts";
import { differences, type SceneSnapshot } from "../contract/sceneSnapshot.ts";

/** What this replay does not look at, said with every report. */
export const CANNOT_SEE = [
  "the GPU and the pixels (no WebGL: the scene three.js is handed is compared, not the image)",
  "the real window: its size, focus, dialogs, mouse picking",
  "the tool windows",
  "anything drawn in HTML: the panels, the legend, labels, tooltips",
  "columns of the user file, variants and offers (their doors are not opened here)",
];

/** Gestures a replay leaves out: they reach outside the window, or need a door it does not have. */
const LEFT_OUT: Partial<Record<EventType, string>> = {
  saveBug: "saved the bug",
  requestSource: "opens the user's editor",
  openTool: "opens a tool window",
  workspaceSave: "writes a file",
  variantSwitch: "runs in main",
  variantCompare: "runs in main",
  applyOffer: "runs in main",
  backOffer: "runs in main",
  materialTestRequested: "runs a Python process",
  materialTestSaveRequested: "writes a file",
};

type Paths = Partial<Record<"model" | "geometry" | "results" | "particles", string>>;
type Rig = ReturnType<typeof rigOver>;

export interface ReplayOptions {
  /** other files than the ones the bug names */
  model?: string;
  results?: string;
  /** how long a run may take to settle after a gesture (ms) */
  settleMs?: number;
  /** a test's way in: what it breaks in each run before the first gesture */
  plant?: (rig: Rig, run: "settled" | "recorded" | "fresh") => void;
}

export interface ReplayReport {
  findings: string[];
  warnings: string[];
  /** the log, one line per gesture or answer (runs of answers folded) */
  timeline: string[];
  /** what the recorded run drew at its end */
  scene: SceneSnapshot;
}

const say = (e: unknown): string => (e instanceof Error ? `${e.message}${e.stack ? ` (${e.stack.split("\n").find((l) => l.trim().startsWith("at "))?.trim() ?? ""})` : ""}` : String(e));
const short = (e: Event): string => {
  const text = JSON.stringify(e);
  return text.length > 200 ? `${text.slice(0, 200)}... (${text.length} characters)` : text;
};

/** The bug in `file`; throws when it is not one this replay reads. */
export function readBug(file: string): BugFile {
  const bug = JSON.parse(readFileSync(file, "utf8")) as BugFile;
  if (bug?.format !== BUG_FORMAT) throw new Error(`${file} is not a saved bug (its format is ${JSON.stringify(bug?.format)}, not ${BUG_FORMAT})`);
  if (bug.version !== BUG_VERSION) throw new Error(`${file} is version ${bug.version} of the format; this replay reads version ${BUG_VERSION}`);
  return bug;
}

/** How much later than its data a read asked while no other was out answers (ms): past the next gestures of a scrub, whose gaps are at most `GAP_MS`. */
const LATE_MS = 60;
/** The longest gap kept between two gestures of the recorded run (ms). */
const GAP_MS = 20;
/**
 * `door`, a read asked while none is out answered after the ones asked during it: main's readers answer in the order
 * asked when they run in this process, so an app that lets an older read win would never show it.
 */
function firstLast<A, R>(door: (a: A) => Promise<R>): (a: A) => Promise<R> {
  let out = 0;
  return async (a) => {
    const first = out++ === 0;
    try {
      const answer = await door(a);
      if (first) await new Promise((r) => setTimeout(r, LATE_MS));
      return answer;
    } finally {
      out--;
    }
  };
}

/** The app over main's readers, as headless.ts wires it, with the doors of the geometry, the particles and AEM too; `late` as `firstLast`. */
function rigOver(paths: Paths, late: boolean) {
  const read = late ? firstLast : <A, R>(door: (a: A) => Promise<R>) => door;
  const h5 = h5wasm as unknown as ResultsH5;
  const doors: Partial<Bridge> = {
    openGeometry,
    readResultsStep: read(async (r) => h.host.readStep(r)),
    readHingeHistory: read(async (r) => h.host.readHingeHistory(r)),
    particleIndex: async (path) => h.host.particleIndex(path),
    readParticleOutput: read(async (r) => h.host.readParticleOutput(r)),
    readParticlePick: read(async (r) => h.host.readParticlePick(r)),
    readParticleHistory: read(async (r) => h.host.readParticleHistory(r)),
    particleSet: () => readParticleSet(h5, h5wasm.ready, paths.particles!),
    aemIndex: async (path) => h.host.aemIndex(path),
    readAemModel: read(async (r) => h.host.readAemModel(r)),
    readAemOutput: read(async (r) => h.host.readAemOutput(r)),
  };
  const h: ReturnType<typeof harness> = withThemeTarget(harness({ bridge: doors }));
  const v = viewportOver(h);
  v.viewport.buildingCamera.instant = true;
  return {
    ...h,
    v,
    frames: watchFrames(v),
    dispose: () => {
      v.dispose();
      h.effects.dispose();
      h.host.close();
    },
  };
}

/** What a load answers, by the file it is about: a gesture made after one is replayed after it, whichever way it went. */
function loadOf(type: EventType, key: string): string | null {
  const artifact = /artifact=(\w+)/.exec(key)?.[1];
  switch (type) {
    case "fileLoaded":
    case "fileFailed":
      return artifact ?? null;
    case "resultsLoaded":
      return "results";
    case "particlesLoaded":
    case "particlesFailed":
      return "particles";
    case "aemLoaded":
    case "aemFailed":
      return "aem";
    default:
      return null;
  }
}

/** Replay `bug`, whose relative paths are read from `dir` (the bug file's folder). */
export async function replayBug(bug: BugFile, dir: string, opts: ReplayOptions = {}): Promise<ReplayReport> {
  const settleMs = opts.settleMs ?? 60_000;
  const { log } = bug;
  const findings: string[] = [], warnings: string[] = [];
  const paths = pathsOf(bug, dir, opts, warnings);
  sayWhatTheLogLost(bug, findings, warnings);

  const actions = log.actions.filter((a) => {
    if (EVENT_KIND[a.e.type] === undefined) findings.push(`today's app has no event ${JSON.stringify(a.e.type)} (${at(a)}): not replayed`);
    else if (LEFT_OUT[a.e.type] !== undefined) {
      if (a.e.type !== "saveBug") warnings.push(`${a.e.type} (${at(a)}) is not replayed: it ${LEFT_OUT[a.e.type]}`);
    } else return true;
    return false;
  });
  const loads = log.answers.flatMap((x) => {
    const what = loadOf(x.type, x.key);
    return what === null ? [] : [{ n: x.n, what }];
  });

  const rigs: Rig[] = [];
  let where = "";
  const found = (what: string) => {
    const f = `${where}: ${what}`;
    if (!findings.includes(f)) findings.push(f);
  };
  const rejected = (e: unknown) => found(`an unhandled rejection: ${say(e)}`);
  process.on("unhandledRejection", rejected);

  /** A rig with the bug's files asked for, in the state the session's log began at; `seen` is what it has loaded. */
  const open = (run: "settled" | "recorded" | "fresh", start: BugFile["log"]["start"]) => {
    const rig = rigOver(paths, run === "recorded");
    rigs.push(rig);
    (rig.store as unknown as { state: State }).state = { ...initialState, ...start };
    const own = new BugLog(() => performance.now());
    rig.store.observe(own.observe);
    opts.plant?.(rig, run);
    where = `${run} run, opening the files`;
    guarded(() => rig.effects.openSet({ model: paths.model ?? null, geometry: paths.geometry ?? null, results: paths.results ?? null, particles: paths.particles ?? null }));
    const seen = () => new Set(own.snapshot(rig.store.get()).answers.map((x) => loadOf(x.type, x.key)));
    return { rig, seen };
  };
  const guarded = (fn: () => void): boolean => {
    try {
      fn();
      return true;
    } catch (e) {
      found(`threw: ${say(e)}`);
      return false;
    }
  };
  /** O2: a change of the scene since its last render has a frame on its way; then draw it. */
  const look = (rig: Rig) => {
    guarded(() => {
      if (!rig.v.frames.pending && rig.frames.changed()) found("the scene changed with no frame on its way (a missed frame)");
      rig.v.frames.flush();
    });
    for (const s of rig.frames.stale.splice(0)) found(`stale upload: ${s}`);
  };
  const waitFor = async (rig: Rig, ok: () => boolean, what: string): Promise<boolean> => {
    const until = performance.now() + settleMs;
    await tick();
    while (!ok()) {
      look(rig);
      if (performance.now() > until) {
        found(`${what} in ${settleMs / 1000} s`);
        return false;
      }
      await new Promise((r) => setTimeout(r, 5));
    }
    look(rig);
    return true;
  };
  const settle = async (rig: Rig) => {
    const ok = await waitFor(rig, () => settled(rig, rig.v.viewport), "never settled");
    // What lands after the state says it is settled (an index dispatched a turn later): three more turns.
    for (let i = 0; i < 3; i++) {
      await tick();
      look(rig);
    }
    return ok && (settled(rig, rig.v.viewport) || waitFor(rig, () => settled(rig, rig.v.viewport), "never settled"));
  };

  const play = async (run: "settled" | "recorded"): Promise<Rig> => {
    const { rig, seen } = open(run, log.start);
    let t = 0, waited = 0;
    for (const a of actions) {
      where = `${run} run, ${at(a)}`;
      const before = loads.filter((l) => l.n < a.n).map((l) => l.what);
      const loading = loads.some((l) => l.n > a.n && !before.includes(l.what));
      if (before.length > waited) {
        waited = before.length;
        const missing = () => before.filter((w) => !seen().has(w));
        if (!(await waitFor(rig, () => missing().length === 0, "a file read before this gesture was not read here"))) waited = Infinity;
        if (run === "recorded") await settle(rig);
      }
      // A gesture made while the files were still being read is made here too before they are.
      if (run === "settled" && !loading) await settle(rig);
      else if (run === "recorded" && a.t - t > 1) {
        await new Promise((r) => setTimeout(r, Math.min(a.t - t, GAP_MS)));
        look(rig);
      }
      t = a.t;
      const met = rig.store.get();
      const e: Event = a.e.type === "cameraMoved" ? { type: "setCamera", to: a.e.pose } : a.e;
      const off = run === "settled" ? rig.store.subscribe(() => look(rig)) : () => {};
      const ok = guarded(() => rig.store.dispatch(e));
      off();
      if (ok && !a.noop && a.of === undefined && a.e.type !== "cameraMoved" && rig.store.get() === met) found("changed something in the session, and nothing here (refused, or already so)");
    }
    where = `${run} run, the end`;
    await waitFor(rig, () => loads.every((l) => seen().has(l.what)), "a file read in the session was not read here");
    await settle(rig);
    return rig;
  };

  let scene: SceneSnapshot;
  try {
    const a = await play("settled"), b = await play("recorded");
    const ends = { a: drawnBy(a.v.viewport), b: drawnBy(b.v.viewport) };
    where = "the end of the recorded run against the settled one's";
    for (const d of differences(ends.b, ends.a)) found(`${d.at}: ${named(d.what, "recorded", "settled")}`);
    const facts = { a: bugFactsOf(a.store.get()), b: bugFactsOf(b.store.get()) };
    for (const d of factsApart(facts.b, facts.a)) found(d);
    where = "the end of the settled run against the session's (recorded, replayed)";
    for (const d of factsApart(bug.facts, facts.a)) {
      // The window fits the camera to its own size, so a pose no gesture recorded may differ.
      if (d.startsWith("camera")) warnings.push(`the camera is not where the session left it: ${d}`);
      else found(d);
    }
    scene = ends.b;
    await againstFresh(b.store.get(), { recorded: ends.b, settled: ends.a });
  } finally {
    // A rejection is told a turn after it happened.
    await tick();
    process.off("unhandledRejection", rejected);
    for (const r of rigs) r.dispose();
  }

  /** O1: what a fresh run taken straight to `s` draws, against both runs' ends; said, and not compared, where it does not get there. */
  async function againstFresh(s: State, ends: Record<string, SceneSnapshot>): Promise<void> {
    if (s.phase.at === null) {
      warnings.push("no fresh run to compare with: no model is shown at the end");
      return;
    }
    const { rig } = open("fresh", {});
    await settle(rig);
    where = "the fresh run";
    for (const e of straightTo(s)) guarded(() => rig.store.dispatch(e));
    await settle(rig);
    const apart = factsApart(sceneState(s), sceneState(rig.store.get()));
    if (apart.length) {
      warnings.push(`the end was not compared with a fresh run: the direct path does not set ${[...new Set(apart.map((d) => d.split(":")[0]))].join(", ")}`);
      return;
    }
    const fresh = drawnBy(rig.v.viewport);
    for (const [run, drawn] of Object.entries(ends)) {
      where = `the end of the ${run} run against a fresh run taken straight there`;
      for (const d of differences(drawn, fresh)) found(`${d.at}: ${named(d.what, run, "fresh")}`);
    }
  }

  return { findings, warnings, timeline: timelineOf(bug), scene };
}

const at = (a: BugAction): string => `gesture ${a.n} at ${(a.t / 1000).toFixed(2)} s, ${short(a.e)}`;
const named = (what: string, live: string, fresh: string): string => what.replace(/\blive\b/g, live).replace(/\bfresh\b/g, fresh);

/** The files to open; warns of the ones that are not as they were, and throws when one is not there. */
function pathsOf(bug: BugFile, dir: string, opts: ReplayOptions, warnings: string[]): Paths {
  const paths: Paths = {};
  for (const kind of ["model", "geometry", "results", "particles"] as const) {
    const ref = bug.files[kind];
    const other = kind === "model" || kind === "results" ? opts[kind] : undefined;
    if (other !== undefined) {
      paths[kind] = resolve(other);
      warnings.push(`the ${kind} file is ${other}, given in place of the session's`);
    } else if (ref) {
      const path = (paths[kind] = isAbsolute(ref.path) ? ref.path : resolve(dir, ref.path));
      const now = statSync(path, { throwIfNoEntry: false });
      if (!now) {
        if (ref.size === null) continue; // It was not there when the bug was saved either: open it, and see it fail.
        throw new Error(`the ${kind} file is not there: ${path}${kind === "model" || kind === "results" ? ` (give it with --${kind}=<path>)` : ""}`);
      }
      const was = [ref.size !== null && ref.size !== now.size ? `${ref.size} bytes then, ${now.size} now` : "", ref.mtimeMs !== null && ref.mtimeMs !== now.mtimeMs ? `written ${new Date(ref.mtimeMs).toISOString()} then, ${now.mtime.toISOString()} now` : ""].filter(Boolean);
      if (was.length) warnings.push(`the ${kind} file ${basename(path)} changed since the bug was saved: ${was.join("; ")}`);
    }
  }
  return paths;
}

/** What the file itself says it does not hold. */
function sayWhatTheLogLost(bug: BugFile, findings: string[], warnings: string[]): void {
  const { dropped, broken, answers } = bug.log;
  if (dropped.actions) findings.push(`NOT THE WHOLE SESSION: the log let go of its ${dropped.actions} oldest gestures at its cap, so what they set is missing from this replay`);
  if (broken !== null) findings.push(`NOT THE WHOLE SESSION: the recorder failed in the window (${broken}), so gestures may be missing`);
  if (dropped.answers) warnings.push(`the timeline let go of its ${dropped.answers} oldest answers`);
  const changed = answers.filter((x) => x.type === "fileChanged").length;
  if (changed) warnings.push(`files were rewritten ${changed} times during the session; the replay reads only what is there now`);
  const results = new Set(answers.flatMap((x) => (x.type === "fileOpened" && x.key.includes("artifact=results") ? [x.key] : [])));
  if (results.size > 1) warnings.push("the session opened more than one results file; the replay opens only the last");
}

/** The events that take a set just opened straight to `s`: o1.ts's, and before its phase each overlay card's controls (`auto`: a size the effects chose stays theirs). */
function straightTo(s: State): Event[] {
  const cards = CARDS.map((c) => {
    const held = c.held(s) as Record<string, unknown>;
    const set = Object.fromEntries(["on", "auto", ...Object.keys(c.controls(s))].filter((k) => held[k] !== undefined).map((k) => [k, held[k]]));
    return { type: c.type, ...set } as unknown as Event;
  });
  const events = replayOf(s);
  return [...events.slice(0, -1), ...cards, events.at(-1)!];
}

/** What the scene is built from, in the state: two runs that agree on it must draw the same. */
function sceneState(s: State) {
  const { camera: _camera, files: _files, cards: _cards, ...facts } = bugFactsOf(s);
  return {
    ...facts,
    visibility: s.visibility,
    contour: s.visibility.colourBy === "contour" ? facts.contour : null,
    selection: { elements: s.selection.decls, nodes: s.selection.nodes },
    nodes: s.nodes.on ? s.nodes : null,
    gaussPoints: s.gaussPoints.on ? { size: s.gaussPoints.size } : null,
    lineDiagram: s.lineDiagram.on ? { component: s.lineDiagram.component, scale: s.lineDiagram.scale, plane: s.lineDiagram.plane, fill: s.lineDiagram.fill, flipSign: s.lineDiagram.flipSign, cmap: s.lineDiagram.cmap } : null,
    cards: Object.fromEntries(CARDS.map((c) => [c.type, (c.held(s) as { on: boolean }).on ? c.held(s) : null])),
  };
}

/** Where two plain values differ, as `path: a, b`, at most 8; numbers to a relative 1e-6. */
function factsApart(a: unknown, b: unknown): string[] {
  const out: string[] = [];
  const text = (v: unknown) => (v === undefined ? "nothing" : JSON.stringify(v).slice(0, 120));
  const walk = (x: unknown, y: unknown, path: string) => {
    if (out.length >= 8 || Object.is(x, y)) return;
    if (typeof x === "number" && typeof y === "number" && Math.abs(x - y) <= 1e-6 * Math.max(1, Math.abs(y))) return;
    if (x !== null && y !== null && typeof x === "object" && typeof y === "object" && Array.isArray(x) === Array.isArray(y) && !(Array.isArray(x) && x.length !== (y as unknown[]).length)) {
      // An error names the file by its path, which a replay may read elsewhere: the status says the read failed.
      for (const k of new Set([...Object.keys(x), ...Object.keys(y)])) if (k !== "error") walk((x as Record<string, unknown>)[k], (y as Record<string, unknown>)[k], path ? `${path}.${k}` : k);
    } else out.push(`${path}: ${text(x)}, ${text(y)}`);
  };
  walk(a, b, "");
  return out;
}

/** The log in the order it happened: a line per gesture, and one per run of answers of a type. */
function timelineOf(bug: BugFile): string[] {
  const rows = [...bug.log.actions.map((a) => ({ n: a.n, t: a.t, a, x: null as BugAnswer | null })), ...bug.log.answers.map((x) => ({ n: x.n, t: x.t, a: null as BugAction | null, x }))].sort((p, q) => p.n - q.n);
  const out: string[] = [];
  const time = (t: number) => `${(t / 1000).toFixed(2).padStart(8)} s`;
  for (let i = 0; i < rows.length; i++) {
    const { a, x, t } = rows[i]!;
    if (a) out.push(`${time(t)}  > ${short(a.e)}${a.of ? ` (the last of ${a.of})` : ""}${a.noop ? " (changed nothing)" : ""}`);
    else {
      let last = i;
      while (rows[last + 1]?.x?.type === x!.type) last++;
      out.push(`${time(t)}      ${x!.type} ${rows[last]!.x!.key}${last > i ? ` (the last of ${last - i + 1})` : ""}`.trimEnd());
      i = last;
    }
  }
  return out;
}

/** `file` replayed: `readBug` and `replayBug` with its folder, for a test. */
export function replayFile(file: string, opts?: ReplayOptions): Promise<ReplayReport> {
  return replayBug(readBug(file), dirname(resolve(file)), opts);
}
