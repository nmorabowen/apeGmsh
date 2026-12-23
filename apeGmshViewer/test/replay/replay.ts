// The replay of a saved bug (ADR 0145 Amendment 1): an `.apebug.json` (src/state/bugLog.ts) run again on a real
// `Viewport` in Node (test/contract/headless.ts), for `scripts/replayBug.ts` and for a test.
//
// The person's gestures are dispatched twice, each time into a new store, effects and viewport:
//   settled   every read answered and every frame drawn between two gestures;
//   recorded  the gestures of one tick together, the gaps between the others as recorded but at most `GAP_MS`: a read is
//             still out when the next gesture comes, as in the window, and one asked first is answered last (`firstLast`).
// What is wrong is a finding: a throw, a run that never settles, a change drawn by no frame (O2, frameWatch.ts), two
// ends that differ, an end that a new viewport over the same state does not draw (O1: `againstNew`), a layer that stays
// where it is while its nodes move (`movement`), a gesture today's app does not know or refuses, and a replay that does not
// end where the session did.
// What makes the replay less than the session (a file that changed since, a read that went another way) is a warning.

import { readFileSync, statSync } from "node:fs";
import { basename, dirname, isAbsolute, resolve } from "node:path";
import * as h5wasm from "h5wasm/node";
import type * as THREE from "three";
import type { Bridge } from "../../src/effects.ts";
import { openGeometry } from "../../src/main/loader/zones.ts";
import { readParticleSet } from "../../src/main/results.ts";
import type { ResultsH5 } from "../../src/reader/results.ts";
import { BUG_FORMAT, BUG_VERSION, type BugAction, type BugAnswer, bugFactsOf, type BugFile, BugLog, EVENT_KIND } from "../../src/state/bugLog.ts";
import { initialState, Store } from "../../src/state/store.ts";
import type { Event, EventType, State } from "../../src/state/types.ts";
import { harness, tick, withThemeTarget } from "../contour/harness.ts";
import { planesOf, watchFrames } from "../contract/frameWatch.ts";
import { drawnBy, settled, viewportOver } from "../contract/headless.ts";
import { CONTRACTS, type LayerName, nodalDisplacement, nodeLookup, POSITION_ATTRS } from "../contract/layerContracts.ts";
import { differences, type SceneSnapshot, snapshot } from "../contract/sceneSnapshot.ts";
import { inWords, layersApart } from "./plainly.ts";

/** What this replay does not look at, said with every report. */
export const CANNOT_SEE = [
  "the GPU and the pixels (no WebGL: the scene three.js is handed is compared, not the image)",
  "the session's own scene: it is not in the file, only the picture and the state at the end are",
  "what is wrong the same way every time (a value, a colour, a layer that never shows): of that kind only a layer that does not move with its nodes is looked for",
  "a wrong value in the state itself (a contour range left from another step): both runs, and any viewport over that state, show it alike",
  "the real window: its size, focus, dialogs, mouse picking, a held section slider, the choice of perspective or orthographic",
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

type Run = "settled" | "recorded";

export interface ReplayOptions {
  /** other files than the ones the bug names */
  model?: string;
  results?: string;
  /** how long a run may take to settle after a gesture (ms) */
  settleMs?: number;
  /** a test's way in: what it breaks in each run before the first gesture */
  plant?: (rig: Rig, run: Run) => void;
}

export interface ReplayReport {
  /** each a plain sentence, then a line for where and one per detail */
  findings: string[];
  /** what may be wrong and cannot be told from here, by layer: where to look first when nothing is found */
  leads: { layer: string; what: string }[];
  warnings: string[];
  /** what was compared to find them: nothing else is known to be right */
  compared: string[];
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
/** How many gestures that failed the same way are told one by one; a run stops at that many throws. */
const SAME = 3;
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

/** The store and effects over main's readers (test/contour/harness.ts), with the doors of the geometry, the particles and AEM too; `late` as `firstLast`. */
export function appOver(particles: string | undefined, late: boolean) {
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
    particleSet: () => readParticleSet(h5, h5wasm.ready, particles!),
    aemIndex: async (path) => h.host.aemIndex(path),
    readAemModel: read(async (r) => h.host.readAemModel(r)),
    readAemOutput: read(async (r) => h.host.readAemOutput(r)),
  };
  const h: ReturnType<typeof harness> = withThemeTarget(harness({ bridge: doors }));
  return h;
}

/**
 * `appOver` with a viewport, as headless.ts wires it, in the state the session's log began at. The viewport is built over
 * that state: a section plane, a switch or an opacity kept from an earlier model is there when it opens, and no event says so.
 */
function rigOver(paths: Paths, late: boolean, start: Partial<State>) {
  const h = appOver(paths.particles, late);
  (h.store as unknown as { state: State }).state = { ...initialState, ...start };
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
    // A model and its geometry read again together.
    case "setLoaded":
      return "model";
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
  const findings: string[] = [], leads: ReplayReport["leads"] = [], warnings: string[] = [], compared: string[] = [];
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
  const opens = log.answers.flatMap((x) => (x.type === "fileOpened" ? [{ n: x.n, what: /artifact=(\w+)/.exec(x.key)?.[1] as "model" | "geometry" | "results" }] : []));
  // A file opened once more after it was read (the run wrote it again): the replay reads what is there now at the same place.
  const rereads = opens.filter((o) => loads.some((l) => l.what === o.what && l.n < o.n));
  /** Whether a file was still being read when the gesture `n` was made. */
  const readingAt = (n: number) => loads.some((l) => l.n > n && Math.max(-1, ...loads.filter((x) => x.what === l.what && x.n < n).map((x) => x.n)) <= Math.max(-1, ...opens.filter((x) => x.what === l.what && x.n < n).map((x) => x.n)));

  const rigs: Rig[] = [];
  let where = "";
  const tell = (list: string[], what: string, details: readonly string[] = []) => {
    const f = [what, `(${where})`, ...details].join("\n    ");
    if (!list.includes(f)) list.push(f);
  };
  const found = (what: string, details?: readonly string[]) => tell(findings, what, details);
  /** What the session's earlier files may explain is a warning: they were written over. */
  const apart = (what: string, before = rereads.length > 0) => (before ? tell(warnings, `${what} (the files were written again in the session; the earlier ones are gone)`) : found(what));
  const rejected = (e: unknown) => found(`the app threw where nothing caught it (an unhandled rejection): ${say(e)}`);
  process.on("unhandledRejection", rejected);

  /** A rig with the bug's files asked for, in the state the session's log began at; `seen` is what it has loaded. */
  const open = (run: Run) => {
    const rig = rigOver(paths, run === "recorded", log.start);
    rigs.push(rig);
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
      found(`the app threw: ${say(e)}`);
      return false;
    }
  };
  /** O2: a change of the scene since its last render has a frame on its way; then draw it. */
  const look = (rig: Rig) => {
    guarded(() => {
      if (!rig.v.frames.pending && rig.frames.changed()) found("what is drawn changed and nothing asked for a redraw: the window keeps the old picture (a missed frame)");
      rig.v.frames.flush();
    });
    for (const s of rig.frames.stale.splice(0)) found(`new values were written and not sent to the GPU, which draws the old ones (a stale upload): ${s}`);
  };
  const waitFor = async (rig: Rig, ok: () => boolean, what: string): Promise<boolean> => {
    const until = performance.now() + settleMs;
    await tick();
    while (!ok()) {
      look(rig);
      if (performance.now() > until) {
        found(`${what} within ${settleMs / 1000} s`);
        return false;
      }
      await new Promise((r) => setTimeout(r, 5));
    }
    look(rig);
    return true;
  };
  const settle = async (rig: Rig) => {
    // A file told changed is read a moment later: until then it is stale, and nothing is in flight.
    const quiet = () => settled(rig, rig.v.viewport) && !Object.values(rig.store.get().artifacts).some((x) => x?.stale && x.status !== "failed");
    const ok = await waitFor(rig, quiet, "the app never settled: a read or a redraw was still out");
    // What lands after the state says it is settled (an index dispatched a turn later): three more turns.
    for (let i = 0; i < 3; i++) {
      await tick();
      look(rig);
    }
    return ok && (quiet() || waitFor(rig, quiet, "the app never settled: a read or a redraw was still out"));
  };

  /** The run of the gestures; `whole` is false when it stopped before the last. */
  const play = async (run: Run): Promise<{ rig: Rig; whole: boolean }> => {
    const { rig, seen } = open(run);
    let t = 0, waited = 0, reread = 0;
    const same = new Map<string, { n: number; earlier: boolean }>();
    for (const [i, a] of actions.entries()) {
      where = `${run} run, ${at(a)}`;
      const before = loads.filter((l) => l.n < a.n).map((l) => l.what), reading = readingAt(a.n), landed = before.length > waited;
      if (landed) {
        waited = before.length;
        const missing = () => before.filter((w) => !seen().has(w));
        if (!(await waitFor(rig, () => missing().length === 0, "a file the session read before this gesture was not read here"))) waited = Infinity;
      }
      for (; rereads[reread] && rereads[reread]!.n < a.n; reread++) {
        const path = paths[rereads[reread]!.what];
        if (run === "settled") await settle(rig);
        if (path !== undefined) guarded(() => rig.store.dispatch({ type: "fileChanged", path }, "app"));
      }
      // A gesture made while a file was still being read is made here too before it is.
      if (!reading && (run === "settled" || landed)) await settle(rig);
      else if (run === "recorded" && a.t - t > 1) {
        await new Promise((r) => setTimeout(r, Math.min(a.t - t, GAP_MS)));
        look(rig);
      }
      t = a.t;
      const met = rig.store.get();
      const e: Event = a.e.type === "cameraMoved" ? { type: "setCamera", to: a.e.pose } : a.e;
      const off = run === "settled" ? rig.store.subscribe(() => look(rig)) : () => {};
      let wrong: string | null = null, threw = false;
      try {
        rig.store.dispatch(e);
        if (!a.noop && a.of === undefined && a.e.type !== "cameraMoved" && rig.store.get() === met) wrong = `${a.e.type} changed something in the session, and nothing here (refused, or already so)`;
      } catch (err) {
        threw = true;
        wrong = `the app threw on ${a.e.type}: ${say(err)}`;
      }
      off();
      if (wrong === null) continue;
      const earlier = a.n < (rereads.at(-1)?.n ?? -1), kind = `(${a.e.type}) ${threw ? "threw" : "changed nothing here"}`, key = `${kind}|${earlier}`;
      const n = (same.get(key)?.n ?? 0) + 1;
      same.set(key, { n, earlier });
      if (n <= SAME) apart(wrong, earlier);
      if (n >= SAME && !earlier && threw) {
        found(`stopped here: ${n} gestures ${kind}; the ${actions.length - i - 1} that followed were not replayed`);
        return { rig, whole: false };
      }
    }
    where = `${run} run, the end`;
    for (const [key, { n, earlier }] of same) if (n > SAME) apart(`${n - SAME} more gestures ${key.split("|")[0]} like that`, earlier);
    for (; rereads[reread]; reread++) {
      const path = paths[rereads[reread]!.what];
      if (path !== undefined) guarded(() => rig.store.dispatch({ type: "fileChanged", path }, "app"));
    }
    await waitFor(rig, () => loads.every((l) => seen().has(l.what)), "a file read in the session was not read here");
    await settle(rig);
    return { rig, whole: true };
  };

  let scene: SceneSnapshot;
  try {
    const settledRun = await play("settled"), recordedRun = await play("recorded");
    const a = settledRun.rig, b = recordedRun.rig;
    scene = drawnBy(b.v.viewport);
    if (settledRun.whole && recordedRun.whole) {
      compared.push("the state and the scene at the end, played one gesture at a time and at the recorded pace");
      where = "the end of the recorded run against the settled one's";
      const speeds = ["at the recorded pace", "one gesture at a time"] as const;
      for (const d of layersApart(scene, drawnBy(a.v.viewport), speeds, a.store.get().mesh?.radius ?? null)) found(d.plain, d.details);
      const facts = { a: bugFactsOf(a.store.get()), b: bugFactsOf(b.store.get()) };
      for (const d of factsApart(facts.b, facts.a, speeds)) found(d);
      compared.push("the state at the end and the session's");
      where = "the end of the settled run against the session's";
      for (const d of factsApart(bug.facts, facts.a, ["in the session", "in the replay"])) {
        // The window fits the camera to its own size, so a pose no gesture recorded may differ.
        if (d.startsWith("camera")) warnings.push(`the camera is not where the session left it: ${d}`);
        else apart(d);
      }
      await againstNew(a);
      await movement(a);
    }
  } finally {
    // A rejection is told a turn after it happened.
    await tick();
    process.off("unhandledRejection", rejected);
    for (const r of rigs) r.dispose();
  }

  /**
   * O1: the scene of `rig` against that of a second viewport built now over the same store, blobs and effects. It draws
   * from the state it finds and has no past, so a drawing the live one left stale differs, whatever the state is.
   */
  async function againstNew(rig: Rig): Promise<void> {
    where = "the end of the settled run against a new viewport over the same state";
    const live = drawnBy(rig.v.viewport), planes = planesOf(rig.v);
    const v = viewportOver(rig);
    try {
      v.viewport.buildingCamera.instant = true;
      // The camera is no part of the state's drawing, but the diagrams drawn towards it and the handles' sizes follow it.
      v.viewport.setProjection(rig.v.viewport.projection);
      v.viewport.nav.place(rig.v.viewport.currentPose());
      await settle({ ...rig, v, frames: watchFrames(v) });
      for (const d of layersApart(live, drawnBy(v.viewport), ["after these gestures", "in a new view"], rig.store.get().mesh?.radius ?? null)) found(d.plain, d.details);
      if (planesOf(v) !== planes) found("the section planes do not cut where the state says", [`${planes || "none"} after these gestures, ${planesOf(v) || "none"} in a new view`]);
    } finally {
      v.dispose();
      rig.effects.setFrameTarget(rig.v.viewport);
    }
    compared.push("the scene at the end and a new viewport's over the same state");
  }

  /**
   * What stays where it is when the deformed shape's scale changes, though a layer follows the shape unless its contract
   * says why not (layerContracts.ts): wrong the same way in every run, so no comparison shows it. A layer drawn on nodes that
   * move is a finding; one on no node, or where a node that moves and one that stands still meet (a spring to the ground), is
   * a lead; one on nodes that stand still (a support) is right.
   */
  async function movement(rig: Rig): Promise<void> {
    where = "the end of the settled run, the deformed shape at another scale";
    const s = rig.store.get();
    if (s.phase.at?.kind !== "results" || !s.mesh?.nodes) return;
    if (!s.deform.on) guarded(() => rig.store.dispatch({ type: "setDeform", on: true }));
    await settle(rig);
    const u = nodalDisplacement(rig);
    let largest = 0;
    for (const id of rig.blobs.get(s.mesh.nodes.ids)) largest = Math.max(largest, Math.hypot(...u(id)));
    if (largest === 0) return;
    const drawn = () => {
      const layers = (rig.v.viewport as unknown as { layers: { layers: Record<string, { root: THREE.Object3D }> } }).layers.layers;
      return new Map(Object.entries(layers).filter(([name]) => !("staysUndeformed" in CONTRACTS[name as LayerName]) && !("notAMeshOverlay" in CONTRACTS[name as LayerName])).map(([name, l]) => [name, snapshot(l.root)]));
    };
    const was = drawn(), radius = s.mesh.radius, to = radius / largest;
    guarded(() => rig.store.dispatch({ type: "setDeformScale", scale: Math.abs(to / s.deform.scale - 1) < 0.5 ? 3 * to : to }));
    await settle(rig);
    const now = drawn(), nodesAt = nodeLookup(rig, s);
    const still = [...was].filter(([name, one]) => pointsOf(one).length > 0 && differences(one, now.get(name)!, 1).length === 0);
    const others = [...was].filter(([name, one]) => pointsOf(one).length > 0 && !still.some(([n]) => n === name)).map(([name]) => inWords(name));
    // A model whose only segments are zero-length springs draws each collapsed on its first node (#3138), which may be the ground:
    // no lead there, and a finding all the same where both nodes move.
    const line = rig.blobs.f32(s.mesh.linePositions);
    const collapsed = line.every((_, i) => i % 6 > 2 || line[i] === line[i + 3]);
    for (const [name, one] of still) {
      const points = pointsOf(one);
      const on = points.map((p) => nodesAt(...p)).filter((ids) => ids.length > 0);
      const moves = (id: number) => Math.hypot(...u(id)) > 1e-3 * largest;
      if (on.some((ids) => ids.every(moves))) found(`${inWords(name)}: did not move when the scale of the deformed shape changed, though the nodes under them did`);
      // Where nothing drawn moves, the layer agrees with the mesh under it.
      else if (!(name === "lines" && collapsed) && others.length && (on.length === 0 || on.some((ids) => ids.some(moves)))) {
        const why = on.length === 0 ? "No node is under them" : "They are where a node that moves and one that stands still meet";
        leads.push({ layer: inWords(name), what: `did not move when the scale of the deformed shape changed, while ${others.join(", ")} did. ${why}, so the replay cannot prove they should have. In the window: show the deformed shape, change its scale, and see whether they stay behind` });
      }
    }
    compared.push("each drawn layer before and after a change of the deformed shape's scale");
  }

  return { findings, leads, warnings, compared, timeline: timelineOf(bug), scene };
}

/** The points a layer's drawing places (an instanced glyph's own template is not one). */
const pointsOf = (s: SceneSnapshot): [number, number, number][] =>
  Object.values(s).flatMap(({ meta, values }) =>
    Object.entries(values).flatMap(([name, v]) => (POSITION_ATTRS.has(name) && !(name === "position" && /instances=\d/.test(meta)) ? Array.from({ length: Math.floor(v.length / 3) }, (_, i): [number, number, number] => [v[3 * i]!, v[3 * i + 1]!, v[3 * i + 2]!]) : [])),
  );

const at = (a: BugAction): string => `gesture ${a.n} at ${(a.t / 1000).toFixed(2)} s, ${short(a.e)}`;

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
  const { dropped, folded, broken, answers } = bug.log;
  if (dropped.actions) findings.push(`NOT THE WHOLE SESSION: the log let go of its ${dropped.actions} oldest gestures at its cap, so what they set is missing from this replay`);
  if (folded) warnings.push(`the log folded ${folded} of its older drags and steps into where they ended`);
  if (broken !== null) findings.push(`NOT THE WHOLE SESSION: the recorder failed in the window (${broken}), so gestures may be missing`);
  if (dropped.answers) warnings.push(`the timeline let go of its ${dropped.answers} oldest answers`);
  const changed = answers.filter((x) => x.type === "fileChanged").length;
  if (changed) warnings.push(`files were written again ${changed} times during the session; the replay reads what is there now each time`);
  const results = new Set(answers.flatMap((x) => (x.type === "fileOpened" && x.key.includes("artifact=results") ? [x.key] : [])));
  if (results.size > 1) warnings.push("the session opened more than one results file; the replay opens only the last");
}

/** Where two states differ, as `path is a inA, b inB`, at most 8; numbers to a relative 1e-6. */
function factsApart(a: unknown, b: unknown, [inA, inB]: readonly [string, string]): string[] {
  const out: string[] = [];
  const text = (v: unknown) => (v === undefined ? "nothing" : JSON.stringify(v).slice(0, 120));
  const walk = (x: unknown, y: unknown, path: string) => {
    if (out.length >= 8 || Object.is(x, y)) return;
    if (typeof x === "number" && typeof y === "number" && Math.abs(x - y) <= 1e-6 * Math.max(1, Math.abs(y))) return;
    if (x !== null && y !== null && typeof x === "object" && typeof y === "object" && Array.isArray(x) === Array.isArray(y) && !(Array.isArray(x) && x.length !== (y as unknown[]).length)) {
      // An error names the file by its path, which a replay may read elsewhere: the status says the read failed.
      for (const k of new Set([...Object.keys(x), ...Object.keys(y)])) if (k !== "error") walk((x as Record<string, unknown>)[k], (y as Record<string, unknown>)[k], path ? `${path}.${k}` : k);
    } else out.push(`${path} is ${text(x)} ${inA}, ${text(y)} ${inB}`);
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

/** Why a replay by the build `here` (what `git describe` says of this checkout) may not be the app the bug was saved from; null when it is that one. */
export function otherBuild(bug: BugFile, here: string): string | null {
  if (bug.app.commit === here && !here.endsWith("-dirty")) return null;
  return `the bug was saved by the build ${bug.app.commit ?? "of an unknown commit"}, and this is ${here}: what was fixed or broken between them is not the session's`;
}

/** The last line of a report, and the exit code of scripts/replayBug.ts: a lead alone is neither a finding nor a clean replay. */
export function verdict({ findings, leads, compared }: Pick<ReplayReport, "findings" | "leads" | "compared">): { says: string; code: 0 | 1 | 3 } {
  const count = (n: number, what: string) => `${n} ${what}${n === 1 ? "" : "s"}`;
  const first = leads.length ? `${count(leads.length, "lead")} above: look at the ${[...new Set(leads.map((l) => l.layer))].join(", then the ")} first` : "";
  if (findings.length) return { says: `${count(findings.length, "finding")} above${leads.length ? `, and ${first}` : ""}.`, code: 1 };
  const rest = `Compared: ${compared.join("; ")}.\nWhat the session itself drew is not in the file: look at its picture (--png).`;
  return leads.length ? { says: `Nothing proven; ${first}.\n${rest}`, code: 3 } : { says: `Nothing found. ${rest}`, code: 0 };
}

/** `file` replayed: `readBug` and `replayBug` with its folder, for a test. */
export function replayFile(file: string, opts?: ReplayOptions): Promise<ReplayReport> {
  return replayBug(readBug(file), dirname(resolve(file)), opts);
}
