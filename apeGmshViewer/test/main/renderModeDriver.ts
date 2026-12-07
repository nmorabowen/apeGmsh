// Loads main/modes/render.ts in plain Node, with `electron` resolved to ./electronStub.ts, and
// runs `agentStartup`, `registerRender`, `whereStopped` and `abandonRender` as main.ts does
// (test/main/renderMode.test.ts, VR5-t #3301). args.ts reads argv when it loads, so each command
// line is one child process; the case names which scenario this one runs.
//
//   node test/main/renderModeDriver.ts --dir=<tmp> --case=<name> --mode=<render|describe|capture> [--spec=.. --file=.. --out=..]
//
// `app.exit` and `app.setPath` are recorders, stderr is captured, and a window is a stand-in
// whose `capturePage` answers a fixed image (or never, for a capture left in flight). One
// `RENDER_MODE {json}` line is printed.

import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { registerHooks } from "node:module";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const STUB = new URL("./electronStub.ts", import.meta.url).href;
registerHooks({
  resolve: (specifier, context, next) => (specifier === "electron" ? { url: STUB, shortCircuit: true } : next(specifier, context)),
});

const opt = (name: string) => process.argv.find((a) => a.startsWith(`--${name}=`))?.slice(name.length + 3);
const which = opt("case");
const dir = opt("dir");
if (!which || !dir) throw new Error("renderModeDriver needs --case= and --dir=");

const stderr: string[] = [];
process.stderr.write = ((s: string | Uint8Array) => (stderr.push(String(s)), true)) as typeof process.stderr.write;
const exits: number[] = [];
const setPaths: [string, string][] = [];
let quits = 0;
let closes = 0;
let ending = false;
const stub = (await import(STUB)) as typeof import("./electronStub.ts");
Object.assign(stub.app, {
  exit: (code: number) => void exits.push(code),
  setPath: (name: string, path: string) => void setPaths.push([name, path]),
  quit: () => void quits++,
});

// A window whose page captures as `png`, 4 x 3 px, the same each time; `hang` never answers.
const png = Uint8Array.from([137, 80, 78, 71, 13, 10, 26, 10, 1, 2, 3]);
const image = { toBitmap: () => Buffer.from([1, 2, 3, 4]), getSize: () => ({ width: 4, height: 3 }), isEmpty: () => false, toPNG: () => png };
let hang = false;
const win = { webContents: { capturePage: () => (hang ? new Promise(() => undefined) : Promise.resolve(image)) } };
Object.assign(stub.BrowserWindow, { fromWebContents: () => win });

const render = (await import(pathToFileURL(join(import.meta.dirname, "..", "..", "src", "main", "modes", "render.ts")).href)) as typeof import("../../src/main/modes/render.ts");
const { Study } = (await import(pathToFileURL(join(import.meta.dirname, "..", "..", "src", "main", "session.ts")).href)) as typeof import("../../src/main/session.ts");

const never = (what: string) => () => {
  throw new Error(`renderModeDriver: ${what} is not part of case ${which}`);
};
const study = new Study({ read: never("read"), watch: never("watch"), note: () => undefined, recheck: never("recheck"), confined: never("confined") });
const ended: string[] = [];

function register(): void {
  render.registerRender({
    rowSet: never("rowSet"),
    closeCompare: never("closeCompare"),
    headlessEnd: (r) => void ended.push(r),
    errText: (e) => (e instanceof Error ? e.message : String(e)),
    shown: (x) => String(x),
    resultsHost: { close: () => void closes++ } as never,
    isEnding: () => ending,
    markEnding: () => void (ending = true),
  });
}

/** What a handler answered, or the message it threw. */
async function call(channel: string, ...args: unknown[]): Promise<unknown> {
  const h = stub.handlers.get(channel);
  if (!h) throw new Error(`no handler for ${channel}`);
  try {
    return { ok: await h({ sender: {} }, ...args) };
  } catch (err) {
    return { threw: err instanceof Error ? err.message : String(err) };
  }
}

/** The folder's file names, sorted ([] when it does not exist). */
const listing = (p: string) => (existsSync(p) ? readdirSync(p).sort() : []);

const out = opt("out");
const answer: Record<string, unknown> = {};
const PROFILE = ".chromium";

// A spec of three shots over a model file the driver puts down; the run's `--out` is the test's.
function specRun(): void {
  writeFileSync(join(dir!, "m.h5"), "");
  writeFileSync(join(dir!, "spec.json"), JSON.stringify({ spec: "apegmsh-view/1", files: { model: "m.h5" }, shots: [{ name: "a" }, { name: "b" }, { name: "c" }] }));
  const r = render.agentStartup(study);
  answer["startup"] = { refused: r.refused, shots: r.job?.spec.shots.map((s) => s.name) ?? null };
  mkdirSync(join(out!, PROFILE), { recursive: true }); // Chromium makes the profile folder under --out when it starts
  register();
}

if (which === "startup") {
  answer["startup"] = render.agentStartup(study);
} else if (which === "describe") {
  writeFileSync(join(dir, "m.h5"), "");
  answer["startup"] = render.agentStartup(study);
} else if (which === "where-render") {
  specRun();
  answer["before"] = render.whereStopped();
  await call("render:png", "a", png);
  answer["mid"] = render.whereStopped();
  await call("render:png", "b", png);
  await call("render:png", "c", png);
  answer["after"] = render.whereStopped();
} else if (which === "where-capture") {
  register();
  answer["before"] = render.whereStopped();
  answer["still"] = await call("capture:still");
  answer["after"] = render.whereStopped();
} else if (which === "abandon" || which === "abandon-existing") {
  specRun();
  const o = out!;
  await call("render:png", "a", png); // written whole
  void call("render:capture", "b"); // handed out, in flight: its capture never answers
  hang = true;
  await new Promise((r) => setTimeout(r, 20));
  writeFileSync(join(o, "b.png"), "partial"); // what an in-flight write could have left
  writeFileSync(join(o, "c.png"), "not handed out"); // c was never handed out: not this run's to remove
  if (which === "abandon-existing") writeFileSync(join(o, "manifest.json"), "SENTINEL");
  answer["before"] = listing(o);
  render.abandonRender("the page crashed");
  answer["after"] = listing(o);
  answer["manifest"] = existsSync(join(o, "manifest.json")) ? readFileSync(join(o, "manifest.json"), "utf8") : null;
} else if (which === "png") {
  specRun();
  answer["short"] = await call("render:png", "a", png.subarray(0, 7));
  answer["notBytes"] = await call("render:png", "a", "PNG");
  answer["first"] = await call("render:png", "a", png);
  answer["second"] = await call("render:png", "a", png);
  answer["stranger"] = await call("render:png", "zz", png);
  answer["listing"] = listing(out!);
} else {
  throw new Error(`unknown case ${which}`);
}

process.stdout.write(`RENDER_MODE ${JSON.stringify({ stderr, exits, setPaths, quits, closes, ended, ...answer })}\n`);
process.exit(0);
