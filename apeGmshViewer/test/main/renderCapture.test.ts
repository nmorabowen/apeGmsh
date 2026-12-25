// VR5-t3 (#3318): the `render:capture` and `render:done` doors of main/modes/render.ts, which
// check their own arguments (main/ipc.ts marks them `unchecked` for that reason). They run as
// renderMode.test.ts runs the rest of the module: main/modes/render.ts loaded in a child Node
// process with `electron` resolved to ./electronStub.ts, because args.ts reads argv when it loads.
// This file is its own driver: run with `--vr5t3-driver` it is the child, and prints one
// `RENDER_CAPTURE {json}` line; otherwise it is the test. Only the test imports `node:test`.
//
// The render window is a stand-in whose `capturePage` answers queued frames, each with a bitmap,
// a size and the PNG bytes it encodes to, so a test chooses whether the page settles and at what
// size. The spec asks for 80 x 64 (64 is the least it allows); `--capture-tries=3`.
//
// Planted mutations that turn each test red (each reverted before the push):
//   a name not a shot is refused ........ drop `|| !unwritten.has(name)` in `stillPath`
//   no window is refused, shot kept ..... `if (!w || !renderJob)` -> `if (!renderJob)`
//   the settled frame is written ........ `if (same) return img` -> `return img` (no comparison)
//   a page that never settles ........... `return null` at the end of `settledCapture` -> `return img`
//   the spec's width, exactly ........... drop `size.width !== width ||` in `render:capture`
//   the spec's height, exactly .......... drop `|| size.height !== height` in `render:capture`
// An empty capture is 0 x 0 (Electron's empty NativeImage), so the size check refuses it too:
// dropping `img.isEmpty() ||` alone leaves the tests green, an equivalent mutant.
//   render:done needs a manifest ........ drop `if (!r?.manifest) throw ...`
//   render:done exit code ............... `agentExit(refused ? 1 : 0)` -> `agentExit(0)`; and -> `agentExit(1)`
//   render:done stamps the manifest ..... write `r.manifest` instead of `stamped(r.manifest)`
//   no capture once done ................ drop `refuseIfEnding(path)` in `render:capture`
//   render:done needs an agent mode ..... drop `if (!agentMode) throw ...`
//   describe needs its description ...... drop `if (!r?.describe) throw ...`

import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { registerHooks } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const SELF = fileURLToPath(import.meta.url);
const FLAG = "--vr5t3-driver";
const TAG = "RENDER_CAPTURE ";

/** A frame the stand-in window captures: its bitmap (two frames are the same page when equal), size and PNG. */
interface Frame {
  bitmap: number;
  width: number;
  height: number;
  empty?: boolean;
  hang?: boolean;
}
/** The PNG bytes a frame encodes to: the signature, then its bitmap, so the file names the frame it came from. */
const pngOf = (f: Frame): Uint8Array => Uint8Array.from([137, 80, 78, 71, 13, 10, 26, 10, f.bitmap]);

// ---------------------------------------------------------------------------------------------
// The child: main/modes/render.ts against the stub.
// ---------------------------------------------------------------------------------------------

async function drive(): Promise<void> {
  const STUB = new URL("./electronStub.ts", import.meta.url).href;
  registerHooks({
    resolve: (specifier, context, next) => (specifier === "electron" ? { url: STUB, shortCircuit: true } : next(specifier, context)),
  });
  const opt = (name: string) => process.argv.find((a) => a.startsWith(`--${name}=`))?.slice(name.length + 3);
  const which = opt("case");
  const dir = opt("dir");
  const out = opt("out");
  if (!which || !dir) throw new Error("renderCapture driver needs --case= and --dir=");

  const print = process.stdout.write.bind(process.stdout);
  const stdout: string[] = [];
  process.stdout.write = ((s: string | Uint8Array) => (stdout.push(String(s)), true)) as typeof process.stdout.write;
  const stderr: string[] = [];
  process.stderr.write = ((s: string | Uint8Array) => (stderr.push(String(s)), true)) as typeof process.stderr.write;
  const exits: number[] = [];
  let closes = 0;
  let ending = false;
  const stub = (await import(STUB)) as typeof import("./electronStub.ts");
  Object.assign(stub.app, { exit: (code: number) => void exits.push(code), setPath: () => undefined, quit: () => undefined });

  // The window: each capture takes the next queued frame; the last one repeats. `captures` counts them.
  let frames: Frame[] = [];
  let captures = 0;
  const capturePage = () => {
    captures++;
    const f = (frames.length > 1 ? frames.shift() : frames[0])!;
    if (f.hang) return new Promise(() => undefined);
    return Promise.resolve({
      toBitmap: () => Buffer.from([f.bitmap]),
      getSize: () => ({ width: f.width, height: f.height }),
      isEmpty: () => f.empty === true,
      toPNG: () => pngOf(f),
    });
  };
  let window: object | null = { webContents: { capturePage } };
  Object.assign(stub.BrowserWindow, { fromWebContents: () => window });

  const render = (await import(pathToFileURL(join(import.meta.dirname, "..", "..", "src", "main", "modes", "render.ts")).href)) as typeof import("../../src/main/modes/render.ts");
  const { Study } = (await import(pathToFileURL(join(import.meta.dirname, "..", "..", "src", "main", "session.ts")).href)) as typeof import("../../src/main/session.ts");
  const never = (what: string) => () => {
    throw new Error(`renderCapture driver: ${what} is not part of case ${which}`);
  };
  const study = new Study({ read: never("read"), watch: never("watch"), note: () => undefined, recheck: never("recheck"), confined: never("confined") });

  const answer: Record<string, unknown> = {};
  /** What a handler answered, or the message it threw. */
  async function call(channel: string, ...args: unknown[]): Promise<unknown> {
    const h = stub.handlers.get(channel);
    if (!h) throw new Error(`no handler for ${channel}`);
    try {
      return { ok: (await h({ sender: {} }, ...args)) ?? null };
    } catch (err) {
      return { threw: err instanceof Error ? err.message : String(err) };
    }
  }
  const listing = (p: string) => (existsSync(p) ? readdirSync(p).sort() : []);
  const bytes = (p: string) => (existsSync(p) ? [...readFileSync(p)] : null);

  /** Start a render run of `shots` at 80 x 64, and register the doors as main.ts does. */
  function start(shots: string[]): void {
    writeFileSync(join(dir!, "m.h5"), "");
    writeFileSync(join(dir!, "spec.json"), JSON.stringify({ spec: "apegmsh-view/1", files: { model: "m.h5" }, size: [80, 64], shots: shots.map((name) => ({ name })) }));
    answer["startup"] = render.agentStartup(study).refused;
    mkdirSync(join(out!, ".chromium"), { recursive: true });
    register();
  }
  function register(): void {
    render.registerRender({
      rowSet: never("rowSet"),
      closeCompare: never("closeCompare"),
      headlessEnd: never("headlessEnd"),
      errText: (e) => (e instanceof Error ? e.message : String(e)),
      shown: (x) => String(x),
      resultsHost: { close: () => void closes++ } as never,
      isEnding: () => ending,
      markEnding: () => void (ending = true),
    });
  }
  const settled: Frame[] = [{ bitmap: 1, width: 80, height: 64 }];

  if (which === "capture") {
    start(["a", "b", "c", "d", "e"]);
    frames = [...settled];
    answer["notString"] = await call("render:capture", 42);
    answer["stranger"] = await call("render:capture", "zz");
    window = null;
    answer["noWindow"] = await call("render:capture", "a");
    window = { webContents: { capturePage } };
    // The page changes once (bitmap 7, then 8), then holds: the frame written is the held one.
    frames = [{ bitmap: 7, width: 80, height: 64 }, { bitmap: 8, width: 80, height: 64 }, { bitmap: 8, width: 80, height: 64 }];
    captures = 0;
    answer["a"] = await call("render:capture", "a");
    answer["aCaptures"] = captures;
    answer["aBytes"] = bytes(join(out!, "a.png"));
    frames = [...settled];
    answer["again"] = await call("render:capture", "a");
    frames = [{ bitmap: 2, width: 81, height: 64 }];
    answer["wide"] = await call("render:capture", "b");
    frames = [{ bitmap: 9, width: 80, height: 65 }];
    answer["tall"] = await call("render:capture", "e");
    frames = [{ bitmap: 3, width: 0, height: 0, empty: true }];
    answer["empty"] = await call("render:capture", "c");
    frames = [{ bitmap: 4, width: 80, height: 64 }, { bitmap: 5, width: 80, height: 64 }, { bitmap: 6, width: 80, height: 64 }];
    answer["unsettled"] = await call("render:capture", "d");
    answer["listing"] = listing(out!);
  } else if (which === "done-render" || which === "done-ok") {
    start(["a", "b"]);
    frames = [...settled];
    answer["a"] = await call("render:capture", "a");
    answer["none"] = await call("render:done", null);
    answer["noManifest"] = await call("render:done", { describe: {} });
    answer["exitsBefore"] = [...exits];
    const shots = which === "done-ok" ? [{ name: "a", status: "ok" }] : [{ name: "a", status: "ok" }, { name: "b", status: "refused" }];
    answer["done"] = await call("render:done", { manifest: { shots, timing: { started_at: "T0" } } });
    answer["ending"] = ending;
    answer["manifest"] = existsSync(join(out!, "manifest.json")) ? JSON.parse(readFileSync(join(out!, "manifest.json"), "utf8")) : null;
    answer["late"] = await call("render:capture", "b");
    answer["listing"] = listing(out!);
  } else if (which === "done-describe") {
    writeFileSync(join(dir, "m.h5"), "");
    answer["startup"] = render.agentStartup(study).refused;
    mkdirSync(out!, { recursive: true });
    register();
    answer["capture"] = await call("render:capture", "a");
    answer["noDescription"] = await call("render:done", { manifest: { shots: [], timing: {} } });
    answer["exitsBefore"] = [...exits];
    answer["done"] = await call("render:done", { describe: { model: "m.h5" } });
    answer["describe"] = existsSync(join(out!, "describe.json")) ? JSON.parse(readFileSync(join(out!, "describe.json"), "utf8")) : null;
    answer["listing"] = listing(out!);
  } else if (which === "hang") {
    start(["a"]);
    // First capture returns, second hangs in Chromium's compositor (the Linux Wayland hidden-window stall).
    frames = [{ bitmap: 1, width: 80, height: 64 }, { bitmap: 0, width: 0, height: 0, hang: true }];
    answer["hung"] = await call("render:capture", "a");
    answer["listing"] = listing(out!);
  } else if (which === "done-capture") {
    register();
    answer["done"] = await call("render:done", { manifest: { shots: [], timing: {} } });
  } else {
    throw new Error(`unknown case ${which}`);
  }
  print(`${TAG}${JSON.stringify({ stdout, stderr, exits, closes, ...answer })}\n`);
  process.exit(0);
}

// ---------------------------------------------------------------------------------------------
// The test.
// ---------------------------------------------------------------------------------------------

async function tests(): Promise<void> {
  const { after, test } = await import("node:test");

  interface Ran {
    dir: string;
    out: string;
    stdout: string[];
    stderr: string[];
    exits: number[];
    closes: number;
    [key: string]: unknown;
  }

  const runs = new Map<string, Ran>();
  /** One child process per case, run once and shared by the tests that read it. */
  function run(name: string, mode: string, extra: (dir: string) => string[] = () => []): Ran {
    const known = runs.get(name);
    if (known) return known;
    const dir = mkdtempSync(join(tmpdir(), "vr5t3-capture-"));
    after(() => rmSync(dir, { recursive: true, force: true }));
    const out = join(dir, "out");
    const args = [SELF, FLAG, `--dir=${dir}`, `--case=${name}`, `--mode=${mode}`, "--capture-tries=3", ...extra(dir)];
    // No NODE_TEST_CONTEXT: the child is a plain script, never a test runner's child.
    const env = { ...process.env };
    delete env["NODE_TEST_CONTEXT"];
    const stdout = execFileSync(process.execPath, args, { encoding: "utf8", stdio: ["ignore", "pipe", "pipe"], timeout: 60_000, env });
    const line = stdout.split(/\r?\n/).find((l) => l.startsWith(TAG));
    assert.ok(line, `the driver printed no answer:\n${stdout}`);
    const ran = { ...(JSON.parse(line.slice(TAG.length)) as Ran), dir, out };
    runs.set(name, ran);
    return ran;
  }
  const renderRun = (name: string) => run(name, "render", (d) => [`--spec=${join(d, "spec.json")}`, `--out=${join(d, "out")}`]);
  const capture = () => renderRun("capture");
  const notAShot = (name: string) => ({ threw: `render: ${name} is not a shot of the spec still to be written` });

  test("render:capture refuses a name that is not a string or not a shot of the spec, and writes nothing for it", () => {
    const r = capture();
    assert.equal(r["startup"], false, "the spec was accepted");
    assert.deepEqual(r["notString"], notAShot("42"));
    assert.deepEqual(r["stranger"], notAShot("zz"));
    assert.equal((r["listing"] as string[]).includes("zz.png"), false);
  });

  test("render:capture with no render window refuses before it takes the shot: the shot stays writable", () => {
    const r = capture();
    assert.deepEqual(r["noWindow"], { threw: "render:capture: no render window" });
    assert.ok("ok" in (r["a"] as object), "a was written after the refusal");
  });

  test("render:capture writes the settled frame to the file it reports, at the spec's width and height", () => {
    const r = capture();
    const a = join(r.out, "a.png");
    assert.deepEqual(r["a"], { ok: { path: a, width: 80, height: 64 } });
    assert.equal(r["aCaptures"], 3, "7, then 8, then 8 again: two consecutive captures matched on the third");
    assert.deepEqual(r["aBytes"], [...pngOf({ bitmap: 8, width: 80, height: 64 })], "the file holds the held frame's PNG, not the first capture's");
  });

  test("render:capture writes a shot once: a second capture of it is refused", () => {
    assert.deepEqual(capture()["again"], notAShot("a"));
  });

  test("render:capture refuses a page that captured one pixel wider, or one pixel taller, than the spec, and writes no PNG", () => {
    const r = capture();
    assert.deepEqual(r["wide"], { threw: "render:capture b: the page captured as 81 x 64, not the spec's 80 x 64" });
    assert.deepEqual(r["tall"], { threw: "render:capture e: the page captured as 80 x 65, not the spec's 80 x 64" });
    assert.equal((r["listing"] as string[]).includes("b.png"), false);
    assert.equal((r["listing"] as string[]).includes("e.png"), false);
  });

  test("render:capture refuses an empty capture (0 x 0, as Electron reports one), and writes no PNG", () => {
    const r = capture();
    assert.deepEqual(r["empty"], { threw: "render:capture c: the page captured as 0 x 0, not the spec's 80 x 64" });
    assert.equal((r["listing"] as string[]).includes("c.png"), false);
  });

  test("render:capture refuses a page that never settles within --capture-tries, and writes no PNG", () => {
    const r = capture();
    assert.deepEqual(r["unsettled"], { threw: "render:capture d: the page did not settle: no two consecutive of 3 captures were pixel-identical (--capture-tries)" });
    assert.deepEqual(r["listing"], [".chromium", "a.png"], "only the one capture that settled at the spec's size is on disk");
  });

  test("render:done refuses a render result with no manifest, and the run goes on", () => {
    const r = renderRun("done-render");
    assert.equal(r["startup"], false, "the spec was accepted");
    assert.deepEqual(r["a"], { ok: { path: join(r.out, "a.png"), width: 80, height: 64 } });
    assert.deepEqual(r["none"], { threw: "render:done: no manifest" });
    assert.deepEqual(r["noManifest"], { threw: "render:done: no manifest" });
    assert.deepEqual(r["exitsBefore"], []);
  });

  test("render:done settles a render run: the stamped manifest, a summary on stdout, exit 1 for a refused shot, the results host closed", () => {
    const r = renderRun("done-render");
    assert.deepEqual(r["done"], { ok: null });
    const m = r["manifest"] as { shots: unknown[]; app: { version: string }; timing: { started_at: string; written_at: string } };
    assert.deepEqual(m.shots, [{ name: "a", status: "ok" }, { name: "b", status: "refused" }]);
    assert.equal(m.app.version, "0.0.0-stub", "main stamps the app's version");
    assert.equal(m.timing.started_at, "T0");
    assert.ok(!Number.isNaN(Date.parse(m.timing.written_at)), "main stamps when it wrote the manifest");
    assert.deepEqual(r.stdout, [`apeGmshViewer: render: 1 stills, 1 refused; ${join(r.out, "manifest.json")}\n`]);
    assert.deepEqual(r.exits, [1]);
    assert.equal(r.closes, 1);
    assert.equal(r["ending"], true);
  });

  test("render:done with every shot ok exits 0", () => {
    const r = renderRun("done-ok");
    assert.equal(r["startup"], false, "the spec was accepted");
    assert.deepEqual(r.exits, [0]);
    assert.deepEqual(r.stdout, [`apeGmshViewer: render: 1 stills, 0 refused; ${join(r.out, "manifest.json")}\n`]);
  });

  test("after render:done no still is written: a capture of a shot still owed is refused", () => {
    const r = renderRun("done-render");
    assert.deepEqual(r["late"], { threw: `render: the run is ending; ${join(r.out, "b.png")} is not written` });
    assert.deepEqual(r["listing"], [".chromium", "a.png", "manifest.json"]);
  });

  test("render:done in describe mode needs the description, then writes describe.json and exits 0; render:capture is refused there, having no render job", () => {
    // The window exists in describe mode; the door refuses because no render job was accepted. Its message names the window
    // ("no render window") because one check covers both (src/main/modes/render.ts `if (!w || !renderJob)`).
    const r = run("done-describe", "describe", (d) => [`--file=${join(d, "m.h5")}`, `--out=${join(d, "out")}`]);
    assert.equal(r["startup"], false);
    assert.deepEqual(r["capture"], { threw: "render:capture: no render window" });
    assert.deepEqual(r["noDescription"], { threw: "render:done: no description" });
    assert.deepEqual(r["exitsBefore"], []);
    assert.deepEqual(r["done"], { ok: null });
    assert.deepEqual(r["describe"], { describe: { model: "m.h5" } });
    assert.deepEqual(r.stdout, [`apeGmshViewer: describe: ${join(r.out, "describe.json")}\n`]);
    assert.deepEqual(r.exits, [0]);
    assert.deepEqual(r["listing"], ["describe.json"]);
  });

  test("render:capture refuses when capturePage stalls past --hang-ms, and writes no PNG", () => {
    const r = run("hang", "render", (d) => [`--spec=${join(d, "spec.json")}`, `--out=${join(d, "out")}`, "--hang-ms=50"]);
    assert.equal(r["startup"], false, "the spec was accepted");
    assert.deepEqual(r["hung"], { threw: "capturePage timed out after 50 ms (--hang-ms)" });
    assert.deepEqual(r["listing"], [".chromium"]);
  });

  test("render:done outside an agent mode is refused and ends nothing", () => {
    const r = run("done-capture", "capture", (d) => [`--out=${join(d, "s.png")}`]);
    assert.deepEqual(r["done"], { threw: "render:done: not an agent mode" });
    assert.deepEqual(r.exits, []);
    assert.equal(r.closes, 0);
  });
}

if (process.argv.includes(FLAG)) await drive();
else await tests();
