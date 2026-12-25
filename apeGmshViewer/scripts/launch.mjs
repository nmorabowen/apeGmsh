// Start the Electron app in one of its modes.
//
//   node scripts/launch.mjs view     [model.h5]
//   node scripts/launch.mjs measure  <model.h5>          prints one MEASUREMENTS row
//   node scripts/launch.mjs capture  <model.h5> <out.png>
//   node scripts/launch.mjs measure  <x.ladruno | x.particles.h5> [--scrub-ms=N]     ADR 0134 D5: the particle row
//   node scripts/launch.mjs capture  <x.ladruno | x.particles.h5> <out.png> [--colour=FIELD/COMPONENT] [--output=K] [--grid=1] [--particles=ID,ID] [--history=FIELD/COMPONENT] [--hide=BODY,BODY] [--relative=1]
//   node scripts/launch.mjs render   <spec.json> <outdir>  ADR 0128 D3, D4: one PNG per shot + manifest.json
//   node scripts/launch.mjs describe <file.h5> <outdir>    ADR 0128 D4: describe.json
//   node scripts/launch.mjs present  <spec.json>           ADR 0128 D5: offer the spec to the running window
//   node scripts/launch.mjs snapshot <outdir>              ADR 0128 D6: the running window's view as a spec
//
// render exits with the app's code: 0 every shot drawn, 1 a shot refused (or
// the run failed), 2 the spec refused (no PNG). present and snapshot too: 0
// done, 1 no window is running (nothing opens), 2 the spec or `<outdir>`
// refused. The only process started is the Electron binary from node_modules.

import electronBinary from "electron";
import { spawn } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
// `--uncapped` (measure only) lifts the vsync / frame-rate cap so the orbit
// fps shows GPU throughput instead of the display refresh.
// `--pick=<OpenSees type>` (capture only) selects an element of that type
// instead of the default target (a beam-column if any).
const flags = process.argv.slice(2).filter((a) => a.startsWith("--"));
const [mode, file, outArg] = process.argv.slice(2).filter((a) => !a.startsWith("--"));
const uncapped = flags.includes("--uncapped");
const planesSweep = flags.includes("--planes-sweep");
const pick = flags.find((f) => f.startsWith("--pick="))?.slice("--pick=".length);
// ADR 0134 D5 (M2-S4 #2983): measure or capture on a `.ladruno` or a `<stem>.particles.h5` runs the particle layer
// (src/main/modes/measure.ts `particleRun`). Capture takes `--colour=FIELD/COMPONENT` (POSITION/1) and `--output=K`;
// measure takes `--scrub-ms=N` (the scrub of outputs, 6000 by default). Amendment 5: capture also takes
// `--colour=body`, `--particles=ID,ID` (the particles picked), `--history=FIELD/COMPONENT` (what their history
// plots) and `--hide=BODY,BODY` (the bodies not drawn).
const particleFile = /\.(ladruno|particles\.h5)$/i.test(file ?? "");
const passed = (name) => flags.find((f) => f.startsWith(`--${name}=`) && f.length > name.length + 3);
const badFlag = flags.find(
  (f) =>
    !(f === "--uncapped" && mode === "measure") &&
    !(f === "--planes-sweep" && mode === "measure") &&
    !(f.startsWith("--pick=") && f.length > "--pick=".length && mode === "capture") &&
    !(particleFile && mode === "capture" && (f === passed("colour") || f === passed("output") || f === "--grid=1" || f === passed("particles") || f === passed("history") || f === passed("hide") || f === "--relative=1")) &&
    !(particleFile && mode === "measure" && f === passed("scrub-ms")),
);
if (badFlag) {
  console.error(
    `unknown flag ${badFlag}; only "measure ... --uncapped", "measure ... --planes-sweep", "capture ... --pick=<type>", and on a particle file "capture ... --colour=FIELD/COMPONENT|body --output=K --grid=1 --particles=ID,ID --history=FIELD/COMPONENT --hide=BODY,BODY --relative=1" or "measure ... --scrub-ms=N" take one`,
  );
  process.exit(2);
}

if (!["view", "measure", "capture", "render", "describe", "present", "snapshot"].includes(mode ?? "")) {
  console.error("usage: launch.mjs view|measure|capture [model.h5] [out.png], or render <spec.json> <outdir>, or describe <file.h5> <outdir>, or present <spec.json>, or snapshot <outdir>");
  process.exit(2);
}
/**
 * Start the Electron binary and forward POSIX termination signals to its main
 * browser PID alone. Putting Electron in its own process group on POSIX keeps
 * process-group signals (such as `timeout`) from killing its zygote and GPU
 * children before the browser process can exit, which otherwise triggers a
 * Chromium `SIGTRAP` core dump (`GPU process isn't usable. Goodbye.`).
 */
function spawnElectron(args) {
  const posix = process.platform !== "win32";
  const child = spawn(electronBinary, args, { stdio: "inherit", detached: posix });
  if (posix) {
    const forward = (sig) => {
      if (child.pid !== undefined && child.exitCode === null && child.signalCode === null) {
        try {
          process.kill(child.pid, sig);
        } catch {
          // Electron already exited.
        }
      }
    };
    const onTerm = () => forward("SIGTERM");
    const onInt = () => forward("SIGINT");
    const onHup = () => forward("SIGHUP");
    process.on("SIGTERM", onTerm);
    process.on("SIGINT", onInt);
    process.on("SIGHUP", onHup);
    child.once("exit", () => {
      process.off("SIGTERM", onTerm);
      process.off("SIGINT", onInt);
      process.off("SIGHUP", onHup);
    });
  }
  return child;
}

if (mode === "present" || mode === "snapshot") {
  // ADR 0128 D5, D6: these reach the running window, and never open one.
  if (!file) {
    console.error(mode === "present" ? "launch.mjs present <spec.json>" : "launch.mjs snapshot <outdir>");
    process.exit(2);
  }
  if (mode === "present" && !existsSync(file)) {
    console.error(`no such file: ${file}`);
    process.exit(2);
  }
  const target = mode === "present" ? `--spec=${resolve(file)}` : `--out=${resolve(file)}`;
  const child = spawnElectron([root, `--mode=${mode}`, target]);
  child.on("exit", (code) => process.exit(code ?? 1));
} else if (mode === "render" || mode === "describe") {
  // ADR 0128 D4: an agent mode writes into its folder only; the app writes and exits with the code.
  const what = mode === "render" ? "<spec.json>" : "<file.h5>";
  if (!file || !outArg) {
    console.error(`launch.mjs ${mode} ${what} <outdir>`);
    process.exit(2);
  }
  if (!existsSync(file)) {
    console.error(`no such file: ${file}`);
    process.exit(2);
  }
  const args = [root, `--mode=${mode}`, `--t0=${Date.now()}`, mode === "render" ? `--spec=${resolve(file)}` : `--file=${resolve(file)}`, `--out=${resolve(outArg)}`];
  const child = spawnElectron(args);
  child.on("exit", (code) => process.exit(code ?? 1));
} else {
  runViewMeasureCapture();
}

function runViewMeasureCapture() {
  if (mode !== "view" && !file) {
    console.error(`npm run ${mode} -- <model.h5>${mode === "capture" ? " <out.png>" : ""}`);
    process.exit(2);
  }
  if (file && !existsSync(file)) {
    console.error(`no such file: ${file}`);
    process.exit(2);
  }
  if (mode === "capture" && !outArg) {
    console.error("npm run capture -- <model.h5> <out.png>");
    process.exit(2);
  }

  const out =
    mode === "measure"
      ? join(mkdtempSync(join(tmpdir(), "agv-measure-")), "result.json")
      : mode === "capture"
        ? resolve(outArg)
        : undefined;
  if (mode === "capture") mkdirSync(dirname(out), { recursive: true });

  const args = [root, `--mode=${mode}`, `--t0=${Date.now()}`];
  if (file) args.push(`--file=${resolve(file)}`);
  if (uncapped) args.push("--uncapped=1");
  if (planesSweep) args.push("--planes-sweep=1");
  if (pick) args.push(`--pick=${pick}`);
  for (const name of ["colour", "output", "scrub-ms", "grid", "particles", "history", "hide", "relative"]) if (passed(name)) args.push(passed(name));
  if (out) args.push(`--out=${out}`);

  const child = spawnElectron(args);
  child.on("exit", (code) => {
    if (mode === "view") process.exit(code ?? 0);
    if (mode === "capture") {
      if (existsSync(out)) {
        console.log(`capture: wrote ${out} (${statSync(out).size} bytes)`);
        const end = out.replace(/\.png$/i, "") + ".chain-end.png";
        if (existsSync(end)) console.log(`capture: wrote ${end} (${statSync(end).size} bytes)`);
        process.exit(0);
      }
      const why = existsSync(`${out}.error.txt`) ? readFileSync(`${out}.error.txt`, "utf8") : `electron exited ${code}`;
      console.error(`capture failed: ${why}`);
      process.exit(1);
    }
    if (!existsSync(out)) {
      console.error(`measure failed: electron exited ${code} without a result`);
      process.exit(1);
    }
    // A particle run prints its own MEASUREMENTS row from main (src/main/modes/measure.ts `printParticleRow`).
    if (particleFile) {
      console.log(`measure: wrote ${out}`);
      process.exit(code ?? 0);
    }
    const result = JSON.parse(readFileSync(out, "utf8"));
    printRow(result);
    if (result.planesSweep) printPlanesSweep(result.planesSweep);
  });
}

function headCommit() {
  // Read HEAD from the repository files (no git process).
  let dir = root;
  for (;;) {
    const dotgit = join(dir, ".git");
    if (existsSync(dotgit)) {
      let gitdir = dotgit;
      if (statSync(dotgit).isFile()) gitdir = resolve(dir, readFileSync(dotgit, "utf8").replace(/^gitdir:\s*/, "").trim());
      const head = readFileSync(join(gitdir, "HEAD"), "utf8").trim();
      if (!head.startsWith("ref:")) return head.slice(0, 8);
      const ref = head.slice(4).trim();
      const common = existsSync(join(gitdir, "commondir"))
        ? resolve(gitdir, readFileSync(join(gitdir, "commondir"), "utf8").trim())
        : gitdir;
      for (const base of [gitdir, common]) {
        if (existsSync(join(base, ref))) return readFileSync(join(base, ref), "utf8").trim().slice(0, 8);
      }
      const packed = join(common, "packed-refs");
      if (existsSync(packed)) {
        const line = readFileSync(packed, "utf8").split("\n").find((l) => l.endsWith(` ${ref}`));
        if (line) return line.slice(0, 8);
      }
      return "unknown";
    }
    const up = dirname(dir);
    if (up === dir) return "unknown";
    dir = up;
  }
}

function printPlanesSweep(s) {
  console.log("");
  console.log("Plane-count sweep (ADR 0143 S0): keep-all planes, 1-pixel readPixels sync per frame");
  console.log(`GPU "${s.gpu}"; MAX_FRAGMENT_UNIFORM_VECTORS=${s.maxFragmentUniformVectors}; canvas ${s.canvas.join("x")}; ${s.frames} frames per count`);
  console.log("| planes | first frame (ms) | median frame (ms) | p90 frame (ms) | shader |");
  console.log("|---|---|---|---|---|");
  for (const row of s.rows) {
    console.log(`| ${row.planes} | ${row.firstFrameMs.toFixed(1)} | ${row.medianMs.toFixed(2)} | ${row.p90Ms.toFixed(2)} | ${row.shaderError ?? "ok"} |`);
  }
}

function printRow(r) {
  const f1 = (x) => (Number.isFinite(x) ? x.toFixed(1) : "n/a");
  const f0 = (x) => (Number.isFinite(x) ? x.toFixed(0) : "n/a");
  const name = r.file.split(/[\\/]/).pop();
  const elements = r.opsOnlyElements ? `${r.cells} (+${r.opsOnlyElements} OpenSees-only)` : `${r.cells}`;
  const mem = `${f0(r.memory.mainMB + r.memory.rendererMB)} (${f0(r.memory.mainMB)} + ${f0(r.memory.rendererMB)})`;
  const insp = r.inspector ? `${f1(r.inspector.fillMs)}${r.inspector.pickedTarget ? "" : " (picked a neighbour)"}` : "n/a";
  const day = new Date().toISOString().slice(0, 10);
  if (uncapped) {
    // Uncapped frames are shorter than the timer resolution, so the median
    // interval is quantised: report the mean over the whole orbit instead.
    // The other columns are not comparable here (the loop saturates the
    // renderer), so this mode prints its own row.
    console.log("| date | commit | model | size (MB) | elements | orbit frames | orbit ms | mean fps (uncapped) |");
    console.log("|---|---|---|---|---|---|---|---|");
    console.log(
      `| ${day} | ${headCommit()} | ${name} | ${(r.sizeBytes / 1048576).toFixed(2)} | ${elements} | ` +
        `${r.orbit.frames} | ${f0(r.orbit.durationMs)} | ${f0((1000 * r.orbit.frames) / r.orbit.durationMs)} |`,
    );
    console.log(`GPU "${r.gpu}"; canvas ${r.viewport.join("x")} @ ${r.pixelRatio}x`);
    return;
  }
  console.log(
    "| date | commit | model | size (MB) | nodes | elements | first frame (ms) | median fps (orbit) | render CPU (ms) | memory MB main+renderer | inspector fill (ms) |",
  );
  console.log("|---|---|---|---|---|---|---|---|---|---|---|");
  console.log(
    `| ${day} | ${headCommit()} | ${name} | ${(r.sizeBytes / 1048576).toFixed(2)} | ${r.nodes} | ${elements} | ` +
      `${f0(r.firstFrameMs)} | ${f1(r.orbit.medianFps)} | ${r.orbit.medianRenderCpuMs.toFixed(2)} | ${mem} | ${insp} |`,
  );
  console.log("");
  console.log(
    `detail: Electron ready at ${f0(r.startup.electronReadyMs)} ms, renderer up at ${f0(r.startup.rendererUpMs)} ms; ` +
      `read ${f0(r.readMs)} ms; orbit ${r.orbit.frames} frames over ${f0(r.orbit.durationMs)} ms; ` +
      `drawn ${r.drawn.segments} segments + ${r.drawn.triangles} triangles; GPU process ${f0(r.memory.gpuProcessMB)} MB; ` +
      `GPU "${r.gpu}"; canvas ${r.viewport.join("x")} @ ${r.pixelRatio}x; three r${r.three}`,
  );
  if (r.inspector) {
    console.log(
      `inspector: ${r.inspector.root} (${r.inspector.type}), ${r.inspector.links} linked objects; ` +
        `fill = pick ${f1(r.inspector.split.pickMs)} + state/DOM ${f1(r.inspector.split.stateAndDomMs)} + paint ${f1(r.inspector.split.paintMs)} ms` +
        (r.inspector.problems.length ? `; problems: ${r.inspector.problems.join(" | ")}` : "; no unresolved links"),
    );
  }
  for (const w of r.warnings) console.log(`warning: ${w}`);
}
