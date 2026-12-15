// Reproducible ADR 0142 Slice 3 visual-still capture and 1k/10k benchmark runner.
// Drives the built apeGmshViewer Electron app via CDP and stops every spawned
// Electron process tree cleanly by PID on exit.
//
//   node scripts/aemCapture.mjs stills   -> writes 6 stills to screenshots/aem/ (dark, plain_cracks, light_ghost)
//   node scripts/aemCapture.mjs bench    -> generates 1k/10k 2D & 3D files via scripts/aemScale.ts,
//                                           measures first-frame, scrub FPS, and memory, prints MEASUREMENTS rows
//   node scripts/aemCapture.mjs all      -> runs both

import { execFileSync, spawn } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import electronBinary from "electron";

const VIEWER_DIR = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const FORK_DIR = resolve(VIEWER_DIR, "..", "tests", "fixtures", "aem", "fork_906e74fd7");
const FORK_V4_DIR = resolve(VIEWER_DIR, "..", "tests", "fixtures", "aem", "fork_9b0265edc_v1m4");
const STILL_DIR = join(VIEWER_DIR, "screenshots", "aem");

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function killTree(pid) {
  if (!pid) return;
  try {
    if (process.platform === "win32") execFileSync("taskkill", ["/PID", String(pid), "/T", "/F"], { stdio: "ignore" });
    else process.kill(-pid, "SIGKILL");
  } catch {
    // already exited
  }
}

function treeMemoryMb(rootPid) {
  if (process.platform !== "win32") return { nonGpu: NaN, gpu: NaN };
  try {
    const ps = `
      $all = Get-CimInstance Win32_Process | Select-Object ProcessId, ParentProcessId, WorkingSetSize, CommandLine;
      $set = New-Object System.Collections.Generic.HashSet[int];
      [void]$set.Add(${rootPid});
      $changed = $true;
      while ($changed) {
        $changed = $false;
        foreach ($p in $all) {
          if ($set.Contains([int]$p.ParentProcessId) -and -not $set.Contains([int]$p.ProcessId)) {
            [void]$set.Add([int]$p.ProcessId);
            $changed = $true;
          }
        }
      }
      $procs = $all | Where-Object { $set.Contains([int]$_.ProcessId) };
      $nonGpu = ($procs | Where-Object { $_.CommandLine -notmatch '--type=gpu-process' } | Measure-Object -Property WorkingSetSize -Sum).Sum / 1MB;
      $gpu = ($procs | Where-Object { $_.CommandLine -match '--type=gpu-process' } | Measure-Object -Property WorkingSetSize -Sum).Sum / 1MB;
      Write-Output ("{0:N1}|{1:N1}" -f $nonGpu, $gpu);
    `;
    const out = execFileSync("powershell", ["-NoProfile", "-Command", ps], { encoding: "utf8" }).trim();
    const [nonGpu, gpu] = out.split("|").map(Number);
    return { nonGpu, gpu };
  } catch {
    return { nonGpu: NaN, gpu: NaN };
  }
}

class CdpClient {
  constructor(ws) {
    this.ws = ws;
    this.id = 1;
    this.pending = new Map();
    ws.addEventListener("message", (ev) => {
      const msg = JSON.parse(String(ev.data));
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve, reject } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) reject(new Error(msg.error.message));
        else resolve(msg.result);
      }
    });
  }
  send(method, params = {}) {
    const id = this.id++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }
  async eval(expression) {
    const r = await this.send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
    if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text);
    return r.result?.value;
  }
  close() {
    try {
      this.ws.close();
    } catch {
      // ignore
    }
  }
}

async function connectCdp(port, timeoutMs = 25000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const res = await fetch(`http://127.0.0.1:${port}/json`);
      const targets = await res.json();
      const page = targets.find((t) => t.type === "page" && t.webSocketDebuggerUrl);
      if (page) {
        const ws = new WebSocket(page.webSocketDebuggerUrl);
        await new Promise((resolve, reject) => {
          ws.addEventListener("open", resolve, { once: true });
          ws.addEventListener("error", reject, { once: true });
        });
        return new CdpClient(ws);
      }
    } catch {
      // retry
    }
    await sleep(100);
  }
  throw new Error(`CDP timeout on port ${port}`);
}

async function launchViewer(file, port, profileRoot, extraArgs = []) {
  const userData = join(profileRoot, `prof_${port}_${Date.now()}`);
  mkdirSync(userData, { recursive: true });
  const t0 = performance.now();
  const child = spawn(
    String(electronBinary),
    [VIEWER_DIR, "--mode=view", `--file=${file}`, `--remote-debugging-port=${port}`, `--user-data-dir=${userData}`, ...extraArgs],
    { stdio: ["ignore", "pipe", "pipe"] },
  );
  let stderr = "";
  child.stderr.on("data", (d) => (stderr += String(d)));
  try {
    const cdp = await connectCdp(port, 25000);
    await cdp.send("Page.enable");
    await cdp.send("Runtime.enable");
    await cdp.eval(`new Promise((resolve, reject) => {
      const t0 = performance.now();
      const poll = () => {
        const sc = document.getElementById("aem-scale");
        const ph = document.getElementById("phase");
        const err = document.querySelector(".empty-error");
        if (err && err.textContent) return reject(new Error("Viewer error: " + err.textContent));
        if (sc && !sc.hidden && sc.textContent.trim().length > 0 && ph && !ph.hidden) {
          requestAnimationFrame(() => requestAnimationFrame(() => resolve(true)));
          return;
        }
        if (performance.now() - t0 > 30000) return reject(new Error("Timed out waiting for AEM first frame"));
        setTimeout(poll, 25);
      };
      poll();
    })`);
    const firstFrameMs = performance.now() - t0;
    return { child, cdp, firstFrameMs };
  } catch (err) {
    killTree(child.pid);
    throw new Error(`${err.message}\nstderr: ${stderr}`);
  }
}

async function capturePng(cdp, outPath) {
  await cdp.eval(`new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))`);
  const { data } = await cdp.send("Page.captureScreenshot", { format: "png" });
  writeFileSync(outPath, Buffer.from(data, "base64"));
}

async function captureStills(tmpRoot) {
  mkdirSync(STILL_DIR, { recursive: true });
  for (const [tag, file, port] of [
    ["aem_2d_v1m3", join(FORK_DIR, "aem_2d_v1m3.ladruno"), 9351],
    ["aem_3d_v1m3", join(FORK_DIR, "aem_3d_v1m3.ladruno"), 9352],
  ]) {
    const { child, cdp, firstFrameMs } = await launchViewer(file, port, tmpRoot);
    try {
      await cdp.eval(`(() => {
        for (const id of ["contour", "cracks"]) {
          const el = document.getElementById(id);
          if (el) el.dataset.collapsed = "false";
        }
      })()`);
      await sleep(150);
      const darkPath = join(STILL_DIR, `${tag}.dark.png`);
      await capturePng(cdp, darkPath);
      console.log(`captured ${darkPath} (${firstFrameMs.toFixed(0)} ms)`);

      await cdp.eval(`(() => {
        const btn = document.querySelector("#contour button.contour-toggle");
        if (btn && btn.classList.contains("on")) btn.click();
      })()`);
      await sleep(200);
      const plainPath = join(STILL_DIR, `${tag}.plain_cracks.png`);
      await capturePng(cdp, plainPath);
      console.log(`captured ${plainPath}`);

      await cdp.eval(`(() => {
        const btn = document.querySelector("#contour button.contour-toggle");
        if (btn && !btn.classList.contains("on")) btn.click();
      })()`);
      await sleep(150);

      await cdp.eval(`(() => {
        for (const sel of document.querySelectorAll("#viewcube select")) {
          if ([...sel.options].some((o) => o.value === "light")) {
            sel.value = "light";
            sel.dispatchEvent(new Event("change", { bubbles: true }));
          }
        }
        for (const id of ["deform", "contour", "cracks"]) {
          const el = document.getElementById(id);
          if (el) el.dataset.collapsed = "false";
        }
        const fieldSel = document.querySelector("#contour select.aem-contour-field");
        if (fieldSel) { fieldSel.value = "KE"; fieldSel.dispatchEvent(new Event("change", { bubbles: true })); }
        const ghostBtn = document.querySelector("#deform button.deform-ghost");
        if (ghostBtn && !ghostBtn.classList.contains("on")) ghostBtn.click();
        const scaleIn = document.querySelector("#deform input.deform-scale");
        if (scaleIn) { scaleIn.value = "3"; scaleIn.dispatchEvent(new Event("change", { bubbles: true })); }
      })()`);
      await sleep(250);
      const lightPath = join(STILL_DIR, `${tag}.light_ghost.png`);
      await capturePng(cdp, lightPath);
      console.log(`captured ${lightPath}`);
    } finally {
      cdp.close();
      killTree(child.pid);
    }
  }
}

async function runBench(tmpRoot) {
  const specs = [
    { dim: "2d", blocks: 1000, file: join(tmpRoot, "aem_2d_1k.ladruno"), port: 9361 },
    { dim: "2d", blocks: 10000, file: join(tmpRoot, "aem_2d_10k.ladruno"), port: 9362 },
    { dim: "3d", blocks: 1000, file: join(tmpRoot, "aem_3d_1k.ladruno"), port: 9363 },
    { dim: "3d", blocks: 10000, file: join(tmpRoot, "aem_3d_10k.ladruno"), port: 9364 },
  ];
  const date = new Date().toISOString().slice(0, 10);
  console.log("| date | model | size (MB) | blocks | interfaces | first frame (ms) | scrub (steps/s) | scrub (ms/step) | memory MB (main+loader+renderer / GPU) |");
  console.log("|---|---|---|---|---|---|---|---|---|");
  for (const sp of specs) {
    const genOut = execFileSync(process.execPath, [join(VIEWER_DIR, "scripts", "aemScale.ts"), sp.dim, String(sp.blocks), "30", sp.file], { encoding: "utf8" }).trim();
    const ifcMatch = /(\d+) interfaces/.exec(genOut);
    const ifcs = ifcMatch ? Number(ifcMatch[1]) : 0;
    const sizeMb = (statSync(sp.file).size / 1048576).toFixed(2);
    const { child, cdp, firstFrameMs } = await launchViewer(sp.file, sp.port, tmpRoot, ["--disable-frame-rate-limit", "--disable-gpu-vsync"]);
    try {
      const scrub = await cdp.eval(`(async () => {
        const slider = document.querySelector("#phase input.results-step");
        const readout = document.querySelector("#phase .results-readout");
        const maxStep = Number(slider.max);
        const go = (k) => new Promise((resolve) => {
          slider.value = String(k);
          slider.dispatchEvent(new Event("input", { bubbles: true }));
          slider.dispatchEvent(new Event("change", { bubbles: true }));
          const expect = "step " + (k + 1) + "/";
          const check = () => {
            const dot = document.querySelector("#phase .step-pending-dot");
            if (readout.textContent.includes(expect) && (!dot || !dot.classList.contains("on"))) {
              requestAnimationFrame(() => requestAnimationFrame(resolve));
              return;
            }
            requestAnimationFrame(check);
          };
          requestAnimationFrame(check);
        });
        await go(0);
        await go(1);
        const t0 = performance.now();
        let steps = 0;
        let k = 2;
        while (performance.now() - t0 < 3000 || steps < 30) {
          await go(k % (maxStep + 1));
          steps++;
          k++;
        }
        const elapsedMs = performance.now() - t0;
        return { steps, fps: (steps * 1000) / elapsedMs, msPerStep: elapsedMs / steps };
      })()`);
      const mem = treeMemoryMb(child.pid);
      const name = sp.file.split(/[\\/]/).pop();
      console.log(
        `| ${date} | \`${name}\` | ${sizeMb} | ${sp.blocks.toLocaleString("en-US")} | ${ifcs.toLocaleString("en-US")} | ${Math.round(firstFrameMs)} | ${scrub.fps.toFixed(1)} | ${scrub.msPerStep.toFixed(1)} | ${mem.nonGpu} / ${mem.gpu} |`,
      );
    } finally {
      cdp.close();
      killTree(child.pid);
    }
  }
}

async function captureMinor4Stills(tmpRoot) {
  mkdirSync(STILL_DIR, { recursive: true });

  // 1. 2D RC minor-4: categorical state_code swatches in #cracks + rebar ArrowLayer glyphs in #springs
  {
    const file = join(FORK_V4_DIR, "aem_2d_v1m4.ladruno");
    const { child, cdp, firstFrameMs } = await launchViewer(file, 9353, tmpRoot);
    try {
      await cdp.eval(`(() => {
        for (const id of ["contour", "cracks", "springs"]) {
          const el = document.getElementById(id);
          if (el) el.dataset.collapsed = "false";
        }
        const fieldSel = document.querySelector("#cracks select.cracks-field");
        if (fieldSel) {
          fieldSel.value = "state_code";
          fieldSel.dispatchEvent(new Event("change", { bubbles: true }));
        }
        const spBtn = document.querySelector("#springs button.springs-toggle");
        if (spBtn && !spBtn.classList.contains("on")) spBtn.click();
        const scaleIn = document.querySelector("#deform input.deform-scale");
        if (scaleIn) { scaleIn.value = "10"; scaleIn.dispatchEvent(new Event("change", { bubbles: true })); }
      })()`);
      await sleep(250);
      const outPath = join(STILL_DIR, "aem_2d_v1m4.state_code_rebars.png");
      await capturePng(cdp, outPath);
      console.log(`captured ${outPath} (${firstFrameMs.toFixed(0)} ms)`);
    } finally {
      cdp.close();
      killTree(child.pid);
    }
  }

  // 2. 3D minor-4: live deactivation ACTIVE=[1,1,0] hides block 103 cleanly
  {
    const file = join(FORK_V4_DIR, "aem_3d_v1m4.ladruno");
    const { child, cdp, firstFrameMs } = await launchViewer(file, 9354, tmpRoot);
    try {
      await cdp.eval(`(() => {
        for (const id of ["contour", "cracks"]) {
          const el = document.getElementById(id);
          if (el) el.dataset.collapsed = "false";
        }
        const scaleIn = document.querySelector("#deform input.deform-scale");
        if (scaleIn) { scaleIn.value = "20"; scaleIn.dispatchEvent(new Event("change", { bubbles: true })); }
      })()`);
      await sleep(250);
      const outPath = join(STILL_DIR, "aem_3d_v1m4.deactivated.png");
      await capturePng(cdp, outPath);
      console.log(`captured ${outPath} (${firstFrameMs.toFixed(0)} ms)`);
    } finally {
      cdp.close();
      killTree(child.pid);
    }
  }

  // 3. 2D minor-4 synthesized geometry: Round 14 Y2 banner notice visible
  {
    const file = join(FORK_V4_DIR, "aem_2d_v1m4_synth.ladruno");
    const { child, cdp, firstFrameMs } = await launchViewer(file, 9355, tmpRoot);
    try {
      await cdp.eval(`(() => {
        const b = document.querySelector("#banner button");
        if (b) b.click();
      })()`);
      await sleep(200);
      const outPath = join(STILL_DIR, "aem_2d_v1m4_synth.notice.png");
      await capturePng(cdp, outPath);
      console.log(`captured ${outPath} (${firstFrameMs.toFixed(0)} ms)`);
    } finally {
      cdp.close();
      killTree(child.pid);
    }
  }
}

async function runMinor4Bench(tmpRoot) {
  const specs = [
    { file: join(FORK_V4_DIR, "aem_2d_v1m4.ladruno"), blocks: 4, ifcs: 3, port: 9365 },
    { file: join(FORK_V4_DIR, "aem_2d_v1m4_transient.ladruno"), blocks: 3, ifcs: 2, port: 9366 },
    { file: join(FORK_V4_DIR, "aem_3d_v1m4.ladruno"), blocks: 3, ifcs: 2, port: 9367 },
  ];
  const date = new Date().toISOString().slice(0, 10);
  console.log("| date | model | size (MB) | blocks | interfaces | first frame (ms) | scrub (steps/s) | scrub (ms/step) | memory MB (main+loader+renderer / GPU) |");
  console.log("|---|---|---|---|---|---|---|---|---|");
  for (const sp of specs) {
    const sizeMb = (statSync(sp.file).size / 1048576).toFixed(2);
    const { child, cdp, firstFrameMs } = await launchViewer(sp.file, sp.port, tmpRoot, ["--disable-frame-rate-limit", "--disable-gpu-vsync"]);
    try {
      const scrub = await cdp.eval(`(async () => {
        const slider = document.querySelector("#phase input.results-step");
        const readout = document.querySelector("#phase .results-readout");
        const maxStep = Number(slider.max);
        const go = (k) => new Promise((resolve) => {
          slider.value = String(k);
          slider.dispatchEvent(new Event("input", { bubbles: true }));
          slider.dispatchEvent(new Event("change", { bubbles: true }));
          const expect = "step " + (k + 1) + "/";
          const check = () => {
            const dot = document.querySelector("#phase .step-pending-dot");
            if (readout.textContent.includes(expect) && (!dot || !dot.classList.contains("on"))) {
              requestAnimationFrame(() => requestAnimationFrame(resolve));
              return;
            }
            requestAnimationFrame(check);
          };
          requestAnimationFrame(check);
        });
        await go(0);
        const t0 = performance.now();
        let steps = 0;
        let k = 1;
        while (performance.now() - t0 < 2000 || steps < 20) {
          await go(k % (maxStep + 1));
          steps++;
          k++;
        }
        const elapsedMs = performance.now() - t0;
        return { steps, fps: (steps * 1000) / elapsedMs, msPerStep: elapsedMs / steps };
      })()`);
      const mem = treeMemoryMb(child.pid);
      const name = sp.file.split(/[\\/]/).pop();
      console.log(
        `| ${date} | \`${name}\` | ${sizeMb} | ${sp.blocks.toLocaleString("en-US")} | ${sp.ifcs.toLocaleString("en-US")} | ${Math.round(firstFrameMs)} | ${scrub.fps.toFixed(1)} | ${scrub.msPerStep.toFixed(1)} | ${mem.nonGpu} / ${mem.gpu} |`,
      );
    } finally {
      cdp.close();
      killTree(child.pid);
    }
  }
}

const cmd = process.argv[2] ?? "all";
const tmpRoot = mkdtempSync(join(tmpdir(), "agv-aem-"));
try {
  if (cmd === "stills" || cmd === "all") await captureStills(tmpRoot);
  if (cmd === "stills-v4" || cmd === "stills" || cmd === "all") await captureMinor4Stills(tmpRoot);
  if (cmd === "bench" || cmd === "all") await runBench(tmpRoot);
  if (cmd === "bench-v4") await runMinor4Bench(tmpRoot);
} finally {
  try {
    rmSync(tmpRoot, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 });
  } catch {
    // Windows Electron profile locks can linger briefly after taskkill
  }
}
