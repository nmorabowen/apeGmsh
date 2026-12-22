// Replay a bug saved from the window ("Save bug", ADR 0145 Amendment 1) in Node, and say what goes wrong:
//
//   node scripts/replayBug.ts <file.apebug.json> [--model=<model.h5>] [--results=<results>] [--png=<out.png>]
//
// Exit code 1 when something is found, 2 when it cannot be replayed at all. `--png` writes the picture of the window
// the bug was saved with. The logic, and what each finding means, is test/replay/replay.ts.

import { execFileSync } from "node:child_process";
import { writeFileSync } from "node:fs";
import { basename } from "node:path";
import { fileURLToPath } from "node:url";
import { CANNOT_SEE, otherBuild, readBug, replayFile } from "../test/replay/replay.ts";

const args = process.argv.slice(2);
const file = args.find((a) => !a.startsWith("--"));
const option = (name: string) => args.find((a) => a.startsWith(`--${name}=`))?.slice(name.length + 3);
const unknown = args.filter((a) => a !== file && !/^--(model|results|png)=./.test(a));
if (file === undefined || unknown.length) {
  console.error(`usage: node scripts/replayBug.ts <file.apebug.json> [--model=<model.h5>] [--results=<results>] [--png=<out.png>]${unknown.length ? `\nnot understood: ${unknown.join(" ")}` : ""}`);
  process.exit(2);
}
const list = (title: string, lines: readonly string[]) => lines.length && console.log(`\n${title}\n${lines.map((l) => `  ${l}`).join("\n")}`);
try {
  const bug = readBug(file);
  const names = Object.entries(bug.files).map(([kind, f]) => `${kind} ${basename(f.path)}`);
  console.log(`${basename(file)}: saved ${bug.savedAt} by apeGmshViewer ${bug.app.version}${bug.app.commit ? ` (${bug.app.commit})` : ""}; ${names.join(", ") || "no file open"}`);
  const png = option("png");
  if (png !== undefined) {
    if (bug.picture === null) console.log(`no picture was saved: ${bug.pictureError}`);
    else writeFileSync(png, Buffer.from(bug.picture, "base64"));
  }
  // As scripts/build.mjs stamps a build.
  const build = otherBuild(bug, execFileSync("git", ["describe", "--always", "--dirty", "--exclude=*"], { cwd: fileURLToPath(new URL(".", import.meta.url)), encoding: "utf8" }).trim());
  const model = option("model"), results = option("results");
  const r = await replayFile(file, { ...(model === undefined ? {} : { model }), ...(results === undefined ? {} : { results }) });
  list("What was done ('>' a gesture, the rest what the app answered):", r.timeline);
  list("Errors the window caught in the session:", bug.errors.map((e) => `${(e.t / 1000).toFixed(2)} s after the page opened: ${e.stack ?? e.message}`));
  list("What the replay cannot see:", CANNOT_SEE);
  list("Warnings (the replay is not quite the session):", [...(build === null ? [] : [build]), ...r.warnings]);
  list("LEADS (not proofs):", r.leads);
  list("FOUND:", r.findings);
  if (!r.findings.length) console.log(`\nNothing found. Compared: ${r.compared.join("; ")}.\nWhat the session itself drew is not in the file: look at its picture (--png).`);
  process.exit(r.findings.length ? 1 : 0);
} catch (e) {
  console.error(`cannot replay ${file}: ${e instanceof Error ? e.message : String(e)}`);
  process.exit(2);
}
