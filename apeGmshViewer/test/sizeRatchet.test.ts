// File-size ratchet (VR0 A5): no src/ file passes scripts/size-baseline.json's
// limit except the files listed there, and a listed file never grows past its
// pinned count. Lines are counted as `wc -l` counts them.

import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, relative, sep } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

const app = fileURLToPath(new URL("..", import.meta.url));

interface Baseline {
  limit: number;
  files: Record<string, number>;
}

function sourceFiles(dir: string): string[] {
  const out: string[] = [];
  for (const e of readdirSync(dir, { withFileTypes: true })) {
    const p = join(dir, e.name);
    if (e.isDirectory()) out.push(...sourceFiles(p));
    else if (e.name.endsWith(".ts")) out.push(p);
  }
  return out;
}

function lineCount(path: string): number {
  return (readFileSync(path, "utf8").match(/\n/g) ?? []).length;
}

/** Every violation of the ratchet under `root`/src, as readable strings. */
function violations(root: string, baseline: Baseline): string[] {
  const out: string[] = [];
  for (const file of sourceFiles(join(root, "src"))) {
    const rel = relative(root, file).split(sep).join("/");
    const n = lineCount(file);
    const pinned = baseline.files[rel];
    if (pinned === undefined) {
      if (n > baseline.limit) out.push(`${rel}: ${n} lines passes the ${baseline.limit}-line limit`);
    } else if (n > pinned) {
      out.push(`${rel}: ${n} lines grew past its pinned ${pinned}`);
    }
  }
  return out;
}

const baseline = JSON.parse(readFileSync(join(app, "scripts", "size-baseline.json"), "utf8")) as Baseline;

test("no src/ file passes the limit or grows past its pin, as committed", () => {
  assert.deepEqual(violations(app, baseline), []);
});

test("every pinned file still exists and still needs its pin", () => {
  for (const [rel, pinned] of Object.entries(baseline.files)) {
    const n = lineCount(join(app, rel));
    assert.ok(n > baseline.limit, `${rel} is ${n} lines, at or under the limit: remove it from size-baseline.json`);
    assert.ok(pinned > baseline.limit, rel);
  }
});

function plantedTree(files: Record<string, number>): string {
  const root = mkdtempSync(join(tmpdir(), "agv-size-"));
  for (const [rel, lines] of Object.entries(files)) {
    const p = join(root, rel);
    mkdirSync(dirname(p), { recursive: true });
    writeFileSync(p, "x\n".repeat(lines));
  }
  return root;
}

test("a planted 2,001-line file fails, and a 2,000-line file passes", () => {
  const root = plantedTree({ "src/new/big.ts": 2001, "src/new/edge.ts": 2000 });
  assert.deepEqual(violations(root, baseline), ["src/new/big.ts: 2001 lines passes the 2000-line limit"]);
});

test("a listed file grown by one line fails, and one at its pin passes", () => {
  // A baseline of its own: the real one may hold fewer than two pins, or none.
  const synthetic: Baseline = { limit: 2000, files: { "src/a.ts": 2100, "src/b.ts": 2200 } };
  const entries = Object.entries(synthetic.files);
  const [grown, pinned] = entries[0]!;
  const [steady, pinned2] = entries[1]!;
  const root = plantedTree({ [grown]: pinned + 1, [steady]: pinned2 });
  assert.deepEqual(violations(root, synthetic), [`${grown}: ${pinned + 1} lines grew past its pinned ${pinned}`]);
});
