// ADR 0145 D8: the render contract's ratchets live in one file, scripts/adr0145-baseline.json, so raising any of
// them is one visible diff of that file (and, at S12, one file `land_pr.py` gates on a maintainer label). Each test
// that holds a ratchet reads its number or list here; none keeps a pin of its own. The file is read fail-closed: a
// key this reader does not know, or a value of the wrong shape, throws.

import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

export interface Adr0145Baseline {
  /** the SceneInputs kernels' pinned importers, summed over the kernels (.dependency-cruiser.cjs `kernel-importers`; test/lint.test.ts) */
  readonly kernelImporters: number;
  /** positionsFor/deformFull's pinned importers (`positions-importers`; test/lint.test.ts) */
  readonly positionsImporters: number;
  /** KNOWN's length (test/contract/scene.test.ts) */
  readonly known: number;
  /** O2's idle frames of the scripted walk, at most, per fixture (test/contract/scene.test.ts) */
  readonly idle: Readonly<Record<string, number>>;
  /** module-level state in src/renderer and src/state, as `<file>:<name>` (test/contract/moduleState.test.ts) */
  readonly moduleState: {
    /** top-level `let` and `var` */
    readonly let: readonly string[];
    /** top-level `const` bound to a container that something mutates, or to a class instance */
    readonly mutable: readonly string[];
    /** top-level `memoSelector` slots */
    readonly memo: readonly string[];
  };
}

export const BASELINE_PATH = fileURLToPath(new URL("../../scripts/adr0145-baseline.json", import.meta.url));

function fail(what: string): never {
  throw new Error(`scripts/adr0145-baseline.json: ${what}`);
}

const isCount = (v: unknown): v is number => typeof v === "number" && Number.isInteger(v) && v >= 0;
const isNames = (v: unknown): v is string[] => Array.isArray(v) && v.every((x) => typeof x === "string");

function exactKeys(o: unknown, keys: readonly string[], where: string): Record<string, unknown> {
  if (typeof o !== "object" || o === null || Array.isArray(o)) fail(`${where} is not an object`);
  const extra = Object.keys(o).filter((k) => !keys.includes(k));
  const missing = keys.filter((k) => !(k in o));
  if (extra.length || missing.length) fail(`${where}: unknown keys [${extra.join(", ")}], missing keys [${missing.join(", ")}]`);
  return o as Record<string, unknown>;
}

/** The baseline, checked: every key known, every count a non-negative integer, every list of names without repeats. */
export function readBaseline(text: string = readFileSync(BASELINE_PATH, "utf8")): Adr0145Baseline {
  const b = exactKeys(JSON.parse(text), ["comment", "kernelImporters", "positionsImporters", "known", "idle", "moduleState"], "the file");
  for (const k of ["kernelImporters", "positionsImporters", "known"] as const) if (!isCount(b[k])) fail(`${k} is not a count`);
  const idle = exactKeys(b["idle"], Object.keys(b["idle"] ?? {}), "idle");
  for (const [k, v] of Object.entries(idle)) if (!isCount(v)) fail(`idle.${k} is not a count`);
  const m = exactKeys(b["moduleState"], ["let", "mutable", "memo"], "moduleState");
  for (const k of ["let", "mutable", "memo"] as const) {
    const names = m[k];
    if (!isNames(names)) fail(`moduleState.${k} is not a list of names`);
    if (new Set(names).size !== names.length) fail(`moduleState.${k} repeats a name`);
  }
  return b as unknown as Adr0145Baseline;
}

export const BASELINE: Adr0145Baseline = readBaseline();
