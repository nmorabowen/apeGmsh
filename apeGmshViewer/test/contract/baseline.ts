// ADR 0145 D8: the render contract's ratchets live in one file, scripts/adr0145-baseline.json, so raising any of
// them is one visible diff of that file, which `land_pr.py` check 13 gates on a maintainer label (except
// moduleState.weak, which review checks). Each test that holds a ratchet reads its number or list here. The tests
// that say why each exemption stands (layerContracts.ts, layers.test.ts, incremental.test.ts) keep their own entries,
// and fail when the names differ from the file's. A new key joins check 13's tuples too. The file is read fail-closed: a
// key this reader does not know, or a value of the wrong shape, throws. The idle keys are fixture names, which only
// test/contract/scene.test.ts knows: it fails an idle key that names no fixture it walks, and a fixture with no key.

import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

export interface Adr0145Baseline {
  /** the SceneInputs kernels' pinned importers, summed over the kernels (.dependency-cruiser.cjs `kernel-importers`; test/lint.test.ts) */
  readonly kernelImporters: number;
  /** positionsFor/deformFull's pinned importers (`positions-importers`; test/lint.test.ts) */
  readonly positionsImporters: number;
  /** KNOWN's length (test/contract/scene.test.ts) */
  readonly known: number;
  /** the `.requestRender()` call sites under src (test/contract/scheduler.test.ts): what asks for a frame besides the digest scheduler */
  readonly requestRender: number;
  /** O2's idle frames of the scripted walk, at most, per fixture; exceeded fails, beaten only prints a diagnostic (test/contract/scene.test.ts) */
  readonly idle: Readonly<Record<string, number>>;
  /** module-level state in src/renderer and src/state, as `<file>:<name>` (test/contract/moduleState.test.ts) */
  readonly moduleState: {
    /** top-level `let` and `var` */
    readonly let: readonly string[];
    /** top-level `const` (or static field) bound to a container that something mutates, or to a class instance */
    readonly mutable: readonly string[];
    /** top-level `const` (or static field) bound to a WeakMap or WeakSet that something mutates: D2's allowed memo, review-gated */
    readonly weak: readonly string[];
    /** top-level `memoSelector` slots */
    readonly memo: readonly string[];
  };
  /** what the overlay-layer contract exempts, by the exemption (test/contract/layerContracts.ts, and layers.test.ts for the classes, which say why) */
  readonly layerExemptions: Readonly<Record<(typeof LAYER_EXEMPTIONS)[number], readonly string[]>>;
  /** ALLOCATES' cases (test/contract/incremental.test.ts, which says why) */
  readonly allocates: readonly string[];
  /** ORDER_BY_HISTORY's pairs of layers, as `a,b` (test/contract/sceneSnapshot.ts, which says why) */
  readonly orderByHistory: readonly string[];
}

export const BASELINE_PATH = fileURLToPath(new URL("../../scripts/adr0145-baseline.json", import.meta.url));

function fail(what: string): never {
  throw new Error(`scripts/adr0145-baseline.json: ${what}`);
}

/** moduleState's lists, in the file's order. */
export const MODULE_STATE_KINDS = ["let", "mutable", "weak", "memo"] as const;

/** layerExemptions' lists, in the file's order: registry names (`turnsWithChord`: with its `risers`), but `notMadeByTheRegistry`'s classes. */
export const LAYER_EXEMPTIONS = ["staysUndeformed", "turnsWithChord", "slicesMovedSolid", "notAMeshOverlay", "notMadeByTheRegistry"] as const;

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
  const b = exactKeys(JSON.parse(text), ["comment", "kernelImporters", "positionsImporters", "known", "requestRender", "idle", "moduleState", "layerExemptions", "allocates", "orderByHistory"], "the file");
  for (const k of ["kernelImporters", "positionsImporters", "known", "requestRender"] as const) if (!isCount(b[k])) fail(`${k} is not a count`);
  const idle = b["idle"];
  if (typeof idle !== "object" || idle === null || Array.isArray(idle)) fail("idle is not an object");
  for (const [k, v] of Object.entries(idle)) if (!isCount(v)) fail(`idle.${k} is not a count`);
  const names = (v: unknown, where: string) => {
    if (!isNames(v)) fail(`${where} is not a list of names`);
    if (new Set(v).size !== v.length) fail(`${where} repeats a name`);
  };
  const m = exactKeys(b["moduleState"], MODULE_STATE_KINDS, "moduleState");
  for (const k of MODULE_STATE_KINDS) names(m[k], `moduleState.${k}`);
  const x = exactKeys(b["layerExemptions"], LAYER_EXEMPTIONS, "layerExemptions");
  for (const k of LAYER_EXEMPTIONS) names(x[k], `layerExemptions.${k}`);
  names(b["allocates"], "allocates");
  names(b["orderByHistory"], "orderByHistory");
  return b as unknown as Adr0145Baseline;
}

export const BASELINE: Adr0145Baseline = readBaseline();
