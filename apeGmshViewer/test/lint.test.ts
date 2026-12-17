// `npm run lint` (dependency-cruiser) over a copy of src/ with one planted
// violation per rule fails and names each rule; the real tree passes.

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { appendFileSync, cpSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { createRequire } from "node:module";

import * as selectors from "../src/state/selectors.ts";
import * as schemaCombinations from "../src/schema/combinations.ts";
import * as readerRules from "../src/reader/userRules.ts";
import * as schemaGeometry from "../src/schema/geometry.ts";
import * as readerGeometry from "../src/reader/geometry.ts";
import * as schemaProvenance from "../src/schema/provenance.ts";
import * as readerProvenance from "../src/reader/provenance.ts";
import { BASELINE } from "./contract/baseline.ts";
import { tempDir } from "./tmpdir.ts";

const app = fileURLToPath(new URL("..", import.meta.url));
const depcruise = join(app, "node_modules", "dependency-cruiser", "bin", "dependency-cruiser.mjs");

function cruise(cwd: string): { status: number | null; out: string } {
  const r = spawnSync(process.execPath, [depcruise, "--config", join(app, ".dependency-cruiser.cjs"), "src"], { cwd, encoding: "utf8" });
  return { status: r.status, out: r.stdout + r.stderr };
}

test("dependency-cruiser passes the tree as committed", () => {
  const r = cruise(app);
  assert.equal(r.status, 0, r.out);
});

const PLANTED = [
  ["./legend.ts", "mountLegend"],
  ["../renderer/viewport.ts", "Viewport"],
  ["../reader/read.ts", "readModel"],
  ["../state/blobs.ts", "BlobStore"],
  ["../effects.ts", "Effects"],
  ["../state/load.ts", "loadModel"],
  ["../state/reduce.ts", "reduce"],
] as const;

test("dependency-cruiser fails on each planted import outside the panel allow-list, and passes an allowed one", () => {
  const dir = tempDir("agv-lint-");
  cpSync(join(app, "src"), join(dir, "src"), { recursive: true });
  cpSync(join(app, "tsconfig.json"), join(dir, "tsconfig.json"));
  writeFileSync(
    join(dir, "src", "panels", "planted.ts"),
    [
      ...PLANTED.map(([spec, name]) => `import { ${name} } from "${spec}";`),
      'import type { State } from "../state/store.ts";',
      'import { el } from "../ui/dom.ts";',
      `export const planted: unknown[] = [${PLANTED.map(([, name]) => name).join(", ")}, el, null as unknown as State];`,
      "",
    ].join("\n"),
  );
  const r = cruise(dir);
  assert.notEqual(r.status, 0, "a planted violation must fail the run");
  for (const [spec] of PLANTED) {
    const target = spec.replace(/^\.\.\//, "src/").replace(/^\.\//, "src/panels/");
    assert.match(r.out, new RegExp(`panel-allow-list: src/panels/planted.ts → ${target.replace(/[.]/g, "\\.")}`), spec);
  }
  assert.doesNotMatch(r.out, /src\/state\/store\.ts|src\/ui\/dom\.ts/, "allowed imports are not reported");
  assert.equal(r.out.match(/error panel-allow-list:/g)?.length, PLANTED.length);
});

test("dependency-cruiser fails on a ui/ module that re-exports what a panel may not reach", () => {
  const dir = tempDir("agv-lint-ui-");
  cpSync(join(app, "src"), join(dir, "src"), { recursive: true });
  cpSync(join(app, "tsconfig.json"), join(dir, "tsconfig.json"));
  writeFileSync(
    join(dir, "src", "ui", "leak.ts"),
    [
      'export { Effects } from "../effects.ts";',
      'export { BlobStore } from "../state/blobs.ts";',
      'export type { State } from "../state/types.ts";',
      'export { el } from "./dom.ts";',
      "",
    ].join("\n"),
  );
  writeFileSync(join(dir, "src", "panels", "launder.ts"), 'import { Effects, BlobStore } from "../ui/leak.ts";\nexport const x = [Effects, BlobStore];\n');
  const r = cruise(dir);
  assert.notEqual(r.status, 0);
  assert.match(r.out, /ui-allow-list: src\/ui\/leak\.ts → src\/effects\.ts/);
  assert.match(r.out, /ui-allow-list: src\/ui\/leak\.ts → src\/state\/blobs\.ts/);
  assert.doesNotMatch(r.out, /leak\.ts → src\/state\/types\.ts|leak\.ts → src\/ui\/dom\.ts/);
  assert.equal(r.out.match(/error ui-allow-list:/g)?.length, 2);
  assert.match(r.out, /panels-not-reaching-reader: src\/panels\/launder\.ts → src\/reader\/userFile\.ts/, "the laundering panel also reaches the reader through the leak");
});

test("dependency-cruiser fails when main reads a model outside the loader process (ADR 0137 D2, #3058)", () => {
  const dir = tempDir("agv-lint-loader-");
  cpSync(join(app, "src"), join(dir, "src"), { recursive: true });
  cpSync(join(app, "tsconfig.json"), join(dir, "tsconfig.json"));
  writeFileSync(join(dir, "src", "main", "planted.ts"), 'import { openModel } from "../reader/node.ts";\nexport const x = openModel;\n');
  writeFileSync(join(dir, "src", "main", "modes", "planted.ts"), 'import { openModel } from "../../reader/node.ts";\nexport const x = openModel;\n');
  const r = cruise(dir);
  assert.notEqual(r.status, 0);
  assert.match(r.out, /model-read-in-loader: src\/main\/planted\.ts → src\/reader\/node\.ts/);
  assert.match(r.out, /model-read-in-loader: src\/main\/modes\/planted\.ts → src\/reader\/node\.ts/);
  assert.doesNotMatch(r.out, /src\/main\/loader\/process\.ts → src\/reader\/node\.ts/, "the loader process may read a model");
  assert.match(r.out, /2 dependency violations/);
});

test("dependency-cruiser fails when a tool imports outside src/tools/ (ADR 0137 D10, H1)", () => {
  const dir = tempDir("agv-lint-tools-");
  cpSync(join(app, "src"), join(dir, "src"), { recursive: true });
  cpSync(join(app, "tsconfig.json"), join(dir, "tsconfig.json"));
  writeFileSync(
    join(dir, "src", "tools", "planted.ts"),
    ['import { Store } from "../state/store.ts";', 'import { Effects } from "../effects.ts";', 'import { stepTool } from "./step.ts";', "export const x = [Store, Effects, stepTool];", ""].join("\n"),
  );
  const r = cruise(dir);
  assert.notEqual(r.status, 0);
  assert.match(r.out, /tool-isolation: src\/tools\/planted\.ts → src\/state\/store\.ts/);
  assert.match(r.out, /tool-isolation: src\/tools\/planted\.ts → src\/effects\.ts/);
  assert.doesNotMatch(r.out, /planted\.ts → src\/tools\/step\.ts/, "a tool may import another tools/ module");
});

function plant(prefix: string, files: Record<string, string>, appends: Record<string, string> = {}): string {
  const dir = tempDir(prefix);
  cpSync(join(app, "src"), join(dir, "src"), { recursive: true });
  cpSync(join(app, "tsconfig.json"), join(dir, "tsconfig.json"));
  for (const [rel, text] of Object.entries(files)) writeFileSync(join(dir, rel), text);
  for (const [rel, text] of Object.entries(appends)) appendFileSync(join(dir, rel), text);
  return dir;
}

test("dependency-cruiser fails on every reader -> state value edge, passes reader -> schema/mesh, and exempts import type (VR0 A2, VR3-e)", () => {
  const dir = plant(
    "agv-lint-r2s-",
    {
      "src/reader/planted.ts":
        'import { Store } from "../state/store.ts";\nimport type { State } from "../state/types.ts";\nimport { UNIT_SYSTEMS } from "../schema/units.ts";\nimport { sectionProfileOf } from "../mesh/sectionProfile.ts";\nexport const x = [Store, null as unknown as State, UNIT_SYSTEMS, sectionProfileOf];\n',
    },
    // An edge VR3-e removed: READER_TO_STATE is empty, so it fails again.
    { "src/reader/read.ts": '\nimport { SIDE_CHANNEL_DECL_VERBS as PLANTED_VERBS } from "../state/results.ts";\nexport const plantedVerbs = PLANTED_VERBS;\n' },
  );
  const r = cruise(dir);
  assert.notEqual(r.status, 0);
  assert.match(r.out, /no-reader-to-state: src\/reader\/planted\.ts → src\/state\/store\.ts/);
  assert.match(r.out, /no-reader-to-state: src\/reader\/read\.ts → src\/state\/results\.ts/, "a removed edge may not come back");
  assert.doesNotMatch(r.out, /no-reader-to-state: src\/reader\/planted\.ts → src\/state\/types\.ts/, "import type is exempt");
  assert.doesNotMatch(r.out, /src\/reader\/planted\.ts → src\/(schema|mesh)\//, "the reader reads src/schema/ and src/mesh/");
});

test("dependency-cruiser fails on every state -> reader value edge, passes state -> schema/mesh, and exempts import type (VR0 A3, VR3-e, VR3-f)", () => {
  const dir = plant(
    "agv-lint-s2r-",
    {
      "src/state/planted.ts":
        'import { openModel } from "../reader/node.ts";\nimport type { Refusal } from "../reader/userRules.ts";\nimport { sourceOfRow } from "../schema/provenance.ts";\nimport { equivalentRectProfile } from "../mesh/equivalentSection.ts";\nexport const x = [openModel, null as unknown as Refusal, sourceOfRow, equivalentRectProfile];\n',
    },
    {
      // An edge VR3-e removed: load.ts is no longer listed.
      "src/state/load.ts": '\nimport { sourceOfRow as plantedSource } from "../reader/provenance.ts";\nexport const plantedSourceOfRow = plantedSource;\n',
      // Edges VR3-f removed: STATE_TO_READER is empty, so selectors.ts is no exception.
      "src/state/selectors.ts":
        '\nimport { pairSessions as plantedPair } from "../reader/geometry.ts";\nimport { PROVENANCE_ORIGIN_FROM as plantedFrom } from "../reader/provenance.ts";\nexport const plantedPairing = [plantedPair, plantedFrom];\n',
    },
  );
  const r = cruise(dir);
  assert.notEqual(r.status, 0);
  assert.match(r.out, /no-state-to-reader: src\/state\/planted\.ts → src\/reader\/node\.ts/);
  assert.match(r.out, /no-state-to-reader: src\/state\/load\.ts → src\/reader\/provenance\.ts/, "a removed edge may not come back");
  assert.match(r.out, /no-state-to-reader: src\/state\/selectors\.ts → src\/reader\/geometry\.ts/, "a VR3-f edge may not come back");
  assert.match(r.out, /no-state-to-reader: src\/state\/selectors\.ts → src\/reader\/provenance\.ts/, "a VR3-f edge may not come back");
  // PANEL_REACHES_READER lost geometry and provenance with those edges.
  assert.match(r.out, /panels-not-reaching-reader: src\/panels\/\S+ → src\/reader\/geometry\.ts/, "a panel may not reach reader/geometry.ts again");
  assert.doesNotMatch(r.out, /no-state-to-reader: src\/state\/planted\.ts → src\/reader\/userRules\.ts/, "import type is exempt");
  assert.doesNotMatch(r.out, /no-state-to-reader: src\/state\/selectors\.ts → src\/reader\/userRules\.ts/, "selectors.ts keeps an import type of reader/userRules.ts");
  assert.doesNotMatch(r.out, /src\/state\/(planted|selectors)\.ts → src\/(schema|mesh)\//, "the state reads src/schema/ and src/mesh/");
});

test("both layer maps are empty: one no-state-to-reader and one no-reader-to-state rule, so no file is pinned (VR3-e, VR3-f)", () => {
  // edgeRatchet adds one rule per pinned file on top of the catch-all, so a
  // pin that comes back (any file, any target) shows here as a second rule.
  const config = createRequire(import.meta.url)(join(app, ".dependency-cruiser.cjs")) as { forbidden: { name: string }[] };
  const count = (name: string) => config.forbidden.filter((r) => r.name === name).length;
  assert.equal(count("no-state-to-reader"), 1, "STATE_TO_READER is {}");
  assert.equal(count("no-reader-to-state"), 1, "READER_TO_STATE is {}");
});

test("each value VR3-f moved has one definition in src/schema/; the reader and the selectors hand back that object (VR3-f)", () => {
  assert.equal(selectors.COMBINATION_RULES, schemaCombinations.RULES);
  assert.equal(selectors.COMBINATION_ENVELOPES, schemaCombinations.ENVELOPES);
  assert.equal(selectors.TERM_KINDS, schemaCombinations.KINDS);
  for (const k of Object.keys(schemaCombinations)) assert.equal((readerRules as Record<string, unknown>)[k], (schemaCombinations as Record<string, unknown>)[k], k);
  for (const k of Object.keys(schemaGeometry)) assert.equal((readerGeometry as Record<string, unknown>)[k], (schemaGeometry as Record<string, unknown>)[k], k);
  assert.equal(readerProvenance.PROVENANCE_ORIGIN_FROM, schemaProvenance.PROVENANCE_ORIGIN_FROM);
  assert.deepEqual(Object.keys(schemaCombinations).sort(), ["ENVELOPES", "KINDS", "REASONS", "RULES"]);
  assert.deepEqual(Object.keys(schemaGeometry), ["pairSessions"]);
});

test("dependency-cruiser fails when a main file other than the two writers imports h5wasm (VR0 A5, VR3-c)", () => {
  const plantedH5 = '\nimport * as plantedH5 from "h5wasm/node";\nexport const plantedMainH5 = plantedH5;\n';
  const dir = plant(
    "agv-lint-h5-",
    {
      "src/main/planted.ts": 'import * as h5wasm from "h5wasm/node";\nexport const x = h5wasm;\n',
      "src/main/loader/planted.ts": 'import * as h5wasm from "h5wasm/node";\nexport const x = h5wasm;\n',
    },
    // VR3-c unpinned main.ts, zones.ts and modes/measure.ts: their reads are loader ops now.
    { "src/main/main.ts": plantedH5, "src/main/zones.ts": plantedH5, "src/main/modes/measure.ts": plantedH5 },
  );
  const r = cruise(dir);
  assert.notEqual(r.status, 0);
  for (const f of ["planted", "main", "zones", "modes/measure"]) assert.match(r.out, new RegExp(`h5-off-main: src/main/${f}\\.ts → h5wasm/node`), `${f}.ts is not pinned`);
  assert.doesNotMatch(r.out, /loader\/planted\.ts/, "the loader may import h5wasm");
  assert.doesNotMatch(r.out, /h5-off-main: src\/main\/(combinations|workspace)\.ts/, "the two writers are pinned");
  const config = createRequire(import.meta.url)(join(app, ".dependency-cruiser.cjs")) as { forbidden: { name: string; from: { pathNot?: string[] } }[] };
  const pinned = config.forbidden.find((x) => x.name === "h5-off-main")!.from.pathNot!.filter((p) => p !== "^src/main/loader/");
  // `exact()` in the config writes "\." in a JS string, which is ".": the pins match as written here.
  assert.deepEqual(pinned, ["^src/main/combinations.ts$", "^src/main/workspace.ts$"], "H5_IN_MAIN is the two writers (VR3-c)");
});

test("dependency-cruiser fails when main.ts or a mode imports a reader the loader runs, and exempts import type (VR3-c, VR5-u2)", () => {
  const dir = plant(
    "agv-lint-main-reads-",
    {
      "src/main/modes/planted.ts":
        'import { openLineage } from "../loader/zones.ts";\nimport type { UserRead } from "../../reader/userFile.ts";\nimport type { ResultsHost } from "../results.ts";\n' +
        "export const x = [openLineage, null as unknown as UserRead, null as unknown as ResultsHost];\n",
    },
    {
      "src/main/main.ts":
        '\nimport { readUserSet as plantedUserSet } from "../reader/userFile.ts";\nimport { readCaseValues as plantedCase } from "../reader/userSpectra.ts";\nimport { closeHandlesOn as plantedClose } from "../reader/h5open.ts";\n' +
        'import { readGeometry as plantedGeometry } from "../reader/geometry.ts";\nimport { readWorkspaceFile as plantedWorkspace } from "../reader/workspace.ts";\n' +
        // VR5-u2 (#3240): main/results.ts wraps a reader (ResultsHost); main constructing one is a read in main.
        'import { ResultsHost as plantedHost } from "./results.ts";\n' +
        "export const plantedReads = [plantedUserSet, plantedCase, plantedClose, plantedGeometry, plantedWorkspace, plantedHost];\n",
    },
  );
  const r = cruise(dir);
  assert.notEqual(r.status, 0);
  // Review finding 4: any reader module, not a list of them (geometry, workspace were missed).
  for (const target of ["reader/userFile", "reader/userSpectra", "reader/h5open", "reader/geometry", "reader/workspace"]) assert.match(r.out, new RegExp(`main-reads-in-loader: src/main/main\\.ts → src/${target}\\.ts`), target);
  assert.doesNotMatch(r.out, /main-reads-in-loader: src\/main\/main\.ts → src\/reader\/variants\.ts/, "variants.ts reads a JSON manifest, no HDF5");
  assert.match(r.out, /main-reads-in-loader: src\/main\/modes\/planted\.ts → src\/main\/loader\/zones\.ts/);
  assert.doesNotMatch(r.out, /main-reads-in-loader: src\/main\/modes\/planted\.ts → src\/reader\/userFile\.ts/, "import type is exempt");
  assert.doesNotMatch(r.out, /main-reads-in-loader: src\/main\/(combinations|loader\/)/, "the writer and the loader read");
  assert.match(r.out, /main-reads-in-loader: src\/main\/main\.ts → src\/main\/results\.ts/, "main constructing ResultsHost is a read in main (VR5-u2)");
  assert.doesNotMatch(r.out, /main-reads-in-loader: src\/main\/modes\/planted\.ts → src\/main\/results\.ts/, "import type of main/results.ts is exempt");
  assert.doesNotMatch(r.out, /main-reads-in-loader: src\/main\/main\.ts → src\/main\/compareStages\.ts/, "compareStages.ts holds no reader");
  assert.equal(r.out.match(/error main-reads-in-loader:/g)?.length, 7);
});

test("dependency-cruiser passes main.ts importing only types from main/results.ts (VR5-u2)", () => {
  const dir = plant("agv-lint-main-results-type-", {}, { "src/main/main.ts": '\nimport type { ResultsHost as PlantedHost } from "./results.ts";\nexport type PlantedHostType = PlantedHost;\n' });
  const r = cruise(dir);
  assert.equal(r.status, 0, r.out);
  assert.doesNotMatch(r.out, /main-reads-in-loader/);
});

test("dependency-cruiser fails when a panel newly reaches a reader module transitively (VR0 A5)", () => {
  const dir = plant(
    "agv-lint-reach-",
    { "src/reader/planted.ts": "export const plantedReader = 1;\n" },
    { "src/state/selectors.ts": '\nimport { plantedReader } from "../reader/planted.ts";\nexport const plantedViaSelectors = plantedReader;\n' },
  );
  const r = cruise(dir);
  assert.notEqual(r.status, 0);
  assert.match(r.out, /panels-not-reaching-reader: src\/panels\/\S+ → src\/reader\/planted\.ts/);
  assert.match(r.out, /src\/state\/selectors\.ts →/, "the report names the path through the selectors");
});

test("dependency-cruiser fails when src/schema/ or src/mesh/ imports a value from state/ or reader/, and exempts import type (VR5-m, #3200)", () => {
  const dir = plant(
    "agv-lint-neutral-",
    {
      // #3200's probe: a reader -> state edge laundered through schema/, which the two layer ratchets do not see.
      "src/schema/zzProbe.ts": 'export { particleScaleOf } from "../state/results.ts";\nexport type { State } from "../state/types.ts";\n',
      "src/mesh/zzProbe.ts":
        'import { openModel } from "../reader/node.ts";\nimport type { H5Meta } from "../reader/rf1.ts";\nimport { equivalentRectProfile } from "./equivalentSection.ts";\nexport const x = [openModel, null as unknown as H5Meta, equivalentRectProfile];\n',
    },
    { "src/reader/rf1.ts": '\nimport { particleScaleOf as plantedScale } from "../schema/zzProbe.ts";\nexport const plantedLaundered = plantedScale;\n' },
  );
  const r = cruise(dir);
  assert.notEqual(r.status, 0);
  assert.match(r.out, /neutral-schema-mesh: src\/schema\/zzProbe\.ts → src\/state\/results\.ts/);
  assert.match(r.out, /neutral-schema-mesh: src\/mesh\/zzProbe\.ts → src\/reader\/node\.ts/);
  assert.doesNotMatch(r.out, /zzProbe\.ts → src\/(state\/types|reader\/rf1)\.ts/, "import type is exempt");
  assert.doesNotMatch(r.out, /src\/reader\/rf1\.ts → src\/schema\//, "the reader reads src/schema/");
  assert.equal(r.out.match(/error neutral-schema-mesh:/g)?.length, 2);
});

test("dependency-cruiser fails when anything outside state/selectors/ imports selectors/internal.ts, the barrel included (VR5-m, #3283)", () => {
  const dir = plant(
    "agv-lint-internal-",
    {
      "src/state/planted.ts": 'import { plantedInternal } from "./selectors/internal.ts";\nexport const x = plantedInternal;\n',
      "src/state/selectors/planted.ts": 'import { plantedInternal } from "./internal.ts";\nexport const y = plantedInternal;\n',
    },
    {
      // appendFileSync creates internal.ts on a tree that predates VR5-k (#3277).
      "src/state/selectors/internal.ts": "\nexport const plantedInternal = 1;\n",
      // The hide VR5-k made: restoring the star export fails.
      "src/state/selectors.ts": '\nexport * from "./selectors/internal.ts";\n',
    },
  );
  const r = cruise(dir);
  assert.notEqual(r.status, 0);
  assert.match(r.out, /selectors-internal-hidden: src\/state\/selectors\.ts → src\/state\/selectors\/internal\.ts/, "the barrel may not re-export it");
  assert.match(r.out, /selectors-internal-hidden: src\/state\/planted\.ts → src\/state\/selectors\/internal\.ts/);
  assert.doesNotMatch(r.out, /selectors-internal-hidden: src\/state\/selectors\/\S+ →/, "a selector in the directory may import it");
  assert.equal(r.out.match(/error selectors-internal-hidden:/g)?.length, 2);
});

/** ADR 0145 D1 (S2): the pinned importers of the SceneInputs kernels, summed over the kernels (scripts/adr0145-baseline.json). Lowering it is welcome; raising it is a maintainer gate (D8). */
const KERNEL_IMPORTERS_PIN = BASELINE.kernelImporters;

test("dependency-cruiser fails when a file outside its pinned list imports a SceneInputs kernel, or anything imports an unlisted kernel, and exempts import type (ADR 0145 S2)", () => {
  const dir = plant(
    "agv-lint-kernels-",
    {
      "src/renderer/planted.ts":
        'import { visibleMaps } from "../state/kernels/visible.ts";\nimport { deformedPositions } from "../state/kernels/deform.ts";\nimport type { Drawn } from "../state/kernels/visible.ts";\nexport const x = [visibleMaps, deformedPositions, null as unknown as Drawn];\n',
      "src/state/kernels/planted.ts": "export const plantedKernel = 1;\n",
    },
    // A pinned importer of one kernel reaching another kernel and a kernel no list names.
    { "src/state/hinges.ts": '\nimport { deformedPositions as plantedDeform } from "./kernels/deform.ts";\nimport { plantedKernel } from "./kernels/planted.ts";\nexport const planted = [plantedDeform, plantedKernel];\n' },
  );
  const r = cruise(dir);
  assert.notEqual(r.status, 0);
  assert.match(r.out, /kernel-importers: src\/renderer\/planted\.ts → src\/state\/kernels\/visible\.ts/);
  assert.match(r.out, /kernel-importers: src\/renderer\/planted\.ts → src\/state\/kernels\/deform\.ts/);
  assert.match(r.out, /kernel-importers: src\/state\/hinges\.ts → src\/state\/kernels\/deform\.ts/, "a list is per kernel");
  assert.match(r.out, /kernel-importers: src\/state\/hinges\.ts → src\/state\/kernels\/planted\.ts/, "an unlisted kernel has no importer");
  assert.equal(r.out.match(/error kernel-importers:/g)?.length, 4, "the type-only import is exempt");
});

test("the kernels' importer lists only shrink: their total is the pin (ADR 0145 S2, D8)", () => {
  const config = createRequire(import.meta.url)(join(app, ".dependency-cruiser.cjs")) as { forbidden: { name: string; from: { pathNot?: string | string[] } }[] };
  const listed = config.forbidden
    .filter((r) => r.name === "kernel-importers" && Array.isArray(r.from.pathNot))
    .flatMap((r) => (r.from.pathNot as string[]).filter((p) => p !== "^src/state/kernels/"));
  assert.equal(listed.length, KERNEL_IMPORTERS_PIN, `the kernels have ${listed.length} pinned importers, the pin is ${KERNEL_IMPORTERS_PIN}: a dropped importer lowers the pin; adding one is a maintainer gate (ADR 0145 D8)`);
});

/** POSITIONS_IMPORTERS' length (scripts/adr0145-baseline.json): only the SceneInputs derivation computes positions; lowering is welcome, raising is a maintainer gate. */
const POSITIONS_IMPORTERS_PIN = BASELINE.positionsImporters;

test("dependency-cruiser fails when anything but the SceneInputs derivation imports positionsFor/deformFull, and exempts import type (ADR 0145 S2, review F4)", () => {
  const dir = plant(
    "agv-lint-positions-",
    {
      "src/renderer/planted.ts":
        'import { positionsFor } from "./positions.ts";\nimport type { deformFull } from "./positions.ts";\nexport const x = [positionsFor, null as unknown as typeof deformFull];\n',
    },
    {},
  );
  const r = cruise(dir);
  assert.notEqual(r.status, 0);
  assert.match(r.out, /positions-importers: src\/renderer\/planted\.ts → src\/renderer\/positions\.ts/);
  assert.equal(r.out.match(/error positions-importers:/g)?.length, 1, "the type-only import is exempt, and sceneInputs.ts is allowed");
});

test("the positions module's importer list only shrinks: its length is the pin (ADR 0145 S2, D8)", () => {
  const config = createRequire(import.meta.url)(join(app, ".dependency-cruiser.cjs")) as { forbidden: { name: string; from: { pathNot?: string | string[] } }[] };
  const rule = config.forbidden.find((r) => r.name === "positions-importers");
  assert.ok(rule && Array.isArray(rule.from.pathNot), "the positions-importers rule lists its importers");
  assert.equal(rule.from.pathNot.length, POSITIONS_IMPORTERS_PIN, `positions.ts has ${rule.from.pathNot.length} pinned importers, the pin is ${POSITIONS_IMPORTERS_PIN} (ADR 0145 D8)`);
});
