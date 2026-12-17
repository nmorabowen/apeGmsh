// dependency-cruiser rules for the app's module graph (ADR 0112 D6; the
// panel-import rule of scripts/check_app_wall.py, over the same graph).
//
//   npm run lint          (depcruise --config .dependency-cruiser.cjs src scripts)
//
// A panel (src/panels/<a>) reads the store and the selectors and dispatches
// events. Its imports are an allow-list: src/state/store, src/state/selectors,
// src/state/types, src/ui/ and its own panel directory. Everything else
// (another panel, the renderer, the reader, the BlobStore, effects, the
// loader, a package) is a violation. test/lint.test.ts plants violations and
// proves the run fails.

const PANEL_ALLOW = ["^src/state/(store|selectors|types)\\.ts$", "^src/ui/"];

// Layer ratchets (VR0-c, plan_apegmshviewer_remediation_2026-12 section 1).
// Each allow-list is pinned at the edges that exist today (value imports only;
// `import type` is exempt). An allow-list may shrink; growing one is a
// maintainer gate (PROGRAM.md section 4).
// VR3-e (#3190): the shared vocabulary moved to src/schema/ and the section-profile
// geometry to src/mesh/, which both sides import. VR3-f (#3191) moved the values
// selectors.ts took from the reader (the combination vocabulary, the geometry
// pairing rule, the provenance origin floor) to src/schema/ too, so both maps
// are empty: neither side imports a value from the other.
const READER_TO_STATE = {};
const STATE_TO_READER = {};
// Files in src/main/ outside loader/ that import h5wasm: the two writers, which
// bind it in their own deps (`nodeCombinationDeps`, `nodeDeps`). Their writes
// stay in main (ADR 0137 D2, plan D2: reads only). VR3-c (#3188) moved every
// read into the loader process: the `.user.h5`, /meta/lineage and measure reads
// are loader ops, and the zone readers are src/main/loader/zones.ts.
const H5_IN_MAIN = ["src/main/combinations.ts", "src/main/workspace.ts"];
// Reader modules a panel reaches transitively today (every panel, through
// state/store -> reduce and state/selectors). VR3-f (#3191) dropped geometry
// and provenance, which a panel reached only through selectors.ts. ADR 0143 S2c
// added building: read.ts reads the /building zone with it, and a panel reaches
// read.ts already (through results.ts); no panel imports it.
const PANEL_REACHES_READER = [
  "building", "h5open", "h5util", "ladruno", "ladrunoChecks", "ladrunoElements", "ladrunoGauss",
  "ladrunoHinges", "ladrunoInfo", "ladrunoLayers", "ladrunoLineStations", "ladrunoLocalAxes", "ladrunoNodal", "ladrunoParticles", "ladrunoAem", "ladrunoParts", "ladrunoProvenance", "ladrunoTypes",
  "layerVariants", "legacySimplex", "read", "results", "rf1", "userRules",
].map((m) => `^src/reader/${m}\.ts$`);

const exact = (f) => `^${f.replace(/[.]/g, "\.")}$`;

// ADR 0145 D1 (S2): the kernels that compute a viewport's SceneInputs (the drawn element set, the deformed
// positions, the node coordinates the overlays place on) and the files that import them, pinned at today's
// importers (value imports; `import type` is exempt). A file not listed derives what SceneInputs already holds:
// read it from the viewport's SceneInputs instead. A list may only shrink (S3-S5 move cracks, Gauss, the line
// diagram and the caps onto SceneInputs); growing one is a maintainer gate (ADR 0145 D8). A new module in
// src/state/kernels/ has no importer until it is listed here.
const KERNEL_IMPORTERS = {
  "src/state/kernels/deform.ts": [
    "src/effects.ts", "src/effects/deform.ts", "src/renderer/caps.ts", "src/renderer/cracks.ts", "src/renderer/lineDiagram.ts", "src/renderer/loads.ts",
    "src/renderer/positions.ts", "src/renderer/viewport.ts",
  ],
  "src/state/kernels/visible.ts": ["src/effects.ts", "src/effects/deform.ts", "src/renderer/lineDiagram.ts", "src/renderer/sceneInputs.ts", "src/spec/manifest.ts"],
  "src/state/kernels/nodeCoords.ts": [
    "src/state/hinges.ts", "src/state/loadArrows.ts", "src/state/reactions.ts", "src/state/springs.ts", "src/state/supports.ts", "src/state/vectors.ts",
  ],
};

// ADR 0145 D1 (S2, review F4): the deformed positions the state asks for (positionsFor, deformFull) wrap the deform
// kernel, so their module is pinned as a kernel is: only the SceneInputs derivation computes them. May only shrink.
const POSITIONS_IMPORTERS = ["src/renderer/sceneInputs.ts"];

/** One rule for every file outside `edges`, one per listed file that allows only its pinned targets. */
function edgeRatchet(name, comment, fromDir, toDir, edges) {
  const value = ["type-only"];
  return [
    {
      name,
      severity: "error",
      comment,
      from: { path: fromDir, pathNot: Object.keys(edges).map(exact) },
      to: { path: toDir, dependencyTypesNot: value },
    },
    ...Object.entries(edges).map(([from, targets]) => ({
      name,
      severity: "error",
      comment,
      from: { path: exact(from) },
      to: { path: toDir, pathNot: targets.map(exact), dependencyTypesNot: value },
    })),
  ];
}

/** @type {import('dependency-cruiser').IConfiguration} */
module.exports = {
  forbidden: [
    ...edgeRatchet("no-reader-to-state", "VR0 A2 / VR3-e: reader/ imports no value from state/; the shared vocabulary is src/schema/", "^src/reader/", "^src/state/", READER_TO_STATE),
    ...edgeRatchet("no-state-to-reader", "VR0 A3 / VR3-e / VR3-f: state/ imports no value from reader/; the shared vocabulary is src/schema/", "^src/state/", "^src/reader/", STATE_TO_READER),
    {
      name: "neutral-schema-mesh",
      severity: "error",
      comment:
        "VR5-m (#3200): src/schema/ and src/mesh/ are what reader/ and state/ share, so they import no value from either (import type is exempt). A value one of them re-exports would be a reader <-> state edge the two ratchets above do not see",
      from: { path: "^src/(schema|mesh)/" },
      to: { path: "^src/(state|reader)/", dependencyTypesNot: ["type-only"] },
    },
    {
      name: "selectors-internal-hidden",
      severity: "error",
      comment:
        "VR5-k / VR5-m (#3283): selectors/internal.ts holds the selectors only other selectors call. Nothing outside src/state/selectors/ imports it, the barrel state/selectors.ts included, so no panel can reach those names",
      from: { pathNot: "^src/state/selectors/" },
      to: { path: "^src/state/selectors/internal\\.ts$" },
    },
    {
      name: "h5-off-main",
      severity: "error",
      comment: "VR0 A5 / ADR 0137 D2: h5wasm is imported in src/main/ only by the loader process and the 2 writers pinned (VR3-c)",
      from: { path: "^src/main/", pathNot: ["^src/main/loader/", ...H5_IN_MAIN.map(exact)] },
      to: { path: "^h5wasm(/|$)" },
    },
    {
      name: "panels-not-reaching-reader",
      severity: "error",
      comment: "VR0 A5: a panel reaches src/reader/ transitively only at the modules it reaches today (through state/store and state/selectors)",
      from: { path: "^src/panels/" },
      to: { path: "^src/reader/", pathNot: PANEL_REACHES_READER, reachable: true },
    },
    {
      name: "panel-allow-list",
      severity: "error",
      comment: "D6: a panel imports the store, the selectors, the state types, ui/ and its own directory only",
      from: { path: "^src/panels/([^/.]+)" },
      to: { pathNot: [...PANEL_ALLOW, "^src/panels/$1/"] },
    },
    {
      name: "ui-allow-list",
      severity: "error",
      comment: "D6: ui/ imports ui/ and the state types only, so it cannot re-export what a panel may not reach",
      from: { path: "^src/ui/" },
      to: { pathNot: ["^src/ui/", "^src/state/types\\.ts$"] },
    },
    {
      name: "no-apegmsh-import",
      severity: "error",
      comment: "ADR 0112 D4: nothing in the app tree (src, scripts) imports the Python package src/apeGmsh",
      from: { path: "^(src|scripts)/" },
      to: { path: "(^|/)src/apeGmsh(/|$)" },
    },
    {
      name: "model-read-in-loader",
      severity: "error",
      comment: "ADR 0137 D2 (#3058): main reads a model only through the loader process (src/main/loader/), never on the thread that owns the windows",
      from: { path: "^src/main/", pathNot: "^src/main/loader/" },
      to: { path: "^src/reader/node\.ts$" },
    },
    {
      name: "main-reads-in-loader",
      severity: "error",
      comment:
        "VR3-c (#3188): main.ts and the modes read no HDF5 file themselves (.user.h5, /meta/lineage, the measure reads are loader ops); they import types only from src/reader/, from loader/zones.ts and from main/results.ts (ResultsHost wraps a reader; VR5-u2 #3240 moved the compareStagesOf main.ts takes to main/compareStages.ts). Exempt: reader/variants.ts (a JSON manifest, no HDF5) and reader/node.ts (model-read-in-loader's). Module-granular: another main/ module that wraps a reader is not seen here until it is named",
      from: { path: "^src/main/(main\.ts$|modes/)" },
      to: { path: "^src/(reader/|main/loader/zones\.ts$|main/results\.ts$)", pathNot: ["^src/reader/variants\.ts$", "^src/reader/node\.ts$"], dependencyTypesNot: ["type-only"] },
    },
    {
      name: "tool-isolation",
      severity: "error",
      comment: "ADR 0137 D10 (H1, H2): a tool runs in its own renderer and sees only ToolContext, so src/tools/ imports src/tools/, the theme tokens and the shared chart only: no store, renderer, reader or main",
      from: { path: "^src/tools/" },
      to: { pathNot: ["^src/tools/", "^src/theme/tokens\.ts$", "^src/ui/chart\.ts$"] },
    },
    ...Object.entries(KERNEL_IMPORTERS).map(([kernel, importers]) => ({
      name: "kernel-importers",
      severity: "error",
      comment: `ADR 0145 D1 (S2): ${kernel} is imported only by its pinned importers; anything else reads the viewport's SceneInputs`,
      from: { pathNot: ["^src/state/kernels/", ...importers.map(exact)] },
      to: { path: exact(kernel), dependencyTypesNot: ["type-only"] },
    })),
    {
      name: "kernel-importers",
      severity: "error",
      comment: "ADR 0145 D1 (S2): a module in src/state/kernels/ with no KERNEL_IMPORTERS entry has no importer",
      from: { pathNot: "^src/state/kernels/" },
      to: { path: "^src/state/kernels/", pathNot: Object.keys(KERNEL_IMPORTERS).map(exact), dependencyTypesNot: ["type-only"] },
    },
    {
      name: "positions-importers",
      severity: "error",
      comment: "ADR 0145 D1 (S2): src/renderer/positions.ts (positionsFor, deformFull) is imported only by the SceneInputs derivation; anything else reads SceneInputs.positions",
      from: { pathNot: POSITIONS_IMPORTERS.map(exact) },
      to: { path: exact("src/renderer/positions.ts"), dependencyTypesNot: ["type-only"] },
    },
    {
      name: "no-circular",
      severity: "error",
      from: {},
      to: { circular: true },
    },
  ],
  options: {
    doNotFollow: { path: "node_modules" },
    tsPreCompilationDeps: true,
    tsConfig: { fileName: "tsconfig.json" },
    enhancedResolveOptions: { extensions: [".ts", ".js", ".mjs", ".cjs"] },
  },
};
