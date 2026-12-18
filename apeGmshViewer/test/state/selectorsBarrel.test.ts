// VR5-m (#3283): the selectors barrel's export set is pinned. A panel imports
// state/selectors.ts and nothing else of the state, so every name the barrel
// exports is one a panel can reach; VR5-k (#3277) hid the helpers only other
// selectors call. Restoring a star export (selectors/internal.ts, or base.ts's
// values) stays green under typecheck, lint and deadcode, so this test reads the
// export set with the TypeScript checker and compares it with BARREL_EXPORTS.
//
// The list may shrink; a name added here is one more name every panel can
// reach, so say in the PR why the panel needs it.

import assert from "node:assert/strict";
import { appendFileSync, cpSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import ts from "typescript";
import { tempDir } from "../tmpdir.ts";

const app = fileURLToPath(new URL("../..", import.meta.url));

// Sorted with the default sort (UTF-16 code units: capitals first).
const BARREL_EXPORTS: readonly string[] = [
  "AEM_STATE_CODE_SWATCHES", "ALL_SOLIDS_HIDDEN", "Activation", "AemCrackSummary", "AemScale", "AemSpringsSummary", "BANNER_BELOW_SCRUBBER_PX", "BeamChain", "BeamChainExtremaPlot", "BeamChainHoverPlot", "BeamChainInputSpan",
  "BeamChainJoint", "BeamChainJointPlot", "BeamChainPlotModel", "BeamChainSpan", "BeamChainSpanPlotModel", "BeamChainStationDotPlot",
  "BeamChainStationPoint", "BeamChainUnknownGapPlot", "BeamDiagramSpan3D", "Box", "BuildBeamChainPlotOptions", "BuildLineDiagram3DOptions",
  "BuildLoads3DOptions", "CMAPS", "CMAP_NAMES", "COMBINATION_ENVELOPES", "COMBINATION_RULES", "CRACK_FACE", "Clim", "ContourView", "CrackField",
  "DeformDraw", "DeformView", "DerivedPlane", "DiagramLabelAnchor", "DifferencePlan", "EMPTY_DRAFT", "ElementComponent", "ElementField",
  "ElementGroupDraw", "ElementRefusal", "EventLedgerEntry", "FieldComponent", "GHOST_OPACITY", "HINGE_COLUMN_NAMES", "HingeChart", "HingeView",
  "HoverNeedleResult", "InspectedBatch", "InspectedGroup", "LINE_DIAGRAM_CMAP_NAMES", "LINE_DIAGRAM_COMPONENT_META", "LINE_DIAGRAM_FIELDS",
  "LINE_DIAGRAM_PREFERRED_COMPONENTS", "LadrunoElementJoin", "LineDiagram3DGeometry", "LineDiagramComponentMeta", "LineDiagramField",
  "LineDiagramFieldName", "LoadPatternCounts", "LoadPatternEntry", "Loads3DGeometry", "LoadsPeaks", "LoadsSummary", "LoadsUnitLabels", "MAGNITUDE",
  "MATERIAL_TEST_ND_MODES", "MATERIAL_TEST_ND_VIEWS", "MAX_ACTIVE_PLANES", "MAX_CMAP_NAME", "MAX_INSPECTED_CHAINS", "MAX_LEVELS", "MAX_STOPS",
  "ModelIndex", "NODE_SIZE_MAX", "NODE_SIZE_MIN", "NO_DATA_RGB", "NO_NODE_TABLE", "NO_SOLID_CELLS", "NodalField", "PLAY_SPEEDS", "ParticleCard", "ParticleCurve", "ParticleScale",
  "PlayClock", "PlaySpeed", "RANGE_MODES", "RangeKind", "RangeOption", "ResultsPairing", "SCRUBBER_TOP_PX", "SIGN_NEG_RGB", "SIGN_POS_RGB",
  "SIGN_ZERO_RGB", "SPOTLIGHT_EVENT_LEDGER", "SearchSummary", "ShellCrackField", "SourceRow", "SpotlightItem", "SpotlightView",
  "Stops", "TERM_KINDS", "Timeline", "UNIT_DISPLAY_OPTIONS", "UNIT_SYSTEMS", "UNIT_SYSTEM_IDS", "Vec3", "VectorField", "ZRecSource", "activationNow",
  "activeAemStage", "activeCount", "aemCracksOf", "aemScaleOf", "aemSpringsOf", "bandOf", "beamLocalAxes", "buildBeamChainPlotModel", "buildBeamChains", "buildLineDiagram3D", "buildLoads3D",
  "buildSelectedBeamChainsFromState", "capStepReadNote", "chainOf", "classifyFieldDimension", "clauseLabel", "cmapLabel",
  "colorForValue", "colourValue", "combinationFieldsOf", "combinationRequestOf", "combinationShownOf", "combinationTableOf", "combineCannotSave", "combineEntryOf",
  "compareMeshOf", "compareUserName", "compareUserPickOf", "compareUserRequestOf", "computeLineDiagramHover", "contourFieldsOf", "contourMeasureOf", "contourView",
  "crackFieldOf", "customCmapId", "customCmapProblem", "cutFaceNote", "declOfH5", "declOfTag", "declTransformVecxz", "defaultFlipSignFor",
  "defaultLineDiagramComponent", "defaultVecxz", "deformNotice", "deformOf", "deformView", "derivedPlaneOf", "differencePlanOf", "draftJudgedOf",
  "draftKeyOf", "draftSourcesOf", "effectiveFlipSign", "elementJoinKey", "elementShownOf", "elementTransformVecxzFromState", "elementVerdictOf", "elementsOfDecl",
  "elementsOwned", "evaluatePatternSeriesFactor", "failureOf", "fallbackNotice", "fixedRangeFrom", "fmtValue", "formatHoverReadout", "gaussNotesOf",
  "gaussUnavailable", "geometryPairing", "hiddenElementsOf", "hingeFocusOf", "hingeHistoryWanted", "hingeJoinOf", "hingeSitesOf",
  "hingeViewOf", "inactiveElements", "indexOf", "initialSearch", "initialSpotlight", "inspected", "inspectedBatchOf", "inspectedGroupsOf",
  "interpolateStationValue", "isBuiltinCmap", "isContourCmap", "isLevels", "joinLadrunoElements", "layerFailureLine", "legendEntryColour", "legendOf", "legendRowDecls", "legendRowHidden",
  "lineDiagramClimOf", "lineDiagramFieldsOf", "lineDiagramKeys", "lineDiagramKeysOf", "loadsColourPalette", "loadsSummaryOf", "loadsUnitsOf",
  "localAxisForComponent", "materialTestAxesOf", "materialTestFormFor", "materialTestOverrideText", "materialTestOverridesOf",
  "materialTestProtocolOf", "materialTestProtocolText", "materialTestSlotsOf", "materialTestStepsOf", "modelSummary", "noticesOf", "offsetRange",
  "orientationOf", "parseColourValue", "parseCustomCmap", "parseSearchText", "particleCardOf", "particleScaleOf", "pathSegments", "pickChainPlotAtS", "pickSummaryOf", "playMove",
  "principalFieldOf", "principalFieldsOf", "projectHoverNeedle", "rampCss", "rampParts", "rangeKindOf", "rangeOptionsOf", "reactionComponentsOf",
  "reactionMomentComponentsOf", "recorderDecls", "referenceLabelOf", "refusalsOf", "requires3dFrame", "resolveFieldUnits", "resultsPairing", "roleLegendOf",
  "runSearchTerms", "sampleCmap", "savedSets", "scaleLabel", "screenExtrusionDirection", "scrubberRow", "searchResultsOf", "selectedElementsOf",
  "setKindOf", "setTargets", "shellCrackFieldOf", "shortValue", "signRampCss", "smartHingeSize", "sourceFailure", "sourceFor", "sourcesHeaderOf",
  "sourcesOf", "spectrumCasesOf", "spotlightViewOf", "springCountOf", "stageCount", "stageIdentity", "stopsOf", "summarizeDrawnBeams",
  "syncLineDiagramDerived", "timelineOf", "userResultPickOf", "userResultRequestOf", "variantRowOf", "vectorComponentOf", "vectorFieldOf",
  "vectorFieldsOf", "warningsOf", "whereLine", "withLevels", "workspaceAsideNotice", "workspaceCannotSave",
];

/** Every name state/selectors.ts exports (values and types), sorted. */
function barrelExports(root: string): string[] {
  const host = { ...ts.sys, onUnRecoverableConfigFileDiagnostic: (d: ts.Diagnostic) => assert.fail(ts.flattenDiagnosticMessageText(d.messageText, "\n")) };
  const config = ts.getParsedCommandLineOfConfigFile(join(root, "tsconfig.json"), {}, host);
  assert.ok(config, "tsconfig.json parses");
  const file = join(root, "src", "state", "selectors.ts");
  const program = ts.createProgram([file], config.options);
  const source = program.getSourceFile(file);
  assert.ok(source, file);
  const checker = program.getTypeChecker();
  const module = checker.getSymbolAtLocation(source);
  assert.ok(module, "state/selectors.ts is a module");
  return checker.getExportsOfModule(module).map((s) => s.name).sort();
}

function diff(actual: string[]): { added: string[]; removed: string[] } {
  const pinned = new Set(BARREL_EXPORTS);
  const now = new Set(actual);
  return { added: actual.filter((n) => !pinned.has(n)), removed: BARREL_EXPORTS.filter((n) => !now.has(n)) };
}

test("the selectors barrel exports exactly the pinned names (VR5-m, #3283)", () => {
  assert.deepEqual(BARREL_EXPORTS, [...BARREL_EXPORTS].sort(), "BARREL_EXPORTS is sorted");
  assert.equal(new Set(BARREL_EXPORTS).size, BARREL_EXPORTS.length, "BARREL_EXPORTS has no duplicate");
  assert.deepEqual(diff(barrelExports(app)), { added: [], removed: [] });
});

test("restoring a star export of selectors/internal.ts changes the export set, so the pin fails (VR5-m, #3283)", () => {
  const dir = tempDir("agv-barrel-");
  cpSync(join(app, "src"), join(dir, "src"), { recursive: true });
  cpSync(join(app, "tsconfig.json"), join(dir, "tsconfig.json"));
  // appendFileSync creates internal.ts on a tree that predates VR5-k (#3277).
  appendFileSync(join(dir, "src", "state", "selectors", "internal.ts"), "\nexport const plantedInternal = 1;\nexport type PlantedInternal = number;\n");
  appendFileSync(join(dir, "src", "state", "selectors.ts"), '\nexport * from "./selectors/internal.ts";\n');
  const { added, removed } = diff(barrelExports(dir));
  assert.ok(added.includes("plantedInternal") && added.includes("PlantedInternal"), `a value and a type both show: ${added.join(", ")}`);
  assert.deepEqual(removed, []);
});
