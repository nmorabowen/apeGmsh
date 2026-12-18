// Selectors: pure reads of the state that panels and the viewport render
// from. A panel imports this module and store.ts, nothing else of the app.

import { type BeamChain, type BeamChainInputSpan, type BeamChainJoint, type BeamChainSpan, type BeamChainStationPoint, type BeamDiagramSpan3D, type BuildLineDiagram3DOptions, type DiagramLabelAnchor, type HoverNeedleResult, LINE_DIAGRAM_CMAP_NAMES, LINE_DIAGRAM_COMPONENT_META, LINE_DIAGRAM_FIELDS, LINE_DIAGRAM_PREFERRED_COMPONENTS, type LadrunoElementJoin, type LineDiagram3DGeometry, type LineDiagramComponentMeta, type LineDiagramField, type LineDiagramFieldName, SIGN_NEG_RGB, SIGN_POS_RGB, SIGN_ZERO_RGB, type ZRecSource, beamLocalAxes, buildBeamChains, buildLineDiagram3D, buildSelectedBeamChainsFromState, colorForValue, declTransformVecxz, defaultFlipSignFor, defaultLineDiagramComponent, defaultVecxz, effectiveFlipSign, elementTransformVecxzFromState, interpolateStationValue, joinLadrunoElements, lineDiagramClimOf, lineDiagramFieldsOf, lineDiagramKeys, lineDiagramKeysOf, localAxisForComponent, projectHoverNeedle, requires3dFrame, screenExtrusionDirection, signRampCss } from "./lineDiagram.ts";
import { type EventLedgerEntry, SPOTLIGHT_EVENT_LEDGER, type SpotlightItem, type SpotlightView, initialSearch, initialSpotlight } from "./spotlight.ts";
import { type ModelIndex, type SearchSummary, clauseLabel, elementsOfDecl, hiddenElementsOf, indexOf, parseSearchText, runSearchTerms, searchResultsOf, selectedElementsOf } from "./search.ts";

export * from "./selectors/inspector.ts";
export * from "./selectors/notices.ts";
// VR5-k (#3277): base.ts's types only; selectors/internal.ts is not re-exported at all.
export type { ContourView, ElementGroupDraw, ElementRefusal } from "./selectors/base.ts";
export * from "./selectors/contour.ts";
export * from "./selectors/deform.ts";
export * from "./selectors/timeline.ts";
export * from "./selectors/sources.ts";
export * from "./selectors/combination.ts";
export * from "./selectors/variants.ts";
export * from "./selectors/hinges.ts";


// ADR 0143 S3: the Building card's where-you-are line (panels/building.ts).
export { whereLine } from "./buildingView.ts";

// ADR 0134 D5 (owner D7 on #2992): the particles' colour scale, which panels/particleScale.ts draws.
export { PLAY_SPEEDS, playMove, type PlayClock, type PlaySpeed } from "./playback.ts";
export { particleScaleOf, type ParticleScale } from "./results.ts";
// ADR 0134 Amendment 5: the Particles card (panels/particles.ts): pick, history, colour and filter by body.
export { colourValue, parseColourValue, particleCardOf, type ParticleCard, type ParticleCurve } from "./particleCard.ts";
export { AEM_STATE_CODE_SWATCHES, activeAemStage, aemCracksOf, aemScaleOf, aemSpringsOf, type AemCrackSummary, type AemScale, type AemSpringsSummary } from "./aem.ts";
export type { CrackField } from "./cracks.ts";
export type { ShellCrackField } from "./shellCracks.ts";
export { CRACK_FACE } from "../theme/tokens.ts";
export type { Clim, ElementComponent, ElementField, FieldComponent, NodalField } from "./contour.ts";
export { GHOST_OPACITY, scaleLabel } from "./deform.ts";
export { bandOf, cmapLabel, CMAP_NAMES, CMAPS, customCmapId, customCmapProblem, fmtValue, isBuiltinCmap, isContourCmap, isLevels, MAGNITUDE, MAX_CMAP_NAME, MAX_LEVELS, MAX_STOPS, NO_DATA_RGB, parseCustomCmap, rampCss, rampParts, RANGE_MODES, sampleCmap, stopsOf, withLevels, type Stops } from "./contour.ts";
// VF2-d (#2956): the one range rule the legend's scale and the command palette both offer.
export { rangeKindOf, rangeOptionsOf, type RangeKind, type RangeOption } from "./contour.ts";
export { referenceLabelOf } from "./reference.ts";
export { NODE_SIZE_MAX, NODE_SIZE_MIN } from "./nodes.ts";
export { gaussNotesOf, gaussUnavailable } from "./gaussNotes.ts";
export { legendEntryColour } from "./palette.ts";
export { classifyFieldDimension, resolveFieldUnits, UNIT_DISPLAY_OPTIONS, UNIT_SYSTEM_IDS, UNIT_SYSTEMS } from "./units.ts";
export {
  beamLocalAxes,
  buildBeamChains,
  buildLineDiagram3D,
  buildSelectedBeamChainsFromState,
  colorForValue,
  declTransformVecxz,
  defaultFlipSignFor,
  defaultLineDiagramComponent,
  defaultVecxz,
  effectiveFlipSign,
  elementTransformVecxzFromState,
  interpolateStationValue,
  joinLadrunoElements,
  LINE_DIAGRAM_CMAP_NAMES,
  LINE_DIAGRAM_COMPONENT_META,
  LINE_DIAGRAM_FIELDS,
  LINE_DIAGRAM_PREFERRED_COMPONENTS,
  lineDiagramClimOf,
  lineDiagramFieldsOf,
  lineDiagramKeys,
  lineDiagramKeysOf,
  localAxisForComponent,
  projectHoverNeedle,
  requires3dFrame,
  screenExtrusionDirection,
  SIGN_NEG_RGB,
  SIGN_POS_RGB,
  SIGN_ZERO_RGB,
  signRampCss,
  type BeamChain,
  type BeamChainInputSpan,
  type BeamChainJoint,
  type BeamChainSpan,
  type BeamChainStationPoint,
  type BeamDiagramSpan3D,
  type BuildLineDiagram3DOptions,
  type DiagramLabelAnchor,
  type HoverNeedleResult,
  type LadrunoElementJoin,
  type LineDiagram3DGeometry,
  type LineDiagramComponentMeta,
  type LineDiagramField,
  type LineDiagramFieldName,
  type ZRecSource,
};
export {
  buildBeamChainPlotModel,
  computeLineDiagramHover,
  formatHoverReadout,
  pickChainPlotAtS,
  summarizeDrawnBeams,
  syncLineDiagramDerived,
  type BeamChainExtremaPlot,
  type BeamChainHoverPlot,
  type BeamChainJointPlot,
  type BeamChainPlotModel,
  type BeamChainSpanPlotModel,
  type BeamChainStationDotPlot,
  type BeamChainUnknownGapPlot,
  type BuildBeamChainPlotOptions,
} from "./lineDiagramChainSvg.ts";
// VR1-c (#3162): these live in state/activation.ts, so state/loads.ts reads the same ones; panels keep importing them from here.
export { activationNow, inactiveElements, resultsPairing } from "./activation.ts";
export type { Activation } from "./activation.ts";
export { MATERIAL_TEST_ND_MODES, MATERIAL_TEST_ND_VIEWS, materialTestAxesOf, materialTestFormFor, materialTestOverridesOf, materialTestOverrideText, materialTestProtocolOf, materialTestProtocolText, materialTestStepsOf } from "./materialTestForm.ts";
export type { ResultsPairing } from "./results.ts";
export {
  buildLoads3D,
  evaluatePatternSeriesFactor,
  loadsColourPalette,
  loadsSummaryOf,
  loadsUnitsOf,
  reactionComponentsOf,
  reactionMomentComponentsOf,
  type BuildLoads3DOptions,
  type LoadPatternCounts,
  type LoadPatternEntry,
  type Loads3DGeometry,
  type LoadsPeaks,
  type LoadsSummary,
  type LoadsUnitLabels,
} from "./loads.ts";
export { springCountOf } from "./springs.ts";
export { HINGE_COLUMN_NAMES, hingeSitesOf, smartHingeSize } from "./hinges.ts";
// VU9a (ADR 0132): what the sets panel reads of the workspace slice.
export { pickSummaryOf, savedSets, setKindOf, setTargets } from "./workspace.ts";
export { cannotSave as workspaceCannotSave } from "./reduce/workspace.ts";
export { vectorComponentOf, vectorFieldOf, vectorFieldsOf, type VectorField } from "./vectors.ts";
export {
  clauseLabel,
  elementsOfDecl,
  hiddenElementsOf,
  indexOf,
  initialSearch,
  initialSpotlight,
  parseSearchText,
  runSearchTerms,
  searchResultsOf,
  selectedElementsOf,
  SPOTLIGHT_EVENT_LEDGER,
  type EventLedgerEntry,
  type ModelIndex,
  type SearchSummary,
  type SpotlightItem,
  type SpotlightView,
};
export { declOfTag, elementsOwned } from "./declTags.ts";
export { materialTestSlotsOf } from "./materialTest.ts";
// -- V4e1: section planes (ADR 0083 Part 1) --------------------------------------

export { activeCount, MAX_ACTIVE_PLANES, offsetRange, orientationOf } from "./clip.ts";
export type { Box, Vec3 } from "./clip.ts";
/** VU9b: what the authoring panel offers (schema/combinations.ts: the rules, the envelopes and the term kinds A3 names). */
export { RULES as COMBINATION_RULES, ENVELOPES as COMBINATION_ENVELOPES, KINDS as TERM_KINDS } from "../schema/combinations.ts";
