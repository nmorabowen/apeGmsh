// The store's root state: one field per slice (types/<slice>.ts), plus the
// fields no single slice owns. src/state/types.ts re-exports it.

import type { Definitions, NeutralLoads, SequenceZone } from "../../model/types.ts";
import type { ThemeMode } from "../../theme/tokens.ts";
import type { ToolsState } from "./tools.ts";
import type { JobsState } from "./jobs.ts";
import type { AemState } from "./aem.ts";
import type { BuildingState } from "./building.ts";
import type { CameraState } from "./camera.ts";
import type { ClipState } from "./clip.ts";
import type { ContourState } from "./contour.ts";
import type { DeformState } from "./deform.ts";
import type { LineDiagramState } from "./lineDiagram.ts";
import type { ArtifactInfo, ArtifactKind, BlockInfo, Decl, DeclPath, GeometryInfo, LayerFailure, Lineage, MemoryStatus, MeshInfo, PhaseKey, Pick, ProvenanceEntry, SelectionState, SelectionStep, SpatialNdm, StageElements, UnitSystemId } from "./model.ts";
import type { BugState } from "./bug.ts";
import type { MaterialTestState } from "./materialTest.ts";
import type { OffersState } from "./offers.ts";
import type { CracksState, HingesState, LoadsState, PrincipalState, ReactionsState, SpringsState, SupportsState, VectorsState } from "./overlays.ts";
import type { ResultStepStatus, ResultsInfo, ResultsReference } from "./results.ts";
import type { CombinationRead, UserFileState, UserResultRead } from "./user.ts";
import type { VariantsState } from "./variants.ts";
import type { Visibility } from "./visibility.ts";
import type { Layout, SearchState, SpotlightState } from "./windows.ts";
import type { WorkspaceState } from "./workspace.ts";

/** One particle field as the points layer offers it (ADR 0134 D5): spelled as the file spells it. */
export interface ParticleFieldInfo {
  name: string;
  displayName: string;
  components: string[];
  /** the field's DIMENSION ("" dimensionless or absent); POSITION's is the stage's length unit */
  dimension: string;
}

/**
 * One particle stage as the store keeps it: metadata only, plain arrays. A `.ladruno`
 * particle stage (reader/ladrunoParticles.ts), or the seeded set (reader/particleSet.ts)
 * as one stage of one output.
 */
export interface ParticleStageInfo {
  /** the `.ladruno` stage id (`stage_<i>`), or `set` for the seeded set */
  id: string;
  /** what the notice names it by: the stage group, or the set's file name */
  name: string;
  ndm: 2 | 3;
  units: { length: string; force: string; time: string; system: string };
  /** `basis`: the reader's `ParticleBasis` (C2_BASES), spelled out: importing it would close an import cycle */
  grid: { origin: number[]; cellSize: number[]; numCells: number[]; basis: "gimp" | "linear" | "bspline2" | "bspline3" };
  bodies: { id: number; name: string }[];
  nOutputs: number;
  /** (nOutputs,) the Domain commit tag of each output (the set: [0]) */
  steps: number[];
  /** (nOutputs,) the Domain time (the set: [0]) */
  time: number[];
  /** (nOutputs,) how many particles each output holds */
  counts: number[];
  fields: ParticleFieldInfo[];
  /** fields the reader refused, by name, with why: never offered */
  refusedFields: { field: string; reason: string }[];
  /** what the crash rule dropped, or null */
  torn: string | null;
}

/** The particle frame the effects last pushed to the viewport (the arrays never enter the store). */
export interface ParticleFrameInfo {
  /** the particle-frame job's key for the request this reports (effects/particles.ts, ADR 0145 D5); the job's status slot */
  key?: string;
  stage: number;
  output: number;
  status: "loading" | "ready" | "failed";
  error: string | null;
  /** particles drawn */
  count: number;
  /** of them, how many have no value for the colour (NaN): drawn in the no-value colour */
  noValue: number;
  /** the finite range of the colour component over this output, or null (no colour, or no finite value) */
  range: { min: number; max: number } | null;
}

/**
 * ADR 0134 D5: the particles the points layer draws. `source` says where they come
 * from: the open `.ladruno`'s particle stages (`results`), or the set's seeded
 * `<stem>.particles.h5` (`set`, shown before a run and when a set holds nothing else).
 */
export interface ParticlesState {
  source: "results" | "set";
  path: string;
  status: "loading" | "ready" | "failed";
  error: string | null;
  stages: ParticleStageInfo[];
  /** particle stages refused, by group, with why (the notice names them) */
  unread: { stage: string; reason: string }[];
  /** index into `stages` */
  stage: number;
  /** the output shown, 0 .. nOutputs - 1 of the stage */
  output: number;
  /** the field and component the points are coloured by; null: one plain colour */
  colour: { field: string; component: number } | null;
  /** the grid drawn as a wire box */
  grid: boolean;
  on: boolean;
  frame: ParticleFrameInfo | null;
  /** colour every particle by its body (the registry's BODY_ID) instead of by `colour` */
  byBody: boolean;
  /** body ids not drawn (and not pickable) */
  hidden: number[];
  /** the particles picked, by id, in pick order (at most state/particlePick.ts PARTICLE_PICK_MAX) */
  picked: number[];
  /** what the history chart plots; null: the colour's field and component */
  history: { field: string; component: number } | null;
  /** the history is plotted as the change from each particle's first output (POSITION becomes displacement) */
  relative: boolean;
  /** the picked particles at the output shown, as main read them (body, every field's values); null until read */
  pickInfo: ParticlePickInfo | null;
  /** the history of `history` at the picked particles, as main read it; null until read */
  historyData: ParticleHistoryData | null;
}

/** The picked particles at one output (main's `particles:pick`). */
export interface ParticlePickInfo {
  /** the pick job's key for the request this reports (effects/particles.ts, ADR 0145 D5) */
  key?: string;
  stage: number;
  output: number;
  ids: number[];
  status: "loading" | "ready" | "failed";
  error: string | null;
  /** one per picked id, in `ids` order; `present: false` where the particle is absent from that output */
  rows: { id: number; body: number; present: boolean; fields: Record<string, number[]> }[];
}

/** One field's history at the picked particles (main's `particles:history`): `values[i]` is (nOutputs * nComp) for `ids[i]`, NaN where absent. */
export interface ParticleHistoryData {
  /** the history job's key for the request this reports (effects/particles.ts, ADR 0145 D5) */
  key?: string;
  stage: number;
  field: string;
  ids: number[];
  status: "loading" | "ready" | "failed";
  error: string | null;
  nComp: number;
  values: number[][];
}

export interface State {
  artifacts: Record<ArtifactKind, ArtifactInfo | null>;
  /** keyed by declaration path; a null-prototype record, so no path collides with `Object.prototype` */
  decls: Record<DeclPath, Decl>;
  /** user names (/opensees/names, /labels, /physical_groups) to the declarations that carry them; null-prototype */
  names: Record<string, DeclPath[]>;
  /** the neutral-zone element blocks, in file order (`ElementFacts.cell.block` indexes it) */
  blocks: BlockInfo[];
  mesh: MeshInfo | null;
  phase: { axis: PhaseKey[]; at: PhaseKey | null };
  selection: SelectionState;
  /** ADR 0138 D6: the selection's own undo, edits oldest first; a new edit clears `future`. A model load or close empties both. */
  selectionUndo: { past: SelectionStep[]; future: SelectionStep[] };
  hover: Pick | DeclPath | null;
  visibility: Visibility;
  /** The node markers, apart from `visibility`: what watches that (the hidden set, the banner) need not wake for a size. */
  nodes: {
    on: boolean;
    /** in pixels; null until the effects choose one (state/nodes.ts `smartNodeSize`) */
    size: number | null;
    /** true while the size is the chosen one, false once the user sets it */
    auto: boolean;
  };
  /** The Gauss point and beam station markers (state/gaussPoints.ts), with the same size rules as the nodes. */
  gaussPoints: {
    on: boolean;
    size: number | null;
    auto: boolean;
    /** what the viewport placed on the stage `stage` (its id), and what it could not place */
    measured: { stage: string; count: number; refused: { reason: string; elements: number }[]; notes: string[] } | null;
  };
  inspector: { pinned: DeclPath[] };
  windows: Layout;
  /** reserved for the D3 ADR; always empty */
  overrides: Record<DeclPath, never>;
  /** the geometry sibling as read; drawn only when it pairs with the model (selectors.geometryPairing) */
  geometry: GeometryInfo | null;
  /** the model file's /provenance records in capture order; [] when it has none (selectors.sourcesOf lists them) */
  provenance: ProvenanceEntry[];
  /** the records carry `records/origin` (1.1.0 on); false when they do not, so none is marked synthesised */
  provenanceOrigin: boolean;
  /**
   * go-to-source: the latest request (the effects act on a new `seq`) and the
   * latest answer. `seq` counts requests for the whole session and is never
   * reset (a model re-read clears `request` and `last`, not the count), so a
   * request after a re-read can never reuse a seq the effects already saw.
   */
  source: {
    seq: number;
    request: { decl: DeclPath; seq: number } | null;
    last: { decl: DeclPath; ok: boolean; reason: string | null } | null;
  };
  /** view requests: `frameSeq` counts `frameSelection` events; the frame effect acts on each change */
  view: { frameSeq: number };
  /** ADR 0135: the material tester's run */
  materialTest: MaterialTestState;
  /** the model's definition data (decls, decl_params, analysis, series, patterns, recorders, stages); null with no model or no /opensees */
  definitions: Definitions | null;
  /** the model's neutral `/loads/{nodal,element,sp}/{case}` tables; null when the file has none */
  neutralLoads: NeutralLoads | null;
  /** the model's root /sequence zone; `absent` when the file has none (or no model is loaded) */
  sequence: SequenceZone;
  /** ADR 0143: the model's `/building` registration, its families and stories; `absent` when the file has none (or no model is loaded) */
  building: BuildingState;
  /**
   * The selected stage: a row index into `/sequence/stages` (0-based, file
   * order), or null. A selection of its own, not a phase: the phase axis is
   * what the viewport draws (D7), and a stage is not drawable yet. A re-read
   * of the same file keeps it only while that row still names the same stage
   * (selectors.stageIdentity); any other load clears it.
   */
  stage: number | null;
  /** the model's `/meta/lineage`; null with no model, or a model file without one */
  lineage: Lineage | null;
  /** the element tags of the model's `/sequence` element change rows (state/activation.ts reads them) */
  stageElements: StageElements;
  /** the results artifact's metadata (V4b); null until a results file is read. Paired with the model by selectors.resultsPairing */
  results: ResultsInfo | null;
  /** the results step the deformed shape and the contours are relative to; null: the values as stored */
  reference: ResultsReference | null;
  /** the fetch of the current results step; null when the phase is not a results step */
  resultStep: ResultStepStatus | null;
  /** ADR 0130: the set's `.user.h5` (the phase bar's Spectra and User Combinations, the User Results group); null when the set has none */
  user: UserFileState | null;
  /** VU7b-2: the read of the User Combination shown, for the quantity picked; null off a combination, and after the user file is read again */
  combination: CombinationRead | null;
  /** VU16: the read of the user result picked (`contour.source` `user`); null with none, and after the user file is read again */
  userResult: UserResultRead | null;
  /** VU10 (ADR 0132 D9): the study's variants, the compare set and the difference; it lasts across the window set's loads */
  variants: VariantsState;
  /** VU9a (ADR 0132): the window set's `<stem>.workspace.h5` as main read it, the pick kind, and the save in flight */
  workspace: WorkspaceState;
  /** V4c1: the nodal contour (shown when `visibility.colourBy` is `contour`) */
  contour: ContourState;
  /** V4d: the model's spatial dimension (`/meta/ndm`), or why it is not known */
  ndm: SpatialNdm;
  /** the loaded model's declared consistent unit system (`/meta/@units`), or null when undeclared */
  units: UnitSystemId | null;
  /** V4d: the deformed shape */
  deform: DeformState;
  /** V4e1: the section planes */
  clip: ClipState;
  /** 1-D beam line diagram state */
  lineDiagram: LineDiagramState;
  /** 3-D structural loading and prescribed-SP visualization state */
  loads: LoadsState;
  reactions: ReactionsState;
  principal: PrincipalState;
  /** the Cracks card: smeared-crack discs at the Gauss points */
  cracks: CracksState;
  vectors: VectorsState;
  springs: SpringsState;
  hinges: HingesState;
  supports: SupportsState;
  /** Spotlight (`Ctrl+K`) command and search palette */
  spotlight: SpotlightState;
  /** Search window query builder and text filter */
  search: SearchState;
  /** VA1 (ADR 0128 D1): the camera the viewport shows, and the latest request to move it */
  camera: CameraState;
  /** VA1: the theme of the page and the viewport (an effect applies it with theme/tokens.ts `applyTheme`) */
  theme: ThemeMode;
  /** VA5 (ADR 0128 D5): the views agents offered, and the way back from one the human applied */
  offers: OffersState;
  /** ADR 0134 D5: the particles the points layer draws; null when the set has none */
  particles: ParticlesState | null;
  /** ADR 0145 S9h: the open set's `<stem>.particles.h5`, which the particle index reads when its results hold no particle stage; null when it has none */
  particleSet: string | null;
  /** ADR 0142 D5: the AEM blocks/interfaces layer; null when the set has none */
  aem: AemState | null;
  /** ADR 0137 D4 (#3057): the last memory reading for a model load, or null (view mode only) */
  memory: MemoryStatus | null;
  /** #3471: the layers not drawn because drawing them threw, and why */
  layerFailures: readonly LayerFailure[];
  /** ADR 0137 H1: the tool windows the model window shows the status of */
  tools: ToolsState;
  /** the step bar's playback is running (a tool's context carries it, ADR 0137 D10) */
  playing: boolean;
  /** ADR 0145 D5: each async job's key and status (src/effects/job.ts); the values stay in the jobs */
  jobs: JobsState;
  /** ADR 0145 Amendment 1: "Save this bug"; null where the window saves none */
  bug: BugState;
}
