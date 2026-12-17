// The in-memory form of one model.h5, as the reader builds it.
//
// Every value here was read from the file. Nothing is derived with
// apeGmsh semantics: the reader copies datasets and attributes, and the
// chain resolver (src/chain) records where each link came from.

/** One `/elements/{alias}` block of the neutral zone. */
export interface ElementBlock {
  alias: string;
  /** gmsh element-type code (`code` attr). */
  code: number;
  dim: number;
  /** nodes per element (`npe` attr). */
  npe: number;
  /**
   * The `gmsh_name` attr: gmsh's type name, or the OpenSees class of a
   * file-coded (`code = -class_tag`) block. Null when the file has none; a
   * file-coded block without it is not drawn (mesh/fileCoded.ts). Optional
   * so a block built in code without one reads as null.
   */
  gmshName?: string | null;
  ids: Float64Array;
  /** row-major (ids.length, npe) node tags. */
  connectivity: Float64Array;
}

/** One element-side physical group (or label) entry. */
export interface Group {
  name: string;
  dim: number;
  tag: number;
  /** HDF5 path of the group entry. */
  path: string;
  elementIds: Float64Array;
}

/** A positional parameter: a number, or a string token (flag or name). */
export type Param = number | string;

/** `/opensees/{materials,sections,transforms,beam_integration}/...` member. */
export interface OpsObject {
  family: OpsFamily;
  /** HDF5 path of the group, e.g. `/opensees/sections/Fiber_1`. */
  path: string;
  /** HDF5 group name (the writer names it `{type}_{tag}`). */
  groupName: string;
  type: string;
  tag: number;
  /** `params` merged with `params_str` (a string slot wins). */
  params: Param[];
  /** Every other scalar or array attribute, verbatim. */
  attrs: Record<string, Param | Param[]>;
  /** Compound datasets under the group (patches, fibers, layers, ...). */
  tables: Record<string, Table>;
}

export type OpsFamily =
  | "uniaxialMaterial"
  | "nDMaterial"
  | "section"
  | "geomTransf"
  | "beamIntegration";

/** A compound dataset as named columns of rows. */
export interface Table {
  path: string;
  columns: string[];
  rows: unknown[][];
}

/** `/opensees/element_meta/{type}`: per-type OpenSees element rows. */
export interface ElementMeta {
  type: string;
  path: string;
  /** OpenSees element tags. */
  ids: Float64Array;
  /** FEM element ids; -1 for elements emitted outside a mesh fan-out. */
  femEids: Float64Array;
  /** Per-row positional args after the connectivity prefix. */
  args: Param[][];
  /** Present when some rows have no neutral-zone cell (node-pair, truss rebar). */
  inlineConnectivity: number[][] | null;
}

/** One `/opensees/names` alias row. */
export interface NameAlias {
  name: string;
  kind: string;
  tag: number;
}

/**
 * 2-D cross-section boundary loops in OpenSees `(y_local, z_local)`:
 * `loops[0]` is the exterior boundary (CCW in `(y, z)`) and `loops[1..]` are
 * interior holes (CW in `(y, z)`). Plain JSON only so it can live on `Decl`.
 */
export interface SectionProfile {
  readonly loops: readonly (readonly (readonly [number, number])[])[];
  readonly axisymmetric?: boolean;
  readonly source: "computed" | "patches" | "parametric" | "elastic";
}

export interface OpenSeesZone {
  version: string;
  objects: OpsObject[];
  elementMeta: ElementMeta[];
  names: NameAlias[];
  /** the model-definition data: declarations, analysis, series, patterns, recorders, stages */
  definitions: Definitions;
  /** Optional `/opensees/computed_sections` `outline_yz` boundary loops keyed by section tag. */
  computedOutlines?: Readonly<Record<number, readonly (readonly (readonly [number, number])[])[]>>;
  /** Optional `/opensees/geometry_nodes` (opensees 2.41.0): the mesh nodes the deck does not declare. */
  geometryNodes?: GeometryNodes;
}

/**
 * `/opensees/geometry_nodes` (opensees 2.41.0, h5-schema.md): mesh nodes that
 * carry geometry or load but are no OpenSees node (the interior of a load-only
 * `LadrunoMembrane(pg=...)` slab), so no recorder holds a result for them.
 */
export interface GeometryNodes {
  /** the geometry nodes, in broker node order */
  tags: Float64Array;
  /** per node, the index into `diaphragms` whose plane holds it, or -1 */
  diaphragm: Float64Array;
  /** each rigid diaphragm: its master, the axis normal to its plane (1|2|3), and its nodes (the master then its slaves) */
  diaphragms: readonly { master: number; perp: 1 | 2 | 3; nodes: Float64Array }[];
}

/**
 * A JSON value of `/opensees/decl_params/params` (h5-schema.md, 2.26.0): a
 * plain JSON value, or one of the three tagged objects, `{"$decl": key}` (a
 * reference to another declaration, by its `/opensees/decls` key),
 * `{"$struct": class, "fields": {...}}` (a value dataclass) or
 * `{"$opaque": class}`. The reader checks every tag and every `$decl` key.
 */
export type DeclValue = null | boolean | number | string | DeclValue[] | { [field: string]: DeclValue };

/** One owner's row of `/opensees/decl_params`: a declaration's parameters by field name. */
export interface DeclParams {
  /** the row in `/opensees/decl_params` */
  row: number;
  /** the primitive class (`Steel01`, `Fiber`, `FixRecord`, ...) */
  type: string;
  /** field name -> value, in the writer's field order */
  params: Record<string, DeclValue>;
  /** the argv slot names of the declaration's store row; null when the archive names none (`""`) */
  paramsNames: string[] | null;
  /** the GeomTransf / BeamIntegration / Section declaration keys the fields reference, in field order */
  refs: { transf: string[]; integration: string[]; section: string[] };
}

/** One `/opensees/decls` row (opensees 2.25.0): a user declaration of the bridge. */
export interface DeclRecord {
  /** the row in `/opensees/decls`; `tags/decl`, `rows/*` and `decl_params/decl` index it */
  row: number;
  /** `opensees/<family>/<name|#k>`, or a synthesised `<verb>:<owner>[/<role>]` key */
  key: string;
  /** the allocator kind (`uniaxialMaterial`, `pattern`, `recorder`, ...) or the tagless verb (`fix`, `mass`) */
  family: string;
  /** the user's `name=`; "" when unnamed */
  name: string;
  /** an object apeGmsh synthesised inside a user verb */
  synth: boolean;
  /** its `/opensees/decl_params` rows, one per owner in call order; [] when the file has no decl_params (opensees < 2.26) */
  params: DeclParams[];
}

/** A run of tags of one allocator kind that one declaration owns (`/opensees/decls/tags`). */
export interface DeclTagRun {
  kind: string;
  first: number;
  count: number;
  /** the `/opensees/decls` row */
  decl: number;
}

/** `/opensees/decls` and `/opensees/decl_params`, joined. */
export interface DeclTable {
  /** `/opensees/decl_params` is in the file (opensees 2.26.0) */
  hasParams: boolean;
  records: DeclRecord[];
  tags: DeclTagRun[];
  /**
   * `rows/<store>`: one declaration row per record of a tagless store, keyed
   * by the store's path under `rows/` (`bcs/fix`, `recorders`,
   * `stages/stage_000/bcs/fix`, ...).
   */
  rows: Record<string, number[]>;
  /**
   * `/opensees/decls@program_decl` (opensees 2.31.0): "complete" when the
   * program's hashed `decl` column records each call's declaration, "absent"
   * when it does not; a file below 2.31.0 has no marker and reads as
   * "absent" (h5-schema.md). Another value is kept verbatim (a non-string as
   * its JSON) and names no era. Read only for the results pairing (V4h).
   */
  programDecl?: string;
}

/**
 * `/opensees/program` (opensees 2.23.0) reduced to what the results pairing
 * reads (#2189): each side-channel verb (state/results.ts
 * `SIDE_CHANNEL_DECL_VERBS`) the program calls, `true` when one of its runs
 * carries a declaration (`decl >= 0`), `false` when every run is `-1`. No
 * other method is a key; `{}` is a program that calls none. Read only for
 * the results pairing (state/results.ts `sideChannelProof`).
 */
export type ProgramDecls = Readonly<Record<string, boolean>>;

/**
 * A member of `/opensees/{time_series,patterns,recorders}` or of a stage's
 * `patterns/` or `recorders/`: its attributes verbatim and its datasets as
 * tables. `tag` is null for a recorder (recorders carry none).
 */
export interface DefObject {
  path: string;
  groupName: string;
  type: string;
  tag: number | null;
  /** `params` merged with `params_str` (a string slot wins) */
  params: Param[];
  /** every other attribute, verbatim */
  attrs: Record<string, Param | Param[]>;
  tables: Record<string, Table>;
}

/** `/opensees/analysis` or a stage's `analysis/`: the chain tokens and their `*_args`, verbatim. */
export interface AnalysisDef {
  path: string;
  attrs: Record<string, Param | Param[]>;
}

/** The fix and mass records of `/opensees/bcs` or of a stage's `bcs/`. */
export interface BcsDef {
  fix: Table | null;
  mass: Table | null;
}

/** One `/opensees/stages/stage_NNN` group. */
export interface StageDef {
  /** NNN, the stage's ordinal */
  index: number;
  path: string;
  /** the `name` attribute */
  name: string;
  /** every attribute verbatim (`analyze_steps`, `analyze_dt`, `set_time`, `domain_change`, ...) */
  attrs: Record<string, Param | Param[]>;
  analysis: AnalysisDef | null;
  patterns: DefObject[];
  recorders: DefObject[];
  bcs: BcsDef;
  /** the stage's other children (h5-schema.md, opensees 2.18.0), by name, not interpreted here */
  other: string[];
  /** optional `/opensees/stages/stage_NNN/remove_sp` (n, 2) table of `[nodeTag, dof]` pairs */
  removeSp?: Table | null;
}

/** Neutral-zone `/loads/{nodal,element,sp}/{case}` tables keyed by kind and case name. */
export interface NeutralLoads {
  nodal: Record<string, Table>;
  element: Record<string, Table>;
  sp: Record<string, Table>;
  /** Optional node-side `/physical_groups/node_side/<name>/node_ids` and `/labels/node_side/<name>/node_ids` for `pg` target resolution. */
  nodeGroups?: Record<string, number[]>;
}

/** The model-definition data of the opensees zone. */
export interface Definitions {
  /** null when the file has no `/opensees/decls` (opensees < 2.25) */
  decls: DeclTable | null;
  /** null when the file has no global `/opensees/analysis` (a staged file carries one per stage) */
  analysis: AnalysisDef | null;
  timeSeries: DefObject[];
  patterns: DefObject[];
  recorders: DefObject[];
  bcs: BcsDef;
  /** `/opensees/stages/stage_NNN` in ordinal order; [] for an unstaged file */
  stages: StageDef[];
  /** `/opensees/constraints/embeddedRebar` (opensees 2.29.0), read for the bond material each tie names; null when the file has no such group */
  embeddedRebar: EmbeddedRebarTies | null;
  /** `/opensees/program`'s side-channel calls and their declaration proof (#2189); null when the decls marker is not "complete", the file has no program, or a warning says why it was not read */
  program: ProgramDecls | null;
}

/**
 * The `g.reinforce` LadrunoEmbeddedRebar ties of `/opensees/constraints/
 * embeddedRebar` (V4m, #1846), reduced to the bond material each names. A tie
 * is not an element and has no declaration row, so this is the only place the
 * materials window learns of it. The bond tag is read from the tie's `args`
 * (the interpreted tier; reader/read.ts `tieBonds` says how).
 */
export interface EmbeddedRebarTies {
  path: string;
  /** the tie rows in the group; null when `arg_offsets` cannot say */
  count: number | null;
  /** ties that name exactly one integer bond tag (`-bond <tag>`): the tag and how many ties name it, ascending by tag */
  bond: { tag: number; ties: number }[];
  /** ties with no `-bond` token (the `-perfect` axial law): they name no material */
  unbonded: number;
  /** ties whose bond material cannot be read, by reason; `ties` is null when the count itself is unknown. [] when every tie was read */
  unresolved: { why: string; ties: number | null }[];
}

/**
 * The root `/sequence` zone (ADR 0112 D2(b), V3a; `/meta/sequence_schema_version`):
 * a flat `stages` table and a flat `changes` table derived from the archive.
 * `absent` is the typed "not in this file" state, never an error; a version
 * the app does not read is `refused`, and the model opens without it.
 */
export type SequenceZone =
  | { status: "absent" }
  | { status: "ready"; version: string; attrs: Record<string, Param | Param[]>; stages: Table; changes: Table }
  | { status: "refused"; version: string; accepted: string; newer: boolean; reason: string };

/**
 * Why a `/building` zone is refused: Python's `_kernel/building.py::REASONS`,
 * spelled the same (tests/fixtures/building_cases.json). `levels-redeclared`
 * and `names-count` are the verb's and the writer's; on disk a names column of
 * another length is `columns`, so the app's reader never returns them.
 */
export type BuildingReason =
  | "version"
  | "columns"
  | "empty"
  | "bad-up"
  | "bad-tol"
  | "levels-count"
  | "levels-order"
  | "levels-redeclared"
  | "names-count"
  | "empty-name"
  | "duplicate"
  | "bad-point"
  | "zero-length";

/** One level of a building registration: its name and its elevation along `up`. */
export interface BuildingLevel {
  name: string;
  elevation: number;
}

/**
 * One grid line: the vertical plane through the plan points `p0` and `p1`
 * (`(x, y)` while `up` is `+z`), kept as written (ADR 0143 D3's normal is
 * `up x (p1 - p0)`).
 */
export interface BuildingGridLine {
  name: string;
  family: string;
  p0: [number, number];
  p1: [number, number];
}

/**
 * The `/building` registration of a model.h5 (ADR 0143 Amendment 1;
 * h5-schema.md "`/building`"): levels base first, strictly increasing, and grid
 * lines in row order, which is declaration order and navigation order.
 */
export interface BuildingRegistration {
  up: "+z";
  /** the tolerance resolved when the snapshot froze, finite and above 0 */
  tol: number;
  levels: BuildingLevel[];
  grids: BuildingGridLine[];
}

/**
 * The root `/building` zone as the app read it. `absent`: the file carries
 * neither the group nor its key, and the feature does not exist for the model.
 * `refused` takes the whole zone, never a row (dropping a level would renumber
 * every story above it); the model opens without it.
 */
export type BuildingZone =
  | { status: "absent" }
  | { status: "ready"; version: string; registration: BuildingRegistration }
  | { status: "refused"; reason: BuildingReason; detail: string };

export interface ModelFile {
  path: string;
  sizeBytes: number;
  neutralVersion: string;
  meta: Record<string, Param | Param[]>;
  nodeIds: Float64Array;
  /** row-major (n, 3) coordinates. */
  nodeCoords: Float64Array;
  blocks: ElementBlock[];
  physicalGroups: Group[];
  labels: Group[];
  opensees: OpenSeesZone | null;
  /** optional neutral `/loads/{nodal,element,sp}/{case}` tables */
  loads?: NeutralLoads | null;
  /** the root `/sequence` zone; `absent` when the file has none */
  sequence: SequenceZone;
  /** the root `/building` zone (ADR 0143); `absent` when the file has none */
  building: BuildingZone;
  /** Loud, user-visible warnings raised while reading. */
  warnings: string[];
  /** Milliseconds spent in the reader (open to return). */
  readMs: number;
}
