// The clip slice: the section planes, and (ADR 0143 D3) the plane kernel
// every cut comes from: reference planes, and the cuts built from them.
// One slice of the store's types; src/state/types.ts re-exports it, and the
// panels import it from there. A slice file imports sibling files, never the barrel.

/**
 * V4e1 (#1834, ADR 0083 Part 1): one section plane. World-space: it cuts
 * whatever is drawn, so the deformed shape moves through it while scrubbing.
 * The half-space `normal` points into survives; `flipped` keeps the other.
 */
export interface ClipPlane {
  /** `plane-<n>`, unique for the window session */
  id: string;
  /** unit, world-space */
  normal: readonly [number, number, number];
  /** signed distance from the origin to the plane along `normal`; never clamped */
  offset: number;
  flipped: boolean;
  /** cutting; with the building cuts' planes, at most MAX_ACTIVE_PLANES (state/clip.ts) are (ADR 0143 D4) */
  active: boolean;
  /** V4e2: its gizmo eye; ADR 0143 S1b: the row's "edit" (its handles show), exclusive: at most one plane is in edit */
  gizmo: boolean;
}

/**
 * ADR 0143 D3: where a reference plane comes from. `user`: a section plane
 * (a `ClipPlane`, made and moved in the Section planes card); `level` and
 * `grid`: a building registration's level or grid line (S2 reads them).
 */
type PlaneSource = "user" | "level" | "grid";

/**
 * ADR 0143 D3: a named plane a cut is built from. The ADR's `point` is held
 * as `offset = normal · point`, the form a section plane already keeps, so a
 * user plane is its own reference with no arithmetic between them.
 */
export interface ReferencePlane {
  /** a user plane's own `plane-<n>`; `level:<name>` or `grid:<name>` for a building one */
  id: string;
  source: PlaneSource;
  name: string;
  /** unit, world-space */
  normal: readonly [number, number, number];
  /** the plane is { x : normal · x = offset } */
  offset: number;
}

/** ADR 0143 D3: halfspace (one plane, a section plane), band (story: two levels), slab (a plane ± t), box (a band ∩ slabs). */
type CutKind = "halfspace" | "band" | "slab" | "box";

/** One bounding plane of a cut: its reference plane moved `offset` along the reference's normal, keeping `side` of it. */
export interface CutPlane {
  /** a ReferencePlane id */
  ref: string;
  /** added to the reference's offset (a slab's ± t, a nudge); never clamped */
  offset: number;
  /** 1 keeps { x : normal · x >= ref.offset + offset }, -1 the other side */
  side: 1 | -1;
}

/**
 * ADR 0143 D3: a cut, the intersection of the half-spaces its planes keep
 * (three.js discards a fragment outside any plane). A section plane is a
 * `halfspace` cut of its own reference; a building cut is its own object.
 */
export interface Cut {
  id: string;
  kind: CutKind;
  planes: readonly CutPlane[];
}

/**
 * ADR 0143 D6 (S3): one part of a building view, the verb a click, a key or
 * Spotlight sends: the story below a level (1-based, as `BuildingStory.index`),
 * the plan at a level, or the elevation on a grid line, each by its
 * registration name.
 */
export type BuildingPart = { kind: "story"; index: number } | { kind: "plan"; level: string } | { kind: "grid"; name: string };

/**
 * ADR 0143 D6 (S3): the one building view, a story (band), a plan (a slab at
 * a level), an elevation (a slab on a grid line) or a story on a grid line (a
 * box). `plan` never stands with `story` or `grid` (design brief §3.5.4).
 */
export interface BuildingView {
  /** the story shown (1-based), or null */
  story: number | null;
  /** the level whose plan is shown, or null */
  plan: string | null;
  /** the grid line whose elevation is shown, or null */
  grid: string | null;
  /** the slab's half-thickness t (a plan or an elevation, Amendment 2's default until nudged); null for a story alone */
  depth: number | null;
  /** the slab's centre moved along its normal (the nudge row's Offset); 0 for a story alone */
  offset: number;
  /** the elevation camera stands on the grid normal's + side (p1 on the left); false for a view without a grid */
  otherSide: boolean;
}

/** V4e1: the section planes and the global "Apply cuts" toggle (window session only: the app has no session store yet). */
export interface ClipState {
  /** the user's section planes: the `user` reference planes, each a halfspace cut while active */
  planes: readonly ClipPlane[];
  /**
   * ADR 0143 D3: the level and grid reference planes building cuts are built
   * from, one per registered level and grid line (S3 sets them when a model
   * with a registration loads); empty without one. Never a user plane.
   */
  references: readonly ReferencePlane[];
  /**
   * ADR 0143 D3: the building cuts, each cutting while listed (under "Apply
   * cuts"). Never in `planes` and never a user plane's slot, but its planes
   * count in the one active-plane budget (D4, MAX_ACTIVE_PLANES). S3: the cut
   * of `view`, built by the reducer alone (state/buildingView.ts), so every
   * plane it names is a reference here.
   */
  cuts: readonly Cut[];
  /** ADR 0143 D6 (S3): the building view the Building card shows, whose cut is `cuts`; null for the full model */
  view: BuildingView | null;
  /** ADR 0143 D6 (S3): the card's "Show grid" toggle: the overlay with no view (drawn by S4) */
  showGrid: boolean;
  applyCuts: boolean;
  /** V4e2: the footer's toggle, "Show traces" since ADR 0143 S1b (off: no trace at rest; edit and hover still show theirs) */
  showGizmos: boolean;
  /**
   * V4e3: the footer's "Contour on cut face" toggle: each cutting plane fills
   * the solid it cuts with a cap carrying the contour (a flat fill without
   * one). On by default: without it a plane through a solid opens onto an
   * empty box (ADR 0083: S3 is required for solid models).
   */
  cutFace: boolean;
  /** the last plane number handed out (ids are never reused) */
  seq: number;
  /** why the last clip event was refused (a plane past the budget, a zero normal, a NaN offset); cleared by the next accepted one */
  notice: string | null;
}
