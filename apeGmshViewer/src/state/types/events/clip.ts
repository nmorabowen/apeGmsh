// The clip slice's events: its part of the store's Event union (types/event.ts).
// Not re-exported by src/state/types.ts, which exports only the whole union.

import type { BuildingPart } from "../clip.ts";

export type ClipEvent =
  /** V4e1: add a section plane through the reference mesh centre (created inactive, with a notice, when six already cut) */
  | { type: "addClipPlane"; normal: readonly number[] }
  | { type: "removeClipPlane"; id: string }
  /** V4e1: activating a 7th plane is refused with a notice (C-LIMIT) */
  | { type: "setClipActive"; id: string; active: boolean }
  | { type: "setClipFlipped"; id: string; flipped: boolean }
  /** V4e1: unclamped; a non-finite offset is refused with a notice */
  | { type: "setClipOffset"; id: string; offset: number }
  /** V4e1: normalised on entry; a zero or non-finite normal is refused with a notice */
  | { type: "setClipNormal"; id: string; normal: readonly number[] }
  /** V4e1: the global "Apply cuts" toggle */
  | { type: "setApplyCuts"; on: boolean }
  /**
   * V4e2: the gizmo's rotate, one event per move: the plane `normal · p = offset`
   * (scaled together to a unit normal). A zero or non-finite normal, or a
   * non-finite offset, is refused with a notice and the pose is kept.
   */
  | { type: "setClipPose"; id: string; normal: readonly number[]; offset: number }
  /** V4e2: the footer's toggle, "Show traces" since ADR 0143 S1b */
  | { type: "setShowGizmos"; on: boolean }
  /** V4e2: one plane's gizmo eye; ADR 0143 S1b: its "edit", exclusive (on for one turns the others off) */
  | { type: "setClipGizmo"; id: string; visible: boolean }
  /** V4e3: the footer's "Contour on cut face" toggle (a cap on every cutting plane through a solid) */
  | { type: "setCutFace"; on: boolean }
  /**
   * ADR 0143 D6 (S3): a story row, a Plan button or a grid line, composed with
   * the view shown by the design brief's §3.5.4 table (it may add, replace or
   * remove a part). A part the registration does not have, or a view past the
   * plane budget, is refused with a notice and the view is kept.
   */
  | { type: "chooseBuildingView"; part: BuildingPart }
  /** ADR 0143 D6 (S3): the card's ✕: the full model */
  | { type: "clearBuildingView" }
  /** ADR 0143 D3 (S3): the nudge row's Depth, the slab's half-thickness; refused unless positive and finite, or with no slab */
  | { type: "setBuildingDepth"; depth: number }
  /** ADR 0143 D3 (S3): the nudge row's Offset, the slab's centre along its normal; refused unless finite, or with no slab */
  | { type: "setBuildingOffset"; offset: number }
  /** ADR 0143 D6 (S3): the nudge row's Other side, the elevation camera on the grid normal's + side; refused with no grid line */
  | { type: "setBuildingOtherSide"; on: boolean }
  /** ADR 0143 D6 (S3): the card's "Show grid" toggle (the overlay with no view, S4) */
  | { type: "setShowGrid"; on: boolean };
