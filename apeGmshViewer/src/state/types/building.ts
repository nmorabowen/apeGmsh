// The building slice (ADR 0143 S2c): the model's `/building` registration as
// the reader read it, its grid families and its stories. Plain data, derived
// once per model load (state/building.ts `buildingState`); the Building card,
// the building cuts and the overlay (S3, S4) read it.
// One slice of the store's types; src/state/types.ts re-exports it, and the
// panels import it from there. A slice file imports sibling files, never the barrel.

import type { BuildingGridLine, BuildingLevel, BuildingReason, BuildingRegistration } from "../../model/types.ts";

/** One grid family: the lines a reader steps through and labels together, in row order. */
export interface BuildingFamily {
  name: string;
  grids: BuildingGridLine[];
}

/**
 * Story `index` (1-based) spans level `index - 1` to level `index` and is named
 * after its top level, as `opensees/building.py` `StoryForces` names it.
 */
export interface BuildingStory {
  index: number;
  name: string;
  bottom: BuildingLevel;
  top: BuildingLevel;
}

/**
 * `absent`: the model has no registration (no card, no overlay, no keys).
 * `refused`: the zone was refused whole, and the reason is one of Python's.
 * `ready`: the registration, its families ordered by first appearance, and
 * one story between each two adjacent levels.
 */
export type BuildingState =
  | { status: "absent" }
  | { status: "refused"; reason: BuildingReason; detail: string }
  | { status: "ready"; version: string; registration: BuildingRegistration; families: BuildingFamily[]; stories: BuildingStory[] };
