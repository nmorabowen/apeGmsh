// The bug report's events (ADR 0145 Amendment 1): their part of the store's Event union (types/event.ts).
// Not re-exported by src/state/types.ts, which exports only the whole union.

import type { BugState } from "../bug.ts";

export type BugEvent =
  /** Save what is open and what was done as an `.apebug.json`, through main's save dialog; an effect does it. No-op while one is being saved, or where none can be. */
  | { type: "saveBug" }
  /** The effect: the window can save one (`ready`), or how the last save ended. */
  | { type: "bugStatus"; status: NonNullable<BugState> };
