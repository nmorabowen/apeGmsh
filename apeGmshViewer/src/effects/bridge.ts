// VR4-e: the renderer bridge `window.viewer` as effects.ts calls it: the door lists and the types around them. Moved from effects.ts unchanged; imports nothing from it.

import type { Invoke, PreloadApi } from "../main/ipc.ts";
import type { AemFrame } from "../renderer/aem.ts";
import type { ParticleFrame } from "../renderer/particles.ts";
import type { Focus } from "../renderer/selection.ts";


/** What the frame effect moves: the viewport (or a test double). `null` frames the whole model. */
export interface FrameTarget {
  frameTo(focus: Focus | null): void;
  viewNormal?(): [number, number, number];
  /** ADR 0134 D5: draw one particle frame, or none (renderer/viewport.ts `showParticles`) */
  showParticles?(frame: ParticleFrame | null): void;
  /** ADR 0142 D5: draw one AEM rigid-block / interface frame, or none (renderer/viewport.ts `showAem`) */
  showAem?(frame: AemFrame | null): void;
}

export interface OpenSet {
  model: string | null;
  geometry: string | null;
  results: string | null;
  /**
   * ADR 0134 D1: the set's `<stem>.particles.h5` (main/pairing.ts), drawn by the points
   * layer (D5) when the set's results hold no particle stage, alone or beside a model.
   * Absent from a bridge older than M2-S3, which never pairs one.
   */
  particles?: string | null;
}

/** ADR 0134 D5: a measure or capture run of the particle layer (main/ipc.ts, where main's answer is typed). */
export type { ParticleHarnessJob } from "../main/ipc.ts";

/** The doors every page has: preload.ts exposes them, and effects calls them unchecked. */
type PageDoors = "config" | "pathForFile" | "metrics" | "measureDone" | "captureStill" | "captureDone" | "fail";

/**
 * The doors effects feature-detects: a test double, or a bridge from before the door, may lack
 * one, and effects answers without it (V2f, V4b, V4c1, VU7b, VU9a, VU9b, VU16, ADR 0134, ADR 0135).
 */
type DetectedDoors =
  | "openResults"
  | "scanResults"
  | "cancelResultsScan"
  | "measureCpu"
  | "measureMemory"
  | "onMemoryStatus"
  | "onScanProgress"
  | "readResultsStep"
  | "readHingeHistory"
  | "openGeometry"
  | "captureResize"
  | "onOpen"
  | "onFileChanged"
  | "requestOpen"
  | "goToSource"
  | "readUserCase"
  | "readUserResult"
  | "workspaceRead"
  | "workspaceSave"
  | "combinationsSave"
  | "particleIndex"
  | "readParticleOutput"
  | "readParticlePick"
  | "readParticleHistory"
  | "readParticleSeries"
  | "particleSet"
  | "particleHarness"
  | "particleHarnessStill"
  | "aemIndex"
  | "readAemModel"
  | "readAemOutput"
  | "particleHarnessDone"
  | "materialTestRun"
  | "materialTestCancel"
  | "materialTestSaveCsv";

/** VR3-d: the doors of the user-file and variant feeds; this build's preload has them, so a feed started without one fails closed. */
type FeedDoors = "readUser" | "variants" | "onVariants" | "variantsSwitch" | "variantsCompare" | "readCompareStep" | "compareClose" | "compareModel" | "compareUserRead" | "compareUserReadResult";
/** The variant doors renderer/app.ts has always required (the VU19 compare doors are VariantRunner's own check). */
export const VARIANT_DOORS = ["variants", "onVariants", "variantsSwitch", "variantsCompare", "readCompareStep", "compareClose"] as const;
export type StudyFeed = Pick<PreloadApi, "variants" | "onVariants">;

/**
 * `window.viewer` as effects calls it: the preload's own doors (main/ipc.ts `PreloadApi`, which
 * preload.ts `satisfies`), so a door renamed or retyped there fails the typecheck here (VR3-a).
 * One door differs: the preload's `openModel` answers the id of a bulk answer (PR 3130, ../bulk.ts),
 * which renderer/app.ts takes, so effects gets main's `model:open` answer itself.
 */
export type Bridge = Pick<PreloadApi, PageDoors> &
  Partial<Pick<PreloadApi, DetectedDoors | FeedDoors>> & {
    openModel(...args: Invoke["model:open"]["req"]): Promise<Invoke["model:open"]["res"]>;
  };
