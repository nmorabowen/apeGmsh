// The results slice's events: its part of the store's Event union (types/event.ts).
// Not re-exported by src/state/types.ts, which exports only the whole union.

import type { ResultStepStatus, ResultsInfo } from "../results.ts";
import type { ParticleFrameInfo, ParticleHistoryData, ParticlePickInfo, ParticlesState, ParticleStageInfo } from "../state.ts";

export type ResultsEvent =
  | { type: "setResultStep"; step: number }
  /** pin a results step as the reference the deformed shape and the contours are measured from; null: the values as stored */
  | { type: "setReference"; at: { stage: number; step: number } | null }
  /** V4b: a results file was read (metadata only); the effects send it after `fileOpened` */
  | { type: "resultsLoaded"; info: ResultsInfo; sizeBytes: number; readMs: number; warnings: string[] }
  /** V4b: the effects started (`loading`) or finished fetching the current step; they drop a reply that is not the latest */
  | { type: "resultStep"; status: ResultStepStatus }
  /** ADR 0145 S9h: the open set names this `<stem>.particles.h5` (null: none), sent by the effects when a set is opened */
  | { type: "particleSetNamed"; path: string | null }
  /** ADR 0134 D5: the effects started reading the particles of `path` (the `.ladruno`, or the seeded set) */
  | { type: "particlesOpened"; source: ParticlesState["source"]; path: string }
  /** the particle index as read (metadata only; the effects send it after `particlesOpened` for the same path) */
  | { type: "particlesLoaded"; source: ParticlesState["source"]; path: string; stages: ParticleStageInfo[]; unread: ParticlesState["unread"] }
  | { type: "particlesFailed"; path: string; error: string }
  /** the set holds no particles any more (another set, or the results closed) */
  | { type: "particlesClosed" }
  | { type: "setParticleStage"; stage: number }
  | { type: "setParticleOutput"; output: number }
  /** colour by one component of one field the stage offers; null: one plain colour */
  | { type: "setParticleColour"; colour: { field: string; component: number } | null }
  | { type: "setParticleGrid"; on: boolean }
  | { type: "setParticlesOn"; on: boolean }
  /** the effects pushed (`ready`), are reading (`loading`) or could not read (`failed`) the frame the state names; null: no frame is wanted any more */
  | { type: "particleFrame"; frame: ParticleFrameInfo | null }
  /** colour the particles by body (on) or by the colour field (off) */
  | { type: "setParticleByBody"; on: boolean }
  /** draw (and allow picking) the particles of one body, or hide them */
  | { type: "setParticleBodyShown"; body: number; shown: boolean }
  /** pick particles by id: replace the pick list, add to it, or take out of it (`ids: []` with replace clears it) */
  | { type: "pickParticles"; ids: number[]; mode: "replace" | "add" | "remove" }
  /** the field and component the history chart plots; null: the colour's */
  | { type: "setParticleHistory"; history: { field: string; component: number } | null }
  /** plot the history as the change from each particle's first output (on), or as stored (off) */
  | { type: "setParticleHistoryRelative"; on: boolean }
  /** the effects read (or are reading, or could not read) the picked particles at the output shown */
  | { type: "particlePick"; pick: ParticlePickInfo | null }
  /** the effects read (or are reading, or could not read) the history the state names */
  | { type: "particleHistory"; history: ParticleHistoryData | null };
