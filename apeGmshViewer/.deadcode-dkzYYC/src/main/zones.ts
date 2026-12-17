// The answers of the ADR 0112 zone reads, as main hands them to the page (./ipc.ts) and the
// loader sends them to main (./loader/protocol.ts). Types only: the readers run in the loader
// process, ./loader/zones.ts (VR3-c, #3188, moved them there from this file).

import type { GeometryZone } from "../reader/geometry.ts";
import type { ProvenanceZone } from "../reader/provenance.ts";

export type GeometryAnswer =
  | { ok: true; geometry: GeometryZone | null; sizeBytes: number; readMs: number }
  | { ok: false; error: string };

export type ProvenanceAnswer = { ok: true; zone: ProvenanceZone | null } | { ok: false; error: string };

/** `/meta/lineage` of a model.h5 (ADR 0021), the pairing key for its results (V4b). */
export type LineageAnswer = { ok: true; lineage: { femHash: string | null; modelHash: string | null; resultsHash: string | null } | null } | { ok: false; error: string };

/** The element tags a `/sequence` element row's source holds, by source path (V4b, state/activation.ts). */
export type StageElementsAnswer = { ok: true; sets: Record<string, number[]> } | { ok: false; error: string };
