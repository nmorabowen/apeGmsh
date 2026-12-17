// The jobs' event (ADR 0145 D5): its part of the store's Event union (types/event.ts).
// Not re-exported by src/state/types.ts, which exports only the whole union.

import type { JobName, JobStatus } from "../jobs.ts";

/** A job's status for its key, reported by src/effects/job.ts; null clears it (nothing is wanted). */
export type JobsEvent = { type: "jobStatus"; job: JobName; status: JobStatus | null };
