// ADR 0145 D5: what the store holds of an async derivation (src/effects/job.ts):
// its key and status, never its value. The value stays in the job and is served
// only for the store's current key.

/** The jobs the effects run; one name per port that reports its status to `jobs` (S9a: the element join; S9f: the hinge history; S9j: the marker sizes and the workspace preview). */
export type JobName = "elementJoin" | "hingeHistory" | "nodeSize" | "hingeSize" | "gaussSize" | "workspacePreview";

/** One job's latest settled or pending request: `reason` names the error of a failed one. */
export interface JobStatus {
  key: string;
  status: "loading" | "ready" | "failed";
  reason?: string;
}

/** Each job's status; a job never asked has none. */
export type JobsState = Readonly<Partial<Record<JobName, JobStatus>>>;
