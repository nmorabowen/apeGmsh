// The combination-table vocabulary (ADR 0130 A2, A3; h5-schema.md, "Rules"):
// the rules, the envelopes, the term kinds and the refusal reasons a row may
// carry. reader/userRules.ts judges the rows with them and re-exports every
// name here; state/selectors.ts hands the first three to the authoring panel
// and checks a refusal's reason against REASONS through this file (VR3-f,
// #3191), so it imports no value from the reader.
//
// Browser-safe: no Node import.

export const RULES = ["linear", "srss", "cqc", "abs_sum", "directional", "envelope"] as const;
export const ENVELOPES = ["max", "min", "absmax"] as const;
export const KINDS = ["stage", "mode", "spectrum", "reference", "combination"] as const;
export const REASONS = ["empty-name", "duplicate", "clash", "unknown-rule", "no-terms", "bad-param", "bad-term", "unresolved", "cycle"] as const;
export type Reason = (typeof REASONS)[number];
