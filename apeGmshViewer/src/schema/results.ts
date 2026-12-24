// Results-file vocabulary the reader writes and the state reads (VR3-e, #3190):
// the `unread` entry for a `.ladruno` stage's particles, and the opensees 2.32.0
// side-channel step that names a hash mismatch's cause. state/results.ts
// re-exports every name here; the reader imports them from this file, so
// neither side imports a value from the other.
//
// tests/test_app_hash_232_drift.py parses the side-channel constants below as
// text and compares them with Python's `Results`: keep each a literal.

/**
 * A `.ladruno` stage's `unread` entry for its RESULTS/ON_PARTICLES bucket when the
 * file is read at FORMAT_MINOR_VERSION >= 2 and the stage's particles were read
 * (reader/ladruno.ts writes it): the FE stage does not read them,
 * reader/ladrunoParticles.ts does (ADR 0134 D3). A stage whose particles were
 * refused lists `ON_PARTICLES (particles refused, not read: <why>)` instead, so
 * `particlesOnly` never claims particles that did not read (#2985 review).
 */
export const PARTICLES_UNREAD = "ON_PARTICLES (particle results: read by the particle reader, not as FE results)";

/**
 * A `.ladruno` stage's `unread` entry for its RESULTS/ON_AEM_BLOCKS bucket when
 * the file is read at FORMAT_MINOR_VERSION >= 3 and the stage's AEM groups were
 * read (reader/ladruno.ts writes it): the FE stage does not read them,
 * reader/ladrunoAem.ts does (ADR 0142 D3).
 */
export const AEM_UNREAD = "ON_AEM_BLOCKS (AEM results: read by the AEM reader, not as FE results)";

/**
 * The opensees schema step at which the side-channel calls' declaration ids
 * entered the hashed `/opensees/program` `decl` column (#1853). The
 * `program_decl` marker reads "complete" on both sides of it, so
 * `hashEraCause` (state/results.ts) cannot see it. Python's
 * `Results.SIDE_CHANNEL_DECL_FROM` (#1911, K #2198);
 * tests/test_app_hash_232_drift.py pins this to it. It names the step in the
 * message only: no rule here reads a version stamp.
 */
export const SIDE_CHANNEL_DECL_FROM = { major: 2, minor: 32 } as const;

/**
 * The six verbs whose calls first carried a proved declaration at
 * `SIDE_CHANNEL_DECL_FROM`: the content of that one step (h5-schema.md, the
 * opensees zone's 2.32.0 entry), so it does not grow with the bridge. A copy of
 * Python's `Results.SIDE_CHANNEL_DECL_VERBS` (T's ruling on #2189), pinned by
 * tests/test_app_hash_232_drift.py: any difference fails there.
 */
export const SIDE_CHANNEL_DECL_VERBS: readonly string[] = [
  "step_hook_ramp",
  "addToParameter",
  "flip_element_stage",
  "update_parameter",
  "set_node_vel",
  "set_node_accel",
] as const;

/** Python's `Results.SIDE_CHANNEL_HASH_CAUSE`, verbatim (the drift test pins it). */
export const SIDE_CHANNEL_HASH_CAUSE = "hash change (side-channel calls' declaration ids entered model_hash)";

/**
 * Python's whole line (`_side_channel_hash_cause`), one per direction, as
 * literals so tests/test_app_hash_232_drift.py compares each with Python's
 * output: frame, step, phrase and remedy. FORWARD: the model's hash includes
 * the side-channel ids and the results' does not; REVERSE: the other way.
 * test/results/pairing.test.ts checks they carry `SIDE_CHANNEL_DECL_FROM` and
 * `SIDE_CHANNEL_HASH_CAUSE`.
 */
export const SIDE_CHANNEL_LINE_FORWARD =
  "likely cause: the opensees schema 2.32.0 hash change (side-channel calls' declaration ids entered model_hash); re-run the analysis against the re-saved model, or open the results with the model.h5 they were run on";
export const SIDE_CHANNEL_LINE_REVERSE =
  "likely cause: the opensees schema 2.32.0 hash change (side-channel calls' declaration ids entered model_hash); open the results with the model.h5 they were run on, or re-run the analysis against this model";
