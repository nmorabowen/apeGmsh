// The pairing rule of a `<stem>.geometry.h5` sibling with its model
// (h5-schema.md, the pairing rule), on the two session ids alone: pure, no
// HDF5. reader/geometry.ts applies it to an open file and re-exports every
// name here; state/selectors.ts applies it to the ids the store keeps (VR3-f,
// #3191), so it imports no value from the reader.
//
// Browser-safe: no Node import.

export type GeometryPairing = { paired: true } | { paired: false; reason: string };

/** The pairing rule on the two ids alone (the store keeps the ids, not the files). */
export function pairSessions(modelSid: unknown, geometrySid: string | null, geometryPath: string): GeometryPairing {
  if (modelSid === undefined || modelSid === null) {
    return { paired: false, reason: "the model file has no session_id (written before apeGmsh stamped one), so no geometry pairs with it" };
  }
  if (typeof modelSid !== "string") return { paired: false, reason: "the model file's session_id is not a string" };
  if (geometrySid === null) return { paired: false, reason: `${geometryPath} has no session_id` };
  if (geometrySid !== modelSid) {
    return {
      paired: false,
      reason: `${geometryPath} is stale or foreign: it was written by session ${geometrySid}, the model by session ${modelSid}`,
    };
  }
  return { paired: true };
}
