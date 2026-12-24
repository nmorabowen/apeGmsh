// V4c2a: the picked element field's rows joined to the model's cells, by FEM id
// (state/contour.ts `joinElements`), as a Job (ADR 0145 D5, S9a). The verdict
// is small, so it lands in the state's `contour.join`, where the selectors read
// it; the job's status lands in `jobs.elementJoin`. The rows exist only for a
// verified file (main sends them for no other), so an unverified file is never
// joined.
//
// What the job replaced in effects.ts (five fixes in two days): `joinsInFlight`
// (VR5-j2, #3326), `joinThrew` (VR5-j4, #3329; VR5-j7, #3337) and `lastJoin`
// (VR5-j5, #3330). Two rules changed with the port, both toward "A -> B -> A
// equals a fresh run at A":
// - a throw is retried at once, not on the next event, so a join that throws
//   once and then sees no event is not left on "being joined";
// - a refusal after two throws stands while the key holds, and a key asked
//   again is tried again, as a fresh run would be (it was kept until another
//   key's verdict was made).

import type { BlobStore } from "../state/blobs.ts";
import { gaussFields, joinElements } from "../state/contour.ts";
import { cellLookup, extrapolationVerdict } from "../state/extrapolation.ts";
import { elementJoinKey } from "../state/selectors.ts";
import type { ElementJoinVerdict, State } from "../state/types.ts";
import type { JobSpec } from "./job.ts";

/** The element-join job over the BlobStore its id and connectivity blobs are read from. */
export function elementJoinJob(blobs: BlobStore): JobSpec<ElementJoinVerdict> {
  return {
    name: "elementJoin",
    // elementJoinKey's reads, and the join's: the groups (results), the model's cells (decls, blocks).
    reads: ["phase.at.kind", "phase.at.stage", "contour.source", "contour.field", "contour.reads", "results", "mesh.triElement.id", "decls", "blocks"],
    // Nothing to join until every group's element ids are loaded (the view says so first).
    key: (s) => {
      const key = elementJoinKey(s);
      return key !== null && groupsOf(s).every((g) => g?.elementIds) ? key : null;
    },
    run: (s, key) => join(s, key, blobs),
    // A first throw is retried at once; the second in a row refuses the field (VR5-j4).
    attempts: 2,
    what: "the element contour's join to the mesh threw",
    deliver: (key, o) => [
      {
        type: "contourElementJoin",
        // "join-failed" (VR5-j7): the join itself threw, so no id was judged unknown or duplicated.
        verdict: o.ok ? o.value : { key, ok: false, code: "join-failed", reason: `the join to the mesh failed twice (${o.reason}): the rows cannot be joined to the mesh` },
      },
    ],
    // The reducer keeps a verdict only for the key shown, and drops it when the pick leaves the field.
    landed: (s, key) => s.contour.join?.key === key,
  };
}

/** The Gauss groups of the element field picked, at the stage shown (`elementJoinKey` is non-null, so both exist). */
function groupsOf(s: State) {
  const st = s.results!.stages[(s.phase.at as { stage: number }).stage]!;
  const f = gaussFields(st.gauss).find((x) => x.name === s.contour.field)!;
  return f.groups.map((gid) => st.gauss.find((g) => g.id === gid));
}

function join(s: State, key: string, blobs: BlobStore): ElementJoinVerdict {
  const groups: { id: string; eids: Float64Array; nElements: number; nGauss: number; naturalCoords: number[][] | null }[] = [];
  for (const g of groupsOf(s)) {
    const ids = blobs.get(g!.elementIds!);
    if (!(ids instanceof Float64Array)) throw new TypeError(`element contour: ${g!.elementIds!.id} is not f64`);
    groups.push({ id: g!.id, eids: ids, nElements: g!.nElements, nGauss: g!.nGauss, naturalCoords: g!.naturalCoords });
  }
  const j = joinElements(s.decls, groups);
  // V4c2b: whether the joined rows can be carried to the nodes (their element types and natural coordinates).
  return j.ok
    ? { key, ok: true, rows: j.rows, extrapolation: extrapolationVerdict(groups, cellLookup(s.decls, s.blocks, blobs)) }
    : { key, ok: false, code: j.code, reason: j.reason };
}
