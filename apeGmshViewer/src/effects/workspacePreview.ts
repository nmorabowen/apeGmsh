// The members a workspace save would take from the selection, as a Job (ADR 0145 D5, S9j): what
// `Effects.previewWorkspace` did with a listener that compared three store objects and a `queueMicrotask`.
//
// The key is one constant: the preview is always wanted. What it is made over is its declared reads, compared by
// identity: the selection, the mesh (its node table) and the declarations, so a change that replaces none of them (a
// camera move, a step) makes none. It is computed when one is replaced and lands past the listener that saw it, for the
// state of that moment: a state replaced before it lands asks again and the older one never lands.

import type { BlobStore } from "../state/blobs.ts";
import { membersOf, setKindOf } from "../state/workspace.ts";
import type { State, WorkspaceState } from "../state/types.ts";
import type { JobSpec } from "./job.ts";

type Preview = NonNullable<WorkspaceState["preview"]>;

export function workspacePreviewJob(blobs: BlobStore): JobSpec<Preview> {
  return {
    name: "workspacePreview",
    reads: ["selection", "mesh", "decls"],
    key: () => "preview",
    run: (s: State) => {
      const kind = setKindOf(s);
      const table = s.mesh?.nodes ? { ids: blobs.get(s.mesh.nodes.ids) as ArrayLike<number>, xyz: blobs.get(s.mesh.nodes.xyz) as ArrayLike<number> } : null;
      const m = membersOf(s, kind, table);
      return m.ok ? { kind, ids: m.ids, notes: m.notes } : { kind, reason: m.reason };
    },
    attempts: 1,
    what: "the workspace preview",
    deliver: (_key, o) => (o.ok ? [{ type: "workspacePreview", preview: o.value }] : []),
  };
}
