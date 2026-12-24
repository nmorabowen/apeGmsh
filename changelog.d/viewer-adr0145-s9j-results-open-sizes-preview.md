### CHANGED — apeGmshViewer: the results index read, the automatic marker sizes and the workspace preview are `Job`s (ADR 0145 S9j)

Three more hand-rolled derivations of `Effects` moved onto the `Job` primitive: the results file's index read
(`effects/resultsOpen.ts`, replacing `resultsToken`, `readingResults` and the re-read `finally`), the node, hinge and
Gauss marker sizes (`effects/autoSize.ts`, replacing three `queueMicrotask`s behind a `size === null` guard) and the
members a workspace save would take (`effects/workspacePreview.ts`, replacing the fourth). `Job` gained `cache: false`
for a request whose outcome lives in the store. `ArtifactInfo.reading` says a path is being read again with its data kept.
Rules that changed:

- A read of the results index that is replaced (another path opened, the file closed) is stopped: it never lands, and
  main is not asked for a path replaced in the same tick. Before, a close through the store left a late answer that threw
  "is not the open results artifact".
- The same results path opened again while it is being read is that read; before it was read twice.
- A closed or failed results file frees its blobs (the index's node and element ids); before they stayed until the next model read.
- A marker size lands only for the mesh it was measured on; a model read again in the tick its size was asked no longer
  inherits the old mesh's size. A size that cannot be measured is `failed` in `s.jobs` with its reason and asked once;
  before every later event threw it out of `dispatch`.
- A workspace preview that cannot be made is `failed` in `s.jobs` with its reason; it was an uncaught exception in a microtask.
- A model left stale after its retries ran out, and a geometry or results file left stale, are read again by a change of the
  file only, not by any event; a geometry that changed during its read is read once more at the end of that read (as the
  model is; the geometry has no retries), and a results file that changed during its read is read again by the job, past
  the notification, instead of by a listener that dispatched inside it.
