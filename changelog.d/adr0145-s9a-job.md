### CHANGED — apeGmshViewer: async derivations are a `Job`; the element join is the first (ADR 0145 S9a)

`src/effects/job.ts` is the primitive ADR 0145 D5 asks for. A job declares the
store paths its key and run read, as data. It runs whenever the store does not
hold an outcome for the current key, never from a remembered last key. Only the
latest request lands. A failed try is retried at once, and the last failure
settles the request as failed with its error. One value is cached on the full
key, and the entry is dropped when one of its object reads is replaced. The
store holds each job's `{ key, status, reason? }` in `jobs` (the `jobStatus`
event), cleared when nothing is wanted; the value stays in the job. A
superseded run is not retried, and its result is not cached.

The element contour's join to the mesh moved onto it (`effects/elementJoin.ts`),
replacing `joinsInFlight`, `joinThrew` and `lastJoin` in `effects.ts`. Two rules
changed, both toward "A -> B -> A equals a fresh run at A":

- A join that throws once is retried at once, not on the next event. Before, a
  pick whose join threw, with no later event, left the view on "the element
  rows are being joined to the mesh"; a persistent fault now refuses the field
  (`join-failed`) without waiting for another event.
- A refusal stands while its key holds. Picking the field again (F -> nodal ->
  F) tries the join again, as a fresh run would. Before, the refusal was kept
  until another key's verdict was made, so a fault that had cleared still
  refused the field.

`test/contract/effects.test.ts` holds the contract: path independence, latest
wins under every completion order, failures that settle, the declared reads of
the join, and shrink-only counts of `queueMicrotask(` calls and `*Seq`/`*Token`
fields in the effects.
