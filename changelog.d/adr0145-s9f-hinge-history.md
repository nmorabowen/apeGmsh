### CHANGED — apeGmshViewer: the Hinges card's history is a `Job` (ADR 0145 S9f)

The history of the hinged element the card plots moved onto the `Job` primitive
(`effects/hinges.ts`), replacing `syncHingeHistory`, `fetchHingeHistory`, `hingeSeq`,
`hingeKey`, `hingeResults` and two `queueMicrotask`s in `effects.ts`. Its status is
`jobs.hingeHistory`. Rules that changed:

- A burst of picks in one tick asks main for the last element only; main used to be
  asked for every element the burst passed.
- A history that failed says why for its key (`The hinge history was not read: ...`),
  and the note goes with the key; it used to be a `hinges.notice` that stood until a
  later step read replaced it. A build with no hinge-history door now says so.
- The model read again drops the plot with its outcome, and the history that landed
  is shown again without asking main; it used to stay empty until another element
  was shown.
