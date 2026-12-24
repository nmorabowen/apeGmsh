### CHANGED — apeGmshViewer: the results step read is a `Job` (ADR 0145 S9b)

The read of the step the phase names moved onto the `Job` primitive
(`effects/step.ts`), replacing `stepSeq`, `stepKey`, the `step` field and the
`queueMicrotask` that started each read in `effects.ts`. The state's
`resultStep` slot is the job's status and now carries the job's `key`; the
selectors and the viewport read it as before. Rules that changed, all toward
"A -> B -> A equals a fresh run at A":

- A step asked again while its read is still out waits on that read instead of
  sending a second one.
- A card turned off (Springs, Hinges) is a new key: the step is read again
  without its data, where before the step held was kept.
- A refused read, or a reply that answers another request, settles the step as
  `failed` with its reason; before, it was dropped and the step stayed on
  "loading".
- `contourView` is no longer asked which element component is shown: the new
  `elementShownOf` selector answers that without reading the scan or the ranges,
  so a scan update does not read the step again.
