### CHANGED — apeGmshViewer: the AEM index and frame reads are `Job`s (ADR 0145 S9i)

The three reads of the Contract 2 AEM feed (`aemIndex`, `readAemModel`, `readAemOutput`) moved onto the
`Job` primitive (`effects/aem.ts`), replacing `AemFeed` with its `aemToken`, `aemSeq`, `aemKey`, `aemFor`
and three `queueMicrotask`s. Two jobs: the index the open results file calls for (its `ON_AEM_BLOCKS`
stages, status in `s.aem`), and the frame the state names (status in `s.aem.frame`, now carrying its
`key`). The two-level cache stays, as what the frame job read for the index it was read from: the static
model of a stage and the step of an output, so scrubbing outputs reads no model and a look or colour change
reads nothing. The push to the viewport and the camera fit are `Effects.syncAemFrame`'s. Rules that changed:

- Turning the blocks off (or a stage with no output) takes the frame's status with it: no stale "ready"
  counts or "loading" are left for blocks that are not drawn (`aemFrame` accepts `frame: null`).
- An answer main gave to another request fails the frame with its reason (a refusal carrying another
  `seq` says why it refused); before, the frame stayed "loading" for it.
- A read replaced in the tick it was asked never asks main, and the stop reaches a read already out.
- Closing the AEM, or reading its file again, keeps none of what was read; before, the effects' last
  frame and caches held it until the next read.
- A request that is replaced and then fails is not tried again, and is not kept as the frame's failure.
- A burst of look changes in one tick (a slider dragged, several events) now computes and pushes one frame per
  change, in the store listener; the old microtask coalesced them into one frame. The reads stay coalesced.
