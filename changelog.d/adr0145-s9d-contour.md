### CHANGED — apeGmshViewer: the contour's step range and history scan are `Job`s (ADR 0145 S9d)

The contour's step range and its history scan moved onto the `Job` primitive
(`effects/contour.ts`), replacing `rangeFor`, `shownStep`, `scanRun`,
`scanCache`, `failScanStart`, `startScan`, `startDerivedScan` and five
`queueMicrotask`s in `effects.ts`. `contour.stepRange` and `contour.scan` are the
jobs' status slots. The field measured is `contourMeasureOf`, decided without
reading the scan or the ranges they land in. Rules that changed:

- A scan that is no longer wanted (another field, the range mode left, the
  contour left, the viewer closed) is cancelled in main and its record leaves
  `contour.scan`; before, a scan marked `running` for a view no longer shown
  stayed in the store, and so did a finished one after the range mode left the
  history.
- A scan main answers for another scan id fails with a reason; before it was
  left `running`.
- A `Job` forgets a failure once another key is wanted (not only none), so a
  failed range or scan asked again after another key is tried again, as a fresh
  run would be. `Job` gains `abandon` (stop a request no one wants) and `clear`
  (events that take a status slot out of loading when nothing is wanted), and
  trusts a failure the store holds that it did not make.
- The `contourScan` event may carry `scan: null`, which takes the scan out of
  the slot.
