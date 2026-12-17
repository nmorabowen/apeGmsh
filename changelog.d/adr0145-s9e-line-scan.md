### CHANGED — apeGmshViewer: the line diagram's step range and history scan are `Job`s (ADR 0145 S9e)

The line diagram's step range and its history scan moved onto the `Job`
primitive (`effects/lineDiagram.ts`), replacing `lineRangeFor`, `lineScanRun`,
`lineScanCache`, `stopLineScan`, `startLineScan`, `scanSeq` and four
`queueMicrotask`s in `effects.ts`. `lineDiagram.stepRange` and
`lineDiagram.scan` are the jobs' status slots; the scan ids main echoes come
from one `scanIds()` allocator both scan jobs are given. Rules that changed:

- A history scan that is no longer wanted (another component, the range mode
  left, the diagram turned off, the results file read again, the viewer
  closed) is cancelled in main only if main was asked, and its record leaves
  `lineDiagram.scan`; before, a scan marked `running` for a view no longer
  shown stayed in the store.
- A scan main answers for another scan id fails with a reason; before the
  answer was dropped and the scan stayed `running`.
- A step range that throws is a failed range for its key: `stepRange.error`
  holds the reason, the card's notice says it, and the beams drawn are not
  claimed; before the throw went to the store's listener guard and nothing
  said so. The file read again, or another key and back, tries it again.
- The range is measured again when the scale, the sign or the colour map
  change (they reach the build the layer reuses, so each is a key read, not a
  hidden one); the measure's full key is stored as `stepRange.context`.
- A burst of component picks in one tick asks main for the last scan only.
- `lineDiagramScan` may carry `scan: null`, which takes the scan out of the
  slot; `lineDiagramStepRange` may carry `context` and `error`.
- The range is also measured again when the theme changes (the build the
  layer reuses is made with the store's theme, not the page's).
