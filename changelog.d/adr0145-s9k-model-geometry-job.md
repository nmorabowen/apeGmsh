### CHANGED — apeGmshViewer: the model and geometry reads and the tool tiles' reads settle (ADR 0145 S9k)

`Effects.open`, `openGeometry` and the set reload (`reloadSet`) are one `Job` (`effects/setOpen.ts`), replacing `openToken`,
`geometryToken`, `reading`, `readingGeometry`, `retries`, `retryPath` and the set timer. The request is the store's, as the
results read's is: `fileOpened` and `fileChanged` mark an artifact being read or stale, and the job reads what is marked, in
one request, so a model and a geometry wanted together land together (`setLoaded`). `ArtifactInfo.misses` counts the failed
reads of a file that changed under them, in the store. Rules that changed:

- A read of the model or geometry that is replaced (another path opened, the file closed) is stopped: it never lands, and main
  is not asked for a path replaced in the same tick. A burst of opens or of changes in one tick costs one read.
- A set opened (`openSet`) lands its model and geometry in one event; before, each landed alone and the new model showed beside
  the old geometry between them.
- The same model or geometry path opened again while it is being read is that read; a change that arrived during it is read
  once more after it. A geometry that fails under changes is read again at most three times in a row, as the model is; before it
  was read again as long as it kept changing.
- A closed or failed model or geometry frees its blobs at once; before they stayed until the next read.
- A model or geometry read that throws is the file's failure with its message, and does not stop the other landing.
- The tool tiles (Step readout, Node history): a request that rejects settles the tile with its reason; before Node history
  stayed on "Reading node ..." forever and Step readout kept the last step's range line.
