### FIXED — apeGmshViewer: the combination save gate knows a file by its real path, and lint covers main/results.ts (#3240)

A read of a `.user.h5` waits while this window saves the same file
(`SaveGate`, #3188). The gate compared paths by spelling, folding case
only, so a relative spelling, a `..` segment, a junction or an 8.3 short
name of the file being saved did not wait. The read could then hold the
file as the save replaced it, and on Windows the save was refused as
`held`. The gate now keys a file by its real path, case-folded where the
file system folds case, as Python's `Results._same_file` tells one file.
A first save, whose file does not exist yet, is keyed by its deepest
existing folder plus the rest of the path, so it never throws and a second
spelling of it still waits.

`compareStagesOf` moved from `main/results.ts` to `main/compareStages.ts`.
The lint rule `main-reads-in-loader` now names `main/results.ts`, so
`main.ts` or a mode that constructs `ResultsHost` fails lint. A type-only
import still passes.
