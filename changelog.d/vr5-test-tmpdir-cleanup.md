### FIXED — apeGmshViewer: the unit tests remove the temp directories they create (#3342)

29 test files made directories with `mkdtempSync(join(tmpdir(), "agv-…"))`
and never removed them; one machine held 295,448 `agv-*` directories, about
28.6 GB, in `%TEMP%`. These files now make them through `test/tmpdir.ts`,
whose `tempDir(prefix)` registers a root `after` hook that removes every
directory once the file's tests end, whether they passed or failed. No
assertion changed. The manual Electron `*.e2e.ts` scripts still keep their
output directory, which they print for inspection.
