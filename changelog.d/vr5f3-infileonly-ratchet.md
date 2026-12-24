### CHANGED — apeGmshViewer: `inFileOnly` single-file exports become a shrink-only dead-code ratchet (VR5-f3, #3332)

`apeGmshViewer/scripts/deadcode.mjs` already listed the exported declarations that
are used only inside their own file (458 on `main`), but as a report. They now
join `unreachable`, `zeroRef`, `testOnly` and `testHook` in
`scripts/deadcode-baseline.json`, and `test/deadcode.test.ts` fails a higher count or a new
name. Drop the `export` of a new single-file declaration, or use it from
another file. `inFileOnlyForwarded` stays report-only. No viewer behaviour changes.
