### CHANGED — apeGmshViewer: the dead-code scan honours a `// test hook` marker; 12 test-only exports settled (#3184)

`scripts/deadcode.mjs` reports a fourth list, `testHook`: an export used by
`test/` only whose leading comments hold a `// test hook` line (optionally
`// test hook: <reason>`). The marker changes nothing for a zero-reference
export or one that `src/` uses. The baseline gains `testHook`, and
`test/deadcode.test.ts` ratchets it and plants a marked export to prove it.
Eleven test seams are marked; `placeholderList`, an unused window-list
helper, is deleted with its test. `testOnly` falls from 31 to 19.
