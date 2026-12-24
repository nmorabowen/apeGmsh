### CHANGED — apeGmshViewer: the dead-code scan honours a `// test hook` marker; three test-only exports settled (#3184)

`scripts/deadcode.mjs` reports a fourth list, `testHook`: an export used by
`test/` only whose leading comments hold a `// test hook` line (optionally
`// test hook: <reason>`). The marker changes nothing for a zero-reference
export or one that `src/` uses. The baseline gains `testHook`, and
`test/deadcode.test.ts` ratchets it and plants marked exports to prove it.
One hook is marked, `h5open.ts::openHandlesOn`. `placeholderList` and
`WHEEL_ACTION` are deleted with their tests. `testOnly` falls from 31 to 28.
The seven exports that are copies of production logic go to VR2-d (#3196);
`readState` and `readEntityValues` are kept with D3 (maintainer ruling).
