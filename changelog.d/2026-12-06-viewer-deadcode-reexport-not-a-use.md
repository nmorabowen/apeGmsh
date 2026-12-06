### FIXED — apeGmshViewer dead-code scan: a re-export is not a use (VR5-n, #3214, #3220)

`apeGmshViewer/scripts/deadcode.mjs` counted the name in a barrel's re-export
(`export { x } from "./y.ts"`, or `import { x } ...; export { x };`) as a source
reference, so an export only tests used stayed out of `testOnly`, `testHook` and
`zeroRef` as long as a barrel forwarded it. A re-export now notes nothing: the
question passes to the barrel's importers, whose references resolve through any
chain of barrels (`export *` included) to the declaration. Three planted
self-tests in `test/deadcode.test.ts` pin it: a test-only export re-exported once,
or through two barrels, stays `testOnly`; one only a barrel forwards stays
`zeroRef`; one `src/` imports through a barrel is used. The scan now reports ten
entries the barrels had hidden; re-pinning `deadcode-baseline.json` to them is a
maintainer gate.
