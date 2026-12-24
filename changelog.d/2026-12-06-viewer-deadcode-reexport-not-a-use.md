### FIXED — apeGmshViewer dead-code scan: a re-export is not a use (VR5-n, #3214, #3220)

`apeGmshViewer/scripts/deadcode.mjs` counted the name in a barrel's re-export
(`export { x } from "./y.ts"`, or `import { x } ...; export { x };`) as a source
reference, so an export only tests used stayed out of `testOnly`, `testHook` and
`zeroRef` as long as a barrel forwarded it. A re-export now notes nothing: the
question passes to the barrel's importers, whose references resolve through any
chain of barrels (`export *` included) to the declaration. A shorthand property
`{ x }` and a namespace read `B.x` now count as uses. Planted self-tests in
`test/deadcode.test.ts` pin it: a test-only export re-exported once, or through
two barrels, stays `testOnly`; one only a barrel forwards stays `zeroRef`; one
`src/` reads through a barrel (by name, as `B.x`, or in the barrel's own body)
is used. The scan exposed ten hidden entries. By the owner's ruling, the three
zero-reference ones (`SearchTerm`, `clauseToSearchClause`,
`reconstructElementSpanDiagram`) are deleted. `deadcode-baseline.json` is
re-pinned to the other seven: testOnly 3 → 7, testHook 4 → 7.
