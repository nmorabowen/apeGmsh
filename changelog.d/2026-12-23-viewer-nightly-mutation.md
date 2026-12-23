### ADDED — a nightly check that apeGmshViewer's tests catch bugs

Every night `viewer-mutation.yml` breaks the viewer's source one place at a
time and runs its tests: the known bugs in `apeGmshViewer/test/planted.json`,
which must all be caught, then generated ones, on the lines changed that day
first. Bugs no test notices are listed in one tracking issue. By hand:
`node scripts/mutate.ts` in `apeGmshViewer/`.
