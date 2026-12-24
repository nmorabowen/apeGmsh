### CHANGED — apeGmshViewer: `npm run lint` pins the reader/state layer edges, the h5wasm imports in main and the panel-to-reader reach, and a size test pins eight files over 2,000 lines (#3159)

`.dependency-cruiser.cjs` gains four rules, each with an allow-list pinned at
today's edges. `no-reader-to-state` and `no-state-to-reader` hold 7 value
edges each (`import type` is exempt). `h5-off-main` lets only the loader
process and five `src/main/` files name `h5wasm`. `panels-not-reaching-reader`
lets a panel reach only the 20 reader modules it reaches today. A new edge
fails the run; an allow-list may shrink.

`test/sizeRatchet.test.ts` reads `scripts/size-baseline.json`: no `src/` file
passes 2,000 lines except the eight listed, and a listed file may not grow
past its pinned count. The viewer's tests plant one new edge per rule and a
2,001-line file, and prove each fails.
