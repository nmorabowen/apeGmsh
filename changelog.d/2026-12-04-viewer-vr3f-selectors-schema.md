### CHANGED — apeGmshViewer: the state imports no value from the reader

Internal only; nothing drawn or read changes. The combination-table vocabulary
(rules, envelopes, term kinds, refusal reasons), the geometry pairing rule and
the provenance origin floor moved to `src/schema/`, and `selectors.ts` reads
them from there. The reader paths re-export every moved name, and the panels
import from `selectors.ts` as before. `npm run lint` now fails on any value
import from `src/reader/` in `src/state/`, and a panel no longer reaches the
geometry or provenance readers.
