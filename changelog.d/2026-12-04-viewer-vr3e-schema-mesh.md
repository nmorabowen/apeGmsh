### CHANGED — apeGmshViewer: the reader and the state share src/schema/ and src/mesh/

Internal only; nothing drawn or read changes. The vocabulary both sides use
(unit systems, the results-file constants, the line-station components and
the quaternion's z row, the provenance lookup) moved to `src/schema/`, and the
section-profile geometry moved from the model reader to `src/mesh/`. The old
paths re-export every moved name. The reader now imports no value from the
state, and the state imports values from the reader only in `selectors.ts`.
The two line-station helpers that were defined twice now have one copy.
