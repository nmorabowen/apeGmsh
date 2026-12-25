### ADDED — a `.ladruno` mode stage reads the element forces of its mode, so a combination over modes gives the CQC of forces

A combination over modes could combine displacements only: every element read of a mode stage was refused. A file may
now hold the element results of its modes in `RESULTS/ON_ELEMENTS/MODES_OF_VIBRATION/DATA/STEP_<s>`: the ordinary
element buckets with one row per mode, and the datasets `MODE` and `LAMBDA` that say which mode each row is
(`architecture/h5-schema.md`, "Element results of the modes").

- `elements.get`, `elements.line_stations.get`, `elements.gauss.get` and their listings answer on a mode stage whose
  file holds the group. Combinations read them with no change: CQC, SRSS, percent rules and envelopes of the modes'
  own forces.
- A file without the group refuses as before. A component or a mode the group does not hold refuses by name, and so
  does a set whose `LAMBDA` disagrees with the shapes' by more than 1e-9 or whose rows do not match `MODE`.
- The stage that holds the modes ignores the group. Partitioned files merge as for any element result.
- `reconstruct_beam_span_diagrams` on a mode stage takes no `eleLoad` of the model: a mode's end forces balance none.
- An app still of a mode's Gauss component stays refused: the app does not read these results.
