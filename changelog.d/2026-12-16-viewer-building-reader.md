### ADDED — apeGmshViewer reads the `/building` zone of `model.h5` (ADR 0143 S2c)

The app now reads a model's building registration, the levels and grid
lines S2a stores, and keeps it in its state for the Building card and the
overlay that come next (S3, S4). Nothing on screen changes yet.

- **Reader.** `reader/building.ts` answers `absent`, `ready` or
  `refused` with one of Python's thirteen reasons, and never throws. It
  checks in Python's order, so a zone with several faults names the same
  reason in both. A refused zone is one banner and the model still opens;
  a newer `1.x` minor opens with one banner, as every other zone does.
  `BUILDING_TARGET` and `ZONE_FLOOR.building` are `1.0`, and the Python
  drift tests now compare them with the writer.
- **State.** The building slice holds the registration, its grid
  families in order of first appearance with their rows in order, and
  the stories, story `i` between level `i-1` and level `i`, named after
  its top level as `StoryForces` names it.
- **Parity.** The app's suite writes every read case of
  `tests/fixtures/building_cases.json` with h5wasm and reads it through
  the load path, and reads the committed `building_1.0.h5` against its
  dump. Fifteen new cases pin, for both suites, the order inside a grid
  row and among the attributes and the levels, the `<=` bounds, and a
  `/building` that is not a group. Two of them are named datatypes, which
  h5wasm cannot write, so the app reads files the Python suite commits.
- **Presence.** Any root link named `building` counts as the zone, as
  h5py's `in` lists it, so a dataset, a named datatype or a dangling link is
  refused, never read as absent. Python's reader now refuses a dangling
  link with `columns` where it raised a bare `KeyError`. The app judges every
  column's dtype and shape, and the row counts, from metadata before it
  reads a value.
- **Known limit.** h5wasm decodes strings before the app sees them. A
  short string that is not UTF-8 is still refused (`columns`); a longer one
  comes back holding U+FFFD and reads as text, where Python refuses it.
