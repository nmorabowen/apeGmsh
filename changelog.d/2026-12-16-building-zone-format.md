### ADDED — the `/building` zone of `model.h5` and `FEMData.building` (ADR 0143 S2a)

A `model.h5` can now carry a building registration: the levels and grid
lines a reader navigates by. It is the format half of ADR 0143 Amendment 1;
the `g.building` verb (S2b) and the app's reader (S2c) come next.

- **Its own zone and key.** `/building` with
  `/meta/building_schema_version` `1.0.0` (floor `1.0.0`), present if and
  only if the group is. The neutral and `/opensees` versions do not move,
  so an older apeGmsh still opens every file. Tables are columnar,
  strings are variable-length UTF-8 and there is no integer:
  `@up` (`"+z"` only in 1.0), `@tol`, `levels/{name, elevation}` and
  `grids/{name, family, p0, p1}` with plan points `(G, 2)`.
- **Carriage.** `FEMData.building` (default `None`) and
  `fem.with_building(reg)`; copies from `with_*` and `_replaced` inherit it,
  and an old pickle reads `None`. `fem.to_h5`, `apeSees(fem).h5`,
  `ModelData.write` and the `OpenSeesModel.to_h5` replay write it, and
  `FEMData.from_h5` restores it, row order included.
- **One contract.** `apeGmsh._kernel.building` holds
  `BuildingRegistration`, `GridLine` and the rules, raising
  `BuildingError(reason)` from one list of thirteen reasons;
  `StoryForces`' level checks import the same functions, with unchanged
  behaviour. A refusal takes the whole zone: the writer raises before it
  opens the file, and `FEMData.from_h5` raises `SchemaVersionError` or
  `MalformedH5Error` naming the reason. `tests/fixtures/building_cases.json`
  holds one case per reason for the Python and the app suites.
- **No hash moves.** The registration enters neither `snapshot_id`,
  `fem_hash` nor `model_hash`, and a file without one is byte-identical to
  before. The artifact policy's content hash does write the zone, so a
  session holding a registration keeps its bridge-written file silently.
- **Known limit.** An older apeGmsh that rewrites a file drops `/building`.
