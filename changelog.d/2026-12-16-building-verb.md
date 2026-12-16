### ADDED — the `g.building` composite: declare levels and grid lines (ADR 0143 S2b)

A session now declares a building's levels and grid lines, and the next
snapshot carries them as `fem.building`, which `model.h5` stores in its
`/building` zone (S2a).

- **The verbs.** `g.building.levels(elevations, *, names=None, tol=None)`,
  `g.building.grid(name, p0, p1, *, family)`,
  `g.building.grid_lines(names, offsets, *, family, axis="x", extent,
  angle=0.0, origin=(0.0, 0.0))` and `g.building.clear()`. `grid_lines`
  places line *k* at `x' = offsets[k]` (or `y'` for `axis="y"`) in a frame
  turned `angle` degrees about `+z` at `origin`, and stores plain rows, so
  a skewed family is one call with `angle=30`.
- **Refused at the verb.** A second `levels()` is `levels-redeclared` and a
  repeated grid name is `duplicate`; every other refusal is a
  `BuildingError` with the reason a stored zone would carry, because the
  verbs check through the same registration rules. `grid_lines` declares
  every line or none.
- **`tol`.** Declared on `levels()`, or resolved when the snapshot freezes
  as `1e-6 * max(d, 1)`, `d` the diagonal of the mesh's bounding box
  (`apeGmsh._kernel.building.default_tol`). Once a snapshot exists the verbs
  check against its resolved `tol`.
- **Cache and chain phase.** `g.building` is a `_DeclarationsMixin`
  composite, so a declaration made after `get_fem_data()` is in the next
  snapshot. In a `from_h5` session the chain-phase router adds a
  declaration to the registration the file carries; `clear()` is refused
  there. Provenance records `building/levels/#1` and
  `building/grids/<name>`.
- **No hash moves.** Declarations change neither `snapshot_id` nor
  `fem_hash`.
