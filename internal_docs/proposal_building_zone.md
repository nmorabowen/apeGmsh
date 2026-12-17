# Proposal: the `/building` zone and `g.building` (ADR 0143 S2), reconciled

Status: **ratified by the maintainer, 2026-12-16, all ten picks as written** (ADR 0143 Amendment 1). Drawn from two independent
architect briefs on the same question, kept beside it as evidence:
[`brief_building_zone_opus.md`](brief_building_zone_opus.md) (Opus, max) and
[`brief_building_zone_fable.md`](brief_building_zone_fable.md) (Fable, xhigh).
Neither read the other. Where they agree, this proposal takes their answer; where
they differ, it names both and picks one, with the reason.

## Where the briefs agree (taken as is)

1. **Its own zone, not a neutral bump.** `/building` with
   `/meta/building_schema_version` `1.0.0`, floor `1.0.0`, present iff the group
   is. ADR 0112 D2 ("its own optional zone with its own version key") requires
   it, and a neutral bump would make every older apeGmsh refuse every file written
   after S2, registration or not. **This contradicts ADR 0143 D2's "h5-schema
   minor bump"; D2 gets a dated amendment.**
2. **Columnar tables, vlen UTF-8 strings, no integers** (the h5wasm/BigInt rule):
   `levels/{name, elevation}`, `grids/{name, family, p0, p1}`, `@up`, `@tol`.
   Both tables are always written (zero-length when empty); a registration with
   neither is never written. Absent means no group and no key.
3. **Whole-zone refusal, never per row**, because dropping one level renumbers
   every story above it. Python raises (`BuildingError` at the verb and the
   writer; `MalformedH5Error` / `SchemaVersionError` on read); the app returns
   `absent | ready | refused{reason}`, warns once, and still opens the model.
4. **Kept out of every hash.** `fem.building` rides beside `fem.provenance`; it
   is read by `read_fem_h5`, never by `read_neutral_zone_from_group`, so
   `compute_snapshot_id`, `compute_fem_hash` and `compute_model_hash` cannot see it.
5. **Trap 1, P4 (verified):** `_artifact_policy.py::neutral_content_hash` hashes
   every root group outside `_NON_NEUTRAL_ROOTS`, while `content_hash(fem)`
   writes only `write_neutral_zone`. Without a fix, a session that declares a
   building and lets the bridge write gets a false "stale" warning at `end()`.
   Fix: `content_hash` writes the zone too, so it stays equal to the file's hash.
6. **Trap 2, compose (verified):** `mesh/_compose.py:3024` builds a fresh
   `FEMData(...)` and would drop the registration. Compose and `Assembly` carry
   the **host's** registration only, with one `ComposeDroppedStreamWarning` per
   instance that carried its own (rotation, translation and two ladders have no
   safe merge).
7. **`g.building` is a `_DeclarationsMixin` composite** in `apeGmsh._COMPOSITES`:
   a declaration after `get_fem_data()` invalidates the cache and shows in the
   next snapshot; `_chain_phase_router.route_def_to_fem` gains a branch so a
   `from_h5` session can add to a loaded registration. `FEMData.from_gmsh` stamps
   `fem.building`; `with_*` copies inherit it; old pickles read `None`.
8. **Open question 2 of the ADR: no implicit default** in `StoryForces` /
   `StoryDrifts` / `StoryDisplacements`. They read the live domain through
   `_resolve_ops`, which knows no snapshot, so a default needs ambient state that
   two bridges or a replay would corrupt. The registration is passed explicitly
   (choice 4 below picks the form).
9. **What not to build in S2:** membership, inference, arcs, towers, the
   `results.h5 /model` embed, an `Assembly` verb, the `.workspace.h5` override.
   Arcs and towers come later as new tables (a minor), never by changing what a
   1.0 row means.

## Where they differ (my pick, with the reason)

| # | Question | Opus brief | Fable brief | Pick |
|---|---|---|---|---|
| 1 | Grid points | world `p0, p1` `(G,3)`, up component set to 0 | plan `(u, v)` `(G,2)`, `(u, v, up)` a cyclic permutation of `(x, y, z)` | **`(G,2)` plan.** A stored component that must be 0 is a value that can contradict `up`; with `up = +z` in 1.0 the plan frame is just `(x, y)`, and D3's normal is still `up × (p1 − p0)` |
| 2 | `up` values | six signed axes | three positive axes | **`"+z"` only in 1.0**, attribute present. `building.py` reads `coords[:, 2]`, so any other axis would make the viewer and the tables disagree. Widening the value set is a later minor; an older reader refuses that zone (`bad-up`) and still opens the model |
| 3 | `tol` | resolved when the snapshot freezes, stored finite | NaN = "apply `building.py`'s rule" | **resolved and stored.** The viewer's story band and `StoryForces` then read one number, and the viewer never re-derives a bounding box the Python side computed |
| 4 | Story extractors | accept `fem.building` in place of `levels` (names, `tol` from it; refuse `up ≠ +z`) | document `StoryForces(reg.elevations, names=reg.level_names)` | **accept the object** (Opus): it carries `tol`, so Story 3 is identical in both places. A three-file slice in S6, not S2 |
| 5 | `grid_lines` signature | first line + `step` vector(s) | `names, offsets, *, family, axis, extent, angle, origin` | **Fable's**: offsets along an axis, in a frame rotated by `angle`, is how a grid is read off a drawing; a skewed family is one call with `angle=30` |
| 6 | Settings | `levels(..., up=, tol=)` | `g.building.settings(up=, tol=)` | **`levels(..., tol=None)`**; no `up` argument while only `+z` exists (no `settings` verb to grow) |
| 7 | Validators | in `mesh/_building.py` | moved to `_kernel/building.py`, imported by `opensees/building.py` | **`_kernel/building.py`**: one contract for the writer and `_check_levels` / `_level_names` |
| 8 | Provenance path | `building/levels/#k`, `building/grids/<name>` | asks: `neutral/building_grids/<name>` or a `building/` prefix | **`building/` prefix** |
| 9 | `family` | required | asks | **required** in `grid()` and `grid_lines()`; a nameless family cannot be stepped through or labelled |
| 10 | Older apeGmsh rewriting a file drops `/building` | — | flags it | **accepted as a known limit**, documented in h5-schema.md; no guard |

### The merged refusal list (one spelling in Python and TypeScript)

`version` (key without group or the reverse, unparsable, other major, below
floor; Python also refuses a newer minor) · `columns` (missing column, wrong
dtype or shape, unequal lengths, non-UTF-8) · `empty` · `bad-up` · `bad-tol` ·
`levels-count` (exactly one) · `levels-order` (non-finite, not strictly
increasing, or a spacing ≤ `tol`) · `levels-redeclared` · `names-count` ·
`empty-name` (the `.user.h5` name rule) · `duplicate` · `bad-point`
(non-finite) · `zero-length` (`|p1 − p0| ≤ tol`).

### The API

```python
g.building.levels(elevations, *, names=None, tol=None) -> Levels
g.building.grid(name, p0, p1, *, family) -> GridLine
g.building.grid_lines(names, offsets, *, family, axis="x", extent,
                      angle=0.0, origin=(0.0, 0.0)) -> tuple[GridLine, ...]
g.building.clear() -> None
fem.building             # BuildingRegistration | None
fem.with_building(reg)
```

### Invariants (the S2 oracle)

1. A file without a registration is byte-identical to today's.
2. Adding, editing or removing a registration moves none of `snapshot_id`,
   `fem_hash`, `model_hash`; a mutation folding it into `compute_snapshot_id`
   must fail the test (`tests/test_v2_zone_keys.py`).
3. `FEMData.from_h5(p).building == fem.building` after every writer (`to_h5`,
   `apeSees.h5`, replay), row order included.
4. `_check_levels` / `_level_names` accept every stored registration unchanged.
5. Python and the app refuse the same cases with the same reason: one
   `building_cases.json`, built with h5py and with h5wasm.
6. `content_hash(fem)` equals the artifact hash of the file written from `fem`,
   registration included (P4 keep case runs under `-W error::UserWarning`).
7. Compose carries the host's registration; `-W error::ComposeDroppedStreamWarning`
   on an assembly with none.
8. One committed `schema_corpus/building_1.0.h5` (an orthogonal family, a 30°
   family, five levels), read by both suites forever after.

### Slices (S2 split, each with a test and a fragment)

- **S2a, format and carriage:** `_kernel/building.py`, `mesh/_building_h5.py`,
  `schema_version.py`, `FEMData.building` / `with_building`, `_femdata_h5_io.py`,
  `compose.py`, `_artifact_policy.content_hash`, `h5-schema.md`, the corpus file.
- **S2b, the verb:** `core/BuildingComposite.py`, `_core.py`, `_declarations.py`,
  `_chain_phase_router.py`, the `from_gmsh` stamp, `_api_index.json`.
- **S2c, the app** (parallel with S2b): `reader/building.ts`, `BUILDING_TARGET` /
  `ZONE_FLOOR.building` in `read.ts`, `model/types.ts`, the state slice, the drift
  tests.
- **S2d, Assembly and docs:** `_compose.py` host carry and warning, the skill and
  its mirror.

## For the maintainer

Ratify, or change, the ten picks above; ratifying also approves the dated
amendment to ADR 0143 D2 (its own zone and key, not a neutral minor bump).
