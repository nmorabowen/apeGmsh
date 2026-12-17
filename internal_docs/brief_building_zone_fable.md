# Design brief: the `/building` zone of `model.h5` and `g.building` (ADR 0143 D1, D2; slice S2)

Fable brief, worktree `8dfa7d8f5`.

## 1. Problem and constraints

Python authors a declaration of levels and grid lines, `model.h5` stores it and the viewer reads it. The layout is irreversible, and six facts in the code bound it.

1. **New data is its own zone.** ADR 0112 D2: "each new kind of data is its own optional zone with its own version key", so neutral is not bumped. ADR 0143 D2's "h5-schema minor bump" contradicts it.
2. **The levels contract exists.** `opensees/building.py::_check_levels` (finite, strictly increasing, at least two) and `::_level_names` (one per level, unique, default `Base, Story1, …`). `::_build_cut` reads elevation as `coords[:, 2]`: the module is z-only.
3. **`fem_hash` is an allowlist.** `mesh/_femdata_hash.py::compute_snapshot_id` folds six named streams, and `opensees/_internal/lineage.py::compute_fem_hash` rehydrates through `read_neutral_zone_from_group`. A `.ladruno` pairs on `fem_hash` alone (ADR 0133 D2), so a registration edited after a run must not move it.
4. **A browser reads it.** h5-schema "Integer policy": no int64; tables are groups of equal-length columns (`/sequence`, `/entities`). "Bump rules": a changed dtype is a major bump.
5. **`FEMData.provenance` is the precedent for an unhashed payload**: stamped in `FEMData.from_gmsh`, written by `_femdata_h5_io.py::write_fem_h5` and `compose.py::_compose_model_h5`, read in `read_fem_h5`, inherited through `_replaced`.
6. **Two traps.** `_artifact_policy.py::neutral_content_hash` hashes every root group outside `_NON_NEUTRAL_ROOTS`, while `::content_hash` writes only `write_neutral_zone`. And `mesh/_compose.py` builds a fresh `FEMData(...)`: an Assembly merge drops any attribute its constructor does not take.

## 2. Options

**A. A member of the neutral zone** (inside `write_neutral_zone`, neutral 2.36 → 2.37). Bridge write, results embed and content hash come free. Its cost: it breaks ADR 0112 D2; every later change (arcs, towers) bumps neutral, and since Python readers refuse a newer minor, an older apeGmsh loses every new file, building or not; and a malformed zone fails `read_neutral_zone_from_group`, hence `compute_fem_hash`, so a decoration can block a model.

**B. Its own zone and key**, written beside `/provenance`. Its cost is hand wiring (two writers, one reader, `content_hash`): a writer that forgets drops the zone silently, and so does an older apeGmsh rewriting a file.

Within either: a compound dataset changes dtype when a column is added, a major bump; world `(G,3)` points store a component that can contradict `up`.

## 3. Decision

**B, columnar, plan coordinates.**

```
/meta      @building_schema_version  "1.0.0"    present iff /building is
/building  @up   str   "+x" | "+y" | "+z"
           @tol  f8    finite > 0, or NaN = not declared
  levels/  name str (L,) · elevation f8 (L,)       L = 0 or L >= 2
  grids/   name str (G,) · family str (G,) · p0 f8 (G,2) · p1 f8 (G,2)
```

- Strings are vlen UTF-8 under the `.user.h5` name rule. `elevation` is the coordinate along `up`, base first. `p0` and `p1` are plan coordinates `(u, v)`, with `(u, v, up)` a cyclic permutation of `(x, y, z)`: `(x, y)` for `+z`.
- A family is the `family` string. Row order is declaration order and navigation order; families order by first appearance. `p0 → p1` is never normalised, because D3's normal is `up × (p1 − p0)`.
- NaN `tol` means `building.py`'s rule: `1e-6 × max(d, 1)`, `d` the bounding-box diagonal of `/nodes/coords`.
- **Absent** is no group and no key: the feature does not exist. Both tables are always written; an empty registration writes none.
- Readers ignore unknown attributes, datasets and groups under `/building`.

**Refusals.** Python raises `BuildingError` at the verb and again in the writer; `read_fem_h5` raises `MalformedH5Error` or `SchemaVersionError`. The app returns `absent | ready | refused{reason}` (the `SequenceZone` shape, `read.ts::Reader.readSequence`), pushes one warning and still opens the model. A refusal takes the whole zone, never a row: dropping one level renumbers every story above it.

- `levels-count`: exactly one level. `levels-order`: non-finite, or not strictly increasing. `levels-redeclared`: a second `levels()` call.
- `names-count`: names and values differ in length. `empty-name`: the name rule. `duplicate`: a level name or a grid name twice.
- `bad-point`: a non-finite point. `zero-length`: `p0 == p1`. `bad-extent`: `lo >= hi`.
- `bad-up`, `bad-tol`: outside the sets above.
- `columns`: a missing column, a wrong shape, unequal lengths. `empty`: `L = G = 0`. `key-mismatch`: a group without its key, or the reverse.

**API.**

```python
g.building.levels(elevations, *, names=None)
g.building.grid(name, p0, p1, *, family)
g.building.grid_lines(names, offsets, *, family, axis="x", extent,
                      angle=0.0, origin=(0.0, 0.0))
g.building.settings(*, up="+z", tol=None)
fem.building             # BuildingRegistration | None
fem.with_building(reg)
```

`grid_lines` is sugar: it stores plain rows. In a frame rotated `angle` degrees about `up` at `origin`, `axis="x"` puts line `k` at `x′ = offsets[k]`, drawn from `y′ = extent[0]` to `extent[1]`; `axis="y"` is the transpose. A skewed family is that call with `angle=30`, or `grid()` line by line under one `family`.

**Travel.** `BuildingComposite` joins `apeGmsh._COMPOSITES` on `_DeclarationsMixin`, so `_declare` bumps the cache, and `route_def_to_fem` gains a branch calling `with_building`, so a `from_h5` session adds to a loaded registration. `FEMData.from_gmsh` stamps `fem.building` beside `provenance`. `write_fem_h5` and `_compose_model_h5` write the zone and `content_hash` writes it too. `read_fem_h5` reads it, never `read_neutral_zone_from_group`, so `compute_fem_hash` cannot see it. The validators move to `_kernel/building.py` and `opensees/building.py` imports them: one contract.

**Multi-part.** A `Part` has no solver composites (`Part._COMPOSITES`), so one session holds one registration. In an `Assembly`, instance registrations are not merged: an instance is placed by a rotation and a translation, and two towers cannot share one increasing table. The merged FEM carries the host's registration only, and one `ComposeDroppedStreamWarning` names each instance whose file carried one.

**Forward compatibility.** A later minor never changes what a 1.0 row means. A new property of a row is a new column whose absence reads as 1.0. A new shape is a new table: arcs go to `/building/arcs`, further towers to tables of their own, and the root tables stay the default tower, valid under 1.0 rules. The app opens a newer minor with its banner and still shows the 1.0 part correctly. A viewer override is the same columns under `/building` of `.workspace.h5`, pinned by `fem_hash` as `/sets` rows are; 1.0 names no node and no hash, so the tables move unchanged.

**Open question 2: no implicit default.** `StoryForces(levels, …)` reads the live `ops` domain and has no `FEMData` in scope, so a default would be ambient state. A registration is also a navigation set: a mezzanine registered to look at makes `StoryDrifts` joint mode refuse. And `up ≠ +z` must refuse. Offer the explicit form, `StoryForces(reg.elevations, names=reg.level_names)`, in S6.

## 4. Invariants

1. A file has `/building` iff `/meta` has `building_schema_version`.
2. `FEMData.from_h5(p).building == fem.building` after `to_h5` and after `apeSees.h5`, row order included.
3. Adding, editing or deleting the zone moves none of `snapshot_id`, `fem_hash`, `model_hash`.
4. `_check_levels` and `_level_names` accept the stored levels unchanged.
5. `neutral_schema_version` and `opensees_schema_version` do not move.
6. No int64 under `/building`.
7. `content_hash(fem)` equals `artifact_content_hash` of the file written from `fem`, registration included.
8. A declaration made after `get_fem_data()` is in the next snapshot, live and `from_h5`.
9. A refused zone never stops the app opening the model.

## 5. Migration

- **P1, format (~10 files):** `_kernel/building.py`, the import in `opensees/building.py`, `mesh/_building_h5.py`, the registry in `schema_version.py`, `h5-schema.md`, the golden file, a row in `test_app_target_drift.py::NOT_READ_BY_APP`.
- **P2, carriage (~8):** `FEMData.building` and `with_building`, hooks in `_femdata_h5_io.py` and `compose.py`, `content_hash`.
- **P3, verbs (~7):** `core/BuildingComposite.py`, `_core.py`, `_declarations.py`, `_chain_phase_router.py`, the `from_gmsh` stamp, the skill.
- **P4, app (~6), parallel with P2 and P3:** `reader/building.ts`, `BUILDING_TARGET` and `ZONE_FLOOR.building` in `read.ts`, `model/types.ts`, a state slice; removes the `NOT_READ_BY_APP` row.
- **P5, Assembly (~4):** host carry and the warning in `assembly/_assembly.py`; the ADR 0143 amendment.

## 6. Risks and oracles

- **The two readers drift.** One committed `building_1.0.h5` (an orthogonal family, a 30° family, five levels) with its expected JSON, read by the Python suite and the app's.
- **The zone leaks into a hash.** `tests/test_v2_zone_keys.py::_add_dummy_zones` gains `/building`; `_hashes` must not move.
- **A writer forgets the zone.** The round trip is parametrised over every writer, as `test_writers_stamp_and_reader_restores_session_id` is.
- **A false "stale" warning, or a silent loss, at `end()`.** Registration, bridge write, `end()` keeps silently; the reverse order warns. Without the `content_hash` edit the first must fail.
- **A refusal that does not fire.** One test per name, on write and on a hand-damaged file, in both readers.
- **`grid_lines` geometry.** `axis="x", angle=90` equals hand-computed `grid()` rows.
- **Warning noise.** `-W error::ComposeDroppedStreamWarning` on an assembly with no registration.

## 7. What not to build

Arcs; towers; membership or node ids; inferred levels; a copy in the `/model` embed of a native `results.h5`; per-row refusal; a merge of instance registrations; an `Assembly.building` verb; bubble styling; the `building.py` default.

## 8. Open questions

1. Is the own zone (B) accepted against ADR 0143 D2's wording?
2. `up`: three positive axes, or `+z` only until `building.py` is axis-aware?
3. Provenance paths: `neutral/building_grids/<name>`, as `_declare` writes today, or a `building/` prefix?
4. Does an older apeGmsh dropping the zone on rewrite need a guard?
5. A hostless Assembly has nowhere to declare: is `asm.fem().with_building(reg)` enough?
6. Is `family` required, or does it default?
