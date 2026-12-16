# Brief: the `/building` zone of `model.h5` and `g.building` (ADR 0143 D1, D2)

## 1. Problem and constraints

ADR 0143 D1 stores a building registration (levels, grid lines, `up`, `tol`) in `model.h5`, authored through `g.building`. D2 stores only the declaration and keeps it out of `fem_hash`. Five facts in the live code shape this irreversible format:

- **New data goes in new zones.** ADR 0112 D2 says each new kind of data is "its own optional zone with its own version key", so the neutral and `/opensees` zones never bump for it. The comment on `read.ts::checkZoneVersion` says the same. ADR 0143 D2's "h5-schema minor bump" contradicts it.
- **Story i must mean one thing.** `building.py::_check_levels` (at least two, finite, strictly increasing), `_level_names` (default `Base, Story1, …`, unique) and the free-body rule (an element in a level's plane belongs to the story below) define stories. `_capture` resolves `tol = 1e-6·max(span, 1)`.
- **`fem_hash` is an allowlist.** `lineage.py::compute_fem_hash` feeds the rehydrated neutral zone to `_femdata_hash.py::compute_snapshot_id`. That folds only nodes, elements, groups, labels and `composed_from`. `compute_model_hash` reads only `/opensees`.
- **The P4 trap.** `_artifact_policy.py::neutral_content_hash` hashes every root outside `_NON_NEUTRAL_ROOTS`; `content_hash(fem)` writes only `write_neutral_zone`. A root zone missing from `content_hash` makes every same-session comparison warn.
- **Compose rebuilds the snapshot.** `_compose.py` builds a fresh `FEMData(...)` (line 3024), so any attribute it does not carry is lost.

## 2. Options

**A. Inside the neutral zone (2.37.0).** Both writers, `content_hash` and the `results.h5 /model` embed get it for free. Cost: once S2 lands, every older apeGmsh refuses every new file, registration or not, because ADR 0113 D5 moves the stamp and INV-4 allows no forward tolerance. It breaks ADR 0112 D2.

**B. Its own root zone**, `/building` with `/meta/building_schema_version`, like `/sequence` and `/assembly`. A file without a registration stays byte-identical, older readers ignore the zone, and its minors move alone. Cost: four call sites (`write_fem_h5`, `read_fem_h5`, `_compose_model_h5`, `content_hash`), registry rows in Python and TypeScript, and a compose carry.

**C. `.workspace.h5`.** D1 rules it out: `StoryForces` needs the levels, and the viewer only reads.

## 3. Decision

Option B, with version and floor `1.0.0`. Tables are columnar, as in every ADR 0112 zone (`read.ts` `Reader.flatTable` reads them), strings are vlen UTF-8, and there are no integers, so h5wasm meets no BigInt.

```
/meta      @building_schema_version "1.0.0"      present iff /building is
/building  @up  str   "+z" (default), "-z", "+x", "-x", "+y", "-y"
           @tol f8    resolved, finite, > 0
  /levels  name str (L,) · elevation f8 (L,)               L = 0 or L >= 2
  /grids   name str (G,) · family str (G,) · p0 f8 (G,3) · p1 f8 (G,3)
```

- Levels run base first, strictly increasing along `up`, each spacing above `tol`.
- A grid line is the vertical plane through world points `p0` and `p1`, whose `up` component the writer sets to 0. D3's `normal = up × (p1 − p0)` then needs no plan frame, and any angle is two points.
- A family is a name. Families are ordered by first appearance, and lines within a family by row.
- Both tables are always written, an empty one with zero-length columns. A zone with neither levels nor lines is never written.
- **Absent** means no group and no key: no card, no overlay.
- `tol` is resolved when the snapshot freezes, to `1e-6·max(diag, 1)` unless declared, so the viewer's story band and `StoryForces` share one number.

**Refusals** form one closed list, spelled the same in Python and TypeScript. Each refuses the whole zone, since nothing addresses a row by index:

- `version`: a key without the group or a group without the key, an unparsable stamp, another major, a version below the floor, or (Python only) a newer minor;
- `malformed`: a missing table or column, a wrong dtype or shape, columns of unequal length, or text that is not UTF-8;
- `empty`, `bad-up`, `bad-tol`;
- `levels`: exactly one level, a value that is not finite, or a spacing of `tol` or less;
- `empty-name`: a name or family that fails `_combination_rules.py::name_problem`;
- `duplicate`: two levels, or two grid lines, with one name;
- `bad-line`: a value that is not finite, an `up` component above `tol`, or `|p1 − p0| ≤ tol`.

The writer raises `BuildingError(reason)` before it opens the file. `read_fem_h5` raises `MalformedH5Error` or `SchemaVersionError`, so a replay never drops the zone silently. The app's `readBuilding` (beside `readSequence`) returns `absent | refused | ready`, never throws, and opens a newer minor with one banner.

**API.**

```python
g.building.levels(elevations, *, names=None, up="+z", tol=None) -> Levels
g.building.grid(name, p0, p1, *, family) -> GridLine
g.building.grid_lines(family, names, *, p0, p1, step) -> tuple[GridLine, ...]
g.building.clear() -> None
```

- A point is `(x, y)` when `up` is `+z`; a 3-D point is projected onto the plan.
- Line k of `grid_lines` is the first line moved by the sum of the first k `step` vectors. `step` is one plan vector, or one per bay. A skewed family is a first line at its angle with a step across it.
- `names` must be a list; `levels()` runs once; a repeated grid name raises.
- The composite is a `_DeclarationsMixin`, for cache invalidation and chain-phase routing in `apeGmsh.from_h5` sessions. Provenance records it as `building/levels/#k` and `building/grids/<name>`.

**Travel.** `FEMData.from_gmsh(session=)` freezes the declarations into `fem.building`, beside `provenance`. Copies from `with_*` and `_replaced` inherit it, and an old pickle reads `None`. `fem.with_building(reg)` sets it. Both writers write it and `from_h5` restores it, so the replay writers copy it. Compose and `Assembly` keep the host's registration and drop each source's with one warning per instance: translation, rotation and two level ladders have no safe merge. An assembly with no host carries none, and neither does the `results.h5 /model` embed.

## 4. Invariants

1. A model without a registration writes neither `/building` nor its key, and its file is byte-identical to today's.
2. Adding or removing a registration leaves `snapshot_id`, `fem_hash` (stored and recomputed) and `model_hash` unchanged.
3. `FEMData.from_h5(path).building == fem.building` holds exactly, whether `to_h5`, `apeSees.h5` or a replay writer wrote the file.
4. `_check_levels` and `_level_names` accept, unchanged, every registration the writer accepts.
5. The Python writer, the Python reader and `readBuilding` refuse the same cases, with the same reason.
6. P4: a session that declares nothing after the bridge's write keeps that file silently. A later declaration gets the stale refusal.
7. A minor may add a table or column only if a 1.0 reader that ignores it still draws a correct subset; anything else is a major.
8. Compose carries the host's registration unchanged.

## 5. Migration

Each slice also carries a test and a changelog fragment.

- **S2a, the Python format (10 files):** `mesh/_building.py`, `mesh/_building_h5.py`, `schema_version.py`, `FEMData.py`, `_femdata_h5_io.py`, `compose.py`, `_artifact_policy.py`, `h5-schema.md`.
- **S2b, evidence (7):** `schema_corpus/building_1.0.h5` with its dump and `MANIFEST.json`, `tests/fixtures/building_cases.json`, and the `_compose.py` carry.
- **S2c, `g.building` (9):** `core/BuildingComposite.py`, `_core.py`, `_declarations.py` (the provenance zone becomes a class attribute), `FEMData.from_gmsh`, `_chain_phase_router.py`, `studio/_api_index.json`, `test_declaration_coverage.py`.
- **S2d, the app (7):** `read.ts` (`BUILDING_TARGET`, `ZONE_FLOOR.building`), `model/types.ts`, `state/building.ts` (families, stories), a second app test, `test_app_floor_drift.py`.
- **S2e:** the skill, then its mirror.

## 6. Oracles and tests

- **I3:** a replay writer rewrites `/building` byte-identically.
- **I2:** extend `test_v2_zone_keys.py::test_new_zones_and_session_id_leave_hashes_unchanged`. A mutation that folds `fem.building` into `compute_snapshot_id` must make it fail.
- **I1:** every neutral corpus file reads back `building is None`.
- **I5:** `building_cases.json` holds one case per reason, plus a newer minor and another major. pytest builds each case with h5py and vitest with h5wasm; both must name the same reason.
- **I6:** the keep case runs under `-W error::UserWarning`.
- **Frozen layout:** every later reader, Python and app, opens the committed `building_1.0.h5`.
- **Cache:** a level declared after `get_fem_data()` appears in the next snapshot.

## 7. What not to build

Membership, level inference, arcs, towers, per-family attributes, a neutral or opensees bump, any hash entry, the `results.h5` embed, JSON blobs, integers, an `Assembly` verb, implicit `StoryForces` defaults, and the `.workspace.h5` override (S5 writes the same tables into that file's `/building` group, replacing the model's registration whole).

These can come later as a minor:

- **Arcs:** an optional `arcs` table holding arc-only families. A 1.0 reader still draws the straight lines.
- **Towers:** an optional `towers/<name>/{levels,grids}` group with the same layout. The root tables stay global (I7).

## 8. Open questions for the maintainer

1. Do you confirm B, with ADR 0143 D2's "minor bump" amended by a dated note?
2. **ADR question 2: I recommend no default.** `StoryForces`, `StoryDrifts` and `StoryDisplacements` should instead accept `fem.building` in place of `levels`, taking names, `tol` and `up` from it and refusing any `up` but `+z`. They read the live domain through `_resolve_ops`, which knows no snapshot, so a default would need process-global state that two bridges or a replay would corrupt. Passing the object keeps `tol`, and with it Story 3, identical to the viewer. A three-file slice after S2.
3. Should `up` allow six axes, or only `+z` until a Y-up model needs more?
4. Should a broken `/building` block `from_h5`? I say yes.
5. Should an assembly with no host get a verb later?
