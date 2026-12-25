# Build plan for slice #3544 (revision 2)

Measured on main `ea18acf9a`; the patches also apply to `cee9c550b`. Files without a path are in `src/apeGmsh/core/` or beside this plan.

## 1. The problem

Gmsh says what an operation made of its **inputs**, not of what bounds them. `Labels.py::remap_physical_groups` searches for those by size and place, and `_parts_fragmentation.py::_remap_from_result` keeps old tags. So a name made before a boolean loses faces or holds dead ones, and its load is wrong.

## 2. Options

| Option | Measured cost |
|---|---|
| A. Ask Open CASCADE (OCC) for every shape | 579 fewer lines in total. `fragment_all()` of 294 boxes with 882 labels: 3.1 s to 4.7 s. Drawing and moving 300 parts: 12 s to 37 s |
| B. Test points after the operation (`follow.patch`) | 293 fewer lines. 58 real wrong oracle lines, 11 of 400 random models wrong |
| C. Repair the search in `Labels.py` | Keeps about 900 lines; cannot tell coincident shapes apart |

## 3. Decision: A

New file `_shape_map.py`, for parts, groups and labels alike:

- `fragment()` gives OCC the inputs **and everything that bounds them, lower dimensions first**. The map is then right in every dimension.
- `combine()` (cut, intersect, fuse) fragments copies of the named sides with the new sides.
- `moved()` pairs the sides by their order.
- `_clear()` and `_read_again()` make Gmsh read changed shapes again, and only those: else it meshes old geometry, or a shape loses its mesh settings.
- All give one `Became`, which answers for every name.

**A call that would change only one of two joined shapes refuses before anything changes, and names the other:**

- a fragment whose tool also divides a body that is not in the call. The message offers `geometry.slice()`;
- a cut, intersect or fuse of a *named* shape that lies in or on such a body.

### The six findings, all reproduced

| Finding | Now |
|---|---|
| 1. Host and guest moved in one call: error or mixed labels | Right in all 18 combinations: `moved()` puts the bar first, as Gmsh needs |
| 2. `embed`, then move: 5 of 6 labels wrong | 6 right |
| 3. Bar on a face or joint: 3 of 5 nodes outside the solid | None |
| 4. The tool crosses the neighbour: no shared faces, no mesh | Refused. The first plan cut the body too, and that failed |
| 5. Cost of moves (300 parts): 11 s to 50 s | 12 s to 37 s; most of it is `synchronize()` |
| 6. "Same entities as without names" is false | Invariant 3 reworded |

Also repaired. On main too: a cut plate in a solid loaded 4.0 instead of 3.0; a slice doubled the area of a plate that is a face of a solid. First plan only: a moved guest left its name behind; a second `fragment_all()` lost mesh settings.

### Results

| | Main | First plan | PR 1 | PR 2 | PR 3 |
|---|---|---|---|---|---|
| Oracle lines wrong | 975 of 2,256 | 26 of 2,138 | 560 of 2,203 | 236 of 2,136 | **0 of 2,138** |
| `--joined` models wrong | 896 of 1,000 | not rerun | 0 of 1,000* | 0 of 1,000* | **0 of 3,000** |
| `--random 400` models wrong | 304 | not rerun | not run | not run | **1** |

*Only the operations that the state covers. No line that is right on main is wrong in any state. `--bare` (nothing named) equals main in all three. Random model 8 is a Gmsh fault.

## 4. Invariants to test

1. Every tag in a part, group or label is in the model. Gmsh and OCC have the same entities **at the same places**.
2. A fragment, slice, move or `remove_duplicates()` keeps the size a name holds; exceptions in section 8.
3. No shape lies twice in the model after a fragment. Plain Gmsh can leave one, so a name can change the entity count (13 of 440 random models): put that in the changelog.
4. With nothing named, tags are those of main.
5. A refusal changes nothing.
6. A shape and the body it lies in or on share their nodes.
7. No warning when every side has a successor.
8. A shape that did not change keeps its mesh settings.

## 5. Three PRs

Apply each patch on the one before; write tests and docs. Each changelog asks users to rerun such models: results change without an error.

### PR 1: fragments, slices, duplicates (`pr1.patch`, +604 / -296)

- **Rules:** 1, 2, 3, 5, 9, 12, 13, 14, 15; 10 and 11 for these operations.
- **Files (10):** `_shape_map.py` (new, 434), `_parts_fragmentation.py`, `_model_boolean.py`, `_model_queries.py`, `_model_geometry.py`, `_geometry_topology.py`, `_model_io.py`, `_parts_registry.py`, `_helpers.py`, `_resolution.py`. Cut and fuse keep main's code in `_cut_or_fuse` until PR 3.
- **Tests:** new `tests/test_groups_follow.py`, from `oracle.py`. 78 existing cases (`test_target_nodes_loads.py`, `test_part_nodes.py`) assert the fault, such as a dead tag; expect the full load.
- **Done when:** no wrong line for these operations, and `--bare` equals main.
- **Attack:** a bar or plate in, on or through a body, or on a joint; one joined solid sliced alone; `remove_object=False`; `sync=False`; a DRM box; a part that is a face; mesh settings; 1, 2 and 6 partitions; the model after a refusal.

### PR 2: moves (`pr2.patch`, +130 / -50)

- **Rules:** 7, 10 and 11 for moves.
- **Files (3):** `_shape_map.py`, `_model_transforms.py`, `_instance_edit.py`.
- **Tests:** 3 more cases (`test_parts_tracking.py`, `..._only_gmsh_still_has`) assert a ghost.
- **Done when:** no wrong line for a move.
- **Attack:** host and guest in every order; one of several joined solids; mirror and scale; a mesh-only embedding; 300 parts.

### PR 3: cut, intersect, fuse; the search goes (`pr3.patch`, +257 / -1,224)

- **Rules:** 4, 6, 7, 8, the rest of 10 and 11.
- **Files (8):** `_shape_map.py` (683), `Labels.py` (1,899 to 989), `_parts_fragmentation.py`, `_model_boolean.py`, `_model_geometry.py`, `_geometry_topology.py`, `_model_queries.py`, `_instance_edit.py`.
- **Deleted:** in `Labels.py` `_model_tolerance` to `remap_physical_groups`, with `_PGPreserver`, `pg_preserved`, `pg_preserved_identity`, `snapshot_physical_groups`. Then `reconcile_label_pgs` has only its test: delete both (not in the patch); in `_parts_fragmentation.py` `_Told`, `_before`, `_remap_from_result`, `_remap_entities`.
- **Also not in the patch:** rule 6, docs pages, comments that name deleted functions.
- **Tests:** 11 more cases, and `test_pg_boolean_survival.py`, which imports deleted functions: call `g.model.boolean`.
- **Done when:** the oracle is right, and `--random 400` has only seed 8.
- **Attack:** flush, partly flush and torus fuses; the tool kept; a tool that removes a whole side; cones and spheres; one of two joined solids; `fuse_group()`, then mesh.

## 6. Oracles

`oracle.py` takes two minutes. Ten deliberate errors:

| Error | Wrong |
|---|---|
| Inputs sorted high to low | 741 |
| Changed shapes not read again | 82 |
| Body not joined again | 20 |
| New guest in a kept face missed | 6 |
| Everything read again (settings lost) | 4 |
| Two sides of a move not told apart | 3 |
| Refusal removed: cut in a body / tool across | 2 / 1 |
| Move: order of inputs / of sides | 1 / 1 |

Add about 50 `--joined` models to the tests.

## 7. What not to build

- No search by size or place for sides, and no cutting of a body that is not in the call.
- Separate cards: `heal_shapes()` loses all names; `boolean.fragment` among 882 labels takes 52 s on main, 58 s here.

## 8. Rules to reword

- **4:** `entities_of_part` stays (three tests need it), with its tests unless they assert the fault.
- **10:** sides are what the old sides became; after a cut, intersect or fuse, the boundary of the part now.
- **1, add:** if one of two joined shapes moves, a group of both holds both joints.
- **14:** refuse, as in section 3.
- **8, add:** the refusal for cut, intersect and fuse.
- **Owned files:** add `_shape_map.py`, `_helpers.py`, `_resolution.py`, the tests above; drop `tests/test_part_entities.py`, which does not exist.

## 9. Limits

- `combine()` finds the **inputs** of a fuse by size and place (`_correct`, from main).
- An *unnamed* face of a solid can still be cut (#3560 tests it). Meshing then raises; main loads 16.0 instead of 13.0.
- Two of 40 torus fuses left an outer face without a label (first plan; not rerun).
- Booleans after `partition()` raise, as on main.

**Tests run** (111 files): main 2 failed, 5,798 passed; PR 1 80 failed; PR 2 83; PR 3 94 and one import error.

**Not run:** live, subprocess, bench and docs lanes, other test files, Linux, mypy, `g.reinforce`, ties.

## 10. Question for the maintainer

When a tool crosses a body that is not in the call: refuse (built, recommended), or cut the whole connected body too? The build can start now.
