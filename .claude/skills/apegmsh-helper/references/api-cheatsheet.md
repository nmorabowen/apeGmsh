# apeGmsh API cheatsheet
<!-- skill-freshness: verified against apeGmsh main@970331aa (2026-09-12) · signatures live here; src/ is not the authoring lookup (ADR 0096) -->

One-page map of the public apeGmsh surface. Every entry is a concrete
composite attribute on a live session `g = apeGmsh(...)` (after
`g.begin()` or inside a `with` block). Signatures reflect **v2.0.0**
(`pyproject.toml` + the latest tagged `CHANGELOG.md` section agree; a
stale editable install may still report `v1.6.0` as `apeGmsh.__version__`). Read
the matching heading. Do not grep `src/apeGmsh/` to author a model;
`src/` is for maintaining the library (ADR 0096). Signatures: MCP
`lookup(symbol)` or `python -m apeGmsh.studio.lookup SYMBOL`
(~20 lines; never a module dump). Do not `Read`
`src/apeGmsh/studio/_api_index.json`.

Idiomatic apeGmsh is **verbose-by-name**: target geometry by label /
physical-group name / part label, never by raw tags or `[1]`-style edge
lists. The `.select()` fluent chain (below) is how you turn coordinates
into labels.

## Session object

```python
from apeGmsh import apeGmsh, Part

g = apeGmsh(model_name=None, units=None, verbose=False,
            save_to=None, overwrite=True)   # all keyword-only; model_name=None -> the running script's stem
g.begin()           # opens gmsh, wires composites
g.is_active         # True while session is open
g.name              # the model name ("" in a notebook / -c / stdin with no model_name=)
g.save(path=None)   # explicit neutral-zone checkpoint; path None -> save_to, and with
                    # neither path nor save_to it RAISES RuntimeError
g.end()             # closes gmsh; ALWAYS writes <model_name>.h5 + <model_name>.geometry.h5
                    # (ADR 0112 D1). save_to=None does NOT mean "no save": it means the
                    # conventional dir = $APEGMSH_ARTIFACT_DIR if set, else the __main__
                    # script's folder, else cwd. save_to=<file|dir> only moves THIS write.
                    # No model_name and no script file: nothing written, one warning.
                    # There is no user-facing opt-out; point APEGMSH_ARTIFACT_DIR at a
                    # scratch dir to keep artifacts out of your source tree.

# Preferred form
with apeGmsh(model_name="...", units="N_m_s", save_to="m.h5") as g:
    ...             # begin/end run automatically; m.h5 written on exit
```

Rebuild a chain-phase session from disk (NO gmsh state — the compose
readers, queries and `save` work; `g.model.*`/`g.mesh.*` raise):

```python
g = apeGmsh.from_h5("host.h5", model_name=None, verbose=False)
g.compose_list()                            # see compose.md
```

Assemble several saved files: `from apeGmsh.assembly import Assembly`
(`instance` / `tie` / `bridge`, compose.md).

Optional extras (pip): `matplotlib` (plots), `openseespy` (analysis),
`ezdxf` (DXF). The `[viewer]` extra (`trame`, `ipywidgets`, `pyvista`,
`PySide6`, `vtk`, `qtpy`) serves the Qt/PyVista viewers, which are being
retired (2026-12-16); the viewer is the apeGmshViewer app (`viewer.md`).

## Top-level composites on `g`

| Attribute          | Class                  | Purpose |
|--------------------|------------------------|---------|
| `g.inspect`        | `Inspect`              | Session-level diagnostics |
| `g.model`          | `Model`                | OCC geometry (5 sub-composites + `.select()`) |
| `g.labels`         | `Labels`               | Tier-1 naming (geometry-time) |
| `g.sections`       | `SectionsBuilder`      | Section primitives (profiles, shells, solids) |
| `g.parts`          | `PartsRegistry`        | Multi-part assembly bookkeeping |
| `g.constraints`    | `ConstraintsComposite` | Solver-agnostic MP-constraint defs (incl. fork `contact(...)` / `contact_plane(...)`, ADR 0073) |
| `g.embed`          | `EmbedmentsComposite`  | Node-to-host embed tie (`g.embed(host, nodes, ...)`, ADR 0073) |
| `g.rebar`          | `RebarComposite`       | RC reinforcement-cage authoring (ADR 0066/0067 — see `rebar.md`) |
| `g.loads`          | `LoadsComposite`       | Load patterns & defs |
| `g.masses`         | `MassesComposite`      | Mass defs (NOTE: `g.masses`, not `g.mass`) |
| `g.decouple_node`  | `DecoupledNodesComposite` | Element-less analysis nodes (spring ground / RBE2·RBE3 work-point master); ndf via `ops.ndf` (ADR 0048/0049) |
| `g.mesh`           | `Mesh`                 | Meshing (7 sub-composites) |
| `g.loader`         | `MshLoader`            | Load `.msh` files |
| `g.physical`       | `PhysicalGroups`       | Solver-facing named groups |
| `g.mesh_selection` | `MeshSelectionSet`     | Post-mesh node/element selection sets |
| `g.view`           | `View`                 | Gmsh post-processing scalar/vector views |
| `g.plot`           | `Plot`                 | Matplotlib visualisations (optional extra) |

Composite list verified at `src/apeGmsh/_core.py:40-82`. OpenSees is
**not** a session composite — `g.opensees` was removed. The OpenSees
entry point is the post-session bridge `apeSees(fem)`
(`from apeGmsh.opensees import apeSees`); see `opensees-bridge.md` and
the bridge section below.

Sub-composite-only forms (no top-level shortcuts):
`g.model.geometry.add_point(...)`, `g.model.boolean.fuse(...)`,
`g.mesh.generation.generate(...)` — never `g.add_point` / `g.fuse`.

---

## `g.model` — geometry (OCC kernel)

`g.model.sync()` — flush OCC (rarely needed; most methods auto-sync).
`g.model.viewer()` (Qt, retiring: apeGmsh is code first, no replacement) exists on `main` for now; `g.model.gui()` opens the
native Gmsh FLTK window; `g.model.launch_picker()` opens FLTK with
labels on. Sub-composites: `geometry`, `boolean`, `transforms`, `io`,
`queries` (`src/apeGmsh/core/Model.py:78-82`), plus `g.model.select()`.

### `g.model.geometry` — primitives (`_Geometry`)

Each `add_*` accepts `label=` for auto-PG (especially inside a `Part`):

```
add_point(x, y, z, *, lc=0.0, label=None)      add_line(p1, p2, *, label=None)
add_arc(p1, p_center, p2, *, label=None)        add_circle(xc, yc, zc, r, *, label=None)
add_ellipse(xc, yc, zc, r1, r2, *, label=None)  add_spline / add_bspline / add_bezier(points, *, label=None)
add_polyline(points, *, closed=False, fillet=None, chamfer=None, label=None)  # → list[curve Tag]; ADR 0097
add_wire(curves, *, label=None)                 add_curve_loop(curves, *, label=None)
add_plane_surface(loop, *, holes=None, label=None, as_void=False)
add_rectangle(x, y, z, dx, dy, *, label=None, as_void=False)
add_box(x, y, z, dx, dy, dz, *, label=None, as_void=False)
add_sphere / add_cylinder / add_cone / add_torus / add_wedge(..., *, as_void=False)
add_void_sweep(profile, path, *, label=None)    # pipe → role=void solid (ADR 0097)
add_void_loft(sections, *, make_solid=True, make_ruled=False, label=None)
```
`as_void=True` stamps `role="void"` on an ordinary OCC volume/face — there is
no Void solid type. Subtract before mesh via `boolean.cut` or
`boolean.apply_voids`; leftover void tools fail loud at `generate()`.
Open polylines whose untreated corners turn >30° emit
`WarnGeomSharpPolylineCorner` (OCC pipe kink); closed profiles do not warn.
`# src/apeGmsh/core/_model_geometry.py:1147 (add_polyline), :3197 (add_void_sweep), :3286 (add_void_loft)`

Cutting / slicing (auto-sweep dangling orphans internally — see sweep below):

```
slice(target=None, *, axis: 'x'|'y'|'z', offset=0.0, point=None, dim=1|2|3|'all', classify=False, label=None, tolerance=None)
#   target renamed from solid (now any-dim); offset XOR point; dim='all' = every maximal entity (volumes / shells / curves)
cut_by_surface(solid, surface, *, keep_surface=True, remove_original=True, label=None, tolerance=None)
cut_by_plane(...)   add_axis_cutting_plane(...)   sweep / replace_line(...)
```
`# src/apeGmsh/core/_model_geometry.py:2094 (slice), :1701 (cut_by_surface)`

**Orphan-geometry sweep** (PR #378). Slice/cut/fragment leave dim≤2
fragments bounding no volume; these methods inspect/clean them. An
entity in ANY physical group, apeGmsh label, or `_metadata` is
PROTECTED (3-channel `_user_intentional`). Distinct from the unrelated
`get_fem_data(remove_orphans=...)` kwarg (which drops mesh NODES):

```
g.model.geometry.find_orphans() -> dict[int, list[int]]      # {0:[],1:[],2:[]}; non-mutating
g.model.geometry.remove_orphans(*, dry_run=False) -> dict    # dry_run=True == find_orphans()
g.model.geometry.find_stale_metadata() -> list[(dim,tag)]    # CLOSED-world (only _metadata keys)
g.model.geometry.validate_pre_mesh(*, strict=False) -> None  # raises GeometryValidationError
```
`# src/apeGmsh/core/_model_geometry.py:2209/2228/2254/2285`
`# verified: tests/test_geometry_topology.py::TestFindOrphansDryRun::test_sweep_dangling_dry_run_does_not_modify`

`validate_pre_mesh()` default `strict=False` is **closed-world**
(stale-metadata only) **plus** an unapplied-void check (ADR 0097), and
is **auto-invoked by `g.mesh.generation.generate()`**.
`strict=True` is **open-world** (`find_orphans`) — opt-in only; never
auto-wired (it broke 63 raw-gmsh tests). Slivers in raw `gmsh.model.*`
geometry are legitimate, so open-world checks would false-positive.
Typed warnings/errors:
`from apeGmsh.core._geometry_errors import GeometryValidationError, WarnGeomCoincidentFace, WarnGeomOneSidedCut, WarnGeomSharpPolylineCorner`
(warnings subclass `UserWarning`; silence with `warnings.simplefilter('ignore', ...)`).
`# verified: tests/test_geometry_topology.py::TestValidatePreMesh::test_validate_pre_mesh_default_passes_on_clean_model`
`# verified: tests/test_geometry_topology.py::TestFindStaleMetadata::test_clean_model_has_no_stale_metadata`
`# verified: tests/test_void_cut.py`

### `g.model.boolean` — boolean ops (`_Boolean`)

```
fuse(objects, tools=None, *, remove_objects=True, remove_tools=True)
cut(objects, tools, *, remove_objects=True, remove_tools=True)
apply_voids(host, *, remove_object=True, remove_tool=True, sync=True, label=None, tolerance=None)
#   subtract every unapplied role=void tool at the host's dim (ADR 0097)
intersect(objects, tools, *, remove_objects=True, remove_tools=True)
fragment(objects, tools, *, dim=3, remove_object=True, remove_tool=True, cleanup_free=True, sync=True, tolerance=None)
conformal(*, dims=None, tolerance=None, sync=True)
```
`fragment`'s `cleanup_free=True` runs the topology sweep when volumes
exist (skipped in 2D-only models). `# src/apeGmsh/core/_model_boolean.py:264 (cut), :296 (apply_voids)`
`conformal` is a convenience alias delegating to
`g.model.queries.make_conformal` — fragments *all* entities against each
other (whole-model weld) rather than one object/tool pair.

### `g.model.transforms` — rigid-body & generative ops (`_Transforms`)

```
translate(tags, dx, dy, dz, *, dim=3, sync=True)
rotate(tags, angle, *, ax=0, ay=0, az=1, cx=0, cy=0, cz=0, dim=3, sync=True)   # radians
scale(tags, sx, sy, sz, *, cx=0, cy=0, cz=0, dim=3, sync=True)
mirror(tags, a, b, c, d, *, dim=3, sync=True)     copy(tags, *, dim=3, sync=True)
extrude(tags, dx, dy, dz, *, dim=2, num_elements=None, heights=None, recombine=False, sync=True) -> list[DimTag]
revolve(tags, angle, *, x=0, y=0, z=0, ax=0, ay=0, az=1, dim=2,
        num_elements=None, heights=None, recombine=False, sync=True) -> list[DimTag]   # radians
sweep(profiles, path, *, dim=2, trihedron="DiscreteTrihedron", label=None, sync=True)
thru_sections(wires, *, make_solid=True, make_ruled=False, max_degree=-1, continuity="",
              parametrization="", smoothing=False, label=None, sync=True)
```
`tags` takes an int / label / PG name / `(dim, tag)` / a list of any mix;
`dim=` is only the fallback for bare ints. Everything after the leading
positionals is **keyword-only**: the gmsh-style positional
`revolve(dimtags, x, y, z, ax, ay, az, angle)` raises `TypeError`. A
quarter turn of surface `"profile"` about the global z axis through the
origin is `revolve("profile", math.pi / 2, x=0, y=0, z=0, ax=0, ay=0, az=1)`.
`# src/apeGmsh/core/_model_transforms.py (revolve, extrude, rotate)`

### `g.model.io` — CAD I/O + health diagnostics (`_IO`)

```
diagnose(*, warn=False) -> ImportHealth          # NON-mutating health scan; never heals
load_step(path, *, highest_dim_only=False, heal=False, dedupe=False, fuse=False, label=None, sync=True)
load_iges(path, *, highest_dim_only=False, heal=False, dedupe=False, fuse=False, label=None, sync=True)
load_brep(path, *, highest_dim_only=False, heal=False, dedupe=False, fuse=False, label=None, sync=True)  # OCC native
load_dxf(path, *, point_tolerance=1e-6, create_physical_groups=True, sync=True)
heal_shapes(tags=None, *, dim=3, tolerance=1e-8, fix_degenerated=True, fix_small_edges=True,
            fix_small_faces=True, sew_faces=True, make_solids=True, sync=True) -> _IO
save_step(path, dimtags=None)        save_msh(path)
```
`# src/apeGmsh/core/_model_io.py:801 (diagnose), :587 (load_step), :660 (load_brep), :707 (heal_shapes)`

`ImportHealth` (frozen dataclass): `.n_solids`, `.is_suspect` (True iff
short_edges or tiny_faces — slivers; a surface-only import does NOT
trip), `.suggested_tolerance`, `.advisory()`.

**`heal=True` / `heal='auto'` on import is scale-aware** (~1e-6·bbox
diagonal) — a behaviour change: the old absolute 1e-8 was a no-op on
mm/m models, so `heal=True` now actually heals (and renumbers).
`heal_shapes(...)` called *directly* still defaults to the legacy 1e-8.
Raw imports auto-fire `WarnGeomImportHealth` (a `UserWarning`,
`from apeGmsh.core._geometry_errors import WarnGeomImportHealth`) when
slivers appear.

**Imports default to `highest_dim_only=False`:** every shape and every dim
comes back (each tag once), so frame + shell models (shells plus free beam /
column curves) keep their frame; `label=` / `heal=` act on the shapes, not
their sub-entities. `highest_dim_only=True` drops free lower-dim shapes.
Sewing drops every free curve, so
`heal_shapes()` on such a model heals without sewing and fires
`WarnGeomHealSkipsSewing`. An explicit `tags=` list is healed one entity
at a time and never sews.
`# verified: tests/test_heal_free_curves.py::test_heal_everything_keeps_the_free_column_and_warns`
`# verified: tests/test_import_health.py::test_diagnose_clean_box`
`# verified: tests/test_import_health.py::test_load_step_heal_auto_uses_scale_aware_tolerance`

### `g.model.queries` — introspection (`_Queries`)

```
bounding_box(dim=-1, tag=-1)         center_of_mass(dim, tag)        mass(dim, tag)
boundary(dimtags, *, oriented=True, recursive=False)
adjacencies(dim, tag)                entities_in_bounding_box(xmin, ..., zmax, *, dim=-1)
registry                              # dict[(dim, tag)] -> kind
remove(dimtags, *, recursive=False)  remove_duplicates()   make_conformal()   fragment_all()
```

### `g.model.select(...)` — fluent CAD-entity selection

The single entity-selection surface (the former
`g.model.selection.select_*` composite was removed). Resolves
`target` label → PG → part, then chains spatial verbs; terminals turn
the selection into a label/PG without raw tags:

```python
(g.model.select("block", dim=3)        # or select(None, dim=2) for "all surfaces"
   .in_box((xmin, ymin, zmin), (xmax, ymax, zmax))   # two 3-tuples lo, hi — NOT 6 numbers
                                       # .in_sphere/.on_plane/.crossing_plane/.nearest_to/.where
   .to_label("loaded_faces"))           # or .to_physical("BC") / .to_dataframe() / .result().tags()
```
`# src/apeGmsh/core/Model.py:152`, `src/apeGmsh/core/_selection.py (in_box(lo, hi))` — verbs compose with `|` `&` `-` `^`.
The entity family's box is closed `[lo, hi]` and rejects `inclusive=`
(see gotchas.md, "`in_box` is half-open").

---

## `g.mesh` — meshing

`g.mesh.viewer()` (apeGmshViewer on a temporary `model.h5`) and `g.mesh.render(...)`
are the flat entry points (there is no `g.mesh.results_viewer`; the
viewer for results is apeGmshViewer, `viewer.md`). Everything
else lives in sub-composites: `generation`, `sizing`, `field`,
`structured`, `editing`, `queries`, `partitioning`, `recipe`.

### `g.mesh.generation` — (`_Generation`)

```
generate(dim=3)        set_order(order)   # 1 or 2
refine()               optimize(method="Netgen", dim=-1)
set_algorithm(tag, algo, *, dim=2)   # tag: int, label or PG name; dim=3 is global
```
`Algorithm2D` / `Algorithm3D`: `from apeGmsh import Algorithm2D, Algorithm3D`.

### `g.mesh.sizing` — (`_Sizing`)

```
set_global_size(size)           set_size_global(min=None, max=None)
set_size(dim, tags, size)       set_size_all_points(size)
set_size_callback(func)         set_size_by_physical(pg_name, size, *, dim=None)
set_size_sources(*, from_points=True, from_curvature=False, ...)
```

### `g.mesh.field` — (`FieldHelper`) — fluent size fields

```python
f_d = g.mesh.field.distance(curves=["crack", "notch"])   # also surfaces= / points=; labels, PGs or tags
f_t = g.mesh.field.threshold(distance_field=f_d, size_min=0.1, size_max=2.0, dist_min=1.0, dist_max=10.0)
g.mesh.field.set_background(f_t)
# Also: box(...) / math_eval("0.1 + 0.01 * F1") / boundary_layer(...) / minimum([f1, f2])
```

### `g.mesh.structured` — (`_Structured`)

```
set_transfinite_curve(tag, n_nodes, *, mesh_type="Progression", coef=1.0)   # tag: int, label/PG name, or a list
one_element_per_curve(*labels)           # each named curve -> exactly 1 element (2 nodes); chains
#   no labels = every FREE curve; skips curves a definition references and warns CurvesSkippedWarning
#   (apeGmsh.mesh). A named curve bounding/embedded in a surface, or tied into a host, raises ValueError.
set_transfinite_surface(tag, *, arrangement="Left", corners=None)
set_transfinite_volume(tag, *, corners=None)
set_transfinite_automatic(dimtags=None, corner_angle=2.35, recombine=False)
set_recombine(tag, *, dim=2, angle=45)   # BEFORE generate(): request quads
recombine()                              # AFTER generate() only; warns on an empty 2-D mesh
set_smoothing(dim, tag, num_steps)   set_compound(dim, tags)

build_graded_box(*, extent=(bx,ly,hz), footprint=(B,L), h, l_mech, d_mech, r,
                 orientation=0.0) -> list[int]   # 18 sub-volume tags
```
`# src/apeGmsh/mesh/_mesh_structured.py:501`

`build_graded_box` is the only `structured` verb that **creates
geometry** — a 3x3x2 arrangement of boxes, fragmented conformal,
centred on the origin in plan and hanging below `z = 0`. It gives a
soil box a uniform "mechanism block" at cell `h` around the footprint
and a geometric growth ratio `r` per cell out to the boundary. `h` must
divide `B` and `L` **exactly** (else `ValueError`) — that is what puts a
mesh line on each footprint edge. `l_mech` (lateral, from the footing
edge) and `d_mech` (depth) round to whole cells; the block must fit
strictly inside the domain. `orientation` rotates the whole grid about
`z` in **degrees**, rigidly, so counts are identical at every angle.
Sets the constraints only — call `generate()` yourself.
`# verified: tests/test_structured_graded_box.py::test_coarse_case_counts_match_the_layout_law`
`# verified: tests/test_structured_graded_box.py::test_footprint_edges_are_mesh_lines`

### `g.mesh.editing` — (`_Editing`)

```
embed(source_dimtags, into_dim, into_tag)        set_periodic(dim, dst_tags, src_tags, affine)
reverse(dim, tags)   relocate_nodes()   remove_duplicate_nodes()   remove_duplicate_elements()
affine_transform(matrix4x4, dim=-1, tag=-1)      import_stl(...)   classify_surfaces(...)   create_geometry()
crack(...)           clear()

split_higher_order_lines(physical_group, *, policy: 'forbid'|'split'|'constrain', dim=1) -> _Editing
```
`# src/apeGmsh/mesh/_mesh_editing.py:593`

`split_higher_order_lines` demotes 2nd-order Line3 → 2× Line2 in place
on named PG(s) so the beam-column bridge (which hard-rejects 3-node
beams) accepts a 2nd-order continuum mesh. `policy` is **required**
(no default — destructive). Call **AFTER `generate()`, BEFORE
`get_fem_data()`/partition**, never in a stage block. `policy='split'`
mutates live gmsh and invalidates any prior FEMData snapshot.
`policy='forbid'` raises `RuntimeError` if any Line3 present;
`policy='constrain'` raises `NotImplementedError` (reserved).
`# verified: tests/test_mesh_editing_split_higher_order_lines.py::TestSplit::test_split_replaces_line3_with_line2_pair`
`# verified: tests/test_mesh_editing_split_higher_order_lines.py::TestValidation::test_invalid_policy_raises_value_error`

### `g.mesh.queries` — (`_Queries`)

```
get_nodes(dim=-1, tag=-1, *, includeBoundary=True) -> dict
get_elements(dim=-1, tag=-1) -> dict     get_element_properties(element_type) -> dict
get_fem_data(dim=None, *, remove_orphans=False) -> FEMData    # the broker snapshot — see fem-broker.md
get_element_qualities(element_tags, quality_name="minSICN") -> ndarray
quality_report(element_tags=None, *, quality_name="minSICN", ...) -> DataFrame
```
`# src/apeGmsh/mesh/_mesh_queries.py:122`. `get_fem_data` is the
**two-stage pipeline rendezvous**: `g.loads`/`g.masses`/`g.constraints`
are *declared* pre-mesh, then *resolved* here into the returned
`FEMData`. Call after `generate()`. (Per-node ndf is not declared here —
the bridge infers it; see the ndf row below.)

### `g.mesh.partitioning` — (`_Partitioning`)

```
partition(num_parts, *, algorithm="metis")    unpartition()
renumber(dim=2, *, method="rcm", base=1) -> RenumberResult     # method: simple|rcm|hilbert|metis
```
After `renumber(...)` Gmsh node tags ARE dense solver-ready ints from
`base`. (Renumber is for dense 1-based tags, NOT bandwidth — OpenSees'
numberer handles bandwidth.)

### `g.mesh.recipe` — one-call meshing (`_Recipe`, ADR 0059)

Whole-model or targeted meshing in one call — sets up size fields + (for
structured) transfinite + recombine, then generates. Each returns the recipe
(chainable). Targeted calls **compose** (size field, no generate); whole-model
calls **generate** immediately (`generate=None` default keys off scope).

```
unstructured(target=None, *, max_size=None, min_size=0.0, dim=None, generate=None)
structured(target=None, *, size=None, n=None, recombine=True,
           fallback="unstructured"|"warn"|"strict", dim=None, generate=None)
check() -> _Recipe       # run the mixed quad/tri interface guard without generating
```
`# src/apeGmsh/mesh/_mesh_recipe.py:79 (unstructured), :167 (structured), :275 (check)`

```python
g.mesh.recipe.unstructured(max_size=0.3)        # whole model → generates
g.mesh.recipe.unstructured("region", max_size=0.12)   # targeted → composes
g.mesh.recipe.unstructured()                    # zero-arg heuristic: max_size = bbox_diag/20
g.mesh.recipe.structured(n=4)                   # whole model, hex, recombined
g.mesh.recipe.structured("soil", n=8, recombine=False)   # structured tris/tets
```

Targeted region sizing uses **Constant + Min fields** (not per-point
characteristic lengths, which bleed across shared corners). The mixed quad/tri
interface guard (`MeshRecipeError` — recombined-structured volume meeting an
unstructured neighbour, no gmsh pyramid transition) fires **only on the recipe
path**, never in a raw `g.mesh.generation.generate()`. `fallback="strict"`
raises on non-decomposable transfinite entities; `"warn"` skips them;
`"unstructured"` (default) gives skipped entities a region size field so a mesh
always results. `from apeGmsh.mesh._mesh_recipe import MeshRecipeError`.

---

## `g.physical` — solver-facing named groups

```
add(dim, tags, *, name="", tag=-1)
add_point / add_curve / add_surface / add_volume(tags, *, name="", tag=-1)
from_label(name, *, dim=None, tag=-1)        from_labels(*names, dim=None)      # promote labels -> PG
entities(name, *, dim=None) -> list[Tag]     get_tag(dim, name)   get_name(dim, tag)
get_all(dim=-1) -> list[DimTag]              get_entities(dim, tag) -> list[Tag]
get_groups_for_entity(dim, tag)              get_nodes(dim, tag)
set_name / remove_name / remove / remove_all   summary() -> pd.DataFrame
```

## `g.labels` — Tier-1 naming (geometry-time)

Labels are stored prefixed `_label:` so they never clash with
user-authored PGs.

```
add(dim, tags, name) -> int                  entities(name, *, dim=None) -> list[Tag]
get_all(*, dim=-1) -> list[str]              has(name, *, dim=None) -> bool
labels_for_entity(dim, tag) -> list[str]     reverse_map(*, dim=-1) -> dict[DimTag, str]
remove(name, *, dim=None)   rename(old, new, *, dim=None)
promote_to_physical(name, *, pg_name=None, dim=None) -> Tag  # label -> solver-visible PG;
    # an existing pg_name at the same dim merges (union, like physical.add);
    # at another dim it raises ValueError (#1332)
```

## Per-node DOF count — inferred + `ops.ndf` (ADR 0048/0049)

Per-node `ndf` is **inferred** from the declared element classes on the bridge
(the old `g.node_ndf` session composite was removed). Declare elements + `ndm`;
each node's `ndf` resolves from its incident elements and emits a `-ndf K`
token (elided when it equals the `ops.model` envelope). For an **element-less**
decoupled node only, state it explicitly:

```
ops.ndf(target, *, ndf: int)   # target = g.decouple_node handle OR int tag
                               # fails loud on a mesh / element-touched node
```
`# src/apeGmsh/opensees/apesees.py (apeSees.ndf); build/ (resolve_ndf_overlay, G1–G3)`

## `g.sections` — section-geometry builder (`SectionsBuilder`)

Builds section geometry directly in the session, returning an
`Instance`. Profile/solid/shell verbs:

```
W_solid / W_shell(bf, tf, h, tw, length, *, anchor="start", align="z", label=..., lc=..., translate=..., rotate=...)
rect_solid / rect_hollow / pipe_solid / pipe_hollow / angle_solid / channel_solid / tee_solid(...)
```
`# src/apeGmsh/sections/_builder.py:250 (W_solid), :739 (W_shell), :362+ (others)`

Flat-face siblings (ADR 0078 — cross-section faces for the analyzer;
no `length`/`anchor`/`align`; in-plane `translate=(dx, dy)` + scalar
`rotate` degrees; auto-PG named after `label`; return `Instance`):

```
W_face(bf, tf, h, tw, *, label=..., lc=..., translate=(0, 0), rotate=None)
rect_face(b, h) / rect_hollow_face(b, h, t) / pipe_face(r) / pipe_hollow_face(r, t)
angle_face(b, h, t) / channel_face(bf, tf, h, tw) / tee_face(bf, tf, h, tw)
```

Composite sections: material PGs must PARTITION the face — carve the
inner shape out first (`g.model.boolean.cut(outer.entities[2],
inner.entities[2], dim=2, remove_tool=False)`), then
`g.parts.fragment_pair(...)` for conformity (overlap + fragment alone
double-covers the inner region in both PGs and the analyzer raises).

## `SectionProperties` — cross-section analyzer (ADR 0078)

Standalone broker over a meshed 2-D face (sibling of `Results` /
`apeSees`, NOT a session composite). Mesh the face (`generate(dim=2)`,
`set_order(2)` for warping-grade accuracy), then:

```python
from apeGmsh import SectionProperties
from apeGmsh.sections import SectionMaterial
sec = SectionProperties(fem, materials={"pg": SectionMaterial(E=..., nu=..., fy=..., density=..., G=...)},
                        name="handle", disconnected="raise")  # or "sum"
sec.geometric()   # A, centroid, EIxx_c…, principal axes, Z moduli
sec.warping()     # GJ, shear centre, EGamma, GAs_* (FE solve, memoized)
sec.plastic()     # plastic centroids, Mp_*, shape factors (needs fy)
sec.stress(N=, Vx=, Vy=, Mxx=, Myy=, Mzz=).plot("von_mises")
sec.summary(); sec.plot_section()
```

Naming law: rigidity-form fields (`EA`, `EIxx_c`, `GJ`, `GAs_y`,
`Mp_xx`) always valid; unprefixed accessors (`Ixx_c`, `J`, `As_y`,
`Sxx`) divide by the single modulus and raise `CompositeSectionError`
on composites — use `transformed(e_ref=...)`. Ratio quantities
(`rx/ry/r11/r22`, `alpha_x/alpha_y`) are reference-free, valid always.
Omit `materials=` entirely for geometric-only mode (classic numbers).

## `SectionDocument` — declarative sections + builder (ADR 0080)

Versioned JSON describing one section, built in code (the Qt builder
left in V5).

```python
from apeGmsh.sections import (
    SectionDocument, moment_curvature, handoff_snippet,
)
doc = SectionDocument.new(name="col500", kind="fiber")   # or "continuum"
doc.set_material("bars", uniaxial=("Steel01", {"fy": 420.0, "E": 200e3, "b": 0.01}))
doc.add_template("rc_rect_column", materials={"concrete": "c", "bars": "bars"},
                 b=500.0, h=500.0, cover=40.0, bars_x=4, bars_y=4, bar_area=491.0)
doc.save("col500.section.json"); doc.build()      # -> FiberRecipe / SectionProperties
sec = doc.to_section(ops)                          # bridge handoff
mc = moment_curvature(doc, axis="z", kappa_max=8e-5, n_steps=60, axial=-1500e3)
```

Continuum lane: `add_shape/add_polygon` + **`add_embed(outer, inner)`**
(the composite primitive — cut-then-fragment in one step, so the
double-cover trap above is unrepresentable) + `set_mesh(lc=, order=2)`
+ `add_bar`/`add_bar_line` overlay. Fiber lane: patches / layers /
points / RC templates (`cover` is to the BAR CENTRE; `bars_x`/`bars_y`
INCLUDE corners → 4/4 is 12 bars). `moment_curvature` wipes the global
OpenSees domain and must stay on the calling thread. Full contract:
`section-properties.md` §10.

OpenSees handoff (single lowering owns authoring x≡local z, y≡local y →
`Ixx_c→Iz`, `Iyy_c→Iy`, `As_y/A→alphaY`, `As_x/A→alphaZ`):

```python
girder = p.section.ComputedSection(analysis=sec)        # lazy, resolves at emit
col    = p.section.ComputedSection(analysis=sec, E=200e3, G=76.9e3)  # composite: refs REQUIRED
es     = sec.to_elastic_section(E=..., G=..., ndm=3)    # eager ElasticSection; ndm=2 for 2-D form
```

`ComputedSection` slots into `Lobatto(section=...)`, `Aggregator`,
element `section=` fields unchanged; N references = one memoized solve;
deck line is byte-identical to a hand-typed `ElasticSection`.
**Full reference (naming law, disconnected policy, stress signs,
inspector, pitfalls): `section-properties.md`.**
`# src/apeGmsh/sections/_analysis.py, _lowering.py; opensees/section/computed.py`

## `g.parts` — multi-part assembly

`Part("name")` is a lightweight standalone session
(`begin()` / `save("x.step")` / `end()`). `g.parts` imports those STEPs
back and tracks label↔entity membership through fragmentation.

```
instances() -> dict[str, Instance]    part(label) -> Part    get(label) -> Instance   labels() -> list[str]
register(label, dimtags) -> Instance  from_model(label, dimtags_or_model, ...) -> Instance
add(part, *, label=None, translate=None, rotate=None, ...)
import_step(path, *, label=None, translate=(0,0,0), rotate=None, highest_dim_only=False,
            heal=False, dedupe=False, properties=None) -> Instance
build_node_map(*, conformal=True) -> dict[str, set[int]]    build_face_map(...) -> dict
rename(old, new)   delete(label)   fragment_all()   fuse_group(label, ...)
```
`import_step` gained scale-aware `heal=`/`dedupe=` (same semantics as
`g.model.io.load_step`). `# src/apeGmsh/core/_parts_registry.py:793`

## `g.constraints` — solver-agnostic MP constraints

Every method returns a `ConstraintDef`; resolution happens in
`get_fem_data(...)`. The first two args are **label names**; their kwarg
names are `master_label`/`slave_label` (and `host_label`/`embedded_label`
for `embedded`) — **except** `node_to_surface*`, which take bare
`master`/`slave`. These now EMIT (see note below), so declare them once —
don't hand-write the deck.

A target gives the nodes of its own elements and no others, embedded lines,
walls and points included, before and after `partition()`,
`remove_duplicate_nodes()` and `crack()`. This holds for `g.constraints`,
`g.embed` and `g.reinforce`. An entity without elements warns
(`TargetWithoutElementsWarning`) where nodes are needed, and raises where
elements are needed or the mesh is partitioned. One exception: a slave **curve**
of `contact`, `contact_plane` or `interface` leaves out a node that Gmsh puts on
another entity. That is meant for curves built by hand, but such a slave curve
also misses, without a warning, a corner after `remove_duplicate_nodes()` or
`crack()`, and an end in a mesh without recorded curve ends (`.msh` 2.2, STKO
import).
<!-- verified: tests/test_target_nodes_constraints.py::test_a_verb_binds_the_nodes_of_the_targets_elements -->

```
equal_dof(master_label, slave_label, *, master_entities=None, slave_entities=None, dofs=None)
periodic(master_label, slave_label, *, axis="x"|"y"|"z", dofs=None, tolerance=1e-6)
#   opposite sides (column Left/Right, box faces): pairs nodes whose coords OFF axis
#   match -> one equalDOF per pair; any unmatched / doubly-matched node raises.
rigid_link(master_label, slave_label, *, link_type="beam"|"bar"|"rotBeam")
rigid_diaphragm(master_label, slave_label, *, master_point=None, plane_normal=(0,0,1),
                constrained_dofs=None, plane_tolerance=1.0, name=None)
#   master_point omitted: master_label must be ONE node; it is the master and the
#   plane point (0 or several nodes -> ValueError). Given: plane through the point,
#   master = nearest plane node. A plane with no master or no slave is refused.
penalty(master_label, slave_label, *, stiffness=1e10, dofs=None)
rigid_body(master_label, slave_label, *, dofs=None)
tie(master_label, slave_label, *, ..., tolerance=1.0, stiffness="auto", enforce="penalty",
    control=None, method="collocation"|"mortar", outward=None)   # method= ADR 0086
tied_contact(master_label, slave_label, *, ..., stiffness="auto", enforce="penalty", control=None)
embedded(host_label, embedded_label, *, tolerance=0.0, stiffness="auto")
#   tolerance = barycentric excess allowed; 0.0 = strictly inside (a node on a host
#   face passes). An off-host node raises ValueError; widen it only on purpose.
#   stiffness="auto" (default) resolves at emit: K = 1e3·E_host·L_char from the
#   declared element materials — fails loud (BridgeError) if no material with .E
#   touches the master nodes. A NUMBER is unit-sensitive (the old 1e18 default
#   stalled Newton in N/mm/MPa; 1e10–1e12 converge — records still carrying 1e18
#   warn at emit). A tie resolving 0 records RAISES ValueError; partial warns.
node_to_surface / node_to_surface_spring(master, slave, *, ...)   # phantom nodes — bare master/slave

# Fork contact (ADR 0073) — face-to-face NTS/mortar; resolves to fem.elements.contacts:
contact(master, slave, *, formulation="nts"|"mortar", kn=None, kt=None, mu=None,
    eps_n=None, eps_t=None, cohesion=None, tau_max=None, aug_tol=None, max_aug=None, ngp=None,
    tie=False, thickness=None,                    # thickness = 2D MORTAR plane-model h (-thickness); NTS + 3D refused
    outward=None,                                 # 3D (ox,oy,oz) | 2D (ox,oy) — REQUIRED on a FLUSH 2D interface;
                                                  # outward="winding" = declare the side by chain travel (2D NTS ONLY)
    soft=None, visc=None, consistent_tan=False, geom_tan=False,
    cell=None,                                    # broad-phase spatial-hash cell scale (-cell), both formulations
    edge_edge=False, edge_kn=None, edge_band=None,  # perpendicular edge-edge fallback (-edgeedge) — MORTAR-ONLY
    edge_mu=None, edge_kt=None, edge_cohesion=None, edge_tau_max=None,
    edge_consistent_tan=False, edge_soft=None, edge_alm=False, edge_aug_tol=None,
    master_entities=None, slave_entities=None, name=None)
contact_plane(slave, *, normal, point, kn, visc=None, soft=None,   # rigid analytical plane (fork contactPlane)
    slave_entities=None, name=None)               # frictionless, no master mesh; kn REQUIRED (no "auto")
#   2D: normal/point are 2-vectors, slave is the meshed dim-1 boundary PG (a dim-2 PG is refused);
#   z-padded and emitted as the fork's permanently-valid 9-arg form. Only lane keeping ndf >= ndm.

# Coincident-pair interface springs (ADR 0093) — stock OpenSees zeroLength, no fork needed;
# resolves to fem.elements.interfaces. Bare master/slave (NOT master_label/slave_label):
interface(master, slave, *, normal, tangential, thickness, tolerance=1e-6, slave_ndf=None,
    master_entities=None, slave_entities=None, name=None)
#   normal=NormalLaw(kind="ent"|"epp_gap"|"elastic", k_per_area, tau_b_n=None, gap=None)
#   tangential=TangentialLaw(kind="epp"|"elastic", k_per_area, tau_b=None)
#   from apeGmsh import NormalLaw, TangentialLaw

# Fork coupling elements (RBE2 / RBE3) — shared control knobs:
kinematic_coupling(master_label, slave_label, *, master_point=(0,0,0), dofs=None,   # RBE2 → LadrunoKinematicCoupling (tag 33012)
    k=None|"auto", k_alpha=None, host=None, kr=None,
    enforce="penalty"|"al", bipenalty_dtcr=None, bipenalty_wcap=None, absolute=False, name=None)
distributing_coupling(master_label, slave_label, *, master_point=(0,0,0),  # RBE3 → LadrunoDistributingCoupling (tag 33011)
    weighting="uniform"|"area"|"footprint", footprint=None, k=None|"auto", k_alpha=None, host=None, kr=None,
    enforce="penalty"|"al", bipenalty_dtcr=None, bipenalty_wcap=None, absolute=False, name=None)
#   master_label / slave_label may be a labelled g.decouple_node (string label=
#   or the handle) — resolve binds the singleton tag; no post-mesh retarget.
#   Other constraint kinds refuse a decoupled role at declare (ADR 0049 OQ2).
list_defs() / list_records() / clear()
```
`# src/apeGmsh/core/ConstraintsComposite.py:2121 (kinematic_coupling), :2404 (distributing_coupling)`

**RBE2 vs RBE3.** `kinematic_coupling` (RBE2) rigidly drives the slave set from
the reference node with correct moment-arm transport (`u_i = u_R + θ_R × d_i`).
`distributing_coupling` (RBE3) makes the reference a weighted-average rigid-body
fit of the independents and **adds no stiffness** (set stays flexible).
`weighting="area"` is tributary-area over the slave surface (requires meshed
faces). `weighting="footprint"` with `footprint=[(x, y, z), ...]` (a convex
planar polygon) weights each node by its share of the faces' overlap with the
polygon, and keeps only the nodes with a share: a uniform pressure over the
footprint, which need not follow the mesh. Coupling knobs (commit `818b91eb`): `k="auto"` scales the penalty off
the host element diagonal (`K_t = k_alpha·max|K_host|`, needs `host=`); `host=`
is the **FEM element id** (the bridge translates to the ops tag at emit);
`bipenalty_wcap` sets bipenalty via host frequency (needs `host=`, exclusive
with `bipenalty_dtcr`). Both elements are **Ladruno-fork-only** — stock OpenSees
fails loud at the element line. Under partitioned/MPI emit, RBE2 routes to a
single canonical rank owning all slaves (raises if no rank owns the full set);
RBE3 can distribute across ranks. Work-point BCs: `h = g.decouple_node(...,
label="work_pt")` → `kinematic_coupling(h, "end_face", ...)` (or
`master_label="work_pt"`) → `ops.ndf(h, ndf=6)` → `ops.fix` / loads on
`h.tag` after `get_fem_data`.

**Tied-interface `enforce=` routes (ADR 0068).** `tie` / `tied_contact` pick
how the interface is enforced:

| `enforce=` | Emits | Notes |
|---|---|---|
| `"penalty"` (default) | `ASDEmbeddedNodeElement` | tunable `stiffness` / `stiffness_p` / `rotational` / `pressure` |
| `"penalty_al"` | `LadrunoEmbeddedNode` (fork) | penalty + augmented-Lagrange + bipenalty, translations-only; knobs via `control=CouplingControl(...)` |
| `"equation"` | `equationConstraint` | exact, handler-enforced, translations-only; **no** penalty knobs. Handler auto-picks `Lagrange` (implicit) / `LadrunoProjection` (explicit, fork) |

`enforce="equation"` ties replicate on every rank owning a slave or any
master (rigidDiaphragm rule), recover tie forces
(`apeSees.ladruno_projection_tie_force(node, dof)` or recorder
`constraintTieForce`), and fail loud under `Transformation`/`Auto`.

**Tie weight `method=` (ADR 0086).** Orthogonal to `enforce=`:
`method="collocation"` (default) projects each slave node onto one master
face; `method="mortar"` integrates the interface over the slave/master facet
overlaps with a dual biorthogonal slave basis — **the fix for
order-mismatched interfaces** (hex20 faces on hex8: collocation
over-constrains the quadratic side), and master/slave symmetric. Requires
`enforce="equation"` (v1) and a flat, coincident, convex interface
(`tolerance` = out-of-plane gap allowance); tri6 SLAVE facets refused (swap
sides — tri6 master is fine). Works on composed assemblies (chain phase
pulls BOTH face sets from the broker's dim-2 groups — extract parts with
`dim=None`). Fail-loud end-to-end (`MortarTieError` — never a silent
zero-record tie); `outward=` only when the master facet winding cancels.
The mortar math is apeGmsh-side numpy (`_kernel/resolvers/_mortar.py`) —
the fork's `LadrunoTie -mortar` is tri3/quad4-only and NOT the emit target.

**Fork contact + embed (ADR 0073, fork-run-only).** `g.constraints.contact`
is face-to-face NTS (node-to-segment penalty) / mortar (segment-to-segment
ALM) contact; `soft`/`visc`/`consistent_tan`/`geom_tan` are the explicit /
stabilisation extensions (PR #744); `cell=` scales the broad-phase
spatial-hash bucket (`-cell`, performance knob, both formulations, #760);
`edge_edge=True` + the `edge_*` knobs enable the perpendicular **edge-edge
fallback** (`-edgeedge`, **mortar-only**, #766). `g.constraints.contact_plane`
is a rigid analytical-plane contact (`contactPlane`, #761): the slave surface
contacts a fixed infinite plane (`normal` + `point`) — frictionless, no master
mesh, `kn` required; use it for a rigid floor/wall. Staged-partitioned
`contact_plane` fails loud (#768). `g.embed(host, nodes, *, k=, k_alpha=,
enforce="penalty"|"al", explicit=False, dtcr=, staged=True, ...)` is a
node-to-host embed tie (`LadrunoEmbeddedNode`). All **emit on any build but
run only on the Ladruno fork**. A mortar mesh-tie is
`contact(formulation="mortar", tie=True, outward=...)` (`outward=` is
**required**; there is no `mortar()` verb). Contact records persist to
the neutral `model.h5` (`/contacts`, base schema 2.21.0; `cell` 2.23.0,
edge-edge fields 2.25.0); contact planes to `/contact_planes` (2.24.0); embed
ties to `/embed_ties` (2.22.0).

**2D contact (fork ADR-85 adoption).** All three lanes work in a plane model;
the fork routes on node COORDINATES (apeGmsh emits exactly `ndm` per node), not
on interpreter `ndm`. A 2D contact surface is a meshed **dim-1 PG** — naming the
dim-2 plane PG is refused by name (it would collect the continuum's own
elements). `-master 2` / `-slave-segments 2` take a flat **stride-2 pair list
chained head-to-tail** (3 segments = SIX tags); the 4-tag shorthand is silently
legal fork-side and declares a HOLED surface, so apeGmsh walks the chain from
the meshed PG's edge connectivity on both sides — unreachable by construction.
**Orientation:** the fork's 2D lanes take one interface-level centroid vote,
ambiguous when the surfaces are FLUSH — which in 2D is the workhorse case
(masonry joint, footing on soil), so apeGmsh refuses it by name. Fix with
`outward=(ox, oy)` (both formulations) or `outward="winding"` (**NTS only** —
the fork's 2D mortar lane runs no chain-integrity scan, so a flush MORTAR
interface always needs the vector and a curved/closed MORTAR master stays
undeclarable). Winding means *the slave lies to the LEFT of chain travel*; it
is the only thing that orients a curved or closed master. A **wrong-side**
master (facing away from its slave) is refused by apeGmsh on BOTH lanes — the
fork's vote picks only a sign, so nothing downstream would catch it.
**`thickness=h`** is mortar-only and scales the EXPLICIT `eps_n`/`eps_t`/`visc`/
`cohesion`/`tau_max`/tie stiffness **once**; `eps_n="auto"` is deliberately NOT
h-scaled (it already absorbs the element thickness via `getInitialStiff()`), and
an `"auto"`/friction-defaulted `eps_t` inherits `eps_n`'s provenance. Element
thickness is a third, separate thing — baked into element stiffness, never
re-read by contact. **Gates:** `ndf == ndm` exactly on NTS/mortar/tie
(`ndf >= ndm` on the rigid plane only); parallel/DDM 2D contact is out of scope
fork-side and refused by name on all three lanes. **Deck gotchas:** a zero
initial gap does NOT arm the NTS lane (seed a small overlap; the rigid plane
DOES arm from zero); 2D contact is normal-only, so restrain the free body
transversally; and size a curved or closed master's facets from the expected
penetration / the loop's extent, not from the elastic mesh (a coarse closed loop
converges, balances, and transmits exactly zero). Kernel authority: the fork's
`Ladruno_implementation/LadrunoContact2D_guide.md`.

**Reading contact back — LIVE QUERY ONLY, no recorder channel.** `LadrunoContact`
is a constraint handler + contact domain, **not** an `Element`, so it has no
element response: nothing reaches `.ladruno`, `model.h5` or `Results`, and there
is no recorded force history. Four `apeSees` methods, each needing a prior live
`analyze()` and a fork build (stock raises by name):
```
ops.ladruno_contact_force(node)      -> float   # NTS-only normal-force MAGNITUDE
ops.ladruno_contact_info()           -> ContactInfo(n_contacts, n_commits,
                                       #   n_reverts, n_mortar_contacts) + .total_contacts
ops.ladruno_mortar_penetration()     -> float   # mortar ALM measure — a LENGTH, not a force
ops.ladruno_mortar_tie_residual()    -> float   # mortar-TIE ALM measure
```
Limits the return value cannot signal: the force query is **NTS-only** (a mortar
or rigid-plane slave always reads `0.0` — those lanes have no force query;
recover from reactions or the penalty-depth identity); it is a **magnitude, not a
vector** (near a corner / D4 end-cap it equals no global component); `0.0` means
both "not in contact" and "no engine", so gate on `info.total_contacts` and
**not** `info.n_contacts` — the two counters are **disjoint lanes**, so a live
mortar-only model reads `n_contacts == 0` (measured, fork `b17e8bd82`); and a
released **3D** pair reports its last-active force forever (known deferred fork
defect; the 2D lane has the fix).
`# src/apeGmsh/core/ConstraintsComposite.py:624 (contact), :989 (contact_plane); EmbedmentsComposite.py:129 (embed); _kernel/geometry/_boundary_chain.py (2D chain + winding)`

**Interface springs (ADR 0093) — the only NON-BOND in `g.constraints`.**
`interface()` emits one **stock-OpenSees** `zeroLength` per coincident
(master, slave) node pair: unilateral normal (`ent` = compression only,
separation free) + slip-capped tangential (`epp`, yield at `tau_b·A_trib`).
Use it for a soil/rock–structure bond where a bilateral `tie`/`equal_dof`
would let the liner's demand grow without bound as the ground converges.
The laws are declarative per-**area** kernel dataclasses (`[F/L³]`),
translated to typed uniaxials scaled by each pair's tributary area at emit
(`ent → ENT(E=k·A)`; `epp → ElasticPP(E=k·A, epsyP=tau_b/k)` — `ElasticPP`
takes a yield STRAIN, so the yield force is the emergent `E × epsyP`;
`epp_gap → ElasticPPGap(E=k·A, Fy=−tau_b_n·A, gap≤0)`). **INV-1 sign
convention:** `iNode` is always the real continuum master node and local-x
is the **master face's outward normal**, derived per pair (a curved master's
frame follows the arc), so `x̂·(u_j − u_i)` makes separation a positive
elongation carrying zero force. Never pass signs yourself — the emit-time
translation forces them; a flipped convention gives a tension-only interface
that converges fine and is wrong everywhere. **`slave_ndf=` is explicit, not
inferred** (`None`/`2` = direct pair; `3` = beam wire, so each pair gets a
2-dof phantom + `equalDOF(retained=beam, constrained=phantom, 1 2)` and the
spring runs master→phantom, beam rotation untouched): element classes are
assigned at `ops.element` time, *after* resolve, so apeGmsh cannot tell a
truss wire from a beam wire. Staged claim with `s.interface(name=)` (the
liner-install pattern — the springs are born strain-free on the equilibrated
ground); partitioned/MPI supported, each pair's whole unit on the single rank
owning the master node's backing continuum element. Per-pair read-back via
MPCO `results.elements.springs`: `spring_force_0`/`spring_deformation_0` =
normal, `_1` = tangential. Records persist to `/interfaces` (schema 2.29.0).

```python
# verified: tests/opensees/integration/test_interface_acceptance_battery.py::test_curved_master_orientation_swings_with_the_face
from apeGmsh import NormalLaw, TangentialLaw

g.constraints.interface(
    "face", "wire",                                    # master = rock rim (a FREE boundary curve of the continuum)
    normal=NormalLaw(kind="ent", k_per_area=1.0e9),
    tangential=TangentialLaw(kind="epp", k_per_area=1.0e8, tau_b=2.5e5),
    thickness=0.5,                                     # REQUIRED, no default
    name="RockLiner",                                  # the handle for s.interface(name=)
)
```
`# src/apeGmsh/core/ConstraintsComposite.py:610 (interface); _kernel/resolvers/_interface_resolver.py; opensees/_internal/build/ (emit_interfaces)`

## `g.loads` — load patterns & definitions

```python
with g.loads.case("dead"):            # context manager groups defs
    g.loads.gravity(...)
    g.loads.line(...)
```
```
# dimension-indexed (ADR 0050). point/surface are verb namespaces; line/volume are callables.
point.force(target, force, *, pg=None, label=None, tag=None, name=None)
point.moment(target, moment, *, ...)
point.force_closest(xyz, force, *, within=None, tol=None, ...)   point.moment_closest(xyz, moment, ...)
line(target, *, magnitude=None, direction=(0,0,-1), q_xyz=None, span=(0.0,1.0), along=None, reduction=, target_form=, ...)
    # target_form="element" accepts span=(aL, bL) & (q_a, q_b), both measured along the line (one curve), not per mesh element.
    # lines of the target that touch raise until along="each" | "chain" (one open path, one direction)
surface.pressure(target, magnitude, *, reduction=, target_form=, ...)   # scalar × face normal
surface.traction(target, vector, *, reduction=, target_form=, ...)      # free global vector / area
surface.shear(target, vector, *, reduction=, name=None)                 # strict in-plane (tangent); nodal-only
surface.force_resultant_center_mass(target, *, force=None, moment=None, magnitude=0.0, normal=False, direction=None, name=None)
volume(target, *, force_per_volume=(0,0,0), reduction=, target_form=, ...)
gravity(target, *, g=(0,0,-9.81), density=None, reduction=, target_form=, ...)
by_case(name) -> list[LoadDef]          cases() -> list[str]
```
Target resolution: `label → physical group → part label`.
`pg=`/`label=`/`tag=` short-circuit to a single source.

## `g.displacements` — prescribed motion (resolved into `fem.nodes.sp`)

Force-free sibling of `g.loads` (ADR 0050). Ownership: `g.constraints.bc`
= permanent homogeneous fixes; `g.displacements` = nonzero / pattern-bound
motion (a zero here is an allowed pattern-bound hold).

```
surface(target, *, dofs=None, disp_xyz=None, rot_xyz=None, magnitude=0.0, normal=False, direction=None, name=None)  # was g.loads.face_sp
point(target, *, dofs=None, values=None, name=None)   # prescribed value applied verbatim at each node
case(name)   by_case(name)   cases()
```

## `g.masses` — mass definitions (resolved into `fem.nodes.masses`)

```
point(target, *, mass, rotational=None, dofs=None, reduction="lumped", name=None)   # mass at EACH node of the target
line(target, *, linear_density, ...)      # mass per unit length
surface(target, *, areal_density, ...)    # mass per unit area: rho * t for a shell
volume(target, *, density, ...)           # mass per unit volume
# all four take pg= / label= / tag= in place of target; line / surface / volume also take point's other keywords
```

`line`, `surface` and `volume` refuse a mesh selection, node set or element set
(`ValueError` at `get_fem_data`). `point` accepts one.
<!-- verified: tests/test_masses_mesh_selection_refuse.py::test_a_distributed_mass_refuses_a_selection -->

**The mass of a rigid part whose nodes have six DOFs** (shells, not solids).
Give the part no distributed mass and no `rho`. One node at its centre of mass
carries its mass and inertia, and the part's nodes are tied to that node in all
six DOFs:

```python
g.model.geometry.add_point(xc, yc, zc, label="Hub")         # a geometry point, not g.decouple_node
g.constraints.rigid_body("Hub", "Slab")
g.masses.point("Hub", mass=M, rotational=(Ixx, Iyy, Izz))
# ... mesh, fem = g.mesh.queries.get_fem_data(...)
ops.model(ndm=3, ndf=6)                                     # gives the hub its six DOFs
ops.mass_from_model()
```
<!-- verified: tests/test_derived_rotational.py::test_rigid_slab_recipe -->

A rigid part of **solid** elements takes `g.masses.volume`, not this recipe. The
bridge refuses `rigid_body` on three-DOF nodes, and `node_to_surface` leaves the
hub loose from the part under the default `Transformation` handler (zero
frequencies). On a block of `n` equal hexahedra along each side, `volume` makes
the rotary inertia `1 + 2/n**2` times the exact one: refine until that is small.
<!-- verified: tests/test_derived_rotational.py::test_rigid_solid_takes_plain_mass -->

`rotational=` holds Ixx, Iyy and Izz about the global axes through the node. A
part turned away from those axes also has products of inertia, which a nodal
mass cannot carry: its rotation frequencies are then not exact.
`derive_rotational` on `surface` / `volume` is removed: any value other than
`False` raises.

## `g.mesh_selection` — post-mesh selection sets

Named node/element subsets built **after** meshing (recorders,
post-processing, "these specific nodes"). The fluent `select(...).save_as(name)`
is the idiomatic path (same point-family chain as `g.model.select` /
`fem.nodes.select`); the tag-based verbs below are the lower-level surface.

```
select(*, level="node"|"element", dim=2, ids=None, name=None) -> MeshSelection   # chain → .save_as(name)
#   .in_box(lo,hi,*,inclusive=False) / .in_sphere(c,r) / .on_plane(point,normal,*,tol) / .nearest_to(p,*,count) / .where(fn) / | & - ^
add(dim, tags, *, name="", tag=-1) -> int                 # explicit ids: dim=0 nodes, 1/2/3 elements
from_physical(dim, name_or_tag, *, ms_name="", ms_tag=-1) -> int
union/intersection/difference(dim, tag_a, tag_b, *, name="", tag=-1) -> int
filter_set(dim, tag, *, name="", on_plane=None, in_box=None, in_sphere=None, closest_to=None, predicate=None, inclusive=False) -> int
sort_set(dim, tag, *, name="", key=...) -> int
node_ids(name) -> ndarray   element_ids(name) -> ndarray   names(dim=-1) -> list[str]
get_nodes(dim, tag) -> dict   get_elements(dim, tag) -> dict   summary() -> pd.DataFrame
```
`# src/apeGmsh/mesh/MeshSelectionSet.py:511 (select), :147 (add), :337 (from_physical)`

---

## `apeSees(fem)` — OpenSees bridge (see `opensees-bridge.md`)

Post-session. `from apeGmsh.opensees import apeSees`. Typed primitives
return **handles** passed by reference (no string types). **Not
fluent** — separate statements.

```python
ops = apeSees(fem, *, default_orientation=None, opensees=None)   # opensees: OpenSeesTarget | None
#   element_tags="sequential" (default: 1, 2, ... in declaration order)
#   | "fem": each pg= element keeps its FEM element id as its tag (an STKO
#     import keeps STKO's ids); synthesised elements (springs, interfaces,
#     couplings) are numbered above the largest FEM id; an id <= 0 or an
#     element in two declarations -> BridgeError at emit
ops.model(*, ndm, ndf)

# typed namespaces — return handles:
m  = ops.nDMaterial.<Type>(**typed_kwargs)
m  = ops.uniaxialMaterial.<Type>(**typed_kwargs)    # e.g. Steel02: fy= not Fy=
s  = ops.section.<Type>(**typed_kwargs)
t  = ops.geomTransf.Linear|PDelta|Corotational(*, vecxz=None, orientation=None)
bi = ops.beamIntegration.Lobatto(*, section=s, n_ip=5)

# elements — pg= selection; body force / pressure are element params:
ops.element.<Type>(*, pg, material=m | section=s | transf=t, integration=bi, ...) -> ElementGroup

# supports / mass — RE-DECLARED on the bridge. MP constraints auto-emit;
# loads are OPT-IN via p.from_model(case) (ADR 0051 — NO g.loads auto-emit):
ops.fix(*, pg=None, nodes=None, dofs)               ops.mass(*, pg=None, nodes=None, values)
ops.fix_from_model()                                ops.mass_from_model()   # all of fem.nodes.sp (homogeneous) / fem.nodes.masses
# un-restated g.constraints.bc / g.masses records → UnconsumedModelDefinitionWarning at emit
ts = ops.timeSeries.Linear|Constant|Path|Trig|Pulse|Ricker(...)
ts = ops.timeSeries.MomentStep|Yoffe(...)           # ADR 0062 normalized moment function S(t)
with ops.pattern.Plain(series=ts) as p:             # or UniformExcitation
    p.from_model("dead")                            # import a g.loads.case into the deck (nodal + element loads + non-zero sp)
    p.load(*, pg=None, node=None, forces)           # + ad-hoc bridge-authored nodal load
    p.beam_uniform(*, pg=None, label=None, ele=None, wy=0.0, wz=None, wx=0.0, span=None, aL=0.0, bL=1.0)
                                                    #   span / (a, b) are PER ELEMENT; along a girder with several elements use g.loads.line
    p.surface_load(*, pg=None, label=None, ele=None)
    p.self_weight(*, pg=None, label=None, ele=None, wx=0.0, wy=0.0, wz=None)
    p.sp(*, pg=None, node=None, dof, value)
    p.moment_tensor(*, position, frame, M0=1.0,     # earthquake point source (ADR 0062 — RHS nodal forces)
        mech=dict(strike,dip,rake) | m_ij=<3×3>, t0=0.0, method="consistent"|"dipole", region=None)
ops.fault.from_shakermaker(fault, *, frame, M0, rise_time, peak_time, dt, t_total,
    length_scale, method="consistent", f_max=None, region=None) -> list[Plain]   # finite fault (MT-4)
ops.recorder.<Type>(...)                            ops.region(...)

# damping — domain-level (ADR 0053); resolve at emit, no held tag:
ops.damping.rayleigh(*, alpha_m=,beta_k=,... | ratio=,f_i=,f_j=,stiffness="initial"; on=None)
ops.damping.modal(ratios, *, modes)                 # bundles eigen; no modal_q
ops.damping.uniform|sec_stif|urd|urd_beta(*, ..., on=None, activate_time=, factor=)
#   on= attaches via region -damp; OR omit on= and pass the handle to a
#   -damp-capable element's damp= kwarg. ops.damping.* also on s.damping.* (staged).
ops.footfall_walking(*, num_modes, body_weight, g, response_nodes, excitation="self"|"full",
    excitation_nodes=None, dof=3, occupancy="office", limit="curve"|"table",
    damp=|modal_damp=|rayleigh=, f_max=20.0, n_extra=30, dt=0.005, solver="-genBandArpack")
    -> FootfallResult                               # DG11 2nd ed Ch.7 walking check (ADR 0109); a_p/limit as fractions of g
# Loads reach the deck ONLY via p.from_model(case) or p.load / p.beam_uniform /
# p.surface_load / p.self_weight — nothing auto-emits, so no 2x double-count trap.
# The deck is authoritative: the bridge applies exactly what you import and does
# NOT audit the geometry's case-list (no WarnUnconsumedModelLoads). A case you
# don't import is not applied; an import of a non-existent case raises BridgeError.
# NO mixing: a global ops.pattern.* + ops.stage(...) -> BridgeError.
# Staged prescribed motion (rotations included, zeros skipped):
#   s.imposed_path(node=, ratios=(r1..r6), series=) -> Plain
#   ops.imposed_displacement(...) stays the non-staged, translations-only path.

# staged analysis (ADR 0034) — domainChange between stages:
with ops.stage("excavate") as s:                    # src/apeGmsh/opensees/apesees.py
    s.activate(...); s.fix(...); s.mass(...); s.region(...); s.recorder(...)
    s.damping.rayleigh(...); s.damping.uniform(..., on=)   # stage-bound (D5); no s.damping.modal
    with s.pattern(series=ts) as p: p.from_model("live")   # stage-scoped pattern (ADR 0051 BL-3)
    s.update_parameter("xPerm", 1e-5, pg="soil")               # element parameter
    s.update_parameter("poissonRatio", .35, pg="soil", material=sand)  # material param
    s.embedded(...); s.initial_stress(...); s.remove_sp(...); s.remove_bc(...); s.remove_element(...)
    s.set_time(...); s.set_creep(...); s.reset(...)
    s.zero_velocities(nodes=None)     # transient -> static handover; None = whole domain
```

Flat emit / run verbs (each builds internally):

```
ops.build() -> BuiltModel
ops.tcl(path, *, run=False, bin=None, analyze_steps=None, analyze_dt=None, per_rank=False, stream=False)
ops.py(path,  *, run=False, analyze_steps=None, analyze_dt=None)
# run=True returns a frozen RunReport (returncode, log, elapsed_s, increments, solver_stats); a
# failed run raises RuntimeError, incl. a Tcl `error` that exits 0 (run=False returns None).
ops.wipe()                                                # close the live domain: flushes recorder files, ends read session
# recorder.Node / recorder.Element take precision=<positive int> (significant digits per value).
ops.analysis.chain(test=, algorithm=, constraints=, numberer=, system=, analysis=)   # shared by stages: s.analysis(chain, integrator=...)
# Static ignores s.run(dt=): dlam sets the step, a differing dt warns InertStaticDtWarning (apeGmsh.opensees); omit dt.
ops.h5(path,  *, model_name=None, cuts=(), sweeps=())     # writes BOTH neutral + /opensees zones
ops.run(*, wipe=True)                                     # in-process LiveOpsEmitter; no analyze
ops.analyze(*, steps, dt=None) -> int
# per_rank=True (ADR 0061): partitioned model only → driver + ranks/rank<K>_<seq>.tcl
# fragments (each rank parses only its own).
# stream=True (ADR 0065 Tier 2): write-through file sink — peak emit RAM stops scaling
# with deck size; byte-identical output, atomic .tmp promotion, composes with per_rank
# (fragments live-routed).

# Remote SLURM (ADR 0060): emit → push (ssh) → sbatch → [wait → fetch], one call.
ops.run_remote(job_dir, *, cluster, np=None, name=None, deck="main.tcl", binary=None,
    walltime=None, analyze_steps=None, analyze_dt=None, wait=True, poll=15.0,
    timeout=None, overwrite=False) -> Job        # raises HPCError if status != COMPLETED
```

Which OpenSees runs — `OpenSeesTarget` (see `opensees-bridge.md` / `ladruno.md`):

```python
from apeGmsh.opensees import apeSees, OpenSeesTarget, OpenSeesCapabilities
ops = apeSees(fem, opensees=OpenSeesTarget(binary=None, python=None, require_fork=False))
ops.opensees                 # -> the bound OpenSeesTarget | None
ops.capabilities()           # -> OpenSeesCapabilities(source, has_fork, has_profiler, version) (LIVE probe)
ops.tcl(path, run=True, bin="...OpenSees.exe")     # bin= > target.binary > $OPENSEES_BIN > which
ops.py(path,  run=True, python="...python.exe")    # python= > target.python > $OPENSEES_VENV > which > sys.executable
# binary/python INERT for live run/analyze/eigen (can't swap import openseespy);
# require_fork=True asserts the LIVE build is the fork, failing loud at run().
# mode="stock": ops.tcl/ops.py refuse TenNodeTetrahedron + fork-only integrators; else the deck checks for the fork.
# A target is NOT a fork switch — fork features stay gated at point of use; branch on ops.capabilities().
```
`# src/apeGmsh/opensees/apesees.py:4463 (tcl), :4524 (py), :4592 (h5), :4578 (run)`

**MP constraints now EMIT** (v2.0.0, ADR 0022 — *reversal of the old
"deferred" claim*). `equalDOF` / `rigidLink` / `rigidDiaphragm` /
`ASDEmbeddedNodeElement` auto-emit from `fem.nodes.constraints` /
`fem.elements.constraints` into the runnable Tcl/Py deck; the bridge
auto-adds `ops.constraints.Transformation()` when MP constraints are
present. **Do not hand-emit constraints the bridge now writes** (double
constraints / wrong stiffness).
`# verified: tests/test_mesh_editing_split_higher_order_lines.py::TestBridgeIntegration::test_bridge_accepts_split_frame_pg`

## Standalone modules — NOT session composites

Separate top-level imports, used after the session / bridge (not attributes
on `g`):

```python
# apeGmsh.hpc — remote SLURM submission (ADR 0060). Pairs with ops.run_remote.
from apeGmsh.hpc import Cluster, Job, JobStatus, ClusterConfig, HPCError
Cluster.load(name, path=None)                        # reads ~/.apegmsh/clusters.toml
cluster.submit(job_dir, *, np=None, name=None, deck="main.tcl", binary=None, walltime=None, overwrite=False) -> Job
cluster.ping() -> bool                               # cluster.render_batch_script(...) -> str
job.status() -> JobStatus  ; job.wait(*, poll=15.0, timeout=None) -> JobStatus
job.tail(n=50, *, stream="out"|"err") -> str  ; job.cancel()  ; job.fetch(dest=None) -> Path
Job.load(local_dir) -> Job                           # rehydrate from .apegmsh_job.json sidecar

# apeGmsh.interop — import an analytical model (apeETABS *.sm.json) → conformal
# beam+shell mesh → apeSees deck (ADR 0009). Full reference: interop.md.
from apeGmsh.interop import StructuralModel, import_structural_model, \
    apply_subgrade_springs, build_opensees, solve_and_extract
model  = StructuralModel.from_json("m.sm.json")
result = import_structural_model(g, model, *, self_mass=True)   # geometry+PGs+loads on g
apply_subgrade_springs(g, model, result)                        # after mesh, before fem
ops    = build_opensees(fem, model, result, *, ndm=3, ndf=6, shell_element="ASDShellT3")
solve_and_extract(model, *, case=None, global_size=1.0, ...) -> SolveResult  # all-in-one static

# apeGmsh.studio — agent + script + viewer habitat (ADR 0095 S1–S2).
# Not a composite. python -m apeGmsh.studio script.py --phase model
# stops BEFORE generate(); --phase mesh stops before apeSees/Results.
from apeGmsh.studio import read_envelope, envelope_path, names_path, ledger_path, last_run, collect_status
# Before a spatial edit, read both (names first, not dimtags):
env = read_envelope(envelope_path())          # what was clicked
# cwd/.apegmsh/names.json — what exists (labels / PGs / counts / bboxes)
# cwd/.apegmsh/runs.jsonl — append-only run_until history; last_run() is where we left it
# python -m apeGmsh.studio --status  — same facts, no replay
# MCP status(mode="brief") default — root check; mode="full" for names.entities
env.labels / env.physical_groups / env.phase / env.unnamed
```
`# src/apeGmsh/hpc/_cluster.py, _job.py ; src/apeGmsh/interop/__init__.py ; src/apeGmsh/studio/_envelope.py`

## FEMData & persistence (see `fem-broker.md`, `results.md`)

```
fem = g.mesh.queries.get_fem_data(dim=3)
fem.info / fem.nodes / fem.elements / fem.inspect / fem.mesh_selection
fem.assess() / fem.render("mesh.png")     # verdict + mesh still (apeGmshViewer on Windows); see assess.md
results.assess(figures=True)              # + render_pack; apegmsh-view/1 (apeGmshViewer)
results.render("uz.png", view="contour")  # mesh|contour|deformed; assess.md
results.path                              # read-only Path of the source file (a .ladruno: what the stills draw), or None

FEMData.from_gmsh(dim=3, session=g, ndf=6, remove_orphans=False)
FEMData.from_msh("bridge.msh", dim=2)
FEMData.from_h5(path, *, root="/")                       # rebuilds + integrity-checks snapshot_id
fem.to_h5(path, *, model_name="", apegmsh_version="", ndf=0)   # neutral zone ONLY (no /opensees)
```
`# src/apeGmsh/mesh/FEMData.py:1548 (from_h5), :1603 (to_h5)`
`# verified: tests/test_femdata_from_h5.py::test_round_trip_nodes_and_elements`
`# verified: tests/test_femdata_to_h5.py::test_to_h5_writes_meta`

`fem.to_h5` / `g.save()` write **only** the neutral zone;
`apeSees(fem).h5(path)` writes neutral + opensees zones. `from_h5`
re-verifies `snapshot_id` and raises `MalformedH5Error` on mismatch.

## Quick reference: element type codes

For `fem.elements.select(element_type=...)`. Accepts alias (`"tet4"`),
Gmsh code (`4`), or Gmsh name (`"Tetrahedron 4"`).

| Code | Gmsh name      | Alias   | OpenSees typical mapping |
|------|----------------|---------|--------------------------|
| 1    | Line 2         | `line2` | `truss`, `elasticBeamColumn` |
| 2    | Triangle 3     | `tri3`  | `Tri31` |
| 3    | Quad 4         | `quad4` | `FourNodeQuad`, `LadrunoQuad` (fork), `ShellMITC4`, `ShellDKGQ`, `ASDShellQ4` |
| 4    | Tetrahedron 4  | `tet4`  | `FourNodeTetrahedron` |
| 5    | Hexahedron 8   | `hex8`  | `stdBrick`, `LadrunoBrick` (fork; `SSPbrick` / `bbarBrick` are deferred) |
| 6    | Prism 6        | —       | (not directly mapped) |
| 8    | Line 3 (quad)  | —       | demote via `split_higher_order_lines` |
| 9    | Triangle 6     | `tri6`  | `SixNodeTri`, `BezierTri6` (Ladruno fork) |
| 10   | Quad 9         | `quad9` | — |
| 11   | Tetrahedron 10 | `tet10` | `TenNodeTetrahedron` (right only on the fork: stock 3.7.0 to 3.8.0 are 6x too soft, and every stock build is refused), `BezierTet10` (Ladruno fork) |

Confirm availability with `fem.info.types` or
`fem.elements.type_table()` before filtering.
