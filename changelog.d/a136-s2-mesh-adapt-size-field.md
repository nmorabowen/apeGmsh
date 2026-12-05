### ADDED — `g.mesh.adapt`: an adaptive-remesh size field from per-element error estimates (ADR 0136 D2)

`g.mesh.adapt.size_field(eta, p=, budget=, h_min=, h_max=, r_min=, r_max=, grade=)`
reads a session's broker and returns a `SizeField`: plain, picklable data
(the old mesh's simplices, a target size at each vertex, the budget, the
predicted count and `f`) that carries no gmsh tag, so it crosses to a fresh
session by value. `h_min`, `h_max` and `budget` have no default.

- The law is `h_new = h_old (η_target / η_e)^(1/p)`, with the ratio clipped
  to `[r_min, r_max]` and the size to `[h_min, h_max]`. `η_target` is solved
  so that the predicted count `f · Σ V_e / (c h_new,e³)` equals the budget,
  with `h_e = (6√2 V_e)^(1/3)` and `c = 1/(6√2)` for a tetrahedron. An
  element with `η_e = 0` takes the ratio `r_max`.
- Element sizes go to the vertices as a volume-weighted mean and are then
  graded: neighbouring vertex sizes differ by at most `grade`, and the
  bound is measured after grading.
- A budget below the floor or above the ceiling that the bounds allow
  warns with `AdaptBudgetWarning`, however small the gap.
- `SizeField.rescaled(count)` is the one rescale, `(count / budget)^(1/3)`.
  When the `[h_min, h_max]` clip binds on any size, it warns with
  `AdaptBudgetWarning`.
- The warning carries `expected_count` and `budget`, and fires whenever a
  bound binds, with no threshold. `g.mesh.adapt` does not promise the
  element count; the driver measures it.

`g.mesh.adapt.apply(field)` runs on a fresh session before generation. It
writes a **list-data** view (`"SS"` tetrahedra in 3-D, `"ST"` triangles in
2-D), adds a `PostView` field, sets it as background and folds it into the
recipe's `Min` combiner, so recipe regions declared before or after it keep
their sizes. It switches off gmsh's other size sources
(`Mesh.MeshSizeFromPoints`, `Mesh.MeshSizeFromCurvature` and
`Mesh.MeshSizeExtendFromBoundary`), which would otherwise cap the field.
It warns with `AdaptBudgetWarning` about each size source it cannot switch
off: `Mesh.MeshSizeFactor`, the global size clamp, a size callback, recipe
region fields, a background already set, and transfinite or recombine
settings made through `g.mesh`; a directive kind it does not know warns too.
Per-point sizes set through `g.mesh.sizing`, which the switch-off drops, and
another open session that holds gmsh (the switch-off is process-wide) warn
with a `UserWarning`. It also takes the tag of a list-data view, including a 2-D `"TT"` tensor view for
BAMG, which must be the only background: it raises when the session already
has one, and a later `apply` in that session raises. A view carries no
budget, so for a view tag the size sources above warn with a `UserWarning`;
a tensor view warns whenever the global clamp is set, because `apply` does
not read sizes from a metric. A model-data view
raises: gmsh refuses one as a background once the mesh is cleared. Every
check runs before the first write, and a failure part-way leaves no view,
field, background or option change behind.

`g.mesh.adapt.optimize_slivers()`, `check_quality(floor=0.1)` (gmsh's
`minSICN`, naming the worst element) and `check_straight_order2()` (every
tet10 or tri6 mid-edge node at its edge midpoint to `1e-12` of the edge
length; `Mesh.HighOrderOptimize != 0` raises) run after each rebuild.
`g.view.add_list_scalar`, `g.view.add_list_tensor` and
`g.mesh.field.post_view` write the list-data views and their field.
