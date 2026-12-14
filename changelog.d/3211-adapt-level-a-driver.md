### ADDED — `apeGmsh.adapt.converge`, a mesh-convergence driver that rebuilds the model on a fresh session per iteration (ADR 0136 S3, #3211)

`converge(build, run, estimate, study=..., folder=..., max_iter=..., budget=...,
h_min=..., h_max=..., r_min=..., r_max=..., p=..., grade=..., load_rtol=...,
target=... or stop=...)`
calls your `build(g, size_field)` on a new session for every iteration, takes
the broker, calls `run(fem, k)`, checks the per-element estimate from
`estimate(product, fem, k)`, and builds the next size field. No session is
remeshed, so every load, constraint and label resolves again on each mesh.

- The estimate is any callable that returns one finite, non-negative value per
  broker element; a wrong length, a negative entry, NaN or inf raises before
  anything is meshed again. `adapt.zz(step)` and `adapt.indicator(field,
  kind=...)` wrap `results.error`, and refuse by name until that lands (S1).
- `run` may return anything; it reaches `estimate` and `stop` unchanged. A run
  that returns `adapt.RunFailed(reason)` is recorded, shown to `stop` in the
  history (`history[-1].failed`), and, unless `stop` ends the loop, followed
  by one more iteration on the same size field. The error target never counts
  a failed run, and `Study.converged` is false when the last run failed.
- The loop stops when `stop(history)` returns true, or when the global
  estimate reaches `target`, or at `max_iter`.
- After every rebuild it optimises slivers, checks the shape-quality floor,
  and checks straight edges on a second-order mesh. When the element count
  misses the budget it rebuilds once with the rescaled field and never again.
  Whatever `rescaled()` warns (S2's `AdaptBudgetWarning` when a size bound
  binds, with its `expected_count` and `budget`) reaches you unchanged, also
  when the rebuild raises. When the rebuild's measured count still misses the
  budget by more than `budget_tol`, the driver always warns
  `AdaptMeasuredBudgetWarning(message, measured_count, budget)`, a subclass
  of `AdaptBudgetWarning` that carries the measured count as
  `measured_count`, whether or not the field warned: the class tells the
  measured miss from S2's expected one. The gmsh options
  `Mesh.MeshSizeFromPoints`, `MeshSizeFromCurvature` and
  `MeshSizeExtendFromBoundary`, which S2's `apply` switches off, are restored
  before each session ends.
- On every iteration each constraint (every `g.constraints` kind: interface,
  tie, `tied_contact`, `equal_dof`, `bc` and the rest), prescribed
  displacement, nodal load and mass (`g.masses`) must resolve to a non-empty
  set on the same geometric entities as on the previous iteration, and each
  load's total force and moment, and each mass's total mass and rotary
  inertia, must stay within `load_rtol` times iteration 0's gross magnitude
  (the sum of the nodal force magnitudes, so a pressure on a closed surface,
  whose net is about zero, is held to its own scale) of iteration 0's total
  (INV-2); otherwise `InvariantBroken` names the declaration. The rotary
  inertia of a mass with `derive_rotational=True` is compared about a fixed
  point, iteration 0's centroid of that mass, as the sum of the nodal
  inertias plus `m r²`: its nodal values are parallel-axis corrections whose
  plain sum shrinks as the mesh refines. That verdict does not depend on
  where the origin is only on simplices and parallelograms
  (parallelepipeds), and only up to round-off that grows as the square of
  the body's distance from the origin over its size (5e-4 at 1e4 sizes);
  on any other quadrilateral, hexahedron or curved
  order-2 element such a mass is refused by name until the mass resolver's
  derived inertia is fixed there (#3245). A point load
  or a point mass whose node count grows with the mesh fails this check.
  Contact,
  `g.embed`, `g.reinforce` and `g.rebar` declarations, which INV-2 cannot
  check, are refused by name.
  A pair count may change: refining an interface surface is allowed.
  `load_rtol` is required and bounds the discretisation error of a total (a
  load on a curved boundary changes with the chord length); it is not a
  coincidence tolerance. A `g.mesh_selection` set, a `g.decouple_node` def
  carried from an earlier session, an element-form load, two declarations of
  one kind, pattern and name, or a `get_fem_data()` call inside `build` is
  refused.
- Iteration `k` writes `<study>-k<k>.h5` and then one row of
  `<study>.variants.json` with `k`, the global error, the element count, the
  target and the stop reason. The driver never overwrites an existing study.

The size field itself is `g.mesh.adapt` (ADR 0136 S2); until it is in your
build, pass `size_field_hook=` or the driver refuses by name.
