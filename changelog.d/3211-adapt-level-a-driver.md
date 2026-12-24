### ADDED — `apeGmsh.adapt.converge`, a mesh-convergence driver that rebuilds the model on a fresh session per iteration (ADR 0136 S3, #3211)

`converge(build, run, estimate, study=..., folder=..., max_iter=..., budget=...,
h_min=..., h_max=..., r_min=..., r_max=..., p=..., grade=..., load_rtol=...,
target=... or stop=...)`
calls your `build(g, size_field)` on a new session for every iteration, takes
the broker, calls `run(fem, k)`, checks the per-element estimate from
`estimate(product, fem, k)`, and builds the next size field. No session is
remeshed, so every load, constraint and label resolves again on each mesh.

- The estimate is any callable that returns one finite, non-negative value per
  broker element; a wrong length, a negative entry, NaN, inf or a complex
  value raises before anything is meshed again. `adapt.zz(step)` and
  `adapt.indicator(field, kind=...)` wrap `results.error`, and refuse by name
  until that lands (S1).
- `run` may return anything; it reaches `estimate` and `stop` unchanged. A run
  that returns `adapt.RunFailed(reason)` is recorded, shown to `stop` in the
  history (`history[-1].failed`), and, unless `stop` ends the loop, followed
  by one more iteration on the same size field. The error target never counts
  a failed run, and `Study.converged` is false when the last run failed.
- The loop stops when `stop(history)` returns true, or when the global
  estimate reaches `target`, or at `max_iter`.
- After every rebuild it optimises slivers, checks the shape-quality floor,
  and checks straight edges on a second-order mesh. gmsh optimises slivers on
  the linear mesh only, so a `build` that raises the order calls
  `g.mesh.adapt.optimize_slivers()` itself before `set_order(2)`.
- When the element count misses the budget it rebuilds once with the rescaled
  field and never again. The count can still miss, by a third or more when the
  estimate varies strongly between elements. The driver always warns that, with
  the count it measured, as `AdaptMeasuredBudgetWarning(message,
  measured_count, budget)`, a subclass of `g.mesh.adapt`'s
  `AdaptBudgetWarning`, whose own warnings reach you unchanged. The rescale
  asks no element for more than `r_max` times its size in the previous mesh,
  so with `r_max = 1` (refine only) it never coarsens; when every element is
  at `r_max` already, the mesh is kept and the miss is warned. The gmsh
  sizing options that
  `g.mesh.adapt.apply` switches off are restored before each session ends.
- On every iteration each constraint (every `g.constraints` kind: interface,
  tie, `tied_contact`, `equal_dof`, `bc` and the rest), prescribed
  displacement, nodal load and mass (`g.masses`) must resolve to a non-empty
  set on the same geometric entities as on the previous iteration, and each
  load's total force and the sum of its nodal moments, and each mass's total
  mass and rotary inertia, must stay within `load_rtol` times iteration 0's
  gross magnitude (the sum of the nodal force magnitudes, so a pressure on a
  closed surface, whose net is about zero, is held to its own scale) of
  iteration 0's total (INV-2); otherwise `InvariantBroken` names the
  declaration. A point load or a point mass on a target that gains nodes as
  the mesh refines, and a fixed `rotational=` on a distributed mass, grow with
  the node count and fail this check. A constraint and a prescribed
  displacement must also declare the same values on every iteration (`dofs`,
  `master_point`, the prescribed displacement and every other argument, a
  stiffness or a `tolerance` included). An entity is its gmsh `(dim, tag)`:
  geometry that changes under an unchanged tag is not detected, except through
  a load's or a mass's total or a decoupled node's `point=`, and neither is a
  changed magnitude of a load whose net total is zero. A moment applied to a
  face (`g.loads.surface.force_resultant_center_mass(moment=...)`) is such a
  load: it resolves to nodal forces that sum to zero, with no nodal moment, so
  it can triple and pass. Every `g.decouple_node` must keep its coordinates (a
  `point=`, the coordinates it resolves to), and every `g.decouple_node_set`
  its source entities, `offset` and `tie_dofs`. A callable `offset` must
  return the same offsets on the previous iteration's source coordinates; a
  change that shows only at other coordinates is not detected. The levels and
  grid lines of `g.building` must stay as they were declared.
  Contact, `g.embed`, `g.reinforce` and `g.rebar` declarations, which INV-2
  cannot check, are refused by name.
  A pair count may change: refining an interface surface is allowed.
  `load_rtol` is required and bounds the discretisation error of a total (a
  load on a curved boundary changes with the chord length); it is not a
  coincidence tolerance. A `g.mesh_selection` set, a `g.decouple_node` def
  carried from an earlier session, a partitioned mesh (a point load or a
  point mass can miss nodes on it, #3525), an element-form load, two
  declarations of one kind, pattern and name, or a `get_fem_data()` call
  inside `build` is refused.
- Iteration `k` writes `<study>-k<k>.h5` and then one row of
  `<study>.variants.json` with `k`, the global error, the element count, the
  target and the stop reason. The driver never overwrites an existing study.

The size field itself is `g.mesh.adapt` (ADR 0136 S2): `build` applies it with
`g.mesh.adapt.apply(size_field)`. `size_field_hook=` replaces it.
