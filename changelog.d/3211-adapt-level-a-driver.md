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
  that returns `adapt.RunFailed(reason)` is recorded and followed by one more
  iteration on the same size field. It never counts as converged.
- The loop stops when `stop(history)` returns true, or when the global
  estimate reaches `target`, or at `max_iter`.
- After every rebuild it optimises slivers, checks the shape-quality floor,
  and checks straight edges on a second-order mesh. When the element count
  misses the budget it rebuilds once with the rescaled field and never again;
  a second miss warns `AdaptBudgetWarning`.
- On every iteration each interface, tie and nodal load must resolve to a
  non-empty set on the same geometric entities as on the previous iteration,
  and each load's total force and moment must stay within `load_rtol` of
  iteration 0's (INV-2); otherwise `InvariantBroken` names the declaration.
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
