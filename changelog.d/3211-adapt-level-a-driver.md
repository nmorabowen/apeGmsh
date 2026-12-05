### ADDED — `apeGmsh.adapt.converge`, a mesh-convergence driver that rebuilds the model on a fresh session per iteration (ADR 0136 S3, #3211)

`converge(build, run, estimate, study=..., folder=..., max_iter=..., budget=...,
h_min=..., h_max=..., r_min=..., r_max=..., p=..., grade=..., target=... or stop=...)`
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
- Each iteration compares the interface and tie pair counts, the summed nodal
  loads and the decoupled-node declarations with the previous iteration, and
  raises `InvariantBroken` on any change (INV-2). A `g.mesh_selection` set, a
  `g.decouple_node` def carried from an earlier session, an element-form load,
  or a `get_fem_data()` call inside `build` is refused.
- Iteration `k` writes `<study>-k<k>.h5` and then one row of
  `<study>.variants.json` with `k`, the global error, the element count, the
  target and the stop reason. The driver never overwrites an existing study.

The size field itself is `g.mesh.adapt` (ADR 0136 S2); until it is in your
build, pass `size_field_hook=` or the driver refuses by name.
