### ADDED — ADR 0136 (Accepted): adaptive mesh convergence. No code changes.

- Design only: an error estimator on `Results` (`results.error.zz`,
  `results.error.indicator`), a size field as a list-data gmsh view folded
  into the recipe's Min field (`g.mesh.adapt.size_field`), and a driver that
  reruns a user's `build(g, size_field)` on a fresh session per iteration.
- Level A reruns the whole history per mesh. Level B restarts from an
  injected state and depends on the fork's ADR 236.
- A session is still never remeshed (ADR 0041 stays). Each iteration is a
  row in the ADR 0132 variants manifest.
- Amendment 1, from the fork's limit-analysis ADR 237:
  - the driver takes an estimator callable, with an adapter for the D3
    estimators;
  - `run` may return an opaque product;
  - a stop predicate;
  - a 3D size-field budget;
  - straight tet10 or a refusal;
  - opt-in coarsening through an `[r_min, r_max]` ratio bound.
- Amendment 2 (owner, 2026-12-05): INV-2 compares the geometric entities
  each interface, tie and load resolves to, and conserves the total
  distributed load within a discretisation bound, instead of comparing pair
  counts; the driver package is pinned at `apeGmsh.adapt`.
- Amendment 3 (owner, 2026-12-05): INV-2 also checks masses: each mass
  re-resolves to the same entities and keeps iteration 0's total within
  `load_rtol`; a mass whose total scales with the node count is refused.
