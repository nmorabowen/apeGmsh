### BREAKING: the defs shims, `g.constraints.mortar()` and the `*_by_physical` mesh aliases are removed (#3506)

The last three items of the retirement ledger are deleted.

| Removed | Use instead |
|---|---|
| `apeGmsh.core.constraints.defs` | `apeGmsh.core.constraints` (same classes); `ReinforceDef` is in `apeGmsh._kernel.defs.constraints` |
| `apeGmsh.core.loads.defs` | `apeGmsh.core.loads` |
| `apeGmsh.core.masses.defs` | `apeGmsh.core.masses` |
| `g.constraints.mortar(master, slave, outward=...)` | `g.constraints.contact(master, slave, formulation="mortar", tie=True, eps_n="auto", outward=...)` |
| `g.mesh.generation.set_algorithm_by_physical(name, alg, dim=)` | `g.mesh.generation.set_algorithm(name, alg, dim=)` |
| `g.mesh.structured.set_transfinite_by_physical(name, dim=1, ...)` | `g.mesh.structured.set_transfinite_curve(name, ...)` (`_surface` for `dim=2`, `_volume` for `dim=3`) |
| `g.mesh.structured.set_recombine_by_physical(name, ...)` | `g.mesh.structured.set_recombine(name, ...)` |
| `g.mesh.structured.set_smoothing_by_physical(name, val, ...)` | `g.mesh.structured.set_smoothing(name, val, ...)` |

The mesh setters call the group `tag`, not `name`: pass it first, or as
`tag=`.

A missing `outward=` on the mortar tie now raises `ValueError` (it was a
`TypeError` from `mortar()`). `set_size_by_physical` is not deprecated and
stays. `docs/migration.md` now names calls that exist, including the move from
`g.opensees` to `apeSees(fem)`.
