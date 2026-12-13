### FIXED — `sweep()` finds end caps on short sweeps; `g.constraints.embedded` defaults to the fail-loud `tolerance=0.0` (behaviour change)

`g.model.geometry.sweep()` skipped end-cap detection whenever the path
chord was 0.1 model units or shorter, an absolute length. A short sweep in
metres (a 0.05 m stub with a 10 mm profile) returned `start_cap` and
`end_cap` as `None` with no warning. The guard now rejects only a
degenerate chord, relative to the swept volume's size, so caps are found at
any model scale.

**Behaviour change:** `g.constraints.embedded(...)` now defaults to
`tolerance=0.0`, the same default as `EmbeddedDef` and
`Assembly.embedded`. The old `1.0` accepted an embedded node up to a whole
host element outside the host, and coupled it with negative shape weights,
which is the wrong physics. An off-host node now raises `ValueError`
naming the node and its barycentric excess. A node on a host face or edge
still passes, because the resolver's gate allows 1e-6 of float slack. A
model that extrapolates on purpose must now pass `tolerance=` explicitly.
