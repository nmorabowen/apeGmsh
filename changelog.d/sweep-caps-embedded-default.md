### FIXED — `sweep()` returns the real end caps at any scale; `g.constraints.embedded` defaults to the fail-loud `tolerance=0.0` and finds the host on elongated meshes (behaviour change)

`g.model.geometry.sweep()` skipped end-cap detection whenever the path
chord was 0.1 model units or shorter, an absolute length, so a 0.05 m stub
returned `start_cap` and `end_cap` as `None` with no warning. On longer
paths that turn back (a 270 degree arc, a U, a hook) or close, it could
return a side face as a cap. The caps are now the faces whose area and
centroid match the profile at the two real ends of the path. A closed path
has no caps, so both entries are `None`; a ring of several curves used to
return two side faces.

**Behaviour change:** `g.constraints.embedded(...)` now defaults to
`tolerance=0.0`, the same default as `EmbeddedDef` and
`Assembly.embedded`. The old `1.0` accepted an embedded node up to a whole
host element outside the host, and coupled it with negative shape weights,
which is the wrong physics. An off-host node now raises `ValueError`
naming the node and its barycentric excess. A node on a host face or edge
still passes, because the resolver's gate allows 1e-6 of float slack. A
model that extrapolates on purpose must now pass `tolerance=` explicitly.

The embedded resolver also tested only the 16 host sub-elements with the
nearest centroids. On an elongated or graded host the one that contains the
node can be further down the list, so a node inside the host was coupled to
a neighbour by extrapolation (or refused, at `tolerance=0.0`). It now
searches the whole host before it decides that a node is outside. Weights
change for such nodes at any `tolerance`, in `Assembly.embedded` too.
