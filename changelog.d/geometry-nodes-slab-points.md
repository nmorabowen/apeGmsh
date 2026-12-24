### FIXED — the interior points of a load-only membrane slab are geometry nodes: the model file says so, and the viewer moves them with the floor (opensees 2.41.0)

A slab meshed into tri3 cells and carried by a load-only
`LadrunoMembrane(pg=..., method="tributary")` has interior grid points the
deck never declares: the membrane is one macro-element on the slab's
boundary, so those points are no OpenSees node and no recorder holds a
result for them. `ops.h5(...)` still listed them in `/opensees/nodes_ndf`
with the envelope ndf, and apeGmshViewer drew them undeformed under the
warning "N of M drawn nodes have no displacement at this step (not
recorded, or NaN)", which read as a recording bug (1,906 of 5,291 nodes on
a building with rigid floors).

`/opensees/nodes_ndf` now lists exactly the nodes the deck declares, and
the new optional `/opensees/geometry_nodes` group lists the others with the
`rigid_diaphragm` whose plane holds each (opensees 2.41.0, hash-excluded;
a pg= membrane model re-emitted at 2.41 has a new `model_hash` because its
`nodes_ndf` shrank). apeGmshViewer reads the group: a point in a
diaphragm's plane follows the diaphragm's rigid in-plane motion, fitted to
the recorded translations of its master and slaves; the out-of-plane
component, and every component of a point no diaphragm holds, is
interpolated over the slab's mesh from the recorded nodes. Those points are
never counted as missing; the warning stays for analysis nodes that have no
data. Rewrite an older `model.h5` with `ops.h5(...)` to get the group.
