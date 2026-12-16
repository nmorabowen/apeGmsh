### CHANGED — apeGmshViewer's section planes run on one plane kernel: reference planes and the cuts built from them (ADR 0143 S1)

The clip state now speaks the kernel of ADR 0143 D3. A section plane is the `user`
reference plane of its own halfspace cut, and building cuts (a story band between two
levels, a slab about a level or a grid line, a box of a band and slabs) are a collection
of their own, over `level` and `grid` reference planes; the builders of a band, a slab and
a box come in S3 with their first caller. The half-spaces of every active
cut are the one plane list the renderer stamps, the pick filter tests and the cut-face
caps slice. Section planes and building cuts share one budget, still six planes; the
view spec's limit is that same constant. Nothing a user sees changes: no app path makes
a building cut yet (S2 reads levels and grids, S3 builds the cuts). The three.js
half-space type `Cut` is renamed `HalfSpace` (`cutsOf` is `halfSpacesOf`), because `Cut`
is now the ADR's object.
