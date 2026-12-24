### FIXED — a distributed load on a mesh selection refuses instead of loading nothing

Distributed loads do not read mesh selections, whether node sets or element
sets, so `g.loads.line`, `g.loads.surface.pressure` / `.traction` / `.shear`,
`g.loads.gravity` and `g.loads.volume` on one resolved to **zero** records
without a word (the element form of the line and surface loads failed with an
unpacking error). They now raise a `ValueError` that names the target. A
selection also shadows a physical group, label or part of the same name, and
`from_physical` gives it the group's name by default. The message gives the
cure: `pg=` for a physical group, `label=` for a label, and renaming the
selection for a part. Point loads, and face resultants without a normal
magnitude, take selections as before.
