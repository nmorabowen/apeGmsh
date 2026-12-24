### FIXED — a distributed mass on a mesh selection refuses instead of giving zero mass (#3518)

`g.masses.line`, `g.masses.surface` and `g.masses.volume` on a mesh selection, node set or element set, gave **zero**
mass without a word. They now raise a `ValueError` that names the target, as the distributed loads do since #3154.

- **A model that used such a mass ran without it. Run it again**, with the mass on a physical group, a label or a part.
  `fem.nodes.masses.total_mass()` shows whether the mass is there.
- A selection also shadows a physical group, label or part of the same name, and `from_physical` gives it the group's
  name by default. The message gives the cure: `pg=` for a physical group, `label=` for a label, and renaming the
  selection for a part.
- `g.masses.point` takes a selection as before, and puts its whole `mass` at every node.
- Any other mass whose target has no mesh nodes or elements to take it also raises, for example `g.masses.volume` on a
  surface tag, or on a volume when only the 2-D mesh was generated. It gave zero mass before.
- A mass on a part or a raw `(dim, tag)` now works after `g.mesh.partitioning.partition()`. It gave zero mass before,
  except `g.masses.point` on a part.
- `g.masses.point` on a physical group or a label takes the same nodes after `partition()` as before it. It could miss
  nodes where partitions meet: one of 339 on a box with `partition(4)`, 106 of 425 on two boxes with a scattered
  `partition_explicit`. It could also add the nodes of a surface embedded in a volume. **Run a partitioned model with
  such a mass again.**
- In a session loaded with `apeGmsh.from_h5`, `g.masses.point` raises at the call if its target has no mesh nodes, or
  if a node number is not in the mesh. Before, the first gave zero mass and the second a mass on a missing node.
