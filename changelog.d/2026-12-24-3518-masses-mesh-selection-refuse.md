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
  surface tag, or on a volume when only the 2-D mesh was generated. It gave zero mass before. A raw `(dim, tag)` that is
  not in the model raises too, also beside others that are.
- **`g.masses.point` now takes every node of the target's elements.** It missed those of lines, walls or points embedded
  in the target, such as a wall foot in a slab, **on a mesh without partitions too**: on a block with a line embedded in
  its base, 58 of the 63 nodes of the base had the mass. `fem.nodes.select(pg=)` gave all of them. **The total mass of
  such a model goes up. Run it again.**
- A mass on a part or a raw `(dim, tag)` now works after `g.mesh.partitioning.partition()`. It gave zero mass before,
  except `g.masses.point` on a part.
- `g.masses.point` on a physical group or a label takes the same nodes after `partition()` as before it. It could miss
  nodes where partitions meet: 3 of 192 on a hexahedral mesh with `partition(2)`, 9 with `partition(6)`. With a
  scattered `partition_explicit` it could also add nodes of the neighbour. **Run a partitioned model with such a mass
  again.**
- **A target of which one volume, surface or curve has no elements raises and names it.** It was never meshed, or the
  `.msh` file it came from does not have its elements: if the model has physical groups, Gmsh writes only theirs, unless
  `Mesh.SaveAll` is set. The distributed masses left out its share without a word: two unit faces, one of them without
  elements, gave 1 instead of 2. `g.masses.point` could miss nodes. **Run a model like that again.**
- On a mesh without partitions, `g.masses.point` still takes a surface without elements if it borders a meshed volume
  and has nothing embedded in it, and a curve without elements. All nodes of such a surface are known.
- The curve at the pole of a sphere or the tip of a cone never has elements, and is accepted. On a mesh that was read
  from a `.msh` file and then partitioned it cannot be recognised and raises. Leave it out of the target.
- In a session loaded with `apeGmsh.from_h5`, `g.masses.point` raises at the call if its target has no mesh nodes, or
  if a node number is not in the mesh. Before, the first gave zero mass and the second a mass on a missing node.
