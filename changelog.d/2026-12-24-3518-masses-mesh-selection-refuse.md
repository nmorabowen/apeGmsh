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
- **`g.masses.point` on a curve or a point now reads its elements too.** A `.msh` file of version 2.2 does not say which
  points bound a curve, and a mesh from the STKO import does not either. On a beam of two lines from such a file 4 of
  the 7 nodes had the mass. On an STKO import, a curve or point group could give zero mass. **Run a model like that
  again.**
- A mass on a part or a raw `(dim, tag)` now works after `g.mesh.partitioning.partition()`. It gave zero mass before,
  except `g.masses.point` on a part.
- `g.masses.point` on a physical group or a label takes the same nodes after `partition()` as before it. It could miss
  nodes where partitions meet: 3 of 192 on a hexahedral mesh with `partition(2)`, 9 with `partition(6)`. With a
  scattered `partition_explicit` it could also add nodes of the neighbour. **Run a partitioned model with such a mass
  again.**
- **An entity of a target may have no elements, although the mesh has its dimension.** It was never meshed, or the
  `.msh` file it came from does not have its elements: if the model has physical groups, Gmsh writes only theirs, unless
  `Mesh.SaveAll` is set.
  - `g.masses.line`, `surface` and `volume` now raise and name it. They left out its share without a word: two unit
    faces, one of them without elements, gave 1 instead of 2. **Run a model like that again.**
  - `g.masses.point` on a mesh without partitions takes the nodes that Gmsh gives, as before, and now warns once per mass
    with `TargetWithoutElementsWarning` that nodes may be missing. The warning names the entity and the cure. After
    `partition()` it raises, because Gmsh no longer knows those nodes.
  - `g.masses.point` raises for a point that has no node, with or without partitions.
  - The curve at the pole of a sphere or the tip of a cone never has elements. It is accepted without a warning in a
    model that has its geometry. In a mesh read from a `.msh` file it is like any other curve without elements: leave it
    out of the target.
- In a session loaded with `apeGmsh.from_h5`, `g.masses.point` raises at the call if its target has no mesh nodes, or
  if a node number is not in the mesh. Before, the first gave zero mass and the second a mass on a missing node.
