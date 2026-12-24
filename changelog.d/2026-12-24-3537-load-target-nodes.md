### FIXED — loads and prescribed displacements reach all of their target, on a partitioned mesh too (#3537)

`g.loads`, `g.displacements` and the `fem` selections by raw `(dim, tag)` now take the nodes and elements that belong to
the target. Masses do so since #3520. **Results change for these models. Run them again:**

- **A point load, a face resultant or a prescribed displacement on a target with embedded geometry**, on a mesh without
  partitions too. The nodes of a line, a wall foot or a point embedded in the target were left out. A point load is
  applied at every node, so its total goes up. A face resultant keeps its total and is shared by more nodes.
  `g.loads.point.force_closest(within=...)` can now find those nodes.
- **The same verbs on a mesh that does not record its boundaries**: a `.msh` file of version 2.2 or a mesh from the STKO
  import. On a beam of two lines, 4 of the 7 nodes had the load.
- **The same verbs on a mesh whose nodes were changed after it was generated**: with
  `g.mesh.editing.remove_duplicate_nodes()` where nodes were merged, or with `g.mesh.editing.crack()`. Also a mesh with
  `g.mesh.structured.set_compound(2, ...)`, or built by hand with elements that use a node of another entity. Nodes that
  the elements of the target use were left out, and nodes of the other lip of a crack or of the next surface of the
  compound were in. A face of one of two merged blocks could have no node at all.
- **Every load on a raw `(dim, tag)` of a partitioned mesh, and every line, surface and body load on a part.** After
  `g.mesh.partitioning.partition()`, even into one partition, they gave **zero load** without a word. So did a prescribed
  displacement on a raw tag.
- **The same node verbs on a physical group or a label of a partitioned mesh.** They could miss nodes where partitions
  meet, and with a scattered `partition_explicit` also add nodes of the neighbour.
- **`g.constraints.bc`** finds its nodes through the same lookup, so a support on a face with embedded geometry now holds
  the embedded nodes too, and one on a partitioned mesh holds all of its nodes.

On a plain mesh where Gmsh lists exactly the nodes of the target's elements, the records are the same as before, in the
same order, except for the loads below that now raise.

- `g.loads.line(normal=True)` works on a partitioned mesh, where it could stop with "bounds 2 surfaces". A curve that does
  lie between two surfaces still raises.
- **A line or surface load on a part now raises if the part names a curve or face that is no longer in the model.**
  `g.parts.fragment_all(dim=3)` and the booleans of volumes can replace them without telling the part. In a plane model
  `g.parts.fragment_all(dim=2)` can do the same with curves. The load left them out before, or was zero, or went to
  another face or curve on a partitioned mesh. That holds for a part that is itself a face or a curve too. Name the target
  with a physical group or a label **made after the boolean**, for example from the boundary of the part's volumes. One
  made before the boolean can be wrong in the same way as the part, sometimes without a warning, as before.
  Gravity and volume loads on such a part work, on a partitioned mesh too.
- **Four known loads on a part can still be wrong without a message.** For the first three, use a physical group or a
  label made after the boolean, as above:
  - `g.parts.fragment_all()` and the other booleans can leave a part of touching solids or surfaces with the wrong faces
    or curves, as before. **It can lack outer ones that no other part shares**, such as the base or the sides of a slab
    under a smaller block, and it can hold one of another part. A line or surface load on the part is then much too small,
    or acts partly on the other part, even if its total is right. After the default `fragment_all()` there is no error. With
    `dim=` or another boolean, the load raises only if the part names an entity that is no longer in the model.
  - On a partitioned mesh, a lost face can be inside the bounding box of the faces that the part still has. The load
    can then leave it out.
  - A part can be registered from partition entities, and the model partitioned again. Its tags can then be those of
    other pieces. A part registered from a physical group raises if its tags no longer fit.
  - A part of solids that overlap holds the volume they share twice after `g.parts.fragment_all()`. A gravity or volume
    load counts it twice, as before. Use a physical group that names each volume once.
- **A load on a part that holds partition entities raises after `g.mesh.partitioning.unpartition()`, or if the mesh is
  moved**, for example with `g.mesh.editing.affine_transform`. Other changes of the mesh can do the same. A part
  registered from a physical group on a partitioned mesh is one, and its load was right before. Delete the part and
  register it again, or give the load the group.
- **The direction of a normal load can still change after `partition()`**, on a face with a solid on both sides and on a
  curved face whose mean normal is close to zero, such as the whole wall of a cylinder.
  `g.loads.surface.force_resultant_center_mass(normal=True)` and `g.displacements.surface(normal=True)` do not warn
  then. Give them the vector.
- `fem.nodes.select((dim, tag))` and `fem.elements.select((dim, tag))` gave nothing on a partitioned mesh, and
  `fem.elements.select("part")` did not find the part, or found only elements of another one.
- **A target with no mesh nodes or elements to take the load now raises** a `ValueError` that names it, for example a
  gravity load on a volume when only the 2-D mesh was generated. It gave zero load before. If a session with such a load
  ends without a mesh, `g.end()` warns that it did not write the model file.
- **An entity of the target may have no elements, although the mesh has its dimension**: it was never meshed, or it comes
  from a `.msh` file saved without them. Line, surface and body loads now raise and name it; they left out its share
  before. Point loads, face resultants and displacements take the nodes that Gmsh gives, as before, and now warn with
  `TargetWithoutElementsWarning`. On a partitioned mesh they raise.
- The docstrings of `g.mesh.queries.get_nodes`, `get_elements` and `g.plot.label_nodes` now say that they give what Gmsh
  gives for a raw tag, which is not always the target's own mesh.
