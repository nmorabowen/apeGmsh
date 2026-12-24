### FIXED — supports, ties, links and contact take every node of their target, embedded and partitioned (#3525)

Every verb of `g.constraints`, with `g.embed` and `g.reinforce`, now takes the nodes of its target's own elements, as
`g.masses.point` does since #3518.

- **Supports, ties and links on a face with embedded geometry now reach the embedded nodes, on a mesh without
  partitions too.** Those of a line, wall or point embedded in the face, such as a wall foot in a slab, were left out
  without a word: free where the support should hold them, open where the tie should close. **The results of such a
  model change. Run it again.**
- **They no longer need the mesh to say what bounds an entity.** A `.msh` file of version 2.2 does not say it, and
  neither does a mesh from the STKO import, so a support or link missed the ends
  of a curve and the edges of a surface or solid. **Run a model like that
  again.**
- **After `g.mesh.editing.remove_duplicate_nodes()` an entity keeps the nodes it shares.** The merged nodes stay on one
  of the entities that touch. A support on the other one missed them, or found no nodes and raised. **Run a model like
  that again.**
- **After `g.mesh.editing.crack()` a target gives the nodes of its own side.** A support beside an open crack held nodes
  of the other lip in place of its own. A group of one lip, such as `Crack_normal`, and any other target at the crack
  could miss nodes. `g.masses.point` on such a target also gave mass to the other lip. **Run a model like that again.**
- **A curve or surface built by hand gives every node that its elements use**, also one that you put on another entity.
  Before, that node was left out. **Run a model like that again.**
- **One exception: a curve on the slave side of `contact`, `contact_plane` or `interface`** still leaves out a node of
  its elements that Gmsh puts on another entity, as a curve built by hand uses that to keep a node out of the contact.
  Gmsh shows other curves alike, so such a slave curve also misses a node after `remove_duplicate_nodes()` or `crack()`,
  and an end in a `.msh` 2.2 or STKO mesh, without a warning. It no longer takes a node of the other lip of a crack.
  After `partition()` a warning names the nodes that are left out. Gmsh may also have moved the node onto the curve;
  then it comes back without a warning, as before. A slave surface has no such exception.
- **After `g.mesh.partitioning.partition()` they give the nodes of the mesh without partitions.** Before, a group or a
  label could miss nodes where partitions meet, or add nodes of the neighbour. A node between two hosts of `embedded`,
  `g.embed` or `g.reinforce` also takes the same host as without partitions. A raw `(dim, tag)`, `*_entities=` and
  `node_to_surface` found nothing, and raised. **Run a partitioned model with such a constraint again.**
- **A tie with a part or a volume as master no longer ties to the cuts between partitions.** Gmsh meshes those with
  faces of their own inside the solid, and slave nodes could be tied to them. **Run a model like that again.**
- `node_to_surface` can be declared after `partition()` with a group or a label.
- **An entity of a target may have no elements**: it was never meshed, or its `.msh` file does not have them (save it
  with `Mesh.SaveAll`). A verb that needs nodes takes those that Gmsh gives, as before, and now warns with
  `TargetWithoutElementsWarning`. After `partition()` it raises. A verb that needs elements, such as the master of a tie
  or contact, or the host of `embedded`, raises and names the entity. It could leave it out without a word.
- A raw `(dim, tag)` that is not in the model raises and names the target, also beside others that are.
