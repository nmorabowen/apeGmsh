### FIXED — groups, labels and parts keep all their faces and edges through a fragment, a slice and the removal of duplicates

**Run these models again.** They have a load, a mass or a constraint on a
physical group, a label or a part that was made **before** one of these calls,
and that names faces, edges or points, or a part whose faces or edges are loaded:

- `g.parts.fragment_all()`, `g.parts.fragment_pair()`
- `g.model.boolean.fragment`
- `g.model.geometry.slice`, `cut_by_plane`, `cut_by_surface`
- `g.model.queries.make_conformal`, `remove_duplicates`, and
  `g.parts.import_step(..., dedupe=True)`

The results can change **without an error**. These calls give new numbers to
faces and edges, and a name could lose some of its own, or keep some that were
gone. The load on it was then too small, or acted on another shape. For
example, a load on the six faces of a cube that touches another block acted on
fewer faces. Now the name has all of the shape that it was given, each piece once.

- A gravity load on a part whose solids overlap counted the shared volume twice.
  It counts it once.
- A load on a part whose shapes were removed raises. It could act on a new shape
  that had got the same number.
- A bar or a plate that lies in a solid or in a slab, and is cut alone, stays
  joined to it. The old one does not stay beside the pieces. This holds also in a
  model that has no names yet.
- **`g.model.boolean.fragment` can now stop with an error**: when a shape in the
  call lies in or on a body that is not in the call, and the other shapes would
  divide that body too. Before, the two could come apart and share no nodes. The
  message names the body, and nothing was changed. Put the body in the call as
  well, or use `g.model.geometry.slice`, which divides only its targets.
  `g.parts.fragment_all(dim=...)` and `make_conformal(dims=[...])` can stop in the
  same way, when a dimension that you left out has such a body. The model does not
  need to have names for it.
- `g.model.queries.make_conformal()` on touching solids or plates, in a model
  without names: Gmsh kept old faces and edges, and the call or the mesh could
  stop (`Could not fix wire`, `PLC Error`). Now Gmsh has the new ones.
- The number of faces, edges and points can differ from before in a model with
  groups, labels or parts, because no shape is left twice at the same place. Use
  names instead of tag numbers. A model without any names gets the same tags as
  before, except when a shape in the call lies in or on a body that is not in it.
- A shape that got other sides loses the mesh settings that were put on it before
  the call, such as `transfinite` or `recombine`. Make these settings after the
  last fragment or slice. A shape that did not change keeps them.

**Not fixed yet:** `g.model.boolean.cut`, `intersect` and `fuse`,
`g.parts.fuse_group()`, and moves of a shape that shares faces or edges with
another one. Make the groups and labels after these. They come in the next two
changes.
