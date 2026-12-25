### FIXED — `slice()`, `cut_by_plane()` and `cut_by_surface()` no longer delete plates and lines that they were not asked to cut (#3552)

After a cut these three deleted, without a message, every plate and line of the model that bounds no solid and has no
name. The pieces that `g.parts.fragment_all()` makes have none: of a slab of 16 m² on a pedestal, a slice of the pedestal
left 4 m². The same happened after `fragment_pair()` and with shapes drawn with `gmsh.model.occ`, in 2-D models too.

- **Do you cut after `fragment_all()` in a model with plates or lines? Check that they are still there, and run the
  model again if not.** Shapes with a label or a physical group were not deleted.
- A plate that is joined to the solid is not split with it, before and now, and their meshes do not match at the cut.
  Call `fragment_all()` after the last cut.
- What lies in the target is split with it: a line in a slab, a bar or a plate in a solid. A bar in a solid stayed in the
  model beside its two halves, and a second `fragment_all()` stopped with "Unknown OpenCASCADE entity".
- **Do you have a group, a label or a part on something bent that you cut, such as an arc in a slab or the side of a
  cylinder? Check loads and supports on it.** The name could lose pieces or go to another edge: the group of an arc of
  3.14 m named a straight edge of the slab. It now has all the pieces and nothing else. This is also so for a part that
  is a side of the solid, as a slab on a pedestal. `g.model.boolean` and `fragment_all()` do not change here.
- A cut gives the same tags as before, with three exceptions: something lies in the solid that you cut; two targets touch
  without a joint and their faces and edges have names; or the plane only touches a bent solid, such as the side of a
  cylinder, and a face of that solid has a name. Do you use tags after such a cut? Check them.
- `fragment_all()` and `fragment_pair()` no longer leave records of edges and points that are gone, with which
  `generate()` stopped with `GeometryValidationError`.
- A cut now removes only the cutting surface, if it does not stay, and what is left of it. A labelled cutting surface
  goes completely too; the pieces of it outside the solid stayed before. A part, label or group on an edge of it stays.
- `find_orphans()`, `remove_orphans()` and `boolean.fragment(cleanup_free=True)` still look at the whole model. The
  shapes of a part are not orphans any more, except the sides that `g.model.queries.remove()` leaves of a deleted shape.
  If `gmsh.model.occ` changed the part, all that lies in the box it had counts as its shape.
- `load_step()`, `load_iges()` and `load_brep()` with `dedupe=` stopped with `AttributeError`. They now give the
  geometry of an import followed by `g.model.queries.remove_duplicates()`.

**`slice()` and `add_axis_cutting_plane()` now cut wherever the model stands.** Their plane was a square around the global
origin, and it missed a model that stands away from it: a box of 1 x 1 x 1 m with its corner at (0, 2, 0) stayed in one
piece, and `slice()` said nothing.

- **Did you slice a model that is not at the origin? Check that it was cut**: count the pieces.
- The plane now covers the whole model, tilted or not. Its position, its normal and what is above and below it are the
  same. This is also so for `add_cutting_plane()` without `size=`; with `size=` the square stays around your point.
- A `slice()` whose plane meets none of its targets gives a `WarnGeomSliceMissed`.
