### FIXED — `slice()`, `cut_by_plane()` and `cut_by_surface()` no longer delete plates and lines that they were not asked to cut (#3552)

After a cut these three deleted, without a message, every plate and line of the model that bounds no solid and has no
name. The pieces that `g.parts.fragment_all()` makes have none: of a slab of 16 m² on a pedestal, a slice of the pedestal
left 4 m². The same happened after `fragment_pair()` and with shapes drawn with `gmsh.model.occ`, in 2-D models too.

- **Do you cut after `fragment_all()` in a model with plates or lines? Check that they are still there, and run the
  model again if not.** Shapes with a label or a physical group were not deleted.
- A plate that is joined to the solid is not split with it, before and now, and their meshes do not match at the cut.
  Call `fragment_all()` after the last cut.
- A cut now removes only the cutting surface, if it does not stay, and what is left of it. A labelled cutting surface
  goes completely too; the pieces of it outside the solid stayed before. A part, label or group on an edge of it stays.
- `find_orphans()`, `remove_orphans()` and `boolean.fragment(cleanup_free=True)` still look at the whole model. The
  shapes of a part are not orphans any more, except the sides that `g.model.queries.remove()` leaves of a deleted shape.
- `load_step()`, `load_iges()` and `load_brep()` with `dedupe=` stopped with `AttributeError`. They now give the
  geometry of an import followed by `g.model.queries.remove_duplicates()`.

**`slice()` and `add_axis_cutting_plane()` now cut wherever the model stands.** Their plane was a square around the global
origin, and it missed a model that stands away from it: a box of 1 x 1 x 1 m with its corner at (0, 2, 0) stayed in one
piece, and `slice()` said nothing.

- **Did you slice a model that is not at the origin? Check that it was cut**: count the pieces.
- The plane now covers the whole model, tilted or not. Its position, its normal and what is above and below it are the
  same. This is also so for `add_cutting_plane()` without `size=`; with `size=` the square stays around your point.
- A `slice()` whose plane meets none of its targets gives a `WarnGeomSliceMissed`.
