### FIXED — a plain tag number now means the shape of dimension `dim=`, also when a solid has the same number (#3557)

Line 1, surface 1 and solid 1 are three different shapes. `dim=` was ignored for a plain number if a shape of a higher
dimension had it too, and the call worked on that one without a message: `g.model.queries.remove([1], dim=2)` deleted
solid 1, `g.model.boolean.cut(1, 2, dim=2)` deleted solid 2, and `g.model.transforms.extrude(1, ...)` stopped with
"Solids are not Processed".

- **Does a script give a plain number together with `dim=0`, `1` or `2`, in a model with solids or plates? Check it, and
  run the model again if the number is also that of a solid or a plate.** This is about `remove`, `boundary` and
  `adjacencies` of `g.model.queries`; all of `g.model.transforms` except `thru_sections`; `fuse`, `cut`, `intersect` and
  `fragment` of `g.model.boolean`; `g.model.select`; `g.model.io.heal_shapes`; `g.mesh.sizing.set_size`;
  `g.mesh.structured.set_transfinite`; and `g.mesh.editing.relocate_nodes`.
- **These take surfaces without `dim=`, so check them too:** `extrude`, `revolve`, `sweep`, and the cutting surface of
  `cut_by_surface()` and `cut_by_plane()`. In a model that also has solids they stopped with an error.
- **Do you give `set_size()` the plain number of a solid or a plate? Give `(3, 1)`, or `dim=3`.** A plain number is a
  point there, as its documentation said: `set_size(1, 0.1)` now sizes point 1 and not the eight corners of solid 1.
- **Did you import plates with `load_step()`, `load_iges()` or `load_brep()` and `fuse=True` into a model with solids?
  Check that the plates are joined.** If solids had the same numbers, the call joined those and not the plates. `add_absorbing_shell_2d()` with a plain number stopped with an error.
- Nothing changes for names, for `(dim, tag)` pairs, for calls with `dim=3` or without `dim=` where that is the default,
  and for a number that no shape of dimension `dim=` has: it is looked for from solids down to points, as before.
- `remove()` of a shape that bounds another one, such as the face of a solid, changes nothing: Gmsh does not delete it. It
  now keeps its label too, which it lost before.
