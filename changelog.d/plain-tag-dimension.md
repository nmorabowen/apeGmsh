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
- **Did you wrap a soil surface with `g.parts.add_absorbing_shell_2d()` in a model that also has solids? Run it again.**
  If a solid had the number of the soil surface, the absorbing skin was not joined to the soil, without an error: the
  mesh had two nodes at each place where they meet. If a solid had the number of a surface of the skin, that surface was
  not joined. This was so for `box="soil"` and `box=(2, 1)`. A plain number of the soil surface stopped with an error,
  and works now.
- **Did you give `g.model.geometry.add_void_sweep()` a list of curves as the profile and a wire as the path? Check that
  the hole is there, and run the model again.** The call swept a line that has the number of the profile and not the
  profile, so the void was a surface and not a solid, without an error. No solid is needed for this. `apply_voids()` left
  the void out without an error if the model had another one: a host with two such holes lost only one.
  `g.mesh.generation.generate()` then stopped with "stale entries" or "unapplied void tools", but a mesh made after
  `remove_orphans()`, or a part or STEP file saved from such a model, lacks the hole. With a list of curves as the path
  the void was right.
- **Did you make a point, line or surface with `sync=False`, and give its plain number to a call before
  `g.model.sync()`? Check it.** If the model had another shape with that number, also a line or a point, the call took
  that one, without an error: `extrude(1, ...)` extruded line 1 and not the new surface 1, and `fuse(1, 2, dim=2)` left
  the two plates apart. `load_step()`, `load_iges()` and `load_brep()` with `fuse=True, sync=False` did not join the
  plates either. These, the other calls of `g.model.boolean` and `g.model.transforms`, `remove` and `g.model.select` take
  the new shape now. **Always call `g.model.sync()` before you give a new shape to a mesh call**: on a point made with
  `sync=False`, `g.mesh.sizing.set_size()` loses the size without an error, as it did for `(0, 9)`, while `boundary`,
  `adjacencies`, `bounding_box` and `set_transfinite` stop with an error such as "Unknown model face". For a solid made
  with `sync=False` nothing changes: call `g.model.sync()` first.
- **Do you give `mass`, `center_of_mass` or `bounding_box` of `g.model.queries` a NumPy integer with `dim=0`, `1` or `2`?
  Check the values.** `g.model.queries.adjacencies()` returns such integers. They gave the value of the solid with that
  number, and now that of the shape of `dim=`. A Python `int` was right before.
- **These take surfaces without `dim=`, so check them too:** `extrude`, `revolve`, `sweep`, the profile of
  `g.model.geometry.add_void_sweep()` along a wire, and the cutting surface of `cut_by_surface()` and `cut_by_plane()`.
  If a solid had the number, they stopped with an error.
- **Do you give `set_size()` the plain number of a solid or a plate? Give `(3, 1)`, or `dim=3`.** `set_size` with a plain
  number now sizes that point only, where before it could size a whole solid with the same number: `set_size(1, 0.1)`
  sizes point 1, and not the eight corners of solid 1.
- **Did you import plates with `load_step()`, `load_iges()` or `load_brep()` and `fuse=True` into a model with solids?
  Check that the plates are joined.** If solids had the same numbers, the call joined those and not the plates.
- Nothing changes for constraints that are given numbers: `g.constraints.tie(1, 2)` still ties solids 1 and 2 if they exist.
- Nothing changes for names and for `(dim, tag)` pairs, except for three calls that use plain numbers inside: the
  absorbing skin, and `cut_by_plane()` and `add_void_sweep()` along a wire. If a solid had the number of the surface,
  the last two stopped with an error for its name or pair too, and work now.
- Nothing changes for calls with `dim=3` or without `dim=` where that is the default, and for a number that no shape of
  dimension `dim=` has: it is looked for from solids down to points, as before.
- `remove([1], dim=2)` on the face of a solid leaves the face, because OCC does not remove it. The same holds for every
  shape that bounds another one. The shape now keeps its label too. If you give it as `(2, 1)`, or without `dim=`, it
  still stays and loses its label, as before.
