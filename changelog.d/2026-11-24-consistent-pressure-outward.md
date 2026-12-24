### FIXED — consistent pressure pushes into the solid, and an unclear direction warns

A positive `g.loads.surface.pressure` pushes into the solid behind the face.
The default reduction already did this. With `reduction="consistent"` the
direction came from the node order of the face elements, so on some surfaces
the pressure pulled. Both reductions now push into the solid when every face of
the target has a solid behind it, on one side only.

**What changes in your results.** With `reduction="consistent"`, the sign
reverses on the surfaces where the node order pointed into the solid:

- the wall of a cavity or of a hole;
- one of the two lips of a crack;
- the base of an extruded body, such as a slab extruded upwards;
- a shell that lies on a solid.

If you used a minus sign to correct one of these, remove it. The outer faces of
an `add_box` do not change.

The default reduction changes in two cases only, where all or part of the load
could point the wrong way:

- at the front of a crack whose faces are quadrilaterals;
- on solids of an element type that the old code did not know, which it
  reported as `unsupported 3-D element type`. These are 18-node prisms,
  14-node pyramids, and some types of order 3 or more. The pyramids appear
  when a volume of tetrahedra has a recombined (quadrilateral) face and you
  call `set_order(2)`. If you used a minus sign to correct such a load, remove
  it.

**New warning, `PressureDirectionWarning`.** Sometimes the model does not say
which way the pressure should push:

- a face has a solid on both sides, such as a footing on soil or a plate buried
  in it;
- some faces of the target have a solid behind them and others do not;
- neighbouring faces are pushed from opposite sides, so that the load partly
  cancels. Shells whose normals disagree do this, and until now they did it
  without a message.

In these cases the load is the same as before, in each reduction, and the
warning says how many faces are concerned. Check the direction of the
resultant. If the surface is flat, `g.loads.surface.traction` on the same
target lets you give the direction as a vector.

**Shells taken from CAD volumes.** Only the solids that are in the analysis
count, and a model extracted with `get_fem_data(dim=2)` has none, so its loads
do not change. If the volumes are meshed, the default reduction still pushes
into the CAD volume, and `consistent` pushes against the normal of the shell
elements: the two can have opposite signs, without a warning.

The files that the session writes do change: the `model.h5` that `g.end()`
writes on its own, and any file you write with `g.save()`. They hold every
dimension, volumes included, so there `consistent` pushes into the volume, and
the load can have the opposite sign to the one you analysed. `g.end()` does not
warn about a pressure that your script has already extracted, and `g.save()`
does not warn when the volumes make the direction clear.

To save the analysed model, call `fem.to_h5(path)` with a file name that the
session does not use. The session's own file is the one in `save_to=`, or
`<model_name>.h5` beside the script when you give none. `g.end()` replaces what
you saved there before it, without a message.

The rule is for the default nodal form, and `target_form="element"` does not
change. Neither do
`surface.force_resultant_center_mass(normal=True)` and
`g.displacements.surface(normal=True)`.
