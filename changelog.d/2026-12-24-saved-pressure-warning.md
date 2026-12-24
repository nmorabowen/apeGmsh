### ADDED — a warning when the saved file holds a pressure in the opposite direction

`g.end()` and `g.save()` write the whole meshed model. If you analyse a shell
that is a face of a meshed CAD volume, with `get_fem_data(dim=2)`, the file
also holds the volume. There, a `g.loads.surface.pressure` with
`reduction="consistent"` pushes into the volume, and this can be the opposite
direction to the one you analysed. Until now nothing said so.

Now a `PressureDirectionWarning` says so, one for each load and file. It names
the load and the file, and says on how many faces the direction differs from
the last model you extracted.

**What to do when you see it.** Your analysis is not affected, and the file is
the same as before. If you will read the loads back from that file, save the
model you analysed instead: call `fem.to_h5(path)` with a file name that the
session does not use.

There is no warning when the directions agree, when you extracted nothing
before the save, or when `g.end()` keeps the file that `apeSees(fem)` wrote,
because that file holds the analysed model.
