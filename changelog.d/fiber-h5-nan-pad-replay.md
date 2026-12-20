### FIXED — a `model.h5` with a Fiber section of rect patches or straight layers rebuilds again: the reader drops the NaN padding

`OpenSeesModel.from_h5(path).build("py")` (and `"tcl"`) refused every
archive whose Fiber section held a `rect` patch or a `straight` layer,
with `BridgeError: patch rect: argument 8 is nan`. The writer stores
`/patches/coords` as `float[8]` and `/layers/line` as `float[6]` and pads
the shorter kinds with NaN, as the schema says; the reader copied the
padding into the replayed `patch` / `layer` arguments, and the deck
emitters' non-finite guard (#1356) rejected them. `build("live")` passed
the NaNs to openseespy, which ended the Python process.

The reader now drops the trailing NaN padding, but never below the
kind's own coordinate count (`rect` 4, `circ` patch 6, `quad` 8,
`straight` and `circ` layer 4), so a NaN among a patch's real
coordinates is still refused. The file format is unchanged; archives
written before this fix rebuild without being rewritten.
