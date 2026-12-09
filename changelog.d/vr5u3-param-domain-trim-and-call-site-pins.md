### FIXED — apeGmshViewer: an element group's PARAM_DOMAIN is read as Python reads it (#3272)

The viewer read an element group's `PARAM_DOMAIN` three ways. The Gauss-point
and layered-shell readers did not trim it at all, and the line-station reader
trimmed only NULs and spaces. So `"[-1,1] "` or `"[-1,1]\t\n"` made the viewer
warn, refuse to extrapolate to nodes, or refuse the line stations, where
Python's `_basis_attr` strips all whitespace from both ends (`.strip()`) and
reads the domain as `[-1,1]`. All three reads now use one rule that matches
`.strip()`, including the characters where Python and JavaScript disagree on
what counts as whitespace. NUL padding in a fixed-length attribute reads the
same on both sides. A NUL followed by more bytes still differs, because h5wasm
cuts a string at its first NUL, as it does for `PARTITION_REDUCTION`. Tests now
pin the trim rule at each place the viewer trims strings, so swapping one rule
for another fails the suite.
