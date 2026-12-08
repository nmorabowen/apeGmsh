### CHANGED — apeGmshViewer: returning to an element contour reuses its join to the mesh instead of making it again (#3330)

Since #3326, picking an element field again after a nodal one joined its
rows to the mesh again and checked the extrapolation again, on the UI
thread: about 0.75 s per million hex elements, each time. The effects now
keep the last join they made, with the model declarations and cell blocks
it was made from, and land it again when the same field, read, stage and
mesh come back with those two unchanged. A re-read, another stage, file,
mesh or field, or a model whose declarations or blocks changed is joined
again. Only one join is kept, so the most recent field is the one that
returns without the wait. The kept join is dropped as soon as the model
changes, so a closed or replaced model is not held in memory.
