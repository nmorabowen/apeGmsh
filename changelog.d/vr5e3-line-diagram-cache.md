### FIXED — apeGmshViewer: the deformed 3-D line diagram builds once per step again when the model has a zero-length segment (#3315)

The effects (the line-diagram range and the panel's beam summary) and the
3-D line-diagram layer share one cache slot in `buildLineDiagram3D`, so
one of them builds a step's geometry and the other reuses it. With the
deformed shape on, the viewport draws a zero-length segment (a
`zeroLength` spring) undeformed, but the effects moved its two ends apart.
The two cache keys then differed, the slot alternated between them, and a
step scrub built the geometry three times per step instead of once. The
effects, and the layer's own displacement path, now keep zero-length
segments zero-length as the viewport draws them. A step scrub builds once
per step, deformed or not.
