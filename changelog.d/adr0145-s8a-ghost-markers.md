### CHANGED - apeGmshViewer: the reference ghost and the missing-displacement markers are registry layers (ADR 0145 S8a)

The two drawings of the deformed shape that `viewport.ts` built inline are now
layers of the registry (`src/renderer/ghost.ts`, `layers/registry.ts` `ghost` and
`missingMarkers`), each with its declared reads and one writer per property:

- The reference ghost reads the mesh, the drawn set, the ghost switch, the phase
  kind, the edges and opacity switches, the frame extrusion and offsets switches,
  the positions and the theme. A step, a scale or the deformed shape switched
  replaces the positions only, an update in place that shows or hides it. It is
  built only while the ghost is on (it was built on every rebuild, the default
  off included), and its visibility has one writer: the two writers of #3406
  (`applyVisibility` and `redeform`) are gone, so their two entries leave the
  `KNOWN` ledger (3 to 1). The ghost composite's per-frame pass stays a
  frame-driven writer outside the scene digest. The ghost switch has no card:
  the caps and the line diagrams read the whole deform slice, so the switch
  rebuilds them, and a card would put that under O7's rule R5 (#3438).
- The missing-displacement markers read the mesh, the phase kind, the drawn set,
  the positions and the theme. A scrub writes their one buffer in place (it was
  rebuilt on every step) and uploads it again only when a marker moved.

The maps from what is drawn to the mesh's primitives (outline edges, plain lines,
extruded frames) are one function, `deform.ts` `drawnMaps`, which the viewport
and the ghost both draw by. `viewport.ts` is 1789 lines (1831).

The tests: the move table switches the edges, the frame extrusion and the offsets
(they were viewport-drawn skips); O4 and the layer contract walk contour_nodata
from its stage erect, which draws nodes with no displacement; missedFrame has the
ghost alone (switched on, off and on: the stale-ghost gesture) and the markers
alone as the only writer of a frame (three elements isolated in turn hold
their in-place upload); O7 holds the markers to no build and no
allocation on a scrub and a scale; and `test/contract/deformLayers.test.ts` checks
A to B to A and B against a fresh run for each gesture of the two layers.
