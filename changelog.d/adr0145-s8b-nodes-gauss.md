### CHANGED - apeGmshViewer: the node markers are a registry layer, and the Gauss layer reads only its switch and size (ADR 0145 S8b)

The node markers that `viewport.ts` built, resized, showed and moved inline are a
layer of the registry (`src/renderer/nodeLayer.ts`, `layers/registry.ts` `nodes`),
with declared reads and one writer per property:

- `nodes` reads the switch and size of the markers, the mesh, the phase kind, the
  drawn set, the positions and the theme. It is built while the markers are on (off,
  they cost nothing), from the drawn set; a step, a scale or the deformed shape
  switched replaces the positions only, an update that writes the buffer it has and
  uploads it only when a marker moved; the size resizes the point and its rim; the
  switch shows and hides the root, which is hidden on the geometry phase as the mesh
  is. Four writers in `viewport.ts` (`syncNodes`, `buildNodePoints`, the `redeform`
  block and the `rebuild` call) are gone; `viewport.ts` is 1743 lines (1789).
- The Gauss and beam-station layer was already a layer (ADR 0145 S3). Its reads are
  now `gaussPoints.on` and `gaussPoints.size`, not the whole slice: the count of
  points it places and reports (`gaussMeasured`) no longer syncs it again.

Not moved: the selected-node highlight (it shares the surfaces' machinery and goes
with them in S8c) and the hover mark (it follows the pointer).

The tests: the move table switches the markers and their size (they were
viewport-drawn skips); the layer contract walks `nodes`; missedFrame has the node
markers alone and the Gauss points alone as the only writer of a frame, each with
a scale drag and a step that move values in place, so that a dropped
`needsUpdate` is a stale upload; O7 holds both layers to no build and no allocation
on a scrub and a scale; and `test/contract/markerLayers.test.ts` checks A to B to A
and B against a fresh run for each gesture of the two layers (size, switch, step,
scale, stage, hidden and isolated elements, theme, the deformed shape). The O1
runner is shared with `deformLayers.test.ts` (`test/contract/o1.ts`).
