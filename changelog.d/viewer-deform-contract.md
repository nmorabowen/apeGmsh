### FIXED — viewer: overlays on links deform, and the reference ghost redraws

Two viewer bugs where the drawing did not follow the deformed shape:

- **Overlays on undrawn nodes stayed undeformed.** Vectors, supports, hinges,
  springs and loads placed on a node that is not a vertex of any drawn line or
  face (link and zero-length nodes) were drawn at the node's undeformed
  coordinates. Every mesh overlay now reads its node positions from one source,
  `overlayInputs` in `renderer/deform.ts`, which also places those nodes at
  x + scale·u.
- **Switching "reference ghost" off left the ghost on screen** until the next
  orbit or scrub. The toggle changed the scene without asking for a frame.

A new cross-layer contract test (`apeGmshViewer/test/contract/layers.test.ts`)
holds every mesh overlay to the same rules: it draws on a fixture, a live layer
equals a fresh one after any sequence of steps, scale changes and toggles, and
its points move by exactly scale·u of their node. A new overlay class fails the
test until it is registered or listed as exempt with a reason.
