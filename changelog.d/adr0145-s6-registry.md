### CHANGED — apeGmshViewer: the viewport's layers live in one registry (ADR 0145 S6)

Every store-synced layer (the line diagram, the eight overlay cards, the
`.user.h5` entities, the Gauss markers and the caps) is declared once as a
`LayerSpec` in `src/renderer/layers/registry.ts`: its card, the store paths and
`SceneInputs` fields it reads, and how it syncs. The viewport makes, adds,
syncs and disposes them through a `LayerSet` (`syncLayers`), which syncs a
layer only when one of its declared reads was replaced. `settleCaps`,
`syncGauss`, `syncLineDiagram`, `syncLoads`, `syncEntities`, the per-layer
fields, and the theme, clip-plane and dispose fan-outs are gone. Rules that
changed:

- A layer takes the theme from `SceneInputs.theme` when it syncs, not from a
  `setTheme` call per layer; the principal stresses no longer take the theme
  (their colours come from their colormap).
- A clip-plane change no longer calls `setClippingPlanes` on each layer:
  `SectionClip.beforeRender` already stamps the shared planes on every material
  before each frame, and three.js recompiles a program when the plane count
  changes.
- The Gauss markers and caps roots join the scene with the other layers (scene
  child order changes; nothing draws by it).
- The caps read every held column up front (`capInputs`), so the user-result
  column they wait on is a declared read.
- The layers' `setClippingPlanes` (arrows, step glyphs, cracks, hinges, the
  line diagram, AEM) are removed: the scene's stamp is the one path.

Oracle O4 (`test/contract/layerReads.test.ts`) records what each registered
layer's sync reads over the walks of every contract fixture (coloured by a
contour), the variants contours as states, and a user result and a User
Combination on real files. It fails on a read its spec does not declare, on a
declaration it never reads, and (D7) on a declared read no move replaces
unless a reason is named. The contract's layer lists (`layers.test.ts` LAYERS,
`scene.test.ts` SETUP, which now holds a section plane so O1-O3 compare the
caps) derive from the registry. The move table gains the Gauss markers, the
contour, the selection, the hover and the reference ghost; a viewport-drawn
skip is held to writing no declared read.
