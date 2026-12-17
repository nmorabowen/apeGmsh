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

Oracle O4 (`test/contract/layerReads.test.ts`) records what each registered
layer's sync reads over the walks of every contract fixture, and fails on a
read its spec does not declare and on a declaration it never reads. The
contract's layer lists (`layers.test.ts` LAYERS, `scene.test.ts` SETUP) derive
from the registry, and the Gauss markers join the move table.
