### FIXED — apeGmshViewer: hinge markers follow the drawn elements; each viewport derives one SceneInputs (ADR 0145 S2, #3403)

The hinge markers ignored hidden sections, materials and physical groups reached through a declaration, and element
activity: hiding a section or isolating a group left every hinge on screen. They now draw exactly the hinges of the
elements the viewport draws, read from the viewport's `SceneInputs.drawn`.

Each viewport now derives one immutable `SceneInputs` per store event (`src/renderer/sceneInputs.ts`): the drawn
element set, the vertex positions (held while a displacement loads), the held step, displacement, line diagram,
combination and stations, the theme, the clip planes and the camera pose. A field is replaced only when its inputs
change, so its identity is its version. The deformed shape, the drawn set and the hinge, load and contour passes read
it, and the viewport no longer recomputes them. The pure kernels (`visible`, `deform`, `nodeCoords`) moved to
`src/state/kernels/`, behind a dependency-cruiser allow-list of importers that may only shrink. A ratchet test pins
the module-level `let` bindings in `src/renderer` and `src/state` (11 today; they go in S2b).

A skip proof (`test/contract/skips.test.ts`) applies every "UI only" skip of the move table on every fixture and checks
that each `SceneInputs` field stays the same object; it found `setBuildingOtherSide` was not UI only (it writes the clip
slice and flips an elevation's building marks), which is now classed as viewport-drawn. The scene oracle's random walks
draw from the move table.
