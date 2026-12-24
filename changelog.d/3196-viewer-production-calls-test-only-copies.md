### CHANGED — apeGmshViewer: the app runs the code its tests check; 8 test-only copies settled, 4 GPU mirrors held to their shaders (VR2-d, #3196)

Eight exports of the app were called only by tests, each beside a second copy that the app
itself ran, so a test could pass while the app's copy was broken. Each pair is now one piece
of code. Nothing the app draws or says changes.

- The deformed shape's refusal of an unsigned User Combination is `unsignedShapeRefusal`
  (it replaces `deformedShape` and `NotADeformedShape`), and the state's `deformOf` returns
  its sentence.
- `openH5ByRule` reads the superblock flags through `superblockFlags`, which now takes the
  file's head instead of reading the file a second time.
- `SelectionHalo` sizes its mask with `maskSize` (it replaces `maskBytes`, and keeps the
  1 x 1 floor the app had and the copy lacked).
- A 3-D model opens on `VIEW_HEADINGS.iso`, the `iso` named view; `homeHeading` is gone.
- `readDefinitions` starts from `emptyDefinitions`.
- `pairGeometry`, `arrowShaderSource` and `reconstructSpanDiagramsFromState` are deleted. Their
  tests call what the app calls: `pairSessions`, the shader as three.js compiles it, and
  `reconstructSpanDiagramsForStep`.

Four more functions mirror arithmetic that runs on the GPU, so the app has no JavaScript to
call. They stay, marked as test hooks, each held to its shader by a test: `nodeClipZ`,
`screenArrow`, `shownAt` (it now refuses a texture that is not sampled NEAREST and clamped)
and `expandArrows` (it now draws a reaction's tick as the shader does; it drew an SP bar).

The dead-code baseline falls from 15 test-only exports to 4, and the marked hooks rise from 1
to 4. `windowContentOf` is left for a later slice: removing it is more than the call-site
change this one allowed in `selectors.ts`.
