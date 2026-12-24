### CHANGED — apeGmshViewer: `state/lineDiagram.ts` is split into beam axes, 3-D geometry and beam chains (pure move, #3216)

`state/lineDiagram.ts` keeps the state, defaults and keys and re-exports every name it used to define. The beam-axis code is in `state/beamAxes.ts`, the 3-D builder and its cache in `state/lineDiagram3D.ts`, the hover and chain code in `state/beamChains.ts`, and the shared component metadata in `state/lineDiagramFields.ts`. No importer changed and no behaviour changed.
