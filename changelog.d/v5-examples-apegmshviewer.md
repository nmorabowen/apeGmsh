### CHANGED — examples move to apeGmshViewer: no Qt or PyVista viewer call is left in `examples/`

The Qt and PyVista viewers leave apeGmsh (the V5 retirement), and apeGmshViewer
is the only viewer. The notebooks under `examples/` no longer call the removed
ones. Every `g.model.viewer()` is dropped. The 37 `results.viewer(blocking=...)`
calls become `results.viewer()`, which opens the run in apeGmshViewer and reads
the `.ladruno` beside the model `.h5`, so those notebooks now say it needs the
Ladruno fork's recorder; `APEGMSH_SKIP_VIEWER=1` still skips it. `g.mesh.viewer()`
stays. The archived notebooks whose `Results` is built in memory from numpy
arrays have no file for the app to read, so their viewer call became a comment.

The two notebooks that drove pyvista (`example_plate_viewer` and the archived
`plate_viewer_v2`) lose their probing and offscreen-rendering sections, and the
archived `frame3D_slab_opensees_manual_results` loses its pyvista plot; their
VTU export for ParaView stays.
