### REMOVED — the `viewer` and `animation` extras, the `qt` test marker and the Qt quirk rules (V5)

The Qt and PyVista viewers are gone, so their dependencies go too. The
`viewer` extra (PySide6, pyvista, pyvistaqt, vtk, qtpy, trame and its
plugins, ipywidgets, nest_asyncio2) and the `animation` extra (imageio and
imageio-ffmpeg) are deleted, and `[all]` no longer pulls any of them.
apeGmshViewer, driven through `apeGmsh.agent_view`, is the only viewer;
it is a separate app, not a Python extra. An install that still names
`apeGmsh[viewer]` gets pip's unknown-extra warning and the core package,
so it does not break.

`python -m apeGmsh doctor` check D4 now looks for the app through
`agent_view.find_viewer()`. It reports the executable it found, or the
install hint as a warning on Windows. On any other platform it reports that
apeGmshViewer is Windows-only today.

The `qt` pytest marker is retired, along with the `and not qt` every CI lane
repeated. The CI lanes stop installing the Qt and VTK system libraries
and keep the ones gmsh needs, and `.github/ci-constraints.txt` drops the
39 pins that nothing installs any more.

The quirk lint retires `qt-process-isolation` and `qt-worker-gc`, whose
code is deleted. A new rule, `viewer-stack-import`, replaces `vtk-import`:
an import of vtk, pyvista, pyvistaqt, a Qt binding or trame anywhere under
`src/` is a finding, with no waiver and no allowlist.
