### REMOVED — the Qt and PyVista viewers: apeGmshViewer is the only viewer (V5 PR3)

The in-process Qt/PyVista viewers are deleted, as the maintainer ruled on
2026-12-16. `src/apeGmsh/viewers/` keeps only its launcher
(`python -m apeGmsh.viewers`), `results/session/` (the `ResultsSession`
document) is gone, and so are the section builder GUI and the studio's Qt
host. Section computations, their matplotlib figures, the custom-scalar
Python API and every studio verb that does not need a window stay.

For one release each removed public name raises an `AttributeError` that
names its replacement (`apeGmsh._removed.removed_attributes`):

- `g.model.viewer()`, `apeGmsh.ModelViewer` / `SelectionPicker`: no
  replacement, apeGmsh is code first; `g.mesh.viewer()` opens the meshed
  model in apeGmshViewer.
- `apeGmsh.MeshViewer`: `g.mesh.viewer()` or `fem.viewer()`.
- `apeGmsh.settings`, `apeGmsh.theme_editor`: apeGmshViewer keeps its own
  preferences and themes.
- `results.session`, `results.show_web`, `results.serve_web`:
  `results.viewer()`; `results.render(path)` / `render_pack(dir)` for stills.
- `results.export_animation`: no replacement yet;
  `results.render(path, step=N)` writes one still per step.
- `apeGmsh.sections.launch_builder`, `SectionProperties.viewer()`:
  build in code with `SectionDocument`; look with `plot_section()` /
  `summary()`.

The studio loses `highlight`, `get_selection`, `promote_selection`,
`animate`, `render(session=)`, `results_pin(session_snapshot=)`, the host
window and `host.json`; `python -m apeGmsh.studio --animate` exits 2 with
the replacement. The studio contract is now 1.9.0 (the `highlight` and
`host` kinds are gone). CI drops the `qt-window-tests` lane.
