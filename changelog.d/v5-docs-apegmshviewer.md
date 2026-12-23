### CHANGED — the docs site teaches apeGmshViewer as the one viewer (V5)

The site no longer teaches a Qt, PyVista or trame viewer, `export_animation`,
`results.session()` or the section builder GUI, all retired by the
2026-12-16 rulings. A new how-to, "Open a model or a run in apeGmshViewer"
(`docs/how-to/view-in-apegmshviewer.md`), covers the install, the four doors
(`g.mesh.viewer()`, `fem.viewer()`, `results.viewer()`,
`python -m apeGmsh.viewers`), the file set the app reads, and the table of
what a model must declare for each picture. "Render a deformed shape or
contour" is rewritten around `fem.render`, `results.render` and
`render_pack` drawn by the app. The tutorials' and examples' "See it"
sections, the results concept page, the section pages, the Studio habitat
page (no Qt host, no pick verbs, no session stills), the design pages, the
install-extras table, the README and the showcase captions follow. The
`docs/api/viewers.md` and `docs/api/results-session.md` pages are left to the
deletion PR. AGENTS.md lists `app-capture` among the required checks and
replaces the Qt lane row with it.
