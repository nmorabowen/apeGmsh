### DOCS — ADR 0144 records the retirement of the Qt and PyVista viewers, and the viewer task guides now cover apeGmshViewer

ADR 0144 writes down the maintainer's rulings of 2026-12-16 (V5, chain V):
every Qt and PyVista surface leaves apeGmsh, apeGmshViewer is the only
viewer and the only still renderer (Windows only for now; Linux and macOS
refuse naming the install), the modelling viewer and the section GUIs go,
and removed methods raise naming their replacement for one release. It
amends ADR 0095: the studio keeps its MCP server, `lookup`, `profile`,
`assess` and replay, and loses its Qt host and the pick verbs `highlight`,
`get_selection` and `promote_selection`. The `app-capture` lane
(windows-latest, #3379, required since 2026-12-16) replaces the VTK stills
tests. The evidence is the V5 parity table.

ADRs 0042, 0045, 0047, 0056, 0058, 0081, 0083, 0084, 0087, 0088, 0089,
0090 and 0098 are marked superseded; 0076, 0078, 0080, 0094, 0095, 0112,
0116 and 0128 carry dated amendment notes, and 0014, 0020 and 0026
pointers. The decision texts are unchanged.

The contributor guides `apegmsh-viewer-results`, `apegmsh-viewers-change`
and `apegmsh-viewers-visual-check`, and the `viewer-ui-designer` agent, now
guide changes to apeGmshViewer: the app wall, the one store, the IPC
doors, the ratchets, the `app-tests` and `app-capture` lanes,
`apeGmsh.agent_view`, and golden refresh from CI's Windows frames.
`architecture/viewer-integration.md` and the consumer pointer in
`architecture/h5-schema.md` name the app as the consumer.
