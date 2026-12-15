### CHANGED — apeGmshViewer does not draw mesh cells a run did not have

A deck built with plain `ops` on an apeGmsh mesh may leave mesh cells out
of the run. OZIEL replaces its S1 spandrel shells with beams. On a
results step the app drew those cells undeformed and without values,
which tore the deformed shape apart where they met cells that moved.
When results pair by `fem_hash` and their element ids are verified,
the app now hides every mesh cell whose id the results stage's
`MODEL/ELEMENTS` does not list. It hides them as stage activation hides
inactive elements, and the readout counts them as inactive. On the mesh
and stage phases every cell is drawn.
