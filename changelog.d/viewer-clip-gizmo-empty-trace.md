### FIXED — apeGmshViewer: a section plane moved beyond the model's box no longer throws (#3419)

A section plane whose offset put it outside the model's box (a typed offset of 100, or just past either face)
threw `Cannot read properties of undefined (reading 'count')` from the plane gizmo, because its trace was empty
and the line distances were still computed. An empty trace is now hidden, and the line is drawn again when the
plane comes back inside.
