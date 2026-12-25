### ADDED — apeGmshViewer: the markers on nodes with no displacement can be turned off

A deformed shape marks every drawn node the results stage has no displacement
for with a grey square. On a stage that records only part of the model, the
squares cover the rest of it. The Deformed card now has a **markers** button
beside that count, and the command palette has the same toggle. Markers are on
by default. Turning them off hides only the squares: those nodes stay
undeformed, and the card and the banner still say how many there are. A view
written as `apegmsh-view/1` always draws them, so a snapshot taken with them
off says so.
