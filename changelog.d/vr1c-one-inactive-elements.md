### FIXED — apeGmshViewer hides loads on inactive elements by the viewport's rule, and refuses unmatched stage names (VR1-c, #3162)

The loads overlay now hides the loads of elements that are not active at
the stage on screen by one rule, the same one the viewport uses to decide
which elements it draws. Before, the overlay kept its own copy of that
rule, which hid element loads for results paired with the model by
fem_hash only, while the viewport still drew those elements. A fem_hash
pairing proves the mesh but not the staged program, so it now hides
nothing in either place.

Span loads (the beam diagrams) now refuse a results stage whose name is
empty or matches no `/opensees` stage. Before, they silently used the
`/opensees` stage at the same position as the results stage. The diagram
is drawn interpolated instead, with the reason stated. A stage name that
appears twice is refused the same way by stage activation, the loads
overlay and the span loads, never resolved to the first stage of that
name.
