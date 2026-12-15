### ADDED — apeGmshViewer draws the deformed shape relative to a step

The Deformed card has a new field, "relative to step". Give it a step
number and the deformed shape draws the displacement since that step,
u(k) − u(step), rather than the displacement the file records. The
first step of a pushover carries the gravity load, so measuring from it
shows the push alone, without the wavy floors that gravity sag gives
once scaled. Leave the field empty for the displacement as recorded;
that is the default. The card's note says when the shape is relative. A
step the stage does not have, or a mode shape, refuses with the reason.
