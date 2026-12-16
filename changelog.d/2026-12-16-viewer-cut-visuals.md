### CHANGED — apeGmshViewer section planes draw a thin trace and small screen-space handles instead of a veil and a giant arrow (ADR 0143 S1b)

A section plane used to be a translucent quad over the whole model with an
arrow sized to the model, so a 60 m building got an arrow several metres
long and the plane veiled the view it was cutting. Following ADR 0143 D5:

- **The trace.** A plane draws as its section of the model's box, grown by
  1 % of the diagonal: a 1.25 px line that the model hides where it lies
  behind it. It is dashed while the plane does not cut (unchecked, or
  "Apply cuts" off), and 1.5 px and brighter while the plane is in edit,
  hovered or dragged. Nothing fills the plane at rest.
- **The handles** are a 48 px arrow and a 10 px rotate knob 13 px past its
  tip, in CSS px at any zoom, model size or DPR. The arrow is foreshortened
  with the view and becomes a face-on glyph (a dot, or a cross when the kept
  side faces away) below 14 px. They show for the plane in edit, and on
  hover over a trace or a handle, staying 400 ms after the pointer leaves.
  The anchor stays off the panels and the view cube.
- **Only the handles grab.** A press on the shaft slides the plane, a press
  on the knob rotates it about the anchor, and a press anywhere else on the
  plane is a pick of the model under it.
- **The drag fill.** While a handle or the card's slider moves the plane,
  its trace fills at 7 % opacity, fading out over 150 ms on release.
- **The caps** take the theme's colour and a 1 px outline, so a cut reads
  as a section in a drawing, in the light theme as in the dark one.
- **The controls.** The row's eye is now "edit", and only one plane is in
  edit at a time; the footer's "Show plane gizmos" is now "Show traces",
  and Spotlight's commands say the same. An agent's still or an offered view
  puts no plane in edit, so it draws no handle.
