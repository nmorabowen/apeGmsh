### ADDED — the building grid overlay in apeGmshViewer: grid bubbles, level tags, Show grid (ADR 0143 S4)

A building view now draws its grid lines and levels the way a drawing does.
Grid lines are 1 px dashed 12 / 4, with a Ø 22 bubble 10 px past each end.
Levels carry a ▽ tag with the name and the signed elevation ("+12.00").
With no view, the Building card's Show grid draws every grid line at the
base and a level rule on the model's right-hand vertical edge. A model
without a registration looks exactly as before.

- **Where.** A plan draws every line on the slab's top face. A story draws
  every line at its floor and tags its two level traces. An elevation draws
  the crossing lines of the other families as verticals on the slab's near
  face, with top bubbles, and tags every level at its right end.
- **Cuts.** Over the full model the section planes cut the lines like the
  model. A view's own datums (its grid lines and level lines, and a story's
  level traces) are cut by the section planes only, never by the view's own
  cut, so the drawing keeps them. A label whose point is cut away is not
  drawn.
- **Framing.** A plan fits the grid lines' runs as well as the slab, up to
  15 % of the slab's plan diagonal past it, and keeps 40 px of room around
  that for the bubbles. A line that runs further slides its bubbles in.
- **Placement.** Labels stay out of the cards. A bubble or a tag that would
  fall under one slides inward along its line by up to 120 px, and is
  dropped if it still does not fit; its line then ends at the label. Labels
  are placed by priority: selected, hovered, each family's first and last
  line (and the base and top level), then the rest. A bubble that collides
  steps out 26 px along its line with a dashed leader, or is hidden. A tag
  that collides is hidden, so the kept tags sit at least 20 px apart. While
  the camera tweens, the kept set holds. The same camera and state always
  give the same still.
- **Hover.** Hovering a grid line in the card's diagram or lists highlights
  it on the canvas too: the line 1.5 px, its bubble's stroke 2 px.
- The labels live in the viewport, so a `data-still-chrome="model"` render
  shows them.
