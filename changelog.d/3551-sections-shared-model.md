### FIXED — `g.sections` draws the right section in a model that already has shapes (#3551)

Only the first section in an empty model was right. The builders extruded the first surface of the whole model, cut the
whole model at the planes of the section, and labelled by a search over the whole model. After one `W_solid`, or after a
box or a plate, the next `W_solid` was a wrong solid, with no message: 3 pieces with a negative volume, or the plate
extruded.

- **Run a model again if it has more than one section from `g.sections`, or a section and other shapes made before it.**
  Sections made in their own `Part` (`apeGmsh.sections.W_solid`) and added with `g.parts.add` were right only if they were
  made before the session was opened. Made inside an open session, they took the place of the model of the session: what
  was drawn before was missing, and the section was there twice. Since #3555 both ways give the same model.
- A section now has the same shape and labels as in an empty model, and the other shapes keep theirs. This holds for all
  solids, `W_shell` and the `*_face` sections, also where the section is drawn on top of another shape. The cuts of a
  section no longer go through the other solids, and moving a section no longer moves pieces of another one.
- `start_face`, `end_face` and the other face labels of a section no longer include faces of other shapes.
- A section with `translate`, `rotate`, `anchor` or `align` can be meshed directly. `generate()` stopped with "stale
  entries". `g.parts.get(label).entities` now names shapes that are in the model, so `edit.copy()` and
  `g.parts.fragment_pair()` work on it.
