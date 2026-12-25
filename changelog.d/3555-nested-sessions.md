### FIXED — a `Part` made while a session is open no longer replaces the model of the session (#3555)

A `Part`, a section of `apeGmsh.sections` or a second session left Gmsh on its own model when it closed. The open session
then worked on that model, with no message: what was drawn before was missing from the mesh and the FEM data, and a part
added with `g.parts.add` was there twice.

- **Run a model again if it made a `Part`, or a section of `apeGmsh.sections`, inside an open `apeGmsh` session.** Parts
  made before the session was opened were right.
- When a session ends, the model that was current when it began is current again, also after an error, and the model of
  the ended session is removed. `SessionModelWarning` says when the earlier model no longer exists.
- With two sessions open, a call such as `g1.model.geometry.add_box(...)` works on the model of `g1`, and `g1.end()`
  writes the model of `g1`. If that is not possible (two open sessions with the same name, or a model removed with raw
  Gmsh), `SessionModelError` names both sessions.
- A model made with raw Gmsh before the first session is kept, and is current again after it. Gmsh is then not finalized
  by the session: options set in one session stay set for the next.
