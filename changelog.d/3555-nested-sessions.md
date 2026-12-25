### FIXED — a `Part` made while a session is open no longer replaces the model of the session (#3555)

A `Part`, a section of `apeGmsh.sections` or a second session left Gmsh on its own model when it closed. The open session
then worked on that model, with no message: what was drawn before was missing from the mesh and the FEM data, and a part
added with `g.parts.add` was there twice.

- **Run a model again if it made a `Part`, or a section of `apeGmsh.sections`, inside an open `apeGmsh` session.** Parts
  made before the session was opened were right.
- When a session ends, the model that was current when it began is current again, also after an error, and the model of
  the ended session is removed. If the earlier model was that of a session that has ended too, an open session is current.
  `SessionModelWarning` says when the earlier model cannot be made current. This holds in any order of ends.
- Sessions with the same name work side by side (sessions without a `model_name` in one script have the same name). In
  Gmsh the model of the second one is called `m (2)`, so `gmsh.model.setCurrent("m")` takes the first. `g.name`, the
  files and what is written in `model.h5` keep the name you gave. The same holds if you made a raw Gmsh model `m` before
  the session `m`.
- With two sessions open, a call such as `g1.model.geometry.add_box(...)` works on the model of `g1`, and `g1.end()`
  writes the model of `g1`. If that is not possible (a raw model that was added later has the name of its model, or raw
  Gmsh removed its model), there is a `SessionModelError`.
- A session that has ended no longer draws in the one that is open: after `with Part("p") as p: ...`, the call
  `p.model.geometry.add_box(...)` put the box into the open session. It now raises `SessionModelError`, as do `labels`,
  `physical` and the others that work on Gmsh. `file_path`, `g.parts.instances`, `edit.copy()` and the FEM data stay
  readable.
- A composite kept in a variable (`geo = g.model.geometry`) works again after an inner session has ended. While the inner
  one is current, most changes through it raise `SessionModelError`; reads through it, `g.mesh.field`, `g.parts.add` and
  `part.edit` do not, and work on the model of the inner session. Write the call from the session.
- `g.mesh.options` sets options of Gmsh itself: they hold for every open session, also when a session that has ended sets
  them.
- `FEMData.from_msh(path)` loaded the file into the model of the open session. It now reads it into a model of its own.
  **Did you call it inside an open session? Run that model again.** `g.loader.from_msh` loads into the session as before.
- `Results.demo()` closes its session. Gmsh stayed open, and the next session got its options (#3542).
- A model made with raw Gmsh before the first session is kept, and is current again after it. Gmsh is then not finalized
  by the session: options set in one session stay set for the next.
