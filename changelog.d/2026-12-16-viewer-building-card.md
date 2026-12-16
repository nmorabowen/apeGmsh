### ADDED — the Building card and building cuts in apeGmshViewer (ADR 0143 S3)

A model with a `/building` registration now shows a Building card above
Section planes. From it you can cut the model to a story, a plan, an
elevation on a grid line, or a story on a grid line (a box). A model
without a registration looks exactly as before.

- **The card.** The header says where you are ("Story 3 · L2 → L3",
  "Plan L2", "Grid C, elevation") and carries ✕ to return to the full
  model. With no view it shows Show grid instead; that toggle's state
  ships now, and S4's overlay will draw it. Below the header sit:
  - the nudge row (Depth, Offset, Other side) for a slab;
  - a 208 px plan diagram of the grid lines beside the level ladder;
  - the grid lines by family.

  Clicks compose per the design brief's §3.5.4 table: clicking the
  selected part again removes it, and a plan never combines. The keyboard
  uses a roving tabindex: ↑ and ↓, Enter, and P for a plan.
- **The cut.** The view's cut uses the same plane kernel as the section
  planes (`halfSpacesOf`), so it counts against the same six-plane
  budget, and Section planes' header counts the cut's planes. Building
  cuts are not listed as section planes and have no gizmo or cap; they
  trim the caps of the section planes. The reducer refuses a bad choice
  with a notice and keeps the view: an unknown part, a view past the
  budget, or a kernel with an unknown or duplicated plane. The render
  path never sees one.
- **Its look.** A story draws its two level traces. A plan or an
  elevation draws nothing on its own camera, and a section mark (line,
  ticks, bubbles, slab bounds) once orbited more than 2° away.
- **Its camera.**
  - A story keeps the heading and the projection.
  - A plan looks down in orthographic with e1 to the right.
  - An elevation looks along its line's normal, with p0 on the left.
  - A plan or an elevation is fitted to the canvas the cards and the
    ViewCube leave free, as the section-plane handles are.
  - ✕ restores the pose and projection the view was entered from, even
    after Back or a quick re-choice. Opening another model from a plan or
    an elevation restores the projection too.

  The move is a 220 ms ease-out, instant in the capture harness, in agent
  renders and under reduced motion.
- **Back and the harness.** A view memo now carries the building view
  and the Show grid toggle, so Back restores the cut. The capture
  harness's reset clears both.
- **Fixtures.** `make_viewer_results_fixtures.py --building` writes
  `building_grid.h5`, `building_levels_only.h5`, `building_grids_only.h5`
  and `building_stress.h5`.
