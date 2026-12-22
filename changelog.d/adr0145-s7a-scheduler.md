### CHANGED — apeGmshViewer: a frame is drawn when the scene changed, and a scrub updates the layers in place (ADR 0145 S7a)

The viewport asks for a frame through one scheduler
(`src/renderer/sceneDigest.ts`): a store event, a source the effects set, a
released gizmo or a particle or AEM frame is one pass of writes, and a frame is
asked for iff the pass changed the scene's digest (every drawn object's
placement, layer mask, geometry, attribute and texture versions, draw range,
instance count, material version, look and uniform values, the theme and the
section planes). What a frame-driven writer owns is outside the digest
(`userData.frameDriven`: the gizmo handles, laid out each frame, and the ghost
composite's triangles, and the arrow patch's viewport height, written as it
draws). After a frame the scheduler asked for, the digest it
asked with is the scene drawn, so a pass walks the scene once; after any other
frame it walks the scene it starts from too. The guarded `requestRender` calls
of the state-driven writers are gone (28 call sites to 14); the frame-driven
ones stay (navigation, the gizmo hover and slide, the halo pulse, the building
marks, a resize).

The layer registry splits each layer's declared reads into structure and
cursor reads (`LayerSpec.cursor`): the step on screen and its data, the
deformed positions and the deform scale. The cursor is a closed domain: a
layer whose cursor names anything else (the mesh, a card's slice, the whole
deform slice) is refused, naming it. A layer builds when a structure read
was replaced and updates in place when only cursor reads were; `LayerSet.tally`
counts both. The layers read `phase.at` (the step a cursor sub-path of it), not
the whole `phase`, whose axis a step change replaces with an equal array. Rules
that changed:

- The arrow, comb and arc glyphs (loads, supports, reactions, vectors,
  principal stresses, springs) write their records into the instanced buffers
  they hold while they fit, and the line diagram, the crack discs and ribbons
  and the shell ticks write into theirs at the same vertex count
  (`writeVertices`). An unchanged buffer is not uploaded again.
- The deformed faces, lines and edges, and the hinge markers, upload only the
  floats that changed.
- A surface's material is marked for update only when its transparency flips,
  not on every visibility pass.

Oracle O7 (`test/contract/incremental.test.ts`) counts each layer's builds,
updates and buffer allocations, and the frames asked for, per gesture (a scrub,
a deform-scale drag, an orbit, a hidden group, each card off and on, a UI-only
event) on every contract fixture: a scrub and a scale drag build nothing and
allocate nothing (the caps' re-slice and the cracks' count change are
ledgered), and no gesture but the orbit asks for a frame with the scene
unchanged. Each rule has a planted mutation it must name. O2's idle-frame pins
fall to 0 on every fixture. `test/contract/missedFrame.test.ts` is O2
unmasked: one writer at a time changes the scene (the deformed lines of a
line-only model under a scale drag and a step, the hinge markers alone, the line
diagram alone, the cracks alone), and each change must draw its frame; a
section plane moved over standalone particles, where no gizmo asks for a frame,
must be drawn through the planes the digest holds. The digest's closed-form
cases (`test/contract/scheduler.test.ts`) change one field at a time: every
field a write can change alone has a case. The counts mixed beside a list (an
object's children, a geometry's attributes and groups, a uniform map's
entries) have none: a count cannot change while the members it counts stay.
`scripts/gestureCost.ts --base=<tree>` measures the
viewport's CPU per gesture (scrub, play, orbit, scale) as an interleaved A/B:
the base commit's tree and this one are loaded in one process, their gestures
alternate pair by pair, in two rounds that swap which viewport is opened
first, and a gesture fails when the median of the pairs' head / base ratios
exceeds the noise band. Its gated sets include `contour_dense` (5875 tets,
written by `make_viewer_results_fixtures.py --contour-dense`). It does not see
the GPU, allocation and collection cost, or a per-vertex cost under the band:
its header says what each blind spot is.
