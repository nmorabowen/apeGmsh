### CHANGED - apeGmshViewer: the faces, their edges and the selection highlight are registry layers (ADR 0145 S8c, part 1)

The faces (with the shell slab and its rims), their outline edges and the selection
highlight that `viewport.ts` built, moved, recoloured, dimmed and showed inline are
three layers of the registry (`src/renderer/surfaces.ts`, `src/renderer/highlight.ts`,
`layers/registry.ts` `surfaces`, `edges`, `highlight`), each the one writer of what it
draws:

- `surfaces` reads the mesh, the phase kind, what colours the mesh, the extrusion
  switch, the opacity, the edges switch (the slab's rims) and the selection (its dim),
  and uses the drawn set, the positions, the contour shades and the theme. A step, a
  scale or the deformed shape moves the faces and the slab in place; a contour step
  writes their ramp coordinates in place. The contour colours are a scene input
  (`SceneInputs.shades`), computed once per contour step and read by every layer that
  colours by them.
- `edges` reads the mesh, the phase kind, what colours the mesh (the role edge
  colour), the edges switch, the opacity and the selection; it moves in place with
  the faces.
- `highlight` reads the selection (elements, nodes, the active kind), the
  declarations, the offsets switch, the node markers' size and the phase kind. It
  draws from its own buffers, no longer an index over the faces' buffer, and moves
  them in place; the node markers' size (a cursor read, `nodes.size`) resizes the
  selected nodes in place. The selected node and the hover mark share one size
  (`viewportPick.ts` `markedNodePx`), so a hover ring keeps its size on the click.
- Each drawing dims itself under a selection by one rule (`meshColours.ts`
  `selectionDims`); the viewport no longer writes the caps' colour.
- Issue #3406 is resolved: `Viewport.applyVisibility` and `Viewport.redeform` no
  longer both write the edges' visibility. The O3 ledger of known double writers is
  empty (`known` 1 to 0 in `scripts/adr0145-baseline.json`).

Behaviour changes: the highlight follows the drawn set when it is rebuilt under an
unchanged selection (a group hidden or isolated while an element is selected left it
on the old faces); switching select-through no longer pulses the halo; a node
selection dims the mesh also after a rebuild; with an element selected, switching
the offsets on or off moves its highlighted segments to the positions the lines are
drawn at (they stayed where they were). While a contour's data loads, the previous
colours stay, as before (the viewport kept its last contour key the same way).

Not moved (S8c part 2): the lines, the extruded frames and their edges, and the
offset lines and joints.

The tests: `test/contract/surfaceLayers.test.ts` checks A to B to A and B against a
fresh run for each gesture of the three layers (step, scale, stage, isolate, hidden
group, opacity, edges, theme, extruded frames, offsets, element and node selection,
colour by role and by the contour, the contour's step and colormap, a section plane)
on three fixtures and on ladruno_shells3d given a shell thickness as it loads
(`test/contract/shellThickness.ts`: no committed fixture carries one), so the slab
and its rims are walked too; the visibility rules (opacity, edges, hidden, isolate,
stage, the selection's dim of the faces, edges, caps, slab and rims); the
highlight's draw order, depth test and faint element kind; the selected nodes'
size; a click picking an element and its node through the faces before and after
they move; and the slab's in-place write. The O1 replay now carries the
selection, the colouring, the stage and the planes; missedFrame has the faces, their
contour and the highlight alone as the only writer of a frame; the geometry-phase
test covers the three layers; the move table selects nodes.
