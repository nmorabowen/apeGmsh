### CHANGED - apeGmshViewer: the lines, the extruded frames and the offsets are registry layers (ADR 0145 S8c, part 2)

The rest of the mesh's scene objects leave `renderer/viewport.ts` (1487 to 1142
lines). Each is a layer of `layers/registry.ts` that owns its root and is its only
state-driven writer:

- `lines` (`renderer/lines.ts`): the drawn segments as thick lines, but the extruded
  ones, at their clear ends while the offsets are shown.
- `offsets` (`renderer/lines.ts`): the rigid offsets of the drawn segments and their
  joints.
- `extrudedFrames` (`renderer/extrudedFrames.ts`): the frames drawn as solids and
  their outline edges.

The viewport no longer rebuilds, recolours, dims, moves or hides any of the mesh: the
picking reads the layers' objects, and the only object it still draws is the
`/geometry` sibling. The thick lines of the mesh, the selection highlight and the
hover mark are made and resized by one pair of functions (`thickLines`,
`setLineSize`), and the groups emptied by one (`clearGroup`).

Behaviour changes:

- Switching the offsets on or off while the frames are extruded no longer rebuilds the
  frames, so they keep drawing before the faces, as on a fresh open; the switch used to
  put them after the faces until the next rebuild. That holds at every opacity: the
  opaque frames against the faces, and the frames' edges, always blended, against the
  outline edges.
- The outline edges draw after the faces and the extruded frames they outline also when
  the colouring or the extrusion was switched since they were built. Since part 1 those
  switches left them under the faces while the surfaces are blended.
- No frame is asked for where nothing drawn changes: the offsets switch with every
  segment extruded and no offsets, and a colouring switch with the extruded frames at
  opacity 0.
- The lines, the frames and the offsets follow what they are drawn from in the same
  pass as the faces, where they waited for the next state change.
- The hover mark follows a resize also after the mesh was rebuilt (it kept the old
  canvas size, so its width was off until the next hover).

The tests: `test/contract/lineLayers.test.ts` checks A to B to A and B against a fresh
run on ladruno_hinges3d (plain and extruded, with its offsets), ladruno_frame3d and
deform_2d (extruded), asserting that each draws its objects; the widths, sizes,
materials, draw order, depth test and colours; the visibility, fade and dim rules;
where the lines and the offsets run; the canvas size after a resize; clicks picking an
element and its node through the lines and the frames; and that a rebuild, closing the
model and disposing the viewport dispose what was drawn. The scene snapshot of the
contract tests now records the order the objects are drawn in, so O1 compares it;
`test/contract/drawOrder.test.ts` holds that order after each switch, and lists the
pairs of layers whose order still goes by history, as before. missedFrame, the cost rules
(`incremental.test.ts`) and the geometry-phase test cover the three layers, and the
first two now cover the shell slab as well.
