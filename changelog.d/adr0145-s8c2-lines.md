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
  frames. With the surfaces blended (opacity below 1), the frames keep blending before
  the faces, as on a fresh open; the switch used to flip that order until the next
  rebuild.
- The offsets switch asks for no frame where it changes nothing drawn (every segment
  extruded and no offsets).
- The lines, the frames and the offsets follow what they are drawn from in the same
  pass as the faces, where they waited for the next state change.

The tests: `test/contract/lineLayers.test.ts` checks A to B to A and B against a fresh
run on ladruno_hinges3d (plain and extruded, with its offsets), ladruno_frame3d and
deform_2d (extruded), asserting that each draws its objects; the widths, sizes,
materials, draw order, depth test and colours; the visibility, fade and dim rules;
where the lines and the offsets run; the canvas size after a resize; and clicks picking
an element and its node through the lines and the frames. missedFrame, the cost rules
(`incremental.test.ts`) and the geometry-phase test cover the three layers, and the
first two now cover the shell slab as well.
