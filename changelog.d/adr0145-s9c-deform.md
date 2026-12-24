### CHANGED — apeGmshViewer: the deformed shape's displacement is a `Job` (ADR 0145 S9c)

The displacement of the step shown and the count of drawn nodes without one
moved onto the `Job` primitive (`effects/deform.ts`), replacing the `disp`
field, `countedFor` and the `queueMicrotask` that dispatched the count in
`effects.ts`. `deform.measured` is the job's status; `currentDisplacement()`
serves its value for the store's current key only. Rules that changed:

- A displacement that cannot be made (a step read without an axis, a node-id
  blob that throws twice) settles the deformed shape as `refused` with its
  reason, and the banner says why; before, the throw left it on "loading". The
  state's `deform.measured` and the `deformMeasured` event carry an optional
  `error`.
- The count of drawn nodes follows the step's element activity, as the scene's
  drawn set does: a step that deactivates elements no longer counts their nodes
  (#3408, the `effects.ts` site).
- A `Job` forgets a failure once no key is wanted, so a failed key asked again
  after another step is tried again, as a fresh run would be; and the value of a
  synchronous run is served from the moment it is made, so the displacement is
  there in the pass the step lands, as before.
