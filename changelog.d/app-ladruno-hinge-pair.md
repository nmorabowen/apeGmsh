### ADDED — apeGmshViewer reads IMK hinges recorded as `hingeRotation` + `hingeMoment`

The Hinges card read only `hingeSummary`. A run that records the
LadrunoIMKBeam hinges as `hingeRotation` and `hingeMoment` (the OZIEL
pushover does) showed no hinges, and listed both tokens as unread. The
reader now pairs a `hingeRotation` bucket with the `hingeMoment` bucket of
the same name and places each label in its `hingeSummary` column
(`thetaZP_1` → `thetaZ_i`, `Mz_1` → `Mz_i`, ... in 3-D; `theta1P`, `M_1`,
... in 2-D). The fork's own `eleResponse` gives the same values for both
spellings. A `hingeSummary` bucket wins over a pair of the same name. A
half pair (a beam that answers `hingeRotation` but not `hingeMoment`, as
the force and displacement beams do) is left out with a warning that names
it, never read as hinges without moments.

The layered-shell results of the same run already read in the app: shell
`section.force` and `section.deformation` as Gauss contours, per-layer
`material.fiber.*` damage, crack width, stress and strain with their
`+face`, `-face` and `max` variants, and `crackPattern` on the Cracks card.

New fixtures: `fixtures/ladruno_hinges{2d,3d}.pair.ladruno`, a second
recorder of the existing hinge runs, checked against the same oracle. The
existing hinge fixtures were regenerated with them and differ only by
round-off (at most 1.5e-10).
