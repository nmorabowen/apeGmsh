### ADDED — `.ladruno` layered-shell damage, cracks and IMK hinges: readers and `plot.layer_cracks`

A `recorder ladruno` run of layered ASDShellQ4 walls (ASDConcrete3D
`-implex` layers plus PlateRebar ASDSteel1D) and LadrunoIMKBeam hinges
recorded far more than `Results` would read. Four gaps are closed. The
apeGmshViewer side is its own entry (`app-ladruno-hinge-pair.md`).

- **Shell section resultants.** `section.force` and `section.deformation`
  on a shell (`Fxx..Vyz`, `epsXX..gammaYZ`) read as the Gauss-level
  `membrane_force_*` / `bending_moment_*` / `transverse_shear_*` and
  `membrane_strain_*` / `curvature_*` / `transverse_shear_strain_*`, the
  same canonicals as `-E stresses`. With no model sections bound,
  `von_mises_shell` now takes a layered shell's depth from the file's
  `MODEL/SECTION_ASSIGNMENTS` layer table.
- **Per-layer material responses.** Every `material.fiber.<response>` the
  layers' materials write is read on `results.elements.layers`, one row per
  (element, GP, layer that writes it):
  - `damage` as `damage_tension` / `damage_compression`;
  - `crackPattern` as `crack_c{1,2,3}_{x,y,z}`;
  - `crackWidth` as `crack_width`;
  - `implexError` as `implex_error` (labelled `Error` by the fork).

  The fork packs a GP's layers in runs of equal width (`MULTIPLICITY`
  layers of `NUM_COMP` columns, width 0 for a layer that does not write the
  response, such as rebar), and the runs are expanded to layer indices. A
  bucket that cannot be decoded warns `LayerBucketUnreadWarning`. A missing
  section table warns `LayerThicknessUnknownWarning` and reads the
  thickness as NaN.
- **IMK hinges per end.** `hingeRotation`, `hingeMoment` and
  `basicDeformation` (alias `plasticRotation` / `chordRotation`) read as
  line stations at `xi = -1` (end i) and `+1` (end j):
  `hinge_rotation_{z,y}`, `hinge_moment_{z,y}`, `chord_rotation_{z,y}`.
- **Layered crack map.** `apeGmsh.results._layer_cracks.layer_crack_map`
  turns the crack vectors into crack segments on the wall's faces. Each
  segment is one open crack at a GP, drawn across the crack's in-plane
  normal and lifted to the face of the outermost concrete layer (`+e3` /
  `-e3`, or chosen `layers=`). `results.plot.layer_cracks(plane="xz",
  face="both", deform=...)` draws it on matplotlib axes, coloured by face
  or by opening.

The fixture `tests/fixtures/ladruno/layered_shell_imk.ladruno` is a real
fork run, and the tests decode every expected value from its raw
`COLUMN_MAP`.
