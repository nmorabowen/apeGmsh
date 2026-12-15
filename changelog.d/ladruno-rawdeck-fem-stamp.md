### CHANGED — a deck built with plain `ops` on an apeGmsh mesh shows its element results and hinges

A run whose deck is built with plain `ops` calls on an apeGmsh mesh, and
whose model archive is a bare FEMData file (`save_to=` or `fem.to_h5`),
showed nothing in apeGmshViewer beyond nodal results. The OZIEL pushover is
such a run. `stamp_provenance` could pair the file by `fem_hash`, but it
never wrote `element_index_space = "fem"`, because a bare archive has no
`/opensees` record of which OpenSees tag is which mesh element. Every
element read was refused: shell resultants, per-layer damage and cracks,
and the hinges.

- **`stamp_provenance` proves element ids by their nodes** against a bare
  FEMData archive (ADR 0133 Amendment 1). The file is `"fem"` when at
  least one element it lists has the nodes of the mesh element with its
  id, and every element or result row whose id a mesh element carries
  does. An element whose id no mesh element carries is allowed, such as
  a deck's own coupling beam or rigid arm; its rows join nothing. The
  rule for a bridge archive (`ops.h5`) is unchanged.
- **The Hinges card takes the hinges from the results file** when the
  model declares none. There is one hinge for each element end whose
  hinge rotation the file records as other than zero; an end without a
  hinge material rotates by exactly zero, though its moment does not. The
  hinge is placed at the end node that the file's own connectivity names,
  which also places elements the mesh does not have. The file does not
  record where along the element the hinge is (an IMK end zone puts it
  at the column face), so the marker is drawn 0.05 of the element length
  in from the end node, where a beam-end marker is not hidden inside the
  column it frames into. The card says so,
  and it cannot colour by capacity, because the model names no hinge
  material.

New fixture: `apeGmshViewer/fixtures/rawdeck.{h5,ladruno}`, written by
`tests/fixtures/ladruno/make_viewer_rawdeck_fixture.py` from a fork run.
It has a layered wall, an IMK column hinged at its base, and an IMK
coupling beam the mesh does not have.
