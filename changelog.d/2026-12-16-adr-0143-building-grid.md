### ADDED — ADR 0143 (Proposed): an opt-in building grid for apeGmshViewer. No code changes.

- Design only: a model may register levels and grid lines (straight segments at any angle, in families) in an optional
  `/building` zone of `model.h5`, authored in Python with `building.py`'s `levels` and `names` contract.
- Story bands, plan slabs and elevations are cuts. User section planes and building cuts come from one plane kernel and
  share one renderer path, and building cuts never take the user's plane slots.
- Raises the proposed active-plane cap from 6 to 32: the 6 was the OpenGL clip-distance minimum of the Qt viewer, and
  three.js clips in the shader (measured: up to 32 planes within noise; the ledger-machine run is still owed).
- Sets how cuts look (screen-sized handles, no fill at rest, drawing-like section marks) and where levels and grids
  appear (one Building card in the right rail).
- `internal_docs/plan_apegmshviewer_building_grid.md` holds the working plan.
