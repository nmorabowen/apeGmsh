# Open a model or a run in apeGmshViewer

**Goal.** Look at what your script built and what the solve produced, in
apeGmshViewer, and know which declarations the script has to make for each
picture to be there.

apeGmshViewer is the one viewer apeGmsh has. It is a separate desktop app,
read-only, and it knows a model only through the files a run writes: it
never imports apeGmsh and never runs your Python. That has one consequence
you will meet on every model, so it is worth stating first. Nothing shows
until the script has written it, and most of what the app can draw depends
on a declaration you make **while building the model**. Adding it after the
run means running again.

apeGmsh is code first. There is no window to author a model in, no
notebook viewer and no Python-side 3-D window: you build in the script,
and you look in the app.

## Install the app once

The app is Windows-only for now. It is built from the
[`apeGmshViewer/`](https://github.com/nmorabowen/apeGmsh/tree/main/apeGmshViewer)
folder of the repository and installed per user, with no admin rights; its
README gives the three commands. The installer adds apeGmshViewer to the
"Open with" list of `.h5` files. If the executable lives somewhere else,
point `APEGMSH_VIEWER` at it. On Linux and macOS, every call on this page
refuses with an error that names the install.

## Open it from Python

Four doors open the app, and each one writes the model file first when it
is not on disk yet:

```python
g.mesh.viewer()            # inside a live session, after meshing
fem.viewer()               # a FEMData snapshot
results.viewer()           # a solved run (.ladruno results)
```

```bash
python -m apeGmsh.viewers run.ladruno      # or run.h5
```

The call hands the file to the app and returns: the window is its own
process, so a notebook kernel keeps running and nothing in Python blocks.
You can just as well double-click the `.h5`, choose apeGmshViewer in "Open
with", or drop a file on an open window.

## Which files it reads

The app opens a **set**: the files that share one stem in one folder.
Opening any of them opens the rest.

```text
run.h5             the model (what g.save, fem.to_h5 and ops.h5 write)
run.geometry.h5    the pre-mesh geometry, written at g.end()
run.ladruno        the results
run.user.h5        combinations, user results, modes, spectra, entities
run.workspace.h5   named sets the person saved in the window
```

Results reach the viewer as a `.ladruno` only, with its model beside it
under the same stem; `results.viewer()` refuses any other results file by
name. The Ladruno fork records one directly. A stock build with the MPCO
recorder converts its `.mpco` to one when the program declares its stages
with `ops.stage(...)`. Classic recorder files, which is what pip
openseespy records, do not reach the viewer: you still see the model, and
you read the numbers in Python (see [Choose a results
strategy](choose-results-strategy.md)). While the app is open it watches
the set, so the next run of your script reloads the window on its own.

## What a model must declare

This is the table to walk before you finish a model script. The first row
is the one that most often leaves the window empty, and the inspector row
is the one most often missed.

| To see | The script must |
|---|---|
| anything | reach `g.end()` (or leave the `with` block) with a `model_name` or `save_to=`, or call `g.save()` / `fem.to_h5()`. A session with no `model_name` and no script file (a notebook, `-c`) writes nothing and warns once |
| colour by physical group, the group legend, hide by group | declare physical groups **and** mesh |
| loads and supports | `g.loads`, and/or `apeSees` patterns and `fix` |
| the inspector chain, declaration names, patterns, stages, λ(t) | `apeSees(fem).h5(...)` on the **same** model file. `g.save()` alone does not write the solver zone |
| any result | `<stem>.ladruno` beside `<stem>.h5`, carrying the provenance stamp. The live route and the MPCO converter stamp it; a deck you run by hand must call `stamp_provenance` |
| nodal contours, the deformed shape, node history, vectors | a Ladruno recorder with `nodal_responses=("displacement",)` (or the field you want) |
| Gauss-point contours, principal directions, von Mises | `elem_responses=("stresses",)` or `("strains",)`, every tensor component |
| beam force diagrams | `section.force`, `section.deformation`, `localForce` or `basicForce`, plus the geomTransf in the solver zone |
| reactions | `nodal_responses=("reactionForce",)`, plus the supports in the solver zone |
| zero-length spring forces | the element response `force` |
| clip planes and caps | a mesh (caps need volume cells) |

The usual miss reads like this. A script saves the model, runs the
analysis, and the window shows a mesh with no inspector, no patterns and
no λ(t), because `apeSees(fem).h5(...)` was never called on that model
file. The bridge page explains the solver zone in
[The OpenSees bridge](../concepts/opensees-bridge.md); the complete,
maintained version of this table, with the app's own cards and panels, is
the skill's
[viewer reference](https://github.com/nmorabowen/apeGmsh/blob/main/skills/apegmsh/references/viewer.md).

---

*Next: [Render a deformed shape or contour](render-a-still.md), the same
app drawing stills from a script.*
