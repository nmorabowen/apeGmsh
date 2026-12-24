# Render a deformed shape or contour

**Goal.** Turn a model or a solved run into a PNG from a script, for a
report, a check in a pipeline, or an agent that needs to see what it built.

A still is drawn by the same app you look in. apeGmsh writes a short view
spec, starts [apeGmshViewer](view-in-apegmshviewer.md) in a hidden window,
lets it take the shot, and moves the PNG to the path you asked for. So
everything on the previous page holds here too: the app is Windows-only
for now, results must be a `.ladruno` beside its `<stem>.h5`, and a
picture needs the declarations that table lists.

## A mesh, a contour, a deformed shape

```python
fem.render("mesh.png")                                  # the undeformed mesh

results.render("ux.png", view="contour", component="displacement_x")
results.render("uy.png", view="deformed", component="displacement_y")
results.render("rxn.png", view="reactions")
```

`view=` is one of `mesh`, `contour`, `deformed` and `reactions`, and
`component=` names the field the colour shows. `camera=` is `iso`, `xy`,
`xz` or `yz`; left out, it is `xy` for a planar model and `iso` otherwise.
`window_size=` sets the pixel size. Each call returns the `Path` it wrote.

The stage drawn is the one you scoped the `Results` to, with
`results.stage(...)` or `results.modes[i]`; a run with one stage draws
that stage, and an unscoped run with several draws the last. `step=`
indexes inside it, and defaults to the last recorded step.

## The report pack

When you want the usual set of pictures without choosing them,
`render_pack` writes them into one folder and returns their paths:

```python
paths = results.render_pack("figures/")
```

`results.assess(figures=True)` draws the same pack beside its numeric
checks, so a report of a solve carries its pictures.

## When the app refuses

The app checks every shot before it draws, and its refusals come back as
an `AgentViewError` that names the shot and the reason: a field the run did
not record, a stage that is not there. The error also carries the manifest
of what was drawn, so a partly refused call still tells you which PNGs
exist. Without the app (on Linux or macOS, or before the install) the call
raises with the install named. Neither case leaves a stale or blank image
behind.

For control past these four views, `apeGmsh.agent_view.render_stills`
takes a full view spec (several shots, fixed colour ranges, variants of a
study) and is what the calls above are built on. A picture of a moment–
curvature curve or a load–displacement history is a plot, not a still:
draw it with `results.plot` and matplotlib, as the examples do.

---

*Next: [Get results via MPCO](results-mpco.md), the stock-build route to a
`.ladruno` the app can open.*
