### CHANGED — every still and every viewer launcher goes through apeGmshViewer; the VTK stills are gone (V5)

apeGmshViewer is now apeGmsh's only viewer and still renderer (maintainer
ruling, 2026-12-16). `results.render`, `results.render_pack`,
`results.assess(figures=True)`, `fem.render`, `g.mesh.render` and
`python -m apeGmsh.viewers render …` each draw one `apegmsh-view/1` spec
through the app, as they already did on Windows. The Linux VTK path is
deleted with `viewers/render.py`, `viewers/_stills.py` and
`viewers/session/_results_stills.py`; the app half lives in
`apeGmsh.results._app_stills`.

The launchers start the app and return at once. `results.viewer()` opens
the `.ladruno` the results were read from, beside its `<stem>.h5`; any other
source raises `ValueError` ("our viewer is ladruno only"). `fem.viewer()`
(which raised `NotImplementedError`) and `g.mesh.viewer()` write the
snapshot to a temporary `model.h5` and open it. `python -m apeGmsh.viewers
<file>` opens a `model.h5` or a `.ladruno`. `results.viewer()` takes no
arguments now: `blocking=`, `title=`, `restore_session=` and
`save_session=` went with the Qt window, and so did the CLI's `--defs`,
`--title` and session flags.

`apeGmsh.agent_view.open_in_app(path)` is new. The app is Windows-only
today, so on Linux and macOS every still and launcher raises
`FileNotFoundError` saying how to install it. `g.model.render` is removed;
for one release it raises an `AttributeError` naming `g.mesh.render` /
`fem.render`. `view="reactions"` stills, refused on Windows since VA6b, are
now refused everywhere.
