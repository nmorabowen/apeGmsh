### ADDED — an `app-capture` CI lane draws apeGmshViewer's stills on windows-latest and checks them against goldens (V5)

Qt and PyVista are leaving apeGmsh, so apeGmshViewer becomes the only still
renderer, and its stills now have a test lane before the VTK stills are
deleted. The app cannot draw WebGL2 on an ubuntu runner, but it can on
GitHub's windows-latest runner. A `probe-windows` job in
`viewer-capture-probe.yml` showed that, with no extra Chromium flags.

The new `app-capture` job in `tests.yml` builds the win-unpacked app from
source and runs `pytest -m app_capture` against it. That test set,
`tests/app_capture/`, draws the X2 plate in four views (mesh, contour,
deformed, reactions) through `agent_view.render_stills`, plus one mesh-only
still of a `model.h5` with no results through `fem.render`. Each still is
compared against a PNG golden taken from the job's own frames, with the
block-averaged tolerance of the X2 goldens. The manifest's contour range,
extrema and auto deform scale are checked against the fixture's arrays. A
second test proves the tolerance rejects one view drawn as another.
`APEGMSH_APP_CAPTURE_REQUIRED=1` turns any skip there into a failure.

The `app_capture` marker is left out of the default run. `land_pr.py` check 6
requires `app-capture` green when a PR changes a path in the lane's filter
(`CAPTURE_PATHS`), the same rule `app-tests` follows.
