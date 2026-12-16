"""The app-capture lane (V5 PR1): stills drawn by the built apeGmshViewer.

These tests run the real app (``agent_view.render_stills``), so they need
``$APEGMSH_VIEWER`` set to a build of this checkout's ``apeGmshViewer/``
(``npm ci``, ``node scripts/build.mjs``, ``npx electron-builder --win --dir``:
``out/installer/win-unpacked/apeGmshViewer.exe``) and a GPU path that can draw
WebGL2: a Windows machine. GitHub's ubuntu runners cannot (WebGL2 is
blocklisted under xvfb, #2649/#2656); its windows-latest runners can
(``viewer-capture-probe.yml`` ``probe-windows``).

Without the app every test here skips, except where
``APEGMSH_APP_CAPTURE_REQUIRED=1`` (the ``app-capture`` job in tests.yml):
there a skip is a failure, so the lane cannot pass on one.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

#: Set only by tests.yml's ``app-capture`` job.
REQUIRED = os.environ.get("APEGMSH_APP_CAPTURE_REQUIRED") == "1"

#: The plate: 4 x 1 at z = 0, a transfinite 9 x 3 node grid (8 x 2 quads),
#: one static stage of 5 steps. The same plate as the X2 VTK goldens
#: (tests/viewers/golden_stills/manifest.json "fixture"), so the two can be
#: read side by side until the VTK path is deleted.
PLATE = {"lx": 4.0, "ly": 1.0, "n": (9, 3), "n_steps": 5}


@pytest.fixture(scope="session")
def app_viewer() -> Path:
    """The apeGmshViewer executable ``$APEGMSH_VIEWER`` names; a skip without one
    (a failure where required). The per-user install is never used: it is
    whatever build was installed last, not this checkout's app."""
    from apeGmsh.agent_view import VIEWER_ENV, find_viewer

    if not os.environ.get(VIEWER_ENV):
        why = f"${VIEWER_ENV} is unset; app-capture runs only against a named build of this checkout's app"
    else:
        try:
            return find_viewer()
        except FileNotFoundError as exc:
            why = str(exc)
    if REQUIRED:
        pytest.fail(f"APEGMSH_APP_CAPTURE_REQUIRED=1 and the app cannot run: {why}")
    pytest.skip(f"app-capture needs the built apeGmshViewer: {why}")


def plate_fem_and_data():
    """The plate's FEMData, node ids, step times and nodal components.

    ``displacement_y`` is a sine whose wave number grows with the step, so a
    wrong step is a different picture, not a rescaled one; reactions sit on
    the x = 0 edge and change with the step.
    """
    from apeGmsh import apeGmsh

    g = apeGmsh(model_name="app_plate", verbose=False, _artifacts=False)
    g.begin()
    try:
        g.model.geometry.add_rectangle(0.0, 0.0, 0.0, PLATE["lx"], PLATE["ly"], label="plate")
        g.physical.add_surface("plate", name="Plate")
        g.mesh.structured.set_transfinite("plate", n=PLATE["n"])
        g.mesh.generation.generate(dim=2)
        fem = g.mesh.queries.get_fem_data(dim=2)
    finally:
        g.end()

    ids = np.asarray(fem.nodes.ids, dtype=np.int64)
    xyz = np.asarray(fem.nodes.coords, dtype=np.float64)
    x, y = xyz[:, 0], xyz[:, 1]
    lx = PLATE["lx"]
    n_steps = PLATE["n_steps"]
    k = np.arange(n_steps, dtype=np.float64).reshape(-1, 1)
    amp = k / (n_steps - 1)
    uy = 0.5 * amp * (x / lx) ** 2 + 0.1 * np.sin(np.pi * x * (k + 1) / lx)
    ux = 0.1 * amp * (0.5 - y) * (x / lx)
    edge = np.where(np.isclose(x, 0.0), 1.0, 0.0)
    rx = (amp + 0.1) * edge * (y - 0.5) * (k + 1)
    ry = -(amp + 0.1) * edge * (1.0 + y)
    return fem, ids, np.linspace(0.0, 1.0, n_steps), {
        "displacement_x": ux,
        "displacement_y": uy,
        "reaction_force_x": rx,
        "reaction_force_y": ry,
    }


@pytest.fixture(scope="module")
def plate(app_viewer: Path, tmp_path_factory: pytest.TempPathFactory):
    """``(plate.h5, plate.ladruno, mesh_only.h5, data)``: the pair the app opens
    (R22b, declared 2-D as the bridge stamps a 2-D model), and the same mesh as
    a model file with no results beside it."""
    import h5py

    from apeGmsh.results.readers._ladruno_writer import NodalStage, write_nodal_stages

    dest = tmp_path_factory.mktemp("app_plate")
    fem, ids, time, comps = plate_fem_and_data()
    model = dest / "plate.h5"
    fem.to_h5(str(model))
    with h5py.File(model, "r+") as f:
        f["meta"].attrs["ndm"] = 2
    results = write_nodal_stages(
        dest / "plate.ladruno", model_h5=model, node_ids=ids,
        coords=np.asarray(fem.nodes.coords, dtype=np.float64), ndm=2,
        stages=[NodalStage("static", time, ids, comps)],
        source="the app-capture plate fixture", recorded_stages=[None],
    )
    return {"model": model, "results": results, "fem": fem, "ids": ids, "comps": comps}
