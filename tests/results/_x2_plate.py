"""The X2 plate: one small model and run, shared by the app-still tests.

Moved from ``tests/viewers/test_x2_golden_stills.py`` when V5 deleted the
Qt/PyVista viewers (2026-12-16): the VTK goldens went, the plate stays. It is
the same plate as the app-capture lane's (``tests/app_capture/conftest.py``
``PLATE``): 4 x 1 at z = 0, a transfinite 9 x 3 node grid (8 x 2 quads), one
static stage of 5 steps.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

#: The plate and its stage.
FIXTURE = {"lx": 4.0, "ly": 1.0, "n": (9, 3), "n_steps": 5}
#: The shots the X2 oracle pinned: window, camera, and per view the component and step.
WINDOW = (640, 360)
CAMERA = "xy"
RENDER = {
    "mesh": {"component": None, "step": -1},
    "contour": {"component": "displacement_y", "step": -1},
    "deformed": {"component": "displacement_y", "step": -1},
}
#: v1's pack (and assess figures) file set; the app path drops reactions.png (G1, R26).
PACK_FILES = ["mesh.png", "contour.png", "deformed.png", "reactions.png", "history.png"]


class FakeApp:
    """``agent_view.render_stills`` without the app: records each spec and
    writes a stand-in PNG per shot and an all-ok manifest, as the app does on
    exit 0 (``apeGmshViewer/src/spec/manifest.ts``)."""

    def __init__(self) -> None:
        self.specs: list[dict] = []

    def __call__(self, spec: Any, out: Any, **kwargs: Any) -> dict:
        self.specs.append(json.loads(json.dumps(spec)))
        out = Path(out)
        out.mkdir(parents=True)
        shots = []
        for shot in spec["shots"]:
            (out / f"{shot['name']}.png").write_bytes(b"\x89PNG stand-in")
            shots.append({"name": shot["name"], "status": "ok", "png": f"{shot['name']}.png"})
        manifest = {"spec": spec["spec"], "shots": shots}
        (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return manifest


def plate_fem_and_data() -> tuple[Any, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """8x2 quad plate (4 x 1, z=0) + a 5-step static stage.

    ``displacement_y`` carries a sine whose wave number grows with the
    step, so each step paints a different pattern even after the contour
    rescales to its own range. Reactions sit on the x=0 edge and rotate
    with the step. No ``displacement_z`` is recorded, so the pack's
    default component resolves to ``displacement_x``.
    """
    from apeGmsh import apeGmsh

    g = apeGmsh(model_name="x2_golden", verbose=False, _artifacts=False)
    g.begin()
    try:
        g.model.geometry.add_rectangle(
            0.0, 0.0, 0.0, FIXTURE["lx"], FIXTURE["ly"], label="plate",
        )
        g.physical.add_surface("plate", name="Plate")
        g.mesh.structured.set_transfinite("plate", n=tuple(FIXTURE["n"]))
        g.mesh.generation.generate(dim=2)
        fem = g.mesh.queries.get_fem_data(dim=2)
    finally:
        g.end()

    ids = np.asarray(fem.nodes.ids, dtype=np.int64)
    xyz = np.asarray(fem.nodes.coords, dtype=np.float64)
    x, y = xyz[:, 0], xyz[:, 1]
    lx = float(FIXTURE["lx"])
    n_steps = int(FIXTURE["n_steps"])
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


def write_plate_results(dest: Path) -> Path:
    """The plate (:func:`plate_fem_and_data`) as a native results file."""
    from apeGmsh.results.writers import NativeWriter

    fem, ids, time, components = plate_fem_and_data()
    path = dest / "x2_plate.h5"
    with NativeWriter(path) as w:
        w.open(fem=fem)
        sid = w.begin_stage(name="push", kind="static", time=time)
        w.write_nodes(sid, "partition_0", node_ids=ids, components=components)
        w.end_stage()
    return path


def write_plate_ladruno(dest: Path) -> Path:
    """The same plate as the pair apeGmshViewer opens (R22b): ``plate.h5``, the
    mesh, beside ``plate.ladruno``, the stage as the fork's recorder lays it out
    (``ndm`` 2: the native file's x and y components). A broker-only
    ``to_h5`` declares no ``/meta/ndm``, and the app then refuses to guess a
    zero z for a deformed shape, so the mesh is declared 2-D, as the bridge
    stamps a 2-D model."""
    import h5py

    from apeGmsh.results.readers._ladruno_writer import NodalStage, write_nodal_stages

    fem, ids, time, components = plate_fem_and_data()
    model = dest / "plate.h5"
    fem.to_h5(str(model))
    with h5py.File(model, "r+") as f:
        f["meta"].attrs["ndm"] = 2
    return write_nodal_stages(
        dest / "plate.ladruno", model_h5=model, node_ids=ids,
        coords=np.asarray(fem.nodes.coords, dtype=np.float64), ndm=2,
        stages=[NodalStage("static", time, ids, components)],
        source="the X2 plate fixture", recorded_stages=[None],
    )


def plate_auto_scale() -> float:
    """G3 in closed form from the fixture's own arrays: 0.12 of the bounding
    diagonal over the largest |u| component at the last step."""
    fem, _, _, comps = plate_fem_and_data()
    xyz = np.asarray(fem.nodes.coords, dtype=float)
    peak = max(float(np.abs(comps[c][-1]).max()) for c in ("displacement_x", "displacement_y"))
    return 0.12 * float(np.linalg.norm(xyz.max(axis=0) - xyz.min(axis=0))) / peak


@pytest.fixture
def app_backend(monkeypatch: pytest.MonkeyPatch) -> FakeApp:
    """The ``apegmsh-view/1`` path, on any platform, with a fake app."""
    import apeGmsh.agent_view as agent_view

    fake = FakeApp()
    monkeypatch.setattr(agent_view, "render_stills", fake)
    monkeypatch.delenv("APEGMSH_SKIP_VIEWER", raising=False)
    return fake
