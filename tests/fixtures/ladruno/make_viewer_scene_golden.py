"""Write ``apeGmshViewer/fixtures/scene.golden.json``: apeGmsh's Python side computes what the viewer draws (ADR 0145 O6).

    $env:PYTHONPATH = "<worktree>\\src"
    python tests/fixtures/ladruno/make_viewer_scene_golden.py

run from the repository root with the opensees venv interpreter (check the
printed ``apeGmsh from`` path: the editable install points at the main
checkout, so a worktree needs ``PYTHONPATH``). Like its siblings
(``make_viewer_principal_oracle.py``) it lives outside ``apeGmshViewer/``
(ADR 0112 D4: the app imports no Python) and writes beside the fixtures it
reads.

For each fixture the script opens the model and its results through
``apeGmsh.results.Results`` (``from_native`` or ``from_ladruno``), never
through anything the viewer shares, and records at a few ``(stage, step,
scale)`` cases:

* the base node coordinates (``Results.fem.nodes.coords``) and the deformed
  ones, ``x + scale * u`` with ``u`` from ``stage.nodes.get(component=...)``;
* the nodal values a contour colours from: one component and the magnitude
  (``|u|``), per node;

and, once per fixture, the elements of every physical group
(``fem.elements.physical.element_ids``). The viewer's test
(``apeGmshViewer/test/contract/golden.test.ts``) compares what ``SceneInputs``
and the contour's vertex-value kernel give with these numbers.
``tests/results/test_viewer_scene_golden.py`` re-runs ``build()`` and checks the
committed file is what it gives, so the golden cannot drift from the Python
side it is the reference of.

Not recorded yet (ADR 0145 O6 also names them): hinge sites and local frames
(``MODEL/LOCAL_AXES``); the drawn element set per stage, which needs the stage
program's activation read from Python.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[3]
FIXTURES = REPO / "apeGmshViewer" / "fixtures"
OUT = FIXTURES / "scene.golden.json"

#: How many nodes a case records at most (every ``stride``-th node id, so the interior and the surface are both in it).
MAX_NODES = 40

#: (name, model, results, reader, cases); a case is (stage index, step index, scale, component).
FIXTURE_CASES: list[dict[str, Any]] = [
    {
        "name": "contour_staged",
        "model": "contour_staged.h5",
        "results": "contour_staged.results.h5",
        "reader": "native",
        "cases": [
            {"stage": 1, "step": 1, "scale": 25.0, "component": "displacement_x"},
            {"stage": 2, "step": 3, "scale": 100.0, "component": "displacement_z"},
        ],
    },
    {
        "name": "deform_2d",
        "model": "deform_2d.h5",
        "results": "deform_2d.ladruno",
        "reader": "ladruno",
        "cases": [
            {"stage": 0, "step": 2, "scale": 10.0, "component": "displacement_y"},
        ],
    },
]


def _open(spec: dict[str, Any]):
    from apeGmsh.opensees import OpenSeesModel
    from apeGmsh.results import Results

    model = FIXTURES / spec["model"]
    results = FIXTURES / spec["results"]
    if spec["reader"] == "native":
        return Results.from_native(results, model=OpenSeesModel.from_h5(model))
    return Results.from_ladruno(results, model_h5=model)


def _floats(a: np.ndarray) -> list[float]:
    return [float(x) for x in np.asarray(a, dtype=np.float64).reshape(-1)]


def _case(r, fem, case: dict[str, Any]) -> dict[str, Any]:
    ids = np.asarray(fem.nodes.ids, dtype=np.int64)
    coords = np.asarray(fem.nodes.coords, dtype=np.float64).reshape(-1, 3)
    stride = max(1, int(np.ceil(ids.size / MAX_NODES)))
    pick = np.arange(0, ids.size, stride)
    stage = r.stages[case["stage"]]
    nodes = r.stage(stage.id).nodes
    step = case["step"]

    def column(component: str) -> dict[int, float]:
        slab = nodes.get(component=component, time=[step])
        return {int(n): float(v) for n, v in zip(slab.node_ids, np.asarray(slab.values)[0])}

    # The components the file has: a 2-D model records no z (the reader answers NaN for it), which is 0 by definition.
    cols = {c: column(c) for c in ("displacement_x", "displacement_y", "displacement_z") if _has(nodes, c, step)}
    u = np.zeros((ids.size, 3))
    for k, c in enumerate(("displacement_x", "displacement_y", "displacement_z")):
        if c in cols:
            u[:, k] = [cols[c].get(int(n), np.nan) for n in ids]
    scale = float(case["scale"])
    magnitude = np.sqrt((u**2).sum(axis=1))
    component = case["component"]
    return {
        "stage": case["stage"],
        "stageName": stage.name,
        "step": step,
        "scale": scale,
        "component": component,
        "nodes": [int(n) for n in ids[pick]],
        "base": _floats(coords[pick]),
        "deformed": _floats((coords + scale * u)[pick]),
        "values": _floats(u[pick, ("displacement_x", "displacement_y", "displacement_z").index(component)]),
        "magnitude": _floats(magnitude[pick]),
    }


def _has(nodes, component: str, step: int) -> bool:
    """Whether the file records ``component`` at the nodes (a 2-D model records no z: the read is empty, with a warning)."""
    import warnings

    from apeGmsh.results._composites import ComponentNotRecordedWarning

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ComponentNotRecordedWarning)
        slab = nodes.get(component=component, time=[step])
    values = np.asarray(slab.values)
    return values.size > 0 and bool(np.isfinite(values).any())


def build() -> dict[str, Any]:
    fixtures = []
    for spec in FIXTURE_CASES:
        r = _open(spec)
        try:
            fem = r.fem
            phys = fem.elements.physical
            groups = {name: sorted(int(e) for e in phys.element_ids(name)) for name in phys.names()}
            fixtures.append(
                {
                    "name": spec["name"],
                    "model": spec["model"],
                    "results": spec["results"],
                    "reader": spec["reader"],
                    "elementGroups": groups,
                    "cases": [_case(r, fem, c) for c in spec["cases"]],
                }
            )
        finally:
            r.close()
    return {
        "comment": "ADR 0145 O6: apeGmsh's Python Results API computes these; regenerate with tests/fixtures/ladruno/make_viewer_scene_golden.py",
        "function": "apeGmsh.results.Results (stage.nodes.get, fem.nodes.coords, fem.elements.physical)",
        "fixtures": fixtures,
    }


def main() -> None:
    import apeGmsh

    print("apeGmsh from", apeGmsh.__file__)
    text = json.dumps(build(), indent=1, allow_nan=False) + "\n"
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print("wrote", OUT, f"({len(text)} bytes)")


if __name__ == "__main__":
    os.environ.setdefault("LADRUNO_OPENSEES_QUIET", "1")
    main()
