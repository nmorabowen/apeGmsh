"""fem_scene — Phase 0 smoke tests.

Verifies the construction-time path without spinning up a Qt event
loop: the scene builder produces a valid grid. ``Results.viewer()`` opens
apeGmshViewer since V5 (``tests/results/test_app_stills.py``).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pyvista as pv
import pytest

from apeGmsh.results import Results
from apeGmsh.results.writers import NativeWriter
from apeGmsh.viewers.scene.fem_scene import build_fem_scene

from tests.conftest import _open_model_from_h5


# =====================================================================
# Fixtures
# =====================================================================

@pytest.fixture
def small_results(g, tmp_path: Path):
    """Tiny native Results with one stage + 3 steps, single-volume mesh."""
    g.model.geometry.add_box(0, 0, 0, 1, 1, 1, label="cube")
    g.physical.add_volume("cube", name="Body")
    g.mesh.sizing.set_global_size(2.0)
    g.mesh.generation.generate(dim=3)
    fem = g.mesh.queries.get_fem_data(dim=3)
    n_nodes = len(fem.nodes.ids)
    node_ids = np.asarray(fem.nodes.ids, dtype=np.int64)

    path = tmp_path / "small.h5"
    with NativeWriter(path) as w:
        w.open(fem=fem)
        sid = w.begin_stage(
            name="grav", kind="static",
            time=np.array([0.0, 0.5, 1.0]),
        )
        w.write_nodes(
            sid, "partition_0",
            node_ids=node_ids,
            components={
                "displacement_x": np.zeros((3, n_nodes)),
            },
        )
        w.end_stage()
    return Results.from_native(path, model=_open_model_from_h5(path))


# =====================================================================
# fem_scene
# =====================================================================

def test_build_fem_scene_returns_pyvista_grid(small_results):
    scene = build_fem_scene(small_results.fem)
    assert isinstance(scene.grid, pv.UnstructuredGrid)
    assert scene.grid.n_points == small_results.fem.nodes.ids.size
    assert scene.grid.n_cells > 0
    assert scene.model_diagonal > 0.0


def test_fem_scene_has_element_id_cell_data(small_results):
    scene = build_fem_scene(small_results.fem)
    assert "element_id" in scene.grid.cell_data
    assert scene.grid.cell_data["element_id"].size == scene.grid.n_cells


def test_fem_scene_has_node_id_point_data(small_results):
    scene = build_fem_scene(small_results.fem)
    assert "node_id" in scene.grid.point_data
    np.testing.assert_array_equal(
        scene.grid.point_data["node_id"],
        np.asarray(list(small_results.fem.nodes.ids), dtype=np.int64),
    )


def test_fem_scene_id_lookups_are_consistent(small_results):
    scene = build_fem_scene(small_results.fem)
    # Every entry in cell_to_element_id should round-trip
    for cell_idx, eid in enumerate(scene.cell_to_element_id):
        assert scene.element_id_to_cell[int(eid)] == cell_idx
    # Same for nodes
    for nid, idx in scene.node_id_to_idx.items():
        assert scene.node_ids[idx] == nid


def test_fem_scene_node_tree_built_lazily(small_results):
    scene = build_fem_scene(small_results.fem)
    assert scene.node_tree is None
    tree = scene.ensure_node_tree()
    if tree is not None:    # scipy installed (it is, per project deps)
        assert scene.node_tree is tree
