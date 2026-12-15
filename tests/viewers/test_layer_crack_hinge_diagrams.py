"""Layered-shell damage / crack layers and frame-end hinge markers in the web viewer.

Drives a headless :class:`WebViewer` (off-screen plotter) over the
committed ``layered_shell_imk.ladruno`` fixture: a 2x2 layered
ASDShellQ4 wall (concrete layers 0, 2, 4, rebar 1, 3) and one
LadrunoIMKBeam column (element 100) whose base hinge yields. The
expected values are read back through ``Results``, whose own decoding
``tests/results/test_ladruno_layered_shell.py`` pins to the raw file.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pv = pytest.importorskip("pyvista")

from apeGmsh.results import Results
from apeGmsh.viewers.scene_ir import GlyphLayer, MeshLayer

FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "fixtures" / "ladruno" / "layered_shell_imk.ladruno"
)


@pytest.fixture
def viewer():
    from apeGmsh.viewers.web_viewer import WebViewer

    r = Results.from_ladruno(str(FIXTURE))
    wv = WebViewer(r, plotter=pv.Plotter(off_screen=True))
    yield wv
    wv.plotter.close()


def _cell_eids(diagram) -> dict[int, int]:
    """FEM element id of each cell of a layer-stack submesh."""
    return {
        cell: int(diagram._slab_eid[rows[0]])
        for cell, rows in diagram._cell_to_slab_rows.items()
    }


@pytest.mark.parametrize("aggregation, layer", [
    ("face_plus", 4), ("face_minus", 0), ("layer", 2),
])
def test_layer_stack_face_and_layer_aggregations(viewer, aggregation, layer):
    kw = {"layer": layer} if aggregation == "layer" else {}
    d = viewer.add_diagram(
        "layer_stack", "damage_tension", aggregation=aggregation, **kw,
    )
    assert d._initial_clim == (0.0, 1.0)        # damage is bounded
    slab = viewer.director.results.elements.layers.get(
        component="damage_tension",
    )
    eids = _cell_eids(d)
    assert len(eids) == 4
    for step in range(viewer.n_steps):
        viewer.set_step(step)
        for cell, eid in eids.items():
            m = (slab.element_index == eid) & (slab.layer_index == layer)
            assert m.sum() == 4                  # the element's four GPs
            assert d._cell_values[cell] == pytest.approx(
                slab.values[step, m].mean(),
            )
        assert isinstance(d._layer, MeshLayer)


def test_layer_stack_layer_without_component_reads_nan(viewer):
    # Layer 1 is rebar: it writes no damage.
    d = viewer.add_diagram(
        "layer_stack", "damage_tension", aggregation="layer", layer=1,
    )
    assert np.isnan(d._cell_values).all()


def test_layer_stack_layer_aggregation_needs_a_layer():
    from apeGmsh.viewers.diagrams import (
        DiagramSpec,
        LayerStackDiagram,
        LayerStackStyle,
        SlabSelector,
    )
    spec = DiagramSpec(
        kind="layer_stack",
        selector=SlabSelector(component="damage_tension"),
        style=LayerStackStyle(aggregation="layer"),
    )
    with pytest.raises(ValueError, match="layer index"):
        LayerStackDiagram(spec, None)    # type: ignore[arg-type]


def test_layer_cracks_follow_the_steps(viewer):
    from apeGmsh.results._layer_cracks import layer_crack_map

    d = viewer.add_diagram("layer_cracks", "crack_width", line_width=4)
    r = viewer.director.results
    last = layer_crack_map(r, step=-1)
    assert d._initial_clim[1] == pytest.approx(float(last.opening.max()))
    for step in range(viewer.n_steps):
        viewer.set_step(step)
        expected = layer_crack_map(r, step=step)
        layer = d._layer
        assert isinstance(layer, MeshLayer)
        conn = layer.cells.blocks["line"]
        assert conn.shape == (expected.n_segments, 2)
        np.testing.assert_allclose(
            np.asarray(layer.points.coords).reshape(-1, 2, 3),
            expected.segments,
        )
        np.testing.assert_allclose(layer.fields[0].values, expected.opening)
        assert layer.fields[0].location == "cell"


def test_layer_cracks_face_colouring_and_selection(viewer):
    d = viewer.add_diagram(
        "layer_cracks", "crack_width", color_by="face", face="minus",
    )
    viewer.set_step(viewer.n_steps - 1)
    assert d._initial_clim == (-1.0, 1.0)
    assert set(np.unique(d._layer.fields[0].values).tolist()) == {-1.0}


def test_layer_cracks_placeholder_when_nothing_is_open(viewer):
    d = viewer.add_diagram(
        "layer_cracks", "crack_width", min_opening=1.0,   # no crack that wide
    )
    conn = d._layer.cells.blocks["line"]
    assert conn.shape == (1, 2)
    pts = np.asarray(d._layer.points.coords)
    assert np.allclose(pts[0], pts[1])                   # zero length


def test_layer_cracks_ride_the_deformed_shape(viewer):
    d = viewer.add_diagram("layer_cracks", "crack_width")
    viewer.set_step(viewer.n_steps - 1)
    before = np.asarray(d._layer.points.coords).copy()
    nodes = np.asarray(viewer.director.view.nodes.coords, dtype=np.float64)
    shift = np.array([0.5, 0.0, 0.0])
    d.sync_substrate_points(nodes + shift, viewer.scene)
    np.testing.assert_allclose(
        np.asarray(d._layer.points.coords), before + shift, atol=1e-12,
    )
    d.sync_substrate_points(None, viewer.scene)
    np.testing.assert_allclose(np.asarray(d._layer.points.coords), before)


def test_hinge_markers_sit_at_the_frame_ends(viewer):
    d = viewer.add_diagram("hinge_marker", "hinge_moment_z", inset=0.1)
    m = viewer.director.results.elements.line_stations.get(
        component="hinge_moment_z", ids=[100],
    )
    layer = d._layer
    assert isinstance(layer, GlyphLayer)
    pos = np.asarray(layer.positions.coords)
    # Column 100 runs (4, 0, 0) -> (4, 0, 2); a 10 % inset is 0.2 in.
    np.testing.assert_allclose(pos, [[4, 0, 0.2], [4, 0, 1.8]], atol=1e-12)
    lo, hi = d._initial_clim
    assert lo == -hi and hi == pytest.approx(np.abs(m.values).max())
    for step in range(viewer.n_steps):
        viewer.set_step(step)
        np.testing.assert_allclose(d._layer.color_scalar, m.values[step])
    # The yielded base hinge is the bigger marker.
    s = np.asarray(d._layer.scales)
    assert s[0] > s[1]


def test_catalog_offers_the_new_kinds(viewer):
    from apeGmsh.viewers.diagrams._kind_catalog import build_catalog

    entries = {e.kind_id: e for e in build_catalog(viewer.director)}
    assert entries["layer_cracks"].enabled
    assert entries["layer_cracks"].data_options == ("crack_width",)
    hinge = entries["hinge_marker"]
    assert hinge.enabled
    assert "hinge_rotation_z" in hinge.data_options
    assert all(
        c.startswith(("hinge_", "chord_rotation_")) for c in hinge.data_options
    )


def test_add_diagram_refuses_an_unknown_style_field(viewer):
    with pytest.raises(ValueError, match="no field"):
        viewer.add_diagram("layer_cracks", "crack_width", colour="red")
    with pytest.raises(ValueError, match="Unknown diagram kind"):
        viewer.add_diagram("crack_lines", "crack_width")


def test_web_app_builds_with_the_layers(viewer):
    pytest.importorskip("trame")
    viewer.add_diagram("layer_stack", "crack_width", aggregation="face_plus")
    viewer.add_diagram("layer_cracks", "crack_width")
    viewer.add_diagram("hinge_marker", "hinge_rotation_z")
    assert len(viewer.layer_diagrams()) == 3
    assert viewer.build_app() is not None
