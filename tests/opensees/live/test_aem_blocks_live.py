"""``ops.aem.blocks`` in the live domain: refused on stock, right on the fork."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from tests.opensees.aem._walls import CONCRETE, ELASTIC, T, E, chain, pull, wall, wall_mesh

pytestmark = pytest.mark.live


def test_live_emitter_refuses_aem_blocks_on_stock() -> None:
    from apeGmsh.opensees.emitter.live import get_backend_info

    if get_backend_info().kind == "fork":
        pytest.skip("this pins the stock build's refusal")
    ops, _ = wall(wall_mesh(1, 2, 0.5, 1.0))
    chain(ops)
    with pytest.raises(RuntimeError, match="Ladruno fork"):
        ops.analyze(steps=1)


@pytest.mark.ladruno_fork
def test_a_pulled_strip_of_blocks_stretches_by_e_on_the_fork() -> None:
    """Between two block rows: u = sigma * h / E, exact for a quad grid."""
    from apeGmsh.opensees.emitter.live import get_ops

    ops, blocks = wall(wall_mesh(3, 6, 0.6, 1.2), material=ELASTIC)
    pull(ops, blocks, (0.0, 1.0e6))
    chain(ops)
    assert ops.analyze(steps=1) == 0
    live = get_ops()
    top = [live.nodeDisp(n, 2) for n in blocks.on("Top")]
    live.wipe()
    assert top == pytest.approx([1.0e6 * 1.0 / E] * 3, rel=1e-3)


@pytest.mark.ladruno_fork
def test_opening_one_face_costs_the_fracture_energy() -> None:
    """Two blocks pulled apart: the work is Gf times the area of the face."""
    from apeGmsh.opensees.emitter.live import get_ops

    ops, blocks = wall(wall_mesh(1, 2, 0.1, 0.2))
    with ops.pattern.Plain(series=ops.timeSeries.Linear()) as p:
        for dof, value in ((1, 0.0), (2, 1.0), (3, 0.0)):
            p.sp(node=blocks.on("Top")[0], dof=dof, value=value)
    chain(ops, step=1.0e-6, handler="Transformation")
    live, force = get_ops(), [0.0]
    assert ops.analyze(steps=1) == 0
    for _ in range(600):
        live.reactions()
        force.append(live.nodeReaction(blocks.on("Top")[0], 2))
        assert live.analyze(1) == 0
    live.wipe()
    area = 0.1 * T
    assert max(force) == pytest.approx(CONCRETE.ft * area, rel=0.03)
    work = np.trapezoid(force, dx=1.0e-6)
    assert work == pytest.approx(CONCRETE.Gf * area, rel=0.03)


@pytest.mark.ladruno_fork
@pytest.mark.parametrize("bars", [False, True])
@pytest.mark.parametrize("shape", ["quads", "triangles", "one dowel"])
def test_the_time_step_is_below_the_exact_limit(bars: bool, shape: str) -> None:
    from apeGmsh.opensees.emitter.live import get_ops

    if shape == "one dowel":  # with the bar, its shear stiffness sets the step
        fem = wall_mesh(1, 2, 0.1, 0.8)
    else:
        fem = wall_mesh(3, 5, 0.6, 1.0, triangles=shape == "triangles", jitter=0.25)
    ops, blocks = wall(fem, material=ELASTIC, bars=bars,
                       bar_area=2.0e-3 if shape == "one dowel" else 2.0e-4)
    chain(ops, "FullGeneral")
    ops.analyze(steps=1)
    live = get_ops()
    n = live.systemSize()
    k = np.array(live.printA("-ret")).reshape(n, n)
    mass = np.zeros(n)
    g = blocks.graph
    for tag, m, inertia in zip(g.block_tags, g.mass, g.inertia):
        for dof, value in zip(live.nodeDOFs(int(tag)), (m, m, inertia)):
            if dof >= 0:
                mass[dof] = value
    live.wipe()
    s = 1.0 / np.sqrt(mass)
    exact = 2.0 / math.sqrt(np.linalg.eigvalsh(s[:, None] * (k + k.T) / 2.0 * s)[-1])
    assert 0.5 * exact < blocks.time_step() <= exact * (1.0 + 1e-9)


@pytest.mark.ladruno_fork
@pytest.mark.parametrize("triangles", [False, True])
def test_g6_the_results_carry_the_model_tags(tmp_path: Path, triangles: bool) -> None:
    import h5py

    from apeGmsh.opensees.emitter.live import get_ops

    ops, blocks = wall(wall_mesh(3, 4, 0.6, 0.8, triangles=triangles), bars=True)
    ops.recorder.Ladruno(file=str(tmp_path / "out.ladruno"), nodal_responses=("displacement",))
    pull(ops, blocks, (0.0, 1.0e5))
    chain(ops, step=0.5)
    assert ops.analyze(steps=2) == 0
    get_ops().wipe()
    with (h5py.File(tmp_path / "out.ladruno") as out,
          h5py.File(tmp_path / "out.aem.h5") as model):
        stage = out[next(k for k in out if k.startswith("MODEL_STAGE"))]
        assert np.array_equal(stage["MODEL/AEM_BLOCKS/ID"][:].ravel(), blocks.graph.block_tags)
        assert np.array_equal(stage["MODEL/AEM_INTERFACES/ID"][:].ravel(),
                              model["INTERFACES/ID"][:])
        n = 3 if triangles else 4
        shapes = stage["MODEL/AEM_BLOCKS/LOCAL_VERTICES"][:].reshape(-1, n, 2)
        if triangles:
            assert np.allclose(shapes.mean(axis=1), 0.0)
        assert np.allclose(np.ptp(shapes, axis=1), 0.2)
        assert np.allclose(shapes + blocks.graph.centroids[:, None],
                           model["BLOCKS/VERTICES"][:].reshape(-1, n, 2))
        # The pull reaches every storey: thickness * width * traction.
        force = stage["RESULTS/ON_AEM_INTERFACES/FORCE"][-1]
        faces = model["INTERFACES/FACE_SEGMENTS"][:]
        level = np.isclose(faces[:, 1], 0.4) & np.isclose(faces[:, 3], 0.4)
        assert force[level, 0].sum() == pytest.approx(1.0e5 * T * 0.6, rel=1e-6)
