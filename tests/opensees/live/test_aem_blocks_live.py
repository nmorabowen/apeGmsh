"""``ops.aem.blocks`` in the live domain: refused on stock, right on the fork."""
from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from apeGmsh.mesh.FEMData import FEMData
from apeGmsh.opensees import apeSees
from apeGmsh.opensees.aem import AEMShearStrengthWarning, Concrete, Elastic
from tests.opensees.aem._walls import (
    CONCRETE, ELASTIC, STEEL, T, E, G, chain, frame_mesh, pull, wall, wall_mesh,
)

pytestmark = pytest.mark.live


def _skip_without(option: str, ops: apeSees) -> None:
    """Skip on a fork build from before ``option``, which says so and refuses."""
    from apeGmsh.opensees.emitter.live import get_ops

    chain(ops)
    try:
        ops.analyze(steps=1)
    except RuntimeError as refusal:
        if f"option {option} is not supported by this build" not in str(refusal):
            raise
        pytest.skip(str(refusal))
    finally:
        get_ops().wipe()


@pytest.fixture
def grid_shear() -> None:
    """``-gridShear`` (OpenSees#1430): without it a build refuses every grid of
    blocks. A single row runs on it."""
    _skip_without("-gridShear", wall(wall_mesh(2, 2, 1.0, 1.0), material=ELASTIC)[0])


@pytest.fixture
def principal(grid_shear: None) -> None:
    """``-principal`` (OpenSees#1489), which came after ``-gfII``."""
    _skip_without("-principal", wall(
        wall_mesh(1, 2, 0.1, 0.2), material=replace(CONCRETE, principal=True))[0])


def test_live_emitter_refuses_aem_blocks_on_stock() -> None:
    from apeGmsh.opensees.emitter.live import get_backend_info

    if get_backend_info().kind == "fork":
        pytest.skip("this pins the stock build's refusal")
    ops, _ = wall(wall_mesh(1, 2, 0.25, 0.5))
    chain(ops)
    with pytest.raises(RuntimeError, match="Ladruno fork"):
        ops.analyze(steps=1)


def _stretch(width: int) -> list[float]:
    """Top displacements of a pulled strip, 6 blocks high and ``width`` wide."""
    from apeGmsh.opensees.emitter.live import get_ops

    ops, blocks = wall(wall_mesh(width, 6, 0.2 * width, 1.2), material=ELASTIC)
    pull(ops, blocks, (0.0, 1.0e6))
    chain(ops)
    assert ops.analyze(steps=1) == 0
    live = get_ops()
    top = [live.nodeDisp(n, 2) for n in blocks.on("Top")]
    live.wipe()
    return top


@pytest.mark.ladruno_fork
def test_a_pulled_column_of_blocks_stretches_by_e_on_the_fork() -> None:
    """The warrant row of the element: one block wide, so FORK_PIN can run it."""
    assert _stretch(1) == pytest.approx([1.0e6 * 1.0 / E], rel=1e-3)


@pytest.mark.ladruno_fork
def test_a_pulled_strip_of_blocks_stretches_by_e_on_the_fork(grid_shear: None) -> None:
    """Between two block rows: u = sigma * h / E, exact for a quad grid."""
    assert _stretch(3) == pytest.approx([1.0e6 * 1.0 / E] * 3, rel=1e-3)


# -- P5: the shear stiffness of a grid --------------------------------------------

def _equilateral(n: int) -> FEMData:
    """A parallelogram of ``2 n^2`` equilateral triangles."""
    i, j = np.meshgrid(np.arange(n + 1.0), np.arange(n + 1.0), indexing="ij")
    xy = np.column_stack([(i + 0.5 * j).ravel(), (j * math.sqrt(0.75)).ravel()]) / n
    a = (np.arange(n)[:, None] * (n + 1) + np.arange(n)).ravel() + 1
    b, c, d = a + n + 1, a + n + 2, a + 1
    tri = np.concatenate([np.column_stack([a, b, d]), np.column_stack([b, c, d])])
    return FEMData.from_arrays(xy, {"tri3": tri}, groups={"Wall": np.arange(1, len(tri) + 1)})


def _moduli(fem: FEMData, nu: float) -> tuple[float, float, float]:
    """``E_x``, ``E_y`` and ``G_xy`` of a patch over the moduli of its material.

    The outer blocks follow a uniform strain and the others are free. The
    stress is the mean of force times lever arm over the blocks two rings in.
    """
    from apeGmsh.opensees.emitter.live import get_ops

    shear = E / (2.0 * (1.0 + nu))
    stress = []
    for exx, eyy, gxy in np.eye(3) * 1.0e-6:
        ops, blocks = wall(fem, material=Elastic(E=E, G=shear), supports={})
        g = blocks.graph
        i, j = g.interface_blocks.T
        inner = np.bincount(g.interface_blocks.ravel()) == np.diff(g.vertex_offsets)
        with ops.pattern.Plain(series=ops.timeSeries.Linear()) as p:
            for tag, (x, y) in zip(g.block_tags[~inner], g.centroids[~inner]):
                p.sp(node=int(tag), dof=1, value=exx * x + gxy * y / 2.0)
                p.sp(node=int(tag), dof=2, value=eyy * y + gxy * x / 2.0)
        ops.fix(nodes=[int(n) for n in g.block_tags[~inner]], dofs=(0, 0, 1))
        for _ in range(2):
            edge = np.concatenate([i[~inner[j]], j[~inner[i]]])
            inner[edge] = False
        chain(ops, handler="Transformation")
        assert ops.analyze(steps=1) == 0
        live = get_ops()
        force = np.array([live.eleResponse(e, "forces") for e in live.getEleTags()])
        live.wipe()
        middle, s = g.face_points.mean(axis=1), np.zeros((2, 2))
        for block, f in ((i, force[:, 0:2]), (j, force[:, 3:5])):
            s -= np.einsum("n,nk,nm->km", inner[block], f, middle - g.centroids[block])
        s /= g.volume[inner].sum()
        stress.append((s[0, 0], s[1, 1], (s[0, 1] + s[1, 0]) / 2.0))
    soft = np.linalg.inv(np.array(stress).T / 1.0e-6)
    return 1.0 / soft[0, 0] / E, 1.0 / soft[1, 1] / E, 1.0 / soft[2, 2] / shear


@pytest.mark.ladruno_fork
@pytest.mark.parametrize("nu, on_e, on_g", [(0.0, 0.03, 0.03), (0.2, 0.06, 0.10)])
@pytest.mark.parametrize("cells", ["squares", "distorted quads", "right triangles",
                                   "irregular triangles", "equilateral triangles"])
def test_g2_a_patch_has_the_moduli_of_its_material(
    grid_shear: None, cells: str, nu: float, on_e: float, on_g: float,
) -> None:
    """The lattice cannot hold Poisson's ratio, so the error grows with it."""
    n = 14
    fem = {"squares": lambda: wall_mesh(n, n, 1.0, 1.0),
           "distorted quads": lambda: wall_mesh(n, n, 1.0, 1.0, jitter=0.25),
           "right triangles": lambda: wall_mesh(n, n, 1.0, 1.0, triangles=True),
           "irregular triangles": lambda: wall_mesh(n, n, 1.0, 1.0, triangles=True, jitter=0.2),
           "equilateral triangles": lambda: _equilateral(n)}[cells]()
    e_x, e_y, g_xy = _moduli(fem, nu)
    print(f"{cells}, nu={nu}: E_x {e_x:.3f}, E_y {e_y:.3f}, G_xy {g_xy:.3f}")
    assert (e_x, e_y) == pytest.approx((1.0, 1.0), abs=on_e)
    assert g_xy == pytest.approx(1.0, abs=on_g)


@pytest.mark.ladruno_fork
def test_a_squat_wall_sways_like_a_timoshenko_beam(grid_shear: None) -> None:
    """Eight blocks wide and as high, from the held centroids to the loaded ones."""
    from apeGmsh.opensees.emitter.live import get_ops

    n, h = 8, 0.125
    ops, blocks = wall(wall_mesh(n, n + 1, 1.0, (n + 1) * h), material=ELASTIC)
    pull(ops, blocks, (1.0e5, 0.0))
    chain(ops)
    assert ops.analyze(steps=1) == 0
    live = get_ops()
    sway = np.mean([live.nodeDisp(t, 1) for t in blocks.on("Top")])
    live.wipe()
    # The load acts on the top face, half a block above the last centroids.
    force, length = 1.0e5 * T, n * h
    bend = force * length**3 / 3.0 + force * h / 2.0 * length**2 / 2.0
    exact = bend / (E * T / 12.0) + 1.2 * force * length / (G * T)
    print(f"sway / Timoshenko {sway / exact:.3f}")
    assert sway == pytest.approx(exact, rel=0.05)


@pytest.mark.ladruno_fork
@pytest.mark.parametrize("bars", [False, True])
def test_the_engine_uses_what_the_graph_and_the_file_say(
    grid_shear: None, tmp_path: Path, bars: bool,
) -> None:
    """Face by face in a frame: the shear force over the slip is ``G A / L``,
    twice that in a grid, plus the dowel of a bar, which is never doubled."""
    import h5py

    from apeGmsh.opensees.emitter.live import get_ops

    ops, blocks = wall(frame_mesh(0.25), material=ELASTIC, bars=bars)
    ops.recorder.Ladruno(file=str(tmp_path / "out.ladruno"), nodal_responses=("displacement",))
    pull(ops, blocks, (1.0e3, 0.0))
    chain(ops)
    assert ops.analyze(steps=1) == 0
    live, g = get_ops(), blocks.graph
    with h5py.File(tmp_path / "out.aem.h5") as f:
        tags, flags = f["INTERFACES/ID"][:].tolist(), f["INTERFACES/FLAGS"][:]
    grid = g.face_points.mean(axis=1)[:, 1] > 3.5 * 0.25
    assert np.array_equal(flags, np.where(grid, 6, 2)) and (~grid).sum() == 3
    moved = np.array([live.nodeDisp(int(n)) for n in g.block_tags])
    i, j = g.interface_blocks.T
    middle, along = g.face_points.mean(axis=1), np.column_stack([-g.normals[:, 1], g.normals[:, 0]])
    at = [moved[k, :2] + moved[k, 2:] * np.column_stack([-(middle - g.centroids[k])[:, 1],
                                                         (middle - g.centroids[k])[:, 0]])
          for k in (i, j)]
    slip = np.einsum("nk,nk->n", at[1] - at[0], along)
    force = np.array([live.eleResponse(e, "forces") for e in tags])[:, 3:5]
    live.wipe()
    dowel = STEEL.G * np.bincount(g.crossing_interfaces, g.crossing_areas, len(tags))
    assert np.count_nonzero(dowel) == (5 if bars else 0)
    want = (np.where(grid, 2.0, 1.0) * G * T * 0.25 + dowel) / g.lengths * slip
    assert np.abs(want).min() > 1.0e-3 * np.abs(want).max()
    assert np.abs(np.einsum("nk,nk->n", force, along)) == pytest.approx(np.abs(want), rel=1e-4)

    # Mode F reads the same bits, so it must take the file.
    live.model("basic", "-ndm", 2, "-ndf", 3)
    live.aem("init", 1)
    live.aem("model", "-file", str(tmp_path / "out.aem.h5"))
    live.wipe()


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


# -- P4b: when a face cracks ------------------------------------------------------

def _first_crack_in_shear(material: Concrete) -> float:
    """The shear stress of the last whole step of 4 x 4 blocks of 0.10 m. The
    outer blocks follow a uniform shear and the inner four are free."""
    from apeGmsh.opensees.emitter.live import get_ops

    n, h, step = 4, 0.1, 5.0e3
    ops, blocks = wall(wall_mesh(n, n, n * h, n * h), material=material, supports={})
    g = blocks.graph
    outer = np.bincount(g.interface_blocks.ravel()) < 4
    with ops.pattern.Plain(series=ops.timeSeries.Linear()) as p:
        for tag, (x, y) in zip(g.block_tags[outer], g.centroids[outer]):
            p.sp(node=int(tag), dof=1, value=y / 2.0 / G)
            p.sp(node=int(tag), dof=2, value=x / 2.0 / G)
    ops.fix(nodes=[int(t) for t in g.block_tags[outer]], dofs=(0, 0, 1))
    chain(ops, step=step, handler="Transformation")
    assert ops.analyze(steps=1) == 0
    live, stress = get_ops(), 0.0
    faces = live.getEleTags()
    while not any(live.eleResponse(e, "damage")[0] for e in faces):
        force = np.array([live.eleResponse(e, "forces") for e in faces])[:, 3:5]
        along = np.column_stack([-g.normals[:, 1], g.normals[:, 0]])
        shear = np.abs(np.einsum("nk,nk->n", force, along)) / (T * h)
        stress = float(shear.mean())
        assert shear == pytest.approx(stress, rel=1e-6) and stress < 2.0 * material.tau0
        assert live.analyze(1) == 0
    live.wipe()
    return stress


@pytest.mark.ladruno_fork
def test_aligned_blocks_in_shear_crack_at_ft_with_principal(principal: None) -> None:
    """In uniform shear the principal tension is the shear stress, so the first
    crack belongs at ft. Without the option the faces wait for tau0."""
    tau0 = 2.4 * CONCRETE.ft
    with pytest.warns(AEMShearStrengthWarning):
        without = _first_crack_in_shear(replace(CONCRETE, tau0=tau0))
    with_it = _first_crack_in_shear(replace(CONCRETE, tau0=tau0, principal=True))
    print(f"first crack: {without / 1e6:.2f} MPa without, {with_it / 1e6:.2f} MPa with -principal")
    assert without == pytest.approx(tau0, rel=0.02)
    assert with_it == pytest.approx(CONCRETE.ft, rel=0.02)


@pytest.mark.ladruno_fork
@pytest.mark.parametrize("change", [
    {}, {"GfII": 200.0}, {"GfII": 1000.0}, {"tau0": 1.0e6}, {"principal": True},
    {"principal": True, "tau0": 6.0e6, "mu": 0.0, "GfII": 150.0},  # rules between the two ends
    {"principal": True, "tau0": 0.7 * 2.5e6, "GfII": 400.0},       # friction ends at ft
], ids=str)
@pytest.mark.parametrize("grid", [False, True])
def test_the_fork_draws_the_snap_back_limit_where_the_bridge_does(
    principal: None, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str],
    grid: bool, change: dict[str, object],
) -> None:
    """Both leave out the last 1e-9 below the limit, and nothing more."""
    from apeGmsh.opensees.emitter.live import get_ops

    material = replace(CONCRETE, **change)
    limit = material.longest_spring(grid=grid)
    for below, fits in ((2.0e-9, True), (0.5e-9, False)):
        size = limit * (1.0 - below)
        fem = wall_mesh(2, 2, 2 * size, 2 * size) if grid else wall_mesh(1, 2, 0.1, 2 * size)
        if fits:
            wall(fem, material=material)
        else:
            with pytest.raises(ValueError, match="AEM.SNAP_BACK"):
                wall(fem, material=material)
        with monkeypatch.context() as unchecked:
            unchecked.setattr(Concrete, "longest_spring", lambda self, *, grid: math.inf)
            ops, _ = wall(fem, material=material)
        chain(ops)
        capfd.readouterr()
        if fits:
            assert ops.analyze(steps=1) == 0
        else:
            with pytest.raises(RuntimeError):
                ops.analyze(steps=1)
            assert "snap-back violation" in capfd.readouterr().err
        get_ops().wipe()


@pytest.mark.ladruno_fork
def test_the_fork_takes_the_volumes_and_the_model_file(principal: None, tmp_path: Path) -> None:
    """It refuses a block whose faces give two volumes, so on blocks of
    different sizes the two volumes must be in the order of the nodes."""
    from apeGmsh.opensees.emitter.live import get_ops

    material = replace(CONCRETE, principal=True, GfII=300.0)
    ops, blocks = wall(wall_mesh(3, 4, 0.6, 0.8, jitter=0.2), material=material, bars=True)
    ops.recorder.Ladruno(file=str(tmp_path / "out.ladruno"), nodal_responses=("displacement",))
    pull(ops, blocks, (1.0e4, -1.0e5))
    chain(ops, step=0.5)
    assert ops.analyze(steps=2) == 0
    live = get_ops()
    assert len(live.eleResponse(live.getEleTags()[0], "sigma2")) == 1
    live.wipe()
    live.model("basic", "-ndm", 2, "-ndf", 3)
    live.aem("init", 1)
    live.aem("model", "-file", str(tmp_path / "out.aem.h5"))
    live.wipe()


@pytest.mark.ladruno_fork
@pytest.mark.parametrize("bars", [False, True])
@pytest.mark.parametrize("shape", ["squares", "stiff in shear", "quads", "right triangles",
                                   "triangles", "row", "one dowel", "dowels in a grid"])
def test_the_time_step_is_below_the_exact_limit(
    request: pytest.FixtureRequest, bars: bool, shape: str,
) -> None:
    from apeGmsh.opensees.emitter.live import get_ops

    if shape not in ("row", "one dowel"):
        request.getfixturevalue("grid_shear")
    if shape == "row":
        fem = wall_mesh(1, 6, 0.2, 1.2)
    elif shape == "one dowel":  # with the bar, its shear stiffness sets the step
        fem = wall_mesh(1, 2, 0.1, 0.8)
    elif shape == "dowels in a grid":  # here too
        fem = wall_mesh(2, 3, 0.2, 1.2)
    else:
        fem = wall_mesh(3, 5, 0.6, 1.0, triangles="triangles" in shape,
                        jitter=0.25 if shape in ("quads", "triangles") else 0.0)
    # The step leaves some room, and only a stiff G shows that it counts 2G.
    material = Elastic(E=E, G=E) if shape == "stiff in shear" else ELASTIC
    ops, blocks = wall(fem, material=material, bars=bars,
                       bar_area=1.0e-2 if shape == "dowels in a grid" else
                       2.0e-3 if shape == "one dowel" else 2.0e-4)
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
def test_g6_the_results_carry_the_model_tags(
    grid_shear: None, tmp_path: Path, triangles: bool,
) -> None:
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
