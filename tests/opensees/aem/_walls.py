"""A small wall of blocks for the AEM bridge tests."""
from __future__ import annotations

import warnings

import numpy as np

from apeGmsh.mesh.aem import AEMBar, AEMMeshWarning, AEMRegion
from apeGmsh.mesh.FEMData import FEMData
from apeGmsh.opensees import apeSees
from apeGmsh.opensees.aem import Blocks, Concrete, Elastic, Steel

E, G, RHO, T = 30.0e9, 12.5e9, 2400.0, 0.2
CONCRETE = Concrete(E=E, G=G, ft=2.5e6, fc=30.0e6, Gf=100.0, w_sep=2.0e-3, tau0=3.0e6, mu=0.7)
ELASTIC = Elastic(E=E, G=G)
STEEL = Steel(E=200.0e9, G=77.0e9, fy=420.0e6, fu=550.0e6)


def wall_mesh(nx: int, ny: int, lx: float, ly: float, *, triangles: bool = False,
              jitter: float = 0.0, column: bool = False) -> FEMData:
    """Cells of a rectangle, in ``Wall``; edges ``Base`` and ``Top``.

    ``column`` adds one more quad to the right, in ``Column``.
    """
    n = nx + int(column)
    i, j = np.meshgrid(np.arange(n + 1), np.arange(ny + 1), indexing="ij")
    xy = np.stack([i * lx / nx, j * ly / ny], axis=-1).astype(float)
    move = np.random.default_rng(3).uniform(-jitter, jitter, xy.shape) * [lx / nx, ly / ny]
    xy[1:-1, 1:-1] += move[1:-1, 1:-1]
    at = lambda a, b: a * (ny + 1) + b + 1  # noqa: E731
    quads = np.array([(at(a, b), at(a + 1, b), at(a + 1, b + 1), at(a, b + 1))
                      for a in range(n) for b in range(ny)])
    xy = xy.reshape(-1, 2)
    ids = np.arange(1, len(xy) + 1)
    ends = {"Base": ids[xy[:, 1] == 0.0], "Top": ids[xy[:, 1] == ly]}
    if triangles:
        tri = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
        return FEMData.from_arrays(xy, {"tri3": tri}, groups={"Wall": np.arange(1, len(tri) + 1)},
                                   node_groups=ends)
    groups = {"Wall": np.arange(1, nx * ny + 1)}
    if column:
        groups["Column"] = np.arange(nx * ny + 1, len(quads) + 1)
    return FEMData.from_arrays(xy, {"quad4": quads}, groups=groups, node_groups=ends)


def frame_mesh(h: float = 0.25) -> FEMData:
    """A column one cell wide and four high, under a beam 4 x 2 cells.

    Square cells of side ``h``, all in ``Wall``. The faces inside the column are
    those below ``3.5 * h``.
    """
    cells = [(0, y) for y in range(4)] + [(x, y) for x in range(4) for y in (4, 5)]
    at: dict[tuple[int, int], int] = {}
    quads = np.array([[at.setdefault((x + a, y + b), len(at) + 1)
                       for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))] for x, y in cells])
    xy, ids = h * np.array(list(at), float), np.arange(1, len(at) + 1)
    return FEMData.from_arrays(
        xy, {"quad4": quads}, groups={"Wall": np.arange(1, len(cells) + 1)},
        node_groups={"Base": ids[xy[:, 1] == 0.0], "Top": ids[xy[:, 1] == 6 * h]})


def seam_mesh(*spans: tuple[float, float], turn: float = 0.0,
              origin: tuple[float, float] = (0.0, 0.0)) -> FEMData:
    """A 1 x 0.5 quad and, on its top face, one quad over each span of it.

    They share no mesh nodes. All are in ``Wall``; ``Seam`` holds every node at
    that level. ``turn`` rotates the whole and ``origin`` then moves it.
    """
    boxes = [(0.0, 1.0, 0.0, 0.5), *((a, b, 0.5, 1.0) for a, b in spans)]
    xy = np.array([p for a, b, lo, hi in boxes for p in ((a, lo), (b, lo), (b, hi), (a, hi))])
    ids = np.arange(1, len(xy) + 1)
    groups = {"Base": ids[xy[:, 1] == 0.0], "Seam": ids[xy[:, 1] == 0.5]}
    c, s = np.cos(turn), np.sin(turn)
    return FEMData.from_arrays(
        xy @ np.array([[c, s], [-s, c]]) + origin, {"quad4": ids.reshape(-1, 4)},
        groups={"Wall": np.arange(1, len(boxes) + 1)}, node_groups=groups)


def wall(fem: FEMData, *, material: Concrete | Elastic = CONCRETE, bars: bool = False,
         bar_area: float = 2.0e-4, steel: Steel = STEEL,
         supports: dict[str, tuple[int, int, int]] | None = None, keep_bars: bool = False,
         units: str | None = "N_m_s") -> tuple[apeSees, Blocks]:
    ops = apeSees(fem, units=units, _artifacts=False)
    ops.model(ndm=2, ndf=3)
    ly = float(fem.nodes.coords[:, 1].max())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", AEMMeshWarning)
        blocks = ops.aem.blocks(
            [AEMRegion("Wall", material="concrete", density=RHO, thickness=T)],
            materials={"concrete": material, "steel": steel},
            supports={"Base": (1, 1, 1)} if supports is None else supports, keep_bars=keep_bars,
            bars=[AEMBar([(0.05, 0.05), (0.05, ly - 0.05)], bar_area, "steel")] if bars else [])
    return ops, blocks


def chain(ops: apeSees, system: str = "UmfPack", *, step: float = 1.0,
          handler: str = "Plain") -> None:
    getattr(ops.constraints, handler)()
    ops.numberer.RCM()
    getattr(ops.system, system)()
    ops.test.NormDispIncr(tol=1.0e-10, max_iter=30)
    ops.algorithm.Newton()
    ops.integrator.LoadControl(dlam=step)
    ops.analysis.Static()


def pull(ops: apeSees, blocks: Blocks, traction: tuple[float, float]) -> None:
    with ops.pattern.Plain(series=ops.timeSeries.Linear()) as p:
        for tag, force in blocks.face_loads("Top", traction):
            p.load(node=tag, forces=force)
