"""Two unit blocks tied across a joint of any orientation (#3547).

Block ``V1`` is the master and ``V2`` the slave. Both are swept from the
plane of the joint, so the joint face of ``V1`` (``J1``) and of ``V2``
(``J2``) have the meshes asked for, and the whole model is then turned about
the y axis: ``angle=0`` leaves the joint vertical (its normal is x), 45
inclines it and -90 lays it flat (normal z). The turned models are the same
model, so a load that turns with them gives the same displacements, and the
flat one is the case the OpenSees element has always had right.
"""
from __future__ import annotations

import ast
import contextlib
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any, Iterator

import gmsh
import numpy as np

#: Solid type -> (quad surface mesh, layers recombined, mesh order).
SOLIDS: dict[str, tuple[bool, bool, int]] = {
    "tet4": (False, False, 1),
    "tet10": (False, False, 2),
    "hex8": (True, True, 1),
    "hex20": (True, True, 2),
    "prism6": (False, True, 1),
    "prism15": (False, True, 2),
}

#: Solid type -> the primitive that emits it. The bridge refuses the tet10
#: one on stock OpenSees, the hex20 one is of the fork, and no primitive
#: takes a prism.
ELEMENTS = {"tet4": "FourNodeTetrahedron", "tet10": "TenNodeTetrahedron",
            "hex8": "stdBrick", "hex20": "LadrunoBrick20"}

#: Joint -> the turn about y, in degrees.
JOINTS = {"vertical": 0.0, "inclined": 40.0, "horizontal": -90.0}

E, NU = 1.0e4, 0.3

#: ``V2`` is meshed this far from ``V1`` and then moved to the joint: a
#: swept mesh takes a node of the other block where two would coincide.
_APART = 3.0


def turn(angle: float) -> np.ndarray:
    """The rotation about y by ``angle`` degrees."""
    a = np.radians(angle)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _block(rot: np.ndarray, x: float, dx: float, n: int, solid: str) -> Any:
    """A unit block swept by ``dx`` from the plane ``x`` with ``n``
    divisions a side: its volume, the joint face and the far face."""
    quads, layers, _order = SOLIDS[solid]
    occ = gmsh.model.occ
    pts = [occ.addPoint(*map(float, rot @ np.array([x, y, z])))
           for y, z in ((0, 0), (1, 0), (1, 1), (0, 1))]
    lines = [occ.addLine(pts[i], pts[(i + 1) % 4]) for i in range(4)]
    face = occ.addPlaneSurface([occ.addCurveLoop(lines)])
    return _sweep(rot, face, dx, n, layers) + (quads, lines)


def _hull(volume: int) -> list[tuple[int, int]]:
    """``volume`` and every face, edge and corner of it."""
    out = [(3, volume)]
    level = out
    for _ in range(3):
        level = [(d, abs(t)) for d, t in gmsh.model.getBoundary(
            level, combined=False, oriented=False)]
        out = out + level
    return sorted(set(out))


def _sweep(rot: np.ndarray, face: int, dx: float, n: int,
           layers: bool) -> tuple[int, int, int]:
    way = rot @ np.array([dx, 0.0, 0.0])
    out = gmsh.model.occ.extrude(
        [(2, face)], *map(float, way), numElements=[n], recombine=layers)
    return out[1][1], face, out[0][1]


@contextlib.contextmanager
def _quiet() -> Iterator[None]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


@contextlib.contextmanager
def session(name: str = "tied_blocks") -> Iterator[Any]:
    from apeGmsh import apeGmsh

    g = apeGmsh(model_name=name)
    g.begin()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        yield g
    finally:
        g.end()


def blocks(
    joint: str, tie: str | None, *, master: str = "tet4",
    slave: str | None = None, n: tuple[int, int] = (2, 3), gap: float = 0.0,
    load: tuple[float, float, float] = (0.0, 0.0, 1.0),
    split: bool = False, **options: Any,
) -> Any:
    """The FEM of the two blocks.

    ``tie`` is the constraint verb between them (``"tie"``,
    ``"tied_contact"``, ``"embedded"``) and ``options`` its keywords; with
    ``None`` both blocks are swept from one face, which gives the
    conformal model (``n[0]`` divisions). ``load`` is the traction on the
    far face of ``V2`` (``Tip``) before the turn. ``split`` puts the
    solids of ``V1`` on rank 1 and everything else, its faces included, on
    rank 0: rank 0 writes the ties and holds no solid behind the joint.
    """
    rot = turn(JOINTS[joint])
    slave = master if slave is None else slave
    with _quiet(), session() as g:
        v1, j1, base, q1, lines1 = _block(rot, 0.0, -1.0, n[0], master)
        if tie is None:
            v2, j2, tip = _sweep(rot, j1, 1.0, n[0], SOLIDS[slave][1])
            q2, lines2 = False, []
        else:
            v2, j2, tip, q2, lines2 = _block(rot, _APART, 1.0, n[1], slave)
        gmsh.model.occ.synchronize()
        for lines, k in ((lines1, n[0]), (lines2, n[1])):
            for ln in lines:
                gmsh.model.mesh.setTransfiniteCurve(ln, k + 1)
        for face, quads, on in ((j1, q1, True), (j2, q2, tie is not None)):
            if on:
                gmsh.model.mesh.setTransfiniteSurface(face)
                if quads:
                    gmsh.model.mesh.setRecombine(2, face)
        for dim, tag, name in ((3, v1, "V1"), (3, v2, "V2"),
                               (2, base, "Base"), (2, tip, "Tip"),
                               (2, j1, "J1"), (2, j2, "J2")):
            g.physical.add(dim, [tag], name=name)
        if tie is not None:
            getattr(g.constraints, tie)("J1", "J2", name="joint", **options)
        with g.loads.case("p"):
            g.loads.surface.traction(
                "Tip", vector=tuple(map(float, rot @ np.array(load))))
        gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 1)
        gmsh.option.setNumber("Mesh.ElementOrder", SOLIDS[master][2])
        g.mesh.generation.generate(3)
        if tie is not None:
            way = rot @ np.array([gap - _APART, 0.0, 0.0])
            gmsh.model.mesh.affineTransform(
                [1, 0, 0, way[0], 0, 1, 0, way[1], 0, 0, 1, way[2]],
                _hull(v2))
        if split:
            cells = [(int(t), 2 if (dim, tag) == (3, v1) else 1)
                     for dim, tag in gmsh.model.getEntities()
                     for block in gmsh.model.mesh.getElements(dim, tag)[1]
                     for t in block]
            g.mesh.partitioning.partition_explicit(
                2, [t for t, _p in cells], [p for _t, p in cells])
        return g.mesh.queries.get_fem_data()


def wall_and_slab(joint: str, tie: str | None, h: float = 0.125,
                  **options: Any) -> float:
    """The tip deflection of a unit slab that a 2 x 2 wall, held on its
    four sides, carries in bending: both of ``ASDShellT3``, the edge of the
    slab tied to the face of the wall by the verb ``tie``, or one mesh with
    ``None``. The wall is vertical at ``joint="vertical"``."""
    from apeGmsh.opensees import apeSees
    from apeGmsh.opensees.emitter.live import get_ops

    rot = turn(JOINTS[joint])
    with _quiet(), session("wall_and_slab") as g:
        occ = gmsh.model.occ
        for pts in (((0, 0, 0), (0, 2, 0), (0, 2, 2), (0, 0, 2)),
                    ((0, 0.5, 1), (1, 0.5, 1), (1, 1.5, 1), (0, 1.5, 1))):
            p = [occ.addPoint(*map(float, rot @ np.array(x))) for x in pts]
            occ.addPlaneSurface([occ.addCurveLoop(
                [occ.addLine(p[i], p[(i + 1) % 4]) for i in range(4)])])
        if tie is None:
            occ.fragment([(2, 1)], [(2, 2)])
        occ.synchronize()
        groups: dict[tuple[int, str], list[int]] = {}
        for dim, tag in gmsh.model.getEntities(2) + gmsh.model.getEntities(1):
            x, y, z = rot.T @ np.array(occ.getCenterOfMass(dim, tag))
            if dim == 2:
                name = "Slab" if x > 0.1 else "Wall"
            elif x > 0.9:
                name = "Tip"
            elif x > 0.1:
                continue
            else:
                rim = max(abs(y - 1.0), abs(z - 1.0)) > 0.9
                name = "Rim" if rim else "Edge"
            groups.setdefault((dim, name), []).append(tag)
        for (dim, name), tags in groups.items():
            g.physical.add(dim, tags, name=name)
        if tie is not None:
            getattr(g.constraints, tie)("Wall", "Edge", name="joint",
                                        tolerance=0.01, **options)
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        g.mesh.generation.generate(2)
        fem = g.mesh.queries.get_fem_data(dim=2)
    ops = apeSees(fem)
    ops.model(ndm=3, ndf=6)
    sec = ops.section.ElasticMembranePlateSection(E=1.0e7, nu=NU, h=0.1)
    for pg in ("Wall", "Slab"):
        ops.element.ASDShellT3(pg=pg, section=sec)
    ops.fix(pg="Rim", dofs=(1,) * 6)
    tip, up = _tip_nodes(fem), rot @ np.array([0.0, 0.0, 1.0])
    with ops.pattern.Plain(series=ops.timeSeries.Linear()) as p:
        for t in tip:
            p.load(node=t, forces=(*map(float, up / len(tip)), 0.0, 0.0, 0.0))
    chain(ops)
    with _quiet():
        assert ops.analyze(steps=1) == 0
    live = get_ops()
    return float(np.mean([up @ live.nodeDisp(t)[:3] for t in tip]))


def bridge(fem: Any, *, master: str = "tet4", slave: str | None = None,
           handler: str = "Transformation", supports: bool = True) -> Any:
    """The elastic model of ``fem``, its analysis chain declared."""
    from apeGmsh.opensees import apeSees

    ops = apeSees(fem)
    ops.model(ndm=3, ndf=3)
    mat = ops.nDMaterial.ElasticIsotropic(E=E, nu=NU)
    for pg, solid in (("V1", master), ("V2", slave or master)):
        getattr(ops.element, ELEMENTS[solid])(pg=pg, material=mat)
    if supports:
        ops.fix(pg="Base", dofs=(1, 1, 1))
        with ops.pattern.Plain(series=ops.timeSeries.Linear()) as p:
            p.from_model("p")
    chain(ops, handler)
    return ops


def chain(ops: Any, handler: str = "Transformation") -> None:
    getattr(ops.constraints, handler)()
    if handler == "Lagrange":
        ops.numberer.Plain()
    else:
        ops.numberer.RCM()
    ops.system.UmfPack()
    ops.test.NormDispIncr(tol=1e-8, max_iter=10)
    ops.algorithm.Linear()
    ops.integrator.LoadControl(dlam=1.0)
    ops.analysis.Static()


def solve(fem: Any, joint: str, **kw: Any) -> np.ndarray:
    """Mean displacement of ``Tip`` in the axes of the joint."""
    from apeGmsh.opensees.emitter.live import get_ops

    with _quiet():
        assert bridge(fem, **kw).analyze(steps=1) == 0
    live = get_ops()
    return _tip(joint, [live.nodeDisp(t) for t in _tip_nodes(fem)])


def solve_equation(fem: Any, joint: str, where: Path, **kw: Any) -> np.ndarray:
    """:func:`solve` for a model tied with ``enforce="equation"``, in a
    process of its own: stock OpenSees cannot clear an
    ``equationConstraint``, so a run here would end every later live test."""
    return run_deck(bridge(fem, handler="Lagrange", **kw), fem, joint, where,
                    "assert ops.analyze(1) == 0")


def run_deck(ops: Any, fem: Any, joint: str, where: Path,
             after: str = "") -> np.ndarray:
    """Mean displacement of ``Tip`` from the Python deck of ``ops``, run in
    a process of its own, then the line ``after``."""
    deck = where / "deck.py"
    with _quiet():
        ops.py(str(deck))
    deck.write_text(deck.read_text(encoding="utf-8") + (
        f"\n{after}\n"
        f"print('TIP', [ops.nodeDisp(t) for t in {_tip_nodes(fem)}])\n"),
        encoding="utf-8")
    run = subprocess.run([sys.executable, str(deck)], capture_output=True,
                         text=True, timeout=120)
    out = [ln for ln in run.stdout.splitlines() if ln.startswith("TIP ")]
    assert out, run.stdout + run.stderr
    return _tip(joint, ast.literal_eval(out[0][4:]))


def _tip_nodes(fem: Any) -> list[int]:
    return [int(t) for t in fem.nodes.select(pg="Tip").ids]


def _tip(joint: str, disp: Any) -> np.ndarray:
    return turn(JOINTS[joint]).T @ np.asarray(disp, dtype=float).mean(axis=0)
