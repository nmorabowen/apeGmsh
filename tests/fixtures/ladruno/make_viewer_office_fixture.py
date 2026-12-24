"""Write the viewer's office-building fixture from a real, staged Ladruno run (ADR 0145, the office-like test models).

    set PYTHONPATH=<checkout>/src
    python tests/fixtures/ladruno/make_viewer_office_fixture.py

Needs the Ladruno fork (`import opensees`). It writes, under `apeGmshViewer/fixtures/`, `office_building.h5` (the model)
and `office_building.ladruno` (its results, stamped against the model). Every other viewer fixture holds one feature;
this one holds together, over three stages, what an office model does: the viewer bugs that got through were one feature
missing the change another one made. The building is invented; it is no project's.

kN, m, tonne. Two bays of 5 m by one of 4 m, three storeys of 3 m:

* a layered concrete wall at x = 0 that cracks (`Wall_1` .. `Wall_3`), and slabs (`Slab_1` .. `Slab_3`): shells;
* columns with a hinge at each end (`Columns_1` .. `Columns_3`, `LadrunoIMKBeam`), one element each;
* beams on the slabs' edges, 0.25 m under them by a rigid joint offset (`Beams_1` .. `Beams_3`);
* a facade beam 0.6 m outside the first floor (`Facade`), held by a rigid link at each end;
* a mass centre per diaphragm floor (`Centre_2`, `Centre_3`): a node of no mesh cell, which carries the push;
* a spring under each outer column, down to a ground node of no mesh cell;
* a shore under the first floor's second bay (`Shore`).

The stages: `two_storeys` (their weight), `third_storey` (activates it, and its weight), `push` (the shore removed, the
top pushed). The first floor has no diaphragm: a rigid link's retained node may not be a diaphragm's constrained one.
It lives outside the app: no Python under `apeGmshViewer/` imports apeGmsh (ADR 0112 D4).
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import gmsh
import h5py

from apeGmsh import apeGmsh
from apeGmsh.opensees import apeSees
from apeGmsh.opensees.element.zero_length import ZeroLengthMatDir
from apeGmsh.opensees.section.plate import ShellLayer
from apeGmsh.results.readers._ladruno_provenance import stamp_provenance

HERE = Path(__file__).resolve().parents[3] / "apeGmshViewer" / "fixtures"
NAME = "office_building"
XS, YS, H = (0.0, 5.0, 7.5, 10.0), (0.0, 4.0), 3.0  # 7.5: the shore's slab node
COLUMNS = (5.0, 10.0)
LEVELS = (1, 2, 3)
DIAPHRAGMS = (2, 3)
OUT = 0.6  # the facade beam's distance from the slab's edge
E, NU = 25.0e6, 0.2
G = E / (2 * (1 + NU))
STEPS = {"two_storeys": 2, "third_storey": 2, "push": 5}
PUSH = 0.006  # m a step, at the top centre


def mesh() -> Any:
    with apeGmsh(model_name=NAME, verbose=False, units="kN_m_s", save_to=Path(tempfile.mkdtemp()) / f"{NAME}.h5") as g:
        geo = g.model.geometry
        points: dict[tuple[float, float, float], Any] = {}
        lines: dict[frozenset, Any] = {}

        def point(*p: float) -> Any:
            if p not in points:
                points[p] = geo.add_point(*p)
            return points[p]

        def line(a: tuple[float, float, float], b: tuple[float, float, float], n: int) -> Any:
            key = frozenset((a, b))
            if key not in lines:
                lines[key] = geo.add_line(point(*a), point(*b))
                gmsh.model.mesh.setTransfiniteCurve(lines[key], n + 1)
            return lines[key]

        def panel(a: Any, b: Any, c: Any, d: Any, n: int, m: int) -> Any:
            s = geo.add_plane_surface(geo.add_curve_loop([line(a, b, n), line(b, c, m), line(c, d, n), line(d, a, m)]))
            gmsh.model.mesh.setTransfiniteSurface(s)
            gmsh.model.mesh.setRecombine(2, s)
            return s

        y0, y1 = YS
        for k in LEVELS:
            z, below = k * H, (k - 1) * H
            g.physical.add(2, [panel((0.0, y0, below), (0.0, y1, below), (0.0, y1, z), (0.0, y0, z), 3, 3)], name=f"Wall_{k}")
            g.physical.add(2, [panel((a, y0, z), (b, y0, z), (b, y1, z), (a, y1, z), 4 if b - a > 3 else 2, 3) for a, b in zip(XS, XS[1:])], name=f"Slab_{k}")
            g.physical.add(1, [line((x, y, below), (x, y, z), 1) for x in COLUMNS for y in YS], name=f"Columns_{k}")
            g.physical.add(1, [line((a, y, z), (b, y, z), 4 if b - a > 3 else 2) for a, b in zip(XS, XS[1:]) for y in YS]
                           + [line((x, y0, z), (x, y1, z), 3) for x in COLUMNS], name=f"Beams_{k}")
        g.physical.add(1, [line((0.0, y0, 0.0), (0.0, y1, 0.0), 3)], name="Wall_base")
        g.physical.add(1, [line((5.0, y0 - OUT, H), (10.0, y0 - OUT, H), 4)], name="Facade")
        g.physical.add(1, [line((7.5, y1, 0.0), (7.5, y1, H), 1)], name="Shore")
        g.physical.add(0, [point(7.5, y1, 0.0)], name="Shore_base")
        g.physical.add(0, [point(5.0, y, 0.0) for y in YS], name="Fixed_bases")
        for i, y in enumerate(YS):
            g.physical.add(0, [point(10.0, y, 0.0)], name=f"Spring_base_{i}")
            g.decouple_node(coords=(10.0, y, 0.0), label=f"ground_{i}")
        for i, x in enumerate(COLUMNS):
            g.physical.add(0, [point(x, y0, H)], name=f"Link_column_{i}")
            g.physical.add(0, [point(x, y0 - OUT, H)], name=f"Link_facade_{i}")
            g.constraints.rigid_link(f"Link_column_{i}", f"Link_facade_{i}", name=f"facade_{i}")
        for k in DIAPHRAGMS:
            g.physical.add(0, [point(5.2, 2.0, k * H)], name=f"Centre_{k}")
            g.constraints.rigid_diaphragm(f"Centre_{k}", f"Slab_{k}", plane_tolerance=1e-3, name=f"floor_{k}")
        g.mesh.generation.generate(dim=2)
        return g.mesh.queries.get_fem_data()


def build(fem: Any) -> Any:
    ops = apeSees(fem)
    ops.model(ndm=3, ndf=6)

    concrete = ops.nDMaterial.PlateFromPlaneStress(
        material=ops.nDMaterial.ASDConcrete3D(E=E, v=NU, fc=25.0e3, ft=1.2e3, Gf=0.10, Gc=20.0, lch_ref=1.0), G_out=0.4 * G)
    bars = [ops.nDMaterial.PlateRebar(material=ops.uniaxialMaterial.Steel01(fy=420.0e3, E=2.0e8, b=0.01), angle=a) for a in (0.0, 90.0)]
    mesh_of_bars = [ShellLayer(material=m, thickness=0.0006) for m in bars]
    core = [ShellLayer(material=concrete, thickness=0.05)] * 4
    wall = ops.section.LayeredShell(layers=(*mesh_of_bars, *core, *mesh_of_bars))
    slab = ops.section.ElasticMembranePlateSection(E=E, nu=NU, h=0.15)
    upright = ops.geomTransf.Linear(vecxz=(1.0, 0.0, 0.0))
    under = ops.geomTransf.Linear(vecxz=(0.0, 0.0, 1.0), jnt_offset=((0.0, 0.0, -0.25), (0.0, 0.0, -0.25)))
    level = ops.geomTransf.Linear(vecxz=(0.0, 0.0, 1.0))
    a, i = 0.35 * 0.35, 0.35**4 / 12
    hinge = ops.uniaxialMaterial.Steel01(fy=60.0, E=60.0 * E * i / H, b=0.02)
    beam = dict(A=0.12, E=E, G=G, J=1.0e-3, Iy=1.6e-3, Iz=0.4e-3)
    for k in LEVELS:
        ops.element.ASDShellQ4(pg=f"Wall_{k}", section=wall)
        ops.element.ASDShellQ4(pg=f"Slab_{k}", section=slab)
        ops.element.LadrunoIMKBeam(pg=f"Columns_{k}", transf=upright, A=a, E=E, G=G, Jx=1.5 * i, Iy=i, Iz=i, mat_z=hinge, mat_y=hinge)
        ops.element.elasticBeamColumn(pg=f"Beams_{k}", transf=under, **beam)
    ops.element.elasticBeamColumn(pg="Facade", transf=level, **beam)
    ops.element.elasticBeamColumn(pg="Shore", transf=upright, A=0.004, E=2.0e8, G=8.0e7, J=1.0e-5, Iy=1.0e-5, Iz=1.0e-5)
    soil = [ops.uniaxialMaterial.ElasticMaterial(E=v) for v in (4.0e4, 8.0e4, 2.0e4)]
    for j in range(len(YS)):
        ops.ndf(f"ground_{j}", ndf=6)
        ops.fix(label=f"ground_{j}", dofs=(1,) * 6)
        ops.element.ZeroLength(nodes=(f"ground_{j}", f"Spring_base_{j}"),
                               mat_dirs=tuple(ZeroLengthMatDir(material=soil[m], dof=d) for m, d in ((0, 1), (0, 2), (1, 3), (2, 4), (2, 5), (2, 6))))
    for pg in ("Wall_base", "Fixed_bases", "Shore_base"):
        ops.fix(pg=pg, dofs=(1,) * 6)
    # A diaphragm holds its mass centre in the floor's plane alone; nothing else holds it.
    ops.fix(pg="Centre_2", dofs=(0, 0, 1, 1, 1, 0))
    # The third floor's is in the model from the start: held whole until its floor is there.
    ops.fix(pg="Centre_3", dofs=(1,) * 6)
    ops.recorder.Ladruno(file=f"{NAME}.ladruno", precision="f32",
                         nodal_responses=("displacement", "rotation", "reactionForce"),
                         elem_responses=("section.force", "localForce", "hingeSummary", "force", "section.fiber.crackPattern"))

    solver = ops.analysis.chain(
        test=ops.test.NormDispIncr(tol=1e-7, max_iter=100), algorithm=ops.algorithm.KrylovNewton(),
        constraints=ops.constraints.Transformation(), numberer=ops.numberer.RCM(),
        system=ops.system.UmfPack(), analysis=ops.analysis.Static())

    def weight(s: Any, levels: tuple[int, ...]) -> None:
        with s.pattern(series=ops.timeSeries.Linear()) as p:
            for k in levels:
                p.load(pg=f"Slab_{k}", forces=(0.0, 0.0, -8.0, 0.0, 0.0, 0.0))
                p.beam_uniform(pg=f"Beams_{k}", wz=-6.0)

    def solve(s: Any, integrator: Any, n: int) -> None:
        s.analysis(solver, integrator=integrator)
        s.run(n_increments=n)

    with ops.stage(name="two_storeys") as s:
        weight(s, (1, 2))
        solve(s, ops.integrator.LoadControl(dlam=1 / STEPS["two_storeys"]), STEPS["two_storeys"])
    with ops.stage(name="third_storey") as s:
        s.activate(pgs=[f"{part}_3" for part in ("Wall", "Slab", "Columns", "Beams")])
        s.rigid_diaphragm(name="floor_3")
        s.remove_sp(pg="Centre_3", dofs=(1, 2, 6))
        weight(s, (3,))
        solve(s, ops.integrator.LoadControl(dlam=1 / STEPS["third_storey"]), STEPS["third_storey"])
    with ops.stage(name="push") as s:
        s.remove_element(pg="Shore")
        with s.pattern(series=ops.timeSeries.Linear()) as p:
            for k in DIAPHRAGMS:
                p.load(pg=f"Centre_{k}", forces=(10.0 * k, 4.0 * k, 0.0, 0.0, 0.0, 0.0))
        top = int(fem.nodes.select(pg=f"Centre_{LEVELS[-1]}").ids[0])
        solve(s, ops.integrator.DisplacementControl(node=top, dof=1, dU=PUSH), STEPS["push"])
    return ops


def pack(path: Path) -> None:
    """Rewrite ``path`` with its data compressed: the recorder leaves most of a short run's file empty."""
    packed = path.with_suffix(".packed")
    with h5py.File(path, "r") as src, h5py.File(packed, "w") as dst:
        dst.attrs.update(src.attrs)

        def copy(name: str, o: Any) -> None:
            if isinstance(o, h5py.Group):
                to = dst.require_group(name)
            else:
                big = o.ndim > 0 and o.size > 64
                to = dst.create_dataset(name, data=o[()], dtype=o.dtype, **({"compression": "gzip", "shuffle": True} if big else {}))
            for k in o.attrs:
                to.attrs.create(k, o.attrs[k], dtype=o.attrs.get_id(k).dtype, shape=o.attrs.get_id(k).shape)

        src.visititems(copy)
    packed.replace(path)


def main() -> None:
    os.environ["LADRUNO_OPENSEESPY_ALIAS"] = "1"  # the deck's `import openseespy.opensees` is then the fork, not stock
    os.chdir(HERE)  # the recorder's path is stored in the model, so keep it relative
    for suffix in (".h5", ".ladruno"):
        Path(NAME + suffix).unlink(missing_ok=True)
    ops = build(mesh())
    ops.h5(f"{NAME}.h5")
    deck = Path(f"{NAME}.run.py")
    try:
        ops.py(str(deck), run=True, progress=False, python=sys.executable)
    finally:
        deck.unlink(missing_ok=True)
    stamp_provenance(f"{NAME}.ladruno", f"{NAME}.h5")
    pack(Path(f"{NAME}.ladruno"))
    # The session saves beside this script too; only the pair under HERE is a fixture.
    for left in (Path(f"{NAME}.geometry.h5"), Path(f"{NAME}.run.log"), Path(__file__).resolve().parent / f"{NAME}.h5"):
        left.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
