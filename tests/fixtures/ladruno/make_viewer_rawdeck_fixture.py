"""Write the raw-deck fixture: a deck built with plain `ops` on an apeGmsh mesh.

    set PYTHONPATH=<checkout>/src
    python tests/fixtures/ladruno/make_viewer_rawdeck_fixture.py

Needs the Ladruno fork (`import opensees`). It is the OZIEL pushover in small
(ADR 0133 Amendment 1): the model archive is a bare FEMData `fem.to_h5`, with no
`/opensees`, and the deck tags every node and element with its mesh id:

- a 2 x 2 wall of layered `ASDShellQ4` (ASDConcrete3D IMPL-EX, PlateRebar);
- a column of two mesh lines as `LadrunoIMKBeam`, the lower one hinged at its base;
- one coupling `LadrunoIMKBeam` the mesh does not have, from the wall's right
  edge to the column, hinged at both ends, under the next free element tag.

The recorder records OZIEL's tokens on every element. The `.ladruno` is stamped
against the archive, so its rows are FEM ids proven by their nodes. Writes
`apeGmshViewer/fixtures/rawdeck.h5` and `rawdeck.ladruno`. It lives outside the
app: no Python under `apeGmshViewer/` imports apeGmsh (ADR 0112 D4).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import gmsh
import h5py
import numpy as np

from apeGmsh import apeGmsh
from apeGmsh.results.readers._ladruno_provenance import stamp_provenance

HERE = Path(__file__).resolve().parents[3] / "apeGmshViewer" / "fixtures"
NAME = "rawdeck"
TOKENS = (
    "section.force", "section.deformation",
    "material.fiber.stress", "material.fiber.strain", "material.fiber.damage",
    "material.fiber.crackPattern", "material.fiber.crackWidth", "material.fiber.implexError",
    "localForce", "hingeRotation", "hingeMoment", "basicDeformation",
)


def _mesh():
    """The wall (x-z plane, 2 m x 2 m, 2 x 2 quads) and the column at x = 3 (2 lines)."""
    with apeGmsh(model_name=NAME, verbose=False) as g:
        geo = g.model.geometry
        p = [geo.add_point(x, 0.0, z) for x, z in ((0, 0), (2, 0), (2, 2), (0, 2))]
        edges = [geo.add_line(p[k], p[(k + 1) % 4]) for k in range(4)]
        wall = geo.add_plane_surface(geo.add_curve_loop(edges))
        for e in edges:
            gmsh.model.mesh.setTransfiniteCurve(e, 3)
        gmsh.model.mesh.setTransfiniteSurface(wall)
        gmsh.model.mesh.setRecombine(2, wall)
        col = geo.add_line(geo.add_point(3.0, 0.0, 0.0), geo.add_point(3.0, 0.0, 2.0))
        gmsh.model.mesh.setTransfiniteCurve(col, 3)
        g.physical.add(2, [wall], name="WALL")
        g.physical.add(1, [col], name="COLUMN")
        g.mesh.generation.generate(dim=2)
        fem = g.mesh.queries.get_fem_data()
    for suffix in (".h5", ".geometry.h5"):
        (Path(__file__).resolve().parent / f"{NAME}{suffix}").unlink(missing_ok=True)
    return fem


def _deck(ops, fem, path: str) -> dict[str, int]:
    ids = np.asarray(fem.nodes.ids, dtype=np.int64)
    xyz = np.asarray(fem.nodes.coords)
    at = {int(n): xyz[k] for k, n in enumerate(ids)}
    ops.wipe()
    ops.model("basic", "-ndm", 3, "-ndf", 6)
    for n in ids:
        ops.node(int(n), *map(float, at[int(n)]))
        if abs(at[int(n)][2]) < 1e-9:
            ops.fix(int(n), 1, 1, 1, 1, 1, 1)
    ops.nDMaterial("ASDConcrete3D", 1, 30000.0, 0.2,
                   "-Te", 0.0, 1.0e-4, 2.0e-3, "-Ts", 0.0, 3.0, 0.3, "-Td", 0.0, 0.0, 0.8,
                   "-Ce", 0.0, 1.0e-3, 3.0e-3, "-Cs", 0.0, 30.0, 10.0, "-Cd", 0.0, 0.0, 0.5,
                   "-implex")
    ops.nDMaterial("PlateFromPlaneStress", 2, 1, 12500.0)
    ops.uniaxialMaterial("ASDSteel1D", 3, 200000.0, 420.0, 600.0, 0.1)
    ops.nDMaterial("PlateRebar", 4, 3, 0.0)
    ops.nDMaterial("PlateRebar", 5, 3, 90.0)
    ops.section("LayeredShell", 1, 5, 2, 0.08, 4, 0.002, 2, 0.04, 5, 0.002, 2, 0.08)
    wall = fem.elements.select(pg="WALL")
    for e, c in zip(np.asarray(wall.ids), np.asarray(wall.connectivity)):
        ops.element("ASDShellQ4", int(e), *map(int, c), 1)
    ops.uniaxialMaterial("Steel01", 10, 50.0, 5000.0, 0.02)
    ops.geomTransf("Linear", 1, 0.0, 1.0, 0.0)
    imk = (0.04, 3.0e7, 1.25e7, 2e-4, 1.2e-4, 1.6e-4, 1)
    col = fem.elements.select(pg="COLUMN")
    cids, cconn = np.asarray(col.ids), np.asarray(col.connectivity)
    order = np.argsort([min(at[int(a)][2], at[int(b)][2]) for a, b in cconn])
    for k, r in enumerate(order):
        a, b = (int(n) for n in cconn[r])
        if at[a][2] > at[b][2]:
            a, b = b, a
        hinge = ("-matZi", 10) if k == 0 else ()
        ops.element("LadrunoIMKBeam", int(cids[r]), a, b, *imk, *hinge)
    # The coupling beam: wall edge to column at mid-height, a tag the mesh does not have.
    near = lambda x, z: min(at, key=lambda n: np.hypot(at[n][0] - x, at[n][2] - z))
    coupling = int(max(int(e) for e in fem.elements.ids)) + 1
    ops.element("LadrunoIMKBeam", coupling, near(2.0, 1.0), near(3.0, 1.0), *imk, "-matZ", 10)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    for n, p in at.items():
        if abs(p[2] - 2.0) < 1e-9:
            ops.sp(n, 1, 0.01 if p[0] < 2.5 else 0.04)
    ops.recorder("ladruno", path, "-N", "displacement", "rotation", "-E", *TOKENS, "-T", "nsteps", 1)
    ops.system("UmfPack")
    ops.numberer("RCM")
    ops.constraints("Transformation")
    ops.test("NormDispIncr", 1e-8, 50)
    ops.integrator("LoadControl", 0.25)
    ops.algorithm("Newton")
    ops.analysis("Static")
    if ops.analyze(4) != 0:
        raise RuntimeError("the raw deck did not converge")
    ops.wipe()
    return {"coupling": coupling}


def main() -> None:
    import opensees as ops

    HERE.mkdir(exist_ok=True)
    model, results = HERE / f"{NAME}.h5", HERE / f"{NAME}.ladruno"
    fem = _mesh()
    fem.to_h5(str(model))
    results.unlink(missing_ok=True)
    facts = _deck(ops, fem, str(results))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _generate_fixtures import (
        _compact,  # the recorder's 64 KiB chunks, made contiguous
    )

    _compact(str(results))
    stamp_provenance(results, model)
    with h5py.File(results, "r") as f:
        space = f["INFO/PROVENANCE"].attrs.get("element_index_space")
    if space != "fem":
        raise RuntimeError(f"{results} was not stamped fem ({space!r})")
    print(f"wrote {model.name}, {results.name} (coupling beam {facts['coupling']}); {os.path.getsize(results)} bytes")


if __name__ == "__main__":
    main()
