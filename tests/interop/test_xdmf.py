"""``apeGmsh.interop.xdmf.write_xdmf`` (ADR 0139 D4): the dolfinx XDMF + meshtags layout.

dolfinx is not in the test environment, so the oracle is the layout
``dolfinx.io.XDMFFile.write_mesh`` / ``write_meshtags`` produce: the grid names,
topology types, dataset paths and shapes, and the tag values per entity.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import h5py
import numpy as np
import pytest

pytest.importorskip("scipy")

from apeGmsh.interop.xdmf import write_xdmf
from apeGmsh.mesh.voxel import voxelize_occupancy


def _part():
    occ = np.ones((3, 2, 4), bool)
    mats = np.ones(occ.shape, int)
    mats[:, :, 2:] = 2
    return voxelize_occupancy(occ, 1.0, materials=mats, band_height=2.0, top=(1.0,))


def test_mesh_and_meshtags_layout(tmp_path: Path) -> None:
    vm = _part()
    xdmf = write_xdmf(vm.fem, tmp_path / "part",
                      cell_tags={"material": {"mat_1": 1, "mat_2": 2},
                                 "band": ["band_0", "band_1"]},
                      facet_tags={"facets": {"bed": 1, "top_1": 2}})
    assert xdmf.name == "part.xdmf" and (tmp_path / "part.h5").is_file()
    root = ET.parse(xdmf).getroot()
    grids = root.findall("./Domain/Grid")
    assert [g.get("Name") for g in grids] == ["mesh", "material", "band", "facets"]
    mesh = grids[0]
    assert mesh.find("Topology").get("TopologyType") == "Hexahedron"
    assert mesh.find("Geometry").get("GeometryType") == "XYZ"
    assert grids[3].find("Topology").get("TopologyType") == "Quadrilateral"
    with h5py.File(tmp_path / "part.h5", "r") as f:
        geo = f["/Mesh/mesh/geometry"][...]
        topo = f["/Mesh/mesh/topology"][...]
        assert geo.shape == (4 * 3 * 5, 3) and topo.shape == (24, 8)
        # cell 0 is the voxel at the origin, gmsh/VTK hex order
        np.testing.assert_array_equal(geo[topo[0]],
                                      vm.fem.nodes.coords[vm.fem.elements.connectivity[0] - 1])
        mat = f["/MeshTags/material/Values"][...]
        assert mat.dtype == np.int32 and sorted(np.bincount(mat)[1:]) == [12, 12]
        assert np.bincount(f["/MeshTags/band/Values"][...])[1:].tolist() == [12, 12]
        fac = f["/MeshTags/facets/Values"][...]
        ftopo = f["/MeshTags/facets/topology"][...]
        # every boundary face whose nodes all lie in the group: the bed's 6, and
        # top_1's 6 top faces plus the 10 side faces of the top layer
        assert ftopo.shape == (22, 4)
        assert np.bincount(fac)[1:].tolist() == [6, 16]
        assert set(geo[ftopo[fac == 1]][..., 2].ravel()) == {0.0}
    for g in grids:
        for item in g.iter("DataItem"):
            assert item.text.startswith("part.h5:/")


def test_overlapping_groups_are_refused(tmp_path: Path) -> None:
    vm = _part()
    with pytest.raises(ValueError, match="overlaps"):
        write_xdmf(vm.fem, tmp_path / "p", cell_tags={"t": ["mat_1", "band_0"]})


def test_mixed_cells_are_refused(tmp_path: Path) -> None:
    from apeGmsh.mesh.FEMData import FEMData

    fem = FEMData.from_arrays(np.eye(3).tolist() + [[0, 0, 0]],
                              {"tet4": [[4, 1, 2, 3]], "tri3": [[1, 2, 3]]})
    write_xdmf(fem, tmp_path / "ok")          # one cell type of the top dimension
    fem2 = FEMData.from_arrays([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]],
                               {"tet4": [[1, 2, 3, 4]], "pyramid5": [[1, 2, 5, 3, 4]]})
    with pytest.raises(ValueError, match="one cell type"):
        write_xdmf(fem2, tmp_path / "bad")
