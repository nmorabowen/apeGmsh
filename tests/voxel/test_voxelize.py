"""``apeGmsh.mesh.voxel`` (ADR 0139 D2): fill, cleanup, groups, the occupancy route.

Oracles are closed-form voxel counts on boxes whose faces fall between voxel
centres: a box ``[0, a] x [0, b] x [0, c]`` at spacing ``h`` holds
``(a/h) (b/h) (c/h)`` centres.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")

from apeGmsh.mesh.voxel import read_stl, voxelize, voxelize_occupancy, weld

#: outward-oriented (counter-clockwise seen from outside) triangles of the unit cube
_CUBE_FACES = [
    (0, 2, 1), (0, 3, 2),        # z = 0
    (4, 5, 6), (4, 6, 7),        # z = 1
    (0, 1, 5), (0, 5, 4),        # y = 0
    (2, 3, 7), (2, 7, 6),        # y = 1
    (1, 2, 6), (1, 6, 5),        # x = 1
    (0, 4, 7), (0, 7, 3),        # x = 0
]
_CUBE_PTS = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                      [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=float)


def box(lo, hi, faces=_CUBE_FACES) -> np.ndarray:
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    pts = lo + _CUBE_PTS * (hi - lo)
    return pts[np.asarray(faces)]


def write_binary_stl(path: Path, tris: np.ndarray) -> None:
    with path.open("wb") as f:
        f.write(b"\0" * 80 + struct.pack("<I", len(tris)))
        for t in tris.astype("<f4"):
            f.write(np.zeros(3, "<f4").tobytes() + t.tobytes() + b"\0\0")


def test_a_closed_box_fills_its_centres(tmp_path: Path) -> None:
    stl = tmp_path / "box.stl"
    write_binary_stl(stl, box((10, 20, 5), (16, 23, 14)))   # 6 x 3 x 9 mm
    vm = voxelize(stl, 1.0)
    assert vm.report.kept == 6 * 3 * 9 and vm.report.dropped_voxels == 0
    assert vm.report.z_shift == -5.0
    assert vm.origin == (10.0, 20.0, 0.0)
    assert len(vm.fem.elements.ids) == 162
    np.testing.assert_allclose(vm.centres().min(0), [10.5, 20.5, 0.5])


def test_ascii_stl_reads_the_same(tmp_path: Path) -> None:
    tris = box((0, 0, 0), (2, 2, 2))
    lines = ["solid s"] + ["facet normal 0 0 0\nouter loop\n" + "".join(
        f"vertex {x} {y} {z}\n" for x, y, z in t) + "endloop\nendfacet" for t in tris]
    stl = tmp_path / "a.stl"
    stl.write_text("\n".join(lines) + "\nendsolid s\n")
    np.testing.assert_array_equal(read_stl(stl), tris)


def test_overlapping_shells_are_a_union() -> None:
    tris = np.concatenate([box((0, 0, 0), (4, 2, 2)), box((2, 0, 0), (6, 2, 2))])
    vm = voxelize(tris, 1.0)
    assert vm.report.kept == 6 * 2 * 2   # the overlap counts once (winding 2 is inside)


def test_an_open_surface_by_generalized_winding_number() -> None:
    # remove one bottom triangle: the +z ray under the hole never enters the box
    faces = [f for f in _CUBE_FACES if f != (0, 2, 1)]
    tris = box((0, 0, 0), (4, 4, 4), faces)
    gwn = voxelize(tris, 1.0)
    ray = voxelize(tris, 1.0, method="ray")
    assert gwn.report.kept == 64 and gwn.report.open_surface_voxels > 0
    assert ray.report.kept < 64          # the ray leaves the columns under the hole empty


def test_largest_6_connected_component_is_kept() -> None:
    occ = np.zeros((5, 5, 5), bool)
    occ[0:3, 0:3, 0:3] = True            # 27
    occ[3, 3, 3] = True                  # corner contact only: a hinge, dropped
    occ[4, 0, 0] = True                  # isolated, dropped
    vm = voxelize_occupancy(occ, 2.0)
    r = vm.report
    assert (r.filled, r.kept, r.components, r.dropped_components, r.dropped_voxels) == \
        (29, 27, 3, 2, 2)
    assert r.dropped_volume == pytest.approx(2 * 8.0)


def test_groups_bed_top_band_material() -> None:
    occ = np.zeros((2, 2, 6), bool)
    occ[:, :, :] = True
    mats = np.ones(occ.shape, dtype=int)
    mats[:, :, 3:] = 2
    vm = voxelize_occupancy(occ, 1.0, 0.5, materials=mats, layer_height=0.25,
                            band_height=1.0, top=(1.0, 0.2))
    fem = vm.fem
    names = set(fem.nodes.physical.names())
    assert {"bed", "top_1", "top_0.2", "band_0", "band_1", "band_2", "mat_1",
            "mat_2"} <= names
    coords = {int(n): c for n, c in zip(fem.nodes.ids, fem.nodes.coords)}
    assert {coords[int(n)][2] for n in fem.nodes.select(pg="bed").ids} == {0.0}
    assert {coords[int(n)][2] for n in fem.nodes.select(pg="top_1").ids} == {2.0, 2.5, 3.0}
    assert {coords[int(n)][2] for n in fem.nodes.select(pg="top_0.2").ids} == {2.5, 3.0}
    assert len(fem.elements.select(pg="band_1").ids) == 8   # 2 layers of 2 x 2
    assert len(fem.elements.select(pg="mat_2").ids) == 12
    np.testing.assert_array_equal(np.unique(vm.band_of), [0, 1, 2])


def test_spacing_refusals() -> None:
    occ = np.ones((1, 1, 1), bool)
    with pytest.raises(ValueError, match="whole number of layers"):
        voxelize_occupancy(occ, 1.0, 0.5, layer_height=0.3)
    with pytest.raises(ValueError, match="band_height"):
        voxelize_occupancy(occ, 1.0, 0.5, band_height=0.75)
    with pytest.raises(ValueError, match="bool"):
        voxelize_occupancy(np.ones((1, 1, 1), int), 1.0)
    with pytest.raises(ValueError, match="no voxel centre"):
        voxelize_occupancy(np.zeros((2, 2, 2), bool), 1.0)


def test_weld_merges_and_drops_collapsed() -> None:
    t = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                  [[1, 0, 0], [1 + 1e-6, 0, 0], [0, 1, 0]]], float)
    pts, faces = weld(t)
    assert len(pts) == 3 and faces.shape == (1, 3)


def test_mpm_grid_on_the_voxel_lattice() -> None:
    occ = np.zeros((3, 2, 2), bool)
    occ[1:, :, :] = True
    vm = voxelize_occupancy(occ, 0.5, origin=(1.0, 0.0, 0.0))
    g = vm.mpm_grid(pad=1)
    assert g == {"origin": (1.0, -0.5, -0.5), "h": 0.5, "cells": (4, 4, 4)}
    with pytest.raises(ValueError, match="one cell size"):
        voxelize_occupancy(occ, 0.5, 0.25).mpm_grid()
