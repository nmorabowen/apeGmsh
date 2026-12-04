"""A partitioned read returns the serial read's order, not rank order.

The multi-part stitch reads each partition in turn. Before the fix its
element-level slabs came back grouped by rank (rank 0's elements, then
rank 1's), so a ``get(ids=...)`` on a partitioned run returned a column
order that a serial run of the same model does not: a caller indexing
``.values`` against the ids it asked for read one pile's force as its
neighbour's, while every total still matched.

The readers' contract (single file and stitched alike): ``.values`` is
aligned with the slab's own ``node_ids`` / ``element_ids`` /
``element_index``, which come back in file order (ascending id), never
in the order of the requested ``ids=`` list. These tests pin the
stitched order to the serial one.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest

from apeGmsh.results import Results
from apeGmsh.results._slabs import (
    ElementSlab,
    FiberSlab,
    GaussSlab,
    LayerSlab,
    LineStationSlab,
    SpringSlab,
)
from apeGmsh.results.readers._mpco import MPCOGaussDimensionMixed
from apeGmsh.results.readers._mpco_multi import (
    _concat_element_slabs,
    _concat_fiber_slabs,
    _concat_gauss_slabs,
    _concat_layer_slabs,
    _concat_line_station_slabs,
    _concat_spring_slabs,
)
from tests.conftest import _stub_model_h5_path
from tests.test_results_mpco_multi_mock import _create_partition

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "ladruno"
T = 2
SOURCES = ["run.part-0", "run.part-1"]


def _rows(eids, per):
    """Per-row element index: each element owns ``per`` rows."""
    return np.repeat(np.asarray(eids, dtype=np.int64), per)


def _row_values(element_index, sub):
    """Values that name their row: ``1000 * eid + sub``, per time step."""
    v = 1000.0 * element_index + sub
    return np.stack([v + 0.5 * k for k in range(T)])


# Rank 0 holds the high ids, rank 1 the low ones: the raw concatenation
# is then [30, 40, 10, 20], not ascending.
RANK_EIDS = ([30, 40], [10, 20])


# =====================================================================
# The stitch helpers, one per slab family
# =====================================================================

def test_element_slab_sorted_by_id() -> None:
    slabs = []
    for eids in RANK_EIDS:
        e = np.asarray(eids, dtype=np.int64)
        vals = np.stack([
            np.stack([1000.0 * e + c for c in range(3)], axis=1) + k
            for k in range(T)
        ])
        slabs.append(ElementSlab(
            component="c", values=vals, element_ids=e,
            time=np.arange(T, dtype=float),
        ))
    out = _concat_element_slabs(slabs, "c", SOURCES)
    assert out.element_ids.tolist() == [10, 20, 30, 40]
    for j, eid in enumerate(out.element_ids):
        np.testing.assert_array_equal(
            out.values[0, j], 1000.0 * eid + np.arange(3),
        )


def test_gauss_slab_sorted_rows_stay_with_element() -> None:
    slabs = []
    for eids in RANK_EIDS:
        ei = _rows(eids, 2)
        sub = np.tile([0, 1], len(eids))
        slabs.append(GaussSlab(
            component="c", values=_row_values(ei, sub), element_index=ei,
            natural_coords=np.column_stack([sub, sub, sub]).astype(float),
            local_axes_quaternion=None, time=np.arange(T, dtype=float),
        ))
    out = _concat_gauss_slabs(
        slabs, "c", SOURCES, reader=".mpco",
        mixed_error=MPCOGaussDimensionMixed,
    )
    assert out.element_index.tolist() == [10, 10, 20, 20, 30, 30, 40, 40]
    sub = out.natural_coords[:, 0]
    np.testing.assert_array_equal(sub, [0, 1] * 4)
    np.testing.assert_array_equal(
        out.values, _row_values(out.element_index, sub),
    )


def test_line_station_slab_sorted() -> None:
    slabs = []
    for eids in RANK_EIDS:
        ei = _rows(eids, 3)
        sub = np.tile([0, 1, 2], len(eids))
        quats = np.column_stack([ei, sub, sub, sub]).astype(float)
        slabs.append(LineStationSlab(
            component="c", values=_row_values(ei, sub), element_index=ei,
            station_natural_coord=sub.astype(float),
            time=np.arange(T, dtype=float), local_axes_quaternion=quats,
        ))
    out = _concat_line_station_slabs(slabs, "c", SOURCES)
    assert out.element_index.tolist() == [
        e for e in (10, 20, 30, 40) for _ in range(3)
    ]
    np.testing.assert_array_equal(out.station_natural_coord, [0, 1, 2] * 4)
    np.testing.assert_array_equal(
        out.local_axes_quaternion[:, 0], out.element_index,
    )
    np.testing.assert_array_equal(
        out.values,
        _row_values(out.element_index, out.station_natural_coord),
    )


def test_fiber_slab_sorted() -> None:
    slabs = []
    for eids in RANK_EIDS:
        ei = _rows(eids, 2)
        sub = np.tile([0, 1], len(eids))
        slabs.append(FiberSlab(
            component="c", values=_row_values(ei, sub), element_index=ei,
            gp_index=sub.copy(), y=ei + 0.1 * sub, z=-ei.astype(float),
            area=sub + 1.0, material_tag=ei * 10,
            time=np.arange(T, dtype=float),
            station_natural_coord=sub.astype(float),
        ))
    out = _concat_fiber_slabs(slabs, "c", SOURCES)
    ei = out.element_index
    assert ei.tolist() == [10, 10, 20, 20, 30, 30, 40, 40]
    np.testing.assert_array_equal(out.gp_index, [0, 1] * 4)
    np.testing.assert_array_equal(out.y, ei + 0.1 * out.gp_index)
    np.testing.assert_array_equal(out.z, -ei)
    np.testing.assert_array_equal(out.area, out.gp_index + 1.0)
    np.testing.assert_array_equal(out.material_tag, ei * 10)
    np.testing.assert_array_equal(out.station_natural_coord, out.gp_index)
    np.testing.assert_array_equal(
        out.values, _row_values(ei, out.gp_index),
    )


def test_layer_slab_sorted() -> None:
    slabs = []
    for eids in RANK_EIDS:
        ei = _rows(eids, 2)
        sub = np.tile([0, 1], len(eids))
        slabs.append(LayerSlab(
            component="c", values=_row_values(ei, sub), element_index=ei,
            gp_index=sub.copy(), layer_index=sub + 5,
            sub_gp_index=sub + 7, thickness=ei + 0.25 * sub,
            local_axes_quaternion=np.column_stack(
                [ei, sub, sub, sub]).astype(float),
            time=np.arange(T, dtype=float),
        ))
    out = _concat_layer_slabs(slabs, "c", SOURCES)
    ei = out.element_index
    assert ei.tolist() == [10, 10, 20, 20, 30, 30, 40, 40]
    np.testing.assert_array_equal(out.layer_index, out.gp_index + 5)
    np.testing.assert_array_equal(out.sub_gp_index, out.gp_index + 7)
    np.testing.assert_array_equal(out.thickness, ei + 0.25 * out.gp_index)
    np.testing.assert_array_equal(out.local_axes_quaternion[:, 0], ei)
    np.testing.assert_array_equal(
        out.values, _row_values(ei, out.gp_index),
    )


def test_spring_slab_sorted() -> None:
    slabs = []
    for eids in RANK_EIDS:
        ei = np.asarray(eids, dtype=np.int64)
        slabs.append(SpringSlab(
            component="c", values=_row_values(ei, 0), element_index=ei,
            time=np.arange(T, dtype=float),
        ))
    out = _concat_spring_slabs(slabs, "c", SOURCES)
    assert out.element_index.tolist() == [10, 20, 30, 40]
    np.testing.assert_array_equal(
        out.values, _row_values(out.element_index, 0),
    )


def test_element_in_two_partitions_still_refused() -> None:
    from apeGmsh.results.readers._mpco_refusals import (
        MPCOElementInTwoBuckets,
    )
    slabs = [
        SpringSlab(component="c", values=np.zeros((T, 1)),
                   element_index=np.array([5]),
                   time=np.arange(T, dtype=float))
        for _ in range(2)
    ]
    with pytest.raises(MPCOElementInTwoBuckets):
        _concat_spring_slabs(slabs, "c", SOURCES)


# =====================================================================
# End to end: partitioned .ladruno vs the serial file
# =====================================================================

@pytest.fixture
def truss_parts_high_rank_first(tmp_path: Path) -> Path:
    """The committed 2-part truss2d set with the ranks swapped: rank 0
    now owns element 2 (nodes 2, 3) and rank 1 owns element 1 (nodes
    1, 2), so the rank-grouped order is [2, 1]."""
    for src_pid, dst_pid in ((1, 0), (0, 1)):
        dst = tmp_path / f"truss2d.part-{dst_pid}.ladruno"
        shutil.copy(FIXTURES / f"truss2d.part-{src_pid}.ladruno", dst)
        with h5py.File(dst, "r+") as f:
            f["INFO"].attrs["PARTITION_ID"] = np.int32(dst_pid)
    return tmp_path / "truss2d.part-0.ladruno"


@pytest.mark.parametrize("ids", [[2, 1], [1, 2], None])
def test_ladruno_partitioned_elements_match_serial(
    truss_parts_high_rank_first: Path, ids,
) -> None:
    serial = Results.from_ladruno(FIXTURES / "truss2d.ladruno")
    multi = Results.from_ladruno(truss_parts_high_rank_first)
    comp = serial.elements.available_components()[0]
    s = serial.elements.get(ids=ids, component=comp)
    m = multi.elements.get(ids=ids, component=comp)
    assert s.element_ids.tolist() == [1, 2]
    np.testing.assert_array_equal(m.element_ids, s.element_ids)
    np.testing.assert_array_equal(m.values, s.values)


@pytest.mark.parametrize("ids", [[3, 1, 2], [2, 3], None])
def test_ladruno_partitioned_nodes_match_serial(
    truss_parts_high_rank_first: Path, ids,
) -> None:
    serial = Results.from_ladruno(FIXTURES / "truss2d.ladruno")
    multi = Results.from_ladruno(truss_parts_high_rank_first)
    for comp in ("displacement_x", "displacement_y"):
        s = serial.nodes.get(ids=ids, component=comp)
        m = multi.nodes.get(ids=ids, component=comp)
        np.testing.assert_array_equal(m.node_ids, s.node_ids)
        np.testing.assert_array_equal(m.values, s.values)


# =====================================================================
# End to end: partitioned .mpco (synthetic) vs a serial file
# =====================================================================

def _disp(k, nid):
    return [k * 100 + nid, 0.0, 0.0]


def _stress(k, eid):
    return [k + eid + ax * 0.001 for ax in range(6)]


@pytest.fixture
def mpco_serial_and_parts(tmp_path: Path) -> "tuple[Path, Path]":
    """Four tets: rank 0 owns 30 and 40, rank 1 owns 10 and 20; node 4
    is on the interface. The serial file holds all four."""
    conn = {10: [1, 2, 3, 4], 20: [2, 3, 4, 1], 30: [4, 5, 6, 7],
            40: [5, 6, 7, 4]}
    coords = {n: [float(n), 0.0, 0.0] for n in range(1, 8)}

    def write(path, nodes, eids):
        _create_partition(
            path,
            node_ids=np.asarray(nodes, dtype=np.int64),
            coords=np.array([coords[n] for n in nodes]),
            element_ids=np.asarray(eids, dtype=np.int64),
            element_connectivity=np.array([conn[e] for e in eids]),
            n_steps=3, dt=0.1,
            disp_value_fn=_disp, stress_value_fn=_stress,
        )

    serial = tmp_path / "Serial.mpco"
    write(serial, [1, 2, 3, 4, 5, 6, 7], [10, 20, 30, 40])
    write(tmp_path / "Run.part-0.mpco", [4, 5, 6, 7], [30, 40])
    write(tmp_path / "Run.part-1.mpco", [1, 2, 3, 4], [10, 20])
    return serial, tmp_path / "Run.part-0.mpco"


@pytest.mark.parametrize("ids", [[40, 10, 30], [30, 20], None])
def test_mpco_partitioned_gauss_matches_serial(
    mpco_serial_and_parts, ids,
) -> None:
    serial_path, part0 = mpco_serial_and_parts
    serial = Results.from_mpco(str(serial_path),
                               model_h5=_stub_model_h5_path())
    multi = Results.from_mpco(str(part0), model_h5=_stub_model_h5_path())
    try:
        s = serial.elements.gauss.get(ids=ids, component="stress_xx")
        m = multi.elements.gauss.get(ids=ids, component="stress_xx")
        assert s.element_index.tolist() == sorted(s.element_index.tolist())
        np.testing.assert_array_equal(m.element_index, s.element_index)
        np.testing.assert_array_equal(m.values, s.values)
    finally:
        serial._reader.close()
        multi._reader.close()


@pytest.mark.parametrize("ids", [[7, 1, 4], None])
def test_mpco_partitioned_nodes_match_serial(
    mpco_serial_and_parts, ids,
) -> None:
    serial_path, part0 = mpco_serial_and_parts
    serial = Results.from_mpco(str(serial_path),
                               model_h5=_stub_model_h5_path())
    multi = Results.from_mpco(str(part0), model_h5=_stub_model_h5_path())
    try:
        s = serial.nodes.get(ids=ids, component="displacement_x")
        m = multi.nodes.get(ids=ids, component="displacement_x")
        np.testing.assert_array_equal(m.node_ids, s.node_ids)
        np.testing.assert_array_equal(m.values, s.values)
    finally:
        serial._reader.close()
        multi._reader.close()
