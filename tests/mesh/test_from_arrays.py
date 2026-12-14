"""``FEMData.from_arrays`` (ADR 0139 D1): a gmsh-free FEMData that round-trips and bridges.

Oracles: the snapshot read back from ``to_h5`` has the same ``snapshot_id`` and
groups; ``apeSees`` emits one element per hex and one fix per support node; every
malformed input is refused by name.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from apeGmsh.mesh.FEMData import FEMData


def _block(nx: int = 2):
    """``nx`` x 1 x 1 unit hexes, gmsh node order."""
    xyz = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in range(nx + 1)],
                   dtype=float)

    def nid(i: int, j: int, k: int) -> int:
        return 1 + i + (nx + 1) * j + 2 * (nx + 1) * k

    conn = np.array([[nid(i, 0, 0), nid(i + 1, 0, 0), nid(i + 1, 1, 0), nid(i, 1, 0),
                      nid(i, 0, 1), nid(i + 1, 0, 1), nid(i + 1, 1, 1), nid(i, 1, 1)]
                     for i in range(nx)])
    base = [n for n in range(1, len(xyz) + 1) if xyz[n - 1, 2] == 0.0]
    return xyz, conn, base


def test_groups_materials_and_node_groups() -> None:
    xyz, conn, base = _block()
    fem = FEMData.from_arrays(xyz, {"hex8": conn}, groups={"body": [1, 2]},
                              node_groups={"bed": base}, materials=[7, 9],
                              units="N_mm_s", model_name="blk")
    assert len(fem.nodes.ids) == 12 and len(fem.elements.ids) == 2
    assert sorted(fem.nodes.physical.names()) == ["bed", "body", "mat_7", "mat_9"]
    assert list(fem.elements.select(pg="mat_9").ids) == [2]
    assert sorted(int(n) for n in fem.nodes.select(pg="bed").ids) == base
    assert fem.units == "N_mm_s" and fem.model_name == "blk"


def test_round_trips_through_model_h5(tmp_path: Path) -> None:
    xyz, conn, base = _block(3)
    fem = FEMData.from_arrays(xyz, {"hex8": conn}, node_groups={"bed": base},
                              materials=["pla", "pla", "petg"], units="N_mm_s")
    path = tmp_path / "blk.h5"
    fem.to_h5(str(path))
    back = FEMData.from_h5(str(path))
    assert back.snapshot_id == fem.snapshot_id
    assert sorted(back.nodes.physical.names()) == ["bed", "mat_petg", "mat_pla"]
    np.testing.assert_array_equal(back.nodes.coords, fem.nodes.coords)
    assert back.units == "N_mm_s"


def test_node_ids_and_2d_padding() -> None:
    fem = FEMData.from_arrays([[0, 0], [1, 0], [0, 1]], {"tri3": [[10, 20, 30]]},
                              node_ids=[10, 20, 30])
    assert [int(n) for n in fem.nodes.ids] == [10, 20, 30]
    assert fem.nodes.coords.shape == (3, 3) and not fem.nodes.coords[:, 2].any()


def test_the_bridge_reads_it(tmp_path: Path) -> None:
    from apeGmsh.opensees import apeSees

    xyz, conn, base = _block()
    fem = FEMData.from_arrays(xyz, {"hex8": conn}, node_groups={"bed": base},
                              materials=[1, 1])
    ops = apeSees(fem, _artifacts=False)
    ops.model(ndm=3, ndf=3)
    mat = ops.nDMaterial.ElasticIsotropic(E=3500.0, nu=0.35)
    ops.element.stdBrick(pg="mat_1", material=mat)
    ops.fix(pg="bed", dofs=(1, 1, 1))
    deck = tmp_path / "blk.tcl"
    ops.tcl(str(deck))
    text = deck.read_text(encoding="utf-8")
    assert text.count("element stdBrick") == 2
    assert text.count("\nfix ") == len(base)


@pytest.mark.parametrize("kwargs, match", [
    ({"elements": {"hex9": [[1] * 9]}}, "unknown element type"),
    ({"elements": {"hex8": [[1, 2, 3, 4, 5, 6, 7, 99]]}}, "not nodes"),
    ({"elements": {"hex8": [[1.0] * 8]}}, "integer node ids"),
    ({"groups": {"a": [1], "mat_1": [1]}, "materials": [1, 1]}, "used twice"),
    ({"groups": {"a": [3]}}, "outside 1..2"),
    ({"materials": [1]}, "one label per element"),
    ({"materials": ["a b", "c"]}, "material label"),
    ({"node_groups": {"n": []}}, "empty"),
    ({"node_ids": [1] * 12}, "not unique"),
])
def test_refusals(kwargs: dict, match: str) -> None:
    xyz, conn, _ = _block()
    args = {"elements": {"hex8": conn}}
    args.update(kwargs)
    elements = args.pop("elements")
    with pytest.raises(ValueError, match=match):
        FEMData.from_arrays(xyz, elements, **args)


def test_refuses_non_finite_coordinates() -> None:
    xyz, conn, _ = _block()
    xyz[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        FEMData.from_arrays(xyz, {"hex8": conn})
