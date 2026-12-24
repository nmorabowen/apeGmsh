"""The geometry-node contract of ``model.h5`` (opensees 2.41.0).

A load-only ``LadrunoMembrane(pg=...)`` slab has interior grid points that
the deck never declares. ``/opensees/nodes_ndf`` lists exactly the nodes the
deck declares, and ``/opensees/geometry_nodes`` lists the others with the
rigid diaphragm whose plane holds each, so a reader can place them instead
of reporting them unrecorded (the viewer side: apeGmshViewer
``test/deform/geometryNodes.test.ts``).
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import h5py
import numpy as np

from apeGmsh.opensees import OpenSeesModel
from apeGmsh.opensees._internal.compose import geometry_node_diaphragms
from tests.fixtures.schema import OPENSEES_CURRENT
from tests.opensees.fixtures.slab_floor import (
    MASTER,
    SLAB_BOUNDARY,
    SLAB_INTERIOR,
    slab_floor_fem,
    slab_floor_ops,
)


def _write(ops, path: Path) -> tuple[Path, set[int]]:
    """Write ``model.h5`` and the Tcl deck; return the h5 path and the deck's node tags."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        ops.h5(str(path))
        tcl = ops.tcl(str(path.with_suffix(".tcl")))
    text = Path(path.with_suffix(".tcl")).read_text() if tcl is None else tcl
    deck = {int(m.group(1)) for m in re.finditer(r"^node (\d+) ", text, re.M)}
    return path, deck


def test_nodes_ndf_lists_exactly_the_declared_nodes(tmp_path: Path) -> None:
    path, deck = _write(slab_floor_ops(), tmp_path / "slab.h5")
    with h5py.File(path, "r") as f:
        assert f["meta"].attrs["opensees_schema_version"] == OPENSEES_CURRENT
        tags = f["opensees/nodes_ndf/tags"][:].tolist()
        all_nodes = set(f["nodes/ids"][:].tolist())
    assert set(tags) == deck
    assert deck == all_nodes - set(SLAB_INTERIOR)


def test_geometry_nodes_name_the_interior_and_its_diaphragm(tmp_path: Path) -> None:
    path, _ = _write(slab_floor_ops(), tmp_path / "slab.h5")
    with h5py.File(path, "r") as f:
        g = f["opensees/geometry_nodes"]
        assert g["tags"][:].tolist() == list(SLAB_INTERIOR)
        assert g["diaphragm"][:].tolist() == [0] * len(SLAB_INTERIOR)
        d = g["diaphragms"]
        assert d["master"][:].tolist() == [MASTER]
        assert d["perp_dirn"][:].tolist() == [3]
        assert d["nodes_ptr"][:].tolist() == [0, 1 + len(SLAB_BOUNDARY)]
        assert d["nodes"][:].tolist() == [MASTER, *SLAB_BOUNDARY]


def test_without_a_diaphragm_no_row_is_held(tmp_path: Path) -> None:
    path, _ = _write(slab_floor_ops(slab_floor_fem(diaphragm=False)), tmp_path / "slab.h5")
    with h5py.File(path, "r") as f:
        g = f["opensees/geometry_nodes"]
        assert g["tags"][:].tolist() == list(SLAB_INTERIOR)
        assert g["diaphragm"][:].tolist() == [-1] * len(SLAB_INTERIOR)
        assert "diaphragms" not in g


def test_a_model_whose_deck_declares_every_node_writes_no_group(tmp_path: Path) -> None:
    """Without a pg= membrane every mesh node is declared: no group, nodes_ndf as before."""
    from apeGmsh.opensees import apeSees

    fem = slab_floor_fem(diaphragm=False)
    ops = apeSees(fem)
    ops.model(ndm=3, ndf=6)
    t = ops.geomTransf.Linear(vecxz=(1.0, 0.0, 0.0))
    ops.element.elasticBeamColumn(pg="Cols", transf=t, A=0.1, E=30e9, Iz=1e-3, Iy=1e-3, G=12e9, J=1e-4)
    path, _ = _write(ops, tmp_path / "frame.h5")
    with h5py.File(path, "r") as f:
        assert "geometry_nodes" not in f["opensees"]
        assert len(f["opensees/nodes_ndf/tags"]) == len(f["nodes/ids"])


def test_off_plane_and_outside_points_are_not_held() -> None:
    """The plane is the master's, and the point must lie inside the diaphragm's extent."""
    fem = slab_floor_fem()
    tags, row, diaphragms = geometry_node_diaphragms(fem, frozenset(SLAB_INTERIOR) | {21})
    held = dict(zip(tags, row))
    assert [held[t] for t in SLAB_INTERIOR] == [0, 0, 0, 0]
    assert held[21] == -1  # a column base, three units below the floor
    assert diaphragms == [(MASTER, 3, [MASTER, *SLAB_BOUNDARY])]


def test_round_trip_keeps_the_contract_and_the_hash(tmp_path: Path) -> None:
    path, _ = _write(slab_floor_ops(), tmp_path / "slab.h5")
    again = tmp_path / "again.h5"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        OpenSeesModel.from_h5(path).to_h5(again)
    with h5py.File(path, "r") as a, h5py.File(again, "r") as b:
        for name in ("nodes_ndf/tags", "nodes_ndf/ndf", "geometry_nodes/tags", "geometry_nodes/diaphragm",
                     "geometry_nodes/diaphragms/nodes"):
            assert np.array_equal(a["opensees/" + name][:], b["opensees/" + name][:]), name
        assert a["meta/lineage"].attrs["model_hash"] == b["meta/lineage"].attrs["model_hash"]


def test_geometry_nodes_are_hash_excluded(tmp_path: Path) -> None:
    """The group is derived; dropping it leaves ``model_hash`` alone."""
    from apeGmsh.opensees._internal.lineage import compute_model_hash

    path, _ = _write(slab_floor_ops(), tmp_path / "slab.h5")
    with h5py.File(path, "a") as f:
        fem_hash = f["meta/lineage"].attrs["fem_hash"]
        before = compute_model_hash(fem_hash, f["opensees"])
        del f["opensees/geometry_nodes"]
        assert compute_model_hash(fem_hash, f["opensees"]) == before
