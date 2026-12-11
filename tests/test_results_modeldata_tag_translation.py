"""Results read through a ``ModelData`` archive land on the right rows (#3230).

``ModelData`` (ADR 0018) enriches ``model.h5`` for a hand-written deck
whose element tags equal the broker ``fem_eid``s. A results read through
that archive translates the recorder's ops tags with
``/opensees/element_meta/ids``. Until #3230 those ids were a file-internal
counter shared with the transform tag (transform 1, elements 2, 3, ...),
so the translation was off by one or more: ``ids=[2]`` returned ops
tag 3's row.

Two oracles name the right answer:

* a closed form: the synthetic ``.mpco`` holds ``ops_tag * 100 + step * 10
  + component`` in each row, so ops tag 2, step 0, component 0 reads 200;
* a cross-read: over ``tests/fixtures/results/elasticFrame.mpco`` (deck
  tags 1..11), every read through the archive equals the read of the same
  file through ``Results.from_fem`` on the bare broker, the route whose
  contract is ops tag == ``fem_eid`` with no archive in between.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import h5py
import numpy as np
import pytest

from apeGmsh.mesh._element_types import ElementGroup, make_type_info
from apeGmsh.mesh._group_set import LabelSet, PhysicalGroupSet
from apeGmsh.mesh.FEMData import ElementComposite, FEMData, MeshInfo, NodeComposite
from apeGmsh.opensees import ModelData
from apeGmsh.results import Results
from apeGmsh.results.readers._tag_translation import WarnElementTagPairingMissing
from tests.test_results_tag_translation_filters import _mpco_files

_FRAME = Path(__file__).parent / "fixtures" / "results" / "elasticFrame.mpco"


def _line_fem(nid, xyz, eid, conn, pgs: "dict[str, np.ndarray]") -> FEMData:
    t = make_type_info(code=1, gmsh_name="Line 2", dim=1, order=1, npe=2,
                       count=len(eid))
    pg = {}
    for k, (name, members) in enumerate(pgs.items()):
        nodes = np.unique(conn[np.isin(eid, members)].ravel())
        pg[(1, 100 + k)] = {
            "name": name, "node_ids": nodes,
            "node_coords": xyz[np.searchsorted(nid, nodes)],
            "element_ids": members,
        }
    return FEMData(
        nodes=NodeComposite(node_ids=nid, node_coords=xyz,
                            physical=PhysicalGroupSet(pg), labels=LabelSet({})),
        elements=ElementComposite(
            groups={1: ElementGroup(element_type=t, ids=eid, connectivity=conn)},
            physical=PhysicalGroupSet(pg), labels=LabelSet({})),
        info=MeshInfo(n_nodes=len(nid), n_elems=len(eid), bandwidth=2, types=[t]),
    )


def _four_beam_archive(tmp_path: Path) -> Path:
    """Two PGs, two ``oriented_elements`` calls; deck tags 1..4 == fem ids."""
    nid = np.arange(1, 6, dtype=np.int64)
    xyz = np.c_[np.arange(5.0), np.zeros(5), np.zeros(5)]
    eid = np.arange(1, 5, dtype=np.int64)
    conn = np.c_[nid[:-1], nid[1:]]
    fem = _line_fem(nid, xyz, eid, conn, {"Cols": eid[:2], "Beams": eid[2:]})
    md = ModelData(fem, ndm=3, ndf=6, model_name="frame")
    md.oriented_elements(pg="Cols", ele_type="elasticBeamColumn",
                         vecxz=(0.0, 0.0, 1.0))
    md.oriented_elements(pg="Beams", ele_type="elasticBeamColumn",
                         vecxz=(0.0, 1.0, 0.0))
    out = tmp_path / "frame.h5"
    md.write(str(out))
    return out


def test_archive_ids_are_the_deck_tags(tmp_path: Path) -> None:
    out = _four_beam_archive(tmp_path)
    with h5py.File(out, "r") as f:
        (g,) = f["/opensees/element_meta"].values()
        np.testing.assert_array_equal(g["ids"][...], [1, 2, 3, 4])
        np.testing.assert_array_equal(g["fem_eids"][...], [1, 2, 3, 4])


@pytest.mark.parametrize("recorded", [[1, 2, 3, 4], [2, 3]],
                         ids=["whole-deck", "recorder-region"])
def test_ids_filter_reads_its_own_row(tmp_path: Path, recorded) -> None:
    """``ids=[2]`` reads ops tag 2's row: 2 * 100 + 0 * 10 + 0 = 200."""
    out = _four_beam_archive(tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    (mpco,) = _mpco_files(run, [recorded])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = Results.from_mpco(mpco, model_h5=out)
    try:
        s = r.elements.gauss.get(component="stress_xx", ids=[2])
        assert np.asarray(s.element_index).tolist() == [2]
        assert float(np.asarray(s.values)[0].ravel()[0]) == 200.0
    finally:
        r.close()


def _frame_archive(tmp_path: Path) -> "tuple[Path, FEMData]":
    with h5py.File(_FRAME, "r") as f:
        stage = f[[k for k in f if k.startswith("MODEL_STAGE")][0]]
        nid = np.asarray(stage["MODEL/NODES/ID"][...], dtype=np.int64).ravel()
        xyz = np.asarray(stage["MODEL/NODES/COORDINATES"][...], dtype=np.float64)
        (name,) = list(stage["MODEL/ELEMENTS"])
        el = np.asarray(stage["MODEL/ELEMENTS"][name][...], dtype=np.int64)
    eid, conn = el[:, 0], el[:, 1:3]
    assert eid.tolist() == list(range(1, 12))
    fem = _line_fem(nid, xyz, eid, conn, {"Frame": eid})
    md = ModelData(fem, ndm=3, ndf=6, model_name="frame")
    md.oriented_elements(pg="Frame", ele_type="elasticBeamColumn",
                         vecxz=(0.0, 0.0, 1.0))
    out = tmp_path / "frame.h5"
    md.write(str(out))
    return out, fem


@pytest.mark.parametrize("kw", [{}, {"pg": "Frame"}, {"ids": [2]},
                                {"ids": [7, 2]}],
                         ids=["all", "pg", "ids-2", "ids-7-2"])
def test_frame_reads_through_archive_equal_the_bare_read(
    tmp_path: Path, kw,
) -> None:
    out, fem = _frame_archive(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("error", WarnElementTagPairingMissing)
        r = Results.from_mpco(_FRAME, model_h5=out)
    bare = Results.from_fem(fem, _FRAME, cache_root=tmp_path / "cache")
    try:
        st = r.stage(r.stages[0].name)
        with warnings.catch_warnings():
            warnings.simplefilter("error", WarnElementTagPairingMissing)
            got = st.elements.line_stations.get(component="axial_force", **kw)
        with warnings.catch_warnings():
            # The bare broker carries no tag map by design: its contract
            # is ops tag == fem_eid, which is the oracle here.
            warnings.simplefilter("ignore", WarnElementTagPairingMissing)
            ref = bare.stage(bare.stages[0].name).elements.line_stations.get(
                component="axial_force", **kw)
        assert len(np.asarray(got.element_index)) > 0
        np.testing.assert_array_equal(got.element_index, ref.element_index)
        np.testing.assert_array_equal(got.values, ref.values)
    finally:
        r.close()
        bare.close()
