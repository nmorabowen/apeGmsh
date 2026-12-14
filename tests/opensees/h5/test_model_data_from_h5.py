"""ADR 0018 C4 — ``ModelData.from_h5`` round-trip + enrich.

Acceptance gate from
https://github.com/nmorabowen/apeGmsh/blob/a9f8b670df700dd5b1a9c40f5c7d1f25dd1d400b/architecture/modeldata-enrichment-scope.md §3 C4 (pinned at a9f8b670):

* Round-trip — load → rewrite is fixed-point on the orientation pair
  (INV-9: ``fem_eids ↔ per_element_emitted_tag ↔ args`` row order
  preserved).
* Opaque ``snapshot_id`` carry-through (INV-8 — never recomputed).
* Enrich-in-place — ``from_h5`` then ``oriented_elements`` then
  ``write`` preserves prior records and appends the new ones.
* Optional-child probe uses ``in`` / H5Lexists, not ``Group.get()``
  (INV-15 — the ``project_h5py_optional_child_get_hazard`` pattern).

Uses ``FEMStub`` with ``FEMData.from_h5`` monkey-patched to bypass the
neutral-zone re-load (FEMStub does not produce a broker zone on
disk).  The orientation rehydrate logic is what C4 verifies; the
broker re-load is covered by ``tests/test_femdata_from_h5.py``.
"""
from __future__ import annotations

from pathlib import Path
from typing import cast

import h5py
import numpy as np
import pytest

from apeGmsh.opensees import ModelData
from apeGmsh.opensees.emitter import h5_reader

from tests.fixtures.schema import OPENSEES_CURRENT
from tests.opensees.fixtures.fem_stub import make_two_node_beam


@pytest.fixture()
def stub_fem_h5_loader(monkeypatch):
    """Monkeypatch ``FEMData.from_h5`` to return a fresh FEMStub.

    Sidesteps the neutral-zone re-load that FEMStub cannot satisfy
    (no ``snapshot_id`` attribute → broker writer is skipped on
    ModelData.write → file has no ``/nodes``/``/elements``).
    """
    from apeGmsh.mesh.FEMData import FEMData as _FEMData

    def _loader(cls, path):  # noqa: ANN001
        return make_two_node_beam()
    monkeypatch.setattr(_FEMData, "from_h5", classmethod(_loader))
    return _loader


# ---------------------------------------------------------------------------
# Round-trip fixed-point on the orientation pair (INV-9)
# ---------------------------------------------------------------------------

def test_round_trip_orientation_join_fixed_point(
    tmp_path: Path, stub_fem_h5_loader,
) -> None:
    fem = make_two_node_beam()
    md1 = ModelData(cast("object", fem), ndm=3, ndf=6, model_name="rt")
    md1.oriented_elements(
        pg="Cols", ele_type="forceBeamColumn", vecxz=(1.0, 0.0, 0.0),
    )
    p1 = tmp_path / "before.h5"
    md1.write(str(p1))

    with h5_reader.open(str(p1)) as m:
        join1 = m.element_local_axes_vecxz()

    # Reload and rewrite without changes.
    md2 = ModelData.from_h5(str(p1))
    p2 = tmp_path / "after.h5"
    md2.write(str(p2))

    with h5_reader.open(str(p2)) as m:
        join2 = m.element_local_axes_vecxz()

    assert set(join1.keys()) == set(join2.keys())
    for k in join1:
        np.testing.assert_array_equal(join1[k], join2[k])


def test_round_trip_preserves_two_transforms_row_order(
    tmp_path: Path, stub_fem_h5_loader,
) -> None:
    """INV-9 specifically: appending records in disk-read order keeps
    ``fem_eids`` / ``args`` rows aligned with their transf tags."""
    from tests.opensees.fixtures.fem_stub import (
        _ElementGroupView, _ElementsStub, _NodesStub, FEMStub,
    )
    nodes = _NodesStub(
        ids=[1, 2, 3, 4],
        coords=[(0.0, 0.0, 0.0), (0.0, 0.0, 1.0),
                (1.0, 0.0, 0.0), (1.0, 0.0, 1.0)],
        node_pgs={},
    )
    elements = _ElementsStub(
        elem_pgs={
            "Col_A": _ElementGroupView(ids=(1,), connectivity=((1, 2),)),
            "Col_B": _ElementGroupView(ids=(2,), connectivity=((3, 4),)),
        },
    )
    fem = FEMStub(nodes=nodes, elements=elements)

    # Override the monkeypatched loader for this test to return THIS fem.
    from apeGmsh.mesh.FEMData import FEMData as _FEMData
    _FEMData.from_h5 = classmethod(lambda cls, p: fem)  # type: ignore[attr-defined]

    md1 = ModelData(cast("object", fem), ndm=3, ndf=6)
    md1.oriented_elements(
        pg="Col_A", ele_type="forceBeamColumn", vecxz=(1.0, 0.0, 0.0),
    )
    md1.oriented_elements(
        pg="Col_B", ele_type="forceBeamColumn", vecxz=(0.0, 1.0, 0.0),
    )
    p1 = tmp_path / "two_before.h5"
    md1.write(str(p1))

    md2 = ModelData.from_h5(str(p1))
    p2 = tmp_path / "two_after.h5"
    md2.write(str(p2))

    with h5_reader.open(str(p1)) as m1, h5_reader.open(str(p2)) as m2:
        j1 = m1.element_local_axes_vecxz()
        j2 = m2.element_local_axes_vecxz()

    assert j1.keys() == j2.keys() == {1, 2}
    np.testing.assert_array_equal(j1[1], j2[1])
    np.testing.assert_array_equal(j1[2], j2[2])
    # And the orientations themselves are preserved.
    np.testing.assert_array_equal(j2[1], (1.0, 0.0, 0.0))
    np.testing.assert_array_equal(j2[2], (0.0, 1.0, 0.0))


# ---------------------------------------------------------------------------
# INV-8 — opaque snapshot_id carry-through
# ---------------------------------------------------------------------------

def test_snapshot_id_opaque_carry_through(
    tmp_path: Path, stub_fem_h5_loader,
) -> None:
    fem = make_two_node_beam()
    md1 = ModelData(cast("object", fem), ndm=3, ndf=6)
    md1.oriented_elements(
        pg="Cols", ele_type="forceBeamColumn", vecxz=(1.0, 0.0, 0.0),
    )
    p1 = tmp_path / "snap.h5"
    md1.write(str(p1))

    # Stamp a known snapshot_id directly on the file.  This simulates
    # a file written elsewhere (e.g. ``apeSees(fem).h5()`` with a real
    # FEMData) whose hash must NOT be recomputed by ``ModelData``.
    UNIQUE = "TEST-SNAPSHOT-DEADBEEF-12345"
    with h5py.File(str(p1), "r+") as f:
        f["meta"].attrs["snapshot_id"] = UNIQUE

    md2 = ModelData.from_h5(str(p1))
    assert md2._loaded_snapshot_id == UNIQUE

    p2 = tmp_path / "snap_after.h5"
    md2.write(str(p2))

    with h5py.File(str(p2), "r") as f:
        sid = f["meta"].attrs["snapshot_id"]
        if isinstance(sid, bytes):
            sid = sid.decode("utf-8")
        assert sid == UNIQUE, (
            "INV-8: snapshot_id must be carried opaque through the "
            "round-trip, never recomputed."
        )


# ---------------------------------------------------------------------------
# Enrich-in-place after from_h5
# ---------------------------------------------------------------------------

def test_reorienting_after_from_h5_refuses_by_name(
    tmp_path: Path, stub_fem_h5_loader,
) -> None:
    """Reload + orient the same fem_eid again refuses (#3230): one
    element, one orientation record. This test pinned last-write-wins
    before #3230, which wrote two element_meta rows for one element; with
    ids the deck tags, that is two rows for one ops tag."""
    fem = make_two_node_beam()
    md1 = ModelData(cast("object", fem), ndm=3, ndf=6)
    md1.oriented_elements(
        pg="Cols", ele_type="forceBeamColumn", vecxz=(1.0, 0.0, 0.0),
    )
    p1 = tmp_path / "v1.h5"
    md1.write(str(p1))

    md2 = ModelData.from_h5(str(p1))
    with pytest.raises(ValueError, match="fem_eid 1 already has an element record"):
        md2.oriented_elements(
            pg="Cols", ele_type="forceBeamColumn", vecxz=(0.0, 1.0, 0.0),
        )


def _two_pg_fem():
    from tests.opensees.fixtures.fem_stub import (
        FEMStub,
        _ElementGroupView,
        _ElementsStub,
        _NodesStub,
    )

    return FEMStub(
        nodes=_NodesStub(
            ids=[1, 2, 3, 4],
            coords=[(0.0, 0.0, 0.0), (0.0, 0.0, 1.0),
                    (1.0, 0.0, 0.0), (1.0, 0.0, 1.0)],
            node_pgs={"Base": [1, 3]},
        ),
        elements=_ElementsStub(elem_pgs={
            "Col_A": _ElementGroupView(ids=(1,), connectivity=((1, 2),)),
            "Col_B": _ElementGroupView(ids=(2,), connectivity=((3, 4),)),
        }),
    )


@pytest.fixture()
def two_pg_loader(monkeypatch):
    from apeGmsh.mesh.FEMData import FEMData as _FEMData

    monkeypatch.setattr(
        _FEMData, "from_h5", classmethod(lambda cls, path: _two_pg_fem()))


def _ids_and_transforms(path: Path) -> "tuple[list[int], list[int], list[int]]":
    with h5py.File(path, "r") as f:
        (g,) = f["/opensees/element_meta"].values()
        ids = g["ids"][...].tolist()
        fem_eids = g["fem_eids"][...].tolist()
        ttags = sorted(
            int(np.asarray(t["per_element_emitted_tag"][...]).ravel()[0])
            for t in f["/opensees/transforms"].values())
    return ids, fem_eids, ttags


def test_enrich_after_from_h5_other_pg_takes_fem_ids(
    tmp_path: Path, two_pg_loader,
) -> None:
    """Reload a #3230 archive, orient another PG: ids stay the fem ids,
    the new transform tag does not collide with the loaded one."""
    md1 = ModelData(cast("object", _two_pg_fem()), ndm=3, ndf=6)
    md1.oriented_elements(
        pg="Col_A", ele_type="forceBeamColumn", vecxz=(1.0, 0.0, 0.0),
    )
    p1 = tmp_path / "v1.h5"
    md1.write(str(p1))

    md2 = ModelData.from_h5(str(p1))
    md2.oriented_elements(
        pg="Col_B", ele_type="forceBeamColumn", vecxz=(0.0, 1.0, 0.0),
    )
    p2 = tmp_path / "v2.h5"
    md2.write(str(p2))

    assert _ids_and_transforms(p2) == ([1, 2], [1, 2], [1, 2])
    with h5_reader.open(str(p2)) as m:
        join = m.element_local_axes_vecxz()
    np.testing.assert_array_equal(join[1], (1.0, 0.0, 0.0))
    np.testing.assert_array_equal(join[2], (0.0, 1.0, 0.0))


def _pre_3230_archive(tmp_path: Path) -> Path:
    """Col_A oriented as the writer before #3230 stamped it: one counter
    for both namespaces, so transform 1 and element tag 2 for fem_eid 1."""
    md = ModelData(cast("object", _two_pg_fem()), ndm=3, ndf=6)
    md.oriented_elements(
        pg="Col_A", ele_type="forceBeamColumn", vecxz=(1.0, 0.0, 0.0),
    )
    p = tmp_path / "old.h5"
    md.write(str(p))
    with h5py.File(p, "r+") as f:
        (g,) = f["/opensees/element_meta"].values()
        g["ids"][...] = [2]
    assert _ids_and_transforms(p) == ([2], [1], [1])
    return p


def test_pre_3230_archive_reloads_and_rewrites_verbatim(
    tmp_path: Path, two_pg_loader,
) -> None:
    """An archive written before #3230 reloads, and a re-write carries its
    file-internal ids verbatim: it does not stamp fem ids, because
    ``from_h5`` also loads bridge archives whose tags are not fem ids."""
    md = ModelData.from_h5(str(_pre_3230_archive(tmp_path)))
    p2 = tmp_path / "rewrite.h5"
    md.write(str(p2))
    assert _ids_and_transforms(p2) == ([2], [1], [1])
    with h5_reader.open(str(p2)) as m:
        join = m.element_local_axes_vecxz()
    np.testing.assert_array_equal(join[1], (1.0, 0.0, 0.0))


def test_pre_3230_archive_enrich_onto_a_held_tag_refuses_by_name(
    tmp_path: Path, two_pg_loader,
) -> None:
    """Orienting fem_eid 2 (deck tag 2) on an archive whose fem_eid 1 holds
    tag 2 would write two rows for ops tag 2: refused, naming both."""
    md = ModelData.from_h5(str(_pre_3230_archive(tmp_path)))
    with pytest.raises(
        ValueError,
        match="element tag 2 .* held by the forceBeamColumn record of fem_eid 1",
    ):
        md.oriented_elements(
            pg="Col_B", ele_type="forceBeamColumn", vecxz=(0.0, 1.0, 0.0),
        )


# ---------------------------------------------------------------------------
# INV-15 — optional-child probe behaviour
# ---------------------------------------------------------------------------

def test_from_h5_tolerates_missing_opensees_zone(
    tmp_path: Path, stub_fem_h5_loader,
) -> None:
    """A bridge-only file with no ``/opensees`` zone at all must load
    cleanly (returns a ModelData with no orientation records)."""
    # Write a file that has /meta but no /opensees children at all.
    p = tmp_path / "meta_only.h5"
    with h5py.File(str(p), "w") as f:
        meta = f.create_group("meta")
        meta.attrs["schema_version"] = OPENSEES_CURRENT
        meta.attrs["ndm"] = 3
        meta.attrs["ndf"] = 6
        meta.attrs["model_name"] = "meta_only"
        meta.attrs["snapshot_id"] = ""

    md = ModelData.from_h5(str(p))
    assert md._em._transforms == []
    assert md._em._elements == []


# ---------------------------------------------------------------------------
# Enriching a bridge archive (review of #3237, F1)
# ---------------------------------------------------------------------------

def _line_fem(eids: "list[int]", pgs: "dict[str, list[int]]"):
    """A real FEMData: one Line-2 chain with element ids ``eids``."""
    from apeGmsh.mesh._element_types import ElementGroup, make_type_info
    from apeGmsh.mesh._group_set import LabelSet, PhysicalGroupSet
    from apeGmsh.mesh.FEMData import (
        ElementComposite, FEMData, MeshInfo, NodeComposite,
    )

    eid = np.asarray(eids, dtype=np.int64)
    n = len(eid)
    nid = np.arange(1, n + 2, dtype=np.int64)
    xyz = np.c_[np.arange(n + 1.0), np.zeros(n + 1), np.zeros(n + 1)]
    conn = np.c_[nid[:-1], nid[1:]]
    t = make_type_info(
        code=1, gmsh_name="Line 2", dim=1, order=1, npe=2, count=n)
    pg = {}
    for k, (name, members) in enumerate(pgs.items()):
        m = np.asarray(members, dtype=np.int64)
        nodes = np.unique(conn[np.isin(eid, m)].ravel())
        pg[(1, 100 + k)] = {
            "name": name, "node_ids": nodes,
            "node_coords": xyz[np.searchsorted(nid, nodes)],
            "element_ids": m,
        }
    return FEMData(
        nodes=NodeComposite(
            node_ids=nid, node_coords=xyz,
            physical=PhysicalGroupSet(pg), labels=LabelSet({})),
        elements=ElementComposite(
            groups={1: ElementGroup(element_type=t, ids=eid, connectivity=conn)},
            physical=PhysicalGroupSet(pg), labels=LabelSet({})),
        info=MeshInfo(n_nodes=len(nid), n_elems=n, bandwidth=2, types=[t]),
    )


@pytest.mark.parametrize("ndm, ndf", [(2, 3), (3, 6)])
def test_enrich_bridge_archive_orients_only_the_new_elements(
    tmp_path: Path, ndm: int, ndf: int,
) -> None:
    """``ModelData.from_h5`` of a bridge archive, then ``oriented_elements``
    on another PG: the new transform tag stays clear of every transform
    tag the archive holds, including a 2-D line's, whose ``(1, 0)`` vecxz
    ModelData does not carry.  Before the fix a 2-D archive left the
    counter at 0, the new transform took tag 1, and the join oriented the
    bridge's elements 10 and 20 with the new vector."""
    from apeGmsh.opensees import apeSees

    fem = _line_fem([10, 20, 35, 40], {"Cols": [10, 20], "Beams": [35, 40]})
    ops = apeSees(fem)
    ops.model(ndm=ndm, ndf=ndf)
    if ndm == 3:
        tr = ops.geomTransf.Linear(vecxz=(1.0, 0.0, 0.0))
        ops.element.elasticBeamColumn(
            pg="Cols", transf=tr, A=0.01, E=200e9, Iz=1e-4, Iy=1e-4,
            G=80e9, J=1e-4)
    else:
        tr = ops.geomTransf.Linear()
        ops.element.elasticBeamColumn(
            pg="Cols", transf=tr, A=0.01, E=200e9, Iz=1e-4)
    p = tmp_path / "bridge.h5"
    ops.h5(str(p))
    with h5py.File(p, "r") as f:
        held = {
            int(np.asarray(t["per_element_emitted_tag"][...]).ravel()[0])
            for t in f["/opensees/transforms"].values()}

    md = ModelData.from_h5(str(p))
    md.oriented_elements(
        pg="Beams", ele_type="elasticBeamColumn", vecxz=(0.0, 1.0, 0.0))
    q = tmp_path / "enriched.h5"
    md.write(str(q))

    with h5py.File(q, "r") as f:
        new = {
            int(np.asarray(t["per_element_emitted_tag"][...]).ravel()[0])
            for t in f["/opensees/transforms"].values()
            if np.asarray(t["per_element_vecxz"][...]).ravel().tolist()
            == [0.0, 1.0, 0.0]}
    assert len(new) == 1 and not new & held, (new, held)

    with h5_reader.open(str(q)) as m:
        join = {
            k: tuple(np.asarray(v).tolist())
            for k, v in m.element_local_axes_vecxz().items()}
    expected = {35: (0.0, 1.0, 0.0), 40: (0.0, 1.0, 0.0)}
    if ndm == 3:  # a 3-D bridge line carries its vecxz; 2-D carries none
        expected.update({10: (1.0, 0.0, 0.0), 20: (1.0, 0.0, 0.0)})
    assert join == expected


@pytest.mark.parametrize("ndm, ndf, strip", [
    (2, 3, False),  # ModelData.write drops a 2-D line's group (#3244)
    (3, 6, False),  # a 3-D group survives the rewrite
    (3, 6, True),   # a 3-D archive with its transforms zone removed
])
def test_enrich_laundered_bridge_archive_keeps_clear_of_row_transf_tags(
    tmp_path: Path, ndm: int, ndf: int, strip: bool,
) -> None:
    """Bridge archive -> ``from_h5`` -> ``write`` -> ``from_h5`` ->
    ``oriented_elements``: the bridge rows still hold transform tag 1 in
    their transf slot even when the rewrite carries no transform group
    for it, so the new transform must not take tag 1.  Before the fix
    the reload counter was 0, the new transform was ``Linear_1``, and the
    join oriented the bridge's elements 10 and 20 with the new vector
    (review of #3237, round 2)."""
    from apeGmsh.opensees import apeSees
    from apeGmsh.opensees._element_capabilities import (
        _ELEM_REGISTRY, _transf_arg_tail_index,
    )

    fem = _line_fem([10, 20, 35, 40], {"Cols": [10, 20], "Beams": [35, 40]})
    ops = apeSees(fem)
    ops.model(ndm=ndm, ndf=ndf)
    if ndm == 3:
        tr = ops.geomTransf.Linear(vecxz=(1.0, 0.0, 0.0))
        ops.element.elasticBeamColumn(
            pg="Cols", transf=tr, A=0.01, E=200e9, Iz=1e-4, Iy=1e-4,
            G=80e9, J=1e-4)
    else:
        tr = ops.geomTransf.Linear()
        ops.element.elasticBeamColumn(
            pg="Cols", transf=tr, A=0.01, E=200e9, Iz=1e-4)
    p = tmp_path / "bridge.h5"
    ops.h5(str(p))

    q = tmp_path / "rewritten.h5"
    ModelData.from_h5(str(p)).write(str(q))
    idx = _transf_arg_tail_index("elasticBeamColumn", ndm, _ELEM_REGISTRY)
    assert idx is not None
    with h5py.File(q, "r+") as f:
        if strip:
            del f["/opensees/transforms"]
        rows = f["/opensees/element_meta/elasticBeamColumn"]
        held = {int(v) for v in np.asarray(rows["args"][...])[:, idx]}
        has_group = "transforms" in f["/opensees"]
    assert held == {1}
    assert has_group == (ndm == 3 and not strip)

    md = ModelData.from_h5(str(q))
    md.oriented_elements(
        pg="Beams", ele_type="elasticBeamColumn", vecxz=(0.0, 1.0, 0.0))
    r = tmp_path / "enriched.h5"
    md.write(str(r))

    with h5py.File(r, "r") as f:
        rows = f["/opensees/element_meta/elasticBeamColumn"]
        by_eid = dict(zip(
            (int(e) for e in rows["fem_eids"][...]),
            (int(v) for v in np.asarray(rows["args"][...])[:, idx])))
    assert by_eid[10] == by_eid[20] == 1
    assert by_eid[35] == by_eid[40] and by_eid[35] not in held, by_eid

    with h5_reader.open(str(r)) as m:
        join = {
            k: tuple(np.asarray(v).tolist())
            for k, v in m.element_local_axes_vecxz().items()}
    expected = {35: (0.0, 1.0, 0.0), 40: (0.0, 1.0, 0.0)}
    if ndm == 3 and not strip:
        expected.update({10: (1.0, 0.0, 0.0), 20: (1.0, 0.0, 0.0)})
    assert join == expected


def test_from_h5_transform_tag_from_attr_alone_and_tagless_refuses(
    tmp_path: Path, two_pg_loader,
) -> None:
    """A transform group's attr ``tag`` alone still moves the counter; a
    group with no tag at all refuses by name instead of being skipped."""
    md1 = ModelData(cast("object", _two_pg_fem()), ndm=3, ndf=6)
    md1.oriented_elements(
        pg="Col_A", ele_type="forceBeamColumn", vecxz=(1.0, 0.0, 0.0),
    )
    p = tmp_path / "v1.h5"
    md1.write(str(p))
    with h5py.File(p, "r+") as f:
        (t,) = f["/opensees/transforms"].values()
        del t["per_element_emitted_tag"]
        t.attrs["tag"] = 7
        name = t.name.rsplit("/", 1)[-1]
    assert ModelData.from_h5(str(p))._em._orientation_tag_counter == 7

    with h5py.File(p, "r+") as f:
        del f["/opensees/transforms"][name].attrs["tag"]
    with pytest.raises(ValueError, match=f"transforms/{name} carries no tag"):
        ModelData.from_h5(str(p))
