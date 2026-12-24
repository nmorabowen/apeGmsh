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
    tag the archive holds, including a 2-D line's, whose vecxz is the
    empty ``(1, 0)``.  Before the fix a 2-D archive left the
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
        kept = {
            int(np.asarray(t["per_element_emitted_tag"][...]).ravel()[0])
            for t in f["/opensees/transforms"].values()}
    assert len(new) == 1 and not new & held, (new, held)
    assert kept == new | held

    with h5_reader.open(str(q)) as m:
        join = {
            k: tuple(np.asarray(v).tolist())
            for k, v in m.element_local_axes_vecxz().items()}
    expected = {35: (0.0, 1.0, 0.0), 40: (0.0, 1.0, 0.0)}
    if ndm == 3:  # a 3-D bridge line carries its vecxz; 2-D carries none
        expected.update({10: (1.0, 0.0, 0.0), 20: (1.0, 0.0, 0.0)})
    assert join == expected


@pytest.mark.parametrize("ndm, ndf, strip", [
    (2, 3, False),  # a 2-D group survives the rewrite (#3244)
    (2, 3, True),   # a 2-D archive as re-written before #3244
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
    assert has_group == (not strip)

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


# ---------------------------------------------------------------------------
# A bridge archive keeps its transforms (#3244)
# ---------------------------------------------------------------------------

JNT_2D = ((0.1, 0.0), (-0.2, 0.05))


def _frame_2d_archive(
    tmp_path: Path, token: str, jnt: "tuple | None",
) -> "tuple[Path, list[str]]":
    """A 2-D bridge archive and the ``geomTransf`` lines of its Tcl deck:
    transform 1 (``token``, ``jnt``) on two elements, transform 2 (Linear)
    on two more.  The two that share ``jnt`` do not meet: the bridge
    refuses unequal end offsets on a member split without source curves."""
    from apeGmsh.opensees import apeSees

    fem = _line_fem([10, 20, 35, 40], {"Cols": [10, 35], "Beams": [20, 40]})
    ops = apeSees(fem)
    ops.model(ndm=2, ndf=3)
    cols = getattr(ops.geomTransf, token)(jnt_offset=jnt)
    beams = ops.geomTransf.Linear()
    for pg, tr in (("Cols", cols), ("Beams", beams)):
        ops.element.elasticBeamColumn(
            pg=pg, transf=tr, A=0.01, E=200e9, Iz=1e-4)
    p = tmp_path / "bridge2d.h5"
    ops.h5(str(p))
    deck = tmp_path / "bridge2d.tcl"
    ops.tcl(str(deck))
    return p, _transf_lines(deck.read_text(encoding="utf-8"))


def _transf_lines(deck: str) -> "list[str]":
    return [ln.strip() for ln in deck.splitlines()
            if ln.strip().startswith("geomTransf")]


def _zone(path: Path, root: str) -> "dict[str, object]":
    """Every attribute and dataset under ``root``: dtype, shape, value."""
    out: dict[str, object] = {}

    def visit(name: str, obj: object) -> None:
        for k, v in obj.attrs.items():
            a = np.asarray(v)
            out[f"{name}@{k}"] = (str(a.dtype), a.shape, a.tolist())
        if isinstance(obj, h5py.Dataset):
            out[name] = (str(obj.dtype), obj.shape, obj[...].tolist())
        else:
            out[f"{name}/"] = sorted(obj)

    with h5py.File(path, "r") as f:
        f[root].visititems(visit)
    return out


@pytest.mark.parametrize("jnt", [None, JNT_2D], ids=["plain", "jntOffset"])
@pytest.mark.parametrize("token", ["Linear", "PDelta", "Corotational"])
def test_2d_bridge_archive_keeps_its_transforms(
    tmp_path: Path, token: str, jnt: "tuple | None",
) -> None:
    """``from_h5`` then ``write`` puts back a 2-D line's group, whose vecxz
    is the empty ``(1, 0)``, dataset by dataset and attribute by attribute,
    and so does a second reload.  Before the fix the rewritten file had no
    transforms while its element rows still named tags 1 and 2."""
    p, src_lines = _frame_2d_archive(tmp_path, token, jnt)
    q, r = tmp_path / "rewrite.h5", tmp_path / "rewrite2.h5"
    ModelData.from_h5(str(p)).write(str(q))
    ModelData.from_h5(str(q)).write(str(r))

    with h5py.File(q, "r") as f:
        zone = f["/opensees/transforms"]
        assert set(zone) == {f"{token}_1", "Linear_2"}
        g = zone[f"{token}_1"]
        assert g.attrs["type"] == token and int(g.attrs["tag"]) == 1
        assert g["per_element_vecxz"].shape == (1, 0)
        if jnt is None:
            assert "jnt_offset" not in g
        else:
            assert g["jnt_offset"][...].tolist() == [[*jnt[0], *jnt[1]]]

    for root in ("/opensees/transforms", "/opensees/element_meta"):
        assert _zone(q, root) == _zone(p, root)
        assert _zone(r, root) == _zone(p, root)

    # The deck replayed from the rewritten file has the source deck's lines.
    from apeGmsh.opensees import OpenSeesModel

    tail = "" if jnt is None else " -jntOffset 0.1 0.0 -0.2 0.05"
    assert src_lines == [f"geomTransf {token} 1{tail}", "geomTransf Linear 2"]
    deck = tmp_path / "replay.tcl"
    OpenSeesModel.from_h5(str(q)).build("tcl", out=str(deck))
    assert sorted(_transf_lines(deck.read_text(encoding="utf-8"))) == sorted(
        src_lines)


def _oriented_archive(tmp_path: Path, ndm: int) -> Path:
    """One ``Linear_1`` transform; ``ndm=2`` from the bridge."""
    if ndm == 2:
        return _frame_2d_archive(tmp_path, "Linear", None)[0]
    fem = _line_fem([10, 20], {"Cols": [10, 20]})
    md = ModelData(fem, ndm=3, ndf=6)
    md.oriented_elements(
        pg="Cols", ele_type="forceBeamColumn", vecxz=(0.0, 1.0, 0.0))
    p = tmp_path / "bridge3d.h5"
    md.write(str(p))
    return p


def _assert_refused(p: Path, match: str) -> None:
    """``from_h5`` refuses ``p`` by name, and the rewrite writes nothing."""
    q = p.with_name("refused.h5")
    before = p.read_bytes()
    with pytest.raises(h5_reader.MalformedH5Error, match=match):
        ModelData.from_h5(str(p)).write(str(q))
    assert not q.exists()
    assert p.read_bytes() == before


@pytest.mark.parametrize("ndm, width", [(3, 0), (3, 1), (3, 2), (2, 1), (2, 2)])
def test_short_vecxz_refuses_by_name(
    tmp_path: Path, ndm: int, width: int,
) -> None:
    """Only a 2-D line may have no vecxz; any other short vector refuses
    by group name.  Before the fix the group was skipped."""
    p = _oriented_archive(tmp_path, ndm)
    with h5py.File(p, "r+") as f:
        g = f["/opensees/transforms/Linear_1"]
        del g["per_element_vecxz"]
        g.create_dataset("per_element_vecxz", data=np.ones((1, width)))
    _assert_refused(
        p, rf"transforms/Linear_1/per_element_vecxz has {width} component.*"
           rf"ndm={ndm}")


@pytest.mark.parametrize("ndm", [2, 3])
@pytest.mark.parametrize(
    "dataset", ["per_element_vecxz", "per_element_emitted_tag"])
def test_transform_group_missing_a_dataset_refuses_by_name(
    tmp_path: Path, ndm: int, dataset: str,
) -> None:
    """The writer puts both datasets in every group, so a group without
    one refuses, even when attr ``tag`` is there: it cannot be carried."""
    p = _oriented_archive(tmp_path, ndm)
    with h5py.File(p, "r+") as f:
        del f[f"/opensees/transforms/Linear_1/{dataset}"]
    _assert_refused(p, f"transforms/Linear_1 has no {dataset}")


def test_transform_group_with_an_empty_tag_refuses_by_name(
    tmp_path: Path,
) -> None:
    p = _oriented_archive(tmp_path, 3)
    with h5py.File(p, "r+") as f:
        g = f["/opensees/transforms/Linear_1"]
        del g["per_element_emitted_tag"]
        g.create_dataset(
            "per_element_emitted_tag", data=np.zeros(0, dtype=np.int64))
    _assert_refused(p, "transforms/Linear_1/per_element_emitted_tag is empty")


def test_archive_without_transforms_round_trips_without_them(
    tmp_path: Path,
) -> None:
    """A 2-D truss archive has no transforms zone, before and after."""
    from apeGmsh.opensees import apeSees

    ops = apeSees(_line_fem([10, 20], {"Bars": [10, 20]}))
    ops.model(ndm=2, ndf=2)
    mat = ops.uniaxialMaterial.ElasticMaterial(E=200e9)
    ops.element.Truss(pg="Bars", A=0.01, material=mat)
    p, q = tmp_path / "truss.h5", tmp_path / "rewrite.h5"
    ops.h5(str(p))
    ModelData.from_h5(str(p)).write(str(q))
    for path in (p, q):
        with h5py.File(path, "r") as f:
            assert "transforms" not in f["/opensees"]
    assert _zone(q, "/opensees/element_meta") == _zone(
        p, "/opensees/element_meta")
