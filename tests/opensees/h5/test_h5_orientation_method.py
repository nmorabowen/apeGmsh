"""ADR 0018 C2 — ``H5Emitter.add_oriented_elements`` round-trip.

Verifies that records appended by the schema-owning declarative writer
method are recovered by ``h5_reader.element_local_axes_vecxz()`` with
the correct ``{fem_eid: vecxz}`` mapping, and that the fail-loud guards
(ADR 0018 INV-6/7/9) raise at inject time.

This is the C2 acceptance test from
https://github.com/nmorabowen/apeGmsh/blob/a9f8b670df700dd5b1a9c40f5c7d1f25dd1d400b/architecture/modeldata-enrichment-scope.md §3 C2 (pinned at a9f8b670).
"""
from __future__ import annotations

import h5py
import numpy as np
import pytest

from apeGmsh.opensees.emitter import h5_reader
from apeGmsh.opensees.emitter.h5 import H5Emitter


def _write_minimal(emitter: H5Emitter, path) -> None:
    """Drive bridge-only ``/meta`` + ``/opensees/...`` into ``path``.

    No broker neutral zone is needed for the orientation join — the
    reader's ``element_local_axes_vecxz`` reads only the two
    ``/opensees/...`` groups (see h5_reader.py:309-363).
    """
    with h5py.File(path, "w") as f:
        emitter._write_meta(f)
        emitter.write_opensees_into(f)


# ---------------------------------------------------------------------------
# Round-trip: writer → reader recovers {fem_eid: vecxz}
# ---------------------------------------------------------------------------

def test_round_trip_force_beam_column(tmp_path) -> None:
    em = H5Emitter(model_name="t", snapshot_id="snap")
    em.model(ndm=3, ndf=6)
    em.add_oriented_elements(
        type_token="forceBeamColumn",
        vecxz=(0.0, 1.0, 0.0),
        elements=[(101, (1, 2)), (102, (2, 3))],
        ndm=3,
    )
    p = tmp_path / "m.h5"
    _write_minimal(em, p)

    with h5_reader.open(str(p)) as mdl:
        join = mdl.element_local_axes_vecxz()

    assert set(join.keys()) == {101, 102}
    for eid in (101, 102):
        np.testing.assert_array_equal(join[eid], (0.0, 1.0, 0.0))


def test_round_trip_two_transforms_distinct_vecxz(tmp_path) -> None:
    em = H5Emitter(model_name="t", snapshot_id="snap")
    em.model(ndm=3, ndf=6)
    em.add_oriented_elements(
        type_token="forceBeamColumn",
        vecxz=(0.0, 0.0, 1.0),
        elements=[(10, (1, 2))],
        ndm=3,
    )
    em.add_oriented_elements(
        type_token="forceBeamColumn",
        vecxz=(0.0, 1.0, 0.0),
        elements=[(20, (3, 4))],
        ndm=3,
    )
    p = tmp_path / "m.h5"
    _write_minimal(em, p)

    with h5_reader.open(str(p)) as mdl:
        join = mdl.element_local_axes_vecxz()

    assert set(join.keys()) == {10, 20}
    np.testing.assert_array_equal(join[10], (0.0, 0.0, 1.0))
    np.testing.assert_array_equal(join[20], (0.0, 1.0, 0.0))


def test_round_trip_elastic_beam_column_3d(tmp_path) -> None:
    """elasticBeamColumn lives in `_ELEM_REGISTRY` — exercises the
    slot-via-registry path, not the `_FORCE_DISP_BEAMS` short-circuit."""
    em = H5Emitter(model_name="t", snapshot_id="snap")
    em.model(ndm=3, ndf=6)
    em.add_oriented_elements(
        type_token="elasticBeamColumn",
        vecxz=(0.0, 0.0, 1.0),
        elements=[(7, (1, 2))],
        ndm=3,
    )
    p = tmp_path / "m.h5"
    _write_minimal(em, p)

    with h5_reader.open(str(p)) as mdl:
        join = mdl.element_local_axes_vecxz()

    assert set(join.keys()) == {7}
    np.testing.assert_array_equal(join[7], (0.0, 0.0, 1.0))


def test_round_trip_elastic_beam_column_2d(tmp_path) -> None:
    """ndm=2 selects ``slots_2d``, which has a different transf slot
    index than the 3D variant — verifies the writer honors ``ndm``."""
    em = H5Emitter(model_name="t", snapshot_id="snap")
    em.model(ndm=2, ndf=3)
    em.add_oriented_elements(
        type_token="elasticBeamColumn",
        vecxz=(0.0, 0.0, 1.0),
        elements=[(99, (1, 2))],
        ndm=2,
    )
    p = tmp_path / "m.h5"
    _write_minimal(em, p)

    with h5_reader.open(str(p)) as mdl:
        join = mdl.element_local_axes_vecxz()

    assert set(join.keys()) == {99}
    np.testing.assert_array_equal(join[99], (0.0, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Fail-loud guards (ADR 0018 INV-6 / INV-7 / INV-9)
# ---------------------------------------------------------------------------

def test_raises_on_unknown_type_token() -> None:
    em = H5Emitter(model_name="t", snapshot_id="")
    em.model(ndm=3, ndf=6)
    with pytest.raises(ValueError, match="no transf slot"):
        em.add_oriented_elements(
            type_token="not_a_real_element",
            vecxz=(0.0, 0.0, 1.0),
            elements=[(1, (1, 2))],
            ndm=3,
        )


def test_raises_on_non_beam_type_token() -> None:
    """A registry entry with ``needs_transf=False`` must be rejected."""
    em = H5Emitter(model_name="t", snapshot_id="")
    em.model(ndm=3, ndf=6)
    with pytest.raises(ValueError, match="no transf slot"):
        em.add_oriented_elements(
            type_token="FourNodeTetrahedron",
            vecxz=(0.0, 0.0, 1.0),
            elements=[(1, (1, 2, 3, 4))],
            ndm=3,
        )


def test_raises_on_bad_ndm() -> None:
    em = H5Emitter(model_name="t", snapshot_id="")
    em.model(ndm=3, ndf=6)
    with pytest.raises(ValueError, match="ndm must be 2 or 3"):
        em.add_oriented_elements(
            type_token="forceBeamColumn",
            vecxz=(0.0, 0.0, 1.0),
            elements=[(1, (1, 2))],
            ndm=4,
        )


def test_raises_on_bad_vecxz_length() -> None:
    em = H5Emitter(model_name="t", snapshot_id="")
    em.model(ndm=3, ndf=6)
    with pytest.raises(ValueError, match="3 components"):
        em.add_oriented_elements(
            type_token="forceBeamColumn",
            vecxz=(0.0, 0.0),  # type: ignore[arg-type]
            elements=[(1, (1, 2))],
            ndm=3,
        )


@pytest.mark.parametrize("bad_eid", [0, -1, -42])
def test_raises_on_non_positive_fem_eid(bad_eid: int) -> None:
    em = H5Emitter(model_name="t", snapshot_id="")
    em.model(ndm=3, ndf=6)
    with pytest.raises(ValueError, match="fem_eid must be > 0"):
        em.add_oriented_elements(
            type_token="forceBeamColumn",
            vecxz=(0.0, 0.0, 1.0),
            elements=[(bad_eid, (1, 2))],
            ndm=3,
        )


# ---------------------------------------------------------------------------
# #3230 — element tags are the deck tags; transform tags their own namespace
# ---------------------------------------------------------------------------

def test_element_tags_are_fem_eids_transform_tags_separate(tmp_path) -> None:
    """``element_meta/ids`` equal ``fem_eids`` (ADR 0018 tag == fem_eid);
    the transform counter numbers transforms only, so two calls take
    transform tags 1 and 2 whatever the element ids are."""
    em = H5Emitter(model_name="t", snapshot_id="snap")
    em.model(ndm=3, ndf=6)
    em.add_oriented_elements(
        type_token="forceBeamColumn", vecxz=(0.0, 0.0, 1.0),
        elements=[(101, (1, 2)), (102, (2, 3))], ndm=3,
    )
    em.add_oriented_elements(
        type_token="forceBeamColumn", vecxz=(0.0, 1.0, 0.0),
        elements=[(7, (3, 4))], ndm=3,
    )
    assert [r.tag for r in em._elements] == [101, 102, 7]
    assert [r.fem_eid for r in em._elements] == [101, 102, 7]
    assert [t.tag for t in em._transforms] == [1, 2]
    p = tmp_path / "m.h5"
    _write_minimal(em, p)
    with h5py.File(p, "r") as f:
        (g,) = f["/opensees/element_meta"].values()
        np.testing.assert_array_equal(g["ids"][...], [101, 102, 7])
        np.testing.assert_array_equal(g["fem_eids"][...], [101, 102, 7])
    with h5_reader.open(str(p)) as mdl:
        join = mdl.element_local_axes_vecxz()
    np.testing.assert_array_equal(join[101], (0.0, 0.0, 1.0))
    np.testing.assert_array_equal(join[7], (0.0, 1.0, 0.0))


def test_raises_on_fem_eid_oriented_twice() -> None:
    em = H5Emitter(model_name="t", snapshot_id="")
    em.model(ndm=3, ndf=6)
    em.add_oriented_elements(
        type_token="forceBeamColumn", vecxz=(0.0, 0.0, 1.0),
        elements=[(5, (1, 2))], ndm=3,
    )
    with pytest.raises(ValueError, match="fem_eid 5 already has an element record"):
        em.add_oriented_elements(
            type_token="forceBeamColumn", vecxz=(0.0, 1.0, 0.0),
            elements=[(5, (1, 2))], ndm=3,
        )
    # Refused before any record was appended: still one transform.
    assert len(em._transforms) == 1 and len(em._elements) == 1


def test_raises_on_fem_eid_listed_twice_in_one_call() -> None:
    em = H5Emitter(model_name="t", snapshot_id="")
    em.model(ndm=3, ndf=6)
    with pytest.raises(ValueError, match="fem_eid 3 already has an element record"):
        em.add_oriented_elements(
            type_token="forceBeamColumn", vecxz=(0.0, 0.0, 1.0),
            elements=[(3, (1, 2)), (3, (1, 2))], ndm=3,
        )
    assert em._transforms == [] and em._elements == []


def test_raises_when_another_record_holds_the_tag() -> None:
    """A record already holding tag 4 for another element (an archive
    ModelData wrote before #3230, or a bridge archive) refuses by name."""
    from apeGmsh.opensees._internal.typed_records import ElementRecord

    em = H5Emitter(model_name="t", snapshot_id="")
    em.model(ndm=3, ndf=6)
    em._elements.append(ElementRecord(
        type_token="forceBeamColumn", tag=4, args=(1.0,),
        connectivity=(), fem_eid=3,
    ))
    em._element_ranks.append(-1)
    with pytest.raises(
        ValueError,
        match="element tag 4 .* held by the forceBeamColumn record of fem_eid 3",
    ):
        em.add_oriented_elements(
            type_token="forceBeamColumn", vecxz=(0.0, 0.0, 1.0),
            elements=[(4, (1, 2))], ndm=3,
        )


def test_refusals_see_records_appended_between_calls() -> None:
    """The refusal index is kept across calls, reading only new records:
    a record appended after the first call (as ``ModelData.from_h5`` or a
    bridge ``element()`` does) still refuses the second call."""
    from apeGmsh.opensees._internal.typed_records import ElementRecord

    em = H5Emitter(model_name="t", snapshot_id="")
    em.model(ndm=3, ndf=6)
    em.add_oriented_elements(
        type_token="forceBeamColumn", vecxz=(0.0, 0.0, 1.0),
        elements=[(1, (1, 2))], ndm=3,
    )
    em._elements.append(ElementRecord(
        type_token="elasticBeamColumn", tag=7, args=(1.0,),
        connectivity=(), fem_eid=9,
    ))
    em._element_ranks.append(-1)
    with pytest.raises(
        ValueError,
        match="element tag 7 .* held by the elasticBeamColumn record of fem_eid 9",
    ):
        em.add_oriented_elements(
            type_token="forceBeamColumn", vecxz=(0.0, 1.0, 0.0),
            elements=[(7, (2, 3))], ndm=3,
        )
    with pytest.raises(ValueError, match="fem_eid 9 already has"):
        em.add_oriented_elements(
            type_token="forceBeamColumn", vecxz=(0.0, 1.0, 0.0),
            elements=[(9, (2, 3))], ndm=3,
        )
    with pytest.raises(ValueError, match="fem_eid 1 already has"):
        em.add_oriented_elements(
            type_token="forceBeamColumn", vecxz=(0.0, 1.0, 0.0),
            elements=[(1, (2, 3))], ndm=3,
        )
