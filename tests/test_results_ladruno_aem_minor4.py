"""ADR 0142 Slice 5 — Contract 2 minor-4 Python reader verification suite.

Covers:
* Genuine fork-generated (commit 9b0265edc) minor-4 fixtures under
  ``tests/fixtures/aem/fork_9b0265edc_v1m4/``:
  - 2D RC cantilever with Contract 1 sidecar (``GEOMETRY_SOURCE="contract1"``),
    ``<i4`` Domain node-tag block IDs, ``CRACK_WIDTH``, ``FORCE [N,V,M]``,
    ``STATE_CODE``, ``MODEL/AEM_REBARS`` + ``ON_AEM_REBARS``, ``ACTIVE`` mask.
  - 2D synthesized geometry (``GEOMETRY_SOURCE="synthesized"``) emitting
    :class:`AemSynthesizedGeometryWarning` (Round 14 Y2).
  - 2D transient Mode A with canonical ``RESULTS/ON_DOMAIN/energyBalance``
    compared for parity against frozen Mode-F minor-3 ``aem_2d_v1m3_parity.ladruno``.
  - 3D cantilever with ``FACE_QUADS``, 6-component ``FORCE``, and live block
    deactivation ``ACTIVE = [1,1,1] -> [1,1,0]``.
  - Mixed FE + Mode-A stage with ``results.elements.active()`` (``1 -> 0 -> 1``),
    shared ``int32`` node tags, and ``results.aem`` side-by-side.
* CSR ``RESULTS/ON_AEM_CONTACTS`` (with Round 10 N10 torn-tail clamping) and
  reserved Stage-2 ``RESULTS/ON_DOMAIN/CONVERSIONS`` + ``conversion_loss``.
* Round 14 live SWMR reopen: opening a minor-1 file, upgrading in place to
  minor 4 with a new AEM stage, calling ``res.reopen()``, and discovering the
  new minor version and AEM stage without restarting.
* Contract 2 minor-4 fail-loud refusals (``C2-AEM-DTYPE``, ``C2-AEM-NODETAG``,
  ``C2-AEM-GEOM``, ``C2-AEM-ENERGY``, ``C2-AEM-STATE``, ``C2-AEM-PAIR``,
  ``C2-AEM-MINOR``).
"""
from __future__ import annotations

import warnings
from pathlib import Path

import h5py
import numpy as np
import pytest

from apeGmsh.results import (
    AemBlockSlab,
    AemContactSlab,
    AemConversionLog,
    AemInterfaceSlab,
    AemRebarSlab,
    AemSynthesizedGeometryWarning,
    ElementActiveSlab,
    Results,
)
from apeGmsh.results.readers._ladruno_aem import AemFormatError

_V4_DIR = Path(__file__).resolve().parent / "fixtures" / "aem" / "fork_9b0265edc_v1m4"


def _write_minimal_v4_aem(
    path: Path,
    *,
    minor: int = 4,
    ndm: int = 2,
    id_dtype: str = "<i4",
    geometry_source: str = "contract1",
    include_node_ids: list[int] | None = None,
    include_legacy_energy: bool = False,
    bad_state_mismatch: bool = False,
    include_contacts: bool = False,
    torn_contacts_tail: bool = False,
    include_conversions: bool = False,
    include_half_rebars: bool = False,
    block_active: list[list[int]] | None = None,
) -> Path:
    ndof = 3 if ndm == 2 else 6
    nb, ni, T = 2, 1, 3
    with h5py.File(path, "w") as f:
        info = f.create_group("INFO")
        info.attrs["GENERATOR"] = "Ladruno"
        info.attrs["FORMAT_VERSION"] = np.int32(1)
        info.attrs["FORMAT_MINOR_VERSION"] = np.int32(minor)
        info.attrs["SPATIAL_DIM"] = np.int32(ndm)
        info.attrs["PARTITIONED"] = np.int32(0)

        st = f.create_group("MODEL_STAGE[0]")
        st.attrs["KIND"] = "transient"
        st.attrs["EMPTY_PARTITION"] = np.int32(0)

        mod = st.create_group("MODEL")
        nodes = mod.create_group("NODES")
        n_ids = np.asarray(include_node_ids if include_node_ids is not None else [101, 102], dtype="<i4")
        nodes.create_dataset("ID", data=n_ids)
        nodes.create_dataset("COORDINATES", data=np.zeros((n_ids.size, 3), dtype="<f8"))

        mb = mod.create_group("AEM_BLOCKS")
        mb.attrs["UNIT_LENGTH"] = "m"
        mb.attrs["UNIT_FORCE"] = "N"
        mb.attrs["UNIT_TIME"] = "s"
        mb.attrs["GEOMETRY_SOURCE"] = geometry_source
        mb.create_dataset("ID", data=np.array([101, 102], dtype=id_dtype))
        mb.create_dataset("CENTROID0", data=np.array([[0.25, 0.25], [0.75, 0.25]] if ndm == 2 else [[0.25, 0, 0], [0.75, 0, 0]], dtype="<f8"))
        mb.create_dataset("MASS", data=np.array([10.0, 10.0], dtype="<f8"))
        if ndm == 2:
            mb.create_dataset("INERTIA", data=np.array([2.0, 2.0], dtype="<f8"))
            mb.create_dataset("THICKNESS", data=np.array([0.2, 0.2], dtype="<f8"))
            sq = np.array([[-0.25, -0.25], [0.25, -0.25], [0.25, 0.25], [-0.25, 0.25]], dtype="<f8")
            mb.create_dataset("VERTEX_OFFSETS", data=np.array([0, 4, 8], dtype="<i8"))
            mb.create_dataset("LOCAL_VERTICES", data=np.vstack([sq, sq]))
        else:
            mb.create_dataset("INERTIA", data=np.ones((nb, 3), dtype="<f8"))
            cube = np.zeros((8, 3), dtype="<f8")
            mb.create_dataset("VERTEX_OFFSETS", data=np.array([0, 8, 16], dtype="<i8"))
            mb.create_dataset("LOCAL_VERTICES", data=np.vstack([cube, cube]))

        mi = mod.create_group("AEM_INTERFACES")
        mi.create_dataset("ID", data=np.array([501], dtype=id_dtype))
        mi.create_dataset("BLOCK_PAIRS", data=np.array([[0, 1]], dtype=id_dtype))
        mi.create_dataset("NUM_SPRINGS", data=np.array([4], dtype="<i4"))
        if ndm == 2:
            mi.create_dataset("FACE_SEGMENTS", data=np.array([[0.5, 0.0, 0.5, 0.5]], dtype="<f8"))
        else:
            mi.create_dataset("FACE_QUADS", data=np.zeros((1, 12), dtype="<f8"))

        if include_half_rebars:
            mr = mod.create_group("AEM_REBARS")
            mr.create_dataset("ID", data=np.array([1], dtype="<i4"))
            mr.create_dataset("IFACE_INDEX", data=np.array([0], dtype="<i4"))
            mr.create_dataset("ANCHOR0", data=np.zeros((1, ndm), dtype="<f8"))
            mr.create_dataset("AXIS0", data=np.array([[1.0, 0.0]] if ndm == 2 else [[1.0, 0.0, 0.0]], dtype="<f8"))
            mr.create_dataset("AREA", data=np.array([1e-4], dtype="<f8"))

        res = st.create_group("RESULTS")
        rb = res.create_group("ON_AEM_BLOCKS")
        rb.attrs["PARTITION_REDUCTION"] = "NONE"
        rb.create_dataset("STEP", data=np.array([1, 2, 3], dtype="<i4"))
        rb.create_dataset("TIME", data=np.array([0.1, 0.2, 0.3], dtype="<f8"))
        rb.create_dataset("DISPLACEMENT", data=np.zeros((T, nb, ndof), dtype="<f8"))
        rb.create_dataset("VELOCITY", data=np.zeros((T, nb, ndof), dtype="<f8"))
        act = np.asarray(block_active if block_active is not None else [[1, 1], [1, 1], [1, 0]], dtype="<u1")
        rb.create_dataset("ACTIVE", data=act, chunks=(1, nb), compression="gzip", shuffle=True)
        rb.create_dataset("ACTIVE_CONTACTS", data=np.array([0, 2, 1], dtype="<i4"))
        if include_legacy_energy:
            rb.create_dataset("ENERGY", data=np.zeros((T, 4), dtype="<f8"))

        ri = res.create_group("ON_AEM_INTERFACES")
        ri.attrs["PARTITION_REDUCTION"] = "NONE"
        ri.create_dataset("STEP", data=np.array([1, 2, 3], dtype="<i4"))
        ri.create_dataset("TIME", data=np.array([0.1, 0.2, 0.3], dtype="<f8"))
        ri.create_dataset("DAMAGE", data=np.array([[0.0], [0.5], [1.0]], dtype="<f8"))
        ri.create_dataset("SEPARATED", data=np.array([[0], [0], [1]], dtype="<u1"))
        ri.create_dataset("CRACK_WIDTH", data=np.array([[0.0], [0.001], [0.005]], dtype="<f8"))
        fds = ri.create_dataset("FORCE", data=np.zeros((T, ni, 3 if ndm == 2 else 6), dtype="<f8"))
        fds.attrs["COMPONENTS"] = "N,V,M" if ndm == 2 else "N,V1,V2,T,M1,M2"
        sc_arr = np.array([[0], [1], [2 if bad_state_mismatch else 4]], dtype="<u1")
        ri.create_dataset("STATE_CODE", data=sc_arr)

        if include_contacts:
            rc = res.create_group("ON_AEM_CONTACTS")
            rc.attrs["PARTITION_REDUCTION"] = "NONE"
            rc.create_dataset("STEP", data=np.array([1, 2, 3], dtype="<i4"))
            rc.create_dataset("TIME", data=np.array([0.1, 0.2, 0.3], dtype="<f8"))
            # 0 contacts at step 0, 2 at step 1, 1 at step 2 -> total 3; torn_tail drops row 2
            rc.create_dataset("OFFSETS", data=np.array([0, 0, 2, 3], dtype="<i8"))
            n_rows = 2 if torn_contacts_tail else 3
            rc.create_dataset("POINTS", data=np.ones((n_rows, ndm), dtype="<f8"))
            rc.create_dataset("FORCE", data=np.full((n_rows, ndm), 50.0, dtype="<f8"))
            rc.create_dataset("PAIR_IDS", data=np.array([[101, 102], [102, -1], [101, -1]][:n_rows], dtype="<i4"))

        dom = res.create_group("ON_DOMAIN")
        eb = dom.create_group("energyBalance")
        eb.attrs["COMPONENTS"] = "KE,IE,DW,ULW,RES,ERR,conversion_loss" if include_conversions else "KE,IE,DW,ULW,RES,ERR"
        eb.attrs["PARTITION_REDUCTION"] = "NONE"
        eb.create_dataset("ID", data=np.array([[0]], dtype="<i4"))
        eb.create_dataset("STEP", data=np.array([1, 2, 3], dtype="<i4"))
        eb.create_dataset("TIME", data=np.array([0.1, 0.2, 0.3], dtype="<f8"))
        eb.create_dataset("DATA", data=np.zeros((T, 1, 7 if include_conversions else 6), dtype="<f8"))

        if include_conversions:
            cg = dom.create_group("CONVERSIONS")
            cg.attrs["PARTITION_REDUCTION"] = "NONE"
            cg.create_dataset("EVENT_STEP", data=np.array([2], dtype="<i4"))
            cg.create_dataset("EVENT_TIME", data=np.array([0.2], dtype="<f8"))
            cg.create_dataset("DIRECTION", data=np.array([0], dtype="<u1"))
            cg.create_dataset("FE_OFFSETS", data=np.array([0, 1], dtype="<i8"))
            cg.create_dataset("FE_ELEMENT_IDS", data=np.array([10], dtype="<i4"))
            cg.create_dataset("BLOCK_OFFSETS", data=np.array([0, 2], dtype="<i8"))
            cg.create_dataset("BLOCK_IDS", data=np.array([101, 102], dtype="<i4"))
            cg.create_dataset("IFACE_OFFSETS", data=np.array([0, 1], dtype="<i8"))
            cg.create_dataset("IFACE_IDS", data=np.array([501], dtype="<i4"))
            cg.create_dataset("ENERGY_DELTA", data=np.array([1.25], dtype="<f8"))
    return path


# =====================================================================
# Vendored fork minor-4 fixture tests (commit 9b0265edc)
# =====================================================================

def test_fork_2d_minor4_rc_cantilever() -> None:
    p = _V4_DIR / "aem_2d_v1m4.ladruno"
    assert p.is_file(), f"Missing fork minor-4 fixture: {p}"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with Results.from_ladruno(p) as res:
            assert res.aem.format_minor_version() == 4
            assert res.aem.spatial_dim() == 2
            breg = res.aem.blocks.registry()
            ireg = res.aem.interfaces.registry()
            rreg = res.aem.rebars.registry()

            assert breg.ids.dtype == np.int32
            assert list(breg.ids) == [101, 102, 103, 104]
            assert breg.geometry_source == "contract1"
            assert breg.source_set_id is not None and len(breg.source_set_id) == 36
            assert (breg.unit_length, breg.unit_force, breg.unit_time) == ("m", "N", "s")
            assert ireg.ids.dtype == np.int32
            assert ireg.block_pairs.dtype == np.int32
            assert list(ireg.ids) == [501, 502, 503]
            assert rreg.n_rebars == 6

            # Block ACTIVE mask
            act = res.aem.blocks.get(component="ACTIVE")
            assert isinstance(act, AemBlockSlab)
            assert act.values.dtype == np.uint8
            assert np.all(act.values == 1)

            # D6 interface diagnostics
            assert set(["DAMAGE", "SEPARATED", "CRACK_WIDTH", "FORCE", "STATE_CODE"]) <= set(
                res.aem.interfaces.components()
            )
            cw = res.aem.interfaces.get(component="CRACK_WIDTH", time=-1)
            frc = res.aem.interfaces.get(component="FORCE", time=-1)
            sc = res.aem.interfaces.get(component="STATE_CODE", time=-1)
            assert isinstance(cw, AemInterfaceSlab)
            assert float(cw.values[0, 0]) > 1.0e-3
            assert frc.components == ("N", "V", "M")
            assert frc.values.shape == (1, 3, 3)
            assert list(sc.values[0]) == [1, 1, 0]

            # Rebars: top bar at support interface yields (STATE_CODE == 1)
            assert res.aem.rebars.components() == ["STRAIN", "STRESS", "STATE_CODE"]
            rst = res.aem.rebars.get(component="STATE_CODE", time=-1)
            rsig = res.aem.rebars.get(component="STRESS", time=-1)
            assert isinstance(rst, AemRebarSlab)
            assert int(rst.values[0, 0]) == 1
            assert float(rsig.values[0, 0]) > 4.0e8

            # Contacts & conversions absent -> clean empty slabs
            con = res.aem.contacts.get()
            assert isinstance(con, AemContactSlab)
            assert con.points.shape == (0, 2)
            conv = res.aem.conversions()
            assert isinstance(conv, AemConversionLog)
            assert conv.n_events == 0

        assert not any(issubclass(w.category, AemSynthesizedGeometryWarning) for w in caught)


def test_fork_2d_minor4_synthesized_warns() -> None:
    p = _V4_DIR / "aem_2d_v1m4_synth.ladruno"
    assert p.is_file()
    with pytest.warns(AemSynthesizedGeometryWarning, match="GEOMETRY_SOURCE='synthesized'"):
        with Results.from_ladruno(p) as res:
            breg = res.aem.blocks.registry()
            assert breg.geometry_source == "synthesized"
            assert breg.source_set_id is None


def test_fork_2d_minor4_transient_domain_energy_and_mode_f_parity() -> None:
    pa = _V4_DIR / "aem_2d_v1m4_transient.ladruno"
    pf = _V4_DIR / "aem_2d_v1m3_parity.ladruno"
    assert pa.is_file() and pf.is_file()

    with Results.from_ladruno(pa) as ra, Results.from_ladruno(pf) as rf:
        assert ra.aem.format_minor_version() == 4
        assert rf.aem.format_minor_version() == 3

        edf_a = ra.energy()
        edf_a_direct = ra.aem.energy()
        assert list(edf_a.columns[:6]) == ["KE", "IE", "DW", "ULW", "RES", "ERR"]
        assert list(edf_a_direct.columns[:6]) == ["KE", "IE", "DW", "ULW", "RES", "ERR"]
        assert len(edf_a) == 40

        # Mode A minor 4 (implicit Newmark dt=2.5e-5) vs frozen Mode F minor 3 (explicit Verlet)
        uy_a = float(ra.aem.blocks.get(component="uy", ids=[3], time=-1).item())
        uy_f = float(rf.aem.blocks.get(component="uy", ids=[2], time=-1).item())
        assert uy_a < 0.0 and uy_f < 0.0
        assert abs(uy_a - uy_f) / max(abs(uy_f), 1.0e-12) < 0.03


def test_fork_3d_minor4_with_live_block_deactivation() -> None:
    p = _V4_DIR / "aem_3d_v1m4.ladruno"
    assert p.is_file()

    with Results.from_ladruno(p) as res:
        assert res.aem.format_minor_version() == 4
        assert res.aem.spatial_dim() == 3
        breg = res.aem.blocks.registry()
        ireg = res.aem.interfaces.registry()
        assert list(breg.ids) == [101, 102, 103]
        assert ireg.face_quads is not None and ireg.face_quads.shape == (2, 12)

        frc = res.aem.interfaces.get(component="FORCE", time=2)
        assert frc.components == ("N", "V1", "V2", "T", "M1", "M2")
        assert frc.values.shape == (1, 2, 6)

        act = res.aem.blocks.get(component="ACTIVE")
        expected_act = np.array([[1, 1, 1]] * 4 + [[1, 1, 0]] * 2, dtype=np.uint8)
        np.testing.assert_array_equal(act.values, expected_act)

        # Inactive block 103 is never marked as debris (ADR 0142 A3)
        deb = res.aem.blocks.get(component="is_debris")
        assert not bool(np.any(deb.values[:, 2]))


def test_fork_mixed_fe_aem_and_element_active() -> None:
    p = _V4_DIR / "mixed_fe_aem_v1m4.ladruno"
    assert p.is_file()

    with Results.from_ladruno(p) as res:
        assert res.aem.format_minor_version() == 4
        ea = res.elements.active()
        assert isinstance(ea, ElementActiveSlab)
        assert list(ea.element_ids) == [1, 2]
        np.testing.assert_array_equal(ea.values, np.array([[1, 1], [1, 0], [1, 1]], dtype=np.uint8))

        # Filtered read by element id
        ea2 = res.elements.active(ids=[2], time=1)
        assert ea2.values.shape == (1, 1) and int(ea2.values[0, 0]) == 0

        # AEM and nodal FE both coexist cleanly in the same stage
        breg = res.aem.blocks.registry()
        assert list(breg.ids) == [101, 102]
        ux = res.nodes.get(component="displacement_x", ids=[3], time=-1)
        assert ux.item() > 0.0


# =====================================================================
# CSR Contacts, Stage-2 Conversions, Live 1 -> 4 Reopen, and Refusals
# =====================================================================

def test_minor4_contacts_torn_tail_and_stage2_conversions(tmp_path: Path) -> None:
    p = _write_minimal_v4_aem(
        tmp_path / "con_conv.ladruno",
        include_contacts=True,
        torn_contacts_tail=True,
        include_conversions=True,
    )
    with Results.from_ladruno(p) as res:
        # Round 10 N10: step 2's OFFSETS[3]=3 > len(POINTS)=2 -> committed prefix stops at 2 outputs
        con = res.aem.contacts.get()
        assert con.n_outputs == 2
        pts0, frc0, pids0 = con.output(0)
        assert pts0.shape == (0, 2)
        pts1, frc1, pids1 = con.output(1)
        assert pts1.shape == (2, 2)
        assert np.allclose(frc1, 50.0)
        np.testing.assert_array_equal(pids1, [[101, 102], [102, -1]])

        # Stage-2 reserved CONVERSIONS & conversion_loss column
        conv = res.aem.conversions()
        assert conv.n_events == 1
        ev = conv.event(0)
        assert ev["step"] == 2
        assert list(ev["fe_element_ids"]) == [10]
        assert list(ev["block_ids"]) == [101, 102]
        assert ev["energy_delta"] == pytest.approx(1.25)

        edf = res.energy()
        assert "conversion_loss" in edf.columns

        # Inactive block 102 at step 2 has is_debris == False even though interface 501 is separated
        deb = res.aem.blocks.get(component="is_debris", time=-1)
        np.testing.assert_array_equal(deb.values[0], [True, False])


def test_live_swmr_reopen_minor_1_to_4_upgrade(tmp_path: Path) -> None:
    """Round 14 requirement: open at minor 1, upgrade file in place to minor 4 + AEM, reopen()."""
    p = tmp_path / "live_upgrade.ladruno"
    with h5py.File(p, "w") as f:
        info = f.create_group("INFO")
        info.attrs["GENERATOR"] = "Ladruno"
        info.attrs["FORMAT_VERSION"] = np.int32(1)
        info.attrs["FORMAT_MINOR_VERSION"] = np.int32(1)
        info.attrs["SPATIAL_DIM"] = np.int32(2)
        info.attrs["PARTITIONED"] = np.int32(0)

        st0 = f.create_group("MODEL_STAGE[0]")
        st0.attrs["KIND"] = "static"
        m0 = st0.create_group("MODEL")
        n0 = m0.create_group("NODES")
        n0.create_dataset("ID", data=np.array([1, 2], dtype="<i4"))
        n0.create_dataset("COORDINATES", data=np.array([[0, 0, 0], [1, 0, 0]], dtype="<f8"))
        r0 = st0.create_group("RESULTS")
        on0 = r0.create_group("ON_NODES")
        disp = on0.create_group("DISPLACEMENT")
        disp.attrs["COMPONENTS"] = "Ux,Uy"
        disp.create_dataset("ID", data=np.array([[1], [2]], dtype="<i4"))
        disp.create_dataset("STEP", data=np.array([1], dtype="<i4"))
        disp.create_dataset("TIME", data=np.array([1.0], dtype="<f8"))
        disp.create_dataset("DATA", data=np.zeros((1, 2, 2), dtype="<f8"))

    res = Results.from_ladruno(p)
    try:
        assert res._reader.format_minor_version == 1
        assert res.aem.stages() == []

        # Release handle before in-place writer update (simulating live SWMR writer upgrading INFO -> 4)
        res.close()
        with h5py.File(p, "r+") as f:
            f["INFO"].attrs["FORMAT_MINOR_VERSION"] = np.int32(4)
            st1 = f.create_group("MODEL_STAGE[1]")
            st1.attrs["KIND"] = "static"
            st1.attrs["EMPTY_PARTITION"] = np.int32(0)
            m1 = st1.create_group("MODEL")
            n1 = m1.create_group("NODES")
            n1.create_dataset("ID", data=np.array([1, 2, 101], dtype="<i4"))
            n1.create_dataset("COORDINATES", data=np.zeros((3, 3), dtype="<f8"))
            mb = m1.create_group("AEM_BLOCKS")
            mb.attrs["UNIT_LENGTH"] = "m"
            mb.attrs["UNIT_FORCE"] = "N"
            mb.attrs["UNIT_TIME"] = "s"
            mb.attrs["GEOMETRY_SOURCE"] = "contract1"
            mb.create_dataset("ID", data=np.array([101], dtype="<i4"))
            mb.create_dataset("CENTROID0", data=np.array([[0.5, 0.5]], dtype="<f8"))
            mb.create_dataset("MASS", data=np.array([10.0], dtype="<f8"))
            mb.create_dataset("INERTIA", data=np.array([2.0], dtype="<f8"))
            mb.create_dataset("THICKNESS", data=np.array([0.2], dtype="<f8"))
            mb.create_dataset("VERTEX_OFFSETS", data=np.array([0, 4], dtype="<i8"))
            mb.create_dataset("LOCAL_VERTICES", data=np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]], dtype="<f8"))
            rb = st1.create_group("RESULTS").create_group("ON_AEM_BLOCKS")
            rb.attrs["PARTITION_REDUCTION"] = "NONE"
            rb.create_dataset("STEP", data=np.array([1], dtype="<i4"))
            rb.create_dataset("TIME", data=np.array([1.0], dtype="<f8"))
            rb.create_dataset("DISPLACEMENT", data=np.zeros((1, 1, 3), dtype="<f8"))
            rb.create_dataset("VELOCITY", data=np.zeros((1, 1, 3), dtype="<f8"))
            rb.create_dataset("ACTIVE", data=np.ones((1, 1), dtype="<u1"), chunks=(1, 1), compression="gzip", shuffle=True)

        # Re-open in place: INFO/FORMAT_MINOR_VERSION is re-read -> minor 4 & stage_1 discovered!
        res.reopen()
        assert res._reader.format_minor_version == 4
        assert res.aem.stages() == ["stage_1"]
        assert list(res.aem.blocks.registry(stage="stage_1").ids) == [101]
    finally:
        res.close()


def test_minor4_contract_refusals(tmp_path: Path) -> None:
    # Minor 4 with <i8 IDs refused (C2-AEM-DTYPE)
    p_i8 = _write_minimal_v4_aem(tmp_path / "bad_i8.ladruno", id_dtype="<i8")
    with Results.from_ladruno(p_i8) as res:
        with pytest.raises(AemFormatError, match="C2-AEM-DTYPE"):
            res.aem.blocks.registry()

    # C2-AEM-NODETAG: block ID 102 missing from MODEL/NODES/ID
    p_nt = _write_minimal_v4_aem(tmp_path / "bad_nodetag.ladruno", include_node_ids=[101])
    with Results.from_ladruno(p_nt) as res:
        with pytest.raises(AemFormatError, match="C2-AEM-NODETAG"):
            res.aem.blocks.registry()

    # C2-AEM-GEOM: invalid GEOMETRY_SOURCE
    p_gs = _write_minimal_v4_aem(tmp_path / "bad_geom.ladruno", geometry_source="magic")
    with Results.from_ladruno(p_gs) as res:
        with pytest.raises(AemFormatError, match="C2-AEM-GEOM"):
            res.aem.blocks.registry()

    # C2-AEM-ENERGY: legacy ON_AEM_BLOCKS/ENERGY forbidden on minor 4
    p_en = _write_minimal_v4_aem(tmp_path / "bad_energy.ladruno", include_legacy_energy=True)
    with Results.from_ladruno(p_en) as res:
        with pytest.raises(AemFormatError, match="C2-AEM-ENERGY"):
            res.aem.blocks.registry()

    # C2-AEM-STATE: (STATE_CODE == 4) != (SEPARATED == 1)
    p_st = _write_minimal_v4_aem(tmp_path / "bad_state.ladruno", bad_state_mismatch=True)
    with Results.from_ladruno(p_st) as res:
        with pytest.raises(AemFormatError, match="C2-AEM-STATE"):
            res.aem.blocks.registry()

    # C2-AEM-PAIR: MODEL/AEM_REBARS without RESULTS/ON_AEM_REBARS
    p_hr = _write_minimal_v4_aem(tmp_path / "bad_half_rebar.ladruno", include_half_rebars=True)
    with pytest.raises(AemFormatError, match="C2-AEM-PAIR"):
        Results.from_ladruno(p_hr)

    # C2-AEM-MINOR: ACTIVE dataset on minor 3 refused
    p_m3 = _write_minimal_v4_aem(tmp_path / "bad_m3_active.ladruno", minor=3, id_dtype="<i8")
    with pytest.raises(AemFormatError, match="C2-AEM-MINOR"):
        Results.from_ladruno(p_m3)
