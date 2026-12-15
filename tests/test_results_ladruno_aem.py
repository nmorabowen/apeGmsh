"""ADR 0142 Slice 2 — unified ``Results.from_ladruno`` AEM Python reader tests.

Covers:
* Fork-generated 2D and 3D ``.ladruno`` (``FORMAT_MINOR_VERSION = 3``) fixtures
  under ``tests/fixtures/aem/fork_<sha>/`` (verified by ``ladruno_format.validate``).
* Pure-AEM opening through ``Results.from_ladruno(path)`` without ``model_h5=``.
* ``results.aem`` composite: ``stages()``, ``spatial_dim()``, ``blocks.registry()``,
  ``blocks.get(...)``, ``interfaces.registry()``, ``interfaces.get(...)``,
  ``deformed_vertices(step)``, ``debris_counts()``, ``active_contacts()``, ``energy()``.
* ``AemBlockSlab`` and ``AemInterfaceSlab`` ``.output(k)`` and ``.item()`` contracts.
* Exact 3D Rodrigues ``R = exp([Log(R)]_x)`` vertex reconstruction and spatial rigid-body
  ``KE`` (never linearly interpolating ``Log(R)``).
* ``is_debris`` detached-debris rule (requires >= 1 touching interface and all separated;
  isolated blocks are never vacuously marked as debris).
* ``Results.energy()`` minor-3 column mapping onto ``KE/IE/DW/ULW/RES/ERR`` (including
  Round 7 N1 ``removed_energy`` note and refusal when ``ENERGY_BALANCE`` is absent).
* Fail-loud contract refusals: minor < 3 (``C2-AEM-MINOR``), half-groups (``C2-AEM-PAIR``),
  part files (``C2-AEM-PART``), float ``time=``, node/element reads on pure-AEM stages,
  and non-Ladruno / ``to_units`` views.
"""
from __future__ import annotations

import math
from pathlib import Path

import h5py
import numpy as np
import pytest

from apeGmsh.results import AemBlockSlab, AemInterfaceSlab, ResultLevel, Results
from apeGmsh.results.readers._ladruno_aem import AemFormatError, rodrigues_matrices

_FIXTURES_ROOT = Path(__file__).resolve().parent / "fixtures" / "aem"


def _find_fork_fixture_dir() -> Path:
    dirs = sorted(
        p for p in _FIXTURES_ROOT.glob("fork_*")
        if p.is_dir() and (p / "aem_2d_v1m3.ladruno").is_file()
    )
    assert dirs, f"No vendored minor-3 fork AEM fixture dir under {_FIXTURES_ROOT}"
    return dirs[-1]


def _write_synthetic_aem_ladruno(
    path: Path,
    *,
    ndm: int = 2,
    minor: int = 3,
    partitioned: int = 0,
    include_interfaces: bool = True,
    include_on_interfaces: bool = True,
    include_on_blocks: bool = True,
    include_energy_balance: bool = True,
    removed_energy: float = 0.0,
    include_isolated_block: bool = False,
    block_ids: list[int] | None = None,
    extra_uncommitted_time_row: bool = False,
) -> Path:
    """Create a minimal Contract-2 minor-3 AEM ``.ladruno`` for edge/refusal tests."""
    ndof = 3 if ndm == 2 else 6
    nb = 3 if include_isolated_block else 2
    T = 3
    ids_arr = (
        np.asarray(block_ids, dtype="<i8")
        if block_ids is not None
        else np.arange(nb, dtype="<i8")
    )

    with h5py.File(path, "w") as f:
        info = f.create_group("INFO")
        info.attrs["GENERATOR"] = "Ladruno"
        info.attrs["FORMAT_VERSION"] = np.int32(1)
        info.attrs["FORMAT_MINOR_VERSION"] = np.int32(minor)
        info.attrs["SPATIAL_DIM"] = np.int32(ndm)
        info.attrs["PARTITIONED"] = np.int32(partitioned)

        st = f.create_group("MODEL_STAGE[0]")
        st.attrs["KIND"] = "transient"
        st.attrs["EMPTY_PARTITION"] = np.int32(1)

        mod = st.create_group("MODEL")
        nodes = mod.create_group("NODES")
        nodes.create_dataset("ID", data=np.empty((0,), dtype="<i8"))
        nodes.create_dataset("COORDINATES", data=np.empty((0, 3), dtype="<f8"))

        mb = mod.create_group("AEM_BLOCKS")
        mb.create_dataset("ID", data=ids_arr)
        c0 = np.zeros((nb, ndm), dtype="<f8")
        c0[1, 0] = 0.4
        if nb == 3:
            c0[2, 0] = 2.0
        mb.create_dataset("CENTROID0", data=c0)
        mb.create_dataset("MASS", data=np.full((nb,), 10.0, dtype="<f8"))
        if ndm == 2:
            mb.create_dataset("INERTIA", data=np.full((nb,), 2.0, dtype="<f8"))
            mb.create_dataset("THICKNESS", data=np.full((nb,), 0.3, dtype="<f8"))
            sq = np.array([[-0.2, -0.2], [0.2, -0.2], [0.2, 0.2], [-0.2, 0.2]], dtype="<f8")
            verts = np.vstack([sq] * nb)
            voffs = np.arange(0, 4 * nb + 1, 4, dtype="<i8")
        else:
            # Anisotropic principal inertia so R @ w and R^T @ w yield distinct KE.
            mb.create_dataset("INERTIA", data=np.tile(np.array([[10.0, 100.0, 500.0]]), (nb, 1)))
            cube = np.array(
                [
                    [-0.2, -0.2, -0.2], [0.2, -0.2, -0.2],
                    [0.2, 0.2, -0.2], [-0.2, 0.2, -0.2],
                    [-0.2, -0.2, 0.2], [0.2, -0.2, 0.2],
                    [0.2, 0.2, 0.2], [-0.2, 0.2, 0.2],
                ],
                dtype="<f8",
            )
            verts = np.vstack([cube] * nb)
            voffs = np.arange(0, 8 * nb + 1, 8, dtype="<i8")
        mb.create_dataset("FIXED_DOFS", data=np.zeros((nb, ndof), dtype="u1"))
        mb.create_dataset("VERTEX_OFFSETS", data=voffs)
        mb.create_dataset("LOCAL_VERTICES", data=verts)

        if include_interfaces:
            mi = mod.create_group("AEM_INTERFACES")
            mi.create_dataset("ID", data=np.array([0], dtype="<i8"))
            mi.create_dataset("BLOCK_PAIRS", data=np.array([[0, 1]], dtype="<i8"))
            mi.create_dataset("NUM_SPRINGS", data=np.array([4], dtype="<i4"))
            if ndm == 2:
                mi.create_dataset("FACE_SEGMENTS", data=np.array([[0.2, -0.2, 0.2, 0.2]], dtype="<f8"))
            else:
                mi.create_dataset("FACE_QUADS", data=np.zeros((1, 12), dtype="<f8"))

        res = st.create_group("RESULTS")
        if include_on_blocks:
            rb = res.create_group("ON_AEM_BLOCKS")
            rb.attrs["PARTITION_REDUCTION"] = "NONE"
            step_data = np.array([10, 20, 30, 40] if extra_uncommitted_time_row else [10, 20, 30], dtype="<i4")
            time_data = np.array([0.1, 0.2, 0.3, 0.4] if extra_uncommitted_time_row else [0.1, 0.2, 0.3], dtype="<f8")
            rb.create_dataset("STEP", data=step_data)
            rb.create_dataset("TIME", data=time_data)
            disp = np.zeros((T, nb, ndof), dtype="<f8")
            vel = np.zeros((T, nb, ndof), dtype="<f8")
            if ndm == 2:
                disp[:, 1, 0] = [0.01, 0.02, 0.03]
                disp[:, 1, 2] = [0.0, math.pi / 4.0, math.pi / 2.0]
                vel[:, 1, 0] = [1.0, 2.0, 3.0]
                vel[:, 1, 2] = [0.0, 1.0, 2.0]
            else:
                # 30 deg rotation around Z + spatial omega = (1, 1, 0) on an
                # anisotropic block (I = [10, 100, 500]): R^T @ omega vs R @ omega
                # differ by ~78 J, catching any transposed-rotation bug (A2).
                disp[2, 1, 0] = 0.05
                disp[2, 1, 5] = math.pi / 6.0
                vel[2, 1, 0] = 2.0
                vel[2, 1, 3] = 1.0
                vel[2, 1, 4] = 1.0
            rb.create_dataset("DISPLACEMENT", data=disp)
            rb.create_dataset("VELOCITY", data=vel)
            # ENERGY: kinetic, internal, gravityWork, contactWork
            e4 = np.array(
                [
                    [10.0, 5.0, 20.0, 2.0],
                    [12.0, 6.0, 25.0, 3.0],
                    [15.0, 8.0, 30.0, 4.0],
                ],
                dtype="<f8",
            )
            rb.create_dataset("ENERGY", data=e4)
            rb.create_dataset("ACTIVE_CONTACTS", data=np.array([0, 1, 2], dtype="<i4"))
            if include_energy_balance:
                # residual = (ke - ke0) + internal + contactWork + dampingWork + removedEnergy - gravityWork
                ke0 = 2.0
                dw = np.array([1.0, 1.5, 2.0], dtype="<f8")
                rem = np.array([0.0, removed_energy, removed_energy], dtype="<f8")
                residual = (e4[:, 0] - ke0) + e4[:, 1] + e4[:, 3] + dw + rem - e4[:, 2]
                eb = np.column_stack([dw, rem, np.full(T, ke0), residual])
                rb.create_dataset("ENERGY_BALANCE", data=eb)

        if include_on_interfaces:
            ri = res.create_group("ON_AEM_INTERFACES")
            ri.attrs["PARTITION_REDUCTION"] = "NONE"
            ri.create_dataset("STEP", data=np.array([10, 20, 30], dtype="<i4"))
            ri.create_dataset("TIME", data=np.array([0.1, 0.2, 0.3], dtype="<f8"))
            ri.create_dataset("DAMAGE", data=np.array([[0.0], [0.5], [1.0]], dtype="<f8"))
            ri.create_dataset("SEPARATED", data=np.array([[0], [0], [1]], dtype="u1"))

    return path


# =====================================================================
# Vendored fork-generated 2D & 3D fixture verification
# =====================================================================

def test_vendored_fork_2d_aem_fixture() -> None:
    fdir = _find_fork_fixture_dir()
    p2d = fdir / "aem_2d_v1m3.ladruno"
    assert p2d.is_file(), f"Missing 2D fork fixture: {p2d}"

    with Results.from_ladruno(p2d) as res:
        assert res.aem.stages() == ["stage_0"]
        assert res.aem.spatial_dim() == 2
        breg = res.aem.blocks.registry()
        ireg = res.aem.interfaces.registry()
        assert breg.n_blocks >= 2
        assert breg.thickness is not None and breg.thickness.shape == (breg.n_blocks,)
        assert ireg.n_interfaces >= 1
        assert ireg.face_segments is not None

        u_mag = res.aem.blocks.get(component="|u|")
        assert isinstance(u_mag, AemBlockSlab)
        assert u_mag.n_outputs >= 2
        assert u_mag.values.shape == (u_mag.n_outputs, breg.n_blocks)
        ids_last, vals_last = u_mag.output(-1)
        np.testing.assert_array_equal(ids_last, breg.ids)
        assert vals_last.shape == (breg.n_blocks,)

        # Single-block, single-output .item()
        one = res.aem.blocks.get(component="uy", ids=[int(breg.ids[-1])], time=-1)
        assert isinstance(one.item(), float)
        with pytest.raises(ValueError, match="single value"):
            u_mag.item()

        # Interface damage & separation slabs (A3: verify fork's own separation & debris)
        dmg = res.aem.interfaces.get(component="DAMAGE")
        sep_all = res.aem.interfaces.get(component="SEPARATED")
        sep = res.aem.interfaces.get(component="SEPARATED", time=-1)
        assert isinstance(dmg, AemInterfaceSlab)
        assert isinstance(sep, AemInterfaceSlab)
        assert not hasattr(AemInterfaceSlab, "dense")
        assert np.all((dmg.values >= 0.0) & (dmg.values <= 1.0))
        one_dmg = res.aem.interfaces.get(component="DAMAGE", ids=[int(ireg.ids[0])], time=-1)
        assert isinstance(one_dmg.item(), float)
        with pytest.raises(ValueError, match="AemInterfaceSlab.item"):
            dmg.item()
        expected_sep_2d = np.array([[0, 0]] * 7 + [[1, 1]] * 4, dtype=np.uint8)
        np.testing.assert_array_equal(sep_all.values, expected_sep_2d)

        # Exact deformed vertices, debris counts, and ground contact counts
        verts = res.aem.deformed_vertices(-1)
        assert len(verts) == breg.n_blocks
        assert all(v.ndim == 2 and v.shape[1] == 2 for v in verts)
        debris = res.aem.debris_counts()
        np.testing.assert_array_equal(debris, [0] * 7 + [3] * 4)
        contacts = res.aem.active_contacts()
        assert int(contacts[-1]) > 0

        # Canonical Results.energy() closes on this non-removing 2D run, and
        # sum(block KE) matches fork-recorded ENERGY[:, 0] to machine precision (A3).
        edf = res.energy()
        for col in ("KE", "IE", "DW", "ULW", "RES", "ERR", "contact_work", "removed_energy", "initial_ke"):
            assert col in edf.columns
        assert len(edf) == u_mag.n_outputs
        assert float(np.max(np.abs(edf["ERR"].to_numpy()))) < 0.01
        ke_2d = res.aem.blocks.get(component="KE")
        np.testing.assert_allclose(
            np.sum(ke_2d.values, axis=1), edf["KE"].to_numpy(), rtol=1e-12, atol=1e-12,
        )

        # ResultLevel enum exposure via reader
        assert "DISPLACEMENT" in res._reader.available_components("stage_0", ResultLevel.AEM_BLOCKS)
        assert "DAMAGE" in res._reader.available_components("stage_0", ResultLevel.AEM_INTERFACES)

        # Node read on pure-AEM stage fails loud by name
        with pytest.raises(ValueError, match="AEM blocks/interfaces only"):
            res.nodes.get(component="displacement_x")


def test_vendored_fork_3d_aem_fixture() -> None:
    fdir = _find_fork_fixture_dir()
    p3d = fdir / "aem_3d_v1m3.ladruno"
    assert p3d.is_file(), f"Missing 3D fork fixture: {p3d}"

    with Results.from_ladruno(p3d) as res:
        assert res.aem.stages() == ["stage_0"]
        assert res.aem.spatial_dim() == 3
        breg = res.aem.blocks.registry()
        ireg = res.aem.interfaces.registry()
        assert breg.n_blocks >= 2
        assert breg.thickness is None
        assert breg.inertia.shape == (breg.n_blocks, 3)
        assert ireg.face_quads is not None

        disp = res.aem.blocks.get(component="DISPLACEMENT")
        assert disp.values.shape == (disp.n_outputs, breg.n_blocks, 6)
        ke = res.aem.blocks.get(component="KE")
        assert np.all(ke.values >= 0.0)

        verts = res.aem.deformed_vertices(-1)
        assert len(verts) == breg.n_blocks
        assert all(v.ndim == 2 and v.shape[1] == 3 for v in verts)

        # A3: verify fork-recorded separation, debris counts, and sum(block KE) == ENERGY[:, 0]
        sep_all = res.aem.interfaces.get(component="SEPARATED")
        expected_sep_3d = np.array([[0, 0]] * 7 + [[1, 0]] * 4, dtype=np.uint8)
        np.testing.assert_array_equal(sep_all.values, expected_sep_3d)
        np.testing.assert_array_equal(res.aem.debris_counts(), [0] * 7 + [1] * 4)

        # Canonical Results.energy() returns full schema and matches sum(KE) to ~1e-13
        edf = res.energy()
        assert list(edf.columns[:6]) == ["KE", "IE", "DW", "ULW", "RES", "ERR"]
        assert len(edf) == disp.n_outputs
        np.testing.assert_allclose(
            np.sum(ke.values, axis=1), edf["KE"].to_numpy(), rtol=1e-12, atol=1e-12,
        )


# =====================================================================
# Exact 3D Rodrigues kinematics, spatial KE, and is_debris semantics
# =====================================================================

def test_3d_rodrigues_deformed_vertices_and_spatial_ke(tmp_path: Path) -> None:
    p = _write_synthetic_aem_ladruno(tmp_path / "m3d.ladruno", ndm=3)
    with Results.from_ladruno(p) as res:
        # Step 2: block 1 translated by (+0.05, 0, 0) and rotated +30 deg around Z
        theta = math.pi / 6.0
        c, s = math.cos(theta), math.sin(theta)
        R_expected = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        v_loc = np.array([-0.2, -0.2, -0.2])
        verts = res.aem.deformed_vertices(-1)
        b1_v0 = verts[1][0]
        expected_v0 = np.array([0.45, 0.0, 0.0]) + R_expected @ v_loc
        transposed_v0 = np.array([0.45, 0.0, 0.0]) + R_expected.T @ v_loc
        np.testing.assert_allclose(b1_v0, expected_v0, atol=1e-12)
        assert float(np.linalg.norm(b1_v0 - transposed_v0)) > 0.1

        # Spatial KE (A2): m=10, vx=2 -> KE_trans = 20; I = [10, 100, 500], w_sp = (1, 1, 0).
        # w_body = R^T @ w_sp vs transposed bug R @ w_sp differ by ~78 J.
        I_body = np.array([10.0, 100.0, 500.0])
        w_sp = np.array([1.0, 1.0, 0.0])
        w_body = R_expected.T @ w_sp
        w_wrong = R_expected @ w_sp
        ke_expected = 20.0 + 0.5 * float(np.sum(I_body * w_body * w_body))
        ke_transposed = 20.0 + 0.5 * float(np.sum(I_body * w_wrong * w_wrong))
        assert abs(ke_expected - ke_transposed) > 50.0

        ke_val = res.aem.blocks.get(component="KE", ids=[1], step=30).item()
        assert ke_val == pytest.approx(ke_expected, rel=1e-12)

        # Exact Rodrigues orthogonality near 0 and near pi
        R = rodrigues_matrices(np.array([[0.0, 0.0, 0.0], [1e-9, -2e-9, 3e-9], [math.pi, 0.0, 0.0]]))
        for mat in R:
            np.testing.assert_allclose(mat @ mat.T, np.eye(3), atol=1e-14)
            assert np.linalg.det(mat) == pytest.approx(1.0, abs=1e-14)


def test_is_debris_never_vacuously_true_for_isolated_block(tmp_path: Path) -> None:
    # A4: non-0-based block IDs [10, 20, 30] with 0-based positional BLOCK_PAIRS [[0, 1]]
    p = _write_synthetic_aem_ladruno(
        tmp_path / "iso.ladruno",
        ndm=2,
        include_isolated_block=True,
        block_ids=[10, 20, 30],
    )
    with Results.from_ladruno(p) as res:
        debris = res.aem.blocks.get(component="is_debris")
        # Steps 0 & 1: interface intact -> no block is debris
        assert not np.any(debris.values[:2])
        # Step 2: interface (0, 1) separated -> blocks at positions 0 & 1 (IDs 10, 20) are debris,
        # isolated block at position 2 (ID 30) is NOT!
        np.testing.assert_array_equal(debris.values[2], [True, True, False])
        np.testing.assert_array_equal(res.aem.debris_counts(), [0, 0, 2])


def test_aem_stage_time_uses_committed_prefix_not_uncommitted_time(tmp_path: Path) -> None:
    # A5: TIME/STEP has 4 rows while DISPLACEMENT/VELOCITY has 3 rows -> committed length is 3.
    p = _write_synthetic_aem_ladruno(
        tmp_path / "torn_time.ladruno",
        ndm=2,
        extra_uncommitted_time_row=True,
    )
    with Results.from_ladruno(p) as res:
        assert res._reader.stages()[0].n_steps == 3
        np.testing.assert_allclose(res._reader.time_vector("stage_0"), [0.1, 0.2, 0.3])


def test_minor3_energy_mapping_and_missing_balance_refusal(tmp_path: Path) -> None:
    # With ENERGY_BALANCE (including non-zero removed_energy -> N1)
    p = _write_synthetic_aem_ladruno(tmp_path / "eb.ladruno", ndm=2, removed_energy=3.5)
    with Results.from_ladruno(p) as res:
        df = res.energy()
        assert list(df.columns) == [
            "KE", "IE", "DW", "ULW", "RES", "ERR",
            "contact_work", "removed_energy", "initial_ke",
        ]
        # Verify exact column formulas & RES = ULW - (KE + IE + DW + removed_energy)
        lhs = df["ULW"] - (df["KE"] + df["IE"] + df["DW"] + df["removed_energy"])
        np.testing.assert_allclose(df["RES"].to_numpy(), lhs.to_numpy(), atol=1e-12)
        assert float(df["removed_energy"].iloc[-1]) == pytest.approx(3.5)

        # Per-region energy refuses clearly on minor-3 AEM
        with pytest.raises(ValueError, match="per-region energy"):
            res.energy(region=1)

    # Without ENERGY_BALANCE: Results.energy() refuses, results.aem.energy() reads raw 4 cols
    p_raw = _write_synthetic_aem_ladruno(tmp_path / "raw.ladruno", ndm=2, include_energy_balance=False)
    with Results.from_ladruno(p_raw) as res:
        with pytest.raises(ValueError, match="ENERGY_BALANCE"):
            res.energy()
        raw_df = res.aem.energy()
        assert list(raw_df.columns) == ["kinetic", "internal", "gravity_work", "contact_work"]
        assert len(raw_df) == 3


# =====================================================================
# Contract 2 fail-loud refusals & output indexing guards
# =====================================================================

def test_aem_contract_refusals(tmp_path: Path) -> None:
    # Minor < 3 refused (C2-AEM-MINOR)
    p_minor = _write_synthetic_aem_ladruno(tmp_path / "minor2.ladruno", minor=2)
    with pytest.raises(AemFormatError, match="C2-AEM-MINOR"):
        Results.from_ladruno(p_minor)

    # Half-group refused (C2-AEM-PAIR)
    p_half_b = _write_synthetic_aem_ladruno(tmp_path / "half_b.ladruno", include_on_blocks=False)
    with pytest.raises(AemFormatError, match="C2-AEM-PAIR"):
        Results.from_ladruno(p_half_b)

    p_half_i = _write_synthetic_aem_ladruno(tmp_path / "half_i.ladruno", include_on_interfaces=False)
    with pytest.raises(AemFormatError, match="C2-AEM-PAIR"):
        Results.from_ladruno(p_half_i)

    # Part file refused (C2-AEM-PART)
    p_part = _write_synthetic_aem_ladruno(tmp_path / "case.part-0.ladruno", partitioned=1)
    with pytest.raises(AemFormatError, match="C2-AEM-PART"):
        Results.from_ladruno(p_part)


def test_aem_time_and_step_selection_guards(tmp_path: Path) -> None:
    p = _write_synthetic_aem_ladruno(tmp_path / "sel.ladruno", ndm=2)
    with Results.from_ladruno(p) as res:
        # Float time= is refused (ADR 0142 D3)
        with pytest.raises(TypeError, match="integer output indices"):
            res.aem.blocks.get(component="ux", time=0.2)

        # Passing both time= and step= is refused
        with pytest.raises(ValueError, match="not both"):
            res.aem.blocks.get(component="ux", time=0, step=10)

        # step= resolves exact Domain STEP tag
        slab = res.aem.blocks.get(component="ux", ids=[1], step=20)
        assert slab.item() == pytest.approx(0.02)
        assert int(slab.step[0]) == 20

        # Non-Ladruno reader refuses results.aem by name
        demo = Results.demo()
        try:
            with pytest.raises(ValueError, match="no stage holds AEM groups"):
                demo.aem.blocks.registry()
        finally:
            demo.close()
