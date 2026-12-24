"""Unit tests for the ``apeGmsh.opensees.material.nd`` primitives.

Each test class exercises construction, defaults, validation, ``_emit``
through a :class:`RecordingEmitter`, ``dependencies``, and ``__repr__``.
A small final TestClass exercises the bridge namespace integration so
that ``ops.nDMaterial.<Type>(...)`` is verified end-to-end at the
type-system level.
"""
from __future__ import annotations

import warnings
from dataclasses import asdict
from typing import cast
from unittest.mock import MagicMock

import pytest

from apeGmsh.opensees import apeSees
from apeGmsh.opensees._internal.tag_resolution import set_tag_resolver
from apeGmsh.opensees.emitter.recording import RecordingEmitter
from apeGmsh.opensees.material.nd import (
    DruckerPrager,
    ElasticIsotropic,
    InitDefGrad,
    J2Plasticity,
    J2PlasticityNoYieldWarning,
    LadrunoCohesiveHingeBiaxial,
    LadrunoConcrete3D,
    LadrunoJ2,
    LadrunoJ2Finite,
    LadrunoRCConcrete,
    LadrunoRCFiniteStrain,
    LadrunoSANISAND,
    LogStrain,
    LogStrain2D,
    ManzariDafalias,
    SAniSandMS,
    SanisandIntegrationWarning,
    StagedStrain,
)
from apeGmsh.opensees.material.nd import _SCHEMES_REACHING_MODIFIED_EULER
from apeGmsh.opensees.element.solid import LadrunoBrick, LadrunoQuad


# ---------------------------------------------------------------------------
# ElasticIsotropic
# ---------------------------------------------------------------------------

class TestElasticIsotropic:
    def test_construction(self) -> None:
        m = ElasticIsotropic(E=30e9, nu=0.2, rho=2400.0)
        assert m.E == 30e9
        assert m.nu == 0.2
        assert m.rho == 2400.0

    def test_default_rho_is_zero(self) -> None:
        m = ElasticIsotropic(E=30e9, nu=0.2)
        assert m.rho == 0.0

    def test_emit_records_correct_call(self) -> None:
        m = ElasticIsotropic(E=30e9, nu=0.2, rho=2400.0)
        emitter = RecordingEmitter()
        m._emit(emitter, tag=7)
        assert emitter.calls == [
            ("nDMaterial", ("ElasticIsotropic", 7, 30e9, 0.2, 2400.0), {})
        ]

    def test_emit_with_default_rho(self) -> None:
        m = ElasticIsotropic(E=200e9, nu=0.3)
        emitter = RecordingEmitter()
        m._emit(emitter, tag=1)
        assert emitter.calls == [
            ("nDMaterial", ("ElasticIsotropic", 1, 200e9, 0.3, 0.0), {})
        ]

    def test_dependencies_is_empty_for_leaf(self) -> None:
        m = ElasticIsotropic(E=30e9, nu=0.2)
        assert m.dependencies() == ()

    def test_repr_includes_type_token(self) -> None:
        m = ElasticIsotropic(E=30e9, nu=0.2)
        assert "ElasticIsotropic" in repr(m)

    @pytest.mark.parametrize("bad_E", [0.0, -1.0, -1e9])
    def test_validation_rejects_non_positive_E(self, bad_E: float) -> None:
        with pytest.raises(ValueError, match="E must be > 0"):
            ElasticIsotropic(E=bad_E, nu=0.2)

    @pytest.mark.parametrize("bad_nu", [-0.01, 0.5, 0.6, 1.0])
    def test_validation_rejects_out_of_range_nu(self, bad_nu: float) -> None:
        with pytest.raises(ValueError, match="nu must be in"):
            ElasticIsotropic(E=30e9, nu=bad_nu)

    def test_validation_rejects_negative_rho(self) -> None:
        with pytest.raises(ValueError, match="rho must be >= 0"):
            ElasticIsotropic(E=30e9, nu=0.2, rho=-1.0)

    def test_is_frozen(self) -> None:
        from dataclasses import FrozenInstanceError

        m = ElasticIsotropic(E=30e9, nu=0.2)
        with pytest.raises(FrozenInstanceError):
            m.E = 40e9  # type: ignore[misc]


# ---------------------------------------------------------------------------
# J2Plasticity
# ---------------------------------------------------------------------------

class TestJ2Plasticity:
    @staticmethod
    def _ok_kwargs() -> dict[str, float]:
        return {
            "K": 1.65e8,
            "G": 7.5e7,
            "sig0": 5.0e5,
            "sigInf": 7.0e5,
            "delta": 0.1,
            "H": 1.0e6,
        }

    def test_construction(self) -> None:
        m = J2Plasticity(**self._ok_kwargs())
        assert m.K == 1.65e8
        assert m.G == 7.5e7
        assert m.sig0 == 5.0e5
        assert m.sigInf == 7.0e5
        assert m.delta == 0.1
        assert m.H == 1.0e6

    def test_default_eta_is_zero(self) -> None:
        m = J2Plasticity(**self._ok_kwargs())
        assert m.eta == 0.0

    def test_emit_records_correct_call(self) -> None:
        m = J2Plasticity(**self._ok_kwargs(), eta=0.05)
        emitter = RecordingEmitter()
        m._emit(emitter, tag=3)
        assert emitter.calls == [
            (
                "nDMaterial",
                (
                    "J2Plasticity",
                    3,
                    1.65e8,
                    7.5e7,
                    5.0e5,
                    7.0e5,
                    0.1,
                    1.0e6,
                    0.05,
                ),
                {},
            )
        ]

    def test_emit_with_default_eta(self) -> None:
        m = J2Plasticity(**self._ok_kwargs())
        emitter = RecordingEmitter()
        m._emit(emitter, tag=11)
        # Last param (eta) defaults to 0.0
        assert emitter.calls[0][1][-1] == 0.0

    def test_dependencies_is_empty_for_leaf(self) -> None:
        m = J2Plasticity(**self._ok_kwargs())
        assert m.dependencies() == ()

    def test_repr_includes_type_token(self) -> None:
        m = J2Plasticity(**self._ok_kwargs())
        assert "J2Plasticity" in repr(m)

    @pytest.mark.parametrize("bad", [0.0, -1.0])
    def test_validation_rejects_non_positive_K(self, bad: float) -> None:
        kwargs = self._ok_kwargs()
        kwargs["K"] = bad
        with pytest.raises(ValueError, match="K must be > 0"):
            J2Plasticity(**kwargs)

    @pytest.mark.parametrize("bad", [0.0, -1.0])
    def test_validation_rejects_non_positive_G(self, bad: float) -> None:
        kwargs = self._ok_kwargs()
        kwargs["G"] = bad
        with pytest.raises(ValueError, match="G must be > 0"):
            J2Plasticity(**kwargs)

    @pytest.mark.parametrize("bad", [0.0, -1.0])
    def test_validation_rejects_non_positive_sig0(self, bad: float) -> None:
        kwargs = self._ok_kwargs()
        kwargs["sig0"] = bad
        with pytest.raises(ValueError, match="sig0 must be > 0"):
            J2Plasticity(**kwargs)

    def test_validation_rejects_negative_delta(self) -> None:
        kwargs = self._ok_kwargs()
        kwargs["delta"] = -1.0
        with pytest.raises(ValueError, match="delta must be >= 0"):
            J2Plasticity(**kwargs)

    def test_validation_rejects_negative_H(self) -> None:
        kwargs = self._ok_kwargs()
        kwargs["H"] = -1.0
        with pytest.raises(ValueError, match="H must be >= 0"):
            J2Plasticity(**kwargs)

    def test_validation_rejects_negative_eta(self) -> None:
        with pytest.raises(ValueError, match="eta must be >= 0"):
            J2Plasticity(**self._ok_kwargs(), eta=-0.1)

    # #1321: upstream plastic_integrator skips its Newton loop iff
    # 1e-8*sig0 >= 1.0 (resid seeded at 1.0). Measured on stock openseespy
    # 3.7.1.2, uniaxial pull to 3 eps_y: sxx/fy = 1.020 at sig0=8e7,
    # 3.020 at sig0=1e8, 3.004 at 2.75e8; 1.020 at sig0=275 (MPa);
    # 1.031 at sig0=8e7 with sigInf=2e8 (sigInf alone is harmless).
    @staticmethod
    def _steel(sig0: float, sigInf: float) -> dict[str, float]:
        return {"K": 1.6e11, "G": 7.7e10, "sig0": sig0, "sigInf": sigInf,
                "delta": 0.0, "H": 2.0e9}

    @pytest.mark.parametrize("sig0", [1.0e8, 275.0e6, 355.0e6])
    def test_sig0_at_or_above_1e8_warns_no_yield(self, sig0: float) -> None:
        with pytest.warns(J2PlasticityNoYieldWarning,
                          match=r"never yields.*MPa.*LadrunoJ2"):
            J2Plasticity(**self._steel(sig0, sig0))

    @pytest.mark.parametrize(
        ("sig0", "sigInf"),
        [(275.0, 275.0), (9.99e7, 9.99e7), (8.0e7, 2.0e8), (5.0e5, 7.0e5)],
    )
    def test_sig0_below_1e8_is_silent(self, sig0: float, sigInf: float) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error", J2PlasticityNoYieldWarning)
            J2Plasticity(**self._steel(sig0, sigInf))

    def test_namespace_path_warns_too(self) -> None:
        ops = apeSees(cast("object", MagicMock(name="FEMData")))  # type: ignore[arg-type]
        with pytest.warns(J2PlasticityNoYieldWarning):
            ops.nDMaterial.J2Plasticity(
                K=1.6e11, G=7.7e10, sig0=275e6, sigInf=275e6, delta=0.0, H=0.0,
            )


# ---------------------------------------------------------------------------
# DruckerPrager
# ---------------------------------------------------------------------------

class TestDruckerPrager:
    @staticmethod
    def _ok_kwargs() -> dict[str, float]:
        return {
            "K": 80.0e6,
            "G": 60.0e6,
            "sigmaY": 20.0e3,
            "rho": 0.0,
            "rhoBar": 0.0,
            "Kinf": 0.0,
            "Ko": 0.0,
            "delta1": 0.0,
            "delta2": 0.0,
            "H": 0.0,
            "theta": 1.0,
        }

    def test_construction(self) -> None:
        m = DruckerPrager(**self._ok_kwargs())
        assert m.K == 80.0e6
        assert m.G == 60.0e6
        assert m.sigmaY == 20.0e3
        assert m.theta == 1.0

    def test_emit_records_correct_call(self) -> None:
        m = DruckerPrager(**self._ok_kwargs())
        emitter = RecordingEmitter()
        m._emit(emitter, tag=42)
        assert emitter.calls == [
            (
                "nDMaterial",
                (
                    "DruckerPrager",
                    42,
                    80.0e6,
                    60.0e6,
                    20.0e3,
                    0.0,  # rho
                    0.0,  # rhoBar
                    0.0,  # Kinf
                    0.0,  # Ko
                    0.0,  # delta1
                    0.0,  # delta2
                    0.0,  # H
                    1.0,  # theta
                ),
                {},
            )
        ]

    def test_default_tail_reproduces_the_pre_tail_line(self) -> None:
        """Neither keyword given -> byte-identical to the 12-argument line.

        ``OPS_DruckerPragerMaterial`` accepts 12, 13 or 14 arguments, so
        the shortest form stays legal and every existing deck keeps the
        line it had before ``density`` / ``atm`` existed.
        """
        m = DruckerPrager(**self._ok_kwargs())
        assert m.density == 0.0
        assert m.atm is None
        emitter = RecordingEmitter()
        m._emit(emitter, tag=42)
        (_, args, _), = emitter.calls
        assert len(args) == 13  # "DruckerPrager", tag, 11 doubles
        assert args[-1] == 1.0  # theta is still last

    def test_emit_appends_density_in_position_thirteen(self) -> None:
        m = DruckerPrager(**self._ok_kwargs(), density=2.0e3)
        emitter = RecordingEmitter()
        m._emit(emitter, tag=42)
        assert emitter.calls == [
            (
                "nDMaterial",
                (
                    "DruckerPrager",
                    42,
                    80.0e6,
                    60.0e6,
                    20.0e3,
                    0.0,  # rho
                    0.0,  # rhoBar
                    0.0,  # Kinf
                    0.0,  # Ko
                    0.0,  # delta1
                    0.0,  # delta2
                    0.0,  # H
                    1.0,  # theta
                    2.0e3,  # density — thirteenth double
                ),
                {},
            )
        ]

    def test_emit_appends_atm_in_position_fourteen(self) -> None:
        m = DruckerPrager(**self._ok_kwargs(), density=2.0e3, atm=101.3)
        emitter = RecordingEmitter()
        m._emit(emitter, tag=42)
        (_, args, _), = emitter.calls
        assert args[-2:] == (2.0e3, 101.3)
        assert len(args) == 15

    def test_atm_alone_still_emits_density_first(self) -> None:
        """``atm`` is positional, so it drags the default density along."""
        m = DruckerPrager(**self._ok_kwargs(), atm=101.3)
        emitter = RecordingEmitter()
        m._emit(emitter, tag=42)
        (_, args, _), = emitter.calls
        assert args[-2:] == (0.0, 101.3)

    @pytest.mark.parametrize("bad", [-1.0, -1e-9])
    def test_validation_rejects_negative_density(self, bad: float) -> None:
        with pytest.raises(ValueError, match="density must be >= 0"):
            DruckerPrager(**self._ok_kwargs(), density=bad)

    @pytest.mark.parametrize("bad", [0.0, -101.3])
    def test_validation_rejects_non_positive_atm(self, bad: float) -> None:
        with pytest.raises(ValueError, match="atm must be > 0"):
            DruckerPrager(**self._ok_kwargs(), atm=bad)

    def test_dependencies_is_empty_for_leaf(self) -> None:
        m = DruckerPrager(**self._ok_kwargs())
        assert m.dependencies() == ()

    def test_repr_includes_type_token(self) -> None:
        m = DruckerPrager(**self._ok_kwargs())
        assert "DruckerPrager" in repr(m)

    @pytest.mark.parametrize("bad", [0.0, -1.0])
    def test_validation_rejects_non_positive_K(self, bad: float) -> None:
        kwargs = self._ok_kwargs()
        kwargs["K"] = bad
        with pytest.raises(ValueError, match="K must be > 0"):
            DruckerPrager(**kwargs)

    @pytest.mark.parametrize("bad", [0.0, -1.0])
    def test_validation_rejects_non_positive_G(self, bad: float) -> None:
        kwargs = self._ok_kwargs()
        kwargs["G"] = bad
        with pytest.raises(ValueError, match="G must be > 0"):
            DruckerPrager(**kwargs)

    @pytest.mark.parametrize("bad", [0.0, -1.0])
    def test_validation_rejects_non_positive_sigmaY(self, bad: float) -> None:
        kwargs = self._ok_kwargs()
        kwargs["sigmaY"] = bad
        with pytest.raises(ValueError, match="sigmaY must be > 0"):
            DruckerPrager(**kwargs)

    @pytest.mark.parametrize(
        "field",
        ["rho", "rhoBar", "Kinf", "Ko", "delta1", "delta2", "H"],
    )
    def test_validation_rejects_negative_nonneg_field(
        self, field: str
    ) -> None:
        kwargs = self._ok_kwargs()
        kwargs[field] = -1.0
        with pytest.raises(ValueError, match=f"{field} must be >= 0"):
            DruckerPrager(**kwargs)

    @pytest.mark.parametrize("bad_theta", [-0.1, 1.1, 2.0])
    def test_validation_rejects_out_of_range_theta(
        self, bad_theta: float
    ) -> None:
        kwargs = self._ok_kwargs()
        kwargs["theta"] = bad_theta
        with pytest.raises(ValueError, match="theta must be in"):
            DruckerPrager(**kwargs)


# ---------------------------------------------------------------------------
# LadrunoJ2 (Ladruno fork — combined Voce+Chaboche von Mises, ND 33011)
# ---------------------------------------------------------------------------

class TestLadrunoJ2:
    def test_construction_defaults(self) -> None:
        m = LadrunoJ2(K=1.65e8, G=7.5e7, sig0=5.0e5)
        assert (m.K, m.G, m.sig0) == (1.65e8, 7.5e7, 5.0e5)
        assert (m.Qinf, m.b, m.Hiso) == (0.0, 0.0, 0.0)
        assert m.backstresses == ()
        assert m.rho == 0.0 and m.lch_ref is None
        assert m.damage is None and m.implex is False

    def test_emit_bare_isotropic(self) -> None:
        rec = RecordingEmitter()
        LadrunoJ2(K=1.65e8, G=7.5e7, sig0=5.0e5)._emit(rec, tag=5)
        assert rec.calls == [
            ("nDMaterial",
             ("LadrunoJ2", 5, 1.65e8, 7.5e7,
              "-iso", "voce", 5.0e5, 0.0, 0.0, 0.0), {}),
        ]

    def test_emit_with_voce_and_kinematic(self) -> None:
        rec = RecordingEmitter()
        LadrunoJ2(
            K=1.65e8, G=7.5e7, sig0=450.0, Qinf=265.0, b=16.93, Hiso=129.24,
            backstresses=[(20000.0, 200.0), (5000.0, 50.0)],
        )._emit(rec, tag=2)
        assert rec.calls[0][1] == (
            "LadrunoJ2", 2, 1.65e8, 7.5e7,
            "-iso", "voce", 450.0, 265.0, 16.93, 129.24,
            "-kin", 2, 20000.0, 200.0, 5000.0, 50.0,
        )

    def test_emit_with_rho_damage_implex(self) -> None:
        rec = RecordingEmitter()
        LadrunoJ2(
            K=1.65e8, G=7.5e7, sig0=450.0,
            rho=7.85e3, lch_ref=0.05,
            damage=(1.0, 1.0, 0.0, 0.99), implex=True,
        )._emit(rec, tag=1)
        assert rec.calls[0][1] == (
            "LadrunoJ2", 1, 1.65e8, 7.5e7,
            "-iso", "voce", 450.0, 0.0, 0.0, 0.0,
            "-rho", 7.85e3,
            "-autoRegularization", 0.05,
            "-damage", "lemaitre", 1.0, 1.0, 0.0, 0.99,
            "-implex",
        )

    def test_dependencies_is_empty(self) -> None:
        assert LadrunoJ2(K=1.65e8, G=7.5e7, sig0=5e5).dependencies() == ()

    def test_repr_includes_type_token(self) -> None:
        assert "LadrunoJ2" in repr(LadrunoJ2(K=1e8, G=5e7, sig0=5e5))

    def test_rejects_non_positive_sig0(self) -> None:
        with pytest.raises(ValueError, match="sig0 must be > 0"):
            LadrunoJ2(K=1e8, G=5e7, sig0=0.0)

    def test_rejects_too_many_backstresses(self) -> None:
        with pytest.raises(ValueError, match="at most 8"):
            LadrunoJ2(K=1e8, G=5e7, sig0=5e5,
                      backstresses=[(1.0, 1.0)] * 9)

    def test_rejects_non_positive_backstress_modulus(self) -> None:
        with pytest.raises(ValueError, match="modulus C must be > 0"):
            LadrunoJ2(K=1e8, G=5e7, sig0=5e5, backstresses=[(0.0, 1.0)])

    def test_rejects_bad_lemaitre_Dc(self) -> None:
        with pytest.raises(ValueError, match="Dc .* must be in"):
            LadrunoJ2(K=1e8, G=5e7, sig0=5e5, damage=(1.0, 1.0, 0.0, 1.5))

    def test_rejects_bad_lch_ref(self) -> None:
        with pytest.raises(ValueError, match="lch_ref must be > 0"):
            LadrunoJ2(K=1e8, G=5e7, sig0=5e5, lch_ref=0.0)


# ---------------------------------------------------------------------------
# LadrunoJ2Finite (Ladruno fork — finite-strain-native combined J2, ND 33012)
# ---------------------------------------------------------------------------

class TestLadrunoJ2Finite:
    def test_emit_bare(self) -> None:
        rec = RecordingEmitter()
        LadrunoJ2Finite(K=1.65e8, G=7.5e7, sig0=450.0)._emit(rec, tag=9)
        assert rec.calls == [
            ("nDMaterial",
             ("LadrunoJ2Finite", 9, 1.65e8, 7.5e7,
              "-iso", "voce", 450.0, 0.0, 0.0, 0.0), {}),
        ]

    def test_emit_with_kin_rho_implex(self) -> None:
        rec = RecordingEmitter()
        LadrunoJ2Finite(
            K=1.65e8, G=7.5e7, sig0=450.0,
            backstresses=[(20000.0, 200.0)], rho=7.85e3, implex=True,
        )._emit(rec, tag=3)
        assert rec.calls[0][1] == (
            "LadrunoJ2Finite", 3, 1.65e8, 7.5e7,
            "-iso", "voce", 450.0, 0.0, 0.0, 0.0,
            "-kin", 1, 20000.0, 200.0,
            "-rho", 7.85e3,
            "-implex",
        )

    def test_has_no_damage_field(self) -> None:
        # The finite material has no Lemaitre damage (parser rejects it).
        assert not hasattr(LadrunoJ2Finite(K=1e8, G=5e7, sig0=5e5), "damage")

    def test_dependencies_is_empty(self) -> None:
        assert LadrunoJ2Finite(K=1e8, G=5e7, sig0=5e5).dependencies() == ()

    def test_rejects_non_positive_G(self) -> None:
        with pytest.raises(ValueError, match="G must be > 0"):
            LadrunoJ2Finite(K=1e8, G=0.0, sig0=5e5)


# ---------------------------------------------------------------------------
# LogStrain (Ladruno fork — Hencky finite-strain lift wrapper, ND 33010)
# ---------------------------------------------------------------------------

class TestLogStrain:
    def test_dependencies_is_the_inner(self) -> None:
        inner = ElasticIsotropic(E=30e9, nu=0.2)
        assert LogStrain(inner=inner).dependencies() == (inner,)

    def test_emit_resolves_inner_tag(self) -> None:
        inner = ElasticIsotropic(E=30e9, nu=0.2)
        rec = RecordingEmitter()
        set_tag_resolver(rec, lambda p: 7 if p is inner else 0)
        LogStrain(inner=inner)._emit(rec, tag=12)
        assert rec.calls == [("nDMaterial", ("LogStrain", 12, 7), {})]

    def test_rejects_non_ndmaterial_inner(self) -> None:
        with pytest.raises(TypeError, match="inner must be an NDMaterial"):
            LogStrain(inner=object())  # type: ignore[arg-type]

    def test_repr_includes_type_token(self) -> None:
        assert "LogStrain" in repr(LogStrain(inner=ElasticIsotropic(E=1e9, nu=0.2)))


# ---------------------------------------------------------------------------
# LogStrain2D (Ladruno fork — plane Hencky finite-strain lift, ND 33016)
# ---------------------------------------------------------------------------

class TestLogStrain2D:
    """The fork's only ``FiniteStrainND2DMaterial`` — what every
    ``Ladruno*(geom="finite")`` plane element needs."""

    def test_dependencies_is_the_inner(self) -> None:
        inner = ElasticIsotropic(E=30e9, nu=0.2)
        assert LogStrain2D(inner=inner).dependencies() == (inner,)

    def test_is_marked_finite_strain(self) -> None:
        # Drives the elements' geom guards (a linear element must refuse it).
        assert LogStrain2D.is_finite_strain is True

    def test_emit_elides_the_plane_strain_default(self) -> None:
        inner = ElasticIsotropic(E=30e9, nu=0.2)
        rec = RecordingEmitter()
        set_tag_resolver(rec, lambda p: 7 if p is inner else 0)
        LogStrain2D(inner=inner)._emit(rec, tag=12)
        assert rec.calls == [("nDMaterial", ("LogStrain2D", 12, 7), {})]

    def test_emit_plane_stress_flag(self) -> None:
        inner = ElasticIsotropic(E=30e9, nu=0.2)
        rec = RecordingEmitter()
        set_tag_resolver(rec, lambda p: 7 if p is inner else 0)
        LogStrain2D(inner=inner, plane_type="PlaneStress")._emit(rec, tag=3)
        assert rec.calls == [
            ("nDMaterial", ("LogStrain2D", 3, 7, "-planeStress"), {})
        ]

    def test_rejects_non_ndmaterial_inner(self) -> None:
        with pytest.raises(TypeError, match="inner must be an NDMaterial"):
            LogStrain2D(inner=object())  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad", ["Axisymmetric", "planeStrain", ""])
    def test_rejects_unknown_plane_type(self, bad: str) -> None:
        with pytest.raises(ValueError, match="plane_type must be one of"):
            LogStrain2D(inner=ElasticIsotropic(E=1e9, nu=0.2), plane_type=bad)

    def test_repr_includes_type_token(self) -> None:
        assert "LogStrain2D" in repr(
            LogStrain2D(inner=ElasticIsotropic(E=1e9, nu=0.2))
        )


# ---------------------------------------------------------------------------
# InitDefGrad (Ladruno fork — finite staged stress-free birth, ND 33013)
# ---------------------------------------------------------------------------

class TestInitDefGrad:
    def test_emit_bare(self) -> None:
        inner = LadrunoJ2Finite(K=1e8, G=5e7, sig0=5e5)
        rec = RecordingEmitter()
        set_tag_resolver(rec, lambda p: 3 if p is inner else 0)
        InitDefGrad(inner=inner)._emit(rec, tag=8)
        assert rec.calls == [("nDMaterial", ("InitDefGrad", 8, 3), {})]

    def test_emit_with_noinitf_and_F0(self) -> None:
        inner = LadrunoJ2Finite(K=1e8, G=5e7, sig0=5e5)
        rec = RecordingEmitter()
        set_tag_resolver(rec, lambda p: 3 if p is inner else 0)
        F0 = (1.01, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        InitDefGrad(inner=inner, no_init_f=True, F0=F0)._emit(rec, tag=1)
        assert rec.calls[0][1] == (
            "InitDefGrad", 1, 3, "-noInitF", "-F0", *F0,
        )

    def test_dependencies_is_the_inner(self) -> None:
        inner = LadrunoJ2Finite(K=1e8, G=5e7, sig0=5e5)
        assert InitDefGrad(inner=inner).dependencies() == (inner,)

    def test_rejects_bad_F0_length(self) -> None:
        inner = LadrunoJ2Finite(K=1e8, G=5e7, sig0=5e5)
        with pytest.raises(ValueError, match="F0 must have 9 row-major"):
            InitDefGrad(inner=inner, F0=(1.0, 0.0, 0.0))


# ---------------------------------------------------------------------------
# StagedStrain (Ladruno fork — small-strain staged stress-free birth, ND 33014)
# ---------------------------------------------------------------------------

class TestStagedStrain:
    def test_emit_bare(self) -> None:
        inner = ElasticIsotropic(E=30e9, nu=0.2)
        rec = RecordingEmitter()
        set_tag_resolver(rec, lambda p: 5 if p is inner else 0)
        StagedStrain(inner=inner)._emit(rec, tag=9)
        assert rec.calls == [("nDMaterial", ("StagedStrain", 9, 5), {})]

    def test_emit_eps0_is_last_flag(self) -> None:
        inner = ElasticIsotropic(E=30e9, nu=0.2)
        rec = RecordingEmitter()
        set_tag_resolver(rec, lambda p: 5 if p is inner else 0)
        eps0 = (1e-3, 0.0, 0.0, 0.0, 0.0, 0.0)
        StagedStrain(inner=inner, no_init=True, eps0=eps0)._emit(rec, tag=2)
        assert rec.calls[0][1] == ("StagedStrain", 2, 5, "-noInit", "-eps0", *eps0)

    def test_rejects_bad_eps0_length(self) -> None:
        inner = ElasticIsotropic(E=30e9, nu=0.2)
        with pytest.raises(ValueError, match="eps0 must have 6 Voigt"):
            StagedStrain(inner=inner, eps0=(1e-3, 0.0, 0.0))


# ---------------------------------------------------------------------------
# LadrunoConcrete3D (Ladruno fork — CDPM2-grade solid concrete, ND 33017)
# ---------------------------------------------------------------------------

class TestLadrunoConcrete3D:
    def _base(self, **kw: object) -> LadrunoConcrete3D:
        params: dict[str, object] = dict(
            E=30e9, nu=0.2, fc=30e6, ft=3e6, Gf=120.0, Gc=12000.0)
        params.update(kw)
        return LadrunoConcrete3D(**params)  # type: ignore[arg-type]

    def test_construction_defaults(self) -> None:
        m = self._base()
        assert (m.fc, m.ft, m.Gf, m.Gc) == (30e6, 3e6, 120.0, 12000.0)
        assert m.e is None and m.kupfer == 1.16
        assert m.Df == 0.85 and m.As == 2.0 and m.rho == 0.0
        assert m.ct_temper == "none" and m.auto_regularize is False

    # -Df / -hardening are always emitted (the deck runs what Python
    # reports, whatever the fork's constructor default); the rest only
    # when they differ from it.
    _ALWAYS = ("-Df", 0.85, "-hardening", 0.3, 0.01)

    def test_emit_minimal_is_required_plus_df_and_hardening(self) -> None:
        rec = RecordingEmitter()
        self._base()._emit(rec, tag=1)
        assert rec.calls == [
            ("nDMaterial",
             ("LadrunoConcrete3D", 1, 30e9, 0.2, 30e6, 3e6, 120.0, 12000.0,
              *self._ALWAYS),
             {}),
        ]

    def test_emit_with_options_in_parser_order(self) -> None:
        rec = RecordingEmitter()
        self._base(
            e=0.7, Df=1.2, As=3.0, rho=2400.0,
            hardening=(0.4, 0.6), ductility=(0.1, 0.004, 2.5, 2e-6),
            lch=0.25, auto_regularize=True, implex=True, eta=0.5,
            ct_temper="alphat", hoop_k=1e7, hoop_fy=4e8,
        )._emit(rec, tag=2)
        assert rec.calls[0][1] == (
            "LadrunoConcrete3D", 2, 30e9, 0.2, 30e6, 3e6, 120.0, 12000.0,
            "-e", 0.7, "-Df", 1.2, "-As", 3.0, "-rho", 2400.0,
            "-hardening", 0.4, 0.6,
            "-ductility", 0.1, 0.004, 2.5, 2e-6,
            "-lch", 0.25, "-autoRegularization", "-implex", "-eta", 0.5,
            "-ctTemper", "alphat", "-hoop", 1e7, "-hoopFy", 4e8,
        )

    def test_emit_kupfer_when_non_default(self) -> None:
        rec = RecordingEmitter()
        self._base(kupfer=1.25)._emit(rec, tag=3)
        assert rec.calls[0][1][8:] == ("-kupfer", 1.25, *self._ALWAYS)

    def test_dependencies_is_empty(self) -> None:
        assert self._base().dependencies() == ()

    def test_repr_includes_type_token(self) -> None:
        assert "LadrunoConcrete3D" in repr(self._base())

    def test_rejects_ft_ge_fc(self) -> None:
        with pytest.raises(ValueError, match="need ft < fc"):
            self._base(ft=30e6)

    def test_rejects_non_positive_fc(self) -> None:
        with pytest.raises(ValueError, match="fc, ft must be > 0"):
            self._base(fc=0.0)

    def test_rejects_bad_eccentricity(self) -> None:
        with pytest.raises(ValueError, match=r"e must be in \(0.5, 1\]"):
            self._base(e=0.4)

    def test_rejects_e_and_kupfer_together(self) -> None:
        with pytest.raises(ValueError, match="either e or a non-default kupfer"):
            self._base(e=0.7, kupfer=1.25)

    # -- fork flags from wp/concrete3d-oracle-diagnosis / -flow-potential --

    def test_new_flags_default_to_the_build_default(self) -> None:
        m = self._base()
        assert m.tension_law is None and m.eps_fc is None
        assert m.gc_legacy is False and m.flow_potential is None
        rec = RecordingEmitter()
        m._emit(rec, tag=1)
        assert not any(
            isinstance(a, str) and a in (
                "-tensionLaw", "-epsFc", "-gcLegacy", "-flowPotential")
            for a in rec.calls[0][1]
        )

    @pytest.mark.parametrize("law", ["bilinear", "exp"])
    def test_tension_law_emits_its_token(self, law: str) -> None:
        rec = RecordingEmitter()
        self._base(tension_law=law)._emit(rec, tag=1)
        assert rec.calls[0][1][13:] == ("-tensionLaw", law)

    @pytest.mark.parametrize("fp", ["cdpm2", "legacy"])
    def test_flow_potential_emits_its_token(self, fp: str) -> None:
        rec = RecordingEmitter()
        self._base(flow_potential=fp)._emit(rec, tag=1)
        assert rec.calls[0][1][13:] == ("-flowPotential", fp)

    def test_eps_fc_and_gc_legacy_emit(self) -> None:
        rec = RecordingEmitter()
        self._base(eps_fc=2e-3)._emit(rec, tag=1)
        assert rec.calls[0][1][13:] == ("-epsFc", 2e-3)
        rec = RecordingEmitter()
        self._base(gc_legacy=True)._emit(rec, tag=1)
        assert rec.calls[0][1][13:] == ("-gcLegacy",)

    def test_all_new_flags_in_order(self) -> None:
        rec = RecordingEmitter()
        self._base(
            tension_law="exp", eps_fc=1e-3, flow_potential="legacy",
        )._emit(rec, tag=1)
        assert rec.calls[0][1][13:] == (
            "-tensionLaw", "exp", "-epsFc", 1e-3, "-flowPotential", "legacy",
        )

    @pytest.mark.parametrize("kw, match", [
        ({"tension_law": "linear"}, "tension_law must be one of"),
        ({"flow_potential": "cdp"}, "flow_potential must be one of"),
        ({"eps_fc": 0.0}, "eps_fc must be > 0"),
        ({"eps_fc": 1e-3, "gc_legacy": True}, "exclusive"),
    ])
    def test_new_flags_are_validated(self, kw: dict, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            self._base(**kw)

    def test_rejects_As_below_one(self) -> None:
        with pytest.raises(ValueError, match="As must be >= 1"):
            self._base(As=0.5)

    def test_rejects_bad_ct_temper(self) -> None:
        with pytest.raises(ValueError, match="ct_temper must be one of"):
            self._base(ct_temper="bogus")


# ---------------------------------------------------------------------------
# LadrunoRCConcrete / LadrunoRCFiniteStrain (Ladruno fork — RC plastic-damage)
# ---------------------------------------------------------------------------

# A minimal hand-built backbone for deterministic emit assertions.
_RC_RAW: dict[str, object] = dict(
    E=30e9, nu=0.2,
    Ce=(0.0, -1e-3), Cs=(0.0, -30e6),
    Te=(0.0, 1e-4), Ts=(0.0, 3e6),
)


class TestLadrunoRCConcrete:
    def test_emit_minimal_backbone_only(self) -> None:
        rec = RecordingEmitter()
        LadrunoRCConcrete(**_RC_RAW)._emit(rec, tag=1)  # type: ignore[arg-type]
        assert rec.calls[0][1] == (
            "LadrunoRCConcrete", 1, 30e9, 0.2,
            "-Ce", 0.0, -1e-3, "-Cs", 0.0, -30e6,
            "-Te", 0.0, 1e-4, "-Ts", 0.0, 3e6,
        )

    def test_emit_with_flags_in_order(self) -> None:
        rec = RecordingEmitter()
        LadrunoRCConcrete(
            **_RC_RAW, rho=2400.0, tangent="secant",  # type: ignore[arg-type]
            interlock=True, crack_spacing=0.2, tens_stiff="vc",
            auto_regularization=0.1,
        )._emit(rec, tag=2)
        assert rec.calls[0][1] == (
            "LadrunoRCConcrete", 2, 30e9, 0.2,
            "-Ce", 0.0, -1e-3, "-Cs", 0.0, -30e6,
            "-Te", 0.0, 1e-4, "-Ts", 0.0, 3e6,
            "-rho", 2400.0, "-secant", "-interlock", "-crackSpacing", 0.2,
            "-tensStiff", "vc", "-autoRegularization", 0.1,
        )

    @pytest.mark.parametrize("cls", [LadrunoRCConcrete, LadrunoRCFiniteStrain])
    @pytest.mark.parametrize("flags", [
        {"interlock": True},
        {"cyclic": True},
        {"xcrack": True},
        {"shear_retention": "const"},
        {"shear_retention": "dsfm"},
    ])
    def test_interlock_without_crack_spacing_raises(self, cls, flags) -> None:
        with pytest.raises(ValueError, match="needs a crack spacing"):
            cls(**_RC_RAW, **flags)
        cls(**_RC_RAW, **flags, crack_spacing=200.0)
        cls(**_RC_RAW, **flags, lch=50.0)

    def test_rots_needs_no_crack_spacing(self) -> None:
        LadrunoRCConcrete(
            **_RC_RAW, interlock=True, shear_retention="rots")  # type: ignore[arg-type]

    def test_emit_damage_lists_when_given(self) -> None:
        rec = RecordingEmitter()
        LadrunoRCConcrete(
            E=30e9, nu=0.2,
            Ce=(0.0, -1e-3), Cs=(0.0, -30e6), Cd=(0.0, 0.5),
            Te=(0.0, 1e-4), Ts=(0.0, 3e6), Td=(0.0, 0.3),
        )._emit(rec, tag=3)
        args = rec.calls[0][1]
        assert "-Cd" in args and "-Td" in args

    def test_from_fc_builds_backbone_and_regularizes(self) -> None:
        m = LadrunoRCConcrete.from_fc(E=30e9, nu=0.2, fc=30e6)
        assert isinstance(m, LadrunoRCConcrete)
        assert len(m.Ce) >= 2 and len(m.Te) >= 2
        assert m.auto_regularization is not None and m.auto_regularization > 0

    def test_from_fc_no_regularize(self) -> None:
        m = LadrunoRCConcrete.from_fc(E=30e9, nu=0.2, fc=30e6, regularize=False)
        assert m.auto_regularization is None

    def test_dependencies_is_empty(self) -> None:
        assert LadrunoRCConcrete(**_RC_RAW).dependencies() == ()  # type: ignore[arg-type]

    def test_repr_includes_type_token(self) -> None:
        assert "LadrunoRCConcrete" in repr(
            LadrunoRCConcrete(**_RC_RAW))  # type: ignore[arg-type]

    def test_is_not_finite_strain(self) -> None:
        assert LadrunoRCConcrete.is_finite_strain is False

    def test_rejects_short_backbone(self) -> None:
        with pytest.raises(ValueError, match="backbone needs >= 2 points"):
            LadrunoRCConcrete(
                E=30e9, nu=0.2, Ce=(0.0,), Cs=(0.0,),
                Te=(0.0, 1e-4), Ts=(0.0, 3e6))

    def test_rejects_mismatched_backbone(self) -> None:
        with pytest.raises(ValueError, match="must share length"):
            LadrunoRCConcrete(
                E=30e9, nu=0.2, Ce=(0.0, -1e-3, -2e-3), Cs=(0.0, -30e6),
                Te=(0.0, 1e-4), Ts=(0.0, 3e6))

    def test_rejects_damage_out_of_range(self) -> None:
        with pytest.raises(ValueError, match=r"damage must be in \[0, 1\)"):
            LadrunoRCConcrete(
                **_RC_RAW, Cd=(0.0, 1.5))  # type: ignore[arg-type]

    def test_rejects_bad_Kc(self) -> None:
        with pytest.raises(ValueError, match=r"Kc must be in \[2/3, 1\]"):
            LadrunoRCConcrete(**_RC_RAW, Kc=0.5)  # type: ignore[arg-type]

    def test_rejects_bad_tangent(self) -> None:
        with pytest.raises(ValueError, match="tangent must be one of"):
            LadrunoRCConcrete(**_RC_RAW, tangent="bogus")  # type: ignore[arg-type]

    def test_rejects_bad_shear_retention(self) -> None:
        with pytest.raises(ValueError, match="shear_retention must be one of"):
            LadrunoRCConcrete(
                **_RC_RAW, shear_retention="bogus")  # type: ignore[arg-type]

    def test_rejects_vc_with_non_positive_c(self) -> None:
        with pytest.raises(ValueError, match="tens_stiff_c must be > 0"):
            LadrunoRCConcrete(
                **_RC_RAW, tens_stiff="vc", tens_stiff_c=0.0)  # type: ignore[arg-type]

    def test_rejects_non_positive_auto_regularization(self) -> None:
        with pytest.raises(ValueError, match="auto_regularization .* must be > 0"):
            LadrunoRCConcrete(
                **_RC_RAW, auto_regularization=0.0)  # type: ignore[arg-type]

    # -- Ladruno fork: -betaC / -crackedNu / -crackGate, vc default 200 --

    def test_tens_stiff_c_none_emits_nothing(self) -> None:
        # tens_stiff_c=None (the apeGmsh default) must NOT emit -tensStiffC,
        # so the build's own "vc" default applies (200 since fork PR #877,
        # 500 before it — see class docstring).
        rec = RecordingEmitter()
        LadrunoRCConcrete(
            **_RC_RAW, tens_stiff="vc")._emit(rec, tag=1)  # type: ignore[arg-type]
        args = rec.calls[0][1]
        assert "-tensStiffC" not in args
        assert "-tensStiff" in args and "vc" in args

    def test_tens_stiff_c_explicit_value_emits(self) -> None:
        # Passing the old default explicitly reproduces the pre-C2 curve.
        rec = RecordingEmitter()
        LadrunoRCConcrete(
            **_RC_RAW, tens_stiff="vc",
            tens_stiff_c=500.0)._emit(rec, tag=1)  # type: ignore[arg-type]
        args = rec.calls[0][1]
        idx = args.index("-tensStiffC")
        assert args[idx + 1] == 500.0

    def test_emit_beta_c_and_cracked_nu(self) -> None:
        rec = RecordingEmitter()
        LadrunoRCConcrete(
            **_RC_RAW, beta_c=189.0,  # type: ignore[arg-type]
            cracked_nu=0.0)._emit(rec, tag=4)
        args = rec.calls[0][1]
        assert args[-4:] == ("-betaC", 189.0, "-crackedNu", 0.0)

    def test_beta_c_and_cracked_nu_default_to_none_and_emit_nothing(self) -> None:
        rec = RecordingEmitter()
        LadrunoRCConcrete(**_RC_RAW)._emit(rec, tag=1)  # type: ignore[arg-type]
        args = rec.calls[0][1]
        assert "-betaC" not in args and "-crackedNu" not in args

    def test_rejects_non_positive_beta_c(self) -> None:
        with pytest.raises(ValueError, match="beta_c must be > 0"):
            LadrunoRCConcrete(**_RC_RAW, beta_c=0.0)  # type: ignore[arg-type]

    def test_rejects_cracked_nu_out_of_range(self) -> None:
        with pytest.raises(ValueError, match=r"cracked_nu must be in \[0, 0.5\)"):
            LadrunoRCConcrete(**_RC_RAW, cracked_nu=0.5)  # type: ignore[arg-type]

    def test_cracked_nu_zero_is_accepted(self) -> None:
        # 0.0 is the MCFT hand-solution value (PV20 finding) and the lower
        # bound of the valid range — must not raise.
        LadrunoRCConcrete(**_RC_RAW, cracked_nu=0.0)  # type: ignore[arg-type]

    @pytest.mark.parametrize("cls", [LadrunoRCConcrete, LadrunoRCFiniteStrain])
    @pytest.mark.parametrize("gate", ["strain", "damage"])
    def test_emit_crack_gate(self, cls: type, gate: str) -> None:
        rec = RecordingEmitter()
        cls(**_RC_RAW, cracked_nu=0.0, crack_gate=gate)._emit(rec, tag=1)
        assert rec.calls[0][1][-4:] == ("-crackedNu", 0.0, "-crackGate", gate)

    @pytest.mark.parametrize("cls", [LadrunoRCConcrete, LadrunoRCFiniteStrain])
    def test_emit_dual_tangent(self, cls: type) -> None:
        rec = RecordingEmitter()
        cls(**_RC_RAW, tangent="dual")._emit(rec, tag=1)
        assert rec.calls[0][1][-1] == "-dualTangent"

    def test_crack_gate_defaults_to_none_and_emits_nothing(self) -> None:
        # What the fork takes without the flag depends on the build.
        rec = RecordingEmitter()
        LadrunoRCConcrete(
            **_RC_RAW, tens_stiff="vc")._emit(rec, tag=1)  # type: ignore[arg-type]
        assert "-crackGate" not in rec.calls[0][1]

    def test_rejects_bad_crack_gate(self) -> None:
        with pytest.raises(ValueError, match="crack_gate must be one of"):
            LadrunoRCConcrete(**_RC_RAW, crack_gate="stress")  # type: ignore[arg-type]

    @pytest.mark.parametrize("cls", [LadrunoRCConcrete, LadrunoRCFiniteStrain])
    def test_from_fc_forwards_the_wall_options(self, cls: type) -> None:
        m = cls.from_fc(38.0, calibration="mc2010", crack_gate="damage",
                        tangent="dual", cracked_nu=0.0, beta_c=170.0)
        assert (m.crack_gate, m.tangent) == ("damage", "dual")


# MPa and mm, with a tension backbone that softens.
_RC_MPA: dict[str, object] = dict(
    E=30e3, nu=0.2,
    Ce=(0.0, -1e-3), Cs=(0.0, -30.0),
    Te=(0.0, 1e-4, 1e-3), Ts=(0.0, 3.0, 0.1),
)


class TestLadrunoRCCrackShearLaw:
    """``crack_shear_law="vc"``: MPa and mm, and what the fork refuses."""

    @staticmethod
    def _vc(**kw: object) -> LadrunoRCConcrete:
        return LadrunoRCConcrete(**{  # type: ignore[arg-type]
            **_RC_MPA, "crack_shear_law": "vc", "crack_spacing": 150.0, **kw})

    @pytest.mark.parametrize("agg", [16.0, 19.0])
    def test_emits_agg_also_at_its_default(self, agg: float) -> None:
        rec = RecordingEmitter()
        self._vc(agg=agg)._emit(rec, tag=1)
        args = rec.calls[0][1]
        i = args.index("-agg")
        assert args[i:] == ("-agg", agg, "-crackSpacing", 150.0,
                            "-crackShearLaw", "vc")

    def test_legacy_is_the_default_and_emits_nothing(self) -> None:
        rec = RecordingEmitter()
        LadrunoRCConcrete(**_RC_MPA)._emit(rec, tag=1)  # type: ignore[arg-type]
        LadrunoRCConcrete(  # type: ignore[arg-type]
            **_RC_MPA, crack_shear_law="legacy")._emit(rec, tag=1)
        assert rec.calls[0] == rec.calls[1]
        assert "-crackShearLaw" not in rec.calls[0][1]
        assert "-agg" not in rec.calls[0][1]

    @pytest.mark.parametrize("kw", [
        {"crack_spacing": 10.0}, {"crack_spacing": 5000.0},
        {"agg": 2.0}, {"agg": 80.0},
        {"E": 5000.0}, {"E": 80000.0},
        {"interlock": True}, {"crack_gate": "damage"}, {"lch": 100.0},
        {"tens_stiff": "vc", "tens_stiff_c": 200.0}, {"beta_floor": 0.6},
        {"implex_alpha": 0.5},
    ])
    def test_accepts(self, kw: dict) -> None:
        self._vc(**kw)

    @pytest.mark.parametrize("kw, word", [
        ({"crack_spacing": 0.0}, "crack_spacing"),
        ({"crack_spacing": 0.0, "lch": 150.0}, "crack_spacing"),
        ({"crack_spacing": 0.15}, "in mm"),
        ({"crack_spacing": 5001.0}, "in mm"),
        ({"crack_spacing": float("nan")}, "in mm"),
        ({"agg": 0.016}, "agg"),
        ({"agg": 81.0}, "agg"),
        ({"implex": True}, "implex"),
        ({"crack_gate": "strain"}, "crack_gate"),
        ({"cyclic": True}, "cyclic"),
        ({"xcrack": True}, "xcrack"),
        ({"deg_kappa": 0.0}, "deg_kappa"),
        ({"deg_slip_ref": 0.02}, "deg_slip_ref"),
        ({"deg_min": 0.2}, "deg_min"),
        ({"shear_retention": "const"}, "shear_retention"),
        ({"shear_retention": "rots"}, "shear_retention"),
        ({"shear_ret_factor": 0.3}, "shear_ret_factor"),
        ({"E": 30e9}, "E in MPa"),
        ({"Cs": (0.0, -4.0)}, "strength in MPa"),
        ({"Cs": (0.0, -130.0)}, "strength in MPa"),
        ({"Ts": (0.0, 3.0, 3.0)}, "softens"),
        # The fork reads the first segment as E times its strain.
        ({"Ce": (0.0, -1e-2)}, "strength in MPa"),                # 300 MPa
        ({"Ce": (0.0, 0.0, 0.0), "Cs": (0.0, 30.0, 30.0)}, "strength in MPa"),
        ({"Te": (0.0, 2e-5, 1e-3), "Ts": (0.0, 3.0, 1.0)}, "softens"),
        # Strains that repeat or go back: it caps the stress there too.
        ({"Ce": (1e-4, 1e-4, 1e-4), "Cs": (3.0, 3.0, 30.0)}, "strength in MPa"),
        ({"Te": (1e-3, 1e-4, 1e-3), "Ts": (3.0, 0.0, 30.0)}, "softens"),
    ])
    def test_refuses_what_the_fork_refuses(self, kw: dict, word: str) -> None:
        with pytest.raises(ValueError, match=r"crack_shear_law='vc' .*" + word):
            self._vc(**kw)

    def test_rejects_an_unknown_law(self) -> None:
        with pytest.raises(ValueError, match="crack_shear_law must be one of"):
            self._vc(crack_shear_law="walraven")

    def test_finite_strain_class_refuses_it(self) -> None:
        with pytest.raises(ValueError, match="LadrunoRCConcrete only"):
            LadrunoRCFiniteStrain(  # type: ignore[arg-type]
                **_RC_MPA, crack_shear_law="vc", crack_spacing=150.0)

    def test_from_fc_and_the_namespace_forward_it(self) -> None:
        kw = dict(E=30e3, nu=0.2, fc=30.0, ft=2.0,
                  crack_shear_law="vc", crack_spacing=150.0)
        assert LadrunoRCConcrete.from_fc(  # type: ignore[arg-type]
            **kw).crack_shear_law == "vc"
        m = _stub_bridge().nDMaterial.LadrunoRCConcrete(**kw)  # type: ignore[arg-type]
        assert (m.crack_shear_law, m.crack_spacing) == ("vc", 150.0)
        with pytest.raises(ValueError, match="needs crack_spacing"):
            _stub_bridge().nDMaterial.LadrunoRCConcrete(  # type: ignore[arg-type]
                **{**kw, "crack_spacing": 0.0})


class TestLadrunoRCFiniteStrain:
    def test_emits_finite_token(self) -> None:
        rec = RecordingEmitter()
        LadrunoRCFiniteStrain(**_RC_RAW)._emit(rec, tag=1)  # type: ignore[arg-type]
        assert rec.calls[0][1][0] == "LadrunoRCFiniteStrain"

    def test_is_finite_strain(self) -> None:
        assert LadrunoRCFiniteStrain.is_finite_strain is True

    def test_from_fc_returns_finite_subclass(self) -> None:
        m = LadrunoRCFiniteStrain.from_fc(E=30e9, nu=0.2, fc=30e6)
        assert isinstance(m, LadrunoRCFiniteStrain)
        assert m._type == "LadrunoRCFiniteStrain"

    def test_shares_validation_with_rc(self) -> None:
        with pytest.raises(ValueError, match="backbone needs >= 2 points"):
            LadrunoRCFiniteStrain(
                E=30e9, nu=0.2, Ce=(0.0,), Cs=(0.0,),
                Te=(0.0, 1e-4), Ts=(0.0, 3e6))

    def test_shares_cracked_nu_and_beta_c_with_rc(self) -> None:
        # Same Ladruno C2 flags, same base class -> same emit + validation.
        rec = RecordingEmitter()
        LadrunoRCFiniteStrain(
            **_RC_RAW, beta_c=170.0,  # type: ignore[arg-type]
            cracked_nu=0.1)._emit(rec, tag=5)
        args = rec.calls[0][1]
        assert args[0] == "LadrunoRCFiniteStrain"
        assert args[-4:] == ("-betaC", 170.0, "-crackedNu", 0.1)
        with pytest.raises(ValueError, match="beta_c must be > 0"):
            LadrunoRCFiniteStrain(**_RC_RAW, beta_c=-1.0)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# is_finite_strain marker (mirrors the fork's FiniteStrainNDMaterial base)
# ---------------------------------------------------------------------------

class TestFiniteStrainMarker:
    def test_finite_strain_materials_are_marked(self) -> None:
        assert LogStrain.is_finite_strain is True
        assert LadrunoJ2Finite.is_finite_strain is True
        assert InitDefGrad.is_finite_strain is True
        assert LadrunoRCFiniteStrain.is_finite_strain is True

    def test_small_strain_materials_are_not_marked(self) -> None:
        # StagedStrain is the *small-strain* staged wrapper (setTrialStrain),
        # NOT a FiniteStrainNDMaterial — it must stay unmarked.
        assert StagedStrain.is_finite_strain is False
        assert ElasticIsotropic.is_finite_strain is False
        assert LadrunoJ2.is_finite_strain is False
        assert LadrunoConcrete3D.is_finite_strain is False
        assert LadrunoRCConcrete.is_finite_strain is False


# ---------------------------------------------------------------------------
# Cross-cutting: namespace-level integration with the bridge
# ---------------------------------------------------------------------------

def _stub_bridge() -> apeSees:
    """Construct an :class:`apeSees` with a MagicMock FEM stand-in."""
    return apeSees(cast("object", MagicMock(name="FEMData")))  # type: ignore[arg-type]


class TestNDMaterialNamespace:
    """Verify the typed namespace methods register and tag correctly."""

    def test_ElasticIsotropic_via_namespace_returns_typed_instance(
        self,
    ) -> None:
        ops = _stub_bridge()
        m = ops.nDMaterial.ElasticIsotropic(E=30e9, nu=0.2, rho=2400.0)
        assert isinstance(m, ElasticIsotropic)
        assert ops.tag_for(m) == 1

    def test_J2Plasticity_via_namespace_returns_typed_instance(self) -> None:
        ops = _stub_bridge()
        m = ops.nDMaterial.J2Plasticity(
            K=1.65e8, G=7.5e7,
            sig0=5.0e5, sigInf=7.0e5,
            delta=0.1, H=1.0e6,
        )
        assert isinstance(m, J2Plasticity)
        assert ops.tag_for(m) == 1

    def test_DruckerPrager_via_namespace_returns_typed_instance(self) -> None:
        ops = _stub_bridge()
        m = ops.nDMaterial.DruckerPrager(
            K=80e6, G=60e6, sigmaY=20e3,
            rho=0.0, rhoBar=0.0,
            Kinf=0.0, Ko=0.0,
            delta1=0.0, delta2=0.0,
            H=0.0, theta=1.0,
        )
        assert isinstance(m, DruckerPrager)
        assert ops.tag_for(m) == 1

    def test_distinct_nd_materials_get_distinct_tags(self) -> None:
        ops = _stub_bridge()
        m1 = ops.nDMaterial.ElasticIsotropic(E=30e9, nu=0.2)
        m2 = ops.nDMaterial.ElasticIsotropic(E=200e9, nu=0.3)
        assert ops.tag_for(m1) == 1
        assert ops.tag_for(m2) == 2

    def test_LadrunoJ2_via_namespace_returns_typed_instance(self) -> None:
        ops = _stub_bridge()
        m = ops.nDMaterial.LadrunoJ2(
            K=1.65e8, G=7.5e7, sig0=450.0, Qinf=265.0, b=16.93, Hiso=129.24,
            backstresses=[(20000.0, 200.0)],
        )
        assert isinstance(m, LadrunoJ2)
        assert m.backstresses == ((20000.0, 200.0),)
        assert ops.tag_for(m) == 1

    def test_LadrunoJ2Finite_via_namespace_returns_typed_instance(self) -> None:
        ops = _stub_bridge()
        m = ops.nDMaterial.LadrunoJ2Finite(K=1.65e8, G=7.5e7, sig0=450.0)
        assert isinstance(m, LadrunoJ2Finite)
        assert ops.tag_for(m) == 1

    def test_LogStrain_wraps_and_inner_tagged_first(self) -> None:
        ops = _stub_bridge()
        inner = ops.nDMaterial.LadrunoJ2(K=1.65e8, G=7.5e7, sig0=450.0)
        wrapped = ops.nDMaterial.LogStrain(inner=inner)
        assert isinstance(wrapped, LogStrain)
        assert ops.tag_for(inner) == 1
        assert ops.tag_for(wrapped) == 2

    def test_LogStrain_accepts_inner_by_name(self) -> None:
        ops = _stub_bridge()
        ops.nDMaterial.LadrunoJ2(K=1.65e8, G=7.5e7, sig0=450.0, name="steel")
        wrapped = ops.nDMaterial.LogStrain(inner="steel")
        assert isinstance(wrapped, LogStrain)

    def test_InitDefGrad_wraps_finite_inner(self) -> None:
        ops = _stub_bridge()
        finite = ops.nDMaterial.LadrunoJ2Finite(K=1.65e8, G=7.5e7, sig0=450.0)
        wrapped = ops.nDMaterial.InitDefGrad(inner=finite)
        assert isinstance(wrapped, InitDefGrad)
        assert ops.tag_for(finite) == 1
        assert ops.tag_for(wrapped) == 2

    def test_StagedStrain_wraps_inner(self) -> None:
        ops = _stub_bridge()
        inner = ops.nDMaterial.ElasticIsotropic(E=30e9, nu=0.2)
        wrapped = ops.nDMaterial.StagedStrain(inner=inner)
        assert isinstance(wrapped, StagedStrain)
        assert ops.tag_for(wrapped) == 2

    def test_LadrunoConcrete3D_via_namespace_returns_typed_instance(
        self,
    ) -> None:
        ops = _stub_bridge()
        m = ops.nDMaterial.LadrunoConcrete3D(
            E=30e9, nu=0.2, fc=30e6, ft=3e6, Gf=120.0, Gc=12000.0)
        assert isinstance(m, LadrunoConcrete3D)
        assert ops.tag_for(m) == 1

    def test_LadrunoRCConcrete_via_namespace_builds_backbone(self) -> None:
        ops = _stub_bridge()
        # Exercise a deep flag (agg) to confirm the full surface forwards.
        m = ops.nDMaterial.LadrunoRCConcrete(
            E=30e9, nu=0.2, fc=30e6, interlock=True, agg=20.0,
            crack_spacing=0.2, crack_gate="damage", tangent="dual",
            implex_control=(0.05, 0.01))
        assert isinstance(m, LadrunoRCConcrete)
        assert len(m.Ce) >= 2 and m.interlock is True
        assert m.agg == 20.0 and m.implex_control == (0.05, 0.01)
        assert (m.crack_gate, m.tangent) == ("damage", "dual")
        assert ops.tag_for(m) == 1

    def test_LadrunoRCFiniteStrain_via_namespace_returns_typed_instance(
        self,
    ) -> None:
        ops = _stub_bridge()
        m = ops.nDMaterial.LadrunoRCFiniteStrain(
            E=30e9, nu=0.2, fc=30e6, crack_gate="damage", tangent="dual")
        assert isinstance(m, LadrunoRCFiniteStrain)
        assert m.is_finite_strain is True
        assert (m.crack_gate, m.tangent) == ("damage", "dual")
        assert ops.tag_for(m) == 1

    def test_LadrunoCohesiveHingeBiaxial_via_namespace(self) -> None:
        ops = _stub_bridge()
        m = ops.nDMaterial.LadrunoCohesiveHingeBiaxial(
            Mcz=5e5, Gfz=1200.0, Mcy=3e5, Gfy=900.0)
        assert isinstance(m, LadrunoCohesiveHingeBiaxial)
        assert ops.tag_for(m) == 1

    def test_LadrunoSANISAND_via_namespace_returns_typed_instance(
        self,
    ) -> None:
        ops = _stub_bridge()
        # _LS_KWARGS is defined below with the other SANISAND constants;
        # module-level names resolve at call time.
        m = ops.nDMaterial.LadrunoSANISAND(
            **_LS_KWARGS, p_residual=1.01, p_min=0.0101)
        assert isinstance(m, LadrunoSANISAND)
        assert m.p_residual == 1.01
        assert m.p_min == 0.0101
        assert m.honor_tol_r is False
        assert ops.tag_for(m) == 1

    def test_LadrunoSANISAND_p_re_is_reachable_via_namespace(self) -> None:
        # A field added to the dataclass alone is invisible through the
        # namespace's hand-spelled signature -- same rationale as the
        # implex seam test below.
        ops = _stub_bridge()
        m = ops.nDMaterial.LadrunoSANISAND(**_LS_KWARGS, p_re=1.0)
        assert isinstance(m, LadrunoSANISAND)
        assert m.p_re == 1.0

    def test_LadrunoSANISAND_implex_seam_is_reachable_via_namespace(
        self,
    ) -> None:
        # A field on the primitive is NOT the same as a field a user can
        # set: ops.nDMaterial.* has an exhaustive explicit signature and
        # forwards field by field, so a field added to the dataclass alone
        # is invisible to every deck written through the namespace -- the
        # way every deck in the docs is written.  ADR 92 P2-9.
        ops = _stub_bridge()
        m = ops.nDMaterial.LadrunoSANISAND(
            **_LS_KWARGS,
            implex=True, implex_control=(1e-4, 0.5),
            implex_factor="controlIter")
        assert m.implex is True
        assert m.implex_control == (1e-4, 0.5)
        assert m.implex_factor == "controlIter"
        # ... and the round trip reaches the deck, not just the object.
        rec = RecordingEmitter()
        m._emit(rec, tag=3)
        assert rec.calls[0][1][-6:] == (
            "-implex", "-implexControl", 1e-4, 0.5,
            "-implexFactor", "controlIter")


# ---------------------------------------------------------------------------
# LadrunoCohesiveHingeBiaxial (Ladruno fork — coupled Mz-My hinge, ND 33004)
# ---------------------------------------------------------------------------

class TestLadrunoCohesiveHingeBiaxial:
    def test_emit_minimal(self) -> None:
        rec = RecordingEmitter()
        LadrunoCohesiveHingeBiaxial(
            Mcz=5e5, Gfz=1200.0, Mcy=3e5, Gfy=900.0)._emit(rec, tag=1)
        assert rec.calls == [
            ("nDMaterial",
             ("LadrunoCohesiveHingeBiaxial", 1, 5e5, 1200.0, 3e5, 900.0), {}),
        ]

    def test_emit_with_options(self) -> None:
        rec = RecordingEmitter()
        LadrunoCohesiveHingeBiaxial(
            Mcz=5e5, Gfz=1200.0, Mcy=3e5, Gfy=900.0,
            softening="linear", penalty_ratio=500.0, bk_eta=2.0,
            pm=(2.5e6, 1.5), implex=True,
        )._emit(rec, tag=2)
        assert rec.calls[0][1] == (
            "LadrunoCohesiveHingeBiaxial", 2, 5e5, 1200.0, 3e5, 900.0,
            "-linear", "-penaltyRatio", 500.0, "-bk", 2.0,
            "-pm", 2.5e6, 1.5, "-implex",
        )

    def test_emit_with_scalar_pm(self) -> None:
        rec = RecordingEmitter()
        LadrunoCohesiveHingeBiaxial(
            Mcz=5e5, Gfz=1200.0, Mcy=3e5, Gfy=900.0, pm=2.0e6,
        )._emit(rec, tag=3)
        assert rec.calls[0][1] == (
            "LadrunoCohesiveHingeBiaxial", 3, 5e5, 1200.0, 3e5, 900.0,
            "-pm", 2.0e6,
        )

    @pytest.mark.parametrize("bad_pm", [0.0, -1.0, (0.0, 1.0), (1e6, float("nan"))])
    def test_rejects_bad_pm(self, bad_pm: float | tuple[float, float]) -> None:
        with pytest.raises(ValueError, match="pm"):
            LadrunoCohesiveHingeBiaxial(
                Mcz=5e5, Gfz=1200.0, Mcy=3e5, Gfy=900.0, pm=bad_pm)

    def test_pm_bal_emitted(self) -> None:
        rec = RecordingEmitter()
        LadrunoCohesiveHingeBiaxial(
            Mcz=5e5, Gfz=1200.0, Mcy=3e5, Gfy=900.0,
            pm_bal=(5.0e6, 1.2e6, 1.8e6, 2.1),
        )._emit(rec, tag=4)
        assert rec.calls[0][1] == (
            "LadrunoCohesiveHingeBiaxial", 4, 5e5, 1200.0, 3e5, 900.0,
            "-pmBal", 5.0e6, 1.2e6, 1.8e6, 2.1,
        )

    @pytest.mark.parametrize("bad_pm_bal", [
        (0.0, 1.2e6, 1.8e6, 2.1),
        (5.0e6, 0.0, 1.8e6, 2.1),
        (5.0e6, 1.2e6, -1.0, 2.1),
        (5.0e6, 1.2e6, 5.5e6, 2.1),
        (5.0e6, 1.2e6, 1.8e6, 0.9),
    ])
    def test_rejects_bad_pm_bal(
        self, bad_pm_bal: tuple[float, float, float, float],
    ) -> None:
        with pytest.raises(ValueError, match="pm_bal"):
            LadrunoCohesiveHingeBiaxial(
                Mcz=5e5, Gfz=1200.0, Mcy=3e5, Gfy=900.0, pm_bal=bad_pm_bal)

    def test_dependencies_is_empty(self) -> None:
        assert LadrunoCohesiveHingeBiaxial(
            Mcz=1.0, Gfz=1.0, Mcy=1.0, Gfy=1.0).dependencies() == ()

    def test_is_not_finite_strain(self) -> None:
        assert LadrunoCohesiveHingeBiaxial.is_finite_strain is False

    @pytest.mark.parametrize("field", ["Mcz", "Gfz", "Mcy", "Gfy"])
    def test_rejects_non_positive(self, field: str) -> None:
        kwargs = {"Mcz": 5e5, "Gfz": 1200.0, "Mcy": 3e5, "Gfy": 900.0}
        kwargs[field] = 0.0
        with pytest.raises(ValueError, match=f"{field} must be > 0"):
            LadrunoCohesiveHingeBiaxial(**kwargs)

    def test_rejects_bad_bk_eta(self) -> None:
        with pytest.raises(ValueError, match="bk_eta must be > 0"):
            LadrunoCohesiveHingeBiaxial(
                Mcz=5e5, Gfz=1200.0, Mcy=3e5, Gfy=900.0, bk_eta=0.0)




# ---------------------------------------------------------------------------
# ManzariDafalias / SAniSandMS (vanilla SANISAND critical-state sand)
# ---------------------------------------------------------------------------

#: Toyoura sand (Dafalias & Manzari 2004, Table 1), stresses in kPa.
_MD_KWARGS = {
    "G0": 125.0, "nu": 0.05, "e_init": 0.80, "Mc": 1.25, "c": 0.712,
    "lambda_c": 0.019, "e0": 0.934, "ksi": 0.7, "P_atm": 101.3, "m": 0.01,
    "h0": 7.05, "Ch": 0.968, "nb": 1.1, "A0": 0.704, "nd": 3.5,
    "z_max": 4.0, "cz": 600.0, "rho": 1.6,
}

#: The required-block arg tuple ``_MD_KWARGS`` must emit, in order.
_MD_REQUIRED = (
    125.0, 0.05, 0.80, 1.25, 0.712, 0.019, 0.934, 0.7, 101.3, 0.01,
    7.05, 0.968, 1.1, 0.704, 3.5, 4.0, 600.0, 1.6,
)

#: Same base set with the memory-surface trio in place of the fabric pair.
_MS_KWARGS = {
    "G0": 125.0, "nu": 0.05, "e_init": 0.80, "Mc": 1.25, "c": 0.712,
    "lambda_c": 0.019, "e0": 0.934, "ksi": 0.7, "P_atm": 101.3, "m": 0.01,
    "h0": 7.05, "Ch": 0.968, "nb": 1.1, "A0": 0.704, "nd": 3.5,
    "zeta": 0.0005, "mu0": 260.0, "beta": 1.0, "rho": 1.6,
}

_MS_REQUIRED = (
    125.0, 0.05, 0.80, 1.25, 0.712, 0.019, 0.934, 0.7, 101.3, 0.01,
    7.05, 0.968, 1.1, 0.704, 3.5, 0.0005, 260.0, 1.0, 1.6,
)

#: Gorini's calibrated set (ADR 86 §6), stresses in kPa — the fork's own
#: verification deck for LadrunoSANISAND.  P_atm = 101.0 exactly: the
#: D_factor repair (ADR-86 D5b) is a no-op there and only there.
_LS_KWARGS = {
    "G0": 264.32, "nu": 0.3129, "e_init": 0.6944, "Mc": 1.33090, "c": 0.71,
    "lambda_c": 0.027, "e0": 0.83, "ksi": 0.45, "P_atm": 101.0, "m": 0.005,
    "h0": 1.3, "Ch": 0.968, "nb": 3.5, "A0": 0.05, "nd": 5.75,
    "z_max": 12.5, "cz": 1100.0, "rho": 2.0,
}

#: The 18 positionals ``_LS_KWARGS`` must emit, in DECK order — a literal
#: tuple on purpose (never derived from ``dataclasses.fields``): a field
#: reorder would still type-check and round-trip while silently permuting
#: the deck.
_LS_REQUIRED = (
    264.32, 0.3129, 0.6944, 1.33090, 0.71, 0.027, 0.83, 0.45, 101.0, 0.005,
    1.3, 0.968, 3.5, 0.05, 5.75, 12.5, 1100.0, 2.0,
)

#: The 5-argument tail at its defaults. Unlike ManzariDafalias's, it is
#: ALWAYS written: the fork parser's ``$TanType`` default moved 0 -> 2
#: (fork PR #792) while vanilla's stayed 0, so an omitted tail would make
#: the tangent a property of the build rather than of the deck.
_LS_TAIL_DEFAULT = (1, 2, 1, 1e-7, 1e-7)

#: The always-emitted flag block at its defaults (p_min resolved from
#: ``P_atm = 101.0``).
_LS_FLAGS_DEFAULT = (
    "-Presidual", 0.0, "-Pmin", 1.0e-3 * 101.0, "-honorTolR", 0,
)

#: The same flag block with ``p_re=1.0`` opted in — ``-pRe`` sits between
#: ``-Presidual`` and ``-Pmin``, per the fork guide's synopsis ordering.
_LS_FLAGS_WITH_PRE = (
    "-Presidual", 0.0, "-pRe", 1.0, "-Pmin", 1.0e-3 * 101.0, "-honorTolR", 0,
)


class TestManzariDafalias:
    def test_defaults(self) -> None:
        m = ManzariDafalias(**_MD_KWARGS)
        assert (m.int_scheme, m.tan_type, m.jaco_type) == (1, 0, 1)
        assert (m.tol_f, m.tol_r) == (1e-7, 1e-7)

    def test_emit_bare_omits_the_optional_tail(self) -> None:
        rec = RecordingEmitter()
        ManzariDafalias(**_MD_KWARGS)._emit(rec, tag=7)
        assert rec.calls == [
            ("nDMaterial", ("ManzariDafalias", 7) + _MD_REQUIRED, {}),
        ]

    def test_emit_full_optional_tail(self) -> None:
        rec = RecordingEmitter()
        ManzariDafalias(
            **_MD_KWARGS,
            int_scheme=45, tan_type=1, jaco_type=0,
            tol_f=1e-8, tol_r=1e-9,
        )._emit(rec, tag=2)
        assert rec.calls[0][1] == (
            ("ManzariDafalias", 2) + _MD_REQUIRED + (45, 1, 0, 1e-8, 1e-9)
        )

    def test_one_changed_optional_emits_all_five(self) -> None:
        rec = RecordingEmitter()
        ManzariDafalias(**_MD_KWARGS, tol_f=1e-9)._emit(rec, tag=3)
        assert rec.calls[0][1] == (
            ("ManzariDafalias", 3) + _MD_REQUIRED + (1, 0, 1, 1e-9, 1e-7)
        )

    def test_explicit_defaults_still_omit_the_tail(self) -> None:
        rec = RecordingEmitter()
        ManzariDafalias(
            **_MD_KWARGS, int_scheme=1, tan_type=0, jaco_type=1,
            tol_f=1e-7, tol_r=1e-7,
        )._emit(rec, tag=4)
        assert rec.calls[0][1] == ("ManzariDafalias", 4) + _MD_REQUIRED

    @pytest.mark.parametrize("scheme", [3, 5])
    def test_uncontrolled_schemes_warn(self, scheme: int) -> None:
        with pytest.warns(SanisandIntegrationWarning, match="error control"):
            ManzariDafalias(**_MD_KWARGS, int_scheme=scheme)

    @pytest.mark.parametrize("scheme", [1, 45])
    def test_error_controlled_schemes_do_not_warn(self, scheme: int) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error", SanisandIntegrationWarning)
            ManzariDafalias(**_MD_KWARGS, int_scheme=scheme)

    def test_rejects_unknown_int_scheme(self) -> None:
        with pytest.raises(ValueError, match="int_scheme must be one of"):
            ManzariDafalias(**_MD_KWARGS, int_scheme=10)

    def test_rejects_non_positive_G0(self) -> None:
        with pytest.raises(ValueError, match="G0 must be > 0"):
            ManzariDafalias(**{**_MD_KWARGS, "G0": 0.0})

    def test_rejects_nu_at_one_half(self) -> None:
        with pytest.raises(ValueError, match=r"nu must be in \[0, 0.5\)"):
            ManzariDafalias(**{**_MD_KWARGS, "nu": 0.5})

    def test_dependencies_is_empty(self) -> None:
        assert ManzariDafalias(**_MD_KWARGS).dependencies() == ()


class TestSAniSandMS:
    def test_defaults(self) -> None:
        m = SAniSandMS(**_MS_KWARGS)
        assert (m.int_scheme, m.tan_type, m.jaco_type) == (3, 2, 1)
        assert (m.tol_f, m.tol_r) == (1e-7, 1e-7)

    def test_emit_bare_omits_the_optional_tail(self) -> None:
        rec = RecordingEmitter()
        SAniSandMS(**_MS_KWARGS)._emit(rec, tag=8)
        assert rec.calls == [
            ("nDMaterial", ("SAniSandMS", 8) + _MS_REQUIRED, {}),
        ]

    def test_emit_full_optional_tail(self) -> None:
        rec = RecordingEmitter()
        SAniSandMS(
            **_MS_KWARGS, int_scheme=1, tan_type=0, jaco_type=0, tol_f=1e-8,
        )._emit(rec, tag=2)
        assert rec.calls[0][1] == (
            ("SAniSandMS", 2) + _MS_REQUIRED + (1, 0, 0, 1e-8, 1e-7)
        )

    def test_one_changed_optional_emits_all_five(self) -> None:
        rec = RecordingEmitter()
        SAniSandMS(**_MS_KWARGS, int_scheme=1)._emit(rec, tag=3)
        assert rec.calls[0][1] == (
            ("SAniSandMS", 3) + _MS_REQUIRED + (1, 2, 1, 1e-7, 1e-7)
        )

    @pytest.mark.parametrize("scheme", [0, 2, 4, 5, 6, 7, 8, 9])
    def test_rejects_unusable_int_schemes(self, scheme: int) -> None:
        with pytest.raises(ValueError, match="int_scheme must be 1"):
            SAniSandMS(**_MS_KWARGS, int_scheme=scheme)

    @pytest.mark.parametrize("scheme", [1, 3])
    def test_accepts_the_two_real_int_schemes(self, scheme: int) -> None:
        assert SAniSandMS(**_MS_KWARGS, int_scheme=scheme).int_scheme == scheme

    def test_rejects_non_default_tol_r(self) -> None:
        with pytest.raises(NotImplementedError, match="tol_r is not honoured"):
            SAniSandMS(**_MS_KWARGS, tol_r=1e-9)

    def test_accepts_the_default_tol_r(self) -> None:
        assert SAniSandMS(**_MS_KWARGS, tol_r=1e-7).tol_r == 1e-7

    def test_rejects_non_positive_Mc(self) -> None:
        with pytest.raises(ValueError, match="Mc must be > 0"):
            SAniSandMS(**{**_MS_KWARGS, "Mc": 0.0})

    def test_rejects_negative_rho(self) -> None:
        with pytest.raises(ValueError, match="rho must be >= 0"):
            SAniSandMS(**{**_MS_KWARGS, "rho": -1.0})

    def test_dependencies_is_empty(self) -> None:
        assert SAniSandMS(**_MS_KWARGS).dependencies() == ()


class TestLadrunoSANISAND:
    """ADR 86 acceptance §5.1 — U1..U8 plus the family carry-overs."""

    def test_defaults(self) -> None:
        m = LadrunoSANISAND(**_LS_KWARGS)
        # tan_type=2 (CONSISTENT), not ManzariDafalias's 0 (elastic): the
        # elastic tangent turns `algorithm Newton` into modified Newton
        # (fork measured 800 vs 283 iterations on a drained triaxial).
        assert (m.int_scheme, m.tan_type, m.jaco_type) == (1, 2, 1)
        assert (m.tol_f, m.tol_r) == (1e-7, 1e-7)
        assert m.p_residual == 0.0
        assert m.p_re == 0.0
        assert m.p_min is None
        assert m.honor_tol_r is False

    # U1 + U7: 18 positionals in deck order (literal tuple), then the
    # tail — written even at its defaults, unlike ManzariDafalias's —
    # then the three flags in order, even at their defaults.
    def test_emit_default_is_positionals_tail_then_flags(self) -> None:
        rec = RecordingEmitter()
        LadrunoSANISAND(**_LS_KWARGS)._emit(rec, tag=7)
        assert rec.calls == [
            ("nDMaterial",
             ("LadrunoSANISAND", 7) + _LS_REQUIRED + _LS_TAIL_DEFAULT
             + _LS_FLAGS_DEFAULT, {}),
        ]

    # U2: the tail is all-or-nothing — a partial tail would misalign every
    # argument after the gap.
    @pytest.mark.parametrize(
        "field,value",
        [
            ("int_scheme", 45),
            ("tan_type", 0),
            ("tan_type", 1),
            ("jaco_type", 0),
            ("tol_f", 1e-8),
            ("tol_r", 1e-9),
        ],
    )
    def test_one_changed_tail_field_emits_all_five(
        self, field: str, value: "int | float"
    ) -> None:
        rec = RecordingEmitter()
        LadrunoSANISAND(**_LS_KWARGS, **{field: value})._emit(rec, tag=2)
        tail = {
            "int_scheme": 1, "tan_type": 2, "jaco_type": 1,
            "tol_f": 1e-7, "tol_r": 1e-7,
        }
        tail[field] = value
        assert rec.calls[0][1] == (
            ("LadrunoSANISAND", 2) + _LS_REQUIRED
            + (tail["int_scheme"], tail["tan_type"], tail["jaco_type"],
               tail["tol_f"], tail["tol_r"])
            + _LS_FLAGS_DEFAULT
        )

    # The tail is never omitted — not at our defaults, not at vanilla's.
    # Leaving it to the parser would mean the same deck integrates
    # differently on a pre- vs post-#792 fork build.
    def test_explicit_defaults_still_write_the_tail(self) -> None:
        rec = RecordingEmitter()
        LadrunoSANISAND(
            **_LS_KWARGS, int_scheme=1, tan_type=2, jaco_type=1,
            tol_f=1e-7, tol_r=1e-7,
        )._emit(rec, tag=4)
        assert rec.calls[0][1] == (
            ("LadrunoSANISAND", 4) + _LS_REQUIRED + _LS_TAIL_DEFAULT
            + _LS_FLAGS_DEFAULT
        )

    def test_vanilla_tail_values_are_written_not_omitted(self) -> None:
        rec = RecordingEmitter()
        LadrunoSANISAND(
            **_LS_KWARGS, int_scheme=1, tan_type=0, jaco_type=1,
            tol_f=1e-7, tol_r=1e-7,
        )._emit(rec, tag=4)
        assert rec.calls[0][1] == (
            ("LadrunoSANISAND", 4) + _LS_REQUIRED + (1, 0, 1, 1e-7, 1e-7)
            + _LS_FLAGS_DEFAULT
        )

    # U3: every -flag token sits after every numeric positional — a
    # positional after a flag is a hard parse error in OPS_LadrunoSANISAND.
    @pytest.mark.parametrize("extra,n_positionals", [({}, 23), ({"tol_f": 1e-9}, 23)])
    def test_flag_tokens_follow_every_positional(
        self, extra: dict, n_positionals: int
    ) -> None:
        rec = RecordingEmitter()
        LadrunoSANISAND(**_LS_KWARGS, **extra)._emit(rec, tag=1)
        args = rec.calls[0][1]
        flag_idx = [
            i for i, a in enumerate(args)
            if isinstance(a, str) and a.startswith("-")
        ]
        # (mat_type, tag) occupy indices 0-1; positionals end at
        # 1 + n_positionals; the first flag token comes right after.
        assert min(flag_idx) == 2 + n_positionals
        assert flag_idx == [2 + n_positionals + k for k in (0, 2, 4)]

    # U4: p_min=None resolves to the number IN THE EMITTER — never the
    # fork's -1 run-time sentinel, never None.
    def test_p_min_none_emits_the_resolved_number(self) -> None:
        rec = RecordingEmitter()
        LadrunoSANISAND(**_LS_KWARGS)._emit(rec, tag=1)
        args = rec.calls[0][1]
        assert args[args.index("-Pmin") + 1] == 1.0e-3 * 101.0
        assert None not in args
        assert -1.0 not in args

    def test_explicit_p_min_emits_as_given(self) -> None:
        rec = RecordingEmitter()
        LadrunoSANISAND(**_LS_KWARGS, p_min=1.0e-4 * 101.0)._emit(rec, tag=1)
        args = rec.calls[0][1]
        assert args[args.index("-Pmin") + 1] == 1.0e-4 * 101.0

    def test_honor_tol_r_true_emits_one(self) -> None:
        rec = RecordingEmitter()
        LadrunoSANISAND(**_LS_KWARGS, honor_tol_r=True)._emit(rec, tag=1)
        args = rec.calls[0][1]
        assert args[args.index("-honorTolR") + 1] == 1

    # U5: refuse, never clamp.
    def test_rejects_p_min_zero(self) -> None:
        with pytest.raises(ValueError, match="p_min must be > 0"):
            LadrunoSANISAND(**_LS_KWARGS, p_min=0.0)

    def test_rejects_negative_p_residual(self) -> None:
        with pytest.raises(ValueError, match="p_residual must be >= 0"):
            LadrunoSANISAND(**_LS_KWARGS, p_residual=-1.0)

    # p_re (fork PR #842) — the elastic-only stiffness floor. Default 0.0
    # must stay byte-identical to a deck built before this field existed.
    def test_p_re_unset_matches_default_golden(self) -> None:
        rec = RecordingEmitter()
        LadrunoSANISAND(**_LS_KWARGS)._emit(rec, tag=7)
        assert rec.calls == [
            ("nDMaterial",
             ("LadrunoSANISAND", 7) + _LS_REQUIRED + _LS_TAIL_DEFAULT
             + _LS_FLAGS_DEFAULT, {}),
        ]

    def test_p_re_explicit_zero_matches_default_golden(self) -> None:
        rec = RecordingEmitter()
        LadrunoSANISAND(**_LS_KWARGS, p_re=0.0)._emit(rec, tag=7)
        assert rec.calls == [
            ("nDMaterial",
             ("LadrunoSANISAND", 7) + _LS_REQUIRED + _LS_TAIL_DEFAULT
             + _LS_FLAGS_DEFAULT, {}),
        ]

    # Token position: -pRe sits between -Presidual and -Pmin, and no
    # positional follows any flag (a hard parse error in OPS_LadrunoSANISAND).
    def test_p_re_positive_emits_between_presidual_and_pmin(self) -> None:
        rec = RecordingEmitter()
        LadrunoSANISAND(**_LS_KWARGS, p_re=1.0)._emit(rec, tag=7)
        assert rec.calls == [
            ("nDMaterial",
             ("LadrunoSANISAND", 7) + _LS_REQUIRED + _LS_TAIL_DEFAULT
             + _LS_FLAGS_WITH_PRE, {}),
        ]
        args = rec.calls[0][1]
        flag_idx = [
            i for i, a in enumerate(args)
            if isinstance(a, str) and a.startswith("-")
        ]
        # 23 positionals (18 + 5-tail) at indices 2..24; the flag tail now
        # carries 4 flags (was 3) at indices shifted by the extra -pRe pair.
        assert min(flag_idx) == 25
        assert flag_idx == [25 + 2 * k for k in range(4)]

    def test_rejects_negative_p_re(self) -> None:
        with pytest.raises(ValueError, match="p_re must be >= 0"):
            LadrunoSANISAND(**_LS_KWARGS, p_re=-1.0)

    def test_rejects_negative_p_re_message_names_stiffness(self) -> None:
        # It is a STIFFNESS floor, unlike p_residual (a strength one) --
        # the refusal message must not be mistaken for the other one.
        with pytest.raises(ValueError, match="STIFFNESS"):
            LadrunoSANISAND(**_LS_KWARGS, p_re=-1.0)

    def test_p_re_above_tenth_p_atm_warns(self) -> None:
        with pytest.warns(SanisandIntegrationWarning, match="0.1\\*P_atm"):
            LadrunoSANISAND(**_LS_KWARGS, p_re=0.5 * 101.0)

    def test_p_re_at_or_below_resolved_p_min_warns(self) -> None:
        # p_min resolves to 1.0e-3*P_atm = 0.101 here; p_re == p_min is the
        # boundary case the fork's own NOTE covers ("<=", not "<").
        with pytest.warns(SanisandIntegrationWarning, match="p_min"):
            LadrunoSANISAND(**_LS_KWARGS, p_re=1.0e-3 * 101.0)

    def test_p_re_between_p_min_and_tenth_p_atm_is_silent(self) -> None:
        # Default P_atm=101.0, default p_min resolves to 0.101; p_re=1.0
        # is above p_min and well under 0.1*P_atm=10.1 -- the documented
        # pairing the fork parser accepts silently.
        with warnings.catch_warnings():
            warnings.simplefilter("error", SanisandIntegrationWarning)
            LadrunoSANISAND(**_LS_KWARGS, p_re=1.0)

    # U6: honor_tol_r is read at exactly one site, inside ModifiedEuler();
    # schemes that do not route there make it a silent no-op — warn.
    # (45 skips ModifiedEuler; 0, 1 and 2 reach it — 2 conditionally, via
    # BackwardEuler_CPPM's fallback to ModifiedEuler on non-convergence or
    # ladder exhaustion (fork #845).  3/5 would ALSO raise the dead-scheme
    # warning, so they stay out of this test.)
    @pytest.mark.parametrize("scheme", [45])
    def test_honor_tol_r_warns_when_scheme_skips_modified_euler(
        self, scheme: int
    ) -> None:
        with pytest.warns(SanisandIntegrationWarning, match="NO EFFECT"):
            LadrunoSANISAND(**_LS_KWARGS, int_scheme=scheme, honor_tol_r=True)

    @pytest.mark.parametrize("scheme", [0, 1, 2])
    def test_honor_tol_r_silent_when_scheme_reaches_modified_euler(
        self, scheme: int
    ) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error", SanisandIntegrationWarning)
            LadrunoSANISAND(**_LS_KWARGS, int_scheme=scheme, honor_tol_r=True)

    # WP-108 / fork #845: the predicate itself, independent of the warnings
    # it feeds.  2 reaches ModifiedEuler CONDITIONALLY (BackwardEuler_CPPM's
    # fallback); 45 never does; 7 (INT_MAXSTR_MFE) falls through to
    # ForwardEuler in both inner branches, not ModifiedEuler; 3 is an
    # unrelated uncontrolled scheme.
    def test_schemes_reaching_modified_euler_predicate(self) -> None:
        assert 2 in _SCHEMES_REACHING_MODIFIED_EULER
        assert 45 not in _SCHEMES_REACHING_MODIFIED_EULER
        assert 7 not in _SCHEMES_REACHING_MODIFIED_EULER
        assert 3 not in _SCHEMES_REACHING_MODIFIED_EULER

    # U8: field names match ManzariDafalias exactly (capital-C `Ch`
    # included), so a deck migrates by swapping the class.
    def test_constructs_from_manzari_asdict(self) -> None:
        base = ManzariDafalias(**_MD_KWARGS)
        m = LadrunoSANISAND(**asdict(base))
        assert m.Ch == base.Ch
        assert m.z_max == base.z_max
        assert m.int_scheme == base.int_scheme

    # Family carry-overs — same machinery as ManzariDafalias.
    @pytest.mark.parametrize("scheme", [3, 5])
    def test_uncontrolled_schemes_warn(self, scheme: int) -> None:
        with pytest.warns(SanisandIntegrationWarning, match="error control"):
            LadrunoSANISAND(**_LS_KWARGS, int_scheme=scheme)

    @pytest.mark.parametrize("scheme", [1, 45])
    def test_error_controlled_schemes_do_not_warn(self, scheme: int) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error", SanisandIntegrationWarning)
            LadrunoSANISAND(**_LS_KWARGS, int_scheme=scheme)

    def test_rejects_unknown_int_scheme(self) -> None:
        with pytest.raises(ValueError, match="int_scheme must be one of"):
            LadrunoSANISAND(**_LS_KWARGS, int_scheme=10)

    def test_rejects_non_positive_G0(self) -> None:
        with pytest.raises(ValueError, match="G0 must be > 0"):
            LadrunoSANISAND(**{**_LS_KWARGS, "G0": 0.0})

    def test_tol_r_is_honoured_unlike_sanisandms(self) -> None:
        # SAniSandMS raises NotImplementedError here (its vanilla parser
        # never consumes TolR); the fork parser does, so this constructs.
        m = LadrunoSANISAND(**_LS_KWARGS, tol_r=1e-9)
        assert m.tol_r == 1e-9

    def test_dependencies_is_empty(self) -> None:
        assert LadrunoSANISAND(**_LS_KWARGS).dependencies() == ()

    # ADR 92 P2-9: the -implex/-implexControl/-implexFactor seam.
    def test_implex_seam_emits_after_every_positional_tail_and_flag(self) -> None:
        rec = RecordingEmitter()
        LadrunoSANISAND(
            **_LS_KWARGS,
            implex=True, implex_control=(1e-4, 0.5), implex_factor="controlIter",
        )._emit(rec, tag=9)
        assert rec.calls[0][1] == (
            ("LadrunoSANISAND", 9) + _LS_REQUIRED + _LS_TAIL_DEFAULT
            + _LS_FLAGS_DEFAULT
            + ("-implex", "-implexControl", 1e-4, 0.5, "-implexFactor", "controlIter")
        )

    # Regression lock: with the three new fields left at their defaults the
    # emitted deck is byte-identical to a pre-implex build's output — the
    # fields are inert unless opted into.
    def test_implex_fields_default_off_emit_no_implex_token(self) -> None:
        # Deliberately NOT another equality against the default tuple --
        # test_emit_default_is_positionals_tail_then_flags already pins that,
        # and a second copy of it locks nothing the first does not.  What is
        # new here is the absence claim: the seam is inert unless opted into.
        rec = RecordingEmitter()
        LadrunoSANISAND(**_LS_KWARGS)._emit(rec, tag=7)
        args = rec.calls[0][1]
        assert not [a for a in args
                    if isinstance(a, str) and a.startswith("-implex")]

    # fork ADR 92 P2-7c / PR #849: -flipAlphaIn. None must emit nothing so
    # the deck follows the engine default ("init" since #849).
    def test_flip_alpha_in_default_emits_no_token(self) -> None:
        rec = RecordingEmitter()
        LadrunoSANISAND(**_LS_KWARGS)._emit(rec, tag=7)
        assert "-flipAlphaIn" not in rec.calls[0][1]

    @pytest.mark.parametrize("mode", ["init", "vanilla"])
    def test_flip_alpha_in_emits_last(self, mode: str) -> None:
        rec = RecordingEmitter()
        LadrunoSANISAND(**_LS_KWARGS, flip_alpha_in=mode)._emit(rec, tag=9)
        assert rec.calls[0][1] == (
            ("LadrunoSANISAND", 9) + _LS_REQUIRED + _LS_TAIL_DEFAULT
            + _LS_FLAGS_DEFAULT + ("-flipAlphaIn", mode)
        )

    def test_flip_alpha_in_follows_the_implex_seam(self) -> None:
        rec = RecordingEmitter()
        LadrunoSANISAND(
            **_LS_KWARGS, max_substeps=20000, implex=True,
            implex_factor="fixed", flip_alpha_in="init",
        )._emit(rec, tag=3)
        assert rec.calls[0][1][-7:] == (
            "-maxSubsteps", 20000, "-implex", "-implexFactor", "fixed",
            "-flipAlphaIn", "init",
        )

    @pytest.mark.parametrize("bad", ["Init", "VANILLA", "", "none", "auto"])
    def test_rejects_unknown_flip_alpha_in(self, bad: str) -> None:
        with pytest.raises(ValueError, match="flip_alpha_in must be"):
            LadrunoSANISAND(**_LS_KWARGS, flip_alpha_in=bad)  # type: ignore[arg-type]

    def test_flip_alpha_in_is_reachable_via_namespace(self) -> None:
        # The namespace signature is hand-spelled; a dataclass-only field
        # would be invisible through ops.nDMaterial.
        ops = _stub_bridge()
        m = ops.nDMaterial.LadrunoSANISAND(**_LS_KWARGS, flip_alpha_in="vanilla")
        assert m.flip_alpha_in == "vanilla"

    def test_rejects_implex_control_without_implex(self) -> None:
        # F1: the fork refuses ANY -implex* flag without the base -implex,
        # and -implexControl is one of them.
        with pytest.raises(ValueError, match="requires implex=True"):
            LadrunoSANISAND(**_LS_KWARGS, implex_control=(1e-4, 0.5))

    @pytest.mark.parametrize("bad", ["Control", "controliter", "bogus", "", "CONTROLITER"])
    def test_rejects_unknown_implex_factor_token(self, bad: str) -> None:
        # F2: Literal is a hint, not a check.  "Control" is the nastiest --
        # it would also have slipped past the implex_control requirement,
        # which keys on the value.  "controliter" is the fork's own alias,
        # refused here so the annotation and the runtime agree.
        with pytest.raises(ValueError, match="is not one of"):
            LadrunoSANISAND(**_LS_KWARGS, implex=True,
                            implex_control=(1e-4, 0.5), implex_factor=bad)  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad", [(1.0,), (1.0, 2.0, 3.0), [1e-4, 0.5], "ab", (1e-4, "x")])
    def test_rejects_malformed_implex_control(self, bad: object) -> None:
        # F3: the 1-tuple is the dangerous shape -- it emits
        # "-implexControl 1.0 -implexFactor control", where the fork reads
        # the flag NAME as reductionLimit and runs on it.
        with pytest.raises(ValueError, match="must be a 2-tuple"):
            LadrunoSANISAND(**_LS_KWARGS, implex=True, implex_control=bad)  # type: ignore[arg-type]

    def test_implex_factor_fixed_does_not_require_implex_control(self) -> None:
        # The requirement is control-mode-only: "fixed" is the fork default
        # and stands alone.
        m = LadrunoSANISAND(**_LS_KWARGS, implex=True, implex_factor="fixed")
        assert m.implex_control is None

    def test_rejects_implex_factor_without_implex(self) -> None:
        with pytest.raises(ValueError, match="requires implex=True"):
            LadrunoSANISAND(**_LS_KWARGS, implex_factor="fixed", implex=False)

    def test_rejects_implex_factor_control_without_implex_control(self) -> None:
        with pytest.raises(ValueError, match="requires implex_control"):
            LadrunoSANISAND(
                **_LS_KWARGS, implex=True, implex_control=None,
                implex_factor="control",
            )


class TestSanisandSspPairing:
    """``ssp`` builds its stabilization from a wrongly referenced tangent."""

    def test_brick_ssp_warns(self) -> None:
        with pytest.warns(SanisandIntegrationWarning, match="P_atm"):
            LadrunoBrick(
                pg="soil",
                material=ManzariDafalias(**_MD_KWARGS),
                formulation="ssp",
            )

    def test_quad_ssp_warns(self) -> None:
        with pytest.warns(SanisandIntegrationWarning, match="P_atm"):
            LadrunoQuad(
                pg="soil",
                material=SAniSandMS(**_MS_KWARGS),
                thickness=1.0,
                formulation="ssp",
            )

    def test_brick_ssp_warns_for_ladruno_sanisand(self) -> None:
        # LadrunoSANISAND::initialize() chains to the base's, so the
        # hard-coded p = P_atm reference carries over.
        with pytest.warns(SanisandIntegrationWarning, match="P_atm"):
            LadrunoBrick(
                pg="soil",
                material=LadrunoSANISAND(**_LS_KWARGS),
                formulation="ssp",
            )

    def test_brick_std_does_not_warn(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error", SanisandIntegrationWarning)
            LadrunoBrick(
                pg="soil",
                material=ManzariDafalias(**_MD_KWARGS),
                formulation="std",
            )

    def test_quad_std_does_not_warn(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error", SanisandIntegrationWarning)
            LadrunoQuad(
                pg="soil",
                material=SAniSandMS(**_MS_KWARGS),
                thickness=1.0,
                formulation="std",
            )

    def test_ssp_with_a_non_sanisand_material_does_not_warn(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error", SanisandIntegrationWarning)
            LadrunoQuad(
                pg="soil",
                material=ElasticIsotropic(E=30e6, nu=0.2),
                thickness=1.0,
                formulation="ssp",
            )


class TestSanisandNamespace:
    def test_ManzariDafalias_via_namespace(self) -> None:
        ops = _stub_bridge()
        m = ops.nDMaterial.ManzariDafalias(**_MD_KWARGS)
        assert isinstance(m, ManzariDafalias)
        assert ops.tag_for(m) == 1

    def test_SAniSandMS_via_namespace(self) -> None:
        ops = _stub_bridge()
        m = ops.nDMaterial.SAniSandMS(**_MS_KWARGS)
        assert isinstance(m, SAniSandMS)
        assert ops.tag_for(m) == 1
