"""Elastic and von Mises ``nDMaterial`` primitives (re-exported by ``material.nd``)."""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import ClassVar

from .. import _ladruno_j2 as _lj2
from ..._internal.types import NDMaterial, Primitive
from ...emitter.base import Emitter


# ---------------------------------------------------------------------------
# ElasticIsotropic — 3-D / 2-D linear elastic continuum material
# ---------------------------------------------------------------------------

@dataclass(frozen=True, kw_only=True, slots=True)
class ElasticIsotropic(NDMaterial):
    """Linear-elastic isotropic continuum material.

    Tcl signature::

        nDMaterial ElasticIsotropic $tag $E $nu <$rho>

    Parameters
    ----------
    E
        Young's modulus. Must be strictly positive.
    nu
        Poisson's ratio. OpenSees enforces ``0 <= nu < 0.5``.
    rho
        Mass density. Defaults to ``0.0`` (statics). Must be ``>= 0``.
    """

    E: float
    nu: float
    rho: float = 0.0

    def __post_init__(self) -> None:
        if self.E <= 0:
            raise ValueError(
                f"ElasticIsotropic: E must be > 0, got {self.E!r}"
            )
        if not (0.0 <= self.nu < 0.5):
            raise ValueError(
                f"ElasticIsotropic: nu must be in [0, 0.5), got {self.nu!r}"
            )
        if self.rho < 0:
            raise ValueError(
                f"ElasticIsotropic: rho must be >= 0, got {self.rho!r}"
            )

    def _emit(self, emitter: Emitter, tag: int) -> None:
        emitter.nDMaterial("ElasticIsotropic", tag, self.E, self.nu, self.rho)

    def dependencies(self) -> tuple[Primitive, ...]:
        return ()


# ---------------------------------------------------------------------------
# J2Plasticity — von Mises plasticity with isotropic + nonlinear hardening
# ---------------------------------------------------------------------------

#: The relative tolerance of ``J2Plasticity::plastic_integrator``
#: (``SRC/material/nD/J2Plasticity.cpp``: ``tolerance = 1.0e-8*sigma_0``).
#: The return map seeds ``resid = 1.0`` and loops
#: ``while (fabs(resid) > tolerance)``, so once ``1.0e-8*sig0 >= 1.0`` the
#: Newton loop never runs, ``gamma`` stays 0 and the material returns the
#: elastic trial stress with no plastic strain (#1321).
_J2_INTEGRATOR_RTOL = 1.0e-8


class J2PlasticityNoYieldWarning(UserWarning):
    """Raised (as a warning) for a ``J2Plasticity`` that can never yield.

    Upstream ``J2Plasticity::plastic_integrator`` (stock OpenSees and the
    Ladruno fork alike) compares an absolute residual seed of ``1.0``
    against the tolerance ``1e-8*sig0``. At ``sig0 >= 1e8`` (any steel in
    Pa) the return map is skipped, so every ``J2Plasticity`` view
    (``J2PlaneStress``, ``J2PlaneStrain``, ``J2ThreeDimensional``,
    ``J2PlateFiber``, ...) stays elastic past yield with no error. The
    trigger is ``sig0`` alone: ``sigInf`` does not enter the tolerance.

    Subclass of :class:`UserWarning` so it can be silenced per-call or
    promoted to an error in CI via
    ``pytest -W error::...J2PlasticityNoYieldWarning``, the warn-as-contract
    idiom (cf. :class:`SanisandIntegrationWarning`). The defect is
    upstream's and the deck is well-formed, so this never blocks emit.
    """


@dataclass(frozen=True, kw_only=True, slots=True)
class J2Plasticity(NDMaterial):
    """von-Mises (J2) plasticity with combined nonlinear hardening.

    Tcl signature::

        nDMaterial J2Plasticity $tag $K $G $sig0 $sigInf $delta $H <$eta>

    Parameters
    ----------
    K
        Bulk modulus. Must be strictly positive.
    G
        Shear modulus. Must be strictly positive.
    sig0
        Initial yield stress (von-Mises radius at zero plastic strain).
        Must be strictly positive.
    sigInf
        Saturation yield stress (asymptote of the exponential hardening
        term). ``sigInf >= sig0`` for monotonic hardening.
    delta
        Exponential decay rate for the saturation term. Must be ``>= 0``.
    H
        Linear isotropic hardening modulus. Must be ``>= 0``.
    eta
        Viscoplastic regularization parameter. Defaults to ``0.0``
        (rate-independent). Must be ``>= 0``.
    """

    K: float
    G: float
    sig0: float
    sigInf: float
    delta: float
    H: float
    eta: float = 0.0

    def __post_init__(self) -> None:
        if self.K <= 0:
            raise ValueError(f"J2Plasticity: K must be > 0, got {self.K!r}")
        if self.G <= 0:
            raise ValueError(f"J2Plasticity: G must be > 0, got {self.G!r}")
        if self.sig0 <= 0:
            raise ValueError(
                f"J2Plasticity: sig0 must be > 0, got {self.sig0!r}"
            )
        if self.delta < 0:
            raise ValueError(
                f"J2Plasticity: delta must be >= 0, got {self.delta!r}"
            )
        if self.H < 0:
            raise ValueError(
                f"J2Plasticity: H must be >= 0, got {self.H!r}"
            )
        if self.eta < 0:
            raise ValueError(
                f"J2Plasticity: eta must be >= 0, got {self.eta!r}"
            )
        # Same arithmetic as the C++ loop guard: it skips the return map
        # iff ``fabs(1.0) > 1e-8*sig0`` is false.
        if _J2_INTEGRATOR_RTOL * self.sig0 >= 1.0:
            warnings.warn(
                f"J2Plasticity: sig0={self.sig0!r} >= 1e8 never yields. "
                "OpenSees' J2Plasticity return map stops on "
                "|resid| > 1e-8*sig0 with resid seeded at 1.0, so at this "
                "magnitude the plastic correction is skipped and the "
                "material stays elastic past yield, silently (every "
                "J2PlaneStress/J2PlaneStrain/J2ThreeDimensional view). "
                "Work in MPa (N, mm) so sig0 < 1e8, or use "
                "ops.nDMaterial.LadrunoJ2 on the Ladruno fork.",
                J2PlasticityNoYieldWarning,
                stacklevel=3,
            )

    def _emit(self, emitter: Emitter, tag: int) -> None:
        emitter.nDMaterial(
            "J2Plasticity",
            tag,
            self.K,
            self.G,
            self.sig0,
            self.sigInf,
            self.delta,
            self.H,
            self.eta,
        )

    def dependencies(self) -> tuple[Primitive, ...]:
        return ()


# ---------------------------------------------------------------------------
# LadrunoJ2 — combined-hardening (Voce + Chaboche) von Mises (Ladruno fork)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True, slots=True)
class LadrunoJ2(NDMaterial):
    r"""``nDMaterial LadrunoJ2`` — combined-hardening von Mises (Ladruno fork).

    OpenSees command (Ladruno fork, ``ND_TAG`` **33011**)::

        nDMaterial LadrunoJ2 tag K G \
            -iso voce sig0 Qinf b Hiso \
            [-kin N C1 g1 C2 g2 ...] \
            [-damage lemaitre r s pD Dc] \
            [-rho rho] [-autoRegularization lch_ref] [-implex]

    The fork's flagship rate-independent von Mises ``nDMaterial`` unifying
    nonlinear **isotropic** (Voce + linear) and nonlinear **kinematic**
    (Chaboche / Armstrong-Frederick) hardening — the OpenSees analogue of
    Abaqus ``*PLASTIC, COMBINED``. One class serves all five dimensional
    views (3D / PlaneStrain / AxiSymm / PlateFiber / PlaneStress).

    .. note::
       Fork-only. Emission produces a deck line on any build; the material
       is unavailable on stock ``openseespy`` and bites only at
       ``ops.run()`` (a "requires the Ladruno fork build" error).

    Parameters
    ----------
    K, G
        Bulk and shear moduli (both must be > 0).
    sig0
        Initial yield stress (Voce ``sigma_0``). Must be > 0.
    Qinf, b, Hiso
        Voce saturation stress, saturation rate (``>= 0``), and linear
        isotropic hardening modulus. All default ``0.0`` (perfectly
        plastic when also no kinematic hardening).
    backstresses
        Chaboche kinematic backstress pairs ``[(C1, gamma1), ...]`` — at
        most 8 (the fork ``MAXBACK``). Each ``C_k > 0``, ``gamma_k >= 0``.
        Empty (default) emits no ``-kin`` (pure isotropic / ``J2Plasticity``
        limit).
    rho
        Mass density (``-rho``; ``>= 0``). Emitted only when nonzero.
    lch_ref
        Characteristic-length reference for mesh-objective damage
        regularization (``-autoRegularization``; must be > 0 if supplied).
        Only meaningful together with ``damage``.
    damage
        Optional Lemaitre ductile-damage parameters ``(r, s, pD, Dc)``
        (``-damage lemaitre``). The fork requires ``r > 0`` and
        ``0 < Dc <= 1``. ``None`` (default) = no damage (byte-identical to
        the undamaged material).
    implex
        Emit ``-implex`` for the IMPL-EX (extrapolated) integration — an
        SPD tangent for explicit / softening robustness.
    """

    K: float
    G: float
    sig0: float
    Qinf: float = 0.0
    b: float = 0.0
    Hiso: float = 0.0
    backstresses: tuple[tuple[float, float], ...] = ()
    rho: float = 0.0
    lch_ref: float | None = None
    damage: tuple[float, float, float, float] | None = None
    implex: bool = False

    def __post_init__(self) -> None:
        if self.K <= 0:
            raise ValueError(f"LadrunoJ2: K must be > 0, got {self.K!r}")
        if self.G <= 0:
            raise ValueError(f"LadrunoJ2: G must be > 0, got {self.G!r}")
        _lj2.validate_iso("LadrunoJ2", self.sig0, self.Qinf, self.b, self.Hiso)
        _lj2.validate_backstresses("LadrunoJ2", self.backstresses)
        if self.rho < 0:
            raise ValueError(f"LadrunoJ2: rho must be >= 0, got {self.rho!r}")
        if self.lch_ref is not None and self.lch_ref <= 0:
            raise ValueError(
                f"LadrunoJ2: lch_ref must be > 0 if supplied, got "
                f"{self.lch_ref!r}"
            )
        if self.damage is not None:
            _lj2.validate_lemaitre("LadrunoJ2", self.damage)

    def _emit(self, emitter: Emitter, tag: int) -> None:
        args: list[float | int | str] = [self.K, self.G]
        args += _lj2.iso_args(self.sig0, self.Qinf, self.b, self.Hiso)
        args += _lj2.kin_args(self.backstresses)
        if self.rho:
            args += ["-rho", self.rho]
        if self.lch_ref is not None:
            args += ["-autoRegularization", self.lch_ref]
        if self.damage is not None:
            args += _lj2.lemaitre_args(self.damage)
        if self.implex:
            args.append("-implex")
        emitter.nDMaterial("LadrunoJ2", tag, *args)

    def dependencies(self) -> tuple[Primitive, ...]:
        return ()


# ---------------------------------------------------------------------------
# LadrunoJ2Finite — finite-strain-native combined J2 (Ladruno fork)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True, slots=True)
class LadrunoJ2Finite(NDMaterial):
    r"""``nDMaterial LadrunoJ2Finite`` — finite-strain-native combined J2.

    OpenSees command (Ladruno fork, ``ND_TAG`` **33012**)::

        nDMaterial LadrunoJ2Finite tag K G \
            -iso voce sig0 Qinf b Hiso \
            [-kin N C1 g1 ...] [-rho rho] [-implex]

    A ``FiniteStrainNDMaterial`` that does combined-hardening J2 at finite
    strain **natively** (co-rotating the backstress each step). Use it when
    you need **combined (kinematic) hardening AND large rotation** — finite
    cyclic / buckling-brace loops. For *isotropic* hardening at finite
    strain the wrapper path ``LogStrain(LadrunoJ2 -kin 0)`` is already exact
    and simpler. 3-D only; the sole consumer is
    ``LadrunoBrick ... -geom finite`` (the F-interface).

    Unlike :class:`LadrunoJ2`, the finite-strain material has **no**
    ``-damage`` and **no** ``-autoRegularization`` flags (the fork parser
    rejects them here).

    .. note::
       Fork-only. Emission works on any build; the material errors at
       ``ops.run()`` on stock ``openseespy``.

    Parameters
    ----------
    K, G
        Bulk and shear moduli (both > 0).
    sig0
        Initial yield stress (> 0).
    Qinf, b, Hiso
        Voce saturation stress, saturation rate (``>= 0``), linear
        isotropic hardening modulus (default ``0.0``).
    backstresses
        Chaboche backstress pairs ``[(C, gamma), ...]`` — at most 8.
    rho
        Mass density (``-rho``; ``>= 0``). Emitted only when nonzero.
    implex
        Emit ``-implex`` (constant SPD elastic tangent for explicit /
        quasi-static use).
    """

    is_finite_strain: ClassVar[bool] = True

    K: float
    G: float
    sig0: float
    Qinf: float = 0.0
    b: float = 0.0
    Hiso: float = 0.0
    backstresses: tuple[tuple[float, float], ...] = ()
    rho: float = 0.0
    implex: bool = False

    def __post_init__(self) -> None:
        if self.K <= 0:
            raise ValueError(f"LadrunoJ2Finite: K must be > 0, got {self.K!r}")
        if self.G <= 0:
            raise ValueError(f"LadrunoJ2Finite: G must be > 0, got {self.G!r}")
        _lj2.validate_iso(
            "LadrunoJ2Finite", self.sig0, self.Qinf, self.b, self.Hiso
        )
        _lj2.validate_backstresses("LadrunoJ2Finite", self.backstresses)
        if self.rho < 0:
            raise ValueError(
                f"LadrunoJ2Finite: rho must be >= 0, got {self.rho!r}"
            )

    def _emit(self, emitter: Emitter, tag: int) -> None:
        args: list[float | int | str] = [self.K, self.G]
        args += _lj2.iso_args(self.sig0, self.Qinf, self.b, self.Hiso)
        args += _lj2.kin_args(self.backstresses)
        if self.rho:
            args += ["-rho", self.rho]
        if self.implex:
            args.append("-implex")
        emitter.nDMaterial("LadrunoJ2Finite", tag, *args)

    def dependencies(self) -> tuple[Primitive, ...]:
        return ()
