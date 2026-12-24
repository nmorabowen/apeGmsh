"""``ASDConcrete3D`` and ``LadrunoConcrete3D`` (re-exported by ``material.nd``)."""
from __future__ import annotations

import math
import numbers
import warnings
from dataclasses import dataclass
from typing import Any, ClassVar

from .. import _asdconcrete_laws as _laws
from ..._internal.types import NDMaterial, Primitive
from ...emitter.base import Emitter


#: Minimum fork build for ``LadrunoConcrete3D``'s ``-tensionLaw``,
#: ``-epsFc`` and ``-gcLegacy`` (fork branch wp/concrete3d-oracle-diagnosis,
#: commit ``1334d1e24``). The same commit made the bilinear CDPM2 tension law
#: and ``Gc``-as-energy the defaults, so a flag-free deck means different
#: things either side of it. Documented, not enforced (same as
#: :data:`ASDP_MIN_FORK_BUILD`); an older parser refuses the tokens loudly
#: (``unknown option``).
LADRUNO_CONCRETE3D_TENSION_LAW_MIN_BUILD = "1334d1e24"

#: Minimum fork build for ``LadrunoConcrete3D``'s ``-flowPotential
#: cdpm2|legacy`` (commit ``916576661`` on wp/concrete3d-flow-potential, the
#: full CDPM2 plastic potential as default). Documented, not enforced; an
#: older parser refuses the token loudly.
LADRUNO_CONCRETE3D_FLOW_POTENTIAL_MIN_BUILD = "916576661"


# ---------------------------------------------------------------------------
# ASDConcrete3D — Petracca plastic-damage, crack-band-regularized concrete
# ---------------------------------------------------------------------------
#
# See ADR 0044 (asdconcrete-regularization-contract). Two facts drive the
# design, both source-verified against OpenSees 7c92197:
#
#   * Regularization is per-ELEMENT (one material clone per Gauss point,
#     Brick.cpp:190-197); a tag shared across a graded mesh self-regularizes
#     correctly per element.
#   * The native ``-fc`` command CANNOT take a user fracture energy (no
#     ``-Gf``/``-Gc`` token; it derives them from ``fc`` via CEB-FIP). To honour
#     a user-supplied ``Gf``/``Gc`` — the physical regularization input — apeGmsh
#     OWNS the backbone (see :mod:`._asdconcrete_laws`) and emits the explicit
#     ``-Te/-Ts/-Td/-Ce/-Cs/-Cd`` points. The solver integrates exactly those
#     points, so there is no parity-drift surface.
#
# ``-autoRegularization`` requires an explicit ``$lch_ref`` value (the bare flag
# is a parser error); the curve and the emitted ``lch_ref`` share one reference
# length so ``area*lch_ref == Gf`` per element.


class ASDRegularizationWarning(UserWarning):
    """Raised (as a warning) when an element exceeds the crack-band ceiling.

    Subclass of :class:`UserWarning` so it can be silenced per-call or
    promoted to an error in CI via
    ``pytest -W error::...ASDRegularizationWarning`` — the warn-as-contract
    idiom (cf. ``ComposeInterfaceSizeWarning``). Over-ceiling elements yield
    an over-brittle, mesh-dependent response (the binary floors the fracture
    energy); the model is still well-formed, so this never blocks emit.
    """


class ASDImplexAlphaIgnoredWarning(UserWarning):
    """Raised (as a warning) when ``implex_alpha`` is set without ``implex``.

    ``-implexAlpha`` only scales the IMPL-EX extrapolation, so with
    ``implex=False`` a non-default ``implex_alpha`` is never emitted and has
    no effect. Subclass of :class:`UserWarning` for the warn-as-contract
    idiom (cf. :class:`ASDRegularizationWarning`).
    """


@dataclass(frozen=True, kw_only=True, slots=True)
class ASDConcrete3D(NDMaterial):
    """``nDMaterial ASDConcrete3D`` — Petracca plastic-damage concrete.

    Prefer the :meth:`from_fc` constructor (physical inputs ``fc, ft, Gf,
    Gc``); the raw constructor takes pre-built backbones for
    test-calibrated or Mander-confined curves.

    Parameters
    ----------
    E, v, rho
        Young's modulus (``>0``), Poisson's ratio (``[0, 0.5)``), density.
    Te, Ts, Td / Ce, Cs, Cd
        Tension / compression backbone points: total strain, nominal
        stress, damage ``d in [0, 1)``. The three lists in each triple
        must share length (``>= 2``) and start at the origin.
    lch_ref
        Reference band width (``>0``) the backbone's fracture energy is
        calibrated to; emitted to ``-autoRegularization``. The physics is
        invariant to its value (ADR 0044), but it must be supplied — the
        bare flag is a parser error.
    Kc
        Lubliner triaxial shape ratio, ``[2/3, 1]`` (confinement
        sensitivity; default ``2/3``).
    eta, cdf, implex
        Rate-dependent viscosity, tension/compression cross-damage factor,
        IMPL-EX integration flag.
    implex_alpha
        IMPL-EX extrapolation factor (``-implexAlpha``, ``>= 0``, default
        ``1.0``; ``0`` turns the extrapolation off). Emitted only when
        ``implex`` and different from 1; set without ``implex`` it warns
        (:class:`ASDImplexAlphaIgnoredWarning`).
    tangent
        Tangent operator handed to the solver: ``"secant"`` (default — the
        damaged secant stiffness, what the parser builds without a flag) or
        ``"numerical"`` (``-tangent``: a forward-difference tangent, one
        extra return map per strain component per call). The C++ ignores
        ``-tangent`` under IMPL-EX, whose tangent IS the secant
        (``ASDConcrete3DMaterial::setTrialStrain``: ``if (tangent &&
        !implex)``), so ``"numerical"`` with ``implex=True`` is refused.
        A stock OpenSees parser has the same flag.
    auto_regularize
        Emit ``-autoRegularization $lch_ref`` (default ``True``). Disable
        only to deliberately opt out of mesh regularization.
    crack_planes
        ``(nct, ncc, smoothing_angle)`` for ``-crackPlanes $nct $ncc
        $smoothingAngle``: anisotropic damage memory. With it, the
        equivalent strain driving tension (``nct``) and compression
        (``ncc``) damage is stored per crack-plane normal instead of as one
        isotropic scalar, so a crack opened in one direction does not soften
        an orthogonal one. ``nct``/``ncc`` are the number of subdivisions
        per 90 degrees of the hemisphere of sampled normals (``n`` gives
        ``2n(2n-1)+1`` normals; ``0`` keeps that side isotropic, the
        parser default). ``smoothing_angle`` (degrees, parser default
        ``45``) spreads an update to the normals within that angle of the
        current one. Integers ``>= 0`` and a finite angle ``>= 0`` (the
        C++ silently clamps negative counts to 0 and takes ``abs`` of the
        angle, so a sign there is a mistake and is refused). ``None``
        (default) emits no flag.
    ft, Gf
        Provenance from :meth:`from_fc` (tensile strength, tensile fracture
        energy per area) — used by :meth:`l_max` / :meth:`check_element_size`.
        ``None`` for raw-curve construction (then :meth:`l_max` returns
        ``None``).

    Notes
    -----
    3-D only — for a 2-D/shell element wrap in :class:`PlaneStrain`. The
    1-D sibling (fibers) is confinement-blind; bake Mander into its
    backbone yourself (ADR 0044, deferred ``ConfinedConcrete`` helper).
    """

    E: float
    v: float
    Te: tuple[float, ...]
    Ts: tuple[float, ...]
    Td: tuple[float, ...]
    Ce: tuple[float, ...]
    Cs: tuple[float, ...]
    Cd: tuple[float, ...]
    lch_ref: float
    rho: float = 0.0
    Kc: float = 2.0 / 3.0
    eta: float = 0.0
    cdf: float = 0.0
    implex: bool = False
    implex_alpha: float = 1.0
    auto_regularize: bool = True
    ft: float | None = None
    Gf: float | None = None
    tangent: str = "secant"
    crack_planes: tuple[int, int, float] | None = None

    _TANGENTS: ClassVar[frozenset[str]] = frozenset({"secant", "numerical"})

    @classmethod
    def from_stko(
        cls, *,
        E: float,
        v: float,
        fcp: float,
        ft: float | None = None,
        fc0: float | None = None,
        fcr: float | None = None,
        ecp: float | None = None,
        Gt: float | None = None,
        Gc: float | None = None,
        pscale_t: float = 1.0,
        pscale_c: float = 1.0,
        rho: float = 0.0,
        Kc: float = 2.0 / 3.0,
        eta: float = 0.0,
        cdf: float = 0.0,
        implex: bool = False,
        implex_alpha: float = 1.0,
        tangent: str = "secant",
        crack_planes: tuple[int, int, float] | None = None,
    ) -> "ASDConcrete3D":
        """Build from the STKO ``ASDConcrete3D`` preset parameters.

        Same inputs as the STKO dialog (``Concrete (9P)``): elastic ``E, v``;
        tensile strength ``ft``; compressive stress at the end of the linear
        branch ``fc0``, peak ``fcp``, residual ``fcr``; strain at peak
        ``ecp``; tensile / compressive fracture energies per area ``Gt`` /
        ``Gc``; plasticity scale factors ``pscale_t`` / ``pscale_c`` in
        ``[0, 1]``. Omitted values take the ``Concrete (1P)`` defaults:
        ``ft = fcp/10``, ``fc0 = fcp/2``, ``fcr = fcp/10``, ``ecp = 2 fcp/E``,
        ``Gt = 0.073 fcp^0.18``, ``Gc = 250 Gt``, so the 4P and 6P presets
        are the matching subsets of arguments. ``lch_ref`` is derived the way
        STKO does (``min(hmin_t, hmin_c)``).

        Units: the default ``Gt`` formula is the CEB-FIP fit in **N and mm**
        (``fcp`` in MPa, ``Gt`` in N/mm). It gives a wrong ``Gt`` (and so a
        wrong default ``Gc``) in any other unit system; there, pass ``Gt``
        and ``Gc`` explicitly.
        """
        if E <= 0:
            raise ValueError(f"ASDConcrete3D.from_stko: E must be > 0, got {E!r}")
        if fcp <= 0:
            raise ValueError(
                f"ASDConcrete3D.from_stko: fcp must be > 0, got {fcp!r}")
        for label, val in (("ft", ft), ("fc0", fc0), ("fcr", fcr),
                           ("ecp", ecp), ("Gt", Gt), ("Gc", Gc)):
            if val is not None and val <= 0:
                raise ValueError(
                    f"ASDConcrete3D.from_stko: {label} must be > 0 if "
                    f"supplied, got {val!r}"
                )
        for label, val in (("pscale_t", pscale_t), ("pscale_c", pscale_c)):
            if not (0.0 <= val <= 1.0):
                raise ValueError(
                    f"ASDConcrete3D.from_stko: {label} must be in [0, 1], "
                    f"got {val!r}"
                )
        ft_ = ft if ft is not None else 0.1 * fcp
        fc0_ = fc0 if fc0 is not None else 0.5 * fcp
        fcr_ = fcr if fcr is not None else 0.1 * fcp
        ecp_ = ecp if ecp is not None else 2.0 * fcp / E
        Gt_ = Gt if Gt is not None else _laws.ceb_fip_Gf(fcp)
        Gc_ = Gc if Gc is not None else 250.0 * Gt_
        # STKO's own checks (ASDConcrete3D.py:472): fc0 < fcp, fcr <= fcp.
        if not fc0_ < fcp:
            raise ValueError(
                f"ASDConcrete3D.from_stko: fc0 ({fc0_!r}) must be below "
                f"fcp ({fcp!r})."
            )
        if not fcr_ <= fcp:
            raise ValueError(
                f"ASDConcrete3D.from_stko: fcr ({fcr_!r}) must not exceed "
                f"fcp ({fcp!r})."
            )
        if ecp_ <= fcp / E:
            raise ValueError(
                f"ASDConcrete3D.from_stko: ecp ({ecp_!r}) must exceed the "
                f"elastic strain at peak fcp/E ({fcp / E!r})."
            )
        lch = _laws.auto_lch_ref(E, fcp, ft_, Gt_, Gc_, ec=ecp_)
        Te, Ts, Td = _laws.make_tension(E, ft_, Gt_, lch, pscale=pscale_t)
        Ce, Cs, Cd = _laws.make_compression(
            E, fcp, Gc_, lch, fc0=fc0_, fcr=fcr_, ec=ecp_, pscale=pscale_c)
        return cls(
            E=E, v=v,
            Te=tuple(Te), Ts=tuple(Ts), Td=tuple(Td),
            Ce=tuple(Ce), Cs=tuple(Cs), Cd=tuple(Cd),
            lch_ref=lch, rho=rho, Kc=Kc, eta=eta, cdf=cdf, implex=implex,
            implex_alpha=implex_alpha, ft=ft_, Gf=Gt_, tangent=tangent,
            crack_planes=crack_planes,
        )

    @classmethod
    def from_fc(
        cls, *,
        E: float,
        v: float,
        fc: float,
        ft: float | None = None,
        Gf: float | None = None,
        Gc: float | None = None,
        lch_ref: float | None = None,
        rho: float = 0.0,
        Kc: float = 2.0 / 3.0,
        eta: float = 0.0,
        cdf: float = 0.0,
        implex: bool = False,
        tangent: str = "secant",
        crack_planes: tuple[int, int, float] | None = None,
        units: str = "MPa-mm-N",
    ) -> "ASDConcrete3D":
        """Build from physical inputs, generating the backbone in Python.

        ``ft`` defaults to ``0.1*fc``; ``Gf`` (tensile) and ``Gc``
        (compressive) fracture energies per area default to the CEB-FIP
        correlations (``Gf = 0.073 fc^0.18``, ``Gc = 2 Gf (fc/ft)^2``).
        ``lch_ref`` defaults to the native self-derived ``min(hmin_t,
        hmin_c)``; pass a representative element size for better-conditioned
        softening (ADR 0044).
        """
        if E <= 0:
            raise ValueError(f"ASDConcrete3D.from_fc: E must be > 0, got {E!r}")
        if fc <= 0:
            raise ValueError(f"ASDConcrete3D.from_fc: fc must be > 0, got {fc!r}")
        for label, val in (("ft", ft), ("Gf", Gf), ("Gc", Gc),
                           ("lch_ref", lch_ref)):
            if val is not None and val <= 0:
                raise ValueError(
                    f"ASDConcrete3D.from_fc: {label} must be > 0 if supplied, "
                    f"got {val!r}"
                )
        ft_ = ft if ft is not None else _laws.default_ft(fc)
        Gf_ = Gf if Gf is not None else _laws.ceb_fip_Gf(fc, units=units)
        Gc_ = Gc if Gc is not None else _laws.ceb_fip_Gc(fc, ft_, Gf_)
        lch = lch_ref if lch_ref is not None else _laws.auto_lch_ref(
            E, fc, ft_, Gf_, Gc_)
        Te, Ts, Td = _laws.make_tension(E, ft_, Gf_, lch)
        Ce, Cs, Cd = _laws.make_compression(E, fc, Gc_, lch)
        return cls(
            E=E, v=v,
            Te=tuple(Te), Ts=tuple(Ts), Td=tuple(Td),
            Ce=tuple(Ce), Cs=tuple(Cs), Cd=tuple(Cd),
            lch_ref=lch, rho=rho, Kc=Kc, eta=eta, cdf=cdf, implex=implex,
            ft=ft_, Gf=Gf_, tangent=tangent, crack_planes=crack_planes,
        )

    def __post_init__(self) -> None:
        if self.E <= 0:
            raise ValueError(f"ASDConcrete3D: E must be > 0, got {self.E!r}")
        if not (0.0 <= self.v < 0.5):
            raise ValueError(
                f"ASDConcrete3D: v must be in [0, 0.5), got {self.v!r}"
            )
        if self.lch_ref <= 0:
            raise ValueError(
                f"ASDConcrete3D: lch_ref must be > 0, got {self.lch_ref!r}"
            )
        if not (2.0 / 3.0 <= self.Kc <= 1.0):
            raise ValueError(
                f"ASDConcrete3D: Kc must be in [2/3, 1], got {self.Kc!r}"
            )
        for label, val in (("rho", self.rho), ("eta", self.eta),
                           ("cdf", self.cdf)):
            if val < 0:
                raise ValueError(
                    f"ASDConcrete3D: {label} must be >= 0, got {val!r}"
                )
        for side, (e, s, d) in (("tension", (self.Te, self.Ts, self.Td)),
                                ("compression", (self.Ce, self.Cs, self.Cd))):
            if not (len(e) == len(s) == len(d)):
                raise ValueError(
                    f"ASDConcrete3D: {side} backbone lists must share length, "
                    f"got {len(e)}/{len(s)}/{len(d)}"
                )
            if len(e) < 2:
                raise ValueError(
                    f"ASDConcrete3D: {side} backbone needs >= 2 points, "
                    f"got {len(e)}"
                )
        for dmg in (*self.Td, *self.Cd):
            if not (0.0 <= dmg < 1.0):
                raise ValueError(
                    f"ASDConcrete3D: damage must be in [0, 1), got {dmg!r}"
                )
        if self.tangent not in self._TANGENTS:
            raise ValueError(
                f"ASDConcrete3D: tangent must be one of "
                f"{sorted(self._TANGENTS)}, got {self.tangent!r} (the parser "
                f"offers the secant default and a numerical -tangent; there "
                f"is no analytical consistent tangent)."
            )
        if self.tangent == "numerical" and self.implex:
            raise ValueError(
                "ASDConcrete3D: tangent='numerical' has no effect with "
                "implex=True — the C++ uses the IMPL-EX secant and ignores "
                "-tangent. Drop one of them."
            )
        # 0 is valid: the C++ scales the extrapolation by implex_alpha
        # (ASDConcrete3DMaterial.cpp:2334), so 0 turns extrapolation off.
        if self.implex_alpha < 0:
            raise ValueError(
                f"ASDConcrete3D: implex_alpha must be >= 0, got "
                f"{self.implex_alpha!r}"
            )
        if not self.implex and self.implex_alpha != 1.0:
            warnings.warn(
                f"ASDConcrete3D: implex_alpha={self.implex_alpha!r} has no "
                f"effect with implex=False (-implexAlpha only scales the "
                f"IMPL-EX extrapolation) and is not emitted. Set implex=True "
                f"or drop implex_alpha.",
                ASDImplexAlphaIgnoredWarning,
                stacklevel=3,
            )
        if self.crack_planes is not None:
            self._check_crack_planes(self.crack_planes)

    @staticmethod
    def _check_crack_planes(cp: object) -> None:
        # The parser reads ``-crackPlanes`` as OPS_GetInt, OPS_GetInt,
        # OPS_GetDouble (ASDConcrete3DMaterial.cpp, OPS_ASDConcrete3DMaterial).
        if not isinstance(cp, tuple) or len(cp) != 3:
            raise ValueError(
                f"ASDConcrete3D: crack_planes must be a tuple "
                f"(nct, ncc, smoothing_angle), got {cp!r}"
            )
        nct, ncc, angle = cp
        for label, n in (("nct", nct), ("ncc", ncc)):
            if isinstance(n, bool) or not isinstance(n, numbers.Integral) or n < 0:
                raise ValueError(
                    f"ASDConcrete3D: crack_planes {label} must be an int "
                    f">= 0 (subdivisions per 90 degrees; 0 = isotropic), "
                    f"got {n!r}"
                )
        if (isinstance(angle, bool) or not isinstance(angle, numbers.Real)
                or not math.isfinite(angle) or angle < 0):
            raise ValueError(
                f"ASDConcrete3D: crack_planes smoothing_angle must be a "
                f"finite number of degrees >= 0, got {angle!r}"
            )

    def preview_backbone(self) -> dict[str, tuple[float, ...] | float]:
        """The exact backbone that will be emitted (read-only, for plotting)."""
        return {
            "Te": self.Te, "Ts": self.Ts, "Td": self.Td,
            "Ce": self.Ce, "Cs": self.Cs, "Cd": self.Cd,
            "lch_ref": self.lch_ref,
        }

    def l_max(self) -> float | None:
        """Crack-band snapback ceiling ``2*E*Gf/ft^2``, or ``None`` if ``Gf``/``ft`` unknown."""
        if self.ft is None or self.Gf is None:
            return None
        return _laws.l_max(self.E, self.Gf, self.ft)

    def check_element_size(self, lch: float, *, pg: str | None = None) -> bool:
        """Warn (never raise) if ``lch`` exceeds :meth:`l_max`; return ``True`` if OK.

        Intended to be called per-element at bind/emit time once realized
        geometry is available (ADR 0044, Decision 5). Returns ``True`` when
        no ceiling is known or the element is within it.
        """
        lm = self.l_max()
        if lm is not None and lch > lm:
            where = f", PG {pg!r}" if pg is not None else ""
            warnings.warn(
                f"ASDConcrete3D: element size lch={lch:g} exceeds the "
                f"crack-band snapback ceiling l_max=2*E*Gf/ft^2={lm:g} "
                f"(ratio {lch / lm:.2f}{where}). The softening fracture energy "
                f"will be floored and the response is no longer mesh-objective; "
                f"refine the mesh or increase Gf.",
                ASDRegularizationWarning,
                stacklevel=2,
            )
            return False
        return True

    def _emit(self, emitter: Emitter, tag: int) -> None:
        args: list[float | int | str] = [
            self.E, self.v,
            "-Te", *self.Te, "-Ts", *self.Ts, "-Td", *self.Td,
            "-Ce", *self.Ce, "-Cs", *self.Cs, "-Cd", *self.Cd,
            "-rho", self.rho, "-Kc", self.Kc,
        ]
        if self.eta:
            args += ["-eta", self.eta]
        if self.cdf:
            args += ["-cdf", self.cdf]
        if self.implex:
            args.append("-implex")
            if self.implex_alpha != 1.0:
                args += ["-implexAlpha", self.implex_alpha]
        if self.crack_planes is not None:
            nct, ncc, angle = self.crack_planes
            args += ["-crackPlanes", int(nct), int(ncc), float(angle)]
        if self.tangent == "numerical":
            args.append("-tangent")
        if self.auto_regularize:
            args += ["-autoRegularization", self.lch_ref]
        emitter.nDMaterial("ASDConcrete3D", tag, *args)

    def dependencies(self) -> tuple[Primitive, ...]:
        return ()


# ---------------------------------------------------------------------------
# LadrunoConcrete3D — CDPM2-grade solid plastic-damage concrete (Ladruno fork)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True, slots=True)
class LadrunoConcrete3D(NDMaterial):
    r"""``nDMaterial LadrunoConcrete3D`` — CDPM2-grade plastic-damage concrete.

    OpenSees command (Ladruno fork, ``ND_TAG`` **33017**)::

        nDMaterial LadrunoConcrete3D tag E nu fc ft Gf Gc \
            [-e e | -kupfer fcc/fc] [-Df Df] [-As As] [-rho rho] \
            [-hardening qh0 Hp] [-ductility Ah Bh Ch Dh] [-lch lch] \
            [-autoRegularization] [-implex] [-eta eta] \
            [-ctTemper none|alphat|proj] [-hoop K [-hoopFy fy]] \
            [-tensionLaw bilinear|exp] [-epsFc epsFc | -gcLegacy] \
            [-flowPotential cdpm2|legacy]

    The fork's flagship solid-concrete material: a CDPM2-grade isotropic
    plastic-damage model with a single Lubliner/Lee-Fenves yield surface,
    separate tension/compression damage, fracture-energy regularization
    (``Gf``/``Gc``), and an optional IMPL-EX integration. 3-D / plane /
    BeamFiber views are served from one class.

    .. warning::
       The consistent tangent is **non-symmetric** (non-associated flow);
       drive it with an unsymmetric solver (``system UmfPack`` or
       ``system FullGeneral``). ``-implex`` gives a symmetric-part-SPD
       secant on single-sign states but an unsymmetric solver is still the
       safe default.

    .. note::
       Fork-only. Emission produces a deck line on any build; the material
       is unavailable on stock ``openseespy`` and bites only at
       ``ops.run()``.

    Parameters
    ----------
    E, nu, rho
        Young's modulus (``> 0``), Poisson's ratio (``[0, 0.5)``), density
        (``>= 0``; ``-rho``, emitted only when nonzero).
    fc, ft
        Uniaxial compressive and tensile strengths as **positive
        magnitudes** (both ``> 0``; the fork requires ``ft < fc``).
    Gf, Gc
        Tensile and compressive fracture energies per unit area (both
        ``> 0``). ``Gc=None`` emits ``GC_OVER_GF * Gf`` (the same ratio
        :meth:`from_fc` uses).
    e, kupfer
        Yield-surface eccentricity. Supply ``e`` directly (``-e``; must be
        in ``(0.5, 1]``) **or** let it derive from the biaxial/uniaxial
        strength ratio ``kupfer`` (``-kupfer``; ``> 1``, default 1.16).
        Supplying both an explicit ``e`` and a non-default ``kupfer`` is a
        construction error.
    Df
        Dilatancy / flow-shape factor (``-Df``; ``> 0``, default 0.85, the
        CDPM2 value and the fork's parser default). Always emitted, so the
        deck runs the value Python reports even if the fork default changes.
    As
        Compression-ductility amplitude (``-As``; ``>= 1``, default 2.0).
    hardening
        Pre-peak hardening ``(qh0, Hp)`` (``-hardening``; default
        ``(0.3, 0.01)``, the CDPM2 values and the fork's parser default).
        Always emitted. apeGmsh defaulted to ``Df = 1.0`` / ``Hp = 0.5``
        before; pass those to reproduce an older run.
    ductility
        Compression post-peak ductility coefficients
        ``(Ah, Bh, Ch, Dh)`` (``-ductility``; default
        ``(0.08, 0.003, 2.0, 1e-6)``).
    lch
        Fixed characteristic length used when ``auto_regularize`` is off
        (``-lch``; ``> 0``, default 1.0).
    auto_regularize
        Emit the bare ``-autoRegularization`` flag so each element scales
        its softening to its own size (default ``False``).
    implex
        Emit ``-implex`` for the IMPL-EX (extrapolated) integration.
    eta
        Duvaut-Lions viscoplastic relaxation time (``-eta``; ``>= 0``,
        TIME units; needs a positive time increment to bite). Default 0.
    ct_temper
        Compression->tension damage-coupling temper, one of ``"none"``
        (literal CDPM2, default), ``"alphat"``, ``"proj"`` (``-ctTemper``).
    hoop_k, hoop_fy
        Passive transverse-hoop confining stiffness ``K`` (``-hoop``;
        ``>= 0``) and its yield ``fy`` (``-hoopFy``; ``> 0``). Active ONLY
        through the ``BeamFiber`` view (e.g. ``NDFiberSection3d``); inert
        for solid 3-D / plane views.
    tension_law
        Post-peak tension softening law: ``"bilinear"`` (CDPM2, Grassl 2013
        Eq. 58) or ``"exp"`` (exponential) — ``-tensionLaw``. ``None``
        (default) emits nothing and takes the BUILD's default, which changed
        with the flag: bilinear from :data:`LADRUNO_CONCRETE3D_TENSION_LAW_MIN_BUILD`
        on. Pin it when a result must not depend on the build.
    eps_fc
        Raw CDPM2 compressive softening strain ``eps_fc`` (``-epsFc``;
        ``> 0``), bypassing ``Gc``. ``None`` (default): ``Gc`` is used —
        as a physical compressive fracture energy on builds at or after
        :data:`LADRUNO_CONCRETE3D_TENSION_LAW_MIN_BUILD`.
    gc_legacy
        Emit ``-gcLegacy``: the pre-energy reading, ``eps_fc = Gc / (fc *
        lch)`` at the current ``lch`` (``Gc`` is then not an energy).
        Exclusive with ``eps_fc`` (the parser keeps whichever comes last).
    flow_potential
        Plastic potential: ``"cdpm2"`` (full CDPM2 potential, Eq. 22-29) or
        ``"legacy"`` (the v1 flow) — ``-flowPotential``. ``None`` emits
        nothing (build default: ``cdpm2`` from
        :data:`LADRUNO_CONCRETE3D_FLOW_POTENTIAL_MIN_BUILD` on).
    ec
        Strain at peak compression. Informational only: it is **not**
        emitted (the fork has no such token); :meth:`from_fc` uses it to set
        the ductility coefficient ``Bh``.

    **Build floors.** The four options above are documented, not enforced
    (a bare hash cannot prove ancestry — the :data:`ASDP_MIN_FORK_BUILD`
    convention). An older build does not ignore them: its parser prints
    ``unknown option '-tensionLaw'`` and refuses the material, so a deck
    that sets them fails loud there rather than running the old law.
    """

    _CT_TEMPER: ClassVar[frozenset[str]] = frozenset({"none", "alphat", "proj"})

    E: float
    nu: float
    fc: float
    ft: float
    Gf: float
    Gc: float | None = None
    e: float | None = None
    kupfer: float = 1.16
    Df: float = 0.85
    As: float = 2.0
    rho: float = 0.0
    hardening: tuple[float, float] = (0.3, 0.01)
    ductility: tuple[float, float, float, float] = (0.08, 0.003, 2.0, 1.0e-6)
    lch: float = 1.0
    auto_regularize: bool = False
    implex: bool = False
    eta: float = 0.0
    ct_temper: str = "none"
    hoop_k: float = 0.0
    hoop_fy: float = 1.0e30
    tension_law: str | None = None
    eps_fc: float | None = None
    gc_legacy: bool = False
    flow_potential: str | None = None
    ec: float | None = None

    _TENSION_LAWS: ClassVar[frozenset[str]] = frozenset({"bilinear", "exp"})
    _FLOW_POTENTIALS: ClassVar[frozenset[str]] = frozenset({"cdpm2", "legacy"})

    def __post_init__(self) -> None:
        if self.ec is not None and self.ec <= 0:
            raise ValueError(f"LadrunoConcrete3D: ec must be > 0, got {self.ec!r}")
        if self.E <= 0:
            raise ValueError(f"LadrunoConcrete3D: E must be > 0, got {self.E!r}")
        if not (0.0 <= self.nu < 0.5):
            raise ValueError(
                f"LadrunoConcrete3D: nu must be in [0, 0.5), got {self.nu!r}"
            )
        if self.fc <= 0 or self.ft <= 0:
            raise ValueError(
                "LadrunoConcrete3D: fc, ft must be > 0 (positive magnitudes), "
                f"got fc={self.fc!r}, ft={self.ft!r}"
            )
        if self.ft >= self.fc:
            raise ValueError(
                f"LadrunoConcrete3D: need ft < fc, got ft={self.ft!r}, "
                f"fc={self.fc!r}"
            )
        if self.Gf <= 0:
            raise ValueError(
                f"LadrunoConcrete3D: Gf must be > 0, got {self.Gf!r}"
            )
        if self.Gc is not None and self.Gc <= 0:
            raise ValueError(
                f"LadrunoConcrete3D: Gc must be > 0 if supplied, got {self.Gc!r}"
            )
        if len(self.hardening) != 2:
            raise ValueError(
                "LadrunoConcrete3D: hardening must be a 2-tuple (qh0, Hp) "
                f"(the fork's -hardening reads two values), got {self.hardening!r}"
            )
        if self.Df <= 0:
            raise ValueError(f"LadrunoConcrete3D: Df must be > 0, got {self.Df!r}")
        if self.As < 1.0:
            raise ValueError(
                f"LadrunoConcrete3D: As must be >= 1, got {self.As!r}"
            )
        if self.e is not None:
            if not (0.5 < self.e <= 1.0):
                raise ValueError(
                    f"LadrunoConcrete3D: e must be in (0.5, 1], got {self.e!r}"
                )
            if self.kupfer != 1.16:
                raise ValueError(
                    "LadrunoConcrete3D: supply either e or a non-default "
                    "kupfer, not both (the fork's -e overrides -kupfer)."
                )
        elif self.kupfer <= 1.0:
            raise ValueError(
                f"LadrunoConcrete3D: kupfer (fcc/fc) must be > 1, got "
                f"{self.kupfer!r}"
            )
        if self.rho < 0:
            raise ValueError(
                f"LadrunoConcrete3D: rho must be >= 0, got {self.rho!r}"
            )
        if self.lch <= 0:
            raise ValueError(
                f"LadrunoConcrete3D: lch must be > 0, got {self.lch!r}"
            )
        if self.eta < 0:
            raise ValueError(
                f"LadrunoConcrete3D: eta must be >= 0, got {self.eta!r}"
            )
        if self.ct_temper not in self._CT_TEMPER:
            raise ValueError(
                "LadrunoConcrete3D: ct_temper must be one of "
                f"{sorted(self._CT_TEMPER)}, got {self.ct_temper!r}"
            )
        if self.hoop_k < 0:
            raise ValueError(
                f"LadrunoConcrete3D: hoop_k must be >= 0, got {self.hoop_k!r}"
            )
        if self.hoop_fy <= 0:
            raise ValueError(
                f"LadrunoConcrete3D: hoop_fy must be > 0, got {self.hoop_fy!r}"
            )
        if self.tension_law is not None and (
            self.tension_law not in self._TENSION_LAWS
        ):
            raise ValueError(
                "LadrunoConcrete3D: tension_law must be one of "
                f"{sorted(self._TENSION_LAWS)} or None, got "
                f"{self.tension_law!r}"
            )
        if self.flow_potential is not None and (
            self.flow_potential not in self._FLOW_POTENTIALS
        ):
            raise ValueError(
                "LadrunoConcrete3D: flow_potential must be one of "
                f"{sorted(self._FLOW_POTENTIALS)} or None, got "
                f"{self.flow_potential!r}"
            )
        if self.eps_fc is not None:
            if not (self.eps_fc > 0):
                raise ValueError(
                    f"LadrunoConcrete3D: eps_fc must be > 0, got "
                    f"{self.eps_fc!r}"
                )
            if self.gc_legacy:
                raise ValueError(
                    "LadrunoConcrete3D: eps_fc and gc_legacy are exclusive "
                    "(-epsFc sets eps_fc directly, -gcLegacy derives it from "
                    "Gc; the parser keeps whichever comes last)."
                )

    def _emit(self, emitter: Emitter, tag: int) -> None:
        args: list[float | int | str] = [
            self.E, self.nu, self.fc, self.ft, self.Gf, self._gc()
        ]
        if self.e is not None:
            args += ["-e", self.e]
        elif self.kupfer != 1.16:
            args += ["-kupfer", self.kupfer]
        # -Df and -hardening are always emitted: the deck must run the
        # values Python reports whatever the fork's constructor default.
        args += ["-Df", self.Df]
        if self.As != 2.0:
            args += ["-As", self.As]
        if self.rho:
            args += ["-rho", self.rho]
        args += ["-hardening", *self.hardening]
        if self.ductility != (0.08, 0.003, 2.0, 1.0e-6):
            args += ["-ductility", *self.ductility]
        if self.lch != 1.0:
            args += ["-lch", self.lch]
        if self.auto_regularize:
            args.append("-autoRegularization")
        if self.implex:
            args.append("-implex")
        if self.eta:
            args += ["-eta", self.eta]
        if self.ct_temper != "none":
            args += ["-ctTemper", self.ct_temper]
        if self.hoop_k:
            args += ["-hoop", self.hoop_k]
            if self.hoop_fy != 1.0e30:
                args += ["-hoopFy", self.hoop_fy]
        if self.tension_law is not None:
            args += ["-tensionLaw", self.tension_law]
        if self.eps_fc is not None:
            args += ["-epsFc", self.eps_fc]
        if self.gc_legacy:
            args.append("-gcLegacy")
        if self.flow_potential is not None:
            args += ["-flowPotential", self.flow_potential]
        emitter.nDMaterial("LadrunoConcrete3D", tag, *args)

    def _gc(self) -> float:
        """The emitted ``Gc``: the supplied value, else ``GC_OVER_GF * Gf``."""
        return self.Gc if self.Gc is not None else _laws.GC_OVER_GF * self.Gf

    def l_max(self) -> tuple[float, float]:
        r"""Crack-band snapback ceilings ``(l_max_t, l_max_c)``.

        .. math::
            l_{\max,t} = k\,\frac{E G_f}{f_t^2}, \qquad
            l_{\max,c} = \frac{2 E G_c}{f_c^2 (1 + H_p)}

        with ``k = 20/21`` for the CDPM2 bilinear law (``tension_law`` of
        ``"bilinear"`` or ``None``, the fork default) and ``k = 1`` for
        ``"exp"`` (:func:`._asdconcrete_laws.tension_snapback_factor`).
        ``Gc`` is the emitted value (``GC_OVER_GF * Gf`` when ``None``).
        The emit-time sweep (``sweep_asdconcrete_element_size``) warns when
        an element, or the fixed ``lch``, exceeds ``min(l_max_t, l_max_c)``.
        """
        gc = self._gc()
        hp = float(self.hardening[1])
        factor = _laws.tension_snapback_factor(self.tension_law)
        l_max_t = factor * self.E * self.Gf / (self.ft * self.ft)
        l_max_c = 2.0 * self.E * gc / ((self.fc * self.fc) * (1.0 + hp))
        return (l_max_t, l_max_c)

    @property
    def epsc0(self) -> float | None:
        """Alias for ec."""
        return self.ec

    def check_element_size(self, h_max: float, *, pg: str | None = None) -> None:
        """Raise ValueError if h_max exceeds min(l_max_t, l_max_c)."""
        if h_max <= 0:
            raise ValueError(f"LadrunoConcrete3D: h_max must be > 0, got {h_max!r}")
        l_max_t, l_max_c = self.l_max()
        l_ceil = min(l_max_t, l_max_c)
        if h_max > l_ceil:
            where = f" (PG {pg!r})" if pg is not None else ""
            raise ValueError(
                f"LadrunoConcrete3D: element size h_max={h_max:g} exceeds "
                f"snap-back ceiling min(l_max_t, l_max_c)={l_ceil:g}{where} "
                f"(l_max_t={l_max_t:g}, l_max_c={l_max_c:g}, ratio={h_max / l_ceil:.3f}). "
                f"Refine the mesh or adjust fracture energy to prevent snap-back."
            )

    @classmethod
    def from_fc(
        cls,
        fc: float,
        *,
        units: str = "MPa-mm-N",
        aggregate: str = "quartzite",
        **kwargs: Any,
    ) -> "LadrunoConcrete3D":
        r"""Build from the mean compressive strength ``fc`` (turnkey calibration).

        ``E``, ``nu``, ``ft``, ``Gf``, ``Gc``, ``ec``, ``Df``, ``hardening``,
        ``As`` and the ductility ``Bh`` come from
        :func:`._asdconcrete_laws.fib_mc2010_concrete_params` (its docstring
        cites each source); any of them can be overridden by keyword.
        ``units`` is an explicit preset (``"MPa-mm-N"``, ``"Pa-m-N"``,
        ``"kPa-m-kN"``, ``"psi-in-lbf"``, ``"ksi-in-kip"``). The CDPM2
        ``Df = 0.85`` / ``Hp = 0.01`` are the constructor's defaults too.
        ``flow_potential`` is left to the build.
        """
        params = _laws.fib_mc2010_concrete_params(
            fc, units=units, aggregate=aggregate
        )
        E = kwargs.pop("E", params.E)
        nu = kwargs.pop("nu", params.nu)
        ft = kwargs.pop("ft", params.ft)
        fc_val = kwargs.pop("fc", params.fc)
        Gf = kwargs.pop("Gf", kwargs.pop("Gt", params.Gf))
        Gc = kwargs.pop("Gc", params.Gc)
        ec = kwargs.pop("ec", kwargs.pop("eps_c1", kwargs.pop("epsc0", params.ec)))
        Df = kwargs.pop("Df", params.Df)
        hardening = kwargs.pop("hardening", params.hardening)
        if "ductility" in kwargs:
            ductility = kwargs.pop("ductility")
        else:
            bh = max(0.001, ec - fc_val / E)
            ductility = (0.08, bh, 2.0, 1.0e-6)
        As = kwargs.pop("As", params.As)
        auto_regularize = kwargs.pop("auto_regularize", True)
        tension_law = kwargs.pop("tension_law", "bilinear")
        ct_temper = kwargs.pop("ct_temper", "proj")
        return cls(
            E=E,
            nu=nu,
            fc=fc_val,
            ft=ft,
            Gf=Gf,
            Gc=Gc,
            Df=Df,
            hardening=hardening,
            ductility=ductility,
            As=As,
            auto_regularize=auto_regularize,
            tension_law=tension_law,
            ct_temper=ct_temper,
            ec=ec,
            **kwargs,
        )

    def dependencies(self) -> tuple[Primitive, ...]:
        return ()
