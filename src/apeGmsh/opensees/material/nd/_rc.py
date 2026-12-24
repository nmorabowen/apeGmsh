"""Reinforced-concrete ``nDMaterial`` primitives and the biaxial cohesive hinge
(re-exported by ``material.nd``)."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

if TYPE_CHECKING:
    # `Self` is 3.11+, but this module must import on the 3.10 that
    # `requires-python` promises. It appears only in the string
    # annotation on `with_law`, and the module runs
    # `from __future__ import annotations`, so it is never needed at run
    # time — guarding it with TYPE_CHECKING costs nothing and adds no
    # runtime dependency. The inner version split keeps a type checker
    # pointed at 3.10 happy too (typeshed ships the typing_extensions
    # stubs, so this resolves without the package being installed).
    if sys.version_info >= (3, 11):
        from typing import Self
    else:
        from typing_extensions import Self

from .. import _asdconcrete_laws as _laws
from ..._internal.types import NDMaterial, Primitive
from ...emitter.base import Emitter


# ---------------------------------------------------------------------------
# LadrunoRCConcrete / LadrunoRCFiniteStrain — RC plastic-damage + MCFT
# ---------------------------------------------------------------------------
#
# The two RC materials share ONE command grammar verified against the fork
# parsers ``OPS_LadrunoRCConcrete`` / ``OPS_LadrunoRCFiniteStrain`` (the
# finite-strain twin is the Hencky view of the same plastic-damage law). The
# grammar is centralized in the ``_LadrunoRC`` base so the two never drift —
# the only differences are the emitted command token (``_type``) and the
# ``is_finite_strain`` flag.
#
# Backbones are the same total-strain / nominal-stress / damage triples the
# fork builds via the ASDConcrete3D HardeningLaw c-tor, so the existing
# :mod:`._asdconcrete_laws` generator drives the :meth:`from_fc` convenience.

_TANGENT_MODES: dict[str, str | None] = {
    "consistent": None,
    "secant": "-secant",
    "numerical": "-numericalTangent",
}
_SHEAR_RETENTION: frozenset[str] = frozenset({"mcft", "const", "dsfm", "rots"})
_TENS_STIFF: frozenset[str] = frozenset({"off", "vc", "cm"})


@dataclass(frozen=True, kw_only=True, slots=True)
class _LadrunoRC(NDMaterial):
    r"""Shared base for the Ladruno-fork RC plastic-damage materials.

    Holds the full command grammar (backbones + the MCFT
    aggregate-interlock / tension-stiffening / IMPL-EX option set) common to
    :class:`LadrunoRCConcrete` and :class:`LadrunoRCFiniteStrain`. Concrete
    subclasses set the command token via ``_type`` only. Not exported / not
    instantiated directly.

    Parameters
    ----------
    E, nu, rho
        Young's modulus (``> 0``), Poisson's ratio (``[0, 0.5)``), density
        (``-rho``; ``>= 0``, emitted only when nonzero).
    Ce, Cs, Cd / Te, Ts, Td
        Compression / tension backbone points: total strain, nominal
        stress, damage ``d in [0, 1)``. ``Ce``/``Cs`` (and ``Te``/``Ts``)
        are required, equal length ``>= 2``; the damage lists ``Cd``/``Td``
        are optional (the fork pads them with zeros) — supply empty
        (default) or a list matching the strain/stress length.
    Kc
        Lubliner triaxial shape ratio ``[2/3, 1]`` (``-Kc``; default 2/3).
    beta
        Emit ``-beta`` (Lubliner dilatancy term).
    beta_floor
        Lower bound on the biaxial reduction factor (``-betaFloor``;
        default 0.1).
    lubliner_reduced
        Emit ``-lublinerReduced`` (reduced tension/compression coupling).
    tangent
        Tangent operator: ``"consistent"`` (default), ``"secant"``
        (``-secant``) or ``"numerical"`` (``-numericalTangent``).
    interlock, cyclic, xcrack
        Aggregate-interlock shear-retention toggles (``-interlock`` /
        ``-cyclic`` / ``-xcrack``). The fork implies the weaker flags from
        the stronger ones; emitted here verbatim as set.
    agg, crack_strain, crack_spacing, lch, beta_sr_min
        Interlock geometry / state inputs (``-agg`` 16.0, ``-crackStrain``
        0, ``-crackSpacing`` 0, ``-lch`` 0, ``-betaSrMin`` 0.01). Interlock
        needs ``crack_spacing`` or ``lch`` (in the model's length unit):
        with neither, the fork takes a crack spacing of 1.0 unit (not the
        element size), so construction raises ``ValueError``.
        ``shear_retention="rots"`` skips the fixed crack and needs neither.
    shear_retention, shear_ret_factor
        Crack-shear retention curve ``{"mcft" (default), "const", "dsfm",
        "rots"}`` (``-shearRetention``) and the ``const``-mode retention
        factor (``-shearRetFactor``; default 0.4).
    deg_kappa, deg_slip_ref, deg_min
        Slip-driven interlock-wear law (``-degKappa`` 0.5, ``-degSlipRef``
        0.01, ``-degMin`` 0.1; only meaningful under ``xcrack``).
    implex, implex_alpha, implex_control
        IMPL-EX integration: ``-implex`` flag, extrapolation factor
        (``-implexAlpha``; default 1.0), and the adaptive control
        ``(err_tol, time_red_lim)`` (``-implexControl``; ``None`` = off).
    tens_stiff, tens_stiff_c, tens_stiff_alpha
        Tension stiffening ``{"off" (default), "vc" (Bentz),
        "cm" (Collins-Mitchell)}`` (``-tensStiff``) with its coefficient
        (``-tensStiffC``; ``> 0`` in ``vc`` mode) and exponent
        (``-tensStiffAlpha``; default 1.0). ``tens_stiff_c=None`` (default)
        emits nothing, so the build's own ``vc`` default applies. That is
        500 (Collins-Mitchell 1991) on every build of the fork's
        ``ladruno`` branch. Fork PR #877 (unmerged; it re-lands the closed
        #873) changes it to 200 (Vecchio-Collins 1986), so a flag-free deck
        will mean different things either side of that merge. Pass
        ``tens_stiff_c`` explicitly to pin the curve.
    beta_c
        MCFT compression-softening coefficient ``beta = 1/(0.8 + C eps1)``
        (``-betaC``; ``> 0``). ``None`` (default) emits nothing, so the
        hard-wired ``C = 170`` applies (Vecchio & Collins 1986 use
        ``0.34/|eps'c|``, i.e. ``C=189`` for the PV20 panel). **Not on
        the fork's ``ladruno`` branch yet** (see
        :data:`LADRUNO_RC_C2_MIN_BUILD`): a build without it silently
        discards the flag, so the live route refuses it and the Tcl /
        openseespy emitters warn (:class:`LadrunoRCBuildWarning`).
    cracked_nu
        Poisson's ratio used once the in-plane principal tensile strain
        reaches the cracking strain (``-crackedNu``; ``[0, 0.5)``). ``None``
        (default) emits nothing, so the elastic ``nu`` is kept after
        cracking (pre-C2 behaviour). PV20 finding (measured on a fork
        PR #873 build): keeping the elastic ``nu`` after cracking
        overstates shear strength by 8-10 %; ``cracked_nu=0`` reproduces
        the MCFT hand solution. Same build gate as ``beta_c``.
    auto_regularization
        Crack-band (Bazant-Oh) reference length (``-autoRegularization
        $lch_ref``; ``> 0``). ``None`` (default) = off / baseline-identical.
    fc, ft, Gf, Gc, epsc0
        Provenance from :meth:`from_fc` (strengths, fracture energies, peak
        compressive strain). Not emitted: the backbones carry them.
    """

    _type: ClassVar[str] = ""

    E: float
    nu: float
    Ce: tuple[float, ...]
    Cs: tuple[float, ...]
    Te: tuple[float, ...]
    Ts: tuple[float, ...]
    Cd: tuple[float, ...] = ()
    Td: tuple[float, ...] = ()
    rho: float = 0.0
    Kc: float = 2.0 / 3.0
    beta: bool = False
    beta_floor: float = 0.1
    lubliner_reduced: bool = False
    tangent: str = "consistent"
    interlock: bool = False
    cyclic: bool = False
    xcrack: bool = False
    agg: float = 16.0
    crack_strain: float = 0.0
    crack_spacing: float = 0.0
    lch: float = 0.0
    beta_sr_min: float = 0.01
    shear_retention: str = "mcft"
    shear_ret_factor: float = 0.4
    deg_kappa: float = 0.5
    deg_slip_ref: float = 0.01
    deg_min: float = 0.1
    implex: bool = False
    implex_alpha: float = 1.0
    implex_control: tuple[float, float] | None = None
    tens_stiff: str = "off"
    tens_stiff_c: float | None = None
    tens_stiff_alpha: float = 1.0
    beta_c: float | None = None
    cracked_nu: float | None = None
    auto_regularization: float | None = None
    fc: float | None = None
    ft: float | None = None
    Gf: float | None = None
    Gc: float | None = None
    epsc0: float | None = None

    @classmethod
    def from_fc(
        cls,
        fc: float | None = None,
        *,
        E: float | None = None,
        nu: float | None = None,
        ft: float | None = None,
        Gf: float | None = None,
        Gc: float | None = None,
        lch_ref: float | None = None,
        rho: float = 0.0,
        regularize: bool = True,
        calibration: str = "legacy",
        units: str = "MPa-mm-N",
        aggregate: str = "quartzite",
        **kwargs: Any,
    ) -> "Self":
        """Build from physical inputs, generating the backbones in Python.

        ``calibration="legacy"`` (default) is the historical rule, unchanged:
        ``E`` and ``nu`` are required; ``ft`` defaults to ``0.1*fc``,
        ``Gf``/``Gc`` to the CEB-FIP correlations; ``lch_ref`` to the native
        self-derived band width. It mirrors :meth:`ASDConcrete3D.from_fc`.

        ``calibration="mc2010"`` opts into the turnkey calibration of
        :func:`._asdconcrete_laws.fib_mc2010_concrete_params` (``fc`` is the
        mean strength in the explicit ``units`` preset; ``E``, ``nu``,
        ``ft``, ``Gf``, ``Gc`` and the peak strain ``ec`` are derived, each
        overridable by keyword).

        ``regularize=True`` (default) wires ``-autoRegularization $lch_ref``
        so the crack-band softening is mesh-objective. Extra ``kwargs`` pass
        straight through to the constructor (e.g. ``interlock=True``,
        ``tens_stiff="vc"``).
        """
        if fc is None:
            raise ValueError(f"{cls.__name__}.from_fc: fc must be provided")
        if fc <= 0:
            raise ValueError(
                f"{cls.__name__}.from_fc: fc must be > 0, got {fc!r}"
            )
        for label, val in (("E", E), ("ft", ft), ("Gf", Gf), ("Gc", Gc),
                           ("lch_ref", lch_ref)):
            if val is not None and val <= 0:
                raise ValueError(
                    f"{cls.__name__}.from_fc: {label} must be > 0 if supplied, "
                    f"got {val!r}"
                )
        ec_val: float | None = kwargs.pop("ec", kwargs.pop("epsc0", None))
        if calibration == "legacy":
            if E is None or nu is None:
                raise ValueError(
                    f"{cls.__name__}.from_fc: calibration='legacy' needs E and "
                    "nu; pass calibration='mc2010' to derive them from fc"
                )
            if aggregate != "quartzite":
                raise ValueError(
                    f"{cls.__name__}.from_fc: aggregate applies only to "
                    "calibration='mc2010'"
                )
            E_val, nu_val = E, nu
            ft_val = ft if ft is not None else _laws.default_ft(fc)
            Gf_val = Gf if Gf is not None else _laws.ceb_fip_Gf(fc, units=units)
            Gc_val = Gc if Gc is not None else _laws.ceb_fip_Gc(fc, ft_val, Gf_val)
        elif calibration == "mc2010":
            params = _laws.fib_mc2010_concrete_params(
                fc, units=units, aggregate=aggregate
            )
            E_val = E if E is not None else params.E
            nu_val = nu if nu is not None else params.nu
            ft_val = ft if ft is not None else params.ft
            Gf_val = Gf if Gf is not None else params.Gf
            Gc_val = Gc if Gc is not None else params.Gc
            ec_val = ec_val if ec_val is not None else params.ec
        else:
            raise ValueError(
                f"{cls.__name__}.from_fc: calibration must be 'legacy' or "
                f"'mc2010', got {calibration!r}"
            )

        lch = lch_ref if lch_ref is not None else _laws.auto_lch_ref(
            E_val, fc, ft_val, Gf_val, Gc_val, ec=ec_val
        )
        Te, Ts, Td = _laws.make_tension(E_val, ft_val, Gf_val, lch)
        Ce, Cs, Cd = _laws.make_compression(E_val, fc, Gc_val, lch, ec=ec_val)
        return cls(
            E=E_val, nu=nu_val,
            Ce=tuple(Ce), Cs=tuple(Cs), Cd=tuple(Cd),
            Te=tuple(Te), Ts=tuple(Ts), Td=tuple(Td),
            rho=rho,
            auto_regularization=(lch if regularize else None),
            fc=fc,
            ft=ft_val,
            Gf=Gf_val,
            Gc=Gc_val,
            epsc0=ec_val,
            **kwargs,
        )

    def __post_init__(self) -> None:
        if self.E <= 0:
            raise ValueError(f"{self._type}: E must be > 0, got {self.E!r}")
        if not (0.0 <= self.nu < 0.5):
            raise ValueError(
                f"{self._type}: nu must be in [0, 0.5), got {self.nu!r}"
            )
        for side, e, s, d in (("compression", self.Ce, self.Cs, self.Cd),
                              ("tension", self.Te, self.Ts, self.Td)):
            if len(e) != len(s):
                raise ValueError(
                    f"{self._type}: {side} strain/stress lists must share "
                    f"length, got {len(e)}/{len(s)}"
                )
            if len(e) < 2:
                raise ValueError(
                    f"{self._type}: {side} backbone needs >= 2 points, "
                    f"got {len(e)}"
                )
            if d and len(d) != len(e):
                raise ValueError(
                    f"{self._type}: {side} damage list, when given, must "
                    f"match the backbone length, got {len(d)} vs {len(e)}"
                )
            for dmg in d:
                if not (0.0 <= dmg < 1.0):
                    raise ValueError(
                        f"{self._type}: {side} damage must be in [0, 1), "
                        f"got {dmg!r}"
                    )
        if not (2.0 / 3.0 <= self.Kc <= 1.0):
            raise ValueError(
                f"{self._type}: Kc must be in [2/3, 1], got {self.Kc!r}"
            )
        if self.rho < 0:
            raise ValueError(f"{self._type}: rho must be >= 0, got {self.rho!r}")
        if self.tangent not in _TANGENT_MODES:
            raise ValueError(
                f"{self._type}: tangent must be one of "
                f"{sorted(_TANGENT_MODES)}, got {self.tangent!r}"
            )
        if self.shear_retention not in _SHEAR_RETENTION:
            raise ValueError(
                f"{self._type}: shear_retention must be one of "
                f"{sorted(_SHEAR_RETENTION)}, got {self.shear_retention!r}"
            )
        if self.tens_stiff not in _TENS_STIFF:
            raise ValueError(
                f"{self._type}: tens_stiff must be one of "
                f"{sorted(_TENS_STIFF)}, got {self.tens_stiff!r}"
            )
        # The fork builds the crack width from crack_spacing, else lch, else
        # 1.0 length unit (LadrunoRCKernel.h); "rots" never builds it.
        fixed_crack = (
            self.interlock or self.cyclic or self.xcrack
            or self.shear_retention in ("const", "dsfm")
        ) and self.shear_retention != "rots"
        if fixed_crack and self.crack_spacing <= 0 and self.lch <= 0:
            raise ValueError(
                f"{self._type}: aggregate interlock needs a crack spacing. "
                "Pass crack_spacing (or lch) in the model's length unit; "
                "without it the fork assumes 1.0 length unit."
            )
        if (
            self.tens_stiff == "vc"
            and self.tens_stiff_c is not None
            and self.tens_stiff_c <= 0
        ):
            raise ValueError(
                f"{self._type}: tens_stiff_c must be > 0 in 'vc' mode, got "
                f"{self.tens_stiff_c!r}"
            )
        if self.beta_c is not None and self.beta_c <= 0:
            raise ValueError(
                f"{self._type}: beta_c must be > 0, got {self.beta_c!r}"
            )
        if self.cracked_nu is not None and not (0.0 <= self.cracked_nu < 0.5):
            raise ValueError(
                f"{self._type}: cracked_nu must be in [0, 0.5), got "
                f"{self.cracked_nu!r}"
            )
        if self.implex_control is not None and len(self.implex_control) != 2:
            raise ValueError(
                f"{self._type}: implex_control must be (err_tol, "
                f"time_red_lim), got {self.implex_control!r}"
            )
        if self.auto_regularization is not None and self.auto_regularization <= 0:
            raise ValueError(
                f"{self._type}: auto_regularization (lch_ref) must be > 0, "
                f"got {self.auto_regularization!r}"
            )
        if self.epsc0 is not None and self.epsc0 <= 0:
            raise ValueError(f"{self._type}: epsc0 must be > 0, got {self.epsc0!r}")

    @property
    def ec(self) -> float | None:
        """Alias for epsc0."""
        return self.epsc0

    def l_max(self) -> tuple[float, float]:
        r"""Element sizes ``(l_max_t, l_max_c)`` above which regularization floors.

        The backbones are tabulated, so there is no closed-form softening
        law: the ceiling is read off the tables exactly as the fork's
        ``ladruno_rc_kernel::regularize`` sees them
        (:func:`._asdconcrete_laws.rc_regularization_lch_max`). Above it
        the fork clamps the rescaled energy to its snap-back floor and the
        response is no longer mesh-objective. Needs
        ``auto_regularization`` (without it the tables are never rescaled).
        The emit-time sweep (``sweep_asdconcrete_element_size``) warns when
        an element exceeds ``min(l_max_t, l_max_c)``.
        """
        if self.auto_regularization is None:
            raise ValueError(
                f"{self._type}: l_max needs auto_regularization (lch_ref); "
                "without -autoRegularization the backbones are not rescaled "
                "by element size"
            )
        lref = self.auto_regularization
        l_max_t = _laws.rc_regularization_lch_max(
            self.Te, self.Ts, self.Td, self.E, lref)
        l_max_c = _laws.rc_regularization_lch_max(
            self.Ce, self.Cs, self.Cd, self.E, lref)
        return (l_max_t, l_max_c)

    def check_element_size(self, h_max: float, *, pg: str | None = None) -> None:
        """Raise ValueError if h_max exceeds min(l_max_t, l_max_c)."""
        if h_max <= 0:
            raise ValueError(f"{self._type}: h_max must be > 0, got {h_max!r}")
        l_max_t, l_max_c = self.l_max()
        l_ceil = min(l_max_t, l_max_c)
        if h_max > l_ceil:
            where = f" (PG {pg!r})" if pg is not None else ""
            raise ValueError(
                f"{self._type}: element size h_max={h_max:g} exceeds "
                f"snap-back ceiling min(l_max_t, l_max_c)={l_ceil:g}{where} "
                f"(l_max_t={l_max_t:g}, l_max_c={l_max_c:g}, ratio={h_max / l_ceil:.3f})."
            )

    def _emit(self, emitter: Emitter, tag: int) -> None:
        args: list[float | int | str] = [self.E, self.nu]
        args += ["-Ce", *self.Ce, "-Cs", *self.Cs]
        if self.Cd:
            args += ["-Cd", *self.Cd]
        args += ["-Te", *self.Te, "-Ts", *self.Ts]
        if self.Td:
            args += ["-Td", *self.Td]
        if self.Kc != 2.0 / 3.0:
            args += ["-Kc", self.Kc]
        if self.beta:
            args.append("-beta")
        if self.beta_floor != 0.1:
            args += ["-betaFloor", self.beta_floor]
        if self.lubliner_reduced:
            args.append("-lublinerReduced")
        if self.rho:
            args += ["-rho", self.rho]
        tan_flag = _TANGENT_MODES[self.tangent]
        if tan_flag is not None:
            args.append(tan_flag)
        if self.interlock:
            args.append("-interlock")
        if self.cyclic:
            args.append("-cyclic")
        if self.agg != 16.0:
            args += ["-agg", self.agg]
        if self.crack_strain:
            args += ["-crackStrain", self.crack_strain]
        if self.crack_spacing:
            args += ["-crackSpacing", self.crack_spacing]
        if self.lch:
            args += ["-lch", self.lch]
        if self.beta_sr_min != 0.01:
            args += ["-betaSrMin", self.beta_sr_min]
        if self.xcrack:
            args.append("-xcrack")
        if self.deg_kappa != 0.5:
            args += ["-degKappa", self.deg_kappa]
        if self.deg_slip_ref != 0.01:
            args += ["-degSlipRef", self.deg_slip_ref]
        if self.deg_min != 0.1:
            args += ["-degMin", self.deg_min]
        if self.implex:
            args.append("-implex")
        if self.implex_alpha != 1.0:
            args += ["-implexAlpha", self.implex_alpha]
        if self.implex_control is not None:
            args += ["-implexControl", *self.implex_control]
        if self.shear_retention != "mcft":
            args += ["-shearRetention", self.shear_retention]
        if self.shear_ret_factor != 0.4:
            args += ["-shearRetFactor", self.shear_ret_factor]
        if self.tens_stiff != "off":
            args += ["-tensStiff", self.tens_stiff]
        if self.tens_stiff_c is not None:
            args += ["-tensStiffC", self.tens_stiff_c]
        if self.tens_stiff_alpha != 1.0:
            args += ["-tensStiffAlpha", self.tens_stiff_alpha]
        if self.beta_c is not None:
            args += ["-betaC", self.beta_c]
        if self.cracked_nu is not None:
            args += ["-crackedNu", self.cracked_nu]
        if self.auto_regularization is not None:
            args += ["-autoRegularization", self.auto_regularization]
        emitter.nDMaterial(self._type, tag, *args)

    def dependencies(self) -> tuple[Primitive, ...]:
        return ()


@dataclass(frozen=True, kw_only=True, slots=True)
class LadrunoRCConcrete(_LadrunoRC):
    r"""``nDMaterial LadrunoRCConcrete`` — RC plastic-damage + MCFT (Ladruno fork).

    OpenSees command (Ladruno fork, ``ND_TAG`` **LadrunoRCConcrete**)::

        nDMaterial LadrunoRCConcrete tag E nu \
            -Ce {..} -Cs {..} [-Cd {..}] -Te {..} -Ts {..} [-Td {..}] \
            [-Kc Kc] [-beta] [-betaFloor f] [-lublinerReduced] [-rho rho] \
            [-secant | -numericalTangent] [interlock/MCFT flags...] \
            [-tensStiff vc|cm ...] [-betaC C] [-crackedNu nu] \
            [-autoRegularization lch_ref]

    A small-strain solid-concrete plastic-damage material with MCFT-style
    compression softening and (optionally) aggregate-interlock crack-shear
    retention and tension stiffening — the workhorse for cracked RC walls
    and shells. Prefer the :meth:`from_fc` constructor for the everyday
    physical-input path. See :class:`_LadrunoRC` for the full parameter set.

    .. note::
       Fork-only. Emission works on any build; errors at ``ops.run()`` on
       stock ``openseespy``.
    """

    _type: ClassVar[str] = "LadrunoRCConcrete"


@dataclass(frozen=True, kw_only=True, slots=True)
class LadrunoRCFiniteStrain(_LadrunoRC):
    r"""``nDMaterial LadrunoRCFiniteStrain`` — finite-strain RC plastic-damage.

    OpenSees command (Ladruno fork)::

        nDMaterial LadrunoRCFiniteStrain tag E nu -Ce {..} -Cs {..} ...

    The Hencky (logarithmic) finite-strain view of :class:`LadrunoRCConcrete`
    — identical plastic-damage + MCFT law, evaluated at large rotation /
    large strain. A ``FiniteStrainNDMaterial`` (driven by ``setTrialF``); the
    consumer is ``LadrunoBrick ... -geom finite``. Same command grammar as
    :class:`LadrunoRCConcrete` (see :class:`_LadrunoRC`).

    .. note::
       Fork-only. Emission works on any build; errors at ``ops.run()`` on
       stock ``openseespy``.
    """

    is_finite_strain: ClassVar[bool] = True
    _type: ClassVar[str] = "LadrunoRCFiniteStrain"


# ---------------------------------------------------------------------------
# LadrunoCohesiveHingeBiaxial — coupled Mz-My cohesive hinge surface (fork)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True, slots=True)
class LadrunoCohesiveHingeBiaxial(NDMaterial):
    r"""``nDMaterial LadrunoCohesiveHingeBiaxial`` — coupled biaxial cohesive hinge.

    OpenSees command (Ladruno fork, ``ND_TAG`` **33004**)::

        nDMaterial LadrunoCohesiveHingeBiaxial tag Mcz Gfz Mcy Gfy \
            [-exp | -linear] [-penaltyRatio r] [-bk eta] \
            [-pm P0 [alpha]] [-pmBal P0c P0t Pbal Mbal_ratio] [-implex]

    The coupled strong-axis/weak-axis (Mz–My) cohesive interaction surface
    that drives the biaxial embedded hinge of
    ``LadrunoDispBeamColumn -hingeBiaxial*``. Each axis carries its own
    cohesive moment ``Mc`` and fracture energy ``Gf``; the mixed-mode
    fracture energy follows the Benzeggagh-Kenane law
    ``Gf_mix = Gfz + (Gfy - Gfz)·wy^eta``.

    .. note::
       Fork-only. Emission produces a deck line on any build; the material
       is unavailable on stock ``openseespy`` and bites only at
       ``ops.run()``. Despite being an ``nDMaterial`` it is a hinge-interaction
       law, not a continuum constitutive model — its sole consumer is the
       biaxial ``LadrunoDispBeamColumn`` hinge.

    Parameters
    ----------
    Mcz, Mcy
        Strong-axis (Mz) and weak-axis (My) cohesive moment capacities
        (both > 0).
    Gfz, Gfy
        Strong-/weak-axis fracture energies per hinge (both > 0).
    softening
        Softening envelope shape: ``"exponential"`` (default, ``-exp``) or
        ``"linear"`` (``-linear``).
    penalty_ratio
        Multiplier on the per-axis snapback-floor penalty
        (``-penaltyRatio``; default 1000, must be > 0).
    bk_eta
        Benzeggagh-Kenane mode-mix exponent (``-bk``; default 1.0, must be
        > 0).
    pm
        Optional symmetric parabolic axial-moment interaction ``P0`` or
        ``(P0, alpha)`` (``-pm P0 [alpha]``, ``P0 > 0``). Mutually exclusive
        with ``pm_bal``.
    pm_bal
        Optional asymmetric RC balanced-point axial-moment interaction
        4-tuple ``(P0c, P0t, Pbal, Mbal_ratio)`` (``-pmBal P0c P0t Pbal
        Mbal_ratio``, with ``P0c > 0``, ``P0t > 0``, ``0 < Pbal < P0c``, and
        ``Mbal_ratio >= 1.0``). Mutually exclusive with ``pm``.
    implex
        If ``True``, append ``-implex`` for IMPLEX integration.
    """

    _SOFTENING: ClassVar[frozenset[str]] = frozenset({"exponential", "linear"})

    Mcz: float
    Gfz: float
    Mcy: float
    Gfy: float
    softening: str = "exponential"
    penalty_ratio: float = 1000.0
    bk_eta: float = 1.0
    pm: float | tuple[float, float] | None = None
    pm_bal: tuple[float, float, float, float] | None = None
    implex: bool = False

    def __post_init__(self) -> None:
        for label, val in (("Mcz", self.Mcz), ("Gfz", self.Gfz),
                           ("Mcy", self.Mcy), ("Gfy", self.Gfy)):
            if val <= 0:
                raise ValueError(
                    f"LadrunoCohesiveHingeBiaxial: {label} must be > 0, got "
                    f"{val!r}"
                )
        if self.softening not in self._SOFTENING:
            raise ValueError(
                "LadrunoCohesiveHingeBiaxial: softening must be one of "
                f"{sorted(self._SOFTENING)}, got {self.softening!r}"
            )
        if self.penalty_ratio <= 0:
            raise ValueError(
                "LadrunoCohesiveHingeBiaxial: penalty_ratio must be > 0, got "
                f"{self.penalty_ratio!r}"
            )
        if self.bk_eta <= 0:
            raise ValueError(
                "LadrunoCohesiveHingeBiaxial: bk_eta must be > 0, got "
                f"{self.bk_eta!r}"
            )
        if self.pm is not None:
            if isinstance(self.pm, tuple):
                if len(self.pm) != 2:
                    raise ValueError(
                        "LadrunoCohesiveHingeBiaxial: pm tuple must have length 2 "
                        f"(P0, alpha), got {self.pm!r}"
                    )
                p0, alpha = self.pm
                if isinstance(p0, bool) or not (p0 > 0) or p0 == float("inf"):
                    raise ValueError(
                        "LadrunoCohesiveHingeBiaxial: pm P0 must be finite and > 0, "
                        f"got {p0!r}"
                    )
                if (
                    isinstance(alpha, bool)
                    or not (alpha == alpha)
                    or alpha in (float("inf"), float("-inf"))
                ):
                    raise ValueError(
                        "LadrunoCohesiveHingeBiaxial: pm alpha must be finite, "
                        f"got {alpha!r}"
                    )
            else:
                if (
                    isinstance(self.pm, bool)
                    or not (self.pm > 0)
                    or self.pm == float("inf")
                ):
                    raise ValueError(
                        "LadrunoCohesiveHingeBiaxial: pm P0 must be finite and > 0, "
                        f"got {self.pm!r}"
                    )
        if self.pm_bal is not None:
            if self.pm is not None:
                raise ValueError(
                    "LadrunoCohesiveHingeBiaxial: pm and pm_bal are mutually "
                    "exclusive."
                )
            if not isinstance(self.pm_bal, tuple) or len(self.pm_bal) != 4:
                raise ValueError(
                    "LadrunoCohesiveHingeBiaxial: pm_bal must be a 4-tuple "
                    f"(P0c, P0t, Pbal, Mbal_ratio), got {self.pm_bal!r}"
                )
            for val in self.pm_bal:
                if (
                    isinstance(val, bool)
                    or not isinstance(val, (int, float))
                    or not (val == val)
                    or val in (float("inf"), float("-inf"))
                ):
                    raise ValueError(
                        "LadrunoCohesiveHingeBiaxial: pm_bal values must be "
                        f"finite numbers, got {self.pm_bal!r}"
                    )
            p0c, p0t, pbal, mbal_ratio = self.pm_bal
            if not (p0c > 0):
                raise ValueError(
                    "LadrunoCohesiveHingeBiaxial: pm_bal P0c must be > 0, "
                    f"got {p0c!r}"
                )
            if not (p0t > 0):
                raise ValueError(
                    "LadrunoCohesiveHingeBiaxial: pm_bal P0t must be > 0, "
                    f"got {p0t!r}"
                )
            if not (0.0 < pbal < p0c):
                raise ValueError(
                    "LadrunoCohesiveHingeBiaxial: pm_bal Pbal must satisfy "
                    f"0 < Pbal < P0c, got Pbal={pbal!r}, P0c={p0c!r}"
                )
            if not (mbal_ratio >= 1.0):
                raise ValueError(
                    "LadrunoCohesiveHingeBiaxial: pm_bal Mbal_ratio must be "
                    f">= 1.0, got {mbal_ratio!r}"
                )

    def _emit(self, emitter: Emitter, tag: int) -> None:
        args: list[float | str] = [self.Mcz, self.Gfz, self.Mcy, self.Gfy]
        if self.softening == "linear":
            args.append("-linear")
        if self.penalty_ratio != 1000.0:
            args += ["-penaltyRatio", self.penalty_ratio]
        if self.bk_eta != 1.0:
            args += ["-bk", self.bk_eta]
        if self.pm is not None:
            if isinstance(self.pm, tuple):
                args += ["-pm", float(self.pm[0]), float(self.pm[1])]
            else:
                args += ["-pm", float(self.pm)]
        if self.pm_bal is not None:
            args += [
                "-pmBal",
                float(self.pm_bal[0]),
                float(self.pm_bal[1]),
                float(self.pm_bal[2]),
                float(self.pm_bal[3]),
            ]
        if self.implex:
            args.append("-implex")
        emitter.nDMaterial("LadrunoCohesiveHingeBiaxial", tag, *args)

    def dependencies(self) -> tuple[Primitive, ...]:
        return ()
