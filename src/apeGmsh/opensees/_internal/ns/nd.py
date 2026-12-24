"""
``_NDMaterialNS`` — backs ``ops.nDMaterial.<Type>(...)``.

Phase 1B populates this with one typed method per OpenSees nD material.
Each method constructs the matching ``@dataclass(frozen=...)`` instance
from :mod:`apeGmsh.opensees.material.nd` and registers it with the
bridge so a tag is allocated.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, TypeVar

from ...material.nd import (
    ASDConcrete3D,
    ASDConcrete3D as _ASDConcrete3DCls,
    ASDPlasticMaterial3D as _ASDPlasticMaterial3DCls,
    DruckerPrager,
    ElasticIsotropic,
    InitDefGrad,
    J2Plasticity,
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
    MohrCoulombSoil as _build_mohr_coulomb_soil,
    MohrCoulombTensionCutoffSoil as _build_mohr_coulomb_tc_soil,
    HoekBrownRock as _build_hoek_brown_rock,
    PlaneStrain,
    PlaneStressRebar,
    PlateFiber,
    PlateFromPlaneStress,
    PlateRebar,
    SAniSandMS,
    StagedStrain,
)
from ...material.nd_soil import (
    Backbone,
    PM4Sand,
    PM4Silt,
    PressureDependMultiYield,
    PressureDependMultiYield02,
    PressureIndependMultiYield,
)
from ..types import NDMaterial, UniaxialMaterial
from ._base import _BridgeNamespace



__all__ = ["_NDMaterialNS"]

#: The two LadrunoRC subclasses share the identical ``from_fc`` grammar; this
#: restricted TypeVar lets :meth:`_NDMaterialNS._build_rc` flow the concrete
#: subclass type through (``from_fc`` returns ``Self``), so each public method
#: keeps its narrow declared return type.
_RC = TypeVar("_RC", LadrunoRCConcrete, LadrunoRCFiniteStrain)


class _NDMaterialNS(_BridgeNamespace):
    """``ops.nDMaterial.<Type>(...)`` — Phase 1B materials."""

    def ElasticIsotropic(
        self,
        *,
        E: float,
        nu: float,
        rho: float = 0.0,
        name: str | None = None,
    ) -> ElasticIsotropic:
        """Register an :class:`ElasticIsotropic` continuum material."""
        return self._bridge._register(
            ElasticIsotropic(E=E, nu=nu, rho=rho), name=name
        )

    def J2Plasticity(
        self,
        *,
        K: float,
        G: float,
        sig0: float,
        sigInf: float,
        delta: float,
        H: float,
        eta: float = 0.0,
        name: str | None = None,
    ) -> J2Plasticity:
        """Register a :class:`J2Plasticity` continuum material."""
        return self._bridge._register(
            J2Plasticity(
                K=K,
                G=G,
                sig0=sig0,
                sigInf=sigInf,
                delta=delta,
                H=H,
                eta=eta,
            ),
            name=name,
        )

    def DruckerPrager(
        self,
        *,
        K: float,
        G: float,
        sigmaY: float,
        rho: float,
        rhoBar: float,
        Kinf: float,
        Ko: float,
        delta1: float,
        delta2: float,
        H: float,
        theta: float,
        density: float = 0.0,
        atm: float | None = None,
        name: str | None = None,
    ) -> DruckerPrager:
        """Register a :class:`DruckerPrager` continuum material."""
        return self._bridge._register(
            DruckerPrager(
                K=K,
                G=G,
                sigmaY=sigmaY,
                rho=rho,
                rhoBar=rhoBar,
                Kinf=Kinf,
                Ko=Ko,
                delta1=delta1,
                delta2=delta2,
                H=H,
                theta=theta,
                density=density,
                atm=atm,
            ),
            name=name,
        )

    def ManzariDafalias(
        self,
        *,
        G0: float,
        nu: float,
        e_init: float,
        Mc: float,
        c: float,
        lambda_c: float,
        e0: float,
        ksi: float,
        P_atm: float,
        m: float,
        h0: float,
        Ch: float,
        nb: float,
        A0: float,
        nd: float,
        z_max: float,
        cz: float,
        rho: float,
        int_scheme: int = 1,
        tan_type: int = 0,
        jaco_type: int = 1,
        tol_f: float = 1e-7,
        tol_r: float = 1e-7,
        name: str | None = None,
    ) -> ManzariDafalias:
        """Register a :class:`ManzariDafalias` SANISAND-2004 sand material.

        See the class for the full parameter table. ``int_scheme`` accepts
        ``0..9`` and ``45``, but ``3`` and ``5`` warn
        (:class:`SanisandIntegrationWarning`) — they run without error
        control. The five optional integration arguments are emitted
        all-or-nothing.
        """
        return self._bridge._register(
            ManzariDafalias(
                G0=G0,
                nu=nu,
                e_init=e_init,
                Mc=Mc,
                c=c,
                lambda_c=lambda_c,
                e0=e0,
                ksi=ksi,
                P_atm=P_atm,
                m=m,
                h0=h0,
                Ch=Ch,
                nb=nb,
                A0=A0,
                nd=nd,
                z_max=z_max,
                cz=cz,
                rho=rho,
                int_scheme=int_scheme,
                tan_type=tan_type,
                jaco_type=jaco_type,
                tol_f=tol_f,
                tol_r=tol_r,
            ),
            name=name,
        )

    def PressureIndependMultiYield(
        self,
        *,
        nd: Literal[2, 3],
        rho: float,
        ref_shear_modulus: float,
        ref_bulk_modulus: float,
        cohesion: float,
        peak_shear_strain: float = 0.1,
        friction_angle: float = 0.0,
        ref_pressure: float = 100.0,
        press_depend_coe: float = 0.0,
        n_surf: int = 20,
        backbone: Backbone | None = None,
        name: str | None = None,
    ) -> PressureIndependMultiYield:
        """Register a :class:`PressureIndependMultiYield`: a total-stress multi-
        yield clay. ``backbone`` (``(shear strain, G/Gmax)`` pairs) replaces
        the ``n_surf`` automatic surfaces.

        See the class for the parameter table and its checks.
        """
        return self._bridge._register(
            PressureIndependMultiYield(
                nd=nd,
                rho=rho,
                ref_shear_modulus=ref_shear_modulus,
                ref_bulk_modulus=ref_bulk_modulus,
                cohesion=cohesion,
                peak_shear_strain=peak_shear_strain,
                friction_angle=friction_angle,
                ref_pressure=ref_pressure,
                press_depend_coe=press_depend_coe,
                n_surf=n_surf,
                backbone=backbone,
            ),
            name=name,
        )

    def PressureDependMultiYield(
        self,
        *,
        nd: Literal[2, 3],
        rho: float,
        ref_shear_modulus: float,
        ref_bulk_modulus: float,
        friction_angle: float,
        peak_shear_strain: float,
        ref_pressure: float,
        press_depend_coe: float,
        pt_angle: float,
        contrac: float,
        dilat1: float,
        dilat2: float,
        liquefac1: float,
        liquefac2: float,
        liquefac4: float,
        n_surf: int = 20,
        backbone: Backbone | None = None,
        e: float = 0.6,
        vol_limit1: float = 0.9,
        vol_limit2: float = 0.02,
        vol_limit3: float = 0.7,
        atm: float = 101.0,
        cohesion: float = 0.3,
        hv: float = 0.0,
        pv: float = 1.0,
        name: str | None = None,
    ) -> PressureDependMultiYield:
        """Register a :class:`PressureDependMultiYield`: an effective-stress
        multi-yield sand. The optional block is emitted in full with OpenSees'
        defaults.

        See the class for the parameter table and its checks.
        """
        return self._bridge._register(
            PressureDependMultiYield(
                nd=nd,
                rho=rho,
                ref_shear_modulus=ref_shear_modulus,
                ref_bulk_modulus=ref_bulk_modulus,
                friction_angle=friction_angle,
                peak_shear_strain=peak_shear_strain,
                ref_pressure=ref_pressure,
                press_depend_coe=press_depend_coe,
                pt_angle=pt_angle,
                contrac=contrac,
                dilat1=dilat1,
                dilat2=dilat2,
                liquefac1=liquefac1,
                liquefac2=liquefac2,
                liquefac4=liquefac4,
                n_surf=n_surf,
                backbone=backbone,
                e=e,
                vol_limit1=vol_limit1,
                vol_limit2=vol_limit2,
                vol_limit3=vol_limit3,
                atm=atm,
                cohesion=cohesion,
                hv=hv,
                pv=pv,
            ),
            name=name,
        )

    def PressureDependMultiYield02(
        self,
        *,
        nd: Literal[2, 3],
        rho: float,
        ref_shear_modulus: float,
        ref_bulk_modulus: float,
        friction_angle: float,
        peak_shear_strain: float,
        ref_pressure: float,
        press_depend_coe: float,
        pt_angle: float,
        contrac1: float,
        contrac3: float,
        dilat1: float,
        dilat3: float,
        n_surf: int = 20,
        backbone: Backbone | None = None,
        contrac2: float = 5.0,
        dilat2: float = 3.0,
        liquefac1: float = 1.0,
        liquefac2: float = 0.0,
        e: float = 0.6,
        vol_limit1: float = 0.9,
        vol_limit2: float = 0.02,
        vol_limit3: float = 0.7,
        atm: float = 101.0,
        cohesion: float = 0.1,
        hv: float = 0.0,
        pv: float = 1.0,
        name: str | None = None,
    ) -> PressureDependMultiYield02:
        """Register a :class:`PressureDependMultiYield02`: the 2008 revision of
        the multi-yield sand. The optional block is emitted in full with
        OpenSees' defaults.

        See the class for the parameter table and its checks.
        """
        return self._bridge._register(
            PressureDependMultiYield02(
                nd=nd,
                rho=rho,
                ref_shear_modulus=ref_shear_modulus,
                ref_bulk_modulus=ref_bulk_modulus,
                friction_angle=friction_angle,
                peak_shear_strain=peak_shear_strain,
                ref_pressure=ref_pressure,
                press_depend_coe=press_depend_coe,
                pt_angle=pt_angle,
                contrac1=contrac1,
                contrac3=contrac3,
                dilat1=dilat1,
                dilat3=dilat3,
                n_surf=n_surf,
                backbone=backbone,
                contrac2=contrac2,
                dilat2=dilat2,
                liquefac1=liquefac1,
                liquefac2=liquefac2,
                e=e,
                vol_limit1=vol_limit1,
                vol_limit2=vol_limit2,
                vol_limit3=vol_limit3,
                atm=atm,
                cohesion=cohesion,
                hv=hv,
                pv=pv,
            ),
            name=name,
        )

    def PM4Sand(
        self,
        *,
        Dr: float,
        G0: float,
        hpo: float,
        rho: float,
        P_atm: float = 101.3,
        h0: float = -1.0,
        e_max: float = 0.8,
        e_min: float = 0.5,
        nb: float = 0.5,
        nd: float = 0.1,
        Ado: float = -1.0,
        z_max: float = -1.0,
        cz: float = 250.0,
        ce: float = -1.0,
        phi_cv: float = 33.0,
        nu: float = 0.3,
        Cgd: float = 2.0,
        Cdr: float = -1.0,
        Ckaf: float = -1.0,
        Q: float = 10.0,
        R: float = 1.5,
        m: float = 0.01,
        Fsed_min: float = -1.0,
        p_sdeo: float = -1.0,
        int_scheme: int = 5,
        tan_type: int = 0,
        tol_f: float = 1e-08,
        tol_r: float = 1e-08,
        name: str | None = None,
    ) -> PM4Sand:
        """Register a :class:`PM4Sand`: a plane-strain (2-D only) sand. A ``-1``
        default asks the material to compute that value from ``Dr``.

        See the class for the parameter table and its checks.
        """
        return self._bridge._register(
            PM4Sand(
                Dr=Dr,
                G0=G0,
                hpo=hpo,
                rho=rho,
                P_atm=P_atm,
                h0=h0,
                e_max=e_max,
                e_min=e_min,
                nb=nb,
                nd=nd,
                Ado=Ado,
                z_max=z_max,
                cz=cz,
                ce=ce,
                phi_cv=phi_cv,
                nu=nu,
                Cgd=Cgd,
                Cdr=Cdr,
                Ckaf=Ckaf,
                Q=Q,
                R=R,
                m=m,
                Fsed_min=Fsed_min,
                p_sdeo=p_sdeo,
                int_scheme=int_scheme,
                tan_type=tan_type,
                tol_f=tol_f,
                tol_r=tol_r,
            ),
            name=name,
        )

    def PM4Silt(
        self,
        *,
        Su: float,
        Su_rate: float,
        G0: float,
        hpo: float,
        rho: float,
        Su_factor: float = 1.0,
        P_atm: float = 101.3,
        nu: float = 0.3,
        nG: float = 0.75,
        h0: float = 0.5,
        e_init: float = 0.9,
        lambda_: float = 0.06,
        phi_cv: float = 32.0,
        nb_wet: float = 0.8,
        nb_dry: float = 0.5,
        nd: float = 0.3,
        Ado: float = 0.8,
        ru_max: float = -1.0,
        z_max: float = -1.0,
        cz: float = 100.0,
        ce: float = -1.0,
        Cgd: float = 3.0,
        Ckaf: float = 4.0,
        m: float = 0.01,
        CG_consol: float = 2.0,
        int_scheme: int = 5,
        tan_type: int = 0,
        tol_f: float = 1e-07,
        tol_r: float = 1e-10,
        name: str | None = None,
    ) -> PM4Silt:
        """Register a :class:`PM4Silt`: a plane-strain (2-D only) silt. A ``-1``
        default asks the material to compute that value.

        See the class for the parameter table and its checks.
        """
        return self._bridge._register(
            PM4Silt(
                Su=Su,
                Su_rate=Su_rate,
                G0=G0,
                hpo=hpo,
                rho=rho,
                Su_factor=Su_factor,
                P_atm=P_atm,
                nu=nu,
                nG=nG,
                h0=h0,
                e_init=e_init,
                lambda_=lambda_,
                phi_cv=phi_cv,
                nb_wet=nb_wet,
                nb_dry=nb_dry,
                nd=nd,
                Ado=Ado,
                ru_max=ru_max,
                z_max=z_max,
                cz=cz,
                ce=ce,
                Cgd=Cgd,
                Ckaf=Ckaf,
                m=m,
                CG_consol=CG_consol,
                int_scheme=int_scheme,
                tan_type=tan_type,
                tol_f=tol_f,
                tol_r=tol_r,
            ),
            name=name,
        )

    def SAniSandMS(
        self,
        *,
        G0: float,
        nu: float,
        e_init: float,
        Mc: float,
        c: float,
        lambda_c: float,
        e0: float,
        ksi: float,
        P_atm: float,
        m: float,
        h0: float,
        Ch: float,
        nb: float,
        A0: float,
        nd: float,
        zeta: float,
        mu0: float,
        beta: float,
        rho: float,
        int_scheme: int = 3,
        tan_type: int = 2,
        jaco_type: int = 1,
        tol_f: float = 1e-7,
        tol_r: float = 1e-7,
        name: str | None = None,
    ) -> SAniSandMS:
        """Register a :class:`SAniSandMS` memory-surface SANISAND material.

        See the class for the full parameter table. ``int_scheme`` must be
        ``1`` (ModifiedEuler) or ``3`` (RungeKutta4) — every other value
        either calls ``exit(0)`` in the C++ or silently integrates
        nothing. ``tol_r`` must stay at its default (the vanilla parser
        never consumes it). The five optional integration arguments are
        emitted all-or-nothing.
        """
        return self._bridge._register(
            SAniSandMS(
                G0=G0,
                nu=nu,
                e_init=e_init,
                Mc=Mc,
                c=c,
                lambda_c=lambda_c,
                e0=e0,
                ksi=ksi,
                P_atm=P_atm,
                m=m,
                h0=h0,
                Ch=Ch,
                nb=nb,
                A0=A0,
                nd=nd,
                zeta=zeta,
                mu0=mu0,
                beta=beta,
                rho=rho,
                int_scheme=int_scheme,
                tan_type=tan_type,
                jaco_type=jaco_type,
                tol_f=tol_f,
                tol_r=tol_r,
            ),
            name=name,
        )

    def LadrunoSANISAND(
        self,
        *,
        G0: float,
        nu: float,
        e_init: float,
        Mc: float,
        c: float,
        lambda_c: float,
        e0: float,
        ksi: float,
        P_atm: float,
        m: float,
        h0: float,
        Ch: float,
        nb: float,
        A0: float,
        nd: float,
        z_max: float,
        cz: float,
        rho: float,
        int_scheme: int = 1,
        tan_type: int = 2,
        jaco_type: int = 1,
        tol_f: float = 1e-7,
        tol_r: float = 1e-7,
        p_residual: float = 0.0,
        p_re: float = 0.0,
        p_min: float | None = None,
        honor_tol_r: bool = False,
        max_substeps: int = 0,
        implex: bool = False,
        implex_control: tuple[float, float] | None = None,
        implex_factor: Literal["fixed", "control", "controlIter"] | None = None,
        flip_alpha_in: Literal["init", "vanilla"] | None = None,
        name: str | None = None,
    ) -> LadrunoSANISAND:
        """Register a :class:`LadrunoSANISAND` fork SANISAND-2004 material.

        The fork subclass of :meth:`ManzariDafalias` with settable
        low-stress constants: ``p_residual`` (default ``0.0``,
        cohesionless), ``p_re`` (default ``0.0`` = off, an elastic-only
        stiffness floor — see the class docstring for why it is not a
        recommendation) and ``p_min`` (default ``None`` → ``1.0e-3 *
        P_atm``, resolved at emit time).  The first 18 keywords and the
        five-argument integration tail are identical to
        :meth:`ManzariDafalias` — except ``tan_type``, which defaults to
        ``2`` (the CONSISTENT tangent) rather than vanilla's ``0`` (the
        elastic one, which turns ``algorithm Newton`` into modified
        Newton: 800 vs 283 iterations on the fork's drained triaxial).
        The consistent tangent is **unsymmetric**, so the deck needs a
        general solver; apeGmsh warns at emit if it does not have one.
        A deck otherwise migrates by swapping the method.  See the class
        for the deck rules — confine hydrostatically before flipping to
        stage 1, and never shear during the elastic stage.

        ``implex`` / ``implex_control`` / ``implex_factor`` are the
        IMPL-EX seam (ADR 92 P2-9).  ``implex_factor=None`` omits the
        token, so the fork's own ``fixed`` default applies and the deck
        stays byte-identical to one built before the field existed; see
        the class for why ``control`` is measured-REFUTED.

        ``flip_alpha_in`` (``-flipAlphaIn init|vanilla``) sets how
        ``alpha_in`` is initialised at the stage flip.  ``None`` omits the
        token and follows the engine default, which became ``"init"``
        (thread-deterministic) in fork PR #849; pass ``"vanilla"`` only
        to reproduce a pre-#849 result.

        Fork-only: emits on any build, errors at ``ops.run()`` on stock
        ``openseespy``.
        """
        return self._bridge._register(
            LadrunoSANISAND(
                G0=G0,
                nu=nu,
                e_init=e_init,
                Mc=Mc,
                c=c,
                lambda_c=lambda_c,
                e0=e0,
                ksi=ksi,
                P_atm=P_atm,
                m=m,
                h0=h0,
                Ch=Ch,
                nb=nb,
                A0=A0,
                nd=nd,
                z_max=z_max,
                cz=cz,
                rho=rho,
                int_scheme=int_scheme,
                tan_type=tan_type,
                jaco_type=jaco_type,
                tol_f=tol_f,
                tol_r=tol_r,
                p_residual=p_residual,
                p_re=p_re,
                p_min=p_min,
                honor_tol_r=honor_tol_r,
                max_substeps=max_substeps,
                implex=implex,
                implex_control=implex_control,
                implex_factor=implex_factor,
                flip_alpha_in=flip_alpha_in,
            ),
            name=name,
        )

    # -- ASDPlasticMaterial3D family (Phase SSI-1.5) ----------------------

    def ASDPlasticMaterial3D(
        self,
        *,
        yf: str,
        pf: str,
        el: str,
        iv: str,
        internal_variables: dict[str, float | tuple[float, ...]] | None = None,
        model_parameters: dict[str, float] | None = None,
        integration_options: dict[str, float | int | str] | None = None,
        name: str | None = None,
    ) -> _ASDPlasticMaterial3DCls:
        """Register a generic :class:`ASDPlasticMaterial3D`.

        Accepts dicts for the three keyed blocks; the bridge converts
        them to tuples internally for the frozen-dataclass storage.
        Insertion order in the resulting Tcl emission matches the
        dict iteration order (Python 3.7+ insertion-ordered).

        ``internal_variables`` values may be scalars (for 1-element
        IVs like ``DP_cohesion``, ``YieldStress``) or tuples (for
        N-element IVs like ``BackStress`` which is a 6-vector); both
        are normalized to tuples for storage.

        Prefer :meth:`MohrCoulombSoil` for the standard SSI rock /
        soil case — it pre-fills the parameter dict so callers don't
        repeat ~25 zero-fills per call site.
        """
        iv_tuples = tuple(
            (
                name,
                (float(values),) if isinstance(values, (int, float))
                else tuple(float(v) for v in values),
            )
            for name, values in (internal_variables or {}).items()
        )
        mp_tuples = tuple(
            (name, float(value))
            for name, value in (model_parameters or {}).items()
        )
        io_tuples = tuple(
            (name, value)
            for name, value in (integration_options or {}).items()
        )
        return self._bridge._register(
            _ASDPlasticMaterial3DCls(
                yf=yf, pf=pf, el=el, iv=iv,
                internal_variables=iv_tuples,
                model_parameters=mp_tuples,
                integration_options=io_tuples,
            ),
            name=name,
        )

    def ASDConcrete3D(
        self,
        *,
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
        name: str | None = None,
    ) -> ASDConcrete3D:
        """Register a Petracca plastic-damage :class:`ASDConcrete3D` from physics.

        Builds the backbone in Python from ``(fc, ft, Gf, Gc)`` and emits
        the explicit curve + ``-autoRegularization $lch_ref`` (ADR 0044).
        ``ft``/``Gf``/``Gc``/``lch_ref`` default to the CEB-FIP / native
        self-derived values; pass a representative element size as
        ``lch_ref`` for better-conditioned softening. For 2-D/shell
        elements wrap the result in :meth:`PlaneStrain`.
        """
        return self._bridge._register(
            ASDConcrete3D.from_fc(
                E=E, v=v, fc=fc, ft=ft, Gf=Gf, Gc=Gc, lch_ref=lch_ref,
                rho=rho, Kc=Kc, eta=eta, cdf=cdf, implex=implex,
                tangent=tangent, crack_planes=crack_planes, units=units,
            ),
            name=name,
        )

    def ASDConcrete3DSTKO(
        self,
        *,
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
        name: str | None = None,
    ) -> _ASDConcrete3DCls:
        """Register an :class:`ASDConcrete3D` from the STKO preset parameters.

        Same inputs as the STKO ``Concrete (9P)`` dialog; see
        :meth:`ASDConcrete3D.from_stko` for the defaults (``Concrete (1P)``);
        the default ``Gt`` assumes N and mm, so pass ``Gt``/``Gc`` otherwise.
        For shell layers wrap the result in :meth:`PlateFromPlaneStress`.
        """
        return self._bridge._register(
            _ASDConcrete3DCls.from_stko(
                E=E, v=v, fcp=fcp, ft=ft, fc0=fc0, fcr=fcr, ecp=ecp,
                Gt=Gt, Gc=Gc, pscale_t=pscale_t, pscale_c=pscale_c,
                rho=rho, Kc=Kc, eta=eta, cdf=cdf, implex=implex,
                implex_alpha=implex_alpha, tangent=tangent,
                crack_planes=crack_planes,
            ),
            name=name,
        )

    def MohrCoulombTensionCutoffSoil(
        self,
        *,
        c: float,
        phi: float,
        psi: float,
        tension_cutoff: float,
        E: float,
        nu: float,
        rho: float = 0.0,
        ds: float = 1e-5,
        initial_p0: float = 0.0,
        integration_method: str = "Backward_Euler",
        tangent_type: str = "Continuum",
        f_absolute_tol: float = 1e-6,
        f_relative_tol: float = 0.0,
        stress_absolute_tol: float = 1e-6,
        n_max_iterations: int = 100,
        strict_convergence: bool = True,
        return_to_yield_surface: str = "Disabled",
        rk45_dT_min: float = 0.01,
        rk45_niter_max: int = 100,
        name: str | None = None,
    ) -> _ASDPlasticMaterial3DCls:
        """Register a Mohr-Coulomb + tension cut-off ASDPlasticMaterial3D.

        The fork's ADR-84 composite (Cerro Lindo's material).  See
        :func:`apeGmsh.opensees.material.nd.MohrCoulombTensionCutoffSoil`
        for the parameter docstring (ADR 0105 D5).
        """
        return self._bridge._register(
            _build_mohr_coulomb_tc_soil(
                c=c, phi=phi, psi=psi, tension_cutoff=tension_cutoff,
                E=E, nu=nu, rho=rho, ds=ds, initial_p0=initial_p0,
                integration_method=integration_method,
                tangent_type=tangent_type,
                f_absolute_tol=f_absolute_tol,
                f_relative_tol=f_relative_tol,
                stress_absolute_tol=stress_absolute_tol,
                n_max_iterations=n_max_iterations,
                strict_convergence=strict_convergence,
                return_to_yield_surface=return_to_yield_surface,
                rk45_dT_min=rk45_dT_min,
                rk45_niter_max=rk45_niter_max,
            ),
            name=name,
        )

    def HoekBrownRock(
        self,
        *,
        E: float,
        nu: float,
        sigci: float,
        mb: float,
        s: float,
        a: float,
        mb_psi: float | None = None,
        ds: float = 0.0,
        rho: float = 0.0,
        initial_p0: float = 0.0,
        integration_method: str = "Backward_Euler",
        tangent_type: str = "Continuum",
        f_absolute_tol: float = 1e-6,
        f_relative_tol: float = 0.0,
        stress_absolute_tol: float = 1e-6,
        n_max_iterations: int = 100,
        strict_convergence: bool = True,
        return_to_yield_surface: str = "Disabled",
        rk45_dT_min: float = 0.01,
        rk45_niter_max: int = 100,
        name: str | None = None,
    ) -> _ASDPlasticMaterial3DCls:
        """Register a generalized Hoek-Brown ASDPlasticMaterial3D.

        Takes the rock-mass constants ``mb, s, a`` directly (deriving them
        from ``mi, GSI, D`` is the caller's job).  See
        :func:`apeGmsh.opensees.material.nd.HoekBrownRock` for the
        parameter docstring (ADR 0105 D5).
        """
        return self._bridge._register(
            _build_hoek_brown_rock(
                E=E, nu=nu, sigci=sigci, mb=mb, s=s, a=a, mb_psi=mb_psi,
                ds=ds, rho=rho, initial_p0=initial_p0,
                integration_method=integration_method,
                tangent_type=tangent_type,
                f_absolute_tol=f_absolute_tol,
                f_relative_tol=f_relative_tol,
                stress_absolute_tol=stress_absolute_tol,
                n_max_iterations=n_max_iterations,
                strict_convergence=strict_convergence,
                return_to_yield_surface=return_to_yield_surface,
                rk45_dT_min=rk45_dT_min,
                rk45_niter_max=rk45_niter_max,
            ),
            name=name,
        )

    def PlaneStrain(
        self, *, base: NDMaterial | str, name: str | None = None
    ) -> PlaneStrain:
        """Register a :class:`PlaneStrain` 2-D wrapper around a 3-D nDMaterial.

        Use whenever a 2-D element (``FourNodeQuad``, ``Tri31``) needs
        to consume a 3-D-only constitutive law (e.g.
        ``ASDPlasticMaterial3D``).  ``base`` accepts the registered
        nDMaterial handle or the name it was registered under.
        """
        base = self._bridge._resolve(base, base=NDMaterial)
        return self._bridge._register(PlaneStrain(base=base), name=name)

    # -- shell-layer helpers (stock) --------------------------------------

    def PlateRebar(
        self, *,
        material: UniaxialMaterial | str,
        angle: float,
        name: str | None = None,
    ) -> PlateRebar:
        """Register a :class:`PlateRebar` smeared-rebar shell layer.

        ``nDMaterial PlateRebar tag uniTag angle`` — a PlateFiber material
        (valid ``LayeredShellFiberSection`` layer) carrying the uniaxial
        ``material`` along ``angle`` degrees from the shell local x axis.
        ``material`` accepts the registered uniaxial handle or its name.
        """
        material = self._bridge._resolve(material, base=UniaxialMaterial)
        return self._bridge._register(
            PlateRebar(material=material, angle=angle), name=name
        )

    def PlateFromPlaneStress(
        self, *,
        material: NDMaterial | str,
        G_out: float,
        name: str | None = None,
    ) -> PlateFromPlaneStress:
        """Register a :class:`PlateFromPlaneStress` shell-layer wrapper.

        ``nDMaterial PlateFromPlaneStress tag psTag G_out`` — lifts a
        plane-stress law to a PlateFiber material (valid
        ``LayeredShellFiberSection`` layer) with transverse shear modulus
        ``G_out``. ``material`` accepts the registered nD handle or its name.
        """
        material = self._bridge._resolve(material, base=NDMaterial)
        return self._bridge._register(
            PlateFromPlaneStress(material=material, G_out=G_out), name=name
        )

    def PlateFiber(
        self, *,
        material: NDMaterial | str,
        name: str | None = None,
    ) -> PlateFiber:
        """Register a :class:`PlateFiber` 3-D-to-shell-layer wrapper.

        ``nDMaterial PlateFiber tag threeDTag`` — condenses a 3-D law to a
        PlateFiber material (valid ``LayeredShellFiberSection`` layer) by
        iterating ``eps33`` to ``sigma33 = 0``. Usually unnecessary: a
        layered section already asks each 3-D layer for its PlateFiber view.
        ``material`` accepts the registered nD handle or its name.
        """
        material = self._bridge._resolve(material, base=NDMaterial)
        return self._bridge._register(PlateFiber(material=material), name=name)

    def PlaneStressRebar(
        self, *,
        material: UniaxialMaterial | str,
        angle: float,
        name: str | None = None,
    ) -> PlaneStressRebar:
        """Register a :class:`PlaneStressRebar` plane-stress smeared rebar.

        ``nDMaterial PlaneStressRebarMaterial tag uniTag angle`` — a
        PlaneStress material (order 3), **not** a shell layer (use
        :meth:`PlateRebar` there). Classic-Tcl only: openseespy does not
        register the keyword. ``material`` accepts the registered uniaxial
        handle or its name.
        """
        material = self._bridge._resolve(material, base=UniaxialMaterial)
        return self._bridge._register(
            PlaneStressRebar(material=material, angle=angle), name=name
        )

    # -- Ladruno fork — J2 plasticity family ------------------------------

    def LadrunoJ2(
        self,
        *,
        K: float,
        G: float,
        sig0: float,
        Qinf: float = 0.0,
        b: float = 0.0,
        Hiso: float = 0.0,
        backstresses: Sequence[tuple[float, float]] = (),
        rho: float = 0.0,
        lch_ref: float | None = None,
        damage: tuple[float, float, float, float] | None = None,
        implex: bool = False,
        name: str | None = None,
    ) -> LadrunoJ2:
        """Register a :class:`LadrunoJ2` combined-hardening von Mises material.

        Ladruno fork (``ND_TAG`` 33011); see :class:`LadrunoJ2`. ``Qinf``/
        ``b``/``Hiso`` set the Voce + linear isotropic hardening;
        ``backstresses`` a list of ``(C, gamma)`` Chaboche pairs (<= 8);
        ``damage`` the optional Lemaitre ``(r, s, pD, Dc)`` mode.

        Fork-only: emits on any build, errors at ``ops.run()`` on stock
        ``openseespy``.
        """
        return self._bridge._register(
            LadrunoJ2(
                K=K, G=G, sig0=sig0, Qinf=Qinf, b=b, Hiso=Hiso,
                backstresses=tuple((float(C), float(g)) for C, g in backstresses),
                rho=rho, lch_ref=lch_ref, damage=damage, implex=implex,
            ),
            name=name,
        )

    def LadrunoJ2Finite(
        self,
        *,
        K: float,
        G: float,
        sig0: float,
        Qinf: float = 0.0,
        b: float = 0.0,
        Hiso: float = 0.0,
        backstresses: Sequence[tuple[float, float]] = (),
        rho: float = 0.0,
        implex: bool = False,
        name: str | None = None,
    ) -> LadrunoJ2Finite:
        """Register a :class:`LadrunoJ2Finite` finite-strain-native J2 material.

        Ladruno fork (``ND_TAG`` 33012); see :class:`LadrunoJ2Finite`. Use
        for combined hardening **with** large rotation; the sole consumer is
        ``LadrunoBrick ... -geom finite``. No ``-damage`` /
        ``-autoRegularization`` here (the finite material rejects them).

        Fork-only: emits on any build, errors at ``ops.run()`` on stock
        ``openseespy``.
        """
        return self._bridge._register(
            LadrunoJ2Finite(
                K=K, G=G, sig0=sig0, Qinf=Qinf, b=b, Hiso=Hiso,
                backstresses=tuple((float(C), float(g)) for C, g in backstresses),
                rho=rho, implex=implex,
            ),
            name=name,
        )

    # -- Ladruno fork — concrete plastic-damage family --------------------

    def LadrunoConcrete3D(
        self,
        *,
        E: float,
        nu: float,
        fc: float,
        ft: float,
        Gf: float,
        Gc: float,
        e: float | None = None,
        kupfer: float = 1.16,
        Df: float = 0.85,
        As: float = 2.0,
        rho: float = 0.0,
        hardening: tuple[float, float] = (0.3, 0.01),
        ductility: tuple[float, float, float, float] = (
            0.08, 0.003, 2.0, 1.0e-6),
        lch: float = 1.0,
        auto_regularize: bool = False,
        implex: bool = False,
        eta: float = 0.0,
        ct_temper: str = "none",
        hoop_k: float = 0.0,
        hoop_fy: float = 1.0e30,
        tension_law: str | None = None,
        eps_fc: float | None = None,
        gc_legacy: bool = False,
        flow_potential: str | None = None,
        ec: float | None = None,
        name: str | None = None,
    ) -> LadrunoConcrete3D:
        """Register a :class:`LadrunoConcrete3D` CDPM2-grade solid concrete.

        Ladruno fork (``ND_TAG`` 33017); see :class:`LadrunoConcrete3D`.
        ``fc``/``ft``/``Gf``/``Gc`` are positive magnitudes (``ft < fc``).
        The consistent tangent is **non-symmetric** — pair with an
        unsymmetric solver (``system UmfPack`` / ``FullGeneral``). Supply
        ``e`` directly or let it derive from ``kupfer`` (not both).

        Fork-only: emits on any build, errors at ``ops.run()`` on stock
        ``openseespy``.
        """
        return self._bridge._register(
            LadrunoConcrete3D(
                E=E, nu=nu, fc=fc, ft=ft, Gf=Gf, Gc=Gc,
                e=e, kupfer=kupfer, Df=Df, As=As, rho=rho,
                hardening=hardening, ductility=ductility,
                lch=lch, auto_regularize=auto_regularize, implex=implex,
                eta=eta, ct_temper=ct_temper, hoop_k=hoop_k, hoop_fy=hoop_fy,
                tension_law=tension_law, eps_fc=eps_fc, gc_legacy=gc_legacy,
                flow_potential=flow_potential, ec=ec,
            ),
            name=name,
        )

    def _build_rc(
        self,
        cls: "type[_RC]",
        *,
        name: str | None,
        **kw: Any,
    ) -> "_RC":
        """Shared ``from_fc`` build + register for the RC namespace methods.

        ``LadrunoRCConcrete`` and ``LadrunoRCFiniteStrain`` carry the
        identical command grammar, so both namespace methods funnel their
        full typed surface through here (forwarded to ``cls.from_fc``).
        """
        return self._bridge._register(cls.from_fc(**kw), name=name)

    def LadrunoRCConcrete(
        self,
        *,
        E: float,
        nu: float,
        fc: float,
        ft: float | None = None,
        Gf: float | None = None,
        Gc: float | None = None,
        lch_ref: float | None = None,
        rho: float = 0.0,
        regularize: bool = True,
        Kc: float = 2.0 / 3.0,
        beta: bool = False,
        beta_floor: float = 0.1,
        lubliner_reduced: bool = False,
        tangent: str = "consistent",
        interlock: bool = False,
        cyclic: bool = False,
        agg: float = 16.0,
        crack_strain: float = 0.0,
        crack_spacing: float = 0.0,
        lch: float = 0.0,
        beta_sr_min: float = 0.01,
        xcrack: bool = False,
        deg_kappa: float = 0.5,
        deg_slip_ref: float = 0.01,
        deg_min: float = 0.1,
        implex: bool = False,
        implex_alpha: float = 1.0,
        implex_control: tuple[float, float] | None = None,
        shear_retention: str = "mcft",
        shear_ret_factor: float = 0.4,
        tens_stiff: str = "off",
        tens_stiff_c: float | None = None,
        tens_stiff_alpha: float = 1.0,
        beta_c: float | None = None,
        cracked_nu: float | None = None,
        crack_gate: str | None = None,
        crack_shear_law: str = "legacy",
        name: str | None = None,
    ) -> LadrunoRCConcrete:
        """Register a :class:`LadrunoRCConcrete` RC plastic-damage + MCFT material.

        Ladruno fork; see :class:`LadrunoRCConcrete`. Backbones are built in
        Python from ``(fc, ft, Gf, Gc)`` (CEB-FIP defaults), with
        ``-autoRegularization`` wired when ``regularize`` (default). The full
        MCFT aggregate-interlock / tension-stiffening / IMPL-EX flag surface
        is exposed here; construct :class:`LadrunoRCConcrete` directly only to
        supply raw (non-``from_fc``) backbone points. Aggregate interlock
        needs ``crack_spacing`` (or ``lch``) or it raises ``ValueError``.

        ``tens_stiff_c``/``beta_c``/``cracked_nu``/``crack_gate`` default to
        ``None`` (emit nothing, build default applies) — see
        :class:`_LadrunoRC`. ``crack_gate`` is ``"strain"`` or ``"damage"``,
        and ``tangent="dual"`` selects the exact tangent of the return map.
        ``beta_c``, ``cracked_nu``, ``crack_gate`` and ``tangent="dual"``
        need a fork build that carries them (``LADRUNO_RC_C2_MIN_BUILD``,
        ``LADRUNO_RC_CRACK_GATE_MIN_BUILD``,
        ``LADRUNO_RC_DUAL_TANGENT_MIN_BUILD``): the live route refuses an
        older engine and Tcl / py emission warns.

        ``crack_shear_law="vc"`` caps the shear across the cracks with
        Vecchio & Collins (1986) Eq. 28. It holds **only in MPa and mm** and
        needs ``crack_spacing`` in mm (10 to 5000); give ``agg`` in mm too.
        It cannot be combined with ``implex``, ``crack_gate="strain"`` or the
        older interlock options, and needs a fork build that carries it
        (``LADRUNO_RC_CRACK_SHEAR_MIN_BUILD``).

        Fork-only: emits on any build, errors at ``ops.run()`` on stock
        ``openseespy``.
        """
        return self._build_rc(
            LadrunoRCConcrete, name=name,
            E=E, nu=nu, fc=fc, ft=ft, Gf=Gf, Gc=Gc, lch_ref=lch_ref, rho=rho,
            regularize=regularize, Kc=Kc, beta=beta, beta_floor=beta_floor,
            lubliner_reduced=lubliner_reduced, tangent=tangent,
            interlock=interlock, cyclic=cyclic, agg=agg,
            crack_strain=crack_strain, crack_spacing=crack_spacing, lch=lch,
            beta_sr_min=beta_sr_min, xcrack=xcrack, deg_kappa=deg_kappa,
            deg_slip_ref=deg_slip_ref, deg_min=deg_min, implex=implex,
            implex_alpha=implex_alpha, implex_control=implex_control,
            shear_retention=shear_retention, shear_ret_factor=shear_ret_factor,
            tens_stiff=tens_stiff, tens_stiff_c=tens_stiff_c,
            tens_stiff_alpha=tens_stiff_alpha,
            beta_c=beta_c, cracked_nu=cracked_nu, crack_gate=crack_gate,
            crack_shear_law=crack_shear_law,
        )

    def LadrunoRCFiniteStrain(
        self,
        *,
        E: float,
        nu: float,
        fc: float,
        ft: float | None = None,
        Gf: float | None = None,
        Gc: float | None = None,
        lch_ref: float | None = None,
        rho: float = 0.0,
        regularize: bool = True,
        Kc: float = 2.0 / 3.0,
        beta: bool = False,
        beta_floor: float = 0.1,
        lubliner_reduced: bool = False,
        tangent: str = "consistent",
        interlock: bool = False,
        cyclic: bool = False,
        agg: float = 16.0,
        crack_strain: float = 0.0,
        crack_spacing: float = 0.0,
        lch: float = 0.0,
        beta_sr_min: float = 0.01,
        xcrack: bool = False,
        deg_kappa: float = 0.5,
        deg_slip_ref: float = 0.01,
        deg_min: float = 0.1,
        implex: bool = False,
        implex_alpha: float = 1.0,
        implex_control: tuple[float, float] | None = None,
        shear_retention: str = "mcft",
        shear_ret_factor: float = 0.4,
        tens_stiff: str = "off",
        tens_stiff_c: float | None = None,
        tens_stiff_alpha: float = 1.0,
        beta_c: float | None = None,
        cracked_nu: float | None = None,
        crack_gate: str | None = None,
        name: str | None = None,
    ) -> LadrunoRCFiniteStrain:
        """Register a :class:`LadrunoRCFiniteStrain` finite-strain RC material.

        Ladruno fork; the Hencky finite-strain view of
        :class:`LadrunoRCConcrete` — same plastic-damage + MCFT law at large
        rotation / strain. A ``FiniteStrainNDMaterial`` consumed by
        ``LadrunoBrick ... -geom finite``. Same full flag surface as
        :meth:`LadrunoRCConcrete`, including ``tens_stiff_c``/``beta_c``/
        ``cracked_nu``/``crack_gate`` (``None`` default = emit nothing, build
        default applies) and ``tangent="dual"``, with the same build floors.
        ``crack_shear_law`` is the one option the fork keeps to
        ``LadrunoRCConcrete``.

        Fork-only: emits on any build, errors at ``ops.run()`` on stock
        ``openseespy``.
        """
        return self._build_rc(
            LadrunoRCFiniteStrain, name=name,
            E=E, nu=nu, fc=fc, ft=ft, Gf=Gf, Gc=Gc, lch_ref=lch_ref, rho=rho,
            regularize=regularize, Kc=Kc, beta=beta, beta_floor=beta_floor,
            lubliner_reduced=lubliner_reduced, tangent=tangent,
            interlock=interlock, cyclic=cyclic, agg=agg,
            crack_strain=crack_strain, crack_spacing=crack_spacing, lch=lch,
            beta_sr_min=beta_sr_min, xcrack=xcrack, deg_kappa=deg_kappa,
            deg_slip_ref=deg_slip_ref, deg_min=deg_min, implex=implex,
            implex_alpha=implex_alpha, implex_control=implex_control,
            shear_retention=shear_retention, shear_ret_factor=shear_ret_factor,
            tens_stiff=tens_stiff, tens_stiff_c=tens_stiff_c,
            tens_stiff_alpha=tens_stiff_alpha,
            beta_c=beta_c, cracked_nu=cracked_nu, crack_gate=crack_gate,
        )

    def LadrunoCohesiveHingeBiaxial(
        self,
        *,
        Mcz: float,
        Gfz: float,
        Mcy: float,
        Gfy: float,
        softening: str = "exponential",
        penalty_ratio: float = 1000.0,
        bk_eta: float = 1.0,
        pm: float | tuple[float, float] | None = None,
        pm_bal: tuple[float, float, float, float] | None = None,
        implex: bool = False,
        name: str | None = None,
    ) -> LadrunoCohesiveHingeBiaxial:
        """Register a :class:`LadrunoCohesiveHingeBiaxial` coupled hinge surface.

        Ladruno fork (``ND_TAG`` 33004); the coupled Mz–My cohesive
        interaction surface for ``LadrunoDispBeamColumn -hingeBiaxial*``. Each
        axis carries its own ``Mc``/``Gf``; ``bk_eta`` is the
        Benzeggagh-Kenane mode-mix exponent; ``pm`` / ``pm_bal`` enable
        symmetric or asymmetric RC balanced-point P–M scaling and ``implex``
        enables IMPLEX integration. See :class:`LadrunoCohesiveHingeBiaxial`.

        Fork-only: emits on any build, errors at ``ops.run()`` on stock
        ``openseespy``.
        """
        return self._bridge._register(
            LadrunoCohesiveHingeBiaxial(
                Mcz=Mcz, Gfz=Gfz, Mcy=Mcy, Gfy=Gfy, softening=softening,
                penalty_ratio=penalty_ratio, bk_eta=bk_eta, pm=pm,
                pm_bal=pm_bal, implex=implex,
            ),
            name=name,
        )

    # -- Ladruno fork — finite-strain & staged-birth wrappers -------------

    def LogStrain(
        self, *, inner: NDMaterial | str, name: str | None = None
    ) -> LogStrain:
        """Register a :class:`LogStrain` Hencky finite-strain lift wrapper.

        Ladruno fork (``ND_TAG`` 33010); see :class:`LogStrain`. Lifts an
        isotropic small-strain 3-D ``inner`` to finite strain for
        ``LadrunoBrick ... -geom finite``. ``inner`` accepts the registered
        nDMaterial handle or its registered name.

        Fork-only: emits on any build, errors at ``ops.run()`` on stock
        ``openseespy``.
        """
        inner = self._bridge._resolve(inner, base=NDMaterial)
        return self._bridge._register(LogStrain(inner=inner), name=name)

    def LogStrain2D(
        self, *,
        inner: NDMaterial | str,
        plane_type: str = "PlaneStrain",
        name: str | None = None,
    ) -> LogStrain2D:
        """Register a :class:`LogStrain2D` plane Hencky finite-strain lift.

        Ladruno fork (``ND_TAG`` 33016); see :class:`LogStrain2D`. The 2-D
        sibling of :meth:`LogStrain` and the fork's only
        ``FiniteStrainND2DMaterial`` — this is what
        ``LadrunoQuad`` / ``LadrunoCST`` / ``LadrunoLST`` need under
        ``geom="finite"`` (they reject the 3-D :class:`LogStrain`). The
        ``inner`` is still a 3-D (order-6) small-strain material and accepts
        the registered handle or its registered name.

        Pass the 3-D material **directly** — pre-wrapping it in
        :meth:`PlaneStrain` gives an order-3 face that the fork refuses
        ("inner nDMaterial must be a 3D (order-6) material"). This class is
        itself the plane presentation; see :class:`LogStrain2D`.

        Fork-only: emits on any build, errors at ``ops.run()`` on stock
        ``openseespy``.
        """
        inner = self._bridge._resolve(inner, base=NDMaterial)
        return self._bridge._register(
            LogStrain2D(inner=inner, plane_type=plane_type), name=name,
        )

    def InitDefGrad(
        self, *,
        inner: NDMaterial | str,
        no_init_f: bool = False,
        F0: tuple[float, ...] | None = None,
        name: str | None = None,
    ) -> InitDefGrad:
        """Register an :class:`InitDefGrad` finite staged stress-free birth wrapper.

        Ladruno fork (``ND_TAG`` 33013); see :class:`InitDefGrad`. Makes a
        continuum element born stress-free at the deformed geometry in a
        staged build. ``inner`` must be a finite-strain material
        (``LogStrain`` / ``LadrunoJ2Finite``); ``F0`` is an optional 9
        row-major birth gradient.

        Fork-only: emits on any build, errors at ``ops.run()`` on stock
        ``openseespy``.
        """
        inner = self._bridge._resolve(inner, base=NDMaterial)
        return self._bridge._register(
            InitDefGrad(inner=inner, no_init_f=no_init_f, F0=F0), name=name
        )

    def StagedStrain(
        self, *,
        inner: NDMaterial | str,
        no_init: bool = False,
        eps0: tuple[float, ...] | None = None,
        name: str | None = None,
    ) -> StagedStrain:
        """Register a :class:`StagedStrain` small-strain staged-birth wrapper.

        Ladruno fork (``ND_TAG`` 33014); see :class:`StagedStrain`. The
        everyday small-strain staged-build case (2-D or 3-D) — the inner is
        born virgin at its birth strain. ``eps0`` is an optional 6-component
        Voigt birth strain.

        Fork-only: emits on any build, errors at ``ops.run()`` on stock
        ``openseespy``.
        """
        inner = self._bridge._resolve(inner, base=NDMaterial)
        return self._bridge._register(
            StagedStrain(inner=inner, no_init=no_init, eps0=eps0), name=name
        )

    def MohrCoulombSoil(
        self,
        *,
        c: float,
        phi: float,
        psi: float,
        E: float,
        nu: float,
        rho: float = 0.0,
        ds: float = 1e-5,
        yield_stress: float = 1e10,
        initial_p0: float = 0.0,
        integration_method: str = "Backward_Euler",
        tangent_type: str = "Continuum",
        f_absolute_tol: float = 1e-6,
        f_relative_tol: float = 0.0,
        stress_absolute_tol: float = 1e-6,
        n_max_iterations: int = 100,
        strict_convergence: bool = True,
        return_to_yield_surface: str = "Disabled",
        rk45_dT_min: float = 0.01,
        rk45_niter_max: int = 100,
        name: str | None = None,
    ) -> _ASDPlasticMaterial3DCls:
        """Register an ASDPlasticMaterial3D wired for Mohr-Coulomb soil/rock.

        Convenience over :meth:`ASDPlasticMaterial3D` for the standard
        SSI case: MohrCoulomb_YF + MohrCoulomb_PF + LinearIsotropic3D_EL
        + BackStress(NullHardeningTensorFunction).  See
        :func:`apeGmsh.opensees.material.nd.MohrCoulombSoil` for the
        parameter docstring (ADR 0105: exact schema, ``strict_convergence``
        on and ``Continuum`` tangent by default).
        """
        return self._bridge._register(
            _build_mohr_coulomb_soil(
                c=c, phi=phi, psi=psi, E=E, nu=nu, rho=rho, ds=ds,
                yield_stress=yield_stress, initial_p0=initial_p0,
                integration_method=integration_method,
                tangent_type=tangent_type,
                f_absolute_tol=f_absolute_tol,
                f_relative_tol=f_relative_tol,
                stress_absolute_tol=stress_absolute_tol,
                n_max_iterations=n_max_iterations,
                strict_convergence=strict_convergence,
                return_to_yield_surface=return_to_yield_surface,
                rk45_dT_min=rk45_dT_min,
                rk45_niter_max=rk45_niter_max,
            ),
            name=name,
        )
