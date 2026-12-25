"""
``_UniaxialMaterialNS`` — backs ``ops.uniaxialMaterial.<Type>(...)``.

Phase 1A populates the namespace with one typed method per OpenSees
uniaxial material primitive. Each method has a fully-typed, kw-only
signature (per charter P12 — no ``**kwargs``), constructs the typed
dataclass (which validates), and routes through the bridge's
``_register`` to allocate a tag.
"""
from __future__ import annotations

from collections.abc import Sequence

from ...material.uniaxial import (
    ENT,
    ASDConcrete1D as _ASDConcrete1DCls,
    ASDSteel1D,
    Bilin,
    Concrete01,
    Concrete02,
    ElasticMaterial,
    ElasticPP,
    ElasticPPGap,
    Hysteretic,
    InitialStress,
    LadrunoBondSlip,
    LadrunoCohesiveHinge,
    LadrunoRebarBuckling,
    LadrunoUniaxialJ2,
    Maxwell,
    ModIMKPeakOriented,
    MultiLinear,
    Parallel,
    PySimple1,
    PyTzQzType,
    QzSimple1,
    Steel01,
    Steel02,
    TzSimple1,
    Viscous,
    ViscousDamper,
)
from ..types import UniaxialMaterial
from ._base import _BridgeNamespace


__all__ = ["_UniaxialMaterialNS"]


class _UniaxialMaterialNS(_BridgeNamespace):
    """``ops.uniaxialMaterial.<Type>(...)`` — Phase 1A."""

    def Steel01(
        self, *,
        fy: float,
        E:  float,
        b:  float,
        a1: float | None = None,
        a2: float | None = None,
        a3: float | None = None,
        a4: float | None = None,
        name: str | None = None,
    ) -> Steel01:
        return self._bridge._register(
            Steel01(fy=fy, E=E, b=b, a1=a1, a2=a2, a3=a3, a4=a4), name=name
        )

    def Steel02(
        self, *,
        fy:       float,
        E:        float,
        b:        float,
        R0:       float = 20.0,
        cR1:      float = 0.925,
        cR2:      float = 0.15,
        a1:       float | None = None,
        a2:       float | None = None,
        a3:       float | None = None,
        a4:       float | None = None,
        sig_init: float | None = None,
        name: str | None = None,
    ) -> Steel02:
        return self._bridge._register(
            Steel02(
                fy=fy, E=E, b=b,
                R0=R0, cR1=cR1, cR2=cR2,
                a1=a1, a2=a2, a3=a3, a4=a4,
                sig_init=sig_init,
            ),
            name=name,
        )

    def ASDSteel1D(
        self, *,
        E:  float,
        sy: float,
        su: float,
        eu: float,
        implex: bool = False,
        implex_control: tuple[float, float] | None = None,
        auto_regularization: bool = False,
        buckling_lch: float | None = None,
        fracture: bool = False,
        slip_material: UniaxialMaterial | str | None = None,
        radius: float | None = None,
        K_alpha:  float | None = None,
        max_iter: int | None = None,
        tolU: float | None = None,
        tolR: float | None = None,
        name: str | None = None,
    ) -> ASDSteel1D:
        """``uniaxialMaterial ASDSteel1D`` — ASDEA plastic-damage steel.

        Backbone hardening is derived internally from ``(E, sy, su,
        eu)``. ``slip_material`` accepts a UniaxialMaterial handle or its
        registered name. See :class:`ASDSteel1D` for the full contract.
        """
        slip_material = (
            self._bridge._resolve(slip_material, base=UniaxialMaterial)
            if slip_material is not None else None
        )
        return self._bridge._register(
            ASDSteel1D(
                E=E, sy=sy, su=su, eu=eu,
                implex=implex,
                implex_control=implex_control,
                auto_regularization=auto_regularization,
                buckling_lch=buckling_lch,
                fracture=fracture,
                slip_material=slip_material,
                radius=radius,
                K_alpha=K_alpha,
                max_iter=max_iter,
                tolU=tolU,
                tolR=tolR,
            ),
            name=name,
        )

    def ASDConcrete1D(
        self, *,
        E: float,
        fc: float,
        ft: float | None = None,
        Gf: float | None = None,
        Gc: float | None = None,
        lch_ref: float | None = None,
        eta: float = 0.0,
        implex: bool = False,
        units: str = "MPa-mm-N",
        name: str | None = None,
    ) -> _ASDConcrete1DCls:
        """``uniaxialMaterial ASDConcrete1D`` — Petracca plastic-damage (1-D).

        Builds an **unconfined** backbone in Python from ``(fc, ft, Gf,
        Gc)`` and emits the explicit curve + ``-autoRegularization
        $lch_ref`` (ADR 0044). Confinement-blind — bake a Mander curve into
        an explicit :class:`ASDConcrete1D` for confined members. See
        :meth:`ASDConcrete1D.from_fc` for the parameter contract.
        """
        return self._bridge._register(
            _ASDConcrete1DCls.from_fc(
                E=E, fc=fc, ft=ft, Gf=Gf, Gc=Gc, lch_ref=lch_ref,
                eta=eta, implex=implex, units=units,
            ),
            name=name,
        )

    def ConfinedConcrete1D(
        self, *,
        E: float,
        fc: float,
        eps_cu: float,
        fcc: float | None = None,
        fl: float | None = None,
        eps_co: float = 0.002,
        plastic_ratio: float = 0.7,
        n_comp: int = 12,
        ft: float | None = None,
        Gf: float | None = None,
        lch_ref: float | None = None,
        auto_regularize: bool = False,
        eta: float = 0.0,
        implex: bool = False,
        name: str | None = None,
    ) -> _ASDConcrete1DCls:
        """``ASDConcrete1D`` with a Mander confined-concrete backbone.

        Confinement is baked into the compression envelope (the uniaxial model
        is confinement-blind). Provide exactly one of ``fcc`` (confined
        strength) or ``fl`` (effective lateral pressure); ``eps_cu`` is the
        confined ultimate strain. See :meth:`ASDConcrete1D.from_mander` for the
        full contract — note ``auto_regularize`` defaults to ``False`` (the
        Mander envelope is physical, not crack-band-rescaled).
        """
        return self._bridge._register(
            _ASDConcrete1DCls.from_mander(
                E=E, fc=fc, eps_cu=eps_cu, fcc=fcc, fl=fl, eps_co=eps_co,
                plastic_ratio=plastic_ratio, n_comp=n_comp,
                ft=ft, Gf=Gf, lch_ref=lch_ref, auto_regularize=auto_regularize,
                eta=eta, implex=implex,
            ),
            name=name,
        )

    def Concrete01(
        self, *,
        fpc:   float,
        epsc0: float,
        fpcu:  float,
        epsU:  float,
        name: str | None = None,
    ) -> Concrete01:
        return self._bridge._register(
            Concrete01(fpc=fpc, epsc0=epsc0, fpcu=fpcu, epsU=epsU), name=name
        )

    def Concrete02(
        self, *,
        fpc:        float,
        epsc0:      float,
        fpcu:       float,
        epsU:       float,
        lambda_val: float,
        ft:         float,
        Ets:        float,
        name: str | None = None,
    ) -> Concrete02:
        return self._bridge._register(
            Concrete02(
                fpc=fpc, epsc0=epsc0, fpcu=fpcu, epsU=epsU,
                lambda_val=lambda_val, ft=ft, Ets=Ets,
            ),
            name=name,
        )

    def Hysteretic(
        self, *,
        s1p:     float,
        e1p:     float,
        s2p:     float,
        e2p:     float,
        s1n:     float,
        e1n:     float,
        s2n:     float,
        e2n:     float,
        pinch_x: float,
        pinch_y: float,
        damage1: float,
        damage2: float,
        s3p:     float | None = None,
        e3p:     float | None = None,
        s3n:     float | None = None,
        e3n:     float | None = None,
        beta:    float = 0.0,
        name: str | None = None,
    ) -> Hysteretic:
        return self._bridge._register(
            Hysteretic(
                s1p=s1p, e1p=e1p, s2p=s2p, e2p=e2p,
                s1n=s1n, e1n=e1n, s2n=s2n, e2n=e2n,
                pinch_x=pinch_x, pinch_y=pinch_y,
                damage1=damage1, damage2=damage2,
                s3p=s3p, e3p=e3p, s3n=s3n, e3n=e3n,
                beta=beta,
            ),
            name=name,
        )

    def MultiLinear(
        self, *,
        points: Sequence[tuple[float, float]],
        name: str | None = None,
    ) -> MultiLinear:
        """``uniaxialMaterial MultiLinear`` — piecewise-linear backbone.

        ``points`` are ``(strain, stress)`` / ``(deformation, force)``
        breakpoints on the POSITIVE branch, strictly increasing in the
        first coordinate. The material is odd-symmetric: the negative
        branch mirrors the positive one.

        Past the last breakpoint the backbone **keeps the last slope** —
        it does not cap and it does not go flat. See :class:`MultiLinear`.
        """
        return self._bridge._register(
            MultiLinear(
                points=tuple((float(u), float(f)) for u, f in points),
            ),
            name=name,
        )

    def PySimple1(
        self, *,
        soil_type: PyTzQzType,
        pult:      float,
        y50:       float,
        Cd:        float,
        c:         float = 0.0,
        name: str | None = None,
    ) -> PySimple1:
        """``uniaxialMaterial PySimple1`` — lateral soil–pile (p-y) spring.

        ``soil_type`` ``1`` approximates Matlock (1970) soft clay, ``2``
        API (1993) sand. ``pult`` is a force (``p_ult`` times the
        tributary pile length). See :class:`PySimple1`.
        """
        return self._bridge._register(
            PySimple1(soil_type=soil_type, pult=pult, y50=y50, Cd=Cd, c=c),
            name=name,
        )

    def TzSimple1(
        self, *,
        tz_type: PyTzQzType,
        tult:    float,
        z50:     float,
        c:       float = 0.0,
        name: str | None = None,
    ) -> TzSimple1:
        """``uniaxialMaterial TzSimple1`` — pile shaft-friction (t-z) spring.

        ``tz_type`` ``1`` approximates Reese & O'Neill (1987) clay, ``2``
        Mosher (1984) sand. ``tult`` is a force (``t_ult`` times the
        tributary pile length). See :class:`TzSimple1`.
        """
        return self._bridge._register(
            TzSimple1(tz_type=tz_type, tult=tult, z50=z50, c=c), name=name,
        )

    def QzSimple1(
        self, *,
        qz_type: PyTzQzType,
        qult:    float,
        z50:     float,
        suction: float = 0.0,
        c:       float = 0.0,
        name: str | None = None,
    ) -> QzSimple1:
        """``uniaxialMaterial QzSimple1`` — pile end-bearing (q-z) spring.

        ``qz_type`` ``1`` approximates Reese & O'Neill (1987) clay, ``2``
        Vijayvergiya (1977) sand. ``qult`` is a force (``q_ult`` times
        the tip area). Asymmetric: bearing is the NEGATIVE direction;
        uplift is capped at ``suction * qult``. See :class:`QzSimple1`.
        """
        return self._bridge._register(
            QzSimple1(
                qz_type=qz_type, qult=qult, z50=z50, suction=suction, c=c,
            ),
            name=name,
        )

    def ElasticMaterial(
        self, *,
        E:    float,
        eta:  float = 0.0,
        Eneg: float | None = None,
        name: str | None = None,
    ) -> ElasticMaterial:
        return self._bridge._register(
            ElasticMaterial(E=E, eta=eta, Eneg=Eneg), name=name
        )

    def ENT(
        self, *,
        E: float,
        a: float = 0.0,
        b: float = 1.0,
        name: str | None = None,
    ) -> ENT:
        return self._bridge._register(ENT(E=E, a=a, b=b), name=name)

    def ElasticPP(
        self, *,
        E:     float,
        epsyP: float,
        epsyN: float | None = None,
        eps0:  float | None = None,
        name: str | None = None,
    ) -> ElasticPP:
        return self._bridge._register(
            ElasticPP(E=E, epsyP=epsyP, epsyN=epsyN, eps0=eps0), name=name
        )

    def ElasticPPGap(
        self, *,
        E:      float,
        Fy:     float,
        gap:    float,
        eta:    float = 0.0,
        damage: bool = False,
        allow_sign_mismatch: bool = False,
        name: str | None = None,
    ) -> ElasticPPGap:
        return self._bridge._register(
            ElasticPPGap(
                E=E, Fy=Fy, gap=gap, eta=eta, damage=damage,
                allow_sign_mismatch=allow_sign_mismatch,
            ),
            name=name,
        )

    def Viscous(
        self, *,
        C: float,
        alpha: float = 1.0,
        min_vel: float = 1.0e-11,
        name: str | None = None,
    ) -> Viscous:
        """``uniaxialMaterial Viscous`` — pure dashpot ``F = C·|v|^alpha``.

        The canonical absorbing-boundary / Lysmer dashpot for a
        ``ZeroLength``. Has zero static stiffness — parallel it with an
        elastic spring on the same DOF when a static tangent is formed.
        See :class:`Viscous`.
        """
        return self._bridge._register(
            Viscous(C=C, alpha=alpha, min_vel=min_vel), name=name
        )

    def ViscousDamper(
        self, *,
        K: float,
        C: float,
        alpha: float,
        l_gap: float | None = None,
        name: str | None = None,
    ) -> ViscousDamper:
        """``uniaxialMaterial ViscousDamper`` — spring ``K`` in series with a
        nonlinear dashpot. Transient-only. See :class:`ViscousDamper`.
        """
        return self._bridge._register(
            ViscousDamper(K=K, C=C, alpha=alpha, l_gap=l_gap), name=name
        )

    def Maxwell(
        self, *,
        K: float,
        C: float,
        alpha: float,
        length: float,
        name: str | None = None,
    ) -> Maxwell:
        """``uniaxialMaterial Maxwell`` — Maxwell viscoelastic with nonzero
        tangent ``K`` and closed-form relaxation. See :class:`Maxwell`.
        """
        return self._bridge._register(
            Maxwell(K=K, C=C, alpha=alpha, length=length), name=name
        )

    def InitialStress(
        self, *,
        base_material: UniaxialMaterial | str,
        sigma_init:    float,
        name: str | None = None,
    ) -> InitialStress:
        """``uniaxialMaterial InitialStressMaterial`` — wrap a uniaxial
        material with a per-fiber initial stress.

        ``base_material`` accepts a UniaxialMaterial handle or its
        registered name. See :class:`InitialStress` for the full
        contract.
        """
        base_material = self._bridge._resolve(
            base_material, base=UniaxialMaterial
        )
        return self._bridge._register(
            InitialStress(base_material=base_material, sigma_init=sigma_init),
            name=name,
        )

    def Parallel(
        self, *,
        materials: Sequence[UniaxialMaterial | str],
        factors: Sequence[float] | None = None,
        name: str | None = None,
    ) -> Parallel:
        """``uniaxialMaterial Parallel`` — members in parallel, each
        scaled by an optional ``-factors`` entry.

        ``materials`` accepts UniaxialMaterial handles or their
        registered names. ``factors`` is one finite number per member,
        or ``None`` to omit ``-factors``. See :class:`Parallel`.
        """
        members = tuple(
            self._bridge._resolve(m, base=UniaxialMaterial) for m in materials
        )
        return self._bridge._register(
            Parallel(
                materials=members,
                factors=None if factors is None else tuple(factors),
            ),
            name=name,
        )

    def LadrunoBondSlip(
        self, *,
        tau_max: float,
        s1:      float,
        s2:      float,
        s3:      float,
        tau_f:   float,
        alpha:   float,
        Gf:      float | None = None,
        s0:      float | None = None,
        cyclic:  bool | None = None,
        cyc_fric: float | None = None,
        cyc_E0:  float | None = None,
        implex:  bool | None = None,
        cap_tangent: float | None = None,
        name: str | None = None,
    ) -> LadrunoBondSlip:
        r"""``uniaxialMaterial LadrunoBondSlip`` — 1D bond-slip
        :math:`\tau`–s law (Ladruno fork, ``MAT_TAG`` 33002), the axial
        slot of :class:`LadrunoEmbeddedRebar`. See :class:`LadrunoBondSlip`.

        Fork-only: emits on any build, errors at ``ops.run()`` on stock
        ``openseespy``.
        """
        return self._bridge._register(
            LadrunoBondSlip(
                tau_max=tau_max, s1=s1, s2=s2, s3=s3,
                tau_f=tau_f, alpha=alpha, Gf=Gf, s0=s0,
                cyclic=cyclic, cyc_fric=cyc_fric, cyc_E0=cyc_E0,
                implex=implex, cap_tangent=cap_tangent,
            ),
            name=name,
        )

    def LadrunoUniaxialJ2(
        self, *,
        E: float,
        sig0: float,
        Qinf: float = 0.0,
        b: float = 0.0,
        Hiso: float = 0.0,
        backstresses: Sequence[tuple[float, float]] = (),
        damage: tuple[float, float, float, float] | None = None,
        implex: bool = False,
        name: str | None = None,
    ) -> LadrunoUniaxialJ2:
        """``uniaxialMaterial LadrunoUniaxialJ2`` — 1D combined-hardening J2.

        Ladruno fork (``MAT_TAG`` 33000), the uniaxial twin of
        :class:`apeGmsh.opensees.material.nd.LadrunoJ2` for fibers / trusses
        / zeroLength. ``Qinf``/``b``/``Hiso`` set the Voce + linear isotropic
        hardening; ``backstresses`` a list of ``(C, gamma)`` Chaboche pairs
        (<= 8); ``damage`` the optional Lemaitre ``(r, s, pD, Dc)`` mode. See
        :class:`LadrunoUniaxialJ2`.

        Fork-only: emits on any build, errors at ``ops.run()`` on stock
        ``openseespy``.
        """
        return self._bridge._register(
            LadrunoUniaxialJ2(
                E=E, sig0=sig0, Qinf=Qinf, b=b, Hiso=Hiso,
                backstresses=tuple((float(C), float(g)) for C, g in backstresses),
                damage=damage, implex=implex,
            ),
            name=name,
        )

    def LadrunoRebarBuckling(
        self, *,
        material: UniaxialMaterial | str,
        lsr: float = 0.0,
        model: str = "dm",
        alpha: float = 1.0,
        reduction: float = 0.0,
        fsu_frac: float = 0.5,
        fy: float = 0.0,
        E: float = 0.0,
        restraighten: str | None = None,
        restraighten_c: float = 1.0,
        name: str | None = None,
    ) -> LadrunoRebarBuckling:
        """``uniaxialMaterial LadrunoRebarBuckling`` — reinforcing-bar buckling overlay.

        Ladruno fork (``MAT_TAG`` 33001), a stress-modifying wrapper around
        a tension-compression ``material`` (the bar steel). ``lsr`` is the
        bar slenderness ``s/d`` (``0`` = identity gate); ``model`` selects
        the Dhakal-Maekawa (``dm``) or Gomes-Appleton (``ga``) backbone. See
        :class:`LadrunoRebarBuckling`. ``material`` accepts the registered
        handle or its registered name.

        Fork-only: emits on any build, errors at ``ops.run()`` on stock
        ``openseespy``.
        """
        material = self._bridge._resolve(material, base=UniaxialMaterial)
        return self._bridge._register(
            LadrunoRebarBuckling(
                material=material, lsr=lsr, model=model, alpha=alpha,
                reduction=reduction, fsu_frac=fsu_frac, fy=fy, E=E,
                restraighten=restraighten, restraighten_c=restraighten_c,
            ),
            name=name,
        )

    def LadrunoCohesiveHinge(
        self, *,
        Mc: float,
        Gf: float,
        penalty: float | None = None,
        penalty_ratio: float = 1000.0,
        softening: str = "exponential",
        pm: float | tuple[float, float] | None = None,
        pm_bal: tuple[float, float, float, float] | None = None,
        implex: bool = False,
        name: str | None = None,
    ) -> LadrunoCohesiveHinge:
        """``uniaxialMaterial LadrunoCohesiveHinge`` — cohesive moment-rotation hinge.

        Ladruno fork (``MAT_TAG`` 33003); the discrete rotation-jump law
        ``M([[theta]])`` carrying fracture energy ``Gf`` per hinge — the
        embedded-hinge law of ``LadrunoDispBeamColumn -hinge*`` and
        ``LadrunoIMKBeam``, with optional ``pm`` / ``pm_bal`` axial-moment
        interaction and ``implex`` extrapolation. See
        :class:`LadrunoCohesiveHinge`.

        Fork-only: emits on any build, errors at ``ops.run()`` on stock
        ``openseespy``.
        """
        return self._bridge._register(
            LadrunoCohesiveHinge(
                Mc=Mc, Gf=Gf, penalty=penalty, penalty_ratio=penalty_ratio,
                softening=softening, pm=pm, pm_bal=pm_bal, implex=implex,
            ),
            name=name,
        )

    def Bilin(
        self, *,
        Ke: float,
        AsPos: float,
        AsNeg: float,
        My_pos: float,
        My_neg: float,
        LamdaS: float,
        LamdaD: float,
        LamdaA: float,
        LamdaK: float,
        Cs: float = 1.0,
        Cd: float = 1.0,
        Ca: float = 1.0,
        Ck: float = 1.0,
        Thetap_pos: float,
        Thetap_neg: float,
        Thetapc_pos: float,
        Thetapc_neg: float,
        KPos: float,
        KNeg: float,
        Thetau_pos: float,
        Thetau_neg: float,
        PDPlus: float = 1.0,
        PDNeg: float = 1.0,
        nFactor: float | None = None,
        implex: bool = False,
        name: str | None = None,
    ) -> Bilin:
        """``uniaxialMaterial Bilin`` — Modified IMK bilinear hinge law.

        Lignos & Krawinkler (2011) deteriorating bilinear moment-rotation law.
        See :class:`Bilin` and :meth:`Bilin.from_lignos_ratios`.
        """
        return self._bridge._register(
            Bilin(
                Ke=Ke,
                AsPos=AsPos,
                AsNeg=AsNeg,
                My_pos=My_pos,
                My_neg=My_neg,
                LamdaS=LamdaS,
                LamdaD=LamdaD,
                LamdaA=LamdaA,
                LamdaK=LamdaK,
                Cs=Cs,
                Cd=Cd,
                Ca=Ca,
                Ck=Ck,
                Thetap_pos=Thetap_pos,
                Thetap_neg=Thetap_neg,
                Thetapc_pos=Thetapc_pos,
                Thetapc_neg=Thetapc_neg,
                KPos=KPos,
                KNeg=KNeg,
                Thetau_pos=Thetau_pos,
                Thetau_neg=Thetau_neg,
                PDPlus=PDPlus,
                PDNeg=PDNeg,
                nFactor=nFactor,
                implex=implex,
            ),
            name=name,
        )

    def ModIMKPeakOriented(
        self, *,
        Ke: float,
        alfaPos: float,
        alfaNeg: float,
        My_pos: float,
        My_neg: float,
        Ls: float,
        Ld: float,
        La: float,
        Lk: float,
        Cs: float = 1.0,
        Cd: float = 1.0,
        Ca: float = 1.0,
        Ck: float = 1.0,
        thetaPpos: float,
        thetaPneg: float,
        thetaPCpos: float,
        thetaPCneg: float,
        ResfacPos: float,
        ResfacNeg: float,
        fracDispPos: float,
        fracDispNeg: float,
        DPos: float = 1.0,
        DNeg: float = 1.0,
        nFactor: float | None = None,
        implex: bool = False,
        name: str | None = None,
    ) -> ModIMKPeakOriented:
        """``uniaxialMaterial ModIMKPeakOriented`` — Modified IMK peak-oriented hinge law.

        Ibarra, Medina & Krawinkler (2005) / Haselton et al. (2008/2016)
        deteriorating peak-oriented moment-rotation law. See
        :class:`ModIMKPeakOriented` and :meth:`ModIMKPeakOriented.from_haselton_gamma`.
        """
        return self._bridge._register(
            ModIMKPeakOriented(
                Ke=Ke,
                alfaPos=alfaPos,
                alfaNeg=alfaNeg,
                My_pos=My_pos,
                My_neg=My_neg,
                Ls=Ls,
                Ld=Ld,
                La=La,
                Lk=Lk,
                Cs=Cs,
                Cd=Cd,
                Ca=Ca,
                Ck=Ck,
                thetaPpos=thetaPpos,
                thetaPneg=thetaPneg,
                thetaPCpos=thetaPCpos,
                thetaPCneg=thetaPCneg,
                ResfacPos=ResfacPos,
                ResfacNeg=ResfacNeg,
                fracDispPos=fracDispPos,
                fracDispNeg=fracDispNeg,
                DPos=DPos,
                DNeg=DNeg,
                nFactor=nFactor,
                implex=implex,
            ),
            name=name,
        )

