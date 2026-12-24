"""Plane, plate, rebar, finite-strain and staged-birth wrappers (re-exported by
``material.nd``)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

from ..._internal.tag_resolution import resolve_tag
from ..._internal.types import NDMaterial, Primitive, UniaxialMaterial
from ...emitter.base import Emitter
from ._soil import DruckerPrager, LadrunoSANISAND, ManzariDafalias, SAniSandMS


# ---------------------------------------------------------------------------
# PlaneStrain — wraps a 3-D nDMaterial as a 2-D plane-strain material
# ---------------------------------------------------------------------------
#
# OpenSees command::
#
#     nDMaterial PlaneStrain $tag $base3d_tag
#
# Required wrapping for the SSI rock case: ASDPlasticMaterial3D is
# strictly 3D — passing its tag directly to ``element quad ... PlaneStrain
# $matTag`` triggers ``ASDPlasticMaterial3D::getCopy("PlaneStrain") --
# Only 3D is currently supported.``  The PlaneStrain wrapper bridges
# the 2D constitutive interface the quad element expects.


@dataclass(frozen=True, kw_only=True, slots=True)
class PlaneStrain(NDMaterial):
    """``nDMaterial PlaneStrain`` — 2-D plane-strain wrapper around a 3-D material.

    Tcl signature::

        nDMaterial PlaneStrain $tag $base3d_tag

    Parameters
    ----------
    base
        The 3-D :class:`NDMaterial` (e.g. :class:`ASDPlasticMaterial3D`)
        that supplies the 3-D constitutive law.  The wrapper exposes
        a 2-D plane-strain view by constraining ε_zz = 0 and projecting
        the stress to the in-plane components.

    Notes
    -----
    Use this whenever an apeGmsh 2-D element (``FourNodeQuad``,
    ``Tri31``) needs to consume a strictly-3-D material.  For natively
    2-D materials (``ElasticIsotropic``), the quad's ``plane_type=``
    argument selects the 2-D view directly and no wrapping is needed.
    """

    base: NDMaterial

    def _emit(self, emitter: Emitter, tag: int) -> None:
        base_tag = resolve_tag(emitter, self.base)
        emitter.nDMaterial("PlaneStrain", tag, base_tag)

    def dependencies(self) -> tuple[Primitive, ...]:
        return (self.base,)


# ---------------------------------------------------------------------------
# Shell-layer helpers — PlateRebar / PlateFromPlaneStress / PlateFiber /
# PlaneStressRebar
# ---------------------------------------------------------------------------
#
# Stock OpenSees (Yuli Huang & Xinzheng Lu; PlaneStressRebar by fmk), verified
# against the fork source ``SRC/material/nD/{PlateRebar,PlateFromPlaneStress,
# PlateFiber,PlaneStressRebar}Material.cpp``. ``LayeredShellFiberSection`` (and
# the ``LayeredShell`` alias, which the parser routes to the same class) asks
# each layer for ``getCopy("PlateFiber")`` and calls ``exit(-1)`` — killing the
# process — when a layer answers null (``LayeredShellFiberSection.cpp:175``).
# ``PlateRebar`` and ``PlateFromPlaneStress`` answer ``"PlateFiber"`` only;
# ``PlateFiber`` answers every type with a PlateFiber copy of itself;
# ``PlaneStressRebar`` answers ``"PlaneStress"`` / ``"PlaneStress2D"`` only.


def _require_finite(who: str, name: str, value: float) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{who}: {name} must be finite, got {value!r}.")


@dataclass(frozen=True, kw_only=True, slots=True)
class PlateRebar(NDMaterial):
    """``nDMaterial PlateRebar`` — a smeared rebar layer for layered shells.

    Tcl signature (stock OpenSees; ``PlateRebarMaterial`` is an alias)::

        nDMaterial PlateRebar $tag $uniTag $angle

    Turns a uniaxial steel law into a **PlateFiber** material (strain order
    5: ``eps11, eps22, gamma12, gamma23, gamma31``) that carries stress only
    along one direction in the shell plane. The bar strain is the membrane
    strain projected on that direction; the transverse-shear components get
    no stiffness. Use it as a :class:`~apeGmsh.opensees.section.plate.ShellLayer`
    of a :class:`~apeGmsh.opensees.section.plate.LayeredShell` section (the
    C++ ``LayeredShellFiberSection``), with the smeared steel thickness
    ``A_s / spacing`` as the layer thickness.

    **Valid layer.** Its ``getCopy`` answers ``"PlateFiber"`` only, which is
    what ``LayeredShellFiberSection`` asks for. It cannot be used by a
    plane-stress element, and :class:`PlateFromPlaneStress` cannot wrap it.

    Parameters
    ----------
    material
        The uniaxial steel law. Emitted before this material (via
        :meth:`dependencies`); the C++ side takes its own copy.
    angle
        Bar direction in **degrees**, measured from the x axis of the
        section frame the shell hands its layers (``0`` = that x axis,
        ``90`` = its y axis). Any finite value; OpenSees takes
        ``cos``/``sin`` of it, so ``0`` and ``180`` are the same bar.

    Notes
    -----
    **The section x axis depends on the build, for** ``ASDShellQ4`` **without
    a** ``-local`` **axis.** The element rotates its strain into a section
    frame by an angle it computes in ``setDomain``. By default that frame's
    x axis is the mid-side vector from edge 1-4 to edge 2-3.

    * Fork, and upstream from PR #1606 (merged 2025-05-16): the section x
      axis is that mid-side vector.
    * Older upstream, including PyPI openseespy 3.7.1.x: the default
      branch declares a second ``e1`` that hides the outer one. The angle
      becomes ``acos(0) = +90`` deg, so the section x axis is the element's
      local **y** axis, and every ``PlateRebar`` angle lands 90 deg away
      from the fork.

    The explicit ``-local`` branch is correct on both builds, and
    ``ASDShellQ4(local_cs=(x1, x2, x3))`` reaches it (it emits ``-local``;
    it used to emit a ``-localCS`` the element does not parse). Pass
    ``local_cs`` to pin the section x axis on any build; without it, on an
    old upstream build swap the angles (``0`` <-> ``90``) to get the fork's
    layout.
    ``tests/opensees/live/test_plate_rebar_layers_live.py`` records the
    measured swap.
    """

    material: UniaxialMaterial
    angle: float

    def __post_init__(self) -> None:
        if not isinstance(self.material, UniaxialMaterial):
            raise TypeError(
                "PlateRebar: material must be a UniaxialMaterial primitive, "
                f"got {type(self.material).__name__!r}."
            )
        _require_finite("PlateRebar", "angle", self.angle)

    def _emit(self, emitter: Emitter, tag: int) -> None:
        mat_tag = resolve_tag(emitter, self.material)
        emitter.nDMaterial("PlateRebar", tag, mat_tag, self.angle)

    def dependencies(self) -> tuple[Primitive, ...]:
        return (self.material,)


@dataclass(frozen=True, kw_only=True, slots=True)
class PlateFromPlaneStress(NDMaterial):
    """``nDMaterial PlateFromPlaneStress`` — a plane-stress law as a shell layer.

    Tcl signature (stock OpenSees; ``PlateFromPlaneStressMaterial`` is an
    alias)::

        nDMaterial PlateFromPlaneStress $tag $psTag $OutOfPlaneModulus

    Lifts a plane-stress material to a **PlateFiber** material (strain
    order 5). The in-plane components go to the wrapped law; the two
    transverse-shear components get an uncoupled linear modulus ``G_out``.
    This is the usual way to put a plane-stress concrete law into a layered
    RC shell.

    **Valid layer.** Its ``getCopy`` answers ``"PlateFiber"`` only, which is
    what the C++ ``LayeredShellFiberSection`` behind
    :class:`~apeGmsh.opensees.section.plate.LayeredShell` asks for.

    Parameters
    ----------
    material
        The wrapped nD material. OpenSees takes ``getCopy("PlaneStress")``
        of it without checking the result, so it must have a plane-stress
        view: a 2-D/plane-stress material, or any 3-D material (the base
        class condenses a 3-D law to plane stress). :class:`PlateRebar` and
        :class:`PlateFromPlaneStress` itself have no such view, and
        :class:`PlateFiber` answers with an order-5 copy of itself; all
        three are refused. Emitted before this material (via
        :meth:`dependencies`).
    G_out
        Out-of-plane (transverse) shear modulus. Must be finite and ``> 0``.
    """

    material: NDMaterial
    G_out: float

    def __post_init__(self) -> None:
        if not isinstance(self.material, NDMaterial):
            raise TypeError(
                "PlateFromPlaneStress: material must be an NDMaterial "
                f"primitive, got {type(self.material).__name__!r}."
            )
        if isinstance(self.material, (PlateRebar, PlateFromPlaneStress)):
            raise TypeError(
                "PlateFromPlaneStress: material must have a plane-stress "
                f"view; {type(self.material).__name__} answers "
                "getCopy('PlateFiber') only, and OpenSees would dereference "
                "the null copy. Wrap the plane-stress law instead."
            )
        if isinstance(self.material, PlateFiber):
            raise TypeError(
                "PlateFromPlaneStress: material must have a plane-stress "
                "view; PlateFiber answers getCopy('PlaneStress') with a copy "
                "of itself (strain order 5, not 3). Wrap the 3-D or "
                "plane-stress law instead."
            )
        _require_finite("PlateFromPlaneStress", "G_out", self.G_out)
        if self.G_out <= 0:
            raise ValueError(
                f"PlateFromPlaneStress: G_out must be > 0, got {self.G_out!r}."
            )

    def _emit(self, emitter: Emitter, tag: int) -> None:
        mat_tag = resolve_tag(emitter, self.material)
        emitter.nDMaterial("PlateFromPlaneStress", tag, mat_tag, self.G_out)

    def dependencies(self) -> tuple[Primitive, ...]:
        return (self.material,)


@dataclass(frozen=True, kw_only=True, slots=True)
class PlateFiber(NDMaterial):
    """``nDMaterial PlateFiber`` — a 3-D law condensed to a shell layer.

    Tcl signature (stock OpenSees; ``PlateFiberMaterial`` is an alias)::

        nDMaterial PlateFiber $tag $threeDTag

    Wraps a 3-D material as a **PlateFiber** material (strain order 5:
    ``eps11, eps22, gamma12, gamma23, gamma31``). On each trial strain it
    solves for the out-of-plane strain ``eps33`` with a local Newton loop
    until ``sigma33 = 0`` (tolerance 1e-8, at most 20 iterations), so the
    wrapped law sees a full 3-D strain.

    **Usually not needed.** ``LayeredShellFiberSection`` asks every layer
    for ``getCopy("PlateFiber")``, and the ``NDMaterial`` base class answers
    that for any 3-D law by building this same wrapper. A 3-D law with a
    native plate-fiber view (``ElasticIsotropic``, :class:`LadrunoJ2`,
    :class:`LadrunoConcrete3D`, :class:`LadrunoRCConcrete`) uses that view
    instead. Pass the 3-D law to
    :class:`~apeGmsh.opensees.section.plate.ShellLayer` directly unless you
    specifically want the generic ``sigma33 = 0`` condensation in place of
    a native view (for the Ladruno concrete laws that condensation is
    redundant with the kernel's own).

    **Valid layer.** Its ``getCopy`` answers every type with a PlateFiber
    copy of itself.

    Parameters
    ----------
    material
        The wrapped 3-D nD material. OpenSees takes
        ``getCopy("ThreeDimensional")`` of it without checking the result,
        so it must have a 3-D view. apeGmsh refuses the primitives known to
        lack one: :class:`PlateRebar`, :class:`PlateFromPlaneStress` and
        :class:`PlaneStressRebar` (null copy), :class:`LogStrain2D` (null
        copy), and :class:`PlaneStrain` and ``PlateFiber`` itself, which
        answer with a copy of the wrong strain order. Emitted before this
        material (via :meth:`dependencies`).
    """

    material: NDMaterial

    def __post_init__(self) -> None:
        if not isinstance(self.material, NDMaterial):
            raise TypeError(
                "PlateFiber: material must be an NDMaterial primitive, "
                f"got {type(self.material).__name__!r}."
            )
        if isinstance(
            self.material,
            (PlateRebar, PlateFromPlaneStress, PlaneStressRebar, LogStrain2D),
        ):
            raise TypeError(
                "PlateFiber: material must have a 3-D view; "
                f"{type(self.material).__name__} answers "
                "getCopy('ThreeDimensional') with null, and OpenSees would "
                "dereference it. Wrap the 3-D law instead."
            )
        if isinstance(self.material, (PlaneStrain, PlateFiber)):
            raise TypeError(
                "PlateFiber: material must have a 3-D view; "
                f"{type(self.material).__name__} answers "
                "getCopy('ThreeDimensional') with a copy of itself (strain "
                f"order {3 if isinstance(self.material, PlaneStrain) else 5}"
                ", not 6). Wrap the 3-D law instead."
            )

    def _emit(self, emitter: Emitter, tag: int) -> None:
        mat_tag = resolve_tag(emitter, self.material)
        emitter.nDMaterial("PlateFiber", tag, mat_tag)

    def dependencies(self) -> tuple[Primitive, ...]:
        return (self.material,)


@dataclass(frozen=True, kw_only=True, slots=True)
class PlaneStressRebar(NDMaterial):
    """``nDMaterial PlaneStressRebarMaterial`` — smeared rebar for plane stress.

    Tcl signature (stock OpenSees, classic Tcl interpreter)::

        nDMaterial PlaneStressRebarMaterial $tag $uniTag $angle

    The plane-stress sibling of :class:`PlateRebar`: a uniaxial steel law
    acting along one in-plane direction, as a **PlaneStress** material
    (strain order 3: ``eps11, eps22, gamma12``). Use it in plane-stress
    continuum elements (e.g. ``FourNodeQuad`` with ``plane_type=
    "PlaneStress"``).

    **Not a shell layer.** Its ``getCopy`` answers ``"PlaneStress"`` /
    ``"PlaneStress2D"`` only. ``LayeredShellFiberSection`` asks for
    ``"PlateFiber"`` and calls ``exit(-1)`` on the null answer, so
    :class:`~apeGmsh.opensees.section.plate.ShellLayer` refuses it; use
    :class:`PlateRebar` for shell layers.

    .. note::
       **Tcl only.** The keyword is registered in the classic Tcl
       interpreter (``TclModelBuilderNDMaterialCommand.cpp``) but not in
       the Python interpreter's material map
       (``OpenSeesNDMaterialCommands.cpp``), so openseespy — stock or the
       Ladruno fork — answers ``material type PlaneStressRebarMaterial is
       unknown``. Emission works through every emitter; only a Tcl deck
       run by ``OpenSees.exe`` builds it.

    Parameters
    ----------
    material
        The uniaxial steel law. Emitted before this material (via
        :meth:`dependencies`).
    angle
        Bar direction in **degrees** from the element's local x axis. Any
        finite value.
    """

    material: UniaxialMaterial
    angle: float

    def __post_init__(self) -> None:
        if not isinstance(self.material, UniaxialMaterial):
            raise TypeError(
                "PlaneStressRebar: material must be a UniaxialMaterial "
                f"primitive, got {type(self.material).__name__!r}."
            )
        _require_finite("PlaneStressRebar", "angle", self.angle)

    def _emit(self, emitter: Emitter, tag: int) -> None:
        mat_tag = resolve_tag(emitter, self.material)
        emitter.nDMaterial("PlaneStressRebarMaterial", tag, mat_tag, self.angle)

    def dependencies(self) -> tuple[Primitive, ...]:
        return (self.material,)


# ---------------------------------------------------------------------------
# LogStrain — Hencky finite-strain lift wrapper (Ladruno fork)
# ---------------------------------------------------------------------------

#: Inner classes over which the fork's ``LogStrain`` / ``LogStrain2D`` end
#: the OpenSees process. The wrapper's ``nDMaterial`` line asks the
#: inner for ``getType()``; these classes do not implement it, so the fork
#: prints ``<Class>::getType -- subclass responsibility`` and exits
#: (rc 255), taking an in-process session with it. Measured per pair at
#: FORK_PIN 100eb9ae by the live probe in
#: ``tests/opensees/unit/test_finite_wrapper_over_md_refused.py``. Only the
#: **direct** inner aborts: a ``StagedStrain`` between the lift and the
#: inner answers ``getType`` itself and runs, and ``InitDefGrad`` over the
#: inner is refused by the fork with an error (not an exit), so neither is
#: refused here. ``InitDefGrad(LogStrain(<inner>))`` aborts at its inner
#: ``LogStrain`` line, which this table already refuses.
#:
#: Keyed by the apeGmsh class, matched with ``isinstance`` so a subclass is
#: refused too; the value is the fork class that prints the exit message
#: (``LadrunoSANISAND`` derives from ``ManzariDafalias`` in the fork and
#: exits through it). The lift condition is in the docstring of the
#: refusal below.
FINITE_LIFT_ABORTING_INNERS: dict[type[NDMaterial], str] = {
    ManzariDafalias: "ManzariDafalias",
    LadrunoSANISAND: "ManzariDafalias",
    SAniSandMS: "SAniSandMS",
    DruckerPrager: "DruckerPrager",
}


def _refuse_aborting_lift_inner(wrapper: str, inner: NDMaterial) -> None:
    """Raise if ``wrapper`` over ``inner`` would end the fork process.

    TODO #2499: empty :data:`FINITE_LIFT_ABORTING_INNERS` once the fork pin
    implements ``getType`` for these classes. The pinned live probe fails
    first and says so.
    """
    for cls, cpp in FINITE_LIFT_ABORTING_INNERS.items():
        if isinstance(inner, cls):
            name = type(inner).__name__
            raise ValueError(
                f"{wrapper}: inner {name} ends the OpenSees process on the "
                f"Ladruno fork: the {wrapper} line asks it for getType(), "
                f"which it does not implement, and the fork exits with "
                f"'{cpp}::getType -- subclass responsibility' (rc 255). "
                f"Refused until the fork is fixed (#2499). An inner the "
                f"fork runs under {wrapper}: ElasticIsotropic or LadrunoJ2."
            )


@dataclass(frozen=True, kw_only=True, slots=True)
class LogStrain(NDMaterial):
    r"""``nDMaterial LogStrain`` — Hencky finite-strain lift (Ladruno fork).

    OpenSees command (Ladruno fork, ``ND_TAG`` **33010**)::

        nDMaterial LogStrain tag innerTag

    The material-side adaptor that lifts an *unchanged* small-strain 3-D
    ``nDMaterial`` to a genuine finite-strain (large rotation + large
    strain) material by the logarithmic (Hencky) strain-space technique
    (de Souza Neto Box 14.3). The inner return map is reused **verbatim** —
    the wrapper does the spectral pre/post-processing and returns the
    constitutive spatial tangent; the element owns the geometric stiffness.
    The result is a ``FiniteStrainNDMaterial`` (driven by ``setTrialF``),
    consumable by ``LadrunoBrick ... -geom finite``.

    Exact and objective only for the **isotropic** spine: pair it with an
    isotropic inner (e.g. ``LadrunoJ2(-kin 0)`` or ``ElasticIsotropic``;
    not ``DruckerPrager``, see the warning below). For combined (kinematic)
    hardening at finite strain use the native :class:`LadrunoJ2Finite` instead (the backstress doesn't
    co-rotate through the wrapper — dSNPO §14.11).

    .. note::
       Fork-only. The inner must yield a 3-D (order-6) copy — the fork
       parser rejects a non-3-D inner. Emission works on any build; errors
       at ``ops.run()`` on stock ``openseespy``.

    .. warning::
       A ``ManzariDafalias``, ``LadrunoSANISAND``, ``SAniSandMS`` or
       ``DruckerPrager`` inner (or a subclass) is refused at construction:
       over them the fork exits the process at the wrapper's line (#2499, :data:`FINITE_LIFT_ABORTING_INNERS`).

    Parameters
    ----------
    inner
        The wrapped small-strain 3-D :class:`NDMaterial`. Held by reference;
        its tag is resolved at emit time and the bridge emits it **before**
        the wrapper (via :meth:`dependencies`).
    """

    is_finite_strain: ClassVar[bool] = True

    inner: NDMaterial

    def __post_init__(self) -> None:
        if not isinstance(self.inner, NDMaterial):
            raise TypeError(
                "LogStrain: inner must be an NDMaterial primitive, got "
                f"{type(self.inner).__name__!r}."
            )
        _refuse_aborting_lift_inner("LogStrain", self.inner)

    def _emit(self, emitter: Emitter, tag: int) -> None:
        inner_tag = resolve_tag(emitter, self.inner)
        emitter.nDMaterial("LogStrain", tag, inner_tag)

    def dependencies(self) -> tuple[Primitive, ...]:
        return (self.inner,)


# ---------------------------------------------------------------------------
# LogStrain2D — plane Hencky finite-strain lift wrapper (Ladruno fork)
# ---------------------------------------------------------------------------

#: The two plane views a 2-D material can present (OPS_LogStrain2D.cpp).
_PLANE_TYPES_2D: tuple[str, ...] = ("PlaneStrain", "PlaneStress")


@dataclass(frozen=True, kw_only=True, slots=True)
class LogStrain2D(NDMaterial):
    r"""``nDMaterial LogStrain2D`` — plane Hencky finite-strain lift.

    OpenSees command (Ladruno fork, ``ND_TAG`` **33016**)::

        nDMaterial LogStrain2D tag innerTag <-planeStrain|-planeStress>

    The 2-D sibling of :class:`LogStrain`: the same logarithmic (Hencky)
    strain-space lift, presented as a **plane** material. It is the fork's
    only ``FiniteStrainND2DMaterial``, so it is what every
    ``Ladruno*(geom="finite")`` plane element needs — the 3-D
    :class:`LogStrain` is rejected by those elements.

    The inner is still a **3-D (order-6)** small-strain ``nDMaterial``; the
    wrapper condenses it to the plane view. Same isotropy caveat as
    :class:`LogStrain`: exact and objective only for an isotropic inner,
    and the same refusal of the inners over which the fork exits (#2499,
    :data:`FINITE_LIFT_ABORTING_INNERS`).

    .. note::
       Fork-only. Emission works on any build; errors at ``ops.run()`` on
       stock ``openseespy``.

    .. note::
       ``plane_type="PlaneStress"`` is accepted by the material but is not
       reachable from any fork plane element today: ``LadrunoQuad`` /
       ``LadrunoCST`` / ``LadrunoLST`` all refuse ``-geom finite`` outside
       plane strain (the finite plane-stress view omits the thickness
       stretch in the volume weight, ADR 70), and those classes raise at
       construction. It is exposed rather than hidden because the
       restriction lives on the *elements*, not here.

    .. warning::
       Do **not** pre-wrap the inner in :class:`PlaneStrain`. That wrapper
       presents an order-3 plane face, and the fork probes the inner for a
       ``"ThreeDimensional"`` order-6 copy::

           nDMaterial LogStrain2D 3 : inner nDMaterial 2 must be a 3D
           (order-6) material

       It is the natural wrong guess — "it feeds a 2-D element, so wrap it
       for 2-D" — but ``LogStrain2D`` *is* the plane presentation and does
       that job itself. Hand it the 3-D material directly::

           inner = ops.nDMaterial.ElasticIsotropic(E=2e8, nu=0.25)
           mat   = ops.nDMaterial.LogStrain2D(inner=inner)          # right
           mat   = ops.nDMaterial.LogStrain2D(                      # WRONG
               inner=ops.nDMaterial.PlaneStrain(base=inner))

    Parameters
    ----------
    inner
        The wrapped small-strain **3-D (order-6)** :class:`NDMaterial` —
        e.g. :class:`ElasticIsotropic` or :class:`LadrunoJ2` (not
        :class:`DruckerPrager`, see :data:`FINITE_LIFT_ABORTING_INNERS`).
        Held by reference; its tag is resolved at
        emit time and the bridge emits it **before** the wrapper (via
        :meth:`dependencies`). See the warning above about
        :class:`PlaneStrain`.
    plane_type
        ``"PlaneStrain"`` (default, matching the fork) or ``"PlaneStress"``.
    """

    is_finite_strain: ClassVar[bool] = True

    inner: NDMaterial
    plane_type: str = "PlaneStrain"

    def __post_init__(self) -> None:
        if not isinstance(self.inner, NDMaterial):
            raise TypeError(
                "LogStrain2D: inner must be an NDMaterial primitive, got "
                f"{type(self.inner).__name__!r}."
            )
        _refuse_aborting_lift_inner("LogStrain2D", self.inner)
        if self.plane_type not in _PLANE_TYPES_2D:
            raise ValueError(
                f"LogStrain2D: plane_type must be one of {_PLANE_TYPES_2D}, "
                f"got {self.plane_type!r}."
            )

    def _emit(self, emitter: Emitter, tag: int) -> None:
        inner_tag = resolve_tag(emitter, self.inner)
        # The fork defaults to plane strain, so the default flag is elided.
        args: list[int | str] = [inner_tag]
        if self.plane_type != "PlaneStrain":
            args.append("-planeStress")
        emitter.nDMaterial("LogStrain2D", tag, *args)

    def dependencies(self) -> tuple[Primitive, ...]:
        return (self.inner,)


# ---------------------------------------------------------------------------
# InitDefGrad — finite staged stress-free birth wrapper (Ladruno fork)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True, slots=True)
class InitDefGrad(NDMaterial):
    r"""``nDMaterial InitDefGrad`` — finite staged stress-free birth.

    OpenSees command (Ladruno fork, ``ND_TAG`` **33013**)::

        nDMaterial InitDefGrad tag innerTag [-noInitF] \
            [-F0 f11 f12 f13 f21 f22 f23 f31 f32 f33]

    A ``FiniteStrainNDMaterial`` wrapper that makes a continuum element
    **born stress-free at the current deformed geometry** in a staged
    analysis (a new member, a concrete lift, a backfill layer). It captures
    the per-Gauss-point birth deformation gradient ``F0`` on the first
    ``setTrialF`` and feeds the inner the relative gradient
    ``F_rel = F · F0^-1`` (objective by construction). The inner **must**
    itself be a finite-strain material (e.g. :class:`LogStrain` or
    :class:`LadrunoJ2Finite`). Also registered as ``StagedDefGrad``.

    .. note::
       Fork-only. The fork parser rejects a non-``FiniteStrainNDMaterial``
       inner. Emission works on any build; errors at ``ops.run()`` on stock
       ``openseespy``. A supplied singular ``F0`` (``det = 0``) aborts the
       fork at construction.

    Parameters
    ----------
    inner
        The wrapped finite-strain :class:`NDMaterial` (``LogStrain`` /
        ``LadrunoJ2Finite``). Emitted before the wrapper.
    no_init_f
        Emit ``-noInitF`` to opt out of birth capture (the wrapper then
        behaves as the bare inner). Defaults to ``False``.
    F0
        Optional known birth deformation gradient as **9 row-major**
        components ``(F11, F12, F13, F21, F22, F23, F31, F32, F33)``
        (``-F0``). Omit (default) for auto-capture at birth.
    """

    is_finite_strain: ClassVar[bool] = True

    inner: NDMaterial
    no_init_f: bool = False
    F0: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.inner, NDMaterial):
            raise TypeError(
                "InitDefGrad: inner must be an NDMaterial primitive, got "
                f"{type(self.inner).__name__!r}."
            )
        if self.F0 is not None and len(self.F0) != 9:
            raise ValueError(
                "InitDefGrad: F0 must have 9 row-major components "
                f"(F11..F33), got {len(self.F0)}."
            )

    def _emit(self, emitter: Emitter, tag: int) -> None:
        inner_tag = resolve_tag(emitter, self.inner)
        args: list[float | int | str] = [inner_tag]
        if self.no_init_f:
            args.append("-noInitF")
        if self.F0 is not None:
            args += ["-F0", *self.F0]
        emitter.nDMaterial("InitDefGrad", tag, *args)

    def dependencies(self) -> tuple[Primitive, ...]:
        return (self.inner,)


# ---------------------------------------------------------------------------
# StagedStrain — small-strain staged stress-free birth wrapper (Ladruno fork)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True, slots=True)
class StagedStrain(NDMaterial):
    r"""``nDMaterial StagedStrain`` — small-strain staged stress-free birth.

    OpenSees command (Ladruno fork, ``ND_TAG`` **33014**)::

        nDMaterial StagedStrain tag innerTag [-noInit] [-eps0 e1 ... e6]

    The **small-strain** member of the ``Staged*`` family (the additive
    analog of :class:`InitDefGrad`). Captures the birth strain ``eps0`` at
    the first ``setTrialStrain`` and feeds the inner
    ``eps_rel = eps - eps0``, so at birth the element is **genuinely
    virgin** (zero stress *and* zero plastic history). The everyday
    staged-build case in 2-D or 3-D. The inner may be any 3-D-capable
    ``nDMaterial`` (the fork coerces it to a 3-D view).

    .. note::
       Fork-only. ``eps0`` is read **greedily** by the parser (all remaining
       tokens) and must match the inner's 3-D order (6 Voigt components),
       else the fork silently discards it and falls back to auto-capture —
       so apeGmsh requires exactly 6 components. Emission works on any
       build; errors at ``ops.run()`` on stock ``openseespy``.

    Parameters
    ----------
    inner
        The wrapped 3-D-capable :class:`NDMaterial`. Emitted before the
        wrapper.
    no_init
        Emit ``-noInit`` to opt out of birth capture. Defaults to ``False``.
    eps0
        Optional known birth strain as **6 Voigt components**
        ``(eps_xx, eps_yy, eps_zz, gamma_xy, gamma_yz, gamma_zx)``
        (``-eps0``). Omit (default) for auto-capture at birth.
    """

    inner: NDMaterial
    no_init: bool = False
    eps0: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.inner, NDMaterial):
            raise TypeError(
                "StagedStrain: inner must be an NDMaterial primitive, got "
                f"{type(self.inner).__name__!r}."
            )
        if self.eps0 is not None and len(self.eps0) != 6:
            raise ValueError(
                "StagedStrain: eps0 must have 6 Voigt components (matching "
                f"the inner's 3-D order), got {len(self.eps0)}."
            )

    def _emit(self, emitter: Emitter, tag: int) -> None:
        inner_tag = resolve_tag(emitter, self.inner)
        args: list[float | int | str] = [inner_tag]
        if self.no_init:
            args.append("-noInit")
        # -eps0 is greedy on the parser side: it must be the LAST flag.
        if self.eps0 is not None:
            args += ["-eps0", *self.eps0]
        emitter.nDMaterial("StagedStrain", tag, *args)

    def dependencies(self) -> tuple[Primitive, ...]:
        return (self.inner,)
