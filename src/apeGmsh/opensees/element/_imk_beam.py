"""
``element LadrunoIMKBeam`` (Ladruno fork).

Import it from :mod:`apeGmsh.opensees.element.beam_column`, which
re-exports it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .._internal.tag_resolution import current_element_nodes, resolve_tag
from .._internal.types import (
    Element,
    NDMaterial,
    Primitive,
    UniaxialMaterial,
)
from ..transform import Corotational, Linear, PDelta
from ._beam_column_checks import (
    _check_optional_mass,
    _check_optional_pm,
    _check_optional_pm_bal,
    _check_two_nodes,
    _pm_args,
    _pm_bal_args,
)


if TYPE_CHECKING:
    from ..emitter.base import Emitter


# Union of GeomTransf concrete types accepted on the ``transf=`` parameter.
_AnyTransf = Linear | PDelta | Corotational


# ---------------------------------------------------------------------------
# LadrunoIMKBeam — concentrated-plasticity beam, moment-rotation
# IMK / cohesive hinges at the ends (Ladruno fork).
# ---------------------------------------------------------------------------

@dataclass(frozen=True, kw_only=True, slots=True)
class LadrunoIMKBeam(Element):
    r"""``element LadrunoIMKBeam`` — concentrated-plasticity IMK beam (Ladruno fork).

    OpenSees command (Ladruno fork; ``ELE_TAG`` **33003** (3D) / **33004**
    (2D), ndm-dispatched)::

        # 2D:
        element LadrunoIMKBeam tag iNode jNode A E Iz transfTag \
            [-hinge both|i|j|none] [-matZ tag] [-matZi tag] [-matZj tag] \
            [-shear GAvy | -shear G Avy] [-shearHinge matTag] \
            [-endZones dI dJ] [-mass rho] [-cMass] [-pm P0 [alpha]] \
            [-pmBal P0c P0t Pbal Mbal_ratio] [-implex]
        # 3D:
        element LadrunoIMKBeam tag iNode jNode A E G Jx Iy Iz transfTag \
            [-hinge both|i|j|none] [-matZ tag] [-matY tag] \
            [-matZi/-matZj/-matYi/-matYj tag] \
            [-hingeBiaxial ndMatTag] [-hingeBiaxialI ndMatTagI] \
            [-hingeBiaxialJ ndMatTagJ] [-hingeBiaxialIJ ndMatTagI [ndMatTagJ]] \
            [-shear GAvy GAvz | -shear G Avy Avz] \
            [-shearHinge matTagVy [matTagVz]] \
            [-shearHingeY matTagVy] [-shearHingeZ matTagVz] \
            [-endZones dI dJ] [-mass rho] [-cMass] [-pm P0 [alpha]] \
            [-pmBal P0c P0t Pbal Mbal_ratio] [-implex]

    A 2-node elastic Euler-Bernoulli / Timoshenko beam carrying concentrated
    moment-rotation hinges at its ends (uniaxial Mz/My or 3-D coupled Mz–My
    biaxial ``NDMaterial``), optional series inelastic shear hinges
    (``-shearHinge`` in 2-D or 3-D; ``-shearHingeY`` / ``-shearHingeZ`` in 3-D),
    optional rigid end zones (``-endZones``), optional symmetric parabolic or
    asymmetric RC balanced-point axial-moment interaction (``-pm`` / ``-pmBal``),
    and element-level IMPLEX extrapolation (``-implex``).

    The 3-D variant is selected by supplying any of the 3-D-only properties
    ``G`` / ``Jx`` / ``Iy`` (all three then required), mirroring
    :class:`elasticBeamColumn`.

    .. note::
        Fork-only. Emission produces a deck line on any build; the element is
        unavailable on stock ``openseespy`` and bites only at ``ops.run()``.

    Parameters
    ----------
    pg, transf
        Physical-group name and geometric transform.
    A, E, Iz
        Cross-section area, Young's modulus, strong-axis inertia (both forms).
    G, Jx, Iy
        Shear modulus, torsion constant, weak-axis inertia (3-D only; supply
        all three together).
    ends
        Which ends receive the symmetric ``mat_z`` / ``mat_y`` laws
        (``-hinge``): ``"both"`` (default), ``"i"``, ``"j"``, or ``"none"``.
    mat_z, mat_y
        Symmetric strong-axis (Mz) and weak-axis (My, 3-D only) hinge laws
        applied to the ``ends``-selected ends.
    mat_zi, mat_zj, mat_yi, mat_yj
        Per-end overrides (``-matZi`` / ``-matZj`` / ``-matYi`` / ``-matYj``)
        — take precedence over the symmetric laws at that end. The ``*y*``
        overrides are 3-D only.
    hinge_biaxial, hinge_biaxial_i, hinge_biaxial_j, hinge_biaxial_ij
        3-D coupled 2-DOF (Mz, My) biaxial end hinges (``-hingeBiaxial``,
        ``-hingeBiaxialI``, ``-hingeBiaxialJ``, ``-hingeBiaxialIJ``); mutually
        exclusive with uniaxial ``mat_z*`` / ``mat_y*`` hinges.
    shear
        Optional Timoshenko shear rigidity (``-shear``): in 2-D, ``GAvy`` or
        ``(G, Avy)``; in 3-D, ``(GAvy, GAvz)`` or ``(G, Avy, Avz)``. All
        values must be finite and ``> 0``.
    shear_hinge
        Optional series inelastic shear hinge (``-shearHinge``): in 2-D, a
        single :class:`UniaxialMaterial` for Vy–δy; in 3-D, a single
        :class:`UniaxialMaterial` (Vy–δy) or a ``(mat_vy, mat_vz)`` pair.
    shear_hinge_y, shear_hinge_z
        Optional 3-D series inelastic Vy–δy / Vz–δz shear hinges
        (``-shearHingeY`` / ``-shearHingeZ``): each a single
        :class:`UniaxialMaterial` (one shear hinge per axis).
    end_zones
        Optional rigid end-zone offsets ``(dI, dJ)`` (``-endZones dI dJ``,
        both finite and ``>= 0``).
    mass
        Optional ``-mass <rho>`` per-unit-length mass.
    c_mass
        If ``True``, append ``-cMass`` (consistent Hermite beam mass matrix).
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
        If ``True``, append ``-implex`` for element-level IMPLEX hinge
        extrapolation.
    """

    pg: str
    transf: _AnyTransf
    A: float
    E: float
    Iz: float
    G: float | None = None
    Jx: float | None = None
    Iy: float | None = None
    ends: str = "both"
    mat_z: UniaxialMaterial | None = None
    mat_y: UniaxialMaterial | None = None
    mat_zi: UniaxialMaterial | None = None
    mat_zj: UniaxialMaterial | None = None
    mat_yi: UniaxialMaterial | None = None
    mat_yj: UniaxialMaterial | None = None
    hinge_biaxial: NDMaterial | None = None
    hinge_biaxial_i: NDMaterial | None = None
    hinge_biaxial_j: NDMaterial | None = None
    hinge_biaxial_ij: NDMaterial | tuple[NDMaterial, NDMaterial] | None = None
    shear: float | tuple[float, float] | tuple[float, float, float] | None = None
    shear_hinge: UniaxialMaterial | tuple[UniaxialMaterial, UniaxialMaterial] | None = None
    shear_hinge_y: UniaxialMaterial | None = None
    shear_hinge_z: UniaxialMaterial | None = None
    end_zones: tuple[float, float] | None = None
    mass: float | None = None
    c_mass: bool = False
    pm: float | tuple[float, float] | None = None
    pm_bal: tuple[float, float, float, float] | None = None
    implex: bool = False

    def __post_init__(self) -> None:
        if not self.pg:
            raise ValueError("LadrunoIMKBeam: pg must be a non-empty name.")
        if self.A <= 0:
            raise ValueError(f"LadrunoIMKBeam: A must be > 0, got {self.A}.")
        if self.E <= 0:
            raise ValueError(f"LadrunoIMKBeam: E must be > 0, got {self.E}.")
        if self.Iz <= 0:
            raise ValueError(f"LadrunoIMKBeam: Iz must be > 0, got {self.Iz}.")

        is_3d = any(v is not None for v in (self.G, self.Jx, self.Iy))
        if is_3d:
            missing = [
                name for name, val in (
                    ("G", self.G), ("Jx", self.Jx), ("Iy", self.Iy),
                )
                if val is None
            ]
            if missing:
                raise ValueError(
                    "LadrunoIMKBeam: 3-D variant requires G, Jx, Iy. "
                    f"Missing: {', '.join(missing)}."
                )
            for name, val in (("G", self.G), ("Jx", self.Jx), ("Iy", self.Iy)):
                if val is not None and val <= 0:
                    raise ValueError(
                        f"LadrunoIMKBeam: {name} must be > 0, got {val}."
                    )

        if self.ends not in ("both", "i", "j", "none"):
            raise ValueError(
                f"LadrunoIMKBeam: ends must be 'both', 'i', 'j', or 'none', "
                f"got {self.ends!r}."
            )

        if not is_3d and any(
            m is not None for m in (self.mat_y, self.mat_yi, self.mat_yj)
        ):
            raise ValueError(
                "LadrunoIMKBeam: weak-axis hinges (mat_y / mat_yi / mat_yj) "
                "are 3-D only — supply G, Jx, Iy for a 3-D element."
            )

        if (
            isinstance(self.hinge_biaxial_ij, tuple)
            and len(self.hinge_biaxial_ij) != 2
        ):
            raise ValueError(
                "LadrunoIMKBeam: hinge_biaxial_ij tuple must have length 2, "
                f"got {len(self.hinge_biaxial_ij)}."
            )

        for fname, mval in (
            ("shear_hinge_y", self.shear_hinge_y),
            ("shear_hinge_z", self.shear_hinge_z),
        ):
            if isinstance(mval, tuple):
                raise ValueError(
                    f"LadrunoIMKBeam: {fname} must be a single UniaxialMaterial "
                    "(one shear hinge per axis, not per end)."
                )

        if isinstance(self.shear_hinge, tuple):
            if not is_3d:
                raise ValueError(
                    "LadrunoIMKBeam: 2-D shear_hinge must be a single "
                    "UniaxialMaterial (one Vy shear hinge per element); a "
                    "(mat_vy, mat_vz) tuple is 3-D only."
                )
            if len(self.shear_hinge) != 2:
                raise ValueError(
                    "LadrunoIMKBeam: shear_hinge tuple must have length 2 "
                    f"(mat_vy, mat_vz), got {len(self.shear_hinge)}."
                )

        has_biaxial = any(
            x is not None
            for x in (
                self.hinge_biaxial, self.hinge_biaxial_i,
                self.hinge_biaxial_j, self.hinge_biaxial_ij,
            )
        )
        has_uniaxial_flex = any(
            x is not None
            for x in (
                self.mat_z, self.mat_y,
                self.mat_zi, self.mat_zj, self.mat_yi, self.mat_yj,
            )
        )
        if not is_3d and has_biaxial:
            raise ValueError(
                "LadrunoIMKBeam: biaxial hinges (hinge_biaxial*) are 3-D only "
                "— supply G, Jx, Iy for a 3-D element."
            )
        if has_biaxial and has_uniaxial_flex:
            raise ValueError(
                "LadrunoIMKBeam: hinge_biaxial* (coupled) is mutually exclusive "
                "with uniaxial flexural hinges (mat_z* / mat_y*)."
            )
        if self.hinge_biaxial is not None and any(
            x is not None
            for x in (
                self.hinge_biaxial_i, self.hinge_biaxial_j, self.hinge_biaxial_ij,
            )
        ):
            raise ValueError(
                "LadrunoIMKBeam: hinge_biaxial is mutually exclusive with "
                "hinge_biaxial_i / hinge_biaxial_j / hinge_biaxial_ij."
            )
        if self.hinge_biaxial_ij is not None and (
            self.hinge_biaxial_i is not None or self.hinge_biaxial_j is not None
        ):
            raise ValueError(
                "LadrunoIMKBeam: hinge_biaxial_ij is mutually exclusive with "
                "hinge_biaxial_i / hinge_biaxial_j."
            )

        if not is_3d and (
            self.shear_hinge_y is not None or self.shear_hinge_z is not None
        ):
            raise ValueError(
                "LadrunoIMKBeam: shear_hinge_y / shear_hinge_z are 3-D only — "
                "use shear_hinge in 2-D or supply G, Jx, Iy for a 3-D element."
            )
        if self.shear_hinge is not None and (
            self.shear_hinge_y is not None or self.shear_hinge_z is not None
        ):
            raise ValueError(
                "LadrunoIMKBeam: shear_hinge is mutually exclusive with "
                "shear_hinge_y / shear_hinge_z."
            )

        if self.shear is not None:
            if isinstance(self.shear, tuple):
                if is_3d and len(self.shear) not in (2, 3):
                    raise ValueError(
                        "LadrunoIMKBeam: 3-D shear must be a 2-tuple "
                        "(GAvy, GAvz) or 3-tuple (G, Avy, Avz), got "
                        f"{self.shear!r}."
                    )
                if not is_3d and len(self.shear) != 2:
                    raise ValueError(
                        "LadrunoIMKBeam: 2-D shear must be a scalar GAvy or "
                        f"2-tuple (G, Avy), got {self.shear!r}."
                    )
                vals: tuple[float, ...] = self.shear
            else:
                if is_3d:
                    raise ValueError(
                        "LadrunoIMKBeam: 3-D shear requires (GAvy, GAvz) or "
                        f"(G, Avy, Avz), got scalar {self.shear!r}."
                    )
                vals = (self.shear,)
            for sv in vals:
                if isinstance(sv, bool) or not (sv > 0) or sv == float("inf"):
                    raise ValueError(
                        "LadrunoIMKBeam: shear values must be finite and > 0, "
                        f"got {self.shear!r}."
                    )

        if self.end_zones is not None:
            if not isinstance(self.end_zones, tuple) or len(self.end_zones) != 2:
                raise ValueError(
                    "LadrunoIMKBeam: end_zones must be a 2-tuple (dI, dJ), "
                    f"got {self.end_zones!r}."
                )
            for dz in self.end_zones:
                if isinstance(dz, bool) or not (dz >= 0) or dz == float("inf"):
                    raise ValueError(
                        "LadrunoIMKBeam: end_zones values must be finite and "
                        f">= 0, got {self.end_zones!r}."
                    )

        _check_optional_mass("LadrunoIMKBeam", self.mass)
        _check_optional_pm("LadrunoIMKBeam", self.pm)
        _check_optional_pm_bal("LadrunoIMKBeam", self.pm_bal, self.pm)

    def _is_3d(self) -> bool:
        return any(v is not None for v in (self.G, self.Jx, self.Iy))

    def dependencies(self) -> tuple[Primitive, ...]:
        deps: list[Primitive] = [self.transf]
        for entry in (
            self.mat_z, self.mat_y, self.mat_zi, self.mat_zj,
            self.mat_yi, self.mat_yj,
            self.hinge_biaxial, self.hinge_biaxial_i,
            self.hinge_biaxial_j, self.hinge_biaxial_ij,
            self.shear_hinge, self.shear_hinge_y, self.shear_hinge_z,
        ):
            if entry is None:
                continue
            if isinstance(entry, tuple):
                for m in entry:
                    if m not in deps:
                        deps.append(m)
            elif entry not in deps:
                deps.append(entry)
        return tuple(deps)

    def _emit(self, emitter: "Emitter", tag: int) -> None:
        nodes = current_element_nodes(emitter)
        _check_two_nodes("LadrunoIMKBeam", nodes)
        i_node, j_node = nodes
        transf_tag = resolve_tag(emitter, self.transf)

        args: list[int | float | str] = [i_node, j_node]
        if self._is_3d():
            assert self.G is not None
            assert self.Jx is not None
            assert self.Iy is not None
            args.extend(
                [self.A, self.E, self.G, self.Jx, self.Iy, self.Iz, transf_tag]
            )
        else:
            args.extend([self.A, self.E, self.Iz, transf_tag])

        if self.ends != "both":
            args.extend(["-hinge", self.ends])
        if self.mat_z is not None:
            args.extend(["-matZ", resolve_tag(emitter, self.mat_z)])
        if self.mat_y is not None:
            args.extend(["-matY", resolve_tag(emitter, self.mat_y)])
        if self.mat_zi is not None:
            args.extend(["-matZi", resolve_tag(emitter, self.mat_zi)])
        if self.mat_zj is not None:
            args.extend(["-matZj", resolve_tag(emitter, self.mat_zj)])
        if self.mat_yi is not None:
            args.extend(["-matYi", resolve_tag(emitter, self.mat_yi)])
        if self.mat_yj is not None:
            args.extend(["-matYj", resolve_tag(emitter, self.mat_yj)])
        if self.hinge_biaxial is not None:
            args.extend(["-hingeBiaxial", resolve_tag(emitter, self.hinge_biaxial)])
        if self.hinge_biaxial_i is not None:
            args.extend(["-hingeBiaxialI", resolve_tag(emitter, self.hinge_biaxial_i)])
        if self.hinge_biaxial_j is not None:
            args.extend(["-hingeBiaxialJ", resolve_tag(emitter, self.hinge_biaxial_j)])
        if self.hinge_biaxial_ij is not None:
            if isinstance(self.hinge_biaxial_ij, tuple):
                args.extend([
                    "-hingeBiaxialIJ",
                    resolve_tag(emitter, self.hinge_biaxial_ij[0]),
                    resolve_tag(emitter, self.hinge_biaxial_ij[1]),
                ])
            else:
                args.extend([
                    "-hingeBiaxialIJ",
                    resolve_tag(emitter, self.hinge_biaxial_ij),
                ])
        if self.shear is not None:
            if isinstance(self.shear, tuple):
                args.extend(["-shear", *(float(v) for v in self.shear)])
            else:
                args.extend(["-shear", float(self.shear)])
        if self.shear_hinge is not None:
            if isinstance(self.shear_hinge, tuple):
                args.extend([
                    "-shearHinge",
                    resolve_tag(emitter, self.shear_hinge[0]),
                    resolve_tag(emitter, self.shear_hinge[1]),
                ])
            else:
                args.extend(["-shearHinge", resolve_tag(emitter, self.shear_hinge)])
        if self.shear_hinge_y is not None:
            args.extend(["-shearHingeY", resolve_tag(emitter, self.shear_hinge_y)])
        if self.shear_hinge_z is not None:
            args.extend(["-shearHingeZ", resolve_tag(emitter, self.shear_hinge_z)])
        if self.end_zones is not None:
            args.extend([
                "-endZones",
                float(self.end_zones[0]),
                float(self.end_zones[1]),
            ])
        if self.mass is not None:
            args.extend(["-mass", self.mass])
        if self.c_mass:
            args.append("-cMass")
        args.extend(_pm_args(self.pm))
        args.extend(_pm_bal_args(self.pm_bal))
        if self.implex:
            args.append("-implex")

        emitter.element("LadrunoIMKBeam", tag, *args)
