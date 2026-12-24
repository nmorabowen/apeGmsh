"""Mass definitions — pre-mesh user-facing intent.

Each :class:`MassDef` subclass describes a mass applied to a
geometric/PG/label target before meshing. The corresponding resolved
records (post-mesh) live in :mod:`apeGmsh.mesh.records._masses`; the
machinery that translates defs into records lives in
:mod:`apeGmsh.mesh._mass_resolver`.

These classes have no Gmsh dependency, no session plumbing, and no
factory methods — pure data containers consumed by the resolver.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np


def check_derive_rotational(
    value: Any, *, rotational: Any, reduction: str,
) -> Literal[False, "rigid_body"]:
    """Return *value* if it is ``False`` or ``"rigid_body"``, else raise.

    ``numpy.False_`` counts as ``False``.  Everything else is refused,
    ``True``, ``1`` and ``None`` included: the opt-in is a statement about
    the structure, so the user has to write it out.

    The opt-in computes the rotary inertia from the element, so it excludes
    a fixed ``rotational=`` tuple, and it needs the integrating
    ``reduction="consistent"`` path.
    """
    if isinstance(value, (bool, np.bool_)) and not value:
        return False
    if isinstance(value, str) and value == "rigid_body":
        if rotational is not None:
            raise ValueError(
                'derive_rotational="rigid_body" computes rotational inertia '
                "from the element; it is mutually exclusive with an explicit "
                "rotational=(Ixx, Iyy, Izz). Pass one or the other."
            )
        if reduction != "consistent":
            raise ValueError(
                "derive_rotational=\"rigid_body\" requires "
                "reduction='consistent' (the shape-function integration "
                f"path); got reduction={reduction!r}."
            )
        return "rigid_body"
    raise ValueError(
        f"derive_rotational={value!r} is not accepted: the option takes "
        f"False or \"rigid_body\". The derived rotary inertias are negative "
        f"at the nodes: they are corrections to the nodal masses, and only "
        f"their sum over a rigid body is meaningful. On a part that deforms, "
        f"eigen and transient results are wrong. A rigid diaphragm is not "
        f"enough: it ties the in-plane motion only. Leave the option off "
        f"(the error of plain lumping falls as the mesh is refined), or pass "
        f"derive_rotational=\"rigid_body\" if every node that carries this "
        f"mass is tied to one rigid body in all six DOFs, the mass acts in "
        f"all three translational directions (no dofs= mask that drops one), "
        f"and the elements are rectangles or boxes with edges along the "
        f"global axes. Otherwise a false mode with a negative eigenvalue can "
        f"remain: the derived values correct the inertia of the full mass, "
        f"and they correct Ixx, Iyy and Izz but not the products of inertia."
    )


@dataclass
class MassDef:
    """Base class for all mass definitions.

    ``dofs`` masks which translational DOFs (subset of ``{1, 2, 3}``)
    receive the resolved mass.  ``None`` (default) applies mass to all
    three translational components.  Rotational DOFs (4, 5, 6) are
    controlled separately via ``rotational=(Ixx, Iyy, Izz)`` on the
    individual def subclasses — ``dofs`` deliberately does not cover
    them because ``density × volume`` (and the line / area analogues)
    cannot derive rotational inertia without element-shape awareness.
    """
    kind: str
    target: object              # part label, PG name, label name, mesh selection, or DimTag list
    name: str | None = None
    reduction: str = "lumped"   # "lumped" | "consistent"
    target_source: str = "auto" # "auto" | "pg" | "label"
    dofs: list[int] | None = None   # None → translational (1, 2, 3)


@dataclass
class PointMassDef(MassDef):
    """Concentrated mass at a node (or set of nodes).

    The same scalar mass (and optional rotational inertia) is applied
    to every node in the target.  Useful for representing equipment,
    point fixtures, or any localised lumped mass.
    """
    kind: str = field(init=False, default="point")
    mass: float = 0.0                          # translational mass per node
    rotational: tuple[float, float, float] | None = None  # (Ixx, Iyy, Izz)


@dataclass
class LineMassDef(MassDef):
    """Distributed line mass — linear density along curve(s).

    ``linear_density`` is in mass per unit length (e.g. kg/m).  The
    total mass per curve is ``linear_density × curve_length`` and is
    distributed to the curve's mesh nodes.

    ``rotational`` (optional) attaches a fixed rotational inertia
    triple ``(Ixx, Iyy, Izz)`` to **every** node receiving mass from
    this def.  apeGmsh does not derive rotational inertia from
    ``linear_density`` — the user supplies the value.  Useful when an
    ndf=6 model needs rotational inertia along an edge (e.g. cable
    with cross-sectional moment of inertia).
    """
    kind: str = field(init=False, default="line")
    linear_density: float = 0.0
    rotational: tuple[float, float, float] | None = None


@dataclass
class SurfaceMassDef(MassDef):
    """Distributed surface mass — areal density on face(s).

    ``areal_density`` is in mass per unit area (e.g. kg/m²).  The
    total mass per face is ``areal_density × face_area`` distributed
    to the face's mesh nodes.

    ``rotational`` (optional) attaches a fixed rotational inertia
    triple ``(Ixx, Iyy, Izz)`` to **every** node receiving mass from
    this def; the user supplies the value.

    ``derive_rotational="rigid_body"`` (default ``False``) computes the
    per-node values from the element shape functions instead.  It is
    right only when every node that carries the mass is tied to one
    rigid body in all six DOFs (a rigid diaphragm is not enough), the
    mass acts in all three translational directions (``dofs=None`` or
    ``[1, 2, 3]``) and the elements are rectangles with edges along the
    global axes.  A slab with plan mass only, ``dofs=[1, 2]``, must leave
    it off.  See :class:`VolumeMassDef` for the reason, the formula and
    what it guarantees.
    """
    kind: str = field(init=False, default="surface")
    areal_density: float = 0.0
    rotational: tuple[float, float, float] | None = None
    derive_rotational: Literal[False, "rigid_body"] = False

    def __post_init__(self) -> None:
        self.derive_rotational = check_derive_rotational(
            self.derive_rotational, rotational=self.rotational,
            reduction=self.reduction)


@dataclass
class VolumeMassDef(MassDef):
    """Distributed volume mass — material density on volume(s).

    ``density`` is in mass per unit volume (e.g. kg/m³).  The total
    mass per element is ``density × element_volume`` distributed to
    the element's nodes.

    ``rotational`` (optional) attaches a fixed rotational inertia
    triple ``(Ixx, Iyy, Izz)`` to **every** node receiving mass from
    this def; the user supplies the value.

    ``derive_rotational="rigid_body"`` (default ``False``) instead
    *computes* per-node rotational inertia from the element shape
    functions.  Use it for a part that moves as one rigid body: a
    machine or a block whose nodes are all tied to one point in all
    six DOFs, meshed with boxes whose edges are along the global axes.
    Plain lumping overestimates the rotary inertia of such a part, and
    the derived values take the excess off, so they are usually
    negative at the nodes and only their total is physical.
    On a part that deforms, the negative values stay on free
    rotations and give false modes and wrong eigen and transient
    results.  A rigid diaphragm is not enough: it ties the in-plane
    motion and leaves the bending rotations free.  For a part that
    deforms, leave the option off and refine the mesh: the error of
    plain lumping falls with the element size.  ``True`` is refused.

    The formula is ``I_xx^(I) = ∫ρ N_I (y²+z²) dV − M_I (y_I²+z_I²)``
    (and cyclic), with ``x, y, z`` measured from the mean of the
    element's node coordinates.  The values do not depend on where the
    model sits relative to the global origin.  Together with nodal
    masses that act in all three translational directions they
    reproduce the continuum ``Ixx``, ``Iyy`` and ``Izz``
    about any point exactly on affine elements (straight-sided
    triangles and tets, parallelograms, parallelepipeds).  On other
    quads and hexes, and on curved order-2 elements, a small error
    remains; it falls as the mesh is refined.

    A ``dofs=`` mask that drops a direction does **not** go with the
    option.  The mask removes nodal mass, but the derived values still
    take off the excess of the full mass.  On a horizontal slab the
    total ``Ixx`` and ``Iyy`` are then negative with ``dofs=[1, 2]``,
    and the total ``Izz`` with ``dofs=[3]``: false modes with a negative
    eigenvalue on a fully tied part, on any mesh.  With such a mask,
    leave the option off.

    The products of inertia ``Ixy``, ``Ixz`` and ``Iyz`` are **not**
    corrected: a diagonal nodal mass cannot carry them, so they keep
    the excess of plain lumping.  That excess is zero on rectangles and
    boxes with edges along the global axes.  On a part inclined in the
    global axes, and on triangles and tets, the rocking and torsion
    frequencies can be off, and on a coarse mesh the inertia of the
    whole body can turn indefinite: a false mode with a negative
    eigenvalue on a fully tied part.  Build the part along the global
    axes with rectangles or boxes, or leave the option off and refine
    the mesh.

    Requires ``reduction='consistent'`` and is mutually exclusive with
    a fixed ``rotational=`` tuple.

    Note
    ----
    The user is responsible for setting the OpenSees material's
    ``rho=0`` (or equivalent in other solvers) to avoid double
    counting.  This composite always emits explicit nodal mass
    via ``ops.mass(...)`` commands.
    """
    kind: str = field(init=False, default="volume")
    density: float = 0.0
    rotational: tuple[float, float, float] | None = None
    derive_rotational: Literal[False, "rigid_body"] = False

    def __post_init__(self) -> None:
        self.derive_rotational = check_derive_rotational(
            self.derive_rotational, rotational=self.rotational,
            reduction=self.reduction)


__all__ = [
    "MassDef",
    "PointMassDef",
    "LineMassDef",
    "SurfaceMassDef",
    "VolumeMassDef",
]
