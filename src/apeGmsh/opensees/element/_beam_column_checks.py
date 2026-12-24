"""
Argument checks and flag builders shared by the beam-column primitives.

Pure functions, no state. Used by
:mod:`apeGmsh.opensees.element.beam_column` and
:mod:`apeGmsh.opensees.element._imk_beam`.
"""
from __future__ import annotations

from .._internal.types import BeamIntegration
from .frame_modifiers import (
    FrameModifiers,
    ModifiedCopies,
    check_frame_modifiers,
    is_reference_stub,
)


# ---------------------------------------------------------------------------
# Shared validation helpers (pure functions, no state).
# ---------------------------------------------------------------------------

def _check_two_nodes(type_name: str, nodes: tuple[int, ...]) -> None:
    """Raise ``ValueError`` if ``nodes`` does not have exactly two entries.

    Beam-column elements are line elements with exactly two nodes
    (i, j). The bridge fan-out feeds the per-element node tuple via
    :func:`current_element_nodes`; if a non-line PG sneaks through the
    error surfaces here.
    """
    if len(nodes) == 3:
        # Specific guidance for the most common cause: a 2nd-order
        # continuum mesh (quadratic shell, tet10, etc.) propagated
        # its order to every line entity in the model, including the
        # frame PG.  The mid-side node is a real Gmsh node but
        # OpenSees beams are strictly 2-node 1st-order.  The broker
        # has a verb that demotes Line3 -> 2x Line2 in place.
        # Per ADR 0037, the cleanest fix is to re-mesh the frame PG
        # at order 1 (separate Gmsh model) when the calibrated
        # nonlinear column response matters; ``policy='split'`` is the
        # in-place fix that doubles integration points; ``policy='forbid'``
        # is the build-time invariant lock.
        raise ValueError(
            f"{type_name}: expected 2 node tags (line element i, j), "
            f"got 3.  This PG contains a 3-node line (Gmsh Line3, "
            "typical when the continuum part of the mesh is 2nd-order). "
            "Cleanest fix: re-mesh the frame curves at order 1 in a "
            "separate Gmsh model and merge.  Alternative (in-place): "
            "call g.mesh.editing.split_higher_order_lines(\"YourPG\", "
            "policy='split') BEFORE g.mesh.queries.get_fem_data(...); "
            "this doubles integration points per beam (see ADR 0037). "
            "Use policy='forbid' to lock in 1st-order lines as a build "
            "invariant."
        )
        # NOTE: policy='constrain' is reserved but not implemented
        # this round; see ADR 0037 for the deferred linear-interp
        # mid-node constraint path (gated on upstream OpenSees work
        # per ADR 0036).
    if len(nodes) == 4:
        # Cubic edge from an order-3 continuum mesh (Gmsh Line4,
        # type 26).  No split path is implemented this round —
        # split_higher_order_lines explicitly raises NotImplementedError
        # for dim != 1 / cubic lines.  Pointing the user at the same
        # verb is still the right hint: the deferral message will tell
        # them to re-mesh at order <= 2 (or wait for the line4
        # generalisation tracked in ADR 0037 §Future work).
        raise ValueError(
            f"{type_name}: expected 2 node tags (line element i, j), "
            f"got 4.  This PG contains a 4-node line (Gmsh Line4 / "
            "cubic edge, typical of order-3 continuum meshes).  No "
            "in-place demotion is available this round — re-mesh the "
            "frame curves at order 1 in a separate Gmsh model and "
            "merge.  Future work generalising "
            "g.mesh.editing.split_higher_order_lines to Line4 is "
            "tracked in ADR 0037 §Future work."
        )
    if len(nodes) != 2:
        raise ValueError(
            f"{type_name}: expected 2 node tags (line element i, j), "
            f"got {len(nodes)}."
        )


def _check_optional_mass(type_name: str, mass: float | None) -> None:
    """Reject ``mass`` < 0 if supplied. ``None`` and ``0.0`` are both fine."""
    if mass is not None and mass < 0:
        raise ValueError(
            f"{type_name}: mass must be >= 0 if supplied, got {mass}."
        )


def _check_integration_modifiers(
    type_name: str,
    integration: BeamIntegration,
    mods: FrameModifiers | None,
    mass: float | None,
) -> None:
    """Refuse ``mods`` a force-/disp-based element cannot apply.

    The section-side checks (an ``ElasticSection`` in every slot, the
    property each non-unit modifier needs) run by building the modified
    rule once, in a throwaway memo: the copy the element references is
    made when a bridge registers it (``_internal/frame_modifier_copies``).
    """
    check_frame_modifiers(
        type_name, mods, lacks={}, has_mass=mass is not None,
    )
    if (mods is not None and not mods.is_identity
            and not is_reference_stub(integration)):
        ModifiedCopies().integration(type_name, integration, mods)


def _check_optional_pm(
    type_name: str, pm: float | tuple[float, float] | None,
) -> None:
    if pm is None:
        return
    if isinstance(pm, tuple):
        if len(pm) != 2:
            raise ValueError(
                f"{type_name}: pm tuple must have length 2 (P0, alpha), "
                f"got {pm!r}."
            )
        p0, alpha = pm
        if isinstance(p0, bool) or not (p0 > 0) or p0 == float("inf"):
            raise ValueError(
                f"{type_name}: pm P0 must be finite and > 0, got {p0!r}."
            )
        if (
            isinstance(alpha, bool)
            or not (alpha == alpha)
            or alpha in (float("inf"), float("-inf"))
        ):
            raise ValueError(
                f"{type_name}: pm alpha must be finite, got {alpha!r}."
            )
    else:
        if isinstance(pm, bool) or not (pm > 0) or pm == float("inf"):
            raise ValueError(
                f"{type_name}: pm P0 must be finite and > 0, got {pm!r}."
            )


def _pm_args(pm: float | tuple[float, float] | None) -> list[float | str]:
    if pm is None:
        return []
    if isinstance(pm, tuple):
        return ["-pm", float(pm[0]), float(pm[1])]
    return ["-pm", float(pm)]


def _check_optional_pm_bal(
    type_name: str,
    pm_bal: tuple[float, float, float, float] | None,
    pm: float | tuple[float, float] | None = None,
) -> None:
    if pm_bal is None:
        return
    if pm is not None:
        raise ValueError(
            f"{type_name}: pm and pm_bal are mutually exclusive."
        )
    if not isinstance(pm_bal, tuple) or len(pm_bal) != 4:
        raise ValueError(
            f"{type_name}: pm_bal must be a 4-tuple "
            f"(P0c, P0t, Pbal, Mbal_ratio), got {pm_bal!r}."
        )
    for val in pm_bal:
        if (
            isinstance(val, bool)
            or not isinstance(val, (int, float))
            or not (val == val)
            or val in (float("inf"), float("-inf"))
        ):
            raise ValueError(
                f"{type_name}: pm_bal values must be finite numbers, "
                f"got {pm_bal!r}."
            )
    p0c, p0t, pbal, mbal_ratio = pm_bal
    if not (p0c > 0):
        raise ValueError(
            f"{type_name}: pm_bal P0c must be > 0, got {p0c!r}."
        )
    if not (p0t > 0):
        raise ValueError(
            f"{type_name}: pm_bal P0t must be > 0, got {p0t!r}."
        )
    if not (0.0 < pbal < p0c):
        raise ValueError(
            f"{type_name}: pm_bal Pbal must satisfy 0 < Pbal < P0c, "
            f"got Pbal={pbal!r}, P0c={p0c!r}."
        )
    if not (mbal_ratio >= 1.0):
        raise ValueError(
            f"{type_name}: pm_bal Mbal_ratio must be >= 1.0, "
            f"got {mbal_ratio!r}."
        )


def _pm_bal_args(
    pm_bal: tuple[float, float, float, float] | None,
) -> list[float | str]:
    if pm_bal is None:
        return []
    return [
        "-pmBal",
        float(pm_bal[0]),
        float(pm_bal[1]),
        float(pm_bal[2]),
        float(pm_bal[3]),
    ]
