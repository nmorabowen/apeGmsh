"""Refuse a ``consistent_tan`` contact that would solve on a symmetric SOE.

``g.constraints.contact(..., consistent_tan=True)`` emits ``-consistanttan``
and ``edge_consistent_tan=True`` emits ``-edgeConsistentTan``: both select
the fork's non-symmetric consistent friction tangent (``ContactDef``'s own
docstring: "REQUIRES a non-symmetric solver"). A half-storage solver reads
only the ``col >= row`` half of each element matrix, drops the off-diagonal
coupling at assembly, and returns a plausible but WRONG solve with rc 0 —
nothing checked this before #1273. Fail-LOUD, like the u-p gate: the answer
is not "less accurate", it is a different system.

Scope mirrors :func:`~apeGmsh.opensees._internal.build.validators.solver.validate_ladruno_up_solver`
exactly: a DECLARED symmetric system is wrong whether or not this emit
solves; the MISSING-system branch (OpenSees' no-``system`` default is
ProfileSPD) is gated on ``enforce`` and skipped for a partitioned deck,
which rides the ADR-0027 INV-5 general auto-emit. Per the #1273
recommendation, a missing ``system`` counts as a violation.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .build.validators.solver import (
    _GENERAL_SOLVER_MSG,
    _UNSYMMETRIC_SAFE_SYSTEMS,
)
from .build.errors import BridgeError
from .build.contacts import contact_records

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from apeGmsh.mesh.FEMData import FEMData

__all__ = ["refuse_symmetric_system", "validate_consistent_tan_solver"]

#: The systems whose symmetry is a constructor option: judged by the
#: configured ``matrix_type``, not the class name.
_CONFIGURABLE_SYMMETRY: frozenset[str] = frozenset({"Pardiso", "Mumps"})

#: The spelled-out unsymmetric options the refusal names.
_UNSYMMETRIC_OPTIONS = (
    'ops.system.UmfPack(), ops.system.SparseGeneral(), '
    'ops.system.FullGeneral(), ops.system.BandGeneral(), '
    'ops.system.Pardiso(matrix_type="unsymmetric") or '
    'ops.system.Mumps(matrix_type="unsymmetric")'
)


def _offenders(fem: "FEMData") -> list[str]:
    """``contact 'name' (flag)`` for every contact asking for a consistent tangent."""
    out: list[str] = []
    for i, rec in enumerate(contact_records(fem, "contact")):
        name = rec.name if getattr(rec, "name", None) else f"#{i}"
        flags = [
            flag for flag in ("consistent_tan", "edge_consistent_tan")
            if getattr(rec, flag, False)
        ]
        if flags:
            out.append(f"contact {name!r} ({', '.join(flags)})")
    return out


def validate_consistent_tan_solver(
    fem: "FEMData",
    *,
    enforce: bool,
    staged: bool,
    partitioned: bool,
    flat_systems: "Sequence[Any]",
    stage_systems: "Sequence[tuple[str, Any | None]]",
) -> None:
    """Raise :class:`BridgeError` when a ``consistent_tan`` /
    ``edge_consistent_tan`` contact would be solved on a symmetric or
    diagonal linear system (#1273).

    Allowed: :data:`_UNSYMMETRIC_SAFE_SYSTEMS`, with ``Pardiso`` / ``Mumps``
    only in their default ``matrix_type="unsymmetric"`` mode. The error names
    the allowed solvers. A FEM with no such contact returns silently.
    """
    offenders = _offenders(fem)
    if not offenders:
        return
    who = ", ".join(offenders)

    def _why(token: str, where: str, detail: str) -> str:
        return (
            f"{who} with system {token} ({where}): {detail} The consistent "
            f"friction tangent (-consistanttan / -edgeConsistentTan) is "
            f"UNSYMMETRIC, so the solve would use only half of it and "
            f"converge to a plausible but WRONG answer with rc 0 (#1273). "
            f"Declare a general solver: {_GENERAL_SOLVER_MSG} — i.e. "
            f"{_UNSYMMETRIC_OPTIONS} — or drop consistent_tan (the default "
            f"symmetric tangent is correct on any solver)."
        )

    refuse_symmetric_system(
        _why, enforce=enforce, staged=staged, partitioned=partitioned,
        flat_systems=flat_systems, stage_systems=stage_systems)


def refuse_symmetric_system(
    why: "Callable[[str, str, str], str]",
    *,
    enforce: bool,
    staged: bool,
    partitioned: bool,
    flat_systems: "Sequence[Any]",
    stage_systems: "Sequence[tuple[str, Any | None]]",
) -> None:
    """Raise :class:`BridgeError` when the model would solve on a system that
    stores half the matrix. ``why(token, where, detail)`` words the refusal."""
    def _check(system: Any, where: str) -> None:
        token = type(system).__name__
        if token not in _UNSYMMETRIC_SAFE_SYSTEMS:
            raise BridgeError(why(
                repr(token), where, f"{token} does not store the full matrix.",
            ))
        if token not in _CONFIGURABLE_SYMMETRY:
            return
        # Pardiso / Mumps are judged by their CONFIGURED symmetry (fork
        # ADR-75 P1d): only matrix_type="unsymmetric" passes. The read
        # fails closed: a system of these classes with no readable
        # matrix_type is refused, never assumed unsymmetric.
        mtype = getattr(system, "matrix_type", None)
        if mtype is None:
            raise BridgeError(why(
                f"{token}(matrix_type=<unreadable>)", where,
                f"{token} carries no readable matrix_type, so its configured "
                f"symmetry is unknown and the gate refuses rather than "
                f"assume it is unsymmetric.",
            ))
        if mtype != "unsymmetric":
            raise BridgeError(why(
                f"{token}(matrix_type={mtype!r})", where,
                f"matrix_type={mtype!r} stores only the upper triangle.",
            ))

    if staged:
        for name, system in stage_systems:
            if system is not None:
                _check(system, f"stage {name}")
        if enforce:
            for name, system in stage_systems:
                if system is None:
                    raise BridgeError(why(
                        "'ProfileSPD'", f"stage {name}, undeclared",
                        "the stage analyzes with no linear system, so it "
                        "runs on the OpenSees ProfileSPD default after the "
                        "prior stage's wipeAnalysis.",
                    ))
        return

    # Flat: the last-declared system is the effective one at analyze time.
    if flat_systems:
        _check(flat_systems[-1], "global")
        return
    if not enforce or partitioned:
        # Never solves (archival / eigen-only / model-only), or rides the
        # ADR-0027 INV-5 general auto-emit.
        return
    raise BridgeError(why(
        "'ProfileSPD'", "undeclared",
        "no linear system is declared, so the deck runs on the OpenSees "
        "no-`system` default, ProfileSPD.",
    ))
