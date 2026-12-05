"""``ASDConcrete3D -implexReport`` vs. the bound build.

``-implexReport explicit`` makes ASDConcrete3D under ``-implex`` report the
explicit (equilibrated) stress after commit instead of the implicit-corrected
one, so reactions and recorders sum to the applied loads. It was added
on jaabell/OpenSees and merged into its ``ladruño`` integration branch at
``88624901a`` (2026-12-04).

The ASDConcrete3D option loop has no catch-all ``else``: a build without the
flag skips ``-implexReport explicit`` and reports the implicit stress, with
no error and no warning. The result is a wrong reading of the model.

This leaf module (no apeGmsh imports) is shared by the live emitter, which
refuses the flag, and the Tcl / openseespy emitters, which warn.
:mod:`apeGmsh.opensees.material.nd` re-exports the public names.
"""
from __future__ import annotations

import warnings

__all__ = [
    "ASD_IMPLEX_REPORT_MIN_BUILD",
    "ASDImplexReportBuildWarning",
    "implex_report_flag",
    "implex_report_live_refusal",
    "warn_implex_report_deck",
]

#: First jaabell/OpenSees ``ladruño`` commit that parses ``-implexReport``.
#: A bound module cannot show it descends from this commit: that line has no
#: ``ladrunoBuild()``, and nmorabowen/OpenSees ``ladruno`` builds carry a
#: stamp but not the flag. So the live route always refuses it; identify a
#: build by its banner (``3.8.0 64-Bit (<sha>)``) and run a deck.
ASD_IMPLEX_REPORT_MIN_BUILD = "88624901a"

_FLAG = "-implexReport"


class ASDImplexReportBuildWarning(UserWarning):
    """A Tcl / openseespy deck carries ``ASDConcrete3D -implexReport``.

    Only a build that carries the flag reads it. Every other build silently
    skips it and reports the implicit-corrected stress.
    """


def implex_report_flag(mat_type: str, params: "tuple[object, ...]") -> bool:
    """Whether an ``nDMaterial`` line is an ASDConcrete3D with ``-implexReport``."""
    return mat_type == "ASDConcrete3D" and any(
        isinstance(p, str) and p == _FLAG for p in params
    )


def _floor_text() -> str:
    return (
        f"only jaabell/OpenSees ladruño builds at or after "
        f"{ASD_IMPLEX_REPORT_MIN_BUILD} (ASD_IMPLEX_REPORT_MIN_BUILD) carry it"
    )


def warn_implex_report_deck(
    mat_type: str, params: "tuple[object, ...]",
) -> None:
    """Warn when a deck line carries the flag (Tcl / openseespy emitters)."""
    if not implex_report_flag(mat_type, params):
        return
    warnings.warn(
        f"nDMaterial ASDConcrete3D emits {_FLAG}: {_floor_text()}. A build "
        f"without it silently skips the flag and reports the implicit-"
        f"corrected stress, so reactions and recorders after commit do not "
        f"sum to the applied loads. Run this deck only on a build that "
        f"carries it (check the OpenSees banner's commit).",
        ASDImplexReportBuildWarning,
        stacklevel=3,
    )


def implex_report_live_refusal(
    mat_type: str, params: "tuple[object, ...]", build: str | None,
) -> str | None:
    """The live route's refusal message, or ``None`` when the line may run.

    ``build`` is the bound backend's ``ladrunoBuild()`` stamp (``None`` when
    the backend has no such command). No stamp proves the floor (see
    :data:`ASD_IMPLEX_REPORT_MIN_BUILD`), so the flag is always refused.
    """
    if not implex_report_flag(mat_type, params):
        return None
    return (
        f"nDMaterial ASDConcrete3D with {_FLAG} refused on the live route: "
        f"{_floor_text()}, and the bound build (ladrunoBuild() = {build!r}) "
        f"cannot be shown to carry it. A build without it does not error: it "
        f"silently skips the flag and reports the implicit-corrected stress. "
        f"Drop implex_report, or emit the deck with ops.tcl(...) / "
        f"ops.py(...) and run it on a build that carries it."
    )
