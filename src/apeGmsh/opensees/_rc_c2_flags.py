"""``LadrunoRCConcrete`` / ``LadrunoRCFiniteStrain`` options vs. the bound build.

Some options of these two materials exist only from a given build of the
fork's ``ladruno`` branch on. An engine that lacks one fails in one of two
ways. From fork PR #923 (``8572e8118``, 2026-10-05) on, its parser refuses the
option by name. Before that it discarded the option without an error and ran
another material.

:data:`_FLOORS` names the first build of each such option. This leaf module
(no apeGmsh imports at run time) is shared by the live emitter, which refuses
a build that lacks an option, and the Tcl / openseespy emitters, which cannot
see the engine and warn. :mod:`apeGmsh.opensees.material.nd` re-exports the
public names beside its other build floors.

Before fork PR #877 merged, no ``ladruno`` build carried ``-betaC`` /
``-crackedNu`` (the "C2" options this file is named after): they were written
against fork PR #873, which was closed unmerged.
"""
from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from ._target import BackendInfo

__all__ = [
    "LADRUNO_RC_C2_MIN_BUILD",
    "LADRUNO_RC_CRACK_GATE_MIN_BUILD",
    "LADRUNO_RC_CRACK_SHEAR_MIN_BUILD",
    "LADRUNO_RC_DUAL_TANGENT_MIN_BUILD",
    "LadrunoRCBuildWarning",
    "rc_gated_flags",
    "rc_live_refusal",
    "warn_rc_deck",
]

#: Minimum fork build (``ops.ladrunoBuild()``) that parses ``-betaC`` and
#: ``-crackedNu``. ``-tensStiff vc`` without ``-tensStiffC`` takes 200 from
#: this build on and 500 on an older one.
LADRUNO_RC_C2_MIN_BUILD = "0175755f9"

#: Minimum fork build that parses ``-crackGate``.
LADRUNO_RC_CRACK_GATE_MIN_BUILD = "dcfc0567d"

#: Minimum fork build that parses ``-dualTangent``.
LADRUNO_RC_DUAL_TANGENT_MIN_BUILD = "dc4ec9e38"

#: Minimum fork build that parses ``-crackShearLaw`` (``LadrunoRCConcrete``
#: only).
LADRUNO_RC_CRACK_SHEAR_MIN_BUILD = "0f7a8b58a"


class _Floor(NamedTuple):
    """Where one option starts, and the apeGmsh keyword that emits it."""

    keyword: str
    min_build: str
    fork_pr: int


_FLOORS: dict[str, _Floor] = {
    "-betaC": _Floor("beta_c", LADRUNO_RC_C2_MIN_BUILD, 877),
    "-crackedNu": _Floor("cracked_nu", LADRUNO_RC_C2_MIN_BUILD, 877),
    "-crackGate": _Floor("crack_gate", LADRUNO_RC_CRACK_GATE_MIN_BUILD, 1132),
    "-dualTangent": _Floor(
        "tangent='dual'", LADRUNO_RC_DUAL_TANGENT_MIN_BUILD, 1181),
    "-crackShearLaw": _Floor(
        "crack_shear_law", LADRUNO_RC_CRACK_SHEAR_MIN_BUILD, 1463),
}

_RC_MATERIALS = frozenset({"LadrunoRCConcrete", "LadrunoRCFiniteStrain"})


class LadrunoRCBuildWarning(UserWarning):
    """An option with a build floor goes to an engine that is not known to have it.

    A Tcl / openseespy deck does not know which engine will run it. An engine
    older than the floor refuses the option, or, before fork PR #923, discards
    it without an error and runs another material.
    """


def rc_gated_flags(
    mat_type: str, params: "tuple[object, ...]",
) -> tuple[str, ...]:
    """The options with a build floor among ``params`` of an ``nDMaterial`` line."""
    if mat_type not in _RC_MATERIALS:
        return ()
    return tuple(
        f for f in _FLOORS
        if any(isinstance(p, str) and p == f for p in params)
    )


def _floor_text(flags: tuple[str, ...]) -> str:
    return ", ".join(
        f"{f} needs fork build {_FLOORS[f].min_build} or later "
        f"(fork PR #{_FLOORS[f].fork_pr})"
        for f in flags
    )


def warn_rc_deck(mat_type: str, params: "tuple[object, ...]") -> None:
    """Warn that a line carries a gated option and the engine is not known to.

    Tcl / openseespy emitters, and the live one on a build whose option list
    is unknown.
    """
    flags = rc_gated_flags(mat_type, params)
    if not flags:
        return
    warnings.warn(
        f"nDMaterial {mat_type} emits {' '.join(flags)}: "
        f"{_floor_text(flags)}. An older engine refuses the option, or, "
        f"before fork PR #923 (2026-10-05), discards it without an error and "
        f"runs another material. Check ladrunoBuild() of the engine that runs "
        f"it.",
        LadrunoRCBuildWarning,
        stacklevel=3,
    )


def rc_live_refusal(
    mat_type: str,
    params: "tuple[object, ...]",
    info: "BackendInfo",
    *,
    has_schema: bool,
) -> str | None:
    """The live route's refusal message, or ``None`` when the line may run.

    ``info`` describes the bound engine, and ``has_schema`` says whether it
    has the ``ladrunoSchema`` command, which lists the options it parses. The
    list is believed. An engine without the command is refused: the command
    (fork PR #972) is older than every floor here, so no such engine carries a
    gated option. A list in a schema version that this apeGmsh does not read
    decides nothing; the live emitter then warns as the deck emitters do.
    """
    missing = tuple(
        f for f in rc_gated_flags(mat_type, params)
        if not has_schema or info.supports_option(mat_type, f) is False
    )
    if not missing:
        return None
    keywords = ", ".join(_FLOORS[f].keyword for f in missing)
    return (
        f"nDMaterial {mat_type} with {' '.join(missing)} refused on the live "
        f"route: {_floor_text(missing)}, and the bound engine "
        f"(ladrunoBuild() = {info.build!r}) does not carry it. An engine "
        f"before fork PR #923 would discard the option without an error and "
        f"run another material. Use a newer build, drop {keywords}, or emit "
        f"the deck with ops.tcl(...) / ops.py(...) and run it on a build that "
        f"carries it."
    )
