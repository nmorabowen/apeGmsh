"""
LiveOpsEmitter — drives openseespy in-process for live execution.

The only emitter that imports :mod:`openseespy.opensees`. Each
Protocol method is a thin wrapper around the matching ``ops.X(...)``
call.

The Tcl-block ``section_open`` / ``section_close`` and ``pattern_open``
/ ``pattern_close`` pairs map to ``ops.section(...)`` / ``ops.pattern(...)``
because openseespy itself maintains the implicit current-section /
current-pattern state — ``section_close`` / ``pattern_close`` are
no-ops here (the next non-fiber/patch/layer or non-load/sp/eleLoad
call ends the implicit scope).

This is the only place ``import openseespy.opensees`` may appear in
apeGmsh (charter P2; the ``openseespy-import`` quirk rule holds it).
Code elsewhere that talks to the same domain calls :func:`get_ops`.
"""
from __future__ import annotations

import io
import math
import os
import re
import sys
import tempfile
import warnings
from contextlib import ExitStack, contextmanager
from typing import (
    TYPE_CHECKING, Any, Callable, Iterator, Literal, NamedTuple, Sequence,
    cast,
)

import numpy as np

from .._internal.analyze_rc import check_analyze_rc
from .._internal.build.errors import BridgeError
from .._internal.build.stage_emit import (
    ASDSHELL_PDELTA_MESSAGE,
    BEAM3D_PARTIAL_LOAD_GUARD,
    BEAM3D_PARTIAL_LOAD_MESSAGE,
    FORCE_BEAM_PARTIAL_LOAD_GUARD,
    FORCE_BEAM_PARTIAL_LOAD_MESSAGE,
    LADRUNO_NODE_REGION_GUARD,
    MD_STATIC_RESET_GUARD,
    MEMBRANE_WP208_MESSAGE,
    Beam3dPartialLoadTargets,
    StageFlagResetWatch,
    SweptMaterialReach,
    engine_has_capability,
    fork_build_has_beam3d_partial_load,
    fork_build_has_force_beam_partial_load,
    stock_version_has_force_beam_partial_load,
    fork_build_has_c83,
    fork_build_has_membrane_wp208,
    is_asdshell_p_delta,
    is_membrane_wp208,
)
from .._internal.build.stage_validate import StageZeroLedger
from .._rc_c2_flags import rc_gated_flags, rc_live_refusal, warn_rc_deck
from .._target import BackendInfo, backend_info_of
from .base import DroppedAxisGuard, StrategySpec, command_row, plain_scalar
from .caps import CHAIN_ATTRS, TargetCaps, is_fork_chain

if TYPE_CHECKING:
    from .._internal.aem_file import AEMFile
    from types import ModuleType


__all__ = [
    "LiveOpsEmitter", "get_backend_build", "get_backend_info",
    "domain_epoch", "get_backend_name", "get_ops",
]


#: Raised by :meth:`LiveOpsEmitter.augment` on a stock (non-fork) build.
#: ``ladrunoBeginAugment`` / ``ladrunoEndAugment`` and the coupling's
#: ``constraintViolation`` response are fork-only (ADR-41 / PR #839).
_AUGMENT_FORK_REQUIRED = (
    "ops.augment(...) requires the Ladruno fork build of OpenSees — the "
    "held-load augmentation sweep (ladrunoBeginAugment / ladrunoEndAugment) "
    "and the LadrunoKinematicCoupling 'constraintViolation' response are "
    r"fork-only. Point APEGMSH_OPENSEES_BIN at the fork's dist\bin."
)

#: Raised by :meth:`LiveOpsEmitter.profiler` when the live openseespy build
#: lacks the fork-only ``profiler`` command (i.e. stock openseespy). Deck
#: emission still works on any build — only running the profiled deck needs
#: the Ladruno fork.
_PROFILER_FORK_REQUIRED = (
    "ops.profiler / analyze(profile=...) requires the Ladruno fork build of "
    "OpenSees (the 'profiler' command is fork-only). Deck emission via "
    "ops.tcl(...) / ops.py(...) works on any build; only running the profiled "
    "deck needs the fork. The Tcl deck (ops.tcl(run=True)) is the recommended "
    "profiled path."
)

#: Raised by the modal-response methods (ADR 0075 / fork ADR 44) when the
#: bound openseespy build predates the LadrunoModalResponse family. The
#: ``modalResponseHistory`` attribute is the build probe for the WHOLE
#: family — the upstream ``responseSpectrumAnalysis`` symbol exists on any
#: build but its parser silently ignores unknown flags, so an ungated
#: ``-combine`` on a pre-ADR-44 build would commit per-mode displacements
#: with no combination and report nothing.
_MODAL_RESPONSE_FORK_REQUIRED = (
    "the modal-response commands (modalResponseHistory / "
    "responseSpectrumAnalysis -combine / frequencyResponse / "
    "steadyStateDynamics / randomResponse) require a Ladruno fork build "
    "with the ADR-44 modal family (fork PRs #537+). The bound openseespy "
    "build does not expose 'modalResponseHistory'. Deck emission via "
    "ops.tcl(...) / ops.py(...) works on any build; only the live run "
    "needs the fork."
)

#: Raised by :meth:`LiveOpsEmitter.complex_eigen` when the bound openseespy
#: build predates the fork's complex/state-space modal analysis (fork ADR 46,
#: ``complexEigen``).
_COMPLEX_EIGEN_FORK_REQUIRED = (
    "ops.complexEigen requires a Ladruno fork build with the ADR-46 "
    "complex-modal analysis (fork PRs #506+). The bound openseespy build "
    "does not expose 'complexEigen'."
)

#: Raised by :meth:`LiveOpsEmitter.contact_surface` / :meth:`contact` when the
#: live build lacks the fork-only ``contactSurface`` / ``contact`` commands
#: (i.e. stock openseespy). Deck emission (ops.tcl/ops.py) works on any build;
#: only running the contact model in-process needs the Ladruno fork.
_CONTACT_FORK_REQUIRED = (
    "ops.contactSurface / ops.contact require the Ladruno fork build of "
    "OpenSees (the contact subsystem is fork-only). Deck emission via "
    "ops.tcl(...) / ops.py(...) works on any build; only running the contact "
    "model in-process needs the fork."
)

#: Raised by :meth:`LiveOpsEmitter.ladruno_projection_tie_force` when the live
#: build lacks the fork-only ``ladrunoProjectionTieForce`` query (i.e. stock
#: openseespy). The query also requires the active constraint handler to be
#: ``LadrunoProjection`` — the fork command itself fail-louds in that case.
_TIE_FORCE_FORK_REQUIRED = (
    "ops.ladrunoProjectionTieForce requires the Ladruno fork build of OpenSees "
    "(fork-only, ADR-30 P3). The active constraint handler must also be "
    "LadrunoProjection (the equation-tie route, enforce='equation'). Deck "
    "emission via ops.tcl(...) / ops.py(...) works on any build; only the live "
    "query needs the fork."
)

#: Raised by the :class:`LiveOpsEmitter` contact-query wrappers when the live
#: build lacks the fork-only ``ladrunoContactForce`` / ``ladrunoContactInfo`` /
#: ``ladrunoMortarPenetration`` / ``ladrunoMortarTieResidual`` commands (i.e.
#: stock openseespy). Deck emission works on any build; only the live query
#: needs the fork.
_CONTACT_QUERY_FORK_REQUIRED = (
    "the contact queries (ladrunoContactForce / ladrunoContactInfo / "
    "ladrunoMortarPenetration / ladrunoMortarTieResidual) require the Ladruno "
    "fork build of OpenSees — the whole contact subsystem is fork-only. Deck "
    "emission via ops.tcl(...) / ops.py(...) works on any build; only the live "
    "query needs the fork."
)


class ContactInfo(NamedTuple):
    """The fork's ``ladrunoContactInfo`` counters, named.

    Use :attr:`total_contacts` — **not** ``n_contacts`` — to decide whether a
    contact engine exists. The two counters are disjoint lanes, not a total
    and a subset: measured on fork ``b17e8bd82``, a pure-mortar model reports
    ``n_contacts=0, n_mortar_contacts=1``. Reading ``n_contacts == 0`` as "no
    engine" therefore misclassifies every mortar-only model.
    """

    #: ``contact`` interactions on the **NTS** lane. Zero on a mortar-only
    #: model, which is why this alone cannot tell you the engine is absent.
    n_contacts: int
    #: Committed contact states so far (one per committed step).
    n_commits: int
    #: Reverted contact states so far.
    n_reverts: int
    #: ``contact`` interactions on the **mortar** lane. Disjoint from
    #: :attr:`n_contacts`, not a subset of it.
    n_mortar_contacts: int

    @property
    def total_contacts(self) -> int:
        """Contacts across both lanes — ``0`` iff there is no contact engine.

        This is the disambiguator for the ``0.0`` every other contact query
        returns for both "nothing happening here" and "no engine at all".
        """
        return self.n_contacts + self.n_mortar_contacts


#: Element types that exist only in the Ladruno fork build (private ≥33000
#: class-tag band). Emitting their ``element …`` line works on any build;
#: the fork is required only to *run* the deck in-process — gated in
#: :meth:`LiveOpsEmitter.element` below.
_FORK_ONLY_ELEMENTS = frozenset(
    {"BezierTri6", "BezierTet10", "LadrunoEmbeddedRebar",
     "LadrunoBrick", "LadrunoBrick20", "LadrunoLST",
     "LadrunoQuad", "LadrunoCST", "LadrunoUP",
     "LadrunoKinematicCoupling", "LadrunoDistributingCoupling",
     "LadrunoEmbeddedNode", "LadrunoRigidBody",
     "LadrunoDispBeamColumn", "LadrunoForceBeamColumn", "LadrunoIMKBeam",
     "LadrunoMembrane", "LadrunoAEMInterface2D"})

#: The fork-only integrator *members* (bridge class names), the inventory
#: the capability map (``docs/concepts/backend-capabilities.md``) and the
#: warrant rows read. The gate does not read it: it reads
#: :data:`~apeGmsh.opensees.emitter.caps.FORK_CHAIN`, the emitted types,
#: which also hold each SMS member's ``...Consistent`` token, and
#: ``tests/opensees/h5/test_h5_solve_stamp.py`` pins the two together.
#: Unlike the element gate, an integrator cannot be verified after the
#: fact: openseespy's ``integrator`` does NOT raise on an unknown type, so
#: an ungated ``integrator ExplicitBathe`` on stock is silently accepted
#: and the analysis then steps with its default integrator — a wrong
#: answer with no diagnostic. Gated up front against the resolved build in
#: :meth:`LiveOpsEmitter.integrator` below.
_FORK_ONLY_INTEGRATORS = frozenset(
    {"ExplicitBathe", "ExplicitBatheLNVD", "CentralDifferenceLadruno",
     "LadrunoArcLength", "LadrunoDynamicRelaxation", "LadrunoIndirectControl",
     "LadrunoLoadControl", "LadrunoHHT", "LadrunoGeneralizedAlpha",
     "CentralDifferenceSMS", "ExplicitBatheSMS", "ExplicitBatheLNVDSMS"})


class EngineOutput:
    """What the engine printed inside :func:`captured_engine_output`.

    ``readable`` is False when this process could not redirect its streams
    (no fd 1/2, as under ``pythonw``): the text is then empty, which is no
    evidence of anything.
    """

    def __init__(self) -> None:
        self.out = ""
        self.err = ""
        self.readable = False

    @property
    def text(self) -> str:
        return f"{self.out}\n{self.err}"


def _dup_std_fds(streams: "tuple[Any, Any]") -> "tuple[int, int] | None":
    """Flush ``streams`` and duplicate fds 1 and 2; ``None`` when this
    process has no usable standard descriptors."""
    try:
        for stream in streams:
            if stream is not None:
                stream.flush()
        fd_out = os.dup(1)
    except (OSError, ValueError):
        return None
    try:
        return fd_out, os.dup(2)
    except OSError:
        os.close(fd_out)
        return None


@contextmanager
def captured_engine_output(*, echo: bool) -> Iterator[EngineOutput]:
    """Collect what the engine prints, through ``sys.stdout`` /
    ``sys.stderr`` and through file descriptors 1 and 2 (the C streams the
    OpenSees ``opserr`` reaches). With ``echo``, the text is written back to
    the original streams on exit, so the user still sees it. A stream this
    process cannot see (a ``.pyd`` with its own C runtime) reads as nothing.
    """
    got = EngineOutput()
    saved = sys.stdout, sys.stderr
    fds = _dup_std_fds(saved)
    if fds is None:
        yield got
        return
    py_out, py_err = io.StringIO(), io.StringIO()
    files = ExitStack()
    no_temp_file = False
    try:
        f_out = files.enter_context(tempfile.TemporaryFile())
        f_err = files.enter_context(tempfile.TemporaryFile())
    except OSError:
        no_temp_file = True
    if no_temp_file:
        # No temp file to capture into: run uncaptured (unreadable), so the
        # caller judges the engine call itself, not this failure. Yielded
        # outside the ``except`` so an engine error does not chain to it.
        files.close()
        os.close(fds[0])
        os.close(fds[1])
        yield got
        return
    with files:
        os.dup2(f_out.fileno(), 1)
        os.dup2(f_err.fileno(), 2)
        sys.stdout, sys.stderr = py_out, py_err
        try:
            yield got
        finally:
            sys.stdout, sys.stderr = saved
            os.dup2(fds[0], 1)
            os.dup2(fds[1], 2)
            os.close(fds[0])
            os.close(fds[1])
            f_out.seek(0)
            f_err.seek(0)
            got.out = f_out.read().decode("utf-8", errors="replace") + py_out.getvalue()
            got.err = f_err.read().decode("utf-8", errors="replace") + py_err.getvalue()
            got.readable = True
            if echo:
                for stream, text in ((sys.stdout, got.out), (sys.stderr, got.err)):
                    if text and stream is not None:
                        stream.write(text)
                        stream.flush()


#: The line a Ladruno build prints when it knows a class but not one of its
#: options. At FORK_PIN ladruno-v20261103 (6050d78e1), with ``<x>`` the
#: option and ``<t>`` the element tag:
#:
#: * ``WARNING LadrunoIMKBeam -- unknown option '<x>'`` (``(2D)`` in 2-D),
#:   ``WARNING LadrunoDispBeamColumn2d: unknown option '<x>'`` (also ``3d``,
#:   and ``LadrunoForceBeamColumn2d`` / ``3d``), ``WARNING element
#:   LadrunoMembrane <t>: unknown option '<x>'``, ``WARNING
#:   LadrunoKinematicCoupling: unknown option '<x>'`` (and
#:   ``LadrunoDistributingCoupling``, ``LadrunoEmbeddedNode``,
#:   ``LadrunoEmbeddedRebar``, ``LadrunoRigidBody``) and ``ERROR LadrunoUP
#:   <t> -- unknown flag '<x>' (unknown flags are fatal ...)``: the call
#:   fails;
#: * ``WARNING unknown option '<x>' for BezierTri6 <t>`` (and
#:   ``BezierTet10``, ``LadrunoBrick``, ``LadrunoBrick20``) and ``WARNING
#:   LadrunoQuad -- ignoring unknown option <x>`` (unquoted; also
#:   ``LadrunoCST``, ``LadrunoLST``): the build **creates the element
#:   without the option**, so the gate reads the output on success
#:   too.
#: The unquoted form runs to the end of the line: a number where the parser
#: reads a string prints as ``ignoring unknown option Invalid String Input!``
#: (seen on a fork build for a stray ``0.2``).
_UNKNOWN_OPTION = re.compile(
    r"unknown (?:option|flag) '([^']+)'|ignoring unknown option (.+?)\s*$")

#: The line a Ladruno build prints when it knows an option but not the value
#: given to it; the call fails. At FORK_PIN: ``WARNING unknown -formulation
#: '<v>' for LadrunoBrick <t> (...)`` (also ``-hourglass``, ``-geom``;
#: ``LadrunoBrick20``; ``-fbar`` / ``-geom`` for ``BezierTet10``),
#: ``WARNING LadrunoQuad -- unknown -formulation <v>`` (unquoted; also
#: ``-type`` / ``-geom``, and ``LadrunoCST`` / ``LadrunoLST``), ``WARNING
#: LadrunoKinematicCoupling: unknown -enforce '<v>' (...)`` (also
#: ``-alUpdate``; ``-enforce`` for the other coupling and embedded
#: classes), ``ERROR LadrunoUP <t> -- unknown -formulation '<v>' (...)``
#: (also ``-pOrder`` / ``-geom``), ``WARNING element LadrunoMembrane <t>:
#: unknown -method '<v>' (...)``, and ``WARNING LadrunoForceBeamColumn3d:
#: unknown -Integration type '<v>'`` (``invalid ... type`` in 2-D). An
#: ``invalid -<opt> ...`` line without ``type`` is a malformed number, not a
#: rejected value, and is not read.
_UNKNOWN_VALUE = re.compile(
    r"\b(?:unknown (-\w+)(?: type)?|invalid (-\w+) type) "
    r"(?:'([^']*)'|([^\s']+))")


#: The word a Ladruno build prints when it parsed a known option and then
#: dropped it, because it does not apply with the other options given. At
#: FORK_PIN: ``WARNING LadrunoBrick <t>: -damp is only supported with
#: -formulation std|bbar; ignoring the damping object ...``
#: (``OPS_LadrunoBrick.cpp:272``, and ``-bulkViscosity`` at ``:286`` /
#: ``:293``), ``WARNING LadrunoQuad <t> -- -bulkViscosity is not applied with
#: -geom finite; ignoring it`` (also ``LadrunoCST`` / ``LadrunoLST``), the
#: negative ``-bulkViscosity`` clamp ``...; ignoring (b1=0)``, ``WARNING
#: BezierTri6 <t> - '-bbar' is not valid for PlaneStress ...; ignoring
#: -bbar``, ``WARNING LadrunoKinematicCoupling: -bipenalty ignored with
#: -enforce al ...`` (and the other coupling and embedded classes), and
#: ``-alUpdate has no effect without -enforce al ...; ignored``. The element
#: is built without the option. The option named is the line's first flag.
_IGNORED = re.compile(r"\bignor(?:e|ed|es|ing)\b")
_FLAG = re.compile(r"(?<![\w-])(-[A-Za-z]\w*)")

_RejectionKind = Literal["unknown", "value", "ignored"]


class _Rejection(NamedTuple):
    """What a build printed about one of ``ele_type``'s options: the
    ``option``, the rejected ``value`` (``None`` unless ``kind`` is
    ``"value"``), the printed ``line``, and the ``kind``: an option the
    build does not know, a value it does not know, or a known option it
    ignored."""

    option: str
    value: "str | None"
    line: str
    kind: _RejectionKind


def _class_lines(ele_type: str, text: str) -> "Iterator[str]":
    """The lines of ``text`` that name ``ele_type``. The class may print its
    name with a ``2d`` / ``3d`` suffix (``LadrunoDispBeamColumn2d``); any
    other suffix is another class."""
    name = re.compile(rf"\b{re.escape(ele_type)}(?:2d|3d)?\b")
    for line in text.splitlines():
        if name.search(line):
            yield line.strip()


def _rejected_option(ele_type: str, text: str) -> "_Rejection | None":
    """The first line in which the build says ``ele_type`` rejects an option
    or an option's value; ``None`` otherwise (no such line, or nothing
    readable)."""
    for line in _class_lines(ele_type, text):
        m = _UNKNOWN_OPTION.search(line)
        if m:
            return _Rejection(m.group(1) or m.group(2), None, line, "unknown")
        v = _UNKNOWN_VALUE.search(line)
        if v:
            return _Rejection(v.group(1) or v.group(2),
                              v.group(3) if v.group(3) is not None else v.group(4),
                              line, "value")
    return None


def _ignored_option(ele_type: str, text: str) -> "_Rejection | None":
    """The first line in which the build says it ignored one of
    ``ele_type``'s options (:data:`_IGNORED`); ``None`` otherwise. Read only
    when the call succeeded."""
    for line in _class_lines(ele_type, text):
        if _IGNORED.search(line):
            flag = _FLAG.search(line)
            if flag:
                return _Rejection(flag.group(1), None, line, "ignored")
    return None


def _fork_signature(
    ele_type: str, args: "tuple[int | float | str, ...]",
) -> str:
    """The fork gate's verification key: the shape of the call, the type
    name followed by every argument in place, a string as itself, a
    negative number as ``-#`` and any other value as ``#``
    (``"LadrunoQuad # # # # # -thick #"``).

    A build can know a class but reject, or build without, one of its
    options, and whether it does depends on more than the flags: a stray
    positional token (a stock-style thickness ``0.2``, ``"PlaneStress"``)
    or a flag's string value (``-enforce al`` against ``penalty``) changes
    what the parser prints. So a call is verified only by an earlier call
    of the same shape. A number's sign is part of the shape, because a
    parser may clamp a negative value and say so (``-bulkViscosity b1 < 0;
    ignoring (b1=0)``); its magnitude is not, so a mesh of one element kind
    is read once.
    """
    return " ".join([ele_type, *(_shape_token(a) for a in args)])


def _shape_token(arg: object) -> str:
    """One argument's place in :func:`_fork_signature`."""
    if isinstance(arg, str):
        return arg
    try:
        negative = float(arg) < 0  # type: ignore[arg-type]
    except (TypeError, ValueError):  # not a number: shaped like one anyway
        return "#"
    return "-#" if negative else "#"


def _fork_option_rejected(
    ele_type: str, rejected: _Rejection, build: "str | None", *,
    created: bool, removed: "bool | None" = None,
) -> str:
    """The refusal of a rejected or ignored option (or option value) of
    ``ele_type``.

    ``created`` is False when the build failed the call or created no
    element, and True when it went on without the option, which is refused
    too: the model would otherwise run without what the user asked for and
    nothing would say so. ``removed`` says whether that element was then
    taken out of the domain again (``None``: not attempted).
    """
    opt, value, line, kind = rejected
    which = f"Ladruno build {build}" if build else "unstamped build"
    if kind == "ignored":
        head = f"option {opt} was ignored by this build"
        known = f"parsed {opt} for {ele_type} and then dropped it"
        why = ("so the option does not apply with the other options given. "
               "Drop it, or change the options it depends on")
    else:
        if kind == "value":
            head = (f"value {value!r} of option {opt} is not supported by "
                    f"this build")
            known = (f"knows {ele_type} and its {opt} option but rejected "
                     f"{value!r}")
            why = "so the value is newer than this OpenSees build or misspelt"
        else:
            head = f"option {opt} is not supported by this build"
            known = f"knows {ele_type} but rejected {opt!r}"
            why = "so the option is newer than this OpenSees build or misspelt"
        why += (". Run on a Ladruno build that carries it (compare "
                "ops.ladrunoBuild() with the release that added it), or drop "
                "it")
    if created:
        known += (", then created the element WITHOUT it; apeGmsh refuses "
                  "rather than run a model that silently dropped it")
        if removed is True:
            known += " (the element was removed from the domain again)"
        elif removed is False:
            known += (" (the element could NOT be removed and is still in "
                      "the domain: wipe before building again)")
    return (
        f"element {ele_type}: {head}. The live build ({which}) {known} "
        f"(it printed: {line!r}), {why}. Deck emission (ops.tcl(...) / "
        f"ops.py(...)) is unaffected."
    )


def _fork_call_failed(ele_type: str, tag: int) -> str:
    return (
        f"element {ele_type} {tag}: the live build knows {ele_type} (an "
        f"earlier call built one) but failed this call. Its own lines above "
        f"say why; check the arguments against the build's {ele_type} "
        f"command."
    )


def _fork_tag_taken(ele_type: str, tag: int) -> str:
    return (
        f"element {ele_type} {tag}: the live build failed the call and an "
        f"element with tag {tag} is already in the domain, so the tag is "
        f"taken, not the element type unknown. Use a free tag, or wipe the "
        f"domain before building again."
    )


def _fork_element_required(ele_type: str) -> str:
    return (
        f"element {ele_type} requires the Ladruno fork build of OpenSees "
        f"(fork-only, private ≥33000 class-tag band) — the live build "
        f"does not know this element. Meshing and deck emission "
        f"(ops.tcl(...) / ops.py(...)) work on any build; only running the "
        f"deck in-process needs the fork. To run on a stock build, use the "
        f"direct-drive fallback (see bezier_apegmsh_integration.md)."
    )


def _fork_integrator_required(i_type: str) -> str:
    return (
        f"integrator {i_type} requires the Ladruno fork build of OpenSees "
        f"(fork-only) — the live build is stock openseespy, whose "
        f"'integrator' command accepts an unknown type without error and "
        f"leaves the previous integrator in place. Deck emission via "
        f"ops.tcl(...) / ops.py(...) works on any build; only running the "
        f"deck in-process needs the fork. On a stock build use Newmark / "
        f"HHT / CentralDifference / ExplicitDifference instead."
    )


def _fork_chain_message(family: str, c_type: str) -> str:
    """The refusal of fork-only chain type ``c_type`` on a stock build."""
    if family == "constraints" and c_type == "LadrunoProjection":
        return _LADRUNO_PROJECTION_FORK_REQUIRED
    if family == "integrator":
        return _fork_integrator_required(c_type)
    return _fork_chain_required(family, c_type)


#: ADR 0134 D1/D7: the live route's refusal of an MPM model, on every build.
MPM_LIVE_REFUSAL = (
    "the model declares {what} (the Ladruno fork's mpm engine). MPM is "
    "deck-only (ADR 0134 D1, D7): the live route refuses it on every build, "
    "fork or stock. Emit the deck with ops.tcl(path) / ops.py(path), which "
    "seed <deck stem>.particles.h5 beside it, and run it on the fork."
)


def refuse_mpm_before_wipe(bm: Any) -> None:
    """Refuse a model with ``mpm`` declarations before a live emitter wipes
    the domain (ADR 0134 D1: MPM is deck-only)."""
    from .._internal.types import MPM

    found = sorted({type(p).__name__ for p in bm.primitives if isinstance(p, MPM)})
    if found:
        raise RuntimeError(
            "live route: " + MPM_LIVE_REFUSAL.format(
                what="mpm members " + ", ".join(found)))


def refuse_fork_chain_before_wipe(bm: Any) -> None:
    """Refuse a fork-only chain type before a live emitter wipes the domain.

    First, a model with ``mpm`` declarations is refused on every build
    (:func:`refuse_mpm_before_wipe`, ADR 0134 D1): every live route calls
    this gate before the wipe.

    In-process ``apeSees.analyze`` on a stock build (it refuses staged
    models, so the chain is the flat one).  The chain types are read from
    the declared primitives: each chain primitive's own ``_emit`` into a
    recorder, plus the constraint handler the bridge auto-emits, decided by
    the bridge's own method.  No model walk, no domain, no file; measured
    at about 0.5 ms on the emit-cost gate cells.  The backend is resolved
    only when a fork-only type is found, and through the resolver's one
    verdict (:func:`get_backend_info`), so a stock chain never imports
    OpenSees here and a fork build passes.
    """
    refuse_mpm_before_wipe(bm)
    from .._internal.tag_resolution import set_tag_resolver
    from .._internal.types import (
        ConstraintHandler,
        ConvergenceTest,
        Integrator,
        LinearSystem,
        Numberer,
    )
    from .recording import RecordingEmitter

    chain = [p for p in bm.primitives if isinstance(
        p, (ConstraintHandler, Numberer, LinearSystem, ConvergenceTest,
            Integrator))]
    probe = RecordingEmitter()
    set_tag_resolver(probe, lambda p: bm.tag_for[id(p)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for prim in chain:
            prim._emit(probe, bm.tag_for[id(prim)])
        # The one private call: which handler the emit adds (LadrunoContact,
        # LadrunoProjection, ...) is decided only here, so reuse it rather
        # than restate it.
        bm._maybe_auto_emit_constraint_handler(probe, chain)
    fork_only = [
        (name, str(args[0])) for name, args, _kw in probe.calls
        if name in CHAIN_ATTRS and args and is_fork_chain(name, str(args[0]))]
    if fork_only and get_backend_info().kind != "fork":
        family, c_type = fork_only[0]
        raise RuntimeError(
            _fork_chain_message(family, c_type) + _UNSTAMPED_FORK_NOTE)


def _fork_chain_required(family: str, c_type: str) -> str:
    return (
        f"{family} {c_type} requires the Ladruno fork build of OpenSees "
        f"(fork-only, caps.FORK_CHAIN) — the live build is stock "
        f"openseespy, which does not know it. Deck emission via "
        f"ops.tcl(...) / ops.py(...) works on any build; only running the "
        f"deck in-process needs the fork."
    )


#: ``LadrunoLoadControl`` postdates most fork builds (2026-08-04; its
#: ``-tangentPredictor`` 2026-09-04), and a fork build that predates it
#: behaves like stock: ``integrator`` warns and keeps the previous
#: integrator (probed on a 2026-06-25 fork build). The runtime command
#: ``ladrunoLoadControl`` shipped in the same commit as the integrator, so
#: its presence is the build test; ``-tangentPredictor`` is then confirmed
#: by the same command after the integrator is set (an S1-only build
#: prints "unknown option ignored" and runs stock LoadControl).
_LADRUNO_LOAD_CONTROL_REQUIRED = (
    "integrator LadrunoLoadControl requires a Ladruno fork build that "
    "carries it (fork ADR-80, 2026-08-04; -tangentPredictor since "
    "2026-09-04). The live build is a fork without it, whose 'integrator' "
    "command accepts the unknown type and keeps the previous integrator. "
    "Deck emission via ops.tcl(...) / ops.py(...) works on any build; "
    "rebuild the fork to run in-process."
)


#: Raised by :meth:`LiveOpsEmitter.equationConstraint` when the bound build
#: has no ``equationConstraint`` command. Upstream added it on 2025-05-10
#: (OpenSees 3.8.0); openseespy 3.7.1.2, the last wheel pip gives Linux on
#: Python < 3.12, predates it. Where the command exists, stock enforces the
#: rows exactly: on the two-block series column stock and fork agree to nine
#: digits once the plate is not a TenNodeTetrahedron
#: (tests/test_meshable_part_route.py). The "71 % soft on stock" once
#: blamed on the stock tie was 2/7 — one 6x-soft tet10 block in series (see
#: :data:`_TET10_STOCK_DEFECT`).
_EQUATION_CONSTRAINT_MISSING = (
    "enforce='equation' ties and ops.equation_constraint(...) need an "
    "OpenSees build with the equationConstraint command (upstream since "
    "2025-05-10, OpenSees 3.8.0; every Ladruno fork build). The bound build "
    "lacks it — openseespy 3.7.1.2, the last wheel Linux gets on Python "
    "< 3.12, predates it. Install openseespy >= 3.8.0 (Python >= 3.12 on "
    "Linux), use the fork, or tie with enforce='penalty'. Deck emission via "
    "ops.tcl(...) / ops.py(...) works on any build."
)

#: Raised by :class:`LiveOpsEmitter` when a stock process that already ran
#: ``equationConstraint`` rows starts a new model. Upstream
#: ``Domain::clearAll()`` clears nodes, elements, SP/MP constraints and
#: patterns but not EQ constraints (still so on upstream master 93f7e8e58,
#: 2026-09-25; the fork clears them since fork PR #312), and stock has no
#: command that removes one. So ``wipe()`` leaves every row behind and the
#: next model's Lagrange/Penalty handler enforces it: measured on stock
#: 3.8.0, a second tied model in the same process converged to 2.0x the
#: closed form with a zero top reaction, and a model missing a stale row's
#: node hits a FATAL that exits the process.
_STOCK_EQ_ROWS_SURVIVE_WIPE = (
    "this process already ran equationConstraint rows on stock OpenSees, "
    "and stock wipe() cannot clear them: upstream Domain::clearAll() omits "
    "EQ constraints and no command removes one, so every later model in this "
    "process would silently enforce the old rows (measured: a converged 2x "
    "wrong stiffness) or abort. Run each equation-tie model in a fresh "
    "process — restart the kernel, or run the deck with ops.tcl(run=True) / "
    "ops.py(run=True) — or use the Ladruno fork, which clears them."
)

#: Process-wide: set once a stock build has taken an ``equationConstraint``
#: row. openseespy's domain is a process singleton, so the rows outlive
#: every emitter (see :data:`_STOCK_EQ_ROWS_SURVIVE_WIPE`).
_STOCK_EQ_ROWS_LIVE = False

#: Appended to every "needs the fork" refusal the live gates raise, since
#: the gates read :class:`~apeGmsh.opensees._target.BackendInfo` (one
#: signal, ``ladrunoBuild()``) and an older fork build fails it.
_UNSTAMPED_FORK_NOTE = (
    " A Ladruno fork build predating the ladrunoBuild stamp (fork PR #718, "
    "2026-08-10) reads as stock here: rebuild the fork."
)


#: Raised by :meth:`LiveOpsEmitter.element` for ``TenNodeTetrahedron`` on a
#: stock build. Upstream ``TenNodeTetrahedron::shp3d`` sets ``xsj = Jdet``
#: where ``Jdet`` already carries the tetrahedral 1/6 (it is the element
#: volume), and the Gauss weights sum to 1/6 again — so every volume
#: integral, stiffness, mass, body force and hence every reaction, is exactly
#: 6x too small. Every stock release through openseespy 3.8.0 has it, as does
#: upstream master 93f7e8e58 (2026-09-25); the fork fixed it in PR #520
#: (``ee942546c``, ``xsj = 6.0*Jdet``, 2026-07-07). Stock accepts the element
#: and converges, so nothing else says so.
_TET10_STOCK_DEFECT = (
    "TenNodeTetrahedron is refused on stock OpenSees: upstream's element "
    "applies the tetrahedral 1/6 volume factor twice, so its stiffness, "
    "mass, body force and reactions are all exactly 6x too small (every "
    "stock release through openseespy 3.8.0; upstream master as of "
    "2026-09-25). It converges to that answer without a warning. The "
    "Ladruno fork carries the fix (fork PR #520). On stock, mesh tet4 "
    "(FourNodeTetrahedron) or hexahedra (stdBrick). "
    "Deck emission via ops.tcl(...) / ops.py(...) works on any build."
    + _UNSTAMPED_FORK_NOTE
)


def _tet10_volume_fixed(ops: Any) -> bool:
    """Whether ``ops``'s ``TenNodeTetrahedron`` integrates its volume right.

    ``True`` iff ``ops`` is the fork by :class:`BackendInfo` (its
    ``ladrunoBuild()`` answers a sha): fork PR #718, which added the
    stamp (2026-08-10), postdates the element fix, fork PR #520
    (2026-07-07). Every other build, including a fork build without the
    stamp, is ``False`` and refused (:data:`_TET10_STOCK_DEFECT`).
    Reads the resolver's cached verdict for the bound module, so a mesh of
    many tet10 elements does not re-probe the build per element.
    """
    return _backend_of(ops).kind == "fork"


def _backend_of(ops: Any) -> BackendInfo:
    """:class:`BackendInfo` of ``ops``: the resolver's cached verdict when
    ``ops`` is the bound module (:func:`get_backend_info`), else the same
    classifier run on ``ops`` (a test fake). One signal either way. The
    emitter binds the module behind :class:`_CoercingOps`; the verdict is
    keyed on the module itself, so the proxy is unwrapped first."""
    if isinstance(ops, _CoercingOps):
        ops = ops.module
    if ops is _OPS_CACHE:
        return get_backend_info()
    return backend_info_of(ops)


#: Raised by :meth:`LiveOpsEmitter.constraints` for ``LadrunoProjection`` on
#: a stock build, which answers the unknown handler with a bare
#: ``OpenSeesError``. The bridge auto-picks it for equation ties under an
#: explicit integrator.
_LADRUNO_PROJECTION_FORK_REQUIRED = (
    "constraints LadrunoProjection is fork-only. The bridge picks it for "
    "enforce='equation' ties and ops.equation_constraint(...) rows under an "
    "explicit integrator, where a Lagrange multiplier's massless DOF would "
    "break the explicit mass solve. On a stock build, run the equation tie "
    "under an implicit integrator (Lagrange is auto-picked) or tie with "
    "enforce='penalty'. Deck emission via ops.tcl(...) / ops.py(...) works "
    "on any build."
)


class _NoOpOps:
    """A no-op stand-in for the openseespy module.

    Used by :class:`LiveOpsEmitter` while a non-zero partition block
    is open. Every attribute access returns a callable that swallows
    its arguments and returns ``0`` (the convention :meth:`analyze`
    uses for "no failure"). This lets every emit-style method on
    :class:`LiveOpsEmitter` continue to call ``self._ops.X(...)``
    unchanged while suppression is active.
    """

    __slots__ = ()

    def __getattr__(self, _name: str) -> Any:
        def _noop(*_args: Any, **_kwargs: Any) -> int:
            return 0
        return _noop


#: The exact argument types openseespy parses as-is. A call whose
#: positional arguments are all of these types is forwarded untouched
#: (the fast path of :class:`_CoercingOps`); anything else goes through
#: :func:`plain_scalar` first.
_PLAIN_ARG_TYPES: frozenset[type] = frozenset({int, float, str, bool})


class _NonFiniteArg(BridgeError):
    """A ``nan`` / ``inf`` reached :func:`_coerce_args` (#1356).

    :func:`_coerce_args` has no verb name, so it raises this with the
    arguments it scanned; the :class:`_CoercingOps` wrapper, which knows
    the verb, re-raises :func:`_nonfinite_error` in its place.
    """

    def __init__(self, args: tuple[Any, ...]) -> None:
        super().__init__("non-finite float argument")
        self.args_scanned = args


def _is_nonfinite(v: Any) -> bool:
    """True for a ``nan`` / ``inf`` float (Python or numpy), or a list or
    tuple holding one at any depth: openseespy reads a list argument
    item by item (``getDoubleList``), as the decks' formatters do."""
    if isinstance(v, (list, tuple)):
        return any(_is_nonfinite(x) for x in v)
    return isinstance(v, (float, np.floating)) and not math.isfinite(v)


def _ops_head(verb: str, args: tuple[Any, ...]) -> str:
    """``ops.<verb>('<first word>', ...)``, the py deck's name for a call."""
    if args and isinstance(args[0], str):
        return f"ops.{verb}({args[0]!r}, ...)"
    return f"ops.{verb}(...)"


def _nonfinite_error(head: str, args: Sequence[Any]) -> BridgeError:
    """The live refusal of a non-finite float (#1356), worded as the py
    deck's: ``head`` (the call, or a ladder rung), then the offender's
    0-based position in ``args``. Error path only, so it re-scans
    ``args``."""
    where = "an argument is non-finite"
    for i, a in enumerate(args):
        if _is_nonfinite(a):
            where = f"argument {i} is {a!r}"
            break
    return BridgeError(
        f"{head}: {where}; openseespy passes a non-finite float (nan/inf) "
        "to the engine unchecked, and the engine can then end the Python "
        "process with no exception. Fix the value at its source (#1356)."
    )


def _coerce_args(args: tuple[Any, ...]) -> tuple[Any, ...]:
    """``args`` with every numpy scalar replaced by its Python value.

    Returns ``args`` itself when nothing needs coercing, so the common
    call rebuilds no tuple. A numpy array with ``ndim > 0`` raises
    ``TypeError`` here, before any openseespy call runs
    (:func:`plain_scalar`). Everything that is not numpy (``str``,
    ``None``, a list, a tuple) passes through unchanged; containers are
    not coerced, because no live call site passes one.

    A non-finite float raises :class:`_NonFiniteArg`, before any
    openseespy call runs (#1356): the decks refuse one at their
    formatters, and openseespy hands it to the engine, which can end the
    process. A plain ``float`` is checked inline with ``a - a``: ``0.0``
    (falsy) for every finite float, ``nan`` (truthy) for ``nan`` and
    ``+-inf``, one float op. The coerced arguments, and the items of a
    list or tuple, are checked on the path that rebuilds the tuple.
    """
    for a in args:
        c = a.__class__
        if c is float:
            if a - a:
                raise _NonFiniteArg(args)
        elif c not in _PLAIN_ARG_TYPES:
            plain = tuple(plain_scalar(a) for a in args)
            if any(_is_nonfinite(p) for p in plain):
                raise _NonFiniteArg(plain)
            return plain
    return args


class _CoercingOps:
    """The bound openseespy module behind a numpy-scalar-coercing proxy.

    openseespy parses only Python ``int`` / ``float`` / ``str`` / ``bool``
    positional arguments: ``np.float32``, ``np.int64``, ``np.bool_`` and
    0-d arrays, which subclass none of them, die in the parser with
    ``OpenSeesError`` (#1352; ``np.float64`` passes only because it
    subclasses ``float``). The py and Tcl decks normalise such values in
    their formatters (#1336); this proxy is the live route's one seam for
    the same rule. :class:`LiveOpsEmitter` binds it as ``self._ops``, so
    every ``self._ops.X(...)`` call, in every verb, has its positional
    arguments passed through :func:`plain_scalar` before the real call.
    The same seam refuses a non-finite float with :class:`BridgeError`
    naming the verb and the argument (:func:`_nonfinite_error`, #1356),
    before openseespy sees it.

    Attribute access forwards to the module: a missing verb raises
    ``AttributeError`` as the module would, so a capability probe
    (``getattr(self._ops, "contactSurface", None)``, ``hasattr``) still
    reads ``None`` / ``False``, and a non-callable attribute is returned
    as-is. The proxy caches one wrapper per verb, keyed on the module
    function it wraps, so a test that swaps a function on the module is
    honoured on the next access. ``module`` is the raw module, for the
    identity checks keyed on it (:func:`_backend_of`).
    """

    __slots__ = ("_module", "_wrappers")

    def __init__(self, module: "ModuleType") -> None:
        self._module = module
        self._wrappers: dict[str, tuple[Any, Callable[..., Any]]] = {}

    @property
    def module(self) -> "ModuleType":
        """The openseespy module this proxy forwards to."""
        return self._module

    def __repr__(self) -> str:
        return f"_CoercingOps({self._module!r})"

    def __getattr__(self, name: str) -> Any:
        # Only reached when ``name`` is not a slot: ``getattr`` on the
        # module raises AttributeError for a verb this build lacks.
        attr = getattr(self._module, name)
        if not callable(attr):
            return attr
        cached = self._wrappers.get(name)
        if cached is not None and cached[0] is attr:
            return cached[1]

        def call(*args: Any, **kwargs: Any) -> Any:
            try:
                plain = _coerce_args(args)
            except _NonFiniteArg as exc:
                bad = exc.args_scanned
                raise _nonfinite_error(_ops_head(name, bad), bad) from None
            return attr(*plain, **kwargs)

        call.__name__ = name
        call.__qualname__ = f"_CoercingOps.{name}"
        call.__wrapped__ = attr  # type: ignore[attr-defined]
        self._wrappers[name] = (attr, call)
        return call


#: Module-level cache for the resolved OpenSees backend. The backend is
#: resolved once on first use and reused for the life of the process, so
#: ``APEGMSH_OPENSEES_BIN`` must be set *before* the first emit / first
#: :func:`get_backend_name` call to take effect.
_OPS_CACHE: "ModuleType | None" = None
#: The resolver's :class:`BackendInfo`, keyed on the module it describes.
#: Reset with ``_OPS_CACHE`` (in :func:`_get_ops`), and recomputed whenever
#: the bound module is not the one it was computed for (a re-resolve, or a
#: test that swaps ``_get_ops``), so a stale verdict cannot outlive its
#: module.
_BACKEND_INFO: "tuple[Any, BackendInfo] | None" = None


def _looks_like_opensees(mod: "ModuleType") -> bool:
    """True if ``mod`` exposes the core OpenSees command API.

    Guards against an importable-but-unrelated top-level ``opensees`` (e.g.
    apeGmsh's own ``tests/opensees`` package shadowing the name under
    pytest's importlib mode) being mistaken for an OpenSees backend.
    """
    return all(hasattr(mod, a) for a in ("wipe", "model", "element"))


def _resolve_ops() -> "ModuleType":
    """Resolve the OpenSees backend module (auto-detect, env-overridable).

    Resolution order:

    1. ``APEGMSH_OPENSEES_BIN`` set → add it as a DLL directory (Windows;
       the Ladruno fork co-locates its MKL DLLs next to ``opensees.pyd``),
       put it on ``sys.path``, and ``import opensees`` (the fork's module
       name).
    2. else bare ``import opensees`` (fork already importable / on
       ``PYTHONPATH``).
    3. else ``import openseespy.opensees`` (stock PyPI build).

    Which loader succeeded says nothing about what the module *is*: the
    caller classifies the module with
    :func:`~apeGmsh.opensees._target.backend_info_of` (one signal,
    ``ladrunoBuild()`` returning a sha). A bare ``opensees`` from
    elsewhere, or a ``.pth`` that aliases ``openseespy.opensees`` to the
    fork, is then still named for what was really imported.
    """
    from types import ModuleType

    # Suppress the fork's splash banner in library / test output.
    os.environ.setdefault("LADRUNO_OPENSEES_QUIET", "1")

    bin_dir = os.environ.get("APEGMSH_OPENSEES_BIN")
    loaders: "list[Callable[[], ModuleType]]" = []

    if bin_dir:
        def _from_bin() -> ModuleType:
            import sys
            import importlib
            import importlib.util
            if hasattr(os, "add_dll_directory") and os.path.isdir(bin_dir):
                os.add_dll_directory(bin_dir)  # MKL DLLs (Windows)
            # If the fork is already loaded under ``opensees`` AND it came
            # from the SAME directory the caller pointed us at, reuse it.
            # Do NOT reuse merely because it is *some* fork build: a Ladruno
            # install wires a venv's site-packages with a .pth that eagerly
            # imports `opensees` from its own install dir at interpreter
            # startup (before this function ever runs), so `existing` can be
            # a DIFFERENT fork build than the one `bin_dir` names. Trusting
            # it on the `criticalTimeStep` check alone silently ignores
            # APEGMSH_OPENSEES_BIN and reintroduces the exact "installed
            # Ladruno hijacks import opensees" failure the fork's own
            # LEDGER_quirks documents. (Module identity, not the backend
            # kind: any OpenSees module loaded from `bin_dir` is the one
            # asked for, and loading its extension twice is not safe.)
            existing = sys.modules.get("opensees")
            if existing is not None and _looks_like_opensees(existing):
                existing_file = getattr(existing, "__file__", None)
                existing_dir = (
                    os.path.dirname(os.path.abspath(existing_file))
                    if existing_file else None
                )
                if existing_dir is not None and os.path.normcase(existing_dir) == \
                        os.path.normcase(os.path.abspath(bin_dir)):
                    return existing
                # Different build bound under the same name -- fall through
                # and load the one at `bin_dir` explicitly by path below.
            # Load the extension the user pointed at *by explicit path*, so a
            # shadowing top-level ``opensees`` on sys.path (e.g. a local
            # package, or apeGmsh's own ``tests/opensees`` package registered
            # by pytest's importlib mode) cannot mask the fork build.
            pyd = next(
                (os.path.join(bin_dir, n) for n in
                 ("opensees.pyd", "opensees.so")
                 if os.path.isfile(os.path.join(bin_dir, n))),
                None,
            )
            if pyd is None:  # fall back to path-based import
                if bin_dir not in sys.path:
                    sys.path.insert(0, bin_dir)
                saved = sys.modules.pop("opensees", None)
                try:
                    importlib.invalidate_caches()
                    mod = importlib.import_module("opensees")
                except BaseException:
                    if saved is not None:
                        sys.modules["opensees"] = saved
                    raise
                if saved is not None and not _looks_like_opensees(saved):
                    sys.modules["opensees"] = saved
                return mod
            spec = importlib.util.spec_from_file_location("opensees", pyd)
            if spec is None or spec.loader is None:
                raise ImportError(f"cannot load fork extension at {pyd}")
            mod = importlib.util.module_from_spec(spec)
            saved = sys.modules.get("opensees")
            sys.modules["opensees"] = mod  # exec_module expects registration
            try:
                spec.loader.exec_module(mod)
            except BaseException:
                if saved is not None:
                    sys.modules["opensees"] = saved
                else:
                    sys.modules.pop("opensees", None)
                raise
            # Restore a non-OpenSees shadower so we don't disturb its owner
            # (the fork stays in our own cache regardless).
            if saved is not None and not _looks_like_opensees(saved):
                sys.modules["opensees"] = saved
            return mod
        loaders.append(_from_bin)

    def _bare_fork() -> ModuleType:
        import opensees as _ops
        return cast(ModuleType, _ops)
    loaders.append(_bare_fork)

    def _stock() -> ModuleType:
        import openseespy.opensees as _ops
        return cast(ModuleType, _ops)
    loaders.append(_stock)

    last_err: "ImportError | None" = None
    for load in loaders:
        try:
            ops = load()
        except ImportError as e:
            last_err = e
            continue
        assert isinstance(ops, ModuleType)
        if not _looks_like_opensees(ops):
            # An importable but non-OpenSees module shadowed the name (e.g.
            # apeGmsh's own ``tests/opensees`` package registered as a
            # top-level ``opensees`` by pytest's importlib mode). Skip it and
            # try the next loader rather than returning a backend with no
            # ``wipe`` / ``model`` / ``element``.
            continue
        return ops

    raise ImportError(
        "LiveOpsEmitter could not import an OpenSees backend. Point "
        "APEGMSH_OPENSEES_BIN at the Ladruno fork's dist\\bin (the folder "
        "holding opensees.pyd), put the fork on PYTHONPATH, or pip-install "
        "stock openseespy in the active environment."
    ) from last_err


def _get_ops() -> "ModuleType":
    """Lazy-import + cache the OpenSees backend module."""
    global _OPS_CACHE, _BACKEND_INFO
    if _OPS_CACHE is None:
        _BACKEND_INFO = None
        _OPS_CACHE = _resolve_ops()
    return _OPS_CACHE


def get_ops() -> "ModuleType":
    """Return the OpenSees module the bridge drives, resolving it on first use.

    The public face of the resolver (:func:`_resolve_ops`, cached by
    :func:`_get_ops`): the Ladruno fork when importable, else stock
    openseespy. Code that must reach the SAME module, and so the same
    domain, as :class:`LiveOpsEmitter` calls this: result capture,
    in-process recorders, a custom analysis loop after ``apeSees.run()``.
    Never ``import openseespy.opensees`` for that: beside a fork build (on
    ``PYTHONPATH``, or loaded from ``APEGMSH_OPENSEES_BIN``) the name binds
    a second module with its own, empty domain (9ffe6aa2).

    Raises :class:`ImportError` if no backend imports.
    """
    return _get_ops()


#: How many :class:`LiveOpsEmitter` instances this process has made (ADR
#: 0115 D2, Invariant 4). Each one rebuilds the process-global OpenSees
#: domain (it wipes it, or adds a model to it), so a read session that
#: recorded an older value no longer describes the domain.
_DOMAIN_EPOCH: int = 0


def domain_epoch() -> int:
    """The live domain's rebuild counter: bumped by every
    :class:`LiveOpsEmitter` construction, whichever bridge or procedure
    made it (ADR 0115 D2). A read session stores it when it opens and
    refuses to answer once it has moved."""
    return _DOMAIN_EPOCH


def get_backend_info() -> BackendInfo:
    """Return the resolver's :class:`BackendInfo` for the bound module.

    The one verdict on what the imported binary is (one signal:
    ``ladrunoBuild()`` returning a sha). :func:`get_backend_name`,
    :func:`get_backend_build` and ``apeSees.capabilities().has_fork`` all
    read it. Resolves the backend on first call (same path / cache as
    :func:`_get_ops`); a fork build predating ``ladrunoBuild`` reads as
    ``"stock"``. Never raises past what :func:`_get_ops` raises.
    """
    global _BACKEND_INFO
    ops = _get_ops()
    cached = _BACKEND_INFO
    if cached is None or cached[0] is not ops:
        cached = (ops, backend_info_of(ops))
        _BACKEND_INFO = cached
    return cached[1]


def get_backend_name() -> str:
    """Return the resolved backend: ``'ladruno-fork'`` or ``'stock-openseespy'``.

    Derived from :func:`get_backend_info` (``kind == "fork"``), so it cannot
    disagree with ``capabilities().has_fork``. Tests use this to skip
    fork-only cases cleanly on a stock build.
    """
    return (
        "ladruno-fork" if get_backend_info().kind == "fork"
        else "stock-openseespy"
    )


def get_backend_build() -> "str | None":
    """Return the engine's build stamp — the 40-char git hash the resolved
    backend binary was compiled from — or ``None`` when the backend does not
    expose it (stock openseespy, or a fork build predating ``ladrunoBuild``,
    fork PR #718).

    This is the machine-readable replacement for scraping the splash banner
    (which the resolver suppresses via ``LADRUNO_OPENSEES_QUIET``): a harness
    that must run against a specific engine build should compare this against
    the expected hash and fail loudly on mismatch, instead of silently
    measuring whatever ``import opensees`` happened to bind — the exact
    failure mode of the fork's TIMs T1 wrong-build incident. A stale
    ``opensees.pyd`` after a rebuild shows up here as an unchanged hash.

    ``get_backend_info().build``: a ``ladrunoBuild()`` that raises or
    answers something other than a sha (``""``, ``"unknown"``) is ``None``.
    """
    return get_backend_info().build


class LiveOpsEmitter:
    """Drives openseespy in-process for live execution.

    Construct with ``wipe=True`` (default) to call ``ops.wipe()`` at
    construction so prior session state is cleared.

    Each Protocol method calls the matching ``ops.X(...)``. Return
    values are forwarded for :meth:`analyze` (the only method whose
    return value the bridge cares about).
    """

    #: LiveOps runs in a single process and cannot drive OpenSeesMP, so
    #: it cannot consume the per-rank ``partition_open`` / ``partition_close``
    #: brackets the partitioned emit path produces: the bridge reads
    #: ``caps.supports_partitions`` and flattens a partitioned model into
    #: one domain via ``_emit_flat`` when emitting here — so a *composed*
    #: model (auto-partitioned one-rank-per-module by ADR 0038) still
    #: emits every module's nodes/elements into the single live domain
    #: and analyzes.  ``stage_open`` / ``stage_close`` raise here, so a
    #: staged replay refuses up front (``caps.supports_stages``).
    caps: TargetCaps = TargetCaps(
        archival=False,
        supports_partitions=False,
        per_rank_fragments=False,
        suppress_analysis_chain_auto_emit=False,
        model_reissue_purges=False,
        emit_stage_markers=False,
        supports_stages=False,
    )

    def __init__(self, *, wipe: bool = True) -> None:
        # ADR 0115 D2: every emitter rebuilds the one in-process domain,
        # so it moves the epoch first, before any call that could fail
        # half-way through the wipe.
        global _DOMAIN_EPOCH
        _DOMAIN_EPOCH += 1
        # The module is bound behind the numpy-scalar-coercing proxy:
        # every ``self._ops.X(...)`` below passes its positional
        # arguments through ``plain_scalar`` before the real call.
        self._ops: "_CoercingOps" = _CoercingOps(_get_ops())
        if wipe and _STOCK_EQ_ROWS_LIVE:
            raise RuntimeError(
                _STOCK_EQ_ROWS_SURVIVE_WIPE + _UNSTAMPED_FORK_NOTE,
            )
        if wipe:
            self._ops.wipe()
        # Partition-emission state (ADR 0027 / P4). LiveOps is
        # single-process; it cannot drive OpenSeesMP. ``partition_open(0)``
        # passes through; ``partition_open(K!=0)`` swaps ``self._ops``
        # for a :class:`_NoOpOps` so every subsequent emit method
        # silently no-ops until the matching ``partition_close``. The
        # real openseespy module (behind its proxy) is stashed in
        # ``_real_ops`` and restored on ``partition_close``. A one-shot
        # ``UserWarning`` fires on the first non-zero ``partition_open``
        # to surface the contract mismatch (live cannot run partitioned
        # models).
        self._real_ops: "_CoercingOps" = self._ops
        self._partition_warned: bool = False
        self._in_partition: bool = False
        # Step-hook state (Phase SSI-1).  ``_before_step_hooks`` /
        # ``_after_step_hooks`` are lists of zero-arg callables fired
        # before / after each ``analyze 1`` call when the hook-wrapped
        # path is active (i.e. ``_step_hooks_registered is True``).
        # Each closure captures its own state (counter + per-parameter
        # cumulative value) so multiple ramps coexist cleanly.
        self._before_step_hooks: list[Callable[[], None]] = []
        self._after_step_hooks: list[Callable[[], None]] = []
        self._step_hooks_registered: bool = False
        # Fork-only element gate (B3). Tracks which fork-only element TYPES
        # have been confirmed to actually build on the live ops — keyed by
        # type name, NOT a single flag: a build predating one element (e.g.
        # LadrunoUP) but shipping another (LadrunoQuad) would otherwise let
        # the first success wave the second element through the verification,
        # and openseespy would fail on it with a cryptic error instead of the
        # curated fork-required message. Each type is verified once per
        # call shape (the key is :func:`_fork_signature`: the strings in
        # place, every number as ``#``), then O(1).
        self._fork_verified_types: set[str] = set()
        # ADR 0057 Phase A: live harvest of strategy-ladder escalations —
        # one ``(label, increment, rung_index, rung_args)`` per escalation
        # (rung-0 attempts are not logged; an empty list after a laddered
        # run means the base algorithm carried every increment).
        self.strategy_events: list[
            tuple[str, int, int, tuple[int | float | str, ...]]
        ] = []
        # Last ``integrator(...)`` this emitter issued — the caller's
        # integrator, restored after an :meth:`augment` sweep. ``None``
        # until one is set (a sweep then leaves LoadControl 0.0 in place
        # and says so).
        self._last_integrator: "tuple[int | float | str, ...] | None" = None
        # Guards :meth:`augment` against nesting: the fork only WARNS on a
        # second ``ladrunoBeginAugment``, and the inner block's
        # ``ladrunoEndAugment`` would then clear the flag for the outer one.
        self._in_augment: bool = False

    # -- Model ---------------------------------------------------------------

    #: Model ``ndm``, learned from :meth:`model`; ``None`` until then.
    #: Node coordinates are trimmed to it — see ``trim_coords_to_ndm``.
    _model_ndm: "int | None" = None
    #: Trims nodes to ``_model_ndm`` and refuses a lossy trim (#1337).
    _dropped_axes: DroppedAxisGuard = DroppedAxisGuard.BEFORE_MODEL

    #: Builder ndf in force, learned from :meth:`model`; ``None`` until then.
    _builder_ndf: "int | None" = None

    def model(self, *, ndm: int, ndf: int) -> None:
        self._model_ndm = ndm
        self._builder_ndf = ndf
        self._dropped_axes = DroppedAxisGuard(ndm)
        self._ops.model("basic", "-ndm", ndm, "-ndf", ndf)

    def node(
        self, tag: int, *coords: float, ndf: int | None = None,
    ) -> None:
        # openseespy parses the node argv exactly as Tcl does, so a
        # padded coordinate swallows -ndf here too — see
        # trim_coords_to_ndm.
        coords = self._dropped_axes.trim(coords, tag)
        if ndf is None:
            self._ops.node(tag, *coords)
        else:
            # ``ops.node(tag, *xyz, '-ndf', n)`` is the openseespy idiom
            # for the per-node DOF override (ADR 0022 INV-3).
            self._ops.node(tag, *coords, "-ndf", ndf)

    def fix(self, tag: int, *dofs: int) -> None:
        self._ops.fix(tag, *dofs)

    def mass(self, tag: int, *values: float) -> None:
        n, env = len(values), self._builder_ndf
        if env is None or n == env:
            self._ops.mass(tag, *values)
            return
        # openseespy sizes the mass matrix by the BUILDER ndf
        # (``OPS_addNodalMass``); the bridge sizes ``values`` to the
        # node's ndf.  Bracket the call — see ``PyEmitter.mass``.
        ndm = self._model_ndm
        self._ops.model("basic", "-ndm", ndm, "-ndf", n)
        try:
            self._ops.mass(tag, *values)
        finally:
            self._ops.model("basic", "-ndm", ndm, "-ndf", env)

    # -- MP constraints (ADR 0022, Phase 7b) -----------------------------

    def equalDOF(self, master: int, slave: int, *dofs: int) -> None:
        self._ops.equalDOF(master, slave, *dofs)

    def equalDOF_mixed(
        self, master: int, slave: int,
        dof_pairs: "Sequence[tuple[int, int]]",
    ) -> None:
        flat = [int(d) for pair in dof_pairs for d in pair]
        self._ops.equalDOF_Mixed(master, slave, len(dof_pairs), *flat)

    def rigidLink(self, kind: str, master: int, slave: int) -> None:
        self._ops.rigidLink(kind, master, slave)

    def rigidDiaphragm(
        self, perp_dir: int, master: int, *slaves: int,
    ) -> None:
        self._ops.rigidDiaphragm(perp_dir, master, *slaves)

    def embeddedNode(
        self, ele_tag: int, cnode: int, *master_nodes: int,
        stiffness: float = 1.0e18,
        stiffness_p: float | None = None,
        rotational: bool = False,
        pressure: bool = False,
    ) -> None:
        from .base import (
            _build_embedded_flag_args, _embedded_retained_args,
        )
        flag_args = _build_embedded_flag_args(
            stiffness, stiffness_p, rotational, pressure,
        )
        # The 4th retained node goes as a string: openseespy's parser
        # reads it with OPS_GetString and drops an int.
        self._ops.element(
            "ASDEmbeddedNodeElement", ele_tag, cnode,
            *_embedded_retained_args(master_nodes), *flag_args,
        )

    def embedded_rebar(
        self, ele_tag: int, *args: int | float | str,
    ) -> None:
        # LadrunoEmbeddedRebar coupling (g.reinforce, ADR 20). Routed
        # through self.element so the fork-only gate (it is in
        # _FORK_ONLY_ELEMENTS) raises a clear "requires the Ladruno fork
        # build" error on a stock OpenSees instead of a cryptic parser
        # failure.
        self.element("LadrunoEmbeddedRebar", ele_tag, *args)

    def equationConstraint(
        self, cnode: int, cdof: int, ccoef: float,
        retained: "Sequence[tuple[int, int, float]]",
    ) -> None:
        # EQ_Constraint via live openseespy (ADR 0068): one call per tied
        # DOF, flat varargs. Runs on any build that has the command; a stock
        # process is then marked, because its wipe() keeps the rows.
        if not self._in_partition and not hasattr(
            self._ops, "equationConstraint",
        ):
            raise RuntimeError(_EQUATION_CONSTRAINT_MISSING)
        flat: list[int | float] = []
        for rn, rd, rc in retained:
            flat += [int(rn), int(rd), float(rc)]
        self._ops.equationConstraint(
            int(cnode), int(cdof), float(ccoef), *flat,
        )
        if not self._in_partition and self._backend().kind != "fork":
            global _STOCK_EQ_ROWS_LIVE
            _STOCK_EQ_ROWS_LIVE = True

    def embedded_node(
        self, ele_tag: int, *args: int | float | str,
    ) -> None:
        # LadrunoEmbeddedNode coupling (g.embed). Routed through
        # self.element so the fork-only gate raises a clear "requires the
        # Ladruno fork build" error on a stock OpenSees.
        self.element("LadrunoEmbeddedNode", ele_tag, *args)

    def contact_surface(
        self, tag: int, *args: int | float | str,
    ) -> None:
        # Fork-only `contactSurface` command (g.constraints.contact). Stock
        # openseespy has no such attribute — gate on it and raise a friendly
        # fork-required error instead of a bare AttributeError.
        fn = getattr(self._ops, "contactSurface", None)
        if fn is None:
            raise RuntimeError(_CONTACT_FORK_REQUIRED)
        fn(tag, *args)

    def contact(
        self, tag: int, *args: int | float | str,
    ) -> None:
        # Fork-only `contact` command (g.constraints.contact).
        fn = getattr(self._ops, "contact", None)
        if fn is None:
            raise RuntimeError(_CONTACT_FORK_REQUIRED)
        fn(tag, *args)

    def contact_plane(
        self, tag: int, *args: int | float | str,
    ) -> None:
        # Fork-only `contactPlane` command (g.constraints.contact_plane).
        fn = getattr(self._ops, "contactPlane", None)
        if fn is None:
            raise RuntimeError(_CONTACT_FORK_REQUIRED)
        fn(tag, *args)

    def mp_constraint_comment(self, name: str) -> None:
        # No-op — live execution can't carry comments. Argument exists
        # so the Protocol shape is uniform across emitters (INV-4).
        del name

    # -- Regions -------------------------------------------------------------

    def region(self, tag: int, *args: int | float | str) -> None:
        self._ops.region(tag, *args)

    # -- Damping (ADR 0053) --------------------------------------------------

    def rayleigh(
        self,
        alpha_m: float,
        beta_k: float,
        beta_k_init: float,
        beta_k_comm: float,
    ) -> None:
        self._ops.rayleigh(alpha_m, beta_k, beta_k_init, beta_k_comm)

    def damping(
        self, damp_type: str, tag: int, *args: int | float | str,
    ) -> None:
        self._ops.damping(damp_type, tag, *args)

    def modal_damping(self, *factors: float) -> None:
        self._ops.modalDamping(*factors)

    # -- Constitutive --------------------------------------------------------

    def uniaxialMaterial(
        self, mat_type: str, tag: int, *params: float | str,
    ) -> None:
        # A uniaxial wrapper of an nD material (the fork's Continuum)
        # forwards setParameter to it, so it reaches a swept material too.
        self._swept_reach().note_referrer(tag, params)
        self._ops.uniaxialMaterial(mat_type, tag, *params)

    def nDMaterial(
        self, mat_type: str, tag: int, *params: float | str,
    ) -> None:
        # LadrunoRC options with a build floor: an old build discards them
        # without an error, so refuse before the call.
        if rc_gated_flags(mat_type, params):
            info = self._backend()
            engine = self._real_ops if self._in_partition else self._ops
            refusal = rc_live_refusal(
                mat_type, params, info,
                has_schema=hasattr(engine, "ladrunoSchema"),  # apegmsh-lint: getattr-undefined-ok fork-only OpenSees command that lists the parsed options
            )
            if refusal is not None:
                raise RuntimeError(refusal)
            if info.schema is None:   # a list this apeGmsh cannot read
                warn_rc_deck(mat_type, params)
        self._stage_zero_ledger().material(mat_type, tag)
        self._swept_reach().note_material(mat_type, tag, params)
        if self._reaches_engine():
            self._md_reset_watch().note_material(mat_type, tag)
        self._ops.nDMaterial(mat_type, tag, *params)

    def section(
        self, sec_type: str, tag: int, *params: float | str,
    ) -> None:
        self._swept_reach().note_referrer(tag, params)
        self._ops.section(sec_type, tag, *params)

    def geomTransf(
        self, t_type: str, tag: int, *vec: float,
        jnt_offset: tuple[float, ...] = (),
    ) -> None:
        jnt = ("-jntOffset", *jnt_offset) if jnt_offset else ()
        self._ops.geomTransf(t_type, tag, *vec, *jnt)

    # -- Sections that take blocks (Fiber) ----------------------------------

    def section_open(
        self, sec_type: str, tag: int, *params: float | str,
    ) -> None:
        # openseespy's ops.section(...) sets the current-section state.
        # Subsequent ops.patch / ops.layer / ops.fiber attach to this
        # section by openseespy convention.
        self._swept_reach().note_referrer(tag, params)
        self._open_section = int(tag)
        self._ops.section(sec_type, tag, *params)

    def section_close(self) -> None:
        # No-op — openseespy has no explicit close. The current-section
        # context ends implicitly when the next non-fiber/patch/layer
        # command runs.
        self._open_section = None

    #: The fiber section a ``fiber`` / ``patch`` / ``layer`` joins.
    _open_section: "int | None" = None

    def _note_section_member(self, args: "tuple[Any, ...]") -> None:
        if self._open_section is not None:
            self._swept_reach().note_referrer(self._open_section, args)

    def patch(self, kind: str, *args: int | float) -> None:
        self._note_section_member(args)
        self._ops.patch(kind, *args)

    def fiber(
        self, y: float, z: float, area: float, mat_tag: int,
    ) -> None:
        self._note_section_member((mat_tag,))
        self._ops.fiber(y, z, area, mat_tag)

    def layer(self, kind: str, *args: int | float) -> None:
        self._note_section_member(args)
        self._ops.layer(kind, *args)

    # -- Beam integration rules ---------------------------------------------

    def beamIntegration(
        self, rule_type: str, tag: int, *args: int | float | str,
    ) -> None:
        self._swept_reach().note_referrer(tag, args)
        self._ops.beamIntegration(rule_type, tag, *args)

    # -- Topology ------------------------------------------------------------

    def element(
        self, ele_type: str, tag: int, *args: int | float | str,
    ) -> None:
        # Fork-only elements (B3): verify the live build actually knows the
        # element instead of letting it fail later with a cryptic openseespy
        # error. Skipped while a non-zero partition block is open (the
        # ``_NoOpOps`` stand-in has no real domain to probe) and once THIS
        # element TYPE with THIS call shape has been verified (per-type, not
        # a single flag — a build that knows one fork element but not another
        # must still be gated on the second; per call shape — a build that
        # knows the type but not ``-shear``, or builds it without a stray
        # token, must still be gated on it).
        self._stage_zero_ledger().owed = True
        self._swept_reach().note_element(tag, args)
        self._beam3d_load_targets().note_element(ele_type, tag)
        if self._reaches_engine():
            self._md_reset_watch().note_construction()
        if is_membrane_wp208(ele_type, args) and not (
                fork_build_has_membrane_wp208(self._backend().build)):
            raise RuntimeError(MEMBRANE_WP208_MESSAGE)
        if (
            ele_type in _FORK_ONLY_ELEMENTS
            and not self._in_partition
        ):
            key = _fork_signature(ele_type, args)
            if key not in self._fork_verified_types:
                self._element_fork_gated(ele_type, tag, args, key)
                return
        if (
            ele_type == "TenNodeTetrahedron"
            and not self._in_partition
            and not _tet10_volume_fixed(self._ops)
        ):
            raise RuntimeError(_TET10_STOCK_DEFECT)
        if is_asdshell_p_delta(ele_type, args) and not fork_build_has_c83(
                self._backend().build):
            raise RuntimeError(ASDSHELL_PDELTA_MESSAGE)
        self._ops.element(ele_type, tag, *args)

    def _element_fork_gated(
        self, ele_type: str, tag: int, args: "tuple[int | float | str, ...]",
        key: str,
    ) -> None:
        """Create a fork-only element, raising a clear fork-build error if
        the live build rejects it (by raising) or silently drops it (no
        element created — stock openseespy warns and returns).

        The call runs once per call shape (``key``, from
        :func:`_fork_signature`) under :func:`captured_engine_output`
        (echoed, so the user still sees the build's lines). When the build
        printed that it knows the element but not one of its options, or
        not the value given to one, the error names it instead of claiming
        the element is unknown (#2498). Those lines, and a line saying a
        known option was ignored (:data:`_IGNORED`), are read on success
        too: several classes print them and still create the element without
        the option, which is refused, and the element is removed from the
        domain again when the build lists it.

        A class that prints nothing for an unknown option cannot be caught
        here. At FORK_PIN every gated class prints; LadrunoDispBeamColumn
        started to (and to fail the call) at fork 34df942c7 (WP-200), and
        a build before it drops the option in silence. No known-options
        table restates the fork's parsers here: it would drift from them."""
        try:
            with captured_engine_output(echo=True) as printed:
                self._ops.element(ele_type, tag, *args)
        except Exception as e:
            rejected = _rejected_option(ele_type, printed.text)
            if rejected is not None:
                raise RuntimeError(self._option_refusal(
                    ele_type, rejected, created=False)) from e
            # A taken tag is the cause only on a fork build: a stock build
            # fails a fork class whatever its tag, so the fork-required
            # message stands there.
            if (self._backend().kind == "fork"
                    and tag in (self._ele_tags() or ())):
                raise RuntimeError(_fork_tag_taken(ele_type, tag)) from e
            if ele_type in self._fork_verified_types:
                raise RuntimeError(_fork_call_failed(ele_type, tag)) from e
            raise RuntimeError(_fork_element_required(ele_type)) from e
        # A build without getEleTags: the call did not raise, so trust that
        # it created the element (unless it said otherwise).
        tags = self._ele_tags()
        created = tags is None or tag in tags
        rejected = (_rejected_option(ele_type, printed.text)
                    or _ignored_option(ele_type, printed.text))
        if rejected is not None:
            removed = None
            if created and tags is not None:
                removed = self._remove_element(tag)
            raise RuntimeError(self._option_refusal(
                ele_type, rejected, created=created, removed=removed))
        if not created:
            raise RuntimeError(_fork_element_required(ele_type))
        # The verified call shape, and the bare type name: the build knows
        # the class, so a later failing call of another shape is not "needs
        # the fork".
        self._fork_verified_types.update((key, ele_type))

    def _ele_tags(self) -> "list[int] | None":
        """The live domain's element tags, or ``None`` when the build cannot
        list them (no ``getEleTags``, or it fails)."""
        try:
            tags = self._ops.getEleTags()
        except Exception:  # no getEleTags on this build: unknown, not empty
            return None
        if isinstance(tags, int):  # some builds return a bare int for 1 elem
            return [tags]
        return list(tags or [])

    def _remove_element(self, tag: int) -> bool:
        """Remove element ``tag`` the build created without an option it was
        given; True iff the domain no longer lists it afterwards."""
        try:
            self._ops.remove("element", tag)
        except Exception:  # best effort: the refusal says it is still there
            return False
        tags = self._ele_tags()
        return tags is not None and tag not in tags

    def _option_refusal(
        self, ele_type: str, rejected: _Rejection, *, created: bool,
        removed: "bool | None" = None,
    ) -> str:
        """:func:`_fork_option_rejected` for the build this emitter drives."""
        return _fork_option_rejected(
            ele_type, rejected, self._backend().build, created=created,
            removed=removed)

    def _stock_build_gate(self, message: str) -> None:
        """Raise ``message`` when the bound backend is not the Ladruno fork.

        For the fork commands that CANNOT be verified after the fact —
        stock openseespy accepts them and then does not honour them, so
        there is no post-hoc probe like the element gate's ``getEleTags``.
        The build test is the resolver's one signal: :meth:`_backend`
        ``.kind == "fork"`` (``ladrunoBuild()`` answers a sha), so a fork
        build predating that stamp is refused like stock.

        No-op while a partition block is open: ``self._ops`` is then the
        ``_NoOpOps`` stand-in, which answers every ``hasattr`` and drives
        no real domain, exactly as the element gate skips that case.
        """
        if self._in_partition:
            return
        if self._backend().kind != "fork":
            raise RuntimeError(message + _UNSTAMPED_FORK_NOTE)

    def _backend(self) -> BackendInfo:
        """:class:`BackendInfo` of the build this emitter drives.

        Inside a partition block ``self._ops`` may be the ``_NoOpOps``
        stand-in, which says nothing about the build, so the real module
        (``self._real_ops``) is classified instead (:func:`_backend_of`).
        """
        ops = self._real_ops if self._in_partition else self._ops
        return _backend_of(ops)

    def _backend_version(self) -> object:
        """The ``version()`` answer of the build this emitter drives (the
        real module inside a partition block), or ``None`` when it has no
        such command or the call fails: an unreadable version."""
        ops = self._real_ops if self._in_partition else self._ops
        try:
            return ops.version()
        except Exception:  # no version command: unreadable, refused
            return None

    def _confirm_tangent_predictor(self) -> None:
        """Raise unless the just-set LadrunoLoadControl armed the predictor.

        A fork build from between the integrator (2026-08-04) and its
        ``-tangentPredictor`` (2026-09-04) ignores the flag with a warning
        and runs stock LoadControl; its ``ladrunoLoadControl`` command also
        does not know the ``tangentPredictor`` query, so it errors.
        """
        try:
            armed = float(self._ops.ladrunoLoadControl("tangentPredictor"))
        except Exception:  # an older command rejects the query
            armed = 0.0
        if armed != 1.0:
            raise RuntimeError(
                "integrator LadrunoLoadControl -tangentPredictor was not "
                "honoured by the live build: it predates the fork's ADR-80 "
                "P3 (2026-09-04) and would run stock LoadControl. Rebuild "
                "the fork, or pass tangent_predictor=False to run it as "
                "stock LoadControl deliberately."
            )

    # -- Time series --------------------------------------------------------

    def timeSeries(
        self, ts_type: str, tag: int, *args: int | float | str,
    ) -> None:
        self._ops.timeSeries(ts_type, tag, *args)

    # -- Patterns -----------------------------------------------------------

    def pattern_open(
        self, p_type: str, tag: int, *args: int | float | str,
    ) -> None:
        self._ops.pattern(p_type, tag, *args)

    def pattern_close(self) -> None:
        # No-op — see section_close.
        pass

    def load(self, tag: int, *forces: float) -> None:
        self._ops.load(tag, *forces)

    def eleLoad(self, *args: int | float | str) -> None:
        ndm = self._model_ndm if self._model_ndm is not None else 3
        # A 3-D partial or trapezoidal -beamUniform needs a build measured
        # to honour it on every element it reaches (stage_emit
        # Beam3dPartialLoadTargets): older builds drop or truncate it and
        # analyze still returns 0.  Checked before the call reaches the
        # interpreter.  On an element other than forceBeamColumn, stock and
        # an unstamped fork build answer no sha and refuse here.  On
        # forceBeamColumn alone a fork build must be listed for it, and
        # stock must report a version that carries the fix (the stock gate
        # below, skipped inside a partition block, then still refuses
        # every partial form outside one).
        beam3d_guard = self._beam3d_load_targets().guard_for(args, ndm)
        if beam3d_guard is BEAM3D_PARTIAL_LOAD_GUARD and not (
                fork_build_has_beam3d_partial_load(self._backend().build)):
            raise RuntimeError(BEAM3D_PARTIAL_LOAD_MESSAGE)
        if beam3d_guard is FORCE_BEAM_PARTIAL_LOAD_GUARD:
            backend = self._backend()
            if backend.kind == "fork":
                carries = fork_build_has_force_beam_partial_load(
                    backend.build)
            else:
                carries = stock_version_has_force_beam_partial_load(
                    self._backend_version())
            if not carries:
                raise RuntimeError(FORCE_BEAM_PARTIAL_LOAD_MESSAGE)
        if "-type" in args:
            type_idx = args.index("-type")
            if type_idx + 1 < len(args):
                ltype = str(args[type_idx + 1])
                trailing = args[type_idx + 2:]
                if ltype == "-beamUniform" and len(trailing) > (
                    2 if ndm == 2 else 3
                ):
                    self._stock_build_gate(
                        "eleLoad -type -beamUniform with partial/trapezoidal "
                        "span requires the Ladruno fork (stock openseespy omits "
                        "OPS_Beam2dPartialUniformLoad / "
                        "OPS_Beam3dPartialUniformLoad)."
                    )
                elif ltype == "-surfaceLoad":
                    self._stock_build_gate(
                        "eleLoad -type -surfaceLoad requires the Ladruno fork."
                    )
        self._ops.eleLoad(*args)

    def sp(self, tag: int, dof: int, value: float) -> None:
        self._ops.sp(tag, dof, value)

    def sp_hold(self, node: int, dof: int) -> None:
        # HOLD support (ADR 0052): in-process, the runtime displacement
        # is available now via ``nodeDisp``, so capture it directly.
        self._ops.sp(node, dof, self._ops.nodeDisp(node, dof), "-const")

    # -- Recorders ----------------------------------------------------------

    def recorder(self, kind: str, *args: int | float | str) -> None:
        if kind == "ladruno" and "-RN" in args:
            # Only a fork build listing the capability reads -RN (fork
            # WP-234); refuse another by name, as a deck does at its start.
            ops = self._real_ops if self._in_partition else self._ops
            module = ops.module if isinstance(ops, _CoercingOps) else ops
            if not engine_has_capability(
                    LADRUNO_NODE_REGION_GUARD, self._backend(), module):
                from .._internal.build.errors import BridgeError

                raise BridgeError(LADRUNO_NODE_REGION_GUARD.message)
        if kind == "ladruno" and self._aem_file is not None:
            if self._aem_file.path is None:
                from .._internal.aem_file import file_for

                self._aem_file.place(file_for(str(args[0])))
                # Once: a second write would give the file a new SET_ID while
                # an earlier recorder still names it.
                self._aem_file.write()
            args = (args[0], "-aemModel", str(self._aem_file.path), *args[1:])
        self._ops.recorder(kind, *args)

    #: The model file of an emit with AEM blocks (ADR 0146 D4).
    _aem_file: "AEMFile | None" = None

    def recorder_declaration_begin(
        self,
        *,
        declaration_name: str,
        record_name: str | None,
        category: str,
        components: tuple[str, ...],
        raw: tuple[str, ...] = (),
        pg: tuple[str, ...] = (),
        label: tuple[str, ...] = (),
        selection: tuple[str, ...] = (),
        ids: tuple[int, ...] | None = None,
        dt: float | None = None,
        n_steps: int | None = None,
        file_root: str = ".",
    ) -> None:
        """Phase 9 schema 2.3.0 declaration metadata — no-op for live ops."""
        del (
            declaration_name, record_name, category, components, raw,
            pg, label, selection, ids, dt, n_steps, file_root,
        )

    def recorder_declaration_end(self) -> None:
        """Phase 9 schema 2.3.0 declaration metadata — no-op for live ops."""

    # -- Analysis chain -----------------------------------------------------

    def _fork_chain_gate(self, family: str, c_type: str) -> None:
        """Refuse a fork-only chain type (:func:`~apeGmsh.opensees.emitter.
        caps.is_fork_chain`) before it reaches a stock domain."""
        if is_fork_chain(family, c_type):
            self._stock_build_gate(_fork_chain_message(family, c_type))

    def constraints(self, c_type: str, *args: int | float | str) -> None:
        self._fork_chain_gate("constraints", c_type)
        self._ops.constraints(c_type, *args)

    def numberer(self, n_type: str) -> None:
        self._fork_chain_gate("numberer", n_type)
        self._ops.numberer(n_type)

    def system(self, s_type: str, *args: int | float | str) -> None:
        self._fork_chain_gate("system", s_type)
        self._ops.system(s_type, *args)

    def test(self, t_type: str, *args: int | float | str) -> None:
        self._fork_chain_gate("test", t_type)
        self._ops.test(t_type, *args)

    def algorithm(self, a_type: str, *args: int | float | str) -> None:
        self._ops.algorithm(a_type, *args)

    def integrator(self, i_type: str, *args: int | float | str) -> None:
        self._fork_chain_gate("integrator", i_type)
        check_llc = i_type == "LadrunoLoadControl" and not self._in_partition
        if check_llc and not hasattr(self._ops, "ladrunoLoadControl"):
            raise RuntimeError(_LADRUNO_LOAD_CONTROL_REQUIRED)
        self._ops.integrator(i_type, *args)
        if check_llc and "-tangentPredictor" in args:
            self._confirm_tangent_predictor()
        # Remember the caller's integrator so :meth:`augment` can restore
        # it after the held-load sweep swaps in ``LoadControl 0.0``.
        # openseespy exposes no "what integrator is active?" query, so the
        # last call we emitted IS the record.
        self._last_integrator = (i_type, *args)

    def analysis(self, a_type: str) -> None:
        self._ops.analysis(a_type)

    def analyze(
        self, *, steps: int, dt: float | None = None,
        label: str | None = None,
        strategy: StrategySpec | None = None,
    ) -> int:
        # ``label`` names the loop in the DECK emitters' fail-loud
        # banners; live runs in-process and reports failure through the
        # returned rc instead (the staged orchestrator raises on it).
        if strategy is not None:
            # Every rung now, as the decks refuse one before the loop: the
            # proxy would catch a rung only when an increment escalates
            # to it, mid-analysis.
            for k, rung in enumerate(strategy.rungs):
                if any(_is_nonfinite(a) for a in rung):
                    raise _nonfinite_error(
                        f"analyze strategy {strategy.name!r} rung {k}", rung)
        self._write_stage_zero()
        if strategy is not None:
            return self._analyze_ladder(
                steps=int(steps), dt=dt, label=label, strategy=strategy,
            )
        if not self._step_hooks_registered:
            if dt is None:
                ret: Any = self._ops.analyze(steps)
            else:
                ret = self._ops.analyze(steps, dt)
            return int(ret)
        # Hook-wrapped form: drive the loop in-process, firing
        # registered closures between each ``ops.analyze(1)`` call.
        # On the first non-zero return from openseespy we break with
        # that exit code so the caller can react to non-convergence —
        # matching the contract of unhook-wrapped ``ops.analyze(N)``
        # (which short-circuits internally on failure).
        last_ret: int = 0
        for _ in range(int(steps)):
            for fn in self._before_step_hooks:
                fn()
            if dt is None:
                r: Any = self._ops.analyze(1)
            else:
                r = self._ops.analyze(1, dt)
            ri = int(r)
            if ri != 0:
                last_ret = ri
                break
            for fn in self._after_step_hooks:
                fn()
        return last_ret

    def _analyze_ladder(
        self, *, steps: int, dt: float | None,
        label: str | None, strategy: StrategySpec,
    ) -> int:
        # ADR 0057 Phase A: in-process rung walk, mirroring the deck
        # emitters' loop — rung 0 first every increment, escalate on a
        # failed ``analyze(1)``, restore rung 0 after a rescue.  Every
        # escalation prints a loud provenance line and is appended to
        # ``self.strategy_events`` (the live harvest); exhaustion
        # returns the failing rc (the orchestrator raises on it).
        where = f" of stage '{label}'" if label else ""
        rungs = strategy.rungs
        for i in range(steps):
            for fn in self._before_step_hooks:
                fn()
            carried = -1
            last_rc = 0
            for r, rung in enumerate(rungs):
                if r:
                    print(
                        f"apeGmsh strategy '{strategy.name}': increment "
                        f"{i + 1}/{steps}{where} -> rung {r} {rung}"
                    )
                    self._ops.algorithm(*rung)
                    self.strategy_events.append(
                        (label or "", i + 1, r, rung)
                    )
                rc: Any = (
                    self._ops.analyze(1) if dt is None
                    else self._ops.analyze(1, dt)
                )
                # Classify before escalating: a commit-time refusal
                # (rc -4) would otherwise walk every remaining rung
                # pointlessly — see ``_internal.analyze_rc``.
                last_rc = check_analyze_rc(
                    rc,
                    where=(
                        f"strategy '{strategy.name}' increment "
                        f"{i + 1}/{steps}{where} at rung {r}"
                    ),
                )
                if last_rc == 0:
                    carried = r
                    break
            if carried < 0:
                return last_rc
            if carried > 0:
                self._ops.algorithm(*rungs[0])
            for fn in self._after_step_hooks:
                fn()
        return 0

    def eigen(
        self, num_modes: int, *, solver: str = "-genBandArpack",
    ) -> list[float]:
        # openseespy: ``ops.eigen(solver, num_modes)`` returns a list of
        # eigenvalues ``λ_i = ω_i²``. Modal shapes are queried separately
        # via ``ops.nodeEigenvector(node_tag, mode_idx)`` — see
        # :class:`apeGmsh.opensees.analysis.eigen.EigenResult`.
        self._write_stage_zero()
        values: Any = self._ops.eigen(solver, num_modes)
        return [float(v) for v in values]

    def modal_properties(
        self, *, unorm: bool = False, out: str | None = None,
    ) -> dict[str, list[float]]:
        # openseespy: ``ops.modalProperties('-return', ...)`` computes the
        # participation factors / modal masses from the last eigen solve,
        # stores them on the Domain, and returns them as a dict keyed by
        # the printDict layout (partiFactorMX, partiMassRatiosCumuMY, ...).
        args: list[str] = ["-return"]
        if unorm:
            args.append("-unorm")
        if out is not None:
            args.extend(("-file", out))
        values: Any = self._ops.modalProperties(*args)
        return dict(values)

    def eigen_feast(
        self, f_min: float, f_max: float, *, certify: bool = False,
        trace_stop: bool = False,
    ) -> list[float]:
        # openseespy (Ladruno fork, ADR-43): band-targeted FEAST eigen —
        # returns ALL modes with f in [f_min, f_max] Hz. The stock
        # ``ops.eigen`` symbol exists everywhere, so a missing-attribute
        # gate cannot fire here; a stock build rejects the '-feast'
        # token with a parse error instead — the bridge driver
        # pre-checks capabilities().has_fork for the friendly message.
        self._write_stage_zero()
        args: list[float | str] = ["-feast", float(f_min), float(f_max)]
        if certify:
            args.append("-certify")
        if trace_stop:
            args.append("-traceStop")
        values: Any = self._ops.eigen(*args)
        if values is None:
            return []
        if isinstance(values, (int, float)):
            return [float(values)]
        return [float(v) for v in values]

    def modal_response_history(
        self, *args: int | float | str,
    ) -> None:
        # openseespy (Ladruno fork, ADR-44 P1a): exact modal-superposition
        # transient. Commits one domain step per station — recorders
        # attached to this domain capture the history like a direct run.
        fn = getattr(self._ops, "modalResponseHistory", None)
        if fn is None:
            raise RuntimeError(_MODAL_RESPONSE_FORK_REQUIRED)
        fn(*args)

    def response_spectrum_analysis(
        self, direction: int, *args: int | float | str,
    ) -> None:
        # openseespy: upstream command + the fork's ``-combine`` stage.
        # Gate on the ADR-44 build probe, NOT on the symbol itself — the
        # upstream parser silently ignores unknown flags, so running
        # ``-combine`` on a pre-ADR-44 build would silently skip the
        # combination (see _MODAL_RESPONSE_FORK_REQUIRED).
        if getattr(self._ops, "modalResponseHistory", None) is None:
            raise RuntimeError(_MODAL_RESPONSE_FORK_REQUIRED)
        self._ops.responseSpectrumAnalysis(int(direction), *args)

    # -- Modal frequency-domain sweeps (Ladruno fork, ADR 0075 tier 2) ----
    # Live-only methods (no Protocol entry — the value IS the
    # interpreter return; see ADR 0075). Each gates on its own
    # openseespy attribute (fork-only symbols).

    def frequency_response(
        self, *args: int | float | str,
    ) -> list[list[float]]:
        # openseespy (Ladruno fork, ADR-44 P2): rows [f_Hz, Re, Im].
        fn = getattr(self._ops, "frequencyResponse", None)
        if fn is None:
            raise RuntimeError(_MODAL_RESPONSE_FORK_REQUIRED)
        rows: Any = fn(*args)
        return [[float(v) for v in row] for row in rows]

    def steady_state_dynamics(
        self, *args: int | float | str,
    ) -> list[list[float]]:
        # openseespy (Ladruno fork, ADR-44 P2): rows [f_Hz, |response|].
        fn = getattr(self._ops, "steadyStateDynamics", None)
        if fn is None:
            raise RuntimeError(_MODAL_RESPONSE_FORK_REQUIRED)
        rows: Any = fn(*args)
        return [[float(v) for v in row] for row in rows]

    def complex_eigen(
        self, *args: int | float | str,
    ) -> list[float]:
        # openseespy (Ladruno fork, ADR-46): complex/state-space modal
        # analysis on the last ``eigen`` basis. Returns a FLAT list of
        # 7 doubles per reported mode:
        #   [omega0, omegaD, zeta, Re(lambda), Im(lambda), kind, resid]
        # kind 0=underdamped (one entry per conjugate pair),
        # 1=overdamped, 2=rigid; resid = ||(l^2 M + l C + K) z||.
        fn = getattr(self._ops, "complexEigen", None)
        if fn is None:
            raise RuntimeError(_COMPLEX_EIGEN_FORK_REQUIRED)
        raw: Any = fn(*args)
        return [float(v) for v in raw]

    def random_response(
        self, *args: int | float | str,
    ) -> "float | list[float]":
        # openseespy (Ladruno fork, ADR-44 P3): returns a scalar RMS,
        # or [rms, nu0, m0, m2, (peak)] under -stats / -duration — the
        # raw shape is passed through; the bridge driver (which knows
        # the requested flags) normalizes it.
        fn = getattr(self._ops, "randomResponse", None)
        if fn is None:
            raise RuntimeError(_MODAL_RESPONSE_FORK_REQUIRED)
        raw: Any = fn(*args)
        if isinstance(raw, (int, float)):
            return float(raw)
        return [float(v) for v in raw]

    def profiler(self, *args: int | float | str) -> None:
        # The fork's ``profiler`` command exists only in the Ladruno build.
        # Stock openseespy has no ``ops.profiler`` attribute — gate on that
        # and re-raise a friendly error instead of a bare AttributeError.
        profiler_fn = getattr(self._ops, "profiler", None)
        if profiler_fn is None:
            raise RuntimeError(_PROFILER_FORK_REQUIRED)
        profiler_fn(*args)

    def ladruno_projection_tie_force(self, node: int, dof: int) -> float:
        # openseespy (Ladruno fork, ADR-30 P3): ``ops.ladrunoProjectionTieForce``
        # returns the projection constraint tie force f = M(a_raw - a_proj) at
        # (node, dof) from the last projection step — the analogue of LS-DYNA
        # ``*DATABASE_NCFORC``. ``dof`` is 1-based (the fork command converts
        # to a 0-based local index internally). Stock openseespy has no such
        # attribute — gate on it and raise a friendly error instead of a bare
        # AttributeError.
        fn = getattr(self._ops, "ladrunoProjectionTieForce", None)
        if fn is None:
            raise RuntimeError(_TIE_FORCE_FORK_REQUIRED)
        return float(fn(int(node), int(dof)))

    def _contact_query(self, name: str) -> Callable[..., Any]:
        # One gate for all four contact queries: stock openseespy has none of
        # them, so resolve-or-fail-friendly instead of a bare AttributeError.
        fn = getattr(self._ops, name, None)
        if fn is None:
            raise RuntimeError(_CONTACT_QUERY_FORK_REQUIRED)
        return cast("Callable[..., Any]", fn)

    def ladruno_contact_force(self, node: int) -> float:
        # openseespy (Ladruno fork, ADR-39 B3): the total normal contact-force
        # MAGNITUDE on an NTS slave node -- sum over its active master-segment
        # pairs of tn = kn*<-gap>+. NTS lane only (it is fed exclusively from
        # the SEGMENT/end-cap branch); a mortar or rigid-plane slave reads 0.0,
        # as does a node genuinely out of contact AND a domain with no contact
        # engine at all. Disambiguate with ladruno_contact_info().
        return float(self._contact_query("ladrunoContactForce")(int(node)))

    def ladruno_contact_info(self) -> ContactInfo:
        # openseespy (Ladruno fork, ADR-39): (numContacts, numCommits,
        # numReverts, numMortarContacts). All zeros when no contact engine
        # exists, which is what makes it the disambiguator for the 0.0 the
        # other three queries return.
        raw = self._contact_query("ladrunoContactInfo")()
        vals = [int(v) for v in raw]
        return ContactInfo(vals[0], vals[1], vals[2], vals[3])

    def ladruno_mortar_penetration(self) -> float:
        # openseespy (Ladruno fork, ADR-41 C2.2): the max KKT-active normal
        # penetration over all mortar slave nodes. A LENGTH, dimension-blind,
        # and unaffected by the mortar -thickness. This is the mortar lane's
        # ALM convergence measure, not a force.
        return float(self._contact_query("ladrunoMortarPenetration")())

    def ladruno_mortar_tie_residual(self) -> float:
        # openseespy (Ladruno fork, ADR-41 C4): the max weighted
        # relative-displacement bond residual over all mortar TIE slave nodes.
        # The tie's ALM convergence measure; 0.0 with no tie declared.
        return float(self._contact_query("ladrunoMortarTieResidual")())

    def critical_time_step(self) -> float:
        # openseespy (Ladruno fork): ``ops.criticalTimeStep()`` returns the
        # active explicit integrator's critical time step (dt_cr), or a
        # sentinel: ``0.0`` not-computed, ``-1.0`` not-applicable/disabled.
        # A valid value needs an explicit integrator with ``-cfl`` (or
        # ``-tangent``/``-recompute``) AND at least one prior ``analyze`` /
        # ``domainChanged`` step.
        return float(self._ops.criticalTimeStep())

    @contextmanager
    def augment(
        self, *, element: int, tol: float = 1.0e-8, max_passes: int = 10,
    ) -> "Iterator[list[float]]":
        """Run an ADR-41 held-load augmentation sweep and yield its
        per-pass constraint-violation history.

        This is the supported way to close an ``enforce="al"`` coupling's
        constraint gap **within** one step (fork PR #839 §3.2). The fork's
        default ``-alUpdate commit`` cadence advances the Uzawa recursion
        once per *committed* step, so a single push leaves the penalty gap
        ``c/K_t`` standing; ``Domain::commit()`` still runs every element's
        ``commitState()`` during a held-load sweep, so each held pass IS an
        outer Uzawa update at **fixed** ``λ`` — a well-posed residual that
        every algorithm and integrator can solve.

        The whole sweep runs on **entry**, in this order::

            ops.ladrunoBeginAugment()          # recorders + commitTag frozen
            ops.integrator('LoadControl', 0.0) # HOLD the load
            repeat up to ``max_passes``:
                ops.analyze(1)                             # inner solve
                ops.eleResponse(element, 'constraintViolation')[0]
                stop once that value is < ``tol``
            finally:
                ops.ladrunoEndAugment()
                ops.integrator(*caller's integrator)       # restored

        so the ``with`` body runs *after* the passes but *before*
        ``ladrunoEndAugment``. **Read displacements after the block**, not
        inside it: ``LoadControl 0.0`` holds the LOAD, not a
        ``DisplacementControl`` target, so a displacement-driven step's
        control DOF is released and drifts during the passes (fork-measured
        1.08 % of the push) — physically right, but the target is no longer
        what the control DOF reads.

        ``LoadControl 0.0`` is mandatory whatever drove the real step: a
        zero-increment ``DisplacementControl`` is degenerate (vanilla's
        ``dLambda = -dUabar/dUahat`` is unbounded at a zero increment) and
        often still returns ``ok = 0``. The ``try/finally`` is equally
        mandatory: while the flag is on ``Domain::commit()`` fires no
        recorders and bumps no ``commitTag``, so a missed
        ``ladrunoEndAugment`` does not fail — it silently voids every later
        recorder sample.

        λ history is deliberately **live-only**: the loop reads
        ``ops.eleResponse`` directly and there is no
        ``_response_catalog`` entry for the coupling's ``lambda`` /
        ``constraintViolation``, because the committed multiplier
        (``lambdaCommitted``, new in #839) is **wire-only** — it rides the
        ``FE_Datastore`` payload and has no response token at all, so a
        catalog entry could never round-trip the thing a ``Results``
        consumer would want.

        Parameters
        ----------
        element : int
            Emitted OpenSees tag of the ``LadrunoKinematicCoupling`` whose
            ``constraintViolation`` drives the stopping test.
        tol : float, default 1e-8
            Stop once the violation falls below this.
        max_passes : int, default 10
            Hard cap on held-load passes.

        Yields
        ------
        list[float]
            The violation after each pass, in order. The block is only
            entered once the sweep converged, so ``history[-1] < tol``
            always holds inside it.

        Raises
        ------
        RuntimeError
            On a stock (non-fork) build; on a nested sweep; or when a held
            pass fails to converge (``analyze(1) != 0`` — the inner solve
            at fixed ``λ`` diverging is a real failure, not a slow sweep).
        BridgeError
            (a ``RuntimeError``) before the sweep starts when no integrator
            has been recorded through this emitter — there would be nothing
            to restore and ``LoadControl 0.0`` would stay installed; and
            after the passes when ``tol`` was never met within
            ``max_passes``, with the violation history in the message.
        """
        from .._internal.build.errors import BridgeError

        self._stock_build_gate(_AUGMENT_FORK_REQUIRED)
        if self._in_augment:
            raise RuntimeError(
                "LiveOpsEmitter.augment: an augmentation sweep is already "
                "open. The fork only WARNS on a second ladrunoBeginAugment, "
                "and the inner block's ladrunoEndAugment would clear the "
                "flag for the outer one — leaving it running with recorders "
                "silently frozen. Nesting is refused."
            )
        if self._last_integrator is None:
            raise BridgeError(
                "LiveOpsEmitter.augment: no integrator has been recorded "
                "through this emitter, so the held passes' "
                "`integrator LoadControl 0.0` could not be undone afterwards "
                "— every later analyze() would return 0 while the load never "
                "advances. Issue integrator(...) through the bridge (e.g. "
                "ops.integrator.LoadControl(...), which the built model "
                "emits) before running the sweep."
            )
        history: list[float] = []
        self._ops.ladrunoBeginAugment()
        # Only latch AFTER a successful begin: a raising begin left no sweep
        # open, and a latched flag would refuse every later augment().
        self._in_augment = True
        try:
            self._ops.integrator("LoadControl", 0.0)
            converged = False
            for i in range(int(max_passes)):
                rc = int(self._ops.analyze(1))
                if rc != 0:
                    raise RuntimeError(
                        f"LiveOpsEmitter.augment: held-load pass {i + 1} of "
                        f"element {element} failed (analyze returned {rc}). "
                        "The inner solve runs at FIXED lambda, so this is a "
                        "genuine solver failure, not a slow sweep."
                    )
                gap = float(
                    self._ops.eleResponse(
                        int(element), "constraintViolation")[0]
                )
                history.append(gap)
                if gap < float(tol):
                    converged = True
                    break
            if not converged:
                raise BridgeError(
                    f"LiveOpsEmitter.augment: element {element} did not reach "
                    f"tol={float(tol):g} within max_passes="
                    f"{int(max_passes)}. Violation history: "
                    f"{[f'{g:.6e}' for g in history]}. An unconverged sweep "
                    "leaves the penalty gap standing, so it must not pass "
                    "silently — raise max_passes, relax tol, or raise the "
                    "coupling's k (the gap contracts as c/K_t)."
                )
            yield history
        finally:
            self._in_augment = False
            self._ops.ladrunoEndAugment()
            if self._last_integrator is not None:
                self._ops.integrator(*self._last_integrator)

    # -- Partition emission scoping (ADR 0027, P4) --------------------------

    def partition_open(self, rank: int) -> None:
        """Begin a per-rank emission block.

        LiveOps runs in a single Python process; it cannot drive
        OpenSeesMP. The implementation treats itself as rank 0:

        * ``rank == 0``: pass through — subsequent emits go to the
          real openseespy module.
        * ``rank != 0``: suppress every subsequent emit until the
          matching ``partition_close`` by swapping ``self._ops`` for a
          :class:`_NoOpOps`. A one-shot ``UserWarning`` fires on the
          first non-zero call to surface the contract mismatch.
        """
        self._in_partition = True
        if rank != 0:
            if not self._partition_warned:
                warnings.warn(
                    "LiveOpsEmitter is single-process; "
                    f"partition_open(rank={rank}) with rank!=0 will "
                    "suppress emission. Use ops.tcl(...) / ops.py(...) "
                    "+ `mpirun -np N OpenSeesMP` for true parallel runs.",
                    UserWarning,
                    stacklevel=2,
                )
                self._partition_warned = True
            # Swap to a no-op stand-in. The real ops module is
            # restored in ``partition_close``.
            self._ops = _NoOpOps()  # type: ignore[assignment]
        # rank == 0: pass through; ``self._ops`` already the real module.

    def partition_close(self) -> None:
        """End the current per-rank block; restore real openseespy."""
        # Restore unconditionally; cheap and idempotent.
        self._ops = self._real_ops
        self._in_partition = False

    # -- Partition runtime-conditional fallback (ADR 0027 INV-5) ------------

    def parallel_runtime_fallback_numberer(
        self, primary: str, fallback: str,
    ) -> None:
        """Try the primary numberer in-process; fall back on any
        ``Exception`` with a single ``UserWarning``.

        Mirrors the runtime conditional emitted by Tcl/Py emitters but
        actually executes the choice against openseespy at emit time
        (live mode runs in-process).  ``ParallelPlain`` is typically
        not available in a single-process openseespy build, so this
        path almost always lands in the fallback branch — but the
        warning surfaces the contract mismatch loudly.
        """
        try:
            self._ops.numberer(primary)
        except Exception:
            warnings.warn(
                f"{primary!r} numberer not available in this "
                "openseespy build; falling back to "
                f"{fallback!r}. Use OpenSeesMP for true parallel runs.",
                UserWarning,
                stacklevel=2,
            )
            self._ops.numberer(fallback)

    def parallel_runtime_fallback_system(
        self, primary: str, fallback: str,
    ) -> None:
        """Try the primary system in-process; fall back on any
        ``Exception`` with a single ``UserWarning``.

        Mirror of :meth:`parallel_runtime_fallback_numberer`.
        """
        try:
            self._ops.system(primary)
        except Exception:
            warnings.warn(
                f"{primary!r} system not available in this "
                "openseespy build; falling back to "
                f"{fallback!r}. Use OpenSeesMP for true parallel runs.",
                UserWarning,
                stacklevel=2,
            )
            self._ops.system(fallback)

    # -- Command channel (ADR 0114 D2/D3) ---------------------------------

    def command(self, verb: str, *args: int | float | str) -> None:
        row = command_row(verb)
        if verb == "mpm":
            # ADR 0134 D1/D7: deck-only, on every build. The bridge's live
            # routes refuse earlier (``refuse_mpm_before_wipe``); this is the
            # floor for any other caller.
            sub = args[0] if args else ""
            raise RuntimeError(
                "LiveOpsEmitter.command('mpm'): "
                + MPM_LIVE_REFUSAL.format(what=f"mpm {sub}"))
        # The token's binding is looked up by its own name, the way the
        # typed fork verbs probe theirs (``profiler``,
        # ``modal_response_history``); a missing attribute means this
        # build lacks the command, so name what the row requires.
        fn = getattr(self._ops, verb, None)
        if fn is None:
            needs = ", ".join(sorted(row.requires)) or "a stock build"
            raise RuntimeError(
                f"LiveOpsEmitter.command({verb!r}): the bound openseespy "
                f"module has no ops.{verb}; the verb requires {needs} "
                "(VERBS row, ADR 0114). Emit a deck with ops.tcl(path) / "
                "ops.py(path) for a build that has it."
            )
        fn(*args)

    # -- Staged analysis (Phase SSI-2.A) ------------------------------------
    #
    # Live execution does not currently support staged builds.  The
    # bridge's :meth:`apeSees.analyze` builds a deck, drives it
    # through this emitter, and calls :meth:`analyze` once — a model
    # shape with multiple stages would need separate analysis-chain
    # re-binding, per-stage analyze loops, ``loadConst`` /
    # ``wipeAnalysis`` interleaved, and hook-list clearing in
    # between.  Lifting this is feasible but deferred: Tcl + Py text
    # emit are the supported execution paths for staged decks in
    # Phase SSI-2.A.

    def stage_open(self, name: str) -> None:
        raise NotImplementedError(
            "LiveOpsEmitter does not support staged models in Phase "
            f"SSI-2.A (got stage_open(name={name!r})).  Use "
            "``ops.tcl(...)`` / ``ops.py(...)`` to emit a staged deck "
            "and run it via OpenSees.exe / openseespy subprocess "
            "instead."
        )

    def stage_close(self) -> None:
        raise NotImplementedError(
            "LiveOpsEmitter does not support staged models in Phase "
            "SSI-2.A.  Use ``ops.tcl(...)`` / ``ops.py(...)`` to emit "
            "a staged deck and run it via OpenSees.exe / openseespy "
            "subprocess instead."
        )

    def domain_change(self) -> None:
        """``ops.domainChange()`` — rebuild the renumbered DOF map.

        Live emit is currently NOT staged (``stage_open`` /
        ``stage_close`` raise), so this is reachable only from a
        non-staged user-driven call (e.g. someone driving live with
        a custom topology-rebuild workflow).  Forward straight to
        openseespy.
        """
        self._ops.domainChange()

    # -- Staged-analysis mutators (Phase SSI-2.E) ---------------------------
    # Same rationale as :meth:`domain_change`: reachable only outside the
    # staged emit path (which raises at ``stage_open``).  Forwards to
    # openseespy so live callers driving a hand-rolled multi-step workflow
    # have these primitives available.

    def set_time(self, t: float) -> None:
        self._ops.setTime(float(t))

    def set_creep(self, on: bool) -> None:
        self._ops.setCreep(1 if on else 0)

    def reset(self) -> None:
        self._ops.reset()

    def set_node_vel(self, node: int, dof: int, value: float) -> None:
        self._ops.setNodeVel(int(node), int(dof), float(value), "-commit")

    def set_node_accel(self, node: int, dof: int, value: float) -> None:
        self._ops.setNodeAccel(int(node), int(dof), float(value), "-commit")

    def remove_sp(self, node: int, dof: int) -> None:
        self._ops.remove("sp", int(node), int(dof))

    def remove_element(self, tag: int) -> None:
        self._swept_reach().note_removed(tag)
        self._beam3d_load_targets().note_removed(tag)
        self._ops.remove("element", int(tag))

    def update_material_stage(self, mat_tag: int, stage: int) -> None:
        """``updateMaterialStage`` alone, with no carrier sweep.

        The deck emitters precede a plastic flip of a swept material
        (``ManzariDafalias`` / ``LadrunoSANISAND``) on two or more
        carriers with ``setParameter ... materialState`` (#2445,
        ``stage_emit.MaterialStageCarriers``); this emitter does not, so
        it refuses that flip instead of initialising the first element
        only.  No bridge path reaches it today (live execution refuses a
        staged model), so the refusal guards a direct driver and any
        future staged-live lift.
        """
        n = self._swept_reach().carriers(mat_tag)
        if int(stage) >= 1 and n is not None and n >= 2:
            from .._internal.build.errors import BridgeError

            raise BridgeError(
                f"LiveOpsEmitter.update_material_stage: nDMaterial tag "
                f"{int(mat_tag)} is a ManzariDafalias / LadrunoSANISAND "
                f"material that {n} elements may carry, and the flip to "
                f"stage {int(stage)} would run Elastic2Plastic() on the "
                "first element only (issue #2445).  The live emitter sends "
                "a bare updateMaterialStage with no carrier sweep "
                "(setParameter -ele <carriers> materialState <tag>), so it "
                "refuses the flip.  Emit the deck with ops.tcl(...) / "
                "ops.py(...), which write the sweep, or give each element "
                "its own material."
            )
        self._stage_zero_ledger().user_flip(mat_tag)
        if self._reaches_engine():
            self._md_reset_watch().note_flip(mat_tag, stage)
        self._ops.updateMaterialStage(
            "-material", int(mat_tag), "-stage", int(stage),
        )

    #: Created on first use, so an emitter built with ``__new__`` (the
    #: gate tests) still has one.
    _stage0: "StageZeroLedger | None" = None
    _reach: "SweptMaterialReach | None" = None
    _beam3d_targets: "Beam3dPartialLoadTargets | None" = None
    _md_reset: "StageFlagResetWatch | None" = None

    def _md_reset_watch(self) -> StageFlagResetWatch:
        """The ManzariDafalias constructor-reset watch (#2516, #2518): fed
        only the calls that reach the engine (:meth:`_reaches_engine`), at
        rank ``None``, since this emitter drives one process."""
        if self._md_reset is None:
            self._md_reset = StageFlagResetWatch()
        return self._md_reset

    def _reaches_engine(self) -> bool:
        """Whether ``self._ops`` calls run on the engine: not inside a
        non-zero partition block, where :class:`_NoOpOps` swallows them."""
        return not isinstance(self._ops, _NoOpOps)

    def _refuse_md_static_reset(self) -> None:
        """Raise :data:`MD_STATIC_RESET_GUARD`'s message before a solve that
        could see the ManzariDafalias constructor reset, unless the engine
        this emitter drives promises the fix (:func:`engine_has_capability`:
        stock, or a fork whose ``ladrunoSchema`` lists
        ``mdStageFlagPreserved``).  The deck route asks the running build
        the same question at its start (#2518)."""
        if self._md_reset is None or not self._md_reset.pending:
            return
        ops = self._real_ops if self._in_partition else self._ops
        module = ops.module if isinstance(ops, _CoercingOps) else ops
        if engine_has_capability(
                MD_STATIC_RESET_GUARD, self._backend(), module):
            return
        from .._internal.build.errors import BridgeError

        raise BridgeError(MD_STATIC_RESET_GUARD.message)

    def _beam3d_load_targets(self) -> Beam3dPartialLoadTargets:
        if self._beam3d_targets is None:
            self._beam3d_targets = Beam3dPartialLoadTargets()
        return self._beam3d_targets

    def _swept_reach(self) -> SweptMaterialReach:
        if self._reach is None:
            self._reach = SweptMaterialReach()
        return self._reach

    def _stage_zero_ledger(self) -> StageZeroLedger:
        if self._stage0 is None:
            self._stage0 = StageZeroLedger()
        return self._stage0

    def _write_stage_zero(self) -> None:
        """Issue the owed fresh-stage calls of the class-wide groups
        (:class:`~apeGmsh.opensees._internal.build.stage_validate.
        StageZeroLedger`): at a solve verb, and at the end of
        ``apeSees.run()``, whose caller drives the solve.  First refuse a
        solve the fork's constructor reset would change
        (:meth:`_refuse_md_static_reset`), as a deck checks at that verb."""
        self._refuse_md_static_reset()
        for tag, stage in self._stage_zero_ledger().due():
            self._ops.updateMaterialStage("-material", tag, "-stage", stage)

    # -- Stress control (Phase SSI-1: initial_stress + ramping hooks) -------

    def addToParameter(
        self, tag: int, ele_tag: int, response: str,
    ) -> None:
        self._ops.addToParameter(tag, "element", ele_tag, response)

    def flip_element_stage(
        self, pid: int, ele_tags: tuple[int, ...],
    ) -> None:
        self._ops.parameter(int(pid))
        for et in ele_tags:
            self._ops.addToParameter(int(pid), "element", int(et), "stage")
        self._ops.updateParameter(int(pid), 1)
        self._ops.remove("parameter", int(pid))

    def update_parameter(
        self,
        pid: int,
        ele_tags: tuple[int, ...],
        args: tuple[str | int, ...],
        value: float,
    ) -> None:
        self._stage_zero_ledger().parameter(args)
        if self._reaches_engine():
            self._md_reset_watch().note_parameter(args, value)
        self._ops.parameter(int(pid))
        for et in ele_tags:
            self._ops.addToParameter(int(pid), "element", int(et), *args)
        self._ops.updateParameter(int(pid), float(value))
        self._ops.remove("parameter", int(pid))

    def step_hook_ramp(
        self,
        name: str,
        *,
        targets: tuple[tuple[int, float], ...],
        n_steps_to_full: float,
        phase: Literal["before", "after"] = "before",
    ) -> None:
        """Build a Python closure that ramps the parameters per step
        and register it with the in-process hook dispatcher.

        Side effects (matching the Tcl / Py emitters):

        1. Declare each parameter in the live openseespy domain.
        2. Capture per-hook state (step counter + cumulative value per
           parameter) in a dict the closure mutates.
        3. Append the closure to the before- or after-step hook list.
        4. Flip ``_step_hooks_registered`` so :meth:`analyze` wraps
           the loop with hook calls.

        The ``name`` argument is recorded for diagnostics but is not
        otherwise observable from the closure — the live dispatch does
        not need a global name lookup.
        """
        # 0. Refuse a non-finite ramp constant now, as the decks do before
        # any hook line. The proxy would refuse the first
        # ``updateParameter`` anyway, but only once the analysis is
        # under way (and an ``inf`` divisor never ramps at all).
        bad: list[str] = []
        if not math.isfinite(float(n_steps_to_full)):
            bad.append(f"n_steps_to_full is {float(n_steps_to_full)!r}")
        bad += [
            f"target of parameter {int(tag)} is {float(t)!r}"
            for tag, t in targets if not math.isfinite(float(t))
        ]
        if bad:
            raise BridgeError(
                f"step hook ramp {name!r}: {'; '.join(bad)}; openseespy "
                "passes a non-finite float (nan/inf) to the engine "
                "unchecked. Fix the value at its source (#1356)."
            )
        del name  # diagnostics-only; live dispatch is by reference.

        # 1. Declare the parameters in the live domain.
        for tag, _target in targets:
            self._ops.parameter(int(tag))

        # 2. Per-hook state — closed over by the hook function below.
        captured_targets = tuple((int(t), float(v)) for t, v in targets)
        captured_divisor = float(n_steps_to_full)
        state: dict[str, Any] = {"count": 0}
        for tag, _ in captured_targets:
            state[f"cum_{tag}"] = 0.0

        # 3. The ramp closure — same algorithm as the emitted Tcl proc:
        # advance counter, compute capped factor, emit one
        # ``updateParameter $tag $delta`` per target.
        def _ramp() -> None:
            state["count"] = state["count"] + 1
            factor = min(state["count"] / captured_divisor, 1.0)
            for tag, target in captured_targets:
                current = target * factor
                delta = current - state[f"cum_{tag}"]
                self._ops.updateParameter(tag, delta)
                state[f"cum_{tag}"] = current

        # 4. Register + flip the flag.
        if phase == "before":
            self._before_step_hooks.append(_ramp)
        else:
            self._after_step_hooks.append(_ramp)
        self._step_hooks_registered = True

    # -- Direct accessor for tests / diagnostics ----------------------------

    @property
    def ops(self) -> "_CoercingOps":
        """Return the bound openseespy module — lets live-mode users query
        state.

        Useful for ``ret = ops_emitter.ops.nodeDisp(2, 1)`` after an
        analysis runs. The module sits behind the numpy-scalar-coercing
        proxy (#1352), so a query may pass numpy integers too; the raw
        module is :func:`get_ops`.
        """
        return self._ops
