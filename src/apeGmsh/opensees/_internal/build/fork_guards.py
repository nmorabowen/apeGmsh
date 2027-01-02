"""The Ladruno fork-build facts and the deck lines that check them.

Moved out of :mod:`.stage_emit`, which imports the public names back.
This module does not import it.
"""
from __future__ import annotations

import numbers
import re
from typing import TYPE_CHECKING, Literal, NamedTuple, Sequence, TypeAlias

from .errors import BridgeError
from .fork_types import ForkOnlyType, fork_only_lines


if TYPE_CHECKING:
    from ..._target import BackendInfo


#: The nDMaterial classes whose flip to a plastic stage runs a
#: per-instance ``Elastic2Plastic()`` that ``updateMaterialStage`` gives
#: the first carrying element only.  ``stage/_builder.py`` re-exports
#: it as ``FIRST_ELEMENT_ONLY_PLASTIC_INIT``.
SWEPT_MATERIAL_CLASSES: frozenset[str] = frozenset(
    {"ManzariDafalias", "LadrunoSANISAND"},
)

#: The element type tokens, as the ``element`` verb receives them, whose
#: element hands ``materialState <tag>`` to every integration-point
#: material, mapped to where the nDMaterial tag sits in the verb's argv:
#: an index, or ``None`` for "the integer right before the first option
#: string" (``LadrunoUP``, whose node count varies with its shape).  The
#: tokens of ``stage/_builder.MATERIAL_STATE_ELEMENTS``, one per class
#: (``SixNodeTri`` emits ``tri6n``).
MATERIAL_STATE_ELEMENT_TOKENS: dict[str, int | None] = {
    "tri6n": 8,
    "FourNodeTetrahedron": 4,
    "SSPquad": 4,
    "SSPquadUP": 4,
    "SSPbrick": 8,
    "BezierTri6": 8,
    "BezierTet10": 10,
    "LadrunoUP": None,
    "LadrunoQuad": 4,
    "LadrunoCST": 3,
    "LadrunoLST": 6,
    "LadrunoBrick": 8,
    "LadrunoBrick20": 20,
}


#: The nDMaterial wrappers, by type token (the bridge class has the same
#: name), whose ``setParameter`` hands every name on to the material they
#: wrap, mapped to the argv index of that material's tag.  An element of
#: a wrapper over a swept material is a carrier of the swept material:
#: its ``materialState <tag>`` reaches the wrapped integration points.
#: Each entry is measured against the per-element reference
#: (``tests/opensees/integration/test_md_stage_route_elements.py``):
#: ``PlaneStrain`` on stock 3.8.0 and the fork, ``StagedStrain`` on the
#: fork build 79e062367.  ``LogStrain``, ``LogStrain2D`` and
#: ``InitDefGrad`` forward ``setParameter`` in the fork source too, but
#: are not listed: over ManzariDafalias the first two end the process
#: (``ManzariDafalias::getType`` exits, on 79e062367 and at ``FORK_PIN``
#: 100eb9ae alike: a fork defect), and ``InitDefGrad`` takes only a
#: finite-strain inner (``tests/opensees/integration/
#: test_md_stage_ladruno_at_pin.py`` pins all three outcomes).  The
#: stage close refuses a multi-element plastic flip reached through any
#: primitive outside this table, so it is the one resolution both sides
#: use.
MATERIAL_STATE_WRAPPERS: dict[str, int] = {
    "PlaneStrain": 0,
    "StagedStrain": 0,
}


class ForkBuildFloor(NamedTuple):
    """A Ladruno fork build floor that an emitted deck checks at its start.

    A deck cannot order two build shas, so the floor is proven by a
    ``probe`` command: one that every fork build at or after the floor
    registers, in the classic Tcl and the Python engines alike, while
    stock OpenSees and every older fork build lack it.  The deck that
    needs the floor stops with :func:`fork_floor_message` when the
    running build has no such command (#2504).
    """

    #: The command the running build must expose.
    probe: str
    #: The floor, as the message names it.
    floor: str
    #: What goes wrong below the floor, as the message names it.
    failure: str


#: The ``materialState`` forwarding of the Ladruno continuum solids.  Fork
#: commit ``64a0341a6`` (WP-124 C10) lets ``materialState`` through
#: ``LadrunoShell::isMaterialPointToken`` to ``forwardToMaterials``.
#: Without it these elements read the name as a per-point address and
#: drop it, so a flip reaches the first element only
#: (``updateMaterialStage``) or none (``setParameter``,
#: ``updateParameter``): measured on fork build 79e062367, and forwarding
#: bit for bit at ``FORK_PIN`` 100eb9ae.  ``ladrunoSchema`` enters the
#: fork in ``d9ff64c03``, a descendant of ``64a0341a6``, so every build
#: that registers it forwards.  A build that forwards but predates the
#: command is refused (fail closed).
LADRUNO_SOLID_MATERIAL_STATE_FLOOR = ForkBuildFloor(
    probe="ladrunoSchema",
    floor="a Ladruno fork build at or after FORK_PIN 100eb9ae "
          "(fork PR #859)",
    failure="the switch reaches the first element or none, and the run "
            "gives a wrong answer without a warning (apeGmsh issues #2445, "
            "#2504)",
)

#: Element class -> the fork build floor a ``materialState`` update of
#: one of its elements needs.  The five classes emit their class name as
#: their ``element`` token, so the key is both.  One table for both sides:
#: ``stage/_builder.py`` derives its fork-floor classes from it, and the
#: deck emitters guard on it (:class:`MaterialStageCarriers`).
MATERIAL_STATE_FORK_FLOOR: dict[str, ForkBuildFloor] = {
    cls: LADRUNO_SOLID_MATERIAL_STATE_FLOOR
    for cls in ("LadrunoQuad", "LadrunoCST", "LadrunoLST", "LadrunoBrick",
                "LadrunoBrick20")
}


def fork_floor_message(floor: ForkBuildFloor) -> str:
    """The error a deck stops with below ``floor``.

    One line of plain text, so both targets quote it as is: no Tcl
    substitution character and no backslash.
    """
    classes = ", ".join(sorted(
        cls for cls, f in MATERIAL_STATE_FORK_FLOOR.items() if f == floor))
    message = (
        f"apeGmsh: this deck switches materialState on {classes} "
        f"elements, which hand it to their materials only on "
        f"{floor.floor}. The running OpenSees has no {floor.probe} "
        "command, so it is stock OpenSees or an older fork build, where "
        f"{floor.failure}. Rebuild the Ladruno fork at or after FORK_PIN."
    )
    _refuse_tcl_syntax("fork_floor_message", message)
    return message


def _refuse_tcl_syntax(who: str, message: str) -> None:
    """Raise when ``message`` holds a character Tcl would substitute:
    both targets quote a guard message as is."""
    bad = sorted(set(message) & set('[]{}$"\\\n'))
    if bad:
        raise BridgeError(
            f"{who}: {bad!r} in the guard message would be read as Tcl "
            "syntax; reword it.")


#: The Ladruno fork commit that stops the ManzariDafalias constructors
#: resetting their class-wide stage flag.
MD_STATIC_FIX_COMMIT = "43b235bbb753113c3fdee7922e6e037c9ed138df"

#: The ``ladrunoSchema`` v1 capability that promises that fix
#: (``kCapabilities`` in the fork's ``SRC/interpreter/LadrunoSchema.h``,
#: listed at ``FORK_PIN`` ``3eb195bbc``).  The fork defines a capability's
#: absence as "older build, refuse", so a v0 schema, which predates every
#: name, lacks it.
MD_STAGE_FLAG_CAPABILITY = "mdStageFlagPreserved"


class ForkBuildCapability(NamedTuple):
    """A behaviour a Ladruno fork build must promise by name before an
    emitted deck runs on it (#2518).

    Some fixes change no command and no option token, so no
    :class:`ForkBuildFloor` probe can tell a fixed build from an older
    one, and a sha cannot be ordered.  ``ladrunoSchema`` v1 lists such
    behaviours in its ``capabilities``.  The deck asks the running build:
    one without ``ladrunoBuild`` (stock) runs on; one with it runs only
    when ``ladrunoSchema`` answers schema v1 whose ``capabilities`` list
    holds :attr:`capability`.  Every other answer stops the deck with
    :attr:`message`: no ``ladrunoSchema`` command, a call that fails, a
    v0 schema, another version, or a list without the name (fail closed,
    as ``_target`` reads any version but 0 and 1 as unknown).  A
    command-existence probe would not do: v0 builds register
    ``ladrunoSchema`` too.  The live route asks the engine it drives the
    same question (:func:`engine_has_capability`).
    """

    #: The ``capabilities`` entry the running build must list.
    capability: str
    #: The error the deck stops with.
    message: str


def engine_has_capability(
    guard: ForkBuildCapability, info: "BackendInfo", ops: object,
) -> bool:
    """Whether the engine ``ops``, which ``info`` describes, passes
    ``guard``, as the deck's check would answer on it.

    A readable schema (``info.schema``, v0 or v1) answers by its
    ``capabilities``: empty for v0.  Without one, only an engine with no
    ``ladrunoBuild`` command (stock) passes; a fork whose schema is
    unknown (``schema is None``: no ``ladrunoSchema``, a failing call,
    another version, a build that answers no sha) is refused, never
    passed (fail closed).
    """
    if info.schema is not None:
        return guard.capability in info.schema.capabilities
    return not hasattr(ops, "ladrunoBuild")  # apegmsh-lint: getattr-undefined-ok fork-only OpenSees command, the one fork signal; the deck guard asks the same


class ForkBuildAllowlist(NamedTuple):
    """Ladruno fork builds that an emitted deck accepts by exact sha, or by
    the :attr:`capability` they promise.

    The deck asks the running build for ``ladrunoBuild``.  A build without
    the command runs on when :attr:`stock_runs` (stock OpenSees, which the
    guard says is right) and stops otherwise (a fork-only feature that
    stock ignores).  A build with it must answer one of :attr:`builds`, or
    pass the :class:`ForkBuildCapability` check for :attr:`capability`,
    else the deck stops with :attr:`message`: an unknown, unmeasured or
    unanswering fork build is refused (fail closed).  Used where no
    command marks the fix, so no :class:`ForkBuildFloor` probe can
    (#2516).  The shas keep the builds that carry the fix but predate its
    capability.  The live route asks :func:`fork_build_passes`.
    """

    #: The accepted ``ladrunoBuild()`` answers, 40 lowercase hex each.
    builds: tuple[str, ...]
    #: The error the deck stops with.
    message: str
    #: Whether a build without ``ladrunoBuild`` (stock) runs on.
    stock_runs: bool = True
    #: When set (with ``stock_runs`` False), a build without
    #: ``ladrunoBuild`` runs on iff its ``version`` answer starts with
    #: ``X.Y.Z`` at or after this; any other answer stops the deck.
    stock_min_version: "tuple[int, int, int] | None" = None
    #: The ``ladrunoSchema`` v1 capability that promises the fix, or
    #: ``None`` when only :attr:`builds` pass.
    capability: "str | None" = None


def fork_build_passes(guard: ForkBuildAllowlist, info: "BackendInfo") -> bool:
    """Whether ``info`` describes a fork build that passes ``guard``: a sha
    in its ``builds``, or a schema that lists its ``capability``
    (:func:`engine_has_capability`).

    Stock is always ``False``: whether stock runs is the caller's
    question.  So an unknown schema (``info.schema is None``) never
    reaches :func:`engine_has_capability`, which passes stock.
    """
    if info.build in guard.builds:
        return True
    return (
        guard.capability is not None and info.schema is not None
        and engine_has_capability(
            ForkBuildCapability(guard.capability, guard.message), info, None))


#: A check an emitted deck runs on the build at its start.
ForkBuildGuard: TypeAlias = (
    "ForkBuildFloor | ForkBuildAllowlist | ForkBuildCapability | ForkOnlyType")


#: The error :data:`MD_STATIC_RESET_GUARD` stops a deck with, and the live
#: route raises: one message on every route.
MD_STATIC_RESET_MESSAGE = (
    "apeGmsh: this model builds an element or material after a stage "
    "flipped the class-wide stage flag ManzariDafalias::mElastFlag of "
    "ManzariDafalias and LadrunoSANISAND, and solves before flipping "
    "it again. A Ladruno fork build without fork commit "
    f"{MD_STATIC_FIX_COMMIT[:9]} resets that flag in the material "
    "constructor, so every one of these materials would go back to "
    "elastic with no warning (apeGmsh issues #2444, #2518). The "
    "running OpenSees is a Ladruno fork build whose ladrunoSchema does "
    f"not report the {MD_STAGE_FLAG_CAPABILITY} capability, so it cannot "
    "be shown to carry the fix. Rebuild the Ladruno fork at FORK_PIN, "
    "flip the whole group again after the activation, or activate these "
    "elements before the flip."
)


#: The guard a deck whose solve could see the ManzariDafalias constructor
#: reset runs (:meth:`MaterialStageCarriers.solve_fork_guards`), and the
#: question the live route asks the engine it drives
#: (``LiveOpsEmitter``, :func:`engine_has_capability`).
MD_STATIC_RESET_GUARD = ForkBuildCapability(
    capability=MD_STAGE_FLAG_CAPABILITY, message=MD_STATIC_RESET_MESSAGE)


#: The ``ladrunoSchema`` v1 capability that promises ``recorder ladruno
#: ... -R tag -RN nodeTag`` (fork WP-234): the node channel records the
#: ``-R`` element nodes plus the ``-RN`` region's nodes.  A build without
#: it fails on the unknown ``-RN`` option or, older still, ignores it.
LADRUNO_NODE_REGION_CAPABILITY = "recorderLadrunoNodeRegion"

#: The error :data:`LADRUNO_NODE_REGION_GUARD` stops a deck with, and the
#: live route raises: one message on every route.
LADRUNO_NODE_REGION_MESSAGE = (
    "apeGmsh: this Ladruno recorder filters nodes and elements together "
    "(nodes_pg or nodes with elements_pg or elements), so it is emitted as "
    "two regions read by recorder ladruno -R and -RN (fork WP-234). One "
    "OpenSees region cannot hold both lists, so without -RN the nodes "
    "outside the recorded elements would be dropped with no error. The "
    "running OpenSees is a Ladruno fork build whose ladrunoSchema does not "
    f"report the {LADRUNO_NODE_REGION_CAPABILITY} capability. Rebuild the "
    "Ladruno fork at or after WP-234, or drop one of the two selectors."
)

#: The guard a deck with a ``recorder ladruno ... -RN`` line runs, and the
#: question the live route asks the engine it drives.
LADRUNO_NODE_REGION_GUARD = ForkBuildCapability(
    capability=LADRUNO_NODE_REGION_CAPABILITY,
    message=LADRUNO_NODE_REGION_MESSAGE)


#: The Ladruno fork merge that completes fork WP-202, WP-203 and WP-205:
#: ASD shell ``-pDelta``, ``responseSpectrumAnalysis -scale`` and
#: ``modalProperties`` after ``eigen -feast``.
C83_FORK_COMMIT = "c83ee812e1fa53d870004687e6b2a26e24e89d1d"

#: The ``ladrunoSchema`` v1 capability that promises ``-pDelta`` on
#: ``ASDShellQ4`` and ``ASDShellT3`` (fork WP-205, WP-209).
ASDSHELL_PDELTA_CAPABILITY = "asdShellPDelta"

#: The ``ladrunoSchema`` v1 capability that promises that, when
#: ``eigen -feast`` runs, ``modalProperties`` after it is right and does
#: not end the process (fork WP-203).  It does not promise that FEAST is
#: compiled in: a build without MKL lists it and refuses ``eigen -feast``.
FEAST_MODAL_PROPERTIES_CAPABILITY = "feastModalProperties"

#: Fork builds measured for :data:`C83_FORK_COMMIT`, by exact
#: ``ladrunoBuild()`` sha: does the build carry it?  No command marks these
#: features, and a sha cannot be ordered, so a build joins only once its
#: ancestry is checked on the fork, and a fork build not listed ``True``
#: passes only by the capability of the feature it needs,
#: :data:`ASDSHELL_PDELTA_CAPABILITY` or
#: :data:`FEAST_MODAL_PROPERTIES_CAPABILITY` (fail closed).  A
#: ``FORK_PIN`` bump adds its row (a unit lock fails otherwise).
FORK_BUILD_HAS_C83: dict[str, bool] = {
    # The maintainer's Linux venv build (4b55b87cd): c83ee812e is its ancestor
    # (GitHub compare: ahead 1633, behind 0). It was built with 4 files
    # uncommitted: the ELF symbol isolation of the Python modules, later
    # committed as fork 4a5ea8355 (build files and a test, no source).
    # tests/opensees/live/test_ladruno_c83_features_live.py passes on it.
    "4b55b87cdf5c8343968b9de59ab78de460f13389": True,
    # FORK_PIN ladruno-v20270102 (9589ac474): c83ee812e is its ancestor
    # (GitHub compare: ahead 2486, behind 0). It is 3775e2685 plus 1327
    # commits. Its ladrunoSchema lists asdShellPDelta and
    # feastModalProperties.
    "9589ac474dc1cd3943cce96b6e15db0c1f996b7e": True,
    # ladruno-v20261216 (3775e2685): c83ee812e is its ancestor
    # (GitHub compare: ahead 1159, behind 0). It is 3eb195bbc plus 571
    # commits, ending in the WP-306 MPM hardening merge.
    "3775e268551c247befb78c809ca7e9745c43cd6d": True,
    # ladruno-v20261123b (3eb195bbc): c83ee812e is its ancestor
    # (GitHub compare: ahead 588, behind 0). It is 23e0f0002 plus 121 commits: MPM two-phase particles (WP-232l,
    # OpenSees#1116), LadrunoRCConcrete add-ons (WP-241, WP-243), the
    # LadrunoNDFiber section (WP-245), the MPM footing track (WP-244),
    # `model testNDMaterial` (WP-248, OpenSees#1142) and the mpm usage
    # line naming every subcommand (OpenSees#1144).
    "3eb195bbccb8b78a8982267179a8a0b2b7e03977": True,
    # ladruno-v20261120 (23e0f0002): c83ee812e is its ancestor
    # (GitHub compare: ahead 467, behind 0). It is f9864cfec plus
    # 4 commits: WP-242, ASDShellQ4/T3 answer localAxes so
    # `recorder ladruno` writes their frames (OpenSees#1133).
    "23e0f000283675b935bfd1c00a4533550fa053e0": True,
    # ladruno-v20261119 (f9864cfec): c83ee812e is its ancestor
    # (GitHub compare: ahead 463, behind 0). It is cfe478254 plus
    # 4 commits: WP-235 `hingeStatus` beam response (OpenSees#1113)
    # and the LadrunoBondSlip reversal friction slider (OpenSees#1115).
    "f9864cfec04c92a4a602d202ffe3237e01004858": True,
    # ladruno-v20261118b (cfe478254): c83ee812e is its ancestor
    # (GitHub compare: ahead 459, behind 0). It is 3e738308c plus
    # 61 commits: WP-232k MPM soil models (SANISAND, HS/HSSmall at
    # particles), the new gridvel forms, `mpm stage`; mode F now applies
    # gridvel and refuses pforce/condForce (OpenSees#1109).
    "cfe47825407f2918081eb8083d5865206ddbfd69": True,
    # ladruno-v20261118 (3e738308c): c83ee812e is its ancestor
    # (GitHub compare: ahead 398, behind 0). It is 6ee968060 plus
    # 35 commits: MPM B-spline bases (WP-232i) and anti-locking F-bar
    # (WP-232j), the WP-234 recorder node region, and CPML late-time
    # stability.
    "3e738308c79846fe4bd76687d3af3c705a582c91": True,
    # ladruno-v20261116 (6ee968060): c83ee812e is its ancestor
    # (GitHub compare: ahead 363, behind 0). It is f0b9a1df6 plus
    # 68 commits: the crash-safe (SWMR) recorder and its torn-last-stage
    # rule, the MPM implicit mode A, writer presize and M0b measurements,
    # and the LadrunoIMKBeam -endZones loads.
    "6ee9680606e3d5d62c410d286547b8009d581159": True,
    # ladruno-v20261114 (f0b9a1df6): c83ee812e is its ancestor
    # (GitHub compare: ahead 295, behind 0). It is 6050d78e1 plus
    # 84 commits: the MPM driver, contracts and particle writer, and
    # the LadrunoHS, recorder and SANISAND fixes.
    "f0b9a1df699f9634fd89c5942d69d90fe5ad27c4": True,
    # ladruno-v20261103 (6050d78e1): c83ee812e is its ancestor
    # (GitHub compare: ahead 211, behind 0). It is 23d937bc4 plus
    # 123 commits: the LadrunoConcrete3D tangent, concrete integration,
    # beam-column, contact and integrator fixes.
    "6050d78e105bd4fc3a15ddb8ee521aa861a4dafe": True,
    # ladruno-v20261030b (23d937bc4): c83ee812e is its ancestor
    # (GitHub compare: ahead 88, behind 0). It is c9004f48d plus
    # 6 commits: summed material return codes saturate (Tri31,
    # FourNodeQuad, LadrunoQuad, Domain::update) and a recorder test.
    "23d937bc4011d1b29230671511531e23f777d78c": True,
    # ladruno-v20261030 (c9004f48d): c83ee812e is its ancestor
    # (GitHub compare: ahead 82, behind 0). It is 6ee6a04fd plus
    # 5 commits that change only LadrunoConcrete3D.
    "c9004f48db4849473c4e277665bc9fd63cb84f87": True,
    # ladruno-v20261029 (6ee6a04fd): c83ee812e is its ancestor
    # (GitHub compare: ahead 77, behind 0). It is 3 commits past
    # 9aadc76cc and changes only the release workflow.
    "6ee6a04fdc9e8a4699b9c483284151f80b48f701": True,
    # ladruno-v20261028: c83ee812e is its ancestor (GitHub
    # compare: ahead 74, behind 0).
    "9aadc76cc2fba68365d3d3d26a751fbb600f0228": True,
    # ladruno-v20261023: c83ee812e is its ancestor.
    "bdb69cea5a9fb17f474cb526e745ac5efb89b0be": True,
    # A build one commit past fork wp/209 (0f2e73c2e), on fork branch
    # build/86893bd: c83ee812e is its ancestor (GitHub compare: ahead 20,
    # behind 0).
    "86893bdf12a27799c73f5c0930b4c815d1b0592a": True,
    # The maintainer's venv build, which predates it: -pDelta runs without
    # the geometric stiffness, and modalProperties after eigen -feast exits
    # the process.
    "79e0623670c61c768357a01dff1477a4a0ef7e06": False,
}


def fork_build_has_c83(build: "str | None") -> bool:
    """Whether the build that answers ``ladrunoBuild()`` with ``build`` is
    measured to carry :data:`C83_FORK_COMMIT` (:data:`FORK_BUILD_HAS_C83`).

    ``None`` (stock, or a fork build without the stamp) and every unlisted
    sha are ``False``.
    """
    return FORK_BUILD_HAS_C83.get(build or "", False)


#: The error ``p_delta=True`` stops with below :data:`C83_FORK_COMMIT`:
#: the live route raises it and :data:`ASDSHELL_PDELTA_GUARD` stops a deck
#: with it.
ASDSHELL_PDELTA_MESSAGE = (
    "apeGmsh: p_delta=True on ASDShellQ4 or ASDShellT3 emits -pDelta, the "
    "initial-stress geometric stiffness of fork WP-205, which only a "
    "Ladruno fork build at or after fork commit "
    f"{C83_FORK_COMMIT[:9]} honours. Stock OpenSees and older fork builds "
    "accept the token and run without the geometric stiffness, a wrong "
    "answer with no warning (apeGmsh PR #2493). The running OpenSees has "
    "no ladrunoBuild command, or its ladrunoSchema does not list the "
    f"{ASDSHELL_PDELTA_CAPABILITY} capability and its ladrunoBuild sha is "
    "not one measured to carry that commit. Rebuild the Ladruno fork at "
    "FORK_PIN."
)

#: The guard a deck with an ASD shell ``-pDelta`` element runs: stock is
#: refused too, since it ignores the token.
ASDSHELL_PDELTA_GUARD = ForkBuildAllowlist(
    builds=tuple(sorted(
        sha for sha, ok in FORK_BUILD_HAS_C83.items() if ok)),
    message=ASDSHELL_PDELTA_MESSAGE,
    stock_runs=False,
    capability=ASDSHELL_PDELTA_CAPABILITY)


def is_asdshell_p_delta(
    ele_type: str, args: "Sequence[int | float | str]",
) -> bool:
    """Whether ``element ele_type ... *args`` is an ASD shell with
    ``-pDelta``: the element the live route and :data:`ASDSHELL_PDELTA_GUARD`
    hold to :data:`C83_FORK_COMMIT`."""
    return ele_type in ("ASDShellQ4", "ASDShellT3") and "-pDelta" in args


#: The error :meth:`EigenResult.modal_properties` raises after
#: ``eigen_feast`` below :data:`C83_FORK_COMMIT`.
FEAST_MODAL_PROPERTIES_MESSAGE = (
    "EigenResult.modal_properties: modalProperties after eigen -feast "
    "needs a Ladruno fork build at or after fork commit "
    f"{C83_FORK_COMMIT[:9]} (fork WP-203). An older build ends the "
    "process (DomainModalProperties: inconsistent eigenvector matrix and "
    "ID), and the running build's ladrunoSchema does not list the "
    f"{FEAST_MODAL_PROPERTIES_CAPABILITY} capability and its ladrunoBuild "
    "sha is not one measured to carry that commit. Rebuild the Ladruno "
    "fork at FORK_PIN, or call apeSees.modal_properties, which runs its own "
    "ARPACK solve."
)

#: The check :meth:`EigenResult.modal_properties` makes after
#: ``eigen_feast``, with the shas of :data:`ASDSHELL_PDELTA_GUARD`.  Live
#: only: no deck runs it.
FEAST_MODAL_PROPERTIES_GUARD = ForkBuildAllowlist(
    builds=ASDSHELL_PDELTA_GUARD.builds,
    message=FEAST_MODAL_PROPERTIES_MESSAGE,
    stock_runs=False,
    capability=FEAST_MODAL_PROPERTIES_CAPABILITY)


#: The Ladruno fork commit (fork WP-208) from which a
#: ``LadrunoMembrane`` with ``-diaphragmNodes`` or ``-f11``/``-f22``/
#: ``-f12`` passes the patch test: on ``c83ee812e``, which first parses
#: them, a uniform stretch reads ``R / (E t eps S)`` = 0.72 to 0.74.
MEMBRANE_WP208_FORK_COMMIT = "b6d3e3d212430c85760ec8f8e344c8a7bfbad92f"

#: The ``ladrunoSchema`` v1 capability that promises the
#: ``LadrunoMembrane`` options of :data:`MEMBRANE_WP208_FORK_COMMIT`.
MEMBRANE_WP208_CAPABILITY = "membraneDiaphragmOptions"

#: Fork builds measured for :data:`MEMBRANE_WP208_FORK_COMMIT`, by exact
#: ``ladrunoBuild()`` sha.  No command marks WP-208, so no
#: :class:`ForkBuildFloor` probe can, and a sha cannot be ordered: a build
#: joins once its ancestry is checked on the fork (GitHub compare), and
#: a fork build not listed ``True`` passes only by
#: :data:`MEMBRANE_WP208_CAPABILITY` (fail closed).  A
#: ``FORK_PIN`` bump adds its row (a unit lock fails otherwise).
FORK_BUILD_HAS_MEMBRANE_WP208: dict[str, bool] = {
    # The floor commit itself.
    MEMBRANE_WP208_FORK_COMMIT: True,
    # The maintainer's Linux venv build (4b55b87cd): b6d3e3d21 is its ancestor
    # (GitHub compare: ahead 1631, behind 0). It was built with 4 files
    # uncommitted: the ELF symbol isolation of the Python modules, later
    # committed as fork 4a5ea8355 (build files and a test, no source).
    # tests/opensees/live/test_ladruno_membrane_diaphragm_live.py passes
    # on it.
    "4b55b87cdf5c8343968b9de59ab78de460f13389": True,
    # FORK_PIN ladruno-v20270102 (9589ac474): b6d3e3d21 is its ancestor
    # (GitHub compare: ahead 2484, behind 0). It is 3775e2685 plus 1327
    # commits. Its ladrunoSchema lists membraneDiaphragmOptions.
    "9589ac474dc1cd3943cce96b6e15db0c1f996b7e": True,
    # ladruno-v20261216 (3775e2685): b6d3e3d21 is its ancestor
    # (GitHub compare: ahead 1157, behind 0). It is 3eb195bbc plus 571
    # commits, ending in the WP-306 MPM hardening merge.
    "3775e268551c247befb78c809ca7e9745c43cd6d": True,
    # ladruno-v20261123b (3eb195bbc): b6d3e3d21 is its ancestor
    # (GitHub compare: ahead 586, behind 0). It is 23e0f0002 plus 121 commits: MPM two-phase particles (WP-232l,
    # OpenSees#1116), LadrunoRCConcrete add-ons (WP-241, WP-243), the
    # LadrunoNDFiber section (WP-245), the MPM footing track (WP-244),
    # `model testNDMaterial` (WP-248, OpenSees#1142) and the mpm usage
    # line naming every subcommand (OpenSees#1144).
    "3eb195bbccb8b78a8982267179a8a0b2b7e03977": True,
    # ladruno-v20261120 (23e0f0002): b6d3e3d21 is its ancestor
    # (GitHub compare: ahead 465, behind 0). It is f9864cfec plus
    # 4 commits: WP-242, ASDShellQ4/T3 answer localAxes so
    # `recorder ladruno` writes their frames (OpenSees#1133).
    "23e0f000283675b935bfd1c00a4533550fa053e0": True,
    # ladruno-v20261119 (f9864cfec): b6d3e3d21 is its ancestor
    # (GitHub compare: ahead 461, behind 0). It is cfe478254 plus
    # 4 commits: WP-235 `hingeStatus` beam response (OpenSees#1113)
    # and the LadrunoBondSlip reversal friction slider (OpenSees#1115).
    "f9864cfec04c92a4a602d202ffe3237e01004858": True,
    # ladruno-v20261118b (cfe478254): b6d3e3d21 is its ancestor
    # (GitHub compare: ahead 457, behind 0). It is 3e738308c plus
    # 61 commits: WP-232k MPM soil models (SANISAND, HS/HSSmall at
    # particles), the new gridvel forms, `mpm stage`; mode F now applies
    # gridvel and refuses pforce/condForce (OpenSees#1109).
    "cfe47825407f2918081eb8083d5865206ddbfd69": True,
    # ladruno-v20261118 (3e738308c): b6d3e3d21 is its ancestor
    # (GitHub compare: ahead 396, behind 0). It is 6ee968060 plus
    # 35 commits: MPM B-spline bases (WP-232i) and anti-locking F-bar
    # (WP-232j), the WP-234 recorder node region, and CPML late-time
    # stability.
    "3e738308c79846fe4bd76687d3af3c705a582c91": True,
    # ladruno-v20261116 (6ee968060): b6d3e3d21 is its ancestor
    # (GitHub compare: ahead 361, behind 0). It is f0b9a1df6 plus
    # 68 commits: the crash-safe (SWMR) recorder and its torn-last-stage
    # rule, the MPM implicit mode A, writer presize and M0b measurements,
    # and the LadrunoIMKBeam -endZones loads.
    "6ee9680606e3d5d62c410d286547b8009d581159": True,
    # ladruno-v20261114 (f0b9a1df6): b6d3e3d21 is its ancestor
    # (GitHub compare: ahead 293, behind 0). It is 6050d78e1 plus
    # 84 commits: the MPM driver, contracts and particle writer, and
    # the LadrunoHS, recorder and SANISAND fixes.
    "f0b9a1df699f9634fd89c5942d69d90fe5ad27c4": True,
    # ladruno-v20261103 (6050d78e1): b6d3e3d21 is its ancestor
    # (GitHub compare: ahead 209, behind 0). It is 23d937bc4 plus
    # 123 commits: the LadrunoConcrete3D tangent, concrete integration,
    # beam-column, contact and integrator fixes.
    "6050d78e105bd4fc3a15ddb8ee521aa861a4dafe": True,
    # ladruno-v20261030b (23d937bc4): b6d3e3d21 is its ancestor
    # (GitHub compare: ahead 86, behind 0). It is c9004f48d plus
    # 6 commits: summed material return codes saturate (Tri31,
    # FourNodeQuad, LadrunoQuad, Domain::update) and a recorder test.
    "23d937bc4011d1b29230671511531e23f777d78c": True,
    # ladruno-v20261030 (c9004f48d): b6d3e3d21 is its ancestor
    # (GitHub compare: ahead 80, behind 0). It is 6ee6a04fd plus
    # 5 commits that change only LadrunoConcrete3D.
    "c9004f48db4849473c4e277665bc9fd63cb84f87": True,
    # ladruno-v20261029 (6ee6a04fd): b6d3e3d21 is its ancestor
    # (GitHub compare: ahead 75, behind 0). It is 3 commits past
    # 9aadc76cc and changes only the release workflow.
    "6ee6a04fdc9e8a4699b9c483284151f80b48f701": True,
    # ladruno-v20261028 (compare: ahead 72, behind 0).
    "9aadc76cc2fba68365d3d3d26a751fbb600f0228": True,
    # ladruno-v20261023: b6d3e3d21 is its ancestor.
    "bdb69cea5a9fb17f474cb526e745ac5efb89b0be": True,
    # A ladruno build after the floor (compare: ahead 15, behind 0).
    "a8bcc07e901b99bad841357ee0b8a8d1de609aec": True,
    # A local build of fork wp/209 (0f2e73c2e, ahead 17 of the floor).
    "86893bdf12a27799c73f5c0930b4c815d1b0592a": True,
    # The maintainer's venv build, which predates c83ee812e.
    "79e0623670c61c768357a01dff1477a4a0ef7e06": False,
}


def fork_build_has_membrane_wp208(build: "str | None") -> bool:
    """Whether the build that answers ``ladrunoBuild()`` with ``build`` is
    measured to carry :data:`MEMBRANE_WP208_FORK_COMMIT`.

    ``None`` (stock, or a fork build without the stamp) and every unlisted
    sha are ``False``.
    """
    return FORK_BUILD_HAS_MEMBRANE_WP208.get(build or "", False)


#: The ``LadrunoMembrane`` options that need
#: :data:`MEMBRANE_WP208_FORK_COMMIT`.
MEMBRANE_WP208_OPTIONS = ("-diaphragmNodes", "-f11", "-f22", "-f12")

#: The error a ``LadrunoMembrane`` with :data:`MEMBRANE_WP208_OPTIONS`
#: stops with below the floor: the live route raises it and
#: :data:`MEMBRANE_WP208_GUARD` stops a deck with it.
MEMBRANE_WP208_MESSAGE = (
    "apeGmsh: this LadrunoMembrane uses diaphragm_nodes= or f11=, f22=, "
    "f12=, which give the right in-plane stiffness only on a Ladruno fork "
    "build at or after fork commit "
    f"{MEMBRANE_WP208_FORK_COMMIT[:9]} (fork WP-208). Fork build "
    "c83ee812e accepts them with an in-plane stiffness 26 to 28 percent "
    "low, a wrong answer with no warning, and older builds and stock "
    "OpenSees refuse them. The running OpenSees has no ladrunoBuild "
    "command, or its ladrunoSchema does not list the "
    f"{MEMBRANE_WP208_CAPABILITY} capability and its ladrunoBuild sha is "
    "not one measured to carry that commit. Rebuild the Ladruno fork at "
    "FORK_PIN."
)

#: The guard a deck with such a membrane runs: stock is refused too, since
#: it has no ``LadrunoMembrane``.
MEMBRANE_WP208_GUARD = ForkBuildAllowlist(
    builds=tuple(sorted(
        sha for sha, ok in FORK_BUILD_HAS_MEMBRANE_WP208.items() if ok)),
    message=MEMBRANE_WP208_MESSAGE,
    stock_runs=False,
    capability=MEMBRANE_WP208_CAPABILITY)


def is_membrane_wp208(
    ele_type: str, args: "Sequence[int | float | str]",
) -> bool:
    """Whether ``element ele_type ... *args`` is a ``LadrunoMembrane`` with
    one of :data:`MEMBRANE_WP208_OPTIONS`: the element the live route and
    :data:`MEMBRANE_WP208_GUARD` hold to :data:`MEMBRANE_WP208_FORK_COMMIT`."""
    return ele_type == "LadrunoMembrane" and any(
        a in MEMBRANE_WP208_OPTIONS for a in args if isinstance(a, str))


#: The Ladruno fork commit from which every 3-D beam element the bridge
#: emits honours a 3-D ``eleLoad -beamUniform`` with a partial span or a
#: trapezoid (``wy wz wx aL bL [wyb wzb wxb]``, the fork's
#: ``Beam3dPartialUniformLoad``).  Fork WP-098 (``9d3c3216d``) adds the
#: load to ``ElasticTimoshenkoBeam3d``, ``DispBeamColumn3d`` and
#: ``LadrunoDispBeamColumn3d`` and makes ``ElasticBeam3d`` read the tail;
#: fork WP-200 (this commit, a descendant of ``9d3c3216d``) adds it to
#: the 3-D ``LadrunoIMKBeam``.  ``forceBeamColumn`` honoured it before;
#: ``LadrunoForceBeamColumn`` enters later (``9f4e92c77``) with it.
#: Fork build 79e062367, an ancestor of both, keeps only the start values
#: on ``elasticBeamColumn`` and drops the whole load on the other three
#: (``tests/opensees/live/test_beam_uniform_3d_trapezoid_live.py``).
BEAM3D_PARTIAL_LOAD_FORK_COMMIT = "34df942c75fa8006da7fa930d32645c0fd37b20f"

#: The ``ladrunoSchema`` v1 capability that promises the 3-D partial load
#: on :data:`BEAM3D_PARTIAL_LOAD_FLOOR_ELEMENTS` and everything
#: :data:`FORCE_BEAM_PARTIAL_LOAD_CAPABILITY` promises, so it is enough for
#: a load that also reaches a ``forceBeamColumn``
#: (:class:`Beam3dPartialLoadTargets`).
BEAM3D_PARTIAL_LOAD_CAPABILITY = "beam3dPartialLoad"

#: Fork builds measured for :data:`BEAM3D_PARTIAL_LOAD_FORK_COMMIT`, by
#: exact ``ladrunoBuild()`` sha.  No command marks the load, so no
#: :class:`ForkBuildFloor` probe can, and a sha cannot be ordered: a build
#: joins once its ancestry is checked on the fork by a GitHub compare
#: (a build GitHub cannot see is not listed), and a fork build not listed
#: ``True`` passes only by :data:`BEAM3D_PARTIAL_LOAD_CAPABILITY`
#: (fail closed).  A ``FORK_PIN`` bump adds its row (a unit lock fails
#: otherwise).
FORK_BUILD_HAS_BEAM3D_PARTIAL_LOAD: dict[str, bool] = {
    # The floor commit itself.
    BEAM3D_PARTIAL_LOAD_FORK_COMMIT: True,
    # The maintainer's Linux venv build (4b55b87cd): 34df942c7 is its ancestor
    # (GitHub compare: ahead 1661, behind 0). It was built with 4 files
    # uncommitted: the ELF symbol isolation of the Python modules, later
    # committed as fork 4a5ea8355 (build files and a test, no source).
    # tests/opensees/live/test_beam_uniform_3d_trapezoid_live.py passes
    # on it.
    "4b55b87cdf5c8343968b9de59ab78de460f13389": True,
    # FORK_PIN ladruno-v20270102 (9589ac474): 34df942c7 is its ancestor
    # (GitHub compare: ahead 2514, behind 0). It is 3775e2685 plus 1327
    # commits. Its ladrunoSchema lists beam3dPartialLoad.
    "9589ac474dc1cd3943cce96b6e15db0c1f996b7e": True,
    # ladruno-v20261216 (3775e2685): 34df942c7 is its ancestor
    # (GitHub compare: ahead 1187, behind 0). It is 3eb195bbc plus 571
    # commits, ending in the WP-306 MPM hardening merge.
    "3775e268551c247befb78c809ca7e9745c43cd6d": True,
    # ladruno-v20261123b (3eb195bbc): 34df942c7 is its ancestor
    # (GitHub compare: ahead 616, behind 0). It is 23e0f0002 plus 121 commits: MPM two-phase particles (WP-232l,
    # OpenSees#1116), LadrunoRCConcrete add-ons (WP-241, WP-243), the
    # LadrunoNDFiber section (WP-245), the MPM footing track (WP-244),
    # `model testNDMaterial` (WP-248, OpenSees#1142) and the mpm usage
    # line naming every subcommand (OpenSees#1144).
    "3eb195bbccb8b78a8982267179a8a0b2b7e03977": True,
    # ladruno-v20261120 (23e0f0002): 34df942c7 is its ancestor
    # (GitHub compare: ahead 495, behind 0). It is f9864cfec plus
    # 4 commits: WP-242, ASDShellQ4/T3 answer localAxes so
    # `recorder ladruno` writes their frames (OpenSees#1133).
    "23e0f000283675b935bfd1c00a4533550fa053e0": True,
    # ladruno-v20261119 (f9864cfec): 34df942c7 is its ancestor
    # (GitHub compare: ahead 491, behind 0). It is cfe478254 plus
    # 4 commits: WP-235 `hingeStatus` beam response (OpenSees#1113)
    # and the LadrunoBondSlip reversal friction slider (OpenSees#1115).
    "f9864cfec04c92a4a602d202ffe3237e01004858": True,
    # ladruno-v20261118b (cfe478254): 34df942c7 is its ancestor
    # (GitHub compare: ahead 487, behind 0). It is 3e738308c plus
    # 61 commits: WP-232k MPM soil models (SANISAND, HS/HSSmall at
    # particles), the new gridvel forms, `mpm stage`; mode F now applies
    # gridvel and refuses pforce/condForce (OpenSees#1109).
    "cfe47825407f2918081eb8083d5865206ddbfd69": True,
    # ladruno-v20261118 (3e738308c): 34df942c7 is its ancestor
    # (GitHub compare: ahead 426, behind 0). It is 6ee968060 plus
    # 35 commits: MPM B-spline bases (WP-232i) and anti-locking F-bar
    # (WP-232j), the WP-234 recorder node region, and CPML late-time
    # stability.
    "3e738308c79846fe4bd76687d3af3c705a582c91": True,
    # ladruno-v20261116 (6ee968060): 34df942c7 is its ancestor
    # (GitHub compare: ahead 391, behind 0). It is f0b9a1df6 plus
    # 68 commits: the crash-safe (SWMR) recorder and its torn-last-stage
    # rule, the MPM implicit mode A, writer presize and M0b measurements,
    # and the LadrunoIMKBeam -endZones loads.
    "6ee9680606e3d5d62c410d286547b8009d581159": True,
    # ladruno-v20261114 (f0b9a1df6): 34df942c7 is its ancestor
    # (GitHub compare: ahead 323, behind 0). It is 6050d78e1 plus
    # 84 commits: the MPM driver, contracts and particle writer, and
    # the LadrunoHS, recorder and SANISAND fixes.
    "f0b9a1df699f9634fd89c5942d69d90fe5ad27c4": True,
    # ladruno-v20261103 (6050d78e1): 34df942c7 is its ancestor
    # (GitHub compare: ahead 239, behind 0). It is 23d937bc4 plus
    # 123 commits: the LadrunoConcrete3D tangent, concrete integration,
    # beam-column, contact and integrator fixes.
    "6050d78e105bd4fc3a15ddb8ee521aa861a4dafe": True,
    # ladruno-v20261030b (23d937bc4): 34df942c7 is its ancestor
    # (GitHub compare: ahead 116, behind 0). It is c9004f48d plus
    # 6 commits: summed material return codes saturate (Tri31,
    # FourNodeQuad, LadrunoQuad, Domain::update) and a recorder test.
    "23d937bc4011d1b29230671511531e23f777d78c": True,
    # ladruno-v20261030 (c9004f48d): 34df942c7 is its ancestor
    # (GitHub compare: ahead 110, behind 0). It is 6ee6a04fd plus
    # 5 commits that change only LadrunoConcrete3D.
    "c9004f48db4849473c4e277665bc9fd63cb84f87": True,
    # ladruno-v20261029 (6ee6a04fd): 34df942c7 is its ancestor
    # (GitHub compare: ahead 105, behind 0). It is 3 commits past
    # 9aadc76cc and changes only the release workflow.
    "6ee6a04fdc9e8a4699b9c483284151f80b48f701": True,
    # ladruno-v20261028 (compare: ahead 102, behind 0).
    "9aadc76cc2fba68365d3d3d26a751fbb600f0228": True,
    # ladruno-v20261023 (compare: ahead 35, behind 0); the live
    # oracle tests/opensees/live/test_beam_uniform_3d_trapezoid_live.py
    # passes on it.
    "bdb69cea5a9fb17f474cb526e745ac5efb89b0be": True,
    # Fork WP-208, b6d3e3d21 (compare: ahead 30, behind 0).
    "b6d3e3d212430c85760ec8f8e344c8a7bfbad92f": True,
    # A ladruno build after WP-208 (compare: ahead 45, behind 0).
    "a8bcc07e901b99bad841357ee0b8a8d1de609aec": True,
    # Fork branch build/86893bd, one commit past wp/209 (compare: ahead
    # 48, behind 0).
    "86893bdf12a27799c73f5c0930b4c815d1b0592a": True,
    # The maintainer's venv build, an ancestor of 9d3c3216d: the live
    # oracle fails 24 of its 28 cases on it.
    "79e0623670c61c768357a01dff1477a4a0ef7e06": False,
}


def fork_build_has_beam3d_partial_load(build: "str | None") -> bool:
    """Whether the build that answers ``ladrunoBuild()`` with ``build`` is
    measured to carry :data:`BEAM3D_PARTIAL_LOAD_FORK_COMMIT`.

    ``None`` (stock, or a fork build without the stamp) and every unlisted
    sha are ``False``.
    """
    return FORK_BUILD_HAS_BEAM3D_PARTIAL_LOAD.get(build or "", False)


#: The error a 3-D partial or trapezoidal ``-beamUniform`` stops with below
#: the floor: the live route raises it and
#: :data:`BEAM3D_PARTIAL_LOAD_GUARD` stops a deck with it.
BEAM3D_PARTIAL_LOAD_MESSAGE = (
    "apeGmsh: a 3-D eleLoad -type -beamUniform with a partial span or a "
    "trapezoid on any element but forceBeamColumn requires the Ladruno "
    "fork at or after fork commit "
    f"{BEAM3D_PARTIAL_LOAD_FORK_COMMIT[:9]} (fork WP-098 and WP-200). "
    "Older builds give a wrong answer with no warning: fork build "
    "79e062367 keeps only the start values on elasticBeamColumn and "
    "drops the whole load on ElasticTimoshenkoBeam, dispBeamColumn and "
    "LadrunoDispBeamColumn while analyze returns 0 (apeGmsh issues "
    "#2550, #2565). The running OpenSees has no ladrunoBuild command, or "
    f"its ladrunoSchema does not list the {BEAM3D_PARTIAL_LOAD_CAPABILITY} "
    "capability and its ladrunoBuild sha is not one measured to carry that "
    "commit. "
    "Rebuild the Ladruno fork at FORK_PIN."
)

#: The guard a deck with a 3-D partial or trapezoidal ``-beamUniform``
#: runs: stock is refused too, as the live route always refused it.
BEAM3D_PARTIAL_LOAD_GUARD = ForkBuildAllowlist(
    builds=tuple(sorted(
        sha for sha, ok in FORK_BUILD_HAS_BEAM3D_PARTIAL_LOAD.items()
        if ok)),
    message=BEAM3D_PARTIAL_LOAD_MESSAGE,
    stock_runs=False,
    capability=BEAM3D_PARTIAL_LOAD_CAPABILITY)


def is_beam3d_partial_load(
    args: "Sequence[int | float | str]", ndm: int,
) -> bool:
    """Whether ``eleLoad *args`` in an ``ndm`` model is a 3-D
    ``-beamUniform`` with a partial span or a trapezoid: more than the
    three values ``wy wz wx`` after the type.  The load the live route and
    :data:`BEAM3D_PARTIAL_LOAD_GUARD` hold to
    :data:`BEAM3D_PARTIAL_LOAD_FORK_COMMIT`."""
    if ndm != 3 or "-type" not in args:
        return False
    at = list(args).index("-type")
    return (
        at + 1 < len(args) and args[at + 1] == "-beamUniform"
        and len(args) - (at + 2) > 3)


#: The element tokens whose 3-D partial or trapezoidal ``-beamUniform`` is
#: right only at or after :data:`BEAM3D_PARTIAL_LOAD_FORK_COMMIT`, counted
#: in the fork source by ``LOAD_TAG_Beam3dPartialUniformLoad`` branches:
#: ``ElasticBeam3d`` has one that ignores the tail before ``9d3c3216d``;
#: ``ElasticTimoshenkoBeam3d``, ``DispBeamColumn3d`` and
#: ``LadrunoDispBeamColumn3d`` gain theirs at ``9d3c3216d``;
#: ``LadrunoIMKBeam`` gains its at the floor; ``LadrunoForceBeamColumn``
#: first exists after the floor, so it needs it too.  Listed for the
#: record and the tests: the check itself refuses every token outside
#: :data:`BEAM3D_PARTIAL_LOAD_SAFE_ELEMENTS` (fail closed).
BEAM3D_PARTIAL_LOAD_FLOOR_ELEMENTS: frozenset[str] = frozenset({
    "elasticBeamColumn", "ElasticTimoshenkoBeam", "dispBeamColumn",
    "LadrunoDispBeamColumn", "LadrunoIMKBeam", "LadrunoForceBeamColumn",
})

#: The element tokens that honour the load without
#: :data:`BEAM3D_PARTIAL_LOAD_FORK_COMMIT`, though only on a build that
#: carries :data:`FORCE_BEAM_PARTIAL_LOAD_COMMIT`
#: (:data:`FORCE_BEAM_PARTIAL_LOAD_GUARD`).
BEAM3D_PARTIAL_LOAD_SAFE_ELEMENTS: frozenset[str] = frozenset({
    "forceBeamColumn",
})

#: The upstream OpenSees commit that makes ``ForceBeamColumn3d`` read the
#: tail of the 3-D partial load (``computeReactions`` and
#: ``computeSectionForces``).  Builds before it ignore the trapezoid part,
#: and the ``OPS_VERSION`` 3.6.0 tag, which predates it, carries no
#: partial-load branch at all.
FORCE_BEAM_PARTIAL_LOAD_COMMIT = "f4c791df6a5886cd0a98e08be29582ae691eaa1c"

#: The first ``OPS_VERSION`` every build of which carries
#: :data:`FORCE_BEAM_PARTIAL_LOAD_COMMIT`: upstream ``f1d16ac7f`` sets
#: "3.7.0" and descends from it (GitHub compare: ahead 212, behind 0), and
#: tag v3.7.0 contains it.  "3.6.0" names builds on both sides (tag v3.6.0
#: is 652 commits behind it), so a build that answers 3.6.0 is refused,
#: openseespy 3.6.0.3 included although it carries the fix.
FORCE_BEAM_PARTIAL_LOAD_STOCK_VERSION: tuple[int, int, int] = (3, 7, 0)

#: The ``ladrunoSchema`` v1 capability that promises the 3-D
#: partial load on ``forceBeamColumn``
#: (:data:`FORCE_BEAM_PARTIAL_LOAD_COMMIT`).
FORCE_BEAM_PARTIAL_LOAD_CAPABILITY = "forceBeamPartialLoad"

#: Fork builds measured for :data:`FORCE_BEAM_PARTIAL_LOAD_COMMIT`, by
#: exact ``ladrunoBuild()`` sha, each by a GitHub compare on the fork.
#: A fork build not listed ``True`` passes only by
#: :data:`FORCE_BEAM_PARTIAL_LOAD_CAPABILITY` (fail closed).  A
#: ``FORK_PIN`` bump adds its row (a unit lock fails otherwise).
FORK_BUILD_HAS_FORCE_BEAM_PARTIAL_LOAD: dict[str, bool] = {
    # The 3-D partial-load floor commit (compare: ahead 4045, behind 0).
    BEAM3D_PARTIAL_LOAD_FORK_COMMIT: True,
    # The maintainer's Linux venv build (4b55b87cd): f4c791df6 is its ancestor
    # (GitHub compare: ahead 5706, behind 0). It was built with 4 files
    # uncommitted: the ELF symbol isolation of the Python modules, later
    # committed as fork 4a5ea8355 (build files and a test, no source).
    # tests/opensees/live/test_beam_uniform_3d_trapezoid_live.py passes
    # forceBeamColumn on it.
    "4b55b87cdf5c8343968b9de59ab78de460f13389": True,
    # FORK_PIN ladruno-v20270102 (9589ac474): f4c791df6 is its ancestor
    # (GitHub compare: ahead 6559, behind 0). It is 3775e2685 plus 1327
    # commits. Its ladrunoSchema lists forceBeamPartialLoad.
    "9589ac474dc1cd3943cce96b6e15db0c1f996b7e": True,
    # ladruno-v20261216 (3775e2685): f4c791df6 is its ancestor
    # (GitHub compare: ahead 5232, behind 0). It is 3eb195bbc plus 571
    # commits, ending in the WP-306 MPM hardening merge.
    "3775e268551c247befb78c809ca7e9745c43cd6d": True,
    # ladruno-v20261123b (3eb195bbc): f4c791df6 is its ancestor
    # (GitHub compare: ahead 4661, behind 0). It is 23e0f0002 plus 121 commits: MPM two-phase particles (WP-232l,
    # OpenSees#1116), LadrunoRCConcrete add-ons (WP-241, WP-243), the
    # LadrunoNDFiber section (WP-245), the MPM footing track (WP-244),
    # `model testNDMaterial` (WP-248, OpenSees#1142) and the mpm usage
    # line naming every subcommand (OpenSees#1144).
    "3eb195bbccb8b78a8982267179a8a0b2b7e03977": True,
    # ladruno-v20261120 (23e0f0002): f4c791df6 is its ancestor
    # (GitHub compare: ahead 4540, behind 0). It is f9864cfec plus
    # 4 commits: WP-242, ASDShellQ4/T3 answer localAxes so
    # `recorder ladruno` writes their frames (OpenSees#1133).
    "23e0f000283675b935bfd1c00a4533550fa053e0": True,
    # ladruno-v20261119 (f9864cfec): f4c791df6 is its ancestor
    # (GitHub compare: ahead 4536, behind 0). It is cfe478254 plus
    # 4 commits: WP-235 `hingeStatus` beam response (OpenSees#1113)
    # and the LadrunoBondSlip reversal friction slider (OpenSees#1115).
    "f9864cfec04c92a4a602d202ffe3237e01004858": True,
    # ladruno-v20261118b (cfe478254): f4c791df6 is its ancestor
    # (GitHub compare: ahead 4532, behind 0). It is 3e738308c plus
    # 61 commits: WP-232k MPM soil models (SANISAND, HS/HSSmall at
    # particles), the new gridvel forms, `mpm stage`; mode F now applies
    # gridvel and refuses pforce/condForce (OpenSees#1109).
    "cfe47825407f2918081eb8083d5865206ddbfd69": True,
    # ladruno-v20261118 (3e738308c): f4c791df6 is its ancestor
    # (GitHub compare: ahead 4471, behind 0). It is 6ee968060 plus
    # 35 commits: MPM B-spline bases (WP-232i) and anti-locking F-bar
    # (WP-232j), the WP-234 recorder node region, and CPML late-time
    # stability.
    "3e738308c79846fe4bd76687d3af3c705a582c91": True,
    # ladruno-v20261116 (6ee968060): f4c791df6 is its ancestor
    # (GitHub compare: ahead 4436, behind 0). It is f0b9a1df6 plus
    # 68 commits: the crash-safe (SWMR) recorder and its torn-last-stage
    # rule, the MPM implicit mode A, writer presize and M0b measurements,
    # and the LadrunoIMKBeam -endZones loads.
    "6ee9680606e3d5d62c410d286547b8009d581159": True,
    # ladruno-v20261114 (f0b9a1df6): f4c791df6 is its ancestor
    # (GitHub compare: ahead 4368, behind 0). It is 6050d78e1 plus
    # 84 commits: the MPM driver, contracts and particle writer, and
    # the LadrunoHS, recorder and SANISAND fixes.
    "f0b9a1df699f9634fd89c5942d69d90fe5ad27c4": True,
    # ladruno-v20261103 (6050d78e1): f4c791df6 is its ancestor
    # (GitHub compare: ahead 4284, behind 0). It is 23d937bc4 plus
    # 123 commits: the LadrunoConcrete3D tangent, concrete integration,
    # beam-column, contact and integrator fixes.
    "6050d78e105bd4fc3a15ddb8ee521aa861a4dafe": True,
    # ladruno-v20261030b (23d937bc4): f4c791df6 is its ancestor
    # (GitHub compare: ahead 4161, behind 0). It is c9004f48d plus
    # 6 commits: summed material return codes saturate (Tri31,
    # FourNodeQuad, LadrunoQuad, Domain::update) and a recorder test.
    "23d937bc4011d1b29230671511531e23f777d78c": True,
    # ladruno-v20261030 (c9004f48d): f4c791df6 is its ancestor
    # (GitHub compare: ahead 4155, behind 0). It is 6ee6a04fd plus
    # 5 commits that change only LadrunoConcrete3D.
    "c9004f48db4849473c4e277665bc9fd63cb84f87": True,
    # ladruno-v20261029 (6ee6a04fd): f4c791df6 is its ancestor
    # (GitHub compare: ahead 4150, behind 0). It is 3 commits past
    # 9aadc76cc and changes only the release workflow.
    "6ee6a04fdc9e8a4699b9c483284151f80b48f701": True,
    # ladruno-v20261028 (compare: ahead 4147, behind 0).
    "9aadc76cc2fba68365d3d3d26a751fbb600f0228": True,
    # ladruno-v20261023 (compare: ahead 4080, behind 0).
    "bdb69cea5a9fb17f474cb526e745ac5efb89b0be": True,
    # Fork WP-208 (compare: ahead 4075, behind 0).
    "b6d3e3d212430c85760ec8f8e344c8a7bfbad92f": True,
    # A ladruno build after WP-208 (compare: ahead 4090, behind 0).
    "a8bcc07e901b99bad841357ee0b8a8d1de609aec": True,
    # Fork branch build/86893bd (compare: ahead 4093, behind 0).
    "86893bdf12a27799c73f5c0930b4c815d1b0592a": True,
    # The maintainer's venv build (compare: ahead 3472, behind 0); the
    # live oracle passes forceBeamColumn on it.
    "79e0623670c61c768357a01dff1477a4a0ef7e06": True,
}


def fork_build_has_force_beam_partial_load(build: "str | None") -> bool:
    """Whether the fork build that answers ``ladrunoBuild()`` with
    ``build`` is measured to carry :data:`FORCE_BEAM_PARTIAL_LOAD_COMMIT`.

    ``None`` and every unlisted sha are ``False``.
    """
    return FORK_BUILD_HAS_FORCE_BEAM_PARTIAL_LOAD.get(build or "", False)


def stock_version_has_force_beam_partial_load(version: object) -> bool:
    """Whether a stock build that answers ``version()`` with ``version``
    carries :data:`FORCE_BEAM_PARTIAL_LOAD_COMMIT`
    (:data:`FORCE_BEAM_PARTIAL_LOAD_STOCK_VERSION`).  An answer that does
    not start with ``X.Y.Z`` is ``False``."""
    parsed = parse_ops_version(version)
    return parsed is not None and (
        parsed >= FORCE_BEAM_PARTIAL_LOAD_STOCK_VERSION)


#: The error a 3-D partial or trapezoidal ``-beamUniform`` on
#: ``forceBeamColumn`` alone stops with on a build that lacks
#: :data:`FORCE_BEAM_PARTIAL_LOAD_COMMIT`.
FORCE_BEAM_PARTIAL_LOAD_MESSAGE = (
    "apeGmsh: a 3-D eleLoad -type -beamUniform with a partial span or a "
    "trapezoid on forceBeamColumn needs a build with upstream OpenSees "
    f"commit {FORCE_BEAM_PARTIAL_LOAD_COMMIT[:9]}: OpenSees "
    f"{'.'.join(map(str, FORCE_BEAM_PARTIAL_LOAD_STOCK_VERSION))} or "
    "later, or a Ladruno fork build that promises or is measured to carry "
    "it. Older builds "
    "drop the trapezoid part or the whole load, a wrong answer with no "
    "warning (apeGmsh issue #2565). The running OpenSees reports a "
    "version before that or one that cannot be read, or it is a fork build "
    "whose ladrunoSchema does not list the "
    f"{FORCE_BEAM_PARTIAL_LOAD_CAPABILITY} capability and whose "
    "ladrunoBuild sha is not one measured to carry the commit. "
    "openseespy 3.6.0.3 "
    "carries it but reports 3.6.0 like the 3.6.0 builds without it, so it "
    "is refused too. Upgrade OpenSees, or rebuild the Ladruno fork at "
    "FORK_PIN."
)

#: The guard a deck runs when its 3-D partial load reaches
#: ``forceBeamColumn`` alone: a fork build that is listed or promises
#: :data:`FORCE_BEAM_PARTIAL_LOAD_CAPABILITY`, or stock at or after
#: :data:`FORCE_BEAM_PARTIAL_LOAD_STOCK_VERSION`.
FORCE_BEAM_PARTIAL_LOAD_GUARD = ForkBuildAllowlist(
    builds=tuple(sorted(
        sha for sha, ok in FORK_BUILD_HAS_FORCE_BEAM_PARTIAL_LOAD.items()
        if ok)),
    message=FORCE_BEAM_PARTIAL_LOAD_MESSAGE,
    stock_runs=False,
    stock_min_version=FORCE_BEAM_PARTIAL_LOAD_STOCK_VERSION,
    capability=FORCE_BEAM_PARTIAL_LOAD_CAPABILITY)


class Beam3dPartialLoadTargets:
    """Which build a 3-D partial or trapezoidal ``-beamUniform`` needs,
    from the element tags it reaches.

    An emitter notes every element it creates and removes.  Only the tags
    of :data:`BEAM3D_PARTIAL_LOAD_SAFE_ELEMENTS` are kept, so the memory is
    theirs and nothing else.  A load whose every target is a kept tag needs
    :data:`FORCE_BEAM_PARTIAL_LOAD_GUARD`; one with any other target (a
    listed element, an unknown token, a tag never created, or a target list
    other than ``-ele t1 t2 ...``) needs :data:`BEAM3D_PARTIAL_LOAD_GUARD`
    (fail closed).  That guard alone covers a load on both kinds: its
    commit and its capability include the ``forceBeamColumn`` fix.
    """

    def __init__(self) -> None:
        self._safe: set[int] = set()

    def note_element(self, ele_type: str, tag: int) -> None:
        if ele_type in BEAM3D_PARTIAL_LOAD_SAFE_ELEMENTS:
            self._safe.add(int(tag))
        else:
            self._safe.discard(int(tag))

    def note_removed(self, tag: int) -> None:
        self._safe.discard(int(tag))

    def guard_for(
        self, args: "Sequence[int | float | str]", ndm: int,
    ) -> "ForkBuildAllowlist | None":
        """The guard ``eleLoad *args`` in an ``ndm`` model needs, or
        ``None`` for a load outside this check."""
        if not is_beam3d_partial_load(args, ndm):
            return None
        if not args or args[0] != "-ele":
            return BEAM3D_PARTIAL_LOAD_GUARD
        targets = args[1:list(args).index("-type")]
        if not targets or any(
                isinstance(t, bool) or not isinstance(t, numbers.Integral)
                or int(t) not in self._safe for t in targets):
            return BEAM3D_PARTIAL_LOAD_GUARD
        return FORCE_BEAM_PARTIAL_LOAD_GUARD


def fork_guard_lines(
    guard: ForkBuildGuard, dialect: 'Literal["py", "tcl"]',
) -> list[str]:
    """The deck lines that run ``guard`` in ``dialect``, unindented.

    A :class:`ForkBuildFloor` stops the deck when the build lacks its
    probe command; a :class:`ForkBuildAllowlist` when the build has
    ``ladrunoBuild`` and neither answers a listed sha nor lists the
    guard's capability, or lacks it and the guard is not ``stock_runs``;
    a :class:`ForkBuildCapability` when
    the build has ``ladrunoBuild`` and its ``ladrunoSchema`` is not a v1
    schema listing the capability; a :class:`~.fork_types.ForkOnlyType`
    when the build is not the fork.  Any other object raises.
    """
    if isinstance(guard, ForkOnlyType):
        _refuse_tcl_syntax("ForkOnlyType", guard.message)
        return fork_only_lines(guard, dialect)
    if isinstance(guard, ForkBuildCapability):
        return _capability_lines(guard, dialect)
    if isinstance(guard, ForkBuildFloor):
        message = fork_floor_message(guard)
        if dialect == "tcl":
            return [f'if {{[info commands {guard.probe}] eq ""}} {{',
                    f'    error "{message}"',
                    "}"]
        return [f"if not hasattr(ops, {guard.probe!r}):",
                f"    raise SystemExit({message!r})"]
    if isinstance(guard, ForkBuildAllowlist):
        _refuse_tcl_syntax("ForkBuildAllowlist", guard.message)
        for sha in guard.builds:
            if len(sha) != 40 or set(sha) - set("0123456789abcdef"):
                raise BridgeError(
                    f"ForkBuildAllowlist: {sha!r} is not a 40-hex "
                    "ladrunoBuild sha.")
        if guard.stock_min_version is not None:
            return _versioned_allowlist_lines(guard, dialect)
        if dialect == "tcl":
            refused = _tcl_fork_refused(guard)
            if not guard.stock_runs:
                return ['if {[info commands ladrunoBuild] eq "" || '
                        f"{refused}}} {{",
                        f'    error "{guard.message}"',
                        "}"]
            return ['if {[info commands ladrunoBuild] ne ""} {',
                    f"    if {{{refused}}} {{",
                    f'        error "{guard.message}"',
                    "    }",
                    "}"]
        lines = _py_fork_refused(guard)
        if not guard.stock_runs:
            return lines
        return ["if hasattr(ops, 'ladrunoBuild'):",
                *(f"    {line}" for line in lines)]
    raise BridgeError(
        f"fork_guard_lines: {type(guard).__name__} is not a fork build "
        "guard (ForkBuildFloor, ForkBuildAllowlist, ForkBuildCapability or "
        "ForkOnlyType).")


#: A capability name the guards can quote as is: in a Tcl regexp, in a
#: Python string literal, and as a JSON string without escapes.
_CAPABILITY_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]*")


def _tcl_fork_refused(guard: ForkBuildAllowlist) -> str:
    """The Tcl condition, inside an ``if {...}``, that a build with
    ``ladrunoBuild`` fails ``guard``: no listed sha and no capability."""
    unlisted = (
        "[catch {ladrunoBuild} _apesees_build] || "
        f"[lsearch -exact {{{' '.join(guard.builds)}}} "
        "[string trim $_apesees_build]] < 0")
    if guard.capability is None:
        return unlisted
    return f"({unlisted}) && ({_tcl_lacks_capability(guard.capability)})"


def _py_fork_refused(guard: ForkBuildAllowlist) -> list[str]:
    """The py deck lines that stop a build which fails ``guard``: no listed
    sha and no capability.  A build without ``ladrunoBuild`` fails."""
    lines = ["try:",
             "    _apesees_build = str(ops.ladrunoBuild()).strip()",
             "except Exception:",
             "    _apesees_build = ''",
             f"if _apesees_build not in {tuple(guard.builds)!r}:"]
    if guard.capability is None:
        return [*lines, f"    raise SystemExit({guard.message!r})"]
    return [*lines,
            *(f"    {line}" for line in _py_has_capability(guard.capability)),
            "    if not (hasattr(ops, 'ladrunoBuild') and _apesees_ok):",
            f"        raise SystemExit({guard.message!r})"]


def _check_capability_name(cap: str) -> None:
    if not _CAPABILITY_RE.fullmatch(cap):
        raise BridgeError(
            f"ForkBuildCapability: {cap!r} is not a ladrunoSchema "
            "capability name (a letter, then letters, digits or _).")


def _tcl_lacks_capability(cap: str) -> str:
    """The Tcl condition, inside an ``if {...}``, that the build's
    ``ladrunoSchema`` is not a v1 schema listing ``cap``.

    Tcl has no JSON parser, so it matches the compact JSON the fork
    renders: ``"schema_version":1`` (not 10, not 1.0) and the name
    quoted as one entry of the ``"capabilities":[...]`` list (after the
    ``[`` or a comma, before a comma or the ``]``).
    """
    _check_capability_name(cap)
    return ('[info commands ladrunoSchema] eq "" || '
            "[catch {ladrunoSchema} _apesees_schema] || "
            r'![regexp {"schema_version"\s*:\s*1([^0-9.eE]|$)} '
            "$_apesees_schema] || "
            r'![regexp {"capabilities"\s*:\s*\[(\s*|[^]]*,\s*)"'
            f'{cap}'
            r'"\s*[],]} $_apesees_schema]')


def _py_has_capability(cap: str) -> list[str]:
    """The py deck lines that set ``_apesees_ok`` to whether the build's
    ``ladrunoSchema``, read with ``json.loads``, is a v1 schema listing
    ``cap``."""
    _check_capability_name(cap)
    return ["try:",
            "    import json as _apesees_json",
            "    _apesees_schema = _apesees_json.loads(ops.ladrunoSchema())",
            "    _apesees_v = _apesees_schema['schema_version']",
            "    _apesees_caps = _apesees_schema['capabilities']",
            "    _apesees_ok = (type(_apesees_v) is int and _apesees_v == 1"
            f" and type(_apesees_caps) is list and {cap!r} in _apesees_caps)",
            "except Exception:",
            "    _apesees_ok = False"]


def _capability_lines(
    guard: ForkBuildCapability, dialect: 'Literal["py", "tcl"]',
) -> list[str]:
    """:func:`fork_guard_lines` for a :class:`ForkBuildCapability`: a build
    without ``ladrunoBuild`` runs on, one with it must list the
    capability."""
    _refuse_tcl_syntax("ForkBuildCapability", guard.message)
    if dialect == "tcl":
        return ['if {[info commands ladrunoBuild] ne ""} {',
                f"    if {{{_tcl_lacks_capability(guard.capability)}}} {{",
                f'        error "{guard.message}"',
                "    }",
                "}"]
    return ["if hasattr(ops, 'ladrunoBuild'):",
            *(f"    {line}" for line in _py_has_capability(guard.capability)),
            "    if not _apesees_ok:",
            f"        raise SystemExit({guard.message!r})"]


def parse_ops_version(text: object) -> "tuple[int, int, int] | None":
    """The ``X.Y.Z`` an OpenSees ``version`` answer starts with (both
    interpreters return ``OPS_VERSION`` as is, e.g. ``"3.8.0"``), or
    ``None`` when it starts with anything else."""
    m = _OPS_VERSION_RE.match(str(text))
    if m is None:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


_OPS_VERSION_RE = re.compile(r"\s*(\d+)\.(\d+)\.(\d+)")


def _versioned_allowlist_lines(
    guard: ForkBuildAllowlist, dialect: 'Literal["py", "tcl"]',
) -> list[str]:
    """:func:`fork_guard_lines` for an allowlist whose stock side runs on
    from :attr:`ForkBuildAllowlist.stock_min_version`."""
    assert guard.stock_min_version is not None
    if guard.stock_runs:
        raise BridgeError(
            "ForkBuildAllowlist: stock_min_version needs stock_runs=False.")
    floor = guard.stock_min_version
    if dialect == "tcl":
        return [
            'if {[info commands ladrunoBuild] eq ""} {',
            "    if {[catch {version} _apesees_version] || "
            r"![regexp {^\s*(\d+\.\d+\.\d+)} $_apesees_version "
            "-> _apesees_v] || "
            f"[package vcompare $_apesees_v {'.'.join(map(str, floor))}] "
            "< 0} {",
            f'        error "{guard.message}"',
            "    }",
            f"}} elseif {{{_tcl_fork_refused(guard)}}} {{",
            f'    error "{guard.message}"',
            "}"]
    return [
        "if hasattr(ops, 'ladrunoBuild'):",
        *(f"    {line}" for line in _py_fork_refused(guard)),
        "else:",
        "    import re as _apesees_re",
        "    try:",
        "        _apesees_version = str(ops.version())",
        "    except Exception:",
        "        _apesees_version = ''",
        "    _apesees_v = _apesees_re.match("
        r"r'\s*(\d+)\.(\d+)\.(\d+)', _apesees_version)",
        "    if _apesees_v is None or tuple("
        f"int(g) for g in _apesees_v.groups()) < {floor!r}:",
        f"        raise SystemExit({guard.message!r})"]


def _carried_material_tag(
    token: str, argv: "Sequence[int | float | str]",
) -> int:
    """The nDMaterial tag an element of ``token`` carries in ``argv``.

    Raises :class:`BridgeError` when ``argv`` does not hold an integer
    where :data:`MATERIAL_STATE_ELEMENT_TOKENS` says the tag sits.
    """
    where = MATERIAL_STATE_ELEMENT_TOKENS[token]
    if where is None:
        first_str = next(
            (i for i, v in enumerate(argv) if isinstance(v, str)), None)
        where = -1 if first_str is None else first_str - 1
    value = argv[where] if 0 <= where < len(argv) else None
    if isinstance(value, bool) or not isinstance(value, int):
        raise BridgeError(
            f"element {token}: no nDMaterial tag at argv position {where} "
            f"of {tuple(argv)!r}; the stage-flip sweep cannot tell which "
            "material the element carries.  Update "
            "MATERIAL_STATE_ELEMENT_TOKENS with the element's grammar."
        )
    return int(value)
