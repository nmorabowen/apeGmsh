"""The types stock OpenSees accepts and gets wrong (#3511, part of #2434).

Stock refuses most fork-only types with an error of its own. Two kinds it
does not: ``TenNodeTetrahedron``, which it integrates 6 times too soft, and
a fork-only ``integrator``, which openseespy answers with a printed warning
and then solves with another one. Both runs exit 0 with a wrong answer, so
the bridge says it instead, with one text per type. (Stock ``OpenSees.exe``
does stop at the ``integrator`` line; its deck carries the same check, which
names the fork.)

* the live route raises it on a stock build (``LiveOpsEmitter``);
* a deck pinned to stock (``OpenSeesTarget(mode="stock")``) is not written:
  :func:`fork_type_guards` raises it;
* any other deck starts with a :class:`ForkOnlyType` check, which stops it
  on a build that is not the Ladruno fork.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Literal, NamedTuple

from .errors import BridgeError

if TYPE_CHECKING:
    from ..._target import BackendInfo


#: The last sentence of every "needs the fork" refusal: the one fork signal
#: is ``ladrunoBuild()`` answering a sha
#: (:class:`~apeGmsh.opensees._target.BackendInfo`), and an older fork
#: build fails it.
UNSTAMPED_FORK_NOTE = (
    " A Ladruno fork build predating the ladrunoBuild stamp (fork PR #718, "
    "2026-08-10) reads as stock here: rebuild the fork."
)

#: Upstream ``TenNodeTetrahedron::shp3d`` sets ``xsj = Jdet`` where ``Jdet``
#: already carries the tetrahedral 1/6 (it is the element volume), and the
#: Gauss weights sum to 1/6 again, so every volume integral, stiffness,
#: mass, body force and hence every reaction, is exactly 6x too small. The
#: tags v3.7.0, v3.7.1 and v3.8.0 have it (``wg = 1/24``); v3.5.0 and v3.6.0
#: do not (``wg = 0.25``), nor does master since 2f3362a28 (2026-10-01).
#: Nothing here reads the release, so every stock build is refused. The
#: fork sets ``xsj = 6.0*Jdet``. Its fix predates its build stamp, so every
#: build that reads as the fork is right.
TET10_STOCK_MESSAGE = (
    "TenNodeTetrahedron is refused on stock OpenSees: upstream's element "
    "applies the tetrahedral 1/6 volume factor twice, so its stiffness, "
    "mass, body force and reactions are all exactly 6x too small (releases "
    "3.7.0 through 3.8.0, openseespy 3.8.0 included; upstream master has a "
    "fix since 2026-10-01). It converges to that answer without a warning, "
    "and apeGmsh does not tell stock builds apart, so it refuses all. The "
    "Ladruno fork carries the fix (fork PR #520): run it there. On stock, "
    "mesh tet4 (FourNodeTetrahedron) or hexahedra (stdBrick)."
    + UNSTAMPED_FORK_NOTE
)


def integrator_stock_message(i_type: str) -> str:
    """What a fork-only ``integrator i_type`` does on stock, and the way
    out; without :data:`UNSTAMPED_FORK_NOTE`, which every route adds."""
    return (
        f"integrator {i_type} requires the Ladruno fork build of OpenSees "
        "(fork-only). Stock openseespy accepts an unknown integrator type "
        "with no error, only a printed warning, and the analysis solves "
        "with the previous or the default integrator: a wrong answer that "
        "exits 0. Stock OpenSees.exe stops at the integrator line. Run it "
        "on the fork. On a stock build use Newmark / HHT / "
        "CentralDifference / ExplicitDifference instead."
    )


class ForkOnlyType(NamedTuple):
    """The check a deck runs at its start when it holds a type stock
    accepts and gets wrong: a build that is not the Ladruno fork stops with
    :attr:`message`.

    The deck asks what :func:`~apeGmsh.opensees._target.backend_info_of`
    asks: is there a ``ladrunoBuild`` command that answers a 40-hex sha. No
    list of builds: every stamped fork build has the type right.
    """

    #: The error the deck stops with.
    message: str


#: The guard of a deck with a ``TenNodeTetrahedron``.
TET10_FORK_GUARD = ForkOnlyType(TET10_STOCK_MESSAGE)


def integrator_fork_guard(i_type: str) -> ForkOnlyType:
    """The guard of a deck with the fork-only ``integrator i_type``."""
    return ForkOnlyType(integrator_stock_message(i_type) + UNSTAMPED_FORK_NOTE)


def fork_type_guards(
    guard: ForkOnlyType, backend: "BackendInfo | None",
) -> tuple[ForkOnlyType, ...]:
    """The guards a deck built for ``backend`` needs for the type ``guard``
    covers. A deck pinned to stock raises: it would be wrong wherever it is
    meant to run. Any other target takes the guard, a fork pin included:
    nothing in the deck keeps it off a stock binary."""
    if backend is not None and backend.kind == "stock":
        raise BridgeError(
            f"{guard.message} The deck was not written: it is pinned to "
            "stock (OpenSeesTarget(mode='stock'), or that mode read back "
            "from the archive).")
    return (guard,)


def fork_only_lines(
    guard: ForkOnlyType, dialect: 'Literal["py", "tcl"]',
) -> list[str]:
    """The deck lines that run ``guard`` in ``dialect``, unindented
    (``stage_emit.fork_guard_lines`` checks the message and calls this)."""
    if dialect == "tcl":
        return ['if {[info commands ladrunoBuild] eq "" || '
                "[catch {ladrunoBuild} _apesees_build] || "
                "![regexp {^[0-9a-fA-F]{40}$} "
                "[string trim $_apesees_build]]} {",
                f'    error "{guard.message}"',
                "}"]
    return ["try:",
            "    _apesees_build = str(ops.ladrunoBuild()).strip()",
            "except Exception:",
            "    _apesees_build = ''",
            "if len(_apesees_build) != 40 or "
            "set(_apesees_build) - set('0123456789abcdefABCDEF'):",
            f"    raise SystemExit({guard.message!r})"]
