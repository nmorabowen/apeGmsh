"""OpenSees runtime target + capability resolution.

apeGmsh hands a model to OpenSees over three independent paths, each
binding a *different* runtime:

* **live / in-process** — ``ops.run()`` / ``ops.analyze()`` drive
  ``import openseespy.opensees`` from the active interpreter;
* **Tcl subprocess** — ``ops.tcl(path, run=True)`` shells out to an
  ``OpenSees`` Tcl binary;
* **openseespy subprocess** — ``ops.py(path, run=True)`` shells out to a
  python interpreter that has openseespy installed.

:class:`OpenSeesTarget` is the single, explicit seam that says *which*
runtime each subprocess path binds, and asserts an expectation on the
live path.  Without it, resolution falls back to environment variables
(``$OPENSEES_BIN`` / ``$OPENSEES_VENV``) and ``PATH`` exactly as before
— the target only ever *overrides* that fallback, never removes it.

Fork-ness is **not** a path.  Pointing ``binary=`` at the Ladruno fork
build does not, by itself, tell apeGmsh the build has ``BezierTet10`` —
that stays a capability detected at the point of use (see
:mod:`apeGmsh.opensees.emitter.live`).  ``require_fork`` (or
``mode="fork"``) is the one place a target carries a fork
*expectation*, and it governs only the **live** path: you cannot swap
``import openseespy`` under a running interpreter, so ``binary`` /
``python`` are inert for live execution and ``require_fork`` simply
fails loud at the ``run()`` / ``analyze()`` boundary instead of three
primitives deep.

What the imported binary *is* has one answer, :class:`BackendInfo`,
computed by :func:`backend_info_of` from a single signal: the fork-only
``ladrunoBuild()`` command returning a git sha.  The live resolver
(:func:`apeGmsh.opensees.emitter.live.get_backend_info`) owns it; the
backend name, the build stamp and :attr:`OpenSeesCapabilities.has_fork`
all derive from it, so they cannot disagree.

A fork build that also answers ``ladrunoSchema()`` (fork PR #972, schema
v0) describes its own surface: the commands this engine registers and the
option tokens each fail-closed parser accepts.  :func:`backend_info_of`
parses it into :class:`LadrunoSchema` on :attr:`BackendInfo.schema`.  Any
doubt about it (an absent command, a raise, malformed JSON, another
``schema_version``, a wrong shape, a ``build`` that disagrees with
``ladrunoBuild()``) reads as *unknown capabilities*, ``schema is None``,
and never changes ``kind`` or ``build``.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
from dataclasses import dataclass
from typing import Any, Literal

#: What a backend is: the Ladruno fork, or stock OpenSees.
BackendKind = Literal["fork", "stock"]

#: How a target picks its backend kind: ``"auto"`` follows the imported
#: binary's :class:`BackendInfo`; ``"fork"`` / ``"stock"`` pin it.
TargetMode = Literal["auto", "fork", "stock"]

_TARGET_MODES: frozenset[str] = frozenset({"auto", "fork", "stock"})

#: A full git commit hash, which is what ``ladrunoBuild()`` returns on a
#: fork build compiled from a git checkout (CMake stamps
#: ``git log -1 --format=%H``; a build outside git answers ``"unknown"``).
_SHA_RE = re.compile(r"[0-9a-fA-F]{40}")


_V0_KEYS: frozenset[str] = frozenset(
    {"build", "commands", "engine", "options", "schema_version"}
)

#: The ``ladrunoSchema`` versions this module reads, each with its exact
#: top-level key set; any other version is unknown.  Fork WP-185's
#: ``SRC/interpreter/LadrunoSchema.h`` (apeGmsh#2517): v1 is v0 plus a
#: sorted ``capabilities`` list, every other key keeping its v0 meaning.
#: v0 is still read, since fork builds before v1 (ladruno-v20261023,
#: bdb69cea5) answer it.
_SCHEMA_KEYS: dict[int, frozenset[str]] = {
    0: _V0_KEYS,
    1: _V0_KEYS | {"capabilities"},
}
_OPTION_KEYS: frozenset[str] = frozenset({"nargs", "since"})


@dataclass(frozen=True)
class LadrunoOption:
    """One option token a fork parser accepts, as ``ladrunoSchema`` v0 says."""

    nargs: int | str
    """How many values follow the token: an ``int``, or a word such as ``"list"``."""
    since: str
    """The fork change that added the token (e.g. ``"PR-263"``).

    Informational and opaque: it names a change, not a position in an
    order, so it is never compared or sorted.
    """


@dataclass(frozen=True)
class LadrunoSchema:
    """The fork's self-description, parsed from ``ladrunoSchema()`` v0 or v1.

    Hashable (no ``dict`` field), so :class:`BackendInfo` stays hashable.
    Built only by :func:`backend_info_of`, and only from a schema that
    passed every check; a doubtful one is ``None`` on the info instead.
    """

    schema_version: int
    """``0`` or ``1`` (a key of ``_SCHEMA_KEYS``); any other version is not parsed."""
    build: str
    """The 40-char sha, equal to ``ladrunoBuild()`` of the same module."""
    engine: str
    """Which engine answered (``"dl"`` in-process, ``"classic"`` Tcl).

    ``commands`` lists what *this* engine registers; the classic and the DL
    link register different sets.
    """
    commands: frozenset[str]
    """The Ladruno commands this engine registers."""
    options: tuple[tuple[str, tuple[tuple[str, LadrunoOption], ...]], ...]
    """``((owner, ((token, LadrunoOption), ...)), ...)``, sorted by name."""
    capabilities: frozenset[str] = frozenset()
    """The behaviours the build promises (v1 ``capabilities``).

    Empty for a v0 schema: the fork reads a name's absence as "older
    build, refuse", and v0 predates every name.
    """

    def option(self, owner: str, token: str) -> LadrunoOption | None:
        """The spec for ``token`` on ``owner``, or ``None`` if it is not listed."""
        for name, tokens in self.options:
            if name == owner:
                for tok, spec in tokens:
                    if tok == token:
                        return spec
                return None
        return None

    def supports_option(self, owner: str, token: str) -> bool:
        """``True`` iff ``token`` is listed under ``owner``."""
        return self.option(owner, token) is not None

    def has_command(self, name: str) -> bool:
        """``True`` iff this engine (:attr:`engine`) registers ``name``."""
        return name in self.commands


@dataclass(frozen=True)
class BackendInfo:
    """What the imported OpenSees binary is: the resolver's one verdict.

    The **only** fork signal is ``ops.ladrunoBuild()`` returning a 40-char
    git sha (fork PR #718, 2026-08-10).  Consequences, each deliberate:

    * a fork build predating ``ladrunoBuild`` reads as ``"stock"``;
    * a ``ladrunoBuild()`` that raises, or returns a non-string, an empty
      string or anything that is not a sha (``"unknown"`` from a build
      outside git), reads as ``"stock"`` with ``build=None``;
    * the probe never raises.

    Built by :func:`backend_info_of`; the live resolver caches the one for
    the module it bound
    (:func:`apeGmsh.opensees.emitter.live.get_backend_info`).

    :attr:`schema` adds what the build can do, when the build says so
    (``ladrunoSchema`` v0).  The queries :meth:`supports_option` and
    :meth:`has_command` answer ``True`` / ``False`` from a known schema and
    ``None`` (unknown) without one: an unknown answer is never ``False``.
    """

    kind: BackendKind
    """``"fork"`` iff ``build`` is a sha, else ``"stock"``."""
    build: str | None
    """The 40-char git sha from ``ladrunoBuild()``, or ``None``."""
    version: str | None
    """``ops.version()`` as a string, or ``None`` if it is absent or raises."""
    source: str
    """The module actually imported: its ``__file__``, else its ``__name__``.

    Beside a fork install, a ``.pth`` may alias ``openseespy.opensees`` to
    the fork module; this names the file that was really bound.
    """
    schema: LadrunoSchema | None = None
    """The parsed ``ladrunoSchema`` v0, or ``None`` for unknown capabilities."""

    def supports_option(self, owner: str, token: str) -> bool | None:
        """Does ``owner``'s parser accept ``token``?  ``None`` if unknown."""
        if self.schema is None:
            return None
        return self.schema.supports_option(owner, token)

    def has_command(self, name: str, *, engine: str | None = None) -> bool | None:
        """Does the engine that answered register ``name``?  ``None`` if unknown.

        The schema speaks for the engine of the module it came from (the
        in-process one).  Asking about another ``engine``, such as the
        classic Tcl binary a subprocess runs, answers ``None``.
        """
        if self.schema is None:
            return None
        if engine is not None and engine != self.schema.engine:
            return None
        return self.schema.has_command(name)


def _build_stamp(ops: Any) -> str | None:
    """``ops.ladrunoBuild()`` when it returns a sha, else ``None``; never raises."""
    fn = getattr(ops, "ladrunoBuild", None)  # apegmsh-lint: getattr-undefined-ok fork-only OpenSees command, the one fork signal
    if not callable(fn):
        return None
    try:
        raw = fn()
    except Exception:
        return None
    if not isinstance(raw, str):
        return None
    stamp = raw.strip()
    return stamp if _SHA_RE.fullmatch(stamp) else None


def _is_int(value: Any) -> bool:
    """A JSON integer: ``int`` but not ``bool`` (``True == 1`` in Python)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """A JSON object as a dict, raising on a duplicate key at any level.

    ``json.loads`` keeps the last of duplicate keys, so a doubled
    ``schema_version`` or owner/token would otherwise parse silently.
    """
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key in ladrunoSchema JSON")
    return obj


def _schema_from_obj(obj: Any, build: str | None) -> LadrunoSchema | None:
    """A decoded v0 or v1 schema as :class:`LadrunoSchema`, or ``None`` if
    in doubt.

    ``schema_version`` is checked first, before any other key is read, and
    the key set must be exactly that version's.
    """
    if not isinstance(obj, dict):
        return None
    version = obj.get("schema_version")
    if not _is_int(version) or version not in _SCHEMA_KEYS:
        return None
    if set(obj) != _SCHEMA_KEYS[version]:
        return None
    raw_build, engine = obj["build"], obj["engine"]
    commands, options = obj["commands"], obj["options"]
    capabilities = obj["capabilities"] if version == 1 else []
    if not isinstance(capabilities, list) or not all(
        isinstance(c, str) and c for c in capabilities
    ) or len(set(capabilities)) != len(capabilities):
        return None
    if build is None or not isinstance(raw_build, str) or raw_build.strip() != build:
        return None
    if not isinstance(engine, str) or not engine:
        return None
    if not isinstance(commands, list) or not all(
        isinstance(c, str) and c for c in commands
    ):
        return None
    if len(set(commands)) != len(commands) or not isinstance(options, dict):
        return None
    owners: list[tuple[str, tuple[tuple[str, LadrunoOption], ...]]] = []
    for owner, table in options.items():
        if not owner or not isinstance(table, dict):
            return None
        tokens: list[tuple[str, LadrunoOption]] = []
        for token, spec in table.items():
            if not token or not isinstance(spec, dict) or set(spec) != _OPTION_KEYS:
                return None
            nargs, since = spec["nargs"], spec["since"]
            if not (_is_int(nargs) or isinstance(nargs, str)):
                return None
            if not isinstance(since, str):
                return None
            tokens.append((token, LadrunoOption(nargs=nargs, since=since)))
        tokens.sort(key=lambda kv: kv[0])
        owners.append((owner, tuple(tokens)))
    owners.sort(key=lambda kv: kv[0])
    return LadrunoSchema(
        schema_version=version,
        build=build,
        engine=engine,
        commands=frozenset(commands),
        options=tuple(owners),
        capabilities=frozenset(capabilities),
    )


def _ladruno_schema(ops: Any, build: str | None) -> LadrunoSchema | None:
    """``ops.ladrunoSchema()`` parsed, or ``None`` (unknown); never raises."""
    fn = getattr(ops, "ladrunoSchema", None)  # apegmsh-lint: getattr-undefined-ok fork-only OpenSees command that self-describes the build
    if not callable(fn):
        return None
    try:
        raw = fn()
        if not isinstance(raw, str):
            return None
        return _schema_from_obj(
            json.loads(raw, object_pairs_hook=_unique_keys), build,
        )
    except Exception:
        return None


def backend_info_of(ops: Any) -> BackendInfo:
    """Classify the OpenSees module ``ops`` (see :class:`BackendInfo`).

    Pure: reads the module and never imports one.  The live resolver calls
    it on the module it bound; tests call it on fakes.  ``kind`` and
    ``build`` come from ``ladrunoBuild()`` alone; the schema is read
    beside them and never changes them.
    """
    build = _build_stamp(ops)
    version: str | None
    version_fn = getattr(ops, "version", None)
    try:
        version = str(version_fn()) if callable(version_fn) else None
    except Exception:
        version = None
    source = getattr(ops, "__file__", None) or getattr(ops, "__name__", None)
    return BackendInfo(
        kind="fork" if build is not None else "stock",
        build=build,
        version=version,
        source=str(source) if source else type(ops).__name__,
        schema=_ladruno_schema(ops, build),
    )


@dataclass(frozen=True)
class OpenSeesTarget:
    """Which OpenSees runtime the subprocess paths bind, set once on the bridge.

    Parameters
    ----------
    binary
        Path to the OpenSees **Tcl** binary used by ``ops.tcl(run=True)``.
        Overrides ``$OPENSEES_BIN`` and ``shutil.which("OpenSees")``.  An
        explicit ``ops.tcl(bin=...)`` argument still wins over this.
    python
        Path to a **python interpreter with openseespy** used by
        ``ops.py(run=True)``.  Overrides ``$OPENSEES_VENV`` and
        ``shutil.which("python")``.  An explicit ``ops.py(python=...)``
        argument still wins over this.
    require_fork
        When ``True``, the **live** path (``ops.run()`` / ``ops.analyze()``)
        asserts the in-process openseespy is the Ladruno fork build before
        driving any primitive, raising a clear error otherwise.  Inert for
        the subprocess paths (a stock build there fails loud on the first
        fork-only command, or at the check a deck starts with when it holds
        a type stock accepts and gets wrong).  ``require_fork=True`` is
        ``mode="fork"``; construction keeps the two in step.
    mode
        Which backend kind the target means.  ``"auto"`` (the default) is
        whatever :class:`BackendInfo` reports for the imported binary
        (:meth:`resolve_kind`).  ``"fork"`` pins the fork and sets
        ``require_fork=True``, so the live path asserts it.  ``"stock"``
        pins stock: a declaration for provenance and the subprocess paths,
        which asserts nothing about the in-process build.  ``ops.tcl`` and
        ``ops.py`` then refuse, before writing a file, a type that stock
        accepts and gets wrong: ``TenNodeTetrahedron`` and the fork-only
        integrators.
        ``mode="stock"`` with ``require_fork=True`` contradicts itself and
        raises :class:`ValueError`, as does any other mode string.
    """

    binary: str | None = None
    python: str | None = None
    require_fork: bool = False
    mode: TargetMode = "auto"

    def __post_init__(self) -> None:
        if self.mode not in _TARGET_MODES:
            raise ValueError(
                f"OpenSeesTarget(mode={self.mode!r}): mode must be one of "
                f"{sorted(_TARGET_MODES)}."
            )
        if self.require_fork and self.mode == "stock":
            raise ValueError(
                "OpenSeesTarget(require_fork=True, mode='stock') contradicts "
                "itself: require_fork means mode='fork'. Drop one of them."
            )
        # require_fork keeps meaning fork, and a fork pin keeps the live
        # assertion (the bridge reads ``require_fork``): set both, so the
        # two spellings build equal targets.
        if self.require_fork or self.mode == "fork":
            object.__setattr__(self, "mode", "fork")
            object.__setattr__(self, "require_fork", True)

    def resolve_kind(self, info: BackendInfo) -> BackendKind:
        """The backend kind this target means for the binary ``info`` describes.

        ``mode="auto"`` returns ``info.kind``; a pinned mode returns itself.
        """
        if self.mode == "auto":
            return info.kind
        return "fork" if self.mode == "fork" else "stock"


@dataclass(frozen=True)
class OpenSeesCapabilities:
    """What the **live** in-process openseespy build can do.

    Probed by :meth:`apeGmsh.opensees.apeSees.capabilities`.  ``has_fork``,
    ``version`` and ``build`` come from the resolver's one
    :class:`BackendInfo` (``kind == "fork"``: ``ladrunoBuild()`` returned a
    sha), the same verdict that names the backend (``get_backend_name()``),
    so the two cannot disagree.  ``has_profiler`` reports the ``profiler``
    command itself.
    """

    source: str
    """Where the build was probed — ``"live"`` (in-process openseespy)."""
    has_fork: bool
    """True if the build looks like the Ladruno fork (see class docstring)."""
    has_profiler: bool
    """True if the fork-only ``profiler`` command is present."""
    version: str | None
    """``ops.version()`` string if the build exposes one, else ``None``."""
    has_ladruno_up: bool = False
    """True if the build is expected to know ``element LadrunoUP`` (ADR 0074).

    Heuristic — openseespy exposes no per-element registry, so this mirrors
    ``has_fork`` (fork builds since ADR-71 P4 ship LadrunoUP).  A fork build
    predating P4 would report ``True`` here yet still fail loud at the first
    ``LadrunoUP`` element line (the live emitter's fork-element verification
    stays the authoritative gate); scripts use this key only to branch.
    """
    build: str | None = None
    """The engine's build stamp — the 40-char git hash the binary was compiled
    from (``ops.ladrunoBuild()``, fork PR #718) — or ``None`` on stock
    openseespy / a fork build predating that command.

    Unlike ``version`` (a release string shared by every build of a release),
    this identifies the exact commit, so a harness can pin the engine it ran
    against.  It is the machine-readable replacement for scraping the splash
    banner, which library and test runs suppress.
    """
    rsa: "RsaFeatures | None" = None
    """The fork's modal-basis and RSA commands (:func:`probe_rsa_features`)."""


#: The first fork release with chain M (WP-211..215: slave mass in
#: ``modalProperties``, ``-requireMass``, ``residualModes``, mode tags,
#: ``ritzVectors``) and P1 (WP-216: ``responseSpectrumPerMode``).
CHAIN_M_MIN_RELEASE = "ladruno-v20261027"

#: Each probed feature: (the command whose presence answers it, the
#: :class:`RsaFeatures` field, the chain a refusal names).
#: ``-requireMass`` is an option, not a command: see :class:`RsaFeatures`.
_RSA_FEATURES: dict[str, tuple[str, str, str]] = {
    "residualModes": ("residualModes", "residual_modes", "chain M"),
    "ritzVectors": ("ritzVectors", "ritz_vectors", "chain M"),
    "responseSpectrumAnalysis -requireMass": (
        "residualModes", "rsa_require_mass", "chain M"),
    "responseSpectrumPerMode": ("responseSpectrumPerMode", "rsa_per_mode", "P1"),
}


class ForkTooOldError(RuntimeError):
    """The in-process OpenSees build lacks a fork feature a wrapper needs."""


@dataclass(frozen=True)
class RsaFeatures:
    """Which of the fork's chain M / P1 commands the in-process build has.

    Each flag is the presence of the command on the module, which is how
    openseespy exposes a registered command; nothing is run, so the probe
    needs no model and leaves the domain alone.  (``residualModes -kinds``
    needs an AnalysisModel and errors on an empty domain, so it cannot
    probe.)  Stock openseespy and a fork build older than
    :data:`CHAIN_M_MIN_RELEASE` read ``False``.

    ``rsa_require_mass`` cannot be seen from outside: it is an option of
    ``responseSpectrumAnalysis``, whose parser runs only after ``eigen``
    and ``modalProperties``, and ``ladrunoSchema`` lists no RSA options.
    It is inferred from ``residualModes``: on the fork's first-parent
    history ``-requireMass`` (PR #1021) merged before ``residualModes``
    (PR #1023), so a build with the second has the first.
    """

    residual_modes: bool
    """``residualModes`` (WP-213, fork PR #1023)."""
    ritz_vectors: bool
    """``ritzVectors`` (WP-215, fork PR #1027)."""
    rsa_require_mass: bool
    """``responseSpectrumAnalysis -requireMass`` (WP-212, fork PR #1021); inferred."""
    rsa_per_mode: bool
    """``responseSpectrumPerMode`` (WP-216, fork PR #1032)."""
    build: str | None = None
    """The probed build's ``ladrunoBuild()`` sha, for the refusal message."""

    @property
    def chain_m(self) -> bool:
        """Every chain M command is present."""
        return self.residual_modes and self.ritz_vectors and self.rsa_require_mass

    def require(self, feature: str) -> None:
        """Raise :class:`ForkTooOldError` unless ``feature`` is present.

        ``feature`` is ``"residualModes"``, ``"ritzVectors"``,
        ``"responseSpectrumAnalysis -requireMass"`` or
        ``"responseSpectrumPerMode"``.
        """
        chain, attr = self._lookup(feature)
        if getattr(self, attr):
            return
        engine = (f"fork build {self.build[:12]}" if self.build
                  else "build (stock openseespy, or a fork without ladrunoBuild)")
        raise ForkTooOldError(
            f"fork too old: needs {chain} ({CHAIN_M_MIN_RELEASE}+) for "
            f"{feature}; the in-process OpenSees {engine} does not have it. "
            f"Install a Ladruno fork release {CHAIN_M_MIN_RELEASE} or newer."
        )

    @staticmethod
    def _lookup(feature: str) -> tuple[str, str]:
        try:
            _, attr, chain = _RSA_FEATURES[feature]
        except KeyError:
            raise ValueError(
                f"unknown fork feature {feature!r}; one of {sorted(_RSA_FEATURES)}"
            ) from None
        return chain, attr


#: One probe per OpenSees module object, i.e. per interpreter in a process.
#: The value keeps the module alive, so its ``id`` is never reused.
_RSA_CACHE: dict[int, tuple[Any, RsaFeatures]] = {}


def rsa_features_of(ops: Any) -> RsaFeatures:
    """Probe the module ``ops`` for chain M / P1; cached per module, never raises."""
    hit = _RSA_CACHE.get(id(ops))
    if hit is not None and hit[0] is ops:
        return hit[1]
    has = {attr: hasattr(ops, cmd) for cmd, attr, _ in _RSA_FEATURES.values()}
    feats = RsaFeatures(
        residual_modes=has["residual_modes"],
        ritz_vectors=has["ritz_vectors"],
        rsa_require_mass=has["rsa_require_mass"],
        rsa_per_mode=has["rsa_per_mode"],
        build=_build_stamp(ops),
    )
    _RSA_CACHE[id(ops)] = (ops, feats)
    return feats


def probe_rsa_features() -> RsaFeatures:
    """:func:`rsa_features_of` the in-process openseespy the live path binds.

    Raises whatever :func:`apeGmsh.opensees.emitter.live._get_ops` raises
    when openseespy is not installed.
    """
    from .emitter.live import _get_ops

    return rsa_features_of(_get_ops())


def require_rsa_feature(feature: str) -> None:
    """Refuse with "fork too old: needs chain M ..." unless the live build has it.

    The one call a wrapper makes before emitting a chain M / P1 command,
    so an older build fails here and not with an opaque OpenSees error.

    It probes only the in-process openseespy module the live path binds
    (:func:`probe_rsa_features`), and raises :class:`ImportError` when no
    openseespy is installed.  It says nothing about a Tcl ``OpenSees``
    binary a subprocess path runs (``ops.tcl(run=True)``), which is a
    different build.
    """
    probe_rsa_features().require(feature)


#: Minimum fork build (``ops.ladrunoBuild()``) for the 2026-09-07 TIMs batch
#: (fork PRs #805, #808, #810, #811, #812, #814, #820, #821 — the fork's
#: ``ladruno_apegmsh_adoption_guide_2026-09-07.md``).  Documented, not
#: enforced (same as :data:`~apeGmsh.opensees.material.nd.ASDP_MIN_FORK_BUILD`
#: — a bare hash cannot prove ancestry).  An older fork: ``zeroLength`` /
#: contact refuse an ndf-4 u-p node in 3D (ADR 96), ``LadrunoSANISAND``
#: answers no ``psi`` / ``yieldDistance`` and writes ``C1..Cn`` for its
#: IMPL-EX responses, and ``system Pardiso -stats`` prints the old
#: once-per-pattern lines instead of the per-factorisation block.
TIMS_FORK_BATCH_MIN_BUILD = "a240b9183"


def _resolve_binary_in_dir(path: str) -> str:
    """Descend into *path* if it names a directory, else return it unchanged.

    A directory is treated as a ``dist/bin``-style folder: look for
    ``OpenSees.exe`` (Windows) / ``OpenSees`` (elsewhere) inside it.
    Raises :class:`FileNotFoundError` naming the directory if the binary
    is not there — the alternative is handing the directory straight to
    ``CreateProcess``, which fails with an opaque ``WinError 5``.
    """
    if os.path.isdir(path):
        exe_name = "OpenSees.exe" if os.name == "nt" else "OpenSees"
        candidate = os.path.join(path, exe_name)
        if os.path.isfile(candidate):
            return candidate
        raise FileNotFoundError(
            f"{path!r} is a directory but does not contain {exe_name!r}. "
            "Pass the OpenSees dist/bin directory (it will be searched "
            "for the binary) or a direct path to the executable."
        )
    return path


def resolve_opensees_binary(
    explicit: str | None, target: OpenSeesTarget | None
) -> str:
    """Resolve the OpenSees Tcl binary path.

    Precedence: explicit ``bin=`` argument → ``target.binary`` →
    ``$OPENSEES_BIN`` → ``shutil.which("OpenSees")``.  At every
    precedence level a directory (e.g. a fork ``dist/bin``) is searched
    for ``OpenSees.exe`` / ``OpenSees`` inside it; a file path is used
    as-is.  Raises :class:`FileNotFoundError` if none resolve (naming the
    directory if one was given but did not contain the binary).
    """
    if explicit is not None:
        return _resolve_binary_in_dir(explicit)
    if target is not None and target.binary is not None:
        return _resolve_binary_in_dir(target.binary)
    env = os.environ.get("OPENSEES_BIN")
    if env:
        return _resolve_binary_in_dir(env)
    on_path = shutil.which("OpenSees")
    if on_path:
        return on_path
    raise FileNotFoundError(
        "OpenSees Tcl binary not found. Tried: bin= argument, "
        "OpenSeesTarget(binary=...), $OPENSEES_BIN environment variable, "
        "shutil.which('OpenSees'). Set one of these or install OpenSees "
        "on PATH."
    )


def resolve_python_binary(
    explicit: str | None, target: OpenSeesTarget | None
) -> str:
    """Resolve the python interpreter to run an openseespy script.

    Precedence: explicit ``python=`` argument → ``target.python`` →
    ``$OPENSEES_VENV``'s python → ``shutil.which("python")`` →
    ``sys.executable``.  Always resolves (falls back to the running
    interpreter).
    """
    if explicit is not None:
        return explicit
    if target is not None and target.python is not None:
        return target.python
    venv = os.environ.get("OPENSEES_VENV")
    if venv:
        if os.name == "nt":
            candidate = os.path.join(venv, "Scripts", "python.exe")
        else:
            candidate = os.path.join(venv, "bin", "python")
        if os.path.exists(candidate):
            return candidate
    on_path = shutil.which("python")
    if on_path:
        return on_path
    return sys.executable


def probe_live_capabilities() -> OpenSeesCapabilities:
    """Introspect the in-process openseespy build.

    Imports openseespy in the active interpreter and reports what it can
    do.  Raises whatever :func:`_get_ops` raises if openseespy is not
    installed.  ``has_fork`` / ``version`` / ``build`` are the resolver's
    :class:`BackendInfo`, never a second probe.
    """
    from .emitter.live import _get_ops, get_backend_info

    ops = _get_ops()
    info = get_backend_info()
    has_fork = info.kind == "fork"
    return OpenSeesCapabilities(
        source="live",
        has_fork=has_fork,
        has_profiler=hasattr(ops, "profiler"),
        version=info.version,
        has_ladruno_up=has_fork,
        build=info.build,
        rsa=rsa_features_of(ops),
    )
