"""
_SessionBase — shared base for objects that own a Gmsh session.
================================================================

Composite Parent Contract
-------------------------
Composites may access the following on ``self._parent``:

* ``_parent._verbose: bool``   — logging verbosity flag
* ``_parent.name: str``        — session / model name
* ``_parent.is_active: bool``  — property, True when Gmsh session is open
* ``_parent.model``            — the Model composite (Selection uses ``model._metadata``)
* ``_parent.physical``         — PhysicalGroups composite (Selection uses ``physical.add()``)

Subclasses MUST define ``_COMPOSITES`` as a class-level tuple of
``(attr_name, relative_module, class_name, is_optional)`` entries.
"""

from __future__ import annotations

import importlib
import threading
import uuid
import warnings
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, ClassVar

import gmsh

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Iterator
    from pathlib import Path

    from .mesh._geometry_h5_io import GeometryCapture
    from .mesh.FEMData import FEMData

from ._optional import MissingOptionalDependency


# ----------------------------------------------------------------------
# gmsh init refcount
# ----------------------------------------------------------------------
# gmsh holds a single process-wide runtime: ``gmsh.initialize()`` is
# idempotent (extra calls log a warning) but ``gmsh.finalize()`` tears
# the runtime down regardless of who is still using it.  When sessions
# nest — e.g. a ``Part`` opened inside an ``apeGmsh`` session, or a
# ``from_msh`` helper that pops its own session inside a larger
# workflow — the inner ``end()`` would otherwise finalize gmsh out
# from under the outer session.
#
# The module-level refcount below is shared by every ``_SessionBase``
# subclass and every standalone helper that needs gmsh briefly.  Pair
# every ``_gmsh_acquire()`` with exactly one ``_gmsh_release()``; the
# release is the only thing that may call ``gmsh.finalize()``, and
# only when the refcount returns to zero.
_GMSH_INIT_LOCK = threading.Lock()
_GMSH_INIT_COUNT = 0
# True when raw Gmsh was running, with a model of the user in it, before
# the first acquire: that model outlives the last release, so the release
# does not finalize.
_GMSH_IS_USERS = False

# ----------------------------------------------------------------------
# gmsh runtime lock — one thread inside gmsh at a time
# ----------------------------------------------------------------------
# ``_GMSH_INIT_LOCK`` above guards the *refcount*, nothing more.  Two
# threads could each hold a valid session and still interleave their
# ``gmsh.model.*`` calls, and gmsh is one process-global C++ runtime
# that is neither thread-safe nor reentrant: interleaved model calls
# trip a C-level assert and ``abort()`` the interpreter, below the
# reach of any Python ``except``.
#
# This RLock closes that hole.  It is held from ``_gmsh_acquire`` to
# the matching ``_gmsh_release`` — i.e. for a session's whole lifetime
# — so gmsh work from different threads serializes instead of
# interleaving.  Re-entrant because sessions nest (a ``Part`` opened
# inside an ``apeGmsh`` session) and because helpers acquire briefly
# inside a session; those are the same thread and must not self-block.
#
# **The deadlock rule**: never wait on another thread's gmsh work while
# holding this lock.  The one caller that could — the ADR 0080 B6
# properties worker, whose UI thread joins it — takes the lock with a
# timeout via :func:`gmsh_runtime_lock` and reports a busy runtime
# rather than blocking.  A thread must release what it acquired
# (``RLock`` is owner-bound), so a session begun on one thread cannot
# be ended on another.
_GMSH_RUNTIME_LOCK = threading.RLock()


# ----------------------------------------------------------------------
# one gmsh model per open session
# ----------------------------------------------------------------------
# Every gmsh call works on the *current* model, and gmsh finds a model by
# its name only; of the models with one name it reaches the last added.  So
# ``begin()`` gives each session a model with a name of its own and makes it
# current, ``end()`` removes it and makes the one before it current again,
# and ``_use_own_model`` switches when the model of another session is
# current.  Only a model that the user adds with raw gmsh can have the name
# of a session's model: it hides that model until the user removes it.


class _OpenModel:
    """The gmsh model that a session added."""

    __slots__ = ("name", "session", "before")

    def __init__(
        self, name: str, session: str, before: "tuple[str, int] | None",
    ) -> None:
        #: The name in gmsh: the session's, with a number if it was taken.
        self.name = name
        #: The session, as messages name it.
        self.session = session
        #: Name of the model that was current when the session began, and how
        #: many had that name; ``None`` when the session started gmsh.
        self.before = before

    def is_reachable(self) -> bool:
        """False when raw gmsh removed the model, or added one with its
        name."""
        return gmsh.model.list().count(self.name) == 1


#: Open sessions' models, in the order the sessions began.
_OPEN_MODELS: list[_OpenModel] = []

#: The empty model of ``_leave_current_model``.
_NO_SESSION = "no open session"

#: Names of models that no open session has and that the user did not
#: choose, though gmsh can be there: ``_NO_SESSION``, and the model of an
#: ended session that ``end()`` could not remove, because a raw one with its
#: name hides it.  Gmsh can go there when the user removes the raw one.
_STRAY_MODELS: set[str] = set()

#: Tag of a Gmsh view -> name of the model it was added to.  A view with
#: model data (``g.view.add_node_scalar``, results in a merged ``.msh``) points
#: into the mesh of that model, and gmsh crashes on it once the model is gone.
_VIEW_MODELS: dict[int, str] = {}


def _note_views() -> None:
    """The views added since the last call are of the current model.

    Called before gmsh goes to another model.  ``g.view`` notes its own.
    """
    tags = set(gmsh.view.getTags())
    for tag in _VIEW_MODELS.keys() - tags:
        del _VIEW_MODELS[tag]
    here = gmsh.model.getCurrent()
    for tag in tags:
        _VIEW_MODELS.setdefault(int(tag), here)


def _remove_views(model: str) -> None:
    """Remove the views with data on the mesh of *model*, which ends next.

    A list-data view has its own coordinates and stays.
    """
    terminal = gmsh.option.getNumber("General.Terminal")
    gmsh.option.setNumber("General.Terminal", 0)    # the question can fail
    try:
        for tag in [t for t, m in _VIEW_MODELS.items() if m == model]:
            try:
                gmsh.view.getListDataStrings(tag, 2)
            except Exception:       # it holds model data
                if tag in gmsh.view.getTags():
                    gmsh.view.remove(tag)
    finally:
        gmsh.option.setNumber("General.Terminal", terminal)


def _free_name(name: str) -> str:
    """*name*, or ``name (2)``, ``name (3)``, ... when a model in gmsh or an
    open session has it, also if raw gmsh removed the model of that session."""
    taken = {*gmsh.model.list(), *(m.name for m in _OPEN_MODELS)}
    free, n = name, 1
    while free in taken:
        n += 1
        free = f"{name} ({n})"
    return free


def _leave_current_model() -> None:
    """Go to the open session begun last that gmsh can reach.

    If there is none, go to an empty model, where no call of a session is
    allowed.  With no session open gmsh is the user's, and stays where it is.
    """
    for m in reversed(_OPEN_MODELS):
        if m.is_reachable():
            gmsh.model.setCurrent(m.name)
            return
    if _OPEN_MODELS:
        if _NO_SESSION in gmsh.model.list():
            gmsh.model.setCurrent(_NO_SESSION)
        else:
            gmsh.model.add(_NO_SESSION)
        _STRAY_MODELS.add(_NO_SESSION)


class SessionModelError(RuntimeError):
    """A call of a session cannot work on the Gmsh model of that session:
    the session has ended, or the model of another one is current."""


class SessionModelWarning(UserWarning):
    """The end of a session found a Gmsh model missing."""


class ArtifactTargetUnavailable(RuntimeError):
    """No conventional ``model.h5`` path exists for this session (P2).

    Raised by ``_resolve_save_target`` when the path needs the session's
    name and the session has none: no explicit ``model_name`` and no real
    script file as ``__main__`` (a notebook, ``-c``, stdin).  ``end()``
    turns it into one warning and writes nothing automatically.
    """


class GmshBusyError(RuntimeError):
    """Another thread holds the gmsh runtime and the wait timed out.

    Raised only by :func:`gmsh_runtime_lock` with a ``timeout``; the
    plain :func:`_gmsh_acquire` path waits as long as it takes.
    """


@contextmanager
def gmsh_runtime_lock(timeout: "float | None" = None) -> "Iterator[None]":
    """Hold the gmsh runtime lock across a block.

    For callers that must **not** block indefinitely — a background
    worker whose UI thread is waiting on it. Sessions opened inside the
    block re-enter the lock for free (same thread), so this is a
    "reserve the runtime, then do gmsh work" wrapper rather than a
    second locking scheme.

    Raises :class:`GmshBusyError` when ``timeout`` elapses first.
    """
    if timeout is None:
        _GMSH_RUNTIME_LOCK.acquire()
    elif not _GMSH_RUNTIME_LOCK.acquire(timeout=timeout):
        raise GmshBusyError(
            f"another thread has held the Gmsh runtime for more than "
            f"{timeout:g} s. Gmsh is a single process-global runtime, so "
            f"only one thread may drive it at a time."
        )
    try:
        yield
    finally:
        _GMSH_RUNTIME_LOCK.release()


def _gmsh_acquire() -> None:
    """Take the gmsh runtime lock and increment the init refcount.

    Calls ``gmsh.initialize()`` exactly once (the first acquire when
    gmsh is not already initialized).  Subsequent acquires are no-ops
    on the gmsh runtime.  Safe across threads via the lock; safe
    across nested sessions via the refcount.  Idempotent on already-
    initialized gmsh (defensive against external init).

    Blocks until any other thread's gmsh work finishes — see the
    runtime-lock note above, and use :func:`gmsh_runtime_lock` when
    waiting forever is not acceptable.
    """
    global _GMSH_INIT_COUNT
    _GMSH_RUNTIME_LOCK.acquire()
    try:
        _gmsh_init_locked()
    except BaseException:
        # nothing was counted, so nothing will release for us
        _GMSH_RUNTIME_LOCK.release()
        raise


def _gmsh_init_locked() -> None:
    """The refcount + ``gmsh.initialize`` half of :func:`_gmsh_acquire`,
    with the runtime lock already held."""
    global _GMSH_INIT_COUNT, _GMSH_IS_USERS
    with _GMSH_INIT_LOCK:
        if not gmsh.isInitialized():
            # gmsh runtime is down.  Either this is the first acquire, or
            # it was finalized out-of-band (a direct ``gmsh.finalize()``,
            # a crashed session, or a sibling that bypassed the refcount).
            # Any count we still hold refers to zombie sessions whose gmsh
            # state is already gone, so reset it to track reality before
            # re-initializing — otherwise the stale count would keep this
            # acquire from re-initializing and every later session would
            # operate on a dead runtime.
            _GMSH_INIT_COUNT = 0
            _GMSH_IS_USERS = False
            _OPEN_MODELS.clear()
            _STRAY_MODELS.clear()
            _VIEW_MODELS.clear()
            # ``gmsh.initialize`` installs a SIGINT handler when
            # ``interruptible`` is set, and ``signal.signal`` only works
            # on the main thread — so off the main thread (e.g. the ADR
            # 0080 B6 properties worker) request the non-interruptible
            # init. Main-thread behaviour (Ctrl-C aborts a long mesh) is
            # unchanged. Fall back for gmsh builds without the kwarg.
            on_main = threading.current_thread() is threading.main_thread()
            try:
                gmsh.initialize(interruptible=on_main)
            except TypeError:  # pragma: no cover - very old gmsh
                gmsh.initialize()
        elif _GMSH_INIT_COUNT == 0:
            # Raw gmsh always holds one empty model named ''.
            _GMSH_IS_USERS = gmsh.model.list() != [""] or bool(
                gmsh.model.getEntities() or gmsh.model.occ.getEntities()
            )
        _GMSH_INIT_COUNT += 1


def _gmsh_release() -> None:
    """Decrement the gmsh init refcount and drop the runtime lock.

    Calls ``gmsh.finalize()`` only when the last session releases
    (refcount hits 0) and gmsh held no model of the user before the first
    one.  Raises ``RuntimeError`` if the refcount
    underflows — a release without a matching acquire indicates a
    session-lifecycle bug — **without** touching the runtime lock,
    since this thread never took it.
    """
    global _GMSH_INIT_COUNT, _GMSH_IS_USERS
    with _GMSH_INIT_LOCK:
        if _GMSH_INIT_COUNT <= 0:
            raise RuntimeError(
                "gmsh release without matching acquire — session lifecycle bug"
            )
        _GMSH_INIT_COUNT -= 1
        if _GMSH_INIT_COUNT == 0:
            if gmsh.isInitialized() and not _GMSH_IS_USERS:
                gmsh.finalize()
            _GMSH_IS_USERS = False
            # From here on gmsh is the user's, with all that is in it.
            _STRAY_MODELS.clear()
            _VIEW_MODELS.clear()
    try:
        _GMSH_RUNTIME_LOCK.release()
    except RuntimeError as exc:      # owner-bound: wrong thread released
        raise RuntimeError(
            "gmsh released from a thread that did not acquire it. A Gmsh "
            "session must begin and end on the same thread — the runtime "
            "is process-global and its lock is owner-bound."
        ) from exc


#: Composites that stay in reach after ``end()`` while another session is
#: open: they hold Python records, or files (``edit``), or the extracted FEM
#: data (``mesh``).  What they do in Gmsh goes through ``_check_model`` or
#: through one of the other composites.
_HELD_AFTER_END = (
    "parts", "constraints", "reinforce", "embed", "rebar", "loads",
    "displacements", "masses", "decoupled_nodes", "building", "mesh",
    "mesh_selection", "edit",
)


class _CompositeSlot(property):
    """``g.<composite>``: reaching it makes the session's model current.

    Every composite is reached through its session, so this is the one
    place that keeps a session off the model of another open one.  A
    session that has ended has no model: while another session is open, its
    composites that work on Gmsh are refused here.
    """

    def __init__(self, name: str, module: str, class_name: str) -> None:
        super().__init__()
        self._name = name
        self._module = module
        self._class_name = class_name

    # A property with a return annotation, for tools that read the API
    # from the class (the docs resolver); imported only when they ask.
    @property
    def fget(self) -> "_CompositeSlot":  # type: ignore[override]
        return self

    @property
    def __annotations__(self) -> dict[str, Any]:  # type: ignore[override]
        try:
            module = importlib.import_module(self._module, __package__)
        except ImportError:         # an optional extra is not installed
            return {}
        return {"return": getattr(module, self._class_name)}

    def __get__(self, session: "_SessionBase | None", owner: type) -> Any:
        if session is None:
            raise AttributeError(
                f"{owner.__name__}.{self._name} exists on a session only")
        if session._ended:
            if self._name not in _HELD_AFTER_END:
                session._check_model(f"g.{self._name}")
        elif not session._is_on_own_model():
            session._use_own_model()
        try:
            return session.__dict__[self._name]
        except KeyError:
            raise AttributeError(self._name) from None

    def __set__(self, session: "_SessionBase", value: Any) -> None:
        session.__dict__[self._name] = value


class _SessionBase:
    """Base class for objects that own a Gmsh session and parent composites."""

    _COMPOSITES: ClassVar[tuple[tuple[str, str, str, bool], ...]] = ()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        for name, module, class_name, _ in cls.__dict__.get("_COMPOSITES", ()):
            setattr(cls, name, _CompositeSlot(name, module, class_name))

    def __init__(self, name: str, *, verbose: bool = False) -> None:
        self.name: str = name
        self._verbose: bool = verbose
        self._active: bool = False
        # ADR 0112 D1: a session that is *the model* writes its artifacts
        # (``model.h5`` and the ``<stem>.geometry.h5`` sibling) on every
        # ``end()``, unconditionally.  Only ``apeGmsh`` turns this on
        # (its private ``_artifacts=`` constructor flag lets a
        # library-internal session, a section mesh worker or a solver
        # cross-check, opt out; there is no user-facing opt-out).  A
        # ``Part`` or a bare fixture session owns no artifact.  A
        # subclass that turns it on must define ``_resolve_save_target``
        # and ``_do_save``.
        self._writes_artifacts: bool = False
        # True while ``end()`` writes them: a resolve that the user did
        # not ask for (``LoadsComposite._pressure_outwards`` reads it).
        self._autosaving: bool = False
        # ``overwrite=False`` on the constructor is honoured by the
        # automatic write as well as by ``g.save()``.
        self._overwrite: bool = True
        # The user's ``save_to=`` (``apeGmsh`` sets it).  ``None`` means
        # the automatic write goes to the conventional path, where the
        # D1 policy's same-script rule (P3) applies; a named target is
        # the user's intent and is exempt from it.
        self._save_to: Path | None = None
        # The session's identity (h5-schema.md, "/meta/session_id"):
        # one uuid4 minted by ``begin()``, handed to every snapshot
        # ``FEMData.from_gmsh`` extracts for this session and stamped
        # on the geometry sibling, so a reader pairs the two files by
        # equality.  ``None`` until ``begin()``.
        self._session_id: str | None = None
        # The geometry captured at the exit of the last successful
        # ``g.mesh.generation.generate(dim >= 2)``; ``None`` means the
        # session never meshed its surfaces and ``end()`` builds a 2-D
        # temporary mesh to capture them (V0 decision 6, amendment 3).
        self._geometry_capture: "GeometryCapture | None" = None
        # When True, ``Model._register`` auto-creates a physical group
        # for every entity that has a user-supplied ``label=``.  Set to
        # True only on ``Part`` — the main ``apeGmsh`` session leaves
        # this False so labels in the assembly don't produce unwanted PGs.
        self._auto_pg_from_label: bool = False
        # This session's entry in ``_OPEN_MODELS``, from ``begin()`` on.
        self._gmsh_model: _OpenModel | None = None
        # The session, as messages name it; set by ``begin()``.
        self._said: str = ""
        # True from ``end()`` until the next ``begin()``.
        self._ended: bool = False
        # Pre-declare composite slots as None
        for attr_name, _, _, _ in self._COMPOSITES:
            setattr(self, attr_name, None)

    # ------------------------------------------------------------------
    # Composite parent interface
    # ------------------------------------------------------------------

    @property
    def is_active(self) -> bool:
        """True when the wrapped Gmsh session is open."""
        return self._active

    # ------------------------------------------------------------------
    # The session's gmsh model
    # ------------------------------------------------------------------

    def _add_model(self) -> None:
        """Add the session's gmsh model, which makes it current.

        Its name is that of the session, with a number if that is taken.
        """
        before = None
        if _GMSH_INIT_COUNT > 1 or _GMSH_IS_USERS:
            current = gmsh.model.getCurrent()
            before = current, gmsh.model.list().count(current)
            _note_views()
        name = _free_name(self.name)
        gmsh.model.add(name)
        self._said = f"{type(self).__name__} session {self.name!r}"
        if name != self.name:
            self._said += f" (Gmsh model {name!r})"
        self._gmsh_model = _OpenModel(name, self._said, before)
        self._ended = False
        _OPEN_MODELS.append(self._gmsh_model)

    def _is_on_own_model(self) -> bool:
        """The usual cases: there is no other session's model, so no gmsh
        call is needed; or the current model is that of this session.

        Also true for a raw model with the name of the session's, which the
        user made current.
        """
        own = self._gmsh_model
        if own is None or (_OPEN_MODELS == [own] and not _STRAY_MODELS):
            return True
        try:
            return own in _OPEN_MODELS and gmsh.model.getCurrent() == own.name
        except Exception:       # gmsh was finalized by a raw call
            return False

    def _foreign_model(self) -> str | None:
        """What gmsh works on, when this session must not work on it.

        ``None`` for a model that the user made with raw gmsh, while gmsh can
        reach that of the session: it stays current, as the user set it.
        """
        if self._is_on_own_model() or not gmsh.isInitialized():
            return None
        own, current = self._gmsh_model, gmsh.model.getCurrent()
        if gmsh.model.list().count(current) == 1:
            for m in _OPEN_MODELS:
                if m.name == current:
                    return m.session
            if current == _NO_SESSION:
                return _NO_SESSION
            if current in _STRAY_MODELS:
                return f"a session that has ended ({current!r})"
        if own in _OPEN_MODELS and own.is_reachable():
            return None
        return f"raw Gmsh ({current!r})"

    def _check_model(self, call: str) -> None:
        """Raise :class:`SessionModelError` when *call* must not run now."""
        if self._ended:
            if not _OPEN_MODELS:
                return
            error = (f"{call} needs an active session, but {self._said} has "
                     f"ended and its Gmsh model no longer exists. Call it "
                     f"before the session ends.")
        else:
            foreign = self._foreign_model()
            if foreign is None:
                return
            error = (f"{call} was called on {self._said} while Gmsh works "
                     f"on the model of {foreign}. Write the call from the "
                     f"session, as in g.model.geometry.add_box(...), which "
                     f"selects its model; do not keep a part of the session, "
                     f"such as g.model.geometry, in a variable while another "
                     f"session is open.")
        if call.startswith("g.model.<geometry>"):
            # ``Model._register`` asks after the shape was made.
            error += (" The shape that the call made is in the model that is "
                      "current now; remove it there.")
        raise SessionModelError(error)

    def _use_own_model(self) -> None:
        """Make this session's model current if another session's is.

        Raises :class:`SessionModelError` when gmsh cannot give the
        session's model back.
        """
        own, foreign = self._gmsh_model, self._foreign_model()
        if own is None or foreign is None:
            return
        if own not in _OPEN_MODELS or own.name not in gmsh.model.list():
            raise SessionModelError(
                f"{own.session} cannot be used: its Gmsh model was removed "
                f"with raw Gmsh, and the current model is that of {foreign}."
            )
        if not own.is_reachable():
            raise SessionModelError(
                f"{own.session} cannot be used now: a model made with raw "
                f"Gmsh after it has the name of its model, {own.name!r}, and "
                f"Gmsh finds a model by its name. The current model is that "
                f"of {foreign}. Remove the raw model first, or give it its "
                f"own name."
            )
        _note_views()
        gmsh.model.setCurrent(own.name)

    def _drop_model(self) -> None:
        """Remove the session's gmsh model, with the views that show data on
        its mesh; make the one before it current.

        A session that ends while a later one is still open gives gmsh
        back to that one.
        """
        own, self._gmsh_model = self._gmsh_model, None
        self._ended = own is not None
        if own is None or own not in _OPEN_MODELS or not gmsh.isInitialized():
            return
        i = _OPEN_MODELS.index(own)
        del _OPEN_MODELS[i]
        later = _OPEN_MODELS[i:]
        # A later session that began in this one goes back to the open
        # session begun last before it.  What this one goes back to can be
        # a model of the user: only when no such session is open.
        for older, m in enumerate(later, start=i - 1):
            if m.before == (own.name, 1):
                m.before = (
                    (_OPEN_MODELS[older].name, 1) if older >= 0 else own.before)
        if _GMSH_INIT_COUNT == 1 and not _GMSH_IS_USERS:
            return      # the release finalizes gmsh next
        _note_views()
        for name in (own.name, *(() if _OPEN_MODELS else (_NO_SESSION,))):
            found = gmsh.model.list().count(name)
            if found == 1:
                _remove_views(name)
                gmsh.model.setCurrent(name)
                gmsh.model.remove()
            elif found:         # a raw model hides it
                _STRAY_MODELS.add(name)
        back = (later[-1].name, 1) if later else own.before
        if back is None:
            return
        name, count = back
        found = gmsh.model.list().count(name)
        if found == count:
            gmsh.model.setCurrent(name)
            return
        _leave_current_model()
        why = ("it was removed or renamed with raw Gmsh" if found < count else
               "a newer model has its name, and Gmsh finds a model by its name")
        warnings.warn(
            f"{own.session} ended, but the Gmsh model {name!r} cannot be "
            f"made current again: {why}. "
            f"The current model is {gmsh.model.getCurrent()!r}.",
            SessionModelWarning,
            stacklevel=3,
        )

    # ------------------------------------------------------------------
    # Session lifecycle
    # ------------------------------------------------------------------

    def begin(self, *, verbose: bool | None = None) -> "_SessionBase":
        """Open a Gmsh session, create composites.

        Parameters
        ----------
        verbose : bool or None
            Override the verbosity set in ``__init__``.  ``None`` keeps
            the current value.

        Returns ``self`` for chaining.
        """
        if self._active:
            raise RuntimeError(
                f"{type(self).__name__} '{self.name}' session is already open."
            )
        if verbose is not None:
            self._verbose = verbose
        self._session_id = str(uuid.uuid4())
        self._geometry_capture = None
        _gmsh_acquire()
        try:
            self._add_model()
            if self._verbose:
                print(f"Gmsh version: {gmsh.__version__}")
            self._create_composites()
        except BaseException:
            # ``_active`` is still False, so ``end()`` will never run for
            # this session — release the acquire here or the refcount
            # leaks and gmsh can never finalize for the process lifetime.
            # BaseException: a KeyboardInterrupt mid-begin in a notebook
            # leaves the kernel alive and must not leak either.
            try:
                self._drop_model()
            finally:
                _gmsh_release()
            raise
        self._active = True
        return self

    def end(self) -> None:
        """Close the Gmsh session.

        The session's gmsh model is removed, with the Gmsh views that show
        data on its mesh, and the model that was current when the session
        began is current again.

        An artifact-writing session (``_WRITES_ARTIFACTS``, i.e.
        ``apeGmsh``) first writes its artifacts (ADR 0112 D1):
        ``model.h5`` at ``save_to`` or, when none was given, at the
        conventional path ``<artifact dir>/<model_name>.h5``, and the
        geometry sibling ``<stem>.geometry.h5`` beside it.  Whether a
        file at the target may be replaced is the D1 overwrite policy
        (:mod:`apeGmsh._artifact_policy`); a session with no name and no
        script, a partitioned run (both P2/P3: one warning) and an MPI
        rank other than 0 (silent) write nothing.  Every failure is a
        warning, never an exception: the gmsh process must still
        finalize.
        """
        if self._active:
            try:
                writes = self._writes_artifacts
                try:
                    self._use_own_model()
                except SessionModelError as exc:
                    writes = False
                    warnings.warn(
                        f"{exc} The session ends and nothing is written.",
                        SessionModelWarning, stacklevel=2)
                # Labels held on sync=False entities reach the artifacts
                # (or are reported lost).
                from .core.Labels import release_held_labels
                release_held_labels(self)
                if writes:
                    self._autosaving = True
                    self._write_artifacts()
            finally:
                self._autosaving = False
                # A KeyboardInterrupt during the write must not leak the
                # acquire: release runs whatever happened above.
                try:
                    self._drop_model()
                finally:
                    _gmsh_release()
                    self._active = False

    def _write_artifacts(self) -> None:
        """Write ``model.h5`` and ``<stem>.geometry.h5`` before finalize.

        Order matters: the model file is extracted from the session's
        real state first; the geometry capture may then build and clear
        a temporary 2-D mesh for a session that never meshed.  The
        sibling is stamped with the ``session_id`` of the snapshot the
        model file carries (``self._fem`` after the save), so the two
        files pair by equality even when that snapshot was minted by
        ``apeGmsh.from_h5`` rather than inherited from this session.

        Both files are written to ``<target>.tmp-<uuid>`` beside the
        target and moved into place with ``os.replace``, so a failed
        write leaves the previous file untouched and no temp behind.

        Whether a target may be replaced is the D1 overwrite policy
        (:func:`~apeGmsh._artifact_policy.artifact_verdict`, #1307),
        shared with the bridge's automatic write.  Before any write,
        three gates on the automatic (conventional-path) write, which an
        explicit ``save_to=`` bypasses as the user's intent (P7): an MPI
        rank other than 0 writes nothing (silent); a session with no
        name and no script, or a run whose mesh the kernel partitioned
        (an MPI deck's; a composed model is not partitioned for D1),
        writes nothing and warns once (P2, P3).  A refused model write
        skips the sibling too, in the same warning; a kept one (this
        run's fuller file) still writes the sibling, which pairs with it.
        """
        from ._artifact_policy import (
            artifact_verdict,
            bridge_view_for,
            content_hash,
            mpi_rank,
            provenance_scripts,
        )
        from ._atomic_io import replace_with_retry
        from .mesh._geometry_h5_io import (
            GeometryArtifactWarning,
            capture_fallback,
            geometry_sibling_path,
            write_geometry_h5,
        )
        from .opensees._internal.schema_version import (
            BUILDING,
            GEOMETRY,
            NEUTRAL,
            PROVENANCE,
        )

        target: "Path | None" = None
        written = False
        explicit = self._save_to is not None
        scripts: frozenset[str] = frozenset()
        try:
            # P3: under MPI only rank 0 writes automatically (``srun -n N``
            # sets SLURM_PROCID on every task); a ``save_to=`` is the
            # user's intent and is written by every rank that asks.
            if not explicit and mpi_rank() not in (None, 0):
                return
            target = self._resolve_save_target(None)
            sibling = geometry_sibling_path(target)
            fem = self._snapshot_to_save()
            # P3: a mesh the kernel partitioned is an MPI deck's; the
            # kernel's count, not ``fem.partitions``, because a composed
            # model reports its modules as partitions (ADR 0038) and is
            # not partitioned for D1.
            n_parts = gmsh.model.getNumberOfPartitions()
            if not explicit and n_parts > 1:
                warnings.warn(
                    f"partitioned run ({n_parts} partitions): no automatic "
                    f"write of {target} and {sibling}, the partitioned "
                    f"model.h5 being outside V2's scope. Pass save_to= to "
                    f"write the model anyway.",
                    stacklevel=3,
                )
                return
            # ``write_fem_h5`` writes the neutral zone and, only when the
            # snapshot carries a provenance table (V2c, ADR 0112 D3),
            # ``/provenance``: a target holding ``/provenance`` that this
            # snapshot would drop is refused like any other zone.
            model_zones = frozenset({NEUTRAL}) | (
                frozenset({PROVENANCE}) if fem.provenance is not None else frozenset()
            ) | (
                # ADR 0143 Amendment 1: and ``/building`` only when the
                # snapshot carries a registration.
                frozenset({BUILDING}) if fem.building is not None else frozenset()
            )
            scripts = provenance_scripts(fem.provenance)
            # P4 compares like with like: when this run's bridge wrote
            # the target from a ``get_fem_data(dim=...)`` view, the
            # content to match is that same view re-extracted now, not
            # the unfiltered snapshot.  A change after the bridge's
            # write still differs and still warns.
            view = bridge_view_for(target, fem.session_id)

            def _content() -> str:
                if view is None:
                    return content_hash(fem)
                return content_hash(self.mesh.queries.get_fem_data(
                    dim=view[0], remove_orphans=view[1]))

            verdict = artifact_verdict(
                target, writes=model_zones, overwrite=self._overwrite,
                session_id=fem.session_id, content=_content,
                scripts=scripts, explicit=explicit, skips=(sibling,),
            )
            if verdict == "refuse":
                return
            if verdict == "write":
                tmp = target.with_name(f"{target.name}.tmp-{uuid.uuid4().hex}")
                try:
                    self._do_save(tmp, fem=fem)
                    replace_with_retry(tmp, target)
                    written = True
                finally:
                    tmp.unlink(missing_ok=True)
        except ArtifactTargetUnavailable as exc:
            warnings.warn(str(exc), stacklevel=3)
            return
        except Exception as exc:  # noqa: BLE001
            warnings.warn(
                f"autosave to {target if target is not None else '<unresolved>'} "
                f"failed: {exc!r}",
                stacklevel=3,
            )
        if target is None:
            return
        try:
            fem = getattr(self, "_fem", None)
            session_id = (
                fem.session_id if fem is not None else self._session_id
            )
            if session_id is None:
                raise RuntimeError("session has no session_id (begin() never ran)")
            if artifact_verdict(
                sibling, writes=frozenset({GEOMETRY}), overwrite=self._overwrite,
                session_id=session_id, content=lambda: "",
                scripts=scripts, explicit=explicit,
            ) != "write":
                return
            capture = self._geometry_capture
            if capture is None:
                capture = capture_fallback()
            from . import __version__ as _ver
            write_geometry_h5(
                sibling, capture,
                session_id=session_id, model_name=self.name,
                apegmsh_version=_ver,
            )
        except Exception as exc:  # noqa: BLE001
            warnings.warn(
                f"geometry sibling for {target} not written: {exc!r}",
                GeometryArtifactWarning,
                stacklevel=3,
            )
        finally:
            # Last, and outside the handlers above: under ``-W error`` it
            # must neither lose the sibling nor read as a failed write.
            if written:
                self.loads._warn_saved_directions(target, stacklevel=3)

    def _resolve_save_target(self, path: "str | Path | None") -> "Path":
        """The ``model.h5`` path; defined by the artifact-writing subclass."""
        raise NotImplementedError(
            f"{type(self).__name__} writes no artifacts (_writes_artifacts is False)"
        )

    def _snapshot_to_save(self) -> "FEMData":
        """The snapshot a save writes; defined by the artifact-writing subclass."""
        raise NotImplementedError(
            f"{type(self).__name__} writes no artifacts (_writes_artifacts is False)"
        )

    def _do_save(self, path: "Path", fem: "FEMData | None" = None) -> None:
        """Write the broker snapshot; defined by the artifact-writing subclass."""
        raise NotImplementedError(
            f"{type(self).__name__} writes no artifacts (_writes_artifacts is False)"
        )

    # Context-manager support
    def __enter__(self) -> "_SessionBase":
        return self.begin()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        # Return None (implicitly) rather than False so mypy doesn't
        # flag this as an overly-narrow __exit__ return type.  Python
        # treats a falsy/None return as "propagate the exception".
        self.end()

    # ------------------------------------------------------------------
    # Chain-phase freeze guard (Phase 3B.2d / ADR 0038)
    # ------------------------------------------------------------------

    def _check_chain_phase(self, operation: str) -> None:
        """Raise :class:`ChainPhaseError` when the session is post-extraction.

        A session is in *chain phase* once it has produced its first
        :class:`FEMData` snapshot (``self._fem is not None``).  After
        that the broker is canonical and any geometry / mesh / PG /
        label / parts / sections mutation would silently desync the
        broker from gmsh.  Build-phase APIs guard themselves by
        calling this helper at their entry point with a short
        ``operation`` name for the error message.

        Vanilla sessions / subclasses without ``_fem`` (e.g. low-level
        test fixtures) are not gated — the attribute is treated as
        ``None`` when absent, mirroring the rest of the cache helpers.

        Parameters
        ----------
        operation : str
            Short identifier of the API being called (e.g.
            ``"g.model.geometry.add_box"``, ``"g.mesh.generation.generate"``).
            Surfaces in the error message so users can pinpoint the
            offending call.
        """
        # A composite kept in a variable (``geo = g.model.geometry``) does
        # not pass ``_CompositeSlot`` again.  Every change that is guarded
        # against the chain phase is refused here too.
        self._check_model(operation)
        if getattr(self, "_fem", None) is None:
            return
        from .core._compose_errors import ChainPhaseError
        raise ChainPhaseError(
            f"{operation}: model frozen after first get_fem_data() / "
            f"reload; reload from H5 or restart to mutate geometry. "
            f"The interface-bridging constraints "
            f"(g.constraints.embedded / tied_contact / equalDOF / "
            f"rigid_link / rigid_diaphragm) remain available."
        )


    # ------------------------------------------------------------------
    # Composite creation
    # ------------------------------------------------------------------

    def _create_composites(self) -> None:
        """Instantiate each composite declared in ``_COMPOSITES``."""
        for attr_name, module_path, class_name, is_optional in self._COMPOSITES:
            try:
                mod = importlib.import_module(module_path, package=__package__)
                cls = getattr(mod, class_name)
                setattr(self, attr_name, cls(self))
            except ImportError as exc:
                if is_optional:
                    setattr(
                        self,
                        attr_name,
                        MissingOptionalDependency(
                            f"{class_name} support",
                            class_name.lower(),
                            extra=attr_name,
                            cause=exc,
                        ),
                    )
                else:
                    raise

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        status = "active" if self._active else "closed"
        return f"{type(self).__name__}('{self.name}', {status})"
