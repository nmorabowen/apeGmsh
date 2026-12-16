"""The D1 overwrite policy: when an automatic artifact write may replace a file.

ADR 0112 D1 makes every session run leave ``model.h5`` (and its geometry
sibling) at a conventional path, and the bridge will leave the fuller
``model.h5`` (neutral + ``/opensees``) at the same path (V2d, #1307).
Two writers at one path need one rule for who may replace what.  The
rule lives here, as module functions both writers call; it is the
maintainer's ruling of 2026-10-04 on #1307 (rules P1 to P4), with the
rulings of 2026-10-05 on PR #1439:

* **P2.** The session's default name is the ``__main__`` script's stem
  (:func:`main_script`).  With no real script (a notebook, ``-c``,
  stdin) nothing is written automatically, and one warning says so.
* **P3.** A file from another run is replaced only when its
  ``/provenance`` names a script this run's provenance also names, or
  names no script (:func:`provenance_scripts`).  A notebook cell's path
  (``.../ipykernel_<pid>/...``) carries the kernel's process id and is
  no stable identity, so it names no script: a notebook's file is
  replaced, and the docs say to give each notebook its own
  ``model_name``.  Under MPI only rank 0 writes automatically
  (:func:`mpi_rank`); a run whose mesh is partitioned (an MPI deck's)
  gets no automatic write.  A composed model is not partitioned for D1:
  it writes.  An explicit ``save_to=`` bypasses both gates (P7).
* **P4.** A file from this run (the same ``session_id``) that holds a
  zone the write would drop is this run's fuller output: it is kept
  silently when the content it holds is what the write would produce
  (:func:`content_hash`: **everything** the neutral zone carries, mesh,
  groups, labels, loads, masses, constraints and ties, never
  ``snapshot_id`` alone), and with a "stale" warning when anything
  changed after it was written.
* A refused model write also skips the geometry sibling, with one
  warning naming both files, so the pair stays consistent.

A foreign file, an existing one under ``overwrite=False``, or an older
file holding a zone the write would drop keep V2b's warnings (#1305),
with one exception ruled on #1307 (2026-10-06): a file whose
``/provenance`` names this run's script is this script's own earlier
output, and a script run twice replaces it, fuller or not, so
``model.h5`` and ``<stem>.geometry.h5`` end the run with one
``session_id``.
An explicit ``apeSees.h5(path)`` never consults this module (P7): it
keeps its ``'w'`` behaviour, because it is the user's intent.
"""
from __future__ import annotations

import hashlib
import os
import re
import sys
import uuid
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import h5py
import numpy as np

if TYPE_CHECKING:
    from ._internal.provenance import ProvenanceTable
    from .mesh.FEMData import FEMData

__all__ = [
    "MPI_RANK_ENV",
    "Verdict",
    "artifact_content_hash",
    "artifact_identity",
    "artifact_target_is_ours",
    "artifact_verdict",
    "bridge_view_for",
    "content_hash",
    "main_script",
    "mpi_rank",
    "neutral_content_hash",
    "provenance_scripts",
    "record_bridge_write",
]

#: Environment variables an MPI launcher (or ``srun``) sets to the rank
#: of the process it started, in the order they are consulted.
MPI_RANK_ENV: tuple[str, ...] = (
    "OMPI_COMM_WORLD_RANK",   # Open MPI
    "PMI_RANK",               # MPICH, Intel MPI, MS-MPI
    "PMIX_RANK",              # PMIx launchers
    "MV2_COMM_WORLD_RANK",    # MVAPICH2
    "SLURM_PROCID",           # srun
)

#: What :func:`artifact_verdict` answers: write the target; keep it as it
#: is, silently (this run's fuller output); or refuse, having warned.
Verdict = Literal["write", "keep", "refuse"]

#: Root groups that are not neutral-zone content (h5-schema.md, "Zone
#: registry"): the other zones, and ``/meta`` with its timestamp and ids.
_NON_NEUTRAL_ROOTS = frozenset(
    {"meta", "provenance", "opensees", "stages", "geometry", "sequence"})

#: A notebook cell as ipykernel names it: a file under a per-kernel
#: temp directory (``ipykernel_<pid>``), or IPython's older pseudo-file.
#: Neither outlives the kernel, so neither is a script identity for P3.
_NOTEBOOK_CELL = re.compile(r"(^|[\\/])ipykernel_\d+[\\/]|^<ipython-input-")

#: ``warnings.warn`` depth from these functions to the user's line:
#: the function, the writer's private method, its public caller
#: (``end()``, ``tcl()``, ...), the user's call.
_STACKLEVEL = 4

#: The extraction view (``FEMData.extract_view``: ``(dim,
#: remove_orphans)`` of the ``from_gmsh`` call) of the snapshot a bridge
#: last archived at each resolved target, by ``session_id``, for this
#: process (:func:`record_bridge_write`).  The session's ``end()`` asks
#: :func:`bridge_view_for` so that P4 compares the file with the same
#: view re-extracted now: a ``get_fem_data(dim=...)`` view narrower than
#: the session's own is then equal content, while a declaration made
#: after the bridge's write still differs and still warns.
_BRIDGE_WRITES: dict[Path, tuple[str, tuple[int | None, bool] | None]] = {}


def record_bridge_write(
    target: "str | Path", session_id: str,
    view: tuple[int | None, bool] | None,
) -> None:
    """Note that the bridge of ``session_id`` wrote the full ``model.h5``
    at ``target`` in this process from a snapshot extracted as ``view``
    (the bridge's automatic write calls this after its atomic replace)."""
    _BRIDGE_WRITES[Path(target).resolve()] = (session_id, view)


def bridge_view_for(
    target: "str | Path", session_id: str,
) -> tuple[int | None, bool] | None:
    """The view the bridge of ``session_id`` archived at ``target`` in this
    process, or ``None`` when no such bridge wrote it (or it wrote a
    snapshot no session extracted)."""
    entry = _BRIDGE_WRITES.get(Path(target).resolve())
    if entry is None or entry[0] != session_id:
        return None
    return entry[1]


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


def main_script() -> Path | None:
    """The user's ``__main__`` script, resolved, or ``None`` (P2).

    ``None`` when Python runs no real file as ``__main__`` (a REPL, a
    notebook cell, ``-c``, stdin), and when the ``__main__`` module is a
    launcher from the standard library or site-packages (``python -m
    pytest``, ``ipykernel``): the provenance classifier decides, so the
    name a session takes and the script its ``/provenance`` names are
    the same file.  A script run in place under the apeGmsh tree is the
    user's, as it is for provenance.
    """
    from ._internal.provenance import _APEGMSH, _USER, _classify

    main = sys.modules.get("__main__")
    try:
        file = main.__file__ if main is not None else None
    except AttributeError:  # a REPL or notebook __main__ has no file
        file = None
    if not file or not os.path.isfile(file):
        return None
    if _classify(file) not in (_USER, _APEGMSH):
        return None
    return Path(file).resolve()


def mpi_rank() -> int | None:
    """This process's MPI rank from the launcher's environment, or
    ``None`` outside an MPI launch (P3).

    Raises ``RuntimeError`` on a rank variable that is not an integer:
    a writer that cannot tell whether it is rank 0 must not write.
    """
    for name in MPI_RANK_ENV:
        value = os.environ.get(name, "").strip()
        if not value:
            continue
        try:
            return int(value)
        except ValueError:
            raise RuntimeError(
                f"{name}={value!r} is not an integer MPI rank; cannot tell "
                f"whether this process is rank 0, so nothing is written"
            ) from None
    return None


# ---------------------------------------------------------------------------
# The content
# ---------------------------------------------------------------------------


def _feed_token(h: "hashlib.blake2b", tag: bytes, data: bytes) -> None:
    h.update(tag)
    h.update(len(data).to_bytes(8, "little"))
    h.update(data)


def _feed_object(h: "hashlib.blake2b", el: object) -> None:
    """Feed one element of an object array: a string, bytes, ``None``, a
    number or an array.  Anything else is refused: its ``repr`` could
    carry an address, and a silent fallback would make the digest drift."""
    if el is None:
        h.update(b"N|")
    elif isinstance(el, bytes):
        _feed_token(h, b"B|", el)
    elif isinstance(el, str):
        _feed_token(h, b"U|", el.encode("utf-8"))
    elif isinstance(el, (bool, int, float)):
        _feed_token(h, b"P|", repr(el).encode("ascii"))
    elif isinstance(el, np.ndarray):
        _feed_array(h, el)
    elif isinstance(el, np.generic):
        _feed_array(h, np.asarray(el))
    else:
        raise TypeError(
            f"content hash: an object element of type {type(el).__name__} "
            f"in the neutral zone has no stable encoding"
        )


def _feed_array(h: "hashlib.blake2b", arr: np.ndarray) -> None:
    """Feed an array: a structured one field by field in dtype order (a
    nested compound recurses), an object one element by element, any
    other as its dtype tag, shape and contiguous bytes."""
    dt = arr.dtype
    if dt.names:
        h.update(b"S|")
        h.update(np.asarray(arr.shape, dtype=np.int64).tobytes())
        for name in dt.names:
            _feed_token(h, b"F|", name.encode("utf-8"))
            _feed_array(h, arr[name])
        h.update(b"E|")
    elif dt.kind == "O":
        h.update(b"O|")
        h.update(np.asarray(arr.shape, dtype=np.int64).tobytes())
        elements = arr.ravel().tolist()
        if all(isinstance(el, bytes) for el in elements):
            # The common case (a variable-length string column read
            # back as bytes): one length-prefixed run, one update.
            h.update(b"".join(
                b"B|" + len(el).to_bytes(8, "little") + el for el in elements
            ))
        else:
            for el in elements:
                _feed_object(h, el)
        h.update(b"E|")
    else:
        _feed_token(h, b"A|", dt.str.encode("ascii"))
        h.update(np.asarray(arr.shape, dtype=np.int64).tobytes())
        h.update(np.ascontiguousarray(arr).tobytes())


def _member(
    parent: "h5py.Group", name: str,
    kinds: "tuple[type, ...]" = (h5py.Group, h5py.Dataset),
) -> "h5py.Group | h5py.Dataset":
    """The object ``parent`` lists as ``name``, refused unless it is one of
    ``kinds``.

    h5py lists every link in ``keys()``, so a name can be a soft or
    external link that resolves to no object (opening it raises
    ``KeyError``) or a named datatype (neither a group nor a dataset).
    Neither is content any writer of this package produces, so the file is
    refused as the readers refuse it (``mesh/_building_h5.py``):
    ``MalformedH5Error`` naming the path, never a bare ``KeyError`` or
    ``AttributeError`` from deep inside a hash.
    """
    try:
        obj = parent[name]
    except KeyError as exc:  # listed by keys(), but the link resolves to nothing
        raise _malformed(parent, name, "is a link that resolves to no object") from exc
    if not isinstance(obj, kinds):
        wanted = " or ".join(
            "a group" if k is h5py.Group else "a dataset" for k in kinds)
        raise _malformed(parent, name, f"is a {type(obj).__name__}, not {wanted}")
    return obj


def _malformed(parent: "h5py.Group", name: str, what: str) -> Exception:
    """The ``MalformedH5Error`` :func:`_member` raises, naming the file and
    the path (imported here, off the hot path, as the readers import it)."""
    from .opensees.emitter.h5_reader import MalformedH5Error

    path = f"{parent.name.rstrip('/')}/{name}"
    return MalformedH5Error(f"{parent.file.filename}: {path} {what}.")


def _feed_node(h: "hashlib.blake2b", node: "h5py.Group | h5py.Dataset") -> None:
    for key in sorted(node.attrs.keys()):
        _feed_token(h, b"@|", key.encode("utf-8"))
        _feed_object(h, node.attrs[key])
    if isinstance(node, h5py.Dataset):
        h.update(b"D|")
        _feed_array(h, np.asarray(node[()]))
        return
    h.update(b"G|")
    for name in sorted(node.keys()):
        _feed_token(h, b"M|", name.encode("utf-8"))
        _feed_node(h, _member(node, name))
    h.update(b"E|")


def neutral_content_hash(root: "h5py.Group") -> str:
    """One digest of every neutral-zone group under ``root``.

    The groups are walked in name order; each dataset contributes its
    attributes (sorted by name), dtype tag, shape and contiguous bytes,
    a structured dataset field by field and an object (variable-length
    string) dataset element by element, so chunked and contiguous
    storage, and a write and its reload, give the same digest, and no
    element is ever encoded through its ``repr``.  ``/meta`` (timestamp,
    ids, name), ``/provenance`` and the other zones are not content and
    are skipped.

    Raises ``MalformedH5Error`` when a hashed name, at the root or below
    it, is a link that resolves to no object or a named datatype
    (:func:`_member`).
    """
    h = hashlib.blake2b(digest_size=16)
    for name in sorted(k for k in root.keys() if k not in _NON_NEUTRAL_ROOTS):
        _feed_token(h, b"R|", name.encode("utf-8"))
        _feed_node(h, _member(root, name))
    return h.hexdigest()


def content_hash(fem: "FEMData") -> str:
    """The digest of everything the neutral write of ``fem`` would put in
    the file (P4): the zone is written to an in-memory HDF5 file by the
    one neutral writer and hashed with :func:`neutral_content_hash`, so
    it equals :func:`artifact_content_hash` of the file that write
    leaves, whoever wrote it (the session or the bridge).  Both writers
    also write the snapshot's ``/building`` zone (ADR 0143 Amendment 1),
    which :func:`neutral_content_hash` reads, so it is written here too:
    without it a session holding a registration would read its own
    bridge-written file as stale.
    """
    from .mesh._femdata_h5_io import (
        building_of,
        write_building_tables,
        write_neutral_zone,
    )

    building = building_of(fem)
    name = f"apegmsh-content-{uuid.uuid4().hex}.h5"
    with h5py.File(name, "w", driver="core", backing_store=False) as f:
        write_neutral_zone(fem, f)
        if building is not None:
            write_building_tables(f, building)
        return neutral_content_hash(f)


def artifact_content_hash(path: "str | Path") -> str:
    """:func:`neutral_content_hash` of the artifact at ``path``; raises
    ``MalformedH5Error`` as it does."""
    with h5py.File(str(path), "r") as f:
        return neutral_content_hash(f)


# ---------------------------------------------------------------------------
# The file
# ---------------------------------------------------------------------------


def _attr_str(attrs: "h5py.AttributeManager", key: str) -> str:
    if key not in attrs:
        return ""
    raw = attrs[key]
    return raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)


def artifact_identity(path: "str | Path") -> tuple[str, frozenset[str]]:
    """``(session_id, scripts)`` of an apeGmsh artifact.

    ``session_id`` is the ``/meta`` attribute, or ``""`` when absent.
    ``scripts`` holds every ``/provenance/files`` row of kind ``script``
    (the ``__main__`` file of the run that wrote the file), absolute and
    case-normalised for a real file, as written for a pseudo-file
    (``<string>``, ``<stdin>``); a notebook cell is left out, as it is
    no stable identity.  Empty when the file carries no ``/provenance``
    or names no script.

    Raises ``MalformedH5Error`` when ``/meta``, ``/provenance``,
    ``/provenance/files`` or one of its columns is a link that resolves to
    no object or is not the group or dataset it must be (:func:`_member`).
    """
    group, dataset = (h5py.Group,), (h5py.Dataset,)
    with h5py.File(str(path), "r") as f:
        session_id = (_attr_str(_member(f, "meta", group).attrs, "session_id")
                      if "meta" in f else "")
        scripts: set[str] = set()
        prov = _member(f, "provenance", group) if "provenance" in f else None
        if prov is not None and "files" in prov:
            base_dir = _attr_str(prov.attrs, "base_dir")
            files = _member(prov, "files", group)
            paths = _member(files, "path", dataset).asstr()[()]
            kinds = _member(files, "kind", dataset).asstr()[()]
            for p, k in zip(paths, kinds):
                if k == "script":
                    key = _script_key(str(p), base_dir)
                    if key is not None:
                        scripts.add(key)
    return session_id, frozenset(scripts)


def _script_key(path: str, base_dir: str) -> str | None:
    """One comparable key for a provenance script path: as written for a
    pseudo-file, else absolute (``base_dir`` resolves a relative
    ``/provenance/files`` path) and case-normalised; ``None`` for a
    notebook cell (:data:`_NOTEBOOK_CELL`), which names no script."""
    from ._internal.provenance import _absolute

    if _NOTEBOOK_CELL.search(path):
        return None
    if path.startswith("<"):
        return path
    return os.path.normcase(os.path.abspath(_absolute(path, base_dir)))


def provenance_scripts(table: "ProvenanceTable | None") -> frozenset[str]:
    """The scripts a snapshot's provenance names, as :func:`artifact_identity`
    keys them: what the write would put in ``/provenance/files`` with kind
    ``script``.  Empty for a snapshot without a table, one whose
    declarations were made with no user ``__main__`` frame around them (a
    test function), or one made in a notebook.  P3 compares these with
    the target's: a file from another run is replaced when the two sets
    meet, or the file's is empty.
    """
    if table is None:
        return frozenset()
    keys = (_script_key(f.path, "") for f in table.files if f.kind == "script")
    return frozenset(k for k in keys if k is not None)


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------


def _refuse(
    message: str, skips: tuple[Path, ...], *, stacklevel: int = _STACKLEVEL + 1,
) -> Literal["refuse"]:
    """Warn once for a refused target and the files skipped with it.

    ``stacklevel`` counts from here; a helper that calls this adds its own
    frame, so the warning still names the user's line."""
    if skips:
        names = ", ".join(str(p) for p in skips)
        message = (
            f"{message} {names} is not written either, so the pair stays "
            f"consistent."
        )
    warnings.warn(message, stacklevel=stacklevel)
    return "refuse"


def _refuse_malformed(
    target: Path, exc: Exception, skips: tuple[Path, ...],
) -> Literal["refuse"]:
    """The one warning for an artifact whose links or objects the policy
    cannot read (:func:`_member`): it is neither replaced nor kept as this
    run's output."""
    return _refuse(
        f"{target} cannot be read as an apeGmsh artifact ({exc}); not "
        f"overwritten. Repair or remove it, or pass save_to=.",
        skips,
        stacklevel=_STACKLEVEL + 2,
    )


def artifact_verdict(
    target: Path,
    *,
    writes: frozenset[str],
    overwrite: bool,
    session_id: str,
    content: Callable[[], str],
    scripts: frozenset[str],
    explicit: bool,
    skips: tuple[Path, ...] = (),
) -> Verdict:
    """What an automatic D1 write may do at ``target``.

    ``writes`` names the zones the write produces; ``session_id`` is the
    ``/meta/session_id`` it would stamp; ``content`` gives, when asked,
    the :func:`content_hash` of what it would write (``lambda: ""`` for
    a file that carries no neutral zone, the geometry sibling);
    ``scripts`` is :func:`provenance_scripts` of the snapshot;
    ``explicit`` is True when the user named the target (``save_to=``),
    which exempts it from P3's same-script rule; ``skips`` are the files
    the caller leaves unwritten when the target is refused (the
    geometry sibling), named in that one warning.

    ``"write"`` when ``target`` does not exist, or when all of these hold:

    * ``overwrite`` is on, and the file is an apeGmsh artifact (a per-zone
      ``/meta`` version key; V2b);
    * **this run's file** (equal ``session_id``): it holds no zone the
      write would drop.  One that does is this run's fuller output (the
      bridge's neutral + ``/opensees``): ``"keep"``, silently, when its
      neutral content equals what the write would produce (P4), and
      ``"refuse"`` with one warning when it holds different content (a
      filtered ``get_fem_data``, or a change after it was written);
    * **another run's file**: its ``/provenance`` names a script in
      ``scripts`` (the same script, run again: replaced whatever zones
      it holds), or it holds no zone the write would drop (V2b's warning
      otherwise) and, unless ``explicit``, names no script (P3; a
      parameter sweep that keeps each run sets ``model_name`` per run,
      and so does each notebook, whose cells name no script).

    Every ``"refuse"`` is one warning (``UserWarning``); the file is
    never written elsewhere.
    """
    from .mesh._geometry_h5_io import artifact_zones, is_apegmsh_artifact

    if not target.exists():
        return "write"
    if not overwrite:
        return _refuse(f"{target} exists and overwrite=False; not written.", skips)
    from .opensees.emitter.h5_reader import MalformedH5Error

    try:
        is_artifact = is_apegmsh_artifact(target)
    except KeyError as exc:
        # A /meta link that resolves to no object: h5py's ``in`` lists it,
        # opening it raises.  (A named datatype at /meta opens and carries
        # attributes; with no zone key it is a foreign file below, with one
        # it is refused by artifact_identity.)
        return _refuse_malformed(
            target,
            MalformedH5Error(f"{target}: /meta is a link that resolves to no "
                             f"object ({exc})"),
            skips)
    if not is_artifact:
        return _refuse(
            f"{target} exists and is not an apeGmsh artifact (no /meta "
            f"schema key); not overwritten. Pass save_to= to write the "
            f"model elsewhere.",
            skips,
        )
    held = artifact_zones(target)
    try:
        file_session, file_scripts = artifact_identity(target)
    except MalformedH5Error as exc:
        return _refuse_malformed(target, exc, skips)
    dropped = sorted(held - writes)
    if file_session == session_id:
        if not dropped:
            return "write"
        # This run's fuller file (the bridge's): kept when its neutral
        # content equals what the caller would write now.  A session
        # whose bridge archived a ``get_fem_data(dim=...)`` view hands in
        # that view's content (:func:`bridge_view_for`), so a narrower
        # view is equal and a declaration made after the write differs.
        try:
            held_content = artifact_content_hash(target)
        except MalformedH5Error as exc:
            return _refuse_malformed(target, exc, skips)
        if held_content == content():
            return "keep"
        return _refuse(
            f"{target} holds different content than this session would "
            f"write (a filtered get_fem_data, or a change after it was "
            f"written) with its {', '.join(dropped)} zone(s); not replaced. "
            f"Emit again from the session's snapshot, or pass save_to=.",
            skips,
        )
    # P3, a script run twice: the file's ``/provenance`` names this run's
    # script, so the file is this script's earlier output, fuller or not,
    # and the run replaces it (the bridge then writes the fuller file
    # again, and ``model.h5`` and its sibling carry one ``session_id``).
    same_script = bool(file_scripts & scripts)
    if dropped and not same_script:
        return _refuse(
            f"{target} holds the {', '.join(dropped)} zone(s) that the "
            f"automatic write would drop; not overwritten. Write that "
            f"file under another name, or pass save_to=.",
            skips,
        )
    if not explicit and file_scripts and not same_script:
        return _refuse(
            f"{target} was written by another script "
            f"({', '.join(sorted(file_scripts))}); not overwritten. Set "
            f"model_name= per run to keep each run's output, or pass "
            f"save_to= to replace it.",
            skips,
        )
    return "write"


def artifact_target_is_ours(
    target: Path,
    *,
    writes: frozenset[str],
    overwrite: bool,
    session_id: str,
    content: Callable[[], str],
    scripts: frozenset[str],
    explicit: bool,
    skips: tuple[Path, ...] = (),
) -> bool:
    """May an automatic D1 write replace ``target``?  True for the
    ``"write"`` verdict of :func:`artifact_verdict`, whose parameters and
    rows this shares; ``"keep"`` and ``"refuse"`` are both False."""
    return artifact_verdict(
        target, writes=writes, overwrite=overwrite, session_id=session_id,
        content=content, scripts=scripts, explicit=explicit, skips=skips,
    ) == "write"
