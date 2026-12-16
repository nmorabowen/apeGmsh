"""The artifact policy refuses a file whose links or objects it cannot read.

``h5py`` lists every link in ``keys()``: a soft or external link that
resolves to no object, and a named datatype, are listed like a group. The
content hash (``neutral_content_hash``, used by ``artifact_content_hash`` and
``content_hash``) opened each listed name and crashed: ``KeyError`` on the
dangling link, ``AttributeError`` (``'Datatype' object has no attribute
'keys'``) on the datatype. ``artifact_identity`` crashed the same way on
``/meta`` and ``/provenance``. The readers already refuse such a file: a
dangling ``/building`` is ``MalformedH5Error`` with reason ``columns``
(``mesh/_building_h5.py``). The policy now refuses it the same way.

Oracles, each built here with h5py and independent of the code under test:

* every damaged name, at the root (``/building``, a neutral ``/nodes``, an
  unknown ``/zzz``) or below it, raises ``MalformedH5Error`` naming the path,
  never ``KeyError`` or ``AttributeError``;
* a name the hash skips (``/opensees``, ``/meta``) is not opened, so damage
  there does not refuse the hash;
* ``artifact_verdict`` on this run's fuller file, damaged, answers
  ``"refuse"`` with exactly one ``UserWarning``, and never raises;
* the same file read by ``FEMData.from_h5`` is refused as ``columns``.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import h5py
import numpy as np
import pytest

from apeGmsh._artifact_policy import (
    artifact_content_hash,
    artifact_identity,
    artifact_verdict,
)
from apeGmsh.opensees._internal.schema_version import NEUTRAL
from apeGmsh.opensees.emitter.h5_reader import MalformedH5Error
from tests.fixtures.schema import NEUTRAL_CURRENT

#: The four ways a listed name opens to nothing that is a group or dataset.
_DAMAGE = {
    "dangling": lambda g, n: g.__setitem__(n, h5py.SoftLink("/nowhere")),
    "external": lambda g, n: g.__setitem__(n, h5py.ExternalLink("missing.h5", "/x")),
    "datatype": lambda g, n: g.__setitem__(n, np.dtype("f8")),
}
_WHAT = {
    "dangling": "is a link that resolves to no object",
    "external": "is a link that resolves to no object",
    "datatype": "is a Datatype, not a group or a dataset",
}


def _artifact(path: Path, *, groups=("nodes",), sid: str = "S") -> Path:
    """A minimal apeGmsh artifact: ``/meta`` with a zone key and a session
    id, and one neutral dataset under ``/nodes``."""
    with h5py.File(path, "w") as f:
        m = f.create_group("meta")
        m.attrs["neutral_schema_version"] = NEUTRAL_CURRENT
        m.attrs["session_id"] = sid
        for g in groups:
            f.require_group(g)
        f["nodes"].create_dataset("ids", data=np.arange(3, dtype=np.int64))
    return path


@pytest.mark.parametrize("kind", sorted(_DAMAGE))
@pytest.mark.parametrize("root", ["building", "zzz"])
def test_a_damaged_root_name_is_refused(tmp_path: Path, root: str, kind: str) -> None:
    path = _artifact(tmp_path / "a.h5")
    with h5py.File(path, "a") as f:
        _DAMAGE[kind](f, root)
    with pytest.raises(MalformedH5Error, match=f"/{root} {_WHAT[kind]}"):
        artifact_content_hash(path)


@pytest.mark.parametrize("kind", sorted(_DAMAGE))
def test_a_damaged_name_below_the_root_is_refused(tmp_path: Path, kind: str) -> None:
    path = _artifact(tmp_path / "a.h5")
    with h5py.File(path, "a") as f:
        _DAMAGE[kind](f["nodes"], "extra")
    with pytest.raises(MalformedH5Error, match=f"/nodes/extra {_WHAT[kind]}"):
        artifact_content_hash(path)


@pytest.mark.parametrize("root", ["opensees", "meta_extra"])
def test_a_skipped_root_is_not_opened(tmp_path: Path, root: str) -> None:
    """``/opensees`` is not neutral content, so the hash never opens it."""
    path = _artifact(tmp_path / "a.h5")
    clean = artifact_content_hash(path)
    with h5py.File(path, "a") as f:
        if root == "opensees":
            f["opensees"] = h5py.SoftLink("/nowhere")
        else:
            f["meta"]["extra"] = h5py.SoftLink("/nowhere")
    assert artifact_content_hash(path) == clean


@pytest.mark.parametrize("kind", ["dangling", "datatype"])
@pytest.mark.parametrize("name", ["meta", "provenance"])
def test_artifact_identity_refuses_a_damaged_group(
        tmp_path: Path, name: str, kind: str) -> None:
    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as f:
        f.create_group("nodes")
        _DAMAGE[kind](f, name)
    what = "is a Datatype, not a group" if kind == "datatype" else _WHAT[kind]
    with pytest.raises(MalformedH5Error, match=f"/{name} {what}"):
        artifact_identity(path)


@pytest.mark.parametrize("kind", sorted(_DAMAGE))
def test_the_verdict_refuses_this_runs_damaged_file_with_one_warning(
        tmp_path: Path, kind: str) -> None:
    """This run's fuller file (``/opensees`` beside the neutral zone) is the
    branch that hashes the file: damaged, it is refused, not a crash."""
    target = _artifact(tmp_path / "model.h5", groups=("nodes", "opensees"))
    with h5py.File(target, "a") as f:
        _DAMAGE[kind](f, "building")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        verdict = artifact_verdict(
            target, writes=frozenset({NEUTRAL}), overwrite=True,
            session_id="S", content=lambda: "unused", scripts=frozenset(),
            explicit=False)
    assert verdict == "refuse"
    assert [w.category for w in caught] == [UserWarning]
    assert "cannot be read" in str(caught[0].message)
    assert "/building" in str(caught[0].message)


def test_the_verdict_refuses_a_damaged_provenance_with_one_warning(
        tmp_path: Path) -> None:
    target = _artifact(tmp_path / "model.h5")
    with h5py.File(target, "a") as f:
        f["provenance"] = h5py.SoftLink("/nowhere")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        verdict = artifact_verdict(
            target, writes=frozenset({NEUTRAL}), overwrite=True,
            session_id="S", content=lambda: "unused", scripts=frozenset(),
            explicit=False)
    assert verdict == "refuse"
    assert len(caught) == 1 and "/provenance" in str(caught[0].message)


def test_the_reader_refuses_the_same_dangling_building(tmp_path: Path) -> None:
    """The policy and the reader agree: the file the hash refuses, the
    reader refuses too (reason ``columns``)."""
    from apeGmsh.mesh.FEMData import FEMData
    from apeGmsh.opensees._internal.schema_version import (
        BUILDING,
        BUILDING_KEY,
        reader_version,
    )

    target = tmp_path / "model.h5"
    _tiny_fem().to_h5(str(target))
    with h5py.File(target, "a") as f:
        f["building"] = h5py.SoftLink("/nowhere")
        f["meta"].attrs[BUILDING_KEY] = str(reader_version(BUILDING))
    with pytest.raises(MalformedH5Error, match=r"refused \(columns\)"):
        FEMData.from_h5(str(target))
    with pytest.raises(MalformedH5Error, match="/building is a link"):
        artifact_content_hash(target)


def _tiny_fem():
    """One tetrahedron, built from arrays (no gmsh)."""
    from apeGmsh.mesh.FEMData import FEMData

    nodes = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
                      [0.0, 0.0, 1.0]])
    return FEMData.from_arrays(nodes, {"tet4": np.array([[1, 2, 3, 4]])})
