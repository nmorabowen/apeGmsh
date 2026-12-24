"""ADR 0143 Amendment 1, slice S2a: the ``/building`` zone and ``FEMData.building``.

Oracles (``internal_docs/proposal_building_zone.md``, "Invariants"):

* I1  a snapshot without a registration writes the file it always wrote:
  no ``/building``, no key, and the same bytes as before a registration was
  added and removed (:func:`test_i1_no_registration_writes_the_same_bytes`).
* I2  no hash moves: ``tests/test_v2_zone_keys.py``
  (``test_building_zone_leaves_hashes_unchanged``).
* I3  ``FEMData.from_h5(p).building == fem.building`` after every writer,
  row order included (:func:`test_i3_round_trip_after_every_writer`).
* I4  ``_check_levels`` / ``_level_names`` accept every stored registration.
* I5  one ``tests/fixtures/building_cases.json``: every refusal reason when
  the registration is built (before any file opens), again in each writer,
  and on a hand-damaged ``model.h5`` through ``FEMData.from_h5``.
* I6  ``content_hash(fem)`` equals the artifact hash of the file written
  from ``fem``, and P4 keeps the bridge's file silently (run this file with
  ``-W error::UserWarning``).
* I8  the committed ``schema_corpus/building_1.0.h5`` reads to its dump.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import pickle
import shutil
import warnings
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from apeGmsh import apeGmsh
from apeGmsh._kernel.building import (
    REASONS,
    BuildingError,
    BuildingRegistration,
    GridLine,
    build_registration,
)
from apeGmsh.mesh.FEMData import FEMData
from apeGmsh.mesh._building_h5 import decode_building
from apeGmsh.opensees._internal.schema_version import (
    BUILDING,
    BUILDING_KEY,
    SchemaVersionError,
    read_zone_version,
    reader_floor,
    reader_version,
)
from apeGmsh.opensees.emitter.h5_reader import MalformedH5Error
from tests.fixtures.schema import (
    BUILDING_CURRENT,
    BUILDING_FLOOR,
    NEUTRAL_CURRENT,
)

REPO = Path(__file__).resolve().parents[1]
CASES_PATH = REPO / "tests" / "fixtures" / "building_cases.json"
CASES = json.loads(CASES_PATH.read_text(encoding="utf-8"))
CORPUS = REPO / "tests" / "fixtures" / "schema_corpus"
#: sha256 of the committed corpus file; a regenerated file must say so here.
CORPUS_H5_SHA256 = "cd306751bed5e2f1e929de3ce4129cf82fb758a29abb9b38e179ce0ae07be438"


def _reg(**over: Any) -> BuildingRegistration:
    """A registration whose rows are deliberately not sorted (I3: order kept)."""
    kw: dict[str, Any] = dict(
        levels=(0.0, 0.4, 1.0),
        names=("Base", "Mezz", "Roof"),
        grids=(
            GridLine(name="C", family="letters", p0=(1.0, -0.2), p1=(1.0, 1.2)),
            GridLine(name="A", family="letters", p0=(0.0, -0.2), p1=(0.0, 1.2)),
            GridLine(name="S1", family="skew", p0=(0.0, 0.0),
                     p1=(math.cos(math.pi / 6), math.sin(math.pi / 6))),
        ),
        tol=1e-6,
    )
    kw.update(over)
    return BuildingRegistration(**kw)


@pytest.fixture(scope="module")
def fem() -> FEMData:
    with apeGmsh(model_name="building_s2a", verbose=False) as g:
        g.model.geometry.add_box(0, 0, 0, 1, 1, 1, label="b")
        g.physical.add_volume("b", name="B")
        g.mesh.sizing.set_global_size(0.5)
        g.mesh.generation.generate(dim=3)
        out = g.mesh.queries.get_fem_data(dim=3)
    return out


def _write_bridge(fem_: FEMData, path: Path) -> None:
    from apeGmsh.opensees import apeSees

    ops = apeSees(fem_)
    ops.model(ndm=3, ndf=3)
    mat = ops.nDMaterial.ElasticIsotropic(E=30e9, nu=0.2, rho=0.0)
    ops.element.FourNodeTetrahedron(pg="B", material=mat)
    ops.h5(str(path))


# ---------------------------------------------------------------------------
# The kernel contract
# ---------------------------------------------------------------------------


def test_reason_list_is_the_fixture_list_and_every_reason_has_a_case() -> None:
    assert tuple(CASES["reasons"]) == REASONS
    named = {r for c in CASES["cases"] for r in c["expect"].values()}
    assert set(REASONS) <= named, set(REASONS) - named


def test_building_error_refuses_an_unknown_reason() -> None:
    err = BuildingError("duplicate", "x")
    assert isinstance(err, ValueError) and err.reason == "duplicate"
    with pytest.raises(ValueError, match="unknown reason"):
        BuildingError("no-such-reason", "x")


def test_registration_is_frozen_and_needs_tol() -> None:
    reg = _reg()
    with pytest.raises(Exception):
        reg.tol = 1.0  # type: ignore[misc]
    with pytest.raises(TypeError):
        BuildingRegistration(levels=(0.0, 1.0), names=("a", "b"))  # type: ignore[call-arg]


@pytest.mark.parametrize("kw, reason", [
    ({"levels": "03", "names": ("a", "b")}, "levels-order"),
    ({"levels": (0.0, 3.0), "names": "ab"}, "names-count"),
])
def test_a_string_is_not_a_sequence_of_rows(kw: dict, reason: str) -> None:
    with pytest.raises(BuildingError) as ei:
        BuildingRegistration(tol=1e-6, **kw)
    assert ei.value.reason == reason
    with pytest.raises(BuildingError) as ei:
        GridLine(name="A", family="x", p0="12", p1=(0.0, 1.0))  # type: ignore[arg-type]
    assert ei.value.reason == "bad-point"


@pytest.mark.parametrize("kw, reason", [
    ({"levels": None}, "levels-order"),
    ({"levels": (0.0, 3.0), "names": None}, "names-count"),
    ({"levels": (0.0, 3.0), "names": ("a", "b"), "grids": None}, "bad-point"),
    ({"levels": 5}, "levels-order"),
])
def test_none_is_not_a_sequence_of_rows(kw: dict, reason: str) -> None:
    """Review F3: ``None`` (or a non-iterable) refuses with a reason, never a
    bare ``TypeError``."""
    with pytest.raises(BuildingError) as ei:
        BuildingRegistration(tol=1e-6, **kw)
    assert ei.value.reason == reason


def test_kernel_imports_nothing_from_the_bridge() -> None:
    """The name rule moved into ``_kernel/_names.py``; the old import path
    still serves the same function."""
    import ast

    from apeGmsh._kernel import _names
    from apeGmsh.opensees._internal import _combination_rules

    assert _combination_rules.name_problem is _names.name_problem
    for mod in ("building.py", "_names.py"):
        tree = ast.parse((REPO / "src" / "apeGmsh" / "_kernel" / mod).read_text(
            encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert "opensees" not in (node.module or ""), (mod, node.module)


def test_story_extractors_share_the_kernel_rules() -> None:
    """``opensees/building.py`` refuses through the kernel: one contract."""
    from apeGmsh.opensees import building as B

    with pytest.raises(BuildingError) as ei:
        B._check_levels((0.0,), "w")
    assert ei.value.reason == "levels-count"
    with pytest.raises(BuildingError) as ei:
        B._check_levels((0.0, 0.0), "w")
    assert ei.value.reason == "levels-order"
    with pytest.raises(BuildingError) as ei:
        B._level_names(("a",), 2, "w")
    assert ei.value.reason == "names-count"
    with pytest.raises(BuildingError) as ei:
        B._level_names(("a", "a"), 2, "w")
    assert ei.value.reason == "duplicate"
    # Behaviour kept: no tol rule and no name rule in the story extractors.
    assert list(B._check_levels((0.0, 1e-9), "w")) == [0.0, 1e-9]
    assert B._level_names((" a", "b"), 2, "w") == (" a", "b")


def test_zone_is_registered_with_its_own_key_and_no_envelope() -> None:
    assert BUILDING_KEY == f"{BUILDING}_schema_version" == "building_schema_version"
    assert str(reader_version(BUILDING)) == BUILDING_CURRENT
    assert str(reader_floor(BUILDING)) == BUILDING_FLOOR
    assert read_zone_version({"schema_version": NEUTRAL_CURRENT}, BUILDING) is None


# ---------------------------------------------------------------------------
# I5: building_cases.json
# ---------------------------------------------------------------------------


def _merged(case: dict) -> tuple[bool, dict]:
    spec = copy.deepcopy(CASES["base"])
    for section in ("meta", "attrs"):
        for k, v in case.get(section, {}).items():
            if v is None:
                spec[section].pop(k, None)
            else:
                spec[section][k] = v
    for table, cols in case.get("tables", {}).items():
        if cols is None:
            spec["tables"][table] = None
            continue
        for col, v in cols.items():
            if v is None:
                spec["tables"][table].pop(col, None)
            else:
                spec["tables"][table][col] = v
    return case.get("group", True), spec


def _f(v: Any) -> Any:
    if isinstance(v, list):
        return [_f(x) for x in v]
    return float(v)  # "nan", "inf", "-inf" included


def _column(spec: dict) -> tuple[Any, Any]:
    dtype = spec["dtype"]
    data = spec["data"]
    if dtype == "utf8":
        values = [bytes.fromhex(v) for v in data] if spec.get("hex") else list(data)
        return np.array(values, dtype=object).reshape(-1), h5py.string_dtype("utf-8")
    if dtype == "ascii":
        return (np.array([v.encode("ascii") for v in data], dtype=object).reshape(-1),
                h5py.string_dtype("ascii"))
    np_dtype = {"f8": np.float64, "f4": np.float32, "i4": np.int32}[dtype]
    arr = np.asarray(_f(data) if dtype != "i4" else data, dtype=np_dtype)
    if "shape" in spec:
        arr = arr.reshape(spec["shape"])
    return arr, None


def _attr(spec: dict) -> Any:
    dtype, value = spec["dtype"], spec["value"]
    if dtype == "utf8":
        return str(value)
    return {"f8": np.float64, "i4": np.int32}[dtype](_f(value) if dtype == "f8" else value)


def _apply(f: h5py.File, case: dict) -> None:
    """Write the case's zone into an open model.h5 (h5py)."""
    group, spec = _merged(case)
    for k, v in spec["meta"].items():
        f["meta"].attrs[k] = v
    if group == "datatype":  # a named datatype where the group belongs
        f["building"] = np.dtype("f8")
        return
    if group == "dangling-link":  # a soft link to nothing: h5py's `in` lists it, so it is present
        f["building"] = h5py.SoftLink("/no/such/building")
        return
    if group is not True:
        assert group is False, group
        return
    grp = f.create_group("building")
    for k, v in spec["attrs"].items():
        grp.attrs[k] = _attr(v)
    for table, cols in spec["tables"].items():
        if cols is None:
            continue
        sub = grp.create_group(table)
        for col, cspec in cols.items():
            data, dt = _column(cspec)
            if dt is None:
                sub.create_dataset(col, data=data)
            else:
                sub.create_dataset(col, data=data, dtype=dt)


def _rows(case: dict) -> dict:
    _, spec = _merged(case)
    lv, gr = spec["tables"]["levels"], spec["tables"]["grids"]
    return dict(
        levels=_f(lv["elevation"]["data"]),
        names=list(lv["name"]["data"]),
        grids=list(zip(gr["name"]["data"], gr["family"]["data"],
                       _f(gr["p0"]["data"]), _f(gr["p1"]["data"]))),
        tol=_f(spec["attrs"]["tol"]["value"]),
        up=spec["attrs"]["up"]["value"],
    )


def _build(case: dict) -> BuildingRegistration:
    """The registration a writer would be handed: built from the case rows
    in the documented order (``build_registration``, as the reader does)."""
    r = _rows(case)
    return build_registration(
        levels=r["levels"], names=r["names"],
        grids=[(n, fam, tuple(a), tuple(b)) for n, fam, a, b in r["grids"]],
        tol=r["tol"], up=r["up"])


def _smuggled(case: dict) -> BuildingRegistration:
    """The same rows, past every constructor check (as if altered after it)."""
    r = _rows(case)
    grids = []
    for n, fam, a, b in r["grids"]:
        g = object.__new__(GridLine)
        for k, v in (("name", n), ("family", fam), ("p0", tuple(a)), ("p1", tuple(b))):
            object.__setattr__(g, k, v)
        grids.append(g)
    reg = object.__new__(BuildingRegistration)
    for k, v in (("levels", tuple(r["levels"])), ("names", tuple(r["names"])),
                 ("grids", tuple(grids)), ("tol", r["tol"]), ("up", r["up"])):
        object.__setattr__(reg, k, v)
    return reg


_WRITE = [c for c in CASES["cases"] if "write" in c["expect"]]
_READ = [c for c in CASES["cases"] if "read" in c["expect"]]
_WRITE_REFUSED = [c for c in _WRITE if c["expect"]["write"] != "ready"]


@pytest.mark.parametrize("case", _WRITE, ids=[c["id"] for c in _WRITE])
def test_i5_building_the_registration(case: dict) -> None:
    want = case["expect"]["write"]
    if want == "ready":
        reg = _build(case)
        assert isinstance(reg, BuildingRegistration)
        return
    with pytest.raises(BuildingError) as ei:
        _build(case)
    assert ei.value.reason == want, str(ei.value)


@pytest.mark.parametrize("writer", ["to_h5", "apesees_h5"])
@pytest.mark.parametrize("case", _WRITE_REFUSED, ids=[c["id"] for c in _WRITE_REFUSED])
def test_i5_writers_refuse_before_opening_the_file(
    fem: FEMData, tmp_path: Path, case: dict, writer: str,
) -> None:
    """A registration altered after construction is refused by the writer
    itself, with the same reason, and no file is left behind."""
    bad = copy.copy(fem)
    bad.building = _smuggled(case)
    path = tmp_path / "m.h5"
    with pytest.raises(BuildingError) as ei:
        if writer == "to_h5":
            bad.to_h5(str(path))
        else:
            _write_bridge(bad, path)
    assert ei.value.reason == case["expect"]["write"], str(ei.value)
    assert not path.exists()


@pytest.fixture(scope="module")
def plain_file(fem: FEMData, tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("building_cases") / "plain.h5"
    fem.to_h5(str(path))
    return path


@pytest.mark.parametrize("case", _READ, ids=[c["id"] for c in _READ])
def test_i5_hand_damaged_file(plain_file: Path, tmp_path: Path, case: dict) -> None:
    """Every case written by h5py into a real model.h5, read by from_h5."""
    path = tmp_path / "case.h5"
    shutil.copy(plain_file, path)
    with h5py.File(path, "r+") as f:
        _apply(f, case)
    want = case["expect"]["read"]
    if want == "absent":
        assert FEMData.from_h5(str(path)).building is None
        return
    if want == "ready":
        assert FEMData.from_h5(str(path)).building == _build(case)
        return
    with pytest.raises((MalformedH5Error, SchemaVersionError)) as ei:
        FEMData.from_h5(str(path))
    cause = ei.value.__cause__
    assert isinstance(cause, BuildingError), repr(ei.value)
    assert cause.reason == want, str(ei.value)
    assert f"/building refused ({want})" in str(ei.value)
    # A version outside the range is a SchemaVersionError; the rest are
    # MalformedH5Error (the key and group disagreeing included).
    out_of_range = isinstance(cause.__cause__, SchemaVersionError)
    assert isinstance(ei.value, SchemaVersionError) is out_of_range


#: The files the app reads for the cases h5wasm cannot write (a named datatype):
#: written by :func:`write_app_files`, committed, and read here by Python.
APP_FILES = REPO / "apeGmshViewer" / "test" / "reader" / "fixtures" / "building"
_PY_BUILT = [c for c in _READ if c.get("group") == "datatype"]


def write_app_files(out: Path = APP_FILES) -> list[Path]:
    """Write each ``_PY_BUILT`` case into a minimal model.h5 (the neutral key
    and two nodes) with :func:`_apply`. Run ``python tests/test_building_zone.py``
    to regenerate them after a case changes."""
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for case in _PY_BUILT:
        path = out / f"{case['id']}.h5"
        with h5py.File(path, "w") as f:
            f.create_group("meta").attrs["neutral_schema_version"] = NEUTRAL_CURRENT
            nodes = f.create_group("nodes")
            nodes.create_dataset("ids", data=np.array([1, 2], dtype=np.int64))
            nodes.create_dataset("coords", data=np.zeros((2, 3)))
            _apply(f, case)
        paths.append(path)
    return paths


@pytest.mark.parametrize("case", _PY_BUILT, ids=[c["id"] for c in _PY_BUILT])
def test_i5_app_files_read_as_their_case(case: dict) -> None:
    """The committed file the app reads in place of an h5wasm-built one holds
    the case (a named datatype at /building, the case's key) and Python reads
    it with the case's reason, so the two suites judge the same bytes."""
    path = APP_FILES / f"{case['id']}.h5"
    assert path.is_file(), f"{path} is missing: run python tests/test_building_zone.py"
    _, spec = _merged(case)
    with h5py.File(path, "r") as f:
        assert isinstance(f["building"], h5py.Datatype)
        assert {k: f["meta"].attrs[k] for k in f["meta"].attrs if k != "neutral_schema_version"} == spec["meta"]
        with pytest.raises(BuildingError) as ei:
            decode_building(f)
    assert ei.value.reason == case["expect"]["read"], str(ei.value)


def test_i5_version_range_cases_are_schema_version_errors(
    plain_file: Path, tmp_path: Path,
) -> None:
    for cid in ("version-other-major", "version-older-major", "version-newer-minor"):
        case = next(c for c in CASES["cases"] if c["id"] == cid)
        path = tmp_path / f"{cid}.h5"
        shutil.copy(plain_file, path)
        with h5py.File(path, "r+") as f:
            _apply(f, case)
        with pytest.raises(SchemaVersionError):
            FEMData.from_h5(str(path))


# ---------------------------------------------------------------------------
# FEMData.building and its copies
# ---------------------------------------------------------------------------


def test_default_is_none_and_with_building_sets_and_removes(fem: FEMData) -> None:
    assert fem.building is None
    reg = _reg()
    fb = fem.with_building(reg)
    assert fb is not fem and fb.building is reg and fem.building is None
    assert fb.with_building(None).building is None
    assert fb.session_id == fem.session_id


def test_with_building_refuses_what_is_not_a_registration(fem: FEMData) -> None:
    with pytest.raises(TypeError, match="BuildingRegistration"):
        fem.with_building({"levels": (0.0, 1.0)})  # type: ignore[arg-type]
    bad = _smuggled(next(c for c in CASES["cases"] if c["id"] == "duplicate-level"))
    with pytest.raises(BuildingError) as ei:
        fem.with_building(bad)
    assert ei.value.reason == "duplicate"


def test_derived_snapshots_inherit_the_registration(fem: FEMData) -> None:
    from apeGmsh._kernel.records._masses import MassRecord

    reg = _reg()
    fb = fem.with_building(reg)
    nid = int(fb.nodes.ids[0])
    assert fb.with_mass(MassRecord(node_id=nid, mass=(1.0, 1.0, 1.0))).building is reg
    assert fb.with_units("kN_m_s").building is reg
    assert fb._replaced().building is reg
    assert copy.copy(fb).building is reg
    assert fb.repartition(2).building is reg
    assert pickle.loads(pickle.dumps(fb)).building == reg


def test_old_pickle_without_building_reads_none(fem: FEMData) -> None:
    old = copy.copy(fem)
    del old.building  # the shape of a pickle from before S2a
    assert pickle.loads(pickle.dumps(old)).building is None


# ---------------------------------------------------------------------------
# I1: no registration, no change
# ---------------------------------------------------------------------------


def test_i1_no_registration_writes_the_same_bytes(
    fem: FEMData, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from datetime import datetime, timezone

    import apeGmsh.mesh._femdata_h5_io as io

    class _Frozen:
        @staticmethod
        def now(tz: Any = None) -> datetime:
            return datetime(2026, 1, 1, tzinfo=timezone.utc)

    monkeypatch.setattr(io, "datetime", _Frozen)
    a, b, c = tmp_path / "a.h5", tmp_path / "b.h5", tmp_path / "c.h5"
    fem.to_h5(str(a))
    fem.with_building(_reg()).with_building(None).to_h5(str(b))
    fem.to_h5(str(c))
    assert a.read_bytes() == c.read_bytes()  # the writer is deterministic
    assert a.read_bytes() == b.read_bytes()
    with h5py.File(a, "r") as f:
        assert "building" not in f
        assert BUILDING_KEY not in f["meta"].attrs


@pytest.mark.parametrize("writer", ["to_h5", "apesees_h5"])
def test_i1_no_registration_no_zone_in_either_writer(
    fem: FEMData, tmp_path: Path, writer: str,
) -> None:
    path = tmp_path / "m.h5"
    if writer == "to_h5":
        fem.to_h5(str(path))
    else:
        _write_bridge(fem, path)
    with h5py.File(path, "r") as f:
        assert "building" not in f
        assert BUILDING_KEY not in f["meta"].attrs
    assert FEMData.from_h5(str(path)).building is None


# ---------------------------------------------------------------------------
# I3: round trip after every writer
# ---------------------------------------------------------------------------


def _written(fem_: FEMData, tmp_path: Path, writer: str) -> Path:
    from apeGmsh.opensees.model_data import ModelData
    from apeGmsh.opensees.opensees_model import OpenSeesModel

    path = tmp_path / f"{writer}.h5"
    if writer == "to_h5":
        fem_.to_h5(str(path))
        return path
    src = tmp_path / "bridge.h5"
    _write_bridge(fem_, src)
    if writer == "apesees_h5":
        return src
    if writer == "replay":
        OpenSeesModel.from_h5(str(src)).to_h5(str(path))
    elif writer == "model_data":
        ModelData.from_h5(str(src)).write(str(path))
    else:
        raise AssertionError(writer)
    return path


_WRITERS = ["to_h5", "apesees_h5", "replay", "model_data"]


@pytest.mark.parametrize("writer", _WRITERS)
def test_i3_round_trip_after_every_writer(
    fem: FEMData, tmp_path: Path, writer: str,
) -> None:
    reg = _reg()
    path = _written(fem.with_building(reg), tmp_path, writer)
    back = FEMData.from_h5(str(path)).building
    assert back == reg
    assert [g.name for g in back.grids] == ["C", "A", "S1"]
    with h5py.File(path, "r") as f:
        assert f["meta"].attrs[BUILDING_KEY] == BUILDING_CURRENT
        grp = f["building"]
        assert grp.attrs["up"] == "+z" and float(grp.attrs["tol"]) == 1e-6
        # No integer anywhere under /building (h5-schema.md, integer policy).
        kinds: list[str] = []
        grp.visititems(lambda _n, o: kinds.append(o.dtype.kind)
                       if isinstance(o, h5py.Dataset) else None)
        assert set(kinds) <= {"f", "O"}, kinds


def test_i3_empty_tables_are_written_zero_length(fem: FEMData, tmp_path: Path) -> None:
    levels_only = _reg(grids=())
    grids_only = _reg(levels=(), names=())
    for k, reg in enumerate((levels_only, grids_only)):
        path = tmp_path / f"m{k}.h5"
        fem.with_building(reg).to_h5(str(path))
        with h5py.File(path, "r") as f:
            assert f["building/grids/p0"].shape == (len(reg.grids), 2)
            assert f["building/levels/elevation"].shape == (len(reg.levels),)
        assert FEMData.from_h5(str(path)).building == reg


# ---------------------------------------------------------------------------
# I4: the story extractors accept every stored registration
# ---------------------------------------------------------------------------


def _stored() -> list[BuildingRegistration]:
    regs = [_build(c) for c in _READ if c["expect"]["read"] == "ready"]
    regs.append(_reg())
    with h5py.File(CORPUS / "building_1.0.h5", "r") as f:
        from apeGmsh.mesh._building_h5 import decode_building

        corpus = decode_building(f)
    assert corpus is not None
    regs.append(corpus)
    return regs


def test_i4_check_levels_and_level_names_accept_every_stored_registration() -> None:
    from apeGmsh.opensees.building import _check_levels, _level_names

    for reg in _stored():
        if not reg.levels:  # a grids-only registration names no story
            continue
        assert list(_check_levels(reg.levels, "I4")) == list(reg.levels)
        assert _level_names(reg.names, len(reg.levels), "I4") == reg.names


# ---------------------------------------------------------------------------
# I6: P4 (content_hash writes the zone)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("writer", ["to_h5", "apesees_h5", "replay"])
def test_i6_content_hash_equals_the_written_file(
    fem: FEMData, tmp_path: Path, writer: str,
) -> None:
    from apeGmsh._artifact_policy import artifact_content_hash, content_hash

    fb = fem.with_building(_reg())
    path = _written(fb, tmp_path, writer)
    assert content_hash(fb) == artifact_content_hash(path)
    assert content_hash(fb) != content_hash(fem)


def test_i6_p4_keeps_this_runs_bridge_file_silently(fem: FEMData, tmp_path: Path) -> None:
    from apeGmsh._artifact_policy import artifact_verdict, content_hash
    from apeGmsh.opensees._internal.schema_version import NEUTRAL

    fb = fem.with_building(_reg())
    target = tmp_path / "building_s2a.h5"
    _write_bridge(fb, target)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        verdict = artifact_verdict(
            target, writes=frozenset({NEUTRAL}), overwrite=True,
            session_id=fb.session_id, content=lambda: content_hash(fb),
            scripts=frozenset(), explicit=False,
        )
    assert verdict == "keep"


def test_i6_p4_a_changed_registration_is_stale(fem: FEMData, tmp_path: Path) -> None:
    """The zone is content for P4: a registration changed after the
    bridge's write refuses the session's write, with one warning."""
    from apeGmsh._artifact_policy import artifact_verdict, content_hash
    from apeGmsh.opensees._internal.schema_version import NEUTRAL

    fb = fem.with_building(_reg())
    target = tmp_path / "building_s2a.h5"
    _write_bridge(fb, target)
    changed = fb.with_building(_reg(tol=2e-6))
    with pytest.warns(UserWarning, match="different content"):
        verdict = artifact_verdict(
            target, writes=frozenset({NEUTRAL}), overwrite=True,
            session_id=changed.session_id, content=lambda: content_hash(changed),
            scripts=frozenset(), explicit=False,
        )
    assert verdict == "refuse"


# ---------------------------------------------------------------------------
# I8: the committed corpus file
# ---------------------------------------------------------------------------


def test_i8_corpus_file_reads_to_its_dump(tmp_path: Path) -> None:
    from tests.fixtures.schema_corpus._semantic_dump import (
        dump_building,
        dump_fem,
        dump_stamps,
    )

    src = CORPUS / "building_1.0.h5"
    era = json.loads((CORPUS / "building_1.0.dump.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(src.read_bytes()).hexdigest() == CORPUS_H5_SHA256
    h5 = tmp_path / src.name
    shutil.copy(src, h5)
    before = h5.read_bytes()
    fem_ = FEMData.from_h5(str(h5))
    today = {
        "fem": dump_fem(fem_),
        "meta": dump_stamps(str(h5)),
        "building": dump_building(fem_.building),
    }
    for key in ("fem", "meta", "building"):
        assert today[key] == era[key], key
    assert h5.read_bytes() == before
    reg = fem_.building
    assert reg is not None and len(reg.levels) == 5
    families: dict[str, list[GridLine]] = {}
    for g in reg.grids:
        families.setdefault(g.family, []).append(g)
    assert set(families) == {"letters", "skew30"}

    def angle(g: GridLine) -> float:
        return math.degrees(math.atan2(g.p1[1] - g.p0[1], g.p1[0] - g.p0[0]))

    assert all(abs(angle(g) - 90.0) < 1e-9 for g in families["letters"])
    assert all(abs(angle(g) - 30.0) < 1e-9 for g in families["skew30"])
    with h5py.File(h5, "r") as f:
        assert f["meta"].attrs[BUILDING_KEY] == BUILDING_CURRENT


def test_schema_doc_specifies_the_building_zone() -> None:
    doc = (REPO / "architecture" / "h5-schema.md").read_text(encoding="utf-8")
    for needle in (
        "## `/building`",
        f"| building (ADR 0143 A1) | `{BUILDING_KEY}` |",
        "An older apeGmsh that rewrites the file drops `/building`",
    ):
        assert needle in doc, needle


# ---------------------------------------------------------------------------
# The session's automatic write does not drop /building (review F1)
# ---------------------------------------------------------------------------


def _box_session_writes(name: str, write) -> list[str]:
    """Run a box session named ``name`` that calls ``write(fem)`` inside
    the block; return the messages of the ``UserWarning`` its ``end()``
    raised."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with apeGmsh(model_name=name, verbose=False) as g:
            g.model.geometry.add_box(0, 0, 0, 1, 1, 1, label="b")
            g.physical.add_volume("b", name="B")
            g.mesh.sizing.set_global_size(0.5)
            g.mesh.generation.generate(dim=3)
            write(g.mesh.queries.get_fem_data(dim=3))
    return [str(w.message) for w in caught if issubclass(w.category, UserWarning)]


def test_end_does_not_overwrite_a_building_zone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The reviewer's repro: ``fem.with_building(reg).to_h5`` into the
    session's own save target. The session's snapshot holds no
    registration, so ``end()`` would drop ``/building``: it refuses, with
    one warning naming the zone, and the file keeps it. Counted as neutral
    (the bug), the zone was overwritten without a word."""
    monkeypatch.setenv("APEGMSH_ARTIFACT_DIR", str(tmp_path))
    target = tmp_path / "auto_to_h5.h5"
    reg = _reg()
    messages = _box_session_writes(
        "auto_to_h5", lambda fem: fem.with_building(reg).to_h5(target))
    assert FEMData.from_h5(target).building == reg
    refused = [m for m in messages if str(target) in m]
    assert len(refused) == 1 and "building" in refused[0], messages


def test_end_writes_a_session_without_a_building(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The control: the same session with no registration anywhere writes
    its target silently, and the file holds no ``/building``."""
    monkeypatch.setenv("APEGMSH_ARTIFACT_DIR", str(tmp_path))
    target = tmp_path / "auto_plain.h5"
    messages = _box_session_writes("auto_plain", lambda fem: fem.to_h5(target))
    assert [m for m in messages if str(target) in m] == []
    with h5py.File(target, "r") as f:
        assert "building" not in f
    assert FEMData.from_h5(target).building is None


def test_artifact_zones_names_the_building_root(tmp_path: Path) -> None:
    """``/building`` is its own zone in the policy, not a neutral group."""
    from apeGmsh.mesh._geometry_h5_io import artifact_zones

    p = tmp_path / "z.h5"
    with h5py.File(p, "w") as f:
        f.create_group("meta")
        f.create_group("nodes")
        f.create_group("building")
    assert artifact_zones(p) == {"neutral", "building"}


def test_the_bridge_rewrites_its_own_building_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bridge over ``fem.with_building(reg)`` lists ``/building`` in the
    zones its automatic write produces. Without it, its own earlier file
    reads as dropping ``/building`` and is kept: a declaration made after
    the first emit never reached ``model.h5``."""
    from apeGmsh.opensees import apeSees

    monkeypatch.setenv("APEGMSH_ARTIFACT_DIR", str(tmp_path))
    target = tmp_path / "bridge_b.h5"
    digests = []

    def emit_twice(fem: FEMData) -> None:
        ops = apeSees(fem.with_building(_reg()))
        ops.model(ndm=3, ndf=3)
        m = ops.nDMaterial.ElasticIsotropic(E=30e9, nu=0.2, rho=0.0)
        ops.element.FourNodeTetrahedron(pg="B", material=m)
        ops.tcl(str(tmp_path / "d1.tcl"))
        digests.append(hashlib.sha256(target.read_bytes()).hexdigest())
        ops.nDMaterial.ElasticIsotropic(E=20e9, nu=0.3, rho=0.0)
        ops.tcl(str(tmp_path / "d2.tcl"))
        digests.append(hashlib.sha256(target.read_bytes()).hexdigest())

    _box_session_writes("bridge_b", emit_twice)
    assert digests[0] != digests[1]
    assert FEMData.from_h5(target).building == _reg()


def test_a_registered_copy_is_written_after_the_plain_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review G1: two bridges with the same declarations, over ``fem`` and
    then over ``fem.with_building(reg)``, nothing else changed between the
    emits. Both snapshots share ``snapshot_id`` (invariant 2), so a write
    memo keyed on it alone took the second for the first and never wrote
    ``/building``."""
    from apeGmsh.opensees import apeSees

    monkeypatch.setenv("APEGMSH_ARTIFACT_DIR", str(tmp_path))
    target = tmp_path / "auto_plain_then_declared.h5"
    inside = []

    def emit(fem: FEMData, deck: str) -> None:
        ops = apeSees(fem)
        ops.model(ndm=3, ndf=3)
        m = ops.nDMaterial.ElasticIsotropic(E=30e9, nu=0.2, rho=0.0)
        ops.element.FourNodeTetrahedron(pg="B", material=m)
        ops.tcl(str(tmp_path / deck))

    def plain_then_declared(fem: FEMData) -> None:
        emit(fem, "d1.tcl")
        emit(fem.with_building(_reg()), "d2.tcl")
        inside.append(FEMData.from_h5(target).building)

    _box_session_writes("auto_plain_then_declared", plain_then_declared)
    assert inside == [_reg()]
    assert FEMData.from_h5(target).building == _reg()


if __name__ == "__main__":
    for written in write_app_files():
        print(written)
