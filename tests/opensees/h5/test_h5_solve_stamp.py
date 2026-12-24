"""``/opensees@will_solve`` / ``@solve_refusals`` / ``@requires`` (ADR 0114 D6, opensees 2.24.0).

R4 (K1-5). The writer side: ``H5Emitter.set_solve_stamp(will_solve=,
solve_refusals=)`` and ``write`` stamps the three attributes together on
``/opensees``, deriving ``@requires`` from the verbs the program holds;
``H5Model.solve_stamp`` reads them back. The bridge side: ``apeSees.h5``
stamps every archive, an archival emit records the solve-time gates that
would refuse instead of raising, and ``OpenSeesModel`` fails closed on
them. Oracles:

- **Round trip.** Every field comes back as it went in, empty tuples
  included; a fork verb on the tape puts ``"fork"`` in ``@requires``.
- **Absent is None.** A writer never handed a stamp writes no attribute,
  and a reader returns ``None`` for it and for every file below 2.24.0
  (the corpus file of the prior minor).
- **Malformed fails loud.** A partial stamp, a non-0/1 ``@will_solve``, an
  unsorted ``@requires`` or an empty token raises ``MalformedH5Error``.
- **Hash scope.** The stamp folds into ``model_hash``.
- **Bridge.** ``will_solve`` is ``staged or any(Analysis)``; a LadrunoUP
  model with a solve and no system archives (where ``ops.tcl`` refuses)
  with ``"ladruno_up_solver"`` recorded, and its replay to a deck refuses;
  ``to_h5`` echoes the stamp hash-stable; ``build('live')`` refuses a
  ``"fork"`` requirement on a stock backend before touching the domain.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from apeGmsh.opensees import OpenSeesModel, apeSees
from apeGmsh.opensees._internal.build.errors import BridgeError
from apeGmsh.opensees._internal.lineage import compute_model_hash, read_stored_lineage
from apeGmsh.opensees._target import BackendInfo
from apeGmsh.opensees.emitter import h5_reader
from apeGmsh.opensees.emitter.caps import (
    CHAIN_ATTRS,
    FORK_CHAIN,
    REQUIRES_TOKENS,
    SolveStamp,
    binding_systems,
    binding_types,
    flat_requires,
    is_fork_chain,
    is_mpi_system,
    needs_fork,
    value_requires,
)
from apeGmsh.opensees.emitter.h5 import H5Emitter
from apeGmsh.opensees.emitter.h5_reader import MalformedH5Error
from apeGmsh.opensees.opensees_model import refuse_live_requires, unmet_requires

from tests.fixtures.schema import (
    OPENSEES_CURRENT,
    OPENSEES_PRIOR_MINOR,
    OPENSEES_SOLVE_STAMP_FROM,
)
from tests.opensees.h5._opensees_model_fixtures import build_simple_frame_fem

_CORPUS = Path(__file__).resolve().parents[2] / "fixtures" / "schema_corpus"


def _write(
    path: Path, stamp: "tuple[bool, tuple[str, ...]] | None", *, fork: bool = False,
) -> Path:
    e = H5Emitter()
    e.model(ndm=3, ndf=6)
    e.node(1, 0.0, 0.0, 0.0)
    e.fix(1, 1, 1, 1, 1, 1, 1)
    if fork:
        e.contact_surface(1, 1.0)  # a ledger row whose VERBS row requires the fork
    if stamp is not None:
        e.set_solve_stamp(will_solve=stamp[0], solve_refusals=stamp[1])
    e.write(str(path))
    return path


# -- writer / reader ------------------------------------------------------


@pytest.mark.parametrize("will_solve, refusals, fork", [
    (True, ("ladruno_up_solver",), True),
    (False, (), False),
    (True, ("a", "b", "a"), False),
], ids=["full", "empty", "repeated-refusal"])
def test_solve_stamp_round_trips(
    tmp_path: Path, will_solve: bool, refusals: tuple, fork: bool,
) -> None:
    out = _write(tmp_path / "m.h5", (will_solve, refusals), fork=fork)
    want = SolveStamp(will_solve, refusals, ("fork",) if fork else ())
    assert want.solve_mode == "flat" and want.solve_refusals_flat == refusals
    with h5py.File(out, "r") as f:
        attrs = f["opensees"].attrs
        assert f["meta"].attrs["opensees_schema_version"] == OPENSEES_CURRENT
        assert set(attrs) == {"will_solve", "solve_mode", "solve_refusals",
                              "solve_refusals_flat", "requires"}
        assert attrs["will_solve"].dtype == np.int8
        assert int(attrs["will_solve"]) == int(will_solve)
        assert attrs["solve_mode"] == "flat"
        assert attrs["solve_refusals"].shape == (len(refusals),)
        assert attrs["solve_refusals_flat"].shape == (len(refusals),)
        assert attrs["requires"].shape == (len(want.requires),)
    with h5_reader.open(str(out)) as m:
        assert m.solve_stamp() == want


def test_partitioned_stamp_round_trips_both_verdicts(tmp_path: Path) -> None:
    e = H5Emitter()
    e.model(ndm=3, ndf=6)
    e.node(1, 0.0, 0.0, 0.0)
    e.set_solve_stamp(will_solve=True, solve_mode="partitioned",
                      solve_refusals=(), solve_refusals_flat=("ladruno_up_solver",))
    e.write(str(tmp_path / "p.h5"))
    with h5_reader.open(str(tmp_path / "p.h5")) as m:
        stamp = m.solve_stamp()
    # A partitioned mode puts "mpi" in @requires (opensees 2.33.0, #2372).
    assert stamp == SolveStamp(True, (), ("mpi",), "partitioned", ("ladruno_up_solver",))
    assert stamp.refusals_for("partitioned") == ()
    assert stamp.refusals_for("flat") == ("ladruno_up_solver",)
    with pytest.raises(ValueError, match="no verdict for partition mode"):
        stamp.refusals_for("ranked")
    with pytest.raises(ValueError, match="needs its flat verdict"):
        SolveStamp(True, solve_mode="partitioned")
    with pytest.raises(ValueError, match="needs its flat verdict"):
        H5Emitter().set_solve_stamp(will_solve=True, solve_mode="partitioned")


def test_a_writer_never_handed_a_stamp_writes_no_attribute(tmp_path: Path) -> None:
    out = _write(tmp_path / "m.h5", None)
    with h5py.File(out, "r") as f:
        assert set(f["opensees"].attrs) == set()
    with h5_reader.open(str(out)) as m:
        assert m.solve_stamp() is None


def test_prior_minor_corpus_file_has_no_stamp() -> None:
    """The newest corpus file below the stamp's minor carries none, and
    the stamp's own file does: a fixed point of the history, whatever
    the current or prior minor is."""
    def minor_of(text: str) -> tuple[int, int]:
        major, minor = text.split(".")[:2]
        return int(major), int(minor)

    stamp_from = minor_of(OPENSEES_SOLVE_STAMP_FROM)
    plain = re.compile(r"opensees_(\d+\.\d+)\.h5")   # not the variants
    minors = sorted(
        minor_of(match.group(1))
        for p in _CORPUS.glob("opensees_*.h5")
        if (match := plain.fullmatch(p.name)) is not None)
    below = [m for m in minors if m < stamp_from]
    assert below and stamp_from in minors, "rebuild the corpus"
    for minor, stamped in ((below[-1], False), (stamp_from, True)):
        path = _CORPUS / f"opensees_{minor[0]}.{minor[1]}.h5"
        with h5_reader.open(str(path)) as m:
            assert (m.solve_stamp() is not None) is stamped, path.name


def test_set_solve_stamp_refuses_a_second_call_and_bad_arguments() -> None:
    e = H5Emitter()
    e.set_solve_stamp(will_solve=True)
    with pytest.raises(RuntimeError, match="already set"):
        e.set_solve_stamp(will_solve=False)
    with pytest.raises(TypeError, match="must be a bool"):
        H5Emitter().set_solve_stamp(will_solve=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="non-empty strings"):
        H5Emitter().set_solve_stamp(will_solve=True, solve_refusals="gate")
    with pytest.raises(TypeError, match="non-empty strings"):
        H5Emitter().set_solve_stamp(will_solve=True, solve_refusals=("",))


def test_solve_stamp_accessor_is_none_until_set_then_derives_requires() -> None:
    e = H5Emitter()
    assert e.solve_stamp() is None
    e.model(ndm=3, ndf=6)
    e.contact_surface(1, 1.0)
    e.set_solve_stamp(will_solve=False)
    assert e.solve_stamp() == SolveStamp(False, (), ("fork",))


def _tamper(path: Path, **attrs: object) -> None:
    with h5py.File(path, "r+") as f:
        g = f["opensees"]
        for name, value in attrs.items():
            if value is None:
                del g.attrs[name]
            elif isinstance(value, list):
                g.attrs.create(name, np.array(value, dtype=object),
                               dtype=h5py.string_dtype(encoding="utf-8"))
            else:
                g.attrs[name] = value


@pytest.mark.parametrize("tamper, match", [
    ({"will_solve": np.int8(2)}, "only stamps the int8 0 or 1"),
    ({"will_solve": np.float64(1.0)}, "only stamps the int8 0 or 1"),
    ({"will_solve": np.array([1, 0], dtype=np.int8)}, "only stamps the int8 0 or 1"),
    ({"requires": None}, "@requires is missing"),
    ({"solve_refusals": None}, "@solve_refusals is missing"),
    ({"solve_refusals_flat": None}, "@solve_refusals_flat is missing"),
    ({"solve_mode": None}, "@solve_mode is missing"),
    ({"solve_mode": "ranked"}, "solve_mode must be one of"),
    ({"solve_refusals_flat": []}, "flat stamp's solve_refusals_flat must equal"),
    ({"requires": ["mp", "fork"]}, "sorted and unique"),
    ({"requires": ["fork", "fork"]}, "sorted and unique"),
    ({"solve_refusals": ["ok", ""]}, "empty token"),
    ({"requires": "fork"}, "expected a 1-D array"),
], ids=[
    "will_solve-2", "will_solve-float", "will_solve-array", "no-requires",
    "no-refusals", "no-refusals-flat", "no-mode", "unknown-mode",
    "flat-verdicts-differ", "unsorted", "duplicate", "empty-token",
    "scalar-requires",
])
def test_malformed_stamp_fails_loud(tmp_path: Path, tamper: dict, match: str) -> None:
    out = _write(tmp_path / "m.h5", (True, ("g",)), fork=True)
    _tamper(out, **tamper)
    with h5_reader.open(str(out)) as m, pytest.raises(MalformedH5Error, match=match):
        m.solve_stamp()


def test_stamp_folds_into_model_hash(tmp_path: Path) -> None:
    def digest(path: Path) -> str:
        with h5py.File(path, "r") as f:
            return compute_model_hash("", f["opensees"])

    none = digest(_write(tmp_path / "none.h5", None))
    solve = digest(_write(tmp_path / "solve.h5", (True, ())))
    archive = digest(_write(tmp_path / "archive.h5", (False, ())))
    refused = digest(_write(tmp_path / "refused.h5", (True, ("g",))))
    assert len({none, solve, archive, refused}) == 4
    assert digest(_write(tmp_path / "solve2.h5", (True, ()))) == solve


# -- the bridge stamps every archive ----------------------------------------


def _frame_bridge(*, analysis: bool) -> apeSees:
    ops = apeSees(build_simple_frame_fem())
    ops.model(ndm=3, ndf=6)
    transf = ops.geomTransf.Linear(vecxz=(1.0, 0.0, 0.0))
    ops.element.elasticBeamColumn(
        pg="Cols", transf=transf,
        A=0.0125, E=2900.25, Iz=1.5e-4, Iy=2.5e-4, G=1100.75, J=3.5e-4,
    )
    ops.fix(nodes=[1], dofs=(1, 1, 1, 1, 1, 1))
    if analysis:
        # ``will_solve`` is ``staged or any(Analysis)``: the Analysis
        # primitive alone makes the archive a solving one.
        ops.system.UmfPack()
        ops.analysis.Static()
    return ops


@pytest.mark.parametrize("analysis", [False, True], ids=["model-only", "solving"])
def test_apesees_h5_stamps_will_solve(tmp_path: Path, analysis: bool) -> None:
    out = tmp_path / "m.h5"
    _frame_bridge(analysis=analysis).h5(str(out))
    model = OpenSeesModel.from_h5(out)
    assert model.solve_stamp == SolveStamp(analysis, (), ())
    # No refusal recorded, so the deck replays.
    assert "elasticBeamColumn" in model.build("tcl")


def test_to_h5_echoes_the_stamp_hash_stable(tmp_path: Path) -> None:
    src, dst = tmp_path / "src.h5", tmp_path / "dst.h5"
    _frame_bridge(analysis=True).h5(str(src))
    OpenSeesModel.from_h5(src).to_h5(dst)
    assert OpenSeesModel.from_h5(dst).solve_stamp == SolveStamp(True, (), ())
    with h5py.File(src, "r") as a, h5py.File(dst, "r") as b:
        assert read_stored_lineage(a["meta"])[1] == read_stored_lineage(b["meta"])[1]
        assert dict(a["opensees"].attrs).keys() == dict(b["opensees"].attrs).keys()


def test_replay_fails_closed_on_a_stored_refusal(tmp_path: Path) -> None:
    out = tmp_path / "m.h5"
    _frame_bridge(analysis=True).h5(str(out))
    _tamper(out, solve_refusals=["serial_mumps"], solve_refusals_flat=["serial_mumps"])
    model = OpenSeesModel.from_h5(out)
    assert model.solve_stamp is not None
    assert model.solve_stamp.solve_refusals == ("serial_mumps",)
    for target in ("tcl", "py", "live"):
        with pytest.raises(BridgeError, match="'serial_mumps'.*fails closed"):
            model.build(target)
    # The H5 -> H5 echo is not a solve: it still rewrites the file as it is.
    model.build("h5", out=str(tmp_path / "echo.h5"))
    assert OpenSeesModel.from_h5(tmp_path / "echo.h5").solve_stamp == model.solve_stamp


# -- an archival emit records the gates that would refuse ------------------


def _up_column_bridge(*, partitions: int = 1, system: "str | None" = None,
                      datum: bool = True):
    pytest.importorskip("gmsh")
    from apeGmsh import apeGmsh

    with apeGmsh(model_name="up_stamp", verbose=False) as g:
        g.model.geometry.add_rectangle(0.0, 0.0, 0.0, 1.0, 4.0, label="soil")
        g.physical.add_surface("soil", name="Soil")
        # A drained top line gives the pressure region its datum, so the
        # only gate in play is the D4 solver one.
        g.model.select(dim=1).on_plane((0, 4.0, 0), (0, 1, 0), tol=1e-6).to_physical("Top")
        g.mesh.structured.set_recombine("soil", dim=2)
        g.mesh.sizing.set_global_size(1.0)
        g.mesh.generation.generate(2)
        g.mesh.structured.recombine()
        if partitions > 1:
            g.mesh.partitioning.partition(partitions)
        g.mesh.partitioning.renumber(base=1)
        fem = g.mesh.queries.get_fem_data(dim=2)
    assert (len(fem.partitions) > 1) == (partitions > 1)
    ops = apeSees(fem)
    ops.model(ndm=2, ndf=3)
    mat = ops.nDMaterial.ElasticIsotropic(E=1e4, nu=0.3, rho=2.0)
    ops.element.LadrunoUP(
        pg="Soil", material=mat, Kf=2.2e6, poro=0.4, rhoF=1.0, perm=(1e-4, 1e-4),
    )
    if datum:
        ops.fix(pg="Top", dofs=(0, 0, 1))
    if system is not None:
        getattr(ops.system, system)()
    ops.analysis.Static()  # solve-bearing; with no system the D4 gate refuses a deck
    return ops


def test_archival_emit_records_the_refusing_gates(tmp_path: Path) -> None:
    ops = _up_column_bridge()
    with pytest.raises(BridgeError, match="no linear system"):
        ops.tcl(str(tmp_path / "deck.tcl"))
    out = tmp_path / "m.h5"
    ops.h5(str(out))  # the archive is written where the deck is refused
    model = OpenSeesModel.from_h5(out)
    stamp = model.solve_stamp
    assert stamp is not None and stamp.will_solve
    assert stamp.solve_mode == "flat"
    assert stamp.solve_refusals_flat == stamp.solve_refusals == ("ladruno_up_solver",)
    # A fork ELEMENT type rides the generic ``element`` verb, whose VERBS
    # row requires nothing: the requirement is value-dependent, which ADR
    # 0114 D6 keeps out of ``@requires`` until K4 moves typed fork verbs
    # onto the command channel. Only fork *verbs* (contact, embedded,
    # eigen_feast, profiler, ...) reach it today.
    assert stamp.requires == ()
    assert "ladruno_up_solver" in stamp.solve_refusals
    with pytest.raises(BridgeError, match="'ladruno_up_solver'.*fails closed"):
        model.build("tcl")


# -- Ruling A: verdicts per partition mode -----------------------------------


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_partitioned_archive_without_system_is_refused_on_flat_replay(
    tmp_path: Path,
) -> None:
    """A partitioned LadrunoUP deck with no explicit ``system`` is allowed
    (it rides the ADR 0027 auto-emitted general solver), so the archive's
    own verdict is empty; its flat replay has no auto-emit and would solve
    on ProfileSPD, so the stored flat verdict refuses it."""
    ops = _up_column_bridge(partitions=2)
    ops.tcl(str(tmp_path / "deck.tcl"))  # the partitioned deck is legal
    out = tmp_path / "p.h5"
    ops.h5(str(out))
    model = OpenSeesModel.from_h5(out)
    stamp = model.solve_stamp
    assert stamp is not None and stamp.will_solve
    assert stamp.solve_mode == "partitioned"
    assert stamp.solve_refusals == ()
    assert stamp.solve_refusals_flat == ("ladruno_up_solver",)
    with pytest.raises(BridgeError, match="flat solve.*'ladruno_up_solver'.*fails closed"):
        model.build("tcl")
    with pytest.raises(BridgeError, match="'ladruno_up_solver'"):
        model.build("py")
    # The echo is not a solve.
    model.build("h5", out=str(tmp_path / "echo.h5"))
    assert OpenSeesModel.from_h5(tmp_path / "echo.h5").solve_stamp == stamp


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_valid_partitioned_archive_still_replays(tmp_path: Path) -> None:
    ops = _up_column_bridge(partitions=2, system="UmfPack")
    out = tmp_path / "p.h5"
    ops.h5(str(out))
    model = OpenSeesModel.from_h5(out)
    stamp = model.solve_stamp
    assert stamp is not None
    assert stamp.solve_mode == "partitioned"
    assert stamp.solve_refusals == () and stamp.solve_refusals_flat == ()
    deck = model.build("tcl")
    assert "LadrunoUP" in deck and "UmfPack" in deck


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_partitioned_mumps_archive_replays_flat_as_the_flat_emit_does(
    tmp_path: Path,
) -> None:
    """The flat verdict is what ``ops.tcl(flat=True)`` decides on the same
    model: the serial-Mumps gate keys on the FEM's partition count (ADR 0027
    twin decks), so a partitioned archive with an explicit ``Mumps`` must
    replay flat exactly as its flat emit succeeds (review of #1616, finding 1)."""
    ops = _up_column_bridge(partitions=2, system="Mumps")
    ops.tcl(str(tmp_path / "flat.tcl"), flat=True)  # the flat emit is legal
    out = tmp_path / "p.h5"
    ops.h5(str(out))
    model = OpenSeesModel.from_h5(out)
    stamp = model.solve_stamp
    assert stamp is not None and stamp.solve_mode == "partitioned"
    assert stamp.solve_refusals == () and stamp.solve_refusals_flat == ()
    assert "Mumps" in model.build("tcl")


def test_archival_stamp_records_the_pressure_datum_gate(tmp_path: Path) -> None:
    """A sealed static u-p column: the datum gate refuses the deck and the
    archive records it, under both modes (the gate ignores the mode)."""
    ops = _up_column_bridge(system="UmfPack", datum=False)
    with pytest.raises(BridgeError, match="NO fixed pressure DOF"):
        ops.tcl(str(tmp_path / "deck.tcl"))
    out = tmp_path / "m.h5"
    ops.h5(str(out))
    stamp = OpenSeesModel.from_h5(out).solve_stamp
    assert stamp is not None
    assert stamp.solve_refusals == ("up_pressure_datum",)
    assert stamp.solve_refusals_flat == ("up_pressure_datum",)


def test_archival_stamp_records_serial_mumps_in_the_archives_own_mode(
    tmp_path: Path,
) -> None:
    """An unpartitioned column with an explicit ``Mumps``: the deck is
    refused ("unknown system type") and the flat archive records the
    gate in its own (flat) verdict."""
    ops = _up_column_bridge(system="Mumps")
    with pytest.raises(BridgeError, match="unknown system type"):
        ops.tcl(str(tmp_path / "deck.tcl"))
    out = tmp_path / "m.h5"
    ops.h5(str(out))
    stamp = OpenSeesModel.from_h5(out).solve_stamp
    assert stamp is not None and stamp.solve_mode == "flat"
    assert stamp.solve_refusals == ("serial_mumps",)
    assert stamp.solve_refusals_flat == ("serial_mumps",)


def test_a_partial_stamp_never_reads_as_unstamped(tmp_path: Path) -> None:
    """Any stamp attribute without ``@will_solve`` is a malformed stamp, not
    an absent one (review of #1616, finding 4)."""
    for name in ("solve_mode", "solve_refusals", "solve_refusals_flat", "requires"):
        out = _write(tmp_path / f"{name}.h5", (True, ("g",)), fork=True)
        _tamper(out, will_solve=None)
        with h5py.File(out, "r+") as f:
            for other in ("solve_mode", "solve_refusals", "solve_refusals_flat", "requires"):
                if other != name:
                    del f["opensees"].attrs[other]
        with h5_reader.open(str(out)) as m, pytest.raises(
                MalformedH5Error, match=rf"carries \['{name}'\] without @will_solve"):
            m.solve_stamp()


# -- build('live') refuses a fork requirement on stock -----------------------


def _backend(kind: str) -> BackendInfo:
    return BackendInfo(kind=kind, build=None if kind == "stock" else "a" * 40,
                       version="3.7.1", source="fake.pyd")


def test_refuse_live_requires_verdicts() -> None:
    refuse_live_requires(None, _backend("stock"))
    refuse_live_requires(SolveStamp(True), _backend("stock"))
    refuse_live_requires(SolveStamp(True, requires=("fork",)), _backend("fork"))
    with pytest.raises(BridgeError, match="require 'fork'.*stock build"):
        refuse_live_requires(SolveStamp(True, requires=("fork",)), _backend("stock"))
    with pytest.raises(BridgeError, match="'mp'.*newer bridge"):
        refuse_live_requires(SolveStamp(True, requires=("fork", "mp")), _backend("fork"))


def test_build_live_refuses_before_touching_the_domain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import apeGmsh.opensees.emitter.live as live_mod

    out = tmp_path / "m.h5"
    _frame_bridge(analysis=True).h5(str(out))
    _tamper(out, requires=["fork"])
    model = OpenSeesModel.from_h5(out)
    assert model.solve_stamp is not None and model.solve_stamp.requires == ("fork",)

    constructed: list[object] = []

    class _Live:
        def __init__(self, *, wipe: bool = True) -> None:
            constructed.append(self)
            raise AssertionError("the live emitter must not be constructed")

    monkeypatch.setattr(live_mod, "LiveOpsEmitter", _Live)
    monkeypatch.setattr(live_mod, "get_backend_info", lambda: _backend("stock"))
    with pytest.raises(BridgeError, match="require 'fork'"):
        model.build("live")
    assert constructed == []


# -- the value tokens "mpco" and "mpi" (opensees 2.33.0, #2372) --------------


@pytest.mark.parametrize("kinds, systems, mode, want", [
    ((), (), "flat", frozenset()),
    (("Node", "Element"), ("UmfPack", "BandGeneral"), "flat", frozenset()),
    (("mpco",), (), "flat", frozenset({"mpco"})),
    (("MPCO",), (), "flat", frozenset({"mpco"})),
    ((), ("Mumps",), "flat", frozenset({"mpi"})),
    ((), ("MumpsParallel",), "flat", frozenset({"mpi"})),
    ((), (), "partitioned", frozenset({"mpi"})),
    (("mpco",), ("Mumps",), "partitioned", frozenset({"mpco", "mpi"})),
    ((), ("Pardiso",), "flat", frozenset({"fork"})),
    ((), ("UmfPack", "pardiso"), "flat", frozenset({"fork"})),
    (("mpco",), ("Pardiso", "Mumps"), "partitioned",
     frozenset({"fork", "mpco", "mpi"})),
], ids=["none", "plain", "mpco", "mpco-case", "mumps", "mumps-family",
        "partitioned", "all", "pardiso", "pardiso-staged-case",
        "every-token"])
def test_value_requires_closed_form(
    kinds: tuple, systems: tuple, mode: str, want: frozenset,
) -> None:
    assert value_requires(recorder_kinds=kinds, chains=_systems(systems),
                          solve_mode=mode) == want
    assert want <= set(REQUIRES_TOKENS)


def _systems(systems: "tuple[str, ...]") -> "tuple[dict[str, str], ...]":
    """One analysis chain per ``system`` type, as a global chain and its
    stages store them."""
    return tuple({"system": s} for s in systems)


#: Closed-form rows over every :data:`FORK_CHAIN` family: one chain each
#: (global, then staged), stored under the family's chain attr.
_FORK_CHAIN_ROWS = [
    (({"integrator": "LoadControl"},), ()),
    (({"integrator": "LadrunoLoadControl"},), ("fork",)),
    (({"integrator": "LoadControl"}, {"integrator": "ladrunohht"}), ("fork",)),
    (({"integrator": "ExplicitBatheLNVDSMSConsistent"},), ("fork",)),
    (({"numberer": "RCM"},), ()),
    (({"numberer": "LadrunoParallelRCM"},), ("fork",)),
    (({"numberer": "LadrunoParallelRCM",
       "numberer_runtime_fallback": "RCM"},), ()),
    (({"test": "NormDispIncr"},), ()),
    (({"test": "LadrunoStabilizedUnbalance"},), ("fork",)),
    (({"handler": "Transformation"},), ()),
    (({"handler": "LadrunoProjection"},), ("fork",)),
    (({"handler": "LADRUNOCONTACT"},), ("fork",)),
    (({"constraints": "LadrunoProjection", "algorithm": "LadrunoHHT",
       "analysis": "LadrunoLoadControl"},), ()),
    (({"system": "UmfPack", "integrator": "Newmark", "numberer": "AMD",
       "test": "EnergyIncr", "handler": "Penalty"},), ()),
]
_FORK_CHAIN_IDS = [
    "stock-integrator", "ladruno-integrator", "staged-integrator-case",
    "sms-consistent", "stock-numberer", "ladruno-numberer",
    "numberer-with-runtime-fallback", "stock-test", "ladruno-test",
    "stock-handler", "projection-handler", "contact-handler-case",
    "not-a-chain-attr", "stock-chain",
]


@pytest.mark.parametrize("chains, want", _FORK_CHAIN_ROWS, ids=_FORK_CHAIN_IDS)
def test_value_and_flat_requires_derive_fork_from_every_chain_family(
    chains: tuple, want: tuple,
) -> None:
    """``"fork"`` comes from a fork-only type of any chain family, global
    or staged, any case, and from nothing else: a key that is not the
    family's chain attr (``constraints``, ``algorithm``, ``analysis``) and
    a type with a runtime fallback do not bind the deck (#2430)."""
    assert needs_fork(chains) == (want == ("fork",))
    assert value_requires(recorder_kinds=(), chains=chains,
                          solve_mode="flat") == frozenset(want)
    assert flat_requires((), chains=chains) == want
    assert flat_requires(("fork",), chains=chains) == ("fork",)


def test_value_requires_refuses_an_unknown_mode() -> None:
    with pytest.raises(ValueError, match="solve_mode must be one of"):
        value_requires(recorder_kinds=(), chains=(), solve_mode="ranked")


def test_an_unknown_chain_family_raises() -> None:
    with pytest.raises(ValueError, match="unknown chain family 'algorithm'"):
        is_fork_chain("algorithm", "Newton")
    with pytest.raises(ValueError, match="unknown chain family 'handler'"):
        binding_types(({"handler": "Plain"},), "handler")


def _value_emitter(*, recorder: str = "", system: str = "",
                   staged: bool = False) -> H5Emitter:
    e = H5Emitter()
    e.model(ndm=3, ndf=6)
    e.node(1, 0.0, 0.0, 0.0)
    e.fix(1, 1, 1, 1, 1, 1, 1)
    if staged:
        e.stage_open("s")
    if recorder:
        e.recorder(recorder, "out.bin", "-N", "displacement")
    if system:
        e.system(system)
    if staged:
        e.stage_close()
    e.set_solve_stamp(will_solve=True)
    return e


@pytest.mark.parametrize("staged", [False, True], ids=["global", "staged"])
@pytest.mark.parametrize("recorder, system, want", [
    ("", "", ()),
    ("Node", "UmfPack", ()),
    ("mpco", "", ("mpco",)),
    ("", "Mumps", ("mpi",)),
    ("mpco", "Mumps", ("mpco", "mpi")),
], ids=["none", "plain", "mpco", "mumps", "both"])
def test_writer_derives_the_value_tokens_and_the_reader_returns_them(
    tmp_path: Path, staged: bool, recorder: str, system: str, want: tuple,
) -> None:
    """The stamp writer names ``"mpco"`` for a ``recorder mpco`` and
    ``"mpi"`` for a Mumps system, in a stage as globally; the archive
    reads the same tokens back (a bare staged emitter cannot write: the
    bridge hands it the stage records, so a staged archive's tokens are
    read back by the corpus rows' tests)."""
    e = _value_emitter(recorder=recorder, system=system, staged=staged)
    stamp = e.solve_stamp()
    assert stamp is not None and stamp.requires == want
    if staged:
        return
    out = tmp_path / "m.h5"
    e.write(str(out))
    with h5_reader.open(str(out)) as m:
        assert m.solve_stamp() == stamp


def test_value_tokens_join_the_verb_tokens_sorted() -> None:
    e = H5Emitter()
    e.model(ndm=3, ndf=6)
    e.node(1, 0.0, 0.0, 0.0)
    e.contact_surface(1, 1.0)  # a VERBS row that requires the fork
    e.recorder("mpco", "out.mpco", "-N", "displacement")
    e.set_solve_stamp(will_solve=False)
    assert e.solve_stamp() == SolveStamp(False, (), ("fork", "mpco"))


def test_a_reader_accepts_an_unknown_token(tmp_path: Path) -> None:
    """A token this bridge does not know reads back as written (a newer
    writer may add one); only a solving target refuses it."""
    out = _write(tmp_path / "m.h5", (True, ()))
    _tamper(out, requires=["fork", "mpco", "mpi", "zz_future"])
    with h5_reader.open(str(out)) as m:
        stamp = m.solve_stamp()
    assert stamp is not None
    assert stamp.requires == ("fork", "mpco", "mpi", "zz_future")
    with pytest.raises(BridgeError, match="'zz_future'.*newer bridge"):
        refuse_live_requires(stamp, _backend("fork"))


def test_an_older_archive_keeps_its_requires_on_read(tmp_path: Path) -> None:
    """Reload seam: a file below 2.33.0 never named the value tokens, and
    the reader does not add them; its stamp keeps the meaning it was
    written with. A rewrite (``to_h5``) writes today's tokens."""
    ops = _frame_bridge(analysis=True)
    ops.recorder.MPCO(file="run.mpco", nodal_responses=("displacement",))
    out = tmp_path / "m.h5"
    ops.h5(str(out))
    fresh = OpenSeesModel.from_h5(out).solve_stamp
    assert fresh is not None and fresh.requires == ("mpco",)
    _tamper(out, requires=[])
    with h5py.File(out, "r+") as f:
        f["meta"].attrs["opensees_schema_version"] = OPENSEES_PRIOR_MINOR
    model = OpenSeesModel.from_h5(out)
    assert model.solve_stamp is not None and model.solve_stamp.requires == ()
    again = tmp_path / "again.h5"
    model.to_h5(str(again))
    rewritten = OpenSeesModel.from_h5(again).solve_stamp
    assert rewritten is not None and rewritten.requires == ("mpco",)


def test_a_partitioned_bridge_archive_requires_mpi(tmp_path: Path) -> None:
    out = tmp_path / "p.h5"
    _up_column_bridge(partitions=2, system="UmfPack").h5(str(out))
    stamp = OpenSeesModel.from_h5(out).solve_stamp
    assert stamp is not None and stamp.solve_mode == "partitioned"
    assert stamp.requires == ("mpi",)


@pytest.mark.parametrize("requires, kind, missing", [
    (("mpco",), "fork", ()),
    (("mpco",), "stock", ("mpco",)),
    (("mpi",), "fork", ("mpi",)),
    (("mpi",), "stock", ("mpi",)),
    (("fork", "mpco", "mpi"), "fork", ("mpi",)),
    (("fork", "mpco", "mpi"), "stock", ("fork", "mpco", "mpi")),
], ids=["mpco-fork", "mpco-stock", "mpi-fork", "mpi-stock", "all-fork",
        "all-stock"])
def test_build_live_refuses_per_token(
    requires: tuple, kind: str, missing: tuple,
) -> None:
    assert unmet_requires(requires, kind) == missing
    stamp = SolveStamp(True, requires=requires)
    if not missing:
        refuse_live_requires(stamp, _backend(kind))
        return
    pattern = "require " + re.escape(", ".join(repr(t) for t in missing))
    with pytest.raises(BridgeError, match=pattern) as info:
        refuse_live_requires(stamp, _backend(kind))
    if "mpi" in missing:
        assert "multi-rank MPI run" in str(info.value)


@pytest.mark.parametrize("mpco, changes", [(True, True), (False, False)],
                         ids=["mpco-model", "plain-model"])
def test_the_value_tokens_change_model_hash_only_where_they_appear(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mpco: bool, changes: bool,
) -> None:
    """``@requires`` folds into ``model_hash``, so at 2.33.0 re-emitting a
    model with an MPCO recorder (likewise a Mumps system or partitions)
    stores a different ``model_hash`` than the 2.32 writer did, which
    named no value token; a model without one hashes the same. The 2.32
    writer is this writer with the value tokens switched off."""
    import apeGmsh.opensees.emitter.h5 as h5_mod

    def emit(name: str) -> "str | None":
        ops = _frame_bridge(analysis=True)
        if mpco:
            ops.recorder.MPCO(file="run.mpco", nodal_responses=("displacement",))
        out = tmp_path / name
        ops.h5(str(out))
        with h5py.File(out, "r") as f:
            return read_stored_lineage(f["meta"])[1]

    today = emit("today.h5")
    monkeypatch.setattr(h5_mod, "value_requires", lambda **_kw: frozenset())
    before = emit("before.h5")
    assert today is not None and before is not None
    assert (today != before) is changes


# -- F1: every LinearSystem member pins its token (#2372 review) ------------

#: The ``requires`` a flat solving frame stamps with each ``system`` of the
#: bridge's LinearSystem family (``analysis/system.py``), audited on stock
#: openseespywin 3.7.1.2 and the fork 79e06 (one-process truss solve, #2372
#: F1, repeated in #2429): ``Pardiso`` refuses on stock and solves on the
#: fork, so it needs the fork (#2393); ``Mumps`` and ``ParallelProfileSPD``
#: abort on both builds ("unknown system type"), so they need an MPI run;
#: ``MPIDiagonal`` falls back to the serial diagonal solver on both, so it
#: needs nothing; every other member solves on both. Every member is
#: listed, so a new one fails until it is classified here, and the live
#: net (``test_roundtrip_oracle_live.py``) runs each member's deck on the
#: bound build against this table.
_SYSTEM_TOKENS: dict[str, tuple[str, ...]] = {
    "BandGeneral": (), "BandSPD": (), "ProfileSPD": (), "SProfileSPD": (),
    "UmfPack": (), "Pardiso": ("fork",), "Mumps": ("mpi",),
    "SparseGeneral": (),
    "SparseSYM": (), "FullGeneral": (), "Diagonal": (), "MPIDiagonal": (),
    "ParallelProfileSPD": ("mpi",),
}


def test_the_system_token_table_lists_the_family() -> None:
    from apeGmsh.opensees.analysis import system as system_mod

    assert set(_SYSTEM_TOKENS) == set(system_mod.__all__)


def _system_frame(name: str, *, staged: bool) -> apeSees:
    from tests.opensees.h5.test_h5_decls import _chain

    ops = _frame_bridge(analysis=False)
    system = getattr(ops.system, name)()
    if staged:
        with ops.stage(name="solve") as s:
            s.analysis(**{**_chain(ops), "system": system})
            s.run(n_increments=1)
    else:
        ops.analysis.Static()
    return ops


@pytest.mark.parametrize("staged", [False, True], ids=["global", "staged"])
@pytest.mark.parametrize("name", sorted(_SYSTEM_TOKENS))
def test_each_system_pins_its_token(
    tmp_path: Path, name: str, staged: bool,
) -> None:
    """A flat archive whose chain declares ``system <name>``, globally or in
    a stage, stamps the table's tokens, and the flat replay needs the
    same (:meth:`OpenSeesModel.replay_requires`)."""
    out = tmp_path / "m.h5"
    _system_frame(name, staged=staged).h5(str(out))
    model = OpenSeesModel.from_h5(out)
    assert model.solve_stamp is not None and model.solve_stamp.solve_mode == "flat"
    assert model.solve_stamp.requires == _SYSTEM_TOKENS[name]
    assert model.replay_requires() == _SYSTEM_TOKENS[name]
    assert is_mpi_system(name) == ("mpi" in _SYSTEM_TOKENS[name])
    assert is_fork_chain("system", name) == ("fork" in _SYSTEM_TOKENS[name])


# -- F2: a flat replay re-derives its own "mpi" (T ruling (a), #2372) --------


@pytest.mark.parametrize("requires, systems, want", [
    (("mpi",), (), ()),
    (("mpi",), ("UmfPack",), ()),
    (("mpi",), ("MPIDiagonal",), ()),
    (("mpi",), ("Mumps",), ("mpi",)),
    (("mpi",), ("UmfPack", "ParallelProfileSPD"), ("mpi",)),
    (("fork", "mpco", "mpi"), ("BandGeneral",), ("fork", "mpco")),
    (("fork",), ("Mumps",), ("fork",)),
    ((), ("Mumps",), ()),
    ((), ("Pardiso",), ("fork",)),
    (("mpi",), ("UmfPack", "pardiso"), ("fork",)),
    (("fork",), ("Pardiso",), ("fork",)),
    (("mpco", "mpi"), ("Pardiso", "Mumps"), ("fork", "mpco", "mpi")),
], ids=["mode-only", "serial", "mpidiagonal", "mumps", "parallel-staged",
        "keeps-others", "never-adds-mpi", "pre-2.33-keeps-meaning",
        "pardiso-adds-fork", "pardiso-staged-drops-mode-mpi",
        "pardiso-already-stamped", "every-token-sorted"])
def test_flat_requires_closed_form(
    requires: tuple, systems: tuple, want: tuple,
) -> None:
    assert flat_requires(requires, chains=_systems(systems)) == want


class _FakeLive:
    constructed: list[object] = []

    def __init__(self, *, wipe: bool = True) -> None:
        type(self).constructed.append(self)
        raise _Reached


class _Reached(Exception):
    """The live emitter was constructed: no refusal stopped the build."""


def _partitions_bridge_archive(tmp_path: Path) -> Path:
    from tests.opensees.h5.test_h5_partitions_roundtrip import _build_bridge

    out = tmp_path / "p.h5"
    _build_bridge().h5(str(out))
    return out


@pytest.mark.parametrize("kind", ["stock", "fork"])
def test_build_live_of_a_partitioned_archive_without_mpi_system_proceeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str,
) -> None:
    """``"mpi"`` stays on the stamp (true for the bridge's rank-gated deck),
    but the flat live replay declares no MPI system, so ``build('live')``
    goes on to the live emitter exactly as on main. On 58a9252cb it
    refused with "require 'mpi'"."""
    import apeGmsh.opensees.emitter.live as live_mod

    model = OpenSeesModel.from_h5(_partitions_bridge_archive(tmp_path))
    assert model.solve_stamp is not None
    assert model.solve_stamp.solve_mode == "partitioned"
    assert "mpi" in model.solve_stamp.requires
    assert "mpi" not in model.replay_requires()
    _FakeLive.constructed = []
    monkeypatch.setattr(live_mod, "LiveOpsEmitter", _FakeLive)
    monkeypatch.setattr(live_mod, "get_backend_info", lambda: _backend(kind))
    with pytest.raises(_Reached):
        model.build("live")
    assert len(_FakeLive.constructed) == 1


@pytest.mark.live
def test_build_live_of_a_partitioned_archive_runs(tmp_path: Path) -> None:
    """The same archive, built into the real in-process domain: it builds
    (the flat degrade), as it does on main."""
    pytest.importorskip("openseespy")
    model = OpenSeesModel.from_h5(_partitions_bridge_archive(tmp_path))
    model.build("live")


def test_build_live_names_the_mpi_system_of_a_flat_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A flat replay that declares ``ParallelProfileSPD`` refuses, naming
    the system and pointing at a serial one, not at mpiexec."""
    import apeGmsh.opensees.emitter.live as live_mod

    out = tmp_path / "m.h5"
    _system_frame("ParallelProfileSPD", staged=False).h5(str(out))
    model = OpenSeesModel.from_h5(out)
    monkeypatch.setattr(live_mod, "LiveOpsEmitter", _FakeLive)
    monkeypatch.setattr(live_mod, "get_backend_info", lambda: _backend("fork"))
    with pytest.raises(BridgeError, match="require 'mpi'") as info:
        model.build("live")
    msg = str(info.value)
    assert "'ParallelProfileSPD'" in msg and "serial system" in msg
    assert "mpiexec" not in msg


@pytest.mark.parametrize("prefix", [False, True], ids=["today", "pre-2393"])
@pytest.mark.parametrize("kind", ["stock", "fork"])
def test_build_live_of_a_pardiso_archive_needs_the_fork(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, prefix: bool,
) -> None:
    """``system Pardiso`` refuses on stock (#2393), so ``build('live')`` of
    its archive refuses a stock backend before the live emitter, naming
    ``'fork'``, and goes on to it on the fork. ``pre-2393`` is the archive
    an earlier bridge wrote, with ``requires=()``: the flat replay derives
    ``"fork"`` from the stored system (:func:`flat_requires`), so it fails
    closed too."""
    import apeGmsh.opensees.emitter.live as live_mod

    out = tmp_path / "m.h5"
    _system_frame("Pardiso", staged=False).h5(str(out))
    if prefix:
        _tamper(out, requires=[])
    model = OpenSeesModel.from_h5(out)
    assert model.solve_stamp is not None
    assert model.solve_stamp.requires == (() if prefix else ("fork",))
    assert model.replay_requires() == ("fork",)
    _FakeLive.constructed = []
    monkeypatch.setattr(live_mod, "LiveOpsEmitter", _FakeLive)
    monkeypatch.setattr(live_mod, "get_backend_info", lambda: _backend(kind))
    if kind == "stock":
        with pytest.raises(BridgeError, match="require 'fork'.*stock build"):
            model.build("live")
        assert _FakeLive.constructed == []
    else:
        with pytest.raises(_Reached):
            model.build("live")
        assert len(_FakeLive.constructed) == 1


# -- #2430: every fork-only chain command stamps "fork" -----------------------

#: How each member of the analysis-chain families the bridge ships is
#: declared in a solving frame, by row id: the class name, plus
#: ``[consistent]`` for the SMS integrators' consistent token. The
#: ``integrator`` rows that need ``Transient`` are in :data:`_TRANSIENT`.
_CHAIN_MEMBERS: "dict[str, dict[str, Any]]" = {
    "integrator": {
        "LoadControl": lambda o: o.integrator.LoadControl(dlam=0.1),
        "DisplacementControl": lambda o: o.integrator.DisplacementControl(
            node=2, dof=1, dU=1e-4),
        "ArcLength": lambda o: o.integrator.ArcLength(s=0.1, alpha=1.0),
        "Newmark": lambda o: o.integrator.Newmark(gamma=0.5, beta=0.25),
        "HHT": lambda o: o.integrator.HHT(alpha=0.9),
        "CentralDifference": lambda o: o.integrator.CentralDifference(),
        "ExplicitDifference": lambda o: o.integrator.ExplicitDifference(),
        "ExplicitBathe": lambda o: o.integrator.ExplicitBathe(),
        "ExplicitBatheLNVD": lambda o: o.integrator.ExplicitBatheLNVD(),
        "CentralDifferenceLadruno":
            lambda o: o.integrator.CentralDifferenceLadruno(),
        "LadrunoArcLength":
            lambda o: o.integrator.LadrunoArcLength(s=0.1, alpha=1.0),
        "LadrunoDynamicRelaxation":
            lambda o: o.integrator.LadrunoDynamicRelaxation(),
        "LadrunoIndirectControl": lambda o: o.integrator.LadrunoIndirectControl(
            incr=1e-4, controls=((2, 1, 1.0),)),
        "LadrunoLoadControl":
            lambda o: o.integrator.LadrunoLoadControl(dlam=0.1),
        "LadrunoHHT": lambda o: o.integrator.LadrunoHHT(alpha=0.9),
        "LadrunoGeneralizedAlpha": lambda o: o.integrator.LadrunoGeneralizedAlpha(
            alpha_m=1.0, alpha_f=0.8),
        "CentralDifferenceSMS":
            lambda o: o.integrator.CentralDifferenceSMS(dt_target=0.01),
        "CentralDifferenceSMS[consistent]": lambda o: (
            o.integrator.CentralDifferenceSMS(dt_target=0.01, consistent=True)),
        "ExplicitBatheSMS":
            lambda o: o.integrator.ExplicitBatheSMS(dt_target=0.01),
        "ExplicitBatheSMS[consistent]": lambda o: (
            o.integrator.ExplicitBatheSMS(dt_target=0.01, consistent=True)),
        "ExplicitBatheLNVDSMS":
            lambda o: o.integrator.ExplicitBatheLNVDSMS(dt_target=0.01),
        "ExplicitBatheLNVDSMS[consistent]": lambda o: (
            o.integrator.ExplicitBatheLNVDSMS(dt_target=0.01, consistent=True)),
    },
    "numberer": {
        "Plain": lambda o: o.numberer.Plain(),
        "RCM": lambda o: o.numberer.RCM(),
        "AMD": lambda o: o.numberer.AMD(),
        "ParallelPlain": lambda o: o.numberer.ParallelPlain(),
        "ParallelRCM": lambda o: o.numberer.ParallelRCM(),
        "LadrunoParallelRCM": lambda o: o.numberer.LadrunoParallelRCM(),
    },
    "test": {
        "NormDispIncr": lambda o: o.test.NormDispIncr(tol=1e-6, max_iter=10),
        "NormUnbalance": lambda o: o.test.NormUnbalance(tol=1e-6, max_iter=10),
        "EnergyIncr": lambda o: o.test.EnergyIncr(tol=1e-6, max_iter=10),
        "FixedNumIter": lambda o: o.test.FixedNumIter(max_iter=10),
        "RelativeNormDispIncr":
            lambda o: o.test.RelativeNormDispIncr(tol=1e-6, max_iter=10),
        "NormDispAndUnbalance": lambda o: o.test.NormDispAndUnbalance(
            tol_disp=1e-6, tol_unbalance=1e-3, max_iter=10),
        "LadrunoStabilizedUnbalance":
            lambda o: o.test.LadrunoStabilizedUnbalance(tol=1e-6, max_iter=10),
    },
    "constraints": {
        "Plain": lambda o: o.constraints.Plain(),
        "Penalty": lambda o: o.constraints.Penalty(alpha_sp=1e12, alpha_mp=1e12),
        "Transformation": lambda o: o.constraints.Transformation(),
        "Lagrange": lambda o: o.constraints.Lagrange(),
        "Auto": lambda o: o.constraints.Auto(),
        "LadrunoProjection": lambda o: o.constraints.LadrunoProjection(),
        "LadrunoContact": lambda o: o.constraints.LadrunoContact(),
    },
}
#: The integrator rows a ``Transient`` analysis drives.
_TRANSIENT = frozenset({
    "Newmark", "HHT", "CentralDifference", "ExplicitDifference",
    "ExplicitBathe", "ExplicitBatheLNVD", "CentralDifferenceLadruno",
    "LadrunoDynamicRelaxation", "LadrunoHHT", "LadrunoGeneralizedAlpha",
    "CentralDifferenceSMS", "CentralDifferenceSMS[consistent]",
    "ExplicitBatheSMS", "ExplicitBatheSMS[consistent]",
    "ExplicitBatheLNVDSMS", "ExplicitBatheLNVDSMS[consistent]",
})
_FORK = ("fork",)
#: The ``requires`` a flat solving frame stamps with each chain member,
#: audited on stock openseespywin 3.7.1.2 and the fork 79e06 (#2430): stock
#: refuses ``LadrunoParallelRCM``, ``LadrunoStabilizedUnbalance`` and
#: ``LadrunoProjection``, and accepts every fork-only integrator with
#: ``WARNING unknown integrator type`` to solve with its default one, so
#: each needs the fork. Every member is listed (with ``_SYSTEM_TOKENS``, the
#: ``system`` family), so a new one fails until it is classified here, and
#: the live net runs each member's deck on the bound build against this
#: table.
_CHAIN_TOKENS: "dict[str, dict[str, tuple[str, ...]]]" = {
    "integrator": {
        "LoadControl": (), "DisplacementControl": (), "ArcLength": (),
        "Newmark": (), "HHT": (), "CentralDifference": (),
        "ExplicitDifference": (), "ExplicitBathe": _FORK,
        "ExplicitBatheLNVD": _FORK, "CentralDifferenceLadruno": _FORK,
        "LadrunoArcLength": _FORK, "LadrunoDynamicRelaxation": _FORK,
        "LadrunoIndirectControl": _FORK, "LadrunoLoadControl": _FORK,
        "LadrunoHHT": _FORK, "LadrunoGeneralizedAlpha": _FORK,
        "CentralDifferenceSMS": _FORK,
        "CentralDifferenceSMS[consistent]": _FORK,
        "ExplicitBatheSMS": _FORK, "ExplicitBatheSMS[consistent]": _FORK,
        "ExplicitBatheLNVDSMS": _FORK,
        "ExplicitBatheLNVDSMS[consistent]": _FORK,
    },
    "numberer": {
        "Plain": (), "RCM": (), "AMD": (), "ParallelPlain": (),
        "ParallelRCM": (), "LadrunoParallelRCM": _FORK,
    },
    "test": {
        "NormDispIncr": (), "NormUnbalance": (), "EnergyIncr": (),
        "FixedNumIter": (), "RelativeNormDispIncr": (),
        "NormDispAndUnbalance": (), "LadrunoStabilizedUnbalance": _FORK,
    },
    "constraints": {
        "Plain": (), "Penalty": (), "Transformation": (), "Lagrange": (),
        "Auto": (), "LadrunoProjection": _FORK, "LadrunoContact": _FORK,
    },
}
_CHAIN_ROWS = [(fam, row) for fam in sorted(_CHAIN_TOKENS)
               for row in _CHAIN_TOKENS[fam]]
_CHAIN_IDS = [f"{fam}-{row}" for fam, row in _CHAIN_ROWS]


def test_the_chain_token_tables_list_every_family_member() -> None:
    from apeGmsh.opensees.analysis import (
        constraint_handler,
        integrator,
        numberer,
        test,
    )

    modules = {"constraints": constraint_handler, "integrator": integrator,
               "numberer": numberer, "test": test}
    assert set(_CHAIN_TOKENS) == set(_CHAIN_MEMBERS) == set(modules)
    assert set(_CHAIN_TOKENS) | {"system"} == set(FORK_CHAIN) == set(CHAIN_ATTRS)
    for fam, mod in modules.items():
        assert set(_CHAIN_TOKENS[fam]) == set(_CHAIN_MEMBERS[fam])
        assert {r.split("[")[0] for r in _CHAIN_TOKENS[fam]} == set(mod.__all__)
    assert _TRANSIENT <= set(_CHAIN_TOKENS["integrator"])


def _chain_member(ops: apeSees, family: str, row: str) -> Any:
    """The ``row`` member of ``family``, declared on ``ops``; ``system``
    members by class name (``_SYSTEM_TOKENS``)."""
    if family == "system":
        return getattr(ops.system, row)()
    return _CHAIN_MEMBERS[family][row](ops)


def _chain_frame(family: str, row: str, *, staged: bool) -> apeSees:
    """A solving frame whose full chain declares the ``row`` member of
    ``family`` and a stock default for every other verb: a lumped mass and
    a nodal load at the free node, so every static and transient member has
    something to solve; ``staged`` puts the chain in a one-increment
    stage."""
    ops = _frame_bridge(analysis=False)
    ops.mass(nodes=[2], values=(1.0,) * 6)
    force = (1e-3, 0.0, 0.0, 0.0, 0.0, 0.0)
    transient = family == "integrator" and row in _TRANSIENT
    defaults: "dict[str, Any]" = {
        "test": lambda: ops.test.NormDispIncr(tol=1e-4, max_iter=50),
        "algorithm": lambda: (
            ops.algorithm.Linear() if row == "LadrunoDynamicRelaxation"
            else ops.algorithm.Newton()),
        "integrator": lambda: ops.integrator.LoadControl(dlam=0.1),
        "constraints": lambda: ops.constraints.Plain(),
        "numberer": lambda: ops.numberer.RCM(),
        "system": lambda: ops.system.UmfPack(),
        "analysis": lambda: (
            ops.analysis.Transient() if transient else ops.analysis.Static()),
    }
    chain = {verb: (_chain_member(ops, family, row) if verb == family
                    else make()) for verb, make in defaults.items()}
    if staged:
        with ops.stage(name="solve") as s:
            with s.pattern(series=ops.timeSeries.Linear()) as p:
                p.load(node=2, forces=force)
            s.analysis(**chain)
            s.run(n_increments=1, dt=0.01 if transient else None)
        return ops
    with ops.pattern.Plain(series=ops.timeSeries.Linear()) as p:
        p.load(node=2, forces=force)
    return ops


@pytest.mark.parametrize("staged", [False, True], ids=["global", "staged"])
@pytest.mark.parametrize("family, row", _CHAIN_ROWS, ids=_CHAIN_IDS)
def test_each_chain_member_pins_its_token(
    tmp_path: Path, family: str, row: str, staged: bool,
) -> None:
    """A flat archive whose chain declares the member, globally or in a
    stage, stamps the table's tokens, the flat replay needs the same, and
    :func:`is_fork_chain` agrees on the type the archive stores (#2430)."""
    out = tmp_path / "m.h5"
    _chain_frame(family, row, staged=staged).h5(str(out))
    model = OpenSeesModel.from_h5(out)
    want = _CHAIN_TOKENS[family][row]
    assert model.solve_stamp is not None and model.solve_stamp.solve_mode == "flat"
    assert model.solve_stamp.requires == want
    assert model.replay_requires() == want
    if staged:
        return
    stored = model.analysis().get(CHAIN_ATTRS[family])
    assert isinstance(stored, str)
    assert is_fork_chain(family, stored) == (want == _FORK)


def test_fork_chain_is_exactly_the_bridges_fork_only_types(tmp_path: Path) -> None:
    """Each :data:`FORK_CHAIN` family holds exactly the casefolded types the
    bridge's fork-only members emit, the SMS consistent tokens included:
    nothing stock, nothing the bridge cannot emit."""
    emitted: dict[str, set[str]] = {fam: set() for fam in _CHAIN_TOKENS}
    for fam, row in _CHAIN_ROWS:
        if _CHAIN_TOKENS[fam][row] != _FORK:
            continue
        out = tmp_path / f"{fam}-{row}.h5"
        _chain_frame(fam, row, staged=False).h5(str(out))
        emitted[fam].add(str(OpenSeesModel.from_h5(out).analysis()[
            CHAIN_ATTRS[fam]]).casefold())
    emitted["system"] = {n.casefold() for n, t in _SYSTEM_TOKENS.items()
                         if "fork" in t}
    assert emitted == {fam: set(types) for fam, types in FORK_CHAIN.items()}


def test_the_live_fork_integrator_inventory_is_fork_chain_by_member() -> None:
    """The live emitter's ``_FORK_ONLY_INTEGRATORS`` (the bridge class
    names the capability map and the warrant rows read) is exactly the
    fork-only integrator members here; the gate reads ``FORK_CHAIN``, which
    is those names casefolded plus the SMS members' consistent tokens."""
    from apeGmsh.opensees.emitter import live

    members = {r for r, t in _CHAIN_TOKENS["integrator"].items()
               if t == _FORK and "[" not in r}
    assert set(live._FORK_ONLY_INTEGRATORS) == members
    consistent = {r.split("[")[0].casefold() + "consistent"
                  for r in _CHAIN_TOKENS["integrator"] if "[consistent]" in r}
    assert {m.casefold() for m in members} | consistent == FORK_CHAIN["integrator"]


class _StockOps:
    """A stock openseespy stand-in for in-process ``apeSees.analyze``: it
    has no ``ladrunoBuild`` (nor any other fork command), answers every
    other command with 0 and records each call."""

    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []

    def __getattr__(self, name: str) -> Any:
        if name.startswith(("_", "ladruno")) or name in (
                "criticalTimeStep", "version"):
            raise AttributeError(name)

        def call(*args: Any) -> int:
            self.calls.append((name, *args))
            return 0
        return call


#: Every fork-only member of the chain families, ``system Pardiso`` too.
_FORK_MEMBER_ROWS = [(f, r) for f, r in _CHAIN_ROWS
                     if _CHAIN_TOKENS[f][r] == _FORK] + [("system", "Pardiso")]


@pytest.mark.parametrize("family, row", _FORK_MEMBER_ROWS,
                         ids=[f"{f}-{r}" for f, r in _FORK_MEMBER_ROWS])
def test_in_process_analyze_on_stock_refuses_each_fork_member(
    monkeypatch: pytest.MonkeyPatch, family: str, row: str,
) -> None:
    """In-process ``apeSees.analyze`` on stock refuses every fork-only chain
    member at its own command, before stock sees it and before any analysis
    step: an integrator stock would accept with a warning (the
    ``...Consistent`` SMS tokens among them, #2430) never reaches the domain,
    so ``analyze`` cannot return 0 with the default integrator's answer."""
    import apeGmsh.opensees.emitter.live as live_mod

    stock = _StockOps()
    monkeypatch.setattr(live_mod, "_get_ops", lambda: stock)
    ops = _chain_frame(family, row, staged=False)
    transient = family == "integrator" and row in _TRANSIENT
    with pytest.raises(RuntimeError, match="requires the Ladruno fork|fork-only"):
        ops.analyze(steps=1, dt=0.01 if transient else None)
    verbs = [c[0] for c in stock.calls]
    assert "analyze" not in verbs and "analysis" not in verbs
    verb = "constraints" if family == "constraints" else family
    assert not any(c[0] == verb and str(c[1]).casefold().startswith(
        row.split("[")[0].casefold()) for c in stock.calls), stock.calls


def test_in_process_analyze_on_stock_runs_a_stock_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The control: the same frame with a stock chain reaches ``analyze``."""
    import apeGmsh.opensees.emitter.live as live_mod

    stock = _StockOps()
    monkeypatch.setattr(live_mod, "_get_ops", lambda: stock)
    assert _chain_frame("integrator", "LoadControl", staged=False).analyze(
        steps=1) == 0
    assert ("integrator", "LoadControl", 0.1) in stock.calls
    assert ("analyze", 1) in stock.calls


_FORK_REPRESENTATIVES = [
    ("integrator", "LadrunoLoadControl"), ("integrator", "ExplicitBathe"),
    ("numberer", "LadrunoParallelRCM"),
    ("test", "LadrunoStabilizedUnbalance"),
    ("constraints", "LadrunoProjection"),
]


@pytest.mark.parametrize("archive", ["today", "pre-2430", "unstamped"])
@pytest.mark.parametrize("kind", ["stock", "fork"])
@pytest.mark.parametrize("family, row", _FORK_REPRESENTATIVES,
                         ids=[f"{f}-{r}" for f, r in _FORK_REPRESENTATIVES])
def test_build_live_of_a_fork_chain_archive_needs_the_fork(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    family: str, row: str, kind: str, archive: str,
) -> None:
    """``build('live')`` of an archive whose chain declares a fork-only
    member refuses a stock backend before the live emitter, naming
    ``'fork'``, and goes on to it on the fork. ``pre-2430`` is the archive
    an earlier bridge wrote, with ``requires=()``; ``unstamped`` carries no
    stamp at all (below 2.24.0). The flat replay derives ``"fork"`` from
    the stored chain (:func:`flat_requires`), so both fail closed too."""
    import apeGmsh.opensees.emitter.live as live_mod

    out = tmp_path / "m.h5"
    _chain_frame(family, row, staged=False).h5(str(out))
    if archive == "pre-2430":
        _tamper(out, requires=[])
    elif archive == "unstamped":
        _tamper(out, **{a: None for a in _STAMP_ATTRS})
    model = OpenSeesModel.from_h5(out)
    if archive == "unstamped":
        assert model.solve_stamp is None
    else:
        assert model.solve_stamp is not None
        assert model.solve_stamp.requires == (
            () if archive == "pre-2430" else _FORK)
    assert model.replay_requires() == _FORK
    _FakeLive.constructed = []
    monkeypatch.setattr(live_mod, "LiveOpsEmitter", _FakeLive)
    monkeypatch.setattr(live_mod, "get_backend_info", lambda: _backend(kind))
    if kind == "stock":
        with pytest.raises(BridgeError, match="require 'fork'.*stock build"):
            model.build("live")
        assert _FakeLive.constructed == []
    else:
        with pytest.raises(_Reached):
            model.build("live")
        assert len(_FakeLive.constructed) == 1


#: The five ``/opensees`` attributes a solve stamp is written as.
_STAMP_ATTRS = ("will_solve", "solve_refusals", "requires", "solve_mode",
                "solve_refusals_flat")


@pytest.mark.parametrize("name, want", [("Pardiso", _FORK), ("UmfPack", ())])
def test_an_unstamped_archive_derives_fork_from_its_chain(
    tmp_path: Path, name: str, want: tuple,
) -> None:
    """An archive with no solve stamp (below 2.24.0) still names the fork
    its stored ``system Pardiso`` needs (#2432 review); a stock system needs
    nothing."""
    out = tmp_path / "m.h5"
    _system_frame(name, staged=False).h5(str(out))
    _tamper(out, **{a: None for a in _STAMP_ATTRS})
    model = OpenSeesModel.from_h5(out)
    assert model.solve_stamp is None
    assert model.replay_requires() == want


def test_binding_systems_skip_a_runtime_fallback() -> None:
    """The ADR 0027 auto-emitted ``Mumps`` carries an ``UmfPack`` fallback,
    so it runs in one process and binds the deck to no MPI run."""
    chains = (
        {"system": "Mumps", "system_runtime_fallback": "UmfPack"},
        {"numberer": "RCM"},
        {"system": "ParallelProfileSPD"},
        {"system": "UmfPack"},
    )
    assert binding_systems(chains) == ("ParallelProfileSPD", "UmfPack")
