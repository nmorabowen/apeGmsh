"""A partitioned archive keeps a rank's second equal ``load``, ``eleLoad``,
``sp`` and ``mass`` line (#3231, the pattern side of #2970).

A partitioned emit writes some lines on every rank that holds their node,
and the H5 capture keeps one row of those replicas (ADR 0027 INV-1). Its
dedupe key named the line only, so a second equal line written by the *same*
rank was taken for a replica too, and dropped without a warning: two equal
nodal loads replayed as one. The key now carries the line's occurrence on
its rank (``_rank_occurrence``), as the MP verbs' keys do.

The oracle is the bridge's own flat deck of the same model, plus the counts
the declarations give by hand (two equal loads of 10 are 20). ``eleLoad``
groups elements on one line, so it is counted per element tag, never per
line. ``sp`` is the one of the four verbs the bridge replicates across
ranks, so the replica rule is held on the emitter directly, for ``sp``,
``eleLoad`` and ``mass``.

``load`` has no replica rule. A nodal load comes from its node's primary
rank, but the share of a line load on a rigid end zone comes from its
element's rank, so two ranks can each write an equal load on the joint
their elements share. Both count, and the capture keeps every ``load``.
"""
from __future__ import annotations

import collections
import warnings
from pathlib import Path
from typing import Any, Callable

import h5py
import numpy as np
import pytest

from apeGmsh import apeGmsh
from apeGmsh.opensees import OpenSeesModel, apeSees
from apeGmsh.opensees.emitter._h5_verbs_model import _H5ModelVerbsMixin
from apeGmsh.opensees.emitter.h5 import H5Emitter
from apeGmsh.opensees.emitter.recording import RecordingEmitter
from tests.opensees.h5.test_h5_mp_constraints_replay import (
    _bridge, _fem, _replay)

_FORCE = (10.0, 0.0, 0.0, 0.0, 0.0, 0.0)
_SPLIT = pytest.mark.parametrize(
    "partitioned", [False, True], ids=["flat", "partitioned"])
_SCOPE = pytest.mark.parametrize(
    "staged", [False, True], ids=["global", "stage"])

#: One pattern line per verb, on column B's free top (node 4) or column A's
#: element (1): each is written by one rank, so the partitioned capture
#: keeps the flat deck's line order. Replaying loads fanned over two ranks
#: in rank order is older than this file and not its subject.
_LINES: "dict[str, Callable[[Any], None]]" = {
    "load": lambda p: p.load(node=4, forces=_FORCE),
    "sp": lambda p: p.sp(node=4, dof=1, value=0.01),
    "eleLoad": lambda p: p.beam_uniform(ele=1, wy=-1.5),
}
#: The translational mass values of a node's ``mass(overwrite=True)`` calls.
_ABA = (1.0, 2.0, 1.0)


def _masses(target: Any, values: "tuple[float, ...]" = _ABA,
            nodes: "tuple[int, ...]" = (2,)) -> None:
    """One named ``mass`` per value on ``nodes``, each overwriting the last."""
    for i, m in enumerate(values):
        target.mass(nodes=list(nodes), values=(m, m, m, 0.0, 0.0, 0.0),
                    overwrite=True, name=f"m{i}")


def _model(fill: "Callable[[Any], None] | None" = None, *,
           masses: "Callable[[Any], None] | None" = None,
           partitioned: bool = False, staged: bool = False) -> apeSees:
    """The column pair with ``fill`` run on a Plain pattern and ``masses``
    on the bridge, or both inside one stage, which solves."""
    from tests.opensees.h5.test_h5_stages_writer import _chain

    ops = _bridge(_fem(partitioned=partitioned))
    if not staged:
        if masses is not None:
            masses(ops)
        if fill is not None:
            with ops.pattern.Plain(series=ops.timeSeries.Linear()) as p:
                fill(p)
        return ops
    with ops.stage(name="s0") as st:
        if masses is not None:
            masses(st)
        if fill is not None:
            with st.pattern(series=ops.timeSeries.Linear()) as p:
                fill(p)
        st.analysis(**_chain(ops))
        st.run(n_increments=1)
    return ops


def _twins_bridge(verbs: str = "load", partitioned: bool = False,
                  staged: bool = False) -> apeSees:
    """Every line of the comma-separated ``verbs`` written twice (``mass``:
    the values A, B, A under ``overwrite``). The R1b round-trip oracle's
    repeated-line corpus rows (#3231)."""
    names = verbs.split(",")
    lines = [_LINES[v] for v in names if v != "mass"]

    def fill(p: Any) -> None:
        for line in lines:
            line(p)
            line(p)

    return _model(fill if lines else None,
                  masses=_masses if "mass" in names else None,
                  partitioned=partitioned, staged=staged)


def _end_zone_bridge(partitioned: bool = False,
                     staged: bool = False) -> apeSees:
    """Two 3 m columns, one above the other, under a line load of -10 with
    0.25 m rigid end zones: each puts -2.5 on each of its joints, so the
    middle one takes two equal loads. Partitioned, each column is on its
    own rank and each rank writes one of the two (round-trip oracle row)."""
    from tests.opensees.h5.test_h5_stages_writer import _chain

    with apeGmsh(model_name="end_zones", verbose=False) as g:
        pts = [g.model.geometry.add_point(0.0, 0.0, z) for z in (0, 3, 6)]
        with g.loads.case("sw"):
            for i, pg in enumerate(("C1", "C2")):
                g.physical.add_curve(
                    [g.model.geometry.add_line(pts[i], pts[i + 1])], name=pg)
                g.loads.line(pg, magnitude=-10.0, direction=(0, 0, 1),
                             target_form="element")
        g.physical.add_point([pts[0]], name="Base")
        g.mesh.sizing.set_global_size(100.0)
        g.mesh.generation.generate(1)
        if partitioned:
            g.mesh.partitioning.partition(2)
        fem = g.mesh.queries.get_fem_data(dim=1)
    ops = apeSees(fem)
    ops.model(ndm=3, ndf=6)
    for pg in ("C1", "C2"):
        ops.element.elasticBeamColumn(
            pg=pg, transf=ops.geomTransf.Linear(
                vecxz=(1.0, 0.0, 0.0),
                jnt_offset=((0.0, 0.0, 0.25), (0.0, 0.0, -0.25))),
            A=0.01, E=200e9, Iz=1e-4, Iy=1e-4, G=80e9, J=1e-4)
    ops.fix(pg="Base", dofs=(1,) * 6)
    series = ops.timeSeries.Linear()
    if not staged:
        with ops.pattern.Plain(series=series) as p:
            p.from_model("sw")
        return ops
    with ops.stage(name="s0") as st:
        with st.pattern(series=series) as p:
            p.from_model("sw")
        st.analysis(**_chain(ops))
        st.run(n_increments=1)
    return ops


def _archive(ops: apeSees, tmp_path: Path) -> "tuple[str, Path]":
    """The bridge's flat Tcl deck and the archive of the same model."""
    tmp_path.mkdir(exist_ok=True)
    with warnings.catch_warnings():
        # The auto-emitted partition chain advisories.
        warnings.simplefilter("ignore")
        deck, path = tmp_path / "bridge.tcl", tmp_path / "model.h5"
        ops.tcl(str(deck), flat=True, progress=False)
        ops.h5(str(path))
    return deck.read_text(encoding="utf-8"), path


def _lines(deck: str, verb: str) -> "list[tuple[str, ...]]":
    """The argument tuples of a Tcl deck's ``verb`` lines, in deck order;
    an ``eleLoad`` over n elements counts as n lines of one element."""
    out: "list[tuple[str, ...]]" = []
    for ln in deck.splitlines():
        tok = ln.split()
        if tok[:1] != [verb]:
            continue
        if verb != "eleLoad":
            out.append(tuple(tok[1:]))
            continue
        assert tok[1] == "-ele", ln
        end = tok.index("-type")
        out.extend((e, *tok[end:]) for e in tok[2:end])
    return out


# ---------------------------------------------------------------------------
# The bridge: a repeated line survives the archive
# ---------------------------------------------------------------------------


@_SCOPE
@_SPLIT
@pytest.mark.parametrize("verb", ["load", "sp", "eleLoad", "mass"])
def test_a_repeated_line_replays(verb, partitioned, staged, tmp_path):
    fwd, path = _archive(_twins_bridge(verb, partitioned, staged), tmp_path)
    want = 3 if verb == "mass" else 2
    assert len(_lines(fwd, verb)) == want
    rep = _replay(path)
    assert len(_lines(rep, verb)) == want
    assert rep == fwd


@_SCOPE
@pytest.mark.parametrize("copies", [1, 2], ids=["once", "twice"])
def test_an_sp_on_a_node_two_ranks_hold(copies, staged, tmp_path):
    # Both ranks list node 3 and write each of its sp lines: one row per
    # line the user wrote, not one per rank and not one per pair.
    def fill(p: Any) -> None:
        for _ in range(copies):
            p.sp(node=3, dof=1, value=0.01)

    ops = _model(fill, partitioned=True, staged=staged)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        split = tmp_path / "split.tcl"
        ops.tcl(str(split), progress=False)
    text = "".join(f.read_text(encoding="utf-8")
                   for f in sorted(tmp_path.rglob("*.tcl")))
    assert len(_lines(text, "sp")) == 2 * copies  # one per rank and copy
    fwd, path = _archive(ops, tmp_path / "a")
    assert len(_lines(fwd, "sp")) == copies
    assert _replay(path) == fwd


@_SCOPE
@pytest.mark.parametrize("verb", ["load", "sp", "eleLoad"])
def test_a_repeated_line_over_both_ranks(verb, staged, tmp_path):
    # The physical-group form fans over both ranks. The replay writes the
    # ranks' lines in rank order, so the lines are compared as a multiset.
    twice: "dict[str, Callable[[Any], None]]" = {
        "load": lambda p: p.load(pg="Cols", forces=_FORCE),
        "sp": lambda p: p.sp(pg="Cols", dof=1, value=0.01),
        "eleLoad": lambda p: p.beam_uniform(pg="Cols", wy=-1.5),
    }

    def fill(p: Any) -> None:
        twice[verb](p)
        twice[verb](p)

    fwd, path = _archive(_model(fill, partitioned=True, staged=staged),
                         tmp_path)
    want, got = _lines(fwd, verb), _lines(_replay(path), verb)
    # Two lines on each of the 4 nodes, or on each of the 2 elements.
    assert len(want) == (4 if verb == "eleLoad" else 8)
    assert set(collections.Counter(want).values()) == {2}
    assert collections.Counter(got) == collections.Counter(want)
    if verb == "load":
        assert sum(float(ln[1]) for ln in got) == 80.0


def _split_ranks(ops: apeSees, method: str) -> "list[tuple[int, Any]]":
    """``(rank, args)`` of every ``method`` call of a partitioned emit."""
    out, rank = [], -1
    rec = RecordingEmitter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ops.build().emit(rec)
    for name, args, _kw in rec.calls:
        if name == "partition_open":
            rank = int(args[0])
        elif name == method:
            out.append((rank, args))
    return out


@_SCOPE
@_SPLIT
def test_equal_end_zone_loads_of_two_columns(partitioned, staged, tmp_path):
    ops = _end_zone_bridge(partitioned, staged)
    if partitioned:
        # The case itself: one equal line on the shared joint per rank.
        calls = _split_ranks(ops, "load")
        nodes = collections.Counter(args[0] for _r, args in calls)
        (joint,) = [n for n, k in nodes.items() if k == 2]
        (r1, a), (r2, b) = [c for c in calls if c[1][0] == joint]
        assert r1 != r2 and a == b
    fwd, path = _archive(ops, tmp_path)
    rep = _replay(path)
    want, got = _lines(fwd, "load"), _lines(rep, "load")
    assert [float(ln[3]) for ln in want] == [-2.5] * 4
    # By hand: 10 per metre over four 0.25 m end zones.
    assert sum(float(ln[3]) for ln in got) == -10.0
    # The replay writes the ranks' lines in rank order.
    assert collections.Counter(got) == collections.Counter(want)
    assert (collections.Counter(_lines(rep, "eleLoad"))
            == collections.Counter(_lines(fwd, "eleLoad")))
    if not partitioned:
        assert rep == fwd


@_SPLIT
@pytest.mark.parametrize("verb", ["load", "sp", "eleLoad"])
def test_equal_lines_of_two_patterns_are_both_kept(verb, partitioned,
                                                   tmp_path):
    ops = _bridge(_fem(partitioned=partitioned))
    for _ in range(2):
        with ops.pattern.Plain(series=ops.timeSeries.Linear()) as p:
            _LINES[verb](p)
    fwd, path = _archive(ops, tmp_path)
    assert len(_lines(fwd, verb)) == 2
    assert _replay(path) == fwd


def test_equal_lines_of_two_stages_are_all_kept(tmp_path):
    # Each rank block resumes once per stage, and each stage writes its
    # pair: four lines of each verb, two in each stage's store.
    from tests.opensees.h5.test_h5_stages_writer import _chain

    ops = _bridge(_fem(partitioned=True))
    for name in ("s0", "s1"):
        with ops.stage(name=name) as st:
            with st.pattern(series=ops.timeSeries.Linear()) as p:
                for line in _LINES.values():
                    line(p)
                    line(p)
            st.analysis(**_chain(ops))
            st.run(n_increments=1)
    fwd, path = _archive(ops, tmp_path)
    assert [len(_lines(fwd, v)) for v in _LINES] == [4, 4, 4]
    assert _replay(path) == fwd


@_SCOPE
def test_an_overwritten_mass_ends_on_its_last_value(staged, tmp_path):
    # A, B, A: setMass keeps the last call, so the row of the second A is
    # the model's mass. Its declaration stays joined to its own row.
    _fwd, path = _archive(_twins_bridge("mass", True, staged), tmp_path)
    masses = _lines(_replay(path), "mass")
    assert [float(ln[1]) for ln in masses] == [1.0, 2.0, 1.0]
    table = OpenSeesModel.from_h5(str(path)).declarations
    assert table is not None
    store = "stages/stage_000/bcs/mass" if staged else "bcs/mass"
    assert [table.decls[d].name for d in table.rows[store]] == [
        "m0", "m1", "m2"]


def test_two_equal_surface_tractions_replay(tmp_path):
    # Two equal tractions of -4 on a unit box's top face: -8 in all.
    with apeGmsh(model_name="twin_traction", verbose=False) as g:
        g.model.geometry.add_box(0, 0, 0, 1, 1, 1, label="box")
        g.physical.add_volume("box", name="Box")
        g.model.select(dim=2).in_box(
            (-0.1, -0.1, 0.9), (1.1, 1.1, 1.1)).to_physical("Top")
        with g.loads.case("push"):
            for _ in range(2):
                g.loads.surface.traction("Top", vector=(0.0, 0.0, -4.0))
        g.mesh.sizing.set_global_size(0.5)
        g.mesh.generation.generate(3)
        g.mesh.partitioning.partition(2)
        fem = g.mesh.queries.get_fem_data(dim=3)
    assert len(fem.partitions) == 2
    ops = apeSees(fem)
    ops.model(ndm=3, ndf=3)
    ops.element.FourNodeTetrahedron(
        pg="Box", material=ops.nDMaterial.ElasticIsotropic(E=1e6, nu=0.3))
    with ops.pattern.Plain(series=ops.timeSeries.Linear()) as p:
        p.from_model("push")
    fwd, path = _archive(ops, tmp_path)
    want, got = _lines(fwd, "load"), _lines(_replay(path), "load")
    assert sum(float(ln[3]) for ln in want) == pytest.approx(-8.0)
    assert sum(float(ln[3]) for ln in got) == pytest.approx(-8.0)
    assert collections.Counter(got) == collections.Counter(want)


# ---------------------------------------------------------------------------
# The emitter: a replica on another rank is still no row, but for ``load``
# ---------------------------------------------------------------------------

#: One raw emitter call per verb, on a node or element both ranks write.
_CALLS: "dict[str, tuple[str, tuple[Any, ...]]]" = {
    "load": ("load", (3, *_FORCE)),
    "sp": ("sp", (3, 1, 0.01)),
    "eleLoad": ("eleLoad", ("-ele", 1, "-type", "-beamUniform", -1.5, 0.0)),
    "mass": ("mass", (3, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0)),
}


def _rows(em: H5Emitter, verb: str, staged: bool) -> int:
    """How many rows of ``verb`` the emitter holds, in its one scope."""
    scope: Any = em._stage_blocks[0] if staged else em
    if verb == "mass":
        return len(scope.masses if staged else scope._masses)
    (pat,) = scope.patterns_complete if staged else scope._patterns_complete
    return len({"load": pat.loads, "sp": pat.sps,
                "eleLoad": pat.ele_loads}[verb])


def _drive(verb: str, staged: bool,
           brackets: "list[tuple[int, int]]") -> H5Emitter:
    """One emitter fed ``verb``'s call ``n`` times in each ``(rank, n)``
    partition bracket, in order."""
    em = H5Emitter(model_name="twins", snapshot_id="")
    method, args = _CALLS[verb]
    if staged:
        em.stage_open("s0")
    for rank, n in brackets:
        em.partition_open(rank)
        if verb != "mass":
            em.pattern_open("Plain", 1, 1)
        for _ in range(n):
            getattr(em, method)(*args)
        if verb != "mass":
            em.pattern_close()
        em.partition_close()
    if staged:
        em.stage_close()
    return em


@_SCOPE
@pytest.mark.parametrize("brackets, rows", [
    ([(1, 1), (2, 1)], 1),
    ([(1, 2), (2, 2)], 2),
    # Rank 1's block resumes: its count spans both of its brackets.
    ([(1, 1), (1, 1)], 2),
    ([(1, 1), (2, 1), (1, 1), (2, 1)], 2),
], ids=["once", "twice", "resumed", "both-resumed"])
@pytest.mark.parametrize("verb", sorted(set(_CALLS) - {"load"}))
def test_a_replica_is_no_row_and_a_twin_is_one(verb, brackets, rows, staged):
    assert _rows(_drive(verb, staged, brackets), verb, staged) == rows


@_SCOPE
@pytest.mark.parametrize("brackets", [
    [(1, 1), (2, 1)], [(1, 2), (2, 1)], [(1, 1), (2, 1), (1, 1), (2, 1)]])
def test_every_load_is_a_row(brackets, staged):
    # The bridge writes no replica of a load, so equal ones on two ranks
    # are two loads.
    em = _drive("load", staged, brackets)
    assert _rows(em, "load", staged) == sum(n for _rank, n in brackets)


@_SCOPE
def test_a_replica_claims_the_row_of_its_own_occurrence(staged):
    # Rank 1 writes the pair with no declaration open; rank 2's copies come
    # with declarations 0 and 1 open and give each row its own.
    em = H5Emitter(model_name="twins", snapshot_id="")
    if staged:
        em.stage_open("s0")
    none_open = em._decl_open
    for rank, decls in ((1, (none_open, none_open)), (2, (0, 1))):
        em.partition_open(rank)
        for decl in decls:
            em._decl_open = decl
            em.mass(3, 1.0, 1.0)
        em._decl_open = none_open
        em.partition_close()
    if staged:
        em.stage_close()
    assert (em._stage_blocks[0].mass_decls if staged
            else em._mass_decls) == [0, 1]


def test_the_keys_do_not_collide_across_verbs():
    # Every verb's twins in one bracket, with the MP verbs' next to them:
    # the shared marker set keeps each line's own count.
    em = H5Emitter(model_name="twins", snapshot_id="")
    for rank in (1, 2):
        em.partition_open(rank)
        for _ in range(2):
            em.equalDOF(3, 4, 1)
            em.rigidLink("beam", 3, 4)
            em.mass(3, 4.0, 1.0)
        em.pattern_open("Plain", 1, 1)
        for _ in range(2):
            if rank == 1:  # one rank writes a node's load
                em.load(3, 4.0, 1.0)
            em.sp(3, 4, 1.0)
            em.eleLoad(3, 4, 1.0)
        em.pattern_close()
        em.partition_close()
    (pat,) = em._patterns_complete
    assert [len(x) for x in (
        em._equal_dofs, em._rigid_links, em._masses,
        pat.loads, pat.sps, pat.ele_loads)] == [2] * 6


# ---------------------------------------------------------------------------
# What does not change: an archive with no repeated line, and a flat one
# ---------------------------------------------------------------------------


def _content(path: Path) -> "dict[str, Any]":
    """Every group, dataset and attribute of an archive but the two the run
    stamps (the provenance record and the session id)."""
    out: "dict[str, Any]" = {}

    def add(name: str, obj: Any) -> None:
        if name.split("/")[0] == "provenance":
            return
        for k, v in obj.attrs.items():
            if k not in ("session_id", "created_iso"):
                out[f"{name}@{k}"] = np.asarray(v).tolist()
        out[name] = (repr(obj[()].tolist())
                     if isinstance(obj, h5py.Dataset) else None)

    with h5py.File(path, "r") as f:
        add("", f)
        f.visititems(add)
    return out


def _old_writer(monkeypatch: pytest.MonkeyPatch) -> None:
    """The writer before #3231: the keys name the line only (occurrence
    pinned at 0), and ``load`` is deduped under such a key too."""
    new_load = _H5ModelVerbsMixin.load

    def load(self: Any, tag: int, *forces: float) -> None:
        blk = self._stage_current
        key = ("load", None if blk is None else blk.name,
               self._active_pattern("load").tag, int(tag),
               tuple(float(f) for f in forces))
        if not self._partition_dup(key):
            new_load(self, tag, *forces)

    monkeypatch.setattr(_H5ModelVerbsMixin, "_rank_occurrence",
                        lambda self, line: 0)
    monkeypatch.setattr(_H5ModelVerbsMixin, "load", load)


def _distinct(p: Any) -> None:
    """Pattern lines no two of which are equal, over both ranks."""
    p.load(pg="Cols", forces=_FORCE)
    p.load(node=4, forces=(20.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    p.sp(pg="Cols", dof=1, value=0.01)
    p.beam_uniform(pg="Cols", wy=-1.5)


@_SCOPE
@pytest.mark.parametrize("case", ["partitioned", "flat", "flat-twins"])
def test_other_archives_are_unchanged(case, staged, tmp_path, monkeypatch):
    # Against the archive the old writer makes of the same model.
    def build() -> apeSees:
        if case == "flat-twins":
            return _twins_bridge("load,sp,eleLoad,mass", False, staged)
        return _model(_distinct, masses=lambda t: _masses(t, (1.0,), (2, 3)),
                      partitioned=case == "partitioned", staged=staged)

    _fwd, new = _archive(build(), tmp_path / "new")
    _old_writer(monkeypatch)
    _fwd, old = _archive(build(), tmp_path / "old")
    a, b = _content(old), _content(new)
    assert a["meta/lineage@model_hash"] == b["meta/lineage@model_hash"]
    assert a == b


@_SCOPE
def test_the_old_keys_lose_the_repeated_lines(staged, tmp_path, monkeypatch):
    # The mutation the tests above must see: under the old keys the
    # partitioned archive replays one line of each pair, and the mass ends
    # on B.
    _old_writer(monkeypatch)
    fwd, path = _archive(
        _twins_bridge("load,sp,eleLoad,mass", True, staged), tmp_path)
    rep = _replay(path)
    assert [len(_lines(fwd, v)) for v in _LINES] == [2, 2, 2]
    assert [len(_lines(rep, v)) for v in _LINES] == [1, 1, 1]
    assert [float(ln[1]) for ln in _lines(rep, "mass")] == [1.0, 2.0]
    fwd, path = _archive(_end_zone_bridge(True, staged), tmp_path / "zones")
    assert sum(float(ln[3]) for ln in _lines(fwd, "load")) == -10.0
    assert sum(float(ln[3]) for ln in _lines(_replay(path), "load")) == -7.5


@_SCOPE
def test_to_h5_rewrite_keeps_the_repeated_lines(staged, tmp_path):
    fwd, path = _archive(
        _twins_bridge("load,sp,eleLoad,mass", True, staged), tmp_path)
    rewrite = tmp_path / "rewrite.h5"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        OpenSeesModel.from_h5(str(path)).to_h5(str(rewrite))
    assert _replay(rewrite) == fwd
