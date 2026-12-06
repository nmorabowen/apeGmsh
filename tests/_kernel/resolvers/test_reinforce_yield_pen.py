"""Yield penetration on ``LadrunoEmbeddedRebar`` ties: ``-yieldPen epsY epsSu
-barNodes n1 [n2]``.

The fork reduces the bond by MC2010 Ω_y from the axial strain of the bar
segments meeting at the tie's rebar node, read through ``-barNodes``: the
other ends of those 1 or 2 segments. apeGmsh is where the bar connectivity
is known, so the resolver records them; the grammar builder emits them;
the neutral zone (2.37.0) keeps them. Pure arrays plus a FEMData round trip.
"""
from __future__ import annotations

import numpy as np
import pytest

from apeGmsh._kernel.defs.constraints import ReinforceDef
from apeGmsh._kernel.records._constraints import ReinforceTieRecord
from apeGmsh._kernel.resolvers._reinforce import resolve_reinforce
from apeGmsh.opensees.element.embedded_rebar import embedded_rebar_args

HEX_IDS = [1, 2, 3, 4, 5, 6, 7, 8]
HEX_XYZ = np.array([
    [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
    [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
], dtype=float)
BAR_IDS = [21, 22, 23]
BAR_XYZ = np.array([[0.25, 0.5, 0.5], [0.5, 0.5, 0.5], [0.75, 0.5, 0.5]])
BAR_SEG = [(21, 22), (22, 23)]
YP = (434 / 200_000, 0.12)


def _resolve(**over: object) -> list[ReinforceTieRecord]:
    kw: dict[str, object] = dict(
        bar_node_ids=BAR_IDS, bar_node_coords=BAR_XYZ, bar_segments=BAR_SEG,
        host_node_ids=[HEX_IDS], host_node_coords=[HEX_XYZ],
        host_kinds=["hex8"], bond="bs", diameter=0.01, yield_pen=YP)
    kw.update(over)
    return resolve_reinforce(**kw)  # type: ignore[arg-type]


def _emit(rec: ReinforceTieRecord) -> list[object]:
    return embedded_rebar_args(
        rebar_node=rec.rebar_node, direction=list(rec.direction),
        host_nodes=rec.host_nodes, shape=list(rec.weights),
        bond=2, bond_scale=rec.bond_scale, yield_pen=rec.yield_pen,
        bar_nodes=rec.bar_nodes or None)


# -- the resolver -----------------------------------------------------------

def test_each_tie_carries_its_neighbours_along_the_bar() -> None:
    by_node = {r.rebar_node: r for r in _resolve()}
    assert by_node[21].bar_nodes == [22]
    assert by_node[22].bar_nodes == [21, 23]
    assert by_node[23].bar_nodes == [22]
    assert all(r.yield_pen == YP for r in by_node.values())


def test_off_by_default() -> None:
    recs = _resolve(yield_pen=None)
    assert all(r.yield_pen is None and r.bar_nodes == [] for r in recs)


def test_needs_the_bond_law() -> None:
    with pytest.raises(ValueError, match="needs the bond law"):
        _resolve(bond=None, perfect=1e9)


def test_a_branching_node_is_refused() -> None:
    xyz = np.vstack([BAR_XYZ, [[0.5, 0.75, 0.5]]])
    with pytest.raises(ValueError, match="3 segments meet"):
        _resolve(bar_node_ids=[*BAR_IDS, 24], bar_node_coords=xyz,
                 bar_segments=[*BAR_SEG, (22, 24)])


# -- the grammar ------------------------------------------------------------

def test_interior_tie_emits_the_agreed_tokens() -> None:
    (rec,) = [r for r in _resolve() if r.rebar_node == 22]
    args = _emit(rec)
    i = args.index("-yieldPen")
    assert args[i:] == ["-yieldPen", YP[0], YP[1], "-barNodes", 21, 23]
    assert args.index("-bond") < i


def test_end_tie_names_one_bar_node() -> None:
    (rec,) = [r for r in _resolve() if r.rebar_node == 23]
    assert _emit(rec)[-2:] == ["-barNodes", 22]


@pytest.mark.parametrize("over, match", [
    (dict(bond=None, perfect=1e9), "only valid with the bond"),
    (dict(yield_pen=(0.12, 0.002)), "0 < eps_y < eps_su"),
    (dict(bar_nodes=None), "needs bar_nodes"),
    (dict(bar_nodes=[1, 2, 3]), "needs bar_nodes"),
    (dict(yield_pen=None), "only valid with yield_pen"),
])
def test_grammar_refusals(over: dict[str, object], match: str) -> None:
    kw: dict[str, object] = dict(
        rebar_node=22, direction=[1.0, 0.0, 0.0], host_nodes=HEX_IDS,
        shape=[0.125] * 8, bond=2, yield_pen=YP, bar_nodes=[21, 23])
    kw.update(over)
    with pytest.raises(ValueError, match=match):
        embedded_rebar_args(**kw)  # type: ignore[arg-type]


# -- the def ----------------------------------------------------------------

@pytest.mark.parametrize("over, match", [
    (dict(bond=None, perfect=1e9), "needs the bond law"),
    (dict(yield_pen=(0.01,)), r"must be \(eps_y, eps_su\)"),
    (dict(yield_pen=(0.2, 0.1)), "0 < eps_y < eps_su"),
])
def test_def_refusals(over: dict[str, object], match: str) -> None:
    kw: dict[str, object] = dict(master_label="h", slave_label="b",
                                 bond="bs", bar_diameter=0.01, yield_pen=YP)
    kw.update(over)
    with pytest.raises(ValueError, match=match):
        ReinforceDef(**kw)  # type: ignore[arg-type]


# -- the neutral zone -------------------------------------------------------

def test_neutral_payload_round_trips_and_old_rows_read_off() -> None:
    from apeGmsh.mesh._femdata_h5_io import (
        _decode_reinforce_tie,
        _encode_reinforce_tie,
    )
    from apeGmsh.mesh._record_h5 import reinforce_tie_payload_dtype

    dt = reinforce_tie_payload_dtype()
    for rec in _resolve() + _resolve(yield_pen=None):
        row = np.zeros(1, dtype=[("payload", dt)])
        row["payload"][0] = _encode_reinforce_tie(rec)
        back = _decode_reinforce_tie(row[0], ReinforceTieRecord)
        assert back.yield_pen == rec.yield_pen
        assert back.bar_nodes == rec.bar_nodes

    # A 2.36 row (no columns) decodes with yield penetration off.
    old = np.dtype([(n, dt.fields[n][0]) for n in dt.names
                    if n not in ("yield_pen", "bar_nodes")])
    row = np.zeros(1, dtype=[("payload", old)])
    row["payload"][0] = _encode_reinforce_tie(_resolve(yield_pen=None)[0])[:-2]
    back = _decode_reinforce_tie(row[0], ReinforceTieRecord)
    assert back.yield_pen is None and back.bar_nodes == []
