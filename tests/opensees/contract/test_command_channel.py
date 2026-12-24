"""Conformance: ``Emitter.command()`` on the five emitters (ADR 0114 D2/D3).

The channel is fail-closed. A token is allowed only by a ``via="command"``
row in ``VERBS``. The round trip below injects its own probe
row through ``base.VERBS`` (the mapping ``command_row`` reads). It also
pins the K1-2 ``H5Emitter`` helpers: ``_refuse`` raises
:class:`H5RefusedVerb` naming the verb and its row, ``_ledger`` counts a
dropped call silently, and a stage-only verb outside a stage bracket
raises instead of returning (ADR 0114 D2; a silent no-op before K1-2, so
this file fails on the pre-K1-2 emitters).
"""
from __future__ import annotations

from typing import Any

import pytest

from apeGmsh.opensees.emitter import base as base_mod
from apeGmsh.opensees.emitter.h5 import H5Emitter, H5RefusedVerb
from apeGmsh.opensees.emitter.live import LiveOpsEmitter
from apeGmsh.opensees.emitter.py import PyEmitter
from apeGmsh.opensees.emitter.recording import RecordingEmitter
from apeGmsh.opensees.emitter.tcl import TclEmitter
from apeGmsh.opensees.emitter.verbs import VERBS, Verb

ARGS = (1, 2.5, "x")


class _Ops:
    """A stand-in openseespy module with one command bound."""

    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []

    def probeCmd(self, *args: Any) -> None:
        self.calls.append(args)


def _live(ops: object) -> LiveOpsEmitter:
    """A ``LiveOpsEmitter`` bound to ``ops`` without resolving openseespy."""
    le = LiveOpsEmitter.__new__(LiveOpsEmitter)
    le._ops = ops  # type: ignore[assignment]
    le._in_partition = False
    return le


def _inject_row(monkeypatch: pytest.MonkeyPatch, **overrides: Any) -> Verb:
    fields: dict[str, Any] = dict(
        verb="probeCmd", via="command", family="model", scope="global",
        h5="archive", store="/opensees/commands", requires=frozenset(),
        returns="None", seq_what="", seq_op="", decl=False,
    )
    fields.update(overrides)
    row = Verb(**fields)
    monkeypatch.setattr(base_mod, "VERBS", {**VERBS, row.verb: row})
    return row


# -- the fail-closed allow-list ---------------------------------------------

def test_the_command_rows_are_the_chain_m_verbs() -> None:
    # The first rows (A3a): the fork's residualModes / ritzVectors; then
    # chain M link M3's ``mpm`` (ADR 0134 D8, a family of its own).
    rows = {k: v for k, v in VERBS.items() if v.via == "command"}
    assert set(rows) == {"residualModes", "ritzVectors", "mpm"}
    family = {"residualModes": "modal", "ritzVectors": "modal", "mpm": "mpm"}
    for verb, row in rows.items():
        assert (row.family, row.scope, row.h5) == (family[verb], "global", "archive")
        assert row.store == "/opensees/commands"
        assert row.requires == frozenset({"fork"})
    assert VERBS["command"].via == "protocol"
    assert VERBS["command"].h5 == "archive"
    assert VERBS["command"].store == "/opensees/commands"


@pytest.mark.parametrize("verb", ["noSuchVerb", "fix", "command"],
                         ids=["no-row", "protocol-row", "the-channel-itself"])
def test_unknown_or_protocol_verb_raises_on_every_emitter(verb: str) -> None:
    tcl, py, rec, h5 = TclEmitter(), PyEmitter(), RecordingEmitter(), H5Emitter()
    ops = _Ops()
    live = _live(ops)
    before = (tcl.lines(), py.lines())  # the deck preambles
    for emitter in (tcl, py, rec, h5, live):
        with pytest.raises(ValueError, match="ADR 0114 D3"):
            emitter.command(verb, *ARGS)
    assert (tcl.lines(), py.lines()) == before
    assert rec.calls == [] and ops.calls == []


# -- the round trip through an injected via='command' row ---------------------

def test_tcl_py_recording_round_trip(monkeypatch: pytest.MonkeyPatch) -> None:
    _inject_row(monkeypatch)
    tcl, py, rec = TclEmitter(), PyEmitter(), RecordingEmitter()
    tcl.command("probeCmd", *ARGS)
    py.command("probeCmd", *ARGS)
    rec.command("probeCmd", *ARGS)
    assert tcl.lines()[-1] == "probeCmd 1 2.5 x"
    assert py.lines()[-1] == "ops.probeCmd(1, 2.5, 'x')"
    assert rec.calls == [("command", ("probeCmd", 1, 2.5, "x"), {})]


def test_live_calls_the_binding_by_name(monkeypatch: pytest.MonkeyPatch) -> None:
    _inject_row(monkeypatch)
    ops = _Ops()
    _live(ops).command("probeCmd", *ARGS)
    assert ops.calls == [ARGS]


def test_live_names_the_requires_when_the_binding_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _inject_row(monkeypatch, verb="forkOnlyCmd", requires=frozenset({"fork"}))
    with pytest.raises(RuntimeError, match=r"ops\.forkOnlyCmd.*requires fork"):
        _live(_Ops()).command("forkOnlyCmd", 1)


def test_h5_writes_an_allowed_token_as_a_commands_row(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any,
) -> None:
    """K1-4: an allow-listed token is a ``/opensees/commands`` row that
    reads back with its token, its arguments at their types, and its
    emit index; an unknown token still raises (above)."""
    from apeGmsh.opensees.emitter import h5_reader

    _inject_row(monkeypatch)
    e = H5Emitter()
    e.model(ndm=2, ndf=2)
    e.command("probeCmd", *ARGS)
    out = tmp_path / "cmd.h5"
    e.write(str(out))
    with h5_reader.open(str(out)) as m:
        (row,) = m.commands()
    assert (row.method, row.token, row.stage) == ("command", "probeCmd", -1)
    assert row.args == ARGS and all(
        type(a) is type(b) for a, b in zip(row.args, ARGS))
    assert row.emit_index == 2


# -- the H5 helpers ----------------------------------------------------------

def test_h5_refuse_names_the_verb_and_its_row() -> None:
    with pytest.raises(H5RefusedVerb) as info:
        H5Emitter().equalDOF_mixed(10, 20, [(3, 6)])
    assert info.value.verb == "equalDOF_mixed"
    assert info.value.row is VERBS["equalDOF_mixed"]
    assert "h5=refuse" in str(info.value) and "equalDOF_Mixed" in str(info.value)


@pytest.mark.parametrize(("verb", "args"), [
    ("modal_properties", ()),
    ("eigen_feast", (0.0, 10.0)),
    ("modal_response_history", ("-dt", 0.01)),
    ("response_spectrum_analysis", (1, "-Tn", 0.1)),
])
def test_h5_refuses_the_modal_run_time_verbs(
    verb: str, args: tuple[Any, ...],
) -> None:
    """#1841: a run-time result is not part of the model. The call raises,
    names the live call and the deck route, and leaves no trace."""
    e = H5Emitter()
    with pytest.raises(H5RefusedVerb, match="run-time result") as info:
        getattr(e, verb)(*args)
    assert info.value.verb == verb
    assert info.value.row is VERBS[verb] and VERBS[verb].h5 == "refuse"
    for word in (repr(verb), f"apeSees.{verb}(...)", "apeSees.modal_deck(...)"):
        assert word in str(info.value)
    assert dict(e.ledger_counts) == {} and e._program.methods == []


def test_h5_ledger_counts_dropped_calls_silently(
    recwarn: pytest.WarningsRecorder,
) -> None:
    e = H5Emitter()
    e.modal_damping(0.05)
    e.contact(1, "a")
    e.contact_plane(2, "b")
    e.contact_surface(3, "c")
    e.embedded_node(4, 5)
    e.rayleigh(0.1, 0.2, 0.0, 0.0)
    assert e.eigen(3) == []
    # K1-4: the global rayleigh / eigen / modal_damping are command rows.
    assert dict(e.ledger_counts) == {
        "contact": 1, "contact_plane": 1, "contact_surface": 1,
        "embedded_node": 1,
    }
    assert [c.method for c in e._commands] == [
        "modal_damping", "rayleigh", "eigen"]
    assert set(e.ledger_counts) == {k for k, v in VERBS.items() if v.h5 == "ledger"}
    assert not recwarn.list


def test_h5_legacy_counters_read_the_ledger() -> None:
    e = H5Emitter()
    e.embedded_node(3, 4)
    e.contact_surface(5, 6)
    e.contact_surface(7, 8)
    # equationConstraint archives at every scope: a global line from
    # opensees 2.35.0, a stage's from 2.40.0 (#2448), so it counts nowhere.
    e.equationConstraint(1, 1, 1.0, [(2, 1, -1.0)])
    e.stage_open("s0")
    e.equationConstraint(1, 1, 1.0, [(2, 1, -1.0)])
    blk = e._stage_current
    e.stage_close()
    # K2b: embedded_rebar archives (opensees 2.29.0), so it counts nowhere.
    e.embedded_rebar(1, 2)
    assert (e._skipped_embed_ties, e._skipped_contacts) == (1, 2)
    assert "embedded_rebar" not in e.ledger_counts
    assert "equationConstraint" not in e.ledger_counts
    assert len(e._equation_constraints) == 1  # the global line, stored
    assert blk is not None and len(blk.equation_constraints) == 1


def test_h5_helpers_refuse_a_row_of_the_wrong_kind() -> None:
    e = H5Emitter()
    with pytest.raises(RuntimeError, match="not 'ledger'"):
        e._ledger("fix")
    with pytest.raises(RuntimeError, match="not 'refuse'"):
        e._refuse("fix", "planted")


# -- ADR 0114 D2: a stage-only verb outside a bracket raises -------------------

_STAGE_ONLY_CALLS: list[tuple[str, tuple[Any, ...]]] = [
    ("set_time", (2.5,)),
    ("set_creep", (True,)),
    ("reset", ()),
    ("domain_change", ()),
    ("remove_sp", (1, 1)),
    ("remove_element", (1,)),
    ("update_material_stage", (1, 1)),
    ("sp_hold", (1, 1)),
    ("update_parameter", (1, (1,), ("xPerm",), 1e-5)),
    ("set_node_vel", (1, 1, 0.0)),
    ("set_node_accel", (1, 1, 0.0)),
    ("flip_element_stage", (1, (1,))),
    ("profiler", ("start",)),
]


def test_stage_only_calls_cover_the_stage_rows() -> None:
    """Every ``scope == "stage"`` row is listed, except the bracket pair.
    ``flip_element_stage`` joined at opensees 2.27.0 (K1-8): its body now
    captures the flip's parameter tag into the open stage."""
    stage_rows = {k for k, v in VERBS.items() if v.scope == "stage"}
    exempt = {"stage_open", "stage_close"}
    assert {name for name, _ in _STAGE_ONLY_CALLS} == stage_rows - exempt


@pytest.mark.parametrize(("verb", "args"), _STAGE_ONLY_CALLS,
                         ids=[v for v, _ in _STAGE_ONLY_CALLS])
def test_stage_only_verb_outside_a_bracket_raises(
    verb: str, args: tuple[Any, ...],
) -> None:
    e = H5Emitter()
    with pytest.raises(RuntimeError, match=f"H5Emitter.{verb}: .*outside a stage bracket"):
        getattr(e, verb)(*args)
    assert e._stage_blocks == []


def test_stage_only_verbs_inside_a_bracket_capture() -> None:
    e = H5Emitter()
    e.stage_open("s1")
    e.set_time(2.5)
    e.set_creep(True)
    e.reset()
    e.domain_change()
    e.remove_sp(1, 1)
    e.remove_element(7)
    e.update_material_stage(3, 1)
    e.stage_close()
    (blk,) = e._stage_blocks
    assert (blk.set_time, blk.set_creep_on, blk.pre_analyze_reset,
            blk.domain_changed) == (2.5, True, True, True)
    assert blk.remove_sps == [(1, 1)]
    assert blk.remove_elements == [7]
    assert blk.update_material_stages == [(3, 1)]


def test_formerly_refused_stage_verbs_inside_a_bracket_capture() -> None:
    """K1-8 (opensees 2.27.0): ``update_parameter`` and ``set_node_vel`` /
    ``set_node_accel`` archive. Inside a bracket they capture what
    ``set_stage_records`` cross-checks: the update's ``(rank, pid)``, args
    and value, and the zeroing calls' count."""
    e = H5Emitter()
    e.stage_open("s1")
    e.update_parameter(1, (1,), ("xPerm",), 1e-5)
    e.flip_element_stage(2, (1,))
    e.set_node_vel(1, 1, 0.0)
    e.set_node_accel(1, 1, 0.0)
    e.analyze(steps=1)
    e.stage_close()
    (blk,) = e._stage_blocks
    assert blk.update_calls == [(-1, 1, ("xPerm",), 1e-5)]
    assert blk.flip_calls == [(-1, 2)]
    assert blk.node_kinematics_calls == 2
    assert all(VERBS[v].h5 == "archive" for v in (
        "update_parameter", "set_node_vel", "set_node_accel"))
