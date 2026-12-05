"""ADR 0136 S3, INV-2: the driver proves the declarations re-resolved.

INV-2 is entity-level (owner ruling 2, #3211): every interface, tie and load
resolves, on every iteration, to a non-empty set on the same geometric
entities as the previous iteration, and every load total stays within
``load_rtol`` of iteration 0's. A pair count may change.

The S3 gate model: a soil box with a footing box on it, joined by one
interface (coincident pairs, ADR 0093), a cap box beside the soil joined by
one tie, a pressure on the footing, the soil's self-weight, and a decoupled
anchor node. The loop runs through a stub size-field hook whose field leaves
the mesh as it was; each damage case changes one declaration at iteration 1.

The expected counts are closed forms of the transfinite grids: an n-node
edge gives n x n interface pairs on the shared face, and m x m tie slave
nodes on the cap's face. The load sums are the declared totals: pressure 10
over a unit face, and density 2 x g 10 x volume 1. The curved-rim case is the
closed form of a line load on the regular n-gon inscribed in a circle of
radius R: total q * 2nR sin(pi / n).
"""
from __future__ import annotations

import math
from typing import Any, Optional

import gmsh
import numpy as np
import pytest

from apeGmsh._kernel.records._constraints import NormalLaw, TangentialLaw
from apeGmsh.adapt import AdaptRefused, InvariantBroken, converge
from apeGmsh.adapt._invariants import Declaration, DeclarationCensus, census, compare


class KeepHook:
    """A size field that changes nothing: ``build`` reads it as a no-op."""

    def size_field(self, g: Any, eta: np.ndarray, **kwargs: Any) -> "KeepField":
        return KeepField()

    def optimize_slivers(self, g: Any) -> None:
        pass

    def check_quality(self, g: Any, floor: Optional[float]) -> None:
        pass

    def check_straight_order2(self, g: Any) -> None:
        pass


class KeepField:
    def rescaled(self, count: int) -> "KeepField":
        return self


def _face(volume: int, axis: int, value: float, tol: float = 1e-6) -> int:
    for _, tag in gmsh.model.getBoundary([(3, volume)], oriented=False):
        bb = gmsh.model.getBoundingBox(2, abs(tag))
        if abs(bb[axis] - value) < tol and abs(bb[axis + 3] - value) < tol:
            return abs(tag)
    raise AssertionError(f"no face of volume {volume} at axis {axis} = {value}")


def gate_build(damage: Optional[str] = None):
    """The gate model; ``damage`` changes one declaration from iteration 1."""
    state = {"k": -1, "anchor": None}

    def build(g: Any, field: Any) -> None:
        state["k"] += 1
        hurt = damage if state["k"] >= 1 else None
        soil = g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
        footing = g.model.geometry.add_box(0, 0, 1, 1, 1, 1)
        cap = g.model.geometry.add_box(1, 0, 0, 1, 1, 1)
        g.model.sync()
        n = 4 if hurt == "interface-refined" else 3
        g.mesh.structured.set_transfinite([(3, soil), (3, footing)], n=n)
        g.mesh.structured.set_transfinite([(3, cap)], n=4)
        g.mesh.generation.generate(3)
        g.physical.add(3, [soil], name="soil")
        g.physical.add(3, [footing], name="footing")
        g.physical.add(3, [cap], name="cap")
        g.physical.add(2, [_face(soil, 2, 1.0)], name="face")
        g.physical.add(2, [_face(footing, 2, 1.0)], name="skin")
        g.physical.add(2, [_face(soil, 0, 1.0)], name="soil_side")
        g.physical.add(2, [_face(cap, 0, 1.0)], name="cap_side")
        g.physical.add(2, [_face(footing, 2, 2.0)], name="footing_top")
        g.constraints.interface(
            "face", "skin", normal=NormalLaw(kind="ent", k_per_area=1e9),
            tangential=TangentialLaw(kind="epp", k_per_area=1e8, tau_b=2.5e5),
            name="SoilFooting")
        if hurt == "tie-swapped":
            g.constraints.tie("cap_side", "soil_side", dofs=[1, 2, 3], name="CapTie")
        elif hurt != "tie-dropped":
            g.constraints.tie("soil_side", "cap_side", dofs=[1, 2, 3], name="CapTie")
        with g.loads.case("dead"):
            q = 12.0 if hurt == "load-sum" else 10.0
            g.loads.surface.pressure("footing_top", magnitude=q, name="Q")
            # The footing has the soil's volume: the same total, on other entities.
            body = "footing" if hurt == "load-moved" else "soil"
            g.loads.gravity(body, density=2.0, g=(0, 0, -10), name="W")
            if hurt == "load-twin":
                g.loads.gravity("footing", density=2.0, g=(0, 0, -10), name="W")
        if hurt == "carried-def":
            # The def object of session 0, pushed into this session's store.
            g.decoupled_nodes._declare(state["anchor"])
        elif hurt != "anchor-kept":
            state["anchor"] = g.decouple_node(coords=(5, 5, 0), label="anchor")

    return build


def drive(tmp_path, build, *, max_iter: int = 3, load_rtol: float = 1e-6, study: str = "gate"):
    seen: list = []

    def run(fem: Any, k: int) -> Any:
        seen.append(fem)
        return k

    result = converge(build, run, lambda product, fem, k: np.ones(len(fem.elements)),
                      study=study, folder=tmp_path, max_iter=max_iter, budget=200,
                      budget_tol=0.99, h_min=0.01, h_max=1.0, r_min=0.25, r_max=1.0,
                      p=1.0, grade=1.5, load_rtol=load_rtol, stop=lambda h: False,
                      size_field_hook=KeepHook())
    return result, seen


@pytest.fixture
def taken(monkeypatch) -> list:
    """The censuses the driver takes, in order, while each session is open."""
    from apeGmsh.adapt import _driver

    out: list = []

    def recording(g: Any, fem: Any) -> DeclarationCensus:
        out.append(census(g, fem))
        return out[-1]

    monkeypatch.setattr(_driver, "census", recording)
    return out


def _key(kind: str, name: Optional[str], pattern: Optional[str] = None) -> tuple:
    return (kind, pattern, name)


def test_inv2_gate_one_interface_and_one_tie_pass(tmp_path, taken) -> None:
    """S3 gate: the model with one interface and one tie passes INV-2 across
    three fresh sessions, and the census reads the closed-form counts on the
    declared entities."""
    study, _ = drive(tmp_path, gate_build())
    assert len(study.history) == 3
    counts = taken
    first = counts[0].declarations
    iface, tie = first[_key("interface", "SoilFooting")], first[_key("tie", "CapTie")]
    assert (iface.records, tie.records) == (9, 16)
    for decl in (iface, tie):
        assert sorted(e[:2] for e in decl.entities) == [("master", 2), ("slave", 2)]
    q = first[_key("surface", "Q", "dead")]
    w = first[_key("gravity", "W", "dead")]
    assert q.force[2] == pytest.approx(-10.0) and w.force[2] == pytest.approx(-20.0)
    assert [e[:2] for e in w.entities] == [("target", 3)]
    assert counts[0].decoupled == {("", "anchor"): 1}
    assert all(c == counts[0] for c in counts[1:])


def test_a_refined_interface_whose_pair_count_changes_passes(tmp_path, taken) -> None:
    """Owner ruling 2: refining the interface surface turns 9 pairs into 16
    (closed form n x n) on the same entities, and INV-2 holds."""
    study, _ = drive(tmp_path, gate_build("interface-refined"))
    assert len(study.history) == 3
    counts = [c.declarations for c in taken]
    key = _key("interface", "SoilFooting")
    assert [c[key].records for c in counts] == [9, 16, 16]
    assert counts[0][key].entities == counts[1][key].entities == counts[2][key].entities


@pytest.mark.parametrize("damage, named", [
    ("tie-dropped", "tie 'CapTie': declared at iteration 0, not declared now"),
    ("tie-swapped", "tie 'CapTie': resolves on different entities than at iteration 0"),
    ("load-moved", "load 'W' (gravity, pattern 'dead'): resolves on different entities"),
    ("load-sum", "load 'Q' (surface, pattern 'dead'): total force"),
    ("anchor-kept", "g.decouple_node labelled 'anchor': 1 declared, now 0"),
])
def test_a_declaration_that_resolves_differently_breaks_inv2(tmp_path, damage, named) -> None:
    with pytest.raises(InvariantBroken) as info:
        drive(tmp_path, gate_build(damage))
    assert info.value.k == 1
    assert named in str(info.value)
    # One declaration changed, so INV-2 names one change: the moved load
    # keeps its total (the footing has the soil's volume), and the changed
    # total keeps its entities.
    assert len(info.value.changes) == 1, info.value.changes
    # The broken iteration writes neither its archive nor its row.
    assert not (tmp_path / "gate-k1.h5").exists()
    assert [v["label"] for v in _rows(tmp_path)] == ["gate-k0"]


def test_two_declarations_inv2_cannot_tell_apart_are_refused(tmp_path) -> None:
    with pytest.raises(AdaptRefused) as info:
        drive(tmp_path, gate_build("load-twin"))
    assert info.value.reason == "ambiguous-declaration"
    assert "'gravity'" in str(info.value) and "'W'" in str(info.value)


def test_a_carried_decouple_node_def_is_refused(tmp_path) -> None:
    with pytest.raises(AdaptRefused) as info:
        drive(tmp_path, gate_build("carried-def"))
    assert info.value.reason == "carried-decoupled"
    assert "iteration 1" in str(info.value) and "'anchor'" in str(info.value)


def test_an_element_form_load_is_refused(tmp_path) -> None:
    """INV-2 cannot sum an element-form load, so the driver refuses it rather
    than skip it."""

    def build(g: Any, field: Any) -> None:
        box = g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
        g.model.sync()
        g.mesh.structured.set_transfinite([(3, box)], n=3)
        g.mesh.generation.generate(3)
        g.physical.add(3, [box], name="soil")
        g.loads.gravity("soil", density=2.0, target_form="element", name="W")

    with pytest.raises(AdaptRefused) as info:
        drive(tmp_path, build, max_iter=1)
    assert info.value.reason == "element-load"


def test_load_rtol_is_required(tmp_path) -> None:
    with pytest.raises(TypeError, match="load_rtol"):
        converge(lambda g, f: None, lambda fem, k: k, lambda p, fem, k: None,  # type: ignore[call-arg]
                 study="s", folder=tmp_path, max_iter=1, budget=1, h_min=0.1, h_max=1.0,
                 r_min=0.5, r_max=1.0, p=1.0, grade=1.5, target=0.0)


# -- the discretisation bound on a curved boundary ----------------------------

R_RIM, Q_RIM = 1.0, 3.0


def rim_build(segments: tuple[int, ...]):
    """A disk of radius R_RIM with a line load Q_RIM on its rim, the rim cut
    into ``segments[k]`` chords on iteration k."""
    state = {"k": -1}

    def build(g: Any, field: Any) -> None:
        state["k"] += 1
        disk = gmsh.model.occ.addDisk(0, 0, 0, R_RIM, R_RIM)
        g.model.sync()
        (rim,) = [abs(t) for _, t in gmsh.model.getBoundary([(2, disk)], oriented=False)]
        # A closed curve: n + 1 transfinite nodes, the last on the first, n chords.
        gmsh.model.mesh.setTransfiniteCurve(rim, segments[state["k"]] + 1)
        g.mesh.generation.generate(2)
        g.physical.add(2, [disk], name="disk")
        g.physical.add(1, [rim], name="rim")
        g.loads.line("rim", magnitude=Q_RIM, direction=(0.0, 0.0, -1.0), name="R")

    return build


def polygon_total(n: int) -> float:
    """Closed form: q times the perimeter of the regular n-gon in the rim."""
    return Q_RIM * 2 * n * R_RIM * math.sin(math.pi / n)


def test_a_curved_load_total_inside_the_bound_passes_and_outside_fails(tmp_path, taken) -> None:
    """The chords of an 8-gon against a 16-gon move the rim load's total by
    1.9 % (closed form): load_rtol 5 % holds it, 1 % refuses it by name."""
    change = 1 - polygon_total(8) / polygon_total(16)
    assert 0.01 < change < 0.05

    drive(tmp_path, rim_build((8, 16)), max_iter=2, load_rtol=0.05, study="rim")
    rims = [c.declarations[_key("line", "R", "default")] for c in taken]
    assert [r.records for r in rims] == [8, 16]
    for rim, n in zip(rims, (8, 16)):
        assert rim.force == pytest.approx((0.0, 0.0, -polygon_total(n)), abs=1e-12)
    assert rims[0].entities == rims[1].entities

    tight = tmp_path / "tight"
    tight.mkdir()
    with pytest.raises(InvariantBroken) as info:
        drive(tight, rim_build((8, 16)), max_iter=2, load_rtol=0.01, study="rim")
    assert info.value.k == 1
    (named,) = info.value.changes
    assert named.startswith("load 'R' (line, pattern 'default'): total force")
    assert f"relative change {change:.3g} > load_rtol 0.01" in named


# -- compare on hand-made censuses ---------------------------------------------

ENTS = frozenset({("target", 3, 1)})


def _decl(kind: str = "gravity", name: Optional[str] = "W", *,
          force: tuple = (0.0, 0.0, -20.0), entities: frozenset = ENTS,
          records: int = 8, declared: bool = True,
          pattern: Optional[str] = "p") -> Declaration:
    return Declaration(kind=kind, pattern=pattern, name=name, entities=entities,
                       records=records, force=tuple(force),
                       gross=(math.hypot(*force), 0.0), declared=declared)


def _census(*decls: Declaration) -> DeclarationCensus:
    return DeclarationCensus(
        declarations={(d.kind, d.pattern, d.name): d for d in decls}, decoupled={})


def test_a_declaration_that_resolves_empty_fails_by_name() -> None:
    """Emptiness is checked on every iteration, iteration 0 included."""
    with pytest.raises(InvariantBroken) as info:
        compare(None, _census(_decl(records=0)), 0, load_rtol=1e-6)
    assert info.value.changes == (
        "load 'W' (gravity, pattern 'p'): resolves empty (no records on "
        "('target', 3, 1))",)
    with pytest.raises(InvariantBroken, match="tie 'T': resolves to no geometric entity"):
        compare(None, _census(_decl("tie", "T", entities=frozenset(), pattern=None)), 0,
                load_rtol=1e-6)
    with pytest.raises(InvariantBroken,
                       match=r"interface None: 4 record\(s\) in the broker that no declaration"):
        compare(None, _census(_decl("interface", None, entities=frozenset(), records=4,
                                    declared=False, pattern=None)), 0, load_rtol=1e-6)


def test_a_declaration_that_loses_an_entity_fails_by_name() -> None:
    two = frozenset({("master", 2, 5), ("slave", 2, 9)})
    one = frozenset({("master", 2, 5)})
    with pytest.raises(InvariantBroken) as info:
        compare(_census(_decl("interface", "I", entities=two, pattern=None)),
                _census(_decl("interface", "I", entities=one, records=16, pattern=None)),
                2, load_rtol=1e-6)
    assert info.value.changes == (
        "interface 'I': resolves on different entities than at iteration 1: "
        "lost ('slave', 2, 9); gained none",)


def test_a_pair_count_change_alone_passes() -> None:
    compare(_census(_decl("interface", "I", records=9, pattern=None)),
            _census(_decl("interface", "I", records=16, pattern=None)), 1, load_rtol=1e-6)


def test_a_load_total_is_held_to_iteration_0_not_to_the_last() -> None:
    """Each step moves the total by 0.6 load_rtol: the second step is within
    the bound of the first, but 1.2 load_rtol from iteration 0, and fails."""
    rtol = 1e-3
    c0, c1, c2 = (_census(_decl(force=(0.0, 0.0, -20.0 * (1 + 0.6 * rtol * i))))
                  for i in range(3))
    compare(c0, c1, 1, load_rtol=rtol, base=c0)
    compare(c1, c2, 2, load_rtol=rtol)  # within the bound of the last step ...
    with pytest.raises(InvariantBroken, match="total force .* at iteration 0"):
        compare(c1, c2, 2, load_rtol=rtol, base=c0)  # ... but not of iteration 0


def test_compare_absorbs_summation_round_off_only() -> None:
    compare(_census(_decl(force=(0.0, 0.0, -20.0))),
            _census(_decl(force=(1e-15, 0.0, -20.0 * (1 + 1e-13)))), 1, load_rtol=1e-12)
    # A zero-net load (a moment-only face_load) totals zero only to the
    # round-off of its gross magnitude, and passes; a real drift does not.
    def zero_net(fx: float) -> Declaration:
        return Declaration(kind="face_load", pattern="p", name="M", entities=ENTS,
                           records=4, force=(fx, 0.0, 0.0), gross=(10.0, 0.0))
    compare(_census(zero_net(1e-15)), _census(zero_net(-1e-15)), 1, load_rtol=1e-6)
    with pytest.raises(InvariantBroken, match="load 'M'"):
        compare(_census(zero_net(1e-15)), _census(zero_net(1e-3)), 1, load_rtol=1e-6)


def test_compare_lists_every_change() -> None:
    with pytest.raises(InvariantBroken) as info:
        compare(_census(_decl("tie", "A", pattern=None), _decl("interface", "B", pattern=None)),
                _census(_decl("tie", "A", pattern=None,
                              entities=frozenset({("master", 2, 2)}))), 3, load_rtol=1e-6)
    assert info.value.k == 3 and len(info.value.changes) == 2
    assert "at iteration 2" in str(info.value)


def _rows(tmp_path) -> list:
    import json
    return json.loads((tmp_path / "gate.variants.json").read_text(encoding="utf-8"))["variants"]
