"""ADR 0136 S3, INV-2: the driver proves the declarations re-resolved.

The S3 gate model: a soil box with a footing box on it, joined by one
interface (coincident pairs, ADR 0093), a cap box beside the soil joined by
one tie, a pressure on the footing, the soil's self-weight, and a decoupled
anchor node. The loop runs through a stub size-field hook whose field leaves
the mesh as it was, so every count and sum must repeat; each damage case
changes one declaration at iteration 1 and must break INV-2 by name.

The expected counts are closed forms of the transfinite grids: an n-node
edge gives n x n interface pairs on the shared face, and m x m tie slave
nodes on the cap's face. The load sums are the declared totals: pressure 10
over a unit face, and density 2 x g 10 x volume 1.
"""
from __future__ import annotations

from typing import Any, Optional

import gmsh
import numpy as np
import pytest

from apeGmsh._kernel.records._constraints import NormalLaw, TangentialLaw
from apeGmsh.adapt import AdaptRefused, InvariantBroken, converge
from apeGmsh.adapt._invariants import DeclarationCensus, compare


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


def gate_build(damage: Optional[str] = None, *, log: Optional[list] = None):
    """The gate model; ``damage`` changes one declaration from iteration 1."""
    state = {"k": -1, "anchor": None}

    def build(g: Any, field: Any) -> None:
        state["k"] += 1
        hurt = damage if state["k"] >= 1 else None
        soil = g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
        footing = g.model.geometry.add_box(0, 0, 1, 1, 1, 1)
        cap = g.model.geometry.add_box(1, 0, 0, 1, 1, 1)
        g.model.sync()
        n = 4 if hurt == "interface-pairs" else 3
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
        if hurt != "tie-dropped":
            g.constraints.tie("soil_side", "cap_side", dofs=[1, 2, 3], name="CapTie")
        with g.loads.case("dead"):
            q = 12.0 if hurt == "load-sum" else 10.0
            g.loads.surface.pressure("footing_top", magnitude=q, name="Q")
            g.loads.gravity("soil", density=2.0, g=(0, 0, -10), name="W")
        if hurt == "carried-def":
            # The def object of session 0, pushed into this session's store.
            g.decoupled_nodes._declare(state["anchor"])
        elif hurt != "anchor-kept":
            state["anchor"] = g.decouple_node(coords=(5, 5, 0), label="anchor")
        if log is not None:
            log.append(g)

    return build


def drive(tmp_path, build, *, max_iter: int = 3):
    seen: list = []

    def run(fem: Any, k: int) -> Any:
        seen.append(fem)
        return k

    study = converge(build, run, lambda product, fem, k: np.ones(len(fem.elements)),
                     study="gate", folder=tmp_path, max_iter=max_iter, budget=200,
                     budget_tol=0.99, h_min=0.01, h_max=1.0, r_min=0.25, r_max=1.0,
                     p=1.0, grade=1.5, stop=lambda h: False, size_field_hook=KeepHook())
    return study, seen


def test_inv2_gate_one_interface_and_one_tie_pass(tmp_path) -> None:
    """S3 gate: the model with one interface and one tie passes INV-2 across
    three fresh sessions, and the census reads the closed-form counts."""
    from apeGmsh.adapt._invariants import census

    log: list = []
    study, fems = drive(tmp_path, gate_build(log=log))
    assert len(study.history) == 3
    counts = [census(g, fem) for g, fem in zip(log, fems)]
    first = counts[0]
    assert first.pairs == {("interface", "SoilFooting"): 9, ("tie", "CapTie"): 16}
    q = first.loads[("dead", "Q", "surface")]
    w = first.loads[("dead", "W", "gravity")]
    assert q[2] == pytest.approx(-10.0) and w[2] == pytest.approx(-20.0)
    assert first.decoupled == {("", "anchor"): 1}
    assert all(c == first for c in counts[1:])


@pytest.mark.parametrize("damage, named", [
    ("interface-pairs", "interface 'SoilFooting': 9 pairs, now 16"),
    ("tie-dropped", "tie 'CapTie': 16 pairs, now 0"),
    ("load-sum", "load 'Q' (surface, pattern 'dead')"),
    ("anchor-kept", "g.decouple_node labelled 'anchor': 1 declared, now 0"),
])
def test_a_declaration_that_resolves_differently_breaks_inv2(tmp_path, damage, named) -> None:
    with pytest.raises(InvariantBroken) as info:
        drive(tmp_path, gate_build(damage))
    assert info.value.k == 1
    assert named in str(info.value)
    # The broken iteration writes neither its archive nor its row.
    assert not (tmp_path / "gate-k1.h5").exists()
    assert [v["label"] for v in _rows(tmp_path)] == ["gate-k0"]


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


def _census(pairs=None, loads=None, decoupled=None) -> DeclarationCensus:
    return DeclarationCensus(pairs=pairs or {}, loads=loads or {}, decoupled=decoupled or {})


def test_compare_absorbs_summation_round_off_only() -> None:
    total = (0.0, 0.0, -20.0, 0.0, 0.0, 0.0)
    noisy = (1e-15, 0.0, -20.0 * (1 + 1e-13), 0.0, 0.0, 0.0)
    compare(_census(loads={("p", "W", "gravity"): total}),
            _census(loads={("p", "W", "gravity"): noisy}), 1)
    moved = (0.0, 0.0, -20.0 * (1 + 1e-6), 0.0, 0.0, 0.0)
    with pytest.raises(InvariantBroken, match="load 'W'"):
        compare(_census(loads={("p", "W", "gravity"): total}),
                _census(loads={("p", "W", "gravity"): moved}), 1)


def test_compare_lists_every_change() -> None:
    with pytest.raises(InvariantBroken) as info:
        compare(_census(pairs={("tie", "A"): 4, ("interface", "B"): 2}),
                _census(pairs={("tie", "A"): 5}), 3)
    assert info.value.k == 3 and len(info.value.changes) == 2
    assert "at iteration 2" in str(info.value)


def _rows(tmp_path) -> list:
    import json
    return json.loads((tmp_path / "gate.variants.json").read_text(encoding="utf-8"))["variants"]
