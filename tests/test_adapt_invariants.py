"""ADR 0136 S3, INV-2: the driver proves the declarations re-resolved.

INV-2 is entity-level (owner ruling 2, #3211): every interface, tie and load
resolves, on every iteration, to a non-empty set on the same geometric
entities as the previous iteration, and every load total stays within
``load_rtol`` of iteration 0's. A pair count may change.

The S3 gate model: a soil box with a footing box on it, joined by one
interface (coincident pairs, ADR 0093), a cap box beside the soil joined by
one tie, a pressure on the footing, the soil's self-weight, a moment on a
footing corner, a force snapped to another footing-top corner, and a decoupled
anchor node. The loop runs through a stub size-field hook whose field leaves
the mesh as it was; each damage case changes one declaration at iteration 1.
Every other ``g.constraints`` kind, ``bc`` and a prescribed displacement are
damaged the same way on a two-box model.

The expected counts are closed forms of the transfinite grids: an n-node
edge gives n x n interface pairs on the shared face, and m x m tie slave
nodes on the cap's face. The load sums are the declared totals: pressure 10
over a unit face, and density 2 x g 10 x volume 1. The curved-rim case is the
closed form of a line load on the regular n-gon inscribed in a circle of
radius R: total q * 2nR sin(pi / n).
"""
from __future__ import annotations

import dataclasses
import math
import warnings
from types import SimpleNamespace
from typing import Any, Optional

import gmsh
import numpy as np
import pytest

from apeGmsh._core import apeGmsh as Session
from apeGmsh._kernel.defs.constraints import EqualDOFDef
from apeGmsh._kernel.records._constraints import NormalLaw, TangentialLaw
from apeGmsh.adapt import AdaptRefused, InvariantBroken, converge
from apeGmsh.adapt._invariants import (
    _MASS_KINDS,
    _ROLES,
    STORES,
    Declaration,
    DeclarationCensus,
    DecoupledNodes,
    census,
    compare,
)
from apeGmsh.core._target_mesh import TargetWithoutElementsWarning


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


def _point(x: float, y: float, z: float, eps: float = 1e-6) -> int:
    (found,) = gmsh.model.getEntitiesInBoundingBox(x - eps, y - eps, z - eps,
                                                  x + eps, y + eps, z + eps, dim=0)
    return int(found[1])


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
        g.physical.add(0, [_point(1, 1, 2)], name="corner")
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
            m = 3.0 if hurt == "moment-sum" else 2.0
            g.loads.point.moment("corner", moment=(0.0, 0.0, m), name="M")
            # A corner node of the footing top, at every mesh; within "skin"
            # (the footing's base) the snap finds the corner under it.
            within = "skin" if hurt == "within-moved" else "footing_top"
            g.loads.point.force_closest((0.0, 0.0, 2.0), (0.0, 0.0, -5.0),
                                        within=within, name="F")
        if hurt == "carried-def":
            # The def object of session 0, pushed into this session's store.
            g.decoupled_nodes._declare(state["anchor"])
        elif hurt == "carried-copy":
            # A copy of it: another object, but session 0's tag.
            g.decoupled_nodes._declare(dataclasses.replace(state["anchor"]))
        elif hurt == "carried-untagged":
            # The same object with its tag wiped: no tag, but session 0's def.
            state["anchor"].tag = None
            g.decoupled_nodes._declare(state["anchor"])
        elif hurt != "anchor-kept":
            state["anchor"] = g.decouple_node(coords=(5, 5, 0), label="anchor")

    return build


def drive(tmp_path, build, *, max_iter: int = 3, load_rtol: float = 1e-6,
          study: str = "gate", budget: int = 200):
    seen: list = []

    def run(fem: Any, k: int) -> Any:
        seen.append(fem)
        return k

    result = converge(build, run, lambda product, fem, k: np.ones(len(fem.elements)),
                      study=study, folder=tmp_path, max_iter=max_iter, budget=budget,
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
    moment = first[_key("point", "M", "dead")]
    assert moment.moment == pytest.approx((0.0, 0.0, 2.0)) and moment.gross[1] == 2.0
    snapped = first[_key("point_closest", "F", "dead")]
    assert snapped.records == 1 and snapped.force == pytest.approx((0.0, 0.0, -5.0))
    assert sorted(e[0] for e in snapped.entities) == ["within", "xyz"]
    assert counts[0].decoupled == {
        DecoupledNodes("", "anchor", frozenset(), (5.0, 5.0, 0.0), None): 1}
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
    ("moment-sum", "load 'M' (point, pattern 'dead'): total moment"),
    ("within-moved", "load 'F' (point_closest, pattern 'dead'): resolves on different"),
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


@pytest.mark.parametrize("damage", ["carried-def", "carried-copy", "carried-untagged"])
def test_a_carried_decouple_node_def_is_refused(tmp_path, damage) -> None:
    """Either sign refuses it: the def object of an earlier session, or a tag
    already set before this session's broker exists."""
    with pytest.raises(AdaptRefused) as info:
        drive(tmp_path, gate_build(damage))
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
    2.0 % of iteration 0's gross (closed form; every nodal force points down,
    so the gross is the 8-gon total): load_rtol 5 % holds it, 1 % refuses it
    by name."""
    change = polygon_total(16) / polygon_total(8) - 1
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
    assert f"(change {change:.3g} of the gross {polygon_total(8):.6g} > load_rtol 0.01)" in named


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


def test_load_rtol_is_relative_to_the_gross_not_the_net() -> None:
    """A load whose net is zero by construction (a pressure on a closed
    surface, a moment-only face_load) is held to load_rtol times iteration
    0's gross sum |f_i|: a net of 0.4 on a gross of 10 is inside 5 %, 0.6 is
    not. A bound on the net would refuse any change of a zero net."""
    def zero_net(fx: float) -> Declaration:
        return Declaration(kind="surface", pattern="p", name="P", entities=ENTS,
                           records=4, force=(fx, 0.0, 0.0), gross=(10.0, 0.0))
    compare(_census(zero_net(1e-15)), _census(zero_net(0.4)), 1, load_rtol=0.05)
    with pytest.raises(InvariantBroken) as info:
        compare(_census(zero_net(1e-15)), _census(zero_net(0.6)), 1, load_rtol=0.05)
    (named,) = info.value.changes
    assert "(change 0.06 of the gross 10 > load_rtol 0.05)" in named


def test_a_moment_total_is_held_to_its_gross() -> None:
    def moment(mz: float) -> Declaration:
        return Declaration(kind="point", pattern="p", name="M", entities=ENTS,
                           records=1, moment=(0.0, 0.0, mz), gross=(0.0, abs(mz)))
    compare(_census(moment(2.0)), _census(moment(2.0 * (1 + 1e-7))), 1, load_rtol=1e-6)
    with pytest.raises(InvariantBroken, match="load 'M' .*: total moment"):
        compare(_census(moment(2.0)), _census(moment(2.1)), 1, load_rtol=1e-6)


# -- a pressure on a closed surface: net about zero, gross p x area ------------

def hole_build(grades: tuple[float, ...]):
    """A block with a cylindrical hole (radius 1, height 2) along z, pressure
    100 on the hole wall. Iteration k meshes with a size graded in z from 0.5
    at the bottom to ``grades[k]`` at the top, as an adaptive field does."""
    state = {"k": -1}

    def build(g: Any, field: Any) -> None:
        state["k"] += 1
        top = grades[state["k"]]
        box = gmsh.model.occ.addBox(-2, -2, 0, 4, 4, 2)
        hole = gmsh.model.occ.addCylinder(0, 0, 0, 0, 0, 2, 1.0)
        (vol,), _ = gmsh.model.occ.cut([(3, box)], [(3, hole)])
        g.model.sync()
        wall = [abs(t) for _, t in gmsh.model.getBoundary([vol], oriented=False)
                if gmsh.model.getType(2, abs(t)) == "Cylinder"]
        size = gmsh.model.mesh.field.add("MathEval")
        gmsh.model.mesh.field.setString(size, "F", f"0.5 + ({top} - 0.5) * z / 2")
        gmsh.model.mesh.field.setAsBackgroundMesh(size)
        for option in ("MeshSizeExtendFromBoundary", "MeshSizeFromPoints",
                       "MeshSizeFromCurvature"):
            gmsh.option.setNumber(f"Mesh.{option}", 0)
        g.mesh.generation.generate(3)
        g.physical.add(3, [vol[1]], name="rock")
        g.physical.add(2, wall, name="wall")
        g.loads.surface.pressure("wall", magnitude=100.0, name="P")

    return build


def test_a_pressure_on_a_closed_surface_passes_a_mesh_change(tmp_path, taken) -> None:
    """The reviewer's reproducer (#3222): grading the mesh moves the net of a
    hole-wall pressure from round-off to about 1 % of the gross, so a bound
    of any legal load_rtol (< 1) times the net refuses it, while 5 % of the
    gross, p x the chordal wall area (about 100 x 4 pi), holds it."""
    drive(tmp_path, hole_build((0.5, 0.2)), max_iter=2, load_rtol=0.05, study="hole",
          budget=4000)
    first, graded = (c.declarations[_key("surface", "P", "default")] for c in taken)
    assert first.gross[0] == pytest.approx(100 * 4 * math.pi, rel=0.05)
    assert math.hypot(*first.force) < 1e-9 * first.gross[0]
    moved = math.dist(first.force, graded.force)
    assert moved > 0.99 * max(math.hypot(*first.force), math.hypot(*graded.force))
    assert 1e-3 * first.gross[0] < moved < 0.05 * first.gross[0]


# -- every g.constraints kind, bc and a displacement ---------------------------

def kinds_build(declare, n: Any = lambda k: 3):
    """Two unit boxes side by side (soil x in [0, 1], cap x in [1, 2]), each an
    ``n(k)``-node transfinite grid (3 by default); ``declare(g, k)`` adds the
    declarations."""
    state = {"k": -1}

    def build(g: Any, field: Any) -> None:
        state["k"] += 1
        soil = g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
        cap = g.model.geometry.add_box(1, 0, 0, 1, 1, 1)
        g.model.sync()
        g.mesh.structured.set_transfinite([(3, soil), (3, cap)], n=n(state["k"]))
        g.mesh.generation.generate(3)
        g.physical.add(3, [soil], name="soil")
        g.physical.add(3, [cap], name="cap")
        g.physical.add(2, [_face(soil, 0, 1.0)], name="soil_side")
        g.physical.add(2, [_face(cap, 0, 1.0)], name="cap_side")
        g.physical.add(2, [_face(soil, 2, 0.0)], name="base")
        g.physical.add(2, [_face(cap, 2, 0.0)], name="cap_base")
        g.physical.add(2, [_face(cap, 0, 2.0)], name="cap_end")
        declare(g, state["k"])

    return build


def _pair(verb: str, *, swap: tuple[str, str] = ("soil_side", "cap_side"), **kw: Any):
    """``declare(g, moved)``: ``g.constraints.<verb>(master, slave, name="C")``;
    ``moved`` swaps master and slave, so both sides change entities."""
    def declare(g: Any, moved: bool) -> None:
        master, slave = swap[::-1] if moved else swap
        getattr(g.constraints, verb)(master, slave, name="C", **kw)
    return declare


#: label -> declare(g, moved); ``moved`` puts the declaration on other entities.
KINDS: dict[str, Any] = {
    "tie 'C'": _pair("tie", dofs=[1, 2, 3]),
    "tied_contact 'C'": _pair("tied_contact"),
    "equal_dof 'C'": _pair("equal_dof", dofs=[1, 2, 3]),
    "penalty 'C'": _pair("penalty"),
    "rigid_link 'C'": _pair("rigid_link"),
    "rigid_body 'C'": _pair("rigid_body"),
    "kinematic_coupling 'C'": _pair("kinematic_coupling"),
    "distributing 'C'": _pair("distributing_coupling"),
    "embedded 'C'": lambda g, moved: g.constraints.embedded(
        "cap" if moved else "soil", "soil_side" if moved else "cap_side", name="C"),
    "bc 'C'": lambda g, moved: g.constraints.bc(
        "cap_base" if moved else "base", dofs=[1, 1, 1], name="C"),
    "face_sp 'C' (pattern 'default')": lambda g, moved: g.displacements.surface(
        "cap_end" if moved else "cap_side", dofs=[1, 0, 0], disp_xyz=(0.01, 0.0, 0.0),
        name="C"),
}


@pytest.mark.parametrize("label", sorted(KINDS))
def test_every_constraint_kind_passes_unchanged(tmp_path, taken, label) -> None:
    drive(tmp_path, kinds_build(lambda g, k: KINDS[label](g, False)), max_iter=2,
          study="kinds")
    (decl,) = [d for d in taken[0].declarations.values() if d.label == label]
    assert decl.records > 0 and decl.entities
    assert taken[0] == taken[1]


@pytest.mark.parametrize("label", sorted(KINDS))
@pytest.mark.parametrize("damage", ["dropped", "moved"])
def test_every_constraint_kind_dropped_or_moved_breaks_inv2(tmp_path, label, damage) -> None:
    """Card amendment (Fable review of 43c4c049): each kind in the census
    fails by name when dropped at iteration 1 or moved to other entities."""
    def declarations(g: Any, k: int) -> None:
        if k == 0 or damage == "moved":
            KINDS[label](g, k > 0)

    with pytest.raises(InvariantBroken) as info:
        drive(tmp_path, kinds_build(declarations), max_iter=2, study="kinds")
    expected = ("declared at iteration 0, not declared now" if damage == "dropped"
                else "resolves on different entities than at iteration 0")
    (named,) = info.value.changes
    assert named.startswith(f"{label}: {expected}"), named


def _once(verb: str, *args: Any, **values: Any):
    """``declare(g, k)``: ``g.constraints.<verb>(*args, name="C")`` whose one
    keyword in ``values`` takes its first value at k = 0 and its second after."""
    ((field, (first, then)),) = values.items()

    def declare(g: Any, k: int) -> None:
        composite = g.displacements if verb in ("surface", "point") else g.constraints
        kw = {"dofs": [1, 1, 1]} if verb in ("surface", "point") and field != "dofs" else {}
        getattr(composite, verb)(*args, name="C", **kw, **{field: then if k else first})
    return declare


SIDES = ("soil_side", "cap_side")

#: id -> (declare, the change INV-2 names). The entities never change.
VALUES: dict[str, tuple[Any, str]] = {
    "bc-dofs": (_once("bc", "base", dofs=([1, 1, 1], [0, 0, 1])),
                "bc 'C': declares dofs=(0, 0, 1), but dofs=(1, 1, 1) at iteration 0"),
    "coupling-master": (
        _once("kinematic_coupling", *SIDES, master_point=((1, 0, 0), (1, 0.5, 0.5))),
        "kinematic_coupling 'C': declares master_point=(1, 0.5, 0.5), but "
        "master_point=(1, 0, 0) at iteration 0"),
    "distributing-master": (
        _once("distributing_coupling", *SIDES, master_point=((1, 0, 0), (1, 0.5, 0.5))),
        "distributing 'C': declares master_point="),
    "body-master": (_once("rigid_body", *SIDES, master_point=((1, 0, 0), (1, 0.5, 0.5))),
                    "rigid_body 'C': declares master_point="),
    "diaphragm-master": (
        _once("rigid_diaphragm", "base", "cap_base", master_point=((0, 0, 0), (0.5, 0.5, 0))),
        "rigid_diaphragm 'C': declares master_point="),
    "link-type": (_once("rigid_link", *SIDES, link_type=("beam", "rod")),
                  "rigid_link 'C': declares link_type='rod'"),
    "equal-dofs": (_once("equal_dof", *SIDES, dofs=([1, 2, 3], [1])),
                   "equal_dof 'C': declares dofs=(1,), but dofs=(1, 2, 3) at iteration 0"),
    "mixed-pairs": (_once("equal_dof_mixed", *SIDES, dof_pairs=([(1, 1)], [(1, 2)])),
                    "equal_dof_mixed 'C': declares dof_pairs=((1, 2),), but"),
    "tie-dofs": (_once("tie", *SIDES, dofs=([1, 2, 3], [1])), "tie 'C': declares dofs=(1,)"),
    "penalty-stiffness": (_once("penalty", *SIDES, stiffness=(1e10, 1e6)),
                          "penalty 'C': declares stiffness=1000000.0"),
    "surface-value": (
        _once("surface", "cap_end", disp_xyz=((0.1, 0, 0), (0.3, 0, 0))),
        "face_sp 'C' (pattern 'default'): declares disp_xyz=(0.3, 0, 0), but "
        "disp_xyz=(0.1, 0, 0) at iteration 0"),
    "surface-dofs": (_once("surface", "cap_end", dofs=([1, 1, 1], [1, 0, 0])),
                     "face_sp 'C' (pattern 'default'): declares dofs=(1, 0, 0)"),
    "point-value": (_once("point", "cap_end", values=((0.1, 0, 0), (0.3, 0, 0))),
                    "point_sp 'C' (pattern 'default'): declares values=(0.3, 0, 0)"),
}


@pytest.mark.parametrize("label", sorted(VALUES))
def test_a_declared_value_that_changes_breaks_inv2(tmp_path, label) -> None:
    """ADR 0136 INV-2: any difference but a pair or node count fails. A
    support that loses degrees of freedom, a coupling moved to another master
    node and another prescribed displacement keep their entities, so only the
    declared values show them."""
    declare, named = VALUES[label]
    with pytest.raises(InvariantBroken) as info:
        drive(tmp_path, kinds_build(declare), max_iter=2, study="kinds")
    (change,) = info.value.changes
    assert info.value.k == 1 and change.startswith(named), change


def test_an_interface_law_that_changes_breaks_inv2(tmp_path) -> None:
    def declare(g: Any, k: int) -> None:
        g.constraints.interface(
            *SIDES, normal=NormalLaw(kind="ent", k_per_area=1e6 if k else 1e9),
            tangential=TangentialLaw(kind="epp", k_per_area=1e8, tau_b=2.5e5), name="C")
    with pytest.raises(InvariantBroken, match=r"interface 'C': declares normal=NormalLaw"):
        drive(tmp_path, kinds_build(declare), max_iter=2, study="kinds")


def test_declared_values_are_copies_compared_by_value(tmp_path) -> None:
    """An array declared again with the same numbers passes, and a list the
    build changes in place between two sessions is still caught."""
    def arrays(g: Any, k: int) -> None:
        g.constraints.kinematic_coupling(*SIDES, dofs=[1, 2, 3], name="C",
                                         master_point=np.array([1.0, 0.0, 0.0]))
    drive(tmp_path, kinds_build(arrays), max_iter=2, study="arrays")

    shared = [1, 2, 3]

    def mutated(g: Any, k: int) -> None:
        if k:
            shared.remove(3)
        g.constraints.kinematic_coupling(*SIDES, dofs=shared, name="C")
    with pytest.raises(InvariantBroken, match=r"'C': declares dofs=\(1, 2\), but"):
        drive(tmp_path, kinds_build(mutated), max_iter=2, study="mutated")


def test_every_declaration_store_has_an_inv2_policy() -> None:
    """The census reads or refuses every store a
    session declares into, and knows every constraint def type; a new store
    or type fails here until it is placed."""
    from apeGmsh.core._declarations import _PROVENANCE_FAMILY
    from apeGmsh.core.ConstraintsComposite import ConstraintsComposite
    assert set(STORES) == set(_PROVENANCE_FAMILY)
    stores = ConstraintsComposite._DECLARATION_STORES
    assert set(_ROLES) == set(stores["constraint_defs"]) | set(stores["interface_defs"])


def test_each_store_keeps_its_inv2_policy() -> None:
    """The ratchet pins each store's composite and policy, not only the key
    set (Fable review of c96c6eff): a refused store flipped to checked would
    read as if the census resolved it. Masses are checked (owner ruling,
    #3211), and so are the levels and grid lines of g.building (card
    amendment 6); contact, embed, reinforce and rebar are refused (D5)."""
    assert STORES == {
        "constraint_defs": ("constraints", "checked"),
        "_bc_defs": ("constraints", "checked"),
        "interface_defs": ("constraints", "checked"),
        "contact_defs": ("constraints", "refused"),
        "contact_plane_defs": ("constraints", "refused"),
        "load_defs": ("loads", "checked"),
        "disp_defs": ("displacements", "checked"),
        "node_defs": ("decoupled_nodes", "checked"),
        "node_set_defs": ("decoupled_nodes", "checked"),
        "embed_defs": ("embed", "refused"),
        "reinforce_defs": ("reinforce", "refused"),
        "placements": ("rebar", "refused"),
        "_emit_members": ("rebar", "refused"),
        "mass_defs": ("masses", "checked"),
        "level_defs": ("building", "checked"),
        "grid_defs": ("building", "checked"),
    }


@pytest.fixture
def session():
    g = Session(model_name="census", verbose=False, _artifacts=False)
    g.begin()
    try:
        yield g
    finally:
        g.end()


NO_ELEMENT_LOADS = SimpleNamespace(elements=SimpleNamespace(loads=()))


@pytest.mark.parametrize("store", sorted(s for s, (_, policy) in STORES.items()
                                         if policy == "refused"))
def test_a_declaration_inv2_cannot_check_is_refused(session, store) -> None:
    composite = STORES[store][0]
    getattr(getattr(session, composite), store).append(SimpleNamespace())
    with pytest.raises(AdaptRefused) as info:
        census(session, NO_ELEMENT_LOADS)
    assert info.value.reason == "unchecked-declaration"
    assert f"g.{composite} holds 1 declaration(s)" in str(info.value)


def test_a_constraint_type_the_census_does_not_know_is_refused(session) -> None:
    class Foreign(EqualDOFDef):
        pass

    session.constraints.constraint_defs.append(
        Foreign(master_label="a", slave_label="b", name="X"))
    with pytest.raises(AdaptRefused) as info:
        census(session, NO_ELEMENT_LOADS)
    assert info.value.reason == "constraint-kind" and "Foreign" in str(info.value)


def _two_boxes(g: Any) -> tuple[int, int]:
    soil = g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
    cap = g.model.geometry.add_box(1, 0, 0, 1, 1, 1)
    g.model.sync()
    g.mesh.structured.set_transfinite([(3, soil), (3, cap)], n=3)
    g.mesh.generation.generate(3)
    return soil, cap


def test_a_constraint_on_parts_names_the_part_entities(session) -> None:
    """A part name resolves to the part's entities (the resolver's node_map
    comes first), even when a physical group of the same name holds another
    face, which the shared label/PG resolver would return instead."""
    soil, cap = _two_boxes(session)
    session.parts.register("soilpart", [(3, soil)])
    session.parts.register("cappart", [(3, cap)])
    session.physical.add(2, [_face(soil, 0, 0.0)], name="soilpart")
    session.constraints.equal_dof("soilpart", "cappart", dofs=[1, 2, 3], name="EQ")
    decl = census(session, session.mesh.queries.get_fem_data()).declarations[
        _key("equal_dof", "EQ")]
    assert decl.entities == {("master", 3, soil), ("slave", 3, cap)}
    assert decl.records == 9  # the 3 x 3 co-located nodes of the shared face


def test_explicit_entities_win_over_the_label(session) -> None:
    soil, cap = _two_boxes(session)
    side = _face(soil, 0, 1.0)
    session.physical.add(3, [soil], name="soil")
    session.physical.add(2, [_face(cap, 0, 1.0)], name="cap_side")
    session.constraints.tie("soil", "cap_side", master_entities=[(2, side)],
                            dofs=[1, 2, 3], name="T")
    decl = census(session, session.mesh.queries.get_fem_data()).declarations[
        _key("tie", "T")]
    assert ("master", 2, side) in decl.entities
    assert not any(e[:2] == ("master", 3) for e in decl.entities)


def test_a_decoupled_node_side_is_named_by_its_label(session) -> None:
    """A g.decouple_node label is no geometric entity: the census names it
    and says where it is, as the resolver binds that node before any part or label lookup."""
    soil, cap = _two_boxes(session)
    session.physical.add(2, [_face(cap, 0, 2.0)], name="cap_end")
    session.decouple_node(coords=(3, 0.5, 0.5), label="anchor")
    session.constraints.kinematic_coupling("anchor", "cap_end", name="K")
    decl = census(session, session.mesh.queries.get_fem_data()).declarations[
        _key("kinematic_coupling", "K")]
    assert ("master", "decoupled", "anchor", 3.0, 0.5, 0.5) in decl.entities
    assert decl.records == 1


def test_broker_records_no_declaration_owns_fail_by_name(session) -> None:
    soil, cap = _two_boxes(session)
    session.physical.add(2, [_face(soil, 0, 1.0)], name="soil_side")
    session.physical.add(2, [_face(cap, 0, 1.0)], name="cap_side")
    session.constraints.equal_dof("soil_side", "cap_side", dofs=[1, 2, 3], name="EQ")
    fem = session.mesh.queries.get_fem_data()
    session.constraints.constraint_defs.clear()
    taken = census(session, fem)
    assert not taken.declarations[_key("equal_dof", "EQ")].declared
    with pytest.raises(InvariantBroken, match=r"equal_dof 'EQ': 9 record\(s\) in the broker"):
        compare(None, taken, 0, load_rtol=1e-6)


def test_a_load_kind_inv2_cannot_sum_is_refused(session) -> None:
    session.loads.load_defs.append(SimpleNamespace(kind="thermal", pattern="p", name="T"))
    with pytest.raises(AdaptRefused) as info:
        census(session, NO_ELEMENT_LOADS)
    assert info.value.reason == "load-kind" and "'thermal'" in str(info.value)


def test_an_interface_names_its_physical_group_not_a_label_of_that_name(session) -> None:
    """An interface resolves a name as a part, else a physical group
    (_entities_for_label); a g.labels label of the same name on another face
    is not what its pairs were built on."""
    soil, cap = _two_boxes(session)
    side, far = _face(soil, 0, 1.0), _face(soil, 0, 0.0)
    session.physical.add(2, [side], name="face")
    session.labels.add(2, [far], name="face")
    session.physical.add(2, [_face(cap, 0, 1.0)], name="skin")
    session.constraints.interface(
        "face", "skin", normal=NormalLaw(kind="ent", k_per_area=1e9),
        tangential=TangentialLaw(kind="epp", k_per_area=1e8, tau_b=2.5e5), name="I")
    decl = census(session, session.mesh.queries.get_fem_data()).declarations[
        _key("interface", "I")]
    assert ("master", 2, side) in decl.entities and ("master", 2, far) not in decl.entities
    assert decl.records == 9


def test_a_declaration_empty_at_iteration_0_stops_the_driver(tmp_path, monkeypatch) -> None:
    """Emptiness is checked by the driver at k = 0 too, before the archive."""
    from apeGmsh.adapt import _driver

    def empty(g: Any, fem: Any) -> DeclarationCensus:
        return _census(_decl(records=0))

    monkeypatch.setattr(_driver, "census", empty)
    with pytest.raises(InvariantBroken) as info:
        drive(tmp_path, kinds_build(lambda g, k: None), max_iter=2, study="kinds")
    assert info.value.k == 0 and "resolves empty" in info.value.changes[0]
    assert not (tmp_path / "kinds-k0.h5").exists()


def test_compare_lists_every_change() -> None:
    with pytest.raises(InvariantBroken) as info:
        compare(_census(_decl("tie", "A", pattern=None), _decl("interface", "B", pattern=None)),
                _census(_decl("tie", "A", pattern=None,
                              entities=frozenset({("master", 2, 2)}))), 3, load_rtol=1e-6)
    assert info.value.k == 3 and len(info.value.changes) == 2
    assert "at iteration 2" in str(info.value)


# -- decoupled nodes and node sets (fix round 2) --------------------------------
#
# The closed forms: a set on a face of an n-node transfinite grid has n x n
# nodes, and with tie_dofs as many equal_dof records.

def _outward(p: np.ndarray) -> np.ndarray:
    """Offsets of 0.1 away from the mean of the squared coordinates: a value
    that depends on the whole array, so on the mesh."""
    d = p - (p ** 2).mean(axis=0) + np.array([0.0, 0.0, 1.0])
    return 0.1 * d / np.linalg.norm(d, axis=1)[:, None]


def _anchored(verb: str, **at: Any):
    """A coupling whose master is a g.decouple_node placed by ``at``."""
    ((field, (first, then)),) = at.items()

    def declare(g: Any, k: int) -> None:
        for x in (2.0, 9.0):
            g.model.geometry.add_point(x, 5.0, 5.0, label=f"p{x:.0f}")
        g.decouple_node(label="anchor", **{field: then if k else first})
        getattr(g.constraints, verb)("anchor", "cap_side", name="C")
    return declare


def _node_set(source: Any = ("base", "base"), **values: Any):
    """A labelled node set on ``source[k]``; each value is a (k = 0, after) pair."""
    def declare(g: Any, k: int) -> None:
        g.decouple_node_set(source[k > 0], label="gnd",
                            **{f: pair[k > 0] for f, pair in values.items()})
    return declare


@pytest.mark.parametrize("verb, kind", [("kinematic_coupling", "kinematic_coupling"),
                                        ("distributing_coupling", "distributing")])
@pytest.mark.parametrize("at", [{"coords": ((2, 5, 5), (9, 5, 5))},
                                {"point": ("p2", "p9")}], ids=["coords", "point"])
def test_a_coupling_moved_to_another_decoupled_master_breaks_inv2(
        tmp_path, verb, kind, at) -> None:
    """The reviewer's reproducer: g.decouple_node is the other way to give a
    coupling its reference node, so moving it is moving the constraint. Both
    are named, with both places."""
    with pytest.raises(InvariantBroken) as info:
        drive(tmp_path, kinds_build(_anchored(verb, **at)), max_iter=2, study="kinds")
    side, node = info.value.changes
    assert side == (
        f"{kind} 'C': resolves on different entities than at iteration 0: "
        f"lost ('master', 'decoupled', 'anchor', 2.0, 5.0, 5.0); "
        f"gained ('master', 'decoupled', 'anchor', 9.0, 5.0, 5.0)")
    assert node == ("g.decouple_node labelled 'anchor': lost coords=(2.0, 5.0, 5.0); "
                    "gained coords=(9.0, 5.0, 5.0)")


def test_a_point_that_moves_under_its_tag_moves_its_decoupled_node(tmp_path) -> None:
    def declare(g: Any, k: int) -> None:
        g.model.geometry.add_point(9.0 if k else 2.0, 5.0, 5.0, label="p")
        g.decouple_node(point="p", label="anchor")
    with pytest.raises(InvariantBroken, match=r"'anchor': lost coords=\(2\.0, 5\.0, 5\.0\)"):
        drive(tmp_path, kinds_build(declare), max_iter=2, study="kinds")


SET = "g.decouple_node_set('base') labelled 'gnd': "


@pytest.mark.parametrize("declare, named", [
    (_node_set(offset=((0, 0, 0), (0, 0, -5))),
     SET + "lost offset=(0.0, 0.0, 0.0), tie_dofs=None on (2, "),
    (_node_set(tie_dofs=([1, 2, 3], [1])),
     SET + "lost offset=(0.0, 0.0, 0.0), tie_dofs=(1, 2, 3) on (2, "),
    (_node_set(tie_dofs=([1, 2, 3], None)),
     SET + "lost offset=(0.0, 0.0, 0.0), tie_dofs=(1, 2, 3) on (2, "),
    (_node_set(source=("base", "cap_base")), SET + "1 declared, now 0: lost offset="),
    (_node_set(offset=(_outward, lambda p: 2 * _outward(p))),
     SET + "the offset callable returns ("),
    (_node_set(offset=(_outward, (0, 0, -1))), SET + "lost offset=<callable>, "),
    (_node_set(offset=(_outward, lambda p: _outward(p) if len(p) == 16 else p[:1])),
     SET + "the offset callable returns shape (1, 3) on the source coordinates of "
           "iteration 0, not (9, 3)"),
    (_node_set(offset=(_outward, lambda p: _outward(p) + np.zeros((16, 3)))),
     SET + "the offset callable raised ValueError"),
], ids=["offset", "tie_dofs", "untied", "source", "callable", "callable-to-triple",
        "callable-shape", "callable-raises"])
def test_a_decoupled_node_set_that_changes_breaks_inv2(tmp_path, declare, named) -> None:
    with pytest.raises(InvariantBroken) as info:
        drive(tmp_path, kinds_build(declare, n=lambda k: 4 if k else 3), max_iter=2,
              study="kinds")
    assert info.value.k == 1 and info.value.changes[0].startswith(named), info.value.changes


def test_a_node_set_whose_source_name_moves_to_another_face_breaks_inv2(tmp_path) -> None:
    def declare(g: Any, k: int) -> None:
        soil = min(t for _, t in gmsh.model.getEntities(3))
        g.physical.add(2, [_face(soil, 1, 1.0 if k else 0.0)], name="springs")
        g.decouple_node_set("springs", label="gnd")
    with pytest.raises(InvariantBroken) as info:
        drive(tmp_path, kinds_build(declare), max_iter=2, study="kinds")
    (change,) = info.value.changes
    assert change.startswith("g.decouple_node_set('springs') labelled 'gnd': lost offset=")


def test_an_offset_callable_that_reads_a_changed_variable_breaks_inv2(tmp_path) -> None:
    """The callable of iteration 0 is never asked again: it would read the
    variable's new value and agree. Its recorded offsets are compared."""
    depth = {}

    def declare(g: Any, k: int) -> None:
        depth["z"] = -5.0 if k else -1.0
        g.decouple_node_set("base", label="gnd",
                            offset=lambda p: np.full_like(p, depth["z"]))
    with pytest.raises(InvariantBroken, match="the offset callable returns"):
        drive(tmp_path, kinds_build(declare), max_iter=2, study="kinds")


@pytest.mark.parametrize("label", ["gnd", None, "C"])
def test_a_tied_node_set_passes_a_refinement(tmp_path, taken, label) -> None:
    """The reviewer's reproducer: the equal_dof records of tie_dofs belong to
    their set, whatever its label, also when an equal_dof constraint has the
    set's label for a name. That constraint counts its own records only."""
    def declare(g: Any, k: int) -> None:
        g.decouple_node_set("base", offset=(0, 0, -0.1), label=label, tie_dofs=[1, 2, 3])
        g.constraints.equal_dof(*SIDES, dofs=[1, 2, 3], name="C")
    _, fems = drive(tmp_path, kinds_build(declare, n=lambda k: 4 if k else 3), max_iter=2,
                    study="kinds")
    for fem, census_k, n in zip(fems, taken, (3, 4)):
        assert len(list(fem.nodes.constraints)) == 2 * n * n
        assert set(census_k.declarations) == {_key("equal_dof", "C")}
        assert census_k.declarations[_key("equal_dof", "C")].records == n * n
        ((decl, count),) = census_k.decoupled.items()
        assert (decl.source, decl.label, decl.at, decl.tie_dofs, count) == (
            "base", label, (0.0, 0.0, -0.1), (1, 2, 3), 1)
        assert [dim for dim, _ in decl.entities] == [2]


def test_correct_decoupled_declarations_pass_a_refinement(tmp_path) -> None:
    """A lambda written inside build is a new object on every session, and its
    offsets may depend on the mesh through the array it gets; unlabelled nodes
    may come in another order; equal unlabelled sets may repeat."""
    def declare(g: Any, k: int) -> None:
        g.decouple_node_set("base", offset=lambda p: _outward(p), label="gnd")
        g.decouple_node_set("base", offset=lambda p: _outward(p), label="gnd")
        g.decouple_node_set("cap_base")
        g.decouple_node_set("cap_base")
        for x in ((7.0, 8.0, 8.0) if k else (8.0, 7.0, 8.0)):
            g.decouple_node(coords=(x, 0, 0))
        g.model.geometry.add_point(2, 5, 5, label="p")
        g.decouple_node(point="p", label="anchor")
        g.constraints.kinematic_coupling("anchor", "cap_side", name="C")
    study, _ = drive(tmp_path, kinds_build(declare, n=lambda k: 4 if k else 3),
                     max_iter=2, study="kinds")
    assert len(study.history) == 2


def test_an_unlabelled_decoupled_node_that_moves_breaks_inv2(tmp_path) -> None:
    def declare(g: Any, k: int) -> None:
        for x in (7.0, 9.0 if k else 8.0):
            g.decouple_node(coords=(x, 0, 0))
    with pytest.raises(InvariantBroken) as info:
        drive(tmp_path, kinds_build(declare), max_iter=2, study="kinds")
    assert info.value.changes == (
        "g.decouple_node labelled None: lost coords=(8.0, 0.0, 0.0); "
        "gained coords=(9.0, 0.0, 0.0)",)


def test_one_of_two_equal_node_sets_dropped_breaks_inv2(tmp_path) -> None:
    def declare(g: Any, k: int) -> None:
        for _ in range(1 if k else 2):
            g.decouple_node_set("base")
    with pytest.raises(InvariantBroken, match="labelled None: 2 declared, now 1: lost offset="):
        drive(tmp_path, kinds_build(declare), max_iter=2, study="kinds")


def test_a_node_set_names_its_label_before_a_group_of_that_name(session) -> None:
    """The factory takes a source name as a label first, then as a group."""
    soil, _ = _two_boxes(session)
    low, high = _face(soil, 2, 0.0), _face(soil, 2, 1.0)
    session.labels.add(2, [low], name="springs")
    session.physical.add(2, [high], name="springs")
    session.decouple_node_set("springs")
    fem = session.mesh.queries.get_fem_data()
    ((decl, _),) = census(session, fem).decoupled.items()
    assert decl.entities == {(2, low)}
    xyz = dict(zip((int(t) for t in fem.nodes.ids), fem.nodes.coords))
    (sdef,) = session.decoupled_nodes.node_set_defs
    assert {float(xyz[t][2]) for t in sdef.source_ids} == {0.0}


@pytest.mark.parametrize("change", ["tie_dofs", "tags"])
def test_ties_the_broker_does_not_hold_as_declared_are_refused(session, change) -> None:
    """A set owns an equal_dof record by its two nodes and its dofs, not by
    its label, and every tie it declares must be in the broker."""
    soil, _ = _two_boxes(session)
    session.physical.add(2, [_face(soil, 2, 0.0)], name="base")
    sdef = session.decouple_node_set("base", label="gnd", tie_dofs=[1, 2, 3])
    fem = session.mesh.queries.get_fem_data()
    assert not census(session, fem).declarations
    sdef.tie_dofs = (1,) if change == "tie_dofs" else sdef.tie_dofs
    sdef.tags = sdef.tags[::-1] if change == "tags" else sdef.tags
    with pytest.raises(AdaptRefused) as info:
        census(session, fem)
    assert info.value.reason == "decoupled-census"
    missing = 9 if change == "tie_dofs" else 8  # the middle of 9 pairs keeps its node
    assert f"but {missing} of the equal_dof record(s)" in str(info.value)


def test_a_moment_on_a_face_is_not_seen_by_inv2(tmp_path, taken) -> None:
    """A documented limit, not a wish: force_resultant_center_mass(moment=...)
    resolves to nodal forces that sum to zero with no nodal moment, so a
    moment that triples passes. If this test fails because the moment is now
    held, remove the limit from converge's docstring and the changelog."""
    def declare(g: Any, k: int) -> None:
        g.loads.surface.force_resultant_center_mass(
            "cap_end", moment=(0, 15.0 if k else 5.0, 0), name="M")
    _, fems = drive(tmp_path, kinds_build(declare), max_iter=2, study="kinds")
    for fem, census_k, about_y in zip(fems, taken, (5.0, 15.0)):
        (load,) = census_k.declarations.values()
        assert np.allclose(load.force + load.moment, 0.0, atol=1e-9)
        xyz = dict(zip((int(t) for t in fem.nodes.ids), np.asarray(fem.nodes.coords)))
        torque = sum(np.cross(xyz[int(r.node_id)], r.force_xyz) for r in fem.nodes.loads)
        assert torque == pytest.approx((0.0, about_y, 0.0), abs=1e-9)


# -- masses (owner ruling, #3211: "Check masses") -------------------------------
#
# The closed forms: a unit cube of density 2 holds mass 2, and a unit face of
# areal density 3 holds 3, at any mesh; a point mass of 1 on a face of an
# n-node transfinite grid is n x n nodes of 1.

def _masses(declare, n: Any = lambda k: 3):
    def declarations(g: Any, k: int) -> None:
        declare(g, k)
    return kinds_build(declarations, n)


def test_a_mass_whose_total_is_fixed_passes_a_refinement(tmp_path, taken) -> None:
    def declare(g: Any, k: int) -> None:
        g.masses.volume("soil", density=2.0, name="rho")
        g.masses.surface("base", areal_density=3.0, name="slab")

    drive(tmp_path, _masses(declare, lambda k: 3 if k == 0 else 5), max_iter=2,
          study="mass")
    for c in taken:
        rho = c.declarations[_key("volume_mass", "rho")]
        slab = c.declarations[_key("surface_mass", "slab")]
        assert rho.force == pytest.approx((2.0, 2.0, 2.0))
        assert slab.force == pytest.approx((3.0, 3.0, 3.0))
        # The gross is sum |m_i| of the nodal mass vectors (mx, my, mz):
        # sqrt(3) times the scalar total, never one component of the net.
        assert rho.gross[0] == pytest.approx(2.0 * math.sqrt(3.0))
        assert slab.gross[0] == pytest.approx(3.0 * math.sqrt(3.0))
        assert rho.entities == {("target", 3, 1)}
    # 3 x 3 x 3 nodes, then 5 x 5 x 5; the face 3 x 3, then 5 x 5.
    assert [c.declarations[_key("volume_mass", "rho")].records for c in taken] == [27, 125]
    assert [c.declarations[_key("surface_mass", "slab")].records for c in taken] == [9, 25]


def test_a_point_mass_whose_total_scales_with_the_node_count_is_refused(tmp_path) -> None:
    """A point mass is per node: on a face it grows from 9 to 25 under
    refinement (Fable review of c96c6eff), and fails as a point load does."""
    with pytest.raises(InvariantBroken) as info:
        drive(tmp_path, _masses(lambda g, k: g.masses.point("base", mass=1.0, name="M"),
                                lambda k: 3 if k == 0 else 5),
              max_iter=2, load_rtol=0.5, study="mass")
    (named,) = info.value.changes
    assert named.startswith("mass 'M' (point): total mass (9.0, 9.0, 9.0) at iteration 0, "
                            "now (25.0, 25.0, 25.0)"), named


@pytest.mark.parametrize("density, rtol, fails", [
    (2.02, 0.05, False), (2.2, 0.05, True), (2.2, 0.12, False)])
def test_a_mass_total_is_held_to_load_rtol_of_iteration_0(
        tmp_path, density, rtol, fails) -> None:
    """1 % of the gross passes at load_rtol = 5 %, 10 % fails, and passes
    at 12 %: the change |d(mx, my, mz)| = 0.2 sqrt(3) over the gross
    sum |m_i| = 2 sqrt(3) is 10 %. A gross taken from one component (2)
    would read 17 % and refuse it (Fable review of 4f95e0cd)."""
    def declare(g: Any, k: int) -> None:
        g.masses.volume("soil", density=2.0 if k == 0 else density, name="rho")

    build = _masses(declare)
    if not fails:
        drive(tmp_path, build, max_iter=2, load_rtol=rtol, study="mass")
        return
    with pytest.raises(InvariantBroken) as info:
        drive(tmp_path, build, max_iter=2, load_rtol=rtol, study="mass")
    (named,) = info.value.changes
    assert named.startswith("mass 'rho' (volume): total mass"), named


@pytest.mark.parametrize("damage, expected", [
    ("dropped", "mass 'rho' (volume): declared at iteration 0, not declared now"),
    ("moved", "mass 'rho' (volume): resolves on different entities than at iteration 0"),
])
def test_a_mass_dropped_or_moved_breaks_inv2(tmp_path, damage, expected) -> None:
    """Moved to the cap, a unit cube too: the same total on other entities."""
    def declare(g: Any, k: int) -> None:
        if k == 0 or damage == "moved":
            g.masses.volume("soil" if k == 0 else "cap", density=2.0, name="rho")

    with pytest.raises(InvariantBroken) as info:
        drive(tmp_path, _masses(declare), max_iter=2, study="mass")
    (named,) = info.value.changes
    assert named.startswith(expected), named


def test_a_fixed_rotary_inertia_is_held_as_its_nodal_sum(tmp_path) -> None:
    """A point mass on a free vertex with rotational=(1, 1, 1), then (1.2,
    1.2, 1.2): the mass is unchanged and the rotary inertia moves 20 %."""
    state = {"k": -1}

    def build(g: Any, field: Any) -> None:
        state["k"] += 1
        box = g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
        pt = gmsh.model.occ.addPoint(3.0, 0.5, 0.5)
        g.model.sync()
        g.mesh.structured.set_transfinite([(3, box)], n=3)
        g.mesh.generation.generate(3)
        g.physical.add(0, [pt], name="ref")
        g.masses.point("ref", mass=3.0, name="M",
                       rotational=(1.0,) * 3 if state["k"] == 0 else (1.2,) * 3)

    with pytest.raises(InvariantBroken) as info:
        drive(tmp_path, build, max_iter=2, load_rtol=0.05, study="mass")
    (named,) = info.value.changes
    assert named.startswith("mass 'M' (point): total rotary inertia (1.0, 1.0, 1.0) at "
                            "iteration 0, now (1.2, 1.2, 1.2)"), named


def test_a_fixed_rotational_on_a_distributed_mass_scales_with_the_mesh(tmp_path) -> None:
    """The resolver adds a fixed ``rotational=`` at the four nodes of every
    quadrilateral of the face: 4 elements give 16, and 16 give 64, while the
    mass stays 3. The raw nodal sum is refused, like a point mass."""
    def declare(g: Any, k: int) -> None:
        g.masses.surface("base", areal_density=3.0, rotational=(1.0, 1.0, 1.0), name="slab")

    with pytest.raises(InvariantBroken) as info:
        drive(tmp_path, _masses(declare, lambda k: 3 if k == 0 else 5), max_iter=2,
              load_rtol=0.5, study="mass")
    (named,) = info.value.changes
    assert named.startswith("mass 'slab' (surface): total rotary inertia (16.0, 16.0, 16.0) "
                            "at iteration 0, now (64.0, 64.0, 64.0)"), named


def test_the_census_splits_the_brokers_masses_by_declaration(session) -> None:
    """Two masses on shared nodes merge per node in the broker; the census
    resolves each on its own, and their totals add up to the broker's."""
    _two_boxes(session)
    session.physical.add(3, [1], name="soil")
    session.physical.add(2, [_face(1, 2, 0.0)], name="base")
    session.masses.volume("soil", density=2.0, name="rho")
    session.masses.surface("base", areal_density=3.0, name="slab")
    fem = session.mesh.queries.get_fem_data()
    taken = census(session, fem)
    assert taken.declarations[_key("volume_mass", "rho")].force == pytest.approx((2.0,) * 3)
    assert taken.declarations[_key("surface_mass", "slab")].force == pytest.approx((3.0,) * 3)
    broker = np.sum([r.mass for r in fem.nodes.masses], axis=0)
    assert broker[:3] == pytest.approx((5.0,) * 3)


def test_masses_the_census_cannot_attribute_to_the_broker_are_refused(session) -> None:
    """A mass declared after the broker was built is not in its totals: the
    per-declaration split no longer adds up, and the census refuses it."""
    _two_boxes(session)
    session.physical.add(3, [1], name="soil")
    session.physical.add(2, [_face(1, 2, 0.0)], name="base")
    session.masses.volume("soil", density=2.0, name="rho")
    fem = session.mesh.queries.get_fem_data()
    session.masses.surface("base", areal_density=3.0, name="slab")
    with pytest.raises(AdaptRefused) as info:
        census(session, fem)
    assert info.value.reason == "mass-census"


def test_a_mass_type_the_census_does_not_know_is_refused(session) -> None:
    from apeGmsh._kernel.defs.masses import PointMassDef

    class Foreign(PointMassDef):
        pass

    _two_boxes(session)
    fem = session.mesh.queries.get_fem_data()
    session.masses.mass_defs.append(Foreign(target="soil", mass=1.0, name="X"))
    with pytest.raises(AdaptRefused) as info:
        census(session, fem)
    assert info.value.reason == "mass-kind" and "Foreign" in str(info.value)


def test_two_masses_inv2_cannot_tell_apart_are_refused(session) -> None:
    _two_boxes(session)
    session.physical.add(3, [1], name="soil")
    session.physical.add(3, [2], name="cap")
    session.masses.volume("soil", density=2.0)
    session.masses.volume("cap", density=2.0)
    with pytest.raises(AdaptRefused) as info:
        census(session, session.mesh.queries.get_fem_data())
    assert info.value.reason == "ambiguous-declaration"


@pytest.mark.parametrize("reduction", ["lumped", "consistent"])
def test_an_iteration_with_every_mass_kind(tmp_path, taken, reduction) -> None:
    """The driver takes one adaptive iteration (3, then 5 nodes per side) with
    a point, a line, a surface and a volume mass. The census calls the private
    resolvers of ``MassesComposite`` (``_DISPATCH``), so a change of their
    signature fails here. By hand: 5 at a corner, 4 per length on a unit edge,
    3 per area on a unit face and 2 per volume in a unit cube."""
    totals = {"point": 5.0, "line": 4.0, "surface": 3.0, "volume": 2.0}
    assert {f"{kind}_mass" for kind in totals} == _MASS_KINDS

    def declare(g: Any, k: int) -> None:
        eps = 1e-6
        ((_, edge),) = gmsh.model.getEntitiesInBoundingBox(
            -eps, -eps, -eps, 1 + eps, eps, eps, dim=1)
        g.physical.add(0, [_point(0, 0, 0)], name="corner")
        g.physical.add(1, [edge], name="edge")
        g.masses.point("corner", mass=5.0, name="M", reduction=reduction)
        g.masses.line("edge", linear_density=4.0, name="M", reduction=reduction)
        g.masses.surface("base", areal_density=3.0, name="M", reduction=reduction)
        g.masses.volume("soil", density=2.0, name="M", reduction=reduction)

    study, fems = drive(tmp_path, _masses(declare, lambda k: 3 + 2 * k), max_iter=2,
                        study="mass")
    assert len(study.history) == 2
    for c, fem, records in zip(taken, fems, [(1, 3, 9, 27), (1, 5, 25, 125)]):
        for (kind, total), n in zip(totals.items(), records):
            decl = c.declarations[_key(f"{kind}_mass", "M")]
            assert decl.force == pytest.approx((total,) * 3), kind
            assert decl.records == n, kind
        broker = np.sum([r.mass for r in fem.nodes.masses], axis=0)
        assert broker[:3] == pytest.approx((sum(totals.values()),) * 3)


def _bare_edges(g: Any) -> tuple[int, int]:
    """Mesh a unit box, and take the elements off two of its edges."""
    box = g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
    g.model.sync()
    g.mesh.structured.set_transfinite([(3, box)], n=3)
    g.mesh.generation.generate(3)
    one, two = (tag for _, tag in gmsh.model.getEntities(1)[:2])
    for tag in (one, two):
        gmsh.model.mesh.removeElements(1, tag)
    return one, two


def _may_miss(caught: Any) -> list[str]:
    """The targets the caught ``TargetWithoutElementsWarning`` s name."""
    return [str(w.message).split(":")[0] for w in caught
            if w.category is TargetWithoutElementsWarning]


def test_a_mass_that_may_miss_nodes_warns_once_per_iteration(tmp_path) -> None:
    """The broker resolves the masses and the census does so again: the user
    reads each warning once per mesh, not twice."""
    names: list[str] = []

    def build(g: Any, field: Any) -> None:
        for tag in _bare_edges(g):
            g.masses.point(tag=[(1, tag)], mass=1.0, name=f"M{tag}")
            names.append(f"Mass target [(1, {tag})]")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        drive(tmp_path, build, max_iter=2, study="mass")
    assert len(names) == 4 and _may_miss(caught) == names


def test_a_warning_only_the_census_gives_is_not_lost(session, monkeypatch) -> None:
    """A warning of another category passes, as an error under an ``error``
    filter. So does the missing-nodes warning of a mass declared after the
    broker was built, which the census alone resolves (and refuses)."""
    one, two = _bare_edges(session)
    masses = session.masses
    masses.point(tag=[(1, one)], mass=1.0, name="M1")
    with pytest.warns(TargetWithoutElementsWarning):
        fem = session.mesh.queries.get_fem_data()

    resolve = type(masses)._resolve_point

    def noisy(self: Any, *args: Any) -> Any:
        warnings.warn("only here", RuntimeWarning)
        return resolve(self, *args)

    with monkeypatch.context() as patch:
        patch.setattr(type(masses), "_resolve_point", noisy)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            census(session, fem)
        assert [(w.category, str(w.message)) for w in caught] == [
            (RuntimeWarning, "only here")]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(RuntimeWarning, match="only here"):
                census(session, fem)

    masses.mass_defs.append(dataclasses.replace(
        masses.mass_defs[0], target=[(1, two)], name="M2"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(AdaptRefused) as info:
            census(session, fem)
    assert info.value.reason == "mass-census"
    assert f"Mass target [(1, {two})]" in _may_miss(caught)


# -- g.building: levels and grid lines (card amendment 6) ------------------------

def _building(g: Any, *, top: float = 7.0, base: str = "Base", x: float = 0.0,
              family: str = "letters", tol: Optional[float] = None, levels: bool = True,
              grid: bool = True) -> None:
    if levels:
        g.building.levels([0.0, 3.5, top], names=[base, "L1", "Roof"], tol=tol)
    if grid:
        g.building.grid("A", (x, 0.0), (x, 30.0), family=family)


def test_the_same_levels_and_grid_lines_pass_a_refinement(tmp_path, taken) -> None:
    drive(tmp_path, kinds_build(lambda g, k: _building(g), lambda k: 3 + 2 * k), max_iter=2,
          study="bld")
    for c in taken:
        levels, line = c.declarations[_key("levels", None)], c.declarations[_key("grid", "A")]
        assert levels.entities == {("level", "Base", 0.0), ("level", "L1", 3.5),
                                   ("level", "Roof", 7.0)}
        assert levels.records == 3
        assert line.entities == {("line", "letters", 0.0, 0.0, 0.0, 30.0)}
        assert line.records == 1


@pytest.mark.parametrize("damage, named", [
    (dict(levels=False), "g.building.levels: declared at iteration 0, not declared now"),
    (dict(top=7.5), "g.building.levels: resolves on different entities than at iteration 0: "
                    "lost ('level', 'Roof', 7.0); gained ('level', 'Roof', 7.5)"),
    (dict(base="Ground"), "g.building.levels: resolves on different entities"),
    (dict(tol=0.1), "g.building.levels: resolves on different entities than at iteration 0: "
                    "lost none; gained ('tol', 0.1)"),
    (dict(grid=False), "grid 'A': declared at iteration 0, not declared now"),
    (dict(x=1.0), "grid 'A': resolves on different entities"),
    (dict(family="numbers"), "grid 'A': resolves on different entities"),
])
def test_a_level_or_grid_line_that_changes_breaks_inv2(tmp_path, damage, named) -> None:
    with pytest.raises(InvariantBroken) as info:
        drive(tmp_path, kinds_build(lambda g, k: _building(g, **(damage if k else {}))),
              max_iter=2, study="bld")
    (change,) = info.value.changes
    assert change.startswith(named), change


def test_a_registration_no_declaration_owns_fails_by_name(session) -> None:
    _two_boxes(session)
    _building(session)
    fem = session.mesh.queries.get_fem_data()
    session.building.level_defs.clear()
    session.building.grid_defs.clear()
    with pytest.raises(InvariantBroken) as info:
        compare(None, census(session, fem), 0, load_rtol=1e-6)
    assert info.value.changes == (
        "grid 'A': 1 record(s) in the broker that no declaration of the session owns",
        "g.building.levels: 3 record(s) in the broker that no declaration of the session owns")


# -- a partitioned build (#3525) -------------------------------------------------

def partitioned_build(parts: int, *, undo: bool = False):
    """A unit box of 339 tet nodes with a point mass and a point load of 1 on
    each, partitioned after generation."""
    def build(g: Any, field: Any) -> None:
        box = g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
        g.model.sync()
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.option.setNumber("Mesh.MeshSizeMax", 0.35)
        g.physical.add(3, [box], name="box")
        g.masses.point("box", mass=1.0, name="M")
        g.loads.point.force("box", force=(0.0, 0.0, 1.0), name="P")
        g.mesh.generation.generate(3)
        g.mesh.partitioning.partition(parts)
        if undo:
            g.mesh.partitioning.unpartition()

    return build


@pytest.mark.parametrize("parts", [1, 4])
def test_a_partitioned_build_is_refused_by_name(tmp_path, parts) -> None:
    """Card amendment 6. Without the refusal the 4-part model passed INV-2
    with 338 of its 339 nodes loaded, on every iteration alike (measured), so
    the totals agree and the check sees nothing. One part is refused too:
    its entities are partition entities as well."""
    with pytest.raises(AdaptRefused) as info:
        drive(tmp_path, partitioned_build(parts), max_iter=2, study="parts")
    assert info.value.reason == "partitioned"
    assert f"iteration 0: build(g) partitioned the mesh into {parts} part(s)" in str(info.value)
    assert "#3525" in str(info.value)
    assert not (tmp_path / "parts-k0.h5").exists()


def test_a_build_that_undoes_its_partitions_loads_every_node(tmp_path, taken) -> None:
    """The cure the refusal names: after ``unpartition()`` every node of the
    box carries its mass and its load again."""
    _, fems = drive(tmp_path, partitioned_build(4, undo=True), max_iter=2, study="parts",
                    budget=1000)
    n = len(fems[0].nodes.ids)
    for c in taken:
        mass, load = c.declarations[_key("point_mass", "M")], c.declarations[
            _key("point", "P", "default")]
        assert mass.records == load.records == n
        assert mass.force == pytest.approx((n,) * 3) and load.force[2] == pytest.approx(n)
        assert mass.entities == load.entities == {("target", 3, 1)}


# -- the lookups the census copies from the resolvers ---------------------------

def test_a_rigid_diaphragm_names_the_label_its_resolver_uses(session) -> None:
    """A rigid diaphragm resolves a name through the shared label resolver,
    which takes a g.labels label before a physical group of the same name:
    its slave nodes lie on the label's face, and so does the census."""
    soil, _ = _two_boxes(session)
    top, bottom = _face(soil, 2, 1.0), _face(soil, 2, 0.0)
    session.physical.add(2, [top], name="slab")
    session.labels.add(2, [bottom], name="slab")
    session.constraints.rigid_diaphragm("slab", "slab", master_point=(0.5, 0.5, 0.0),
                                        name="D")
    fem = session.mesh.queries.get_fem_data()
    (rec,) = [c for c in fem.nodes.constraints if c.name == "D"]
    z = {float(fem.nodes.coords[list(fem.nodes.ids).index(n)][2]) for n in rec.slave_nodes}
    assert z == {0.0}  # the records sit on the label's face, the bottom
    decl = census(session, fem).declarations[_key("rigid_diaphragm", "D")]
    assert decl.entities == {("master", 2, bottom), ("slave", 2, bottom)}


@pytest.mark.parametrize("verb", ["node_to_surface", "node_to_surface_spring"])
def test_a_node_to_surface_names_its_point_and_its_faces(session, verb) -> None:
    """The def holds the master point's tag and the slave faces' tags as
    text; the census reads them as tags, not as labels."""
    cap = session.model.geometry.add_box(1, 0, 0, 1, 1, 1)
    pt = gmsh.model.occ.addPoint(3.0, 0.5, 0.5)
    session.model.sync()
    session.mesh.structured.set_transfinite([(3, cap)], n=3)
    session.mesh.generation.generate(3)
    end = _face(cap, 0, 2.0)
    session.physical.add(0, [pt], name="ref")
    session.physical.add(2, [end], name="cap_end")
    getattr(session.constraints, verb)("ref", "cap_end", name="N")
    fem = session.mesh.queries.get_fem_data()
    decl = census(session, fem).declarations[_key(verb, "N")]
    assert decl.entities == {("master", 0, pt), ("slave", 2, end)}
    assert decl.records == 1


def test_equal_dof_mixed_explicit_entities_win_over_the_label(session) -> None:
    soil, cap = _two_boxes(session)
    side, far = _face(soil, 0, 1.0), _face(cap, 0, 1.0)
    session.physical.add(3, [soil], name="soil")
    session.physical.add(3, [cap], name="cap")
    session.constraints.equal_dof_mixed("soil", "cap", dof_pairs=[(1, 2)],
                                        master_entities=[(2, side)],
                                        slave_entities=[(2, far)], name="X")
    decl = census(session, session.mesh.queries.get_fem_data()).declarations[
        _key("equal_dof_mixed", "X")]
    assert decl.entities == {("master", 2, side), ("slave", 2, far)}
    assert decl.records == 9


def test_a_bc_and_a_displacement_of_one_name_are_refused(session) -> None:
    """A bc's and a displacement's SP records are told apart by name only."""
    soil, cap = _two_boxes(session)
    session.physical.add(2, [_face(soil, 2, 0.0)], name="base")
    session.physical.add(2, [_face(cap, 0, 2.0)], name="cap_end")
    session.constraints.bc("base", dofs=[1, 1, 1], name="C")
    session.displacements.surface("cap_end", dofs=[1, 0, 0], disp_xyz=(0.01, 0.0, 0.0),
                                  name="C")
    with pytest.raises(AdaptRefused) as info:
        census(session, session.mesh.queries.get_fem_data())
    assert info.value.reason == "ambiguous-declaration"
    assert "g.constraints.bc and a g.displacements declaration share" in str(info.value)


def _rows(tmp_path) -> list:
    import json
    return json.loads((tmp_path / "gate.variants.json").read_text(encoding="utf-8"))["variants"]
