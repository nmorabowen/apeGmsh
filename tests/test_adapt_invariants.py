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
    _ROLES,
    STORES,
    Declaration,
    DeclarationCensus,
    census,
    compare,
)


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
    moment = first[_key("point", "M", "dead")]
    assert moment.moment == pytest.approx((0.0, 0.0, 2.0)) and moment.gross[1] == 2.0
    snapped = first[_key("point_closest", "F", "dead")]
    assert snapped.records == 1 and snapped.force == pytest.approx((0.0, 0.0, -5.0))
    assert sorted(e[0] for e in snapped.entities) == ["within", "xyz"]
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
        top = grades[min(state["k"], len(grades) - 1)]  # the budget rescale rebuilds k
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
    drive(tmp_path, hole_build((0.5, 0.2)), max_iter=2, load_rtol=0.05, study="hole")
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


def test_every_declaration_store_has_an_inv2_policy() -> None:
    """The census reads, refuses, or counts every store a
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
    #3211); contact, embed, reinforce and rebar are refused (D5)."""
    assert STORES == {
        "constraint_defs": ("constraints", "checked"),
        "_bc_defs": ("constraints", "checked"),
        "interface_defs": ("constraints", "checked"),
        "contact_defs": ("constraints", "refused"),
        "contact_plane_defs": ("constraints", "refused"),
        "load_defs": ("loads", "checked"),
        "disp_defs": ("displacements", "checked"),
        "node_defs": ("decoupled_nodes", "counted"),
        "node_set_defs": ("decoupled_nodes", "counted"),
        "embed_defs": ("embed", "refused"),
        "reinforce_defs": ("reinforce", "refused"),
        "placements": ("rebar", "refused"),
        "_emit_members": ("rebar", "refused"),
        "mass_defs": ("masses", "checked"),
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
    """A g.decouple_node label is no geometric entity: the census names it,
    as the resolver binds that node before any part or label lookup."""
    soil, cap = _two_boxes(session)
    session.physical.add(2, [_face(cap, 0, 2.0)], name="cap_end")
    session.decouple_node(coords=(3, 0.5, 0.5), label="anchor")
    session.constraints.kinematic_coupling("anchor", "cap_end", name="K")
    decl = census(session, session.mesh.queries.get_fem_data()).declarations[
        _key("kinematic_coupling", "K")]
    assert ("master", "decoupled", "anchor") in decl.entities and decl.records == 1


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


# -- derive_rotational: the inertia about iteration 0's centroid ----------------
#
# The closed forms: a unit cube of density 2 has mass 2 and, about its
# centroid, I = 2 (1 + 1) / 12 = 1/3 about each axis, at any mesh of affine
# hexahedra. Its nodal values are parallel-axis corrections: their plain sum
# is -1/6 on a 3 x 3 x 3 grid and -1/24 on a 5 x 5 x 5 one.

def derived_build(origin: tuple[float, float, float], density: Any = lambda k: 2.0):
    """A unit cube at ``origin``, 3 then 5 nodes an edge, holding a
    consistent volume mass with ``derive_rotational=True``."""
    state = {"k": -1}

    def build(g: Any, field: Any) -> None:
        state["k"] += 1
        k = state["k"]
        box = g.model.geometry.add_box(*origin, 1, 1, 1)
        g.model.sync()
        g.mesh.structured.set_transfinite([(3, box)], n=3 if k == 0 else 5)
        g.mesh.generation.generate(3)
        g.physical.add(3, [box], name="soil")
        g.masses.volume("soil", density=density(k), reduction="consistent",
                        derive_rotational=True, name="rho")

    return build


FAR = (100.0, -50.0, 30.0)


@pytest.mark.parametrize("origin", [(0.0, 0.0, 0.0), FAR])
def test_a_derived_rotary_inertia_passes_a_refinement_at_any_origin(
        tmp_path, taken, origin) -> None:
    """Fable review of 4f95e0cd: the raw nodal sum moves from -1/6 to -1/24
    under refinement, and the census refused the mass; about iteration 0's
    centroid the total is 1/3 on both meshes, wherever the cube is."""
    from apeGmsh.adapt._invariants import _centroid, _inertia_about

    drive(tmp_path, derived_build(origin), max_iter=2, load_rtol=1e-9, study="mass")
    decls = [c.declarations[_key("volume_mass", "rho")] for c in taken]
    assert decls[0].moment == pytest.approx((-1 / 6,) * 3, abs=1e-6)
    assert decls[1].moment == pytest.approx((-1 / 24,) * 3, abs=1e-6)
    centre = _centroid(decls[0].derived)
    assert centre == pytest.approx(np.add(origin, 0.5))
    for decl in decls:
        assert _inertia_about(decl.derived, centre) == pytest.approx((1 / 3,) * 3)


@pytest.mark.parametrize("origin", [(0.0, 0.0, 0.0), FAR])
def test_a_derived_rotary_inertia_change_fails_at_any_origin(tmp_path, origin) -> None:
    """Density 2 -> 3 moves the mass and the inertia by half: refused at
    load_rtol 5 %, by the same two checks at the origin and far from it."""
    build = derived_build(origin, density=lambda k: 2.0 if k == 0 else 3.0)
    with pytest.raises(InvariantBroken) as info:
        drive(tmp_path, build, max_iter=2, load_rtol=0.05, study="mass")
    mass, inertia = info.value.changes
    assert mass.startswith("mass 'rho' (volume): total mass"), mass
    centre = ", ".join(f"{c + 0.5:.6g}" for c in origin)
    assert inertia.startswith(
        f"mass 'rho' (volume): total rotary inertia about iteration 0's centroid "
        f"({centre})"), inertia


def _derived(rows: list, *, shift: float = 0.0) -> Declaration:
    """A derive_rotational mass from rows ``(m, x, y, z, Ixx, Iyy, Izz)``,
    moved ``shift`` along x."""
    arr = np.array(rows, dtype=float)
    arr[:, 1] += shift
    return Declaration(kind="volume_mass", pattern=None, name="D", entities=ENTS,
                       records=len(arr), force=(math.fsum(arr[:, 0]),) * 3,
                       moment=tuple(math.fsum(arr[:, i]) for i in (4, 5, 6)),
                       gross=(math.sqrt(3.0) * math.fsum(arr[:, 0]),
                              math.fsum(np.linalg.norm(arr[:, 4:7], axis=1))),
                       derived=arr)


#: A rod of mass 2 along x in [-1, 1]: about its centroid I_yy = I_zz =
#: m L^2 / 12 = 2/3. Two nodes (1 at x = -1 and 1): sum m x^2 = 2, so the
#: nodal corrections sum to -4/3. Three nodes (1/2, 1, 1/2 at -1, 0, 1):
#: sum m x^2 = 1, corrections -1/3. The raw sums differ by 1, the totals not.
ROD_2 = [[1.0, -1.0, 0, 0, 0, -2 / 3, -2 / 3], [1.0, 1.0, 0, 0, 0, -2 / 3, -2 / 3]]
ROD_3 = [[0.5, -1.0, 0, 0, 0, -1 / 9, -1 / 9], [1.0, 0.0, 0, 0, 0, -1 / 9, -1 / 9],
         [0.5, 1.0, 0, 0, 0, -1 / 9, -1 / 9]]


@pytest.mark.parametrize("shift", [0.0, 1000.0])
def test_a_derived_inertia_is_compared_about_iteration_0s_centroid(shift) -> None:
    compare(_census(_derived(ROD_2, shift=shift)), _census(_derived(ROD_3, shift=shift)),
            1, load_rtol=1e-12)


@pytest.mark.parametrize("shift", [0.0, 1000.0])
def test_a_derived_inertia_change_is_refused_wherever_the_body_is(shift) -> None:
    """Two unit masses at x = -1 and 1, then at -1.01 and 1.01: I_yy = I_zz
    goes from 2 to 2.0402 about the centroid, 2 % of its magnitude 2 sqrt(2),
    and is refused at 1 %. About the origin, 1000 away, the total would be
    10^6 times larger and let it pass."""
    near = [[1.0, -1.0, 0, 0, 0, 0, 0], [1.0, 1.0, 0, 0, 0, 0, 0]]
    far = [[1.0, -1.01, 0, 0, 0, 0, 0], [1.0, 1.01, 0, 0, 0, 0, 0]]
    with pytest.raises(InvariantBroken) as info:
        compare(_census(_derived(near, shift=shift)), _census(_derived(far, shift=shift)),
                1, load_rtol=0.01)
    (named,) = info.value.changes
    assert "total rotary inertia about iteration 0's centroid" in named, named
    assert "(change 0.0201 of its magnitude 2.82843 > load_rtol 0.01)" in named, named


def test_a_derived_body_that_moves_is_refused() -> None:
    """Card amendment 5: ROD_2 carried 0.5 along x, the same mass and shape.
    Its nodal corrections are -2/3 each again (they do not change under a
    translation of an affine body), but about iteration 0's centroid (x = 0)
    I_yy = I_zz go from 2/3 to 2/3 + 2 (0.5)^2 = 7/6, 75 % of the magnitude
    2/3 sqrt(2). Each total about its own centroid would read 2/3 twice."""
    with pytest.raises(InvariantBroken) as info:
        compare(_census(_derived(ROD_2)), _census(_derived(ROD_2, shift=0.5)), 1,
                load_rtol=0.5)
    (named,) = info.value.changes
    assert "rotary inertia about iteration 0's centroid (0, 0, 0)" in named, named
    assert "(change 0.75 of its magnitude 0.942809" in named, named


def test_the_reference_point_is_the_mass_weighted_centroid() -> None:
    """Card amendment 5: masses 3 at x = 0 and 1 at x = 4 sit about x = 1,
    while the plain mean of the nodes is x = 2. The second mass moves to
    4.04: about x = 1, I_yy = I_zz go 12 -> 12.2416, 2.01 % of the
    magnitude 12 sqrt(2), refused at 1.5 %; about x = 2 the same move reads
    1.01 % and would pass."""
    before = [[3.0, 0.0, 0, 0, 0, 0, 0], [1.0, 4.0, 0, 0, 0, 0, 0]]
    after = [[3.0, 0.0, 0, 0, 0, 0, 0], [1.0, 4.04, 0, 0, 0, 0, 0]]
    with pytest.raises(InvariantBroken) as info:
        compare(_census(_derived(before)), _census(_derived(after)), 1, load_rtol=0.015)
    (named,) = info.value.changes
    assert "about iteration 0's centroid (1, 0, 0)" in named, named
    assert "(change 0.0201 of its magnitude 16.9706" in named, named


def test_a_derived_mass_without_positive_total_is_taken_about_its_nodes_mean() -> None:
    """A negative mass (-1 at x = 1000 and 1002) has no mass-weighted
    centroid; the reference is the nodes' mean, x = 1001, which moves with
    the body. The second node moves to 1002.02: I_yy = I_zz go -2 ->
    -2.0404 about x = 1001, 2.02 % of the magnitude 2 sqrt(2), refused at
    1 %; about the origin the same move would read 2e-5 and pass."""
    before = [[-1.0, 1000.0, 0, 0, 0, 0, 0], [-1.0, 1002.0, 0, 0, 0, 0, 0]]
    after = [[-1.0, 1000.0, 0, 0, 0, 0, 0], [-1.0, 1002.02, 0, 0, 0, 0, 0]]
    # The census's gross is sum |m_i|, positive whatever the sign of the mass.
    a, b = (dataclasses.replace(_derived(rows), gross=(2.0 * math.sqrt(3.0), 0.0))
            for rows in (before, after))
    with pytest.raises(InvariantBroken) as info:
        compare(_census(a), _census(b), 1, load_rtol=0.01)
    (named,) = info.value.changes
    assert "about iteration 0's centroid (1001, 0, 0)" in named, named
    assert "(change 0.0202 of its magnitude 2.82843" in named, named


# The closed forms about the centroid, for mass m: a box a x b x c,
# (m (b^2 + c^2), m (a^2 + c^2), m (a^2 + b^2)) / 12; a plate a x b in z,
# (m b^2, m a^2, m (a^2 + b^2)) / 12; the parallelogram (0, 0), (2, 0),
# (2.5, 1), (0.5, 1), area 2, per unit areal density
# (h^3 b / 12, b^3 h / 12 + s^2 b h^3 / 12, their sum) = (1/6, 17/24, 7/8)
# with base b = 2, height h = 1 and shear s = 1/2.

def affine_build(shape: str, origin: tuple[float, float, float], *,
                 dofs: Optional[list] = None):
    """A body at ``origin`` meshed twice (coarse, then fine) with affine
    elements, holding a consistent mass with ``derive_rotational=True``:

    - ``box``: a 1 x 2 x 3 box of hexahedra, density 2 (mass 12);
    - ``face``: the base (z = 0) of that box, quadrilaterals, areal 3 (6);
    - ``tri``: a 1 x 2 plate of triangles, areal 3 (6);
    - ``pgram``: the parallelogram above in parallelograms, areal 3 (6);
    - ``trapezoid``: (0, 0), (2, 0), (1.5, 1), (0.5, 1) in quadrilaterals
      that are not parallelograms (refused);
    - ``frustum``: that trapezoid in xz, 1 deep in y, in hexahedra that are
      not parallelepipeds, density 2 (refused).
    """
    state = {"k": -1}
    x0, y0, z0 = origin

    def plane(corners: list) -> int:
        pts = [gmsh.model.occ.addPoint(x0 + x, y0 + y, z0) for x, y in corners]
        lines = [gmsh.model.occ.addLine(pts[i], pts[(i + 1) % 4]) for i in range(4)]
        tag = gmsh.model.occ.addPlaneSurface([gmsh.model.occ.addCurveLoop(lines)])
        gmsh.model.occ.synchronize()
        return tag

    def build(g: Any, field: Any) -> None:
        state["k"] += 1
        n = 3 if state["k"] == 0 else 5
        if shape == "frustum":
            loops = []
            for z, (xa, xb) in ((0.0, (0.0, 2.0)), (1.0, (0.5, 1.5))):
                pts = [gmsh.model.occ.addPoint(x0 + x, y0 + y, z0 + z)
                       for x, y in ((xa, 0), (xb, 0), (xb, 1), (xa, 1))]
                loops.append(gmsh.model.occ.addCurveLoop(
                    [gmsh.model.occ.addLine(pts[i], pts[(i + 1) % 4]) for i in range(4)]))
            (_, vol), = gmsh.model.occ.addThruSections(loops, makeRuled=True)
            g.model.sync()
            # set_transfinite wants three edge directions; a frustum has four.
            for _, curve in gmsh.model.getEntities(1):
                gmsh.model.mesh.setTransfiniteCurve(curve, n)
            for _, surf in gmsh.model.getEntities(2):
                gmsh.model.mesh.setTransfiniteSurface(surf)
                gmsh.model.mesh.setRecombine(2, surf)
            gmsh.model.mesh.setTransfiniteVolume(vol)
            g.mesh.generation.generate(3)
            g.physical.add(3, [vol], name="body")
            g.masses.volume("body", density=2.0, reduction="consistent",
                            derive_rotational=True, dofs=dofs, name="M")
            return
        if shape in ("box", "face"):
            box = g.model.geometry.add_box(x0, y0, z0, 1, 2, 3)
            g.model.sync()
            g.mesh.structured.set_transfinite([(3, box)], n=n)
            g.mesh.generation.generate(3)
            if shape == "box":
                g.physical.add(3, [box], name="body")
                g.masses.volume("body", density=2.0, reduction="consistent",
                                derive_rotational=True, dofs=dofs, name="M")
                return
            g.physical.add(2, [_face(box, 2, z0)], name="body")
        elif shape == "tri":
            tag = plane([(0, 0), (1, 0), (1, 2), (0, 2)])
            gmsh.model.mesh.setSize(gmsh.model.getEntities(0), 0.5 if state["k"] == 0 else 0.2)
            g.mesh.generation.generate(2)
            g.physical.add(2, [tag], name="body")
        else:
            corners = {"pgram": [(0, 0), (2, 0), (2.5, 1), (0.5, 1)],
                       "trapezoid": [(0, 0), (2, 0), (1.5, 1), (0.5, 1)]}[shape]
            tag = plane(corners)
            for _, curve in gmsh.model.getBoundary([(2, tag)], oriented=False):
                gmsh.model.mesh.setTransfiniteCurve(abs(curve), n)
            gmsh.model.mesh.setTransfiniteSurface(tag)
            gmsh.model.mesh.setRecombine(2, tag)
            g.mesh.generation.generate(2)
            g.physical.add(2, [tag], name="body")
        g.masses.surface("body", areal_density=3.0, reduction="consistent",
                         derive_rotational=True, dofs=dofs, name="M")

    return build


AFFINE = {
    "box": ("volume", (0.5, 1.0, 1.5), (13.0, 10.0, 5.0)),
    "face": ("surface", (0.5, 1.0, 0.0), (2.0, 0.5, 2.5)),
    "tri": ("surface", (0.5, 1.0, 0.0), (2.0, 0.5, 2.5)),
    "pgram": ("surface", (1.25, 0.5, 0.0), (0.5, 2.125, 2.625)),
}


@pytest.mark.parametrize("origin", [(0.0, 0.0, 0.0), FAR])
@pytest.mark.parametrize("shape", sorted(AFFINE))
def test_a_derived_inertia_on_affine_elements_is_its_closed_form_at_any_origin(
        tmp_path, taken, shape, origin) -> None:
    """Card amendment 5: on simplices and parallelograms the total about
    iteration 0's centroid is the body's closed form on both meshes, per
    axis (each arm its own), at the origin and far from it, and passes a
    refinement at load_rtol 1e-9."""
    from apeGmsh.adapt._invariants import _centroid, _inertia_about

    kind, centre, inertia = AFFINE[shape]
    drive(tmp_path, affine_build(shape, origin), max_iter=2, load_rtol=1e-9, study="mass")
    decls = [c.declarations[_key(f"{kind}_mass", "M")] for c in taken]
    assert len(decls) == 2 and decls[0].records < decls[1].records
    assert _centroid(decls[0].derived) == pytest.approx(np.add(origin, centre))
    for decl in decls:
        assert _inertia_about(decl.derived, np.add(origin, centre)) == pytest.approx(
            inertia, rel=1e-9)


@pytest.mark.parametrize("dofs", [[3], [2, 3]])
def test_a_derived_inertia_takes_the_share_of_whichever_dof_the_mass_keeps(
        tmp_path, taken, dofs) -> None:
    """The resolver's parallel-axis term uses the node's whole share, which
    sits in each kept translational DOF; with ``dofs=[3]`` the x slot is 0
    and the inertia about the centroid would read the raw corrections."""
    from apeGmsh.adapt._invariants import _inertia_about

    drive(tmp_path, affine_build("box", (0.0, 0.0, 0.0), dofs=dofs), max_iter=2,
          load_rtol=1e-9, study="mass")
    for c in taken:
        decl = c.declarations[_key("volume_mass", "M")]
        assert decl.force[0] == 0.0 and decl.force[2] == pytest.approx(12.0)
        assert _inertia_about(decl.derived, np.array((0.5, 1.0, 1.5))) == pytest.approx(
            (13.0, 10.0, 5.0), rel=1e-9)


@pytest.mark.parametrize("origin", [(0.0, 0.0, 0.0), FAR])
@pytest.mark.parametrize("shape, kind, cells", [
    ("trapezoid", "surface", "4 Quadrilateral 4 of 4"),
    ("frustum", "volume", "8 Hexahedron 8 of 8"),
])
def test_a_derived_inertia_on_elements_that_are_not_affine_is_refused(
        tmp_path, origin, shape, kind, cells) -> None:
    """Card amendment 5 (Fable review of 8b1a2ad5): on a non-affine element
    the resolver's derived inertia is exact only about the global origin
    (#3245), so the verdict would depend on where the body is. The census
    refuses the mass by name at iteration 0, wherever the body is, for a
    surface of quadrilaterals and a volume of hexahedra alike."""
    with pytest.raises(AdaptRefused) as info:
        drive(tmp_path, affine_build(shape, origin), max_iter=2, study="mass")
    assert info.value.reason == "unchecked-declaration"
    assert (f"mass 'M' ({kind}) derives its rotary inertia (derive_rotational=True) "
            f"on elements that are not affine ({cells})") in str(info.value)
    assert "#3245" in str(info.value)


def _cells(session: Any, points: list, code: int, shift: float = 0.0):
    from apeGmsh._kernel.resolvers._mass_resolver import MassResolver

    xyz = np.asarray(points, dtype=float) + shift
    resolver = MassResolver(np.arange(1, len(xyz) + 1), xyz)
    return [(code, list(range(1, len(xyz) + 1)))], resolver


_HEX = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1),
        (0, 1, 1)]
_TET10 = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0.5, 0, 0), (0.5, 0.5, 0),
          (0, 0.5, 0), (0, 0, 0.5), (0, 0.5, 0.5), (0.5, 0, 0.5)]


@pytest.mark.parametrize("label, points, code, affine", [
    ("tri3", [(0, 0, 0), (3, 1, 0), (0.2, 2, 0)], 2, True),
    ("quad4 parallelogram", [(0, 0, 0), (2, 0, 0), (2.5, 1, 0), (0.5, 1, 0)], 3, True),
    ("quad4 trapezoid", [(0, 0, 0), (2, 0, 0), (1.5, 1, 0), (0.5, 1, 0)], 3, False),
    ("hex8 sheared parallelepiped",
     [(x + 0.3 * z, y, z) for x, y, z in _HEX], 5, True),
    ("hex8 top face shrunk",
     [(x if z == 0 else 0.25 + 0.5 * x, y, z) for x, y, z in _HEX], 5, False),
    ("tet10 straight", _TET10, 11, True),
    ("tet10 curved edge", _TET10[:4] + [(0.5, -0.1, 0)] + _TET10[5:], 11, False),
])
@pytest.mark.parametrize("shift", [0.0, 1e4])
def test_the_affine_test_takes_simplices_and_parallelograms_only(
        session, label, points, code, affine, shift) -> None:
    from apeGmsh.adapt._invariants import _non_affine

    cells, resolver = _cells(session, points, code, shift)
    bad = _non_affine(cells, resolver)
    assert (not bad) == affine, (label, bad)


def test_a_cell_of_no_known_element_counts_as_non_affine(session) -> None:
    from apeGmsh.adapt._invariants import _non_affine

    cells, resolver = _cells(session, _HEX[:5], 0)
    assert _non_affine([(None, cells[0][1])], resolver) == {"element of no known type": 1}


# A parallelogram whose coordinates are not binary fractions, so each one
# carries its own rounding: far from the origin the cell is affine only to
# round-off (about 1e-11 of its extent at 1e6).
_PGRAM = [(0.1, 0.2, 0), (2.3, 0.2, 0), (2.97, 1.13, 0), (0.77, 1.13, 0)]
_TRAPEZOID = [(0, 0, 0), (2, 0, 0), (1.5, 1, 0), (0.5, 1, 0)]


@pytest.mark.parametrize("label, points, affine", [
    ("parallelogram 1e6 from the origin", np.add(_PGRAM, 1e6), True),
    ("parallelogram 1e10 in size", np.multiply(_PGRAM, 1e10), True),
    ("trapezoid 1e-12 in size", np.multiply(_TRAPEZOID, 1e-12), False),
    ("parallelogram off by 2e-7 of its size",
     _PGRAM[:2] + [(2.97 + 2.5e-6, 1.13, 0)] + _PGRAM[3:], False),
])
def test_the_affine_tolerance_is_relative_to_the_cell_and_above_round_off(
        session, label, points, affine) -> None:
    """``_AFFINE_RTOL`` is a fraction of the cell's own extent, so the test
    is unit-free (a cell 1e10 or 1e-12 in size gets the same verdict as at
    size 1); it sits above round-off (1e-11 at 1e6 from the origin) and far
    below a real departure from a parallelogram (2e-7 of the extent)."""
    from apeGmsh.adapt._invariants import _non_affine

    cells, resolver = _cells(session, list(points), 3)
    assert (not _non_affine(cells, resolver)) == affine, label


_FRUSTUM = [(x if z == 0 else 0.25 + 0.5 * x, y, z) for x, y, z in _HEX]


@pytest.mark.parametrize("calls", [
    [[1], [2]],        # the frustum, then the box, in two calls
    [[2, 1]],          # one call, the box first
], ids=["two calls", "one call, box first"])
def test_the_census_resolver_keeps_the_cells_of_every_call(session, calls) -> None:
    """A def the composite resolves in several calls is tested on every
    call's cells, not the last call's only: a frustum resolved before a box
    is refused."""
    from apeGmsh._kernel.defs.masses import VolumeMassDef
    from apeGmsh.adapt._invariants import _CensusResolver, _refuse_non_affine

    xyz = np.array(_FRUSTUM + [(x + 5, y, z) for x, y, z in _HEX], dtype=float)
    resolver = _CensusResolver(np.arange(1, 17), xyz)
    conn = {1: list(range(1, 9)), 2: list(range(9, 17))}
    mdef = VolumeMassDef(target="body", density=2.0, reduction="consistent",
                         derive_rotational=True, name="M")
    for call in calls:
        resolver.resolve_volume_consistent(mdef, [conn[c] for c in call])
    with pytest.raises(AdaptRefused) as info:
        _refuse_non_affine(mdef, resolver.cells, resolver)
    assert "(1 Hexahedron 8 of 2)" in str(info.value)


def test_each_mass_is_tested_on_its_own_cells_only(session, monkeypatch) -> None:
    """The census resets the recorded cells before each def: a derived mass
    whose cells it did not see is refused even after another def recorded
    cells of its own."""
    from apeGmsh._kernel.resolvers._mass_resolver import MassResolver
    from apeGmsh.adapt import _invariants

    monkeypatch.setattr(_invariants._CensusResolver, "resolve_volume_consistent",
                        MassResolver.resolve_volume_consistent)
    _two_boxes(session)
    session.physical.add(2, [_face(1, 2, 0.0)], name="base")
    session.physical.add(3, [1], name="soil")
    session.masses.surface("base", areal_density=3.0, reduction="consistent",
                           derive_rotational=True, name="slab")
    session.masses.volume("soil", density=2.0, reduction="consistent",
                          derive_rotational=True, name="rho")
    with pytest.raises(AdaptRefused) as info:
        census(session, session.mesh.queries.get_fem_data())
    assert info.value.reason == "unchecked-declaration"
    assert "mass 'rho' (volume)" in str(info.value)
    assert "did not see the elements" in str(info.value)


def test_a_derived_mass_whose_elements_the_census_did_not_see_is_refused(
        session, monkeypatch) -> None:
    """Fail closed: if the composite stops resolving a derived mass through
    the consistent surface / volume methods, the census cannot test its
    elements and refuses it instead of comparing it."""
    from apeGmsh._kernel.resolvers._mass_resolver import MassResolver
    from apeGmsh.adapt import _invariants

    monkeypatch.setattr(_invariants._CensusResolver, "resolve_volume_consistent",
                        MassResolver.resolve_volume_consistent)
    _two_boxes(session)
    session.physical.add(3, [1], name="soil")
    session.masses.volume("soil", density=2.0, reduction="consistent",
                          derive_rotational=True, name="rho")
    with pytest.raises(AdaptRefused) as info:
        census(session, session.mesh.queries.get_fem_data())
    assert info.value.reason == "unchecked-declaration"
    assert "did not see the elements" in str(info.value)


def test_a_mass_that_stops_deriving_its_inertia_is_refused() -> None:
    plain = dataclasses.replace(_derived(ROD_2), derived=None)
    with pytest.raises(InvariantBroken, match="rotary inertia derived .* at iteration 0, "
                                              "not derived now"):
        compare(_census(_derived(ROD_2)), _census(plain), 1, load_rtol=0.5)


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
