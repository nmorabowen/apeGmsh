"""Live oracle: a line load on a simple beam does not depend on its mesh
(#2420, #3559).

A 4 m beam on two supports, declared with ``g.loads.line`` in element form and
run with 1, 2, 5 and 7 elements.  By hand:

* a ramp from 10 to 20: the reactions are ``4/6 (2 x 10 + 20) = 26.667`` and
  ``4/6 (10 + 2 x 20) = 33.333``;
* 10 over the middle half: the reactions are 10, and the moment at midspan is
  ``10 x 2 - 10 x 1 x 0.5 = 15``.

While the span and the ramp were measured along each element, two elements
gave 10 for that moment, and two reactions of 30 were what a fine mesh went to.

In 2-D it runs on stock OpenSees, which has the load.  ``ops.run()`` refuses a
partial load on stock in 2-D too, so the test runs the Python deck instead, on
the module that the bridge drives.  In 3-D a partial load or a ramp needs the
Ladruno fork, and the deck checks its build.
"""
from __future__ import annotations

from typing import Any

import gmsh
import pytest

from apeGmsh import apeGmsh
from apeGmsh.opensees import apeSees
from apeGmsh.opensees.emitter.live import get_ops
from apeGmsh.opensees.emitter.py import PyEmitter

pytestmark = pytest.mark.live

NDM = [pytest.param(2, id="2D"),
       pytest.param(3, id="3D", marks=pytest.mark.ladruno_fork)]
UP = {2: 1, 3: 2}                              # the axis against the load


def _run(n: int, ndm: int, cut: bool = False, **load: Any) -> Any:
    """Build and run the beam: the live module, and its support nodes."""
    down = (0.0, -1.0, 0.0) if ndm == 2 else (0.0, 0.0, -1.0)
    with apeGmsh(model_name="beam", verbose=False) as g:
        geo = g.model.geometry
        ends = [geo.add_point(x, 0, 0) for x in (0.0, *(1.5,) * cut, 4.0)]
        lines = [geo.add_line(a, b) for a, b in zip(ends, ends[1:])]
        g.physical.add_curve(lines, name="Beam")
        g.physical.add_point([ends[0]], name="Left")
        g.physical.add_point([ends[-1]], name="Right")
        for line in lines:
            gmsh.model.mesh.setTransfiniteCurve(line, n + 1)
        with g.loads.case("q"):
            g.loads.line("Beam", direction=down, target_form="element", **load)
        g.mesh.generation.generate(dim=1)
        fem = g.mesh.queries.get_fem_data(dim=1)

    ops = apeSees(fem)
    if ndm == 2:
        ops.model(ndm=2, ndf=3)
        ops.element.elasticBeamColumn(
            pg="Beam", transf=ops.geomTransf.Linear(), A=.01, E=2e8, Iz=1e-4)
        ops.fix(pg="Left", dofs=(1, 1, 0))
        ops.fix(pg="Right", dofs=(0, 1, 0))
    else:
        ops.model(ndm=3, ndf=6)
        ops.element.elasticBeamColumn(
            pg="Beam", transf=ops.geomTransf.Linear(vecxz=(0.0, -1.0, 0.0)),
            A=.01, E=2e8, Iz=1e-4, Iy=2e-4, G=8e7, J=1e-4)
        ops.fix(pg="Left", dofs=(1, 1, 1, 1, 0, 0))
        ops.fix(pg="Right", dofs=(0, 1, 1, 0, 0, 0))
    with ops.pattern.Plain(series=ops.timeSeries.Linear()) as p:
        p.from_model("q")
    ops.constraints.Plain()
    ops.numberer.RCM()
    ops.system.BandGeneral()
    ops.test.NormDispIncr(tol=1e-10, max_iter=10)
    ops.algorithm.Linear()
    ops.integrator.LoadControl(dlam=1.0)
    ops.analysis.Static()
    emitter = PyEmitter()
    ops.build().emit(emitter)
    live = get_ops()
    live.wipe()
    exec("\n".join(line for line in emitter.lines()  # noqa: S102
                   if not line.startswith("import ")), {"ops": live})
    assert live.analyze(1) == 0
    live.reactions()
    return live


def _reactions(live: Any, ndm: int) -> tuple[float, float]:
    at = {round(live.nodeCoord(n)[0], 9): n for n in live.getNodeTags()}
    return (live.nodeReaction(at[0.0])[UP[ndm]],
            live.nodeReaction(at[4.0])[UP[ndm]])


def _midspan_moment(live: Any, ndm: int) -> float:
    """The end moment of the element that ends at midspan.  Without a node
    there, from the first end of the element that crosses it: its moment and
    shear, less the 10 per metre from x = 1 on that is on it."""
    # sagging positive: minus Mz in 2-D, plus My in 3-D, at the first end
    first, last, sign = (2, 5, -1.0) if ndm == 2 else (4, 10, 1.0)
    for e in live.getEleTags():
        x, end = (live.nodeCoord(n)[0] for n in live.eleNodes(e))
        force = live.eleResponse(e, "forces")
        if abs(end - 2.0) < 1e-9:
            return -sign * force[last]
        if x < 2.0 < end:
            return (sign * force[first] + force[UP[ndm]] * (2.0 - x)
                    - 10.0 * (2.0 - max(x, 1.0)) ** 2 / 2)
    raise AssertionError("no element reaches midspan")


@pytest.mark.parametrize("ndm", NDM)
@pytest.mark.parametrize("n", (1, 2, 5, 7))
def test_the_reactions_of_a_ramp(n: int, ndm: int) -> None:
    live = _run(n, ndm, magnitude=(10.0, 20.0))
    assert _reactions(live, ndm) == pytest.approx((80 / 3, 100 / 3), rel=1e-9)


@pytest.mark.parametrize("ndm", NDM)
@pytest.mark.parametrize("n", (1, 2, 5, 7))
def test_the_midspan_moment_of_a_partial_load(n: int, ndm: int) -> None:
    live = _run(n, ndm, magnitude=10.0, span=(0.25, 0.75))
    assert _reactions(live, ndm) == pytest.approx((10.0, 10.0), rel=1e-9)
    assert _midspan_moment(live, ndm) == pytest.approx(15.0, rel=1e-9)


@pytest.mark.parametrize("n", (1, 2, 5))
def test_a_beam_cut_in_two_is_one_beam_with_chain(n: int) -> None:
    """At x = 1.5, where a column could meet it."""
    live = _run(n, 2, cut=True, along="chain", magnitude=(10.0, 20.0))
    assert _reactions(live, 2) == pytest.approx((80 / 3, 100 / 3), rel=1e-9)
    live = _run(n, 2, cut=True, along="chain", magnitude=10.0, span=(.25, .75))
    assert _midspan_moment(live, 2) == pytest.approx(15.0, rel=1e-9)
