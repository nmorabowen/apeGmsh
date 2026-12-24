"""Fork lane: one beam class with two ``beamIntegration`` rules, read back
from the fork's own ``.ladruno`` and ``.mpco`` files (#3510).

Both recorders write one group per class and rule. The oracle is the live
domain: every element of the class, and each element's own
``sectionLocation`` mapped to ``[-1, +1]``. Lobatto rules only: the
recorders' positions of a rule without end points are #2480.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from apeGmsh.opensees.emitter.live import get_ops
from apeGmsh.results.readers._ladruno import LadrunoReader
from apeGmsh.results.readers._mpco import MPCOReader

pytestmark = pytest.mark.ladruno_fork

N_STATIONS = {1: 5, 2: 3, 3: 3}
LENGTH = {1: 3.0, 2: 4.0, 3: 4.0}


def _solve(ops, make: str, paths: dict[str, Path]) -> dict[int, np.ndarray]:
    """A column (5 points) and two beams (3 points); true xi per element."""
    ops.wipe()
    ops.model("basic", "-ndm", 3, "-ndf", 6)
    for tag, xyz in enumerate(
            [(0., 0., 0.), (0., 0., 3.), (4., 0., 3.), (8., 0., 3.)], 1):
        ops.node(tag, *xyz)
    ops.fix(1, 1, 1, 1, 1, 1, 1)
    ops.uniaxialMaterial("Elastic", 1, 200e6)
    ops.section("Fiber", 1, "-GJ", 1e4)
    ops.patch("rect", 1, 2, 2, -0.1, -0.1, 0.1, 0.1)
    ops.geomTransf("Linear", 1, 1., 0., 0.)
    ops.geomTransf("Linear", 2, 0., 0., 1.)
    ops.beamIntegration("Lobatto", 1, 1, 5)
    ops.beamIntegration("Lobatto", 2, 1, 3)
    ops.element(make, 1, 1, 2, 1, 1)
    ops.element(make, 2, 2, 3, 2, 2)
    ops.element(make, 3, 3, 4, 2, 2)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(4, 1., 2., 3., 0., 0., 0.)
    for kind, path in paths.items():
        ops.recorder(kind, str(path), "-N", "displacement",
                     "-E", "section.force", "section.fiber.stress")
    ops.system("BandGeneral")
    ops.numberer("Plain")
    ops.constraints("Plain")
    ops.algorithm("Linear")
    ops.integrator("LoadControl", 1.0)
    ops.analysis("Static")
    assert ops.analyze(1) == 0
    xi = {e: 2.0 * np.array(ops.sectionLocation(e)) / LENGTH[e] - 1.0
          for e in N_STATIONS}
    ops.wipe()
    return xi


@pytest.mark.parametrize("make", ["dispBeamColumn", "forceBeamColumn"])
def test_each_group_is_kept_and_placed_at_its_own_rule(
        tmp_path: Path, make: str) -> None:
    paths = {k: tmp_path / f"two_rules.{k}" for k in ("ladruno", "mpco")}
    truth = _solve(get_ops(), make, paths)
    for kind, reader_cls in (("ladruno", LadrunoReader), ("mpco", MPCOReader)):
        reader = reader_cls(paths[kind])
        fem = reader.fem()
        assert sorted(fem.elements.ids.tolist()) == [1, 2, 3], kind
        stage = reader.stages()[0].id
        line = reader.read_line_stations(stage, "axial_force")
        fibre = reader.read_fibers(stage, "fiber_stress")
        for eid, xi in truth.items():
            assert xi.size == N_STATIONS[eid]
            for slab in (line, fibre):
                got = np.asarray(slab.station_natural_coord)[
                    np.asarray(slab.element_index) == eid]
                np.testing.assert_allclose(
                    np.unique(got.round(9)), xi, atol=1e-8,
                    err_msg=f"{kind} {type(slab).__name__} element {eid}")
