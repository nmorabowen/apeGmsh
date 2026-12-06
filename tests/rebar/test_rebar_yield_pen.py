"""``g.rebar.place(..., yield_pen=...)``: every bonded tie emits
``-yieldPen epsY epsSu -barNodes n1 [n2]`` with its bar neighbours.

A cage of two bar sizes takes a mapping keyed by each member's ``db``, so
each bar gets its own ``eps_y``. The ``-barNodes`` of a tie must be the other
ends of the ``CorotTruss`` segments the cage emits at that node.
"""
from __future__ import annotations

import re
from collections import defaultdict

import pytest

from apeGmsh import apeGmsh
from apeGmsh._kernel.defs.rebar import Cage
from apeGmsh.opensees import apeSees

D3, D2 = 0.0095, 0.0064
YP = {D3: (434 / 200_000, 0.12), D2: (448 / 200_000, 0.12)}


def _cage(g):  # type: ignore[no-untyped-def]
    vol = g.model.geometry.add_box(0, 0, 0, 0.5, 0.5, 2.0)
    g.physical.add_volume([vol], name="ConcreteVol")
    a = g.rebar.bar([(0.15, 0.15, 0.1), (0.15, 0.15, 1.9)], db=D3,
                    material="steel", name="A")
    b = g.rebar.bar([(0.35, 0.35, 0.1), (0.35, 0.35, 1.9)], db=D2,
                    material="steel", name="B")
    return Cage(bars=(a, b))


def _tcl(fem, tmp_path) -> str:  # type: ignore[no-untyped-def]
    ops = apeSees(fem)
    ops.model(ndm=3, ndf=3)
    ops.uniaxialMaterial.Steel02(fy=434e6, E=200e9, b=0.01, name="steel")
    ops.uniaxialMaterial.LadrunoBondSlip(
        tau_max=10.0, s1=0.1, s2=0.5, s3=1.0, tau_f=2.0, alpha=0.4,
        name="bs")
    ops.nDMaterial.ElasticIsotropic(E=30e9, nu=0.2, rho=0.0, name="c")
    path = tmp_path / "yp.tcl"
    ops.tcl(str(path))
    return path.read_text(encoding="utf-8")


def test_each_bonded_tie_names_its_truss_neighbours(tmp_path) -> None:  # type: ignore[no-untyped-def]
    with apeGmsh(model_name="rebar_yield_pen") as g:
        g.rebar.place(_cage(g), into="ConcreteVol", coupling="embedded",
                      bond="bs", emit_elements=True, yield_pen=YP)
        g.mesh.sizing.set_global_size(0.3)
        g.mesh.generation.generate(dim=3)
        fem = g.mesh.queries.get_fem_data(dim=3)

    ties = fem.elements.reinforce_ties
    eps_y = {t.yield_pen[0] for t in ties}
    assert eps_y == {YP[D3][0], YP[D2][0]}

    txt = _tcl(fem, tmp_path)
    adj: dict[int, set[int]] = defaultdict(set)
    for m in re.finditer(r"^element CorotTruss \d+ (\d+) (\d+)", txt, re.M):
        i, j = int(m.group(1)), int(m.group(2))
        adj[i].add(j)
        adj[j].add(i)
    lines = re.findall(r"^element LadrunoEmbeddedRebar .*$", txt, re.M)
    assert len(lines) == len(ties) > 0
    for line in lines:
        tok = line.split()
        node = int(tok[3])
        i = tok.index("-yieldPen")
        assert tok.index("-bond") < i
        assert float(tok[i + 2]) == pytest.approx(0.12)
        assert tok[i + 3] == "-barNodes"
        assert {int(t) for t in tok[i + 4:]} == adj[node]


def test_a_mapping_needs_every_embedded_db(tmp_path) -> None:  # type: ignore[no-untyped-def]
    with apeGmsh(model_name="rebar_yield_pen_key") as g:
        with pytest.raises(ValueError, match="no entry for member"):
            g.rebar.place(_cage(g), into="ConcreteVol", coupling="embedded",
                          bond="bs", yield_pen={D3: YP[D3]})


def test_needs_bond(tmp_path) -> None:  # type: ignore[no-untyped-def]
    with apeGmsh(model_name="rebar_yield_pen_bond") as g:
        with pytest.raises(ValueError, match="yield_pen needs bond"):
            g.rebar.place(_cage(g), into="ConcreteVol", coupling="embedded",
                          perfect=1e8, yield_pen=YP[D3])
