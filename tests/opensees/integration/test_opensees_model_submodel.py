"""``OpenSeesModel.submodel``: one storey of a reinforced column, every tag kept.

A hex column with an embedded bar (minted ``CorotTruss`` segments and
``LadrunoEmbeddedRebar`` ties), self-weight and a top traction in a gravity
stage, cut at the first storey plane. The submodel must keep exactly the
elements with a node below the cut, under the tags the full build gave them,
expose the boundary as the ``Cut`` label with no SP, drop the top traction
(its nodes are gone) and round-trip through ``to_h5``.
"""
from __future__ import annotations


import numpy as np
import pytest

from apeGmsh import apeGmsh
from apeGmsh._kernel.defs.rebar import Cage
from apeGmsh.opensees import OpenSeesModel, apeSees

ZC = 1.0  # the cut plane (a mesh plane: the column is 3 x 1.0 tall, size 0.5)


def _full(tmp_path):  # type: ignore[no-untyped-def]
    with apeGmsh(model_name="sub_col", verbose=False, units="N_mm_s") as g:
        vol = g.model.geometry.add_box(0, 0, 0, 1.0, 1.0, 3.0)
        g.physical.add_volume([vol], name="Concrete")
        g.model.sync()
        bot = g.model.select(dim=2).on_plane((0, 0, 0), (0, 0, 1), tol=1e-6).tags()
        top = g.model.select(dim=2).on_plane((0, 0, 3.0), (0, 0, 1), tol=1e-6).tags()
        g.physical.add_surface(bot, name="Fixed")
        g.physical.add_surface(top, name="Top")
        bar = g.rebar.bar([(0.3, 0.3, 0.05), (0.3, 0.3, 2.95)], db=0.02,
                          material="steel", name="L1")
        g.rebar.place(Cage(bars=(bar,)), into="Concrete", coupling="embedded",
                      perfect=1.0e8, emit_elements=True)
        with g.loads.case("selfweight"):
            g.loads.volume("Concrete", force_per_volume=(0.0, 0.0, -2.4e-5))
        with g.loads.case("axial"):
            g.loads.surface.traction("Top", vector=(0.0, 0.0, -1.0))
        g.mesh.sizing.set_global_size(0.5)
        g.mesh.generation.generate(dim=3)
        fem = g.mesh.queries.get_fem_data(dim=3)
    ops = apeSees(fem, element_tags="fem", units="N_mm_s")
    ops.model(ndm=3, ndf=3)
    ops.uniaxialMaterial.Steel02(fy=434.0, E=2.0e5, b=0.01, name="steel")
    c = ops.nDMaterial.ElasticIsotropic(E=3.0e4, nu=0.2)
    ops.element.FourNodeTetrahedron(pg="Concrete", material=c)
    ops.fix(pg="Fixed", dofs=(1, 1, 1))
    with ops.stage(name="gravity") as s:
        with s.pattern(series=ops.timeSeries.Linear()) as p:
            p.from_model("selfweight")
            p.from_model("axial")
        s.analysis(test=ops.test.NormDispIncr(tol=1e-6, max_iter=20),
                   algorithm=ops.algorithm.Newton(),
                   integrator=ops.integrator.LoadControl(dlam=0.5),
                   constraints=ops.constraints.Transformation(),
                   numberer=ops.numberer.RCM(), system=ops.system.UmfPack(),
                   analysis=ops.analysis.Static())
        s.run(n_increments=2, dt=0.5)
    path = tmp_path / "full.h5"
    ops.h5(str(path))
    return path


def _lines(txt: str, kind: str) -> list[list[str]]:
    return [ln.split() for ln in txt.splitlines() if ln.startswith(kind + " ")]


def test_storey_keeps_tags_and_drops_the_rest(tmp_path) -> None:  # type: ignore[no-untyped-def]
    full = OpenSeesModel.from_h5(_full(tmp_path))
    xyz = dict(zip((int(i) for i in full.fem.nodes.ids), np.asarray(full.fem.nodes.coords)))
    inside = {n for n, p in xyz.items() if p[2] < ZC - 1e-9}

    with pytest.warns(UserWarning, match="recorder") if full.recorders() else _null():
        sub = full.submodel(lambda p: p[:, 2] < ZC - 1e-9)

    # Elements: exactly the full model's records with a node inside, same tags.
    cells = {int(e): [int(n) for n in c] for g in full.fem.elements for e, c in zip(g.ids, g.connectivity)}

    def nodes(r):  # type: ignore[no-untyped-def]
        return cells[int(r.fem_eid)] if int(r.fem_eid) >= 0 else [int(n) for n in r.connectivity]

    want = {int(r.tag) for r in full.elements() if any(n in inside for n in nodes(r))}
    assert {int(r.tag) for r in sub.elements()} == want
    kept = {n for r in sub.elements() for n in nodes(r)}
    assert {int(i) for i in sub.fem.nodes.ids} == kept
    # Ties: every node named is kept; none dropped that could have stayed.
    from apeGmsh.opensees._internal.submodel import _tie_nodes
    assert sub._embedded_rebars
    assert all(set(_tie_nodes(t.args)) <= kept for t in sub._embedded_rebars)
    assert {t.ele_tag for t in sub._embedded_rebars} == {
        t.ele_tag for t in full._embedded_rebars if set(_tie_nodes(t.args)) <= kept}

    # Boundary label: kept nodes at or above the cut, and none of them fixed.
    cut = {int(i) for i in sub.fem.nodes.labels.node_ids("Cut")}
    assert cut == kept - inside and cut
    assert all(xyz[n][2] >= ZC - 1e-9 for n in cut)

    # The deck: same node / element tags as the full deck, no top traction.
    full_tcl = full.build("tcl")
    sub_tcl = sub.build("tcl")
    full_el = {ln[2]: ln for ln in _lines(full_tcl, "element")}
    for ln in _lines(sub_tcl, "element"):
        assert full_el[ln[2]] == ln
    assert {int(ln[1]) for ln in _lines(sub_tcl, "node")} == kept
    fixed = {int(ln[1]) for ln in _lines(sub_tcl, "fix")}
    assert not fixed & cut
    loaded = {int(ln[1]) for ln in _lines(sub_tcl, "load")}
    assert loaded <= kept
    top = {n for n, p in xyz.items() if abs(p[2] - 3.0) < 1e-9}
    assert not loaded & top
    assert "recorder" not in sub_tcl

    # Round trip: the written storey reads back with the same deck.
    path = tmp_path / "storey.h5"
    sub.to_h5(path)
    back = OpenSeesModel.from_h5(path)
    assert back.build("tcl").split("\n", 1)[1] == sub_tcl.split("\n", 1)[1]
    assert {int(i) for i in back.fem.nodes.labels.node_ids("Cut")} == cut


class _null:
    def __enter__(self):  # type: ignore[no-untyped-def]
        return self

    def __exit__(self, *a):  # type: ignore[no-untyped-def]
        return False


def test_element_groups_keep_their_kept_members(tmp_path) -> None:  # type: ignore[no-untyped-def]
    full = OpenSeesModel.from_h5(_full(tmp_path))
    sub = full.submodel(lambda p: p[:, 2] < ZC - 1e-9)
    kept = {int(i) for i in sub.fem.elements.ids}
    want = {int(i) for i in full.fem.elements.physical.element_ids("Concrete")} & kept
    got = {int(i) for i in sub.fem.elements.physical.element_ids("Concrete")}
    assert got == want and got
    path = tmp_path / "storey.h5"
    sub.to_h5(path)
    back = OpenSeesModel.from_h5(path)
    assert {int(i) for i in back.fem.elements.physical.element_ids("Concrete")} == want


def test_a_stream_it_cannot_cut_refuses_by_name(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import dataclasses
    full = OpenSeesModel.from_h5(_full(tmp_path))
    masses = dataclasses.replace(full, _masses=(object(),))
    with pytest.raises(NotImplementedError, match="masses"):
        masses.submodel(lambda p: p[:, 2] < ZC - 1e-9)
    with pytest.raises(ValueError, match="no node is inside"):
        full.submodel(lambda p: p[:, 2] < -1.0)


def test_stages_patterns_keeps_the_loads_and_runs_nothing(tmp_path) -> None:  # type: ignore[no-untyped-def]
    full = OpenSeesModel.from_h5(_full(tmp_path))
    keep = full.submodel(lambda p: p[:, 2] < ZC - 1e-9)
    flat = full.submodel(lambda p: p[:, 2] < ZC - 1e-9, stages="patterns")
    assert not flat.stages() and len(flat.patterns()) == 1
    tcl = flat.build("tcl")
    assert "analyze" not in tcl and "algorithm" not in tcl and "integrator" not in tcl
    # The same loads as the kept stage, now declared at model level.
    loads = sorted(" ".join(ln) for ln in _lines(tcl.replace("    load ", "load "), "load"))
    kept = sorted(" ".join(ln) for ln in _lines(keep.build("tcl").replace("    load ", "load "), "load"))
    assert loads == kept and loads
    path = tmp_path / "flat.h5"
    flat.to_h5(path)
    assert OpenSeesModel.from_h5(path).build("tcl").split("\n", 1)[1] == tcl.split("\n", 1)[1]
