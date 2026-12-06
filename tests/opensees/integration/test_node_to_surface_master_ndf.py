"""A ``node_to_surface`` master takes ndf 6, the ndf of its phantoms.

The master is ``rigidLink beam``-ed to 6-DOF phantom nodes. A free-point
master that no element touches used to fall to the ``ops.model`` envelope
(3 in a solid model), so the deck said ``node <m> x y z`` with ndf 3 and
OpenSees rejected the links; a 6-DOF ``fix`` on it was refused at build, and
``ops.ndf`` could not reach it (a mesh node, not a decoupled one).
"""
from __future__ import annotations

import re
import warnings
from typing import Any

import pytest

from apeGmsh.opensees import apeSees
from apeGmsh.opensees._internal.build.errors import BridgeError


def _block_fem(*, master_on_block: bool = False) -> Any:
    from apeGmsh import apeGmsh

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = apeGmsh(model_name="n2s_master", verbose=False)
    g.begin()
    try:
        g.model.geometry.add_box(0, 0, 0, 1, 1, 1, label="block")
        g.model.select(None, dim=3).to_physical(name="body")
        g.model.sync()
        g.model.select(dim=2).on_plane(
            (0, 0, 1.0), (0, 0, 1), tol=1e-6).to_label("Top")
        if master_on_block:
            master = "corner"
            g.model.select(dim=0).on_plane(
                (0, 0, 1.0), (0, 0, 1), tol=1e-6).on_plane(
                (1.0, 0, 0), (1, 0, 0), tol=1e-6).on_plane(
                (0, 1.0, 0), (0, 1, 0), tol=1e-6).to_label(master)
        else:
            master = "pt"
            g.model.geometry.add_point(x=0.5, y=0.5, z=1.5, label=master)
        g.constraints.node_to_surface(master, "Top", name="cap")
        g.mesh.sizing.set_global_size(0.5)
        g.mesh.generation.generate(dim=3)
        return g.mesh.queries.get_fem_data(), master
    finally:
        g.end()


def _bridge(fem: Any) -> Any:
    ops = apeSees(fem)
    ops.model(ndm=3, ndf=3)
    mat = ops.nDMaterial.ElasticIsotropic(E=30e9, nu=0.2, rho=0.0, name="m")
    ops.element.FourNodeTetrahedron(pg="body", material=mat)
    return ops


def test_free_point_master_is_emitted_with_ndf_6(tmp_path: Any) -> None:
    fem, label = _block_fem()
    (master,) = [int(n) for n, _ in fem.nodes.select(target=label)]
    ops = _bridge(fem)
    # A 6-DOF fix on the master used to fail G3 ("ndf is only 3").
    ops.fix(nodes=[master], dofs=(0, 1, 0, 1, 0, 1))
    deck = tmp_path / "m.tcl"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ops.tcl(str(deck), flat=True)
    text = deck.read_text(encoding="utf-8")
    line = re.search(rf"^node {master} .*$", text, re.M)
    assert line is not None
    assert line.group(0).rstrip().endswith("-ndf 6"), line.group(0)
    assert re.search(rf"^rigidLink beam {master} \d+", text, re.M)


def test_master_sized_by_a_3dof_element_fails_loud(tmp_path: Any) -> None:
    fem, _ = _block_fem(master_on_block=True)
    ops = _bridge(fem)
    with pytest.raises(BridgeError, match=r"node_to_surface 'cap'.*ndf 3"):
        ops.tcl(str(tmp_path / "m.tcl"), flat=True)
