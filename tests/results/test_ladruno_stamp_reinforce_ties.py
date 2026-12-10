"""A ``.ladruno`` of a reinforced model stamps ``element_index_space="fem"``.

The ``LadrunoEmbeddedRebar`` ties are bridge-minted elements the archive keeps
under ``/opensees/constraints/embeddedRebar``, not in its element table. The
stamp counted them as unknown ids and withheld ``"fem"``, so the viewer refused
every element result of the run (damage, stresses) on the concrete.
"""
from __future__ import annotations

import gmsh
import numpy as np

from apeGmsh import apeGmsh
from apeGmsh.opensees import apeSees
from apeGmsh.results.readers._ladruno_provenance import (
    _is_fem_index_space,
    _program_facts,
)


def _reinforced_archive(path):  # type: ignore[no-untyped-def]
    with apeGmsh(model_name="stamp_ties", verbose=False, units="N_mm_s") as g:
        box = g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
        p0 = gmsh.model.occ.addPoint(0.5, 0.5, 0.2)
        p1 = gmsh.model.occ.addPoint(0.5, 0.5, 0.8)
        ln = gmsh.model.occ.addLine(p0, p1)
        g.model.sync()
        g.mesh.sizing.set_global_size(0.4)
        g.mesh.generation.generate(3)
        g.physical.add(3, [box], name="concrete")
        g.physical.add(1, [ln], name="rebar")
        g.reinforce(host="concrete", bars="rebar", perfect=1.0e12, bar_diameter=0.02)
        fem = g.mesh.queries.get_fem_data(dim=3)
    ops = apeSees(fem, element_tags="fem")
    ops.model(ndm=3, ndf=3)
    ops.nDMaterial.ElasticIsotropic(E=30e9, nu=0.2, rho=0.0, name="c")
    ops.element.FourNodeTetrahedron(pg="concrete", material="c")
    ops.h5(str(path))
    return fem


def test_ties_pair_as_minted_and_the_solids_stamp_fem(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "model.h5"
    fem = _reinforced_archive(path)
    *_, pairing, _units = _program_facts(path)

    import h5py
    with h5py.File(path, "r") as f:
        ties = f["opensees/constraints/embeddedRebar/ele_tag"][()].astype(int)
    assert len(ties) == len(fem.elements.reinforce_ties) > 0
    assert all(pairing[int(t)] == -1 for t in ties)

    solids = np.array(sorted(t for t, e in pairing.items() if e == t))
    model_tags = np.array(sorted({*solids.tolist(), *ties.tolist()}))
    # The recorder wrote rows for the solids; the ties sit in MODEL/ELEMENTS only.
    assert _is_fem_index_space(model_tags, solids, pairing)
