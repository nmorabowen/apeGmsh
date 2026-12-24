"""One element class recorded with two integration rules (#3510).

A recorder writes one ``MODEL/ELEMENTS`` group per class **and rule**:
``64-DispBeamColumn3d[1000:1]`` and ``[1000:2]`` for a model whose columns
and beams use two ``beamIntegration`` rules. Two readers took the class
alone for the group's identity:

* the FEMData read from the file kept the last group only, on ``.ladruno``
  and ``.mpco``;
* ``.ladruno`` line stations, fibre stations and Gauss points of every
  group took the first group's ``GP_PARAM``.

The files are written by hand in the recorders' layout; the live test in
``tests/opensees/integration_ladruno/test_two_integration_rules_live.py``
reads the fork's own files.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from apeGmsh.mesh._element_types import ElementNodeCountMixedWarning
from apeGmsh.mesh._femdata_ladruno_io import read_fem_from_ladruno
from apeGmsh.mesh._femdata_mpco_io import read_fem_from_mpco
from apeGmsh.results.readers import _ladruno_element_io as eio

CLS = "64-DispBeamColumn3d"
LOBATTO5 = [-1.0, -np.sqrt(3.0 / 7.0), 0.0, np.sqrt(3.0 / 7.0), 1.0]
LOBATTO3 = [-1.0, 0.0, 1.0]
ELEMENTS = {1: [[1, 1, 2]], 2: [[2, 2, 3], [3, 3, 4]]}
RULES = {1: LOBATTO5, 2: LOBATTO3}


def _model(f: h5py.File, elements: dict[int, list[list[int]]], *,
           ladruno: bool) -> h5py.Group:
    model = f.create_group("MODEL")
    n = max(max(row[1:]) for rows in elements.values() for row in rows)
    model["NODES/ID"] = np.arange(1, n + 1).reshape(-1, 1)
    model["NODES/COORDINATES"] = np.arange(3.0 * n).reshape(n, 3)
    for cust, rows in elements.items():
        name = f"ELEMENTS/{CLS}[1000:{cust}]"
        if not ladruno:
            model[name] = np.array(rows)
            continue
        g = model.create_group(name)
        g["CONNECTIVITY"] = np.array(rows)
        g.attrs["TOPOLOGY"] = "line"
        g.attrs["PARAM_DOMAIN"] = "[-1,1]"
        g.attrs["FAMILY"] = "lagrange"
        g["QUADRATURE/GP_PARAM"] = np.array(RULES[cust]).reshape(-1, 1)
    return model


def _buckets(f: h5py.File, token: str, comp: str, *, level: int) -> h5py.Group:
    """One bucket per rule under ``token``, one component per station."""
    on = f.create_group("ON_ELEMENTS")
    for cust, rows in ELEMENTS.items():
        n_gp = len(RULES[cust])
        b = on.create_group(f"{token}/{CLS}[1000:{cust}:0]")
        b["ID"] = np.array([[r[0]] for r in rows])
        b["DATA"] = np.zeros((1, len(rows), n_gp))
        cm = b.create_group("COLUMN_MAP")
        cm.attrs["COMP_NAMES"] = "\n".join([comp] * n_gp)
        cm["GAUSS_ID"] = np.arange(n_gp)
        cm["MULTIPLICITY"] = np.ones(n_gp, dtype=int)
        cm["NUM_COMP"] = np.ones(n_gp, dtype=int)
        cm["LEVELS"] = np.full(n_gp, level)
    return on


def _assert_own_positions(element_index, xi) -> None:
    for eid, rule in ((1, LOBATTO5), (2, LOBATTO3), (3, LOBATTO3)):
        np.testing.assert_allclose(xi[element_index == eid], rule,
                                   err_msg=f"element {eid}")


@pytest.mark.parametrize("ladruno", [True, False], ids=["ladruno", "mpco"])
def test_fem_from_file_keeps_every_group_of_a_class(
        tmp_path: Path, ladruno: bool) -> None:
    with h5py.File(tmp_path / "m.h5", "w") as f:
        model = _model(f, ELEMENTS, ladruno=ladruno)
        fem = (read_fem_from_ladruno if ladruno else read_fem_from_mpco)(model)
    assert fem.elements.ids.tolist() == [1, 2, 3]
    (group,) = fem.elements
    assert group.connectivity.tolist() == [[1, 2], [2, 3], [3, 4]]
    assert fem.info.n_elems == 3
    assert [(t.gmsh_name, t.count) for t in fem.info.types] == [
        ("DispBeamColumn3d", 3)]


def test_two_node_counts_of_a_class_warn_by_name(tmp_path: Path) -> None:
    """LadrunoUP T3 + Q4 in one mesh: one class, two rules, two widths."""
    with h5py.File(tmp_path / "m.h5", "w") as f:
        model = _model(f, {1: [[1, 1, 2, 3]], 2: [[2, 1, 2, 3, 4]]},
                       ladruno=True)
        with pytest.warns(ElementNodeCountMixedWarning,
                          match=r"3 and 4 nodes.*\[2\] are left out"):
            fem = read_fem_from_ladruno(model)
    assert fem.elements.ids.tolist() == [1]
    assert fem.info.n_elems == 1


def test_line_stations_sit_at_their_own_rule(tmp_path: Path) -> None:
    with h5py.File(tmp_path / "m.h5", "w") as f:
        model = _model(f, ELEMENTS, ladruno=True)
        on = _buckets(f, "section.force", "P", level=2)
        _v, ei, xi = eio.read_line_station_slab(
            on, "axial_force", model_elements=model["ELEMENTS"],
            t_idx=np.array([0]), element_ids=None)
    _assert_own_positions(ei, xi)


def test_fibre_stations_sit_at_their_own_rule(tmp_path: Path) -> None:
    with h5py.File(tmp_path / "m.h5", "w") as f:
        model = _model(f, ELEMENTS, ladruno=True)
        on = _buckets(f, "section.fiber.stress", "sigma11", level=4)
        slab = eio.read_fiber_slab(
            on, model["ELEMENTS"], None, "fiber_stress",
            t_idx=np.array([0]), element_ids=None, gp_indices=None)
    _assert_own_positions(slab[1], slab[3])


def test_gauss_points_sit_at_their_own_rule(tmp_path: Path) -> None:
    with h5py.File(tmp_path / "m.h5", "w") as f:
        model = _model(f, ELEMENTS, ladruno=True)
        on = _buckets(f, "stresses", "sigma11", level=3)
        _v, ei, xi = eio.read_gauss_slab(
            on, model["ELEMENTS"], "stress_xx",
            t_idx=np.array([0]), element_ids=None)
    _assert_own_positions(ei, xi[:, 0])


def test_a_bucket_with_no_group_of_its_own_takes_no_siblings_positions(
        tmp_path: Path) -> None:
    with h5py.File(tmp_path / "m.h5", "w") as f:
        elements = _model(f, ELEMENTS, ladruno=True)["ELEMENTS"]
        assert eio._gp_param_for(elements, f"{CLS}[1000:3:0]") is None
        # ``[1000:1]`` is not a prefix of rule 12, whatever its text.
        assert eio._gp_param_for(elements, f"{CLS}[1000:12:0]") is None
        del elements[f"{CLS}[1000:2]"]
        # The class's only group holds every element of the class.
        assert eio._gp_param_for(elements, f"{CLS}[1000:3:0]").shape == (5, 1)
