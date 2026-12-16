"""ADR 0143 S2d: compose and ``Assembly`` carry the host's building registration.

The rule (``internal_docs/proposal_building_zone.md``, agreed point 6 and
invariant 7; ADR 0143 Amendment 1): the merged snapshot keeps the **host's**
registration only, and each instance whose file carried its own gets one
``ComposeDroppedStreamWarning``, because a rotation, a translation and two
level ladders have no safe merge. An assembly with no host carries none.
Oracles, each independent of the code under test:

* the host's registration, written by hand here, comes back equal (row order
  included) from ``asm.fem()``, and again from ``FEMData.from_h5`` after
  ``fem.to_h5`` and after ``apeSees(fem).h5``;
* an instance's registration never reaches the merged snapshot, hosted or
  not, and its file is named once per instance: two instances of one file
  are two warnings, one naming each label;
* an assembly whose files carry no registration stays silent under
  ``simplefilter("error", ComposeDroppedStreamWarning)``;
* ``instance(anchor=)`` composes its instance once more to place it, and
  that compose adds no warning.

The mutation check is in the PR body: with either ``building`` carry in
``mesh/_compose.py`` removed, the host tests fail.
"""
from __future__ import annotations

import math
import warnings
from pathlib import Path

import pytest

from apeGmsh._kernel.building import BuildingRegistration, GridLine
from apeGmsh.assembly import Assembly
from apeGmsh.mesh import FEMData
from apeGmsh.mesh._compose import ComposeDroppedStreamWarning
from tests.assembly.test_two_instances_one_tie import (
    block_fem,
    declare_block,
    plate_fem,
    write_instance,
)

#: The host's registration: rows deliberately unsorted (row order is kept),
#: one orthogonal family and one 30-degree family.
HOST_REG = BuildingRegistration(
    levels=(0.0, 4.0, 10.0),
    names=("Base", "L1", "Roof"),
    grids=(
        GridLine(name="B", family="letters", p0=(10.0, -1.0), p1=(10.0, 11.0)),
        GridLine(name="A", family="letters", p0=(0.0, -1.0), p1=(0.0, 11.0)),
        GridLine(name="S1", family="skew", p0=(0.0, 0.0),
                 p1=(10.0 * math.cos(math.pi / 6), 10.0 * math.sin(math.pi / 6))),
    ),
    tol=1e-6,
)
#: An instance's own registration, different from the host's.
INSTANCE_REG = BuildingRegistration(
    levels=(0.0, 5.0), names=("Foot", "Cap"), grids=(), tol=1e-6)


@pytest.fixture(scope="module")
def files(tmp_path_factory) -> dict:
    d = tmp_path_factory.mktemp("building_carry")
    plate = plate_fem(d)
    block = block_fem(d)
    return {
        "host": plate.with_building(HOST_REG),
        "bare_host": plate,
        "block": write_instance(d / "block.h5", block, declare_block),
        "block_reg": write_instance(
            d / "block_reg.h5", block.with_building(INSTANCE_REG), declare_block),
    }


def _fem(host, *sources, anchor: bool = False) -> tuple[FEMData, list]:
    """``asm.fem()`` of ``sources`` (instances ``p0``, ``p1``, ...) on ``host``,
    with every warning it raised."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        asm = Assembly("carry", host=host)
        for k, src in enumerate(sources):
            if anchor and k:
                asm.instance(f"p{k}", src, anchor="p0.top")
            else:
                asm.instance(f"p{k}", src, translate=(30.0 * k, 0.0, 0.0))
        fem = asm.fem()
    return fem, caught


def _dropped(caught: list) -> list[str]:
    return [str(w.message) for w in caught
            if issubclass(w.category, ComposeDroppedStreamWarning)]


# ---------------------------------------------------------------------------
# The host's registration is carried
# ---------------------------------------------------------------------------


def test_the_host_registration_rides_on_the_merged_snapshot(files):
    fem, caught = _fem(files["host"], files["block"])
    assert fem.building == HOST_REG
    assert fem.building.names == ("Base", "L1", "Roof")
    assert [g.name for g in fem.building.grids] == ["B", "A", "S1"]
    assert _dropped(caught) == []


def test_the_host_registration_survives_to_h5_and_from_h5(files, tmp_path: Path):
    fem, _ = _fem(files["host"], files["block"])
    path = tmp_path / "merged.h5"
    fem.to_h5(str(path))
    assert FEMData.from_h5(str(path)).building == HOST_REG


def test_the_host_registration_survives_the_bridge_write(files, tmp_path: Path):
    from apeGmsh.opensees import apeSees

    fem, _ = _fem(files["host"], files["block"])
    ops = apeSees(fem, _artifacts=False)
    ops.model(ndm=3, ndf=6)
    sec = ops.section.ElasticMembranePlateSection(E=30e3, nu=0.2, h=0.5)
    ops.element.ShellMITC4(pg="Slab", section=sec)
    steel = ops.nDMaterial.ElasticIsotropic(E=200e3, nu=0.3)
    ops.element.stdBrick(pg="p0.Vol", material=steel)
    path = tmp_path / "bridged.h5"
    ops.h5(str(path))
    assert FEMData.from_h5(str(path)).building == HOST_REG


def test_the_host_registration_does_not_move_the_snapshot_id(files):
    with_reg, _ = _fem(files["host"], files["block"])
    without, _ = _fem(files["bare_host"], files["block"])
    assert without.building is None
    assert with_reg.snapshot_id == without.snapshot_id


# ---------------------------------------------------------------------------
# An instance's registration is dropped, with one warning per instance
# ---------------------------------------------------------------------------


def test_an_instance_registration_is_dropped_with_one_warning(files):
    fem, caught = _fem(files["host"], files["block_reg"])
    assert fem.building == HOST_REG
    msgs = _dropped(caught)
    assert len(msgs) == 1
    assert "compose(label='p0')" in msgs[0]
    assert "building registration (2 levels, 0 grid lines)" in msgs[0]


def test_two_instances_of_one_file_are_two_warnings(files):
    fem, caught = _fem(files["host"], files["block_reg"], files["block_reg"])
    assert fem.building == HOST_REG
    msgs = _dropped(caught)
    assert len(msgs) == 2
    assert ["compose(label='p0')" in msgs[0], "compose(label='p1')" in msgs[1]] == [
        True, True]


def test_without_a_host_nothing_is_carried(files):
    fem, caught = _fem(None, files["block_reg"], files["block"])
    assert fem.building is None
    msgs = _dropped(caught)
    assert len(msgs) == 1 and "compose(label='p0')" in msgs[0]


def test_the_anchor_compose_adds_no_warning(files):
    _, caught = _fem(None, files["block_reg"], files["block_reg"], anchor=True)
    msgs = _dropped(caught)
    assert len(msgs) == 2
    assert "compose(label='p0')" in msgs[0] and "compose(label='p1')" in msgs[1]


def test_the_bridge_warns_once_per_instance_and_writes_no_building(
        files, tmp_path: Path):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        asm = Assembly("carry_bridge")
        asm.instance("p0", files["block_reg"])
        asm.bridge(ndm=3, ndf=3)
        asm.h5(tmp_path / "asm.h5")
    msgs = _dropped(caught)
    assert len(msgs) == 1 and "compose(label='p0')" in msgs[0]
    assert FEMData.from_h5(str(tmp_path / "asm.h5")).building is None


# ---------------------------------------------------------------------------
# Silence where no file carries one
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("host_key", ["host", "bare_host", None])
def test_no_instance_registration_is_silent(files, host_key):
    host = files[host_key] if host_key else None
    with warnings.catch_warnings():
        warnings.simplefilter("error", ComposeDroppedStreamWarning)
        asm = Assembly("quiet", host=host)
        asm.instance("p0", files["block"])
        asm.instance("p1", files["block"], translate=(30.0, 0.0, 0.0))
        fem = asm.fem()
    assert fem.building == (HOST_REG if host_key == "host" else None)
