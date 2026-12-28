"""Warrant rows: ADR 0121 D3, invariants 9 and 10.

A member that behaves differently on stock OpenSees and on the Ladruno fork
is *Warranted* when its warrant row is green: its fork test **passed** in
``live-fork``, and its stock test passed in ``live-stock``, where the stock
test either pins a refusal (``refused``: a ``pytest.raises`` before
``analyze`` whose error names the fork) or checks the stock answer against
an oracle (``honest``). Every other member is Inventory. Nobody fills in a
status: a row only says which two tests decide it, and the lanes decide.

Each live lane sets ``APEGMSH_WARRANT_LANE`` (``stock`` in the ``live-stock``
job of ``tests.yml``, ``fork`` in ``live-fork.yml``). With it set, the root
``tests/conftest.py`` applies the rule of D3 and invariant 10:

* a row test of this lane that skips (or xfails) **fails the lane**: its
  report turns into a failure that names the row;
* a row test of this lane that the run did not select at all (a dropped
  marker, a renamed function) is a usage error before any test runs;
* ruling 3: a fork-lane row test marked ``ladruno_mkl`` that skips with the
  ``ladruno_mkl:`` reason stays a skip. It counts for the lane's green, as
  every ``ladruno_mkl`` skip does, and never for the member: the terminal
  summary reports that side as not green, so the member stays Inventory.

``tests/opensees/unit/test_warrant_rows.py`` locks the registry (node ids
exist, markers fit the lanes, a refused row's stock test holds a
``pytest.raises`` that names the fork, roster rows cite the row's tests)
and invariant 9 over the fork members (``GRANDFATHERED_FORK_MEMBERS``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

#: The environment switch each live lane sets.
LANE_ENV = "APEGMSH_WARRANT_LANE"
LANES = ("stock", "fork")
STOCK_STATES = ("refused", "honest")

#: The reason prefix ``tests/opensees/integration_ladruno/conftest.py``
#: gives a ``ladruno_mkl`` skip (Pardiso missing from the build).
MKL_SKIP_PREFIX = "ladruno_mkl:"


@dataclass(frozen=True)
class WarrantRow:
    """One member, the two tests that decide its warrant, and its state."""

    member: str
    stock_state: str
    stock_test: str
    fork_test: str
    roster: str | None = None

    def test_for(self, lane: str) -> str:
        return self.stock_test if lane == "stock" else self.fork_test


_TET = "tests/opensees/live/test_tet10_volume_live.py::"
_AEM = "tests/opensees/live/test_aem_blocks_live.py::"
_MEMBRANE = "tests/opensees/live/test_ladruno_membrane_live.py::"
_FORCE_BEAM = "tests/opensees/live/test_ladruno_force_beam_column_live.py::"
_MPM_STOCK = "tests/opensees/mpm/test_mpm_live_refusal.py::"
_MPM_FORK = "tests/opensees/integration_ladruno/test_mpm_deck_fork.py::"
_MPM_GRIDVEL = "tests/opensees/integration_ladruno/test_mpm_gridvel_live.py::"
_MPM_STAGE = "tests/opensees/integration_ladruno/test_mpm_stage_live.py::"
_MPM_MODE = "tests/opensees/integration_ladruno/test_mpm_mode_live.py::"


def _mpm_row(member: str, stock: str, fork: str,
             fork_file: str = _MPM_FORK) -> "WarrantRow":
    """An ``mpm`` member (ADR 0134 D7): deck-only, so the live route refuses
    it on stock (and on the fork); the fork test runs an emitted deck."""
    return WarrantRow(
        member=f"mpm.{member}",
        stock_state="refused",
        stock_test=_MPM_STOCK + f"test_live_refuses_mpm_{stock}_naming_the_fork",
        fork_test=fork_file + f"test_mpm_{fork}_on_fork",
    )

ROWS: tuple[WarrantRow, ...] = (
    # Refused exemplar. Stock TenNodeTetrahedron reads 1/6 of the true
    # stiffness (roster D1); the live emitter refuses it on stock at emit
    # time, before analyze, with an error that names the fork; and
    # the fork meets the closed form K = E*A/H.
    WarrantRow(
        member="TenNodeTetrahedron",
        stock_state="refused",
        stock_test=_TET + "test_live_emitter_refuses_tet10_on_stock",
        fork_test=_TET + "test_tet10_block_matches_closed_form_on_a_fixed_fork",
        roster="D1",
    ),
    # Honest exemplar. FourNodeTetrahedron meets the same closed form on
    # both engines.
    WarrantRow(
        member="FourNodeTetrahedron",
        stock_state="honest",
        stock_test=_TET + "test_tet4_block_matches_closed_form",
        fork_test=_TET + "test_tet4_block_matches_closed_form_on_the_fork",
    ),
    WarrantRow(
        member="LadrunoMembrane",
        stock_state="refused",
        stock_test=_MEMBRANE + "test_live_emitter_refuses_ladruno_membrane_on_stock",
        fork_test=_MEMBRANE + "test_ladruno_membrane_distributes_pressure_to_supports_on_fork",
        roster="D10",
    ),
    WarrantRow(
        member="LadrunoForceBeamColumn",
        stock_state="refused",
        stock_test=_FORCE_BEAM + "test_live_emitter_refuses_ladruno_force_beam_column_on_stock",
        fork_test=_FORCE_BEAM + "test_ladruno_force_beam_column_cantilever_matches_closed_form_on_fork",
        roster="D11",
    ),
    # ADR 0146 D3: what ``ops.aem.blocks`` emits for each interface.
    WarrantRow(
        member="LadrunoAEMInterface2D",
        stock_state="refused",
        stock_test=_AEM + "test_live_emitter_refuses_aem_blocks_on_stock",
        fork_test=_AEM + "test_a_pulled_column_of_blocks_stretches_by_e_on_the_fork",
    ),
    # The ``mpm`` family (ADR 0134 D7): one row per member.
    _mpm_row("Grid", "grid", "grid_hosts_the_particle_set"),
    _mpm_row("Body", "body", "body_seeds_the_lattice"),
    _mpm_row("Fix", "fix", "fix_holds_the_xmin_face"),
    _mpm_row("Wall", "wall", "wall_holds_the_ymin_face"),
    # ADR 0134 Amendment 3 (#3064): fork cfe478254 applies gridvel in mode F.
    _mpm_row("Gridvel", "gridvel", "gridvel_moves_the_body_at_v",
             _MPM_GRIDVEL),
    _mpm_row("GridvelAffine", "gridvel_affine",
             "gridvel_affine_prescribes_l_times_x_minus_ref", _MPM_GRIDVEL),
    _mpm_row("Gravity", "gravity", "gravity_accelerates_the_free_body"),
    _mpm_row("TimeSeries", "time_series", "time_series_ramps_the_gravity"),
    _mpm_row("Damping", "damping", "damping_runs_to_the_last_step"),
    _mpm_row("Flip", "flip", "flip_runs_to_the_last_step"),
    _mpm_row("MassCutoff", "mass_cutoff", "mass_cutoff_runs_to_the_last_step"),
    _mpm_row("Safety", "safety", "safety_admits_a_step_the_default_refuses"),
    _mpm_row("Units", "units", "units_reach_the_results"),
    _mpm_row("Output", "output", "output_writes_a_valid_ladruno"),
    # ADR 0134 Amendment 4 (#3120): the fork's soil stage walk, mode F.
    _mpm_row("Stage", "stage", "stage_walks_the_druckerprager_particles",
             _MPM_STAGE),
    # ADR 0134 Amendment 7: the matrix-free implicit engine, on node blocks.
    _mpm_row("Mode", "mode", "mode_quasistatic_column_stands_under_its_weight",
             _MPM_MODE),
    _mpm_row("Solver", "solver", "solver_settings_reach_the_engine",
             _MPM_MODE),
    _mpm_row("Analyze", "analyze", "analyze_takes_every_step"),
)

#: The fork members that predate the freeze (ADR 0121 D4, ruling 5): the
#: live emitter's ``_FORK_ONLY_ELEMENTS`` and ``_FORK_ONLY_INTEGRATORS``,
#: and the material classes whose docstring carries the fork command header
#: or a 33xxx tag (``test_warrant_rows.py::is_fork_material``); 42 at the
#: freeze point. They stay Inventory with no deadline (X4). Invariant 9: any
#: other fork member ships with a ``refused`` warrant row. Never add a name
#: here; remove one when the member goes.
GRANDFATHERED_FORK_MEMBERS = frozenset({
    # fork material classes
    "LadrunoBondSlip", "LadrunoCohesiveHinge", "LadrunoCohesiveHingeBiaxial",
    "LadrunoConcrete3D", "LadrunoJ2", "LadrunoJ2Finite", "LadrunoRCConcrete",
    "LadrunoRCFiniteStrain", "LadrunoRebarBuckling", "LadrunoSANISAND",
    "LadrunoUniaxialJ2", "LogStrain", "LogStrain2D", "InitDefGrad",
    "StagedStrain",
    # _FORK_ONLY_ELEMENTS
    "BezierTri6", "BezierTet10", "LadrunoEmbeddedRebar", "LadrunoBrick",
    "LadrunoBrick20", "LadrunoLST", "LadrunoQuad", "LadrunoCST", "LadrunoUP",
    "LadrunoKinematicCoupling", "LadrunoDistributingCoupling",
    "LadrunoEmbeddedNode", "LadrunoRigidBody", "LadrunoDispBeamColumn",
    "LadrunoIMKBeam",
    # _FORK_ONLY_INTEGRATORS
    "ExplicitBathe", "ExplicitBatheLNVD", "CentralDifferenceLadruno",
    "LadrunoArcLength", "LadrunoDynamicRelaxation", "LadrunoIndirectControl",
    "LadrunoLoadControl", "LadrunoHHT", "LadrunoGeneralizedAlpha",
    "CentralDifferenceSMS", "ExplicitBatheSMS", "ExplicitBatheLNVDSMS",
})

#: ``len(GRANDFATHERED_FORK_MEMBERS)`` at the freeze point (PR-2 #1691, 1d515405);
#: the X4 handoff. The set may shrink, never grow past it.
FREEZE_POINT_FORK_MEMBERS = 42


def lane_from_env(environ: Mapping[str, str]) -> str | None:
    """The lane named by ``APEGMSH_WARRANT_LANE``, or ``None`` when unset.

    An unknown value raises: a typo must not switch the rule off.
    """
    value = environ.get(LANE_ENV, "").strip()
    if not value:
        return None
    if value not in LANES:
        raise ValueError(
            f"{LANE_ENV}={value!r} is not a warrant lane; use one of {LANES}"
        )
    return value


def lane_tests(lane: str) -> dict[str, WarrantRow]:
    """Node id of each row test that runs in ``lane``, to its row."""
    return {row.test_for(lane): row for row in ROWS}


def skip_failure(
    lane: str, row: WarrantRow, reason: str, markers: frozenset[str],
    *, xfail: bool = False,
) -> str | None:
    """Why a skip of ``row``'s ``lane`` test fails the lane, or ``None``.

    ``None`` only for ruling 3: a ``ladruno_mkl`` test in the fork lane that
    skipped because the build lacks Pardiso. That skip counts for the lane
    and never for the member (:func:`side_green`).
    """
    if (
        not xfail
        and lane == "fork"
        and "ladruno_mkl" in markers
        and reason.startswith(MKL_SKIP_PREFIX)
    ):
        return None
    what = "xfailed" if xfail else "skipped"
    return (
        f"warrant row {row.member!r}: its {lane} test {what} in its own "
        f"lane ({reason}). ADR 0121 D3: a warrant test that skips in its "
        f"lane fails the lane."
    )


def side_green(outcome: str) -> bool:
    """A member's side is green only when its own test passed."""
    return outcome == "passed"
