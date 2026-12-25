"""Element results of a ``.ladruno`` mode stage.

``RESULTS/ON_ELEMENTS/MODES_OF_VIBRATION/DATA/STEP_<k>`` holds the ordinary
element buckets with one row per mode, and ``MODE`` / ``LAMBDA`` say which mode
each row is (``tests/results/_mode_elements_file.py`` writes the file). Each
mode stage reads its own row; the stage that holds the modes ignores the group;
a file without it refuses an element read of a mode as before.

Oracle: the arrays the builder wrote.
"""
from __future__ import annotations

import warnings
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from apeGmsh.results import Results, reconstruct_beam_span_diagrams
from apeGmsh.results.readers._ladruno import LadrunoReader
from apeGmsh.results.readers._ladruno_element_io import MissingElementResults
from apeGmsh.results.readers._ladruno_multi import LadrunoMultiPartitionReader
from apeGmsh.results.readers._protocol import ResultLevel
from tests.results._mode_elements_file import (
    BEAM,
    FORCE_BEAM,
    LAMBDA,
    MODAL,
    QUAD,
    SET,
    STAGE,
    XI,
    modal_values,
    put_bucket,
    write_modes,
)

HOST = "stage_0"
MODES = [(k, f"stage_0_mode_{k + 1}") for k in range(3)]
ELEMENT_READS = [
    ("read_elements", "localForce"),
    ("read_elements", "nodal_resisting_force_x"),
    ("read_line_stations", "axial_force"),
    ("read_gauss", "stress_xx"),
]


@pytest.fixture(autouse=True)
def _no_warning():
    """No read here has a reason to warn."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yield


# ---- a mode stage reads its own row --------------------------------------------


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 0, 1)])
@pytest.mark.parametrize("k, sid", MODES)
def test_each_mode_reads_its_own_row(tmp_path: Path, k: int, sid: str, order) -> None:
    """The row is found by ``MODE``, never by position."""
    path = write_modes(tmp_path / "m.ladruno", modes=order)
    with LadrunoReader(path) as r:
        raw = r.read_elements(sid, "localForce")
        np.testing.assert_array_equal(raw.values, modal_values("localForce", BEAM)[[k]])
        assert raw.element_ids.tolist() == [1, 2] and raw.time.tolist() == [0.0]

        ends = r.read_elements(sid, "nodal_resisting_moment_z")
        np.testing.assert_array_equal(
            ends.values, modal_values("globalForce", BEAM)[[k]][:, :, [2, 5]])

        gauss = r.read_gauss(sid, "stress_xy")
        np.testing.assert_array_equal(
            gauss.values, modal_values("stress", QUAD)[[k], 0][:, [2, 5, 8, 11]])
        assert gauss.element_index.tolist() == [4] * 4


@pytest.mark.parametrize("k, sid", MODES)
def test_line_stations_of_a_mode(tmp_path: Path, k: int, sid: str) -> None:
    """Both station sources: the elastic beams' ends, signed as in any stage,
    and the force beam's sections at their ``GP_PARAM``."""
    with LadrunoReader(write_modes(tmp_path / "m.ladruno")) as r:
        slab = r.read_line_stations(sid, "bending_moment_z")
    ends = modal_values("localForce", BEAM)[k][:, [2, 5]] * [-1.0, 1.0]
    sections = modal_values("section.force", FORCE_BEAM)[k, 0, 1::2]
    for eid, values, xi in ((1, ends[0], (-1, 1)), (2, ends[1], (-1, 1)), (3, sections, XI)):
        at = slab.element_index == eid
        np.testing.assert_array_equal(slab.values[0, at], values)
        np.testing.assert_array_equal(slab.station_natural_coord[at], xi)
    assert slab.values.shape == (1, 7)


def test_an_unnamed_local_force_yields_to_the_sections_of_the_mode(tmp_path: Path) -> None:
    """A ``localForce`` bucket whose columns name nothing is refused only for
    an element that no section bucket serves, looked up among the modes'."""
    path = write_modes(tmp_path / "m.ladruno")
    with h5py.File(path, "a") as f:
        put_bucket(f.create_group(f"{SET}/localForce/999-NoSuchBeam[1:0:0]"),
                   (3,), ["C1,C2,C3,C4,C5,C6"], 0, np.zeros((3, 1, 6)))
    with LadrunoReader(path) as r:
        got = r.read_line_stations("stage_0_mode_2", "axial_force", element_ids=np.array([3]))
        np.testing.assert_array_equal(
            got.values[0], modal_values("section.force", FORCE_BEAM)[1, 0, 0::2])
        with pytest.raises(ValueError, match="no section stations for 'shear_y'"):
            r.read_line_stations("stage_0_mode_2", "shear_y")


def test_ids_and_time_select_as_on_any_stage(tmp_path: Path) -> None:
    with LadrunoReader(write_modes(tmp_path / "m.ladruno")) as r:
        one = r.read_elements("stage_0_mode_2", "localForce", element_ids=np.array([2]), time_slice=-1)
        np.testing.assert_array_equal(one.values, modal_values("localForce", BEAM)[[1]][:, [1]])
        # Recorded, but not for this element: an empty selection, not a refusal.
        none = r.read_gauss("stage_0_mode_2", "stress_xx", element_ids=np.array([1]))
        assert none.values.shape == (1, 0)
        # The same for a token the element listing leaves to another level.
        assert r.read_elements("stage_0_mode_2", "section.force").values.shape == (1, 1, 6)
        none = r.read_elements("stage_0_mode_2", "section.force", element_ids=np.array([1]))
        assert none.element_ids.size == 0


def test_a_mode_stage_lists_what_it_serves(tmp_path: Path) -> None:
    with LadrunoReader(write_modes(tmp_path / "m.ladruno")) as r:
        listed = {lv: r.available_components("stage_0_mode_3", lv) for lv in ResultLevel}
    assert listed[ResultLevel.NODES] == ["displacement_x", "displacement_y"]
    assert listed[ResultLevel.ELEMENTS] == [
        "globalForce", "localForce", "nodal_resisting_force_local_x",
        "nodal_resisting_force_local_y", "nodal_resisting_force_x",
        "nodal_resisting_force_y", "nodal_resisting_moment_local_z",
        "nodal_resisting_moment_z",
    ]
    assert listed[ResultLevel.LINE_STATIONS] == ["axial_force", "bending_moment_z", "shear_y"]
    assert listed[ResultLevel.GAUSS] == ["stress_xx", "stress_xy", "stress_yy"]
    rest = set(ResultLevel) - {ResultLevel.NODES, ResultLevel.ELEMENTS,
                               ResultLevel.LINE_STATIONS, ResultLevel.GAUSS}
    assert all(listed[lv] == [] for lv in rest)


def test_the_results_api_reads_a_mode(tmp_path: Path) -> None:
    with Results.from_ladruno(write_modes(tmp_path / "m.ladruno")) as results:
        mode = results.modes[1]
        assert "axial_force" in mode.elements.line_stations.available_components()
        got = mode.elements.get(component="localForce", ids=[1]).values
    np.testing.assert_array_equal(got, modal_values("localForce", BEAM)[[1]][:, [0]])


# ---- the stage that holds the modes ignores the group ----------------------------


def test_the_host_stage_reads_and_lists_as_without_the_group(tmp_path: Path) -> None:
    """A stage with steps of its own: every listing and read is the file's
    without the group, and the group is not a component of it."""
    seen = []
    for name, forces in (("with", True), ("without", False)):
        path = write_modes(tmp_path / f"{name}.ladruno", forces=forces, host_steps=True)
        with LadrunoReader(path) as r:
            host = next(s for s in r.stages() if s.id == HOST)
            slab = r.read_line_stations(HOST, "axial_force")
            seen.append((
                host.n_steps, {lv: r.available_components(HOST, lv) for lv in ResultLevel},
                slab.values.tolist(), slab.element_index.tolist(),
                r.read_elements(HOST, "localForce").values.tolist(),
            ))
            with pytest.raises(MissingElementResults) as err:
                r.read_elements(HOST, "nodal_resisting_force_x")
            assert "MODES_OF_VIBRATION" not in str(err.value)
    assert seen[0] == seen[1]
    assert seen[0][0] == 2


@pytest.mark.parametrize("read, component", ELEMENT_READS)
def test_a_host_with_no_element_results_still_says_so(tmp_path: Path, read, component) -> None:
    """The modes' group is no element result of the stage: its reads refuse
    as on a file with none, not with an empty slab."""
    with LadrunoReader(write_modes(tmp_path / "m.ladruno")) as r:
        with pytest.raises(MissingElementResults, match="No element results"):
            getattr(r, read)(HOST, component)


def test_a_time_axis_inside_the_group_is_not_the_hosts(tmp_path: Path) -> None:
    path = write_modes(tmp_path / "m.ladruno")
    with h5py.File(path, "a") as f:
        f[f"{SET}/localForce/{BEAM}"].create_dataset("TIME", data=np.arange(3.0))
    with LadrunoReader(path) as r:
        assert r.stages()[0].n_steps == 0


def test_the_elements_of_a_mode_are_elements_of_the_file(tmp_path: Path) -> None:
    """A region recorder lists only its own elements in the model, so the ids
    of a mode's rows count too: for the tag translation and for the stamp."""
    from apeGmsh.results.readers._ladruno_provenance import _stage_element_tags

    path = write_modes(tmp_path / "m.ladruno")
    with h5py.File(path, "a") as f:
        del f[f"{STAGE}/MODEL/ELEMENTS"]
        rows = _stage_element_tags(f[STAGE])[1]
        assert np.unique(np.concatenate(rows)).tolist() == [1, 2, 3, 4]
    with LadrunoReader(path) as r:
        assert r._recorded_element_tags().tolist() == [1, 2, 3, 4]


def test_the_app_draws_no_element_result_of_a_mode(tmp_path: Path) -> None:
    """The app reads the host's Gauss fields only: a still of a mode's stress
    is refused, never drawn from the host stage's stress of the same name."""
    from apeGmsh.results._app_stills import ContourDataError, _app_contour

    with Results.from_ladruno(write_modes(tmp_path / "m.ladruno", host_steps=True)) as results:
        assert _app_contour(results, HOST, "stress_xx")["field"] == "stress"
        shape = _app_contour(results, "stage_0_mode_1", "displacement_x")
        assert shape["field"] == "MODES_OF_VIBRATION(U)"
        with pytest.raises(ContourDataError, match="mode"):
            _app_contour(results, "stage_0_mode_1", "stress_xx")


def test_a_span_diagram_of_a_mode_takes_no_load_of_the_model(tmp_path: Path) -> None:
    """A mode's end forces balance no pattern: its diagram is the straight line
    between them, whatever ``eleLoad`` the model holds."""
    model = SimpleNamespace(
        ndm=2, stages=(), elements=[SimpleNamespace(tag=1, fem_eid=1, connectivity=(1, 2))],
        nodes=[SimpleNamespace(tag=1, coords=(0.0, 0.0, 0.0)),
               SimpleNamespace(tag=2, coords=(0.0, 3.0, 0.0))],
        patterns=[SimpleNamespace(ele_loads=[SimpleNamespace(
            args=("-ele", 1, "-type", "-beamUniform", -10.0, 0.0))])])
    path = write_modes(tmp_path / "m.ladruno", host_steps=True)
    with Results.from_ladruno(path) as results:
        host, mode = (reconstruct_beam_span_diagrams(results.stage(sid), model=model)[1]
                      for sid in (HOST, "stage_0_mode_1"))
    v1 = modal_values("localForce", BEAM)[0, 0, 1]
    np.testing.assert_allclose(mode.Vy, mode.Vy[0], rtol=1e-12)
    assert abs(mode.Vy[0]) == pytest.approx(abs(v1), rel=1e-12)
    assert np.ptp(host.Vy) == pytest.approx(30.0)  # the stage's own has the load


# ---- what is refused -----------------------------------------------------------


@pytest.mark.parametrize("read, component, family", [
    ("read_elements", "localForce", "element"),
    ("read_elements", "nodal_resisting_force_x", "element"),
    ("read_line_stations", "axial_force", "line-station"),
    ("read_gauss", "stress_xx", "gauss"),
])
def test_a_mode_without_element_results_refuses_as_before(
    tmp_path: Path, read, component, family,
) -> None:
    with LadrunoReader(write_modes(tmp_path / "m.ladruno", forces=False)) as r:
        with pytest.raises(ValueError) as err:
            getattr(r, read)("stage_0_mode_1", component)
        assert str(err.value) == (
            f"{tmp_path / 'm.ladruno'}: stage 'stage_0_mode_1' is a mode stage; it "
            f"holds the mode shape at nodes only, so {family} component {component!r} "
            "cannot be read from it. Read the stage that recorded the analysis steps.")
        assert r.available_components("stage_0_mode_1", ResultLevel.LINE_STATIONS) == []


@pytest.mark.parametrize("read, component", [
    ("read_line_stations", "torsion"), ("read_gauss", "strain_xx"), ("read_elements", "force"),
    ("read_elements", "MODES_OF_VIBRATION"), ("read_elements", "LAMBDA"),
])
def test_a_component_the_modes_do_not_record_refuses(tmp_path: Path, read, component) -> None:
    """An empty slab would combine to an empty result with no word."""
    with LadrunoReader(write_modes(tmp_path / "m.ladruno")) as r:
        with pytest.raises(ValueError, match="records no") as err:
            getattr(r, read)("stage_0_mode_1", component)
    assert repr(component) in str(err.value)


@pytest.mark.parametrize("read, args", [
    ("read_fibers", ("fiber_stress",)), ("read_layers", ("fiber_stress_0",)),
    ("read_element_active", ()), ("read_energy", ()),
    ("read_node_envelope", ("displacement_x",)),
])
def test_the_other_reads_refuse_on_a_mode(tmp_path: Path, read, args) -> None:
    with LadrunoReader(write_modes(tmp_path / "m.ladruno")) as r:
        with pytest.raises(ValueError, match="is a mode stage") as err:
            getattr(r, read)("stage_0_mode_1", *args)
    assert "at nodes only" not in str(err.value)  # this mode has element results


def test_a_mode_missing_from_mode_refuses_by_name(tmp_path: Path) -> None:
    with LadrunoReader(write_modes(tmp_path / "m.ladruno", modes=(0, 2))) as r:
        np.testing.assert_array_equal(
            r.read_elements("stage_0_mode_3", "localForce").values,
            modal_values("localForce", BEAM)[[2]])
        for read, component in ELEMENT_READS:
            with pytest.raises(ValueError, match=r"MODE.*\[0, 2\].*MODE_1"):
                getattr(r, read)("stage_0_mode_2", component)
        assert r.available_components("stage_0_mode_2", ResultLevel.GAUSS) == []


def _edit(path: Path, change) -> Path:
    with h5py.File(path, "a") as f:
        change(f)
    return path


def _replace(f: h5py.File, name: str, data) -> None:
    del f[name]
    f.create_dataset(name, data=data)


@pytest.mark.parametrize("factor, ok", [(1 + 5e-10, True), (1 - 5e-10, True),
                                        (1 + 2e-9, False), (float("nan"), False)])
def test_lambda_agrees_with_the_shapes(tmp_path: Path, factor: float, ok: bool) -> None:
    def change(f):
        f[f"{SET}/LAMBDA"][1] = LAMBDA[1] * factor

    with LadrunoReader(_edit(write_modes(tmp_path / "m.ladruno"), change)) as r:
        if ok:
            r.read_elements("stage_0_mode_2", "localForce")
            return
        # One mode out of step refuses the set, as shapes that disagree do.
        for ask in (lambda: r.read_elements("stage_0_mode_1", "localForce"),
                    lambda: r.available_components("stage_0_mode_2", ResultLevel.ELEMENTS)):
            with pytest.raises(ValueError, match="LAMBDA"):
                ask()


@pytest.mark.parametrize("change, match", [
    (lambda f: _replace(f, f"{SET}/MODE", np.array([1, 2, 3], "i4")), r"MODE lists \[1, 2, 3\]"),
    (lambda f: _replace(f, f"{SET}/MODE", np.array([0, 0, 1], "i4")), "more than once"),
    (lambda f: _replace(f, f"{SET}/LAMBDA", np.array(LAMBDA[:2])), "LAMBDA"),
    (lambda f: f[SET].__delitem__("LAMBDA"), "LAMBDA"),
    (lambda f: f[SET].__delitem__("MODE"), "MODE"),
    (lambda f: _replace(f, f"{SET}/localForce/{BEAM}/DATA",
                        modal_values("localForce", BEAM)[:2]), "2 rows"),
])
def test_an_inconsistent_group_refuses_by_name(tmp_path: Path, change, match: str) -> None:
    path = _edit(write_modes(tmp_path / "m.ladruno"), change)
    with LadrunoReader(path) as r:
        with pytest.raises(ValueError, match=match) as err:
            r.read_elements("stage_0_mode_1", "localForce")
        assert MODAL.split("/", 1)[1] in str(err.value)
        # The shapes are whole, so they still read.
        assert r.read_nodes("stage_0_mode_1", "displacement_x").values.shape == (1, 6)


def test_a_modal_set_without_its_element_results_refuses(tmp_path: Path) -> None:
    """Two modal sets, element results in one: the other is a mode without."""
    def change(f):
        f.copy(f[f"{STAGE}/RESULTS/ON_NODES/MODES_OF_VIBRATION(U)/DATA/STEP_0"],
               f[f"{STAGE}/RESULTS/ON_NODES/MODES_OF_VIBRATION(U)/DATA"], "STEP_4")

    with LadrunoReader(_edit(write_modes(tmp_path / "m.ladruno"), change)) as r:
        r.read_elements("stage_0_step_0_mode_1", "localForce")
        with pytest.raises(ValueError, match="at nodes only"):
            r.read_elements("stage_0_step_4_mode_1", "localForce")


# ---- partitioned files -----------------------------------------------------------


def _parts(folder: Path, *held, modes=((0, 1, 2), (0, 1, 2))) -> LadrunoMultiPartitionReader:
    return LadrunoMultiPartitionReader([
        write_modes(folder / f"m.part-{k}.ladruno", part=(k, 2), modes=modes[k],
                    elements=elements or (), forces=elements is not None)
        for k, elements in enumerate(held)])


def test_parts_merge_as_one_file(tmp_path: Path) -> None:
    whole = LadrunoReader(write_modes(tmp_path / "whole.ladruno"))
    with whole, _parts(tmp_path, (1, 3), (2, 4), modes=((0, 1, 2), (2, 1, 0))) as r:
        for level in (ResultLevel.ELEMENTS, ResultLevel.LINE_STATIONS, ResultLevel.GAUSS):
            assert r.available_components("stage_0_mode_1", level) == \
                whole.available_components("stage_0_mode_1", level)
        for _, sid in MODES:
            np.testing.assert_array_equal(r.read_elements(sid, "localForce").values,
                                          whole.read_elements(sid, "localForce").values)
            # Only part 1 holds a quad: part 0 has no stress, and drops out.
            np.testing.assert_array_equal(r.read_gauss(sid, "stress_xx").values,
                                          whole.read_gauss(sid, "stress_xx").values)
            got, want = (x.read_line_stations(sid, "axial_force") for x in (r, whole))
            assert sorted(zip(got.element_index, got.values[0])) == \
                sorted(zip(want.element_index, want.values[0]))


def test_a_part_with_no_element_drops_out(tmp_path: Path) -> None:
    with _parts(tmp_path, (1, 2, 3, 4), None) as r:
        got = r.read_elements("stage_0_mode_2", "localForce")
        np.testing.assert_array_equal(got.values, modal_values("localForce", BEAM)[[1]])
        with pytest.raises(ValueError, match="records no"):
            r.read_line_stations("stage_0_mode_2", "torsion")


def test_parts_without_the_group_refuse_as_one_file(tmp_path: Path) -> None:
    with _parts(tmp_path, None, None) as r:
        with pytest.raises(ValueError, match="at nodes only"):
            r.read_elements("stage_0_mode_2", "localForce")


def test_a_part_that_misses_a_mode_refuses(tmp_path: Path) -> None:
    """Merging the other part alone would drop its elements with no word."""
    with _parts(tmp_path, (1, 3), (2, 4), modes=((0, 1, 2), (0, 1))) as r:
        with pytest.raises(ValueError, match="MODE_2"):
            r.read_elements("stage_0_mode_3", "localForce")
