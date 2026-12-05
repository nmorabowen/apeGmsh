"""A ``.ladruno`` line-stations read that mixes station sets warns (#2932).

#2927 made the MPCO reader warn :class:`MPCOLineStationSourcesMixed` when
one element reads different components at different station sets. The
``.ladruno`` reader read the same file shape silently: a force beam whose
``section.force`` bucket records ``P, Mz, My, T`` (no shear), recorded
beside ``localForce``, reads ``shear_y`` at the two ``localForce`` end
stations and ``bending_moment_z`` at the three sections. It now warns
:class:`LadrunoLineStationSourcesMixed`, once per read, naming the element
class, the elements (as the read returns them, relabelled to fem ids) and
both station counts. A read of an empty time slice returns no values and
warns nothing, on both formats.

The oracle is the file's own layout: the section bucket has three
``LEVELS==2`` blocks and no ``Vy`` column, the ``localForce`` bucket two
end stations, so the warned counts are 2 and 3 and the read's own
``element_index`` carries the 2.

Warn-as-contract: the non-mixed cases run under
``-W error::apeGmsh.results.readers._ladruno.LadrunoLineStationSourcesMixed``.
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from apeGmsh.results.readers._ladruno import LadrunoLineStationSourcesMixed
from apeGmsh.results.readers._ladruno_element_io import (
    LineStationGpParamFallbackWarning,
)
from apeGmsh.results.readers._mpco import MPCOLineStationSourcesMixed
from apeGmsh.results.readers._tag_translation import ElementTagTranslator
from tests.test_results_line_station_source_rank import LAMBDA, _File

_SECTION_CANON = ["axial_force", "bending_moment_z", "bending_moment_y",
                  "torsion"]
MIXED: dict[str, type[Warning]] = {
    "ladruno": LadrunoLineStationSourcesMixed,
    "mpco": MPCOLineStationSourcesMixed,
}


def _section_bucket(f: _File, cls: str, ids: list[int], names: str, *,
                    token: str = "section.force") -> None:
    """A three-station ``.ladruno`` section-level bucket of class ``cls``."""
    n = len(names.split(","))
    data = np.arange(LAMBDA.size * len(ids) * 3 * n, dtype=np.float64)
    data = data.reshape(LAMBDA.size, len(ids), 3 * n)
    with h5py.File(f.path, "r+") as h5:
        grp = h5["MODEL_STAGE[1]/RESULTS/ON_ELEMENTS"].require_group(
            token).create_group(f"74-{cls}[1000:1:0]")
        _File._ladruno_column_map(grp, [names] * 3, level=2)
        _File._ladruno_data(grp, ids, data)


def _read(r: Any, comp: str, *, ids: list[int] | None = None,
          time_slice: Any = None) -> Any:
    return r.read_line_stations(
        r.stages()[0].id, comp,
        element_ids=None if ids is None else np.array(ids),
        time_slice=time_slice,
    )


def _read_recording(r: Any, comp: str, category: type[Warning],
                    **kw: Any) -> tuple[Any, list[str]]:
    """The slab and every ``category`` message the read emits."""
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        slab = _read(r, comp, **kw)
    return slab, [str(w.message) for w in rec
                  if issubclass(w.category, category)]


def _read_silent(r: Any, comp: str, category: type[Warning],
                 **kw: Any) -> Any:
    """The read, with ``category`` an error (the section buckets carry no
    ``GP_PARAM``, whose fallback warning is not under test)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LineStationGpParamFallbackWarning)
        warnings.simplefilter("error", category)
        return _read(r, comp, **kw)


def _mixed_file(tmp_path: Path, fmt: str = "ladruno") -> _File:
    """The card's repro: ``add_section([11])`` + ``add("localForce", [11])``."""
    f = _File(fmt, tmp_path / f"mixed.{fmt}")
    f.add_section([11])
    f.add("localForce", [11])
    return f


def _stations(slab: Any, eid: int) -> int:
    return int(np.count_nonzero(np.asarray(slab.element_index) == eid))


# ---------------------------------------------------------------------
# Mixed: the component read from the fallback source warns once
# ---------------------------------------------------------------------

def test_mixed_read_warns_once_naming_class_ids_and_both_counts(
    tmp_path: Path,
) -> None:
    f = _mixed_file(tmp_path)
    with f.reader() as r:
        slab, msgs = _read_recording(r, "shear_y",
                                     LadrunoLineStationSourcesMixed)
        assert _stations(slab, 11) == 2
        moment = _read_silent(r, "bending_moment_z",
                              LadrunoLineStationSourcesMixed)
        assert _stations(moment, 11) == 3
    assert len(msgs) == 1, msgs
    msg = msgs[0]
    assert "'shear_y'" in msg and "mixed.ladruno" in msg
    assert "ForceBeamColumn3d element(s) [11]" in msg
    assert "at 2 station(s)" in msg
    assert f"{_SECTION_CANON} at 3 section station(s)" in msg
    assert "records no 'shear_y'" in msg


def test_mixed_warning_points_at_the_readers_caller(tmp_path: Path) -> None:
    f = _mixed_file(tmp_path)
    with f.reader() as r, warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        r.read_line_stations(r.stages()[0].id, "shear_y")
    hits = [w for w in rec
            if issubclass(w.category, LadrunoLineStationSourcesMixed)]
    assert [Path(w.filename).resolve() for w in hits] == [
        Path(__file__).resolve()]


def test_mixed_ids_are_relabelled_to_fem_ids(tmp_path: Path) -> None:
    """The warning names the ids the read returns, not the file's tags."""
    f = _mixed_file(tmp_path)
    with f.reader() as r:
        r.attach_tag_map(ElementTagTranslator({7: 11}, {11: 7}))
        slab, msgs = _read_recording(r, "shear_y",
                                     LadrunoLineStationSourcesMixed)
    assert sorted(set(slab.element_index.tolist())) == [7]
    assert len(msgs) == 1, msgs
    assert "element(s) [7]" in msgs[0]
    assert "[11]" not in msgs[0]


def test_mixed_buckets_of_several_classes_warn_once_naming_each(
    tmp_path: Path,
) -> None:
    f = _mixed_file(tmp_path)
    _section_bucket(f, "DispBeamColumn3d", [12], "P,Mz,My,T")
    f.add("localForce", [12], key="5-ElasticBeam3d[2:0:0]")
    with f.reader() as r:
        _slab, msgs = _read_recording(r, "shear_y",
                                      LadrunoLineStationSourcesMixed)
        _one, one = _read_recording(r, "shear_y",
                                    LadrunoLineStationSourcesMixed, ids=[12])
    assert len(msgs) == 1, msgs
    assert re.search(r"DispBeamColumn3d element\(s\) \[12\].*; "
                     r"ForceBeamColumn3d element\(s\) \[11\]", msgs[0])
    # A read narrowed to one element names only its class.
    assert len(one) == 1, one
    assert "DispBeamColumn3d element(s) [12]" in one[0]
    assert "ForceBeamColumn3d" not in one[0]


# ---------------------------------------------------------------------
# Not mixed: silent (run under -W error::LadrunoLineStationSourcesMixed)
# ---------------------------------------------------------------------

@pytest.mark.parametrize("comp", _SECTION_CANON)
def test_components_the_sections_carry_are_silent(
    tmp_path: Path, comp: str,
) -> None:
    f = _mixed_file(tmp_path)
    with f.reader() as r:
        slab = _read_silent(r, comp, LadrunoLineStationSourcesMixed)
    assert _stations(slab, 11) == 3


def test_sections_that_answer_every_component_are_silent(
    tmp_path: Path,
) -> None:
    f = _File("ladruno", tmp_path / "full.ladruno")
    _section_bucket(f, "ForceBeamColumn3d", [11], "P,Vy,Vz,T,My,Mz")
    f.add("localForce", [11])
    with f.reader() as r:
        slab = _read_silent(r, "shear_y", LadrunoLineStationSourcesMixed)
    assert _stations(slab, 11) == 3


def test_an_element_another_section_bucket_serves_is_silent(
    tmp_path: Path,
) -> None:
    """Element 11 sits in the no-shear bucket and in a second section
    bucket that records ``Vy``: the read takes ``shear_y`` at the second
    bucket's sections, so nothing mixes (the ``served`` guard; the Fable
    review of #3233 found no test failing without it)."""
    f = _mixed_file(tmp_path)
    _section_bucket(f, "ForceBeamColumn3d", [11], "P,Vy,Vz,T,My,Mz")
    with f.reader() as r:
        slab = _read_silent(r, "shear_y", LadrunoLineStationSourcesMixed)
    assert _stations(slab, 11) == 3


def test_a_force_read_is_not_mixed_by_a_deformation_bucket(
    tmp_path: Path,
) -> None:
    """A ``section.deformation`` bucket records no force family: a
    ``shear_y`` read from ``localForce`` has no force station set to mix
    with (the family guard; a ``force | deform`` family warns here)."""
    f = _File("ladruno", tmp_path / "deform.ladruno")
    _section_bucket(f, "ForceBeamColumn3d", [11], "eps,kappaZ",
                    token="section.deformation")
    f.add("localForce", [11])
    with f.reader() as r:
        slab = _read_silent(r, "shear_y", LadrunoLineStationSourcesMixed)
    assert _stations(slab, 11) == 2


def test_local_force_only_is_silent(tmp_path: Path) -> None:
    f = _File("ladruno", tmp_path / "elastic.ladruno")
    f.add("localForce", [11])
    with f.reader() as r:
        for comp in ("shear_y", "bending_moment_z"):
            slab = _read_silent(r, comp, LadrunoLineStationSourcesMixed)
            assert _stations(slab, 11) == 2


def test_a_deformation_read_is_not_mixed_by_the_force_bucket(
    tmp_path: Path,
) -> None:
    """The force bucket records no deformation family: a curvature read
    finds no station set to mix with, so the read is silent."""
    f = _mixed_file(tmp_path)
    with f.reader() as r:
        slab = _read_silent(r, "curvature_z", LadrunoLineStationSourcesMixed)
    assert slab.element_index.size == 0


def test_an_element_filter_outside_the_mixed_bucket_is_silent(
    tmp_path: Path,
) -> None:
    f = _mixed_file(tmp_path)
    f.add("localForce", [12], key="5-ElasticBeam3d[2:0:0]")
    with f.reader() as r:
        slab = _read_silent(r, "shear_y", LadrunoLineStationSourcesMixed,
                            ids=[12])
    assert _stations(slab, 12) == 2 and _stations(slab, 11) == 0


# ---------------------------------------------------------------------
# An empty time slice is silent on both formats
# ---------------------------------------------------------------------

@pytest.mark.parametrize("fmt", ["ladruno", "mpco"])
def test_mixed_read_warns_on_both_formats(tmp_path: Path, fmt: str) -> None:
    """The control for the empty-slice case: the full read does warn."""
    f = _mixed_file(tmp_path, fmt)
    with f.reader() as r:
        slab, msgs = _read_recording(r, "shear_y", MIXED[fmt])
    assert len(msgs) == 1, msgs
    assert slab.values.shape == (LAMBDA.size, 2)


@pytest.mark.parametrize("fmt", ["ladruno", "mpco"])
def test_empty_time_slice_is_silent_and_empty(
    tmp_path: Path, fmt: str,
) -> None:
    f = _mixed_file(tmp_path, fmt)
    with f.reader() as r:
        slab = _read_silent(r, "shear_y", MIXED[fmt],
                            time_slice=slice(0, 0))
    assert slab.values.shape[0] == 0
    assert np.asarray(slab.time).size == 0
