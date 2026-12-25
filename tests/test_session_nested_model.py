"""Each open session works on its own Gmsh model (#3555).

Gmsh calls work on the *current* model.  A session that ends gives Gmsh
back to the model that was current when it began, and a session that is
open but not current makes its model current when it is used.
"""
from __future__ import annotations

import gc
import warnings

import gmsh
import numpy as np
import pytest

from apeGmsh import Part, apeGmsh, sections
from apeGmsh import _session as _session_mod
from apeGmsh._session import SessionModelError, SessionModelWarning
from apeGmsh.mesh.FEMData import FEMData

W = dict(bf=0.15, tf=0.01, h=0.2, tw=0.007, length=1.0)


@pytest.fixture(autouse=True)
def _clean_gmsh():
    """No gmsh runtime and no open session, before and after."""
    def reset():
        if gmsh.isInitialized():
            gmsh.finalize()
        _session_mod._GMSH_INIT_COUNT = 0
        _session_mod._GMSH_IS_USERS = False
        _session_mod._OPEN_MODELS.clear()

    saved = (_session_mod._GMSH_INIT_COUNT, _session_mod._GMSH_IS_USERS,
             list(_session_mod._OPEN_MODELS))
    reset()
    yield
    reset()
    _session_mod._GMSH_INIT_COUNT, _session_mod._GMSH_IS_USERS = saved[:2]
    _session_mod._OPEN_MODELS.extend(saved[2])


def _open(name: str, **kw) -> apeGmsh:
    kw.setdefault("_artifacts", False)
    return apeGmsh(model_name=name, **kw).begin()


def _box(session, volume: float, x: float = 0.0, **kw) -> int:
    return session.model.geometry.add_box(x, 0, 0, volume, 1, 1, **kw)


def _volumes(model: str | None = None) -> list[float]:
    """Volumes of the solids of the current model, or of *model*."""
    here = gmsh.model.getCurrent()
    if model is not None:
        gmsh.model.setCurrent(model)
    try:
        return sorted(round(gmsh.model.occ.getMass(3, t), 4)
                      for _, t in gmsh.model.getEntities(3))
    finally:
        gmsh.model.setCurrent(here)


def _fem_volume(g, dim: int = 3) -> tuple[float, FEMData]:
    """Mesh *g*; the volume of its tetrahedra, from the FEM data alone."""
    g.mesh.sizing.set_global_size(1.0)
    g.mesh.generation.generate(dim=3)
    fem = g.mesh.queries.get_fem_data(dim=dim)
    xyz = dict(zip(map(int, fem.nodes.ids), np.asarray(fem.nodes.coords)))
    total = 0.0
    for group in fem.elements:
        for conn in group.connectivity:
            a, b, c, d = (xyz[int(n)] for n in conn[:4])
            total += abs(np.dot(b - a, np.cross(c - a, d - a))) / 6
    return total, fem


# ---------------------------------------------------------------------
# The table of the issue
# ---------------------------------------------------------------------

@pytest.mark.parametrize("part_name", ["bx", "s"])
def test_a_part_made_in_an_open_session_leaves_the_session_its_model(part_name):
    g = _open("s")
    _box(g, 1, x=10, label="first")
    with Part(part_name) as p:
        _box(p, 2)
        assert _volumes() == [2]
    assert _volumes() == [1]
    _box(g, 3, x=20)
    assert _volumes() == [1, 3]

    volume, fem = _fem_volume(g)
    assert volume == pytest.approx(4)
    assert len(fem.elements.select(label="first").ids) > 0
    assert len(g.labels.entities("first", dim=3)) == 1
    g.end()


def test_a_section_made_in_an_open_session_is_added_once():
    g = _open("s")
    _box(g, 1, x=10)
    column = sections.W_solid(**W)
    g.parts.add(column, label="col")
    assert sum(_volumes()) == pytest.approx(1 + 0.0044, abs=1e-3 * 0.0044)
    assert len(_volumes()) == 8          # the box and the 7 pieces of one W
    volume, _ = _fem_volume(g)
    assert volume == pytest.approx(1.0044)
    g.end()


def test_each_of_two_open_sessions_works_on_its_own_model():
    g1 = _open("g1")
    _box(g1, 1)
    g2 = _open("g2")
    _box(g2, 2)
    _box(g1, 3, x=5)
    assert _volumes("g1") == [1, 3]
    assert _volumes("g2") == [2]
    assert _fem_volume(g1)[0] == pytest.approx(4)
    assert _fem_volume(g2)[0] == pytest.approx(2)
    g2.end()
    g1.end()


# ---------------------------------------------------------------------
# The end of a session
# ---------------------------------------------------------------------

def test_a_part_in_a_part_and_the_ended_models_are_gone():
    g = _open("g")
    _box(g, 1)
    with Part("outer") as outer:
        _box(outer, 2)
        with Part("inner") as inner:
            _box(inner, 3)
        assert gmsh.model.getCurrent() == "outer" and _volumes() == [2]
        assert "inner" not in gmsh.model.list()
        assert inner.has_file
    assert gmsh.model.getCurrent() == "g" and _volumes() == [1]
    assert gmsh.model.list().count("outer") == 0
    g.parts.add(inner, label="i", translate=(5, 0, 0))
    assert _volumes() == [1, 3]
    g.end()
    assert not gmsh.isInitialized()


def test_the_model_comes_back_when_the_body_raises():
    g = _open("g")
    _box(g, 1)
    with pytest.raises(ZeroDivisionError):
        with Part("p") as p:
            _box(p, 2)
            1 / 0
    assert _volumes() == [1] and "p" not in gmsh.model.list()
    g.end()


@pytest.mark.parametrize("name", ["p", "g"])
def test_the_model_comes_back_when_begin_fails(monkeypatch, name):
    g = _open("g")
    _box(g, 1)
    part = Part(name)

    def boom():
        raise RuntimeError("composite boom")

    monkeypatch.setattr(part, "_create_composites", boom)
    with pytest.raises(RuntimeError, match="composite boom"):
        part.begin()
    assert _volumes() == [1]
    assert gmsh.model.list() == ["", "g"]
    g.end()


def _copy_of_a_part():
    with Part("tmpl") as p:
        _box(p, 2)
    p.edit.copy(label="copied")


def _pattern_of_a_part():
    with Part("tmpl") as p:
        _box(p, 2)
    p.edit.pattern_linear(label="row", n=2, dx=4.0, dy=0.0, dz=0.0)


def _section_document():
    from apeGmsh.sections import SectionDocument
    doc = SectionDocument.new(name="doc")
    doc.add_shape("rect_face", id="r", b=0.3, h=0.5)
    doc.set_mesh(lc=0.2, order=1)
    doc.build_fem()


@pytest.mark.parametrize("make", [
    _copy_of_a_part, _pattern_of_a_part, _section_document,
    lambda: sections.W_shell(**W),
], ids=["part_copy", "part_pattern", "section_document", "W_shell"])
def test_what_opens_a_session_of_its_own_gives_the_model_back(make):
    g = _open("g")
    _box(g, 1)
    make()
    assert gmsh.model.getCurrent() == "g" and _volumes() == [1]
    assert gmsh.model.list() == ["", "g"]
    g.end()


def test_drm_box_in_an_open_session():
    g = _open("g")
    _box(g, 1, x=500)
    g.parts.add_DRM_box(
        x_inner=(10, 2), x_layer=(5, 1), x_outer=(20, 2),
        y_inner=(10, 2), y_layer=(5, 1), y_outer=(20, 2),
        z_top=(5, 1), z_mid=(5, 1), z_bottom=(20, 2),
    )
    assert gmsh.model.list() == ["", "g"]
    assert _volumes().count(1) == 1
    g.end()


def test_a_removed_outer_model_is_a_warning():
    g = _open("gone")
    part = Part("p").begin()
    _box(part, 2)
    gmsh.model.setCurrent("gone")
    gmsh.model.remove()
    with pytest.warns(SessionModelWarning, match="'gone'"):
        part.end()
    assert part.has_file
    g.end()
    assert not gmsh.isInitialized()


def test_sessions_that_end_in_another_order(tmp_path):
    """Each file holds the model of its own session."""
    g1 = _open("g1", save_to=tmp_path / "g1.h5", _artifacts=True)
    _box(g1, 1)
    g1.mesh.sizing.set_global_size(1.0)
    g1.mesh.generation.generate(dim=3)
    g2 = _open("g2", save_to=tmp_path / "g2.h5", _artifacts=True)
    _box(g2, 2)
    g2.mesh.sizing.set_global_size(1.0)
    g2.mesh.generation.generate(dim=3)
    part = Part("p").begin()
    _box(part, 3)

    g1.end()
    assert gmsh.model.getCurrent() == "p" and _volumes() == [3]
    g2.end()
    assert gmsh.model.getCurrent() == "p" and _volumes() == [3]
    with warnings.catch_warnings():
        warnings.simplefilter("error", SessionModelWarning)
        part.end()
    assert not gmsh.isInitialized()
    for name, length in (("g1", 1.0), ("g2", 2.0)):
        fem = FEMData.from_h5(str(tmp_path / f"{name}.h5"))
        assert np.ptp(fem.nodes.coords, axis=0)[0] == pytest.approx(length)


def test_a_notebook_cell_that_runs_twice_without_end():
    for _ in range(2):
        g = _open("cell")
        _box(g, 1)
        with Part("p") as p:
            _box(p, 2)
        _box(g, 3, x=5)
        assert _volumes() == [1, 3]
    gc.collect()
    _box(g, 4, x=20)
    assert _volumes() == [1, 3, 4]
    g.end()


def test_held_labels_of_the_outer_session_stay():
    g = _open("g")
    tag = _box(g, 1, label="A", sync=False)
    with Part("p") as p:
        _box(p, 2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        g.model.sync()
    assert g.labels.entities("A", dim=3) == [tag]
    g.end()


# ---------------------------------------------------------------------
# A session that is open but not current
# ---------------------------------------------------------------------

def test_a_part_that_is_not_current_writes_its_own_shapes():
    p1 = Part("p1").begin()
    _box(p1, 1)
    p2 = Part("p2").begin()
    _box(p2, 2)
    p1.end()
    p2.end()
    g = _open("g")
    g.parts.add(p1, label="a")
    assert _volumes() == [1]
    g.end()


def test_part_save_writes_its_own_shapes(tmp_path):
    p1 = Part("p1").begin()
    _box(p1, 1)
    p2 = Part("p2").begin()
    _box(p2, 2)
    p1.save(tmp_path / "p1.step")
    p2.end()
    p1.end()
    g = _open("g")
    g.parts.add(p1, label="a")
    assert _volumes() == [1]
    g.end()


def test_a_kept_geometry_composite_is_refused_while_another_is_current():
    g1 = _open("g1")
    geometry = g1.model.geometry
    with apeGmsh(model_name="g2", _artifacts=False):
        with pytest.raises(SessionModelError, match="'g1'.*'g2'"):
            geometry.add_box(0, 0, 0, 1, 1, 1, label="A")
    geometry.add_box(0, 0, 0, 1, 1, 1, label="A")
    assert _volumes() == [1]
    g1.end()


def test_two_open_sessions_with_one_name():
    """Gmsh finds a model by its name, so the older one is out of reach
    until the newer one ends: an error, never the wrong model."""
    g = _open("twin")
    _box(g, 1)
    part = Part("twin").begin()
    _box(part, 2)
    with pytest.raises(SessionModelError) as err:
        _box(g, 3)
    assert "apeGmsh session 'twin'" in str(err.value)
    assert "Part session 'twin'" in str(err.value)
    assert _volumes() == [2]
    part.end()
    _box(g, 3, x=5)
    assert _volumes() == [1, 3]
    g.end()


def test_the_older_of_two_sessions_with_one_name_ends_first(tmp_path):
    g1 = _open("twin", save_to=tmp_path / "g1.h5", _artifacts=True)
    _box(g1, 1)
    g2 = _open("twin")
    _box(g2, 2)
    with pytest.warns(SessionModelWarning, match="nothing is written"):
        g1.end()
    assert not (tmp_path / "g1.h5").exists()
    assert _volumes() == [2]
    g2.end()
    assert not gmsh.isInitialized()


def test_a_session_whose_model_was_removed_names_both():
    g1 = _open("g1")
    g2 = _open("g2")
    gmsh.model.setCurrent("g1")
    gmsh.model.remove()
    gmsh.model.setCurrent("g2")
    with pytest.raises(SessionModelError, match="'g1'.*'g2'"):
        _box(g1, 1)
    with pytest.warns(SessionModelWarning, match="nothing is written"):
        g1.end()
    g2.end()


# ---------------------------------------------------------------------
# Models of raw Gmsh
# ---------------------------------------------------------------------

@pytest.mark.parametrize("name", ["raw", "g", ""])
def test_the_users_raw_model_is_current_again(name):
    gmsh.initialize()
    if name:
        gmsh.model.add(name)
    gmsh.model.occ.addBox(0, 0, 0, 5, 1, 1)
    gmsh.model.occ.synchronize()
    for _ in range(2):
        with apeGmsh(model_name="g", _artifacts=False) as g:
            _box(g, 1)
            assert _volumes() == [1]
        assert gmsh.isInitialized()
        assert gmsh.model.getCurrent() == name and _volumes() == [5]
    gmsh.finalize()
    with apeGmsh(model_name="g", _artifacts=False):
        pass
    assert not gmsh.isInitialized()


def test_raw_gmsh_without_a_model_is_finalized_as_before():
    gmsh.initialize()
    with apeGmsh(model_name="g", _artifacts=False) as g:
        _box(g, 1)
    assert not gmsh.isInitialized()


def test_a_raw_model_the_user_makes_current_stays_current():
    g = _open("g")
    p = Part("p").begin()
    gmsh.model.add("mine")
    p.model.geometry.add_box(0, 0, 0, 1, 1, 1)
    assert gmsh.model.getCurrent() == "mine" and _volumes() == [1]
    p.end()
    assert gmsh.model.getCurrent() == "g"
    g.end()
