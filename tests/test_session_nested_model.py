"""Each open session works on its own Gmsh model (#3555).

Gmsh calls work on the *current* model.  A session that ends gives Gmsh
back to the model that was current when it began, and a session that is
open but not current makes its model current when it is used.  Gmsh finds a
model by its name, so the model of each session has a name of its own.
"""
from __future__ import annotations

import gc
import itertools
import warnings

import gmsh
import numpy as np
import pytest

from apeGmsh import Part, apeGmsh, sections
from apeGmsh import _session as _session_mod
from apeGmsh.mesh.FEMData import FEMData

W = dict(bf=0.15, tf=0.01, h=0.2, tw=0.007, length=1.0)


@pytest.fixture(autouse=True)
def _clean_gmsh(monkeypatch):
    """No gmsh runtime and no open session, before and after."""
    if gmsh.isInitialized():
        gmsh.finalize()
    for name, value in (("_GMSH_INIT_COUNT", 0), ("_GMSH_IS_USERS", False),
                        ("_OPEN_MODELS", []), ("_STRAY_MODELS", set())):
        monkeypatch.setattr(_session_mod, name, value, raising=False)
    getattr(_session_mod, "_VIEW_MODELS", {}).clear()   # View.py holds it
    yield
    if gmsh.isInitialized():
        gmsh.finalize()


def _open(name: str, **kw) -> apeGmsh:
    kw.setdefault("_artifacts", False)
    return apeGmsh(model_name=name, **kw).begin()


def _open_with(name: str) -> apeGmsh:
    return apeGmsh(model_name=name, _artifacts=False)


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


@pytest.mark.parametrize("other", ["none", "open", "ended"])
def test_sections_and_cuts_work_on_the_model_of_their_session(other):
    """``g.sections`` and the cuts (#3551, #3552) read what is in the model:
    it is the model of the session, whatever other session there is."""
    g = _open("g")
    plate = g.model.geometry.add_rectangle(5, 0, 0, 2, 2)
    box = _box(g, 1, x=10)
    if other != "none":
        inner = _open("inner")
        _box(inner, 7)
        if other == "ended":
            inner.end()
    g.sections.W_solid(label="w", **W)
    if other == "open":
        _box(inner, 8, x=20)            # makes the other model current
    assert len(g.model.geometry.slice(box, axis="x", offset=10.25)) == 2
    solids = _volumes("g")
    assert sum(solids) == pytest.approx(1.0044, abs=1e-6)
    assert len(solids) == 9 and solids[-2:] == [0.25, 0.75]
    assert gmsh.model.occ.getMass(2, plate) == pytest.approx(4)
    if other == "open":
        assert _volumes("inner") == [7, 8]
        inner.end()
    g.end()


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


def test_drm_box_in_the_second_of_two_sessions_with_one_name():
    first, second = _open("m"), _open("m")
    _box(first, 1)
    second.parts.add_DRM_box(
        x_inner=(10, 2), x_layer=(5, 1), x_outer=(20, 2),
        y_inner=(10, 2), y_layer=(5, 1), y_outer=(20, 2),
        z_top=(5, 1), z_mid=(5, 1), z_bottom=(20, 2),
    )
    assert len(_volumes("m (2)")) > 1 and _volumes("m") == [1]
    second.end()
    first.end()


def test_a_removed_outer_model_is_a_warning():
    g = _open("gone")
    part = Part("p").begin()
    _box(part, 2)
    gmsh.model.setCurrent("gone")
    gmsh.model.remove()
    with pytest.warns(_session_mod.SessionModelWarning, match="'gone'"):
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
        warnings.simplefilter("error", _session_mod.SessionModelWarning)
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
        with pytest.raises(_session_mod.SessionModelError, match="'g1'.*'g2'"):
            geometry.add_box(0, 0, 0, 1, 1, 1, label="A")
    geometry.add_box(0, 0, 0, 1, 1, 1, label="A")
    assert _volumes() == [1]
    g1.end()


def test_messages_tell_two_sessions_with_one_name_apart():
    """By the name of the Gmsh model, where it is not that of the session."""
    first, second = _open("m"), _open("m")
    numbered = r"'m' \(Gmsh model 'm \(2\)'\)"
    geometry, other = first.model.geometry, second.model.geometry
    with pytest.raises(_session_mod.SessionModelError,
                       match=f"on apeGmsh session 'm' while .* session {numbered}"):
        geometry.add_box(0, 0, 0, 1, 1, 1)
    assert first.model is not None      # selects the first
    with pytest.raises(_session_mod.SessionModelError,
                       match=f"on apeGmsh session {numbered} while .* session 'm'"):
        other.add_box(0, 0, 0, 1, 1, 1)
    gmsh.model.remove()                 # the model of the first
    gmsh.model.setCurrent("m (2)")
    with pytest.raises(_session_mod.SessionModelError,
                       match=f"session 'm' cannot .* session {numbered}"):
        _box(first, 1)
    with pytest.warns(_session_mod.SessionModelWarning, match=f"{numbered} ended"):
        second.end()
    with pytest.raises(_session_mod.SessionModelError,
                       match=f"session {numbered} has ended"):
        _box(second, 1)
    with pytest.warns(_session_mod.SessionModelWarning, match="nothing is written"):
        first.end()


def test_two_open_sessions_with_one_name():
    """Both work, each on its own model.  Only Gmsh sees the number."""
    g = _open("twin")
    _box(g, 1)
    part = Part("twin").begin()
    _box(part, 2)
    _box(g, 3, x=5)
    _box(part, 4, x=5)
    assert gmsh.model.list() == ["", "twin", "twin (2)"]
    assert _volumes("twin") == [1, 3] and _volumes("twin (2)") == [2, 4]
    assert g.name == part.name == "twin"
    part.end()
    _box(g, 5, x=20)
    assert _volumes() == [1, 3, 5]
    with Part("twin"):                  # the number is free again
        assert gmsh.model.getCurrent() == "twin (2)"
    g.end()


@pytest.mark.parametrize("notebook", [False, True])
def test_two_sessions_without_model_name(notebook):
    """Both have the name of the script, or none in a notebook."""
    a, b = (apeGmsh(_artifacts=False) for _ in range(2))
    if notebook:
        a.name = b.name = ""
    assert a.name == b.name
    a.begin()
    b.begin()
    for x in range(0, 30, 10):
        _box(a, 1, x=x)
        _box(b, 2, x=x)
        assert _volumes() == [2] * (x // 10 + 1)
    assert a.model.queries.mass(1) == pytest.approx(1)
    a.end()
    _box(b, 3, x=50)
    assert _volumes() == [2, 2, 2, 3]
    b.end()


def test_sessions_with_one_name_write_their_own_files(tmp_path):
    """The older one ends first.  The files have the name the user gave."""
    g1, g2 = (_open("twin", save_to=tmp_path / f"g{i}.h5", _artifacts=True)
              for i in (1, 2))
    for i, g in enumerate((g1, g2), start=1):
        _box(g, i)
        g.mesh.sizing.set_global_size(1.0)
        g.mesh.generation.generate(dim=3)
    with warnings.catch_warnings():
        warnings.simplefilter("error", _session_mod.SessionModelWarning)
        g1.end()
        assert _volumes() == [2]
        g2.end()
    assert not gmsh.isInitialized()
    for i in (1, 2):
        fem = FEMData.from_h5(str(tmp_path / f"g{i}.h5"))
        assert np.ptp(fem.nodes.coords, axis=0)[0] == pytest.approx(i)
        assert fem.model_name == "twin"


def test_a_name_that_the_user_has_in_gmsh_is_not_taken():
    gmsh.initialize()
    _raw_model("m", 7)
    _raw_model("m (2)", 8)
    with _open_with("m") as g:
        _box(g, 1)
        assert gmsh.model.list() == ["", "m", "m (2)", "m (3)"]
        gmsh.model.setCurrent("m")      # the user's
        assert _volumes() == [7]
        with Part("p"):
            pass
        assert _volumes() == [7]
    assert gmsh.model.list() == ["", "m", "m (2)"]
    assert _volumes("m") == [7] and _volumes("m (2)") == [8]


@pytest.mark.parametrize("other", ["session", "raw"])
@pytest.mark.parametrize("call", ["add_node_scalar", "add_node_vector",
                                  "add_element_scalar", "add_element_vector"])
def test_a_view_is_on_the_mesh_of_its_session(call, other):
    """``gmsh.view.addModelData`` takes the name of a model.  The other model
    ``m`` has a mesh too, a box of length 1: its values would go there."""
    if other == "raw":
        gmsh.initialize()
        _raw_model("m", 1)
        gmsh.model.mesh.generate(3)
        lengths = {_open("m"): 2}
    else:
        lengths = {_open("m"): 1, _open("m"): 2}
    for g, length in lengths.items():
        _box(g, length)
        g.mesh.sizing.set_global_size(1.0)
        g.mesh.generation.generate(dim=3)

    for g, length in lengths.items():
        assert g.model.queries.mass(1) == pytest.approx(length)     # selects g
        if "node" in call:                  # the field is x
            tags, xyz, _ = gmsh.model.mesh.getNodes()
            values, right = xyz[::3], length - 0.25
        else:                               # the same in each element
            tags = gmsh.model.mesh.getElements(3)[1][0]
            values, right = np.full(len(tags), 5.0), 5.0
        if "vector" in call:
            values = np.outer(values, [1, 0, 0])
        view = getattr(g.view, call)("f", tags, values)
        assert gmsh.view.option.getNumber(view, "MaxX") == pytest.approx(length)
        found, _ = gmsh.view.probe(view, length - 0.25, 0.4, 0.3)
        assert found[:1] == pytest.approx([right])
        assert repr(g.view) == "View(model='m', n_views=1)"
    for g in reversed(lengths):
        g.end()


def _view_of_x(g) -> int:
    """A view on the mesh of *g*, a box, with x at the nodes."""
    g.mesh.sizing.set_global_size(1.0)
    g.mesh.generation.generate(dim=3)
    tags, xyz, _ = gmsh.model.mesh.getNodes()
    return g.view.add_node_scalar("x", tags, xyz[::3])


def _x_in(view: int, x: float) -> float:
    return gmsh.view.probe(view, x, 0.4, 0.3)[0][0]


# Gmsh crashes on a view whose model is gone, so these tests look at the list
# of views before they use one.

@pytest.mark.parametrize("ends_first", ["outer", "inner"])
@pytest.mark.parametrize("source", ["g.view", "kept", "loader", "merge", "alias"])
def test_the_views_on_the_mesh_of_a_session_go_with_it(source, ends_first, tmp_path):
    """And no others: neither those of the other session, nor a list-data
    view, which has its own coordinates."""
    msh = str(tmp_path / "x.msh")
    with _open_with("w") as w:
        _box(w, 1)
        gmsh.view.write(_view_of_x(w), msh)

    def views(g, other) -> list[int]:
        before = set(gmsh.view.getTags())
        if source == "loader":
            g.loader.from_msh(msh, dim=3)
        elif source == "merge":
            assert g.model is not None      # selects g
            gmsh.merge(msh)
        else:
            _box(g, 1)
            view = _view_of_x(g)
            if source == "alias":
                gmsh.view.addAlias(view)
            if source == "kept":
                tags, xyz, _ = gmsh.model.mesh.getNodes()
                composite = g.view
                assert other.model is not None      # selects the other
                composite.add_node_scalar("kept", tags, xyz[::3])
        return sorted(set(gmsh.view.getTags()) - before)

    outer = _open("m")
    inner = _open("m")
    of = {"outer": views(outer, inner), "inner": views(inner, outer)}
    assert all(of.values())
    listed = {g.view.add_list_scalar(
        "l", np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]]), np.array([[0, 1, 2]]),
        np.array([1.0, 1.0, 1.0])) for g in (outer, inner)}
    first, last = (outer, inner) if ends_first == "outer" else (inner, outer)
    stay = of["inner" if ends_first == "outer" else "outer"]
    terminal = gmsh.option.getNumber("General.Terminal")

    first.end()
    assert set(gmsh.view.getTags()) == listed | set(stay)
    assert gmsh.option.getNumber("General.Terminal") == terminal
    assert [_x_in(v, 0.7) for v in stay] == pytest.approx([0.7] * len(stay))
    for v in listed:
        assert gmsh.view.probe(v, 0.2, 0.2, 0)[0][0] == pytest.approx(1)
    last.end()
    assert not gmsh.isInitialized()


def test_a_size_field_from_a_view_of_an_ended_session_is_an_error():
    """The mesh of a coarse session gave the sizes of a fine one: Gmsh read
    freed memory once the coarse session had ended."""
    coarse = _open("coarse")
    _box(coarse, 1)
    view = _view_of_x(coarse)
    fine = _open("fine")
    _box(fine, 1)
    coarse.end()
    assert view not in gmsh.view.getTags()
    fine.mesh.field.set_background(fine.mesh.field.post_view(view))
    with pytest.raises(Exception, match=f"View with tag {view} does not exist"):
        fine.mesh.generation.generate(dim=3)
    fine.end()


def test_the_views_of_the_user_stay():
    """Those on a raw model, made before the session or while it is open."""
    gmsh.initialize()
    _raw_model("u", 2)
    gmsh.model.mesh.generate(3)
    tags, xyz, _ = gmsh.model.mesh.getNodes()

    def raw_view() -> int:
        v = gmsh.view.add("raw")
        gmsh.view.addModelData(v, 0, "u", "NodeData", tags,
                               xyz[::3].reshape(-1, 1))
        return v

    views = [raw_view()]
    g = _open("g")
    _box(g, 1)
    _view_of_x(g)
    gmsh.model.setCurrent("u")
    views.append(raw_view())
    g.end()
    assert list(gmsh.view.getTags()) == views
    assert [_x_in(v, 1.7) for v in views] == pytest.approx([1.7, 1.7])


def test_results_loaded_before_an_inner_session_begins_stay(tmp_path):
    """Also when the user removes one of the views himself."""
    msh = str(tmp_path / "x.msh")
    with _open_with("w") as w:
        _box(w, 1)
        gmsh.view.write(_view_of_x(w), msh)
    g = _open("g")
    g.loader.from_msh(msh, dim=3)
    view, = gmsh.view.getTags()
    with _open_with("inner") as inner:
        _box(inner, 1)
        gone = _view_of_x(inner)
        assert g.model is not None and inner.model is not None  # notes them
        gmsh.view.remove(gone)
    assert list(gmsh.view.getTags()) == [view]
    assert _x_in(view, 0.7) == pytest.approx(0.7)
    g.end()


def test_from_msh_leaves_no_view_of_the_model_it_read(tmp_path):
    msh = str(tmp_path / "x.msh")
    g = _open("g")
    _box(g, 1)
    view = _view_of_x(g)
    gmsh.view.write(view, msh)          # the mesh, with the values as NodeData
    assert len(FEMData.from_msh(msh, dim=3).nodes.ids) > 0
    assert list(gmsh.view.getTags()) == [view]
    assert _x_in(view, 0.7) == pytest.approx(0.7)
    g.end()


@pytest.mark.parametrize("clear", [gmsh.clear, gmsh.model.remove],
                         ids=["clear", "remove"])
def test_raw_gmsh_removes_the_model_between_two_sessions_with_one_name(clear):
    """The second session has a name of its own also when the first model is
    gone, so the first never works on it."""
    first = _open("m")
    _box(first, 1)
    clear()
    second = _open("m")
    _box(second, 2)
    for _ in range(2):
        with pytest.raises(_session_mod.SessionModelError, match="was removed"):
            _box(first, 3)
        assert _volumes() == [2]
        _box(second, 4, x=10)
        assert _volumes() == [2, 4]
        second.model.queries.remove([2], dim=3)
    with pytest.warns(_session_mod.SessionModelWarning, match="nothing is written"):
        first.end()
    assert _volumes() == [2]
    second.end()
    assert not gmsh.isInitialized()


@pytest.mark.filterwarnings("ignore:.* cannot be (used|made current)")
def test_sessions_whose_models_were_cleared_never_share_one():
    """After ``gmsh.clear()`` both would draw into Gmsh's empty model, or into
    the next one that the user makes."""
    a, b = _open("m"), _open("m")
    gmsh.clear()
    for session in (a, b):
        with pytest.raises(_session_mod.SessionModelError, match="was removed"):
            _box(session, 1)
    _raw_model("mine", 7)
    with pytest.raises(_session_mod.SessionModelError, match="was removed"):
        _box(a, 1)
    assert gmsh.model.list() == ["", "mine"] and _volumes() == [7]
    b.end()
    a.end()


@pytest.mark.parametrize("names", [("m", "m"), ("x", "x")])
def test_two_parts_with_one_name_and_the_older_ends_first(names, tmp_path):
    g = _open("m", save_to=tmp_path / "m.h5", _artifacts=True)
    _box(g, 1)
    p, q = (Part(name).begin() for name in names)
    _box(p, 2)
    _box(q, 3)
    p.end()
    assert _volumes() == [3]
    q.end()
    assert gmsh.model.list() == ["", "m"] and _volumes() == [1]
    g.parts.add(p, label="p", translate=(20, 0, 0))
    g.parts.add(q, label="q", translate=(30, 0, 0))
    assert _volumes() == [1, 2, 3]
    g.mesh.sizing.set_global_size(1.0)
    g.mesh.generation.generate(dim=3)
    g.end()
    fem = FEMData.from_h5(str(tmp_path / "m.h5"))
    assert np.ptp(fem.nodes.coords, axis=0)[0] == pytest.approx(33)


@pytest.mark.filterwarnings("error:.* cannot be (used|made current)")
@pytest.mark.parametrize("raw", [None, "a", "b"])
def test_three_sessions_with_any_names_and_any_order_of_ends(raw):
    """After each end the ended model is gone, the open session begun last is
    current, and every open one works on its own; at the end the user's own
    model is current."""
    for names in itertools.product("ab", repeat=3):
        for order in itertools.permutations(range(3)):
            if raw:
                gmsh.initialize()
                _raw_model(raw, 7)
            sessions, own = [], []
            for i, name in enumerate(names):
                sessions.append(_open(name))
                _box(sessions[i], i + 1)
                own.append([i + 1])
            for n, i in enumerate(order):
                sessions[i].end()
                still = order[n + 1:]
                if not still:
                    break
                case = names, order, i
                assert _volumes() == own[max(still)], case
                assert len(gmsh.model.list()) == 1 + bool(raw) + len(still), case
                for k in still:
                    _box(sessions[k], 20 + n, x=50 * (n + 1))
                    own[k].append(20 + n)
                    assert _volumes() == own[k], case
            if raw:
                assert gmsh.model.list() == ["", raw]
                assert gmsh.model.getCurrent() == raw and _volumes() == [7]
                gmsh.finalize()
            assert not gmsh.isInitialized()


@pytest.mark.parametrize("raw", [True, False])
def test_the_session_a_part_began_in_ends_before_the_part(raw, tmp_path):
    """``g1`` was used last when the part began, and ``g2`` is still open:
    the end of the part gives Gmsh to ``g2``, not to the user's model."""
    if raw:
        gmsh.initialize()
        _raw_model("mine", 7)
    g1 = _open("g1")
    g2 = _open("g2", save_to=tmp_path / "g2.h5", _artifacts=True)
    _box(g2, 2)
    _box(g1, 1)
    part = Part("p").begin()
    _box(part, 3)
    g1.end()
    part.end()
    assert gmsh.model.getCurrent() == "g2"
    _box(g2, 5, x=10)
    assert _volumes() == [2, 5]
    g2.mesh.sizing.set_global_size(1.0)
    g2.mesh.generation.generate(dim=3)
    g2.end()
    x = np.asarray(FEMData.from_h5(str(tmp_path / "g2.h5")).nodes.coords)[:, 0]
    assert x.max() == pytest.approx(15)
    assert not ((x > 2.001) & (x < 9.999)).any()
    if raw:
        assert gmsh.model.getCurrent() == "mine" and _volumes() == [7]


@pytest.mark.filterwarnings("error:.* cannot be made current again")
def test_any_session_used_last_before_the_next_begins():
    """With a model of the user, three sessions, any session used last before
    the third begins, and any order of ends: after each end every open
    session works on its own model."""
    for used, order in itertools.product(range(2), itertools.permutations(range(3))):
        gmsh.initialize()
        _raw_model("mine", 7)
        sessions, own = [], []
        for i, name in enumerate("abc"):
            if i == 2:
                _box(sessions[used], 10, x=20)
                own[used].append(10)
            sessions.append(_open(name))
            _box(sessions[i], i + 1)
            own.append([i + 1])
        for n, i in enumerate(order):
            sessions[i].end()
            for k in order[n + 1:]:
                _box(sessions[k], 20 + n, x=50 * (n + 1))
                own[k].append(20 + n)
                assert _volumes() == sorted(own[k]), (used, order, i, k)
        assert gmsh.model.getCurrent() == "mine" and _volumes() == [7]
        gmsh.finalize()


def test_a_raw_model_that_was_current_when_the_part_began_comes_back():
    """The user chose it, also while a session is open."""
    g1 = _open("g1")
    g2 = _open("g2")
    _raw_model("mine", 7)
    part = Part("p").begin()
    g1.end()
    part.end()
    assert gmsh.model.getCurrent() == "mine" and _volumes() == [7]
    g2.end()


def test_a_session_whose_model_was_removed_names_both():
    g1 = _open("g1")
    g2 = _open("g2")
    gmsh.model.setCurrent("g1")
    gmsh.model.remove()
    gmsh.model.setCurrent("g2")
    with pytest.raises(_session_mod.SessionModelError, match="'g1'.*'g2'"):
        _box(g1, 1)
    with pytest.warns(_session_mod.SessionModelWarning, match="nothing is written"):
        g1.end()
    g2.end()


# ---------------------------------------------------------------------
# A session that has ended
# ---------------------------------------------------------------------

def test_a_part_that_has_ended_changes_nothing():
    g = _open("g")
    _box(g, 1)
    with Part("p") as p:
        _box(p, 2)
        geometry = p.model.geometry
    calls = [
        lambda: _box(p, 5),
        lambda: _box(p, 5, sync=False),
        lambda: p.model.boolean.fragment([1], [1]),
        lambda: p.model.transforms.translate([(3, 1)], 1, 0, 0),
        lambda: p.model.queries.remove([1], dim=3),
        lambda: p.model.queries.bounding_box(1),
        lambda: p.model.sync(),
        lambda: p.labels.add(3, [1], name="A"),
        lambda: p.physical.add(3, [1], name="A"),
        lambda: p.inspect.get_geometry_info(),
    ]
    before = gmsh.model.getEntities(), gmsh.model.getBoundingBox(3, 1)
    for call in calls:
        with pytest.raises(_session_mod.SessionModelError, match="'p' has ended"):
            call()
    with pytest.raises(RuntimeError, match="requires an active session"):
        p.edit.translate(1, 0, 0)
    gmsh.model.occ.synchronize()
    assert (gmsh.model.getEntities(), gmsh.model.getBoundingBox(3, 1)) == before
    assert gmsh.model.getPhysicalGroups() == []

    # What the part left behind is still there, and it can be opened again.
    assert p.has_file
    g.parts.add(p, label="a", translate=(5, 0, 0))
    g.parts.add(p.edit.copy(label="b"), label="b", translate=(10, 0, 0))
    assert _volumes() == [1, 2, 2]
    # A composite kept in a variable draws first: the message says so.
    with pytest.raises(_session_mod.SessionModelError,
                       match="'p' has ended.*remove it there"):
        geometry.add_box(20, 0, 0, 5, 1, 1)
    with p:
        _box(p, 7)
        assert _volumes() == [7]
    g.end()


def test_an_ended_session_is_as_before_when_no_other_is_open():
    with Part("p") as p:
        _box(p, 2)
    assert p.model.geometry is not None and p.labels is not None
    with pytest.raises(Exception) as err:       # gmsh is not running
        _box(p, 5)
    assert not isinstance(err.value, _session_mod.SessionModelError)


def test_what_an_ended_session_holds_can_be_read():
    g1 = _open("g1")
    _box(g1, 1, label="A")
    g1.parts.add(sections.W_solid(**W), label="col", translate=(5, 0, 0))
    g1.loads.volume("A", force_per_volume=(0, 0, -1))
    g1.mesh.sizing.set_global_size(1.0)
    g1.mesh.generation.generate(dim=3)
    fem = g1.mesh.queries.get_fem_data()
    g2 = _open("g2")
    _box(g2, 2)
    g2.mesh.generation.generate(dim=3)
    g1.end()

    assert g1.mesh.queries.get_fem_data() is fem
    assert list(g1.parts.instances) == g1.parts.labels() == ["col"]
    assert g1.parts.get("col").part_name == "W_solid"
    assert len(g1.loads.load_defs) == 1
    # An extraction would read the mesh of g2.
    for extract in (lambda: g1.mesh.queries.get_fem_data(dim=3),
                    lambda: FEMData.from_gmsh(dim=3, session=g1)):
        with pytest.raises(_session_mod.SessionModelError, match="'g1' has ended"):
            extract()
    g2.end()


def test_fem_data_are_never_read_from_the_model_of_another_session():
    g1 = _open("g1")
    g2 = _open("g2")
    _box(g2, 2)
    g2.mesh.sizing.set_global_size(1.0)
    g2.mesh.generation.generate(dim=3)
    with pytest.raises(_session_mod.SessionModelError, match="'g1'.*'g2'"):
        FEMData.from_gmsh(dim=3, session=g1)
    g1.end()
    with pytest.raises(_session_mod.SessionModelError, match="'g1' has ended"):
        FEMData.from_gmsh(dim=3, session=g1)
    assert len(FEMData.from_gmsh(dim=3, session=g2).nodes.ids) > 0
    g2.end()


# ---------------------------------------------------------------------
# A composite kept in a variable
# ---------------------------------------------------------------------

def test_a_change_through_a_kept_composite_is_refused():
    """What changes a model is refused while another session is current, and
    works again after that session has ended."""
    g = _open("g")
    kept = dict(model=g.model, labels=g.labels, physical=g.physical,
                sections=g.sections, mesh=g.mesh)
    _box(g, 1, label="A")
    calls = [
        lambda k: k["model"].boolean.fragment([1], [1]),
        lambda k: k["model"].transforms.translate([(3, 1)], 5, 0, 0),
        lambda k: k["model"].queries.remove([1], dim=3),
        lambda k: k["labels"].add(3, [1], name="B"),
        lambda k: k["physical"].add(3, [1], name="B"),
        lambda k: k["sections"].W_solid(label="w", **W),
        lambda k: k["mesh"].generation.generate(3),
        lambda k: k["mesh"].structured.set_transfinite_automatic(),
    ]
    with Part("p") as p:
        _box(p, 2)
        before = gmsh.model.getEntities(), gmsh.model.getBoundingBox(3, 1)
        for call in calls:
            with pytest.raises(_session_mod.SessionModelError, match="'g'.*'p'"):
                call(kept)
        gmsh.model.occ.synchronize()
        assert (gmsh.model.getEntities(), gmsh.model.getBoundingBox(3, 1)) == before
        assert gmsh.model.getPhysicalGroups() == []
        assert len(gmsh.model.mesh.getNodes()[0]) == 0
        assert g.model.queries.mass(1) == pytest.approx(1)   # from the session
    assert kept["labels"].entities("A", dim=3) == [1]
    kept["model"].geometry.add_box(5, 0, 0, 3, 1, 1)
    assert _volumes() == [1, 3]
    g.end()


def test_a_kept_geometry_composite_says_that_the_shape_is_there():
    """The check stands after the shape was made: the message says where
    it is."""
    g = _open("g")
    geometry = g.model.geometry
    with Part("p"):
        with pytest.raises(_session_mod.SessionModelError, match="'g'.*'p'.*remove it there"):
            geometry.add_box(0, 0, 0, 1, 1, 1)
        assert _volumes() == [1]
    assert _volumes() == []
    g.end()


def test_the_composites_are_of_their_own_classes():
    from apeGmsh.core._model_geometry import _Geometry
    from apeGmsh.core._parts_registry import PartsRegistry

    g = _open("g")
    assert type(g.parts) is PartsRegistry
    assert type(g.model.geometry) is _Geometry
    g.end()


# ---------------------------------------------------------------------
# FEMData.from_msh
# ---------------------------------------------------------------------

def test_from_msh_loads_into_a_model_of_its_own(tmp_path):
    with _open_with("w") as w:
        _box(w, 1)
        w.mesh.sizing.set_global_size(1.0)
        w.mesh.generation.generate(dim=3)
        n = len(gmsh.model.mesh.getNodes()[0])
        gmsh.write(str(tmp_path / "w.msh"))
    (tmp_path / "bad.msh").write_text("$MeshFormat\n4.1 0 8\n$EndMeshFormat\n$Nodes\n1 x")

    g = _open("g")
    _box(g, 3)
    entities = gmsh.model.getEntities()
    fem = FEMData.from_msh(str(tmp_path / "w.msh"), dim=3)
    assert len(fem.nodes.ids) == n > 0
    with pytest.raises(Exception):
        FEMData.from_msh(str(tmp_path / "bad.msh"), dim=3)
    with pytest.raises(Exception):
        FEMData.from_msh(str(tmp_path / "none.msh"), dim=3)
    assert gmsh.model.list() == ["", "g"] and gmsh.model.getCurrent() == "g"
    assert gmsh.model.getEntities() == entities
    assert len(gmsh.model.mesh.getNodes()[0]) == 0
    g.loader.from_msh(str(tmp_path / "w.msh"), dim=3)   # meant for the session
    assert len(gmsh.model.mesh.getNodes()[0]) == n
    g.end()
    assert len(FEMData.from_msh(str(tmp_path / "w.msh"), dim=3).nodes.ids) == n
    assert not gmsh.isInitialized()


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


def _raw_model(name: str, volume: float) -> None:
    gmsh.model.add(name)
    gmsh.model.occ.addBox(0, 0, 0, volume, 1, 1)
    gmsh.model.occ.synchronize()


def test_a_raw_model_with_the_name_of_an_inner_part_is_kept():
    """The end of the part removes the model of the part, never the user's,
    and never takes the one for the other."""
    g = _open("g")
    _box(g, 1)
    part = Part("m").begin()
    _box(part, 2)
    _raw_model("m", 7)
    part.end()
    assert gmsh.model.getCurrent() == "g" and _volumes() == [1]
    assert _volumes("m") == [7]
    gmsh.model.setCurrent("m")
    gmsh.model.remove()
    # Gmsh goes to the model of the part, which it could not remove.
    assert gmsh.model.getCurrent() == "m" and _volumes() == [2]
    _box(g, 3, x=5)
    assert gmsh.model.getCurrent() == "g" and _volumes() == [1, 3]
    assert _volumes("m") == [2]
    with Part("m") as p:
        _box(p, 4)
        assert gmsh.model.getCurrent() == "m (2)"
    assert gmsh.model.getCurrent() == "g" and _volumes() == [1, 3]
    g.end()


def test_a_raw_model_with_the_name_of_the_outer_session_is_named():
    """The model of the session is out of reach: an error or a warning,
    never the user's model in its place."""
    g = _open("m")
    _box(g, 1)
    part = Part("p").begin()
    _raw_model("m", 7)
    gmsh.model.setCurrent("p")
    with pytest.raises(_session_mod.SessionModelError, match="'m'.*raw.*'p'"):
        _box(g, 3)
    with pytest.warns(_session_mod.SessionModelWarning,
                      match="'m' cannot be made current again: a newer model"):
        part.end()
    assert _volumes("m") == [7]
    g.end()


@pytest.mark.parametrize("nested", [False, True])
def test_a_session_behind_a_raw_model_never_draws_into_a_third_one(nested):
    """When ``x`` ends Gmsh cannot reach the session: a call is an error, not
    a shape in the model where Gmsh happens to be.  The user can still choose
    the raw model."""
    x = _open("x")
    m = _open("m")
    _box(m, 2)
    _raw_model("m", 7)
    with pytest.warns(_session_mod.SessionModelWarning, match="a newer model"):
        x.end()
    if nested:
        with Part("p") as p:
            _box(p, 3)
    with pytest.raises(_session_mod.SessionModelError, match="'m'.*raw"):
        _box(m, 5)
    assert _volumes() == []
    gmsh.model.setCurrent("m")
    _box(m, 5, x=20)
    assert _volumes() == [5, 7]
    gmsh.model.remove()
    _box(m, 6, x=20)
    assert _volumes() == [2, 6]
    m.end()


def test_the_only_open_session_behind_a_raw_model_is_an_error():
    """The model that was added for this is removed from the user's Gmsh."""
    gmsh.initialize()
    _raw_model("mine", 9)
    g = _open("m")
    _box(g, 1)
    part = Part("p").begin()
    _raw_model("m", 7)
    with pytest.warns(_session_mod.SessionModelWarning, match="a newer model"):
        part.end()
    with pytest.raises(_session_mod.SessionModelError, match="'m'.*raw"):
        _box(g, 5)
    assert _volumes("m") == [7] and _volumes("mine") == [9]
    with pytest.warns(_session_mod.SessionModelWarning, match="nothing is written"):
        g.end()
    assert gmsh.model.list() == ["", "mine", "m", "m"]
    assert gmsh.model.getCurrent() == "mine"


def test_a_lost_model_of_the_user_leaves_gmsh_to_the_open_session():
    gmsh.initialize()
    _raw_model("mine", 7)
    g = _open("g")
    _box(g, 1)
    gmsh.model.add("other")
    gmsh.model.setCurrent("mine")
    part = Part("p").begin()
    gmsh.model.setCurrent("mine")
    gmsh.model.remove()
    gmsh.model.setCurrent("p")
    with pytest.warns(_session_mod.SessionModelWarning, match="'mine'.*removed"):
        part.end()
    assert gmsh.model.getCurrent() == "g" and _volumes() == [1]
    with pytest.warns(_session_mod.SessionModelWarning, match="'mine'"):
        g.end()


@pytest.mark.parametrize("one_more", [False, True])
def test_where_a_raw_removal_puts_gmsh_is_not_taken_for_the_session(one_more):
    """Raw Gmsh goes to the next model in its list when the current one is
    removed: here to that of another session."""
    gmsh.initialize()
    _raw_model("u", 9)
    first = _open("m")
    _box(first, 1)
    g = _open("m")
    _box(g, 2)
    last = _open("last") if one_more else None
    gmsh.model.setCurrent("u")
    gmsh.model.remove()
    assert gmsh.model.getCurrent() == "m" and _volumes() == [1]
    _box(g, 5, x=20)
    assert _volumes() == [2, 5]
    g.end()
    if last is not None:
        last.end()
    assert _volumes("m") == [1]


def test_the_last_session_leaves_gmsh_on_a_model_of_the_user():
    """The model from before is out of reach, and no session is open: Gmsh
    does not go to its empty model."""
    gmsh.initialize()
    _raw_model("m", 7)
    g = _open("g")
    _raw_model("m", 9)
    with pytest.warns(_session_mod.SessionModelWarning, match="a newer model"):
        g.end()
    assert gmsh.model.getCurrent() == "m" and _volumes() == [9]


def test_an_inner_model_that_raw_gmsh_removed_costs_the_outer_nothing():
    """Both have one name: the end of the part must neither remove the
    model of the session in its place, nor write its shapes."""
    g = _open("twin")
    _box(g, 1)
    part = Part("twin").begin()
    _box(part, 2)
    gmsh.model.remove()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        part.end()
    assert not part.has_file
    assert gmsh.model.getCurrent() == "twin" and _volumes() == [1]
    g.end()


@pytest.mark.parametrize("name", ["g2", "g1"])
def test_a_session_that_gmsh_finalize_cut_off_is_refused(name):
    g1 = _open("g1")
    _box(g1, 1)
    gmsh.finalize()
    g2 = _open(name)
    _box(g2, 2)
    with pytest.raises(_session_mod.SessionModelError, match=f"'g1'.*'{name}'"):
        _box(g1, 3)
    assert _volumes() == [2]
    g2.end()
