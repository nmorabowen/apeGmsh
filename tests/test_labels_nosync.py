"""``add_*(..., sync=False, label=...)`` keeps its label.

The label was a physical group on entities gmsh did not know yet, so it
was dropped without a word and a later lookup raised ``KeyError``.  It is
now held until the next synchronising apeGmsh call: ``g.model.sync()``,
a label query, a boolean / transform, ``generate`` or ``get_fem_data``.
"""
import gmsh
import pytest


def _storey(g, *, sync):
    """Two slab panels, two beams and a column per level, labels shared."""
    geo = g.model.geometry
    for k in (1, 2):
        z = float(k)
        for x0 in (0.0, 1.0):
            geo.add_rectangle(x0, 0.0, z, 1.0, 1.0, label=f"Slab_{k}", sync=sync)
        for y in (0.0, 1.0):
            geo.add_polyline([(0.0, y, z), (2.0, y, z)], label=f"Beam_{k}", sync=sync)
        geo.add_polyline([(0.0, 0.0, z - 1.0), (0.0, 0.0, z)], label=f"Col_{k}", sync=sync)
        geo.add_rectangle(0.0, 0.0, z - 1.0, 2.0, 1.0, plane="xz", label=f"Wall_{k}", sync=sync)


def _label_map(g):
    return {
        (name, d): sorted(g.labels.entities(name, dim=d))
        for name in g.labels.get_all()
        for d in (1, 2)
        if _has(g, name, d)
    }


def _has(g, name, d):
    try:
        return bool(g.labels.entities(name, dim=d))
    except (KeyError, ValueError):
        return False


def test_sync_false_label_survives_model_sync(g):
    tag = g.model.geometry.add_rectangle(0, 0, 0, 1, 1, label="A", sync=False)
    curves = g.model.geometry.add_polyline([(0, 0, 0), (0, 0, 1)], label="B", sync=False)
    g.model.sync()
    assert g.labels.entities("A", dim=2) == [tag]
    assert g.labels.entities("B", dim=1) == curves


def test_fast_pattern_matches_sync_true(tmp_path):
    """sync=False + label= + one g.model.sync() == sync=True, label for label."""
    from apeGmsh import apeGmsh

    maps = {}
    for sync in (True, False):
        with apeGmsh(model_name=f"nosync_{sync}", verbose=False,
                     save_to=str(tmp_path / f"m_{sync}.h5")) as s:
            _storey(s, sync=sync)
            if not sync:
                s.model.sync()
            maps[sync] = _label_map(s)
            # the held-label mark leaves no trace on the model
            assert gmsh.model.getAttributeNames() == []
    assert maps[False] == maps[True]
    assert len(maps[True]) == 8


def test_label_query_binds_without_explicit_sync(g):
    tag = g.model.geometry.add_rectangle(0, 0, 0, 1, 1, label="A", sync=False)
    assert g.labels.has("A")
    assert g.labels.entities("A", dim=2) == [tag]


def test_pending_label_follows_a_boolean(g):
    """A boolean on raw tags binds the held labels first, then remaps them."""
    s = g.model.geometry.add_rectangle(0, 0, 0, 2, 1, label="Slab", sync=False)
    c = g.model.geometry.add_polyline([(1, 0, 0), (1, 1, 0)], label="Cut", sync=False)
    g.model.boolean.fragment([(2, s)], [(1, t) for t in c], dim=2)
    assert len(g.labels.entities("Slab", dim=2)) == 2


def test_generate_binds_pending_labels(g):
    g.model.geometry.add_rectangle(0, 0, 0, 1, 1, label="A", sync=False)
    g.mesh.sizing.set_global_size(0.5)
    g.mesh.generation.generate(dim=2)
    fem = g.mesh.queries.get_fem_data(dim=2)
    assert len(fem.elements.select(label="A").ids) > 0


def test_public_add_on_unsynced_tags_is_held(g):
    t = gmsh.model.occ.addRectangle(0, 0, 0, 1, 1)
    g.labels.add(2, [t], name="raw")
    g.model.sync()
    assert g.labels.entities("raw", dim=2) == [t]


def test_label_of_an_entity_removed_before_binding_warns(g):
    t = g.model.geometry.add_rectangle(0, 0, 0, 1, 1, label="gone", sync=False)
    gmsh.model.occ.remove([(2, t)], recursive=True)
    with pytest.warns(UserWarning, match="gone"):
        g.model.sync()
    assert not g.labels.has("gone")


def test_bound_label_survives_a_later_unsynced_batch(g):
    a = g.model.geometry.add_rectangle(0, 0, 0, 1, 1, label="A")
    b = g.model.geometry.add_rectangle(2, 0, 0, 1, 1, label="A", sync=False)
    c = g.model.geometry.add_rectangle(4, 0, 0, 1, 1, label="C", sync=False)
    g.model.sync()
    assert sorted(g.labels.entities("A", dim=2)) == sorted([a, b])
    assert g.labels.entities("C", dim=2) == [c]


@pytest.fixture
def nosync_part():
    """A Part whose only label was asked for with sync=False (built
    before the assembly session: one gmsh kernel at a time)."""
    from apeGmsh import Part

    p = Part("nosync_part")
    with p:
        p.model.geometry.add_rectangle(0, 0, 0, 1, 1, label="slab", sync=False)
    yield p
    p.cleanup()


def test_part_carries_a_label_made_with_sync_false(nosync_part, g):
    """A Part's sidecar anchors include labels held at ``end()``."""
    inst = g.parts.add(nosync_part, label="s1")
    assert "s1.slab" in inst.label_names
    assert len(g.labels.entities("s1.slab", dim=2)) == 1


# ---------------------------------------------------------------------
# Review fixes (PR #2494): session ownership, make_conformal, bind sites
# ---------------------------------------------------------------------

def _names_in_the_current_model() -> set[str]:
    return {gmsh.model.getPhysicalName(d, t) for d, t in gmsh.model.getPhysicalGroups()}


def test_held_label_does_not_leak_into_another_session(tmp_path):
    """A label held in s1 is not in s2's model, .msh or FEM data, and is
    bound in its own model afterwards."""
    from apeGmsh import apeGmsh

    s1 = apeGmsh(model_name="leak_s1", verbose=False)
    s1.begin()
    try:
        tag = s1.model.geometry.add_rectangle(0, 0, 0, 1, 1, label="LEAK", sync=False)
        with apeGmsh(model_name="leak_s2", verbose=False) as s2:
            s2.model.geometry.add_box(0, 0, 0, 1, 1, 1)
            s2.mesh.sizing.set_global_size(0.5)
            s2.mesh.generation.generate(dim=3)
            assert "LEAK" not in s2.labels.get_all()
            fem = s2.mesh.queries.get_fem_data(dim=3)
            with pytest.raises(KeyError, match="LEAK"):
                fem.elements.select(label="LEAK")
            out = tmp_path / "s2.msh"
            gmsh.write(str(out))
            assert "LEAK" not in out.read_text(errors="ignore")
        # s2's end() gave gmsh back to s1's model: the label binds there.
        s1.model.sync()
        assert _names_in_the_current_model() == {"_label:LEAK"}
        assert s1.labels.entities("LEAK", dim=2) == [tag]
    finally:
        s1.end()


def test_unnamed_session_binds_its_held_label(tmp_path):
    """An unnamed session's model shares the name '' with gmsh's default
    model; ownership does not hang on the name."""
    from apeGmsh import apeGmsh

    with apeGmsh(verbose=False, save_to=str(tmp_path / "m.h5")) as g:
        assert g.name == ""
        tag = g.model.geometry.add_rectangle(0, 0, 0, 1, 1, label="D", sync=False)
        g.model.sync()
        assert g.labels.has("D")
        assert g.labels.entities("D", dim=2) == [tag]


def test_same_name_nested_session_neither_leaks_nor_binds_blind():
    """Two models named 'dup': s2 never carries s1's label, and s1 binds it
    in its own model."""
    from apeGmsh import apeGmsh

    s1 = apeGmsh(model_name="dup", verbose=False)
    s1.begin()
    try:
        tag = s1.model.geometry.add_rectangle(0, 0, 0, 1, 1, label="SAME", sync=False)
        with apeGmsh(model_name="dup", verbose=False) as s2:
            s2.model.geometry.add_box(0, 0, 0, 1, 1, 1)
            s2.mesh.sizing.set_global_size(0.5)
            s2.mesh.generation.generate(dim=3)
            assert "SAME" not in s2.labels.get_all()
            assert "_label:SAME" not in _names_in_the_current_model()
        s1.model.sync()
        assert gmsh.model.getEntities(3) == []      # s1's model, not s2's
        assert s1.labels.entities("SAME", dim=2) == [tag]
    finally:
        s1.end()


def test_holding_in_another_sessions_model_is_refused():
    """s1 holds a label, then is asked for another on an entity of a model
    that is not its own: the label is refused.  Another session's model is
    reached with ``s1.labels`` kept in a variable, a raw one with
    ``gmsh.model.add``."""
    from apeGmsh import apeGmsh

    s1 = apeGmsh(model_name="refuse_s1", verbose=False)
    s1.begin()
    try:
        s1.model.geometry.add_rectangle(0, 0, 0, 1, 1, label="A", sync=False)
        labels = s1.labels
        with apeGmsh(model_name="refuse_s2", verbose=False):
            tag = gmsh.model.occ.addRectangle(0, 0, 0, 1, 1)
            with pytest.raises(RuntimeError, match="'refuse_s1'.*'refuse_s2'"):
                labels.add(2, [tag], name="B")
            assert "apeGmsh.heldLabels" not in gmsh.model.getAttributeNames()
        gmsh.model.add("refuse_raw")
        tag = gmsh.model.occ.addRectangle(0, 0, 0, 1, 1)
        with pytest.raises(RuntimeError, match="another session"):
            s1.labels.add(2, [tag], name="B")
        # the refused hold leaves no mark on that model
        assert "apeGmsh.heldLabels" not in gmsh.model.getAttributeNames()
        gmsh.model.remove()
        gmsh.model.setCurrent("refuse_s1")
        assert s1.labels.get_all() == ["A"]
    finally:
        s1.end()


@pytest.mark.parametrize("another_is_open", [False, True])
def test_label_still_held_when_its_model_is_gone_warns_at_end(another_is_open):
    """end() cannot bind into a model that raw gmsh removed, so it says the
    label is lost."""
    from apeGmsh import apeGmsh

    s1 = apeGmsh(model_name="lost_s1", verbose=False, _artifacts=False)
    s1.begin()
    s1.model.geometry.add_rectangle(0, 0, 0, 1, 1, label="LOST", sync=False)
    gmsh.model.remove()
    s2 = apeGmsh(model_name="lost_s2", verbose=False, _artifacts=False)
    if another_is_open:
        s2.begin()
        s2.model.geometry.add_box(0, 0, 0, 1, 1, 1)
    try:
        with pytest.warns(UserWarning, match="LOST"):
            s1.end()
        if another_is_open:
            assert "_label:LOST" not in _names_in_the_current_model()
    finally:
        s2.end()


@pytest.mark.parametrize("sync", [True, False])
def test_make_conformal_fragments_entities_made_with_sync_false(g, sync):
    """make_conformal binds held labels before it reads the entities, so
    sync=False fragments exactly like sync=True."""
    g.model.geometry.add_rectangle(0, 0, 0, 2, 1, label="A", sync=sync)
    g.model.geometry.add_polyline([(1, 0, 0), (1, 1, 0)], label="B", sync=sync)
    g.model.queries.make_conformal()
    assert len(g.labels.entities("A", dim=2)) == 2


def test_end_binds_held_labels(g, monkeypatch):
    """A session's end() creates its held labels (here a session that
    writes no artifact, so nothing else on the end() path binds them).
    They are read just before end() removes the model."""
    from apeGmsh import apeGmsh

    inner = apeGmsh(model_name="end_binds", verbose=False, _artifacts=False)
    inner.begin()
    tag = inner.model.geometry.add_rectangle(0, 0, 0, 1, 1, label="E", sync=False)
    named = {}
    drop = inner._drop_model

    def read_then_drop():
        assert gmsh.model.getCurrent() == "end_binds"
        named.update({
            gmsh.model.getPhysicalName(d, t): list(gmsh.model.getEntitiesForPhysicalGroup(d, t))
            for d, t in gmsh.model.getPhysicalGroups(2)
        })
        drop()

    monkeypatch.setattr(inner, "_drop_model", read_then_drop)
    inner.end()
    assert named == {"_label:E": [tag]}
    assert gmsh.model.getCurrent() == "test"


def test_get_fem_data_binds_held_labels_without_generate(g):
    """get_fem_data binds on its own (the mesh here is a raw gmsh one)."""
    g.model.geometry.add_rectangle(0, 0, 0, 1, 1, label="A", sync=False)
    gmsh.model.occ.synchronize()
    gmsh.model.mesh.setSize(gmsh.model.getEntities(0), 0.5)
    gmsh.model.mesh.generate(2)
    fem = g.mesh.queries.get_fem_data(dim=2)
    assert len(fem.elements.select(label="A").ids) > 0


def test_remove_binds_held_labels_first(g):
    g.model.geometry.add_rectangle(0, 0, 0, 1, 1, label="A", sync=False)
    g.labels.remove("A")
    g.model.sync()
    assert not g.labels.has("A")


def test_rename_binds_held_labels_first(g):
    tag = g.model.geometry.add_rectangle(0, 0, 0, 1, 1, label="A", sync=False)
    g.labels.rename("A", "B")
    assert g.labels.entities("B", dim=2) == [tag]
    assert not g.labels.has("A")


def test_a_failed_bind_keeps_the_labels_not_yet_bound(g, monkeypatch):
    """An error while binding one held label loses no other."""
    from apeGmsh.core.Labels import Labels

    a = g.model.geometry.add_rectangle(0, 0, 0, 1, 1, label="A", sync=False)
    b = g.model.geometry.add_rectangle(2, 0, 0, 1, 1, label="B", sync=False)
    real = Labels._add_bound

    def failing(self, dim, tags, name, **kw):
        if name == "A":
            raise RuntimeError("bind failed")
        return real(self, dim, tags, name, **kw)

    monkeypatch.setattr(Labels, "_add_bound", failing)
    with pytest.raises(RuntimeError, match="bind failed"):
        g.model.sync()
    monkeypatch.undo()
    g.model.sync()
    assert g.labels.entities("A", dim=2) == [a]
    assert g.labels.entities("B", dim=2) == [b]

def test_a_non_holding_sessions_msh_carries_no_held_mark(tmp_path):
    """Probing a model for the held-label mark adds nothing to it: in gmsh
    4.15 getAttribute on a missing name creates an entry that a .msh
    write saves as its own section."""
    from apeGmsh import apeGmsh

    a = apeGmsh(model_name="mark_a", verbose=False)
    a.begin()
    try:
        tag = a.model.geometry.add_rectangle(0, 0, 0, 1, 1, label="X", sync=False)
        with apeGmsh(model_name="mark_b", verbose=False, _artifacts=False) as b:
            b.model.geometry.add_box(0, 0, 0, 1, 1, 1)
            b.model.sync()              # a holds a label: b's model is probed
            out = tmp_path / "b.msh"
            gmsh.write(str(out))
        assert "$apeGmsh.heldLabels" not in out.read_text(errors="ignore")
        assert a.labels.entities("X", dim=2) == [tag]
    finally:
        a.end()
