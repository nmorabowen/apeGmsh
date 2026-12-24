"""Supports, ties, links and contact take the nodes of their target's elements (#3525).

``getNodes(includeBoundary=True)`` loses nodes where partitions meet and nodes
of entities embedded in the target, and ``partition()`` empties the entity that
a raw ``(dim, tag)`` or a part names.  Every verb now reads its targets through
``core/_target_mesh.py``.  The oracle is the connectivity of the target's own
elements, read from Gmsh before ``partition()``.

The lookup itself is tested with the masses, in
``test_masses_mesh_selection_refuse.py``.
"""
from __future__ import annotations

import re
import warnings
from contextlib import contextmanager
from dataclasses import dataclass

import gmsh
import numpy as np
import pytest

from apeGmsh._kernel.records._constraints import NormalLaw, TangentialLaw
from apeGmsh.core._target_mesh import TargetMesh, TargetWithoutElementsWarning
from apeGmsh.interop.stko import read_scd
from apeGmsh.interop.stko.translate_mesh import build_mesh
from tests.interop.test_stko_translate_mesh import _write_scd

# No test here may meet the warning, except those that expect it.
pytestmark = pytest.mark.filterwarnings(
    "error::apeGmsh.core._target_mesh.TargetWithoutElementsWarning")

LAWS = {"normal": NormalLaw(kind="ent", k_per_area=1e6),
        "tangential": TangentialLaw(kind="elastic", k_per_area=1e6)}


# ---------------------------------------------------------------------
# The models
# ---------------------------------------------------------------------

@dataclass
class Model:
    """A meshed session, its targets ``name -> [(dim, tag)]`` and their nodes."""

    g: object
    dim: int
    targets: dict
    nodes: dict

    def fem(self):
        return self.g.mesh.queries.get_fem_data(dim=self.dim)


def _own_nodes(dts):
    return {int(n) for d, t in dts
            for block in gmsh.model.mesh.getElements(d, t)[2] for n in block}


def _centre(d, t):
    return np.array(gmsh.model.occ.getCenterOfMass(d, t))


def _side(solid, axis, value):
    """The face of *solid*, or the edge of a surface, at *axis* = *value*."""
    side, = (dt for dt in gmsh.model.getBoundary([solid], oriented=False)
             if abs(_centre(*dt)[axis] - value) < 1e-6)
    return [side]


def _finish(g, dim, targets):
    """Name each target as a group and as a label, mesh, read the oracle."""
    for name, dts in targets.items():
        tags = [t for _, t in dts]
        g.physical.add(dts[0][0], tags, name=name)
        g.labels.add(dts[0][0], tags, f"{name}_l")
    g.mesh.generation.generate(dim=dim)
    return Model(g, dim, targets, {k: _own_nodes(v) for k, v in targets.items()})


def _solids(g):
    """Two unit blocks that touch at z = 1 without sharing nodes, a small
    block and a bar inside the lower one, and a point above."""
    add = g.model.geometry
    with g.parts.part("lo"):
        add.add_box(0, 0, 0, 1, 1, 1)
    with g.parts.part("up"):
        add.add_box(0, 0, 1, 1, 1, 1)
    with g.parts.part("in"):
        add.add_box(.21, .22, .23, .3, .3, .3)
    with g.parts.part("bar"):
        bar = add.add_line(add.add_point(.13, .17, .11),
                           add.add_point(.81, .77, .89))
    ref = add.add_point(.5, .5, 3)
    lo, up, inner = (3, 1), (3, 2), (3, 3)
    return {"Lo": [lo], "Up": [up], "In": [inner], "Bar": [(1, int(bar))],
            "Ref": [(0, int(ref))], "Top": _side(lo, 2, 1),
            "Bot": _side(up, 2, 1), "Base": _side(lo, 2, 0),
            "X0": _side(lo, 0, 0), "X1": _side(lo, 0, 1)}


def _hexahedra(g):
    """Each block has 3 x 3 x 3 hexahedra: partition(2) already loses nodes."""
    targets = _solids(g)
    g.mesh.sizing.set_global_size(1 / 3)
    for _, t in gmsh.model.getBoundary(
            gmsh.model.getEntities(2), combined=False, oriented=False):
        gmsh.model.mesh.setTransfiniteCurve(t, 4)
    for _, t in gmsh.model.getEntities(2):
        gmsh.model.mesh.setTransfiniteSurface(t)
        gmsh.model.mesh.setRecombine(2, t)
    for _, t in gmsh.model.getEntities(3):
        gmsh.model.mesh.setTransfiniteVolume(t)
    return _finish(g, 3, targets)


def _embedded(g):
    """Tetrahedra, with a line and a point embedded in each horizontal face
    and in two sides, and a line inside the small block."""
    targets = _solids(g)
    occ, embed = gmsh.model.occ, gmsh.model.mesh.embed
    todo = []
    for name, at in (("Base", lambda u, v: (u, v, 0)),
                     ("Top", lambda u, v: (u, v, 1)),
                     ("Bot", lambda u, v: (u, v, 1)),
                     ("X0", lambda u, v: (0, u, v)),
                     ("X1", lambda u, v: (1, u, v))):
        line = occ.addLine(occ.addPoint(*at(.23, .31)), occ.addPoint(*at(.74, .62)))
        todo += [(1, line, targets[name][0]),
                 (0, occ.addPoint(*at(.45, .75)), targets[name][0])]
    todo.append((1, occ.addLine(occ.addPoint(.3, .3, .3),
                                occ.addPoint(.42, .4, .45)), targets["In"][0]))
    occ.synchronize()
    for d, t, host in todo:
        embed(d, [t], *host)
    g.mesh.sizing.set_global_size(.35)
    return _finish(g, 3, targets)


def _plates(g):
    """2-D: two unit plates that touch at x = 1 without sharing nodes."""
    add = g.model.geometry
    with g.parts.part("left"):
        add.add_rectangle(0, 0, 0, 1, 1)
    with g.parts.part("right"):
        add.add_rectangle(1, 0, 0, 1, 1)
    left, right = (2, 1), (2, 2)
    targets = {"Left": [left], "Right": [right], "M": _side(left, 0, 1),
               "S": _side(right, 0, 1), "Foot": _side(left, 1, 0)}
    for _, t in gmsh.model.getEntities(1):
        gmsh.model.mesh.setTransfiniteCurve(t, 6)
    g.mesh.sizing.set_global_size(.2)
    return _finish(g, 2, targets)


def _metis(n):
    return lambda g: g.mesh.partitioning.partition(n)


def _scattered(n):
    """Element i goes to partition i % n: cuts everywhere."""
    def partition(g):
        tags = [int(t) for block in gmsh.model.mesh.getElements()[1]
                for t in block]
        g.mesh.partitioning.partition_explicit(
            n, tags, [i % n + 1 for i in range(len(tags))])
    return partition


PARTITIONS = pytest.mark.parametrize("partition", (
    None, _metis(1), _metis(2), _metis(6), _scattered(3)),
    ids=("plain", "1", "2", "6", "scattered"))


# ---------------------------------------------------------------------
# What a verb bound
# ---------------------------------------------------------------------

def _ints(value):
    return {int(n) for n in np.asarray(value).ravel()}


def _flat(records):
    for r in records:
        yield r
        yield from getattr(r, "slave_records", None) or []


def _bound(fem):
    """``(nodes of the slave side, nodes of the master side)`` of *fem*."""
    streams = [s for owner, names in (
        (fem.nodes, ("constraints", "sp")),
        (fem.elements, ("constraints", "contacts", "contact_planes",
                        "interfaces", "embed_ties", "reinforce_ties")))
        for s in (getattr(owner, n) for n in names) if s is not None]
    slave, master = set(), set()
    for r in _flat(r for s in streams for r in s):
        for side, names in (
                (slave, ("node_id", "slave_node", "slave_nodes", "slave_faces",
                         "rebar_node", "node")),
                (master, ("master_node", "master_nodes", "master_faces"))):
            for name in names:
                value = getattr(r, name, None)
                if value is not None:
                    side |= _ints(value)
    return slave - {0}, master - {0}


def _declare(m, verb, way, a, b, **kw):
    """Call ``verb(a, b)`` with the targets named as *way* says."""
    if way == "tag":
        # Names of other targets: only the raw tags lead to the right one.
        both = {"embed": ("host_entities", "nodes_entities"),
                "embedded": ("host_entities", "embedded_entities"),
                "reinforce": ("host_entities", "bars_entities")}
        first, second = both.get(verb.__name__,
                                 ("master_entities", "slave_entities"))
        decoy = "X0" if "X0" in m.targets else "Foot"
        if a == "Ref":  # these take raw tags for the slave side only
            return verb(a, decoy, **{second: m.targets[b]}, **kw)
        return verb(decoy, decoy, **{first: m.targets[a],
                                     second: m.targets[b]}, **kw)
    if way == "label":
        a, b = f"{a}_l", f"{b}_l"
    return verb(a, b, **kw)


def _pair(name, a, b, **kw):
    def run(m, way):
        _declare(m, getattr(m.g.constraints, name), way, a, b, **kw)
    return run


def _own(name, a, b, **kw):
    """``g.embed`` and ``g.reinforce``."""
    def run(m, way):
        composite = getattr(m.g, name)
        _declare(m, getattr(composite, name), way, a, b, **kw)
    return run


def _bc(name):
    def run(m, way):
        m.g.constraints.bc(**{"pg": {"pg": name}, "label": {"label": f"{name}_l"},
                              "tag": {"tag": m.targets[name]}}[way])
    return run


def _node_to_surface(name):
    def run(m, way):
        verb = getattr(m.g.constraints, name)
        if way == "tag":
            verb(m.targets["Ref"][0][1], [t for _, t in m.targets["Top"]])
        else:
            _declare(m, verb, way, "Ref", "Top")
    return run


def _contact_plane(name, normal):
    def run(m, way):
        raw = {"slave_entities": m.targets[name]} if way == "tag" else {}
        m.g.constraints.contact_plane(
            "X0" if raw and m.dim == 3 else name, normal=normal,
            point=(0.,) * m.dim, kn=1e6, **raw)
    return run


ABOVE = {"master_point": (.5, .5, 3.)}
ALL, NAMES, NO_LABEL = ("pg", "label", "tag"), ("pg", "label"), ("pg", "tag")

#: verb -> (declare, slave target, master target or None, ways to name them).
#: ``g.constraints.contact`` and the like do not look at labels.
SOLID_VERBS = {
    "bc volume": (_bc("Lo"), "Lo", None, ALL),
    "bc face": (_bc("Base"), "Base", None, ALL),
    "equal_dof": (_pair("equal_dof", "Top", "Bot"), "Bot", "Top", ALL),
    "equal_dof_mixed": (_pair("equal_dof_mixed", "Top", "Bot",
                              dof_pairs=[(1, 1)]), "Bot", "Top", ALL),
    "penalty": (_pair("penalty", "Top", "Bot"), "Bot", "Top", NAMES),
    "periodic": (_pair("periodic", "X0", "X1", axis="x"), "X1", "X0", ALL),
    "rigid_link": (_pair("rigid_link", "Ref", "Lo", **ABOVE),
                   "Lo", "Ref", ALL),
    "rigid_body": (_pair("rigid_body", "Ref", "Top", **ABOVE),
                   "Top", "Ref", NAMES),
    "kinematic_coupling": (_pair("kinematic_coupling", "Ref", "Top",
                                 dofs=[1, 2, 3], **ABOVE), "Top", "Ref", NAMES),
    "rigid_diaphragm": (_pair("rigid_diaphragm", "Ref", "Top",
                              plane_tolerance=2.1), "Top", "Ref", NAMES),
    # its record calls the reference node the slave
    "distributing_coupling": (_pair("distributing_coupling", "Ref", "Top",
                                    **ABOVE), "Ref", "Top", NAMES),
    "distributing_coupling area": (
        _pair("distributing_coupling", "Ref", "Top", weighting="area",
              **ABOVE), "Ref", "Top", NAMES),
    "node_to_surface": (_node_to_surface("node_to_surface"),
                        "Top", "Ref", ALL),
    "node_to_surface_spring": (_node_to_surface("node_to_surface_spring"),
                               "Top", "Ref", ALL),
    "tie": (_pair("tie", "Top", "Bot", tolerance=.01), "Bot", "Top", ALL),
    "tie mortar": (_pair("tie", "Top", "Bot", tolerance=.01, method="mortar",
                         enforce="equation"), "Bot", "Top", ALL),
    # a node of an edge can go to either face there, so no exact master
    "tie volume": (_pair("tie", "Lo", "Bot", tolerance=.01),
                   "Bot", None, ALL),
    "tied_contact": (_pair("tied_contact", "Top", "Bot", tolerance=.01),
                     "Bot", "Top", ALL),
    "contact": (_pair("contact", "Top", "Bot", kn=1e6),
                "Bot", "Top", NO_LABEL),
    "contact mortar": (_pair("contact", "Top", "Bot", formulation="mortar",
                             eps_n=1e6), "Bot", "Top", NO_LABEL),
    "contact_plane": (_contact_plane("Base", (0., 0., 1.)),
                      "Base", None, NO_LABEL),
    "interface": (_pair("interface", "Top", "Bot", slave_ndf=3, **LAWS),
                  "Bot", "Top", NO_LABEL),
    "embedded": (_pair("embedded", "Lo", "In"), "In", None, NO_LABEL),
    "embed": (_own("embed", "Lo", "In", k=1e6, tolerance=.3), "In", None, NO_LABEL),
    "reinforce": (_own("reinforce", "Lo", "Bar", perfect=1e6,
                       bar_diameter=.02, kt=1e6), "Bar", None, NO_LABEL),
}
PLATE_VERBS = {
    "bc": (_bc("Foot"), "Foot", None, ALL),
    "contact": (_pair("contact", "M", "S", kn=1e6, outward="winding"),
                "S", "M", NO_LABEL),
    "contact mortar": (_pair("contact", "M", "S", formulation="mortar",
                             eps_n=1e6, outward=(1., 0.)),
                       "S", "M", NO_LABEL),
    "contact_plane": (_contact_plane("Foot", (0., 1.)), "Foot", None, NO_LABEL),
    "interface": (_pair("interface", "M", "S", thickness=1., **LAWS),
                  "S", "M", NO_LABEL),
}


def _clear(g):
    for composite in (g.constraints, g.embed, g.reinforce):
        composite.clear()


def _check(m, verb, table, ways=None):
    run, slave, master, allowed = table[verb]
    for way in ways or allowed:
        _clear(m.g)
        run(m, way)
        got = _bound(m.fem())
        assert got[0] >= m.nodes[slave], way
        if "node_to_surface" not in verb:  # it adds a node per slave node
            assert got[0] == m.nodes[slave], way
        if master:
            assert got[1] - got[0] == m.nodes[master], way


@PARTITIONS
@pytest.mark.parametrize("verb", SOLID_VERBS)
@pytest.mark.parametrize("build", (_hexahedra, _embedded),
                         ids=("hexahedra", "embedded"))
def test_a_verb_binds_the_nodes_of_the_targets_elements(
        g, build, verb, partition):
    m = build(g)
    if partition:
        partition(g)
    _check(m, verb, SOLID_VERBS)


@PARTITIONS
@pytest.mark.parametrize("verb", PLATE_VERBS)
def test_a_plane_verb_binds_the_nodes_of_the_targets_elements(
        g, verb, partition):
    m = _plates(g)
    if partition:
        partition(g)
    _check(m, verb, PLATE_VERBS)


# ---------------------------------------------------------------------
# Parts
# ---------------------------------------------------------------------

#: verb -> declare(g), with a part as target.  A part holds its points and
#: curves too, so some verbs refuse one as master or host, on any mesh.
PART_VERBS = {
    "bc": lambda c, g: c.bc("lo"),
    "equal_dof": lambda c, g: c.equal_dof("lo", "up"),
    "rigid_link": lambda c, g: c.rigid_link("Ref", "lo", **ABOVE),
    "tie": lambda c, g: c.tie("lo", "up", tolerance=.01),
    "tied_contact": lambda c, g: c.tied_contact("lo", "up", tolerance=.01),
    "contact": lambda c, g: c.contact("Top", "up", kn=1e6),
    "contact_plane": lambda c, g: c.contact_plane(
        "lo", normal=(0., 0., 1.), point=(0., 0., 0.), kn=1e6),
    "embedded": lambda c, g: c.embedded("Lo", "in"),
    "embed": lambda c, g: g.embed.embed("Lo", "in", k=1e6, tolerance=.3),
    "reinforce": lambda c, g: g.reinforce.reinforce(
        "Lo", "bar", perfect=1e6, bar_diameter=.02, kt=1e6),
}


@pytest.mark.parametrize("n_parts", (2, 6))
@pytest.mark.parametrize("verb", PART_VERBS)
@pytest.mark.parametrize("build", (_hexahedra, _embedded),
                         ids=("hexahedra", "embedded"))
def test_a_part_gives_the_same_nodes_after_partition(g, build, verb, n_parts):
    m = build(g)
    PART_VERBS[verb](g.constraints, g)
    before = m.fem()
    assert _bound(before)[0]
    g.mesh.partitioning.partition(n_parts)
    after = m.fem()
    assert _bound(after) == _bound(before)
    # A node on an edge is as near to two facets: it takes the same one.
    assert _pairs(after) == _pairs(before)


def _bricks(g):
    """2 x 2 x 2 exact cubes, with a bar and points where they meet: each
    node of those is equally near to several hosts."""
    add = g.model.geometry
    box = add.add_box(0, 0, 0, 1, 1, 1)
    bar = add.add_line(add.add_point(0, .5, .5), add.add_point(1, .5, .5))
    for _, t in gmsh.model.getEntities(1):
        gmsh.model.mesh.setTransfiniteCurve(t, 3)
    for _, t in gmsh.model.getEntities(2):
        gmsh.model.mesh.setTransfiniteSurface(t)
        gmsh.model.mesh.setRecombine(2, t)
    gmsh.model.mesh.setTransfiniteVolume(box)
    return _finish(g, 3, {"Lo": [(3, box)], "Bar": [(1, bar)]})


HOST_VERBS = {
    "embed": lambda g: g.embed.embed("Lo", "Bar", k=1e6, tolerance=.3),
    "embedded": lambda g: g.constraints.embedded("Lo", "Bar"),
    "reinforce": lambda g: g.reinforce.reinforce(
        "Lo", "Bar", perfect=1e6, bar_diameter=.02, kt=1e6),
}


@pytest.mark.parametrize("partition", (
    _metis(1), _metis(2), _metis(6), _scattered(3)),
    ids=("1", "2", "6", "scattered"))
@pytest.mark.parametrize("verb", HOST_VERBS)
def test_a_node_between_two_hosts_takes_the_same_one_after_partition(
        g, verb, partition):
    m = _bricks(g)
    HOST_VERBS[verb](g)

    def hosts():
        e = m.fem().elements
        return {*((r.slave_node, *r.master_nodes)
                  for r in _flat(e.constraints)),
                *((r.node, *r.host_nodes) for r in e.embed_ties or ()),
                *((r.rebar_node, *r.host_nodes)
                  for r in e.reinforce_ties or ())}

    before = hosts()
    assert len(before) == 3
    partition(g)
    assert hosts() == before


def _ties(fem):
    return [r for r in _flat(fem.elements.constraints)
            if getattr(r, "weights", None) is not None]


def _pairs(fem):
    return {(r.slave_node, *r.master_nodes) for r in _ties(fem)}


@pytest.mark.parametrize("verb", ("tie", "tied_contact"))
@pytest.mark.parametrize("master", (
    {"pair": ("lo", "up")}, {"pair": ("Lo", "Bot")}, {"tag": True}),
    ids=("part", "volume group", "volume tag"))
@pytest.mark.parametrize("partition", (
    None, _metis(2), _metis(6), _metis(16), _scattered(3)),
    ids=("plain", "2", "6", "16", "scattered"))
def test_a_tie_has_no_pair_on_a_partition_cut(g, verb, master, partition):
    """Every master facet lies in one face of the block; a cut does not."""
    m = _hexahedra(g)
    if partition:
        partition(g)
    tie = getattr(g.constraints, verb)
    if "tag" in master:
        tie("X0", "X0", master_entities=[(3, 1)],
            slave_entities=m.targets["Bot"], tolerance=.01)
    else:
        tie(*master["pair"], tolerance=.01)
    fem = m.fem()
    xyz = dict(zip(np.asarray(fem.nodes.ids).tolist(), fem.nodes.coords))
    facets = [r.master_nodes for r in _ties(fem)]
    assert len(facets) >= 16
    for facet in facets:
        x = np.array([xyz[n] for n in facet])
        assert any(np.allclose(x[:, a], v) for a in range(3) for v in (0, 1, 2)
                   ), facet


# ---------------------------------------------------------------------
# Entities without elements, and tags that are not in the model
# ---------------------------------------------------------------------

@contextmanager
def _mesh_options(**options):
    """Set Mesh.* options, which would outlive the session, for a while."""
    before = {k: gmsh.option.getNumber(f"Mesh.{k}") for k in options}
    try:
        for k, value in options.items():
            gmsh.option.setNumber(f"Mesh.{k}", value)
        yield
    finally:
        for k, value in before.items():
            gmsh.option.setNumber(f"Mesh.{k}", value)


def _reload(g, path, *, save_all=0):
    """Write the mesh to a .msh file and read it into an empty model."""
    with _mesh_options(SaveAll=save_all):
        gmsh.write(str(path))
    gmsh.clear()
    g.model.io.load_msh(path)


@pytest.fixture
def lacking(g, tmp_path):
    """Two blocks from a file with the elements of the solids only."""
    add = g.model.geometry
    lo, up = add.add_box(0, 0, 0, 1, 1, 1), add.add_box(0, 0, 1, 1, 1, 1)
    top, bot = _side((3, lo), 2, 1), _side((3, up), 2, 1)
    g.physical.add_volume([lo], name="Lo")
    g.physical.add_volume([up], name="Up")
    g.mesh.sizing.set_global_size(.5)
    g.mesh.generation.generate(dim=3)
    _reload(g, tmp_path / "two.msh")
    return Model(g, 3, {"Top": top, "Bot": bot}, {})


def test_a_node_verb_warns_of_a_surface_without_elements(lacking):
    """It takes what Gmsh gives, as before.  After partition() it refuses."""
    g, (top,) = lacking.g, lacking.targets["Top"]
    want = {int(n) for n in gmsh.model.mesh.getNodes(
        *top, includeBoundary=True)[0]}
    g.constraints.bc(tag=[top])
    with pytest.warns(TargetWithoutElementsWarning, match=re.escape(
            f"bc target {[top]!r}: Gmsh has no elements for Surface {top[1]}, "
            f"so nodes may be missing.")):
        assert _bound(lacking.fem())[0] == want
    g.mesh.partitioning.partition(2)
    with pytest.raises(ValueError, match=re.escape(
            f"bc target {[top]!r}: Gmsh has no elements for Surface {top[1]}, "
            f"so what it adds to the target is not known.")):
        lacking.fem()


@pytest.mark.parametrize("n_parts", (0, 2))
@pytest.mark.parametrize("verb", ("tie", "tie volume", "contact"))
def test_a_face_verb_refuses_a_surface_without_elements(
        lacking, verb, n_parts):
    g, t = lacking.g, lacking.targets
    if n_parts:
        g.mesh.partitioning.partition(n_parts)
    if verb == "contact":
        g.constraints.contact("Lo", "Up", master_entities=t["Top"],
                              slave_entities=t["Bot"], kn=1e6)
    else:
        g.constraints.tie(
            "Lo", "Up", slave_entities=t["Bot"],
            master_entities=t["Top"] if verb == "tie" else [(3, 1)])
    # The slave side of a tie is looked up as nodes: it only warns.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", TargetWithoutElementsWarning)
        with pytest.raises(ValueError, match=(
                r"master.*: Gmsh has no elements for Surface \d+, so what")):
            lacking.fem()


@pytest.mark.parametrize("n_parts", (0, 2))
@pytest.mark.parametrize("verb", (
    "bc", "equal_dof", "tie", "contact", "contact_plane", "interface",
    "embedded", "embed", "reinforce"))
def test_a_tag_that_is_not_in_the_model_refuses(g, verb, n_parts):
    """Also beside one that is, where the rest would hide it."""
    m = _hexahedra(g)
    if n_parts:
        g.mesh.partitioning.partition(n_parts)
    c, face, solid = g.constraints, [*m.targets["Top"], (2, 99)], [(3, 1), (3, 99)]
    bot = m.targets["Bot"]
    if verb == "bc":
        c.bc(tag=face)
    elif verb == "contact_plane":
        c.contact_plane("Top", normal=(0., 0., 1.), point=(0., 0., 0.),
                        kn=1e6, slave_entities=face)
    elif verb == "embedded":
        c.embedded("Lo", "In", host_entities=solid,
                   embedded_entities=[(3, 3)])
    elif verb == "embed":
        g.embed.embed("Lo", "In", host_entities=solid,
                      nodes_entities=[(3, 3)], k=1e6)
    elif verb == "reinforce":
        g.reinforce.reinforce("Lo", "Bar", host_entities=solid, perfect=1e6,
                              bar_diameter=.02, kt=1e6)
    else:
        kw = {"contact": {"kn": 1e6}, "interface": {"slave_ndf": 3, **LAWS}}
        getattr(c, verb)("Top", "Bot", master_entities=face,
                         slave_entities=bot, **kw.get(verb, {}))
    with pytest.raises(ValueError, match=r"(Surface|Volume) 99 is not in the"):
        m.fem()


# ---------------------------------------------------------------------
# Order and cost
# ---------------------------------------------------------------------

def test_a_plain_mesh_keeps_the_order_of_the_slave_nodes(g):
    """The order that Gmsh gives, as before: contact numbers its elements so."""
    m = _hexahedra(g)
    slave = [*m.targets["Bot"], *_side((3, 2), 0, 0)]
    want = list(dict.fromkeys(
        int(n) for d, t in slave
        for n in gmsh.model.mesh.getNodes(d, t, includeBoundary=True)[0]))
    assert want != sorted(want)
    g.constraints.contact("Top", "Bot", slave_entities=slave, kn=1e6,
                          master_entities=m.targets["Top"])
    contact, = m.fem().elements.contacts
    assert list(contact.slave_nodes) == want


@pytest.mark.parametrize("lane", ("constraints", "bc", "contact",
                                  "contact_plane", "interface"))
def test_a_resolve_walks_the_partition_entities_once(g, lane, monkeypatch):
    """Not once per definition, and nothing is kept for the next resolve.
    There are other walks, for the maps of the parts."""
    m = _hexahedra(g)
    g.mesh.partitioning.partition(3)
    c = g.constraints
    walks = []
    real = TargetMesh._read_model
    monkeypatch.setattr(TargetMesh, "_read_model",
                        lambda self: walks.append(1) or real(self))
    m.fem()
    without = len(walks)
    counts = []
    for name, other in (("Top", "Bot"), ("Bot", "Top")):
        if lane == "bc":
            c.bc(pg=name)
        elif lane == "constraints":
            c.equal_dof(name, other)
        elif lane == "contact_plane":
            c.contact_plane(name, normal=(0., 0., 1.), point=(0., 0., 0.),
                            kn=1e6)
        elif lane == "contact":
            c.contact(name, other, kn=1e6)
        else:
            c.interface("Top", "Bot", slave_ndf=3, **LAWS)
        walks.clear()
        m.fem()
        counts.append(len(walks))
    assert counts[0] == counts[1] > without


# ---------------------------------------------------------------------
# Particular paths
# ---------------------------------------------------------------------

@pytest.mark.parametrize("spring", ("", "_spring"))
@pytest.mark.parametrize("way", NAMES)
def test_node_to_surface_declared_after_partition(g, way, spring):
    """The groups then hold partition entities too.  It keeps the model's."""
    m = _hexahedra(g)
    g.mesh.partitioning.partition(6)
    assert len(g.physical.entities("Top")) > 1
    SOLID_VERBS[f"node_to_surface{spring}"][0](m, way)
    defn, = g.constraints.constraint_defs
    assert (int(defn.master_label), defn.slave_label) == (
        m.targets["Ref"][0][1], str(m.targets["Top"][0][1]))
    assert _bound(m.fem())[0] >= m.nodes["Top"]


@pytest.mark.parametrize("partition", (None, _metis(6), _scattered(3)),
                         ids=("plain", "6", "scattered"))
def test_a_tied_contact_checks_its_master_on_the_model_surfaces(g, partition):
    """Its facets are oriented against the volume, which partition() empties:
    top and side span 90 degrees, and the skin of the block spans 180."""
    m = _hexahedra(g)
    if partition:
        partition(g)
    kw = {"formulation": "mortar", "tie": True, "eps_n": 1e6,
          "outward": (0., 0., 1.)}
    g.constraints.contact("Top", "Bot", master_entities=[
        *m.targets["Top"], *m.targets["X0"]], **kw)
    contact, = m.fem().elements.contacts
    assert _ints(contact.master_faces) == m.nodes["Top"] | m.nodes["X0"]
    g.constraints.clear()
    g.constraints.contact("Lo", "Bot", **kw)
    with pytest.raises(ValueError, match="master facet normals span more"):
        m.fem()


@pytest.mark.parametrize("n_parts", (0, 2))
def test_a_curve_from_a_msh_2_2_file_keeps_its_ends(g, tmp_path, n_parts):
    """That format does not say which points bound a curve."""
    m = _plates(g)
    with _mesh_options(MshFileVersion=2.2):
        _reload(g, tmp_path / "plates.msh", save_all=1)
    assert not gmsh.model.getBoundary(m.targets["Foot"])
    want = {k: _own_nodes(v) for k, v in m.targets.items()}
    assert len(want["Foot"]) == 6
    if n_parts:
        g.mesh.partitioning.partition(n_parts)
    g.constraints.bc(tag=m.targets["Foot"])
    assert _bound(m.fem())[0] == want["Foot"]
    g.constraints.clear()
    g.constraints.equal_dof("left", "right", master_entities=m.targets["M"],
                            slave_entities=m.targets["S"])
    assert _bound(m.fem()) == (want["S"], want["M"])


@pytest.mark.parametrize("n_parts", (0, 2))
def test_supports_and_links_on_an_stko_import(g, tmp_path, n_parts):
    """A node belongs to one entity only there, so curves lost their ends.
    The nodes are drawn in ``test_stko_translate_mesh.py``."""
    build_mesh(g, read_scd(_write_scd(tmp_path / "model.scd")))
    g.constraints.clear()
    if n_parts:
        g.mesh.partitioning.partition(n_parts)
    g.constraints.bc(pg="cond:1:base.edges")
    g.constraints.rigid_link("Master", "Beam|Col", master_point=(1, .5, 0))
    fem = g.mesh.queries.get_fem_data()
    assert {r.node_id for r in fem.nodes.sp} == {1, 2, 3}
    slaves, masters = _bound(fem)
    assert masters == {10} and slaves == {1, 2, 3, 7}


def _arch(g, other):
    """A curve built by hand: the ends and one node of its elements are on
    the curve *other*, to keep them out of a slave set."""
    g.model.geometry.add_rectangle(0, 0, 0, 1, 1)
    g.mesh.sizing.set_global_size(.5)
    g.mesh.generation.generate(dim=2)
    mesh, first = gmsh.model.mesh, int(max(gmsh.model.mesh.getNodes()[0])) + 1
    nodes = [first + i for i in range(7)]
    out, own = [0, 3, 6], [1, 2, 4, 5]
    for tag, some in ((other, out), (50, own)):
        gmsh.model.addDiscreteEntity(1, tag)
        mesh.addNodes(1, tag, [nodes[i] for i in some],
                      [x for i in some for x in (2., i / 6, 0.)])
    mesh.addElementsByType(
        50, 1, [], [n for pair in zip(nodes, nodes[1:]) for n in pair])
    mesh.addElementsByType(
        other, 1, [], [nodes[0], nodes[3], nodes[3], nodes[6]])
    return nodes, [nodes[i] for i in own]


@pytest.mark.parametrize("n_parts", (0, 2))
def test_nodes_left_out_of_a_slave_curve_stay_out(g, n_parts):
    """Only of a slave: a master takes all nodes of its elements."""
    nodes, own = _arch(g, other=40)
    collect = g.constraints._collect_node_set
    if n_parts:
        g.mesh.partitioning.partition(n_parts)
        with pytest.warns(UserWarning, match="so they are left out"):
            got = collect([(1, 50)], "Arch", TargetMesh())
    else:
        got = collect([(1, 50)], "Arch", TargetMesh())
    assert sorted(got) == own
    assert sorted(collect([(1, 50)], "Arch", TargetMesh(),
                          role="master")) == nodes


def _chain(g):
    """A curve built by hand inside a plate, whose ends the mesh records.
    The middle node of its elements is on another curve, which leaves it out
    of the slave set of a contact, and of nothing else.  ``Side`` is the edge
    of a second plate that faces it.  Returns all nodes and that set."""
    g.model.geometry.add_rectangle(0, 0, 0, 1, 1)
    below = g.model.geometry.add_rectangle(0, -1, 0, 1, .9)
    side, = _side((2, int(below)), 1, -.1)
    g.mesh.sizing.set_global_size(.5)
    g.mesh.generation.generate(dim=2)
    mesh, first = gmsh.model.mesh, int(max(gmsh.model.mesh.getNodes()[0])) + 1
    nodes = [first + i for i in range(7)]
    for dim, tag, some, ends in ((0, 40, [0], []), (0, 41, [6], []),
                                 (1, 42, [3], []), (1, 50, [1, 2, 4, 5], [40, 41])):
        gmsh.model.addDiscreteEntity(dim, tag, ends)
        mesh.addNodes(dim, tag, [nodes[i] for i in some],
                      [x for i in some for x in (.13 + .1 * i, .31, 0.)])
    for tag, node in ((40, nodes[0]), (41, nodes[6])):
        mesh.addElementsByType(tag, 15, [], [node])
    mesh.addElementsByType(
        50, 1, [], [n for pair in zip(nodes, nodes[1:]) for n in pair])
    mesh.addElementsByType(42, 1, [], [nodes[0], nodes[3], nodes[3], nodes[6]])
    g.physical.add_surface([1], name="Plate")
    g.physical.add_curve([side[1]], name="Side")
    g.physical.add_curve([50], name="Chain")
    return set(nodes), {n for n in nodes if n != nodes[3]}


#: verb -> declare(g), with the chain as the side that gives nodes.
CHAIN_VERBS = {
    "bc": lambda c, g: c.bc(pg="Chain"),
    "bc tag": lambda c, g: c.bc(tag=[(1, 50)]),
    "rigid_link": lambda c, g: c.rigid_link(
        "Side", "Chain", slave_entities=[(1, 50)]),
    "embedded": lambda c, g: c.embedded("Plate", "Chain"),
    "embed": lambda c, g: g.embed.embed("Plate", "Chain", k=1e6),
}
#: The slave side of these keeps such a node out.
CHAIN_CONTACTS = {
    "contact": lambda c, g: c.contact(
        "Side", "Chain", kn=1e6, outward="winding"),
    "contact_plane": lambda c, g: c.contact_plane(
        "Chain", normal=(0., 1.), point=(0., 0.), kn=1e6),
}


def _slaves_and_warnings(g, dim=2):
    """The slave nodes that were bound, and the warnings of left-out nodes."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        slaves = _bound(g.mesh.queries.get_fem_data(dim=dim))[0]
    return slaves, [text for text in (str(w.message) for w in caught)
                    if "so they are left out" in text]


@pytest.mark.parametrize("n_parts", (0, 1, 2))
@pytest.mark.parametrize("verb", (*CHAIN_VERBS, *CHAIN_CONTACTS))
def test_only_a_contact_slave_leaves_out_a_node_of_a_curve_with_ends(
        g, verb, n_parts):
    """The other verbs take all nodes of its elements, without a warning."""
    nodes, left = _chain(g)
    if n_parts:
        g.mesh.partitioning.partition(n_parts)
    {**CHAIN_VERBS, **CHAIN_CONTACTS}[verb](g.constraints, g)
    slaves, warned = _slaves_and_warnings(g)
    if verb in CHAIN_VERBS:
        assert slaves == nodes and not warned
        return
    assert slaves == left
    # Gmsh may have moved the node, so it says what it leaves out.
    assert len(warned) == bool(n_parts)
    assert all("of Curve 50 on another entity, so they are left out (1 in"
               in text for text in warned)


@pytest.mark.parametrize("n_parts", (0, 2))
def test_a_master_curve_with_ends_takes_all_its_nodes(g, n_parts):
    nodes, left = _chain(g)
    if n_parts:
        g.mesh.partitioning.partition(n_parts)
    collect, chain = g.constraints._collect_node_set, [(1, 50)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert set(collect(chain, "C", TargetMesh(), role="master")) == nodes
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        assert set(collect(chain, "C", TargetMesh())) == left


@pytest.mark.parametrize("partition", (_metis(2), _metis(7), _scattered(3)),
                         ids=("2", "7", "scattered"))
@pytest.mark.parametrize("build", (_hexahedra, _embedded, _plates),
                         ids=("hexahedra", "embedded", "plates"))
def test_no_node_of_a_generated_curve_looks_left_out(g, build, partition):
    """partition() moves nodes, but none off a curve of the geometry, while
    nothing else has changed the mesh since it was generated."""
    build(g)
    curves = gmsh.model.getEntities(1)
    want = [_own_nodes([c]) for c in curves]
    partition(g)
    mesh = TargetMesh()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for own_curves in (False, True):
            assert [set(mesh.nodes([c], "Curve", own_curves=own_curves))
                    for c in curves] == want


# ---------------------------------------------------------------------
# Meshes changed by remove_duplicate_nodes() and crack()
# ---------------------------------------------------------------------

def _merged_plates(g):
    """The shared corners are on points of the left plate only, so the mesh
    has no node on an end of ``Foot``, an edge of the right plate."""
    m = _plates(g)
    g.mesh.editing.remove_duplicate_nodes()
    return {"Foot": _side((2, 2), 1, 0), "Side": m.targets["S"],
                    "Host": [(2, 2)], "Away": _side((2, 1), 0, 0)}


def _merged_solids(g):
    """``Foot`` is the face of the upper block that it now shares."""
    m = _hexahedra(g)
    g.mesh.editing.remove_duplicate_nodes()
    return {"Foot": m.targets["Bot"], "Side": _side((3, 2), 0, 0),
                    "Host": [(3, 2)], "Away": _side((3, 2), 2, 2)}


def _cut(g, solid, tool, away):
    """Open a crack at height 1 from x = 0.  ``Foot`` is the side above it,
    ``Side`` the one below it and ``Away`` the side with centre *away*."""
    dim = solid[0]
    g.model.boolean.fragment([solid], [tool], dim=dim)
    at = {dt: _centre(*dt) for dt in gmsh.model.getEntities(dim - 1)}
    lip, = (dt for dt, x in at.items() if abs(x[0] - .5) + abs(
        x[dim - 1] - 1) < 1e-6)
    ends = gmsh.model.getBoundary([lip], oriented=False)
    # all of the lip's boundary opens but the tip at x = 1
    mouth = [t for d, t in ends if gmsh.model.getBoundingBox(d, t)[0] < .9]
    g.physical.add(dim - 1, [lip[1]], name="Crack")
    g.physical.add(dim - 2, mouth, name="Mouth")
    g.mesh.sizing.set_global_size(.25)
    g.mesh.generation.generate(dim=dim)
    g.mesh.editing.crack("Crack", dim=dim - 1, open_boundary="Mouth")
    side = {x[dim - 1] > 1: dt for dt, x in at.items() if abs(x[0]) < 1e-6}
    far, = (dt for dt, x in at.items() if np.allclose(x, away))
    return {"Foot": [side[True]], "Side": [side[False]], "Away": [far],
            "Host": gmsh.model.getEntities(dim)}


def _cracked_plate(g):
    add = g.model.geometry
    plate = add.add_rectangle(0, 0, 0, 2, 2)
    line = add.add_line(add.add_point(0, 1, 0), add.add_point(1, 1, 0))
    return _cut(g, (2, plate), (1, line), (2, 1, 0))


def _cracked_solid(g):
    add = g.model.geometry
    box, sheet = add.add_box(0, 0, 0, 2, 1, 2), add.add_rectangle(0, 0, 1, 1, 1)
    return _cut(g, (3, box), (2, sheet), (2, .5, 1))


CHANGED = pytest.mark.parametrize(
    "build", (_merged_plates, _merged_solids, _cracked_plate, _cracked_solid),
    ids=("merged plates", "merged solids", "cracked plate", "cracked solid"))
CHANGED_PARTITIONS = pytest.mark.parametrize(
    "partition", (None, _metis(1), _metis(2), _scattered(3)),
    ids=("plain", "1", "2", "scattered"))


def _changed(g, build, partition):
    """``(dim, targets, the nodes of their elements)`` after *partition*."""
    targets = build(g)
    dim = targets["Host"][0][0]
    for name in ("Foot", "Side", "Away"):
        g.physical.add(dim - 1, [t for _, t in targets[name]], name=f"c{name}")
    g.physical.add(dim, [t for _, t in targets["Host"]], name="cHost")
    nodes = {k: _own_nodes(v) for k, v in targets.items()}
    if partition:
        partition(g)
    return dim, targets, nodes


@CHANGED_PARTITIONS
@CHANGED
def test_every_entity_of_a_changed_mesh_gives_the_nodes_of_its_elements(
        g, build, partition):
    """And no others: beside a crack, none of the other lip."""
    build(g)
    entities = [e for e in gmsh.model.getEntities()
                if gmsh.model.mesh.getElementTypes(*e).size]
    want = {e: _own_nodes([e]) for e in entities}
    asked = {e: {int(n) for n in gmsh.model.mesh.getNodes(
        *e, includeBoundary=True)[0]} for e in entities}
    assert asked != want  # Gmsh alone gives others
    if partition:
        partition(g)
    mesh = TargetMesh()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for nodes in (mesh.nodes, lambda dts, what: (
                g.constraints._collect_node_set(
                    dts, what, mesh, role="master"))):
            assert {e: _ints(nodes([e], "T")) for e in entities} == want


#: verb -> declare(c, g, targets), with ``Foot`` as the side that gives nodes.
#: ``embedded`` drops the nodes that its host shares: see the chain above.
CHANGED_VERBS = {
    "bc": lambda c, g, t: c.bc(pg="cFoot"),
    "bc tag": lambda c, g, t: c.bc(tag=t["Foot"]),
    "rigid_link": lambda c, g, t: c.rigid_link("cAway", "cFoot"),
    "rigid_link tag": lambda c, g, t: c.rigid_link(
        "cAway", "cSide", slave_entities=t["Foot"]),
    "embed": lambda c, g, t: g.embed.embed("cHost", "cFoot", k=1e6),
}


@CHANGED_PARTITIONS
@pytest.mark.parametrize("verb", CHANGED_VERBS)
@CHANGED
def test_a_verb_on_a_changed_mesh_binds_the_nodes_of_the_elements(
        g, build, verb, partition):
    dim, targets, nodes = _changed(g, build, partition)
    CHANGED_VERBS[verb](g.constraints, g, targets)
    slaves, warned = _slaves_and_warnings(g, dim)
    assert slaves == nodes["Foot"] and not warned


@CHANGED
def test_a_changed_mesh_keeps_the_order_of_gmsh(g, build):
    """Then come the nodes that Gmsh leaves out."""
    foot = build(g)["Foot"]
    own = _own_nodes(foot)
    asked = [int(n) for n in gmsh.model.mesh.getNodes(
        *foot[0], includeBoundary=True)[0] if n in own]
    got = TargetMesh().nodes(foot, "Foot").tolist()
    assert got[:len(asked)] == asked
    assert len(got) == len(own) and set(got) == own


@CHANGED_PARTITIONS
@CHANGED
def test_a_contact_slave_on_a_changed_mesh(g, build, partition):
    """A face gives the nodes of its elements.  A curve leaves out the one
    that Gmsh puts on another entity, and never takes one of the other lip."""
    dim, targets, nodes = _changed(g, build, partition)
    normal = (0., 1., 0.)[:dim] if dim == 2 else (0., 0., 1.)
    g.constraints.contact_plane("cFoot", normal=normal, point=(0.,) * dim,
                                kn=1e6)
    slaves, warned = _slaves_and_warnings(g, dim)
    left = nodes["Foot"] - slaves
    assert slaves <= nodes["Foot"]
    if dim == 3:
        assert not left and not warned
    elif build is _cracked_plate and partition:
        # partition() moved the node of the crack onto the curve
        assert not left and not warned
    else:
        assert len(left) == 1 and len(warned) == bool(partition)


def test_a_slave_curve_without_own_nodes_gives_those_of_its_elements(g):
    nodes, _ = _arch(g, other=40)
    gmsh.model.addDiscreteEntity(1, 60)
    gmsh.model.mesh.addElementsByType(60, 1, [], nodes[2:4])
    assert sorted(g.constraints._collect_node_set(
        [(1, 60)], "Chain", TargetMesh())) == nodes[2:4]


# ---------------------------------------------------------------------
# Solved in OpenSees
# ---------------------------------------------------------------------

def _solve(g, m):
    """Two blocks joined by equal_dof, the base held, the top pushed.

    Returns ``(displacement per node, the joint's pairs)``.
    """
    ops = pytest.importorskip("openseespy.opensees")
    g.constraints.clear()
    g.constraints.bc(pg="Base")
    g.constraints.equal_dof("Top", "Bot")
    fem = m.fem()
    xyz = dict(zip(np.asarray(fem.nodes.ids).tolist(), fem.nodes.coords))
    bricks = [(int(i), [int(n) for n in conn])
              for pg in ("Lo", "Up")
              for group in fem.elements.select(pg=pg).groups()
              for i, conn in zip(group.ids, group.connectivity)]
    pairs = [(r.master_node, r.slave_node) for r in _flat(fem.nodes.constraints)]
    nodes = {n for _, conn in bricks for n in conn}
    ops.wipe()
    try:
        ops.model("basic", "-ndm", 3, "-ndf", 3)
        for n in sorted(nodes):
            ops.node(n, *map(float, xyz[n]))
        ops.nDMaterial("ElasticIsotropic", 1, 1000., .2)
        for i, conn in bricks:
            ops.element("stdBrick", i, *conn, 1)
        for n in sorted({r.node_id for r in fem.nodes.sp}):
            ops.fix(n, 1, 1, 1)
        for master, slave in pairs:
            ops.equalDOF(master, slave, 1, 2, 3)
        top = [n for n in nodes if xyz[n][2] > 2 - 1e-6]
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        for n in top:
            ops.load(n, 10 / len(top), 0., 10 / len(top))
        ops.constraints("Transformation")
        ops.numberer("RCM")
        ops.system("UmfPack")
        ops.algorithm("Linear")
        ops.integrator("LoadControl", 1.)
        ops.analysis("Static")
        assert ops.analyze(1) == 0
        return {n: np.array(ops.nodeDisp(n)) for n in nodes}, pairs
    finally:
        ops.wipe()


@pytest.mark.live
@pytest.mark.parametrize("partition", (_metis(6), _metis(16), _scattered(3)),
                         ids=("6", "16", "scattered"))
def test_a_partitioned_model_moves_as_the_plain_one(g, partition):
    m = _hexahedra(g)
    want, joint = _solve(g, m)
    assert len(joint) == 16
    assert max(u[0] for u in want.values()) > .01
    partition(g)
    got, pairs = _solve(g, m)
    assert sorted(pairs) == sorted(joint)
    assert got.keys() == want.keys()
    for n, u in want.items():
        np.testing.assert_allclose(got[n], u, rtol=0, atol=1e-10)
