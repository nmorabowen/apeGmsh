"""
LoadsComposite -- Define and resolve loads.

Two-stage pipeline mirroring :class:`ConstraintsComposite`:

1. **Define** (pre-mesh): factory methods (``point``, ``line``,
   ``surface``, ``gravity``, ``body``) store :class:`LoadDef` objects.
   ``with g.loads.case(name):`` groups loads under a named load case.
2. **Resolve** (post-mesh): :meth:`resolve` delegates to
   :class:`LoadResolver` (in ``solvers/Loads.py``) with caller-provided
   node/face maps.  Auto-called by ``Mesh.get_fem_data()``.

Targets accept any of:
    * a list of ``(dim, tag)`` tuples
    * a part label (``g.parts.instances[label]``)
    * a physical group name (``g.physical``)
    * a mesh selection name (``g.mesh_selection``)
"""
from __future__ import annotations

import weakref
from contextlib import contextmanager
from typing import TYPE_CHECKING, Iterator, NamedTuple, TypeVar

import numpy as np

if TYPE_CHECKING:
    from apeGmsh._core import apeGmsh as _ApeGmshSession
    from ._parts_registry import Instance

from apeGmsh._kernel.defs.loads import (
    BodyLoadDef,
    FaceLoadDef,
    GravityLoadDef,
    LineLoadDef,
    LoadDef,
    PointClosestLoadDef,
    PointLoadDef,
    SurfaceLoadDef,
)
from apeGmsh._kernel.resolvers._load_resolver import (
    LineElement,
    LoadResolver,
    _direction_vec,
    line_end_values,
)
from apeGmsh._kernel.record_sets import NodalLoadSet as LoadSet
from apeGmsh._kernel.records._loads import LoadRecord

from ._declarations import _DeclarationsMixin
from ._target_mesh import TargetMesh


# (LoadDefType, reduction, target_form) -> method name on LoadsComposite
_DISPATCH: dict[type, dict[tuple[str, str], str]] = {
    PointLoadDef: {
        ("tributary",  "nodal"):   "_resolve_point",
        ("consistent", "nodal"):   "_resolve_point",
    },
    PointClosestLoadDef: {
        ("tributary",  "nodal"):   "_resolve_point_closest",
        ("consistent", "nodal"):   "_resolve_point_closest",
    },
    LineLoadDef: {
        ("tributary",  "nodal"):   "_resolve_line_tributary",
        ("consistent", "nodal"):   "_resolve_line_consistent",
        ("tributary",  "element"): "_resolve_line_element",
        ("consistent", "element"): "_resolve_line_element",
    },
    SurfaceLoadDef: {
        ("tributary",  "nodal"):   "_resolve_surface_tributary",
        ("consistent", "nodal"):   "_resolve_surface_consistent",
        ("tributary",  "element"): "_resolve_surface_element",
        ("consistent", "element"): "_resolve_surface_element",
    },
    GravityLoadDef: {
        ("tributary",  "nodal"):   "_resolve_gravity_tributary",
        ("consistent", "nodal"):   "_resolve_gravity_consistent",
        ("tributary",  "element"): "_resolve_gravity_element",
        ("consistent", "element"): "_resolve_gravity_element",
    },
    BodyLoadDef: {
        ("tributary",  "nodal"):   "_resolve_body_tributary",
        ("consistent", "nodal"):   "_resolve_body_consistent",
        ("tributary",  "element"): "_resolve_body_element",
        ("consistent", "element"): "_resolve_body_element",
    },
    FaceLoadDef: {
        ("tributary",  "nodal"):   "_resolve_face_load",
    },
}

_LoadT = TypeVar("_LoadT", bound=LoadDef)
_Pressed = dict[
    int, tuple["weakref.ref[LoadDef]", np.ndarray, np.ndarray, np.ndarray]]


class PressureDirectionWarning(UserWarning):
    """The mesh does not say clearly which way a surface pressure pushes.

    One per :meth:`g.loads.surface.pressure <_SurfaceLoads.pressure>` in
    nodal form whose target has a face with a solid on both sides, has
    faces with a solid behind them and others without, or has neighbouring
    faces that are pushed from opposite sides.  The load is applied all the
    same.

    Also one per pressure that ``g.end()`` or ``g.save()`` writes with the
    opposite direction to the one in the last FEMData you extracted: the
    file holds the whole meshed model, solids included.

    Once the direction is checked, silence it with
    ``warnings.filterwarnings("ignore", category=PressureDirectionWarning)``.
    """


def entities_of_part(
    part: "Instance", mesh: TargetMesh, present: set[tuple[int, int]],
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """The entities of *part* that are in the model: its own, and foreign ones.

    A boolean updates the entities it takes, not those that bound them, so a
    part can hold tags that are no longer in the model.  ``partition()`` can
    give such a tag to an entity of its own, somewhere else: a foreign one.
    The boolean itself can give it to another model entity, and that one
    passes here.

    A part registered after ``partition()`` does hold partition entities, and
    lacks nothing.  Two kinds are known.  One has model entities and all that
    was cut from them, as a physical group does; the model entities say it
    all.  The other has partition entities only.  In both the bounding box is
    the one stored when the part was registered, to the last digit.  With a
    partition entity in place of a replaced one it is not: Open CASCADE adds
    1e-7 on every side (with ``Geometry.OCCBoundsUseStl`` off, the default),
    and the box of a partition entity is that of its mesh nodes.  Being inside
    the stored box is not enough: a partition entity can be a piece of what
    replaced the entity.  Anything else is foreign.

    Two cases pass, and only a note made at registration could tell.  In the
    first kind the replaced entities were inside the box of those that are
    left, and all the pieces of these now have tags of the replaced ones.  In
    the second kind a later ``partition()`` gave the tags to other pieces with
    the same box.

    *present* is every entity of the model, ``gmsh.model.getEntities()``.
    """
    import gmsh
    from apeGmsh.mesh._fem_extract import _source_entity
    from ._parts_registry import PartsRegistry
    held = [(int(d), int(t)) for d in sorted(part.entities, reverse=True)
            for t in part.entities[d]]
    found = [e for e in held if e in present]
    if not gmsh.model.getNumberOfPartitions():
        return found, []
    # -1 for a cut between partitions: it is not a piece of the model
    source = {(d, t): _source_entity(d, t) for d, t in found}
    model = [e for e in found if source[e] == e[1]]
    cut = [e for e in found if source[e] != e[1]]
    if not cut:
        return model, []
    if len(found) == len(held) \
            and part.bbox == PartsRegistry._compute_bbox(found):
        pieces = [e for e in cut if source[e] != -1]
        # no entity has dimension 4: this asks for no elements
        if model and set(mesh.entities(model, "", dim=4)) == {
                *model, *pieces}:
            return model, []
        if not model and pieces == cut:
            return cut, []
    return model, cut


class _Line(NamedTuple):
    """A curve as its mesh elements, from its first point to its last one."""
    tag: int
    #: element -> its length, and whether it is oriented along the line
    elements: dict[int, tuple[float, bool]]
    first: int
    last: int
    #: node -> its coordinates
    nodes: dict[int, np.ndarray]


def _path(ends: list[tuple[int, int]]) -> list[tuple[int, bool]] | None:
    """The one path that the edges *ends*, pairs of nodes, make.

    ``(index, whether it is walked from its first node)`` of each edge in
    turn.  A closed path begins at the first node of the first edge.
    ``None`` if there is a branch, or more than one path.
    """
    at: dict[int, list[int]] = {}
    for i, pair in enumerate(ends):
        for n in pair:
            at.setdefault(n, []).append(i)
    tips = [n for n, edges in at.items() if len(edges) == 1]
    if any(len(edges) > 2 for edges in at.values()) or len(tips) > 2:
        return None
    node = tips[0] if tips else ends[0][0]
    path: list[tuple[int, bool]] = []
    used: set[int] = set()
    while (i := next((i for i in at[node] if i not in used), None)) is not None:
        used.add(i)
        forward = ends[i][0] == node
        path.append((i, forward))
        node = ends[i][1] if forward else ends[i][0]
    return path if len(path) == len(ends) else None


def _reversed(path: list[tuple[int, bool]]) -> list[tuple[int, bool]]:
    return [(i, not forward) for i, forward in reversed(path)]


def _places(points: list[np.ndarray], tol: float) -> list[int]:
    """A number for the place of each point, the same within *tol*."""
    cells: dict[tuple[int, ...], list[int]] = {}
    place: list[int] = []
    steps = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1)
             for k in (-1, 0, 1)]
    for n, p in enumerate(points):
        cell = [int(c) for c in np.floor(p / tol)]
        near = (m for step in steps for m in cells.get(
            tuple(c + d for c, d in zip(cell, step)), ())
            if np.linalg.norm(points[m] - p) <= tol)
        place.append(place[found] if (found := next(near, None)) is not None
                     else n)
        cells.setdefault(tuple(cell), []).append(n)
    return place


def _tolerance(points: list[np.ndarray]) -> float:
    """How near two points of a target are at the same place."""
    return 1e-6 * (float(np.linalg.norm(np.ptp(points, axis=0))) or 1.0)


def _xyz(p: np.ndarray) -> str:
    return "(" + ", ".join(f"{c:.9g}" for c in p) + ")"


def _line_of(curve: int, edges: list[tuple], what: str) -> _Line:
    """*curve* of the model, whose mesh elements are *edges*.

    ``(element, _, first node, last node, their two coordinates, _)`` each.
    Neither their order nor their orientation has to be that of the curve.
    """
    nodes = {n: p for e in edges for n, p in ((e[2], e[4]), (e[3], e[5]))}
    path = _path([(e[2], e[3]) for e in edges])
    if path is None:
        # crack() and a mesh from a file can give each element its own nodes
        points = list(nodes.values())
        place = dict(zip(nodes, _places(points, _tolerance(points))))
        path = _path([(place[e[2]], place[e[3]]) for e in edges])
    if path is None:
        raise ValueError(
            f"{what}: the mesh elements of curve {curve} are not one path, so "
            f"a partial span or a ramp cannot be measured along it.")
    path = _from_first_point(curve, path, edges, what)
    (i, fwd), (j, fwd_j) = path[0], path[-1]
    return _Line(
        curve,
        {edges[k][0]: (float(np.linalg.norm(edges[k][5] - edges[k][4])), f)
         for k, f in path},
        edges[i][2 if fwd else 3], edges[j][3 if fwd_j else 2], nodes)


def _from_first_point(
    curve: int, path: list[tuple[int, bool]], edges: list[tuple], what: str,
) -> list[tuple[int, bool]]:
    """*path* from the first point of *curve* to its last one.

    The geometry says which end is the first.  Without it (a ``.msh`` file of
    version 2.2, a mesh that was moved) the orientation of the elements does,
    if they agree.
    """
    import gmsh

    begins = [edges[i][4 if forward else 5] for i, forward in path]
    end = edges[path[-1][0]][5 if path[-1][1] else 4]
    tips = [np.array(gmsh.model.getValue(0, t, []))
            for _, t in gmsh.model.getBoundary(
                [(1, curve)], combined=False, oriented=False)]
    tol = _tolerance([*begins, end])
    near = 1e3 * tol

    if np.linalg.norm(begins[0] - end) <= tol:
        off = [float(np.linalg.norm(p - tips[0])) for p in begins] \
            if tips else [np.inf]
        if min(off) > near:
            raise ValueError(
                f"{what}: curve {curve} is closed and the model does not say "
                f"where it begins, so a partial span or a ramp cannot be "
                f"measured along it. Split it into open curves.")
        first = off.index(min(off))
        path = path[first:] + path[:first]
        if not gmsh.model.getType(1, curve).startswith("Discrete"):
            after, before = (
                float(gmsh.model.getParametrization(1, curve, p)[0])
                for p in (begins[(first + 1) % len(path)], begins[first - 1]))
            if after != before:
                return path if after < before else _reversed(path)
    elif len(tips) == 2:
        as_is, turned = (
            float(max(np.linalg.norm(begins[0] - p), np.linalg.norm(end - q)))
            for p, q in (tips, tips[::-1]))
        if min(as_is, turned) <= near:
            return path if as_is < turned else _reversed(path)
    forward = {step[1] for step in path}
    if len(forward) > 1:
        raise ValueError(
            f"{what}: the model does not say which end of curve {curve} is "
            f"the first, and its mesh elements do not agree on it, so a "
            f"partial span or a ramp cannot be measured along it.")
    return path if forward == {True} else _reversed(path)


def _meetings(lines: list[_Line]) -> list[tuple[np.ndarray, list[tuple[int, int]]]]:
    """Where two or more *lines* touch: the point, and ``(line, how)`` each.

    *how* is 0 if the line begins there, 1 if it ends there and 2 if it goes
    through.  Lines touch if they share a mesh node, or if ends of them are
    at the same place.
    """
    ends = [(k, how, n) for k, line in enumerate(lines)
            for how, n in enumerate((line.first, line.last))]
    points = [lines[k].nodes[n] for k, _, n in ends]
    tol = _tolerance([p for line in lines for p in line.nodes.values()])
    met: dict[object, tuple[np.ndarray, list[tuple[int, int]]]] = {}
    place_of: dict[int, object] = {}
    for (k, how, n), place, p in zip(ends, _places(points, tol), points):
        key = place_of.setdefault(n, ("place", place))
        met.setdefault(key, (p, []))[1].append((k, how))
    for k, line in enumerate(lines):
        for n, p in line.nodes.items():
            if n not in (line.first, line.last):
                met.setdefault(place_of.get(n, ("node", n)), (p, []))[
                    1].append((k, 2))
    return [(p, who) for p, who in met.values()
            if len({k for k, _ in who}) > 1]


def _chains(lines: list[_Line], along: str | None, what: str) -> list[list[_Line]]:
    """The lines to measure, each as the curves it is made of, in order."""
    if along == "each":
        return [[line] for line in lines]
    each = ("along='each' to measure every line on its own, from its first "
            "point to its last one")
    follows: dict[int, int] = {}
    for p, who in _meetings(lines):
        tags = sorted({lines[k].tag for k, _ in who})
        if along is None:
            raise ValueError(
                f"{what}: lines {tags} touch at {_xyz(p)}, so it is not clear "
                f"what a partial span or a ramp is measured along. Give "
                f"g.loads.line() {each}, or along='chain' to measure lines "
                f"that touch as one line.")
        hows = sorted(how for _, how in who)
        if len(who) > 2 or 2 in hows:
            raise ValueError(
                f"{what}: along='chain' needs one path, and lines {tags} "
                f"branch or cross at {_xyz(p)}. Give each path a load of its "
                f"own, or use {each}.")
        if hows != [0, 1]:
            raise ValueError(
                f"{what}: along='chain' needs lines that all run in the same "
                f"direction, and lines {tags} both "
                f"{'end' if hows[0] else 'begin'} at {_xyz(p)}. Draw one of "
                f"them from its other end, give each a load of its own, or "
                f"use {each}.")
        (before, _), (after, _) = sorted(who, key=lambda w: -w[1])
        follows[before] = after
    chains = []
    left = dict.fromkeys(range(len(lines)))
    later = set(follows.values())
    for k in [k for k in left if k not in later]:
        chain = []
        at: int | None = k
        while at is not None:
            del left[at]
            chain.append(lines[at])
            at = follows.get(at)
        chains.append(chain)
    if left:
        tags = sorted(lines[k].tag for k in left)
        raise ValueError(
            f"{what}: along='chain' needs a first point, and lines {tags} "
            f"close a loop. Give the load to fewer of them, or use {each}.")
    return chains


class LoadsComposite(_DeclarationsMixin):
    """Loads composite — define + resolve loads.

    Surface (dimension-indexed, ADR 0050)
    -------------------------------------
    Load verbs are grouped by the dimension of their target. Single-verb
    dimensions are plain callables; multi-verb dimensions are namespaces::

        g.loads.point.force / .moment / .force_closest / .moment_closest
        g.loads.line(...)                                  # distributed q
        g.loads.surface.pressure / .traction / .force_resultant_center_mass
        g.loads.volume(...)                               # body force
        g.loads.gravity(...)                              # self-weight

    Target resolution
    -----------------
    Every load verb accepts a flexible positional ``target`` argument
    plus three explicit keyword overrides::

        g.loads.point.force("my_pt",     force=(0, 0, -1))   # auto
        g.loads.point.force(pg="my_pg",  force=(0, 0, -1))   # force PG
        g.loads.point.force(label="top", force=(0, 0, -1))   # force label
        g.loads.point.force(tag=[(0, 7)], force=(0, 0, -1))  # raw DimTag

    When the caller passes ``target=...`` (the auto path),
    :meth:`_resolve_target` tries each of these in order until one
    matches:

    ===  ========================  =============================
    #    Source                    Provided by
    ===  ========================  =============================
    1    raw ``list[(dim, tag)]``  the caller
    2    mesh selection name       ``g.mesh_selection``
    3    label (Tier 1, prefixed)  ``_label:`` physical groups
    4    physical group (Tier 2)   user-authored PGs
    5    part label                ``g.parts._instances``
    ===  ========================  =============================

    The first match wins. If two namespaces share a name (e.g. a label
    and a PG both called ``"top"``), label wins because it is checked
    first. To bypass auto resolution and pin a specific source use the
    keyword form: ``pg=`` skips straight to step 4, ``label=`` to step
    3, ``tag=`` to step 1.

    Line, surface and body loads, and any normal magnitude, do not read
    mesh selections, neither node sets nor element sets: a target that
    matches at step 2 raises a ``ValueError``.  Point loads, and face
    resultants without a normal magnitude, accept one.

    A ``KeyError`` is raised if auto resolution exhausts all five
    sources without finding the name.

    The nodes and elements of the target are those of its own elements,
    also on a partitioned mesh.  A target that has none raises a
    ``ValueError`` at resolution.  If only some of its entities have no
    elements, a load that integrates over elements raises and names them; one
    that needs only nodes warns (``TargetWithoutElementsWarning``), and
    raises on a partitioned mesh.

    Load cases
    ----------
    All load definitions inherit the ``pattern`` field of the active
    :meth:`case` context (default ``"default"``). A *case* is a grouping
    label only — it carries no time series and no stage. The OpenSees
    ``timeSeries`` / ``pattern`` is chosen later, on the apeSees bridge
    (ADR 0051: case on the geometry, pattern on the bridge).
    """

    _DECLARATION_STORES = {"load_defs": tuple(_DISPATCH)}

    #: The lookup of the resolve that is running, ``None`` outside one.
    _target_mesh: TargetMesh | None = None

    def __init__(self, parent: "_ApeGmshSession") -> None:
        self._parent = parent
        self.load_defs: list[LoadDef] = []
        # What each resolved pressure was told about its direction
        # (``None``: nothing), so that the same text is not repeated.
        self._direction_said: list[
            tuple[weakref.ref[LoadDef], str | None]] = []
        # Which way each pressure pushes on each face, by ``id`` of its
        # definition: the definition, the corner nodes (n, 4), in one (n, 6)
        # array the centres and the directions of a positive magnitude, and
        # the factor (3,) of the magnitude at that time.  In turn: of the
        # resolve that is running, of the last one while nobody has claimed
        # it, of the full model that a save writes, and of the last
        # extraction of the user that resolved it.  The references are weak,
        # so that a definition that was replaced does not keep its arrays.
        self._noted: _Pressed = {}
        self._pressed: _Pressed = {}
        self._pressed_full: _Pressed = {}
        self._pressed_by_user: _Pressed = {}
        self.load_records: list[LoadRecord] = []
        self._active_case: str = "default"
        # Dimension-indexed verb namespaces (ADR 0050).
        self.point = _PointLoads(self)
        self.surface = _SurfaceLoads(self)

    # ------------------------------------------------------------------
    # Load-case grouping
    # ------------------------------------------------------------------

    @contextmanager
    def case(self, name: str) -> Iterator[None]:
        """Group subsequent load definitions under a named load case.

        A *case* is a grouping label only (no time series, no stage). The
        OpenSees ``timeSeries`` / ``pattern`` is chosen on the apeSees
        bridge when the case is imported (ADR 0051).

        Example
        -------
        ::

            with g.loads.case("dead"):
                g.loads.gravity("concrete", g=(0, 0, -9.81), density=2400)
                g.loads.line("beams", magnitude=-2e3, direction="z")

            with g.loads.case("live"):
                g.loads.surface.pressure("slabs", magnitude=3e3)
        """
        prev = self._active_case
        self._active_case = name
        try:
            yield
        finally:
            self._active_case = prev

    # ------------------------------------------------------------------
    # Factory methods
    # ------------------------------------------------------------------

    def _point_closest_def(self, xyz, *, force_xyz=None, moment_xyz=None,
                           within=None, pg=None, label=None, tag=None,
                           tol=None, name=None) -> PointClosestLoadDef:
        """Build a coordinate-snapped concentrated-load def.

        Shared by ``g.loads.point.force_closest`` and
        ``.moment_closest``.  The snap happens at :meth:`resolve`, and
        the snap distance is recorded back on the def.
        """
        if force_xyz is None and moment_xyz is None:
            raise ValueError(
                "point.force_closest()/moment_closest() requires a "
                "force or moment vector.")
        w_t, w_src = (None, "auto")
        if any(v is not None for v in (within, pg, label, tag)):
            w_t, w_src = self._coalesce_target(within, pg=pg, label=label, tag=tag)
        xyz_t = tuple(float(c) for c in xyz)
        return self._add_def(PointClosestLoadDef(
            target=xyz_t, target_source="closest_xyz",
            pattern=self._active_case, name=name,
            force_xyz=force_xyz, moment_xyz=moment_xyz,
            xyz_request=xyz_t, within=w_t, within_source=w_src, tol=tol,
        ))

    def line(self, target=None, *, pg=None, label=None, tag=None,
             magnitude=None, direction=(0., 0., -1.),
             q_xyz=None, normal=False, away_from=None,
             span=(0.0, 1.0), along=None,
             reduction="tributary", target_form="nodal",
             basis="lagrange", name=None) -> LineLoadDef:
        """Distributed load (force per unit length) along the curve(s)
        of *target*.

        Three ways to specify the load vector:

        * ``magnitude`` + ``direction``: scalar magnitude along a
          fixed unit vector (or axis name ``"x"``/``"y"``/``"z"``).
        * ``q_xyz``: explicit ``(qx, qy, qz)`` force-per-length
          vector.
        * ``normal=True`` + ``away_from``: edge-by-edge in-plane
          pressure. The pressure direction is the edge normal lying
          in the plane of the loaded curves (any plane — XY, XZ, YZ,
          or arbitrary; the plane is fitted from the curve geometry),
          sign-flipped per edge so it points away from ``away_from``
          (a reference point representing the *source* of the load —
          e.g. the centre of an arched cavity loaded by internal
          pressure). Positive ``magnitude`` then pushes into the
          structure.

        For ``normal=True`` without ``away_from``, apeGmsh consults
        the parent surface's Gmsh-oriented normal + boundary loop to
        decide which side is "into the structure" (also plane-
        general). If the curve has no adjacent surface, or bounds
        more than one, the resolver raises ``ValueError`` —
        disambiguate by passing ``away_from``, or fall back to
        ``direction``/``q_xyz``. If the loaded curves are collinear
        or non-planar the in-plane normal is undefined and the
        resolver raises ``ValueError``.

        Reduction and emission form
        ---------------------------
        * ``reduction="tributary"`` (default): split each edge's
          length-weighted load equally between its two end nodes.
          Emits :class:`NodalLoadRecord` on ``fem.nodes.loads``.
        * ``reduction="consistent"``: shape-function integration
          (line2 / line3) — equivalent to the FEM consistent load
          vector. Required for higher-order elements where simple
          tributary lumping is wrong.
        * ``target_form="element"``: skip nodal lumping entirely
          and emit one ``ElementLoadRecord`` per beam element with
          ``load_type="beamUniform"`` — the solver's element
          formulation handles the integration.

        Parameters
        ----------
        target : str or list of (dim, tag), optional
            Curve(s) to load.
        pg, label, tag :
            Explicit-source overrides. See class docstring.
        magnitude : float, 2-tuple of float, or callable, optional
            Scalar force per unit length (or ``(q_start, q_end)`` for
            a trapezoidal element-form load: the values at the two ends
            of ``span``, measured along the line). Required if ``q_xyz``
            is ``None``. Required when ``normal=True``.

            May also be a **callable** ``q(xyz) -> float`` that
            receives the ``(x, y, z)`` coordinate as a length-3
            array and returns the local force-per-length — for a
            spatially varying load such as a depth-dependent ground
            / convergence pressure, e.g.
            ``magnitude=lambda p: gamma * (z_top - p[2])``. Works
            with ``normal=True`` and with ``direction=``, in every
            ``target_form``; mutually exclusive with ``q_xyz``.

            Accuracy of the varying field depends on ``reduction``:

            * ``reduction="consistent"`` — the field is integrated
              against the shape functions at the element **Gauss
              points** (:func:`integrate_edge_scaled`), i.e. the
              exact consistent load vector to quadrature order. No
              over/undershoot of the resultant; mesh-converged even
              on a coarse mesh.
            * ``reduction="tributary"`` (default) — sampled once at
              each edge **midpoint** and lumped (the tributary model
              is itself a lumping approximation). This is the
              midpoint rule: ``O(h^2)`` and exact for a linear field
              on straight edges, but it can over/undershoot the true
              ∫q on curved edges or steep gradients — pass
              ``reduction="consistent"`` or refine the mesh.
        direction : tuple or {"x", "y", "z"}, default ``(0, 0, -1)``
            Unit direction for ``magnitude``. Ignored when
            ``q_xyz`` or ``normal=True`` is given.
        q_xyz : (qx, qy, qz) or ((qx1, qy1, qz1), (qx2, qy2, qz2)), optional
            Explicit force-per-length vector — overrides
            ``magnitude`` × ``direction``. Two vectors are the values
            at the two ends of ``span``, along the line.
        normal : bool, default False
            If ``True``, treat the load as a pressure normal to each
            edge, acting in the plane of the loaded curves (fitted
            from the curve geometry — any plane, not just XY). With
            ``target_form="element"`` each element gets the load along
            its own normal, and two magnitudes give its size.
        away_from : (x, y, z), optional
            Reference point for ``normal=True`` direction
            disambiguation.
        span : (aL, bL), default ``(0.0, 1.0)``
            The loaded part of the line, as fractions of its length
            (``0.0 <= aL < bL <= 1.0``), from its first point to its
            last one. Each mesh element gets its own part, so the load
            does not depend on the mesh. The length is that of the mesh
            elements, end to end. A line is one curve of the model, also
            after ``partition()``. With a callable ``magnitude`` an
            element takes the value at the middle of its loaded part.
            Only supported when ``target_form="element"``.
        along : None, "each" or "chain", default None
            What a partial ``span`` or a ramp is measured along when
            lines of the target touch: they share a mesh node, or ends
            of them are at the same place.

            * ``None``: raises ``ValueError`` when the load is resolved.
              Lines that do not touch are measured one by one.
            * ``"each"``: every line on its own.
            * ``"chain"``: lines that touch are one line, such as a
              girder that ``fragment_all()`` cut. They must be one open
              path and all run in the same direction. Lines that do not
              touch the chain are chains of their own.

            A single closed curve, such as a circle, that touches no
            other line is measured from its own point, whatever
            ``along`` is.

            ``along`` changes nothing for a uniform load over the full
            length.
        reduction : ``"tributary"`` or ``"consistent"``, default
            ``"tributary"``
            How distributed loads are reduced to nodal records.
        target_form : ``"nodal"`` or ``"element"``, default
            ``"nodal"``
            Output record type. ``"element"`` skips nodal lumping
            and emits ``eleLoad``-style records.
        basis : ``"lagrange"`` or ``"bernstein"``, default
            ``"lagrange"``
            Shape-function family for ``reduction="consistent"``
            (ADR 0091). Use ``"bernstein"`` when the loaded edges
            belong to Ladruno Bézier elements (BezierTri6 /
            BezierTet10), whose DOFs are Bernstein **control values**:
            a uniform ``q`` then loads all three edge control points
            equally (``q·L/3``) instead of the Lagrange
            ``(q·L/6, q·L/6, 4q·L/6)``. Only valid with
            ``reduction="consistent"``, ``target_form="nodal"``.
        name : str, optional
            Friendly name.

        Returns
        -------
        LineLoadDef

        Raises
        ------
        ValueError
            If neither ``magnitude`` nor ``q_xyz`` is supplied,
            ``normal=True`` is set without ``magnitude``, or ``along``
            has another value. When the load is resolved: if lines touch
            and ``along`` does not say how to measure them, or if a
            chain is not one open path in one direction.
        KeyError
            If ``target`` doesn't resolve.

        Examples
        --------
        Uniform vertical line load on a beam edge::

            g.loads.line(
                "BeamEdge",
                magnitude=15e3,
                direction=(0, 0, -1),
            )

        Internal pressure on a curved 2-D arch::

            g.loads.line(
                "InnerArc",
                magnitude=p_int,
                normal=True,
                away_from=(0.0, 0.0, 0.0),
            )

        Element-form output for a beam carrying its own ``eleLoad``
        per element::

            g.loads.line(
                "Girder",
                magnitude=25e3,
                direction=(0, 0, -1),
                target_form="element",
            )

        A ramp from 10 to 20 kN/m over the middle half of a girder that
        the columns cut into several curves::

            g.loads.line(
                "Girder",
                magnitude=(10e3, 20e3),
                span=(0.25, 0.75),
                along="chain",
                target_form="element",
            )
        """
        if magnitude is None and q_xyz is None:
            raise ValueError("line() requires either magnitude or q_xyz.")
        if normal and magnitude is None:
            raise ValueError("line(normal=True) requires magnitude=.")
        if callable(magnitude) and q_xyz is not None:
            raise ValueError(
                "line(): a callable magnitude and q_xyz= are mutually "
                "exclusive — q_xyz is a fixed vector. Use the callable "
                "magnitude with normal=True or direction=."
            )
        if not isinstance(span, (tuple, list)) or len(span) != 2:
            raise ValueError(f"line(span=...) expects a 2-tuple (aL, bL), got {span!r}.")
        a_l, b_l = float(span[0]), float(span[1])
        if not (0.0 <= a_l < b_l <= 1.0):
            raise ValueError(
                f"line(span=(aL, bL)) requires 0.0 <= aL < bL <= 1.0, got ({a_l}, {b_l})."
            )
        span_norm = (a_l, b_l)
        is_trap_mag = isinstance(magnitude, (tuple, list))
        if is_trap_mag and len(magnitude) != 2:
            raise ValueError(
                f"line(magnitude=...) tuple form must have length 2 (q_start, q_end), got {magnitude!r}."
            )
        is_trap_q = False
        if q_xyz is not None:
            if not isinstance(q_xyz, (tuple, list)):
                raise ValueError(
                    f"line(q_xyz=...) expects a 3-tuple or a 2-tuple of 3-tuples, got {q_xyz!r}."
                )
            if (
                len(q_xyz) == 2
                and isinstance(q_xyz[0], (tuple, list))
                and isinstance(q_xyz[1], (tuple, list))
            ):
                if len(q_xyz[0]) != 3 or len(q_xyz[1]) != 3:
                    raise ValueError(
                        "line(q_xyz=...) trapezoidal 2-tuple requires two 3-tuples "
                        f"((qx1, qy1, qz1), (qx2, qy2, qz2)), got {q_xyz!r}."
                    )
                is_trap_q = True
            elif len(q_xyz) != 3 or any(isinstance(v, (tuple, list)) for v in q_xyz):
                raise ValueError(
                    f"line(q_xyz=...) expects a 3-tuple or a 2-tuple of 3-tuples, got {q_xyz!r}."
                )
        if target_form == "nodal":
            if span_norm != (0.0, 1.0):
                raise ValueError(
                    "line(span=...) with non-default span requires target_form='element'."
                )
            if is_trap_mag or is_trap_q:
                raise ValueError(
                    "line() with trapezoidal 2-tuple magnitude or q_xyz requires target_form='element'."
                )
        t, src = self._coalesce_target(target, pg=pg, label=label, tag=tag)
        return self._add_def(LineLoadDef(
            target=t, target_source=src,
            pattern=self._active_case, name=name,
            magnitude=0.0 if magnitude is None else magnitude,
            direction=direction, q_xyz=q_xyz,
            normal=normal, away_from=away_from,
            span=span_norm, along=along,
            reduction=reduction, target_form=target_form, basis=basis,
        ))

    def gravity(self, target=None, *, pg=None, label=None, tag=None,
                g=(0., 0., -9.81), density=None,
                reduction="tributary", target_form="nodal",
                basis="lagrange", name=None) -> GravityLoadDef:
        """Body weight (``ρ · g``) over the continuum region(s) of *target*.

        Convenience wrapper over :meth:`volume` for the common case of
        gravity loading. The total per-element load is
        ``density × element_measure × g_vec``, distributed to the
        element's nodes. *element_measure* is the element **volume**
        for a 3D (``dim=3``) target and its **area** for a 2D
        (``dim=2``) target — so ``density`` is mass-per-volume in a 3D
        model and mass-per-area in a 2D model. The target's dimension
        is detected from the mesh, so the same call works for both.

        Reduction and emission form
        ---------------------------
        * ``reduction="tributary"`` (default): split each element's
          weight equally among **all** its nodes, mid-side nodes
          included (1/10 to each node of a tet10). Requires
          ``density``.
        * ``reduction="consistent"``: ``ρ·g·∫ N_i dΩ`` against the
          element's shape functions, on its own (curved, distorted)
          geometry. The same as tributary on tet4 / tri3 and
          undistorted hex8 / wedge6 / quad4; different on every
          quadratic element. A straight-sided tet10 gets ``-1/20`` of
          its weight at each corner and ``+1/5`` at each mid-edge node
          (hex20 and quad8 corners are negative too). Requires
          ``density``.
        * ``basis="bernstein"`` (consistent only): for the Ladruno
          Bézier elements (BezierTri6 / BezierTet10), whose DOFs are
          control values. The vector is then the equal split, which is
          exact for straight-sided elements (ADR 0091). The session
          cannot see which element the bridge will use, so a Bézier
          region needs it spelled out; ``build()`` warns otherwise.
        * ``target_form="element"``: emit one
          ``ElementLoadRecord`` per volume element with
          ``load_type="bodyForce"`` carrying ``g`` and ``density``;
          the solver's element formulation handles integration.
          ``density=None`` is allowed in this form — the solver
          reads it from the assigned material.

        Parameters
        ----------
        target : str or list of (dim, tag)
            Volume(s) carrying body weight.
        pg, label, tag :
            Explicit-source overrides.
        g : (gx, gy, gz), default ``(0, 0, -9.81)``
            Gravitational acceleration vector. **Unit-sensitive** —
            use ``(0, 0, -9810)`` for mm models with kg-mm-s units,
            etc.
        density : float, optional
            Material density (mass per unit volume). Required when
            ``target_form="nodal"``; optional in element form.
        reduction : ``"tributary"`` or ``"consistent"``, default
            ``"tributary"``
            Lumping scheme.
        target_form : ``"nodal"`` or ``"element"``, default
            ``"nodal"``
            Output record type.
        basis : ``"lagrange"`` or ``"bernstein"``, default
            ``"lagrange"``
            Shape functions of the consistent reduction (see above).
        name : str, optional
            Friendly name.

        Returns
        -------
        GravityLoadDef

        Raises
        ------
        ValueError
            If ``density`` is missing for ``target_form="nodal"``.
        KeyError
            If ``target`` doesn't resolve.

        See Also
        --------
        volume : Generic per-volume body force vector.
        masses.volume : Add the same density as nodal mass for
            inertial response (don't double-count if the OpenSees
            material already carries ``rho``).

        Examples
        --------
        Self-weight of a concrete slab (kg-m-s, ρ = 2400 kg/m³)::

            with g.loads.case("Dead"):
                g.loads.gravity("Slab", density=2400)

        Element-form gravity reading density from the material::

            g.loads.gravity(
                "ConcreteBlock",
                target_form="element",
            )
        """
        t, src = self._coalesce_target(target, pg=pg, label=label, tag=tag)
        return self._add_def(GravityLoadDef(
            target=t, target_source=src,
            pattern=self._active_case, name=name,
            g=g, density=density,
            reduction=reduction, target_form=target_form, basis=basis,
        ))

    def volume(self, target=None, *, pg=None, label=None, tag=None,
               force_per_volume=(0., 0., 0.),
               reduction="tributary", target_form="nodal",
               basis="lagrange", name=None) -> BodyLoadDef:
        """Generic body force on the continuum region(s) of *target*.

        General sibling of :meth:`gravity` — accepts an arbitrary
        intensity vector. The total per-element load is
        ``force_per_volume × element_measure``, distributed to the
        element's nodes. *element_measure* is volume for a 3D target
        and area for a 2D target — so the supplied intensity is
        force-per-volume in a 3D model and force-per-area in a 2D one.

        Use cases beyond gravity:

        * Centrifugal / rotational body force.
        * Magnetic body force in coupled-physics models.
        * Thermal expansion modelled as an equivalent body force.
        * Any prescribed loading proportional to volume.

        Parameters
        ----------
        target : str or list of (dim, tag)
            Volume(s) to load.
        pg, label, tag :
            Explicit-source overrides.
        force_per_volume : (bx, by, bz), default ``(0, 0, 0)``
            Body force vector in force per unit volume.
        reduction : ``"tributary"`` or ``"consistent"``, default
            ``"tributary"``
            Lumping scheme, as in :meth:`gravity`: the equal split over
            all the element's nodes, or ``∫ N_i dΩ`` against its shape
            functions.
        target_form : ``"nodal"`` or ``"element"``, default
            ``"nodal"``
            Output record type. ``"element"`` emits one
            ``ElementLoadRecord`` per volume element with
            ``load_type="bodyForce"`` and ``params={"bf": ...}``.
        basis : ``"lagrange"`` or ``"bernstein"``, default
            ``"lagrange"``
            Shape functions of the consistent reduction; as in
            :meth:`gravity`, ``"bernstein"`` for Bézier regions.
        name : str, optional
            Friendly name.

        Returns
        -------
        BodyLoadDef

        See Also
        --------
        gravity : Convenience wrapper for ``ρ · g`` body force.

        Examples
        --------
        Centrifugal body force ``ρ · ω² · r`` evaluated as a
        constant approximation::

            g.loads.volume(
                "Rotor",
                force_per_volume=(omega**2 * rho * r_cg, 0, 0),
            )
        """
        t, src = self._coalesce_target(target, pg=pg, label=label, tag=tag)
        return self._add_def(BodyLoadDef(
            target=t, target_source=src,
            pattern=self._active_case, name=name,
            force_per_volume=force_per_volume,
            reduction=reduction, target_form=target_form, basis=basis,
        ))

    def _face_load_def(self, target=None, *, pg=None, label=None, tag=None,
                       force_xyz=None, moment_xyz=None,
                       magnitude=0.0, normal=False, direction=None,
                       name=None) -> FaceLoadDef:
        """Concentrated force/moment at face centroid, distributed to nodes.

        Backs ``g.loads.surface.force_resultant_center_mass``.

        ``force_xyz`` is split equally among all face nodes.
        ``moment_xyz`` is converted to statically equivalent nodal
        forces via least-norm distribution.

        ``magnitude`` (a scalar in **Newtons**, not pressure) combined
        with ``normal=True`` or an explicit ``direction`` produces the
        equivalent total force without manually computing the face
        normal.  Sign convention: total = ``magnitude * unit_direction``,
        where ``unit_direction`` is ``+n_avg`` for ``normal=True`` or
        the normalised ``direction`` vector otherwise.  Pass
        ``magnitude=-F`` for an "into-face" (pressure-like) load.
        Combining ``magnitude`` with ``force_xyz`` is an error;
        combining with ``moment_xyz`` is fine.

        Use this instead of a reference node when you only need to
        apply a load to a face without structural coupling.

        Parameters
        ----------
        target : str or list[(dim, tag)]
            Surface to load (PG name, label, part, or raw DimTag list).
        force_xyz : tuple, optional
            Concentrated force ``(Fx, Fy, Fz)`` at the face centroid.
        moment_xyz : tuple, optional
            Concentrated moment ``(Mx, My, Mz)`` about the face centroid.
        magnitude : float, default 0.0
            Total scalar force in Newtons.  Routed by ``normal``/
            ``direction`` to produce the equivalent ``force_xyz``.
        normal : bool, default False
            When ``True``, the area-weighted average face normal
            supplies the direction; positive ``magnitude`` points along
            it, so a negative one pushes into the face.
        direction : (dx, dy, dz), optional
            Explicit unit-direction override (auto-normalised) for the
            ``magnitude`` path; mutually exclusive with ``normal=True``.

        Examples
        --------
        Symmetric pull on the two faces of an embedded crack —
        ``normal=True`` resolves a per-face physical outward via
        adjacent-tet centroids, so the **same** negative magnitude on
        both coincident entities pushes each lip into its own body,
        and that opens the crack::

            with m.loads.case("Open"):
                m.loads.surface.force_resultant_center_mass(
                    "Crack_normal",   magnitude=-1e3, normal=True)
                m.loads.surface.force_resultant_center_mass(
                    "Crack_inverted", magnitude=-1e3, normal=True)
        """
        _v = "surface.force_resultant_center_mass"
        nothing_set = (
            force_xyz is None and moment_xyz is None and magnitude == 0.0
        )
        if nothing_set:
            raise ValueError(
                f"{_v}() requires force, moment, or magnitude."
            )
        if force_xyz is not None and magnitude != 0.0:
            raise ValueError(
                f"{_v}(): pass either force or magnitude, not both."
            )
        if normal and direction is not None:
            raise ValueError(
                f"{_v}(): pass either normal=True or direction=, not both."
            )
        if magnitude != 0.0 and not normal and direction is None:
            raise ValueError(
                f"{_v}(magnitude=...) requires normal=True or "
                "direction=(dx, dy, dz)."
            )
        t, src = self._coalesce_target(target, pg=pg, label=label, tag=tag)
        return self._add_def(FaceLoadDef(
            target=t, target_source=src,
            pattern=self._active_case, name=name,
            force_xyz=force_xyz, moment_xyz=moment_xyz,
            magnitude=magnitude, normal=normal, direction=direction,
        ))

    @staticmethod
    def _coalesce_target(target, *, pg=None, label=None, tag=None):
        """Resolve explicit pg=/label=/tag= into (target, source) pair.

        Exactly one of ``target``/``pg=``/``label=``/``tag=`` may be
        given. Passing more than one is a hard error rather than a
        silent precedence pick: an ignored target specifier otherwise
        surfaces much later as an opaque resolution ``KeyError``.
        """
        specified = [n for n, v in (("target", target), ("pg", pg),
                                     ("label", label), ("tag", tag))
                     if v is not None]
        if len(specified) > 1:
            hint = (" (Did you mean name= for a friendly label?)"
                    if "label" in specified else "")
            raise ValueError(
                f"Conflicting target specifiers: {', '.join(specified)}. "
                f"Pass exactly one of target=, pg=, label=, or tag=. "
                f"target= auto-resolves (label -> PG -> tag); "
                f"pg=/label=/tag= force a single resolution path." + hint)
        if tag is not None:
            return tag, "tag"
        if pg is not None:
            return pg, "pg"
        if label is not None:
            return label, "label"
        if target is not None:
            return target, "auto"
        raise ValueError(
            "One of target, pg=, label=, or tag= is required.")

    # ------------------------------------------------------------------
    # Internal: store + validate
    # ------------------------------------------------------------------

    def _add_def(self, defn: _LoadT) -> _LoadT:
        # Light validation: ensure the dispatch supports this combo
        cfg = _DISPATCH.get(type(defn), {})
        key = (defn.reduction, defn.target_form)
        if key not in cfg:
            raise ValueError(
                f"{type(defn).__name__} does not support "
                f"reduction={defn.reduction!r}, target_form={defn.target_form!r}. "
                f"Supported: {list(cfg.keys())}"
            )
        # Basis validation (ADR 0091): basis= qualifies the nodal
        # consistent quadrature only. Fail-loud on combos where it would
        # be a silent no-op rather than let the user believe it applied.
        basis = getattr(defn, "basis", "lagrange")
        if basis not in ("lagrange", "bernstein"):
            raise ValueError(
                f"Unknown basis {basis!r}. Supported: 'lagrange' "
                f"(interpolatory nodal-value elements) or 'bernstein' "
                f"(Ladruno Bézier control-value elements)."
            )
        if basis == "bernstein" and key != ("consistent", "nodal"):
            raise ValueError(
                "basis='bernstein' qualifies the consistent nodal "
                "reduction only — it selects the shape functions the "
                "field is integrated against. Use "
                "reduction='consistent', target_form='nodal' (got "
                f"reduction={defn.reduction!r}, "
                f"target_form={defn.target_form!r}). Note: for gravity/"
                "volume loads the tributary equal split already IS the "
                "Bernstein-consistent vector of a constant body force "
                "on straight-sided elements."
            )
        return self._declare(defn)

    def validate_pre_mesh(self) -> None:
        """Validate every registered load's target can be resolved.

        Called by :meth:`Mesh.generate` before meshing so typos fail
        fast instead of after minutes of meshing.  Raw ``(dim, tag)``
        lists are skipped — only string targets are looked up.
        """
        for defn in self.load_defs:
            target = defn.target
            if not isinstance(target, str):
                continue
            self._resolve_target(target, source=defn.target_source)

    # ------------------------------------------------------------------
    # Target resolution: convert flexible target -> DimTag list
    # ------------------------------------------------------------------

    def _resolve_target(self, target, source: str = "auto", *,
                        expected_dim: int | None = None) -> list:
        """Resolve a target identifier to a list of ``(dim, tag)`` pairs.

        Thin facade over :func:`apeGmsh.core._resolution.resolve_target`
        (the one shared tier engine — also used by
        :meth:`MassesComposite._resolve_target`).  Lookup order
        (``source="auto"``): raw DimTag list -> mesh selection name
        (returned as the ``[("__ms__", dim, tag)]`` sentinel) -> label
        (Tier 1, ``_label:`` PG) -> physical group (Tier 2) -> part
        label; ``source="pg"``/``"label"`` restrict to that tier.  A
        label/part is unioned across every matching dimension;
        ``expected_dim`` scopes a name-resolved target to one dim and
        fails loud if none match.  Raw DimTag lists and mesh
        selections bypass ``expected_dim`` scoping.
        """
        from apeGmsh.core._resolution import resolve_target

        return resolve_target(
            self._parent, target, source,
            expected_dim=expected_dim,
            not_found_prefix="Target",
            noun="load",
        )

    def _resolve_entities(self, target, source: str = "auto", *,
                          expected_dim: int | None = None) -> list:
        """:meth:`_resolve_target`, refusing a mesh selection.

        For the loads that integrate over elements.  They read the mesh
        of geometric entities and do not read selections, whether node
        sets or element sets (which do store connectivity).
        """
        from apeGmsh.core._resolution import refuse_mesh_selection

        dts = self._resolve_target(target, source=source,
                                   expected_dim=expected_dim)
        refuse_mesh_selection(
            dts, target, subject="Target",
            readers="Line, surface and body loads (and normal magnitudes)",
            accepts="g.loads.point accepts a mesh selection.",
        )
        return dts

    @contextmanager
    def _one_target_mesh(self) -> Iterator[None]:
        """One :class:`TargetMesh` for all the target lookups of the block.

        A lookup outside such a block makes its own, and on a partitioned
        mesh each of them walks every entity of the model.
        """
        before, self._target_mesh = self._target_mesh, TargetMesh()
        try:
            yield
        finally:
            self._target_mesh = before

    def _element_blocks(self, dts, target, dim: int) -> list[tuple]:
        """The elements of dimension *dim* of the entities *dts* of *target*.

        One ``(curve/surface/volume tag, element type, element tags, node
        tags)`` per entity and type.  On a partitioned mesh the tag is that
        of a partition entity.  Raises ``ValueError`` when an entity of that
        dimension lacks its elements or is not in the model, and when there
        are no elements at all.
        """
        import gmsh
        mesh = self._target_mesh or TargetMesh()
        what = f"Target {target!r}"
        # Not the other dimensions: a part keeps the tags of points that
        # fragment_all() replaced.
        own = [(d, t) for d, t in dts if d == dim]
        try:
            entities = mesh.entities(own, what, dim)
        except ValueError as error:
            if set(own) <= set(gmsh.model.getEntities()) \
                    or self._part_of(target) is None:
                raise
            raise ValueError(
                f"{error} The part still names it. A boolean, a second "
                f"partition() or unpartition() can take away what a part "
                f"holds. Give the load a physical group or a label made "
                f"after that.") from None
        part = self._part_of(target) \
            if gmsh.model.getNumberOfPartitions() else None
        if part is not None:
            kept, foreign = entities_of_part(
                part, mesh, set(gmsh.model.getEntities()))
            strange = sorted(t for d, t in foreign if d == dim)
            if strange:
                noun = {1: "Curves", 2: "Surfaces", 3: "Volumes"}[dim]
                raise ValueError(
                    f"{what}: {noun} {strange} come from partition(), and the "
                    f"part does not seem to have been registered with them. "
                    f"A boolean can replace a curve or a face, for example "
                    f"fragment_all(dim=3), and partition() can then give its "
                    f"tag to an entity somewhere else. So can a second "
                    f"partition(), or a change of the mesh, after the part "
                    f"was registered. Give the load a physical group or a "
                    f"label made after the boolean, for example from the "
                    f"boundary of the part's volumes. One made before the "
                    f"boolean can lack the same curve or face.")
            entities = mesh.entities(
                [e for e in kept if e[0] == dim], what, dim)
        blocks = [
            (t, *block) for d, t in entities
            for block in zip(*gmsh.model.mesh.getElements(d, t))]
        if not blocks:
            noun = {1: "line", 2: "surface", 3: "volume"}[dim]
            raise ValueError(
                f"{what} has no mesh {noun} elements to take the load. "
                f"Check the target, its dimension, and that the mesh was "
                f"generated at that dimension."
            )
        return blocks

    def _part_of(self, target) -> "Instance | None":
        """The part that *target* names, else ``None``.

        A label or a physical group of the same name comes before the part.
        """
        import gmsh
        from .Labels import add_prefix
        parts = getattr(self._parent, "parts", None)
        if not isinstance(target, str) or parts is None \
                or target not in parts.instances:
            return None
        names = {gmsh.model.getPhysicalName(d, t)
                 for d, t in gmsh.model.getPhysicalGroups()}
        if names.isdisjoint((target, add_prefix(target))):
            return parts.instances[target]
        return None

    @staticmethod
    def _require_nodes(nodes, target):
        """*nodes*, unless there are none: then ``ValueError``."""
        if not nodes:
            raise ValueError(
                f"Target {target!r} has no mesh nodes. Check the target, and "
                f"that its mesh was generated."
            )
        return nodes

    def _target_nodes(self, target, node_map, all_nodes,
                      source: str = "auto", *,
                      expected_dim: int | None = None) -> set[int]:
        """Resolve target to a set of mesh node IDs.

        ``expected_dim`` scopes a name-resolved target to one
        dimension (e.g. 2 for a face load); ``None`` (point loads)
        gathers nodes from whatever dims the name covers.

        The nodes are those of the target's own elements, on a plain and
        on a partitioned mesh (:mod:`apeGmsh.core._target_mesh`).
        """
        dts = self._resolve_target(target, source=source,
                                   expected_dim=expected_dim)

        # Mesh selection sentinel
        if dts and dts[0][0] == "__ms__":
            _, dim, tag = dts[0]
            ms = self._parent.mesh_selection
            info = ms._sets.get((dim, tag))
            if info is None:
                # S5: silent return set() -> fail-loud raise
                raise KeyError(
                    f"load target {target!r} resolved to mesh-selection "
                    f"sentinel ('__ms__', {dim}, {tag}), but that set is "
                    f"absent from g.mesh_selection._sets — the named "
                    f"selection is gone or the store is inconsistent. "
                    f"Refusing to silently bind this load to zero nodes "
                    f"(fail loud)."
                )
            return set(int(n) for n in info.get("node_ids", []))

        # Part label fast path: use the precomputed node map
        parts = getattr(self._parent, "parts", None)
        if isinstance(target, str) and parts is not None:
            if target in getattr(parts, "_instances", {}):
                if node_map is not None and target in node_map:
                    return set(node_map[target])

        mesh = self._target_mesh or TargetMesh()
        return set(mesh.nodes(dts, f"Target {target!r}").tolist())

    def _target_edges(self, target, source: str = "auto") -> list[tuple[int, int]]:
        """Resolve target to a list of (n1, n2) line edges."""
        dts = self._resolve_entities(target, source=source, expected_dim=1)
        from apeGmsh.mesh._element_types import element_topology
        edges: list[tuple[int, int]] = []
        for _, etype, _, enodes in self._element_blocks(dts, target, 1):
            topo = element_topology(etype, dim=1,
                                    context=f"load target {target!r}")
            arr = np.asarray(enodes, dtype=np.int64).reshape(-1, topo.npe)
            for row in arr:
                # gmsh lists a line's two end nodes first; a
                # higher-order line is treated end-to-end
                edges.append((int(row[0]), int(row[1])))
        return edges

    def _target_faces(self, target, source: str = "auto") -> list[list[int]]:
        """Resolve target to a list of node-id lists (one per face element)."""
        dts = self._resolve_entities(target, source=source, expected_dim=2)
        from apeGmsh.mesh._element_types import element_topology
        faces: list[list[int]] = []
        for _, etype, _, enodes in self._element_blocks(dts, target, 2):
            topo = element_topology(etype, dim=2,
                                    context=f"load target {target!r}")
            arr = np.asarray(enodes, dtype=np.int64).reshape(-1, topo.npe)
            # Use only corner nodes for face area / normal
            for row in arr:
                faces.append([int(n) for n in row[:topo.n_corner]])
        return faces

    def _target_edges_full(self, target, source: str = "auto") -> list[list[int]]:
        """Like :meth:`_target_edges` but preserves higher-order connectivity.

        Returns a list of node-id sequences; each sequence has length 2
        (line2) or 3 (line3) depending on the mesh order.  Used for the
        consistent-reduction path where midside nodes participate.
        """
        dts = self._resolve_entities(target, source=source, expected_dim=1)
        from apeGmsh.mesh._element_types import element_topology
        edges: list[list[int]] = []
        for _, etype, _, enodes in self._element_blocks(dts, target, 1):
            # A line's width is unambiguous, so the edge integrator
            # itself refuses the widths it lacks (line4 and up).
            topo = element_topology(etype, dim=1,
                                    context=f"load target {target!r}")
            arr = np.asarray(enodes, dtype=np.int64).reshape(-1, topo.npe)
            for row in arr:
                edges.append([int(n) for n in row])
        return edges

    def _target_faces_full(self, target, source: str = "auto") -> list[list[int]]:
        """Like :meth:`_target_faces` but preserves higher-order connectivity.

        Returns a list of node-id sequences; each has length 3/4/6/8/9
        for tri3/quad4/tri6/quad8/quad9.  Used for the
        consistent-reduction path.
        """
        dts = self._resolve_entities(target, source=source, expected_dim=2)
        from apeGmsh.mesh._element_types import element_topology
        faces: list[list[int]] = []
        for _, etype, _, enodes in self._element_blocks(dts, target, 2):
            topo = element_topology(etype, dim=2, integrable=True,
                                    context=f"load target {target!r}")
            arr = np.asarray(enodes, dtype=np.int64).reshape(-1, topo.npe)
            for row in arr:
                faces.append([int(n) for n in row])
        return faces

    def _face_outward_normals(
        self,
        faces: list[list[int]],
    ) -> list[np.ndarray] | None:
        """Per-face physical outward unit normals.

        For each face element (a list of node IDs), find an adjacent
        3-D element — one sharing at least 3 of the face's nodes — and
        return the unit vector pointing **from the volume centroid
        toward the face centroid**, i.e. out of the bonded body.

        This is the "physical outward" used by
        :meth:`apeGmsh.mesh._mesh_editing._Editing._classify_face_side`
        but evaluated per face element rather than per entity.  It
        gives the right answer on:

        * regular volume-boundary faces (matches connectivity normal),
        * tilted rectangles (where connectivity orientation isn't
          predictable),
        * embedded crack faces produced by
          :meth:`apeGmsh.mesh.editing.crack` (where the two crack
          entities share the same connectivity normal but lie on
          opposite sides of their bonded volumes — connectivity
          disagrees with physical outward on one of them).

        Returns
        -------
        list[ndarray] | None
            Length-``len(faces)`` list of length-3 unit vectors, or
            ``None`` when there are no 3-D elements in the model
            (caller should fall back to the connectivity normal).
            For any face whose adjacent volume can't be located the
            connectivity normal is returned in that slot.
        """
        import gmsh
        from apeGmsh.mesh._element_types import TOPOLOGY_BY_CODE

        vol_ents = list(gmsh.model.getEntities(3))
        if not vol_ents:
            return None

        node_coord_cache: dict[int, np.ndarray] = {}

        def _coord(nid: int) -> np.ndarray:
            v = node_coord_cache.get(nid)
            if v is None:
                v = np.asarray(
                    gmsh.model.mesh.getNode(int(nid))[0],
                    dtype=float,
                )
                node_coord_cache[nid] = v
            return v

        # node_id -> list of (centroid, corner_node_set)
        adjacency: dict[int, list[tuple[np.ndarray, frozenset[int]]]] = {}
        warned_types: set[int] = set()
        for vd, vt in vol_ents:
            try:
                etypes, _, enodes_list = gmsh.model.mesh.getElements(vd, vt)
            except Exception:
                continue
            for etype, enodes in zip(etypes, enodes_list):
                etype_i = int(etype)
                # Only the corner nodes matter for the "≥ 3 shared" test
                # and the centroid; gmsh lists them first.
                topo = TOPOLOGY_BY_CODE.get(etype_i)
                if topo is None or topo.dim != 3:
                    if etype_i not in warned_types:
                        import warnings
                        warnings.warn(
                            f"_face_outward_normals: unsupported 3-D "
                            f"element type {etype_i}; skipping for "
                            f"adjacency.",
                            stacklevel=3,
                        )
                        warned_types.add(etype_i)
                    continue
                arr = np.asarray(enodes, dtype=np.int64).reshape(-1, topo.npe)
                for row in arr:
                    corner_ids = [int(n) for n in row[:topo.n_corner]]
                    pts = np.array([_coord(nid) for nid in corner_ids])
                    centroid = pts.mean(axis=0)
                    cset = frozenset(corner_ids)
                    entry = (centroid, cset)
                    for nid in corner_ids:
                        adjacency.setdefault(nid, []).append(entry)

        outwards: list[np.ndarray] = []
        for face in faces:
            face_nodes = [int(n) for n in face]
            face_set = set(face_nodes)
            face_pts = np.array([_coord(n) for n in face_nodes])
            face_centroid = face_pts.mean(axis=0)
            # Connectivity normal — fallback when adjacency is missing
            # and reference for the sign-flip check below.
            p0, p1, p2 = face_pts[0], face_pts[1], face_pts[2]
            n_conn = np.cross(p1 - p0, p2 - p0)
            nn = float(np.linalg.norm(n_conn))
            n_conn = n_conn / nn if nn > 1e-12 else np.array([0.0, 0.0, 1.0])

            outward = n_conn  # default
            # Probe candidate volumes via any node of the face
            seen: set[frozenset[int]] = set()
            for nid in face_nodes:
                for centroid, cset in adjacency.get(nid, []):
                    if cset in seen:
                        continue
                    seen.add(cset)
                    if len(cset & face_set) >= 3:
                        d = face_centroid - centroid
                        d_norm = float(np.linalg.norm(d))
                        if d_norm < 1e-30:
                            continue
                        outward = (
                            n_conn
                            if float(np.dot(n_conn, d)) >= 0.0
                            else -n_conn
                        )
                        break
                else:
                    continue
                break
            outwards.append(outward)

        return outwards

    def _pressure_outwards(self, resolver, defn) -> list[np.ndarray] | None:
        """Unit normal of each target face that ``+P`` pushes against.

        A target is *clear* when every face has an analysed solid behind
        it, on one side only, and no two neighbouring faces are pushed from
        opposite sides.  Its normals point away from those solids.  Any
        other target keeps the normals it always had:
        :meth:`_face_outward_normals` for the tributary reduction, and the
        connectivity (``None``) for the consistent one.  A
        :class:`PressureDirectionWarning` says so, except for a shell with
        no solid behind it whose faces are all pushed the same way.

        The autosave of ``end()`` takes every dimension, so a shell model
        cut from CAD volumes has solids there that were not analysed.  It
        does not warn here about a pressure that an extraction of the user
        has already resolved; :meth:`_warn_saved_directions` does when the
        file holds it with another direction.
        """
        faces = self._target_faces(
            defn.target, source=getattr(defn, "target_source", "auto"))
        vector_areas, normals, sides = self._solid_sides(
            faces, resolver.elem_tags)
        n_both = sum(len(s) == 2 for s in sides)
        n_none = sum(not s for s in sides)

        if not n_both and not n_none:
            outwards = [n * s for n, (s,) in zip(normals, sides)]
            n_solids_turn = self._n_opposed(faces, vector_areas, outwards)
            if not n_solids_turn:
                self._direction_said.append((weakref.ref(defn), None))
                self._note_directions(resolver, defn, faces, outwards)
                return outwards

        used = (self._face_outward_normals(faces)
                if defn.reduction == "tributary" else None)
        n_turn = self._n_opposed(faces, vector_areas, used)

        why = []
        if n_both:
            why.append(f"{n_both} have a solid on both sides")
        if 0 < n_none < len(faces):
            why.append(f"{n_none} have no solid behind them, and others do")
        if n_turn:
            why.append(f"{n_turn} are pushed from the opposite side to a "
                       f"neighbouring face, so the load partly cancels")
        elif not n_both and not n_none:
            why.append(f"{n_solids_turn} have their solid on the opposite "
                       f"side to that of a neighbouring face")
        text = None
        if why:
            text = (
                f"{self._describe_pressure(defn)}: the direction is not clear. "
                f"Of its {len(faces)} faces, {'; '.join(why)}. The load is "
                f"applied with the same result as in earlier versions. Check "
                f"the direction of its resultant. If the target is flat, "
                f"g.loads.surface.traction on the same target, with "
                f"vector=(tx, ty, tz), lets you give the direction.")
            said = [t for d, t in self._direction_said if d() is defn]
            if text not in said and not (said and self._parent._autosaving):
                import warnings
                # user -> get_fem_data -> from_gmsh -> _from_gmsh -> resolve
                # -> _resolve_surface_* -> here
                warnings.warn(text, PressureDirectionWarning, stacklevel=7)
        self._direction_said.append((weakref.ref(defn), text))
        self._note_directions(
            resolver, defn, faces, vector_areas if used is None else used)
        return used

    @staticmethod
    def _describe_pressure(defn) -> str:
        named = f" {defn.name!r}" if defn.name else ""
        return (f"surface.pressure{named} of magnitude {defn.magnitude} on "
                f"target {defn.target!r} in case {defn.pattern!r} "
                f"({defn.reduction} reduction)")

    def _note_directions(self, resolver, defn, faces, directions) -> None:
        # A triangle repeats its first node; its "centre" is then not the
        # centroid, but still a point fixed to the face.
        rows = [[*face, face[0]][:4] for face in faces]
        centres = np.reshape(
            [resolver.coords_of(n) for row in rows for n in row],
            (-1, 4, 3)).mean(axis=1)
        self._noted[id(defn)] = (
            weakref.ref(defn),
            np.array(rows, dtype=np.int64).reshape(-1, 4),
            np.hstack([centres, np.reshape(directions, (-1, 3))]),
            # As in the resolvers, so that what they accept (one value in
            # an array, a bool) is accepted here too.  Without faces they
            # do not read it.
            np.asarray(-defn.magnitude * np.ones(3)) if faces else np.ones(3))

    def _settle_directions(self, pressed: _Pressed | None = None) -> None:
        """Remember *pressed* as the user's last extraction.

        By default it is the last resolve, if :meth:`_claimed_directions`
        did not claim it: the user called ``FEMData.from_gmsh`` directly.
        """
        seen = self._pressed_by_user
        seen.update(self._pressed if pressed is None else pressed)
        for key in [k for k, (ref, *_) in seen.items() if ref() is None]:
            del seen[key]
        self._pressed = {}

    @contextmanager
    def _claimed_directions(
        self, *, full: bool, by_user: bool,
    ) -> Iterator[None]:
        """Around the extraction that ``get_fem_data`` makes.

        *full* is the default ``get_fem_data()``, the one a save writes.
        An extraction that fails is not remembered.
        """
        self._settle_directions()
        try:
            yield
            if full:
                self._pressed_full = self._pressed
            if by_user:
                self._settle_directions()
        finally:
            self._pressed = {}

    def _n_turned(self, defn) -> tuple[int, int]:
        """How many faces of *defn* the full model pushes the other way
        than the user's last extraction, and how many it has.

        Face by face: over a closed surface the resultant is zero either
        way.  A face counts only while it is in the same place, so a mesh
        renumbered since then is not compared with other faces.  None when
        the script changed the sign of the magnitude in between, or made it
        zero: that difference is not the one of the solids, and with both
        the load is the same again.
        """
        saved = self._pressed_full.get(id(defn))
        seen = self._pressed_by_user.get(id(defn))
        if (saved is None or seen is None or saved is seen
                or saved[0]() is not defn or seen[0]() is not defn):
            return 0, 0
        row_of = {frozenset(f): i for i, f in enumerate(seen[1].tolist())}
        rows = np.array([row_of.get(frozenset(f), -1)
                         for f in saved[1].tolist()], dtype=np.int64)
        ours, theirs = seen[2][rows[rows >= 0]], saved[2][rows >= 0]
        agree = ours[:, 3:] * theirs[:, 3:]
        turned = ((ours[:, :3] == theirs[:, :3]).all(axis=1)
                  & (agree.sum(axis=1) < 0.0)
                  & ((agree * saved[3] * seen[3]).sum(axis=1) < 0.0))
        return int(turned.sum()), len(rows)

    def _warn_saved_directions(self, path, stacklevel: int) -> None:
        """Warn of each pressure that the file just written at *path*
        holds with another direction than the user's last extraction."""
        import warnings
        said: list[str] = []
        for defn in self.load_defs:
            n, n_faces = self._n_turned(defn)
            if not n:
                continue
            text = (
                f"{self._describe_pressure(defn)}: {path} holds this load "
                f"with the opposite direction to the model you extracted "
                f"last, on {n} of its {n_faces} faces. The file holds "
                f"the whole meshed model, so it also has solids that were "
                f"not in that model, and there the pressure pushes into "
                f"them. The model you extracted is not changed. To save "
                f"that one, call its fem.to_h5(path) with a file "
                f"name that the session does not use.")
            said.append(text)
            # Python's default filter shows one text only once.
            if said.count(text) > 1:
                text += (f" This is load number {said.count(text)} with "
                         f"this same description.")
            warnings.warn(
                text, PressureDirectionWarning, stacklevel=stacklevel + 1)

    @staticmethod
    def _solid_sides(faces, elem_tags):
        """Which sides of each corner-node face have a solid.

        A solid is behind a face when one of the element's own faces has
        all its corners among the corners of that face.  Three shared
        corners are not enough: at a crack front, the hexahedron across the
        crack has them.  *elem_tags* are the elements of the FEMData being
        built; ``None`` stands for the whole mesh.

        Returns the vector areas along the connectivity, the unit normals
        of :meth:`_face_outward_normals`, and per face the set of signs
        that turn that normal away from a solid: empty, ``{1.0}``,
        ``{-1.0}`` or both.
        """
        import gmsh

        tags, xyz, _ = gmsh.model.mesh.getNodes()
        size = int(max(tags, default=0)) + 1
        pos = np.zeros((size, 3))
        pos[np.asarray(tags, dtype=np.int64)] = np.reshape(xyz, (-1, 3))

        loaded = np.zeros(size, dtype=bool)
        vector_areas, normals = [], []
        sides: list[set[float]] = [set() for _ in faces]
        # corners of a face, or of half of a quad -> the faces they lie on
        users: dict[frozenset[int], list[int]] = {}
        for k, face in enumerate(faces):
            loaded[face] = True
            corners = frozenset(face)
            for part in {corners} | {corners - {n} for n in face
                                     if len(corners) == 4}:
                users.setdefault(part, []).append(k)
            p = pos[face]
            fan = np.cross(p[1:-1] - p[0], p[2:] - p[0])
            vector_areas.append(0.5 * fan.sum(axis=0))
            length = float(np.linalg.norm(fan[0]))
            normals.append(fan[0] / length if length > 1e-12
                           else np.array([0.0, 0.0, 1.0]))

        for etype in gmsh.model.mesh.getElementTypes(3):
            _, _, _, npe, _, n_corner = (
                gmsh.model.mesh.getElementProperties(etype))
            etags, conn = gmsh.model.mesh.getElementsByType(etype)
            analysed = (np.ones(len(etags), dtype=bool) if elem_tags is None
                        else np.isin(etags, elem_tags))
            solids = np.reshape(conn, (-1, npe))[:, :n_corner].astype(np.int64)
            for n in (3, 4):
                own = np.reshape(
                    gmsh.model.mesh.getElementFaceNodes(
                        etype, n, primary=True), (-1, n)).astype(np.int64)
                if not len(own):
                    continue
                per = len(own) // len(solids)
                hits = np.flatnonzero(
                    loaded[own].all(axis=1) & np.repeat(analysed, per))
                for i in hits:
                    for k in users.get(frozenset(own[i].tolist()), ()):
                        p0 = pos[faces[k][0]]
                        away = ((pos[own[i]] - p0).mean(axis=0)
                                - (pos[solids[i // per]] - p0).mean(axis=0))
                        sides[k].add(
                            1.0 if float(normals[k] @ away) >= 0.0 else -1.0)
        return vector_areas, normals, sides

    @staticmethod
    def _n_opposed(faces, vector_areas, outwards) -> int:
        """How many faces are pushed from the opposite side to a neighbour.

        Neighbours share an edge that exactly two of *faces* use, other
        than one face that the target names twice.  They run
        through it in opposite directions when their connectivity normals
        are on the same side of the surface, also around a fold such as a
        crack front.  *outwards* ``None`` is the connectivity.
        """
        along = [outwards is None or float(a @ outwards[k]) >= 0.0
                 for k, a in enumerate(vector_areas)]
        edges: dict[tuple[int, int], list[tuple[int, bool]]] = {}
        for k, face in enumerate(faces):
            for a, b in zip(face, face[1:] + face[:1]):
                edges.setdefault((min(a, b), max(a, b)), []).append(
                    (k, (a < b) == along[k]))
        opposed: set[int] = set()
        for pair in edges.values():
            if len(pair) == 2 and pair[0][1] == pair[1][1]:
                i, j = pair[0][0], pair[1][0]
                if set(faces[i]) != set(faces[j]):
                    opposed.update((i, j))
        return len(opposed)

    def _target_elements(self, target, source: str = "auto"):
        """Resolve *target* to ``(element_ids, connectivity_rows, dim)``.

        Continuum elements only — volume (``dim=3``) or surface
        (``dim=2``). The dimension is the highest continuum dim the
        target covers (3 if any volume is present, else 2). Gravity /
        body loads use *dim* to read the supplied intensity as
        per-volume (3D) or per-area (2D); a 3D target therefore keeps
        the volume path unchanged.
        """
        dts = self._resolve_entities(target, source=source, expected_dim=None)
        cont = sorted({d for d, _ in dts if d in (2, 3)})
        if not cont:
            found = sorted({d for d, _ in dts})
            raise ValueError(
                f"Target {target!r} resolved to dimension(s) {found}, "
                f"but gravity/body loads require a continuum target "
                f"(a surface dim=2 or volume dim=3 region)."
            )
        dim = cont[-1]
        from apeGmsh.mesh._element_types import element_topology
        eids: list[int] = []
        conns: list[np.ndarray] = []
        for _, etype, etags, enodes in self._element_blocks(dts, target, dim):
            # The rows go whole to the gravity / body resolvers,
            # which integrate them by node count.
            topo = element_topology(etype, dim=dim, integrable=True,
                                    context=f"load target {target!r}")
            arr = np.asarray(enodes, dtype=np.int64).reshape(-1, topo.npe)
            for tag, row in zip(etags, arr):
                eids.append(int(tag))
                conns.append(row)
        return eids, conns, dim

    # ------------------------------------------------------------------
    # resolve()
    # ------------------------------------------------------------------

    def resolve(
        self,
        node_tags,
        node_coords,
        elem_tags=None,
        connectivity=None,
        *,
        node_map=None,
        face_map=None,
    ) -> LoadSet:
        """Resolve all stored LoadDefs into a :class:`LoadSet`."""
        resolver = LoadResolver(
            node_tags, node_coords, elem_tags, connectivity,
        )
        all_nodes = set(int(t) for t in node_tags)
        records: list = []
        self._settle_directions()
        self._noted = {}
        for defn in self.load_defs:
            cfg = _DISPATCH[type(defn)]
            key = (defn.reduction, defn.target_form)
            method_name = cfg.get(key)
            if method_name is None:
                raise ValueError(
                    f"{type(defn).__name__} does not support "
                    f"reduction={defn.reduction!r}, target_form={defn.target_form!r}"
                )
            method = getattr(self, method_name)
            result = method(resolver, defn, node_map, all_nodes)
            records.extend(result)
        self.load_records = records
        self._pressed, self._noted = self._noted, {}
        return LoadSet(records)

    # ------------------------------------------------------------------
    # Private dispatch methods
    # ------------------------------------------------------------------

    def _resolve_point(self, resolver, defn, node_map, all_nodes):
        src = getattr(defn, 'target_source', 'auto')
        nodes = self._target_nodes(defn.target, node_map, all_nodes, source=src)
        return resolver.resolve_point(
            defn, self._require_nodes(nodes, defn.target))

    def _snap_node_xyz(self, xyz, within, within_source, tol,
                       resolver, node_map):
        """Return ``(node_ids, min_snap_distance)`` for one xyz target.

        Restricts the candidate pool to ``within`` (resolved via the
        usual target machinery) when given. ``tol=None`` returns the
        single nearest node; ``tol > 0`` returns every node inside the
        radius.
        """
        node_tags = resolver.node_tags
        node_coords = resolver.node_coords
        if within is not None:
            all_n = set(int(t) for t in node_tags)
            wnodes = self._target_nodes(within, node_map, all_n,
                                        source=within_source)
            if not wnodes:
                raise ValueError(
                    f"point_closest: 'within' {within!r} resolved to 0 nodes")
            idx = np.fromiter(
                (resolver._node_to_idx[n] for n in wnodes
                 if n in resolver._node_to_idx),
                dtype=np.int64,
            )
            if idx.size == 0:
                raise ValueError(
                    "point_closest: 'within' nodes not present in resolver")
        else:
            idx = np.arange(len(node_tags), dtype=np.int64)

        target = np.asarray(xyz, dtype=np.float64)
        d2 = np.sum((node_coords[idx] - target) ** 2, axis=1)
        if tol is None:
            i = int(np.argmin(d2))
            return [int(node_tags[idx[i]])], float(np.sqrt(d2[i]))
        mask = d2 <= float(tol) * float(tol)
        if not mask.any():
            raise ValueError(
                f"point_closest: no nodes within tol={tol} of {tuple(target)}")
        sel_idx = idx[mask]
        return ([int(n) for n in node_tags[sel_idx]],
                float(np.sqrt(d2[mask].min())))

    def _resolve_point_closest(self, resolver, defn, node_map, all_nodes):
        nids, snap = self._snap_node_xyz(
            defn.xyz_request, defn.within, defn.within_source, defn.tol,
            resolver, node_map,
        )
        defn.snap_distance = snap
        if defn.tol is None and snap > 0.0:
            import warnings
            warnings.warn(
                f"point_closest({defn.xyz_request}) snapped to node "
                f"{nids[0]} at distance {snap:.6g} (no exact mesh node "
                f"at requested xyz).",
                stacklevel=4,
            )
        return resolver.resolve_point(defn, set(nids))

    def _resolve_line_tributary(self, resolver, defn, node_map, all_nodes):
        src = getattr(defn, 'target_source', 'auto')
        if defn.normal:
            items = self._collect_line_normal_items(defn, src, resolver, full=False)
            return resolver.resolve_line_per_edge_tributary(defn, items)
        if callable(defn.magnitude) and defn.q_xyz is None:
            items = self._collect_line_vector_items(defn, src, resolver, full=False)
            return resolver.resolve_line_per_edge_tributary(defn, items)
        edges = self._target_edges(defn.target, source=src)
        return resolver.resolve_line_tributary(defn, edges)

    def _resolve_line_consistent(self, resolver, defn, node_map, all_nodes):
        src = getattr(defn, 'target_source', 'auto')
        if callable(defn.magnitude) and defn.q_xyz is None:
            # Gauss-accurate: integrate the varying field at the
            # element Gauss points (no midpoint over/undershoot).
            if defn.normal:
                items = self._collect_line_normal_items(
                    defn, src, resolver, full=True, varying=True)
            else:
                items = self._collect_line_vector_items(
                    defn, src, resolver, full=True, varying=True)
            return resolver.resolve_line_per_edge_consistent_varying(
                defn, items)
        if defn.normal:
            items = self._collect_line_normal_items(defn, src, resolver, full=True)
            return resolver.resolve_line_per_edge_consistent(defn, items)
        edges = self._target_edges_full(defn.target, source=src)
        return resolver.resolve_line_consistent(defn, edges)

    # ------------------------------------------------------------------
    # Per-edge normal-pressure helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _fit_plane_normal(points: np.ndarray) -> np.ndarray:
        """Unit normal of the plane the loaded curves lie in.

        Least-squares (SVD) plane fit over the supplied points.  The
        **sign** of the returned normal is arbitrary — callers that need
        a definite orientation must disambiguate it themselves (via
        ``away_from`` or an adjacent surface).

        Raises ``ValueError`` when the points are collinear (no unique
        plane) or not coplanar (a genuinely 3-D space curve) — in those
        cases an "in-plane normal" is undefined and the caller should
        use ``direction=`` or ``q_xyz=``.
        """
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        _, s, vt = np.linalg.svd(pts - pts.mean(axis=0))
        scale = float(s[0]) if s[0] > 0.0 else 1.0
        if float(s[1]) < 1e-7 * scale:
            raise ValueError(
                "line(normal=True): the loaded curve(s) are collinear, "
                "so the in-plane pressure direction is undefined. Pass "
                "an away_from= point off the line, or use "
                "direction=/q_xyz=."
            )
        if float(s[2]) > 1e-4 * scale:
            raise ValueError(
                "line(normal=True): the loaded curve(s) are not planar "
                "(a 3-D space curve); a single in-plane normal is "
                "undefined. Use q_xyz=, or split into planar groups."
            )
        n = vt[2]
        return n / float(np.linalg.norm(n))

    @staticmethod
    def _surface_unit_normal(surf_tag: int) -> np.ndarray:
        """Gmsh-oriented unit normal of a (planar) surface.

        Sampled at the parametric-domain midpoint.  For a planar face
        the normal is constant so the sample point is irrelevant; the
        orientation is Gmsh's, which is what the boundary-loop ``sign``
        in :meth:`_curve_inplane_frame` is relative to.
        """
        import gmsh
        (umin, vmin), (umax, vmax) = gmsh.model.getParametrizationBounds(
            2, int(surf_tag))
        nrm = gmsh.model.getNormal(
            int(surf_tag),
            [0.5 * (umin + umax), 0.5 * (vmin + vmax)],
        )
        n = np.asarray(nrm[:3], dtype=float)
        L = float(np.linalg.norm(n))
        return n / L if L > 1e-30 else np.array([0.0, 0.0, 1.0])

    def _curve_inplane_frame(
        self, curve_tag: int,
    ) -> tuple[int, np.ndarray]:
        """``(sign, surface_normal)`` from the curve's adjacent surface.

        ``sign`` is ``+1`` when the curve runs forward in the bounding
        loop, ``-1`` otherwise.  The in-plane "into-structure" direction
        at an edge with chord tangent ``T`` is ``sign * (P x T)`` where
        ``P`` is the Gmsh-oriented face normal — the plane-general form
        of the historical XY-only ``sign * (-Ty, Tx, 0)``.

        Raises ``ValueError`` when the curve has no adjacent 2-D surface
        or bounds more than one — the user should pass ``away_from=`` or
        use ``direction=``/``q_xyz=``.
        """
        import gmsh
        from apeGmsh.mesh._fem_extract import _source_entity
        # A partition entity bounds the pieces of the surface, and maybe a
        # cut.  The model's own curve still bounds the surface itself.
        curve_tag = _source_entity(1, int(curve_tag))
        upward, _ = gmsh.model.getAdjacencies(1, int(curve_tag))
        surfaces = [int(s) for s in upward]
        if len(surfaces) == 0:
            raise ValueError(
                f"line(normal=True): curve {curve_tag} has no adjacent "
                f"surface. Provide away_from= or use direction=/q_xyz=."
            )
        if len(surfaces) > 1:
            raise ValueError(
                f"line(normal=True): curve {curve_tag} bounds "
                f"{len(surfaces)} surfaces — outward direction is "
                f"ambiguous. Provide away_from= or split the load."
            )
        p_surf = self._surface_unit_normal(surfaces[0])
        sign = 1
        boundary = gmsh.model.getBoundary(
            [(2, surfaces[0])], oriented=True, recursive=False)
        for _, t in boundary:
            if int(abs(t)) == int(curve_tag):
                sign = 1 if int(t) > 0 else -1
                break
        return sign, p_surf

    @staticmethod
    def _edge_normal_q(magnitude: float,
                       p1: np.ndarray, p2: np.ndarray,
                       plane_normal: np.ndarray,
                       sign: int | None,
                       away_from: np.ndarray | None) -> np.ndarray | None:
        """Force-per-length for normal pressure on one edge.

        Plane-agnostic: the in-plane normal is ``T x P`` where ``T`` is
        the chord tangent and ``P`` (``plane_normal``) is the plane the
        loaded curves lie in.  For a model in the XY plane (``P = +z``)
        this reduces **exactly** to the historical ``(Ty, -Tx, 0)``
        formula.

        Convention: ``magnitude > 0`` pushes into the structure.

        * ``away_from`` given → normal flipped to point away from that
          reference point (the load source, outside the structure);
          ``plane_normal``'s sign is irrelevant.
        * Otherwise → ``plane_normal`` is the adjacent surface's
          Gmsh-oriented normal and the into-structure direction is
          ``sign * (P x T)``.
        """
        t = p2 - p1
        L = float(np.linalg.norm(t))
        if L < 1e-30:
            return None
        Tn = t / L
        P = np.asarray(plane_normal, dtype=float)
        if away_from is not None:
            n = np.cross(Tn, P)
            ln = float(np.linalg.norm(n))
            if ln < 1e-12:
                return None
            n /= ln
            mid = 0.5 * (p1 + p2)
            if float(np.dot(mid - away_from, n)) < 0.0:
                n = -n
            return float(magnitude) * n
        # Surface path: into-structure = sign * (P x T)
        s = float(sign if sign is not None else 1)
        n = s * np.cross(P, Tn)
        ln = float(np.linalg.norm(n))
        if ln < 1e-12:
            return None
        return float(magnitude) * (n / ln)

    @staticmethod
    def _eval_magnitude(magnitude, xyz) -> float:
        """Scalar force-per-length at *xyz*.

        ``magnitude`` is a constant float, or a callable receiving the
        ``(x, y, z)`` coordinate as a length-3 NumPy array and returning
        a scalar — used for spatially varying line loads (e.g. a
        depth-dependent ground / convergence pressure). The callable is
        sampled once per edge, at the edge midpoint.
        """
        if not callable(magnitude):
            return float(magnitude)
        p = np.asarray(xyz, dtype=float)
        try:
            val = float(magnitude(p))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"line(): the magnitude callable must accept a length-3 "
                f"coordinate and return a scalar; it failed at point "
                f"{tuple(p)} ({exc})."
            ) from exc
        if not np.isfinite(val):
            raise ValueError(
                f"line(): the magnitude callable returned a non-finite "
                f"value ({val}) at point {tuple(p)}."
            )
        return val

    def _iter_curve_edges(self, defn, src, resolver):
        """Yield ``(etag, node_row, n_first, n_last, p1, p2, curve_tag)``
        for every 1-D mesh element on the load's resolved target curves.

        Shared by the per-edge line-load collectors (normal pressure,
        spatially varying magnitude, element form) so the Gmsh element
        walk lives in one place.
        """
        from apeGmsh.mesh._element_types import element_topology
        dts = self._resolve_entities(defn.target, source=src, expected_dim=1)
        for t, etype, etags, enodes in self._element_blocks(
                dts, defn.target, 1):
            topo = element_topology(
                etype, dim=1, context=f"load target {defn.target!r}")
            arr = np.asarray(enodes, dtype=np.int64).reshape(-1, topo.npe)
            tags = np.asarray(etags, dtype=np.int64)
            for eid, row in zip(tags, arr):
                # gmsh lists a line's two end nodes first
                n_first, n_last = int(row[0]), int(row[1])
                yield (int(eid), row, n_first, n_last,
                       resolver.coords_of(n_first),
                       resolver.coords_of(n_last), int(t))

    def _collect_line_normal_items(self, defn, src, resolver, *,
                                   full: bool, varying: bool = False):
        """Build per-edge items for ``normal=True`` line loads.

        * ``full=False`` → ``(n1, n2, q)``     tributary path.
        * ``full=True``  → ``(node_seq, q)``   consistent path.
        * ``varying=True`` (consistent only) → ``(node_seq, n_hat,
          scalar_fn)``: the per-edge **unit** in-plane normal plus the
          scalar magnitude callable, so the resolver can Gauss-sample
          the field instead of using one midpoint value.

        For the non-varying paths a callable ``defn.magnitude`` is
        sampled once at the edge midpoint (constant per edge).
        """
        edges = list(self._iter_curve_edges(defn, src, resolver))
        mag_fn = (lambda p: self._eval_magnitude(defn.magnitude, p))
        items: list = []
        for (_eid, row, n_first, n_last, p1, p2, _ct), n_hat in zip(
                edges, self._edge_normals(defn, edges)):
            if n_hat is None:
                continue
            if varying:
                items.append(([int(n) for n in row], n_hat, mag_fn))
                continue
            q = mag_fn(0.5 * (p1 + p2)) * n_hat
            if full:
                items.append(([int(n) for n in row], q))
            else:
                items.append((n_first, n_last, q))
        return items

    def _edge_normals(self, defn, edges: list[tuple]) -> list[np.ndarray | None]:
        """The unit normal that a positive magnitude pushes along, for each of
        *edges* (:meth:`_iter_curve_edges`).  ``None`` for an edge without
        length."""
        away = (np.asarray(defn.away_from, dtype=float)
                if defn.away_from is not None else None)
        # Plane normal.  away path → one fit over all loaded points
        # (falling back to include away_from when the curves are a
        # single straight segment); surface path → per-curve from the
        # adjacent face's Gmsh-oriented normal.
        plane_global = None
        surf_cache: dict[int, tuple[int, np.ndarray]] = {}
        if away is not None:
            pts = [p for _e, _r, _nf, _nl, p1, p2, _c in edges
                   for p in (p1, p2)]
            fit_pts = np.asarray(pts, dtype=float)
            try:
                plane_global = self._fit_plane_normal(fit_pts)
            except ValueError:
                plane_global = self._fit_plane_normal(
                    np.vstack([fit_pts, away.reshape(1, 3)]))

        normals: list[np.ndarray | None] = []
        for _eid, _row, _nf, _nl, p1, p2, ctag in edges:
            if away is not None:
                P, sign = plane_global, None
            else:
                if ctag not in surf_cache:
                    surf_cache[ctag] = self._curve_inplane_frame(ctag)
                sign, P = surf_cache[ctag]
            normals.append(self._edge_normal_q(1.0, p1, p2, P, sign, away))
        return normals

    def _collect_line_vector_items(self, defn, src, resolver, *,
                                   full: bool, varying: bool = False):
        """Per-edge items for a non-``normal`` line load whose
        ``magnitude`` is a callable.

        ``q = magnitude(edge_midpoint) * direction`` — the direction is
        used verbatim (axis name or vector), matching the uniform
        ``resolve_line_*`` path so a constant callable reproduces it
        exactly.

        ``varying=True`` (consistent path only) instead yields
        ``(node_seq, dvec, scalar_fn)`` so the resolver can Gauss-sample
        the field rather than use a single midpoint value.
        """
        dvec = _direction_vec(defn.direction)
        mag_fn = (lambda p: self._eval_magnitude(defn.magnitude, p))
        items: list = []
        for _eid, row, n_first, n_last, p1, p2, _ctag in \
                self._iter_curve_edges(defn, src, resolver):
            if varying:
                items.append(([int(n) for n in row], dvec, mag_fn))
                continue
            mag = self._eval_magnitude(defn.magnitude, 0.5 * (p1 + p2))
            q = mag * dvec
            if full:
                items.append(([int(n) for n in row], q))
            else:
                items.append((n_first, n_last, q))
        return items

    def _resolve_line_element(self, resolver, defn, node_map, all_nodes):
        src = getattr(defn, 'target_source', 'auto')
        measured = defn.span != (0.0, 1.0) or not np.array_equal(
            *line_end_values(defn))
        if not (measured or defn.normal or callable(defn.magnitude)):
            # The same on every element, wherever it is.
            dts = self._resolve_entities(
                defn.target, source=src, expected_dim=1)
            return resolver.resolve_line_element(defn, [
                LineElement(int(e)) for _, _, etags, _ in self._element_blocks(
                    dts, defn.target, 1) for e in etags])
        edges = list(self._iter_curve_edges(defn, src, resolver))
        normals = (self._edge_normals(defn, edges) if defn.normal
                   else [None] * len(edges))
        at = self._along_lines(defn, edges) if measured else {}
        records = resolver.resolve_line_element(defn, [
            LineElement(eid, at[eid] if measured else (0.0, 1.0), (p1, p2), n)
            for (eid, _r, _nf, _nl, p1, p2, _ct), n in zip(edges, normals)
            if n is not None or not defn.normal
        ], self._eval_magnitude)
        assert records, f"Target {defn.target!r}: no element takes the load."
        return records

    def _along_lines(
        self, defn, edges: list[tuple],
    ) -> dict[int, tuple[float, float]]:
        """Where the first and the last node of each element are along its
        line, from 0 to 1 (:class:`LineElement`).

        A line is one curve of the model, with all the pieces that
        ``partition()`` made of it, or with ``along="chain"`` the curves that
        touch.  Its length is that of its mesh elements, end to end.
        """
        what = f"Target {defn.target!r}"
        mesh = self._target_mesh or TargetMesh()
        curve_of = {tag: mesh.sources([(1, tag)], what)[0][1]
                    for tag in dict.fromkeys(edge[-1] for edge in edges)}
        # by element: a target can name a curve twice
        curves: dict[int, dict[int, tuple]] = {}
        for edge in edges:
            curves.setdefault(curve_of[edge[-1]], {})[edge[0]] = edge
        lines = [_line_of(curve, list(own.values()), what)
                 for curve, own in curves.items()]
        at: dict[int, tuple[float, float]] = {}
        for chain in _chains(lines, defn.along, what):
            steps = [(eid, *step) for line in chain
                     for eid, step in line.elements.items()]
            ends = np.cumsum([0.0, *(length for _, length, _ in steps)])
            if not ends[-1] > 0.0:
                raise ValueError(
                    f"{what}: curve {chain[0].tag} has no length.")
            stations = (ends / ends[-1]).tolist()
            for (eid, _, forward), i, j in zip(
                    steps, stations, stations[1:]):
                at[eid] = (i, j) if forward else (j, i)
        return at

    def _resolve_surface_tributary(self, resolver, defn, node_map, all_nodes):
        src = getattr(defn, 'target_source', 'auto')
        faces = self._target_faces(defn.target, source=src)
        # Only normal pressure needs the per-face physical outward; shear
        # projects against the (sign-independent) connectivity normal in
        # the resolver, and traction is orientation-free.
        outwards = (
            self._pressure_outwards(resolver, defn)
            if defn.mode == "pressure" else None
        )
        return resolver.resolve_surface_tributary(
            defn, faces, outwards=outwards,
        )

    def _resolve_surface_consistent(self, resolver, defn, node_map, all_nodes):
        src = getattr(defn, 'target_source', 'auto')
        faces = self._target_faces_full(defn.target, source=src)
        outwards = (
            self._pressure_outwards(resolver, defn)
            if defn.mode == "pressure" else None
        )
        return resolver.resolve_surface_consistent(
            defn, faces, outwards=outwards,
        )

    def _resolve_surface_element(self, resolver, defn, node_map, all_nodes):
        src = getattr(defn, 'target_source', 'auto')
        dts = self._resolve_entities(defn.target, source=src, expected_dim=2)
        eids = [int(e) for _, _, etags, _ in self._element_blocks(
            dts, defn.target, 2) for e in etags]
        return resolver.resolve_surface_element(defn, eids)

    def _resolve_gravity_tributary(self, resolver, defn, node_map, all_nodes):
        src = getattr(defn, 'target_source', 'auto')
        _, conns, dim = self._target_elements(defn.target, source=src)
        return resolver.resolve_gravity_tributary(defn, conns, dim or 3)

    def _resolve_gravity_consistent(self, resolver, defn, node_map, all_nodes):
        src = getattr(defn, 'target_source', 'auto')
        _, conns, dim = self._target_elements(defn.target, source=src)
        return resolver.resolve_gravity_consistent(defn, conns, dim or 3)

    def _resolve_gravity_element(self, resolver, defn, node_map, all_nodes):
        src = getattr(defn, 'target_source', 'auto')
        eids, _, _ = self._target_elements(defn.target, source=src)
        return resolver.resolve_gravity_element(defn, eids)

    def _resolve_body_tributary(self, resolver, defn, node_map, all_nodes):
        src = getattr(defn, 'target_source', 'auto')
        _, conns, dim = self._target_elements(defn.target, source=src)
        return resolver.resolve_body_tributary(defn, conns, dim or 3)

    def _resolve_body_consistent(self, resolver, defn, node_map, all_nodes):
        src = getattr(defn, 'target_source', 'auto')
        _, conns, dim = self._target_elements(defn.target, source=src)
        return resolver.resolve_body_consistent(defn, conns, dim or 3)

    def _resolve_body_element(self, resolver, defn, node_map, all_nodes):
        src = getattr(defn, 'target_source', 'auto')
        eids, _, _ = self._target_elements(defn.target, source=src)
        return resolver.resolve_body_element(defn, eids)

    def _resolve_face_load(self, resolver, defn, node_map, all_nodes):
        src = getattr(defn, 'target_source', 'auto')
        nodes = self._require_nodes(
            self._target_nodes(defn.target, node_map, all_nodes,
                               source=src, expected_dim=2), defn.target)
        faces: list[list[int]] | None = None
        outwards: list[np.ndarray] | None = None
        if defn.magnitude != 0.0 and defn.normal:
            # Only the normal-magnitude path needs per-element area
            # and connectivity-derived normals; force_xyz / direction /
            # moment_xyz are geometry-free.
            faces = self._target_faces(defn.target, source=src)
            outwards = self._face_outward_normals(faces)
        return resolver.resolve_face_load(
            defn, sorted(nodes), faces=faces, outwards=outwards,
        )

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def by_case(self, name: str) -> list[LoadDef]:
        return [d for d in self.load_defs if d.pattern == name]

    def cases(self) -> list[str]:
        seen: list[str] = []
        for d in self.load_defs:
            if d.pattern not in seen:
                seen.append(d.pattern)
        return seen

    def summary(self):
        """DataFrame of the declared load intent — one row per def.

        Columns: ``kind, name, case, target, source, reduction,
        target_form, basis, params``. ``params`` is a short stringified
        view of the kind-specific fields (force, magnitude, direction,
        ...).
        """
        import pandas as pd
        from dataclasses import fields

        _COMMON = {
            "kind", "name", "pattern", "target", "target_source",
            "reduction", "target_form", "basis",
        }

        def _fmt_target(t) -> str:
            if isinstance(t, str):
                return t
            if isinstance(t, (list, tuple)):
                return "[" + ", ".join(str(x) for x in t) + "]"
            return repr(t)

        rows: list[dict] = []
        for d in self.load_defs:
            params = {
                f.name: getattr(d, f.name)
                for f in fields(d)
                if f.name not in _COMMON
            }
            params = {k: v for k, v in params.items() if v is not None}
            rows.append({
                "kind"       : d.kind,
                "name"       : d.name or "",
                "case"       : d.pattern,
                "target"     : _fmt_target(d.target),
                "source"     : d.target_source,
                "reduction"  : d.reduction,
                "target_form": d.target_form,
                "basis"      : getattr(d, "basis", "lagrange"),
                "params"     : ", ".join(f"{k}={v}" for k, v in params.items()),
            })

        cols = ["kind", "name", "case", "target", "source",
                "reduction", "target_form", "basis", "params"]
        if not rows:
            return pd.DataFrame(columns=cols)
        return pd.DataFrame(rows, columns=cols)

    def __len__(self) -> int:
        return len(self.load_defs)

    def __repr__(self) -> str:
        if not self.load_defs:
            return "LoadsComposite(empty)"
        return (
            f"LoadsComposite({len(self.load_defs)} defs, "
            f"{len(self.cases())} case(s))"
        )


# ----------------------------------------------------------------------
# Dimension-indexed verb namespaces (ADR 0050)
# ----------------------------------------------------------------------

class _PointLoads:
    """Concentrated nodal loads — the ``g.loads.point`` namespace.

    Force and moment, each on a named target or snapped to the nearest
    mesh node (``*_closest``).  All four verbs accept the flexible
    ``target`` plus ``pg=``/``label=``/``tag=`` overrides documented on
    :class:`LoadsComposite`.
    """
    __slots__ = ("_c",)

    def __init__(self, composite: "LoadsComposite") -> None:
        self._c = composite

    def force(self, target=None, force=None, *, pg=None, label=None,
              tag=None, name=None) -> PointLoadDef:
        """Concentrated force applied at every node of *target*."""
        t, src = self._c._coalesce_target(target, pg=pg, label=label, tag=tag)
        return self._c._add_def(PointLoadDef(
            target=t, target_source=src,
            pattern=self._c._active_case, name=name,
            force_xyz=force,
        ))

    def moment(self, target=None, moment=None, *, pg=None, label=None,
               tag=None, name=None) -> PointLoadDef:
        """Concentrated moment applied at every node of *target*.

        For 2-D models pass a length-1 tuple ``(Mz,)``.
        """
        t, src = self._c._coalesce_target(target, pg=pg, label=label, tag=tag)
        return self._c._add_def(PointLoadDef(
            target=t, target_source=src,
            pattern=self._c._active_case, name=name,
            moment_xyz=moment,
        ))

    def force_closest(self, xyz, force=None, *, within=None, pg=None,
                      label=None, tag=None, tol=None,
                      name=None) -> PointClosestLoadDef:
        """Concentrated force at the mesh node(s) closest to ``xyz``.

        ``within`` (+ ``pg=``/``label=``/``tag=``) restricts the snap
        pool; ``tol`` (if given) loads every node within that radius.
        """
        return self._c._point_closest_def(
            xyz, force_xyz=force, within=within,
            pg=pg, label=label, tag=tag, tol=tol, name=name)

    def moment_closest(self, xyz, moment=None, *, within=None, pg=None,
                       label=None, tag=None, tol=None,
                       name=None) -> PointClosestLoadDef:
        """Concentrated moment at the mesh node(s) closest to ``xyz``."""
        return self._c._point_closest_def(
            xyz, moment_xyz=moment, within=within,
            pg=pg, label=label, tag=tag, tol=tol, name=name)


class _SurfaceLoads:
    """Surface loads — the ``g.loads.surface`` namespace.

    Per-area **fields** (:meth:`pressure`, :meth:`traction`) carry the
    ``reduction`` / ``target_form`` knobs; the lumped
    :meth:`force_resultant_center_mass` does not.  (``shear`` — strict
    in-plane traction — lands in ADR 0050 P3.)
    """
    __slots__ = ("_c",)

    def __init__(self, composite: "LoadsComposite") -> None:
        self._c = composite

    def pressure(self, target=None, magnitude=0.0, *, pg=None, label=None,
                 tag=None, reduction="tributary", target_form="nodal",
                 basis="lagrange", name=None) -> SurfaceLoadDef:
        """Scalar pressure normal to each face.

        Positive ``magnitude`` pushes into the solid behind the face, in
        both reductions.  The mesh gives the side at resolution time.

        The direction is not clear when a face has a solid on both sides,
        when only some of the faces have a solid behind them, or when
        neighbouring faces are pushed from opposite sides (shells whose
        normals disagree, for example).  The load is then applied with
        the direction it always had, which depends on the mesh, and a
        :class:`PressureDirectionWarning` asks you to check the resultant.
        For a flat target, :meth:`traction` takes the direction from its
        vector.

        Only the solids in the analysis count.  A shell with none behind it
        is pushed against the normal of its elements, with one exception:
        if the shell is a face of a CAD volume that is meshed but not
        analysed (``get_fem_data(dim=2)``), the tributary reduction pushes
        into that volume.  The two reductions can then have opposite signs,
        without a warning.  The file that ``g.end()`` or ``g.save()`` writes
        holds that volume, and a :class:`PressureDirectionWarning` says when
        the load has the opposite direction there.

        This holds for the nodal form.  ``target_form="element"`` records
        the magnitude on each face element and does not look at the solids.

        With ``reduction="consistent"``, ``basis`` selects the shape
        functions the pressure is integrated against (ADR 0091): pass
        ``basis="bernstein"`` when the faces belong to Ladruno Bézier
        elements (BezierTet10 / BezierTri6) — their DOFs are Bernstein
        control values, and the Lagrange-consistent vector (corners ~0,
        midsides ``q·A/3``) applied to control values represents a
        strongly oscillatory traction that can drive near-surface Gauss
        points of a pressure-sensitive material into apex/tension. The
        Bernstein branch loads all six tri6 control points equally
        (``q·A/6``).
        """
        t, src = self._c._coalesce_target(target, pg=pg, label=label, tag=tag)
        return self._c._add_def(SurfaceLoadDef(
            target=t, target_source=src,
            pattern=self._c._active_case, name=name,
            magnitude=magnitude, mode="pressure",
            reduction=reduction, target_form=target_form, basis=basis,
        ))

    def traction(self, target=None, vector=(0., 0., -1.), *, pg=None,
                 label=None, tag=None, reduction="tributary",
                 target_form="nodal", basis="lagrange",
                 name=None) -> SurfaceLoadDef:
        """Vector traction per unit area, in **global** coordinates.

        Independent of face orientation — e.g. a slab live load that is
        always ``(0, 0, -w)`` regardless of how the face is tilted.

        ``basis="bernstein"`` (with ``reduction="consistent"``) targets
        Ladruno Bézier control-value elements — see
        :meth:`pressure` (ADR 0091).
        """
        t, src = self._c._coalesce_target(target, pg=pg, label=label, tag=tag)
        v = tuple(float(x) for x in vector)
        mag = float(np.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2))
        return self._c._add_def(SurfaceLoadDef(
            target=t, target_source=src,
            pattern=self._c._active_case, name=name,
            magnitude=mag, mode="traction", direction=v,
            reduction=reduction, target_form=target_form, basis=basis,
        ))

    def shear(self, target=None, vector=(1., 0., 0.), *, pg=None,
              label=None, tag=None, reduction="tributary",
              basis="lagrange", name=None) -> SurfaceLoadDef:
        """Strict **in-plane** (tangential) traction per unit area.

        ``vector`` is a global reference traction; on each face only its
        **in-plane** component is applied — the normal component is
        projected out against the face's tangent plane at resolve time,
        so one call works across a faceted/curved surface. A face where
        the projection vanishes (the vector is normal there) is
        fail-loud.

        Has no ``target_form="element"`` — OpenSees ``surfacePressure``
        is normal-only, so an in-plane shear has no element-load form;
        use the default nodal reduction.

        ``basis="bernstein"`` (with ``reduction="consistent"``) targets
        Ladruno Bézier control-value elements — see
        :meth:`pressure` (ADR 0091).
        """
        t, src = self._c._coalesce_target(target, pg=pg, label=label, tag=tag)
        v = tuple(float(x) for x in vector)
        mag = float(np.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2))
        return self._c._add_def(SurfaceLoadDef(
            target=t, target_source=src,
            pattern=self._c._active_case, name=name,
            magnitude=mag, mode="shear", direction=v,
            reduction=reduction, target_form="nodal", basis=basis,
        ))

    def force_resultant_center_mass(
            self, target=None, *, force=None, moment=None,
            magnitude=0.0, normal=False, direction=None,
            pg=None, label=None, tag=None, name=None) -> FaceLoadDef:
        """Total force/moment at the face area-centroid, lumped to nodes.

        A **resultant**, not a per-area field: ``force`` is split equally
        among the face nodes and ``moment`` becomes statically equivalent
        nodal forces.  A scalar ``magnitude`` (Newtons) routed by
        ``normal=True`` or ``direction=`` produces the equivalent total
        without computing the face normal by hand.
        """
        return self._c._face_load_def(
            target, pg=pg, label=label, tag=tag,
            force_xyz=force, moment_xyz=moment,
            magnitude=magnitude, normal=normal, direction=direction,
            name=name)
