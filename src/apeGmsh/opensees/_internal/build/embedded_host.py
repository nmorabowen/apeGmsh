"""embedded_host: the retained nodes of an ``ASDEmbeddedNodeElement``.

With three retained nodes and a slave that ties translations (or
translations and pressure), the element computes the local coordinates of
the slave without its height ``z``: ``TRI_3D_U`` and ``TRI_3D_UP`` in
``ASDEmbeddedNodeElement.cpp`` set the third column of the inverse
Jacobian to zero, upstream and on the fork. Its weights are right on a
horizontal triangle and wrong on every other one, and nothing is reported
(#3547). With four retained nodes the element takes its tetrahedron
branch, which has no such line.

So each three-node line whose weights would be wrong gets a fourth
retained node: another corner of the solid behind the face. The element
then follows the linear field of the solid at the true position of the
slave, where the triangle branch ties the slave to its foot on the face.
The two differ when there is a gap, so on a face that is not horizontal
every slave off the plane gets the fourth node, and one joint does not mix
the two. Every other line stays as it is.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Iterable, Sequence, cast

import numpy as np

from .errors import BridgeError
from .pg_expand import expand_pg_to_elements

if TYPE_CHECKING:
    from apeGmsh._kernel.records._constraints import InterpolationRecord
    from apeGmsh.mesh.FEMData import FEMData
    from ..tag_plan import TagPlan


#: A line is changed only when a weight of the element is off by more than
#: this. A horizontal face whose nodes carry the round-off of a CAD import
#: or of a rotated instance stays below it.
WEIGHT_TOL = 1.0e-6

#: Below this shape quality (1 is the regular tetrahedron) a corner lies in
#: the plane of the triangle and gives no tetrahedron.
_FLAT = 1.0e-8

#: Corner count of each Gmsh solid type, first and second order: the
#: corners come first in the connectivity.
_SOLID_CORNERS: dict[int, int] = {
    4: 4, 11: 4,                   # tet4, tet10
    5: 8, 17: 8, 12: 8,            # hex8, hex20, hex27
    6: 6, 18: 6, 13: 6,            # prism6, prism15, prism18
    7: 5, 19: 5, 14: 5,            # pyramid5, pyramid13, pyramid14
}


def _embedded_retained_nodes(rec: "InterpolationRecord") -> list[int]:
    """The ``$Rnode`` list that ``rec`` itself gives the element.

    ``ASDEmbeddedNodeElement`` reads 3 retained nodes as a triangle and
    4 as a **tetrahedron**. A tie record carries the corners of the
    master *face* it projected onto, so a quad4 face gives 4 coplanar
    corners, which the element takes for a zero-volume tet: the
    stiffness is singular and the analysis fails at the first solve
    (measured on the fork). A quad4 tie is therefore written on the
    triangle of the face's (0, 2) diagonal split that holds the
    projected point, the split ``embedded`` applies to quad hosts. The
    bilinear weights decide the side: ``w1 - w3 = (xi - eta) / 2``, so
    the point is in triangle (0, 1, 2) when ``w1 >= w3``, else in
    (0, 2, 3). The record keeps the four corners and their weights (the
    ``equation`` route uses them exactly); only the element changes.
    An ``embedded`` record with 4 nodes is a tet4 host and passes.

    :meth:`EmbeddedHosts.retained` adds the fourth node where the
    triangle is not horizontal.
    """
    from apeGmsh._kernel.records._kinds import ConstraintKind

    nodes = [int(mn) for mn in rec.master_nodes]
    if rec.kind != ConstraintKind.TIE or len(nodes) != 4:
        return nodes
    w = rec.weights
    if w is None or len(w) != 4:
        raise ValueError(
            f"tie (slave={rec.slave_node}) on a quad4 master face has no "
            f"4 shape-function weights to choose the triangle of the "
            f"ASDEmbeddedNodeElement from; got {w!r}."
        )
    n0, n1, n2, n3 = nodes
    if float(w[1]) >= float(w[3]):
        return [n0, n1, n2]
    return [n0, n2, n3]


def _per_height(tri: "np.ndarray") -> "tuple[np.ndarray, np.ndarray]":
    """What the element's triangle branch drops, per row of ``tri``
    ``(N, 3, 3)`` (corner coordinates): the largest weight error for each
    unit of height, and the normal of the triangle.

    The right local coordinates are ``xi = a1 . d`` and ``eta = a2 . d``,
    with ``d = p - X0`` and ``a1``, ``a2`` the first two rows of the inverse
    Jacobian. The element drops the third column of that inverse, so it is
    off by ``a1z dz`` and ``a2z dz``. Both are zero on a horizontal
    triangle. A triangle with no area gives ``nan``.
    """
    e1 = tri[:, 1] - tri[:, 0]
    e2 = tri[:, 2] - tri[:, 0]
    n = np.cross(e1, e2)
    with np.errstate(divide="ignore", invalid="ignore"):
        nn = np.einsum("ij,ij->i", n, n)
        a1z = np.cross(e2, n)[:, 2] / nn
        a2z = np.cross(n, e1)[:, 2] / nn
        unit = n / np.sqrt(nn)[:, None]
    return cast("np.ndarray", np.max(
        np.abs(np.stack([a1z, a2z, a1z + a2z], axis=1)), axis=1)), unit


def triangle_weight_error(tri: "np.ndarray", p: "np.ndarray") -> "np.ndarray":
    """Largest weight error of the element's triangle branch, per row, for
    the constrained nodes ``p`` ``(N, 3)`` (:func:`_per_height`)."""
    per_height, _n = _per_height(tri)
    return cast("np.ndarray",
                per_height * np.abs((p - tri[:, 0])[:, 2]))


def _off_plane(tri: "np.ndarray", p: "np.ndarray") -> "np.ndarray":
    """The weight error that the distance of ``p`` from the plane of the
    triangle would make as a height, per row: zero for a slave on the plane
    and, whatever the gap, on a horizontal triangle."""
    per_height, n = _per_height(tri)
    return cast("np.ndarray", per_height * np.abs(
        np.einsum("ij,ij->i", p - tri[:, 0], n)))


def _tet_quality(tri: "np.ndarray", x: "np.ndarray") -> float:
    """Signed shape quality of the tetrahedron ``tri`` + ``x``: its volume
    over the cube of its root-mean-square edge, 1 for the regular one and
    negative when ``tri`` turns the wrong way for ``x``."""
    edges = np.array([tri[1] - tri[0], tri[2] - tri[0], tri[2] - tri[1],
                      x - tri[0], x - tri[1], x - tri[2]])
    size = float(np.sqrt(np.mean(np.einsum("ij,ij->i", edges, edges))))
    if size == 0.0:
        return 0.0
    vol = float(np.dot(np.cross(edges[0], edges[1]), edges[3])) / 6.0
    return vol / size**3 * 6.0 * float(np.sqrt(2.0))


class _Coords:
    """Coordinates of nodes by id; a node the FEM does not hold raises."""

    def __init__(self, fem: "FEMData") -> None:
        ids = np.asarray(fem.nodes.ids, dtype=np.int64)
        xyz = np.asarray(fem.nodes.coords, dtype=np.float64)
        if ids.shape[0] > 1 and not bool(np.all(ids[1:] > ids[:-1])):
            order = np.argsort(ids, kind="stable")
            ids, xyz = ids[order], xyz[order]
        self._ids, self._xyz = ids, xyz

    def __call__(self, nodes: Any) -> "np.ndarray":
        want = np.asarray(nodes, dtype=np.int64)
        pos = np.searchsorted(self._ids, want)
        inside = pos < self._ids.shape[0]
        known = inside.copy()
        known[inside] = self._ids[pos[inside]] == want[inside]
        if not bool(np.all(known)):
            raise BridgeError(
                "ASDEmbeddedNodeElement: node(s) "
                f"{sorted(set(want[~known].tolist()))[:5]} of a tie are not "
                "nodes of this FEM, so its weights cannot be checked."
            )
        return cast("np.ndarray", self._xyz[pos])


@dataclass(frozen=True)
class _Solids:
    """The solids the emit writes that hold a face to repair: their FEM
    ids, corner nodes, the stage each is born in (-1: before the stages)
    and the name of the stage that removes it (``None``: none does)."""

    eids: "list[int]"
    corners: "list[list[int]]"
    born: "list[int]"
    removed: "list[str | None]"
    at_node: "dict[int, set[int]]"


def planned_stage_records(tag_plan: "TagPlan") -> "Sequence[Any]":
    """The stage records of the model ``tag_plan`` was made for."""
    import dataclasses

    from ...apesees import BuiltModel

    if not tag_plan.mode.staged:
        return ()
    names = [f.name for f in dataclasses.fields(BuiltModel)
             if not f.name.startswith("_")]
    if len(tag_plan.inputs) != len(names):
        raise BridgeError(
            "the tag plan of a staged emit does not hold its model's "
            "inputs, so the stage of each solid is unknown."
        )
    return cast("Sequence[Any]",
                tag_plan.inputs[names.index("stage_records")])


def _solids_behind(
    tag_plan: "TagPlan", fem: "FEMData", face_nodes: "Iterable[int]",
) -> _Solids:
    """The emitted solids that hold three or more of ``face_nodes``."""
    stages = planned_stage_records(tag_plan)
    stage_of_pg = {str(pg): i for i, st in enumerate(stages)
                   for pg in st.activated_pgs}
    born: dict[int, int] = {}
    for spec, rows in tag_plan.elements.specs:
        stage = stage_of_pg.get(str(getattr(spec, "pg", None)), -1)
        for eid in rows.eids.tolist():
            born[eid] = min(stage, born.get(eid, stage))
    removed: dict[int, str] = {}
    for st in stages:
        for rem in st.remove_element_records:
            gone = (rem.elements if rem.pg is None
                    else expand_pg_to_elements(fem, rem.pg).eids.tolist())
            for eid in gone:
                removed.setdefault(int(eid), str(st.name))

    want = np.asarray(sorted(set(face_nodes)), dtype=np.int64)
    out = _Solids([], [], [], [], {})
    for group in fem.elements:
        if int(group.dim) != 3:
            continue
        conn = np.asarray(group.connectivity, dtype=np.int64)
        code = int(group.type_code)
        if code not in _SOLID_CORNERS:
            raise BridgeError(
                f"ASDEmbeddedNodeElement: the model holds {group.type_name} "
                f"solids (Gmsh type {code}), whose corners are not known "
                "here, so a tie on a face that is not horizontal cannot "
                "take its fourth node. Use enforce='equation'."
            )
        corners = conn[:, :_SOLID_CORNERS[code]]
        hit = np.flatnonzero(np.isin(corners, want).sum(axis=1) >= 3)
        for i in hit.tolist():
            eid = int(group.ids[i])
            if eid not in born:
                continue           # meshed, but no element of the model
            row = len(out.eids)
            out.eids.append(eid)
            out.corners.append([int(n) for n in corners[i]])
            out.born.append(born[eid])
            out.removed.append(removed.get(eid))
            for n in out.corners[row]:
                out.at_node.setdefault(n, set()).add(row)
    return out


class _NoFourthNode(BridgeError):
    """No solid gives a tie its fourth node."""


class EmbeddedHosts:
    """The retained nodes of every ``ASDEmbeddedNodeElement`` of one emit.

    Made once per tag plan (:func:`embedded_hosts`), so every rank and
    every route of that plan writes the same nodes.
    """

    def __init__(self, tag_plan: "TagPlan") -> None:
        self._tag_plan = tag_plan
        self._fem: "FEMData" = tag_plan.mp_elements.planned().fem
        self._fourth: dict[int, list[int]] = {}
        self._solids: _Solids | None = None
        recs, tris = [], []
        for line in tag_plan.mp_elements.planned().lines:
            if line.verb != "embeddedNode":
                continue
            tri = _embedded_retained_nodes(line.record)
            if len(tri) == 3:
                recs.append(line.record)
                tris.append(tri)
        #: ``id(record) -> (record, triangle)`` of the lines that take a
        #: fourth node: the triangle branch would get them wrong, or their
        #: slave is off the plane of a triangle that is not horizontal.
        self._to_change: dict[int, tuple[Any, list[int]]] = {}
        #: Those of them that the triangle branch would get wrong.
        self._wrong: set[int] = set()
        #: ``id(record) -> stage`` of the records a stage claims.
        self._stage: dict[int, int] = {}
        if not recs:
            return
        self._xyz = _Coords(self._fem)
        faces = self._xyz(tris)
        slaves = self._xyz([int(r.slave_node) for r in recs])
        # ``~(<=)``: a triangle with no area (nan) is not right either.
        wrong = ~(triangle_weight_error(faces, slaves) <= WEIGHT_TOL)
        for i in np.flatnonzero(
                wrong | (_off_plane(faces, slaves) > WEIGHT_TOL)).tolist():
            self._to_change[id(recs[i])] = (recs[i], tris[i])
        self._wrong.update(id(recs[i]) for i in np.flatnonzero(wrong).tolist())
        for i, st in enumerate(planned_stage_records(tag_plan)):
            for own in st.stage_constraint_records:
                for row in (own, *getattr(own, "slave_records", ())):
                    self._stage.setdefault(id(row), i)

    @property
    def any_fourth(self) -> bool:
        """True when a line may take a fourth node."""
        return bool(self._to_change)

    def retained(
        self, rec: "InterpolationRecord",
        ndf_of: "Callable[[int], int] | None",
    ) -> list[int]:
        """The ``$Rnode`` list of ``rec``: its own nodes
        (:func:`_embedded_retained_nodes`), and the fourth one where the
        triangle branch would use wrong weights or the slave is off the
        plane of a triangle that is not horizontal.

        Without a solid that can give the node, a line with wrong weights
        raises. A line whose weights are right as it is keeps its three
        nodes and ties the slave to its foot on the face.

        ``ndf_of`` gives a node's DOF count. With ``-rot`` and a slave of
        6 DOFs the element works in the axes of the triangle
        (``TRI_3D_UR``), which is right on every plane, so that line stays;
        with fewer DOFs it ignores ``-rot``.
        """
        nodes = _embedded_retained_nodes(rec)
        if id(rec) not in self._to_change:
            return nodes
        if rec.rotational:
            if ndf_of is None:
                raise BridgeError(
                    f"{self._name(rec)}: this emit does not know the DOFs of "
                    f"slave node {rec.slave_node}, so it cannot tell which "
                    "branch of the ASDEmbeddedNodeElement -rot takes."
                )
            if ndf_of(int(rec.slave_node)) == 6:
                return nodes
        found = self._fourth.get(id(rec))
        if found is None:
            try:
                found = self._with_fourth(rec, nodes)
            except _NoFourthNode as err:
                if id(rec) in self._wrong:
                    if ndf_of is not None and ndf_of(int(rec.slave_node)) == 6:
                        raise _NoFourthNode(
                            f"{err} But 'equation' ties translations only, "
                            "and this slave has 6 DOFs. To tie its rotations "
                            "too, set rotational=True and leave enforce as "
                            "it is: that form needs no solid.") from None
                    raise
                found = nodes
            self._fourth[id(rec)] = found
        return list(found)

    def _with_fourth(
        self, rec: "InterpolationRecord", tri: list[int],
    ) -> list[int]:
        """``tri`` and the corner that gives the best shaped tetrahedron,
        among the solids that hold ``tri``, exist when the tie is written
        and stay to the end. ``tri`` is turned so the volume is positive:
        the element scales its penalty with the cube root of the signed
        volume."""
        if self._solids is None:
            self._solids = _solids_behind(
                self._tag_plan, self._fem,
                (n for _r, t in self._to_change.values() for n in t))
        solids = self._solids
        stage = self._stage.get(id(rec), -1)   # -1: before the stages
        rows = set.intersection(*(solids.at_node.get(n, set()) for n in tri))
        if not rows:
            raise self._refusal(rec, tri, "no solid element is behind the face")
        usable = [r for r in rows
                  if solids.born[r] <= stage and solids.removed[r] is None]
        if not usable:
            why = "; ".join(
                f"solid {solids.eids[r]} "
                + (f"is removed in stage {solids.removed[r]!r}"
                   if solids.born[r] <= stage
                   else "is activated in a later stage")
                for r in sorted(rows))
            raise self._refusal(
                rec, tri, "no solid behind the face is there from the tie to "
                f"the end of the analysis ({why})")
        corners = sorted(
            {n for r in usable for n in solids.corners[r]} - set(tri))
        xyz = self._xyz(tri)
        quality = [_tet_quality(xyz, x) for x in self._xyz(corners)]
        # Rounded, then the lowest id: equal corners of a brick stay equal.
        best = min(range(len(corners)),
                   key=lambda i: (-round(abs(quality[i]), 6), corners[i]))
        if abs(quality[best]) < _FLAT:
            raise self._refusal(rec, tri, "the solid behind the face is flat")
        n0, n1, n2 = tri
        return ([n0, n1, n2, corners[best]] if quality[best] > 0.0
                else [n0, n2, n1, corners[best]])

    def _name(self, rec: "InterpolationRecord") -> str:
        """How a message names the tie of ``rec``. A ``tied_contact`` row
        has no name of its own; its parent has."""
        name = rec.name
        kind = str(rec.kind)
        if not name:
            pools: list[Any] = list(
                getattr(self._fem.elements, "constraints", None) or ())
            for st in planned_stage_records(self._tag_plan):
                pools += st.stage_constraint_records
            for own in pools:
                if any(s is rec for s in getattr(own, "slave_records", ())):
                    name, kind = own.name, str(own.kind)
                    break
        return f"{kind} {name!r}" if name else f"{kind} (no name)"

    def _refusal(
        self, rec: "InterpolationRecord", tri: list[int], why: str,
    ) -> _NoFourthNode:
        from apeGmsh._kernel.records._kinds import ConstraintKind

        how = ("Declare it as g.constraints.tie(<face>, <nodes>, "
               "enforce='equation')"
               if rec.kind == ConstraintKind.EMBEDDED
               else "Set enforce='equation' on it")
        return _NoFourthNode(
            f"{self._name(rec)}: slave node {int(rec.slave_node)} is tied to "
            f"the triangle of nodes {tri}, which is not horizontal. On such "
            "a triangle the OpenSees ASDEmbeddedNodeElement uses wrong "
            "weights unless it gets a fourth node from a solid behind the "
            f"face, and {why}. {how}: it writes the weights itself and is "
            "exact on every plane (#3547)."
        )


def embedded_hosts(tag_plan: "TagPlan") -> EmbeddedHosts:
    """The :class:`EmbeddedHosts` of ``tag_plan``, made on the first call."""
    memo = tag_plan.mp_elements.planned().hosts_memo
    if not memo:
        memo.append(EmbeddedHosts(tag_plan))
    return cast(EmbeddedHosts, memo[0])
