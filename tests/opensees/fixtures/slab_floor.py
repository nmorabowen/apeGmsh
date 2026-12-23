"""A one-floor frame with a meshed, load-only slab and a rigid diaphragm.

The case of the geometry-node contract (``/opensees/geometry_nodes``): the
slab is a 3x3 grid of tri3 cells carried by a tributary ``LadrunoMembrane``
(no stiffness, no DOFs), so its four interior grid points are mesh nodes the
deck never declares; the floor is a rigid diaphragm whose master sits apart,
at the centre of mass.

Node layout (slab at z = 3, grid spacing 2)::

    13 -- 14 -- 15 -- 16
    |     |     |     |
    9 --- 10 -- 11 -- 12        interior: 6, 7, 10, 11
    |     |     |     |
    5 --- 6 --- 7 --- 8
    |     |     |     |
    1 --- 2 --- 3 --- 4

Columns run from base nodes 21..24 (z = 0) to the slab corners 1, 4, 13, 16;
perimeter beams join consecutive boundary nodes; the diaphragm master is
node 30 at (3.1, 2.9, 3), and its slaves are the twelve boundary nodes.
"""
from __future__ import annotations

import numpy as np

from apeGmsh._kernel.payloads import ElementGroup
from apeGmsh._kernel.records._constraints import NodeGroupRecord
from apeGmsh._kernel.records._kinds import ConstraintKind
from apeGmsh.mesh._element_types import make_type_info
from apeGmsh.mesh._group_set import LabelSet, PhysicalGroupSet
from apeGmsh.mesh.FEMData import ElementComposite, FEMData, MeshInfo, NodeComposite

#: The slab grid points no element but the membrane touches.
SLAB_INTERIOR = (6, 7, 10, 11)
#: The boundary loop of the slab, in order: the beams' nodes and the diaphragm's slaves.
SLAB_BOUNDARY = (1, 2, 3, 4, 8, 12, 16, 15, 14, 13, 9, 5)
MASTER = 30
CORNERS = (1, 4, 13, 16)
BASES = (21, 22, 23, 24)
Z = 3.0


def slab_floor_fem(*, diaphragm: bool = True) -> FEMData:
    """The fixture model (see the module docstring); ``diaphragm=False`` drops the constraint."""
    grid = {4 * j + i + 1: (2.0 * i, 2.0 * j, Z) for j in range(4) for i in range(4)}
    coords_by_id = dict(grid)
    for b, c in zip(BASES, CORNERS):
        x, y, _ = grid[c]
        coords_by_id[b] = (x, y, 0.0)
    coords_by_id[MASTER] = (3.1, 2.9, Z)
    ids = np.array(sorted(coords_by_id), dtype=np.int64)
    coords = np.array([coords_by_id[int(i)] for i in ids], dtype=np.float64)

    def at(tags: "tuple[int, ...] | list[int]") -> np.ndarray:
        return coords[np.searchsorted(ids, np.asarray(tags, dtype=np.int64))]

    tris: list[tuple[int, int, int]] = []
    for j in range(3):
        for i in range(3):
            a = 4 * j + i + 1
            tris += [(a, a + 1, a + 5), (a, a + 5, a + 4)]
    tri_conn = np.array(tris, dtype=np.int64)
    tri_ids = np.arange(301, 301 + len(tris), dtype=np.int64)
    loop = SLAB_BOUNDARY
    beam_conn = np.array([(loop[k], loop[(k + 1) % len(loop)]) for k in range(len(loop))], dtype=np.int64)
    col_conn = np.array(list(zip(BASES, CORNERS)), dtype=np.int64)
    line_conn = np.vstack([col_conn, beam_conn])
    col_ids = np.arange(101, 101 + len(col_conn), dtype=np.int64)
    beam_ids = np.arange(201, 201 + len(beam_conn), dtype=np.int64)
    line_ids = np.concatenate([col_ids, beam_ids])

    line_info = make_type_info(code=1, gmsh_name="Line 2", dim=1, order=1, npe=2, count=len(line_ids))
    tri_info = make_type_info(code=2, gmsh_name="Triangle 3", dim=2, order=1, npe=3, count=len(tri_ids))

    def node_pg(name: str, tags: "tuple[int, ...]") -> dict:
        return {"name": name, "node_ids": np.array(tags, dtype=np.int64), "node_coords": at(tags)}

    def elem_pg(name: str, code: int, eids: np.ndarray, conn: np.ndarray) -> dict:
        tags = tuple(int(t) for t in np.unique(conn))
        return {**node_pg(name, tags), "element_types": [code], "element_ids": eids, "connectivity": conn}

    constraints = []
    if diaphragm:
        constraints.append(NodeGroupRecord(
            kind=ConstraintKind.RIGID_DIAPHRAGM, master_node=MASTER,
            slave_nodes=list(SLAB_BOUNDARY), dofs=[1, 2, 6],
            plane_normal=np.array([0.0, 0.0, 1.0]), name="floor"))
    nodes = NodeComposite(
        node_ids=ids,
        node_coords=coords,
        physical=PhysicalGroupSet({
            (0, 1): node_pg("Base", BASES),
            (0, 2): node_pg("Master", (MASTER,)),
            (0, 3): node_pg("Floor", SLAB_BOUNDARY),
        }),
        labels=LabelSet({}),
        constraints=constraints,
    )
    elements = ElementComposite(
        groups={
            1: ElementGroup(element_type=line_info, ids=line_ids, connectivity=line_conn),
            2: ElementGroup(element_type=tri_info, ids=tri_ids, connectivity=tri_conn),
        },
        physical=PhysicalGroupSet({
            (1, 1): elem_pg("Cols", 1, col_ids, col_conn),
            (1, 2): elem_pg("Beams", 1, beam_ids, beam_conn),
            (2, 3): elem_pg("Slab", 2, tri_ids, tri_conn),
        }),
        labels=LabelSet({}),
    )
    info = MeshInfo(n_nodes=len(ids), n_elems=len(line_ids) + len(tri_ids), bandwidth=0, types=[line_info, tri_info])
    return FEMData(nodes=nodes, elements=elements, info=info)


def slab_floor_ops(fem: "FEMData | None" = None):
    """``apeSees`` over :func:`slab_floor_fem`: elastic columns and beams, the tributary membrane, fixed bases."""
    from apeGmsh.opensees import apeSees

    fem = fem if fem is not None else slab_floor_fem()
    ops = apeSees(fem)
    ops.model(ndm=3, ndf=6)
    cols_t = ops.geomTransf.Linear(vecxz=(1.0, 0.0, 0.0))
    beams_t = ops.geomTransf.Linear(vecxz=(0.0, 0.0, 1.0))
    ops.element.elasticBeamColumn(pg="Cols", transf=cols_t, A=0.1, E=30e9, Iz=1e-3, Iy=1e-3, G=12e9, J=1e-4)
    beams = ops.element.elasticBeamColumn(pg="Beams", transf=beams_t, A=0.1, E=30e9, Iz=1e-3, Iy=1e-3, G=12e9, J=1e-4)
    ops.element.LadrunoMembrane(pg="Slab", frames=beams, method="tributary")
    ops.fix(pg="Base", dofs=(1, 1, 1, 1, 1, 1))
    # The master is attached to no element: hold what the diaphragm does not tie (#1333).
    ops.fix(pg="Master", dofs=(0, 0, 1, 1, 1, 0))
    ops.constraints.Transformation()
    return ops
