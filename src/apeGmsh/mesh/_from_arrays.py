"""``FEMData.from_arrays``: a FEMData from plain arrays, with no gmsh (ADR 0139 D1).

Every producer that is not gmsh (the voxel producer, an imported mesh, a test
fixture) builds its snapshot here, so the result is the same object a
``from_gmsh`` extraction gives: it round-trips through ``to_h5``/``from_h5``
and the ``apeSees`` bridge reads it like any other.

Ids:

* node ids are ``node_ids`` when given, else ``1..N`` in row order;
* element ids run ``1..E`` across the ``elements`` mapping, in its order;
* connectivity holds **node ids**, not row indices.

Groups become physical groups, the solver-facing named sets
(``fem.elements.select(pg=...)``, ``ops.fix(pg=...)``):

* ``groups`` maps a name to element ids; the group takes the elements'
  dimension;
* ``node_groups`` maps a name to node ids; it is a dimension-0 group (a set of
  nodes with no elements, as a gmsh point group is);
* ``materials`` gives one label per element; each distinct label ``m`` becomes
  the element group ``mat_<m>``.

Per-node ``ndf`` is not taken: the bridge infers it from the elements declared
on each node (ADR 0048), as it does for ``from_gmsh`` and ``from_msh``.
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from .FEMData import FEMData

__all__ = ["fem_from_arrays"]

#: alias shape prefix -> gmsh element name stem (``"hex"`` + 8 -> ``"Hexahedron 8"``).
_GMSH_STEM = {
    "point": "Point", "line": "Line", "tri": "Triangle", "quad": "Quadrilateral",
    "tet": "Tetrahedron", "hex": "Hexahedron", "prism": "Prism", "pyramid": "Pyramid",
}
_INT32_MAX = int(np.iinfo(np.int32).max)
_LABEL_OK = re.compile(r"^[A-Za-z0-9_.+-]+$")


def _type_for(alias: str) -> tuple[int, str, int, int, int]:
    """``(code, gmsh_name, dim, order, npe)`` for a known alias such as ``"hex8"``."""
    from ._element_types import _KNOWN_ALIASES, TOPOLOGY_BY_CODE

    codes = {a: c for c, a in _KNOWN_ALIASES.items()}
    if alias not in codes:
        raise ValueError(
            f"FEMData.from_arrays: unknown element type {alias!r}; use one of "
            f"{sorted(codes)}")
    code = codes[alias]
    topo = TOPOLOGY_BY_CODE[code]
    shape = alias.rstrip("0123456789")
    order = 1 if topo.npe == topo.n_corner else 2
    if alias in ("line4", "tri10", "tet20", "quad16", "hex64", "tri9"):
        order = 3
    return code, f"{_GMSH_STEM[shape]} {topo.npe}", topo.dim, order, topo.npe


def _ids(name: str, values: Any) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"FEMData.from_arrays: {name} must be 1-D, got shape {arr.shape}")
    if arr.size and not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"FEMData.from_arrays: {name} must hold integers, got {arr.dtype}")
    return arr.astype(np.int64)


def fem_from_arrays(
    cls: Any,
    nodes: Any,
    elements: Mapping[str, Any],
    *,
    node_ids: Sequence[int] | np.ndarray | None = None,
    groups: Mapping[str, Any] | None = None,
    node_groups: Mapping[str, Any] | None = None,
    materials: Sequence[Any] | np.ndarray | None = None,
    units: Any = None,
    model_name: str = "",
) -> FEMData:
    from ._element_types import ElementGroup, make_type_info
    from ._group_set import LabelSet, PhysicalGroupSet
    from .FEMData import ElementComposite, MeshInfo, NodeComposite, _compute_bandwidth

    # ── nodes ────────────────────────────────────────────────────
    xyz = np.asarray(nodes, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] not in (2, 3) or xyz.shape[0] < 1:
        raise ValueError(f"FEMData.from_arrays: nodes must be (N, 2) or (N, 3) with "
                         f"N >= 1, got shape {xyz.shape}")
    if not np.all(np.isfinite(xyz)):
        raise ValueError("FEMData.from_arrays: nodes hold non-finite coordinates")
    if xyz.shape[1] == 2:
        xyz = np.hstack([xyz, np.zeros((xyz.shape[0], 1))])
    n_nodes = xyz.shape[0]
    if node_ids is None:
        nid = np.arange(1, n_nodes + 1, dtype=np.int64)
    else:
        nid = _ids("node_ids", node_ids)
        if nid.shape != (n_nodes,):
            raise ValueError(f"FEMData.from_arrays: node_ids has {nid.size} entries for "
                             f"{n_nodes} nodes")
        if np.unique(nid).size != n_nodes:
            raise ValueError("FEMData.from_arrays: node_ids are not unique")
    if nid.min() < 1 or nid.max() > _INT32_MAX:
        raise ValueError(f"FEMData.from_arrays: node ids must lie in [1, {_INT32_MAX}]")
    order = np.argsort(nid, kind="stable")
    sorted_ids = nid[order]

    def rows_of(name: str, ids: np.ndarray) -> np.ndarray:
        pos = np.searchsorted(sorted_ids, ids)
        pos = np.clip(pos, 0, n_nodes - 1)
        bad = sorted_ids[pos] != ids
        if bad.any():
            raise ValueError(f"FEMData.from_arrays: {name} names node ids that are not "
                             f"nodes, e.g. {np.unique(ids[bad])[:5].tolist()}")
        return order[pos]

    # ── elements ─────────────────────────────────────────────────
    if not isinstance(elements, Mapping) or not elements:
        raise ValueError("FEMData.from_arrays: elements must be a non-empty mapping "
                         "{type alias: (E, npe) connectivity}, e.g. {'hex8': conn}")
    el_groups: dict[int, ElementGroup] = {}
    infos = []
    dims: set[int] = set()
    next_id = 1
    for alias, conn_in in elements.items():
        code, gname, dim, ordr, npe = _type_for(str(alias))
        conn = np.asarray(conn_in)
        if conn.ndim != 2 or conn.shape[1] != npe or conn.shape[0] < 1:
            raise ValueError(f"FEMData.from_arrays: {alias} connectivity must be "
                             f"(E, {npe}) with E >= 1, got shape {conn.shape}")
        if not np.issubdtype(conn.dtype, np.integer):
            raise ValueError(f"FEMData.from_arrays: {alias} connectivity must hold "
                             f"integer node ids, got {conn.dtype}")
        conn = conn.astype(np.int64)
        rows_of(f"{alias} connectivity", conn.ravel())
        count = conn.shape[0]
        info = make_type_info(code=code, gmsh_name=gname, dim=dim, order=ordr, npe=npe,
                              count=count)
        infos.append(info)
        el_groups[code] = ElementGroup(
            element_type=info,
            ids=np.arange(next_id, next_id + count, dtype=np.int64),
            connectivity=conn)
        dims.add(dim)
        next_id += count
    n_elems = next_id - 1
    if n_elems > _INT32_MAX:
        raise ValueError(f"FEMData.from_arrays: more than {_INT32_MAX} elements")

    all_eids = np.arange(1, n_elems + 1, dtype=np.int64)
    eid_dim = np.empty(n_elems, dtype=np.int64)
    for g in el_groups.values():
        eid_dim[g.ids - 1] = g.element_type.dim

    def element_nodes(eids: np.ndarray) -> np.ndarray:
        parts = []
        for g in el_groups.values():
            m = np.isin(g.ids, eids, assume_unique=True)
            if m.any():
                parts.append(g.connectivity[m].ravel())
        return np.unique(np.concatenate(parts))

    # ── physical groups ──────────────────────────────────────────
    pg: dict[tuple[int, int], dict[str, Any]] = {}
    next_tag: dict[int, int] = {}
    seen: set[str] = set()

    def add(name: str, dim: int, node_set: np.ndarray, eids: np.ndarray | None) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"FEMData.from_arrays: group name {name!r} is empty")
        if name in seen:
            raise ValueError(f"FEMData.from_arrays: group name {name!r} is used twice")
        seen.add(name)
        tag = next_tag.get(dim, 0) + 1
        next_tag[dim] = tag
        info: dict[str, Any] = {
            "name": name, "node_ids": node_set,
            "node_coords": xyz[rows_of(f"group {name!r}", node_set)],
        }
        if eids is not None:
            info["element_ids"] = eids
        pg[(dim, tag)] = info

    elem_sets: list[tuple[str, np.ndarray]] = []
    for name, ids_in in (groups or {}).items():
        elem_sets.append((name, _ids(f"group {name!r}", ids_in)))
    if materials is not None:
        mats = np.asarray(materials)
        if mats.shape != (n_elems,):
            raise ValueError(f"FEMData.from_arrays: materials needs one label per element "
                             f"({n_elems}), got shape {mats.shape}")
        for m in np.unique(mats):
            label = str(m.item() if hasattr(m, "item") else m)
            if not _LABEL_OK.match(label):
                raise ValueError(f"FEMData.from_arrays: material label {label!r} may hold "
                                 "only letters, digits and _.+-")
            elem_sets.append((f"mat_{label}", all_eids[mats == m]))
    for name, eids in elem_sets:
        eids = np.unique(eids)
        if eids.size == 0:
            raise ValueError(f"FEMData.from_arrays: group {name!r} has no elements")
        if eids[0] < 1 or eids[-1] > n_elems:
            raise ValueError(f"FEMData.from_arrays: group {name!r} names element ids "
                             f"outside 1..{n_elems}")
        gdims = np.unique(eid_dim[eids - 1])
        if gdims.size != 1:
            raise ValueError(f"FEMData.from_arrays: group {name!r} spans element "
                             f"dimensions {gdims.tolist()}; a physical group has one")
        add(name, int(gdims[0]), element_nodes(eids), eids)
    for name, ids_in in (node_groups or {}).items():
        nset = np.unique(_ids(f"node group {name!r}", ids_in))
        if nset.size == 0:
            raise ValueError(f"FEMData.from_arrays: node group {name!r} is empty")
        add(name, 0, nset, None)

    physical = PhysicalGroupSet(pg)
    labels = LabelSet({})
    node_comp = NodeComposite(node_ids=nid, node_coords=xyz, physical=physical,
                              labels=labels)
    elem_comp = ElementComposite(groups=el_groups, physical=physical, labels=labels)
    info = MeshInfo(n_nodes=n_nodes, n_elems=n_elems,
                    bandwidth=_compute_bandwidth(el_groups), types=infos)
    return cls(nodes=node_comp, elements=elem_comp, info=info, units=units,
               model_name=model_name)
