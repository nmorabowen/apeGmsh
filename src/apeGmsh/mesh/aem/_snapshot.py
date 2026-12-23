"""The mesh snapshot plus one node per block and one line cell per interface.

The bridge emits, archives and loads what its snapshot holds, so blocks enter
the model as ordinary nodes and interfaces as ordinary two-node cells
(ADR 0146 D1, D3). Nothing the mesh already had changes.
"""
from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

import numpy as np

from .._element_types import ElementGroup, make_type_info
from .._group_set import PhysicalGroupSet

if TYPE_CHECKING:
    from apeGmsh.mesh.FEMData import FEMData

    from ._graph import BlockGraph

_LINE2 = 1  # gmsh code of the two-node line


def last_node_tag(fem: FEMData) -> int:
    """The largest node tag in use, the nodes constraints add included."""
    last = int(np.asarray(fem.nodes.ids, dtype=np.int64).max())
    records = (*fem.nodes.constraints, *fem.elements.constraints, *fem.elements.interfaces)
    for record in records:
        added = list(getattr(record, "phantom_nodes", None) or ())
        one = getattr(record, "phantom_node", None)
        if one is not None:
            added.append(one)
        last = max([last, *(int(n) for n in added)])
    return last


def _longer(stream: Any, count: int, fill: Any) -> Any:
    if stream is None:
        return None
    return np.concatenate([stream, np.full(count, fill, dtype=stream.dtype)])


def _with_group(
    groups: PhysicalGroupSet, dim: int, tag: int, info: dict[str, Any],
) -> PhysicalGroupSet:
    held = dict(groups._groups)
    held[(dim, tag)] = info
    return PhysicalGroupSet(held)


def fem_with_blocks(fem: FEMData, graph: BlockGraph, name: str) -> FEMData:
    """``fem`` with the blocks of ``graph`` as nodes and its interfaces as cells.

    ``name`` becomes a physical group on both sides: ``pg=name`` selects the
    block nodes, or the interface cells. The input is not modified.
    """
    if name in fem.nodes.physical.names() or name in fem.elements.physical.names():
        raise ValueError(f"{name!r} already names a physical group; give the AEM blocks another "
                         "name")
    tags = np.asarray(graph.block_tags, dtype=np.int64)
    ids = np.asarray(fem.nodes.ids, dtype=np.int64)
    if np.isin(tags, ids).any():
        raise ValueError("block tags repeat mesh node ids")
    xyz = np.column_stack([graph.centroids, np.zeros(len(tags))])

    nodes = copy.copy(fem.nodes)
    nodes._ids = np.concatenate([fem.nodes._ids, tags.astype(fem.nodes._ids.dtype)])
    nodes._coords = np.concatenate([fem.nodes._coords, xyz])
    nodes._id_to_idx = None
    nodes._ndf = _longer(fem.nodes._ndf, len(tags), 0)
    nodes._module_label = _longer(fem.nodes._module_label, len(tags), "")
    nodes._provenance = _longer(fem.nodes._provenance, len(tags), 0)

    # One free tag for both sides, so the two halves are one group.
    taken = [t for d, t in (*fem.nodes.physical.get_all(), *fem.elements.physical.get_all())
             if d == 1]
    tag = max(taken, default=0) + 1
    info: dict[str, Any] = {"name": name, "node_ids": tags, "node_coords": xyz}

    elements = copy.copy(fem.elements)
    elements._cached_ids = None
    elements._id_to_idx = None
    eids = np.asarray(graph.interface_tags, dtype=np.int64)
    if len(eids):
        conn = tags[graph.interface_blocks]
        old = fem.elements._groups.get(_LINE2)
        if old is not None:
            conn = np.concatenate([np.asarray(old.connectivity, dtype=np.int64), conn])
            all_ids = np.concatenate([np.asarray(old.ids, dtype=np.int64), eids])
        else:
            all_ids = eids
        elements._groups = {**fem.elements._groups, _LINE2: ElementGroup(
            element_type=make_type_info(code=_LINE2, gmsh_name="Line 2", dim=1, order=1, npe=2,
                                        count=len(all_ids)),
            ids=all_ids, connectivity=conn)}
        for stream, fill, dtype in (("_module_label", "", object), ("_entity", -1, np.int32)):
            held = getattr(fem.elements, stream)
            if held is None:
                continue
            before = held.get(_LINE2)
            if before is None:
                before = np.full(len(all_ids) - len(eids), fill, dtype=dtype)
            setattr(elements, stream, {**held, _LINE2: _longer(before, len(eids), fill)})
        info["element_ids"] = eids
    nodes.physical = _with_group(fem.nodes.physical, 1, tag, info)
    elements.physical = (
        nodes.physical if fem.elements.physical is fem.nodes.physical
        else _with_group(fem.elements.physical, 1, tag, info))

    out = fem._replaced(nodes=nodes, elements=elements)
    mesh = copy.copy(fem.info)
    mesh.n_nodes = len(nodes._ids)
    mesh.n_elems = int(fem.info.n_elems) + len(eids)
    mesh.types = [g.element_type for g in elements._groups.values()]
    out.info = mesh
    return out
