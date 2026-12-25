"""Cut a :class:`FEMData` down to a set of nodes and elements, keeping every id.

The neutral half of :meth:`OpenSeesModel.submodel`: the caller decides which
nodes and FEM elements stay, and this rebuilds the broker with only those,
every node and element id unchanged. A physical group or label keeps its
name and loses the members that were cut; a nodal load, a reinforce tie or
a rebar segment stays only when every node it names stays.

A stream this cut does not know how to restrict (constraints, SPs, masses,
element loads, embed ties, contacts, interfaces, a mesh selection, a
partitioned mesh) refuses by name rather than carry rows that name nodes
the subset no longer has.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Iterable
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .FEMData import FEMData


def _refuse_unsupported(fem: "FEMData") -> None:
    n, e = fem.nodes, fem.elements
    streams = {
        "nodes.constraints": len(n.constraints),
        "nodes.sp": len(n.sp),
        "nodes.masses": len(n.masses),
        "elements.constraints": len(e.constraints),
        "elements.loads": len(e.loads),
        "elements.embed_ties": len(e.embed_ties),
        "elements.contacts": len(e.contacts),
        "elements.contact_planes": len(e.contact_planes),
        "elements.interfaces": len(e.interfaces),
    }
    held = [f"{k} ({v})" for k, v in streams.items() if v]
    if fem.mesh_selection is not None and fem.mesh_selection.get_all():
        held.append("mesh_selection")
    if n.partitions or e.partitions:
        held.append("partitions")
    if held:
        raise NotImplementedError(
            "submodel: the model holds streams a submodel cannot cut yet: "
            + ", ".join(held) + ". Only nodes, elements, physical groups, "
            "labels, nodal loads, reinforce ties and rebar elements are cut."
        )


def _cut_groups(groups: dict, keep_nodes: set[int], keep_elems: set[int]) -> dict:
    """Each ``{(dim, tag): info}`` group restricted to the kept members."""
    out: dict = {}
    for key, info in groups.items():
        new = dict(info)
        ids = np.asarray(info["node_ids"], dtype=np.int64)
        m = np.fromiter((int(i) in keep_nodes for i in ids), bool, len(ids))
        new["node_ids"] = ids[m]
        new["node_coords"] = np.asarray(info["node_coords"], dtype=np.float64)[m]
        if "element_ids" in info:
            eids = np.asarray(info["element_ids"], dtype=np.int64)
            new["element_ids"] = eids[np.fromiter(
                (int(i) in keep_elems for i in eids), bool, len(eids))]
        if "groups" in info:
            tg = {}
            for etype, g in info["groups"].items():
                gids = np.asarray(g["ids"], dtype=np.int64)
                gm = np.fromiter((int(i) in keep_elems for i in gids), bool, len(gids))
                if gm.any():
                    tg[etype] = {**g, "ids": gids[gm], "conn": np.asarray(g["conn"])[gm]}
            new["groups"] = tg
        if "connectivity" in info and "element_ids" in info:
            eids = np.asarray(info["element_ids"], dtype=np.int64)
            em = np.fromiter((int(i) in keep_elems for i in eids), bool, len(eids))
            new["connectivity"] = np.asarray(info["connectivity"], dtype=object)[em]
        out[key] = new
    return out


def fem_subset(
    fem: "FEMData",
    keep_nodes: Iterable[int],
    keep_elements: Iterable[int],
    *,
    boundary: Iterable[int] = (),
    boundary_name: str | None = None,
) -> "FEMData":
    """``fem`` with only ``keep_nodes`` and ``keep_elements``, ids unchanged.

    ``boundary`` (a subset of ``keep_nodes``) becomes a node-only label
    named ``boundary_name`` when one is given.
    """
    from .FEMData import (
        ElementComposite,
        ElementGroup,
        FEMData,
        MeshInfo,
        NodeComposite,
        _compute_bandwidth,
    )
    from ._group_set import LabelSet, PhysicalGroupSet

    _refuse_unsupported(fem)
    kn = {int(i) for i in keep_nodes}
    ke = {int(i) for i in keep_elements}
    bnd = sorted(int(i) for i in boundary)
    if not set(bnd) <= kn:
        raise ValueError("submodel: every boundary node must be a kept node")

    n, e = fem.nodes, fem.elements
    ids = np.asarray(n.ids, dtype=np.int64)
    nmask = np.fromiter((int(i) in kn for i in ids), bool, len(ids))
    missing = kn - set(ids.tolist())
    if missing:
        raise ValueError(f"submodel: {len(missing)} kept nodes are not FEM nodes "
                         f"(e.g. {sorted(missing)[:5]})")

    def sliced(a):
        return None if a is None else np.asarray(a)[nmask]

    coords = np.asarray(n.coords)[nmask]
    n_groups = _cut_groups(n.physical._groups, kn, ke)
    n_labels = _cut_groups(n.labels._groups, kn, ke)
    if boundary_name:
        if any(info.get("name") == boundary_name for info in n_labels.values()):
            raise ValueError(f"submodel: a label named {boundary_name!r} already exists")
        tag = 1 + max((t for (d, t) in n_labels if d == 0), default=0)
        idx = {int(i): k for k, i in enumerate(ids)}
        n_labels[(0, tag)] = {
            "name": boundary_name,
            "node_ids": np.asarray(bnd, dtype=np.int64),
            "node_coords": np.asarray(n.coords)[[idx[i] for i in bnd]].reshape(-1, 3),
        }
    physical = PhysicalGroupSet(n_groups)
    labels = LabelSet(n_labels)

    loads = [r for r in n.loads if int(r.node_id) in kn]
    part_node_map = {k: {i for i in v if int(i) in kn}
                     for k, v in (n._part_node_map or {}).items()}
    nodes = NodeComposite(
        node_ids=ids[nmask], node_coords=coords, physical=physical,
        labels=labels, loads=loads, part_node_map=part_node_map,
        ndf=sliced(n._ndf), module_label=sliced(n._module_label),
        provenance=sliced(n._provenance),
    )

    groups: dict[int, ElementGroup] = {}
    mlabel: dict = {}
    entity: dict = {}
    for code, g in e._groups.items():
        gids = np.asarray(g.ids, dtype=np.int64)
        gm = np.fromiter((int(i) in ke for i in gids), bool, len(gids))
        if not gm.any():
            continue
        groups[code] = ElementGroup(element_type=g.element_type, ids=gids[gm],
                                    connectivity=np.asarray(g.connectivity)[gm])
        if e._module_label is not None and code in e._module_label:
            mlabel[code] = np.asarray(e._module_label[code])[gm]
        if e._entity is not None and code in e._entity:
            entity[code] = np.asarray(e._entity[code])[gm]

    def all_kept(nodes_: Iterable[int]) -> bool:
        return all(int(x) in kn for x in nodes_)

    # A tie stays only when every node it names stays, its yield-penetration
    # bar neighbours included.
    ties = [t for t in e.reinforce_ties
            if all_kept([t.rebar_node, *t.host_nodes,
                         *getattr(t, "bar_nodes", ())])]  # apegmsh-lint: getattr-undefined-ok a tie record of the yield-penetration branch carries bar_nodes; others have none
    rebar = []
    for r in e.rebar_elements:
        segs = tuple(s for s in r.connectivity if all_kept(s))
        if segs:
            rebar.append(dataclasses.replace(r, connectivity=segs))
    part_elem_map = {k: {i for i in v if int(i) in ke}
                     for k, v in (e._part_elem_map or {}).items()}
    # The element side keeps its own group sets (they carry element ids).
    elements = ElementComposite(
        groups=groups,
        physical=PhysicalGroupSet(_cut_groups(e.physical._groups, kn, ke)),
        labels=LabelSet(_cut_groups(e.labels._groups, kn, ke)),
        part_elem_map=part_elem_map, module_label=mlabel or None,
        reinforce_ties=ties, rebar_elements=rebar, entity=entity or None,
    )
    info = MeshInfo(
        n_nodes=int(nmask.sum()),
        n_elems=int(sum(len(g) for g in groups.values())),
        bandwidth=_compute_bandwidth(groups),
        types=[g.element_type for g in groups.values()],
    )
    out = FEMData(nodes=nodes, elements=elements, info=info,
                  session_id=fem.session_id, model_name=fem.model_name,
                  units=getattr(fem, "units", None))
    out.provenance = fem.provenance
    return out

