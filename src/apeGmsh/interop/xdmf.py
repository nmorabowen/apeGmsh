"""XDMF + HDF5 export of a FEMData for dolfinx (FEniCSx), with cell and facet meshtags (ADR 0139 D4).

The file pair is the one ``dolfinx.io.XDMFFile.write_mesh`` / ``write_meshtags``
write: an XDMF 3 document and an HDF5 file beside it holding

* ``/Mesh/<mesh_name>/geometry`` ``(N, 3)`` float64 and ``/Mesh/<mesh_name>/topology``
  ``(E, npe)`` int64 (row indices into the geometry);
* for each meshtags ``t``: ``/MeshTags/<t>/topology`` (the tagged entities'
  vertices) and ``/MeshTags/<t>/Values`` int32.

Read it in dolfinx with::

    with XDMFFile(MPI.COMM_WORLD, "part.xdmf", "r") as f:
        mesh = f.read_mesh(name="mesh")
        cells = f.read_meshtags(mesh, name="material")
        mesh.topology.create_connectivity(2, 3)
        facets = f.read_meshtags(mesh, name="facets")

Node order is the gmsh (= VTK = XDMF) order, which dolfinx's reader expects for
first-order cells. Cell meshtags come from element physical groups (one value
per group, so the groups of one meshtags must not overlap); facet meshtags from
node groups (every boundary face of the cells whose nodes all lie in the group).
"""
from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING
from xml.sax.saxutils import quoteattr

import h5py
import numpy as np

if TYPE_CHECKING:
    from apeGmsh.mesh.FEMData import FEMData

__all__ = ["write_xdmf"]

#: apeGmsh alias -> (XDMF TopologyType, facet alias, facet TopologyType, local faces)
_CELLS: dict[str, tuple[str, str, str, tuple[tuple[int, ...], ...]]] = {
    "hex8": ("Hexahedron", "quad4", "Quadrilateral",
             ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6),
              (3, 0, 4, 7))),
    "tet4": ("Tetrahedron", "tri3", "Triangle",
             ((0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2))),
    "quad4": ("Quadrilateral", "line2", "PolyLine",
              ((0, 1), (1, 2), (2, 3), (3, 0))),
    "tri3": ("Triangle", "line2", "PolyLine", ((0, 1), (1, 2), (2, 0))),
}


def _one_cell_type(fem: FEMData):
    groups = list(fem.elements)
    top = max(g.element_type.dim for g in groups)
    cells = [g for g in groups if g.element_type.dim == top]
    if len(cells) != 1 or cells[0].element_type.name not in _CELLS:
        names = sorted(g.element_type.name for g in cells)
        raise ValueError(f"write_xdmf: dolfinx needs one cell type of the top dimension, "
                         f"one of {sorted(_CELLS)}; this mesh has {names}")
    return cells[0]


def _topology_xml(kind: str, n: int, npe: int, h5name: str, path: str) -> str:
    extra = f' NodesPerElement="{npe}"' if kind == "PolyLine" else ""
    return (f'<Topology TopologyType="{kind}" NumberOfElements="{n}"{extra}>'
            f'<DataItem Dimensions="{n} {npe}" NumberType="Int" Precision="8" '
            f'Format="HDF">{h5name}:{path}</DataItem></Topology>')


def write_xdmf(
    fem: FEMData,
    path: str | os.PathLike[str],
    *,
    cell_tags: Mapping[str, Sequence[str] | Mapping[str, int]] | None = None,
    facet_tags: Mapping[str, Sequence[str] | Mapping[str, int]] | None = None,
    mesh_name: str = "mesh",
) -> Path:
    """Write ``fem`` as ``<path>.xdmf`` + ``<path>.h5`` for dolfinx.

    ``cell_tags`` maps a meshtags name to the element groups it tags: a list of
    group names (tagged ``1, 2, ...`` in list order) or ``{group: value}``.
    ``facet_tags`` does the same with node groups, tagging the boundary faces
    whose nodes all lie in the group. An untagged entity is left out of a
    meshtags, as dolfinx expects. Returns the ``.xdmf`` path.
    """
    xdmf = Path(path).with_suffix(".xdmf")
    h5path = xdmf.with_suffix(".h5")
    if not mesh_name or "/" in mesh_name:
        raise ValueError(f"write_xdmf: mesh_name {mesh_name!r} must be a plain name")
    cell = _one_cell_type(fem)
    alias = cell.element_type.name
    ctype, _, ftype, faces = _CELLS[alias]
    gdim = 3 if np.any(fem.nodes.coords[:, 2] != 0.0) or cell.element_type.dim == 3 else 2
    node_ids = np.asarray(fem.nodes.ids, dtype=np.int64)
    order = np.argsort(node_ids)
    sorted_ids = node_ids[order]

    def rows(ids: np.ndarray) -> np.ndarray:
        return order[np.searchsorted(sorted_ids, ids)]

    geometry = np.asarray(fem.nodes.coords, dtype=np.float64)[:, :gdim]
    topology = rows(np.asarray(cell.connectivity, dtype=np.int64))
    cell_ids = np.asarray(cell.ids, dtype=np.int64)
    n_cells, npe = topology.shape

    def values_of(name: str, spec) -> list[tuple[str, int]]:
        pairs = list(spec.items()) if isinstance(spec, Mapping) else [
            (g, i) for i, g in enumerate(spec, start=1)]
        for g, v in pairs:
            if int(v) != v or not np.iinfo(np.int32).min <= int(v) <= np.iinfo(np.int32).max:
                raise ValueError(f"write_xdmf: {name}: value {v!r} of {g!r} is not int32")
        if not pairs:
            raise ValueError(f"write_xdmf: meshtags {name!r} names no group")
        return [(str(g), int(v)) for g, v in pairs]

    tags: list[tuple[str, str, int, np.ndarray, np.ndarray]] = []  # name, type, npe, topo, vals
    for name, spec in (cell_tags or {}).items():
        val = np.zeros(n_cells, dtype=np.int64)
        hit = np.zeros(n_cells, dtype=bool)
        for g, v in values_of(name, spec):
            eids = np.asarray(fem.elements.physical.element_ids(g), dtype=np.int64)
            m = np.isin(cell_ids, eids)
            if (hit & m).any():
                raise ValueError(f"write_xdmf: cell meshtags {name!r}: group {g!r} overlaps "
                                 "an earlier group; one cell takes one value")
            val[m], hit[m] = v, True
        tags.append((name, ctype, npe, topology[hit], val[hit].astype(np.int32)))
    if facet_tags:
        local = np.asarray(faces, dtype=np.int64)
        all_f = topology[:, local].reshape(-1, local.shape[1])  # (E * nf, fnpe)
        key = np.sort(all_f, axis=1)
        _, first, count = np.unique(key, axis=0, return_index=True, return_counts=True)
        boundary = all_f[first[count == 1]]
        for name, spec in facet_tags.items():
            val = np.zeros(len(boundary), dtype=np.int64)
            hit = np.zeros(len(boundary), dtype=bool)
            for g, v in values_of(name, spec):
                in_g = np.zeros(len(geometry), dtype=bool)
                in_g[rows(np.asarray(fem.nodes.physical.node_ids(g), dtype=np.int64))] = True
                m = in_g[boundary].all(axis=1)
                if (hit & m).any():
                    raise ValueError(f"write_xdmf: facet meshtags {name!r}: group {g!r} "
                                     "overlaps an earlier group")
                val[m], hit[m] = v, True
            tags.append((name, ftype, local.shape[1], boundary[hit],
                         val[hit].astype(np.int32)))
    names = [t[0] for t in tags]
    if len(set(names)) != len(names) or mesh_name in names:
        raise ValueError(f"write_xdmf: meshtags names must be unique and differ from the "
                         f"mesh's: {names}")

    with h5py.File(h5path, "w") as f:
        f.create_dataset(f"/Mesh/{mesh_name}/geometry", data=geometry)
        f.create_dataset(f"/Mesh/{mesh_name}/topology", data=topology)
        for name, _, _, topo, vals in tags:
            f.create_dataset(f"/MeshTags/{name}/topology", data=topo.astype(np.int64))
            f.create_dataset(f"/MeshTags/{name}/Values", data=vals)

    h5name = h5path.name
    geo_kind = "XYZ" if gdim == 3 else "XY"
    parts = ['<?xml version="1.0"?>', '<!DOCTYPE Xdmf SYSTEM "Xdmf.dtd" []>',
             '<Xdmf Version="3.0" xmlns:xi="https://www.w3.org/2001/XInclude">', "<Domain>",
             f'<Grid Name={quoteattr(mesh_name)} GridType="Uniform">',
             _topology_xml(ctype, n_cells, npe, h5name, f"/Mesh/{mesh_name}/topology"),
             (f'<Geometry GeometryType="{geo_kind}"><DataItem Dimensions="{len(geometry)} '
              f'{gdim}" Format="HDF" NumberType="Float" Precision="8">{h5name}:/Mesh/'
              f'{mesh_name}/geometry</DataItem></Geometry>'), "</Grid>"]
    for name, kind, fnpe, topo, vals in tags:
        parts += [
            f'<Grid Name={quoteattr(name)} GridType="Uniform">',
            ('<xi:include xpointer="xpointer(/Xdmf/Domain/Grid[@GridType=\'Uniform\'][1]'
             '/Geometry)" />'),
            _topology_xml(kind, len(topo), fnpe, h5name, f"/MeshTags/{name}/topology"),
            (f'<Attribute Name={quoteattr(name)} AttributeType="Scalar" Center="Cell">'
             f'<DataItem Dimensions="{len(vals)} 1" Format="HDF" NumberType="Int" '
             f'Precision="4">{h5name}:/MeshTags/{name}/Values</DataItem></Attribute>'),
            "</Grid>"]
    parts += ["</Domain>", "</Xdmf>", ""]
    xdmf.write_text("\n".join(parts), encoding="utf-8")
    return xdmf
