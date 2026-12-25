from __future__ import annotations

from typing import TYPE_CHECKING

import gmsh
import numpy as np
from numpy import ndarray

if TYPE_CHECKING:
    from apeGmsh._types import SessionProtocol as _SessionBase

from apeGmsh._types import Tag


from apeGmsh._logging import _HasLogging
from apeGmsh._session import _VIEW_MODELS


def _check_list_geometry(
    verb: str, points: ndarray, simplices: ndarray,
) -> tuple[ndarray, ndarray]:
    """Validate list-data geometry; return ``(points (n,3), simplices)``."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] not in (2, 3) or pts.shape[0] == 0:
        raise ValueError(
            f"{verb}: points must have shape (n, 2) or (n, 3) with n > 0, "
            f"got {pts.shape}."
        )
    if pts.shape[1] == 2:
        pts = np.hstack([pts, np.zeros((pts.shape[0], 1))])
    if not np.all(np.isfinite(pts)):
        raise ValueError(f"{verb}: points must be finite.")
    sim = np.asarray(simplices)
    if sim.ndim != 2 or sim.shape[1] not in (3, 4) or sim.shape[0] == 0:
        raise ValueError(
            f"{verb}: simplices must have shape (m, 3) or (m, 4) with m > 0, "
            f"got {sim.shape}."
        )
    if not np.issubdtype(sim.dtype, np.integer):
        raise TypeError(f"{verb}: simplices must be integer rows into points.")
    if sim.min() < 0 or sim.max() >= pts.shape[0]:
        raise ValueError(
            f"{verb}: simplices index outside points (0..{pts.shape[0] - 1})."
        )
    return pts, sim.astype(np.int64)


class View(_HasLogging):
    """
    Solver-agnostic post-processing view composite attached to a ``apeGmsh``
    instance as ``g.view``.

    Wraps ``gmsh.view`` to inject scalar and vector fields onto the active
    mesh.  **No solver dependency** — you compute the result arrays yourself
    and pass them in.

    Usage::

        # Element-wise scalar (constant per element)
        g.view.add_element_scalar("VonMises", elem_tags, values)

        # Nodal scalar (smooth contour via Gmsh interpolation)
        g.view.add_node_scalar("sigma_xx avg", node_tags, values)

        # Nodal vector (displacement arrows / deformed shape)
        g.view.add_node_vector("Displacement", node_tags, vectors)

    All ``add_*`` methods return the Gmsh view tag (``int``).

    Parameters
    ----------
    parent : _SessionBase
        Owning instance — used for ``name`` and ``_verbose``.
    """

    def __init__(self, parent: _SessionBase) -> None:
        self._parent = parent
        self._views: dict[Tag, str] = {}          # view_tag -> name

    _log_prefix = "View"

    def _add_model_data(
        self, name: str, step: int, kind: str, tags: list[int],
        data: list[list[float]], time: float, n_components: int,
    ) -> Tag:
        """A new view on the mesh of this session; it is removed with it."""
        model = self._parent._gmsh_model.name
        v = gmsh.view.add(name)
        _VIEW_MODELS[v] = model
        gmsh.view.addModelData(
            v, step, model, kind, tags, data, time, n_components)
        return v

    # ------------------------------------------------------------------
    # ElementData
    # ------------------------------------------------------------------

    def add_element_scalar(
        self,
        name       : str,
        elem_tags  : list[int] | ndarray,
        values     : list[float] | ndarray,
        *,
        step       : int   = 0,
        time       : float = 0.0,
    ) -> Tag:
        """
        Add a scalar field with one value per element.

        Parameters
        ----------
        name      : view name shown in the Gmsh GUI sidebar
        elem_tags : Gmsh element tags (from ``g.mesh.get_elements``)
        values    : one scalar per element, same order as *elem_tags*

        Returns
        -------
        int  Gmsh view tag
        """
        from apeGmsh.core._compose_errors import raise_if_no_live_kernel
        raise_if_no_live_kernel(self._parent, "g.view.add_element_scalar()")
        tags = [int(t) for t in elem_tags]
        data = [[float(v)] for v in values]

        v = self._add_model_data(name, step, "ElementData", tags, data, time, 1)
        gmsh.view.option.setNumber(v, "IntervalsType", 3)  # continuous map

        self._views[v] = name
        self._log(f"add_element_scalar({name!r}) -> view {v}  "
                  f"({len(tags)} elements)")
        return v

    def add_element_vector(
        self,
        name       : str,
        elem_tags  : list[int] | ndarray,
        vectors    : ndarray,
        *,
        step       : int   = 0,
        time       : float = 0.0,
    ) -> Tag:
        """
        Add a vector field with one 3-component vector per element.

        Parameters
        ----------
        vectors : shape ``(nElem, 3)`` — ``[vx, vy, vz]`` per element
        """
        from apeGmsh.core._compose_errors import raise_if_no_live_kernel
        raise_if_no_live_kernel(self._parent, "g.view.add_element_vector()")
        tags = [int(t) for t in elem_tags]
        data = [[float(vectors[i, 0]), float(vectors[i, 1]), float(vectors[i, 2])]
                for i in range(len(tags))]

        v = self._add_model_data(name, step, "ElementData", tags, data, time, 3)
        self._views[v] = name
        self._log(f"add_element_vector({name!r}) -> view {v}")
        return v

    # ------------------------------------------------------------------
    # NodeData
    # ------------------------------------------------------------------

    def add_node_scalar(
        self,
        name       : str,
        node_tags  : list[int] | ndarray,
        values     : list[float] | ndarray,
        *,
        step       : int   = 0,
        time       : float = 0.0,
    ) -> Tag:
        """
        Add a scalar field with one value per node.

        Parameters
        ----------
        node_tags : Gmsh node tags
        values    : one scalar per node, same order as *node_tags*
        """
        from apeGmsh.core._compose_errors import raise_if_no_live_kernel
        raise_if_no_live_kernel(self._parent, "g.view.add_node_scalar()")
        tags = [int(t) for t in node_tags]
        data = [[float(v)] for v in values]

        v = self._add_model_data(name, step, "NodeData", tags, data, time, 1)
        gmsh.view.option.setNumber(v, "IntervalsType", 3)

        self._views[v] = name
        self._log(f"add_node_scalar({name!r}) -> view {v}  ({len(tags)} nodes)")
        return v

    def add_node_vector(
        self,
        name       : str,
        node_tags  : list[int] | ndarray,
        vectors    : ndarray,
        *,
        step       : int   = 0,
        time       : float = 0.0,
        vector_type: int   = 5,
    ) -> Tag:
        """
        Add a vector field with one 3-component vector per node.

        Parameters
        ----------
        vectors     : shape ``(nNode, 2)`` or ``(nNode, 3)`` — missing components are zero-padded
        vector_type : Gmsh display style (1=arrows, 2=cones, 5=displacement)
        """
        from apeGmsh.core._compose_errors import raise_if_no_live_kernel
        raise_if_no_live_kernel(self._parent, "g.view.add_node_vector()")
        vecs = np.asarray(vectors)
        if vecs.ndim == 1:
            vecs = vecs.reshape(-1, 1)
        ncols = vecs.shape[1]
        if ncols < 3:
            vecs = np.pad(vecs, ((0, 0), (0, 3 - ncols)))
        tags = [int(t) for t in node_tags]
        data = [[float(vecs[i, 0]), float(vecs[i, 1]), float(vecs[i, 2])]
                for i in range(len(tags))]

        v = self._add_model_data(name, step, "NodeData", tags, data, time, 3)
        gmsh.view.option.setNumber(v, "VectorType", vector_type)

        self._views[v] = name
        self._log(f"add_node_vector({name!r}) -> view {v}  ({len(tags)} nodes)")
        return v

    # ------------------------------------------------------------------
    # ListData — mesh-independent views (ADR 0136 D2)
    # ------------------------------------------------------------------
    #
    # A model-data view is keyed by the current mesh's tags; once the
    # mesh is cleared gmsh refuses it as a background mesh.  A list-data
    # view carries its own coordinates, so it survives mesh.clear() and
    # can size the next mesh (g.mesh.adapt.apply).

    def add_list_scalar(
        self,
        name      : str,
        points    : ndarray,
        simplices : ndarray,
        values    : ndarray,
    ) -> Tag:
        """
        Add a list-data scalar view on simplices.

        Parameters
        ----------
        points    : ``(n, 3)`` (or ``(n, 2)``, z = 0) vertex coordinates
        simplices : ``(m, 3)`` triangles (``"ST"``) or ``(m, 4)``
                    tetrahedra (``"SS"``), rows into *points*
        values    : ``(n,)`` one finite scalar per vertex

        Returns
        -------
        int  Gmsh view tag
        """
        from apeGmsh.core._compose_errors import raise_if_no_live_kernel
        raise_if_no_live_kernel(self._parent, "g.view.add_list_scalar()")
        pts, sim = _check_list_geometry("add_list_scalar", points, simplices)
        vals = np.asarray(values, dtype=np.float64)
        if vals.shape != (pts.shape[0],):
            raise ValueError(
                f"add_list_scalar: values must have shape ({pts.shape[0]},), "
                f"got {vals.shape}."
            )
        if not np.all(np.isfinite(vals)):
            raise ValueError("add_list_scalar: values must be finite.")
        dtype = "SS" if sim.shape[1] == 4 else "ST"
        return self._add_list(name, dtype, pts, sim, vals[:, None])

    def add_list_tensor(
        self,
        name      : str,
        points    : ndarray,
        triangles : ndarray,
        tensors   : ndarray,
    ) -> Tag:
        """
        Add a list-data tensor view (``"TT"``) on triangles.

        The tensor is a metric ``M`` per vertex (``(n, 3, 3)``): BAMG
        meshes edges of unit length in ``M`` (an edge ``e`` with
        ``eᵀ M e = 1``), so ``M = diag(1/hx², 1/hy², 1)`` asks for sizes
        ``hx`` along x and ``hy`` along y.

        Returns
        -------
        int  Gmsh view tag
        """
        from apeGmsh.core._compose_errors import raise_if_no_live_kernel
        raise_if_no_live_kernel(self._parent, "g.view.add_list_tensor()")
        pts, sim = _check_list_geometry("add_list_tensor", points, triangles)
        if sim.shape[1] != 3:
            raise ValueError(
                f"add_list_tensor: triangles must have shape (m, 3), got "
                f"{sim.shape}."
            )
        ten = np.asarray(tensors, dtype=np.float64)
        if ten.shape != (pts.shape[0], 3, 3):
            raise ValueError(
                f"add_list_tensor: tensors must have shape "
                f"({pts.shape[0]}, 3, 3), got {ten.shape}."
            )
        if not np.all(np.isfinite(ten)):
            raise ValueError("add_list_tensor: tensors must be finite.")
        return self._add_list(
            name, "TT", pts, sim, ten.reshape(pts.shape[0], 9))

    def _add_list(
        self, name: str, dtype: str, pts: ndarray, sim: ndarray, vals: ndarray,
    ) -> Tag:
        x = pts[sim]                                         # (m, nv, 3)
        coords = np.transpose(x, (0, 2, 1)).reshape(len(sim), -1)
        data = np.hstack([coords, vals[sim].reshape(len(sim), -1)])
        v = gmsh.view.add(name)
        try:
            gmsh.view.addListData(v, dtype, len(sim), data.ravel().tolist())
        except BaseException:
            gmsh.view.remove(v)
            raise
        self._views[v] = name
        self._log(f"add_list({dtype}, {name!r}) -> view {v}  ({len(sim)} elements)")
        return v

    # ------------------------------------------------------------------
    # View management
    # ------------------------------------------------------------------

    def list_views(self) -> dict[Tag, str]:
        """Return ``{tag: name}`` for all views created through this class."""
        return dict(self._views)

    def count(self) -> int:
        """Number of views created."""
        return len(self._views)

    def __repr__(self) -> str:
        return f"View(model={self._parent.name!r}, n_views={len(self._views)})"
