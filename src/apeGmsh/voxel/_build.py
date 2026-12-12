"""Uniform voxel grid -> 6-connected cleanup -> hex8 FEMData with named groups (ADR 0139)."""
from __future__ import annotations

import math
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from apeGmsh.mesh.FEMData import FEMData

from ._fill import winding_fill
from ._surface import read_stl, weld

__all__ = ["VoxelMesh", "VoxelReport", "voxelize", "voxelize_occupancy"]

#: hex8 corner offsets in gmsh (and VTK, XDMF) node order.
_CORNERS = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                     [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=np.int64)
_REL_TOL = 1e-9


@dataclass(frozen=True)
class VoxelReport:
    """What the producer did, for the caller to log or check."""

    shape: tuple[int, int, int]
    """Voxel grid ``(nx, ny, nz)`` before cleanup."""
    filled: int
    """Voxels inside the surface (or occupied on input), before cleanup."""
    components: int
    """6-connected components among the filled voxels."""
    kept: int
    """Voxels of the largest component: the elements."""
    dropped_components: int
    dropped_voxels: int
    dropped_volume: float
    """Volume of the dropped voxels, in the input's length unit cubed."""
    open_surface_voxels: int = 0
    """Centres decided by the generalized winding number (their column crossed an open part)."""
    z_shift: float = 0.0
    """What was added to the surface's z to put its lowest point on the bed (``z = 0``)."""
    seconds: float = 0.0
    dropped_sizes: tuple[int, ...] = ()
    """Voxel counts of the dropped components, largest first (at most 20)."""

    def summary(self) -> str:
        return (f"grid {self.shape[0]}x{self.shape[1]}x{self.shape[2]}: {self.filled} filled, "
                f"{self.components} component(s); kept {self.kept}, dropped "
                f"{self.dropped_voxels} voxel(s) in {self.dropped_components} component(s) "
                f"({self.dropped_volume:.4g} volume); {self.open_surface_voxels} centre(s) "
                f"on open-surface columns; {self.seconds:.1f} s")


@dataclass(frozen=True)
class VoxelMesh:
    """A voxel mesh: its FEMData and the grid it sits on.

    Voxel ``(i, j, k)`` spans ``origin + (i, j, k) * (h_xy, h_xy, h_z)`` to the
    next grid point; element ``e`` (id ``e + 1``) is voxel ``ijk[e]``.
    """

    fem: FEMData
    origin: tuple[float, float, float]
    h_xy: float
    h_z: float
    shape: tuple[int, int, int]
    ijk: np.ndarray = field(repr=False)
    material: np.ndarray = field(repr=False)
    """Material label per element (``ijk`` order)."""
    band_of: np.ndarray = field(repr=False)
    """Band index per element: ``band_<k>`` holds the elements with ``band_of == k``."""
    report: VoxelReport

    @property
    def spacing(self) -> np.ndarray:
        return np.array([self.h_xy, self.h_xy, self.h_z])

    def centres(self) -> np.ndarray:
        """``(E, 3)`` voxel centres, in element order."""
        return np.asarray(self.origin) + (self.ijk + 0.5) * self.spacing

    def mpm_grid(self, pad: int = 2) -> dict[str, Any]:
        """``apeSees.mpm.grid`` keywords for a background grid on the voxel lattice.

        The grid's cells are the voxels, padded by ``pad`` cells on each side, so
        ``ops.mpm.body(pg, ..., ppc=1)`` seeds one particle at each voxel centre
        (ADR 0134 D2 lattice seeding). The fork's v1 grid has one cell size,
        so this needs ``h_xy == h_z``.
        """
        if not math.isclose(self.h_xy, self.h_z, rel_tol=_REL_TOL):
            raise ValueError(f"VoxelMesh.mpm_grid: the MPM grid has one cell size; this "
                             f"mesh has h_xy={self.h_xy}, h_z={self.h_z}")
        if pad < 0:
            raise ValueError("VoxelMesh.mpm_grid: pad must be >= 0")
        lo = np.asarray(self.origin) + (self.ijk.min(0) - pad) * self.spacing
        cells = self.ijk.max(0) - self.ijk.min(0) + 1 + 2 * pad
        return {"origin": tuple(float(v) for v in lo), "h": float(self.h_xy),
                "cells": tuple(int(c) for c in cells)}


def _check_spacing(h_xy: float, h_z: float | None,
                   layer_height: float | None) -> tuple[float, float]:
    h_xy = float(h_xy)
    h_z = h_xy if h_z is None else float(h_z)
    for name, v in (("h_xy", h_xy), ("h_z", h_z)):
        if not math.isfinite(v) or v <= 0.0:
            raise ValueError(f"voxelize: {name} must be finite and > 0, got {v}")
    if layer_height is not None:
        lh = float(layer_height)
        if not math.isfinite(lh) or lh <= 0.0:
            raise ValueError(f"voxelize: layer_height must be finite and > 0, got {lh}")
        m = h_z / lh
        if abs(m - round(m)) > 1e-6 * max(1.0, m) or round(m) < 1:
            raise ValueError(f"voxelize: h_z={h_z} is not a whole number of layers of "
                             f"{lh} (ratio {m:.6g})")
    return h_xy, h_z


def _largest_component(solid: np.ndarray) -> tuple[np.ndarray, int, np.ndarray]:
    """``(kept, n_components, sizes of every component, largest first)``, 6-connected."""
    try:
        from scipy import ndimage
    except ImportError as exc:  # pragma: no cover - scipy is in the [voxel] extra
        raise ImportError("apeGmsh.voxel needs scipy for the 6-connected cleanup; install "
                          "it with `pip install apeGmsh[voxel]`") from exc
    lab, n = ndimage.label(solid)  # the default structure is 6-connected in 3-D
    if n == 0:
        return solid, 0, np.zeros(0, np.int64)
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    keep = int(sizes.argmax())
    return lab == keep, int(n), np.sort(sizes[1:])[::-1]


def _mm(v: float) -> str:
    return f"{v:g}"


def _mesh(solid: np.ndarray, material_grid: np.ndarray | None, *, origin: np.ndarray,
          h_xy: float, h_z: float, top: Sequence[float], band_layers: int,
          report_kw: dict[str, Any], t0: float, units: Any, model_name: str) -> VoxelMesh:
    shape = tuple(int(s) for s in solid.shape)
    filled = int(solid.sum())
    if filled == 0:
        raise ValueError("voxelize: no voxel centre is inside the surface; check the "
                         "spacing and the surface's orientation")
    kept_mask, ncomp, sizes = _largest_component(solid)
    ijk = np.argwhere(kept_mask).astype(np.int64)
    kept = ijk.shape[0]
    dropped = filled - kept
    nx, ny, nz = shape
    # nodes: unique grid points of the kept voxels' corners
    corners = (ijk[:, None, :] + _CORNERS[None]).reshape(-1, 3)
    key = (corners[:, 0] * (ny + 1) + corners[:, 1]) * (nz + 1) + corners[:, 2]
    ukey, inv = np.unique(key, return_inverse=True)
    conn = inv.reshape(-1, 8).astype(np.int64) + 1
    nk = np.column_stack([ukey // ((ny + 1) * (nz + 1)), (ukey // (nz + 1)) % (ny + 1),
                          ukey % (nz + 1)])
    xyz = origin + nk * np.array([h_xy, h_xy, h_z])
    node_ids = np.arange(1, nk.shape[0] + 1, dtype=np.int64)
    # groups
    node_groups: dict[str, np.ndarray] = {"bed": node_ids[nk[:, 2] == nk[:, 2].min()]}
    ktop = int(nk[:, 2].max())
    for depth in top:
        d = float(depth)
        if not math.isfinite(d) or d <= 0.0:
            raise ValueError(f"voxelize: a top depth must be finite and > 0, got {depth}")
        layers = max(1, round(d / h_z))
        node_groups[f"top_{_mm(d)}"] = node_ids[nk[:, 2] >= ktop - layers]
    band_of = ijk[:, 2] // band_layers
    eids = np.arange(1, kept + 1, dtype=np.int64)
    groups = {f"band_{int(b)}": eids[band_of == b] for b in np.unique(band_of)}
    if material_grid is None:
        mat = np.ones(kept, dtype=np.int64)
    else:
        mat = np.asarray(material_grid)[tuple(ijk.T)]
    fem = FEMData.from_arrays(xyz, {"hex8": conn}, node_ids=node_ids, groups=groups,
                              node_groups=node_groups, materials=mat, units=units,
                              model_name=model_name)
    voxel_volume = h_xy * h_xy * h_z
    report = VoxelReport(
        shape=(nx, ny, nz), filled=filled, components=ncomp, kept=kept,
        dropped_components=max(0, ncomp - 1), dropped_voxels=dropped,
        dropped_volume=dropped * voxel_volume, seconds=time.perf_counter() - t0,
        dropped_sizes=tuple(int(s) for s in sizes[1:21]), **report_kw)
    return VoxelMesh(fem=fem, origin=tuple(float(v) for v in origin), h_xy=h_xy, h_z=h_z,
                     shape=(nx, ny, nz), ijk=ijk, material=mat, band_of=band_of,
                     report=report)


def _band_layers(band_height: float | None, h_z: float) -> int:
    if band_height is None:
        return 1
    m = float(band_height) / h_z
    if not math.isfinite(m) or m < 1 - 1e-9 or abs(m - round(m)) > 1e-6 * max(1.0, m):
        raise ValueError(f"voxelize: band_height={band_height} must be a whole number "
                         f"(>= 1) of h_z={h_z}")
    return round(m)


def voxelize(
    surface: str | os.PathLike[str] | np.ndarray | tuple[np.ndarray, np.ndarray],
    h_xy: float,
    h_z: float | None = None,
    *,
    layer_height: float | None = None,
    material: int | str = 1,
    top: Sequence[float] = (3.0,),
    band_height: float | None = None,
    snap_to_bed: bool = True,
    origin_xy: Sequence[float] | None = None,
    weld_tol: float = 1e-4,
    method: str = "gwn",
    units: Any = None,
    model_name: str = "",
) -> VoxelMesh:
    """Voxelise a triangle surface into a hex8 :class:`~apeGmsh.mesh.FEMData`.

    Parameters
    ----------
    surface
        An STL path, an ``(T, 3, 3)`` triangle array, or ``(points, faces)``.
        Overlapping shells and open edges are allowed (see ``_fill``).
    h_xy, h_z
        Voxel size in plan and in height; ``h_z`` defaults to ``h_xy``.
    layer_height
        When given, ``h_z`` must be a whole number of layers.
    material
        The label of every element: the group ``mat_<material>``.
    top
        Depths below the top for the node groups ``top_<depth>``.
    band_height
        Height of each ``band_<k>`` element group (a whole number of ``h_z``);
        default one voxel layer per band.
    snap_to_bed
        Shift the surface in z so its lowest point is at ``z = 0`` (the bed),
        where the grid starts.
    origin_xy
        The grid's plan origin; default the surface's minimum x and y.
    method
        ``"gwn"`` (default): winding number along ``+z`` rays, and the
        generalized winding number on columns that cross an open part of the
        surface. ``"ray"``: the ``+z`` ray everywhere (the ``fe_voxel.py``
        prototype), faster and direction-dependent on open surfaces.

    Groups: ``bed`` (nodes at the lowest grid level), ``top_<depth>`` (nodes
    within ``depth`` of the top, at least one layer), ``band_<k>`` (elements of
    band ``k`` counted from the bed) and ``mat_<material>``. Only the largest
    6-connected component is kept (an edge or corner contact would be a hinge);
    the report says what was dropped.
    """
    t0 = time.perf_counter()
    h_xy, h_z = _check_spacing(h_xy, h_z, layer_height)
    if isinstance(surface, (str, os.PathLike)):
        P, F = weld(read_stl(surface), weld_tol)
    elif isinstance(surface, tuple):
        P = np.asarray(surface[0], dtype=np.float64)
        F = np.asarray(surface[1], dtype=np.int64)
        if P.ndim != 2 or P.shape[1] != 3 or F.ndim != 2 or F.shape[1] != 3:
            raise ValueError("voxelize: (points, faces) must be (P, 3) and (F, 3)")
    else:
        P, F = weld(np.asarray(surface, dtype=np.float64), weld_tol)
    P = P.copy()
    z_shift = 0.0
    if snap_to_bed:
        z_shift = -float(P[:, 2].min())
        P[:, 2] += z_shift
    lo = P.min(0)
    hi = P.max(0)
    if origin_xy is not None:
        lo[:2] = np.asarray(origin_xy, dtype=np.float64)[:2]
    span = hi - lo
    nx, ny = (np.ceil(span[:2] / h_xy).astype(int) + 1)
    nz = int(np.ceil(span[2] / h_z)) + 1
    solid, n_open = winding_fill(P, F, lo, h_xy, h_z, (int(nx), int(ny), nz),
                                 method=method)
    return _mesh(solid, np.full(solid.shape, material, dtype=object),
                 origin=lo, h_xy=h_xy, h_z=h_z, top=top,
                 band_layers=_band_layers(band_height, h_z),
                 report_kw={"open_surface_voxels": n_open, "z_shift": z_shift},
                 t0=t0, units=units, model_name=model_name)


def voxelize_occupancy(
    occupancy: np.ndarray,
    h_xy: float,
    h_z: float | None = None,
    *,
    materials: np.ndarray | None = None,
    origin: Sequence[float] = (0.0, 0.0, 0.0),
    layer_height: float | None = None,
    top: Sequence[float] = (3.0,),
    band_height: float | None = None,
    units: Any = None,
    model_name: str = "",
) -> VoxelMesh:
    """A voxel mesh from a ready occupancy grid (for example extrusions rasterised from G-code).

    ``occupancy`` is ``(nx, ny, nz)`` bool, voxel ``(i, j, k)`` spanning
    ``origin + (i, j, k) * (h_xy, h_xy, h_z)``. ``materials``, of the same
    shape, labels each voxel (default ``1``); it is read only where occupied.
    Cleanup and groups are those of :func:`voxelize`.
    """
    t0 = time.perf_counter()
    h_xy, h_z = _check_spacing(h_xy, h_z, layer_height)
    occ = np.asarray(occupancy)
    if occ.ndim != 3 or occ.dtype != bool:
        raise ValueError(f"voxelize_occupancy: occupancy must be a 3-D bool array, got "
                         f"{occ.dtype} {occ.shape}")
    if materials is not None and np.shape(materials) != occ.shape:
        raise ValueError(f"voxelize_occupancy: materials has shape {np.shape(materials)}, "
                         f"occupancy {occ.shape}")
    org = np.asarray(origin, dtype=np.float64)
    if org.shape != (3,) or not np.all(np.isfinite(org)):
        raise ValueError(f"voxelize_occupancy: origin must be 3 finite values, got {origin}")
    return _mesh(occ, materials, origin=org, h_xy=h_xy, h_z=h_z, top=top,
                 band_layers=_band_layers(band_height, h_z), report_kw={}, t0=t0,
                 units=units, model_name=model_name)
