"""The block graph: the one description of an AEM model (ADR 0146 D1)."""
from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

MAX_TAG = 2**31 - 1


class AEMMeshWarning(UserWarning):
    """The mesh gives a usable AEM model, but probably not the intended one."""


@dataclass(frozen=True)
class GraphQuality:
    """Mesh measures that affect the physics (ADR 0146 D2)."""

    max_angle_deg: float
    """Largest angle between a centroid line and its face normal."""
    mean_angle_deg: float
    size_ratio: float
    """Largest over smallest block size, a size being the root of the area."""
    min_length: float
    """Shortest centroid distance along a face normal."""
    max_support_offset: float
    """Largest distance from a support face to the centroid that is held."""


@dataclass(frozen=True, eq=False)
class BlockGraph:
    """Rigid blocks, the interfaces between them and the bars that cross them.

    Every array is read-only. ``nb`` blocks, ``ni`` interfaces, ``nr`` bar
    crossings. Interfaces name their blocks by position; the tags are separate.
    """

    ndm: int

    block_tags: np.ndarray        # (nb,) node tags, increasing
    block_cells: np.ndarray       # (nb,) id of the mesh cell each block came from
    block_regions: np.ndarray     # (nb,) position in ``region_names``
    centroids: np.ndarray         # (nb, ndm)
    vertex_offsets: np.ndarray    # (nb + 1,) slices of ``vertices``
    vertices: np.ndarray          # (nv, ndm), counter-clockwise per block
    thickness: np.ndarray         # (nb,)
    density: np.ndarray           # (nb,)
    volume: np.ndarray            # (nb,)
    mass: np.ndarray              # (nb,)
    inertia: np.ndarray           # (nb,) about the centroid, out of plane
    fixity: np.ndarray            # (nb, 3) uint8: ux, uy, rz
    support_offset: np.ndarray    # (nb,) support face to centroid; 0 if not on one

    interface_tags: np.ndarray    # (ni,) element tags, increasing
    interface_blocks: np.ndarray  # (ni, 2) block positions, first < second
    face_points: np.ndarray       # (ni, 2, ndm) the face segment
    normals: np.ndarray           # (ni, ndm) from the first block to the second
    lengths: np.ndarray           # (ni,) centroid distance along the normal
    interface_thickness: np.ndarray  # (ni,) the thinner of the two blocks
    interface_springs: np.ndarray    # (ni,)
    interface_materials: np.ndarray  # (ni,) position in ``material_names``
    interface_clipped: np.ndarray    # (ni,) bool: bonded without shared mesh nodes
    interface_grid: np.ndarray       # (ni,) bool: in a grid, so its shear springs use 2G

    crossing_interfaces: np.ndarray  # (nr,) interface position
    crossing_bars: np.ndarray        # (nr,) position in ``bar_names``
    crossing_points: np.ndarray      # (nr, ndm)
    crossing_axes: np.ndarray        # (nr, ndm) unit vectors
    crossing_areas: np.ndarray       # (nr,)

    region_names: tuple[str, ...]
    region_materials: tuple[str, ...]  # matrix material label of each region
    material_names: tuple[str, ...]  # interface material labels
    bar_names: tuple[str, ...]
    bar_materials: tuple[str, ...]   # one label per bar
    warnings: tuple[str, ...]

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, np.ndarray):
                value.setflags(write=False)
        self._check()

    @property
    def num_blocks(self) -> int:
        return len(self.block_tags)

    @property
    def num_interfaces(self) -> int:
        return len(self.interface_tags)

    def block_vertices(self, block: int) -> np.ndarray:
        """Vertices of the block at position ``block``."""
        return self.vertices[self.vertex_offsets[block]:self.vertex_offsets[block + 1]]

    def quality(self) -> GraphQuality:
        size = np.sqrt(self.volume / self.thickness)
        angle = np.zeros(1)
        if self.num_interfaces:
            i, j = self.interface_blocks.T
            dist = np.linalg.norm(self.centroids[j] - self.centroids[i], axis=1)
            angle = np.degrees(np.arccos(np.clip(self.lengths / dist, -1.0, 1.0)))
        return GraphQuality(
            max_angle_deg=float(angle.max()),
            mean_angle_deg=float(angle.mean()),
            size_ratio=float(size.max() / size.min()),
            min_length=float(self.lengths.min()) if self.num_interfaces else float("nan"),
            max_support_offset=float(self.support_offset.max()),
        )

    def _check(self) -> None:
        """The rules every graph satisfies, whoever built it."""
        def need(ok: object, what: str) -> None:
            if not ok:
                raise ValueError(f"invalid AEM block graph: {what}")

        need(self.num_blocks > 0, "it has no blocks")
        for name, tags in (("block", self.block_tags), ("interface", self.interface_tags)):
            need(np.all(np.diff(tags) > 0), f"{name} tags are not strictly increasing")
            need(not len(tags) or (tags[0] >= 1 and tags[-1] <= MAX_TAG),
                 f"{name} tags leave the range 1 to {MAX_TAG}")
        for name in ("centroids", "vertices", "face_points", "crossing_points", "support_offset"):
            need(np.all(np.isfinite(getattr(self, name))), f"{name} has a non-finite value")
        for name in ("thickness", "density", "volume", "mass", "inertia",
                     "interface_springs", "interface_thickness", "lengths", "crossing_areas"):
            need(np.all(getattr(self, name) > 0), f"{name} has a value that is not positive")
        pairs = self.interface_blocks
        need(np.all((pairs[:, 0] < pairs[:, 1]) & (pairs[:, 0] >= 0)
                    & (pairs[:, 1] < self.num_blocks)), "an interface names a bad block pair")
        need(np.all(self.support_offset >= 0), "support_offset has a negative value")
        need(len(self.region_materials) == len(self.region_names), "a region has no material")
        for name in ("normals", "crossing_axes"):
            need(np.allclose(np.linalg.norm(getattr(self, name), axis=1), 1.0),
                 f"{name} has a vector that is not a unit vector")
