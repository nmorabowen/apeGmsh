"""Triangle-surface input for the voxel producer: STL reading and vertex welding."""
from __future__ import annotations

import os
import re
import struct
from pathlib import Path

import numpy as np

__all__ = ["read_stl", "weld"]

_STL_TRI = np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])


def read_stl(path: str | os.PathLike[str]) -> np.ndarray:
    """Triangles of a binary or ASCII STL as an ``(T, 3, 3)`` float64 array.

    A binary file is recognised by its size (``84 + 50 T`` bytes); anything
    else is read as ASCII ``vertex x y z`` lines. The file is only read.
    """
    p = Path(path)
    with p.open("rb") as f:
        head = f.read(84)
        if len(head) == 84:
            (count,) = struct.unpack("<I", head[80:84])
            if p.stat().st_size == 84 + 50 * count:
                return np.frombuffer(f.read(50 * count), dtype=_STL_TRI)["v"].astype(
                    np.float64)
    text = p.read_text(errors="ignore")
    nums = re.findall(r"vertex\s+(\S+)\s+(\S+)\s+(\S+)", text)
    if not nums or len(nums) % 3:
        raise ValueError(f"read_stl: {p} is neither a binary STL nor an ASCII STL with "
                         "whole triangles")
    return np.asarray(nums, dtype=np.float64).reshape(-1, 3, 3)


def weld(triangles: np.ndarray, tol: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
    """Merge vertices closer than ``tol`` (on a quantised grid) and drop collapsed triangles.

    Returns ``(points (P, 3), faces (F, 3))``. Each merged vertex keeps the
    coordinates of one of its originals, so no vertex moves by more than ``tol``.
    """
    tris = np.asarray(triangles, dtype=np.float64)
    if tris.ndim != 3 or tris.shape[1:] != (3, 3) or tris.shape[0] < 1:
        raise ValueError(f"weld: triangles must be (T, 3, 3) with T >= 1, got {tris.shape}")
    if not np.all(np.isfinite(tris)):
        raise ValueError("weld: triangles hold non-finite coordinates")
    v = tris.reshape(-1, 3)
    q = np.round(v / tol).astype(np.int64)
    order = np.lexsort((q[:, 2], q[:, 1], q[:, 0]))
    qs = q[order]
    new = np.ones(len(qs), bool)
    new[1:] = np.any(qs[1:] != qs[:-1], axis=1)
    ids = np.cumsum(new) - 1
    inv = np.empty(len(q), np.int64)
    inv[order] = ids
    pts = v[order][new]
    f = inv.reshape(-1, 3)
    good = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
    return pts, f[good]
