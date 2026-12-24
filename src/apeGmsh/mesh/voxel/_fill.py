"""Inside/outside at voxel centres by winding number.

The winding number of a closed, oriented surface about a point is the signed
number of times a ray from the point crosses it. Along each vertical column of
voxel centres, the crossings of the ``+z`` ray are found once and accumulated
from below, so every centre of the column gets its winding number in one pass
(the method of the ``fe_voxel.py`` prototype). Overlapping shells add their
windings, so a centre inside two shells has winding 2 and is still inside.

That count equals the generalized winding number (Jacobson et al. 2013) when
the surface is closed. Where it is not (an open edge, a missing patch), the
column's crossings do not sum to zero, and the answer would depend on the ray's
direction. Those columns only are evaluated by the generalized winding number
itself, the solid-angle sum over every triangle, and a centre is inside when it
exceeds ``1/2``.
"""
from __future__ import annotations

from itertools import pairwise

import numpy as np

__all__ = ["winding_fill"]

#: Ray offset in the cell, as a fraction of the cell: an irrational-looking shift
#: that keeps a ray off the edges and vertices of a mesh with round coordinates,
#: where a crossing would be counted by both triangles sharing the edge.
_RAY_JITTER = (1.0e-7 * np.sqrt(2.0), 1.0e-7 * np.sqrt(3.0))
#: Point x triangle pairs per solid-angle batch.
_GWN_BATCH = 1 << 22
#: Clusters per axis of the far-field grid, and the distance (in cluster radii)
#: beyond which a cluster counts by its dipole term.
_CLUSTERS = 64
_FAR = 2.5


def _column_crossings(P: np.ndarray, F: np.ndarray, lo_xy: np.ndarray, h_xy: float,
                      nx: int, ny: int, jitter: bool) -> tuple[np.ndarray, ...]:
    """``(column, z, sign)`` of every crossing of a ``+z`` ray through a column centre."""
    T = P[F]
    n_z = ((T[:, 1, 0] - T[:, 0, 0]) * (T[:, 2, 1] - T[:, 0, 1])
           - (T[:, 1, 1] - T[:, 0, 1]) * (T[:, 2, 0] - T[:, 0, 0]))
    keep = n_z != 0.0
    T, n_z = T[keep], n_z[keep]
    dx, dy = (_RAY_JITTER if jitter else (0.0, 0.0))
    ox, oy = lo_xy[0] + (0.5 + dx) * h_xy, lo_xy[1] + (0.5 + dy) * h_xy
    i0 = np.ceil((T[:, :, 0].min(1) - ox) / h_xy).astype(np.int64)
    i1 = np.floor((T[:, :, 0].max(1) - ox) / h_xy).astype(np.int64)
    j0 = np.ceil((T[:, :, 1].min(1) - oy) / h_xy).astype(np.int64)
    j1 = np.floor((T[:, :, 1].max(1) - oy) / h_xy).astype(np.int64)
    i0, j0 = np.maximum(i0, 0), np.maximum(j0, 0)
    i1, j1 = np.minimum(i1, nx - 1), np.minimum(j1, ny - 1)
    cols, zs, sgn = [], [], []
    if T.shape[0] == 0:
        return np.zeros(0, np.int64), np.zeros(0), np.zeros(0)
    span_i = int(max(0, (i1 - i0).max())) + 1
    span_j = int(max(0, (j1 - j0).max())) + 1
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    d = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    for di in range(span_i):
        for dj in range(span_j):
            ii, jj = i0 + di, j0 + dj
            k = np.flatnonzero((ii <= i1) & (jj <= j1))
            if k.size == 0:
                continue
            px, py = ox + ii[k] * h_xy, oy + jj[k] * h_xy
            ak, bk, ck, dk = a[k], b[k], c[k], d[k]
            l1 = ((bk[:, 1] - ck[:, 1]) * (px - ck[:, 0])
                  + (ck[:, 0] - bk[:, 0]) * (py - ck[:, 1])) / dk
            l2 = ((ck[:, 1] - ak[:, 1]) * (px - ck[:, 0])
                  + (ak[:, 0] - ck[:, 0]) * (py - ck[:, 1])) / dk
            l3 = 1.0 - l1 - l2
            hit = (l1 >= 0) & (l2 >= 0) & (l3 >= 0)
            if not hit.any():
                continue
            kh = k[hit]
            z = l1[hit] * ak[hit, 2] + l2[hit] * bk[hit, 2] + l3[hit] * ck[hit, 2]
            cols.append(ii[kh] * ny + jj[kh])
            zs.append(z)
            sgn.append(-np.sign(n_z[kh]))  # a down-facing triangle is entered going up: +1
    if not cols:
        return np.zeros(0, np.int64), np.zeros(0), np.zeros(0)
    return np.concatenate(cols), np.concatenate(zs), np.concatenate(sgn)


def _gwn_exact(points: np.ndarray, A: np.ndarray, B: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Solid-angle sum / 4 pi of the triangles ``(A, B, C)`` at ``points`` (Van Oosterom-Strackee)."""
    out = np.zeros(len(points))
    if len(A) == 0:
        return out
    step = max(1, _GWN_BATCH // len(A))
    for s in range(0, len(points), step):
        q = points[s:s + step, None, :]
        a, b, c = A[None] - q, B[None] - q, C[None] - q
        la, lb, lc = (np.linalg.norm(a, axis=2), np.linalg.norm(b, axis=2),
                      np.linalg.norm(c, axis=2))
        det = np.einsum("pti,pti->pt", a, np.cross(b, c))
        den = (la * lb * lc + np.einsum("pti,pti->pt", a, b) * lc
               + np.einsum("pti,pti->pt", b, c) * la + np.einsum("pti,pti->pt", c, a) * lb)
        out[s:s + step] = 2.0 * np.arctan2(det, den).sum(axis=1) / (4.0 * np.pi)
    return out


def _gwn(points: np.ndarray, P: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Generalized winding number at ``points``.

    Triangles are binned into clusters on a uniform grid. A cluster farther
    from the point than ``_FAR`` times its radius contributes its dipole term,
    ``(p_c - q) . N_c / (4 pi |p_c - q|^3)`` with ``N_c`` the cluster's summed
    area vector (the far-field term of Barill et al. 2018); the others are
    summed exactly, triangle by triangle.
    """
    A, B, C = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    area_vec = 0.5 * np.cross(B - A, C - A)
    area = np.linalg.norm(area_vec, axis=1)
    cen = (A + B + C) / 3.0
    lo, hi = P.min(0), P.max(0)
    size = max(float((hi - lo).max()) / _CLUSTERS, 1e-300)
    cell = np.floor((cen - lo) / size).astype(np.int64)
    key = (cell[:, 0] * (_CLUSTERS + 1) + cell[:, 1]) * (_CLUSTERS + 1) + cell[:, 2]
    order = np.argsort(key, kind="stable")
    ukey, start, inv = np.unique(key[order], return_index=True, return_inverse=True)
    n_cl = ukey.size
    w = np.maximum(area[order], 1e-300)
    p_c = np.zeros((n_cl, 3))
    np.add.at(p_c, inv, cen[order] * w[:, None])
    p_c /= np.bincount(inv, weights=w, minlength=n_cl)[:, None]
    N_c = np.zeros((n_cl, 3))
    np.add.at(N_c, inv, area_vec[order])
    r_v = np.max(np.stack([np.linalg.norm(X[order] - p_c[inv], axis=1) for X in (A, B, C)]),
                 axis=0)
    r_c = np.zeros(n_cl)
    np.maximum.at(r_c, inv, r_v)
    bounds = np.r_[start, order.size]
    out = np.zeros(len(points))
    near_of: list[list[np.ndarray]] = [[] for _ in range(n_cl)]
    step = max(1, _GWN_BATCH // (4 * n_cl))
    for s in range(0, len(points), step):
        q = points[s:s + step]
        d = p_c[None] - q[:, None]
        dist = np.linalg.norm(d, axis=2)
        far = dist > _FAR * r_c[None]
        dip = np.einsum("qci,ci->qc", d, N_c) / np.where(far, dist, 1.0) ** 3
        out[s:s + step] = np.where(far, dip, 0.0).sum(axis=1) / (4.0 * np.pi)
        qi, ci = np.nonzero(~far)
        if qi.size:
            o = np.argsort(ci, kind="stable")
            qi, ci = qi[o] + s, ci[o]
            cut = np.flatnonzero(np.diff(ci)) + 1
            for qs, c in zip(np.split(qi, cut), ci[np.r_[0, cut]]):
                near_of[int(c)].append(qs)
    for c, chunks in enumerate(near_of):
        if not chunks:
            continue
        qs = np.concatenate(chunks)
        tri = order[bounds[c]:bounds[c + 1]]
        out[qs] += _gwn_exact(points[qs], A[tri], B[tri], C[tri])
    return out


def winding_fill(P: np.ndarray, F: np.ndarray, lo: np.ndarray, h_xy: float, h_z: float,
                 shape: tuple[int, int, int], *, method: str = "gwn",
                 jitter: bool = True) -> tuple[np.ndarray, int]:
    """Occupancy ``(nx, ny, nz)`` of the voxel centres ``lo + (idx + 1/2) h``.

    Returns ``(solid, n_open)``: ``n_open`` is the number of voxel centres whose
    column crosses an open part of the surface and was decided by the
    generalized winding number. ``method="ray"`` decides those columns by the
    ``+z`` ray from below too (the prototype's rule) and reports 0.
    """
    if method not in ("gwn", "ray"):
        raise ValueError(f"winding_fill: method must be 'gwn' or 'ray', got {method!r}")
    nx, ny, nz = shape
    cols, zhit, sgn = _column_crossings(P, F, lo[:2], h_xy, nx, ny, jitter)
    solid = np.zeros(shape, bool)
    if cols.size == 0:
        return solid, 0
    order = np.lexsort((zhit, cols))
    cols, zhit, sgn = cols[order], zhit[order], sgn[order]
    zc = lo[2] + (np.arange(nz) + 0.5) * h_z
    starts = np.r_[0, np.flatnonzero(np.diff(cols)) + 1, cols.size]
    open_cols: list[int] = []
    for s, e in pairwise(starts):
        col = int(cols[s])
        w = np.cumsum(sgn[s:e])
        if w[-1] != 0 and method == "gwn":
            open_cols.append(col)
            continue
        idx = np.searchsorted(zhit[s:e], zc, side="right") - 1
        wz = np.where(idx >= 0, w[np.clip(idx, 0, None)], 0)
        i, j = divmod(col, ny)
        solid[i, j] = wz > 0
    n_open = 0
    if open_cols:
        oc = np.asarray(open_cols, dtype=np.int64)
        ii, jj = np.divmod(oc, ny)
        pts = np.column_stack([
            np.repeat(lo[0] + (ii + 0.5) * h_xy, nz),
            np.repeat(lo[1] + (jj + 0.5) * h_xy, nz),
            np.tile(zc, oc.size)])
        inside = (_gwn(pts, P, F) > 0.5).reshape(oc.size, nz)
        solid[ii, jj] = inside
        n_open = int(pts.shape[0])
    return solid, n_open
