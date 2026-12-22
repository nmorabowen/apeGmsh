"""Where 2D bars cross the interfaces between blocks.

A bar can pass exactly through a mesh node, lie on a mesh line or end on a face.
Deciding those cases one face at a time loses steel: a bar through the corner of
four blocks belongs to both mesh lines, and one of the two cuts would be left
without it. So the bar is followed as a path. Each bar is moved, whole, by a
distance far below the block size, in a direction no mesh is aligned with. It
then crosses faces one at a time, and any crack that separates its two ends
cuts the full bar area.
"""
from __future__ import annotations

import numpy as np

from ._pairs import box_pairs

# Shift as a fraction of the median face length. It must stay well above the
# tolerance that bonds faces (1e-6) and well below any real cover.
_SHIFT = 1e-4
_DIRECTIONS = np.array([[1, 1], [-1, -1], [1, -1], [-1, 1]]) * [0.7965, 0.6046]


def _cross(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def _segment_pairs(
    a: np.ndarray, b: np.ndarray, lo: np.ndarray, hi: np.ndarray, size: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Segment and box positions that may touch. Long segments are cut up first."""
    pieces = np.maximum(1, np.ceil(np.linalg.norm(b - a, axis=1) / (2.0 * size))).astype(np.int64)
    owner = np.repeat(np.arange(len(a)), pieces)
    k = np.arange(len(owner)) - (np.cumsum(pieces) - pieces)[owner]
    step = ((b - a) / pieces[:, None])[owner]
    p = a[owner] + k[:, None] * step
    q, pad = p + step, 1e-6 * size
    piece, box = box_pairs(np.minimum(p, q) - pad, np.maximum(p, q) + pad, lo, hi)
    key = np.unique(owner[piece] * len(lo) + box)
    return key // len(lo), key % len(lo)


def _inside_length(a: np.ndarray, b: np.ndarray, quads: np.ndarray, size: float) -> np.ndarray:
    """Length of each segment that lies inside the blocks (convex, no overlaps)."""
    s, k = _segment_pairs(a, b, quads.min(axis=1), quads.max(axis=1), size)
    enter, leave = np.zeros(len(s)), np.ones(len(s))
    d = (b - a)[s]
    for m in range(4):
        p, edge = quads[k, m], quads[k, (m + 1) % 4] - quads[k, m]
        c0, slope = _cross(edge, a[s] - p), _cross(edge, d)  # inside where c0 + t*slope >= 0
        with np.errstate(divide="ignore", invalid="ignore"):
            t = -c0 / slope
        enter = np.where(slope > 0, np.maximum(enter, t), enter)
        leave = np.where(slope < 0, np.minimum(leave, t), leave)
        leave = np.where((slope == 0) & (c0 < 0), -1.0, leave)
    inside = np.maximum(0.0, leave - enter)
    return np.bincount(s, inside, len(a)) * np.linalg.norm(b - a, axis=1)


def bar_crossings(
    bars: list[np.ndarray], faces: np.ndarray, quads: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Crossings of polylines ``bars`` with ``faces`` (ni, 2, 2).

    Returns the interface, the bar, the point and the bar axis of each crossing,
    ordered by interface and bar, and along the bar where one crosses a face twice.
    """
    if not bars or not len(faces):
        none = np.zeros(0, dtype=np.int64)
        return none, none, np.zeros((0, 2)), np.zeros((0, 2))
    start = np.concatenate([p[:-1] for p in bars])
    end = np.concatenate([p[1:] for p in bars])
    bar = np.repeat(np.arange(len(bars)), [len(p) - 1 for p in bars])
    size = float(np.median(np.linalg.norm(faces[:, 1] - faces[:, 0], axis=1)))
    shifts = _SHIFT * size * _DIRECTIONS

    # A bar on the outline of the model must move inwards, or it would miss every
    # face. Every other bar takes the first direction, so two bars that meet end
    # to end on a face move together and give one crossing.
    n = len(bars)
    slack = 20.0 * _SHIFT * size * np.bincount(bar)
    inside = np.zeros((len(shifts), n))
    inside[0] = np.bincount(bar, _inside_length(start + shifts[0], end + shifts[0], quads, size), n)
    total = np.bincount(bar, np.linalg.norm(end - start, axis=1), n)
    partly_out = (inside[0] < total - slack)[bar]
    for k in range(1, len(shifts)):
        a, b = start[partly_out] + shifts[k], end[partly_out] + shifts[k]
        inside[k] = np.bincount(bar[partly_out], _inside_length(a, b, quads, size), n)
    shift = shifts[np.argmax(inside >= inside.max(axis=0) - slack, axis=0)][bar]
    a, b = start + shift, end + shift

    s, f = _segment_pairs(a, b, faces.min(axis=1), faces.max(axis=1), size)
    p, edge, d = faces[f, 0], faces[f, 1] - faces[f, 0], b[s] - a[s]
    # Both signs come from the shared point alone, so two segments that meet in a
    # joint, or two faces that meet in a node, always agree on its side.
    face_a, face_b = _cross(edge, a[s] - p), _cross(edge, b[s] - p)
    bar_0, bar_1 = _cross(d, p - a[s]), _cross(d, faces[f, 1] - a[s])
    hit = ((face_a >= 0) != (face_b >= 0)) & ((bar_0 >= 0) != (bar_1 >= 0))
    s, f = s[hit], f[hit]
    along_bar = face_a[hit] / (face_a[hit] - face_b[hit])
    on_face = bar_0[hit] / (bar_0[hit] - bar_1[hit])
    point = faces[f, 0] + on_face[:, None] * edge[hit]
    axis = d[hit] / np.linalg.norm(d[hit], axis=1)[:, None]
    order = np.lexsort((along_bar, s, bar[s], f))
    return f[order], bar[s][order], point[order], axis[order]
