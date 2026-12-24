"""Candidate pairs of overlapping boxes, by binning them on a uniform grid."""
from __future__ import annotations

import numpy as np

# Bin entries allowed per box before the bins are made larger.
_ENTRIES_PER_BOX = 16


def expand_ranges(start: np.ndarray, count: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Owner and value of every integer in the ranges ``start[i] .. start[i] + count[i] - 1``."""
    owner = np.repeat(np.arange(len(count)), count)
    first = np.cumsum(count) - count
    return owner, start[owner] + np.arange(len(owner)) - first[owner]


def box_pairs(
    lo_a: np.ndarray, hi_a: np.ndarray, lo_b: np.ndarray, hi_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Positions ``(a, b)`` of the 2D boxes that overlap, each pair once.

    The order depends only on the input."""
    empty = np.zeros(0, dtype=np.int64)
    if not len(lo_a) or not len(lo_b):
        return empty, empty
    lo, hi = np.concatenate([lo_a, lo_b]), np.concatenate([hi_a, hi_b])
    origin = lo.min(axis=0)
    span = float((hi.max(axis=0) - origin).max())
    h = max(2.0 * float(np.median((hi - lo).max(axis=1))), span * 1e-6)
    if h <= 0.0:
        h = 1.0
    while True:
        first = np.floor((lo - origin) / h).astype(np.int64)
        count = np.floor((hi - origin) / h).astype(np.int64) - first + 1
        if count.prod(axis=1).sum() <= _ENTRIES_PER_BOX * len(lo):
            break
        h *= 2.0
    rows = int(first[:, 1].max() + count[:, 1].max()) + 1
    column_box, column = expand_ranges(first[:, 0], count[:, 0])
    entry, row = expand_ranges(first[column_box, 1], count[column_box, 1])
    box, bins = column_box[entry], column[entry] * rows + row

    is_a = box < len(lo_a)
    box_a, bin_a = box[is_a], bins[is_a]
    box_b, bin_b = box[~is_a] - len(lo_a), bins[~is_a]
    order = np.argsort(bin_b, kind="stable")
    box_b, bin_b = box_b[order], bin_b[order]
    left = np.searchsorted(bin_b, bin_a, "left")
    entry, position = expand_ranges(left, np.searchsorted(bin_b, bin_a, "right") - left)
    a, b = box_a[entry], box_b[position]
    # Two boxes can share several bins. Keep the pair in the bin that holds the
    # low corner of their overlap, so it appears once.
    corner = np.maximum(first[a], first[len(lo_a) + b])
    hit = (corner[:, 0] * rows + corner[:, 1] == bin_a[entry])
    a, b = a[hit], b[hit]
    hit = np.all((lo_a[a] <= hi_b[b]) & (lo_b[b] <= hi_a[a]), axis=1)
    return a[hit], b[hit]
