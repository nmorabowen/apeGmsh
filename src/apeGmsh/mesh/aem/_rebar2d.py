"""Where 2D bars cross the interfaces between blocks.

A bar can pass exactly through a mesh node, lie on a mesh line or end on a face.
Deciding those cases one face at a time loses steel: a bar through the corner of
four blocks belongs to both mesh lines, and one of the two cuts would be left
without it. So the bar is followed as a path, moved off the mesh by a distance
far below the block size. Every segment moves the same way, except one that would
leave the blocks: it takes the other side of its own line. A segment that has
blocks on one side here and on the other side there changes sides in between,
where it crosses the face it lies on. Corners follow from the segments they join.
The path then crosses faces one at a time, and any crack that separates its two
ends cuts the full bar area.
"""
from __future__ import annotations

from itertools import pairwise

import numpy as np

from ._pairs import box_pairs

# Shift as a fraction of the median face length. It must stay above the tolerance
# that bonds faces (1e-6) and well below any real cover.
_SHIFT = 1e-5
_ANGLES = np.radians(37.2 + np.arange(37) * 180.0 / 37)  # directions to choose from
_CLEAR = np.radians(1.0)
_PARALLEL = 0.2  # two directions with a smaller sine count as parallel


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


def _inside_spans(
    a: np.ndarray, b: np.ndarray, quads: np.ndarray, size: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The parts of segments inside blocks: segment, and where it enters and leaves (0 to 1)."""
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
    some = leave > enter
    return s[some], enter[some], leave[some]


def _sides(
    start: np.ndarray, end: np.ndarray, off: np.ndarray, quads: np.ndarray, size: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pieces of the segments, each with one side of its line: segment, from, to, turned.

    ``off`` is the usual side. A segment that leaves the blocks there takes the
    other one, for its whole length if it can.
    """
    n = len(start)
    length = np.linalg.norm(end - start, axis=1)
    # The slack ignores what a sideways move changes at the two ends.
    slack = np.minimum(20.0 * _SHIFT * size / length, 0.5)
    s, enter, leave = _inside_spans(start + off, end + off, quads, size)
    out = np.flatnonzero(np.bincount(s, leave - enter, n) < 1.0 - slack)
    turned = np.zeros(n, dtype=bool)
    pieces = {}
    if len(out):
        spans = [(out[t], e, v) for t, e, v in [
            _inside_spans(start[out] + sign * off[out], end[out] + sign * off[out], quads, size)
            for sign in (1.0, -1.0)]]
        for i in out:
            here = [(e[t == i], v[t == i]) for t, e, v in spans]
            cut = np.unique(np.concatenate([[0.0, 1.0], *(x for pair in here for x in pair)]))
            cut = np.append(cut[:-1][np.diff(cut) > 1e-3 * slack[i]], 1.0)
            mid, width = 0.5 * (cut[1:] + cut[:-1]), np.diff(cut)
            usual, other = (
                ((e[:, None] < mid) & (mid < v[:, None])).any(axis=0) for e, v in here)
            gain = width[other & ~usual].sum()
            lost = width[usual & ~other].sum()
            if min(gain, lost) <= slack[i]:
                turned[i] = gain > lost + slack[i]
                continue
            # Follow the segment and change sides only where the other one is needed.
            only = np.flatnonzero((usual != other) & (width > slack[i]))
            at, side = [0.0], [bool(other[only[0]])]
            for c, d in pairwise(only):
                if other[d] != side[-1]:
                    # In the last stretch before it that has both sides, or neither.
                    at.append(mid[d - 1] if d - c > 1 else cut[d])
                    side.append(bool(other[d]))
            pieces[i] = (at, side)
    if not pieces:
        return np.arange(n), np.zeros(n), np.ones(n), turned
    rows = [(i, t, u, w) for i in range(n)
            for at, side in [pieces.get(i, ([0.0], [turned[i]]))]
            for t, u, w in zip(at, [*at[1:], 1.0], side)]
    k, t, u, w = zip(*rows)
    return np.array(k), np.array(t), np.array(u), np.array(w, dtype=bool)


def _in_a_block(points: np.ndarray, quads: np.ndarray) -> np.ndarray:
    n, k = box_pairs(points, points, quads.min(axis=1), quads.max(axis=1))
    ok = np.ones(len(n), dtype=bool)
    for m in range(4):
        p = quads[k, m]
        ok &= _cross(quads[k, (m + 1) % 4] - p, points[n] - p) >= 0
    return np.bincount(n[ok], minlength=len(points)) > 0


def _shift_direction(lines: np.ndarray) -> np.ndarray:
    """A unit vector that is parallel to none of ``lines``, or as far from them as can be."""
    angle = np.unique(np.arctan2(lines[:, 1], lines[:, 0]) % np.pi)
    angle = np.concatenate([[angle[-1] - np.pi], angle, [angle[0] + np.pi]])
    trial = _ANGLES % np.pi
    k = np.searchsorted(angle, trial)
    clear = np.minimum(trial - angle[k - 1], angle[k] - trial)
    best = _ANGLES[np.argmax(clear >= min(_CLEAR, clear.max()))]
    return np.array([np.cos(best), np.sin(best)])


def _corner(
    move: np.ndarray, normal: np.ndarray, turned: np.ndarray, k: np.ndarray, m: np.ndarray,
) -> np.ndarray:
    """Shift of the point shared by segments ``k`` and ``m``: it lies on both shifted lines."""
    swap = turned[m] & ~turned[k]
    k, m = np.where(swap, m, k), np.where(swap, k, m)
    det = _cross(normal[k], normal[m])
    flat = np.abs(det) < _PARALLEL
    det = np.where(flat, 1.0, det)
    ck, cm = (np.einsum("nk,nk->n", move[v], normal[v]) for v in (k, m))
    x = (ck * normal[m, 1] - cm * normal[k, 1]) / det
    y = (cm * normal[k, 0] - ck * normal[m, 0]) / det
    return np.where(flat[:, None], move[k], np.stack([x, y], axis=1))


def _keep_inside(
    points: np.ndarray, shift: np.ndarray, move: np.ndarray, normal: np.ndarray,
    k: np.ndarray, m: np.ndarray, quads: np.ndarray,
) -> np.ndarray:
    """Shifts of the points where ``k`` and ``m`` meet, none of which leaves the blocks.

    A bar bent at the outline would otherwise pass from one block to the next
    outside the model, and cross nothing.
    """
    shift = shift.copy()
    out = np.flatnonzero(~_in_a_block(points + shift, quads))
    trials = []
    for v in (k[out], m[out]):  # first the shifts that keep a segment on its side
        across = np.einsum("nk,nk->n", move[v], normal[v])[:, None] * normal[v]
        trials += [move[v], 2.0 * across - move[v]]
    for turn in np.arange(1, 16) * np.pi / 8:
        c, s = np.cos(turn), np.sin(turn)
        trials.append(move[k[out]] @ np.array([[c, s], [-s, c]]))
    if len(out):
        each = np.array(trials)
        good = _in_a_block((points[out] + each).reshape(-1, 2), quads).reshape(len(each), -1)
        found = good.any(axis=0)
        shift[out[found]] = each[np.argmax(good, axis=0), np.arange(len(out))][found]
    return shift


def _off_the_mesh(
    start: np.ndarray, end: np.ndarray, bar: np.ndarray, faces: np.ndarray, quads: np.ndarray,
    size: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The bars as paths moved off the mesh lines and nodes.

    Returns the two ends of each piece, the segment it belongs to, and where on
    that segment it starts and stops (0 to 1). A piece that changes sides starts
    and stops at the same place.
    """
    d = end - start
    length = np.linalg.norm(d, axis=1)
    normal = np.stack([d[:, 1], -d[:, 0]], axis=1) / length[:, None]
    base = _SHIFT * size * _shift_direction(np.concatenate([faces[:, 1] - faces[:, 0], d]))
    off = (normal @ base)[:, None] * normal

    of, t0, t1, turned = _sides(start, end, off, quads, size)
    start, end = start[of] + t0[:, None] * d[of], start[of] + t1[:, None] * d[of]
    bar, normal, off = bar[of], normal[of], off[of]
    move = np.where(turned[:, None], base - 2.0 * off, base)
    across = np.where(turned[:, None], -off, off)

    def own(points: np.ndarray, k: np.ndarray, other: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Shifts that keep ``k`` and ``other`` on their own sides, both within the blocks."""
        u, v = move[k], move[other]
        back_u, back_v = 2.0 * across[k] - u, 2.0 * across[other] - v
        good = _in_a_block(points + u, quads) & _in_a_block(points + v, quads)
        back = _in_a_block(points + back_u, quads) & _in_a_block(points + back_v, quads)
        swap = (back & ~good)[:, None]
        return np.where(swap, back_u, u), np.where(swap, back_v, v)

    def opposed(k: np.ndarray, m: np.ndarray) -> np.ndarray:
        """Whether two pieces run along one line on different sides of it."""
        return (turned[k] != turned[m]) & (np.abs(_cross(normal[k], normal[m])) < _PARALLEL)

    at_start, at_end = move.copy(), move.copy()
    k = np.flatnonzero(bar[1:] == bar[:-1])
    side = opposed(k, k + 1)
    j, k = k[side], k[~side]
    at_end[k] = at_start[k + 1] = _keep_inside(
        end[k], _corner(move, normal, turned, k, k + 1), move, normal, k, k + 1, quads)
    at_end[j], at_start[j + 1] = own(end[j], j, j + 1)
    # Pieces that change sides: sort key, the two ends, segment and place.
    changes = [(i + 0.5, end[i] + at_end[i], end[i] + at_start[i + 1], of[i], t1[i]) for i in j]

    # Bar ends at the same place move together, so bars that meet act as one. A
    # closed stirrup meets itself.
    first = np.flatnonzero(np.diff(bar, prepend=-1))
    last = np.append(first[1:], len(bar)) - 1
    segment = np.concatenate([first, last])
    points = np.concatenate([start[first], end[last]])
    place = np.round(points / (1e-6 * size))
    _, group = np.unique(place, axis=0, return_inverse=True)
    order = np.argsort(group.ravel(), kind="stable")
    met = []
    for ends in np.split(order, np.flatnonzero(np.diff(group.ravel()[order])) + 1):
        if len(ends) > 1:
            ends = ends[np.argsort(~turned[segment[ends]], kind="stable")]
            sine = np.abs(_cross(normal[segment[ends[0]]], normal[segment[ends]])) >= _PARALLEL
            met.append((ends, segment[ends[0]], segment[ends[np.argmax(sine)]]))
    if met:
        k, m = (np.array([row[c] for row in met]) for c in (1, 2))
        shifts = _keep_inside(
            points[[row[0][0] for row in met]], _corner(move, normal, turned, k, m),
            move, normal, k, m, quads)
        for (ends, lead, _), shift in zip(met, shifts):
            here = points[ends[:1]]
            facing = segment[ends[opposed(lead, segment[ends])]]
            if len(facing) and (np.abs(_cross(normal[lead], normal[segment[ends]])) < _PARALLEL).all():
                shift = own(here, np.array([lead]), facing[:1])[0][0]
            for e in ends:
                i, starts, mine = segment[e], e < len(first), shift
                if opposed(lead, i):
                    # It keeps its side, and a change of sides joins it to the others.
                    mine = own(here, np.array([i]), np.array([lead]))[0][0]
                    path = (here[0] + shift, here[0] + mine)
                    changes.append((i - 0.25, *path, of[i], t0[i]) if starts
                                   else (i + 0.25, *path[::-1], of[i], t1[i]))
                (at_start if starts else at_end)[i] = mine
    a, b = start + at_start, end + at_end
    if changes:
        key, ja, jb, js, jt = (np.array(c) for c in zip(*changes))
        order = np.argsort(np.concatenate([np.arange(len(a)), key]), kind="stable")
        a, b = np.concatenate([a, ja])[order], np.concatenate([b, jb])[order]
        of = np.concatenate([of, js])[order]
        t0, t1 = np.concatenate([t0, jt])[order], np.concatenate([t1, jt])[order]
    return a, b, of, t0, t1


def _drop_loops(
    order: np.ndarray, bar: np.ndarray, blocks: np.ndarray, point: np.ndarray,
    along: np.ndarray, size: float,
) -> np.ndarray:
    """``order`` (along the bars) without tiny loops that return to the block they left.

    A bar bent on a mesh line or node only touches it there, but the shift can
    push the bend through. A loop is tiny in space and ``along`` the bar, so the two
    legs of a narrow hairpin are none. ``blocks`` holds the block before and after
    each crossing, so dropping a loop leaves the path connected.
    """
    step = np.linalg.norm(np.diff(point[order], axis=0), axis=1)
    apart = (step >= 50.0 * _SHIFT * size) | (np.diff(along[order]) >= 2000.0 * _SHIFT * size)
    apart |= np.diff(bar[order]) != 0
    # Crossings at one point can sort in the wrong order; those are not a loop.
    apart |= blocks[order[1:], 0] != blocks[order[:-1], 1]
    place = np.concatenate([[0], np.cumsum(apart)])
    size = 2
    while size <= int(np.bincount(place).max(initial=0)):
        i = np.arange(len(order) - size + 1)
        j = i + size - 1
        loops = i[(place[i] == place[j]) & (blocks[order[i], 0] == blocks[order[j], 1])]
        if len(loops):
            keep = np.ones(len(order), dtype=bool)
            for k in loops:
                if keep[k:k + size].all():
                    keep[k:k + size] = False
            order, place, size = order[keep], place[keep], 2
        else:
            size += 1
    return order


def bar_crossings(
    bars: list[np.ndarray], faces: np.ndarray, pairs: np.ndarray, quads: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Crossings of polylines ``bars`` with ``faces`` (ni, 2, 2).

    ``pairs`` holds the two blocks of each face; the first is on its left.
    Returns the interface, the bar, the point and the bar axis of each crossing,
    ordered by interface and bar, and along the bar where one crosses a face twice.
    """
    if not bars or not len(faces):
        none = np.zeros(0, dtype=np.int64)
        return none, none, np.zeros((0, 2)), np.zeros((0, 2))
    start = np.concatenate([p[:-1] for p in bars])
    end = np.concatenate([p[1:] for p in bars])
    bar = np.repeat(np.arange(len(bars)), [len(p) - 1 for p in bars])
    # Points along a straight part of a bar are no joints.
    d = end - start
    length = np.linalg.norm(d, axis=1)
    unit = d / length[:, None]
    joint = (np.diff(bar) != 0) | (np.abs(_cross(unit[1:], unit[:-1])) > 1e-9)
    joint |= np.einsum("nk,nk->n", unit[1:], unit[:-1]) < 0
    first = np.append(0, np.flatnonzero(joint) + 1)
    start, end = start[first], end[np.append(first[1:], len(end)) - 1]
    bar = bar[first]
    length = np.linalg.norm(end - start, axis=1)
    before = np.cumsum(length) - length

    size = float(np.median(np.linalg.norm(faces[:, 1] - faces[:, 0], axis=1)))
    a, b, of, t0, t1 = _off_the_mesh(start, end, bar, faces, quads, size)
    axes = ((end - start) / length[:, None])[of]
    bar = bar[of]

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
    along = before[of[s]] + (t0[s] + along_bar * (t1 - t0)[s]) * length[of[s]]
    from_first = face_a[hit] >= 0
    blocks = np.where(from_first[:, None], pairs[f], pairs[f][:, ::-1])
    order = _drop_loops(np.lexsort((along_bar, s)), bar[s], blocks, point, along, size)
    order = order[np.lexsort((along_bar[order], s[order], bar[s[order]], f[order]))]
    return f[order], bar[s][order], point[order], axes[s][order]
