// Small numeric helpers shared across src/mesh, src/state and src/reader. Pure,
// and it imports nothing, so every layer may depend on it.

export function signedArea2D(pts: readonly (readonly [number, number])[]): number {
  let a2 = 0;
  for (let i = 0; i < pts.length; i++) {
    const [y0, z0] = pts[i]!;
    const [y1, z1] = pts[(i + 1) % pts.length]!;
    a2 += y0 * z1 - y1 * z0;
  }
  return 0.5 * a2;
}

export function rectLoop(yMin: number, yMax: number, zMin: number, zMax: number): [number, number][] {
  return [
    [yMin, zMin],
    [yMax, zMin],
    [yMax, zMax],
    [yMin, zMax],
  ];
}

/** `lists` end to end, in one typed array. */
export function concatIds(lists: readonly Float64Array[]): Float64Array {
  const all = new Float64Array(lists.reduce((n, l) => n + l.length, 0));
  let o = 0;
  for (const l of lists) {
    all.set(l, o);
    o += l.length;
  }
  return all;
}

/**
 * The first index in [0, n) where `before` is false, or n when it never is.
 * `before` must hold on a prefix of [0, n) and fail on the rest. The midpoint
 * uses `>>> 1`, so it stays non-negative past 2^30.
 * `n` must stay below 2^31, the limit of `lo + hi` under `>>>`.
 */
export function partitionPoint(n: number, before: (i: number) => boolean): number {
  let lo = 0;
  let hi = n;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (before(mid)) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/** The first index of the ascending `a` whose value is not below `v`; `a.length` when there is none. */
export function lowerBound(a: ArrayLike<number>, v: number): number {
  return partitionPoint(a.length, (i) => a[i]! < v);
}

/** The first index of the ascending `a` whose value is above `v`; `a.length` when there is none. */
export function upperBound(a: ArrayLike<number>, v: number): number {
  return partitionPoint(a.length, (i) => a[i]! <= v);
}

/** The first index of `v` in the ascending `a`, or -1. It compares with `===`: -0 finds 0, and NaN finds nothing. */
export function indexOfSorted(a: ArrayLike<number>, v: number): number {
  const i = lowerBound(a, v);
  return i < a.length && a[i] === v ? i : -1;
}
