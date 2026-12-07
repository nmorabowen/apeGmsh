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
