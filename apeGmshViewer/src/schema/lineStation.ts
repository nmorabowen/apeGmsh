// Line-station vocabulary: the canonical beam components, their aliases, and the
// local-axes quaternion's z row. The one copy (VR3-e, #3190): reader/ladruno.ts,
// reader/results.ts, reader/ladrunoLocalAxes.ts, state/types/lineDiagram.ts and
// state/lineDiagram.ts each held or re-exported a copy before; they re-export
// this file now, so the reader and the state read the same table.
// test/schema/lineStation.test.ts pins every name and quaternion.

/** Canonical line-station components (force resultants and generalized section deformations). */
export const LINE_STATION_COMPONENTS = [
  "N",
  "Vy",
  "Vz",
  "T",
  "My",
  "Mz",
  "eps",
  "gammaY",
  "gammaZ",
  "theta",
  "kappaY",
  "kappaZ",
] as const;

export type LineStationComponent = (typeof LINE_STATION_COMPONENTS)[number];

// A Map, not a plain object: a plain-object lookup answers an inherited key
// ("constructor", "toString", "__proto__") with a function or Object.prototype
// instead of null (#3198).
const CANONICAL_COMPONENT_ALIASES: ReadonlyMap<string, LineStationComponent> = new Map<string, LineStationComponent>([
  ["N", "N"], ["axial_force", "N"],
  ["Vy", "Vy"], ["shear_y", "Vy"],
  ["Vz", "Vz"], ["shear_z", "Vz"],
  ["T", "T"], ["torsion", "T"],
  ["My", "My"], ["bending_moment_y", "My"],
  ["Mz", "Mz"], ["bending_moment_z", "Mz"],
  ["eps", "eps"], ["axial_strain", "eps"],
  ["gammaY", "gammaY"], ["shear_strain_y", "gammaY"],
  ["gammaZ", "gammaZ"], ["shear_strain_z", "gammaZ"],
  ["theta", "theta"], ["torsional_strain", "theta"],
  ["kappaY", "kappaY"], ["curvature_y", "kappaY"],
  ["kappaZ", "kappaZ"], ["curvature_z", "kappaZ"],
]);

/** Normalize a short (`"Mz"`) or canonical (`"bending_moment_z"`) line-station component name. */
export function normalizeLineStationComponent(raw: string): LineStationComponent | null {
  return CANONICAL_COMPONENT_ALIASES.get(raw.trim()) ?? null;
}

/**
 * Convert a scalar-first unit quaternion `(w, x, y, z)` (global -> local,
 * schema §5, where rows `(0, 1, 2)` of the 3x3 matrix are `(x_local, y_local, z_local)`)
 * into row 2 (`z_local` in global coords), matching Python `LocalAxes.matrices`
 * (`src/apeGmsh/results/_slabs.py`) and `axes_from_quaternion` (`_beam_geometry.py`).
 */
export function quaternionToZRec(w: number, x: number, y: number, z: number): [number, number, number] {
  const norm = Math.hypot(w, x, y, z);
  if (!Number.isFinite(norm) || norm < 1e-15) return [Number.NaN, Number.NaN, Number.NaN];
  const wn = w / norm;
  const xn = x / norm;
  const yn = y / norm;
  const zn = z / norm;
  return [
    2 * (xn * zn - yn * wn),
    2 * (yn * zn + xn * wn),
    1 - 2 * (xn * xn + yn * yn),
  ];
}
