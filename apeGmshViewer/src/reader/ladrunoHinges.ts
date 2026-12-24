// The Ladruno beams' `hingeSummary` columns, moved out of reader/ladruno.ts unchanged (VR4-c, #3215).

/** The `.ladruno` token of the Ladruno beams' hinge rotations and moments. */
export const HINGE_TOKEN = "hingeSummary";
/** The columns every hinge read returns, in this order; a 2-D file fills the first four. */
export const HINGE_COLUMNS = ["thetaZ_i", "Mz_i", "thetaZ_j", "Mz_j", "thetaY_i", "My_i", "thetaY_j", "My_j"] as const;
export const HINGE_2D_NAMES: Readonly<Record<string, string>> = { theta_i: "thetaZ_i", M_i: "Mz_i", theta_j: "thetaZ_j", M_j: "Mz_j" };
/** A stage holding more `hingeSummary` values than this is not scanned for its colour range. */
export const HINGE_RANGE_MAX_VALUES = 4_000_000;

/** Each `HINGE_COLUMNS` entry's column in a bucket with `names` (-1: not recorded), or null when a name is not a hinge column. */
export function hingeColumnsOf(names: readonly string[]): Int32Array | null {
  const out = new Int32Array(HINGE_COLUMNS.length).fill(-1);
  for (let c = 0; c < names.length; c++) {
    const at = (HINGE_COLUMNS as readonly string[]).indexOf(HINGE_2D_NAMES[names[c]!] ?? names[c]!);
    if (at < 0 || out[at] !== -1) return null;
    out[at] = c;
  }
  return out[0] === -1 || out[1] === -1 || out[2] === -1 || out[3] === -1 ? null : out;
}
