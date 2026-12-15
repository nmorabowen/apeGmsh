// The Ladruno beams' `hingeSummary` columns, moved out of reader/ladruno.ts unchanged (VR4-c, #3215).
// A run that records `hingeRotation` and `hingeMoment` and no `hingeSummary` (LadrunoIMKBeam, as the
// OZIEL pushover does) carries the same eight values in two buckets: `HINGE_PAIR_NAMES` places each of
// their labels in `HINGE_COLUMNS`. The fork's `eleResponse` answers hingeSummary = (hingeRotation,
// hingeMoment) interleaved, end by end and axis by axis (2-D and 3-D, fork f559ab0).

/** The `.ladruno` token of the Ladruno beams' hinge rotations and moments. */
export const HINGE_TOKEN = "hingeSummary";
/** The `.ladruno` tokens that together hold `hingeSummary`'s values: the plastic hinge rotations and the hinge moments. */
export const HINGE_PAIR_TOKENS = { rotation: "hingeRotation", moment: "hingeMoment" } as const;
/** The columns every hinge read returns, in this order; a 2-D file fills the first four. */
export const HINGE_COLUMNS = ["thetaZ_i", "Mz_i", "thetaZ_j", "Mz_j", "thetaY_i", "My_i", "thetaY_j", "My_j"] as const;
export const HINGE_2D_NAMES: Readonly<Record<string, string>> = { theta_i: "thetaZ_i", M_i: "Mz_i", theta_j: "thetaZ_j", M_j: "Mz_j" };
/** The `hingeRotation` and `hingeMoment` labels (3-D, then 2-D) as `HINGE_COLUMNS` names. */
const HINGE_PAIR_NAMES = {
  rotation: { thetaZP_1: "thetaZ_i", thetaZP_2: "thetaZ_j", thetaYP_1: "thetaY_i", thetaYP_2: "thetaY_j", theta1P: "thetaZ_i", theta2P: "thetaZ_j" },
  moment: { Mz_1: "Mz_i", Mz_2: "Mz_j", My_1: "My_i", My_2: "My_j", M_1: "Mz_i", M_2: "Mz_j" },
} as const satisfies Record<"rotation" | "moment", Readonly<Record<string, string>>>;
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

/**
 * Each `HINGE_COLUMNS` entry's column in a `hingeRotation` bucket with `rotation` labels and a `hingeMoment` bucket
 * with `moment` labels (-1: not in that bucket, or not recorded), or null when a label is not a hinge column, is named
 * twice, or the pair does not hold both ends' z rotation and moment.
 */
export function hingePairColumnsOf(rotation: readonly string[], moment: readonly string[]): { rotation: Int32Array; moment: Int32Array } | null {
  const place = (names: readonly string[], map: Readonly<Record<string, string>>): Int32Array | null => {
    const out = new Int32Array(HINGE_COLUMNS.length).fill(-1);
    for (let c = 0; c < names.length; c++) {
      const at = Object.hasOwn(map, names[c]!) ? (HINGE_COLUMNS as readonly string[]).indexOf(map[names[c]!]!) : -1;
      if (at < 0 || out[at] !== -1) return null;
      out[at] = c;
    }
    return out;
  };
  const rot = place(rotation, HINGE_PAIR_NAMES.rotation);
  const mom = place(moment, HINGE_PAIR_NAMES.moment);
  if (!rot || !mom) return null;
  return rot[0] === -1 || mom[1] === -1 || rot[2] === -1 || mom[3] === -1 ? null : { rotation: rot, moment: mom };
}
