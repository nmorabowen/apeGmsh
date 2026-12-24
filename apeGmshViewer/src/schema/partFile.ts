// A partitioned run's part file name, `<stem>.part-<N>.ladruno`: the one copy
// (VR5-u8, #3273). reader/ladruno.ts, reader/ladrunoParts.ts, main/pairing.ts and
// state/reduce/user.ts `userPathOf` read it here; state/ imports no value from
// reader/ (.dependency-cruiser.cjs), so before this file state/reduce/user.ts held
// its own copy of the regex. test/schema/partFile.test.ts pins the names.

/**
 * A partitioned run's part file (fork schema "File identity", D5): the schema's regex
 * exactly, case-sensitive (owner ruling 2026-12-03, #3163), as Python's
 * `_ladruno_multi` reads it; the fork writes the suffix in lower case.
 */
const PART_FILE = /^(?<stem>.+?)\.part-(?<idx>\d+)\.ladruno$/;

/** The stem and index of a part file's base name (no directory), or null when `base` is not one. */
export function partFileOf(base: string): { stem: string; index: number } | null {
  const m = PART_FILE.exec(base);
  return m ? { stem: m.groups!.stem!, index: Number(m.groups!.idx) } : null;
}

/** The name of part `index` of `stem`'s set, as the fork writes it. */
export const partFileName = (stem: string, index: number): string => `${stem}.part-${index}.ladruno`;
