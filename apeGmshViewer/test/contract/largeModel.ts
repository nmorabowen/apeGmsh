// The model near 100k cells (scripts/make_viewer_large_model.py): 45 MB, so it is written for a run and never committed.
//
//   python scripts/make_viewer_large_model.py <dir> --levels 13 --steps 6
//   APEGMSH_LARGE_MODEL=<dir> node --test --test-name-pattern=large_building test/contract/layers.test.ts test/contract/incremental.test.ts
//
// With no APEGMSH_LARGE_MODEL the suites run their committed fixtures alone. The app-tests job writes it and runs the line
// above (.github/workflows/tests.yml); a directory that does not hold the pair fails, it never skips.

import { existsSync } from "node:fs";
import { resolve } from "node:path";

const dir = process.env.APEGMSH_LARGE_MODEL;

/** [model, results], or none asked for. */
export const LARGE: [string, string][] = dir ? [[resolve(dir, "large_building.h5"), resolve(dir, "large_building.ladruno")]] : [];
for (const p of LARGE.flat()) if (!existsSync(p)) throw new Error(`APEGMSH_LARGE_MODEL: ${p} is not there (scripts/make_viewer_large_model.py writes it)`);
