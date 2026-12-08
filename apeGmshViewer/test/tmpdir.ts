// A temp directory for a test file, removed when the file's tests end (VR5-t4, #3342).
// `mkdtempSync(join(tmpdir(), prefix))` without a matching remove left 295k `agv-*`
// directories (about 28.6 GB) in %TEMP%. The root `after` hook below runs once every test
// in the importing file has finished, passed or failed, so a later test in the same file
// can still read a directory an earlier test made.
//
// Removal is best effort: a directory a native handle still holds open (Windows EBUSY)
// is left behind rather than turning a passing file red.

import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after } from "node:test";

const made: string[] = [];

after(() => {
  for (const dir of made.splice(0)) {
    try {
      rmSync(dir, { recursive: true, force: true, maxRetries: 3 });
    } catch {
      // best effort: see the header
    }
  }
});

/** `mkdtempSync(join(tmpdir(), prefix))`, removed after the importing file's tests. */
export function tempDir(prefix: string): string {
  const dir = mkdtempSync(join(tmpdir(), prefix));
  made.push(dir);
  return dir;
}
