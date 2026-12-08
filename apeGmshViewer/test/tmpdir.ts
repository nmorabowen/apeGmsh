// A temp directory for a test file, removed when the file's tests end (VR5-t4, #3342).
// `mkdtempSync(join(tmpdir(), prefix))` without a matching remove left 295k `agv-*`
// directories (about 28.6 GB) in %TEMP%.
//
// Two triggers run the same removal, whether the tests passed or failed:
// - the root `after` hook, once the tests registered so far have finished. A later test
//   in the same file can still read a directory an earlier test made.
// - the process's `exit`. A file with a top-level `await` before its last tests ends its
//   root `after` when the tests registered before that `await` finish, so a directory
//   made after the `await` is only seen here.
//
// Removal is best effort: a directory a native handle still holds open (Windows EBUSY)
// is left behind rather than turning a passing file red.

import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after } from "node:test";

const made: string[] = [];

function removeAll(): void {
  for (const dir of made.splice(0)) {
    try {
      rmSync(dir, { recursive: true, force: true, maxRetries: 3 });
    } catch {
      // best effort: see the header
    }
  }
}

after(removeAll);
process.once("exit", removeAll);

/** `mkdtempSync(join(tmpdir(), prefix))`, removed when the importing file's tests end. */
export function tempDir(prefix: string): string {
  const dir = mkdtempSync(join(tmpdir(), prefix));
  made.push(dir);
  return dir;
}
