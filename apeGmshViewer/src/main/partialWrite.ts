// The replace-through-a-partial machinery of the app's two writers (VR5-b, #3276):
// main/combinations.ts (the set's `.user.h5`, ADR 0130 A4) and main/workspace.ts
// (the set's `.workspace.h5`, ADR 0132 D6).
//
// A save writes this writer's own `<file>.<host>-<pid>-<token>.partial` beside the
// target, renames it over the target in one rename, and unlinks it when the save
// fails at any step, so a refusal leaves no partial of this writer behind. A
// writer that died leaves its partial; a later save (or the `.user.h5` open)
// sweeps this host's partials of the file whose pid is gone (Python's
// `_sweep_dead_partials`). A replace another program blocks fails with one of the
// held codes, which each writer answers with its own typed `held` refusal.
//
// Files only: no h5wasm here (.dependency-cruiser.cjs `H5_IN_MAIN`).

import { hostname } from "node:os";
import { basename, dirname, join } from "node:path";
import { inspect } from "node:util";

/** The errno code of a failed file call, if it has one. */
export const errnoCode = (err: unknown): string | undefined => (err as NodeJS.ErrnoException | null)?.code;

/** The codes of a file call another program blocks (Windows refuses to replace a held file: EPERM). */
const HELD_CODES: ReadonlySet<string> = new Set(["EPERM", "EACCES", "EBUSY"]);
/** Whether `err` is a holder outside the app blocking the call: the writers' `held` refusal. */
export const isHeld = (err: unknown): boolean => HELD_CODES.has(errnoCode(err) ?? "");

/** A refused argument as a refusal's detail shows it, to `depth` levels; never throws. */
export function inspectAt(depth: number): (x: unknown) => string {
  return (x) => {
    try {
      return inspect(x, { depth, breakLength: Infinity, maxArrayLength: 10, maxStringLength: 300 });
    } catch {
      return Object.prototype.toString.call(x);
    }
  };
}

export const UNKNOWN_HOST = "unknownhost";

/** This machine's name, safe in a file name and free of the `-` separator (Python's `_host_token`). */
export function hostToken(name: string = safeHostname()): string {
  const token = name.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "").slice(0, 63);
  return token || UNKNOWN_HOST;
}

function safeHostname(): string {
  try {
    return hostname();
  } catch {
    return "";
  }
}

/** Whether `pid` runs. Unsure reads as alive, so a sweep leaves the file (libuv's signal 0 is a liveness test on Windows too). */
export function pidAlive(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return true;
  } catch (err) {
    return errnoCode(err) !== "ESRCH";
  }
}

/** Who writes a partial: the host and pid its name carries, and a fresh token (8 hex digits) per save. */
export interface PartialWriter {
  host: string;
  pid: number;
  token(): string;
}

/** The file calls a partial needs. */
export interface PartialDisk {
  /** replace `to` with `from` in one rename */
  rename(from: string, to: string): void;
  unlink(path: string): void;
  list(dir: string): string[];
}

/** `<file>.<host>-<pid>-<token>.partial`, beside `file`. */
export function partialName(file: string, host: string, pid: number, token: string): string {
  return join(dirname(file), `${basename(file)}.${host}-${pid}-${token}.partial`);
}

/** The names of `file`'s partials, any writer's: the host and the pid captured. */
export function partialPattern(file: string): RegExp {
  const esc = basename(file).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  return new RegExp(`^${esc}\\.([a-z0-9_]+)-(\\d+)-[0-9a-f]+\\.partial$`);
}

/**
 * One save's partial of `file`: named when the save is ready to write it, renamed over `file`, or
 * unlinked when the save fails before that rename took (the rename's own failure included).
 */
export class PartialWrite {
  private readonly file: string;
  private readonly disk: Pick<PartialDisk, "rename" | "unlink">;
  private path: string | null = null;

  constructor(file: string, disk: Pick<PartialDisk, "rename" | "unlink">) {
    this.file = file;
    this.disk = disk;
  }

  /** This writer's partial of the file, named now with one fresh token. */
  name(writer: PartialWriter): string {
    this.path = partialName(this.file, writer.host, writer.pid, writer.token());
    return this.path;
  }

  /** Rename the partial over the file. A rename that throws keeps the partial for `discard`. */
  replace(): void {
    if (this.path === null) throw new Error(`${this.file}: no partial was named to replace it with`);
    this.disk.rename(this.path, this.file);
    this.path = null;
  }

  /** Unlink the partial of a save that failed; nothing once it replaced the file. Never throws. */
  discard(): void {
    if (this.path === null) return;
    try {
      this.disk.unlink(this.path);
    } catch {
      // gone already, or the sweep of a later save removes it
    }
    this.path = null;
  }
}

/** Remove this host's partials of `file` whose writer has died; a failure here never fails the save (Python's `_sweep_dead_partials`). */
export function sweepDeadPartials(deps: { host: string; alive(pid: number): boolean; disk: Pick<PartialDisk, "list" | "unlink"> }, file: string): void {
  if (deps.host === UNKNOWN_HOST) return;
  const pattern = partialPattern(file);
  let names: string[];
  try {
    names = deps.disk.list(dirname(file));
  } catch {
    return;
  }
  for (const name of names) {
    const m = pattern.exec(name);
    if (m === null || m[1] !== deps.host || deps.alive(Number(m[2]))) continue;
    try {
      deps.disk.unlink(join(dirname(file), name));
    } catch {
      // A dead writer's lock outlives it for a moment; the next save tries again.
    }
  }
}
