// VR5-b (#3276): main/partialWrite.ts, the replace-through-a-partial machinery the
// two writers (main/combinations.ts, main/workspace.ts) share. The save tests
// (combinationsSave, workspaceSave, workspaceDoors) hold the writers end to end;
// these pin the shared pieces on their own, through a disk that records its calls:
//   - a partial's name is `<file>.<host>-<pid>-<token>.partial`, beside the file;
//   - EPERM, EACCES and EBUSY are a holder (`held`), and nothing else is;
//   - a save that fails unlinks its partial, the replace's own failure included,
//     and a save that replaced the file unlinks nothing;
//   - the sweep removes only this host's partials of this file whose pid is dead;
//   - `inspectAt` honours its depth and falls back when `inspect` throws (VR5-u5, #3351).

import assert from "node:assert/strict";
import { constants } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { inspect } from "node:util";
import { hostToken, inspectAt, isHeld, partialName, PartialWrite, sweepDeadPartials, UNKNOWN_HOST } from "../../src/main/partialWrite.ts";

const DIR = join("some", "set");
const FILE = join(DIR, "plate.user.h5");

/** A disk that records every rename and unlink, and fails where a test says. */
function disk(fail: { rename?: string; unlink?: string } = {}, names: string[] = []) {
  const calls: string[] = [];
  const err = (c: string) => Object.assign(new Error(c), { code: c });
  return {
    calls,
    rename(from: string, to: string) {
      calls.push(`rename ${from} -> ${to}`);
      if (fail.rename) throw err(fail.rename);
    },
    unlink(path: string) {
      calls.push(`unlink ${path}`);
      if (fail.unlink) throw err(fail.unlink);
    },
    list(dir: string) {
      calls.push(`list ${dir}`);
      return names;
    },
  };
}

test("a partial's name is <file>.<host>-<pid>-<token>.partial, beside the file", () => {
  assert.equal(partialName(FILE, "myhost", 123, "0badf00d"), join(DIR, "plate.user.h5.myhost-123-0badf00d.partial"));
  let tokens = 0;
  const p = new PartialWrite(join(DIR, "frame.workspace.h5"), disk()).name({ host: "box_7", pid: 42, token: () => (tokens++, "deadbeef") });
  assert.equal(p, join(DIR, "frame.workspace.h5.box_7-42-deadbeef.partial"));
  assert.equal(tokens, 1, "one fresh token per partial");
});

test("EPERM, EACCES and EBUSY are a holder; ENOENT, an error with no code, and a non-error are not", () => {
  for (const c of ["EPERM", "EACCES", "EBUSY"]) assert.equal(isHeld(Object.assign(new Error(c), { code: c })), true, c);
  for (const c of ["ENOENT", "EEXIST", "EXDEV", "ESRCH"]) assert.equal(isHeld(Object.assign(new Error(c), { code: c })), false, c);
  assert.equal(isHeld(new Error("no code")), false);
  assert.equal(isHeld(null), false);
  assert.equal(isHeld(undefined), false);
});

test("the held codes are exactly EPERM, EACCES and EBUSY of every errno code: a new one (EIO, ENOSPC, EROFS) fails here", () => {
  const held = Object.keys(constants.errno).filter((c) => isHeld(Object.assign(new Error(c), { code: c })));
  assert.deepEqual(held.sort(), ["EACCES", "EBUSY", "EPERM"]);
  for (const c of ["EIO", "ENOSPC", "EROFS"]) assert.ok(c in constants.errno, `${c} is an errno code here, so the sweep above covers it`);
});

test("inspectAt prints to its depth: one level inside in full, one level past as [Object]", () => {
  const nested = { a: { b: { c: { d: { e: 1 } } } } };
  const at1 = inspectAt(1)(nested);
  assert.match(at1, /b: \[Object\]/);
  assert.doesNotMatch(at1, /c:/);
  const at3 = inspectAt(3)(nested);
  assert.match(at3, /c: \{ d: \[Object\] \}/, "depth 3 prints c in full and d as [Object]");
  assert.doesNotMatch(at3, /e:/);
  // ipc.ts and source.ts `shown` are inspectAt(3): its other options, as their old copies had them.
  const big = { list: Array.from({ length: 12 }, (_, i) => i), text: "x".repeat(301), nested };
  assert.equal(inspectAt(3)(big), inspect(big, { depth: 3, breakLength: Infinity, maxArrayLength: 10, maxStringLength: 300 }));
});

test("inspectAt never throws: an inspect that throws falls back to Object.prototype.toString", () => {
  const hostile = { [inspect.custom]() { throw new Error("no"); } };
  assert.throws(() => inspect(hostile), /no/, "the bare inspect throws on it");
  assert.equal(inspectAt(3)(hostile), "[object Object]");
});

test("a replace renames the partial over the file once, and a discard after it unlinks nothing", () => {
  const d = disk();
  const pw = new PartialWrite(FILE, d);
  const p = pw.name({ host: "h", pid: 1, token: () => "ab" });
  pw.replace();
  pw.discard();
  assert.deepEqual(d.calls, [`rename ${p} -> ${FILE}`]);
});

test("a save that fails before the replace unlinks its partial", () => {
  const d = disk();
  const pw = new PartialWrite(FILE, d);
  const p = pw.name({ host: "h", pid: 1, token: () => "ab" });
  pw.discard();
  assert.deepEqual(d.calls, [`unlink ${p}`]);
  pw.discard();
  assert.deepEqual(d.calls, [`unlink ${p}`], "a second discard unlinks nothing more");
});

test("a replace a holder blocks keeps the partial for the discard, which unlinks it", () => {
  const d = disk({ rename: "EPERM" });
  const pw = new PartialWrite(FILE, d);
  const p = pw.name({ host: "h", pid: 1, token: () => "ab" });
  assert.throws(() => pw.replace(), (e: unknown) => isHeld(e));
  pw.discard();
  assert.deepEqual(d.calls, [`rename ${p} -> ${FILE}`, `unlink ${p}`]);
});

test("a discard whose unlink fails does not throw, and one before any name touches nothing", () => {
  const d = disk({ unlink: "EBUSY" });
  const unnamed = new PartialWrite(FILE, d);
  unnamed.discard();
  assert.deepEqual(d.calls, []);
  assert.throws(() => unnamed.replace(), /no partial was named/);
  const pw = new PartialWrite(FILE, d);
  const p = pw.name({ host: "h", pid: 1, token: () => "ab" });
  assert.doesNotThrow(() => pw.discard());
  assert.deepEqual(d.calls, [`unlink ${p}`]);
});

test("the sweep removes only this host's partials of this file whose pid is dead", () => {
  const DEAD = 7;
  const LIVE = 8;
  const swept = (file: string, names: string[], host = "myhost") => {
    const d = disk({}, names);
    sweepDeadPartials({ host, alive: (pid) => pid !== DEAD, disk: d }, file);
    return d.calls.filter((c) => c.startsWith("unlink ")).map((c) => c.slice("unlink ".length));
  };
  const mine = `plate.user.h5.myhost-${DEAD}-0badf00d.partial`;
  const kept = [
    `plate.user.h5.myhost-${LIVE}-0badf00d.partial`, // a live writer's
    `plate.user.h5.otherhost-${DEAD}-0badf00d.partial`, // another host's
    `other.user.h5.myhost-${DEAD}-0badf00d.partial`, // another file's
    `xplate.user.h5.myhost-${DEAD}-0badf00d.partial`, // a name that only ends with the file's
    `plate.user.h5.extra.myhost-${DEAD}-0badf00d.partial`, // a longer stem
    `plate_user_h5.myhost-${DEAD}-0badf00d.partial`, // the dots are literal
    `plate.user.h5.myhost-${DEAD}-0BADF00D.partial`, // the token is lower-case hex
    `plate.user.h5.myhost-${DEAD}-xyz.partial`,
    `plate.user.h5.myhost-${DEAD}-0badf00d.partial.bak`,
    `plate.user.h5.myhost-${DEAD}.partial`,
    `plate.user.h5.MyHost-${DEAD}-0badf00d.partial`, // a host token is lower case
    `plate.user.h5.myhost-${DEAD}-.partial`, // an empty token: the token's `+` is not `*`
    `plate.user.h5_myhost-${DEAD}-0badf00d.partial`, // the `.` after the file name is literal
    `plate.user.h5.myhost-${DEAD}-0badf00d_partial`, // so is the `.` before `partial`
    `plate.user.h5`,
  ];
  assert.deepEqual(swept(FILE, [mine, ...kept]), [join(DIR, mine)]);
  // A file name with regex characters matches itself only.
  const odd = join(DIR, "a+b (1).user.h5");
  assert.deepEqual(swept(odd, [`a+b (1).user.h5.myhost-${DEAD}-ab.partial`, `aab (1).user.h5.myhost-${DEAD}-ab.partial`, `a+b 1.user.h5.myhost-${DEAD}-ab.partial`]), [join(DIR, `a+b (1).user.h5.myhost-${DEAD}-ab.partial`)]);
  // An unknown host sweeps nothing: it cannot tell its own partials from another machine's.
  assert.deepEqual(swept(FILE, [`plate.user.h5.${UNKNOWN_HOST}-${DEAD}-ab.partial`], UNKNOWN_HOST), []);
  assert.equal(hostToken(""), UNKNOWN_HOST);
  assert.equal(hostToken("My-Box.local"), "my_box_local", "a host token carries no '-', the separator the pattern splits on");
});

test("a sweep whose listing or unlink fails never throws", () => {
  const d = disk({ unlink: "EPERM" }, ["plate.user.h5.myhost-7-ab.partial"]);
  assert.doesNotThrow(() => sweepDeadPartials({ host: "myhost", alive: () => false, disk: d }, FILE));
  const broken = { list: () => { throw Object.assign(new Error("EACCES"), { code: "EACCES" }); }, unlink: () => assert.fail("nothing listed, nothing unlinked") };
  assert.doesNotThrow(() => sweepDeadPartials({ host: "myhost", alive: () => false, disk: broken }, FILE));
});
