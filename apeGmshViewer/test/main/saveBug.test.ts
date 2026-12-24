// "Save this bug", main's door (ADR 0145 Amendment 1, src/main/saveBug.ts): what the page may state, and what only main does.

import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, test } from "node:test";
import { MAX_BUG_BYTES, saveBug, type SaveBugDeps } from "../../src/main/saveBug.ts";

const dir = mkdtempSync(join(tmpdir(), "apebug-door-"));
after(() => rmSync(dir, { recursive: true, force: true }));
const model = join(dir, "m.h5");
writeFileSync(model, "0123456789");
const page = (more: object = {}) => JSON.stringify({ log: { actions: [] }, facts: { theme: "dark" }, errors: [], ...more });

function door(over: Partial<SaveBugDeps> = {}) {
  const chosen: string[] = [], written: [string, string][] = [];
  const deps: SaveBugDeps = {
    cannotWrite: null,
    set: { model, results: join(dir, "gone.ladruno"), geometry: null, user: null, workspace: null, particles: null },
    app: { version: "1.2.3", commit: "abc" },
    picture: async () => new Uint8Array([137, 80]),
    choose: async (n) => (chosen.push(n), join(dir, n)),
    write: async (p, t) => void written.push([p, t]),
    ...over,
  };
  return { chosen, written, save: (text: unknown, name: unknown = "m-20260101-000000.apebug.json") => saveBug(text, name, deps) };
}

test("a bad request, and a window that saves none, are refused before any dialog", async () => {
  const d = door();
  for (const [text, why] of [
    [undefined, /no bug report/],
    ["", /no bug report/],
    [{ log: {} }, /no bug report/],
    ["{", /not JSON/],
    ["[]", /no log, facts or errors/],
    [JSON.stringify({ log: {}, facts: {} }), /no log, facts or errors/],
    ["x".repeat(MAX_BUG_BYTES + 1), /larger than 64 MB/],
  ] as const) {
    const a = await d.save(text);
    assert.ok(!a.ok && why.test(a.error), JSON.stringify(a));
  }
  const agent = await door({ cannotWrite: "--mode=render saves none" }).save(page());
  assert.deepEqual(agent, { ok: false, error: "--mode=render saves none" });
  assert.deepEqual([d.chosen, d.written], [[], []]);
});

test("main adds the files, the version and the picture; what the page says of them is dropped", async () => {
  const d = door();
  const a = await d.save(page({ files: { model: { path: "C:\\secret" } }, app: { version: "9" }, picture: "page", format: "x" }));
  assert.deepEqual(a, { ok: true, path: join(dir, "m-20260101-000000.apebug.json") });
  const bug = JSON.parse(d.written[0]![1]);
  assert.deepEqual([bug.format, bug.version, bug.app, bug.picture, bug.pictureError], ["apegmsh-viewer-bug", 1, { version: "1.2.3", commit: "abc" }, "iVA=", null]);
  assert.deepEqual(bug.files, { model: { path: model, size: 10, mtimeMs: statSync(model).mtimeMs }, results: { path: join(dir, "gone.ladruno"), size: null, mtimeMs: null } });
  assert.deepEqual(bug.facts, { theme: "dark" });
});

test("the page suggests a name, never a path; a cancelled dialog writes nothing; a failed write says why", async () => {
  const d = door();
  for (const name of ["..\\..\\x.apebug.json", "C:\\a.apebug.json", "a/b.apebug.json", "x.exe", 4]) await d.save(page(), name);
  assert.deepEqual(d.chosen, Array(5).fill("viewer.apebug.json"));
  const none = door({ choose: async () => null });
  assert.deepEqual(await none.save(page()), { ok: false, cancelled: true, error: "cancelled" });
  assert.deepEqual(none.written, []);
  const relative = await door({ choose: async () => "here.apebug.json" }).save(page());
  assert.ok(!relative.ok && /not absolute/.test(relative.error));
  assert.deepEqual(await door({ write: async () => Promise.reject(new Error("EACCES")) }).save(page()), { ok: false, error: "EACCES" });
});

test("a window that gives no picture, or never answers, still saves the bug, with why", async () => {
  for (const [picture, why] of [
    [async () => Promise.reject(new Error("no surface")), "no surface"],
    [() => new Promise<Uint8Array>(() => {}), "the window gave no picture in 20 ms"],
  ] as const) {
    const d = door({ picture, pictureMs: 20 });
    assert.ok((await d.save(page())).ok);
    const bug = JSON.parse(d.written[0]![1]);
    assert.deepEqual([bug.picture, bug.pictureError], [null, why]);
  }
});

test("with no set open, and with the file system's own write, the file is whole", async () => {
  const a = await door({ set: null, write: undefined }).save(page(), "none.apebug.json");
  assert.ok(a.ok);
  assert.deepEqual(JSON.parse(readFileSync(a.path, "utf8")).files, {});
});
