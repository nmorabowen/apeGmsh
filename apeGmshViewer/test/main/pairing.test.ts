// File pairing (src/main/pairing.ts): which set opening one file opens, and
// which file a launch asks for. The disk is a Set of paths.

import assert from "node:assert/strict";
import { join, resolve } from "node:path";
import { test } from "node:test";
import * as pairing from "../../src/main/pairing.ts";
import { candidates, classify, fileFromArgv, inSet, pairSet, samePath, sameSet, stemSet, unopenedSibling } from "../../src/main/pairing.ts";
import { partSiblings } from "../../src/reader/ladrunoParts.ts";

const dir = resolve("/runs/frame 1");
const p = (name: string) => join(dir, name);
const disk = (...names: string[]) => {
  const s = new Set(names.map(p));
  return (path: string) => s.has(path);
};

test("classify: the longest suffix wins, case-insensitively", () => {
  assert.deepEqual(classify(p("m.h5")), { kind: "model", stem: p("m") });
  assert.deepEqual(classify(p("m.geometry.h5")), { kind: "geometry", stem: p("m") });
  assert.deepEqual(classify(p("m.results.h5")), { kind: "results", stem: p("m") });
  assert.deepEqual(classify(p("M.Geometry.H5")), { kind: "geometry", stem: p("M") });
});

test("classify: a file the app does not open is refused by name; .mpco is not a sibling", () => {
  assert.throws(() => classify(p("m.txt")), /opens <stem>\.h5.*got .*m\.txt/);
  assert.throws(() => classify(p("m.mpco")), /<stem>\.user\.h5, <stem>\.workspace\.h5 or <stem>\.particles\.h5; got .*m\.mpco/);
  assert.throws(() => classify(".h5"), /got \.h5/);
});

test("candidates: the conventional names, and the opened file's own spelling", () => {
  assert.deepEqual(candidates(p("m.h5")), { model: p("m.h5"), geometry: p("m.geometry.h5"), results: p("m.results.h5"), user: p("m.user.h5"), workspace: p("m.workspace.h5"), particles: p("m.particles.h5") });
  assert.deepEqual(candidates(p("M.Geometry.H5")), { model: p("M.h5"), geometry: p("M.Geometry.H5"), results: p("M.results.h5"), user: p("M.user.h5"), workspace: p("M.workspace.h5"), particles: p("M.particles.h5") });
});

// Fable, #1310 finding 1: the set was built from lower-case names only, so a
// file opened under another case dropped out of its own set on a
// case-sensitive disk (and was not reported when rewritten on Windows).
test("an opened file stays in its set whatever the case of its suffix", () => {
  const set = pairSet(p("M.Geometry.H5"), disk("M.Geometry.H5", "M.h5"));
  assert.deepEqual(set, { model: p("M.h5"), geometry: p("M.Geometry.H5"), results: null, user: null, workspace: null, particles: null });
  assert.equal(pairSet(p("m.RESULTS.H5"), disk("m.RESULTS.H5")).results, p("m.RESULTS.H5"));
});

test("samePath folds case only where asked; sameSet and inSet follow it", () => {
  assert.ok(samePath("C:/a/M.H5", "c:/a/m.h5", true));
  assert.ok(!samePath("C:/a/M.H5", "c:/a/m.h5", false));
  const a = { model: "C:/a/M.H5", geometry: null, results: null, user: null, workspace: null, particles: null };
  assert.ok(sameSet(a, { ...a, model: "c:/a/m.h5" }, true));
  assert.ok(!sameSet(a, { ...a, model: "c:/a/m.h5" }, false));
  assert.ok(inSet(a, "c:/A/m.H5", true));
  assert.ok(!inSet(a, "c:/A/m.H5", false));
});

test("opening the model opens its geometry and results siblings", () => {
  const set = pairSet(p("m.h5"), disk("m.h5", "m.geometry.h5", "m.results.h5", "other.geometry.h5"));
  assert.deepEqual(set, { model: p("m.h5"), geometry: p("m.geometry.h5"), results: p("m.results.h5"), user: null, workspace: null, particles: null });
});

test("absent siblings are null; an .mpco is not the results (maintainer, #1310)", () => {
  assert.deepEqual(pairSet(p("m.h5"), disk("m.h5")), { model: p("m.h5"), geometry: null, results: null, user: null, workspace: null, particles: null });
  assert.equal(pairSet(p("m.h5"), disk("m.h5", "m.mpco")).results, null);
});

test("opening the geometry finds its model", () => {
  assert.deepEqual(pairSet(p("m.geometry.h5"), disk("m.h5", "m.geometry.h5")), {
    model: p("m.h5"),
    geometry: p("m.geometry.h5"),
    results: null,
    user: null,
    workspace: null,
    particles: null,
  });
  // No model beside it: the set holds the geometry alone.
  assert.deepEqual(pairSet(p("m.geometry.h5"), disk("m.geometry.h5")), {
    model: null,
    geometry: p("m.geometry.h5"),
    results: null,
    user: null,
    workspace: null,
    particles: null,
  });
});

test("opening the results finds its model and geometry", () => {
  assert.deepEqual(pairSet(p("m.results.h5"), disk("m.h5", "m.geometry.h5", "m.results.h5")), {
    model: p("m.h5"),
    geometry: p("m.geometry.h5"),
    results: p("m.results.h5"),
    user: null,
    workspace: null,
    particles: null,
  });
});

test("pairSet refuses a missing or relative path", () => {
  assert.throws(() => pairSet(p("m.h5"), disk()), /no such file: .*m\.h5/);
  assert.throws(() => pairSet("m.h5", () => true), /absolute path/);
});

test("sameSet compares the three paths", () => {
  const a = { model: "a", geometry: null, results: null, user: null, workspace: null, particles: null };
  assert.ok(sameSet(a, { ...a }));
  assert.ok(!sameSet(a, { ...a, geometry: "g" }));
  assert.ok(sameSet(null, null));
  assert.ok(!sameSet(a, null));
});

test("fileFromArgv: packaged double-click, unpackaged --file, second-instance switches", () => {
  const cwd = resolve("/work");
  // Packaged: `apeGmshViewer.exe "C:\...\m.h5"` (skip the exe).
  assert.equal(fileFromArgv(["app.exe", p("m.h5")], 1, cwd), p("m.h5"));
  // Unpackaged: `electron <app> --mode=view --file=...` (skip exe and app).
  assert.equal(fileFromArgv(["electron", "C:/app", "--mode=view", `--file=${p("m.h5")}`], 2, cwd), p("m.h5"));
  // Chromium appends switches to a second instance's argv.
  assert.equal(
    fileFromArgv(["app.exe", "--allow-file-access-from-files", "m.h5", "--original-process-start-time=1"], 1, cwd),
    join(cwd, "m.h5"),
  );
  assert.equal(fileFromArgv(["app.exe"], 1, cwd), null);
  assert.equal(fileFromArgv(["electron", "C:/app", "--mode=view"], 2, cwd), null);
});

// -- V4L-b1 (#2127): the .ladruno is a results file of the set (ADR 0122 D1) --

test("classify: <stem>.ladruno is the results kind, case-insensitively", () => {
  assert.deepEqual(classify(p("m.ladruno")), { kind: "results", stem: p("m") });
  assert.deepEqual(classify(p("M.LaDrUnO")), { kind: "results", stem: p("M") });
  assert.deepEqual(candidates(p("m.ladruno")), { model: p("m.h5"), geometry: p("m.geometry.h5"), results: p("m.ladruno"), user: p("m.user.h5"), workspace: p("m.workspace.h5"), particles: p("m.particles.h5") });
});

// -- V8-b (#2188): a part set is the results of its stem (ADR 0122 slice 8) --

// #3163 (VR1-d): the part suffix is the fork schema's rule, case-sensitive (owner ruling
// 2026-12-03). The upper-case line below pinned the old `/i` copy, which disagreed with
// reader/ladruno.ts: an upper-case name is a `.ladruno` of its own stem, never a part.
test("classify: a <stem>.part-<N>.ladruno is the results kind of <stem>; the part suffix is case-sensitive", () => {
  assert.deepEqual(classify(p("m.part-0.ladruno")), { kind: "results", stem: p("m") });
  assert.deepEqual(classify(p("m.PART-12.LADRUNO")), { kind: "results", stem: p("m.PART-12") });
  assert.deepEqual(classify(p("a.b.part-3.ladruno")), { kind: "results", stem: p("a.b") });
});

test("#3163: the part rule's damage cases, one stem everywhere in pairing", () => {
  assert.deepEqual(classify(p("a.part-1.b.part-2.ladruno")), { kind: "results", stem: p("a.part-1.b") });
  assert.deepEqual(classify(p("m.part-x.ladruno")), { kind: "results", stem: p("m.part-x") });
  assert.deepEqual(classify(p("m.part-.ladruno")), { kind: "results", stem: p("m.part-") });
  assert.deepEqual(classify(p("m.ladruno")), { kind: "results", stem: p("m") });
  // An upper-case "part" is not found from the model, and a part opened in upper case is no part.
  const names = ["run.h5", "run.PART-0.LADRUNO", "run.Part-1.ladruno"];
  assert.equal(pairSet(p("run.h5"), disk(...names), () => names).results, null);
  assert.equal(pairSet(p("RUN.PART-0.LADRUNO"), disk("RUN.PART-0.LADRUNO", "RUN.h5")).model, null, "stem RUN.PART-0, not RUN");
  assert.equal(unopenedSibling(p("run.ladruno"), disk("run.ladruno", "run.Part-1.ladruno"), () => ["run.ladruno", "run.Part-1.ladruno"]), null);
});

/**
 * pairing.ts as main loads it on win32, where FOLD_CASE is on, whatever platform runs the test:
 * a second instance of the module (the query), evaluated while `process.platform` reads "win32".
 */
async function foldingPairing(): Promise<typeof pairing> {
  const real = Object.getOwnPropertyDescriptor(process, "platform")!;
  Object.defineProperty(process, "platform", { ...real, value: "win32" });
  try {
    return (await import(new URL("../../src/main/pairing.ts?fold-case", import.meta.url).href)) as typeof pairing;
  } finally {
    Object.defineProperty(process, "platform", real);
  }
}

/** A disk that folds case as NTFS does: a path exists in any case; the listing keeps the names' own spelling. */
const ntfs = (...names: string[]) => {
  const s = new Set(names.map((n) => p(n).toLowerCase()));
  return (path: string) => s.has(path.toLowerCase());
};

// #3171 (owner ruling 2026-12-06): a part's stem compares exactly on every platform, in pairing
// as in the set reader, and a path typed in another case than the disk's misses its parts, and
// "the error says so". The oracle is the reader's `partSiblings`: the slot pairing fills is the
// lowest part of the set the reader reads, or a path the reader refuses naming the spelling on
// disk. Pairing runs as main loads it with FOLD_CASE on, against a disk that folds as NTFS does.
// Before the fix pairing folded the stem, put `Model.part-1.ladruno` in `model`'s slot, and the
// reader then read the set of the stem `Model`, a different set.
test("#3171: the mixed-case folder; pairing's part slot is partSiblings' set, on a folding disk too", async () => {
  const names = ["model.h5", "Model.part-1.ladruno", "model.part-2.ladruno"];
  // One directory: pairing lists `dirname(stem)`, the reader the part's directory with its separator.
  const list = () => names;
  const folding = await foldingPairing();
  assert.equal(folding.FOLD_CASE, true, "the second instance folds case");
  assert.equal(folding.samePath(p("Model.h5"), p("model.h5")), true, "and its samePath folds, so only the stem rule keeps the parts apart");
  assert.equal(ntfs(...names)(p("MODEL.PART-1.LADRUNO")), true, "and the disk folds");
  const sibs = partSiblings(p("model.part-2.ladruno"), list);
  assert.deepEqual(sibs, [{ index: 2, path: p("model.part-2.ladruno") }], "the reader's set of the stem model");
  assert.deepEqual(partSiblings(p("Model.part-1.ladruno"), list), [{ index: 1, path: p("Model.part-1.ladruno") }], "and of the stem Model");
  for (const [how, m, d] of [["case-sensitive disk", pairing, disk(...names)], ["folding disk", folding, ntfs(...names)]] as const) {
    assert.equal(m.pairSet(p("model.h5"), d, list).results, sibs[0]!.path, `${how}: the model's slot is the lowest part of its set`);
    assert.equal(m.unopenedSibling(p("model.ladruno"), (x) => x === p("model.ladruno") || d(x), list), sibs[0]!.path, `${how}: and the part set the banner names`);
  }
  // On the folding disk `Model.h5` opens too, and its slot is the set of the stem `Model`.
  assert.equal(folding.pairSet(p("Model.h5"), ntfs(...names), list).results, p("Model.part-1.ladruno"));
  // `MODEL` is neither stem: the slot holds the path as typed, and the reader refuses it naming both spellings on disk.
  const typed = folding.pairSet(p("MODEL.h5"), ntfs(...names), list).results;
  assert.equal(typed, p("MODEL.part-1.ladruno"));
  assert.throws(() => partSiblings(typed!, list), /MODEL\.part-1\.ladruno: the directory holds this set's parts as Model\.part-1\.ladruno, model\.part-2\.ladruno, not under this spelling/);
});

// Review of 1bf9be1a4 (findings 1, 2 and 4), on the folding disk. Opened as `RUN.h5`, a set on
// disk as `run.part-N.ladruno` is refused naming that spelling: it is neither dropped from the
// slot without a word (finding 1) nor handed to the reader as a set it lists as empty (finding 2,
// a TypeError), and the slot is the path as typed, never the stem folded to the disk's (finding 4).
test("#3171: a model opened in another case than its parts' is refused naming the spelling on disk", async () => {
  const folding = await foldingPairing();
  const lost0 = ["run.h5", "run.part-1.ladruno"];
  const slot = folding.pairSet(p("RUN.h5"), ntfs(...lost0), () => lost0).results;
  assert.equal(slot, p("RUN.part-1.ladruno"), "the part found, under the spelling opened");
  assert.throws(() => partSiblings(slot!, () => lost0), /RUN\.part-1\.ladruno: the directory holds this set's parts as run\.part-1\.ladruno/);
  const whole = ["run.h5", "run.part-0.ladruno", "run.part-1.ladruno"];
  for (const opened of ["RUN.h5", "RUN.part-0.ladruno"]) {
    const s = folding.pairSet(p(opened), ntfs(...whole), () => whole).results;
    assert.equal(s, p("RUN.part-0.ladruno"), opened);
    assert.throws(() => partSiblings(s!, () => whole), /RUN\.part-0\.ladruno: the directory holds this set's parts as run\.part-0\.ladruno, run\.part-1\.ladruno/, opened);
  }
  // A case-sensitive disk holds `RUN.h5` and `run.h5` as two files: `RUN` has no parts, and none is put in its slot.
  assert.equal(pairSet(p("RUN.h5"), disk("RUN.h5", ...lost0), () => ["RUN.h5", ...lost0]).results, null);
});

test("opening any part opens the set under the stem; the results slot keeps the opened part", () => {
  const d = disk("m.h5", "m.part-0.ladruno", "m.part-1.ladruno");
  assert.deepEqual(pairSet(p("m.part-1.ladruno"), d), { model: p("m.h5"), geometry: null, results: p("m.part-1.ladruno"), user: null, workspace: null, particles: null });
  assert.deepEqual(pairSet(p("m.part-0.ladruno"), d), { model: p("m.h5"), geometry: null, results: p("m.part-0.ladruno"), user: null, workspace: null, particles: null });
});

test("opening the model finds the part set by part 0; the .ladruno outranks it, and it outranks the .results.h5", () => {
  assert.equal(pairSet(p("m.h5"), disk("m.h5", "m.part-0.ladruno", "m.part-1.ladruno")).results, p("m.part-0.ladruno"));
  assert.equal(pairSet(p("m.h5"), disk("m.h5", "m.part-0.ladruno", "m.results.h5")).results, p("m.part-0.ladruno"));
  assert.equal(pairSet(p("m.h5"), disk("m.h5", "m.ladruno", "m.part-0.ladruno")).results, p("m.ladruno"));
  // An opened results file wins: the part set when a part was opened, the .ladruno when it was.
  assert.equal(pairSet(p("m.part-1.ladruno"), disk("m.ladruno", "m.part-0.ladruno", "m.part-1.ladruno")).results, p("m.part-1.ladruno"));
  assert.equal(pairSet(p("m.ladruno"), disk("m.ladruno", "m.part-0.ladruno")).results, p("m.ladruno"));
});

// Review of 78d3f3ae, finding 1: with part 0 gone, the model found no results and said nothing.
test("opening the model of a set that lost part 0 puts its lowest part in the slot, so the set reader names index 0", () => {
  const names = ["run.h5", "run.part-2.ladruno", "run.part-1.ladruno", "other.part-0.ladruno"];
  const list = (d: string) => (d === dir ? names : []);
  assert.equal(pairSet(p("run.h5"), disk(...names), list).results, p("run.part-1.ladruno"));
  // Another stem's part 0 is not this stem's set; with no part of `run`, nothing is found.
  assert.equal(pairSet(p("run.h5"), disk("run.h5", "other.part-0.ladruno"), () => ["run.h5", "other.part-0.ladruno"]).results, null);
  // The listing is a hint: a listed name the disk does not hold is not put in the slot.
  assert.equal(pairSet(p("run.h5"), disk("run.h5"), () => ["run.h5", "run.part-1.ladruno"]).results, null);
  // Part 0, when present, is the slot whatever else is listed.
  assert.equal(pairSet(p("run.h5"), disk("run.h5", "run.part-0.ladruno", "run.part-1.ladruno"), list).results, p("run.part-0.ladruno"));
  assert.equal(unopenedSibling(p("run.ladruno"), disk("run.ladruno", "run.part-1.ladruno"), list), p("run.part-1.ladruno"));
});

test("unopenedSibling: a part names the stem's .ladruno or .results.h5, never another part of its own set", () => {
  assert.equal(unopenedSibling(p("m.part-1.ladruno"), disk("m.part-0.ladruno", "m.part-1.ladruno")), null);
  assert.equal(unopenedSibling(p("m.part-1.ladruno"), disk("m.part-1.ladruno", "m.results.h5")), p("m.results.h5"));
  assert.equal(unopenedSibling(p("m.part-0.ladruno"), disk("m.part-0.ladruno", "m.ladruno", "m.results.h5")), p("m.ladruno"));
  assert.equal(unopenedSibling(p("m.ladruno"), disk("m.ladruno", "m.part-0.ladruno")), p("m.part-0.ladruno"));
  assert.equal(unopenedSibling(p("m.results.h5"), disk("m.results.h5", "m.part-0.ladruno")), p("m.part-0.ladruno"));
});

test("opening the model finds a .ladruno beside it when it is the only results file", () => {
  assert.deepEqual(pairSet(p("m.h5"), disk("m.h5", "m.ladruno")), { model: p("m.h5"), geometry: null, results: p("m.ladruno"), user: null, workspace: null, particles: null });
  assert.deepEqual(pairSet(p("m.ladruno"), disk("m.h5", "m.geometry.h5", "m.ladruno")), {
    model: p("m.h5"),
    geometry: p("m.geometry.h5"),
    results: p("m.ladruno"),
    user: null,
    workspace: null,
    particles: null,
  });
});

// The T ruling (2026-10-16): the opened file wins if it is a results file; otherwise the .ladruno.
test("both results files beside the model: one results slot; the opened one wins, else the .ladruno", () => {
  const both = disk("m.h5", "m.geometry.h5", "m.results.h5", "m.ladruno");
  assert.equal(pairSet(p("m.h5"), both).results, p("m.ladruno"), "from the model: the .ladruno (canonical)");
  assert.equal(pairSet(p("m.geometry.h5"), both).results, p("m.ladruno"), "from the geometry: the .ladruno");
  assert.equal(pairSet(p("m.results.h5"), both).results, p("m.results.h5"), "the opened native file wins");
  assert.equal(pairSet(p("m.ladruno"), both).results, p("m.ladruno"), "the opened .ladruno wins");
});

test("the watcher's re-evaluation keeps the rule: the opened results file wins while it exists", () => {
  const c = candidates(p("m.results.h5"));
  assert.equal(stemSet(c, disk("m.h5", "m.results.h5", "m.ladruno")).results, p("m.results.h5"));
  assert.equal(stemSet(c, disk("m.h5", "m.ladruno")).results, p("m.ladruno"), "the opened file gone: the other one");
  const fromModel = candidates(p("m.h5"));
  assert.equal(stemSet(fromModel, disk("m.h5", "m.results.h5")).results, p("m.results.h5"), "no .ladruno: the native file, as before");
  assert.equal(stemSet(fromModel, disk("m.h5", "m.results.h5", "m.ladruno")).results, p("m.ladruno"));
});

test("stemSet refuses Candidates candidates() did not make (it could not know which file was opened)", () => {
  assert.throws(() => stemSet({ model: p("m.h5"), geometry: p("m.geometry.h5"), results: p("m.results.h5"), user: p("m.user.h5"), workspace: p("m.workspace.h5"), particles: p("m.particles.h5") }, () => true), /candidates\(\) made/);
});

test("unopenedSibling: the stem's other results file when it exists, for the banner", () => {
  const both = disk("m.results.h5", "m.ladruno");
  assert.equal(unopenedSibling(p("m.ladruno"), both), p("m.results.h5"));
  assert.equal(unopenedSibling(p("m.results.h5"), both), p("m.ladruno"));
  assert.equal(unopenedSibling(p("m.ladruno"), disk("m.ladruno")), null);
  assert.equal(unopenedSibling(p("results_small.h5"), () => true), null, "a file read as results under another name has no pair");
});

// -- VU3a (#2687): <stem>.user.h5 is the set's user file (ADR 0130) ---------
// Before this slice `classify` read `m.user.h5` as the model of the stem `m.user`.

test("classify: <stem>.user.h5 is the user kind of <stem>, never a model of <stem>.user", () => {
  assert.deepEqual(classify(p("m.user.h5")), { kind: "user", stem: p("m") });
  assert.deepEqual(classify(p("M.User.H5")), { kind: "user", stem: p("M") });
  assert.deepEqual(classify(p("a.b.user.h5")), { kind: "user", stem: p("a.b") });
  // A writer's partial (h5-schema.md "Writing") is not a file of the set.
  assert.throws(() => classify(p("m.user.h5.host-12-ab.partial")), /<stem>\.particles\.h5; got/);
});

test("every set holds its user file: opened from any member, or opening it", () => {
  const all = disk("m.h5", "m.geometry.h5", "m.ladruno", "m.user.h5");
  const want = { model: p("m.h5"), geometry: p("m.geometry.h5"), results: p("m.ladruno"), user: p("m.user.h5"), workspace: null, particles: null };
  for (const opened of ["m.h5", "m.geometry.h5", "m.ladruno", "m.user.h5"]) assert.deepEqual(pairSet(p(opened), all), want, opened);
  // Alone, it is a set of one: no model to pair with (the staleness table says so).
  assert.deepEqual(pairSet(p("m.user.h5"), disk("m.user.h5")), { model: null, geometry: null, results: null, user: p("m.user.h5"), workspace: null, particles: null });
  // The opened spelling is kept; another stem's user file is not this set's.
  assert.equal(pairSet(p("M.USER.H5"), disk("M.USER.H5", "M.h5")).user, p("M.USER.H5"));
  assert.equal(pairSet(p("m.h5"), disk("m.h5", "other.user.h5")).user, null);
});

test("sameSet and inSet see the user file", () => {
  const a = { model: "m.h5", geometry: null, results: null, user: null, workspace: null, particles: null };
  assert.ok(!sameSet(a, { ...a, user: "m.user.h5" }), "a user file appearing is a new set");
  assert.ok(inSet({ ...a, user: "m.user.h5" }, "m.user.h5"));
  assert.ok(!inSet(a, "m.user.h5"));
});

// -- M2-S3 (#2982): <stem>.particles.h5 is the set's seeded particle set (ADR 0134 D1) --
// Before this slice `classify` read `case1.particles.h5` as the model of the stem `case1.particles`.

test("classify: <stem>.particles.h5 is the particles kind of <stem>, case-insensitively, never a model of <stem>.particles", () => {
  assert.deepEqual(classify(p("case1.particles.h5")), { kind: "particles", stem: p("case1") });
  assert.deepEqual(classify(p("Case1.PARTICLES.H5")), { kind: "particles", stem: p("Case1") });
  assert.deepEqual(classify(p("a.b.particles.h5")), { kind: "particles", stem: p("a.b") });
  assert.equal(candidates(p("case1.h5")).particles, p("case1.particles.h5"));
  assert.equal(candidates(p("Case1.PARTICLES.H5")).particles, p("Case1.PARTICLES.H5"), "the opened spelling is kept");
});

test("<stem>.particles.h5 pairs by stem with <stem>.h5 and <stem>.ladruno, from any member", () => {
  const all = disk("case1.h5", "case1.ladruno", "case1.particles.h5");
  const want = { model: p("case1.h5"), geometry: null, results: p("case1.ladruno"), user: null, workspace: null, particles: p("case1.particles.h5") };
  for (const opened of ["case1.h5", "case1.ladruno", "case1.particles.h5"]) assert.deepEqual(pairSet(p(opened), all), want, opened);
  // Another case of the suffix pairs the same way (the opened spelling is kept).
  const upper = pairSet(p("Case1.PARTICLES.H5"), disk("Case1.PARTICLES.H5", "Case1.h5", "Case1.ladruno"));
  assert.deepEqual(upper, { model: p("Case1.h5"), geometry: null, results: p("Case1.ladruno"), user: null, workspace: null, particles: p("Case1.PARTICLES.H5") });
});

test("a particle set alone, or at another stem, opens without a model (pairing by stem only)", () => {
  assert.deepEqual(pairSet(p("case1.particles.h5"), disk("case1.particles.h5")), { model: null, geometry: null, results: null, user: null, workspace: null, particles: p("case1.particles.h5") });
  // A set beside another stem's model is not that model's: no discovery by hash (ADR 0134 D1).
  assert.deepEqual(pairSet(p("seed.particles.h5"), disk("seed.particles.h5", "slab.h5", "slab.ladruno")), { model: null, geometry: null, results: null, user: null, workspace: null, particles: p("seed.particles.h5") });
  assert.equal(pairSet(p("slab.h5"), disk("slab.h5", "seed.particles.h5")).particles, null);
  // An all-particle .ladruno opened alone is a set with results and no model.
  assert.deepEqual(pairSet(p("run.ladruno"), disk("run.ladruno")), { model: null, geometry: null, results: p("run.ladruno"), user: null, workspace: null, particles: null });
});

test("sameSet and inSet see the particle set, so its appearing reopens the set", () => {
  const a = { model: "m.h5", geometry: null, results: null, user: null, workspace: null, particles: null };
  assert.ok(!sameSet(a, { ...a, particles: "m.particles.h5" }));
  assert.ok(inSet({ ...a, particles: "m.particles.h5" }, "m.particles.h5"));
  assert.ok(!inSet(a, "m.particles.h5"));
});
