// VR5-u8 (#3273): one copy of the part-file rule answers for the reader, main and
// the state. Before, state/reduce/user.ts held its own `PART_FILE` regex beside
// reader/ladruno.ts `partFileOf`, because state/ imports no value from reader/.
// The table below is the #3170 damage list, answered by the schema's regex
// (fork schema "File identity", D5), case-sensitive (#3163).

import { test } from "node:test";
import assert from "node:assert/strict";

import { partFileName, partFileOf } from "../../src/schema/partFile.ts";

test("partFileOf: the #3170 damage names, case-sensitive", () => {
  const cases: [string, { stem: string; index: number } | null][] = [
    ["run.part-0.ladruno", { stem: "run", index: 0 }],
    ["run.part-12.ladruno", { stem: "run", index: 12 }],
    ["RUN.PART-0.LADRUNO", null],
    ["run.Part-1.ladruno", null],
    ["run.part-2.LADRUNO", null],
    ["run.part-x.ladruno", null],
    ["run.part-.ladruno", null],
    ["a.part-1.b.part-2.ladruno", { stem: "a.part-1.b", index: 2 }],
    [".part-0.ladruno", null],
    ["RUN.LADRUNO", null],
  ];
  for (const [name, want] of cases) assert.deepEqual(partFileOf(name), want, name);
});

test("partFileName round-trips through partFileOf", () => {
  for (const [stem, index] of [["run", 0], ["run", 12], ["a.part-1.b", 2], ["RUN", 3], ["x y", 7]] as const) {
    const name = partFileName(stem, index);
    assert.equal(name, `${stem}.part-${index}.ladruno`);
    assert.deepEqual(partFileOf(name), { stem, index }, name);
  }
});
