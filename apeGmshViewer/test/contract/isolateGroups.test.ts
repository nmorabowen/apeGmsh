// Isolating physical groups that share elements (ADR 0145 D7, #3421): exactly the elements of the isolated groups are
// drawn, whichever group colours them; the view reads back as an isolate that draws the same; and the legend says of
// each row whether its elements are drawn. fixtures/overlap_groups.h5: a frame with a storey, all beams, one roof beam
// and all frames as groups, and one member in none.

import assert from "node:assert/strict";
import { after, test } from "node:test";
import { fileURLToPath } from "node:url";
import { describeSet } from "../../src/spec/describe.ts";
import { sameView, viewShotOf } from "../../src/spec/snapshot.ts";
import { colourGroupOfElement, hiddenByIsolate } from "../../src/state/search.ts";
import { legendOf, legendRowDecls, legendRowHidden } from "../../src/state/selectors.ts";
import type { CameraPose, DeclPath } from "../../src/state/types.ts";
import type { SceneInputs } from "../../src/renderer/sceneInputs.ts";
import { harness } from "../contour/harness.ts";
import { settle, viewportOver } from "./headless.ts";

const closers: (() => void)[] = [];
after(() => closers.forEach((c) => c()));

const POSE = { eye: [0, -10, 0], target: [0, 0, 0], up: [0, 0, 1] } as CameraPose;

async function frame() {
  const h = harness();
  assert.ok(await h.effects.open(fileURLToPath(new URL("../../fixtures/overlap_groups.h5", import.meta.url))));
  const v = viewportOver(h);
  closers.push(() => {
    v.dispose();
    h.effects.dispose();
    h.host.close();
  });
  const s = () => h.store.get();
  const info = s().mesh!;
  /** The elements the lines on screen belong to, by the mesh's own index. */
  const drawn = async (what: string): Promise<DeclPath[]> => {
    await settle(h, v.viewport, what);
    const of = h.blobs.i32(info.lineElement);
    return [...new Set([...(v.viewport as unknown as { x: SceneInputs }).x.drawn!.lineMap].map((i) => info.elements[of[i]!]!))].sort();
  };
  const groups = Object.values(s().decls).filter((d) => d.kind === "physical_group").map((d) => d.path);
  const lines = [...new Set(h.blobs.i32(info.lineElement))].map((i) => info.elements[i]!);
  return { h, s, drawn, groups, lines };
}

test("every combination of overlapping groups draws exactly its elements, reads back as that view, and the legend agrees", async () => {
  const { h, s, drawn, groups, lines } = await frame();
  const has = (e: DeclPath, g: DeclPath) => s().decls[e]!.element!.groups.includes(g);
  assert.deepEqual(groups.map((g) => g.split("/").at(-1)).sort(), ["Beams", "Frames", "Roof beam", "Storey 1"]);
  assert.ok(lines.some((e) => groups.filter((g) => has(e, g)).length === 3), "an element in three groups");
  for (let m = 1; m < 1 << groups.length; m++) {
    const picked = groups.filter((_, i) => m & (1 << i));
    const what = picked.map((g) => g.split("/").at(-1)).join(" + ");
    h.store.dispatch({ type: "isolate", decls: picked });
    const on = await drawn(what);
    assert.deepEqual(on, lines.filter((e) => picked.some((g) => has(e, g))).sort(), `isolate ${what}`);

    const { shot, outside } = viewShotOf(s(), POSE);
    assert.deepEqual(outside.filter((o) => o.includes("hidden")), [], what);
    assert.ok(sameView(shot, { ...shot, isolate: picked }, describeSet(s(), []), (g) => hiddenByIsolate(s(), g as DeclPath[])), `${what} reads back as ${shot.isolate}`);

    for (const row of legendOf(s())) {
      const own = lines.filter((e) => colourGroupOfElement(s(), s().decls[e]!) === row.decl);
      if (own.length === 0) continue;
      assert.equal(legendRowHidden(s(), row), !own.some((e) => on.includes(e)), `isolate ${what}: the legend's ${row.name}`);
    }
  }
});

test("the legend row of a group an isolate hides in part turns all it colours off, then on", async () => {
  const { h, s, drawn, groups, lines } = await frame();
  h.store.dispatch({ type: "isolate", decls: [groups.find((g) => g.endsWith("Storey 1"))!] });
  const alone = await drawn("Storey 1");
  const row = legendOf(s()).find((e) => e.name === "Beams")!;
  const own = lines.filter((e) => colourGroupOfElement(s(), s().decls[e]!) === row.decl);
  assert.ok(own.some((e) => alone.includes(e)) && own.some((e) => !alone.includes(e)), "a storey's beams are some of the beams");
  const click = () => {
    const hide = !legendRowHidden(s(), row);
    h.store.dispatch({ type: "setHidden", decls: legendRowDecls(s(), row, hide), hidden: hide });
  };
  click();
  assert.deepEqual(await drawn("Beams off"), alone.filter((e) => !own.includes(e)));
  click();
  assert.deepEqual(await drawn("Beams on"), [...new Set([...alone, ...own])].sort());
});
