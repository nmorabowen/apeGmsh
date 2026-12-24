// #3403 (ADR 0145 D1, O5's "isolate(G) draws exactly G's active elements"): the hinge markers sit on the elements
// the mesh draws, and on no other. The expected set is read off the viewport's own drawn line primitives (each one's
// element, through `lineElement`), not from the hinge layer's rule, so a layer that filters the hidden set its own
// way (by element path only, as buildHinges3D did) disagrees with the mesh as soon as a group, a material or a
// section hides an element.

import assert from "node:assert/strict";
import { after, test } from "node:test";
import { fileURLToPath } from "node:url";
import type { Viewport } from "../../src/renderer/viewport.ts";
import { hingeSitesOf } from "../../src/state/hinges.ts";
import type { DeclPath, Event } from "../../src/state/types.ts";
import { opened } from "../contour/harness.ts";
import { settle, viewportOver, type Opened } from "./headless.ts";

const fixture = (name: string) => fileURLToPath(new URL(`../../fixtures/${name}`, import.meta.url));

const h: Opened = await opened(fixture("ladruno_hinges3d.h5"), fixture("ladruno_hinges3d.ladruno"));
const v = viewportOver(h);
after(() => {
  v.dispose();
  h.effects.dispose();
  h.host.close();
});

/** The elements at least one drawn line of the mesh belongs to: what the viewport draws, read off its primitives. */
function meshDrawnElements(vp: Viewport): Set<DeclPath> {
  const s = h.store.get();
  const info = s.mesh!;
  const drawn = (vp as unknown as { drawn: { lineMap: Int32Array } }).drawn;
  const lineElement = h.blobs.i32(info.lineElement);
  return new Set(Array.from(drawn.lineMap, (seg) => info.elements[lineElement[seg]!]!));
}

/** The hinge sites on drawn elements: the markers the card must draw. */
function expectedMarkers(vp: Viewport): number {
  const on = meshDrawnElements(vp);
  return hingeSitesOf(h.store.get().decls).sites.filter((x) => on.has(x.decl)).length;
}

const decls = (kind: string): DeclPath[] => Object.values(h.store.get().decls).filter((d) => d.kind === kind).map((d) => d.path);

test("#3403: the hinge markers are exactly the hinges of the drawn elements, on every hide and isolate", async () => {
  for (const e of [{ type: "setHinges", on: true }, { type: "setDeform", on: true }] as Event[]) h.store.dispatch(e);
  await settle(h, v.viewport, "the setup");
  const groups = decls("physical_group");
  const moves: [string, Event[]][] = [];
  for (const at of [{ kind: "mesh" }, { kind: "results", stage: 0, step: h.store.get().results!.stages[0]!.time.length - 1 }] as const) {
    moves.push([`phase ${at.kind}`, [{ type: "setPhase", at }]]);
    for (const g of groups) {
      moves.push([`hide ${g}`, [{ type: "showAll" }, { type: "setHidden", hidden: true, decls: [g] }]]);
      moves.push([`isolate ${g}`, [{ type: "isolate", decls: [g] }]]);
    }
    for (const d of [...decls("section"), ...decls("uniaxialMaterial"), ...decls("nDMaterial"), "mesh/element/8"]) {
      moves.push([`hide ${d}`, [{ type: "showAll" }, { type: "setHidden", hidden: true, decls: [d] }]]);
    }
    moves.push(["show all", [{ type: "showAll" }]]);
  }
  const wrong: string[] = [];
  let hidSome = 0;
  for (const [what, events] of moves) {
    for (const e of events) h.store.dispatch(e);
    await settle(h, v.viewport, what);
    const want = expectedMarkers(v.viewport);
    const got = v.viewport.hinges.drawn.count;
    if (got !== want) wrong.push(`${what}: ${got} markers drawn, the drawn elements carry ${want}`);
    if (want < hingeSitesOf(h.store.get().decls).sites.length) hidSome++;
  }
  // The oracle has teeth only if some move hides a hinge's element.
  assert.ok(hidSome >= 4, `only ${hidSome} moves hid an element that carries a hinge`);
  assert.deepEqual(wrong, [], wrong.join("\n"));
});
