// A shell thickness for a committed fixture, test-side: only office_building carries its own (`MeshInfo.shellThickness`),
// so the shell slab (renderer/surfaces.ts) is walked by giving a model a thickness as it loads. While `thick(t)` is on,
// a model's `fileLoaded` event is dispatched with every triangle `t` thick, its blob put in the BlobStore the open
// filled. It patches the prototypes, so the live run and a fresh run in this process (o1.ts `freshHere`) load alike.

import { BlobStore } from "../../src/state/blobs.ts";
import { Store } from "../../src/state/store.ts";
import type { Event } from "../../src/state/types.ts";

let thickness: number | null = null;
/** the BlobStore the latest `put` went into: the one the open is filling */
let last: BlobStore | null = null;

const put = BlobStore.prototype.put;
BlobStore.prototype.put = function (this: BlobStore, ...a: Parameters<BlobStore["put"]>) {
  last = this;
  return put.apply(this, a);
};

const dispatch = Store.prototype.dispatch;
Store.prototype.dispatch = function (this: Store, e: Event) {
  if (thickness !== null && last && e.type === "fileLoaded" && e.artifact === "model" && e.load.mesh && !e.load.mesh.shellThickness) {
    const n = last.i32(e.load.mesh.triElement).length;
    const tri = last.put(`test-shell-thickness-${n}-${thickness}`, new Float32Array(n).fill(thickness));
    e = { ...e, load: { ...e.load, mesh: { ...e.load.mesh, shellThickness: { tri, count: n } } } };
  }
  return dispatch.call(this, e);
} as Store["dispatch"];

/** Every model opened until `off()` gets every triangle `t` thick. */
export function thick(t: number): { off(): void } {
  thickness = t;
  return { off: () => void (thickness = null) };
}
